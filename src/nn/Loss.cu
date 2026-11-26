#include "Loss.h"
#include <stdexcept>
#include <cmath>
#include "utils/cuda_utils.h"

// mean squared loss
TensorPtr MSELoss::operator()(const TensorPtr& preds, const TensorPtr& targets){
    if (preds->shape != targets->shape) {
        throw std::invalid_argument("MSELoss: predictions and targets must have same dimensions!");
    }

    auto diff = preds - targets;
    auto squared = diff->pow(2.0);

    // sum across the batch
    auto sum_tensor = squared->sum();

    // multiply by 1/N to get the mean
    double N = static_cast<double>(preds->data->size());
    auto N_tensor = std::make_shared<Tensor>(std::vector<double>{1.0 / N}, std::vector<size_t>{1}, false, preds->device);
    
    return sum_tensor * N_tensor;
}

// crossentropyloss
TensorPtr CrossEntropyLoss::operator()(const TensorPtr& logits, const TensorPtr& targets){
    if (logits->shape != targets->shape) {
        throw std::invalid_argument("CrossEntropyLoss: logits and one-hot targets must have same dimensions!");
    }
    
    auto max_logits = logits->max(1, true);                // extract maximum logits along class dim (axis 1)
    auto shifted_logits = logits - max_logits;             // compute shifted logits to prevent exponent overflow
    auto exp_logits = shifted_logits->exp();               // exponentiate shifted logits
    auto sum_exp = exp_logits->sum(1, true);               // sum exponents along the class dimension
    auto log_sum_exp = sum_exp->log();                     // compute the logarithm of the sum of exponents
    auto lse = log_sum_exp + max_logits;                   // complete LogSumExp restoration
    auto target_logits = (logits * targets)->sum(1, true); // extract target logits via element-wise multiplication with one-hot targets
    auto loss_per_sample = lse - target_logits;            // per-sample loss calculation

    // flatten and average the loss across the batch elements
    auto total_loss = loss_per_sample->sum();
    double N = static_cast<double>(logits->shape[0]); // normalize by batch size
    auto N_tensor = std::make_shared<Tensor>(std::vector<double>{1.0 / N}, std::vector<size_t>{1}, false, logits->device);

    return total_loss * N_tensor;
}

// ------------------------------------------------------------------
// sparse categorical cross entropy loss

// kernel for sparse categorical cross entropy
__global__ void d_sparse_ce_fwd(
    const double* __restrict__ log_probs,
    const double* __restrict__ targets,
    double* __restrict__ out_loss,
    size_t batch_size,
    size_t num_classes
) {
    unsigned int tid = threadIdx.x;
    size_t b = blockIdx.x * blockDim.x + tid;

    // on chip shared mem for all 256 threads in this block
    __shared__ double sdata[256];

    // per thread scaled loss
    double local_loss = 0.0;
    if(b < batch_size)
    {
        double t_val = targets[b];
        if(t_val >= 0.0 && t_val < static_cast<double>(num_classes))
        {
            size_t target_idx = static_cast<size_t>(t_val);
            local_loss = -log_probs[b * num_classes + target_idx] / static_cast<double>(batch_size);
        }
    }

    // copy to shared mem & parallel tree reduction
    sdata[tid] = local_loss;
    __syncthreads();

    for(unsigned int stride {blockDim.x / 2}; stride > 0; stride >>=1)
    {
        if (tid < stride)
        {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    // block thread 0 accums block sum
    if (tid == 0)
    {
        atomicAdd(out_loss, sdata[0]);
    }
}

__global__ void d_sparse_ce_bwd(
    const double* __restrict__ upstream_grad,
    double* __restrict__ log_probs_grad,
    const double* __restrict__ targets,
    size_t batch_size,
    size_t num_classes
) {
    size_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    
    // validate float range before casting to prevent corrupting class 0
    double t_val = targets[b];
    if (t_val >= 0.0 && t_val < static_cast<double>(num_classes)) {
        size_t target_idx = static_cast<size_t>(t_val);
        size_t flat_idx = b * num_classes + target_idx;
        double grad_scale = -1.0 / static_cast<double>(batch_size);
        atomicAdd(&log_probs_grad[flat_idx], upstream_grad[0] * grad_scale);
    }
}

// kernel launchers
inline void launch_sparse_ce_forward(
    const double* d_log_probs,
    const double* d_targets,
    double* d_out_loss,
    size_t batch_size,
    size_t num_classes
) {
    constexpr int block_threads = 256;
    int blocks = cuda_utils::ceil_div(static_cast<int>(batch_size), block_threads);
    d_sparse_ce_fwd<<<blocks, block_threads>>>(
        d_log_probs, d_targets, d_out_loss, batch_size, num_classes
    );
    CUDA_CHECK(cudaGetLastError());
}
inline void launch_sparse_ce_backward(
    const double* d_upstream_grad,
    double* d_log_probs_grad,
    const double* d_targets,
    size_t batch_size,
    size_t num_classes
) {
    constexpr int block_threads = 256;
    int blocks = cuda_utils::ceil_div(static_cast<int>(batch_size), block_threads);
    d_sparse_ce_bwd<<<blocks, block_threads>>>(
        d_upstream_grad, d_log_probs_grad, d_targets, batch_size, num_classes
    );
    CUDA_CHECK(cudaGetLastError());
}


// sparse categorical cross entropy loss operator
TensorPtr SparseCategoricalCrossEntropyLoss::operator()(const TensorPtr& logits, const TensorPtr& targets) {
    if (logits->shape.size() < 2) {
        throw std::invalid_argument("sparse categorical cross entropy loss: logits must be at least 2d!");
    }
    
    size_t batch_size = logits->shape[0];
    size_t num_classes = logits->shape[1];
    
    if (targets->shape[0] != batch_size) {
        throw std::invalid_argument("sparse categorical cross entropy loss: targets size must match batch size!");
    }

    // synchronize target device placement
    if (targets->device != logits->device) {
        targets->to(logits->device);
    }

    // compute stable log softmax probabilities using the compositional op
    auto log_probs = logits->log_softmax(1);

    if(logits->device == Device::CUDA){
        // new tracking graph node
        auto out = std::make_shared<Tensor>(
            std::vector<double>{0.0},
            std::vector<size_t>{1},
            std::vector<TensorPtr>{log_probs},
            "sparse_categorical_cross_entropy",
            Device::CUDA
        );

        // launc forward kernel
        launch_sparse_ce_forward(
            log_probs->cuda_data.get(),
            targets->cuda_data.get(),
            out->cuda_data.get(),
            batch_size,
            num_classes
        );

        out->requires_grad = log_probs->requires_grad;
        // backward pass routes upstream loss scale back to selected target class nodes
        std::weak_ptr<Tensor> weak_out = out;
        out->backward_func = [log_probs, targets, batch_size, num_classes, weak_out]() {
            if (auto out_ptr = weak_out.lock()) {
                if (log_probs->requires_grad) {
                    log_probs->ensure_grad_allocated();
                    launch_sparse_ce_backward(
                        out_ptr->cuda_grad.get(),
                        log_probs->cuda_grad.get(),
                        targets->cuda_data.get(),
                        batch_size,
                        num_classes
                    );
                }
            }
        };
        return out;
    } else {
        // cpu exec
        double loss_sum = 0.0;
        std::vector<size_t> target_indices(batch_size);
        
        // validate bounds sequentially before openmp region so throwing never terminates
        for (size_t b = 0; b < batch_size; ++b) {
            double t_val = (*targets->data)[b];
            // negated range check catches nan and inf in addition to out-of-bounds indices
            if (!(t_val >= 0.0 && t_val < static_cast<double>(num_classes))) {
                throw std::out_of_range("sparse categorical cross entropy loss: target index out of bounds!");
            }
            target_indices[b] = static_cast<size_t>(t_val);
        }

        // extract log probabilities corresponding to the integer target indices
        #pragma omp parallel for reduction(+:loss_sum)
        for (size_t b = 0; b < batch_size; ++b) {
            loss_sum += (*log_probs->data)[b * num_classes + target_indices[b]];
        }
        
        // compute negative mean loss scalar
        double final_loss = -loss_sum / static_cast<double>(batch_size);
        
        // pack into a new tracking graph node depending on the log_probs tensor
        auto out = std::make_shared<Tensor>(std::vector<double>{final_loss}, std::vector<size_t>{1}, std::vector<TensorPtr>{log_probs}, "sparse_categorical_cross_entropy");
        
        // backward pass routes upstream loss scale back to selected target class nodes
        std::weak_ptr<Tensor> weak_out = out;
        out->backward_func = [log_probs, target_indices, batch_size, num_classes, weak_out]() {
            if (auto out_ptr = weak_out.lock()) {
                if (log_probs->requires_grad) {
                    double upstream_grad = (*out_ptr->grad)[0];
                    double grad_scale = -1.0 / static_cast<double>(batch_size);
                    #pragma omp parallel for
                    for (size_t b = 0; b < batch_size; ++b) {
                        size_t flat_idx = b * num_classes + target_indices[b];
                        (*log_probs->grad)[flat_idx] += upstream_grad * grad_scale;
                    }
                }
            }
        };
        
        return out;
    }
}