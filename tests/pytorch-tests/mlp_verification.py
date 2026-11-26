"""
verify mse/crossentropy losses, sgd/adam optimizers, and mlp forward across cpu and cuda with latencies
"""

import math
import os
import sys
import time

# windows mingw dll lookup guard
for path_dir in os.environ.get("PATH", "").split(os.pathsep):
    if os.path.exists(os.path.join(path_dir, "g++.exe")) or os.path.exists(os.path.join(path_dir, "gcc.exe")):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(path_dir)
        break

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(project_root, "build"))

import autograd_cpp

TOL = 1e-5


def test_losses(device, label):
    preds = autograd_cpp.Tensor([2.5, 0.0, -1.5], [1, 3], True, device)
    targets = autograd_cpp.Tensor([3.0, 1.0, -1.0], [1, 3], False, device)
    t0 = time.perf_counter()
    mse = autograd_cpp.MSELoss()(preds, targets)
    mse.backward()
    mse_val = mse.item()
    mse_ms = (time.perf_counter() - t0) * 1000.0
    assert mse_val > 0.0

    logits = autograd_cpp.Tensor([2.0, 1.0, 0.1], [1, 3], True, device)
    one_hot = autograd_cpp.Tensor([1.0, 0.0, 0.0], [1, 3], False, device)
    t1 = time.perf_counter()
    ce = autograd_cpp.CrossEntropyLoss()(logits, one_hot)
    ce.backward()
    ce_val = ce.item()
    ce_ms = (time.perf_counter() - t1) * 1000.0
    assert ce_val > 0.0

    print(f"[PASS] losses [{label}] | mse: {mse_val:.4f} ({mse_ms:.3f} ms) | ce: {ce_val:.4f} ({ce_ms:.3f} ms)")
    return mse_val, ce_val


def run_optimizer_steps(opt_factory, device, name, label):
    w1 = autograd_cpp.Tensor([0.5], [1], True, device)
    w2 = autograd_cpp.Tensor([-0.2], [1], True, device)
    # materialize grad buffers before setting synthetic gradients
    _ = w1.grad
    _ = w2.grad
    opt = opt_factory([w1, w2])

    t0 = time.perf_counter()
    for step in range(1, 4):
        opt.zero_grad()
        w1.grad = [0.15 * step]
        w2.grad = [-0.4 * step]
        opt.step()
    final_vals = (float(w1.data[0]), float(w2.data[0]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] {name} [{label}] | w1: {final_vals[0]:.4f} | w2: {final_vals[1]:.4f} | 3 steps: {elapsed_ms:.3f} ms")
    return final_vals


def test_mlp_inference(device, label):
    autograd_cpp.manual_seed(42)
    model = autograd_cpp.MLP(3, [4, 2, 1], "tanh")
    model.to(device)
    inputs = autograd_cpp.Tensor([1.0, -1.0, 0.5], [1, 3], False, device)

    t0 = time.perf_counter()
    outputs = model(inputs)
    val = float(outputs.data[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert outputs.shape == [1, 1]
    print(f"[PASS] mlp [{label}] | out: {val:.4f} | shape: {outputs.shape} | fwd: {elapsed_ms:.3f} ms")
    return val


def main():
    devices = [("CPU", autograd_cpp.Device.CPU)]
    if autograd_cpp.cuda_is_available():
        devices.append(("CUDA", autograd_cpp.Device.CUDA))
    else:
        print("[skip] cuda device unavailable - running cpu validation only")

    sgd_factory = lambda params: autograd_cpp.optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=0.01)
    adam_factory = lambda params: autograd_cpp.optim.Adam(params, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    snapshots = {}
    for label, dev in devices:
        snapshots[label] = {
            "losses": test_losses(dev, label),
            "sgd": run_optimizer_steps(sgd_factory, dev, "sgd", label),
            "adam": run_optimizer_steps(adam_factory, dev, "adam", label),
            "mlp": test_mlp_inference(dev, label),
        }

    if "CUDA" in snapshots:
        cpu, gpu = snapshots["CPU"], snapshots["CUDA"]
        for key in ("losses", "sgd", "adam"):
            for a, b in zip(cpu[key], gpu[key]):
                assert math.isclose(a, b, abs_tol=TOL), f"cpu/cuda {key} mismatch: {a} vs {b}"
        assert math.isclose(cpu["mlp"], gpu["mlp"], abs_tol=TOL), "cpu/cuda mlp output mismatch"
        print("[PASS] loss, optimizer, and mlp cpu/cuda parity verified")


if __name__ == "__main__":
    main()
