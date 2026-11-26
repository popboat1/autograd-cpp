"""
verify linear layer forward/backward parity across cpu, cuda, and pytorch with latencies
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

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import autograd_cpp

FAN_IN = 3
FAN_OUT = 2
X_VALS = [1.0, -2.0, 0.5]
SEED = 42
TOL = 1e-5


def run_cpp_linear(device):
    # re-seed before each device run so kaiming weights match across cpu and cuda
    autograd_cpp.manual_seed(SEED)
    layer = autograd_cpp.Linear(FAN_IN, FAN_OUT, "kaiming")
    layer.to(device)
    x = autograd_cpp.Tensor(X_VALS, [1, FAN_IN], True, device)

    t0 = time.perf_counter()
    loss = layer(x).sum()
    loss_val = loss.item()
    fwd_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    loss.backward()
    dx = list(x.grad)
    dw = list(layer.weights.grad)
    db = list(layer.biases.grad)
    bwd_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "loss": loss_val,
        "w": list(layer.weights.data),
        "b": list(layer.biases.data),
        "dx": dx,
        "dw": dw,
        "db": db,
        "fwd_ms": fwd_ms,
        "bwd_ms": bwd_ms,
    }


def run_pytorch_linear(w_vals, b_vals):
    layer_pt = torch.nn.Linear(FAN_IN, FAN_OUT, dtype=torch.float64)
    with torch.no_grad():
        # autograd-cpp stores linear weights as [fan_in, fan_out], pytorch uses [fan_out, fan_in]
        layer_pt.weight.copy_(torch.tensor(w_vals, dtype=torch.float64).reshape(FAN_IN, FAN_OUT).t())
        layer_pt.bias.copy_(torch.tensor(b_vals, dtype=torch.float64))

    x_pt = torch.tensor([X_VALS], dtype=torch.float64, requires_grad=True)

    t0 = time.perf_counter()
    loss_pt = layer_pt(x_pt).sum()
    loss_val = loss_pt.item()
    fwd_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    loss_pt.backward()
    bwd_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "loss": loss_val,
        "dx": x_pt.grad.flatten().tolist(),
        "fwd_ms": fwd_ms,
        "bwd_ms": bwd_ms,
    }


def main():
    devices = [("CPU", autograd_cpp.Device.CPU)]
    if autograd_cpp.cuda_is_available():
        devices.append(("CUDA", autograd_cpp.Device.CUDA))
    else:
        print("[skip] cuda device unavailable - running cpu linear verification only")

    results = {}
    for name, dev in devices:
        res = run_cpp_linear(dev)
        results[name] = res
        assert abs(res["loss"]) > 0.0, f"loss evaluated to zero on {name}"

        if HAS_TORCH:
            pt = run_pytorch_linear(res["w"], res["b"])
            assert math.isclose(res["loss"], pt["loss"], abs_tol=TOL), f"loss mismatch on {name}"
            for i in range(FAN_IN):
                assert math.isclose(res["dx"][i], pt["dx"][i], abs_tol=TOL), f"dx[{i}] mismatch on {name}"
            print(
                f"[PASS] linear [{name}] matched pytorch | loss: {res['loss']:.4f} | "
                f"cpp fwd/bwd: {res['fwd_ms']:.3f}/{res['bwd_ms']:.3f} ms | "
                f"pt fwd/bwd: {pt['fwd_ms']:.3f}/{pt['bwd_ms']:.3f} ms"
            )
        else:
            print(
                f"[PASS] linear [{name}] | loss: {res['loss']:.4f} | "
                f"fwd: {res['fwd_ms']:.3f} ms | bwd: {res['bwd_ms']:.3f} ms"
            )

    if "CUDA" in results:
        cpu, gpu = results["CPU"], results["CUDA"]
        assert math.isclose(cpu["loss"], gpu["loss"], abs_tol=TOL), "cpu/cuda loss mismatch"
        for k in ("dx", "dw", "db"):
            for a, b in zip(cpu[k], gpu[k]):
                assert math.isclose(a, b, abs_tol=TOL), f"cpu/cuda {k} mismatch"
        print("[PASS] linear cpu/cuda numerical parity verified")


if __name__ == "__main__":
    main()
