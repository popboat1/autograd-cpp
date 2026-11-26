"""
verify autograd-cpp multi-op autograd graph parity across cpu, cuda, and pytorch with latencies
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

A_VALS = [0.5, -0.2, 0.1, 0.8, 0.3, -0.5]
B_VALS = [0.2, 0.7, -0.4, 0.1, 0.6, -0.3]
C_VALS = [0.1, 0.2, 0.3, 0.4]
D_VALS = [2.0, 2.0, 2.0, 2.0]
E_VALS = [0.5, 0.5, 0.5, 0.5]
F_VALS = [2.0, 2.0, 2.0, 2.0]


def run_autograd_cpp(device):
    t0 = time.perf_counter()
    a = autograd_cpp.Tensor(A_VALS, [2, 3], True, device)
    b = autograd_cpp.Tensor(B_VALS, [3, 2], True, device)
    c = autograd_cpp.Tensor(C_VALS, [1, 4], True, device)
    d = autograd_cpp.Tensor(D_VALS, [1, 4], False, device)
    e = autograd_cpp.Tensor(E_VALS, [1, 4], False, device)
    f = autograd_cpp.Tensor(F_VALS, [1, 4], False, device)

    # permute forces a non-contiguous view before reshape/squeeze/unsqueeze
    x = (a @ b).permute([1, 0]).reshape([4, 1]).squeeze(1).unsqueeze(0)
    x = (((x + c) * d) - e) / f
    x = x.pow(2.0).relu().tanh().exp().sigmoid().log()

    # exercise reduction views alongside differentiable path
    _ = x.max(1, False)
    _ = x.argmax(1, False)

    loss = x.sum(1, True).mean(0, False).sum()
    t_fwd = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    loss.backward()
    # read back to sync device buffers before stopping timer
    out = {
        "forward_out": list(loss.data),
        "grad_A": list(a.grad),
        "grad_B": list(b.grad),
        "grad_C": list(c.grad),
    }
    t_bwd = (time.perf_counter() - t1) * 1000.0
    out["fwd_ms"] = t_fwd
    out["bwd_ms"] = t_bwd
    return out


def run_pytorch():
    if not HAS_TORCH:
        return None

    t0 = time.perf_counter()
    a = torch.tensor(A_VALS, dtype=torch.float64).reshape(2, 3).requires_grad_(True)
    b = torch.tensor(B_VALS, dtype=torch.float64).reshape(3, 2).requires_grad_(True)
    c = torch.tensor(C_VALS, dtype=torch.float64).reshape(1, 4).requires_grad_(True)
    d = torch.tensor(D_VALS, dtype=torch.float64).reshape(1, 4)
    e = torch.tensor(E_VALS, dtype=torch.float64).reshape(1, 4)
    f = torch.tensor(F_VALS, dtype=torch.float64).reshape(1, 4)

    x = (a @ b).permute(1, 0).reshape(4, 1).squeeze(1).unsqueeze(0)
    x = (((x + c) * d) - e) / f
    x = torch.log(torch.sigmoid(torch.exp(torch.tanh(torch.relu(x.pow(2.0))))))

    loss = x.sum(dim=1, keepdim=True).mean(dim=0, keepdim=False).sum()
    t_fwd = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    loss.backward()
    t_bwd = (time.perf_counter() - t1) * 1000.0

    return {
        "forward_out": [loss.item()],
        "grad_A": a.grad.flatten().tolist(),
        "grad_B": b.grad.flatten().tolist(),
        "grad_C": c.grad.flatten().tolist(),
        "fwd_ms": t_fwd,
        "bwd_ms": t_bwd,
    }


def verify_and_print(title, test_list, ref_list, test_name, ref_name, tol=1e-5):
    print(f"\n=== {title} ===")
    print(f"{'index':<8} | {test_name:<16} | {ref_name:<16} | status")
    print("-" * 60)

    if len(test_list) != len(ref_list):
        print(f"[error] length mismatch: {len(test_list)} vs {len(ref_list)}")
        return False

    passed = True
    for i, (test_v, ref_v) in enumerate(zip(test_list, ref_list)):
        match = math.isclose(test_v, ref_v, abs_tol=tol)
        if not match:
            passed = False
        print(f"{i:<8} | {test_v:<16.6f} | {ref_v:<16.6f} | {'MATCH' if match else 'MISMATCH'}")
    return passed


def check_suite(label, candidate, baseline, cand_name, base_name):
    checks = [
        (f"loss forward ({label})", candidate["forward_out"], baseline["forward_out"]),
        (f"grad dL/dA ({label})", candidate["grad_A"], baseline["grad_A"]),
        (f"grad dL/dB ({label})", candidate["grad_B"], baseline["grad_B"]),
        (f"grad dL/dC ({label})", candidate["grad_C"], baseline["grad_C"]),
    ]
    return all(verify_and_print(title, a, b, cand_name, base_name) for title, a, b in checks)


def main():
    has_cuda = autograd_cpp.cuda_is_available()
    cpu_res = run_autograd_cpp(autograd_cpp.Device.CPU)
    gpu_res = run_autograd_cpp(autograd_cpp.Device.CUDA) if has_cuda else None
    pt_res = run_pytorch()

    ok = True
    if gpu_res is not None:
        ok = check_suite("gpu vs cpu", gpu_res, cpu_res, "autograd_gpu", "autograd_cpu") and ok
    else:
        print("[skip] cuda device unavailable - skipped gpu parity")

    target_res = gpu_res if gpu_res is not None else cpu_res
    target_name = "autograd_gpu" if gpu_res is not None else "autograd_cpu"
    if pt_res is not None:
        ok = check_suite(f"{target_name} vs pytorch", target_res, pt_res, target_name, "pytorch") and ok
    else:
        print("[skip] pytorch not installed - skipped pytorch baseline")

    print("\n--- latencies ---")
    print(f"  autograd_cpu | fwd: {cpu_res['fwd_ms']:.3f} ms | bwd: {cpu_res['bwd_ms']:.3f} ms")
    if gpu_res is not None:
        print(f"  autograd_gpu | fwd: {gpu_res['fwd_ms']:.3f} ms | bwd: {gpu_res['bwd_ms']:.3f} ms")
    if pt_res is not None:
        print(f"  pytorch_cpu  | fwd: {pt_res['fwd_ms']:.3f} ms | bwd: {pt_res['bwd_ms']:.3f} ms")

    if not ok:
        print("\n[FAIL] gradient misalignment detected")
        sys.exit(1)
    print("\n[PASS] autograd graph parity & latencies verified cleanly")


if __name__ == "__main__":
    main()
