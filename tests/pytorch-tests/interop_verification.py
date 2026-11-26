"""
regression suite for c++/python interop hardening with per-check latencies:
- ieee-754 nan guards on dropout, dropout2d, and sparse cross-entropy
- sequential submodule unification (parameters, eval/train, to) & pymodule overrides
- py::keep_alive lifetime safety across gc.collect() & isolated concurrent dataloader iterators
"""

import gc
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

import autograd_cpp as ag


def active_device():
    return ag.Device.CUDA if ag.cuda_is_available() else ag.Device.CPU


def test_nan_guards():
    t0 = time.perf_counter()
    for cls in (ag.Dropout, ag.Dropout2D):
        try:
            cls(float("nan"))
            raise AssertionError(f"{cls.__name__}(nan) did not raise ValueError")
        except ValueError:
            pass

    # cpu sparse cross-entropy must reject nan target via std::out_of_range -> IndexError
    criterion = ag.SparseCategoricalCrossEntropyLoss()
    logits = ag.Tensor([1.0, 2.0, 3.0], [1, 3], False, ag.Device.CPU)
    nan_target = ag.Tensor([float("nan")], [1], False, ag.Device.CPU)
    try:
        criterion(logits, nan_target)
        raise AssertionError("SparseCategoricalCrossEntropyLoss(nan) did not raise IndexError")
    except IndexError:
        pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] nan guards (dropout, dropout2d, sparse ce cpu) verified ({elapsed_ms:.3f} ms)")


def test_sequential_submodules_and_overrides(dev):
    t0 = time.perf_counter()

    class MySeq(ag.Sequential):
        def __init__(self):
            super().__init__()
            self.add(ag.Conv2D(1, 2, kernel_size=3, stride=1, padding=1))
            # attach extra modules via attribute assignment instead of self.add()
            self.bn = ag.BatchNorm2D(2)
            self.extra = ag.Dropout(0.5)

        def forward(self, x):
            h = self.bn(super().forward(x)).relu()
            return self.extra(h)

    model = MySeq()
    assert len(model.parameters()) == 4, f"expected 4 params, got {len(model.parameters())}"

    model.eval()
    assert not model.training and not model.bn.training and not model.extra.training

    model.train()
    assert model.training and model.bn.training and model.extra.training

    model.to(dev)
    assert model.bn.running_mean.device == dev
    assert model.bn.running_var.device == dev
    for p in model.parameters():
        assert p.device == dev

    # verify pymodule virtual dispatch for train() and to() from c++ parent container
    override_log = []

    class CustomHookLayer(ag.Module):
        def __init__(self):
            super().__init__()
            self.lin = ag.Linear(4, 4)

        def forward(self, x):
            return self.lin(x)

        def train(self, mode=True):
            override_log.append(("train", mode))
            super().train(mode)

        def to(self, device):
            override_log.append(("to", device))
            super().to(device)

    wrapper = ag.Sequential()
    wrapper.add(CustomHookLayer())
    gc.collect()

    wrapper.eval()
    wrapper.to(dev)
    assert ("train", False) in override_log
    assert ("to", dev) in override_log

    x_inline = ag.Tensor([1.0, 2.0, 3.0, 4.0], [1, 4], False, dev)
    out = wrapper(x_inline)
    assert out.shape == [1, 4] and out.device == dev

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] sequential submodules, pymodule overrides & keep_alive verified ({elapsed_ms:.3f} ms)")


def test_dataloader_keep_alive_and_concurrent_iterators(dev):
    t0 = time.perf_counter()

    class PyDS(ag.Dataset):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def size(self):
            return self.n

        def get(self, index):
            x = ag.Tensor([float(index), float(index) + 0.5], [2], False)
            y = ag.Tensor([float(index)], [1], False)
            return (x, y)

    # pass temporary python dataset directly without holding a python reference
    ag.manual_seed(123)
    dl = ag.DataLoader(PyDS(8), batch_size=2, shuffle=True, drop_last=False, device=dev)
    gc.collect()

    it1 = iter(dl)
    it2 = iter(dl)
    gc.collect()

    seen1, seen2 = [], []
    while True:
        done = True
        for it, bucket in ((it1, seen1), (it2, seen2)):
            try:
                bx, by = next(it)
                assert bx.device == dev
                bucket.extend(int(v) for v in by.data)
                done = False
            except StopIteration:
                pass
        if done:
            break

    assert sorted(seen1) == list(range(8)), f"it1 corrupted: {seen1}"
    assert sorted(seen2) == list(range(8)), f"it2 corrupted: {seen2}"
    assert seen1 != seen2, "concurrent shuffled iterators shared identical order"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] dataloader gc.collect() survival & concurrent iterator isolation verified ({elapsed_ms:.3f} ms)")


if __name__ == "__main__":
    dev = active_device()
    test_nan_guards()
    test_sequential_submodules_and_overrides(dev)
    test_dataloader_keep_alive_and_concurrent_iterators(dev)
    print(f"[PASS] all interop regressions verified on {dev}")
