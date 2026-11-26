"""
end-to-end convnet training & eval verification in python with step and inference latencies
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


class ConvClassifier(autograd_cpp.Module):
    def __init__(self, in_channels=1, out_channels=4, num_classes=2):
        super().__init__()
        self.conv = autograd_cpp.Conv2D(in_channels, out_channels, 3, stride=1, padding=1)
        self.bn = autograd_cpp.BatchNorm2D(out_channels)
        self.pool = autograd_cpp.MaxPool2D(2, stride=2)
        self.fc = autograd_cpp.Linear(out_channels * 4 * 4, num_classes)

    def forward(self, x):
        h = self.pool(self.bn(self.conv(x)).relu())
        flat = h.view([h.shape[0], -1])
        return self.fc(flat)


def main():
    autograd_cpp.manual_seed(42)
    use_cuda = autograd_cpp.cuda_is_available()
    device = autograd_cpp.Device.CUDA if use_cuda else autograd_cpp.Device.CPU
    device_label = "CUDA" if use_cuda else "CPU"
    if not use_cuda:
        print("[skip] cuda device unavailable - falling back to cpu convnet verification")

    b, c, h, w = 4, 1, 8, 8
    num_classes = 2
    num_steps = 20

    x_vals = [math.sin(i * 0.1) for i in range(b * c * h * w)]
    y_vals = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]

    x = autograd_cpp.Tensor(x_vals, [b, c, h, w], False, device)
    y = autograd_cpp.Tensor(y_vals, [b, num_classes], False, device)

    model = ConvClassifier(c, 4, num_classes)
    model.to(device)
    params = model.parameters()
    assert len(params) == 6

    optimizer = autograd_cpp.optim.Adam(params, lr=0.02, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.001)
    criterion = autograd_cpp.MSELoss()

    model.train()
    initial_loss = 0.0
    final_loss = 0.0

    t_train_start = time.perf_counter()
    for step in range(num_steps):
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss_val = loss.item()
        if step == 0:
            initial_loss = loss_val
        if step == num_steps - 1:
            final_loss = loss_val
        loss.backward()
        optimizer.step()
    train_ms = (time.perf_counter() - t_train_start) * 1000.0

    assert final_loss < initial_loss, f"loss failed to drop: {initial_loss:.6f} -> {final_loss:.6f}"

    # switch recursively to eval mode so batchnorm uses frozen running stats
    model.eval()
    assert model.bn.training is False

    t_eval_start = time.perf_counter()
    eval_out = model(x)
    _ = eval_out.data
    eval_ms = (time.perf_counter() - t_eval_start) * 1000.0
    assert eval_out.shape == [b, num_classes]

    print(
        f"[PASS] convnet [{device_label}] | loss: {initial_loss:.4f} -> {final_loss:.4f} | "
        f"train ({num_steps} steps): {train_ms:.2f} ms ({train_ms / num_steps:.2f} ms/step) | "
        f"eval: {eval_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()
