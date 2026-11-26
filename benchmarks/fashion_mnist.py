# benchmarks/fashion_mnist.py
import argparse
import gzip
import math
import os
import sys
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# windows mingw dll lookup guard
for path_dir in os.environ.get("PATH", "").split(os.pathsep):
    if os.path.exists(os.path.join(path_dir, "g++.exe")) or os.path.exists(os.path.join(path_dir, "gcc.exe")):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(path_dir)
        break

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(project_root, "build"))

import autograd_cpp as ag


# module constants
MIRRORS = (
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)
FILES = {
    "train_img": "train-images-idx3-ubyte.gz",
    "train_lbl": "train-labels-idx1-ubyte.gz",
    "test_img":  "t10k-images-idx3-ubyte.gz",
    "test_lbl":  "t10k-labels-idx1-ubyte.gz",
}
CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)
DEFAULT_DATA_DIR = os.path.join(project_root, "benchmarks", ".cache", "fashion_mnist")
DEFAULT_PLOT_DIR = os.path.join(project_root, "benchmarks", "plots")


# args parser
def parse_args():
    p = argparse.ArgumentParser(description="fashion-mnist gpu/cpu benchmark")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--train-subset", type=int, default=5000)
    p.add_argument("--test-subset", type=int, default=1000)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--plot-dir", default=DEFAULT_PLOT_DIR)
    args = p.parse_args()

    # fail fast on bad hyperparameters
    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0.0:
        raise ValueError("epochs, batch_size, and lr must be > 0")
    if args.weight_decay < 0.0:
        raise ValueError("weight_decay must be >= 0")
    if args.train_subset <= 1 or args.test_subset <= 0:
        raise ValueError("train_subset must be > 1 and test_subset must be > 0")
    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("val_ratio must be strictly between 0 and 1")
    return args


def resolve_device(choice):
    if choice == "cpu":
        return ag.Device.CPU
    if choice == "cuda":
        if not ag.cuda_is_available():
            raise RuntimeError("cuda requested but no cuda device detected")
        return ag.Device.CUDA
    return ag.Device.CUDA if ag.cuda_is_available() else ag.Device.CPU


def load_data(data_dir, train_subset, test_subset, val_ratio, seed):
    os.makedirs(data_dir, exist_ok=True)

    def _fetch(filename):
        path = os.path.join(data_dir, filename)
        if os.path.exists(path):
            return path

        tmp_path = path + ".tmp"
        last_err = None
        for base in MIRRORS:
            try:
                print(f"downloading {filename} from {base}...")
                urllib.request.urlretrieve(base + filename, tmp_path)
                os.replace(tmp_path, path)
                return path
            except Exception as err:
                last_err = err
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        raise RuntimeError(f"failed to download {filename}: {last_err}")

    def _read_images(path):
        with gzip.open(path, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 1, 28, 28).astype(np.float64) / 255.0

    def _read_labels(path):
        with gzip.open(path, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.float64)

    x_pool = _read_images(_fetch(FILES["train_img"]))
    y_pool = _read_labels(_fetch(FILES["train_lbl"]))
    x_test = _read_images(_fetch(FILES["test_img"]))
    y_test = _read_labels(_fetch(FILES["test_lbl"]))

    if train_subset > len(x_pool) or test_subset > len(x_test):
        raise ValueError(f"subset exceeds dataset size (max train={len(x_pool)}, test={len(x_test)})")

    # take requested pools and split train into 90/10 train/val with no holdout leakage
    x_pool, y_pool = x_pool[:train_subset], y_pool[:train_subset]
    x_test, y_test = x_test[:test_subset], y_test[:test_subset]

    perm = np.random.default_rng(seed).permutation(len(x_pool))
    n_val = max(1, int(round(len(x_pool) * val_ratio)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    return (
        (np.ascontiguousarray(x_pool[train_idx]), np.ascontiguousarray(y_pool[train_idx])),
        (np.ascontiguousarray(x_pool[val_idx]), np.ascontiguousarray(y_pool[val_idx])),
        (np.ascontiguousarray(x_test), np.ascontiguousarray(y_test)),
    )


def make_loader(x, y, batch_size, shuffle, device):
    ds = ag.TensorDataset(
        ag.Tensor(x, list(x.shape), False),
        ag.Tensor(y, list(y.shape), False),
    )
    return ag.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False, device=device)


class FashionCNN(ag.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = ag.Conv2D(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = ag.BatchNorm2D(16)
        self.pool1 = ag.MaxPool2D(kernel_size=2, stride=2)
        self.drop1 = ag.Dropout2D(0.1)

        self.conv2 = ag.Conv2D(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = ag.BatchNorm2D(32)
        self.pool2 = ag.MaxPool2D(kernel_size=2, stride=2)
        self.drop2 = ag.Dropout2D(0.1)

        self.fc1 = ag.Linear(32 * 7 * 7, 128)
        self.drop3 = ag.Dropout(0.25)
        self.fc2 = ag.Linear(128, 10)

    def forward(self, x):
        x = self.drop1(self.pool1(self.bn1(self.conv1(x)).relu()))
        x = self.drop2(self.pool2(self.bn2(self.conv2(x)).relu()))
        x = x.reshape([x.shape[0], 32 * 7 * 7])
        x = self.drop3(self.fc1(x).relu())
        return self.fc2(x)


def run_pass(model, loader, criterion, optimizer=None, collect_preds=False):
    # shared train/eval loop so metric accounting stays identical across splits
    if optimizer is not None:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    preds_out = []

    t0 = time.perf_counter()
    for bx, by in loader:
        if optimizer is not None:
            optimizer.zero_grad()

        logits = model(bx)
        loss = criterion(logits, by)

        if optimizer is not None:
            loss.backward()
            optimizer.step()

        bsz = bx.shape[0]
        total_loss += loss.item() * bsz

        batch_preds = np.asarray(logits.argmax(1).data, dtype=np.int64)
        batch_targets = np.asarray(by.data, dtype=np.int64)
        correct += int(np.sum(batch_preds == batch_targets))
        total += bsz

        if collect_preds:
            preds_out.append(batch_preds)

    elapsed_s = time.perf_counter() - t0
    metrics = {
        "loss": total_loss / total,
        "acc": 100.0 * correct / total,
        "elapsed_s": elapsed_s,
        "throughput": total / elapsed_s,
        "samples": total,
    }
    if collect_preds:
        return metrics, np.concatenate(preds_out)
    return metrics


def save_plots(history, test_metrics, x_test, y_test, test_preds, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # training vs validation curves with final holdout reference line
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax_loss.plot(epochs, history["train_loss"], marker="o", label="train")
    ax_loss.plot(epochs, history["val_loss"], marker="s", label="val")
    ax_loss.axhline(test_metrics["loss"], linestyle="--", color="gray", label=f"holdout test ({test_metrics['loss']:.4f})")
    ax_loss.set_title("loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("cross-entropy")
    ax_loss.set_xticks(epochs)
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], marker="o", label="train")
    ax_acc.plot(epochs, history["val_acc"], marker="s", label="val")
    ax_acc.axhline(test_metrics["acc"], linestyle="--", color="gray", label=f"holdout test ({test_metrics['acc']:.2f}%)")
    ax_acc.set_title("accuracy")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy (%)")
    ax_acc.set_xticks(epochs)
    ax_acc.grid(alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    curves_path = os.path.join(plot_dir, "training_curves.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 2x5 sample grid from unseen holdout test split
    n_show = min(10, len(x_test))
    fig, axes = plt.subplots(2, 5, figsize=(12, 6.2))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n_show:
            continue
        true_lbl = int(y_test[i])
        pred_lbl = int(test_preds[i])
        color = "green" if pred_lbl == true_lbl else "red"
        ax.imshow(x_test[i, 0], cmap="gray")
        ax.set_title(f"p: {CLASS_NAMES[pred_lbl]}\nt: {CLASS_NAMES[true_lbl]}", fontsize=8.5, color=color, pad=6)

    fig.suptitle(f"holdout test predictions (acc: {test_metrics['acc']:.2f}%)", fontsize=11)
    fig.subplots_adjust(top=0.88, bottom=0.03, left=0.03, right=0.97, hspace=0.40, wspace=0.12)
    preds_path = os.path.join(plot_dir, "holdout_predictions.png")
    fig.savefig(preds_path, dpi=150)
    plt.close(fig)

    return curves_path, preds_path


def main():
    args = parse_args()
    dev = resolve_device(args.device)

    np.random.seed(args.seed)
    ag.manual_seed(args.seed)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(
        args.data_dir, args.train_subset, args.test_subset, args.val_ratio, args.seed
    )

    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True, device=dev)
    val_loader = make_loader(x_val, y_val, args.batch_size, shuffle=False, device=dev)
    test_loader = make_loader(x_test, y_test, args.batch_size, shuffle=False, device=dev)

    model = FashionCNN()
    model.to(dev)
    n_params = sum(math.prod(p.shape) for p in model.parameters())

    criterion = ag.SparseCategoricalCrossEntropyLoss()
    optimizer = ag.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"device={dev} | params={n_params:,} | "
        f"splits: train={len(x_train)}, val={len(x_val)}, holdout_test={len(x_test)} | "
        f"batch_size={args.batch_size}, lr={args.lr}, wd={args.weight_decay}"
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    total_train_s = 0.0

    for epoch in range(1, args.epochs + 1):
        tr = run_pass(model, train_loader, criterion, optimizer=optimizer)
        va = run_pass(model, val_loader, criterion)
        total_train_s += tr["elapsed_s"]

        history["train_loss"].append(tr["loss"])
        history["train_acc"].append(tr["acc"])
        history["val_loss"].append(va["loss"])
        history["val_acc"].append(va["acc"])

        print(
            f"epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={tr['loss']:.4f} acc={tr['acc']:5.2f}% ({tr['throughput']:6.1f} img/s, {tr['elapsed_s']:.2f}s) | "
            f"val loss={va['loss']:.4f} acc={va['acc']:5.2f}%"
        )

    # evaluate once on unseen holdout test set after training completes
    test_metrics, test_preds = run_pass(model, test_loader, criterion, collect_preds=True)
    avg_throughput = (args.epochs * len(x_train)) / total_train_s
    test_ms = test_metrics["elapsed_s"] * 1000.0
    us_per_img = (test_metrics["elapsed_s"] * 1e6) / test_metrics["samples"]

    curves_path, preds_path = save_plots(history, test_metrics, x_test, y_test, test_preds, args.plot_dir)

    print("\n--- benchmark summary ---")
    print(f"train throughput ({args.epochs} epochs): {avg_throughput:.1f} img/s ({total_train_s:.2f} s total)")
    print(f"final val loss / acc:        {history['val_loss'][-1]:.4f} / {history['val_acc'][-1]:.2f}%")
    print(f"holdout test loss / acc:     {test_metrics['loss']:.4f} / {test_metrics['acc']:.2f}%")
    print(f"holdout inference latency:   {test_ms:.2f} ms ({us_per_img:.1f} us/image)")
    print(f"saved plots:                 {curves_path}, {preds_path}")


if __name__ == "__main__":
    main()
