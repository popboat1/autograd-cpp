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
TOKENS_PER_IMAGE = 28 * 28
DEFAULT_DATA_DIR = os.path.join(project_root, "benchmarks", ".cache", "fashion_mnist")
DEFAULT_PLOT_DIR = os.path.join(project_root, "benchmarks", "plots")


def parse_args():
    p = argparse.ArgumentParser(description="fashion-mnist gpu/cpu benchmark")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--train-subset", type=int, default=10000)
    p.add_argument("--test-subset", type=int, default=2000)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--plot-dir", default=DEFAULT_PLOT_DIR)
    args = p.parse_args()

    # fail fast on bad hyperparameters
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0 or args.lr <= 0.0:
        raise ValueError("epochs, patience, batch_size, and lr must be > 0")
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

    # split training pool 90/10 into train and val; holdout test never touches training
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


def grad_norm(params):
    # global l2 gradient norm across all trainable parameters
    sq_sum = 0.0
    for p in params:
        g = np.asarray(p.grad, dtype=np.float64)
        sq_sum += float(np.dot(g, g))
    return math.sqrt(sq_sum)


def format_bar(step, total, width=20):
    filled = int(width * step / max(1, total))
    if filled >= width:
        return "=" * width
    return "=" * filled + ">" + "." * (width - filled - 1)


def print_progress(epoch, epochs, step, total, stats, end="\r"):
    bar = format_bar(step, total)
    parts = [f"epoch {epoch:02d}/{epochs:02d} [{bar}] {step:02d}/{total:02d}"]
    for k, v in stats.items():
        parts.append(f"{k}: {v}")
    sys.stdout.write(" - ".join(parts) + ("   " if end == "\r" else "") + end)
    sys.stdout.flush()


class EarlyStopping:
    # tracks validation loss and restores best checkpoint when improvement stalls
    def __init__(self, patience=4, min_delta=1e-3, restore_best=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0
        self.best_weights = None

    def step(self, val_loss, model, epoch):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.bad_epochs = 0
            if self.restore_best:
                self.best_weights = [np.array(p.data, copy=True) for p in model.parameters()]
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model):
        if self.restore_best and self.best_weights is not None:
            for p, saved in zip(model.parameters(), self.best_weights):
                p.data = saved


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


def eval_pass(model, loader, criterion, collect_preds=False):
    model.eval()
    total_loss, correct, total, preds_out = 0.0, 0, 0, []
    t0 = time.perf_counter()

    for bx, by in loader:
        logits = model(bx)
        loss = criterion(logits, by)
        bsz = bx.shape[0]
        total_loss += loss.item() * bsz
        bp = np.asarray(logits.argmax(1).data, dtype=np.int64)
        bt = np.asarray(by.data, dtype=np.int64)
        correct += int(np.sum(bp == bt))
        total += bsz
        if collect_preds:
            preds_out.append(bp)

    elapsed_s = time.perf_counter() - t0
    metrics = {
        "loss": total_loss / total,
        "acc": 100.0 * correct / total,
        "elapsed_s": elapsed_s,
        "samples": total,
    }
    return (metrics, np.concatenate(preds_out)) if collect_preds else metrics


def train_epoch(model, loader, criterion, optimizer, epoch, epochs, val_loader):
    model.train()
    n_batches = len(loader)
    params = model.parameters()
    total_loss, correct, total, gnorm = 0.0, 0, 0, 0.0
    t_ep = time.perf_counter()

    for step, (bx, by) in enumerate(loader, 1):
        t0 = time.perf_counter()
        optimizer.zero_grad()
        logits = model(bx)
        loss = criterion(logits, by)
        loss.backward()

        # compute global grad norm only on final batch to avoid per-step d2h stalls
        if step == n_batches:
            gnorm = grad_norm(params)

        optimizer.step()
        step_ms = (time.perf_counter() - t0) * 1000.0

        bsz = bx.shape[0]
        total_loss += loss.item() * bsz
        bp = np.asarray(logits.argmax(1).data, dtype=np.int64)
        bt = np.asarray(by.data, dtype=np.int64)
        correct += int(np.sum(bp == bt))
        total += bsz

        if step < n_batches:
            tok_s = (bsz * TOKENS_PER_IMAGE) / max(step_ms / 1000.0, 1e-9)
            print_progress(
                epoch, epochs, step, n_batches,
                {"loss": f"{total_loss/total:.4f}", "acc": f"{100.0*correct/total:5.2f}%",
                 "dt": f"{step_ms:.1f}ms", "tok/s": f"{tok_s:,.0f}"},
                end="\r",
            )

    elapsed_s = time.perf_counter() - t_ep
    avg_ms = (elapsed_s * 1000.0) / max(1, n_batches)
    tok_s = (total * TOKENS_PER_IMAGE) / max(elapsed_s, 1e-9)
    va = eval_pass(model, val_loader, criterion)

    tr = {
        "loss": total_loss / total,
        "acc": 100.0 * correct / total,
        "norm": gnorm,
        "elapsed_s": elapsed_s,
        "avg_ms": avg_ms,
        "tok_s": tok_s,
    }
    print_progress(
        epoch, epochs, n_batches, n_batches,
        {"loss": f"{tr['loss']:.4f}", "acc": f"{tr['acc']:5.2f}%",
         "norm": f"{gnorm:.2f}", "dt": f"{avg_ms:.1f}ms", "tok/s": f"{tok_s:,.0f}",
         "val_loss": f"{va['loss']:.4f}", "val_acc": f"{va['acc']:5.2f}%"},
        end="\n",
    )
    return tr, va


def _is_kernel_or_matrix(p):
    # exclude 1d biases and 4d [1, C, 1, 1] batchnorm affine scale/shift parameters
    if len(p.shape) < 2:
        return False
    if len(p.shape) == 4 and p.shape[0] == 1 and p.shape[2] == 1 and p.shape[3] == 1:
        return False
    return math.prod(p.shape) >= 32


def save_plots(model, history, best_epoch, test_metrics, x_test, y_test, test_preds, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # 1. loss, accuracy, and gradient norm curves (clean lines, no markers)
    fig, (ax_loss, ax_acc, ax_norm) = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax_loss.plot(epochs, history["train_loss"], linewidth=1.8, label="train")
    ax_loss.plot(epochs, history["val_loss"], linewidth=1.8, label="val")
    ax_loss.axvline(best_epoch, linestyle=":", color="#2ca02c", alpha=0.85, label=f"best (ep {best_epoch})")
    ax_loss.axhline(test_metrics["loss"], linestyle="--", color="gray", label=f"holdout ({test_metrics['loss']:.4f})")
    ax_loss.set_title("fashion cnn: loss"); ax_loss.set_xlabel("epoch"); ax_loss.grid(alpha=0.3); ax_loss.legend(fontsize=8)

    ax_acc.plot(epochs, history["train_acc"], linewidth=1.8, label="train")
    ax_acc.plot(epochs, history["val_acc"], linewidth=1.8, label="val")
    ax_acc.axvline(best_epoch, linestyle=":", color="#2ca02c", alpha=0.85)
    ax_acc.axhline(test_metrics["acc"], linestyle="--", color="gray", label=f"holdout ({test_metrics['acc']:.2f}%)")
    ax_acc.set_title("fashion cnn: accuracy (%)"); ax_acc.set_xlabel("epoch"); ax_acc.grid(alpha=0.3); ax_acc.legend(fontsize=8)

    ax_norm.plot(epochs, history["norm"], linewidth=1.8, color="#9467bd", label="||grad||_2")
    ax_norm.set_title("fashion cnn: grad norm"); ax_norm.set_xlabel("epoch"); ax_norm.grid(alpha=0.3); ax_norm.legend(fontsize=8)

    fig.tight_layout()
    curves_path = os.path.join(plot_dir, "training_curves.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 2. learned conv1 filters + conv/linear weight and gradient density plots
    w_params = [(i, p) for i, p in enumerate(model.parameters()) if _is_kernel_or_matrix(p)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    arr0 = np.asarray(w_params[0][1].data, dtype=np.float64).reshape(w_params[0][1].shape)
    n_f = min(16, arr0.shape[0])
    cols = int(math.ceil(math.sqrt(n_f)))
    rows = int(math.ceil(n_f / cols))
    kh, kw = arr0.shape[2], arr0.shape[3]
    mosaic = np.full((rows * (kh + 1) - 1, cols * (kw + 1) - 1), np.nan)
    for k in range(n_f):
        r, c = divmod(k, cols)
        mosaic[r * (kh + 1):r * (kh + 1) + kh, c * (kw + 1):c * (kw + 1) + kw] = arr0[k, 0]
    im = axes[0].imshow(mosaic, cmap="RdBu_r")
    axes[0].set_title(f"layer 0 filters {list(w_params[0][1].shape)}")
    axes[0].axis("off")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    for layer_idx, p in w_params[:6]:
        w_vals = np.asarray(p.data, dtype=np.float64)
        g_vals = np.asarray(p.grad, dtype=np.float64)
        bins_w = min(40, max(12, int(math.sqrt(w_vals.size))))
        hw, bw = np.histogram(w_vals, bins=bins_w, density=True)
        axes[1].plot(0.5 * (bw[:-1] + bw[1:]), hw, linewidth=1.6, label=f"L{layer_idx} {list(p.shape)} (std {w_vals.std():.2f})")
        if np.any(g_vals != 0.0):
            hg, bg = np.histogram(g_vals, bins=bins_w, density=True)
            axes[2].plot(0.5 * (bg[:-1] + bg[1:]), hg, linewidth=1.6, label=f"L{layer_idx} (std {g_vals.std():.1e})")

    axes[1].set_title("fashion cnn: weights"); axes[1].set_xlabel("value"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=7.5)
    axes[2].set_title("fashion cnn: gradients"); axes[2].set_xlabel("grad"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    diag_path = os.path.join(plot_dir, "weight_diagnostics.png")
    fig.savefig(diag_path, dpi=150)
    plt.close(fig)

    # 3. 2x5 sample grid from unseen holdout test split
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

    return curves_path, diag_path, preds_path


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
    early_stop = EarlyStopping(patience=args.patience, min_delta=1e-3)

    print(
        f"device={dev} | params={n_params:,} | "
        f"splits: train={len(x_train)}, val={len(x_val)}, holdout_test={len(x_test)} | "
        f"batch_size={args.batch_size}, lr={args.lr}, wd={args.weight_decay}, patience={args.patience}"
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "norm": []}
    total_train_s = 0.0

    for epoch in range(1, args.epochs + 1):
        tr, va = train_epoch(model, train_loader, criterion, optimizer, epoch, args.epochs, val_loader)
        total_train_s += tr["elapsed_s"]

        history["train_loss"].append(tr["loss"])
        history["train_acc"].append(tr["acc"])
        history["val_loss"].append(va["loss"])
        history["val_acc"].append(va["acc"])
        history["norm"].append(tr["norm"])

        if early_stop.step(va["loss"], model, epoch):
            print(f"early stopping triggered at epoch {epoch} (restoring best epoch {early_stop.best_epoch}, val_loss={early_stop.best_loss:.4f})")
            break

    early_stop.restore(model)

    # evaluate once on unseen holdout test set after training completes
    test_metrics, test_preds = eval_pass(model, test_loader, criterion, collect_preds=True)
    epochs_ran = len(history["train_loss"])
    avg_img_s = (epochs_ran * len(x_train)) / total_train_s
    avg_tok_s = avg_img_s * TOKENS_PER_IMAGE
    test_ms = test_metrics["elapsed_s"] * 1000.0
    us_per_img = (test_metrics["elapsed_s"] * 1e6) / test_metrics["samples"]

    curves_path, diag_path, preds_path = save_plots(
        model, history, early_stop.best_epoch, test_metrics, x_test, y_test, test_preds, args.plot_dir
    )

    print("\n--- benchmark summary ---")
    print(f"best epoch / epochs ran:     {early_stop.best_epoch} / {epochs_ran}")
    print(f"train throughput:            {avg_img_s:.1f} img/s ({avg_tok_s:,.0f} tok/s, {total_train_s:.2f} s total)")
    print(f"best val loss / acc:         {history['val_loss'][early_stop.best_epoch - 1]:.4f} / {history['val_acc'][early_stop.best_epoch - 1]:.2f}%")
    print(f"holdout test loss / acc:     {test_metrics['loss']:.4f} / {test_metrics['acc']:.2f}%")
    print(f"holdout inference latency:   {test_ms:.2f} ms ({us_per_img:.1f} us/image)")
    print(f"saved plots:                 {curves_path}, {diag_path}, {preds_path}")


if __name__ == "__main__":
    main()
