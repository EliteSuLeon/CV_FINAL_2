"""PointNet ModelNet40 classification training, ported from the official train.py.

Usage (from the project root):
    python src/train.py --mode small            # pipeline test, a few minutes
    python src/train.py --mode full             # original setup, 250 epochs
    python src/train.py --mode full --seed 1    # additional seed

Re-running the same command resumes from <out_dir>/checkpoint_last.pt.

Original behaviour reproduced (charlesq34/pointnet train.py):
  * 1024 points = first 1024 of the 2048 stored points
  * per epoch: shuffle file order, shuffle shapes within each file,
    floor(file_size / 32) batches per file (remainder dropped)
  * per batch: random Y rotation, then jitter (sigma 0.01, clip 0.05)
  * Adam, lr = max(1e-5, 0.001 * 0.7^floor(step*32/200000)), staircase
  * bn_decay = min(0.99, 1 - 0.5 * 0.5^floor(step*32/200000))
  * loss = CE + 0.001 * l2_loss(A A^T - I)
  * test-set evaluation after every epoch (drop remainder per file, batch 32)
  * 250 epochs, batch size 32

Additions that do not change training (needed for Colab / the report):
  * fixed seeds, checkpoint every epoch for resuming
  * an extra evaluation on ALL 2468 test shapes (no dropped remainder)
  * metrics.csv, timing and peak-VRAM logging
"""
import argparse
import csv
import json
import os
import platform
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provider  # noqa: E402
from model import build_model, count_params, get_loss, set_bn_decay  # noqa: E402

NUM_CLASSES = 40

MODE_PRESETS = {
    # Original setup.
    "full": dict(max_epoch=250, train_shapes_per_file=None, test_shapes_per_file=None),
    # Pipeline test: same code path, fewer epochs and shapes. Numbers are NOT comparable.
    "small": dict(max_epoch=3, train_shapes_per_file=256, test_shapes_per_file=128),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=list(MODE_PRESETS), default="small")
    p.add_argument("--model", default="pointnet_cls",
                   help="pointnet_cls (full) or pointnet_cls_basic (vanilla)")
    p.add_argument("--data_dir", default="/content/data/modelnet40_ply_hdf5_2048")
    p.add_argument("--out_root", default="runs")
    p.add_argument("--run_name", default=None, help="default: <mode>_<model>_seed<seed>")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_point", type=int, default=1024)
    p.add_argument("--max_epoch", type=int, default=None, help="override the mode preset")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=0.001)
    p.add_argument("--decay_step", type=int, default=200000)
    p.add_argument("--decay_rate", type=float, default=0.7)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--deterministic", type=int, default=1)
    p.add_argument("--verbose", type=int, default=0, help="1: also print per-file train stats")
    return p.parse_args()


# ---------------------------------------------------------------- schedules
BN_INIT_DECAY = 0.5
BN_DECAY_DECAY_RATE = 0.5
BN_DECAY_CLIP = 0.99


def get_learning_rate(step, a):
    lr = a.learning_rate * a.decay_rate ** ((step * a.batch_size) // a.decay_step)
    return max(lr, 0.00001)  # CLIP THE LEARNING RATE!


def get_bn_decay(step, a):
    bn_momentum = BN_INIT_DECAY * BN_DECAY_DECAY_RATE ** ((step * a.batch_size) // a.decay_step)
    return min(BN_DECAY_CLIP, 1 - bn_momentum)


# ---------------------------------------------------------------- utilities
def set_seed(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def env_info():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_total_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    try:
        import h5py
        info["h5py"] = h5py.__version__
    except Exception:  # pragma: no cover
        pass
    return info


class Logger:
    def __init__(self, path, verbose=False):
        self.f = open(path, "a")
        self.verbose = verbose

    def __call__(self, s, detail=False):
        """detail=True lines (per-file stats, as in the original) go to the file only,
        unless --verbose 1, so the Colab output stays readable for 250 epochs."""
        self.f.write(s + "\n")
        self.f.flush()
        if self.verbose or not detail:
            print(s, flush=True)


def load_split(files, num_point, shapes_per_file):
    """Load all h5 files once (data is small: ~420 MB for 2048 pts, ~210 MB for 1024)."""
    out = []
    for fn in files:
        data, label = provider.load_h5(fn)
        data = data[:, 0:num_point, :].astype(np.float32)
        label = np.squeeze(label).astype(np.int64)
        if shapes_per_file is not None:
            data, label = data[:shapes_per_file], label[:shapes_per_file]
        out.append((data, label))
    return out


# ---------------------------------------------------------------- train / eval
def train_one_epoch(model, optimizer, train_data, rng, a, state, device, log):
    model.train()
    file_idxs = np.arange(len(train_data))
    rng.shuffle(file_idxs)
    ep_correct = ep_seen = 0
    ep_loss = ep_cls = ep_reg = 0.0
    ep_batches = 0
    for fn in range(len(train_data)):
        log(f"----{fn}-----", detail=True)
        data, label = train_data[file_idxs[fn]]
        data, label, _ = provider.shuffle_data(data, label, rng)
        num_batches = data.shape[0] // a.batch_size
        total_correct = total_seen = 0
        loss_sum = 0.0
        for b in range(num_batches):
            s, e = b * a.batch_size, (b + 1) * a.batch_size
            rotated = provider.rotate_point_cloud(data[s:e], rng)
            jittered = provider.jitter_point_cloud(rotated, rng)
            pts = torch.from_numpy(jittered.astype(np.float32)).to(device, non_blocking=True)
            lbl = torch.from_numpy(label[s:e]).to(device, non_blocking=True)

            step = state["step"]
            lr = get_learning_rate(step, a)
            for g in optimizer.param_groups:
                g["lr"] = lr
            set_bn_decay(model, get_bn_decay(step, a))

            logits, end_points = model(pts)
            loss, cls_loss, reg_loss = get_loss(logits, lbl, end_points)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            state["step"] += 1

            pred = logits.argmax(1)
            correct = (pred == lbl).sum().item()
            total_correct += correct
            total_seen += a.batch_size
            loss_sum += loss.item()
            ep_cls += cls_loss.item()
            ep_reg += reg_loss.item()
        if num_batches > 0:
            log(f"mean loss: {loss_sum / float(num_batches):f}", detail=True)
            log(f"accuracy: {total_correct / float(total_seen):f}", detail=True)
        ep_correct += total_correct
        ep_seen += total_seen
        ep_loss += loss_sum
        ep_batches += num_batches
    return dict(train_loss=ep_loss / max(ep_batches, 1),
                train_cls_loss=ep_cls / max(ep_batches, 1),
                train_reg_loss=ep_reg / max(ep_batches, 1),
                train_acc=ep_correct / max(ep_seen, 1),
                train_batches=ep_batches)


@torch.no_grad()
def eval_one_epoch(model, test_data, a, device, drop_remainder=True):
    """drop_remainder=True reproduces the original (floor(file_size/32) batches per file)."""
    model.eval()
    total_correct = total_seen = 0
    loss_sum = 0.0
    seen_class = np.zeros(NUM_CLASSES)
    correct_class = np.zeros(NUM_CLASSES)
    for data, label in test_data:
        n = data.shape[0]
        num_batches = n // a.batch_size if drop_remainder else int(np.ceil(n / a.batch_size))
        for b in range(num_batches):
            s, e = b * a.batch_size, min((b + 1) * a.batch_size, n)
            pts = torch.from_numpy(data[s:e]).to(device)
            lbl = torch.from_numpy(label[s:e]).to(device)
            logits, end_points = model(pts)
            loss, _, _ = get_loss(logits, lbl, end_points)
            pred = logits.argmax(1).cpu().numpy()
            l_np = label[s:e]
            total_correct += int((pred == l_np).sum())
            total_seen += e - s
            loss_sum += loss.item() * (e - s)
            for i in range(e - s):
                seen_class[l_np[i]] += 1
                correct_class[l_np[i]] += int(pred[i] == l_np[i])
    valid = seen_class > 0
    return dict(loss=loss_sum / max(total_seen, 1),
                acc=total_correct / max(total_seen, 1),
                class_acc=float(np.mean(correct_class[valid] / seen_class[valid])),
                seen=total_seen)


def save_checkpoint(path, model, optimizer, state, rng, epoch, best):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": state["step"],
        "epoch": epoch,
        "best": best,
        "np_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "py_rng": random.getstate(),
    }, tmp)
    os.replace(tmp, path)  # atomic: a disconnect never leaves a half-written checkpoint


def main():
    a = parse_args()
    preset = MODE_PRESETS[a.mode]
    max_epoch = a.max_epoch if a.max_epoch is not None else preset["max_epoch"]
    run_name = a.run_name or f"{a.mode}_{a.model}_seed{a.seed}"
    out_dir = os.path.join(a.out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)

    set_seed(a.seed, a.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = Logger(os.path.join(out_dir, "log_train.txt"), verbose=bool(a.verbose))

    cfg = dict(vars(a), max_epoch=max_epoch, run_name=run_name, **{
        k: v for k, v in preset.items() if k != "max_epoch"})
    log(str(cfg))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "env.json"), "w") as f:
        json.dump(env_info(), f, indent=2)

    train_files = provider.get_data_files(os.path.join(a.data_dir, "train_files.txt"), a.data_dir)
    test_files = provider.get_data_files(os.path.join(a.data_dir, "test_files.txt"), a.data_dir)
    train_data = load_split(train_files, a.num_point, preset["train_shapes_per_file"])
    test_data = load_split(test_files, a.num_point, preset["test_shapes_per_file"])
    n_train = sum(d.shape[0] for d, _ in train_data)
    n_test = sum(d.shape[0] for d, _ in test_data)
    log(f"train shapes: {n_train} in {len(train_data)} files {[d.shape[0] for d, _ in train_data]}")
    log(f"test shapes:  {n_test} in {len(test_data)} files {[d.shape[0] for d, _ in test_data]}")

    model = build_model(a.model, NUM_CLASSES).to(device)
    log(f"model {a.model}: {count_params(model):,} parameters")
    # TF AdamOptimizer defaults: beta1=0.9, beta2=0.999, epsilon=1e-8.
    optimizer = torch.optim.Adam(model.parameters(), lr=a.learning_rate,
                                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    rng = np.random.default_rng(a.seed)
    state = {"step": 0}
    start_epoch = 0
    best = {"acc": -1.0, "epoch": -1}
    ckpt_last = os.path.join(out_dir, "checkpoint_last.pt")
    if os.path.exists(ckpt_last) and not a.no_resume:
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        state["step"] = ck["step"]
        start_epoch = ck["epoch"] + 1
        best = ck["best"]
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        random.setstate(ck["py_rng"])
        log(f"RESUMED from {ckpt_last}: epoch {start_epoch}, step {state['step']}")

    metrics_path = os.path.join(out_dir, "metrics.csv")
    fields = ["epoch", "step", "lr", "bn_decay", "train_loss", "train_cls_loss", "train_reg_loss",
              "train_acc", "eval_loss", "eval_acc", "eval_class_acc", "eval_seen",
              "evalall_acc", "evalall_class_acc", "evalall_seen", "epoch_time_s", "peak_mem_mb"]
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    for epoch in range(start_epoch, max_epoch):
        log(f"**** EPOCH {epoch:03d} ****")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tr = train_one_epoch(model, optimizer, train_data, rng, a, state, device, log)
        ev = eval_one_epoch(model, test_data, a, device, drop_remainder=True)
        ev_all = eval_one_epoch(model, test_data, a, device, drop_remainder=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0

        log(f"eval mean loss: {ev['loss']:f}")
        log(f"eval accuracy: {ev['acc']:f}")
        log(f"eval avg class acc: {ev['class_acc']:f}")
        log(f"[all {ev_all['seen']} test shapes] accuracy: {ev_all['acc']:f}  "
            f"avg class acc: {ev_all['class_acc']:f}")
        log(f"epoch time: {dt:.1f}s  peak VRAM: {peak:.0f} MB  "
            f"lr: {get_learning_rate(state['step'] - 1, a):.6g}  "
            f"bn_decay: {get_bn_decay(state['step'] - 1, a):.5f}")

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, state["step"], get_learning_rate(state["step"] - 1, a),
                get_bn_decay(state["step"] - 1, a), tr["train_loss"], tr["train_cls_loss"],
                tr["train_reg_loss"], tr["train_acc"], ev["loss"], ev["acc"], ev["class_acc"],
                ev["seen"], ev_all["acc"], ev_all["class_acc"], ev_all["seen"], round(dt, 2),
                round(peak, 1)])

        # Best-on-test is NOT part of the original protocol; kept only to report U2.
        if ev["acc"] > best["acc"]:
            best = {"acc": ev["acc"], "epoch": epoch}
            torch.save(model.state_dict(), os.path.join(out_dir, "model_best_test.pt"))
        # Original: save every 10 epochs (overwriting model.ckpt).
        if epoch % 10 == 0:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
            log(f"Model saved in file: {os.path.join(out_dir, 'model.pt')}")
        save_checkpoint(ckpt_last, model, optimizer, state, rng, epoch, best)

    torch.save(model.state_dict(), os.path.join(out_dir, "model_final.pt"))
    log(f"DONE. final model: {os.path.join(out_dir, 'model_final.pt')}; "
        f"best test acc {best['acc']:.4f} at epoch {best['epoch']}")


if __name__ == "__main__":
    main()
