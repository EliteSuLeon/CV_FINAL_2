"""Ablation test 4 + paper Table 3.

Part A: k-NN memory/time scaling of DGCNN training steps (official training step: SGD momentum 0.9,
        wd 1e-4, label-smoothed CE) for N in {512, 1024, 2048} x k in {10, 20, 40} at batch 32;
        for settings that run out of memory, the largest batch that fits.
Part B: Table 3 for DGCNN and PointNet with / without T-Net: parameters, weight size, checkpoint
        file sizes (weights only / + SGD momentum / + Adam state), forward time at batch 1/16/32.
Untrained weights: memory, time and size do not depend on the weight values.

    python run_benchmark.py --repo /content/dgcnn --port_dir ... --out_dir results/ablation [--quick]
"""
import argparse
import csv
import gc
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_lib as L  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CUDA = torch.cuda.is_available()
OOM = (torch.cuda.OutOfMemoryError,) if CUDA else ()


def sync():
    if CUDA:
        torch.cuda.synchronize()


def cal_loss(pred, gold, eps=0.2):
    """Official util.cal_loss (label smoothing 0.2)."""
    n_class = pred.size(1)
    one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
    one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
    return -(one_hot * torch.nn.functional.log_softmax(pred, dim=1)).sum(dim=1).mean()


def train_step_bench(repo, N, k, B, steps, warmup):
    torch.manual_seed(0)
    net = L.build_dgcnn(repo, k).to(L.DEV).train()
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    x = torch.rand(B, 3, N, device=L.DEV) * 2 - 1
    y = torch.randint(0, 40, (B,), device=L.DEV)
    if CUDA:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warmup + steps):
        sync(); t0 = time.perf_counter()
        opt.zero_grad()
        loss = cal_loss(net(x), y)
        loss.backward()
        opt.step()
        sync()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**20 if CUDA else float("nan")
    return float(np.median(times)), peak


def free_gpu():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


def attempt(rows, repo, N, k, B, steps, warm, label="ok"):
    """One benchmark setting; returns False on out-of-memory (memory is released before returning)."""
    msg = None
    try:
        t, mem = train_step_bench(repo, N, k, B, steps, warm)
    except OOM as e:
        msg = str(e).splitlines()[0][:120]
    if msg is not None:
        free_gpu()
        rows.append(dict(N=N, k=k, batch=B, status="OOM", step_s=None, peak_mem_mb=None, est_epoch_min=None))
        print(f"N={N:5d} k={k:3d} B={B:3d}: OUT OF MEMORY ({msg})")
        return False
    rows.append(dict(N=N, k=k, batch=B, status=label, step_s=t, peak_mem_mb=mem, est_epoch_min=t * (9840 // B) / 60))
    print(f"N={N:5d} k={k:3d} B={B:3d}: {t:.3f} s/step, peak {mem:.0f} MB" + ("" if label == "ok" else f"  [{label}]"))
    free_gpu()
    return True


@torch.no_grad()
def forward_time(net, kind, N, B, reps, warmup):
    x = torch.rand(B, N, 3, device=L.DEV) * 2 - 1
    if kind == "dgcnn":
        x = x.permute(0, 2, 1).contiguous()
    times = []
    for i in range(warmup + reps):
        sync(); t0 = time.perf_counter()
        net(x)
        sync()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def file_mb(obj):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    torch.save(obj, path)
    s = os.path.getsize(path) / 1e6
    os.remove(path)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--port_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    print("device:", torch.cuda.get_device_name(0) if CUDA else "CPU (memory numbers unavailable)")

    # ---------------- Part A: k-NN scaling
    Ns = [256, 512] if a.quick else [512, 1024, 2048]
    ks = [10, 20] if a.quick else [10, 20, 40]
    B0 = 4 if a.quick else 32
    fallback = [2] if a.quick else [24, 16, 12, 8, 4, 2]
    steps, warm = (2, 1) if a.quick else (5, 2)
    rows = []
    for N in Ns:
        for k in ks:
            ok = attempt(rows, a.repo, N, k, B0, steps, warm)
            if not ok:  # retry outside the except block, so the failed step's tensors are freed first
                for B in fallback:
                    if attempt(rows, a.repo, N, k, B, steps, warm, label="ok (largest fitting batch)"):
                        break
    with open(os.path.join(a.out_dir, "knn_scaling.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    main_rows = [r for r in rows if r["batch"] == B0]
    for k in ks:
        r = [x for x in main_rows if x["k"] == k]
        ax[0].plot([x["N"] for x in r], [x["peak_mem_mb"] / 1024 if x["status"] == "ok" else np.nan for x in r], "o-", label=f"k={k}")
        ax[1].plot([x["N"] for x in r], [x["step_s"] if x["status"] == "ok" else np.nan for x in r], "o-", label=f"k={k}")
        for x in r:
            if x["status"] == "OOM":
                ax[0].annotate("OOM", (x["N"], 15), ha="center", color="red")
    if CUDA:
        ax[0].axhline(torch.cuda.get_device_properties(0).total_memory / 2**30, ls="--", c="red", lw=1, label="GPU memory")
    ax[0].set_title(f"peak allocated memory per training step (batch {B0})"); ax[0].set_ylabel("GiB")
    ax[1].set_title(f"time per training step (batch {B0})"); ax[1].set_ylabel("s")
    for x_ in ax:
        x_.set_xlabel("number of points N"); x_.set_xscale("log", base=2); x_.set_xticks(Ns)
        x_.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); x_.grid(alpha=.3); x_.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "knn_scaling.png"), dpi=130); plt.close(fig)

    # ---------------- Part B: Table 3
    paper = {"DGCNN": (21, 27.2), "PointNet with T-Net": (40, 16.6), "PointNet without T-Net": (9.4, 6.8)}
    nets = [("DGCNN", "dgcnn", L.build_dgcnn(a.repo, 20)),
            ("PointNet with T-Net", "pointnet", L.build_pointnet(a.port_dir, "pointnet_cls")),
            ("PointNet without T-Net", "pointnet", L.build_pointnet(a.port_dir, "pointnet_cls_basic"))]
    batches = [1, 2] if a.quick else [1, 16, 32]
    reps, warm = (2, 1) if a.quick else (30, 10)
    trows = []
    for name, kind, net in nets:
        net = net.to(L.DEV)
        n_par = sum(p.numel() for p in net.parameters())
        sd_mb = file_mb(net.state_dict())
        sgd = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
        adam = torch.optim.Adam(net.parameters(), lr=1e-3)
        net.train()
        x = torch.rand(2, 1024, 3, device=L.DEV)
        for o in (sgd, adam):  # one step so the optimizer state buffers exist
            o.zero_grad()
            out = net(x.permute(0, 2, 1)) if kind == "dgcnn" else net(x)[0]
            out.sum().backward(); o.step()
        sgd_mb = file_mb({"model": net.state_dict(), "opt": sgd.state_dict()})
        adam_mb = file_mb({"model": net.state_dict(), "opt": adam.state_dict()})
        net.eval()
        times = {B: forward_time(net, kind, 1024, B, reps, warm) for B in batches}
        row = dict(model=name, params=n_par, fp32_weights_MB=n_par * 4 / 1e6, state_dict_file_MB=sd_mb,
                   with_sgd_momentum_MB=sgd_mb, with_adam_MB=adam_mb,
                   paper_size_MB=paper[name][0], paper_time_ms=paper[name][1])
        for B in batches:
            row[f"fwd_ms_batch{B}"] = times[B]
            row[f"fwd_ms_per_shape_batch{B}"] = times[B] / B
        trows.append(row)
        print(f"{name}: {n_par:,} params, state_dict {sd_mb:.1f} MB, +SGD {sgd_mb:.1f} MB, +Adam {adam_mb:.1f} MB | "
              + ", ".join(f"B={B}: {times[B]:.2f} ms" for B in batches))
        del net, sgd, adam
    with open(os.path.join(a.out_dir, "table3_complexity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0].keys())); w.writeheader(); w.writerows(trows)

    # ---------------- markdown
    md = ["## k-NN memory / time scaling (training step, official optimizer and loss)", "",
          "| N | k | batch | status | time/step (s) | peak allocated memory (MB) | est. epoch (min) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v, fmt: "–" if v is None else fmt.format(v)  # noqa: E731
        md.append(f"| {r['N']} | {r['k']} | {r['batch']} | {r['status']} | {f(r['step_s'], '{:.3f}')} | "
                  f"{f(r['peak_mem_mb'], '{:.0f}')} | {f(r['est_epoch_min'], '{:.1f}')} |")
    md += ["", "Estimated epoch time = time/step × floor(9840 / batch), training steps only (no data loading, no test pass).",
           "", "![knn scaling](knn_scaling.png)", "", "## Table 3: model complexity", "",
           "| Model | Params | fp32 weights (MB) | state_dict file (MB) | + SGD momentum (MB) | + Adam state (MB) | "
           "**Paper size (MB)** | " + " | ".join(f"fwd ms, batch {B}" for B in batches) + " | **Paper time (ms)** |",
           "|---|---|---|---|---|---|---|" + "---|" * len(batches) + "---|"]
    for r in trows:
        md.append(f"| {r['model']} | {r['params']:,} | {r['fp32_weights_MB']:.1f} | {r['state_dict_file_MB']:.1f} | "
                  f"{r['with_sgd_momentum_MB']:.1f} | {r['with_adam_MB']:.1f} | {r['paper_size_MB']} | "
                  + " | ".join(f"{r[f'fwd_ms_batch{B}']:.2f}" for B in batches) + f" | {r['paper_time_ms']} |")
    md += ["", "Paper: GPU, batch size and timing protocol for Table 3 are not stated. Forward time here: median of "
               f"{reps} runs after {warm} warm-up runs, 1024 points, eval mode, `torch.no_grad()`, CUDA-synchronised.",
           "Size hypothesis: the paper's sizes are ≈ 3 × fp32 weights, as a checkpoint holding weights + 2 Adam moment "
           "buffers would be. Compare the '+ Adam state' column with the paper column.", ""]
    L.write_md(os.path.join(a.out_dir, "summary_benchmark.md"), md)


if __name__ == "__main__":
    main()
