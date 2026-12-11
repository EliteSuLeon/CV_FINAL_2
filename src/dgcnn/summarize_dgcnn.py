"""Parse the official DGCNN run.log (+ eval logs, GPU monitor) -> metrics.csv, curves.png, summary.md.

    python summarize_dgcnn.py --runs_dir <CV_Final_2/runs_dgcnn> --run_name <exp_name> --out_dir <results/dgcnn>
"""
import argparse
import csv
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER = {1024: {"overall_acc": 0.929, "class_acc": 0.902}, 2048: {"overall_acc": 0.935, "class_acc": 0.907}}
NUM = r"([-\d.eE+]+|nan)"


def parse_train_log(path):
    ep = {}
    for line in open(path):
        m = re.match(rf"Train (\d+), loss: {NUM}, train acc: {NUM}, train avg acc: {NUM}", line)
        if m:
            e = int(m.group(1))
            ep.setdefault(e, {})
            ep[e].update(train_loss=float(m.group(2)), train_acc=float(m.group(3)),
                         train_class_acc=float(m.group(4)))
        m = re.match(rf"Test (\d+), loss: {NUM}, test acc: {NUM}, test avg acc: {NUM}", line)
        if m:
            e = int(m.group(1))
            ep.setdefault(e, {})
            ep[e].update(test_loss=float(m.group(2)), test_acc=float(m.group(3)),
                         test_class_acc=float(m.group(4)))
            for key, pat in [("lr", rf"lr: {NUM}"), ("epoch_time_s", rf"epoch time: {NUM}s"),
                             ("peak_mem_mb", rf"peak mem: {NUM} MB")]:
                mm = re.search(pat, line)
                if mm:
                    ep[e][key] = float(mm.group(1))
    return [dict(epoch=e, **ep[e]) for e in sorted(ep) if "test_acc" in ep[e]]


def parse_eval_log(path):
    if not os.path.exists(path):
        return None
    res = None
    for line in open(path):
        m = re.search(rf"Test :: test acc: {NUM}, test avg acc: {NUM}", line)
        if m:
            res = {"overall_acc": float(m.group(1)), "class_acc": float(m.group(2))}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--num_points", type=int, default=1024)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    run_dir = os.path.join(a.runs_dir, a.run_name)
    out = os.path.join(a.out_dir, a.run_name)
    os.makedirs(out, exist_ok=True)
    paper = PAPER.get(a.num_points, {})

    E = parse_train_log(os.path.join(run_dir, "run.log"))
    assert E, "no finished epoch in run.log"
    keys = ["epoch", "train_loss", "train_acc", "train_class_acc", "test_loss", "test_acc",
            "test_class_acc", "lr", "epoch_time_s", "peak_mem_mb"]
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for e in E:
            w.writerow({k: e.get(k) for k in keys})

    x = [e["epoch"] for e in E]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].plot(x, [e.get("train_loss") for e in E], label="train loss (label-smoothed CE)")
    ax[0].plot(x, [e["test_loss"] for e in E], label="test loss")
    ax[0].set_xlabel("epoch"); ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(x, [e.get("train_acc") for e in E], label="train acc")
    ax[1].plot(x, [e["test_acc"] for e in E], label="test overall acc")
    ax[1].plot(x, [e["test_class_acc"] for e in E], label="test mean class acc", alpha=0.7)
    if paper:
        ax[1].axhline(paper["overall_acc"], ls="--", c="k", lw=1, label="paper overall acc")
    ax[1].set_ylim(0, 1); ax[1].set_xlabel("epoch"); ax[1].set_title("accuracy"); ax[1].legend()
    if all("lr" in e for e in E):
        ax[2].plot(x, [e["lr"] for e in E]); ax[2].set_yscale("log")
    ax[2].set_xlabel("epoch"); ax[2].set_title("learning rate")
    fig.suptitle(a.run_name + " (official DGCNN PyTorch code)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"), dpi=130)

    last, best = E[-1], max(E, key=lambda e: e["test_acc"])
    ev_best = parse_eval_log(os.path.join(a.runs_dir, a.run_name + "_eval_best", "run.log"))
    ev_last = parse_eval_log(os.path.join(a.runs_dir, a.run_name + "_eval_last", "run.log"))
    ev_pre = parse_eval_log(os.path.join(a.runs_dir, f"pretrained_{a.num_points}_eval", "run.log"))
    times = [e["epoch_time_s"] for e in E if "epoch_time_s" in e]
    mems = [e["peak_mem_mb"] for e in E if "peak_mem_mb" in e]
    summary = dict(run=a.run_name, epochs_logged=len(E), paper=paper,
                   final_epoch=last["epoch"], final_epoch_test_acc=last["test_acc"],
                   final_epoch_test_class_acc=last["test_class_acc"],
                   best_epoch=best["epoch"], best_epoch_test_acc=best["test_acc"],
                   best_epoch_test_class_acc=best["test_class_acc"],
                   eval_model_t7_best=ev_best, eval_model_last=ev_last, eval_pretrained=ev_pre,
                   mean_epoch_time_s=sum(times) / len(times) if times else None,
                   total_train_time_h=sum(times) / 3600 if times else None,
                   peak_mem_mb=max(mems) if mems else None)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)

    pct = lambda v: "–" if v is None else f"{100 * v:.1f} %"  # noqa: E731
    g = lambda d, k: None if d is None else d.get(k)  # noqa: E731
    md = [f"# {a.run_name}", "", "| Result | Overall acc | Mean class acc |", "|---|---|---|",
          f"| **Paper** (Table 2, {a.num_points} pts) | {pct(paper.get('overall_acc'))} | {pct(paper.get('class_acc'))} |",
          f"| Pretrained `model.{a.num_points}.t7` (authors' weights, your data) | {pct(g(ev_pre, 'overall_acc'))} | {pct(g(ev_pre, 'class_acc'))} |",
          f"| Your run, final epoch {last['epoch']} | {pct(last['test_acc'])} | {pct(last['test_class_acc'])} |",
          f"| Your run, best test epoch {best['epoch']} (= `model.t7`, as the original saves) | {pct(best['test_acc'])} | {pct(best['test_class_acc'])} |"]
    if ev_best:
        md.append(f"| `--eval` of `model.t7` | {pct(ev_best['overall_acc'])} | {pct(ev_best['class_acc'])} |")
    if ev_last:
        md.append(f"| `--eval` of `model_last.t7` | {pct(ev_last['overall_acc'])} | {pct(ev_last['class_acc'])} |")
    if times:
        md += ["", f"Mean epoch time {summary['mean_epoch_time_s']:.1f} s, total {summary['total_train_time_h']:.2f} h, "
                   f"peak allocated GPU memory {summary['peak_mem_mb']:.0f} MB"]
    md += ["", "![curves](curves.png)"]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
