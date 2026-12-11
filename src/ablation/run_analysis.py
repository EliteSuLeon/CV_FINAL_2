"""Per-class accuracy, confusion matrix and failure cases for every available model.

    python run_analysis.py --repo ... --data_dir ... --runs_dgcnn ... --runs_pointnet ... --port_dir ...
        --dgcnn_run dgcnn_1024pts_k20_full --out_dir results/ablation [--quick]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_lib as L  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_").lower()


def main():
    p = argparse.ArgumentParser()
    for a in ["repo", "data_dir", "runs_dgcnn", "runs_pointnet", "port_dir", "dgcnn_run", "out_dir"]:
        p.add_argument("--" + a, required=True)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--include_best", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    names = L.shape_names(a.data_dir)
    pts, lab = L.load_test(a.data_dir, 1024, 64 if a.quick else None)
    counts = np.bincount(lab, minlength=40)

    per_class, results = {}, []
    for name, loader in L.available_models(a.repo, a.runs_dgcnn, a.runs_pointnet, a.port_dir,
                                           a.dgcnn_run, a.include_best):
        m = loader()
        logits = m.logits(pts)
        oa, macc, pred = L.metrics(logits, lab)
        results.append((name, oa, macc))
        cm = np.zeros((40, 40), dtype=int)
        np.add.at(cm, (lab, pred), 1)
        per_class[name] = np.array([cm[c, c] / counts[c] if counts[c] else np.nan for c in range(40)])
        np.savetxt(os.path.join(a.out_dir, f"confusion_{slug(name)}.csv"), cm, fmt="%d", delimiter=",")

        # confusion matrix (row-normalised)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(40)); ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_yticks(range(40)); ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{name}: confusion matrix (row-normalised), OA {100*oa:.1f} %, mean class acc {100*macc:.1f} %")
        fig.colorbar(im, fraction=0.046); fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, f"confusion_{slug(name)}.png"), dpi=120); plt.close(fig)

        # failure cases: up to 12 misclassified shapes, most confident mistakes first
        prob = np.exp(logits - logits.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
        wrong = np.where(pred != lab)[0]
        wrong = wrong[np.argsort(-prob[wrong, pred[wrong]])][:12]
        if len(wrong):
            fig = plt.figure(figsize=(16, 9))
            for j, i in enumerate(wrong):
                ax = fig.add_subplot(3, 4, j + 1, projection="3d")
                v = pts[i]
                ax.scatter(v[:, 0], v[:, 2], v[:, 1], s=1.5, c=v[:, 1], cmap="viridis")
                ax.set_title(f"#{i}: {names[lab[i]]} → {names[pred[i]]} ({100*prob[i, pred[i]]:.0f} %)", fontsize=8)
                ax.set_axis_off(); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
            fig.suptitle(f"{name}: most confident misclassifications (true → predicted, confidence)")
            fig.tight_layout()
            fig.savefig(os.path.join(a.out_dir, f"failures_{slug(name)}.png"), dpi=110); plt.close(fig)
        del m

    model_names = list(per_class)
    with open(os.path.join(a.out_dir, "per_class_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "n_test"] + model_names)
        for c in range(40):
            w.writerow([names[c], counts[c]] + [f"{per_class[n][c]:.4f}" for n in model_names])

    # per-class comparison plot
    fig, ax = plt.subplots(figsize=(16, 4.5))
    wdt = 0.8 / max(len(model_names), 1)
    for j, n in enumerate(model_names):
        ax.bar(np.arange(40) + j * wdt, per_class[n], wdt, label=n)
    ax.set_xticks(np.arange(40) + 0.4 - wdt / 2); ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_ylabel("per-class accuracy"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, ncol=3); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "per_class_accuracy.png"), dpi=120); plt.close(fig)

    md = ["## Per-class accuracy and failure cases", "", "| Model | OA | Mean class acc |", "|---|---|---|"]
    md += [f"| {n} | {100*oa:.2f} % | {100*macc:.2f} % |" for n, oa, macc in results]
    ref = model_names[0] if model_names else None
    if ref:
        worst = np.argsort(per_class[ref])[:10]
        md += ["", f"Ten hardest classes for **{ref}** (n = test shapes):", "",
               "| Class | n | " + " | ".join(model_names) + " |", "|---|---|" + "---|" * len(model_names)]
        for c in worst:
            md.append(f"| {names[c]} | {counts[c]} | " + " | ".join(f"{100*per_class[n][c]:.0f} %" for n in model_names) + " |")
        md += ["", "The gap between overall and mean class accuracy comes from small classes with low accuracy "
                   "(each counts 1/40 in the mean class accuracy regardless of its size).", "",
               "![per class](per_class_accuracy.png)", ""]
        md += [f"![confusion {n}](confusion_{slug(n)}.png)\n\n![failures {n}](failures_{slug(n)}.png)\n" for n in model_names]
    L.write_md(os.path.join(a.out_dir, "summary_analysis.md"), md)


if __name__ == "__main__":
    main()
