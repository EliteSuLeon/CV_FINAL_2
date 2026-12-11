"""Ablation tests 1-3 (track 3D-1): permutation invariance, Y-axis / SO(3) rotation, point dropout.
All tests change only the TEST data; no training. Runs on every model whose weights exist.

    python run_robustness.py --repo /content/dgcnn --data_dir ... --runs_dgcnn ... --runs_pointnet ...
        --port_dir ... --dgcnn_run dgcnn_1024pts_k20_full --out_dir results/ablation [--quick]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_lib as L  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    for a in ["repo", "data_dir", "runs_dgcnn", "runs_pointnet", "port_dir", "dgcnn_run", "out_dir"]:
        p.add_argument("--" + a, required=True)
    p.add_argument("--quick", action="store_true", help="tiny settings for a pipeline test")
    p.add_argument("--include_best", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    max_shapes = 64 if a.quick else None
    angles = [0, 90, 180] if a.quick else list(range(0, 360, 15))
    so3_seeds = [0] if a.quick else [0, 1, 2, 3, 4]
    perm_seeds = [0, 1] if a.quick else list(range(10))
    n_points = [1024, 512, 128] if a.quick else [1024, 768, 512, 384, 256, 128]
    drop_seeds = [0] if a.quick else [0, 1, 2]

    pts, lab = L.load_test(a.data_dir, 1024, max_shapes)
    print(f"test set: {len(lab)} shapes, device {L.DEV}")
    models = L.available_models(a.repo, a.runs_dgcnn, a.runs_pointnet, a.port_dir, a.dgcnn_run, a.include_best)

    perm_rows, roty_rows, so3_rows, drop_rows = [], [], [], []
    for name, loader in models:
        t0 = time.time()
        m = loader()
        base = m.logits(pts)
        oa0, macc0, pred0 = L.metrics(base, lab)
        print(f"\n=== {name}: clean OA {oa0:.4f}, mean class acc {macc0:.4f}")

        # 1) permutation invariance
        for s in perm_seeds:
            lg = m.logits(L.permute(pts, s))
            oa, macc, pred = L.metrics(lg, lab)
            perm_rows.append(dict(model=name, seed=s, oa=oa, macc=macc,
                                  pred_changed=float((pred != pred0).mean()),
                                  max_abs_logit_diff=float(np.abs(lg - base).max())))
        r = [x for x in perm_rows if x["model"] == name]
        print(f"  permutation: OA {np.mean([x['oa'] for x in r]):.4f} ± {np.std([x['oa'] for x in r]):.4f}, "
              f"predictions changed {100 * max(x['pred_changed'] for x in r):.3f} % (max), "
              f"max |dlogit| {max(x['max_abs_logit_diff'] for x in r):.2e}")

        # 2a) rotation about Y
        for ang in angles:
            oa, macc, _ = L.metrics(m.logits(L.rot_y(pts, np.deg2rad(ang))), lab)
            roty_rows.append(dict(model=name, angle_deg=ang, oa=oa, macc=macc))
        print("  Y rotation OA: " + ", ".join(f"{x['angle_deg']}°:{x['oa']:.3f}"
                                             for x in roty_rows if x["model"] == name and x["angle_deg"] % 90 == 0))

        # 2b) random SO(3)
        for s in so3_seeds:
            oa, macc, _ = L.metrics(m.logits(L.rot_so3(pts, s)), lab)
            so3_rows.append(dict(model=name, seed=s, oa=oa, macc=macc))
        r = [x["oa"] for x in so3_rows if x["model"] == name]
        print(f"  SO(3): OA {np.mean(r):.4f} ± {np.std(r):.4f}")

        # 3) point dropout (test time only), random and furthest-point sampling
        for n in n_points:
            for method in ["random", "fps"]:
                for s in (drop_seeds if method == "random" else [0]):
                    sub = pts if n == pts.shape[1] else (
                        L.random_subset(pts, n, s) if method == "random" else L.fps_subset(pts, n, s))
                    oa, macc, _ = L.metrics(m.logits(sub), lab)
                    drop_rows.append(dict(model=name, method=method, n_points=n, seed=s, oa=oa, macc=macc))
        print("  dropout (random) OA: " + ", ".join(
            f"{n}:{np.mean([x['oa'] for x in drop_rows if x['model'] == name and x['method'] == 'random' and x['n_points'] == n]):.3f}"
            for n in n_points))
        print(f"  ({time.time() - t0:.0f} s)")
        del m

    save_csv(os.path.join(a.out_dir, "permutation.csv"), perm_rows)
    save_csv(os.path.join(a.out_dir, "rotation_y.csv"), roty_rows)
    save_csv(os.path.join(a.out_dir, "rotation_so3.csv"), so3_rows)
    save_csv(os.path.join(a.out_dir, "point_dropout.csv"), drop_rows)
    names = [n for n, _ in models]

    # ---- plots
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names:
        r = [x for x in roty_rows if x["model"] == n]
        ax.plot([x["angle_deg"] for x in r], [x["oa"] for x in r], marker="o", ms=3, label=n)
    ax.set_xlabel("rotation about Y axis (degrees)"); ax.set_ylabel("overall accuracy")
    ax.set_xticks(range(0, 361, 45)); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Test-time rotation about the up axis")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "rotation_y.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, n in enumerate(names):
        for method, ls in [("random", "-"), ("fps", "--")]:
            xs = sorted({x["n_points"] for x in drop_rows})
            ys = [np.mean([x["oa"] for x in drop_rows if x["model"] == n and x["method"] == method
                           and x["n_points"] == k]) for k in xs]
            ax.plot(xs, ys, ls, marker="o", ms=3, color=f"C{i}", label=f"{n} ({method})")
    ax.set_xlabel("number of input points at test time (trained with 1024)"); ax.set_ylabel("overall accuracy")
    ax.set_xscale("log", base=2); ax.set_xticks(sorted({x["n_points"] for x in drop_rows}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title("Point dropout (solid: random, dashed: furthest point sampling)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "point_dropout.png"), dpi=130); plt.close(fig)

    # one example shape under every transformation
    i = 0
    views = [("original (1024)", pts[i:i + 1]), ("Y rotation 90°", L.rot_y(pts[i:i + 1], np.pi / 2)),
             ("random SO(3)", L.rot_so3(pts[i:i + 1], 0)), ("512 random", L.random_subset(pts[i:i + 1], 512, 0)),
             ("256 random", L.random_subset(pts[i:i + 1], 256, 0)), ("128 random", L.random_subset(pts[i:i + 1], 128, 0))]
    fig = plt.figure(figsize=(18, 3.4))
    cls = L.shape_names(a.data_dir)[lab[i]]
    for j, (t, v) in enumerate(views):
        ax = fig.add_subplot(1, len(views), j + 1, projection="3d")
        v = v[0]
        ax.scatter(v[:, 0], v[:, 2], v[:, 1], s=2, c=v[:, 1], cmap="viridis")  # Y is up
        ax.set_title(t, fontsize=9); ax.set_axis_off()
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    fig.suptitle(f"Test shape #{i} ({cls}) under the ablation transformations")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "transform_examples.png"), dpi=120); plt.close(fig)

    # ---- markdown summary
    md = ["## Robustness tests (test-time only)", "",
          "| Model | Clean OA | Permuted OA (mean ± std, %d perms) | Max predictions changed | "
          "Y-rot OA (mean over %d angles) | Y-rot OA (min) | SO(3) OA (mean ± std) |" % (len(perm_seeds), len(angles)),
          "|---|---|---|---|---|---|---|"]
    for n in names:
        clean = [x["oa"] for x in drop_rows if x["model"] == n and x["n_points"] == 1024][0]
        pr = [x for x in perm_rows if x["model"] == n]
        ry = [x["oa"] for x in roty_rows if x["model"] == n]
        so = [x["oa"] for x in so3_rows if x["model"] == n]
        md.append(f"| {n} | {100*clean:.1f} % | {100*np.mean([x['oa'] for x in pr]):.2f} ± {100*np.std([x['oa'] for x in pr]):.2f} % "
                  f"| {100*max(x['pred_changed'] for x in pr):.2f} % | {100*np.mean(ry):.1f} % | {100*min(ry):.1f} % "
                  f"| {100*np.mean(so):.1f} ± {100*np.std(so):.1f} % |")
    md += ["", "Point dropout, overall accuracy (random: mean of %d seeds; FPS: 1 seed):" % len(drop_seeds), "",
           "| Model | Method | " + " | ".join(str(k) for k in n_points) + " |",
           "|---|---|" + "---|" * len(n_points)]
    for n in names:
        for method in ["random", "fps"]:
            vals = [np.mean([x["oa"] for x in drop_rows if x["model"] == n and x["method"] == method and x["n_points"] == k])
                    for k in n_points]
            md.append(f"| {n} | {method} | " + " | ".join(f"{100*v:.1f}" for v in vals) + " |")
    md += ["", "Paper (DGCNN, Fig. 5, random dropout): only described qualitatively: reasonable results with half "
               "the points dropped, sharp degradation below 512 points.", "",
           "![rotation](rotation_y.png)", "", "![dropout](point_dropout.png)", "", "![examples](transform_examples.png)", ""]
    L.write_md(os.path.join(a.out_dir, "summary_robustness.md"), md)


if __name__ == "__main__":
    main()
