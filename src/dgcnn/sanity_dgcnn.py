"""Sanity checks for the official DGCNN code (run from anywhere).

    python sanity_dgcnn.py --repo /content/dgcnn --data_dir <.../modelnet40_ply_hdf5_2048>
"""
import argparse
import glob
import os
import sys
import types

import h5py
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--data_dir", required=True)
    a = p.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "pytorch"))
    from model import DGCNN  # official model

    ok = True
    dev = torch.device("cuda")
    args = types.SimpleNamespace(k=20, emb_dims=1024, dropout=0.5)
    model = DGCNN(args).to(dev)
    n = sum(p.numel() for p in model.parameters())
    print(f"[{'PASS' if n == 1809576 else 'FAIL'}] parameter count {n:,} (expected 1,809,576)")
    ok &= n == 1809576

    model = torch.nn.DataParallel(model)
    sd = torch.load(os.path.join(a.repo, "pytorch", "pretrained", "model.1024.t7"), map_location=dev)
    model.load_state_dict(sd)
    print("[PASS] pretrained model.1024.t7 loads into DGCNN(k=20)")
    model.eval()

    test_files = sorted(glob.glob(os.path.join(a.data_dir, "ply_data_test*.h5")))
    with h5py.File(test_files[0], "r") as f:
        pts = f["data"][:8, :1024].astype("float32")
    x = torch.from_numpy(pts).permute(0, 2, 1).to(dev)
    with torch.no_grad():
        l1 = model(x)
        perm = torch.randperm(1024, device=dev)
        l2 = model(x[:, :, perm])
    d = (l1 - l2).abs().max().item()
    same_pred = bool((l1.argmax(1) == l2.argmax(1)).all())
    print(f"[{'PASS' if same_pred else 'FAIL'}] permutation invariance: same predictions={same_pred}, "
          f"max |dlogits| = {d:.2e} (tiny differences can come from k-NN ties / float order)")
    ok &= same_pred

    for split in ["train", "test"]:
        files = sorted(glob.glob(os.path.join(a.data_dir, f"ply_data_{split}*.h5")))
        sizes, labels, norms = [], [], []
        for fn in files:
            with h5py.File(fn, "r") as f:
                d_, l_ = f["data"][:], f["label"][:]
            sizes.append(len(l_)); labels.append(l_.ravel())
            norms.append(np.linalg.norm(d_, axis=2).max(1))
        labels = np.concatenate(labels); norms = np.concatenate(norms)
        print(f"[INFO] {split}: {sum(sizes)} shapes {sizes}, labels {labels.min()}..{labels.max()}, "
              f"max ||p|| in [{norms.min():.3f}, {norms.max():.3f}]  (paper: 9,843 / 2,468)")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
