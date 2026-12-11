"""Shared helpers for the ablation study: model loading, test data, transforms, evaluation.

Models are wrapped as predict(points) -> logits, with points as a float32 tensor B x N x 3.
The official DGCNN code and the PointNet port both have a file called model.py, so both are
loaded by file path under unique module names.
"""
import glob
import importlib.util
import os
import types

import h5py
import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ data
def load_test(data_dir, num_points=1024, max_shapes=None):
    """Test split as in the official loaders: first num_points of the 2048 stored points."""
    data, label = [], []
    for fn in sorted(glob.glob(os.path.join(data_dir, "ply_data_test*.h5"))):
        with h5py.File(fn, "r") as f:
            data.append(f["data"][:].astype("float32"))
            label.append(f["label"][:].astype("int64"))
    data = np.concatenate(data)[:, :num_points]
    label = np.concatenate(label).ravel()
    if max_shapes:
        data, label = data[:max_shapes], label[:max_shapes]
    return data, label


def shape_names(data_dir):
    return [l.strip() for l in open(os.path.join(data_dir, "shape_names.txt")) if l.strip()]


# ------------------------------------------------------------------ models
class Wrapped:
    def __init__(self, name, net, kind, batch_size):
        self.name, self.net, self.kind, self.batch_size = name, net, kind, batch_size

    @torch.no_grad()
    def logits(self, pts):
        """pts: np.ndarray S x N x 3 -> np.ndarray S x 40 (eval mode, batched)."""
        out = []
        for i in range(0, len(pts), self.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(pts[i:i + self.batch_size])).to(DEV)
            if self.kind == "dgcnn":
                out.append(self.net(x.permute(0, 2, 1)).float().cpu())
            else:
                out.append(self.net(x)[0].float().cpu())
        return torch.cat(out).numpy()


def build_dgcnn(repo, k=20):
    M = load_module("dgcnn_official_model", os.path.join(repo, "pytorch", "model.py"))
    return M.DGCNN(types.SimpleNamespace(k=k, emb_dims=1024, dropout=0.5))


def load_dgcnn(name, repo, weights, k=20):
    net = torch.nn.DataParallel(build_dgcnn(repo, k)).to(DEV)  # official checkpoints carry 'module.'
    net.load_state_dict(torch.load(weights, map_location=DEV))
    net.eval()
    return Wrapped(name, net, "dgcnn", 16)  # official test batch size


def build_pointnet(port_dir, variant):
    M = load_module("pointnet_port_model", os.path.join(port_dir, "model.py"))
    return M.build_model(variant)


def load_pointnet(name, port_dir, variant, weights):
    net = build_pointnet(port_dir, variant).to(DEV)
    net.load_state_dict(torch.load(weights, map_location=DEV))
    net.eval()
    return Wrapped(name, net, "pointnet", 32)


def available_models(repo, runs_dgcnn, runs_pointnet, port_dir, dgcnn_run, include_best=False):
    """All models whose weights exist: (name, loader) pairs."""
    cands = [("DGCNN pretrained (authors)", lambda: load_dgcnn(
                 "DGCNN pretrained (authors)", repo, os.path.join(repo, "pytorch/pretrained/model.1024.t7")),
              os.path.join(repo, "pytorch/pretrained/model.1024.t7")),
             ("DGCNN yours (final epoch)", lambda: load_dgcnn(
                 "DGCNN yours (final epoch)", repo, os.path.join(runs_dgcnn, dgcnn_run, "models/model_last.t7")),
              os.path.join(runs_dgcnn, dgcnn_run, "models/model_last.t7"))]
    if include_best:
        cands.append(("DGCNN yours (best test epoch)", lambda: load_dgcnn(
            "DGCNN yours (best test epoch)", repo, os.path.join(runs_dgcnn, dgcnn_run, "models/model.t7")),
            os.path.join(runs_dgcnn, dgcnn_run, "models/model.t7")))
    for label, variant in [("PointNet with T-Net", "pointnet_cls"),
                           ("PointNet without T-Net", "pointnet_cls_basic")]:
        w = os.path.join(runs_pointnet, f"full_{variant}_seed0", "model_final.pt")
        cands.append((label, (lambda l=label, v=variant, w=w: load_pointnet(l, port_dir, v, w)), w))
    out = []
    for name, loader, path in cands:
        if os.path.exists(path):
            out.append((name, loader))
        else:
            print(f"  skipped (weights not found yet): {name}  [{path}]")
    return out


# ------------------------------------------------------------------ metrics
def metrics(logits, labels, num_classes=40):
    pred = logits.argmax(1)
    oa = float((pred == labels).mean())
    accs = [float((pred[labels == c] == c).mean()) for c in range(num_classes) if (labels == c).any()]
    return oa, float(np.mean(accs)), pred


# ------------------------------------------------------------------ transforms (numpy, S x N x 3)
def rot_y(pts, angle_rad):
    """Rotation about the up (Y) axis, row vectors (points @ R), as in the PointNet provider."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return pts @ R


def rot_so3(pts, seed):
    """Independent uniformly random 3D rotation per shape."""
    from scipy.spatial.transform import Rotation
    R = Rotation.random(len(pts), random_state=seed).as_matrix().astype(np.float32)
    return np.einsum("snd,sde->sne", pts, R)


def permute(pts, seed):
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random(pts.shape[:2]), axis=1)
    return np.take_along_axis(pts, idx[..., None], axis=1)


def random_subset(pts, n, seed):
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random(pts.shape[:2]), axis=1)[:, :n]
    return np.take_along_axis(pts, idx[..., None], axis=1)


@torch.no_grad()
def fps_subset(pts, n, seed, chunk=512):
    """Furthest point sampling per shape (GPU, batched); random start point per shape."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, len(pts), chunk):
        x = torch.from_numpy(pts[i:i + chunk]).to(DEV)
        B, N, _ = x.shape
        idx = torch.zeros(B, n, dtype=torch.long, device=DEV)
        far = torch.from_numpy(rng.integers(0, N, B)).to(DEV)
        dist = torch.full((B, N), float("inf"), device=DEV)
        ar = torch.arange(B, device=DEV)
        for j in range(n):
            idx[:, j] = far
            d = ((x - x[ar, far][:, None, :]) ** 2).sum(-1)
            dist = torch.minimum(dist, d)
            far = dist.argmax(1)
        out.append(torch.gather(x, 1, idx[..., None].expand(-1, -1, 3)).cpu().numpy())
    return np.concatenate(out)


def write_md(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
