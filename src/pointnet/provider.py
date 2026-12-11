"""Data loading and augmentation, ported 1:1 from the official provider.py.

Differences from the original are only infrastructural:
  * an explicit numpy Generator (seeded) instead of the global np.random state
  * h5 file paths in train_files.txt / test_files.txt are resolved by basename
    against the local data directory
"""
import os

import h5py
import numpy as np


def get_data_files(list_filename, data_dir):
    """train_files.txt lists 'data/modelnet40_ply_hdf5_2048/ply_data_trainX.h5'."""
    with open(list_filename) as f:
        names = [line.rstrip() for line in f if line.strip()]
    return [os.path.join(data_dir, os.path.basename(n)) for n in names]


def load_h5(h5_filename):
    with h5py.File(h5_filename, "r") as f:
        data = f["data"][:]
        label = f["label"][:]
    return data, label


def shuffle_data(data, labels, rng):
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    return data[idx, ...], labels[idx], idx


def rotate_point_cloud(batch_data, rng):
    """Random rotation about the up (Y) axis, per shape; points @ R."""
    rotated_data = np.zeros(batch_data.shape, dtype=np.float32)
    for k in range(batch_data.shape[0]):
        rotation_angle = rng.uniform() * 2 * np.pi
        cosval = np.cos(rotation_angle)
        sinval = np.sin(rotation_angle)
        rotation_matrix = np.array([[cosval, 0, sinval],
                                    [0, 1, 0],
                                    [-sinval, 0, cosval]])
        shape_pc = batch_data[k, ...]
        rotated_data[k, ...] = np.dot(shape_pc.reshape((-1, 3)), rotation_matrix)
    return rotated_data


def rotate_point_cloud_by_angle(batch_data, rotation_angle):
    rotated_data = np.zeros(batch_data.shape, dtype=np.float32)
    cosval = np.cos(rotation_angle)
    sinval = np.sin(rotation_angle)
    rotation_matrix = np.array([[cosval, 0, sinval],
                                [0, 1, 0],
                                [-sinval, 0, cosval]])
    for k in range(batch_data.shape[0]):
        shape_pc = batch_data[k, ...]
        rotated_data[k, ...] = np.dot(shape_pc.reshape((-1, 3)), rotation_matrix)
    return rotated_data


def jitter_point_cloud(batch_data, rng, sigma=0.01, clip=0.05):
    """Per-point Gaussian jitter. Code uses sigma=0.01, clip=0.05 (paper: 0.02)."""
    B, N, C = batch_data.shape
    assert clip > 0
    jittered_data = np.clip(sigma * rng.standard_normal((B, N, C)), -1 * clip, clip)
    jittered_data += batch_data
    return jittered_data
