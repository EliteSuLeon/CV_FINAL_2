"""Diagnostic: does np.random produce identical numbers in every DataLoader worker,
and the same numbers again in every epoch? The official data.py draws its augmentation
(scale, translation, point shuffle) from np.random inside __getitem__, with num_workers=8.
Run it twice (two processes): identical printed numbers mean the augmentation is repeatable
from the original torch.manual_seed(1) alone.

    python diag_numpy_workers.py
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Draw(Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, i):
        return torch.tensor(np.random.uniform(), dtype=torch.float64)


def run(worker_init_fn=None, label=""):
    torch.manual_seed(1)  # as in the official main.py
    epochs = []
    for _ in range(2):
        dl = DataLoader(Draw(), batch_size=1, shuffle=False, num_workers=8,
                        worker_init_fn=worker_init_fn)
        epochs.append(torch.cat(list(dl)).numpy())
    first_draws = epochs[0][:8]  # sample i is drawn by worker i (first draw of each worker)
    dup = len(np.unique(first_draws)) < len(first_draws)
    same_epochs = np.allclose(epochs[0], epochs[1])
    print(f"--- {label}")
    print(f"first draw of the 8 workers (epoch 0): {np.round(first_draws, 4)}")
    print(f"identical numbers across workers: {dup}")
    print(f"identical numbers in epoch 0 and epoch 1: {same_epochs}")
    return dup, same_epochs


if __name__ == "__main__":
    print("torch", torch.__version__, "| numpy", np.__version__)
    run(None, "original setup: torch.manual_seed(1), no numpy seeding")
