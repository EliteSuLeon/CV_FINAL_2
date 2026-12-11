## k-NN memory / time scaling (training step, official optimizer and loss)

| N | k | batch | status | time/step (s) | peak allocated memory (MB) | est. epoch (min) |
|---|---|---|---|---|---|---|
| 512 | 10 | 32 | ok | 0.119 | 1421 | 0.6 |
| 512 | 20 | 32 | ok | 0.204 | 2677 | 1.0 |
| 512 | 40 | 32 | ok | 0.375 | 5251 | 1.9 |
| 1024 | 10 | 32 | ok | 0.260 | 2803 | 1.3 |
| 1024 | 20 | 32 | ok | 0.434 | 5315 | 2.2 |
| 1024 | 40 | 32 | ok | 0.985 | 10465 | 5.0 |
| 2048 | 10 | 32 | ok | 0.633 | 5570 | 3.2 |
| 2048 | 20 | 32 | ok | 1.176 | 10593 | 6.0 |
| 2048 | 40 | 32 | OOM | – | – | – |
| 2048 | 40 | 24 | OOM | – | – | – |
| 2048 | 40 | 16 | ok (largest fitting batch) | 1.074 | 10465 | 11.0 |

Estimated epoch time = time/step × floor(9840 / batch), training steps only (no data loading, no test pass).

![knn scaling](knn_scaling.png)

## Table 3: model complexity

| Model | Params | fp32 weights (MB) | state_dict file (MB) | + SGD momentum (MB) | + Adam state (MB) | **Paper size (MB)** | fwd ms, batch 1 | fwd ms, batch 16 | fwd ms, batch 32 | **Paper time (ms)** |
|---|---|---|---|---|---|---|---|---|---|---|
| DGCNN | 1,809,576 | 7.2 | 7.3 | 14.5 | 21.8 | 21 | 6.81 | 103.07 | 206.75 | 27.2 |
| PointNet with T-Net | 3,480,049 | 13.9 | 14.0 | 28.0 | 41.9 | 40 | 3.72 | 17.32 | 34.09 | 16.6 |
| PointNet without T-Net | 819,624 | 3.3 | 3.3 | 6.6 | 9.9 | 9.4 | 1.37 | 6.13 | 12.02 | 6.8 |

Paper: GPU, batch size and timing protocol for Table 3 are not stated. Forward time here: median of 30 runs after 10 warm-up runs, 1024 points, eval mode, `torch.no_grad()`, CUDA-synchronised.
Size hypothesis: the paper's sizes are ≈ 3 × fp32 weights, as a checkpoint holding weights + 2 Adam moment buffers would be. Compare the '+ Adam state' column with the paper column.

