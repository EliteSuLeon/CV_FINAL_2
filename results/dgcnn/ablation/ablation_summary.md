# Ablation study: DGCNN (and PointNet for the T-Net comparison)

## Robustness tests (test-time only)

| Model | Clean OA | Permuted OA (mean ± std, 10 perms) | Max predictions changed | Y-rot OA (mean over 24 angles) | Y-rot OA (min) | SO(3) OA (mean ± std) |
|---|---|---|---|---|---|---|
| DGCNN pretrained (authors) | 93.0 % | 93.01 ± 0.02 % | 0.04 % | 66.9 % | 48.9 % | 15.0 ± 0.5 % |
| DGCNN yours (final epoch) | 92.3 % | 92.34 ± 0.00 % | 0.00 % | 66.8 % | 50.5 % | 15.1 ± 0.3 % |
| PointNet with T-Net | 89.1 % | 89.06 ± 0.00 % | 0.00 % | 88.5 % | 88.0 % | 10.9 ± 0.4 % |
| PointNet without T-Net | 86.5 % | 86.51 ± 0.00 % | 0.00 % | 86.5 % | 86.2 % | 11.8 ± 0.3 % |

Point dropout, overall accuracy (random: mean of 3 seeds; FPS: 1 seed):

| Model | Method | 1024 | 768 | 512 | 384 | 256 | 128 |
|---|---|---|---|---|---|---|---|
| DGCNN pretrained (authors) | random | 93.0 | 91.1 | 83.7 | 70.5 | 39.8 | 7.5 |
| DGCNN pretrained (authors) | fps | 93.0 | 91.2 | 85.6 | 76.1 | 48.9 | 9.9 |
| DGCNN yours (final epoch) | random | 92.3 | 90.5 | 83.7 | 71.2 | 43.7 | 10.1 |
| DGCNN yours (final epoch) | fps | 92.3 | 91.6 | 86.9 | 76.6 | 52.3 | 12.8 |
| PointNet with T-Net | random | 89.1 | 88.6 | 87.0 | 84.8 | 77.8 | 58.0 |
| PointNet with T-Net | fps | 89.1 | 88.9 | 88.2 | 87.4 | 84.6 | 73.8 |
| PointNet without T-Net | random | 86.5 | 85.9 | 84.2 | 81.5 | 75.2 | 56.6 |
| PointNet without T-Net | fps | 86.5 | 86.5 | 85.4 | 84.9 | 82.0 | 71.7 |

Paper (DGCNN, Fig. 5, random dropout): only described qualitatively: reasonable results with half the points dropped, sharp degradation below 512 points.

![rotation](rotation_y.png)

![dropout](point_dropout.png)

![examples](transform_examples.png)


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


## Per-class accuracy and failure cases

| Model | OA | Mean class acc |
|---|---|---|
| DGCNN pretrained (authors) | 92.99 % | 90.15 % |
| DGCNN yours (final epoch) | 92.34 % | 89.05 % |
| PointNet with T-Net | 89.06 % | 86.40 % |
| PointNet without T-Net | 86.51 % | 83.35 % |

Ten hardest classes for **DGCNN pretrained (authors)** (n = test shapes):

| Class | n | DGCNN pretrained (authors) | DGCNN yours (final epoch) | PointNet with T-Net | PointNet without T-Net |
|---|---|---|---|---|---|
| flower_pot | 20 | 15 % | 15 % | 25 % | 20 % |
| cup | 20 | 65 % | 50 % | 65 % | 55 % |
| wardrobe | 20 | 70 % | 80 % | 70 % | 70 % |
| bench | 20 | 75 % | 75 % | 65 % | 70 % |
| night_stand | 86 | 78 % | 73 % | 76 % | 70 % |
| table | 100 | 79 % | 86 % | 84 % | 82 % |
| lamp | 20 | 80 % | 85 % | 90 % | 90 % |
| radio | 20 | 85 % | 75 % | 75 % | 70 % |
| stool | 20 | 85 % | 80 % | 85 % | 80 % |
| tv_stand | 100 | 87 % | 83 % | 82 % | 79 % |

The gap between overall and mean class accuracy comes from small classes with low accuracy (each counts 1/40 in the mean class accuracy regardless of its size).

![per class](per_class_accuracy.png)

![confusion DGCNN pretrained (authors)](confusion_dgcnn_pretrained__authors.png)

![failures DGCNN pretrained (authors)](failures_dgcnn_pretrained__authors.png)

![confusion DGCNN yours (final epoch)](confusion_dgcnn_yours__final_epoch.png)

![failures DGCNN yours (final epoch)](failures_dgcnn_yours__final_epoch.png)

![confusion PointNet with T-Net](confusion_pointnet_with_t_net.png)

![failures PointNet with T-Net](failures_pointnet_with_t_net.png)

![confusion PointNet without T-Net](confusion_pointnet_without_t_net.png)

![failures PointNet without T-Net](failures_pointnet_without_t_net.png)

