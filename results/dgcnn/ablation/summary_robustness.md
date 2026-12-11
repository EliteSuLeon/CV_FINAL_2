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

