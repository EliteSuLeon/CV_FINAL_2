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

