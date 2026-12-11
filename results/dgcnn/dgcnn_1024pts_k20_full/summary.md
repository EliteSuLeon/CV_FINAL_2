# dgcnn_1024pts_k20_full

| Result | Overall acc | Mean class acc |
|---|---|---|
| **Paper** (Table 2, 1024 pts) | 92.9 % | 90.2 % |
| Pretrained `model.1024.t7` (authors' weights, your data) | 93.0 % | 90.1 % |
| Your run, final epoch 249 | 92.3 % | 89.1 % |
| Your run, best test epoch 164 (= `model.t7`, as the original saves) | 92.9 % | 89.7 % |
| `--eval` of `model.t7` | 92.9 % | 89.7 % |
| `--eval` of `model_last.t7` | 92.3 % | 89.1 % |

Mean epoch time 154.9 s, total 10.76 h, peak allocated GPU memory 5362 MB

![curves](curves.png)
