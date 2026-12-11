# dgcnn_1024pts_k20_small

| Result | Overall acc | Mean class acc |
|---|---|---|
| **Paper** (Table 2, 1024 pts) | 92.9 % | 90.2 % |
| Pretrained `model.1024.t7` (authors' weights, your data) | 93.0 % | 90.1 % |
| Your run, final epoch 1 | 76.3 % | 61.8 % |
| Your run, best test epoch 1 (= `model.t7`, as the original saves) | 76.3 % | 61.8 % |
| `--eval` of `model.t7` | 76.3 % | 61.8 % |
| `--eval` of `model_last.t7` | 76.3 % | 61.8 % |

Mean epoch time 158.8 s, total 0.09 h, peak allocated GPU memory 5353 MB

![curves](curves.png)
