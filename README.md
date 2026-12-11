# IF5152 Reproduction — Leon Neddermann (26400130)

**Track:** 3D-1 Point Clouds, DGCNN

**Trained weights (best epoch):** https://drive.google.com/file/d/1SjNdspTDC1wSGhcknRcJ0i0PELCD6_hg/view?usp=sharing

**Trained weights (last epoch):** https://drive.google.com/file/d/10HIXvhNMArmTAgU42XKh_QeYWcmTrOm7/view?usp=share_link

## Environment setup

Google Colab, T4 GPU (`Runtime → Change runtime type → T4 GPU`). Everything is preinstalled there.

Outside Colab:

```bash
git clone https://github.com/EliteSuLeon/CV_FINAL_2.git && cd CV_FINAL_2
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

## Reproduction

Evaluates my trained model and runs the ablation study, without retraining.

1. Open `notebooks/DGCNN_ablation_run.ipynb` in Colab.
2. Insert a new cell at the top and run it. It copies my run into your Drive, where the notebook expects it:

```python
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/CV_Final_2/runs_dgcnn/dgcnn_1024pts_k20_full"
!mkdir -p {D}/models
!gdown 1SjNdspTDC1wSGhcknRcJ0i0PELCD6_hg -O {D}/models/model.t7
!gdown 10HIXvhNMArmTAgU42XKh_QeYWcmTrOm7 -O {D}/models/model_last.t7
!gdown RUN_LOG_ID -O {D}/run.log
!gdown GPU_MONITOR_ID -O {D}/gpu_monitor.csv
```

3. Set the config cells to:

```python
RUN_MODE       = "full"
TRAIN_DGCNN    = False
TRAIN_POINTNET = False
```

4. `Runtime → Run all`.

To retrain from scratch instead, skip step 2 and set `TRAIN_DGCNN = True`. Training takes about 11 GPU hours; if Colab disconnects, run all cells again and training resumes where it stopped.