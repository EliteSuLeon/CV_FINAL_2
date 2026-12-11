# IF5152 Reproduction — Leon Neddermann (26400130)

**Track:** 3D-1 Point Clouds, DGCNN

**Trained weights (best epoch):** https://drive.google.com/file/d/1SjNdspTDC1wSGhcknRcJ0i0PELCD6_hg/view?usp=sharing

**Trained weights (last epoch):** https://drive.google.com/file/d/10HIXvhNMArmTAgU42XKh_QeYWcmTrOm7/view?usp=share_link

## Notebooks

The experiments were run with a different project structure. All scripts were written into Google Drive by the notebook itself. For submission, the project was restructured into this repository, with the scripts in `src/` and the logs in `results/`.

- `notebooks/notebook_with_output`: the notebook as it was run, with all saved outputs. It shows the results but uses the old structure.
- `notebooks/notebook_restructured`: the same pipeline adapted to this repository. **Use this one to run the reproduction.**

## Environment setup

Google Colab, T4 GPU (`Runtime → Change runtime type → T4 GPU`). Everything is preinstalled there.

Outside Colab:

```bash
git clone https://github.com/EliteSuLeon/CV_FINAL_2.git && cd CV_FINAL_2
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

## Reproduction

1. Open `notebooks/notebook_restructured` in Colab.
2. `Runtime → Run all`.

The notebook clones this repository, downloads ModelNet40 and my trained weights, evaluates the weights and runs the ablation study. This takes about 45 minutes; data and results are stored in `MyDrive/CV_Final_2/`.

To retrain from scratch, set `TRAIN_DGCNN = True` in the config cell before running. Training takes about 11 GPU hours. If Colab disconnects, run all cells again and training resumes from the last finished epoch.