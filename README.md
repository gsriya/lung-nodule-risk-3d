# lung-nodule-risk-3d

**3D CT lung-nodule malignancy risk**: a PyTorch 3D CNN that scores how likely a lung nodule is to be cancer, evaluated the way clinical AI is validated: against a simple size-based baseline, with confidence intervals, calibration, a 1–10 risk score and a **rule-out** analysis (how many benign nodules could safely avoid follow-up without missing a cancer).

Figures (ROC, calibration curve, malignancy rate per risk score) are written to `docs/results.png` by `python evaluate.py`.

> Research / learning project, **not for clinical use**. Labels are radiologists' malignancy ratings, not biopsy results (see Limitations).

## Data
- **NoduleMNIST3D** (MedMNIST v2, CC BY 4.0), built from the public **LIDC-IDRI** thoracic CT collection: 3D cubes of 28×28×28 voxels at **1 mm** spacing centred on each nodule. Malignancy ratings 1–2 → benign, 4–5 → malignant, 3 (indeterminate) excluded.
- Split provided by MedMNIST: **1,158 train / 165 validation / 310 test** (test: 246 benign, 64 malignant).
- Download `nodulemnist3d.npz` from https://doi.org/10.5281/zenodo.10519652 into `data/` (not stored in this repo).

## From DICOM to model input (`noduler/dicom_prep.py`)
Raw CT pixels → **Hounsfield units** (RescaleSlope/Intercept) → **lung window** (−1000 to 400 HU) → **resample to 1 mm isotropic** (so 28 voxels = 28 mm on any scanner) → **28³ cube** around the nodule centre (padded with air at the edges). Tested on a real CT DICOM file shipped with pydicom (`CT_small.dcm`); NoduleMNIST3D cubes were prepared by the same kind of pipeline.

## Model and training (`noduler/model.py`, `train.py`)
- Small 3D CNN (3 conv blocks, batch norm, global pooling, dropout; 54k parameters), CPU-trainable.
- Class imbalance: weighted loss (benign:malignant ≈ 3:1). Augmentation: random flips on all axes + 90° axial rotations (nodules have no fixed orientation).
- AdamW + cosine schedule, 25 epochs, model chosen by **validation** AUC. **3 seeds**, averaged as an ensemble.
- **Baseline:** logistic regression on hand-made size/density features (solid volume, core volume, mean density, spread): a rough stand-in for size-based clinical models such as Brock (which also uses age, sex, emphysema, spiculation and more).

## Results (held-out test set, 310 nodules)
| | 3D CNN (3-seed ensemble) | Size/density baseline |
|---|---|---|
| AUC (95% bootstrap CI) | **0.932** (0.901–0.958) | 0.809 (0.744–0.874) |
| Calibration error (ECE) | **0.062** after Platt scaling (0.160 before) | 0.219 |
| Threshold set on validation to keep 100% of cancers → test sensitivity / benign ruled out | **100% / 38.6%** | 98.4% / 6.5% |
| Threshold for 95% validation sensitivity → test sensitivity / benign ruled out | 100% / 50.4% | 89.1% / 40.2% |
| Benign nodules scoring below the lowest-scoring cancer | **61.8%** | 4.1% |

- Seed-to-seed test AUC: 0.913, 0.931, 0.935, so a single run can differ by ~0.02.
- **Risk score 1–10** (validation deciles): scores 1–4 contained no cancers (136 nodules); score 10 was 85% malignant (`docs/results.json`).
- **Calibration lesson:** the weighted loss pushes every risk upwards. Temperature scaling could not fix it (best T = 1.0, ECE unchanged) because it only rescales; Platt scaling (scale + shift, fitted on validation) cut ECE from 0.160 to 0.062.

## Limitations (read before trusting any number)
1. **Labels are radiologist opinions, not pathology.** LIDC-IDRI malignancy is a visual rating, and the indeterminate rating-3 nodules (the hardest, most clinically relevant cases) are excluded, which makes the task easier than real practice.
2. **Patient-level split not guaranteed.** MedMNIST splits nodules 7:1:2; one patient can have several nodules, which may fall in different splits and inflate scores. Next step: re-split by patient ID from LIDC-IDRI.
3. **Small cubes (28 mm) and small data.** Large nodules are cropped; only 64 test cancers, so rule-out numbers have wide uncertainty (thresholds were chosen on 42 validation cancers).
4. **Single dataset, no external validation.** The real test is other hospitals and scanners (e.g. NLST or a UK cohort).
5. **The baseline is a proxy**, not the real Brock model (no clinical variables in this dataset).
6. **DICOM pipeline** is unit-tested on one CT slice, not yet run end-to-end on full LIDC-IDRI series.

## Next steps
Patient-level split and external validation; 64³ inputs; compare with a pretrained 3D backbone; add clinical variables and the real Brock model as baseline; decision-curve analysis.

## Run
```
pip install -r requirements.txt
python -m pytest -q tests        # 4 tests (DICOM->HU on a real CT slice, resampling, model, metrics)
python train.py 0 1 2            # ~6 min per seed on 2 CPU cores
python evaluate.py               # writes docs/results.json and docs/results.png (needs docs/logits.json from train.py)
```
Author: Sriya Gurrawar · github.com/gsriya
