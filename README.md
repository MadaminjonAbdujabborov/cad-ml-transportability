# Transportability and calibration of machine learning models for predicting coronary artery disease

Code and results for the manuscript:

> Abdujabborov, M.; Jo'rayev, T.; Ahmadaliyev, B.; Olimov, M.; Azimova, Z.; Azimjonov, J.
> *Transportability and Calibration of Machine Learning Models for Predicting Coronary Artery Disease:
> A Data Audit and Leave-One-Site-Out Validation Across Four Centers.*
> Submitted to *BioMedInformatics* (MDPI), 2026.

The study audits two widely used versions of the UCI Heart Disease data, quantifies how duplicate
records inflate reported performance, compares five models with repeated nested cross-validation,
and evaluates transportability across the four UCI centers with leave-one-site-out validation,
including calibration, a sensitivity-oriented decision threshold, SHAP explanations and subgroup
analyses.

## Repository contents

| Path | Contents |
|---|---|
| `notebooks/01_data_audit.ipynb` | Audit of both datasets: duplicates, target coding, disguised missing values, center labels; Table 1, Figures 1–2 |
| `notebooks/02_takrorlar_tajribasi.ipynb` | Experiment 1: effect of duplicate records (scenarios A, B, C); Table 2, Figure 3 |
| `notebooks/03_ichki_validatsiya.ipynb` | Experiment 2: repeated nested cross-validation on 920 patients; Table 3, Figure 4 |
| `notebooks/04_tashqi_validatsiya.ipynb` | Experiment 3: leave-one-site-out external validation; Tables 4–5, Figures 5–6 |
| `notebooks/05_shap_va_kichik_guruhlar.ipynb` | SHAP explanations, missing-value shortcut analysis, subgroups; Table 6, Figures 7–8 |
| `notebooks/umumiy.py` | Shared code: data loading and corrections, preprocessing pipeline, models and hyperparameter grids, metrics |
| `results/` | All result tables (CSV) produced by the notebooks, including those used for Supplementary Tables S1–S7 |
| `figures/` | Figures 1–8 of the manuscript (PNG, 600 dpi) |
| `requirements.txt` | Package versions used for the reported results |

Code comments and some printed messages in the notebooks are in Uzbek; variable names in the
result files and all figures are in English.

## Data

The data are not redistributed here. Download them from the original sources and place them in
`data/` with the file names expected by the notebooks:

| File name in `data/` | Source |
|---|---|
| `heart_disease_uci_asosiy.csv` | UCI Heart Disease, four centers, 920 patients. Kaggle: “Heart Disease Data” (`heart_disease_uci.csv`), <https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data>; original data: Janosi, A.; Steinbrunn, W.; Pfisterer, M.; Detrano, R. Heart Disease. UCI Machine Learning Repository, 1989, <https://doi.org/10.24432/C52P4X> |
| `heart_qoshimcha.csv` | Kaggle: “Heart Disease Dataset” (`heart.csv`, 1025 rows), <https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset> |

All data corrections (center label of record 304, zeros in cholesterol and resting blood pressure
treated as missing, inverted target in the 1025-row file) are made in code (`umumiy.py`); the
downloaded files are never modified.

## How to run

The analyses were run in Google Colab with Python 3.13 and the package versions in
`requirements.txt`.

1. Put the repository folder on Google Drive and name it `Scopus_yurak_maqola` (the notebooks look for this
   folder name), with the two data files in `data/`.
2. Open a notebook in Google Colab and choose **Runtime → Run all**. The first cell mounts Google Drive
   and locates the project folder automatically; if it is not found, write its path in `LOYIHA_QOLDA`.
3. Run the notebooks in order (01 → 05). Approximate run times in free Colab: 01, under 1 min;
   02, 3–5 min; 03, 15–20 min; 04, 3–5 min; 05, 1–2 min.

To run locally instead, install the requirements (`pip install -r requirements.txt`) and run the
notebooks from the `notebooks/` folder; the project folder is then taken as the parent of `notebooks/`.

All stochastic steps use `random_state = 42`, so the results are reproducible.

### Note on package versions

With the versions in `requirements.txt`, the notebooks reproduce the published numbers exactly.
In later scikit-learn versions, the fold assignment of `StratifiedGroupKFold` with shuffling
differs, so the results of scenario C in Experiment 1 (patient-grouped cross-validation on the
1025-row data) change slightly (for example, by up to about 0.02 in mean accuracy); the
conclusions do not change. All other results were identical in our checks.

## License

Code: MIT License (see `LICENSE`). The data remain subject to the terms of their original sources.

## Contact

Madaminjon Abdujabborov, Department of Software Engineering, Andijan State University, Andijan, Uzbekistan.
