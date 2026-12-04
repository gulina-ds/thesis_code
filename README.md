# Predicting EV charging energy at plug-in

Code for the master's thesis *Predicting Residential Electric Vehicle Charging Energy at Plug-in for Returning and New Users* (MSc Data Science & Society, Tilburg University, 2026).

The code predicts the energy (kWh) of a home charging session from information that is known when the car is plugged in. It compares four simple baselines with Ridge regression, Random Forest and LightGBM in repeated nested cross-validation, and evaluates the final models once on two held-out test sets: the later sessions of returning users, and all sessions of new users.

## Quick start

1. Install Python 3.12 and the packages in `requirements.txt` (see *Setup*).
2. Download Dataset 1 and put it in `data/raw/` (see *Data*).
3. Start JupyterLab and run the notebooks in the order of the table under *Notebooks*.

## Folder structure

```
thesis_code/
├── data/
│   ├── raw/          Dataset 1 (not in the repository; download it, see Data)
│   ├── external/     hourly weather data (in the repository)
│   └── processed/    features and split (not in the repository; made by notebooks 02, 03 and 07b)
├── notebooks/        notebooks 01–11 (see Notebooks)
├── src/              the functions that the notebooks use (see Code)
├── results/          saved results (CSV), one folder per step
├── figures/          figures made by the notebooks (PDF and PNG)
├── docs/
│   └── test_set_protocol.md   the evaluation plan, fixed before the test sets were used
├── freeze_md5.txt             checksums of the frozen files (written by notebook 10)
├── requirements.txt           package versions used for the thesis
└── requirements_frozen.txt    all packages installed at the time of the test-set run
```

## Data

**Charging sessions.** Only Dataset 1 (`Dataset1_charging_reports.csv`) is used:

> Sørensen, Å. L., Sartori, I., Lindberg, K. B., & Andresen, I. (2024). Electric vehicle charging dataset with 35,000 charging sessions from 12 residential locations in Norway. *Data in Brief*. Data: https://doi.org/10.5281/zenodo.12730566

Download the file from Zenodo and put it in `data/raw/`. Datasets 2–4 of the same release are not used, because they are computed from the target.

**Weather.** `data/external/weather_hourly.csv` (times in UTC) and `data/external/weather_locations.csv` are in the repository. They hold hourly air temperature and precipitation from the ERA5 reanalysis (Hersbach et al., 2020), downloaded through the Open-Meteo historical weather API (licence CC BY 4.0) for one point per town. They were made once by `src/download_weather.py`; you do not need to run it again.

## Setup

The results were produced with Python 3.12.4 on macOS (an Anaconda installation), on a laptop with 8 CPU cores.

```bash
git clone https://github.com/gulina-ds/thesis_code.git
cd thesis_code
conda create -n thesis python=3.12 -y
conda activate thesis
pip install -r requirements.txt
jupyter lab
```

Without conda, a virtual environment works too: `python3.12 -m venv .venv`, then `source .venv/bin/activate` and `pip install -r requirements.txt`.

On macOS, LightGBM installed with pip needs the OpenMP library: `brew install libomp`.

Each notebook finds the project folder itself, whether JupyterLab is started in `thesis_code/` or in `notebooks/`.

## Notebooks

Run the notebooks in the order of this table. Notebook 10 comes before 08, because the files were frozen before the test sets were used.

| Notebook | What it does | Main output | Run time* |
|---|---|---|---|
| `01_eda.ipynb` | exploratory data analysis: data quality, target, locations and users, time patterns, new users, leakage risks | figures | minutes |
| `02_features.ipynb` | cleaning; the 25 features in five groups, all known at plug-in; leakage check on 60 sessions | `data/processed/features.csv` | a few minutes |
| `03_split.ipynb` | development set, returning-user test set, new-user test set and outer folds | `data/processed/split.csv` | under 1 min |
| `04_cross_validation.ipynb` | Sprint 3: first nested cross-validation (replaced by 06) | `results/cv_*.csv` | about 20 min |
| `05_interim_results.ipynb` | Sprint 3: first results table (replaced by 06 and 07) | `results/table_cv_results.csv` | under 1 min |
| `06_repeated_cv.ipynb` | Sub-question 1: repeated nested cross-validation (3 repeats × 5 outer folds, 3 inner folds, grouped by user), corrected paired t-test with Bonferroni correction; sensitivity analysis without sessions of 0.5 kWh or less | `results/sprint4/`, `results/sprint4_sensitivity/` | about 1.5 h |
| `07_error_analysis.ipynb` | Sub-question 3 on the out-of-fold predictions: errors by user group, calibration, bounded group loss, nightly totals | `results/sprint5/` | a few minutes |
| `07b_location_excl_user.ipynb` | the three location features without the user's own sessions, for the context-only feature set | `data/processed/features_location_excl_user.csv` | a few minutes |
| `07c_sq2_l1_cv.ipynb` | Sub-question 2 in cross-validation (context-only feature sets; one feature group left out at a time) and LightGBM trained with absolute error | `results/sq2/`, `results/l1/` | about 2.5 h |
| `10_freeze.ipynb` | freeze record before the test-set run: checksums of the frozen files and the installed package versions | `freeze_md5.txt`, `requirements_frozen.txt` | under 1 min |
| `08_test_sets.ipynb` | final models; Sub-questions 1, 2 and 3 on the two test sets | `results/test/` | about 15–30 min |
| `09_robustness.ipynb` | global time split: training before 1 September 2019, testing until February 2020, at the six locations with earlier data | `results/test/time_split_*.csv` | a few minutes |
| `11_cv_supplementary.ipynb` | RMSE and R² for the six model pairs of notebook 06; normality check of the paired differences | `results/cv_supplementary/` | under 1 min |

\* On a laptop with 8 CPU cores.

Notebooks 04 and 05 are kept as a record of Sprint 3. The thesis uses the results of notebook 06 and later.

## Reproducing the results

- **Seeds.** All random steps use the seed 42. The three repeats of the cross-validation use the seeds 42, 43 and 44.
- **Without training.** Notebooks 05, 07 and 11 only read saved results, so they reproduce their tables and figures in a few minutes.
- **Test sets.** `results/test/` holds the results of the one real run (22 November 2026). When `DRY_RUN = False`, notebooks 08 and 09 first check that every file in `freeze_md5.txt` still has its frozen checksum, and that pandas, NumPy, scikit-learn, LightGBM, SciPy and Matplotlib have the versions in `requirements_frozen.txt`. If a check fails, the notebook stops before it uses the test sets. To run them:
  1. install the versions in `requirements.txt`;
  2. use the original Dataset 1 file from Zenodo;
  3. run notebooks 02, 03 and 07b, and compare the checksums of the three files in `data/processed/` with `freeze_md5.txt` (on macOS: `md5 data/processed/features.csv`).
- **Rehearsal.** With `DRY_RUN = True`, notebooks 08 and 09 run on fake test sets made from the development set; the results go to `results/test_dryrun/`.
- **Do not run notebook 10 again.** It overwrites `freeze_md5.txt` and `requirements_frozen.txt`. Running notebook 08 again overwrites `results/test/`; the original results stay in the git history.

## Code

| File | What it does |
|---|---|
| `src/data.py` | reads Dataset 1 and the weather data; converts times to UTC; sorts the sessions |
| `src/features.py` | the 25 features in five groups, built only from information known at plug-in |
| `src/checks.py` | rebuilds the data as it was at plug-in and checks that no feature uses later information |
| `src/split.py` | the development set, the two test sets and the outer folds (grouped by user, stratified by location) |
| `src/models.py` | the four baselines, the three model pipelines and their hyperparameter grids |
| `src/evaluation.py` | scores, nested and repeated cross-validation, and the corrected paired t-test |
| `src/error_analysis.py` | errors by user group, calibration and bounded group loss (Sub-question 3) |
| `src/test_sets.py` | final models, bootstrap intervals over users, grouped permutation importance and the freeze checks |
| `src/plot_style.py` | one plot style for all figures |
| `src/download_weather.py` | downloads the weather data (already run once) |

## Version control

The project became a git repository on 22 November 2026, right before the test-set run. Commit `bd0d82c` contains the frozen data checksums, the code and the protocol. Commit `4baaaa7` adds the real run of notebooks 08 and 09. Later changes are separate commits.
