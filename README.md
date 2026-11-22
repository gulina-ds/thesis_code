# Predicting EV charging energy at plug-in — thesis code

Code for the master thesis *Predicting Residential Electric Vehicle Charging Energy at Plug-in for Returning and New Users* (MSc Data Science & Society, Tilburg University, 2026).

## Folder structure

```
thesis_code/
├── data/
│   ├── raw/                 Dataset 1 (not under version control)
│   ├── external/            hourly weather, made by src/download_weather.py
│   └── processed/           the feature table (notebook 02) and the split list (notebook 03)
├── notebooks/
│   ├── 01_eda.ipynb         Sprint 1: exploratory data analysis
│   ├── 02_features.ipynb    Sprint 2: cleaning, features and checks
│   ├── 03_split.ipynb       Sprint 3: development set, two test sets and cross-validation folds
│   ├── 04_cross_validation.ipynb  Sprint 3: baselines and nested cross-validation (saves results/)
│   └── 05_interim_results.ipynb   Sprint 3: results table, folds, overfitting, errors
├── src/
│   ├── data.py              reads the sessions and the weather; times to UTC
│   ├── features.py          the 25 features in five groups (known at plug-in)
│   ├── checks.py            checks that no feature uses information from after the plug-in
│   ├── split.py             the development set, the two test sets and the outer folds
│   ├── models.py            the four baselines, the three model pipelines and their grids
│   ├── evaluation.py        scores, cross-validation of the baselines, nested cross-validation
│   ├── plot_style.py        one plot style for all figures
│   └── download_weather.py  downloads the weather data (run once)
├── results/                 cross-validation results (made by notebook 04, read by 05)
├── figures/                 figures made by the notebooks (PDF for LaTeX, PNG for Word)
├── AI_use_log.md            where and how AI tools were used (for the AI statement)
├── requirements.txt
└── README.md
```

## Data

**Charging sessions.** Only Dataset 1 (`Dataset1_charging_reports.csv`) is used:

> Sørensen, Å. L., Sartori, I., Lindberg, K. B., & Andresen, I. (2024). Electric vehicle charging dataset with 35,000 charging sessions from 12 residential locations in Norway. *Data in Brief*. Data: https://doi.org/10.5281/zenodo.12730566

Put the file in `data/raw/`. Datasets 2–4 of the same release are not used, because they are computed from the target.

**Weather.** Hourly air temperature and precipitation from the Open-Meteo historical weather API, model ERA5 (Hersbach et al., 2020; licence CC BY 4.0), for one point per town. Download it once (needs internet, about a minute):

```bash
python src/download_weather.py
```

This writes `data/external/weather_hourly.csv` (UTC) and `data/external/weather_locations.csv` (the point each location uses, its coordinates and the download date). The coordinates come from Sørensen et al. (2024); see the comments in the script for how they were converted.

## Setup (macOS)

```bash
cd ~/Desktop/thesis_info_2026/thesis_code
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Then open `notebooks/01_eda.ipynb` and choose *Run → Run All Cells*. The notebook saves its figures in `figures/`.

## Notebooks

| Notebook | Sprint | Content |
|---|---|---|
| `01_eda.ipynb` | 1 | data quality, target, locations and users, time patterns, first user-history and location features, new users, leakage risks, preprocessing decisions |
| `02_features.ipynb` | 2 | loads the data with `src/`, checks the weather data, builds the 25 features, checks that they only use information known at plug-in, saves `data/processed/features.csv` |
| `03_split.ipynb` | 3 | splits the sessions into a development set, a returning-user test set and a new-user test set, divides the development users into 5 outer folds, and saves `data/processed/split.csv` |
| `04_cross_validation.ipynb` | 3 | cross-validates the four baselines and runs the nested cross-validation of Ridge, Random Forest and LightGBM on the development set; saves scores, chosen hyperparameters and out-of-fold predictions in `results/` (10–30 minutes) |
| `05_interim_results.ipynb` | 3 | the first results table, results per fold, overfitting, chosen hyperparameters, predicted versus actual, first error analysis |

Run the notebooks in order: `02_features.ipynb` needs the weather data, and the later notebooks need `data/processed/features.csv`.

The code was tested with Python 3.10 (pandas 2.3, NumPy 2.2, Matplotlib 3.10) and Python 3.13 (pandas 3.0, NumPy 2.5, Matplotlib 3.11). Exact package versions will be pinned in `requirements.txt` before the codebase is submitted (Sprint 6).
