# cs550-project-TEAM2

## Team members and contributions

- **Anish Khadka** (`AnishKhadka862`): Led D1, implemented and integrated the D2 pipeline, and contributed to feature and baseline decisions.
- **Jaskaran Singh** (`jaskaran699-code`): Focused mainly on data work, validation, and peer review.
- **Prabhjot Saini** (`prabhjotsaini9`): Contributed to data work, analysis, and peer review.
- **Sarabjot Saini**: Contributed to data work, analysis, and peer review.

## Deliverable 1

D1 explored the Bay Bikes data and fixed the station-block target, validation split, and development decisions:

- **Validation period:** August 3-30, 2026
- **Training cutoff:** August 3, 2026
- **Notebooks:** `notebooks/D1_team.ipynb`
- **Reusable D1 analysis:** `src/d1_analysis.py`

## Deliverable 2

D2 converts the D1 decisions into the modeling dataset and verifies the baseline. The pipeline builds one row per station, day, and one of four blocks, with net change as the target.

The written report is [reports/D2.md](reports/D2.md), and the exploration notebook is [notebooks/D2_team.ipynb](notebooks/D2_team.ipynb).

## Deliverable 3

D3 trains a regularized linear model and a nonlinear model, compares them with the D2 four-week-mean baseline, and prepares a saved model for production scoring. The analysis notebook is [notebooks/D3_team.ipynb](notebooks/D3_team.ipynb), and the report with the search results, validation table, figures, and production evidence is [reports/D3.md](reports/D3.md).

The selected models are Lasso with `alpha=0.01` and histogram gradient boosting with `learning_rate=0.1` and `max_leaf_nodes=63`. On the fixed August 3-30, 2026 validation period, their overall MAEs are 4.071 and 3.962 bikes, respectively, compared with 4.182 for the baseline. The production configuration selects the nonlinear model and refits on training and validation rows through August 30, 2026.

## Project structure

- `notebooks/`: D1, D2, and D3 team notebooks.
- `src/`: D1 analysis; D2 dataset, feature, baseline, and evaluation scripts; D3 model, search, comparison, report, training, and scoring scripts.
- `external/`: Fixed station and game input CSVs.
- `data/baybikes/dev/`: Development trip archives and hourly weather data.
- `data/modeling/`: Generated modeling dataset.
- `models/final/`: Production configuration, saved model, station list, and training-period record.
- `reports/`: D2 and D3 tables, cutoff evidence, and written reports.
- `figures/`: D2 exploration and D3 model and forecast figures.

## D3 pipeline

Use Python 3.10.6 and install the pinned packages in `requirements.txt`. Run these commands from the repository root, in order:

```bash
python src/build_dataset.py
python src/search.py
python src/compare.py
python src/report.py
python src/train_final.py --dev data/baybikes/dev --config models/final/config.json
python src/score_production.py --dev data/baybikes/dev --production PRODUCTION_DIR --output predictions.csv
```

`PRODUCTION_DIR` must contain one monthly trip archive and that month's `weather_hourly.csv`. The scoring script loads the saved model and writes `predictions.csv` with `station_id`, `date`, `block`, and `forecast_change`; it does not fit a model. The supplied August 2026 smoke test generated 12,400 forecasts and printed `D3 scoring interface OK`. See [reports/D3.md](reports/D3.md) for MAE results, cutoff checks, figure captions, and the decision record.

The D3 submission spec also calls for the team issue and reviewed pull request links, member-authored contribution reflections, and a pushed `d3-final` tag. Add those team-specific items before final submission.

## D2 pipeline

Run these commands from the repository root in order:

```bash
python3 src/build_dataset.py
python3 src/check_cutoff.py --monday 2026-08-17
python3 src/baseline.py
```

The scripts generate:

- `data/modeling/dataset.pkl`
- `reports/dataset_summary.csv`
- `reports/dataset_sample.csv`
- `reports/cutoff_check.csv`
- `reports/baseline_mae.csv`

The dataset build should print all three grid checks as `True`, and the cutoff check should report 0 changed rows for `change_w1`, `change_mean4`, and `change_w52`.
