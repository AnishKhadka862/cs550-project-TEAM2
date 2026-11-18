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

- Deliverable 2 requirement is completed and provided in D2.md file under reports folder.

D2 converts the D1 decisions into the modeling dataset and verifies the baseline. The pipeline builds one row per station, day, and one of four blocks, with net change as the target.

## Project structure

- `notebooks/`: D1 and D2 team notebooks.
- `src/`: D1 analysis plus the D2 build, cutoff, baseline, feature, and evaluation scripts.
- `external/`: Fixed station and game input CSVs.
- `data/baybikes/dev/`: Development trip archives and hourly weather data.
- `data/modeling/`: Generated modeling dataset.
- `reports/`: Required D2 CSV outputs and the written decision report.
- `figures/`: D2 signal and missing-history plots.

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
