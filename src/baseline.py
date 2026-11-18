"""
baseline.py — Mean absolute error of the baseline model, the 4-week mean, on the validation rows and on the comparison weeks.

"""
import pandas as pd

import config
import evaluate


def main():
    """
    Purpose: Compute the baseline model's error breakdown on two sets of rows and write it.
    In: none
    Out: none
    """

    # the dataset as build_dataset.py wrote it, without the rows that have no 4-week mean
    data = pd.read_pickle(config.DATASET).dropna(subset=["change_mean4"])

    # two sets of rows: the team's validation weeks from config.py, and the comparison weeks shared by all teams
    valid = data[data["day"].between(config.TRAIN_END, config.VALID_LAST)]
    weeks = data[data["day"].between(config.COMPARISON_FIRST, config.COMPARISON_LAST)]
    if valid.empty or weeks.empty:
        raise SystemExit("No baseline rows in validation or the comparison weeks. Check the dates and missing history.")
    print(f"Training rows {(data['day'] < config.TRAIN_END).sum():,} after dropping rows without change_mean4")
    print(f"Validation rows {len(valid):,} ({config.TRAIN_END.date()} to {config.VALID_LAST.date()}), comparison rows {len(weeks):,}")

    # the baseline model's forecast is the column change_mean4; mae_breakdown compares it with the net change
    on_valid = evaluate.mae_breakdown(valid, {"mae": valid["change_mean4"]})["mae"]
    on_weeks = evaluate.mae_breakdown(weeks, {"mae": weeks["change_mean4"]})["mae"]

    # one row per breakdown: overall, the four blocks, weekday, weekend
    table = pd.DataFrame({"validation": on_valid, "comparison_weeks": on_weeks}).rename_axis("breakdown").reset_index()
    table.to_csv(config.REPORTS / "baseline_mae.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
