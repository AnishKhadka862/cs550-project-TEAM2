"""
check_cutoff.py — Rebuild the dataset without the trips that started at or after a Monday and count the rows of that week whose history features change.

"""
import argparse
from datetime import date

import pandas as pd

import config
import evaluate
import features


def read_monday():
    """
    Purpose: Read a date at midnight on a Monday whose full week lies inside validation and the grid.
    In: none (the --monday option)
    Out: Timestamp of the Monday
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--monday", required=True, help="a Monday in the validation period, YYYY-MM-DD")
    value = parser.parse_args().monday
    try:
        day = date.fromisoformat(value)
    except ValueError:
        parser.error("Use --monday YYYY-MM-DD, with no time of day.")
    if day.isoformat() != value:
        parser.error("Use --monday YYYY-MM-DD, with no time of day.")
    monday = pd.Timestamp(day)
    sunday = monday + pd.Timedelta(days=6)
    if monday.weekday() != 0:
        parser.error(f"{value} is not a Monday.")
    if monday < config.MIN_VALIDATION_FIRST or not (config.TRAIN_END <= monday and sunday <= config.VALID_LAST):
        parser.error("The full Monday-to-Sunday week must lie inside the validation period set in config.py.")
    if sunday > config.LAST_DAY:
        parser.error("The full week must lie inside the grid ending on LAST_DAY in config.py.")

    return monday


def main():
    """
    Purpose: Run the cutoff test for one Monday and write its result.
    In: none
    Out: none
    """

    # the Monday whose forecast time is tested, for example 2026-08-17
    monday = read_monday()

    # the dataset as build_dataset.py wrote it, built from every trip
    data = pd.read_pickle(config.DATASET)

    # the same inputs build_dataset.py used; cutoff_test builds the dataset a second time from them,
    # without the trips that started from the Monday on, and compares the rows of that week
    archives, weather, stations, events = features.load_inputs()

    # every station needs all 28 blocks, so an empty or incomplete week cannot pass the test
    days = pd.date_range(monday, periods=7, freq="D")
    expected = pd.MultiIndex.from_product([stations, days, [1, 2, 3, 4]], names=["station_id", "day", "block"])
    week = data[(data["day"] >= monday) & (data["day"] < monday + pd.Timedelta(days=7))]
    actual = pd.MultiIndex.from_frame(week[["station_id", "day", "block"]])
    if expected.empty or not actual.is_unique or len(actual) != len(expected) or not expected.isin(actual).all():
        raise SystemExit("Cutoff check needs a complete week for every station. Fix the dataset and rebuild it.")

    changed = evaluate.cutoff_test(data, archives, weather, stations, events, config.LAST_DAY, monday)
    if changed.empty or not changed.index.is_unique or set(changed.index) != set(features.HISTORY):
        raise SystemExit("Cutoff test must report every feature in features.HISTORY exactly once.")

    # one row per history feature: how many rows of the week changed; every count should be 0
    table = changed.rename("rows_changed").rename_axis("feature").reset_index()
    table["monday"] = str(monday.date())
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORTS / "cutoff_check.csv", index=False)
    print(table.to_string(index=False))
    if not changed.eq(0).all():
        raise SystemExit("Cutoff check failed. See reports/cutoff_check.csv, fix the features, and rerun.")


if __name__ == "__main__":
    main()
