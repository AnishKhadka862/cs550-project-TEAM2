"""
build_dataset.py — Build the modeling dataset from the trip archives and write it with its summary files.

"""
import pandas as pd

import config
import evaluate
import features

REQUIRED = ["block", "departures", "arrivals", "change", "weekday", "month", "holiday", "temperature", "precipitation",
            "game_start", "game_end", "change_w1", "change_mean4", "change_w52"]


def summary(data):
    """
    Purpose: Summarize every required column: rows, non-missing values, mean, minimum, and maximum.
    In: data (DataFrame) the dataset
    Out: DataFrame with one row per required column
    """

    rows = []

    # one line per required column, rounded so that two correct builds agree exactly
    for column in REQUIRED:
        values = data[column].astype(float)
        rows.append({"column": column, "rows": len(values), "non_missing": int(values.notna().sum()),
                     "mean": round(values.mean(), 4), "min": round(values.min(), 4), "max": round(values.max(), 4)})

    return pd.DataFrame(rows)


def write_outputs(data):
    """
    Purpose: Write the dataset for the later scripts, and the summary and sample files the instructor compares.
    In: data (DataFrame) the dataset
    Out: none
    """

    config.DATASET.parent.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(exist_ok=True)
    data.to_pickle(config.DATASET)
    summary(data).to_csv(config.REPORTS / "dataset_summary.csv", index=False)

    # the sample: three fixed stations over four fixed weeks, the same rows for every team
    sample = data[data["station_id"].isin(config.SAMPLE_STATIONS)
                  & data["day"].between(config.COMPARISON_FIRST, config.COMPARISON_LAST)]
    sample[["station_id", "day"] + REQUIRED].to_csv(config.REPORTS / "dataset_sample.csv", index=False, date_format="%Y-%m-%d")
    print(f"Wrote {config.DATASET.name}, dataset_summary.csv and dataset_sample.csv ({len(sample)} rows)")


def main():
    """
    Purpose: Build the dataset, print the grid checks, and write the dataset and its summary files.
    In: none
    Out: none
    """

    # inputs: the paths of the 35 monthly trip archives (not read yet), the hourly weather,
    # the 100 stations from external/stations.csv, and the game schedule from external/events.csv
    archives, weather, stations, events = features.load_inputs()

    # trips -> counts: the archives are read one at a time and reduced to departures and arrivals
    # per station, day, and block, so the 12 million trips are never in memory at once
    counts = features.count_trips(archives, config.LAST_DAY)

    # counts -> dataset: the complete grid of the 100 stations, then the calendar, weather,
    # game, and history columns; one row per station, day, and block
    data = features.dataset_from_counts(counts, weather, stations, events, config.LAST_DAY)
    if data.empty:
        raise SystemExit("Dataset is empty. Check the input files and the grid before rebuilding.")
    print(f"Dataset: {len(data):,} rows, {data['station_id'].nunique()} stations, {data['day'].min().date()} to {data['day'].max().date()}")

    # the three grid checks compare the dataset with the counts it was built from
    checks = evaluate.grid_checks(data, counts, config.LAST_DAY)

    for name, passed in checks.items():
        print(f"Check, {name}: {passed}")

    if not checks or not all(checks.values()):
        raise SystemExit("Grid checks failed. The dataset and reports were not updated; fix the grid and rerun.")

    write_outputs(data)


if __name__ == "__main__":
    main()
