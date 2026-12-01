"""
train_final.py — Fit the final model from the team's recorded decisions and write everything the production run needs.

From the repository root:
  python src/train_final.py --dev data/baybikes/dev --config models/final/config.json
Writes model.joblib, stations.csv, and training_period.txt next to the config file.
Complete as supplied; the decisions are in models/final/config.json.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import features
import models

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_model(settings):
    """
    Purpose: Build the unfitted model that the config file names.
    In: settings (dict) config.json with model ("linear" or "nonlinear") and params
    Out: unfitted scikit-learn Pipeline
    """

    if settings["model"] == "linear":
        return models.linear_model(**settings["params"])

    return models.nonlinear_model(**settings["params"])


def main():
    """
    Purpose: Build the dataset from the dev data, fit on training rows or on training and validation rows as the config says, and save the files.
    In: none; command-line arguments --dev and --config
    Out: none
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    out = config_path.parent
    settings = json.loads(config_path.read_text())
    train_end, valid_last = pd.Timestamp(settings["train_end"]), pd.Timestamp(settings["valid_last"])

    # the dataset as in D2, up to the last validation day
    archives = features.trip_archives(args.dev)
    weather = pd.read_csv(Path(args.dev) / "weather_hourly.csv")
    stations = list(pd.read_csv(REPO_ROOT / "external" / "stations.csv")["station_id"])
    events = pd.read_csv(REPO_ROOT / "external" / "events.csv")
    data = features.build_dataset(archives, weather, stations, events, valid_last).dropna(subset=["change_mean4"])
    train = data[data["day"] < train_end]
    valid = data[data["day"].between(train_end, valid_last)]

    fitted = train

    if settings["refit_on_validation"]:
        fitted = pd.concat([train, valid])

    model = make_model(settings).fit(models.model_matrix(fitted, stations), fitted["change"])
    joblib.dump(model, out / "model.joblib", compress=3)
    pd.Series(stations, name="station_id").to_csv(out / "stations.csv", index=False)
    (out / "training_period.txt").write_text(f"{fitted['day'].min().date()}\n{fitted['day'].max().date()}\n")
    print(f"Fitted the {settings['model']} model on {len(fitted):,} rows, {fitted['day'].min().date()} to {fitted['day'].max().date()}; files in {out}")


if __name__ == "__main__":
    main()
