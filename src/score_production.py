"""
score_production.py — Forecast every station-block of the production month. Fits nothing.

From the repository root:
  python src/score_production.py --dev data/baybikes/dev --production PRODUCTION_DIR --output predictions.csv
PRODUCTION_DIR holds one monthly trip archive and weather_hourly.csv for that month. Complete as supplied.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

import features
import models

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "models" / "final"


def production_month(archive):
    """
    Purpose: Find the calendar month in which most trips of the production archive started.
    In: archive (Path) the production trip archive
    Out: tuple of (first day, last day) of that month as Timestamps
    """

    month = features.read_archive(archive)["started_at"].dt.to_period("M").mode()[0]

    return month.start_time, month.end_time.normalize()


def main():
    """
    Purpose: Build the production-month features from the dev and production trips, apply the saved model, and write the forecasts.
    In: none; command-line arguments --dev, --production, --output
    Out: none
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True)
    parser.add_argument("--production", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    stations = list(pd.read_csv(MODEL_DIR / "stations.csv")["station_id"])
    model = joblib.load(MODEL_DIR / "model.joblib")
    events = pd.read_csv(REPO_ROOT / "external" / "events.csv")
    production_archives = features.trip_archives(args.production)
    assert len(production_archives) == 1, f"Expected one production archive, found {len(production_archives)}"
    first_day, last_day = production_month(production_archives[0])

    # dev and production weather in one series; the production file wins where both hold an hour
    weather = pd.concat([pd.read_csv(Path(args.dev) / "weather_hourly.csv"), pd.read_csv(Path(args.production) / "weather_hourly.csv")])
    weather = weather.drop_duplicates("hour_start", keep="last")

    # the D2 functions on dev and production trips; count_trips skips rides that appear in two archives
    data = features.build_dataset(features.trip_archives(args.dev) + production_archives, weather, stations, events, last_day)
    rows = data[data["day"].between(first_day, last_day)].reset_index(drop=True)
    forecast = model.predict(models.model_matrix(rows, stations))
    out = pd.DataFrame({"station_id": rows["station_id"], "date": rows["day"].dt.strftime("%Y-%m-%d"),
                        "block": rows["block"].astype(int), "forecast_change": forecast.round(3)})
    out.to_csv(args.output, index=False)
    print(f"{len(out):,} forecasts for {first_day.date()} to {last_day.date()}")


if __name__ == "__main__":
    main()
