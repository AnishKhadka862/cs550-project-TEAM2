"""
evaluate.py — Grid checks, the error breakdown, and the cutoff test.

Every function that raises NotImplementedError is the team's work; keep its name, arguments, and output as the
docstring states.
"""
import numpy as np
import pandas as pd

import features


def grid_checks(data, counts, last_day):
    """
    Purpose: Run the three grid checks: rows per station equal 4 times its days; no station, day, and block twice; total departures and total arrivals equal a direct count from counts.
    In: data (DataFrame) the dataset; counts (DataFrame) from features.count_trips; last_day (Timestamp) last grid day
    Out: dict of check name to True or False
    """

    rows_per_station = data.groupby("station_id").size()
    expected_rows = (
        data.groupby("station_id")["day"].nunique().mul(4)
        .reindex(rows_per_station.index)
    )
    complete_rows = bool((rows_per_station == expected_rows).all())

    keys = data[["station_id", "day", "block"]]
    unique_keys = bool(keys.drop_duplicates().shape[0] == len(keys))

    station_days = data.groupby("station_id")["day"].agg(["min", "max"])
    direct = counts.copy()
    direct["day"] = pd.to_datetime(direct["day"])
    mask = pd.Series(False, index=direct.index)
    for station, bounds in station_days.iterrows():
        station_mask = (
            (direct["station_id"] == station)
            & direct["day"].between(bounds["min"], bounds["max"])
            & direct["day"].between(bounds["min"], pd.Timestamp(last_day))
        )
        mask |= station_mask
    direct = direct[mask]
    total_departures = bool(direct["departures"].sum() == data["departures"].sum())
    total_arrivals = bool(direct["arrivals"].sum() == data["arrivals"].sum())

    return {
        "complete_rows_per_station": complete_rows,
        "unique_station_day_block": unique_keys,
        "departure_and_arrival_totals": total_departures and total_arrivals,
    }


def mae_breakdown(frame, forecasts):
    """
    Purpose: Mean absolute error of one or more forecasts overall, per block, and for weekdays and weekends, on the same rows.
    In: frame (DataFrame) rows with change, block, weekday; forecasts (dict) name to forecast array or Series
    Out: DataFrame with one column per forecast and the rows overall, block 1, block 2, block 3, block 4, weekday, weekend, rounded to 3 decimals
    """

    from sklearn.metrics import mean_absolute_error
    frame = frame.copy()
    rows = ["overall", "block 1", "block 2", "block 3", "block 4", "weekday", "weekend"]
    result = pd.DataFrame(index=rows)
    masks = {
        "overall": np.ones(len(frame), dtype=bool),
        "block 1": frame["block"].eq(1).to_numpy(),
        "block 2": frame["block"].eq(2).to_numpy(),
        "block 3": frame["block"].eq(3).to_numpy(),
        "block 4": frame["block"].eq(4).to_numpy(),
        "weekday": frame["weekday"].between(0, 4).to_numpy(),
        "weekend": frame["weekday"].isin([5, 6]).to_numpy(),
    }
    for name, forecast in forecasts.items():
        forecast = np.asarray(forecast)
        values = [
            round(mean_absolute_error(frame["change"].to_numpy()[mask], forecast[mask]), 3)
            for mask in masks.values()
        ]
        result[name] = values
    return result


def cutoff_test(data, archives, weather, stations, events, last_day, monday):
    """
    Purpose: Rebuild the dataset without the trips that started at or after a Monday and count the rows of that week whose history features change.
    In: data (DataFrame) the full dataset; archives (list of Path); weather, stations, events, last_day as for features.build_dataset; monday (Timestamp) the forecast time
    Out: Series named rows_changed, indexed by every feature in features.HISTORY, including optional history features
    """

    monday = pd.Timestamp(monday)
    rebuilt = features.build_dataset(
        archives, weather, stations, events, last_day, cutoff=monday
    )

    week_original = data[
        data["day"].between(monday, monday + pd.Timedelta(days=6))
    ]
    week_rebuilt = rebuilt[
        rebuilt["day"].between(monday, monday + pd.Timedelta(days=6))
    ]
    keys = ["station_id", "day", "block"]
    original = week_original.set_index(keys).sort_index()
    rebuilt = week_rebuilt.set_index(keys).sort_index()
    aligned = rebuilt.reindex(original.index)

    changed = pd.Series(index=list(features.HISTORY), dtype="int64", name="rows_changed")
    for feature in features.HISTORY:
        comparison = np.isclose(
            original[feature].to_numpy(dtype=float),
            aligned[feature].to_numpy(dtype=float),
            equal_nan=True,
        )
        changed.loc[feature] = int((~comparison).sum())
    return changed
