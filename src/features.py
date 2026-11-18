"""
features.py — Read the trip archives and build the modeling dataset: grid, calendar, weather, games, and history.

"""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import config

# Add the name of each optional history feature here so that the cutoff test checks it too.
HISTORY = ["change_w1", "change_mean4", "change_w52"]
VENUE_STATION = {"Oracle Park": "SF-I30", "Chase Center": "SF-M30-2"}


def trip_archives(folder):
    """
    Purpose: List the monthly trip archives in a folder in date order.
    In: folder (str or Path) folder holding the zip archives
    Out: list of Path objects, sorted by file name
    """

    return sorted(Path(folder).glob("*.zip"))


def load_inputs():
    """
    Purpose: Load everything the dataset is built from; the trip archives are listed here and read later, one at a time.
    In: none (paths from config.py)
    Out: tuple of (list of archive paths, hourly weather DataFrame, list of 100 station IDs, game schedule DataFrame)
    """

    archives = trip_archives(config.DEV_DIR)
    weather = pd.read_csv(config.DEV_DIR / "weather_hourly.csv")
    stations = list(pd.read_csv(config.EXTERNAL / "stations.csv")["station_id"])
    events = pd.read_csv(config.EXTERNAL / "events.csv")

    return archives, weather, stations, events


def read_archive(path):
    """
    Purpose: Read the needed columns of one monthly archive, with started_at and ended_at as timestamps.
    In: path (Path) one zip archive
    Out: DataFrame with ride_id, started_at, ended_at, start_station_id, end_station_id
    """

    needed = ["ride_id", "started_at", "ended_at", "start_station_id", "end_station_id"]
    with zipfile.ZipFile(path) as archive:
        members = [
            member for member in archive.namelist()
            if member.lower().endswith(".csv")
            and "__MACOSX/" not in member
            and not Path(member).name.startswith("._")
        ]
        if len(members) != 1:
            raise ValueError(f"Expected one trip CSV in {path}; found {members}")
        with archive.open(members[0]) as csv_file:
            trips = pd.read_csv(csv_file, usecols=needed, low_memory=False)

    trips["started_at"] = pd.to_datetime(trips["started_at"], format="mixed", errors="coerce")
    trips["ended_at"] = pd.to_datetime(trips["ended_at"], format="mixed", errors="coerce")
    return trips


def block_of(timestamps):
    """
    Purpose: Assign each timestamp to its block: 1 for 6-10 AM, 2 for 10 AM-3 PM, 3 for 3-7 PM, 4 for 7 PM-midnight, 0 for midnight-6 AM.
    In: timestamps (Series of datetime) start or end times
    Out: Series or numpy array of integers 0 to 4
    """

    hours = pd.to_datetime(timestamps).dt.hour
    return pd.Series(
        np.select(
            [hours.between(6, 9), hours.between(10, 14), hours.between(15, 18), hours.between(19, 23)],
            [1, 2, 3, 4],
            default=0,
        ),
        index=timestamps.index,
    )


def count_trips(archives, last_day, cutoff=None):
    """
    Purpose: Count departures and arrivals per station, day, and block, reading one archive at a time and skipping rides already counted.
    In: archives (list of Path) monthly archives in date order; last_day (Timestamp) last day kept; cutoff (Timestamp or None) drop every trip that started at or after it
    Out: DataFrame with station_id, day, block, departures, arrivals
    """

    parts_departures = []
    parts_arrivals = []
    previous = set()
    cutoff = None if cutoff is None else pd.Timestamp(cutoff)

    for path in archives:
        trips = read_archive(path)
        repeated = trips["ride_id"].notna() & trips["ride_id"].isin(previous)
        trips = trips.loc[~repeated].copy()
        previous = set(trips["ride_id"].dropna())

        if cutoff is not None:
            trips = trips.loc[trips["started_at"].isna() | (trips["started_at"] < cutoff)]
        trips = trips.loc[trips["started_at"].le(pd.Timestamp(last_day) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))]

        departures = trips.assign(
            day=trips["started_at"].dt.normalize(),
            block=block_of(trips["started_at"]),
        )
        departures = departures[
            departures["start_station_id"].notna()
            & (departures["block"] > 0)
        ].groupby(
            ["start_station_id", "day", "block"], observed=True
        ).size()
        if not departures.empty:
            parts_departures.append(departures.rename("departures"))

        arrivals = trips.assign(
            day=trips["ended_at"].dt.normalize(),
            block=block_of(trips["ended_at"]),
        )
        arrivals = arrivals[
            arrivals["end_station_id"].notna()
            & (arrivals["block"] > 0)
            & arrivals["day"].le(pd.Timestamp(last_day))
        ].groupby(
            ["end_station_id", "day", "block"], observed=True
        ).size()
        if not arrivals.empty:
            parts_arrivals.append(arrivals.rename("arrivals"))

    empty = pd.Series(dtype="int64")
    departure_counts = (
        pd.concat(parts_departures).groupby(level=[0, 1, 2]).sum()
        if parts_departures else empty
    )
    arrival_counts = (
        pd.concat(parts_arrivals).groupby(level=[0, 1, 2]).sum()
        if parts_arrivals else empty
    )

    if departure_counts.empty and arrival_counts.empty:
        return pd.DataFrame(columns=["station_id", "day", "block", "departures", "arrivals"])

    counts = pd.concat({"departures": departure_counts, "arrivals": arrival_counts}, axis=1).fillna(0)
    counts = counts.rename_axis(["station_id", "day", "block"]).reset_index()
    counts[["departures", "arrivals"]] = counts[["departures", "arrivals"]].astype(int)
    return counts


def build_grid(counts, stations, last_day):
    """
    Purpose: Build the complete grid of the stations from each station's first day to last_day, with the net change; a block without trips has 0.
    In: counts (DataFrame) from count_trips; stations (list) station IDs; last_day (Timestamp) last day of the grid
    Out: DataFrame with station_id, day, block (1 to 4), departures, arrivals, change
    """

    station_set = set(stations)
    first_days = (
        counts[counts["station_id"].isin(station_set)]
        .groupby("station_id", observed=True)["day"].min()
    )
    grids = []
    last_day = pd.Timestamp(last_day)
    for station in stations:
        if station not in first_days:
            continue
        first_day = pd.Timestamp(first_days.loc[station])
        days = pd.date_range(first_day, last_day, freq="D")
        index = pd.MultiIndex.from_product(
            [[station], days, [1, 2, 3, 4]],
            names=["station_id", "day", "block"],
        )
        grid = index.to_frame(index=False)
        station_counts = counts[counts["station_id"] == station]
        grid = grid.merge(station_counts, on=["station_id", "day", "block"], how="left")
        grid[["departures", "arrivals"]] = grid[["departures", "arrivals"]].fillna(0).astype(int)
        grid["change"] = grid["arrivals"] - grid["departures"]
        grids.append(grid)

    if not grids:
        return pd.DataFrame(columns=["station_id", "day", "block", "departures", "arrivals", "change"])
    return pd.concat(grids, ignore_index=True)


def add_calendar(grid):
    """
    Purpose: Add the calendar columns.
    In: grid (DataFrame) station-day-block grid
    Out: DataFrame with weekday (0 Monday to 6 Sunday), month (1 to 12), and holiday (1 on a federal holiday, else 0) added
    """

    grid = grid.copy()
    grid["weekday"] = grid["day"].dt.weekday
    grid["month"] = grid["day"].dt.month
    from pandas.tseries.holiday import USFederalHolidayCalendar
    holidays = USFederalHolidayCalendar().holidays(
        start=grid["day"].min(), end=grid["day"].max()
    )
    grid["holiday"] = grid["day"].isin(holidays).astype(int)
    return grid


def add_weather(grid, weather):
    """
    Purpose: Add the block weather: mean temperature and total precipitation of the block's hours.
    In: grid (DataFrame) station-day-block grid; weather (DataFrame) weather_hourly.csv
    Out: DataFrame with temperature and precipitation added
    """

    weather = weather.copy()
    weather["hour_start"] = pd.to_datetime(weather["hour_start"], format="mixed", errors="coerce")
    weather["day"] = weather["hour_start"].dt.normalize()
    weather["block"] = block_of(weather["hour_start"])
    block_weather = weather[weather["block"] > 0].groupby(
        ["day", "block"], observed=True
    ).agg(
        temperature=("temperature_2m", "mean"),
        precipitation=("precipitation", "sum"),
    ).reset_index()
    grid = grid.merge(block_weather, on=["day", "block"], how="left")
    return grid


def add_game_flags(grid, events):
    """
    Purpose: Add game_start and game_end: 1 where a home game starts or ends in the block at the venue's station (VENUE_STATION), else 0.
    In: grid (DataFrame) station-day-block grid; events (DataFrame) external/events.csv
    Out: DataFrame with game_start and game_end added
    """

    grid = grid.copy()
    games = events.copy()
    games["start"] = pd.to_datetime(games["start"], format="mixed", errors="coerce")
    for moment, hours in (("start", 0), ("end", 3)):
        stamp = games["start"] + pd.Timedelta(hours=hours)
        flags = pd.DataFrame({
            "station_id": games["venue"].map(VENUE_STATION),
            "day": stamp.dt.normalize(),
            "block": block_of(stamp),
        })
        flags = flags[
            flags["station_id"].notna() & (flags["block"] > 0)
        ].drop_duplicates().assign(**{f"game_{moment}": 1})
        grid = grid.merge(
            flags, on=["station_id", "day", "block"], how="left"
        )
        grid[f"game_{moment}"] = grid[f"game_{moment}"].fillna(0).astype(int)
    return grid


def add_history(grid):
    """
    Purpose: Add the history features in HISTORY, each from weeks before the row's forecast week only.
    In: grid (DataFrame) complete grid sorted by station, day, and block
    Out: DataFrame with change_w1, change_mean4, change_w52, and any history features of the team's own added
    """

    grid = grid.sort_values(["station_id", "day", "block"]).reset_index(drop=True)
    by_station = grid.groupby("station_id", sort=False)["change"]
    grid["change_w1"] = by_station.shift(28)
    grid["change_mean4"] = sum(
        by_station.shift(28 * weeks) for weeks in range(1, 5)
    ) / 4
    grid["change_w52"] = by_station.shift(28 * 52)
    return grid


def dataset_from_counts(counts, weather, stations, events, last_day):
    """
    Purpose: Turn trip counts into the modeling dataset: grid, calendar, weather, games, and history, in that order.
    In: counts (DataFrame) from count_trips; weather (DataFrame) hourly weather; stations (list) station IDs; events (DataFrame) home games; last_day (Timestamp) last grid day
    Out: DataFrame, one row per station-block, sorted by station, day, and block
    """

    grid = build_grid(counts, stations, last_day)
    grid = add_calendar(grid)
    grid = add_weather(grid, weather)
    grid = add_game_flags(grid, events)
    grid = grid.sort_values(["station_id", "day", "block"]).reset_index(drop=True)

    return add_history(grid)


def build_dataset(archives, weather, stations, events, last_day, cutoff=None):
    """
    Purpose: Read the archives and return the modeling dataset, optionally without the trips from a cutoff on.
    In: archives (list of Path) monthly archives; weather (DataFrame) hourly weather; stations (list) station IDs; events (DataFrame) home games; last_day (Timestamp) last grid day; cutoff (Timestamp or None) drop trips that started at or after it
    Out: DataFrame, the modeling dataset
    """

    counts = count_trips(archives, last_day, cutoff)

    return dataset_from_counts(counts, weather, stations, events, last_day)
