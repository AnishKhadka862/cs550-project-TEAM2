"""Memory-conscious analysis helpers for the D1 Bay Bikes notebook."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
import sqlite3
import tempfile
import zipfile

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "ride_id",
    "rideable_type",
    "started_at",
    "ended_at",
    "start_station_name",
    "start_station_id",
    "end_station_name",
    "end_station_id",
    "start_lat",
    "start_lng",
    "end_lat",
    "end_lng",
    "member_casual",
]
STRING_COLUMNS = ["ride_id", "start_station_id", "end_station_id"]
BLOCK_LABELS = ["6-10 AM", "10 AM-3 PM", "3-7 PM", "7 PM-midnight"]
BLOCK_BY_HOUR = {
    **{hour: BLOCK_LABELS[0] for hour in range(6, 10)},
    **{hour: BLOCK_LABELS[1] for hour in range(10, 15)},
    **{hour: BLOCK_LABELS[2] for hour in range(15, 19)},
    **{hour: BLOCK_LABELS[3] for hour in range(19, 24)},
}
MONTH_PATTERN = re.compile(r"^(\d{6})-baybikes-tripdata.*\.zip$", re.IGNORECASE)


def _csv_member(archive: zipfile.ZipFile) -> str:
    members = [
        item.filename
        for item in archive.infolist()
        if not item.is_dir()
        and item.filename.lower().endswith(".csv")
        and not Path(item.filename).name.startswith("._")
        and not item.filename.startswith("__MACOSX/")
    ]
    if len(members) != 1:
        raise ValueError(f"Expected exactly one trip CSV in {archive.filename}; found {members}")
    return members[0]


def _date_and_block(parsed: pd.Series) -> tuple[pd.Series, pd.Series]:
    dates = parsed.dt.strftime("%Y-%m-%d")
    hours = parsed.dt.hour
    blocks = hours.map(BLOCK_BY_HOUR)
    return dates, blocks


def _event_counts(
    frame: pd.DataFrame,
    station_column: str,
    dates: pd.Series,
    blocks: pd.Series,
    measure: str,
) -> pd.DataFrame:
    station_ids = frame[station_column]
    valid = (
        station_ids.notna()
        & station_ids.str.startswith("SF-", na=False)
        & dates.notna()
        & blocks.notna()
    )
    if not valid.any():
        return pd.DataFrame(columns=["station", "day", "block", measure])
    rows = pd.DataFrame(
        {
            "station": station_ids.loc[valid].to_numpy(),
            "day": dates.loc[valid].to_numpy(),
            "block": blocks.loc[valid].to_numpy(),
        }
    )
    return (
        rows.groupby(["station", "day", "block"], observed=True)
        .size()
        .rename(measure)
        .reset_index()
    )


def run_d1_audit(data_dir: Path, cutoff: str = "2026-08-03") -> dict[str, object]:
    """Scan monthly archives in chunks, deduplicate by ride_id, and aggregate D1 evidence."""
    data_dir = Path(data_dir).resolve()
    cutoff_ts = pd.Timestamp(cutoff)
    archive_paths = sorted(data_dir.glob("*.zip"))
    archives = []
    for path in archive_paths:
        match = MONTH_PATTERN.match(path.name)
        if not match:
            raise ValueError(f"Unexpected monthly archive name: {path.name}")
        archives.append((match.group(1), path))
    if len(archives) != 35:
        raise ValueError(f"Expected 35 monthly archives, found {len(archives)}")
    if len({month for month, _ in archives}) != 35:
        raise ValueError("Monthly archive names do not identify 35 unique months")
    expected_months = pd.period_range("2023-10", "2026-08", freq="M").strftime("%Y%m")
    found_months = [month for month, _ in archives]
    if found_months != list(expected_months):
        raise ValueError("Monthly archives do not cover October 2023 through August 2026")

    month_rows = []
    duplicate_files = []
    duplicate_pair_ids = defaultdict(set)
    dtype_profiles = {column: set() for column in RAW_COLUMNS}
    missing_counts = Counter()
    missing_both_station_rows = 0
    monthly_departures = Counter()
    hourly_day_counts = Counter()
    training_starts = Counter()
    recent_training_starts = Counter()
    station_bounds: dict[str, list[str]] = {}
    timezone_suffix_count = 0
    timestamp_parse_failures = Counter()
    ended_before_started = 0
    zero_duration = 0
    data_start = None
    data_end = None
    departure_day_start = None
    departure_day_end = None
    raw_total = 0
    retained_total = 0
    same_file_duplicate_rows = 0
    cross_month_duplicate_rows = 0
    cross_month_duplicate_ids = 0

    with tempfile.TemporaryDirectory(prefix="cs550-d1-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "d1_audit.sqlite")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA cache_size=-32768")
        connection.execute(
            "CREATE TABLE seen_ids (ride_id TEXT PRIMARY KEY, first_file TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TEMP TABLE incoming_ids (ride_id TEXT PRIMARY KEY)"
        )
        connection.execute(
            "CREATE TABLE event_counts ("
            "station TEXT NOT NULL, day TEXT NOT NULL, block TEXT NOT NULL, "
            "departures INTEGER NOT NULL DEFAULT 0, arrivals INTEGER NOT NULL DEFAULT 0, "
            "PRIMARY KEY (station, day, block))"
        )
        connection.execute(
            "CREATE TABLE cross_month_ids (ride_id TEXT PRIMARY KEY)"
        )

        for month, path in archives:
            file_raw = 0
            file_retained = 0
            file_cross_ids = set()
            month_start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
            with zipfile.ZipFile(path) as archive:
                member = _csv_member(archive)
                with archive.open(member) as csv_file:
                    chunks = pd.read_csv(
                        csv_file,
                        usecols=RAW_COLUMNS,
                        dtype={column: "string" for column in STRING_COLUMNS},
                        chunksize=200_000,
                        low_memory=False,
                    )
                    for chunk in chunks:
                        chunk_raw = len(chunk)
                        file_raw += chunk_raw
                        raw_total += chunk_raw
                        for column in RAW_COLUMNS:
                            dtype_profiles[column].add(str(chunk[column].dtype))

                        ids = chunk["ride_id"]
                        same_chunk_duplicate_mask = ids.notna() & ids.duplicated(keep="first")
                        same_chunk_duplicates = int(same_chunk_duplicate_mask.sum())
                        same_file_duplicate_rows += same_chunk_duplicates
                        chunk = pd.concat(
                            [
                                chunk.loc[ids.isna()],
                                chunk.loc[ids.notna() & ~same_chunk_duplicate_mask],
                            ],
                            ignore_index=True,
                        )

                        unique_ids = (
                            chunk["ride_id"].dropna().drop_duplicates().astype(str).tolist()
                        )
                        connection.execute("DELETE FROM incoming_ids")
                        connection.executemany(
                            "INSERT OR IGNORE INTO incoming_ids (ride_id) VALUES (?)",
                            ((ride_id,) for ride_id in unique_ids),
                        )
                        existing = connection.execute(
                            "SELECT incoming_ids.ride_id, seen_ids.first_file "
                            "FROM incoming_ids JOIN seen_ids USING (ride_id)"
                        ).fetchall()
                        old_ids = {ride_id for ride_id, _ in existing}
                        cross_ids = {
                            ride_id
                            for ride_id, first_file in existing
                            if first_file != path.name
                        }
                        for ride_id, first_file in existing:
                            if first_file != path.name:
                                duplicate_pair_ids[(first_file, path.name)].add(ride_id)
                        same_file_existing = len(existing) - len(cross_ids)
                        file_cross_ids.update(cross_ids)
                        cross_month_duplicate_rows += len(cross_ids)
                        if cross_ids:
                            connection.executemany(
                                "INSERT OR IGNORE INTO cross_month_ids (ride_id) VALUES (?)",
                                ((ride_id,) for ride_id in cross_ids),
                            )
                        same_file_duplicate_rows += same_file_existing

                        connection.execute(
                            "INSERT OR IGNORE INTO seen_ids (ride_id, first_file) "
                            "SELECT ride_id, ? FROM incoming_ids",
                            (path.name,),
                        )
                        kept_mask = chunk["ride_id"].isna() | ~chunk["ride_id"].isin(old_ids)
                        kept = chunk.loc[kept_mask].copy()
                        file_retained += len(kept)
                        retained_total += len(kept)

                        missing_counts.update(
                            {
                                column: int(count)
                                for column, count in kept[RAW_COLUMNS].isna().sum().items()
                            }
                        )
                        missing_both_station_rows += int(
                            (
                                kept["start_station_id"].isna()
                                & kept["end_station_id"].isna()
                            ).sum()
                        )
                        start_dt = pd.to_datetime(
                            kept["started_at"], format="mixed", errors="coerce"
                        )
                        end_dt = pd.to_datetime(
                            kept["ended_at"], format="mixed", errors="coerce"
                        )
                        timestamp_parse_failures["started_at"] += int(
                            (kept["started_at"].notna() & start_dt.isna()).sum()
                        )
                        timestamp_parse_failures["ended_at"] += int(
                            (kept["ended_at"].notna() & end_dt.isna()).sum()
                        )
                        timezone_suffix_count += int(
                            kept[["started_at", "ended_at"]]
                            .astype("string")
                            .apply(
                                lambda column: column.str.contains(
                                    r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, na=False
                                )
                            )
                            .to_numpy()
                            .sum()
                        )
                        comparable = start_dt.notna() & end_dt.notna()
                        ended_before_started += int(
                            (comparable & end_dt.lt(start_dt)).sum()
                        )
                        zero_duration += int(
                            (comparable & end_dt.eq(start_dt)).sum()
                        )

                        valid_start = start_dt.notna()
                        if valid_start.any():
                            start_days = start_dt.loc[valid_start].dt.strftime("%Y-%m-%d")
                            start_hours = start_dt.loc[valid_start].dt.hour
                            for key, count in (
                                pd.DataFrame({"day": start_days, "hour": start_hours})
                                .groupby(["day", "hour"])
                                .size()
                                .items()
                            ):
                                hourly_day_counts[key] += int(count)
                            monthly_departures[month] += int(
                                (start_dt.loc[valid_start] < month_start).sum()
                            )
                            all_dates = start_dt.loc[valid_start].dt.normalize()
                            min_date = all_dates.min()
                            max_date = all_dates.max()
                            departure_day_start = (
                                min_date
                                if departure_day_start is None
                                else min(departure_day_start, min_date)
                            )
                            departure_day_end = (
                                max_date
                                if departure_day_end is None
                                else max(departure_day_end, max_date)
                            )
                            data_start = min_date if data_start is None else min(data_start, min_date)
                            data_end = max_date if data_end is None else max(data_end, max_date)

                            station_starts = kept.loc[valid_start, "start_station_id"]
                            is_sf = station_starts.str.startswith("SF-", na=False)
                            before_cutoff = (start_dt.loc[valid_start] < cutoff_ts) & is_sf
                            if before_cutoff.any():
                                training_starts.update(
                                    station_starts.loc[before_cutoff].value_counts().to_dict()
                                )
                            recent_start = cutoff_ts - pd.Timedelta(days=28)
                            last_four_weeks = (
                                (start_dt.loc[valid_start] >= recent_start)
                                & (start_dt.loc[valid_start] < cutoff_ts)
                                & is_sf
                            )
                            if last_four_weeks.any():
                                recent_training_starts.update(
                                    station_starts.loc[last_four_weeks]
                                    .value_counts()
                                    .to_dict()
                                )

                        valid_end = end_dt.notna()
                        if valid_end.any():
                            all_end_dates = end_dt.loc[valid_end].dt.normalize()
                            min_end_date = all_end_dates.min()
                            max_end_date = all_end_dates.max()
                            data_start = (
                                min_end_date
                                if data_start is None
                                else min(data_start, min_end_date)
                            )
                            data_end = (
                                max_end_date
                                if data_end is None
                                else max(data_end, max_end_date)
                            )

                        for station_column, time_series in (
                            ("start_station_id", start_dt),
                            ("end_station_id", end_dt),
                        ):
                            station_ids = kept[station_column]
                            valid_events = (
                                station_ids.str.startswith("SF-", na=False)
                                & time_series.notna()
                            )
                            if valid_events.any():
                                station_days = pd.DataFrame(
                                    {
                                        "station": station_ids.loc[valid_events].to_numpy(),
                                        "day": time_series.loc[valid_events]
                                        .dt.strftime("%Y-%m-%d")
                                        .to_numpy(),
                                    }
                                )
                                station_day_bounds = station_days.groupby("station")[
                                    "day"
                                ].agg(["min", "max"])
                                for station, row in station_day_bounds.iterrows():
                                    bounds = station_bounds.setdefault(
                                        str(station), [str(row["min"]), str(row["max"])]
                                    )
                                    bounds[0] = min(bounds[0], str(row["min"]))
                                    bounds[1] = max(bounds[1], str(row["max"]))

                        start_dates, start_blocks = _date_and_block(start_dt)
                        end_dates, end_blocks = _date_and_block(end_dt)
                        departures = _event_counts(
                            kept,
                            "start_station_id",
                            start_dates,
                            start_blocks,
                            "departures",
                        )
                        arrivals = _event_counts(
                            kept,
                            "end_station_id",
                            end_dates,
                            end_blocks,
                            "arrivals",
                        )
                        event_rows = pd.concat([departures, arrivals], ignore_index=True)
                        if not event_rows.empty:
                            grouped = (
                                event_rows.groupby(
                                    ["station", "day", "block"], observed=True
                                )
                                .sum(numeric_only=True)
                                .reset_index()
                            )
                            connection.executemany(
                                "INSERT INTO event_counts "
                                "(station, day, block, departures, arrivals) "
                                "VALUES (?, ?, ?, ?, ?) "
                                "ON CONFLICT(station, day, block) DO UPDATE SET "
                                "departures=departures+excluded.departures, "
                                "arrivals=arrivals+excluded.arrivals",
                                [
                                    (
                                        row.station,
                                        row.day,
                                        row.block,
                                        int(getattr(row, "departures", 0)),
                                        int(getattr(row, "arrivals", 0)),
                                    )
                                    for row in grouped.itertuples(index=False)
                                ],
                            )
                        connection.commit()

            duplicate_files.append(
                {
                    "archive": path.name,
                    "duplicate ride IDs already seen in earlier archive": len(file_cross_ids),
                }
            )
            month_rows.append(
                {
                    "archive month": month,
                    "source rows": file_raw,
                    "unique rows retained": file_retained,
                    "starts before archive month": monthly_departures[month],
                }
            )
            print(
                f"Processed {path.name}: {file_raw:,} source rows, "
                f"{file_retained:,} retained rows.",
                flush=True,
            )

        cross_month_duplicate_ids = int(
            connection.execute("SELECT COUNT(*) FROM cross_month_ids").fetchone()[0]
        )
        event_counts = pd.read_sql_query(
            "SELECT station, day, block, departures, arrivals FROM event_counts",
            connection,
        )
        connection.close()

    monthly = pd.DataFrame(month_rows).sort_values("archive month").reset_index(drop=True)
    duplicate_file_table = pd.DataFrame(duplicate_files)
    missing_table = pd.DataFrame(
        {
            "column": RAW_COLUMNS,
            "missing values among retained rows": [
                missing_counts[column] for column in RAW_COLUMNS
            ],
        }
    )
    missing_table["percent of retained rows"] = (
        missing_table["missing values among retained rows"] / retained_total * 100
    )
    dtype_table = pd.DataFrame(
        {
            "column": RAW_COLUMNS,
            "inferred pandas dtype(s) while reading": [
                ", ".join(sorted(dtype_profiles[column])) for column in RAW_COLUMNS
            ],
        }
    )
    hourly_frame = pd.DataFrame(
        [
            {"hour": hour, "mean departures per calendar day": 0.0}
            for hour in range(24)
        ]
    ).set_index("hour")
    if hourly_day_counts:
        daily_hourly = pd.Series(hourly_day_counts, dtype="int64")
        daily_hourly.index = pd.MultiIndex.from_tuples(
            daily_hourly.index, names=["day", "hour"]
        )
        calendar_days = (departure_day_end - departure_day_start).days + 1
        means = daily_hourly.groupby(level="hour").sum() / calendar_days
        hourly_frame.loc[means.index, "mean departures per calendar day"] = means
    hourly_frame = hourly_frame.reset_index()
    station_rank = pd.DataFrame(
        [
            {
                "station_id": station,
                "training departures": count,
                "last 28 training days departures": recent_training_starts.get(station, 0),
            }
            for station, count in training_starts.items()
            if recent_training_starts.get(station, 0) > 0
        ]
    )
    if not station_rank.empty:
        station_rank = station_rank.sort_values(
            ["training departures", "station_id"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)
    station_bounds_frame = pd.DataFrame(
        [
            {
                "station_id": station,
                "first event day": bounds[0],
                "last event day": bounds[1],
            }
            for station, bounds in station_bounds.items()
        ]
    )
    if not station_bounds_frame.empty:
        station_bounds_frame = station_bounds_frame.sort_values(
            "station_id"
        ).reset_index(drop=True)
    quality_counts = {
        "raw source rows": raw_total,
        "unique rows retained": retained_total,
        "duplicate rows within a monthly archive": same_file_duplicate_rows,
        "extra copies of ride IDs from earlier monthly archives": cross_month_duplicate_rows,
        "distinct ride IDs present in multiple monthly archives": cross_month_duplicate_ids,
        "rows missing start station ID": missing_counts["start_station_id"],
        "rows missing end station ID": missing_counts["end_station_id"],
        "rows missing both station IDs": missing_both_station_rows,
        "invalid started_at values (nonmissing but unparseable)": timestamp_parse_failures[
            "started_at"
        ],
        "invalid ended_at values (nonmissing but unparseable)": timestamp_parse_failures[
            "ended_at"
        ],
        "trips ending before they start": ended_before_started,
        "zero-duration trips": zero_duration,
        "timestamps with explicit timezone suffix": timezone_suffix_count,
    }
    start_min = data_start.strftime("%Y-%m-%d") if data_start is not None else None
    start_max = data_end.strftime("%Y-%m-%d") if data_end is not None else None
    return {
        "cutoff": cutoff_ts,
        "archives": [path for _, path in archives],
        "monthly": monthly,
        "duplicate_files": duplicate_file_table,
        "duplicate_pairs": pd.DataFrame(
            [
                {
                    "first copy kept from": first_file,
                    "later duplicate found in": duplicate_file,
                    "distinct duplicated ride IDs": len(duplicate_ids),
                }
                for (first_file, duplicate_file), duplicate_ids in sorted(
                    duplicate_pair_ids.items()
                )
            ],
            columns=[
                "first copy kept from",
                "later duplicate found in",
                "distinct duplicated ride IDs",
            ],
        ),
        "duplicate_ids": cross_month_duplicate_ids,
        "raw_total": raw_total,
        "retained_total": retained_total,
        "same_file_duplicate_rows": same_file_duplicate_rows,
        "cross_month_duplicate_rows": cross_month_duplicate_rows,
        "dtype_table": dtype_table,
        "missing_table": missing_table,
        "quality_counts": quality_counts,
        "hourly": hourly_frame,
        "station_rank": station_rank,
        "station_bounds": station_bounds_frame,
        "event_counts": event_counts,
        "data_start": start_min,
        "data_end": start_max,
        "timezone_suffix_count": timezone_suffix_count,
        "schema_columns": RAW_COLUMNS,
    }


def make_station_grid(
    audit: dict[str, object],
    validation_start: str,
    validation_end: str = "2026-08-30",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the selected-station grid and its zero-filled net-change target."""
    validation_start_ts = pd.Timestamp(validation_start)
    validation_end_ts = pd.Timestamp(validation_end)
    station_rank = audit["station_rank"]
    station_bounds = audit["station_bounds"]
    event_counts = audit["event_counts"]
    if len(station_rank) < 100:
        raise ValueError(
            f"Only {len(station_rank)} SF stations meet the recency rule; cannot select 100"
        )
    selected = station_rank.head(100).copy()
    selected_ids = set(selected["station_id"])
    bounds = station_bounds.loc[station_bounds["station_id"].isin(selected_ids)].copy()
    if len(bounds) != 100:
        raise ValueError(f"Expected event date bounds for 100 stations, found {len(bounds)}")

    grid_start = pd.Timestamp(audit["data_start"])
    grid_end = pd.Timestamp(audit["data_end"])
    days = pd.date_range(grid_start, grid_end, freq="D").strftime("%Y-%m-%d")
    grid = pd.MultiIndex.from_product(
        [selected["station_id"], days, BLOCK_LABELS],
        names=["station", "day", "block"],
    ).to_frame(index=False)
    events = event_counts.loc[event_counts["station"].isin(selected_ids)].copy()
    grid = grid.merge(events, on=["station", "day", "block"], how="left", validate="one_to_one")
    grid[["departures", "arrivals"]] = grid[["departures", "arrivals"]].fillna(0).astype("int64")
    grid["net_change"] = grid["arrivals"] - grid["departures"]
    grid["day"] = pd.to_datetime(grid["day"])
    grid["split"] = np.where(
        grid["day"] < validation_start_ts,
        "training",
        np.where(
            grid["day"] <= validation_end_ts,
            "validation",
            "outside split",
        ),
    )
    training = grid.loc[grid["split"] == "training"]
    validation = grid.loc[grid["split"] == "validation"]
    distribution = (
        training.groupby("block", observed=True)["net_change"]
        .agg(rows="size", mean="mean", std="std", minimum="min", q25=lambda values: values.quantile(0.25),
             median="median", q75=lambda values: values.quantile(0.75), maximum="max")
        .reindex(BLOCK_LABELS)
        .reset_index()
    )
    station_summary = selected.merge(bounds, on="station_id", how="left", validate="one_to_one")
    station_summary["first grid day"] = grid_start.strftime("%Y-%m-%d")
    station_summary["last grid day"] = grid_end.strftime("%Y-%m-%d")
    station_summary["average departures per training day"] = (
        station_summary["training departures"]
        / max((validation_start_ts - pd.Timestamp(audit["data_start"])).days, 1)
    )
    station_summary["average departures per last 28 training days"] = (
        station_summary["last 28 training days departures"] / 28
    )
    return grid, distribution, station_summary


def read_weather_summary(data_dir: Path) -> dict[str, object]:
    weather_path = Path(data_dir) / "weather_hourly.csv"
    weather = pd.read_csv(weather_path)
    parsed = pd.to_datetime(weather["hour_start"], format="mixed", errors="coerce")
    return {
        "rows": len(weather),
        "start": parsed.min().strftime("%Y-%m-%d %H:%M") if parsed.notna().any() else None,
        "end": parsed.max().strftime("%Y-%m-%d %H:%M") if parsed.notna().any() else None,
        "missing": weather.isna().sum().to_dict(),
        "invalid hour_start": int((weather["hour_start"].notna() & parsed.isna()).sum()),
        "duplicate hour_start rows": int(weather["hour_start"].duplicated().sum()),
    }
