"""Create the four D3 forecast figures from the saved validation outputs."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import models


def main():
    data = pd.read_pickle(config.DATASET).dropna(subset=["change_mean4"])
    valid = data[data["day"].between(config.TRAIN_END, config.VALID_LAST)].reset_index(drop=True)
    forecasts = pd.read_pickle(config.DATASET.parent / "validation_forecasts.pkl")
    comparison = pd.read_csv(config.REPORTS / "comparison_mae.csv", index_col="breakdown")
    importance = pd.read_csv(config.REPORTS / "importance.csv", index_col="feature").iloc[:, 0]
    config.FIGURES.mkdir(exist_ok=True)

    # Select busy/quiet stations by validation trip activity, with a venue in the middle.
    activity = valid.groupby("station_id")["departures"].sum() + valid.groupby("station_id")["arrivals"].sum()
    busy = activity.idxmax()
    quiet = activity.idxmin()
    venue = "SF-I30" if "SF-I30" in activity.index else activity.sort_values(ascending=False).index[1]
    chosen = [busy, venue, quiet]
    week_start = valid["day"].min()
    week = valid[valid["day"].between(week_start, week_start + pd.Timedelta(days=6))]
    positions = week.index.to_numpy()
    labels = {"actual": "Actual", "baseline": "Baseline", "linear": "Linear", "nonlinear": "Nonlinear"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, station in zip(axes, chosen):
        rows = week[week["station_id"] == station]
        pos = rows.index.to_numpy()
        x = [f"{d:%a} B{b}" for d, b in zip(rows["day"], rows["block"])]
        ax.plot(x, rows["change"].to_numpy(), label=labels["actual"], linewidth=1.8, color="black")
        for name in ("baseline", "linear", "nonlinear"):
            ax.plot(x, np.asarray(forecasts[name])[pos], label=labels[name], alpha=.85)
        ax.set_ylabel("Net change (bikes)")
        ax.set_title(f"{station} ({'busy' if station == busy else 'venue' if station == venue else 'quiet'})")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].tick_params(axis="x", labelrotation=65, labelsize=7)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "forecast_week.png", dpi=150)
    plt.close(fig)

    chosen_model = "linear" if comparison.loc["overall", "linear"] < comparison.loc["overall", "nonlinear"] else "nonlinear"
    errors = valid[["block", "weekday", "change"]].copy()
    errors["error"] = np.abs(errors["change"].to_numpy() - np.asarray(forecasts[chosen_model]))
    pivot = errors.pivot_table(index="block", columns="weekday", values="error", aggfunc="mean").reindex(index=[1, 2, 3, 4], columns=range(7))
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_yticks(range(4), ["6-10", "10-15", "15-19", "19-24"])
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Block")
    ax.set_title(f"{chosen_model.title()} MAE by block and weekday (bikes)")
    for i in range(4):
        for j in range(7):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="MAE (bikes)")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "mae_block_weekday.png", dpi=150)
    plt.close(fig)

    actual = valid["change"].to_numpy()
    base = np.asarray(forecasts["baseline"])
    pred = np.asarray(forecasts[chosen_model])
    station_gain = pd.DataFrame({"station_id": valid["station_id"], "gain": np.abs(actual - base) - np.abs(actual - pred)}).groupby("station_id")["gain"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(range(len(station_gain)), station_gain.to_numpy(), color=np.where(station_gain.to_numpy() >= 0, "#277da1", "#f94144"))
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(range(len(station_gain)), station_gain.index, rotation=90, fontsize=6)
    ax.set_ylabel("Baseline MAE - model MAE (bikes)")
    ax.set_title(f"Per-station MAE gain from {chosen_model.title()}")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "station_gain.png", dpi=150)
    plt.close(fig)

    top = importance.head(10).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.to_numpy(), color="#577590")
    ax.set_xlabel("Permutation importance (increase in MAE)")
    ax.set_title("Top 10 nonlinear model features")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "top_features.png", dpi=150)
    plt.close(fig)

    print(f"Forecast week: {week_start.date()} to {(week_start + pd.Timedelta(days=6)).date()}")
    print(f"Stations: busy={busy}, venue={venue}, quiet={quiet}; heatmap/station gain model={chosen_model}")
    print(comparison.to_string())


if __name__ == "__main__":
    main()
