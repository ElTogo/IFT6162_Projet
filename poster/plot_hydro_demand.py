"""Plot Hydro-Québec provincial demand: daily peaks and the average weekday profile.

Needs IFT6162-EV-V2G/data/hydro_quebec_archive.csv (download command in that README).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
ARCHIVE = HERE.parent / "IFT6162-EV-V2G" / "data" / "hydro_quebec_archive.csv"

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def load_demand():
    data = pd.read_csv(ARCHIVE, encoding="utf-8-sig").dropna()
    # Each reading is the hourly mean, stamped at the end of its hour (UTC).
    end = pd.to_datetime(data["date"], utc=True).dt.tz_convert("America/Toronto")
    demand = pd.Series(data["moyenne_mw"].to_numpy() / 1000, index=end - pd.Timedelta(hours=1))
    return demand.sort_index()  # GW, indexed by local hour start


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    demand = load_demand()
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})

    # Left: daily peak demand over the whole archive.
    daily_peak = demand.resample("D").max().dropna()
    left.plot(daily_peak.index, daily_peak.values, color=BLUE, linewidth=1)
    top = daily_peak.idxmax()
    left.annotate(f"Record {daily_peak.max():.1f} GW\n{top:%b %d, %Y}",
                  xy=(top, daily_peak.max()), xytext=(15, -5), textcoords="offset points",
                  fontsize=10, color=TEXT, va="top")
    left.set_title("Daily peak demand, 2019–2025 (GW)", loc="left", fontsize=13, color=TEXT,
                   fontweight="bold")
    left.set_ylim(10, 45)
    style_axis(left)

    # Right: average weekday hourly profile, winter vs summer.
    weekday = demand[demand.index.weekday < 5]
    month, hour = weekday.index.month, weekday.index.hour
    winter = weekday[month.isin([12, 1, 2])].groupby(hour[month.isin([12, 1, 2])]).mean()
    summer = weekday[month.isin([6, 7, 8])].groupby(hour[month.isin([6, 7, 8])]).mean()
    right.plot(winter.index, winter.values, color=BLUE, linewidth=2, marker="o", markersize=4,
               label="Winter weekday (Dec–Feb)")
    right.plot(summer.index, summer.values, color=ORANGE, linewidth=2, linestyle="--", marker="s",
               markersize=4, label="Summer weekday (Jun–Aug)")
    right.text(23.3, winter.iloc[-1], "Winter", fontsize=10, color=TEXT, va="center")
    right.text(23.3, summer.iloc[-1], "Summer", fontsize=10, color=TEXT, va="center")
    for h in (winter.loc[:11].idxmax(), winter.loc[12:].idxmax()):
        right.annotate(f"{winter[h]:.1f} GW", xy=(h, winter[h]), xytext=(0, 8),
                       textcoords="offset points", ha="center", fontsize=10, color=TEXT)
    right.set_title("Average hourly demand by season (GW)", loc="left", fontsize=13, color=TEXT,
                    fontweight="bold")
    right.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    right.set_xlim(0, 25.5)
    right.set_ylim(10, 35)
    right.legend(frameon=False, fontsize=10, loc="lower right", labelcolor=TEXT)
    style_axis(right)

    fig.text(0.01, 0.01, "Source: Hydro-Québec open data, historical hourly provincial demand "
             "(local time, hour start).", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(HERE / f"hydro_quebec_demand.{suffix}", dpi=200)
    print(f"Record peak {daily_peak.max():.2f} GW on {top:%Y-%m-%d}; "
          f"winter weekday peaks at {winter.loc[:11].idxmax()}:00 ({winter.loc[:11].max():.1f} GW) "
          f"and {winter.loc[12:].idxmax()}:00 ({winter.loc[12:].max():.1f} GW)")


if __name__ == "__main__":
    main()
