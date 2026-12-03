"""Make the color poster figures from the home-charging week on the website.

Reads website/assets/peak-sweep.js (Feb 9-15, 2019, seed 123, 20 home ports)
and writes PDF figures to poster/figures/.
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
SWEEP = HERE.parent / "website" / "assets" / "peak-sweep.js"
OUT = HERE / "figures"

RESERVE = "70"
RESERVES = ["50", "60", "70", "80"]
HIT_DAY = "2019-02-09"
MISS_DAY = "2019-02-14"

# Poster palette: three series colors plus gray for Québec demand.
MPC_BLUE = "#1D4E9E"
FOREST_BLUE = "#4FA3E0"
NEURAL_RED = "#D7263D"
DEMAND_GRAY = "#8C96A0"
TEXT = "#1A1A1A"
MUTED = "#5F6B76"
GRID = "#E3E7EB"
PEAK_SHADE = "#E9EDF1"

CONTROLLERS = [("Online MPC (Reference)", MPC_BLUE), ("Random forest", FOREST_BLUE), ("Neural net", NEURAL_RED)]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 13,
    "axes.titlesize": 15,
    "pdf.fonttype": 42,
})


def load_sweep():
    """Return the sweep dictionary keyed by reserve ("50" ... "80")."""
    text = SWEEP.read_text(encoding="utf-8")
    return json.loads(text[text.index("=") + 1:].strip().rstrip(";"))


def week_days(sweep, reserve=RESERVE):
    """Return the list of day records for one reserve."""
    return sweep[reserve]["weeks"][0]["days"]


def hours_of(day):
    """Return the time of each 15-minute sample in decimal hours."""
    hours = []
    for sample in day["samples"]:
        hour, minute = sample[0].split(":")
        hours.append(int(hour) + int(minute) / 60)
    return hours


def peak_hour(day):
    """Return the start hour of the day's highest Québec demand."""
    demands = [sample[1] for sample in day["samples"]]
    index = demands.index(max(demands))
    return int(day["samples"][index][0].split(":")[0])


def style_axis(ax):
    """Light, recessive axes: no top/right spines, faint horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_demand_week(sweep):
    """Fig 1: Québec demand over the test week, with each daily peak marked."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    week_x = []
    week_y = []
    for offset, day in enumerate(week_days(sweep)):
        week_x += [offset * 24 + hour for hour in hours_of(day)]
        week_y += [sample[1] / 1000 for sample in day["samples"]]
    ax.step(week_x, week_y, where="post", color=DEMAND_GRAY, linewidth=2)

    for offset, day in enumerate(week_days(sweep)):
        x = [offset * 24 + hour for hour in hours_of(day)]
        y = [sample[1] / 1000 for sample in day["samples"]]
        top = y.index(max(y))
        ax.plot(x[top], y[top], "o", color=TEXT, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{peak_hour(day):02d}:00", (x[top], y[top]), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=11, color=TEXT)

    labels = [datetime.fromisoformat(day["date"]).strftime("%a\n%b %d") for day in week_days(sweep)]
    ax.set_xticks([12 + 24 * i for i in range(7)], labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(0, 7 * 24)
    ax.set_ylim(24, 37)
    ax.set_ylabel("Québec demand (GW)", color=MUTED)
    style_axis(ax)
    save(fig, "fig1_demand_week")


def plot_day_panel(ax_demand, ax_fleet, day, title):
    """Draw one hero column: demand on top, MPC fleet power below."""
    hours = hours_of(day)
    start = peak_hour(day)
    for ax in (ax_demand, ax_fleet):
        ax.axvspan(start, start + 1, color=PEAK_SHADE, zorder=0)
        style_axis(ax)

    demand = [sample[1] / 1000 for sample in day["samples"]]
    ax_demand.step(hours, demand, where="post", color=DEMAND_GRAY, linewidth=2)
    ax_demand.set_title(title, loc="left", color=TEXT, fontweight="bold")
    ax_demand.text(start + 0.5, max(demand) + 0.4, "peak hour", ha="center", fontsize=11, color=MUTED)
    ax_demand.set_ylim(24, 33)

    fleet = [sum(sample[2]) for sample in day["samples"]]
    ax_fleet.step(hours, fleet, where="post", color=MPC_BLUE, linewidth=2.5, label="Online MPC (Reference)")
    ax_fleet.axhline(0, color=MUTED, linewidth=1)
    ax_fleet.set_ylim(-160, 80)
    ax_fleet.set_xlim(4, 22)
    ax_fleet.set_xticks(range(6, 22, 3), [f"{h:02d}:00" for h in range(6, 22, 3)])
    ax_fleet.text(4.2, 22, "charging", ha="left", fontsize=11, color=MUTED)
    ax_fleet.text(4.2, -14, "exporting", ha="left", va="top", fontsize=11, color=MUTED)


def plot_hero(sweep):
    """Fig 3: one day where the MPC hit the peak hour and one where it missed."""
    days = {day["date"]: day for day in week_days(sweep)}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1, 1.4], "hspace": 0.12, "wspace": 0.08})
    hit, miss = days[HIT_DAY], days[MISS_DAY]
    plot_day_panel(axes[0, 0], axes[1, 0], hit,
                   f"Hit: Sat Feb 9, peak lowered by {hit['reductions'][0]:.0f} kW")
    plot_day_panel(axes[0, 1], axes[1, 1], miss,
                   f"Miss: Thu Feb 14, peak raised by {-miss['reductions'][0]:.0f} kW")
    axes[0, 0].set_ylabel("Québec demand\n(GW)", color=MUTED)
    axes[1, 0].set_ylabel("Fleet power\n(kW)", color=MUTED)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=14)
    fig.subplots_adjust(top=0.88)

    axes[1, 0].annotate("exports during\nthe peak", xy=(7.2, -147), xytext=(10.5, -135),
                        fontsize=12, color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT))
    axes[1, 1].annotate("charges during the peak,\nexports one hour late", xy=(7.5, 52),
                        xytext=(9.5, 50), fontsize=12, color=TEXT, va="center",
                        arrowprops=dict(arrowstyle="->", color=TEXT))
    save(fig, "fig3_hit_and_miss")


def plot_daily_bars(sweep):
    """Fig 4: daily peak change for each controller (positive = peak lowered)."""
    days = week_days(sweep)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    width = 0.26
    for index, (name, color) in enumerate(CONTROLLERS):
        x = [i + (index - 1) * (width + 0.02) for i in range(len(days))]
        values = [day["reductions"][["Online MPC (Reference)", "Neural net", "Random forest"].index(name)]
                  for day in days]
        ax.bar(x, values, width=width, color=color, label=name)
    ax.axhline(0, color=TEXT, linewidth=1.2)
    labels = [datetime.fromisoformat(day["date"]).strftime("%a\n%b %d") for day in days]
    ax.set_xticks(range(len(days)), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Peak lowered by (kW)", color=MUTED)
    ax.text(6.55, 115, "peak lowered", ha="right", fontsize=11, color=MUTED)
    ax.text(6.55, -70, "peak raised", ha="right", fontsize=11, color=MUTED)
    ax.set_ylim(-75, 135)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    style_axis(ax)
    save(fig, "fig4_daily_peak")


def plot_reserve(sweep):
    """Fig 5: weekly money earned by the fleet as the drivers' reserve rises."""
    fig, ax = plt.subplots(figsize=(8, 5))
    # Summary rows are ordered MPC, neural, forest; cost is negative when the fleet earns.
    summary_index = {"Online MPC (Reference)": 0, "Neural net": 1, "Random forest": 2}
    x = [int(reserve) for reserve in RESERVES]
    for name, color in CONTROLLERS:
        earned = [-sweep[reserve]["summary"][summary_index[name]][2] for reserve in RESERVES]
        ax.plot(x, earned, "-o", color=color, linewidth=2.5, markersize=9,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{name}  C${earned[0]:.0f}", (x[0], earned[0]), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=12, color=TEXT)
    ax.set_xticks(x, [f"{value}%" for value in x])
    ax.set_xlim(25, 84)
    ax.set_ylim(0, 180)
    ax.set_xlabel("Minimum battery kept for the driver", color=MUTED)
    ax.set_ylabel("Earned over the week (C$)", color=MUTED)
    style_axis(ax)
    save(fig, "fig5_reserve")


def main():
    sweep = load_sweep()
    plot_demand_week(sweep)
    plot_hero(sweep)
    plot_daily_bars(sweep)
    plot_reserve(sweep)
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
