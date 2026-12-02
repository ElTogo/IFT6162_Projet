"""Hydro-Québec demand and a causal previous-day persistence forecast."""

import csv
import json
from datetime import datetime, time, timedelta, timezone
from functools import lru_cache
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import numpy as np


QUEBEC = ZoneInfo("America/Toronto")
LIVE_URL = "https://www.hydroquebec.com/data/documents-donnees/donnees-ouvertes/json/demande.json"


def utc_time(stamp):
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=QUEBEC)
    return stamp.astimezone(timezone.utc)


class HydroDemand:
    def __init__(self, readings, interval_minutes):
        self.readings = {utc_time(stamp): float(mw) for stamp, mw in readings
                         if mw is not None}
        if (not self.readings or any(not np.isfinite(mw) or mw <= 0
                                    for mw in self.readings.values())):
            raise ValueError("Hydro-Québec demand must contain positive, finite MW readings.")
        self.interval = timedelta(minutes=interval_minutes)
        self.latest = max(self.readings)

    @classmethod
    @lru_cache(maxsize=2)
    def from_archive(cls, path):
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = csv.DictReader(file)
            return cls(((datetime.fromisoformat(row["date"]), row["moyenne_mw"])
                        for row in rows if row["moyenne_mw"]), 60)

    @classmethod
    def from_live(cls):
        with urlopen(LIVE_URL, timeout=10) as response:
            payload = json.load(response)
        # The feed also publishes placeholders for future intervals.
        rows = payload["details"][:payload["indexDonneePlusRecent"] + 1]
        readings = []
        previous = None
        for row in rows:
            local = datetime.fromisoformat(row["date"])
            stamp = utc_time(local)
            if local.tzinfo is None and previous is not None and stamp <= previous:
                stamp = utc_time(local.replace(fold=1))
            readings.append((stamp, (row.get("valeurs") or {}).get("demandeTotal")))
            previous = stamp
        demand = cls(readings, 15)
        age = datetime.now(timezone.utc) - demand.latest
        if not timedelta(minutes=-2) <= age <= timedelta(minutes=45):
            raise ValueError(f"Hydro-Québec live demand timestamp is out of date: {demand.latest}.")
        return demand

    def floor(self, stamp):
        stamp = utc_time(stamp)
        minutes = self.interval.seconds // 60
        return stamp.replace(minute=stamp.minute // minutes * minutes, second=0, microsecond=0)

    def forecast(self, at, count, minutes):
        at = utc_time(at)
        latest = min(self.floor(at), self.latest)
        current = self.readings.get(latest)
        if current is None:
            raise ValueError(f"Missing Hydro-Québec observation at {latest.isoformat()}.")
        yesterday = timedelta(days=1)
        reference = self.readings.get(latest - yesterday)
        forecast = np.full(count, current)
        for k in range(count):
            stamp = self.floor(at + timedelta(minutes=k * minutes))
            previous = stamp - yesterday
            if stamp <= latest:
                forecast[k] = self.readings.get(stamp, current)
            elif reference is not None and previous <= latest and previous in self.readings:
                # Fade the latest deviation into the prior-day shape over the horizon.
                weight = np.exp(-(stamp - latest) / timedelta(hours=4))
                forecast[k] = self.readings[previous] + weight * (current - reference)
        return forecast

    def realized(self, at):
        # The archive reports the hourly mean at the end of its interval.
        return self.readings.get(self.floor(at) + self.interval)

    def perfect_forecast(self, at, count, minutes):
        """Return measured hourly averages for an offline archive replay."""
        if self.interval != timedelta(hours=1):
            raise ValueError("Perfect forecasts require historical hourly demand.")
        values = []
        for k in range(count):
            stamp = at + timedelta(minutes=k * minutes)
            value = self.realized(stamp)
            if value is None:
                raise ValueError(f"Missing archived demand at {stamp.isoformat()}.")
            values.append(value)
        return np.array(values)

    def replay_starts(self):
        """Choose nonoverlapping weekday scenarios with complete history and outcomes."""
        first = min(self.readings).astimezone(QUEBEC).date() + timedelta(days=1)
        last = self.latest.astimezone(QUEBEC).date() - timedelta(days=1)
        starts = []
        day = first
        while day <= last:
            start = datetime.combine(day, time(5), QUEBEC)
            hour = utc_time(start)
            if day.weekday() < 5 and all(
                hour + timedelta(hours=k) in self.readings for k in range(-24, 29)
            ):
                starts.append(start)
                day += timedelta(days=3)
            else:
                day += timedelta(days=1)
        return starts

    def consecutive_start(self, days, seed):
        """Sample one Québec midnight with complete prior-day and replay data."""
        if days < 1 or self.interval != timedelta(hours=1):
            raise ValueError("A consecutive replay needs positive days and an hourly archive.")
        first = min(self.readings).astimezone(QUEBEC).date()
        last = self.latest.astimezone(QUEBEC).date() - timedelta(days=days)
        # Reverse streaks make coverage checking independent of replay length.
        streaks = {}
        for stamp in sorted(self.readings, reverse=True):
            streaks[stamp] = 1 + streaks.get(stamp + self.interval, 0)
        candidates = []
        while first <= last:
            start = datetime.combine(first, time(), QUEBEC)
            end = start + timedelta(days=days)
            utc_start = utc_time(start)
            if (utc_time(end) - utc_start == timedelta(days=days)
                    and streaks.get(utc_start - timedelta(days=1), 0) >= 24 * (days + 1) + 1):
                candidates.append(start)
            first += timedelta(days=1)
        if not candidates:
            raise ValueError(f"No complete {days}-day replay window in the archive.")
        return candidates[int(np.random.default_rng(seed).integers(len(candidates)))]
