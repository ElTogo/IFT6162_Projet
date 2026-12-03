"""Observation-only entry point for the HiGHS MPC teacher."""

from mpc import LoadLevelingMPC
from currency import CAD_PER_EUR
from observations import SLOTS, base_observation_size


class MPCTeacher(LoadLevelingMPC):
    def __init__(self, objective="load_leveling", *, station_count=SLOTS, hard_departure=False):
        super().__init__(target_kw=70, shortfall_weight=100 * CAD_PER_EUR if objective == "cost" else 100)
        self.objective = objective
        self.station_count = station_count
        self.hard_departure = hard_departure

    def get_action(self, observation):
        if self.objective == "cost":
            if len(observation) < base_observation_size(self.station_count) + 2:
                raise ValueError("Cost mode needs the shared vector plus current buy and sell tariffs.")
            return self.action_from_observation(
                observation[:-2], tariffs=observation[-2:], station_count=self.station_count
            )
        return self.action_from_observation(
            observation, station_count=self.station_count, grid_peak=self.objective == "grid_peak",
            hard_departure=self.hard_departure,
        )
