"""Observation-only entry point for the HiGHS MPC teacher."""

from mpc import LoadLevelingMPC
from observations import OBSERVATION_SIZE


class MPCTeacher(LoadLevelingMPC):
    def __init__(self, objective="load_leveling"):
        super().__init__(target_kw=70)
        self.objective = objective

    def get_action(self, observation):
        if self.objective == "cost":
            if len(observation) != OBSERVATION_SIZE + 2:
                raise ValueError("Cost mode needs the shared vector plus current buy and sell tariffs.")
            return self.action_from_observation(observation[:-2], tariffs=observation[-2:])
        return self.action_from_observation(observation)
