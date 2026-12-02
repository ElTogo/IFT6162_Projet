"""A multi-output random forest with the shared learned-policy dispatch rules."""

from time import perf_counter

import joblib
import numpy as np

from observations import encode_observation
from policy import dispatch_learned_action


class ForestPolicy:
    def __init__(self, forest):
        self.forest = forest

    def action_for_environment(self, env, target_kw=70, *, hydro=None, commute=False):
        observation = encode_observation(env, target_kw, hydro=hydro)
        return self.action_for_observation(env, observation, commute=commute)

    def action_for_observation(self, env, observation, *, commute=False):
        if (observation.shape != (self.forest.n_features_in_,)
                or self.forest.n_outputs_ != len(env.charging_stations)):
            raise ValueError("The environment does not match the forest's observation and action schema.")
        started = perf_counter()
        raw = np.asarray(self.forest.predict(observation[None, :])).reshape(-1)
        return dispatch_learned_action(env, observation, raw, perf_counter() - started, commute)


def load_forest(path):
    return ForestPolicy(joblib.load(path))
