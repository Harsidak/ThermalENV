"""
The training reward, version 2.

Every part is in the simulator's money units and is reported separately in
info["reward_parts"], so it is always visible what the agent is being paid for.

The agent is judged by benchmark.score(), never by this reward.
"""
import numpy as np

COMFORT = (20.0, 24.0)
GAMMA = 0.99            # must equal the agent's discount factor; train.py keeps them the same
AVERAGE_PRICE = 0.15    # what a unit of energy stored in the battery is worth

OUTSIDE_BAND = 1.0      # any zone out of the comfort band while people are in
PER_DEGREE = 2.0        # and how far out, averaged over zones
UNSAFE = 5.0            # any zone above 30C or below 16C, people or not
AIR_WARNING = 0.02      # CO2 or AQI close to its limit
OVER_LIMIT = 0.5        # CO2 or AQI over its limit
SHIELD = 1.0            # the safety shield had to step in
HEAD_START = 3.0        # shaping: value of being a degree closer to the band


def degrees_outside(temps):
    return np.maximum(0, np.maximum(COMFORT[0] - temps, temps - COMFORT[1]))


def potential(env):
    """How good a state is to be in. Only differences in this are ever paid out."""
    comfort = -HEAD_START * degrees_outside(env.indoor_temps).mean() if env.occupancy else 0.0
    return comfort + AVERAGE_PRICE * env.battery_level / 10


def shaping(before, after, gamma=GAMMA):
    """Potential-based shaping: earlier feedback without changing which policy is best."""
    return gamma * after - before


def limit_penalty(value, warn_from, limit):
    """A nudge on the way to a limit, then a real penalty that keeps growing past it.

    The nudge must stay tiny: legal air must never cost more than the energy to clean it.
    """
    if value <= limit:
        return AIR_WARNING * max(0.0, (value - warn_from) / (limit - warn_from))
    return OVER_LIMIT * min(1 + (value - limit) / (limit - warn_from), 4.0)


def reward_parts(env, cost):
    away = degrees_outside(env.indoor_temps)
    return {
        "energy": -cost,
        "comfort": -(OUTSIDE_BAND * (away > 0).any() + PER_DEGREE * away.mean()) if env.occupancy else 0.0,
        "air": -(limit_penalty(env.co2_level, 800, 1000) + limit_penalty(env.aqi, 40, 50)),
        "unsafe": -UNSAFE * bool((env.indoor_temps > 30).any() or (env.indoor_temps < 16).any()),
        "shield": -SHIELD * env.overridden,
    }


class NewReward:
    """Mixin that replaces the reward of ThermalEnv or ThermalEnvV2."""

    gamma = GAMMA

    def step(self, action):
        before = potential(self)
        obs, _, terminated, truncated, info = super().step(action)
        parts = reward_parts(self, info["energy_cost"])
        parts["shaping"] = shaping(before, potential(self), self.gamma)
        info["reward_parts"] = {k: float(v) for k, v in parts.items()}
        return obs, float(sum(parts.values())), terminated, truncated, info
