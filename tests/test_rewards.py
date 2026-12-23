import numpy as np
import pytest

import benchmark as bm
import rewards
from thermal_env import ThermalEnv
from thermal_env_v2 import ThermalEnvV2


class OldSim(rewards.NewReward, ThermalEnv):
    pass


class NewSim(rewards.NewReward, ThermalEnvV2):
    pass


IDLE = [0] * 9
COOL = [1, 1, 1, 0, 0, 0, 0, 0, 0]


def start(cls=OldSim, **state):
    env = cls()
    env.reset(seed=0)
    for name, value in state.items():
        setattr(env, name, np.full(3, float(value)) if name == "indoor_temps" else value)
    return env


def discounted(env, action, steps):
    return sum(rewards.GAMMA ** t * env.step(action)[1] for t in range(steps))


@pytest.mark.parametrize("cls", [OldSim, NewSim])
def test_parts_add_up_to_the_reward(cls):
    env = start(cls)
    env.action_space.seed(0)
    for _ in range(100):
        _, reward, _, _, info = env.step(env.action_space.sample())
        assert reward == pytest.approx(sum(info["reward_parts"].values()))


@pytest.mark.parametrize("steps", [1, 4, 16, 96])
def test_cooling_a_hot_room_pays_right_away(steps):
    """The old reward made doing nothing look better for hours."""
    hot = dict(indoor_temps=27, outdoor_temp=32.0, battery_level=0.0)
    assert discounted(start(**hot), COOL, 1) > discounted(start(**hot), IDLE, 1)

    def thermostat(env):
        total, controller = 0, bm.Thermostat()
        for t in range(steps):
            total += rewards.GAMMA ** t * env.step(controller(env._get_obs()[None])[0])[1]
        return total
    assert thermostat(start(**hot)) > discounted(start(**hot), IDLE, steps)


def test_no_bonus_for_charging_the_battery():
    env = start(battery_level=50.0, solar_gen=0.0, time_of_day=10.0)
    _, _, _, _, info = env.step(IDLE)
    assert env.battery_level > 50
    assert sum(v for k, v in info["reward_parts"].items() if k != "shaping") <= 0


def test_draining_the_battery_is_not_free():
    full, empty = start(battery_level=80.0), start(battery_level=60.0)
    assert rewards.potential(full) > rewards.potential(empty)


def test_co2_is_penalised_before_the_limit_and_more_after():
    air = [_air(co2) for co2 in (700, 900, 990, 1100, 1300)]
    assert air[0] == 0 and all(a > b for a, b in zip(air, air[1:]))


def _air(co2):
    env = start(co2_level=float(co2), aqi=10.0)
    env.overridden = False
    return rewards.reward_parts(env, 0.0)["air"]


def test_legal_air_never_costs_more_than_cleaning_it():
    """An earlier version of this reward got this wrong and preferred a wasteful thermostat."""
    ventilation = 0.2 * rewards.AVERAGE_PRICE
    assert 0 < -_air(1000) < ventilation


def test_leaning_on_the_shield_costs_more_than_the_same_action_by_choice():
    def one_step(shield, action):
        env = start(indoor_temps=33)
        env.safety_shield, env._log_safety_violation = shield, lambda reason: None
        return env.step(action)[1]
    assert one_step(True, IDLE) < one_step(False, [1, 1, 1, 3, 3, 3, 0, 0, 0])


def test_shaping_cannot_change_the_best_policy():
    """Its discounted sum depends only on the first and last state, not the route between."""
    env, total = start(NewSim), 0.0
    first = rewards.potential(env)
    env.action_space.seed(1)
    for t in range(60):
        _, _, _, _, info = env.step(env.action_space.sample())
        total += rewards.GAMMA ** t * info["reward_parts"]["shaping"]
    assert total == pytest.approx(rewards.GAMMA ** 60 * rewards.potential(env) - first)


def test_an_empty_building_need_not_be_comfortable_but_must_stay_safe():
    env = start(NewSim, indoor_temps=27)
    env.occupancy, env.overridden = 0, False
    assert rewards.reward_parts(env, 0.0)["comfort"] == 0
    env.indoor_temps = np.array([31.0, 22, 22])
    assert rewards.reward_parts(env, 0.0)["unsafe"] < 0
