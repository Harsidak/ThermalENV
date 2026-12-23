import json
import os

import numpy as np
import pytest

from thermal_env import ThermalEnv
from thermal_env_v2 import ThermalEnvV2, cooling_load_factor, heating_load_factor

TRACE = os.path.join(os.path.dirname(__file__), "data", "paper_simulator_trace.json")
IDLE = [0] * 9


def rollout(env, seed, steps, action=IDLE):
    env.reset(seed=seed)
    rows = []
    for _ in range(steps):
        env.step(action)
        rows.append((env.time_of_day, env.outdoor_temp, env.solar_gen, env.energy_price, env.occupancy))
    return np.array(rows, dtype=float)


def test_old_simulator_still_matches_the_papers_code():
    """The trace was recorded from commit 8f5c314, before any of the 2026 changes."""
    rows = []
    for seed in range(3):
        env = ThermalEnv(safety_shield=seed == 2)
        env._log_safety_violation = lambda reason: None
        env.reset(seed=seed)
        actions = np.random.default_rng(seed).integers(0, [4, 4, 4, 4, 4, 4, 3, 2, 2], (300, 9))
        if seed == 1:
            actions[:, :3] = 0
        for a in actions:
            _, reward, _, _, info = env.step(a)
            rows.append([reward, info["energy_cost"], *env.indoor_temps, env.co2_level, env.aqi,
                         env.indoor_humidity, env.battery_level, env.outdoor_temp])
    np.testing.assert_allclose(np.array(rows, dtype=float)[::10], json.load(open(TRACE)), atol=1e-8)


def test_v2_has_the_same_controls_and_observations():
    old, new = ThermalEnv(), ThermalEnvV2()
    assert old.observation_space == new.observation_space
    assert old.action_space == new.action_space


def test_v2_weather_price_and_people_do_not_depend_on_the_action():
    np.testing.assert_array_equal(rollout(ThermalEnvV2(), 4, 192), rollout(ThermalEnvV2(), 4, 192, [1, 2, 3, 3, 0, 1, 2, 1, 1]))


def test_v2_price_peaks_in_the_evening():
    trace = rollout(ThermalEnvV2(), 0, 96)
    hour, price = trace[:, 0], trace[:, 3]
    peak, night = price[(hour >= 16) & (hour < 21)], price[hour < 6]
    assert peak.min() > 2 * night.max()


def test_v2_people_arrive_in_the_morning_and_leave_in_the_evening():
    arrivals = set()
    for seed in range(20):
        trace = rollout(ThermalEnvV2(), seed, 192)
        hour, people = trace[:, 0], trace[:, 4]
        assert people[(hour >= 11) & (hour <= 15)].all()
        assert not people[(hour >= 22) | (hour < 5)].any()
        arrivals.add(hour[96:][people[96:] > 0][0] if people[0] == 0 else hour[(people > 0)][0])
    assert len(arrivals) > 1


def test_v2_has_cold_and_hot_seasons():
    means = [rollout(ThermalEnvV2(), seed, 96)[:, 1].mean() for seed in range(60)]
    assert min(means) < 14 and max(means) > 27


def test_v2_season_can_be_chosen():
    env = ThermalEnvV2()
    def mean(day):
        env.reset(seed=0, options={"day_of_year": day})
        return env.mean_outdoor
    assert mean(15) < mean(105) < mean(197)


def test_heat_pump_works_harder_in_extreme_weather():
    assert cooling_load_factor(35) == pytest.approx(1)
    assert cooling_load_factor(40) > 1 > cooling_load_factor(25)
    assert heating_load_factor(5) > heating_load_factor(15)


def test_v2_eco_is_a_fair_half_speed_cool():
    env = ThermalEnvV2()
    env.reset(seed=0)
    cool, eco = env._hvac_load([1, 1, 1], [1, 1, 1]), env._hvac_load([3, 3, 3], [1, 1, 1])
    assert eco == pytest.approx(cool / 2)


def test_v2_observations_stay_in_bounds():
    env = ThermalEnvV2()
    env.action_space.seed(0)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        for _ in range(192):
            assert env.observation_space.contains(obs)
            obs, reward, _, _, _ = env.step(env.action_space.sample())
            assert np.isfinite(reward)
