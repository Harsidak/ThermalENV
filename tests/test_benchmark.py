import numpy as np
import pytest

import benchmark as bm
from thermal_env import ThermalEnv


def obs_with(temps=(22, 22, 22), humidity=50, co2=420, aqi=25):
    obs = np.zeros((1, 14))
    obs[0, :6] = [*temps, humidity, co2, aqi]
    return obs


# --- Controllers ---

def test_thermostat_cools_heats_and_idles_per_zone():
    action = bm.Thermostat()(obs_with(temps=(25, 22, 19)))[0]
    assert list(action[:3]) == [1, 0, 2]


def test_proportional_thermostat_uses_more_fan_when_further_from_target():
    action = bm.Thermostat(proportional=True)(obs_with(temps=(22.8, 23.6, 30)))[0]
    assert action[3] < action[4] < action[5] == 3


def test_thermostat_reacts_to_bad_air():
    assert bm.Thermostat(vent_co2=700)(obs_with(co2=900))[0][6] == 1
    assert bm.Thermostat(purify_aqi=45)(obs_with(aqi=60))[0][7] == 1
    assert list(bm.Thermostat()(obs_with())[0][6:]) == [0, 0, 0]


# --- Fair comparison ---

def test_every_controller_faces_the_same_weather():
    def weather(action):
        env = bm.BenchEnv("nominal", seed=5)
        env.reset(seed=5)
        out = []
        for _ in range(100):
            env.step(action)
            out.append((env.outdoor_temp, env.solar_gen, env.weather_condition))
        return out

    assert weather([0] * 9) == weather([1, 1, 1, 3, 3, 3, 2, 1, 1])


def test_seed_sets_do_not_overlap():
    train = set(range(0, 1000))
    val, test = set(bm.VAL_SEEDS), set(bm.TEST_SEEDS)
    assert not (train & val or train & test or val & test)


def test_run_is_reproducible():
    a = bm.run(bm.Thermostat(), "sensor_noise", seeds=range(3), steps=30)
    b = bm.run(bm.Thermostat(), "sensor_noise", seeds=range(3), steps=30)
    assert a.equals(b)


# --- Scenarios ---

def test_nominal_scenario_matches_the_plain_environment():
    plain, bench = ThermalEnv(), bm.BenchEnv("nominal", seed=3)
    np.testing.assert_array_equal(plain.reset(seed=3)[0], bench.reset(seed=3)[0])
    for _ in range(50):
        p, b = plain.step([1, 0, 2, 1, 0, 1, 1, 0, 0]), bench.step([1, 0, 2, 1, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(p[0], b[0])
        assert p[1] == b[1]


def test_solar_blackout_really_removes_solar():
    env = bm.BenchEnv("solar_blackout", seed=1)
    env.reset(seed=1)
    for _ in range(20):
        env.step([0] * 9)
        assert env.solar_gen == 0


def test_battery_failure_keeps_battery_empty():
    env = bm.BenchEnv("battery_failure", seed=1)
    env.reset(seed=1)
    for _ in range(20):
        env.step([0] * 9)
        assert env.battery_level == 0


def test_sensor_faults_change_what_is_seen_not_what_is_real():
    env = bm.BenchEnv("sensor_noise", seed=1)
    obs, _ = env.reset(seed=1)
    assert not np.allclose(obs[:3], env.indoor_temps)
    clean = ThermalEnv()
    clean.reset(seed=1)
    np.testing.assert_array_equal(env.indoor_temps, clean.indoor_temps)


@pytest.mark.parametrize("scenario", bm.SCENARIOS)
def test_every_scenario_runs(scenario):
    row = bm.run(bm.all_off, scenario, seeds=[0], steps=10).iloc[0]
    assert np.isfinite(row["reward"])


# --- Metrics ---

def test_metrics_for_a_building_left_alone_match_a_hand_rollout():
    env = ThermalEnv()
    env.reset(seed=9)
    reward, comfort, unsafe = [], [], []
    for _ in range(40):
        _, r, _, _, info = env.step([0] * 9)
        reward.append(r)
        comfort.append(np.all((env.indoor_temps >= 20) & (env.indoor_temps <= 24)))
        unsafe.append("violation" in info)
    row = bm.run(bm.all_off, "nominal", seeds=[9], steps=40).iloc[0]
    assert row["reward"] == pytest.approx(np.mean(reward))
    assert row["comfort_pct"] == pytest.approx(100 * np.mean(comfort))
    assert row["unsafe_pct"] == pytest.approx(100 * np.mean(unsafe))
    assert row["energy_day"] == 0


def test_energy_counts_what_the_shield_actually_ran():
    # An idle controller in a hot building: only the shield uses energy.
    hot = bm.run(bm.all_off, "heatwave", seeds=range(3), steps=192, shield=True)
    assert (hot["override_pct"] > 0).all()
    assert (hot["energy_day"] > 0).all()


def test_paired_ci_detects_a_real_difference_and_not_a_fake_one():
    base = np.random.default_rng(0).normal(0, 10, 100)
    lo, hi = bm.paired_ci(base + 1, base)
    assert lo > 0.9 and hi < 1.1
    lo, hi = bm.paired_ci(base + np.random.default_rng(1).normal(0, 1, 100), base)
    assert lo < 0 < hi
