import itertools

import numpy as np
import pandas as pd
import pytest

import benchmark as bm
import planner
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


def test_edge_thermostat_does_less_work_than_one_aiming_for_the_target():
    hot = obs_with(temps=(24.5, 24.5, 24.5))
    edge = bm.Thermostat(deadband=1.5, proportional=True, to_edge=True)(hot)[0]
    target = bm.Thermostat(deadband=1.5, proportional=True)(hot)[0]
    assert edge[0] == target[0] == 1 and edge[3] < target[3]


def test_setback_relaxes_only_while_nobody_is_in():
    controller = bm.Thermostat(setback=4.0, start_hour=6.0)
    def mode(occupied, hour):
        obs = obs_with(temps=(25, 25, 25))
        obs[0, 12], obs[0, 13] = occupied, hour
        return controller(obs)[0][0]
    assert mode(1, 14) == 1 and mode(0, 22) == 0
    assert mode(0, 7) == 1  # getting ready for arrivals


def test_pid_forgets_the_last_episode():
    pid = bm.PID(ki=0.1)
    a = bm.run(pid, seeds=range(2), steps=50)
    assert a.equals(bm.run(pid, seeds=range(2), steps=50))


# --- Score ---

def results(**changes):
    row = {"cost_day": 20.0, "comfort_pct": 99.0, "unsafe_pct": 0.0, "stale_air_pct": 0.0, "dirty_air_pct": 0.0}
    return pd.DataFrame([{**row, **changes}])


def test_cheaper_is_better_when_the_limits_are_met():
    assert bm.score(results(cost_day=10)) > bm.score(results(cost_day=20)) == -20


@pytest.mark.parametrize("miss", [{"comfort_pct": 94.9}, {"unsafe_pct": 1}, {"stale_air_pct": 2}, {"dirty_air_pct": 2}])
def test_missing_any_limit_loses_even_if_free(miss):
    assert bm.score(results(cost_day=0, **miss)) < bm.score(results(cost_day=500))


def test_bigger_misses_score_worse():
    assert bm.score(results(comfort_pct=50)) < bm.score(results(comfort_pct=90))


def test_draining_the_battery_is_charged():
    env = bm.BenchEnv("nominal", 0)
    env.reset(seed=0)
    paid = 0
    for _ in range(4):
        paid += env.step([1, 1, 1, 3, 3, 3, 0, 0, 0])[4]["energy_cost"]
    drained = (50 - env.battery_level) / 10
    assert drained > 0
    row = bm.run(lambda obs: np.tile([1, 1, 1, 3, 3, 3, 0, 0, 0], (len(obs), 1)), seeds=[0], steps=4).iloc[0]
    assert row["cost_day"] == pytest.approx((paid + drained * 0.15) * 96 / 4)


def test_comfort_only_counts_while_people_are_in():
    env = bm.BenchEnvV2("nominal", 3)
    env.reset(seed=3)
    ok, people = [], []
    for _ in range(96):
        env.step([0] * 9)
        ok.append(np.all((env.indoor_temps >= 20) & (env.indoor_temps <= 24)))
        people.append(env.occupancy)
    assert 0 < sum(people) < 96
    row = bm.run(bm.all_off, seeds=[3], steps=96, sim="v2").iloc[0]
    assert row["comfort_pct"] == pytest.approx(100 * np.mean(np.array(ok)[np.array(people) == 1]))


def test_reward_and_score_agree_on_known_controllers():
    """If this fails, the reward pays for something the score does not want."""
    controllers = {
        "off": bm.all_off,
        "always max cool": lambda obs: np.tile([1, 1, 1, 3, 3, 3, 0, 0, 0], (len(obs), 1)),
        "basic": bm.Thermostat(),
        "good": bm.Thermostat(22, 1.5, True, 950, to_edge=True, lookahead=True, setback=4.0, start_hour=6.0),
        "wasteful": bm.Thermostat(22, 0.1, True, 450),
        "planner": planner.planner("v2", range(10), workers=1),
    }
    rows = {name: bm.run(c, seeds=range(10), sim="v2") for name, c in controllers.items()}
    by_score = sorted(rows, key=lambda n: bm.score(rows[n]))
    by_reward = sorted(rows, key=lambda n: rows[n]["reward"].mean())
    assert by_reward[-2:] == by_score[-2:] == ["good", "planner"]
    for a, b in itertools.combinations(rows, 2):
        if bm.violation(rows[a]) == 0 and bm.violation(rows[b]) > 0:
            assert rows[a]["reward"].mean() > rows[b]["reward"].mean(), (a, b)
        if bm.violation(rows[a]) == bm.violation(rows[b]) == 0:
            assert (rows[a]["reward"].mean() > rows[b]["reward"].mean()) == (bm.score(rows[a]) > bm.score(rows[b])), (a, b)


# --- Planner ---

@pytest.mark.parametrize("sim", ["v1", "v2"])
def test_planner_is_comfortable_and_cheaper_than_a_good_thermostat(sim):
    good = bm.Thermostat(22, 1.9, True, 950, to_edge=True, lookahead=True, setback=4.0, start_hour=6.0)
    a = bm.run(planner.planner(sim, range(2), workers=1), seeds=range(2), sim=sim)
    b = bm.run(good, seeds=range(2), sim=sim)
    assert bm.violation(a) == 0
    assert a["cost_day"].mean() < b["cost_day"].mean()


# --- Agents ---

def test_masks_only_remove_pointless_options():
    masks = bm.action_masks(obs_with(temps=(28, 22, 17), humidity=30, aqi=5))[0]
    assert list(masks[0:4]) == [True, True, False, True]    # hot: no heating
    assert masks[4:8].all()                                 # comfortable: anything
    assert list(masks[8:12]) == [True, False, True, False]  # cold: no cooling
    assert masks[12:24].all()                               # fans are never blocked
    assert not masks[28] and not masks[30]
    assert len(masks) == sum(ThermalEnv().action_space.nvec)


def test_report_marks_controllers_that_miss_the_limits(monkeypatch):
    monkeypatch.setattr(bm, "thermostat_settings", lambda sim: [dict(target=22.0, deadband=1.0)])
    monkeypatch.setattr(bm, "pid_settings", lambda sim: [dict(target=22.0)])
    results, report = bm.benchmark("v1", [bm.os.path.join(bm.ROOT, "models", "hvac_ppo_final.zip")],
                                   seeds=range(2), steps=60, workers=1)
    assert set(results.controller) >= {"HVAC off", "PID", bm.BASELINE, bm.PLANNER, "hvac_ppo_final"}
    off = next(line for line in report.splitlines() if line.startswith("| HVAC off"))
    assert "**no**" in off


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
