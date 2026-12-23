import os

import numpy as np
import pytest
from stable_baselines3 import PPO

from evaluate import DEFAULT_MODEL
from thermal_env import ThermalEnv

IDLE = [0] * 9


@pytest.fixture
def env():
    env = ThermalEnv()
    env.reset(seed=42)
    return env


@pytest.fixture(scope="module")
def model():
    return PPO.load(DEFAULT_MODEL, device="cpu")


# --- Environment ---

@pytest.mark.parametrize("comfort_signal, dims", [(False, 14), (True, 15)])
def test_observation_size(comfort_signal, dims):
    env = ThermalEnv(enable_comfort_signal=comfort_signal)
    obs, _ = env.reset(seed=42)
    assert obs.shape == env.observation_space.shape == (dims,)


def random_rollout(env, steps=500):
    env.action_space.seed(42)
    return [env.step(env.action_space.sample()) for _ in range(steps)]


def test_random_rollout_is_sane(env):
    for obs, reward, _, _, info in random_rollout(env):
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert info["energy_cost"] >= 0


def test_observations_stay_in_bounds(env):
    assert all(env.observation_space.contains(step[0]) for step in random_rollout(env))


def test_same_seed_gives_same_rollout():
    def rollout():
        env = ThermalEnv()
        env.reset(seed=7)
        return np.array([env.step(IDLE)[0] for _ in range(50)])

    np.testing.assert_array_equal(rollout(), rollout())


@pytest.mark.parametrize("mode, direction", [(1, -1), (2, 1)])
def test_cooling_and_heating_move_temperature(env, mode, direction):
    before = env.indoor_temps.copy()
    env.step([mode] * 3 + [3] * 3 + [0, 0, 0])
    assert np.all(np.sign(env.indoor_temps - before) == direction)


# --- Safety shield ---

@pytest.mark.parametrize("state, expected", [
    ({"indoor_temps": np.array([33.0, 22.0, 22.0])}, [1, 1, 1, 3, 3, 3, 0, 0, 0]),
    ({"indoor_temps": np.array([15.5, 22.0, 22.0])}, [2, 2, 2, 3, 3, 3, 0, 0, 0]),
    ({"co2_level": 1600.0}, [0, 0, 0, 0, 0, 0, 2, 0, 0]),
    ({"aqi": 200.0}, [0, 0, 0, 0, 0, 0, 0, 1, 0]),
], ids=["overheating", "freezing", "co2", "aqi"])
def test_shield_overrides_unsafe_state(env, state, expected):
    for name, value in state.items():
        setattr(env, name, value)
    action, reason = env._apply_safety_shield(IDLE)
    assert action == expected
    assert reason


def test_shield_leaves_safe_state_alone(env):
    action, reason = env._apply_safety_shield(IDLE)
    assert action == IDLE
    assert reason is None


# --- Trained agent ---

def test_default_model_is_shipped():
    assert os.path.isfile(DEFAULT_MODEL + ".zip")


def test_model_matches_environment(env, model):
    assert model.observation_space.shape == env.observation_space.shape
    assert model.action_space == env.action_space


def test_model_runs_an_episode(env, model):
    obs, _ = env.reset(seed=42)
    for _ in range(100):
        action, _ = model.predict(obs, deterministic=True)
        assert env.action_space.contains(action)
        obs, reward, _, _, _ = env.step(action)
        assert np.isfinite(reward)
