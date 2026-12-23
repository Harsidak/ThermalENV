import argparse
import os
import random

import numpy as np
import torch
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import benchmark
from obs_scaling import ScaledObs
from thermal_env import ThermalEnv

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

HYPERPARAMS = {
    "PPO": dict(learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2),
    "A2C": dict(learning_rate=7e-4, n_steps=5, gamma=0.99),
}


class RandomStartEnv(ThermalEnv):
    """Starts episodes in varied conditions, so the agent learns to recover and not only to coast."""

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        self.time_of_day = rng.randint(0, 96) * 0.25
        self.indoor_temps = rng.uniform(16, 32, size=3)
        self.outdoor_temp = rng.uniform(5, 42)
        self.co2_level = rng.uniform(400, 1600)
        self.aqi = rng.uniform(0, 200)
        self.battery_level = rng.uniform(0, 100)
        return self._get_obs(), {}


class KeepBest(BaseCallback):
    """Scores the agent on the benchmark's validation seeds and saves the best version."""

    def __init__(self, path, every):
        super().__init__()
        self.path, self.every, self.best, self.next_check = path, every, -np.inf, every

    def check(self):
        score = benchmark.run(benchmark.as_controller(self.model), seeds=benchmark.VAL_SEEDS).mean()
        if score["reward"] > self.best:
            self.best = score["reward"]
            self.model.save(self.path)
        print(f"{self.num_timesteps:>9} steps  reward/step {score['reward']:7.3f}  comfort {score['comfort_pct']:5.1f}%  "
              f"energy/day {score['energy_day']:6.1f}  best {self.best:7.3f}", flush=True)

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next_check:
            self.next_check += self.every
            self.check()

    def _on_training_end(self):
        self.check()


def train(algo, timesteps, seed, path, n_envs=8, time_limit=True, scale_obs=True, scale_reward=True, random_start=True, **overrides):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    def make_env(rank):
        def _init():
            env = (RandomStartEnv if random_start else ThermalEnv)()
            env.reset(seed=seed * n_envs + rank)
            # ThermalEnv never ends an episode by itself. Without a limit, each environment
            # is reset once and then drifts through a single endless episode.
            return TimeLimit(env, benchmark.EPISODE_STEPS) if time_limit else env
        return _init

    env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    if scale_reward:
        env = VecNormalize(env, norm_obs=False, norm_reward=True)

    model = {"PPO": PPO, "A2C": A2C}[algo](
        "MlpPolicy", env, seed=seed, device="cpu",
        policy_kwargs={"features_extractor_class": ScaledObs} if scale_obs else None,
        **{**HYPERPARAMS[algo], **overrides},
    )
    keep_best = KeepBest(path, every=max(timesteps // 20, 1))
    model.learn(total_timesteps=timesteps, callback=keep_best)
    return keep_best.best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HVAC Optimization Agent")
    parser.add_argument("--algo", type=str, default="PPO", choices=["PPO", "A2C"], help="RL Algorithm (PPO, A2C)")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--name", type=str, default=None, help="Model name in models/ (default: hvac_<algo>_seed<seed>)")
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, args.name or f"hvac_{args.algo.lower()}_seed{args.seed}")
    best = train(args.algo, args.timesteps, args.seed, path)
    print(f"Best validation reward/step {best:.3f}, saved to {path}.zip")
