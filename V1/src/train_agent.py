# from stable_baselines3 import PPO
from thermal_env import ThermalEnv
#
# env = ThermalEnv()
# model = PPO("MlpPolicy", ThermalEnv(), verbose=1)
# model.learn(total_timesteps=200_000)
# model.save("energy_optimizer_agent_v2")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch, numpy as np, random

SEED = 42
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)

env = DummyVecEnv([lambda: ThermalEnv()])
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,        # or 1e-4
    n_steps=2048,         # 4096     # larger batch
    batch_size=64, # 128
    n_epochs=10, # try 15
    gamma=0.995,
    clip_range=0.2,
    gae_lambda=0.95,
    seed=SEED,
    tensorboard_log="../tb/"
)
model.learn(total_timesteps=200_000)
model.save("../models/energy_optimizer_agent_v2")
