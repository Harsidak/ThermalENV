import argparse
import os
import numpy as np
import torch
import random
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from thermal_env import ThermalEnv

def make_env(rank, seed=0):
    """
    Utility function for multiprocessed env.
    """
    def _init():
        env = ThermalEnv()
        env.reset(seed=seed + rank)
        return env
    return _init

def train(algo, timesteps, seed):
    # --- Setup Paths ---
    # Run from src/, so go up one level
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(base_dir, "results", "logs")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # --- Seeding ---
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # --- Environment ---
    # Use SubprocVecEnv for parallel execution if needed, but Dummy is safer for debugging
    num_cpu = 4
    env = DummyVecEnv([make_env(i, seed) for i in range(num_cpu)])

    # --- Model Selection ---
    if algo.upper() == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            seed=seed
        )
    elif algo.upper() == "A2C":
        model = A2C(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=7e-4,
            n_steps=5,
            gamma=0.99,
            seed=seed
        )
    else:
        raise ValueError(f"Algorithm {algo} not supported (SAC requires continuous action space).")

    # --- Callbacks ---
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=model_dir,
        name_prefix=f"hvac_{algo.lower()}"
    )

    # --- Training ---
    print(f"Starting training with {algo} for {timesteps} timesteps...")
    model.learn(total_timesteps=timesteps, callback=checkpoint_callback)
    
    # --- Save Final Model ---
    final_path = os.path.join(model_dir, f"hvac_{algo.lower()}_final")
    model.save(final_path)
    print(f"Model saved to {final_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HVAC Optimization Agent")
    parser.add_argument("--algo", type=str, default="PPO", choices=["PPO", "A2C"], help="RL Algorithm (PPO, A2C)")
    parser.add_argument("--timesteps", type=int, default=200_000, help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    train(args.algo, args.timesteps, args.seed)
