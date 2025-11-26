import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import sympy as sp


class ThermalEnv(gym.Env):
    """Custom Thermal Environment for AI-based HVAC Optimization"""

    def __init__(self):
        super(ThermalEnv, self).__init__()

        # --- Observation space: [indoor_temp, outdoor_temp, occupancy, energy_price] ---
        self.observation_space = spaces.Box(
            low=np.array([15, 5, 0, 0.1]),
            high=np.array([35, 40, 1, 1.0]),
            dtype=np.float32
        )

        # --- Action space: 0 = cool, 1 = idle, 2 = heat ---
        self.action_space = spaces.Discrete(3)

        # --- Initial conditions ---
        self.indoor_temp = 32.0
        self.outdoor_temp = 40.0
        self.occupancy = 1
        self.energy_price = 0.5
        self.target_temp = 19.0

        # --- Seeding for reproducibility ---
        self.seed(42)

        # Track previous action for smoothness penalty
        self.last_action = None

    # ======================================================
    #                  STEP FUNCTION
    # ======================================================
    def step(self, action):
        # --- Apply action dynamics ---
        if action == 0:  # Cooling
            self.indoor_temp -= self.np_random.uniform(0.3, 0.8)
        elif action == 2:  # Heating
            self.indoor_temp += self.np_random.uniform(0.3, 0.8)
        else:  # Idle — drift toward outdoor temp
            drift = (self.outdoor_temp - self.indoor_temp) * 0.05
            self.indoor_temp += drift

        # --- Clamp to physical range ---
        self.indoor_temp = np.clip(self.indoor_temp, 15, 30)

        # --- Environment changes (noise) ---
        self.outdoor_temp += self.np_random.uniform(-0.2, 0.2)
        self.energy_price = self.np_random.uniform(0.2, 0.8)
        self.occupancy = self.np_random.choice([0, 1], p=[0.3, 0.7])

        # --- Energy consumption model ---
        hvac_load = abs(self.indoor_temp - self.target_temp)
        occupancy_factor = 1.2 if self.occupancy == 1 else 0.8
        energy_use = hvac_load * occupancy_factor * 0.3

        # --- Reward computation ---
        # Normalize values to 0–1
        norm_temp_dev = abs(self.indoor_temp - self.target_temp) / 15.0
        norm_energy = energy_use / 10.0

        # Penalize frequent switching
        action_change_penalty = 0.05 if (self.last_action is not None and action != self.last_action) else 0.0
        self.last_action = action

        # Reward balance — smooth, stable, and well-scaled
        reward = - (1.5 * norm_temp_dev + 0.3 * norm_energy + action_change_penalty)
        reward = float(np.clip(reward, -2.0, 1.0))

        # --- Construct next state ---
        state = np.array([
            self.indoor_temp,
            self.outdoor_temp,
            self.occupancy,
            self.energy_price
        ], dtype=np.float32)

        # --- Done condition (close to target) ---
        done = bool(abs(self.indoor_temp - self.target_temp) < 0.5)

        return state, reward, done, False, {}

    # ======================================================
    #                   RESET FUNCTION
    # ======================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.seed(seed)

        self.indoor_temp = self.np_random.uniform(18, 28)
        self.outdoor_temp = self.np_random.uniform(10, 35)
        self.occupancy = self.np_random.choice([0, 1])
        self.energy_price = self.np_random.uniform(0.2, 0.8)
        self.last_action = None

        state = np.array([
            self.indoor_temp,
            self.outdoor_temp,
            self.occupancy,
            self.energy_price
        ], dtype=np.float32)

        return state, {}

    # ======================================================
    #                     SEED FUNCTION
    # ======================================================
    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)
        random.seed(seed)
        np.random.seed(seed)
        return [seed]
