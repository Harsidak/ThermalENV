"""Observation scaling stored inside the saved model, so agents always take raw observations."""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# (centre, scale) per observation, in ThermalEnv order. Without this, CO2 (400-2000)
# drowns out the 1-2 degree temperature differences the agent has to act on.
SCALING = [
    (22, 2), (22, 2), (22, 2),   # zone temperatures
    (50, 15), (700, 300), (25, 25),   # humidity, CO2, AQI
    (25, 8), (50, 15), (1, 1), (1.5, 1.5),   # outdoor temperature, outdoor humidity, weather, solar
    (0.15, 0.1), (50, 30), (0.5, 0.5), (12, 7),   # price, battery, occupancy, time of day
]


class ScaledObs(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=len(SCALING))
        centre, scale = torch.tensor(SCALING, dtype=torch.float32).T
        self.register_buffer("centre", centre)
        self.register_buffer("scale", scale)

    def forward(self, obs):
        return ((obs - self.centre) / self.scale).clamp(-10, 10)
