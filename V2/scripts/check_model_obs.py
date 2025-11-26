import sys
import os
from stable_baselines3 import PPO

# Add src to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import glob

models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
model_files = glob.glob(os.path.join(models_dir, "*.zip"))

for model_path in model_files:
    try:
        model = PPO.load(model_path)
        print(f"Model: {os.path.basename(model_path)}")
        print(f"  Obs Space: {model.observation_space.shape}")
    except Exception as e:
        print(f"  Error loading {os.path.basename(model_path)}: {e}")
