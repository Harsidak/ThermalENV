from thermal_env import ThermalEnv
import numpy as np

try:
    print("Initializing Env...")
    env = ThermalEnv(enable_comfort_signal=True, safety_shield=True)
    print("Resetting Env...")
    obs, _ = env.reset()
    print("Obs shape:", obs.shape)
    print("Stepping Env...")
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    print("Step successful.")
    print("Reward:", reward)
    print("Info:", info)
except Exception as e:
    print("Error:", e)
    import traceback
    traceback.print_exc()
