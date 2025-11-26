from thermal_env import ThermalEnv
import numpy as np

def test_env():
    print("Initializing Environment...")
    env = ThermalEnv()
    
    print("Observation Space:", env.observation_space)
    print("Action Space:", env.action_space)
    
    obs, _ = env.reset()
    print("Initial Observation:", obs)
    
    print("Running Simulation Loop...")
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"Step {i+1}: Reward={reward:.2f}, Info={info}")
        
        if done:
            print("Episode Finished")
            env.reset()
            
    print("Environment Verification Successful!")

if __name__ == "__main__":
    test_env()
