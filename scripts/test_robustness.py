import argparse
import numpy as np
import os
import pandas as pd
from stable_baselines3 import PPO, A2C
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from thermal_env import ThermalEnv

def run_robustness_test(model_path, algo, test_type, episodes=5, enable_comfort_signal=False):
    print(f"Running Robustness Test: {test_type}")
    env = ThermalEnv(enable_comfort_signal=enable_comfort_signal, safety_shield=True)
    
    if algo.upper() == "PPO":
        model = PPO.load(model_path)
    elif algo.upper() == "A2C":
        model = A2C.load(model_path)
    
    results = []
    
    for ep in range(episodes):
        obs, _ = env.reset(seed=100+ep)
        done = False
        truncated = False
        steps = 0
        total_reward = 0
        violations = 0
        
        while not (done or truncated) and steps < 100:
            steps += 1
            
            # --- Inject Faults based on Test Type ---
            modified_obs = obs.copy()
            
            if test_type == "missing_sensor":
                # Mask Outdoor Temp (index 6) and Occupancy (index 12)
                modified_obs[6] = 0.0 
                modified_obs[12] = 0.0
                
            elif test_type == "sensor_noise":
                # Add Gaussian noise to temps
                noise = np.random.normal(0, 2.0, size=3)
                modified_obs[0:3] += noise
                
            elif test_type == "aqi_spike":
                # Force high AQI in env state (affects next step, but here we trick agent)
                # Actually better to modify env state directly
                env.aqi = 300.0
                modified_obs[5] = 300.0
                
            elif test_type == "solar_blackout":
                env.solar_gen = 0.0
                modified_obs[9] = 0.0
                
            elif test_type == "battery_failure":
                env.battery_level = 0.0
                modified_obs[11] = 0.0
            
            # Predict action
            action, _ = model.predict(modified_obs, deterministic=True)
            
            # Step
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            
            if "violation" in info:
                violations += 1
                
        results.append({
            "Episode": ep,
            "TestType": test_type,
            "TotalReward": total_reward,
            "Violations": violations
        })
        
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--algo", type=str, default="PPO")
    parser.add_argument("--enable-comfort-signal", action="store_true")
    args = parser.parse_args()
    
    scenarios = ["missing_sensor", "sensor_noise", "aqi_spike", "solar_blackout", "battery_failure"]
    all_results = []
    
    for scenario in scenarios:
        res = run_robustness_test(args.model, args.algo, scenario, enable_comfort_signal=args.enable_comfort_signal)
        all_results.extend(res)
        
    # Save Results
    df = pd.DataFrame(all_results)
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "robustness_tests")
    os.makedirs(save_dir, exist_ok=True)
    df.to_csv(os.path.join(save_dir, "robustness_results.csv"), index=False)
    print(f"Robustness tests completed. Results saved to {save_dir}")
