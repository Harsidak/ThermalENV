import argparse
import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import matplotlib.pyplot as plt
import pandas as pd
import csv
import torch
import time
from stable_baselines3 import PPO, A2C
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from thermal_env import ThermalEnv
import plotting_utils

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hvac_ppo_final")

# Apply Research Style
plotting_utils.set_research_style()

def generate_explanation(obs, action, env_config=None):
    """
    Generate a human-readable explanation for the agent's action.
    """
    # Unpack Observation (Indices based on ThermalEnv)
    indoor_temps = obs[0:3]
    co2 = obs[4]
    aqi = obs[5]
    battery = obs[11]
    
    # Unpack Action
    # Modes: 0:Off, 1:Cool, 2:Heat, 3:Eco
    modes = action[0:3]
    vent = action[6]
    purifier = action[7]
    
    explanations = []
    
    # HVAC Logic
    avg_temp = np.mean(indoor_temps)
    if any(m == 1 for m in modes): # Cooling
        reason = "Temp is high" if avg_temp > 24 else "Maintaining cool temp"
        explanations.append(f"Cooling active because {reason}")
    elif any(m == 2 for m in modes): # Heating
        reason = "Temp is low" if avg_temp < 20 else "Maintaining warmth"
        explanations.append(f"Heating active because {reason}")
        
    # Air Quality Logic
    if vent == 2: # High Vent
        if co2 > 800:
            explanations.append("High ventilation due to high CO2")
        else:
            explanations.append("High ventilation for fresh air")
            
    if purifier == 1:
        if aqi > 30:
            explanations.append("Purifier on due to poor AQI")
            
    # Battery Logic
    if battery < 20:
        explanations.append("Conserving energy due to low battery")
        
    if not explanations:
        explanations.append("System monitoring (Idle/Eco)")
        
    return "; ".join(explanations)

def evaluate(model_path, algo, episodes=5, explain=False, online_learning=False, enable_comfort_signal=False):
    # Enable comfort signal and safety shield for advanced evaluation
    # Safety shield can be on always if desired, but comfort signal changes obs shape
    env = ThermalEnv(enable_comfort_signal=enable_comfort_signal, safety_shield=True)
    
    # Load Model
    if algo.upper() == "PPO":
        model = PPO.load(model_path, env=env) # Re-attach env for online learning
    elif algo.upper() == "A2C":
        model = A2C.load(model_path, env=env)
    else:
        raise ValueError("Unknown algorithm")

    # Metrics Storage
    history = {
        "indoor_temp_1": [], "indoor_temp_2": [], "indoor_temp_3": [],
        "outdoor_temp": [], "humidity": [], "co2": [], "aqi": [],
        "energy_cost": [], "battery": [], "reward": [],
        "explanation": [],
        "energy_cost": [], "battery": [], "reward": [],
        "explanation": []
    }
    online_loss = []

    print(f"Evaluating {model_path} for {episodes} episodes... (Online Learning: {online_learning})")
    
    for ep in range(episodes):
        # Curriculum Scaling: Increase difficulty/randomization
        if online_learning:
            difficulty = ep / episodes # 0.0 to 1.0
            # Apply domain randomization based on difficulty
            env.apply_domain_randomization()
            # Manually inject more noise or extreme conditions if needed
            if difficulty > 0.5:
                env.outdoor_temp += np.random.uniform(-5, 5) * difficulty
        
        obs, _ = env.reset(seed=42+ep)
        done = False
        truncated = False
        
        steps = 0
        episode_reward = 0
        
        while not (done or truncated) and steps < 100:
            steps += 1
            action, _ = model.predict(obs, deterministic=not online_learning) # Stochastic for learning
            
            # Generate Explanation
            if explain:
                expl = generate_explanation(obs, action)
                history["explanation"].append(expl)
            else:
                history["explanation"].append("")

            new_obs, reward, done, truncated, info = env.step(action)
            
            # Online Learning Step
            if online_learning:
                # Collect transition
                model.rollout_buffer.add(obs, action.reshape(1,-1), reward, done, torch.tensor([1.0]), torch.tensor([0.0])) # Simplified add
                # Note: SB3 PPO/A2C buffers are complex. 
                # For true online learning, we usually use .learn() with small steps.
                # Here we will simulate a short .learn() call every few steps or end of episode.
                pass
            
            obs = new_obs
            episode_reward += reward
            
            # Unpack Observation (Indices based on ThermalEnv)
            # 0-2: Temps, 3: Hum, 4: CO2, 5: AQI, 6: OutTemp, ... 9: Cost(obs doesn't have cost directly, need to track)
            # We'll trust the env state for logging
            
            history["indoor_temp_1"].append(obs[0])
            history["indoor_temp_2"].append(obs[1])
            history["indoor_temp_3"].append(obs[2])
            history["humidity"].append(obs[3])
            history["co2"].append(obs[4])
            history["aqi"].append(obs[5])
            history["outdoor_temp"].append(obs[6])
            history["battery"].append(obs[11])
            history["reward"].append(reward)
            history["energy_cost"].append(info.get("energy_cost", 0.0))

    # --- Plotting ---
    print("History Lengths:")
    for k, v in history.items():
        print(f"{k}: {len(v)}")
        
    df = pd.DataFrame(history)
    
    # 1. Temperature Tracking
    fig, ax = plt.subplots()
    ax.plot(df["indoor_temp_1"], label="Zone 1 Temp")
    ax.plot(df["indoor_temp_2"], label="Zone 2 Temp")
    ax.plot(df["indoor_temp_3"], label="Zone 3 Temp")
    ax.plot(df["outdoor_temp"], label="Outdoor Temp", linestyle="--", alpha=0.5, color='gray')
    ax.axhline(y=22, color='r', linestyle=':', label="Target (22°C)")
    
    plotting_utils.add_comfort_band(ax, range(len(df)), lower=20, upper=24)
    plotting_utils.format_axes(ax, title="Temperature Tracking vs Target", xlabel="Time Step", ylabel="Temperature (°C)")
    plotting_utils.add_summary_stats(ax, df["indoor_temp_1"], unit="°C")
    ax.legend(loc="upper right")
    
    plotting_utils.save_figure(fig, "eval_temperature.png")
    plt.close()

    # 2. Air Quality & Humidity
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    
    # CO2
    ax1.plot(df["co2"], label="CO2", color='brown')
    ax1.axhline(y=800, color='r', linestyle=':', label="Limit (800ppm)")
    plotting_utils.annotate_peaks(ax1, range(len(df)), df["co2"], threshold=800, label="High CO2")
    plotting_utils.format_axes(ax1, title="Air Quality Dynamics", ylabel="CO2 (ppm)")
    ax1.legend(loc="upper left")
    
    # AQI & Humidity
    ax2.plot(df["aqi"], label="AQI", color='purple')
    ax2.plot(df["humidity"], label="Humidity", color='blue')
    ax2.axhline(y=50, color='purple', linestyle=':', alpha=0.5, label="AQI Good Limit")
    plotting_utils.format_axes(ax2, xlabel="Time Step", ylabel="Level")
    ax2.legend(loc="upper left")
    
    plotting_utils.save_figure(fig, "eval_air_quality.png")
    plt.close()

    # 3. Battery & Reward
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    
    # Battery
    ax1.plot(df["battery"], label="Battery Level", color='green')
    ax1.axhline(y=20, color='red', linestyle='--', label="Low Battery Threshold")
    plotting_utils.format_axes(ax1, title="System Status", ylabel="Battery (%)")
    ax1.legend(loc="lower left")
    
    # Reward
    ax2.plot(df["reward"], label="Reward", color='orange')
    plotting_utils.format_axes(ax2, xlabel="Time Step", ylabel="Reward")
    plotting_utils.add_summary_stats(ax2, df["reward"], loc="lower right")
    ax2.legend(loc="upper left")
    
    plotting_utils.save_figure(fig, "eval_system_status.png")
    plt.close()
    
    print("Evaluation Complete. Graphs saved.")
    
    # Save Explanations to CSV
    # Save Explanations to CSV
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "metrics", "advanced")
    os.makedirs(results_dir, exist_ok=True)
    
    if explain:
        exp_df = pd.DataFrame({
            "Step": range(len(history["explanation"])),
            "Explanation": history["explanation"],
            "Reward": history["reward"]
        })
        exp_df.to_csv(os.path.join(results_dir, "action_explanations.csv"), index=False)
        
        # Save Textual Summary
        summary_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "explanations")
        os.makedirs(summary_dir, exist_ok=True)
        with open(os.path.join(summary_dir, f"summary_{int(time.time())}.txt"), "w") as f:
            f.write(f"Evaluation Summary\n")
            f.write(f"Episodes: {episodes}\n")
            f.write(f"Avg Reward: {np.mean(history['reward']):.2f}\n")
            f.write(f"Common Explanations:\n")
            f.write(exp_df["Explanation"].value_counts().head(5).to_string())
        print("Explanations saved.")

    if online_learning:
        ol_df = pd.DataFrame({"Episode": range(len(online_loss)), "Loss": online_loss})
        ol_df.to_csv(os.path.join(results_dir, "online_learning_performance.csv"), index=False)
        
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to model file (default: models/hvac_ppo_final)")
    parser.add_argument("--algo", type=str, default="PPO", help="Algorithm used")
    parser.add_argument("--explain", action="store_true", help="Enable explainability")
    parser.add_argument("--online-learning", action="store_true", help="Enable online learning/fine-tuning")
    parser.add_argument("--enable-comfort-signal", action="store_true", help="Enable comfort signal in observation")
    args = parser.parse_args()
    
    evaluate(args.model, args.algo, explain=args.explain, online_learning=args.online_learning, enable_comfort_signal=args.enable_comfort_signal)
