import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from stable_baselines3 import PPO, A2C

# Ensure we can import thermal_env
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from thermal_env import ThermalEnv

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def evaluate_research(model_path, algo, episodes=10, output_dir="../results"):
    print(f"Loading model from {model_path}...")
    
    if algo.upper() == "PPO":
        model = PPO.load(model_path)
    elif algo.upper() == "A2C":
        model = A2C.load(model_path)
    else:
        raise ValueError("Unknown algorithm")

    env = ThermalEnv()
    
    # Data Collection
    data = []
    
    print(f"Running research evaluation for {episodes} episodes...")
    
    for ep in range(episodes):
        obs, _ = env.reset(seed=100+ep)
        done = False
        truncated = False
        step = 0
        
        while not (done or truncated) and step < 200: # Limit steps per episode
            step += 1
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            
            # Record Data
            row = {
                "Episode": ep,
                "Step": step,
                "Zone1_Temp": obs[0],
                "Zone2_Temp": obs[1],
                "Zone3_Temp": obs[2],
                "Indoor_Humidity": obs[3],
                "CO2": obs[4],
                "AQI": obs[5],
                "Outdoor_Temp": obs[6],
                "Outdoor_Humidity": obs[7],
                "Weather": obs[8],
                "Solar_Gen": obs[9],
                "Energy_Price": obs[10],
                "Battery_Level": obs[11],
                "Occupancy": obs[12],
                "Reward": reward,
                "Energy_Cost": info.get("energy_cost", 0.0),
                "Violation": 1 if info.get("violation") else 0
            }
            data.append(row)

    df = pd.DataFrame(data)
    
    # --- Metrics Calculation ---
    metrics = {}
    
    # 1. Comfort Metrics
    # Comfort range: 20-24C (Target 22 +/- 2)
    in_comfort = df[((df["Zone1_Temp"] >= 20) & (df["Zone1_Temp"] <= 24)) &
                    ((df["Zone2_Temp"] >= 20) & (df["Zone2_Temp"] <= 24)) &
                    ((df["Zone3_Temp"] >= 20) & (df["Zone3_Temp"] <= 24))]
    metrics["Comfort_Time_Pct"] = (len(in_comfort) / len(df)) * 100
    
    metrics["Mean_Temp_Deviation"] = np.mean([
        abs(df["Zone1_Temp"] - 22).mean(),
        abs(df["Zone2_Temp"] - 22).mean(),
        abs(df["Zone3_Temp"] - 22).mean()
    ])
    
    # 2. Air Quality Metrics
    metrics["Mean_CO2"] = df["CO2"].mean()
    metrics["Mean_AQI"] = df["AQI"].mean()
    metrics["AQI_Violation_Pct"] = (len(df[df["AQI"] > 50]) / len(df)) * 100
    
    # 3. Energy Metrics
    metrics["Total_Energy_Cost"] = df["Energy_Cost"].sum()
    metrics["Avg_Energy_Cost_Per_Step"] = df["Energy_Cost"].mean()
    metrics["Solar_Utilization"] = df["Solar_Gen"].mean() # Proxy
    metrics["Battery_Usage_Variance"] = df["Battery_Level"].var()
    
    # 4. Safety
    metrics["Safety_Violations_Total"] = df["Violation"].sum()
    
    # Save Metrics
    metrics_path = os.path.join(output_dir, "metrics", "research_metrics.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"Metrics saved to {metrics_path}")
    
    # --- Visualizations ---
    fig_dir = os.path.join(output_dir, "figures")
    
    # 1. Temperature Heatmap (Zone 1 over episodes)
    plt.figure(figsize=(10, 6))
    pivot_table = df.pivot(index="Episode", columns="Step", values="Zone1_Temp")
    sns.heatmap(pivot_table, cmap="coolwarm", center=22)
    plt.title("Zone 1 Temperature Heatmap (Episodes vs Steps)")
    plt.savefig(os.path.join(fig_dir, "temp_heatmap.png"))
    plt.close()
    
    # 2. Reward Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Reward"], kde=True, color="purple")
    plt.title("Reward Distribution Analysis")
    plt.savefig(os.path.join(fig_dir, "reward_dist.png"))
    plt.close()
    
    # 3. Correlation Matrix
    plt.figure(figsize=(10, 8))
    corr_cols = ["Zone1_Temp", "Indoor_Humidity", "CO2", "AQI", "Outdoor_Temp", "Energy_Cost", "Reward"]
    sns.heatmap(df[corr_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("State Variable Correlation Matrix")
    plt.savefig(os.path.join(fig_dir, "correlation_matrix.png"))
    plt.close()
    
    # 4. Shock Response (Outdoor vs Indoor)
    plt.figure(figsize=(12, 6))
    # Take first episode for clarity
    ep0 = df[df["Episode"] == 0]
    plt.plot(ep0["Step"], ep0["Outdoor_Temp"], label="Outdoor Temp (Disturbance)", linestyle="--", color="gray")
    plt.plot(ep0["Step"], ep0["Zone1_Temp"], label="Zone 1 Temp (Controlled)", color="red")
    plt.axhline(y=22, color="green", linestyle=":", label="Target")
    plt.fill_between(ep0["Step"], 20, 24, color="green", alpha=0.1, label="Comfort Zone")
    plt.title("System Response to Environmental Disturbances (Episode 0)")
    plt.legend()
    plt.savefig(os.path.join(fig_dir, "shock_response.png"))
    plt.close()

    print("Research graphs generated.")

if __name__ == "__main__":
    # Determine default paths relative to this script
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_model = os.path.join(base_dir, "models", "hvac_ppo_final")
    default_output = os.path.join(base_dir, "results")

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=default_model, help="Path to model")
    parser.add_argument("--algo", type=str, default="PPO", help="Algorithm")
    parser.add_argument("--output", type=str, default=default_output, help="Output directory")
    args = parser.parse_args()
    
    evaluate_research(args.model, args.algo, output_dir=args.output)
