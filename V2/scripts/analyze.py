import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
# Add src and scripts to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, "src"))
sys.path.append(os.path.join(base_dir, "scripts"))

from evaluate import evaluate
from test_robustness import run_robustness_test
from test_robustness import run_robustness_test
from evaluate_research import evaluate_research
import plotting_utils

# Apply Research Style
plotting_utils.set_research_style()

def analyze_results(model_path, algo):
    print("Starting Advanced Analysis...")
    
    # 1. Run Standard Evaluation with Explainability
    print("Running Standard Evaluation...")
    # Note: We disable comfort signal for backward compatibility with existing models
    eval_df = evaluate(model_path, algo, episodes=5, explain=True, enable_comfort_signal=False)
    
    # 2. Run Robustness Tests
    print("Running Robustness Tests...")
    scenarios = ["missing_sensor", "sensor_noise", "aqi_spike", "solar_blackout", "battery_failure"]
    robustness_results = []
    for scenario in scenarios:
        res = run_robustness_test(model_path, algo, scenario, episodes=3)
        robustness_results.extend(res)
    robustness_df = pd.DataFrame(robustness_results)
    
    # 3. Run Research Evaluation (Old Graphs)
    print("Running Research Evaluation (Restoring missing graphs)...")
    results_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    evaluate_research(model_path, algo, episodes=10, output_dir=os.path.join(results_base_dir, "results"))

    # --- Generate Advanced Figures ---
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures", "advanced")
    os.makedirs(results_dir, exist_ok=True)
    
    # A. Multi-zone Temp vs Comfort
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(eval_df["indoor_temp_1"], label="Zone 1")
    ax.plot(eval_df["indoor_temp_2"], label="Zone 2")
    ax.plot(eval_df["indoor_temp_3"], label="Zone 3")
    ax.axhline(y=22, color='r', linestyle='--', label="Target (22°C)")
    
    plotting_utils.add_comfort_band(ax, range(len(eval_df)), lower=21, upper=23, color='green')
    plotting_utils.format_axes(ax, title="Multi-Zone Temperature vs Comfort Range", xlabel="Time Step", ylabel="Temperature (°C)")
    plotting_utils.add_summary_stats(ax, eval_df["indoor_temp_1"], unit="°C", loc="lower right")
    ax.legend()
    plotting_utils.save_figure(fig, os.path.join(results_dir, "temp_vs_comfort.png"))
    plt.close()
    
    # B. AQI/CO2 Trends
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(eval_df["co2"], label="CO2", color='brown')
    ax.plot(eval_df["aqi"], label="AQI", color='purple')
    ax.axhline(y=800, color='brown', linestyle=':', label="CO2 Limit")
    ax.axhline(y=50, color='purple', linestyle=':', label="AQI Limit")
    
    plotting_utils.annotate_peaks(ax, range(len(eval_df)), eval_df["co2"], threshold=800, label="High CO2", color='brown')
    plotting_utils.format_axes(ax, title="Air Quality Trends", xlabel="Time Step", ylabel="Level")
    ax.legend()
    plotting_utils.save_figure(fig, os.path.join(results_dir, "air_quality_trends.png"))
    plt.close()
    
    # C. Battery + Solar Flow
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(eval_df["battery"], label="Battery Level", color='green')
    ax.plot(eval_df["energy_cost"], label="Energy Cost", color='orange')
    
    plotting_utils.format_axes(ax, title="Energy Dynamics", xlabel="Time Step", ylabel="Value")
    ax.legend()
    plotting_utils.save_figure(fig, os.path.join(results_dir, "energy_dynamics.png"))
    plt.close()
    
    # D. Robustness Shock Response
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=robustness_df, x="TestType", y="TotalReward", ax=ax, palette="viridis")
    plotting_utils.format_axes(ax, title="Robustness Test Performance", xlabel="Scenario", ylabel="Total Reward")
    plt.xticks(rotation=45)
    plotting_utils.save_figure(fig, os.path.join(results_dir, "robustness_shock_response.png"))
    plt.close()
    
    # --- Generate Metrics CSVs ---
    metrics_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "metrics", "advanced")
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Comfort Violation Rate
    # Assume comfort range 21-23
    violations = ((eval_df[["indoor_temp_1", "indoor_temp_2", "indoor_temp_3"]] < 21) | 
                  (eval_df[["indoor_temp_1", "indoor_temp_2", "indoor_temp_3"]] > 23)).mean().mean()
    
    with open(os.path.join(metrics_dir, "comfort_violation_rate.csv"), "w") as f:
        f.write("metric,value\n")
        f.write(f"comfort_violation_rate,{violations:.4f}\n")
        
    print(f"Analysis Complete. Results saved to {results_dir} and {metrics_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--algo", type=str, default="PPO")
    args = parser.parse_args()
    
    analyze_results(args.model, args.algo)
