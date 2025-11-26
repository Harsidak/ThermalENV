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
from evaluate_research import evaluate_research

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
    plt.figure(figsize=(10, 6))
    plt.plot(eval_df["indoor_temp_1"], label="Zone 1")
    plt.plot(eval_df["indoor_temp_2"], label="Zone 2")
    plt.plot(eval_df["indoor_temp_3"], label="Zone 3")
    plt.axhline(y=22, color='r', linestyle='--', label="Target")
    plt.fill_between(range(len(eval_df)), 21, 23, color='green', alpha=0.1, label="Comfort Zone")
    plt.title("Multi-Zone Temperature vs Comfort Range")
    plt.legend()
    plt.savefig(os.path.join(results_dir, "temp_vs_comfort.png"))
    plt.close()
    
    # B. AQI/CO2 Trends
    plt.figure(figsize=(10, 6))
    plt.plot(eval_df["co2"], label="CO2", color='brown')
    plt.plot(eval_df["aqi"], label="AQI", color='purple')
    plt.axhline(y=800, color='brown', linestyle=':', label="CO2 Limit")
    plt.axhline(y=50, color='purple', linestyle=':', label="AQI Limit")
    plt.title("Air Quality Trends")
    plt.legend()
    plt.savefig(os.path.join(results_dir, "air_quality_trends.png"))
    plt.close()
    
    # C. Battery + Solar Flow
    plt.figure(figsize=(10, 6))
    plt.plot(eval_df["battery"], label="Battery Level", color='green')
    # Solar gen is not directly in df unless we added it, but let's assume we can infer or it's missing
    # We'll plot Energy Cost as proxy for grid usage
    plt.plot(eval_df["energy_cost"], label="Energy Cost", color='orange')
    plt.title("Energy Dynamics")
    plt.legend()
    plt.savefig(os.path.join(results_dir, "energy_dynamics.png"))
    plt.close()
    
    # D. Robustness Shock Response
    plt.figure(figsize=(10, 6))
    sns.barplot(data=robustness_df, x="TestType", y="TotalReward")
    plt.title("Robustness Test Performance (Reward)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "robustness_shock_response.png"))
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
