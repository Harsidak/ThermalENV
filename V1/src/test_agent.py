# from stable_baselines3 import PPO
# from thermal_env import ThermalEnv
# import pandas as pd
# from scipy.signal import savgol_filter
# from scipy.stats import pearsonr
# import matplotlib.pyplot as plt
# import random
# import torch
# import numpy as np
#
# SEED = 42
# np.random.seed(SEED)
# random.seed(SEED)
# torch.manual_seed(SEED)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed(SEED)
#
# # Init env & model
# env = ThermalEnv()
# env.seed(SEED)
# model = PPO.load("../models/energy_optimizer_agent", env=env, device='cpu')
#
# # --- INIT ENVIRONMENT & MODEL ---
# env = ThermalEnv()
# model = PPO.load("energy_optimizer_agent")
#
# # --- DATA TRACKERS ---
# temps = []
# energy_use = []
#
# # --- SIMULATION LOOP ---
# obs = env.reset()
#
# # If env.reset() returns (obs, info), keep only obs
# if isinstance(obs, tuple):
#     obs = obs[0]
#
# for step in range(200):
#     action, _ = model.predict(obs)
#
#     result = env.step(action)
#
#     # Handle both API versions
#     if len(result) == 4:
#         obs, reward, done, info = result
#     elif len(result) == 5:
#         obs, reward, terminated, truncated, info = result
#         done = terminated or truncated
#     else:
#         raise ValueError("Unexpected number of return values from env.step()")
#
#     # collect data
#     temps.append(getattr(env, 'indoor_temp', float(obs[0]) if isinstance(obs, (list, np.ndarray)) else 0))
#     energy_use.append(info.get('energy_use', abs(reward)))
#
#     if done:
#         obs = env.reset()
#         if isinstance(obs, tuple):
#             obs = obs[0]
#
#
# # --- SAFETY CHECK ---
# if len(temps) < 2 or len(energy_use) < 2:
#     print(f"⚠️ Insufficient data. Collected only {len(temps)} points.")
#     exit()
#
# # --- ANALYTICAL VISUALIZATION BLOCK ---
# data = pd.DataFrame({'Temperature': temps, 'Energy Use': energy_use})
#
# # Compute correlation safely
# corr, _ = pearsonr(data['Temperature'], data['Energy Use'])
# print(f"\n Correlation between Temperature and Energy Use: {corr:.3f}")
#
# # Smooth curves (Savitzky–Golay filter)
# window = 11 if len(data) > 11 else len(data) - 1
# if window % 2 == 0:  # must be odd
#     window -= 1
# smooth_temp = savgol_filter(data['Temperature'], window, 3)
# smooth_energy = savgol_filter(data['Energy Use'], window, 3)
#
# # Detect anomalies — large deviations
# temp_mean, temp_std = np.mean(smooth_temp), np.std(smooth_temp)
# anomalies = np.abs(smooth_temp - temp_mean) > 2 * temp_std
#
# # --- VISUALIZATION ---
# plt.figure(figsize=(10,6))
# plt.plot(smooth_temp, label='Smoothed Temperature', color='tab:blue', linewidth=2)
# plt.plot(smooth_energy, label='Smoothed Energy Use', color='tab:orange', linewidth=2)
#
# # Highlight anomalies
# plt.scatter(np.where(anomalies)[0], np.array(smooth_temp)[anomalies], color='red', label='Anomalies', zorder=5)
#
# # Styling
# plt.title('Thermal Environment — AI Energy Optimization', fontsize=14, weight='bold')
# plt.xlabel('Time Steps')
# plt.ylabel('Values')
# plt.legend()
# plt.grid(alpha=0.3)
# plt.tight_layout()
#
# # Save figure (for paper/report)
# plt.savefig('thermal_performance_analysis.png', dpi=300)
# plt.show()
# test_episodes = 10
# total_rewards = []
#
# for ep in range(test_episodes):
#     obs, _ = env.reset()
#     done = False
#     ep_reward = 0
#     while not done:
#         action, _ = model.predict(obs)
#         obs, reward, done, _, _ = env.step(action)
#         ep_reward += reward
#     total_rewards.append(ep_reward)
#
# print("Average reward:", round(np.mean(total_rewards),2))
# print("Reward variance:", round(np.var(total_rewards),2))
# plt.plot(total_rewards)
# plt.title('Test Episode Rewards')
# plt.xlabel('Episode')
# plt.ylabel('Reward')
# plt.savefig('Test_Episode_Rewards.png', dpi=300)
#
# plt.show()
from stable_baselines3 import PPO
from thermal_env import ThermalEnv
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import random
import torch
import numpy as np

# =====================================================
#                GLOBAL SEEDING
# =====================================================
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# =====================================================
#                INIT ENV + MODEL
# =====================================================
env = ThermalEnv()
env.seed(SEED)

model = PPO.load("C:/Users/Banwa/Documents/pen paper/WORKING PAPERS/GITHUB REPOSITORIES/ThermalENV/V1/models/energy_optimizer_agent_v2", env=env, device='cpu')

# =====================================================
#                SIMULATION LOOP
# =====================================================
temps = []
energy_use = []
rewards = []

obs, _ = env.reset(seed=SEED)

for step in range(300):
    action, _ = model.predict(obs)
    obs, reward, done, truncated, info = env.step(action)

    # Capture temperature + reward-based energy proxy
    temps.append(env.indoor_temp)
    energy_use.append(abs(reward))  # proxy for energy intensity
    rewards.append(reward)

    if done or truncated:
        obs, _ = env.reset(seed=SEED)

# =====================================================
#                VALIDATION BLOCK
# =====================================================
if len(temps) < 2 or len(energy_use) < 2:
    print(f"⚠️ Insufficient data collected: {len(temps)} samples.")
    exit()


# =====================================================
#                VISUALIZATION & STYLING
# =====================================================
# Research-grade styling configuration
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'axes.linewidth': 1.5,
    'lines.linewidth': 2.0,
    'lines.markersize': 6,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'axes.grid': True,
    'axes.axisbelow': True,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

data = pd.DataFrame({
    'Temperature': temps,
    'Energy Use': energy_use
})

# --- Compute correlation ---
corr, _ = pearsonr(data['Temperature'], data['Energy Use'])
print(f"\n🔍 Correlation between Temperature and Energy Use: {corr:.3f}")

# =====================================================
#                SMOOTHING + ANALYSIS
# =====================================================
window = min(len(data) - 1, 21)
if window % 2 == 0:
    window -= 1
if window < 3:
    window = 3

smooth_temp = savgol_filter(data['Temperature'], window, 3)
smooth_energy = savgol_filter(data['Energy Use'], window, 3)

# Detect anomalies
temp_mean, temp_std = np.mean(smooth_temp), np.std(smooth_temp)
anomalies = np.abs(smooth_temp - temp_mean) > 2 * temp_std

# =====================================================
#                VISUALIZATION (DUAL AXIS)
# =====================================================
fig, ax1 = plt.subplots(figsize=(10, 6))

color_temp = 'tab:blue'
ax1.set_xlabel('Time Steps (Simulation ticks)')
ax1.set_ylabel('Indoor Temperature (°C)', color=color_temp)
ax1.plot(smooth_temp, label='Smoothed Temperature', color=color_temp, linewidth=2.5)
ax1.tick_params(axis='y', labelcolor=color_temp)

# Create a second y-axis for energy
ax2 = ax1.twinx()  
color_energy = 'tab:orange'
ax2.set_ylabel('Energy Use Proxy (Reward Magnitude)', color=color_energy)  
ax2.plot(smooth_energy, label='Smoothed Energy Use', color=color_energy, linewidth=2.5, linestyle='--')
ax2.tick_params(axis='y', labelcolor=color_energy)

# Highlight anomalies on the temperature axis
ax1.scatter(np.where(anomalies)[0], np.array(smooth_temp)[anomalies],
            facecolors='none', edgecolors='red', s=80, linewidth=2, label='Anomalies', zorder=5)

# Combined legend
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', frameon=True, framealpha=0.9)

plt.title('Thermal Environment — PPO Energy Optimization Analysis', weight='bold', pad=15)
plt.tight_layout()
plt.savefig('thermal_performance_analysis.png')
plt.show()

# =====================================================
#                PERFORMANCE METRICS
# =====================================================
test_episodes = 10
total_rewards = []

for ep in range(test_episodes):
    obs, _ = env.reset(seed=SEED + ep)
    done = False
    ep_reward = 0
    while not done:
        action, _ = model.predict(obs)
        obs, reward, done, truncated, _ = env.step(action)
        ep_reward += reward
        if truncated:
            break
    total_rewards.append(ep_reward)

print(f"Average reward: {np.mean(total_rewards):.2f}")
print(f"Reward variance: {np.var(total_rewards):.2f}")

plt.figure(figsize=(8, 5))
plt.plot(total_rewards, marker='o', color='tab:green', linestyle='-', linewidth=2, markersize=8, label='Episode Reward')

# Add a mean line
mean_reward = np.mean(total_rewards)
plt.axhline(mean_reward, color='black', linestyle='--', alpha=0.7, label=f'Mean: {mean_reward:.2f}')

plt.title('Test Episode Rewards Evaluation', weight='bold', pad=15)
plt.xlabel('Test Episode Index')
plt.ylabel('Total Cumulative Reward')
plt.legend(frameon=True, framealpha=0.9)
plt.tight_layout()
plt.savefig('Test_Episode_Rewards.png')
plt.show()

