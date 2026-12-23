# Reinforcement Learning-Based Thermal Optimisation: A PPO-Driven Framework for Energy-Efficient Environmental Control

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Stable Baselines3](https://img.shields.io/badge/Stable_Baselines3-201547?style=flat)
![Gymnasium](https://img.shields.io/badge/Gymnasium-v1.2-green)

This repository contains the official implementation of the paper **"Reinforcement Learning-Based Thermal Optimisation: A PPO-Driven Framework for Energy-Efficient Environmental Control"** (presented at the 2026 6th International Conference on Intelligent Technologies - CONIT).

[📄 Read the full paper on IEEE Xplore](https://ieeexplore.ieee.org/document/11620768)

## 📖 Abstract

Modern buildings consume an enormous portion of global energy, primarily driven by HVAC (heating, cooling, and air conditioning) systems. Existing research utilizing traditional reinforcement learning (RL) models has shown energy savings, but often struggles with multi-objective optimization (thermal comfort, humidity, and air quality) and safety during unexpected disturbances. 

This work introduces a **Building Energy System (BES)** that combines **Deep Reinforcement Learning (DRL)** via Proximal Policy Optimisation (PPO) with a **Rule-Based Safety Shield**. Modeled as a Partially Observable Constrained Markov Decision Process (PO-CMDP), our physics-based simulation environment optimizes HVAC systems under realistic constraints. Results demonstrate that the agent successfully improves comfort, reduces energy consumption, and maintains safe operation even under adverse conditions like sensor failure or sudden environmental changes.

## ✨ Key Features

- **Physics-Informed Simulation**: A custom Gymnasium environment modeling thermal dynamics (Newton's Law of Cooling), indoor air quality ($CO_2$ & AQI), humidity, and energy systems (solar, grid, battery).
- **Rule-Based Safety Shield**: A deterministic supervisory layer that prevents unsafe RL actions (e.g., extreme temperatures or high $CO_2$) in real-time, making the framework deployable in real-world scenarios.
- **PO-CMDP Formulation**: Addresses partial observability (e.g., sensor noise) and multi-objective rewards balancing thermal comfort, IAQ, and energy cost.
- **Robust & Resilient**: Tested against adversarial fault scenarios including sensor noise, missing sensors, AQI spikes, solar blackouts, and battery failures.

## 🏗 System Architecture

### Observation Space ($\mathcal{S}$)
A 14-dimensional continuous state vector representing the environment (15 with the optional comfort signal):
- **Indoor Climate**: Zone Temperatures (3 zones), Humidity, $CO_2$ level, Air Quality Index (AQI).
- **Outdoor Conditions**: Temperature, Humidity, Weather Condition (Sunny/Cloudy/Rainy), Solar Generation.
- **System & Economic**: Energy Price, Battery Level, Occupancy, Time of Day.

### Action Space ($\mathcal{A}$)
A 9-dimensional multi-discrete action space controlling the building subsystems:
- **HVAC Modes** (Zones 1-3): Off, Cool, Heat, Eco.
- **Fan Speeds** (Zones 1-3): Off, Low, Medium, High.
- **Ventilation**: Off, Low, High.
- **Air Purifier**: Off, On.
- **Dehumidifier**: Off, On.

### Safety Shield Enforcement
Predefined safety limits override the RL agent's actions when constraints are violated:
- **Overheating ($T_{in} > 32^\circ C$)**: Forced Max Cool.
- **Freezing ($T_{in} < 16^\circ C$)**: Forced Max Heat.
- **Suffocation Risk ($CO_2 > 1500$ ppm)**: Forced High Ventilation.
- **Toxic Air ($AQI > 150$)**: Purifier On, Ventilation Off (seal the room).

## 🚀 Installation & Usage

### Prerequisites
- Python 3.12 (trained and tested on 3.12.10)
- PyTorch, Stable-Baselines3 and Gymnasium, pinned in `requirements.txt`

### Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/Harsidak/ThermalENV.git
cd ThermalENV
pip install -r requirements.txt
```

### Training the Agent
```bash
python scripts/train.py --name my_run              # new run on the harder simulator (v2)
python scripts/train.py --name my_run --resume     # continue after a stop or crash
```
Each run lives in `runs/<name>/`: settings, history, checkpoints and `best.zip`. The best version is picked by the benchmark score on validation seeds, never by the reward. Each version is scored both taking its top choice and sampling its actions as in training. The better way counts, and `best.json` records it so the benchmark runs the model the same way. Useful options: `--algo PPO|A2C|MaskablePPO|RecurrentPPO`, `--sim v1|v2`, `--reward new|paper`, `--seed`.

Metrics go to [Weights & Biases](https://wandb.ai). Put `WANDB_API_KEY=...` in `.env`, or pass `--wandb offline` or `--wandb off`.

Search for better hyperparameters with [Optuna](https://optuna.org/), then train with them:
```bash
python scripts/tune.py --study my_study --trials 30  # run again to add more trials
python scripts/train.py --name tuned --params runs/optuna/my_study/best_params.json
```
Add `--workers 4` to run four trials at once.

Or run the search on Kaggle's free CPUs. This needs the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) and your login in `~/.kaggle/kaggle.json`:
```bash
python Kaggle/push.py --test                   # a few minutes, to check that everything works
python Kaggle/push.py --study first second     # the real search: one notebook per study, side by side
python Kaggle/push.py --study first second --fetch    # download the results into runs/optuna/
```
`push.py` refreshes `Kaggle/code/` from `scripts/`, so edit the files in `scripts/`. The dataset and notebooks it creates are private. W&B is off here; for live charts, add `--wandb online` and tick `WANDB_API_KEY` in the notebook under Add-ons > Secrets.

### Evaluation & Testing
Evaluate a trained model and generate metrics (including safety override logs):
```bash
python scripts/evaluate.py
```
This uses `models/hvac_ppo_final` by default; pass `--model` to evaluate another one. Intermediate training checkpoints are on the [Releases page](https://github.com/Harsidak/ThermalENV/releases).

Compare controllers fairly, on the same weather and against tuned baselines:
```bash
python scripts/benchmark.py                                  # the published model
python scripts/benchmark.py --models runs/my_run/best.zip    # your own
python scripts/planner.py                                    # how much is left to win?
```
The winner is the cheapest controller that keeps people comfortable and safe. Reports are saved in `Results/benchmark/`.

Run the unit tests:
```bash
pytest
```

### Analysis & Robustness Tests
Generate plots (temporal temperature evolution, Pearson correlation matrices, robustness tests):
```bash
python scripts/analyze.py --model models/hvac_ppo_final
```
*All generated plots and logs are saved in the `Results/` directory.*

## 📊 Results and Discussion

- **Thermal Regulation**: The system demonstrates predictive control by pre-emptively cooling the environment when outdoor temperatures and sunlight increase.
- **Robustness**: The framework maintains functional control under compound environmental and hardware stress situations (e.g., AQI spikes, sensor noise).
- **Safety Compliance**: The rule-based shield ensures $CO_2$ and AQI levels remain strictly within health-related thresholds without interfering with the learning process.

### Key Visualizations

![Temperature vs Comfort](Results/figures/temp_vs_comfort_VEC.svg)
*Figure 1: Temporal evolution of indoor temperatures across zones versus thermal comfort bounds.*

![Robustness to Shocks](Results/figures/robustness_shock_response_VEC.svg)
*Figure 2: System response and robustness during adversarial shock scenarios.*

![Air Quality Trends](Results/figures/air_quality_trends_VEC.svg)
*Figure 3: Indoor air quality (CO2 & AQI) maintenance under varying occupancy and environmental conditions.*

## 📁 Repository Structure
```
ThermalENV/
├── scripts/
│   ├── thermal_env.py        # Gymnasium environment with physics-based dynamics & safety shield
│   ├── thermal_env_v2.py     # Harder version: changing prices, occupancy, seasons, heat-pump efficiency
│   ├── rewards.py            # Training reward, version 2
│   ├── train.py              # Training with checkpoints, resume and W&B logging
│   ├── tune.py               # Hyperparameter search with Optuna
│   ├── benchmark.py          # Fair comparison of controllers, and the score
│   ├── planner.py            # Planner that sees the future: the most any controller could save
│   ├── evaluate.py           # Model evaluation and explainability
│   ├── analyze.py            # Generates plots, correlation matrices, and metrics
│   └── test_robustness.py    # Fault-injection testing (sensor noise, blackouts)
├── Kaggle/                   # Runs the Optuna search on Kaggle
├── models/                   # Final trained agent (hvac_ppo_final.zip)
├── Results/                  # Output directory for logs, figures, and metrics
│   ├── logs/
│   ├── figures/
│   ├── metrics/
│   └── robustness_tests/
├── tests/                    # Unit tests (pytest)
└── requirements.txt          # Pinned dependencies
```

## 📝 Citation
If you find this code or research helpful in your work, please cite the paper:

```bibtex
@INPROCEEDINGS{11620768,
  author={Banwait, Harsidak Singh and Prabha, Chander},
  booktitle={2026 6th International Conference on Intelligent Technologies (CONIT)}, 
  title={Reinforcement Learning-Based Thermal Optimisation: A PPO-Driven Framework for Energy-Efficient Environmental Control}, 
  year={2026},
  volume={},
  number={},
  pages={1-6},
  keywords={Buildings;HVAC;Modeling;Energy;Optimization;Printing;Temperature;Learning (artificial intelligence);Safety;Timing;Proximal Policy Optimisation;Reinforcement Learning;PID controllers;HVAC;artificial neural networks},
  doi={10.1109/CONIT69683.2026.11620768}}

```

## 📄 License
This project is licensed under the Apache License 2.0. See the `LICENSE` file for details.

## ⚠️ Important Note on Evaluation
> [!NOTE]
> All of the metrics, graphs, and results presented in this repository were **generated and tested locally**. Furthermore, while the current model demonstrates strong performance, **the model might yield even better results if the hyperparameters are tuned in a more optimal way**. Utilizing hyperparameter optimization libraries like [Optuna](https://optuna.org/) to fine-tune the model parameters could lead to significant performance improvements and greater energy savings.
