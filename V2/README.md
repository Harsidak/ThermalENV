# Intelligent Building Control System: A Deep Reinforcement Learning Approach (V2)

## Abstract
This project presents a state-of-the-art **Intelligent Building Control System (IBCS)** leveraging **Deep Reinforcement Learning (DRL)** to optimize the complex trade-offs between energy efficiency, occupant thermal comfort, and indoor air quality (IAQ). Utilizing Proximal Policy Optimization (PPO) and Advantage Actor-Critic (A2C) algorithms, the system dynamically controls HVAC, ventilation, and air purification subsystems in a multi-zone environment. Key contributions include a human-centric comfort layer, an explainability module for transparent decision-making, and a robust safety shield for critical constraints.

## System Architecture

The system is modeled as a Partially Observable Markov Decision Process (POMDP) defined by the tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:

### State Space ($\mathcal{S}$)
The agent observes a 14-dimensional continuous state vector:
- **Indoor Climate**: Temperature ($T_{in}^z$) for 3 zones, Humidity ($H_{in}$), $CO_2$ levels, Air Quality Index (AQI).
- **Outdoor Conditions**: Temperature ($T_{out}$), Humidity ($H_{out}$), Solar Irradiance ($I_{solar}$).
- **System Status**: Battery Level ($E_{batt}$), Energy Price ($P_{grid}$), Occupancy ($\mathbb{I}_{occ}$), Time of Day ($t$).

### Action Space ($\mathcal{A}$)
The action space is Multi-Discrete, controlling 9 distinct actuators:
- **HVAC Modes** (3 Zones): Off, Cool, Heat, Eco.
- **Fan Speeds** (3 Zones): Off, Low, Medium, High.
- **Ventilation**: Off, Low, High.
- **Air Purifier**: On/Off.
- **Dehumidifier**: On/Off.

### Reward Function ($\mathcal{R}$)
The reward function is a weighted sum of conflicting objectives:
$$ R_t = w_1 \cdot R_{thermal} + w_2 \cdot R_{IAQ} + w_3 \cdot R_{energy} + w_4 \cdot R_{battery} + R_{comfort\_bonus} $$
Where $R_{thermal}$ penalizes deviation from setpoints, $R_{IAQ}$ penalizes high $CO_2$/AQI, and $R_{energy}$ minimizes cost.

## Key Features

### 1. Human-Centric Comfort Layer
- **Personalized Profiles**: Adapts to user-defined preferences for temperature and humidity.
- **Comfort Signal**: Real-time feedback loop incorporating Predicted Mean Vote (PMV) approximations.

### 2. Explainable AI (XAI) Module
- **Action Attribution**: Generates natural language explanations for agent decisions (e.g., *"High ventilation activated due to CO2 > 800ppm"*).
- **Transparency**: Logs all decisions to `results/metrics/advanced/action_explanations.csv`.

### 3. Safety Shield & Robustness
- **Hard Constraints**: Deterministic overrides for critical safety violations (e.g., $T_{in} > 32^\circ C$).
- **Robustness Testing**: Validated against sensor noise, data loss, and extreme weather events.

## Installation & Usage

### Prerequisites
- Python 3.8+
- PyTorch
- Stable Baselines3

```bash
pip install -r requirements.txt
```

### Training
Train a PPO agent for 200,000 timesteps:
```bash
python scripts/train.py --algo PPO --timesteps 200000
```

### Evaluation
Evaluate the trained model with explainability enabled:
```bash
python scripts/evaluate.py --model models/hvac_ppo_final --explain
```

### Analysis
Generate comprehensive research-grade metrics and plots:
```bash
python scripts/analyze.py --model models/hvac_ppo_final
```

## Results
Performance metrics are saved in `results/`. Key visualizations include:
- **Thermal Stability**: Zone temperature tracking vs. outdoor fluctuations.
- **Energy Efficiency**: Cost reduction compared to baseline PID controllers.
- **Comfort Index**: Percentage of time within ASHRAE 55 comfort bounds.

## Citation
If you use this code for your research, please cite:
```bibtex
@software{sleo_v2_2025,
  author = {Research Team},
  title = {Intelligent Building Control System V2},
  year = {2025},
  url = {https://github.com/username/sleo-v2}
}
```
