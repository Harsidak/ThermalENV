# Research Report: Next-Gen Intelligent Building Control System

## Abstract
This report details the design, implementation, and evaluation of a Deep Reinforcement Learning (DRL) based system for intelligent building control. The system utilizes Proximal Policy Optimization (PPO) to manage multi-zone HVAC, air quality, and energy storage, optimizing for thermal comfort, health (AQI/CO2), and energy efficiency under stochastic weather conditions.

## 1. System Architecture

The system follows a standard RL loop where the Agent (PPO) interacts with the Environment (ThermalEnv).

```mermaid
graph TD
    A[Environment (ThermalEnv)] -->|State (Temp, AQI, Solar, etc.)| B(Agent PPO)
    B -->|Action (HVAC Mode, Fan, Vent)| A
    A -->|Reward (Comfort + Efficiency)| B
    subgraph "Environment Dynamics"
    D[Weather Model] --> A
    E[Energy Model] --> A
    F[Indoor Physics] --> A
    end
```

### 1.1 State Space (19 Dimensions)
- **Indoor**: Temperature ($T_{in}^1, T_{in}^2, T_{in}^3$), Humidity ($H_{in}$), $CO_2$, $AQI$.
- **Outdoor**: Temperature ($T_{out}$), Humidity ($H_{out}$), Weather Condition, Solar Irradiance ($I_{solar}$).
- **System**: Energy Price ($P_e$), Battery Level ($B_{soc}$), Occupancy ($O$), Time ($t$).

### 1.2 Action Space (Multi-Discrete)
- **HVAC**: Mode (Off/Cool/Heat/Eco) $\times$ 3 Zones.
- **Fan**: Speed (0-3) $\times$ 3 Zones.
- **Auxiliary**: Ventilation (0-2), Purifier (On/Off), Dehumidifier (On/Off).

## 2. Mathematical Formulation

### 2.1 Objective Function (PPO)
The agent maximizes the clipped surrogate objective:
$$ L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t) \right] $$

### 2.2 Reward Function
The multi-objective reward function $R_t$ is defined as:
$$ R_t = w_1 \cdot R_{thermal} + w_2 \cdot R_{air} + w_3 \cdot R_{energy} + w_4 \cdot R_{battery} - P_{safety} $$

Where:
- $R_{thermal} = - \frac{1}{N} \sum_{i=1}^N |T_{in}^i - T_{target}|$
- $R_{energy} = - (E_{grid} \cdot P_e)$
- $P_{safety} = 10.0$ if constraints violated.

## 3. Evaluation Results

### 3.1 Statistical Metrics
*Note: Results based on a short training run (8k steps).*

| Metric | Value | Description |
| :--- | :--- | :--- |
| **Comfort Time %** | 0.90% | % of time all zones are within 20-24°C |
| **Mean Temp Deviation** | 6.35°C | Avg deviation from target (22°C) |
| **Mean CO2** | 592 ppm | Average indoor CO2 level |
| **Mean AQI** | 7.02 | Average Air Quality Index |
| **Total Energy Cost** | $706.09 | Cumulative cost over evaluation |
| **Safety Violations** | 1862 | Total safety constraint breaches |

> [!NOTE]
> The low comfort percentage and high safety violations indicate that the model requires significantly longer training (e.g., 1M+ steps) to converge to a safe and optimal policy. The current results demonstrate the pipeline's functionality rather than final performance.

### 3.2 Performance Visualizations

#### Temperature Heatmap
Visualizing the temperature control in Zone 1 across multiple episodes.
![Temp Heatmap](../results/figures/temp_heatmap.png)

#### Reward Distribution
Distribution of rewards received, showing the prevalence of penalties vs positive reinforcement.
![Reward Dist](../results/figures/reward_dist.png)

#### State Correlations
Correlation between different state variables, revealing system dynamics.
![Correlation](../results/figures/correlation_matrix.png)

#### Shock Response
System response to sudden outdoor temperature changes.
![Shock Response](../results/figures/shock_response.png)

## 4. Conclusion
The upgraded system successfully integrates complex environmental dynamics and multi-objective optimization. The pipeline for training, evaluation, and metric generation is robust. Future work should focus on:
1. **Extended Training**: Scaling to 1M+ timesteps.
2. **Hyperparameter Tuning**: Adjusting reward weights to prioritize safety.
3. **Sim-to-Real**: Testing the ONNX model on edge hardware.
