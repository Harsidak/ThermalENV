# Intelligent Building Control System (ThermalENV)

This repository contains the development and evolution of an Intelligent Building Control System using Deep Reinforcement Learning (DRL). The project is organized into two major versions, representing the progression from a prototype to a sophisticated, multi-objective control system.

## Repository Structure

### [V1: Prototype & Baseline](V1/)
Version 1 represents the initial proof-of-concept. It focuses on establishing the core thermal environment and training a basic PPO agent for energy optimization.

-   **Key Features**: Single-zone thermal model, basic energy/comfort trade-off.
-   **Goal**: Validate the feasibility of DRL for HVAC control.
-   **Contents**:
    -   `src/`: Core environment (`thermal_env.py`) and agent scripts.
    -   `models/`: Trained PPO models.
    -   `results/`: Performance plots (Temperature vs Energy).

### [V2: Advanced Multi-Objective System](V2/)
Version 2 is the "PhD-grade" evolution of the system, introducing complex real-world constraints and human-centric features.

-   **Key Features**:
    -   **Multi-Zone Control**: Manages 3 distinct zones with independent thermal dynamics.
    -   **Human-Centric Comfort**: Incorporates PMV (Predicted Mean Vote) approximations and personalized comfort profiles.
    -   **Explainable AI (XAI)**: A dedicated module that generates natural language explanations for the agent's actions (e.g., "Ventilation increased due to high CO2").
    -   **Safety Shield**: Deterministic overrides to ensure critical safety constraints are never violated.
-   **Goal**: Create a robust, transparent, and deployable system for smart buildings.
-   **Contents**:
    -   `src/`: Advanced environment and agent architecture.
    -   `models/`: Checkpoints for PPO/A2C agents.
    -   `docs/`: Detailed documentation and mathematical formulations.
    -   `results/`: Comprehensive metrics and evaluation plots.

## Getting Started

### Prerequisites
-   Python 3.8+
-   `gymnasium`
-   `stable-baselines3`
-   `numpy`, `pandas`, `matplotlib`

### Running V1 (Prototype)
```bash
cd V1/src
python test_agent.py
```

### Running V2 (Advanced)
Please refer to the [V2 README](V2/README.md) for detailed installation and usage instructions.

## Citation
If you use this code in your research, please cite:

```bibtex
@software{thermalenv_2025,
  author = {Research Team},
  title = {Intelligent Building Control System: From Prototype to Advanced Control},
  year = {2025},
  url = {https://github.com/yourusername/ThermalENV}
}
```
