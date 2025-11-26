Subject: Major Upgrade: Intelligent Building Control System V2 

## Description
This commit introduces a comprehensive overhaul of the Intelligent Building Control System (IBCS), elevating the codebase to a research-grade standard suitable for academic publication and advanced deployment.

## Key Changes

### 1. Architectural Refinement
- **Formalized POMDP Structure**: Clearly defined State, Action, and Reward spaces in documentation.
- **Code Organization**: Cleaned directory structure, removing legacy artifacts and temporary debug files.

### 2. Enhanced Documentation
- **PhD-Grade README**: Rewritten `README.md` including:
    - **Abstract**: Academic summary of the DRL approach.
    - **Mathematical Formulation**: Explicit equations for reward functions and state dynamics.
    - **System Architecture**: Detailed component breakdown (Comfort Layer, XAI Module, Safety Shield).
    - **Citation**: BibTeX entry for research attribution.

### 3. Verification & Robustness
- **Validated Training Loop**: Verified PPO agent initialization and training stability.
- **Explainability Module**: Confirmed generation of human-readable action explanations.
- **Smoke Tests**: Passed all integration checks for `train.py` and `evaluate.py`.

## Impact
This update ensures the repository is reproducible, transparent, and rigorously documented, aligning with the highest standards of reproducible AI research.
