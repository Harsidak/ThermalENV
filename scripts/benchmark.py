"""
Benchmark HVAC controllers against simple baselines.

Every controller faces the same weather, seed by seed, so differences are paired.
Three separate seed sets are used: training, validation (tuning baselines and picking
checkpoints) and test (the reported numbers).

    python scripts/benchmark.py                              # all models in models/
    python scripts/benchmark.py --models models/my_agent.zip
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd

from thermal_env import ThermalEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS_PER_DAY = 96          # 15-minute steps
EPISODE_STEPS = 192         # 2 days
VAL_SEEDS = range(10_000, 10_030)
TEST_SEEDS = range(20_000, 20_100)
COMFORT = (20.0, 24.0)

SCENARIOS = {
    "nominal": "Same start conditions as training",
    "long_run": "Nominal, but for 7 days",
    "heatwave": "Outdoor temperature starts at 40C",
    "cold_snap": "Outdoor temperature starts at 8C",
    "bad_air": "CO2 starts at 1400 ppm, AQI at 180",
    "sensor_noise": "Zone temperature sensors have 2C of noise",
    "missing_sensor": "Outdoor temperature and occupancy sensors read 0",
    "solar_blackout": "No solar generation",
    "battery_failure": "Battery always empty",
}


# --- Scenarios ---

class BenchEnv(ThermalEnv):
    """ThermalEnv plus one scenario. The simulation itself is unchanged."""

    def __init__(self, scenario="nominal", seed=0, shield=False):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}")
        self.scenario = scenario
        self.sensor_rng = np.random.default_rng(seed)  # separate, so noise never shifts the weather
        self.last_action = None
        self.overridden = False
        super().__init__(safety_shield=shield)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        if self.scenario == "heatwave":
            self.outdoor_temp = 40.0
        elif self.scenario == "cold_snap":
            self.outdoor_temp = 8.0
        elif self.scenario == "bad_air":
            self.co2_level, self.aqi = 1400.0, 180.0
        elif self.scenario == "battery_failure":
            self.battery_level = 0.0
        return self._get_obs(), {}

    def step(self, action):
        self.last_action, self.overridden = action, False
        return super().step(action)

    def _apply_safety_shield(self, action):
        new_action, reason = super()._apply_safety_shield(action)
        self.last_action, self.overridden = new_action, reason is not None
        return new_action, reason

    def _log_safety_violation(self, reason):
        pass  # counted in the metrics instead of written to a file

    def _update_weather(self):
        super()._update_weather()
        if self.scenario == "solar_blackout":
            self.solar_gen = 0.0

    def _manage_energy(self, *args):
        result = super()._manage_energy(*args)
        if self.scenario == "battery_failure":
            self.battery_level = 0.0
        return result

    def _get_obs(self):
        obs = super()._get_obs()
        if self.scenario == "sensor_noise":
            obs[:3] += self.sensor_rng.normal(0, 2.0, 3)
        elif self.scenario == "missing_sensor":
            obs[[6, 12]] = 0.0
        return obs


# --- Controllers: take a batch of observations, return a batch of actions ---

def all_off(obs):
    return np.zeros((len(obs), 9), int)


class Thermostat:
    """Rule-based controller. Sees the same observations as the agent."""

    def __init__(self, target=22.0, deadband=0.5, proportional=False, vent_co2=700, purify_aqi=50):
        self.target, self.deadband, self.proportional = target, deadband, proportional
        self.vent_co2, self.purify_aqi = vent_co2, purify_aqi

    def __call__(self, obs):
        obs = np.asarray(obs)
        action = np.zeros((len(obs), 9), int)
        error = obs[:, :3] - self.target
        action[:, :3] = np.where(error > self.deadband, 1, np.where(error < -self.deadband, 2, 0))
        if self.proportional:
            # Fan level f moves a zone (f + 1) * 0.5C per step: pick the level that closes the gap.
            action[:, 3:6] = np.clip(np.round(np.abs(error) / 0.5) - 1, 0, 3)
        action[:, 6] = obs[:, 4] > self.vent_co2
        action[:, 7] = obs[:, 5] > self.purify_aqi
        return action


def tune_thermostat(seeds=VAL_SEEDS):
    """Best thermostat for this reward, chosen on validation seeds only."""
    grid = itertools.product([21.0, 21.5, 22.0, 22.5, 23.0], [0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [False, True], [700, 950])
    settings = [dict(zip(("target", "deadband", "proportional", "vent_co2"), g)) for g in grid]
    return max(settings, key=lambda s: run(Thermostat(**s), seeds=seeds)["reward"].mean())


def load_agent(path):
    from stable_baselines3 import A2C, PPO
    algo = A2C if "a2c" in os.path.basename(path).lower() else PPO
    return as_controller(algo.load(path, device="cpu"))


def as_controller(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


# --- Running and scoring ---

def run(controller, scenario="nominal", seeds=TEST_SEEDS, steps=None, shield=False):
    """One row of metrics per seed."""
    steps = steps or (7 * STEPS_PER_DAY if scenario == "long_run" else EPISODE_STEPS)
    envs = [BenchEnv(scenario, seed, shield) for seed in seeds]
    obs = np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)])
    log = {k: np.zeros((steps, len(envs))) for k in
           ("reward", "comfort_pct", "deviation", "unsafe_pct", "stale_air_pct", "energy_day", "cost_day", "override_pct")}
    for t in range(steps):
        actions = controller(obs)
        for i, env in enumerate(envs):
            obs[i], reward, _, _, info = env.step(actions[i])
            temps, ran = env.indoor_temps, env.last_action
            log["reward"][t, i] = reward
            log["comfort_pct"][t, i] = 100 * np.all((temps >= COMFORT[0]) & (temps <= COMFORT[1]))
            log["deviation"][t, i] = np.abs(temps - env.target_temp).mean()
            log["unsafe_pct"][t, i] = 100 * ("violation" in info)
            log["stale_air_pct"][t, i] = 100 * (env.co2_level > 1000)
            log["energy_day"][t, i] = STEPS_PER_DAY * energy_used(ran)
            log["cost_day"][t, i] = STEPS_PER_DAY * info["energy_cost"]
            log["override_pct"][t, i] = 100 * env.overridden
    return pd.DataFrame({"seed": list(seeds), **{k: v.mean(axis=0) for k, v in log.items()}})


def energy_used(action):
    """Same load formula as ThermalEnv._manage_energy, before solar and battery."""
    hvac = sum(action[3 + k] + 1 for k in range(3) if action[k] != 0)
    return hvac + action[6] * 0.2 + action[7] * 0.1 + action[8] * 0.5


def paired_ci(a, b, n=10_000):
    """95% bootstrap interval for mean(a - b), pairing by seed."""
    diff = np.asarray(a) - np.asarray(b)
    picks = np.random.default_rng(0).integers(0, len(diff), (n, len(diff)))
    return tuple(np.percentile(diff[picks].mean(axis=1), [2.5, 97.5]))


# --- Report ---

COLUMNS = {
    "reward": "Reward / step", "comfort_pct": "In comfort range %", "deviation": "Off target °C",
    "unsafe_pct": "Unsafe temp %", "stale_air_pct": "CO2 > 1000 %",
    "energy_day": "Energy / day", "cost_day": "Grid cost / day",
}


def to_markdown(rows):
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows])


def build_report(results, baseline, tuned):
    names = list(dict.fromkeys(results["controller"]))
    pick = lambda name, scenario, shield: results[
        (results.controller == name) & (results.scenario == scenario) & (results.shield == shield)]
    out = [
        "# Benchmark", "",
        f"{len(TEST_SEEDS)} test episodes per cell, {EPISODE_STEPS} steps (2 days) each; `long_run` is 7 days. "
        "Generated by `python scripts/benchmark.py`.", "",
        f"Comfort range is {COMFORT[0]:.0f}-{COMFORT[1]:.0f}°C in all three zones. Unsafe means any zone above 30°C or below 16°C. "
        "Energy and cost are in the simulator's own units. "
        "Low energy only counts as a saving if comfort is comparable.", "",
        f"Tuned thermostat settings, picked on separate validation seeds: `{tuned}`", "",
    ]
    for shield in (False, True):
        rows = []
        for name in names:
            cell = pick(name, "nominal", shield)
            row = {"Controller": name, **{label: f"{cell[key].mean():.2f}" for key, label in COLUMNS.items()}}
            if shield:
                row["Shield overrides %"] = f"{cell['override_pct'].mean():.2f}"
            rows.append(row)
        out += [f"## Nominal conditions, shield {'on' if shield else 'off'}", "", to_markdown(rows), ""]

    rows = []
    for name in names:
        if name != baseline:
            a, b = pick(name, "nominal", False), pick(baseline, "nominal", False)
            row = {"Controller": name}
            for key in ("reward", "comfort_pct", "energy_day"):
                lo, hi = paired_ci(a[key], b[key])
                row[COLUMNS[key]] = f"{a[key].mean() - b[key].mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
            rows.append(row)
    out += [f"## Difference from {baseline}", "",
            "Shield off, paired by seed, 95% bootstrap interval. An interval containing 0 means no clear difference.", "",
            to_markdown(rows), ""]

    for key in ("reward", "comfort_pct", "unsafe_pct"):
        rows = [{"Scenario": s, **{n: f"{pick(n, s, False)[key].mean():.2f}" for n in names}} for s in SCENARIOS]
        out += [f"## Stress tests: {COLUMNS[key]} (shield off)", "", to_markdown(rows), ""]
    out += ["Scenarios:", ""] + [f"- `{k}`: {v}" for k, v in SCENARIOS.items()]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Benchmark HVAC controllers against simple baselines")
    parser.add_argument("--models", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "models", "*.zip"))))
    parser.add_argument("--output", default=os.path.join(ROOT, "Results", "benchmark"))
    args = parser.parse_args()

    tuned = tune_thermostat()
    print("Tuned thermostat:", tuned)
    baseline = "Tuned thermostat"
    controllers = {"HVAC off": all_off, "Thermostat": Thermostat(), baseline: Thermostat(**tuned)}
    for path in args.models:
        controllers[os.path.splitext(os.path.basename(path))[0]] = load_agent(path)

    parts = []
    for name, controller in controllers.items():
        for scenario, shield in itertools.product(SCENARIOS, (False, True)):
            parts.append(run(controller, scenario, shield=shield).assign(controller=name, scenario=scenario, shield=shield))
        print("done:", name, flush=True)
    results = pd.concat(parts)

    os.makedirs(args.output, exist_ok=True)
    results.to_csv(os.path.join(args.output, "episodes.csv"), index=False)
    report = build_report(results, baseline, tuned)
    with open(os.path.join(args.output, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Report:", os.path.join(args.output, "REPORT.md"))


if __name__ == "__main__":
    main()
