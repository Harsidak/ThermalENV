"""
Benchmark HVAC controllers against simple baselines.

The score is not the training reward. It is: the lowest energy cost among controllers
that keep people comfortable and safe (see LIMITS). Every controller faces the same
weather, seed by seed, so differences are paired. Three separate seed sets are used:
training, validation (tuning and picking checkpoints) and test (the reported numbers).

    python scripts/benchmark.py                              # both simulators, the published model
    python scripts/benchmark.py --sim v2 --models runs/my_run/best.zip
"""
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from rewards import COMFORT, NewReward
from thermal_env import ThermalEnv
from thermal_env_v2 import ThermalEnvV2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS_PER_DAY = 96          # 15-minute steps
EPISODE_STEPS = 192         # 2 days
VAL_SEEDS = range(10_000, 10_030)
TEST_SEEDS = range(20_000, 20_100)
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 2))  # each one takes memory, more so with a model loaded

# A controller must meet all of these, averaged over episodes, before its cost counts.
LIMITS = {
    "comfort_pct": ("at least", 95.0),
    "unsafe_pct": ("at most", 0.5),
    "stale_air_pct": ("at most", 1.0),
    "dirty_air_pct": ("at most", 1.0),
}

SCENARIOS = {
    "nominal": "Normal start conditions",
    "long_run": "Nominal, but for 7 days",
    "heatwave": "Outdoor temperature starts at 40C (v2: stays about 10C hotter)",
    "cold_snap": "Outdoor temperature starts at 8C (v2: stays about 10C colder)",
    "bad_air": "CO2 starts at 1400 ppm, AQI at 180",
    "sensor_noise": "Zone temperature sensors have 2C of noise",
    "missing_sensor": "Outdoor temperature and occupancy sensors read 0",
    "solar_blackout": "No solar generation",
    "battery_failure": "Battery always empty",
}


# --- Scenarios ---

class Scenario:
    """Adds one scenario to a simulator. The simulation itself is unchanged."""

    def __init__(self, scenario="nominal", seed=0, shield=False):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}")
        self.scenario = scenario
        self.sensor_rng = np.random.default_rng(seed)  # separate, so noise never shifts the weather
        super().__init__(safety_shield=shield)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        shift = {"heatwave": 10, "cold_snap": -10}.get(self.scenario)
        if shift and isinstance(self, ThermalEnvV2):
            self.mean_outdoor += shift
            self._set_outside()
        elif shift:
            self.outdoor_temp = 40.0 if shift > 0 else 8.0
        elif self.scenario == "bad_air":
            self.co2_level, self.aqi = 1400.0, 180.0
        elif self.scenario == "battery_failure":
            self.battery_level = 0.0
        return self._get_obs(), {}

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


class BenchEnv(Scenario, ThermalEnv):
    """The paper's simulator with the paper's reward."""


class BenchEnvV2(Scenario, NewReward, ThermalEnvV2):
    """The harder simulator with the new reward."""


SIMS = {"v1": BenchEnv, "v2": BenchEnvV2}


# --- Controllers: take a batch of observations, return a batch of actions ---
# A controller with memory also has reset(n), called before n new episodes start.

def all_off(obs):
    return np.zeros((len(obs), 9), int)


class Thermostat:
    """Rule-based controller. Sees the same observations as the agent.

    proportional  use more fan when further away, instead of always the lowest
    to_edge       only correct back to the edge of the deadband, not to the target
    lookahead     act on where the outdoor temperature will push the zone next
    setback       extra degrees of slack while nobody is in
    start_hour    treat the building as occupied from this hour, to be ready for arrivals
    """

    def __init__(self, target=22.0, deadband=0.5, proportional=False, vent_co2=700, purify_aqi=45,
                 to_edge=False, lookahead=False, setback=0.0, start_hour=None):
        self.target, self.deadband, self.proportional = target, deadband, proportional
        self.vent_co2, self.purify_aqi = vent_co2, purify_aqi
        self.to_edge, self.lookahead = to_edge, lookahead
        self.setback, self.start_hour = setback, start_hour

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=float)
        temps, occupied, hour = obs[:, :3], obs[:, 12:13] > 0, obs[:, 13:14]
        if self.lookahead:
            temps = temps + 0.05 * (obs[:, 6:7] - temps) + 0.1 * occupied
        if self.start_hour is not None:
            occupied = occupied | ((hour >= self.start_hour) & (hour < 12))
        band = self.deadband + self.setback * ~occupied
        error = temps - self.target
        gap = np.abs(error) - band * self.to_edge
        # Fan level f moves a zone (f + 1) * 0.5C per step: pick the level that closes the gap.
        level = np.ceil(gap / 0.5 - 1e-6) if self.to_edge else np.round(gap / 0.5)
        action = air_rules(obs, self.vent_co2, self.purify_aqi)
        action[:, :3] = np.where(error > band, 1, np.where(error < -band, 2, 0))
        if self.proportional:
            action[:, 3:6] = np.clip(level - 1, 0, 3)
        return action


class PID:
    """Classic PID on each zone's temperature."""

    def __init__(self, target=22.0, kp=0.8, ki=0.05, kd=0.1, vent_co2=950, purify_aqi=45):
        self.target, self.kp, self.ki, self.kd = target, kp, ki, kd
        self.vent_co2, self.purify_aqi = vent_co2, purify_aqi

    def reset(self, n):
        self.total, self.last = np.zeros((n, 3)), None

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=float)
        error = obs[:, :3] - self.target
        self.total = np.clip(self.total + error, -20, 20)
        change = 0 if self.last is None else error - self.last
        self.last = error
        push = self.kp * error + self.ki * self.total + self.kd * change
        level = np.round(np.abs(push) / 0.5)
        action = air_rules(obs, self.vent_co2, self.purify_aqi)
        action[:, :3] = np.where(level == 0, 0, np.where(push > 0, 1, 2))
        action[:, 3:6] = np.clip(level - 1, 0, 3)
        return action


def air_rules(obs, vent_co2, purify_aqi):
    action = np.zeros((len(obs), 9), int)
    action[:, 6] = obs[:, 4] > vent_co2
    action[:, 7] = obs[:, 5] > purify_aqi
    return action


def thermostat_settings(sim):
    comfort = [dict(target=t, deadband=d, lookahead=l, proportional=p, to_edge=e, vent_co2=950)
               for t, d, l, (p, e) in itertools.product(
                   [21.0, 22.0, 23.0], [0.5, 1.0, 1.5, 1.9], [False, True],
                   [(False, False), (True, False), (True, True)])]
    if sim == "v1":  # people never leave, so nothing about occupancy matters
        return comfort
    return [{**c, "setback": s, "start_hour": h} for c in comfort
            for s, h in [(0.0, None), (4.0, None), (4.0, 7.0), (4.0, 6.0)]]


def pid_settings(sim):
    return [dict(target=t, kp=p, ki=i, kd=d) for t, p, i, d in itertools.product(
        [21.0, 22.0, 23.0], [0.4, 0.8, 1.2], [0.0, 0.05, 0.1], [0.0, 0.3])]


def _score_setting(job):
    make, setting, sim, seeds, steps = job
    return score(run(make(**setting), seeds=seeds, steps=steps, sim=sim))


def tune(make, settings, sim, seeds=VAL_SEEDS, steps=None, workers=WORKERS):
    """The setting with the best score, chosen on validation seeds only."""
    jobs = [(make, s, sim, seeds, steps) for s in settings]
    if workers == 1:
        scores = [_score_setting(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            scores = list(pool.map(_score_setting, jobs, chunksize=4))
    return settings[int(np.argmax(scores))]


class Agent:
    """A trained model as a controller. Handles models with memory too.

    It takes its top choice every time, or with sampled=True picks at random by its own odds, as in training.
    """

    def __init__(self, model, masks=False, sampled=False):
        self.model, self.masks, self.sampled = model, masks, sampled

    def reset(self, n):
        self.state, self.first = None, np.ones(n, bool)
        if self.sampled:
            import torch
            self.random = torch.Generator().manual_seed(0).get_state()

    def predict(self, obs, **extra):
        if not self.sampled:
            return self.model.predict(obs, deterministic=True, **extra)
        import torch
        with torch.random.fork_rng(devices=[]):  # repeatable, and training's own random numbers stay untouched
            torch.set_rng_state(self.random)
            result = self.model.predict(obs, deterministic=False, **extra)
            self.random = torch.get_rng_state()
        return result

    def __call__(self, obs):
        extra = {"action_masks": action_masks(obs)} if self.masks else {}
        actions, self.state = self.predict(obs, state=self.state, episode_start=self.first, **extra)
        self.first = np.zeros(len(obs), bool)
        return actions


def action_masks(obs):
    """Which options make sense, given only what the agent can see. True means allowed.

    Rules out heating a warm room, cooling a cool one, and cleaning or drying good air.
    """
    obs = np.atleast_2d(obs)
    masks = np.ones((len(obs), 31), bool)  # 4+4+4 modes, 4+4+4 fans, 3 ventilation, 2 purifier, 2 dehumidifier
    for zone in range(3):
        masks[:, 4 * zone + 1] = masks[:, 4 * zone + 3] = obs[:, zone] > 19.0
        masks[:, 4 * zone + 2] = obs[:, zone] < 25.0
    masks[:, 28] = obs[:, 5] > 10
    masks[:, 30] = obs[:, 3] > 40
    return masks


def model_name(path):
    """runs/my_run/best.zip is called my_run, anything else by its file name."""
    name = os.path.splitext(os.path.basename(path))[0]
    return os.path.basename(os.path.dirname(os.path.abspath(path))) if name == "best" else name


def load_agent(path):
    """Models from train.py have a .json beside them that says which algorithm they use and how to act."""
    import sb3_contrib
    import stable_baselines3
    config, sampled = os.path.splitext(path)[0] + ".json", False
    if os.path.isfile(config):
        with open(config) as f:
            saved = json.load(f)
        algo, sampled = saved["algo"], saved.get("sampled", False)
    else:
        algo = "A2C" if "a2c" in os.path.basename(path).lower() else "PPO"
    cls = getattr(stable_baselines3, algo, None) or getattr(sb3_contrib, algo)
    return Agent(cls.load(path, device="cpu"), masks=algo == "MaskablePPO", sampled=sampled)


# --- Running and scoring ---

def run(controller, scenario="nominal", seeds=TEST_SEEDS, steps=None, shield=False, sim="v1"):
    """One row of metrics per seed."""
    steps = steps or (7 * STEPS_PER_DAY if scenario == "long_run" else EPISODE_STEPS)
    envs = [SIMS[sim](scenario, seed, shield) for seed in seeds]
    obs = np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)])
    if hasattr(controller, "reset"):
        controller.reset(len(envs))
    battery_start = np.array([env.battery_level for env in envs])
    log = {k: np.zeros((steps, len(envs))) for k in
           ("reward", "comfort", "occupied", "deviation", "unsafe", "stale_air", "dirty_air", "humid",
            "energy", "cost", "price", "override")}
    for t in range(steps):
        actions = controller(obs)
        for i, env in enumerate(envs):
            obs[i], reward, _, _, info = env.step(actions[i])
            temps, ran = env.indoor_temps, env.last_action
            log["reward"][t, i] = reward
            log["occupied"][t, i] = env.occupancy
            log["comfort"][t, i] = np.all((temps >= COMFORT[0]) & (temps <= COMFORT[1]))
            log["deviation"][t, i] = np.abs(temps - env.target_temp).mean()
            log["unsafe"][t, i] = np.any((temps > 30) | (temps < 16))
            log["stale_air"][t, i] = env.co2_level > 1000
            log["dirty_air"][t, i] = env.aqi > 50
            log["humid"][t, i] = not 40 <= env.indoor_humidity <= 60
            log["energy"][t, i] = energy_used(env, ran)
            log["cost"][t, i] = info["energy_cost"]
            log["price"][t, i] = env.energy_price
            log["override"][t, i] = env.overridden
    people = np.maximum(log["occupied"].sum(axis=0), 1)
    while_in = lambda key: (log[key] * log["occupied"]).sum(axis=0) / people
    # Ending with an emptier battery than you started with is a debt, not a saving.
    battery_used = (battery_start - [env.battery_level for env in envs]) / 10
    return pd.DataFrame({
        "seed": list(seeds),
        "reward": log["reward"].mean(axis=0),
        "comfort_pct": 100 * while_in("comfort"),
        "deviation": while_in("deviation"),
        "unsafe_pct": 100 * log["unsafe"].mean(axis=0),
        "stale_air_pct": 100 * log["stale_air"].mean(axis=0),
        "dirty_air_pct": 100 * log["dirty_air"].mean(axis=0),
        "humid_pct": 100 * log["humid"].mean(axis=0),
        "energy_day": STEPS_PER_DAY * log["energy"].mean(axis=0),
        "cost_day": STEPS_PER_DAY / steps * (log["cost"].sum(axis=0) + battery_used * log["price"].mean(axis=0)),
        "override_pct": 100 * log["override"].mean(axis=0),
    })


def energy_used(env, action):
    """Electricity for one step, before solar and battery."""
    return env._total_load(action[:3], action[3:6], *action[6:])


def violation(results):
    """Total percentage points by which the limits are missed. 0 means all are met."""
    mean = results[list(LIMITS)].mean()
    return float(sum(max(0, limit - mean[k] if kind == "at least" else mean[k] - limit)
                     for k, (kind, limit) in LIMITS.items()))


def score(results):
    """One number, higher is better: minus the cost per day if every limit is met.

    Missing a limit always scores below meeting them all, however cheap it was.
    """
    missed = violation(results)
    return -float(results["cost_day"].mean()) if missed == 0 else -1000.0 - missed


def paired_ci(a, b, n=10_000):
    """95% bootstrap interval for mean(a - b), pairing by seed."""
    diff = np.asarray(a) - np.asarray(b)
    picks = np.random.default_rng(0).integers(0, len(diff), (n, len(diff)))
    return tuple(np.percentile(diff[picks].mean(axis=1), [2.5, 97.5]))


# --- Report ---

COLUMNS = {
    "cost_day": "Cost / day", "comfort_pct": "Comfort %", "unsafe_pct": "Unsafe temp %",
    "stale_air_pct": "CO2 > 1000 %", "dirty_air_pct": "AQI > 50 %", "humid_pct": "Humidity off %",
    "energy_day": "Energy / day", "reward": "Reward / step",
}
BASELINE = "Tuned thermostat"
PLANNER = "Planner (sees the future)"


def to_markdown(rows):
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows])


def build_report(results, settings, sim):
    names = list(dict.fromkeys(results["controller"]))
    pick = lambda name, scenario, shield: results[
        (results.controller == name) & (results.scenario == scenario) & (results.shield == shield)]
    limits = ", ".join(f"{COLUMNS[k]} {kind} {limit:g}" for k, (kind, limit) in LIMITS.items())
    out = [
        f"# Benchmark: simulator {sim}", "",
        f"{results.seed.nunique()} test episodes per cell, 2 days each; `long_run` is 7 days. "
        "Generated by `python scripts/benchmark.py`.", "",
        f"**The winner is the cheapest controller that meets every limit:** {limits}. "
        f"Comfort means all three zones within {COMFORT[0]:.0f}-{COMFORT[1]:.0f}°C while people are in. "
        "Cost is in the simulator's own units and charges for draining the battery.", "",
        "Settings, picked on separate validation seeds:", "",
        *[f"- {name}: `{s}`" for name, s in settings.items()], "",
    ]
    for shield in (False, True):
        rows = []
        for name in names:
            cell = pick(name, "nominal", shield)
            if cell.empty:
                continue
            row = {"Controller": name, "Meets limits": "yes" if violation(cell) == 0 else "**no**",
                   **{label: f"{cell[key].mean():.2f}" for key, label in COLUMNS.items()}}
            if shield:
                row["Shield overrides %"] = f"{cell['override_pct'].mean():.2f}"
            rows.append(row)
        out += [f"## Nominal conditions, shield {'on' if shield else 'off'}", "", to_markdown(rows), ""]

    rows = []
    for name in names:
        if name != BASELINE:
            a, b = pick(name, "nominal", False), pick(BASELINE, "nominal", False)
            row = {"Controller": name}
            for key in ("cost_day", "comfort_pct"):
                lo, hi = paired_ci(a[key], b[key])
                row[COLUMNS[key]] = f"{a[key].mean() - b[key].mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
            row["Meets limits"] = "yes" if violation(a) == 0 else "**no**"
            rows.append(row)
    out += [f"## Difference from {BASELINE}", "",
            "Shield off, paired by seed, 95% bootstrap interval. An interval containing 0 means no clear difference. "
            "Being cheaper only counts if the limits are met.", "", to_markdown(rows), ""]

    stressed = [n for n in names if n != PLANNER]
    for key in ("comfort_pct", "unsafe_pct", "cost_day"):
        rows = [{"Scenario": s, **{n: f"{pick(n, s, False)[key].mean():.2f}" for n in stressed}} for s in SCENARIOS]
        out += [f"## Stress tests: {COLUMNS[key]} (shield off)", "", to_markdown(rows), ""]
    out += ["Scenarios:", ""] + [f"- `{k}`: {v}" for k, v in SCENARIOS.items()]
    return "\n".join(out) + "\n"


def _run_cell(job):
    name, controller, scenario, shield, sim, seeds, steps = job
    if isinstance(controller, str):
        controller = load_agent(controller)
    return run(controller, scenario, seeds, steps, shield, sim).assign(
        controller=name, scenario=scenario, shield=shield)


def benchmark(sim, models, seeds=TEST_SEEDS, steps=None, workers=WORKERS):
    from planner import planner
    settings = {
        BASELINE: tune(Thermostat, thermostat_settings(sim), sim, steps=steps, workers=workers),
        "PID": tune(PID, pid_settings(sim), sim, steps=steps, workers=workers),
    }
    controllers = {"HVAC off": all_off, "Basic thermostat": Thermostat(),
                   BASELINE: Thermostat(**settings[BASELINE]), "PID": PID(**settings["PID"])}
    controllers.update({model_name(p): p for p in models})
    jobs = [(name, c, scenario, shield, sim, seeds, steps) for name, c in controllers.items()
            for scenario, shield in itertools.product(SCENARIOS, (False, True))]
    jobs.append((PLANNER, planner(sim, seeds, steps or EPISODE_STEPS, workers), "nominal", False, sim, seeds, steps))
    if workers == 1:
        parts = [_run_cell(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_run_cell, jobs))
    results = pd.concat(parts, ignore_index=True)
    return results, build_report(results, settings, sim)


def main():
    parser = argparse.ArgumentParser(description="Benchmark HVAC controllers against simple baselines")
    parser.add_argument("--sim", nargs="*", choices=list(SIMS), default=list(SIMS))
    parser.add_argument("--models", nargs="*", default=[os.path.join(ROOT, "models", "hvac_ppo_final.zip")])
    parser.add_argument("--output", default=os.path.join(ROOT, "Results", "benchmark"))
    parser.add_argument("--workers", type=int, default=WORKERS, help="processes to use; fewer needs less memory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    for sim in args.sim:
        results, report = benchmark(sim, args.models, workers=args.workers)
        results.to_csv(os.path.join(args.output, f"episodes_{sim}.csv"), index=False)
        path = os.path.join(args.output, f"REPORT_{sim}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        print("Report:", path, flush=True)


if __name__ == "__main__":
    main()
