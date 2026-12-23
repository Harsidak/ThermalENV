"""
Train an HVAC agent.

    python scripts/train.py --name my_run                    # new run, saved in runs/my_run/
    python scripts/train.py --name my_run --resume           # continue after a stop or crash

runs/<name>/ holds config.json, history.csv, checkpoints/ and best.zip. The best version is
picked by benchmark.score() on validation seeds, never by the reward.
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
from importlib.metadata import version

import numpy as np
import torch
from gymnasium.wrappers import TimeLimit
from sb3_contrib import MaskablePPO, RecurrentPPO
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import benchmark
import rewards
import tracking
from obs_scaling import ScaledObs
from thermal_env import ThermalEnv
from thermal_env_v2 import ThermalEnvV2

RUNS = os.path.join(benchmark.ROOT, "runs")
ALGOS = {"PPO": PPO, "A2C": A2C, "MaskablePPO": MaskablePPO, "RecurrentPPO": RecurrentPPO}
PPO_DEFAULTS = dict(learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10, gamma=0.99,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.0)
HYPERPARAMS = {
    "PPO": PPO_DEFAULTS,
    "MaskablePPO": PPO_DEFAULTS,
    "RecurrentPPO": PPO_DEFAULTS,
    "A2C": dict(learning_rate=7e-4, n_steps=16, gamma=0.99, gae_lambda=0.95, ent_coef=0.0),
}
KEEP_CHECKPOINTS = 3


# --- Environment ---

class Varied:
    """Starts episodes in varied conditions, so the agent learns to recover and not only to coast."""

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        self.time_of_day = rng.randint(0, 96) * 0.25
        self.indoor_temps = rng.uniform(16, 32, size=3)
        self.co2_level = rng.uniform(400, 1600)
        self.aqi = rng.uniform(0, 200)
        self.battery_level = rng.uniform(0, 100)
        if isinstance(self, ThermalEnvV2):
            self._set_outside()  # price, people and sun for the new hour
        else:
            self.outdoor_temp = rng.uniform(5, 42)
        return self._get_obs(), {}

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["raw_reward"] = float(reward)
        return obs, reward, terminated, truncated, info

    def action_masks(self):
        return benchmark.action_masks(self._get_obs())[0]

    def _log_safety_violation(self, reason):
        pass


class V1(Varied, rewards.NewReward, ThermalEnv):
    pass


class V2(Varied, rewards.NewReward, ThermalEnvV2):
    pass


class V1Paper(Varied, ThermalEnv):
    pass


class V2Paper(Varied, ThermalEnvV2):
    pass


ENVS = {("v1", "new"): V1, ("v2", "new"): V2, ("v1", "paper"): V1Paper, ("v2", "paper"): V2Paper}


def make_envs(config):
    def make(rank):
        def _init():
            env = ENVS[config["sim"], config["reward"]](safety_shield=config["shield"])
            env.gamma = config["hyperparams"]["gamma"]  # shaping is only harmless if this matches the agent
            env.reset(seed=config["seed"] * config["n_envs"] + rank)
            # The simulators never end an episode by themselves.
            return TimeLimit(env, benchmark.EPISODE_STEPS)
        return _init
    return DummyVecEnv([make(i) for i in range(config["n_envs"])])


# --- Watching for reward hacking ---

def looks_like_hacking(history, window=3):
    """True if the reward went up lately while what we actually want got worse.

    history has a dict per evaluation, with train_reward, missed (limits, in points) and cost_day.
    """
    if len(history) < 2 * window:
        return False
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    before, now = history[-2 * window:-window], history[-window:]
    gain = mean(now, "train_reward") - mean(before, "train_reward")
    if gain <= 0.02 * abs(mean(before, "train_reward")):
        return False
    if mean(now, "missed") > mean(before, "missed") + 1:
        return True
    legal = all(r["missed"] == 0 for r in before + now)
    return legal and mean(now, "cost_day") > 1.05 * mean(before, "cost_day")


# --- Checkpoints ---

def write_json(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=2)
    os.replace(path + ".tmp", path)


def checkpoints(folder):
    """Finished checkpoints, oldest first. Ones cut off half-way still end in .tmp and are ignored."""
    root = os.path.join(folder, "checkpoints")
    names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    return [os.path.join(root, n) for n in names if not n.endswith(".tmp")]


def save_checkpoint(folder, model, state):
    final = os.path.join(folder, "checkpoints", f"step_{model.num_timesteps:010d}")
    if os.path.isdir(final):
        return
    partial = final + ".tmp"
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    model.save(os.path.join(partial, "model"))              # weights and optimiser
    model.get_vec_normalize_env().save(os.path.join(partial, "scaling.pkl"))
    write_json(os.path.join(partial, "state.json"), state)  # best score and history
    os.rename(partial, final)
    for old in checkpoints(folder)[:-KEEP_CHECKPOINTS]:
        shutil.rmtree(old)


class Watch(BaseCallback):
    """At regular intervals: score on validation seeds, keep the best, save a checkpoint, log."""

    def __init__(self, folder, config, tracker=None, on_score=None, state=None):
        super().__init__()
        self.folder, self.config, self.tracker, self.on_score = folder, config, tracker, on_score
        self.best = state["best"] if state else -np.inf
        self.history = state["history"] if state else []
        self.next_check = (self.history[-1]["step"] if self.history else 0) + config["eval_every"]
        self.sums, self.count = {}, 0

    def _on_step(self):
        for info in self.locals["infos"]:
            for key, value in {"train_reward": info["raw_reward"], **{
                    f"part/{k}": v for k, v in info.get("reward_parts", {}).items()}}.items():
                self.sums[key] = self.sums.get(key, 0.0) + value
            self.count += 1
        return True

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next_check:
            self.next_check = self.num_timesteps + self.config["eval_every"]
            self.check()

    def _on_training_end(self):
        if self.count:
            self.check()

    def check(self):
        # Always taking the top choice can miss a limit that the agent meets as trained, so both ways are
        # scored. The better one counts, and is saved with the model so that it is always run that way.
        both = [benchmark.run(benchmark.Agent(self.model, self.config["algo"] == "MaskablePPO", sampled),
                              seeds=benchmark.VAL_SEEDS, sim=self.config["sim"]) for sampled in (False, True)]
        scores = [benchmark.score(r) for r in both]
        sampled = scores[1] > scores[0]
        results = both[sampled]
        row = {"step": self.num_timesteps, "score": max(scores), "missed": benchmark.violation(results),
               "sampled": sampled, "top_choice_score": scores[0], "sampled_score": scores[1]}
        row.update({k: float(v) for k, v in results.drop(columns=["seed", "reward"]).mean().items()})
        row.update({k: v / self.count for k, v in self.sums.items()})
        self.sums, self.count = {}, 0
        self.history.append(row)
        row["hacking_alarm"] = looks_like_hacking(self.history)

        if row["score"] > self.best:
            self.best = row["score"]
            self.model.save(os.path.join(self.folder, "best"))
            write_json(os.path.join(self.folder, "best.json"), {**self.config, "step": row["step"], "score": row["score"],
                                                                    "sampled": sampled})
        save_checkpoint(self.folder, self.model, {"best": self.best, "history": self.history})
        with open(os.path.join(self.folder, "history.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)
        if self.tracker:
            self.tracker.log({**{f"eval/{k}": v for k, v in row.items() if k != "step"}, "eval/best": self.best}, step=row["step"])
        print(f"{row['step']:>9} steps  score {row['score']:9.2f} (best {self.best:9.2f})  comfort {row['comfort_pct']:5.1f}%  "
              f"cost/day {row['cost_day']:6.2f}  reward {row['train_reward']:7.3f}", flush=True)
        if row["hacking_alarm"]:
            print("          WARNING: reward is rising while the real score gets worse. Check the part/* columns.", flush=True)
        if self.on_score:
            self.on_score(row)


# --- Training ---

def make_config(algo="PPO", sim="v2", reward="new", timesteps=1_000_000, seed=0, n_envs=8, shield=False,
                eval_every=50_000, hyperparams=None, net=(64, 64)):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=benchmark.ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    return dict(algo=algo, sim=sim, reward=reward, timesteps=timesteps, seed=seed, n_envs=n_envs, shield=shield,
                eval_every=eval_every, hyperparams={**HYPERPARAMS[algo], **(hyperparams or {})}, net=list(net),
                commit=commit, versions={p: version(p) for p in ("stable-baselines3", "sb3-contrib", "torch", "gymnasium", "numpy")})


def model_params(hyperparams):
    """Hyperparameters as the algorithm takes them. A "linear" lr_schedule falls to zero by the end of training."""
    params = dict(hyperparams)
    if params.pop("lr_schedule", "constant") == "linear":
        params["learning_rate"] = LinearSchedule(params["learning_rate"], 0.0, 1.0)
    return params


def train(folder, config=None, resume=False, tracker=None, on_score=None):
    """Train a run in its folder and return the best validation score."""
    config_path = os.path.join(folder, "config.json")
    if resume:
        with open(config_path) as f:
            config = json.load(f)
    elif os.path.exists(config_path):
        raise SystemExit(f"{folder} already exists. Use --resume to continue it, or pick another --name.")
    else:
        os.makedirs(folder, exist_ok=True)
        write_json(config_path, config)

    torch.set_num_threads(1)  # these networks are too small to gain from more
    saved = checkpoints(folder) if resume else []
    seed = config["seed"]
    for seeder in (torch.manual_seed, np.random.seed, random.seed):
        seeder(seed)
    env, algo, state = make_envs(config), ALGOS[config["algo"]], None
    if saved:
        with open(os.path.join(saved[-1], "state.json")) as f:
            state = json.load(f)
        env = VecNormalize.load(os.path.join(saved[-1], "scaling.pkl"), env)
        model = algo.load(os.path.join(saved[-1], "model"), env=env, device="cpu")
        # Fresh weather, or the resumed part would replay the episodes the run started with.
        env.seed(seed * config["n_envs"] + 1_000 + model.num_timesteps % 8_000)
        print(f"Resuming from step {model.num_timesteps}", flush=True)
    else:
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=config["hyperparams"]["gamma"])
        policy = "MlpLstmPolicy" if config["algo"] == "RecurrentPPO" else "MlpPolicy"
        model = algo(policy, env, seed=seed, device="cpu", **model_params(config["hyperparams"]),
                     policy_kwargs={"features_extractor_class": ScaledObs, "net_arch": list(config["net"])})
    watch = Watch(folder, config, tracker, on_score, state)
    left = config["timesteps"] - model.num_timesteps
    if left > 0:
        model.learn(left, callback=watch, reset_num_timesteps=not saved)
    return watch.best


def main():
    parser = argparse.ArgumentParser(description="Train an HVAC agent")
    parser.add_argument("--name", required=True, help="Run name, saved in runs/<name>/")
    parser.add_argument("--resume", action="store_true", help="Continue this run from its last checkpoint, with its own settings")
    parser.add_argument("--algo", default="PPO", choices=list(ALGOS))
    parser.add_argument("--sim", default="v2", choices=list(benchmark.SIMS))
    parser.add_argument("--reward", default="new", choices=["new", "paper"])
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shield", action="store_true", help="Train with the safety shield on")
    parser.add_argument("--params", help="JSON file with hyperparameters from tune.py")
    parser.add_argument("--wandb", default="online", choices=["online", "offline", "off"])
    args = parser.parse_args()

    folder = os.path.join(RUNS, args.name)
    if args.resume:
        if not os.path.isfile(os.path.join(folder, "config.json")):
            raise SystemExit(f"Nothing to resume in {folder}")
        with open(os.path.join(folder, "config.json")) as f:
            config = json.load(f)
    else:
        if os.path.exists(os.path.join(folder, "config.json")):
            raise SystemExit(f"{folder} already exists. Use --resume to continue it, or pick another --name.")
        params = {}
        if args.params:
            with open(args.params) as f:
                params = json.load(f)
            if params["algo"] != args.algo:
                raise SystemExit(f"{args.params} was tuned for {params['algo']}, not {args.algo}")
        config = make_config(args.algo, args.sim, args.reward, args.timesteps, args.seed, shield=args.shield,
                             hyperparams=params.get("hyperparams"), net=params.get("net", (64, 64)))
    os.makedirs(folder, exist_ok=True)
    tracker = tracking.start(args.name, config, folder, args.wandb, group=f"{config['algo']}-{config['sim']}")
    best = train(folder, config, args.resume, tracker)
    if tracker:
        tracker.summary["best_score"] = best
        tracker.finish()
    print(f"Best validation score {best:.2f}, saved to {os.path.join(folder, 'best.zip')}")


if __name__ == "__main__":
    main()
