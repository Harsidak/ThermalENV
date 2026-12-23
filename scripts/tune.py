"""
Search for good hyperparameters with Optuna.

    python scripts/tune.py --study ppo_v2 --trials 30

Trials are ranked by benchmark.score() on validation seeds, never by the reward, or the search
would find settings that exploit the reward. The study is saved in runs/optuna/<study>/ and
running the same command again adds more trials to it. Each trial uses one CPU core, so
--workers 4 runs four at once.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import optuna

import benchmark
import tracking
import train

FOLDER = os.path.join(train.RUNS, "optuna")
RANGES = 3  # raise this when suggest() changes: one study cannot mix ranges


def suggest(trial, algo):
    """Returns (hyperparams, network layers)."""
    params = dict(
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        lr_schedule=trial.suggest_categorical("lr_schedule", ["constant", "linear"]),
        gamma=trial.suggest_categorical("gamma", [0.97, 0.98, 0.99, 0.995]),
        gae_lambda=trial.suggest_float("gae_lambda", 0.9, 0.99),
        ent_coef=trial.suggest_float("ent_coef", 1e-5, 0.03, log=True),
    )
    if algo == "A2C":
        params["n_steps"] = trial.suggest_categorical("n_steps", [8, 16, 32, 64])
    else:
        params["n_steps"] = trial.suggest_categorical("n_steps", [256, 512, 1024, 2048])
        params["batch_size"] = trial.suggest_categorical("batch_size", [128, 256, 512])
        params["n_epochs"] = trial.suggest_int("n_epochs", 4, 16)
        params["clip_range"] = trial.suggest_float("clip_range", 0.1, 0.3)
    width = trial.suggest_categorical("width", [64, 128, 256])
    return params, [width, width]


def start_tracker(name, config, folder, mode, group):
    try:
        return tracking.start(name, config, folder, mode, group)
    except Exception as error:  # W&B being down must not end a search that takes hours
        print(f"WARNING: {name} is not logged to W&B ({type(error).__name__})", flush=True)
        return None


def default_start(algo):
    d = train.HYPERPARAMS[algo]
    keys = ["learning_rate", "gamma", "gae_lambda", "n_steps"] + ([] if algo == "A2C" else ["batch_size", "n_epochs", "clip_range"])
    return {**{k: d[k] for k in keys}, "lr_schedule": "constant", "ent_coef": 1e-5, "width": 128}


def make_objective(folder, algo, sim, timesteps, n_seeds, train_fn=train.train, wandb="off"):
    def objective(trial):
        params, net = suggest(trial, algo)
        trial.set_user_attr("hyperparams", params)
        trial.set_user_attr("net", net)
        scores = []
        for i in range(n_seeds):
            # Every trial uses the same seeds, kept apart from those of the final runs (0, 1, 2, ...).
            config = train.make_config(algo, sim, timesteps=timesteps, seed=500 + i, hyperparams=params, net=net,
                                       eval_every=max(timesteps // 10, 1))
            evals = []

            def on_score(row):
                evals.append(row["score"])
                if i == 0:  # weak settings are dropped during their first seed
                    trial.report(max(evals), len(evals))
                    if trial.should_prune():
                        raise optuna.TrialPruned()

            name = f"trial_{trial.number:04d}_seed{i}"
            run = os.path.join(folder, name)
            shutil.rmtree(run, ignore_errors=True)
            study = os.path.basename(folder)
            tracker = start_tracker(f"{study}_{name}", config, os.path.join(folder, "wandb_files"), wandb, study)
            try:
                scores.append(train_fn(run, config, on_score=on_score, tracker=tracker))
            finally:
                if tracker:
                    tracker.summary["best_score"] = max(evals, default=None)
                    tracker.finish()
        trial.set_user_attr("scores", scores)
        return float(np.mean(scores))
    return objective


def open_study(name, folder, fixed=None):
    sampler = optuna.samplers.TPESampler(n_startup_trials=10, multivariate=True, constant_liar=True)
    if fixed:
        sampler = optuna.samplers.PartialFixedSampler(fixed, sampler)
    os.makedirs(folder, exist_ok=True)
    storage = optuna.storages.RDBStorage(
        "sqlite:///" + os.path.join(folder, "study.db").replace("\\", "/"), heartbeat_interval=60,
        engine_kwargs={"connect_args": {"timeout": 60}},  # workers wait for each other's writes
        heartbeat_stale_trial_callback=optuna.storages.RetryHeartbeatStaleTrialCallback(max_retry=1))  # retry a trial cut off by a crash
    return optuna.create_study(
        study_name=name, storage=storage, direction="maximize", load_if_exists=True,
        sampler=sampler,
        # Only the worst quarter is stopped early: a setting often meets the limits late in training.
        pruner=optuna.pruners.PercentilePruner(75.0, n_startup_trials=5, n_warmup_steps=3))


def run_trial(name, folder, objective_args, deadline, fixed=None):
    """One trial, or none if the time is up. Returns whether it ran. fixed holds settings to try as they are."""
    if deadline and time.time() > deadline:
        return False
    # One bad trial, such as a diverged network, is recorded as failed and must not end the search.
    open_study(name, folder, fixed).optimize(make_objective(folder, *objective_args), n_trials=1, catch=(Exception,))
    return True


def search(name, algo, sim, trials, timesteps, n_seeds, root=FOLDER, train_fn=train.train, workers=1, hours=None, wandb="off",
           start=None):
    deadline = time.time() + hours * 3600 if hours else None
    folder = os.path.join(root, name)
    study = open_study(name, folder)
    setup = dict(algo=algo, sim=sim, timesteps=timesteps, n_seeds=n_seeds, limits=str(benchmark.LIMITS), ranges=RANGES)
    if study.user_attrs.get("setup", setup) != setup:
        raise SystemExit(f"Study {name} was started with {study.user_attrs['setup']}. Mixing setups makes scores "
                         "incomparable, so pick another --study name.")
    study.set_user_attr("setup", setup)
    # A new study starts with known settings, so the search has something to beat. They are handed out here,
    # not with enqueue_trial(), because two workers can take the same queued trial.
    first = [] if study.trials else (start or [default_start(algo)])[:trials]
    for settings in first:
        suggest(optuna.trial.FixedTrial(settings), algo)  # an incomplete or impossible one fails here, not in a worker
    fixed = first + [None] * (trials - len(first))
    job = (name, folder, (algo, sim, timesteps, n_seeds, train_fn, wandb), deadline)
    if workers == 1:
        ran = [run_trial(*job, f) for f in fixed]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            ran = [r.result() for r in [pool.submit(run_trial, *job, f) for f in fixed]]
    if not all(ran):
        print(f"Time is up after {sum(ran)} of {trials} trials. Run the same command again to add the rest.")
    done = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    if done:
        best = study.best_trial
        train.write_json(os.path.join(folder, "best_params.json"), {
            "algo": algo, "sim": sim, "score": best.value, "trial": best.number,
            "hyperparams": best.user_attrs["hyperparams"], "net": best.user_attrs["net"]})
        print(f"Best of {len(study.trials)} trials: #{best.number}, score {best.value:.2f}. "
              f"Saved to {os.path.join(folder, 'best_params.json')}")
    return study


def main():
    parser = argparse.ArgumentParser(description="Search for good hyperparameters with Optuna")
    parser.add_argument("--study", required=True, help="Study name, saved in runs/optuna/<study>/")
    parser.add_argument("--trials", type=int, required=True, help="How many trials to add")
    parser.add_argument("--algo", default="PPO", choices=list(train.ALGOS))
    parser.add_argument("--sim", default="v2", choices=list(benchmark.SIMS))
    parser.add_argument("--timesteps", type=int, default=300_000, help="Training steps per seed")
    parser.add_argument("--seeds", type=int, default=2, help="Seeds per trial, so one lucky run cannot win")
    parser.add_argument("--workers", type=int, default=1, help="Trials to run at the same time, one CPU core each")
    parser.add_argument("--hours", type=float, help="Start no new trials after this long; running ones still finish")
    parser.add_argument("--start", help="JSON file with a list of settings that a new study tries first, instead of the defaults")
    parser.add_argument("--wandb", default="online", choices=["online", "offline", "off"])
    args = parser.parse_args()
    if args.wandb == "online" and not tracking.load_key():
        raise SystemExit(tracking.NO_KEY)
    start = None
    if args.start:
        with open(args.start) as f:
            start = json.load(f)
    study = search(args.study, args.algo, args.sim, args.trials, args.timesteps, args.seeds,
                   workers=args.workers, hours=args.hours, wandb=args.wandb, start=start)
    if not study.get_trials(states=[optuna.trial.TrialState.COMPLETE]):
        raise SystemExit("No trial finished.")


if __name__ == "__main__":
    main()
