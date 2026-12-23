"""
Search for good hyperparameters with Optuna.

    python scripts/tune.py --study ppo_v2 --trials 30

Trials are ranked by benchmark.score() on validation seeds, never by the reward, or the search
would find settings that exploit the reward. The study is saved in runs/optuna/<study>/ and
running the same command again adds more trials to it.
"""
import argparse
import os
import shutil

import numpy as np
import optuna

import benchmark
import train

FOLDER = os.path.join(train.RUNS, "optuna")


def suggest(trial, algo):
    """Returns (hyperparams, network layers)."""
    params = dict(
        learning_rate=trial.suggest_float("learning_rate", 3e-5, 3e-3, log=True),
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


def make_objective(folder, algo, sim, timesteps, n_seeds, train_fn=train.train):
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

            run = os.path.join(folder, f"trial_{trial.number:04d}_seed{i}")
            shutil.rmtree(run, ignore_errors=True)
            scores.append(train_fn(run, config, on_score=on_score))
        trial.set_user_attr("scores", scores)
        return float(np.mean(scores))
    return objective


def open_study(name, folder):
    os.makedirs(folder, exist_ok=True)
    storage = optuna.storages.RDBStorage(
        "sqlite:///" + os.path.join(folder, "study.db").replace("\\", "/"), heartbeat_interval=60,
        heartbeat_stale_trial_callback=optuna.storages.RetryHeartbeatStaleTrialCallback(max_retry=1))  # retry a trial cut off by a crash
    return optuna.create_study(
        study_name=name, storage=storage, direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(n_startup_trials=10, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))


def search(name, algo, sim, trials, timesteps, n_seeds, root=FOLDER, train_fn=train.train):
    folder = os.path.join(root, name)
    study = open_study(name, folder)
    setup = dict(algo=algo, sim=sim, timesteps=timesteps, n_seeds=n_seeds, limits=str(benchmark.LIMITS))
    if study.user_attrs.get("setup", setup) != setup:
        raise SystemExit(f"Study {name} was started with {study.user_attrs['setup']}. Mixing setups makes scores "
                         "incomparable, so pick another --study name.")
    study.set_user_attr("setup", setup)
    if not study.trials:  # the first trial is the defaults, so the search has something to beat
        d = train.HYPERPARAMS[algo]
        first = {k: d[k] for k in ("learning_rate", "gamma", "gae_lambda", "n_steps")}
        first |= {"ent_coef": 1e-5, "width": 64}
        if algo != "A2C":
            first |= {k: d[k] for k in ("batch_size", "n_epochs", "clip_range")}
        study.enqueue_trial(first)
    # A diverged network raises ValueError. Record that trial as failed and carry on.
    study.optimize(make_objective(folder, algo, sim, timesteps, n_seeds, train_fn), n_trials=trials, catch=(ValueError,))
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
    args = parser.parse_args()
    search(args.study, args.algo, args.sim, args.trials, args.timesteps, args.seeds)


if __name__ == "__main__":
    main()
