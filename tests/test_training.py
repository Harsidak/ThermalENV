"""Only tiny runs and a fake trainer: nothing here is a real training run or a real search."""
import json
import os

import numpy as np
import optuna
import pytest

import benchmark as bm
import tracking
import train
import tune

TINY = {"n_steps": 32, "batch_size": 32, "n_epochs": 1}


@pytest.fixture(autouse=True)
def small_validation(monkeypatch):
    monkeypatch.setattr(bm, "VAL_SEEDS", range(10_000, 10_002))
    monkeypatch.setattr(bm, "EPISODE_STEPS", 24)


def tiny(algo="PPO", **changes):
    params = {"n_steps": 8} if algo == "A2C" else TINY
    return train.make_config(**{**dict(algo=algo, timesteps=128, n_envs=2, eval_every=64, hyperparams=params), **changes})


# --- Trainer ---

@pytest.mark.parametrize("algo", list(train.ALGOS))
def test_every_algorithm_trains_saves_and_loads(tmp_path, algo):
    run = str(tmp_path / "run")
    best = train.train(run, tiny(algo))
    assert np.isfinite(best)
    agent = bm.load_agent(os.path.join(run, "best.zip"))
    assert agent.masks == (algo == "MaskablePPO")
    assert len(bm.run(agent, seeds=range(2), steps=10, sim="v2")) == 2
    assert bm.model_name(os.path.join(run, "best.zip")) == "run"


@pytest.mark.parametrize("sim, reward", list(train.ENVS))
def test_every_simulator_and_reward_trains(tmp_path, sim, reward):
    train.train(str(tmp_path / "run"), tiny(sim=sim, reward=reward))


def test_shaping_uses_the_agents_discount():
    env = train.make_envs(tiny(hyperparams={**TINY, "gamma": 0.97}))
    assert env.get_attr("gamma") == [0.97, 0.97]


def test_episodes_end_by_time_limit():
    env = train.make_envs(tiny())
    env.reset()
    done = [env.step(np.zeros((2, 9), int))[2].all() for _ in range(24)]
    assert done == [False] * 23 + [True]


def test_masked_agent_never_picks_a_masked_option(tmp_path):
    run = str(tmp_path / "run")
    train.train(run, tiny("MaskablePPO"))
    agent = bm.load_agent(os.path.join(run, "best.zip"))
    env = bm.BenchEnvV2("heatwave", 0)
    obs = np.stack([env.reset(seed=s)[0] for s in range(20)])
    obs[:, :3] = 29
    agent.reset(20)
    assert not (agent(obs)[:, :3] == 2).any()


# --- Checkpoints ---

def test_resume_continues_where_it_stopped(tmp_path):
    run = str(tmp_path / "run")

    class Crash(Exception):
        pass

    def crash_at_second_eval(row):
        if row["step"] >= 128:
            raise Crash

    with pytest.raises(Crash):
        train.train(run, tiny(timesteps=256), on_score=crash_at_second_eval)
    stopped = json.load(open(os.path.join(train.checkpoints(run)[-1], "state.json")))
    assert stopped["history"][-1]["step"] == 128

    steps = []
    best = train.train(run, resume=True, on_score=lambda row: steps.append(row["step"]))
    assert steps == [192, 256]
    history = json.load(open(os.path.join(train.checkpoints(run)[-1], "state.json")))["history"]
    assert [r["step"] for r in history] == [64, 128, 192, 256]
    assert best == max(r["score"] for r in history)


def test_resume_restores_weights_optimiser_and_reward_scaling(tmp_path):
    run = str(tmp_path / "run")
    train.train(run, tiny())
    last = train.checkpoints(run)[-1]
    model = train.PPO.load(os.path.join(last, "model"))
    scaling = train.VecNormalize.load(os.path.join(last, "scaling.pkl"), train.make_envs(tiny()))
    assert model.num_timesteps == 128
    assert model.policy.optimizer.state_dict()["state"]
    assert scaling.ret_rms.count > 100


def test_unfinished_checkpoints_are_ignored_and_old_ones_removed(tmp_path):
    run = str(tmp_path / "run")
    train.train(run, tiny(timesteps=320))
    assert len(train.checkpoints(run)) == train.KEEP_CHECKPOINTS
    os.makedirs(os.path.join(run, "checkpoints", "step_9999999999.tmp"))
    assert not train.checkpoints(run)[-1].endswith(".tmp")


def test_an_existing_run_is_never_overwritten(tmp_path):
    run = str(tmp_path / "run")
    train.train(run, tiny())
    with pytest.raises(SystemExit, match="already exists"):
        train.train(run, tiny())


def test_the_better_way_to_act_counts_and_is_saved(tmp_path, monkeypatch):
    real = bm.run
    for better in (False, True):
        def run(agent, **kwargs):  # one way of acting is always too warm
            results = real(agent, **kwargs)
            results["comfort_pct"] = 100.0 if agent.sampled == better else 0.0
            return results
        monkeypatch.setattr(bm, "run", run)
        rows, folder = [], str(tmp_path / str(better))
        best = train.train(folder, tiny(), on_score=rows.append)
        assert all(r["sampled"] == better and r["score"] == max(r["top_choice_score"], r["sampled_score"]) for r in rows)
        agent = bm.load_agent(os.path.join(folder, "best.zip"))
        assert agent.sampled == better
        assert bm.score(run(agent, seeds=bm.VAL_SEEDS, sim="v2")) == pytest.approx(best)


def test_sampled_actions_repeat_and_leave_training_alone(tmp_path):
    model = train.PPO("MlpPolicy", train.make_envs(tiny()), n_steps=32, batch_size=32, seed=0, device="cpu")
    agent, obs = bm.Agent(model, sampled=True), np.zeros((4, *model.observation_space.shape), np.float32)
    before, runs = train.torch.get_rng_state(), []
    for _ in range(2):
        agent.reset(4)
        runs.append([agent(obs) for _ in range(5)])
    assert np.array_equal(*runs)
    assert not np.array_equal(runs[0][0], runs[0][1])
    assert train.torch.equal(before, train.torch.get_rng_state())


# --- Reward hacking alarm ---

def history(rewards, missed, cost):
    return [dict(train_reward=r, missed=m, cost_day=c) for r, m, c in zip(rewards, missed, cost)]


@pytest.mark.parametrize("rewards, missed, cost, alarm", [
    ([-3, -3, -3, -1, -1, -1], [0, 0, 0, 9, 9, 9], [9] * 6, True),               # comfort got worse
    ([-3, -3, -3, -1, -1, -1], [0] * 6, [10, 10, 10, 15, 15, 15], True),         # waste got worse
    ([-3, -3, -3, -1, -1, -1], [50, 40, 30, 9, 5, 0], [9] * 6, False),           # honest progress
    ([-3, -3, -3, -1, -1, -1], [50, 50, 50, 9, 9, 9], [1, 1, 1, 15, 15, 15], False),  # paying for comfort
    ([-1, -1, -1, -3, -3, -3], [0, 0, 0, 9, 9, 9], [9] * 6, False),              # both got worse: just bad luck
    ([-3, -1], [0, 9], [9, 9], False),                                           # too early to say
])
def test_hacking_alarm(rewards, missed, cost, alarm):
    assert train.looks_like_hacking(history(rewards, missed, cost)) == alarm


def test_reward_parts_are_logged_and_add_up(tmp_path):
    rows = []
    train.train(str(tmp_path / "run"), tiny(), on_score=rows.append)
    for row in rows:
        parts = [v for k, v in row.items() if k.startswith("part/")]
        assert len(parts) == 6
        assert sum(parts) == pytest.approx(row["train_reward"])


# --- Optuna, with a fake trainer ---

def fake_train(run, config, on_score, tracker=None):
    score = -abs(np.log10(config["hyperparams"]["learning_rate"]) + 3)
    for step in range(5):
        on_score({"score": score - 5 + step})
    return score


def test_search_is_saved_and_can_be_continued(tmp_path):
    args = dict(algo="PPO", sim="v2", timesteps=100, n_seeds=2, root=str(tmp_path), train_fn=fake_train)
    tune.search("s", trials=3, **args)
    study = tune.search("s", trials=2, **args)
    assert len(study.trials) == 5
    assert study.trials[0].params["learning_rate"] == train.HYPERPARAMS["PPO"]["learning_rate"]
    best = json.load(open(tmp_path / "s" / "best_params.json"))
    assert best["score"] == study.best_value and best["algo"] == "PPO"
    train.make_config("PPO", hyperparams=best["hyperparams"], net=best["net"])


def test_search_refuses_to_mix_setups(tmp_path):
    args = dict(algo="PPO", trials=1, timesteps=100, n_seeds=1, root=str(tmp_path), train_fn=fake_train)
    tune.search("s", sim="v2", **args)
    with pytest.raises(SystemExit, match="another --study"):
        tune.search("s", sim="v1", **args)


def test_parallel_search_runs_every_trial_once(tmp_path):
    study = tune.search("s", "PPO", "v2", 5, 100, 1, root=str(tmp_path), train_fn=fake_train, workers=2)
    assert sorted(t.number for t in study.trials) == list(range(5))
    assert all(t.state.is_finished() for t in study.trials)
    assert (tmp_path / "s" / "best_params.json").exists()


def test_parallel_search_tries_each_start_setting_once(tmp_path):
    start = [{**tune.default_start("PPO"), "learning_rate": lr} for lr in (2e-4, 4e-4, 8e-4, 1.6e-3)]
    study = tune.search("s", "PPO", "v2", 6, 100, 1, root=str(tmp_path), train_fn=fake_train, workers=4, start=start)
    assert len(study.trials) == 6 and all(t.state.name in ("COMPLETE", "PRUNED") for t in study.trials)
    tried = [t.params["learning_rate"] for t in study.trials]
    assert all(tried.count(s["learning_rate"]) == 1 for s in start)


def test_impossible_start_settings_are_refused(tmp_path):
    for bad in ({"learning_rate": 1e-3}, {**tune.default_start("PPO"), "width": 7}):
        with pytest.raises(ValueError):
            tune.search("s", "PPO", "v2", 1, 100, 1, root=str(tmp_path), train_fn=fake_train, start=[bad])


def test_search_stops_starting_trials_when_time_is_up(tmp_path, capsys):
    study = tune.search("s", "PPO", "v2", 3, 100, 1, root=str(tmp_path), train_fn=fake_train, hours=1e-9)
    assert not [t for t in study.trials if t.state.is_finished()]
    assert "0 of 3" in capsys.readouterr().out


def test_search_survives_a_wandb_outage(tmp_path, monkeypatch, capsys):
    def down(*args):
        raise ConnectionError
    monkeypatch.setattr(tune.tracking, "start", down)
    study = tune.search("s", "PPO", "v2", 1, 100, 1, root=str(tmp_path), train_fn=fake_train, wandb="online")
    assert study.best_trial.number == 0
    assert "not logged to W&B" in capsys.readouterr().out


def test_only_clearly_weak_trials_are_stopped_early(tmp_path):
    study = tune.open_study("s", str(tmp_path / "s"))
    for value in range(1, 9):
        study.add_trial(optuna.trial.create_trial(value=value, intermediate_values={step: value for step in range(1, 11)}))
    for value, stopped in ((0.5, True), (3.5, False)):  # the second is below the median, but not among the worst
        trial = study.ask()
        trial.report(value, 5)
        assert trial.should_prune() == stopped


@pytest.mark.parametrize("error", [ValueError, FileNotFoundError])
def test_a_failed_trial_does_not_stop_the_search(tmp_path, error):
    def diverge(run, config, on_score, tracker=None):
        raise error("nan")
    study = tune.search("s", "PPO", "v2", 2, 100, 1, root=str(tmp_path), train_fn=diverge)
    assert [t.state for t in study.trials] == [optuna.trial.TrialState.FAIL] * 2


@pytest.mark.parametrize("algo", list(train.ALGOS))
def test_suggested_settings_are_valid(tmp_path, algo):
    params, net = tune.suggest(optuna.trial.FixedTrial({
        "learning_rate": 1e-3, "lr_schedule": "linear", "gamma": 0.98, "gae_lambda": 0.95, "ent_coef": 0.001, "n_steps": 512 if algo != "A2C" else 8,
        "batch_size": 128, "n_epochs": 4, "clip_range": 0.2, "width": 128}), algo)
    config = train.make_config(algo, hyperparams=params, net=net, n_envs=2)
    train.ALGOS[algo]("MlpLstmPolicy" if algo == "RecurrentPPO" else "MlpPolicy", train.make_envs(config),
                      **train.model_params(config["hyperparams"]))


def test_linear_learning_rate_falls_to_zero_and_survives_resume(tmp_path):
    config = tiny()
    config["hyperparams"] |= {"learning_rate": 1e-3, "lr_schedule": "linear"}
    folder = str(tmp_path / "run")
    train.train(folder, config)
    model = train.PPO.load(train.checkpoints(folder)[-1] + "/model", device="cpu")
    assert model.lr_schedule(1.0) == 1e-3 and model.lr_schedule(0.5) == 5e-4 and model.lr_schedule(0.0) == 0
    train.write_json(os.path.join(folder, "config.json"), {**config, "timesteps": config["timesteps"] * 2})
    train.train(folder, resume=True)
    bm.load_agent(os.path.join(folder, "best.zip"))


# --- W&B ---

def test_key_name_in_env_file_is_mapped(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "")
    monkeypatch.delenv("WANDB_API", raising=False)
    (tmp_path / ".env").write_text("WANDB_API=not-a-real-key\n")
    assert tracking.load_key(str(tmp_path / ".env"))
    assert os.environ["WANDB_API_KEY"] == "not-a-real-key"


def test_missing_key_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "load_key", lambda: False)
    with pytest.raises(SystemExit, match="No W&B key"):
        tracking.start("x", {}, str(tmp_path))


def test_logging_can_be_switched_off(tmp_path):
    assert tracking.start("x", {}, str(tmp_path), mode="off") is None
