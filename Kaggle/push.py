"""
Run the Optuna search on Kaggle (CPU).

    python Kaggle/push.py --test      # a few minutes, to check that everything works
    python Kaggle/push.py --study a   # the real search
    python Kaggle/push.py --study a --fetch     # download the results into runs/optuna/ once it has finished

It copies the Python files the search needs from scripts/ into Kaggle/code/, uploads that folder as
a private dataset, then uploads optuna_search.ipynb as a private notebook and starts it. Give several
studies (--study a b) to run one notebook for each at the same time. Needs the Kaggle CLI
(`uv tool install kaggle`) and your login in ~/.kaggle/kaggle.json. W&B is off; for --wandb online, add
WANDB_API_KEY to the notebook under Add-ons > Secrets on Kaggle. Nothing is read from .env.

Pushing again adds trials to the search, as long as the last results were fetched first.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(HERE, "code")
NOTEBOOK = "optuna_search.ipynb"
MODULES = ["benchmark", "obs_scaling", "planner", "rewards", "thermal_env", "thermal_env_v2", "tracking", "train", "tune"]
DATASET = "thermalenv-code"


def kaggle(*args, check=True):
    done = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "PYTHONUTF8": "1"})
    if check and done.returncode:
        raise SystemExit(f"kaggle {' '.join(args[:2])} failed:\n{done.stdout}{done.stderr}")
    return done


def username():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    with open(os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")) as f:
        return json.load(f)["username"]


def kernel_title(study):
    """Every study has its own notebook. Kaggle builds the notebook's address from this title."""
    return "ThermalENV " + study.replace("_", "-")


def kernel(user, study):
    return f"{user}/" + kernel_title(study).lower().replace(" ", "-")


def write_json(folder, name, data):
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def copy_code():
    """Refresh Kaggle/code/ and return its fingerprint, which the notebook checks."""
    shutil.rmtree(CODE, ignore_errors=True)
    os.makedirs(CODE)
    for name in MODULES:
        shutil.copy(os.path.join(ROOT, "scripts", name + ".py"), CODE)
    shutil.copy(os.path.join(ROOT, "requirements.txt"), CODE)
    digest = hashlib.sha256()
    for name in sorted(os.listdir(CODE)):
        with open(os.path.join(CODE, name), "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def push_dataset(user, studies):
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(CODE, folder, dirs_exist_ok=True)
        for study in studies:
            earlier = os.path.join(ROOT, "runs", "optuna", study, "study.db")
            if os.path.exists(earlier):
                print(f"Continuing from {earlier}")
                shutil.copy(earlier, os.path.join(folder, study + ".db"))
        write_json(folder, "dataset-metadata.json", {
            "title": "ThermalENV code", "id": f"{user}/{DATASET}", "licenses": [{"name": "MIT"}]})
        exists = kaggle("datasets", "status", f"{user}/{DATASET}", check=False).returncode == 0
        if exists:
            kaggle("datasets", "version", "-p", folder, "-m", "Update code")
        else:
            kaggle("datasets", "create", "-p", folder)  # private unless --public is given
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", f"{user}/{DATASET}", check=False).stdout:
            return
        time.sleep(5)
    raise SystemExit("Kaggle is still processing the dataset. Try again in a few minutes.")


def push_notebook(user, settings):
    with open(os.path.join(HERE, NOTEBOOK), encoding="utf-8") as f:
        notebook = json.load(f)
    cell = next(c for c in notebook["cells"] if "settings" in c["metadata"].get("tags", []))
    cell["source"] = "\n".join(f"{key} = {value!r}" for key, value in settings.items())
    with tempfile.TemporaryDirectory() as folder:
        write_json(folder, NOTEBOOK, notebook)
        write_json(folder, "kernel-metadata.json", {
            "id": kernel(user, settings["STUDY"]), "title": kernel_title(settings["STUDY"]), "code_file": NOTEBOOK, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [f"{user}/{DATASET}"], "competition_sources": [],
            "kernel_sources": [], "model_sources": []})
        print(kaggle("kernels", "push", "-p", folder).stdout.strip())


def fetch(user, study):
    with tempfile.TemporaryDirectory() as folder:
        print(kaggle("kernels", "output", kernel(user, study), "-p", folder).stdout.strip())
        source = os.path.join(folder, study)
        if not os.path.exists(os.path.join(source, "study.db")):
            raise SystemExit(f"The last Kaggle run has no results for the study {study}.")
        target = os.path.join(ROOT, "runs", "optuna", study)
        if os.path.exists(os.path.join(target, "study.db")):
            shutil.copy(os.path.join(target, "study.db"), os.path.join(target, "study.db.bak"))
        shutil.copytree(source, target, dirs_exist_ok=True)
    print(f"Saved in {target}")


def main():
    parser = argparse.ArgumentParser(description="Run the Optuna search on Kaggle")
    parser.add_argument("--study", nargs="+", default=["ppo_v2_long"], help="One or more study names, one notebook each")
    parser.add_argument("--trials", type=int, default=40, help="How many trials to add to each study")
    parser.add_argument("--algo", default="PPO")
    parser.add_argument("--sim", default="v2")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--hours", type=float, default=9.5, help="Start no new trials after this; Kaggle stops at 12 hours")
    parser.add_argument("--start", help="JSON file with a list of settings that new studies try first, shared out between them")
    parser.add_argument("--wandb", default="off", choices=["online", "off"])
    parser.add_argument("--test", action="store_true", help="A tiny search, kept apart from the real one")
    parser.add_argument("--fetch", action="store_true", help="Download the results of the last run and stop")
    args = parser.parse_args()

    user = username()
    if args.fetch:
        for study in args.study:
            fetch(user, study)
        return
    start = []
    if args.start:
        with open(args.start) as f:
            start = json.load(f)
    settings = {"TRIALS": args.trials, "ALGO": args.algo, "SIM": args.sim,
                "TIMESTEPS": args.timesteps, "SEEDS": args.seeds, "HOURS": args.hours, "WANDB": args.wandb}
    studies = args.study
    if args.test:
        studies = [f"test_{i + 1}" for i in range(len(studies))]
        settings |= {"TRIALS": 4, "TIMESTEPS": 20_000, "HOURS": 0.5}
    settings["CODE_HASH"] = copy_code()
    push_dataset(user, [] if args.test else studies)  # a test always starts fresh
    for i, study in enumerate(studies):
        push_notebook(user, {"STUDY": study, **settings, "START": start[i::len(studies)]})


if __name__ == "__main__":
    main()
