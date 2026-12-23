"""Weights & Biases logging. The API key is read from .env and never printed or logged."""
import os

from dotenv import dotenv_values

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "ThermalENV"
NO_KEY = "No W&B key found. Put WANDB_API_KEY=... in .env, or use --wandb offline / off."


def load_key(env_file=os.path.join(ROOT, ".env")):
    """W&B looks for WANDB_API_KEY. Older .env files call it WANDB_API, so accept both."""
    saved = dotenv_values(env_file)
    for source in (os.environ, saved):
        for name in ("WANDB_API_KEY", "WANDB_API"):
            if source.get(name):
                os.environ["WANDB_API_KEY"] = source[name]
                return True
    return False


def start(name, config, folder, mode="online", group=None):
    """Start or continue a run. Returns None when logging is off."""
    if mode == "off":
        return None
    if mode == "online" and not load_key():
        raise SystemExit(NO_KEY)
    import wandb
    os.makedirs(folder, exist_ok=True)
    return wandb.init(
        project=PROJECT, name=name, id=name, group=group, config=config, dir=folder, mode=mode, resume="allow",
        # Only send metrics and settings: no computer name, code, git details or console output.
        settings=wandb.Settings(console="off", disable_git=True, disable_code=True, save_code=False,
                                x_disable_meta=True, x_disable_machine_info=True, host="local"))
