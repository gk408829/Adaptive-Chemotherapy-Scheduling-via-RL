"""Training module — PPO and DQN agent setup via Stable Baselines 3."""

from __future__ import annotations

import logging
import os
from typing import Any

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from adaptive_chemo_rl.env import ChemoEnv

logger = logging.getLogger("chemo_rl.train")

DEFAULT_HYPERPARAMS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "ent_coef": 0.05,
    "verbose": 1,
}

DEFAULT_DQN_HYPERPARAMS: dict[str, Any] = {
    "learning_rate": 1e-3,
    "buffer_size": 50_000,
    "learning_starts": 1000,
    "batch_size": 64,
    "gamma": 0.99,
    "exploration_fraction": 0.2,
    "exploration_final_eps": 0.05,
    "target_update_interval": 500,
    "verbose": 1,
}


class TrainingLogCallback(BaseCallback):
    """Logs training metrics every `log_freq` timesteps and records
    episode rewards for learning curve plots."""

    def __init__(self, log_freq: int = 2048, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards: list[float] = []
        self.episode_timesteps: list[int] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                self.episode_timesteps.append(self.num_timesteps)

        if self.num_timesteps % self.log_freq == 0:
            rewards = [info["episode"]["r"] for info in infos if "episode" in info]
            lengths = [info["episode"]["l"] for info in infos if "episode" in info]

            msg = f"timestep={self.num_timesteps}"
            if rewards:
                msg += f", ep_reward_mean={sum(rewards)/len(rewards):.2f}"
                msg += f", ep_len_mean={sum(lengths)/len(lengths):.1f}"
            logger.info(msg)
        return True


def train_agent(
    env: ChemoEnv,
    total_timesteps: int = 100_000,
    hyperparams: dict[str, Any] | None = None,
    seed: int | None = None,
    save_path: str = "models/ppo_chemo",
) -> tuple[PPO, TrainingLogCallback]:
    """Train a PPO agent and save to disk. Returns (model, callback)."""
    params = {**DEFAULT_HYPERPARAMS, **(hyperparams or {})}

    if seed is not None:
        params["seed"] = seed

    model = PPO("MlpPolicy", env, **params)
    callback = TrainingLogCallback()
    model.learn(total_timesteps=total_timesteps, callback=callback)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    model.save(save_path)
    return model, callback


def load_agent(path: str) -> PPO:
    """Load a saved PPO model."""
    return PPO.load(path)


def train_dqn_agent(
    env: ChemoEnv,
    total_timesteps: int = 100_000,
    hyperparams: dict[str, Any] | None = None,
    seed: int | None = None,
    save_path: str = "models/dqn_chemo",
) -> tuple[DQN, TrainingLogCallback]:
    """Train a DQN agent and save to disk. Returns (model, callback)."""
    params = {**DEFAULT_DQN_HYPERPARAMS, **(hyperparams or {})}

    if seed is not None:
        params["seed"] = seed

    model = DQN("MlpPolicy", env, **params)
    callback = TrainingLogCallback()
    model.learn(total_timesteps=total_timesteps, callback=callback)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    model.save(save_path)
    return model, callback


def load_dqn_agent(path: str) -> DQN:
    """Load a saved DQN model."""
    return DQN.load(path)
