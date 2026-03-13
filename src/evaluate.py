"""Evaluation module — runs policies and collects trajectory data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from adaptive_chemo_rl.env import ChemoEnv


@dataclass
class EpisodeResult:
    """Trajectory data from a single episode."""

    tumor_trajectory: list[float] = field(default_factory=list)
    toxicity_trajectory: list[float] = field(default_factory=list)
    resistance_trajectory: list[float] = field(default_factory=list)
    action_trajectory: list[int] = field(default_factory=list)
    reward_trajectory: list[float] = field(default_factory=list)
    cumulative_reward: float = 0.0
    episode_length: int = 0
    termination_reason: str = ""


def _get_action(policy: Any, obs: np.ndarray) -> int:
    """Extract action from either an SB3 model or a baseline controller."""
    result = policy.predict(obs)
    # SB3 models return (action, state); baselines return int
    if isinstance(result, tuple):
        action = result[0]
        return int(action.item()) if hasattr(action, "item") else int(action)
    return int(result)


def evaluate(
    policy: Any,
    env: ChemoEnv,
    n_episodes: int = 50,
    seed: int | None = None,
) -> list[EpisodeResult]:
    """Run policy for n_episodes and collect results."""
    results: list[EpisodeResult] = []

    for i in range(n_episodes):
        ep_seed = seed + i if seed is not None else None
        obs, _ = env.reset(seed=ep_seed)

        ep = EpisodeResult()
        ep.tumor_trajectory.append(float(obs[0]))
        ep.toxicity_trajectory.append(float(obs[1]))
        ep.resistance_trajectory.append(float(obs[2]))

        done = False
        while not done:
            action = _get_action(policy, obs)
            obs, reward, terminated, truncated, info = env.step(action)

            ep.action_trajectory.append(action)
            ep.reward_trajectory.append(reward)
            ep.tumor_trajectory.append(float(obs[0]))
            ep.toxicity_trajectory.append(float(obs[1]))
            ep.resistance_trajectory.append(float(obs[2]))
            ep.cumulative_reward += reward

            done = terminated or truncated

        ep.episode_length = len(ep.action_trajectory)
        ep.termination_reason = info.get("termination_reason", "unknown")
        results.append(ep)

    return results
