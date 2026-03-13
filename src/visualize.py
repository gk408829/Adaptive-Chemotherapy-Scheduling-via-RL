"""Visualization module — trajectory plots and comparison charts."""

from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from adaptive_chemo_rl.evaluate import EpisodeResult

# ---------------------------------------------------------------------------
# LaTeX-style plot configuration
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "dejavuserif",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
})


def plot_trajectory(result: EpisodeResult, save_path: str) -> None:
    """Plot tumor, toxicity, resistance over time for one episode."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    steps = range(len(result.tumor_trajectory))

    axes[0].plot(steps, result.tumor_trajectory, color="tab:red")
    axes[0].set_ylabel("Tumor Burden")
    axes[0].set_title("Episode Trajectory")

    axes[1].plot(steps, result.toxicity_trajectory, color="tab:orange")
    axes[1].set_ylabel("Toxicity")

    axes[2].plot(steps, result.resistance_trajectory, color="tab:purple")
    axes[2].set_ylabel("Resistance")
    axes[2].set_xlabel("Time Step")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_reward_comparison(
    results: dict[str, list[EpisodeResult]],
    save_path: str,
) -> None:
    """Bar chart comparing cumulative rewards across policies."""
    names = list(results.keys())
    means = [np.mean([ep.cumulative_reward for ep in eps]) for eps in results.values()]
    stds = [np.std([ep.cumulative_reward for ep in eps]) for eps in results.values()]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(names))
    ax.bar(x, means, yerr=stds, capsize=5, color="tab:blue", alpha=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Cumulative Reward")
    ax.set_title("Policy Comparison — Cumulative Reward")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_action_distribution(result: EpisodeResult, save_path: str) -> None:
    """Plot dosage action choices over time."""
    fig, ax = plt.subplots(figsize=(10, 3))
    steps = range(len(result.action_trajectory))
    colors = {0: "tab:green", 1: "tab:blue", 2: "tab:orange", 3: "tab:red"}
    labels = {0: "Holiday", 1: "Low", 2: "Medium", 3: "MTD"}

    for action_val in range(4):
        mask = [i for i, a in enumerate(result.action_trajectory) if a == action_val]
        if mask:
            ax.scatter(
                mask,
                [action_val] * len(mask),
                c=colors[action_val],
                label=labels[action_val],
                s=10,
                marker="s",
            )

    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["Holiday", "Low", "Medium", "MTD"])
    ax.set_xlabel("Time Step")
    ax.set_title("Dosage Actions Over Time")
    ax.legend(loc="upper right", fontsize="small")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
def plot_learning_curve(
    timesteps: list[int],
    rewards: list[float],
    save_path: str,
    window: int = 50,
    title: str = "PPO Learning Curve",
) -> None:
    """Plot episode reward over training timesteps with a rolling average."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(timesteps, rewards, alpha=0.15, s=4, color="tab:blue", label="Episode reward")

    # Rolling average
    if len(rewards) >= window:
        rolling_mean = np.convolve(rewards, np.ones(window) / window, mode="valid")
        rolling_ts = timesteps[window - 1:]
        ax.plot(rolling_ts, rolling_mean, color="tab:red", linewidth=2,
                label=f"Rolling mean ({window} episodes)")

    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.set_title(title)
    ax.legend(loc="lower right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_pareto_frontier(
    results: dict[str, list[EpisodeResult]],
    save_path: str,
    title: str = "Cure Rate vs Toxicity Death Rate",
) -> None:
    """Scatter plot of cure rate vs toxicity death rate per policy.

    Visually shows PPO sitting on the Pareto frontier — high cure, low death.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {
        "PPO": "tab:red",
        "MTD": "tab:blue",
        "Bang-Bang": "tab:green",
        "Adaptive": "tab:orange",
        "Escalating": "tab:purple",
        "Metronomic": "tab:brown",
    }

    for name, episodes in results.items():
        n = len(episodes)
        cure_rate = sum(1 for ep in episodes if ep.termination_reason == "tumor_eliminated") / n
        tox_rate = sum(1 for ep in episodes if ep.termination_reason == "toxicity_exceeded") / n

        color = colors.get(name, "tab:gray")
        ax.scatter(tox_rate * 100, cure_rate * 100, s=120, c=color, zorder=5, edgecolors="black", linewidths=0.8)
        ax.annotate(name, (tox_rate * 100, cure_rate * 100),
                    textcoords="offset points", xytext=(8, 4), fontsize=10)

    ax.set_xlabel("Toxicity Death Rate (%)")
    ax.set_ylabel("Cure Rate (%)")
    ax.set_title(title)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(x=0, color="gray", linewidth=0.5, linestyle="--")

    # Ideal corner annotation
    ax.annotate("← Ideal", xy=(0, 100), fontsize=9, color="gray", style="italic")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_trajectory_grid(
    results: dict[str, list[EpisodeResult]],
    save_path: str,
    title: str = "Tumor Burden Trajectories — All Policies",
) -> None:
    """Grid of tumor burden trajectories for all policies on one figure.

    Shows one representative episode per policy in a 2×N grid, all sharing
    the same y-axis scale for direct visual comparison.
    """
    names = list(results.keys())
    n = len(names)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), sharex=False, sharey=True)
    axes = axes.flatten() if n > 1 else [axes]

    # Find global max for consistent y-axis
    y_max = max(
        max(results[name][0].tumor_trajectory)
        for name in names
    ) * 1.1

    colors = {
        "PPO": "tab:red", "DQN": "tab:cyan", "MTD": "tab:blue",
        "Bang-Bang": "tab:green", "Adaptive": "tab:orange",
        "Escalating": "tab:purple", "Metronomic": "tab:brown",
    }

    for i, name in enumerate(names):
        ax = axes[i]
        ep = results[name][0]
        steps = range(len(ep.tumor_trajectory))
        color = colors.get(name, "tab:gray")

        ax.plot(steps, ep.tumor_trajectory, color=color, linewidth=1.5)
        ax.fill_between(steps, ep.tumor_trajectory, alpha=0.15, color=color)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, y_max)

        # Annotate outcome
        reason = ep.termination_reason
        label = {"tumor_eliminated": "Cured", "toxicity_exceeded": "Tox Death",
                 "horizon_reached": "Horizon"}.get(reason, reason)
        ax.annotate(label, xy=(0.95, 0.95), xycoords="axes fraction",
                    ha="right", va="top", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Time Step")
        if i % ncols == 0:
            ax.set_ylabel("Tumor Burden")

    # Hide unused subplots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_overlay_trajectories(
    results: dict[str, list[EpisodeResult]],
    save_path: str,
    title: str = "Tumor Burden — All Policies",
) -> None:
    """Overlay tumor burden curves for all policies on a single axis.

    Each policy gets one line (first episode). Endpoint markers indicate
    outcome: ★ = Cured, ✕ = Tox Death, ● = Horizon.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    colors = {
        "PPO": "tab:red", "DQN": "tab:cyan", "MTD": "tab:blue",
        "Bang-Bang": "tab:green", "Adaptive": "tab:orange",
        "Escalating": "tab:purple", "Metronomic": "tab:brown",
    }

    outcome_markers = {
        "tumor_eliminated": ("*", 14, "Cured"),
        "toxicity_exceeded": ("X", 10, "Tox Death"),
        "horizon_reached": ("o", 8, "Horizon"),
    }

    for name, episodes in results.items():
        ep = episodes[0]
        steps = range(len(ep.tumor_trajectory))
        color = colors.get(name, "tab:gray")

        # Build label with outcome suffix
        reason = ep.termination_reason
        outcome_tag = {"tumor_eliminated": "Cured", "toxicity_exceeded": "Tox Death",
                       "horizon_reached": "Horizon"}.get(reason, "")
        label = f"{name} ({outcome_tag})" if outcome_tag else name

        ax.plot(steps, ep.tumor_trajectory, color=color, linewidth=1.8,
                label=label, alpha=0.85)

        # Endpoint marker for outcome
        if reason in outcome_markers:
            marker, size, _ = outcome_markers[reason]
            end_x = len(ep.tumor_trajectory) - 1
            end_y = ep.tumor_trajectory[-1]
            ax.scatter(end_x, end_y, marker=marker, s=size**2, c=color,
                       edgecolors="black", linewidths=0.6, zorder=5)

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Tumor Burden")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves_overlay(
    curves: dict[str, tuple[list[int], list[float]]],
    save_path: str,
    window: int = 50,
    title: str = "Learning Curves — PPO vs DQN",
) -> None:
    """Overlay learning curves for multiple algorithms on one axis.

    Parameters
    ----------
    curves : dict mapping algorithm name to (timesteps, rewards) tuple
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    colors = {"PPO": "tab:red", "DQN": "tab:cyan"}

    for name, (timesteps, rewards) in curves.items():
        color = colors.get(name, "tab:gray")
        ax.scatter(timesteps, rewards, alpha=0.08, s=3, color=color)

        if len(rewards) >= window:
            rolling_mean = np.convolve(rewards, np.ones(window) / window, mode="valid")
            rolling_ts = timesteps[window - 1:]
            ax.plot(rolling_ts, rolling_mean, color=color, linewidth=2,
                    label=f"{name} (rolling {window})")

    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
