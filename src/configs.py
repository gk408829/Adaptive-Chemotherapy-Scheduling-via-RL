"""Environment configurations for easy and hard scenarios."""

from adaptive_chemo_rl.env import DEFAULT_CONFIG

EASY_CONFIG = {**DEFAULT_CONFIG}

HARD_CONFIG = {
    **DEFAULT_CONFIG,
    # Faster tumor growth — harder to outpace
    "growth_rate": 0.07,
    # Moderate drugs — need strategy, not brute force
    "dose_efficacy": [0.0, 0.12, 0.35, 0.6],
    # More noise
    "noise_scale": 0.008,
    # Toxicity accumulates faster
    "toxicity_coeff": [0.0, 0.06, 0.12, 0.25],
    "toxicity_decay": 0.02,
    "toxicity_threshold": 5.0,
    # Resistance builds faster, decays slower
    "resistance_increment": 0.05,
    "resistance_decay": 0.008,
    # Reward tuned for longer episodes
    "alpha": 0.8,
    "gamma_reward": 1.2,
    "beta_resistance": 1.0,
    "toxicity_terminal_penalty": -30.0,
    "success_reward": 150.0,
    "survival_bonus": 0.3,
    "snap_threshold": 0.02,
    # Longer horizon
    "max_horizon": 300,
}
