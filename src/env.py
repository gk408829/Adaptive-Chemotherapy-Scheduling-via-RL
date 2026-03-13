"""
Chemotherapy Scheduling Gymnasium Environment
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------------------------------------------------------------------------
# Default configuration -- "easy" scenario
# Override any subset via ChemoEnv(config={...}) for harder variants.
# See adaptive_chemo_rl/configs.py for the HARD_CONFIG preset.
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: dict[str, Any] = {
    # -- Tumor dynamics --
    # Gompertzian growth rate. Higher = tumor regrows faster between treatments.
    "growth_rate": 0.05,
    # Carrying capacity K in g(x) = r*x*ln(K/x). Tumor saturates at this level.
    "carrying_capacity": 2.0,
    # Kill strength per action [holiday, low, medium, high].
    # Effective kill = efficacy[action] * (1 - resistance) * tumor.
    "dose_efficacy": [0.0, 0.15, 0.35, 0.7],
    # Gaussian noise std added to tumor update each step (biological stochasticity).
    "noise_scale": 0.005,

    # -- Toxicity --
    # Toxicity added per action [holiday, low, medium, high].
    "toxicity_coeff": [0.0, 0.05, 0.1, 0.2],
    # Passive toxicity decay per step (body clears drug over time).
    "toxicity_decay": 0.02,
    # Patient dies if toxicity exceeds this value.
    "toxicity_threshold": 5.0,

    # -- Resistance --
    # Resistance gained per high-dose action (z += increment).
    "resistance_increment": 0.03,
    # Resistance lost per non-high-dose action (z -= decay). Sensitive cells repopulate.
    "resistance_decay": 0.01,

    # -- Reward shaping --
    # Per-step penalty proportional to tumor burden: -alpha * x
    "alpha": 1.0,
    # Per-step penalty for toxicity cost of chosen action: -gamma * tox_coeff[action]
    "gamma_reward": 1.0,
    # Per-step penalty proportional to current resistance: -beta * z
    "beta_resistance": 0.5,
    # One-time penalty when patient dies from toxicity.
    "toxicity_terminal_penalty": -20.0,
    # One-time bonus when tumor is eliminated.
    "success_reward": 100.0,
    # Per-step bonus for staying alive (incentivizes survival over dying fast).
    "survival_bonus": 0.5,

    # -- Episode --
    # Tumor burden at episode start.
    "initial_tumor": 1.0,
    # If tumor drops below this, snap to zero (Gompertzian growth never truly
    # reaches zero, so this threshold defines "practically eliminated").
    "snap_threshold": 0.01,
    # Maximum episode length before truncation.
    "max_horizon": 200,
}


class ChemoEnv(gym.Env):
    """
    Gymnasium environment for adaptive chemotherapy scheduling.

    Observation: [tumor_burden, toxicity, resistance] -- shape (3,)
    Action:      Discrete(4) -- holiday / low / medium / high dose
    """

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        # Merge user overrides on top of defaults
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

        # Observation: [tumor in [0,inf), toxicity in [0,inf), resistance in [0,1]]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([np.inf, np.inf, 1.0], dtype=np.float32),
            shape=(3,),
            dtype=np.float32,
        )
        # 4 discrete actions: 0=holiday, 1=low, 2=medium, 3=high
        self.action_space = spaces.Discrete(4)

        # Internal state variables
        self._tumor: float = 0.0
        self._toxicity: float = 0.0
        self._resistance: float = 0.0
        self._step_count: int = 0
        self._np_random: np.random.Generator | None = None

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset to initial state: full tumor, zero toxicity, zero resistance."""
        super().reset(seed=seed)
        self._np_random = np.random.default_rng(seed)
        self._tumor = float(self.cfg["initial_tumor"])
        self._toxicity = 0.0
        self._resistance = 0.0
        self._step_count = 0
        return self._obs(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Execute one treatment step.

        State transition:
          1. Tumor:      x' = max(0, x + growth(x) - kill(action, z)*x + noise)
          2. Toxicity:   y' = max(0, y + tox_coeff[action] - tox_decay)
          3. Resistance: z' = z + increment (if high dose), z - decay (otherwise)

        Returns: (observation, reward, terminated, truncated, info)
        """
        assert self.action_space.contains(action), f"Invalid action {action}"

        # ---- 1. Tumor update ----
        # Gompertzian growth: fast when tumor is small, slows near carrying capacity
        growth = self._compute_growth(self._tumor)
        # Drug kill: stronger drugs and lower resistance = more tumor killed
        k_eff = self._compute_efficacy(action, self._resistance)
        # Biological noise (stochastic treatment response)
        noise = float(self._np_random.normal(0, self.cfg["noise_scale"]))
        # Net tumor change: growth - kill + noise
        self._tumor = max(0.0, self._tumor + growth - k_eff * self._tumor + noise)
        # Snap to zero if tumor is negligibly small (Gompertzian never truly hits 0)
        if self._tumor < self.cfg["snap_threshold"]:
            self._tumor = 0.0

        # ---- 2. Toxicity update ----
        # Accumulates from treatment, decays passively (body clears drug)
        self._toxicity = max(
            0.0,
            self._toxicity + self.cfg["toxicity_coeff"][action] - self.cfg["toxicity_decay"],
        )

        # ---- 3. Resistance update ----
        # High dose (action 3) selects for resistant cells -> resistance increases
        # All other actions allow sensitive cells to repopulate -> resistance decreases
        if action == 3:
            self._resistance = min(1.0, self._resistance + self.cfg["resistance_increment"])
        else:
            self._resistance = max(0.0, self._resistance - self.cfg["resistance_decay"])

        self._step_count += 1

        # ---- 4. Reward ----
        reward = self._compute_reward(self._tumor, action)

        # ---- 5. Termination check ----
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        if self._tumor == 0.0:
            # Success: tumor eliminated
            terminated = True
            reward += self.cfg["success_reward"]
            info["termination_reason"] = "tumor_eliminated"
        elif self._toxicity > self.cfg["toxicity_threshold"]:
            # Failure: patient dies from toxicity
            terminated = True
            reward += self.cfg["toxicity_terminal_penalty"]
            info["termination_reason"] = "toxicity_exceeded"

        if not terminated and self._step_count >= self.cfg["max_horizon"]:
            # Truncated: ran out of time (tumor persists)
            truncated = True
            info["termination_reason"] = "horizon_reached"

        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        """Pack state into observation array."""
        return np.array(
            [self._tumor, self._toxicity, self._resistance], dtype=np.float32
        )

    def _compute_growth(self, x: float) -> float:
        """
        Gompertzian tumor growth: g(x) = r * x * ln(K / x)

        Properties:
          - Zero growth at x=0 (no tumor) and x=K (at carrying capacity)
          - Maximum growth rate at x = K/e ~ 0.37*K
          - Biologically realistic: small tumors grow fast, large tumors slow down
        """
        if x <= 0:
            return 0.0
        K = self.cfg["carrying_capacity"]
        if x >= K:
            return 0.0
        return self.cfg["growth_rate"] * x * math.log(K / x)

    def _compute_efficacy(self, action: int, z: float) -> float:
        """
        Effective drug kill rate: k_eff = efficacy[action] * (1 - z)

        At zero resistance (z=0), full drug effect.
        At full resistance (z=1), drug has zero effect -- tumor is immune.
        """
        return self.cfg["dose_efficacy"][action] * (1.0 - z)

    def _compute_reward(self, x: float, action: int) -> float:
        """
        Per-step reward combining four signals:

          R = -alpha*x  -  gamma*c[action]  -  beta*z  +  survival_bonus

        Components:
          -alpha*x:           Penalize tumor burden (primary objective)
          -gamma*c[action]:   Penalize toxicity cost of chosen dose
          -beta*z:            Penalize resistance level (discourage reckless high-dosing)
          +survival_bonus:    Reward for staying alive (prevents "die fast" strategies)
        """
        return (
            -self.cfg["alpha"] * x
            - self.cfg["gamma_reward"] * self.cfg["toxicity_coeff"][action]
            - self.cfg["beta_resistance"] * self._resistance
            + self.cfg["survival_bonus"]
        )
