"""Heuristic baseline controllers for chemotherapy scheduling."""

from __future__ import annotations

import numpy as np


class MTDBaseline:
    """Always selects maximum tolerated dose (action 3)."""

    def predict(self, obs: np.ndarray) -> int:
        return 3


class BangBangBaseline:
    """Switches between max dose and treatment holiday based on tumor burden threshold."""

    def __init__(self, threshold: float = 0.1) -> None:
        self.threshold = threshold

    def predict(self, obs: np.ndarray) -> int:
        tumor = obs[0]
        return 3 if tumor > self.threshold else 0


class MetronomicBaseline:
    """Always selects low dose (action 1)."""

    def predict(self, obs: np.ndarray) -> int:
        return 1


class AdaptiveBaseline:
    """Toxicity-aware dose cycling: high dose when safe, holiday to recover."""

    def __init__(self, tox_high: float = 2.0, tox_low: float = 1.0) -> None:
        self.tox_high = tox_high
        self.tox_low = tox_low
        self._resting = False

    def predict(self, obs: np.ndarray) -> int:
        toxicity = obs[1]
        if self._resting:
            if toxicity <= self.tox_low:
                self._resting = False
            else:
                return 0
        if toxicity >= self.tox_high:
            self._resting = True
            return 0
        return 3


class EscalatingBaseline:
    """Escalates dose based on tumor response: low → medium → high as needed."""

    def predict(self, obs: np.ndarray) -> int:
        tumor = obs[0]
        if tumor > 0.5:
            return 3  # high
        if tumor > 0.1:
            return 2  # medium
        return 1      # low to finish off
