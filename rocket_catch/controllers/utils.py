"""Structured time-series telemetry logger."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Logger:
    """Collects per-step scalar/vector telemetry and converts to contiguous NumPy arrays."""

    records: dict[str, list] = field(default_factory=dict)

    def log(self, **kwargs: object) -> None:
        """Append one timestep of named signals."""
        for k, v in kwargs.items():
            if k not in self.records:
                self.records[k] = []
            self.records[k].append(v.copy() if isinstance(v, np.ndarray) else v)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Convert all logged lists into stacked NumPy arrays."""
        return {k: np.asarray(v) for k, v in self.records.items()}

    def reset(self) -> None:
        """Clear all logged telemetry."""
        self.records.clear()
