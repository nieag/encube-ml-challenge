from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class Renderer(ABC):
    @abstractmethod
    def render(
        self,
        step_path: Path,
        view_name: str,
        extra_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        raise NotImplementedError
