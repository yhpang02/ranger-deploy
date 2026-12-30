# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""RGB preprocessing and observation history for RANGER."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np
import torch

from CrowdSim.utils.vision import resize_with_letterbox


class CameraHistory:
    def __init__(self, num_robots: int, memory_size: int):
        self.input_color = "bgr"
        self.histories = [deque(maxlen=memory_size) for _ in range(num_robots)]

    def reset(self, robot_ids: Iterable[int] | None = None) -> None:
        ids = range(len(self.histories)) if robot_ids is None else robot_ids
        for robot_id in ids:
            self.histories[int(robot_id)].clear()

    @staticmethod
    def _as_tensor(value: torch.Tensor | np.ndarray) -> torch.Tensor:
        return value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)

    def _prepare_rgb(self, rgb: torch.Tensor | np.ndarray) -> np.ndarray:
        value = self._as_tensor(rgb).cpu()
        if value.ndim != 4:
            raise ValueError(f"Expected RGB [B,C,H,W] or [B,H,W,C], got {tuple(value.shape)}")
        if value.shape[1] in (3, 4):
            value = value[:, :3]
        elif value.shape[-1] in (3, 4):
            value = value[..., :3].permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Cannot identify RGB channels in shape {tuple(value.shape)}")
        value = resize_with_letterbox(value.float(), 224)
        if float(value.max()) <= 1.0:
            value = value * 255.0
        value = value.clamp(0.0, 255.0).round().byte().permute(0, 2, 3, 1)
        if self.input_color == "rgb":
            # The official server converts PIL RGB to OpenCV BGR before inference.
            value = value[..., [2, 1, 0]]
        return value.float().numpy() / 255.0
