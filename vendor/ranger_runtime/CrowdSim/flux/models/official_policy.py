# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adapters that train and run the unmodified official FLUX policy."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

def create_policy(
    flux_root: str | Path,
    *,
    device: str,
    integration_steps: int = 5,
    normalization_config=None,
):
    directory = Path(flux_root).expanduser().resolve() / "baselines" / "flux"
    path = directory / "policy_network.py"
    if not path.is_file():
        raise FileNotFoundError(f"Official FLUX policy not found: {path}")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    name = "crowdsim_official_flux_policy_network"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.CFM_RL_Policy(
        image_size=224,
        memory_size=8,
        predict_size=24,
        temporal_depth=16,
        heads=8,
        token_dim=384,
        device=device,
        normalization_config=(
            str(normalization_config) if normalization_config else None
        ),
        cfm_num_steps=int(integration_steps),
    )
