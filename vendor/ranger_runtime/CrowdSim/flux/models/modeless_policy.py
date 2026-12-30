"""Observation-conditioned action flow with supervised visual pedestrian tokens."""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import nn

from CrowdSim.flux.models.official_policy import create_policy
from CrowdSim.flux.models.pedestrian_interaction import VisualPedestrianInteraction
ACTION_SCALE = 4.0

SCHEMA = "modeless_pedestrian_ungated_memory_v4"


def attach_pedestrian_modules(model, num_queries=4):
    model.pedestrian_interaction = VisualPedestrianInteraction(
        token_dim=model.token_dim,
        num_queries=num_queries,
        future_steps=model.predict_size,
        heads=model.attention_heads,
    )
    # Keep the pretrained observation position table intact. Pedestrian tokens
    # get independent positions instead of clamping to its last entry.
    model.pedestrian_position = nn.Parameter(
        torch.zeros(1, num_queries, model.token_dim)
    )
    nn.init.normal_(model.pedestrian_position, std=0.02)
    return model


def create_modeless_policy(
    flux_root, *, device, integration_steps=5, normalization_config=None, num_queries=4
):
    model = create_policy(
        flux_root,
        device=device,
        integration_steps=integration_steps,
        normalization_config=normalization_config,
    )
    return attach_pedestrian_modules(model, num_queries).to(device)


def encode_observation(model, images, depths, goals):
    device = next(model.parameters()).device
    rgbd = model.rgbd_encoder(images, depths)
    goal = model.point_encoder(
        torch.as_tensor(goals, device=device, dtype=torch.float32)
    ).unsqueeze(1)
    _, future, exist, ped_memory = model.pedestrian_interaction(rgbd)
    return rgbd, goal, ped_memory, future, exist


def predict_velocity(model, x, timestep, rgbd, goal, ped_memory):
    time = model.time_emb(timestep.to(x.device)).reshape(1, 1, -1).expand(len(x), 1, -1)
    # Preserve FLUX's three goal slots and RGB-D position indices (4 onward).
    observation = torch.cat((time, goal, goal, goal, rgbd), dim=1)
    observation = observation + model.cond_pos_embed(observation)
    condition = torch.cat((observation, ped_memory + model.pedestrian_position), dim=1)
    action = model.input_embed(x)
    action = action + model.out_pos_embed(action)
    output = model.decoder(
        tgt=action, memory=condition, tgt_mask=model.tgt_mask.to(x.device)
    )
    return model.action_head(model.layernorm(output))


def generate_from_inputs(
    model, images, depths, goals, candidates=1, initial_noise=None
):
    """Pure visual inference. GT and categorical labels are not inputs.

    Returns metric trajectories [B,C,H,3] and normalized action increments.
    """
    if candidates < 1 or model.cfm_num_steps < 1:
        raise ValueError("Positive candidates/steps required")
    rgbd, goal, ped_memory, _, _ = encode_observation(model, images, depths, goals)
    B = len(goal)
    repeat = lambda x: x.repeat_interleave(candidates, dim=0)
    rgbd, goal, ped_memory = map(repeat, (rgbd, goal, ped_memory))
    shape = (B * candidates, model.predict_size, 3)
    x = (
        torch.randn(shape, device=goal.device)
        if initial_noise is None
        else initial_noise.to(goal.device).clone()
    )
    if tuple(x.shape) != shape:
        raise ValueError(f"initial_noise must be {shape}")
    times = torch.linspace(1, 0, model.cfm_num_steps + 1, device=x.device)
    last = model.noise_scheduler.config.num_train_timesteps - 1
    for t, next_t in pairwise(times):
        timestep = (t * last).round().clamp(1, last).reshape(1)
        x = x + (t - next_t) * predict_velocity(
            model, x, timestep, rgbd, goal, ped_memory
        )
    actions = x.reshape(B, candidates, model.predict_size, 3)
    trajectories = torch.cumsum(
        model.denormalize_action_tensor(actions) / ACTION_SCALE, dim=2
    )
    return trajectories, actions
