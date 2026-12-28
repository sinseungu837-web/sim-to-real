"""목표 지점 명령. 신경망이 받는 값은 걷기와 똑같이 '원하는 속도(앞뒤, 옆, 회전)'.
목표 지점 쪽으로 향하는 속도를 매 순간 계산해서 넣어 준다 → 걷기 모델과 그대로 호환.
속도 크기 = 사람이 정한 속도(나중에 수동 조절). 도착하면 다음 목표."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import wrap_to_pi


class GoalVelocityCommand(UniformVelocityCommand):
  cfg: "GoalVelocityCommandCfg"

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.goal_w = torch.zeros(self.num_envs, 2, device=self.device)
    self.speed = torch.zeros(self.num_envs, device=self.device)
    self.goal_dir_w = torch.zeros(self.num_envs, 2, device=self.device)
    self.goal_dist = torch.zeros(self.num_envs, device=self.device)
    self.reached_now = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.metrics["goals_reached"] = torch.zeros(self.num_envs, device=self.device)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    n = len(env_ids); r = torch.empty(n, device=self.device)
    ang = r.uniform_(-3.1416, 3.1416).clone()
    dist = torch.empty(n, device=self.device).uniform_(*self.cfg.goal_dist_range)
    pos = self.robot.data.root_link_pos_w[env_ids, :2]
    self.goal_w[env_ids] = pos + torch.stack([torch.cos(ang), torch.sin(ang)], 1) * dist.unsqueeze(1)
    self.speed[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.speed_range)
    self.is_heading_env[env_ids] = False
    self.is_world_env[env_ids] = False
    self.is_forward_env[env_ids] = False

  def _update_command(self, env_ids=None):
    del env_ids
    d = self.goal_w - self.robot.data.root_link_pos_w[:, :2]
    self.goal_dist = torch.norm(d, dim=1)
    self.goal_dir_w = d / self.goal_dist.clamp(min=1e-6).unsqueeze(1)
    reached = (self.goal_dist < self.cfg.reach_radius) & ~self.is_standing_env
    self.reached_now = reached
    if reached.any():
      ids = reached.nonzero().flatten()
      self.metrics["goals_reached"][ids] += 1
      self._resample(ids)
      d = self.goal_w - self.robot.data.root_link_pos_w[:, :2]
      self.goal_dist = torch.norm(d, dim=1)
      self.goal_dir_w = d / self.goal_dist.clamp(min=1e-6).unsqueeze(1)
    h = self.robot.data.heading_w
    c, s = torch.cos(h), torch.sin(h)
    dx, dy = self.goal_dir_w[:, 0], self.goal_dir_w[:, 1]
    bx, by = c * dx + s * dy, -s * dx + c * dy
    cmd = self.vel_command_b
    cmd[:, 0] = self.speed * bx
    cmd[:, 1] = (self.speed * by).clamp(-self.cfg.max_side, self.cfg.max_side)
    cmd[:, 2] = (self.cfg.turn_gain * torch.atan2(by, bx)).clamp(*self.cfg.ranges.ang_vel_z)
    stand = self.is_standing_env.unsqueeze(-1)
    cmd.masked_fill_(stand, 0.0)


@dataclass(kw_only=True)
class GoalVelocityCommandCfg(UniformVelocityCommandCfg):
  goal_dist_range: tuple[float, float] = (1.0, 3.0)
  speed_range: tuple[float, float] = (0.05, 0.4)
  reach_radius: float = 0.2
  max_side: float = 0.15
  turn_gain: float = 1.0

  def build(self, env):
    return GoalVelocityCommand(self, env)
