"""W7: 실물용 평지 걷기. 앞 = 라이다 쪽(몸 좌표 −X).

W1·W5 의 문제: 명령의 30% 가 강제로 집게 쪽(+X) 0.3 m/s 이상이었고, 회전·옆 명령은 무시하고 서 있어도 손해가 작았다.
바꾼 점: ① 명령 종류를 골고루 (앞·뒤·옆·제자리 회전·앞+회전·서기)
        ② 명령 방향으로 움직인 만큼 비례해서 주는 보상 (가만히 있으면 0점)
"""
from dataclasses import dataclass

import torch

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from . import walk_mdp
from .getup_env_cfg import STAND_H
from .terrain_walk_env_cfg import _energy
from .walk_env_cfg import ostrich_walk_flat_env_cfg


class FrontCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    for f in (self.is_heading_env, self.is_standing_env, self.is_world_env, self.is_forward_env):
      f[env_ids] = False
    n = len(env_ids); u = lambda a, b: torch.empty(n, device=self.device).uniform_(a, b)
    sign = lambda: torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    k = u(0, 1); z = torch.zeros(n, device=self.device)
    pick = lambda lo, hi, v: torch.where((k >= lo) & (k < hi), v, z)
    front, turn = -u(0.05, 0.5), sign() * u(0.2, 1.2)
    # 0~12% 서기, ~40% 앞, ~50% 뒤, ~64% 옆, ~84% 제자리 회전, ~100% 앞+회전
    x = pick(.12, .40, front) + pick(.40, .50, u(0.05, 0.3)) + pick(.84, 1.01, -u(0.05, 0.35))
    y = pick(.50, .64, sign() * u(0.05, 0.2))
    w = pick(.64, .84, turn) + pick(.84, 1.01, sign() * u(0.2, 0.9))
    self.vel_command_b[env_ids] = torch.stack([x, y, w], 1)
    self.is_standing_env[env_ids] = k < .12


@dataclass(kw_only=True)
class FrontCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return FrontCommand(self, env)


def follow_lin(env, target: float):
  """명령 방향으로 움직인 비율 (−1~1). 가만히 있으면 0."""
  c = walk_mdp._cmd(env)[:, :2]; v = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  s = torch.sum(c * c, 1)
  return (torch.sum(v * c, 1) / s.clamp(min=1e-4)).clamp(-1, 1) * (s > 0.03**2) * walk_mdp.up_factor(env, target)


def follow_yaw(env, target: float):
  """명령한 쪽으로 돈 비율 (−1~1). 가만히 있으면 0."""
  c = walk_mdp._cmd(env)[:, 2]; w = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  return (w * c / (c * c).clamp(min=1e-3)).clamp(-1, 1) * (c.abs() > 0.1) * walk_mdp.up_factor(env, target)


def ostrich_walk_front_env_cfg(play: bool = False):
  cfg = ostrich_walk_flat_env_cfg(play=play)
  old = cfg.commands["twist"]
  cfg.commands["twist"] = FrontCommandCfg(
    entity_name="robot", resampling_time_range=(3.0, 8.0), heading_command=False, rel_heading_envs=0.0,
    rel_standing_envs=0.0, rel_forward_envs=0.0, debug_vis=old.debug_vis,
    ranges=type(old.ranges)(lin_vel_x=(-0.5, 0.3), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-1.2, 1.2)))
  r = cfg.rewards
  r["track_lin"].params["std"] = 0.15
  r["track_ang"].weight = 3.0
  r["track_ang"].params["std"] = 0.5
  r["follow_lin"] = RewardTermCfg(func=follow_lin, weight=3.0, params={"target": STAND_H})
  r["follow_yaw"] = RewardTermCfg(func=follow_yaw, weight=3.0, params={"target": STAND_H})
  _energy(cfg)
  return cfg
