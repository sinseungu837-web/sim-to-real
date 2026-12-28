"""W8: 최고 속도 걷기·달리기 (평지). 앞 = 라이다 쪽(몸 좌표 −X). W7_front 에서 시작.

W7 과 다른 점:
 ① 앞 명령을 최대 1.0 m/s 까지 (W7 은 0.5). 빠른 명령이 더 자주 나오게 치우침
 ② 명령한 방향으로 움직인 만큼 주는 보상 3 → 4 (빨리 갈수록 이득)
 ③ 속도 오차 허용폭 0.15 → 0.25 m/s (빠를 때도 배울 신호가 남게)
 ④ 에너지 벌점 −0.02 → −0.005 (빨리 달리는 데 드는 힘을 너무 아끼지 않게)
사람이 화면에서 속도를 0~100% 로 고르면 그 속도로 가는 것은 W7 과 같음.
"""
from dataclasses import dataclass

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from .front_env_cfg import ostrich_walk_front_env_cfg

FRONT_MAX = 1.0


class FastCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    for f in (self.is_heading_env, self.is_standing_env, self.is_world_env, self.is_forward_env):
      f[env_ids] = False
    n = len(env_ids); u = lambda a, b: torch.empty(n, device=self.device).uniform_(a, b)
    sign = lambda: torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    k = u(0, 1); z = torch.zeros(n, device=self.device)
    pick = lambda lo, hi, v: torch.where((k >= lo) & (k < hi), v, z)
    front = -(0.05 + (FRONT_MAX - 0.05) * u(0, 1).sqrt())          # 빠른 쪽으로 치우침
    # 0~10% 서기, ~50% 앞(최대 1.0), ~60% 뒤, ~70% 옆, ~84% 제자리 회전, ~100% 앞+회전
    x = pick(.10, .50, front) + pick(.50, .60, u(0.05, 0.5)) + pick(.84, 1.01, -u(0.05, 0.8))
    y = pick(.60, .70, sign() * u(0.05, 0.3))
    w = pick(.70, .84, sign() * u(0.2, 1.5)) + pick(.84, 1.01, sign() * u(0.2, 0.9))
    self.vel_command_b[env_ids] = torch.stack([x, y, w], 1)
    self.is_standing_env[env_ids] = k < .10


@dataclass(kw_only=True)
class FastCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return FastCommand(self, env)


def ostrich_walk_fast_env_cfg(play: bool = False):
  cfg = ostrich_walk_front_env_cfg(play=play)
  old = cfg.commands["twist"]
  cfg.commands["twist"] = FastCommandCfg(
    entity_name="robot", resampling_time_range=(3.0, 8.0), heading_command=False, rel_heading_envs=0.0,
    rel_standing_envs=0.0, rel_forward_envs=0.0, debug_vis=old.debug_vis,
    ranges=type(old.ranges)(lin_vel_x=(-FRONT_MAX, 0.5), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.5, 1.5)))
  r = cfg.rewards
  r["follow_lin"].weight = 4.0
  r["track_lin"].params["std"] = 0.25
  r["energy"].weight = -0.005
  return cfg
