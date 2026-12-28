"""일어나기 학습용 보상."""

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

_ROBOT = SceneEntityCfg("robot")
# 몸통 무게중심 근처 점 (base_link 좌표). 서 있을 때 바닥에서 약 0.25 m
_BODY_POINT = (0.015, 0.0, 0.229)


def body_height(env) -> torch.Tensor:
  """몸통 점 높이. 평지: 바닥 기준. 계단·울퉁불퉁 지형(env._terrain_rel): 더 낮은 발바닥 기준."""
  r = env.scene[_ROBOT.name]
  p = torch.tensor(_BODY_POINT, device=env.device).expand(env.num_envs, 3)
  z = (r.data.root_link_pos_w + quat_apply(r.data.root_link_quat_w, p))[:, 2]
  if getattr(env.cfg, "terrain_rel_height", False):
    if not hasattr(env, "_sole_ids"):
      env._sole_ids = r.find_sites((".*_sole",))[0]
    return z - r.data.site_pos_w[:, env._sole_ids, 2].min(dim=1).values
  return z - env.scene.env_origins[:, 2]


def height_reward(env, target: float) -> torch.Tensor:
  """몸통이 높을수록 (서 있는 높이까지) 1 에 가까움."""
  return torch.clamp(body_height(env) / target, 0.0, 1.0)


def upright_cos(env) -> torch.Tensor:
  """똑바로 = 1, 옆으로 누움 = 0, 뒤집힘 = 음수."""
  return -env.scene[_ROBOT.name].data.projected_gravity_b[:, 2]


def standing_pose(env, std: float, target: float) -> torch.Tensor:
  """다 일어났을 때만: 확정 자세(기본 자세)에 가까울수록 1."""
  r = env.scene[_ROBOT.name]
  err = torch.mean(torch.square(r.data.joint_pos - r.data.default_joint_pos), dim=1)
  up = (body_height(env) / target).clamp(0, 1) * upright_cos(env).clamp(0, 1)
  return torch.exp(-err / std**2) * up**4


def still_when_up(env, target: float) -> torch.Tensor:
  """다 일어났을 때 흔들림(관절 속도) 벌점."""
  r = env.scene[_ROBOT.name]
  up = (body_height(env) / target).clamp(0, 1) * upright_cos(env).clamp(0, 1)
  return torch.sum(torch.square(r.data.joint_vel), dim=1) * up**4


def motor_load(env) -> torch.Tensor:
  """모터가 내는 힘 / 1.4 N·m (실물: Present Load 0.1% 단위 ÷ 1000 과 같은 뜻). 바닥을 밟았는지 느끼는 감각."""
  return env.scene[_ROBOT.name].data.actuator_force / 1.4


def not_up(env, target: float) -> torch.Tensor:
  """아직 못 일어났으면 1 (빨리 일어날수록 감점이 적음)."""
  up = (body_height(env) > 0.85 * target) & (upright_cos(env) > 0.9)
  return (~up).float()
