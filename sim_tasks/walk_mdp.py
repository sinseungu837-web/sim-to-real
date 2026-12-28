"""보행 학습용 보상. 모두 '서 있을 때만' 점수가 나오게 해서, 넘어지면 먼저 일어나는 걸 우선하게 한다."""

import torch

from .getup_mdp import body_height, upright_cos


def up_factor(env, target: float) -> torch.Tensor:
  return ((body_height(env) / target).clamp(0, 1) * upright_cos(env).clamp(0, 1)) ** 4


def _cmd(env, name="twist"):
  return env.command_manager.get_command(name)


def track_lin_vel_up(env, std: float, target: float) -> torch.Tensor:
  """명령한 앞뒤·옆 속도를 잘 따라갈수록 1 (몸통 기준)."""
  v = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  err = torch.sum(torch.square(_cmd(env)[:, :2] - v), dim=1)
  return torch.exp(-err / std**2) * up_factor(env, target)


def track_ang_vel_up(env, std: float, target: float) -> torch.Tensor:
  """명령한 회전 속도를 잘 따라갈수록 1."""
  w = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  err = torch.square(_cmd(env)[:, 2] - w)
  return torch.exp(-err / std**2) * up_factor(env, target)


def single_stance(env, sensor_name: str, t_min: float, t_max: float, cmd_threshold: float, target: float) -> torch.Tensor:
  """한 발만 들고 있을 때(번갈아 걷기) 점수. 두 발 다 뜨기(뛰기)·질질 끌기 방지. 움직이라는 명령일 때만."""
  air = env.scene[sensor_name].data.current_air_time  # [N, 2]
  in_air = air > 0
  one = in_air.sum(dim=1) == 1
  good = ((air > t_min) & (air < t_max)).any(dim=1)
  c = _cmd(env)
  moving = (torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])) > cmd_threshold
  return (one & good & moving).float() * up_factor(env, target)


def pose_walk(env, std_stand: float, std_walk: float, cmd_threshold: float, target: float) -> torch.Tensor:
  """확정 자세 근처 유지. 서 있으라는 명령이면 엄격하게, 걸으라면 느슨하게."""
  r = env.scene["robot"]
  err = torch.mean(torch.square(r.data.joint_pos - r.data.default_joint_pos), dim=1)
  c = _cmd(env)
  moving = (torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])) > cmd_threshold
  std = torch.where(moving, torch.full_like(err, std_walk), torch.full_like(err, std_stand))
  return torch.exp(-err / std**2) * up_factor(env, target)


def still_when_standing_cmd(env, cmd_threshold: float, target: float) -> torch.Tensor:
  """서 있으라는 명령일 때만 흔들림 벌점."""
  r = env.scene["robot"]
  c = _cmd(env)
  standing = (torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])) <= cmd_threshold
  return torch.sum(torch.square(r.data.joint_vel), dim=1) * standing.float() * up_factor(env, target)


def mech_power(env) -> torch.Tensor:
  """모터가 쓰는 기계적 일률 합 |힘 × 속도| (W 에 비례). 같은 속도면 덜 쓰는 걸음을 좋아하게."""
  r = env.scene["robot"]
  return torch.sum(torch.abs(r.data.actuator_force * r.data.joint_vel), dim=1)


def goal_progress(env, target: float) -> torch.Tensor:
  """목표 쪽으로 다가가는 속도 / 정한 속도 (-1~1). 막혀서 옆으로 돌아가도 결국 다가가면 점수."""
  t = env.command_manager.get_term("twist")
  v = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
  prog = torch.sum(v * t.goal_dir_w, dim=1) / t.speed.clamp(min=0.05)
  prog = prog.clamp(-1, 1) * (~t.is_standing_env).float()
  return prog * up_factor(env, target)


def goal_reached(env) -> torch.Tensor:
  """목표 도착 순간 1."""
  return env.command_manager.get_term("twist").reached_now.float()
