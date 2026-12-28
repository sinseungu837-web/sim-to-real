"""ShiftOstrich '안전 일어나기' (S1·S2): 실물을 망가뜨리지 않게 처음부터 다시 학습.

v4 와 다른 점 (2026-12-28 실물 시험: 관절 한계 넘어 밀기 + 최고 속도로 퍽퍽 움직임)
  1. 관절 범위 = 실물에서 잰 값(laptop_robot/joint_range.json)의 좌우 중 좁은 쪽 − 5°
     무릎 최대만 115°: 다리를 펴면 발이 몸통에 닿아 87°에서 막히고, 엉덩이를 굽히면 더 접히므로 충돌로 막음
  2. 충돌: 다리 ↔ 몸통(앞·뒤 판, 팔 포함), 같은 다리의 발 ↔ 허벅지, 정강이 ↔ 엉덩이 부품
     → 시뮬레이션에서도 관절이 판을 통과하지 못함. 부딪히면 감점
  3. 속도: 모터 힘이 0이 되는 속도 6 → 4 rad/s, 관절이 2.4 rad/s(137°/s, 예전의 40%) 넘으면 크게 감점
     걷기(W1~W8 → S_W*)는 명령 속도도 예전의 40%
     실물 프로그램도 모터 속도 제한(Profile Velocity)을 같은 값으로 건다
  4. 부드럽게: 급한 명령 변화 감점 5배, 관절 끝 가까이 가면 감점 5배
"""

import math
from dataclasses import dataclass, fields

import mujoco
import torch

from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp

from .ostrich_robot import BASE_HEIGHT, FINAL_POSE, LEG_JOINTS, get_spec
from .v4_env_cfg import ostrich_v4_getup_env_cfg, ostrich_v4_hard_env_cfg

D = math.radians
# 실측(좌우 중 좁은 쪽) − 5°. 비틀기는 일어서기에 ±25° 면 충분
REAL_RANGE = {
  "hip_yaw": (D(-25), D(25)),
  "hip_roll": (D(-27.4), D(18.4)),
  "hip_pitch": (D(-82.0), D(48.0)),
  "knee_pitch": (D(-29.2), D(115.0)),
  "ankle_pitch": (D(-55.1), D(89.9)),
}
VEL_SAFE = 2.4          # rad/s (예전 최고 6 rad/s 의 40%), 넘으면 감점. 실물 Profile Velocity 도 이 값
VEL_GETUP = 5.2        # rad/s 일어서기(GetUp·Hard)만: 실물 100% 로그에서 잰 최고 속도(약 300°/s)
WALK_K = 0.4            # 걷기 명령 속도(앞뒤·옆·회전)도 예전의 40%
FOOT = {"R": "R_foot_1_1", "L": "L_foot_2_1"}


def get_safe_spec() -> mujoco.MjSpec:
  spec = get_spec(full_collision=True, wide_range=True, leg_self_collision=True)
  for j in spec.joints:
    if j.name in LEG_JOINTS:
      j.range = REAL_RANGE[j.name.split("_", 1)[1]]
  # 몸통(판·팔): 바닥 + 두 다리와 부딪힘
  for g in spec.body("base_link").geoms:
    if g.contype or g.conaffinity:
      g.contype, g.conaffinity = 8, 1 | 2 | 4
  for s in "RL":   # 0° 자세에서 이미 겹쳐 있는 쌍은 제외 (실물에선 붙어 있는 부품)
    spec.add_exclude(bodyname1="base_link", bodyname2=f"{s}_Hippitch2Hiproll_1_1")
  # 같은 다리 안: 발 ↔ 허벅지·엉덩이, 정강이 ↔ 엉덩이
  geoms = {b.name: [g.name for g in b.geoms if g.contype or g.conaffinity] for b in spec.bodies}
  for s in "RL":
    hip, thigh, shin = f"{s}_Hippitch2Hiproll_1_1", f"{s}_Knee2Hippitch_1_1", f"{s}_Anklepitch2Knee_1_1"
    for a, b in ((FOOT[s], hip), (FOOT[s], thigh), (shin, hip)):
      for ga in geoms[a]:
        for gb in geoms[b]:
          spec.add_pair(geomname1=ga, geomname2=gb, condim=3)
  return spec


def _xl430(vmax: float) -> DcMotorActuatorCfg:
  return DcMotorActuatorCfg(
    target_names_expr=LEG_JOINTS, stiffness=5.0, damping=0.25, effort_limit=1.4, saturation_effort=1.4,
    velocity_limit=vmax, armature=0.003, delay_min_lag=0, delay_max_lag=6,
  )


XL430_SAFE = _xl430(4.0)      # 걷기: 느리게
XL430_REAL = _xl430(6.0)      # 일어서기: 실물 XL430 무부하 최고 속도 그대로


def get_safe_robot_cfg(act: DcMotorActuatorCfg = XL430_SAFE) -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, BASE_HEIGHT + 0.002), joint_pos={".*": 0.0, **FINAL_POSE}, joint_vel={".*": 0.0},
    ),
    spec_fn=get_safe_spec,
    articulation=EntityArticulationInfoCfg(actuators=(act,), soft_joint_pos_limit_factor=0.9),
  )


def joint_overspeed(env, limit: float = VEL_SAFE) -> torch.Tensor:
  """관절 속도가 limit 를 넘은 만큼의 제곱 합 (안 넘으면 0)."""
  v = env.scene["robot"].data.joint_vel
  return torch.sum(torch.square(torch.clamp(v.abs() - limit, min=0.0)), dim=1)


def _safe(cfg, getup=True):
  cfg.scene.entities = {"robot": get_safe_robot_cfg(XL430_REAL if getup else XL430_SAFE)}
  cfg.sim.njmax = 800
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
      fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
    ),
  )
  # 떨어뜨릴 때 관절 무작위 범위도 실물 범위 안에서 (범위 밖은 자동으로 잘림)
  if getup:
    cfg.events["reset_robot_joints"].params["position_range"] = (-1.0, 1.0)
  # 집게 팔(0.35 kg) 자세에 따른 무게중심 쏠림: 팔 모델 계산으로 전체 무게중심이
  # x −19~+10, y ±23, z −25~+18 mm 움직임 → 그 70% 정도를 몸통(0.76 kg) 무게중심 이동으로 흉내
  # (몸통 이동 = 전체 이동 × 1.626/0.757 ≈ 2.15배)
  cfg.events["base_com"].params["ranges"] = {0: (-0.032, 0.017), 1: (-0.032, 0.032), 2: (-0.032, 0.032)}
  r = cfg.rewards
  r["action_rate_l2"].weight = -0.1         # 5배: 명령이 급하게 바뀌지 않게
  r["dof_pos_limits"].weight = -10.0         # 5배: 관절 끝에 가지 않게
  r["overspeed"] = RewardTermCfg(
    func=joint_overspeed, weight=-1.0, params={"limit": VEL_GETUP if getup else VEL_SAFE}
  )
  r["joint_vel"] = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.002)
  r["self_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision", "force_threshold": 2.0}
  )
  return cfg


def ostrich_safe_getup_env_cfg(play: bool = False):
  return _safe(ostrich_v4_getup_env_cfg(play=play))


def ostrich_safe_hard_env_cfg(play: bool = False):
  return _safe(ostrich_v4_hard_env_cfg(play=play))


# ---------- 걷기도 안전하게 (S_W1 ~ S_W8): 위 설정 + 명령 속도 40% ----------
_SLOW = {}


def _slow_cls(base):
  """명령을 새로 뽑을 때마다 속도에 speed_k 를 곱하는 명령 클래스 (어떤 명령 종류든)."""
  if base not in _SLOW:
    @dataclass(kw_only=True)
    class Slow(base):
      speed_k: float = 1.0

      def build(self, env):
        obj = base.build(self, env)
        f, k = obj._resample_command, self.speed_k

        def g(env_ids):
          f(env_ids)
          obj.vel_command_b[env_ids] *= k
        obj._resample_command = g
        return obj
    Slow.__name__ = Slow.__qualname__ = "Slow" + base.__name__
    _SLOW[base] = Slow
  return _SLOW[base]


def slow_walk(cfg, k: float = WALK_K):
  from .goal_command import GoalVelocityCommandCfg
  c = cfg.commands["twist"]
  rg = c.ranges
  rg.lin_vel_x = (rg.lin_vel_x[0] * k, rg.lin_vel_x[1] * k)
  rg.lin_vel_y = (rg.lin_vel_y[0] * k, rg.lin_vel_y[1] * k)
  rg.ang_vel_z = (rg.ang_vel_z[0] * k, rg.ang_vel_z[1] * k)
  if isinstance(c, GoalVelocityCommandCfg):   # 목표 지점 찾아가기: 속도를 매 순간 계산
    c.speed_range = (c.speed_range[0] * k, c.speed_range[1] * k)
    c.max_side = c.max_side * k
  else:
    S = _slow_cls(type(c))
    cfg.commands["twist"] = S(**{f.name: getattr(c, f.name) for f in fields(c)}, speed_k=k)
  return cfg


def safe_walk(fn):
  return lambda play=False: slow_walk(_safe(fn(play=play), getup=False))
