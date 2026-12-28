"""ShiftOstrich 로봇 설정 (팔 고정, 바퀴 고정, 다리 10개 모터).

모델: ~/ostrich_rl/ostrich_sim/shift_ostrich_armfixed.xml (팔·바퀴 무게 포함, 1.63 kg)
모터: Dynamixel XL430 (최대 1.4 N·m). 실물 P 게인 640 ≈ 5 N·m/rad 로 근사.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

XML = Path.home() / "ostrich_rl" / "ostrich_sim" / "shift_ostrich_armfixed.xml"
FEET = ("R_foot_1_1", "L_foot_2_1")
LEG_JOINTS = tuple(
  f"{s}_{j}"
  for s in "RL"
  for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_pitch")
)
FOOT_GEOMS = ("R_foot_collision", "L_foot_collision")

# 발바닥 가운데 (발 링크 좌표, pose_math.sole_points 로 구한 값)
SOLE_SITE = {"R_foot_1_1": (-0.0015, 0.019, -0.0323), "L_foot_2_1": (-0.0015, -0.019, -0.0323)}
# 관절 한계(rad): 실물 보호용. 앞뒤 관절 ±70°, 좌우·비틀기 ±25°
JOINT_RANGE = {"pitch": 1.22, "roll": 0.44, "yaw": 0.44}
BASE_HEIGHT = 0.0225
# 일어나기 학습용 넓은 범위(rad): 실물이 주저앉을 때 무릎이 133° 까지 접힘
WIDE_RANGE = {"hip_pitch": (-2.4, 1.2), "knee_pitch": (-0.3, 2.6), "ankle_pitch": (-1.5, 1.5)}
# 확정 자세 (push_test 1등): 무릎 10°, 엉덩이 -8.9°, 발목 -1.1°
FINAL_POSE = {".*_hip_pitch": -0.1553, ".*_knee_pitch": 0.1745, ".*_ankle_pitch": -0.0192}  # 일자 자세에서 바닥 → 몸통 원점 (발바닥 최저점 21.8 mm)


def get_spec(
  full_collision: bool = False, wide_range: bool = False, leg_self_collision: bool = False
) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XML))
  spec.compiler.balanceinertia = True
  for body in spec.bodies:
    geoms = [g for g in body.geoms if g.contype != 0 or g.conaffinity != 0]
    for k, g in enumerate(geoms):
      if body.name in FEET:  # 발바닥만 바닥과 닿음
        g.name = "R_foot_collision" if body.name == FEET[0] else "L_foot_collision"
        g.condim = 3
        g.priority = 1
        g.friction[0] = 0.8
        g.contype, g.conaffinity = 0, 1
        if leg_self_collision:
          g.contype, g.conaffinity = (2, 1 | 4) if body.name == FEET[0] else (4, 1 | 2)
      elif body.name == "base_link":  # 몸통: 넘어질 때만 닿음
        g.name = f"base_collision{k}"
        g.contype, g.conaffinity = 0, 1
        g.condim = 1
      elif full_collision:  # 일어나기 학습: 다리·바퀴도 바닥에 닿음
        g.name = f"{body.name}_collision{k}"
        g.contype, g.conaffinity = 0, 1
        g.condim = 3
        if leg_self_collision:  # 왼다리 ↔ 오른다리 끼리도 부딪침 (같은 다리끼리·몸통과는 안 부딪침)
          right = body.name.startswith("R_")
          g.contype, g.conaffinity = (2, 1 | 4) if right else (4, 1 | 2)
      else:  # 다리·바퀴 메시: 충돌 끔 (바퀴는 공중에 떠 있음)
        g.contype, g.conaffinity = 0, 0
  for j in spec.joints:
    if j.name in LEG_JOINTS:
      kind = j.name.split("_", 1)[1]
      if wide_range and kind in WIDE_RANGE:
        j.range = WIDE_RANGE[kind]
      else:
        r = JOINT_RANGE[j.name.split("_")[-1]]
        j.range = (-r, r)
      j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
  base = spec.body("base_link")
  base.add_site(name="imu", pos=(0.0, 0.0, 0.2))
  for f in FEET:
    spec.body(f).add_site(name=f + "_sole", pos=SOLE_SITE[f])
  for name, typ in (
    ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
    ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
  ):
    spec.add_sensor(name=name, type=typ, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="base_link",
  )
  return spec


# XL430: 정지 토크 1.4 N·m, 무부하 속도 ~6 rad/s → 역기전력 감쇠 ≈ 0.23
XL430 = BuiltinPositionActuatorCfg(
  target_names_expr=LEG_JOINTS,
  stiffness=5.0,
  damping=0.25,
  effort_limit=1.4,
  armature=0.003,
)
ARTICULATION = EntityArticulationInfoCfg(
  actuators=(XL430,), soft_joint_pos_limit_factor=0.9
)
# 실제 모터처럼: 빨리 돌수록 힘이 줄어듦 (정지 1.4 N·m → 6 rad/s(57 rpm) 에서 0)
XL430_DC = DcMotorActuatorCfg(
  target_names_expr=LEG_JOINTS,
  stiffness=5.0,
  damping=0.25,
  effort_limit=1.4,
  saturation_effort=1.4,
  velocity_limit=6.0,
  armature=0.003,
)
ARTICULATION_DC = EntityArticulationInfoCfg(
  actuators=(XL430_DC,), soft_joint_pos_limit_factor=0.9
)
# v4: 실물 통신 지연까지 (노트북 50 Hz 루프 + USB/다리: 0~30 ms, 물리 스텝 0.005 s × 0~6)
XL430_DC_DELAY = DcMotorActuatorCfg(
  target_names_expr=LEG_JOINTS,
  stiffness=5.0,
  damping=0.25,
  effort_limit=1.4,
  saturation_effort=1.4,
  velocity_limit=6.0,
  armature=0.003,
  delay_min_lag=0,
  delay_max_lag=6,
)
ARTICULATION_DC_DELAY = EntityArticulationInfoCfg(
  actuators=(XL430_DC_DELAY,), soft_joint_pos_limit_factor=0.9
)

# 시작 자세 = 지금 실물 자세 (보정 ①에서 '일자'로 저장한 자세 = 시뮬레이션 0°)


def get_robot_cfg(base_height: float = BASE_HEIGHT) -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, base_height), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
    ),
    spec_fn=get_spec,
    articulation=ARTICULATION,
  )


def get_getup_robot_cfg() -> EntityCfg:
  """일어나기 학습: 몸 전체 충돌 + 넓은 관절 범위 + 기본 자세 = 확정 자세."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, BASE_HEIGHT + 0.002),
      joint_pos={".*": 0.0, **FINAL_POSE},
      joint_vel={".*": 0.0},
    ),
    spec_fn=lambda: get_spec(full_collision=True, wide_range=True),
    articulation=ARTICULATION_DC,
  )


def get_v4_robot_cfg() -> EntityCfg:
  """v4: 일어나기 + 두 다리끼리 충돌 (꼬임 풀기 연습)."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, BASE_HEIGHT + 0.002),
      joint_pos={".*": 0.0, **FINAL_POSE},
      joint_vel={".*": 0.0},
    ),
    spec_fn=lambda: get_spec(full_collision=True, wide_range=True, leg_self_collision=True),
    articulation=ARTICULATION_DC_DELAY,
  )
