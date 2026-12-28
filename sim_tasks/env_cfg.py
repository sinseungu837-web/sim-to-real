"""ShiftOstrich 서 있기 학습 설정.

목표: 지금 실물 자세(일자, 시뮬 0°)에서 시작해서, 밀리거나 무게가 달라져도
      오래 서 있는 법을 배운다. 모터 힘을 적게 쓰는 자세를 좋아하게 한다.
제어: 50 Hz (0.005 s × 4). 관찰값은 실물에서도 얻을 수 있는 것만 쓴다
      (IMU 기울기·회전속도, 모터 각도·속도, 직전 명령).
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .ostrich_robot import FEET, FOOT_GEOMS, get_robot_cfg

SOLE_SITES = tuple(f + "_sole" for f in FEET)


def ostrich_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()
  cfg.scene.entities = {"robot": get_robot_cfg()}
  cfg.scene.extent = 1.0

  # 평평한 바닥
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(
        mode="subtree", pattern=rf"^({FEET[0]}|{FEET[1]})$", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    ),
  )
  cfg.sim.njmax = 200
  cfg.sim.nconmax = None
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64

  # 관찰: 실물에 없는 값(몸 이동속도, 명령, 지형) 빼기
  actor = cfg.observations["actor"].terms
  for k in ("base_lin_vel", "command", "height_scan"):
    actor.pop(k, None)
  critic = cfg.observations["critic"].terms
  for k in ("command", "height_scan", "foot_height"):
    critic.pop(k, None)

  # 행동: 기본 자세(0°)에서 ±0.25 rad 정도까지
  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.scale = 0.25

  # 명령: 항상 '제자리에 서 있기' (속도 0)
  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.heading_command = False
  cmd.rel_standing_envs = 1.0
  cmd.rel_heading_envs = 0.0
  cmd.rel_forward_envs = 0.0
  cmd.ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
  )
  cmd.debug_vis = False

  # 이벤트: 시작 위치, 밀기, 마찰·무게중심·무게 랜덤
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.1, 0.1),
    "y": (-0.1, 0.1),
    "z": (0.0, 0.003),
    "yaw": (-3.14, 3.14),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
  cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.25, 0.25),
    "y": (-0.25, 0.25),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.3, 0.3),
  }
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.01, 0.01),
    1: (-0.01, 0.01),
    2: (-0.01, 0.01),
  }
  cfg.events["base_mass"] = EventTermCfg(  # 몸통+팔 무게 ±15%
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "operation": "scale",
      "ranges": (0.85, 1.15),
    },
  )
  cfg.events["motor_gains"] = EventTermCfg(  # 실물 모터 세기 차이
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
      "kp_range": (0.7, 1.5),
      "kd_range": (0.7, 1.3),
      "operation": "scale",
    },
  )

  # 보상
  r = cfg.rewards
  for k in ("air_time", "foot_clearance", "foot_swing_height"):
    r.pop(k, None)
  r["upright"].params["asset_cfg"].body_names = ("base_link",)
  r["upright"].weight = 2.0
  r["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  r["body_ang_vel"].weight = -0.05
  r["angular_momentum"].weight = -0.02
  r["foot_slip"].params["asset_cfg"].site_names = SOLE_SITES
  r["foot_slip"].params["command_threshold"] = -1.0  # 항상: 발이 미끄러지면 벌점
  # 기본 자세 근처를 좋아하되 넉넉하게(0.3 rad ≈ 17°) → 스스로 편한 자세를 찾을 여지
  for k in ("std_standing", "std_walking", "std_running"):
    r["pose"].params[k] = {".*": 0.3}
  r["pose"].weight = 0.5
  r["alive"] = RewardTermCfg(func=mdp.is_alive, weight=1.0)
  r["fall"] = RewardTermCfg(func=mdp.is_terminated, weight=-50.0)
  r["motor_load"] = RewardTermCfg(  # 모터 힘(N·m)² 합 → 덜 힘든 자세 선호
    func=mdp.joint_torques_l2, weight=-0.5
  )

  # 끝나는 조건: 45° 넘게 기울면 넘어진 것
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(45.0)}
    ),
  }
  cfg.curriculum = {}
  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 0.8
  cfg.episode_length_s = 20.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    # 화면 슬라이더용 (rel_standing_envs=1 이라 명령은 항상 0)
    cmd.ranges = UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.2, 0.2), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-0.2, 0.2)
    )
  return cfg
