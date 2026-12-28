"""실물 모터 조건 (모든 본 학습에 공통으로 넣음).

- 모터 속도 한계: 빨리 돌수록 힘이 줄어듦 (1.4 N·m → 6 rad/s 에서 0)  ← ostrich_robot.XL430_DC*
- 통신 지연 0~30 ms (노트북 50 Hz + USB)                                ← XL430_DC_DELAY
- 기어 마찰 0~0.15 N·m, 회전 관성 0.002~0.006, 배터리 전압 저하(힘 80~100%)
- (기존) 모터 세기 0.7~1.5배, 몸통+팔 무게 ±15%, 무게중심 ±1~1.5 cm, 바닥 마찰 0.3~1.2, 센서 잡음·영점 오차
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg


def add_motor_realism(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  legs = SceneEntityCfg("robot", joint_names=(".*_hip_.*", ".*_knee_.*", ".*_ankle_.*"))
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup", func=dr.joint_friction,
    params={"asset_cfg": legs, "ranges": (0.0, 0.15), "operation": "abs"},
  )
  cfg.events["joint_armature"] = EventTermCfg(
    mode="startup", func=dr.joint_armature,
    params={"asset_cfg": legs, "ranges": (0.002, 0.006), "operation": "abs"},
  )
  cfg.events["battery_sag"] = EventTermCfg(
    mode="startup", func=dr.effort_limits,
    params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "effort_limit_range": (0.8, 1.0)},
  )
  return cfg
