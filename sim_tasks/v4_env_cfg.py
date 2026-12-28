"""ShiftOstrich v4: 다리가 꼬이고 엉켜도 발바닥으로 바닥을 찾아 빨리 일어나고, 밀려도 중심 잡기.

v3 와 다른 점
  - 두 다리끼리 부딪침 (실제처럼 꼬일 수 있음)
  - 정책 입력에 '모터 부하'(바닥을 밟았는지 느끼는 감각) 추가. 실물: Present Load
  - 아직 못 일어난 매 순간 감점 → 빨리 일어나기
단계: v4_getup (밀기 없음) → v4_hard (센 밀기, 32768대) 로 이어서 학습
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import getup_mdp
from .getup_env_cfg import STAND_H, ostrich_getup_env_cfg
from .hard_env_cfg import ostrich_hard_env_cfg
from .ostrich_robot import get_v4_robot_cfg


def _v4(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  cfg.scene.entities = {"robot": get_v4_robot_cfg()}
  load = ObservationTermCfg(func=getup_mdp.motor_load, noise=Unoise(n_min=-0.05, n_max=0.05))
  cfg.observations["actor"].terms["motor_load"] = load
  cfg.observations["critic"].terms["motor_load"] = ObservationTermCfg(func=getup_mdp.motor_load)
  # 실물 모터 조건: 기어 마찰·뻑뻑함, 회전 관성, 배터리 전압 저하(최대 힘 80~100%)
  legs = SceneEntityCfg("robot", joint_names=(".*_hip_.*", ".*_knee_.*", ".*_ankle_.*"))
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup", func=dr.joint_friction, params={"asset_cfg": legs, "ranges": (0.0, 0.15), "operation": "abs"}
  )
  cfg.events["joint_armature"] = EventTermCfg(
    mode="startup", func=dr.joint_armature, params={"asset_cfg": legs, "ranges": (0.002, 0.006), "operation": "abs"}
  )
  cfg.events["battery_sag"] = EventTermCfg(
    mode="startup",
    func=dr.effort_limits,
    params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "effort_limit_range": (0.8, 1.0)},
  )
  cfg.rewards["not_up"] = RewardTermCfg(
    func=getup_mdp.not_up, weight=-1.0, params={"target": STAND_H}
  )
  return cfg


def ostrich_v4_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _v4(ostrich_getup_env_cfg(play=play))


def ostrich_v4_hard_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _v4(ostrich_hard_env_cfg(play=play))
