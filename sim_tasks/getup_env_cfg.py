"""ShiftOstrich '일어나기' 학습 설정.

시작: 70% 는 공중에서 아무렇게나 떨어뜨려(관절 무작위, 몸 기울기 무작위) 주저앉거나 넘어진 상태,
      30% 는 확정 자세 근처에서 서 있는 상태 (서 있는 법도 잊지 않게).
목표: 어떤 상태에서든 확정 자세(무릎 10°)로 일어나서 가만히 서 있기.
집게(팔)는 모델에서 등 쪽을 향한 채 완전히 고정.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp

from . import getup_mdp
from .env_cfg import ostrich_stand_env_cfg
from .ostrich_robot import ARTICULATION_DC_DELAY, get_getup_robot_cfg
from .realism import add_motor_realism

STAND_H = 0.24  # 서 있을 때 몸통 점 높이 (m)


def ostrich_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = ostrich_stand_env_cfg(play=play)
  _robot = get_getup_robot_cfg()
  _robot.articulation = ARTICULATION_DC_DELAY  # 실물: 통신 지연 0~30 ms
  cfg.scene.entities = {"robot": _robot}
  cfg.sim.njmax = 600
  cfg.sim.nconmax = None
  cfg.episode_length_s = 8.0 if not play else int(1e9)

  # 일어나려면 크게 움직여야 함
  cfg.actions["joint_pos"].scale = 1.0

  # 시작 상태: 떨어뜨리기
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.1, 0.1),
    "y": (-0.1, 0.1),
    "z": (0.03, 0.15),
    "roll": (-1.6, 1.6),
    "pitch": (-1.6, 1.6),
    "yaw": (-3.14, 3.14),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-1.5, 1.5)
  cfg.events.pop("push_robot", None)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  # 보상: 높이·똑바로 → 다 일어나면 확정 자세 + 가만히
  r = cfg.rewards
  for k in list(r):
    if k not in ("action_rate_l2", "dof_pos_limits", "motor_load", "body_ang_vel"):
      r.pop(k)
  r["height"] = RewardTermCfg(
    func=getup_mdp.height_reward, weight=3.0, params={"target": STAND_H}
  )
  r["upright"] = RewardTermCfg(func=getup_mdp.upright_cos, weight=1.0)
  r["pose"] = RewardTermCfg(
    func=getup_mdp.standing_pose, weight=3.0, params={"std": 0.3, "target": STAND_H}
  )
  r["still"] = RewardTermCfg(
    func=getup_mdp.still_when_up, weight=-0.01, params={"target": STAND_H}
  )
  r["action_rate_l2"].weight = -0.02
  r["motor_load"].weight = -0.05
  r["body_ang_vel"].weight = -0.01
  r["dof_pos_limits"].weight = -2.0

  # 넘어져도 끝나지 않음 (일어나는 연습)
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }
  return add_motor_realism(cfg)  # 실물: 마찰·관성·전압 저하
