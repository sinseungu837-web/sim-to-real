"""ShiftOstrich 보행 학습 W1: 평지에서 명령한 속도·방향으로 걷기.

최종 서기 모델(v4_hard)에서 이어서 학습 → 한 신경망이 일어서기·서 있기·걷기를 다 한다.
  - 명령 0 = 확정 자세로 서 있기, 넘어지면 스스로 일어나기 (기존 능력 유지)
  - 실물 모터 조건(속도 한계, 지연 0~30 ms, 마찰, 관성, 전압 저하), 다리끼리 부딪힘 그대로
  - 관찰값 = v4 와 같고 끝에 '명령(앞뒤, 옆, 회전 속도)' 3개만 추가 (실물: 노트북이 넣어 줌)
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from . import walk_mdp
from .env_cfg import SOLE_SITES
from .getup_env_cfg import STAND_H
from .v4_env_cfg import ostrich_v4_hard_env_cfg

CMD_T = 0.03  # 이보다 작은 명령 = '서 있기'


def ostrich_walk_flat_env_cfg(play: bool = False, vx=(-0.15, 0.3), vy=(-0.1, 0.1), wz=(-0.6, 0.6)) -> ManagerBasedRlEnvCfg:
  cfg = ostrich_v4_hard_env_cfg(play=play)
  cfg.episode_length_s = 20.0 if not play else int(1e9)

  # 시작: 서 있는 상태 (넘어지는 연습은 밀기로 자연스럽게)
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.003), "yaw": (-3.14, 3.14),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.1, 0.1)

  # 명령: 앞뒤·옆·회전 속도 (15% 는 서 있기)
  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.rel_standing_envs = 0.15
  cmd.rel_heading_envs = 0.3
  cmd.rel_forward_envs = 0.3
  cmd.heading_command = True
  cmd.resampling_time_range = (3.0, 8.0)
  cmd.ranges = UniformVelocityCommandCfg.Ranges(lin_vel_x=vx, lin_vel_y=vy, ang_vel_z=wz, heading=(-3.14, 3.14))
  cmd.debug_vis = play

  # 관찰: 맨 끝에 명령 추가 (서기 모델 가중치 그대로 이어 쓰기 위해 끝에 붙임)
  cfg.observations["actor"].terms["command"] = ObservationTermCfg(
    func=mdp.generated_commands, params={"command_name": "twist"})
  cfg.observations["critic"].terms["command"] = ObservationTermCfg(
    func=mdp.generated_commands, params={"command_name": "twist"})

  # 보상
  r = cfg.rewards
  r.pop("still", None)
  r["pose"] = RewardTermCfg(func=walk_mdp.pose_walk, weight=1.0,
                            params={"std_stand": 0.3, "std_walk": 0.8, "cmd_threshold": CMD_T, "target": STAND_H})
  r["still"] = RewardTermCfg(func=walk_mdp.still_when_standing_cmd, weight=-0.01,
                             params={"cmd_threshold": CMD_T, "target": STAND_H})
  r["track_lin"] = RewardTermCfg(func=walk_mdp.track_lin_vel_up, weight=6.0, params={"std": 0.1, "target": STAND_H})
  r["track_ang"] = RewardTermCfg(func=walk_mdp.track_ang_vel_up, weight=2.0, params={"std": 0.3, "target": STAND_H})
  r["single_stance"] = RewardTermCfg(func=walk_mdp.single_stance, weight=2.0,
                                     params={"sensor_name": "feet_ground_contact", "t_min": 0.08, "t_max": 0.4,
                                             "cmd_threshold": CMD_T, "target": STAND_H})
  r["foot_slip"] = RewardTermCfg(func=mdp.feet_slip, weight=-0.1,
                                 params={"sensor_name": "feet_ground_contact", "command_name": "twist",
                                         "command_threshold": CMD_T,
                                         "asset_cfg": SceneEntityCfg("robot", site_names=SOLE_SITES)})
  return cfg
