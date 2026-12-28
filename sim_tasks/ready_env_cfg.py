"""ShiftOstrich '보행 준비' 학습 = 일어나기 + 확정 자세 + 중심 잡기.

일어나기 학습(getup_v1) 결과에 이어서 학습한다.
추가된 것: 3~6초마다 밀기 (넘어지면 다시 일어나는 것까지 연습),
          몸통+팔 무게 ±15%, 모터 세기 0.7~1.5배 (실물 차이 대비), 에피소드 15초.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.velocity import mdp

from .getup_env_cfg import ostrich_getup_env_cfg
from .ostrich_robot import ARTICULATION_DC_DELAY, get_getup_robot_cfg
from .realism import add_motor_realism


def ostrich_ready_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = ostrich_getup_env_cfg(play=play)
  cfg.episode_length_s = 15.0 if not play else int(1e9)
  cfg.events["push_robot"] = EventTermCfg(
    func=mdp.push_by_setting_velocity,
    mode="interval",
    interval_range_s=(3.0, 6.0),
    params={
      "velocity_range": {
        "x": (-0.4, 0.4),
        "y": (-0.4, 0.4),
        "roll": (-0.4, 0.4),
        "pitch": (-0.4, 0.4),
        "yaw": (-0.4, 0.4),
      }
    },
  )
  # 40% 는 서서 시작 (중심 잡기 위주), 60% 는 넘어진 상태에서 시작
  cfg.events["reset_robot_joints"].params["position_range"] = (-1.5, 1.5)
  # 실물 모터 조건 (통신 지연 + 마찰 + 관성 + 전압 저하)
  robot = get_getup_robot_cfg()
  robot.articulation = ARTICULATION_DC_DELAY
  cfg.scene.entities = {"robot": robot}
  return add_motor_realism(cfg)
