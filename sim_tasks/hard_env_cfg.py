"""ShiftOstrich '보행 준비 - 강화' 학습 (ready_v2 결과에서 이어서).

더 센 밀기(몸통 속도 ±0.6 m/s, 기울기 ±0.6 rad/s)를 더 자주(2~5초) + 경사 ±5° 의 바닥 기울임 효과(중력 방향 흔들기 대신
무게중심 위치 ±1.5cm 랜덤). 발목(5·11번)으로 바닥을 찾아 발바닥을 붙이고, 넘어지면 다시 일어나 중심 잡기.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .ready_env_cfg import ostrich_ready_env_cfg


def ostrich_hard_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = ostrich_ready_env_cfg(play=play)
  push = cfg.events["push_robot"]
  push.interval_range_s = (2.0, 5.0)
  push.params["velocity_range"] = {
    "x": (-0.6, 0.6),
    "y": (-0.6, 0.6),
    "roll": (-0.6, 0.6),
    "pitch": (-0.6, 0.6),
    "yaw": (-0.6, 0.6),
  }
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.015, 0.015),
    1: (-0.015, 0.015),
    2: (-0.015, 0.015),
  }
  return cfg
