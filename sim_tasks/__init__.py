from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import ostrich_stand_env_cfg
from .rl_cfg import ostrich_stand_ppo_cfg

register_mjlab_task(
  task_id="Ostrich-Stand",
  env_cfg=ostrich_stand_env_cfg(),
  play_env_cfg=ostrich_stand_env_cfg(play=True),
  rl_cfg=ostrich_stand_ppo_cfg(),
)

from .getup_env_cfg import ostrich_getup_env_cfg
from .getup_rl_cfg import ostrich_getup_ppo_cfg

register_mjlab_task(
  task_id="Ostrich-GetUp",
  env_cfg=ostrich_getup_env_cfg(),
  play_env_cfg=ostrich_getup_env_cfg(play=True),
  rl_cfg=ostrich_getup_ppo_cfg(),
)

from .ready_env_cfg import ostrich_ready_env_cfg

register_mjlab_task(
  task_id="Ostrich-Ready",
  env_cfg=ostrich_ready_env_cfg(),
  play_env_cfg=ostrich_ready_env_cfg(play=True),
  rl_cfg=ostrich_getup_ppo_cfg(),   # 같은 실험 폴더(ostrich_getup) → getup_v1 에서 이어서
)

from .hard_env_cfg import ostrich_hard_env_cfg

register_mjlab_task(
  task_id="Ostrich-Ready-Hard",
  env_cfg=ostrich_hard_env_cfg(),
  play_env_cfg=ostrich_hard_env_cfg(play=True),
  rl_cfg=ostrich_getup_ppo_cfg(),   # 같은 실험 폴더(ostrich_getup_v2) → ready_v2 에서 이어서
)

from .getup_rl_cfg import ostrich_v4_ppo_cfg
from .v4_env_cfg import ostrich_v4_getup_env_cfg, ostrich_v4_hard_env_cfg

register_mjlab_task(
  task_id="Ostrich-V4-GetUp",
  env_cfg=ostrich_v4_getup_env_cfg(),
  play_env_cfg=ostrich_v4_getup_env_cfg(play=True),
  rl_cfg=ostrich_v4_ppo_cfg(),
)
register_mjlab_task(
  task_id="Ostrich-V4-Hard",
  env_cfg=ostrich_v4_hard_env_cfg(),
  play_env_cfg=ostrich_v4_hard_env_cfg(play=True),
  rl_cfg=ostrich_v4_ppo_cfg(),
)

# 신경망 크기 × 활성화 함수 비교 실험 (v4 일어나기, 짧게)
import copy as _copy

for _w in (64, 128, 256):
  for _act in ("elu", "gelu", "swish"):   # swish = SiLU
    _rl = ostrich_v4_ppo_cfg()
    _rl.experiment_name = "ostrich_v4_sweep"
    _rl.actor.hidden_dims = (_w, _w, _w)
    _rl.critic.hidden_dims = (_w, _w, _w)
    _rl.actor.activation = _act
    _rl.critic.activation = _act
    register_mjlab_task(
      task_id=f"Ostrich-V4-GetUp-{_w}-{_act}",
      env_cfg=ostrich_v4_getup_env_cfg(),
      play_env_cfg=ostrich_v4_getup_env_cfg(play=True),
      rl_cfg=_rl,
    )
    # 본 학습용 (실험 폴더 ostrich_v4): 일어나기 → 센 밀기
    _rl2 = _copy.deepcopy(_rl)
    _rl2.experiment_name = "ostrich_v4"
    register_mjlab_task(
      task_id=f"Ostrich-V4-GetUpFull-{_w}-{_act}",
      env_cfg=ostrich_v4_getup_env_cfg(),
      play_env_cfg=ostrich_v4_getup_env_cfg(play=True),
      rl_cfg=_rl2,
    )
    register_mjlab_task(
      task_id=f"Ostrich-V4-Hard-{_w}-{_act}",
      env_cfg=ostrich_v4_hard_env_cfg(),
      play_env_cfg=ostrich_v4_hard_env_cfg(play=True),
      rl_cfg=_copy.deepcopy(_rl2),
    )

# ── 보행 ──
from .walk_env_cfg import ostrich_walk_flat_env_cfg
from .rl_cfg import ostrich_stand_ppo_cfg as _base_ppo


def _walk_ppo(max_it=6000):
  c = _base_ppo()
  c.experiment_name = "ostrich_walk"
  c.max_iterations = max_it
  c.actor.hidden_dims = (128, 128, 128)
  c.critic.hidden_dims = (128, 128, 128)
  c.actor.distribution_cfg["init_std"] = 0.5
  c.algorithm.entropy_coef = 0.005
  return c


register_mjlab_task(
  task_id="Ostrich-Walk-Flat",
  env_cfg=ostrich_walk_flat_env_cfg(),
  play_env_cfg=ostrich_walk_flat_env_cfg(play=True),
  rl_cfg=_walk_ppo(),
)

from .terrain_walk_env_cfg import ostrich_walk_speed_env_cfg, ostrich_walk_terrain_env_cfg

register_mjlab_task(
  task_id="Ostrich-Walk-Speed",
  env_cfg=ostrich_walk_speed_env_cfg(),
  play_env_cfg=ostrich_walk_speed_env_cfg(play=True),
  rl_cfg=_walk_ppo(),
)
register_mjlab_task(
  task_id="Ostrich-Walk-Terrain",
  env_cfg=ostrich_walk_terrain_env_cfg(),
  play_env_cfg=ostrich_walk_terrain_env_cfg(play=True),
  rl_cfg=_walk_ppo(),
)

from .nav_env_cfg import ostrich_nav_all_env_cfg, ostrich_nav_bump_env_cfg, ostrich_nav_efficient_env_cfg

for _tid, _fn in (("Ostrich-Nav-Bump", ostrich_nav_bump_env_cfg), ("Ostrich-Nav-All", ostrich_nav_all_env_cfg),
                  ("Ostrich-Nav-Efficient", ostrich_nav_efficient_env_cfg)):
  register_mjlab_task(task_id=_tid, env_cfg=_fn(), play_env_cfg=_fn(play=True), rl_cfg=_walk_ppo())

from .front_env_cfg import ostrich_walk_front_env_cfg

register_mjlab_task(
  task_id="Ostrich-Walk-Front",
  env_cfg=ostrich_walk_front_env_cfg(),
  play_env_cfg=ostrich_walk_front_env_cfg(play=True),
  rl_cfg=_walk_ppo(),
)

from .fast_env_cfg import ostrich_walk_fast_env_cfg

register_mjlab_task(
  task_id="Ostrich-Walk-Fast",
  env_cfg=ostrich_walk_fast_env_cfg(),
  play_env_cfg=ostrich_walk_fast_env_cfg(play=True),
  rl_cfg=_walk_ppo(),
)

# ── 팔 쓰기 (W9·W10) ──
from .arm_env_cfg import ostrich_arm_bump_env_cfg, ostrich_arm_hard_env_cfg

register_mjlab_task(task_id="Ostrich-Arm-Hard", env_cfg=ostrich_arm_hard_env_cfg(),
                    play_env_cfg=ostrich_arm_hard_env_cfg(play=True), rl_cfg=_copy.deepcopy(_rl2))
register_mjlab_task(task_id="Ostrich-Arm-Bump", env_cfg=ostrich_arm_bump_env_cfg(),
                    play_env_cfg=ostrich_arm_bump_env_cfg(play=True), rl_cfg=_walk_ppo())

# 안전 일어나기 (2026-12-28): 실측 관절 범위 + 몸통 충돌 + 속도 제한, 처음부터
from .safe_env_cfg import ostrich_safe_getup_env_cfg, ostrich_safe_hard_env_cfg


def _safe_ppo():
  c = ostrich_v4_ppo_cfg()
  c.experiment_name = "ostrich_safe"
  c.actor.hidden_dims = c.critic.hidden_dims = (128, 128, 128)   # v4_hard·걷기와 같은 크기 (걷기로 이어 붙이기)
  c.actor.activation = c.critic.activation = "elu"
  return c


register_mjlab_task(task_id="Ostrich-Safe-GetUp", env_cfg=ostrich_safe_getup_env_cfg(),
                    play_env_cfg=ostrich_safe_getup_env_cfg(play=True), rl_cfg=_safe_ppo())
register_mjlab_task(task_id="Ostrich-Safe-Hard", env_cfg=ostrich_safe_hard_env_cfg(),
                    play_env_cfg=ostrich_safe_hard_env_cfg(play=True), rl_cfg=_safe_ppo())

# 안전 걷기 (S_W*): 예전 W 단계와 같은 과제 + 실측 관절 범위·몸통 충돌·속도 40%·집게 무게중심
from .safe_env_cfg import safe_walk

for _tid, _fn in (("Walk-Flat", ostrich_walk_flat_env_cfg), ("Walk-Speed", ostrich_walk_speed_env_cfg),
                  ("Walk-Terrain", ostrich_walk_terrain_env_cfg), ("Nav-Bump", ostrich_nav_bump_env_cfg),
                  ("Nav-All", ostrich_nav_all_env_cfg), ("Nav-Efficient", ostrich_nav_efficient_env_cfg),
                  ("Walk-Front", ostrich_walk_front_env_cfg), ("Walk-Fast", ostrich_walk_fast_env_cfg)):
  _sf = safe_walk(_fn)
  register_mjlab_task(task_id=f"Ostrich-Safe-{_tid}", env_cfg=_sf(), play_env_cfg=_sf(play=True), rl_cfg=_walk_ppo())
