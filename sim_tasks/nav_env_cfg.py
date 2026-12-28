"""ShiftOstrich 보행 W2(부딪히면 느끼고 피해서 목표 가기), W4(종합), W6(에너지·속도 절충).

눈(라이다) 없음: 장애물에 부딪히면 모터 부하·기울기로 느끼고, 옆으로 돌아가거나 물러나서 목표로.
넘어지면 스스로 일어나서 다시 간다. 낮은 턱은 넘고, 높은 장애물은 돌아간다.
신경망 입력은 걷기와 같음: '목표 쪽 원하는 속도' (속도 크기는 사람이 정함).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import flat
import mjlab.terrains as tg

from . import walk_mdp
from .getup_env_cfg import STAND_H
from .goal_command import GoalVelocityCommandCfg
from .terrain_walk_env_cfg import OSTRICH_TERRAIN, _energy
from .walk_env_cfg import ostrich_walk_flat_env_cfg


def _boxes(prop, h, n):
  return tg.BoxRandomSpreadTerrainCfg(proportion=prop, num_boxes=n, box_width_range=(0.08, 0.5),
                                      box_length_range=(0.1, 1.0), box_height_range=h,
                                      platform_width=0.6, border_width=0.3)


OBSTACLE_TERRAIN = TerrainGeneratorCfg(
  size=(4.0, 4.0), border_width=3.0, num_rows=6, num_cols=6, curriculum=False,
  sub_terrains={
    "flat": flat(proportion=0.1),
    "low_bumps": _boxes(0.25, (0.005, 0.04), 20),     # 넘어갈 수 있는 턱
    "tall_walls": _boxes(0.35, (0.15, 0.4), 14),      # 돌아가야 하는 장애물
    "mixed": _boxes(0.30, (0.005, 0.4), 18),
  },
  add_lights=True,
)

COMBINED_TERRAIN = TerrainGeneratorCfg(
  size=(4.0, 4.0), border_width=3.0, num_rows=8, num_cols=10, curriculum=False,
  sub_terrains={**{k: v for k, v in OSTRICH_TERRAIN.sub_terrains.items()},
                "low_bumps": _boxes(0.1, (0.005, 0.04), 20),
                "tall_walls": _boxes(0.15, (0.15, 0.4), 14),
                "mixed": _boxes(0.15, (0.005, 0.4), 18)},
  add_lights=True,
)


def _nav(cfg, terrain, speed=(0.05, 0.4), wz=(-1.0, 1.0)):
  old = cfg.commands["twist"]
  cfg.commands["twist"] = GoalVelocityCommandCfg(
    entity_name="robot", resampling_time_range=(12.0, 20.0), rel_standing_envs=0.1,
    heading_command=False, rel_heading_envs=0.0, debug_vis=old.debug_vis,
    ranges=type(old.ranges)(lin_vel_x=(-speed[1], speed[1]), lin_vel_y=(-0.15, 0.15), ang_vel_z=wz),
    goal_dist_range=(1.0, 3.0), speed_range=speed)
  cfg.terrain_rel_height = True
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = terrain
  cfg.sim.njmax = 1500
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(func=mdp.out_of_terrain_bounds, time_out=True)
  cfg.curriculum = {}
  r = cfg.rewards
  r["track_lin"].weight = 1.0
  r["track_lin"].params["std"] = 0.15
  r["track_ang"].weight = 1.0
  r["progress"] = RewardTermCfg(func=walk_mdp.goal_progress, weight=4.0, params={"target": STAND_H})
  r["reach"] = RewardTermCfg(func=walk_mdp.goal_reached, weight=10.0)
  return cfg


def ostrich_nav_bump_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _nav(ostrich_walk_flat_env_cfg(play=play), OBSTACLE_TERRAIN)
  _energy(cfg, -0.01)
  cfg.episode_length_s = 30.0 if not play else int(1e9)
  return cfg


def ostrich_nav_all_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _nav(ostrich_walk_flat_env_cfg(play=play), COMBINED_TERRAIN, speed=(0.03, 0.6), wz=(-1.2, 1.2))
  _energy(cfg, -0.01)
  cfg.episode_length_s = 30.0 if not play else int(1e9)
  return cfg


def ostrich_nav_efficient_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """W6: W4 와 같은 환경에서 에너지 벌점을 키움 → 정한 속도를 지키되 가장 적은 에너지로."""
  cfg = ostrich_nav_all_env_cfg(play=play)
  _energy(cfg, -0.04)
  cfg.rewards["action_rate_l2"].weight = -0.04
  return cfg
