"""ShiftOstrich 보행 W5(속도 범위 확장 + 에너지 절약), W3(계단·턱·경사·울퉁불퉁) 설정.

W5: 아주 느린 걸음부터 최고 속도까지 (나중에 사람이 속도를 직접 조절). 같은 속도면 모터 에너지를 적게 쓰는 걸음 선호.
W3: 눈 없이 발 감각(모터 부하)·기울기만으로 계단 오르내리기, 턱, 경사, 울퉁불퉁한 바닥.
    로봇 크기(키 약 25 cm)에 맞춰 줄인 지형. 잘 걸으면 더 어려운 줄(최대 계단 6 cm)로 올라감.
    넘어지면 스스로 일어나서 다시 감 (넘어져도 에피소드가 끝나지 않음).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import (flat, hf_pyramid_slope, hf_pyramid_slope_inv, pyramid_stairs,
                                   pyramid_stairs_inv, random_rough)
import mjlab.terrains as tg

from . import walk_mdp
from .walk_env_cfg import ostrich_walk_flat_env_cfg

SPEED = dict(vx=(-0.3, 0.6), vy=(-0.2, 0.2), wz=(-1.2, 1.2))


def _energy(cfg, w=-0.02):
  cfg.rewards["energy"] = RewardTermCfg(func=walk_mdp.mech_power, weight=w)


def ostrich_walk_speed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = ostrich_walk_flat_env_cfg(play=play, **SPEED)
  cfg.rewards["track_lin"].params["std"] = 0.15
  _energy(cfg)
  return cfg


OSTRICH_TERRAIN = TerrainGeneratorCfg(
  size=(3.0, 3.0), border_width=3.0, num_rows=10, num_cols=7, curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.1),
    "stairs_up": pyramid_stairs(proportion=0.2, step_height_range=(0.005, 0.06), step_width=0.18,
                                platform_width=0.8, border_width=0.3),
    "stairs_down": pyramid_stairs_inv(proportion=0.2, step_height_range=(0.005, 0.06), step_width=0.18,
                                      platform_width=0.8, border_width=0.3),
    "slope_up": hf_pyramid_slope(proportion=0.1, slope_range=(0.0, 0.35), platform_width=0.8, border_width=0.2),
    "slope_down": hf_pyramid_slope_inv(proportion=0.1, slope_range=(0.0, 0.35), platform_width=0.8, border_width=0.2),
    "rough": random_rough(proportion=0.15, noise_range=(0.003, 0.03), noise_step=0.005, border_width=0.2),
    "blocks": tg.BoxRandomGridTerrainCfg(proportion=0.15, grid_width=0.25, grid_height_range=(0.005, 0.05),
                                         platform_width=0.8, border_width=0.3),
  },
  add_lights=True,
)


def ostrich_walk_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = ostrich_walk_flat_env_cfg(play=play, vx=(-0.2, 0.45), vy=(-0.15, 0.15), wz=(-1.0, 1.0))
  cfg.terrain_rel_height = True
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = OSTRICH_TERRAIN
  cfg.scene.terrain.max_init_terrain_level = 2
  cfg.sim.njmax = 1200
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(func=mdp.out_of_terrain_bounds, time_out=True)
  cfg.curriculum = {"terrain_levels": CurriculumTermCfg(
    func=mdp.terrain_levels_vel, params={"command_name": "twist", "min_commanded_distance": 0.5})}
  cfg.rewards["track_lin"].params["std"] = 0.15
  _energy(cfg, -0.01)
  if play:
    cfg.scene.terrain.terrain_generator.num_rows = 5
  return cfg
