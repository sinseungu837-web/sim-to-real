from .rl_cfg import ostrich_stand_ppo_cfg


def ostrich_getup_ppo_cfg():
  cfg = ostrich_stand_ppo_cfg()
  cfg.experiment_name = "ostrich_getup"
  cfg.experiment_name = "ostrich_getup_v2"
  cfg.max_iterations = 4000
  cfg.actor.distribution_cfg["init_std"] = 0.8
  cfg.algorithm.entropy_coef = 0.01
  return cfg


def ostrich_v4_ppo_cfg():
  cfg = ostrich_getup_ppo_cfg()
  cfg.experiment_name = "ostrich_v4"
  return cfg
