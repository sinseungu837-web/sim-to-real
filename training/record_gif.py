"""학습된 신경망으로 시뮬레이션 장면을 GIF로 녹화.
실행: MUJOCO_GL=egl python record_gif.py <과제> <모델.pt> <출력.gif> <장면 수> <장면당 걸음 수>
"""
import sys, numpy as np, torch, imageio
from dataclasses import asdict
import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
task, ckpt, out, segs, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
torch.manual_seed(int(sys.argv[6]) if len(sys.argv) > 6 else 0)
cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = 1
cfg.viewer.width, cfg.viewer.height = 480, 360
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array"))
r = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(task)), device="cuda:0")
r.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0"); u = env.unwrapped
frames = []
with torch.no_grad():
  for s in range(segs):
    obs, _ = env.reset() if isinstance(env.reset(), tuple) else (env.get_observations(), None)
    obs = env.get_observations()
    for t in range(steps):
      obs, *_ = env.step(pol(obs))
      if t % 2 == 0: frames.append(np.asarray(u.render()))
imageio.mimsave(out, frames, duration=40, loop=0)
print("saved", len(frames), frames[0].shape)
