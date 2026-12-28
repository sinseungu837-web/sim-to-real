"""방향별 평가: 앞(라이다 −x)·뒤(집게 +x)·옆·회전 명령을 각각 고정해서 실제로 얼마나 움직이는지 (학습 시뮬레이터, GPU).
사용: mjlab/.venv/bin/python eval_dirs.py [--task Ostrich-Walk-Speed] 모델.pt ..."""
import argparse, json
from dataclasses import asdict
from pathlib import Path
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.ostrich_stand.getup_mdp import body_height, upright_cos

CMDS = {"stand": (0, 0, 0), "front.15": (-.15, 0, 0), "front.3": (-.3, 0, 0), "front.5": (-.5, 0, 0), "back.15": (.15, 0, 0), "back.3": (.3, 0, 0),
        "left.1": (0, -.1, 0), "right.1": (0, .1, 0), "turnL.6": (0, 0, .6), "turnR.6": (0, 0, -.6), "turnL1.2": (0, 0, 1.2), "front.3+turnL.6": (-.3, 0, .6)}


def evaluate(ckpt, task, per=24, sec=8.0, dev="cuda:0"):
    global CMDS
    if "Fast" in task: CMDS = {**CMDS, "front.7": (-.7, 0, 0), "front1.0": (-1.0, 0, 0)}   # W8: 최고 속도도 잼
    if "Safe" in task: CMDS = {k: tuple(0.4 * x for x in v) for k, v in CMDS.items()}   # 안전 걷기: 속도 40%
    n = per * len(CMDS); cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = n; cfg.commands["twist"].debug_vis = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev)); u = env.unwrapped
    run = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(task)), device=dev); run.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=dev)
    pol = run.get_inference_policy(device=dev); C = torch.tensor(list(CMDS.values()), device=dev).repeat_interleave(per, 0).float()
    term = u.command_manager.get_term("twist"); term._update_command = lambda *a, **k: None; term._resample_command = lambda *a, **k: None
    term.vel_command_b[:] = C; obs = env.get_observations(); rb = u.scene["robot"]; steps = int(sec / .02)
    V = torch.zeros(n, 3, device=dev); m = 0; falls = torch.zeros(n, device=dev); prev = torch.ones(n, dtype=torch.bool, device=dev); up_n = torch.zeros(n, device=dev)
    with torch.no_grad():
        for t in range(steps):
            term.vel_command_b[:] = C; obs, *_ = env.step(pol(obs))
            up = (body_height(u) > .204) & (upright_cos(u) > .9); falls += (prev & ~up); prev = up; up_n += up
            if t > 75: V += torch.cat([rb.data.root_link_lin_vel_b[:, :2], rb.data.root_link_ang_vel_b[:, 2:3]], 1); m += 1
    V = (V / m).view(len(CMDS), per, 3).mean(1); F = falls.view(len(CMDS), per).mean(1) * 60 / sec; U = (up_n / steps).view(len(CMDS), per).mean(1)
    out = {}
    for k, (name, c) in enumerate(CMDS.items()):
        v = V[k].tolist(); out[name] = dict(front=round(-v[0], 3), left=round(-v[1], 3), turn=round(v[2], 2), falls_per_min=round(F[k].item(), 2), up=round(U[k].item(), 3))
    # 달성률: 명령한 방향 성분 / 명령 (0~1), 서 있는 비율을 곱해 평균
    A = [min(1, max(0, sum(a * b / s ** 2 for a, b, s in zip(V[k].tolist(), c, (1, 1, 3))) / sum(b * b / s ** 2 for b, s in zip(c, (1, 1, 3))))) * U[k].item()
         for k, c in enumerate(CMDS.values()) if any(c)]
    env.close(); return out, round(sum(A) / len(A), 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="Ostrich-Walk-Speed"); ap.add_argument("ckpts", nargs="+"); A = ap.parse_args()
    for c in A.ckpts:
        o, s = evaluate(c, A.task); print(f"== {Path(c).parent.name}/{Path(c).name} 방향 달성률 {s}")
        for k, v in o.items(): print(f"   {k:16s} 앞 {v['front']:+.3f}  왼쪽 {v['left']:+.3f}  돌기 {v['turn']:+.2f}  넘어짐 {v['falls_per_min']}/분")
        print("DIRS " + json.dumps(dict(model=c, score=s, dirs=o)), flush=True)
