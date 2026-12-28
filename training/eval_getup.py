"""일어나기·보행 준비 정책 평가 (시뮬레이션만).

시험 ① 넘어진 상태(무작위 각도·관절)에서 시작 → 8초 안에 일어나서 확정 자세로 서는 비율, 걸린 시간
시험 ② 일어난 뒤 20초 동안 3~6초마다 밀기 → 끝까지 서 있는 비율 (넘어졌다 다시 일어난 것 포함)
실행: cd ~/ostrich_rl/mjlab && MUJOCO_GL=disable .venv/bin/python ~/ostrich_rl/eval_getup.py 모델1.pt [모델2.pt ...]
"""
import json, math, sys
from dataclasses import asdict
from pathlib import Path
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.ostrich_stand.getup_mdp import body_height, upright_cos

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="Ostrich-Ready"); ap.add_argument("--n", type=int, default=1024)
ap.add_argument("ckpts", nargs="+"); ARGS = ap.parse_args()
N, DEV, H = ARGS.n, "cuda:0", 0.24

def evaluate(ckpt):
    cfg = load_env_cfg(ARGS.task, play=True)
    cfg.scene.num_envs = N
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(ARGS.task)), device=DEV)
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=DEV)
    policy = runner.get_inference_policy(device=DEV)
    u = env.unwrapped; robot = u.scene["robot"]
    push = u.event_manager  # 밀기는 설정대로 3~6초마다 자동
    obs = env.get_observations()
    stood_at = torch.full((N,), -1.0, device=DEV)
    up_now = lambda: (body_height(u) > 0.85 * H) & (upright_cos(u) > 0.9)
    start_tilt = torch.rad2deg(torch.acos(upright_cos(u).clamp(-1, 1)))
    pose_err, cnt = torch.zeros(len(robot.joint_names), device=DEV), 0
    with torch.no_grad():
        for t in range(1400):                                  # 28초 = 8초 일어나기 + 20초 밀기 버티기
            obs, _, _, _ = env.step(policy(obs))
            up = up_now()
            newly = up & (stood_at < 0)
            stood_at[newly] = (t + 1) * 0.02
            if t >= 400:
                ok = up
                if ok.any():
                    pose_err += (robot.data.joint_pos[ok] - robot.data.default_joint_pos[ok]).abs().mean(0); cnt += 1
        final_up = up_now()
    got = stood_at >= 0
    r = dict(model=ckpt,
             stand_within_8s_pct=round(((stood_at >= 0) & (stood_at <= 8)).float().mean().item() * 100, 1),
             stand_time_median_s=round(stood_at[got].median().item(), 2) if got.any() else None,
             standing_at_end_pct=round(final_up.float().mean().item() * 100, 1),
             start_tilt_over_60deg_pct=round((start_tilt > 60).float().mean().item() * 100, 1),
             pose_err_deg={n: round(math.degrees((pose_err[i] / max(cnt, 1)).item()), 1) for i, n in enumerate(robot.joint_names)})
    env.close()
    return r

res = []
for c in ARGS.ckpts:
    r = evaluate(c); res.append(r)
    print("RESULT " + json.dumps({k: v for k, v in r.items() if k != "pose_err_deg"}), flush=True)
    print(f"{Path(c).parent.name[-16:]}/{Path(c).name}: 8초 안에 일어섬 {r['stand_within_8s_pct']}% "
          f"(중간값 {r['stand_time_median_s']}초) · 밀기 20초 뒤 서 있음 {r['standing_at_end_pct']}% "
          f"· 시작 때 60° 넘게 넘어진 비율 {r['start_tilt_over_60deg_pct']}%", flush=True)
if len(ARGS.ckpts) > 1:
    out = Path.home() / "ostrich_rl/ostrich_logs/getup_eval.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2)); print("저장:", out)
