"""보행 정책 평가 (시뮬레이션만). 무작위 속도 명령(3~8초마다 바뀜)을 주고 밀기도 하면서 20초 걷기.
결과: 서 있던 시간 비율, 명령 속도를 얼마나 잘 따라갔나(오차 m/s), 넘어진 횟수, 실제 낸 최고 앞으로 속도.
점수 = 서 있던 비율 × 따라가기 점수(0~1)."""
import argparse, json
from dataclasses import asdict
from pathlib import Path
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.ostrich_stand.getup_mdp import body_height, upright_cos

ap = argparse.ArgumentParser(); ap.add_argument("--task", default="Ostrich-Walk-Flat"); ap.add_argument("--n", type=int, default=512)
ap.add_argument("--seconds", type=float, default=20); ap.add_argument("ckpts", nargs="+"); A = ap.parse_args()
DEV, H = "cuda:0", 0.24

def evaluate(ckpt):
    cfg = load_env_cfg(A.task, play=True); cfg.scene.num_envs = A.n
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(A.task)), device=DEV)
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=DEV)
    pol = runner.get_inference_policy(device=DEV); u = env.unwrapped; rb = u.scene["robot"]
    obs = env.get_observations(); steps = int(A.seconds / 0.02)
    up_n = torch.zeros(A.n, device=DEV); q = torch.zeros(A.n, device=DEV); qn = torch.zeros(A.n, device=DEV)
    err_sum = torch.zeros(A.n, device=DEV); falls = torch.zeros(A.n, device=DEV); vmax = torch.zeros(A.n, device=DEV)
    goals = torch.zeros(A.n, device=DEV); prev = torch.ones(A.n, dtype=torch.bool, device=DEV); ema = torch.zeros(A.n, device=DEV)
    with torch.no_grad():
        for t in range(steps):
            obs, _, _, _ = env.step(pol(obs))
            up = (body_height(u) > 0.85 * H) & (upright_cos(u) > 0.9)
            c = u.command_manager.get_command("twist"); v = rb.data.root_link_lin_vel_b[:, :2]
            e = torch.norm(c[:, :2] - v, dim=1)
            term = u.command_manager.get_term("twist")
            if hasattr(term, "reached_now"): goals += term.reached_now.float()
            falls += (prev & ~up).float(); prev = up; up_n += up.float()
            if t > 50:  # 처음 1초 제외
                q += torch.exp(-(e / 0.1) ** 2) * up; qn += up.float(); err_sum += e * up
                ema = 0.96 * ema + 0.04 * v[:, 0]  # 0.5초 평균 (순간 흔들림 제외)
                vmax = torch.maximum(vmax, torch.where(up, ema, torch.zeros_like(vmax)))
    upf = (up_n / steps).mean().item(); trk = (q.sum() / qn.sum().clamp(min=1)).item()
    r = dict(model=str(ckpt), up_pct=round(upf * 100, 1), track_err_mps=round((err_sum.sum() / qn.sum().clamp(min=1)).item(), 3),
             track_quality=round(trk, 3), falls_per_min=round(falls.mean().item() * 60 / A.seconds, 2),
             max_fwd_speed_mps=round(vmax.quantile(0.9).item(), 3))
    nav = hasattr(u.command_manager.get_term("twist"), "reached_now")
    gpm = goals.mean().item() * 60 / A.seconds; r["goals_per_min"] = round(gpm, 2)
    r["score"] = round(upf * (0.5 * trk + 0.5 * min(1.0, gpm / 4)) if nav else upf * trk, 4); env.close(); return r

for c in A.ckpts:
    r = evaluate(c)
    print("RESULT " + json.dumps(r), flush=True)
    print(f"{Path(c).parent.name[-18:]}/{Path(c).name}: 서 있음 {r['up_pct']}% · 속도 오차 {r['track_err_mps']} m/s · "
          f"넘어짐 {r['falls_per_min']}회/분 · 목표도착 {r['goals_per_min']}회/분 · 최고 앞속도 {r['max_fwd_speed_mps']} m/s → 점수 {r['score']}", flush=True)
