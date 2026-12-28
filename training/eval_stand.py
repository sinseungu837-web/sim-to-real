"""서 있기 학습 결과 평가 (시뮬레이션만, 실물 안 움직임).

비교: ① 지금 자세 그대로 고정 (모터가 0° 유지만)  vs  ② 학습된 정책
조건: 밀기 없음 / 밀기 있음(2~4초마다), 로봇 512대 × 20초
결과: 넘어진 비율, 학습된 정책이 평균적으로 취하는 자세(각 관절 각도), 모터 부하 %
실행: cd ~/ostrich_rl/mjlab && MUJOCO_GL=disable .venv/bin/python ~/ostrich_rl/eval_stand.py [모델]
"""
import json, math, sys
from dataclasses import asdict
from pathlib import Path
import torch
import mjlab.tasks  # noqa: F401  (과제 등록)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK, N, STEPS = "Ostrich-Stand", 512, 1000      # 1000 스텝 = 20초 (50 Hz)
logs = Path.home() / "ostrich_rl" / "ostrich_logs" / "ostrich_stand"
ckpt = sys.argv[1] if len(sys.argv) > 1 else str(max(
    logs.glob("*/model_*.pt"), key=lambda p: (p.parent.name, int(p.stem.split("_")[1]))))
MOTOR_ID = {"R_hip_yaw": 1, "R_hip_roll": 2, "R_hip_pitch": 3, "R_knee_pitch": 4, "R_ankle_pitch": 5,
            "L_hip_yaw": 7, "L_hip_roll": 8, "L_hip_pitch": 9, "L_knee_pitch": 10, "L_ankle_pitch": 11}

def run(push: bool, trained: bool):
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = N
    if not push:
        cfg.events.pop("push_robot", None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
    if trained:
        runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(TASK)), device="cuda:0")
        runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
    robot = env.unwrapped.scene["robot"]
    obs = env.get_observations()
    fell = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    pos_sum = torch.zeros(len(robot.joint_names), device="cuda:0")
    tq_max = torch.zeros(len(robot.joint_names), device="cuda:0")
    tq_sum = torch.zeros(len(robot.joint_names), device="cuda:0")
    cnt = 0
    with torch.no_grad():
        for t in range(STEPS):
            act = policy(obs) if trained else torch.zeros(env.action_space.shape, device="cuda:0")
            obs, _, dones, _ = env.step(act)
            fell |= dones.bool()
            if t >= STEPS // 2:          # 뒤쪽 10초: 안 넘어진 로봇들의 평균 자세·부하
                ok = ~fell
                if ok.any():
                    pos_sum += robot.data.joint_pos[ok].mean(0)
                    f = robot.data.actuator_force[ok].abs()
                    tq_sum += f.mean(0); tq_max = torch.maximum(tq_max, f.quantile(0.95, dim=0))
                    cnt += 1
    names = robot.joint_names
    out = dict(fell_pct=round(fell.float().mean().item() * 100, 1),
               pose_deg={n: round(math.degrees((pos_sum[i] / max(cnt, 1)).item()), 1) for i, n in enumerate(names)},
               load_mean_pct={n: round((tq_sum[i] / max(cnt, 1)).item() / 1.4 * 100, 1) for i, n in enumerate(names)},
               load_p95_pct={n: round(tq_max[i].item() / 1.4 * 100, 1) for i, n in enumerate(names)})
    env.close()
    return out

res = {"model": ckpt}
for push in (False, True):
    for trained in (False, True):
        k = f"{'학습정책' if trained else '고정만'}_{'밀기' if push else '가만히'}"
        res[k] = run(push, trained)
        print(k, "넘어짐", res[k]["fell_pct"], "%", flush=True)
p = res["학습정책_가만히"]
print("\n학습된 정책의 평균 자세 (시뮬 각도) / 평균 부하 / 95% 부하")
for n in sorted(MOTOR_ID, key=MOTOR_ID.get):
    print(f"  {MOTOR_ID[n]:2d}번 {n:14s} {p['pose_deg'][n]:+6.1f}°  {p['load_mean_pct'][n]:5.1f}%  {res['학습정책_밀기']['load_p95_pct'][n]:5.1f}%")
out = Path.home() / "ostrich_rl" / "ostrich_logs" / "stand_v1_eval.json"
out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
print("저장:", out)
