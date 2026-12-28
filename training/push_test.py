"""자세별 '밀어서 버티는 세기' 비교 (시뮬레이션만, 실물 안 움직임).

후보 자세: 무릎 굽힘(엉덩이·발목은 무게중심이 발바닥 가운데 오도록 auto_pose 값) × 다리 벌림(엉덩이 좌우)
시험: 각 자세로 모터 고정 → 1초 안정 → 앞/뒤/왼/오 한 방향으로 순간 밀기(0.05~0.8 m/s) → 3초 뒤 넘어졌나?
점수: 방향마다 '로봇 4대 중 3대 이상 버틴 가장 센 밀기', 그중 가장 약한 방향 값 (클수록 안정)
실행: cd ~/ostrich_rl/mjlab && MUJOCO_GL=disable .venv/bin/python ~/ostrich_rl/push_test.py
결과: ~/ostrich_rl/ostrich_logs/push_test.json
"""
import json, math, os
from pathlib import Path
import mujoco, numpy as np, torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.ostrich_stand.ostrich_robot import get_spec, FOOT_GEOMS

HERE = Path.home() / "ostrich_rl"
AUTO = {r["knee_deg"]: r for r in json.loads((HERE / "auto_pose.json").read_text())}
KNEES = [int(x) for x in os.environ.get("KNEES", "0,10,20,30,40,60").split(",")]
ROLLS = [float(x) for x in os.environ.get("ROLLS", "0,3,6,10").split(",")]
STEP = float(os.environ.get("STEP", "0.05"))
MAGS = np.round(np.arange(STEP, 0.81, STEP), 3)           # m/s
DIRS = {"앞": (-1, 0), "뒤": (1, 0), "왼": (0, 1), "오른": (0, -1)}   # 앞 = −X (라이다)
REP = int(os.environ.get("REP", "4"))
NEED = math.ceil(REP * 0.75)
DEV = "cuda:0"

def pose(knee, roll):
    a = AUTO[knee]
    p = {}
    for s in "RL":
        p.update({f"{s}_hip_pitch": a["hip_pitch_deg"], f"{s}_knee_pitch": knee,
                  f"{s}_ankle_pitch": a["ankle_pitch_deg"], f"{s}_hip_roll": roll, f"{s}_hip_yaw": 0.0})
    return p

# 자세별 몸통 높이 (발바닥 최저점이 바닥에 닿게) + 벌림 방향 확인
m = get_spec().compile(); d = mujoco.MjData(m)
def stand_height(p):
    d.qpos[:] = 0; d.qpos[3] = 1
    for n, v in p.items(): d.qpos[m.jnt_qposadr[m.joint(n).id]] = math.radians(v)
    mujoco.mj_kinematics(m, d)
    zs, ys = [], []
    for g in FOOT_GEOMS:
        gid = m.geom(g).id; mid = m.geom_dataid[gid]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
        zs.append(w[:, 2].min()); ys.append(w[:, 1].mean())
    return -min(zs) + 0.0005, abs(ys[1] - ys[0])
w0 = stand_height(pose(0, 0))[1]; w1 = stand_height(pose(0, 6))[1]
SIGN = 1 if w1 > w0 else -1       # 양수 = 다리 벌어짐
print(f"다리 벌림 부호 {SIGN:+d} (발 간격 {w0*1000:.0f} → {w1*1000:.0f} mm)")

cands = [(k, SIGN * r) for k in KNEES for r in ROLLS]
rows = [(ci, di, mi, rep) for ci in range(len(cands)) for di in range(len(DIRS))
        for mi in range(len(MAGS)) for rep in range(REP)]
N = len(rows)
cfg = load_env_cfg("Ostrich-Stand", play=True)
cfg.scene.num_envs = N
cfg.events.pop("push_robot", None)
cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
cfg.events["reset_base"].params["pose_range"] = {}
cfg.terminations = {}
env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
env.reset()
robot = env.scene["robot"]
term = env.action_manager.get_term("joint_pos")
names = robot.joint_names
tid = term._target_ids
tnames = [names[i] for i in (tid.tolist() if torch.is_tensor(tid) else list(range(len(names)))[tid])]

jp = torch.zeros(N, len(names), device=DEV)
hz = torch.zeros(N, device=DEV)
for e, (ci, di, mi, rep) in enumerate(rows):
    p = pose(*cands[ci])
    for j, n in enumerate(names): jp[e, j] = math.radians(p.get(n, 0.0))
    hz[e] = stand_height(p)[0]
robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
root = torch.zeros(N, 7, device=DEV)
root[:, :3] = env.scene.env_origins; root[:, 2] += hz; root[:, 3] = 1.0
robot.write_root_link_pose_to_sim(root)
robot.write_root_link_velocity_to_sim(torch.zeros(N, 6, device=DEV))
term._offset[:] = jp[:, [names.index(n) for n in tnames]]
zero = torch.zeros(N, env.action_manager.total_action_dim, device=DEV)

tilt_lim = -math.cos(math.radians(45))
def fallen(): return robot.data.projected_gravity_b[:, 2] > tilt_lim
pre = torch.zeros(N, dtype=torch.bool, device=DEV)
for _ in range(50): env.step(zero); pre |= fallen()
vel = robot.data.root_link_vel_w.clone()
for e, (ci, di, mi, rep) in enumerate(rows):
    dx, dy = list(DIRS.values())[di]
    vel[e, 0] += dx * MAGS[mi]; vel[e, 1] += dy * MAGS[mi]
robot.write_root_link_velocity_to_sim(vel)
fell = pre.clone()
for _ in range(150): env.step(zero); fell |= fallen()
fell = fell.cpu().numpy(); pre = pre.cpu().numpy()

res = []
for ci, (k, r) in enumerate(cands):
    per_dir = {}
    for di, dn in enumerate(DIRS):
        best = 0.0
        for mi, mg in enumerate(MAGS):
            ok = sum(not fell[e] for e, row in enumerate(rows) if row[:3] == (ci, di, mi))
            if ok >= NEED: best = float(mg)
            else: break
        per_dir[dn] = best
    selfstand = int(sum(not pre[e] for e, row in enumerate(rows) if row[0] == ci))
    a = AUTO[k]
    res.append(dict(knee_deg=k, hip_roll_deg=r, hip_pitch_deg=a["hip_pitch_deg"], ankle_pitch_deg=a["ankle_pitch_deg"],
                    push_ms=per_dir, score=min(per_dir.values()),
                    stands_alone_pct=round(selfstand / (len(DIRS) * len(MAGS) * REP) * 100)))
res.sort(key=lambda x: (-x["score"], -sum(x["push_ms"].values())))
print(f"\n{'무릎':>4} {'벌림':>5} {'엉덩이':>6} {'발목':>6} | {'앞':>5} {'뒤':>5} {'왼':>5} {'오른':>5} | {'점수':>5} {'혼자섬':>5}")
for x in res:
    p = x["push_ms"]
    print(f"{x['knee_deg']:4d} {x['hip_roll_deg']:+5.1f} {x['hip_pitch_deg']:6.1f} {x['ankle_pitch_deg']:6.1f} | "
          f"{p['앞']:5.2f} {p['뒤']:5.2f} {p['왼']:5.2f} {p['오른']:5.2f} | {x['score']:5.2f} {x['stands_alone_pct']:4d}%")
out = HERE / "ostrich_logs" / os.environ.get("OUT", "push_test.json")
out.write_text(json.dumps(dict(roll_sign=SIGN, best=res[0], table=res), ensure_ascii=False, indent=2))
print("저장:", out)
