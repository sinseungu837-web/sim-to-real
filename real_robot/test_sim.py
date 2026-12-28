"""조종 프로그램 전체를 가상 로봇으로 시험 (학습 PC, CPU). 실제 robot_run.Robot 코드를 그대로 쓴다."""
import json, math, sys, tempfile, time
from pathlib import Path
import numpy as np
import robot_run as rr
from sim_robot import SimBus

clock = [0.0]; rr.time = type("T", (), {"perf_counter": staticmethod(lambda: clock[0]), "strftime": staticmethod(time.strftime), "sleep": staticmethod(time.sleep)})
rr.Robot.open_log = lambda self: None

def make(model, seed, getup=False, **kw):
    b = SimBus(seed=seed, **kw); f = Path(tempfile.mkdtemp()) / "c.json"; f.write_text(json.dumps(b.true_cal()))
    r = rr.Robot(b, f); r.model = model; r.connected = True; r.getup = getup; return b, r

def run(r, sec, cmd=None):
    for _ in range(int(sec / .02)):
        clock[0] += .02
        if cmd is not None: r.cmd = np.array(cmd, float); r.cmd_t = clock[0]
        r.step(.02)

def world(b): return b.d.qpos[:2].copy(), b.d.xmat[1].reshape(3, 3).copy()

def trial(model, cmd, seed, sec=8, push=False, speed=1.0, **kw):
    b, r = make(model, seed, **kw); r.speed = speed; run(r, .3); m = r.start(); assert r.mode == "ramp", m
    run(r, 5); fell = r.mode == "off"; vs = []; ws = []
    for k in range(int(sec / .5)):
        if r.mode == "off": fell = True; break
        if push and k % 5 == 2: b.push(.3)
        p, R = world(b); run(r, .5, cmd); p2, R2 = world(b)
        fwd = -R[:2, 0] / np.linalg.norm(R[:2, 0]); left = np.array([-fwd[1], fwd[0]])
        if k >= 2: vs.append([(p2 - p) @ fwd / .5, (p2 - p) @ left / .5]); ws.append(math.atan2(R[0, 0] * R2[1, 0] - R[1, 0] * R2[0, 0], R[0, 0] * R2[0, 0] + R[1, 0] * R2[1, 0]) / .5)
    v = np.mean(vs, 0) if vs else np.zeros(2); return fell or r.mode == "off", v[0], v[1], np.mean(ws) if ws else 0

def calibration_test():
    """진짜 값을 모르는 상태에서 버튼 순서대로 보정 → 정답과 비교."""
    import mujoco
    for seed in range(5):
        b = SimBus(seed=seed); f = Path(tempfile.mkdtemp()) / "c.json"; r = rr.Robot(b, f); r.connected = True
        assert "보정" in (r.start() if r.raw is not None else "보정"); b.advance = lambda: None
        def pose(q, rot, w=(0, 0, 0)):
            b.d.qpos[b.jq] = q; b.d.qpos[3:7] = rot; b.d.qvel[:] = 0; b.d.qvel[3:6] = w; mujoco.mj_forward(b.m, b.d)
            raw = list(b.read()); R = b.d.xmat[1].reshape(3, 3); raw[4] = b.R @ (R.T @ [0, 0, 1.0]); r.sense(tuple(raw), .02)
        I = [1, 0, 0, 0]; pose(np.zeros(10), I); r.calibrate("zero")
        pose(np.array([0, 0, -.6, 1.1, -.5] * 2), I); assert "저장됨" in r.calibrate("pitch")
        pose(np.array([.3, .3, 0, 0, 0, -.3, .3, 0, 0, 0]), I); assert "저장됨" in r.calibrate("side")
        pose(np.zeros(10), I); r.calibrate("imu_up")
        a = -math.radians(30); pose(np.zeros(10), [math.cos(a / 2), 0, math.sin(a / 2), 0]); assert "저장됨" in r.calibrate("imu_front")
        assert not r.cal_state()["ready"]; r.calibrate("imu_turn")
        for _ in range(60): clock[0] += .02; pose(np.zeros(10), I, (0, 0, 1.5))
        t = b.true_cal(); assert r.cal_state()["ready"], (r.msg, r.cal_state())
        assert all(r.cal[n]["direction"] == t[n]["direction"] and abs(r.cal[n]["center"] - t[n]["center"]) <= 1 for n in rr.NAMES)
        assert np.abs(np.array(r.cal["imu"]["R_sb"]) - b.R).max() < .01
    print("보정 5회: 모터 방향·IMU 방향 모두 정답과 일치")

def safety_test():
    b, r = make("v4_hard", 1); run(r, .3); r.start(); run(r, 4); assert r.mode == "policy"
    b.d.qpos[3:7] = [math.cos(.7), math.sin(.7), 0, 0]; b.d.qpos[2] = .15; r.up = None; run(r, .5); assert not b.on, "넘어짐 정지 실패"
    b, r = make("v4_hard", 1); run(r, .3); r.start(); run(r, 4); b.read = lambda: None
    try: run(r, 1); assert 0
    except IOError: assert not b.on
    b, r = make("v4_hard", 1); run(r, .3); r.start(); run(r, 4); b.health = lambda k: (4, 0, 0, 9, 40); run(r, .3); assert not b.on
    b, r = make("v4_hard", 1); run(r, .3); r.start(); run(r, 4); b.health = lambda k: (4, 1, 0, 12, 75); run(r, .3); assert not b.on
    b, r = make("W1_flat_v2", 1); run(r, .3); r.start(); run(r, 4); r.cmd = np.ones(3); r.cmd_t = clock[0]; run(r, 1.5); assert np.allclose(r.cmd_now, 0)
    print("안전: 넘어짐·통신 끊김·모터 꺼짐·과열 때 힘 끔, 손 떼면 명령 0")

def getup_test(model, N=30):
    """아무렇게나 넘어진 상태 → 스스로 일어서기 → 고른 신경망으로 전환 → 밀어 넘어뜨려도 다시."""
    ok = back = 0; ts = []
    for s in range(N):
        b, r = make(model, s, getup=True, lying=True, kp=[4, 5, 6][s % 3], friction=[.02, .08][s % 2], delay=s % 5); run(r, 1.5)
        m = r.start(); assert r.mode == "policy", (s, m); t0 = clock[0]
        while clock[0] - t0 < 9 and r.mode == "policy" and r.up_t < 1.0: run(r, .02)
        if r.mode == "policy": ok += 1; ts.append(clock[0] - t0 - 1)
        else: continue
        run(r, 1); b.d.qvel[:2] += [1.2, .6]; b.d.qvel[3:5] += [3, 6]; run(r, 7); back += r.mode == "policy" and r.active == model and r.tilt() < 15
    print(f"{model}: 누운 상태에서 스스로 일어섬 {ok}/{N} (중간값 {np.median(ts):.1f}초) · 세게 쳐서 넘어뜨린 뒤 다시 섬 {back}/{ok}", flush=True)
    b, r = make(model, 0, getup=True, lying=True); run(r, 1.5); r.start(); b.pct = 3; run(r, 9); assert r.mode == "off" and "8초" in r.msg

if __name__ == "__main__":
    if sys.argv[1:2] == ["getup"]: [getup_test(m) for m in sys.argv[2:]]; sys.exit()
    if len(sys.argv) < 2: calibration_test(); safety_test()
    N = 10
    for m in (sys.argv[1:] or ["v4_hard", "W1_flat_v2", "W5_speed"]):
        if not (rr.HERE / "models" / f"{m}.npz").exists(): continue
        L = rr.Policy(rr.HERE / "models" / f"{m}.npz").meta.get("limits")
        tests = [("제자리", (0, 0, 0), {}), ("제자리+밀기", (0, 0, 0), dict(push=True))]
        if L: tests += [(f"앞(라이다) {L['front']}", (1, 0, 0), {}), (f"앞 절반 {L['front']/2:.2f}", (1, 0, 0), dict(speed=.5)), (f"뒤(집게) {L['back']}", (-1, 0, 0), {}),
                        (f"왼쪽 {L['side']}", (0, 1, 0), {}), (f"왼쪽 돌기 {L['turn']}", (0, 0, 1), {})]
        for name, c, kw in tests:
            z = [trial(m, c, s, kp=[4, 5, 6][s % 3], friction=[.02, .08][s % 2], delay=s % 5, **kw) for s in range(N)]
            a = np.array(z, float); print(f"{m:12s} {name:16s} 넘어짐 {int(a[:,0].sum())}/{N} · 앞 {a[:,1].mean():+.3f} · 왼쪽 {a[:,2].mean():+.3f} m/s · 돌기 {a[:,3].mean():+.2f} rad/s", flush=True)
