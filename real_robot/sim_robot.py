"""가상 로봇 (학습 PC, CPU): 실물과 같은 형식(tick·부하 raw·IMU raw)으로 주고받는다.
모터 방향·일자 tick·IMU 장착 각도를 일부러 뒤섞어서, 보정 계산까지 함께 시험한다."""
import math
import numpy as np
import mujoco
from mjlab.tasks.ostrich_stand.ostrich_robot import get_spec, LEG_JOINTS

TPR = 4096 / (2 * math.pi)


class SimBus:
    sim, name = True, "가상 로봇"

    def __init__(self, seed=0, kp=5.0, friction=0.05, delay=2, sag=0.9, lying=False):
        self.lying, self.rng = lying, np.random.default_rng(seed + 100)
        r = np.random.default_rng(seed); s = get_spec(True, True, True)
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1], contype=1, conaffinity=7, friction=[.8, .005, .0001])
        s.add_sensor(name="acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
        s.option.timestep = .005; s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        s.option.iterations = 10; s.option.ls_iterations = 20
        self.m = s.compile(); self.d = mujoco.MjData(self.m)
        self.jq = np.array([self.m.joint(n).qposadr[0] for n in LEG_JOINTS]); self.jv = np.array([self.m.joint(n).dofadr[0] for n in LEG_JOINTS])
        self.m.dof_armature[self.jv] = .004; self.m.dof_frictionloss[self.jv] = friction
        self.kp, self.sag, self.delay = kp, sag, delay
        self.dir = r.choice([-1, 1], 10); self.center = r.integers(1900, 2150, 10)
        Q, _ = np.linalg.qr(r.normal(size=(3, 3))); self.R = Q * np.sign(np.linalg.det(Q))    # 몸 → 센서
        self.armed = []; self.on = False; self.pct = 100; self.reset()

    def true_cal(self):
        c = {n: {"center": int(a), "direction": int(b)} for n, a, b in zip(LEG_JOINTS, self.center, self.dir)}
        c["imu"] = {"up": self.R[:, 2].tolist(), "R_sb": self.R.tolist(), "gyro_ok": True}; return c

    def reset(self):
        """lying: 바닥 위에서 아무 자세로 떨어뜨림 (힘 없이 누워 있거나 주저앉은 상태). 아니면 잡고 세운 상태."""
        mujoco.mj_resetData(self.m, self.d); self.d.qpos[2] = .03
        if self.lying:
            r, p = self.rng.uniform(-1.6, 1.6, 2); q = np.zeros(4); mujoco.mju_euler2Quat(q, np.array([r, p, 0.]), "xyz")
            self.d.qpos[2] = .2; self.d.qpos[3:7] = q; lo, hi = self.m.jnt_range[1:].T
            self.d.qpos[self.jq] = np.clip(self.rng.uniform(-1.5, 1.5, 10), lo * .9, hi * .9)
        self.tgt = np.zeros(10); self.queue = [self.tgt] * (self.delay + 1); self.tau = np.zeros(10); mujoco.mj_forward(self.m, self.d)
        self.on = False; self.held = not self.lying      # 시작 전에는 사람이 잡고 있는 상태

    def open(self): pass
    def close(self): pass

    def advance(self):
        if self.held: return
        for _ in range(4):
            self.queue.append(self.tgt); self.queue.pop(0)
            q, v = self.d.qpos[self.jq], self.d.qvel[self.jv]
            if self.on:
                lim = 1.4 * self.sag * self.pct / 100
                t = self.kp * (self.queue[0] - q) - .25 * v
                hi = np.clip(1.4 * (1 - v / 6), 0, lim); lo = np.clip(1.4 * (-1 - v / 6), -lim, 0)
                self.tau = np.clip(t, lo, hi)
            else: self.tau = -.02 * v
            self.d.qfrc_applied[self.jv] = self.tau; mujoco.mj_step(self.m, self.d)

    def read(self):
        self.advance()
        q, v = self.d.qpos[self.jq], self.d.qvel[self.jv]
        tick = np.round(self.center + self.dir * q * TPR)
        vel = np.round(self.dir * v / (0.229 * 2 * math.pi / 60)); load = np.round(self.dir * self.tau / 1.4 * 1000) * self.on
        return (tick, vel, load, self.R @ np.degrees(self.d.sensor("imu_ang_vel").data), self.R @ (self.d.sensor("acc").data / 9.81))

    def write(self, ticks):
        self.tgt = (np.asarray(ticks) - self.center) * self.dir / TPR; return True

    def torque_on(self, ticks, pct, arm=True):
        self.write(ticks); self.queue = [self.tgt] * (self.delay + 1); self.pct = pct; self.on = True; self.held = False; self.armed = [1]; return None

    def torque_off(self): self.on = False; self.armed = []; return []
    def powered(self): return [1] if self.on else []
    def set_power(self, pct): self.pct = pct; return True
    def health(self, k): return (k % 10 + 1, int(self.on), 0, 12.0, 35)
    def push(self, v=.35):
        a = np.random.uniform(0, 2 * math.pi); self.d.qvel[:2] += v * np.array([math.cos(a), math.sin(a)])

    def view(self):
        """화면용: 왼·오른 다리 관절 위치 (몸이 보는 방향 기준 앞·높이)."""
        d, m = self.d, self.m; b = m.body("base_link").id; Rb = d.xmat[b].reshape(3, 3); o = d.xpos[b]
        f = -Rb[:, 0].copy(); f[2] = 0; f /= max(np.linalg.norm(f), 1e-6)
        P = lambda p: [round(float((p - o) @ f), 3), round(float(p[2]), 3)]
        out = {"pos": [round(float(x), 2) for x in o[:2]], "body": [P(o + Rb @ np.array([x, 0, z])) for x, z in ((-.05, .18), (.07, .18), (.07, .28), (-.05, .28))]}
        for s, foot in (("R", "R_foot_1_1"), ("L", "L_foot_2_1")):
            ft = m.body(foot).id; Rf = d.xmat[ft].reshape(3, 3); sole = d.site(foot + "_sole").xpos
            out[s] = [P(d.xanchor[m.joint(f"{s}_{j}").id]) for j in ("hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch")] + \
                     [P(sole + Rf @ np.array([x, 0, 0])) for x in (-.05, .05)]
        return out
