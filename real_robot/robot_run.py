"""ShiftOstrich 학습 결과(신경망)를 실물 로봇에서 실행하는 프로그램. 노트북에서 실행한다.

  python robot_run.py            실물 (USB COM 포트 자동 찾기) → http://localhost:8095
  python robot_run.py --sim      가상 로봇 (sim_robot.py 사용) → http://localhost:8093

안전 규칙
  - 켜면 항상 '힘 꺼짐'. 사람이 [시작]을 눌러야만 모터에 힘이 들어간다.
  - 보정(③·IMU ⓐⓑⓒ)이 안 끝났으면 시작을 거부한다.
  - 크게 기울거나, 통신이 끊기거나, 모터가 꺼지면 스스로 힘을 끈다.
  - 걷기 명령은 버튼을 누르고 있는 동안만. 손을 떼거나 화면이 닫히면 0(제자리).

방향: 앞 = 라이다 쪽 = 몸 좌표 −X. 학습의 '+x 속도'는 집게 쪽이라 여기서 부호를 바꾼다.
기준 자세: 학습에 실제로 쓰인 값은 모든 관절 0°(일자) 이다.
"""
import argparse, csv, json, math, struct, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IDS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]      # 신경망의 관절 순서와 같음
NAMES = ["R_hip_yaw", "R_hip_roll", "R_hip_pitch", "R_knee_pitch", "R_ankle_pitch",
         "L_hip_yaw", "L_hip_roll", "L_hip_pitch", "L_knee_pitch", "L_ankle_pitch"]
ARM = [13, 14, 16]                           # 지금 자리에 고정 (15: 위치 제한 이상, 17: 고장 → 안 씀)
LO = np.array([-.44, -.44, -2.4, -.3, -1.5] * 2)   # 학습 때 관절 한계 (rad)
HI = np.array([.44, .44, 1.2, 2.6, 1.5] * 2)
TPR = 4096 / (2 * math.pi)
VEL_UNIT = 0.229 * 2 * math.pi / 60          # rad/s
DT = 0.02
PITCH_SIGN = {2: -1, 7: -1, 3: 1, 8: 1, 4: -1, 9: -1}   # ② 무릎 굽힌 자세의 부호 (관절 순서 번호)
SIDE_SIGN = {1: 1, 6: 1, 0: 1, 5: -1}                   # ③ 다리 벌림 + 발끝 바깥


class Policy:
    """128×3 ELU 신경망을 numpy 로 계산 (추가 설치 없음)."""
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.std = z["mean"], z["std"]
        self.W = [z[f"W{i}"] for i in range(4)]; self.b = [z[f"b{i}"] for i in range(4)]
        self.meta = json.loads(str(z["meta"])); self.n = len(self.mean)

    def __call__(self, obs):
        x = (obs - self.mean) / (self.std + 0.01)
        for k in range(3):
            x = self.W[k] @ x + self.b[k]; x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return self.W[3] @ x + self.b[3]


class RealBus:
    """OpenCR(USB) → Dynamixel 모터 + 가상 IMU(ID 200)."""
    sim = False

    def __init__(self, com=None):
        self.com, self.port, self.armed = com, None, []

    def open(self):
        from dynamixel_sdk import PortHandler, PacketHandler, GroupSyncRead, GroupSyncWrite
        from serial.tools import list_ports
        self.close()
        com = self.com or next((p.device for p in list_ports.comports()
                                if p.vid == 0x0483 or "OpenCR" in (p.description or "")), None)
        if not com: raise IOError("로봇 USB(COM 포트)를 못 찾음: 케이블·전원 확인")
        port = PortHandler(com)
        if not port.openPort() or not port.setBaudRate(1_000_000):
            raise IOError(f"{com} 을 못 엶: bridge_start.bat 창이 켜져 있으면 끄세요")
        self.port, self.pk = port, PacketHandler(2.0)
        self.rd = GroupSyncRead(port, self.pk, 126, 10)      # 부하 2 + 속도 4 + 위치 4
        for i in IDS: self.rd.addParam(i)
        self.wr = GroupSyncWrite(port, self.pk, 116, 4)
        self.name = com

    def close(self):
        if self.port:
            try: self.port.closePort()
            except Exception: pass
        self.port = None

    def read(self):
        """(tick, 속도 raw, 부하 raw, 자이로 °/s, 가속도 g). 실패하면 None."""
        if self.rd.txRxPacket() != 0: return None
        if not all(self.rd.isAvailable(i, 126, 10) for i in IDS): return None
        s = lambda v, n: v - (1 << n) if v >= (1 << (n - 1)) else v
        load = np.array([s(self.rd.getData(i, 126, 2), 16) for i in IDS], float)
        vel = np.array([s(self.rd.getData(i, 128, 4), 32) for i in IDS], float)
        tick = np.array([s(self.rd.getData(i, 132, 4), 32) for i in IDS], float)
        data, r, _ = self.pk.readTxRx(self.port, 200, 100, 68)
        if r != 0 or len(data) != 68: return None
        v = struct.unpack("<I13f6h", bytes(data))
        gyro, acc = np.array(v[8:11]), np.array(v[11:14])
        if not (np.isfinite(gyro).all() and np.isfinite(acc).all()): return None
        if np.linalg.norm(acc) > 4: acc = acc / 9.80665          # m/s² 로 오면 g 로
        return tick, vel, load, gyro, acc

    def write(self, ticks):
        self.wr.clearParam()
        for i, t in zip(IDS, ticks): self.wr.addParam(i, list(struct.pack("<i", int(t))))
        return self.wr.txPacket() == 0

    def _w(self, i, addr, val, n):
        f = {1: self.pk.write1ByteTxRx, 2: self.pk.write2ByteTxRx, 4: self.pk.write4ByteTxRx}[n]
        for _ in range(3):
            r, e = f(self.port, i, addr, val)
            if r == 0 and (e & 0x7F) == 0: return True
        return False

    def _r(self, i, addr, n):
        f = {1: self.pk.read1ByteTxRx, 2: self.pk.read2ByteTxRx, 4: self.pk.read4ByteTxRx}[n]
        for _ in range(3):
            v, r, _e = f(self.port, i, addr)
            if r == 0: return v
        return None

    def set_power(self, pct):
        return all([self._w(i, 100, int(885 * pct / 100), 2) for i in IDS])

    def torque_on(self, ticks, pct, arm=True):
        """지금 자세를 목표로 넣은 뒤 힘을 켠다. 문제가 있으면 이유를 돌려줌."""
        for i in IDS:
            if self._r(i, 11, 1) != 3: return f"{i}번 모터가 위치 모드가 아니거나 응답 없음"
            err = self._r(i, 70, 1)
            if err: return f"{i}번 모터 오류 상태({err}): 로봇 전원을 껐다 켜세요"
        for i, t in zip(IDS, ticks):
            self.armed.append(i)
            ok = (self._w(i, 84, 640, 2) and self._w(i, 108, 0, 4) and self._w(i, 112, 0, 4)
                  and self._w(i, 116, int(t), 4) and self._w(i, 64, 1, 1) and self._w(i, 100, int(885 * pct / 100), 2))
            if not ok: return f"{i}번 모터 설정 실패"
        if arm:
            for i in ARM:
                t = self._r(i, 132, 4)
                if t is None or t > 4095 or self._r(i, 11, 1) != 3: continue
                self.armed.append(i); self._w(i, 116, t, 4); self._w(i, 64, 1, 1)
        return None

    def torque_off(self):
        """다리·팔 힘 끄기. 안 꺼진 모터 번호를 돌려줌."""
        bad = [i for i in IDS + ARM if not (self._w(i, 64, 0, 1) and self._r(i, 64, 1) == 0)]
        self.armed = []; return bad

    def powered(self):
        return [i for i in IDS + ARM if self._r(i, 64, 1) != 0]

    def health(self, k):
        """모터 하나의 상태(돌아가며 읽기): (번호, 힘 켜짐, 오류, 전압, 온도)."""
        i = IDS[k % 10]
        d, r, _ = self.pk.readTxRx(self.port, i, 64, 7)
        if r != 0: return None
        e, r, _ = self.pk.readTxRx(self.port, i, 144, 3)
        if r != 0: return None
        return i, d[0], d[6], (e[0] | e[1] << 8) / 10, e[2]


class Robot:
    """50 Hz 제어 루프 + 상태 관리."""
    def __init__(self, bus, cal_file):
        self.bus, self.cal_file = bus, Path(cal_file)
        self.cal = json.loads(self.cal_file.read_text(encoding="utf-8")) if self.cal_file.exists() else {}
        self.lock = threading.RLock()
        self.models = {p.stem: Policy(p) for p in sorted((HERE / "models").glob("*.npz"))}
        if not self.models: sys.exit("models 폴더에 신경망 파일(.npz)이 없습니다")
        self.model = "v4_hard" if "v4_hard" in self.models else next(iter(self.models))
        self.mode, self.msg = "off", "힘 꺼짐. 센서만 읽는 중"
        self.connected = False; self.power = 100; self.getup = True; self.arm = True
        self.cmd = np.zeros(3); self.cmd_t = 0.0      # 화면 명령: 앞, 왼쪽, 왼쪽 돌기 (−1~1)
        self.speed = 0.5; self.cmd_now = np.zeros(3)
        self.raw = None; self.up = None; self.bias = np.zeros(3); self.w = np.zeros(3)
        self.last_act = np.zeros(10); self.target = np.zeros(10)
        self.q = np.zeros(10); self.dq = np.zeros(10); self.load = np.zeros(10)
        self.fail = 0; self.tilt_n = 0; self.k = 0; self.hz = 0.0; self.late = 0
        self.info = {}; self.log = None; self.logf = None; self.turn = None
        self.unreleased = []; self.why = ""; self.active = self.model; self.up_t = self.down_t = 0.0

    # ---------- 보정 ----------
    def cal_state(self):
        c = self.cal
        s = {"center": all(c.get(n, {}).get("center") is not None for n in NAMES),
             "pitch": all(c.get(NAMES[k], {}).get("direction") in (1, -1) for k in PITCH_SIGN),
             "side": c.get("side_air_ok", False) or all(c.get(NAMES[k], {}).get("direction") in (1, -1) for k in SIDE_SIGN),
             "imu": "R_sb" in c.get("imu", {}), "gyro": bool(c.get("imu", {}).get("gyro_ok"))}
        s["ready"] = all(v for k, v in s.items() if k != "side"); return s

    def save(self):
        tmp = self.cal_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cal, ensure_ascii=False, indent=2), encoding="utf-8"); tmp.replace(self.cal_file)

    def center_dir(self):
        c = np.array([self.cal.get(n, {}).get("center") or 2048 for n in NAMES], float)
        d = np.array([self.cal.get(n, {}).get("direction") or 1 for n in NAMES], float)
        return c, d

    def _direction(self, signs):
        weak = []
        for k, sgn in signs.items():
            delta = self.raw[0][k] - self.cal[NAMES[k]]["center"]
            if abs(delta) * 360 / 4096 < 8: weak.append(str(IDS[k])); continue
            self.cal[NAMES[k]]["direction"] = int(sgn * (1 if delta > 0 else -1))
        self.save(); return weak

    def calibrate(self, what):
        if self.mode != "off": return "먼저 힘을 끄세요"
        if self.raw is None or not self.connected: return "로봇이 연결되지 않았어요"
        acc = self.raw[4]
        if what == "zero":
            for k, n in enumerate(NAMES): self.cal.setdefault(n, {})["center"] = int(self.raw[0][k])
            self.save(); return "① 일자 자세 저장됨"
        if what in ("pitch", "side"):
            if not self.cal_state()["center"]: return "① 일자 자세부터 저장하세요"
            weak = self._direction(PITCH_SIGN if what == "pitch" else SIDE_SIGN)
            return (f"너무 조금 움직인 모터: {', '.join(weak)}번. 더 크게 움직이고 다시 누르세요" if weak
                    else ("② 앞뒤 관절 방향 저장됨" if what == "pitch" else "③ 좌우·비틀기 방향 저장됨"))
        n = np.linalg.norm(acc)
        spin = math.degrees(np.linalg.norm(np.radians(self.raw[3]) - self.bias))
        if what == "imu_up" and spin < 15 and not 0.8 < n < 1.2:
            k = self.cal.setdefault("imu", {}).get("acc_scale", 1.0)
            if 0.15 < n < 20:
                self.cal["imu"]["acc_scale"] = round(k / n, 5); acc = acc / n; n = 1.0
        if what in ("imu_up", "imu_front") and not (0.8 < n < 1.2 and spin < 15):
            return f"로봇이 흔들리고 있어요. 가만히 들고 다시 누르세요 (가속도 {n:.2f} g: 0.8~1.2 정상 · 회전 {spin:.1f} °/s: 15 미만 정상)"
        if what == "imu_up":
            self.cal["imu"] = {"up": (acc / n).round(4).tolist(), "acc_scale": self.cal.get("imu", {}).get("acc_scale", 1.0)}; self.up = None; self.save()
            return "ⓐ 똑바로 저장됨. 이제 라이다 쪽으로 30° 숙이고 ⓑ"
        if what == "imu_front":
            if "up" not in self.cal.get("imu", {}): return "ⓐ 부터 하세요"
            z = np.array(self.cal["imu"]["up"]); z /= np.linalg.norm(z); u = acc / n
            ang = math.degrees(math.acos(np.clip(u @ z, -1, 1)))
            if not 15 <= ang <= 60: return f"{ang:.0f}° 숙였어요. 30° 정도로 맞추고 다시 ⓑ"
            x = u - (u @ z) * z; x /= np.linalg.norm(x)
            self.cal["imu"].update(R_sb=np.stack([x, np.cross(z, x), z], 1).round(5).tolist(), gyro_ok=False)
            self.up = None; self.save(); return f"ⓑ 저장됨({ang:.0f}°). 이제 ⓒ 를 누르고 5초 안에 왼쪽으로 90° 돌리세요"
        if what == "side_ok":
            self.cal["side_air_ok"] = True; self.save()
            return "③ 공중 시험 OK 저장. 이제 바닥에서 '스스로 일어서서 시작' 을 켜고 힘 100% 로 할 수 있어요"
        if what == "imu_turn":
            if "R_sb" not in self.cal.get("imu", {}): return "ⓐⓑ 부터 하세요"
            self.turn = [time.perf_counter(), 0.0]; return "ⓒ 재는 중: 똑바로 든 채 왼쪽(위에서 보면 반시계)으로 90° 돌리세요"
        return "모르는 보정"

    # ---------- 센서 → 신경망 입력 ----------
    def sense(self, raw, dt):
        k = self.cal.get("imu", {}).get("acc_scale", 1.0)
        raw = (*raw[:4], np.asarray(raw[4]) * k)
        self.raw = raw; tick, vel, load, gyro, acc = raw
        c, d = self.center_dir()
        self.q = (tick - c) * d / TPR; self.dq = vel * d * VEL_UNIT; self.load = load * d / 1000
        R = np.array(self.cal.get("imu", {}).get("R_sb", np.eye(3)))
        g = np.radians(gyro)
        if self.mode == "off" and not self.turn and abs(np.linalg.norm(acc) - 1) < 0.06:
            e = np.linalg.norm(g - self.bias)
            if e < 0.05: self.bias += 0.02 * (g - self.bias)
            elif e < 0.6: self.bias += 0.004 * (g - self.bias)
        self.w = R.T @ (g - self.bias); a = R.T @ acc; n = np.linalg.norm(a)
        if self.up is None:
            if n > 0.3: self.up = a / n
        else:                                    # 자이로로 따라가고 가속도계로 천천히 바로잡기
            self.up = self.up - np.cross(self.w, self.up) * dt
            if 0.8 < n < 1.2: self.up = self.up + dt / 1.0 * (a / n - self.up)
            self.up /= np.linalg.norm(self.up)
        if self.turn:
            self.turn[1] += self.w[2] * dt
            deg = math.degrees(self.turn[1])
            if abs(deg) > 60 or time.perf_counter() - self.turn[0] > 6:
                self.turn = None
                ok = deg > 60; self.cal["imu"]["gyro_ok"] = ok; self.save()
                self.msg = ("ⓒ 확인됨: 기울기 센서 준비 끝" if ok else
                            f"ⓒ {deg:+.0f}° 로 측정됨. " + ("반대로 돌렸거나 센서 방향이 반대예요. ⓐ부터 다시 하세요" if deg < -60
                                                         else "덜 돌았어요. 다시 ⓒ"))

    def tilt(self):
        return 0.0 if self.up is None else math.degrees(math.acos(np.clip(self.up[2], -1, 1)))

    def command(self):
        """화면 명령(앞·왼쪽·왼쪽 돌기) → 학습 좌표 명령(+x = 집게 쪽). 천천히 변하게."""
        m = self.models[self.model].meta.get("limits")
        goal = np.zeros(3)
        if m and self.active == self.model and time.perf_counter() - self.cmd_t < 0.5:
            f, l, t = np.clip(self.cmd, -1, 1) * self.speed
            goal = np.array([-f * (m["front"] if f > 0 else m["back"]), -l * m["side"], t * m["turn"]])
        self.cmd_now = self.cmd_now + np.clip(goal - self.cmd_now, -DT * 1.0 * np.array([1, 1, 3]), DT * np.array([1, 1, 3]))
        return self.cmd_now

    def infer(self):
        p = self.models[self.active if self.mode == "policy" else self.first()]
        obs = np.concatenate([self.w, -self.up, self.q, self.dq, self.last_act, self.load, self.command()])[:p.n]
        return p(obs)

    def first(self):
        """처음에 조종할 신경망: 스스로 일어서기면 일어서기 전용(v4_hard)."""
        return "v4_hard" if self.getup and "v4_hard" in self.models else self.model

    def supervise(self, dt):
        """스스로 일어서기: 서면 고른 신경망으로, 넘어지면 일어서기 신경망으로. 8초 안에 못 서면 힘을 끈다."""
        standing = self.tilt() < 15 and np.abs(self.q[[2, 3, 4, 7, 8, 9]]).max() < 0.6
        if self.active == self.model and self.active != self.first(): standing = self.tilt() < 45
        self.up_t = self.up_t + dt if standing else 0.0
        self.down_t = 0.0 if self.up_t > 0.3 else self.down_t + dt
        if self.down_t > 8: self.stop("8초 안에 못 일어나서 힘을 껐어요"); return False
        if self.active != self.model and self.up_t > 1.0:
            self.active = self.model; self.msg = f"일어섰어요. 지금부터 {self.models[self.model].meta['title']}"
        elif self.active == self.model and self.active != self.first() and self.down_t > 0.1:
            self.active = self.first(); self.msg = "넘어져서 다시 일어서는 중"
        elif self.active == self.model == self.first():
            self.msg = "서 있어요" if self.up_t > 0.3 else "일어서는 중"
        return True

    # ---------- 힘 켜기 / 끄기 ----------
    def start(self):
        with self.lock:
            if self.mode != "off": return "이미 켜져 있어요"
            if not self.connected or self.raw is None: return "로봇이 연결되지 않았어요"
            s = self.cal_state()
            if not s["ready"]: return "보정이 끝나야 시작할 수 있어요 (아래 보정 표 확인)"
            if not s["side"] and (self.getup or self.power > 40):
                return "③ 을 건너뛰었으면 먼저 공중 시험: '스스로 일어서서 시작' 끄고 힘 40% 이하로 로봇을 들고 시작 → 이상 없으면 정지 후 [③ 공중 시험 OK]"
            if self.tilt() > 25 and not self.getup: return f"{self.tilt():.0f}° 기울어 있어요. 로봇을 똑바로 세우세요"
            if self.getup and "v4_hard" not in self.models: return "일어서기 신경망(v4_hard)이 없어요"
            t = self.raw[0]
            if (t < 0).any() or (t > 4095).any(): return "모터 각도가 범위를 벗어났어요"
            q0 = self.q
            if (q0 < LO - 0.2).any() or (q0 > HI + 0.2).any(): return "관절이 학습 범위 밖이에요. 다리를 편하게 펴 주세요"
            e = self.bus.torque_on(t, self.power, self.arm)
            if e: self.stop(e); return e
            self.q_start = self.q.copy(); self.t0 = time.perf_counter(); self.fail = self.tilt_n = 0
            self.last_act = np.zeros(10); self.cmd_now = np.zeros(3); self.active = self.first(); self.up_t = self.down_t = 0.0
            self.mode = "policy" if self.getup else "ramp"; self.open_log()
            self.msg = "스스로 일어서는 중" if self.getup else "3초 동안 일자 자세로 천천히 이동 중"; return self.msg

    def stop(self, why="정지: 힘을 껐어요"):
        with self.lock:
            self.mode = "off"; self.last_act = np.zeros(10); bad = []
            try: bad = self.bus.torque_off()
            except Exception: bad = IDS
            self.unreleased = bad; self.why = why if "끊" in why or "오류" in why else ""
            self.msg = why + (f" / ⚠️ 힘이 안 꺼진 모터 {bad}: 로봇 전원을 끄세요" if bad else "")
            if self.logf: self.logf.close(); self.log = self.logf = None
            return self.msg

    def after_connect(self):
        """다시 연결된 뒤: 못 끈 모터가 있으면 다시 끄고, 실제로 읽은 상태만 말한다."""
        why = f"{self.why} / " if self.why else ""; self.why = ""
        if self.unreleased: self.unreleased = self.bus.torque_off()
        on = self.bus.powered()
        return why + f"연결됨 ({self.bus.name}). " + (f"⚠️ 힘이 켜져 있거나 확인 안 되는 모터: {on}. [정지]를 누르거나 전원을 끄세요" if on else "모터 힘은 모두 꺼져 있어요")

    def open_log(self):
        d = HERE / "logs"; d.mkdir(exist_ok=True)
        self.logf = open(d / time.strftime(f"%Y%m%d_%H%M%S_{self.model}.csv"), "w", newline="")
        self.log = csv.writer(self.logf)
        self.log.writerow(["t", "mode", *[f"up{a}" for a in "xyz"], *[f"w{a}" for a in "xyz"], *[f"q_{n}" for n in NAMES],
                           *[f"target_{n}" for n in NAMES], *[f"load_{n}" for n in NAMES], "cmd_x", "cmd_y", "cmd_turn", "power"])

    # ---------- 한 번(0.02초) ----------
    def step(self, dt):
        raw = self.bus.read(); self.k += 1
        if raw is None:
            self.fail += 1
            if self.fail >= 8:
                if self.mode != "off": self.stop("통신이 끊겨서 멈췄어요")
                raise IOError("로봇 응답 없음")
            return
        self.fail = 0; self.sense(raw, dt)
        if self.up is None: return
        act = None
        if self.mode in ("off", "policy"): act = self.infer()
        if self.mode == "off":
            self.target = np.clip(act, LO, HI)      # 미리보기만, 보내지 않음
        else:
            limit = 45
            self.tilt_n = self.tilt_n + 1 if self.tilt() > limit else 0
            if self.tilt_n > 5 and not self.getup: self.stop(f"{limit}° 넘게 기울어서 힘을 껐어요"); return
            if self.mode == "ramp":
                s = min(1.0, (time.perf_counter() - self.t0) / 3.0)
                s2 = s * s * (3 - 2 * s); self.target = self.q_start * (1 - s2)
                if s >= 1:
                    self.last_act = self.target.copy(); self.mode = "policy"; self.msg = "신경망이 조종 중"
            else:
                if self.getup and not self.supervise(dt): return
                self.last_act = act; self.target = np.clip(act, LO, HI)
            c, d = self.center_dir()
            ok = self.bus.write(np.clip(np.round(c + self.target * d * TPR), 0, 4095))
            if not ok: self.fail += 1
            if self.log:
                self.log.writerow([round(time.perf_counter() - self.t0, 4), self.mode, *np.round(np.concatenate(
                    [self.up, self.w, self.q, self.target, self.load, self.cmd_now]), 4), self.power])
        if self.k % 5 == 0:
            h = self.bus.health(self.k // 5)
            if h:
                self.info[h[0]] = h[1:]
                if h[2]:
                    if self.mode != "off": self.stop(f"{h[0]}번 모터 오류({h[2]}): 과부하이거나 뜨거워요. 전원을 껐다 켜세요")
                elif self.mode != "off" and not h[1]: self.stop(f"{h[0]}번 모터가 스스로 꺼졌어요 (전원이 순간적으로 약해짐)")
                elif self.mode != "off" and h[4] >= 70: self.stop(f"{h[0]}번 모터가 {h[4]}°C 예요. 식혀 주세요")

    def loop(self):
        prev = time.perf_counter(); nxt = prev
        while True:
            if not self.connected:
                try:
                    with self.lock: self.bus.open()
                    self.connected = True; self.fail = 0; self.up = None
                    with self.lock: self.msg = self.after_connect()
                    prev = nxt = time.perf_counter()
                except Exception as e:
                    self.msg = f"연결 안 됨: {e}"; time.sleep(2); continue
            now = time.perf_counter(); dt = min(now - prev, 0.1); prev = now
            if dt > 0: self.hz = 0.95 * self.hz + 0.05 / dt
            try:
                with self.lock: self.step(dt)
            except Exception as e:
                if self.mode != "off": self.stop(f"오류로 멈춤: {e}")
                self.connected = False; self.raw = None; self.msg = f"연결 끊김: {e}"
                continue
            nxt += DT; left = nxt - time.perf_counter()
            if left < -DT: nxt = time.perf_counter(); self.late += 1
            else:
                if left > 0.003: time.sleep(left - 0.002)
                while time.perf_counter() < nxt: pass

    # ---------- 화면 ----------
    def state(self):
        p = self.models[self.model]; up = self.up if self.up is not None else np.array([0, 0, 1.0])
        v = [x[2] for x in self.info.values()]; t = [x[3] for x in self.info.values()]
        s = dict(sim=self.bus.sim, connected=self.connected, mode=self.mode, msg=self.msg, model=self.model,
                 models={k: m.meta for k, m in self.models.items()}, active=self.active, power=self.power, speed=self.speed, getup=self.getup, arm=self.arm,
                 cal=self.cal_state(), hz=round(self.hz, 1), late=self.late, tilt=round(self.tilt(), 1),
                 pitch=round(math.degrees(math.atan2(up[0], up[2])), 1), roll=round(math.degrees(math.atan2(up[1], up[2])), 1),
                 q=np.degrees(self.q).round(1).tolist(), target=np.degrees(self.target).round(1).tolist(),
                 load=(self.load * 100).round().tolist(), names=NAMES, ids=IDS,
                 cmd=[round(-self.cmd_now[0], 3), round(-self.cmd_now[1], 3), round(self.cmd_now[2], 3)],
                 volt=round(min(v), 1) if v else None, temp=max(t) if t else None, walk=bool(p.meta.get("limits")))
        if self.bus.sim: s["view"] = self.bus.view()
        return s

    def api(self, d):
        op = d.get("op")
        if op == "stop": return self.stop()
        if op == "cmd":
            v = np.array([float(x) for x in d["v"]][:3]);
            if v.shape == (3,) and np.isfinite(v).all(): self.cmd = np.clip(v, -1, 1); self.cmd_t = time.perf_counter()
            return ""
        if op == "speed": self.speed = float(np.clip(float(d["v"]), 0.1, 1)); return ""
        with self.lock:
            if op == "start": m = self.start()
            elif op == "cal": m = self.calibrate(d.get("what"))
            elif op == "power":
                self.power = int(np.clip(int(d["v"]), 10, 100)); m = f"힘 최대 {self.power}%"
                if self.mode != "off" and not self.bus.set_power(self.power): m = self.stop("힘 조절 실패로 멈췄어요")
            elif op in ("model", "getup", "arm"):
                if self.mode != "off": m = "먼저 힘을 끄세요"
                elif op == "model":
                    if d["v"] not in self.models: m = "없는 신경망"
                    else: self.model = d["v"]; m = f"신경망: {self.models[self.model].meta['title']}"
                else: setattr(self, op, bool(d["v"])); m = "설정 저장됨"
            elif op == "push" and self.bus.sim: self.bus.push(); m = "가상 로봇을 밀었어요"
            elif op == "reset" and self.bus.sim: self.stop(); self.bus.reset(); self.up = None; m = "가상 로봇을 다시 세웠어요"
            else: m = "모르는 명령"
            self.msg = m; return m


def serve(robot, port):
    page = (HERE / "page.html").read_bytes()
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def out(self, body, ctype, code=200):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

        def ok_host(self):
            if self.headers.get("Host") in hosts: return True
            self.out(b"forbidden", "text/plain", 403); return False

        def do_GET(self):
            if not self.ok_host(): return
            if self.path == "/": self.out(page, "text/html; charset=utf-8")
            elif self.path == "/state": self.out(json.dumps(robot.state(), ensure_ascii=False).encode(), "application/json")
            else: self.out(b"", "text/plain", 404)

        def do_POST(self):
            if not self.ok_host(): return
            if self.headers.get("X-Robot") != "1": self.out(b"forbidden", "text/plain", 403); return   # 다른 웹사이트가 못 누르게
            try:
                n = int(self.headers.get("Content-Length", 0)); d = json.loads(self.rfile.read(min(n, 4096)))
                m = robot.api(d); self.out(json.dumps({"msg": m}, ensure_ascii=False).encode(), "application/json")
            except Exception as e:
                self.out(json.dumps({"msg": f"오류: {e}"}, ensure_ascii=False).encode(), "application/json", 400)

    srv = None
    for p in [port] + [q for q in range(8095, 8121) if q != port]:   # 이미 쓰는 번호면 다음 번호로
        try: srv = ThreadingHTTPServer(("127.0.0.1", p), H); port = p; break
        except OSError: print(f"{p} 번은 다른 프로그램이 쓰고 있어서 다음 번호로", flush=True)
    if srv is None: raise SystemExit("8095~8120 이 모두 사용 중: 노트북을 다시 켜 보세요")
    hosts.clear(); hosts.update({f"localhost:{port}", f"127.0.0.1:{port}"})
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"브라우저에서 http://localhost:{port} 을 여세요. 끄려면 이 창에서 Ctrl+C", flush=True)
    return port


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true"); ap.add_argument("--com")
    ap.add_argument("--port", type=int); A = ap.parse_args()
    if A.sim:
        from sim_robot import SimBus
        bus = SimBus(lying=True); cal = HERE / "sim_calibration.json"
        cal.write_text(json.dumps(bus.true_cal(), indent=2), encoding="utf-8")
    else:
        bus, cal = RealBus(A.com), HERE / "calibration.json"
        if sys.platform == "win32":
            import ctypes; ctypes.windll.winmm.timeBeginPeriod(1)    # 윈도우 타이머를 1 ms 로
    robot = Robot(bus, cal); port = serve(robot, A.port or (8093 if A.sim else 8095))
    if not A.sim:
        import webbrowser; webbrowser.open("http://localhost:%d" % port)
    try: robot.loop()
    except KeyboardInterrupt: pass
    finally:
        if robot.mode != "off" or bus.armed: print(robot.stop("프로그램 종료: 힘을 껐어요"))
        bus.close()


if __name__ == "__main__":
    main()
