"""실물 관절 범위 재기 (노트북에서 실행). 모터를 아주 느리고 약하게 움직여 관절 끝을 찾는다.

  python measure_range.py          → 결과: joint_range.json, logs/range_YYYYMMDD_HHMMSS.csv

준비: 로봇을 공중에 들거나 매달아서 다리가 아무것에도 닿지 않게. robot_run.py 창은 꺼 둘 것.
안전
  - 속도: 약 11°/s (모터 최저 수준), 힘: 최대의 25%
  - 관절이 목표를 못 따라가거나(막힘) 부하가 25%를 넘으면 그 자리에서 멈추고 '끝'으로 기록
  - 관절 하나마다 Enter 를 눌러야 움직임. Ctrl+C 를 누르면 언제든 즉시 힘이 꺼짐
"""
import json, math, sys, time
from pathlib import Path

import numpy as np

from robot_run import HERE, IDS, NAMES, TPR, RealBus

DEG = 4096 / 360
PWM = int(885 * 0.25)        # 힘 25%
PROF_VEL = 8                 # 8 × 0.229 rpm ≈ 11°/s
STEP = 2.0                   # 한 번에 2°씩 목표를 옮김
STALL = 5.0                  # 목표와 5° 넘게 벌어지면 막힌 것
LOAD_MAX = 250               # 부하 25% (0.1% 단위)
CAP = {"hip_yaw": 60, "hip_roll": 60, "hip_pitch": 150, "knee_pitch": 160, "ankle_pitch": 120}  # 이 이상은 시도 안 함


def s(v, n): return v - (1 << n) if v >= (1 << (n - 1)) else v


def read(bus):
    for _ in range(5):
        if bus.rd.txRxPacket() == 0 and all(bus.rd.isAvailable(i, 126, 10) for i in IDS):
            load = np.array([s(bus.rd.getData(i, 126, 2), 16) for i in IDS], float)
            tick = np.array([s(bus.rd.getData(i, 132, 4), 32) for i in IDS], float)
            return tick, load
        time.sleep(0.01)
    raise IOError("모터 읽기 실패: 케이블·전원 확인")


def main():
    cal_file = HERE / "calibration.json"
    cal = json.loads(cal_file.read_text(encoding="utf-8")) if cal_file.exists() else {}
    if not all(cal.get(n, {}).get("center") for n in NAMES):
        sys.exit("① 일자 자세 보정이 없어요. robot_run.py 에서 ①②를 먼저 하세요")
    c = np.array([cal[n]["center"] for n in NAMES], float)
    d = np.array([cal[n].get("direction") or 1 for n in NAMES], float)

    bus = RealBus(); bus.open(); print("연결:", bus.name)
    eep = {}
    for i in IDS:
        if bus._r(i, 11, 1) != 3: sys.exit(f"{i}번 모터가 위치 모드가 아니에요")
        mx, mn = bus._r(i, 48, 4), bus._r(i, 52, 4)
        eep[i] = (mn if mn is not None else 0, mx if mx is not None else 4095)
    logp = HERE / "logs" / time.strftime("range_%Y%m%d_%H%M%S.csv"); logp.parent.mkdir(exist_ok=True)
    log = open(logp, "w", encoding="utf-8"); log.write("t,joint,goal_deg," + ",".join(f"q_{n}" for n in NAMES) + "," + ",".join(f"load_{n}" for n in NAMES) + "\n")
    t0 = time.time()

    def q_deg(tick): return (tick - c) * d / DEG

    def goal_ticks(k, deg):
        t = c[k] + d[k] * deg * DEG
        lo, hi = eep[IDS[k]]
        return int(np.clip(round(t), max(0, lo), min(4095, hi))), not (max(0, lo) <= t <= min(4095, hi))

    def put(k, tick): bus._w(IDS[k], 116, int(tick), 4)

    rp = HERE / "joint_range.json"   # 전에 잰 값은 남기고, 이번에 잰 관절만 바꿈
    result = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    if result: print("전에 잰 관절:", ", ".join(result), "(건너뛰면 그 값이 그대로 남아요)")
    try:
        tick, _ = read(bus)
        for k, i in enumerate(IDS):   # 지금 자세를 목표로 넣고, 느리고 약하게 설정한 뒤 힘 켜기
            ok = (bus._w(i, 64, 0, 1) and bus._w(i, 100, PWM, 2) and bus._w(i, 84, 400, 2) and bus._w(i, 108, 2, 4)
                  and bus._w(i, 112, PROF_VEL, 4) and bus._w(i, 116, int(tick[k]), 4) and bus._w(i, 64, 1, 1))
            if not ok: raise IOError(f"{i}번 모터 설정 실패")
            bus.armed.append(i)
        input("\n로봇을 공중에 들고 다리가 아무것에도 안 닿게 하세요. 준비되면 Enter (모든 관절이 천천히 0°로 펴짐) ")
        for k in range(10): put(k, goal_ticks(k, 0.0)[0])
        time.sleep(0.5)
        while True:
            tick, load = read(bus)
            if np.abs(q_deg(tick)).max() < 3 or time.time() - t0 > 30: break
            time.sleep(0.1)

        for k, n in enumerate(NAMES):
            done = " (이미 잼 → s 로 건너뛰어도 됨)" if n in result else ""
            ans = input(f"\n[{k+1}/10] {n} ({IDS[k]}번) 를 잴게요{done}. Enter = 시작, s = 건너뛰기 ").strip().lower()
            if ans == "s": continue
            kind = n.split("_", 1)[1]; ends = {}
            for sign in (+1, -1):
                goal, why = 0.0, "최대 시도각"
                while abs(goal) < CAP[kind]:
                    goal += sign * STEP
                    gt, clamped = goal_ticks(k, goal)
                    put(k, gt)
                    t1 = time.time()
                    while True:
                        time.sleep(0.03)
                        tick, load = read(bus); q = q_deg(tick)
                        log.write(f"{time.time()-t0:.3f},{n},{goal:.1f}," + ",".join(f"{x:.2f}" for x in q) + "," + ",".join(f"{x:.0f}" for x in load) + "\n")
                        err = abs(goal - q[k])
                        if err < 1.0 or time.time() - t1 > 1.2: break
                    if abs(load[k]) > LOAD_MAX: why = "부하 25% 넘음"; break
                    if err > STALL: why = "막힘(부품에 닿음)"; break
                    if clamped: why = "모터 설정 한계(EEPROM)"; break
                put(k, tick[k])           # 지금 자리에서 멈춰 힘 빼기
                time.sleep(0.2)
                ends[sign] = (round(float(q[k]), 1), why)
                print(f"   {'+' if sign > 0 else '-'} 방향 끝: {q[k]:6.1f}°  ({why})")
                put(k, goal_ticks(k, 0.0)[0])  # 0°로 천천히 돌아오기
                t1 = time.time()
                while time.time() - t1 < 15:
                    tick, load = read(bus)
                    if abs(q_deg(tick)[k]) < 2: break
                    time.sleep(0.1)
            if ends:
                result[n] = {"min_deg": ends.get(-1, (None,))[0], "max_deg": ends.get(1, (None,))[0],
                             "why_min": ends.get(-1, (None, ""))[1], "why_max": ends.get(1, (None, ""))[1]}
                rp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except KeyboardInterrupt:
        print("\nCtrl+C: 멈춤")
    finally:
        bad = bus.torque_off(); log.close(); bus.close()
        print("힘 끔" + (f" (안 꺼진 모터: {bad} → 로봇 전원을 끄세요)" if bad else ""))
    print("\n결과 (학습과 같은 각도 기준, 0° = 일자)")
    for n, r in result.items():
        print(f"  {n:15s} {r['min_deg']!s:>7}° ~ {r['max_deg']!s:>6}°   ({r['why_min']} / {r['why_max']})")
    print(f"\n저장: {HERE / 'joint_range.json'}\n기록: {logp}\n두 파일을 VSCode 의 ostrich/laptop_robot 폴더에 끌어다 놓아 주세요.")


if __name__ == "__main__":
    main()
