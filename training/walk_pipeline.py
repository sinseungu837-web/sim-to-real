"""보행 학습 자동 진행기 (10분마다 cron 이 깨움 → 이미 돌고 있으면 바로 끝남).

walk_plan.json 의 단계를 순서대로:
  1) 설정 비교(tune): 학습 설정 몇 가지를 짧게 동시에 학습 → 평가 → 가장 좋은 설정 선택
  2) 본 학습: 가장 좋은 설정으로, 이전 단계 최고 모델에서 이어서
  3) 평가(마지막·500 전·1000 전 저장본) → 최고를 best/<단계>.pt 로 저장, 점수는 best/walk_stages.json
  4) 필요 없는 중간 저장본 정리 (1000번마다 + 후보만 남김) → 용량 절약
GPU/PC가 꺼졌다 켜지면: 하다 만 학습을 마지막 저장본부터 남은 횟수만큼 이어서 한다.
"ready": false 인 단계에서 멈춤 (설정을 만든 뒤 true 로 바꾸면 다음 깨어날 때 이어서 진행).
"""
import fcntl, json, re, shutil, subprocess, sys, time, os
from pathlib import Path

HOME = Path.home() / "ostrich_rl"; LOGS = HOME / "ostrich_logs"; BEST = LOGS / "best"; MJ = HOME / "mjlab"
EXP = "ostrich_walk"; PY = str(MJ / ".venv/bin/python"); TRAIN = str(MJ / ".venv/bin/train")
ENV = dict(os.environ, MUJOCO_GL="disable"); SJ = BEST / "walk_stages.json"


def log(m):
  line = time.strftime("%m-%d %H:%M:%S ") + m; print(line, flush=True)
  with open(LOGS / "walk_pipeline.log", "a") as f: f.write(line + "\n")


def book():
  for _ in range(5):
    try: return json.loads(SJ.read_text()) if SJ.exists() else {}
    except json.JSONDecodeError: time.sleep(1)
  bak = SJ.with_suffix(".json.bak")
  return json.loads(bak.read_text()) if bak.exists() else {}


def save_book(b):
  tmp = SJ.with_suffix(".json.tmp"); tmp.write_text(json.dumps(b, ensure_ascii=False, indent=2))
  if SJ.exists(): shutil.copy2(SJ, SJ.with_suffix(".json.bak"))
  os.replace(tmp, SJ)


def update_book(fn):
  """잠금을 잡고 읽기→고치기→쓰기 (동시 실행 안전)."""
  with open(LOGS / ".walk_book.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    b = book(); fn(b); save_book(b); return b
def run_dir(rn):
  ds = sorted((LOGS / EXP).glob(f"*_{rn}")); return ds[-1] if ds else None
def ckpts(d): return sorted(d.glob("model_*.pt"), key=num) if d else []
def num(p): return int(p.stem.split("_")[1])
def running(rn):
  return bool(subprocess.run(["pgrep", "-f", f"run-name {rn}( |$)"], capture_output=True, text=True).stdout.strip())


def train(rn, task, envs, iters, start_ckpt, extra=()):
  args = [TRAIN, task, "--env.scene.num-envs", str(envs), "--agent.max-iterations", str(iters),
          "--agent.run-name", rn, "--log-root", str(LOGS), *extra]
  if start_ckpt:
    args += ["--agent.resume", "True", "--agent.load-run", re.escape(start_ckpt.parent.name),
             "--agent.load-checkpoint", re.escape(start_ckpt.name)]
  return subprocess.Popen(args, cwd=MJ, env=ENV, stdout=open(LOGS / f"{rn}_train.txt", "a"), stderr=subprocess.STDOUT)


def run_to(rn, task, envs, total_iters, start_ckpt, extra=()):
  """rn 학습을 start_ckpt 에서 '총 total_iters 번'까지. 끊겼으면 마지막 저장본에서 남은 만큼."""
  while running(rn): time.sleep(60)
  key = f"_target_{rn}"
  t0 = (num(start_ckpt) if start_ckpt else 0) + total_iters
  target = update_book(lambda b: b.setdefault(key, t0))[key]
  for _ in range(5):  # 최대 5번 다시 시도 (GPU 메모리 부족 등)
    cs = ckpts(run_dir(rn))
    last = num(cs[-1]) if cs else None
    if last is not None and last >= target - 2: return cs[-1]
    frm = cs[-1] if cs else start_ckpt
    left = target - (num(frm) if frm else 0)
    log(f"[{rn}] 학습 {'이어서 ' if cs else ''}시작: {num(frm) if frm else 0} → {target} ({envs}대)")
    p = train(rn, task, envs, left, frm, extra); p.wait()
    if p.returncode != 0:
      tail = (LOGS / f"{rn}_train.txt").read_text(errors="ignore")[-5000:]
      if "out of memory" in tail or "Failed to allocate" in tail:
        envs = max(1024, envs // 2); log(f"[{rn}] GPU 메모리 부족 → {envs}대로 줄여 다시")
      else:
        log(f"[{rn}] 학습 오류 (코드 {p.returncode}) → 1분 뒤 다시"); time.sleep(60)
  cs = ckpts(run_dir(rn))
  if cs and num(cs[-1]) >= target - 2: return cs[-1]
  log(f"[{rn}] 5번 시도해도 못 끝냄 → 멈춤 (10분 뒤 자동 재시도)"); return None


def evaluate(task, ck, n=512, dirs=False):
  if dirs:  # 방향별 달성률로 채점 (앞·뒤·옆·회전을 따로 재서 평균)
    r = subprocess.run([PY, str(HOME / "eval_dirs.py"), "--task", task, str(ck)], cwd=MJ, env=ENV, capture_output=True, text=True)
    m = re.search(r"DIRS (\{.*\})", r.stdout)
    if not m: log(f"  평가 실패 {ck.name}: {r.stderr[-200:]}"); return None
    res = json.loads(m.group(1)); log(f"  {ck.parent.name[-22:]}/{ck.name}: 방향 달성률 {res['score']}"); return res
  r = subprocess.run([PY, str(HOME / "eval_walk.py"), "--task", task, "--n", str(n), str(ck)],
                     cwd=MJ, env=ENV, capture_output=True, text=True)
  m = re.search(r"RESULT (\{.*\})", r.stdout)
  if not m: log(f"  평가 실패 {ck.name}: {r.stderr[-200:]}"); return None
  res = json.loads(m.group(1))
  log(f"  {ck.parent.name[-22:]}/{ck.name}: 서 있음 {res['up_pct']}% · 속도오차 {res['track_err_mps']} · "
      f"넘어짐 {res['falls_per_min']}/분 · 최고 {res['max_fwd_speed_mps']} m/s → 점수 {res['score']}")
  return res


def prune(d, keep):
  for c in ckpts(d)[:-1]:
    if c not in keep and num(c) % 1000 != 0: c.unlink()


def fresh_start(ck, nm, floor=0.2):
  """새 단계 시작 전: 탐색 폭(행동 잡음)이 너무 줄었으면 floor 로 올린 복사본을 시작점으로 (W1 실패 원인 방지)."""
  d = LOGS / EXP / f"2000-01-01_00-00-00_start-{nm}"; d.mkdir(parents=True, exist_ok=True)
  out = d / ck.name
  if not out.exists():
    code = ("import torch,sys;c=torch.load(sys.argv[1],map_location='cpu',weights_only=False);"
            "s=c['actor_state_dict']['distribution.std_param'];print(round(s.mean().item(),3));"
            f"s.clamp_(min={floor});torch.save(c,sys.argv[2])")
    r = subprocess.run([PY, "-c", code, str(ck), str(out)], capture_output=True, text=True)
    if r.returncode != 0: log(f"[{nm}] 시작점 복사 실패 → 원본 사용"); return ck
    log(f"[{nm}] 탐색 폭 확인: {r.stdout.strip()} → 최소 {floor} 로 맞춤")
  return out


def stage(st, prev, prev_args=()):
  b = book(); nm = st["name"]
  if nm in b and Path(b[nm].get("source", "")).exists():
    return Path(b[nm]["source"])
  if prev and "init_from" not in str(prev):
    prev = fresh_start(prev, nm)
  extra, start = list(prev_args), prev
  if st.get("tune"):
    tk = f"_tune_{nm}"
    if tk not in b:
      procs = []
      for v in st["tune"]:
        rn = f"{nm}_t_{v['id']}"
        procs.append(subprocess.Popen([sys.executable, "-c",
          f"import walk_pipeline as w; from pathlib import Path; "
          f"w.run_to({rn!r}, {st['task']!r}, {st['tune_envs']}, {st['tune_iters']}, Path({str(prev)!r}), {v['args']!r})"],
          cwd=HOME))
        time.sleep(30)
      for p in procs: p.wait()
      res = {}
      for v in st["tune"]:
        cs = ckpts(run_dir(f"{nm}_t_{v['id']}"))
        if cs:
          r = evaluate(st["task"], cs[-1])
          if r: res[v["id"]] = dict(r, ckpt=str(cs[-1]), args=v["args"])
        d = run_dir(f"{nm}_t_{v['id']}")
        if d: prune(d, set(cs[-1:]))
      if not res: log(f"[{nm}] 설정 비교 실패 → 기본 설정으로"); res = {"base": dict(score=0, ckpt=str(prev), args=[])}
      win = max(res, key=lambda k: res[k]["score"])
      update_book(lambda b: b.__setitem__(tk, dict(results=res, winner=win)))
      log(f"[{nm}] ✅ 설정 비교 1등: {win} (점수 {res[win]['score']})")
    w = book()[tk]; extra = w["results"][w["winner"]]["args"]; start = Path(w["results"][w["winner"]]["ckpt"])
  iters = st["iters"] - (st.get("tune_iters", 0) if st.get("tune") else 0)
  last = run_to(nm, st["task"], st["envs"], iters, start, extra)
  if last is None: log(f"[{nm}] 학습 실패 → 멈춤"); return None
  cs = ckpts(run_dir(nm)); L = num(cs[-1])
  cands = sorted({min(cs, key=lambda c: abs(num(c) - t)) for t in (L, L - 500, L - 1000)}, key=num)
  res = [(r["score"], str(c), r) for c in cands if (r := evaluate(st["task"], c, dirs=st.get("eval") == "dirs"))]
  if not res: log(f"[{nm}] 평가 실패 → 멈춤"); return None
  res.sort(key=lambda x: x[0], reverse=True); bestc = Path(res[0][1])
  dst = BEST / f"{nm}.pt"; shutil.copy2(bestc, dst)
  ent = dict(best_model=str(dst), source=str(bestc), eval=res[0][2], tune_args=extra,
             candidates=[x[2] for x in res], time=time.strftime("%Y-%m-%d %H:%M"))
  update_book(lambda b: b.__setitem__(nm, ent))
  prune(run_dir(nm), {Path(x[1]) for x in res})
  log(f"[{nm}] ✅ 최고: {bestc.parent.name}/{bestc.name} → best/{dst.name} (점수 {res[0][0]})")
  return bestc


def main():
  lock = open(LOGS / ".walk_pipeline.lock", "w")
  try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError: return  # 이미 돌고 있음
  plan = json.loads((HOME / "walk_plan.json").read_text())
  prev = LOGS / plan["init"]; args = []
  for st in plan["stages"]:
    if not st.get("ready"):
      if book().get("_waiting") != st["name"]:
        log(f"[{st['name']}] 설정 준비 중 → 여기서 대기"); update_book(lambda b: b.__setitem__("_waiting", st["name"]))
      return
    if st.get("from"):  # 바로 앞 단계 대신 정한 단계의 최고 모델에서 시작
      src = book().get(st["from"], {}).get("source")
      if not src: log(f"[{st['name']}] 시작 모델 {st['from']} 없음 → 멈춤"); return
      prev = Path(src)
    prev = stage(st, prev, args)
    if prev is None: return
    args = book()[st["name"]].get("tune_args", [])
  if book().get("_waiting") != "ALL_DONE":
    log("보행 계획 전부 끝"); update_book(lambda b: b.__setitem__("_waiting", "ALL_DONE"))


if __name__ == "__main__":
  try:
    main()
  except Exception as e:
    import traceback
    log(f"⚠️ 진행기 오류: {type(e).__name__}: {e} → 10분 뒤 자동 재시도")
    traceback.print_exc()
