"""안전 일어나기 S1 → S2 → 걷기 시작점(S_init). cron 이 10분마다 실행 (자동 재개).
끊기면 마지막 저장본에서 이어서, GPU 메모리 부족이면 대수를 반으로 (walk_pipeline.run_to 그대로 사용).
S_init 이 생기면 walk_pipeline 이 S_W1 ~ S_W8 을 이어서 학습."""
import fcntl, subprocess
import walk_pipeline as w

w.EXP = "ostrich_safe"


def main():
  lock = open(w.LOGS / ".safe_chain.lock", "w")
  try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError: return
  if "S_init" in w.book(): return
  # 12-28: 처음부터는 11.9% 실패 → 예전에 성공한 v4_hard 신경망에서 시작해 안전 조건으로 다듬기
  base = w.LOGS / w.EXP / "2026-12-28_00-00-00_from_v4_hard" / "model_8998.pt"
  s1 = w.run_to("safe_getup", "Ostrich-Safe-GetUp", 4096, 3000, base)
  if s1 is None: return
  s2 = w.run_to("safe_hard", "Ostrich-Safe-Hard", 4096, 2000, s1)
  if s2 is None: return
  init = w.LOGS / "ostrich_walk" / "2026-12-28_00-00-00_init_from_S2" / "model_0.pt"
  init.parent.mkdir(parents=True, exist_ok=True)
  r = subprocess.run([w.PY, str(w.HOME / "make_walk_init.py"), str(s2), str(init), "3", "0.35"], capture_output=True, text=True)
  if r.returncode != 0: w.log(f"[S_init] 시작점 만들기 실패: {r.stderr[-300:]}"); return
  w.update_book(lambda b: b.__setitem__("S_init", dict(source=str(init), from_ckpt=str(s2), note="안전 일어나기 S2 → 걷기 시작점")))
  w.log(f"[S_init] 안전 일어나기 끝 ({s2.parent.name}/{s2.name}) → 안전 걷기 S_W1 부터 시작")


if __name__ == "__main__":
  try: main()
  except Exception as e:
    import traceback; w.log(f"⚠️ 안전 일어나기 진행기 오류: {type(e).__name__}: {e} → 10분 뒤 자동 재시도"); traceback.print_exc()
