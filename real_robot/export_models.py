"""best/*.pt → laptop_robot/models/*.npz (학습 PC에서 실행: mjlab/.venv/bin/python laptop_robot/export_models.py)"""
import json, sys
from pathlib import Path
import numpy as np, torch

H = Path(__file__).resolve().parent; BEST = H.parent / "ostrich_logs/best"; OUT = H / "models"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(H))
from robot_run import Policy

M = {  # limits = 학습에서 연습한 속도 (m/s, rad/s). front = 라이다 쪽, back = 집게 쪽
    "v4_hard": dict(order=1, title="서기·일어서기 (첫 시험용)"),
    "W1_flat_v2": dict(order=2, title="평지 걷기 (느림)", limits=dict(front=.15, back=.3, side=.1, turn=.6)),
    "W7_front": dict(order=3, title="평지 걷기 (라이다 쪽 앞으로)", limits=dict(front=.35, back=.3, side=.2, turn=1.2)),
    "W5_speed": dict(order=4, title="평지 빠른 걸음", limits=dict(front=.3, back=.6, side=.2, turn=1.2)),
    "W3_terrain": dict(order=5, title="계단·경사 (실험용)", limits=dict(front=.2, back=.45, side=.15, turn=1.0)),
    "W4_all": dict(order=6, title="종합 (실험용)", limits=dict(front=.6, back=.6, side=.15, turn=1.2)),
    "W6_efficient": dict(order=7, title="종합 + 에너지 절약 (실험용)", limits=dict(front=.6, back=.6, side=.15, turn=1.2)),
}
for n, meta in M.items():
    f = BEST / f"{n}.pt"
    if not f.exists(): print("없음", n); continue
    s = torch.load(f, map_location="cpu", weights_only=False)["actor_state_dict"]
    a = dict(mean=s["obs_normalizer._mean"][0], std=s["obs_normalizer._std"][0])
    for k in range(4): a[f"W{k}"], a[f"b{k}"] = s[f"mlp.{2*k}.weight"], s[f"mlp.{2*k}.bias"]
    np.savez(OUT / f"{n}.npz", meta=json.dumps(meta, ensure_ascii=False), **{k: v.double().numpy() for k, v in a.items()})
    p = Policy(OUT / f"{n}.npz"); x = torch.randn(50, p.n) * a["std"] + a["mean"]
    y = (x - a["mean"]) / (a["std"] + .01)
    for k in range(4):
        y = torch.nn.functional.linear(y, a[f"W{k}"], a[f"b{k}"]); y = torch.nn.functional.elu(y) if k < 3 else y
    err = max(np.abs(p(xx.double().numpy()) - yy.numpy()).max() for xx, yy in zip(x, y))
    print(f"{n}: 입력 {p.n}개, 원본과 차이 {err:.1e}"); assert err < 1e-3
