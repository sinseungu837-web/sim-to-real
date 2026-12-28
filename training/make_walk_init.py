"""서기 최종 모델(v4_hard)에 '명령' 입력 3칸을 0 으로 이어 붙여 보행 학습 시작점으로 만든다.
가중치가 0 이라 처음엔 서기 모델과 똑같이 행동하고, 학습하면서 명령을 쓰는 법을 배운다."""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
add = int(sys.argv[3]) if len(sys.argv) > 3 else 3
std = float(sys.argv[4]) if len(sys.argv) > 4 else None  # 탐색 폭(행동 잡음) 다시 설정
c = torch.load(src, map_location="cpu", weights_only=False)
shapes = {}
for net in (("actor_state_dict", "critic_state_dict") if add else ()):
  sd = c[net]
  w = sd["mlp.0.weight"]; n_in = w.shape[1]; shapes[(w.shape[0], n_in)] = add
  sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], add)], 1)
  sd["obs_normalizer._mean"] = torch.cat([sd["obs_normalizer._mean"], torch.zeros(1, add)], 1)
  sd["obs_normalizer._var"] = torch.cat([sd["obs_normalizer._var"], torch.ones(1, add)], 1)
  sd["obs_normalizer._std"] = torch.cat([sd["obs_normalizer._std"], torch.ones(1, add)], 1)
for st in c["optimizer_state_dict"]["state"].values():
  for k in ("exp_avg", "exp_avg_sq"):
    t = st.get(k)
    if t is not None and t.dim() == 2 and tuple(t.shape) in shapes:
      st[k] = torch.cat([t, torch.zeros(t.shape[0], add)], 1)
c["iter"] = 0
if std is not None:
  c["actor_state_dict"]["distribution.std_param"].fill_(std)
torch.save(c, dst)
print("ok", "std", c["actor_state_dict"]["distribution.std_param"][:3].tolist(), {k: tuple(v["mlp.0.weight"].shape) for k, v in c.items() if k.endswith("state_dict") and "mlp.0.weight" in v})
