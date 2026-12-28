<div align="center">

# 🦿 ShiftOstrich 이족 로봇 강화학습

**스스로 일어서기 → 균형 잡기 → 걷기 → 실물 적용**

🌐 **[웹페이지로 보기](https://sinseungu837-web.github.io/sim-to-real/)** · 📝 [업데이트 기록](CHANGELOG.md)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo_Warp-mjlab_1.6-0B6E99)
![RL](https://img.shields.io/badge/RL-PPO_(rsl__rl)-6A4CE2)
![GPU](https://img.shields.io/badge/GPU-RTX_5070-76B900?logo=nvidia&logoColor=white)

<table>
<tr>
<td align="center"><img src="figures/sim_getup.gif" width="380"><br><sub><b>어떤 자세로 넘어져도 스스로 일어서기</b><br>안전 재학습본 · 시뮬레이션 100% 성공</sub></td>
<td align="center"><img src="figures/sim_walk.gif" width="380"><br><sub><b>명령 방향으로 걷기</b> (예전 빠른 버전 W8)<br>초록 화살표 = 명령, 파란 화살표 = 실제 속도</sub></td>
</tr>
</table>

| 🧍 일어서기 성공률 | 🛡️ 밀어도 버팀 | ⏱️ 일어서는 시간 | 🔧 실측 관절 범위 반영 |
|:---:|:---:|:---:|:---:|
| **100%** | **99.8%** | **0.92 s** | **10관절 전부** |

</div>

<details>
<summary><b>📑 목차</b></summary>

1. [로봇](#1-로봇)
2. [학습 및 구동 환경](#2-학습-및-구동-환경)
3. [진행 과정](#3-진행-과정)
4. [실물 시험에서 발견한 문제](#4-실물-시험에서-발견한-문제)
5. [안전 재학습](#5-안전-재학습)
6. [걷기 결과](#6-걷기-결과)
7. [폴더 구조](#7-폴더-구조)
8. [다음 할 일](#8-다음-할-일)

</details>

> **English summary.** Reinforcement learning (PPO, MuJoCo Warp / mjlab) for a 1.6 kg, 33 cm bipedal robot with 10 leg joints driven by Dynamixel servos. One policy learns to stand up from any fallen pose, balance under pushes, and walk on flat ground, bumps and rough terrain. The policy was deployed on the real robot through a 50 Hz laptop runner. The first real test exposed a sim-to-real gap: the policy commanded angles beyond the joints' real reach at full motor speed. I measured every joint's real range on the hardware, added self-collision of the legs against the body, modelled the gripper arm's shifting center of mass, and retrained. From scratch the constrained task failed (11.9% stand-up). Fine-tuning the earlier policy under the new constraints reached 100% stand-up in simulation.

---

## 1. 로봇

| 항목 | 내용 |
|---|---|
| 크기·무게 | 키 약 33 cm, 무게 1.63 kg (팔 0.35 kg 포함) |
| 다리 | 한쪽 5관절 × 2: 엉덩이 비틀기(yaw)·옆(roll)·앞뒤(pitch), 무릎, 발목. 다리 끝에 바퀴 모터 1개씩 |
| 모터 | Dynamixel XL430 (다리, 정지 토크 약 1.4 N·m, 최고 약 6 rad/s). 팔은 XL430·XM430·XL330 |
| 팔 | 4관절과 집게 1개. 학습에서는 팔을 고정하고, 팔 자세에 따라 무게중심이 바뀌는 것을 무작위로 흉내 냄 |
| 센서 | IMU(기울기·회전 속도), 모터 각도·부하. 카메라나 LiDAR는 쓰지 않음 |
| 제어 | 노트북 USB로 50 Hz 위치 명령 (학습한 신경망을 노트북에서 실행) |

방향 기준: LiDAR가 있는 쪽이 앞, 집게 팔이 있는 쪽이 뒤.

> 로봇 하드웨어와 3D 모델 파일은 이 저장소에 없어요. 이 저장소는 그 로봇으로 직접 진행한 **강화학습과 실물 적용 작업**만 정리한 것이에요.

## 2. 학습 및 구동 환경

| 구분 | 내용 |
|---|---|
| 시뮬레이터 | [mjlab](https://github.com/mujocolab/mjlab) 1.6.0 (MuJoCo Warp 4.0.1, GPU 병렬 물리) |
| 강화학습 | rsl_rl 5.5.2, PPO |
| 딥러닝 | PyTorch 2.14, Python 3.13 |
| GPU | NVIDIA GeForce RTX 5070 (12 GB) 1장 |
| 병렬 환경 | 로봇 4096대를 동시에 시뮬레이션 (GPU 메모리가 부족하면 자동으로 줄임) |
| 제어 주기 | 50 Hz (물리 0.005 s × 4) |
| 신경망 | 행동(actor)·가치(critic) 모두 128-128-128, ELU |
| 관찰값 | 실물에서도 얻을 수 있는 값만 사용: 기울기, 회전 속도, 관절 각도·속도, 직전 명령, 걷기 명령 |
| 행동 | 다리 10관절의 목표 각도 |
| 실물 구동 | Windows 노트북, Python. 신경망을 numpy로 변환해서 실행 (`real_robot/`) |

## 3. 진행 과정

| 단계 | 한 일 | 배운 점 |
|---|---|---|
| ① 서기 | 서 있는 자세 최적화와 밀기 시험 | 곧게 선 자세가 이미 가장 안정적. 앞뒤로 버티는 한계는 발 길이에서 정해짐 |
| ② 일어서기 v1 | 어떤 자세로 넘어져도 일어서기 | 관절이 약 20 rad/s로 움직임. 실물 모터(약 6 rad/s)로는 불가능 |
| ③ 일어서기 v2~v4 | DC 모터 모델(토크-속도 한계), 통신 지연, 질량·마찰 무작위화, 밀기, 다리끼리 충돌 추가 | 사실적인 모터 모델을 넣어도 100% 일어서기 유지 (약 0.8초) |
| ④ 걷기 W1~W8 | 일어서기 신경망을 이어받아 평지 → 속도 → 울퉁불퉁한 땅 → 턱 → 종합 → 앞방향 → 빠르게 | 단계마다 학습 설정 3개를 짧게 비교해서 가장 좋은 것으로 길게 학습 (자동) |
| ⑤ 실물 시험 | 노트북 실행기 제작, 보정, 실물에서 일어서기 | **시뮬레이션과 차이 발견** (아래 4장) |
| ⑥ 실물 관절 범위 측정 | 저속·저출력으로 관절을 하나씩 막힐 때까지 움직여 측정하는 프로그램 제작 | 시뮬레이션의 허용 범위가 실물보다 넓었음 |
| ⑦ 안전 재학습 | 측정한 범위, 몸통 충돌, 집게 무게중심, 실물 최고 속도를 반영 | 처음부터 학습하면 실패. 기존 신경망을 이어받으면 성공 (아래 5장) |

전체 학습은 스크립트가 자동으로 진행해요 (`training/walk_pipeline.py`, `training/safe_chain.py`).
- 10분마다 상태를 확인하고, 학습이 끊기면 마지막 저장본에서 이어서 해요.
- GPU 메모리가 부족하면 로봇 대수를 줄여서 다시 시작해요.
- 한 단계가 끝나면 평가해서 가장 좋은 저장본을 골라 다음 단계로 넘겨요.

## 4. 실물 시험에서 발견한 문제

![실물 로그](figures/real_bangbang.png)

> [!WARNING]
> 첫 신경망을 실물에서 최대 힘(100%)으로 돌리자, 하드웨어가 망가질 수 있는 동작이 나왔어요.

자세히 보면:
- **목표 각도(파란 선)가 40 ms마다 양 끝으로 튀어요.** 실물 관절이 실제로 갈 수 있는 범위(회색 영역)도 훨씬 넘어요. 예를 들어 엉덩이 −138°, 무릎 149°를 명령했어요.
- **모터가 계속 최고 속도(약 300°/s)로 움직였어요.** 하드웨어가 망가질 위험이 컸어요.
- 힘을 20%로 낮추면 누운 상태에서 혼자 일어서지 못했어요.

원인:
1. 시뮬레이션의 관절 허용 범위가 실물보다 넓었어요.
2. 다리가 몸통 판을 통과해도 시뮬레이션이 막지 않았어요.
3. 신경망이 "끝까지 세게" 명령해도 시뮬레이션에서는 벌점이 거의 없었어요.

## 5. 안전 재학습

**실물 측정 관절 범위**에서 좌우 중 좁은 쪽을 고르고, 거기서 5°씩 더 줄여서 학습에 썼어요 (`real_robot/joint_range.json`).

| 관절 | 학습 범위 |
|---|---|
| 엉덩이 비틀기 | −25° ~ 25° |
| 엉덩이 옆 | −27.4° ~ 18.4° |
| 엉덩이 앞뒤 | −82° ~ 48° |
| 무릎 | −29.2° ~ 115° (엉덩이를 굽혀야 깊게 굽혀짐. 이건 충돌 계산으로 막음) |
| 발목 | −55.1° ~ 89.9° |

**추가한 조건** (`sim_tasks/safe_env_cfg.py`)
- **몸통 충돌:** 다리와 몸통이 부딪히면 물리적으로 막히고 벌점을 받아요. 같은 다리 안에서 발과 허벅지가 부딪혀도 마찬가지예요.
- **집게 팔 무게중심:** 팔 자세에 따라 전체 무게중심이 x −19~+10 mm, y ±23 mm, z −25~+18 mm 움직이는 것을 계산했어요. 매번 그 범위 안에서 무작위로 바꿔요.
- **모터 속도:** 일어서기는 실물 최고 속도(모터 모델 6 rad/s), 걷기는 40%로 제한했어요. 관절이 일어서기 5.2 rad/s, 걷기 2.4 rad/s를 넘으면 벌점이에요.
- **급한 명령 벌점:** 명령이 급하게 바뀌는 것과 관절 끝에 가는 것에 주는 벌점을 5배로 올렸어요.
- **걷기 명령 속도:** 걷기 단계의 명령 속도를 예전의 40%로 줄였어요.

![안전 일어서기 학습 곡선](figures/safe_getup_curve.png)

**일어서기 결과** (시뮬레이션에서 512번 떨어뜨림. 그중 약 64%는 60° 넘게 넘어진 상태에서 시작)

| 신경망 | 8초 안에 일어섬 | 20초 동안 밀어도 끝까지 서 있음 | 일어서는 시간 (중간값) |
|---|---|---|---|
| 일어서기 v2 (사실적 모터, 안전 조건 없음) | 100% | 100% | 1.04 s |
| 안전 조건, 처음부터 학습 | 11.9% | 5.3% | – |
| **안전 조건, 기존 신경망 이어받기 (S2)** | **100%** | **99.8%** | **0.92 s** |

> [!TIP]
> 새 조건으로 처음부터 배우는 건 어려웠어요. 이미 일어설 줄 아는 신경망에 조건을 더해 다듬는 쪽이 훨씬 잘 됐어요.

## 6. 걷기 결과

점수는 "서 있는 비율 × 명령 속도를 얼마나 잘 따랐는지"예요. 1이 가장 좋아요.
- W7·W8은 앞·뒤·옆·회전 방향별 달성률의 평균이라서, 다른 단계와 바로 비교할 수 없어요.
- 안전 버전은 명령 속도 자체가 40%라서, 예전 버전과 점수를 바로 비교할 수 없어요.

| 단계 | 내용 | 예전 (빠름) | 안전 버전 |
|---|---|---|---|
| W1 | 평지 걷기 | 0.63 | 0.73 |
| W5 | 속도 맞춰 걷기 | 0.51 | 0.67 |
| W3 | 울퉁불퉁한 땅 (계단 ≤ 6 cm, 앞을 보지 않고) | 0.25 | 학습 중 |
| W2 | 턱 넘어 목표점 가기 | 0.26 | 예정 |
| W4 | 종합 | 0.12 | 예정 |
| W7 | 앞방향 걷기와 회전 | 0.94 (방향별) | 예정 |
| W6 | 에너지 효율 | 0.10 | 예정 |
| W8 | 빠르게 | 0.92 (방향별) | 예정 |

## 7. 폴더 구조

```
sim_tasks/     시뮬레이션 과제 정의: 로봇, 보상, 무작위화, 걷기 명령, 안전 조건 (mjlab 과제 패키지)
training/      자동 학습 진행기, 평가 스크립트, 단계 계획(walk_plan.json)
real_robot/    노트북 실물 실행기, 관절 범위 측정기, 가상 로봇 시험, 보정값
weights/       v1_fast/ 예전 단계별 최고본, v2_safe/ 안전 재학습본, runner_npz/ 실물 실행용 변환본
results/       단계별 평가 결과(json), 실물 시험 로그(csv)
figures/       README·웹페이지 그림
media/real/    실물 영상 (videos.json 에 적으면 웹페이지에 자동 표시)
index.html     GitHub Pages 웹페이지
```

`sim_tasks/`는 mjlab의 `src/mjlab/tasks/ostrich_stand/`에 넣어서 써요. 로봇 모델 파일(`shift_ostrich_armfixed.xml`)은 포함되어 있지 않아요.

## 8. 다음 할 일

- 안전 걷기 W3~W8 학습 마치기
- 실물 실행기에 측정 관절 범위와 모터 속도 제한(Profile Velocity) 넣기
- 실물에서 낮은 힘부터 단계별로 확인: 공중 시험 → 서기 → 웅크린 자세에서 일어서기 → 누운 자세에서 일어서기 → 걷기

---

AI 코딩 도구(Claude Code)와 함께 진행했어요.
