# 루프 종합 표 — 1호기(DGX1) · 2호기(sandia) 학습 런 한 장 (2026-10-10 01:50 UTC 기준)

> **이 표가 설명·큐잉의 정본이다.** 결과가 오면 행을 갱신하고, 새 런은 아래 「큐」 표에 먼저 적은 뒤 띄운다.
> 상세 원문은 `multi_server_setup.md` 「GPU 송수신 루프」(수신·완료 절)와 `mobile_base_investigation.md` §94.xx. 실기 회차는 lerobot_trossen `docs/eval_queue_1008.md`, 실기 판정은 `docs/eval_scoreboard.md`.
> 서버: **1호기 = DGX1**(V100 ×8) · **2호기 = sandia**(3090 ×4) · 로봇 PC = Trossen PC1.

## 읽는 법
- **h100** = `start_chunk_check` first, 홀드아웃 첫 프레임의 100틱 팔 변위 비(예측/시연) 중앙값 ≥0.5 인 단계 수 **/10**(t10 은 베이스 전용이라 제외). 15K/30K/45K/60K 열은 그 체크포인트.
- **t01 h150** = t01 의 150틱 비(t01 시연은 108틱 기다림이라 h100 으로는 못 잼). 청크 150 모델만 의미 있음.
- **진행도** = `progress_check` 끝 p≥0.95 재현율 / 오검출(17D 레시피만). **떨림** = `chunk_smooth_check --fix-ends` t05 dirchg/100틱, 원본 / w=3 (시연 138).
- **기준선**: M1 청크 100 60K 세 시드 = 8·10·8 → **시드 폭 8~10**. 한 시드 결과가 이 폭 안이면 레시피 차이라 말하지 않는다.
- **(10/10 sandia 제안 ① 수용)** h100 n/10 은 이동 단계(t01·t03·t10)에서 틀린 걸 센다 — t01 팔 비는 ep 2/20 로 낸 값, t03 은 곁가지 팔, t10 은 시연이 먼저 팔 1.2 rad 를 움직인다. **앞으로 새 60K 행은 「조작 8 (t02·04·05·06·07·08·09·11 팔 비 ≥0.5)」 + 「이동 3 (t01·03·10 베이스 θ·x 비)」 로 나눠 적는다.** 기존 n/10 숫자는 그대로 두되 비교는 조작 8 로. 이미 보이는 것: J10·J19 60K 에서 t01 x 2× 앞서 감, t03 θ 1.7~1.9× 더 돎(과회전 — 실기 큐 A 계열에서 봐야 할 것).
- **사용자(10/10, sandia 세션 경유)**: 「오프라인 점수는 안 중요하다 — 학습 돌린 건 대부분 실기 Eval 해야 한다」 → 60K 까지 구운 것은 전부 실기 큐에 올린다(`eval_queue_1008.md` §11 E1~E5). 이 표의 오프라인 열은 **순서를 정하는 참고**다.
- 오프라인 지표는 **실기 후보를 거르는 용도**다. 판정은 로봇 PC 실기(큐 A5·O3·O6).

## 결과 표 — 청크 100 이상 (전부 public `kiroaiseoul/NAJY_act_all11_…`)
| # | 머신 | 런 (public 꼬리) | 레시피 | 시드 | 15K | 30K | 45K | 60K | t01 h150 | 진행도 재현율/오검출 | 떨림 t05 원본/w=3 | 판정·비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | DGX1 | `c100_m1_27D_60k_s1000` | M1 c100 | 1000 | — | — | — | **8** (t01 .49·t11 .49) | — | — | 310~343 / 82~108 | GIST 홀드아웃 3/10 — 다른 현장 약함 |
| J10 | sandia | `c100_m1_27D_60k_s2000` | M1 c100 | 2000 | 9 | 8 | 9 | **10** | — | — | 〃 | **실기 1순위** (exec 60 + w=3) |
| J17 | sandia | `c100_m1_27D_60k_s3000` | M1 c100 | 3000 | 5 | 6 | 9 | **8** (t01 .49·t11 .26) | — | — | 〃 | 초반 느림 = 수렴 지연. 세 시드 폭 8~10 확정 |
| J9 | sandia | `c100_m1_aff_27D_60k_s1000` | M1 c100 + cam_high 기하 증강 | 1000 | 10 | — | — | **8** | — | — | — | 60K 에서 증강 이득 없음 — 장면 강건성은 실기 프레임(O3)에서만 |
| B | DGX1 | `c100_drop_prog_27D_60k_s1000` | M1 + 영상 드롭아웃 .3 + 진행도(17D) | 1000 | 8 (J7) | — | — | **9** | — | **80% / 0%** | — | **체인용 후보** (러너 EXEC=60) |
| J12 | sandia | `c100_drop_prog_27D_60k_s2000` | 〃 | 2000 | 9 | — | — | **8** | — | — | — | 체인용 둘째 시드 |
| c3·c4 | DGX1 | `c100_nopad{,_aff}_27D_15k_*` | TPH+env+drop, trim_idle | 1000·2000 | t06·t11 붕괴 | — | — | — | — | — | — | **보류** — 기다림을 안 배우는 레시피 성질(§94.34.1) |
| J14 | DGX1 | `c100_gist30_27D_60k_s{1000,2000}` | M1 c100 + **GIST 30%**(가중치 고정) | 1000·2000 | 9·8 (GIST ho 7·8 /8) | — | — | **조작 8: 8/8 · 7/8** (M1 세 시드 7·8·7 과 같음) · **GIST ho 8/8 · 8/8** (ours-only A 3/8·J10 7/8·B 7/8) | — | — | — | public. 혼합은 다른 현장 출발을 시드 복권에서 떼어 안정화(§94.38.2). s1000 = 선정 맞대기 ACT 팔 → 실기 O6·선정 |
| J16 | sandia | `c150_m1_27D_15k_s1000` | M1 **c150** | 1000 | 8 (t03·t11) | — | — | — | **1.02** | — | — | 청크 150 이 t01 기다림을 담는다 |
| J19 | sandia | `c150_m1_27D_60k_s1000` | M1 c150 | 1000 | 8 | 8 | 8 | **8** /10 = 조작 **7/8**(t11 .39) + 이동 t03 .41 | **1.08** (15~60K 1.02~1.11) | — | **498 / 159** (c100 의 1.2~1.5×) | 시드 폭 안 + t01 해결. 떨림 커서 실기는 **w=5**(t05 82) 후보 |
| J20 | sandia | `c150_m1_27D_60k_s2000` | M1 c150 | 2000 | 7 | 8 (t03·t11) | 조작 6/8 | **조작 6/8** (t08 .27·t11 .41) · 이동 h150 θ t01 +.22/+.20 · t03 −.15/−.19 · t10 −.13/−.19 | 0.91 → **0.90** (ep 12/20) | — | **471 / 166** | 청크 150 두 시드 조작 7·6 vs c100 세 시드 7·8·7 — 비용 작게 있음 [n=2]. t08 은 시드 의존(J19 .86) |
| J21 | sandia | `c150_drop_prog_27D_60k_s1000` | drop+progress **c150** (17D) | 1000 | 8 (t03·t06) | 조작 7/8 | 조작 7/8 | **조작 7/8 (t06 .08)** · 이동 h150 θ t01 +.20/+.20 · t03 −.18/−.19 · t10 −.11/−.19 | — | **59% / 0.7%** (B 80%) | 523 / 179 (w=5 107) | **t06 출발 붕괴 15K~60K 내내**(c150+drop_prog 조합에서만) · 진행도 B 보다 낮음 → 체인은 c100 B 유지 제안 |
| J22 | sandia | `c150_drop_prog_27D_60k_s2000` | drop+progress c150 (17D) | 2000 | 조작 6/8 (t06 .26) · 진행도 52% | 조작 7/8 (t06 .72) · 48% | 조작 7/8 (t06 .82) · 56% | **조작 7/8 (t06 .85·t11 .38)** · 이동 h150 θ t01 +.21/+.20 · t03 −.16/−.19 · t10 −.13/−.19 | — | **62% / 0.7%** | 412 / 93 (w=5 41) | **J21 t06 붕괴는 시드(s1000) 탓 확정**. c150 진행도는 두 시드 모두 B(80%) 아래 |
| SV | DGX1 | `NAJY_smolvla_all11_30000` | SmolVLA 11단계 언어 조건, c50, 16D | — | — | 30K 끝 | — | — | — | — | — | 실기 S1~S3 (`eval_smolvla.sh <단계> rec`) |

청크 30 세대(M1/M2/M3·r3~r5·tph 120K)는 출발 문제로 실기 보류 — 표에서 뺐다(`eval_queue_1008.md` §10 백로그).

## 큐 (대기·진행) — 비면 위에서부터
| # | 머신 | 런 | 무엇을 가르나 | 상태 | 끝 예상 | 그 뒤 자동 |
|---|---|---|---|---|---|---|
| J14 | DGX1 0~7 | gist30 c100 60K ×2 | GIST 혼합이 60K 에서도 우리 홀드아웃 유지 + GIST ho ↑ 인지 | 진행 58K | 10/10 02:20 UTC | waiter → public + 우리/GIST 홀드아웃 표 → `/raid/kiro-ai/eval/c100_gist_long_status.txt` |
| J18 | DGX1 0~7 | `sv_all11_gist30_s1000` SmolVLA 팔 (smolvla_base → `all11_tr_nohot_gist30.json`, 8장×4·60K·fp32·증강 끔·decay 60K) — 런처 `scripts/launch_sv_gist30.sh` | **정책 선정 맞대기**(ACT J14 s1000 vs SmolVLA) — lerobot_trossen `docs/model_selection_1009.md` | **끝 11:29 UTC** — public `NAJY_smolvla_all11_gist30_60k_s1000`(manifest 사본 포함), loss 1.22→0.029 | — | **자동 public 아님** — 60K 뒤 수동 `hub_upload_ckpt.py sv_all11_gist30_s1000 60000 --root /raid/kiro-ai/outputs/smolvla --name NAJY_smolvla_all11_gist30_60k_s1000 --public`, 스냅샷에 `multi_manifest.json` 확인 |
| J21 | sandia 2·3 | c150 drop_prog 60K s1000 | 체인 레시피도 150 으로 t01 담나, 진행도 유지되나 | 진행 15K | 06:00 UTC | sandia 채점·push |
| J23 | sandia | `c100_drop_27D_60k_s1000` | M1 c100 + 영상 드롭아웃 .3 (진행도 없음, 16D) | 1000 | 조작 7/8 (t06 .48) | 조작 8/8 | 조작 8/8 | **조작 8/8** (t08 .54 경계·t11 .85) · 원핫/영상 ≥1 8/10 경계 | — | — | 449 / 122 (w=5 76) | 원핫 경로 열림 + t11 강함. J25(s2000)가 시드 짝 |
| J24 | DGX1 0~7 | M1 c100 60K **두 시드**, `all11_tr_hot_dq.json`(**t05·t08 만** flag≥2 train 제외: 7+12 ep, −6,721 프레임) | 저품질 에피소드가 실기 성공률을 깎나 — 실기 t05·t08 에서 A(s1000)·J10(s2000)과 짝 비교(실기 목록 #19) | **끝 18:03 UTC** — public `…c100_m1dq_27D_60k_s{1000,2000}`, 오프라인 조작 7/8·8/8(A·J10 과 같은 자리, t05 .94·1.01 / t08 .63·.72) — §94.40. **실기 #19 로** | — | 역검증: 프레임 수가 감사 표의 제외량만큼 줄어야 한다(lerobot episodes 필터 noop 함정, 볼트 CLM-20260914) |
| J25 | sandia | `c100_drop_27D_60k_s2000` | M1 c100 + 영상 드롭아웃 .3 (16D) | 2000 | 조작 7/8 (t11 .46) | 조작 7/8 (t11 .37) | 조작 7/8 (t11 .36) | **조작 6/8** (t08 .37·t11 .35) · 원핫/영상 ≥1 7/10 | — | — | 283 / 80 (w=5 50) | J23 의 8/8 은 시드 운 쪽 — 드롭아웃만 ≈ M1 폭 |
| J26 | sandia | `c100_drop_27D_60k_s3000` | M1 c100 + 영상 드롭아웃 .3 (16D) | 3000 | 조작 7/8 (t06 .10) | 조작 7/8 (t06 .18) | 조작 7/8 (t06 .40) | **조작 7/8** (t06 .28) · 원핫/영상 ≥1 8/10 | — | — | 398 / 116 (w=5 66) | 드롭아웃만 세 시드 8·6·7 = M1 7·8·7 → 실기 1순위 J10 유지. GIST ho **6/8**(t07 .40·t09 .21, DGX1 채점)·GIST t03/t10 θ 0(§94.38.2) |
| J27 | sandia | `c100_drop_prog_27D_60k_s3000` | 체인 B (drop+prog, 17D) | 3000 | — | — | — | **조작 7/8** (t11 .43) | — | **54% / 0%** (B 80%) | 274 / 78 (w=5 50) | 체인 B 세 시드 조작 8·7·7, 진행도 **80·52·54**(J12 는 DGX1 채점 10/11: 재현율 중앙 52%·최소 10%(t05)·오검출 0%·단조 85%) — **B 의 80% 가 위쪽 끝** → 체인 완료는 p 단독 금지(p ∧ 정지 ∧ p10, `→` 수동 병행). GIST ho 7/8(t09 .24)·GIST t03/t10 θ 0 |
| J28 | DGX1 0~7 | c100 **GIST30 + drop** 60K 두 시드 | 혼합(다른 현장 출발)과 드롭아웃(원핫 경로)을 합친 27D 후보 — J14 두 시드와 짝 | **투입(18:35 UTC)** — codex 반영(드롭아웃 grep 27·시간 정정) | +≈10.2 h ≈ 10/11 04:50 UTC | waiter `scripts/dgx/c100_gist_drop_after.sh` → public + 우리/GIST ho 채점 → `/raid/kiro-ai/eval/c100_gist_drop_status.txt` |
| J15 | DGX1 | GIST 50% (`all11_tr_hot_gist50` — 매니페스트 미작성) | 혼합 비율 레버 | **보류** — 선정(J14 vs J18 실기) 뒤 | — | GIST 데이터가 DGX1 에만 있어 sandia 불가(사용자 결정 대기: 허브 private 업로드 or 복사) |

**다음 빈 GPU 에 올릴 후보** (순서대로, 큐에 옮겨 적은 뒤 띄운다): ① sandia — **휴식(사용자 10/11 「2호기 쉰다」)** — GPU 4장 비었지만 새 일을 주지 않는다, 재개는 사용자 말로 · ② DGX1 — J28 끝(≈04:40 UTC) 뒤 선정(J14 vs J18 실기) 결과 전까지는 **학습 추가 없음**, 채점만(J26·J27 GIST ho, J12 진행도).

## 실기(로봇 PC)로 넘어간 것 — 회신 대기 · **모델별 전체 목록은 lerobot_trossen `docs/eval_real_list.md`(10/10, 학습한 것 전부·오프라인은 참고만)** (10/08 11:43 KST 이후 없음) · E1~E5 는 lerobot_trossen `docs/eval_queue_1008.md` §11 (10/10 sandia 추가)
| 실기 큐 | 모델 | 무엇을 닫나 |
|---|---|---|
| O3·A5 | J10 (exec 30/60/100 A/B) | 청크 100 + exec 60 이 출발 실패를 닫는가 |
| O6 | J14 15K·60K gist30 | 실기 장면(다른 위치)에서 GIST 혼합이 먹는가 |
| A6 | w=3 on/off (+ c150 이면 w=5) | 다듬기 |
| R1·R2 | B (러너 가드) | 체인 금지 해제 조건 |
| 선정 | J14 s1000 vs J18 (t05·t04·t03) | ACT 냐 SmolVLA 냐 |
| E1 | J17 `c100_m1_27D_60k_s3000` | M1 시드 폭이 실기에도 있나 (J10 과 번갈아) |
| E2·E3 | J19·J20 `c150_m1_27D_60k_s{1000,2000}` (w=5) | 청크 150 이 실기 t01 기다림을 담나 → t05·t04 선별 |
| E4 | J12 `c100_drop_prog_27D_60k_s2000` | 체인 후보 B 의 시드 짝 (단일 단계만) |
| E5 | J21 `c150_drop_prog_27D_60k_s1000` | 체인 후보 청크 150 (단일 단계만) |

## 할 일 — 정책 선정 맞대기 (lerobot_trossen `docs/model_selection_1009.md` §10 을 큐로 옮김, 10/10 01:55 UTC)
| # | 머신·주체 | 할 일 | 끝났다는 증거 | 상태 |
|---|---|---|---|---|
| S1 | DGX1 waiter | J14 60K 끝 → public `…c100_gist30_27D_60k_s{1000,2000}` + 우리/GIST 홀드아웃 출발 표 | `/raid/kiro-ai/eval/c100_gist_long_status.txt` 에 `ALLDONE`, 허브에 두 레포 | **끝(02:02 UTC)** |
| S2 | DGX1 Claude | 60K 표를 sim §94.38.1 아래에 적고 이 표 J14 행·실기 큐 O6 갱신 | §94.38.2 커밋·push | **끝(02:40 UTC)** |
| S3 | DGX1 Claude | ~~**J18 preflight**~~ 끝(03:05 UTC, codex 처리표 multi_server_setup J18 아래; expert bf16 → 사용자 결정(10/10): 정밀도는 상관없는 변수, (a) 그대로) — **J18 preflight** — `/preflight`(volt precedents·config diff vs J14·GPU·디스크) + codex 검토(새 레시피·60K, host.md ④). 띄우기 전 확인: `all11_tr_nohot_gist30.json` 이 gist30 과 분할·가중치 동일하고 `task_onehot` 0건 | 점검표 + codex 처리표를 `multi_server_setup.md` J18 아래 | 대기(J14 와 병행 가능) |
| S4 | DGX1 Claude | `SMOKE=1 MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh` 20스텝 → 로그 4줄(`step:`·`num_learnable_params`·`num_frames=6,461,644`·`Weighted sampling active`) + GPU 피크·step 시간 기록 → `_smoke` 산출물 삭제. **주의**: 허용 규칙은 `MIN_FREE_MIB=15000 scripts/launch_…` 접두만 열려 있어 `SMOKE=1` 이 앞에 오면 분류기에 걸릴 수 있다 — 그러면 사용자가 `!` 로 띄운다 | 스모크 수치 한 줄 | **끝** — 피크 14.7 GB(GPU 1 기준)·0.50 s/step·검사 전부 통과 |
| S5 | DGX1 Claude | 본런 `MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh` → 역검증: policy type smolvla · chunk 50 · steps 60000 · `scheduler_decay_steps=60000` · `num_frames=6,461,644`(J14 와 같음) · `Weighted sampling active` · 런 디렉터리 `multi_manifest.json` 에 `task_onehot` 0건 · 저장 `config.json` state shape 16 | 역검증 줄을 `multi_server_setup.md` J18 상태 칸에 | **끝** — 02:20 UTC 투입, 역검증 통과(J18 투입 절) |
| S6 | DGX1 Claude | 본런 초반 Monitor(step 시간·NaN·OOM·recycle 뒤 재개) + 15K 체크포인트에서 `start_chunk_check`(SmolVLA 는 h50 만 의미) 로 중간 확인 | 15K 한 줄 | 진행 — **15K @04:41 UTC 확인**: `multi_manifest.json` 사본 있음(27항목, task_onehot 0), 15K config smolvla·chunk 50·state/action 16, loss 0.047, 오류 0. waiter `scripts/dgx/sv_gist30_after.sh` 가 업로드까지 |
| S7 | DGX1 Claude | J18 60K → **수동 public 업로드**(위 J18 행 명령) → 스냅샷 `multi_manifest.json` 확인 → `model_selection_1009.md` §3 · `eval_queue_1008.md` §8 상태를 「가능」 → 로봇 PC 에 알림(1009 결과 문서 「DGX → Trossen PC1」) | 허브 레포 + 두 문서 상태 칸 | **끝(11:35 UTC)** — public, model_selection §3·실기 큐 §8 「가능」, 로봇 PC 알림(1008 결과 §9) |
| S8 | 로봇 PC(사람) | 선정 1차 회차 M1~M5 (모델당 14 ep, 같은 시작 짝으로, ACT→SmolVLA 번갈아) — 명령은 `model_selection_1009.md` §3 (ACT 는 `HOT=<단계>/11` 필수) | `eval_najy_results_<MMDD>.md` 회차 기록 + 실패 분류 칸 | **가능 — 로봇 PC 대기** |
| S9 | DGX1 Claude | 결과 표 — 모델별 A·B 성공 수 · 같은 시작 짝(둘 다/한쪽/둘 다 실패) · 실패 분류 · 출발 s · 루프 Hz; scoreboard 에 열 둘(`act gist30 60K s1000`·`smolvla gist30 60K s1000`) | 결과 문서 §표 + scoreboard | 실기 뒤 |
| S10 | 사용자 | **판정** — 미리 문턱 없음, 모델 섞지 않음, 고른 하나로 11단계 | 결정 기록(model_selection §8 에 추가) | 실기 뒤 |
| S11 | DGX1 Claude | 고른 뒤: ACT 면 najy_plan G0→G1 + J15(GIST 50%) 재개 · SmolVLA 면 나머지 단계 확장(이동 단계 포함) 레시피 설계 → 큐 | 큐 행 | 판정 뒤 |

## 할 일 — 데이터 품질 감사 (사용자 10/10: 「성능을 깎는 에피소드가 있는지 검토」 + 실기로 입증)
| # | 주체 | 할 일 | 증거 | 상태 |
|---|---|---|---|---|
| D1 | DGX1 Claude(coder) | `scripts/data_quality_audit.py` — 에피소드 통계(길이·실제 Hz·시작/끝 정지·중간 정지·경로 길이·속도/저크 튐·그리퍼 사이클·베이스 적분·시작/끝 자세 거리·무동작) + 궤적 DTW 메도이드 거리 → 태스크별 플래그, 콘택트시트 | `/raid/kiro-ai/eval/DQ/DQ_summary.md`·`DQ_all.csv`·`sheets/` | **끝(06:55 UTC)** — sim §94.39. 무동작 6, flag≥3 24, t03 시작 점프 62/117(그룹 전체), t06 14D 전 ep 중간 정지 |
| D2 | 사용자 | 콘택트시트 `/raid/kiro-ai/eval/DQ/sheets/`(flag≥2 전부, 121장) 눈으로 확인 — 실패 뒤 재시도·물체 놓침·가림. 1차 제외 후보: 무동작 6 + flag≥3 24(§94.39-4 목록) | 제외 목록 확정 | **1차 결정(10/10)**: t05·t08 두 태스크만, flag≥2 train 제외(무동작 포함) → J24. 나머지 태스크·flag≥3 목록 검토는 결과 뒤 |
| D3 | DGX1 Claude | 제외 매니페스트 `all11_tr_hot_dq.json`(episodes 에서 제외, 역검증 프레임 수) + (선택) 3층 k-fold 에피소드별 MAE 로 지표 검증 | 매니페스트·프레임 수 | **매니페스트 끝(07:40 UTC)** — 505,056 프레임 기대, 런 로그로 역검증 |
| D4 | DGX1 | **J24** 두 시드 → public → 실기 목록 #19 | 실기 결과 | **학습 끝(18:03 UTC), 실기 대기** |
볼트 선례: 「데이터 품질은 정책 성능 향상으로만 입증한다」(P03) · 「상태 다양성 지표가 성능과 상관 있다」는 반증 → 지표는 후보 선별용, 판정은 실기.

