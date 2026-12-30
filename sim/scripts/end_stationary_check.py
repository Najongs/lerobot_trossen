"""사용: CUDA_VISIBLE_DEVICES=<uuid> HF_HUB_OFFLINE=1 uv run --no-sync python scripts/end_stationary_check.py <pretrained_model> [끝에서 몇 프레임 앞]
완료 신호 가능성 -- 홀드아웃 에피소드의 마지막 프레임(시연 끝 장면)과 중간 프레임(50%)에서 M1 첫 청크의 움직임 크기.
끝에서 ~0, 중간에서 >0 이면 「출력 정지 = 완료」 를 전환 신호로 쓸 수 있다. 로봇 무접촉.
언어 조건 모델(SmolVLA 등)은 원핫을 붙이지 않고 학습에 쓴 지시문(체크포인트 옆 multi_manifest.json 의 task)을 넣고,
flow matching 초기 noise 를 (단계, ep, 위치) 로 고정한다. 팔 변위는 a[-1] 이라 chunk 가 길면 지평도 길다 -- 비교 때 감안."""
import glob, importlib.util, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
_spec = importlib.util.spec_from_file_location("eval_offline", "scripts/eval_offline.py"); _eo = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_eo); tm = _eo.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ARM=[0,1,2,3,4,5,7,8,9,10,11,12]; K=11
OFF=int(sys.argv[2]) if len(sys.argv)>2 else 0
SEED=int(sys.argv[3]) if len(sys.argv)>3 else 0
ckpt=sys.argv[1]; cfg,policy,pre,post=_eo.load_policy(ckpt,"cuda"); dev=torch.device("cuda")
# 2라운드 ENV 단계 토큰 (§94.7) -- 정책 설정으로 판정한다. None 이면 아래 호출이 아무것도 안 한다.
ENV_K=tm.policy_has_env_token(cfg)
if ENV_K is not None and ENV_K!=K: raise SystemExit(f"체크포인트 ENV 토큰 {ENV_K}D ≠ K={K}")
if ENV_K: print(f"env_stage_token 학습 모델: {tm.ENV_STATE_KEY} {ENV_K}D 를 같이 넣는다")
# 언어 조건 모델이면 원핫 대신 지시문 -- K 는 쓰지 않는다
LANG=_eo.policy_has_lang(cfg,pre); TASKS=None
HO=[json.loads(p.read_text())[0] for p in sorted(Path("configs/datasets").glob("all11_task*_ho_hot.json"))]
if LANG:
    # 지시문 정본·별칭 없음·매니페스트 순서 = 단계 순서를 검증한다
    TASKS=_eo.lang_tasks(ckpt,{int(e["task_onehot"][0]):e["repo_id"] for e in HO})
    if len(TASKS)!=K: raise SystemExit(f"지시문 {len(TASKS)}개 ≠ K={K}")
    print(f"언어 조건 모델: lang=instruction (키 {LANG!r})  chunk {cfg.chunk_size}  noise seed {SEED}")
    for i,t in enumerate(TASKS): print(f"  지시문 {i+1:2d} {t!r}")
@torch.no_grad()
def pred(item,k,nz=None):
    st=tm.apply_base_state(item["observation.state"].clone(),"zero")
    if not LANG: st=tm.apply_task_onehot(st,(k,K))
    b={c:item[c].unsqueeze(0).to(dev) for c in item if c.startswith("observation.images")}; b["observation.state"]=st.unsqueeze(0).to(dev)
    tm.apply_env_stage_token(b,k,ENV_K)
    if LANG: b[LANG]=[TASKS[k]]
    a=post(_eo.chunk_with_noise(policy,pre(b),nz))[0].float().cpu().numpy(); s=item["observation.state"].numpy()
    return float(np.linalg.norm(a[-1,ARM]-s[ARM])), float(np.abs(a[:,14:16]).mean(0).max())
print("단계 | ep | 끝 프레임: 팔 변위 중앙 / p90, 베이스 |명령| 중앙 / p90 | 중간(50%) 프레임: 팔 변위 중앙, 베이스 중앙 | 끝에서 '정지'(팔<0.05 & 베이스<0.05) 비율 | 중간에서 '정지' 비율")
for p in sorted(Path("configs/datasets").glob("all11_task*_ho_hot.json")):
    e=json.loads(p.read_text())[0]; k=int(e["task_onehot"][0])
    ds=LeRobotDataset(e["repo_id"],root=e["root"],episodes=e["episodes"]); spans=_eo.episode_spans(ds,e["episodes"])
    E,M=[],[]
    # 시드는 (단계, ep, 위치) 로 갈라야 한다 -- 1000*(k+1)+10*ep 는 단계끼리 충돌한다(codex 지적)
    nz=lambda ep,j: _eo.fixed_noise(cfg,1,SEED+100000*(k+1)+10*int(ep)+j,dev) if LANG else None
    for ep,(lo,hi) in spans.items():
        E.append(pred(ds[max(lo,hi-1-OFF)],k,nz(ep,1))); M.append(pred(ds[(lo+hi)//2],k,nz(ep,2)))
    E=np.array(E); M=np.array(M)
    stopE=np.mean((E[:,0]<0.05)&(E[:,1]<0.05)); stopM=np.mean((M[:,0]<0.05)&(M[:,1]<0.05))
    print(f"t{k+1:02d} | {len(E):3d} | {np.median(E[:,0]):.3f} / {np.percentile(E[:,0],90):.3f}, {np.median(E[:,1]):.3f} / {np.percentile(E[:,1],90):.3f} | {np.median(M[:,0]):.3f}, {np.median(M[:,1]):.3f} | {stopE*100:3.0f}% | {stopM*100:3.0f}%")
