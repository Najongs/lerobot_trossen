"""단계 전환 결정용 데이터 통계 -- 시연 길이 분포, 끝 정지 꼬리, 마지막 동작 시각, 끝 자세 퍼짐 (21 Hz 환산)."""
import glob, json, numpy as np, pandas as pd
ROOT="/raid/kiro-ai/lerobot/kiroaiseoul/"; ARM=[0,1,2,3,4,5,7,8,9,10,11,12]; HZ=21.0
NAMES={int(json.load(open(p))[0]["task_onehot"][0]): json.load(open(p))[0]["repo_id"].split("/")[1] for p in sorted(glob.glob("configs/datasets/all11_task*_ho_hot.json"))}
print("단계 | ep | 길이 초: p10 / 중앙 / p90 / 최대 | 마지막 동작까지 초: 중앙 / p90 (끝 정지 꼬리 중앙) | 끝 자세 NN 중앙 / 끝 자세가 중앙 끝에서 0.3 안 비율 | 2초 창에서 (팔 변위<0.05 & 베이스<0.05) 가 처음 나타나는 시각 중앙(출발 뒤) — 중간 정지가 있나")
for k in sorted(NAMES):
    fs=sorted(glob.glob(ROOT+NAMES[k]+"/data/*/*.parquet"))
    d=pd.concat([pd.read_parquet(f,columns=["episode_index","frame_index","observation.state","action"]) for f in fs]).sort_values(["episode_index","frame_index"])
    L,last,ends,midstop=[],[],[],[]
    for e,g in d.groupby("episode_index"):
        S=np.stack(g["observation.state"].values)[:,ARM]; A=np.stack(g["action"].values)[:,14:16]
        n=len(S); L.append(n/HZ); ends.append(S[-1])
        mv=np.sqrt(((S-S[-1])**2).sum(-1))>0.05; bm=(np.abs(A)>0.05).any(1)
        act=mv|bm; last.append((np.max(np.where(act)[0])+1)/HZ if act.any() else 0)
        # 출발 뒤 중간 정지: 2초(42프레임) 창 안 팔 변위 <0.05 이고 베이스 명령 <0.05 인 첫 창 (출발 이후, 마지막 동작 이전)
        d0=np.sqrt(((S-S[0])**2).sum(-1)); on=int(np.argmax(d0>0.05)) if (d0>0.05).any() else n
        found=None
        for t in range(on+42, int(last[-1]*HZ)-42, 7):
            w=S[t-42:t]; disp=np.sqrt(((w[-1]-w[0])**2).sum()); 
            if disp<0.05 and (np.abs(A[t-42:t])<0.05).all(): found=(t-on)/HZ; break
        midstop.append(found)
    L=np.array(L); last=np.array(last); E=np.stack(ends); D=np.sqrt(((E[:,None]-E[None])**2).sum(-1)); np.fill_diagonal(D,np.inf)
    med=np.median(E,0); near=np.mean(np.sqrt(((E-med)**2).sum(-1))<0.3)
    ms=[m for m in midstop if m is not None]
    print(f"t{k+1:02d} | {len(L):3d} | {np.percentile(L,10):5.1f} / {np.median(L):5.1f} / {np.percentile(L,90):5.1f} / {L.max():5.1f} | {np.median(last):5.1f} / {np.percentile(last,90):5.1f} ({np.median(L-last):4.1f}) | {np.median(D.min(1)):.3f} / {near*100:3.0f}% | {len(ms)}/{len(L)} ep 에 중간 정지 (중앙 {np.median(ms) if ms else float('nan'):.1f}초 뒤)")
