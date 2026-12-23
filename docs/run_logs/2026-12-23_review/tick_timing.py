"""10-29 회차 basevel.csv 로 시간 눌림(실제 ÷ 21 Hz 로 센 길이)과 「0.5 s 정지 뒤 재회전」을 잰다. base_arrival 체크아웃 루트에서 돌린다."""
import csv,glob,os,math,statistics as st
R=[]
for f in sorted(glob.glob('data/eval_logs_1029_pc1/*.basevel.csv')):
    r=[x for x in csv.DictReader(open(f)) if x['phase']=='policy']
    if len(r)<30: print(os.path.basename(f),'짧음',len(r)); continue
    t=[float(x['t_mono']) for x in r]; dt=[b-a for a,b in zip(t,t[1:])]
    F=lambda k:[float(x[k] or 'nan') for x in r]
    mx,mt,cx,ct=map(F,('meas_x_vel','meas_theta_vel','cmd_x_vel','cmd_theta_vel'))
    real=t[-1]-t[0]; ds=(len(t)-1)/21
    # 실측 정지 0.5초(실제 시간) 뒤 재회전
    th=[0]
    for d,w in zip(dt,mt): th.append(th[-1]+math.degrees(w if w==w else 0)*d)
    stop=None; s=None
    for i in range(len(t)):
        if t[i]-t[0]<3: continue
        if abs(mx[i])<.02 and abs(math.degrees(mt[i]))<2:
            s=i if s is None else s
            if t[i]-t[s]>=.5: stop=s;break
        else: s=None
    slow=[d for d in dt if d>1/15]
    R.append(real/ds)
    print(os.path.basename(f)[:-12],'틱',len(r),'실제 %.1fs 녹화상 %.1fs 비 %.3f'%(real,ds,real/ds),'느린틱 %d(%.1fs)'%(len(slow),sum(slow)),'끝θ %.1f'%th[-1],'첫정지',None if stop is None else '%.1fs θ%.1f 뒤%+.1f'%(t[stop]-t[0],th[stop],th[-1]-th[stop]))
print(len(R),'중앙',st.median(R),'최소',min(R),'최대',max(R))
