"""10-29 랙 보정 회차에서 basevel.csv 의 cmd 칸이 「보정 뒤 보낸 명령」인지, 도착 판정 뒤 구간의 시간 눌림이 얼마인지 잰다. base_arrival 체크아웃 루트에서 돌린다."""
import csv,glob,re,math,statistics as st
ok=n=0;R=[];X=[]
for f in sorted(glob.glob('data/eval_logs_1029_pc1/*cyaw.basevel.csv')):
    L=open(f.replace('.basevel.csv','.log'),errors='replace').read()
    a=re.search(r'theta 잠금 · t=([\d.]+)s',L); b=re.search(r'도착 판정 \S+ · t=([\d.]+)s',L)
    turns=[float(x) for x in re.findall(r'보정 동작 \d+: turn ([+-][\d.]+)',L)]
    r=[x for x in csv.DictReader(open(f)) if x['phase']=='policy']
    if not(a and b and r): print(f[-45:],'판정 없음'); continue
    t=[float(x['t_mono']) for x in r]; t=[x-t[0] for x in t]; w=[float(x['cmd_theta_vel'] or 0) for x in r]
    A,B=float(a[1]),float(b[1])
    lock=[abs(v) for s,v in zip(t,w) if A+.15<s<B-.15]
    post=[i for i,s in enumerate(t) if s>=B]
    integ=sum(math.degrees(w[i])*(t[i+1]-t[i]) for i in post if i+1<len(t))
    span=t[post[-1]]-t[post[0]]; tick=(len(post)-1)/21; R.append(span/tick); X.append(span-tick)
    good=max(lock,default=0)==0 and abs(integ-sum(turns))<1.5; n+=1; ok+=good
    print(f.split('/')[-1][:9],'잠금 구간 최대 |cmd| %.3f'%max(lock,default=0),'판정 뒤 명령 적분 %+.2f° · 로그 동작 합 %+.2f°'%(integ,sum(turns)),'맞음' if good else '어긋남','· 판정 뒤 %.1fs ÷ 틱 %.1fs = %.3f'%(span,tick,span/tick))
print('맞은 회차 %d/%d · 판정 뒤 눌림 중앙 %.3f 최대 %.3f · 더 걸린 시간 최대 %.2fs'%(ok,n,st.median(R),max(R),max(X)))

# 명령값의 꼴: 판정 뒤 cmd_theta 가 보정기의 정속 값(0 또는 한 크기)뿐인지, 판정 전 정책 구간은 어떤지
print('--- 명령값의 꼴')
k=0;N=0
for f in sorted(glob.glob('data/eval_logs_1029_pc1/*cyaw.basevel.csv')):
    L=open(f.replace('.basevel.csv','.log'),errors='replace').read()
    b=re.search(r'도착 판정 \S+ · t=([\d.]+)s',L)
    if not b: continue
    r=[x for x in csv.DictReader(open(f)) if x['phase']=='policy']; t0=float(r[0]['t_mono']); B=float(b[1])
    g=lambda lo,hi:[(float(x['cmd_theta_vel'] or 0),float(x['cmd_x_vel'] or 0),float(x['meas_theta_vel'] or 0)) for x in r if lo<=float(x['t_mono'])-t0<hi]
    p=g(B+.1,1e9); q=g(0,B-5)
    u=sorted({round(abs(math.degrees(a)),2) for a,_,_ in p}); xs=max(abs(c) for _,c,_ in p)
    good=len(u)<=2 and u[0]==0 and xs==0; k+=good; N+=1
    print(f.split('/')[-1][:9],'판정 뒤 |회전 명령| °/s',u[:5],'전진 명령 최대 %.3f'%xs,'· 판정 전 서로 다른 값',len({round(a,4) for a,_,_ in q}),'맞음' if good else '다름')
print('판정 뒤 정속 값만 있는 회차 %d/%d'%(k,N))
