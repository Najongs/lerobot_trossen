import glob,json,numpy as np,pyarrow.parquet as pq,os
for d in sorted(glob.glob('task*')):
    if not any(d.startswith(f'task{k:02d}_') for k in (1,3,6,8,10)): continue
    i=json.load(open(d+'/meta/info.json')); n=i['features']['action']['names']; n=n if isinstance(n,list) else list(n.values())[0]
    th=[k for k,x in enumerate(n) if 'theta' in x]; fps=i['fps']
    if not th: print(d,'no theta',n);continue
    A=[];E=[]
    for f in sorted(glob.glob(d+'/data/**/*.parquet',recursive=True)):
        t=pq.read_table(f,columns=['action','episode_index']); A.append(np.stack(t['action'].to_numpy(zero_copy_only=False))[:,th[0]]);E.append(t['episode_index'].to_numpy())
    a=np.concatenate(A);e=np.concatenate(E)
    # theta rad/s assumed
    P=[];N=[]
    for k in np.unique(e):
        v=np.degrees(a[e==k])/fps; P.append(v[v>0].sum());N.append(v[v<0].sum())
    P=np.array(P);N=np.array(N)
    print(d,'eps',len(P),'fps',fps,'net p10/50/90',np.percentile(P+N,[10,50,90]).round(1),'neg<-5deg eps',(N<-5).sum(),'neg<-20',(N<-20).sum(),'pos>5',(P>5).sum(),'neg med',np.median(N).round(1))
