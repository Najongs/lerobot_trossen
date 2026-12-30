import glob,csv,numpy as np
n=0;turn=0;tot=0;after=0
for f in glob.glob('**/*basevel.csv',recursive=True):
    r=list(csv.DictReader(open(f)))
    k=list(r[0]); ct=[x for x in k if 'cmd' in x and ('th' in x or 'w' in x)]; cx=[x for x in k if 'cmd' in x and 'x' in x]
    if n==0: print(ct,cx)
    n+=1
    th=np.array([float(q[ct[0]] or 0) for q in r]);x=np.array([float(q[cx[0]] or 0) for q in r]);tot+=len(th)
    lim=2 if np.abs(th).max()>5 else 0.035
    on=np.abs(th)>lim
    s=np.flatnonzero(on&~np.r_[False,on[:-1]]); turn+=len(s)
    after+=sum((np.abs(x[max(0,i-42):i])>.05).any() for i in s)
print(n,'runs',tot,'ticks',turn,'turn starts',after,'within 2s of forward')
