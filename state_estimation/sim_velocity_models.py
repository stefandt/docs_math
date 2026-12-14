import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(7)
dt=0.1; T=300.0; N=int(T/dt)

def kf(F,B,H,Q,R,x0,P0,us,zs,zmask):
    x=x0.copy(); P=P0.copy(); out=[]
    for k in range(N):
        x=F@x+(B@us[k] if B is not None else 0); P=F@P@F.T+Q
        if zmask[k]:
            z=zs[k]; y=z-H@x; S=H@P@H.T+R; K=P@H.T@np.linalg.inv(S)
            x=x+K@y; I=np.eye(len(x)); P=(I-K@H)@P@(I-K@H).T+K@R@K.T
        out.append(x.copy())
    return np.array(out)

def run(sig_v, bias, sig_p, gps, q, nmc=100, vtrue_kind='smooth'):
    t=np.arange(1,N+1)*dt
    res={'m2':[], 'm1':[], 'm3':[]}; vres={'m1':[], 'm3':[], 'raw':[]}
    for _ in range(nmc):
        v=10+2*np.sin(2*np.pi*t/20)+0.5*np.sin(2*np.pi*t/7.3+rng.uniform(0,6))
        p=np.cumsum(v)*dt
        vm=v+bias+sig_v*rng.normal(size=N)
        pz=p+sig_p*rng.normal(size=N)
        mask=np.zeros(N,bool)
        if gps: mask[::int(1/dt)]=True
        # model 2: x=p, u=vm
        F=np.eye(1); B=np.array([[dt]]); H=np.eye(1)
        e=kf(F,B,H,np.array([[dt**2*sig_v**2]]),np.array([[sig_p**2]]),np.array([0.0]),np.array([[1.0]]),vm.reshape(-1,1),pz.reshape(-1,1),mask)
        res['m2'].append(np.sqrt(np.mean((e[:,0]-p)**2)))
        # model 1: x=(p,v); measure v every step, p at gps
        F=np.array([[1,dt],[0,1]]); Qd=q*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
        Hm=np.eye(2); R=np.diag([sig_p**2,sig_v**2])
        # use full H with masking handled by big R for p when no gps
        Rk=lambda k: R
        x=np.array([0.0,10.0]); P=np.diag([1.0,4.0]); out=[]
        for k in range(N):
            x=F@x; P=F@P@F.T+Qd
            if mask[k]:
                H1=np.eye(2); R1=R; z=np.array([pz[k],vm[k]])
            else:
                H1=np.array([[0,1.0]]); R1=np.array([[sig_v**2]]); z=np.array([vm[k]])
            y=z-H1@x; S=H1@P@H1.T+R1; K=P@H1.T@np.linalg.inv(S); x=x+K@y
            I=np.eye(2); P=(I-K@H1)@P@(I-K@H1).T+K@R1@K.T; out.append(x.copy())
        out=np.array(out)
        res['m1'].append(np.sqrt(np.mean((out[:,0]-p)**2))); vres['m1'].append(np.sqrt(np.mean((out[:,1]-v)**2)))
        vres['raw'].append(np.sqrt(np.mean((vm-v)**2)))
        # model 3: x=(p,v,b), measure v+b? only one velocity sensor -> b unobservable w/o gps; with gps it is
        F3=np.array([[1,dt,0],[0,1,0],[0,0,1]]); Q3=np.zeros((3,3)); Q3[:2,:2]=Qd; Q3[2,2]=1e-8*dt
        x=np.array([0.0,10.0,0.0]); P=np.diag([1.0,4.0,0.5**2]); out=[]
        for k in range(N):
            x=F3@x; P=F3@P@F3.T+Q3
            if mask[k]:
                H1=np.array([[1,0,0],[0,1,1.0]]); R1=R; z=np.array([pz[k],vm[k]])
            else:
                H1=np.array([[0,1,1.0]]); R1=np.array([[sig_v**2]]); z=np.array([vm[k]])
            y=z-H1@x; S=H1@P@H1.T+R1; K=P@H1.T@np.linalg.inv(S); x=x+K@y
            I=np.eye(3); P=(I-K@H1)@P@(I-K@H1).T+K@R1@K.T; out.append(x.copy())
        out=np.array(out)
        res['m3'].append(np.sqrt(np.mean((out[:,0]-p)**2))); vres['m3'].append(np.sqrt(np.mean((out[:,1]-v)**2)))
    return {k:np.mean(v) for k,v in res.items()}, {k:np.mean(v) for k,v in vres.items()}

for name,args in [
  ("A: sig_v=0.5, bias 0, no GPS",   dict(sig_v=0.5,bias=0.0,sig_p=3,gps=False,q=0.05)),
  ("B: sig_v=0.5, bias 0, GPS 1Hz",  dict(sig_v=0.5,bias=0.0,sig_p=3,gps=True,q=0.05)),
  ("C: sig_v=0.1, bias 0.05, GPS",   dict(sig_v=0.1,bias=0.05,sig_p=3,gps=True,q=0.05)),
  ("D: sig_v=0.1, bias 0.05, no GPS",dict(sig_v=0.1,bias=0.05,sig_p=3,gps=False,q=0.05)),
]:
    r,v=run(nmc=60,**args); print(name,"\n  pos RMSE:",{k:round(x,2) for k,x in r.items()},"\n  vel RMSE:",{k:round(x,3) for k,x in v.items()})
