import sys,time,torch,numpy as np
from sim import *; from net import *; from render import *
dev='cuda'; torch.backends.cudnn.benchmark=True; C=centres.to(dev)
def to(a): return torch.stack([a[:,0]/320-1,a[:,1]/180-1,a[:,3]/180-1,a[:,2]/180-1],1)           # ball x y, machine, ours
class Games:
    """pictures: rendered and looked at by the eye; otherwise what the eye would say, with errors like its own"""
    def __init__(s,n,seed,eye=None,bg=None):
        s.n,s.eye=n,eye; s.e=Pong(n,seed=seed); u=lambda a,b:a+(b-a)*torch.rand(n,1,device=dev); s.L=Look(n,dev,bg) if eye is not None else None
        s.f=torch.zeros(n,WIN,FEAT+1,device=dev); s.off=2.5*torch.randn(n,device=dev); s.lag=u(-.2,1.5); s.jit=u(.5,2.5); s.sh=torch.cat([u(-3,3),u(-3,3)],1); s.sc=torch.cat([u(.99,1.01),u(.99,1.01)],1); s.age=0
    def see(s):
        if s.eye is not None: f=s.eye(s.L(torch.stack([s.e.seen(k) for k in range(4)],1)))
        else:
            a,b=s.e.seen(0),s.e.seen(1); j=(a-b); j=torch.where(j.abs()>40,0*j,j); a=a-s.lag*j; m=torch.tensor([320.,180.,180.,180.],device=dev); sc=torch.cat([s.sc,s.sc[:,1:],s.sc[:,1:]],1); sh=torch.cat([s.sh,s.sh[:,1:],s.sh[:,1:]],1); a=(a-m)*sc+m+sh
            z=torch.randn_like(a)*s.jit; z[:,2:]*=.5; a=a+z; lost=torch.rand(s.n,1,device=dev)<.006; a[:,:2]=torch.where(lost,torch.rand(s.n,2,device=dev)*torch.tensor([640.,360.],device=dev),a[:,:2]); f=to(a)
        p=(s.e.p.clamp(PLO,PHI)-180+s.off+torch.randn(s.n,device=dev))/180; s.f=torch.cat([torch.cat([f,p[:,None]],1)[:,None],s.f[:,:-1]],1); s.age+=1; return s.f
    def score(s): u,v=s.e.us.sum().item(),s.e.them.sum().item(); return 'points %d : %d = %.1f %%, %.1f hits a point'%(u,v,100*u/max(1,u+v),s.e.hits.sum().item()/max(1,u+v))
def play(f,n,seconds,seed=9,eye=None,bg=None,drop=.1):
    g=Games(n,seed,eye,bg); rng=np.random.default_rng(1)
    with torch.no_grad():
        for k in range(int(27*seconds)):
            x=g.see(); go=f(g,x); g.e.step(go)
            if rng.random()<drop: g.e.step(go)
    return g.score()
