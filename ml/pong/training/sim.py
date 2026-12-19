"""The game as measured on the display, batched on the GPU. Court pixels 640x360, ticks of 1/60 s, a picture every 2 ticks."""
import torch
DT=1/60; YLO,YHI=6.,354.; XL,XR=17.,626.; PLO,PHI=33.,326.; PX=297.3
def fold(y):                                   # height after any number of wall reflections, and the sign of vy
    s=YHI-YLO; z=(y-YLO)%(2*s); up=z>s; return torch.where(up,2*s-z,z)+YLO, torch.where(up,-1.,1.)
class Pong:
    HIST=10
    def __init__(s,n,dev='cuda',vmax=1.5,amax=8.,seed=0):
        s.n,s.dev=n,dev; s.g=torch.Generator(dev); s.g.manual_seed(seed); s.vm,s.am=vmax*PX,amax*PX; z=lambda v=0.: torch.full((n,),float(v),device=dev)
        s.x,s.y,s.vx,s.vy,s.wait=z(320),z(180),z(),z(),z(1); s.p,s.pv,s.m=z(180),z(),z(180); s.us,s.them=z(),z(); s.aim=z(); s.dirn=torch.where(s.u()<.5,-1.,1.)
        s.half,s.gain,s.kv,s.cap,s.mv=30+4*s.u(),7.4+.8*(s.u()-.5),1.03+.08*s.u(),298+18*s.u(),180+8*(s.u()-.5)
        s.di=(2+3*s.u()).long().clamp(max=4); s.dj=(1+2*s.u()).long().clamp(max=2); s.target=z(180); s.prev=z(180)
        s.h=torch.stack([s.x,s.y,s.p,s.m,s.x*0+1],1)[:,None].repeat(1,s.HIST,1); s.ph=s.p[:,None].repeat(1,4); s.hits=z(); s.ours=torch.zeros(n,dtype=bool,device=dev)
    def u(s): return torch.rand(s.n,device=s.dev,generator=s.g)
    OFF=torch.arange(-42,43,2.)
    def plan(s,who):
        """For the ball now on its way to us: where on the paddle to take it, so that the machine most likely misses it, if we are some pixels off
        ourselves. With the average game's rules, not this one's, which nobody can see."""
        w=who.nonzero()[:,0]; x,y,vx,vy=(a[w] for a in (s.x,s.y,s.vx,s.vy)); off=s.OFF.to(s.dev)[None]
        ya,sg=fold(y+vy*(XL-x)/vx); vo=(1.07*(vy*sg)[:,None]+7.4*off).clamp(-305,305)
        T=(XR-XL)/(-vx+18.6)[:,None]; K=36; d=T/K; m=torch.full_like(vo,180.); Y=fold(ya[:,None,None]+vo[...,None]*d[...,None]*torch.arange(1,K+1,device=s.dev))[0]; lim=180*d
        for i in range(K): e=Y[...,i]-m; m=m+torch.minimum(torch.maximum(e,-lim),lim)
        v=torch.sigmoid(((Y[...,-1]-m.clamp(PLO,PHI)).abs()-37)/5); v=torch.where(off.abs()>30,-1.5+0*v,v)      # wins, goes on, loses
        k=torch.exp(-(off.T-off)**2/2/s.sig**2)*(off.T.abs()<=26); k=k/torch.exp(-(off.T-off)**2/2/s.sig**2).sum(1,True); ev=v@k.T; pad=ya[:,None]-off
        ev=torch.where((off.abs()<=26)&(pad>PLO)&(pad<PHI),ev,-9+0*ev)-1e-3*off.abs(); none=ev.max(1)[0]<-5; o=off.expand_as(ev).gather(1,ev.argmax(1,True))[:,0]
        s.aim=s.aim.index_copy(0,w,torch.where(none,ya,ya-o).clamp(PLO,PHI))
    sig=6.
    def teacher(s):                              # stays where it was until the ball is well away
        stay=((s.vx<0)|((s.vx>0)&(s.x<XL+90)&(s.hits>0)&s.ours))&(s.wait<=0); return torch.where(stay,s.aim,torch.full_like(s.aim,180.))
    def tick(s):
        e=s.target-s.p; v=e.sign()*torch.minimum(torch.sqrt(1.6*s.am*e.abs()),e.abs()/.03).clamp(max=s.vm); s.pv=s.pv+(v-s.pv).clamp(-s.am*DT,s.am*DT); s.p=s.p+s.pv*DT
        s.ph=torch.cat([s.p[:,None],s.ph[:,:-1]],1); pad=s.ph.gather(1,s.dj[:,None])[:,0].clamp(PLO,PHI)
        s.wait=s.wait-DT; play=s.wait<=0; serve=play&(s.vx==0); new=serve&(s.dirn<0)
        s.vx=torch.where(serve,302*s.dirn,s.vx); s.vy=torch.where(serve,150*(s.u()-.5),s.vy)
        s.x=s.x+s.vx*DT; y,sg=fold(s.y+s.vy*DT); s.y=y; s.vy=s.vy*sg
        goal=torch.where(s.vx>0,s.y,torch.full_like(s.y,180.)); e=goal-s.m; s.m=(s.m+torch.where(e.abs()>3,e.sign()*torch.minimum(s.mv*DT,e.abs()),0*e)).clamp(PLO,PHI)
        for left in (True,False):
            at=(s.x<=XL)&(s.vx<0) if left else (s.x>=XR)&(s.vx>0); q=pad if left else s.m; off=s.y-q; hit=at&(off.abs()<s.half)&((s.x>XL-14) if left else (s.x<XR+14))
            vo=s.kv*s.vy+s.gain*off; vo=torch.minimum(torch.maximum(vo,-s.cap),s.cap); s.vy=torch.where(hit,vo,s.vy); s.vx=torch.where(hit,-s.vx.sign()*(s.vx.abs()+18.6),s.vx); s.x=torch.where(hit,torch.full_like(s.x,XL if left else XR),s.x)
            if left: s.hits=s.hits+hit; s.ours=s.ours|hit
            else: new=new|hit; s.ours=s.ours&~hit
        lost=s.x<0; won=s.x>640; s.us=s.us+won; s.them=s.them+lost; over=lost|won
        s.dirn=torch.where(lost,-1.,torch.where(won,1.,s.dirn)); s.wait=torch.where(over,1.0+0*s.wait,s.wait)
        for a,b in (('x',320.),('y',180.),('vx',0.),('vy',0.)): setattr(s,a,torch.where(over,torch.full_like(s.x,b),getattr(s,a)))
        s.ours=s.ours&~over
        if new.any(): s.plan(new)
        s.h=torch.cat([torch.stack([s.x,s.y,pad,s.m,(s.x*0+1)],1)[:,None],s.h[:,:-1]],1)
    def step(s,target):
        s.tick_target=target.clamp(PLO,PHI); s.tick(); s.target=s.tick_target; s.tick()       # the target takes a tick to arrive
    def seen(s,back=0):                          # what the camera shows now: x, y, our paddle, the machine's
        i=(s.di+back)[:,None,None].expand(-1,1,5); return s.h.gather(1,i)[:,0,:4]
if __name__=='__main__':
    import time
    for name,f in (('middle of the paddle',lambda e:torch.where(e.vx<0,fold(e.y+e.vy*(XL-e.x)/torch.where(e.vx<0,e.vx,-1+0*e.vx))[0],180+0*e.x)),('planner',lambda e:e.teacher()),('planner, 5 px noise',None),('planner, 10 px noise',None)):
        e=Pong(512); t=time.time(); sd=5 if ' 5 ' in name else 10; nz=torch.zeros(512,device='cuda')
        for k in range(30*180):
            if f is None:
                nz=nz*.9+torch.randn_like(nz)*sd*.436; a=e.teacher()+nz
            else: a=f(e)
            e.step(a)
        u,v=e.us.sum().item(),e.them.sum().item(); print('%-22s points %d : %d = %.1f %%   hits a point %.1f  (%.0f s)'%(name,u,v,100*u/max(1,u+v),e.hits.sum().item()/max(1,u+v),time.time()-t),flush=True)
