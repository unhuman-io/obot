"""Trains the network that says where the court's corners are in any camera picture. corners.py OUT.pt STEPS [FROM.pt]
With FROM.pt it goes on from that network, at a third of the learning rate: for adding a rig's pictures (MORE)."""
import sys,time,glob; sys.path.insert(0,'/mnt/c/Users/micro/Documents/obot/obot/ml/pong')
from learn import *; from court import Court
class Finder(nn.Module):
    """3x180x320, 0..1 -> x, y of the four corners, -1..1 over the picture, clockwise from the court's own top left"""
    def __init__(s):
        super().__init__(); c=[3,16,24,40,64,96]; L=[]
        for a,b in zip(c,c[1:]): L+=[nn.Conv2d(a,b,3,2,1),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,1,1),nn.BatchNorm2d(b),nn.ReLU()]
        s.c=nn.Sequential(*L,nn.Conv2d(96,32,1),nn.ReLU()); s.f=nn.Sequential(nn.Flatten(),nn.Linear(32*6*10,384),nn.ReLU(),nn.Linear(384,256),nn.ReLU(),nn.Linear(256,8))
    def forward(s,x): return s.f(s.c((x-.2)*4)).reshape(-1,4,2)
def views(n,g,wide=1.,dev='cuda'):
    """corners (pixels of 1280x720) of a 16:9 court seen by a camera anywhere in front of it, all in the picture"""
    out=[]; need=n
    while need>0:
        m=4*n; u=lambda a,b:a+(b-a)*torch.rand(m,device=dev,generator=g); P=torch.tensor([[-.889,-.5,0],[.889,-.5,0],[.889,.5,0],[-.889,.5,0]],device=dev)[None].expand(m,-1,-1)
        rx,ry=u(-50,50)*wide*math.pi/180,u(-50,50)*wide*math.pi/180; rz=torch.where(u(0,1)<.5,u(-30,30),u(-180,180))*(wide if wide<1 else 1)*math.pi/180; o,z=torch.ones(m,device=dev),torch.zeros(m,device=dev)
        Rx=torch.stack([o,z,z,z,rx.cos(),-rx.sin(),z,rx.sin(),rx.cos()],1).view(m,3,3); Ry=torch.stack([ry.cos(),z,ry.sin(),z,o,z,-ry.sin(),z,ry.cos()],1).view(m,3,3); Rz=torch.stack([rz.cos(),-rz.sin(),z,rz.sin(),rz.cos(),z,z,z,o],1).view(m,3,3)
        Q=P@(Rz@Rx@Ry).transpose(1,2); d=u(1.3,3.6); Q=Q+torch.stack([u(-.7,.7),u(-.45,.45),d],1)[:,None]; c=Q[...,:2]/Q[...,2:]*950+torch.tensor([640.,360.],device=dev); ok=((c[...,0]>-15)&(c[...,0]<1295)&(c[...,1]>-15)&(c[...,1]<735)).all(1)&(Q[...,2]>.4).all(1); c=c[ok][:need]; out.append(c); need-=len(c)
    return torch.cat(out)
import math
def homography(a,b):                         # maps a to b, batches of four points
    n=len(a); x,y=a[...,0],a[...,1]; u,v=b[...,0],b[...,1]; o,z=torch.ones_like(x),torch.zeros_like(x); A=torch.cat([torch.stack([x,y,o,z,z,z,-u*x,-u*y],2),torch.stack([z,z,z,x,y,o,-v*x,-v*y],2)],1); h=torch.linalg.solve(A.double(),torch.cat([u,v],1).double()); return torch.cat([h,torch.ones(n,1,device=a.device).double()],1).view(n,3,3).float()
MORE=('rig2',)   # other rigs: a folder of the camera's JPEGs (any 16:9 size, the camera not moved) and corners.npy, where the
                 # court is in them to some 10 px (1280x720 px, clockwise from the top left). The network knows a display, a
                 # room and a camera only from pictures of them: on the second Orin's glossy monitor it was 400 px and more off.
def pictures(dirs=('rec/bright1','rec/net1','rec/net2'),k=60,more=MORE):
    P,C=[],[]
    for d in dirs:
        R=rec(d); c=Court(); m=len(R.f)
        for i in np.linspace(80,m-30,k).astype(int):
            im=R.img(i)
            if c.update(cv2.resize(im,(640,360),interpolation=3)): P.append(im); C.append(c.corners.copy())
    for d in more:
        near=np.load(d+'/corners.npy'); c=Court()
        for f in sorted(glob.glob(d+'/*.jpg')):
            im=cv2.resize(cv2.imread(f),(1280,720),interpolation=3); c.corners,c.least=near.copy(),.6   # the lines and letters say where exactly
            if c.update(cv2.resize(im,(640,360),interpolation=3)) and np.abs(c.corners-near).max()<15: P.append(im); C.append(c.corners.copy())
    return torch.from_numpy(np.stack(P)).permute(0,3,1,2),torch.from_numpy(np.stack(C))
ROOM=None                                       # pieces of the room (render.patches), for what stands in front of the display
def make(n,g,P,C,wide=1.):
    """real pictures moved as if the camera had been"""
    i=torch.randint(len(P),(n,),device=dev,generator=g); c=views(n,g,wide); h=homography(c,C[i]); s=torch.tensor([4.,4.],device=dev); Y,X=torch.meshgrid(torch.arange(180,device=dev)+.5,torch.arange(320,device=dev)+.5,indexing='ij'); p=torch.stack([X*4,Y*4,torch.ones_like(X)],-1).view(1,-1,3)@h.transpose(1,2); w=p[...,2:]; q=p[...,:2]/w.clamp(min=1e-4); q=q/torch.tensor([640.,360.],device=dev)-1
    im=F.grid_sample(P[i].float()/255,q.view(n,180,320,2),align_corners=False); inside=((q.abs()<1).all(-1)&(w[...,0]>0)).view(n,1,180,320)
    j=torch.randint(len(P),(n,),device=dev,generator=g); r=torch.rand(n,4,device=dev,generator=g); bg=F.interpolate(P[j].float()[:, :, 200:, :]/255,(180,320)); bg=torch.where(r[:,:1,None,None]<.5,bg.flip(3),bg)*(.3+1.5*r[:,1:2,None,None]); bl=F.interpolate(torch.rand(n,3,6,10,device=dev,generator=g),(180,320),mode='nearest' if np.random.rand()<.5 else 'bilinear')*.6*r[:,2:3,None,None]; bg=torch.where(r[:,3:,None,None]<.5,bg,bl)
    im=torch.where(inside,im,bg)
    if ROOM is not None:                        # in half of them something stands in front, and a corner or two may be behind it
        r=lambda *k:torch.rand(*k,device=dev,generator=g); z=(r(n)*.45+.12)[:,None,None]; cx,cy=r(n)*2.4-1.2,r(n)*2.4-1.2; V,U=torch.meshgrid(torch.linspace(-1,1,180,device=dev),torch.linspace(-1,1,320,device=dev),indexing='ij'); q=torch.stack([(U[None]-cx[:,None,None])/z,(V[None]-cy[:,None,None])/(z*16/9)],3)
        what=F.grid_sample(ROOM[torch.randint(len(ROOM),(n,),device=dev,generator=g)],q,align_corners=False,padding_mode='border'); edge=1-q.norm(dim=3)+.9*(F.interpolate(r(n,1,9,16),(180,320),mode='bicubic')[:,0]-.5); a=((edge*6).sigmoid()*(r(n,1,1)<.5))[:,None]; im=im*(1-a)+what*a
    u=torch.rand(n,5,1,1,device=dev,generator=g); im=im*(.6+.9*u[:,:1])*(.85+.3*u[:,1:4])+torch.randn_like(im)*.03*u[:,4:]; return (im.clamp(0,1)*255).round()/255,c
if __name__=='__main__':
    from render import patches; ROOM=patches().to(dev); P,C=pictures(); P,C=F.avg_pool2d(P.float(),2).byte().to(dev),C.to(dev); print('pictures',len(P),flush=True); g=torch.Generator(dev); g.manual_seed(0); net=Finder().to(dev); S=int(sys.argv[2]); on=len(sys.argv)>3; on and net.load_state_dict(torch.load(sys.argv[3],map_location=dev)); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3 if on else 3e-3,total_steps=S,pct_start=.1); t0=time.time(); m=torch.tensor([640.,360.],device=dev)
    for it in range(S):
        x,c=make(128,g,P,C,min(1.,.15+it/(S*.2))); e=net(x)*m+m-c; l=F.smooth_l1_loss(e,0*e,beta=20)/20; opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
        if it%500==499: w=e.detach().norm(dim=2).max(1)[0]; print(it+1,'%.0f s worst corner off: median %.0f px, 90%% %.0f, over 100 px %.1f%%'%(time.time()-t0,w.median(),w.quantile(.9),100*(w>100).float().mean()),flush=True); torch.save(net.state_dict(),sys.argv[1])
