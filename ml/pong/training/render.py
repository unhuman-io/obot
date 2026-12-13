import torch, numpy as np, torch.nn.functional as F
from view import *
def rec(d):
    R=Rec.__new__(Rec); R.f=np.load(d+'/log.npz')['frames']; R.b=open(d+'/frames.bin','rb').read(); return R
def backgrounds(dirs=('rec/bright1','rec/aim1','rec/track1'),n=72):
    """real pictures of the court with the ball and the paddles taken out, 320x180"""
    B=[]; D=[]
    for d in dirs:
        R=rec(d); a=np.load(d+'/track.npy'); k0=np.load(d+'/log.npz'); idx=np.linspace(60,len(R)-60,n//len(dirs)).astype(int)
        for i in idx:
            st=np.stack([flat(R.img(j)) for j in range(i-50,i+50,9)]); f=np.median(st,0).astype(np.float32)      # 3 s: the ball goes, the score stays
            f[12:-6,5:16]=f[12:-6,17:28]; f[12:-6,627:640]=f[12:-6,612:625]; g=cv2.resize(f,(320,180),interpolation=cv2.INTER_AREA)
            br='bright' in d
            if br or (g[15:170].mean()<12 and g[100:170,20:300].max()<35): B.append(g); D.append(float(br))
    return torch.from_numpy(np.stack(B)).permute(0,3,1,2)/255,torch.tensor(D)
def more(B,D,dirs=('rig2','rig2play')):
    """with another rig's, flag 2: folders with flat.npy (the court from the front, 320x180, picture after picture) and, if they are of a game, track.npy; of those only the first half, the rest is for trying"""
    import os; N=[]
    for d in dirs:
        a=np.load(d+'/flat.npy'); w,st=(45,30) if os.path.exists(d+'/track.npy') else (5,3); m=len(a)//2 if w>9 else len(a)
        for i in range(w,m-w,st):
            q=a[i-w:i+w+1:max(1,w//7)]; f=np.median(q,0).astype(np.float32); f[82:98,152:170]=np.quantile(q[:,82:98,152:170],.1,0)      # where the ball waits to be served
            f[6:-3,2:8]=f[6:-3,8:14]; f[6:-3,313:320]=f[6:-3,306:313]; N.append(f)
    N=torch.from_numpy(np.stack(N)).permute(0,3,1,2)/255; return torch.cat([B,N]),torch.cat([D,torch.full((len(N),),2.)])
def patches(dirs=('rig2play','rig2'),n=600,seed=0):
    """pieces of the room, 64x64: what may stand in front of the display"""
    g=np.random.default_rng(seed); P=[]
    for d in dirs:
        a=np.load(d+'/room.npy')                # whole camera pictures, 320x180
        for _ in range(n//len(dirs)): i,y,x=g.integers(len(a)),g.integers(180-64),g.integers(320-64); P.append(a[i,y:y+64,x:x+64])
    return torch.from_numpy(np.stack(P)).permute(0,3,1,2).float()/255
def cover(c,w,n,blur):                       # how much of each of n pixels (2 court px each) a bar of width w at c covers, with soft edges
    g=(torch.arange(n,device=c.device)*2+1.)[None]; return torch.sigmoid((g-c[:,None]+w[:,None]/2)/blur[:,None])-torch.sigmoid((g-c[:,None]-w[:,None]/2)/blur[:,None])
class Look:                                  # one camera and display per game
    def __init__(s,n,dev,bg):
        u=lambda a,b,*k:a+(b-a)*torch.rand(n,*k,device=dev); bgs,br=bg; pick=lambda k:torch.multinomial((br==k).float(),n,True).to(dev); i=torch.where(u(0,1)<.7,pick(1),pick(0)); i=torch.where(u(0,1)<.55,pick(2),i) if (br==2).any() else i; s.bg=bgs.to(dev)[i]; b=br.to(dev)[i][:,None]; s.two=b==2
        col=lambda d,l,r=None: torch.where(s.two,torch.tensor(r or l,device=dev),torch.where(b==1,torch.tensor(l,device=dev),torch.tensor(d,device=dev)))/255; s.d=u(.25,.55); s.front=None
        s.gain=u(.65,1.35); s.off=u(-.01,.012,3); s.dx,s.dy,s.sx,s.sy=u(-3,3),u(-2.5,2.5),u(.992,1.008),u(.992,1.008); s.blur=u(.4,1.1); s.noise=u(.002,.02)
        s.ball=col([48.,68.,115.],[85.,125.,215.],[55.,118.,168.])*u(.75,1.35,1)*u(.9,1.1,3); s.ours=col([55.,82.,72.],[110.,170.,160.],[42.,110.,74.])*u(.75,1.3,1)*u(.9,1.1,3); s.mach=col([50.,48.,48.],[110.,125.,140.],[115.,115.,120.])*u(.7,1.3,1)*u(.9,1.1,3); s.ph=u(0,1); s.bs=u(3.5,6.5)
    def clutter(s,P):
        """from now on: light of the room on the display's glass, and in some of the games something in front of it"""
        n=len(s.bg); dev=s.bg.device; r=lambda *k:torch.rand(*k,device=dev); up=lambda x:F.interpolate(x,(180,320),mode='bicubic',align_corners=False)
        s.bg=(s.bg+up(r(n,1,4,6)-.35).clamp(0,1)*(r(n,3,1,1)*.22)*(r(n,1,1,1)<.6)).clamp(0,1)
        size=r(n)*1.6+.5; cx,cy=r(n)*2.2-1.1,r(n)*2.2-1.1; Y,X=torch.meshgrid(torch.linspace(-1,1,180,device=dev),torch.linspace(-1,1,320,device=dev),indexing='ij'); k=.2*size[:,None,None]; q=torch.stack([(X[None]-cx[:,None,None])/k,(Y[None]-cy[:,None,None])/(k*16/9)],3)
        what=F.grid_sample(P[torch.randint(len(P),(n,),device=dev)],q,align_corners=False,padding_mode='border'); edge=1-q.norm(dim=3)+.9*(up(r(n,1,9,16))[:,0]-.5); s.front=(what,(edge*6).sigmoid()*(r(n,1,1)<.5)); return s
    def seen(s,x,y):
        """how much of what is at court pixels x, y is not covered"""
        if s.front is None: return torch.ones_like(x)
        return 1-s.front[1][torch.arange(len(x),device=x.device),(y/2).long().clamp(0,179),(x/2).long().clamp(0,319)]
    def __call__(s,st):
        """st: n x 4 x (x, y, ours, machine), the newest display picture first. The exposure spans part of two of them, and the game draws the ball's last places fainter."""
        n=len(st); im=s.bg.clone(); X=lambda x:(x-320)*s.sx+320+s.dx; Y=lambda y:(y-180)*s.sy+180+s.dy; o=torch.ones(n,device=st.device); w=(s.ph+.15*torch.randn(n,device=st.device)).clamp(.12,1)
        for k in range(4):
            a=w*s.d**k+((1-w)*s.d**(k-1) if k else 0); b=cover(Y(st[:,k,1]),s.bs,180,s.blur)[:,:,None]*cover(X(st[:,k,0]),s.bs,320,s.blur)[:,None]; im=im+(a[:,None]*s.ball)[...,None,None]*b[:,None]
        for k,a in ((0,w),(1,1-w)):
            b=cover(Y(st[:,k,2]),59*o,180,s.blur)[:,:,None]*cover(X(10.3*o),4*o,320,s.blur)[:,None]; im=im+(a[:,None]*s.ours)[...,None,None]*b[:,None]
            b=cover(Y(st[:,k,3]),59*o,180,s.blur)[:,:,None]*cover(X(633*o),4*o,320,s.blur)[:,None]; im=im+(a[:,None]*s.mach)[...,None,None]*b[:,None]
        if s.front is not None: im=im*(1-s.front[1][:,None])+s.front[0]*s.front[1][:,None]
        im=im*s.gain[:,None,None,None]+s.off[...,None,None]; return ((im+torch.randn_like(im)*s.noise[:,None,None,None]).clamp(0,1)*255).round()/255
