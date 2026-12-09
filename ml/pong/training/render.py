import torch, numpy as np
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
def cover(c,w,n,blur):                       # how much of each of n pixels (2 court px each) a bar of width w at c covers, with soft edges
    g=(torch.arange(n,device=c.device)*2+1.)[None]; return torch.sigmoid((g-c[:,None]+w[:,None]/2)/blur[:,None])-torch.sigmoid((g-c[:,None]-w[:,None]/2)/blur[:,None])
class Look:                                  # one camera and display per game
    def __init__(s,n,dev,bg):
        u=lambda a,b,*k:a+(b-a)*torch.rand(n,*k,device=dev); bgs,br=bg; i=torch.where(u(0,1)<.7,torch.multinomial(br,n,True).to(dev),torch.multinomial(1-br,n,True).to(dev)); s.bg=bgs.to(dev)[i]; b=br.to(dev)[i][:,None]; col=lambda d,l: (torch.tensor(d,device=dev)*(1-b)+torch.tensor(l,device=dev)*b)/255; s.d=u(.25,.55)
        s.gain=u(.65,1.35); s.off=u(-.01,.012,3); s.dx,s.dy,s.sx,s.sy=u(-3,3),u(-2.5,2.5),u(.992,1.008),u(.992,1.008); s.blur=u(.4,1.1); s.noise=u(.002,.02)
        s.ball=col([48.,68.,115.],[85.,125.,215.])*u(.75,1.35,1)*u(.9,1.1,3); s.ours=col([55.,82.,72.],[110.,170.,160.])*u(.75,1.3,1)*u(.9,1.1,3); s.mach=col([50.,48.,48.],[110.,125.,140.])*u(.7,1.3,1)*u(.9,1.1,3); s.ph=u(0,1); s.bs=u(3.5,6.5)
    def __call__(s,st):
        """st: n x 4 x (x, y, ours, machine), the newest display picture first. The exposure spans part of two of them, and the game draws the ball's last places fainter."""
        n=len(st); im=s.bg.clone(); X=lambda x:(x-320)*s.sx+320+s.dx; Y=lambda y:(y-180)*s.sy+180+s.dy; o=torch.ones(n,device=st.device); w=(s.ph+.15*torch.randn(n,device=st.device)).clamp(.12,1)
        for k in range(4):
            a=w*s.d**k+((1-w)*s.d**(k-1) if k else 0); b=cover(Y(st[:,k,1]),s.bs,180,s.blur)[:,:,None]*cover(X(st[:,k,0]),s.bs,320,s.blur)[:,None]; im=im+(a[:,None]*s.ball)[...,None,None]*b[:,None]
        for k,a in ((0,w),(1,1-w)):
            b=cover(Y(st[:,k,2]),59*o,180,s.blur)[:,:,None]*cover(X(10.3*o),4*o,320,s.blur)[:,None]; im=im+(a[:,None]*s.ours)[...,None,None]*b[:,None]
            b=cover(Y(st[:,k,3]),59*o,180,s.blur)[:,:,None]*cover(X(633*o),4*o,320,s.blur)[:,None]; im=im+(a[:,None]*s.mach)[...,None,None]*b[:,None]
        im=im*s.gain[:,None,None,None]+s.off[...,None,None]; return ((im+torch.randn_like(im)*s.noise[:,None,None,None]).clamp(0,1)*255).round()/255
