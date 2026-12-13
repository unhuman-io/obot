import torch, torch.nn as nn, torch.nn.functional as F
K,WIN,FEAT,BINS=3,12,4,64
class Eye(nn.Module):
    """One picture (3x180x320, 0..1) -> the ball's x and y, the machine's paddle, ours; -1..1 over the court"""
    def __init__(s):
        # It sees 49 of the 320 pixels' width round a point. With 17 it took a cat's nose for the ball.
        super().__init__(); L=[nn.Conv2d(3,12,5,2,2),nn.ReLU(),nn.Conv2d(12,32,3,2,1),nn.ReLU()]
        for _ in range(5): L+=[nn.Conv2d(32,32,3,1,1),nn.ReLU()]
        s.c=nn.Sequential(*L,nn.Conv2d(32,K,1))
        s.register_buffer('gx',torch.linspace(-1,1,80)[None,None]); s.register_buffer('gy',torch.linspace(-1,1,45)[None,None])
    def forward(s,x):
        p=s.c((x-.1)*5).flatten(2).softmax(-1).reshape(-1,K,45,80); X=(p.sum(2)*s.gx).sum(-1); Y=(p.sum(3)*s.gy).sum(-1); return torch.cat([X[:,:1],Y],1)
class Head(nn.Module):
    """What the eye saw in the last WIN pictures, newest first, and the joint's own position then -> a score for each of BINS heights"""
    def __init__(s): super().__init__(); s.f=nn.Sequential(nn.Linear(WIN*(FEAT+1),512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,BINS))
    def forward(s,f): x=f.reshape(-1,WIN,FEAT+1); d=(x[:,:-1]-x[:,1:])*8; return s.f(torch.cat([x[:,:1],d],1).flatten(1))
centres=torch.linspace(33,326,BINS)
def decode(l):
    c=centres.to(l.device); i=l.argmax(-1,True); w=l.softmax(-1)*((torch.arange(BINS,device=l.device)[None]-i).abs()<=3); return (w*c).sum(-1)/w.sum(-1)
