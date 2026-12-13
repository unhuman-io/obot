import sys; sys.path.insert(0,'/mnt/c/Users/micro/Documents/obot/obot/ml/pong'); from court import Court; from render import *
def courts(d,step=6):
    r=rec(d); t=r.f[:,0]-r.f[0,0]; c=Court()
    for i in range(0,len(t),step):
        im=cv2.resize(r.img(i),(640,360),interpolation=3)
        if i%24==0: c.update(cv2.cvtColor(im,6))
        yield t[i],cv2.warpPerspective(im,cv2.getPerspectiveTransform(c.corners/2,np.float32([[0,0],[320,0],[320,180],[0,180]])),(320,180))
A=list(courts('rec/net1')); span={0:(0,6.5),1:(9,21),2:(24,30),3:(33,42),4:(45,48.5),5:(51,60),6:(63,69),7:(72,81),8:(84,95.5),9:(97.2,98.1)}
D=[np.median([q[75:105,67:92,1] for t,q in A if a<t<b],0) for k,(a,b) in span.items()]; cv2.imwrite('/mnt/c/Users/micro/Documents/obot/obot/ml/pong/digits.png',np.hstack([np.clip((x-x.min())/(x.max()-x.min())*255,0,255) for x in D]).astype(np.uint8))
from score import Score
for d,F in (('net1',A),('net2',courts('rec/net2')),('bright1',courts('rec/bright1')),('rtd_track2 (dark)',courts('rec/rtd_track2'))):
    s=Score(); ev=[]; p=None
    for t,q in F:
        s.read(q,t)
        if (s.ours,s.machine)!=p: p=(s.ours,s.machine); ev.append('%d:%s-%s'%(t,*p))
    print(d,' '.join(ev),'| points %d : %d, matches %d : %d'%(*s.points,s.won,s.lost))
