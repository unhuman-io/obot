"""like score.py, but finds the court in the pictures as the player does"""
import sys; sys.path.insert(0,'/mnt/c/Users/micro/Documents/obot/obot/ml/pong'); from court import Court
from render import rec; from view import *
for d in sys.argv[1:]:
    R=rec(d); t=R.f[:,0]-R.f[0,0]; c=Court(); A=[]; dig=[]; use=c.corners.copy(); path=[]; miss=0
    for i in range(len(t)):
        im=R.img(i)
        if i%8==0:
            ok=c.update(cv2.cvtColor(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)); miss+=not ok
            if ok and abs(c.corners-use).max()>1.5: path.append((round(float(t[i]),1),use[0].round().tolist(),c.corners[0].round().tolist())); use=c.corners.copy()
        f=cv2.warpPerspective(im,cv2.getPerspectiveTransform(use,np.float32([[0,0],[640,0],[640,360],[0,360]])),(640,360)); b,o,m=find(f,True); A.append((*(b or (np.nan,np.nan)),o,m))
        if i%int(len(t)/10)==int(len(t)/10)-1: dig.append(np.hstack([f[150:210,140:190],f[150:210,460:510]]))
    a=np.array(A); np.save(d+'/track.npy',a); mid=(abs(a[:,0]-322)<5)&(abs(a[:,1]-180)<4); us=them=0; ev=[]; last=-9
    for k in np.flatnonzero(mid[2:]&mid[1:-1]&~mid[:-2])+1:
        if t[k]-last<1.2: continue
        j=[q for q in range(max(0,k-25),k) if np.isfinite(a[q,0]) and not mid[q]]
        if len(j)>1 and (a[j[-1],0]<130 or a[j[-1],0]>510): last=t[k]; w=a[j[-1],0]>320; us+=w; them+=not w; ev.append('%.0f%s'%(t[k],'+' if w else '-'))
    print(d,'%.0f s  us %d : %d machine  '%(t[-1],us,them),' '.join(ev)); print('court moves',len(path),'first/last',path[:4],path[-2:],'not found',miss,'of',len(t)//8); cv2.imwrite('/tmp/claude-1000/s/569071485103/scratchpad/pong/digits.png',np.clip(np.hstack(dig).astype(int)*2,0,255).astype(np.uint8))
