"""court finder against views from anywhere: by how far the camera is turned"""
from corners import *
import court as CT
P,C=pictures(k=14); g=torch.Generator(dev); g.manual_seed(5); rng=np.random.default_rng(0); ims=P.permute(0,2,3,1).numpy(); Cn=C.numpy(); res={}
c=views(420,g).cpu().numpy(); T=[]; raw=[]
for v in c:
    i=rng.integers(len(ims)); h=cv2.getPerspectiveTransform(Cn[i],np.float32(v)); bgc=tuple(int(x) for x in rng.integers(0,90,3)); im=cv2.warpPerspective(ims[i],h,(1280,720),borderMode=cv2.BORDER_CONSTANT,borderValue=bgc); half=cv2.resize(im,(640,360),interpolation=3)
    top=v[1]-v[0]; roll=abs(np.degrees(np.arctan2(top[1],top[0]))); f=CT.Court(); t=time.time(); ok=f.update(half) if getattr(CT,'COLOUR',False) else f.update(cv2.cvtColor(half,6)); T.append(time.time()-t); e=np.abs(f.corners-v).max() if ok else np.nan; raw.append((np.abs(f._anywhere(half)-v).max(),f.like,ok,np.linalg.norm(v[1]-v[0]),e)); b=min(int(roll//15),6); res.setdefault(b,[]).append(e)
for b in sorted(res): r=np.array(res[b]); print('turned %3d-%-3s: found %3.0f %% of %d, wrong (>8 px) %d, off by %.1f px median'%(b*15,'180' if b==6 else b*15+15,100*np.isfinite(r).mean(),len(r),(r>8).sum(),np.nanmedian(r) if np.isfinite(r).any() else -1))
print('ms a look: median %.0f'%(np.median(T)*1e3))
raw=np.array(raw,float); print('network alone: worst corner median %.0f, 90%% %.0f px'%(np.median(raw[:,0]),np.quantile(raw[:,0],.9))); q=raw[raw[:,2]==0]; print('not found: network off by median %.0f; refused for likeness %d of %d, likeness'%(np.median(q[:,0]),(q[:,1]>0).sum(),len(q)),np.sort(q[:,1])[::-1][:10].round(2))
