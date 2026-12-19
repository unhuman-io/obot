from learn import *
bg=more(*torch.load('bg.pt')); P=patches().to(dev); print('backgrounds',len(bg[0]),flush=True); S=int(sys.argv[2]); eye=Eye().to(dev); opt=torch.optim.AdamW(eye.parameters(),2e-3); n=192; sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=S,pct_start=.1); t0=time.time(); W_=torch.tensor([320.,180.,180.,180.],device=dev)
R=rec('rec/bright1'); a=np.load('rec/bright1/track.npy'); k=np.flatnonzero(np.isfinite(a).all(1)&(np.arange(len(a))>60))[::4]; RP=torch.from_numpy(np.stack([cv2.resize(flat(R.img(i)),(320,180),interpolation=cv2.INTER_AREA) for i in k])).permute(0,3,1,2).to(dev); RL=torch.tensor(a[k],dtype=torch.float32,device=dev)
def real():
    with torch.no_grad(): e=((torch.cat([eye(p.float()/255) for p in RP.split(256)])-to(RL))*W_).abs()
    return 'real: x %.1f y %.1f machine %.1f ours %.1f px median; y 95%% %.1f; ball beyond 15 px %.1f%%'%(*e.median(0)[0].tolist(),e[:,1].quantile(.95),100*(e[:,:2].max(1)[0]>15).float().mean())
a2=np.load('rig2play/track.npy'); k2=np.flatnonzero(np.isfinite(a2[:,:3]).all(1)&(np.arange(len(a2))>len(a2)//2+60))[::3]; RP2=torch.from_numpy(np.load('rig2play/flat.npy')[k2]).permute(0,3,1,2).to(dev); RL2=torch.tensor(np.nan_to_num(a2[k2],nan=180.),dtype=torch.float32,device=dev)
def second():                                   # the other rig, with the cat; the machine's paddle is behind it
    with torch.no_grad(): e=((torch.cat([eye(p.float()/255) for p in RP2.split(256)])-to(RL2))*W_).abs()
    return 'second rig: x %.1f y %.1f ours %.1f; y 95%% %.1f; ball beyond 15 px %.1f%%'%(*e.median(0)[0][[0,1,3]].tolist(),e[:,1].quantile(.95),100*(e[:,:2].max(1)[0]>15).float().mean())
for it in range(S):
    L=Look(n,dev,bg).clutter(P); u=lambda a,b:a+(b-a)*torch.rand(n,device=dev); s=torch.stack([u(5,635),u(6,354),u(33,326),u(33,326)],1); v=torch.stack([torch.where(u(0,1)<.5,-1.,1.)*u(300,520),u(-310,310),u(-440,440),u(-180,180)],1); rest=u(0,1)<.08; v[rest,:2]=0; s[rest,0]=322.; s[rest,1]=180.
    b=L.seen(s[:,0],s[:,1]); o=lambda x,y:(L.seen(x,y)+L.seen(x,y-24)+L.seen(x,y+24))/3; free=(torch.stack([b,b,o(633+0*b,s[:,3]),o(10+0*b,s[:,2])],1)>.6).float()      # nothing is asked about what is covered
    e=(eye(L(torch.stack([s-k*v/60 for k in range(4)],1)))-to(s))*W_*free; l=(F.smooth_l1_loss(e,0*e,beta=2,reduction='none')*torch.tensor([1.,1.5,.5,.5],device=dev)).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(eye.parameters(),1.); opt.step(); sch.step()
    if it%1000==999: q=e.detach().abs(); print(it+1,'%.0f s rendered: x %.1f y %.1f machine %.1f ours %.1f |'%(time.time()-t0,*q.median(0)[0].tolist()),real(),'|',second(),flush=True); torch.save(eye.state_dict(),sys.argv[1])
