from render import *
B=backgrounds(); torch.save(B,'bg.pt'); print(B[0].shape,B[1].sum()); R=rec('rec/bright1'); a=np.load('rec/bright1/track.npy'); i=np.array([k for k in range(60,len(a)-1) if np.isfinite(a[k-1:k+1,:2]).all() and 120<a[k,0]<520 and abs(a[k,0]-a[k-1,0])>8])[[100,400,700]]
real=[cv2.resize(flat(R.img(k)),(320,180),interpolation=cv2.INTER_AREA) for k in i]; s=torch.tensor(a[i],dtype=torch.float32); v=(s-torch.tensor(a[i-1],dtype=torch.float32))/2
torch.manual_seed(3); L=Look(3,'cpu',B); f=(L(torch.stack([s-k*v for k in range(4)],1))*255).byte().permute(0,2,3,1).numpy()
cv2.imwrite('/tmp/claude-1000/s/569071485103/scratchpad/pong/cmp.png',np.vstack([np.hstack(real),np.hstack(list(f))]))
