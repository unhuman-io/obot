from learn import *
out,S=sys.argv[1],int(sys.argv[2]); n=6144; head=Head().to(dev); opt=torch.optim.AdamW(head.parameters(),1e-3,weight_decay=1e-3); U=2; sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=S*U+5,pct_start=.05); t0=time.time(); CAP=120
print('planner itself:',play(lambda g,x:g.e.teacher(),1024,40),flush=True)
BX=torch.zeros(CAP,n,WIN,FEAT+1,device=dev); BY=torch.full((CAP,n),float('nan'),device=dev); BC=torch.zeros(CAP,n,dtype=bool,device=dev); g=Games(n,1); run=[]
for it in range(S):
    if g.age>700: g=Games(n,it+2)
    beta=max(0.,1-it/(S*.1)); k=it%CAP
    with torch.no_grad():
        x=g.see(); y=decode(head(x)); t=g.e.teacher(); BX[k]=x; BY[k]=t if g.age>WIN else float('nan'); BC[k]=(g.e.vx<0)&(g.e.wait<=0); go=torch.where(torch.rand(n,device=dev)*.999<beta,t,y); g.e.step(go)
        if np.random.rand()<.1: g.e.step(go)
    if it<30: continue
    for _ in range(U):
        i=torch.randint(min(it+1,CAP),(8192,),device=dev); j=torch.randint(n,(8192,),device=dev); y=BY[i,j]; ok=y==y; y=torch.nan_to_num(y,nan=180.); l=head(BX[i,j]); tg=torch.softmax(-((y[:,None]-C[None])/6)**2/2,1); ce=-(tg*l.log_softmax(1)).sum(1); loss=(ce*torch.where(BC[i,j],1.,.4)*ok).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.); opt.step(); sch.step()
    if it%2000==1999 or it==S-1: print(it+1,'%.0f s loss %.3f'%(time.time()-t0,loss.item()),play(lambda g,x:decode(head(x)),1024,40),flush=True); torch.save(head.state_dict(),out)
