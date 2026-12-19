import sys,torch,numpy as np,cv2,time
from net import *
class Player(nn.Module):
    def __init__(s,eye,head): super().__init__(); s.eye,s.head=eye,head
    def forward(s,picture,memory,paddle): m=torch.cat([torch.cat([s.eye(picture),paddle],1)[:,None],memory],1); return s.head(m.flatten(1)),m[:,:WIN-1]
eye,head=Eye(),Head(); eye.load_state_dict(torch.load(sys.argv[1],map_location='cpu')); head.load_state_dict(torch.load(sys.argv[3],map_location='cpu')); p=Player(eye,head).eval(); x=(torch.rand(1,3,180,320)*.2,torch.randn(1,WIN-1,FEAT+1)*.3,torch.zeros(1,1))
torch.onnx.export(p,x,sys.argv[2],input_names=['picture','memory','paddle'],output_names=['heights','new_memory'],opset_version=17,dynamo=False)
n=cv2.dnn.readNetFromONNX(sys.argv[2])
for k,v in zip(('picture','memory','paddle'),x): n.setInput(v.numpy(),k)
o=n.forward(['heights','new_memory']); r=p(*x); print('cv2',cv2.__version__,'differences',np.abs(o[0]-r[0].detach().numpy()).max(),np.abs(o[1].ravel()-r[1].detach().numpy().ravel()).max())
