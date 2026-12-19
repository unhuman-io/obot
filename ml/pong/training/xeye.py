"""xeye.py EYE.pt OUTDIR: a trained eye alone as eye.onnx and eye.bin (as gpu.py does for a whole player); player.npz stays what it was"""
import sys,numpy as np,cv2; from net import *
eye=Eye(); eye.load_state_dict(torch.load(sys.argv[1],map_location='cpu')); eye.eval()
class Maps(nn.Module):
    def __init__(s): super().__init__(); s.c=eye.c
    def forward(s,x): return s.c((x-.1)*5)
x=torch.rand(1,3,180,320); torch.onnx.export(Maps().eval(),x,sys.argv[2]+'/eye.onnx',input_names=['picture'],output_names=['maps'],opset_version=11,dynamo=False)
with open(sys.argv[2]+'/eye.bin','wb') as f:
    C=[m for m in eye.c if isinstance(m,nn.Conv2d)]; np.int32([320,180,len(C)]).tofile(f)
    for m in C: np.int32([m.in_channels,m.out_channels,m.kernel_size[0],m.stride[0],m.padding[0]]).tofile(f); m.weight.detach().numpy().tofile(f); m.bias.detach().numpy().tofile(f)
n=cv2.dnn.readNetFromONNX(sys.argv[2]+'/eye.onnx'); n.setInput(x.numpy()); print('difference',np.abs(n.forward()-Maps()(x).detach().numpy()).max())
