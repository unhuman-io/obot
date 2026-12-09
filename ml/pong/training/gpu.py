"""gpu.py NET.onnx OUTDIR: splits a player into eye.onnx and eye.bin (up to its three maps, for obot-segd and pong-eye) and player.npz (the rest, for numpy)"""
import sys,os,onnx,torch,numpy as np
from onnx import numpy_helper; from net import *
w={i.name:torch.tensor(numpy_helper.to_array(i)) for i in onnx.load(sys.argv[1]).graph.initializer}; eye,head=Eye(),Head(); os.makedirs(sys.argv[2],exist_ok=True)
for m,p in ((eye,'eye.'),(head,'head.')):
    for k,v in m.named_parameters():
        n=p+k; x=w[n] if n in w else None
        assert x is not None,(n,list(w)); v.data.copy_(x if x.shape==v.shape else x.T)
class Maps(nn.Module):
    def __init__(s): super().__init__(); s.c=eye.c
    def forward(s,x): return s.c((x-.1)*5)
torch.onnx.export(Maps().eval(),torch.rand(1,3,180,320),sys.argv[2]+'/eye.onnx',input_names=['picture'],output_names=['maps'],opset_version=11,dynamo=False)
np.savez(sys.argv[2]+'/player.npz',**{k.replace('.','_'):v.detach().numpy() for k,v in head.named_parameters()}); print([k for k,_ in head.named_parameters()])
with open(sys.argv[2]+'/eye.bin','wb') as f:
    C=[m for m in eye.c if isinstance(m,nn.Conv2d)]; np.int32([320,180,len(C)]).tofile(f)
    for m in C: np.int32([m.in_channels,m.out_channels,m.kernel_size[0],m.stride[0],m.padding[0]]).tofile(f); m.weight.detach().numpy().tofile(f); m.bias.detach().numpy().tofile(f)
