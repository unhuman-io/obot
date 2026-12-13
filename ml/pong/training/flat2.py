"""flat2.py: rig2's and rig2play's flat.npy and room.npy for render.py (rig2play/flat.npy and track.npy are there already)"""
import glob,struct,numpy as np,cv2
half=lambda p:cv2.resize(p,(320,180),interpolation=cv2.INTER_AREA); C=np.load('rig2/corners.npy').astype(np.float32); M=cv2.getPerspectiveTransform(C/2,np.float32([[0,0],[640,0],[640,360],[0,360]]))
P=[cv2.resize(cv2.imread(f),(640,360),interpolation=cv2.INTER_AREA) for f in sorted(glob.glob('rig2/*.jpg'))]; np.save('rig2/flat.npy',np.stack([half(cv2.warpPerspective(p,M,(640,360))) for p in P])); np.save('rig2/room.npy',np.stack([half(p) for p in P[::7]]))
b=open('rig2play/frames.bin','rb').read(); o=i=0; R=[]
while o+12<=len(b):
    n=struct.unpack_from('<dI',b,o)[1]
    if i%30==0 and i<900: R.append(half(cv2.imdecode(np.frombuffer(b,np.uint8,n,o+12),cv2.IMREAD_REDUCED_COLOR_2)))
    o+=12+n; i+=1
np.save('rig2play/room.npy',np.stack(R)); print(len(P),len(R))
