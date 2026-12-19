import numpy as np, cv2
class Rec:
    def __init__(s, d):
        s.d=d; z=np.load(d+'/log.npz'); s.f, s.m = z['frames'], z['motor']; s.b=open(d+'/frames.bin','rb').read()
    def __len__(s): return len(s.f)
    def img(s,i,flag=cv2.IMREAD_COLOR):
        r=s.f[i]; return cv2.imdecode(np.frombuffer(s.b[int(r[2]):int(r[2]+r[3])],np.uint8),flag)
# court coordinates: 640 wide, 360 high, from the corners of the display's picture
Q = np.float32([[162,30],[1043,52],[1122,542],[63,535]])
W, H = 640, 360
M = cv2.getPerspectiveTransform(Q, np.float32([[0,0],[W,0],[W,H],[0,H]]))
def flat(im): return cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_AREA)
def find(im, flat_already=False):
    """ball (x, y) or None, our paddle's middle or nan, the machine's: court pixels"""
    f = (im if flat_already else flat(im)).astype(int); d = f[...,2] - f[...,0]; d[:, :4] = 0; d[:5] = 0; d[-5:] = 0; d[:, -4:] = 0
    ball = None; y, x = np.unravel_index(d.argmax(), d.shape)
    if d[y, x] > 22:
        y0, x0 = max(0, y-5), max(0, x-9); w = d[y0:y+6, x0:x+10] * (d[y0:y+6, x0:x+10] > 12); Y, X = np.nonzero(w); ww = w[Y, X]; ball = (x0 + (X*ww).sum()/ww.sum(), y0 + (Y*ww).sum()/ww.sum())
    def pad(v):
        c = np.convolve(v - np.median(v), np.ones(59), 'same'); c[:29] = c[-29:] = -1; k = int(c.argmax()); return float(k) if c[k] > 59 * 12 else np.nan
    return ball, pad(f[4:-4, 8:13, 1].max(1)) + 4, pad(f[4:-4, 630:638, 1].max(1)) + 4
