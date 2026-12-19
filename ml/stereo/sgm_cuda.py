"""Stereo depth by semi-global matching on an NVIDIA GPU, with nothing but the CUDA driver and
its run-time compiler (libnvrtc): for measuring what a Jetson can do where NVIDIA's VPI is not
installed. 9x7 census, 4 paths (left, right, up, down), uniqueness and left-right check, subpixel.

    python sgm_cuda.py PAIR.npy --disp 64 --scale 2 --times 50 --out disparity.npy

PAIR.npy is height x width x 2 (left, right; rectified, uint8). Prints the time of each step.
--rate N runs N pictures a second, as a robot would, in place of one after another.

Measured on r1 (the first Jetson Nano, 128 Maxwell cores), 2026-12-18, obot-segd running beside
it, the library path set to /usr/local/cuda-10.2/lib64:
    320x240,  64 disparities:  35 ms a picture (worst 61)
    640x480,  64 disparities: 146 ms
    640x480, 128 disparities: 525 ms
Against the D435's own depth, from the same infrared pair (its dots on, one scene, 1 to 2.4 m):
median difference 1.7 % at 640x480 and 2.1 % at 320x240. Nothing was measured closer than that.

Do not stream the D435's infrared pair while obot-ui reads its depth over USB 2: data is lost, and
the page's depth pictures stay shifted until its v4l2-ctl is started again."""

from __future__ import annotations

import argparse
import ctypes as C
import ctypes.util
import glob
import time

import numpy as np

SOURCE = r"""
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned long long u64;

extern "C" __global__ void census(const u8* im, u64* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return;
    int x = i % w, y = i / w; u8 c = im[i]; u64 b = 0;
    for (int v = -3; v <= 3; v++) for (int u = -4; u <= 4; u++) {
        if (!u && !v) continue;
        int xx = min(max(x + u, 0), w - 1), yy = min(max(y + v, 0), h - 1);
        b = (b << 1) | (im[yy * w + xx] > c);
    }
    out[i] = b;
}

// The smallest of the values of all D threads of the block (D is a multiple of 32).
__device__ __forceinline__ int least(int v, int d, volatile int* box) {
    for (int s = 16; s; s >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, s));
    if ((d & 31) == 0) box[d >> 5] = v;
    __syncthreads();
    int m = box[0]; for (int k = 1; k < D / 32; k++) m = min(m, (int)box[k]);
    return m;
}

// One block walks one line of pixels, one thread for each disparity.
extern "C" __global__ void path(const u64* L, const u64* R, u8* out, int w, int h, int way, int P1, int P2) {
    __shared__ int prev[D + 2]; __shared__ int box[D / 32];
    int d = threadIdx.x, line = blockIdx.x, across = way < 2;
    int n = across ? w : h, best = 0;
    prev[d + 1] = 0; if (d == 0) { prev[0] = 1 << 20; prev[D + 1] = 1 << 20; }
    __syncthreads();
    for (int k = 0; k < n; k++) {
        int p = (way & 1) ? n - 1 - k : k;
        int x = across ? p : line, y = across ? line : p, i = y * w + x;
        int c = x >= d ? __popcll(L[i] ^ R[i - d]) : 31;
        int v = min(min(prev[d + 1], min(prev[d], prev[d + 2]) + P1), best + P2) - best + c;
        __syncthreads();
        prev[d + 1] = v;
        best = least(v, d, box);          // (its barrier also publishes prev)
        out[(size_t)i * D + d] = (u8)v;
        __syncthreads();
    }
}

// Sum of the paths and the best disparity of each pixel of the left picture. Each also puts
// itself forward for the pixel of the right picture it points at, where the cheapest wins.
extern "C" __global__ void choose(const u8* a, const u8* b, const u8* c, const u8* e, float* out, unsigned* right, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return;
    size_t o = (size_t)i * D; u16 S[D];
    int m = 1 << 15, at = 0, second = 1 << 15;
    for (int k = 0; k < D; k++) {
        S[k] = (u16)((int)a[o + k] + b[o + k] + c[o + k] + e[o + k]);
        if (S[k] < m) { m = S[k]; at = k; }
    }
    for (int k = 0; k < D; k++) if (k < at - 1 || k > at + 1) second = min(second, (int)S[k]);
    float d = at;
    if (at > 0 && at < D - 1) {
        int l = S[at - 1], r = S[at + 1], q = l + r - 2 * m;
        if (q > 0) d += 0.5f * (l - r) / q;
    }
    out[i] = (m < 0.95f * second) ? d : -1.f;
    if (i % w >= at) atomicMin(&right[i - at], ((unsigned)m << 16) | at);
}

extern "C" __global__ void check(float* d, const unsigned* right, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return;
    if (d[i] < 0) return;
    int k = (int)(d[i] + 0.5f), x = i % w;
    if (x < k || abs((int)(right[i - k] & 0xffff) - k) > 1) d[i] = -1.f;
}
"""


class Sgm:
    def __init__(self, width: int, height: int, disparities: int = 64, p1: int = 7, p2: int = 86):
        if disparities % 32:
            raise ValueError("the number of disparities has to be a multiple of 32")
        self.w, self.h, self.d, self.p1, self.p2 = width, height, disparities, p1, p2
        self.cu = C.CDLL("libcuda.so.1")
        self._ok(self.cu.cuInit(0))
        device = C.c_int()
        self._ok(self.cu.cuDeviceGet(C.byref(device), 0))
        major, minor = C.c_int(), C.c_int()
        self._ok(self.cu.cuDeviceComputeCapability(C.byref(major), C.byref(minor), device))
        self.context = C.c_void_p()
        # 4: wait for the GPU asleep, not spinning on a CPU the robot needs
        self._ok(self.cu.cuCtxCreate_v2(C.byref(self.context), 4, device))
        code = self._compile(f"{major.value}{minor.value}")
        self.module = C.c_void_p()
        self._ok(self.cu.cuModuleLoadData(C.byref(self.module), code))
        self.f = {}
        for name in ("census", "path", "choose", "check"):
            self.f[name] = C.c_void_p()
            self._ok(self.cu.cuModuleGetFunction(C.byref(self.f[name]), self.module, name.encode()))
        n = width * height
        self.mem = {k: self._alloc(s) for k, s in dict(
            l=n, r=n, cl=8 * n, cr=8 * n, out=4 * n, right=4 * n,
            p0=n * disparities, p1=n * disparities, p2=n * disparities, p3=n * disparities).items()}
        self.bytes = n * (2 + 16 + 4 + 4 + 4 * disparities)

    def _ok(self, r: int) -> None:
        if r:
            raise OSError(f"CUDA error {r}")

    def _compile(self, arch: str) -> bytes:
        names = [ctypes.util.find_library("nvrtc"), *glob.glob("/usr/lib/aarch64-linux-gnu/libnvrtc.so*"),
                 *glob.glob("/usr/local/cuda*/lib*/libnvrtc.so*")]
        try:
            import nvidia.cu13 as bundled   # (PyTorch brings its own)
            names += glob.glob(list(bundled.__path__)[0] + "/lib/libnvrtc.so*")
        except ImportError:
            pass
        for name in names:
            try:
                rtc = C.CDLL(name) if name else None
            except OSError:
                continue
            if rtc:
                break
        else:
            raise OSError("no libnvrtc found")
        program = C.c_void_p()
        rtc.nvrtcCreateProgram(C.byref(program), SOURCE.encode(), b"sgm.cu", 0, None, None)
        options = [f"--gpu-architecture=compute_{arch}".encode(), f"-DD={self.d}".encode()]
        r = rtc.nvrtcCompileProgram(program, len(options), (C.c_char_p * len(options))(*options))
        size = C.c_size_t()
        if r:
            rtc.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise OSError(log.value.decode())
        rtc.nvrtcGetPTXSize(program, C.byref(size))
        ptx = C.create_string_buffer(size.value)
        rtc.nvrtcGetPTX(program, ptx)
        return ptx.raw

    def _alloc(self, size: int) -> C.c_uint64:
        p = C.c_uint64()
        self._ok(self.cu.cuMemAlloc_v2(C.byref(p), C.c_size_t(size)))
        return p

    def _run(self, name: str, blocks: int, threads: int, *args) -> None:
        pointers = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
        self._ok(self.cu.cuLaunchKernel(self.f[name], blocks, 1, 1, threads, 1, 1, 0, None, pointers, None))

    def __call__(self, left: np.ndarray, right: np.ndarray, times: dict | None = None) -> np.ndarray:
        m, w, h = self.mem, C.c_int(self.w), C.c_int(self.h)
        n = self.w * self.h
        t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            if times is not None:
                self._ok(self.cu.cuCtxSynchronize())
                now = time.perf_counter()
                times.setdefault(name, []).append((now - t) * 1000)
                t = now

        for k, image in (("l", left), ("r", right)):
            image = np.ascontiguousarray(image)
            self._ok(self.cu.cuMemcpyHtoD_v2(m[k], image.ctypes.data_as(C.c_void_p), C.c_size_t(n)))
        lap("upload")
        per = -(-n // 256)
        self._run("census", per, 256, m["l"], m["cl"], w, h)
        self._run("census", per, 256, m["r"], m["cr"], w, h)
        lap("census")
        for way in range(4):
            self._run("path", self.h if way < 2 else self.w, self.d, m["cl"], m["cr"], m[f"p{way}"], w, h,
                      C.c_int(way), C.c_int(self.p1), C.c_int(self.p2))
        lap("paths")
        self._ok(self.cu.cuMemsetD32_v2(m["right"], C.c_uint(0xFFFFFFFF), C.c_size_t(n)))
        self._run("choose", per, 256, m["p0"], m["p1"], m["p2"], m["p3"], m["out"], m["right"], w, h)
        self._run("check", per, 256, m["out"], m["right"], w, h)
        lap("choose")
        out = np.empty((self.h, self.w), np.float32)
        self._ok(self.cu.cuMemcpyDtoH_v2(out.ctypes.data_as(C.c_void_p), m["out"], C.c_size_t(4 * n)))
        lap("download")
        return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pair")
    a.add_argument("--disp", type=int, default=64)
    a.add_argument("--scale", type=int, default=1, help="make the pictures this many times smaller first")
    a.add_argument("--times", type=int, default=30)
    a.add_argument("--rate", type=float, default=0.0)
    a.add_argument("--out")
    o = a.parse_args()
    pair = np.load(o.pair)
    if o.scale > 1:
        s = o.scale
        h, w = pair.shape[0] // s * s, pair.shape[1] // s * s
        pair = pair[:h, :w].reshape(h // s, s, w // s, s, 2).mean((1, 3)).astype(np.uint8)
    t = time.perf_counter()
    sgm = Sgm(pair.shape[1], pair.shape[0], o.disp)
    print(f"{sgm.w}x{sgm.h}, {o.disp} disparities: ready in {time.perf_counter() - t:.1f} s, "
          f"{sgm.bytes / 1e6:.0f} MB of pictures and costs")
    sgm(pair[..., 0], pair[..., 1])
    whole, steps = [], {}
    for _ in range(o.times):
        t = time.perf_counter()
        disparity = sgm(pair[..., 0], pair[..., 1])
        whole.append((time.perf_counter() - t) * 1000)
        if o.rate:
            time.sleep(max(0.0, 1 / o.rate - (time.perf_counter() - t)))
    for _ in range(5):
        sgm(pair[..., 0], pair[..., 1], steps)
    print(f"a picture: median {np.median(whole):.1f} ms, worst {max(whole):.1f} ms; found {np.mean(disparity >= 0):.2f}; steps "
          + ", ".join(f"{k} {np.median(v):.1f}" for k, v in steps.items()))
    if o.out:
        np.save(o.out, disparity)


if __name__ == "__main__":
    main()
