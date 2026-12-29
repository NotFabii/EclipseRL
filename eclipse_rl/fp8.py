"""FP8 (float8_e4m3fn) Linear layer with dynamic per-tensor scaling on SM >= 89 (Ada/Hopper/Blackwell).

Uses `torch._scaled_mm` for forward, dX, and dW Tensor Core GEMMs, paired with a lightweight runtime-compiled
NVRTC vectorized quantization kernel (pure stdlib `ctypes` + CUDA driver, automatic PyTorch fallback if NVRTC is
unavailable). Falls back cleanly to BF16/FP32 `F.linear` on CPU, SM < 89, or dimensions not divisible by 16.
"""
from __future__ import annotations

import copy
import ctypes
import math
import sys
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0
_SCALE_EPS = 1e-12

_NVRTC_SRC = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    float f;
    asm("mov.b32 %0, {0, %1};" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short cvt_e4m3x2(float f0, float f1) {
    unsigned short q2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q2) : "f"(f1), "f"(f0));
    return q2;
}

extern "C" __global__
void amax_bf16_pass1(const uint4* __restrict__ x, unsigned int* __restrict__ out_u32, int n_vec8) {
    unsigned int local_max = 0u;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec8; i += stride) {
        uint4 v = x[i];
        unsigned int a = v.x & 0x7FFF7FFFu;
        unsigned int b = v.y & 0x7FFF7FFFu;
        unsigned int c = v.z & 0x7FFF7FFFu;
        unsigned int d = v.w & 0x7FFF7FFFu;
        unsigned int a0 = a & 0xFFFFu; if (a0 >= 0x7F80u) a0 = 0u;
        unsigned int a1 = a >> 16;     if (a1 >= 0x7F80u) a1 = 0u;
        unsigned int b0 = b & 0xFFFFu; if (b0 >= 0x7F80u) b0 = 0u;
        unsigned int b1 = b >> 16;     if (b1 >= 0x7F80u) b1 = 0u;
        unsigned int c0 = c & 0xFFFFu; if (c0 >= 0x7F80u) c0 = 0u;
        unsigned int c1 = c >> 16;     if (c1 >= 0x7F80u) c1 = 0u;
        unsigned int d0 = d & 0xFFFFu; if (d0 >= 0x7F80u) d0 = 0u;
        unsigned int d1 = d >> 16;     if (d1 >= 0x7F80u) d1 = 0u;
        unsigned int m = max(max(max(a0, a1), max(b0, b1)), max(max(c0, c1), max(d0, d1)));
        if (m > local_max) local_max = m;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        unsigned int other = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        if (other > local_max) local_max = other;
    }
    __shared__ unsigned int smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        unsigned int v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0u;
        for (int offset = 16; offset > 0; offset >>= 1) {
            unsigned int other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane == 0) {
            atomicMax(out_u32, v);
        }
    }
}

extern "C" __global__
void quant_bf16_vec8(const uint4* __restrict__ x,
                     uint2* __restrict__ out,
                     const unsigned int* __restrict__ amax_u32,
                     float* __restrict__ scale_out,
                     int n_vec8) {
    unsigned short amax_h = (unsigned short)(*amax_u32);
    float amax_f = bf16_to_f32(amax_h);
    float scale = amax_f * (1.0f / 448.0f);
    if (!(scale >= 1e-12f) || !(scale < 1e30f)) scale = 1e-12f;
    float inv_s = 1.0f / scale;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        *scale_out = scale;
    }
    if (idx >= n_vec8) return;

    uint4 v = x[idx];
    unsigned short q0 = cvt_e4m3x2(bf16_to_f32(v.x & 0xFFFFu) * inv_s, bf16_to_f32(v.x >> 16) * inv_s);
    unsigned short q1 = cvt_e4m3x2(bf16_to_f32(v.y & 0xFFFFu) * inv_s, bf16_to_f32(v.y >> 16) * inv_s);
    unsigned short q2 = cvt_e4m3x2(bf16_to_f32(v.z & 0xFFFFu) * inv_s, bf16_to_f32(v.z >> 16) * inv_s);
    unsigned short q3 = cvt_e4m3x2(bf16_to_f32(v.w & 0xFFFFu) * inv_s, bf16_to_f32(v.w >> 16) * inv_s);

    uint2 res;
    res.x = ((unsigned int)q0) | (((unsigned int)q1) << 16);
    res.y = ((unsigned int)q2) | (((unsigned int)q3) << 16);
    out[idx] = res;
}

extern "C" __global__
void amax_f32_pass1(const uint4* __restrict__ x, unsigned int* __restrict__ out_u32, int n_vec4) {
    unsigned int local_max = 0u;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec4; i += stride) {
        uint4 v = x[i];
        unsigned int a = v.x & 0x7FFFFFFFu; if (a >= 0x7F800000u) a = 0u;
        unsigned int b = v.y & 0x7FFFFFFFu; if (b >= 0x7F800000u) b = 0u;
        unsigned int c = v.z & 0x7FFFFFFFu; if (c >= 0x7F800000u) c = 0u;
        unsigned int d = v.w & 0x7FFFFFFFu; if (d >= 0x7F800000u) d = 0u;
        unsigned int m = max(max(a, b), max(c, d));
        if (m > local_max) local_max = m;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        unsigned int other = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        if (other > local_max) local_max = other;
    }
    __shared__ unsigned int smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        unsigned int v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0u;
        for (int offset = 16; offset > 0; offset >>= 1) {
            unsigned int other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane == 0) {
            atomicMax(out_u32, v);
        }
    }
}

extern "C" __global__
void quant_f32_vec4(const float4* __restrict__ x,
                    unsigned int* __restrict__ out,
                    const unsigned int* __restrict__ amax_u32,
                    float* __restrict__ scale_out,
                    int n_vec4) {
    float amax_f = __uint_as_float(*amax_u32);
    float scale = amax_f * (1.0f / 448.0f);
    if (!(scale >= 1e-12f) || !(scale < 1e30f)) scale = 1e-12f;
    float inv_s = 1.0f / scale;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        *scale_out = scale;
    }
    if (idx >= n_vec4) return;

    float4 v = x[idx];
    unsigned short q0 = cvt_e4m3x2(v.x * inv_s, v.y * inv_s);
    unsigned short q1 = cvt_e4m3x2(v.z * inv_s, v.w * inv_s);
    out[idx] = ((unsigned int)q0) | (((unsigned int)q1) << 16);
}

extern "C" __global__
void transpose_u8_32x32(const unsigned char* __restrict__ src,
                        unsigned char* __restrict__ dst,
                        int rows, int cols) {
    __shared__ unsigned char tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < cols) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int r = y + j;
            if (r < rows) {
                tile[threadIdx.y + j][threadIdx.x] = src[(long long)r * cols + x];
            }
        }
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < rows) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int c = oy + j;
            if (c < cols) {
                dst[(long long)c * rows + ox] = tile[threadIdx.x][threadIdx.y + j];
            }
        }
    }
}
"""


class _NVRTCQuantizer:
    """Lazily compiled SM>=89 vectorized FP8 quantizer via NVRTC + CUDA driver (zero external deps)."""

    def __init__(self, device_index: int):
        self.device_index = device_index
        self.ok = False
        self._cuda = None
        self._mod = None
        self._fn_amax_bf16 = None
        self._fn_quant_bf16 = None
        self._fn_amax_f32 = None
        self._fn_quant_f32 = None
        self._fn_transpose_u8 = None
        self._try_init()

    def _try_init(self):
        try:
            nvrtc_names = ("nvrtc64_120_0.dll", "nvrtc64_124_0.dll") if sys.platform == "win32" else ("libnvrtc.so", "libnvrtc.so.12")
            cuda_names = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
            nvrtc = None
            for name in nvrtc_names:
                try:
                    nvrtc = ctypes.CDLL(name)
                    break
                except OSError:
                    continue
            cuda = None
            for name in cuda_names:
                try:
                    cuda = ctypes.CDLL(name)
                    break
                except OSError:
                    continue
            if nvrtc is None or cuda is None:
                return

            nvrtc.nvrtcCreateProgram.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
            ]
            nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.c_void_p]
            cuda.cuModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cuda.cuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
            cuda.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]

            prog = ctypes.c_void_p()
            if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _NVRTC_SRC.encode(), b"eclipse_fp8.cu", 0, None, None) != 0:
                return
            major, minor = torch.cuda.get_device_capability(self.device_index)
            arch = f"--gpu-architecture=compute_{min(major * 10 + minor, 90)}".encode()
            opts = (ctypes.c_char_p * 1)(arch)
            rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
            if rc != 0:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                return
            ptx_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx = ctypes.create_string_buffer(ptx_sz.value)
            nvrtc.nvrtcGetPTX(prog, ptx)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

            with torch.cuda.device(self.device_index):
                _ = torch.empty(1, device=torch.device("cuda", self.device_index))
                mod = ctypes.c_void_p()
                if cuda.cuModuleLoadData(ctypes.byref(mod), ptx) != 0:
                    return
                fns = {}
                for sym in (b"amax_bf16_pass1", b"quant_bf16_vec8", b"amax_f32_pass1", b"quant_f32_vec4", b"transpose_u8_32x32"):
                    f = ctypes.c_void_p()
                    if cuda.cuModuleGetFunction(ctypes.byref(f), mod, sym) != 0:
                        return
                    fns[sym] = f

            self._cuda = cuda
            self._mod = mod
            self._fn_amax_bf16 = fns[b"amax_bf16_pass1"]
            self._fn_quant_bf16 = fns[b"quant_bf16_vec8"]
            self._fn_amax_f32 = fns[b"amax_f32_pass1"]
            self._fn_quant_f32 = fns[b"quant_f32_vec4"]
            self._fn_transpose_u8 = fns[b"transpose_u8_32x32"]
            self.ok = True
        except Exception:
            self.ok = False

    def quantize_bf16(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amax_u32 = torch.zeros(1, device=x.device, dtype=torch.int32)
        scale = torch.empty((), device=x.device, dtype=torch.float32)
        out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
        n_vec8 = x.numel() // 8
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)

        p_x = ctypes.c_void_p(x.data_ptr())
        p_a = ctypes.c_void_p(amax_u32.data_ptr())
        c_n = ctypes.c_int(n_vec8)
        args1 = (ctypes.c_void_p * 3)(ctypes.addressof(p_x), ctypes.addressof(p_a), ctypes.addressof(c_n))
        blocks1 = min(256, max(1, (n_vec8 + 255) // 256))
        self._cuda.cuLaunchKernel(self._fn_amax_bf16, blocks1, 1, 1, 256, 1, 1, 0, stream, args1, None)

        p_o = ctypes.c_void_p(out.data_ptr())
        p_s = ctypes.c_void_p(scale.data_ptr())
        args2 = (ctypes.c_void_p * 5)(
            ctypes.addressof(p_x), ctypes.addressof(p_o), ctypes.addressof(p_a), ctypes.addressof(p_s), ctypes.addressof(c_n)
        )
        blocks2 = max(1, (n_vec8 + 255) // 256)
        self._cuda.cuLaunchKernel(self._fn_quant_bf16, blocks2, 1, 1, 256, 1, 1, 0, stream, args2, None)
        return out, scale

    def quantize_f32(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amax_u32 = torch.zeros(1, device=x.device, dtype=torch.int32)
        scale = torch.empty((), device=x.device, dtype=torch.float32)
        out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
        n_vec4 = x.numel() // 4
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)

        p_x = ctypes.c_void_p(x.data_ptr())
        p_a = ctypes.c_void_p(amax_u32.data_ptr())
        c_n = ctypes.c_int(n_vec4)
        args1 = (ctypes.c_void_p * 3)(ctypes.addressof(p_x), ctypes.addressof(p_a), ctypes.addressof(c_n))
        blocks1 = min(256, max(1, (n_vec4 + 255) // 256))
        self._cuda.cuLaunchKernel(self._fn_amax_f32, blocks1, 1, 1, 256, 1, 1, 0, stream, args1, None)

        p_o = ctypes.c_void_p(out.data_ptr())
        p_s = ctypes.c_void_p(scale.data_ptr())
        args2 = (ctypes.c_void_p * 5)(
            ctypes.addressof(p_x), ctypes.addressof(p_o), ctypes.addressof(p_a), ctypes.addressof(p_s), ctypes.addressof(c_n)
        )
        blocks2 = max(1, (n_vec4 + 255) // 256)
        self._cuda.cuLaunchKernel(self._fn_quant_f32, blocks2, 1, 1, 256, 1, 1, 0, stream, args2, None)
        return out, scale

    def transpose_fp8(self, q: torch.Tensor) -> torch.Tensor:
        rows, cols = q.shape
        out = torch.empty((cols, rows), device=q.device, dtype=torch.float8_e4m3fn)
        stream = ctypes.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
        p_s = ctypes.c_void_p(q.data_ptr())
        p_d = ctypes.c_void_p(out.data_ptr())
        c_r = ctypes.c_int(rows)
        c_c = ctypes.c_int(cols)
        args = (ctypes.c_void_p * 4)(ctypes.addressof(p_s), ctypes.addressof(p_d), ctypes.addressof(c_r), ctypes.addressof(c_c))
        gx = (cols + 31) // 32
        gy = (rows + 31) // 32
        self._cuda.cuLaunchKernel(self._fn_transpose_u8, gx, gy, 1, 32, 8, 1, 0, stream, args, None)
        return out


_NVRTC_CACHE: dict[int, _NVRTCQuantizer] = {}
_CAP_CACHE: dict[int, tuple[int, int]] = {}


def fp8_supported(device: torch.device | str | None = None) -> bool:
    """True when `torch._scaled_mm` FP8 E4M3 Tensor Cores are supported on `device` (CUDA SM >= 89)."""
    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return False
    if device is None:
        idx = torch.cuda.current_device()
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        idx = torch.cuda.current_device() if dev.index is None else dev.index
    cap = _CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _CAP_CACHE[idx] = cap
    return cap >= (8, 9)


def _get_nvrtc(device: torch.device) -> _NVRTCQuantizer | None:
    idx = torch.cuda.current_device() if device.index is None else device.index
    q = _NVRTC_CACHE.get(idx)
    if q is None:
        q = _NVRTCQuantizer(idx)
        _NVRTC_CACHE[idx] = q
    return q if q.ok else None


def quantize_fp8_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize contiguous tensor `x` to `float8_e4m3fn` with per-tensor FP32 scale.

    Returns `(x_fp8, scale)` such that `x_fp8.float() * scale ~= x`, guaranteed free of NaN/Inf.
    """
    xc = x.contiguous()
    if xc.is_cuda and xc.numel() > 0:
        nvrtc_q = _get_nvrtc(xc.device)
        if nvrtc_q is not None:
            if xc.dtype == torch.bfloat16 and (xc.numel() % 8 == 0) and (xc.data_ptr() % 16 == 0):
                return nvrtc_q.quantize_bf16(xc)
            if xc.dtype == torch.float32 and (xc.numel() % 4 == 0) and (xc.data_ptr() % 16 == 0):
                return nvrtc_q.quantize_f32(xc)

    # Pure-PyTorch fallback (also handles FP16 or unaligned sizes)
    xf = xc.float()
    mn, mx = torch.aminmax(xf)
    amax = torch.maximum(mx, -mn)
    scale = (amax * (1.0 / FP8_E4M3_MAX)).clamp_min(_SCALE_EPS)
    xq = (xf * (1.0 / scale)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return xq, scale


def _fp8_transpose(q: torch.Tensor) -> torch.Tensor:
    """Transpose a 2D `float8_e4m3fn` tensor into a contiguous row-major `float8_e4m3fn` tensor."""
    if q.is_cuda and q.is_contiguous() and q.numel() > 0:
        nvrtc_q = _get_nvrtc(q.device)
        if nvrtc_q is not None:
            return nvrtc_q.transpose_fp8(q)
    return q.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)


def _scaled_mm(
    a_q: torch.Tensor,
    b_q_col: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    fast_accum: bool = True,
) -> torch.Tensor:
    if bias is not None and out_dtype in (torch.bfloat16, torch.float16):
        b_cast = bias if bias.dtype == out_dtype else bias.to(out_dtype)
        return torch._scaled_mm(
            a_q, b_q_col, scale_a=scale_a, scale_b=scale_b, bias=b_cast,
            out_dtype=out_dtype, use_fast_accum=fast_accum,
        )
    out = torch._scaled_mm(
        a_q, b_q_col, scale_a=scale_a, scale_b=scale_b,
        out_dtype=out_dtype, use_fast_accum=fast_accum,
    )
    if bias is not None:
        out = out + (bias if bias.dtype == out_dtype else bias.to(out_dtype))
    return out


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        w_q_cached: torch.Tensor | None,
        w_scale_cached: torch.Tensor | None,
        out_dtype: torch.dtype,
        fast_accum: bool,
    ) -> torch.Tensor:
        x_q, x_scale = quantize_fp8_e4m3(x_2d)
        if w_q_cached is not None and w_scale_cached is not None:
            w_q, w_scale = w_q_cached, w_scale_cached
        else:
            w_q, w_scale = quantize_fp8_e4m3(weight)

        out = _scaled_mm(x_q, w_q.t(), x_scale, w_scale, out_dtype=out_dtype, bias=bias, fast_accum=fast_accum)
        ctx.save_for_backward(x_q, x_scale, w_q, w_scale)
        ctx.has_bias = bias is not None
        ctx.x_dtype = x_2d.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else out_dtype
        ctx.fast_accum = fast_accum
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_q, x_scale, w_q, w_scale = ctx.saved_tensors
        dy = grad_output.contiguous()
        dy_q, dy_scale = quantize_fp8_e4m3(dy)

        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            w_qt = _fp8_transpose(w_q)  # [K, N] row-major -> .t() is [N, K] col-major
            dx = _scaled_mm(dy_q, w_qt.t(), dy_scale, w_scale, out_dtype=ctx.x_dtype, fast_accum=ctx.fast_accum)

        if ctx.needs_input_grad[1]:
            dy_qt = _fp8_transpose(dy_q)  # [N, M] row-major
            x_qt = _fp8_transpose(x_q)    # [K, M] row-major -> .t() is [M, K] col-major
            dw = _scaled_mm(dy_qt, x_qt.t(), dy_scale, x_scale, out_dtype=ctx.w_dtype, fast_accum=ctx.fast_accum)

        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = dy.sum(dim=0, dtype=torch.float32).to(ctx.b_dtype)

        return dx, dw, db, None, None, None, None


class FP8Linear(nn.Module):
    """Drop-in replacement for `nn.Linear` accelerated with FP8 (`float8_e4m3fn`) Tensor Cores on SM >= 89.

    Automatically falls back to standard `F.linear` (BF16/FP32) whenever:
    - Running on CPU or CUDA SM < 89
    - `M`, `in_features`, or `out_features` is not a positive multiple of 16
    - Input dtype is `float64`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        fast_accum: bool = True,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fast_accum = bool(fast_accum)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

        # Version-tracked quantized weight cache (bypassed during CUDA graph capture for safety)
        self._w_cache_ver: int = -1
        self._w_cache_ptr: int = -1
        self._w_q: torch.Tensor | None = None
        self._w_scale: torch.Tensor | None = None

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    @classmethod
    def from_linear(cls, linear: nn.Linear, fast_accum: bool = True) -> "FP8Linear":
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
            fast_accum=fast_accum,
        )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer

    def _can_use_fp8(self, x_2d: torch.Tensor) -> bool:
        if not x_2d.is_cuda or not self.weight.is_cuda:
            return False
        if x_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        M, K = x_2d.shape
        N = self.out_features
        if M < 16 or K < 16 or N < 16 or (M % 16) != 0 or (K % 16) != 0 or (N % 16) != 0:
            return False
        return fp8_supported(x_2d.device)

    def _get_cached_weight(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # Never rely on a pre-captured cache during CUDA graph capture so replays see updated weights
        if torch.cuda.is_current_stream_capturing():
            return None, None
        ver = self.weight._version
        ptr = self.weight.data_ptr()
        if self._w_q is None or self._w_cache_ver != ver or self._w_cache_ptr != ptr:
            with torch.no_grad():
                self._w_q, self._w_scale = quantize_fp8_e4m3(self.weight.detach())
            self._w_cache_ver = ver
            self._w_cache_ptr = ptr
        return self._w_q, self._w_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)

        if not self._can_use_fp8(x_2d):
            w = self.weight if self.weight.dtype == x_2d.dtype else self.weight.to(x_2d.dtype)
            b = None if self.bias is None else (self.bias if self.bias.dtype == x_2d.dtype else self.bias.to(x_2d.dtype))
            return F.linear(x_2d, w, b).reshape(*orig_shape[:-1], self.out_features)

        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x_2d.dtype
        if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            out_dtype = torch.bfloat16

        w_q, w_scale = self._get_cached_weight()
        if not torch.is_grad_enabled() or not (x_2d.requires_grad or self.weight.requires_grad or (self.bias is not None and self.bias.requires_grad)):
            x_q, x_scale = quantize_fp8_e4m3(x_2d)
            if w_q is None or w_scale is None:
                w_q, w_scale = quantize_fp8_e4m3(self.weight)
            out = _scaled_mm(x_q, w_q.t(), x_scale, w_scale, out_dtype=out_dtype, bias=self.bias, fast_accum=self.fast_accum)
        else:
            out = _FP8LinearFn.apply(x_2d, self.weight, self.bias, w_q, w_scale, out_dtype, self.fast_accum)

        return out.reshape(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, fast_accum={self.fast_accum}"


def convert_to_fp8(
    module: nn.Module,
    min_dim: int = 256,
    skip_names: Iterable[str] = ("policy_head", "value_head"),
    inplace: bool = True,
    fast_accum: bool = True,
) -> nn.Module:
    """Recursively replace qualifying hidden `nn.Linear` layers in `module` with `FP8Linear`.

    Skips any layer where:
    - Its local name or full dotted path matches an entry in `skip_names`
    - `in_features < min_dim` or `out_features < min_dim`
    - `in_features` or `out_features` is not divisible by 16
    """
    target = module if inplace else copy.deepcopy(module)
    skip_set = set(skip_names)

    def _should_skip(local_name: str, full_name: str) -> bool:
        if local_name in skip_set or full_name in skip_set:
            return True
        for s in skip_set:
            if full_name.endswith(f".{s}") or f".{s}." in full_name:
                return True
        return False

    def _recurse(mod: nn.Module, prefix: str):
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if _should_skip(name, full):
                continue
            if type(child) is nn.Linear:
                if (
                    child.in_features >= min_dim
                    and child.out_features >= min_dim
                    and child.in_features % 16 == 0
                    and child.out_features % 16 == 0
                ):
                    setattr(mod, name, FP8Linear.from_linear(child, fast_accum=fast_accum))
            else:
                _recurse(child, full)

    _recurse(target, "")
    return target
