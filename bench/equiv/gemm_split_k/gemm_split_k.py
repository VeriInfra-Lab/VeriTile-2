"""Protocol-v1 V3.3 agreement pair, row-major C += A @ B with K=4."""

import triton
import triton.language as tl


@triton.jit
def gemmKernel(A, B, C, N: tl.constexpr):
    j = tl.program_id(0)
    a = (j // N) * 4
    b = j % N
    p0 = tl.load(A + a) * tl.load(B + b)
    p1 = tl.load(A + a + 1) * tl.load(B + b + N)
    p2 = tl.load(A + a + 2) * tl.load(B + b + 2 * N)
    p3 = tl.load(A + a + 3) * tl.load(B + b + 3 * N)
    old = tl.load(C + j)
    tl.store(C + j, old + p0 + p1 + p2 + p3)


@triton.jit
def splitKernel(A, B, C, N: tl.constexpr):
    j = tl.program_id(0)
    k = tl.program_id(1) * 2
    a = (j // N) * 4 + k
    b = j % N + k * N
    p0 = tl.load(A + a) * tl.load(B + b)
    p1 = tl.load(A + a + 1) * tl.load(B + b + N)
    tl.atomic_add(C + j, p0 + p1)


@triton.jit
def nonAtomicKernel(A, B, C, N: tl.constexpr):
    j = tl.program_id(0)
    k = tl.program_id(1) * 2
    a = (j // N) * 4 + k
    b = j % N + k * N
    p0 = tl.load(A + a) * tl.load(B + b)
    p1 = tl.load(A + a + 1) * tl.load(B + b + N)
    old = tl.load(C + j)
    tl.store(C + j, old + (p0 + p1))


def _launch(inputs, outputs, launch, kernel, parts):
    a, b, out = inputs['A'], inputs['B'], outputs['C']
    m, n = launch['M'], launch['N']
    if (a.shape != (m, 4) or b.shape != (4, n) or out.shape != (m, n)
            or any(not t.is_contiguous() for t in (a, b, out)) or min(m, n) < 1):
        raise ValueError('expected contiguous M by 4, 4 by N and M by N matrices')
    out.zero_()
    kernel[(m * n, parts)](a, b, out, n, num_warps=1, enable_fp_fusion=False)


def original(inputs, outputs, launch):
    _launch(inputs, outputs, launch, gemmKernel, 1)


def candidate(inputs, outputs, launch):
    _launch(inputs, outputs, launch, splitKernel, 2)
