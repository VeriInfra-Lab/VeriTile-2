"""Triton kernels for nanoGPT's token and position embedding (#199).

Written for this ticket; no third-party source. Kernels.lean transcribes the
same bodies. One program per token n < B * T; the token's position is n % T.
The row length C (n_embd) is masked inside a power-of-two block BLOCK >= C.
Token ids must lie in [0, V) (Spec.IdsInRange); nothing is claimed otherwise.
"""
import triton
import triton.language as tl


@triton.jit
def embedding_forward(idx, wte, wpe, out, T: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tok = tl.load(idx + pid)
    pos = pid % T
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    a = tl.load(wte + tok * C + cols, mask=mask)
    b = tl.load(wpe + pos * C + cols, mask=mask)
    tl.store(out + pid * C + cols, a + b, mask=mask)


@triton.jit
def embedding_backward(idx, dout, dwte, dwpe, T: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    # dwte holds the lm_head weight gradient on entry (tied weights).
    pid = tl.program_id(0)
    tok = tl.load(idx + pid)
    pos = pid % T
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    g = tl.load(dout + pid * C + cols, mask=mask)
    tl.atomic_add(dwte + tok * C + cols, g, mask=mask)
    tl.atomic_add(dwpe + pos * C + cols, g, mask=mask)
