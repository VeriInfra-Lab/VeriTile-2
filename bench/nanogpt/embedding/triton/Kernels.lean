import VeriTile.Triton

/-! Triton kernels for nanoGPT's token and position embedding (#199), written for
this ticket; `embedding.py` holds the same two kernels as Python source.
One program per token `n < B * T`; the token's position is `n % T`, and the row
length `C` is masked inside a power-of-two block `BLOCK ≥ C`. -/

namespace VeriTile.Bench.NanoGPT.Embedding.Kernels
open VeriTile.Triton

/-- `out[n, :] = wte[idx[n], :] + wpe[n % T, :]`. -/
def forwardKernel (idx wte wpe out : RegionName) (T C BLOCK : Nat) : ComputeKernel := triton {
  tl.region idx = tl.int64
  pid  = tl.program_id(0)
  tok  = tl.load(idx + pid)
  pos  = pid % $(T)
  cols = tl.arange(0, $(BLOCK))
  mask = cols < $(C)
  a    = tl.load(wte + tok * $(C) + cols, mask=mask)
  b    = tl.load(wpe + pos * $(C) + cols, mask=mask)
  tl.store(out + pid * $(C) + cols, a + b, mask=mask)
}

/-- Scatter-add of `dout[n, :]` into `dwte[idx[n], :]` and `dwpe[n % T, :]`. -/
def backwardKernel (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) : ComputeKernel := triton {
  tl.region idx = tl.int64
  pid  = tl.program_id(0)
  tok  = tl.load(idx + pid)
  pos  = pid % $(T)
  cols = tl.arange(0, $(BLOCK))
  mask = cols < $(C)
  g    = tl.load(dout + pid * $(C) + cols, mask=mask)
  tl.atomic_add(dwte + tok * $(C) + cols, g, mask=mask)
  tl.atomic_add(dwpe + pos * $(C) + cols, g, mask=mask)
}

/-- Negative example: `backwardKernel` with `tl.store` in place of `tl.atomic_add`. -/
def storeScatterKernel (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) : ComputeKernel := triton {
  tl.region idx = tl.int64
  pid  = tl.program_id(0)
  tok  = tl.load(idx + pid)
  pos  = pid % $(T)
  cols = tl.arange(0, $(BLOCK))
  mask = cols < $(C)
  g    = tl.load(dout + pid * $(C) + cols, mask=mask)
  tl.store(dwte + tok * $(C) + cols, g, mask=mask)
  tl.store(dwpe + pos * $(C) + cols, g, mask=mask)
}

end VeriTile.Bench.NanoGPT.Embedding.Kernels
