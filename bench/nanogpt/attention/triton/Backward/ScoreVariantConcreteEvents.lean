import bench.nanogpt.attention.triton.Backward.ScoreVariantEvents
import VeriTile.Meta.StatementAudit

/-! Concrete score-variant FA-1 backward kernels and event-level correctness
theorems (#1946 = #1286 items 2 and 3 for manifest rows 122–126).

While `ScoreVariantEvents.lean` states generic event-level backward theorems
over an arbitrary `ProgramRun` family (with `dK`/`dV` passed through via
`hDKBlock`/`hDVBlock`/`hPreserve`), this module supplies concrete Triton
backward kernels and proves full event-level correctness directly from physical
inputs for all five score-variant rows:

- Row 122 (`fa1BackwardAtomicDQScoreVariantKernel`, `scoreVariant_correct`):
  general score variant with physical `mask`, `score`, and `scoreGrad` input
  regions.
- Row 123 (`fa1BackwardAtomicDQAlibiKernel`, `alibi_correct`):
  self-contained ALiBi backward kernel over the 8 standard regions.
- Row 124 (`fa1BackwardAtomicDQSlidingWindowKernel`, `slidingWindow_correct`):
  self-contained sliding-window backward kernel over the 8 standard regions.
- Row 125 (`fa1BackwardAtomicDQSoftcapKernel`, `softcap_correct`):
  self-contained Gemma-style softcap backward kernel (including the in-kernel
  `1 - tanh(raw / softcap)^2` derivative) over the 8 standard regions.
- Row 126 (`fa1BackwardAtomicDQAlibiSlidingSoftcapKernel`,
  `alibiSlidingSoftcap_correct`):
  self-contained combined ALiBi + sliding-window + softcap backward kernel over
  the 8 standard regions.

No `GridLaunchedAtomic`, `GridLaunchedRMW`, `hNoOrdinaryWrite`,
`hAtomicContrib`, or passed-through `hDKBlock`/`hDVBlock`/`hPreserve` appears in
any statement. Every program completes from physical inputs, emits its
statefully computed atomic-add events (`Kernel.AtomicTraceStateful`), every
permutation `sched` of all programs' events accumulates `dQ`, each `dK`/`dV`
cell is read back by its unique owning program and preserved byte-for-byte by
every other program, and all physical input regions are preserved.

Includes non-vacuous nonzero satisfying instances covering all five rows
122–126 and load-bearing negative checks refuting perturbed score-variant
parameters, missing softcap derivative, and dropped block traces. -/

namespace VeriTile.Bench.NanoGPT.Attention.ScoreVariantConcreteEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Examples.FA1Score
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents
  (Regions Tensors Inputs rowOff blockOff writes distinct unique_block)
open scoped BigOperators

/-! ### Physical regions and inputs for the general score-variant kernel (row 122) -/

/-- Physical regions for the general score-variant FA-1 backward launch
(extending the 8 standard `Regions` with `mask`, `score`, and `scoreGrad`). -/
structure ScoreVariantRegions where
  base : Regions
  mask : RegionName
  score : RegionName
  scoreGrad : RegionName

def ScoreVariantRegions.distinct (r : ScoreVariantRegions) : Prop :=
  ([r.base.q, r.base.k, r.base.v, r.base.dO, r.base.lse,
    r.mask, r.score, r.scoreGrad,
    r.base.dQ, r.base.dK, r.base.dV] : List RegionName).Nodup

/-- Row-major real mask tensor in `maskReg` realizing boolean visibility `visible`:
cell `(i, j)` is strictly positive iff `visible i j = true`. -/
def MaskLoaded {M S : Nat} (s : BlockState) (maskReg : RegionName)
    (visible : Fin M → Fin S → Bool) : Prop :=
  ∀ (i : Fin M) (j : Fin S),
    decide (0 < s.readMem maskReg (i.val * S + j.val)) = visible i j

/-- Row-major real matrix in `reg` realizing `f : Fin M → Fin S → ℝ`. -/
def MatrixLoaded {M S : Nat} (s : BlockState) (reg : RegionName)
    (f : Fin M → Fin S → ℝ) : Prop :=
  ∀ (i : Fin M) (j : Fin S),
    s.readMem reg (i.val * S + j.val) = f i j

/-- All eight physical input tensors for the general score-variant kernel
(the five base tensors plus `mask`, `score`, and `scoreGrad`). -/
structure ScoreVariantInputs {M D B N : Nat} (r : ScoreVariantRegions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s : BlockState) : Prop where
  base : Inputs r.base x s
  mask : MaskLoaded s r.mask visible
  scoreLoaded : MatrixLoaded s r.score score
  scoreGradLoaded : MatrixLoaded s r.scoreGrad scoreGrad

/-! ### Concrete Triton backward kernels for rows 122–126 -/

/-- Concrete general score-variant FA-1 backward kernel with atomic `dQ`
accumulation and ordinary `dK`/`dV` stores (row 122). -/
def fa1BackwardAtomicDQScoreVariantKernel
    (qReg kReg vReg dOReg lseReg maskReg scoreReg scoreGradReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks : Nat) (scale : ℝ) : ComputeKernel := triton {
  block_n := tl.program_id(0)
  offs_m  := tl.arange(0, $(M))
  offs_b  := block_n * $(Bk) + tl.arange(0, $(Bk))
  offs_n  := tl.arange(0, $(Bk * numKVBlocks))
  offs_d  := tl.arange(0, $(D))

  q_ptrs       := offs_m[:, None] * $(D) + offs_d[None, :]
  do_ptrs      := offs_m[:, None] * $(D) + offs_d[None, :]
  k_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_all_ptrs   := offs_n[:, None] * $(D) + offs_d[None, :]

  q       := tl.load($(qReg) + q_ptrs)
  dO      := tl.load($(dOReg) + do_ptrs)
  lse     := tl.load($(lseReg) + offs_m)
  k_block := tl.load($(kReg) + k_block_ptrs)
  v_block := tl.load($(vReg) + v_block_ptrs)
  v_all   := tl.load($(vReg) + v_all_ptrs)

  mat_all_ptrs     := offs_m[:, None] * $(Bk * numKVBlocks) + offs_n[None, :]
  mat_block_ptrs   := offs_m[:, None] * $(Bk * numKVBlocks) + offs_b[None, :]
  mask_all_v       := tl.load($(maskReg) + mat_all_ptrs)
  mask_blk_v       := tl.load($(maskReg) + mat_block_ptrs)
  score_all_v      := tl.load($(scoreReg) + mat_all_ptrs)
  score_blk_v      := tl.load($(scoreReg) + mat_block_ptrs)
  score_grad_block := tl.load($(scoreGradReg) + mat_block_ptrs)
  mask_all         := mask_all_v > 0.0
  scores_all       := tl.where(mask_all, score_all_v, -inf)
  mask_block       := mask_blk_v > 0.0
  scores_block     := tl.where(mask_block, score_blk_v, -inf)

  p_all    := tl.exp(scores_all - lse[:, None])
  dP_all   := tl.dot(dO, tl.trans(v_all))
  corr     := tl.sum(p_all * dP_all, axis = 1)
  p_block  := tl.exp(scores_block - lse[:, None])
  dV_block := tl.dot(tl.trans(p_block), dO)
  dP_block := tl.dot(dO, tl.trans(v_block))
  dS_block := p_block * (dP_block - corr[:, None])
  dS_eff   := dS_block * score_grad_block
  dQ_part  := tl.dot(dS_eff, k_block) * $(scale)
  dK_block := tl.dot(tl.trans(dS_eff), q) * $(scale)

  tl.atomic_add($(dQReg) + q_ptrs, dQ_part)
  tl.store($(dKReg) + k_block_ptrs, dK_block)
  tl.store($(dVReg) + v_block_ptrs, dV_block)
}

/-- Concrete ALiBi FA-1 backward kernel with atomic `dQ` accumulation and
ordinary `dK`/`dV` stores over the 8 standard regions (row 123). -/
def fa1BackwardAtomicDQAlibiKernel
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks qStart : Nat) (scale slope : ℝ) : ComputeKernel := triton {
  block_n := tl.program_id(0)
  offs_m  := tl.arange(0, $(M))
  offs_b  := block_n * $(Bk) + tl.arange(0, $(Bk))
  offs_n  := tl.arange(0, $(Bk * numKVBlocks))
  offs_d  := tl.arange(0, $(D))

  q_ptrs       := offs_m[:, None] * $(D) + offs_d[None, :]
  do_ptrs      := offs_m[:, None] * $(D) + offs_d[None, :]
  k_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_all_ptrs   := offs_n[:, None] * $(D) + offs_d[None, :]

  q       := tl.load($(qReg) + q_ptrs)
  dO      := tl.load($(dOReg) + do_ptrs)
  lse     := tl.load($(lseReg) + offs_m)
  k_block := tl.load($(kReg) + k_block_ptrs)
  v_block := tl.load($(vReg) + v_block_ptrs)
  v_all   := tl.load($(vReg) + v_all_ptrs)

  k_all_ptrs := offs_n[:, None] * $(D) + offs_d[None, :]
  k_all      := tl.load($(kReg) + k_all_ptrs)
  raw_all    := tl.dot(q, tl.trans(k_all)) * $(scale)
  raw_block  := tl.dot(q, tl.trans(k_block)) * $(scale)

  offs_q       := $(qStart) + offs_m
  delta_all    := tl.toReal(offs_n[None, :]) - tl.toReal(offs_q[:, None])
  dist_all     := tl.max(delta_all, 0 - delta_all)
  scores_all   := raw_all + (0 - $(slope) * dist_all)
  delta_block  := tl.toReal(offs_b[None, :]) - tl.toReal(offs_q[:, None])
  dist_block   := tl.max(delta_block, 0 - delta_block)
  scores_block := raw_block + (0 - $(slope) * dist_block)

  p_all    := tl.exp(scores_all - lse[:, None])
  dP_all   := tl.dot(dO, tl.trans(v_all))
  corr     := tl.sum(p_all * dP_all, axis = 1)
  p_block  := tl.exp(scores_block - lse[:, None])
  dV_block := tl.dot(tl.trans(p_block), dO)
  dP_block := tl.dot(dO, tl.trans(v_block))
  dS_block := p_block * (dP_block - corr[:, None])
  dQ_part  := tl.dot(dS_block, k_block) * $(scale)
  dK_block := tl.dot(tl.trans(dS_block), q) * $(scale)

  tl.atomic_add($(dQReg) + q_ptrs, dQ_part)
  tl.store($(dKReg) + k_block_ptrs, dK_block)
  tl.store($(dVReg) + v_block_ptrs, dV_block)
}

/-- Concrete sliding-window FA-1 backward kernel with atomic `dQ` accumulation
and ordinary `dK`/`dV` stores over the 8 standard regions (row 124). -/
def fa1BackwardAtomicDQSlidingWindowKernel
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks qStart window : Nat) (scale : ℝ) : ComputeKernel := triton {
  block_n := tl.program_id(0)
  offs_m  := tl.arange(0, $(M))
  offs_b  := block_n * $(Bk) + tl.arange(0, $(Bk))
  offs_n  := tl.arange(0, $(Bk * numKVBlocks))
  offs_d  := tl.arange(0, $(D))

  q_ptrs       := offs_m[:, None] * $(D) + offs_d[None, :]
  do_ptrs      := offs_m[:, None] * $(D) + offs_d[None, :]
  k_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_all_ptrs   := offs_n[:, None] * $(D) + offs_d[None, :]

  q       := tl.load($(qReg) + q_ptrs)
  dO      := tl.load($(dOReg) + do_ptrs)
  lse     := tl.load($(lseReg) + offs_m)
  k_block := tl.load($(kReg) + k_block_ptrs)
  v_block := tl.load($(vReg) + v_block_ptrs)
  v_all   := tl.load($(vReg) + v_all_ptrs)

  k_all_ptrs := offs_n[:, None] * $(D) + offs_d[None, :]
  k_all      := tl.load($(kReg) + k_all_ptrs)
  raw_all    := tl.dot(q, tl.trans(k_all)) * $(scale)
  raw_block  := tl.dot(q, tl.trans(k_block)) * $(scale)

  offs_q       := $(qStart) + offs_m
  delta_all    := tl.toReal(offs_n[None, :]) - tl.toReal(offs_q[:, None])
  dist_all     := tl.max(delta_all, 0 - delta_all)
  mask_all     := dist_all < $((window : ℝ))
  scores_all   := tl.where(mask_all, raw_all, -inf)
  delta_block  := tl.toReal(offs_b[None, :]) - tl.toReal(offs_q[:, None])
  dist_block   := tl.max(delta_block, 0 - delta_block)
  mask_block   := dist_block < $((window : ℝ))
  scores_block := tl.where(mask_block, raw_block, -inf)

  p_all    := tl.exp(scores_all - lse[:, None])
  dP_all   := tl.dot(dO, tl.trans(v_all))
  corr     := tl.sum(p_all * dP_all, axis = 1)
  p_block  := tl.exp(scores_block - lse[:, None])
  dV_block := tl.dot(tl.trans(p_block), dO)
  dP_block := tl.dot(dO, tl.trans(v_block))
  dS_block := p_block * (dP_block - corr[:, None])
  dQ_part  := tl.dot(dS_block, k_block) * $(scale)
  dK_block := tl.dot(tl.trans(dS_block), q) * $(scale)

  tl.atomic_add($(dQReg) + q_ptrs, dQ_part)
  tl.store($(dKReg) + k_block_ptrs, dK_block)
  tl.store($(dVReg) + v_block_ptrs, dV_block)
}

/-- Concrete Gemma-style softcap FA-1 backward kernel with in-kernel
`1 - tanh(raw / softcap)^2` chain rule, atomic `dQ` accumulation, and ordinary
`dK`/`dV` stores over the 8 standard regions (row 125). -/
def fa1BackwardAtomicDQSoftcapKernel
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks : Nat) (scale softcap : ℝ) : ComputeKernel := triton {
  block_n := tl.program_id(0)
  offs_m  := tl.arange(0, $(M))
  offs_b  := block_n * $(Bk) + tl.arange(0, $(Bk))
  offs_n  := tl.arange(0, $(Bk * numKVBlocks))
  offs_d  := tl.arange(0, $(D))

  q_ptrs       := offs_m[:, None] * $(D) + offs_d[None, :]
  do_ptrs      := offs_m[:, None] * $(D) + offs_d[None, :]
  k_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_all_ptrs   := offs_n[:, None] * $(D) + offs_d[None, :]

  q       := tl.load($(qReg) + q_ptrs)
  dO      := tl.load($(dOReg) + do_ptrs)
  lse     := tl.load($(lseReg) + offs_m)
  k_block := tl.load($(kReg) + k_block_ptrs)
  v_block := tl.load($(vReg) + v_block_ptrs)
  v_all   := tl.load($(vReg) + v_all_ptrs)

  k_all_ptrs := offs_n[:, None] * $(D) + offs_d[None, :]
  k_all      := tl.load($(kReg) + k_all_ptrs)
  raw_all    := tl.dot(q, tl.trans(k_all)) * $(scale)
  raw_block  := tl.dot(q, tl.trans(k_block)) * $(scale)

  scores_all       := $(softcap) * libdevice.tanh(raw_all / $(softcap))
  t_block          := libdevice.tanh(raw_block / $(softcap))
  scores_block     := $(softcap) * t_block
  score_grad_block := 1 - t_block * t_block

  p_all    := tl.exp(scores_all - lse[:, None])
  dP_all   := tl.dot(dO, tl.trans(v_all))
  corr     := tl.sum(p_all * dP_all, axis = 1)
  p_block  := tl.exp(scores_block - lse[:, None])
  dV_block := tl.dot(tl.trans(p_block), dO)
  dP_block := tl.dot(dO, tl.trans(v_block))
  dS_block := p_block * (dP_block - corr[:, None])
  dS_eff   := dS_block * score_grad_block
  dQ_part  := tl.dot(dS_eff, k_block) * $(scale)
  dK_block := tl.dot(tl.trans(dS_eff), q) * $(scale)

  tl.atomic_add($(dQReg) + q_ptrs, dQ_part)
  tl.store($(dKReg) + k_block_ptrs, dK_block)
  tl.store($(dVReg) + v_block_ptrs, dV_block)
}

/-- Concrete combined ALiBi + sliding-window + softcap FA-1 backward kernel
with in-kernel `1 - tanh(biased / softcap)^2` chain rule, atomic `dQ`
accumulation, and ordinary `dK`/`dV` stores over the 8 standard regions
(row 126). -/
def fa1BackwardAtomicDQAlibiSlidingSoftcapKernel
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks qStart window : Nat) (scale slope softcap : ℝ) : ComputeKernel := triton {
  block_n := tl.program_id(0)
  offs_m  := tl.arange(0, $(M))
  offs_b  := block_n * $(Bk) + tl.arange(0, $(Bk))
  offs_n  := tl.arange(0, $(Bk * numKVBlocks))
  offs_d  := tl.arange(0, $(D))

  q_ptrs       := offs_m[:, None] * $(D) + offs_d[None, :]
  do_ptrs      := offs_m[:, None] * $(D) + offs_d[None, :]
  k_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_block_ptrs := offs_b[:, None] * $(D) + offs_d[None, :]
  v_all_ptrs   := offs_n[:, None] * $(D) + offs_d[None, :]

  q       := tl.load($(qReg) + q_ptrs)
  dO      := tl.load($(dOReg) + do_ptrs)
  lse     := tl.load($(lseReg) + offs_m)
  k_block := tl.load($(kReg) + k_block_ptrs)
  v_block := tl.load($(vReg) + v_block_ptrs)
  v_all   := tl.load($(vReg) + v_all_ptrs)

  k_all_ptrs := offs_n[:, None] * $(D) + offs_d[None, :]
  k_all      := tl.load($(kReg) + k_all_ptrs)
  raw_all    := tl.dot(q, tl.trans(k_all)) * $(scale)
  raw_block  := tl.dot(q, tl.trans(k_block)) * $(scale)

  offs_q           := $(qStart) + offs_m
  delta_all        := tl.toReal(offs_n[None, :]) - tl.toReal(offs_q[:, None])
  dist_all         := tl.max(delta_all, 0 - delta_all)
  biased_all       := raw_all + (0 - $(slope) * dist_all)
  capped_all       := $(softcap) * libdevice.tanh(biased_all / $(softcap))
  mask_all         := dist_all < $((window : ℝ))
  scores_all       := tl.where(mask_all, capped_all, -inf)
  delta_block      := tl.toReal(offs_b[None, :]) - tl.toReal(offs_q[:, None])
  dist_block       := tl.max(delta_block, 0 - delta_block)
  biased_block     := raw_block + (0 - $(slope) * dist_block)
  t_block          := libdevice.tanh(biased_block / $(softcap))
  capped_block     := $(softcap) * t_block
  mask_block       := dist_block < $((window : ℝ))
  scores_block     := tl.where(mask_block, capped_block, -inf)
  score_grad_block := 1 - t_block * t_block

  p_all    := tl.exp(scores_all - lse[:, None])
  dP_all   := tl.dot(dO, tl.trans(v_all))
  corr     := tl.sum(p_all * dP_all, axis = 1)
  p_block  := tl.exp(scores_block - lse[:, None])
  dV_block := tl.dot(tl.trans(p_block), dO)
  dP_block := tl.dot(dO, tl.trans(v_block))
  dS_block := p_block * (dP_block - corr[:, None])
  dS_eff   := dS_block * score_grad_block
  dQ_part  := tl.dot(dS_eff, k_block) * $(scale)
  dK_block := tl.dot(tl.trans(dS_eff), q) * $(scale)

  tl.atomic_add($(dQReg) + q_ptrs, dQ_part)
  tl.store($(dKReg) + k_block_ptrs, dK_block)
  tl.store($(dVReg) + v_block_ptrs, dV_block)
}

noncomputable abbrev scoreVariantKernel {M D B N : Nat} (r : ScoreVariantRegions)
    (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQScoreVariantKernel r.base.q r.base.k r.base.v r.base.dO r.base.lse
    r.mask r.score r.scoreGrad r.base.dQ r.base.dK r.base.dV M D B N x.scale).toAlgKernel

noncomputable abbrev alibiKernel {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQAlibiKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N qStart x.scale slope).toAlgKernel

noncomputable abbrev slidingWindowKernel {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQSlidingWindowKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N qStart window x.scale).toAlgKernel

noncomputable abbrev softcapKernel {M D B N : Nat} (r : Regions) (softcap : ℝ)
    (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQSoftcapKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale softcap).toAlgKernel

noncomputable abbrev alibiSlidingSoftcapKernel {M D B N : Nat} (r : Regions)
    (qStart window : Nat) (slope softcap : ℝ) (x : Tensors M D B N) : Kernel :=
  (fa1BackwardAtomicDQAlibiSlidingSoftcapKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N qStart window x.scale slope softcap).toAlgKernel

/-- Expected atomic-add trace for one KV-block program of any score-variant
FA-1 backward kernel. -/
noncomputable def scoreVariantEvents {M D B N : Nat} (rBase : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (i : GridIndex (tokenGrid N)) : Trace :=
  (TileShape.allIndices [M, D]).filterMap fun a => some
    (Stmt.atomicTraceEvent (Kernel.threadIdOf i) rBase.dQ (rowOff a) .real
      (some (dQBlockContributionScoreVariant visible score scoreGrad
        x.k x.v x.dO x.lse x.scale (tokenOf i) a)))

/-! ### Shared tail, framing, owner readback, and event-level composition -/

private structure PreAtomicSnapshot
    {M D B N : Nat} (k : Kernel) (prefLen : Nat) (rBase : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (block : Fin N) (s₀ pre : BlockState) : Prop where
  hStep : stepStmts (k.body.take prefLen) s₀ = some pre
  hMem : pre.mem = s₀.mem
  hQPtrs : pre.regs .nat [M, D] "q_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D])
  hKPtrs : pre.regs .nat [B, D] "k_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hVPtrs : pre.regs .nat [B, D] "v_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hDQ : pre.regs .real [M, D] "dQ_part" =
    some (Tile.ofReal (dQBlockContributionScoreVariant visible score scoreGrad
      x.k x.v x.dO x.lse x.scale block))
  hDK : pre.regs .real [B, D] "dK_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealScoreVariant visible score scoreGrad
        x.q x.k x.v x.dO x.lse x.scale).dK
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hDV : pre.regs .real [B, D] "dV_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      (attentionBackwardRealScoreVariant visible score scoreGrad
        x.q x.k x.v x.dO x.lse x.scale).dV
        (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))

private def standardTail (rBase : Regions) (M D B : Nat) : List Stmt :=
  [ Stmt.atomicAdd NumericDType.real [M, D]
      (MemAccess.region rBase.dQ (Op.ref .nat [M, D] "q_ptrs"))
      (Op.ref .real [M, D] "dQ_part") MaskOpt.none
  , Stmt.store .real [B, D]
      (MemAccess.region rBase.dK (Op.ref .nat [B, D] "k_block_ptrs"))
      (Op.ref .real [B, D] "dK_block") MaskOpt.none
  , Stmt.store .real [B, D]
      (MemAccess.region rBase.dV (Op.ref .nat [B, D] "v_block_ptrs"))
      (Op.ref .real [B, D] "dV_block") MaskOpt.none
  ]

private theorem trace_and_tail_of_snapshot
    {M D B N : Nat} (k : Kernel) (prefLen : Nat) (rBase : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (hDrop : k.body.drop prefLen = standardTail rBase M D B)
    (hPure : ∀ st ∈ k.body.take prefLen, ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [])
    (hSnapEx : ∃ pre, PreAtomicSnapshot k prefLen rBase visible score scoreGrad x (tokenOf i)
      (s.withGridIndex i) pre) :
    ∃ final,
      Kernel.AtomicTraceStateful k (Kernel.threadIdOf i) (s.withGridIndex i)
        (scoreVariantEvents rBase visible score scoreGrad x i) final ∧
      BlockState.WriteWithin (writes rBase B D (tokenOf i).val) (s.withGridIndex i) final ∧
      (rBase.dK ≠ rBase.dV →
        ∀ a : TileIndex [B, D],
          let b := tokenOf i
          let addr := blockOff B D b.val a
          let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
          let bw := attentionBackwardRealScoreVariant visible score scoreGrad
            x.q x.k x.v x.dO x.lse x.scale
          final.readMem rBase.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
          final.readMem rBase.dV addr = bw.dV (row, a.2.1, PUnit.unit)) := by
  let s₀ := s.withGridIndex i
  obtain ⟨pre, hSnap⟩ := hSnapEx
  have hPreTrace : Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i)
      (k.body.take prefLen) s₀ = some ([], pre) :=
    Kernel.AtomicTraceStatefulList_empty_of_stepStmts
      (fun st hm s0 => hPure st hm (Kernel.threadIdOf i) s0) hSnap.hStep
  let stA := Stmt.atomicAdd NumericDType.real [M, D]
    (MemAccess.region rBase.dQ (Op.ref .nat [M, D] "q_ptrs"))
    (Op.ref .real [M, D] "dQ_part") MaskOpt.none
  let stK := Stmt.store .real [B, D]
    (MemAccess.region rBase.dK (Op.ref .nat [B, D] "k_block_ptrs"))
    (Op.ref .real [B, D] "dK_block") MaskOpt.none
  let stV := Stmt.store .real [B, D]
    (MemAccess.region rBase.dV (Op.ref .nat [B, D] "v_block_ptrs"))
    (Op.ref .real [B, D] "dV_block") MaskOpt.none
  have hATrace : Stmt.atomicTraceEvents (Kernel.threadIdOf i) pre stA =
      some (scoreVariantEvents rBase visible score scoreGrad x i) := by
    simpa [stA, scoreVariantEvents, rowOff, Tile.ofReal] using
      Stmt.atomicTraceEvents_atomicAdd_region_none_of_reg_refs NumericDType.real
        (Kernel.threadIdOf i) pre rBase.dQ "q_ptrs" "dQ_part"
        ⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩
        (Tile.ofReal (dQBlockContributionScoreVariant visible score scoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i)))
        hSnap.hQPtrs hSnap.hDQ
  have hAStep : ∃ s1, stepStmt stA pre = some s1 := by
    simp only [stA, stepStmt, evalOp, hSnap.hQPtrs, hSnap.hDQ, Option.bind_eq_bind, Option.bind_some]
    exact ⟨_, rfl⟩
  obtain ⟨s1, hs1⟩ := hAStep
  have hKPtrs1 : s1.regs .nat [B, D] "k_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D]) :=
    (stepStmt_atomicAdd_regs .real hs1 .nat [B, D] "k_block_ptrs").trans hSnap.hKPtrs
  have hVPtrs1 : s1.regs .nat [B, D] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D]) :=
    (stepStmt_atomicAdd_regs .real hs1 .nat [B, D] "v_block_ptrs").trans hSnap.hVPtrs
  have hDK1 : s1.regs .real [B, D] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit)) :=
    (stepStmt_atomicAdd_regs .real hs1 .real [B, D] "dK_block").trans hSnap.hDK
  have hDV1 : s1.regs .real [B, D] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit)) :=
    (stepStmt_atomicAdd_regs .real hs1 .real [B, D] "dV_block").trans hSnap.hDV
  let s2 := (TileShape.allIndices [B, D]).foldl
    (fun acc idx => acc.writeMemTyped .real rBase.dK
      (blockOff B D (tokenOf i).val idx)
      (some ((attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dK
        (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit))))
    s1
  have hs2 : stepStmt stK s1 = some s2 := by
    simp only [stK, stepStmt, evalOp, hKPtrs1, hDK1, Option.bind_eq_bind, Option.bind_some,
      Region.cast, Tile.ofReal, blockOff, s2, ↓reduceIte]
  have hVPtrs2 : s2.regs .nat [B, D] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) ((tokenOf i).val * B * D) D⟩ : Tile .nat [B, D]) := by
    rw [TraceProofs.store_regs _ _ _ _ _ hs2]; exact hVPtrs1
  have hDV2 : s2.regs .real [B, D] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit)) := by
    rw [TraceProofs.store_regs _ _ _ _ _ hs2]; exact hDV1
  let s3 := (TileShape.allIndices [B, D]).foldl
    (fun acc idx => acc.writeMemTyped .real rBase.dV
      (blockOff B D (tokenOf i).val idx)
      (some ((attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
        (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit))))
    s2
  have hs3 : stepStmt stV s2 = some s3 := by
    simp only [stV, stepStmt, evalOp, hVPtrs2, hDV2, Option.bind_eq_bind, Option.bind_some,
      Region.cast, Tile.ofReal, blockOff, s3, ↓reduceIte]
  have hTailTrace :
      Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i) (k.body.drop prefLen) pre =
        some (scoreVariantEvents rBase visible score scoreGrad x i, s3) := by
    rw [hDrop]
    have hKTr : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s1 stK = some [] := rfl
    have hVTr : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s2 stV = some [] := rfl
    simpa [standardTail, stA, stK, stV] using Kernel.AtomicTraceStatefulList_cons_some hATrace hs1
      (Kernel.AtomicTraceStatefulList_cons_some hKTr hs2
        (Kernel.AtomicTraceStatefulList_cons_some hVTr hs3
          (Kernel.AtomicTraceStatefulList_nil _ s3)))
  have hFullTrace :
      Kernel.AtomicTraceStateful k (Kernel.threadIdOf i) s₀
        (scoreVariantEvents rBase visible score scoreGrad x i) s3 := by
    unfold Kernel.AtomicTraceStateful
    rw [← List.take_append_drop prefLen k.body]
    simpa using Kernel.AtomicTraceStatefulList_append_some hPreTrace hTailTrace
  let P := writes rBase B D (tokenOf i).val
  have frameQ : BlockState.WriteWithin P pre s1 :=
    stepStmt_atomicAdd_writeWithin hs1 (fun _ _ _ => Or.inl rfl)
  have frameK : BlockState.WriteWithin P s1 s2 := by
    apply stepStmt_store_writeWithin hs2
    intro offsets off j
    simp only [evalOp, hKPtrs1] at off
    cases off
    exact Or.inr ⟨Or.inl rfl, j, rfl⟩
  have frameV : BlockState.WriteWithin P s2 s3 := by
    apply stepStmt_store_writeWithin hs3
    intro offsets off j
    simp only [evalOp, hVPtrs2] at off
    cases off
    exact Or.inr ⟨Or.inr rfl, j, rfl⟩
  have hFrame : BlockState.WriteWithin P s₀ s3 := by
    intro region offset outside
    rw [← hSnap.hMem]
    exact BlockState.writeWithin_trans frameQ (BlockState.writeWithin_trans frameK frameV)
      region offset outside
  have hRead :
      rBase.dK ≠ rBase.dV →
      ∀ a : TileIndex [B, D],
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        let bw := attentionBackwardRealScoreVariant visible score scoreGrad
          x.q x.k x.v x.dO x.lse x.scale
        s3.readMem rBase.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        s3.readMem rBase.dV addr = bw.dV (row, a.2.1, PUnit.unit) := by
    intro hApart a
    have hInj : Function.Injective (blockOff B D (tokenOf i).val) :=
      Offset.rowMajor2D_inj ((tokenOf i).val * B * D) D (le_refl D)
    have hFoldRead :
        ∀ (reg : RegionName) (f : TileIndex [B, D] → ℝ) (st : BlockState)
          (l : List (TileIndex [B, D])),
          l.Nodup → a ∈ l →
          ((l.foldl (fun acc idx => acc.writeMemTyped .real reg
            (blockOff B D (tokenOf i).val idx) (some (f idx))) st).readMem reg
              (blockOff B D (tokenOf i).val a)) = f a := by
      intro reg f st l hnd hmem
      induction l generalizing st with
      | nil => cases hmem
      | cons hd tl ih =>
          rw [List.nodup_cons] at hnd
          simp only [List.foldl_cons]
          rcases List.mem_cons.mp hmem with rfl | htl
          · have hPres : ∀ (l' : List (TileIndex [B, D])) (st' : BlockState),
                a ∉ l' →
                (l'.foldl (fun acc idx => acc.writeMemTyped .real reg
                  (blockOff B D (tokenOf i).val idx) (some (f idx))) st').readMem reg
                    (blockOff B D (tokenOf i).val a) =
                  st'.readMem reg (blockOff B D (tokenOf i).val a) := by
              intro l' st' hnot
              induction l' generalizing st' with
              | nil => rfl
              | cons x' xs' ih' =>
                  simp only [List.foldl_cons]
                  rw [ih' _ (fun hm => hnot (List.mem_cons_of_mem x' hm))]
                  have hne : blockOff B D (tokenOf i).val a ≠ blockOff B D (tokenOf i).val x' :=
                    fun heq => hnot (hInj heq ▸ List.mem_cons_self)
                  simp [BlockState.readMem, BlockState.writeMemTyped, BlockState.writeMem, hne]
            rw [hPres tl _ hnd.1]
            simp [BlockState.readMem, BlockState.writeMemTyped, BlockState.writeMem,
              MemCell.real, MemCell.readAs_of_same]
          · exact ih _ hnd.2 htl
    have hKInS2 : s2.readMem rBase.dK (blockOff B D (tokenOf i).val a) =
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt a.1, a.2.1, PUnit.unit) :=
      hFoldRead rBase.dK _ s1 (TileShape.allIndices [B, D])
        (TileShape.allIndices_nodup _) (TileShape.mem_allIndices _ a)
    have hKPresV : s3.readMem rBase.dK (blockOff B D (tokenOf i).val a) =
        s2.readMem rBase.dK (blockOff B D (tokenOf i).val a) := by
      have hVMem : s3.mem rBase.dK (blockOff B D (tokenOf i).val a) =
          s2.mem rBase.dK (blockOff B D (tokenOf i).val a) := by
        have hOut : ∀ (l : List (TileIndex [B, D])) (st : BlockState),
            (l.foldl (fun acc idx => acc.writeMemTyped .real rBase.dV
              (blockOff B D (tokenOf i).val idx)
              (some ((attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
                (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt idx.1, idx.2.1, PUnit.unit))))
              st).mem rBase.dK (blockOff B D (tokenOf i).val a) =
              st.mem rBase.dK (blockOff B D (tokenOf i).val a) := by
          intro l st
          induction l generalizing st with
          | nil => rfl
          | cons hd tl ih =>
              simp only [List.foldl_cons, ih]
              simp [BlockState.writeMemTyped, BlockState.writeMem, hApart]
        exact hOut _ s2
      simp [BlockState.readMem, hVMem]
    have hVInS3 : s3.readMem rBase.dV (blockOff B D (tokenOf i).val a) =
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N (tokenOf i).val (tokenOf i).isLt a.1, a.2.1, PUnit.unit) :=
      hFoldRead rBase.dV _ s2 (TileShape.allIndices [B, D])
        (TileShape.allIndices_nodup _) (TileShape.mem_allIndices _ a)
    exact ⟨hKPresV.trans hKInS2, hVInS3⟩
  exact ⟨s3, hFullTrace, hFrame, hRead⟩

theorem scoreVariantEvents_sum {M D B N : Nat} (rBase : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]) :
    (scoreVariantEvents rBase visible score scoreGrad x i).atomicAddRealSum (rBase.dQ, rowOff a) =
      dQBlockContributionScoreVariant visible score scoreGrad
        x.k x.v x.dO x.lse x.scale (tokenOf i) a := by
  classical
  let val := dQBlockContributionScoreVariant visible score scoreGrad
    x.k x.v x.dO x.lse x.scale (tokenOf i)
  let ev := fun b => Stmt.atomicTraceEvent (Kernel.threadIdOf i) rBase.dQ (rowOff b) .real (some (val b))
  have inj : Function.Injective (rowOff (M := M) (D := D)) :=
    Offset.rowMajor2D_inj 0 D (le_refl D)
  have h := SumLemmas.atomicAddRealSum_filterMap (TileShape.allIndices [M, D])
    (fun _ => True) ev (rBase.dQ, rowOff a)
  simp only [if_true] at h
  unfold scoreVariantEvents
  rw [h]
  simp only [ev, SumLemmas.atomicAddRealSum_single, Prod.mk.injEq,
    true_and, inj.eq_iff]
  let all : Finset (TileIndex [M, D]) :=
    ⟨(TileShape.allIndices [M, D]), TileShape.allIndices_nodup _⟩
  have hAll : a ∈ all := TileShape.mem_allIndices _ _
  change (∑ b ∈ all, if b = a then val b else 0) = val a
  simp [hAll, val]

private theorem scoreVariant_kernel_correct_of_prefix
    {M D B N : Nat} (k : Kernel) (prefLen : Nat) (rBase : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (hDrop : k.body.drop prefLen = standardTail rBase M D B)
    (hPure : ∀ st ∈ k.body.take prefLen, ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [])
    (hSnapAll : ∀ i : GridIndex (tokenGrid N),
      ∃ pre, PreAtomicSnapshot k prefLen rBase visible score scoreGrad x (tokenOf i)
        (s.withGridIndex i) pre)
    (hOutDistinct : ([rBase.dQ, rBase.dK, rBase.dV] : List RegionName).Nodup)
    (zero : ∀ a : TileIndex [M, D], s.readMem rBase.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      let bw := attentionBackwardRealScoreVariant visible score scoreGrad
        x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem rBase.dQ (rowOff a) + sched.atomicAddRealSum (rBase.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem rBase.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem rBase.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem rBase.dK addr = s.mem rBase.dK addr ∧
          (runs j).final.mem rBase.dV addr = s.mem rBase.dV addr) ∧
      (∀ (i : GridIndex (tokenGrid N)) (reg : RegionName),
        reg ∉ [rBase.dQ, rBase.dK, rBase.dV] → ∀ off : Nat,
          (runs i).final.mem reg off = s.mem reg off) := by
  have hQneqK : rBase.dK ≠ rBase.dQ := by simp at hOutDistinct; exact Ne.symm hOutDistinct.1.1
  have hQneqV : rBase.dV ≠ rBase.dQ := by simp at hOutDistinct; exact Ne.symm hOutDistinct.1.2
  have hKneqV : rBase.dK ≠ rBase.dV := by simp at hOutDistinct; exact hOutDistinct.2
  refine ⟨fun i => ?_, fun runs => ⟨?_, ?_, ?_⟩⟩
  · obtain ⟨final, htr, _, _⟩ :=
      trace_and_tail_of_snapshot k prefLen rBase visible score scoreGrad x s i hDrop hPure (hSnapAll i)
    exact ⟨⟨scoreVariantEvents rBase visible score scoreGrad x i, final, htr⟩⟩
  · intro sched order a
    rw [zero a, zero_add]
    exact ScoreVariantEvents.scoreVariant_dq_all_schedules visible score scoreGrad x runs
      (fun i b => by
        obtain ⟨_, htr, _, _⟩ :=
          trace_and_tail_of_snapshot k prefLen rBase visible score scoreGrad x s i hDrop hPure (hSnapAll i)
        have htrEq : (runs i).trace = scoreVariantEvents rBase visible score scoreGrad x i :=
          congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans htr))
        rw [htrEq, scoreVariantEvents_sum])
      sched order a
  · intro i a
    obtain ⟨final, htr, _, hRead⟩ :=
      trace_and_tail_of_snapshot k prefLen rBase visible score scoreGrad x s i hDrop hPure (hSnapAll i)
    have hFinalEq : (runs i).final = final :=
      congrArg Prod.snd (Option.some.inj ((runs i).h_trace.symm.trans htr))
    have ⟨hk, hv⟩ := hRead hKneqV a
    refine ⟨hFinalEq ▸ hk, hFinalEq ▸ hv, fun j hne => ?_⟩
    obtain ⟨finalJ, htrJ, hFrameJ, _⟩ :=
      trace_and_tail_of_snapshot k prefLen rBase visible score scoreGrad x s j hDrop hPure (hSnapAll j)
    have hFinalJEq : (runs j).final = finalJ :=
      congrArg Prod.snd (Option.some.inj ((runs j).h_trace.symm.trans htrJ))
    have hDiff : tokenOf j ≠ tokenOf i := fun e => hne ((gridEquiv N).injective e)
    have hPres : ∀ reg : RegionName, reg ≠ rBase.dQ →
        finalJ.mem reg (blockOff B D (tokenOf i).val a) =
          s.mem reg (blockOff B D (tokenOf i).val a) := by
      intro reg hneq
      apply Eq.symm
      apply hFrameJ
      rintro (atomic | ⟨_, b, same⟩)
      · exact hneq atomic
      · exact hDiff (Fin.ext (unique_block a b same).symm)
    exact ⟨hFinalJEq ▸ hPres rBase.dK hQneqK, hFinalJEq ▸ hPres rBase.dV hQneqV⟩
  · intro i reg hnot off
    obtain ⟨final, htr, hFrame, _⟩ :=
      trace_and_tail_of_snapshot k prefLen rBase visible score scoreGrad x s i hDrop hPure (hSnapAll i)
    have hFinalEq : (runs i).final = final :=
      congrArg Prod.snd (Option.some.inj ((runs i).h_trace.symm.trans htr))
    rw [hFinalEq]
    apply Eq.symm
    exact hFrame reg off (by rintro (e | ⟨e | e, _⟩) <;> simp_all)

/-! ### Shared symbolic-execution stages (base load, raw dot, backward math) -/

private theorem readMemValue_real_eq_some (s : BlockState) (r : RegionName) (off : Nat) :
    s.readMemValue .real r off = some (s.readMem r off) := by
  simp only [BlockState.readMemValue, BlockState.readMemAs, BlockState.readMem,
    FloatDType.toTileDType, FloatDType.ofReal, FloatDType.storeValue,
    FloatDType.toWithBot, FloatDType.ofWithBot]
  cases (s.mem r off).readAs .real with
  | none => rfl
  | some v => cases v <;> rfl

private theorem gt_real_some_zero (x : ℝ) :
    ComparableDType.real.gt (some x) (some (0.0 : ℝ)) = decide (0 < x) := by
  have h0 : (0.0 : ℝ) = 0 := by norm_num
  rw [h0]
  change decide (((0 : ℝ) : WithBot ℝ) < ((x : ℝ) : WithBot ℝ)) = decide (0 < x)
  simp only [WithBot.coe_lt_coe]

private theorem setReg_same {s : BlockState} {d : TileDType} {sh : TileShape}
    {name : RegName} {v : Tile d sh} :
    (s.setReg name d sh v).regs d sh name = some v := by
  simp [BlockState.setReg]

private theorem setReg_other {s : BlockState} {d d' : TileDType} {sh sh' : TileShape}
    {n n' : RegName} {v : Tile d sh} (hne : n' ≠ n) :
    (s.setReg n d sh v).regs d' sh' n' = s.regs d' sh' n' := by
  simp [BlockState.setReg, hne]

private theorem step_assign {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {v : Tile d sh} {P : BlockState → Prop}
    (hv : evalOp e s = some v)
    (hrest : ∀ s' : BlockState,
      s'.mem = s.mem →
      s'.regs d sh name = some v →
      (∀ d' sh' n', n' ≠ name → s'.regs d' sh' n' = s.regs d' sh' n') →
      ∃ final, stepStmts rest s' = some final ∧ P final) :
    ∃ final, stepStmts (Stmt.assign d sh name e :: rest) s = some final ∧ P final := by
  obtain ⟨final, hstep, hp⟩ :=
    hrest (s.setReg name d sh v) rfl setReg_same (fun _ _ _ hne => setReg_other hne)
  exact ⟨final, by simp [stepStmts, stepStmt, hv, hstep], hp⟩

private structure BaseLoadedSnapshot
    {M D B N : Nat} (x : Tensors M D B N) (block : Fin N) (s₀ s1 : BlockState) : Prop where
  hMem : s1.mem = s₀.mem
  hOffsM : s1.regs .nat [M] "offs_m" = some (⟨fun idx => idx.1.val⟩ : Tile .nat [M])
  hOffsB : s1.regs .nat [B] "offs_b" = some (⟨fun idx => block.val * B + idx.1.val⟩ : Tile .nat [B])
  hOffsN : s1.regs .nat [B * N] "offs_n" = some (⟨fun idx => idx.1.val⟩ : Tile .nat [B * N])
  hOffsD : s1.regs .nat [D] "offs_d" = some (⟨fun idx => idx.1.val⟩ : Tile .nat [D])
  hQPtrs : s1.regs .nat [M, D] "q_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D])
  hKPtrs : s1.regs .nat [B, D] "k_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hVPtrs : s1.regs .nat [B, D] "v_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hQ : s1.regs .real [M, D] "q" = some (Tile.ofReal x.q)
  hdO : s1.regs .real [M, D] "dO" = some (Tile.ofReal x.dO)
  hLSE : s1.regs .real [M] "lse" = some (Tile.ofReal (fun idx : TileIndex [M] => x.lse idx.1))
  hKBlk : s1.regs .real [B, D] "k_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      x.k (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hVBlk : s1.regs .real [B, D] "v_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      x.v (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hVAll : s1.regs .real [B * N, D] "v_all" = some (Tile.ofReal x.v)

/-- Stage 1 (16 statements): shared base loads across all 5 concrete kernels. -/
private noncomputable def baseLoadStmts {M D B N : Nat} (r : Regions) (x : Tensors M D B N) :
    List Stmt :=
  (alibiKernel r 0 0 x).body.take 16

private theorem base_load_stage
    {M D B N : Nat} (r : Regions) (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val) (inputs : Inputs r x s₀) :
    ∃ s1, stepStmts (baseLoadStmts r x) s₀ = some s1 ∧ BaseLoadedSnapshot x block s₀ s1 := by
  have hQ0 : ∀ (i : Fin M) (d : Fin D),
      s₀.readMem r.q (i.val * D + d.val) = x.q (i, d, PUnit.unit) := by
    intro i d; simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.q (i, d, PUnit.unit)
  have hK0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.k (j.val * D + d.val) = x.k (j, d, PUnit.unit) := by
    intro j d; simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.k (j, d, PUnit.unit)
  have hV0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.v (j.val * D + d.val) = x.v (j, d, PUnit.unit) := by
    intro j d; simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.v (j, d, PUnit.unit)
  have hdO0 : ∀ (i : Fin M) (d : Fin D),
      s₀.readMem r.dO (i.val * D + d.val) = x.dO (i, d, PUnit.unit) := by
    intro i d; simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.dO (i, d, PUnit.unit)
  have hLSE0 : ∀ (i : Fin M), s₀.readMem r.lse i.val = x.lse i := by
    intro i; simpa [InputAt] using inputs.lse (i, PUnit.unit)
  let tBlockN : Tile .nat [] := Tile.scalar block.val
  let tOffsM : Tile .nat [M] := ⟨fun idx => idx.1.val⟩
  let tOffsB : Tile .nat [B] := ⟨fun idx => block.val * B + idx.1.val⟩
  let tOffsN : Tile .nat [B * N] := ⟨fun idx => idx.1.val⟩
  let tOffsD : Tile .nat [D] := ⟨fun idx => idx.1.val⟩
  let tQPtrs : Tile .nat [M, D] := ⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩
  let tKBlkPtrs : Tile .nat [B, D] := ⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩
  let tVAllPtrs : Tile .nat [B * N, D] := ⟨Offset.rowMajor2D (rows := B * N) (cols := D) 0 D⟩
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tQ : Tile .real [M, D] := Tile.ofReal x.q
  let tdO : Tile .real [M, D] := Tile.ofReal x.dO
  let tLSE : Tile .real [M] := Tile.ofReal (fun idx => x.lse idx.1)
  let tKBlk : Tile .real [B, D] := Tile.ofReal (fun idx => x.k (bIdx idx.1, idx.2.1, PUnit.unit))
  let tVBlk : Tile .real [B, D] := Tile.ofReal (fun idx => x.v (bIdx idx.1, idx.2.1, PUnit.unit))
  let tVAll : Tile .real [B * N, D] := Tile.ofReal x.v
  simp only [baseLoadStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take]
  -- 1. block_n
  refine step_assign (v := tBlockN) (by simp [hPid, tBlockN]) fun s1 hm1 rBN1 o1 => ?_
  -- 2. offs_m
  refine step_assign (v := tOffsM) (by simp [Tile.vec, tOffsM]) fun s2 hm2 rOM2 o2 => ?_
  have rBN2 := (o2 _ _ _ (by decide)).trans rBN1
  -- 3. offs_b
  refine step_assign (v := tOffsB) (by
    simp [rBN2, NumericDType.mul, NumericDType.add, Tile.bop, Tile.vec, tBlockN, tOffsB])
    fun s3 hm3 rOB3 o3 => ?_
  have rOM3 := (o3 _ _ _ (by decide)).trans rOM2
  -- 4. offs_n
  refine step_assign (v := tOffsN) (by simp [Tile.vec, tOffsN]) fun s4 hm4 rON4 o4 => ?_
  have rOM4 := (o4 _ _ _ (by decide)).trans rOM3
  have rOB4 := (o4 _ _ _ (by decide)).trans rOB3
  -- 5. offs_d
  refine step_assign (v := tOffsD) (by simp [Tile.vec, tOffsD]) fun s5 hm5 rOD5 o5 => ?_
  have rOM5 := (o5 _ _ _ (by decide)).trans rOM4
  have rOB5 := (o5 _ _ _ (by decide)).trans rOB4
  have rON5 := (o5 _ _ _ (by decide)).trans rON4
  -- 6. q_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM5, rOD5, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsM, tOffsD, tQPtrs]
    funext ⟨i, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s6 hm6 rQP6 o6 => ?_
  have rOM6 := (o6 _ _ _ (by decide)).trans rOM5
  have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
  have rON6 := (o6 _ _ _ (by decide)).trans rON5
  have rOD6 := (o6 _ _ _ (by decide)).trans rOD5
  -- 7. do_ptrs
  refine step_assign (v := tQPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOM6, rOD6, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsM, tOffsD, tQPtrs]
    funext ⟨i, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s7 hm7 rDP7 o7 => ?_
  have rOM7 := (o7 _ _ _ (by decide)).trans rOM6
  have rOB7 := (o7 _ _ _ (by decide)).trans rOB6
  have rON7 := (o7 _ _ _ (by decide)).trans rON6
  have rOD7 := (o7 _ _ _ (by decide)).trans rOD6
  have rQP7 := (o7 _ _ _ (by decide)).trans rQP6
  -- 8. k_block_ptrs
  refine step_assign (v := tKBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOB7, rOD7, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s8 hm8 rKP8 o8 => ?_
  have rOM8 := (o8 _ _ _ (by decide)).trans rOM7
  have rOB8 := (o8 _ _ _ (by decide)).trans rOB7
  have rON8 := (o8 _ _ _ (by decide)).trans rON7
  have rOD8 := (o8 _ _ _ (by decide)).trans rOD7
  have rQP8 := (o8 _ _ _ (by decide)).trans rQP7
  have rDP8 := (o8 _ _ _ (by decide)).trans rDP7
  -- 9. v_block_ptrs
  refine step_assign (v := tKBlkPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rOB8, rOD8, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsB, tOffsD, tKBlkPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]; ring) fun s9 hm9 rVP9 o9 => ?_
  have rOM9 := (o9 _ _ _ (by decide)).trans rOM8
  have rOB9 := (o9 _ _ _ (by decide)).trans rOB8
  have rON9 := (o9 _ _ _ (by decide)).trans rON8
  have rOD9 := (o9 _ _ _ (by decide)).trans rOD8
  have rQP9 := (o9 _ _ _ (by decide)).trans rQP8
  have rDP9 := (o9 _ _ _ (by decide)).trans rDP8
  have rKP9 := (o9 _ _ _ (by decide)).trans rKP8
  -- 10. v_all_ptrs
  refine step_assign (v := tVAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, rON9, rOD9, NumericDType.mul, NumericDType.add, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tOffsN, tOffsD, tVAllPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s10 hm10 rVAP10 o10 => ?_
  have hmem10 : s10.mem = s₀.mem := by
    rw [hm10, hm9, hm8, hm7, hm6, hm5, hm4, hm3, hm2, hm1]
  have rOM10 := (o10 _ _ _ (by decide)).trans rOM9
  have rOB10 := (o10 _ _ _ (by decide)).trans rOB9
  have rON10 := (o10 _ _ _ (by decide)).trans rON9
  have rOD10 := (o10 _ _ _ (by decide)).trans rOD9
  have rQP10 := (o10 _ _ _ (by decide)).trans rQP9
  have rDP10 := (o10 _ _ _ (by decide)).trans rDP9
  have rKP10 := (o10 _ _ _ (by decide)).trans rKP9
  have rVP10 := (o10 _ _ _ (by decide)).trans rVP9
  -- 11. q
  refine step_assign (v := tQ) (by
    simp only [evalOp, rQP10, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem10, tQPtrs, Offset.rowMajor2D, Offset.strided,
      Nat.zero_add, Nat.mul_one]
    exact congrArg some (hQ0 i d)) fun s11 hm11 rQ11 o11 => ?_
  have hmem11 : s11.mem = s₀.mem := hm11.trans hmem10
  have rOM11 := (o11 _ _ _ (by decide)).trans rOM10
  have rOB11 := (o11 _ _ _ (by decide)).trans rOB10
  have rON11 := (o11 _ _ _ (by decide)).trans rON10
  have rOD11 := (o11 _ _ _ (by decide)).trans rOD10
  have rQP11 := (o11 _ _ _ (by decide)).trans rQP10
  have rDP11 := (o11 _ _ _ (by decide)).trans rDP10
  have rKP11 := (o11 _ _ _ (by decide)).trans rKP10
  have rVP11 := (o11 _ _ _ (by decide)).trans rVP10
  have rVAP11 := (o11 _ _ _ (by decide)).trans rVAP10
  -- 12. dO
  refine step_assign (v := tdO) (by
    simp only [evalOp, rDP11, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem11, tQPtrs, Offset.rowMajor2D, Offset.strided,
      Nat.zero_add, Nat.mul_one]
    exact congrArg some (hdO0 i d)) fun s12 hm12 rdO12 o12 => ?_
  have hmem12 : s12.mem = s₀.mem := hm12.trans hmem11
  have rOM12 := (o12 _ _ _ (by decide)).trans rOM11
  have rOB12 := (o12 _ _ _ (by decide)).trans rOB11
  have rON12 := (o12 _ _ _ (by decide)).trans rON11
  have rOD12 := (o12 _ _ _ (by decide)).trans rOD11
  have rQP12 := (o12 _ _ _ (by decide)).trans rQP11
  have rKP12 := (o12 _ _ _ (by decide)).trans rKP11
  have rVP12 := (o12 _ _ _ (by decide)).trans rVP11
  have rVAP12 := (o12 _ _ _ (by decide)).trans rVAP11
  have rQ12 := (o12 _ _ _ (by decide)).trans rQ11
  -- 13. lse
  refine step_assign (v := tLSE) (by
    simp only [evalOp, rOM12, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨i, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem12, tOffsM]
    exact congrArg some (hLSE0 i)) fun s13 hm13 rLSE13 o13 => ?_
  have hmem13 : s13.mem = s₀.mem := hm13.trans hmem12
  have rOM13 := (o13 _ _ _ (by decide)).trans rOM12
  have rOB13 := (o13 _ _ _ (by decide)).trans rOB12
  have rON13 := (o13 _ _ _ (by decide)).trans rON12
  have rOD13 := (o13 _ _ _ (by decide)).trans rOD12
  have rQP13 := (o13 _ _ _ (by decide)).trans rQP12
  have rKP13 := (o13 _ _ _ (by decide)).trans rKP12
  have rVP13 := (o13 _ _ _ (by decide)).trans rVP12
  have rVAP13 := (o13 _ _ _ (by decide)).trans rVAP12
  have rQ13 := (o13 _ _ _ (by decide)).trans rQ12
  have rdO13 := (o13 _ _ _ (by decide)).trans rdO12
  -- 14. k_block
  refine step_assign (v := tKBlk) (by
    simp only [evalOp, rKP13, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem13]
    have hOff : block.val * B * D + j.val * D + d.val * 1 = (bIdx j).val * D + d.val := by
      simp [bIdx, StreamingAccumulator.blockIndex]; ring
    change some (s₀.readMem r.k (Offset.rowMajor2D (block.val * B * D) D (j, d, PUnit.unit))) =
      some (x.k (bIdx j, d, PUnit.unit))
    simp only [Offset.rowMajor2D, Offset.strided, hOff]
    exact congrArg some (hK0 (bIdx j) d)) fun s14 hm14 rKB14 o14 => ?_
  have hmem14 : s14.mem = s₀.mem := hm14.trans hmem13
  have rOM14 := (o14 _ _ _ (by decide)).trans rOM13
  have rOB14 := (o14 _ _ _ (by decide)).trans rOB13
  have rON14 := (o14 _ _ _ (by decide)).trans rON13
  have rOD14 := (o14 _ _ _ (by decide)).trans rOD13
  have rQP14 := (o14 _ _ _ (by decide)).trans rQP13
  have rKP14 := (o14 _ _ _ (by decide)).trans rKP13
  have rVP14 := (o14 _ _ _ (by decide)).trans rVP13
  have rVAP14 := (o14 _ _ _ (by decide)).trans rVAP13
  have rQ14 := (o14 _ _ _ (by decide)).trans rQ13
  have rdO14 := (o14 _ _ _ (by decide)).trans rdO13
  have rLSE14 := (o14 _ _ _ (by decide)).trans rLSE13
  -- 15. v_block
  refine step_assign (v := tVBlk) (by
    simp only [evalOp, rVP14, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some, BlockState.readMem, hmem14]
    have hOff : block.val * B * D + j.val * D + d.val * 1 = (bIdx j).val * D + d.val := by
      simp [bIdx, StreamingAccumulator.blockIndex]; ring
    change some (s₀.readMem r.v (Offset.rowMajor2D (block.val * B * D) D (j, d, PUnit.unit))) =
      some (x.v (bIdx j, d, PUnit.unit))
    simp only [Offset.rowMajor2D, Offset.strided, hOff]
    exact congrArg some (hV0 (bIdx j) d)) fun s15 hm15 rVB15 o15 => ?_
  have hmem15 : s15.mem = s₀.mem := hm15.trans hmem14
  have rOM15 := (o15 _ _ _ (by decide)).trans rOM14
  have rOB15 := (o15 _ _ _ (by decide)).trans rOB14
  have rON15 := (o15 _ _ _ (by decide)).trans rON14
  have rOD15 := (o15 _ _ _ (by decide)).trans rOD14
  have rQP15 := (o15 _ _ _ (by decide)).trans rQP14
  have rKP15 := (o15 _ _ _ (by decide)).trans rKP14
  have rVP15 := (o15 _ _ _ (by decide)).trans rVP14
  have rVAP15 := (o15 _ _ _ (by decide)).trans rVAP14
  have rQ15 := (o15 _ _ _ (by decide)).trans rQ14
  have rdO15 := (o15 _ _ _ (by decide)).trans rdO14
  have rLSE15 := (o15 _ _ _ (by decide)).trans rLSE14
  have rKB15 := (o15 _ _ _ (by decide)).trans rKB14
  -- 16. v_all
  refine step_assign (v := tVAll) (by
    simp only [evalOp, rVAP15, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem15, tVAllPtrs, Offset.rowMajor2D, Offset.strided,
      Nat.zero_add, Nat.mul_one]
    exact congrArg some (hV0 j d)) fun s16 hm16 rVA16 o16 => ?_
  have hmem16 : s16.mem = s₀.mem := hm16.trans hmem15
  exact ⟨s16, stepStmts.nil, ⟨hmem16,
    (o16 _ _ _ (by decide)).trans rOM15,
    (o16 _ _ _ (by decide)).trans rOB15,
    (o16 _ _ _ (by decide)).trans rON15,
    (o16 _ _ _ (by decide)).trans rOD15,
    (o16 _ _ _ (by decide)).trans rQP15,
    (o16 _ _ _ (by decide)).trans rKP15,
    (o16 _ _ _ (by decide)).trans rVP15,
    (o16 _ _ _ (by decide)).trans rQ15,
    (o16 _ _ _ (by decide)).trans rdO15,
    (o16 _ _ _ (by decide)).trans rLSE15,
    (o16 _ _ _ (by decide)).trans rKB15,
    (o16 _ _ _ (by decide)).trans rVB15,
    rVA16⟩⟩

private structure RawDotSnapshot
    {M D B N : Nat} (x : Tensors M D B N) (block : Fin N) (s₀ s2 : BlockState) : Prop where
  base : BaseLoadedSnapshot x block s₀ s2
  hRawAll : s2.regs .real [M, B * N] "raw_all" =
    some (Tile.ofReal fun idx : TileIndex [M, B * N] => dotScore x.q x.k x.scale idx.1 idx.2.1)
  hRawBlk : s2.regs .real [M, B] "raw_block" =
    some (Tile.ofReal fun idx : TileIndex [M, B] =>
      dotScore x.q x.k x.scale idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1))

/-- Stage 1b (4 statements): `k_all_ptrs`, `k_all`, `raw_all`, `raw_block`,
shared across rows 123–126. -/
private noncomputable def rawDotStmts {M D B N : Nat} (r : Regions) (x : Tensors M D B N) :
    List Stmt :=
  ((alibiKernel r 0 0 x).body.drop 16).take 4

private theorem raw_dot_stage
    {M D B N : Nat} (r : Regions) (x : Tensors M D B N) (s₀ s1 : BlockState) (block : Fin N)
    (inputs : Inputs r x s₀) (hBase : BaseLoadedSnapshot x block s₀ s1) :
    ∃ s2, stepStmts (rawDotStmts r x) s1 = some s2 ∧ RawDotSnapshot x block s₀ s2 := by
  have hK0 : ∀ (j : Fin (B * N)) (d : Fin D),
      s₀.readMem r.k (j.val * D + d.val) = x.k (j, d, PUnit.unit) := by
    intro j d; simpa [InputAt, rowOff, Offset.rowMajor2D, Offset.strided] using inputs.k (j, d, PUnit.unit)
  let tKAllPtrs : Tile .nat [B * N, D] := ⟨Offset.rowMajor2D (rows := B * N) (cols := D) 0 D⟩
  let tKAll : Tile .real [B * N, D] := Tile.ofReal x.k
  let tRawAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => dotScore x.q x.k x.scale idx.1 idx.2.1)
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tRawBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dotScore x.q x.k x.scale idx.1 (bIdx idx.2.1))
  simp only [rawDotStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]
  -- 1. k_all_ptrs
  refine step_assign (v := tKAllPtrs) (by
    repeat unfold evalOp
    simp [Option.bind, hBase.hOffsN, hBase.hOffsD, NumericDType.mul, NumericDType.add,
      Tile.bop, Tile.expandDim, TileShape.dropInsertedIndex, tKAllPtrs]
    funext ⟨j, d, ⟨⟩⟩; simp [Offset.rowMajor2D, Offset.strided]) fun s17 hm17 rKAP17 o17 => ?_
  have hmem17 : s17.mem = s₀.mem := hm17.trans hBase.hMem
  have rQ17 := (o17 _ _ _ (by decide)).trans hBase.hQ
  have rKB17 := (o17 _ _ _ (by decide)).trans hBase.hKBlk
  -- 2. k_all
  refine step_assign (v := tKAll) (by
    simp only [evalOp, rKAP17, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1; congr 1; funext ⟨j, d, ⟨⟩⟩
    rw [readMemValue_real_eq_some]
    simp only [BlockState.readMem, hmem17, tKAllPtrs, Offset.rowMajor2D, Offset.strided,
      Nat.zero_add, Nat.mul_one]
    exact congrArg some (hK0 j d)) fun s18 hm18 rKA18 o18 => ?_
  have hmem18 : s18.mem = s₀.mem := hm18.trans hmem17
  have rQ18 := (o18 _ _ _ (by decide)).trans rQ17
  have rKB18 := (o18 _ _ _ (by decide)).trans rKB17
  -- 3. raw_all
  refine step_assign (v := tRawAll) (by
    repeat unfold evalOp
    simp [Option.bind, rQ18, rKA18, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tKAll, tRawAll, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp only [dotScore, StreamingAccumulator.scaledScore]
    congr 1; ring) fun s19 hm19 rRA19 o19 => ?_
  have hmem19 : s19.mem = s₀.mem := hm19.trans hmem18
  have rQ19 := (o19 _ _ _ (by decide)).trans rQ18
  have rKB19 := (o19 _ _ _ (by decide)).trans rKB18
  -- 4. raw_block
  refine step_assign (v := tRawBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rQ19, rKB19, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tRawBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    simp only [dotScore, StreamingAccumulator.scaledScore]
    congr 1; ring) fun s20 hm20 rRB20 o20 => ?_
  have hmem20 : s20.mem = s₀.mem := hm20.trans hmem19
  have hKeep : ∀ {d sh n}, n ≠ "k_all_ptrs" → n ≠ "k_all" → n ≠ "raw_all" → n ≠ "raw_block" →
      s20.regs d sh n = s1.regs d sh n := by
    intro d sh n h1 h2 h3 h4
    exact (o20 _ _ _ h4).trans ((o19 _ _ _ h3).trans ((o18 _ _ _ h2).trans (o17 _ _ _ h1)))
  exact ⟨s20, stepStmts.nil, ⟨⟨hmem20,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hOffsM,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hOffsB,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hOffsN,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hOffsD,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hQPtrs,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hKPtrs,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hVPtrs,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hQ,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hdO,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hLSE,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hKBlk,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hVBlk,
    (hKeep (by decide) (by decide) (by decide) (by decide)).trans hBase.hVAll⟩,
    (o20 _ _ _ (by decide)).trans rRA19, rRB20⟩⟩

/-- Snapshot entering the common backward math stage (Stage 3). -/
private structure ScoresReadySnapshot
    {M D B N : Nat} (visible : Fin M → Fin (B * N) → Bool)
    (score : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (block : Fin N) (s₀ sMid : BlockState) : Prop where
  hMem : sMid.mem = s₀.mem
  hQPtrs : sMid.regs .nat [M, D] "q_ptrs" =
    some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D])
  hKPtrs : sMid.regs .nat [B, D] "k_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hVPtrs : sMid.regs .nat [B, D] "v_block_ptrs" =
    some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D])
  hQ : sMid.regs .real [M, D] "q" = some (Tile.ofReal x.q)
  hdO : sMid.regs .real [M, D] "dO" = some (Tile.ofReal x.dO)
  hLSE : sMid.regs .real [M] "lse" = some (Tile.ofReal (fun idx : TileIndex [M] => x.lse idx.1))
  hKBlk : sMid.regs .real [B, D] "k_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      x.k (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hVBlk : sMid.regs .real [B, D] "v_block" =
    some (Tile.ofReal fun idx : TileIndex [B, D] =>
      x.v (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit))
  hVAll : sMid.regs .real [B * N, D] "v_all" = some (Tile.ofReal x.v)
  hScoresAll : sMid.regs .real [M, B * N] "scores_all" =
    some (⟨fun idx => if visible idx.1 idx.2.1 then some (score idx.1 idx.2.1) else none⟩ :
      Tile .real [M, B * N])
  hScoresBlk : sMid.regs .real [M, B] "scores_block" =
    some (⟨fun idx =>
      let j := StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1
      if visible idx.1 j then some (score idx.1 j) else none⟩ : Tile .real [M, B])

/-- Stage 3a (10 statements): common backward math with explicit `score_grad_block`
(shared by rows 122, 125, 126). -/
private noncomputable def bwdGradStmts {M D B N : Nat} (r : Regions) (x : Tensors M D B N) :
    List Stmt :=
  ((softcapKernel r 1 x).body.drop 24).take 10

private theorem bwd_grad_stage
    {M D B N : Nat} (r : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (block : Fin N) (s₀ sMid : BlockState)
    (hReady : ScoresReadySnapshot visible score x block s₀ sMid)
    (hGrad : sMid.regs .real [M, B] "score_grad_block" =
      some (Tile.ofReal fun idx : TileIndex [M, B] =>
        scoreGrad idx.1 (StreamingAccumulator.blockIndex B N block.val block.isLt idx.2.1))) :
    ∃ pre, stepStmts (bwdGradStmts r x) sMid = some pre ∧
      pre.mem = s₀.mem ∧
      pre.regs .nat [M, D] "q_ptrs" =
        some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D]) ∧
      pre.regs .nat [B, D] "k_block_ptrs" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D]) ∧
      pre.regs .nat [B, D] "v_block_ptrs" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D]) ∧
      pre.regs .real [M, D] "dQ_part" =
        some (Tile.ofReal (dQBlockContributionScoreVariant visible score scoreGrad
          x.k x.v x.dO x.lse x.scale block)) ∧
      pre.regs .real [B, D] "dK_block" =
        some (Tile.ofReal fun idx : TileIndex [B, D] =>
          (attentionBackwardRealScoreVariant visible score scoreGrad
            x.q x.k x.v x.dO x.lse x.scale).dK
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      pre.regs .real [B, D] "dV_block" =
        some (Tile.ofReal fun idx : TileIndex [B, D] =>
          (attentionBackwardRealScoreVariant visible score scoreGrad
            x.q x.k x.v x.dO x.lse x.scale).dV
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) := by
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tPAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => probabilityScore visible score x.lse idx.1 idx.2.1)
  let tdPAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => dPScore x.v x.dO idx.1 idx.2.1)
  let tCorr : Tile .real [M] :=
    Tile.ofReal (fun idx => rowCorrectionScore visible score x.v x.dO x.lse idx.1)
  let tPBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => probabilityScore visible score x.lse idx.1 (bIdx idx.2.1))
  let tdVBlk : Tile .real [B, D] :=
    Tile.ofReal (fun idx =>
      (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
        (bIdx idx.1, idx.2.1, PUnit.unit))
  let tdPBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dPScore x.v x.dO idx.1 (bIdx idx.2.1))
  let tdSBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dSScore visible score x.v x.dO x.lse idx.1 (bIdx idx.2.1))
  let tdSEff : Tile .real [M, B] :=
    Tile.ofReal (fun idx =>
      dSScore visible score x.v x.dO x.lse idx.1 (bIdx idx.2.1) *
        scoreGrad idx.1 (bIdx idx.2.1))
  let tdQPart : Tile .real [M, D] :=
    Tile.ofReal (dQBlockContributionScoreVariant visible score scoreGrad
      x.k x.v x.dO x.lse x.scale block)
  let tdKBlk : Tile .real [B, D] :=
    Tile.ofReal (fun idx =>
      (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dK
        (bIdx idx.1, idx.2.1, PUnit.unit))
  simp only [bwdGradStmts, softcapKernel, fa1BackwardAtomicDQSoftcapKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]
  -- 1. p_all
  refine step_assign (v := tPAll) (by
    repeat unfold evalOp
    simp [Option.bind, hReady.hScoresAll, hReady.hLSE, NumericDType.sub, Tile.uop, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tPAll, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    cases hv : visible i j <;> simp [hv, probabilityScore, WithBot.realExp]) fun s1 hm1 rPA1 o1 => ?_
  have hmem1 : s1.mem = s₀.mem := hm1.trans hReady.hMem
  have rdO1 := (o1 _ _ _ (by decide)).trans hReady.hdO
  have rVA1 := (o1 _ _ _ (by decide)).trans hReady.hVAll
  have rLSE1 := (o1 _ _ _ (by decide)).trans hReady.hLSE
  have rSB1 := (o1 _ _ _ (by decide)).trans hReady.hScoresBlk
  have rVB1 := (o1 _ _ _ (by decide)).trans hReady.hVBlk
  have rKB1 := (o1 _ _ _ (by decide)).trans hReady.hKBlk
  have rQ1 := (o1 _ _ _ (by decide)).trans hReady.hQ
  have rG1 := (o1 _ _ _ (by decide)).trans hGrad
  have rQP1 := (o1 _ _ _ (by decide)).trans hReady.hQPtrs
  have rKP1 := (o1 _ _ _ (by decide)).trans hReady.hKPtrs
  have rVP1 := (o1 _ _ _ (by decide)).trans hReady.hVPtrs
  -- 2. dP_all
  refine step_assign (v := tdPAll) (by
    repeat unfold evalOp
    simp [Option.bind, rdO1, rVA1, Tile.dot, Tile.transpose, tdPAll, Tile.ofReal, dPScore])
    fun s2 hm2 rdPA2 o2 => ?_
  have hmem2 : s2.mem = s₀.mem := hm2.trans hmem1
  have rPA2 := (o2 _ _ _ (by decide)).trans rPA1
  have rdO2 := (o2 _ _ _ (by decide)).trans rdO1
  have rLSE2 := (o2 _ _ _ (by decide)).trans rLSE1
  have rSB2 := (o2 _ _ _ (by decide)).trans rSB1
  have rVB2 := (o2 _ _ _ (by decide)).trans rVB1
  have rKB2 := (o2 _ _ _ (by decide)).trans rKB1
  have rQ2 := (o2 _ _ _ (by decide)).trans rQ1
  have rG2 := (o2 _ _ _ (by decide)).trans rG1
  have rQP2 := (o2 _ _ _ (by decide)).trans rQP1
  have rKP2 := (o2 _ _ _ (by decide)).trans rKP1
  have rVP2 := (o2 _ _ _ (by decide)).trans rVP1
  -- 3. corr
  refine step_assign (v := tCorr) (by
    repeat unfold evalOp
    simp [Option.bind, rPA2, rdPA2, NumericDType.mul, Tile.reduceSumDrop, Tile.bop,
      TileShape.insertAxisIndex, tPAll, tdPAll, tCorr, Tile.ofReal, rowCorrectionScore]; rfl)
    fun s3 hm3 rC3 o3 => ?_
  have hmem3 : s3.mem = s₀.mem := hm3.trans hmem2
  have rdO3 := (o3 _ _ _ (by decide)).trans rdO2
  have rLSE3 := (o3 _ _ _ (by decide)).trans rLSE2
  have rSB3 := (o3 _ _ _ (by decide)).trans rSB2
  have rVB3 := (o3 _ _ _ (by decide)).trans rVB2
  have rKB3 := (o3 _ _ _ (by decide)).trans rKB2
  have rQ3 := (o3 _ _ _ (by decide)).trans rQ2
  have rG3 := (o3 _ _ _ (by decide)).trans rG2
  have rQP3 := (o3 _ _ _ (by decide)).trans rQP2
  have rKP3 := (o3 _ _ _ (by decide)).trans rKP2
  have rVP3 := (o3 _ _ _ (by decide)).trans rVP2
  -- 4. p_block
  refine step_assign (v := tPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rSB3, rLSE3, NumericDType.sub, Tile.uop, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tPBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    cases hv : visible i (bIdx j) <;> simp [hv, probabilityScore, WithBot.realExp, bIdx])
    fun s4 hm4 rPB4 o4 => ?_
  have hmem4 : s4.mem = s₀.mem := hm4.trans hmem3
  have rC4 := (o4 _ _ _ (by decide)).trans rC3
  have rdO4 := (o4 _ _ _ (by decide)).trans rdO3
  have rVB4 := (o4 _ _ _ (by decide)).trans rVB3
  have rKB4 := (o4 _ _ _ (by decide)).trans rKB3
  have rQ4 := (o4 _ _ _ (by decide)).trans rQ3
  have rG4 := (o4 _ _ _ (by decide)).trans rG3
  have rQP4 := (o4 _ _ _ (by decide)).trans rQP3
  have rKP4 := (o4 _ _ _ (by decide)).trans rKP3
  have rVP4 := (o4 _ _ _ (by decide)).trans rVP3
  -- 5. dV_block
  refine step_assign (v := tdVBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB4, rdO4, Tile.dot, Tile.transpose, tPBlk, tdVBlk, Tile.ofReal,
      attentionBackwardRealScoreVariant]) fun s5 hm5 rdVB5 o5 => ?_
  have hmem5 : s5.mem = s₀.mem := hm5.trans hmem4
  have rPB5 := (o5 _ _ _ (by decide)).trans rPB4
  have rC5 := (o5 _ _ _ (by decide)).trans rC4
  have rdO5 := (o5 _ _ _ (by decide)).trans rdO4
  have rVB5 := (o5 _ _ _ (by decide)).trans rVB4
  have rKB5 := (o5 _ _ _ (by decide)).trans rKB4
  have rQ5 := (o5 _ _ _ (by decide)).trans rQ4
  have rG5 := (o5 _ _ _ (by decide)).trans rG4
  have rQP5 := (o5 _ _ _ (by decide)).trans rQP4
  have rKP5 := (o5 _ _ _ (by decide)).trans rKP4
  have rVP5 := (o5 _ _ _ (by decide)).trans rVP4
  -- 6. dP_block
  refine step_assign (v := tdPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdO5, rVB5, Tile.dot, Tile.transpose, tdPBlk, Tile.ofReal, dPScore, bIdx])
    fun s6 hm6 rdPB6 o6 => ?_
  have hmem6 : s6.mem = s₀.mem := hm6.trans hmem5
  have rPB6 := (o6 _ _ _ (by decide)).trans rPB5
  have rC6 := (o6 _ _ _ (by decide)).trans rC5
  have rKB6 := (o6 _ _ _ (by decide)).trans rKB5
  have rQ6 := (o6 _ _ _ (by decide)).trans rQ5
  have rG6 := (o6 _ _ _ (by decide)).trans rG5
  have rdVB6 := (o6 _ _ _ (by decide)).trans rdVB5
  have rQP6 := (o6 _ _ _ (by decide)).trans rQP5
  have rKP6 := (o6 _ _ _ (by decide)).trans rKP5
  have rVP6 := (o6 _ _ _ (by decide)).trans rVP5
  -- 7. dS_block
  refine step_assign (v := tdSBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB6, rdPB6, rC6, NumericDType.mul, NumericDType.sub, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tPBlk, tdPBlk, tCorr, tdSBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩; simp [dSScore]) fun s7 hm7 rdSB7 o7 => ?_
  have hmem7 : s7.mem = s₀.mem := hm7.trans hmem6
  have rKB7 := (o7 _ _ _ (by decide)).trans rKB6
  have rQ7 := (o7 _ _ _ (by decide)).trans rQ6
  have rG7 := (o7 _ _ _ (by decide)).trans rG6
  have rdVB7 := (o7 _ _ _ (by decide)).trans rdVB6
  have rQP7 := (o7 _ _ _ (by decide)).trans rQP6
  have rKP7 := (o7 _ _ _ (by decide)).trans rKP6
  have rVP7 := (o7 _ _ _ (by decide)).trans rVP6
  -- 8. dS_eff
  refine step_assign (v := tdSEff) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB7, rG7, NumericDType.mul, Tile.bop, tdSBlk, tdSEff, Tile.ofReal, bIdx])
    fun s8 hm8 rdSE8 o8 => ?_
  have hmem8 : s8.mem = s₀.mem := hm8.trans hmem7
  have rKB8 := (o8 _ _ _ (by decide)).trans rKB7
  have rQ8 := (o8 _ _ _ (by decide)).trans rQ7
  have rdVB8 := (o8 _ _ _ (by decide)).trans rdVB7
  have rQP8 := (o8 _ _ _ (by decide)).trans rQP7
  have rKP8 := (o8 _ _ _ (by decide)).trans rKP7
  have rVP8 := (o8 _ _ _ (by decide)).trans rVP7
  -- 9. dQ_part
  refine step_assign (v := tdQPart) (by
    repeat unfold evalOp
    simp [Option.bind, rdSE8, rKB8, NumericDType.mul, Tile.bop, Tile.dot, tdSEff, tdQPart,
      Tile.ofReal]
    funext ⟨i, d, ⟨⟩⟩
    simp only [dQBlockContributionScoreVariant, bIdx]
    congr 1; ring) fun s9 hm9 rdQP9 o9 => ?_
  have hmem9 : s9.mem = s₀.mem := hm9.trans hmem8
  have rQ9 := (o9 _ _ _ (by decide)).trans rQ8
  have rdSE9 := (o9 _ _ _ (by decide)).trans rdSE8
  have rdVB9 := (o9 _ _ _ (by decide)).trans rdVB8
  have rQP9 := (o9 _ _ _ (by decide)).trans rQP8
  have rKP9 := (o9 _ _ _ (by decide)).trans rKP8
  have rVP9 := (o9 _ _ _ (by decide)).trans rVP8
  -- 10. dK_block
  refine step_assign (v := tdKBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdSE9, rQ9, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tdSEff, tdKBlk, Tile.ofReal]
    funext ⟨j, d, ⟨⟩⟩
    simp only [attentionBackwardRealScoreVariant, bIdx]
    congr 1; ring) fun s10 hm10 rdKB10 o10 => ?_
  exact ⟨s10, stepStmts.nil, hm10.trans hmem9,
    (o10 _ _ _ (by decide)).trans rQP9,
    (o10 _ _ _ (by decide)).trans rKP9,
    (o10 _ _ _ (by decide)).trans rVP9,
    (o10 _ _ _ (by decide)).trans rdQP9,
    rdKB10,
    (o10 _ _ _ (by decide)).trans rdVB9⟩

/-- Stage 3b (9 statements): common backward math for `unitScoreGrad`
(shared by rows 123 and 124). -/
private noncomputable def bwdUnitStmts {M D B N : Nat} (r : Regions) (x : Tensors M D B N) :
    List Stmt :=
  ((alibiKernel r 0 0 x).body.drop 27).take 9

private theorem bwd_unit_stage
    {M D B N : Nat} (r : Regions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (block : Fin N) (s₀ sMid : BlockState)
    (hReady : ScoresReadySnapshot visible score x block s₀ sMid) :
    ∃ pre, stepStmts (bwdUnitStmts r x) sMid = some pre ∧
      pre.mem = s₀.mem ∧
      pre.regs .nat [M, D] "q_ptrs" =
        some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D]) ∧
      pre.regs .nat [B, D] "k_block_ptrs" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D]) ∧
      pre.regs .nat [B, D] "v_block_ptrs" =
        some (⟨Offset.rowMajor2D (rows := B) (cols := D) (block.val * B * D) D⟩ : Tile .nat [B, D]) ∧
      pre.regs .real [M, D] "dQ_part" =
        some (Tile.ofReal (dQBlockContributionScoreVariant visible score unitScoreGrad
          x.k x.v x.dO x.lse x.scale block)) ∧
      pre.regs .real [B, D] "dK_block" =
        some (Tile.ofReal fun idx : TileIndex [B, D] =>
          (attentionBackwardRealScoreVariant visible score unitScoreGrad
            x.q x.k x.v x.dO x.lse x.scale).dK
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) ∧
      pre.regs .real [B, D] "dV_block" =
        some (Tile.ofReal fun idx : TileIndex [B, D] =>
          (attentionBackwardRealScoreVariant visible score unitScoreGrad
            x.q x.k x.v x.dO x.lse x.scale).dV
            (StreamingAccumulator.blockIndex B N block.val block.isLt idx.1, idx.2.1, PUnit.unit)) := by
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tPAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => probabilityScore visible score x.lse idx.1 idx.2.1)
  let tdPAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => dPScore x.v x.dO idx.1 idx.2.1)
  let tCorr : Tile .real [M] :=
    Tile.ofReal (fun idx => rowCorrectionScore visible score x.v x.dO x.lse idx.1)
  let tPBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => probabilityScore visible score x.lse idx.1 (bIdx idx.2.1))
  let tdVBlk : Tile .real [B, D] :=
    Tile.ofReal (fun idx =>
      (attentionBackwardRealScoreVariant visible score unitScoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
        (bIdx idx.1, idx.2.1, PUnit.unit))
  let tdPBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dPScore x.v x.dO idx.1 (bIdx idx.2.1))
  let tdSBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => dSScore visible score x.v x.dO x.lse idx.1 (bIdx idx.2.1))
  let tdQPart : Tile .real [M, D] :=
    Tile.ofReal (dQBlockContributionScoreVariant visible score unitScoreGrad
      x.k x.v x.dO x.lse x.scale block)
  let tdKBlk : Tile .real [B, D] :=
    Tile.ofReal (fun idx =>
      (attentionBackwardRealScoreVariant visible score unitScoreGrad x.q x.k x.v x.dO x.lse x.scale).dK
        (bIdx idx.1, idx.2.1, PUnit.unit))
  simp only [bwdUnitStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.drop, List.take]
  -- 1. p_all
  refine step_assign (v := tPAll) (by
    repeat unfold evalOp
    simp [Option.bind, hReady.hScoresAll, hReady.hLSE, NumericDType.sub, Tile.uop, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tPAll, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    cases hv : visible i j <;> simp [hv, probabilityScore, WithBot.realExp]) fun s1 hm1 rPA1 o1 => ?_
  have hmem1 : s1.mem = s₀.mem := hm1.trans hReady.hMem
  have rdO1 := (o1 _ _ _ (by decide)).trans hReady.hdO
  have rVA1 := (o1 _ _ _ (by decide)).trans hReady.hVAll
  have rLSE1 := (o1 _ _ _ (by decide)).trans hReady.hLSE
  have rSB1 := (o1 _ _ _ (by decide)).trans hReady.hScoresBlk
  have rVB1 := (o1 _ _ _ (by decide)).trans hReady.hVBlk
  have rKB1 := (o1 _ _ _ (by decide)).trans hReady.hKBlk
  have rQ1 := (o1 _ _ _ (by decide)).trans hReady.hQ
  have rQP1 := (o1 _ _ _ (by decide)).trans hReady.hQPtrs
  have rKP1 := (o1 _ _ _ (by decide)).trans hReady.hKPtrs
  have rVP1 := (o1 _ _ _ (by decide)).trans hReady.hVPtrs
  -- 2. dP_all
  refine step_assign (v := tdPAll) (by
    repeat unfold evalOp
    simp [Option.bind, rdO1, rVA1, Tile.dot, Tile.transpose, tdPAll, Tile.ofReal, dPScore])
    fun s2 hm2 rdPA2 o2 => ?_
  have hmem2 : s2.mem = s₀.mem := hm2.trans hmem1
  have rPA2 := (o2 _ _ _ (by decide)).trans rPA1
  have rdO2 := (o2 _ _ _ (by decide)).trans rdO1
  have rLSE2 := (o2 _ _ _ (by decide)).trans rLSE1
  have rSB2 := (o2 _ _ _ (by decide)).trans rSB1
  have rVB2 := (o2 _ _ _ (by decide)).trans rVB1
  have rKB2 := (o2 _ _ _ (by decide)).trans rKB1
  have rQ2 := (o2 _ _ _ (by decide)).trans rQ1
  have rQP2 := (o2 _ _ _ (by decide)).trans rQP1
  have rKP2 := (o2 _ _ _ (by decide)).trans rKP1
  have rVP2 := (o2 _ _ _ (by decide)).trans rVP1
  -- 3. corr
  refine step_assign (v := tCorr) (by
    repeat unfold evalOp
    simp [Option.bind, rPA2, rdPA2, NumericDType.mul, Tile.reduceSumDrop, Tile.bop,
      TileShape.insertAxisIndex, tPAll, tdPAll, tCorr, Tile.ofReal, rowCorrectionScore]; rfl)
    fun s3 hm3 rC3 o3 => ?_
  have hmem3 : s3.mem = s₀.mem := hm3.trans hmem2
  have rdO3 := (o3 _ _ _ (by decide)).trans rdO2
  have rLSE3 := (o3 _ _ _ (by decide)).trans rLSE2
  have rSB3 := (o3 _ _ _ (by decide)).trans rSB2
  have rVB3 := (o3 _ _ _ (by decide)).trans rVB2
  have rKB3 := (o3 _ _ _ (by decide)).trans rKB2
  have rQ3 := (o3 _ _ _ (by decide)).trans rQ2
  have rQP3 := (o3 _ _ _ (by decide)).trans rQP2
  have rKP3 := (o3 _ _ _ (by decide)).trans rKP2
  have rVP3 := (o3 _ _ _ (by decide)).trans rVP2
  -- 4. p_block
  refine step_assign (v := tPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rSB3, rLSE3, NumericDType.sub, Tile.uop, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, tPBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩
    cases hv : visible i (bIdx j) <;> simp [hv, probabilityScore, WithBot.realExp, bIdx])
    fun s4 hm4 rPB4 o4 => ?_
  have hmem4 : s4.mem = s₀.mem := hm4.trans hmem3
  have rC4 := (o4 _ _ _ (by decide)).trans rC3
  have rdO4 := (o4 _ _ _ (by decide)).trans rdO3
  have rVB4 := (o4 _ _ _ (by decide)).trans rVB3
  have rKB4 := (o4 _ _ _ (by decide)).trans rKB3
  have rQ4 := (o4 _ _ _ (by decide)).trans rQ3
  have rQP4 := (o4 _ _ _ (by decide)).trans rQP3
  have rKP4 := (o4 _ _ _ (by decide)).trans rKP3
  have rVP4 := (o4 _ _ _ (by decide)).trans rVP3
  -- 5. dV_block
  refine step_assign (v := tdVBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB4, rdO4, Tile.dot, Tile.transpose, tPBlk, tdVBlk, Tile.ofReal,
      attentionBackwardRealScoreVariant]) fun s5 hm5 rdVB5 o5 => ?_
  have hmem5 : s5.mem = s₀.mem := hm5.trans hmem4
  have rPB5 := (o5 _ _ _ (by decide)).trans rPB4
  have rC5 := (o5 _ _ _ (by decide)).trans rC4
  have rdO5 := (o5 _ _ _ (by decide)).trans rdO4
  have rVB5 := (o5 _ _ _ (by decide)).trans rVB4
  have rKB5 := (o5 _ _ _ (by decide)).trans rKB4
  have rQ5 := (o5 _ _ _ (by decide)).trans rQ4
  have rQP5 := (o5 _ _ _ (by decide)).trans rQP4
  have rKP5 := (o5 _ _ _ (by decide)).trans rKP4
  have rVP5 := (o5 _ _ _ (by decide)).trans rVP4
  -- 6. dP_block
  refine step_assign (v := tdPBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdO5, rVB5, Tile.dot, Tile.transpose, tdPBlk, Tile.ofReal, dPScore, bIdx])
    fun s6 hm6 rdPB6 o6 => ?_
  have hmem6 : s6.mem = s₀.mem := hm6.trans hmem5
  have rPB6 := (o6 _ _ _ (by decide)).trans rPB5
  have rC6 := (o6 _ _ _ (by decide)).trans rC5
  have rKB6 := (o6 _ _ _ (by decide)).trans rKB5
  have rQ6 := (o6 _ _ _ (by decide)).trans rQ5
  have rdVB6 := (o6 _ _ _ (by decide)).trans rdVB5
  have rQP6 := (o6 _ _ _ (by decide)).trans rQP5
  have rKP6 := (o6 _ _ _ (by decide)).trans rKP5
  have rVP6 := (o6 _ _ _ (by decide)).trans rVP5
  -- 7. dS_block
  refine step_assign (v := tdSBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rPB6, rdPB6, rC6, NumericDType.mul, NumericDType.sub, Tile.bop,
      Tile.expandDim, TileShape.dropInsertedIndex, tPBlk, tdPBlk, tCorr, tdSBlk, Tile.ofReal]
    funext ⟨i, j, ⟨⟩⟩; simp [dSScore]) fun s7 hm7 rdSB7 o7 => ?_
  have hmem7 : s7.mem = s₀.mem := hm7.trans hmem6
  have rKB7 := (o7 _ _ _ (by decide)).trans rKB6
  have rQ7 := (o7 _ _ _ (by decide)).trans rQ6
  have rdVB7 := (o7 _ _ _ (by decide)).trans rdVB6
  have rQP7 := (o7 _ _ _ (by decide)).trans rQP6
  have rKP7 := (o7 _ _ _ (by decide)).trans rKP6
  have rVP7 := (o7 _ _ _ (by decide)).trans rVP6
  -- 8. dQ_part
  refine step_assign (v := tdQPart) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB7, rKB7, NumericDType.mul, Tile.bop, Tile.dot, tdSBlk, tdQPart,
      Tile.ofReal]
    funext ⟨i, d, ⟨⟩⟩
    simp only [dQBlockContributionScoreVariant, unitScoreGrad, mul_one, bIdx]
    congr 1; ring) fun s8 hm8 rdQP8 o8 => ?_
  have hmem8 : s8.mem = s₀.mem := hm8.trans hmem7
  have rQ8 := (o8 _ _ _ (by decide)).trans rQ7
  have rdSB8 := (o8 _ _ _ (by decide)).trans rdSB7
  have rdVB8 := (o8 _ _ _ (by decide)).trans rdVB7
  have rQP8 := (o8 _ _ _ (by decide)).trans rQP7
  have rKP8 := (o8 _ _ _ (by decide)).trans rKP7
  have rVP8 := (o8 _ _ _ (by decide)).trans rVP7
  -- 9. dK_block
  refine step_assign (v := tdKBlk) (by
    repeat unfold evalOp
    simp [Option.bind, rdSB8, rQ8, NumericDType.mul, Tile.bop, Tile.dot, Tile.transpose,
      tdSBlk, tdKBlk, Tile.ofReal]
    funext ⟨j, d, ⟨⟩⟩
    simp only [attentionBackwardRealScoreVariant, unitScoreGrad, mul_one, bIdx]
    congr 1; ring) fun s9 hm9 rdKB9 o9 => ?_
  exact ⟨s9, stepStmts.nil, hm9.trans hmem8,
    (o9 _ _ _ (by decide)).trans rQP8,
    (o9 _ _ _ (by decide)).trans rKP8,
    (o9 _ _ _ (by decide)).trans rVP8,
    (o9 _ _ _ (by decide)).trans rdQP8,
    rdKB9,
    (o9 _ _ _ (by decide)).trans rdVB8⟩

private theorem real_max_delta_eq_natAbsDiff' (a b c : Nat) :
    max ((c : ℝ) - ((a : ℝ) + (b : ℝ))) (((a : ℝ) + (b : ℝ)) - (c : ℝ)) =
      (natAbsDiff (a + b) c : ℝ) := by
  have h := real_max_delta_eq_natAbsDiff (a + b) c
  have h1 : ((a + b : Nat) : ℝ) = (a : ℝ) + (b : ℝ) := Nat.cast_add a b
  rw [h1] at h
  simpa [show (0 : ℝ) - ((c : ℝ) - ((a : ℝ) + (b : ℝ))) = ((a : ℝ) + (b : ℝ)) - (c : ℝ) by ring] using h

private theorem step_prefix_three {xs ys zs : List Stmt} {s₀ s₁ s₂ s₃ : BlockState}
    (h1 : stepStmts xs s₀ = some s₁)
    (h2 : stepStmts ys s₁ = some s₂)
    (h3 : stepStmts zs s₂ = some s₃) :
    stepStmts (xs ++ ys ++ zs) s₀ = some s₃ := by
  rw [stepStmts.append_some_iff]
  refine ⟨s₂, ?_, h3⟩
  rw [stepStmts.append_some_iff]
  exact ⟨s₁, h1, h2⟩

private theorem step_prefix_four {xs ys zs ws : List Stmt} {s₀ s₁ s₂ s₃ s₄ : BlockState}
    (h1 : stepStmts xs s₀ = some s₁)
    (h2 : stepStmts ys s₁ = some s₂)
    (h3 : stepStmts zs s₂ = some s₃)
    (h4 : stepStmts ws s₃ = some s₄) :
    stepStmts (xs ++ ys ++ zs ++ ws) s₀ = some s₄ := by
  rw [stepStmts.append_some_iff]
  exact ⟨s₃, step_prefix_three h1 h2 h3, h4⟩

/-! ### Row 122: Concrete general score-variant backward theorem -/

private theorem scoreVariant_prefix_snapshot
    {M D B N : Nat} (r : ScoreVariantRegions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val)
    (inputs : ScoreVariantInputs r visible score scoreGrad x s₀) :
    ∃ pre, PreAtomicSnapshot (scoreVariantKernel r x) 37 r.base visible score scoreGrad x block s₀ pre := by
  obtain ⟨s1, hs1, hBase⟩ := base_load_stage r.base x s₀ block hPid inputs.base
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tMatAllPtrs : Tile .nat [M, B * N] := ⟨fun idx => idx.1.val * (B * N) + idx.2.1.val⟩
  let tMatBlkPtrs : Tile .nat [M, B] := ⟨fun idx => idx.1.val * (B * N) + (block.val * B + idx.2.1.val)⟩
  let tMaskAllV : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => s₀.readMem r.mask (idx.1.val * (B * N) + idx.2.1.val))
  let tMaskBlkV : Tile .real [M, B] :=
    Tile.ofReal (fun idx => s₀.readMem r.mask (idx.1.val * (B * N) + (block.val * B + idx.2.1.val)))
  let tScoreAllV : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => score idx.1 idx.2.1)
  let tScoreBlkV : Tile .real [M, B] :=
    Tile.ofReal (fun idx => score idx.1 (bIdx idx.2.1))
  let tScoreGradBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => scoreGrad idx.1 (bIdx idx.2.1))
  let tMaskAll : Tile .bool [M, B * N] := ⟨fun idx => visible idx.1 idx.2.1⟩
  let tScoresAll : Tile .real [M, B * N] :=
    ⟨fun idx => if visible idx.1 idx.2.1 then some (score idx.1 idx.2.1) else none⟩
  let tMaskBlk : Tile .bool [M, B] := ⟨fun idx => visible idx.1 (bIdx idx.2.1)⟩
  let tScoresBlk : Tile .real [M, B] :=
    ⟨fun idx => if visible idx.1 (bIdx idx.2.1) then some (score idx.1 (bIdx idx.2.1)) else none⟩
  let midStmts := ((scoreVariantKernel r x).body.drop 16).take 11
  have hMid : ∃ sMid, stepStmts midStmts s1 = some sMid ∧
      ScoresReadySnapshot visible score x block s₀ sMid ∧
      sMid.regs .real [M, B] "score_grad_block" = some tScoreGradBlk := by
    simp only [midStmts, scoreVariantKernel, fa1BackwardAtomicDQScoreVariantKernel,
      ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop, List.take]
    -- 1. mat_all_ptrs
    refine step_assign (v := tMatAllPtrs) (by
      repeat unfold evalOp
      simp [Option.bind, hBase.hOffsM, hBase.hOffsN, NumericDType.mul, NumericDType.add,
        Tile.bop, Tile.expandDim, TileShape.dropInsertedIndex, tMatAllPtrs]) fun s2 hm2 rMAP2 o2 => ?_
    have hmem2 := hm2.trans hBase.hMem
    have rOM2 := (o2 _ _ _ (by decide)).trans hBase.hOffsM
    have rOB2 := (o2 _ _ _ (by decide)).trans hBase.hOffsB
    -- 2. mat_block_ptrs
    refine step_assign (v := tMatBlkPtrs) (by
      repeat unfold evalOp
      simp [Option.bind, rOM2, rOB2, NumericDType.mul, NumericDType.add,
        Tile.bop, Tile.expandDim, TileShape.dropInsertedIndex, tMatBlkPtrs]) fun s3 hm3 rMBP3 o3 => ?_
    have hmem3 := hm3.trans hmem2
    have rMAP3 := (o3 _ _ _ (by decide)).trans rMAP2
    -- 3. mask_all_v
    refine step_assign (v := tMaskAllV) (by
      simp only [evalOp, rMAP3, Option.bind_eq_bind, Option.bind_some, Region.cast]
      congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
      rw [readMemValue_real_eq_some, BlockState.readMem, hmem3]; rfl) fun s4 hm4 rMAV4 o4 => ?_
    have hmem4 := hm4.trans hmem3
    have rMAP4 := (o4 _ _ _ (by decide)).trans rMAP3
    have rMBP4 := (o4 _ _ _ (by decide)).trans rMBP3
    -- 4. mask_blk_v
    refine step_assign (v := tMaskBlkV) (by
      simp only [evalOp, rMBP4, Option.bind_eq_bind, Option.bind_some, Region.cast]
      congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
      rw [readMemValue_real_eq_some, BlockState.readMem, hmem4]; rfl) fun s5 hm5 rMBV5 o5 => ?_
    have hmem5 := hm5.trans hmem4
    have rMAP5 := (o5 _ _ _ (by decide)).trans rMAP4
    have rMBP5 := (o5 _ _ _ (by decide)).trans rMBP4
    have rMAV5 := (o5 _ _ _ (by decide)).trans rMAV4
    -- 5. score_all_v
    refine step_assign (v := tScoreAllV) (by
      simp only [evalOp, rMAP5, Option.bind_eq_bind, Option.bind_some, Region.cast]
      congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
      rw [readMemValue_real_eq_some, BlockState.readMem, hmem5]
      exact congrArg some (inputs.scoreLoaded i j)) fun s6 hm6 rSAV6 o6 => ?_
    have hmem6 := hm6.trans hmem5
    have rMBP6 := (o6 _ _ _ (by decide)).trans rMBP5
    have rMAV6 := (o6 _ _ _ (by decide)).trans rMAV5
    have rMBV6 := (o6 _ _ _ (by decide)).trans rMBV5
    -- 6. score_blk_v
    refine step_assign (v := tScoreBlkV) (by
      simp only [evalOp, rMBP6, Option.bind_eq_bind, Option.bind_some, Region.cast]
      congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
      rw [readMemValue_real_eq_some]
      have hR : s6.readMem r.score (tMatBlkPtrs.data (i, j, PUnit.unit)) = score i (bIdx j) := by
        have hM : s6.readMem r.score (tMatBlkPtrs.data (i, j, PUnit.unit)) =
            s₀.readMem r.score (tMatBlkPtrs.data (i, j, PUnit.unit)) := by
          simp only [BlockState.readMem, hmem6]
        rw [hM]
        simpa [tMatBlkPtrs, bIdx, StreamingAccumulator.blockIndex] using inputs.scoreLoaded i (bIdx j)
      exact congrArg some hR)
      fun s7 hm7 rSBV7 o7 => ?_
    have hmem7 := hm7.trans hmem6
    have rMBP7 := (o7 _ _ _ (by decide)).trans rMBP6
    have rMAV7 := (o7 _ _ _ (by decide)).trans rMAV6
    have rMBV7 := (o7 _ _ _ (by decide)).trans rMBV6
    have rSAV7 := (o7 _ _ _ (by decide)).trans rSAV6
    -- 7. score_grad_block
    refine step_assign (v := tScoreGradBlk) (by
      simp only [evalOp, rMBP7, Option.bind_eq_bind, Option.bind_some, Region.cast]
      congr 1; congr 1; funext ⟨i, j, ⟨⟩⟩
      rw [readMemValue_real_eq_some]
      have hR : s7.readMem r.scoreGrad (tMatBlkPtrs.data (i, j, PUnit.unit)) = scoreGrad i (bIdx j) := by
        have hM : s7.readMem r.scoreGrad (tMatBlkPtrs.data (i, j, PUnit.unit)) =
            s₀.readMem r.scoreGrad (tMatBlkPtrs.data (i, j, PUnit.unit)) := by
          simp only [BlockState.readMem, hmem7]
        rw [hM]
        simpa [tMatBlkPtrs, bIdx, StreamingAccumulator.blockIndex] using inputs.scoreGradLoaded i (bIdx j)
      exact congrArg some hR)
      fun s8 hm8 rSGB8 o8 => ?_
    have hmem8 := hm8.trans hmem7
    have rMAV8 := (o8 _ _ _ (by decide)).trans rMAV7
    have rMBV8 := (o8 _ _ _ (by decide)).trans rMBV7
    have rSAV8 := (o8 _ _ _ (by decide)).trans rSAV7
    have rSBV8 := (o8 _ _ _ (by decide)).trans rSBV7
    -- 8. mask_all
    refine step_assign (v := tMaskAll) (by
      repeat unfold evalOp
      simp [Option.bind, rMAV8, Tile.cop, tMaskAllV, tMaskAll, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
      funext ⟨i, j, ⟨⟩⟩
      rw [gt_real_some_zero]; exact inputs.mask i j) fun s9 hm9 rMA9 o9 => ?_
    have hmem9 := hm9.trans hmem8
    have rMBV9 := (o9 _ _ _ (by decide)).trans rMBV8
    have rSAV9 := (o9 _ _ _ (by decide)).trans rSAV8
    have rSBV9 := (o9 _ _ _ (by decide)).trans rSBV8
    have rSGB9 := (o9 _ _ _ (by decide)).trans rSGB8
    -- 9. scores_all
    refine step_assign (v := tScoresAll) (by
      repeat unfold evalOp
      simp [Option.bind, rMA9, rSAV9, Tile.select, tMaskAll, tScoreAllV, tScoresAll, Tile.ofReal])
      fun s10 hm10 rSA10 o10 => ?_
    have hmem10 := hm10.trans hmem9
    have rMBV10 := (o10 _ _ _ (by decide)).trans rMBV9
    have rSBV10 := (o10 _ _ _ (by decide)).trans rSBV9
    have rSGB10 := (o10 _ _ _ (by decide)).trans rSGB9
    -- 10. mask_block
    refine step_assign (v := tMaskBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rMBV10, Tile.cop, tMaskBlkV, tMaskBlk, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
      funext ⟨i, j, ⟨⟩⟩
      rw [gt_real_some_zero]
      simpa [bIdx, StreamingAccumulator.blockIndex] using inputs.mask i (bIdx j))
      fun s11 hm11 rMB11 o11 => ?_
    have hmem11 := hm11.trans hmem10
    have rSBV11 := (o11 _ _ _ (by decide)).trans rSBV10
    have rSGB11 := (o11 _ _ _ (by decide)).trans rSGB10
    have rSA11 := (o11 _ _ _ (by decide)).trans rSA10
    -- 11. scores_block
    refine step_assign (v := tScoresBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rMB11, rSBV11, Tile.select, tMaskBlk, tScoreBlkV, tScoresBlk, Tile.ofReal])
      fun s12 hm12 rSB12 o12 => ?_
    have hKeep : ∀ {d sh n},
        n ≠ "mat_all_ptrs" → n ≠ "mat_block_ptrs" → n ≠ "mask_all_v" → n ≠ "mask_blk_v" →
        n ≠ "score_all_v" → n ≠ "score_blk_v" → n ≠ "score_grad_block" → n ≠ "mask_all" →
        n ≠ "scores_all" → n ≠ "mask_block" → n ≠ "scores_block" →
        s12.regs d sh n = s1.regs d sh n := by
      intro d sh n h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
      exact (o12 _ _ _ h11).trans ((o11 _ _ _ h10).trans ((o10 _ _ _ h9).trans
        ((o9 _ _ _ h8).trans ((o8 _ _ _ h7).trans ((o7 _ _ _ h6).trans
        ((o6 _ _ _ h5).trans ((o5 _ _ _ h4).trans ((o4 _ _ _ h3).trans
        ((o3 _ _ _ h2).trans (o2 _ _ _ h1))))))))))
    exact ⟨s12, stepStmts.nil, ⟨hm12.trans hmem11,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hQPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hKPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hVPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hQ,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hdO,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hLSE,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hKBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hVBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide)).trans hBase.hVAll,
      (o12 _ _ _ (by decide)).trans rSA11, rSB12⟩,
      (o12 _ _ _ (by decide)).trans rSGB11⟩
  obtain ⟨sMid, hsMid, hReady, hGrad⟩ := hMid
  obtain ⟨pre, hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩ :=
    bwd_grad_stage r.base visible score scoreGrad x block s₀ sMid hReady hGrad
  have hSplit : (scoreVariantKernel r x).body.take 37 =
      baseLoadStmts r.base x ++ midStmts ++ bwdGradStmts r.base x := by
    simp only [scoreVariantKernel, fa1BackwardAtomicDQScoreVariantKernel, baseLoadStmts, midStmts,
      bwdGradStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel, softcapKernel,
      fa1BackwardAtomicDQSoftcapKernel, ComputeKernel.toAlgKernel_mk,
      ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
      ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
      List.take, List.drop, List.cons_append, List.nil_append]
  exact ⟨pre, ⟨hSplit ▸ step_prefix_three hs1 hsMid hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩⟩

private theorem scoreVariant_drop37 {M D B N : Nat} (r : ScoreVariantRegions) (x : Tensors M D B N) :
    (scoreVariantKernel r x).body.drop 37 = standardTail r.base M D B := by
  simp only [scoreVariantKernel, fa1BackwardAtomicDQScoreVariantKernel, standardTail,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop]

private theorem scoreVariant_pure37 {M D B N : Nat} (r : ScoreVariantRegions) (x : Tensors M D B N) :
    ∀ st ∈ (scoreVariantKernel r x).body.take 37, ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [] := by
  intro st hmem tid s0
  simp only [scoreVariantKernel, fa1BackwardAtomicDQScoreVariantKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

/-- Concrete general score-variant FA-1 backward theorem (row 122, with full
concrete `dK`/`dV` owner readback and byte-for-byte peer preservation — no
`GridLaunchedAtomic`, `hNoOrdinaryWrite`, `hAtomicContrib`, or passed-through
`hDKBlock`/`hDVBlock`/`hPreserve`). -/
theorem scoreVariant_correct {M D B N : Nat} (r : ScoreVariantRegions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : ScoreVariantInputs r visible score scoreGrad x s)
    (apart : r.distinct)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.base.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (scoreVariantKernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (scoreVariantKernel r x) (tokenGrid N) s i,
      let bw := attentionBackwardRealScoreVariant visible score scoreGrad
        x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.base.dQ (rowOff a) + sched.atomicAddRealSum (r.base.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.base.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.base.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.base.dK addr = s.mem r.base.dK addr ∧
          (runs j).final.mem r.base.dV addr = s.mem r.base.dV addr) ∧
      (∀ i, ScoreVariantInputs r visible score scoreGrad x (runs i).final) := by
  have hOutDist : ([r.base.dQ, r.base.dK, r.base.dV] : List RegionName).Nodup := by
    simp [ScoreVariantRegions.distinct] at apart; grind
  have hCore := scoreVariant_kernel_correct_of_prefix (scoreVariantKernel r x) 37 r.base
    visible score scoreGrad x s (scoreVariant_drop37 r x) (scoreVariant_pure37 r x)
    (fun i => scoreVariant_prefix_snapshot r visible score scoreGrad x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨⟨inputs.base.q, inputs.base.k, inputs.base.v, inputs.base.dO, inputs.base.lse⟩,
        inputs.mask, inputs.scoreLoaded, inputs.scoreGradLoaded⟩)
    hOutDist zero
  refine ⟨hCore.1, fun runs => ?_⟩
  obtain ⟨hDQ, hDKV, hExt⟩ := hCore.2 runs
  refine ⟨hDQ, hDKV, fun i => ?_⟩
  have hOut : ∀ reg : RegionName, reg ∉ [r.base.dQ, r.base.dK, r.base.dV] → ∀ off : Nat,
      (runs i).final.readMem reg off = s.readMem reg off := by
    intro reg hnot off
    unfold BlockState.readMem
    rw [hExt i reg hnot off]
  have hNot : ∀ reg : RegionName,
      reg ∈ [r.base.q, r.base.k, r.base.v, r.base.dO, r.base.lse, r.mask, r.score, r.scoreGrad] →
      reg ∉ [r.base.dQ, r.base.dK, r.base.dV] := by
    intro reg hmem
    simp [ScoreVariantRegions.distinct] at apart
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem ⊢
    grind
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · intro a; rw [hOut r.base.q (hNot _ (by simp))]; exact inputs.base.q a
  · intro a; rw [hOut r.base.k (hNot _ (by simp))]; exact inputs.base.k a
  · intro a; rw [hOut r.base.v (hNot _ (by simp))]; exact inputs.base.v a
  · intro a; rw [hOut r.base.dO (hNot _ (by simp))]; exact inputs.base.dO a
  · intro a; rw [hOut r.base.lse (hNot _ (by simp))]; exact inputs.base.lse a
  · intro p q; rw [hOut r.mask (hNot _ (by simp))]; exact inputs.mask p q
  · intro p q; rw [hOut r.score (hNot _ (by simp))]; exact inputs.scoreLoaded p q
  · intro p q; rw [hOut r.scoreGrad (hNot _ (by simp))]; exact inputs.scoreGradLoaded p q

/-- Computed stateful atomic trace of a single program run of
`scoreVariantKernel` (row 122). -/
theorem scoreVariant_run_trace {M D B N : Nat} (r : ScoreVariantRegions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : ScoreVariantInputs r visible score scoreGrad x s)
    (run : Kernel.ProgramRun (scoreVariantKernel r x) (tokenGrid N) s i) :
    run.trace = scoreVariantEvents r.base visible score scoreGrad x i := by
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot (scoreVariantKernel r x) 37 r.base
    visible score scoreGrad x s i (scoreVariant_drop37 r x) (scoreVariant_pure37 r x)
    (scoreVariant_prefix_snapshot r visible score scoreGrad x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨⟨inputs.base.q, inputs.base.k, inputs.base.v, inputs.base.dO, inputs.base.lse⟩,
        inputs.mask, inputs.scoreLoaded, inputs.scoreGradLoaded⟩)
  exact congrArg Prod.fst (Option.some.inj (run.h_trace.symm.trans htr))

/-! ### Row 123: Concrete ALiBi backward theorem -/

private theorem alibi_prefix_snapshot
    {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val) (inputs : Inputs r x s₀) :
    ∃ pre, PreAtomicSnapshot (alibiKernel r qStart slope x) 36 r
      allVisible (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad x block s₀ pre := by
  obtain ⟨s1, hs1, hBase⟩ := base_load_stage r x s₀ block hPid inputs
  obtain ⟨s2, hs2, hRaw⟩ := raw_dot_stage r x s₀ s1 block inputs hBase
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tOffsQ : Tile .nat [M] := ⟨fun idx => qStart + idx.1.val⟩
  let tDeltaAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => (idx.2.1.val : ℝ) - ((qStart + idx.1.val : Nat) : ℝ))
  let tDistAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => (natAbsDiff (qStart + idx.1.val) idx.2.1.val : ℝ))
  let tScoresAll : Tile .real [M, B * N] :=
    ⟨fun idx => if allVisible idx.1 idx.2.1 then
      some (alibiScore qStart slope x.q x.k x.scale idx.1 idx.2.1) else none⟩
  let tDeltaBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => ((bIdx idx.2.1).val : ℝ) - ((qStart + idx.1.val : Nat) : ℝ))
  let tDistBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => (natAbsDiff (qStart + idx.1.val) (bIdx idx.2.1).val : ℝ))
  let tScoresBlk : Tile .real [M, B] :=
    ⟨fun idx => if allVisible idx.1 (bIdx idx.2.1) then
      some (alibiScore qStart slope x.q x.k x.scale idx.1 (bIdx idx.2.1)) else none⟩
  let midStmts := ((alibiKernel r qStart slope x).body.drop 20).take 7
  have hMid : ∃ sMid, stepStmts midStmts s2 = some sMid ∧
      ScoresReadySnapshot allVisible (alibiScore qStart slope x.q x.k x.scale) x block s₀ sMid := by
    simp only [midStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel, ComputeKernel.toAlgKernel_mk,
      ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
      ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
      List.drop, List.take]
    -- 1. offs_q
    refine step_assign (v := tOffsQ) (by
      repeat unfold evalOp
      simp [Option.bind, hRaw.base.hOffsM, NumericDType.add, Tile.bop, tOffsQ])
      fun s3 hm3 rOQ3 o3 => ?_
    have rON3 := (o3 _ _ _ (by decide)).trans hRaw.base.hOffsN
    have rOB3 := (o3 _ _ _ (by decide)).trans hRaw.base.hOffsB
    have rRA3 := (o3 _ _ _ (by decide)).trans hRaw.hRawAll
    have rRB3 := (o3 _ _ _ (by decide)).trans hRaw.hRawBlk
    -- 2. delta_all
    refine step_assign (v := tDeltaAll) (by
      repeat unfold evalOp
      simp [Option.bind, rON3, rOQ3, NumericDType.sub, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, tOffsQ, tDeltaAll, Tile.ofReal]) fun s4 hm4 rDA4 o4 => ?_
    have rOQ4 := (o4 _ _ _ (by decide)).trans rOQ3
    have rOB4 := (o4 _ _ _ (by decide)).trans rOB3
    have rRA4 := (o4 _ _ _ (by decide)).trans rRA3
    have rRB4 := (o4 _ _ _ (by decide)).trans rRB3
    -- 3. dist_all
    refine step_assign (v := tDistAll) (by
      repeat unfold evalOp
      simp [Option.bind, rDA4, NumericDType.sub, Tile.bop, tDeltaAll, tDistAll, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      exact congrArg some (real_max_delta_eq_natAbsDiff' qStart i.val j.val))
      fun s5 hm5 rDiA5 o5 => ?_
    have rOQ5 := (o5 _ _ _ (by decide)).trans rOQ4
    have rOB5 := (o5 _ _ _ (by decide)).trans rOB4
    have rRA5 := (o5 _ _ _ (by decide)).trans rRA4
    have rRB5 := (o5 _ _ _ (by decide)).trans rRB4
    -- 4. scores_all
    refine step_assign (v := tScoresAll) (by
      repeat unfold evalOp
      simp [Option.bind, rRA5, rDiA5, NumericDType.add, NumericDType.sub, NumericDType.mul,
        Tile.bop, tDistAll, tScoresAll, Tile.ofReal, allVisible]
      funext ⟨i, j, ⟨⟩⟩
      simp only [alibiScore, alibiBias]
      congr 1; ring) fun s6 hm6 rSA6 o6 => ?_
    have rOQ6 := (o6 _ _ _ (by decide)).trans rOQ5
    have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
    have rRB6 := (o6 _ _ _ (by decide)).trans rRB5
    -- 5. delta_block
    refine step_assign (v := tDeltaBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rOB6, rOQ6, NumericDType.sub, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, tOffsQ, tDeltaBlk, Tile.ofReal, bIdx,
        StreamingAccumulator.blockIndex]) fun s7 hm7 rDB7 o7 => ?_
    have rRB7 := (o7 _ _ _ (by decide)).trans rRB6
    have rSA7 := (o7 _ _ _ (by decide)).trans rSA6
    -- 6. dist_block
    refine step_assign (v := tDistBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rDB7, NumericDType.sub, Tile.bop, tDeltaBlk, tDistBlk, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      exact congrArg some (real_max_delta_eq_natAbsDiff' qStart i.val (bIdx j).val))
      fun s8 hm8 rDiB8 o8 => ?_
    have rRB8 := (o8 _ _ _ (by decide)).trans rRB7
    have rSA8 := (o8 _ _ _ (by decide)).trans rSA7
    -- 7. scores_block
    refine step_assign (v := tScoresBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rRB8, rDiB8, NumericDType.add, NumericDType.sub, NumericDType.mul,
        Tile.bop, tDistBlk, tScoresBlk, Tile.ofReal, allVisible]
      funext ⟨i, j, ⟨⟩⟩
      simp only [alibiScore, alibiBias]
      congr 1; ring) fun s9 hm9 rSB9 o9 => ?_
    have hKeep : ∀ {d sh n},
        n ≠ "offs_q" → n ≠ "delta_all" → n ≠ "dist_all" → n ≠ "scores_all" →
        n ≠ "delta_block" → n ≠ "dist_block" → n ≠ "scores_block" →
        s9.regs d sh n = s2.regs d sh n := by
      intro d sh n h1 h2 h3 h4 h5 h6 h7
      exact (o9 _ _ _ h7).trans ((o8 _ _ _ h6).trans ((o7 _ _ _ h5).trans
        ((o6 _ _ _ h4).trans ((o5 _ _ _ h3).trans ((o4 _ _ _ h2).trans (o3 _ _ _ h1))))))
    exact ⟨s9, stepStmts.nil, ⟨by rw [hm9, hm8, hm7, hm6, hm5, hm4, hm3, hRaw.base.hMem],
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hQPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hKPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hVPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hQ,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hdO,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hLSE,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hKBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hVBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hVAll,
      (o9 _ _ _ (by decide)).trans rSA8, rSB9⟩⟩
  obtain ⟨sMid, hsMid, hReady⟩ := hMid
  obtain ⟨pre, hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩ :=
    bwd_unit_stage r allVisible (alibiScore qStart slope x.q x.k x.scale) x block s₀ sMid hReady
  have hSplit : (alibiKernel r qStart slope x).body.take 36 =
      baseLoadStmts r x ++ rawDotStmts r x ++ midStmts ++ bwdUnitStmts r x := by
    simp only [alibiKernel, fa1BackwardAtomicDQAlibiKernel, baseLoadStmts, rawDotStmts, midStmts,
      bwdUnitStmts, ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take, List.drop,
      List.cons_append, List.nil_append]
  exact ⟨pre, ⟨hSplit ▸ step_prefix_four hs1 hs2 hsMid hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩⟩

private theorem alibi_drop36 {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) :
    (alibiKernel r qStart slope x).body.drop 36 = standardTail r M D B := by
  simp only [alibiKernel, fa1BackwardAtomicDQAlibiKernel, standardTail,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop]

private theorem alibi_pure36 {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) :
    ∀ st ∈ (alibiKernel r qStart slope x).body.take 36, ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [] := by
  intro st hmem tid s0
  simp only [alibiKernel, fa1BackwardAtomicDQAlibiKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

/-- Concrete ALiBi FA-1 backward theorem (row 123, with full concrete `dK`/`dV`
owner readback, byte-for-byte peer preservation, and input preservation). -/
theorem alibi_correct {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (alibiKernel r qStart slope x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (alibiKernel r qStart slope x) (tokenGrid N) s i,
      let bw := attentionBackwardRealAlibi qStart slope x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  have hOutDist : ([r.dQ, r.dK, r.dV] : List RegionName).Nodup := by
    simp [distinct] at apart; grind
  have hCore := scoreVariant_kernel_correct_of_prefix (alibiKernel r qStart slope x) 36 r
    allVisible (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad x s
    (alibi_drop36 r qStart slope x) (alibi_pure36 r qStart slope x)
    (fun i => alibi_prefix_snapshot r qStart slope x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
    hOutDist zero
  refine ⟨hCore.1, fun runs => ?_⟩
  obtain ⟨hDQ, hDKV, hExt⟩ := hCore.2 runs
  refine ⟨hDQ, hDKV, fun i => ?_⟩
  have hOut : ∀ reg : RegionName, reg ∉ [r.dQ, r.dK, r.dV] → ∀ off : Nat,
      (runs i).final.readMem reg off = s.readMem reg off := by
    intro reg hnot off; unfold BlockState.readMem; rw [hExt i reg hnot off]
  have hNot : ∀ reg : RegionName, reg ∈ [r.q, r.k, r.v, r.dO, r.lse] →
      reg ∉ [r.dQ, r.dK, r.dV] := by
    intro reg hmem
    simp [distinct] at apart
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem ⊢
    grind
  exact ⟨fun a => by rw [hOut r.q (hNot _ (by simp))]; exact inputs.q a,
    fun a => by rw [hOut r.k (hNot _ (by simp))]; exact inputs.k a,
    fun a => by rw [hOut r.v (hNot _ (by simp))]; exact inputs.v a,
    fun a => by rw [hOut r.dO (hNot _ (by simp))]; exact inputs.dO a,
    fun a => by rw [hOut r.lse (hNot _ (by simp))]; exact inputs.lse a⟩

/-- Computed stateful atomic trace of a single program run of `alibiKernel`
(row 123). -/
theorem alibi_run_trace {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : Inputs r x s)
    (run : Kernel.ProgramRun (alibiKernel r qStart slope x) (tokenGrid N) s i) :
    run.trace = scoreVariantEvents r allVisible
      (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad x i := by
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot (alibiKernel r qStart slope x) 36 r
    allVisible (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad x s i
    (alibi_drop36 r qStart slope x) (alibi_pure36 r qStart slope x)
    (alibi_prefix_snapshot r qStart slope x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
  exact congrArg Prod.fst (Option.some.inj (run.h_trace.symm.trans htr))

/-! ### Row 124: Concrete sliding-window backward theorem -/

private theorem slidingWindow_prefix_snapshot
    {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val) (inputs : Inputs r x s₀) :
    ∃ pre, PreAtomicSnapshot (slidingWindowKernel r qStart window x) 38 r
      (slidingVisible window qStart) (dotScore x.q x.k x.scale) unitScoreGrad x block s₀ pre := by
  obtain ⟨s1, hs1, hBase⟩ := base_load_stage r x s₀ block hPid inputs
  obtain ⟨s2, hs2, hRaw⟩ := raw_dot_stage r x s₀ s1 block inputs hBase
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tOffsQ : Tile .nat [M] := ⟨fun idx => qStart + idx.1.val⟩
  let tDeltaAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => (idx.2.1.val : ℝ) - ((qStart + idx.1.val : Nat) : ℝ))
  let tDistAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => (natAbsDiff (qStart + idx.1.val) idx.2.1.val : ℝ))
  let tMaskAll : Tile .bool [M, B * N] := ⟨fun idx => slidingVisible window qStart idx.1 idx.2.1⟩
  let tScoresAll : Tile .real [M, B * N] :=
    ⟨fun idx => if slidingVisible window qStart idx.1 idx.2.1 then
      some (dotScore x.q x.k x.scale idx.1 idx.2.1) else none⟩
  let tDeltaBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => ((bIdx idx.2.1).val : ℝ) - ((qStart + idx.1.val : Nat) : ℝ))
  let tDistBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => (natAbsDiff (qStart + idx.1.val) (bIdx idx.2.1).val : ℝ))
  let tMaskBlk : Tile .bool [M, B] := ⟨fun idx => slidingVisible window qStart idx.1 (bIdx idx.2.1)⟩
  let tScoresBlk : Tile .real [M, B] :=
    ⟨fun idx => if slidingVisible window qStart idx.1 (bIdx idx.2.1) then
      some (dotScore x.q x.k x.scale idx.1 (bIdx idx.2.1)) else none⟩
  let midStmts := ((slidingWindowKernel r qStart window x).body.drop 20).take 9
  have hMid : ∃ sMid, stepStmts midStmts s2 = some sMid ∧
      ScoresReadySnapshot (slidingVisible window qStart) (dotScore x.q x.k x.scale) x block s₀ sMid := by
    simp only [midStmts, slidingWindowKernel, fa1BackwardAtomicDQSlidingWindowKernel,
      ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop, List.take]
    -- 1. offs_q
    refine step_assign (v := tOffsQ) (by
      repeat unfold evalOp
      simp [Option.bind, hRaw.base.hOffsM, NumericDType.add, Tile.bop, tOffsQ])
      fun s3 hm3 rOQ3 o3 => ?_
    have rON3 := (o3 _ _ _ (by decide)).trans hRaw.base.hOffsN
    have rOB3 := (o3 _ _ _ (by decide)).trans hRaw.base.hOffsB
    have rRA3 := (o3 _ _ _ (by decide)).trans hRaw.hRawAll
    have rRB3 := (o3 _ _ _ (by decide)).trans hRaw.hRawBlk
    -- 2. delta_all
    refine step_assign (v := tDeltaAll) (by
      repeat unfold evalOp
      simp [Option.bind, rON3, rOQ3, NumericDType.sub, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, tOffsQ, tDeltaAll, Tile.ofReal]) fun s4 hm4 rDA4 o4 => ?_
    have rOQ4 := (o4 _ _ _ (by decide)).trans rOQ3
    have rOB4 := (o4 _ _ _ (by decide)).trans rOB3
    have rRA4 := (o4 _ _ _ (by decide)).trans rRA3
    have rRB4 := (o4 _ _ _ (by decide)).trans rRB3
    -- 3. dist_all
    refine step_assign (v := tDistAll) (by
      repeat unfold evalOp
      simp [Option.bind, rDA4, NumericDType.sub, Tile.bop, tDeltaAll, tDistAll, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      exact congrArg some (real_max_delta_eq_natAbsDiff' qStart i.val j.val))
      fun s5 hm5 rDiA5 o5 => ?_
    have rOQ5 := (o5 _ _ _ (by decide)).trans rOQ4
    have rOB5 := (o5 _ _ _ (by decide)).trans rOB4
    have rRA5 := (o5 _ _ _ (by decide)).trans rRA4
    have rRB5 := (o5 _ _ _ (by decide)).trans rRB4
    -- 4. mask_all
    refine step_assign (v := tMaskAll) (by
      repeat unfold evalOp
      simp [Option.bind, rDiA5, Tile.cop, tDistAll, tMaskAll, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
      funext ⟨i, j, ⟨⟩⟩
      exact withBot_natAbsDiff_lt_window (natAbsDiff (qStart + i.val) j.val) window)
      fun s6 hm6 rMA6 o6 => ?_
    have rOQ6 := (o6 _ _ _ (by decide)).trans rOQ5
    have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
    have rRA6 := (o6 _ _ _ (by decide)).trans rRA5
    have rRB6 := (o6 _ _ _ (by decide)).trans rRB5
    -- 5. scores_all
    refine step_assign (v := tScoresAll) (by
      repeat unfold evalOp
      simp [Option.bind, rMA6, rRA6, Tile.select, tMaskAll, tScoresAll, Tile.ofReal])
      fun s7 hm7 rSA7 o7 => ?_
    have rOQ7 := (o7 _ _ _ (by decide)).trans rOQ6
    have rOB7 := (o7 _ _ _ (by decide)).trans rOB6
    have rRB7 := (o7 _ _ _ (by decide)).trans rRB6
    -- 6. delta_block
    refine step_assign (v := tDeltaBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rOB7, rOQ7, NumericDType.sub, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, tOffsQ, tDeltaBlk, Tile.ofReal, bIdx,
        StreamingAccumulator.blockIndex]) fun s8 hm8 rDB8 o8 => ?_
    have rRB8 := (o8 _ _ _ (by decide)).trans rRB7
    have rSA8 := (o8 _ _ _ (by decide)).trans rSA7
    -- 7. dist_block
    refine step_assign (v := tDistBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rDB8, NumericDType.sub, Tile.bop, tDeltaBlk, tDistBlk, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      exact congrArg some (real_max_delta_eq_natAbsDiff' qStart i.val (bIdx j).val))
      fun s9 hm9 rDiB9 o9 => ?_
    have rRB9 := (o9 _ _ _ (by decide)).trans rRB8
    have rSA9 := (o9 _ _ _ (by decide)).trans rSA8
    -- 8. mask_block
    refine step_assign (v := tMaskBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rDiB9, Tile.cop, tDistBlk, tMaskBlk, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
      funext ⟨i, j, ⟨⟩⟩
      exact withBot_natAbsDiff_lt_window (natAbsDiff (qStart + i.val) (bIdx j).val) window)
      fun s10 hm10 rMB10 o10 => ?_
    have rRB10 := (o10 _ _ _ (by decide)).trans rRB9
    have rSA10 := (o10 _ _ _ (by decide)).trans rSA9
    -- 9. scores_block
    refine step_assign (v := tScoresBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rMB10, rRB10, Tile.select, tMaskBlk, tScoresBlk, Tile.ofReal, bIdx])
      fun s11 hm11 rSB11 o11 => ?_
    have hKeep : ∀ {d sh n},
        n ≠ "offs_q" → n ≠ "delta_all" → n ≠ "dist_all" → n ≠ "mask_all" → n ≠ "scores_all" →
        n ≠ "delta_block" → n ≠ "dist_block" → n ≠ "mask_block" → n ≠ "scores_block" →
        s11.regs d sh n = s2.regs d sh n := by
      intro d sh n h1 h2 h3 h4 h5 h6 h7 h8 h9
      exact (o11 _ _ _ h9).trans ((o10 _ _ _ h8).trans ((o9 _ _ _ h7).trans
        ((o8 _ _ _ h6).trans ((o7 _ _ _ h5).trans ((o6 _ _ _ h4).trans
        ((o5 _ _ _ h3).trans ((o4 _ _ _ h2).trans (o3 _ _ _ h1))))))))
    exact ⟨s11, stepStmts.nil, ⟨by rw [hm11, hm10, hm9, hm8, hm7, hm6, hm5, hm4, hm3, hRaw.base.hMem],
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hQPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hKPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hVPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hQ,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hdO,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hLSE,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hKBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hVBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide)).trans hRaw.base.hVAll,
      (o11 _ _ _ (by decide)).trans rSA10, rSB11⟩⟩
  obtain ⟨sMid, hsMid, hReady⟩ := hMid
  obtain ⟨pre, hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩ :=
    bwd_unit_stage r (slidingVisible window qStart) (dotScore x.q x.k x.scale) x block s₀ sMid hReady
  have hSplit : (slidingWindowKernel r qStart window x).body.take 38 =
      baseLoadStmts r x ++ rawDotStmts r x ++ midStmts ++ bwdUnitStmts r x := by
    simp only [slidingWindowKernel, fa1BackwardAtomicDQSlidingWindowKernel, baseLoadStmts,
      rawDotStmts, midStmts, bwdUnitStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel,
      ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take, List.drop,
      List.cons_append, List.nil_append]
  exact ⟨pre, ⟨hSplit ▸ step_prefix_four hs1 hs2 hsMid hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩⟩

private theorem slidingWindow_drop38 {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) :
    (slidingWindowKernel r qStart window x).body.drop 38 = standardTail r M D B := by
  simp only [slidingWindowKernel, fa1BackwardAtomicDQSlidingWindowKernel, standardTail,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop]

private theorem slidingWindow_pure38 {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) :
    ∀ st ∈ (slidingWindowKernel r qStart window x).body.take 38,
      ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [] := by
  intro st hmem tid s0
  simp only [slidingWindowKernel, fa1BackwardAtomicDQSlidingWindowKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

/-- Concrete sliding-window FA-1 backward theorem (row 124, with full concrete
`dK`/`dV` owner readback, byte-for-byte peer preservation, and input
preservation). -/
theorem slidingWindow_correct {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (slidingWindowKernel r qStart window x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (slidingWindowKernel r qStart window x) (tokenGrid N) s i,
      let bw := attentionBackwardRealSlidingWindow qStart window x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  have hOutDist : ([r.dQ, r.dK, r.dV] : List RegionName).Nodup := by
    simp [distinct] at apart; grind
  have hCore := scoreVariant_kernel_correct_of_prefix (slidingWindowKernel r qStart window x) 38 r
    (slidingVisible window qStart) (dotScore x.q x.k x.scale) unitScoreGrad x s
    (slidingWindow_drop38 r qStart window x) (slidingWindow_pure38 r qStart window x)
    (fun i => slidingWindow_prefix_snapshot r qStart window x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
    hOutDist zero
  refine ⟨hCore.1, fun runs => ?_⟩
  obtain ⟨hDQ, hDKV, hExt⟩ := hCore.2 runs
  refine ⟨hDQ, hDKV, fun i => ?_⟩
  have hOut : ∀ reg : RegionName, reg ∉ [r.dQ, r.dK, r.dV] → ∀ off : Nat,
      (runs i).final.readMem reg off = s.readMem reg off := by
    intro reg hnot off; unfold BlockState.readMem; rw [hExt i reg hnot off]
  have hNot : ∀ reg : RegionName, reg ∈ [r.q, r.k, r.v, r.dO, r.lse] →
      reg ∉ [r.dQ, r.dK, r.dV] := by
    intro reg hmem
    simp [distinct] at apart
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem ⊢
    grind
  exact ⟨fun a => by rw [hOut r.q (hNot _ (by simp))]; exact inputs.q a,
    fun a => by rw [hOut r.k (hNot _ (by simp))]; exact inputs.k a,
    fun a => by rw [hOut r.v (hNot _ (by simp))]; exact inputs.v a,
    fun a => by rw [hOut r.dO (hNot _ (by simp))]; exact inputs.dO a,
    fun a => by rw [hOut r.lse (hNot _ (by simp))]; exact inputs.lse a⟩

/-- Computed stateful atomic trace of a single program run of
`slidingWindowKernel` (row 124). -/
theorem slidingWindow_run_trace {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : Inputs r x s)
    (run : Kernel.ProgramRun (slidingWindowKernel r qStart window x) (tokenGrid N) s i) :
    run.trace = scoreVariantEvents r (slidingVisible window qStart)
      (dotScore x.q x.k x.scale) unitScoreGrad x i := by
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot (slidingWindowKernel r qStart window x) 38 r
    (slidingVisible window qStart) (dotScore x.q x.k x.scale) unitScoreGrad x s i
    (slidingWindow_drop38 r qStart window x) (slidingWindow_pure38 r qStart window x)
    (slidingWindow_prefix_snapshot r qStart window x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
  exact congrArg Prod.fst (Option.some.inj (run.h_trace.symm.trans htr))

/-! ### Row 125: Concrete softcap backward theorem -/

private theorem softcap_prefix_snapshot
    {M D B N : Nat} (r : Regions) (softcap : ℝ)
    (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val) (inputs : Inputs r x s₀) :
    ∃ pre, PreAtomicSnapshot (softcapKernel r softcap x) 34 r
      allVisible (softcapDotScore softcap x.q x.k x.scale)
      (softcapScoreGrad softcap x.q x.k x.scale) x block s₀ pre := by
  obtain ⟨s1, hs1, hBase⟩ := base_load_stage r x s₀ block hPid inputs
  obtain ⟨s2, hs2, hRaw⟩ := raw_dot_stage r x s₀ s1 block inputs hBase
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tScoresAll : Tile .real [M, B * N] :=
    ⟨fun idx => if allVisible idx.1 idx.2.1 then
      some (softcapDotScore softcap x.q x.k x.scale idx.1 idx.2.1) else none⟩
  let tTBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => Real.tanh (dotScore x.q x.k x.scale idx.1 (bIdx idx.2.1) / softcap))
  let tScoresBlk : Tile .real [M, B] :=
    ⟨fun idx => if allVisible idx.1 (bIdx idx.2.1) then
      some (softcapDotScore softcap x.q x.k x.scale idx.1 (bIdx idx.2.1)) else none⟩
  let tGradBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => softcapScoreGrad softcap x.q x.k x.scale idx.1 (bIdx idx.2.1))
  let midStmts := ((softcapKernel r softcap x).body.drop 20).take 4
  have hMid : ∃ sMid, stepStmts midStmts s2 = some sMid ∧
      ScoresReadySnapshot allVisible (softcapDotScore softcap x.q x.k x.scale) x block s₀ sMid ∧
      sMid.regs .real [M, B] "score_grad_block" = some tGradBlk := by
    simp only [midStmts, softcapKernel, fa1BackwardAtomicDQSoftcapKernel, ComputeKernel.toAlgKernel_mk,
      ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
      ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
      List.drop, List.take]
    -- 1. scores_all
    refine step_assign (v := tScoresAll) (by
      repeat unfold evalOp
      simp [Option.bind, hRaw.hRawAll, NumericDType.mul, NumericDType.div, Tile.bop, Tile.uop,
        tScoresAll, Tile.ofReal, allVisible, softcapDotScore, softcapScore, WithBot.realTanh,
        WithBot.realDiv]) fun s3 hm3 rSA3 o3 => ?_
    have rRB3 := (o3 _ _ _ (by decide)).trans hRaw.hRawBlk
    -- 2. t_block
    refine step_assign (v := tTBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rRB3, NumericDType.div, Tile.bop, Tile.uop, tTBlk, Tile.ofReal,
        WithBot.realTanh, WithBot.realDiv, bIdx]) fun s4 hm4 rTB4 o4 => ?_
    have rSA4 := (o4 _ _ _ (by decide)).trans rSA3
    -- 3. scores_block
    refine step_assign (v := tScoresBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rTB4, NumericDType.mul, Tile.bop, tTBlk, tScoresBlk, Tile.ofReal,
        allVisible, softcapDotScore, softcapScore]) fun s5 hm5 rSB5 o5 => ?_
    have rTB5 := (o5 _ _ _ (by decide)).trans rTB4
    have rSA5 := (o5 _ _ _ (by decide)).trans rSA4
    -- 4. score_grad_block
    refine step_assign (v := tGradBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rTB5, NumericDType.sub, NumericDType.mul, Tile.bop, tTBlk, tGradBlk,
        Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      simp only [softcapScoreGrad]
      congr 1; ring) fun s6 hm6 rG6 o6 => ?_
    have hKeep : ∀ {d sh n},
        n ≠ "scores_all" → n ≠ "t_block" → n ≠ "scores_block" → n ≠ "score_grad_block" →
        s6.regs d sh n = s2.regs d sh n := by
      intro d sh n h1 h2 h3 h4
      exact (o6 _ _ _ h4).trans ((o5 _ _ _ h3).trans ((o4 _ _ _ h2).trans (o3 _ _ _ h1)))
    exact ⟨s6, stepStmts.nil, ⟨by rw [hm6, hm5, hm4, hm3, hRaw.base.hMem],
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hQPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hKPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hVPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hQ,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hdO,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hLSE,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hKBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hVBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide)).trans hRaw.base.hVAll,
      (o6 _ _ _ (by decide)).trans rSA5, (o6 _ _ _ (by decide)).trans rSB5⟩, rG6⟩
  obtain ⟨sMid, hsMid, hReady, hGrad⟩ := hMid
  obtain ⟨pre, hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩ :=
    bwd_grad_stage r allVisible (softcapDotScore softcap x.q x.k x.scale)
      (softcapScoreGrad softcap x.q x.k x.scale) x block s₀ sMid hReady hGrad
  have hSplit : (softcapKernel r softcap x).body.take 34 =
      baseLoadStmts r x ++ rawDotStmts r x ++ midStmts ++ bwdGradStmts r x := by
    simp only [softcapKernel, fa1BackwardAtomicDQSoftcapKernel, baseLoadStmts, rawDotStmts,
      midStmts, bwdGradStmts, alibiKernel, fa1BackwardAtomicDQAlibiKernel,
      ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take, List.drop,
      List.cons_append, List.nil_append]
  exact ⟨pre, ⟨hSplit ▸ step_prefix_four hs1 hs2 hsMid hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩⟩

private theorem softcap_drop34 {M D B N : Nat} (r : Regions) (softcap : ℝ) (x : Tensors M D B N) :
    (softcapKernel r softcap x).body.drop 34 = standardTail r M D B := by
  simp only [softcapKernel, fa1BackwardAtomicDQSoftcapKernel, standardTail,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop]

private theorem softcap_pure34 {M D B N : Nat} (r : Regions) (softcap : ℝ) (x : Tensors M D B N) :
    ∀ st ∈ (softcapKernel r softcap x).body.take 34,
      ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [] := by
  intro st hmem tid s0
  simp only [softcapKernel, fa1BackwardAtomicDQSoftcapKernel, ComputeKernel.toAlgKernel_mk,
    ComputeStmt.listToAlgorithm?_nil, ComputeStmt.listToAlgorithm?_cons_assign_alg,
    ComputeStmt.listToAlgorithm?_cons_store_alg, ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg,
    List.take, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl <;> rfl

/-- Concrete softcap FA-1 backward theorem (row 125, with full concrete
`dK`/`dV` owner readback, byte-for-byte peer preservation, and input
preservation). -/
theorem softcap_correct {M D B N : Nat} (r : Regions) (softcap : ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (softcapKernel r softcap x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (softcapKernel r softcap x) (tokenGrid N) s i,
      let bw := attentionBackwardRealSoftcap softcap x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  have hOutDist : ([r.dQ, r.dK, r.dV] : List RegionName).Nodup := by
    simp [distinct] at apart; grind
  have hCore := scoreVariant_kernel_correct_of_prefix (softcapKernel r softcap x) 34 r
    allVisible (softcapDotScore softcap x.q x.k x.scale)
    (softcapScoreGrad softcap x.q x.k x.scale) x s
    (softcap_drop34 r softcap x) (softcap_pure34 r softcap x)
    (fun i => softcap_prefix_snapshot r softcap x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
    hOutDist zero
  refine ⟨hCore.1, fun runs => ?_⟩
  obtain ⟨hDQ, hDKV, hExt⟩ := hCore.2 runs
  refine ⟨hDQ, hDKV, fun i => ?_⟩
  have hOut : ∀ reg : RegionName, reg ∉ [r.dQ, r.dK, r.dV] → ∀ off : Nat,
      (runs i).final.readMem reg off = s.readMem reg off := by
    intro reg hnot off; unfold BlockState.readMem; rw [hExt i reg hnot off]
  have hNot : ∀ reg : RegionName, reg ∈ [r.q, r.k, r.v, r.dO, r.lse] →
      reg ∉ [r.dQ, r.dK, r.dV] := by
    intro reg hmem
    simp [distinct] at apart
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem ⊢
    grind
  exact ⟨fun a => by rw [hOut r.q (hNot _ (by simp))]; exact inputs.q a,
    fun a => by rw [hOut r.k (hNot _ (by simp))]; exact inputs.k a,
    fun a => by rw [hOut r.v (hNot _ (by simp))]; exact inputs.v a,
    fun a => by rw [hOut r.dO (hNot _ (by simp))]; exact inputs.dO a,
    fun a => by rw [hOut r.lse (hNot _ (by simp))]; exact inputs.lse a⟩

/-- Computed stateful atomic trace of a single program run of `softcapKernel`
(row 125). -/
theorem softcap_run_trace {M D B N : Nat} (r : Regions) (softcap : ℝ)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : Inputs r x s)
    (run : Kernel.ProgramRun (softcapKernel r softcap x) (tokenGrid N) s i) :
    run.trace = scoreVariantEvents r allVisible
      (softcapDotScore softcap x.q x.k x.scale)
      (softcapScoreGrad softcap x.q x.k x.scale) x i := by
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot (softcapKernel r softcap x) 34 r
    allVisible (softcapDotScore softcap x.q x.k x.scale)
    (softcapScoreGrad softcap x.q x.k x.scale) x s i
    (softcap_drop34 r softcap x) (softcap_pure34 r softcap x)
    (softcap_prefix_snapshot r softcap x (s.withGridIndex i)
      (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
  exact congrArg Prod.fst (Option.some.inj (run.h_trace.symm.trans htr))

/-! ### Row 126: Concrete combined ALiBi + sliding-window + softcap backward theorem -/

private theorem alibiSlidingSoftcap_prefix_snapshot
    {M D B N : Nat} (r : Regions) (qStart window : Nat) (slope softcap : ℝ)
    (x : Tensors M D B N) (s₀ : BlockState) (block : Fin N)
    (hPid : s₀.pids 0 = block.val) (inputs : Inputs r x s₀) :
    let baseScore := alibiScore qStart slope x.q x.k x.scale
    ∃ pre, PreAtomicSnapshot (alibiSlidingSoftcapKernel r qStart window slope softcap x) 45 r
      (slidingVisible window qStart)
      (fun i j => softcapScore softcap (baseScore i j))
      (softcapScoreGradOf softcap baseScore) x block s₀ pre := by
  intro baseScore
  obtain ⟨s1, hs1, hBase⟩ := base_load_stage r x s₀ block hPid inputs
  obtain ⟨s2, hs2, hRaw⟩ := raw_dot_stage r x s₀ s1 block inputs hBase
  let bIdx (jL : Fin B) : Fin (B * N) := StreamingAccumulator.blockIndex B N block.val block.isLt jL
  let tOffsQ : Tile .nat [M] := ⟨fun idx => qStart + idx.1.val⟩
  let tDeltaAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => (idx.2.1.val : ℝ) - ((qStart + idx.1.val : Nat) : ℝ))
  let tDistAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => (natAbsDiff (qStart + idx.1.val) idx.2.1.val : ℝ))
  let tBiasedAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => baseScore idx.1 idx.2.1)
  let tCappedAll : Tile .real [M, B * N] :=
    Tile.ofReal (fun idx => softcapScore softcap (baseScore idx.1 idx.2.1))
  let tMaskAll : Tile .bool [M, B * N] := ⟨fun idx => slidingVisible window qStart idx.1 idx.2.1⟩
  let tScoresAll : Tile .real [M, B * N] :=
    ⟨fun idx => if slidingVisible window qStart idx.1 idx.2.1 then
      some (softcapScore softcap (baseScore idx.1 idx.2.1)) else none⟩
  let tDeltaBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => ((bIdx idx.2.1).val : ℝ) - ((qStart + idx.1.val : Nat) : ℝ))
  let tDistBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => (natAbsDiff (qStart + idx.1.val) (bIdx idx.2.1).val : ℝ))
  let tBiasedBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => baseScore idx.1 (bIdx idx.2.1))
  let tTBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => Real.tanh (baseScore idx.1 (bIdx idx.2.1) / softcap))
  let tCappedBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => softcapScore softcap (baseScore idx.1 (bIdx idx.2.1)))
  let tMaskBlk : Tile .bool [M, B] := ⟨fun idx => slidingVisible window qStart idx.1 (bIdx idx.2.1)⟩
  let tScoresBlk : Tile .real [M, B] :=
    ⟨fun idx => if slidingVisible window qStart idx.1 (bIdx idx.2.1) then
      some (softcapScore softcap (baseScore idx.1 (bIdx idx.2.1))) else none⟩
  let tGradBlk : Tile .real [M, B] :=
    Tile.ofReal (fun idx => softcapScoreGradOf softcap baseScore idx.1 (bIdx idx.2.1))
  let midStmts := ((alibiSlidingSoftcapKernel r qStart window slope softcap x).body.drop 20).take 15
  have hMid : ∃ sMid, stepStmts midStmts s2 = some sMid ∧
      ScoresReadySnapshot (slidingVisible window qStart)
        (fun i j => softcapScore softcap (baseScore i j)) x block s₀ sMid ∧
      sMid.regs .real [M, B] "score_grad_block" = some tGradBlk := by
    simp only [midStmts, alibiSlidingSoftcapKernel, fa1BackwardAtomicDQAlibiSlidingSoftcapKernel,
      ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop, List.take]
    -- 1. offs_q
    refine step_assign (v := tOffsQ) (by
      repeat unfold evalOp
      simp [Option.bind, hRaw.base.hOffsM, NumericDType.add, Tile.bop, tOffsQ])
      fun s3 hm3 rOQ3 o3 => ?_
    have rON3 := (o3 _ _ _ (by decide)).trans hRaw.base.hOffsN
    have rOB3 := (o3 _ _ _ (by decide)).trans hRaw.base.hOffsB
    have rRA3 := (o3 _ _ _ (by decide)).trans hRaw.hRawAll
    have rRB3 := (o3 _ _ _ (by decide)).trans hRaw.hRawBlk
    -- 2. delta_all
    refine step_assign (v := tDeltaAll) (by
      repeat unfold evalOp
      simp [Option.bind, rON3, rOQ3, NumericDType.sub, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, tOffsQ, tDeltaAll, Tile.ofReal]) fun s4 hm4 rDA4 o4 => ?_
    have rOQ4 := (o4 _ _ _ (by decide)).trans rOQ3
    have rOB4 := (o4 _ _ _ (by decide)).trans rOB3
    have rRA4 := (o4 _ _ _ (by decide)).trans rRA3
    have rRB4 := (o4 _ _ _ (by decide)).trans rRB3
    -- 3. dist_all
    refine step_assign (v := tDistAll) (by
      repeat unfold evalOp
      simp [Option.bind, rDA4, NumericDType.sub, Tile.bop, tDeltaAll, tDistAll, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      exact congrArg some (real_max_delta_eq_natAbsDiff' qStart i.val j.val))
      fun s5 hm5 rDiA5 o5 => ?_
    have rOQ5 := (o5 _ _ _ (by decide)).trans rOQ4
    have rOB5 := (o5 _ _ _ (by decide)).trans rOB4
    have rRA5 := (o5 _ _ _ (by decide)).trans rRA4
    have rRB5 := (o5 _ _ _ (by decide)).trans rRB4
    -- 4. biased_all
    refine step_assign (v := tBiasedAll) (by
      repeat unfold evalOp
      simp [Option.bind, rRA5, rDiA5, NumericDType.add, NumericDType.sub, NumericDType.mul,
        Tile.bop, tDistAll, tBiasedAll, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      simp only [baseScore, alibiScore, alibiBias]
      congr 1; ring) fun s6 hm6 rBA6 o6 => ?_
    have rOQ6 := (o6 _ _ _ (by decide)).trans rOQ5
    have rOB6 := (o6 _ _ _ (by decide)).trans rOB5
    have rRB6 := (o6 _ _ _ (by decide)).trans rRB5
    have rDiA6 := (o6 _ _ _ (by decide)).trans rDiA5
    -- 5. capped_all
    refine step_assign (v := tCappedAll) (by
      repeat unfold evalOp
      simp [Option.bind, rBA6, NumericDType.mul, NumericDType.div, Tile.bop, Tile.uop,
        tBiasedAll, tCappedAll, Tile.ofReal, softcapScore, WithBot.realTanh, WithBot.realDiv])
      fun s7 hm7 rCA7 o7 => ?_
    have rOQ7 := (o7 _ _ _ (by decide)).trans rOQ6
    have rOB7 := (o7 _ _ _ (by decide)).trans rOB6
    have rRB7 := (o7 _ _ _ (by decide)).trans rRB6
    have rDiA7 := (o7 _ _ _ (by decide)).trans rDiA6
    -- 6. mask_all
    refine step_assign (v := tMaskAll) (by
      repeat unfold evalOp
      simp [Option.bind, rDiA7, Tile.cop, tDistAll, tMaskAll, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
      funext ⟨i, j, ⟨⟩⟩
      exact withBot_natAbsDiff_lt_window (natAbsDiff (qStart + i.val) j.val) window)
      fun s8 hm8 rMA8 o8 => ?_
    have rOQ8 := (o8 _ _ _ (by decide)).trans rOQ7
    have rOB8 := (o8 _ _ _ (by decide)).trans rOB7
    have rRB8 := (o8 _ _ _ (by decide)).trans rRB7
    have rCA8 := (o8 _ _ _ (by decide)).trans rCA7
    -- 7. scores_all
    refine step_assign (v := tScoresAll) (by
      repeat unfold evalOp
      simp [Option.bind, rMA8, rCA8, Tile.select, tMaskAll, tCappedAll, tScoresAll, Tile.ofReal])
      fun s9 hm9 rSA9 o9 => ?_
    have rOQ9 := (o9 _ _ _ (by decide)).trans rOQ8
    have rOB9 := (o9 _ _ _ (by decide)).trans rOB8
    have rRB9 := (o9 _ _ _ (by decide)).trans rRB8
    -- 8. delta_block
    refine step_assign (v := tDeltaBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rOB9, rOQ9, NumericDType.sub, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, tOffsQ, tDeltaBlk, Tile.ofReal, bIdx,
        StreamingAccumulator.blockIndex]) fun s10 hm10 rDB10 o10 => ?_
    have rRB10 := (o10 _ _ _ (by decide)).trans rRB9
    have rSA10 := (o10 _ _ _ (by decide)).trans rSA9
    -- 9. dist_block
    refine step_assign (v := tDistBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rDB10, NumericDType.sub, Tile.bop, tDeltaBlk, tDistBlk, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      exact congrArg some (real_max_delta_eq_natAbsDiff' qStart i.val (bIdx j).val))
      fun s11 hm11 rDiB11 o11 => ?_
    have rRB11 := (o11 _ _ _ (by decide)).trans rRB10
    have rSA11 := (o11 _ _ _ (by decide)).trans rSA10
    -- 10. biased_block
    refine step_assign (v := tBiasedBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rRB11, rDiB11, NumericDType.add, NumericDType.sub, NumericDType.mul,
        Tile.bop, tDistBlk, tBiasedBlk, Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      simp only [baseScore, alibiScore, alibiBias]
      congr 1; ring) fun s12 hm12 rBB12 o12 => ?_
    have rDiB12 := (o12 _ _ _ (by decide)).trans rDiB11
    have rSA12 := (o12 _ _ _ (by decide)).trans rSA11
    -- 11. t_block
    refine step_assign (v := tTBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rBB12, NumericDType.div, Tile.bop, Tile.uop, tBiasedBlk, tTBlk,
        Tile.ofReal, WithBot.realTanh, WithBot.realDiv]) fun s13 hm13 rTB13 o13 => ?_
    have rDiB13 := (o13 _ _ _ (by decide)).trans rDiB12
    have rSA13 := (o13 _ _ _ (by decide)).trans rSA12
    -- 12. capped_block
    refine step_assign (v := tCappedBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rTB13, NumericDType.mul, Tile.bop, tTBlk, tCappedBlk, Tile.ofReal,
        softcapScore]) fun s14 hm14 rCB14 o14 => ?_
    have rDiB14 := (o14 _ _ _ (by decide)).trans rDiB13
    have rTB14 := (o14 _ _ _ (by decide)).trans rTB13
    have rSA14 := (o14 _ _ _ (by decide)).trans rSA13
    -- 13. mask_block
    refine step_assign (v := tMaskBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rDiB14, Tile.cop, tDistBlk, tMaskBlk, Tile.ofReal, -Tile.scalar_eta, Tile.scalar]
      funext ⟨i, j, ⟨⟩⟩
      exact withBot_natAbsDiff_lt_window (natAbsDiff (qStart + i.val) (bIdx j).val) window)
      fun s15 hm15 rMB15 o15 => ?_
    have rCB15 := (o15 _ _ _ (by decide)).trans rCB14
    have rTB15 := (o15 _ _ _ (by decide)).trans rTB14
    have rSA15 := (o15 _ _ _ (by decide)).trans rSA14
    -- 14. scores_block
    refine step_assign (v := tScoresBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rMB15, rCB15, Tile.select, tMaskBlk, tCappedBlk, tScoresBlk, Tile.ofReal])
      fun s16 hm16 rSB16 o16 => ?_
    have rTB16 := (o16 _ _ _ (by decide)).trans rTB15
    have rSA16 := (o16 _ _ _ (by decide)).trans rSA15
    -- 15. score_grad_block
    refine step_assign (v := tGradBlk) (by
      repeat unfold evalOp
      simp [Option.bind, rTB16, NumericDType.sub, NumericDType.mul, Tile.bop, tTBlk, tGradBlk,
        Tile.ofReal]
      funext ⟨i, j, ⟨⟩⟩
      simp only [softcapScoreGradOf]
      congr 1; ring) fun s17 hm17 rG17 o17 => ?_
    have hKeep : ∀ {d sh n},
        n ≠ "offs_q" → n ≠ "delta_all" → n ≠ "dist_all" → n ≠ "biased_all" →
        n ≠ "capped_all" → n ≠ "mask_all" → n ≠ "scores_all" → n ≠ "delta_block" →
        n ≠ "dist_block" → n ≠ "biased_block" → n ≠ "t_block" → n ≠ "capped_block" →
        n ≠ "mask_block" → n ≠ "scores_block" → n ≠ "score_grad_block" →
        s17.regs d sh n = s2.regs d sh n := by
      intro d sh n h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
      exact (o17 _ _ _ h15).trans ((o16 _ _ _ h14).trans ((o15 _ _ _ h13).trans
        ((o14 _ _ _ h12).trans ((o13 _ _ _ h11).trans ((o12 _ _ _ h10).trans
        ((o11 _ _ _ h9).trans ((o10 _ _ _ h8).trans ((o9 _ _ _ h7).trans
        ((o8 _ _ _ h6).trans ((o7 _ _ _ h5).trans ((o6 _ _ _ h4).trans
        ((o5 _ _ _ h3).trans ((o4 _ _ _ h2).trans (o3 _ _ _ h1))))))))))))))
    exact ⟨s17, stepStmts.nil, ⟨by rw [hm17, hm16, hm15, hm14, hm13, hm12, hm11, hm10, hm9, hm8,
        hm7, hm6, hm5, hm4, hm3, hRaw.base.hMem],
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hQPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hKPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hVPtrs,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hQ,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hdO,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hLSE,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hKBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hVBlk,
      (hKeep (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by decide)).trans hRaw.base.hVAll,
      (o17 _ _ _ (by decide)).trans rSA16, (o17 _ _ _ (by decide)).trans rSB16⟩, rG17⟩
  obtain ⟨sMid, hsMid, hReady, hGrad⟩ := hMid
  obtain ⟨pre, hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩ :=
    bwd_grad_stage r (slidingVisible window qStart)
      (fun i j => softcapScore softcap (baseScore i j))
      (softcapScoreGradOf softcap baseScore) x block s₀ sMid hReady hGrad
  have hSplit : (alibiSlidingSoftcapKernel r qStart window slope softcap x).body.take 45 =
      baseLoadStmts r x ++ rawDotStmts r x ++ midStmts ++ bwdGradStmts r x := by
    simp only [alibiSlidingSoftcapKernel, fa1BackwardAtomicDQAlibiSlidingSoftcapKernel,
      baseLoadStmts, rawDotStmts, midStmts, bwdGradStmts, alibiKernel,
      fa1BackwardAtomicDQAlibiKernel, softcapKernel, fa1BackwardAtomicDQSoftcapKernel,
      ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
      ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
      ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take, List.drop,
      List.cons_append, List.nil_append]
  exact ⟨pre, ⟨hSplit ▸ step_prefix_four hs1 hs2 hsMid hPre, hMem, hQP, hKP, hVP, hDQ, hDK, hDV⟩⟩

private theorem alibiSlidingSoftcap_drop45 {M D B N : Nat} (r : Regions)
    (qStart window : Nat) (slope softcap : ℝ) (x : Tensors M D B N) :
    (alibiSlidingSoftcapKernel r qStart window slope softcap x).body.drop 45 = standardTail r M D B := by
  simp only [alibiSlidingSoftcapKernel, fa1BackwardAtomicDQAlibiSlidingSoftcapKernel, standardTail,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.drop]

private theorem alibiSlidingSoftcap_pure45 {M D B N : Nat} (r : Regions)
    (qStart window : Nat) (slope softcap : ℝ) (x : Tensors M D B N) :
    ∀ st ∈ (alibiSlidingSoftcapKernel r qStart window slope softcap x).body.take 45,
      ∀ tid s0, Stmt.atomicTraceEvents tid s0 st = some [] := by
  intro st hmem tid s0
  simp only [alibiSlidingSoftcapKernel, fa1BackwardAtomicDQAlibiSlidingSoftcapKernel,
    ComputeKernel.toAlgKernel_mk, ComputeStmt.listToAlgorithm?_nil,
    ComputeStmt.listToAlgorithm?_cons_assign_alg, ComputeStmt.listToAlgorithm?_cons_store_alg,
    ComputeStmt.listToAlgorithm?_cons_atomicAdd_alg, List.take, List.mem_cons,
    List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl <;> rfl

/-- Concrete combined ALiBi + sliding-window + softcap FA-1 backward theorem
(row 126, with full concrete `dK`/`dV` owner readback, byte-for-byte peer
preservation, and input preservation). -/
theorem alibiSlidingSoftcap_correct {M D B N : Nat} (r : Regions)
    (qStart window : Nat) (slope softcap : ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (alibiSlidingSoftcapKernel r qStart window slope softcap x)
        (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (alibiSlidingSoftcapKernel r qStart window slope softcap x)
          (tokenGrid N) s i,
      let bw := attentionBackwardRealAlibiSlidingSoftcap qStart window slope softcap
        x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  have hOutDist : ([r.dQ, r.dK, r.dV] : List RegionName).Nodup := by
    simp [distinct] at apart; grind
  let baseScore := alibiScore qStart slope x.q x.k x.scale
  have hCore := scoreVariant_kernel_correct_of_prefix
    (alibiSlidingSoftcapKernel r qStart window slope softcap x) 45 r
    (slidingVisible window qStart)
    (fun i j => softcapScore softcap (baseScore i j))
    (softcapScoreGradOf softcap baseScore) x s
    (alibiSlidingSoftcap_drop45 r qStart window slope softcap x)
    (alibiSlidingSoftcap_pure45 r qStart window slope softcap x)
    (fun i => alibiSlidingSoftcap_prefix_snapshot r qStart window slope softcap x
      (s.withGridIndex i) (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
    hOutDist zero
  refine ⟨hCore.1, fun runs => ?_⟩
  obtain ⟨hDQ, hDKV, hExt⟩ := hCore.2 runs
  refine ⟨hDQ, hDKV, fun i => ?_⟩
  have hOut : ∀ reg : RegionName, reg ∉ [r.dQ, r.dK, r.dV] → ∀ off : Nat,
      (runs i).final.readMem reg off = s.readMem reg off := by
    intro reg hnot off; unfold BlockState.readMem; rw [hExt i reg hnot off]
  have hNot : ∀ reg : RegionName, reg ∈ [r.q, r.k, r.v, r.dO, r.lse] →
      reg ∉ [r.dQ, r.dK, r.dV] := by
    intro reg hmem
    simp [distinct] at apart
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem ⊢
    grind
  exact ⟨fun a => by rw [hOut r.q (hNot _ (by simp))]; exact inputs.q a,
    fun a => by rw [hOut r.k (hNot _ (by simp))]; exact inputs.k a,
    fun a => by rw [hOut r.v (hNot _ (by simp))]; exact inputs.v a,
    fun a => by rw [hOut r.dO (hNot _ (by simp))]; exact inputs.dO a,
    fun a => by rw [hOut r.lse (hNot _ (by simp))]; exact inputs.lse a⟩

/-- Computed stateful atomic trace of a single program run of
`alibiSlidingSoftcapKernel` (row 126). -/
theorem alibiSlidingSoftcap_run_trace {M D B N : Nat} (r : Regions)
    (qStart window : Nat) (slope softcap : ℝ)
    (x : Tensors M D B N) (s : BlockState) (i : GridIndex (tokenGrid N))
    (inputs : Inputs r x s)
    (run : Kernel.ProgramRun (alibiSlidingSoftcapKernel r qStart window slope softcap x)
      (tokenGrid N) s i) :
    let baseScore := alibiScore qStart slope x.q x.k x.scale
    run.trace = scoreVariantEvents r (slidingVisible window qStart)
      (fun p q => softcapScore softcap (baseScore p q))
      (softcapScoreGradOf softcap baseScore) x i := by
  let baseScore := alibiScore qStart slope x.q x.k x.scale
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot
    (alibiSlidingSoftcapKernel r qStart window slope softcap x) 45 r
    (slidingVisible window qStart)
    (fun p q => softcapScore softcap (baseScore p q))
    (softcapScoreGradOf softcap baseScore) x s i
    (alibiSlidingSoftcap_drop45 r qStart window slope softcap x)
    (alibiSlidingSoftcap_pure45 r qStart window slope softcap x)
    (alibiSlidingSoftcap_prefix_snapshot r qStart window slope softcap x
      (s.withGridIndex i) (tokenOf i) (withGridIndex_pids_zero s i)
      ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩)
  exact congrArg Prod.fst (Option.some.inj (run.h_trace.symm.trans htr))

/-! ### Non-vacuous nonzero satisfying instances (rows 122–126) and negative checks -/

private theorem tanh_one_pos : 0 < Real.tanh 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq]
  have h1 : Real.exp (-1) < Real.exp 1 := Real.exp_lt_exp.mpr (by norm_num)
  exact div_pos (by linarith) (Real.cosh_pos 1)

private theorem tanh_one_sq_lt_one : (Real.tanh 1) ^ 2 < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_lt_one (by positivity)]
  have hc := Real.cosh_sq_sub_sinh_sq 1
  linarith

def stdRegions : Regions :=
  ⟨"Q", "K", "V", "dO", "LSE", "dQ", "dK", "dV"⟩

def svRegions : ScoreVariantRegions :=
  ⟨stdRegions, "M", "S", "G"⟩

private theorem stdRegions_distinct : distinct stdRegions := by
  unfold distinct stdRegions; decide

private theorem svRegions_distinct : svRegions.distinct := by
  unfold ScoreVariantRegions.distinct svRegions stdRegions; decide

def ones21 : TileIndex [2, 1] → ℝ := fun _ => 1
def k12 : TileIndex [2, 1] → ℝ := fun a => if a.1.val = 0 then 1 else 2
def k01 : TileIndex [2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
def v01 : TileIndex [2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1

/-! #### Row 122 nonzero instance + negative checks -/

/-- Partial 2×2 mask for row 122: query 0 sees only key 1, query 1 sees both keys. -/
def svMask : Fin 2 → Fin 2 → Bool := fun i j => !(decide (i.val = 0 ∧ j.val = 0))
def svScore : Fin 2 → Fin 2 → ℝ := fun _ _ => 0
def svScoreGrad : Fin 2 → Fin 2 → ℝ := fun i j => if i.val = 1 ∧ j.val = 1 then 3 else 1
noncomputable def svLSE : Fin 2 → ℝ := fun i => if i.val = 0 then 0 else Real.log 2
noncomputable def svTensors : Tensors 2 1 1 2 := ⟨ones21, ones21, v01, ones21, svLSE, 1⟩

noncomputable def svState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "K" ∨ n = "dO" then 1
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then 0 else Real.log 2)
    else if n = "M" then (if off = 0 then 0 else 1)
    else if n = "S" then 0
    else if n = "G" then (if off = 3 then 3 else 1)
    else 0) }

/-- Same physical inputs as `svState`, except `G` is replaced by unit gradient `1`. -/
noncomputable def svUnitGradState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "K" ∨ n = "dO" ∨ n = "G" then 1
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then 0 else Real.log 2)
    else if n = "M" then (if off = 0 then 0 else 1)
    else 0) }

theorem sv_lse_matches_forward (i : Fin 2) :
    svLSE i = Real.log (∑ j : Fin 2, if svMask i j then Real.exp (svScore i j) else 0) := by
  fin_cases i <;>
    norm_num [svLSE, svMask, svScore, Fin.sum_univ_two]

private theorem sv_inputs : ScoreVariantInputs svRegions svMask svScore svScoreGrad svTensors svState := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svMask]
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svScore]
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svScoreGrad]

private theorem sv_unitGrad_inputs :
    ScoreVariantInputs svRegions svMask svScore unitScoreGrad svTensors svUnitGradState := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svUnitGradState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svMask]
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svUnitGradState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svScore]
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svUnitGradState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, unitScoreGrad]

/-- Non-vacuous nonzero satisfying instance for row 122 (`scoreVariant_correct`):
all programs complete from physical memory, every permutation gives `dQ[0] = 0`
(masked) and `dQ[1] = 1/2 > 0`, owners 0 and 1 read back exact nonzero `dK`/`dV`,
peers preserve cells byte-for-byte, and all eight input regions are preserved. -/
theorem scoreVariant_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (scoreVariantKernel svRegions svTensors) (tokenGrid 2) svState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        svState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = 0 ∧
        svState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = (1 : ℝ) / 2) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let owner1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(1 : ℝ) / 4 ∧
      owner0.readMem "dV" 0 = (1 : ℝ) / 2 ∧
      owner1.readMem "dK" 1 = (3 : ℝ) / 4 ∧
      owner1.readMem "dV" 1 = (3 : ℝ) / 2 ∧
      owner1.mem "dK" 0 = svState.mem "dK" 0 ∧
      owner1.mem "dV" 0 = svState.mem "dV" 0 ∧
      ∀ i, ScoreVariantInputs svRegions svMask svScore svScoreGrad svTensors (runs i).final := by
  classical
  have h := scoreVariant_correct svRegions svMask svScore svScoreGrad svTensors svState
    sv_inputs svRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have h0_own := hruns.2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have h1_own := hruns.2.1 ((gridEquiv 2).symm 1) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := h0_own.2.2 ((gridEquiv 2).symm 1) hdiff
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hdQ0 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dQ (0, 0, PUnit.unit) = 0 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two]
  have hdQ1 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dQ (1, 0, PUnit.unit) = (1 : ℝ) / 2 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
      Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have hdK0 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dK (0, 0, PUnit.unit) = -(1 : ℝ) / 4 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
      Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have hdV0 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dV (0, 0, PUnit.unit) = (1 : ℝ) / 2 := by
    norm_num [attentionBackwardRealScoreVariant, probabilityScore,
      svMask, svScore, ones21, svLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have hdK1 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dK (1, 0, PUnit.unit) = (3 : ℝ) / 4 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
      Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have hdV1 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dV (1, 0, PUnit.unit) = (3 : ℝ) / 2 := by
    norm_num [attentionBackwardRealScoreVariant, probabilityScore,
      svMask, svScore, ones21, svLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  refine ⟨runs, fun sched hperm => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_, hpeer.1, hpeer.2, hruns.2.2⟩
  · simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors] using
      (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
  · simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors] using
      (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
  · simpa [svRegions, stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, svTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h0_own.1.trans hdK0
  · simpa [svRegions, stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, svTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h0_own.2.1.trans hdV0
  · simpa [svRegions, stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, svTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h1_own.1.trans hdK1
  · simpa [svRegions, stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, svTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h1_own.2.1.trans hdV1

/-- Negative check 1 (row 122, perturbing `scoreGrad`): replacing the non-unit
`scoreGrad` with `unitScoreGrad` changes `dQ[1]` from `1/2` to `0` (`0 ≠ 1/2`). -/
theorem scoreVariant_wrong_scoreGrad_changes_dq :
    ∀ (runsGrad : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (scoreVariantKernel svRegions svTensors) (tokenGrid 2) svState i)
      (runsUnit : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (scoreVariantKernel svRegions svTensors) (tokenGrid 2) svUnitGradState i),
      (allEvents runsUnit).atomicAddRealSum ("dQ", 1) = 0 ∧
      (allEvents runsUnit).atomicAddRealSum ("dQ", 1) ≠
        (allEvents runsGrad).atomicAddRealSum ("dQ", 1) := by
  intro runsGrad runsUnit
  have hG := (scoreVariant_correct svRegions svMask svScore svScoreGrad svTensors svState
    sv_inputs svRegions_distinct (fun _ => rfl)).2 runsGrad
  have hU := (scoreVariant_correct svRegions svMask svScore unitScoreGrad svTensors svUnitGradState
    sv_unitGrad_inputs svRegions_distinct (fun _ => rfl)).2 runsUnit
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hG1 : (allEvents runsGrad).atomicAddRealSum ("dQ", 1) = (1 : ℝ) / 2 := by
    have h0 := hG.1 (allEvents runsGrad) (List.Perm.refl _) (1, 0, PUnit.unit)
    have hspec : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
        ones21 ones21 v01 ones21 svLSE 1).dQ (1, 0, PUnit.unit) = (1 : ℝ) / 2 := by
      norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
        dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
        Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
    have hz : svState.readMem "dQ" 1 = 0 := rfl
    simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors, hz] using
      h0.trans hspec
  have hU1 : (allEvents runsUnit).atomicAddRealSum ("dQ", 1) = 0 := by
    have h0 := hU.1 (allEvents runsUnit) (List.Perm.refl _) (1, 0, PUnit.unit)
    have hspec : (attentionBackwardRealScoreVariant svMask svScore unitScoreGrad
        ones21 ones21 v01 ones21 svLSE 1).dQ (1, 0, PUnit.unit) = 0 := by
      norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
        dPScore, svMask, svScore, unitScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
        Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
    have hz : svUnitGradState.readMem "dQ" 1 = 0 := rfl
    simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors, hz] using
      h0.trans hspec
  exact ⟨hU1, by rw [hU1, hG1]; norm_num⟩

/-- Negative check 2 (row 122, dropping block 1's atomic trace): with only block
0's trace, `dQ[1] = -1/4 ≠ 1/2`. -/
theorem scoreVariant_skip_last_block
    (runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (scoreVariantKernel svRegions svTensors) (tokenGrid 2) svState i) :
    (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum ("dQ", 1) ≠ (1 : ℝ) / 2 := by
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot
    (scoreVariantKernel svRegions svTensors) 37 svRegions.base svMask svScore svScoreGrad
    svTensors svState ((gridEquiv 2).symm 0)
    (scoreVariant_drop37 svRegions svTensors) (scoreVariant_pure37 svRegions svTensors)
    (scoreVariant_prefix_snapshot svRegions svMask svScore svScoreGrad svTensors
      (svState.withGridIndex ((gridEquiv 2).symm 0)) (tokenOf ((gridEquiv 2).symm 0))
      (withGridIndex_pids_zero svState ((gridEquiv 2).symm 0))
      ⟨⟨sv_inputs.base.q, sv_inputs.base.k, sv_inputs.base.v, sv_inputs.base.dO, sv_inputs.base.lse⟩,
        sv_inputs.mask, sv_inputs.scoreLoaded, sv_inputs.scoreGradLoaded⟩)
  have htrEq : (runs ((gridEquiv 2).symm 0)).trace =
      scoreVariantEvents svRegions.base svMask svScore svScoreGrad svTensors ((gridEquiv 2).symm 0) :=
    congrArg Prod.fst (Option.some.inj ((runs ((gridEquiv 2).symm 0)).h_trace.symm.trans htr))
  rw [htrEq]
  have hsum := scoreVariantEvents_sum svRegions.base svMask svScore svScoreGrad svTensors
    ((gridEquiv 2).symm 0) (1, 0, PUnit.unit)
  have hsum' : (scoreVariantEvents svRegions.base svMask svScore svScoreGrad svTensors
      ((gridEquiv 2).symm 0)).atomicAddRealSum ("dQ", 1) =
      dQBlockContributionScoreVariant (Bk := 1) (numKVBlocks := 2)
        svMask svScore svScoreGrad ones21 v01 ones21 svLSE 1 0 (1, 0, PUnit.unit) := by
    simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors,
      tokenOf, gridEquiv] using hsum
  rw [hsum']
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hval : dQBlockContributionScoreVariant (Bk := 1) (numKVBlocks := 2)
      svMask svScore svScoreGrad ones21 v01 ones21 svLSE 1 0 (1, 0, PUnit.unit) = -(1 : ℝ) / 4 := by
    norm_num [dQBlockContributionScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, StreamingAccumulator.blockIndex, svMask, svScore, svScoreGrad, ones21, v01, svLSE,
      Fin.sum_univ_one, Fin.sum_univ_succ, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  rw [hval]; norm_num

/-! #### Row 123 (ALiBi) nonzero instance + negative check -/

noncomputable def alibiLSE : Fin 2 → ℝ := fun i =>
  if i.val = 0 then 1 + Real.log 2 else Real.log (1 + Real.exp 2)

noncomputable def alibiTensors : Tensors 2 1 1 2 :=
  ⟨ones21, k12, v01, ones21, alibiLSE, 1⟩

noncomputable def alibiState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" then 1
    else if n = "K" then (if off = 0 then 1 else 2)
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then 1 + Real.log 2 else Real.log (1 + Real.exp 2))
    else 0) }

private theorem alibi_inputs : Inputs stdRegions alibiTensors alibiState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

theorem alibi_lse_matches_forward (i : Fin 2) :
    alibiLSE i = Real.log (∑ j : Fin 2, Real.exp (alibiScore 0 1 ones21 k12 1 i j)) := by
  fin_cases i
  · have h2e : Real.exp 1 + Real.exp 1 = 2 * Real.exp 1 := by ring
    simp only [alibiLSE, Fin.sum_univ_two, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, natAbsDiff, ones21, k12, Fin.val_zero, Fin.val_one, Fin.sum_univ_one]
    norm_num
    rw [h2e, Real.log_mul (by norm_num) (Real.exp_ne_zero 1), Real.log_exp]
    ring
  · simp only [alibiLSE, Fin.sum_univ_two, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, natAbsDiff, ones21, k12, Fin.val_zero, Fin.val_one, Fin.sum_univ_one]
    norm_num

/-- Non-vacuous nonzero satisfying instance for row 123 (`alibi_correct`,
`qStart = 0, slope = 1`): every permutation gives `dQ[0] = 1/4 > 0`, owner 0
reads back exact nonzero `dK[0]` and `dV[0]`, peer 1 preserves both cells
byte-for-byte, and all five input regions are preserved. -/
theorem alibi_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (alibiKernel stdRegions 0 1 alibiTensors) (tokenGrid 2) alibiState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        alibiState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = (1 : ℝ) / 4) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(1 : ℝ) / 4 - Real.exp 2 / (1 + Real.exp 2) ^ 2 ∧
      owner0.readMem "dV" 0 = (1 : ℝ) / 2 + 1 / (1 + Real.exp 2) ∧
      peer1.mem "dK" 0 = alibiState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = alibiState.mem "dV" 0 ∧
      ∀ i, Inputs stdRegions alibiTensors (runs i).final := by
  classical
  have h := alibi_correct stdRegions 0 1 alibiTensors alibiState
    alibi_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have howner := hruns.2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h1e2pos : 0 < 1 + Real.exp 2 := by positivity
  have hdQ0 : (attentionBackwardRealAlibi 0 1 ones21 k12 v01 ones21 alibiLSE 1).dQ
      (0, 0, PUnit.unit) = (1 : ℝ) / 4 := by
    have hexp : Real.exp (1 - (1 + Real.log 2)) = (1 : ℝ) / 2 := by
      rw [show (1 : ℝ) - (1 + Real.log 2) = -Real.log 2 by ring, Real.exp_neg, Real.exp_log h2pos]
      ring
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, natAbsDiff, unitScoreGrad,
      ones21, k12, v01, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp, Real.exp_neg, Real.exp_log h2pos]
  have hdK0 : (attentionBackwardRealAlibi 0 1 ones21 k12 v01 ones21 alibiLSE 1).dK
      (0, 0, PUnit.unit) = -(1 : ℝ) / 4 - Real.exp 2 / (1 + Real.exp 2) ^ 2 := by
    have hexp : Real.exp (1 - (1 + Real.log 2)) = (1 : ℝ) / 2 := by
      rw [show (1 : ℝ) - (1 + Real.log 2) = -Real.log 2 by ring, Real.exp_neg, Real.exp_log h2pos]
      ring
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, natAbsDiff, unitScoreGrad,
      ones21, k12, v01, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos, Real.exp_log h1e2pos]
    field_simp; ring
  have hdV0 : (attentionBackwardRealAlibi 0 1 ones21 k12 v01 ones21 alibiLSE 1).dV
      (0, 0, PUnit.unit) = (1 : ℝ) / 2 + 1 / (1 + Real.exp 2) := by
    have hexp : Real.exp (1 - (1 + Real.log 2)) = (1 : ℝ) / 2 := by
      rw [show (1 : ℝ) - (1 + Real.log 2) = -Real.log 2 by ring, Real.exp_neg, Real.exp_log h2pos]
      ring
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, probabilityScore,
      allVisible, alibiScore, dotScore, StreamingAccumulator.scaledScore, alibiBias, natAbsDiff,
      ones21, k12, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos, Real.exp_log h1e2pos]
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2, hruns.2.2⟩
  · simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, alibiTensors] using
      (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, alibiTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, alibiTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-- Negative check 3 (row 123, perturbing ALiBi slope): running the ALiBi kernel
with `slope = 0` on `alibiState` strictly disagrees with the `slope = 1` result
`dQ[0] = 1/4`. -/
theorem alibi_wrong_slope_changes_dq
    (runsZeroSlope : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (alibiKernel stdRegions 0 0 alibiTensors) (tokenGrid 2) alibiState i) :
    (allEvents runsZeroSlope).atomicAddRealSum ("dQ", 0) ≠ (1 : ℝ) / 4 := by
  have h := (alibi_correct stdRegions 0 0 alibiTensors alibiState
    alibi_inputs stdRegions_distinct (fun _ => rfl)).2 runsZeroSlope
  have h0 := h.1 (allEvents runsZeroSlope) (List.Perm.refl _) (0, 0, PUnit.unit)
  have hz : alibiState.readMem "dQ" 0 = 0 := rfl
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hspec : (attentionBackwardRealAlibi 0 0 ones21 k12 v01 ones21 alibiLSE 1).dQ
      (0, 0, PUnit.unit) = Real.exp 1 * (3 - 2 * Real.exp 1) / 4 := by
    have hexp1 : Real.exp (1 - (1 + Real.log 2)) = (1 : ℝ) / 2 := by
      rw [show (1 : ℝ) - (1 + Real.log 2) = -Real.log 2 by ring, Real.exp_neg, Real.exp_log h2pos]
      ring
    have hexp2 : Real.exp (2 - (1 + Real.log 2)) = Real.exp 1 / 2 := by
      rw [show (2 : ℝ) - (1 + Real.log 2) = 1 - Real.log 2 by ring, Real.exp_sub, Real.exp_log h2pos]
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, natAbsDiff, unitScoreGrad,
      ones21, k12, v01, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp1, hexp2, Real.exp_neg, Real.exp_log h2pos]
    ring
  have hval : (allEvents runsZeroSlope).atomicAddRealSum ("dQ", 0) =
      Real.exp 1 * (3 - 2 * Real.exp 1) / 4 := by
    simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, alibiTensors, hz] using
      h0.trans hspec
  rw [hval]
  have he : (2 : ℝ) < Real.exp 1 := by
    have h1 := Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)
    linarith
  nlinarith

/-! #### Row 124 (Sliding-window) nonzero instance + negative check -/

noncomputable def swLSE : Fin 2 → ℝ := fun i =>
  if i.val = 0 then Real.log (Real.exp 1 + Real.exp 2) else 2

noncomputable def swTensors : Tensors 2 1 1 2 :=
  ⟨ones21, k12, v01, ones21, swLSE, 1⟩

noncomputable def swState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" then 1
    else if n = "K" then (if off = 0 then 1 else 2)
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then Real.log (Real.exp 1 + Real.exp 2) else 2)
    else 0) }

private theorem sw_inputs : Inputs stdRegions swTensors swState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

theorem sw_lse_matches_forward (i : Fin 2) :
    swLSE i = Real.log (∑ j : Fin 2,
      if slidingVisible 2 1 i j then Real.exp (dotScore ones21 k12 1 i j) else 0) := by
  fin_cases i
  · norm_num [swLSE, slidingVisible, natAbsDiff, dotScore, StreamingAccumulator.scaledScore,
      ones21, k12, Fin.sum_univ_two]
  · norm_num [swLSE, slidingVisible, natAbsDiff, dotScore, StreamingAccumulator.scaledScore,
      ones21, k12, Fin.sum_univ_two, Real.log_exp]

/-- Non-vacuous nonzero satisfying instance for row 124 (`slidingWindow_correct`,
`qStart = 1, window = 2`): query 0 sees both keys (`dQ[0] = exp 1 / (1 + exp 1)^2 > 0`),
query 1 masks out key 0 (`dQ[1] = 0`), owner 0 reads back exact nonzero `dK[0]`
and `dV[0]`, peer 1 preserves both cells byte-for-byte, and all five input
regions are preserved. -/
theorem slidingWindow_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (slidingWindowKernel stdRegions 1 2 swTensors) (tokenGrid 2) swState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        swState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        0 < swState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) ∧
        swState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + Real.exp 1) ∧
      peer1.mem "dK" 0 = swState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = swState.mem "dV" 0 ∧
      ∀ i, Inputs stdRegions swTensors (runs i).final := by
  classical
  have h := slidingWindow_correct stdRegions 1 2 swTensors swState
    sw_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have howner := hruns.2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  have hpos : 0 < Real.exp 1 + Real.exp 2 := by positivity
  have hexp2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
  have hpos1 : 0 < 1 + Real.exp 1 := by positivity
  have hposE : 0 < Real.exp 1 := Real.exp_pos 1
  have hposDQ : 0 < Real.exp 1 / (1 + Real.exp 1) ^ 2 := by positivity
  have hdQ0 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dQ
      (0, 0, PUnit.unit) = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE,
      Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp; ring
  have hdQ1 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dQ
      (1, 0, PUnit.unit) = 0 := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE, Fin.sum_univ_two]
  have hdK0 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dK
      (0, 0, PUnit.unit) = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE,
      Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp
  have hdV0 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dV
      (0, 0, PUnit.unit) = 1 / (1 + Real.exp 1) := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant,
      probabilityScore, slidingVisible, natAbsDiff, dotScore, StreamingAccumulator.scaledScore,
      ones21, k12, swLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2, hruns.2.2⟩
  · have h0' : swState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
        Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, swTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    have h1' : swState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, swTensors] using
        (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
    exact ⟨h0', h0' ▸ hposDQ, h1'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, swTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, swTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-- Negative check 4 (row 124, widening the sliding window): changing `window`
from `2` to `3` unmasks `(1, 0)` and gives `dQ[1] = -exp (-1) ≠ 0`. -/
theorem slidingWindow_wider_window_changes_dq
    (runsWide : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (slidingWindowKernel stdRegions 1 3 swTensors) (tokenGrid 2) swState i) :
    (allEvents runsWide).atomicAddRealSum ("dQ", 1) = -(Real.exp (-1)) ∧
    (allEvents runsWide).atomicAddRealSum ("dQ", 1) ≠ 0 := by
  have h := (slidingWindow_correct stdRegions 1 3 swTensors swState
    sw_inputs stdRegions_distinct (fun _ => rfl)).2 runsWide
  have h1 := h.1 (allEvents runsWide) (List.Perm.refl _) (1, 0, PUnit.unit)
  have hz : swState.readMem "dQ" 1 = 0 := rfl
  have hspec : (attentionBackwardRealSlidingWindow 1 3 ones21 k12 v01 ones21 swLSE 1).dQ
      (1, 0, PUnit.unit) = -(Real.exp (-1)) := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE, Fin.sum_univ_two]
  have hval : (allEvents runsWide).atomicAddRealSum ("dQ", 1) = -(Real.exp (-1)) := by
    simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, swTensors, hz] using
      h1.trans hspec
  exact ⟨hval, by rw [hval]; exact neg_ne_zero.mpr (Real.exp_pos (-1)).ne'⟩

/-! #### Row 125 (Softcap) nonzero instance + negative check -/

noncomputable def softcapLSE : Fin 2 → ℝ := fun _ =>
  Real.log (1 + Real.exp (Real.tanh 1))

noncomputable def softcapTensors : Tensors 2 1 1 2 :=
  ⟨ones21, k01, v01, ones21, softcapLSE, 1⟩

noncomputable def softcapState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" then 1
    else if n = "K" then (if off = 0 then 0 else 1)
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then Real.log (1 + Real.exp (Real.tanh 1))
    else 0) }

private theorem softcap_inputs : Inputs stdRegions softcapTensors softcapState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

theorem softcap_lse_matches_forward (i : Fin 2) :
    softcapLSE i = Real.log (∑ j : Fin 2, Real.exp (softcapDotScore 1 ones21 k01 1 i j)) := by
  fin_cases i <;>
    simp [softcapLSE, softcapDotScore, softcapScore, dotScore, StreamingAccumulator.scaledScore,
      ones21, k01, Fin.sum_univ_two, Real.tanh_zero]

/-- Non-vacuous nonzero satisfying instance for row 125 (`softcap_correct`,
`softcap = 1`): every permutation gives
`dQ[0] = exp(tanh 1) * (1 - tanh(1)^2) / (1 + exp(tanh 1))^2 > 0`, owners 0 and
1 read back exact nonzero `dK`/`dV`, peer 1 preserves block 0's cells
byte-for-byte, and all five input regions are preserved. -/
theorem softcap_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (softcapKernel stdRegions 1 softcapTensors) (tokenGrid 2) softcapState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        let E := Real.exp (Real.tanh 1)
        softcapState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
          E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 ∧
        0 < softcapState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0)) ∧
      let E := Real.exp (Real.tanh 1)
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let owner1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(2 * E / (1 + E) ^ 2) ∧
      owner0.readMem "dV" 0 = 2 / (1 + E) ∧
      owner1.readMem "dK" 1 = 2 * E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 ∧
      owner1.mem "dK" 0 = softcapState.mem "dK" 0 ∧
      owner1.mem "dV" 0 = softcapState.mem "dV" 0 ∧
      ∀ i, Inputs stdRegions softcapTensors (runs i).final := by
  classical
  have h := softcap_correct stdRegions 1 softcapTensors softcapState
    softcap_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have h0_own := hruns.2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have h1_own := hruns.2.1 ((gridEquiv 2).symm 1) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := h0_own.2.2 ((gridEquiv 2).symm 1) hdiff
  let E := Real.exp (Real.tanh 1)
  have hEpos : 0 < E := Real.exp_pos _
  have h1Epos : 0 < 1 + Real.exp (Real.tanh 1) := by positivity
  have hGradPos : 0 < 1 - (Real.tanh 1) ^ 2 := sub_pos.mpr tanh_one_sq_lt_one
  have hdQPos : 0 < E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by positivity
  have hdQ0 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dQ
      (0, 0, PUnit.unit) = E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, softcapDotScore, softcapScore,
      softcapScoreGrad, dotScore, StreamingAccumulator.scaledScore, ones21, k01, v01, softcapLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdK0 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dK
      (0, 0, PUnit.unit) = -(2 * E / (1 + E) ^ 2) := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, softcapDotScore, softcapScore,
      softcapScoreGrad, dotScore, StreamingAccumulator.scaledScore, ones21, k01, v01, softcapLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdV0 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dV
      (0, 0, PUnit.unit) = 2 / (1 + E) := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, probabilityScore,
      allVisible, softcapDotScore, softcapScore, dotScore, StreamingAccumulator.scaledScore,
      ones21, k01, softcapLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdK1 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dK
      (1, 0, PUnit.unit) = 2 * E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, softcapDotScore, softcapScore,
      softcapScoreGrad, dotScore, StreamingAccumulator.scaledScore, ones21, k01, v01, softcapLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, ?_, hpeer.1, hpeer.2, hruns.2.2⟩
  · have h0' : softcapState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
        E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, softcapTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    exact ⟨h0', h0' ▸ hdQPos⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, softcapTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h0_own.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, softcapTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h0_own.2.1.trans hdV0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, softcapTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h1_own.1.trans hdK1

/-- Negative check 5 (row 125, omitting the softcap derivative): the concrete
softcap kernel's `dQ[0]` strictly disagrees with the wrong value
`E / (1 + E)^2` that omits the `1 - tanh(1)^2` chain-rule factor. -/
theorem softcap_omitting_grad_refuted
    (runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (softcapKernel stdRegions 1 softcapTensors) (tokenGrid 2) softcapState i) :
    let E := Real.exp (Real.tanh 1)
    (allEvents runs).atomicAddRealSum ("dQ", 0) ≠ E / (1 + E) ^ 2 := by
  intro E
  have h := (softcap_correct stdRegions 1 softcapTensors softcapState
    softcap_inputs stdRegions_distinct (fun _ => rfl)).2 runs
  have h0 := h.1 (allEvents runs) (List.Perm.refl _) (0, 0, PUnit.unit)
  have hz : softcapState.readMem "dQ" 0 = 0 := rfl
  have h1Epos : 0 < 1 + Real.exp (Real.tanh 1) := by positivity
  have hspec : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dQ
      (0, 0, PUnit.unit) = E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, softcapDotScore, softcapScore,
      softcapScoreGrad, dotScore, StreamingAccumulator.scaledScore, ones21, k01, v01, softcapLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hval : (allEvents runs).atomicAddRealSum ("dQ", 0) =
      E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
    simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, softcapTensors, hz] using
      h0.trans hspec
  rw [hval]
  have hEpos : 0 < E := Real.exp_pos _
  have htpos : 0 < (Real.tanh 1) ^ 2 := sq_pos_of_pos tanh_one_pos
  have hden : 0 < (1 + E) ^ 2 := by positivity
  intro heq
  have hmul : E * (1 - (Real.tanh 1) ^ 2) = E := by
    have := (div_left_inj' hden.ne').mp heq
    exact this
  nlinarith

/-! #### Row 126 (Combined ALiBi + sliding-window + softcap) nonzero instance + negative check -/

noncomputable def combLSE : Fin 2 → ℝ := fun i =>
  if i.val = 0 then Real.log (1 + Real.exp (Real.tanh 1)) else 0

noncomputable def combTensors : Tensors 2 1 1 2 :=
  ⟨ones21, ones21, v01, ones21, combLSE, 1⟩

noncomputable def combState : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "K" ∨ n = "dO" then 1
    else if n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then Real.log (1 + Real.exp (Real.tanh 1)) else 0)
    else 0) }

private theorem comb_inputs : Inputs stdRegions combTensors combState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

theorem comb_lse_matches_forward (i : Fin 2) :
    combLSE i = Real.log (∑ j : Fin 2,
      if slidingVisible 2 1 i j then
        Real.exp (softcapScore 1 (alibiScore 1 1 ones21 ones21 1 i j))
      else 0) := by
  fin_cases i
  · simp [combLSE, slidingVisible, natAbsDiff, softcapScore, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, ones21, Fin.sum_univ_two, Real.tanh_zero]
  · simp [combLSE, slidingVisible, natAbsDiff, softcapScore, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, ones21, Fin.sum_univ_two]
    norm_num [Real.tanh_zero]

/-- Non-vacuous nonzero satisfying instance for row 126
(`alibiSlidingSoftcap_correct`, `qStart = 1, window = 2, slope = 1, softcap = 1`):
query 0 sees both keys with ALiBi + softcap giving
`dQ[0] = -(E * (tanh 1)^2) / (1 + E)^2 < 0` (nonzero solely via softcap + ALiBi),
query 1 masks out key 0 (`dQ[1] = 0`), owners 0 and 1 read back exact nonzero
`dK`/`dV`, peer 1 preserves block 0's cells byte-for-byte, and all five input
regions are preserved. -/
theorem alibiSlidingSoftcap_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (alibiSlidingSoftcapKernel stdRegions 1 2 1 1 combTensors)
          (tokenGrid 2) combState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        let E := Real.exp (Real.tanh 1)
        combState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
          -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) ∧
        combState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) < 0 ∧
        combState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0) ∧
      let E := Real.exp (Real.tanh 1)
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let owner1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(E / (1 + E) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + E) ∧
      owner1.readMem "dK" 1 = E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 ∧
      owner1.mem "dK" 0 = combState.mem "dK" 0 ∧
      owner1.mem "dV" 0 = combState.mem "dV" 0 ∧
      ∀ i, Inputs stdRegions combTensors (runs i).final := by
  classical
  have h := alibiSlidingSoftcap_correct stdRegions 1 2 1 1 combTensors combState
    comb_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have h0_own := hruns.2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have h1_own := hruns.2.1 ((gridEquiv 2).symm 1) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := h0_own.2.2 ((gridEquiv 2).symm 1) hdiff
  let E := Real.exp (Real.tanh 1)
  have hEpos : 0 < E := Real.exp_pos _
  have h1Epos : 0 < 1 + Real.exp (Real.tanh 1) := by positivity
  have htpos : 0 < (Real.tanh 1) ^ 2 := sq_pos_of_pos tanh_one_pos
  have hdQNeg : -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) < 0 := by
    have : 0 < E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2 := by positivity
    linarith
  have hdQ0 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dQ
      (0, 0, PUnit.unit) = -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdQ1 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dQ
      (1, 0, PUnit.unit) = 0 := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero]
  have hdK0 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dK
      (0, 0, PUnit.unit) = -(E / (1 + E) ^ 2) := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp
  have hdV0 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dV
      (0, 0, PUnit.unit) = 1 / (1 + E) := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      probabilityScore, slidingVisible, natAbsDiff, softcapScore, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, ones21, combLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    rfl
  have hdK1 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dK
      (1, 0, PUnit.unit) = E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, ?_, hpeer.1, hpeer.2, hruns.2.2⟩
  · have h0' : combState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
        -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, combTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    have h1' : combState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, combTensors] using
        (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
    exact ⟨h0', h0' ▸ hdQNeg, h1'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, combTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h0_own.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, combTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h0_own.2.1.trans hdV0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, combTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using h1_own.1.trans hdK1

/-- Negative check 6 (row 126, dropping block 1's atomic trace): with only block
0's trace, `dQ[0] = -E / (1 + E)^2 ≠ -(E * (tanh 1)^2) / (1 + E)^2`. -/
theorem alibiSlidingSoftcap_skip_last_block
    (runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (alibiSlidingSoftcapKernel stdRegions 1 2 1 1 combTensors)
        (tokenGrid 2) combState i) :
    let E := Real.exp (Real.tanh 1)
    (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum ("dQ", 0) ≠
      -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) := by
  intro E
  let baseScore := alibiScore 1 1 combTensors.q combTensors.k combTensors.scale
  obtain ⟨_, htr, _, _⟩ := trace_and_tail_of_snapshot
    (alibiSlidingSoftcapKernel stdRegions 1 2 1 1 combTensors) 45 stdRegions
    (slidingVisible 2 1) (fun i j => softcapScore 1 (baseScore i j))
    (softcapScoreGradOf 1 baseScore) combTensors combState ((gridEquiv 2).symm 0)
    (alibiSlidingSoftcap_drop45 stdRegions 1 2 1 1 combTensors)
    (alibiSlidingSoftcap_pure45 stdRegions 1 2 1 1 combTensors)
    (alibiSlidingSoftcap_prefix_snapshot stdRegions 1 2 1 1 combTensors
      (combState.withGridIndex ((gridEquiv 2).symm 0)) (tokenOf ((gridEquiv 2).symm 0))
      (withGridIndex_pids_zero combState ((gridEquiv 2).symm 0))
      ⟨comb_inputs.q, comb_inputs.k, comb_inputs.v, comb_inputs.dO, comb_inputs.lse⟩)
  have htrEq : (runs ((gridEquiv 2).symm 0)).trace =
      scoreVariantEvents stdRegions (slidingVisible 2 1)
        (fun i j => softcapScore 1 (baseScore i j))
        (softcapScoreGradOf 1 baseScore) combTensors ((gridEquiv 2).symm 0) :=
    congrArg Prod.fst (Option.some.inj ((runs ((gridEquiv 2).symm 0)).h_trace.symm.trans htr))
  rw [htrEq]
  have hsum := scoreVariantEvents_sum stdRegions (slidingVisible 2 1)
    (fun i j => softcapScore 1 (baseScore i j))
    (softcapScoreGradOf 1 baseScore) combTensors ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hsum' : (scoreVariantEvents stdRegions (slidingVisible 2 1)
      (fun i j => softcapScore 1 (baseScore i j))
      (softcapScoreGradOf 1 baseScore) combTensors ((gridEquiv 2).symm 0)).atomicAddRealSum ("dQ", 0) =
      dQBlockContributionScoreVariant (Bk := 1) (numKVBlocks := 2)
        (slidingVisible 2 1) (fun i j => softcapScore 1 (baseScore i j))
        (softcapScoreGradOf 1 baseScore) ones21 v01 ones21 combLSE 1 0 (0, 0, PUnit.unit) := by
    simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, combTensors,
      tokenOf, gridEquiv] using hsum
  rw [hsum']
  have hEpos : 0 < E := Real.exp_pos _
  have h1Epos : 0 < 1 + Real.exp (Real.tanh 1) := by positivity
  have hval : dQBlockContributionScoreVariant (Bk := 1) (numKVBlocks := 2)
      (slidingVisible 2 1) (fun i j => softcapScore 1 (baseScore i j))
      (softcapScoreGradOf 1 baseScore) ones21 v01 ones21 combLSE 1 0 (0, 0, PUnit.unit) =
      -(E / (1 + E) ^ 2) := by
    simp only [dQBlockContributionScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, StreamingAccumulator.blockIndex, slidingVisible, natAbsDiff, softcapScore,
      softcapScoreGradOf, baseScore, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, combTensors, ones21, v01, combLSE, Fin.sum_univ_succ]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp
  rw [hval]
  have hlt := tanh_one_sq_lt_one
  have hden : 0 < (1 + E) ^ 2 := by positivity
  intro heq
  have hmul : E = E * (Real.tanh 1) ^ 2 := by
    have h1 := neg_inj.mp heq
    exact (div_left_inj' hden.ne').mp h1
  nlinarith

#axiomsClean scoreVariantEvents_sum
#axiomsClean scoreVariant_correct
#axiomsClean scoreVariant_run_trace
#axiomsClean alibi_correct
#axiomsClean alibi_run_trace
#axiomsClean slidingWindow_correct
#axiomsClean slidingWindow_run_trace
#axiomsClean softcap_correct
#axiomsClean softcap_run_trace
#axiomsClean alibiSlidingSoftcap_correct
#axiomsClean alibiSlidingSoftcap_run_trace
#axiomsClean sv_lse_matches_forward
#axiomsClean scoreVariant_nonzero_instance
#axiomsClean scoreVariant_wrong_scoreGrad_changes_dq
#axiomsClean scoreVariant_skip_last_block
#axiomsClean alibi_lse_matches_forward
#axiomsClean alibi_nonzero_instance
#axiomsClean alibi_wrong_slope_changes_dq
#axiomsClean sw_lse_matches_forward
#axiomsClean slidingWindow_nonzero_instance
#axiomsClean slidingWindow_wider_window_changes_dq
#axiomsClean softcap_lse_matches_forward
#axiomsClean softcap_nonzero_instance
#axiomsClean softcap_omitting_grad_refuted
#axiomsClean comb_lse_matches_forward
#axiomsClean alibiSlidingSoftcap_nonzero_instance
#axiomsClean alibiSlidingSoftcap_skip_last_block

end VeriTile.Bench.NanoGPT.Attention.ScoreVariantConcreteEvents
