import bench.tritonbench_g.adam_update_triton.Kernels
import bench.tritonbench_g.apply_penalty.Kernels
import bench.tritonbench_g.cosine_compute.Kernels
import bench.tritonbench_g.dropout_triton.Kernels
import bench.tritonbench_g.seeded_dropout.Kernels
import bench.tritonbench_g.fused_activation.Kernels
import bench.tritonbench_g.geglu_tanh_triton.Kernels
import bench.tritonbench_g.swiglu_fwd.Kernels
import bench.tritonbench_g.swiglu_backward.Kernels
import bench.tritonbench_g.swiglu_triton.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2694 Batch 3: Opaque-FP Structural Proofs for 10 Activation / Dropout / Optimizer Triton Kernels

Proves purely structural properties — **zero floating-point value, rounding, NaN, or tie claims** —
directly on the quoted Triton kernels on `main` under `bench/tritonbench_g/<row>/Kernels.lean`
for the 10 activation / dropout / optimizer supplemental rows from #2694:

1. `adam_update_triton` (`AdamUpdateTriton.sourceKernel`: 1D chunked Lion/Adam-style in-place
   update of `p_ptr` and `exp_avg_ptr` with runtime FP32 scalar registers `lr`, `wd`, `beta1`,
   `beta2` and `BLOCK_SIZE` autotune constexpr)
2. `apply_penalty` (`ApplyPenalty.sourceKernel`: 1D batch-parallel indirect scatter/gather in-place
   update of `Logits` using per-batch `p_cumsum_seq_len` windows and `p_token_ids` offsets, with
   valid batch-local token metadata `ApplyPenaltyValidMeta`)
3. `cosine_compute` (`CosineCompute.sourceKernel`: 1D masked FP32 `tl.cos`)
4. `dropout_triton` (`DropoutTriton.quotedOriginalKernel`: 1D masked inverted dropout across all
   six `(Storage, KeepStorage)` configurations — `fp32`/`fp16`/`bf16` × `int32`/`bool`)
5. `seeded_dropout` (`SeededDropout.rawSource`: 1D masked Philox `tl.rand` inverted dropout across
   all six `Storage` dtypes and all four `IntegerArgument` seed ABI kinds, with `p` bound via
   `withScalarArguments`)
6. `fused_activation` (`FusedActivation.sourceKernel`: 1D in-place masked add-mul + cyclic modulo
   bias `bias_index = index % num_weights` + constexpr `"sigmoid"` / `"relu"` activation branch)
7. `geglu_tanh_triton` (`GegluTanhTriton.forwardKernel` & `backwardKernel`: 1D masked forward to
   `c` and in-place backward to `a`, `b` using `libdevice.tanh`)
8. `swiglu_fwd` (`SwigluFwd.sourceKernel`: 2D `(row, colBlock)` strided SwiGLU forward to `OUT`)
9. `swiglu_backward` (`SwigluBackward.sourceKernel`: 2D `(row, colBlock)` strided SwiGLU backward
   to `DX`, `DY`, and optional `OUT` controlled by constexpr `RECOMPUTE_OUTPUT`)
10. `swiglu_triton` (`SwigluTriton.forwardKernel` & `backwardKernel`: 1D row-strided FP32 forward
    to `c_ptr` using pure JIT `silu` helper and in-place backward to `a_ptr`, `b_ptr`; plus
    `toAlgorithm?` projection theorems for the full `forwardTypedKernel` / `backwardTypedKernel`
    storage families)

All 10 rows project cleanly via `ComputeKernel.toAlgorithm? = Except.ok ck.toAlgKernel` with zero
refusals. For every projected kernel, `GridStructural` (and `GridStructuralUnder` for
data-dependent indirect indexing in `apply_penalty`) establishes:
1. **Ordinary grid launch existence**: `∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)`.
2. **Cross-program write-disjointness / ownership**: distinct grid programs own pairwise disjoint
   `WriteFootprint`s (`WriteFootprint.disjoint (own idx₁) (own idx₂)`).
3. **Whole-grid write frame**: in every ordinary launch, every cell outside `⋃ idx, own idx`
   retains its initial memory content (`F.mem r o = s.mem r o`).
4. **Per-program read-domain locality (opaque FP payload)**: in any two ordinary launches whose
   initial memories agree on the tight per-program `readDom idx`, every cell in `own idx` receives
   the exact same final cell — even when other blocks/rows or untouched cells differ arbitrarily. -/

namespace VeriTile.Bench.Equiv.Examples.StructuralActOpt1

open VeriTile.Triton

noncomputable section
set_option maxHeartbeats 2400000

/-! ## Section 0: Opaque-FP Structural Engine -/

/-- Structural whole-grid contract for a projected Triton kernel `k` over grid `g` with
per-program owned output footprint `own` and per-program tight input read domain `readDom`.
Makes zero claims about the numerical value stored in any floating-point cell. -/
structure GridStructural (k : Kernel) (g : Grid)
    (own readDom : GridIndex g → WriteFootprint) (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (own idx₁) (own idx₂)
  /-- Every ordinary launch preserves every cell outside the union of active owned outputs. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ own idx (r, o)) → F.mem r o = s.mem r o
  /-- Every ordinary launch's output in `own idx` depends only on initial memory inside `readDom idx`. -/
  read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Single-program structural contract: execution succeeds, writes stay inside `own`, and
any alternative memory agreeing on `readDom` produces the identical final cell on `own`. -/
def ProgramStructural (k : Kernel) (own readDom : WriteFootprint) (s : BlockState) : Prop :=
  ∃ F, exec k s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', exec k { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

/-- Master grid-lifting theorem: per-program `ProgramStructural` plus pairwise footprint
disjointness yields the full whole-grid `GridStructural` contract. -/
theorem GridStructural.ofProgram {k : Kernel} {g : Grid}
    {own readDom : GridIndex g → WriteFootprint} {s : BlockState}
    (hProg : ∀ (st : BlockState) (idx : GridIndex g),
      st.regs = s.regs → st.undef = s.undef →
      ProgramStructural k (own idx) (readDom idx) (st.withGridIndex idx))
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (own idx₁) (own idx₂)) :
    GridStructural k g own readDom s := by
  have hBase : ∀ idx : GridIndex g, ProgramStructural k (own idx) (readDom idx) (s.withGridIndex idx) :=
    fun idx => hProg s idx rfl rfl
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hBase idx).choose
      writes := own idx
      h_exec := (hBase idx).choose_spec.1
      h_writeWithin := fun r o hnot =>
        (hBase idx).choose_spec.2.1 r o hnot }
  have hFramesDisj : Kernel.GridWritesDisjoint frames := hDisj
  have hObserve : ∀ (st : BlockState) (hregs : st.regs = s.regs) (hundef : st.undef = s.undef)
      (F : BlockState) (hL : Kernel.GridLaunchedOrdinary k g st F)
      (idx : GridIndex g) (r : RegionName) (o : Nat),
      own idx (r, o) →
      F.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
    intro st hregs hundef F hL idx r o hown
    have hExecIdx : exec k (st.withGridIndex idx) = some (hProg st idx hregs hundef).choose :=
      (hProg st idx hregs hundef).choose_spec.1
    have hEqFinal : (hL.frames idx).final = (hProg st idx hregs hundef).choose :=
      Option.some.inj ((hL.frames idx).h_exec.symm.trans hExecIdx)
    by_cases hw : (hL.frames idx).writes (r, o)
    · rw [hL.observeOrdinaryCell idx r o hw, hEqFinal]
    · have hInit : st.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
        rw [← hEqFinal]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hExecJ := (hProg st j hregs hundef).choose_spec.1
        have hFrameJ := (hProg st j hregs hundef).choose_spec.2.1
        have hEqJ : (hL.frames j).final = (hProg st j hregs hundef).choose :=
          Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
        have hNotOwnJ : ¬ own j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
        rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o hNotOwnJ, BlockState.withGridIndex_mem, hInit]
      · rw [hL.observeUnwrittenCell r o hfp, hInit]
  refine ⟨⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hFramesDisj, rfl⟩⟩⟩, hDisj, ?_, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hExecJ := (hBase j).choose_spec.1
      have hFrameJ := (hBase j).choose_spec.2.1
      have hEqJ : (hL.frames j).final = (hBase j).choose :=
        Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
      rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree r o hown
    rw [hObserve { s with mem := m } rfl rfl F₂ hL₂ idx r o hown,
        hObserve s rfl rfl F₁ hL₁ idx r o hown]
    have hLoc := (hProg s idx rfl rfl).choose_spec.2.2 m (by simpa using hAgree)
    obtain ⟨F', hExec', hEq'⟩ := hLoc
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    have hExec2 : exec k ({ s.withGridIndex idx with mem := m }) =
        some (hProg { s with mem := m } idx rfl rfl).choose := by
      rw [← hSameSt]
      exact (hProg { s with mem := m } idx rfl rfl).choose_spec.1
    have hF' : (hProg { s with mem := m } idx rfl rfl).choose = F' :=
      Option.some.inj (hExec2.symm.trans hExec')
    rw [hF']
    exact hEq' r o hown

/-- Structural whole-grid contract for indirect-addressing kernels whose per-program footprint
depends on initial index metadata satisfying `validMem`. Makes zero floating-point value claims. -/
structure GridStructuralUnder (k : Kernel) (g : Grid)
    (validMem : (RegionName → Nat → MemCell) → Prop)
    (own readDom : (RegionName → Nat → MemCell) → GridIndex g → WriteFootprint)
    (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints in `s`. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (own s.mem idx₁) (own s.mem idx₂)
  /-- Every ordinary launch preserves every cell outside the union of active owned outputs. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ own s.mem idx (r, o)) → F.mem r o = s.mem r o
  /-- For any valid alternative memory agreeing with `s.mem` on `readDom s.mem idx`,
  every cell in `own s.mem idx` receives the identical final cell. -/
  read_locality : ∀ m F₁ F₂,
    validMem m →
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom s.mem idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own s.mem idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Grid-lifting theorem for indirect-addressing kernels with metadata validity `validMem`. -/
theorem GridStructuralUnder.ofProgram {k : Kernel} {g : Grid}
    {validMem : (RegionName → Nat → MemCell) → Prop}
    {own readDom : (RegionName → Nat → MemCell) → GridIndex g → WriteFootprint}
    {s : BlockState}
    (hsValid : validMem s.mem)
    (hProg : ∀ (st : BlockState) (idx : GridIndex g),
      validMem st.mem → st.regs = s.regs → st.undef = s.undef →
      ProgramStructural k (own st.mem idx) (readDom st.mem idx) (st.withGridIndex idx))
    (hDisj : ∀ m, validMem m → ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (own m idx₁) (own m idx₂))
    (hOwnAgree : ∀ m idx, (∀ r o, readDom s.mem idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own s.mem idx (r, o) → own m idx (r, o)) :
    GridStructuralUnder k g validMem own readDom s := by
  have hBase : ∀ idx : GridIndex g, ProgramStructural k (own s.mem idx) (readDom s.mem idx) (s.withGridIndex idx) :=
    fun idx => hProg s idx hsValid rfl rfl
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hBase idx).choose
      writes := own s.mem idx
      h_exec := (hBase idx).choose_spec.1
      h_writeWithin := fun r o hnot =>
        (hBase idx).choose_spec.2.1 r o hnot }
  have hFramesDisj : Kernel.GridWritesDisjoint frames := hDisj s.mem hsValid
  have hObserve : ∀ (st : BlockState) (hV : validMem st.mem)
      (hregs : st.regs = s.regs) (hundef : st.undef = s.undef)
      (F : BlockState) (hL : Kernel.GridLaunchedOrdinary k g st F)
      (idx : GridIndex g) (r : RegionName) (o : Nat),
      own st.mem idx (r, o) →
      F.mem r o = (hProg st idx hV hregs hundef).choose.mem r o := by
    intro st hV hregs hundef F hL idx r o hown
    have hExecIdx : exec k (st.withGridIndex idx) = some (hProg st idx hV hregs hundef).choose :=
      (hProg st idx hV hregs hundef).choose_spec.1
    have hEqFinal : (hL.frames idx).final = (hProg st idx hV hregs hundef).choose :=
      Option.some.inj ((hL.frames idx).h_exec.symm.trans hExecIdx)
    by_cases hw : (hL.frames idx).writes (r, o)
    · rw [hL.observeOrdinaryCell idx r o hw, hEqFinal]
    · have hInit : st.mem r o = (hProg st idx hV hregs hundef).choose.mem r o := by
        rw [← hEqFinal]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hExecJ := (hProg st j hV hregs hundef).choose_spec.1
        have hFrameJ := (hProg st j hV hregs hundef).choose_spec.2.1
        have hEqJ : (hL.frames j).final = (hProg st j hV hregs hundef).choose :=
          Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
        have hNotOwnJ : ¬ own st.mem j (r, o) := fun hownJ => hDisj st.mem hV j idx hji (r, o) hownJ hown
        rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o hNotOwnJ, BlockState.withGridIndex_mem, hInit]
      · rw [hL.observeUnwrittenCell r o hfp, hInit]
  refine ⟨⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hFramesDisj, rfl⟩⟩⟩, hDisj s.mem hsValid, ?_, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hExecJ := (hBase j).choose_spec.1
      have hFrameJ := (hBase j).choose_spec.2.1
      have hEqJ : (hL.frames j).final = (hBase j).choose :=
        Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
      rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hmValid hL₁ hL₂ idx hAgree r o hown
    have hownM : own m idx (r, o) := hOwnAgree m idx hAgree r o hown
    rw [hObserve { s with mem := m } hmValid rfl rfl F₂ hL₂ idx r o hownM,
        hObserve s hsValid rfl rfl F₁ hL₁ idx r o hown]
    have hLoc := (hProg s idx hsValid rfl rfl).choose_spec.2.2 m (by simpa using hAgree)
    obtain ⟨F', hExec', hEq'⟩ := hLoc
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    have hExec2 : exec k ({ s.withGridIndex idx with mem := m }) =
        some (hProg { s with mem := m } idx hmValid rfl rfl).choose := by
      rw [← hSameSt]
      exact (hProg { s with mem := m } idx hmValid rfl rfl).choose_spec.1
    have hF' : (hProg { s with mem := m } idx hmValid rfl rfl).choose = F' :=
      Option.some.inj (hExec2.symm.trans hExec')
    rw [hF']
    exact hEq' r o hown

/-! ### Scatter-store overwrite congruence, `PairRel` stepping engine & grid-index arithmetic -/

/-- Local `evalOp` simplification lemmas for straight-line pure expressions. -/
@[local simp] private theorem evalOp_constBool_local (b : Bool) (s : BlockState) :
    evalOp (.constBool b) s = some (Tile.scalar b) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_constInt_local (n : Int) (s : BlockState) :
    evalOp (.constInt n) s = some (Tile.scalar n) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_constFloat_local (d : FloatDType) (c : ℝ) (s : BlockState) :
    evalOp (.constFloat d c) s = some (Tile.scalar (d.ofReal c)) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_castNatToInt_local {sh : TileShape}
    (e : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt e) s = (evalOp e s).bind (fun v => some ⟨fun i => Int.ofNat (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castIntToNat_local {sh : TileShape}
    (e : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat e) s = (evalOp e s).bind (fun v => some ⟨fun i => (v.data i).toNat⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_intToReal_local {sh : TileShape}
    (e : Op .int sh) (s : BlockState) :
    evalOp (.intToReal e) s = (evalOp e s).bind (fun v => some ⟨fun i => some (v.data i : ℝ)⟩) := by
  conv_lhs => unfold evalOp
  cases evalOp e s <;> rfl

@[local simp] private theorem evalOp_ptrBase_local {d : TileDType} (r : Region d) (s : BlockState) :
    evalOp (.ptrBase r) s = some (Tile.scalar (Region.cast r, 0)) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_ptrAdd_local {a b out : TileShape}
    (bc : Broadcast a b out) (p : Op .ptr a) (o : Op .nat b) (s : BlockState) :
    evalOp (.ptrAdd bc p o) s = (do
      let vp ← evalOp p s
      let vo ← evalOp o s
      some (Tile.ptrAdd bc vp vo)) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_cos_local {sh : TileShape} (e : Op .real sh) (s : BlockState) :
    evalOp (.cos e) s = (evalOp e s).bind (fun v => some (Tile.uop WithBot.realCos v)) := by
  conv_lhs => unfold evalOp
  cases evalOp e s <;> rfl

@[local simp] private theorem evalOp_sigmoid_local {sh : TileShape} (e : Op .real sh) (s : BlockState) :
    evalOp (.sigmoid e) s = (evalOp e s).bind (fun v => some (Tile.uop WithBot.realSigmoid v)) := by
  conv_lhs => unfold evalOp
  cases evalOp e s <;> rfl

@[local simp] private theorem evalOp_libdeviceTanh_local {sh : TileShape} (e : Op .real sh) (s : BlockState) :
    evalOp (.libdeviceTanh e) s = (evalOp e s).bind (fun v => some (Tile.uop WithBot.realTanh v)) := by
  conv_lhs => unfold evalOp
  cases evalOp e s <;> rfl

@[local simp] private theorem evalOp_rand_local {sh : TileShape}
    (cfg : Random.SourceProfile) (seed : Op .int []) (offs : Op .int sh) (s : BlockState) :
    evalOp (.rand cfg seed offs) s = (do
      let vs ← evalOp seed s
      let vo ← evalOp offs s
      if cfg.inputsValid (vs.data PUnit.unit) vo.data then
        some ⟨fun i => some (Random.randReal (vs.data PUnit.unit) (vo.data i)
          cfg.offsetType.offsetWidth cfg.nRounds)⟩
      else none) := by
  conv_lhs => unfold evalOp

private theorem evalOp_rand_ex {sh : TileShape}
    (cfg : Random.SourceProfile) (seed : Op .int []) (offs : Op .int sh) (s : BlockState)
    (sv : Int) (ov : TileIndex sh → Int)
    (hs : evalOp seed s = some (Tile.scalar sv))
    (ho : evalOp offs s = some ⟨ov⟩)
    (hSeed : cfg.seedType.inRange sv = Bool.true)
    (hOff : ∀ i, cfg.offsetType.inRange (ov i) = Bool.true) :
    ∃ v, evalOp (.rand cfg seed offs) s = some v := by
  refine ⟨⟨fun i => some (Random.randReal sv (ov i) cfg.offsetType.offsetWidth cfg.nRounds)⟩, ?_⟩
  rw [evalOp_rand_local, hs, ho]
  have hv : cfg.inputsValid sv ov = Bool.true :=
    (Random.SourceProfile.inputsValid_iff _ _ _).2 ⟨hSeed, hOff⟩
  change (if cfg.inputsValid sv ov = Bool.true then _ else none) = _
  rw [if_pos hv]
  rfl

@[local simp] private theorem evalOp_negFloat_real {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .real sh (.negFloat .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => (v.data i).map (fun x => -x)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_real_real {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .real sh (.castFloat .real .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.real.cast .real (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_fp32_real {sh : TileShape}
    (e : Op .fp32 sh) (s : BlockState) :
    @evalOp .real sh (.castFloat .fp32 .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.fp32.cast .real (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_fp16_real {sh : TileShape}
    (e : Op .fp16 sh) (s : BlockState) :
    @evalOp .real sh (.castFloat .fp16 .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.fp16.cast .real (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_bf16_real {sh : TileShape}
    (e : Op .bf16 sh) (s : BlockState) :
    @evalOp .real sh (.castFloat .bf16 .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.bf16.cast .real (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_f8e4_real {sh : TileShape}
    (e : Op .f8e4 sh) (s : BlockState) :
    @evalOp .real sh (.castFloat .f8e4 .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.f8e4.cast .real (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_f8e5_real {sh : TileShape}
    (e : Op .f8e5 sh) (s : BlockState) :
    @evalOp .real sh (.castFloat .f8e5 .real e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.f8e5.cast .real (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_real_fp32 {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .fp32 sh (.castFloat .real .fp32 e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.real.cast .fp32 (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_real_fp16 {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .fp16 sh (.castFloat .real .fp16 e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.real.cast .fp16 (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_real_bf16 {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .bf16 sh (.castFloat .real .bf16 e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.real.cast .bf16 (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_real_f8e4 {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .f8e4 sh (.castFloat .real .f8e4 e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.real.cast .f8e4 (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_castFloat_real_f8e5 {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    @evalOp .f8e5 sh (.castFloat .real .f8e5 e) s =
      (evalOp e s).bind (fun v => some ⟨fun i => FloatDType.real.cast .f8e5 (v.data i)⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_where_local {d : TileDType} {sh : TileShape}
    (c : Op .bool sh) (a b : Op d sh) (s : BlockState) :
    evalOp (.where c a b) s = (do
      let vc ← evalOp c s
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.select vc va vb)) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_ne_local {dtype : TileDType} (h : ComparableDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.ne h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.ne bc vx vy)) := by
  conv_lhs => unfold evalOp
  cases evalOp x s <;> cases evalOp y s <;> rfl

@[local simp] private theorem evalOp_gt_local {dtype : TileDType} (h : ComparableDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.gt h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.gt bc vx vy)) := by
  conv_lhs => unfold evalOp
  cases evalOp x s <;> cases evalOp y s <;> rfl

@[local simp] private theorem evalOp_mod_local {dtype : TileDType} (h : IntegralDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.mod h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop h.mod bc vx vy)) := by conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_maximumFloat_real
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .real a) (y : Op .real b) (s : BlockState) :
    @evalOp .real out (.maximumFloat .real bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop (fun u v => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot u) (FloatDType.real.toWithBot v))) bc vx vy)) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_broadcast_local {dtype : TileDType} {shape : TileShape}
    (e : Op dtype []) (s : BlockState) :
    evalOp (.broadcast e shape) s = (evalOp e s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem evalOp_constFloat_fp32 (c : ℝ) (s : BlockState) :
    @evalOp .fp32 [] (.constFloat .fp32 c) s = some (Tile.scalar (FloatDType.fp32.ofReal c)) := by
  conv_lhs => unfold evalOp

@[local simp] private theorem evalOp_constFloat_real (c : ℝ) (s : BlockState) :
    @evalOp .real [] (.constFloat .real c) s = some (Tile.scalar (FloatDType.real.ofReal c)) := by
  conv_lhs => unfold evalOp

@[local simp] private theorem safeAt_constFloat_fp32 (b : RegionBounds) (s : BlockState) (c : ℝ) :
    @Op.SafeAt .fp32 [] b s (.constFloat .fp32 c) = True := by
  conv_lhs => unfold Op.SafeAt

@[local simp] private theorem safeAt_constFloat_real (b : RegionBounds) (s : BlockState) (c : ℝ) :
    @Op.SafeAt .real [] b s (.constFloat .real c) = True := by
  conv_lhs => unfold Op.SafeAt

@[local simp] private theorem evalOp_withPrecision_real {sh : TileShape}
    (p : IndexComputePrecision) (e : Op .real sh) (s : BlockState) :
    @evalOp .real sh (.withPrecision .real p e) s = evalOp e s := by
  conv_lhs => unfold evalOp
  rfl

@[local simp] private theorem safeAt_negFloat_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) :
    @Op.SafeAt .real sh b s (.negFloat .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_real_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) : @Op.SafeAt .real sh b s (.castFloat .real .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_fp32_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .fp32 sh) : @Op.SafeAt .real sh b s (.castFloat .fp32 .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_fp16_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .fp16 sh) : @Op.SafeAt .real sh b s (.castFloat .fp16 .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_bf16_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .bf16 sh) : @Op.SafeAt .real sh b s (.castFloat .bf16 .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_f8e4_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .f8e4 sh) : @Op.SafeAt .real sh b s (.castFloat .f8e4 .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_f8e5_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .f8e5 sh) : @Op.SafeAt .real sh b s (.castFloat .f8e5 .real e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_real_fp32 (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) : @Op.SafeAt .fp32 sh b s (.castFloat .real .fp32 e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_real_fp16 (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) : @Op.SafeAt .fp16 sh b s (.castFloat .real .fp16 e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_real_bf16 (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) : @Op.SafeAt .bf16 sh b s (.castFloat .real .bf16 e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_real_f8e4 (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) : @Op.SafeAt .f8e4 sh b s (.castFloat .real .f8e4 e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_castFloat_real_f8e5 (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (e : Op .real sh) : @Op.SafeAt .f8e5 sh b s (.castFloat .real .f8e5 e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_withPrecision_real (b : RegionBounds) (s : BlockState) {sh : TileShape}
    (p : IndexComputePrecision) (e : Op .real sh) :
    @Op.SafeAt .real sh b s (.withPrecision .real p e) = Op.SafeAt b s e := by
  conv_lhs => unfold Op.SafeAt
  rfl

@[local simp] private theorem safeAt_maximumFloat_real (b : RegionBounds) (s : BlockState)
    {a c out : TileShape} (bc : Broadcast a c out) (x : Op .real a) (y : Op .real c) :
    @Op.SafeAt .real out b s (.maximumFloat .real bc x y) = (Op.SafeAt b s x ∧ Op.SafeAt b s y) := by
  conv_lhs => unfold Op.SafeAt
  rfl

/-- Clean non-looping pointer-addition equality for scalar base `(r, base)` + vector offsets. -/
private theorem ptrAdd_scalarL_eq {B : Nat} (r : RegionName) (base : Nat) (v : Tile .nat [B]) :
    Tile.ptrAdd Broadcast.scalarL (Tile.scalar (r, base)) v =
      ⟨fun i => (r, base + v.data i)⟩ := rfl

private theorem ptrAdd_scalarL_zero_eq {B : Nat} (r : RegionName) (v : Tile .nat [B]) :
    Tile.ptrAdd Broadcast.scalarL (Tile.scalar (r, 0)) v =
      ⟨fun i => (r, v.data i)⟩ := by
  change (⟨fun i => (r, 0 + v.data i)⟩ : Tile .ptr [B]) = ⟨fun i => (r, v.data i)⟩
  congr 1; funext i; exact Prod.ext rfl (Nat.zero_add _)

private theorem stepStmts_append_local :
    ∀ (l₁ l₂ : List Stmt) (s : BlockState),
      stepStmts (l₁ ++ l₂) s = (stepStmts l₁ s).bind (stepStmts l₂)
  | [], _, _ => by simp only [List.nil_append, stepStmts.nil, Option.bind_some]
  | st :: tl, l₂, s => by
      rw [List.cons_append]
      cases h : stepStmt st s with
      | none =>
          rw [stepStmts.cons_none h, stepStmts.cons_none h]; rfl
      | some s' =>
          rw [stepStmts.cons_some h, stepStmts.cons_some h]
          exact stepStmts_append_local tl l₂ s'

/-- Any cell actively written by a masked typed scatter receives identical memory content
regardless of the two states' initial memories. -/
private theorem foldl_writeMemTyped_hit_congr {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s₁ s₂ : BlockState) (r : RegionName) (o : Nat),
      (∃ i ∈ l, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o) →
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₁).mem r o =
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₂).mem r o
  | [], _, _, _, _, ⟨_, hmem, _⟩ => by cases hmem
  | hd :: tl, s₁, s₂, r, o, hhit => by
      rw [List.foldl_cons, List.foldl_cons]
      by_cases htl : ∃ i ∈ tl, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o
      · exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active tl _ _ r o htl
      · rcases hhit with ⟨i, hi, hact, hreg, hoff⟩
        have hihd : i = hd := (List.mem_cons.mp hi).resolve_right
          (fun hmem => htl ⟨i, hmem, hact, hreg, hoff⟩)
        subst hihd; subst hreg; subst hoff
        rw [if_pos hact, if_pos hact]
        have hPres : ∀ (s : BlockState),
            (tl.foldl (fun acc k =>
                if active k then acc.writeMemTyped dtype (regionFn k) (offsetFn k) (valueFn k)
                else acc) s).mem (regionFn i) (offsetFn i) = s.mem (regionFn i) (offsetFn i) := by
          intro s
          have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
            (P := fun a => a ≠ (regionFn i, offsetFn i))
            dtype regionFn offsetFn valueFn active tl s
            (fun k hk hka heq => htl ⟨k, hk, hka, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
          exact (hw (regionFn i) (offsetFn i) (fun h => h rfl)).symm
        rw [hPres, hPres]
        cases dtype <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]

/-- Two sequential masked typed scatters produce identical final memory at any cell hit by
either scatter, even if their target regions coincide. -/
private theorem two_stores_hit_congr {α : Type} (d₁ d₂ : TileDType)
    (reg₁ reg₂ : α → RegionName) (off₁ off₂ : α → Nat)
    (val₁ : α → TileCarrier d₁) (val₂ : α → TileCarrier d₂)
    (act₁ act₂ : α → Bool) (l : List α) (s₁ s₂ : BlockState) (r : RegionName) (o : Nat)
    (hhit : (∃ i ∈ l, act₁ i = Bool.true ∧ reg₁ i = r ∧ off₁ i = o) ∨
            (∃ i ∈ l, act₂ i = Bool.true ∧ reg₂ i = r ∧ off₂ i = o)) :
    let step₁ (s : BlockState) :=
      l.foldl (fun acc i => if act₁ i then acc.writeMemTyped d₁ (reg₁ i) (off₁ i) (val₁ i) else acc) s
    let step₂ (s : BlockState) :=
      l.foldl (fun acc i => if act₂ i then acc.writeMemTyped d₂ (reg₂ i) (off₂ i) (val₂ i) else acc) s
    (step₂ (step₁ s₁)).mem r o = (step₂ (step₁ s₂)).mem r o := by
  intro step₁ step₂
  by_cases h2 : ∃ i ∈ l, act₂ i = Bool.true ∧ reg₂ i = r ∧ off₂ i = o
  · exact foldl_writeMemTyped_hit_congr d₂ reg₂ off₂ val₂ act₂ l (step₁ s₁) (step₁ s₂) r o h2
  · have h1 : ∃ i ∈ l, act₁ i = Bool.true ∧ reg₁ i = r ∧ off₁ i = o := hhit.resolve_right h2
    have hPres : ∀ s : BlockState, (step₂ s).mem r o = s.mem r o := by
      intro s
      have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
        (P := fun a => a ≠ (r, o)) d₂ reg₂ off₂ val₂ act₂ l s
        (fun k hk hka heq => h2 ⟨k, hk, hka, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
      exact (hw r o (fun h => h rfl)).symm
    rw [hPres, hPres]
    exact foldl_writeMemTyped_hit_congr d₁ reg₁ off₁ val₁ act₁ l s₁ s₂ r o h1

/-- Three sequential masked typed scatters produce identical final memory at any cell hit by
any of the three scatters. -/
private theorem three_stores_hit_congr {α : Type} (d₁ d₂ d₃ : TileDType)
    (reg₁ reg₂ reg₃ : α → RegionName) (off₁ off₂ off₃ : α → Nat)
    (val₁ : α → TileCarrier d₁) (val₂ : α → TileCarrier d₂) (val₃ : α → TileCarrier d₃)
    (act₁ act₂ act₃ : α → Bool) (l : List α) (s₁ s₂ : BlockState) (r : RegionName) (o : Nat)
    (hhit : ((∃ i ∈ l, act₁ i = Bool.true ∧ reg₁ i = r ∧ off₁ i = o) ∨
             (∃ i ∈ l, act₂ i = Bool.true ∧ reg₂ i = r ∧ off₂ i = o)) ∨
            (∃ i ∈ l, act₃ i = Bool.true ∧ reg₃ i = r ∧ off₃ i = o)) :
    let step₁ (s : BlockState) :=
      l.foldl (fun acc i => if act₁ i then acc.writeMemTyped d₁ (reg₁ i) (off₁ i) (val₁ i) else acc) s
    let step₂ (s : BlockState) :=
      l.foldl (fun acc i => if act₂ i then acc.writeMemTyped d₂ (reg₂ i) (off₂ i) (val₂ i) else acc) s
    let step₃ (s : BlockState) :=
      l.foldl (fun acc i => if act₃ i then acc.writeMemTyped d₃ (reg₃ i) (off₃ i) (val₃ i) else acc) s
    (step₃ (step₂ (step₁ s₁))).mem r o = (step₃ (step₂ (step₁ s₂))).mem r o := by
  intro step₁ step₂ step₃
  by_cases h3 : ∃ i ∈ l, act₃ i = Bool.true ∧ reg₃ i = r ∧ off₃ i = o
  · exact foldl_writeMemTyped_hit_congr d₃ reg₃ off₃ val₃ act₃ l (step₂ (step₁ s₁)) (step₂ (step₁ s₂)) r o h3
  · have h12 := hhit.resolve_right h3
    have hPres : ∀ s : BlockState, (step₃ s).mem r o = s.mem r o := by
      intro s
      have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
        (P := fun a => a ≠ (r, o)) d₃ reg₃ off₃ val₃ act₃ l s
        (fun k hk hka heq => h3 ⟨k, hk, hka, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
      exact (hw r o (fun h => h rfl)).symm
    rw [hPres, hPres]
    exact two_stores_hit_congr d₁ d₂ reg₁ reg₂ off₁ off₂ val₁ val₂ act₁ act₂ l s₁ s₂ r o h12

/-- Two sequential masked typed scatters keep all writes within `P`. -/
private theorem two_stores_writeWithin {α : Type} {P : WriteFootprint}
    (d₁ d₂ : TileDType) (reg₁ reg₂ : α → RegionName) (off₁ off₂ : α → Nat)
    (val₁ : α → TileCarrier d₁) (val₂ : α → TileCarrier d₂)
    (act₁ act₂ : α → Bool) (l : List α) (s : BlockState)
    (h₁ : ∀ i ∈ l, act₁ i = Bool.true → P (reg₁ i, off₁ i))
    (h₂ : ∀ i ∈ l, act₂ i = Bool.true → P (reg₂ i, off₂ i)) :
    let step₁ := l.foldl (fun acc i => if act₁ i then acc.writeMemTyped d₁ (reg₁ i) (off₁ i) (val₁ i) else acc) s
    let step₂ := l.foldl (fun acc i => if act₂ i then acc.writeMemTyped d₂ (reg₂ i) (off₂ i) (val₂ i) else acc) step₁
    BlockState.WriteWithin P s step₂ := by
  intro step₁ step₂ r o hnot
  have hw1 := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := P) d₁ reg₁ off₁ val₁ act₁ l s h₁ r o hnot
  have hw2 := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := P) d₂ reg₂ off₂ val₂ act₂ l step₁ h₂ r o hnot
  exact hw1.trans hw2

/-- Three sequential masked typed scatters keep all writes within `P`. -/
private theorem three_stores_writeWithin {α : Type} {P : WriteFootprint}
    (d₁ d₂ d₃ : TileDType) (reg₁ reg₂ reg₃ : α → RegionName) (off₁ off₂ off₃ : α → Nat)
    (val₁ : α → TileCarrier d₁) (val₂ : α → TileCarrier d₂) (val₃ : α → TileCarrier d₃)
    (act₁ act₂ act₃ : α → Bool) (l : List α) (s : BlockState)
    (h₁ : ∀ i ∈ l, act₁ i = Bool.true → P (reg₁ i, off₁ i))
    (h₂ : ∀ i ∈ l, act₂ i = Bool.true → P (reg₂ i, off₂ i))
    (h₃ : ∀ i ∈ l, act₃ i = Bool.true → P (reg₃ i, off₃ i)) :
    let step₁ := l.foldl (fun acc i => if act₁ i then acc.writeMemTyped d₁ (reg₁ i) (off₁ i) (val₁ i) else acc) s
    let step₂ := l.foldl (fun acc i => if act₂ i then acc.writeMemTyped d₂ (reg₂ i) (off₂ i) (val₂ i) else acc) step₁
    let step₃ := l.foldl (fun acc i => if act₃ i then acc.writeMemTyped d₃ (reg₃ i) (off₃ i) (val₃ i) else acc) step₂
    BlockState.WriteWithin P s step₃ := by
  intro step₁ step₂ step₃ r o hnot
  have hw12 := two_stores_writeWithin (P := P) d₁ d₂ reg₁ reg₂ off₁ off₂ val₁ val₂ act₁ act₂ l s h₁ h₂ r o hnot
  have hw3 := BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := P) d₃ reg₃ off₃ val₃ act₃ l step₂ h₃ r o hnot
  exact hw12.trans hw3

/-- Masked typed scatter fold preserves all non-memory fields of `BlockState`. -/
private theorem foldl_writeMemTyped_nonmem {α : Type} (d : TileDType)
    (reg : α → RegionName) (off : α → Nat) (val : α → TileCarrier d) (act : α → Bool) :
    ∀ (l : List α) (s : BlockState),
      let r := l.foldl (fun acc i => if act i then acc.writeMemTyped d (reg i) (off i) (val i) else acc) s
      r.regs = s.regs ∧ r.pids = s.pids ∧ r.undef = s.undef ∧ r.numPids = s.numPids
  | [], _ => ⟨rfl, rfl, rfl, rfl⟩
  | hd :: tl, s => by
      dsimp only [List.foldl_cons]
      cases hact : act hd
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact foldl_writeMemTyped_nonmem d reg off val act tl s
      · simp only [↓reduceIte]
        have h := foldl_writeMemTyped_nonmem d reg off val act tl (s.writeMemTyped d (reg hd) (off hd) (val hd))
        refine ⟨h.1.trans ?_, h.2.1.trans ?_, h.2.2.1.trans ?_, h.2.2.2.trans ?_⟩
        · cases d <;> rfl
        · cases d <;> rfl
        · cases d <;> rfl
        · cases d <;> rfl

/-- Zero bounds map: its `Window` is empty, making `SafeAt zeroBounds` hold for all load-free ops. -/
private def zeroBounds : RegionBounds := fun _ => 0

private theorem agreeOn_zeroBounds (s : BlockState) (m : RegionName → Nat → MemCell) :
    s.AgreeOn zeroBounds.Window { s with mem := m } :=
  ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), rfl, rfl, rfl, rfl⟩

/-- Pure (load-free) evaluation is independent of `s.mem`, reusing `evalOp_agreeOn`. -/
private theorem evalOp_mem_irrel {d : TileDType} {sh : TileShape}
    (e : Op d sh) (s : BlockState) (m : RegionName → Nat → MemCell)
    (hsafe : e.SafeAt zeroBounds s) :
    evalOp e { s with mem := m } = evalOp e s :=
  (evalOp_agreeOn zeroBounds e s { s with mem := m } (agreeOn_zeroBounds s m) hsafe).symm

/-- Statement-list version of `ProgramStructural`, enabling modular opaque-FP stepping. -/
private def PairRel (own readDom : WriteFootprint) (stmts : List Stmt) (s : BlockState) : Prop :=
  ∃ F, stepStmts stmts s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', stepStmts stmts { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

/-- Transport `PairRel` along a state-universal `stepStmts` equivalence. -/
private theorem PairRel.of_stepStmts_eq {own readDom : WriteFootprint}
    {stmts₁ stmts₂ : List Stmt} {s : BlockState}
    (heq : ∀ st, stepStmts stmts₁ st = stepStmts stmts₂ st)
    (h : PairRel own readDom stmts₂ s) :
    PairRel own readDom stmts₁ s := by
  obtain ⟨F, hF, hW, hLoc⟩ := h
  refine ⟨F, (heq s).trans hF, hW, fun m hA => ?_⟩
  obtain ⟨F', hF', hEq⟩ := hLoc m hA
  exact ⟨F', (heq { s with mem := m }).trans hF', hEq⟩

private theorem stepStmts_drop_trailing_ifFalse (s1 s2 : Stmt) (b : List Stmt) (st : BlockState) :
    stepStmts [s1, s2, .ifThen (.constBool Bool.false) b] st = stepStmts [s1, s2] st := by
  rw [show [s1, s2, .ifThen (.constBool Bool.false) b] = [s1, s2] ++ [.ifThen (.constBool Bool.false) b] from rfl]
  rw [stepStmts_append_local]
  cases stepStmts [s1, s2] st with
  | none => rfl
  | some st' => simp [stepStmts, stepStmt, evalOp_constBool_local]

private theorem stepStmts_flat_trailing_ifTrue (s1 s2 : Stmt) (b : List Stmt) (st : BlockState) :
    stepStmts [s1, s2, .ifThen (.constBool Bool.true) b] st = stepStmts ([s1, s2] ++ b) st := by
  rw [show [s1, s2, .ifThen (.constBool Bool.true) b] = [s1, s2] ++ [.ifThen (.constBool Bool.true) b] from rfl]
  rw [stepStmts_append_local, stepStmts_append_local]
  cases stepStmts [s1, s2] st with
  | none => rfl
  | some st' =>
      simp [stepStmts, stepStmt, evalOp_constBool_local]
      cases stepStmts b st' <;> rfl

/-- Step a load-free `.assign` with an explicit value `v`. -/
private theorem PairRel.assign_pure {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {v : Tile d sh}
    (hsafe : e.SafeAt zeroBounds s)
    (hv : evalOp e s = some v)
    (hrest : PairRel own readDom rest (s.setReg nm d sh v)) :
    PairRel own readDom (.assign d sh nm e :: rest) s := by
  obtain ⟨F, hF, hW, hLoc⟩ := hrest
  refine ⟨F, ?_, hW, ?_⟩
  · rw [stepStmts.cons_some (by simp [stepStmt, hv]; rfl)]
    exact hF
  · intro m hAgree
    obtain ⟨F', hF', hEq⟩ := hLoc m hAgree
    refine ⟨F', ?_, hEq⟩
    have hvm : evalOp e { s with mem := m } = some v := by
      rw [evalOp_mem_irrel e s m hsafe, hv]
    rw [stepStmts.cons_some (by simp [stepStmt, hvm]; rfl)]
    exact hF'

/-- Step a load-free `.assign` whose opaque value `v` is never inspected (zero FP formula exposure!). -/
private theorem PairRel.assign_pure_ex {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState}
    (hsafe : e.SafeAt zeroBounds s)
    (hv : ∃ v, evalOp e s = some v)
    (hrest : ∀ v, evalOp e s = some v → PairRel own readDom rest (s.setReg nm d sh v)) :
    PairRel own readDom (.assign d sh nm e :: rest) s := by
  obtain ⟨v, hveq⟩ := hv
  exact PairRel.assign_pure hsafe hveq (hrest v hveq)

/-- Step a memory-reading `.assign` when `readDom`-agreement preserves its evaluated tile. -/
private theorem PairRel.assign_load {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {v : Tile d sh}
    (hv : evalOp e s = some v)
    (hvm : ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) → evalOp e { s with mem := m } = some v)
    (hrest : PairRel own readDom rest (s.setReg nm d sh v)) :
    PairRel own readDom (.assign d sh nm e :: rest) s := by
  obtain ⟨F, hF, hW, hLoc⟩ := hrest
  refine ⟨F, ?_, hW, ?_⟩
  · rw [stepStmts.cons_some (by simp [stepStmt, hv]; rfl)]
    exact hF
  · intro m hAgree
    obtain ⟨F', hF', hEq⟩ := hLoc m hAgree
    refine ⟨F', ?_, hEq⟩
    rw [stepStmts.cons_some (by simp [stepStmt, hvm m hAgree]; rfl)]
    exact hF'

/-- Combined `.assign` + masked pointer load (`.mask`). -/
private theorem PairRel.assign_load_ptr_mask {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName}
    {ptr : Op .ptr sh} {mask : Op .bool sh} {pad : PaddingOption} {rest : List Stmt}
    {s : BlockState} {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    (hpS : ptr.SafeAt zeroBounds s) (hmS : mask.SafeAt zeroBounds s)
    (hp : evalOp ptr s = some ptrs) (hm : evalOp mask s = some masks)
    (hIn : ∀ i, masks.data i = Bool.true → readDom (ptrs.data i))
    (hrest : ∀ v, evalOp (.load d (.ptr ptr) (.mask mask) pad) s = some v →
      PairRel own readDom rest (s.setReg nm d sh v)) :
    PairRel own readDom (.assign d sh nm (.load d (.ptr ptr) (.mask mask) pad) :: rest) s := by
  have hev : ∀ st : BlockState,
      evalOp ptr st = some ptrs → evalOp mask st = some masks → st.undef = s.undef →
      evalOp (.load d (.ptr ptr) (.mask mask) pad) st =
        some ⟨fun i =>
          if masks.data i then st.readMemValue d (ptrs.data i).1 (ptrs.data i).2
          else match d with
            | .real => some (s.undef (ptrs.data i).1 (ptrs.data i).2)
            | .fp32 => FloatDType.fp32.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)
            | .fp16 => FloatDType.fp16.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)
            | .bf16 => FloatDType.bf16.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)
            | .f8e4 => FloatDType.f8e4.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)
            | .f8e5 => FloatDType.f8e5.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)
            | dtype => BlockState.defaultCarrier dtype⟩ := by
    intro st hp' hm' hu
    simp only [evalOp, hp', hm', hu]
    cases d <;> rfl
  have hv := hev s hp hm rfl
  refine PairRel.assign_load hv (fun m hAgree => ?_) (hrest _ hv)
  have hp' : evalOp ptr { s with mem := m } = some ptrs := by rw [evalOp_mem_irrel _ _ _ hpS, hp]
  have hm' : evalOp mask { s with mem := m } = some masks := by rw [evalOp_mem_irrel _ _ _ hmS, hm]
  rw [hev { s with mem := m } hp' hm' rfl]
  congr 1; congr 1; funext i
  by_cases hi : masks.data i = Bool.true
  · simp only [hi, ↓reduceIte]
    exact BlockState.readMemValue_congr d (hAgree _ _ (hIn i hi))
  · simp [hi]

/-- Combined `.assign` + masked pointer load with fallback (`.maskOther`). -/
private theorem PairRel.assign_load_ptr_maskOther {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName}
    {ptr : Op .ptr sh} {mask : Op .bool sh} {other : Op d sh} {pad : PaddingOption} {rest : List Stmt}
    {s : BlockState} {ptrs : Tile .ptr sh} {masks : Tile .bool sh} {oth : Tile d sh}
    (hpS : ptr.SafeAt zeroBounds s) (hmS : mask.SafeAt zeroBounds s) (hoS : other.SafeAt zeroBounds s)
    (hp : evalOp ptr s = some ptrs) (hm : evalOp mask s = some masks) (ho : evalOp other s = some oth)
    (hIn : ∀ i, masks.data i = Bool.true → readDom (ptrs.data i))
    (hrest : PairRel own readDom rest (s.setReg nm d sh ⟨fun i =>
      if masks.data i then s.readMemValue d (ptrs.data i).1 (ptrs.data i).2 else oth.data i⟩)) :
    PairRel own readDom (.assign d sh nm (.load d (.ptr ptr) (.maskOther mask other) pad) :: rest) s := by
  have hev : ∀ st : BlockState,
      evalOp ptr st = some ptrs → evalOp mask st = some masks → evalOp other st = some oth →
      evalOp (.load d (.ptr ptr) (.maskOther mask other) pad) st =
        some ⟨fun i =>
          if masks.data i then st.readMemValue d (ptrs.data i).1 (ptrs.data i).2
          else oth.data i⟩ := by
    intro st hp' hm' ho'; simp [evalOp, hp', hm', ho']
  refine PairRel.assign_load (hev s hp hm ho) (fun m hAgree => ?_) hrest
  have hp' : evalOp ptr { s with mem := m } = some ptrs := by rw [evalOp_mem_irrel _ _ _ hpS, hp]
  have hm' : evalOp mask { s with mem := m } = some masks := by rw [evalOp_mem_irrel _ _ _ hmS, hm]
  have ho' : evalOp other { s with mem := m } = some oth := by rw [evalOp_mem_irrel _ _ _ hoS, ho]
  rw [hev { s with mem := m } hp' hm' ho']
  congr 1; congr 1; funext i
  by_cases hi : masks.data i = Bool.true
  · simp only [hi, ↓reduceIte]
    exact BlockState.readMemValue_congr d (hAgree _ _ (hIn i hi))
  · simp [hi]

/-- Opaque-value variant of `assign_load_ptr_maskOther` (keeps loaded FP tiles opaque as variables
so downstream `simp` calls stay fast and never expand nested `readMemValue` expressions). -/
private theorem PairRel.assign_load_ptr_maskOther_ex {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName}
    {ptr : Op .ptr sh} {mask : Op .bool sh} {other : Op d sh} {pad : PaddingOption} {rest : List Stmt}
    {s : BlockState} {ptrs : Tile .ptr sh} {masks : Tile .bool sh} {oth : Tile d sh}
    (hpS : ptr.SafeAt zeroBounds s) (hmS : mask.SafeAt zeroBounds s) (hothS : other.SafeAt zeroBounds s)
    (hp : evalOp ptr s = some ptrs) (hm : evalOp mask s = some masks) (hoth : evalOp other s = some oth)
    (hIn : ∀ i, masks.data i = Bool.true → readDom (ptrs.data i))
    (hrest : ∀ v, PairRel own readDom rest (s.setReg nm d sh v)) :
    PairRel own readDom (.assign d sh nm (.load d (.ptr ptr) (.maskOther mask other) pad) :: rest) s :=
  PairRel.assign_load_ptr_maskOther hpS hmS hothS hp hm hoth hIn (hrest _)

/-- Combined `.assign` + unmasked region load (`.none`). -/
private theorem PairRel.assign_load_region_none {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName}
    {reg : Region d} {off : Op .nat sh} {pad : PaddingOption} {rest : List Stmt}
    {s : BlockState} {offs : Tile .nat sh}
    (hoS : off.SafeAt zeroBounds s) (ho : evalOp off s = some offs)
    (hIn : ∀ i, readDom (Region.cast reg, offs.data i))
    (hrest : PairRel own readDom rest (s.setReg nm d sh ⟨fun i =>
      s.readMemValue d (Region.cast reg) (offs.data i)⟩)) :
    PairRel own readDom (.assign d sh nm (.load d (.region reg off) .none pad) :: rest) s := by
  have hev : ∀ st : BlockState, evalOp off st = some offs →
      evalOp (.load d (.region reg off) .none pad) st =
        some ⟨fun i => st.readMemValue d (Region.cast reg) (offs.data i)⟩ := by
    intro st ho'; simp [evalOp, ho']
  refine PairRel.assign_load (hev s ho) (fun m hAgree => ?_) hrest
  have ho' : evalOp off { s with mem := m } = some offs := by rw [evalOp_mem_irrel _ _ _ hoS, ho]
  rw [hev { s with mem := m } ho']
  congr 1; congr 1; funext i
  exact BlockState.readMemValue_congr d (hAgree _ _ (hIn i))

/-- Combined `.assign` + masked region load (`.mask`). -/
private theorem PairRel.assign_load_region_mask {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName}
    {reg : Region d} {off : Op .nat sh} {mask : Op .bool sh} {pad : PaddingOption} {rest : List Stmt}
    {s : BlockState} {offs : Tile .nat sh} {masks : Tile .bool sh}
    (hoS : off.SafeAt zeroBounds s) (hmS : mask.SafeAt zeroBounds s)
    (ho : evalOp off s = some offs) (hm : evalOp mask s = some masks)
    (hIn : ∀ i, masks.data i = Bool.true → readDom (Region.cast reg, offs.data i))
    (hrest : ∀ v, evalOp (.load d (.region reg off) (.mask mask) pad) s = some v →
      PairRel own readDom rest (s.setReg nm d sh v)) :
    PairRel own readDom (.assign d sh nm (.load d (.region reg off) (.mask mask) pad) :: rest) s := by
  have hev : ∀ st : BlockState,
      evalOp off st = some offs → evalOp mask st = some masks → st.undef = s.undef →
      evalOp (.load d (.region reg off) (.mask mask) pad) st =
        some ⟨fun i =>
          if masks.data i then st.readMemValue d (Region.cast reg) (offs.data i)
          else match d with
            | .real => some (s.undef (Region.cast reg) (offs.data i))
            | .fp32 => FloatDType.fp32.ofReal (s.undef (Region.cast reg) (offs.data i))
            | .fp16 => FloatDType.fp16.ofReal (s.undef (Region.cast reg) (offs.data i))
            | .bf16 => FloatDType.bf16.ofReal (s.undef (Region.cast reg) (offs.data i))
            | .f8e4 => FloatDType.f8e4.ofReal (s.undef (Region.cast reg) (offs.data i))
            | .f8e5 => FloatDType.f8e5.ofReal (s.undef (Region.cast reg) (offs.data i))
            | dtype => BlockState.defaultCarrier dtype⟩ := by
    intro st ho' hm' hu
    simp only [evalOp, ho', hm', hu]
    cases d <;> rfl
  have hv := hev s ho hm rfl
  refine PairRel.assign_load hv (fun m hAgree => ?_) (hrest _ hv)
  have ho' : evalOp off { s with mem := m } = some offs := by rw [evalOp_mem_irrel _ _ _ hoS, ho]
  have hm' : evalOp mask { s with mem := m } = some masks := by rw [evalOp_mem_irrel _ _ _ hmS, hm]
  rw [hev { s with mem := m } ho' hm' rfl]
  congr 1; congr 1; funext i
  by_cases hi : masks.data i = Bool.true
  · simp only [hi, ↓reduceIte]
    exact BlockState.readMemValue_congr d (hAgree _ _ (hIn i hi))
  · simp [hi]

/-- Combined `.assign` + masked region load with fallback (`.maskOther`). -/
private theorem PairRel.assign_load_region_maskOther {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {nm : RegName}
    {reg : Region d} {off : Op .nat sh} {mask : Op .bool sh} {other : Op d sh} {pad : PaddingOption} {rest : List Stmt}
    {s : BlockState} {offs : Tile .nat sh} {masks : Tile .bool sh} {oth : Tile d sh}
    (hoS : off.SafeAt zeroBounds s) (hmS : mask.SafeAt zeroBounds s) (hothS : other.SafeAt zeroBounds s)
    (ho : evalOp off s = some offs) (hm : evalOp mask s = some masks) (hoth : evalOp other s = some oth)
    (hIn : ∀ i, masks.data i = Bool.true → readDom (Region.cast reg, offs.data i))
    (hrest : PairRel own readDom rest (s.setReg nm d sh ⟨fun i =>
      if masks.data i then s.readMemValue d (Region.cast reg) (offs.data i) else oth.data i⟩)) :
    PairRel own readDom (.assign d sh nm (.load d (.region reg off) (.maskOther mask other) pad) :: rest) s := by
  have hev : ∀ st : BlockState,
      evalOp off st = some offs → evalOp mask st = some masks → evalOp other st = some oth →
      evalOp (.load d (.region reg off) (.maskOther mask other) pad) st =
        some ⟨fun i =>
          if masks.data i then st.readMemValue d (Region.cast reg) (offs.data i)
          else oth.data i⟩ := by
    intro st ho' hm' hoth'; simp [evalOp, ho', hm', hoth']
  refine PairRel.assign_load (hev s ho hm hoth) (fun m hAgree => ?_) hrest
  have ho' : evalOp off { s with mem := m } = some offs := by rw [evalOp_mem_irrel _ _ _ hoS, ho]
  have hm' : evalOp mask { s with mem := m } = some masks := by rw [evalOp_mem_irrel _ _ _ hmS, hm]
  have hoth' : evalOp other { s with mem := m } = some oth := by rw [evalOp_mem_irrel _ _ _ hothS, hoth]
  rw [hev { s with mem := m } ho' hm' hoth']
  congr 1; congr 1; funext i
  by_cases hi : masks.data i = Bool.true
  · simp only [hi, ↓reduceIte]
    exact BlockState.readMemValue_congr d (hAgree _ _ (hIn i hi))
  · simp [hi]

/-- Step a compile-time `ifThen (.constBool b)` by flattening the selected branch. -/
private theorem PairRel.ifThen_const {own readDom : WriteFootprint}
    {b : Bool} {body rest : List Stmt} {s : BlockState}
    (h : if b = Bool.true then PairRel own readDom (body ++ rest) s
         else PairRel own readDom rest s) :
    PairRel own readDom (.ifThen (.constBool b) body :: rest) s := by
  have hStep : ∀ st : BlockState,
      stepStmts (.ifThen (.constBool b) body :: rest) st =
        if b = Bool.true then stepStmts (body ++ rest) st else stepStmts rest st := by
    intro st
    conv_lhs => unfold stepStmts
    cases b
    · simp [stepStmt]
    · simp only [stepStmt, evalOp_constBool_local, ↓reduceIte]
      rw [stepStmts_append_local]
      cases stepStmts body st <;> rfl
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte] at h
    obtain ⟨F, hF, hW, hLoc⟩ := h
    refine ⟨F, by rw [hStep]; exact hF, hW, fun m hA => ?_⟩
    obtain ⟨F', hF', hEq⟩ := hLoc m hA
    exact ⟨F', by rw [hStep]; exact hF', hEq⟩
  · simp only [↓reduceIte] at h
    obtain ⟨F, hF, hW, hLoc⟩ := h
    refine ⟨F, by rw [hStep]; exact hF, hW, fun m hA => ?_⟩
    obtain ⟨F', hF', hEq⟩ := hLoc m hA
    exact ⟨F', by rw [hStep]; exact hF', hEq⟩

/-- Step a compile-time `ifThenElse (.constBool b)` by flattening the selected branch. -/
private theorem PairRel.ifThenElse_const {own readDom : WriteFootprint}
    {b : Bool} {tb eb rest : List Stmt} {s : BlockState}
    (h : if b = Bool.true then PairRel own readDom (tb ++ rest) s
         else PairRel own readDom (eb ++ rest) s) :
    PairRel own readDom (.ifThenElse (.constBool b) tb eb :: rest) s := by
  have hStep : ∀ st : BlockState,
      stepStmts (.ifThenElse (.constBool b) tb eb :: rest) st =
        if b = Bool.true then stepStmts (tb ++ rest) st else stepStmts (eb ++ rest) st := by
    intro st
    conv_lhs => unfold stepStmts
    cases b
    · simp only [stepStmt, evalOp_constBool_local, Bool.false_eq_true, ↓reduceIte]
      rw [stepStmts_append_local]
      cases stepStmts eb st <;> rfl
    · simp only [stepStmt, evalOp_constBool_local, ↓reduceIte]
      rw [stepStmts_append_local]
      cases stepStmts tb st <;> rfl
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte] at h
    obtain ⟨F, hF, hW, hLoc⟩ := h
    refine ⟨F, by rw [hStep]; exact hF, hW, fun m hA => ?_⟩
    obtain ⟨F', hF', hEq⟩ := hLoc m hA
    exact ⟨F', by rw [hStep]; exact hF', hEq⟩
  · simp only [↓reduceIte] at h
    obtain ⟨F, hF, hW, hLoc⟩ := h
    refine ⟨F, by rw [hStep]; exact hF, hW, fun m hA => ?_⟩
    obtain ⟨F', hF', hEq⟩ := hLoc m hA
    exact ⟨F', by rw [hStep]; exact hF', hEq⟩

/-- Single final masked pointer `.store` (with load-free value, pointer, and mask operands). -/
private theorem PairRel.store_ptr_mask_last {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {val : Op d sh} {mask : Op .bool sh}
    {s : BlockState} {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    (hptrSafe : ptr.SafeAt zeroBounds s)
    (hvalSafe : val.SafeAt zeroBounds s)
    (hmaskSafe : mask.SafeAt zeroBounds s)
    (hptr : evalOp ptr s = some ptrs)
    (hval : ∃ v, evalOp val s = some v)
    (hmask : evalOp mask s = some masks)
    (hWithin : ∀ i, masks.data i = Bool.true → own (ptrs.data i))
    (hCover : ∀ r o, own (r, o) → ∃ i, masks.data i = Bool.true ∧ (ptrs.data i).1 = r ∧ (ptrs.data i).2 = o) :
    PairRel own readDom [.store d sh (.ptr ptr) val (.mask mask)] s := by
  obtain ⟨v, hv⟩ := hval
  have hStepOne : ∀ st : BlockState,
      evalOp ptr st = some ptrs → evalOp val st = some v → evalOp mask st = some masks →
      stepStmts [.store d sh (.ptr ptr) val (.mask mask)] st =
        some ((TileShape.allIndices sh).foldl
          (fun acc i =>
            if masks.data i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (v.data i)
            else acc) st) := by
    intro st hp hv' hm
    rw [stepStmts.cons_some (by simp [stepStmt, hp, hv', hm]; rfl), stepStmts.nil]
  refine ⟨_, hStepOne s hptr hv hmask, ?_, ?_⟩
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) d
      (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2) (fun i => v.data i) (fun i => masks.data i)
      (TileShape.allIndices sh) s (fun i _ ha => hWithin i ha)
  · intro m _
    have hp' : evalOp ptr { s with mem := m } = some ptrs := by rw [evalOp_mem_irrel _ _ _ hptrSafe, hptr]
    have hv' : evalOp val { s with mem := m } = some v := by rw [evalOp_mem_irrel _ _ _ hvalSafe, hv]
    have hm' : evalOp mask { s with mem := m } = some masks := by rw [evalOp_mem_irrel _ _ _ hmaskSafe, hmask]
    refine ⟨_, hStepOne { s with mem := m } hp' hv' hm', fun r o hown => ?_⟩
    obtain ⟨i, hi, hreg, hoff⟩ := hCover r o hown
    exact foldl_writeMemTyped_hit_congr d
      (fun j => (ptrs.data j).1) (fun j => (ptrs.data j).2) (fun j => v.data j) (fun j => masks.data j)
      (TileShape.allIndices sh) { s with mem := m } s r o
      ⟨i, TileShape.mem_allIndices sh i, hi, hreg, hoff⟩

/-- Single final masked region `.store` (with load-free value, offset, and mask operands). -/
private theorem PairRel.store_region_mask_last {own readDom : WriteFootprint}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {val : Op d sh} {mask : Op .bool sh}
    {s : BlockState} {offs : Tile .nat sh} {masks : Tile .bool sh}
    (hoffSafe : off.SafeAt zeroBounds s)
    (hvalSafe : val.SafeAt zeroBounds s)
    (hmaskSafe : mask.SafeAt zeroBounds s)
    (hoff : evalOp off s = some offs)
    (hval : ∃ v, evalOp val s = some v)
    (hmask : evalOp mask s = some masks)
    (hWithin : ∀ i, masks.data i = Bool.true → own (Region.cast reg, offs.data i))
    (hCover : ∀ r o, own (r, o) → ∃ i, masks.data i = Bool.true ∧ Region.cast reg = r ∧ offs.data i = o) :
    PairRel own readDom [.store d sh (.region reg off) val (.mask mask)] s := by
  obtain ⟨v, hv⟩ := hval
  have hStepOne : ∀ st : BlockState,
      evalOp off st = some offs → evalOp val st = some v → evalOp mask st = some masks →
      stepStmts [.store d sh (.region reg off) val (.mask mask)] st =
        some ((TileShape.allIndices sh).foldl
          (fun acc i =>
            if masks.data i then acc.writeMemTyped d (Region.cast reg) (offs.data i) (v.data i)
            else acc) st) := by
    intro st ho hv' hm
    rw [stepStmts.cons_some (by simp [stepStmt, ho, hv', hm]; rfl), stepStmts.nil]
  refine ⟨_, hStepOne s hoff hv hmask, ?_, ?_⟩
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) d
      (fun _ => Region.cast reg) (fun i => offs.data i) (fun i => v.data i) (fun i => masks.data i)
      (TileShape.allIndices sh) s (fun i _ ha => hWithin i ha)
  · intro m _
    have ho' : evalOp off { s with mem := m } = some offs := by rw [evalOp_mem_irrel _ _ _ hoffSafe, hoff]
    have hv' : evalOp val { s with mem := m } = some v := by rw [evalOp_mem_irrel _ _ _ hvalSafe, hv]
    have hm' : evalOp mask { s with mem := m } = some masks := by rw [evalOp_mem_irrel _ _ _ hmaskSafe, hmask]
    refine ⟨_, hStepOne { s with mem := m } ho' hv' hm', fun r o hown => ?_⟩
    obtain ⟨i, hi, hreg, hoff'⟩ := hCover r o hown
    exact foldl_writeMemTyped_hit_congr d
      (fun _ => Region.cast reg) (fun j => offs.data j) (fun j => v.data j) (fun j => masks.data j)
      (TileShape.allIndices sh) { s with mem := m } s r o
      ⟨i, TileShape.mem_allIndices sh i, hi, hreg, hoff'⟩

/-- Two sequential final masked pointer `.store` statements (same tile shape). -/
private theorem PairRel.store_ptr_mask_two {own readDom : WriteFootprint}
    {d₁ d₂ : TileDType} {sh : TileShape}
    {ptr₁ ptr₂ : Op .ptr sh} {val₁ : Op d₁ sh} {val₂ : Op d₂ sh} {mask₁ mask₂ : Op .bool sh}
    {s : BlockState} {ptrs₁ ptrs₂ : Tile .ptr sh} {masks₁ masks₂ : Tile .bool sh}
    (hp1S : ptr₁.SafeAt zeroBounds s) (hv1S : val₁.SafeAt zeroBounds s) (hm1S : mask₁.SafeAt zeroBounds s)
    (hp2S : ptr₂.SafeAt zeroBounds s) (hv2S : val₂.SafeAt zeroBounds s) (hm2S : mask₂.SafeAt zeroBounds s)
    (hp1 : evalOp ptr₁ s = some ptrs₁) (hv1 : ∃ v, evalOp val₁ s = some v) (hm1 : evalOp mask₁ s = some masks₁)
    (hp2 : evalOp ptr₂ s = some ptrs₂) (hv2 : ∃ v, evalOp val₂ s = some v) (hm2 : evalOp mask₂ s = some masks₂)
    (hW1 : ∀ i, masks₁.data i = Bool.true → own (ptrs₁.data i))
    (hW2 : ∀ i, masks₂.data i = Bool.true → own (ptrs₂.data i))
    (hCover : ∀ r o, own (r, o) →
      (∃ i, masks₁.data i = Bool.true ∧ (ptrs₁.data i).1 = r ∧ (ptrs₁.data i).2 = o) ∨
      (∃ i, masks₂.data i = Bool.true ∧ (ptrs₂.data i).1 = r ∧ (ptrs₂.data i).2 = o)) :
    PairRel own readDom
      [.store d₁ sh (.ptr ptr₁) val₁ (.mask mask₁), .store d₂ sh (.ptr ptr₂) val₂ (.mask mask₂)] s := by
  obtain ⟨v₁, hv1'⟩ := hv1
  obtain ⟨v₂, hv2'⟩ := hv2
  let f1 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₁.data i then acc.writeMemTyped d₁ (ptrs₁.data i).1 (ptrs₁.data i).2 (v₁.data i) else acc) st
  let f2 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₂.data i then acc.writeMemTyped d₂ (ptrs₂.data i).1 (ptrs₂.data i).2 (v₂.data i) else acc) st
  have hStepTwo : ∀ m : RegionName → Nat → MemCell,
      stepStmts [.store d₁ sh (.ptr ptr₁) val₁ (.mask mask₁), .store d₂ sh (.ptr ptr₂) val₂ (.mask mask₂)] { s with mem := m } =
        some (f2 (f1 { s with mem := m })) := by
    intro m
    have hp1m : evalOp ptr₁ { s with mem := m } = some ptrs₁ := by rw [evalOp_mem_irrel _ _ _ hp1S, hp1]
    have hv1m : evalOp val₁ { s with mem := m } = some v₁ := by rw [evalOp_mem_irrel _ _ _ hv1S, hv1']
    have hm1m : evalOp mask₁ { s with mem := m } = some masks₁ := by rw [evalOp_mem_irrel _ _ _ hm1S, hm1]
    have hnm := foldl_writeMemTyped_nonmem d₁ (fun i => (ptrs₁.data i).1) (fun i => (ptrs₁.data i).2)
      (fun i => v₁.data i) (fun i => masks₁.data i) (TileShape.allIndices sh) { s with mem := m }
    have hag : s.AgreeOn zeroBounds.Window (f1 { s with mem := m }) :=
      ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), hnm.1.symm, hnm.2.1.symm, hnm.2.2.1.symm, hnm.2.2.2.symm⟩
    have hp2m : evalOp ptr₂ (f1 { s with mem := m }) = some ptrs₂ := by
      rw [← evalOp_agreeOn zeroBounds ptr₂ s _ hag hp2S, hp2]
    have hv2m : evalOp val₂ (f1 { s with mem := m }) = some v₂ := by
      rw [← evalOp_agreeOn zeroBounds val₂ s _ hag hv2S, hv2']
    have hm2m : evalOp mask₂ (f1 { s with mem := m }) = some masks₂ := by
      rw [← evalOp_agreeOn zeroBounds mask₂ s _ hag hm2S, hm2]
    have h1 : stepStmt (.store d₁ sh (.ptr ptr₁) val₁ (.mask mask₁)) { s with mem := m } =
        some (f1 { s with mem := m }) := by
      simp [stepStmt, hp1m, hv1m, hm1m, f1]
    have h2 : stepStmt (.store d₂ sh (.ptr ptr₂) val₂ (.mask mask₂)) (f1 { s with mem := m }) =
        some (f2 (f1 { s with mem := m })) := by
      simp [stepStmt, hp2m, hv2m, hm2m, f2]
    rw [stepStmts.cons_some h1, stepStmts.cons_some h2, stepStmts.nil]
  refine ⟨f2 (f1 s), hStepTwo s.mem, ?_, ?_⟩
  · exact two_stores_writeWithin (P := own) d₁ d₂
      (fun i => (ptrs₁.data i).1) (fun i => (ptrs₂.data i).1)
      (fun i => (ptrs₁.data i).2) (fun i => (ptrs₂.data i).2)
      (fun i => v₁.data i) (fun i => v₂.data i)
      (fun i => masks₁.data i) (fun i => masks₂.data i)
      (TileShape.allIndices sh) s (fun i _ ha => hW1 i ha) (fun i _ ha => hW2 i ha)
  · intro m _
    refine ⟨f2 (f1 { s with mem := m }), hStepTwo m, fun r o hown => ?_⟩
    have hHit :
        (∃ i ∈ TileShape.allIndices sh, masks₁.data i = Bool.true ∧ (ptrs₁.data i).1 = r ∧ (ptrs₁.data i).2 = o) ∨
        (∃ i ∈ TileShape.allIndices sh, masks₂.data i = Bool.true ∧ (ptrs₂.data i).1 = r ∧ (ptrs₂.data i).2 = o) := by
      rcases hCover r o hown with ⟨i, hi, hr, ho⟩ | ⟨i, hi, hr, ho⟩
      · exact Or.inl ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩
      · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩
    exact two_stores_hit_congr d₁ d₂
      (fun i => (ptrs₁.data i).1) (fun i => (ptrs₂.data i).1)
      (fun i => (ptrs₁.data i).2) (fun i => (ptrs₂.data i).2)
      (fun i => v₁.data i) (fun i => v₂.data i)
      (fun i => masks₁.data i) (fun i => masks₂.data i)
      (TileShape.allIndices sh) { s with mem := m } s r o hHit

/-- Two sequential final masked region `.store` statements (same tile shape). -/
private theorem PairRel.store_region_mask_two {own readDom : WriteFootprint}
    {d₁ d₂ : TileDType} {sh : TileShape}
    {reg₁ : Region d₁} {reg₂ : Region d₂} {off₁ off₂ : Op .nat sh}
    {val₁ : Op d₁ sh} {val₂ : Op d₂ sh} {mask₁ mask₂ : Op .bool sh}
    {s : BlockState} {offs₁ offs₂ : Tile .nat sh} {masks₁ masks₂ : Tile .bool sh}
    (ho1S : off₁.SafeAt zeroBounds s) (hv1S : val₁.SafeAt zeroBounds s) (hm1S : mask₁.SafeAt zeroBounds s)
    (ho2S : off₂.SafeAt zeroBounds s) (hv2S : val₂.SafeAt zeroBounds s) (hm2S : mask₂.SafeAt zeroBounds s)
    (ho1 : evalOp off₁ s = some offs₁) (hv1 : ∃ v, evalOp val₁ s = some v) (hm1 : evalOp mask₁ s = some masks₁)
    (ho2 : evalOp off₂ s = some offs₂) (hv2 : ∃ v, evalOp val₂ s = some v) (hm2 : evalOp mask₂ s = some masks₂)
    (hW1 : ∀ i, masks₁.data i = Bool.true → own (Region.cast reg₁, offs₁.data i))
    (hW2 : ∀ i, masks₂.data i = Bool.true → own (Region.cast reg₂, offs₂.data i))
    (hCover : ∀ r o, own (r, o) →
      (∃ i, masks₁.data i = Bool.true ∧ Region.cast reg₁ = r ∧ offs₁.data i = o) ∨
      (∃ i, masks₂.data i = Bool.true ∧ Region.cast reg₂ = r ∧ offs₂.data i = o)) :
    PairRel own readDom
      [.store d₁ sh (.region reg₁ off₁) val₁ (.mask mask₁), .store d₂ sh (.region reg₂ off₂) val₂ (.mask mask₂)] s := by
  obtain ⟨v₁, hv1'⟩ := hv1
  obtain ⟨v₂, hv2'⟩ := hv2
  let f1 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₁.data i then acc.writeMemTyped d₁ (Region.cast reg₁) (offs₁.data i) (v₁.data i) else acc) st
  let f2 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₂.data i then acc.writeMemTyped d₂ (Region.cast reg₂) (offs₂.data i) (v₂.data i) else acc) st
  have hStepTwo : ∀ m : RegionName → Nat → MemCell,
      stepStmts [.store d₁ sh (.region reg₁ off₁) val₁ (.mask mask₁), .store d₂ sh (.region reg₂ off₂) val₂ (.mask mask₂)] { s with mem := m } =
        some (f2 (f1 { s with mem := m })) := by
    intro m
    have ho1m : evalOp off₁ { s with mem := m } = some offs₁ := by rw [evalOp_mem_irrel _ _ _ ho1S, ho1]
    have hv1m : evalOp val₁ { s with mem := m } = some v₁ := by rw [evalOp_mem_irrel _ _ _ hv1S, hv1']
    have hm1m : evalOp mask₁ { s with mem := m } = some masks₁ := by rw [evalOp_mem_irrel _ _ _ hm1S, hm1]
    have hnm := foldl_writeMemTyped_nonmem d₁ (fun _ => Region.cast reg₁) (fun i => offs₁.data i)
      (fun i => v₁.data i) (fun i => masks₁.data i) (TileShape.allIndices sh) { s with mem := m }
    have hag : s.AgreeOn zeroBounds.Window (f1 { s with mem := m }) :=
      ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), hnm.1.symm, hnm.2.1.symm, hnm.2.2.1.symm, hnm.2.2.2.symm⟩
    have ho2m : evalOp off₂ (f1 { s with mem := m }) = some offs₂ := by
      rw [← evalOp_agreeOn zeroBounds off₂ s _ hag ho2S, ho2]
    have hv2m : evalOp val₂ (f1 { s with mem := m }) = some v₂ := by
      rw [← evalOp_agreeOn zeroBounds val₂ s _ hag hv2S, hv2']
    have hm2m : evalOp mask₂ (f1 { s with mem := m }) = some masks₂ := by
      rw [← evalOp_agreeOn zeroBounds mask₂ s _ hag hm2S, hm2]
    have h1 : stepStmt (.store d₁ sh (.region reg₁ off₁) val₁ (.mask mask₁)) { s with mem := m } =
        some (f1 { s with mem := m }) := by
      simp [stepStmt, ho1m, hv1m, hm1m, f1]
    have h2 : stepStmt (.store d₂ sh (.region reg₂ off₂) val₂ (.mask mask₂)) (f1 { s with mem := m }) =
        some (f2 (f1 { s with mem := m })) := by
      simp [stepStmt, ho2m, hv2m, hm2m, f2]
    rw [stepStmts.cons_some h1, stepStmts.cons_some h2, stepStmts.nil]
  refine ⟨f2 (f1 s), hStepTwo s.mem, ?_, ?_⟩
  · exact two_stores_writeWithin (P := own) d₁ d₂
      (fun _ => Region.cast reg₁) (fun _ => Region.cast reg₂)
      (fun i => offs₁.data i) (fun i => offs₂.data i)
      (fun i => v₁.data i) (fun i => v₂.data i)
      (fun i => masks₁.data i) (fun i => masks₂.data i)
      (TileShape.allIndices sh) s (fun i _ ha => hW1 i ha) (fun i _ ha => hW2 i ha)
  · intro m _
    refine ⟨f2 (f1 { s with mem := m }), hStepTwo m, fun r o hown => ?_⟩
    have hHit :
        (∃ i ∈ TileShape.allIndices sh, masks₁.data i = Bool.true ∧ Region.cast reg₁ = r ∧ offs₁.data i = o) ∨
        (∃ i ∈ TileShape.allIndices sh, masks₂.data i = Bool.true ∧ Region.cast reg₂ = r ∧ offs₂.data i = o) := by
      rcases hCover r o hown with ⟨i, hi, hr, ho⟩ | ⟨i, hi, hr, ho⟩
      · exact Or.inl ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩
      · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩
    exact two_stores_hit_congr d₁ d₂
      (fun _ => Region.cast reg₁) (fun _ => Region.cast reg₂)
      (fun i => offs₁.data i) (fun i => offs₂.data i)
      (fun i => v₁.data i) (fun i => v₂.data i)
      (fun i => masks₁.data i) (fun i => masks₂.data i)
      (TileShape.allIndices sh) { s with mem := m } s r o hHit

/-- Two masked pointer stores followed by a pure register assignment and a third masked pointer store
(used for `swiglu_backward` with `RECOMPUTE_OUTPUT = true`). -/
private theorem PairRel.store_ptr_mask_two_assign_one {own readDom : WriteFootprint}
    {d₁ d₂ d₃ : TileDType} {sh : TileShape}
    {ptr₁ ptr₂ ptr₃ : Op .ptr sh} {val₁ : Op d₁ sh} {val₂ : Op d₂ sh}
    {nm : RegName} {e₃ : Op d₃ sh} {val₃ : Op d₃ sh}
    {mask₁ mask₂ mask₃ : Op .bool sh}
    {s : BlockState} {ptrs₁ ptrs₂ ptrs₃ : Tile .ptr sh} {masks₁ masks₂ masks₃ : Tile .bool sh}
    (hp1S : ptr₁.SafeAt zeroBounds s) (hv1S : val₁.SafeAt zeroBounds s) (hm1S : mask₁.SafeAt zeroBounds s)
    (hp2S : ptr₂.SafeAt zeroBounds s) (hv2S : val₂.SafeAt zeroBounds s) (hm2S : mask₂.SafeAt zeroBounds s)
    (he3S : e₃.SafeAt zeroBounds s)
    (hp1 : evalOp ptr₁ s = some ptrs₁) (hv1 : ∃ v, evalOp val₁ s = some v) (hm1 : evalOp mask₁ s = some masks₁)
    (hp2 : evalOp ptr₂ s = some ptrs₂) (hv2 : ∃ v, evalOp val₂ s = some v) (hm2 : evalOp mask₂ s = some masks₂)
    (he3 : ∃ v, evalOp e₃ s = some v)
    (hp3S : ∀ v₃, ptr₃.SafeAt zeroBounds (s.setReg nm d₃ sh v₃))
    (hv3S : ∀ v₃, val₃.SafeAt zeroBounds (s.setReg nm d₃ sh v₃))
    (hm3S : ∀ v₃, mask₃.SafeAt zeroBounds (s.setReg nm d₃ sh v₃))
    (hp3 : ∀ v₃, evalOp ptr₃ (s.setReg nm d₃ sh v₃) = some ptrs₃)
    (hv3 : ∀ v₃, ∃ v, evalOp val₃ (s.setReg nm d₃ sh v₃) = some v)
    (hm3 : ∀ v₃, evalOp mask₃ (s.setReg nm d₃ sh v₃) = some masks₃)
    (hW1 : ∀ i, masks₁.data i = Bool.true → own (ptrs₁.data i))
    (hW2 : ∀ i, masks₂.data i = Bool.true → own (ptrs₂.data i))
    (hW3 : ∀ i, masks₃.data i = Bool.true → own (ptrs₃.data i))
    (hCover : ∀ r o, own (r, o) →
      ((∃ i, masks₁.data i = Bool.true ∧ (ptrs₁.data i).1 = r ∧ (ptrs₁.data i).2 = o) ∨
       (∃ i, masks₂.data i = Bool.true ∧ (ptrs₂.data i).1 = r ∧ (ptrs₂.data i).2 = o)) ∨
      (∃ i, masks₃.data i = Bool.true ∧ (ptrs₃.data i).1 = r ∧ (ptrs₃.data i).2 = o)) :
    PairRel own readDom
      [.store d₁ sh (.ptr ptr₁) val₁ (.mask mask₁),
       .store d₂ sh (.ptr ptr₂) val₂ (.mask mask₂),
       .assign d₃ sh nm e₃,
       .store d₃ sh (.ptr ptr₃) val₃ (.mask mask₃)] s := by
  obtain ⟨v₁, hv1'⟩ := hv1
  obtain ⟨v₂, hv2'⟩ := hv2
  obtain ⟨ve₃, hve3⟩ := he3
  obtain ⟨v₃, hv3'⟩ := hv3 ve₃
  let f1 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₁.data i then acc.writeMemTyped d₁ (ptrs₁.data i).1 (ptrs₁.data i).2 (v₁.data i) else acc) st
  let f2 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₂.data i then acc.writeMemTyped d₂ (ptrs₂.data i).1 (ptrs₂.data i).2 (v₂.data i) else acc) st
  let f3 (st : BlockState) := (TileShape.allIndices sh).foldl
    (fun acc i => if masks₃.data i then acc.writeMemTyped d₃ (ptrs₃.data i).1 (ptrs₃.data i).2 (v₃.data i) else acc) st
  have hStepAll : ∀ m : RegionName → Nat → MemCell,
      stepStmts
        [.store d₁ sh (.ptr ptr₁) val₁ (.mask mask₁),
         .store d₂ sh (.ptr ptr₂) val₂ (.mask mask₂),
         .assign d₃ sh nm e₃,
         .store d₃ sh (.ptr ptr₃) val₃ (.mask mask₃)] { s with mem := m } =
        some (f3 ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃)) := by
    intro m
    have hp1m : evalOp ptr₁ { s with mem := m } = some ptrs₁ := by rw [evalOp_mem_irrel _ _ _ hp1S, hp1]
    have hv1m : evalOp val₁ { s with mem := m } = some v₁ := by rw [evalOp_mem_irrel _ _ _ hv1S, hv1']
    have hm1m : evalOp mask₁ { s with mem := m } = some masks₁ := by rw [evalOp_mem_irrel _ _ _ hm1S, hm1]
    have hnm1 := foldl_writeMemTyped_nonmem d₁ (fun i => (ptrs₁.data i).1) (fun i => (ptrs₁.data i).2)
      (fun i => v₁.data i) (fun i => masks₁.data i) (TileShape.allIndices sh) { s with mem := m }
    have hag1 : s.AgreeOn zeroBounds.Window (f1 { s with mem := m }) :=
      ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), hnm1.1.symm, hnm1.2.1.symm, hnm1.2.2.1.symm, hnm1.2.2.2.symm⟩
    have hp2m : evalOp ptr₂ (f1 { s with mem := m }) = some ptrs₂ := by
      rw [← evalOp_agreeOn zeroBounds ptr₂ s _ hag1 hp2S, hp2]
    have hv2m : evalOp val₂ (f1 { s with mem := m }) = some v₂ := by
      rw [← evalOp_agreeOn zeroBounds val₂ s _ hag1 hv2S, hv2']
    have hm2m : evalOp mask₂ (f1 { s with mem := m }) = some masks₂ := by
      rw [← evalOp_agreeOn zeroBounds mask₂ s _ hag1 hm2S, hm2]
    have hnm2 := foldl_writeMemTyped_nonmem d₂ (fun i => (ptrs₂.data i).1) (fun i => (ptrs₂.data i).2)
      (fun i => v₂.data i) (fun i => masks₂.data i) (TileShape.allIndices sh) (f1 { s with mem := m })
    have hag2 : s.AgreeOn zeroBounds.Window (f2 (f1 { s with mem := m })) :=
      ⟨fun _ _ h => absurd h (Nat.not_lt_zero _),
       (hnm2.1.trans hnm1.1).symm, (hnm2.2.1.trans hnm1.2.1).symm,
       (hnm2.2.2.1.trans hnm1.2.2.1).symm, (hnm2.2.2.2.trans hnm1.2.2.2).symm⟩
    have he3m : evalOp e₃ (f2 (f1 { s with mem := m })) = some ve₃ := by
      rw [← evalOp_agreeOn zeroBounds e₃ s _ hag2 he3S, hve3]
    have hag3 : (s.setReg nm d₃ sh ve₃).AgreeOn zeroBounds.Window ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃) :=
      hag2.setReg nm d₃ sh ve₃
    have hp3m : evalOp ptr₃ ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃) = some ptrs₃ := by
      rw [← evalOp_agreeOn zeroBounds ptr₃ _ _ hag3 (hp3S ve₃), hp3 ve₃]
    have hv3m : evalOp val₃ ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃) = some v₃ := by
      rw [← evalOp_agreeOn zeroBounds val₃ _ _ hag3 (hv3S ve₃), hv3']
    have hm3m : evalOp mask₃ ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃) = some masks₃ := by
      rw [← evalOp_agreeOn zeroBounds mask₃ _ _ hag3 (hm3S ve₃), hm3 ve₃]
    have h1 : stepStmt (.store d₁ sh (.ptr ptr₁) val₁ (.mask mask₁)) { s with mem := m } =
        some (f1 { s with mem := m }) := by simp [stepStmt, hp1m, hv1m, hm1m, f1]
    have h2 : stepStmt (.store d₂ sh (.ptr ptr₂) val₂ (.mask mask₂)) (f1 { s with mem := m }) =
        some (f2 (f1 { s with mem := m })) := by simp [stepStmt, hp2m, hv2m, hm2m, f2]
    have h3 : stepStmt (.assign d₃ sh nm e₃) (f2 (f1 { s with mem := m })) =
        some ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃) := by simp [stepStmt, he3m]
    have h4 : stepStmt (.store d₃ sh (.ptr ptr₃) val₃ (.mask mask₃))
        ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃) =
        some (f3 ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃)) := by simp [stepStmt, hp3m, hv3m, hm3m, f3]
    rw [stepStmts.cons_some h1, stepStmts.cons_some h2, stepStmts.cons_some h3, stepStmts.cons_some h4, stepStmts.nil]
  have hf3_setReg_mem : ∀ (st : BlockState) (r : RegionName) (o : Nat),
      (f3 (st.setReg nm d₃ sh ve₃)).mem r o = (f3 st).mem r o := by
    intro st r o
    have hfold : ∀ (l : List (TileIndex sh)) (a b : BlockState),
        a.mem = b.mem →
        (l.foldl (fun acc i => if masks₃.data i then acc.writeMemTyped d₃ (ptrs₃.data i).1 (ptrs₃.data i).2 (v₃.data i) else acc) a).mem r o =
        (l.foldl (fun acc i => if masks₃.data i then acc.writeMemTyped d₃ (ptrs₃.data i).1 (ptrs₃.data i).2 (v₃.data i) else acc) b).mem r o := by
      intro l
      induction l with
      | nil => intro a b hab; exact congrFun (congrFun hab r) o
      | cons hd tl ih =>
          intro a b hab
          rw [List.foldl_cons, List.foldl_cons]
          apply ih
          cases masks₃.data hd
          · exact hab
          · simp only [↓reduceIte]
            funext r' o'
            exact BlockState.writeMemTyped_mem_congr d₃ (ptrs₃.data hd).1 (ptrs₃.data hd).2 (v₃.data hd)
              (congrFun (congrFun hab r') o')
    exact hfold (TileShape.allIndices sh) (st.setReg nm d₃ sh ve₃) st rfl
  refine ⟨f3 ((f2 (f1 s)).setReg nm d₃ sh ve₃), hStepAll s.mem, ?_, ?_⟩
  · intro r o hnot
    rw [hf3_setReg_mem]
    exact three_stores_writeWithin (P := own) d₁ d₂ d₃
      (fun i => (ptrs₁.data i).1) (fun i => (ptrs₂.data i).1) (fun i => (ptrs₃.data i).1)
      (fun i => (ptrs₁.data i).2) (fun i => (ptrs₂.data i).2) (fun i => (ptrs₃.data i).2)
      (fun i => v₁.data i) (fun i => v₂.data i) (fun i => v₃.data i)
      (fun i => masks₁.data i) (fun i => masks₂.data i) (fun i => masks₃.data i)
      (TileShape.allIndices sh) s
      (fun i _ ha => hW1 i ha) (fun i _ ha => hW2 i ha) (fun i _ ha => hW3 i ha) r o hnot
  · intro m _
    refine ⟨f3 ((f2 (f1 { s with mem := m })).setReg nm d₃ sh ve₃), hStepAll m, fun r o hown => ?_⟩
    rw [hf3_setReg_mem, hf3_setReg_mem]
    have hHit :
        ((∃ i ∈ TileShape.allIndices sh, masks₁.data i = Bool.true ∧ (ptrs₁.data i).1 = r ∧ (ptrs₁.data i).2 = o) ∨
         (∃ i ∈ TileShape.allIndices sh, masks₂.data i = Bool.true ∧ (ptrs₂.data i).1 = r ∧ (ptrs₂.data i).2 = o)) ∨
        (∃ i ∈ TileShape.allIndices sh, masks₃.data i = Bool.true ∧ (ptrs₃.data i).1 = r ∧ (ptrs₃.data i).2 = o) := by
      rcases hCover r o hown with (⟨i, hi, hr, ho⟩ | ⟨i, hi, hr, ho⟩) | ⟨i, hi, hr, ho⟩
      · exact Or.inl (Or.inl ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩)
      · exact Or.inl (Or.inr ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩)
      · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, hi, hr, ho⟩
    exact three_stores_hit_congr d₁ d₂ d₃
      (fun i => (ptrs₁.data i).1) (fun i => (ptrs₂.data i).1) (fun i => (ptrs₃.data i).1)
      (fun i => (ptrs₁.data i).2) (fun i => (ptrs₂.data i).2) (fun i => (ptrs₃.data i).2)
      (fun i => v₁.data i) (fun i => v₂.data i) (fun i => v₃.data i)
      (fun i => masks₁.data i) (fun i => masks₂.data i) (fun i => masks₃.data i)
      (TileShape.allIndices sh) { s with mem := m } s r o hHit

/-- 1D `GridIndex` injectivity from `toPids 0`. -/
private theorem grid1_ext {n : Nat} {i₁ i₂ : GridIndex ⟨[n]⟩}
    (h : i₁.toPids 0 = i₂.toPids 0) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 1 := ax.isLt
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
    apply Fin.ext; change ax.val = 0; omega
  subst hax
  have h0 : (i₁ ⟨0, Nat.lt_succ_self 0⟩).val = (i₂ ⟨0, Nat.lt_succ_self 0⟩).val := by
    simpa [GridIndex.toPids, Grid.rank] using h
  exact Fin.ext h0

/-- `toPids 0` of a 1D grid index is `< n`. -/
private theorem grid1_pid0_lt {n : Nat} (i : GridIndex ⟨[n]⟩) : i.toPids 0 < n := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.lt_succ_self 0⟩).isLt

/-- 2D `GridIndex` injectivity from `toPids 0` and `toPids 1`. -/
private theorem grid2_ext {n₀ n₁ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1) : i₁ = i₂ := by
  funext ax
  match ax with
  | ⟨0, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)

/-- 1D contiguous-block offset disjointness. -/
private theorem block1D_disjoint {B p₁ p₂ j₁ j₂ : Nat}
    (hj₁ : j₁ < B) (hj₂ : j₂ < B)
    (heq : p₁ * B + j₁ = p₂ * B + j₂) : p₁ = p₂ := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have : (p₁ + 1) * B ≤ p₂ * B := Nat.mul_le_mul_right B hlt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  · have : (p₂ + 1) * B ≤ p₁ * B := Nat.mul_le_mul_right B hgt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega

/-- 1D strided-row offset disjointness. -/
private theorem row1D_disjoint {stride r₁ r₂ j₁ j₂ : Nat}
    (hj₁ : j₁ < stride) (hj₂ : j₂ < stride)
    (heq : r₁ * stride + j₁ = r₂ * stride + j₂) : r₁ = r₂ :=
  block1D_disjoint hj₁ hj₂ heq

/-- 2D strided `(row, colBlock)` disjointness when `cols ≤ stride`. -/
private theorem grid2D_disjoint {stride B cols r₁ r₂ c₁ c₂ j₁ j₂ : Nat}
    (hStride : cols ≤ stride)
    (hj₁ : j₁ < B) (hc₁ : c₁ * B + j₁ < cols)
    (hj₂ : j₂ < B) (hc₂ : c₂ * B + j₂ < cols)
    (heq : r₁ * stride + (c₁ * B + j₁) = r₂ * stride + (c₂ * B + j₂)) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  have hr : r₁ = r₂ := row1D_disjoint (Nat.lt_of_lt_of_le hc₁ hStride) (Nat.lt_of_lt_of_le hc₂ hStride) heq
  subst hr
  exact ⟨rfl, block1D_disjoint hj₁ hj₂ (Nat.add_left_cancel heq)⟩

/-- Helper: 1D contiguous block footprint on a single region `reg`. -/
def block1DFootprint (reg : RegionName) (n_elements BLOCK_SIZE pid : Nat) : WriteFootprint :=
  fun a => a.1 = reg ∧ ∃ j : Nat, j < BLOCK_SIZE ∧ pid * BLOCK_SIZE + j < n_elements ∧
    a.2 = pid * BLOCK_SIZE + j

/-- Helper: 2D strided tile footprint on a single region `reg`. -/
def grid2DFootprint (reg : RegionName) (stride cols BLOCK_N row colBlock : Nat) : WriteFootprint :=
  fun a => a.1 = reg ∧ ∃ j : Nat, j < BLOCK_N ∧ colBlock * BLOCK_N + j < cols ∧
    a.2 = row * stride + (colBlock * BLOCK_N + j)

/-- Helper: 1D row-strided footprint on a single region `reg`. -/
def row1DFootprint (reg : RegionName) (stride n_cols BLOCK_SIZE row : Nat) : WriteFootprint :=
  fun a => a.1 = reg ∧ ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * stride + j

private theorem int_toNat_natAddMul (a b c : Nat) :
    Int.toNat (NumericDType.int.add (NumericDType.int.mul (a : Int) (b : Int)) (c : Int)) =
      a * b + c := by
  change Int.toNat ((a : Int) * (b : Int) + (c : Int)) = a * b + c
  omega

private theorem int_toNat_natMul (a b : Nat) :
    Int.toNat (NumericDType.int.mul (a : Int) (b : Int)) = a * b := by
  change Int.toNat ((a : Int) * (b : Int)) = a * b
  omega

private theorem int_lt_nat_decide (a b : Nat) :
    ComparableDType.int.lt (Int.ofNat a) (Int.ofNat b) = decide (a < b) := by
  change decide ((a : Int) < (b : Int)) = decide (a < b); simp

/-! ## Row 1: `adam_update_triton` (`AdamUpdateTriton.sourceKernel`) -/

section AdamUpdateTriton

open VeriTile.Bench.Repairs

/-- Owned in-place output footprint of program `pid` in `adam_update_triton`. -/
def adamUpdateOwn (p_ptr exp_avg_ptr : RegionName) (chunk_elements BLOCK_SIZE pid : Nat) :
    WriteFootprint :=
  fun a => (a.1 = p_ptr ∨ a.1 = exp_avg_ptr) ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ pid * BLOCK_SIZE + j < chunk_elements ∧
      a.2 = pid * BLOCK_SIZE + j

/-- Tight per-program input read domain of program `pid` in `adam_update_triton`. -/
def adamUpdateRead (p_ptr grad_ptr exp_avg_ptr : RegionName) (chunk_elements BLOCK_SIZE pid : Nat) :
    WriteFootprint :=
  fun a => ((a.1 = p_ptr ∨ a.1 = grad_ptr) ∨ a.1 = exp_avg_ptr) ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ pid * BLOCK_SIZE + j < chunk_elements ∧
      a.2 = pid * BLOCK_SIZE + j

/-- Runtime scalar ABI precondition for `adam_update_triton`: the four FP32 scalar arguments
`lr`, `wd`, `beta1`, `beta2` are bound in `s.regs .real []`. -/
def AdamScalarsBound (s : BlockState) : Prop :=
  (∃ v, s.regs .real [] "lr" = some v) ∧
  (∃ v, s.regs .real [] "wd" = some v) ∧
  (∃ v, s.regs .real [] "beta1" = some v) ∧
  (∃ v, s.regs .real [] "beta2" = some v)

theorem adam_update_triton_toAlgorithm_ok (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (n_elements chunk_elements BLOCK_SIZE : Nat) :
    let ck := AdamUpdateTriton.sourceKernel p_ptr grad_ptr exp_avg_ptr n_elements chunk_elements BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem adam_update_triton_program (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (n_elements chunk_elements BLOCK_SIZE : Nat) (s : BlockState)
    (hSc : AdamScalarsBound s) :
    ProgramStructural
      (AdamUpdateTriton.sourceKernel p_ptr grad_ptr exp_avg_ptr n_elements chunk_elements BLOCK_SIZE).toAlgKernel
      (adamUpdateOwn p_ptr exp_avg_ptr chunk_elements BLOCK_SIZE (s.pids 0))
      (adamUpdateRead p_ptr grad_ptr exp_avg_ptr chunk_elements BLOCK_SIZE (s.pids 0))
      s := by
  rcases hSc with ⟨⟨vlr, hlr⟩, ⟨vwd, hwd⟩, ⟨vb1, hb1⟩, ⟨vb2, hb2⟩⟩
  change PairRel _ _ (AdamUpdateTriton.sourceKernel p_ptr grad_ptr exp_avg_ptr n_elements chunk_elements BLOCK_SIZE).toAlgKernel.body s
  dsimp only [AdamUpdateTriton.sourceKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- 0..6: pid, block_start, offsets, mask, offset_p_ptr, offset_grad_ptr, offset_exp_avg_ptr
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- 7..9: loads p, grad, exp_avg
  refine PairRel.assign_load_ptr_mask
    (ptrs := ⟨fun i : TileIndex [BLOCK_SIZE] => (p_ptr, s.pids 0 * BLOCK_SIZE + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < chunk_elements)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [ptrAdd_scalarL_zero_eq]; rfl) (by simp; rfl)
    (fun i hi => ⟨Or.inl (Or.inl rfl), i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_mask
    (ptrs := ⟨fun i : TileIndex [BLOCK_SIZE] => (grad_ptr, s.pids 0 * BLOCK_SIZE + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < chunk_elements)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [ptrAdd_scalarL_zero_eq]; rfl) (by simp; rfl)
    (fun i hi => ⟨Or.inl (Or.inr rfl), i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_mask
    (ptrs := ⟨fun i : TileIndex [BLOCK_SIZE] => (exp_avg_ptr, s.pids 0 * BLOCK_SIZE + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < chunk_elements)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [ptrAdd_scalarL_zero_eq]; rfl) (by simp; rfl)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun _ _ => ?_)
  -- 10..16: pure opaque FP arithmetic (zero FP formula exposure!)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp [hlr, hwd]; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp [hb1]; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp [hlr]; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp [hb2]; rfl⟩ (fun _ _ => ?_)
  -- 17..18: store p_ptr and exp_avg_ptr
  refine PairRel.store_ptr_mask_two
    (ptrs₁ := ⟨fun i : TileIndex [BLOCK_SIZE] => (p_ptr, s.pids 0 * BLOCK_SIZE + i.1.val)⟩)
    (ptrs₂ := ⟨fun i : TileIndex [BLOCK_SIZE] => (exp_avg_ptr, s.pids 0 * BLOCK_SIZE + i.1.val)⟩)
    (masks₁ := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < chunk_elements)⟩)
    (masks₂ := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < chunk_elements)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [ptrAdd_scalarL_zero_eq]; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
    (by simp [ptrAdd_scalarL_zero_eq]; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
    (fun i hi => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o hown => by
      rcases hown with ⟨rfl | rfl, j, hjB, hjC, rfl⟩
      · exact Or.inl ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩
      · exact Or.inr ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩)

/-- Whole-grid structural theorem for `adam_update_triton` (`AdamUpdateTriton.sourceKernel`).
Host mode notes: `n_elements` is the autotune key, `chunk_elements` is the active chunk bound,
`BLOCK_SIZE` is the autotune constexpr (128 or 1024 in `adam_update_triton.py`), and `lr`, `wd`,
`beta1`, `beta2` are supplied in `s.regs .real []`. Makes zero floating-point value claims. -/
theorem adam_update_triton_structural (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (n_elements chunk_elements BLOCK_SIZE numBlocks : Nat)
    (s : BlockState) (hSc : AdamScalarsBound s) :
    GridStructural
      (AdamUpdateTriton.sourceKernel p_ptr grad_ptr exp_avg_ptr n_elements chunk_elements BLOCK_SIZE).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => adamUpdateOwn p_ptr exp_avg_ptr chunk_elements BLOCK_SIZE (idx.toPids 0))
      (fun idx => adamUpdateRead p_ptr grad_ptr exp_avg_ptr chunk_elements BLOCK_SIZE (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx hregs _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · have hSc' : AdamScalarsBound (st.withGridIndex idx) := by
      simpa [AdamScalarsBound, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids, hregs] using hSc
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      adam_update_triton_program p_ptr grad_ptr exp_avg_ptr n_elements chunk_elements BLOCK_SIZE
        (st.withGridIndex idx) hSc'
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

end AdamUpdateTriton

/-! ## Row 2: `apply_penalty` (`ApplyPenalty.sourceKernel`) -/

section ApplyPenalty

open VeriTile.Bench.Repairs

/-- Read a signed integer cell directly from a memory map `m`. -/
def memInt (m : RegionName → Nat → MemCell) (r : RegionName) (o : Nat) : Int :=
  ({ (default : BlockState) with mem := m } : BlockState).readMemValue .int r o

/-- Host metadata validity for `apply_penalty` (`apply_penalty.py:125-138`): for every batch
`b < batches`, the cumsum window starts at `0 ≤ start_b` and every active lane `j < BLOCK_P`
with `start_b + j < end_b` holds a batch-local token index `0 ≤ tok < stride_logit_b`. -/
def ApplyPenaltyValidMeta (p_token_ids p_cumsum_seq_len : RegionName)
    (stride_logit_b BLOCK_P batches : Nat) (m : RegionName → Nat → MemCell) : Prop :=
  ∀ b : Nat, b < batches →
    let startIdx := memInt m p_cumsum_seq_len b
    let endIdx := memInt m p_cumsum_seq_len (b + 1)
    0 ≤ startIdx ∧
    ∀ j : Nat, j < BLOCK_P → startIdx + (j : Int) < endIdx →
      let tok := memInt m p_token_ids (startIdx + (j : Int)).toNat
      0 ≤ tok ∧ tok < (stride_logit_b : Int)

/-- Data-dependent owned output footprint of batch `b` in `apply_penalty`. -/
def applyPenaltyOwn (Logits p_token_ids p_cumsum_seq_len : RegionName)
    (stride_logit_b BLOCK_P : Nat) (m : RegionName → Nat → MemCell) (b : Nat) : WriteFootprint :=
  let startIdx := memInt m p_cumsum_seq_len b
  let endIdx := memInt m p_cumsum_seq_len (b + 1)
  fun a => a.1 = Logits ∧
    ∃ j : Nat, j < BLOCK_P ∧ startIdx + (j : Int) < endIdx ∧
      a.2 = b * stride_logit_b + (memInt m p_token_ids (startIdx + (j : Int)).toNat).toNat

/-- Tight balanced-binary per-batch read domain of `apply_penalty` (no 4-nested `Or.inr`). -/
def applyPenaltyRead (Logits presence_penalty freqency_penalty repetition_penalty
    p_token_ids p_token_counts p_cumsum_seq_len : RegionName)
    (stride_logit_b BLOCK_P : Nat) (m : RegionName → Nat → MemCell) (b : Nat) : WriteFootprint :=
  let startIdx := memInt m p_cumsum_seq_len b
  let endIdx := memInt m p_cumsum_seq_len (b + 1)
  fun a =>
    ((((a.1 = freqency_penalty ∨ a.1 = presence_penalty) ∨ a.1 = repetition_penalty) ∧ a.2 = b) ∨
      (a.1 = p_cumsum_seq_len ∧ (a.2 = b ∨ a.2 = b + 1))) ∨
    (((a.1 = p_token_ids ∨ a.1 = p_token_counts) ∧
        ∃ j : Nat, j < BLOCK_P ∧ startIdx + (j : Int) < endIdx ∧
          a.2 = (startIdx + (j : Int)).toNat) ∨
      (a.1 = Logits ∧
        ∃ j : Nat, j < BLOCK_P ∧ startIdx + (j : Int) < endIdx ∧
          a.2 = b * stride_logit_b + (memInt m p_token_ids (startIdx + (j : Int)).toNat).toNat))

theorem apply_penalty_toAlgorithm_ok
    (Logits presence_penalty freqency_penalty repetition_penalty
      p_token_ids p_token_counts p_cumsum_seq_len : RegionName)
    (stride_logit_b stride_logit_s BLOCK_P : Nat) :
    let ck := ApplyPenalty.sourceKernel Logits presence_penalty freqency_penalty repetition_penalty
      p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b stride_logit_s BLOCK_P
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem apply_penalty_program
    (Logits presence_penalty freqency_penalty repetition_penalty
      p_token_ids p_token_counts p_cumsum_seq_len : RegionName)
    (stride_logit_b stride_logit_s BLOCK_P batches : Nat)
    (s : BlockState) (hbLt : s.pids 0 < batches)
    (hValid : ApplyPenaltyValidMeta p_token_ids p_cumsum_seq_len stride_logit_b BLOCK_P batches s.mem) :
    ProgramStructural
      (ApplyPenalty.sourceKernel Logits presence_penalty freqency_penalty repetition_penalty
        p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b stride_logit_s BLOCK_P).toAlgKernel
      (applyPenaltyOwn Logits p_token_ids p_cumsum_seq_len stride_logit_b BLOCK_P s.mem (s.pids 0))
      (applyPenaltyRead Logits presence_penalty freqency_penalty repetition_penalty
        p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b BLOCK_P s.mem (s.pids 0))
      s := by
  obtain ⟨_, hTokValid⟩ := hValid (s.pids 0) hbLt
  let b := s.pids 0
  let startIdx := memInt s.mem p_cumsum_seq_len b
  let endIdx := memInt s.mem p_cumsum_seq_len (b + 1)
  change PairRel _ _ (ApplyPenalty.sourceKernel Logits presence_penalty freqency_penalty repetition_penalty
    p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b stride_logit_s BLOCK_P).toAlgKernel.body s
  dsimp only [ApplyPenalty.sourceKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- Paraphrase step labels for `ApplyPenalty.sourceKernel` (not verbatim source quotations):
  -- 0: cur_batch = tl.program_id(0).to(tl.int64)
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- 1..3: scalar penalty region loads
  refine PairRel.assign_load_region_none
    (offs := Tile.scalar b)
    (by simp [Op.SafeAt]) (by simp [b])
    (fun _ => Or.inl (Or.inl ⟨Or.inl (Or.inl rfl), rfl⟩)) ?_
  refine PairRel.assign_load_region_none
    (offs := Tile.scalar b)
    (by simp [Op.SafeAt]) (by simp [b])
    (fun _ => Or.inl (Or.inl ⟨Or.inl (Or.inr rfl), rfl⟩)) ?_
  refine PairRel.assign_load_region_none
    (offs := Tile.scalar b)
    (by simp [Op.SafeAt]) (by simp [b])
    (fun _ => Or.inl (Or.inl ⟨Or.inr rfl, rfl⟩)) ?_
  -- 4..5: cumsum start & end region loads
  refine PairRel.assign_load_region_none
    (offs := Tile.scalar b)
    (by simp [Op.SafeAt]) (by simp [b])
    (fun _ => Or.inl (Or.inr ⟨rfl, Or.inl rfl⟩)) ?_
  refine PairRel.assign_load_region_none
    (offs := Tile.scalar (b + 1))
    (by simp [Op.SafeAt]) (by simp [b]; rfl)
    (fun _ => Or.inl (Or.inr ⟨rfl, Or.inr rfl⟩)) ?_
  -- 6: cur_batch_id_offset = cur_batch_start_index + tl.arange(0, BLOCK_P).to(tl.int64)
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- 7: batch_ids = tl.load(p_token_ids + cur_batch_id_offset, mask=..., other=0)
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [BLOCK_P] => (startIdx + (i.1.val : Int)).toNat⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_P] => decide (startIdx + (i.1.val : Int) < endIdx)⟩)
    (oth := ⟨fun _ => (0 : Int)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [startIdx, memInt]; rfl)
    (by simp [Tile.cop, startIdx, endIdx, memInt]; rfl)
    (by simp)
    (fun i hi => Or.inr (Or.inl ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)) ?_
  -- 8: batch_ids_count = tl.load(p_token_counts + cur_batch_id_offset, mask=..., other=0)
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [BLOCK_P] => (startIdx + (i.1.val : Int)).toNat⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_P] => decide (startIdx + (i.1.val : Int) < endIdx)⟩)
    (oth := ⟨fun _ => (0 : Int)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [startIdx, memInt]; rfl)
    (by simp [Tile.cop, startIdx, endIdx, memInt]; rfl)
    (by simp)
    (fun i hi => Or.inr (Or.inl ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)) ?_
  -- 9: row_start_ptr = Logits + cur_batch * stride_logit_b
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  -- 10: cur_offset = row_start_ptr + batch_ids
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- 11: cur_logits = tl.load(cur_offset, mask=..., other=0.0)
  let tokOf : TileIndex [BLOCK_P] → Int := fun i =>
    if startIdx + (i.1.val : Int) < endIdx then
      memInt s.mem p_token_ids (startIdx + (i.1.val : Int)).toNat
    else 0
  have hPtrEq : Tile.ptrAdd Broadcast.scalarL
      (Tile.ptrAdd Broadcast.nil (Tile.scalar (Logits, 0)) (Tile.scalar (b * stride_logit_b)))
      ⟨fun i : TileIndex [BLOCK_P] => (tokOf i).toNat⟩ =
      ⟨fun i : TileIndex [BLOCK_P] => (Logits, b * stride_logit_b + (tokOf i).toNat)⟩ := by
    change (⟨fun i => (Logits, (0 + b * stride_logit_b) + (tokOf i).toNat)⟩ : Tile .ptr [BLOCK_P]) = _
    congr 1; funext i; exact Prod.ext rfl (by rw [Nat.zero_add])
  have hTokNonneg : ∀ i : TileIndex [BLOCK_P], 0 ≤ tokOf i := by
    intro i
    dsimp only [tokOf]
    split
    · next hlt => exact (hTokValid i.1.val i.1.isLt hlt).1
    · omega
  have hOutPtrEq : Tile.ptrAdd Broadcast.scalarL (Tile.scalar (Logits, 0))
      ⟨fun i : TileIndex [BLOCK_P] =>
        Int.toNat (NumericDType.int.add (NumericDType.int.mul ↑(s.pids 0) ↑stride_logit_b)
          (if startIdx + ↑↑i.1 < endIdx then s.readMemValue TileDType.int p_token_ids (startIdx + ↑↑i.1).toNat else 0))⟩ =
      ⟨fun i : TileIndex [BLOCK_P] => (Logits, b * stride_logit_b + (tokOf i).toNat)⟩ := by
    change (⟨fun i => (Logits, 0 + Int.toNat ((b : Int) * (stride_logit_b : Int) + tokOf i))⟩ : Tile .ptr [BLOCK_P]) = _
    congr 1; funext i
    have hnn := hTokNonneg i
    exact Prod.ext rfl (by rw [Nat.zero_add]; omega)
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [BLOCK_P] => (Logits, b * stride_logit_b + (tokOf i).toNat)⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_P] => decide (startIdx + (i.1.val : Int) < endIdx)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact hPtrEq)
    (by simp [Tile.cop, startIdx, endIdx, memInt]; rfl)
    (by simp)
    (fun i hi => by
      have hlt : startIdx + (i.1.val : Int) < endIdx := of_decide_eq_true hi
      exact Or.inr (Or.inr ⟨rfl, i.1.val, i.1.isLt, hlt, by simp [tokOf, hlt, b, startIdx]⟩)) ?_
  -- 12..14: rep_logits, freq_logits, pre_logits (pure opaque FP!)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- 15: output_ptr = Logits + cur_batch * stride_logit_b + batch_ids
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- 16: tl.store(output_ptr, pre_logits, mask=...)
  refine PairRel.store_ptr_mask_last
    (ptrs := ⟨fun i : TileIndex [BLOCK_P] => (Logits, b * stride_logit_b + (tokOf i).toNat)⟩)
    (masks := ⟨fun i : TileIndex [BLOCK_P] => decide (startIdx + (i.1.val : Int) < endIdx)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact hOutPtrEq)
    ⟨_, by simp; rfl⟩
    (by simp [Tile.cop, startIdx, endIdx, memInt]; rfl)
    (fun i hi => by
      have hlt : startIdx + (i.1.val : Int) < endIdx := of_decide_eq_true hi
      exact ⟨rfl, i.1.val, i.1.isLt, hlt, by simp [tokOf, hlt, b, startIdx]⟩)
    (fun r o hown => by
      rcases hown with ⟨rfl, j, hjB, hlt, rfl⟩
      exact ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hlt, rfl, by simp [tokOf, hlt, b, startIdx, endIdx]⟩)

/-- Whole-grid structural theorem for `apply_penalty` (`ApplyPenalty.sourceKernel`).
Host mode notes: `stride_logit_s` is the inner vocab stride (1 in `apply_penalty.py`), `stride_logit_b`
is the vocab row stride, and `ApplyPenaltyValidMeta` enforces the host's batch-local token index
bounds (`0 ≤ start_b`, `0 ≤ tok < stride_logit_b`). Makes zero floating-point value claims. -/
theorem apply_penalty_structural
    (Logits presence_penalty freqency_penalty repetition_penalty
      p_token_ids p_token_counts p_cumsum_seq_len : RegionName)
    (stride_logit_b stride_logit_s BLOCK_P batches : Nat)
    (s : BlockState)
    (hValid : ApplyPenaltyValidMeta p_token_ids p_cumsum_seq_len stride_logit_b BLOCK_P batches s.mem) :
    GridStructuralUnder
      (ApplyPenalty.sourceKernel Logits presence_penalty freqency_penalty repetition_penalty
        p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b stride_logit_s BLOCK_P).toAlgKernel
      ⟨[batches]⟩
      (ApplyPenaltyValidMeta p_token_ids p_cumsum_seq_len stride_logit_b BLOCK_P batches)
      (fun m idx => applyPenaltyOwn Logits p_token_ids p_cumsum_seq_len stride_logit_b BLOCK_P m (idx.toPids 0))
      (fun m idx => applyPenaltyRead Logits presence_penalty freqency_penalty repetition_penalty
        p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b BLOCK_P m (idx.toPids 0))
      s := by
  refine GridStructuralUnder.ofProgram hValid
    (fun st idx hV _ _ => ?_)
    (fun m hV i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (fun m idx hAgree r o hown => ?_)
  · have hb : (st.withGridIndex idx).pids 0 < batches := by
      simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using grid1_pid0_lt idx
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      apply_penalty_program Logits presence_penalty freqency_penalty repetition_penalty
        p_token_ids p_token_counts p_cumsum_seq_len stride_logit_b stride_logit_s BLOCK_P batches
        (st.withGridIndex idx) hb hV
  · rcases h₁ with ⟨_, j₁, hj₁, hlt₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hlt₂, ho₂⟩
    have hV1 := (hV (i₁.toPids 0) (grid1_pid0_lt i₁)).2 j₁ hj₁ hlt₁
    have hV2 := (hV (i₂.toPids 0) (grid1_pid0_lt i₂)).2 j₂ hj₂ hlt₂
    have ht1 : (memInt m p_token_ids (memInt m p_cumsum_seq_len (i₁.toPids 0) + (j₁ : Int)).toNat).toNat < stride_logit_b := by omega
    have ht2 : (memInt m p_token_ids (memInt m p_cumsum_seq_len (i₂.toPids 0) + (j₂ : Int)).toNat).toNat < stride_logit_b := by omega
    exact hne (grid1_ext (row1D_disjoint ht1 ht2 (ho₁.symm.trans ho₂)))
  · rcases hown with ⟨rfl, j, hjB, hlt, rfl⟩
    have hcs0 : memInt m p_cumsum_seq_len (idx.toPids 0) = memInt s.mem p_cumsum_seq_len (idx.toPids 0) :=
      BlockState.readMemValue_congr .int (hAgree _ _ (Or.inl (Or.inr ⟨rfl, Or.inl rfl⟩)))
    have hcs1 : memInt m p_cumsum_seq_len (idx.toPids 0 + 1) = memInt s.mem p_cumsum_seq_len (idx.toPids 0 + 1) :=
      BlockState.readMemValue_congr .int (hAgree _ _ (Or.inl (Or.inr ⟨rfl, Or.inr rfl⟩)))
    have htok : memInt m p_token_ids (memInt s.mem p_cumsum_seq_len (idx.toPids 0) + (j : Int)).toNat =
        memInt s.mem p_token_ids (memInt s.mem p_cumsum_seq_len (idx.toPids 0) + (j : Int)).toNat :=
      BlockState.readMemValue_congr .int (hAgree _ _ (Or.inr (Or.inl ⟨Or.inl rfl, j, hjB, hlt, rfl⟩)))
    exact ⟨rfl, j, hjB, by rw [hcs0, hcs1]; exact hlt, by rw [hcs0, htok]⟩

end ApplyPenalty

/-! ## Row 3: `cosine_compute` (`CosineCompute.sourceKernel`) -/

section CosineCompute

open VeriTile.Bench.Repairs

theorem cosine_compute_toAlgorithm_ok (A O : RegionName) (n B : Nat) :
    let ck := CosineCompute.sourceKernel A O n B
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem cosine_compute_program (A O : RegionName) (n B : Nat) (s : BlockState) :
    ProgramStructural
      (CosineCompute.sourceKernel A O n B).toAlgKernel
      (block1DFootprint O n B (s.pids 0))
      (block1DFootprint A n B (s.pids 0))
      s := by
  change PairRel _ _ (CosineCompute.sourceKernel A O n B).toAlgKernel.body s
  dsimp only [CosineCompute.sourceKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
  refine PairRel.assign_load_region_mask
    (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; rfl) (by simp; rfl)
    (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.store_region_mask_last
    (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
    (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

/-- Whole-grid structural theorem for `cosine_compute` (`CosineCompute.sourceKernel`).
Host mode notes: 1D grid of `triton.cdiv(n, BLOCK_SIZE)` blocks (`BLOCK_SIZE = 256` in
`cosine_compute.py`). Makes zero floating-point value claims. -/
theorem cosine_compute_structural (A O : RegionName) (n B numBlocks : Nat) (s : BlockState) :
    GridStructural
      (CosineCompute.sourceKernel A O n B).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => block1DFootprint O n B (idx.toPids 0))
      (fun idx => block1DFootprint A n B (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      cosine_compute_program A O n B (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

end CosineCompute

/-! ## Row 4: `dropout_triton` (`DropoutTriton.quotedOriginalKernel`) -/

section DropoutTriton

open VeriTile.Bench.Repairs
open VeriTile.Bench.TritonBenchG.DropoutTriton.TypedSource

/-- Tight per-program read domain of `dropout_triton`: reads `X` and `K` at active block offsets. -/
def dropoutRead (X K : RegionName) (n B pid : Nat) : WriteFootprint :=
  fun a => (a.1 = X ∨ a.1 = K) ∧ ∃ j : Nat, j < B ∧ pid * B + j < n ∧ a.2 = pid * B + j

theorem dropout_triton_toAlgorithm_ok (storage : Storage) (keeping : KeepStorage)
    (X K O : RegionName) (n B : Nat) (p : ℝ) :
    let ck := DropoutTriton.quotedOriginalKernel storage keeping X K O n B p
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;> cases keeping <;> rfl

private theorem dropout_triton_program (storage : Storage) (keeping : KeepStorage)
    (X K O : RegionName) (n B : Nat) (p : ℝ) (s : BlockState) :
    ProgramStructural
      (DropoutTriton.quotedOriginalKernel storage keeping X K O n B p).toAlgKernel
      (block1DFootprint O n B (s.pids 0))
      (dropoutRead X K n B (s.pids 0))
      s := by
  cases storage <;> cases keeping <;>
  · change PairRel _ _ (DropoutTriton.quotedOriginalKernel _ _ X K O n B p).toAlgKernel.body s
    dsimp only [DropoutTriton.quotedOriginalKernel, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

/-- Whole-grid structural theorem for `dropout_triton` (`DropoutTriton.quotedOriginalKernel`),
uniformly covering all 6 `(Storage, KeepStorage)` configurations (`fp32`/`fp16`/`bf16` × `int32`/`bool`).
Host mode notes: `dropout_triton.py` launches 1D `triton.cdiv(n, 1024)` blocks with `fp32` / `int32`.
Makes zero floating-point value claims. -/
theorem dropout_triton_structural (storage : Storage) (keeping : KeepStorage)
    (X K O : RegionName) (n B numBlocks : Nat) (p : ℝ) (s : BlockState) :
    GridStructural
      (DropoutTriton.quotedOriginalKernel storage keeping X K O n B p).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => block1DFootprint O n B (idx.toPids 0))
      (fun idx => dropoutRead X K n B (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      dropout_triton_program storage keeping X K O n B p (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

end DropoutTriton

/-! ## Row 5: `seeded_dropout` (`SeededDropout.rawSource`) -/

section SeededDropout

open VeriTile.Bench.Repairs
open VeriTile.Bench.TritonBenchG.SeededDropout.TypedSource (Storage)

/-- Check that an `IntegerArgument` seed value lies in its declared source integer range. -/
def seedArgInRange : IntegerArgument → Bool
  | .i32 v => Random.IntegerType.i32.inRange v
  | .i64 v => Random.IntegerType.i64.inRange v
  | .u32 v => Random.IntegerType.u32.inRange (v : Int)
  | .u64 v => Random.IntegerType.u64.inRange (v : Int)

/-- Integer domain precondition for `seeded_dropout`'s `tl.rand(seed, offsets)` call:
the seed lies in its declared `IntegerArgument` range, and every lane offset `pid * B + j`
across the `numBlocks` grid lies in the signed 32-bit offset range (`< 2^31`). -/
def SeededDropoutDomain (seed : IntegerArgument) (B numBlocks : Nat) : Prop :=
  seedArgInRange seed = Bool.true ∧
  ∀ pid j : Nat, pid < numBlocks → j < B →
    Random.IntegerType.i32.inRange ((pid * B + j : Nat) : Int) = Bool.true

theorem seeded_dropout_toAlgorithm_ok (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B : Nat) (hBlock : Random.ArangeSizeDomain B) :
    let ck := SeededDropout.rawSource storage X Y n p seed B hBlock
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;> cases seed <;> rfl

private theorem seeded_dropout_program_i32 (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (v : Int) (B numBlocks : Nat) (hBlock : Random.ArangeSizeDomain B)
    (s : BlockState) (hpid : s.pids 0 < numBlocks)
    (hSeedOk : Random.IntegerType.i32.inRange v = Bool.true)
    (hOffOk : ∀ pid j : Nat, pid < numBlocks → j < B → Random.IntegerType.i32.inRange ((pid * B + j : Nat) : Int) = Bool.true) :
    ProgramStructural
      (SeededDropout.rawSource storage X Y n p (.i32 v) B hBlock).toAlgKernel
      (block1DFootprint Y n B (s.pids 0))
      (block1DFootprint X n B (s.pids 0))
      s := by
  cases storage <;>
  · change PairRel _ _ (SeededDropout.rawSource _ X Y n p (.i32 v) B hBlock).toAlgKernel.body s
    dsimp only [SeededDropout.rawSource, SeededDropout.runtimeKernel,
      SeededDropout.probabilityArgument, ScalarArgument.fp32, ComputeKernel.withScalarArguments,
      ComputeKernel.inputs, ComputeKernel.outputs, ComputeKernel.surfaceBody,
      ScalarArgument.statement, ScalarArgument.dtype, ScalarArgument.name, ScalarArgument.value,
      ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Random.i32ArangeSize, Except.bind, bind, List.map, List.cons_append, List.nil_append]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt])
      (evalOp_rand_ex _ _ _ _ (v : Int) (fun i : TileIndex [B] => ((s.pids 0 * B + i.1.val : Nat) : Int))
        (by simp) (by simp; rfl) hSeedOk (fun i => hOffOk (s.pids 0) i.1.val hpid i.1.isLt)) (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

private theorem seeded_dropout_program_i64 (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (v : Int) (B numBlocks : Nat) (hBlock : Random.ArangeSizeDomain B)
    (s : BlockState) (hpid : s.pids 0 < numBlocks)
    (hSeedOk : Random.IntegerType.i64.inRange v = Bool.true)
    (hOffOk : ∀ pid j : Nat, pid < numBlocks → j < B → Random.IntegerType.i32.inRange ((pid * B + j : Nat) : Int) = Bool.true) :
    ProgramStructural
      (SeededDropout.rawSource storage X Y n p (.i64 v) B hBlock).toAlgKernel
      (block1DFootprint Y n B (s.pids 0))
      (block1DFootprint X n B (s.pids 0))
      s := by
  cases storage <;>
  · change PairRel _ _ (SeededDropout.rawSource _ X Y n p (.i64 v) B hBlock).toAlgKernel.body s
    dsimp only [SeededDropout.rawSource, SeededDropout.runtimeKernel,
      SeededDropout.probabilityArgument, ScalarArgument.fp32, ComputeKernel.withScalarArguments,
      ComputeKernel.inputs, ComputeKernel.outputs, ComputeKernel.surfaceBody,
      ScalarArgument.statement, ScalarArgument.dtype, ScalarArgument.name, ScalarArgument.value,
      ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Random.i32ArangeSize, Except.bind, bind, List.map, List.cons_append, List.nil_append]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt])
      (evalOp_rand_ex _ _ _ _ (v : Int) (fun i : TileIndex [B] => ((s.pids 0 * B + i.1.val : Nat) : Int))
        (by simp) (by simp; rfl) hSeedOk (fun i => hOffOk (s.pids 0) i.1.val hpid i.1.isLt)) (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

private theorem seeded_dropout_program_u32 (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (v : Nat) (B numBlocks : Nat) (hBlock : Random.ArangeSizeDomain B)
    (s : BlockState) (hpid : s.pids 0 < numBlocks)
    (hSeedOk : Random.IntegerType.u32.inRange (v : Int) = Bool.true)
    (hOffOk : ∀ pid j : Nat, pid < numBlocks → j < B → Random.IntegerType.i32.inRange ((pid * B + j : Nat) : Int) = Bool.true) :
    ProgramStructural
      (SeededDropout.rawSource storage X Y n p (.u32 v) B hBlock).toAlgKernel
      (block1DFootprint Y n B (s.pids 0))
      (block1DFootprint X n B (s.pids 0))
      s := by
  cases storage <;>
  · change PairRel _ _ (SeededDropout.rawSource _ X Y n p (.u32 v) B hBlock).toAlgKernel.body s
    dsimp only [SeededDropout.rawSource, SeededDropout.runtimeKernel,
      SeededDropout.probabilityArgument, ScalarArgument.fp32, ComputeKernel.withScalarArguments,
      ComputeKernel.inputs, ComputeKernel.outputs, ComputeKernel.surfaceBody,
      ScalarArgument.statement, ScalarArgument.dtype, ScalarArgument.name, ScalarArgument.value,
      ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Random.i32ArangeSize, Except.bind, bind, List.map, List.cons_append, List.nil_append]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt])
      (evalOp_rand_ex _ _ _ _ (v : Int) (fun i : TileIndex [B] => ((s.pids 0 * B + i.1.val : Nat) : Int))
        (by simp) (by simp; rfl) hSeedOk (fun i => hOffOk (s.pids 0) i.1.val hpid i.1.isLt)) (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

private theorem seeded_dropout_program_u64 (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (v : Nat) (B numBlocks : Nat) (hBlock : Random.ArangeSizeDomain B)
    (s : BlockState) (hpid : s.pids 0 < numBlocks)
    (hSeedOk : Random.IntegerType.u64.inRange (v : Int) = Bool.true)
    (hOffOk : ∀ pid j : Nat, pid < numBlocks → j < B → Random.IntegerType.i32.inRange ((pid * B + j : Nat) : Int) = Bool.true) :
    ProgramStructural
      (SeededDropout.rawSource storage X Y n p (.u64 v) B hBlock).toAlgKernel
      (block1DFootprint Y n B (s.pids 0))
      (block1DFootprint X n B (s.pids 0))
      s := by
  cases storage <;>
  · change PairRel _ _ (SeededDropout.rawSource _ X Y n p (.u64 v) B hBlock).toAlgKernel.body s
    dsimp only [SeededDropout.rawSource, SeededDropout.runtimeKernel,
      SeededDropout.probabilityArgument, ScalarArgument.fp32, ComputeKernel.withScalarArguments,
      ComputeKernel.inputs, ComputeKernel.outputs, ComputeKernel.surfaceBody,
      ScalarArgument.statement, ScalarArgument.dtype, ScalarArgument.name, ScalarArgument.value,
      ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Random.i32ArangeSize, Except.bind, bind, List.map, List.cons_append, List.nil_append]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt])
      (evalOp_rand_ex _ _ _ _ (v : Int) (fun i : TileIndex [B] => ((s.pids 0 * B + i.1.val : Nat) : Int))
        (by simp) (by simp; rfl) hSeedOk (fun i => hOffOk (s.pids 0) i.1.val hpid i.1.isLt)) (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [B] => s.pids 0 * B + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [B] => decide (s.pids 0 * B + i.1.val < n)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

private theorem seeded_dropout_program (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B numBlocks : Nat)
    (hBlock : Random.ArangeSizeDomain B)
    (s : BlockState) (hpid : s.pids 0 < numBlocks)
    (hDom : SeededDropoutDomain seed B numBlocks) :
    ProgramStructural
      (SeededDropout.rawSource storage X Y n p seed B hBlock).toAlgKernel
      (block1DFootprint Y n B (s.pids 0))
      (block1DFootprint X n B (s.pids 0))
      s := by
  rcases hDom with ⟨hSeedOk, hOffOk⟩
  cases seed with
  | i32 v => exact seeded_dropout_program_i32 storage X Y n p v B numBlocks hBlock s hpid hSeedOk hOffOk
  | i64 v => exact seeded_dropout_program_i64 storage X Y n p v B numBlocks hBlock s hpid hSeedOk hOffOk
  | u32 v => exact seeded_dropout_program_u32 storage X Y n p v B numBlocks hBlock s hpid hSeedOk hOffOk
  | u64 v => exact seeded_dropout_program_u64 storage X Y n p v B numBlocks hBlock s hpid hSeedOk hOffOk

/-- Whole-grid structural theorem for `seeded_dropout` (`SeededDropout.rawSource`), uniformly
covering all 6 `Storage` dtypes and all 4 `IntegerArgument` seed ABI kinds.
Host mode notes: `seeded_dropout.py` launches 1D `triton.cdiv(n, 1024)` blocks in FP32 with
`n < 2^31` and `seed ∈ [-2^63, 2^64)`. Makes zero floating-point value claims. -/
theorem seeded_dropout_structural (storage : Storage) (X Y : RegionName)
    (n : Nat) (p : ℝ) (seed : IntegerArgument) (B numBlocks : Nat)
    (hBlock : Random.ArangeSizeDomain B)
    (hDom : SeededDropoutDomain seed B numBlocks) (s : BlockState) :
    GridStructural
      (SeededDropout.rawSource storage X Y n p seed B hBlock).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => block1DFootprint Y n B (idx.toPids 0))
      (fun idx => block1DFootprint X n B (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · have hp : (st.withGridIndex idx).pids 0 < numBlocks := by
      simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using grid1_pid0_lt idx
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      seeded_dropout_program storage X Y n p seed B numBlocks hBlock (st.withGridIndex idx) hp hDom
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

end SeededDropout

/-! ## Row 6: `fused_activation` (`FusedActivation.sourceKernel`) -/

section FusedActivation

open VeriTile.Bench.Repairs

/-- Tight per-program read domain of `fused_activation`: reads `X` and `I` at active block offsets
`pid * BLOCK_SIZE + j < xnumel`, plus `B` only at the exact cyclic modulo indices
`(pid * BLOCK_SIZE + j) % num_weights`. -/
def fusedActivationRead (X B I : RegionName) (num_weights xnumel BLOCK_SIZE pid : Nat) :
    WriteFootprint :=
  fun a =>
    ((a.1 = X ∨ a.1 = I) ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ pid * BLOCK_SIZE + j < xnumel ∧ a.2 = pid * BLOCK_SIZE + j) ∨
    (a.1 = B ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ pid * BLOCK_SIZE + j < xnumel ∧
        a.2 = (pid * BLOCK_SIZE + j) % num_weights)

theorem fused_activation_toAlgorithm_ok (X B I : RegionName)
    (num_weights xnumel BLOCK_SIZE : Nat) (multiplier : ℝ) (useSigmoid : Bool) :
    let ck := FusedActivation.sourceKernel X B I num_weights xnumel BLOCK_SIZE multiplier useSigmoid
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases useSigmoid <;> rfl

private theorem fused_activation_program (X B I : RegionName)
    (num_weights xnumel BLOCK_SIZE : Nat) (multiplier : ℝ) (useSigmoid : Bool)
    (hNW : 0 < num_weights) (s : BlockState) :
    ProgramStructural
      (FusedActivation.sourceKernel X B I num_weights xnumel BLOCK_SIZE multiplier useSigmoid).toAlgKernel
      (block1DFootprint X xnumel BLOCK_SIZE (s.pids 0))
      (fusedActivationRead X B I num_weights xnumel BLOCK_SIZE (s.pids 0))
      s := by
  have hNWne : num_weights ≠ 0 := Nat.ne_of_gt hNW
  cases useSigmoid
  · -- useSigmoid = false ("relu")
    change PairRel _ _ (FusedActivation.sourceKernel X B I num_weights xnumel BLOCK_SIZE multiplier Bool.false).toAlgKernel.body s
    dsimp only [FusedActivation.sourceKernel, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [hNWne]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * BLOCK_SIZE + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => Or.inl ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => (s.pids 0 * BLOCK_SIZE + i.1.val) % num_weights⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * BLOCK_SIZE + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => Or.inl ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.ifThenElse_const ?_
    rw [if_neg (by decide)]
    dsimp only [List.cons_append, List.nil_append]
    refine PairRel.ifThen_const ?_
    rw [if_pos (by decide)]
    dsimp only [List.cons_append, List.nil_append]
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * BLOCK_SIZE + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)
  · -- useSigmoid = true ("sigmoid")
    change PairRel _ _ (FusedActivation.sourceKernel X B I num_weights xnumel BLOCK_SIZE multiplier Bool.true).toAlgKernel.body s
    dsimp only [FusedActivation.sourceKernel, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind]
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
    refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [hNWne]; rfl) ?_
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * BLOCK_SIZE + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => Or.inl ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => (s.pids 0 * BLOCK_SIZE + i.1.val) % num_weights⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_load_region_mask
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * BLOCK_SIZE + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) (by simp; rfl)
      (fun i hi => Or.inl ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun _ _ => ?_)
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.ifThenElse_const ?_
    simp only [↓reduceIte, List.cons_append, List.nil_append]
    refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
    refine PairRel.store_region_mask_last
      (offs := ⟨fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * BLOCK_SIZE + i.1.val⟩)
      (masks := ⟨fun i : TileIndex [BLOCK_SIZE] => decide (s.pids 0 * BLOCK_SIZE + i.1.val < xnumel)⟩)
      (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
      (by simp; rfl) ⟨_, by simp; rfl⟩ (by simp; rfl)
      (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

/-- Whole-grid structural theorem for `fused_activation` (`FusedActivation.sourceKernel`), covering
both constexpr activation branches (`useSigmoid = true` for `"sigmoid"` and `useSigmoid = false`
for `"relu"`). Host mode notes: `fused_activation.py` launches 1D `triton.cdiv(xnumel, BLOCK_SIZE)`
blocks with `0 < num_weights` (nonempty bias, `fused_activation.py:62`), `BLOCK_SIZE = min(2048,
next_power_of_2(xnumel))`, `multiplier = 0.5`, and cyclic modulo bias indexing `index % num_weights`.
Makes zero floating-point value claims. -/
theorem fused_activation_structural (X B I : RegionName)
    (num_weights xnumel BLOCK_SIZE numBlocks : Nat) (multiplier : ℝ) (useSigmoid : Bool)
    (hNW : 0 < num_weights) (s : BlockState) :
    GridStructural
      (FusedActivation.sourceKernel X B I num_weights xnumel BLOCK_SIZE multiplier useSigmoid).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => block1DFootprint X xnumel BLOCK_SIZE (idx.toPids 0))
      (fun idx => fusedActivationRead X B I num_weights xnumel BLOCK_SIZE (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      fused_activation_program X B I num_weights xnumel BLOCK_SIZE multiplier useSigmoid hNW (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

end FusedActivation

/-! ## Row 7: `geglu_tanh_triton` (`GegluTanhTriton.forwardKernel` & `backwardKernel`) -/

section GegluTanhTriton

open VeriTile.Bench.Repairs

/-- Tight per-program read domain of `geglu_tanh_triton` forward: reads `a` and `b` on block `pid`. -/
def gegluFwdRead (a b : RegionName) (count block pid : Nat) : WriteFootprint :=
  fun x => (x.1 = a ∨ x.1 = b) ∧ ∃ j : Nat, j < block ∧ pid * block + j < count ∧ x.2 = pid * block + j

/-- Owned in-place output footprint of `geglu_tanh_triton` backward: writes `a` and `b` on block `pid`. -/
def gegluBwdOwn (a b : RegionName) (count block pid : Nat) : WriteFootprint :=
  fun x => (x.1 = a ∨ x.1 = b) ∧ ∃ j : Nat, j < block ∧ pid * block + j < count ∧ x.2 = pid * block + j

/-- Tight per-program read domain of `geglu_tanh_triton` backward: reads `dc`, `a`, `b` on block `pid`. -/
def gegluBwdRead (dc a b : RegionName) (count block pid : Nat) : WriteFootprint :=
  fun x => ((x.1 = dc ∨ x.1 = a) ∨ x.1 = b) ∧
    ∃ j : Nat, j < block ∧ pid * block + j < count ∧ x.2 = pid * block + j

theorem geglu_tanh_triton_fwd_toAlgorithm_ok (a b c : RegionName) (count block : Nat) :
    let ck := GegluTanhTriton.forwardKernel a b c count block
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

theorem geglu_tanh_triton_bwd_toAlgorithm_ok (dc a b : RegionName) (count block : Nat) :
    let ck := GegluTanhTriton.backwardKernel dc a b count block
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem geglu_tanh_triton_fwd_program (a b c : RegionName) (count block : Nat) (s : BlockState) :
    ProgramStructural
      (GegluTanhTriton.forwardKernel a b c count block).toAlgKernel
      (block1DFootprint c count block (s.pids 0))
      (gegluFwdRead a b count block (s.pids 0))
      s := by
  change PairRel _ _ (GegluTanhTriton.forwardKernel a b c count block).toAlgKernel.body s
  dsimp only [GegluTanhTriton.forwardKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- program_id, col_offsets, mask
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
  -- __veritile_load_0, a_row, b_row
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul])
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (by simp)
    (fun i hi => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul])
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (by simp)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  -- sqrt_2_over_pi, a_cubed, tanh_arg, tanh_result, geglu_a, c_row (pure opaque FP!)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- store c
  refine PairRel.store_region_mask_last
    (offs := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul])
    ⟨_, by simp; rfl⟩
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o ⟨hr, j, hjB, hjN, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjN, hr.symm, ho.symm⟩)

/-- Whole-grid structural theorem for `geglu_tanh_triton` forward (`GegluTanhTriton.forwardKernel`).
Host mode notes: `geglu_tanh_triton.py` launches 1D `triton.cdiv(count, 128)` blocks in FP32
with `libdevice.tanh`. Makes zero floating-point value claims. -/
theorem geglu_tanh_triton_fwd_structural (a b c : RegionName) (count block numBlocks : Nat) (s : BlockState) :
    GridStructural
      (GegluTanhTriton.forwardKernel a b c count block).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => block1DFootprint c count block (idx.toPids 0))
      (fun idx => gegluFwdRead a b count block (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      geglu_tanh_triton_fwd_program a b c count block (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

private theorem geglu_tanh_triton_bwd_program (dc a b : RegionName) (count block : Nat) (s : BlockState) :
    ProgramStructural
      (GegluTanhTriton.backwardKernel dc a b count block).toAlgKernel
      (gegluBwdOwn a b count block (s.pids 0))
      (gegluBwdRead dc a b count block (s.pids 0))
      s := by
  change PairRel _ _ (GegluTanhTriton.backwardKernel dc a b count block).toAlgKernel.body s
  dsimp only [GegluTanhTriton.backwardKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- program_id, col_offsets, mask
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
  -- dc_row, __veritile_load_0, a_row, b_row
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul])
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (by simp)
    (fun i hi => ⟨Or.inl (Or.inl rfl), i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul])
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (by simp)
    (fun i hi => ⟨Or.inl (Or.inr rfl), i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_region_maskOther
    (offs := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul])
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (by simp)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  -- 10 pure opaque FP backward statements (sqrt_2_over_pi .. da_row)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- store a, store b
  refine PairRel.store_region_mask_two
    (offs₁ := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (offs₂ := ⟨fun i : TileIndex [block] => s.pids 0 * block + i.1.val⟩)
    (masks₁ := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (masks₂ := ⟨fun i : TileIndex [block] => decide (s.pids 0 * block + i.1.val < count)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [int_toNat_natAddMul]) ⟨_, by simp; rfl⟩
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (by simp [int_toNat_natAddMul]) ⟨_, by simp; rfl⟩
    (by simp; funext i; exact int_lt_nat_decide (s.pids 0 * block + i.1.val) count)
    (fun i hi => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o hown => by
      rcases hown with ⟨rfl | rfl, j, hjB, hjC, rfl⟩
      · exact Or.inl ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩
      · exact Or.inr ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩)

/-- Whole-grid structural theorem for `geglu_tanh_triton` backward (`GegluTanhTriton.backwardKernel`).
Writes gradients in-place into `a` and `b`. Makes zero floating-point value claims. -/
theorem geglu_tanh_triton_bwd_structural (dc a b : RegionName) (count block numBlocks : Nat) (s : BlockState) :
    GridStructural
      (GegluTanhTriton.backwardKernel dc a b count block).toAlgKernel
      ⟨[numBlocks]⟩
      (fun idx => gegluBwdOwn a b count block (idx.toPids 0))
      (fun idx => gegluBwdRead dc a b count block (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      geglu_tanh_triton_bwd_program dc a b count block (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, _, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, _, ho₂⟩
    exact hne (grid1_ext (block1D_disjoint hj₁ hj₂ (ho₁.symm.trans ho₂)))

end GegluTanhTriton

/-! ## Row 8: `swiglu_fwd` (`SwigluFwd.sourceKernel`) -/

section SwigluFwd

open VeriTile.Bench.Repairs

/-- Tight per-program 2D read domain of `swiglu_fwd`: reads tile `(row, colBlock)` from `X` and `Y`. -/
def swigluFwdRead (X Y : RegionName) (sx sy cols block row colBlock : Nat) : WriteFootprint :=
  fun a =>
    grid2DFootprint X sx cols block row colBlock a ∨
    grid2DFootprint Y sy cols block row colBlock a

theorem swiglu_fwd_toAlgorithm_ok (X Y OUT : RegionName) (sx sy so cols block : Nat) :
    let ck := SwigluFwd.sourceKernel X Y OUT sx sy so cols block
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem ptrAdd_row_cols_eq {block : Nat} (reg : RegionName) (row stride startCol : Nat) :
    Tile.ptrAdd Broadcast.scalarL
      (Tile.ptrAdd Broadcast.nil (Tile.scalar (reg, 0)) (Tile.bop NumericDType.nat.mul Broadcast.nil (Tile.scalar row) (Tile.scalar stride)))
      (Tile.bop NumericDType.nat.add Broadcast.scalarL (Tile.scalar startCol) (Tile.vec fun i : Fin block => i.val)) =
    ⟨fun i : TileIndex [block] => (reg, row * stride + (startCol + i.1.val))⟩ := by
  change (⟨fun i => (reg, (0 + row * stride) + (startCol + i.1.val))⟩ : Tile .ptr [block]) = _
  congr 1; funext i; exact Prod.ext rfl (by rw [Nat.zero_add])

private theorem swiglu_fwd_program (X Y OUT : RegionName) (sx sy so cols block : Nat) (s : BlockState) :
    ProgramStructural
      (SwigluFwd.sourceKernel X Y OUT sx sy so cols block).toAlgKernel
      (grid2DFootprint OUT so cols block (s.pids 0) (s.pids 1))
      (swigluFwdRead X Y sx sy cols block (s.pids 0) (s.pids 1))
      s := by
  change PairRel _ _ (SwigluFwd.sourceKernel X Y OUT sx sy so cols block).toAlgKernel.body s
  dsimp only [SwigluFwd.sourceKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- row, start_col, X, Y, OUT, cols
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- load X, cast x, load Y, cast y, out
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (X, s.pids 0 * sx + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_cols_eq X (s.pids 0) sx (s.pids 1 * block))
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (Y, s.pids 0 * sy + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_cols_eq Y (s.pids 0) sy (s.pids 1 * block))
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- store OUT
  refine PairRel.store_ptr_mask_last
    (ptrs := ⟨fun i : TileIndex [block] => (OUT, s.pids 0 * so + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_cols_eq OUT (s.pids 0) so (s.pids 1 * block))
    ⟨_, by simp; rfl⟩ (by simp [Tile.cop]; rfl)
    (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o ⟨hr, j, hjB, hjC, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, hr.symm, ho.symm⟩)

/-- Whole-grid structural theorem for `swiglu_fwd` (`SwigluFwd.sourceKernel`).
Host mode notes: 2D grid `(M, triton.cdiv(cols, BLOCK_N))`. Requires `cols ≤ so`
unconditionally (the host enforces `so ≥ N` when `M > 1` at `swiglu_fwd.py:74`, so a
single-row call with `so < N` is outside this theorem). Makes zero floating-point value claims. -/
theorem swiglu_fwd_structural (X Y OUT : RegionName) (sx sy so cols block M numColBlocks : Nat)
    (hStride : cols ≤ so) (s : BlockState) :
    GridStructural
      (SwigluFwd.sourceKernel X Y OUT sx sy so cols block).toAlgKernel
      ⟨[M, numColBlocks]⟩
      (fun idx => grid2DFootprint OUT so cols block (idx.toPids 0) (idx.toPids 1))
      (fun idx => swigluFwdRead X Y sx sy cols block (idx.toPids 0) (idx.toPids 1))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      swiglu_fwd_program X Y OUT sx sy so cols block (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hc₂, ho₂⟩
    obtain ⟨hr, hc⟩ := grid2D_disjoint hStride hj₁ hc₁ hj₂ hc₂ (ho₁.symm.trans ho₂)
    exact hne (grid2_ext hr hc)

end SwigluFwd

/-! ## Row 9: `swiglu_backward` (`SwigluBackward.sourceKernel`) -/

section SwigluBackward

open VeriTile.Bench.Repairs

/-- Owned 2D output footprint of `swiglu_backward`: writes `DX`, `DY`, and (when `recompute = true`) `OUT`. -/
def swigluBwdOwn (OUT DX DY : RegionName) (so sdx sdy cols block : Nat) (recompute : Bool)
    (row colBlock : Nat) : WriteFootprint :=
  fun a =>
    (grid2DFootprint DX sdx cols block row colBlock a ∨
     grid2DFootprint DY sdy cols block row colBlock a) ∨
    (recompute = Bool.true ∧ grid2DFootprint OUT so cols block row colBlock a)

/-- Tight per-program 2D read domain of `swiglu_backward`: reads tile `(row, colBlock)` from `X`, `Y`, `DOUT`. -/
def swigluBwdRead (X Y DOUT : RegionName) (sx sy sd cols block row colBlock : Nat) :
    WriteFootprint :=
  fun a =>
    (grid2DFootprint X sx cols block row colBlock a ∨
     grid2DFootprint Y sy cols block row colBlock a) ∨
    grid2DFootprint DOUT sd cols block row colBlock a

theorem swiglu_backward_toAlgorithm_ok (X Y DOUT OUT DX DY : RegionName)
    (sx sy sd so sdx sdy cols block : Nat) (recompute : Bool) :
    let ck := SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block recompute
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases recompute <;> rfl

private theorem swiglu_backward_ptrRow {block : Nat} (s : BlockState) (reg : RegionName) (stride : Nat) :
    Tile.ptrAdd Broadcast.scalarL
      (Tile.ptrAdd Broadcast.nil (Tile.scalar (reg, 0)) (Tile.bop NumericDType.nat.mul Broadcast.nil (Tile.scalar (s.pids 0)) (Tile.scalar stride)))
      (Tile.bop NumericDType.nat.add Broadcast.scalarL (Tile.bop NumericDType.nat.mul Broadcast.nil (Tile.scalar (s.pids 1)) (Tile.scalar block)) (Tile.vec fun i : Fin block => i.val)) =
    ⟨fun i : TileIndex [block] => (reg, s.pids 0 * stride + (s.pids 1 * block + i.1.val))⟩ := by
  change (⟨fun i => (reg, (0 + s.pids 0 * stride) + (s.pids 1 * block + i.1.val))⟩ : Tile .ptr [block]) = _
  congr 1; funext i; exact Prod.ext rfl (by rw [Nat.zero_add])

private theorem swiglu_backward_program_false (X Y DOUT OUT DX DY : RegionName)
    (sx sy sd so sdx sdy cols block : Nat) (s : BlockState) :
    ProgramStructural
      (SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block Bool.false).toAlgKernel
      (swigluBwdOwn OUT DX DY so sdx sdy cols block Bool.false (s.pids 0) (s.pids 1))
      (swigluBwdRead X Y DOUT sx sy sd cols block (s.pids 0) (s.pids 1))
      s := by
  change PairRel _ _ (SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block Bool.false).toAlgKernel.body s
  dsimp only [SwigluBackward.sourceKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.ifThen_const ?_
  simp only [Bool.false_eq_true, ↓reduceIte]
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- loads X, Y, DOUT + casts (opaque loaded tiles via assign_load_ptr_maskOther_ex)
  refine PairRel.assign_load_ptr_maskOther_ex
    (ptrs := ⟨fun i : TileIndex [block] => (X, s.pids 0 * sx + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s X sx)
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inl (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)) (fun _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther_ex
    (ptrs := ⟨fun i : TileIndex [block] => (Y, s.pids 0 * sy + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s Y sy)
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inl (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)) (fun _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther_ex
    (ptrs := ⟨fun i : TileIndex [block] => (DOUT, s.pids 0 * sd + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s DOUT sd)
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) (fun _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- x_sigmoid, dx, dy
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.of_stepStmts_eq (stepStmts_drop_trailing_ifFalse _ _ _) ?_
  refine PairRel.store_ptr_mask_two
    (ptrs₁ := ⟨fun i : TileIndex [block] => (DX, s.pids 0 * sdx + (s.pids 1 * block + i.1.val))⟩)
    (ptrs₂ := ⟨fun i : TileIndex [block] => (DY, s.pids 0 * sdy + (s.pids 1 * block + i.1.val))⟩)
    (masks₁ := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (masks₂ := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s DX sdx) ⟨_, by simp; rfl⟩ (by simp [Tile.cop]; rfl)
    (by simp; exact swiglu_backward_ptrRow s DY sdy) ⟨_, by simp; rfl⟩ (by simp [Tile.cop]; rfl)
    (fun i hi => Or.inl (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩))
    (fun i hi => Or.inl (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩))
    (fun r o hown => by
      rcases hown with (⟨rfl, j, hjB, hjC, rfl⟩ | ⟨rfl, j, hjB, hjC, rfl⟩) | ⟨hf, _⟩
      · exact Or.inl ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩
      · exact Or.inr ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩
      · cases hf)

private theorem swiglu_backward_program_true (X Y DOUT OUT DX DY : RegionName)
    (sx sy sd so sdx sdy cols block : Nat) (s : BlockState) :
    ProgramStructural
      (SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block Bool.true).toAlgKernel
      (swigluBwdOwn OUT DX DY so sdx sdy cols block Bool.true (s.pids 0) (s.pids 1))
      (swigluBwdRead X Y DOUT sx sy sd cols block (s.pids 0) (s.pids 1))
      s := by
  change PairRel _ _ (SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block Bool.true).toAlgKernel.body s
  dsimp only [SwigluBackward.sourceKernel, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.ifThen_const ?_
  simp only [↓reduceIte, List.cons_append, List.nil_append]
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  -- loads X, Y, DOUT + casts (opaque loaded tiles via assign_load_ptr_maskOther_ex)
  refine PairRel.assign_load_ptr_maskOther_ex
    (ptrs := ⟨fun i : TileIndex [block] => (X, s.pids 0 * sx + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s X sx)
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inl (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)) (fun _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther_ex
    (ptrs := ⟨fun i : TileIndex [block] => (Y, s.pids 0 * sy + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s Y sy)
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inl (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)) (fun _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther_ex
    (ptrs := ⟨fun i : TileIndex [block] => (DOUT, s.pids 0 * sd + (s.pids 1 * block + i.1.val))⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0.0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s DOUT sd)
    (by simp [Tile.cop]; rfl) (by simp)
    (fun i hi => Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) (fun _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- x_sigmoid, dx, dy
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.of_stepStmts_eq (stepStmts_flat_trailing_ifTrue _ _ _) ?_
  dsimp only [List.cons_append, List.nil_append]
  refine PairRel.store_ptr_mask_two_assign_one
    (ptrs₁ := ⟨fun i : TileIndex [block] => (DX, s.pids 0 * sdx + (s.pids 1 * block + i.1.val))⟩)
    (ptrs₂ := ⟨fun i : TileIndex [block] => (DY, s.pids 0 * sdy + (s.pids 1 * block + i.1.val))⟩)
    (ptrs₃ := ⟨fun i : TileIndex [block] => (OUT, s.pids 0 * so + (s.pids 1 * block + i.1.val))⟩)
    (masks₁ := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (masks₂ := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (masks₃ := ⟨fun i : TileIndex [block] => decide (s.pids 1 * block + i.1.val < cols)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [Op.SafeAt])
    (by simp; exact swiglu_backward_ptrRow s DX sdx) ⟨_, by simp; rfl⟩ (by simp [Tile.cop]; rfl)
    (by simp; exact swiglu_backward_ptrRow s DY sdy) ⟨_, by simp; rfl⟩ (by simp [Tile.cop]; rfl)
    ⟨_, by simp; rfl⟩
    (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
    (fun _ => by simp; exact swiglu_backward_ptrRow s OUT so)
    (fun _ => ⟨_, by simp; rfl⟩)
    (fun _ => by simp [Tile.cop]; rfl)
    (fun i hi => Or.inl (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩))
    (fun i hi => Or.inl (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩))
    (fun i hi => Or.inr ⟨rfl, rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o hown => by
      rcases hown with (⟨rfl, j, hjB, hjC, rfl⟩ | ⟨rfl, j, hjB, hjC, rfl⟩) | ⟨_, rfl, j, hjB, hjC, rfl⟩
      · exact Or.inl (Or.inl ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩)
      · exact Or.inl (Or.inr ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩)
      · exact Or.inr ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩)

private theorem swiglu_backward_program (X Y DOUT OUT DX DY : RegionName)
    (sx sy sd so sdx sdy cols block : Nat) (recompute : Bool) (s : BlockState) :
    ProgramStructural
      (SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block recompute).toAlgKernel
      (swigluBwdOwn OUT DX DY so sdx sdy cols block recompute (s.pids 0) (s.pids 1))
      (swigluBwdRead X Y DOUT sx sy sd cols block (s.pids 0) (s.pids 1))
      s := by
  cases recompute
  · exact swiglu_backward_program_false X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block s
  · exact swiglu_backward_program_true X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block s

/-- Whole-grid structural theorem for `swiglu_backward` (`SwigluBackward.sourceKernel`), covering
both `RECOMPUTE_OUTPUT = false` (2 output buffers `DX`, `DY`) and `RECOMPUTE_OUTPUT = true`
(3 output buffers `DX`, `DY`, `OUT`). Host mode notes: 2D grid `(M, triton.cdiv(cols, BLOCK_N))`
with non-overlapping output row strides (`cols ≤ sdx`, `cols ≤ sdy`, and `cols ≤ so` when
recomputing; `swiglu_backward.py:104-121` checks row strides and that `dxy`/`out` do not overlap
the inputs). Modeling note: `hDxDy : DX ≠ DY` models `DX` and `DY` as separate regions; the
shipped host passes two halves of one `dxy` buffer (stride `2N`, `dx, dy = dxy.chunk(2, dim=-1)`),
which this region model does not express. Cross-program disjointness still holds there because
the two halves never overlap across rows. Zero FP value claims. -/
theorem swiglu_backward_structural (X Y DOUT OUT DX DY : RegionName)
    (sx sy sd so sdx sdy cols block M numColBlocks : Nat) (recompute : Bool)
    (hSdx : cols ≤ sdx) (hSdy : cols ≤ sdy) (hSo : recompute = Bool.true → cols ≤ so)
    (hDxDy : DX ≠ DY) (hDxOut : recompute = Bool.true → DX ≠ OUT)
    (hDyOut : recompute = Bool.true → DY ≠ OUT) (s : BlockState) :
    GridStructural
      (SwigluBackward.sourceKernel X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block recompute).toAlgKernel
      ⟨[M, numColBlocks]⟩
      (fun idx => swigluBwdOwn OUT DX DY so sdx sdy cols block recompute (idx.toPids 0) (idx.toPids 1))
      (fun idx => swigluBwdRead X Y DOUT sx sy sd cols block (idx.toPids 0) (idx.toPids 1))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      swiglu_backward_program X Y DOUT OUT DX DY sx sy sd so sdx sdy cols block recompute (st.withGridIndex idx)
  · rcases h₁ with (⟨hr₁, j₁, hj₁, hc₁, ho₁⟩ | ⟨hr₁, j₁, hj₁, hc₁, ho₁⟩) | ⟨hrec, hr₁, j₁, hj₁, hc₁, ho₁⟩ <;>
    rcases h₂ with (⟨hr₂, j₂, hj₂, hc₂, ho₂⟩ | ⟨hr₂, j₂, hj₂, hc₂, ho₂⟩) | ⟨hrec₂, hr₂, j₂, hj₂, hc₂, ho₂⟩
    · obtain ⟨hr, hc⟩ := grid2D_disjoint hSdx hj₁ hc₁ hj₂ hc₂ (ho₁.symm.trans ho₂)
      exact hne (grid2_ext hr hc)
    · exact hDxDy (hr₁.symm.trans hr₂)
    · exact hDxOut hrec₂ (hr₁.symm.trans hr₂)
    · exact hDxDy (hr₂.symm.trans hr₁)
    · obtain ⟨hr, hc⟩ := grid2D_disjoint hSdy hj₁ hc₁ hj₂ hc₂ (ho₁.symm.trans ho₂)
      exact hne (grid2_ext hr hc)
    · exact hDyOut hrec₂ (hr₁.symm.trans hr₂)
    · exact hDxOut hrec (hr₂.symm.trans hr₁)
    · exact hDyOut hrec (hr₂.symm.trans hr₁)
    · obtain ⟨hr, hc⟩ := grid2D_disjoint (hSo hrec) hj₁ hc₁ hj₂ hc₂ (ho₁.symm.trans ho₂)
      exact hne (grid2_ext hr hc)

end SwigluBackward

/-! ## Row 10: `swiglu_triton` (`SwigluTriton.forwardKernel` & `backwardKernel`) -/

section SwigluTriton

open VeriTile.Bench.Repairs
open VeriTile.Bench.TritonBenchG.SwigluTriton (Storage)

/-- Tight per-program read domain of `swiglu_triton` forward: reads row `row` of `a_ptr` and `b_ptr`. -/
def swigluTritonFwdRead (a_ptr b_ptr : RegionName) (stride n_cols BLOCK_SIZE row : Nat) :
    WriteFootprint :=
  fun a => (a.1 = a_ptr ∨ a.1 = b_ptr) ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * stride + j

/-- Owned in-place output footprint of `swiglu_triton` backward: writes row `row` of `a_ptr` and `b_ptr`. -/
def swigluTritonBwdOwn (a_ptr b_ptr : RegionName) (stride n_cols BLOCK_SIZE row : Nat) :
    WriteFootprint :=
  fun a => (a.1 = a_ptr ∨ a.1 = b_ptr) ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * stride + j

/-- Tight per-program read domain of `swiglu_triton` backward: reads row `row` of `dc_ptr`, `a_ptr`, `b_ptr`. -/
def swigluTritonBwdRead (dc_ptr a_ptr b_ptr : RegionName) (stride n_cols BLOCK_SIZE row : Nat) :
    WriteFootprint :=
  fun a => ((a.1 = dc_ptr ∨ a.1 = a_ptr) ∨ a.1 = b_ptr) ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * stride + j

theorem swiglu_triton_fwd_typed_toAlgorithm_ok (storage partner : Storage)
    (a_ptr b_ptr c_ptr : RegionName) (stride n_cols BLOCK_SIZE : Nat) :
    let ck := SwigluTriton.forwardTypedKernel storage partner a_ptr b_ptr c_ptr stride n_cols BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;> cases partner <;> rfl

theorem swiglu_triton_bwd_typed_toAlgorithm_ok (storage partner gradient : Storage)
    (dc_ptr a_ptr b_ptr : RegionName) (stride n_cols BLOCK_SIZE : Nat) :
    let ck := SwigluTriton.backwardTypedKernel storage partner gradient dc_ptr a_ptr b_ptr stride n_cols BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;> cases partner <;> cases gradient <;> rfl

theorem swiglu_triton_fwd_toAlgorithm_ok (a b c : RegionName) (stride cols block : Nat) :
    let ck := SwigluTriton.forwardKernel a b c stride cols block
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

theorem swiglu_triton_bwd_toAlgorithm_ok (dc a b : RegionName) (stride cols block : Nat) :
    let ck := SwigluTriton.backwardKernel dc a b stride cols block
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem ptrAdd_row_arange_eq {block : Nat} (reg : RegionName) (row stride : Nat) :
    Tile.ptrAdd Broadcast.scalarL
      (Tile.ptrAdd Broadcast.nil (Tile.scalar (reg, 0)) (Tile.scalar (row * stride)))
      (Tile.vec fun i : Fin block => i.val) =
    ⟨fun i : TileIndex [block] => (reg, row * stride + i.1.val)⟩ := by
  change (⟨fun i => (reg, (0 + row * stride) + i.1.val)⟩ : Tile .ptr [block]) = _
  congr 1; funext i; exact Prod.ext rfl (by rw [Nat.zero_add])

private theorem swiglu_triton_fwd_program (a b c : RegionName) (stride cols block : Nat) (s : BlockState) :
    ProgramStructural
      (SwigluTriton.forwardKernel a b c stride cols block).toAlgKernel
      (row1DFootprint c stride cols block (s.pids 0))
      (swigluTritonFwdRead a b stride cols block (s.pids 0))
      s := by
  change PairRel _ _ (SwigluTriton.forwardKernel a b c stride cols block).toAlgKernel.body s
  dsimp only [SwigluTriton.forwardKernel, SwigluTriton.forwardTypedKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- program_id, a_ptr, b_ptr, c_ptr, col_offsets, mask
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
  -- load a, cast a_row, load b
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (a, s.pids 0 * stride + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq a (s.pids 0) stride)
    (by simp; rfl) (by simp)
    (fun i hi => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (b, s.pids 0 * stride + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq b (s.pids 0) stride)
    (by simp; rfl) (by simp)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  -- __veritile_jit_0, __veritile_jit_1, c_row (pure opaque FP!)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- store c_ptr
  refine PairRel.store_ptr_mask_last
    (ptrs := ⟨fun i : TileIndex [block] => (c, s.pids 0 * stride + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq c (s.pids 0) stride)
    ⟨_, by simp; rfl⟩ (by simp; rfl)
    (fun i hi => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o ⟨hr, j, hjB, hjC, ho⟩ => ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, hr.symm, ho.symm⟩)

/-- Whole-grid structural theorem for `swiglu_triton` forward (`SwigluTriton.forwardKernel`).
Host mode notes: `swiglu_triton.py` launches 1D `(n_rows,)` blocks in FP32 with `stride = n_cols`,
`BLOCK_SIZE = next_power_of_2(n_cols) ≤ 65536`. Needs `∀ j, j < block → j < cols → j < stride`
(satisfied by `cols ≤ stride`). Makes zero floating-point value claims. -/
theorem swiglu_triton_fwd_structural (a b c : RegionName) (stride cols block n_rows : Nat)
    (hStride : ∀ j, j < block → j < cols → j < stride) (s : BlockState) :
    GridStructural
      (SwigluTriton.forwardKernel a b c stride cols block).toAlgKernel
      ⟨[n_rows]⟩
      (fun idx => row1DFootprint c stride cols block (idx.toPids 0))
      (fun idx => swigluTritonFwdRead a b stride cols block (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      swiglu_triton_fwd_program a b c stride cols block (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hc₂, ho₂⟩
    exact hne (grid1_ext (row1D_disjoint (hStride j₁ hj₁ hc₁) (hStride j₂ hj₂ hc₂) (ho₁.symm.trans ho₂)))

private theorem swiglu_triton_bwd_program (dc a b : RegionName) (stride cols block : Nat) (s : BlockState) :
    ProgramStructural
      (SwigluTriton.backwardKernel dc a b stride cols block).toAlgKernel
      (swigluTritonBwdOwn a b stride cols block (s.pids 0))
      (swigluTritonBwdRead dc a b stride cols block (s.pids 0))
      s := by
  change PairRel _ _ (SwigluTriton.backwardKernel dc a b stride cols block).toAlgKernel.body s
  dsimp only [SwigluTriton.backwardKernel, SwigluTriton.backwardTypedKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- program_id, dc_ptr, a_ptr, b_ptr, col_offsets, mask
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [int_toNat_natMul]; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp; rfl) ?_
  refine PairRel.assign_pure (by simp [Op.SafeAt]) (by simp [Tile.cop]; rfl) ?_
  -- dc_row, __veritile_load_0, a_row, b_row
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (dc, s.pids 0 * stride + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq dc (s.pids 0) stride)
    (by simp; rfl) (by simp)
    (fun i hi => ⟨Or.inl (Or.inl rfl), i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (a, s.pids 0 * stride + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq a (s.pids 0) stride)
    (by simp; rfl) (by simp)
    (fun i hi => ⟨Or.inl (Or.inr rfl), i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_load_ptr_maskOther
    (ptrs := ⟨fun i : TileIndex [block] => (b, s.pids 0 * stride + i.1.val)⟩)
    (masks := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (oth := ⟨fun _ => some (0 : ℝ)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq b (s.pids 0) stride)
    (by simp; rfl) (by simp)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩) ?_
  -- sig_a, silu_a, db_row, da_row (pure opaque FP!)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  refine PairRel.assign_pure_ex (by simp [Op.SafeAt]) ⟨_, by simp; rfl⟩ (fun _ _ => ?_)
  -- store a_ptr, store b_ptr
  refine PairRel.store_ptr_mask_two
    (ptrs₁ := ⟨fun i : TileIndex [block] => (a, s.pids 0 * stride + i.1.val)⟩)
    (ptrs₂ := ⟨fun i : TileIndex [block] => (b, s.pids 0 * stride + i.1.val)⟩)
    (masks₁ := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (masks₂ := ⟨fun i : TileIndex [block] => decide (i.1.val < cols)⟩)
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
    (by simp; exact ptrAdd_row_arange_eq a (s.pids 0) stride) ⟨_, by simp; rfl⟩ (by simp; rfl)
    (by simp; exact ptrAdd_row_arange_eq b (s.pids 0) stride) ⟨_, by simp; rfl⟩ (by simp; rfl)
    (fun i hi => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun i hi => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    (fun r o hown => by
      rcases hown with ⟨rfl | rfl, j, hjB, hjC, rfl⟩
      · exact Or.inl ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩
      · exact Or.inr ⟨(⟨j, hjB⟩, PUnit.unit), decide_eq_true hjC, rfl, rfl⟩)

/-- Whole-grid structural theorem for `swiglu_triton` backward (`SwigluTriton.backwardKernel`).
Writes gradients in-place into `a_ptr` and `b_ptr`. Makes zero floating-point value claims. -/
theorem swiglu_triton_bwd_structural (dc a b : RegionName) (stride cols block n_rows : Nat)
    (hStride : ∀ j, j < block → j < cols → j < stride) (s : BlockState) :
    GridStructural
      (SwigluTriton.backwardKernel dc a b stride cols block).toAlgKernel
      ⟨[n_rows]⟩
      (fun idx => swigluTritonBwdOwn a b stride cols block (idx.toPids 0))
      (fun idx => swigluTritonBwdRead dc a b stride cols block (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      swiglu_triton_bwd_program dc a b stride cols block (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hc₂, ho₂⟩
    exact hne (grid1_ext (row1D_disjoint (hStride j₁ hj₁ hc₁) (hStride j₂ hj₂ hc₂) (ho₁.symm.trans ho₂)))

end SwigluTriton

/-! ## Concrete Zero-Binder Non-Vacuity Witnesses (Frame + Cross-Block `read_locality`) -/

section ConcreteWitnesses

open VeriTile.Bench.Repairs

/-- Helper: build a 1D `GridIndex ⟨[n]⟩` from `(k : Nat)` with `hk : k < n`. -/
private def mkIdx1 {n : Nat} (k : Nat) (hk : k < n) : GridIndex ⟨[n]⟩ :=
  fun ax =>
    have h0 : ax.val = 0 := by
      have hlt := ax.isLt
      simp only [Grid.rank, List.length_cons, List.length_nil] at hlt
      omega
    ⟨k, by simpa [Grid.dim, h0] using hk⟩

private theorem mkIdx1_pid0 {n : Nat} (k : Nat) (hk : k < n) :
    (mkIdx1 k hk).toPids 0 = k := rfl

/-- Helper: build a 2D `GridIndex ⟨[m, n]⟩` from `(r, c)` with `hr : r < m`, `hc : c < n`. -/
private def mkIdx2 {m n : Nat} (r c : Nat) (hr : r < m) (hc : c < n) : GridIndex ⟨[m, n]⟩ :=
  fun ax =>
    match ax with
    | ⟨0, _⟩ => ⟨r, hr⟩
    | ⟨1, _⟩ => ⟨c, hc⟩

private theorem mkIdx2_pid0 {m n : Nat} (r c : Nat) (hr : r < m) (hc : c < n) :
    (mkIdx2 r c hr hc).toPids 0 = r := rfl

private theorem mkIdx2_pid1 {m n : Nat} (r c : Nat) (hr : r < m) (hc : c < n) :
    (mkIdx2 r c hr hc).toPids 1 = c := rfl

/-- Initial `BlockState` for the `adam_update_triton` witness with runtime scalar registers bound. -/
private noncomputable def adamWitnessState : BlockState :=
  ((((default : BlockState).setReg "lr" .real [] (Tile.scalar (some (0.01 : ℝ)))).setReg
      "wd" .real [] (Tile.scalar (some (0.1 : ℝ)))).setReg
      "beta1" .real [] (Tile.scalar (some (0.9 : ℝ)))).setReg
      "beta2" .real [] (Tile.scalar (some (0.99 : ℝ)))

private theorem adamWitnessState_scalars : AdamScalarsBound adamWitnessState :=
  ⟨⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩⟩

/-- **Concrete zero-binder witness 1 (`adam_update_triton`):**
2 blocks of `BLOCK_SIZE = 4` over `chunk_elements = 6` (`n_elements = 6`). Proves ordinary launch
existence, exterior frame preservation on tail/input cells `("p_ptr", 6)` and `("grad_ptr", 0)`,
and concrete cross-block `read_locality`: perturbing block 1's inputs `("grad_ptr", 4)` and
`("p_ptr", 5)` leaves block 0's merged outputs `("p_ptr", 0)` and `("exp_avg_ptr", 3)` identical. -/
theorem witness_adam_update_triton_launch_frame_and_locality :
    let ck := AdamUpdateTriton.sourceKernel "p_ptr" "grad_ptr" "exp_avg_ptr" 6 6 4
    let g : Grid := ⟨[2]⟩
    let s0 := adamWitnessState
    let mPert : RegionName → Nat → MemCell := fun r o =>
      if (r = "grad_ptr" ∧ o = 4) ∨ (r = "p_ptr" ∧ o = 5) then MemCell.real 42.0 else s0.mem r o
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      F.mem "p_ptr" 6 = s0.mem "p_ptr" 6 ∧ F.mem "grad_ptr" 0 = s0.mem "grad_ptr" 0) ∧
    (∀ F F', Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      Kernel.GridLaunchedOrdinary ck.toAlgKernel g { s0 with mem := mPert } F' →
      F'.mem "p_ptr" 0 = F.mem "p_ptr" 0 ∧ F'.mem "exp_avg_ptr" 3 = F.mem "exp_avg_ptr" 3) := by
  dsimp only
  have hS := adam_update_triton_structural "p_ptr" "grad_ptr" "exp_avg_ptr" 6 6 4 2
    adamWitnessState adamWitnessState_scalars
  refine ⟨rfl, hS.launch_exists, ?_, ?_⟩
  · intro F hF
    refine ⟨hS.frame F hF "p_ptr" 6 (fun idx h => ?_), hS.frame F hF "grad_ptr" 0 (fun idx h => ?_)⟩
    · rcases h with ⟨_, j, _, hjC, ho⟩; omega
    · rcases h with ⟨hr | hr, _⟩ <;> simp at hr
  · intro F F' hF hF'
    let idx0 : GridIndex ⟨[2]⟩ := mkIdx1 0 (by omega)
    have hAgree : ∀ r o, adamUpdateRead "p_ptr" "grad_ptr" "exp_avg_ptr" 6 4 (idx0.toPids 0) (r, o) →
        (if (r = "grad_ptr" ∧ o = 4) ∨ (r = "p_ptr" ∧ o = 5) then MemCell.real 42.0 else adamWitnessState.mem r o) =
          adamWitnessState.mem r o := by
      intro r o hR
      rcases hR with ⟨_, j, hjB, _, ho⟩
      rw [mkIdx1_pid0] at ho
      have hne4 : o ≠ 4 := by omega
      have hne5 : o ≠ 5 := by omega
      simp [hne4, hne5]
    have hLoc := hS.read_locality _ F F' hF hF' idx0 hAgree
    refine ⟨hLoc "p_ptr" 0 ⟨Or.inl rfl, 0, by omega, by rw [mkIdx1_pid0]; omega, by rw [mkIdx1_pid0]⟩,
            hLoc "exp_avg_ptr" 3 ⟨Or.inr rfl, 3, by omega, by rw [mkIdx1_pid0]; omega, by rw [mkIdx1_pid0]⟩⟩

/-- Concrete initial memory for the `apply_penalty` witness: 2 batches, `stride_logit_b = 4`,
`BLOCK_P = 2`, cumsum `[0, 1, 2]`, `p_token_ids[0] = 1` (batch 0), `p_token_ids[1] = 2` (batch 1). -/
private noncomputable def applyPenaltyWitnessMem : RegionName → Nat → MemCell := fun r o =>
  if r = "p_cumsum_seq_len" then
    if o = 0 then MemCell.of .int 0 else if o = 1 then MemCell.of .int 1 else MemCell.of .int 2
  else if r = "p_token_ids" then
    if o = 0 then MemCell.of .int 1 else MemCell.of .int 2
  else MemCell.real 0

/-- Perturbed memory for the `apply_penalty` witness: changes batch 1's `presence_penalty` and
batch 1's `Logits` at `(1, 2)` (offset 6), while preserving all metadata and batch 0's read domain. -/
private noncomputable def applyPenaltyPertMem : RegionName → Nat → MemCell := fun r o =>
  if (r = "presence_penalty" ∧ o = 1) ∨ (r = "Logits" ∧ o = 6) then MemCell.real 99.0
  else applyPenaltyWitnessMem r o

private theorem memInt_of_int {m : RegionName → Nat → MemCell} {r : RegionName} {o : Nat} {k : Int}
    (h : m r o = MemCell.of .int k) : memInt m r o = k := by
  simp [memInt, BlockState.readMemValue, BlockState.readMemTyped, h, MemCell.readAs_of_same]

private theorem applyPenaltyWitnessMem_cs0 : memInt applyPenaltyWitnessMem "p_cumsum_seq_len" 0 = 0 :=
  memInt_of_int (by simp [applyPenaltyWitnessMem])

private theorem applyPenaltyWitnessMem_cs1 : memInt applyPenaltyWitnessMem "p_cumsum_seq_len" 1 = 1 :=
  memInt_of_int (by simp [applyPenaltyWitnessMem])

private theorem applyPenaltyWitnessMem_cs2 : memInt applyPenaltyWitnessMem "p_cumsum_seq_len" 2 = 2 :=
  memInt_of_int (by simp [applyPenaltyWitnessMem])

private theorem applyPenaltyWitnessMem_tok0 : memInt applyPenaltyWitnessMem "p_token_ids" 0 = 1 :=
  memInt_of_int (by simp [applyPenaltyWitnessMem])

private theorem applyPenaltyWitnessMem_tok1 : memInt applyPenaltyWitnessMem "p_token_ids" 1 = 2 :=
  memInt_of_int (by simp [applyPenaltyWitnessMem])

private theorem applyPenaltyWitnessMem_valid :
    ApplyPenaltyValidMeta "p_token_ids" "p_cumsum_seq_len" 4 2 2 applyPenaltyWitnessMem := by
  intro b hb
  have hb01 : b = 0 ∨ b = 1 := by omega
  rcases hb01 with rfl | rfl
  · refine ⟨by rw [applyPenaltyWitnessMem_cs0], fun j hj hlt => ?_⟩
    rw [applyPenaltyWitnessMem_cs0, applyPenaltyWitnessMem_cs1] at hlt
    have hj0 : j = 0 := by omega
    subst hj0
    rw [applyPenaltyWitnessMem_cs0]
    change 0 ≤ memInt applyPenaltyWitnessMem "p_token_ids" 0 ∧
      memInt applyPenaltyWitnessMem "p_token_ids" 0 < (4 : Int)
    rw [applyPenaltyWitnessMem_tok0]
    omega
  · refine ⟨by rw [applyPenaltyWitnessMem_cs1]; omega, fun j hj hlt => ?_⟩
    rw [applyPenaltyWitnessMem_cs1, applyPenaltyWitnessMem_cs2] at hlt
    have hj0 : j = 0 := by omega
    subst hj0
    rw [applyPenaltyWitnessMem_cs1]
    change 0 ≤ memInt applyPenaltyWitnessMem "p_token_ids" 1 ∧
      memInt applyPenaltyWitnessMem "p_token_ids" 1 < (4 : Int)
    rw [applyPenaltyWitnessMem_tok1]
    omega

private theorem applyPenaltyPertMem_valid :
    ApplyPenaltyValidMeta "p_token_ids" "p_cumsum_seq_len" 4 2 2 applyPenaltyPertMem := by
  intro b hb
  have hSameCS : ∀ o, memInt applyPenaltyPertMem "p_cumsum_seq_len" o =
      memInt applyPenaltyWitnessMem "p_cumsum_seq_len" o := fun o =>
    BlockState.readMemValue_congr .int (by simp [applyPenaltyPertMem])
  have hSameTok : ∀ o, memInt applyPenaltyPertMem "p_token_ids" o =
      memInt applyPenaltyWitnessMem "p_token_ids" o := fun o =>
    BlockState.readMemValue_congr .int (by simp [applyPenaltyPertMem])
  simpa only [ApplyPenaltyValidMeta, hSameCS, hSameTok] using applyPenaltyWitnessMem_valid b hb

/-- **Concrete zero-binder witness 2 (`apply_penalty`):**
2 batches, `stride_logit_b = 4`, `BLOCK_P = 2`; batch 0 updates token 1 (`Logits[1]`) and batch 1
updates token 2 (`Logits[6]`). Proves ordinary launch existence, exterior frame preservation on
unselected logits `("Logits", 0)` and `("Logits", 5)`, and concrete cross-batch `read_locality`:
perturbing batch 1's `presence_penalty` and `Logits[6]` leaves batch 0's `Logits[1]` identical. -/
theorem witness_apply_penalty_launch_frame_and_locality :
    let ck := ApplyPenalty.sourceKernel "Logits" "presence_penalty" "freqency_penalty"
      "repetition_penalty" "p_token_ids" "p_token_counts" "p_cumsum_seq_len" 4 1 2
    let g : Grid := ⟨[2]⟩
    let s0 : BlockState := { (default : BlockState) with mem := applyPenaltyWitnessMem }
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      F.mem "Logits" 0 = s0.mem "Logits" 0 ∧ F.mem "Logits" 5 = s0.mem "Logits" 5) ∧
    (∀ F F', Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      Kernel.GridLaunchedOrdinary ck.toAlgKernel g { s0 with mem := applyPenaltyPertMem } F' →
      F'.mem "Logits" 1 = F.mem "Logits" 1) := by
  dsimp only
  let s0 : BlockState := { (default : BlockState) with mem := applyPenaltyWitnessMem }
  have hS := apply_penalty_structural "Logits" "presence_penalty" "freqency_penalty"
    "repetition_penalty" "p_token_ids" "p_token_counts" "p_cumsum_seq_len" 4 1 2 2
    s0 applyPenaltyWitnessMem_valid
  refine ⟨rfl, hS.launch_exists, ?_, ?_⟩
  · intro F hF
    refine ⟨hS.frame F hF "Logits" 0 (fun idx h => ?_), hS.frame F hF "Logits" 5 (fun idx h => ?_)⟩
    · rcases h with ⟨_, j, hjB, hlt, ho⟩
      have hbLt := grid1_pid0_lt idx
      have hb01 : idx.toPids 0 = 0 ∨ idx.toPids 0 = 1 := by omega
      rcases hb01 with hb0 | hb1
      · rw [hb0] at hlt ho
        dsimp only [s0] at hlt ho
        rw [applyPenaltyWitnessMem_cs0, applyPenaltyWitnessMem_cs1] at hlt
        have hj0 : j = 0 := by omega
        subst hj0
        rw [applyPenaltyWitnessMem_cs0] at ho
        change 0 = 0 * 4 + (memInt applyPenaltyWitnessMem "p_token_ids" 0).toNat at ho
        rw [applyPenaltyWitnessMem_tok0] at ho
        omega
      · rw [hb1] at ho; omega
    · rcases h with ⟨_, j, hjB, hlt, ho⟩
      have hbLt := grid1_pid0_lt idx
      have hb01 : idx.toPids 0 = 0 ∨ idx.toPids 0 = 1 := by omega
      rcases hb01 with hb0 | hb1
      · rw [hb0] at hlt ho
        dsimp only [s0] at hlt ho
        rw [applyPenaltyWitnessMem_cs0, applyPenaltyWitnessMem_cs1] at hlt
        have hj0 : j = 0 := by omega
        subst hj0
        rw [applyPenaltyWitnessMem_cs0] at ho
        change 5 = 0 * 4 + (memInt applyPenaltyWitnessMem "p_token_ids" 0).toNat at ho
        rw [applyPenaltyWitnessMem_tok0] at ho
        omega
      · rw [hb1] at hlt ho
        dsimp only [s0] at hlt ho
        rw [applyPenaltyWitnessMem_cs1, applyPenaltyWitnessMem_cs2] at hlt
        have hj0 : j = 0 := by omega
        subst hj0
        rw [applyPenaltyWitnessMem_cs1] at ho
        change 5 = 1 * 4 + (memInt applyPenaltyWitnessMem "p_token_ids" 1).toNat at ho
        rw [applyPenaltyWitnessMem_tok1] at ho
        omega
  · intro F F' hF hF'
    let idx0 : GridIndex ⟨[2]⟩ := mkIdx1 0 (by omega)
    have hAgree : ∀ r o, applyPenaltyRead "Logits" "presence_penalty" "freqency_penalty"
        "repetition_penalty" "p_token_ids" "p_token_counts" "p_cumsum_seq_len" 4 2
        s0.mem (idx0.toPids 0) (r, o) →
        applyPenaltyPertMem r o = s0.mem r o := by
      intro r o hR
      rw [mkIdx1_pid0] at hR
      dsimp only [applyPenaltyPertMem, s0] at hR ⊢
      rcases hR with (⟨_, ho⟩ | ⟨hr, _⟩) | (⟨hr | hr, _⟩ | ⟨hr, j, _, hlt, ho⟩)
      · subst ho; simp
      · subst hr; simp
      · subst hr; simp
      · subst hr; simp
      · subst hr
        rw [applyPenaltyWitnessMem_cs0, applyPenaltyWitnessMem_cs1] at hlt
        have hj0 : j = 0 := by omega
        subst hj0
        rw [applyPenaltyWitnessMem_cs0] at ho
        change o = 0 * 4 + (memInt applyPenaltyWitnessMem "p_token_ids" 0).toNat at ho
        rw [applyPenaltyWitnessMem_tok0] at ho
        have ho1 : o = 1 := by omega
        subst ho1; simp
    have hLoc := hS.read_locality applyPenaltyPertMem F F' applyPenaltyPertMem_valid hF hF' idx0 hAgree
    refine hLoc "Logits" 1 ⟨rfl, 0, by omega, ?_, ?_⟩
    · rw [mkIdx1_pid0]; dsimp only [s0]; rw [applyPenaltyWitnessMem_cs0, applyPenaltyWitnessMem_cs1]; omega
    · rw [mkIdx1_pid0]; dsimp only [s0]; rw [applyPenaltyWitnessMem_cs0]
      change 1 = 0 * 4 + (memInt applyPenaltyWitnessMem "p_token_ids" 0).toNat
      rw [applyPenaltyWitnessMem_tok0]; rfl

/-- **Concrete zero-binder witness 3 (`fused_activation` with cyclic modulo bias):**
`num_weights = 3`, `xnumel = 6`, `BLOCK_SIZE = 2`, `numBlocks = 3`, `useSigmoid = Bool.false` (`"relu"`).
Block 0 accesses offsets `{0, 1}`, so its cyclic modulo bias read domain is `B[0]` and `B[1]` only —
`B[2]` is outside block 0's `readDom`! Proves launch existence, exterior frame on `("X", 6)` and
`("B", 2)`, and concrete `read_locality` when perturbing BOTH `("B", 2)` and block 1's `("X", 2)`. -/
theorem witness_fused_activation_launch_frame_and_locality :
    let ck := FusedActivation.sourceKernel "X" "B" "I" 3 6 2 0.5 Bool.false
    let g : Grid := ⟨[3]⟩
    let s0 : BlockState := default
    let mPert : RegionName → Nat → MemCell := fun r o =>
      if (r = "B" ∧ o = 2) ∨ (r = "X" ∧ o = 2) then MemCell.real 77.0 else s0.mem r o
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      F.mem "X" 6 = s0.mem "X" 6 ∧ F.mem "B" 2 = s0.mem "B" 2) ∧
    (∀ F F', Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      Kernel.GridLaunchedOrdinary ck.toAlgKernel g { s0 with mem := mPert } F' →
      F'.mem "X" 0 = F.mem "X" 0 ∧ F'.mem "X" 1 = F.mem "X" 1) := by
  dsimp only
  have hS := fused_activation_structural "X" "B" "I" 3 6 2 3 0.5 Bool.false (by omega) default
  refine ⟨rfl, hS.launch_exists, ?_, ?_⟩
  · intro F hF
    refine ⟨hS.frame F hF "X" 6 (fun idx h => ?_), hS.frame F hF "B" 2 (fun idx h => ?_)⟩
    · rcases h with ⟨_, j, _, hjN, ho⟩; omega
    · rcases h with ⟨hr, _⟩; simp at hr
  · intro F F' hF hF'
    let idx0 : GridIndex ⟨[3]⟩ := mkIdx1 0 (by omega)
    have hAgree : ∀ r o, fusedActivationRead "X" "B" "I" 3 6 2 (idx0.toPids 0) (r, o) →
        (if (r = "B" ∧ o = 2) ∨ (r = "X" ∧ o = 2) then MemCell.real 77.0 else (default : BlockState).mem r o) =
          (default : BlockState).mem r o := by
      intro r o hR
      rw [mkIdx1_pid0] at hR
      rcases hR with ⟨_, j, hjB, _, ho⟩ | ⟨_, j, hjB, _, ho⟩
      · have hne2 : o ≠ 2 := by omega
        simp [hne2]
      · have hne2 : o ≠ 2 := by omega
        simp [hne2]
    have hLoc := hS.read_locality _ F F' hF hF' idx0 hAgree
    refine ⟨hLoc "X" 0 ⟨rfl, 0, by omega, by rw [mkIdx1_pid0]; omega, by rw [mkIdx1_pid0]⟩,
            hLoc "X" 1 ⟨rfl, 1, by omega, by rw [mkIdx1_pid0]; omega, by rw [mkIdx1_pid0]⟩⟩

/-- **Concrete zero-binder witness 4 (`swiglu_backward` 2D grid, `recompute = true`, 3 outputs):**
2D grid `(2, 2)` with `BLOCK_N = 2`, `cols = 3`, strides `sx = sy = sd = so = sdx = sdy = 4`,
`recompute = Bool.true` (writes `DX`, `DY`, `OUT`). Proves ordinary launch existence, exterior
padding-column frame preservation on `("DX", 3)` and `("OUT", 7)`, and concrete cross-tile +
initial-output perturbation `read_locality`: perturbing row 1's input `("X", 4)` AND tile `(0, 0)`'s
initial output cells `("DX", 0)`, `("DY", 0)`, `("OUT", 0)` leaves tile `(0, 0)`'s merged outputs
`("DX", 0)`, `("DY", 0)`, and `("OUT", 0)` identical. -/
theorem witness_swiglu_backward_launch_frame_and_locality :
    let ck := SwigluBackward.sourceKernel "X" "Y" "DOUT" "OUT" "DX" "DY" 4 4 4 4 4 4 3 2 Bool.true
    let g : Grid := ⟨[2, 2]⟩
    let s0 : BlockState := default
    let mPert : RegionName → Nat → MemCell := fun r o =>
      if ((r = "X" ∧ o = 4) ∨ (r = "DX" ∧ o = 0)) ∨ ((r = "DY" ∧ o = 0) ∨ (r = "OUT" ∧ o = 0))
      then MemCell.real 123.0 else s0.mem r o
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      F.mem "DX" 3 = s0.mem "DX" 3 ∧ F.mem "OUT" 7 = s0.mem "OUT" 7) ∧
    (∀ F F', Kernel.GridLaunchedOrdinary ck.toAlgKernel g s0 F →
      Kernel.GridLaunchedOrdinary ck.toAlgKernel g { s0 with mem := mPert } F' →
      F'.mem "DX" 0 = F.mem "DX" 0 ∧ F'.mem "DY" 0 = F.mem "DY" 0 ∧ F'.mem "OUT" 0 = F.mem "OUT" 0) := by
  dsimp only
  have hS := swiglu_backward_structural "X" "Y" "DOUT" "OUT" "DX" "DY" 4 4 4 4 4 4 3 2 2 2 Bool.true
    (by omega) (by omega) (fun _ => by omega) (by decide) (fun _ => by decide) (fun _ => by decide) default
  refine ⟨rfl, hS.launch_exists, ?_, ?_⟩
  · intro F hF
    refine ⟨hS.frame F hF "DX" 3 (fun idx h => ?_), hS.frame F hF "OUT" 7 (fun idx h => ?_)⟩
    · rcases h with (⟨_, j, _, hc, ho⟩ | ⟨hr, _⟩) | ⟨_, hr, _⟩
      · omega
      · simp at hr
      · simp at hr
    · rcases h with (⟨hr, _⟩ | ⟨hr, _⟩) | ⟨_, _, j, _, hc, ho⟩
      · simp at hr
      · simp at hr
      · omega
  · intro F F' hF hF'
    let idx00 : GridIndex ⟨[2, 2]⟩ := mkIdx2 0 0 (by omega) (by omega)
    have hAgree : ∀ r o, swigluBwdRead "X" "Y" "DOUT" 4 4 4 3 2 (idx00.toPids 0) (idx00.toPids 1) (r, o) →
        (if ((r = "X" ∧ o = 4) ∨ (r = "DX" ∧ o = 0)) ∨ ((r = "DY" ∧ o = 0) ∨ (r = "OUT" ∧ o = 0))
         then MemCell.real 123.0 else (default : BlockState).mem r o) =
          (default : BlockState).mem r o := by
      intro r o hR
      rw [mkIdx2_pid0, mkIdx2_pid1] at hR
      rcases hR with (⟨hr, j, hjB, _, ho⟩ | ⟨hr, _⟩) | ⟨hr, _⟩
      · subst hr
        have hne4 : o ≠ 4 := by omega
        simp [hne4]
      · subst hr; simp
      · subst hr; simp
    have hLoc := hS.read_locality _ F F' hF hF' idx00 hAgree
    refine ⟨hLoc "DX" 0 (Or.inl (Or.inl ⟨rfl, 0, by omega, by rw [mkIdx2_pid1]; omega, by rw [mkIdx2_pid0, mkIdx2_pid1]⟩)),
            hLoc "DY" 0 (Or.inl (Or.inr ⟨rfl, 0, by omega, by rw [mkIdx2_pid1]; omega, by rw [mkIdx2_pid0, mkIdx2_pid1]⟩)),
            hLoc "OUT" 0 (Or.inr ⟨rfl, rfl, 0, by omega, by rw [mkIdx2_pid1]; omega, by rw [mkIdx2_pid0, mkIdx2_pid1]⟩)⟩

end ConcreteWitnesses

/-! ## Axiom and Trust Audits for Every Public Theorem -/

#axiomsClean GridStructural.ofProgram
#axiomsClean GridStructuralUnder.ofProgram
#axiomsClean adam_update_triton_toAlgorithm_ok
#axiomsClean adam_update_triton_structural
#axiomsClean apply_penalty_toAlgorithm_ok
#axiomsClean apply_penalty_structural
#axiomsClean cosine_compute_toAlgorithm_ok
#axiomsClean cosine_compute_structural
#axiomsClean dropout_triton_toAlgorithm_ok
#axiomsClean dropout_triton_structural
#axiomsClean seeded_dropout_toAlgorithm_ok
#axiomsClean seeded_dropout_structural
#axiomsClean fused_activation_toAlgorithm_ok
#axiomsClean fused_activation_structural
#axiomsClean geglu_tanh_triton_fwd_toAlgorithm_ok
#axiomsClean geglu_tanh_triton_bwd_toAlgorithm_ok
#axiomsClean geglu_tanh_triton_fwd_structural
#axiomsClean geglu_tanh_triton_bwd_structural
#axiomsClean swiglu_fwd_toAlgorithm_ok
#axiomsClean swiglu_fwd_structural
#axiomsClean swiglu_backward_toAlgorithm_ok
#axiomsClean swiglu_backward_structural
#axiomsClean swiglu_triton_fwd_typed_toAlgorithm_ok
#axiomsClean swiglu_triton_bwd_typed_toAlgorithm_ok
#axiomsClean swiglu_triton_fwd_toAlgorithm_ok
#axiomsClean swiglu_triton_bwd_toAlgorithm_ok
#axiomsClean swiglu_triton_fwd_structural
#axiomsClean swiglu_triton_bwd_structural
#axiomsClean witness_adam_update_triton_launch_frame_and_locality
#axiomsClean witness_apply_penalty_launch_frame_and_locality
#axiomsClean witness_fused_activation_launch_frame_and_locality
#axiomsClean witness_swiglu_backward_launch_frame_and_locality

/--
info: Trust assumptions used by GridStructural.ofProgram:
  none
-/
#guard_msgs in
#print_trust_assumptions GridStructural.ofProgram

/--
info: Trust assumptions used by GridStructuralUnder.ofProgram:
  none
-/
#guard_msgs in
#print_trust_assumptions GridStructuralUnder.ofProgram

/--
info: Trust assumptions used by adam_update_triton_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions adam_update_triton_toAlgorithm_ok

/--
info: Trust assumptions used by adam_update_triton_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions adam_update_triton_structural

/--
info: Trust assumptions used by apply_penalty_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions apply_penalty_toAlgorithm_ok

/--
info: Trust assumptions used by apply_penalty_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions apply_penalty_structural

/--
info: Trust assumptions used by cosine_compute_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions cosine_compute_toAlgorithm_ok

/--
info: Trust assumptions used by cosine_compute_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cosine_compute_structural

/--
info: Trust assumptions used by dropout_triton_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions dropout_triton_toAlgorithm_ok

/--
info: Trust assumptions used by dropout_triton_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions dropout_triton_structural

/--
info: Trust assumptions used by seeded_dropout_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions seeded_dropout_toAlgorithm_ok

/--
info: Trust assumptions used by seeded_dropout_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions seeded_dropout_structural

/--
info: Trust assumptions used by fused_activation_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions fused_activation_toAlgorithm_ok

/--
info: Trust assumptions used by fused_activation_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fused_activation_structural

/--
info: Trust assumptions used by geglu_tanh_triton_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions geglu_tanh_triton_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by geglu_tanh_triton_bwd_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions geglu_tanh_triton_bwd_toAlgorithm_ok

/--
info: Trust assumptions used by geglu_tanh_triton_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions geglu_tanh_triton_fwd_structural

/--
info: Trust assumptions used by geglu_tanh_triton_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions geglu_tanh_triton_bwd_structural

/--
info: Trust assumptions used by swiglu_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by swiglu_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_fwd_structural

/--
info: Trust assumptions used by swiglu_backward_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_backward_toAlgorithm_ok

/--
info: Trust assumptions used by swiglu_backward_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_backward_structural

/--
info: Trust assumptions used by swiglu_triton_fwd_typed_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_triton_fwd_typed_toAlgorithm_ok

/--
info: Trust assumptions used by swiglu_triton_bwd_typed_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_triton_bwd_typed_toAlgorithm_ok

/--
info: Trust assumptions used by swiglu_triton_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_triton_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by swiglu_triton_bwd_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_triton_bwd_toAlgorithm_ok

/--
info: Trust assumptions used by swiglu_triton_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_triton_fwd_structural

/--
info: Trust assumptions used by swiglu_triton_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions swiglu_triton_bwd_structural

/--
info: Trust assumptions used by witness_adam_update_triton_launch_frame_and_locality:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_adam_update_triton_launch_frame_and_locality

/--
info: Trust assumptions used by witness_apply_penalty_launch_frame_and_locality:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_apply_penalty_launch_frame_and_locality

/--
info: Trust assumptions used by witness_fused_activation_launch_frame_and_locality:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_fused_activation_launch_frame_and_locality

/--
info: Trust assumptions used by witness_swiglu_backward_launch_frame_and_locality:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_swiglu_backward_launch_frame_and_locality

end
end VeriTile.Bench.Equiv.Examples.StructuralActOpt1
