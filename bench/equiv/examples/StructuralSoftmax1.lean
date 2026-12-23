import bench.tritonbench_g.softmax_triton1.Kernels
import bench.tritonbench_g.softmax_triton2.Kernels
import bench.tritonbench_g.softmax_triton3.Kernels
import bench.tritonbench_g.triton_softmax.Kernels
import bench.tritonbench_g.ksoftmax_triton.Kernels
import bench.tritonbench_g.log_softmax.Kernels
import bench.tritonbench_g.logsumexp_fwd.Kernels
import bench.tritonbench_g.max_reduction.Kernels
import bench.tritonbench_g.mean_reduction.Kernels
import bench.tritonbench_g.softmax_optimize.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2692 Batch 1: Opaque-FP Structural Proofs for 10 Softmax / Reduction Triton Kernels

Proves purely structural properties — **zero floating-point value, rounding, NaN, or tie claims** —
directly on the quoted Triton kernels on `main` under `bench/tritonbench_g/<row>/Kernels.lean`
(`ksoftmax_triton/Kernels.lean` carries the existing `host_mask_cases` adapter on `main`, where any
non-`"qk"` mask string is read as `"bk"`) for the 10 softmax / reduction group-(ii) rows from #2686:

1. `softmax_triton1` (`SoftmaxTriton1.softmax_kernel`)
2. `softmax_triton2` (`SoftmaxTriton2.softmax_kernel`; `guarded_reciprocal_kernel` named refusal)
3. `softmax_triton3` (`SoftmaxTriton3.softmax_kernel`; `guarded_reciprocal_kernel` named refusal)
4. `triton_softmax` (`TritonSoftmax.softmax_kernel`)
5. `ksoftmax_triton` (`Ksoftmax.forwardKernel`, `LOG`/`CAUSAL`/`IS_FP16` and `MASK_TYPE` modes
   `None`, `"qk"`, and `"bk"` via `host_mask_cases`)
6. `log_softmax` (`LogSoftmax.Source.forwardKernel`)
7. `logsumexp_fwd` (`LogsumexpFwd.rowBlockKernel` & `rowBlockCandidateKernel`: named `toAlgorithm?`
   refusal (runtime bitcast on `float('inf')`) plus an index-arithmetic lemma for the store offset;
   no frame or locality theorem)
8. `max_reduction` (`MaxReduction.stage1Kernel`, `stage2Kernel`, `dimensionKernel`)
9. `mean_reduction` (`MeanReduction.sourceKernel`)
10. `softmax_optimize` (`SoftmaxOptimize.sourceKernel`)

For every `toAlgorithm?`-accepted kernel, `GridStructural` establishes:
1. **Ordinary grid launch existence**: `∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)`.
2. **Cross-program write-disjointness / ownership**: distinct grid programs own disjoint
   `WriteFootprint`s (`WriteFootprint.disjoint (own idx₁) (own idx₂)`).
3. **Whole-grid write frame**: in every ordinary launch, every cell outside `⋃ idx, own idx`
   retains its initial memory content (`F.mem r o = s.mem r o`).
4. **Index-map / masked-reduction-domain locality (opaque FP payload)**: in any two ordinary
   launches whose initial memories agree on `readDom idx`, every cell in `own idx` receives the
   exact same final cell — characterizing which input positions feed each output position while
   leaving FP values completely opaque. -/

namespace VeriTile.Bench.Equiv.Examples.StructuralSoftmax1

open VeriTile.Triton

noncomputable section
set_option maxHeartbeats 1600000

/-! ## Section 0: Opaque-FP Structural Engine -/

/-- Structural whole-grid contract for a projected Triton kernel `k` over grid `g` with
per-program owned output footprint `own` and per-program input/reduction read domain `readDom`.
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

/-! ### Scatter-store overwrite congruence & grid-index helpers -/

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

/-- 2D `GridIndex` injectivity from `toPids 0` and `toPids 1`. -/
private theorem grid2_ext {n₀ n₁ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 2 := ax.isLt
  match ax with
  | ⟨0, _⟩ =>
      exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ =>
      exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)

/-- `toPids 0` of a 2D grid index is `< n₀`. -/
private theorem grid2_pid0_lt {n₀ n₁ : Nat} (i : GridIndex ⟨[n₀, n₁]⟩) : i.toPids 0 < n₀ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.zero_lt_succ 1⟩).isLt

/-- `toPids 1` of a 2D grid index is `< n₁`. -/
private theorem grid2_pid1_lt {n₀ n₁ : Nat} (i : GridIndex ⟨[n₀, n₁]⟩) : i.toPids 1 < n₁ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨1, Nat.lt_succ_self 1⟩).isLt

/-- Generic helper: `Tile.reduceMax` returns `some _` when the reduced axis is nonempty. -/
private theorem reduceMax_some_of_pos {shape : TileShape} (ax : Fin shape.length)
    (keepDims : Bool) (x : Tile .real shape) (h : 0 < TileShape.axisDim shape ax) :
    ∃ v, Tile.reduceMax ax keepDims x = some v := by
  cases keepDims
  · exact ⟨_, by unfold Tile.reduceMax Tile.reduceMaxDrop; exact dif_pos h⟩
  · exact ⟨_, by unfold Tile.reduceMax Tile.reduceMaxKeep; exact dif_pos h⟩

/-- Generic helper: `Tile.reduceMaxTyped` returns `some _` when the reduced axis is nonempty. -/
private theorem reduceMaxTyped_some_of_pos {shape : TileShape} (dtype : FloatDType)
    (ax : Fin shape.length) (keepDims : Bool) (x : Tile dtype.toTileDType shape)
    (h : 0 < TileShape.axisDim shape ax) :
    ∃ v, Tile.reduceMaxTyped dtype ax keepDims x = some v := by
  obtain ⟨v, hv⟩ := reduceMax_some_of_pos ax keepDims
    ⟨fun i => FloatDType.cast dtype .real (x.data i)⟩ h
  refine ⟨⟨fun i => FloatDType.cast .real dtype (v.data i)⟩, ?_⟩
  change (Tile.reduceMax ax keepDims
    ⟨fun i => FloatDType.cast dtype .real (x.data i)⟩).bind _ = _
  rw [hv]; rfl

/-- Opaque 1D max reduction result on a nonempty vector tile (no numerical law exposed). -/
private def opaqueMax1 {B : Nat} (hB : 0 < B) (x : Tile .real [B]) : Tile .real [] :=
  (reduceMax_some_of_pos (shape := [B]) 0 Bool.false x hB).choose

private theorem reduceMaxDrop_eq_opaqueMax1 {B : Nat} (hB : 0 < B) (x : Tile .real [B]) :
    Tile.reduceMaxDrop (shape := [B]) 0 x = some (opaqueMax1 hB x) :=
  (reduceMax_some_of_pos (shape := [B]) 0 Bool.false x hB).choose_spec

/-- Opaque axis-1 max reduction result on a 2D tile with nonempty inner axis. -/
private def opaqueMaxMat1 {BM BN : Nat} (hBN : 0 < BN) (x : Tile .real [BM, BN]) : Tile .real [BM] :=
  (reduceMax_some_of_pos (shape := [BM, BN]) 1 Bool.false x hBN).choose

private theorem reduceMaxDrop_eq_opaqueMaxMat1 {BM BN : Nat} (hBN : 0 < BN)
    (x : Tile .real [BM, BN]) :
    Tile.reduceMaxDrop (shape := [BM, BN]) 1 x = some (opaqueMaxMat1 hBN x) :=
  (reduceMax_some_of_pos (shape := [BM, BN]) 1 Bool.false x hBN).choose_spec

@[local simp] private theorem evalOp_constBool_local (b : Bool) (s : BlockState) :
    evalOp (.constBool b) s = some (Tile.scalar b) := by
  simp [evalOp]

@[local simp] private theorem evalOp_castFloat_real {sh : TileShape} (e : Op .real sh) (s : BlockState) :
    evalOp (.castFloat .real .real e) s = evalOp e s := by
  rw [evalOp_castFloat]
  cases h : evalOp e s with
  | none => erw [h]; rfl
  | some v => erw [h]; cases v; rfl

@[local simp] private theorem evalOp_log_local {sh : TileShape} (e : Op .real sh) (s : BlockState) :
    evalOp (.log e) s = (evalOp e s).bind (fun v => some (Tile.uop WithBot.realLog v)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_boolAnd_local {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .bool a) (y : Op .bool b) (s : BlockState) :
    evalOp (.boolAnd bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop (fun p q : Bool => p && q) bc vx vy)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_le_local {dtype : TileDType} (h : ComparableDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.le h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.le bc vx vy)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_eq_local {dtype : TileDType} (h : ComparableDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.eq h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.eq bc vx vy)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_constInt_local (n : Int) (s : BlockState) :
    evalOp (.constInt n) s = some (Tile.scalar n) := by
  simp [evalOp]

@[local simp] private theorem evalOp_castNatToInt_local {sh : TileShape}
    (e : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt e) s = (evalOp e s).bind (fun v => some ⟨fun i => Int.ofNat (v.data i)⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_castIntToNat_local {sh : TileShape}
    (e : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat e) s = (evalOp e s).bind (fun v => some ⟨fun i => (v.data i).toNat⟩) := by
  simp [evalOp]

private theorem tile_ext {dtype : TileDType} {shape : TileShape}
    {t₁ t₂ : Tile dtype shape} (h : ∀ i, t₁.data i = t₂.data i) : t₁ = t₂ := by
  cases t₁; cases t₂; congr 1; funext i; exact h i

private theorem evalOp_indexedMaxValue (dtype : FloatDType) {sh : TileShape} (ax : Fin sh.length)
    (e : Op dtype.toTileDType sh) (s : BlockState) :
    evalOp (.indexedMaxValue dtype ax e) s = (evalOp e s).bind (fun v => Tile.reduceMaxTyped dtype ax Bool.false v) := by
  simp [evalOp]

@[local simp] private theorem evalOp_indexedMaxValue_real {sh : TileShape} (ax : Fin sh.length)
    (e : Op FloatDType.real.toTileDType sh) (s : BlockState) :
    evalOp (.indexedMaxValue .real ax e) s = (evalOp e s).bind (fun v => Tile.reduceMaxDrop ax v) := by
  rw [evalOp_indexedMaxValue]
  cases h : evalOp e s with
  | none => simp [h]
  | some v =>
      cases v with
      | mk vd =>
          simp only [h, Option.bind_some, Tile.reduceMaxTyped, Tile.reduceMax, FloatDType.cast,
            FloatDType.ofWithBot, FloatDType.toWithBot]
          cases hr : Tile.reduceMaxDrop ax ⟨vd⟩ with
          | none => simp [hr]
          | some r => cases r; simp [hr]

private theorem evalOp_argMaxTyped (dtype : FloatDType) {sh : TileShape} (ax : Fin sh.length)
    (e : Op dtype.toTileDType sh) (prec : Option IndexComputePrecision) (s : BlockState) :
    evalOp (.argMaxTyped dtype ax e prec) s = (evalOp e s).bind (fun v => some (Tile.argMaxTyped dtype ax v)) := by
  simp [evalOp]

private theorem evalOp_argMaxTyped_real {sh : TileShape} (ax : Fin sh.length)
    (e : Op FloatDType.real.toTileDType sh) (prec : Option IndexComputePrecision) (s : BlockState) :
    evalOp (.argMaxTyped .real ax e prec) s = (evalOp e s).bind (fun v => some (Tile.argMaxDrop ax v)) := by
  rw [evalOp_argMaxTyped]
  cases h : evalOp e s with
  | none => simp [h]
  | some v =>
      cases v with
      | mk vd => simp [Tile.argMaxTyped, FloatDType.cast, FloatDType.ofWithBot, FloatDType.toWithBot]

@[local simp] private theorem evalOp_argMax_local {sh : TileShape} (ax : Fin sh.length)
    (e : Op .real sh) (s : BlockState) :
    evalOp (.argMax ax e) s = (evalOp e s).bind (fun v => some (Tile.argMaxDrop ax v)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_broadcast_local {dtype : TileDType} {shape : TileShape}
    (e : Op dtype []) (s : BlockState) :
    evalOp (.broadcast e shape) s = (evalOp e s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_ne_local {dtype : TileDType} (h : ComparableDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.ne h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.ne bc vx vy)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_floorDiv_local {dtype : TileDType} (h : IntegralDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.floorDiv h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop h.floorDiv bc vx vy)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_maximumFloat (dtype : FloatDType)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype.toTileDType a) (y : Op dtype.toTileDType b) (s : BlockState) :
    evalOp (.maximumFloat dtype bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop (fun u v => dtype.ofWithBot (max (dtype.toWithBot u) (dtype.toWithBot v))) bc vx vy)) := by
  simp [evalOp]

@[local simp] private theorem int_toNat_natAdd_mul1 (a b c : Nat) :
    Int.toNat (NumericDType.int.add (NumericDType.int.mul (a : Int) (b : Int)) (c : Int)) = a * b + c := by
  change Int.toNat ((a : Int) * (b : Int) + (c : Int)) = a * b + c
  rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]

@[local simp] private theorem int_toNat_natAdd_mul2 (a b c d e : Nat) :
    Int.toNat (NumericDType.int.add
      (NumericDType.int.add (NumericDType.int.mul (a : Int) (b : Int)) (NumericDType.int.mul (c : Int) (d : Int)))
      (e : Int)) = a * b + c * d + e := by
  change Int.toNat ((a : Int) * (b : Int) + (c : Int) * (d : Int) + (e : Int)) = a * b + c * d + e
  rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]

private theorem foldl_congr {α β : Type} {f g : β → α → β} {b₁ b₂ : β} {l : List α}
    (hb : b₁ = b₂) (hfg : ∀ acc a, a ∈ l → f acc a = g acc a) :
    l.foldl f b₁ = l.foldl g b₂ := by
  subst hb
  induction l generalizing b₁ with
  | nil => rfl
  | cons hd tl ih =>
      simp only [List.foldl_cons]
      rw [hfg b₁ hd (List.mem_cons_self ..)]
      exact ih (b₁ := g b₁ hd) (fun acc a ha => hfg acc a (List.mem_cons_of_mem hd ha))

@[local simp] private theorem evalOp_ptrBase_local {d : TileDType} (r : Region d) (s : BlockState) :
    evalOp (.ptrBase r) s = some (Tile.scalar (Region.cast r, 0)) := by
  simp [evalOp]

@[local simp] private theorem evalOp_ptrAdd_local {a b out : TileShape}
    (bc : Broadcast a b out) (p : Op .ptr a) (o : Op .nat b) (s : BlockState) :
    evalOp (.ptrAdd bc p o) s = (do
      let vp ← evalOp p s
      let vo ← evalOp o s
      some (Tile.ptrAdd bc vp vo)) := by
  simp [evalOp]

private theorem stepStmts_ifThen_const (b : Bool) (body rest : List Stmt) (s : BlockState) :
    stepStmts (.ifThen (.constBool b) body :: rest) s =
      if b then (stepStmts body s).bind (stepStmts rest) else stepStmts rest s := by
  conv_lhs => unfold stepStmts
  cases b
  · simp [stepStmt, evalOp_constBool_local]
  · simp only [stepStmt, evalOp_constBool_local, Tile.scalar_data, ↓reduceIte, Option.bind_some]
    cases stepStmts body s <;> rfl

private theorem stepStmts_ifThenElse_const (b : Bool) (tb eb rest : List Stmt) (s : BlockState) :
    stepStmts (.ifThenElse (.constBool b) tb eb :: rest) s =
      if b then (stepStmts tb s).bind (stepStmts rest) else (stepStmts eb s).bind (stepStmts rest) := by
  conv_lhs => unfold stepStmts
  cases b
  · simp only [stepStmt, evalOp_constBool_local, Tile.scalar_data, Bool.false_eq_true, ↓reduceIte, Option.bind_some]
    cases stepStmts eb s <;> rfl
  · simp only [stepStmt, evalOp_constBool_local, Tile.scalar_data, ↓reduceIte, Option.bind_some]
    cases stepStmts tb s <;> rfl

private theorem stepStmts_ifThen_some {b : Bool} {body rest : List Stmt} {s s' : BlockState}
    (h : (if b then stepStmts body s else some s) = some s') :
    stepStmts (.ifThen (.constBool b) body :: rest) s = stepStmts rest s' := by
  rw [stepStmts_ifThen_const]
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h ⊢
    rw [h]
  · simp only [↓reduceIte] at h ⊢
    rw [h, Option.bind_some]

private theorem stepStmts_ifThenElse_some {b : Bool} {tb eb rest : List Stmt} {s s' : BlockState}
    (h : (if b then stepStmts tb s else stepStmts eb s) = some s') :
    stepStmts (.ifThenElse (.constBool b) tb eb :: rest) s = stepStmts rest s' := by
  rw [stepStmts_ifThenElse_const]
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte] at h ⊢
    rw [h, Option.bind_some]
  · simp only [↓reduceIte] at h ⊢
    rw [h, Option.bind_some]

/-- Helper for stepping `assign` simultaneously on two `AgreeOn`-related states when the RHS
evaluates to the same value `v` on both. -/
private theorem step_assign_both {d : TileDType} {sh : TileShape} {nm : RegName}
    {e : Op d sh} {s₁ s₂ : BlockState} {v : Tile d sh}
    (h₁ : evalOp e s₁ = some v) (h₂ : evalOp e s₂ = some v) :
    stepStmt (.assign d sh nm e) s₁ = some (s₁.setReg nm d sh v) ∧
    stepStmt (.assign d sh nm e) s₂ = some (s₂.setReg nm d sh v) := by
  simp [stepStmt, h₁, h₂]

/-- Non-negative integer arithmetic to `Nat` helper. -/
private theorem int_toNat_natAddMul (a b c : Nat) :
    Int.toNat (NumericDType.int.add (a : Int) (NumericDType.int.mul (b : Int) (c : Int))) =
      a + b * c := by
  change Int.toNat ((a : Int) + (b : Int) * (c : Int)) = a + b * c
  omega

private theorem int_toNat_natMul (a b : Nat) :
    Int.toNat (NumericDType.int.mul (a : Int) (b : Int)) = a * b := by
  change Int.toNat ((a : Int) * (b : Int)) = a * b
  omega

private theorem int_lt_nat_iff (a b : Nat) :
    ComparableDType.int.lt (a : Int) (b : Int) = decide (a < b) := by
  change decide ((a : Int) < (b : Int)) = decide (a < b)
  simp

/-- Row-stride disjointness helper for strided 1D row-per-program softmax kernels. -/
private theorem strided_row_disjoint {out_off out_rstride out_cstride n_cols B r₁ r₂ j₁ j₂ : Nat}
    (hStride : ∀ j, j < n_cols → j < B → j * out_cstride < out_rstride)
    (hj₁ : j₁ < B) (hc₁ : j₁ < n_cols) (hj₂ : j₂ < B) (hc₂ : j₂ < n_cols)
    (heq : out_off + r₁ * out_rstride + j₁ * out_cstride =
           out_off + r₂ * out_rstride + j₂ * out_cstride) :
    r₁ = r₂ := by
  have h1 := hStride j₁ hc₁ hj₁
  have h2 := hStride j₂ hc₂ hj₂
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have : (r₁ + 1) * out_rstride ≤ r₂ * out_rstride := Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  · have : (r₂ + 1) * out_rstride ≤ r₁ * out_rstride := Nat.mul_le_mul_right _ hgt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega

/-! ## Row 1: `softmax_triton1` (`SoftmaxTriton1.softmax_kernel`) -/

section SoftmaxTriton1

open VeriTile.Bench.Repairs

/-- Owned output cells of program `idx` in `softmax_triton1` (and `softmax_triton2`, `triton_softmax`). -/
def stridedRowOwn (output_ptr : RegionName)
    (output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat)
    (row : Nat) : WriteFootprint :=
  fun a => a.1 = output_ptr ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧
      a.2 = output_offset + row * output_row_stride + j * output_col_stride

/-- Masked input reduction domain of program `idx` in `softmax_triton1` (and `softmax_triton2`, `triton_softmax`). -/
def stridedRowRead (input_ptr : RegionName)
    (input_offset input_row_stride input_col_stride n_cols BLOCK_SIZE : Nat)
    (row : Nat) : WriteFootprint :=
  fun a => a.1 = input_ptr ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧
      a.2 = input_offset + row * input_row_stride + j * input_col_stride

theorem softmax_triton1_toAlgorithm_ok (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat) :
    let ck := SoftmaxTriton1.softmax_kernel output_ptr input_ptr input_offset output_offset
      input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem softmax_triton1_program (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState) :
    ProgramStructural
      (SoftmaxTriton1.softmax_kernel output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
      (stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (s.pids 0))
      (stridedRowRead input_ptr input_offset input_row_stride input_col_stride n_cols BLOCK_SIZE (s.pids 0))
      s := by
  let k := (SoftmaxTriton1.softmax_kernel output_ptr input_ptr input_offset output_offset
    input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (rowTile : Tile .real [BLOCK_SIZE]) (outVal : Tile .real [BLOCK_SIZE]) (sMid : BlockState),
        rowTile = ⟨fun i =>
          if (i.1 : Nat) < n_cols then
            some (st.readMem input_ptr (input_offset + st.pids 0 * input_row_stride + i.1 * input_col_stride))
          else none⟩ ∧
        outVal =
          (let m := opaqueMax1 hB rowTile
          let rmm := Tile.bop NumericDType.real.sub Broadcast.scalarR rowTile m
          let num := Tile.uop WithBot.realExp rmm
          let den := Tile.reduceSum 0 Bool.false num
          Tile.bop NumericDType.real.div Broadcast.scalarR num den) ∧
        exec k st = some ((TileShape.allIndices [BLOCK_SIZE]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < n_cols) then
              acc.writeMemTyped .real output_ptr
                (output_offset + st.pids 0 * output_row_stride + i.1 * output_col_stride)
                (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
    intro st
    let rowTile : Tile .real [BLOCK_SIZE] := ⟨fun i =>
      if (i.1 : Nat) < n_cols then
        some (st.readMem input_ptr (input_offset + st.pids 0 * input_row_stride + i.1 * input_col_stride))
      else none⟩
    let m := opaqueMax1 hB rowTile
    let rmm := Tile.bop NumericDType.real.sub Broadcast.scalarR rowTile m
    let num := Tile.uop WithBot.realExp rmm
    let den := Tile.reduceSum 0 Bool.false num
    let outVal := Tile.bop NumericDType.real.div Broadcast.scalarR num den
    have hExec : ∃ sMid,
        stepStmts k.body st = some ((TileShape.allIndices [BLOCK_SIZE]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < n_cols) then
              acc.writeMemTyped .real output_ptr
                (output_offset + st.pids 0 * output_row_stride + i.1 * output_col_stride)
                (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
      dsimp only [k, SoftmaxTriton1.softmax_kernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natAddMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp; erw [reduceMaxDrop_eq_opaqueMax1 hB]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceSum]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natAddMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · simp only [decide_eq_true_eq]; rfl
      · rfl
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨rowTile, outVal, sMid, rfl, rfl, hEx, hMem⟩
  obtain ⟨rowTile, outVal, sMid, hRow, hOutEq, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (s.pids 0))
      .real (fun _ => output_ptr)
      (fun i : TileIndex [BLOCK_SIZE] => output_offset + s.pids 0 * output_row_stride + i.1 * output_col_stride)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < n_cols))
      (TileShape.allIndices [BLOCK_SIZE]) sMid
      (fun i _ hact => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    rw [← hMem]
    exact hw r o hnot
  · intro m hAgree
    obtain ⟨rowTile', outVal', sMid', hRow', hOutEq', hExec', _⟩ := hStep { s with mem := m }
    have hRowEq : rowTile' = rowTile := by
      rw [hRow', hRow]
      congr 1; funext i
      by_cases hi : (i.1 : Nat) < n_cols
      · simp only [hi, ↓reduceIte]
        congr 1
        exact BlockState.readMem_congr
          (hAgree input_ptr _ ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩)
      · simp [hi]
    have hValEq : outVal' = outVal := by
      subst hRowEq
      rw [hOutEq', hOutEq]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases hown with ⟨rfl, j, hjB, hjC, rfl⟩
    rw [hValEq]
    exact foldl_writeMemTyped_hit_congr .real
      (fun _ => r)
      (fun i : TileIndex [BLOCK_SIZE] => output_offset + s.pids 0 * output_row_stride + i.1 * output_col_stride)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < n_cols))
      (TileShape.allIndices [BLOCK_SIZE]) sMid' sMid r _
      ⟨(⟨j, hjB⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hjC, rfl, rfl⟩

/-- Whole-grid structural theorem for `softmax_triton1` (`SoftmaxTriton1.softmax_kernel`). -/
theorem softmax_triton1_structural (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE n_rows : Nat)
    (hB : 0 < BLOCK_SIZE)
    (hStride : ∀ j, j < n_cols → j < BLOCK_SIZE → j * output_col_stride < output_row_stride)
    (s : BlockState) :
    GridStructural
      (SoftmaxTriton1.softmax_kernel output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
      ⟨[n_rows]⟩
      (fun idx => stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (idx.toPids 0))
      (fun idx => stridedRowRead input_ptr input_offset input_row_stride input_col_stride n_cols BLOCK_SIZE (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      softmax_triton1_program output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE
        hB (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hc₂, ho₂⟩
    exact hne (grid1_ext (strided_row_disjoint hStride hj₁ hc₁ hj₂ hc₂ (ho₁.symm.trans ho₂)))

end SoftmaxTriton1

/-! ## Row 2: `softmax_triton2` (`SoftmaxTriton2.softmax_kernel` & named refusal for `guarded_reciprocal_kernel`) -/

section SoftmaxTriton2

open VeriTile.Bench.Repairs

theorem softmax_triton2_toAlgorithm_ok (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat) :
    let ck := SoftmaxTriton2.softmax_kernel output_ptr input_ptr input_offset output_offset
      input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

/-- Whole-grid structural theorem for `softmax_triton2` (`SoftmaxTriton2.softmax_kernel`). -/
theorem softmax_triton2_structural (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE n_rows : Nat)
    (hB : 0 < BLOCK_SIZE)
    (hStride : ∀ j, j < n_cols → j < BLOCK_SIZE → j * output_col_stride < output_row_stride)
    (s : BlockState) :
    GridStructural
      (SoftmaxTriton2.softmax_kernel output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
      ⟨[n_rows]⟩
      (fun idx => stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (idx.toPids 0))
      (fun idx => stridedRowRead input_ptr input_offset input_row_stride input_col_stride n_cols BLOCK_SIZE (idx.toPids 0))
      s :=
  softmax_triton1_structural output_ptr input_ptr input_offset output_offset
    input_row_stride input_col_stride output_row_stride output_col_stride
    n_cols BLOCK_SIZE n_rows hB hStride s

/-- Named front-end refusal for `SoftmaxTriton2.guarded_reciprocal_kernel`:
`libdevice.finitef` requires compute-level FP semantics and is refused by `toAlgorithm?`. -/
theorem softmax_triton2_guarded_reciprocal_refusal (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat) :
    (SoftmaxTriton2.guarded_reciprocal_kernel output_ptr input_ptr input_offset output_offset
      input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgorithm? =
      Except.error (.requiresComputeSemantics "libdevice finite classification") := by
  rfl

end SoftmaxTriton2

/-! ## Row 3: `softmax_triton3` (`SoftmaxTriton3.softmax_kernel` & named refusal for `guarded_reciprocal_kernel`) -/

section SoftmaxTriton3

open VeriTile.Bench.Repairs

/-- Owned output cells of program `row` in `softmax_triton3`. -/
def softmaxTriton3Own (output_ptr : RegionName) (row_stride n_cols BLOCK_SIZE row : Nat) :
    WriteFootprint :=
  fun a => a.1 = output_ptr ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * row_stride + j

/-- Masked input (and optional mask) read domain of program `row` in `softmax_triton3`. -/
def softmaxTriton3Read (input_ptr mask_ptr : RegionName)
    (row_stride n_cols BLOCK_SIZE : Nat) (HAS_MASK : Bool) (row : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = input_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * row_stride + j) ∨
    (HAS_MASK = Bool.true ∧ a.1 = mask_ptr ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ j < n_cols ∧ a.2 = row * row_stride + j)

theorem softmax_triton3_toAlgorithm_ok (output_ptr input_ptr mask_ptr : RegionName)
    (row_stride n_cols BLOCK_SIZE : Nat) (HAS_MASK : Bool) :
    let ck := SoftmaxTriton3.softmax_kernel output_ptr input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases HAS_MASK <;> rfl

private theorem softmax_triton3_program (output_ptr input_ptr mask_ptr : RegionName)
    (row_stride n_cols BLOCK_SIZE : Nat) (HAS_MASK : Bool)
    (hB : 0 < BLOCK_SIZE) (s : BlockState) :
    ProgramStructural
      (SoftmaxTriton3.softmax_kernel output_ptr input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK).toAlgKernel
      (softmaxTriton3Own output_ptr row_stride n_cols BLOCK_SIZE (s.pids 0))
      (softmaxTriton3Read input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK (s.pids 0))
      s := by
  let k := (SoftmaxTriton3.softmax_kernel output_ptr input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (rowTile maskTile outVal : Tile .real [BLOCK_SIZE]) (sMid : BlockState),
        rowTile = ⟨fun i =>
          if (i.1 : Nat) < n_cols then
            some (st.readMem input_ptr (st.pids 0 * row_stride + i.1))
          else none⟩ ∧
        maskTile = ⟨fun i =>
          if (i.1 : Nat) < n_cols then
            some (st.readMem mask_ptr (st.pids 0 * row_stride + i.1))
          else some 0⟩ ∧
        outVal =
          (let m := opaqueMax1 hB rowTile
          let rmm0 := Tile.bop NumericDType.real.sub Broadcast.scalarR rowTile m
          let rmm := if HAS_MASK then Tile.bop NumericDType.real.add Broadcast.nil.consSame rmm0 maskTile else rmm0
          let num := Tile.uop WithBot.realExp rmm
          let den := Tile.reduceSum 0 Bool.false num
          Tile.bop NumericDType.real.div Broadcast.scalarR num den) ∧
        exec k st = some ((TileShape.allIndices [BLOCK_SIZE]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < n_cols) then
              acc.writeMemTyped .real output_ptr (st.pids 0 * row_stride + i.1) (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
    intro st
    let rowTile : Tile .real [BLOCK_SIZE] := ⟨fun i =>
      if (i.1 : Nat) < n_cols then
        some (st.readMem input_ptr (st.pids 0 * row_stride + i.1))
      else none⟩
    let maskTile : Tile .real [BLOCK_SIZE] := ⟨fun i =>
      if (i.1 : Nat) < n_cols then
        some (st.readMem mask_ptr (st.pids 0 * row_stride + i.1))
      else some 0⟩
    let m := opaqueMax1 hB rowTile
    let rmm0 := Tile.bop NumericDType.real.sub Broadcast.scalarR rowTile m
    let rmm := if HAS_MASK then Tile.bop NumericDType.real.add Broadcast.nil.consSame rmm0 maskTile else rmm0
    let num := Tile.uop WithBot.realExp rmm
    let den := Tile.reduceSum 0 Bool.false num
    let outVal := Tile.bop NumericDType.real.div Broadcast.scalarR num den
    have hExec : ∃ sMid,
        stepStmts k.body st = some ((TileShape.allIndices [BLOCK_SIZE]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < n_cols) then
              acc.writeMemTyped .real output_ptr (st.pids 0 * row_stride + i.1) (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
      cases HAS_MASK
      · dsimp only [k, SoftmaxTriton3.softmax_kernel, ComputeKernel.toAlgKernel,
          ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
          Except.bind, bind]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natMul]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp; erw [reduceMaxDrop_eq_opaqueMax1 hB]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceSum]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop]; rfl)]
        simp only [stepStmts.nil]
        apply Exists.intro
        refine ⟨?_, ?_⟩
        · simp only [decide_eq_true_eq]; rfl
        · rfl
      · dsimp only [k, SoftmaxTriton3.softmax_kernel, ComputeKernel.toAlgKernel,
          ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
          Except.bind, bind]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natMul]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp; erw [reduceMaxDrop_eq_opaqueMax1 hB]; simp; rfl)]
        rw [stepStmts.cons_some (by
          simp only [stepStmt, evalOp_constBool_local]
          rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
          rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop]; rfl)]
          rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
          rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
          simp only [stepStmts.nil]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceSum]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop]; rfl)]
        simp only [stepStmts.nil]
        apply Exists.intro
        refine ⟨?_, ?_⟩
        · simp only [decide_eq_true_eq]; rfl
        · rfl
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨rowTile, maskTile, outVal, sMid, rfl, rfl, rfl, hEx, hMem⟩
  obtain ⟨rowTile, maskTile, outVal, sMid, hRow, hMask, hOutEq, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := softmaxTriton3Own output_ptr row_stride n_cols BLOCK_SIZE (s.pids 0))
      .real (fun _ => output_ptr)
      (fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * row_stride + i.1)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < n_cols))
      (TileShape.allIndices [BLOCK_SIZE]) sMid
      (fun i _ hact => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    rw [← hMem]
    exact hw r o hnot
  · intro m hAgree
    obtain ⟨rowTile', maskTile', outVal', sMid', hRow', hMask', hOutEq', hExec', _⟩ :=
      hStep { s with mem := m }
    have hRowEq : rowTile' = rowTile := by
      rw [hRow', hRow]; congr 1; funext i
      by_cases hi : (i.1 : Nat) < n_cols
      · simp only [hi, ↓reduceIte]; congr 1
        exact BlockState.readMem_congr
          (hAgree input_ptr _ (Or.inl ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩))
      · simp [hi]
    have hValEq : outVal' = outVal := by
      subst hRowEq
      rw [hOutEq', hOutEq]
      cases HAS_MASK
      · rfl
      · have hMaskEq : maskTile' = maskTile := by
          rw [hMask', hMask]; congr 1; funext i
          by_cases hi : (i.1 : Nat) < n_cols
          · simp only [hi, ↓reduceIte]; congr 1
            exact BlockState.readMem_congr
              (hAgree mask_ptr _ (Or.inr ⟨rfl, rfl, i.1.val, i.1.isLt, hi, rfl⟩))
          · simp [hi]
        simp [hMaskEq]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases hown with ⟨rfl, j, hjB, hjC, rfl⟩
    rw [hValEq]
    exact foldl_writeMemTyped_hit_congr .real
      (fun _ => r)
      (fun i : TileIndex [BLOCK_SIZE] => s.pids 0 * row_stride + i.1)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < n_cols))
      (TileShape.allIndices [BLOCK_SIZE]) sMid' sMid r _
      ⟨(⟨j, hjB⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hjC, rfl, rfl⟩

/-- Whole-grid structural theorem for `softmax_triton3` (`SoftmaxTriton3.softmax_kernel`),
covering both `HAS_MASK = false` and `HAS_MASK = true`. -/
theorem softmax_triton3_structural (output_ptr input_ptr mask_ptr : RegionName)
    (row_stride n_cols BLOCK_SIZE n_rows : Nat) (HAS_MASK : Bool)
    (hB : 0 < BLOCK_SIZE)
    (hStride : ∀ j, j < n_cols → j < BLOCK_SIZE → j < row_stride)
    (s : BlockState) :
    GridStructural
      (SoftmaxTriton3.softmax_kernel output_ptr input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK).toAlgKernel
      ⟨[n_rows]⟩
      (fun idx => softmaxTriton3Own output_ptr row_stride n_cols BLOCK_SIZE (idx.toPids 0))
      (fun idx => softmaxTriton3Read input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      softmax_triton3_program output_ptr input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK
        hB (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hc₂, ho₂⟩
    have hStride1 : ∀ j, j < n_cols → j < BLOCK_SIZE → j * 1 < row_stride := by
      intro j hc hb; simpa using hStride j hc hb
    have heq : 0 + i₁.toPids 0 * row_stride + j₁ * 1 = 0 + i₂.toPids 0 * row_stride + j₂ * 1 := by
      simpa using ho₁.symm.trans ho₂
    exact hne (grid1_ext (strided_row_disjoint hStride1 hj₁ hc₁ hj₂ hc₂ heq))

/-- Named front-end refusal for `SoftmaxTriton3.guarded_reciprocal_kernel`:
`libdevice.finitef` requires compute-level FP semantics and is refused by `toAlgorithm?`. -/
theorem softmax_triton3_guarded_reciprocal_refusal (output_ptr input_ptr mask_ptr : RegionName)
    (row_stride n_cols BLOCK_SIZE : Nat) (HAS_MASK : Bool) :
    (SoftmaxTriton3.guarded_reciprocal_kernel output_ptr input_ptr mask_ptr row_stride n_cols BLOCK_SIZE HAS_MASK).toAlgorithm? =
      Except.error (.requiresComputeSemantics "libdevice finite classification") := by
  cases HAS_MASK <;> rfl

end SoftmaxTriton3

/-! ## Row 4: `triton_softmax` (`TritonSoftmax.softmax_kernel`) -/

section TritonSoftmax

open VeriTile.Bench.Repairs

theorem triton_softmax_toAlgorithm_ok (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat) :
    let ck := TritonSoftmax.softmax_kernel output_ptr input_ptr input_offset output_offset
      input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem triton_softmax_program (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState) :
    ProgramStructural
      (TritonSoftmax.softmax_kernel output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
      (stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (s.pids 0))
      (stridedRowRead input_ptr input_offset input_row_stride input_col_stride n_cols BLOCK_SIZE (s.pids 0))
      s := by
  let k := (TritonSoftmax.softmax_kernel output_ptr input_ptr input_offset output_offset
    input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (rowTile : Tile .real [BLOCK_SIZE]) (outVal : Tile .real [BLOCK_SIZE]) (sMid : BlockState),
        rowTile = ⟨fun i =>
          if (i.1 : Nat) < n_cols then
            some (st.readMem input_ptr (input_offset + st.pids 0 * input_row_stride + i.1 * input_col_stride))
          else none⟩ ∧
        outVal =
          (let m := opaqueMax1 hB rowTile
          let num := Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.scalarR rowTile m)
          let den := Tile.reduceSum 0 Bool.false num
          Tile.bop NumericDType.real.div Broadcast.scalarR num den) ∧
        exec k st = some ((TileShape.allIndices [BLOCK_SIZE]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < n_cols) then
              acc.writeMemTyped .real output_ptr
                (output_offset + st.pids 0 * output_row_stride + i.1 * output_col_stride)
                (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
    intro st
    let rowTile : Tile .real [BLOCK_SIZE] := ⟨fun i =>
      if (i.1 : Nat) < n_cols then
        some (st.readMem input_ptr (input_offset + st.pids 0 * input_row_stride + i.1 * input_col_stride))
      else none⟩
    let m := opaqueMax1 hB rowTile
    let num := Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.scalarR rowTile m)
    let den := Tile.reduceSum 0 Bool.false num
    let outVal := Tile.bop NumericDType.real.div Broadcast.scalarR num den
    have hExec : ∃ sMid,
        stepStmts k.body st = some ((TileShape.allIndices [BLOCK_SIZE]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < n_cols) then
              acc.writeMemTyped .real output_ptr
                (output_offset + st.pids 0 * output_row_stride + i.1 * output_col_stride)
                (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
      dsimp only [k, TritonSoftmax.softmax_kernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natAddMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, int_toNat_natAddMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff, int_toNat_natMul]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp; erw [reduceMaxDrop_eq_opaqueMax1 hB]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceSum]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff, int_toNat_natMul]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · simp only [decide_eq_true_eq]; rfl
      · rfl
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨rowTile, outVal, sMid, rfl, rfl, hEx, hMem⟩
  obtain ⟨rowTile, outVal, sMid, hRow, hOutEq, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (s.pids 0))
      .real (fun _ => output_ptr)
      (fun i : TileIndex [BLOCK_SIZE] => output_offset + s.pids 0 * output_row_stride + i.1 * output_col_stride)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < n_cols))
      (TileShape.allIndices [BLOCK_SIZE]) sMid
      (fun i _ hact => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    rw [← hMem]
    exact hw r o hnot
  · intro m hAgree
    obtain ⟨rowTile', outVal', sMid', hRow', hOutEq', hExec', _⟩ := hStep { s with mem := m }
    have hRowEq : rowTile' = rowTile := by
      rw [hRow', hRow]; congr 1; funext i
      by_cases hi : (i.1 : Nat) < n_cols
      · simp only [hi, ↓reduceIte]; congr 1
        exact BlockState.readMem_congr
          (hAgree input_ptr _ ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩)
      · simp [hi]
    have hValEq : outVal' = outVal := by
      subst hRowEq
      rw [hOutEq', hOutEq]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases hown with ⟨rfl, j, hjB, hjC, rfl⟩
    rw [hValEq]
    exact foldl_writeMemTyped_hit_congr .real
      (fun _ => r)
      (fun i : TileIndex [BLOCK_SIZE] => output_offset + s.pids 0 * output_row_stride + i.1 * output_col_stride)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < n_cols))
      (TileShape.allIndices [BLOCK_SIZE]) sMid' sMid r _
      ⟨(⟨j, hjB⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hjC, rfl, rfl⟩

/-- Whole-grid structural theorem for `triton_softmax` (`TritonSoftmax.softmax_kernel`). -/
theorem triton_softmax_structural (output_ptr input_ptr : RegionName)
    (input_offset output_offset input_row_stride input_col_stride
      output_row_stride output_col_stride n_cols BLOCK_SIZE n_rows : Nat)
    (hB : 0 < BLOCK_SIZE)
    (hStride : ∀ j, j < n_cols → j < BLOCK_SIZE → j * output_col_stride < output_row_stride)
    (s : BlockState) :
    GridStructural
      (TritonSoftmax.softmax_kernel output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE).toAlgKernel
      ⟨[n_rows]⟩
      (fun idx => stridedRowOwn output_ptr output_offset output_row_stride output_col_stride n_cols BLOCK_SIZE (idx.toPids 0))
      (fun idx => stridedRowRead input_ptr input_offset input_row_stride input_col_stride n_cols BLOCK_SIZE (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      triton_softmax_program output_ptr input_ptr input_offset output_offset
        input_row_stride input_col_stride output_row_stride output_col_stride n_cols BLOCK_SIZE
        hB (st.withGridIndex idx)
  · rcases h₁ with ⟨_, j₁, hj₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, j₂, hj₂, hc₂, ho₂⟩
    exact hne (grid1_ext (strided_row_disjoint hStride hj₁ hc₁ hj₂ hc₂ (ho₁.symm.trans ho₂)))

end TritonSoftmax

/-! ## Row 5: `ksoftmax_triton` (`Ksoftmax.forwardKernel`) -/

section KsoftmaxTriton

open VeriTile.Bench.Repairs

/-- Owned output cells of 2D program `(m, n)` in `ksoftmax_triton` (`Ksoftmax.forwardKernel`). -/
def ksoftmaxOwn (Y : RegionName) (stride_ym stride_yn K DEPTH m n : Nat) : WriteFootprint :=
  fun a => a.1 = Y ∧
    ∃ k : Nat, k < DEPTH ∧ k < K ∧ a.2 = m * stride_ym + n * stride_yn + k

/-- Masked input (and optional `M` mask for `MASK_TYPE` in `None`, `"qk"`, or `"bk"` via the
existing `host_mask_cases` adapter) read domain of 2D program `(m, n)` in `ksoftmax_triton`. -/
def ksoftmaxRead (X M : RegionName) (stride_xm stride_xn stride_m K DEPTH : Nat)
    (MASK_TYPE : Option String) (CAUSAL : Bool) (m n : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = X ∧ ∃ k : Nat, k < DEPTH ∧ k < K ∧ (CAUSAL = Bool.true → k ≤ n) ∧
      a.2 = m * stride_xm + n * stride_xn + k) ∨
    (MASK_TYPE = some "qk" ∧ a.1 = M ∧ ∃ k : Nat, k < DEPTH ∧ k < K ∧ (CAUSAL = Bool.true → k ≤ n) ∧
      a.2 = n * stride_m + k) ∨
    (MASK_TYPE.isSome = Bool.true ∧ MASK_TYPE ≠ some "qk" ∧ a.1 = M ∧
      ∃ k : Nat, k < DEPTH ∧ k < K ∧ (CAUSAL = Bool.true → k ≤ n) ∧
      a.2 = m * stride_m + k)

theorem ksoftmax_triton_toAlgorithm_ok (Y X M : RegionName)
    (stride_ym stride_yn stride_xm stride_xn stride_m K DEPTH : Nat)
    (LOG : Bool) (MASK_TYPE : Option String) (CAUSAL IS_FP16 : Bool) :
    let ck := Ksoftmax.forwardKernel Y X M stride_ym stride_yn stride_xm stride_xn stride_m
      K DEPTH LOG MASK_TYPE CAUSAL IS_FP16
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases LOG <;> cases CAUSAL <;> cases IS_FP16 <;> cases MASK_TYPE with
  | none => rfl
  | some s => by_cases h : s = "qk" <;> simp [Ksoftmax.forwardKernel, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind, h]

private theorem int_le_nat_iff (a b : Nat) :
    ComparableDType.int.le (a : Int) (b : Int) = decide (a ≤ b) := by
  change decide ((a : Int) ≤ (b : Int)) = decide (a ≤ b)
  simp

private theorem int_gt_nat_iff (a b : Nat) :
    ComparableDType.int.gt (a : Int) (b : Int) = decide (b < a) := by
  change decide ((b : Int) < (a : Int)) = decide (b < a)
  simp

private theorem ksoftmax_triton_program (Y X M : RegionName)
    (stride_ym stride_yn stride_xm stride_xn stride_m K DEPTH : Nat)
    (LOG : Bool) (MASK_TYPE : Option String) (CAUSAL IS_FP16 : Bool)
    (hD : 0 < DEPTH) (s : BlockState) :
    ProgramStructural
      (Ksoftmax.forwardKernel Y X M stride_ym stride_yn stride_xm stride_xn stride_m
        K DEPTH LOG MASK_TYPE CAUSAL IS_FP16).toAlgKernel
      (ksoftmaxOwn Y stride_ym stride_yn K DEPTH (s.pids 0) (s.pids 1))
      (ksoftmaxRead X M stride_xm stride_xn stride_m K DEPTH MASK_TYPE CAUSAL (s.pids 0) (s.pids 1))
      s := by
  let k := (Ksoftmax.forwardKernel Y X M stride_ym stride_yn stride_xm stride_xn stride_m
    K DEPTH LOG MASK_TYPE CAUSAL IS_FP16).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (xTile addMaskTile outVal : Tile .real [DEPTH]) (sMid : BlockState),
        xTile = ⟨fun i =>
          if (if CAUSAL then decide ((i.1 : Nat) < K) && decide ((i.1 : Nat) ≤ st.pids 1)
              else decide ((i.1 : Nat) < K)) = Bool.true then
            some (st.readMem X (st.pids 0 * stride_xm + st.pids 1 * stride_xn + i.1))
          else none⟩ ∧
        addMaskTile = ⟨fun i =>
          if (if CAUSAL then decide ((i.1 : Nat) < K) && decide ((i.1 : Nat) ≤ st.pids 1)
              else decide ((i.1 : Nat) < K)) = Bool.true then
            some (st.readMem M ((if MASK_TYPE == some "qk" then st.pids 1 else st.pids 0) * stride_m + i.1))
          else none⟩ ∧
        outVal =
          (let x1 : Tile .real [DEPTH] :=
            if CAUSAL then
              Tile.select
                ⟨fun i => decide (st.pids 1 < (i.1 : Nat))⟩
                ⟨fun _ => none⟩ xTile
            else xTile
           let x2 : Tile .real [DEPTH] :=
            if MASK_TYPE.isSome then
              Tile.bop NumericDType.real.add Broadcast.nil.consSame x1 addMaskTile
            else x1
           let z := Tile.bop NumericDType.real.sub Broadcast.scalarR x2 (opaqueMax1 hD x2)
           let num := Tile.uop WithBot.realExp z
           let den := Tile.reduceSum 0 Bool.false num
           if LOG then
             Tile.bop NumericDType.real.sub Broadcast.scalarR z (Tile.uop WithBot.realLog den)
           else
             Tile.bop NumericDType.real.div Broadcast.scalarR num den) ∧
        exec k st = some ((TileShape.allIndices [DEPTH]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < K) then
              acc.writeMemTyped .real Y (st.pids 0 * stride_ym + st.pids 1 * stride_yn + i.1) (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
    intro st
    let ioMask : Tile .bool [DEPTH] := ⟨fun i =>
      if CAUSAL then decide ((i.1 : Nat) < K) && decide ((i.1 : Nat) ≤ st.pids 1)
      else decide ((i.1 : Nat) < K)⟩
    let xTile : Tile .real [DEPTH] := ⟨fun i =>
      if ioMask.data i = Bool.true then
        some (st.readMem X (st.pids 0 * stride_xm + st.pids 1 * stride_xn + i.1))
      else none⟩
    let addMaskTile : Tile .real [DEPTH] := ⟨fun i =>
      if ioMask.data i = Bool.true then
        some (st.readMem M ((if MASK_TYPE == some "qk" then st.pids 1 else st.pids 0) * stride_m + i.1))
      else none⟩
    let x1 : Tile .real [DEPTH] :=
      if CAUSAL then
        Tile.select ⟨fun i => decide (st.pids 1 < (i.1 : Nat))⟩ ⟨fun _ => none⟩ xTile
      else xTile
    let x2 : Tile .real [DEPTH] :=
      if MASK_TYPE.isSome then
        Tile.bop NumericDType.real.add Broadcast.nil.consSame x1 addMaskTile
      else x1
    let z := Tile.bop NumericDType.real.sub Broadcast.scalarR x2 (opaqueMax1 hD x2)
    let num := Tile.uop WithBot.realExp z
    let den := Tile.reduceSum 0 Bool.false num
    let outVal :=
      if LOG then
        Tile.bop NumericDType.real.sub Broadcast.scalarR z (Tile.uop WithBot.realLog den)
      else
        Tile.bop NumericDType.real.div Broadcast.scalarR num den
    have hExec : ∃ sMid,
        stepStmts k.body st = some ((TileShape.allIndices [DEPTH]).foldl
          (fun acc i =>
            if decide ((i.1 : Nat) < K) then
              acc.writeMemTyped .real Y (st.pids 0 * stride_ym + st.pids 1 * stride_yn + i.1) (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
      dsimp only [k, Ksoftmax.forwardKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      -- Step 0..4: m, n, k, x_ptrs, io_mask
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, Tile.cop, int_lt_nat_iff]; rfl)]
      -- Step 5: if CAUSAL: io_mask = io_mask & (k <= n)
      let s4 : BlockState :=
        ((((st.setReg "m" .int [] (Tile.scalar (st.pids 0 : Int))).setReg
          "n" .int [] (Tile.scalar (st.pids 1 : Int))).setReg
          "k" .int [DEPTH] ⟨fun i => (i.1.val : Int)⟩).setReg
          "x_ptrs" .ptr [DEPTH] ⟨fun i => (X, st.pids 0 * stride_xm + st.pids 1 * stride_xn + i.1)⟩).setReg
          "io_mask" .bool [DEPTH] ⟨fun i => decide ((i.1 : Nat) < K)⟩
      let s5Val : BlockState :=
        if CAUSAL then s4.setReg "io_mask" .bool [DEPTH] ioMask else s4
      rw [stepStmts_ifThen_some (s' := s5Val)
        (by
          cases CAUSAL
          · simp [s5Val, s4, Tile.ptrAdd]
          · simp only [s5Val, s4, ↓reduceIte]
            rw [stepStmts.cons_some (by simp [stepStmt, Tile.cop, int_le_nat_iff]; rfl), stepStmts.nil]
            simp [ioMask, Tile.bop, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex]; rfl)]
      -- Abstract state s5 and carry its key register invariants cleanly!
      generalize hs5Def : s5Val = s5
      have h5_io : s5.regs .bool [DEPTH] "io_mask" = some ioMask := by
        rw [← hs5Def]; cases CAUSAL <;> simp [s5Val, s4, ioMask]
      have h5_xptrs : s5.regs .ptr [DEPTH] "x_ptrs" =
          some ⟨fun i => (X, st.pids 0 * stride_xm + st.pids 1 * stride_xn + i.1)⟩ := by
        rw [← hs5Def]; cases CAUSAL <;> simp [s5Val, s4]
      have h5_m : s5.regs .int [] "m" = some (Tile.scalar (st.pids 0 : Int)) := by
        rw [← hs5Def]; cases CAUSAL <;> simp [s5Val, s4]
      have h5_n : s5.regs .int [] "n" = some (Tile.scalar (st.pids 1 : Int)) := by
        rw [← hs5Def]; cases CAUSAL <;> simp [s5Val, s4]
      have h5_k : s5.regs .int [DEPTH] "k" = some ⟨fun i => (i.1.val : Int)⟩ := by
        rw [← hs5Def]; cases CAUSAL <;> simp [s5Val, s4]
      have h5_mem : s5.mem = st.mem := by
        rw [← hs5Def]; cases CAUSAL <;> rfl
      -- Step 6: x = tl.load(x_ptrs, mask=io_mask, other=-inf)
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, h5_io, h5_xptrs, BlockState.readMem, h5_mem]; rfl)]
      -- Step 7: if CAUSAL: off = -inf; off = off.to(x.dtype); x = tl.where(k > n, off, x)
      rw [stepStmts_ifThen_some (s' := (if CAUSAL then
        ((((s5.setReg "x" .real [DEPTH] xTile).setReg "off" .real [] (Tile.scalar none)).setReg
          "off" .real [] (Tile.scalar none)).setReg "x" .real [DEPTH] x1)
        else (s5.setReg "x" .real [DEPTH] xTile)))
        (by
          cases CAUSAL
          · simp [xTile, BlockState.readMem]
          · simp only [↓reduceIte]
            rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
            rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
            rw [stepStmts.cons_some (by simp [stepStmt, h5_k, h5_n, Tile.cop, int_gt_nat_iff]; rfl)]
            simp only [stepStmts.nil, x1, xTile, BlockState.readMem]; rfl)]
      generalize hs7Def : (if CAUSAL then _ else _) = s7
      have h7_x : s7.regs .real [DEPTH] "x" = some x1 := by
        rw [← hs7Def]; cases CAUSAL <;> simp [x1]
      have h7_io : s7.regs .bool [DEPTH] "io_mask" = some ioMask := by
        rw [← hs7Def]; cases CAUSAL <;> simp [h5_io]
      have h7_m : s7.regs .int [] "m" = some (Tile.scalar (st.pids 0 : Int)) := by
        rw [← hs7Def]; cases CAUSAL <;> simp [h5_m]
      have h7_n : s7.regs .int [] "n" = some (Tile.scalar (st.pids 1 : Int)) := by
        rw [← hs7Def]; cases CAUSAL <;> simp [h5_n]
      have h7_k : s7.regs .int [DEPTH] "k" = some ⟨fun i => (i.1.val : Int)⟩ := by
        rw [← hs7Def]; cases CAUSAL <;> simp [h5_k]
      have h7_mem : s7.mem = st.mem := by
        rw [← hs7Def]; cases CAUSAL <;> exact h5_mem
      -- Step 8: if MASK_TYPE is not None: ...
      rw [stepStmts_ifThen_some (s' := (if MASK_TYPE.isSome then
        (((s7.setReg "mask_ptrs" .ptr [DEPTH]
            ⟨fun i => (M, (if MASK_TYPE == some "qk" then st.pids 1 else st.pids 0) * stride_m + i.1)⟩).setReg
          "add_mask" .real [DEPTH] addMaskTile).setReg
          "x" .real [DEPTH] x2)
        else s7))
        (by
          cases MASK_TYPE with
          | none => simp
          | some sMT =>
              simp only [Option.isSome_some, ↓reduceIte]
              rw [stepStmts_ifThenElse_some (s' := s7.setReg "mask_ptrs" .ptr [DEPTH]
                ⟨fun i => (M, (if some sMT == some "qk" then st.pids 1 else st.pids 0) * stride_m + i.1)⟩)
                (by
                  by_cases hqk : sMT = "qk"
                  · subst hqk
                    simp only [beq_self_eq_true, ↓reduceIte]
                    rw [stepStmts.cons_some (by simp [stepStmt, h7_n, h7_k]; rfl), stepStmts.nil]
                    simp [Tile.ptrAdd]
                  · have hbeq2 : (some sMT == some "qk") = Bool.false := by simp [hqk]
                    simp only [hbeq2, Bool.false_eq_true, ↓reduceIte]
                    rw [stepStmts.cons_some (by simp [stepStmt, h7_m, h7_k]; rfl), stepStmts.nil]
                    simp [Tile.ptrAdd])]
              rw [stepStmts.cons_some (by simp [stepStmt, evalOp, h7_io, BlockState.readMem, h7_mem]; rfl)]
              rw [stepStmts.cons_some (by simp [stepStmt, h7_x]; rfl), stepStmts.nil]
              simp only [x2, addMaskTile, BlockState.readMem, Option.isSome_some, ↓reduceIte]
              by_cases hqk : sMT = "qk" <;> simp [hqk])]
      generalize hs8Def : (if MASK_TYPE.isSome then _ else _) = s8
      have h8_x : s8.regs .real [DEPTH] "x" = some x2 := by
        rw [← hs8Def]; cases MASK_TYPE <;> simp [x2, h7_x]
      have h8_m : s8.regs .int [] "m" = some (Tile.scalar (st.pids 0 : Int)) := by
        rw [← hs8Def]; cases MASK_TYPE <;> simp [h7_m]
      have h8_n : s8.regs .int [] "n" = some (Tile.scalar (st.pids 1 : Int)) := by
        rw [← hs8Def]; cases MASK_TYPE <;> simp [h7_n]
      have h8_k : s8.regs .int [DEPTH] "k" = some ⟨fun i => (i.1.val : Int)⟩ := by
        rw [← hs8Def]; cases MASK_TYPE <;> simp [h7_k]
      have h8_mem : s8.mem = st.mem := by
        rw [← hs8Def]; cases MASK_TYPE <;> exact h7_mem
      -- Step 9: z = x - tl.max(x, axis=0)
      rw [stepStmts.cons_some (by simp [stepStmt, h8_x]; erw [evalOp_reduceMax]; simp [h8_x]; erw [reduceMaxDrop_eq_opaqueMax1 hD]; simp; rfl)]
      -- Step 10: if IS_FP16: z = z.to(tl.float32)
      rw [stepStmts_ifThen_some (s' := (if IS_FP16 then
        ((s8.setReg "z" .real [DEPTH] z).setReg "z" .real [DEPTH] z)
        else (s8.setReg "z" .real [DEPTH] z)))
        (by
          cases IS_FP16
          · simp [z]
          · simp only [↓reduceIte]
            rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl), stepStmts.nil])]
      generalize hs10Def : (if IS_FP16 then _ else _) = s10
      have h10_z : s10.regs .real [DEPTH] "z" = some z := by
        rw [← hs10Def]; cases IS_FP16 <;> simp
      have h10_m : s10.regs .int [] "m" = some (Tile.scalar (st.pids 0 : Int)) := by
        rw [← hs10Def]; cases IS_FP16 <;> simp [h8_m]
      have h10_n : s10.regs .int [] "n" = some (Tile.scalar (st.pids 1 : Int)) := by
        rw [← hs10Def]; cases IS_FP16 <;> simp [h8_n]
      have h10_k : s10.regs .int [DEPTH] "k" = some ⟨fun i => (i.1.val : Int)⟩ := by
        rw [← hs10Def]; cases IS_FP16 <;> simp [h8_k]
      have h10_mem : s10.mem = st.mem := by
        rw [← hs10Def]; cases IS_FP16 <;> exact h8_mem
      -- Step 11..12: num = exp(z), denom = sum(num, axis=0)
      rw [stepStmts.cons_some (by simp [stepStmt, h10_z]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceSum]; simp; rfl)]
      -- Step 13: if LOG: y = z - log(denom) else: y = num / denom
      rw [stepStmts_ifThenElse_some (s' :=
        (((s10.setReg "num" .real [DEPTH] num).setReg "denom" .real [] den).setReg "y" .real [DEPTH] outVal))
        (by
          cases LOG
          · simp only [Bool.false_eq_true, ↓reduceIte]
            rw [stepStmts.cons_some (by simp [stepStmt]; rfl), stepStmts.nil]
            dsimp only [outVal, den, num]; rfl
          · simp only [↓reduceIte]
            rw [stepStmts.cons_some (by simp [stepStmt, h10_z]; rfl), stepStmts.nil]
            dsimp only [outVal, den, num]; rfl)]
      -- Step 14..15: y_ptrs, store
      rw [stepStmts.cons_some (by simp [stepStmt, h10_m, h10_n, h10_k]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, h10_k, Tile.cop, int_lt_nat_iff]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · simp only [decide_eq_true_eq, Tile.ptrAdd]; rfl
      · exact h10_mem
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨xTile, addMaskTile, outVal, sMid, rfl, rfl, rfl, hEx, hMem⟩
  obtain ⟨xTile, addMaskTile, outVal, sMid, hX, hM, hOut, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := ksoftmaxOwn Y stride_ym stride_yn K DEPTH (s.pids 0) (s.pids 1))
      .real (fun _ => Y)
      (fun i : TileIndex [DEPTH] => s.pids 0 * stride_ym + s.pids 1 * stride_yn + i.1)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < K))
      (TileShape.allIndices [DEPTH]) sMid
      (fun i _ hact => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    rw [← hMem]
    exact hw r o hnot
  · intro m hAgree
    obtain ⟨xTile', addMaskTile', outVal', sMid', hX', hM', hOut', hExec', _⟩ :=
      hStep { s with mem := m }
    have hXEq : xTile' = xTile := by
      rw [hX', hX]; congr 1; funext i
      cases CAUSAL
      · by_cases hi : (i.1 : Nat) < K
        · simp only [hi, decide_true, Bool.false_eq_true, ↓reduceIte]; congr 1
          exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
            (hAgree X _ (Or.inl ⟨rfl, i.1.val, i.1.isLt, hi, (fun h => by cases h), rfl⟩))
        · simp [hi]
      · by_cases hi : (i.1 : Nat) < K ∧ (i.1 : Nat) ≤ s.pids 1
        · simp only [hi.1, hi.2, decide_true, Bool.and_self, ↓reduceIte]; congr 1
          exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
            (hAgree X _ (Or.inl ⟨rfl, i.1.val, i.1.isLt, hi.1, (fun _ => hi.2), rfl⟩))
        · have hfalse : (decide ((i.1 : Nat) < K) && decide ((i.1 : Nat) ≤ s.pids 1)) = Bool.false := by
            by_cases h1 : (i.1 : Nat) < K
            · have h2 : ¬ ((i.1 : Nat) ≤ s.pids 1) := fun h2 => hi ⟨h1, h2⟩
              simp [h1, h2]
            · simp [h1]
          simp [hfalse]
    have hValEq : outVal' = outVal := by
      subst hXEq
      rw [hOut', hOut]
      cases MASK_TYPE with
      | none => rfl
      | some sMT =>
          have hMEq : addMaskTile' = addMaskTile := by
            rw [hM', hM]; congr 1; funext i
            by_cases hqk : sMT = "qk"
            · subst hqk
              cases CAUSAL
              · by_cases hi : (i.1 : Nat) < K
                · simp only [hi, decide_true, Bool.false_eq_true, ↓reduceIte, beq_self_eq_true]; congr 1
                  exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
                    (hAgree M _ (Or.inr (Or.inl ⟨rfl, rfl, i.1.val, i.1.isLt, hi, (fun h => by cases h), rfl⟩)))
                · simp [hi]
              · by_cases hi : (i.1 : Nat) < K ∧ (i.1 : Nat) ≤ s.pids 1
                · simp only [hi.1, hi.2, decide_true, Bool.and_self, ↓reduceIte]; congr 1
                  exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
                    (hAgree M _ (Or.inr (Or.inl ⟨rfl, rfl, i.1.val, i.1.isLt, hi.1, (fun _ => hi.2), rfl⟩)))
                · have hfalse : (decide ((i.1 : Nat) < K) && decide ((i.1 : Nat) ≤ s.pids 1)) = Bool.false := by
                    by_cases h1 : (i.1 : Nat) < K
                    · have h2 : ¬ ((i.1 : Nat) ≤ s.pids 1) := fun h2 => hi ⟨h1, h2⟩
                      simp [h1, h2]
                    · simp [h1]
                  simp [hfalse]
            · have hbeq : (some sMT == some "qk") = Bool.false := by simp [hqk]
              cases CAUSAL
              · by_cases hi : (i.1 : Nat) < K
                · simp only [hi, decide_true, ↓reduceIte, hbeq, Bool.false_eq_true]; congr 1
                  exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
                    (hAgree M _ (Or.inr (Or.inr ⟨rfl, (by simp [hqk]), rfl, i.1.val, i.1.isLt, hi, (fun h => by cases h), rfl⟩)))
                · simp [hi]
              · by_cases hi : (i.1 : Nat) < K ∧ (i.1 : Nat) ≤ s.pids 1
                · simp only [hi.1, hi.2, decide_true, Bool.and_self, ↓reduceIte, hbeq, Bool.false_eq_true]; congr 1
                  exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
                    (hAgree M _ (Or.inr (Or.inr ⟨rfl, (by simp [hqk]), rfl, i.1.val, i.1.isLt, hi.1, (fun _ => hi.2), rfl⟩)))
                · have hfalse : (decide ((i.1 : Nat) < K) && decide ((i.1 : Nat) ≤ s.pids 1)) = Bool.false := by
                    by_cases h1 : (i.1 : Nat) < K
                    · have h2 : ¬ ((i.1 : Nat) ≤ s.pids 1) := fun h2 => hi ⟨h1, h2⟩
                      simp [h1, h2]
                    · simp [h1]
                  simp [hfalse]
          simp [hMEq]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases hown with ⟨rfl, kIdx, hkD, hkK, rfl⟩
    rw [hValEq]
    exact foldl_writeMemTyped_hit_congr .real
      (fun _ => r)
      (fun i : TileIndex [DEPTH] => s.pids 0 * stride_ym + s.pids 1 * stride_yn + i.1)
      (fun i => outVal.data i) (fun i => decide ((i.1 : Nat) < K))
      (TileShape.allIndices [DEPTH]) sMid' sMid r _
      ⟨(⟨kIdx, hkD⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hkK, rfl, rfl⟩

/-- Whole-grid structural theorem for `ksoftmax_triton` (`Ksoftmax.forwardKernel`) over
all combinations of `LOG`, `MASK_TYPE`, `CAUSAL`, and `IS_FP16`. -/
theorem ksoftmax_triton_structural (Y X M : RegionName)
    (stride_ym stride_yn stride_xm stride_xn stride_m K DEPTH M_dim N_dim : Nat)
    (LOG : Bool) (MASK_TYPE : Option String) (CAUSAL IS_FP16 : Bool)
    (hD : 0 < DEPTH)
    (hStrideN : ∀ k, k < DEPTH → k < K → k < stride_yn)
    (hStrideM : N_dim * stride_yn ≤ stride_ym)
    (s : BlockState) :
    GridStructural
      (Ksoftmax.forwardKernel Y X M stride_ym stride_yn stride_xm stride_xn stride_m
        K DEPTH LOG MASK_TYPE CAUSAL IS_FP16).toAlgKernel
      ⟨[M_dim, N_dim]⟩
      (fun idx => ksoftmaxOwn Y stride_ym stride_yn K DEPTH (idx.toPids 0) (idx.toPids 1))
      (fun idx => ksoftmaxRead X M stride_xm stride_xn stride_m K DEPTH MASK_TYPE CAUSAL (idx.toPids 0) (idx.toPids 1))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      ksoftmax_triton_program Y X M stride_ym stride_yn stride_xm stride_xn stride_m
        K DEPTH LOG MASK_TYPE CAUSAL IS_FP16 hD (st.withGridIndex idx)
  · rcases h₁ with ⟨_, k₁, hk₁D, hk₁K, ho₁⟩
    rcases h₂ with ⟨_, k₂, hk₂D, hk₂K, ho₂⟩
    have hlt1 := hStrideN k₁ hk₁D hk₁K
    have hlt2 := hStrideN k₂ hk₂D hk₂K
    have hn1 : i₁.toPids 1 < N_dim := grid2_pid1_lt i₁
    have hn2 : i₂.toPids 1 < N_dim := grid2_pid1_lt i₂
    have heq := ho₁.symm.trans ho₂
    have hb1 : i₁.toPids 1 * stride_yn + k₁ < stride_ym := by
      have : (i₁.toPids 1 + 1) * stride_yn ≤ N_dim * stride_yn := Nat.mul_le_mul_right _ hn1
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hb2 : i₂.toPids 1 * stride_yn + k₂ < stride_ym := by
      have : (i₂.toPids 1 + 1) * stride_yn ≤ N_dim * stride_yn := Nat.mul_le_mul_right _ hn2
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hmEq : i₁.toPids 0 = i₂.toPids 0 := by
      by_contra hne0
      rcases Nat.lt_or_gt_of_ne hne0 with hlt | hgt
      · have : (i₁.toPids 0 + 1) * stride_ym ≤ i₂.toPids 0 * stride_ym := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (i₂.toPids 0 + 1) * stride_ym ≤ i₁.toPids 0 * stride_ym := Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hnEq : i₁.toPids 1 = i₂.toPids 1 := by
      rw [hmEq] at heq
      by_contra hne1
      rcases Nat.lt_or_gt_of_ne hne1 with hlt | hgt
      · have : (i₁.toPids 1 + 1) * stride_yn ≤ i₂.toPids 1 * stride_yn := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (i₂.toPids 1 + 1) * stride_yn ≤ i₁.toPids 1 * stride_yn := Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    exact hne (grid2_ext hmEq hnEq)

end KsoftmaxTriton

/-! ## Row 6: `log_softmax` (`LogSoftmax.Source.forwardKernel`) -/

section LogSoftmaxRow

open VeriTile.Bench.Repairs

/-- Owned output cells of 2D program `(pid_m, pid_k)` in `log_softmax`. -/
def logSoftmaxOwn (output_ptr : RegionName) (M N K BM BN pid_m pid_k : Nat) : WriteFootprint :=
  fun a => a.1 = output_ptr ∧
    ∃ (im in_ : Nat), im < BM ∧ in_ < BN ∧
      pid_m * BM + im < M ∧ in_ < N ∧ pid_k < K ∧
      a.2 = (pid_m * BM + im) * N * K + in_ * K + pid_k

/-- Masked input reduction domain of 2D program `(pid_m, pid_k)` in `log_softmax`. -/
def logSoftmaxRead (input_ptr : RegionName) (M N K BM BN pid_m pid_k : Nat) : WriteFootprint :=
  fun a => a.1 = input_ptr ∧
    ∃ (im in_ : Nat), im < BM ∧ in_ < BN ∧
      pid_m * BM + im < M ∧ in_ < N ∧ pid_k < K ∧
      a.2 = (pid_m * BM + im) * N * K + in_ * K + pid_k

theorem log_softmax_toAlgorithm_ok (output_ptr input_ptr : RegionName) (M N K BM BN : Nat) :
    let ck := LogSoftmax.Source.forwardKernel output_ptr input_ptr M N K BM BN
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem int_min_nat_pred {a b : Nat} (h : a < b) :
    min (a : Int) ((b : Int) - 1) = (a : Int) := by
  exact min_eq_left (by omega)

private theorem logSoftmax_active_offset {pm pk M N K BM im in_ : Nat}
    (hm : pm * BM + im < M) (hn : in_ < N) (hk : pk < K) :
    Int.toNat (NumericDType.int.add
      (NumericDType.int.add
        (NumericDType.int.mul
          (NumericDType.int.mul (min ((pm * BM + im : Nat) : Int) ((M : Int) - 1)) (N : Int))
          (K : Int))
        (NumericDType.int.mul (min (in_ : Int) ((N : Int) - 1)) (K : Int)))
      (min (pk : Int) ((K : Int) - 1))) =
      (pm * BM + im) * N * K + in_ * K + pk := by
  rw [int_min_nat_pred hm, int_min_nat_pred hn, int_min_nat_pred hk]
  change Int.toNat ((((pm * BM + im : Nat) : Int) * (N : Int)) * (K : Int) + (in_ : Int) * (K : Int) + (pk : Int)) = _
  rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add]
  exact Int.toNat_natCast _

private theorem log_softmax_program (output_ptr input_ptr : RegionName) (M N K BM BN : Nat)
    (hBN : 0 < BN) (s : BlockState) :
    ProgramStructural
      (LogSoftmax.Source.forwardKernel output_ptr input_ptr M N K BM BN).toAlgKernel
      (logSoftmaxOwn output_ptr M N K BM BN (s.pids 0) (s.pids 1))
      (logSoftmaxRead input_ptr M N K BM BN (s.pids 0) (s.pids 1))
      s := by
  let k := (LogSoftmax.Source.forwardKernel output_ptr input_ptr M N K BM BN).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (inpTile outVal : Tile .real [BM, BN]) (sMid : BlockState),
        inpTile = ⟨fun i =>
          if (st.pids 0 * BM + i.1.val < M ∧ i.2.1.val < N ∧ st.pids 1 < K) then
            some (st.readMem input_ptr ((st.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + st.pids 1))
          else none⟩ ∧
        outVal =
          (let maxRow := Tile.expandDim 1 (opaqueMaxMat1 hBN inpTile)
           let rmm := Tile.bop NumericDType.real.sub Broadcast.nil.consR.consSame inpTile maxRow
           let num := Tile.uop WithBot.realExp rmm
           let den := Tile.expandDim 1 (Tile.reduceSum 1 Bool.false num)
           Tile.bop NumericDType.real.sub Broadcast.nil.consR.consSame rmm (Tile.uop WithBot.realLog den)) ∧
        exec k st = some ((TileShape.allIndices [BM, BN]).foldl
          (fun acc i =>
            if (decide (st.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (st.pids 1 < K)) then
              acc.writeMemTyped .real output_ptr
                ((st.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + st.pids 1)
                (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
    intro st
    let inpTile : Tile .real [BM, BN] := ⟨fun i =>
      if (st.pids 0 * BM + i.1.val < M ∧ i.2.1.val < N ∧ st.pids 1 < K) then
        some (st.readMem input_ptr ((st.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + st.pids 1))
      else none⟩
    let maxRow := Tile.expandDim 1 (opaqueMaxMat1 hBN inpTile)
    let rmm := Tile.bop NumericDType.real.sub Broadcast.nil.consR.consSame inpTile maxRow
    let num := Tile.uop WithBot.realExp rmm
    let den := Tile.expandDim 1 (Tile.reduceSum 1 Bool.false num)
    let outVal := Tile.bop NumericDType.real.sub Broadcast.nil.consR.consSame rmm (Tile.uop WithBot.realLog den)
    have hExec : ∃ sMid,
        stepStmts k.body st = some ((TileShape.allIndices [BM, BN]).foldl
          (fun acc i =>
            if (decide (st.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (st.pids 1 < K)) then
              acc.writeMemTyped .real output_ptr
                ((st.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + st.pids 1)
                (outVal.data i)
            else acc) sMid) ∧
        sMid.mem = st.mem := by
      dsimp only [k, LogSoftmax.Source.forwardKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      -- Step 0..3: pid_m, pid_k, m_offset, n_offset
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      -- Step 4: m64, n64, k64 tuple unpack (ifThen true)
      rw [stepStmts.cons_some (by
        simp only [stepStmt, evalOp_constBool_local]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        simp only [stepStmts.nil]; rfl)]
      -- Step 5..9: safe_m, safe_n, safe_k, offset, mask
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; erw [evalOp_expandDim]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; erw [evalOp_expandDim]; simp; rfl)]
      -- Abstract state s9 with simplified offset/mask registers to keep later steps tiny!
      let maskTile : Tile .bool [BM, BN] := ⟨fun i =>
        decide (st.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (st.pids 1 < K)⟩
      let offTile : Tile .int [BM, BN] := ⟨fun i =>
        (((min ((st.pids 0 : Int) * (BM : Int) + (i.1.val : Int)) ((M : Int) - 1)) * (N : Int)) * (K : Int)) +
          (min (i.2.1.val : Int) ((N : Int) - 1)) * (K : Int) +
          min (st.pids 1 : Int) ((K : Int) - 1)⟩
      generalize hs9 : (BlockState.setReg _ "mask" .bool [BM, BN] _) = s9
      have h9_mask : s9.regs .bool [BM, BN] "mask" = some maskTile := by
        rw [← hs9]; simp only [BlockState.setReg_same, Option.some.injEq]
        apply tile_ext; intro i
        change (decide ((st.pids 0 : Int) * (BM : Int) + (i.1.val : Int) < (M : Int)) &&
          decide ((i.2.1.val : Int) < (N : Int)) && decide ((st.pids 1 : Int) < (K : Int))) =
          (decide (st.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (st.pids 1 < K))
        have hmnCast : (st.pids 0 : Int) * (BM : Int) + (i.1.val : Int) =
            ((st.pids 0 * BM + i.1.val : Nat) : Int) := by
          rw [← Int.natCast_mul, ← Int.natCast_add]
        rw [hmnCast]
        have h1 : decide (((st.pids 0 * BM + i.1.val : Nat) : Int) < (M : Int)) =
            decide (st.pids 0 * BM + i.1.val < M) := by
          by_cases h : st.pids 0 * BM + i.1.val < M
          · have hI : ((st.pids 0 * BM + i.1.val : Nat) : Int) < (M : Int) := by omega
            simp only [h, hI, decide_true]
          · have hI : ¬ (((st.pids 0 * BM + i.1.val : Nat) : Int) < (M : Int)) := by omega
            simp only [h, hI, decide_false]
        have h2 : decide ((i.2.1.val : Int) < (N : Int)) = decide (i.2.1.val < N) := by
          by_cases h : i.2.1.val < N
          · have hI : (i.2.1.val : Int) < (N : Int) := by omega
            simp only [h, hI, decide_true]
          · have hI : ¬ ((i.2.1.val : Int) < (N : Int)) := by omega
            simp only [h, hI, decide_false]
        have h3 : decide ((st.pids 1 : Int) < (K : Int)) = decide (st.pids 1 < K) := by
          by_cases h : st.pids 1 < K
          · have hI : (st.pids 1 : Int) < (K : Int) := by omega
            simp only [h, hI, decide_true]
          · have hI : ¬ ((st.pids 1 : Int) < (K : Int)) := by omega
            simp only [h, hI, decide_false]
        rw [h1, h2, h3]
      have h9_off : s9.regs .int [BM, BN] "offset" = some offTile := by
        rw [← hs9]
        simp only [BlockState.setReg, show ("offset" : RegName) ≠ "mask" by decide,
          ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i
        dsimp only [offTile, Tile.bop, Tile.cop, Tile.select, Tile.expandDim, TileShape.dropInsertedIndex,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, NumericDType.add, NumericDType.sub,
          NumericDType.mul, ComparableDType.lt]
        simp only [decide_eq_true_eq, Int.min_def]
        have hle_lt : ∀ (a b : Int), (if a < b then a else b) = (if a ≤ b then a else b) := by
          intro a b; by_cases h : a < b
          · have hle : a ≤ b := le_of_lt h; simp [h, hle]
          · by_cases heq : a = b
            · subst heq; simp
            · have hle : ¬ a ≤ b := by omega
              simp [h, hle]
        rw [hle_lt, hle_lt, hle_lt]
      have h9_mem : s9.mem = st.mem := by rw [← hs9]; rfl
      -- Step 10..11: load into __veritile_load_0, cast to inp (= inpTile!)
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, h9_mask, h9_off]; rfl)]
      have hLoadEq : (⟨fun i : TileIndex [BM, BN] =>
          if maskTile.data i = Bool.true then
            some (s9.readMem input_ptr (Int.toNat (offTile.data i)))
          else none⟩ : Tile .real [BM, BN]) = inpTile := by
        apply tile_ext; intro i
        dsimp only [maskTile, offTile, inpTile, BlockState.readMem]
        rw [h9_mem]
        by_cases hact : st.pids 0 * BM + i.1.val < M ∧ i.2.1.val < N ∧ st.pids 1 < K
        · rcases hact with ⟨hm, hn, hk⟩
          simp only [hm, hn, hk, decide_true, Bool.and_self, ↓reduceIte, and_self]
          have hmnCast : (st.pids 0 : Int) * (BM : Int) + (i.1.val : Int) =
              ((st.pids 0 * BM + i.1.val : Nat) : Int) := by
            rw [← Int.natCast_mul, ← Int.natCast_add]
          rw [hmnCast]
          have hoff : Int.toNat (min ((st.pids 0 * BM + i.1.val : Nat) : Int) ((M : Int) - 1) * (N : Int) * (K : Int) +
              min (i.2.1.val : Int) ((N : Int) - 1) * (K : Int) +
              min (st.pids 1 : Int) ((K : Int) - 1)) = (st.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + st.pids 1 :=
            logSoftmax_active_offset hm hn hk
          rw [hoff]
        · have hbf : (decide (st.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (st.pids 1 < K)) = Bool.false := by
            by_cases hm : st.pids 0 * BM + i.1.val < M
            · by_cases hn : i.2.1.val < N
              · have hk : ¬ (st.pids 1 < K) := fun hk => hact ⟨hm, hn, hk⟩
                simp [hm, hn, hk]
              · simp [hm, hn]
            · simp [hm]
          simp only [hbf, Bool.false_eq_true, ↓reduceIte, if_neg hact]
      rw [hLoadEq]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
      rw [stepStmts.cons_some (by
        simp [stepStmt]; erw [evalOp_expandDim]; simp; erw [evalOp_reduceMax]; simp
        erw [reduceMaxDrop_eq_opaqueMaxMat1 hBN]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by
        simp [stepStmt]; erw [evalOp_expandDim]; simp; erw [evalOp_reduceSum]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      -- Step 16: store
      rw [stepStmts.cons_some (by simp [stepStmt, h9_mask, h9_off]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · congr 1
        refine foldl_congr rfl fun acc i _ => ?_
        dsimp only [maskTile, offTile]
        by_cases hact : st.pids 0 * BM + i.1.val < M ∧ i.2.1.val < N ∧ st.pids 1 < K
        · rcases hact with ⟨hm, hn, hk⟩
          simp only [hm, hn, hk, decide_true, Bool.and_self, ↓reduceIte]
          have hmnCast : (st.pids 0 : Int) * (BM : Int) + (i.1.val : Int) =
              ((st.pids 0 * BM + i.1.val : Nat) : Int) := by
            rw [← Int.natCast_mul, ← Int.natCast_add]
          rw [hmnCast]
          have hoff : Int.toNat (min ((st.pids 0 * BM + i.1.val : Nat) : Int) ((M : Int) - 1) * (N : Int) * (K : Int) +
              min (i.2.1.val : Int) ((N : Int) - 1) * (K : Int) +
              min (st.pids 1 : Int) ((K : Int) - 1)) = (st.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + st.pids 1 :=
            logSoftmax_active_offset hm hn hk
          rw [hoff]; rfl
        · have hbf : (decide (st.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (st.pids 1 < K)) = Bool.false := by
            by_cases hm : st.pids 0 * BM + i.1.val < M
            · by_cases hn : i.2.1.val < N
              · have hk : ¬ (st.pids 1 < K) := fun hk => hact ⟨hm, hn, hk⟩
                simp [hm, hn, hk]
              · simp [hm, hn]
            · simp [hm]
          simp only [hbf, Bool.false_eq_true, ↓reduceIte]
      · exact h9_mem
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨inpTile, outVal, sMid, rfl, rfl, hEx, hMem⟩
  obtain ⟨inpTile, outVal, sMid, hInp, hOut, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := logSoftmaxOwn output_ptr M N K BM BN (s.pids 0) (s.pids 1))
      .real (fun _ => output_ptr)
      (fun i : TileIndex [BM, BN] => (s.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + s.pids 1)
      (fun i => outVal.data i)
      (fun i => decide (s.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (s.pids 1 < K))
      (TileShape.allIndices [BM, BN]) sMid
      (fun i _ hact => by
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hact
        exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hact.1.1, hact.1.2, hact.2, rfl⟩)
    rw [← hMem]
    exact hw r o hnot
  · intro m hAgree
    obtain ⟨inpTile', outVal', sMid', hInp', hOut', hExec', _⟩ := hStep { s with mem := m }
    have hInpEq : inpTile' = inpTile := by
      rw [hInp', hInp]; congr 1; funext i
      by_cases hact : s.pids 0 * BM + i.1.val < M ∧ i.2.1.val < N ∧ s.pids 1 < K
      · dsimp only
        rw [if_pos hact, if_pos hact]; congr 1
        exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
          (hAgree input_ptr _ ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hact.1, hact.2.1, hact.2.2, rfl⟩)
      · dsimp only
        rw [if_neg hact, if_neg hact]
    have hValEq : outVal' = outVal := by
      subst hInpEq; rw [hOut', hOut]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases hown with ⟨rfl, im, in_, him, hin, hmM, hnN, hkK, rfl⟩
    rw [hValEq]
    exact foldl_writeMemTyped_hit_congr .real
      (fun _ => r)
      (fun i : TileIndex [BM, BN] => (s.pids 0 * BM + i.1.val) * N * K + i.2.1.val * K + s.pids 1)
      (fun i => outVal.data i)
      (fun i => decide (s.pids 0 * BM + i.1.val < M) && decide (i.2.1.val < N) && decide (s.pids 1 < K))
      (TileShape.allIndices [BM, BN]) sMid' sMid r _
      ⟨(⟨im, him⟩, ⟨in_, hin⟩, PUnit.unit), TileShape.mem_allIndices _ _,
        by simp [hmM, hnN, hkK], rfl, rfl⟩

/-- Whole-grid structural theorem for `log_softmax` (`LogSoftmax.Source.forwardKernel`). -/
theorem log_softmax_structural (output_ptr input_ptr : RegionName) (M N K BM BN grid_m : Nat)
    (hBN : 0 < BN) (s : BlockState) :
    GridStructural
      (LogSoftmax.Source.forwardKernel output_ptr input_ptr M N K BM BN).toAlgKernel
      ⟨[grid_m, K]⟩
      (fun idx => logSoftmaxOwn output_ptr M N K BM BN (idx.toPids 0) (idx.toPids 1))
      (fun idx => logSoftmaxRead input_ptr M N K BM BN (idx.toPids 0) (idx.toPids 1))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      log_softmax_program output_ptr input_ptr M N K BM BN hBN (st.withGridIndex idx)
  · rcases h₁ with ⟨_, im₁, in₁, him₁, _, _, hin₁, hk₁, ho₁⟩
    rcases h₂ with ⟨_, im₂, in₂, him₂, _, _, hin₂, hk₂, ho₂⟩
    have heq := ho₁.symm.trans ho₂
    have hKpos : 0 < K := by omega
    have hNpos : 0 < N := by omega
    have hBMpos : 0 < BM := by omega
    have hpk : i₁.toPids 1 = i₂.toPids 1 := by
      have hmod := congrArg (· % K) heq
      dsimp only at hmod
      have h1 : ((i₁.toPids 0 * BM + im₁) * N * K + in₁ * K + i₁.toPids 1) % K = i₁.toPids 1 := by
        rw [show (i₁.toPids 0 * BM + im₁) * N * K + in₁ * K + i₁.toPids 1 =
              i₁.toPids 1 + K * ((i₁.toPids 0 * BM + im₁) * N + in₁) by ring]
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hk₁]
      have h2 : ((i₂.toPids 0 * BM + im₂) * N * K + in₂ * K + i₂.toPids 1) % K = i₂.toPids 1 := by
        rw [show (i₂.toPids 0 * BM + im₂) * N * K + in₂ * K + i₂.toPids 1 =
              i₂.toPids 1 + K * ((i₂.toPids 0 * BM + im₂) * N + in₂) by ring]
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hk₂]
      rw [h1, h2] at hmod
      exact hmod
    have hdivK : (i₁.toPids 0 * BM + im₁) * N + in₁ = (i₂.toPids 0 * BM + im₂) * N + in₂ := by
      have hsub : ((i₁.toPids 0 * BM + im₁) * N + in₁) * K =
                  ((i₂.toPids 0 * BM + im₂) * N + in₂) * K := by
        rw [hpk] at heq; linarith
      exact Nat.eq_of_mul_eq_mul_right hKpos hsub
    have hmRow : i₁.toPids 0 * BM + im₁ = i₂.toPids 0 * BM + im₂ := by
      have hdivN := congrArg (· / N) hdivK
      dsimp only at hdivN
      rw [Nat.mul_comm _ N, Nat.mul_comm _ N, Nat.mul_add_div hNpos, Nat.mul_add_div hNpos,
          Nat.div_eq_of_lt hin₁, Nat.div_eq_of_lt hin₂, Nat.add_zero, Nat.add_zero] at hdivN
      exact hdivN
    have hpm : i₁.toPids 0 = i₂.toPids 0 := by
      have hdivB := congrArg (· / BM) hmRow
      dsimp only at hdivB
      rw [Nat.mul_comm _ BM, Nat.mul_comm _ BM, Nat.mul_add_div hBMpos, Nat.mul_add_div hBMpos,
          Nat.div_eq_of_lt him₁, Nat.div_eq_of_lt him₂, Nat.add_zero, Nat.add_zero] at hdivB
      exact hdivB
    exact hne (grid2_ext hpm hpk)

end LogSoftmaxRow

/-! ## Row 7: `logsumexp_fwd` (Named `toAlgorithm?` refusal on `positive_inf = float('inf')`) -/

section LogsumexpFwdRow

open VeriTile.Bench.Repairs

/-- Named front-end refusal for `LogsumexpFwd.rowBlockKernel`:
`positive_inf = float('inf')` lowers to a non-finite constant bitcast that `toAlgorithm?`
explicitly refuses with `EraseDTypeError.requiresComputeSemantics "runtime bitcast"`. -/
theorem logsumexp_fwd_toAlgorithm_refusal (x z : RegionName) (D B : Nat) (HAS_SCALE : Bool) :
    (LogsumexpFwd.rowBlockKernel x z D B HAS_SCALE).toAlgorithm? =
      Except.error (.requiresComputeSemantics "runtime bitcast") := by
  cases HAS_SCALE <;>
    simp [LogsumexpFwd.rowBlockKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeOp.constOpToAlgorithm?,
      ComputeOp.constPayload?, ComputeDType.eraseDType, Except.bind, bind]

/-- Named front-end refusal for `LogsumexpFwd.rowBlockCandidateKernel`:
like the primary kernel, `positive_inf = float('inf')` is explicitly refused by `toAlgorithm?`. -/
theorem logsumexp_fwd_candidate_toAlgorithm_refusal (x z : RegionName) (D B : Nat) (HAS_SCALE : Bool) :
    (LogsumexpFwd.rowBlockCandidateKernel x z D B HAS_SCALE).toAlgorithm? =
      Except.error (.requiresComputeSemantics "runtime bitcast") := by
  cases HAS_SCALE <;>
    simp [LogsumexpFwd.rowBlockCandidateKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeOp.constOpToAlgorithm?,
      ComputeOp.constPayload?, ComputeDType.eraseDType, Except.bind, bind]

/-- Index-arithmetic injectivity lemma for the store offset `i_n * cdiv D B + i_d` matching
`logsumexp_fwd`'s 2D launch grid `(N, cdiv D B)` (pure `Nat` index arithmetic; does not mention
the refused kernel; no frame or locality theorem). -/
theorem logsumexp_fwd_grid_output_disjoint {D B : Nat}
    {i_n₁ i_n₂ i_d₁ i_d₂ : Nat}
    (h1 : i_d₁ < (D + B - 1) / B) (h2 : i_d₂ < (D + B - 1) / B)
    (heq : i_n₁ * ((D + B - 1) / B) + i_d₁ = i_n₂ * ((D + B - 1) / B) + i_d₂) :
    i_n₁ = i_n₂ ∧ i_d₁ = i_d₂ := by
  have hND : 0 < (D + B - 1) / B := by omega
  have hdiv := congrArg (· / ((D + B - 1) / B)) heq
  dsimp only at hdiv
  rw [Nat.mul_comm i_n₁ _, Nat.mul_comm i_n₂ _, Nat.mul_add_div hND, Nat.mul_add_div hND,
      Nat.div_eq_of_lt h1, Nat.div_eq_of_lt h2, Nat.add_zero, Nat.add_zero] at hdiv
  exact ⟨hdiv, by rw [hdiv] at heq; omega⟩

end LogsumexpFwdRow

/-! ## Row 8: `max_reduction` (`stage1Kernel`, `stage2Kernel`, `dimensionKernel`) -/

section MaxReductionRow

open VeriTile.Bench.Repairs

/-- Masked input read domain of program `pid` in `MaxReduction.stage1Kernel`. -/
def maxStage1Read (inp : RegionName) (M BLOCK_SIZE pid : Nat) : WriteFootprint :=
  fun a => a.1 = inp ∧ ∃ j : Nat, j < BLOCK_SIZE ∧ pid * BLOCK_SIZE + j < M ∧ a.2 = pid * BLOCK_SIZE + j

theorem max_reduction_stage1_toAlgorithm_ok (inp mid : RegionName) (M BLOCK_SIZE : Nat) :
    let ck := MaxReduction.stage1Kernel inp mid M BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem max_reduction_stage1_program (inp mid : RegionName) (M BLOCK_SIZE : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState) :
    ProgramStructural
      (MaxReduction.stage1Kernel inp mid M BLOCK_SIZE).toAlgKernel
      (WriteFootprint.singleton mid (s.pids 0))
      (maxStage1Read inp M BLOCK_SIZE (s.pids 0))
      s := by
  let k := (MaxReduction.stage1Kernel inp mid M BLOCK_SIZE).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (inpTile : Tile .real [BLOCK_SIZE]) (maxVal : Tile .real []) (sMid : BlockState),
        inpTile = ⟨fun i =>
          if st.pids 0 * BLOCK_SIZE + i.1.val < M then
            some (st.readMem inp (st.pids 0 * BLOCK_SIZE + i.1.val))
          else none⟩ ∧
        maxVal = opaqueMax1 hB inpTile ∧
        exec k st = some (sMid.writeMemTyped .real mid (st.pids 0) (maxVal.data PUnit.unit)) ∧
        sMid.mem = st.mem := by
    intro st
    let inpTile : Tile .real [BLOCK_SIZE] := ⟨fun i =>
      if st.pids 0 * BLOCK_SIZE + i.1.val < M then
        some (st.readMem inp (st.pids 0 * BLOCK_SIZE + i.1.val))
      else none⟩
    let maxVal := opaqueMax1 hB inpTile
    have hExec : ∃ (sMid : BlockState),
        stepStmts k.body st = some (sMid.writeMemTyped .real mid (st.pids 0) (maxVal.data PUnit.unit)) ∧
        sMid.mem = st.mem := by
      dsimp only [k, MaxReduction.stage1Kernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp; erw [reduceMaxDrop_eq_opaqueMax1 hB]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, show TileShape.allIndices [] = [PUnit.unit] from rfl]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · have hTileEq : (⟨fun i : TileIndex [BLOCK_SIZE] =>
            if NumericDType.int.add (NumericDType.int.mul (st.pids 0 : Int) (BLOCK_SIZE : Int)) (i.1.val : Int) < (M : Int) then
              some (st.readMem inp (st.pids 0 * BLOCK_SIZE + i.1.val))
            else none⟩ : Tile .real [BLOCK_SIZE]) = inpTile := by
          congr 1; funext i
          have hmn : NumericDType.int.add (NumericDType.int.mul (st.pids 0 : Int) (BLOCK_SIZE : Int)) (i.1.val : Int) =
              ((st.pids 0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by
            change (st.pids 0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = _
            rw [← Int.natCast_mul, ← Int.natCast_add]
          rw [hmn]
          by_cases hlt : st.pids 0 * BLOCK_SIZE + i.1.val < M
          · have hltI : ((st.pids 0 * BLOCK_SIZE + i.1.val : Nat) : Int) < (M : Int) := by omega
            simp only [hlt, hltI, ↓reduceIte]
          · have hltI : ¬ (((st.pids 0 * BLOCK_SIZE + i.1.val : Nat) : Int) < (M : Int)) := by omega
            simp only [hlt, hltI, ↓reduceIte]
        simp only [hTileEq]
        rfl
      · rfl
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨inpTile, maxVal, sMid, rfl, rfl, hEx, hMem⟩
  obtain ⟨inpTile, maxVal, sMid, hInp, hMax, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    rw [← hMem]
    exact BlockState.writeMemTyped_writeWithin (P := WriteFootprint.singleton mid (s.pids 0))
      .real mid (s.pids 0) (maxVal.data PUnit.unit) rfl r o hnot
  · intro m hAgree
    obtain ⟨inpTile', maxVal', sMid', hInp', hMax', hExec', _⟩ := hStep { s with mem := m }
    have hInpEq : inpTile' = inpTile := by
      rw [hInp', hInp]; congr 1; funext i
      by_cases hi : s.pids 0 * BLOCK_SIZE + i.1.val < M
      · simp only [hi, ↓reduceIte]; congr 1
        exact BlockState.readMem_congr
          (hAgree inp _ ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩)
      · simp [hi]
    have hMaxEq : maxVal' = maxVal := by subst hInpEq; rw [hMax', hMax]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases Prod.mk.inj hown with ⟨rfl, rfl⟩
    rw [hMaxEq]
    simp [BlockState.writeMemTyped, BlockState.writeMem]

/-- Whole-grid structural theorem for `max_reduction` Stage 1 (`MaxReduction.stage1Kernel`). -/
theorem max_reduction_stage1_structural (inp mid : RegionName) (M BLOCK_SIZE num_blocks : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState) :
    GridStructural
      (MaxReduction.stage1Kernel inp mid M BLOCK_SIZE).toAlgKernel
      ⟨[num_blocks]⟩
      (fun idx => WriteFootprint.singleton mid (idx.toPids 0))
      (fun idx => maxStage1Read inp M BLOCK_SIZE (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      max_reduction_stage1_program inp mid M BLOCK_SIZE hB (st.withGridIndex idx)
  · rcases Prod.mk.inj h₁ with ⟨rfl, rfl⟩
    exact hne (grid1_ext (Prod.mk.inj h₂).2)

/-- Masked input read domain of `MaxReduction.stage2Kernel`. -/
def maxStage2Read (mid : RegionName) (mid_size BLOCK_MID : Nat) : WriteFootprint :=
  fun a => a.1 = mid ∧ ∃ j : Nat, j < BLOCK_MID ∧ j < mid_size ∧ a.2 = j

theorem max_reduction_stage2_toAlgorithm_ok (mid out : RegionName) (mid_size BLOCK_MID : Nat) :
    let ck := MaxReduction.stage2Kernel mid out mid_size BLOCK_MID
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem max_reduction_stage2_program (mid out : RegionName) (mid_size BLOCK_MID : Nat)
    (hB : 0 < BLOCK_MID) (s : BlockState) :
    ProgramStructural
      (MaxReduction.stage2Kernel mid out mid_size BLOCK_MID).toAlgKernel
      (WriteFootprint.singleton out 0)
      (maxStage2Read mid mid_size BLOCK_MID)
      s := by
  let k := (MaxReduction.stage2Kernel mid out mid_size BLOCK_MID).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (midTile : Tile .real [BLOCK_MID]) (maxVal : Tile .real []) (sMid : BlockState),
        midTile = ⟨fun i =>
          if (i.1 : Nat) < mid_size then
            some (st.readMem mid i.1.val)
          else none⟩ ∧
        maxVal = opaqueMax1 hB midTile ∧
        exec k st = some (sMid.writeMemTyped .real out 0 (maxVal.data PUnit.unit)) ∧
        sMid.mem = st.mem := by
    intro st
    let midTile : Tile .real [BLOCK_MID] := ⟨fun i =>
      if (i.1 : Nat) < mid_size then
        some (st.readMem mid i.1.val)
      else none⟩
    let maxVal := opaqueMax1 hB midTile
    have hExec : ∃ (sMid : BlockState),
        stepStmts k.body st = some (sMid.writeMemTyped .real out 0 (maxVal.data PUnit.unit)) ∧
        sMid.mem = st.mem := by
      dsimp only [k, MaxReduction.stage2Kernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, Tile.cop, int_lt_nat_iff]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp; erw [reduceMaxDrop_eq_opaqueMax1 hB]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp, show TileShape.allIndices [] = [PUnit.unit] from rfl]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · congr 1
      · rfl
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨midTile, maxVal, sMid, rfl, rfl, hEx, hMem⟩
  obtain ⟨midTile, maxVal, sMid, hMid, hMax, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    rw [← hMem]
    exact BlockState.writeMemTyped_writeWithin (P := WriteFootprint.singleton out 0)
      .real out 0 (maxVal.data PUnit.unit) rfl r o hnot
  · intro m hAgree
    obtain ⟨midTile', maxVal', sMid', hMid', hMax', hExec', _⟩ := hStep { s with mem := m }
    have hMidEq : midTile' = midTile := by
      rw [hMid', hMid]; congr 1; funext i
      by_cases hi : (i.1 : Nat) < mid_size
      · simp only [hi, ↓reduceIte]; congr 1
        exact BlockState.readMem_congr
          (hAgree mid _ ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩)
      · simp [hi]
    have hMaxEq : maxVal' = maxVal := by subst hMidEq; rw [hMax', hMax]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases Prod.mk.inj hown with ⟨rfl, rfl⟩
    rw [hMaxEq]
    simp [BlockState.writeMemTyped, BlockState.writeMem]

/-- Whole-grid structural theorem for `max_reduction` Stage 2 (`MaxReduction.stage2Kernel`). -/
theorem max_reduction_stage2_structural (mid out : RegionName) (mid_size BLOCK_MID : Nat)
    (hB : 0 < BLOCK_MID) (s : BlockState) :
    GridStructural
      (MaxReduction.stage2Kernel mid out mid_size BLOCK_MID).toAlgKernel
      ⟨[1]⟩
      (fun _ => WriteFootprint.singleton out 0)
      (fun _ => maxStage2Read mid mid_size BLOCK_MID)
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      max_reduction_stage2_program mid out mid_size BLOCK_MID hB (st.withGridIndex idx)
  · exfalso; apply hne
    apply grid1_ext
    have h1 : i₁.toPids 0 < 1 := by simp [GridIndex.toPids, Grid.rank, Grid.dim]
    have h2 : i₂.toPids 0 < 1 := by simp [GridIndex.toPids, Grid.rank, Grid.dim]
    omega

/-- Owned output cells (value & index buffers) of 2D program `(pid_m, pid_k)` in
`MaxReduction.dimensionKernel`. -/
def maxDimOwn (out_value out_index : RegionName) (M K BLOCK_M pid_m pid_k : Nat) : WriteFootprint :=
  fun a => (a.1 = out_value ∨ a.1 = out_index) ∧
    ∃ im : Nat, im < BLOCK_M ∧ pid_m * BLOCK_M + im < M ∧
      a.2 = (pid_m * BLOCK_M + im) * K + pid_k

/-- Masked input reduction domain of 2D program `(pid_m, pid_k)` in `MaxReduction.dimensionKernel`. -/
def maxDimRead (inp : RegionName) (M N K BLOCK_M BLOCK_N pid_m pid_k : Nat) : WriteFootprint :=
  fun a => a.1 = inp ∧
    ∃ (im in_ : Nat), im < BLOCK_M ∧ in_ < BLOCK_N ∧
      pid_m * BLOCK_M + im < M ∧ in_ < N ∧
      a.2 = (pid_m * BLOCK_M + im) * N * K + in_ * K + pid_k

theorem max_reduction_dim_toAlgorithm_ok (inp out_value out_index : RegionName)
    (M N K BLOCK_M BLOCK_N : Nat) :
    let ck := MaxReduction.dimensionKernel inp out_value out_index M N K BLOCK_M BLOCK_N
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem max_reduction_dim_program (inp out_value out_index : RegionName)
    (M N K BLOCK_M BLOCK_N : Nat) (hBN : 0 < BLOCK_N) (s : BlockState) :
    ProgramStructural
      (MaxReduction.dimensionKernel inp out_value out_index M N K BLOCK_M BLOCK_N).toAlgKernel
      (maxDimOwn out_value out_index M K BLOCK_M (s.pids 0) (s.pids 1))
      (maxDimRead inp M N K BLOCK_M BLOCK_N (s.pids 0) (s.pids 1))
      s := by
  let k := (MaxReduction.dimensionKernel inp out_value out_index M N K BLOCK_M BLOCK_N).toAlgKernel
  have hStep : ∀ (st : BlockState),
      ∃ (inpTile : Tile .real [BLOCK_M, BLOCK_N]) (valTile : Tile .real [BLOCK_M])
        (idxTile : Tile .int [BLOCK_M]) (sMid : BlockState),
        inpTile = ⟨fun i =>
          if (st.pids 0 * BLOCK_M + i.1.val < M ∧ i.2.1.val < N) then
            some (st.readMem inp ((st.pids 0 * BLOCK_M + i.1.val) * N * K + i.2.1.val * K + st.pids 1))
          else none⟩ ∧
        valTile = opaqueMaxMat1 hBN inpTile ∧
        idxTile = ⟨fun i => ((Tile.argMaxDrop (shape := [BLOCK_M, BLOCK_N]) 1 inpTile).data i : Int)⟩ ∧
        exec k st = some
          ((TileShape.allIndices [BLOCK_M]).foldl
            (fun acc i =>
              if decide (st.pids 0 * BLOCK_M + i.1.val < M) then
                acc.writeMemTyped .int out_index ((st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1) (idxTile.data i)
              else acc)
            ((TileShape.allIndices [BLOCK_M]).foldl
              (fun acc i =>
                if decide (st.pids 0 * BLOCK_M + i.1.val < M) then
                  acc.writeMemTyped .real out_value ((st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1) (valTile.data i)
                else acc) sMid)) ∧
        sMid.mem = st.mem := by
    intro st
    let inpTile : Tile .real [BLOCK_M, BLOCK_N] := ⟨fun i =>
      if (st.pids 0 * BLOCK_M + i.1.val < M ∧ i.2.1.val < N) then
        some (st.readMem inp ((st.pids 0 * BLOCK_M + i.1.val) * N * K + i.2.1.val * K + st.pids 1))
      else none⟩
    let valTile := opaqueMaxMat1 hBN inpTile
    let idxTile : Tile .int [BLOCK_M] :=
      ⟨fun i => ((Tile.argMaxDrop (shape := [BLOCK_M, BLOCK_N]) 1 inpTile).data i : Int)⟩
    have hExec : ∃ sMid,
        stepStmts k.body st = some
          ((TileShape.allIndices [BLOCK_M]).foldl
            (fun acc i =>
              if decide (st.pids 0 * BLOCK_M + i.1.val < M) then
                acc.writeMemTyped .int out_index ((st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1) (idxTile.data i)
              else acc)
            ((TileShape.allIndices [BLOCK_M]).foldl
              (fun acc i =>
                if decide (st.pids 0 * BLOCK_M + i.1.val < M) then
                  acc.writeMemTyped .real out_value ((st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1) (valTile.data i)
                else acc) sMid)) ∧
        sMid.mem = st.mem := by
      dsimp only [k, MaxReduction.dimensionKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind]
      -- Step 0..9: pid_m, pid_k, m_offset, n_offset, offset, offset_index, mask1, mask, inp_ptrs, inp_vals
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; erw [evalOp_expandDim]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; erw [evalOp_expandDim]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      -- Step 10: ifThen true [result_value, result_index]
      rw [stepStmts.cons_some (by
        simp only [stepStmt, evalOp_constBool_local]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_indexedMaxValue_real]; simp; erw [reduceMaxDrop_eq_opaqueMaxMat1 hBN]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_argMaxTyped_real]; simp; rfl)]
        simp only [stepStmts.nil]; rfl)]
      -- Step 11..12: out_value_ptrs, out_index_ptrs
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      -- Step 13: store out_value
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      -- Step 14: store out_index (registers are preserved by step 13's foldl!)
      have hFoldRegs : ∀ (l : List (TileIndex [BLOCK_M])) (st0 : BlockState)
          (f : TileIndex [BLOCK_M] → Bool) (g : TileIndex [BLOCK_M] → RegionName × Nat)
          (v : TileIndex [BLOCK_M] → TileCarrier .real),
          (l.foldl (fun acc i => if f i then acc.writeMemTyped .real (g i).1 (g i).2 (v i) else acc) st0).regs =
            st0.regs := by
        intro l
        induction l with
        | nil => intro _ _ _ _; rfl
        | cons hd tl ih =>
            intro st0 f g v
            rw [List.foldl_cons, ih]
            by_cases h : f hd = Bool.true
            · simp only [h, ↓reduceIte]; rfl
            · simp [h]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · have hTileEq :
            (⟨fun i : TileIndex [BLOCK_M, BLOCK_N] =>
              if (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int) ∧ i.2.1.val < N then
                some (st.readMem inp
                  (Int.toNat (((((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (N : Int)) * (K : Int)) +
                    (i.2.1.val : Int) * (K : Int) + (st.pids 1 : Int))))
              else none⟩ : Tile .real [BLOCK_M, BLOCK_N]) = inpTile := by
          apply tile_ext; intro i
          dsimp only [inpTile]
          have hmnCast : (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) =
              ((st.pids 0 * BLOCK_M + i.1.val : Nat) : Int) := by push_cast; omega
          by_cases hact : st.pids 0 * BLOCK_M + i.1.val < M ∧ i.2.1.val < N
          · have hlt1 : (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int) := by rw [hmnCast]; omega
            simp only [hlt1, hact.1, hact.2, and_self, ↓reduceIte]
            have hoff : Int.toNat (((((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (N : Int)) * (K : Int)) +
                (i.2.1.val : Int) * (K : Int) + (st.pids 1 : Int)) =
                (st.pids 0 * BLOCK_M + i.1.val) * N * K + i.2.1.val * K + st.pids 1 := by
              have hEq : ((((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (N : Int)) * (K : Int)) +
                  (i.2.1.val : Int) * (K : Int) + (st.pids 1 : Int) =
                  (((st.pids 0 * BLOCK_M + i.1.val) * N * K + i.2.1.val * K + st.pids 1 : Nat) : Int) := by
                push_cast; ring
              rw [hEq, Int.toNat_natCast]
            rw [hoff]
          · have hnegI : ¬ ((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int) ∧ i.2.1.val < N) := by
              rw [hmnCast]; omega
            simp only [hnegI, hact, ↓reduceIte]
        congr 1
        refine foldl_congr ?_ fun acc i _ => ?_
        · refine foldl_congr rfl fun acc i _ => ?_
          simp only [Tile.cop, Tile.bop, Tile.expandDim, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar_data, NumericDType.add, NumericDType.mul, ComparableDType.lt, decide_eq_true_eq]
          have hmnCast : (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) =
              ((st.pids 0 * BLOCK_M + i.1.val : Nat) : Int) := by push_cast; omega
          by_cases hact : st.pids 0 * BLOCK_M + i.1.val < M
          · have hlt1 : (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int) := by rw [hmnCast]; omega
            simp only [hact, hlt1, ↓reduceIte]
            erw [hTileEq]
            have hOff : Int.toNat (((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (K : Int) + (st.pids 1 : Int)) =
                (st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1 := by
              have hEq : ((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (K : Int) + (st.pids 1 : Int) =
                  (((st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1 : Nat) : Int) := by
                push_cast; ring
              rw [hEq, Int.toNat_natCast]
            rw [hOff]; rfl
          · have hlt1 : ¬ ((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int)) := by rw [hmnCast]; omega
            simp only [hact, hlt1, ↓reduceIte]
        · simp only [Tile.cop, Tile.bop, Tile.expandDim, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar_data, NumericDType.add, NumericDType.mul, ComparableDType.lt, decide_eq_true_eq, idxTile]
          have hmnCast : (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) =
              ((st.pids 0 * BLOCK_M + i.1.val : Nat) : Int) := by push_cast; omega
          by_cases hact : st.pids 0 * BLOCK_M + i.1.val < M
          · have hlt1 : (st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int) := by rw [hmnCast]; omega
            simp only [hact, hlt1, ↓reduceIte]
            erw [hTileEq]
            have hOff : Int.toNat (((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (K : Int) + (st.pids 1 : Int)) =
                (st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1 := by
              have hEq : ((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int)) * (K : Int) + (st.pids 1 : Int) =
                  (((st.pids 0 * BLOCK_M + i.1.val) * K + st.pids 1 : Nat) : Int) := by
                push_cast; ring
              rw [hEq, Int.toNat_natCast]
            rw [hOff]; rfl
          · have hlt1 : ¬ ((st.pids 0 : Int) * (BLOCK_M : Int) + (i.1.val : Int) < (M : Int)) := by rw [hmnCast]; omega
            simp only [hact, hlt1, ↓reduceIte]
      · rfl
    obtain ⟨sMid, hEx, hMem⟩ := hExec
    exact ⟨inpTile, valTile, idxTile, sMid, rfl, rfl, rfl, hEx, hMem⟩
  obtain ⟨inpTile, valTile, idxTile, sMid, hInp, hVal, hIdx, hExec, hMem⟩ := hStep s
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    let s1 := (TileShape.allIndices [BLOCK_M]).foldl
      (fun acc i =>
        if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
          acc.writeMemTyped .real out_value ((s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1) (valTile.data i)
        else acc) sMid
    have hw1 := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := maxDimOwn out_value out_index M K BLOCK_M (s.pids 0) (s.pids 1))
      .real (fun _ => out_value)
      (fun i : TileIndex [BLOCK_M] => (s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1)
      (fun i => valTile.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
      (TileShape.allIndices [BLOCK_M]) sMid
      (fun i _ hact => ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    have hw2 := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := maxDimOwn out_value out_index M K BLOCK_M (s.pids 0) (s.pids 1))
      .int (fun _ => out_index)
      (fun i : TileIndex [BLOCK_M] => (s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1)
      (fun i => idxTile.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
      (TileShape.allIndices [BLOCK_M]) s1
      (fun i _ hact => ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    rw [← hMem]
    exact (hw1 r o hnot).trans (hw2 r o hnot)
  · intro m hAgree
    obtain ⟨inpTile', valTile', idxTile', sMid', hInp', hVal', hIdx', hExec', _⟩ := hStep { s with mem := m }
    have hInpEq : inpTile' = inpTile := by
      rw [hInp', hInp]; congr 1; funext i
      by_cases hact : s.pids 0 * BLOCK_M + i.1.val < M ∧ i.2.1.val < N
      · dsimp only
        rw [if_pos hact, if_pos hact]; congr 1
        exact BlockState.readMem_congr (s₁ := { s with mem := m }) (s₂ := s)
          (hAgree inp _ ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hact.1, hact.2, rfl⟩)
      · dsimp only
        rw [if_neg hact, if_neg hact]
    have hValEq : valTile' = valTile := by subst hInpEq; rw [hVal', hVal]
    have hIdxEq : idxTile' = idxTile := by subst hInpEq; rw [hIdx', hIdx]
    refine ⟨_, hExec', fun r o hown => ?_⟩
    rcases hown with ⟨hr, im, himB, hmM, rfl⟩
    rw [hValEq, hIdxEq]
    by_cases hri : r = out_index
    · subst hri
      exact foldl_writeMemTyped_hit_congr .int
        (fun _ => r)
        (fun i : TileIndex [BLOCK_M] => (s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1)
        (fun i => idxTile.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
        (TileShape.allIndices [BLOCK_M]) _ _ r _
        ⟨(⟨im, himB⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hmM, rfl, rfl⟩
    · have hrv : r = out_value := hr.resolve_right hri
      subst hrv
      have hPres2 : ∀ (st0 : BlockState),
          ((TileShape.allIndices [BLOCK_M]).foldl
            (fun acc i =>
              if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
                acc.writeMemTyped .int out_index ((s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1) (idxTile.data i)
              else acc) st0).mem r ((s.pids 0 * BLOCK_M + im) * K + s.pids 1) =
            st0.mem r ((s.pids 0 * BLOCK_M + im) * K + s.pids 1) := by
        intro st0
        have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
          (P := fun a => a.1 = out_index)
          .int (fun _ => out_index)
          (fun i : TileIndex [BLOCK_M] => (s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1)
          (fun i => idxTile.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
          (TileShape.allIndices [BLOCK_M]) st0 (fun _ _ _ => rfl)
        exact (hw r _ hri).symm
      rw [hPres2, hPres2]
      exact foldl_writeMemTyped_hit_congr .real
        (fun _ => r)
        (fun i : TileIndex [BLOCK_M] => (s.pids 0 * BLOCK_M + i.1.val) * K + s.pids 1)
        (fun i => valTile.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
        (TileShape.allIndices [BLOCK_M]) sMid' sMid r _
        ⟨(⟨im, himB⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hmM, rfl, rfl⟩

/-- Whole-grid structural theorem for `max_reduction` dimension reduction (`MaxReduction.dimensionKernel`). -/
theorem max_reduction_dim_structural (inp out_value out_index : RegionName)
    (M N K BLOCK_M BLOCK_N grid_m : Nat) (hBN : 0 < BLOCK_N) (s : BlockState) :
    GridStructural
      (MaxReduction.dimensionKernel inp out_value out_index M N K BLOCK_M BLOCK_N).toAlgKernel
      ⟨[grid_m, K]⟩
      (fun idx => maxDimOwn out_value out_index M K BLOCK_M (idx.toPids 0) (idx.toPids 1))
      (fun idx => maxDimRead inp M N K BLOCK_M BLOCK_N (idx.toPids 0) (idx.toPids 1))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      max_reduction_dim_program inp out_value out_index M N K BLOCK_M BLOCK_N hBN (st.withGridIndex idx)
  · rcases h₁ with ⟨_, im₁, him₁, _, ho₁⟩
    rcases h₂ with ⟨_, im₂, him₂, _, ho₂⟩
    have hk₁ : i₁.toPids 1 < K := grid2_pid1_lt i₁
    have hk₂ : i₂.toPids 1 < K := grid2_pid1_lt i₂
    have hKpos : 0 < K := by omega
    have hBMpos : 0 < BLOCK_M := by omega
    have heq := ho₁.symm.trans ho₂
    have hpk : i₁.toPids 1 = i₂.toPids 1 := by
      have hmod := congrArg (· % K) heq
      dsimp only at hmod
      rw [Nat.mul_comm _ K, Nat.mul_comm _ K, Nat.mul_add_mod, Nat.mul_add_mod,
          Nat.mod_eq_of_lt hk₁, Nat.mod_eq_of_lt hk₂] at hmod
      exact hmod
    have hmRow : i₁.toPids 0 * BLOCK_M + im₁ = i₂.toPids 0 * BLOCK_M + im₂ := by
      rw [hpk] at heq
      exact Nat.eq_of_mul_eq_mul_right hKpos (by omega)
    have hpm : i₁.toPids 0 = i₂.toPids 0 := by
      have hdiv := congrArg (· / BLOCK_M) hmRow
      dsimp only at hdiv
      rw [Nat.mul_comm _ BLOCK_M, Nat.mul_comm _ BLOCK_M, Nat.mul_add_div hBMpos, Nat.mul_add_div hBMpos,
          Nat.div_eq_of_lt him₁, Nat.div_eq_of_lt him₂, Nat.add_zero, Nat.add_zero] at hdiv
      exact hdiv
    exact hne (grid2_ext hpm hpk)

end MaxReductionRow

/-! ### Row 9: `mean_reduction` (`MeanReduction.sourceKernel`) -/

section MeanReductionRow
open VeriTile.Bench.Repairs

/-- `MeanReduction.sourceKernel` lowers cleanly via `ComputeKernel.toAlgorithm?`. -/
theorem mean_reduction_toAlgorithm_ok (X Mean : RegionName) (M N BLOCK_M BLOCK_N : Nat) :
    (MeanReduction.sourceKernel X Mean M N BLOCK_M BLOCK_N).toAlgorithm? =
      .ok (MeanReduction.sourceKernel X Mean M N BLOCK_M BLOCK_N).toAlgKernel := by
  simp [MeanReduction.sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- Output footprint owned by program `pid_m` in `MeanReduction.sourceKernel`:
the active rows `pid_m * BLOCK_M + im < M` of `Mean`. -/
def meanOwn (Mean : RegionName) (M BLOCK_M pid_m : Nat) : WriteFootprint :=
  fun a => a.1 = Mean ∧ ∃ im, im < BLOCK_M ∧ pid_m * BLOCK_M + im < M ∧ a.2 = pid_m * BLOCK_M + im

/-- Masked input reduction domain read by program `pid_m` in `MeanReduction.sourceKernel`:
columns `0 ≤ col < N` across active rows `pid_m * BLOCK_M + im < M` of `X`. -/
def meanRead (X : RegionName) (M N BLOCK_M pid_m : Nat) : WriteFootprint :=
  fun a => a.1 = X ∧ ∃ im col, im < BLOCK_M ∧ pid_m * BLOCK_M + im < M ∧ col < N ∧
    a.2 = (pid_m * BLOCK_M + im) * N + col

/-- Loop body of `MeanReduction.sourceKernel`'s `for off in range(0, N, BLOCK_N)` loop. -/
private abbrev meanLoopBody (N BLOCK_M BLOCK_N : Nat) : List Stmt :=
  match (MeanReduction.sourceKernel "" "" 0 N BLOCK_M BLOCK_N).toAlgKernel.body with
  | [_, _, _, _, _, .forRange _ _ _ _ body, _, _, _] => body
  | _ => []

/-- Combined existence, memory preservation, register preservation, and read-domain
agreement lemma for `MeanReduction.sourceKernel`'s reduction loop. -/
private theorem mean_reduction_loop_exec
    (X Mean : RegionName) (M N BLOCK_M BLOCK_N pid_m : Nat) (hBN : 0 < BLOCK_N) :
    ∀ (cur : Nat) (s1 s2 : BlockState) (acc : Tile .real [BLOCK_M, BLOCK_N]),
      let xPtr : Tile .ptr [BLOCK_M, 1] := ⟨fun i => (X, (pid_m * BLOCK_M + i.1.val) * N)⟩
      let meanPtr : Tile .ptr [BLOCK_M, 1] := ⟨fun i => (Mean, pid_m * BLOCK_M + i.1.val)⟩
      let rowMask : Tile .bool [BLOCK_M, 1] := ⟨fun i => decide (pid_m * BLOCK_M + i.1.val < M)⟩
      s1.regs .ptr [BLOCK_M, 1] "X" = some xPtr →
      s1.regs .ptr [BLOCK_M, 1] "Mean" = some meanPtr →
      s1.regs .bool [BLOCK_M, 1] "row_mask" = some rowMask →
      s1.regs .real [BLOCK_M, BLOCK_N] "_mean" = some acc →
      s2.regs .ptr [BLOCK_M, 1] "X" = some xPtr →
      s2.regs .ptr [BLOCK_M, 1] "Mean" = some meanPtr →
      s2.regs .bool [BLOCK_M, 1] "row_mask" = some rowMask →
      s2.regs .real [BLOCK_M, BLOCK_N] "_mean" = some acc →
      (∀ r o, meanRead X M N BLOCK_M pid_m (r, o) → s1.mem r o = s2.mem r o) →
      ∃ (s1' s2' : BlockState) (acc' : Tile .real [BLOCK_M, BLOCK_N]),
        stepForRangeAux "off" cur N BLOCK_N (meanLoopBody N BLOCK_M BLOCK_N) s1 = some s1' ∧
        stepForRangeAux "off" cur N BLOCK_N (meanLoopBody N BLOCK_M BLOCK_N) s2 = some s2' ∧
        s1'.mem = s1.mem ∧ s2'.mem = s2.mem ∧
        s1'.regs .ptr [BLOCK_M, 1] "Mean" = some meanPtr ∧
        s1'.regs .bool [BLOCK_M, 1] "row_mask" = some rowMask ∧
        s1'.regs .real [BLOCK_M, BLOCK_N] "_mean" = some acc' ∧
        s2'.regs .ptr [BLOCK_M, 1] "Mean" = some meanPtr ∧
        s2'.regs .bool [BLOCK_M, 1] "row_mask" = some rowMask ∧
        s2'.regs .real [BLOCK_M, BLOCK_N] "_mean" = some acc' := by
  intro cur
  induction hrem : N - cur using Nat.strong_induction_on generalizing cur with
  | _ d ih =>
    intro s1 s2 acc xPtr meanPtr rowMask
      h1X h1M h1R h1A h2X h2M h2R h2A hAgree
    have hBNne : BLOCK_N ≠ 0 := Nat.ne_of_gt hBN
    by_cases hlt : cur < N
    · rw [stepForRangeAux.step_lt hBNne hlt, stepForRangeAux.step_lt hBNne hlt]
      have hStepOne : ∀ (st : BlockState),
          st.regs .ptr [BLOCK_M, 1] "X" = some xPtr →
          st.regs .ptr [BLOCK_M, 1] "Mean" = some meanPtr →
          st.regs .bool [BLOCK_M, 1] "row_mask" = some rowMask →
          st.regs .real [BLOCK_M, BLOCK_N] "_mean" = some acc →
          ∃ st',
            stepStmts (meanLoopBody N BLOCK_M BLOCK_N) (st.setReg "off" .nat [] (Tile.scalar cur)) = some st' ∧
            st'.mem = st.mem ∧
            st'.regs .ptr [BLOCK_M, 1] "X" = some xPtr ∧
            st'.regs .ptr [BLOCK_M, 1] "Mean" = some meanPtr ∧
            st'.regs .bool [BLOCK_M, 1] "row_mask" = some rowMask ∧
            st'.regs .real [BLOCK_M, BLOCK_N] "_mean" =
              some (Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame acc
                ⟨fun i =>
                  if (decide (pid_m * BLOCK_M + i.1.val < M) && decide (cur + i.2.1.val < N)) = Bool.true then
                    some (st.readMem X ((pid_m * BLOCK_M + i.1.val) * N + (cur + i.2.1.val)))
                  else some 0⟩) := by
        intro st hX hM hR hA
        dsimp only [meanLoopBody, MeanReduction.sourceKernel, ComputeKernel.toAlgKernel,
          ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
          Except.bind, bind]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hR]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp, hX]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hA]; rfl)]
        simp only [stepStmts.nil]
        refine ⟨_, rfl, rfl, by simp [hX], by simp [hM], by simp [hR], ?_⟩
        simp only [BlockState.setReg_same, Option.some.injEq]
        congr 1; apply tile_ext; intro i
        dsimp only [xPtr, rowMask]
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        change (if pid_m * BLOCK_M + i.1.val < M ∧ cur + i.2.1.val < N then
            some (st.readMem X ((pid_m * BLOCK_M + i.1.val) * N + (cur + i.2.1.val)))
          else some (0.0 : ℝ)) =
          if pid_m * BLOCK_M + i.1.val < M ∧ cur + i.2.1.val < N then
            some (st.readMem X ((pid_m * BLOCK_M + i.1.val) * N + (cur + i.2.1.val)))
          else some (0 : ℝ)
        norm_num
      obtain ⟨s1b, h1b, h1bMem, h1bX, h1bM, h1bR, h1bA⟩ := hStepOne s1 h1X h1M h1R h1A
      obtain ⟨s2b, h2b, h2bMem, h2bX, h2bM, h2bR, h2bA⟩ := hStepOne s2 h2X h2M h2R h2A
      have hAccEq :
          (Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame acc
            ⟨fun i : TileIndex [BLOCK_M, BLOCK_N] =>
              if (decide (pid_m * BLOCK_M + i.1.val < M) && decide (cur + i.2.1.val < N)) = Bool.true then
                some (s1.readMem X ((pid_m * BLOCK_M + i.1.val) * N + (cur + i.2.1.val)))
              else some 0⟩) =
          (Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame acc
            ⟨fun i : TileIndex [BLOCK_M, BLOCK_N] =>
              if (decide (pid_m * BLOCK_M + i.1.val < M) && decide (cur + i.2.1.val < N)) = Bool.true then
                some (s2.readMem X ((pid_m * BLOCK_M + i.1.val) * N + (cur + i.2.1.val)))
              else some 0⟩) := by
        congr 1; congr 1; funext i
        by_cases hact : pid_m * BLOCK_M + i.1.val < M ∧ cur + i.2.1.val < N
        · simp only [hact.1, hact.2, decide_true, Bool.and_self, ↓reduceIte]
          congr 1
          exact BlockState.readMem_congr
            (hAgree X _ ⟨rfl, i.1.val, cur + i.2.1.val, i.1.isLt, hact.1, hact.2, rfl⟩)
        · have hbf : (decide (pid_m * BLOCK_M + i.1.val < M) && decide (cur + i.2.1.val < N)) = Bool.false := by
            by_cases hm : pid_m * BLOCK_M + i.1.val < M
            · have hn : ¬ (cur + i.2.1.val < N) := fun hn => hact ⟨hm, hn⟩
              simp [hm, hn]
            · simp [hm]
          simp [hbf]
      rw [hAccEq] at h1bA
      rw [h1b, h2b]
      simp only [Option.bind_some]
      have hAgreeB : ∀ r o, meanRead X M N BLOCK_M pid_m (r, o) → s1b.mem r o = s2b.mem r o := by
        intro r o h; rw [h1bMem, h2bMem]; exact hAgree r o h
      obtain ⟨s1', s2', acc', hs1', hs2', hm1', hm2', h1M', h1R', h1A', h2M', h2R', h2A'⟩ :=
        ih (N - (cur + BLOCK_N)) (by omega) (cur + BLOCK_N) rfl s1b s2b _
          h1bX h1bM h1bR h1bA h2bX h2bM h2bR h2bA hAgreeB
      exact ⟨s1', s2', acc', hs1', hs2', hm1'.trans h1bMem, hm2'.trans h2bMem,
        h1M', h1R', h1A', h2M', h2R', h2A'⟩
    · have hge : N ≤ cur := Nat.le_of_not_lt hlt
      rw [stepForRangeAux.step_ge hBNne hge, stepForRangeAux.step_ge hBNne hge]
      exact ⟨s1, s2, acc, rfl, rfl, rfl, rfl, h1M, h1R, h1A, h2M, h2R, h2A⟩

/-- Single-program structural theorem for `MeanReduction.sourceKernel`. -/
private theorem mean_reduction_program (X Mean : RegionName) (M N BLOCK_M BLOCK_N : Nat)
    (hBN : 0 < BLOCK_N) (s : BlockState) :
    ProgramStructural
      (MeanReduction.sourceKernel X Mean M N BLOCK_M BLOCK_N).toAlgKernel
      (meanOwn Mean M BLOCK_M (s.pids 0))
      (meanRead X M N BLOCK_M (s.pids 0))
      s := by
  let k := (MeanReduction.sourceKernel X Mean M N BLOCK_M BLOCK_N).toAlgKernel
  have hPair : ∀ (st1 st2 : BlockState),
      st1.pids 0 = s.pids 0 → st2.pids 0 = s.pids 0 →
      (∀ r o, meanRead X M N BLOCK_M (s.pids 0) (r, o) → st1.mem r o = st2.mem r o) →
      ∃ (outVal : Tile .real [BLOCK_M, 1]) (sMid1 sMid2 : BlockState),
        exec k st1 = some ((TileShape.allIndices [BLOCK_M, 1]).foldl
          (fun acc i =>
            if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
              acc.writeMemTyped .real Mean (s.pids 0 * BLOCK_M + i.1.val) (outVal.data i)
            else acc) sMid1) ∧
        exec k st2 = some ((TileShape.allIndices [BLOCK_M, 1]).foldl
          (fun acc i =>
            if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
              acc.writeMemTyped .real Mean (s.pids 0 * BLOCK_M + i.1.val) (outVal.data i)
            else acc) sMid2) ∧
        sMid1.mem = st1.mem ∧ sMid2.mem = st2.mem := by
    intro st1 st2 hp1 hp2 hAgree
    have hPre : ∀ (st : BlockState), st.pids 0 = s.pids 0 →
        ∃ s4,
          stepStmts (k.body.take 5) st = some s4 ∧
          s4.mem = st.mem ∧
          s4.regs .ptr [BLOCK_M, 1] "X" = some ⟨fun i => (X, (s.pids 0 * BLOCK_M + i.1.val) * N)⟩ ∧
          s4.regs .ptr [BLOCK_M, 1] "Mean" = some ⟨fun i => (Mean, s.pids 0 * BLOCK_M + i.1.val)⟩ ∧
          s4.regs .bool [BLOCK_M, 1] "row_mask" = some ⟨fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M)⟩ ∧
          s4.regs .real [BLOCK_M, BLOCK_N] "_mean" = some ⟨fun _ => some 0⟩ := by
      intro st hp
      dsimp only [k, MeanReduction.sourceKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind, List.take]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      simp only [stepStmts.nil]
      refine ⟨_, rfl, rfl, ?_, ?_, ?_, ?_⟩
      · simp only [BlockState.setReg,
          show ("X" : RegName) ≠ "_mean" by decide, show ("X" : RegName) ≠ "row_mask" by decide,
          show ("X" : RegName) ≠ "Mean" by decide, ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i
        simp [hp, Tile.ptrAdd, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.nat]; rfl
      · simp only [BlockState.setReg,
          show ("Mean" : RegName) ≠ "_mean" by decide, show ("Mean" : RegName) ≠ "row_mask" by decide,
          ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i
        simp [hp, Tile.ptrAdd, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.nat]; rfl
      · simp only [BlockState.setReg,
          show ("row_mask" : RegName) ≠ "_mean" by decide, ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i
        simp [hp, Tile.cop, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.nat, ComparableDType.nat]; rfl
      · simp only [BlockState.setReg_same]
    obtain ⟨s4_1, hPre1, hMem41, hX1, hM1, hR1, hA1⟩ := hPre st1 hp1
    obtain ⟨s4_2, hPre2, hMem42, hX2, hM2, hR2, hA2⟩ := hPre st2 hp2
    have hAgree4 : ∀ r o, meanRead X M N BLOCK_M (s.pids 0) (r, o) → s4_1.mem r o = s4_2.mem r o := by
      intro r o h; rw [hMem41, hMem42]; exact hAgree r o h
    obtain ⟨s5_1, s5_2, acc', hL1, hL2, hMem51, hMem52, h5M1, h5R1, h5A1, h5M2, h5R2, h5A2⟩ :=
      mean_reduction_loop_exec X Mean M N BLOCK_M BLOCK_N (s.pids 0) hBN 0 s4_1 s4_2 _
        hX1 hM1 hR1 hA1 hX2 hM2 hR2 hA2 hAgree4
    let mean1 : Tile .real [BLOCK_M] :=
      Tile.bop NumericDType.real.div Broadcast.scalarR (Tile.reduceSum 1 Bool.false acc') (Tile.scalar (some (N : ℝ)))
    let outVal : Tile .real [BLOCK_M, 1] := Tile.expandDim 1 mean1
    have hPost : ∀ (st s4 s5 : BlockState),
        stepStmts (k.body.take 5) st = some s4 →
        stepForRangeAux "off" 0 N BLOCK_N (meanLoopBody N BLOCK_M BLOCK_N) s4 = some s5 →
        s4.mem = st.mem → s5.mem = s4.mem →
        s5.regs .ptr [BLOCK_M, 1] "Mean" = some ⟨fun i => (Mean, s.pids 0 * BLOCK_M + i.1.val)⟩ →
        s5.regs .bool [BLOCK_M, 1] "row_mask" = some ⟨fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M)⟩ →
        s5.regs .real [BLOCK_M, BLOCK_N] "_mean" = some acc' →
        ∃ sMid,
          exec k st = some ((TileShape.allIndices [BLOCK_M, 1]).foldl
            (fun acc i =>
              if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
                acc.writeMemTyped .real Mean (s.pids 0 * BLOCK_M + i.1.val) (outVal.data i)
              else acc) sMid) ∧
          sMid.mem = st.mem := by
      intro st s4 s5 hP hL hm4 hm5 h5M h5R h5A
      have hSplit : k.body = k.body.take 5 ++ k.body.drop 5 := (List.take_append_drop 5 k.body).symm
      dsimp only [exec]
      rw [hSplit, stepStmts.append_some hP]
      have hDrop : k.body.drop 5 =
          (.forRange "off" 0 N BLOCK_N (meanLoopBody N BLOCK_M BLOCK_N)) :: k.body.drop 6 := rfl
      rw [hDrop, stepStmts.cons_some (by simp only [stepForRangeAux.forRange_unfold]; exact hL)]
      dsimp only [k, MeanReduction.sourceKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
        Except.bind, bind, List.drop]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_div]; simp; erw [evalOp_reduceSum]; simp [h5A]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_expandDim]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt, h5M, h5R]; rfl)]
      simp only [stepStmts.nil]
      apply Exists.intro
      refine ⟨?_, ?_⟩
      · congr 1
        refine foldl_congr rfl fun acc i _ => ?_
        simp only [decide_eq_true_eq]
        rfl
      · exact hm5.trans hm4
    obtain ⟨sMid1, hEx1, hMid1⟩ := hPost st1 s4_1 s5_1 hPre1 hL1 hMem41 hMem51 h5M1 h5R1 h5A1
    obtain ⟨sMid2, hEx2, hMid2⟩ := hPost st2 s4_2 s5_2 hPre2 hL2 hMem42 hMem52 h5M2 h5R2 h5A2
    exact ⟨outVal, sMid1, sMid2, hEx1, hEx2, hMid1, hMid2⟩
  obtain ⟨outVal, sMid, _, hExec, _, hMem, _⟩ := hPair s s rfl rfl (fun _ _ _ => rfl)
  refine ⟨_, hExec, ?_, ?_⟩
  · intro r o hnot
    have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
      (P := meanOwn Mean M BLOCK_M (s.pids 0))
      .real (fun _ => Mean)
      (fun i : TileIndex [BLOCK_M, 1] => s.pids 0 * BLOCK_M + i.1.val)
      (fun i => outVal.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
      (TileShape.allIndices [BLOCK_M, 1]) sMid
      (fun i _ hact => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hact, rfl⟩)
    rw [← hMem]
    exact hw r o hnot
  · intro m hAgree
    obtain ⟨outVal', sMid', sMid2, hExec', hExec2, _, _⟩ := hPair { s with mem := m } s rfl rfl hAgree
    refine ⟨_, hExec', fun r o hOwn => ?_⟩
    rcases hOwn with ⟨hr, im, himB, hmM, rfl⟩
    subst hr
    have hEq2 : (TileShape.allIndices [BLOCK_M, 1]).foldl
        (fun acc i =>
          if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
            acc.writeMemTyped .real r (s.pids 0 * BLOCK_M + i.1.val) (outVal'.data i)
          else acc) sMid2 =
        (TileShape.allIndices [BLOCK_M, 1]).foldl
        (fun acc i =>
          if decide (s.pids 0 * BLOCK_M + i.1.val < M) then
            acc.writeMemTyped .real r (s.pids 0 * BLOCK_M + i.1.val) (outVal.data i)
          else acc) sMid :=
      Option.some.inj (hExec2.symm.trans hExec)
    rw [← hEq2]
    exact foldl_writeMemTyped_hit_congr .real
      (fun _ => r) (fun i : TileIndex [BLOCK_M, 1] => s.pids 0 * BLOCK_M + i.1.val)
      (fun i => outVal'.data i) (fun i => decide (s.pids 0 * BLOCK_M + i.1.val < M))
      (TileShape.allIndices [BLOCK_M, 1]) sMid' sMid2 r _
      ⟨(⟨im, himB⟩, (⟨0, Nat.zero_lt_one⟩, PUnit.unit)), TileShape.mem_allIndices _ _, decide_eq_true hmM, rfl, rfl⟩

/-- Whole-grid structural theorem for `mean_reduction` (`MeanReduction.sourceKernel`). -/
theorem mean_reduction_structural (X Mean : RegionName) (M N BLOCK_M BLOCK_N grid_m : Nat)
    (hBN : 0 < BLOCK_N) (s : BlockState) :
    GridStructural
      (MeanReduction.sourceKernel X Mean M N BLOCK_M BLOCK_N).toAlgKernel
      ⟨[grid_m]⟩
      (fun idx => meanOwn Mean M BLOCK_M (idx.toPids 0))
      (fun idx => meanRead X M N BLOCK_M (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      mean_reduction_program X Mean M N BLOCK_M BLOCK_N hBN (st.withGridIndex idx)
  · rcases h₁ with ⟨_, im₁, him₁, _, ho₁⟩
    rcases h₂ with ⟨_, im₂, him₂, _, ho₂⟩
    have hBMpos : 0 < BLOCK_M := by omega
    have heq := ho₁.symm.trans ho₂
    have hdiv := congrArg (· / BLOCK_M) heq
    dsimp only at hdiv
    rw [Nat.mul_comm _ BLOCK_M, Nat.mul_comm _ BLOCK_M, Nat.mul_add_div hBMpos, Nat.mul_add_div hBMpos,
        Nat.div_eq_of_lt him₁, Nat.div_eq_of_lt him₂, Nat.add_zero, Nat.add_zero] at hdiv
    exact hne (grid1_ext hdiv)

end MeanReductionRow

/-! ### Row 10: `softmax_optimize` (`SoftmaxOptimize.sourceKernel`) -/

section SoftmaxOptimizeRow
open VeriTile.Bench.Repairs

/-- `SoftmaxOptimize.sourceKernel` lowers cleanly via `ComputeKernel.toAlgorithm?`. -/
theorem softmax_optimize_toAlgorithm_ok (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) :
    (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgorithm? =
      .ok (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel := by
  simp [SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- Output footprint owned by program `pid_m` in `SoftmaxOptimize.sourceKernel`:
columns `0 ≤ col < N` of row `pid_m` in `output_ptr`. -/
def softmaxOptOwn (output_ptr : RegionName) (N pid_m : Nat) : WriteFootprint :=
  fun a => a.1 = output_ptr ∧ ∃ col, col < N ∧ a.2 = pid_m * N + col

/-- Input read domain of program `pid_m` in `SoftmaxOptimize.sourceKernel`:
columns `0 ≤ col < N` of row `pid_m` in `input_ptr`. -/
def softmaxOptRead (input_ptr : RegionName) (N pid_m : Nat) : WriteFootprint :=
  fun a => a.1 = input_ptr ∧ ∃ col, col < N ∧ a.2 = pid_m * N + col

/-- Exact `prev_multiple = cdiv(N, TILE_N) * TILE_N - TILE_N` integer value. -/
private def softmaxOptPrevMult (N TILE_N : Nat) : Int :=
  (((N + TILE_N - 1) / TILE_N : Nat) : Int) * (TILE_N : Int) - (TILE_N : Int)

private theorem softmaxOptPrevMult_nonneg {N TILE_N : Nat} (hN : 0 < N) (hT : 0 < TILE_N) :
    0 ≤ softmaxOptPrevMult N TILE_N := by
  unfold softmaxOptPrevMult
  have hq : 1 ≤ (N + TILE_N - 1) / TILE_N := by
    rw [Nat.le_div_iff_mul_le hT]; omega
  have hmul : TILE_N ≤ ((N + TILE_N - 1) / TILE_N) * TILE_N := by
    calc TILE_N = 1 * TILE_N := (Nat.one_mul _).symm
      _ ≤ ((N + TILE_N - 1) / TILE_N) * TILE_N := Nat.mul_le_mul_right _ hq
  have hmulI : (TILE_N : Int) ≤ (((N + TILE_N - 1) / TILE_N : Nat) : Int) * (TILE_N : Int) := by
    rw [← Int.natCast_mul]; exact Int.ofNat_le.mpr hmul
  omega

private theorem softmaxOptPrevMult_lt {N TILE_N : Nat} (hT : 0 < TILE_N) :
    softmaxOptPrevMult N TILE_N < (N : Int) := by
  unfold softmaxOptPrevMult
  have hle : ((N + TILE_N - 1) / TILE_N) * TILE_N ≤ N + TILE_N - 1 :=
    Nat.div_mul_le_self (N + TILE_N - 1) TILE_N
  have hleI : (((N + TILE_N - 1) / TILE_N : Nat) : Int) * (TILE_N : Int) ≤ ((N + TILE_N - 1 : Nat) : Int) := by
    rw [← Int.natCast_mul]; exact Int.ofNat_le.mpr hle
  omega

private theorem softmaxOptPrevMult_dvd (N TILE_N : Nat) :
    (TILE_N : Int) ∣ softmaxOptPrevMult N TILE_N := by
  unfold softmaxOptPrevMult
  exact ⟨(((N + TILE_N - 1) / TILE_N : Nat) : Int) - 1, by ring⟩

private theorem softmaxOpt_cdiv_eq {N TILE_N : Nat} (hT : 0 < TILE_N) :
    ((N : Int) + ((TILE_N : Int) - 1)) / (TILE_N : Int) = (((N + TILE_N - 1) / TILE_N : Nat) : Int) := by
  have hnum : (N : Int) + ((TILE_N : Int) - 1) = ((N + TILE_N - 1 : Nat) : Int) := by omega
  rw [hnum, ← Int.natCast_ediv]

private abbrev softmaxOptLoop1Body (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) : List Stmt :=
  match (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel.body.drop 7 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private abbrev softmaxOptLoop2Body (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) : List Stmt :=
  match (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel.body.drop 8 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private abbrev softmaxOptLoop3Body (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) : List Stmt :=
  match (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel.body.drop 16 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private abbrev softmaxOptLoop4Body (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) : List Stmt :=
  match (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel.body.drop 17 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private theorem int_add_lt_of_dvd {cur stop : Int} {T : Nat}
    (hcur : (T : Int) ∣ cur) (hstop : (T : Int) ∣ stop) (hlt : cur < stop) :
    cur + (T : Int) ≤ stop := by
  rcases hcur with ⟨a, rfl⟩
  rcases hstop with ⟨b, rfl⟩
  have hTpos : (0 : Int) < (T : Int) := by
    by_contra h
    have h0 : (T : Int) = 0 := by omega
    rw [h0] at hlt; simp at hlt
  have hab : a < b := by nlinarith
  nlinarith

/-- Loop 1 (`0..prev_multiple` step `TILE_N`, unmasked loads) preserves memory,
preserves `pid_m`/`prev_multiple`, and produces identical `(m, z)` when memories
agree on `softmaxOptRead`. -/
private theorem softmaxOpt_loop1_exec
    (output_ptr input_ptr : RegionName) (M N TILE_N pid_m : Nat)
    (hN : 0 < N) (hT : 0 < TILE_N) :
    ∀ (cur : Int) (s1 s2 : BlockState) (m0 z0 : Tile .real [TILE_N]),
      0 ≤ cur → (TILE_N : Int) ∣ cur →
      s1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s1.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
      s1.regs .real [TILE_N] "m" = some m0 →
      s1.regs .real [TILE_N] "z" = some z0 →
      s2.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s2.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
      s2.regs .real [TILE_N] "m" = some m0 →
      s2.regs .real [TILE_N] "z" = some z0 →
      (∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1.mem r o = s2.mem r o) →
      ∃ (s1' s2' : BlockState) (m' z' : Tile .real [TILE_N]),
        stepForRangeIntAux "start_n" cur (softmaxOptPrevMult N TILE_N) TILE_N
          (softmaxOptLoop1Body output_ptr input_ptr M N TILE_N) s1 = some s1' ∧
        stepForRangeIntAux "start_n" cur (softmaxOptPrevMult N TILE_N) TILE_N
          (softmaxOptLoop1Body output_ptr input_ptr M N TILE_N) s2 = some s2' ∧
        s1'.mem = s1.mem ∧ s2'.mem = s2.mem ∧
        s1'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
        s1'.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) ∧
        s1'.regs .real [TILE_N] "m" = some m' ∧
        s1'.regs .real [TILE_N] "z" = some z' ∧
        s2'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
        s2'.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) ∧
        s2'.regs .real [TILE_N] "m" = some m' ∧
        s2'.regs .real [TILE_N] "z" = some z' := by
  intro cur
  induction hrem : (softmaxOptPrevMult N TILE_N - cur).toNat using Nat.strong_induction_on generalizing cur with
  | _ d ih =>
    intro s1 s2 m0 z0 hcur0 hcurDvd h1p h1pm h1m h1z h2p h2pm h2m h2z hAgree
    have hTne : TILE_N ≠ 0 := Nat.ne_of_gt hT
    by_cases hlt : cur < softmaxOptPrevMult N TILE_N
    · rw [stepForRangeIntAux.step_lt hTne hlt, stepForRangeIntAux.step_lt hTne hlt]
      have hRun : ∀ (u : BlockState),
          u.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          u.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
          u.regs .real [TILE_N] "m" = some m0 →
          u.regs .real [TILE_N] "z" = some z0 →
          ∃ u',
            stepStmts (softmaxOptLoop1Body output_ptr input_ptr M N TILE_N)
              (u.setReg "start_n" .int [] (Tile.scalar cur)) = some u' ∧
            u'.mem = u.mem ∧
            u'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
            u'.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) ∧
            u'.regs .real [TILE_N] "m" =
              some (Tile.bop (fun x y => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot x) (FloatDType.real.toWithBot y)))
                Broadcast.nil.consSame m0
                ⟨fun i => some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩) ∧
            u'.regs .real [TILE_N] "z" =
              some (let inpU : Tile .real [TILE_N] := ⟨fun i => some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩
                let newM := Tile.bop (fun x y => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot x) (FloatDType.real.toWithBot y)))
                  Broadcast.nil.consSame m0 inpU
                let oldM := Tile.select (Tile.cop ComparableDType.real.eq Broadcast.scalarR newM (Tile.scalar none)) z0
                  (Tile.bop NumericDType.real.mul Broadcast.nil.consSame
                    (Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.nil.consSame m0 newM)) z0)
                let newMass := Tile.select (Tile.cop ComparableDType.real.eq Broadcast.scalarR inpU (Tile.scalar none))
                  ⟨fun _ => some 0.0⟩
                  (Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.nil.consSame inpU newM))
                Tile.bop NumericDType.real.add Broadcast.nil.consSame oldM newMass) := by
        intro u hup hupm hum huz
        dsimp only [softmaxOptLoop1Body, SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.drop]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hup]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        generalize hsLoad : (BlockState.setReg _ "inp" .real [TILE_N] _) = sLoad
        have hL_inp : sLoad.regs .real [TILE_N] "inp" =
            some ⟨fun i => some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ := by
          rw [← hsLoad]; simp only [BlockState.setReg_same, Option.some.injEq]
          apply tile_ext; intro i
          change some (u.readMem input_ptr (Int.toNat ((pid_m : Int) * (N : Int) + (cur + (i.1.val : Int))))) =
            some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))
          have hEq : (pid_m : Int) * (N : Int) + (cur + (i.1.val : Int)) =
              ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int) := by
            have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
            rw [hcurEq]; push_cast; omega
          rw [hEq, Int.toNat_natCast]
        have hL_m : sLoad.regs .real [TILE_N] "m" = some m0 := by
          rw [← hsLoad]; simp [BlockState.setReg, hum]
        have hL_z : sLoad.regs .real [TILE_N] "z" = some z0 := by
          rw [← hsLoad]; simp [BlockState.setReg, huz]
        have hL_p : sLoad.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by
          rw [← hsLoad]; simp [BlockState.setReg, hup]
        have hL_pm : sLoad.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) := by
          rw [← hsLoad]; simp [BlockState.setReg, hupm]
        have hL_mem : sLoad.mem = u.mem := by rw [← hsLoad]; rfl
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_maximumFloat]; simp [hL_m, hL_inp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_m, hL_z]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_inp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        simp only [stepStmts.nil]
        exact ⟨_, rfl, hL_mem, by simp [BlockState.setReg, hL_p], by simp [BlockState.setReg, hL_pm],
          by simp [BlockState.setReg], by simp [BlockState.setReg]⟩
      obtain ⟨s1b, h1b, h1bMem, h1bP, h1bPm, h1bM, h1bZ⟩ := hRun s1 h1p h1pm h1m h1z
      obtain ⟨s2b, h2b, h2bMem, h2bP, h2bPm, h2bM, h2bZ⟩ := hRun s2 h2p h2pm h2m h2z
      have hColBound : cur + (TILE_N : Int) ≤ softmaxOptPrevMult N TILE_N :=
        int_add_lt_of_dvd hcurDvd (softmaxOptPrevMult_dvd N TILE_N) hlt
      have hPmLt : softmaxOptPrevMult N TILE_N < (N : Int) := softmaxOptPrevMult_lt hT
      have hInpEq :
          (⟨fun i : TileIndex [TILE_N] => some (s2.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ : Tile .real [TILE_N]) =
          ⟨fun i => some (s1.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ := by
        apply tile_ext; intro i
        have hiLt : cur.toNat + i.1.val < N := by omega
        exact congrArg some (BlockState.readMem_congr (hAgree input_ptr _ ⟨rfl, cur.toNat + i.1.val, hiLt, rfl⟩)).symm
      erw [hInpEq] at h2bM h2bZ
      rw [h1b, h2b]; simp only [Option.bind_some]
      have hAgreeB : ∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1b.mem r o = s2b.mem r o := by
        intro r o h; rw [h1bMem, h2bMem]; exact hAgree r o h
      have hDvdNext : (TILE_N : Int) ∣ cur + (TILE_N : Int) := by
        rcases hcurDvd with ⟨k, rfl⟩; exact ⟨k + 1, by ring⟩
      obtain ⟨s1', s2', m', z', hs1', hs2', hm1', hm2', h1p', h1pm', h1m', h1z', h2p', h2pm', h2m', h2z'⟩ :=
        ih (softmaxOptPrevMult N TILE_N - (cur + TILE_N)).toNat (by omega) (cur + TILE_N) rfl
          s1b s2b _ _ (by omega) hDvdNext h1bP h1bPm h1bM h1bZ h2bP h2bPm h2bM h2bZ hAgreeB
      exact ⟨s1', s2', m', z', hs1', hs2', hm1'.trans h1bMem, hm2'.trans h2bMem,
        h1p', h1pm', h1m', h1z', h2p', h2pm', h2m', h2z'⟩
    · have hge : softmaxOptPrevMult N TILE_N ≤ cur := by omega
      rw [stepForRangeIntAux.step_ge hTne hge, stepForRangeIntAux.step_ge hTne hge]
      exact ⟨s1, s2, m0, z0, rfl, rfl, rfl, rfl, h1p, h1pm, h1m, h1z, h2p, h2pm, h2m, h2z⟩

/-- Loop 2 (`prev_multiple..N` step `TILE_N`, masked loads `n_offsets < N`) preserves memory,
preserves `pid_m`, and produces identical `(m, z)` when memories agree on `softmaxOptRead`. -/
private theorem softmaxOpt_loop2_exec
    (output_ptr input_ptr : RegionName) (M N TILE_N pid_m : Nat)
    (hT : 0 < TILE_N) :
    ∀ (cur : Int) (s1 s2 : BlockState) (m0 z0 : Tile .real [TILE_N]),
      0 ≤ cur →
      s1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s1.regs .real [TILE_N] "m" = some m0 →
      s1.regs .real [TILE_N] "z" = some z0 →
      s2.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s2.regs .real [TILE_N] "m" = some m0 →
      s2.regs .real [TILE_N] "z" = some z0 →
      (∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1.mem r o = s2.mem r o) →
      ∃ (s1' s2' : BlockState) (m' z' : Tile .real [TILE_N]),
        stepForRangeIntAux "start_n" cur (N : Int) TILE_N
          (softmaxOptLoop2Body output_ptr input_ptr M N TILE_N) s1 = some s1' ∧
        stepForRangeIntAux "start_n" cur (N : Int) TILE_N
          (softmaxOptLoop2Body output_ptr input_ptr M N TILE_N) s2 = some s2' ∧
        s1'.mem = s1.mem ∧ s2'.mem = s2.mem ∧
        s1'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
        s1'.regs .real [TILE_N] "m" = some m' ∧
        s1'.regs .real [TILE_N] "z" = some z' ∧
        s2'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
        s2'.regs .real [TILE_N] "m" = some m' ∧
        s2'.regs .real [TILE_N] "z" = some z' := by
  intro cur
  induction hrem : ((N : Int) - cur).toNat using Nat.strong_induction_on generalizing cur with
  | _ d ih =>
    intro s1 s2 m0 z0 hcur0 h1p h1m h1z h2p h2m h2z hAgree
    have hTne : TILE_N ≠ 0 := Nat.ne_of_gt hT
    by_cases hlt : cur < (N : Int)
    · rw [stepForRangeIntAux.step_lt hTne hlt, stepForRangeIntAux.step_lt hTne hlt]
      have hRun : ∀ (u : BlockState),
          u.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          u.regs .real [TILE_N] "m" = some m0 →
          u.regs .real [TILE_N] "z" = some z0 →
          ∃ u',
            stepStmts (softmaxOptLoop2Body output_ptr input_ptr M N TILE_N)
              (u.setReg "start_n" .int [] (Tile.scalar cur)) = some u' ∧
            u'.mem = u.mem ∧
            u'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
            u'.regs .real [TILE_N] "m" =
              some (let inpU : Tile .real [TILE_N] := ⟨fun i =>
                  if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩
                Tile.bop (fun x y => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot x) (FloatDType.real.toWithBot y)))
                  Broadcast.nil.consSame m0 inpU) ∧
            u'.regs .real [TILE_N] "z" =
              some (let inpU : Tile .real [TILE_N] := ⟨fun i =>
                  if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩
                let newM := Tile.bop (fun x y => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot x) (FloatDType.real.toWithBot y)))
                  Broadcast.nil.consSame m0 inpU
                let oldM := Tile.select (Tile.cop ComparableDType.real.eq Broadcast.scalarR newM (Tile.scalar none)) z0
                  (Tile.bop NumericDType.real.mul Broadcast.nil.consSame
                    (Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.nil.consSame m0 newM)) z0)
                let newMass := Tile.select (Tile.cop ComparableDType.real.eq Broadcast.scalarR inpU (Tile.scalar none))
                  ⟨fun _ => some 0.0⟩
                  (Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.nil.consSame inpU newM))
                Tile.bop NumericDType.real.add Broadcast.nil.consSame oldM newMass) := by
        intro u hup hum huz
        dsimp only [softmaxOptLoop2Body, SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.drop]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hup]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        generalize hsLoad : (BlockState.setReg _ "inp" .real [TILE_N] _) = sLoad
        have hL_inp : sLoad.regs .real [TILE_N] "inp" =
            some ⟨fun i =>
              if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩ := by
          rw [← hsLoad]; simp only [BlockState.setReg_same, Option.some.injEq]
          apply tile_ext; intro i
          change (if cur + (i.1.val : Int) < (N : Int) then
              some (u.readMem input_ptr (Int.toNat ((pid_m : Int) * (N : Int) + (cur + (i.1.val : Int)))))
            else none) =
            if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none
          have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
          have hsum : cur + (i.1.val : Int) = ((cur.toNat + i.1.val : Nat) : Int) := by rw [hcurEq]; push_cast; omega
          have hoff : Int.toNat ((pid_m : Int) * (N : Int) + (cur + (i.1.val : Int))) = pid_m * N + (cur.toNat + i.1.val) := by
            rw [hsum, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
          rw [hoff, hsum]
          by_cases hact : cur.toNat + i.1.val < N
          · have hI : ((cur.toNat + i.1.val : Nat) : Int) < (N : Int) := by omega
            simp only [hact, hI, ↓reduceIte]
          · have hI : ¬ (((cur.toNat + i.1.val : Nat) : Int) < (N : Int)) := by omega
            simp only [hact, hI, ↓reduceIte]
        have hL_m : sLoad.regs .real [TILE_N] "m" = some m0 := by rw [← hsLoad]; simp [BlockState.setReg, hum]
        have hL_z : sLoad.regs .real [TILE_N] "z" = some z0 := by rw [← hsLoad]; simp [BlockState.setReg, huz]
        have hL_p : sLoad.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [← hsLoad]; simp [BlockState.setReg, hup]
        have hL_mem : sLoad.mem = u.mem := by rw [← hsLoad]; rfl
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_maximumFloat]; simp [hL_m, hL_inp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_m, hL_z]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_inp]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        simp only [stepStmts.nil]
        exact ⟨_, rfl, hL_mem, by simp [BlockState.setReg, hL_p], by simp [BlockState.setReg], by simp [BlockState.setReg]⟩
      obtain ⟨s1b, h1b, h1bMem, h1bP, h1bM, h1bZ⟩ := hRun s1 h1p h1m h1z
      obtain ⟨s2b, h2b, h2bMem, h2bP, h2bM, h2bZ⟩ := hRun s2 h2p h2m h2z
      have hInpEq :
          (⟨fun i : TileIndex [TILE_N] =>
            if cur.toNat + i.1.val < N then some (s2.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩ : Tile .real [TILE_N]) =
          ⟨fun i =>
            if cur.toNat + i.1.val < N then some (s1.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩ := by
        apply tile_ext; intro i
        by_cases hact : cur.toNat + i.1.val < N
        · simp only [hact, ↓reduceIte]; congr 1
          exact (BlockState.readMem_congr (hAgree input_ptr _ ⟨rfl, cur.toNat + i.1.val, hact, rfl⟩)).symm
        · simp [hact]
      erw [hInpEq] at h2bM h2bZ
      rw [h1b, h2b]; simp only [Option.bind_some]
      have hAgreeB : ∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1b.mem r o = s2b.mem r o := by
        intro r o h; rw [h1bMem, h2bMem]; exact hAgree r o h
      obtain ⟨s1', s2', m', z', hs1', hs2', hm1', hm2', h1p', h1m', h1z', h2p', h2m', h2z'⟩ :=
        ih ((N : Int) - (cur + TILE_N)).toNat (by omega) (cur + TILE_N) rfl
          s1b s2b _ _ (by omega) h1bP h1bM h1bZ h2bP h2bM h2bZ hAgreeB
      exact ⟨s1', s2', m', z', hs1', hs2', hm1'.trans h1bMem, hm2'.trans h2bMem,
        h1p', h1m', h1z', h2p', h2m', h2z'⟩
    · have hge : (N : Int) ≤ cur := by omega
      rw [stepForRangeIntAux.step_ge hTne hge, stepForRangeIntAux.step_ge hTne hge]
      exact ⟨s1, s2, m0, z0, rfl, rfl, rfl, rfl, h1p, h1m, h1z, h2p, h2m, h2z⟩

/-- Loop 3 (`0..prev_multiple` step `TILE_N`, unmasked stores) writes strictly inside
`softmaxOptOwn`, preserves `input_ptr` reads (via `hNe : input_ptr ≠ output_ptr`),
preserves `pid_m`/`prev_multiple`/`m`/`z`, and makes both runs agree on columns `[0, prev_multiple)`. -/
private theorem softmaxOpt_loop3_exec
    (output_ptr input_ptr : RegionName) (M N TILE_N pid_m : Nat)
    (hN : 0 < N) (hT : 0 < TILE_N) (hNe : input_ptr ≠ output_ptr) :
    ∀ (cur : Int) (s1 s2 : BlockState) (mVal zVal : Tile .real []),
      0 ≤ cur → (TILE_N : Int) ∣ cur →
      s1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s1.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
      s1.regs .real [] "m" = some mVal →
      s1.regs .real [] "z" = some zVal →
      s2.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s2.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
      s2.regs .real [] "m" = some mVal →
      s2.regs .real [] "z" = some zVal →
      (∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1.mem r o = s2.mem r o) →
      (∀ col, col < min (softmaxOptPrevMult N TILE_N).toNat cur.toNat →
        s1.mem output_ptr (pid_m * N + col) = s2.mem output_ptr (pid_m * N + col)) →
      ∃ (s1' s2' : BlockState),
        stepForRangeIntAux "start_n" cur (softmaxOptPrevMult N TILE_N) TILE_N
          (softmaxOptLoop3Body output_ptr input_ptr M N TILE_N) s1 = some s1' ∧
        stepForRangeIntAux "start_n" cur (softmaxOptPrevMult N TILE_N) TILE_N
          (softmaxOptLoop3Body output_ptr input_ptr M N TILE_N) s2 = some s2' ∧
        (∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s1'.mem r o = s1.mem r o) ∧
        (∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s2'.mem r o = s2.mem r o) ∧
        s1'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
        s1'.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) ∧
        s1'.regs .real [] "m" = some mVal ∧
        s1'.regs .real [] "z" = some zVal ∧
        s2'.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
        s2'.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) ∧
        s2'.regs .real [] "m" = some mVal ∧
        s2'.regs .real [] "z" = some zVal ∧
        (∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1'.mem r o = s2'.mem r o) ∧
        (∀ col, col < (softmaxOptPrevMult N TILE_N).toNat →
          s1'.mem output_ptr (pid_m * N + col) = s2'.mem output_ptr (pid_m * N + col)) := by
  intro cur
  induction hrem : (softmaxOptPrevMult N TILE_N - cur).toNat using Nat.strong_induction_on generalizing cur with
  | _ d ih =>
    intro s1 s2 mVal zVal hcur0 hcurDvd h1p h1pm h1m h1z h2p h2pm h2m h2z hAgree hOutAgree
    have hTne : TILE_N ≠ 0 := Nat.ne_of_gt hT
    have hPmNonneg : 0 ≤ softmaxOptPrevMult N TILE_N := softmaxOptPrevMult_nonneg hN hT
    by_cases hlt : cur < softmaxOptPrevMult N TILE_N
    · rw [stepForRangeIntAux.step_lt hTne hlt, stepForRangeIntAux.step_lt hTne hlt]
      have hColBound : cur + (TILE_N : Int) ≤ softmaxOptPrevMult N TILE_N :=
        int_add_lt_of_dvd hcurDvd (softmaxOptPrevMult_dvd N TILE_N) hlt
      have hPmLt : softmaxOptPrevMult N TILE_N < (N : Int) := softmaxOptPrevMult_lt hT
      have hRun : ∀ (u : BlockState),
          u.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          u.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
          u.regs .real [] "m" = some mVal →
          u.regs .real [] "z" = some zVal →
          let outTile : Tile .real [TILE_N] :=
            Tile.bop NumericDType.real.div Broadcast.scalarR
              (Tile.uop WithBot.realExp
                (Tile.bop NumericDType.real.sub Broadcast.scalarR
                  ⟨fun i => some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ mVal))
              zVal
          ∃ uMid,
            stepStmts (softmaxOptLoop3Body output_ptr input_ptr M N TILE_N)
              (u.setReg "start_n" .int [] (Tile.scalar cur)) =
                some ((TileShape.allIndices [TILE_N]).foldl
                  (fun acc i => acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outTile.data i))
                  uMid) ∧
            uMid.mem = u.mem ∧
            uMid.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
            uMid.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) ∧
            uMid.regs .real [] "m" = some mVal ∧
            uMid.regs .real [] "z" = some zVal := by
        intro u hup hupm hum huz
        dsimp only [softmaxOptLoop3Body, SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.drop]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hup]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        generalize hsLoad : (BlockState.setReg _ "inp" .real [TILE_N] _) = sLoad
        have hL_inp : sLoad.regs .real [TILE_N] "inp" =
            some ⟨fun i => some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ := by
          rw [← hsLoad]; simp only [BlockState.setReg_same, Option.some.injEq]
          apply tile_ext; intro i
          change some (u.readMem input_ptr (Int.toNat ((pid_m : Int) * (N : Int) + (cur + (i.1.val : Int))))) =
            some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))
          have hEq : (pid_m : Int) * (N : Int) + (cur + (i.1.val : Int)) =
              ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int) := by
            have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
            rw [hcurEq]; push_cast; omega
          rw [hEq, Int.toNat_natCast]
        have hL_off : sLoad.regs .int [TILE_N] "offset" =
            some ⟨fun i => ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int)⟩ := by
          rw [← hsLoad]
          simp only [BlockState.setReg, show ("offset" : RegName) ≠ "inp" by decide,
            show ("offset" : RegName) ≠ "input_ptrs" by decide, ↓reduceIte, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i
          change (pid_m : Int) * (N : Int) + (cur + (i.1.val : Int)) = ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int)
          have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
          rw [hcurEq]; push_cast; omega
        have hL_m : sLoad.regs .real [] "m" = some mVal := by rw [← hsLoad]; simp [BlockState.setReg, hum]
        have hL_z : sLoad.regs .real [] "z" = some zVal := by rw [← hsLoad]; simp [BlockState.setReg, huz]
        have hL_p : sLoad.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [← hsLoad]; simp [BlockState.setReg, hup]
        have hL_pm : sLoad.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) := by
          rw [← hsLoad]; simp [BlockState.setReg, hupm]
        have hL_mem : sLoad.mem = u.mem := by rw [← hsLoad]; rfl
        rw [stepStmts.cons_some (by simp [stepStmt, hL_inp, hL_m]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_z]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_off]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_castFloat_real]; simp; rfl)]
        simp only [stepStmts.nil]
        apply Exists.intro
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · congr 1
          refine foldl_congr rfl fun acc i _ => ?_
          have hOff : Int.toNat ((pid_m : Int) * (N : Int) + (max cur 0 + (i.1.val : Int))) =
              pid_m * N + (cur.toNat + i.1.val) := by
            have hEq : (pid_m : Int) * (N : Int) + (max cur 0 + (i.1.val : Int)) =
                ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int) := by
              push_cast; omega
            rw [hEq, Int.toNat_natCast]
          rw [hOff]; rfl
        · exact hL_mem
        · simp [BlockState.setReg, hL_p]
        · simp [BlockState.setReg, hL_pm]
        · simp [BlockState.setReg, hL_m]
        · simp [BlockState.setReg, hL_z]
      have hFoldRegs : ∀ (l : List (TileIndex [TILE_N])) (st0 : BlockState)
          (v : TileIndex [TILE_N] → TileCarrier .real),
          (l.foldl (fun acc i => acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (v i)) st0).regs =
            st0.regs := by
        intro l; induction l with
        | nil => intro _ _; rfl
        | cons hd tl ihL => intro st0 v; rw [List.foldl_cons, ihL]; rfl
      obtain ⟨s1m, h1b, h1mMem, h1mP, h1mPm, h1mM, h1mZ⟩ := hRun s1 h1p h1pm h1m h1z
      obtain ⟨s2m, h2b, h2mMem, h2mP, h2mPm, h2mM, h2mZ⟩ := hRun s2 h2p h2pm h2m h2z
      have hInpTileEq :
          (⟨fun i : TileIndex [TILE_N] => some (s2.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ : Tile .real [TILE_N]) =
          ⟨fun i => some (s1.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ := by
        apply tile_ext; intro i
        have hiLt : cur.toNat + i.1.val < N := by omega
        exact congrArg some (BlockState.readMem_congr (hAgree input_ptr _ ⟨rfl, cur.toNat + i.1.val, hiLt, rfl⟩)).symm
      erw [hInpTileEq] at h2b
      set outT : Tile .real [TILE_N] :=
        Tile.bop NumericDType.real.div Broadcast.scalarR
          (Tile.uop WithBot.realExp
            (Tile.bop NumericDType.real.sub Broadcast.scalarR
              ⟨fun i => some (s1.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val)))⟩ mVal))
          zVal
      let s1b := (TileShape.allIndices [TILE_N]).foldl
        (fun acc i => acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outT.data i)) s1m
      let s2b := (TileShape.allIndices [TILE_N]).foldl
        (fun acc i => acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outT.data i)) s2m
      have hWW1 : ∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s1b.mem r o = s1.mem r o := by
        intro r o hnot
        have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
          (P := softmaxOptOwn output_ptr N pid_m) .real (fun _ => output_ptr)
          (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
          (fun i => outT.data i) (fun _ => Bool.true) (TileShape.allIndices [TILE_N]) s1m
          (fun i _ _ => ⟨rfl, cur.toNat + i.1.val, by omega, rfl⟩)
        rw [← h1mMem]; exact (hw r o hnot).symm
      have hWW2 : ∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s2b.mem r o = s2.mem r o := by
        intro r o hnot
        have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
          (P := softmaxOptOwn output_ptr N pid_m) .real (fun _ => output_ptr)
          (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
          (fun i => outT.data i) (fun _ => Bool.true) (TileShape.allIndices [TILE_N]) s2m
          (fun i _ _ => ⟨rfl, cur.toNat + i.1.val, by omega, rfl⟩)
        rw [← h2mMem]; exact (hw r o hnot).symm
      have hAgreeB : ∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1b.mem r o = s2b.mem r o := by
        intro r o hRd
        have hr : r = input_ptr := hRd.1
        have hnot : ¬ softmaxOptOwn output_ptr N pid_m (r, o) := fun h => hNe (hr.symm.trans h.1)
        rw [hWW1 r o hnot, hWW2 r o hnot]
        exact hAgree r o hRd
      have hOutAgreeB : ∀ col, col < min (softmaxOptPrevMult N TILE_N).toNat (cur + TILE_N).toNat →
          s1b.mem output_ptr (pid_m * N + col) = s2b.mem output_ptr (pid_m * N + col) := by
        intro col hcol
        by_cases hprev : col < cur.toNat
        · have hnotHit : ∀ (st0 : BlockState),
              ((TileShape.allIndices [TILE_N]).foldl
                (fun acc i => acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outT.data i)) st0).mem
                  output_ptr (pid_m * N + col) = st0.mem output_ptr (pid_m * N + col) := by
            intro st0
            have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
              (P := fun a => a.1 = output_ptr ∧ pid_m * N + cur.toNat ≤ a.2)
              .real (fun _ => output_ptr) (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
              (fun i => outT.data i) (fun _ => Bool.true) (TileShape.allIndices [TILE_N]) st0
              (fun i _ _ => ⟨rfl, Nat.add_le_add_left (Nat.le_add_right _ _) _⟩)
            exact (hw output_ptr (pid_m * N + col) (fun ⟨_, hge⟩ => by omega)).symm
          change s1b.mem output_ptr (pid_m * N + col) = s2b.mem output_ptr (pid_m * N + col)
          rw [hnotHit s1m, hnotHit s2m, h1mMem, h2mMem]
          exact hOutAgree col (by omega)
        · have hiLt : col - cur.toNat < TILE_N := by omega
          have hsub : cur.toNat + (col - cur.toNat) = col := by omega
          have hHit := foldl_writeMemTyped_hit_congr .real (fun _ => output_ptr)
            (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
            (fun i => outT.data i) (fun _ => Bool.true) (TileShape.allIndices [TILE_N]) s1m s2m
            output_ptr (pid_m * N + col)
            ⟨(⟨col - cur.toNat, hiLt⟩, PUnit.unit), TileShape.mem_allIndices _ _, rfl, rfl, by dsimp only; rw [hsub]⟩
          simpa only [↓reduceIte] using hHit
      have h1bP : s1b.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [hFoldRegs]; exact h1mP
      have h1bPm : s1b.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) := by rw [hFoldRegs]; exact h1mPm
      have h1bM : s1b.regs .real [] "m" = some mVal := by rw [hFoldRegs]; exact h1mM
      have h1bZ : s1b.regs .real [] "z" = some zVal := by rw [hFoldRegs]; exact h1mZ
      have h2bP : s2b.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [hFoldRegs]; exact h2mP
      have h2bPm : s2b.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) := by rw [hFoldRegs]; exact h2mPm
      have h2bM : s2b.regs .real [] "m" = some mVal := by rw [hFoldRegs]; exact h2mM
      have h2bZ : s2b.regs .real [] "z" = some zVal := by rw [hFoldRegs]; exact h2mZ
      rw [h1b, h2b]; simp only [Option.bind_some]
      have hDvdNext : (TILE_N : Int) ∣ cur + (TILE_N : Int) := by
        rcases hcurDvd with ⟨k, rfl⟩; exact ⟨k + 1, by ring⟩
      obtain ⟨s1', s2', hs1', hs2', hWW1', hWW2', h1p', h1pm', h1m', h1z', h2p', h2pm', h2m', h2z', hAg', hOAg'⟩ :=
        ih (softmaxOptPrevMult N TILE_N - (cur + TILE_N)).toNat (by omega) (cur + TILE_N) rfl
          s1b s2b mVal zVal (by omega) hDvdNext h1bP h1bPm h1bM h1bZ h2bP h2bPm h2bM h2bZ hAgreeB hOutAgreeB
      exact ⟨s1', s2', hs1', hs2',
        fun r o h => (hWW1' r o h).trans (hWW1 r o h),
        fun r o h => (hWW2' r o h).trans (hWW2 r o h),
        h1p', h1pm', h1m', h1z', h2p', h2pm', h2m', h2z', hAg', hOAg'⟩
    · have hge : softmaxOptPrevMult N TILE_N ≤ cur := by omega
      rw [stepForRangeIntAux.step_ge hTne hge, stepForRangeIntAux.step_ge hTne hge]
      refine ⟨s1, s2, rfl, rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        h1p, h1pm, h1m, h1z, h2p, h2pm, h2m, h2z, hAgree, fun col hcol => hOutAgree col (by omega)⟩

/-- Loop 4 (`prev_multiple..N` step `TILE_N`, masked stores `n_offsets < N`) writes strictly inside
`softmaxOptOwn`, preserves `input_ptr` reads (via `hNe : input_ptr ≠ output_ptr`),
and makes both runs agree on all owned output columns `[0, N)`. -/
private theorem softmaxOpt_loop4_exec
    (output_ptr input_ptr : RegionName) (M N TILE_N pid_m : Nat)
    (hT : 0 < TILE_N) (hNe : input_ptr ≠ output_ptr) :
    ∀ (cur : Int) (s1 s2 : BlockState) (mVal zVal : Tile .real []),
      0 ≤ cur →
      s1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s1.regs .real [] "m" = some mVal →
      s1.regs .real [] "z" = some zVal →
      s2.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
      s2.regs .real [] "m" = some mVal →
      s2.regs .real [] "z" = some zVal →
      (∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1.mem r o = s2.mem r o) →
      (∀ col, col < min N cur.toNat →
        s1.mem output_ptr (pid_m * N + col) = s2.mem output_ptr (pid_m * N + col)) →
      ∃ (s1' s2' : BlockState),
        stepForRangeIntAux "start_n" cur (N : Int) TILE_N
          (softmaxOptLoop4Body output_ptr input_ptr M N TILE_N) s1 = some s1' ∧
        stepForRangeIntAux "start_n" cur (N : Int) TILE_N
          (softmaxOptLoop4Body output_ptr input_ptr M N TILE_N) s2 = some s2' ∧
        (∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s1'.mem r o = s1.mem r o) ∧
        (∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s2'.mem r o = s2.mem r o) ∧
        (∀ col, col < N →
          s1'.mem output_ptr (pid_m * N + col) = s2'.mem output_ptr (pid_m * N + col)) := by
  intro cur
  induction hrem : ((N : Int) - cur).toNat using Nat.strong_induction_on generalizing cur with
  | _ d ih =>
    intro s1 s2 mVal zVal hcur0 h1p h1m h1z h2p h2m h2z hAgree hOutAgree
    have hTne : TILE_N ≠ 0 := Nat.ne_of_gt hT
    by_cases hlt : cur < (N : Int)
    · rw [stepForRangeIntAux.step_lt hTne hlt, stepForRangeIntAux.step_lt hTne hlt]
      have hRun : ∀ (u : BlockState),
          u.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          u.regs .real [] "m" = some mVal →
          u.regs .real [] "z" = some zVal →
          let outTile : Tile .real [TILE_N] :=
            Tile.bop NumericDType.real.div Broadcast.scalarR
              (Tile.uop WithBot.realExp
                (Tile.bop NumericDType.real.sub Broadcast.scalarR
                  ⟨fun i => if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩
                  mVal))
              zVal
          ∃ uMid,
            stepStmts (softmaxOptLoop4Body output_ptr input_ptr M N TILE_N)
              (u.setReg "start_n" .int [] (Tile.scalar cur)) =
                some ((TileShape.allIndices [TILE_N]).foldl
                  (fun acc i =>
                    if decide (cur.toNat + i.1.val < N) then
                      acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outTile.data i)
                    else acc)
                  uMid) ∧
            uMid.mem = u.mem ∧
            uMid.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
            uMid.regs .real [] "m" = some mVal ∧
            uMid.regs .real [] "z" = some zVal := by
        intro u hup hum huz
        dsimp only [softmaxOptLoop4Body, SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
          ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.drop]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hup]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        generalize hsLoad : (BlockState.setReg _ "inp" .real [TILE_N] _) = sLoad
        have hL_inp : sLoad.regs .real [TILE_N] "inp" =
            some ⟨fun i =>
              if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩ := by
          rw [← hsLoad]; simp only [BlockState.setReg_same, Option.some.injEq]
          apply tile_ext; intro i
          change (if cur + (i.1.val : Int) < (N : Int) then
              some (u.readMem input_ptr (Int.toNat ((pid_m : Int) * (N : Int) + (cur + (i.1.val : Int)))))
            else none) =
            if cur.toNat + i.1.val < N then some (u.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none
          have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
          have hsum : cur + (i.1.val : Int) = ((cur.toNat + i.1.val : Nat) : Int) := by rw [hcurEq]; push_cast; omega
          have hoff : Int.toNat ((pid_m : Int) * (N : Int) + (cur + (i.1.val : Int))) = pid_m * N + (cur.toNat + i.1.val) := by
            rw [hsum, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
          rw [hoff, hsum]
          by_cases hact : cur.toNat + i.1.val < N
          · have hI : ((cur.toNat + i.1.val : Nat) : Int) < (N : Int) := by omega
            simp only [hact, hI, ↓reduceIte]
          · have hI : ¬ (((cur.toNat + i.1.val : Nat) : Int) < (N : Int)) := by omega
            simp only [hact, hI, ↓reduceIte]
        have hL_off : sLoad.regs .int [TILE_N] "offset" =
            some ⟨fun i => ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int)⟩ := by
          rw [← hsLoad]
          simp only [BlockState.setReg, show ("offset" : RegName) ≠ "inp" by decide,
            show ("offset" : RegName) ≠ "mask" by decide,
            show ("offset" : RegName) ≠ "input_ptrs" by decide, ↓reduceIte, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i
          change (pid_m : Int) * (N : Int) + (cur + (i.1.val : Int)) = ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int)
          have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
          rw [hcurEq]; push_cast; omega
        have hL_mask : sLoad.regs .bool [TILE_N] "mask" =
            some ⟨fun i => decide (cur.toNat + i.1.val < N)⟩ := by
          rw [← hsLoad]
          simp only [BlockState.setReg, show ("mask" : RegName) ≠ "inp" by decide,
            ↓reduceIte, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i
          change decide (cur + (i.1.val : Int) < (N : Int)) = decide (cur.toNat + i.1.val < N)
          have hcurEq : cur = (cur.toNat : Int) := (Int.toNat_of_nonneg hcur0).symm
          have hsum : cur + (i.1.val : Int) = ((cur.toNat + i.1.val : Nat) : Int) := by rw [hcurEq]; push_cast; omega
          rw [hsum]
          by_cases hact : cur.toNat + i.1.val < N
          · have hI : ((cur.toNat + i.1.val : Nat) : Int) < (N : Int) := by omega
            simp only [hact, hI, decide_true]
          · have hI : ¬ (((cur.toNat + i.1.val : Nat) : Int) < (N : Int)) := by omega
            simp only [hact, hI, decide_false]
        have hL_m : sLoad.regs .real [] "m" = some mVal := by rw [← hsLoad]; simp [BlockState.setReg, hum]
        have hL_z : sLoad.regs .real [] "z" = some zVal := by rw [← hsLoad]; simp [BlockState.setReg, huz]
        have hL_p : sLoad.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [← hsLoad]; simp [BlockState.setReg, hup]
        have hL_mem : sLoad.mem = u.mem := by rw [← hsLoad]; rfl
        rw [stepStmts.cons_some (by simp [stepStmt, hL_inp, hL_m]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_z]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_off]; rfl)]
        rw [stepStmts.cons_some (by simp [stepStmt, hL_mask]; erw [evalOp_castFloat_real]; simp; rfl)]
        simp only [stepStmts.nil]
        apply Exists.intro
        refine ⟨?_, ?_, ?_, ?_, ?_⟩
        · congr 1
          refine foldl_congr rfl fun acc i _ => ?_
          simp only [decide_eq_true_eq]
          have hOff : Int.toNat ((pid_m : Int) * (N : Int) + (max cur 0 + (i.1.val : Int))) =
              pid_m * N + (cur.toNat + i.1.val) := by
            have hEq : (pid_m : Int) * (N : Int) + (max cur 0 + (i.1.val : Int)) =
                ((pid_m * N + (cur.toNat + i.1.val) : Nat) : Int) := by
              push_cast; omega
            rw [hEq, Int.toNat_natCast]
          rw [hOff]; rfl
        · exact hL_mem
        · simp [BlockState.setReg, hL_p]
        · simp [BlockState.setReg, hL_m]
        · simp [BlockState.setReg, hL_z]
      have hFoldRegs : ∀ (l : List (TileIndex [TILE_N])) (st0 : BlockState)
          (v : TileIndex [TILE_N] → TileCarrier .real),
          (l.foldl (fun acc i =>
            if decide (cur.toNat + i.1.val < N) then
              acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (v i)
            else acc) st0).regs = st0.regs := by
        intro l; induction l with
        | nil => intro _ _; rfl
        | cons hd tl ihL =>
            intro st0 v; rw [List.foldl_cons, ihL]
            by_cases h : decide (cur.toNat + hd.1.val < N) = Bool.true
            · simp only [h, ↓reduceIte]; rfl
            · simp [h]
      obtain ⟨s1m, h1b, h1mMem, h1mP, h1mM, h1mZ⟩ := hRun s1 h1p h1m h1z
      obtain ⟨s2m, h2b, h2mMem, h2mP, h2mM, h2mZ⟩ := hRun s2 h2p h2m h2z
      have hInpTileEq :
          (⟨fun i : TileIndex [TILE_N] =>
            if cur.toNat + i.1.val < N then some (s2.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩ : Tile .real [TILE_N]) =
          ⟨fun i =>
            if cur.toNat + i.1.val < N then some (s1.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩ := by
        apply tile_ext; intro i
        by_cases hact : cur.toNat + i.1.val < N
        · simp only [hact, ↓reduceIte]; congr 1
          exact (BlockState.readMem_congr (hAgree input_ptr _ ⟨rfl, cur.toNat + i.1.val, hact, rfl⟩)).symm
        · simp [hact]
      erw [hInpTileEq] at h2b
      set outT : Tile .real [TILE_N] :=
        Tile.bop NumericDType.real.div Broadcast.scalarR
          (Tile.uop WithBot.realExp
            (Tile.bop NumericDType.real.sub Broadcast.scalarR
              ⟨fun i =>
                if cur.toNat + i.1.val < N then some (s1.readMem input_ptr (pid_m * N + (cur.toNat + i.1.val))) else none⟩
              mVal))
          zVal
      let s1b := (TileShape.allIndices [TILE_N]).foldl
        (fun acc i =>
          if decide (cur.toNat + i.1.val < N) then
            acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outT.data i)
          else acc) s1m
      let s2b := (TileShape.allIndices [TILE_N]).foldl
        (fun acc i =>
          if decide (cur.toNat + i.1.val < N) then
            acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outT.data i)
          else acc) s2m
      have hWW1 : ∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s1b.mem r o = s1.mem r o := by
        intro r o hnot
        have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
          (P := softmaxOptOwn output_ptr N pid_m) .real (fun _ => output_ptr)
          (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
          (fun i => outT.data i) (fun i => decide (cur.toNat + i.1.val < N))
          (TileShape.allIndices [TILE_N]) s1m
          (fun i _ hact => ⟨rfl, cur.toNat + i.1.val, of_decide_eq_true hact, rfl⟩)
        rw [← h1mMem]; exact (hw r o hnot).symm
      have hWW2 : ∀ r o, ¬ softmaxOptOwn output_ptr N pid_m (r, o) → s2b.mem r o = s2.mem r o := by
        intro r o hnot
        have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
          (P := softmaxOptOwn output_ptr N pid_m) .real (fun _ => output_ptr)
          (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
          (fun i => outT.data i) (fun i => decide (cur.toNat + i.1.val < N))
          (TileShape.allIndices [TILE_N]) s2m
          (fun i _ hact => ⟨rfl, cur.toNat + i.1.val, of_decide_eq_true hact, rfl⟩)
        rw [← h2mMem]; exact (hw r o hnot).symm
      have hAgreeB : ∀ r o, softmaxOptRead input_ptr N pid_m (r, o) → s1b.mem r o = s2b.mem r o := by
        intro r o hRd
        have hr : r = input_ptr := hRd.1
        have hnot : ¬ softmaxOptOwn output_ptr N pid_m (r, o) := fun h => hNe (hr.symm.trans h.1)
        rw [hWW1 r o hnot, hWW2 r o hnot]
        exact hAgree r o hRd
      have hOutAgreeB : ∀ col, col < min N (cur + TILE_N).toNat →
          s1b.mem output_ptr (pid_m * N + col) = s2b.mem output_ptr (pid_m * N + col) := by
        intro col hcol
        by_cases hprev : col < cur.toNat
        · have hnotHit : ∀ (st0 : BlockState),
              ((TileShape.allIndices [TILE_N]).foldl
                (fun acc i =>
                  if decide (cur.toNat + i.1.val < N) then
                    acc.writeMemTyped .real output_ptr (pid_m * N + (cur.toNat + i.1.val)) (outT.data i)
                  else acc) st0).mem output_ptr (pid_m * N + col) =
                st0.mem output_ptr (pid_m * N + col) := by
            intro st0
            have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
              (P := fun a => a.1 = output_ptr ∧ pid_m * N + cur.toNat ≤ a.2)
              .real (fun _ => output_ptr) (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
              (fun i => outT.data i) (fun i => decide (cur.toNat + i.1.val < N))
              (TileShape.allIndices [TILE_N]) st0 (fun i _ _ => ⟨rfl, Nat.add_le_add_left (Nat.le_add_right _ _) _⟩)
            exact (hw output_ptr (pid_m * N + col) (fun ⟨_, hge⟩ => by omega)).symm
          change s1b.mem output_ptr (pid_m * N + col) = s2b.mem output_ptr (pid_m * N + col)
          rw [hnotHit s1m, hnotHit s2m, h1mMem, h2mMem]
          exact hOutAgree col (by omega)
        · have hiLt : col - cur.toNat < TILE_N := by omega
          have hact : cur.toNat + (col - cur.toNat) < N := by omega
          have hsub : cur.toNat + (col - cur.toNat) = col := by omega
          exact foldl_writeMemTyped_hit_congr .real (fun _ => output_ptr)
            (fun i : TileIndex [TILE_N] => pid_m * N + (cur.toNat + i.1.val))
            (fun i => outT.data i) (fun i => decide (cur.toNat + i.1.val < N))
            (TileShape.allIndices [TILE_N]) s1m s2m output_ptr (pid_m * N + col)
            ⟨(⟨col - cur.toNat, hiLt⟩, PUnit.unit), TileShape.mem_allIndices _ _, decide_eq_true hact, rfl, by dsimp only; rw [hsub]⟩
      have h1bP : s1b.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [hFoldRegs]; exact h1mP
      have h1bM : s1b.regs .real [] "m" = some mVal := by rw [hFoldRegs]; exact h1mM
      have h1bZ : s1b.regs .real [] "z" = some zVal := by rw [hFoldRegs]; exact h1mZ
      have h2bP : s2b.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by rw [hFoldRegs]; exact h2mP
      have h2bM : s2b.regs .real [] "m" = some mVal := by rw [hFoldRegs]; exact h2mM
      have h2bZ : s2b.regs .real [] "z" = some zVal := by rw [hFoldRegs]; exact h2mZ
      rw [h1b, h2b]; simp only [Option.bind_some]
      obtain ⟨s1', s2', hs1', hs2', hWW1', hWW2', hOAg'⟩ :=
        ih ((N : Int) - (cur + TILE_N)).toNat (by omega) (cur + TILE_N) rfl
          s1b s2b mVal zVal (by omega) h1bP h1bM h1bZ h2bP h2bM h2bZ hAgreeB hOutAgreeB
      exact ⟨s1', s2', hs1', hs2',
        fun r o h => (hWW1' r o h).trans (hWW1 r o h),
        fun r o h => (hWW2' r o h).trans (hWW2 r o h),
        hOAg'⟩
    · have hge : (N : Int) ≤ cur := by omega
      rw [stepForRangeIntAux.step_ge hTne hge, stepForRangeIntAux.step_ge hTne hge]
      refine ⟨s1, s2, rfl, rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun col hcol => hOutAgree col (by omega)⟩

/-- Single-program structural theorem for `SoftmaxOptimize.sourceKernel`. -/
private theorem softmax_optimize_program (output_ptr input_ptr : RegionName) (M N TILE_N : Nat)
    (hN : 0 < N) (hT : 0 < TILE_N) (hNe : input_ptr ≠ output_ptr) (s : BlockState) :
    ProgramStructural
      (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel
      (softmaxOptOwn output_ptr N (s.pids 0))
      (softmaxOptRead input_ptr N (s.pids 0))
      s := by
  let k := (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel
  have hPair : ∀ (st1 st2 : BlockState),
      st1.pids 0 = s.pids 0 → st2.pids 0 = s.pids 0 →
      (∀ r o, softmaxOptRead input_ptr N (s.pids 0) (r, o) → st1.mem r o = st2.mem r o) →
      ∃ s1' s2',
        exec k st1 = some s1' ∧ exec k st2 = some s2' ∧
        (∀ r o, ¬ softmaxOptOwn output_ptr N (s.pids 0) (r, o) → s1'.mem r o = st1.mem r o) ∧
        (∀ r o, ¬ softmaxOptOwn output_ptr N (s.pids 0) (r, o) → s2'.mem r o = st2.mem r o) ∧
        (∀ r o, softmaxOptOwn output_ptr N (s.pids 0) (r, o) → s1'.mem r o = s2'.mem r o) := by
    intro st1 st2 hp1 hp2 hAgree
    have hTneI : (TILE_N : Int) ≠ 0 := by omega
    -- Preamble [0..6]: pid_m, m, z, prev_multiple
    have hPre : ∀ (st : BlockState), st.pids 0 = s.pids 0 →
        ∃ s6,
          stepStmts (k.body.take 7) st = some s6 ∧
          s6.mem = st.mem ∧
          s6.regs .int [] "pid_m" = some (Tile.scalar (s.pids 0 : Int)) ∧
          s6.regs .real [TILE_N] "m" = some ⟨fun _ => none⟩ ∧
          s6.regs .real [TILE_N] "z" = some ⟨fun _ => some 0⟩ ∧
          s6.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) := by
      intro st hp
      dsimp only [k, SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      have hTneN : TILE_N ≠ 0 := Nat.ne_of_gt hT
      rw [stepStmts.cons_some (by simp [stepStmt, Tile.cop, hTneN]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      simp only [stepStmts.nil]
      refine ⟨_, rfl, rfl, by simp [BlockState.setReg, hp], by simp [BlockState.setReg], by simp [BlockState.setReg], ?_⟩
      simp only [BlockState.setReg_same, Option.some.injEq]
      apply tile_ext; intro i; cases i
      dsimp only [Tile.scalar, Tile.bop, Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
        IntegerExpr.sameShape, Tile.scalar_data, NumericDType.add, NumericDType.sub, NumericDType.mul,
        ComparableDType.lt, IntegralDType.floorDiv, softmaxOptPrevMult]
      have hNonneg : ¬ ((N : Int) + ((TILE_N : Int) - 1) < 0) := by omega
      simp only [Int.add_zero, Int.zero_add, hNonneg, decide_false, Bool.false_eq_true, ↓reduceIte]
      rw [softmaxOpt_cdiv_eq hT]
    obtain ⟨s6_1, hP1, hM61, h1p, h1m, h1z, h1pm⟩ := hPre st1 hp1
    obtain ⟨s6_2, hP2, hM62, h2p, h2m, h2z, h2pm⟩ := hPre st2 hp2
    have hAg6 : ∀ r o, softmaxOptRead input_ptr N (s.pids 0) (r, o) → s6_1.mem r o = s6_2.mem r o := by
      intro r o h; rw [hM61, hM62]; exact hAgree r o h
    -- Loop 1 [7]: 0 .. prev_multiple
    obtain ⟨s7_1, s7_2, m7, z7, hL1_1, hL1_2, hM71, hM72, h7p1, h7pm1, h7m1, h7z1, h7p2, h7pm2, h7m2, h7z2⟩ :=
      softmaxOpt_loop1_exec output_ptr input_ptr M N TILE_N (s.pids 0) hN hT 0 s6_1 s6_2 _ _
        (le_refl 0) (dvd_zero _) h1p h1pm h1m h1z h2p h2pm h2m h2z hAg6
    have hAg7 : ∀ r o, softmaxOptRead input_ptr N (s.pids 0) (r, o) → s7_1.mem r o = s7_2.mem r o := by
      intro r o h; rw [hM71, hM72]; exact hAg6 r o h
    -- Loop 2 [8]: prev_multiple .. N
    obtain ⟨s8_1, s8_2, m8, z8, hL2_1, hL2_2, hM81, hM82, h8p1, h8m1, h8z1, h8p2, h8m2, h8z2⟩ :=
      softmaxOpt_loop2_exec output_ptr input_ptr M N TILE_N (s.pids 0) hT (softmaxOptPrevMult N TILE_N)
        s7_1 s7_2 m7 z7 (softmaxOptPrevMult_nonneg hN hT) h7p1 h7m1 h7z1 h7p2 h7m2 h7z2 hAg7
    -- Middle [9..15]: final_m, z, m, prev_multiple
    let finalM : Tile .real [] := opaqueMax1 hT m8
    let finalZ : Tile .real [] :=
      Tile.reduceSumDrop 0
        (Tile.bop NumericDType.real.mul Broadcast.nil.consSame
          (Tile.uop WithBot.realExp (Tile.bop NumericDType.real.sub Broadcast.scalarR m8 finalM)) z8)
    have hMid : ∀ (u : BlockState),
        u.regs .int [] "pid_m" = some (Tile.scalar (s.pids 0 : Int)) →
        u.regs .real [TILE_N] "m" = some m8 →
        u.regs .real [TILE_N] "z" = some z8 →
        ∃ u15,
          stepStmts ((k.body.drop 9).take 7) u = some u15 ∧
          u15.mem = u.mem ∧
          u15.regs .int [] "pid_m" = some (Tile.scalar (s.pids 0 : Int)) ∧
          u15.regs .real [] "m" = some finalM ∧
          u15.regs .real [] "z" = some finalZ ∧
          u15.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) := by
      intro u hup hum huz
      dsimp only [k, SoftmaxOptimize.sourceKernel, SoftmaxOptimize.previousMultipleSource,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.drop, List.take]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceMax]; simp [hum]; erw [reduceMaxDrop_eq_opaqueMax1 hT]; simp; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; erw [evalOp_reduceSum]; simp [hum, huz]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      have hTneN : TILE_N ≠ 0 := Nat.ne_of_gt hT
      rw [stepStmts.cons_some (by simp [stepStmt, Tile.cop, hTneN]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      simp only [stepStmts.nil]
      refine ⟨_, rfl, rfl, by simp [BlockState.setReg, hup], by simp [BlockState.setReg, finalM],
        by simp [BlockState.setReg, finalZ, finalM]; rfl, ?_⟩
      simp only [BlockState.setReg_same, Option.some.injEq]
      apply tile_ext; intro i; cases i
      dsimp only [Tile.scalar, Tile.bop, Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
        IntegerExpr.sameShape, Tile.scalar_data, NumericDType.add, NumericDType.sub, NumericDType.mul,
        ComparableDType.lt, IntegralDType.floorDiv, softmaxOptPrevMult]
      have hNonneg : ¬ ((N : Int) + ((TILE_N : Int) - 1) < 0) := by omega
      simp only [Int.add_zero, Int.zero_add, hNonneg, decide_false, Bool.false_eq_true, ↓reduceIte]
      rw [softmaxOpt_cdiv_eq hT]
    obtain ⟨s15_1, hMid1, hM151, h15p1, h15m1, h15z1, h15pm1⟩ := hMid s8_1 h8p1 h8m1 h8z1
    obtain ⟨s15_2, hMid2, hM152, h15p2, h15m2, h15z2, h15pm2⟩ := hMid s8_2 h8p2 h8m2 h8z2
    have hAg15 : ∀ r o, softmaxOptRead input_ptr N (s.pids 0) (r, o) → s15_1.mem r o = s15_2.mem r o := by
      intro r o h; rw [hM151, hM152, hM81, hM82]; exact hAg7 r o h
    -- Loop 3 [16]: 0 .. prev_multiple (unmasked stores)
    obtain ⟨s16_1, s16_2, hL3_1, hL3_2, hWW3_1, hWW3_2, h16p1, h16pm1, h16m1, h16z1, h16p2, h16pm2, h16m2, h16z2, hAg16, hOAg16⟩ :=
      softmaxOpt_loop3_exec output_ptr input_ptr M N TILE_N (s.pids 0) hN hT hNe 0 s15_1 s15_2 finalM finalZ
        (le_refl 0) (dvd_zero _) h15p1 h15pm1 h15m1 h15z1 h15p2 h15pm2 h15m2 h15z2 hAg15 (fun _ h => by omega)
    -- Loop 4 [17]: prev_multiple .. N (masked stores)
    have hOAg16' : ∀ col, col < min N (softmaxOptPrevMult N TILE_N).toNat →
        s16_1.mem output_ptr (s.pids 0 * N + col) = s16_2.mem output_ptr (s.pids 0 * N + col) :=
      fun col hcol => hOAg16 col (by omega)
    obtain ⟨s17_1, s17_2, hL4_1, hL4_2, hWW4_1, hWW4_2, hOAg17⟩ :=
      softmaxOpt_loop4_exec output_ptr input_ptr M N TILE_N (s.pids 0) hT hNe
        (softmaxOptPrevMult N TILE_N) s16_1 s16_2 finalM finalZ
        (softmaxOptPrevMult_nonneg hN hT) h16p1 h16m1 h16z1 h16p2 h16m2 h16z2 hAg16 hOAg16'
    -- Stitch [0..6] ++ [7] ++ [8] ++ [9..15] ++ [16] ++ [17] for any run
    have hStitch : ∀ (st s6 s7 s8 s15 s16 s17 : BlockState),
        stepStmts (k.body.take 7) st = some s6 →
        s6.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
        stepForRangeIntAux "start_n" 0 (softmaxOptPrevMult N TILE_N) TILE_N
          (softmaxOptLoop1Body output_ptr input_ptr M N TILE_N) s6 = some s7 →
        s7.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
        stepForRangeIntAux "start_n" (softmaxOptPrevMult N TILE_N) (N : Int) TILE_N
          (softmaxOptLoop2Body output_ptr input_ptr M N TILE_N) s7 = some s8 →
        stepStmts ((k.body.drop 9).take 7) s8 = some s15 →
        s15.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
        stepForRangeIntAux "start_n" 0 (softmaxOptPrevMult N TILE_N) TILE_N
          (softmaxOptLoop3Body output_ptr input_ptr M N TILE_N) s15 = some s16 →
        s16.regs .int [] "prev_multiple" = some (Tile.scalar (softmaxOptPrevMult N TILE_N)) →
        stepForRangeIntAux "start_n" (softmaxOptPrevMult N TILE_N) (N : Int) TILE_N
          (softmaxOptLoop4Body output_ptr input_ptr M N TILE_N) s16 = some s17 →
        exec k st = some s17 := by
      intro st s6 s7 s8 s15 s16 s17 hP h6pm hL1 h7pm hL2 hM h15pm hL3 h16pm hL4
      have hS1 : k.body = k.body.take 7 ++ k.body.drop 7 := (List.take_append_drop 7 k.body).symm
      change stepStmts k.body st = some s17
      rw [hS1, stepStmts.append_some hP]
      have hD7 : k.body.drop 7 =
          (.forRangeInt "start_n" (.constInt 0) (.ref .int [] "prev_multiple") (.constNat TILE_N)
            (softmaxOptLoop1Body output_ptr input_ptr M N TILE_N)) ::
          (.forRangeInt "start_n" (.ref .int [] "prev_multiple") (.constInt (N : Int)) (.constNat TILE_N)
            (softmaxOptLoop2Body output_ptr input_ptr M N TILE_N)) ::
          k.body.drop 9 := rfl
      rw [hD7]
      rw [stepStmts.cons_some (by simp only [stepForRangeIntAux.forRangeInt_unfold, evalOp_constInt_local, evalOp_constNat, evalOp_ref, h6pm]; exact hL1)]
      rw [stepStmts.cons_some (by simp only [stepForRangeIntAux.forRangeInt_unfold, evalOp_constInt_local, evalOp_constNat, evalOp_ref, h7pm]; exact hL2)]
      have hS2 : k.body.drop 9 = (k.body.drop 9).take 7 ++ (k.body.drop 9).drop 7 :=
        (List.take_append_drop 7 (k.body.drop 9)).symm
      rw [hS2, stepStmts.append_some hM]
      have hD16 : (k.body.drop 9).drop 7 =
          [ .forRangeInt "start_n" (.constInt 0) (.ref .int [] "prev_multiple") (.constNat TILE_N)
              (softmaxOptLoop3Body output_ptr input_ptr M N TILE_N),
            .forRangeInt "start_n" (.ref .int [] "prev_multiple") (.constInt (N : Int)) (.constNat TILE_N)
              (softmaxOptLoop4Body output_ptr input_ptr M N TILE_N) ] := rfl
      rw [hD16]
      rw [stepStmts.cons_some (by simp only [stepForRangeIntAux.forRangeInt_unfold, evalOp_constInt_local, evalOp_constNat, evalOp_ref, h15pm]; exact hL3)]
      rw [stepStmts.cons_some (by simp only [stepForRangeIntAux.forRangeInt_unfold, evalOp_constInt_local, evalOp_constNat, evalOp_ref, h16pm]; exact hL4)]
      simp only [stepStmts.nil]
    have hEx1 := hStitch st1 s6_1 s7_1 s8_1 s15_1 s16_1 s17_1 hP1 h1pm hL1_1 h7pm1 hL2_1 hMid1 h15pm1 hL3_1 h16pm1 hL4_1
    have hEx2 := hStitch st2 s6_2 s7_2 s8_2 s15_2 s16_2 s17_2 hP2 h2pm hL1_2 h7pm2 hL2_2 hMid2 h15pm2 hL3_2 h16pm2 hL4_2
    have hWW1 : ∀ r o, ¬ softmaxOptOwn output_ptr N (s.pids 0) (r, o) → s17_1.mem r o = st1.mem r o := by
      intro r o hnot
      rw [hWW4_1 r o hnot, hWW3_1 r o hnot, hM151, hM81, hM71, hM61]
    have hWW2 : ∀ r o, ¬ softmaxOptOwn output_ptr N (s.pids 0) (r, o) → s17_2.mem r o = st2.mem r o := by
      intro r o hnot
      rw [hWW4_2 r o hnot, hWW3_2 r o hnot, hM152, hM82, hM72, hM62]
    refine ⟨s17_1, s17_2, hEx1, hEx2, hWW1, hWW2, fun r o hOwn => ?_⟩
    rcases hOwn with ⟨rfl, col, hcol, rfl⟩
    exact hOAg17 col hcol
  obtain ⟨s', _, hExec, _, hWW, _, _⟩ := hPair s s rfl rfl (fun _ _ _ => rfl)
  refine ⟨s', hExec, fun r o hnot => (hWW r o hnot).symm, fun m hAgree => ?_⟩
  obtain ⟨s1', s2', hEx1, hEx2, _, _, hOut⟩ := hPair { s with mem := m } s rfl rfl hAgree
  have hs2Eq : s2' = s' := Option.some.inj (hEx2.symm.trans hExec)
  subst hs2Eq
  exact ⟨s1', hEx1, hOut⟩

/-- Whole-grid structural theorem for `softmax_optimize` (`SoftmaxOptimize.sourceKernel`). -/
theorem softmax_optimize_structural (output_ptr input_ptr : RegionName) (M N TILE_N grid_m : Nat)
    (hN : 0 < N) (hT : 0 < TILE_N) (hNe : input_ptr ≠ output_ptr) (s : BlockState) :
    GridStructural
      (SoftmaxOptimize.sourceKernel output_ptr input_ptr M N TILE_N).toAlgKernel
      ⟨[grid_m]⟩
      (fun idx => softmaxOptOwn output_ptr N (idx.toPids 0))
      (fun idx => softmaxOptRead input_ptr N (idx.toPids 0))
      s := by
  refine GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      softmax_optimize_program output_ptr input_ptr M N TILE_N hN hT hNe (st.withGridIndex idx)
  · rcases h₁ with ⟨_, col₁, hcol₁, ho₁⟩
    rcases h₂ with ⟨_, col₂, hcol₂, ho₂⟩
    have heq := ho₁.symm.trans ho₂
    have hdiv := congrArg (· / N) heq
    dsimp only at hdiv
    rw [Nat.mul_comm _ N, Nat.mul_comm _ N, Nat.mul_add_div hN, Nat.mul_add_div hN,
        Nat.div_eq_of_lt hcol₁, Nat.div_eq_of_lt hcol₂, Nat.add_zero, Nat.add_zero] at hdiv
    exact hne (grid1_ext hdiv)

end SoftmaxOptimizeRow

/-! ### Section 11: Concrete Structural Witnesses -/

section ConcreteWitnesses
open VeriTile.Bench.Repairs

/-- Concrete witness for `softmax_triton1` (`n_rows = 2`, `n_cols = 3`, `BLOCK_SIZE = 4`,
`row_stride = 4`, `col_stride = 1`): ordinary grid launch exists and an exterior cell
`("out", 9)` (row 2, col 1) as well as the input buffer `("inp", 0)` are preserved untouched. -/
theorem witness_softmax_triton1_launch_and_frame (s : BlockState) :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (SoftmaxTriton1.softmax_kernel "out" "inp" 0 0 4 1 4 1 3 4).toAlgKernel ⟨[2]⟩ s F) ∧
      F.mem "out" 9 = s.mem "out" 9 ∧
      F.mem "inp" 0 = s.mem "inp" 0 := by
  have hs := softmax_triton1_structural "out" "inp" 0 0 4 1 4 1 3 4 2 (by decide) (fun j _ hj => by omega) s
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨F, ⟨hLaunch⟩, ?_, ?_⟩
  · exact hs.frame F hLaunch "out" 9 (fun idx ⟨_, col, _, hcol, ho⟩ => by
      have hp : idx.toPids 0 < 2 := by
        simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (idx ⟨0, by decide⟩).isLt
      omega)
  · exact hs.frame F hLaunch "inp" 0 (fun _ ⟨hr, _⟩ => absurd hr (by decide))

/-- Concrete witness for cross-program row ownership disjointness in `softmax_triton1`:
program 0 and program 1 own disjoint `WriteFootprint`s on a 2-row grid. -/
theorem witness_softmax_triton1_row_ownership_disjoint (s : BlockState) :
    let idx0 : GridIndex ⟨[2]⟩ := fun ax => ⟨0, by cases ax with | mk v hv => cases v with | zero => simp [Grid.dim] | succ _ => simp [Grid.rank] at hv⟩
    let idx1 : GridIndex ⟨[2]⟩ := fun ax => ⟨1, by cases ax with | mk v hv => cases v with | zero => simp [Grid.dim] | succ _ => simp [Grid.rank] at hv⟩
    WriteFootprint.disjoint
      (stridedRowOwn "out" 0 4 1 3 4 (idx0.toPids 0))
      (stridedRowOwn "out" 0 4 1 3 4 (idx1.toPids 0)) := by
  intro idx0 idx1
  have hs := softmax_triton1_structural "out" "inp" 0 0 4 1 4 1 3 4 2 (by decide) (fun j _ hj => by omega) s
  exact hs.disjoint idx0 idx1 (fun h => by
    have h0 := congrFun h ⟨0, by decide⟩
    exact absurd (congrArg Fin.val h0) (by decide))

/-- Concrete witness for `mean_reduction` (`M = 3`, `N = 5`, `BLOCK_M = 2`, `BLOCK_N = 4`,
`grid_m = 2`): ordinary grid launch exists and out-of-bounds tail cell `("Mean", 3)` plus
input cell `("X", 2)` are preserved untouched. -/
theorem witness_mean_reduction_launch_and_frame (s : BlockState) :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (MeanReduction.sourceKernel "X" "Mean" 3 5 2 4).toAlgKernel ⟨[2]⟩ s F) ∧
      F.mem "Mean" 3 = s.mem "Mean" 3 ∧
      F.mem "X" 2 = s.mem "X" 2 := by
  have hs := mean_reduction_structural "X" "Mean" 3 5 2 4 2 (by decide) s
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨F, ⟨hLaunch⟩, ?_, ?_⟩
  · exact hs.frame F hLaunch "Mean" 3 (fun _ ⟨_, im, _, hmM, ho⟩ => by omega)
  · exact hs.frame F hLaunch "X" 2 (fun _ ⟨hr, _⟩ => absurd hr (by decide))

/-- Concrete witness for `softmax_optimize` (`M = 2`, `N = 6`, `TILE_N = 4`, `grid_m = 2`):
ordinary grid launch exists and exterior output cell `("out", 12)` plus input cell `("inp", 5)`
are preserved untouched. -/
theorem witness_softmax_optimize_launch_and_frame (s : BlockState) :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (SoftmaxOptimize.sourceKernel "out" "inp" 2 6 4).toAlgKernel ⟨[2]⟩ s F) ∧
      F.mem "out" 12 = s.mem "out" 12 ∧
      F.mem "inp" 5 = s.mem "inp" 5 := by
  have hs := softmax_optimize_structural "out" "inp" 2 6 4 2 (by decide) (by decide) (by decide) s
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨F, ⟨hLaunch⟩, ?_, ?_⟩
  · exact hs.frame F hLaunch "out" 12 (fun idx ⟨_, col, hcol, ho⟩ => by
      have hp : idx.toPids 0 < 2 := by
        simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (idx ⟨0, by decide⟩).isLt
      omega)
  · exact hs.frame F hLaunch "inp" 5 (fun _ ⟨hr, _⟩ => absurd hr (by decide))

end ConcreteWitnesses

/-! ### Section 12: Axiom and Trust-Assumption Audits -/

#axiomsClean softmax_triton1_toAlgorithm_ok
#axiomsClean softmax_triton1_structural
#axiomsClean softmax_triton2_toAlgorithm_ok
#axiomsClean softmax_triton2_structural
#axiomsClean softmax_triton2_guarded_reciprocal_refusal
#axiomsClean softmax_triton3_toAlgorithm_ok
#axiomsClean softmax_triton3_structural
#axiomsClean softmax_triton3_guarded_reciprocal_refusal
#axiomsClean triton_softmax_toAlgorithm_ok
#axiomsClean triton_softmax_structural
#axiomsClean ksoftmax_triton_toAlgorithm_ok
#axiomsClean ksoftmax_triton_structural
#axiomsClean log_softmax_toAlgorithm_ok
#axiomsClean log_softmax_structural
#axiomsClean logsumexp_fwd_toAlgorithm_refusal
#axiomsClean logsumexp_fwd_candidate_toAlgorithm_refusal
#axiomsClean logsumexp_fwd_grid_output_disjoint
#axiomsClean max_reduction_stage1_toAlgorithm_ok
#axiomsClean max_reduction_stage2_toAlgorithm_ok
#axiomsClean max_reduction_dim_toAlgorithm_ok
#axiomsClean max_reduction_stage1_structural
#axiomsClean max_reduction_stage2_structural
#axiomsClean max_reduction_dim_structural
#axiomsClean mean_reduction_toAlgorithm_ok
#axiomsClean mean_reduction_structural
#axiomsClean softmax_optimize_toAlgorithm_ok
#axiomsClean softmax_optimize_structural
#axiomsClean witness_softmax_triton1_launch_and_frame
#axiomsClean witness_softmax_triton1_row_ownership_disjoint
#axiomsClean witness_mean_reduction_launch_and_frame
#axiomsClean witness_softmax_optimize_launch_and_frame

/--
info: Trust assumptions used by softmax_triton1_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton1_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_triton1_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton1_structural

/--
info: Trust assumptions used by softmax_triton2_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton2_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_triton2_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton2_structural

/--
info: Trust assumptions used by softmax_triton2_guarded_reciprocal_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton2_guarded_reciprocal_refusal

/--
info: Trust assumptions used by softmax_triton3_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton3_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_triton3_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton3_structural

/--
info: Trust assumptions used by softmax_triton3_guarded_reciprocal_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_triton3_guarded_reciprocal_refusal

/--
info: Trust assumptions used by triton_softmax_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions triton_softmax_toAlgorithm_ok

/--
info: Trust assumptions used by triton_softmax_structural:
  none
-/
#guard_msgs in #print_trust_assumptions triton_softmax_structural

/--
info: Trust assumptions used by ksoftmax_triton_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions ksoftmax_triton_toAlgorithm_ok

/--
info: Trust assumptions used by ksoftmax_triton_structural:
  none
-/
#guard_msgs in #print_trust_assumptions ksoftmax_triton_structural

/--
info: Trust assumptions used by log_softmax_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions log_softmax_toAlgorithm_ok

/--
info: Trust assumptions used by log_softmax_structural:
  none
-/
#guard_msgs in #print_trust_assumptions log_softmax_structural

/--
info: Trust assumptions used by logsumexp_fwd_toAlgorithm_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions logsumexp_fwd_toAlgorithm_refusal

/--
info: Trust assumptions used by logsumexp_fwd_candidate_toAlgorithm_refusal:
  none
-/
#guard_msgs in #print_trust_assumptions logsumexp_fwd_candidate_toAlgorithm_refusal

/--
info: Trust assumptions used by logsumexp_fwd_grid_output_disjoint:
  none
-/
#guard_msgs in #print_trust_assumptions logsumexp_fwd_grid_output_disjoint

/--
info: Trust assumptions used by max_reduction_stage1_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions max_reduction_stage1_toAlgorithm_ok

/--
info: Trust assumptions used by max_reduction_stage2_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions max_reduction_stage2_toAlgorithm_ok

/--
info: Trust assumptions used by max_reduction_dim_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions max_reduction_dim_toAlgorithm_ok

/--
info: Trust assumptions used by max_reduction_stage1_structural:
  none
-/
#guard_msgs in #print_trust_assumptions max_reduction_stage1_structural

/--
info: Trust assumptions used by max_reduction_stage2_structural:
  none
-/
#guard_msgs in #print_trust_assumptions max_reduction_stage2_structural

/--
info: Trust assumptions used by max_reduction_dim_structural:
  none
-/
#guard_msgs in #print_trust_assumptions max_reduction_dim_structural

/--
info: Trust assumptions used by mean_reduction_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions mean_reduction_toAlgorithm_ok

/--
info: Trust assumptions used by mean_reduction_structural:
  none
-/
#guard_msgs in #print_trust_assumptions mean_reduction_structural

/--
info: Trust assumptions used by softmax_optimize_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_optimize_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_optimize_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_optimize_structural

/--
info: Trust assumptions used by witness_softmax_triton1_launch_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions witness_softmax_triton1_launch_and_frame

/--
info: Trust assumptions used by witness_softmax_triton1_row_ownership_disjoint:
  none
-/
#guard_msgs in #print_trust_assumptions witness_softmax_triton1_row_ownership_disjoint

/--
info: Trust assumptions used by witness_mean_reduction_launch_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions witness_mean_reduction_launch_and_frame

/--
info: Trust assumptions used by witness_softmax_optimize_launch_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions witness_softmax_optimize_launch_and_frame

end
end VeriTile.Bench.Equiv.Examples.StructuralSoftmax1
