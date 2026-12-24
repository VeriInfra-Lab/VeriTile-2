import bench.tritonbench_g.bmm_chunk_fwd.Kernels
import bench.tritonbench_g.chunk_bwd_dqkg.Kernels
import bench.tritonbench_g.chunk_delta_fwd.Kernels
import bench.tritonbench_g.chunk_gate_recurrence.Kernels
import bench.tritonbench_g.chunk_gla_fwd.Kernels
import bench.tritonbench_g.chunk_gla_simple.Kernels
import bench.tritonbench_g.chunk_retention.Kernels
import bench.tritonbench_g.chunk_retention_ops.Kernels
import bench.tritonbench_g.diag_ssm_triton.Kernels
import bench.tritonbench_g.fused_recurrent_delta.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Triton.Semantics.Integer
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2694 Batch 5: Opaque-FP Structural Proofs for 10 Recurrent / SSM / Retention / GLA / Delta Triton Kernels

Proves purely structural properties — **zero floating-point value, rounding, NaN, or tie claims** —
directly on the quoted Triton `ComputeKernel` definitions on `main` under
`bench/tritonbench_g/<row>/Kernels.lean` for the 10 recurrent / SSM / retention / GLA / delta rows:

1. `bmm_chunk_fwd` (`BmmChunkFwd.originalKernel`, `clearUpperKernel`)
2. `chunk_bwd_dqkg` (`ChunkBwdDqkg.TypedSource.originalKernel`)
3. `chunk_delta_fwd` (`ChunkDeltaFwd.sourceKernel`)
4. `chunk_gate_recurrence` (`ChunkGateRecurrence.Kernels.forwardKernel`, `backwardKernel`)
5. `chunk_gla_fwd` (`ChunkGlaFwd.interOriginalKernel`, `intraOriginalKernel`, `splitOriginalKernel`,
   `mergeOriginalKernel`, `outputOriginalKernel`)
6. `chunk_gla_simple` (`ChunkGlaSimpleMinDotTile.originalKernel`)
7. `chunk_retention` (`ChunkRetention.Whole001.Kernels.forwardHKernel`, `forwardOKernel`,
   `backwardQKVKernel`, `backwardHKernel`)
8. `chunk_retention_ops` (`ChunkRetentionOps.Whole001.Source.forwardHKernel`, `forwardOKernel`,
   `backwardQKVKernel`, `backwardHKernel`)
9. `diag_ssm_triton` (`DiagSsmTriton.forwardKernel`, `backwardKernel`, `complexForwardKernel`,
   `complexBackwardKernel`)
10. `fused_recurrent_delta` (`FusedRecurrentDelta.Runtime.forwardKernel`, `backwardKernel`)

For every accepted kernel, `GridStructural` establishes:
1. **Ordinary grid launch existence**: `∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)`.
2. **Cross-program write-disjointness / ownership**: distinct grid programs own pairwise disjoint
   `WriteFootprint`s (`WriteFootprint.disjoint (own idx₁) (own idx₂)`), proved from arithmetic
   and stride/grid invariants.
3. **Whole-grid write frame**: in every ordinary launch, every cell outside `⋃ idx, own idx`
   retains its initial memory content (`F.mem r o = s.mem r o`).
4. **Tight per-program read-domain locality (opaque FP payload)**: in any two ordinary launches
   whose initial memories agree on `readDom idx`, every cell in `own idx` receives the exact same
   final cell — characterizing which input positions feed each output position while leaving FP
   values completely opaque.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralRecurrent1

open VeriTile.Triton
open VeriTile.Bench.Repairs

noncomputable section
set_option maxHeartbeats 2400000
set_option maxRecDepth 32768
set_option linter.unusedSimpArgs false

/-! ## Section 0: Opaque-FP Structural Engine -/

/-- Structural whole-grid contract for a projected Triton kernel `k` over grid `g` with
per-program owned output footprint `own` and per-program input read domain `readDom`.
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

/-! ### Balanced footprint union and grid/arithmetic helpers -/

/-- Balanced binary union of two footprints (avoids deep linear `Or`-chains). -/
def fpOr (P Q : WriteFootprint) : WriteFootprint := fun a => P a ∨ Q a

/-- Empty footprint (used for early-return programs). -/
def fpEmpty : WriteFootprint := fun _ => False

/-- 1D `GridIndex` injectivity from `toPids 0`. -/
private theorem grid1_ext {n : Nat} {i₁ i₂ : GridIndex ⟨[n]⟩}
    (h : i₁.toPids 0 = i₂.toPids 0) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 1 := ax.isLt
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
    apply Fin.ext; change ax.val = 0; omega
  subst hax
  exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h)

private theorem grid1_pid0_lt {n : Nat} (i : GridIndex ⟨[n]⟩) : i.toPids 0 < n := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.lt_succ_self 0⟩).isLt

/-- 3D `GridIndex` injectivity from `toPids 0`, `toPids 1`, and `toPids 2`. -/
private theorem grid3_ext {n₀ n₁ n₂ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁, n₂]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0)
    (h₁ : i₁.toPids 1 = i₂.toPids 1)
    (h₂ : i₁.toPids 2 = i₂.toPids 2) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 3 := ax.isLt
  match ax with
  | ⟨0, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)
  | ⟨2, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₂)

private theorem grid3_pid0_lt {n₀ n₁ n₂ : Nat} (i : GridIndex ⟨[n₀, n₁, n₂]⟩) : i.toPids 0 < n₀ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.zero_lt_succ 2⟩).isLt

private theorem grid3_pid1_lt {n₀ n₁ n₂ : Nat} (i : GridIndex ⟨[n₀, n₁, n₂]⟩) : i.toPids 1 < n₁ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 1)⟩).isLt

private theorem grid3_pid2_lt {n₀ n₁ n₂ : Nat} (i : GridIndex ⟨[n₀, n₁, n₂]⟩) : i.toPids 2 < n₂ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨2, Nat.lt_succ_self 2⟩).isLt

private theorem withGridIndex_numPids_3d_2 {n₀ n₁ n₂ : Nat} (s : BlockState)
    (idx : GridIndex ⟨[n₀, n₁, n₂]⟩) :
    (s.withGridIndex idx).numPids 2 = n₂ :=
  BlockState.withGridIndex_numPids_in_rank s idx (Nat.lt_succ_self 2)

/-- Stride-separation injectivity for two-level linear offsets `a * stride + b`. -/
private theorem stride2_inj {a₁ a₂ b₁ b₂ stride : Nat}
    (hb₁ : b₁ < stride) (hb₂ : b₂ < stride)
    (heq : a₁ * stride + b₁ = a₂ * stride + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have ha : a₁ = a₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (a₁ + 1) * stride ≤ a₂ * stride := Nat.mul_le_mul_right stride hlt
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    · have : (a₂ + 1) * stride ≤ a₁ * stride := Nat.mul_le_mul_right stride hgt
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
  exact ⟨ha, by subst ha; omega⟩

/-- Quotient/remainder reconstruction for positive divisor `d`. -/
private theorem divmod_ext {a b d : Nat} (hq : a / d = b / d) (hr : a % d = b % d) :
    a = b := by
  have h1 := Nat.div_add_mod a d
  have h2 := Nat.div_add_mod b d
  rw [← h1, ← h2, hq, hr]

/-- Ceiling division `(n + d - 1) / d` is positive when `0 < n` and `0 < d`. -/
private theorem cdiv_pos {n d : Nat} (hn : 0 < n) (hd : 0 < d) : 0 < (n + d - 1) / d :=
  Nat.div_pos (by omega) hd

/-- Two-level strict bound: `a < bound → b < stride → a * stride + b < bound * stride`. -/
private theorem linear2_lt {a bound b stride : Nat} (ha : a < bound) (hb : b < stride) :
    a * stride + b < bound * stride := by
  have h1 : (a + 1) * stride ≤ bound * stride := Nat.mul_le_mul_right stride ha
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

/-! ### Coupled Two-State Structural Execution Engine -/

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

private theorem foldl_writeMemTyped_nonmem {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool)
    (l : List α) (s : BlockState) :
    let t := l.foldl (fun acc i =>
      if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
      else acc) s
    t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef := by
  induction l generalizing s with
  | nil => exact ⟨rfl, rfl, rfl, rfl⟩
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    by_cases ha : active hd = Bool.true
    · rw [if_pos ha]
      have hsub := ih (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd))
      have h1 : (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd)).regs = s.regs := by
        cases dtype <;> rfl
      have h2 : (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd)).pids = s.pids := by
        cases dtype <;> rfl
      have h3 : (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd)).numPids = s.numPids := by
        cases dtype <;> rfl
      have h4 : (s.writeMemTyped dtype (regionFn hd) (offsetFn hd) (valueFn hd)).undef = s.undef := by
        cases dtype <;> rfl
      exact ⟨hsub.1.trans h1, hsub.2.1.trans h2, hsub.2.2.1.trans h3, hsub.2.2.2.trans h4⟩
    · rw [if_neg ha]
      exact ih s

/-- Unified scatter-store structural lemma: proves both `WriteWithin W` and `AgreeOn A₁`
for any masked `foldl` of `writeMemTyped` over `TileShape.allIndices sh`. -/
private theorem foldl_writeMemTyped_struct {sh : TileShape} (dtype : TileDType)
    (W A₀ A₁ : WriteFootprint)
    (regionFn : TileIndex sh → RegionName) (offsetFn : TileIndex sh → Nat)
    (valueFn : TileIndex sh → TileCarrier dtype) (active : TileIndex sh → Bool)
    (hWithin : ∀ i, active i = Bool.true → W (regionFn i, offsetFn i))
    (hGrow : ∀ r o, A₁ (r, o) →
      A₀ (r, o) ∨ ∃ i : TileIndex sh, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o)
    (s₁ : BlockState) :
    let fold := fun s => (TileShape.allIndices sh).foldl (fun acc i =>
      if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
      else acc) s
    BlockState.WriteWithin W s₁ (fold s₁) ∧
    ∀ s₂, s₁.AgreeOn (fun r o => A₀ (r, o)) s₂ →
      (fold s₁).AgreeOn (fun r o => A₁ (r, o)) (fold s₂) := by
  intro fold
  refine ⟨?_, ?_⟩
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin dtype regionFn offsetFn valueFn active
      (TileShape.allIndices sh) s₁ (fun i _ ha => hWithin i ha)
  · intro s₂ hAg
    have hnm1 := foldl_writeMemTyped_nonmem dtype regionFn offsetFn valueFn active (TileShape.allIndices sh) s₁
    have hnm2 := foldl_writeMemTyped_nonmem dtype regionFn offsetFn valueFn active (TileShape.allIndices sh) s₂
    refine ⟨?_, hnm1.1.trans (hAg.regs.trans hnm2.1.symm),
      hnm1.2.1.trans (hAg.pids.trans hnm2.2.1.symm),
      hnm1.2.2.2.trans (hAg.undef.trans hnm2.2.2.2.symm),
      hnm1.2.2.1.trans (hAg.numPids.trans hnm2.2.2.1.symm)⟩
    intro r o hA1
    by_cases hhit : ∃ i : TileIndex sh, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o
    · rcases hhit with ⟨i, ha, hreg, hoff⟩
      exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active
        (TileShape.allIndices sh) s₁ s₂ r o ⟨i, TileShape.mem_allIndices sh i, ha, hreg, hoff⟩
    · have hA0 : A₀ (r, o) := (hGrow r o hA1).resolve_right hhit
      have hPres : ∀ s, (fold s).mem r o = s.mem r o := fun s =>
        (BlockState.foldl_writeMemTypedAt_masked_writeWithin
          (P := fun a => a ≠ (r, o)) dtype regionFn offsetFn valueFn active
          (TileShape.allIndices sh) s
          (fun i _ ha heq => hhit ⟨i, ha, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
          r o (fun h => h rfl)).symm
      rw [hPres s₁, hPres s₂]
      exact hAg.mem hA0

/-- Coupled two-state structural execution judgment for a statement list. -/
def StmtsStruct (W A₀ A₁ : WriteFootprint) (stmts : List Stmt) (s₁ t₁ : BlockState) : Prop :=
  stepStmts stmts s₁ = some t₁ ∧
  BlockState.WriteWithin W s₁ t₁ ∧
  ∀ s₂ : BlockState,
    s₁.AgreeOn (fun r o => A₀ (r, o)) s₂ →
    ∃ t₂, stepStmts stmts s₂ = some t₂ ∧
      t₁.AgreeOn (fun r o => A₁ (r, o)) t₂

/-- Existential form of `StmtsStruct` carrying a postcondition `P` on the final state. -/
def ExecStruct (W A₀ A₁ : WriteFootprint) (stmts : List Stmt) (s₁ : BlockState)
    (P : BlockState → Prop) : Prop :=
  ∃ t₁, StmtsStruct W A₀ A₁ stmts s₁ t₁ ∧ P t₁

/-- Extract `ProgramStructural` from `ExecStruct` when the final agreed set covers `own`. -/
private theorem ProgramStructural.ofExecStruct {k : Kernel} {own readDom A₁ : WriteFootprint}
    {s : BlockState} {P : BlockState → Prop}
    (h : ExecStruct own readDom A₁ k.body s P)
    (hOwn : ∀ a, own a → A₁ a) :
    ProgramStructural k own readDom s := by
  obtain ⟨F, ⟨hExec, hWithin, hLoc⟩, _⟩ := h
  refine ⟨F, hExec, hWithin, ?_⟩
  intro m hAgree
  have hAg : s.AgreeOn (fun r o => readDom (r, o)) { s with mem := m } :=
    ⟨fun r o hr => (hAgree r o hr).symm, rfl, rfl, rfl, rfl⟩
  obtain ⟨F', hExec', hAg'⟩ := hLoc { s with mem := m } hAg
  exact ⟨F', hExec', fun r o hown => (hAg'.mem (hOwn (r, o) hown)).symm⟩

private theorem writeWithin_refl (W : WriteFootprint) (s : BlockState) :
    BlockState.WriteWithin W s s :=
  fun _ _ _ => rfl

private theorem writeWithin_trans {W : WriteFootprint} {a b c : BlockState}
    (h₁ : BlockState.WriteWithin W a b) (h₂ : BlockState.WriteWithin W b c) :
    BlockState.WriteWithin W a c :=
  fun r o h => (h₁ r o h).trans (h₂ r o h)

private theorem writeWithin_of_mem {W : WriteFootprint} {a b : BlockState} (h : b.mem = a.mem) :
    BlockState.WriteWithin W a b :=
  fun r o _ => by rw [h]

private theorem agreeOn_mono {P Q : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (h : s₁.AgreeOn P s₂) (hPQ : ∀ r o, Q r o → P r o) :
    s₁.AgreeOn Q s₂ :=
  ⟨fun r o hq => h.1 r o (hPQ r o hq), h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩

private theorem ExecStruct.nil {W A₀ A₁ : WriteFootprint} {s : BlockState} {P : BlockState → Prop}
    (hP : P s) (hSub : ∀ a, A₁ a → A₀ a) :
    ExecStruct W A₀ A₁ [] s P :=
  ⟨s, ⟨by simp, writeWithin_refl W s,
    fun s₂ hAg => ⟨s₂, by simp, agreeOn_mono hAg (fun r o h => hSub (r, o) h)⟩⟩, hP⟩

private theorem ExecStruct.weaken {W A₀ A₁ A₁' : WriteFootprint} {stmts : List Stmt}
    {s : BlockState} {P Q : BlockState → Prop}
    (h : ExecStruct W A₀ A₁ stmts s P)
    (hA : ∀ a, A₁' a → A₁ a)
    (hPQ : ∀ t, P t → Q t) :
    ExecStruct W A₀ A₁' stmts s Q := by
  obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hP⟩ := h
  refine ⟨t₁, ⟨hEx, hW, fun s₂ hAg => ?_⟩, hPQ t₁ hP⟩
  obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
  exact ⟨t₂, hEx₂, agreeOn_mono hAg₂ (fun r o ha => hA (r, o) ha)⟩

private theorem ExecStruct.mono_init {W A₀ A₀' A₁ : WriteFootprint} {stmts : List Stmt}
    {s : BlockState} {P : BlockState → Prop}
    (h : ExecStruct W A₀' A₁ stmts s P)
    (hA : ∀ a, A₀' a → A₀ a) :
    ExecStruct W A₀ A₁ stmts s P := by
  obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hP⟩ := h
  exact ⟨t₁, ⟨hEx, hW, fun s₂ hAg => hLoc s₂ (agreeOn_mono hAg (fun r o h => hA (r, o) h))⟩, hP⟩

private theorem stepStmts_append_some {l₁ l₂ : List Stmt} {s m t : BlockState}
    (h₁ : stepStmts l₁ s = some m) (h₂ : stepStmts l₂ m = some t) :
    stepStmts (l₁ ++ l₂) s = some t := by
  induction l₁ generalizing s with
  | nil =>
    simp only [List.nil_append]
    have hsm : s = m := Option.some.inj (by simpa [stepStmts] using h₁)
    subst hsm; exact h₂
  | cons st rest ih =>
    simp only [List.cons_append]
    rw [stepStmts] at h₁ ⊢
    cases hs : stepStmt st s with
    | none => simp [hs] at h₁
    | some u =>
      simp only [hs] at h₁ ⊢
      exact ih h₁

private theorem ExecStruct.seq {W A₀ A₁ A₂ : WriteFootprint} {l₁ l₂ : List Stmt}
    {s : BlockState} {P Q : BlockState → Prop}
    (h₁ : ExecStruct W A₀ A₁ l₁ s P)
    (h₂ : ∀ m, P m → ExecStruct W A₁ A₂ l₂ m Q) :
    ExecStruct W A₀ A₂ (l₁ ++ l₂) s Q := by
  obtain ⟨m₁, ⟨hEx₁, hW₁, hLoc₁⟩, hPm⟩ := h₁
  obtain ⟨t₁, ⟨hEx₂, hW₂, hLoc₂⟩, hQt⟩ := h₂ m₁ hPm
  refine ⟨t₁, ⟨stepStmts_append_some hEx₁ hEx₂, writeWithin_trans hW₁ hW₂, ?_⟩, hQt⟩
  intro s₂ hAg₀
  obtain ⟨m₂, hEx₁', hAg₁⟩ := hLoc₁ s₂ hAg₀
  obtain ⟨t₂, hEx₂', hAg₂⟩ := hLoc₂ m₂ hAg₁
  exact ⟨t₂, stepStmts_append_some hEx₁' hEx₂', hAg₂⟩

private theorem ExecStruct.cons {W A₀ A₁ A₂ : WriteFootprint} {st : Stmt} {rest : List Stmt}
    {s : BlockState} {P Q : BlockState → Prop}
    (h₁ : ExecStruct W A₀ A₁ [st] s P)
    (h₂ : ∀ m, P m → ExecStruct W A₁ A₂ rest m Q) :
    ExecStruct W A₀ A₂ (st :: rest) s Q :=
  ExecStruct.seq h₁ h₂

/-! ### Memory-Free & Pure-Total Op / Block Automation -/

mutual
/-- Decidable syntactic check that an `Op` contains no `.load` (hence never reads `s.mem`). -/
def opMemFree {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .load .. => Bool.false
  | .const _ => Bool.true
  | .constFloat _ _ => Bool.true
  | .constNat _ => Bool.true
  | .constInt _ => Bool.true
  | .constBool _ => Bool.true
  | .negInf => Bool.true
  | .programId _ => Bool.true
  | .numPrograms _ => Bool.true
  | .ref _ _ _ => Bool.true
  | .arange _ => Bool.true
  | .ptrBase _ => Bool.true
  | .makeBlockPtr .. => Bool.true
  | .floatToInt .. => Bool.true
  | .floatToNat .. => Bool.true
  | .broadcast e _ => opMemFree e
  | .full _ e => opMemFree e
  | .withPrecision _ _ e => opMemFree e
  | .castFloat _ _ e => opMemFree e
  | .negFloat _ e => opMemFree e
  | .absFloat _ e => opMemFree e
  | .castNatToInt e => opMemFree e
  | .castIntToNat e => opMemFree e
  | .castRealToInt8 e => opMemFree e
  | .decodeFloat8E5 _ e => opMemFree e
  | .exp e => opMemFree e
  | .libdeviceExp e => opMemFree e
  | .libdeviceLog e => opMemFree e
  | .libdeviceExpm1 e => opMemFree e
  | .libdeviceTanh e => opMemFree e
  | .libdeviceLog1p e => opMemFree e
  | .exp2 e => opMemFree e
  | .log e => opMemFree e
  | .log2 e => opMemFree e
  | .sigmoid e => opMemFree e
  | .sqrt e => opMemFree e
  | .sqrtRN e => opMemFree e
  | .rsqrt e => opMemFree e
  | .libdeviceRsqrt e => opMemFree e
  | .tanh e => opMemFree e
  | .sin e => opMemFree e
  | .cos e => opMemFree e
  | .tan e => opMemFree e
  | .atan e => opMemFree e
  | .cosh e => opMemFree e
  | .sinh e => opMemFree e
  | .erf e => opMemFree e
  | .minPosInf e => opMemFree e
  | .boolNot e => opMemFree e
  | .reduceMin _ _ e => opMemFree e
  | .reduceMax _ _ e => opMemFree e
  | .reduceMaxNat _ _ e => opMemFree e
  | .reduceMaxInt _ _ e => opMemFree e
  | .reduceSumInt _ _ e => opMemFree e
  | .reduceSum _ _ e => opMemFree e
  | .reduceSumBool _ _ e => opMemFree e
  | .reduceSumTyped _ _ _ e => opMemFree e
  | .reduceMaxTyped _ _ _ e => opMemFree e
  | .scan _ _ _ e => opMemFree e
  | .argMax _ e => opMemFree e
  | .argMaxInt _ e => opMemFree e
  | .argMaxTyped _ _ e _ => opMemFree e
  | .indexedMaxValue _ _ e => opMemFree e
  | .argMin _ e => opMemFree e
  | .sort _ e => opMemFree e
  | .expandDim _ e => opMemFree e
  | .transpose e => opMemFree e
  | .reshape _ e => opMemFree e
  | .remap _ _ e => opMemFree e
  | .split _ e => opMemFree e
  | .advanceBlockPtr e _ => opMemFree e
  | .makeBlockPtrDyn _ b _ _ _ _ => opMemFree b
  | .natToReal e => opMemFree e
  | .intToReal e => opMemFree e
  | .uniform32 e => opMemFree e
  | .add _ _ a b => opMemFree a && opMemFree b
  | .sub _ _ a b => opMemFree a && opMemFree b
  | .mul _ _ a b => opMemFree a && opMemFree b
  | .div _ _ a b => opMemFree a && opMemFree b
  | .divRN _ a b => opMemFree a && opMemFree b
  | .floorDiv _ _ a b => opMemFree a && opMemFree b
  | .mod _ _ a b => opMemFree a && opMemFree b
  | .bitAnd _ a b => opMemFree a && opMemFree b
  | .bitOr _ a b => opMemFree a && opMemFree b
  | .bitXor _ a b => opMemFree a && opMemFree b
  | .shiftLeft _ a b => opMemFree a && opMemFree b
  | .shiftRight _ a b => opMemFree a && opMemFree b
  | .lt _ _ a b => opMemFree a && opMemFree b
  | .le _ _ a b => opMemFree a && opMemFree b
  | .eq _ _ a b => opMemFree a && opMemFree b
  | .gt _ _ a b => opMemFree a && opMemFree b
  | .ge _ _ a b => opMemFree a && opMemFree b
  | .ne _ _ a b => opMemFree a && opMemFree b
  | .boolAnd _ a b => opMemFree a && opMemFree b
  | .boolOr _ a b => opMemFree a && opMemFree b
  | .max2 _ a b => opMemFree a && opMemFree b
  | .maximumFloat _ _ a b => opMemFree a && opMemFree b
  | .minimumFloat _ _ a b => opMemFree a && opMemFree b
  | .pow _ a b => opMemFree a && opMemFree b
  | .libdevicePowi _ a b => opMemFree a && opMemFree b
  | .dot a b _ => opMemFree a && opMemFree b
  | .dotTyped _ _ _ a b _ => opMemFree a && opMemFree b
  | .dotInt a b _ => opMemFree a && opMemFree b
  | .natRequire a b => opMemFree a && opMemFree b
  | .intRequire a b => opMemFree a && opMemFree b
  | .join a b => opMemFree a && opMemFree b
  | .ptrAdd _ a b => opMemFree a && opMemFree b
  | .ptrSub _ a b => opMemFree a && opMemFree b
  | .rand _ a b => opMemFree a && opMemFree b
  | .randTensor _ a b => opMemFree a && opMemFree b
  | .where c a b => opMemFree c && opMemFree a && opMemFree b
  | .ite c a b => opMemFree c && opMemFree a && opMemFree b
  | .dotAcc _ _ _ a b c _ => opMemFree a && opMemFree b && opMemFree c
  | .philox4x32 _ _ _ s c0 c1 c2 c3 =>
      opMemFree s && opMemFree c0 && opMemFree c1 && opMemFree c2 && opMemFree c3
  | .makeBlockPtrDynOffsets _ b _ _ _ os => opMemFree b && opMemFreeList os
  | .makeBlockPtrDynMetadata _ b _ _ ss os => opMemFree b && opMemFreeList ss && opMemFreeList os
  | .advanceBlockPtrDyn p ds => opMemFree p && opMemFreeList ds

def opMemFreeList {d : TileDType} : List (Op d []) → Bool
  | [] => Bool.true
  | o :: os => opMemFree o && opMemFreeList os
end

mutual
private theorem evalOp_memFree_eq {s₁ s₂ : BlockState}
    (hregs : s₁.regs = s₂.regs) (hpids : s₁.pids = s₂.pids)
    (hnum : s₁.numPids = s₂.numPids) :
    ∀ {d sh} (e : Op d sh), opMemFree e = Bool.true → evalOp e s₂ = evalOp e s₁
  | _, _, .load .., hmf => by simp [opMemFree] at hmf
  | _, _, .const _, _ => by simp
  | _, _, .constFloat _ _, _ => by simp [evalOp]
  | _, _, .constNat _, _ => by simp
  | _, _, .constInt _, _ => by simp [evalOp]
  | _, _, .constBool _, _ => by simp [evalOp]
  | _, _, .negInf, _ => by simp
  | _, _, .arange _, _ => by simp
  | _, _, .ptrBase _, _ => by simp [evalOp]
  | _, _, .makeBlockPtr .., _ => by simp [evalOp]
  | _, _, .floatToInt .., _ => by simp [evalOp]
  | _, _, .floatToNat .., _ => by simp [evalOp]
  | _, _, .programId _, _ => by simp [hpids]
  | _, _, .numPrograms _, _ => by simp [hnum]
  | _, _, .ref _ _ _, _ => by simp [hregs]
  | _, _, .broadcast e _, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .full _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .withPrecision _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .castFloat _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .negFloat _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .absFloat _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .castNatToInt e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .castIntToNat e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .castRealToInt8 e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .decodeFloat8E5 _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .exp e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .libdeviceExp e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .libdeviceLog e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .libdeviceExpm1 e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .libdeviceTanh e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .libdeviceLog1p e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .exp2 e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .log e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .log2 e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .sigmoid e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .sqrt e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .sqrtRN e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .rsqrt e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .libdeviceRsqrt e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .tanh e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .sin e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .cos e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .tan e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .atan e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .cosh e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .sinh e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .erf e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .minPosInf e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .boolNot e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceMin _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceMax _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceMaxNat _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceMaxInt _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceSumInt _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceSum _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceSumBool _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceSumTyped _ _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reduceMaxTyped _ _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .scan _ _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .argMax _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .argMaxInt _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .argMaxTyped _ _ e _, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .indexedMaxValue _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .argMin _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .sort _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .expandDim _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .transpose e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .reshape _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .remap _ _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .split _ e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .advanceBlockPtr e _, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .makeBlockPtrDyn _ b _ _ _ _, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum b hmf]
  | _, _, .natToReal e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .intToReal e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .uniform32 e, hmf => by
      simp only [opMemFree] at hmf; simp only [evalOp, evalOp_memFree_eq hregs hpids hnum e hmf]
  | _, _, .add _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .sub _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .mul _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .div _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .divRN _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .floorDiv _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .mod _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .bitAnd _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .bitOr _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .bitXor _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .shiftLeft _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .shiftRight _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .lt _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .le _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .eq _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .gt _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .ge _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .ne _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .boolAnd _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .boolOr _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .max2 _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .maximumFloat _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .minimumFloat _ _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .pow _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .libdevicePowi _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .dot a b _, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .dotTyped _ _ _ a b _, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .dotInt a b _, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .natRequire a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .intRequire a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .join a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .ptrAdd _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .ptrSub _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .rand _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .randTensor _ a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .where c a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum c hmf.1.1,
        evalOp_memFree_eq hregs hpids hnum a hmf.1.2, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .ite c a b, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum c hmf.1.1,
        evalOp_memFree_eq hregs hpids hnum a hmf.1.2, evalOp_memFree_eq hregs hpids hnum b hmf.2]
  | _, _, .dotAcc _ _ _ a b c _, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum a hmf.1.1,
        evalOp_memFree_eq hregs hpids hnum b hmf.1.2, evalOp_memFree_eq hregs hpids hnum c hmf.2]
  | _, _, .philox4x32 _ _ _ s c0 c1 c2 c3, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum s hmf.1.1.1.1,
        evalOp_memFree_eq hregs hpids hnum c0 hmf.1.1.1.2,
        evalOp_memFree_eq hregs hpids hnum c1 hmf.1.1.2,
        evalOp_memFree_eq hregs hpids hnum c2 hmf.1.2,
        evalOp_memFree_eq hregs hpids hnum c3 hmf.2]
  | _, _, .makeBlockPtrDynOffsets _ b _ _ _ os, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum b hmf.1,
        evalOp_memFreeList_eq hregs hpids hnum os hmf.2]
  | _, _, .makeBlockPtrDynMetadata _ b _ _ ss os, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum b hmf.1.1,
        evalOp_memFreeList_eq hregs hpids hnum ss hmf.1.2,
        evalOp_memFreeList_eq hregs hpids hnum os hmf.2]
  | _, _, .advanceBlockPtrDyn p ds, hmf => by
      simp only [opMemFree, Bool.and_eq_true] at hmf
      simp only [evalOp, evalOp_memFree_eq hregs hpids hnum p hmf.1,
        evalOp_memFreeList_eq hregs hpids hnum ds hmf.2]

private theorem evalOp_memFreeList_eq {s₁ s₂ : BlockState}
    (hregs : s₁.regs = s₂.regs) (hpids : s₁.pids = s₂.pids)
    (hnum : s₁.numPids = s₂.numPids) :
    ∀ {d} (l : List (Op d [])), opMemFreeList l = Bool.true →
      l.mapM (fun o => (do let v ← evalOp o s₂; some (v.data PUnit.unit) : Option _)) =
      l.mapM (fun o => (do let v ← evalOp o s₁; some (v.data PUnit.unit) : Option _))
  | _, [], _ => rfl
  | _, o :: os, hmf => by
      simp only [opMemFreeList, Bool.and_eq_true] at hmf
      simp only [List.mapM_cons, evalOp_memFree_eq hregs hpids hnum o hmf.1,
        evalOp_memFreeList_eq hregs hpids hnum os hmf.2]
end

/-- Typed register key used by the pure-total expression checker. -/
structure RegKey where
  dtype : TileDType
  shape : TileShape
  name : RegName
  deriving DecidableEq

/-- Every register listed in `S` is currently defined in `s`. -/
def RegsDef (S : List RegKey) (s : BlockState) : Prop :=
  ∀ k ∈ S, (s.regs k.dtype k.shape k.name).isSome = Bool.true

/-- Decidable check that `e` is memory-free AND total when every register in `S` is defined. -/
def opPureTotal (S : List RegKey) {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .negInf | .programId _ | .numPrograms _ | .arange _ | .ptrBase _
  | .makeBlockPtr .. => Bool.true
  | .ref d sh n => S.contains ⟨d, sh, n⟩
  | .broadcast e _ | .full _ e | .withPrecision _ _ e | .castFloat _ _ e
  | .negFloat _ e | .absFloat _ e | .castNatToInt e | .castIntToNat e
  | .exp e | .exp2 e | .log e | .log2 e | .sigmoid e | .sqrt e | .rsqrt e
  | .tanh e | .boolNot e | .reduceSum _ _ e | .reduceSumTyped _ _ _ e
  | .expandDim _ e | .transpose e | .reshape _ e | .scan _ _ _ e | .natToReal e | .intToReal e
  | .advanceBlockPtr e _ | .makeBlockPtrDyn _ e _ _ _ _ => opPureTotal S e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b
  | .floorDiv _ _ a b | .mod _ _ a b
  | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b | .ge _ _ a b | .ne _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .max2 _ a b | .pow _ a b
  | .maximumFloat _ _ a b | .minimumFloat _ _ a b
  | .dot a b _ | .dotTyped _ _ _ a b _ | .ptrAdd _ a b | .ptrSub _ a b =>
      opPureTotal S a && opPureTotal S b
  | .where c a b | .ite c a b =>
      opPureTotal S c && opPureTotal S a && opPureTotal S b
  | .dotAcc _ _ _ a b c _ =>
      opPureTotal S a && opPureTotal S b && opPureTotal S c
  | _ => Bool.false

private theorem opPureTotal_memFree (S : List RegKey) :
    ∀ {d sh} (e : Op d sh), opPureTotal S e = Bool.true → opMemFree e = Bool.true
  | _, _, .const _, _ | _, _, .constFloat _ _, _ | _, _, .constNat _, _
  | _, _, .constInt _, _ | _, _, .constBool _, _ | _, _, .negInf, _
  | _, _, .programId _, _ | _, _, .numPrograms _, _ | _, _, .arange _, _
  | _, _, .ptrBase _, _ | _, _, .makeBlockPtr .., _ | _, _, .ref .., _ => by simp [opMemFree]
  | _, _, .broadcast e _, h | _, _, .full _ e, h | _, _, .withPrecision _ _ e, h
  | _, _, .castFloat _ _ e, h | _, _, .negFloat _ e, h | _, _, .absFloat _ e, h
  | _, _, .castNatToInt e, h | _, _, .castIntToNat e, h
  | _, _, .exp e, h | _, _, .exp2 e, h | _, _, .log e, h | _, _, .log2 e, h
  | _, _, .sigmoid e, h | _, _, .sqrt e, h | _, _, .rsqrt e, h | _, _, .tanh e, h
  | _, _, .boolNot e, h | _, _, .reduceSum _ _ e, h | _, _, .reduceSumTyped _ _ _ e, h
  | _, _, .expandDim _ e, h | _, _, .transpose e, h | _, _, .reshape _ e, h | _, _, .scan _ _ _ e, h | _, _, .natToReal e, h
  | _, _, .intToReal e, h | _, _, .advanceBlockPtr e _, h | _, _, .makeBlockPtrDyn _ e _ _ _ _, h => by
      simp only [opMemFree]; exact opPureTotal_memFree S e h
  | _, _, .add _ _ a b, h | _, _, .sub _ _ a b, h | _, _, .mul _ _ a b, h
  | _, _, .div _ _ a b, h | _, _, .floorDiv _ _ a b, h | _, _, .mod _ _ a b, h
  | _, _, .lt _ _ a b, h | _, _, .le _ _ a b, h | _, _, .eq _ _ a b, h
  | _, _, .gt _ _ a b, h | _, _, .ge _ _ a b, h | _, _, .ne _ _ a b, h
  | _, _, .boolAnd _ a b, h | _, _, .boolOr _ a b, h | _, _, .max2 _ a b, h | _, _, .pow _ a b, h
  | _, _, .maximumFloat _ _ a b, h | _, _, .minimumFloat _ _ a b, h
  | _, _, .dot a b _, h | _, _, .dotTyped _ _ _ a b _, h
  | _, _, .ptrAdd _ a b, h | _, _, .ptrSub _ a b, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      simp only [opMemFree, opPureTotal_memFree S a h.1, opPureTotal_memFree S b h.2, Bool.and_self]
  | _, _, .where c a b, h | _, _, .ite c a b, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      simp only [opMemFree, opPureTotal_memFree S c h.1.1, opPureTotal_memFree S a h.1.2,
        opPureTotal_memFree S b h.2, Bool.and_self]
  | _, _, .dotAcc _ _ _ a b c _, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      simp only [opMemFree, opPureTotal_memFree S a h.1.1, opPureTotal_memFree S b h.1.2,
        opPureTotal_memFree S c h.2, Bool.and_self]
  | _, _, .load .., h | _, _, .floatToInt .., h | _, _, .floatToNat .., h
  | _, _, .castRealToInt8 .., h | _, _, .decodeFloat8E5 .., h | _, _, .divRN .., h
  | _, _, .bitAnd .., h | _, _, .bitOr .., h | _, _, .bitXor .., h
  | _, _, .shiftLeft .., h | _, _, .shiftRight .., h | _, _, .libdeviceExp .., h
  | _, _, .libdeviceLog .., h | _, _, .libdeviceExpm1 .., h | _, _, .libdeviceTanh .., h
  | _, _, .libdeviceLog1p .., h | _, _, .sqrtRN .., h | _, _, .libdeviceRsqrt .., h
  | _, _, .sin .., h | _, _, .cos .., h | _, _, .tan .., h | _, _, .atan .., h
  | _, _, .cosh .., h | _, _, .sinh .., h | _, _, .erf .., h | _, _, .minPosInf .., h
  | _, _, .libdevicePowi .., h | _, _, .reduceMin .., h
  | _, _, .reduceMax .., h | _, _, .reduceMaxNat .., h | _, _, .reduceMaxInt .., h
  | _, _, .reduceSumInt .., h | _, _, .reduceSumBool .., h | _, _, .reduceMaxTyped .., h
  | _, _, .argMax .., h | _, _, .argMaxInt .., h | _, _, .argMaxTyped .., h
  | _, _, .indexedMaxValue .., h | _, _, .argMin .., h | _, _, .sort .., h
  | _, _, .dotInt .., h | _, _, .natRequire .., h | _, _, .intRequire .., h
  | _, _, .remap .., h | _, _, .join .., h | _, _, .split .., h
  | _, _, .makeBlockPtrDynOffsets .., h | _, _, .makeBlockPtrDynMetadata .., h
  | _, _, .advanceBlockPtrDyn .., h | _, _, .philox4x32 .., h | _, _, .uniform32 .., h
  | _, _, .rand .., h | _, _, .randTensor .., h => by simp [opPureTotal] at h

private theorem evalOp_pureTotal_isSome_bool {S : List RegKey} {s : BlockState} (hS : RegsDef S s) :
    ∀ {d sh} (e : Op d sh), opPureTotal S e = Bool.true → (evalOp e s).isSome = Bool.true
  | _, _, .const _, _ | _, _, .constFloat _ _, _ | _, _, .constNat _, _
  | _, _, .constInt _, _ | _, _, .constBool _, _ | _, _, .negInf, _
  | _, _, .programId _, _ | _, _, .numPrograms _, _ | _, _, .arange _, _
  | _, _, .ptrBase _, _ | _, _, .makeBlockPtr .., _ => by simp [evalOp]
  | _, _, .ref d sh n, h => by
      simp only [opPureTotal, List.contains_eq_mem, decide_eq_true_eq] at h
      simpa [evalOp] using hS ⟨d, sh, n⟩ h
  | _, _, .broadcast e _, h | _, _, .full _ e, h | _, _, .withPrecision _ _ e, h
  | _, _, .castFloat _ _ e, h | _, _, .negFloat _ e, h | _, _, .absFloat _ e, h
  | _, _, .castNatToInt e, h | _, _, .castIntToNat e, h
  | _, _, .exp e, h | _, _, .exp2 e, h | _, _, .log e, h | _, _, .log2 e, h
  | _, _, .sigmoid e, h | _, _, .sqrt e, h | _, _, .rsqrt e, h | _, _, .tanh e, h
  | _, _, .boolNot e, h | _, _, .reduceSum _ _ e, h | _, _, .reduceSumTyped _ _ _ e, h
  | _, _, .expandDim _ e, h | _, _, .transpose e, h | _, _, .reshape _ e, h | _, _, .scan _ _ _ e, h | _, _, .natToReal e, h
  | _, _, .intToReal e, h | _, _, .advanceBlockPtr e _, h | _, _, .makeBlockPtrDyn _ e _ _ _ _, h => by
      have he := evalOp_pureTotal_isSome_bool hS e h
      cases hv : evalOp e s with
      | none => simp [hv] at he
      | some v => simp [evalOp, hv]
  | _, _, .add _ _ a b, h | _, _, .sub _ _ a b, h | _, _, .mul _ _ a b, h
  | _, _, .div _ _ a b, h | _, _, .floorDiv _ _ a b, h | _, _, .mod _ _ a b, h
  | _, _, .lt _ _ a b, h | _, _, .le _ _ a b, h | _, _, .eq _ _ a b, h
  | _, _, .gt _ _ a b, h | _, _, .ge _ _ a b, h | _, _, .ne _ _ a b, h
  | _, _, .boolAnd _ a b, h | _, _, .boolOr _ a b, h | _, _, .max2 _ a b, h | _, _, .pow _ a b, h
  | _, _, .maximumFloat _ _ a b, h | _, _, .minimumFloat _ _ a b, h
  | _, _, .dot a b _, h | _, _, .dotTyped _ _ _ a b _, h
  | _, _, .ptrAdd _ a b, h | _, _, .ptrSub _ a b, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      have ha := evalOp_pureTotal_isSome_bool hS a h.1
      have hb := evalOp_pureTotal_isSome_bool hS b h.2
      cases hva : evalOp a s with
      | none => simp [hva] at ha
      | some va =>
        cases hvb : evalOp b s with
        | none => simp [hvb] at hb
        | some vb => simp [evalOp, hva, hvb]
  | _, _, .where c a b, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      have hc := evalOp_pureTotal_isSome_bool hS c h.1.1
      have ha := evalOp_pureTotal_isSome_bool hS a h.1.2
      have hb := evalOp_pureTotal_isSome_bool hS b h.2
      cases hvc : evalOp c s with
      | none => simp [hvc] at hc
      | some vc =>
        cases hva : evalOp a s with
        | none => simp [hva] at ha
        | some va =>
          cases hvb : evalOp b s with
          | none => simp [hvb] at hb
          | some vb => simp [hvc, hva, hvb]
  | _, _, .ite c a b, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      have hc := evalOp_pureTotal_isSome_bool hS c h.1.1
      have ha := evalOp_pureTotal_isSome_bool hS a h.1.2
      have hb := evalOp_pureTotal_isSome_bool hS b h.2
      cases hvc : evalOp c s with
      | none => simp [hvc] at hc
      | some vc =>
        by_cases hct : vc.data PUnit.unit = Bool.true
        · simp [evalOp, hvc, hct, ha]
        · simp [evalOp, hvc, hct, hb]
  | _, _, .dotAcc _ _ _ a b c _, h => by
      simp only [opPureTotal, Bool.and_eq_true] at h
      have ha := evalOp_pureTotal_isSome_bool hS a h.1.1
      have hb := evalOp_pureTotal_isSome_bool hS b h.1.2
      have hc := evalOp_pureTotal_isSome_bool hS c h.2
      cases hva : evalOp a s with
      | none => simp [hva] at ha
      | some va =>
        cases hvb : evalOp b s with
        | none => simp [hvb] at hb
        | some vb =>
          cases hvc : evalOp c s with
          | none => simp [hvc] at hc
          | some vc => simp [evalOp, hva, hvb, hvc]
  | _, _, .load .., h | _, _, .floatToInt .., h | _, _, .floatToNat .., h
  | _, _, .castRealToInt8 .., h | _, _, .decodeFloat8E5 .., h | _, _, .divRN .., h
  | _, _, .bitAnd .., h | _, _, .bitOr .., h | _, _, .bitXor .., h
  | _, _, .shiftLeft .., h | _, _, .shiftRight .., h | _, _, .libdeviceExp .., h
  | _, _, .libdeviceLog .., h | _, _, .libdeviceExpm1 .., h | _, _, .libdeviceTanh .., h
  | _, _, .libdeviceLog1p .., h | _, _, .sqrtRN .., h | _, _, .libdeviceRsqrt .., h
  | _, _, .sin .., h | _, _, .cos .., h | _, _, .tan .., h | _, _, .atan .., h
  | _, _, .cosh .., h | _, _, .sinh .., h | _, _, .erf .., h | _, _, .minPosInf .., h
  | _, _, .libdevicePowi .., h | _, _, .reduceMin .., h
  | _, _, .reduceMax .., h | _, _, .reduceMaxNat .., h | _, _, .reduceMaxInt .., h
  | _, _, .reduceSumInt .., h | _, _, .reduceSumBool .., h | _, _, .reduceMaxTyped .., h
  | _, _, .argMax .., h | _, _, .argMaxInt .., h | _, _, .argMaxTyped .., h
  | _, _, .indexedMaxValue .., h | _, _, .argMin .., h | _, _, .sort .., h
  | _, _, .dotInt .., h | _, _, .natRequire .., h | _, _, .intRequire .., h
  | _, _, .remap .., h | _, _, .join .., h | _, _, .split .., h
  | _, _, .makeBlockPtrDynOffsets .., h | _, _, .makeBlockPtrDynMetadata .., h
  | _, _, .advanceBlockPtrDyn .., h | _, _, .philox4x32 .., h | _, _, .uniform32 .., h
  | _, _, .rand .., h | _, _, .randTensor .., h => by simp [opPureTotal] at h

private theorem evalOp_pureTotal_isSome {S : List RegKey} {s : BlockState} (hS : RegsDef S s)
    {d sh} (e : Op d sh) (h : opPureTotal S e = Bool.true) : ∃ v, evalOp e s = some v := by
  have hb := evalOp_pureTotal_isSome_bool hS e h
  cases hv : evalOp e s with
  | none => simp [hv] at hb
  | some v => exact ⟨v, rfl⟩

/-- Coupled two-state evaluation judgment for an expression `e` reading only inside `A`. -/
def OpStruct (A : WriteFootprint) (s₁ : BlockState) {d : TileDType} {sh : TileShape}
    (e : Op d sh) (v : Tile d sh) : Prop :=
  evalOp e s₁ = some v ∧
  ∀ s₂, s₁.AgreeOn (fun r o => A (r, o)) s₂ → evalOp e s₂ = some v

private theorem OpStruct.of_memFree {A : WriteFootprint} {s₁ : BlockState} {d sh}
    {e : Op d sh} {v : Tile d sh} (hmf : opMemFree e = Bool.true) (he : evalOp e s₁ = some v) :
    OpStruct A s₁ e v :=
  ⟨he, fun _ hAg => (evalOp_memFree_eq hAg.regs hAg.pids hAg.numPids e hmf).trans he⟩

attribute [simp] opMemFree opMemFreeList

@[simp] private theorem opMemFree_where_l {d : TileDType} {sh : TileShape}
    (c : Op .bool sh) (a b : Op d sh) :
    opMemFree (.where c a b) = (opMemFree c && opMemFree a && opMemFree b) := by
  rw [opMemFree]

private theorem evalOp_where_l {d : TileDType} {sh : TileShape}
    (c : Op .bool sh) (a b : Op d sh) (s : BlockState) :
    evalOp (.where c a b) s = (do
      let vc ← evalOp c s; let va ← evalOp a s; let vb ← evalOp b s; some (Tile.select vc va vb)) := by
  rw [evalOp]

private theorem evalOp_lt_l {d a b out} (h : ComparableDType d) (bc : Broadcast a b out)
    (ea : Op d a) (eb : Op d b) (s : BlockState) :
    evalOp (.lt h bc ea eb) s = (do
      let va ← evalOp ea s; let vb ← evalOp eb s; pure (Tile.cop h.lt bc va vb)) := by
  simp [evalOp]

@[simp] private theorem evalOp_ptrAdd_l {a b out} (bc : Broadcast a b out)
    (p : Op .ptr a) (o : Op .nat b) (s : BlockState) :
    evalOp (.ptrAdd bc p o) s = (do
      let ps ← evalOp p s; let os ← evalOp o s; pure (Tile.ptrAdd bc ps os)) := by simp [evalOp]
@[simp] private theorem evalOp_ptrSub_l {a b out} (bc : Broadcast a b out)
    (p : Op .ptr a) (o : Op .nat b) (s : BlockState) :
    evalOp (.ptrSub bc p o) s = (do
      let ps ← evalOp p s; let os ← evalOp o s; pure (Tile.ptrSub bc ps os)) := by simp [evalOp]
@[simp] private theorem evalOp_boolAnd_l {a b out} (bc : Broadcast a b out)
    (ea : Op .bool a) (eb : Op .bool b) (s : BlockState) :
    evalOp (.boolAnd bc ea eb) s = (do
      let va ← evalOp ea s; let vb ← evalOp eb s; pure (Tile.bop Bool.and bc va vb)) := by simp [evalOp]
@[simp] private theorem evalOp_le_l {d a b out} (h : ComparableDType d) (bc : Broadcast a b out)
    (ea : Op d a) (eb : Op d b) (s : BlockState) :
    evalOp (.le h bc ea eb) s = (do
      let va ← evalOp ea s; let vb ← evalOp eb s; pure (Tile.cop h.le bc va vb)) := by simp [evalOp]
@[simp] private theorem evalOp_ge_l {d a b out} (h : ComparableDType d) (bc : Broadcast a b out)
    (ea : Op d a) (eb : Op d b) (s : BlockState) :
    evalOp (.ge h bc ea eb) s = (do
      let va ← evalOp ea s; let vb ← evalOp eb s; pure (Tile.cop h.ge bc va vb)) := by simp [evalOp]
@[simp] private theorem evalOp_eq_l {d a b out} (h : ComparableDType d) (bc : Broadcast a b out)
    (ea : Op d a) (eb : Op d b) (s : BlockState) :
    evalOp (.eq h bc ea eb) s = (do
      let va ← evalOp ea s; let vb ← evalOp eb s; pure (Tile.cop h.eq bc va vb)) := by simp [evalOp]
@[simp] private theorem evalOp_ne_l {d a b out} (h : ComparableDType d) (bc : Broadcast a b out)
    (ea : Op d a) (eb : Op d b) (s : BlockState) :
    evalOp (.ne h bc ea eb) s = (do
      let va ← evalOp ea s; let vb ← evalOp eb s; pure (Tile.cop h.ne bc va vb)) := by simp [evalOp]

private theorem OpStruct.of_pureTotal {A : WriteFootprint} {S : List RegKey} {d sh} {e : Op d sh}
    {s : BlockState} (hS : RegsDef S s) (hp : opPureTotal S e = Bool.true) :
    ∃ v, OpStruct A s e v := by
  obtain ⟨v, hv⟩ := evalOp_pureTotal_isSome hS e hp
  exact ⟨v, OpStruct.of_memFree (opPureTotal_memFree S e hp) hv⟩

private theorem OpStruct.of_pureTotal_nil {A : WriteFootprint} {d sh} {e : Op d sh}
    {s : BlockState} (hp : opPureTotal [] e = Bool.true) :
    ∃ v, OpStruct A s e v :=
  OpStruct.of_pureTotal (fun _ hk => by cases hk) hp

private theorem OpStruct.castFloat {A : WriteFootprint} {s₁ : BlockState}
    {src dst : FloatDType} {sh : TileShape} {e : Op src.toTileDType sh}
    {v : Tile src.toTileDType sh} (h : OpStruct A s₁ e v) :
    OpStruct A s₁ (.castFloat src dst e) ⟨fun i => src.cast dst (v.data i)⟩ := by
  refine ⟨by simp [h.1], fun s₂ hAg => by simp [h.2 s₂ hAg]⟩

private theorem OpStruct.negFloat {A : WriteFootprint} {s₁ : BlockState}
    {d : FloatDType} {sh : TileShape} {e : Op d.toTileDType sh}
    {v : Tile d.toTileDType sh} (h : OpStruct A s₁ e v) :
    OpStruct A s₁ (.negFloat d e)
      ⟨fun i => d.ofWithBot ((d.toWithBot (v.data i)).map fun x => -x)⟩ := by
  refine ⟨by simp [evalOp, h.1], fun s₂ hAg => by simp [evalOp, h.2 s₂ hAg]⟩

private theorem opMemFree_expandDim_gen {d : TileDType} {sh : TileShape}
    (ax : Fin (sh.length + 1)) (e : Op d sh) :
    opMemFree (Op.expandDim ax e) = opMemFree e := by simp [opMemFree]

@[local simp] private theorem opMemFree_expandDim_0 {d : TileDType} {n : Nat}
    (e : Op d [n]) :
    @opMemFree d [1, n] (@Op.expandDim d [n] (0 : Fin (1 + 1)) e) = opMemFree e :=
  opMemFree_expandDim_gen (sh := [n]) (0 : Fin (1 + 1)) e

@[local simp] private theorem opMemFree_expandDim_1 {d : TileDType} {n : Nat}
    (e : Op d [n]) :
    @opMemFree d [n, 1] (@Op.expandDim d [n] (1 : Fin (0 + 2)) e) = opMemFree e :=
  opMemFree_expandDim_gen (sh := [n]) (1 : Fin (0 + 2)) e

private theorem evalOp_expandDim_gen {d : TileDType} {sh : TileShape}
    (ax : Fin (sh.length + 1)) (e : Op d sh) (s : BlockState) :
    evalOp (Op.expandDim ax e) s = (do let v ← evalOp e s; some (Tile.expandDim ax v)) := by
  simp

@[local simp] private theorem evalOp_expandDim_0 {d : TileDType} {n : Nat}
    (e : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (@Op.expandDim d [n] (0 : Fin (1 + 1)) e) s =
      (do let v ← evalOp e s; some (@Tile.expandDim d [n] (0 : Fin (1 + 1)) v)) :=
  evalOp_expandDim_gen (sh := [n]) (0 : Fin (1 + 1)) e s

@[local simp] private theorem evalOp_expandDim_1 {d : TileDType} {n : Nat}
    (e : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (@Op.expandDim d [n] (1 : Fin (0 + 2)) e) s =
      (do let v ← evalOp e s; some (@Tile.expandDim d [n] (1 : Fin (0 + 2)) v)) :=
  evalOp_expandDim_gen (sh := [n]) (1 : Fin (0 + 2)) e s

private theorem OpStruct.withPrecision {A : WriteFootprint} {s₁ : BlockState}
    {d : FloatDType} {prec : IndexComputePrecision} {sh : TileShape} {e : Op d.toTileDType sh}
    {v : Tile d.toTileDType sh} (h : OpStruct A s₁ e v) :
    OpStruct A s₁ (.withPrecision d prec e) v := by
  exact ⟨by simpa [evalOp] using h.1, fun s₂ hAg => by simpa [evalOp] using h.2 s₂ hAg⟩

private theorem OpStruct.mul {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {h : NumericDType d} {a b c : TileShape} {bc : Broadcast a b c}
    {ea : Op d a} {eb : Op d b} {va : Tile d a} {vb : Tile d b}
    (ha : OpStruct A s₁ ea va) (hb : OpStruct A s₁ eb vb) :
    OpStruct A s₁ (.mul h bc ea eb) (Tile.bop h.mul bc va vb) := by
  refine ⟨by simp [ha.1, hb.1], fun s₂ hAg => by simp [ha.2 s₂ hAg, hb.2 s₂ hAg]⟩

private theorem OpStruct.add {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {h : NumericDType d} {a b c : TileShape} {bc : Broadcast a b c}
    {ea : Op d a} {eb : Op d b} {va : Tile d a} {vb : Tile d b}
    (ha : OpStruct A s₁ ea va) (hb : OpStruct A s₁ eb vb) :
    OpStruct A s₁ (.add h bc ea eb) (Tile.bop h.add bc va vb) := by
  refine ⟨by simp [ha.1, hb.1], fun s₂ hAg => by simp [ha.2 s₂ hAg, hb.2 s₂ hAg]⟩

/-- Masked load with `other` from a region, reading only inside `A`. -/
private theorem OpStruct.load_region_maskOther {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {m : Op .bool sh} {other : Op d sh} {pad : PaddingOption}
    {offs : Tile .nat sh} {masks : Tile .bool sh} {oths : Tile d sh}
    (hoff : OpStruct A s₁ off offs) (hm : OpStruct A s₁ m masks) (hoth : OpStruct A s₁ other oths)
    (hRead : ∀ i, masks.data i = Bool.true → A (Region.cast r, offs.data i)) :
    ∃ v, OpStruct A s₁ (.load d (.region r off) (.maskOther m other) pad) v := by
  refine ⟨⟨fun i => if masks.data i then s₁.readMemValue d (Region.cast r) (offs.data i) else oths.data i⟩,
    ?_, ?_⟩
  · simp [evalOp, hoff.1, hm.1, hoth.1]
  · intro s₂ hAg
    simp only [evalOp, hoff.2 s₂ hAg, hm.2 s₂ hAg, hoth.2 s₂ hAg, bind, Option.bind_some, ↓reduceIte]
    congr 1; apply Tile.ext; intro i
    by_cases hi : masks.data i = Bool.true
    · simp only [hi, ↓reduceIte]
      exact (BlockState.readMemValue_congr d (hAg.mem (hRead i hi))).symm
    · simp [hi]

/-- Masked load with pure constant `other` from a region, reading only inside `A`. -/
private theorem OpStruct.load_region_maskOther_pure {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {m : Op .bool sh} {other : Op d sh} {pad : PaddingOption}
    {offs : Tile .nat sh} {masks : Tile .bool sh}
    (hoff : OpStruct A s₁ off offs) (hm : OpStruct A s₁ m masks)
    (hpoth : opPureTotal [] other = Bool.true)
    (hRead : ∀ i, masks.data i = Bool.true → A (Region.cast r, offs.data i)) :
    ∃ v, OpStruct A s₁ (.load d (.region r off) (.maskOther m other) pad) v := by
  obtain ⟨oths, hoth⟩ := OpStruct.of_pureTotal_nil (A := A) (s := s₁) hpoth
  exact OpStruct.load_region_maskOther hoff hm hoth hRead

/-- Unmasked load from a region, reading only inside `A`. -/
private theorem OpStruct.load_region_none {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh} {pad : PaddingOption}
    {offs : Tile .nat sh}
    (hoff : OpStruct A s₁ off offs)
    (hRead : ∀ i, A (Region.cast r, offs.data i)) :
    ∃ v, OpStruct A s₁ (.load d (.region r off) .none pad) v := by
  refine ⟨⟨fun i => s₁.readMemValue d (Region.cast r) (offs.data i)⟩, ?_, ?_⟩
  · simp [evalOp, hoff.1]
  · intro s₂ hAg
    simp only [evalOp, hoff.2 s₂ hAg, bind, Option.bind_some, ↓reduceIte]
    congr 1; apply Tile.ext; intro i
    exact (BlockState.readMemValue_congr d (hAg.mem (hRead i))).symm

/-- Masked load with `other` from a pointer tile, reading only inside `A`. -/
private theorem OpStruct.load_ptr_maskOther {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {m : Op .bool sh} {other : Op d sh} {pad : PaddingOption}
    {ptrs : Tile .ptr sh} {masks : Tile .bool sh} {oths : Tile d sh}
    (hptr : OpStruct A s₁ ptr ptrs) (hm : OpStruct A s₁ m masks) (hoth : OpStruct A s₁ other oths)
    (hRead : ∀ i, masks.data i = Bool.true → A (ptrs.data i)) :
    ∃ v, OpStruct A s₁ (.load d (.ptr ptr) (.maskOther m other) pad) v := by
  refine ⟨⟨fun i => if masks.data i then s₁.readMemValue d (ptrs.data i).1 (ptrs.data i).2 else oths.data i⟩,
    ?_, ?_⟩
  · simp [evalOp, hptr.1, hm.1, hoth.1]
  · intro s₂ hAg
    simp only [evalOp, hptr.2 s₂ hAg, hm.2 s₂ hAg, hoth.2 s₂ hAg, bind, Option.bind_some, ↓reduceIte]
    congr 1; apply Tile.ext; intro i
    by_cases hi : masks.data i = Bool.true
    · simp only [hi, ↓reduceIte]
      exact (BlockState.readMemValue_congr d (hAg.mem (hRead i hi))).symm
    · simp [hi]

/-- Masked load with pure constant `other` from a pointer tile, reading only inside `A`. -/
private theorem OpStruct.load_ptr_maskOther_pure {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {m : Op .bool sh} {other : Op d sh} {pad : PaddingOption}
    {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    (hptr : OpStruct A s₁ ptr ptrs) (hm : OpStruct A s₁ m masks)
    (hpoth : opPureTotal [] other = Bool.true)
    (hRead : ∀ i, masks.data i = Bool.true → A (ptrs.data i)) :
    ∃ v, OpStruct A s₁ (.load d (.ptr ptr) (.maskOther m other) pad) v := by
  obtain ⟨oths, hoth⟩ := OpStruct.of_pureTotal_nil (A := A) (s := s₁) hpoth
  exact OpStruct.load_ptr_maskOther hptr hm hoth hRead

/-- Unmasked load from a pointer tile, reading only inside `A`. -/
private theorem OpStruct.load_ptr_none {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {pad : PaddingOption}
    {ptrs : Tile .ptr sh}
    (hptr : OpStruct A s₁ ptr ptrs)
    (hRead : ∀ i, A (ptrs.data i)) :
    ∃ v, OpStruct A s₁ (.load d (.ptr ptr) .none pad) v := by
  refine ⟨⟨fun i => s₁.readMemValue d (ptrs.data i).1 (ptrs.data i).2⟩, ?_, ?_⟩
  · simp [evalOp, hptr.1]
  · intro s₂ hAg
    simp only [evalOp, hptr.2 s₂ hAg, bind, Option.bind_some, ↓reduceIte]
    congr 1; apply Tile.ext; intro i
    exact (BlockState.readMemValue_congr d (hAg.mem (hRead i))).symm

/-- Unmasked load from a block pointer with boundary check, reading only inside `A`. -/
private theorem OpStruct.load_blockPtr_none {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {ptr : Op .blockPtr sh} {bc : List Nat} {pad : PaddingOption}
    {ptrs : Tile .blockPtr sh}
    (hptr : OpStruct A s₁ ptr ptrs)
    (hRead : ∀ i, (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true →
      A ((ptrs.data i).region, (ptrs.data i).address (TileShape.indexToList sh i))) :
    ∃ v, OpStruct A s₁ (.load d (.blockPtr ptr bc) .none pad) v := by
  refine ⟨⟨fun i =>
    let bp := ptrs.data i
    let idx := TileShape.indexToList sh i
    if bp.inBounds idx bc then s₁.readMemValue d bp.region (bp.address idx)
    else s₁.paddingValue d pad bp.region (bp.address idx)⟩, ?_, ?_⟩
  · simp [evalOp, hptr.1]
  · intro s₂ hAg
    simp only [evalOp, hptr.2 s₂ hAg, bind, Option.bind_some]
    congr 1; apply Tile.ext; intro i
    by_cases hi : (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true
    · simp only [hi, ↓reduceIte]
      exact (BlockState.readMemValue_congr d (hAg.mem (hRead i hi))).symm
    · simp only [hi, Bool.false_eq_true, ↓reduceIte]
      have hu := hAg.undef
      cases pad <;> cases d <;> simp [BlockState.paddingValue, BlockState.unspecifiedValue, hu]

/-! ### Statement-Level Structural Combinators -/

/-- Step a single `.assign` using an `OpStruct` derivation. -/
private theorem ExecStruct.assign_op {W A : WriteFootprint} {d sh} {n : RegName} {e : Op d sh}
    {s : BlockState} {v : Tile d sh} (h : OpStruct A s e v) :
    ExecStruct W A A [.assign d sh n e] s (fun t => t = s.setReg n d sh v) := by
  refine ⟨s.setReg n d sh v, ⟨?_, writeWithin_of_mem rfl, ?_⟩, rfl⟩
  · simp [stepStmts, stepStmt, h.1]
  · intro s₂ hAg
    exact ⟨s₂.setReg n d sh v, by simp [stepStmts, stepStmt, h.2 s₂ hAg], hAg.setReg n d sh v⟩

/-- Step a single `.assign` whose RHS is `opPureTotal S` (opaque FP value). -/
private theorem ExecStruct.assign_pureTotal {W A : WriteFootprint} {S : List RegKey}
    {d sh} {n : RegName} {e : Op d sh} {s : BlockState}
    (hS : RegsDef S s) (hp : opPureTotal S e = Bool.true) :
    ExecStruct W A A [.assign d sh n e] s (fun t => ∃ v, t = s.setReg n d sh v) := by
  obtain ⟨v, hv⟩ := evalOp_pureTotal_isSome hS e hp
  have hop := OpStruct.of_memFree (A := A) (opPureTotal_memFree S e hp) hv
  exact (ExecStruct.assign_op hop).weaken (fun _ h => h) (fun _ ht => ⟨v, ht⟩)

def isConstTrue : ∀ {d sh}, Op d sh → Bool
  | .bool, [], .constBool Bool.true => Bool.true
  | _, _, _ => Bool.false

private theorem evalOp_isConstTrue (c : Op .bool []) (s : BlockState)
    (h : isConstTrue c = Bool.true) : evalOp c s = some (Tile.scalar Bool.true) := by
  unfold isConstTrue at h
  split at h
  · simp [evalOp]
  · simp at h

/- Pure, memory-free, total block checker (preserves `mem`, `pids`, `numPids`, `undef`,
and every register named in `X`, updating the set of defined registers `S`). -/
mutual
def pureStmtOk (X : List RegName) (S : List RegKey) : Stmt → Option (List RegKey)
  | .assign d sh n e =>
      if !X.contains n && opPureTotal S e then
        some (⟨d, sh, n⟩ :: S.filter (fun k => k.name != n))
      else none
  | .ifThen c body =>
      if isConstTrue c then pureBlockOk X S body
      else if opPureTotal S c then
        match pureBlockOk X S body with
        | some Sb => if S.all (fun k => Sb.contains k) then some S else none
        | none => none
      else none
  | .ifThenElse c tb eb =>
      if opPureTotal S c then
        match pureBlockOk X S tb, pureBlockOk X S eb with
        | some St, some Se => if S.all (fun k => St.contains k && Se.contains k) then some S else none
        | _, _ => none
      else none
  | _ => none

def pureBlockOk (X : List RegName) (S : List RegKey) : List Stmt → Option (List RegKey)
  | [] => some S
  | st :: rest =>
      match pureStmtOk X S st with
      | some S' => pureBlockOk X S' rest
      | none => none
end

/-- `PurePost X S' s t`: `t` kept `mem`, `pids`, `numPids`, `undef`, every register in `X`,
and has every register in `S'` defined. -/
def PurePost (X : List RegName) (S' : List RegKey) (s t : BlockState) : Prop :=
  t.mem = s.mem ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef ∧
  (∀ n ∈ X, ∀ d sh, t.regs d sh n = s.regs d sh n) ∧
  RegsDef S' t

private theorem RegsDef.setReg_filter {S : List RegKey} {s : BlockState}
    (hS : RegsDef S s) {d sh} (n : RegName) (v : Tile d sh) :
    RegsDef (⟨d, sh, n⟩ :: S.filter (fun k => k.name != n)) (s.setReg n d sh v) := by
  intro k hk
  rcases List.mem_cons.mp hk with rfl | hk'
  · simp [BlockState.setReg_same]
  · simp only [List.mem_filter, bne_iff_ne, ne_eq] at hk'
    rw [BlockState.setReg_ne_name s n k.name d k.dtype sh k.shape v hk'.2]
    exact hS k hk'.1

private theorem PurePost.trans {X : List RegName} {S₁ S₂ : List RegKey} {a b c : BlockState}
    (h₁ : PurePost X S₁ a b) (h₂ : PurePost X S₂ b c) : PurePost X S₂ a c :=
  ⟨h₂.1.trans h₁.1, h₂.2.1.trans h₁.2.1, h₂.2.2.1.trans h₁.2.2.1, h₂.2.2.2.1.trans h₁.2.2.2.1,
   fun n hn d sh => (h₂.2.2.2.2.1 n hn d sh).trans (h₁.2.2.2.2.1 n hn d sh), h₂.2.2.2.2.2⟩

private theorem RegsDef.of_all_contains {S Sb : List RegKey} {t : BlockState}
    (hAll : S.all (fun k => Sb.contains k) = Bool.true) (hSb : RegsDef Sb t) : RegsDef S t := by
  intro k hk
  have hc := (List.all_eq_true.mp hAll) k hk
  simp only [List.contains_eq_mem, decide_eq_true_eq] at hc
  exact hSb k hc

mutual
private theorem pureStmtOk_sound (W A : WriteFootprint) (X : List RegName) :
    ∀ (st : Stmt) (S S' : List RegKey) (s : BlockState),
      RegsDef S s → pureStmtOk X S st = some S' →
      ExecStruct W A A [st] s (PurePost X S' s)
  | .assign d sh n e, S, S', s, hS, hok => by
      simp only [pureStmtOk] at hok
      split at hok
      · rename_i hc
        simp only [Option.some.injEq] at hok
        subst hok
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
        obtain ⟨v, hv⟩ := evalOp_pureTotal_isSome hS e hc.2
        have hop := OpStruct.of_memFree (A := A) (opPureTotal_memFree S e hc.2) hv
        refine (ExecStruct.assign_op hop).weaken (fun _ h => h) ?_
        rintro t rfl
        refine ⟨rfl, rfl, rfl, rfl, fun m hm d' sh' => ?_, hS.setReg_filter n v⟩
        have hne : m ≠ n := by rintro rfl; simp [hm] at hc
        exact BlockState.setReg_ne_name s n m d d' sh sh' v hne
      · simp at hok
  | .ifThen c body, S, S', s, hS, hok => by
      simp only [pureStmtOk] at hok
      by_cases hct0 : isConstTrue c = Bool.true
      · simp only [hct0, ↓reduceIte] at hok
        have hvc : evalOp c s = some (Tile.scalar Bool.true) := evalOp_isConstTrue c s hct0
        obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hPost⟩ := pureBlockOk_sound W A X body S S' s hS hok
        refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hvc, hEx], hW, fun s₂ hAg => ?_⟩, hPost⟩
        have hvc₂ : evalOp c s₂ = some (Tile.scalar Bool.true) := evalOp_isConstTrue c s₂ hct0
        obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
        exact ⟨t₂, by simp [stepStmts, stepStmt, hvc₂, hEx₂], hAg₂⟩
      · have hct0f : isConstTrue c = Bool.false := Bool.eq_false_iff.mpr hct0
        simp only [hct0f, Bool.false_eq_true, ↓reduceIte] at hok
        split at hok
        · rename_i hc
          cases hb : pureBlockOk X S body with
          | none => simp [hb] at hok
          | some Sb =>
            simp only [hb] at hok
            split at hok
            · rename_i hAll
              simp only [Option.some.injEq] at hok; subst hok
              obtain ⟨vc, hvc⟩ := evalOp_pureTotal_isSome hS c hc
              have hcmf := opPureTotal_memFree S c hc
              by_cases hct : vc.data PUnit.unit = Bool.true
              · obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hPost⟩ := pureBlockOk_sound W A X body S Sb s hS hb
                refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hvc, hct, hEx], hW, fun s₂ hAg => ?_⟩, ?_⟩
                · have hvc₂ := (evalOp_memFree_eq hAg.regs hAg.pids hAg.numPids c hcmf).trans hvc
                  obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
                  exact ⟨t₂, by simp [stepStmts, stepStmt, hvc₂, hct, hEx₂], hAg₂⟩
                · exact ⟨hPost.1, hPost.2.1, hPost.2.2.1, hPost.2.2.2.1, hPost.2.2.2.2.1,
                    RegsDef.of_all_contains hAll hPost.2.2.2.2.2⟩
              · refine ⟨s, ⟨by simp [stepStmts, stepStmt, hvc, hct], writeWithin_refl W s, fun s₂ hAg => ?_⟩,
                  ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, hS⟩⟩
                have hvc₂ := (evalOp_memFree_eq hAg.regs hAg.pids hAg.numPids c hcmf).trans hvc
                exact ⟨s₂, by simp [stepStmts, stepStmt, hvc₂, hct], hAg⟩
            · simp at hok
        · simp at hok
  | .ifThenElse c tb eb, S, S', s, hS, hok => by
      simp only [pureStmtOk] at hok
      split at hok
      · rename_i hc
        cases ht : pureBlockOk X S tb with
        | none => simp [ht] at hok
        | some St =>
          cases he : pureBlockOk X S eb with
          | none => simp [ht, he] at hok
          | some Se =>
            simp only [ht, he] at hok
            split at hok
            · rename_i hAll
              simp only [Option.some.injEq] at hok; subst hok
              have hAllT : S.all (fun k => St.contains k) = Bool.true := by
                rw [List.all_eq_true]; intro k hk
                exact (Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hAll k hk)).1
              have hAllE : S.all (fun k => Se.contains k) = Bool.true := by
                rw [List.all_eq_true]; intro k hk
                exact (Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hAll k hk)).2
              obtain ⟨vc, hvc⟩ := evalOp_pureTotal_isSome hS c hc
              have hcmf := opPureTotal_memFree S c hc
              by_cases hct : vc.data PUnit.unit = Bool.true
              · obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hPost⟩ := pureBlockOk_sound W A X tb S St s hS ht
                refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hvc, hct, hEx], hW, fun s₂ hAg => ?_⟩, ?_⟩
                · have hvc₂ := (evalOp_memFree_eq hAg.regs hAg.pids hAg.numPids c hcmf).trans hvc
                  obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
                  exact ⟨t₂, by simp [stepStmts, stepStmt, hvc₂, hct, hEx₂], hAg₂⟩
                · exact ⟨hPost.1, hPost.2.1, hPost.2.2.1, hPost.2.2.2.1, hPost.2.2.2.2.1,
                    RegsDef.of_all_contains hAllT hPost.2.2.2.2.2⟩
              · obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hPost⟩ := pureBlockOk_sound W A X eb S Se s hS he
                refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hvc, hct, hEx], hW, fun s₂ hAg => ?_⟩, ?_⟩
                · have hvc₂ := (evalOp_memFree_eq hAg.regs hAg.pids hAg.numPids c hcmf).trans hvc
                  obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
                  exact ⟨t₂, by simp [stepStmts, stepStmt, hvc₂, hct, hEx₂], hAg₂⟩
                · exact ⟨hPost.1, hPost.2.1, hPost.2.2.1, hPost.2.2.2.1, hPost.2.2.2.2.1,
                    RegsDef.of_all_contains hAllE hPost.2.2.2.2.2⟩
            · simp at hok
      · simp at hok
  | .store .., _, _, _, _, hok => by simp [pureStmtOk] at hok
  | .atomicAdd .., _, _, _, _, hok => by simp [pureStmtOk] at hok
  | .atomicRMW .., _, _, _, _, hok => by simp [pureStmtOk] at hok
  | .forLoop .., _, _, _, _, hok => by simp [pureStmtOk] at hok
  | .forRange .., _, _, _, _, hok => by simp [pureStmtOk] at hok
  | .forRangeDyn .., _, _, _, _, hok => by simp [pureStmtOk] at hok
  | .forRangeInt .., _, _, _, _, hok => by simp [pureStmtOk] at hok

private theorem pureBlockOk_sound (W A : WriteFootprint) (X : List RegName) :
    ∀ (l : List Stmt) (S S' : List RegKey) (s : BlockState),
      RegsDef S s → pureBlockOk X S l = some S' →
      ExecStruct W A A l s (PurePost X S' s)
  | [], S, S', s, hS, hok => by
      simp only [pureBlockOk, Option.some.injEq] at hok
      subst hok
      exact ExecStruct.nil ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, hS⟩ (fun _ h => h)
  | st :: rest, S, S', s, hS, hok => by
      simp only [pureBlockOk] at hok
      cases hs : pureStmtOk X S st with
      | none => simp [hs] at hok
      | some Sm =>
        simp only [hs] at hok
        refine ExecStruct.cons (pureStmtOk_sound W A X st S Sm s hS hs) (fun m hm => ?_)
        exact (pureBlockOk_sound W A X rest Sm S' m hm.2.2.2.2.2 hok).weaken
          (fun _ h => h) (fun t ht => hm.trans ht)
end

/-! ### Store, Branch, and Loop Combinators -/

/-- Structural rule for a masked region store. -/
private theorem ExecStruct.store_region_mask {W A₀ A₁ : WriteFootprint}
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {val : Op d sh} {m : Op .bool sh} {s : BlockState}
    {offs : Tile .nat sh} {v : Tile d sh} {masks : Tile .bool sh}
    (hoff : OpStruct A₀ s off offs) (hv : OpStruct A₀ s val v) (hm : OpStruct A₀ s m masks)
    (hWithin : ∀ i, masks.data i = Bool.true → W (Region.cast r, offs.data i))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh, masks.data i = Bool.true ∧ Region.cast r = reg ∧ offs.data i = o) :
    ExecStruct W A₀ A₁ [.store d sh (.region r off) val (.mask m)] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  have hfold := foldl_writeMemTyped_struct d W A₀ A₁
    (fun _ => Region.cast r) (fun i => offs.data i) (fun i => v.data i) (fun i => masks.data i)
    hWithin hGrow s
  have hnm := foldl_writeMemTyped_nonmem d
    (fun _ => Region.cast r) (fun i => offs.data i) (fun i => v.data i) (fun i => masks.data i)
    (TileShape.allIndices sh) s
  refine ⟨_, ⟨?_, hfold.1, ?_⟩, hnm⟩
  · simp [stepStmts, stepStmt, hoff.1, hv.1, hm.1]
  · intro s₂ hAg
    refine ⟨_, by simp [stepStmts, stepStmt, hoff.2 s₂ hAg, hv.2 s₂ hAg, hm.2 s₂ hAg], hfold.2 s₂ hAg⟩

private theorem ExecStruct.store_region_mask_pure {W A₀ A₁ : WriteFootprint}
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {val : Op d sh} {m : Op .bool sh} {s : BlockState}
    {S : List RegKey} {offs : Tile .nat sh} {masks : Tile .bool sh}
    (hoff : OpStruct A₀ s off offs)
    (hS : ∀ rk ∈ S, (s.regs rk.dtype rk.shape rk.name).isSome = Bool.true)
    (hPure : opPureTotal S val = Bool.true)
    (hm : OpStruct A₀ s m masks)
    (hWithin : ∀ i, masks.data i = Bool.true → W (Region.cast r, offs.data i))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh, masks.data i = Bool.true ∧ Region.cast r = reg ∧ offs.data i = o) :
    ExecStruct W A₀ A₁ [.store d sh (.region r off) val (.mask m)] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  obtain ⟨v, hv⟩ := OpStruct.of_pureTotal hS hPure (A := A₀)
  exact ExecStruct.store_region_mask hoff hv hm hWithin hGrow

/-- Structural rule for a masked pointer store. -/
private theorem ExecStruct.store_ptr_mask {W A₀ A₁ : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {val : Op d sh} {m : Op .bool sh} {s : BlockState}
    {ptrs : Tile .ptr sh} {v : Tile d sh} {masks : Tile .bool sh}
    (hptr : OpStruct A₀ s ptr ptrs) (hv : OpStruct A₀ s val v) (hm : OpStruct A₀ s m masks)
    (hWithin : ∀ i, masks.data i = Bool.true → W (ptrs.data i))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh, masks.data i = Bool.true ∧ (ptrs.data i).1 = reg ∧ (ptrs.data i).2 = o) :
    ExecStruct W A₀ A₁ [.store d sh (.ptr ptr) val (.mask m)] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  have hfold := foldl_writeMemTyped_struct d W A₀ A₁
    (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2) (fun i => v.data i) (fun i => masks.data i)
    hWithin hGrow s
  have hnm := foldl_writeMemTyped_nonmem d
    (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2) (fun i => v.data i) (fun i => masks.data i)
    (TileShape.allIndices sh) s
  refine ⟨_, ⟨?_, hfold.1, ?_⟩, hnm⟩
  · simp [stepStmts, stepStmt, hptr.1, hv.1, hm.1]
  · intro s₂ hAg
    refine ⟨_, by simp [stepStmts, stepStmt, hptr.2 s₂ hAg, hv.2 s₂ hAg, hm.2 s₂ hAg], hfold.2 s₂ hAg⟩

/-- Structural rule for an unmasked pointer store. -/
private theorem ExecStruct.store_ptr_none {W A₀ A₁ : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {val : Op d sh} {s : BlockState}
    {ptrs : Tile .ptr sh} {v : Tile d sh}
    (hptr : OpStruct A₀ s ptr ptrs) (hv : OpStruct A₀ s val v)
    (hWithin : ∀ i, W (ptrs.data i))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh, (ptrs.data i).1 = reg ∧ (ptrs.data i).2 = o) :
    ExecStruct W A₀ A₁ [.store d sh (.ptr ptr) val .none] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  have hfold := foldl_writeMemTyped_struct d W A₀ A₁
    (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2) (fun i => v.data i) (fun _ => Bool.true)
    (fun i _ => hWithin i)
    (fun reg o h => (hGrow reg o h).imp_right fun ⟨i, h1, h2⟩ => ⟨i, rfl, h1, h2⟩) s
  have hnm := foldl_writeMemTyped_nonmem d
    (fun i => (ptrs.data i).1) (fun i => (ptrs.data i).2) (fun i => v.data i) (fun _ => Bool.true)
    (TileShape.allIndices sh) s
  refine ⟨_, ⟨?_, hfold.1, ?_⟩, hnm⟩
  · simp [stepStmts, stepStmt, hptr.1, hv.1]
  · intro s₂ hAg
    refine ⟨_, by simp [stepStmts, stepStmt, hptr.2 s₂ hAg, hv.2 s₂ hAg], hfold.2 s₂ hAg⟩

/-- Structural rule for an unmasked block-pointer store with `boundary_check`. -/
private theorem ExecStruct.store_blockPtr_none {W A₀ A₁ : WriteFootprint}
    {d : TileDType} {sh : TileShape} {ptr : Op .blockPtr sh} {bc : List Nat}
    {val : Op d sh} {s : BlockState}
    {ptrs : Tile .blockPtr sh} {v : Tile d sh}
    (hptr : OpStruct A₀ s ptr ptrs) (hv : OpStruct A₀ s val v)
    (hWithin : ∀ i, (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true →
      W ((ptrs.data i).region, (ptrs.data i).address (TileShape.indexToList sh i)))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh,
        (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true ∧
        (ptrs.data i).region = reg ∧
        (ptrs.data i).address (TileShape.indexToList sh i) = o) :
    ExecStruct W A₀ A₁ [.store d sh (.blockPtr ptr bc) val .none] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  have hfold := foldl_writeMemTyped_struct d W A₀ A₁
    (fun i => (ptrs.data i).region)
    (fun i => (ptrs.data i).address (TileShape.indexToList sh i))
    (fun i => v.data i)
    (fun i => (ptrs.data i).inBounds (TileShape.indexToList sh i) bc)
    hWithin hGrow s
  have hnm := foldl_writeMemTyped_nonmem d
    (fun i => (ptrs.data i).region)
    (fun i => (ptrs.data i).address (TileShape.indexToList sh i))
    (fun i => v.data i)
    (fun i => (ptrs.data i).inBounds (TileShape.indexToList sh i) bc)
    (TileShape.allIndices sh) s
  refine ⟨_, ⟨?_, hfold.1, ?_⟩, hnm⟩
  · simp [stepStmts, stepStmt, hptr.1, hv.1]
  · intro s₂ hAg
    refine ⟨_, by simp [stepStmts, stepStmt, hptr.2 s₂ hAg, hv.2 s₂ hAg], hfold.2 s₂ hAg⟩

/-- Structural rule for an unmasked pointer store with pure RHS `val` checked via `opPureTotal`. -/
private theorem ExecStruct.store_ptr_none_pure {W A₀ A₁ : WriteFootprint} {S : List RegKey}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {val : Op d sh} {s : BlockState} {ptrs : Tile .ptr sh}
    (hptr : OpStruct A₀ s ptr ptrs)
    (hS : RegsDef S s) (hp : opPureTotal S val = Bool.true)
    (hWithin : ∀ i, W (ptrs.data i))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh, (ptrs.data i).1 = reg ∧ (ptrs.data i).2 = o) :
    ExecStruct W A₀ A₁ [.store d sh (.ptr ptr) val .none] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  obtain ⟨v, hv⟩ := OpStruct.of_pureTotal (A := A₀) hS hp
  exact ExecStruct.store_ptr_none hptr hv hWithin hGrow

/-- Structural rule for a masked pointer store with pure RHS `val` checked via `opPureTotal`. -/
private theorem ExecStruct.store_ptr_mask_pure {W A₀ A₁ : WriteFootprint} {S : List RegKey}
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {val : Op d sh} {m : Op .bool sh} {s : BlockState}
    {ptrs : Tile .ptr sh} {masks : Tile .bool sh}
    (hptr : OpStruct A₀ s ptr ptrs) (hS : RegsDef S s) (hp : opPureTotal S val = Bool.true)
    (hm : OpStruct A₀ s m masks)
    (hWithin : ∀ i, masks.data i = Bool.true → W (ptrs.data i))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh, masks.data i = Bool.true ∧ (ptrs.data i).1 = reg ∧ (ptrs.data i).2 = o) :
    ExecStruct W A₀ A₁ [.store d sh (.ptr ptr) val (.mask m)] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  obtain ⟨v, hv⟩ := OpStruct.of_pureTotal (A := A₀) hS hp
  exact ExecStruct.store_ptr_mask hptr hv hm hWithin hGrow

/-- Structural rule for an unmasked block-pointer store with pure RHS `val` checked via `opPureTotal`. -/
private theorem ExecStruct.store_blockPtr_none_pure {W A₀ A₁ : WriteFootprint} {S : List RegKey}
    {d : TileDType} {sh : TileShape} {ptr : Op .blockPtr sh} {bc : List Nat}
    {val : Op d sh} {s : BlockState} {ptrs : Tile .blockPtr sh}
    (hptr : OpStruct A₀ s ptr ptrs)
    (hS : RegsDef S s) (hp : opPureTotal S val = Bool.true)
    (hWithin : ∀ i, (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true →
      W ((ptrs.data i).region, (ptrs.data i).address (TileShape.indexToList sh i)))
    (hGrow : ∀ reg o, A₁ (reg, o) →
      A₀ (reg, o) ∨ ∃ i : TileIndex sh,
        (ptrs.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true ∧
        (ptrs.data i).region = reg ∧
        (ptrs.data i).address (TileShape.indexToList sh i) = o) :
    ExecStruct W A₀ A₁ [.store d sh (.blockPtr ptr bc) val .none] s
      (fun t => t.regs = s.regs ∧ t.pids = s.pids ∧ t.numPids = s.numPids ∧ t.undef = s.undef) := by
  obtain ⟨v, hv⟩ := OpStruct.of_pureTotal (A := A₀) hS hp
  exact ExecStruct.store_blockPtr_none hptr hv hWithin hGrow

/-- Structural rule for `.ifThen` when the condition evaluates identically to `b`. -/
private theorem ExecStruct.ifThen {W A₀ A₁ : WriteFootprint} {cond : Op .bool []}
    {body : List Stmt} {s : BlockState} {b : Bool} {P : BlockState → Prop}
    (hc : OpStruct A₀ s cond (Tile.scalar b))
    (hBranch : if b = Bool.true then ExecStruct W A₀ A₁ body s P else (P s ∧ ∀ a, A₁ a → A₀ a)) :
    ExecStruct W A₀ A₁ [.ifThen cond body] s P := by
  cases b with
  | «false» =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hBranch
    refine ⟨s, ⟨by simp [stepStmts, stepStmt, hc.1], writeWithin_refl W s, fun s₂ hAg => ?_⟩, hBranch.1⟩
    exact ⟨s₂, by simp [stepStmts, stepStmt, hc.2 s₂ hAg], agreeOn_mono hAg (fun r o h => hBranch.2 (r, o) h)⟩
  | «true» =>
    simp only [↓reduceIte] at hBranch
    obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hP⟩ := hBranch
    refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hc.1, hEx], hW, fun s₂ hAg => ?_⟩, hP⟩
    obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
    exact ⟨t₂, by simp [stepStmts, stepStmt, hc.2 s₂ hAg, hEx₂], hAg₂⟩

/-- Step a single `.assign` with an existential `OpStruct` derivation. -/
private theorem ExecStruct.assign_op_ex {W A : WriteFootprint} {d sh} {n : RegName}
    {e : Op d sh} {s : BlockState} {P : BlockState → Prop}
    (h : ∃ v, OpStruct A s e v)
    (hP : ∀ v, P (s.setReg n d sh v)) :
    ExecStruct W A A [.assign d sh n e] s P := by
  obtain ⟨v, hv⟩ := h
  exact (ExecStruct.assign_op hv).weaken (fun _ h => h) (fun _ ht => ht ▸ hP v)

/-- Step a single `.assign` with an existential `OpStruct` derivation directly into a continuation. -/
private theorem ExecStruct.cons_assign_op_ex {W A₀ A₁ : WriteFootprint} {d sh} {n : RegName}
    {e : Op d sh} {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (h : ∃ v, OpStruct A₀ s e v)
    (hRest : ∀ v, ExecStruct W A₀ A₁ rest (s.setReg n d sh v) Q) :
    ExecStruct W A₀ A₁ (.assign d sh n e :: rest) s Q := by
  obtain ⟨v, hv⟩ := h
  exact ExecStruct.cons (ExecStruct.assign_op hv) (fun _ ht => ht ▸ hRest v)

/-- Step a single `.assign` whose RHS is `opPureTotal S` directly into a continuation. -/
private theorem ExecStruct.cons_assign_pureTotal {W A₀ A₁ : WriteFootprint} {S : List RegKey}
    {d sh} {n : RegName} {e : Op d sh} {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hS : RegsDef S s) (hp : opPureTotal S e = Bool.true)
    (hRest : ∀ v, ExecStruct W A₀ A₁ rest (s.setReg n d sh v) Q) :
    ExecStruct W A₀ A₁ (.assign d sh n e :: rest) s Q :=
  ExecStruct.cons (ExecStruct.assign_pureTotal hS hp) (fun _ ⟨v, ht⟩ => ht ▸ hRest v)

/-- Two-statement hoisted nested load (`tmp := eLoad; dst := ePost(tmp)`) followed by `rest`. -/
private theorem ExecStruct.cons_hoisted_load {W A B : WriteFootprint} {d₁ d₂ sh₁ sh₂}
    {tmp dst : RegName} {eLoad : Op d₁ sh₁} {ePost : Op d₂ sh₂}
    {rest : List Stmt} {s : BlockState} {P : BlockState → Prop}
    (S : List RegKey := [])
    (hLoad : ∃ v, OpStruct A s eLoad v)
    (hS : ∀ rk ∈ S, (s.regs rk.dtype rk.shape rk.name).isSome = Bool.true)
    (hPure : opPureTotal (⟨d₁, sh₁, tmp⟩ :: S) ePost = Bool.true)
    (hRest : ∀ (v₁ : Tile d₁ sh₁) (v₂ : Tile d₂ sh₂),
      ExecStruct W A B rest ((s.setReg tmp d₁ sh₁ v₁).setReg dst d₂ sh₂ v₂) P)
    (hDisj : ∀ rk ∈ S, rk.name ≠ tmp := by simp) :
    ExecStruct W A B (.assign d₁ sh₁ tmp eLoad :: .assign d₂ sh₂ dst ePost :: rest) s P := by
  refine ExecStruct.cons_assign_op_ex hLoad (fun v₁ => ?_)
  refine ExecStruct.cons_assign_pureTotal (S := ⟨d₁, sh₁, tmp⟩ :: S) (fun rk hrk => ?_) hPure
    (fun v₂ => hRest v₁ v₂)
  rcases List.mem_cons.mp hrk with rfl | hmem
  · simp [BlockState.setReg_same]
  · simpa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hDisj rk hmem)] using hS rk hmem

/-- Tail two-statement hoisted nested load (`[tmp := eLoad, dst := ePost(tmp)]`). -/
private theorem ExecStruct.hoisted_load {W A : WriteFootprint} {d₁ d₂ sh₁ sh₂}
    {tmp dst : RegName} {eLoad : Op d₁ sh₁} {ePost : Op d₂ sh₂}
    {s : BlockState} {P : BlockState → Prop}
    (S : List RegKey := [])
    (hLoad : ∃ v, OpStruct A s eLoad v)
    (hS : ∀ rk ∈ S, (s.regs rk.dtype rk.shape rk.name).isSome = Bool.true)
    (hPure : opPureTotal (⟨d₁, sh₁, tmp⟩ :: S) ePost = Bool.true)
    (hP : ∀ (v₁ : Tile d₁ sh₁) (v₂ : Tile d₂ sh₂),
      P ((s.setReg tmp d₁ sh₁ v₁).setReg dst d₂ sh₂ v₂))
    (hDisj : ∀ rk ∈ S, rk.name ≠ tmp := by simp) :
    ExecStruct W A A [.assign d₁ sh₁ tmp eLoad, .assign d₂ sh₂ dst ePost] s P :=
  ExecStruct.cons_hoisted_load S hLoad hS hPure (fun v₁ v₂ => ExecStruct.nil (hP v₁ v₂) (fun _ h => h)) hDisj

private theorem stepStmts_append : ∀ (l₁ l₂ : List Stmt) (s : BlockState),
    stepStmts (l₁ ++ l₂) s = (stepStmts l₁ s).bind (stepStmts l₂)
  | [], _, _ => by simp [stepStmts]
  | st :: r, l₂, s => by
      simp only [List.cons_append, stepStmts]
      cases stepStmt st s with
      | none => rfl
      | some m => exact stepStmts_append r l₂ m

private theorem OpStruct.of_memFree_ex {A : WriteFootprint} {s₁ : BlockState}
    {d : TileDType} {sh : TileShape} {e : Op d sh}
    (hmf : opMemFree e = Bool.true) (heval : (evalOp e s₁).isSome = Bool.true) :
    ∃ v, OpStruct A s₁ e v := by
  cases h : evalOp e s₁ with
  | none => simp [h] at heval
  | some v => exact ⟨v, OpStruct.of_memFree hmf h⟩

/-- Flatten `.ifThen (.constBool true) body :: rest` (tuple-assignment blocks) into `body ++ rest`. -/
private theorem ExecStruct.flatten_ifThen_true {W A₀ A₁ : WriteFootprint} {body rest : List Stmt}
    {s : BlockState} {P : BlockState → Prop}
    (h : ExecStruct W A₀ A₁ (body ++ rest) s P) :
    ExecStruct W A₀ A₁ (.ifThen (.constBool Bool.true) body :: rest) s P := by
  obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hP⟩ := h
  refine ⟨t₁, ⟨?_, hW, fun s₂ hAg => ?_⟩, hP⟩
  · rw [stepStmts_append] at hEx
    rw [stepStmts, stepStmt]
    simp only [evalOp, Tile.scalar_data, ↓reduceIte]
    cases h1 : stepStmts body s <;> simp [h1] at hEx ⊢
    exact hEx
  · obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
    refine ⟨t₂, ?_, hAg₂⟩
    rw [stepStmts_append] at hEx₂
    rw [stepStmts, stepStmt]
    simp only [evalOp, Tile.scalar_data, ↓reduceIte]
    cases h1 : stepStmts body s₂ <;> simp [h1] at hEx₂ ⊢
    exact hEx₂

/-- Structural rule for `.ifThen (.constBool true) body` (tuple-assignment blocks). -/
private theorem ExecStruct.ifThen_true {W A₀ A₁ : WriteFootprint} {body : List Stmt}
    {s : BlockState} {P : BlockState → Prop}
    (hBody : ExecStruct W A₀ A₁ body s P) :
    ExecStruct W A₀ A₁ [.ifThen (.constBool Bool.true) body] s P :=
  ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (by simp [opMemFree]) (by simp [evalOp])) hBody

/-- Structural rule for `.ifThenElse` when the condition evaluates identically to `b`. -/
private theorem ExecStruct.ifThenElse {W A₀ A₁ : WriteFootprint} {cond : Op .bool []}
    {tb eb : List Stmt} {s : BlockState} {b : Bool} {P : BlockState → Prop}
    (hc : OpStruct A₀ s cond (Tile.scalar b))
    (hBranch : if b = Bool.true then ExecStruct W A₀ A₁ tb s P else ExecStruct W A₀ A₁ eb s P) :
    ExecStruct W A₀ A₁ [.ifThenElse cond tb eb] s P := by
  cases b with
  | «false» =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hBranch
    obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hP⟩ := hBranch
    refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hc.1, hEx], hW, fun s₂ hAg => ?_⟩, hP⟩
    obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
    exact ⟨t₂, by simp [stepStmts, stepStmt, hc.2 s₂ hAg, hEx₂], hAg₂⟩
  | «true» =>
    simp only [↓reduceIte] at hBranch
    obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hP⟩ := hBranch
    refine ⟨t₁, ⟨by simp [stepStmts, stepStmt, hc.1, hEx], hW, fun s₂ hAg => ?_⟩, hP⟩
    obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
    exact ⟨t₂, by simp [stepStmts, stepStmt, hc.2 s₂ hAg, hEx₂], hAg₂⟩

/-- Structural rule for `.forLoop idx n body` with loop invariant `Inv` and growing agreed set `A`. -/
private theorem ExecStruct.forLoop {W : WriteFootprint} {idx : RegName} {n : Nat}
    {body : List Stmt} {A : Nat → WriteFootprint} {Inv : Nat → BlockState → Prop}
    {s : BlockState}
    (hInit : Inv 0 s)
    (hStep : ∀ k, k < n → ∀ st, Inv k st →
      ExecStruct W (A k) (A (k + 1)) body (st.setReg idx .nat [] (Tile.scalar k)) (Inv (k + 1))) :
    ExecStruct W (A 0) (A n) [.forLoop idx n body] s (Inv n) := by
  have hAux : ∀ rem cur, cur + rem = n → ∀ st, Inv cur st →
      ∃ t₁, stepForLoopAux idx cur n body st = some t₁ ∧
        BlockState.WriteWithin W st t₁ ∧
        (∀ st₂, st.AgreeOn (fun r o => A cur (r, o)) st₂ →
          ∃ t₂, stepForLoopAux idx cur n body st₂ = some t₂ ∧
            t₁.AgreeOn (fun r o => A n (r, o)) t₂) ∧
        Inv n t₁ := by
    intro rem
    induction rem with
    | zero =>
      intro cur hEq st hInv
      have hcn : cur = n := by omega
      subst hcn
      refine ⟨st, by rw [stepForLoopAux.step_ge (by omega)], writeWithin_refl W st, ?_, hInv⟩
      intro st₂ hAg
      exact ⟨st₂, by rw [stepForLoopAux.step_ge (by omega)], hAg⟩
    | succ rem ih =>
      intro cur hEq st hInv
      have hlt : cur < n := by omega
      obtain ⟨m₁, ⟨hEx₁, hW₁, hLoc₁⟩, hInvM⟩ := hStep cur hlt st hInv
      obtain ⟨t₁, hEx₂, hW₂, hLoc₂, hInvT⟩ := ih (cur + 1) (by omega) m₁ hInvM
      refine ⟨t₁, ?_, writeWithin_trans (writeWithin_of_mem rfl) (writeWithin_trans hW₁ hW₂), ?_, hInvT⟩
      · rw [stepForLoopAux.step_lt hlt, hEx₁]; exact hEx₂
      · intro st₂ hAg
        obtain ⟨m₂, hEx₁', hAgM⟩ := hLoc₁ (st₂.setReg idx .nat [] (Tile.scalar cur)) (hAg.setReg idx .nat [] _)
        obtain ⟨t₂, hEx₂', hAgT⟩ := hLoc₂ m₂ hAgM
        exact ⟨t₂, by rw [stepForLoopAux.step_lt hlt, hEx₁']; exact hEx₂', hAgT⟩
  obtain ⟨t₁, hEx, hW, hLoc, hInv⟩ := hAux n 0 (by omega) s hInit
  exact ⟨t₁, ⟨by simp [stepStmts, hEx], hW, fun s₂ hAg => by
    obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
    exact ⟨t₂, by simp [stepStmts, hEx₂], hAg₂⟩⟩, hInv⟩

/-- Structural rule for `.forRange idx start stop 1 body` (when `start ≤ stop`). -/
private theorem ExecStruct.forRange_one {W : WriteFootprint} {idx : RegName} {start stop : Nat}
    {body : List Stmt} {A : Nat → WriteFootprint} {Inv : Nat → BlockState → Prop}
    {s : BlockState} (hle : start ≤ stop)
    (hInit : Inv start s)
    (hStep : ∀ k, start ≤ k → k < stop → ∀ st, Inv k st →
      ExecStruct W (A k) (A (k + 1)) body (st.setReg idx .nat [] (Tile.scalar k)) (Inv (k + 1))) :
    ExecStruct W (A start) (A stop) [.forRange idx start stop 1 body] s (Inv stop) := by
  have hAux : ∀ rem cur, start ≤ cur → cur + rem = stop → ∀ st, Inv cur st →
      ∃ t₁, stepForRangeAux idx cur stop 1 body st = some t₁ ∧
        BlockState.WriteWithin W st t₁ ∧
        (∀ st₂, st.AgreeOn (fun r o => A cur (r, o)) st₂ →
          ∃ t₂, stepForRangeAux idx cur stop 1 body st₂ = some t₂ ∧
            t₁.AgreeOn (fun r o => A stop (r, o)) t₂) ∧
        Inv stop t₁ := by
    intro rem
    induction rem with
    | zero =>
      intro cur _ hEq st hInv
      have hcs : cur = stop := by omega
      subst hcs
      refine ⟨st, by rw [stepForRangeAux.step_ge (by omega) (by omega)], writeWithin_refl W st, ?_, hInv⟩
      intro st₂ hAg
      exact ⟨st₂, by rw [stepForRangeAux.step_ge (by omega) (by omega)], hAg⟩
    | succ rem ih =>
      intro cur hge hEq st hInv
      have hlt : cur < stop := by omega
      obtain ⟨m₁, ⟨hEx₁, hW₁, hLoc₁⟩, hInvM⟩ := hStep cur hge hlt st hInv
      obtain ⟨t₁, hEx₂, hW₂, hLoc₂, hInvT⟩ := ih (cur + 1) (by omega) (by omega) m₁ hInvM
      refine ⟨t₁, ?_, writeWithin_trans (writeWithin_of_mem rfl) (writeWithin_trans hW₁ hW₂), ?_, hInvT⟩
      · rw [stepForRangeAux.step_lt (by omega) hlt, hEx₁]; exact hEx₂
      · intro st₂ hAg
        obtain ⟨m₂, hEx₁', hAgM⟩ := hLoc₁ (st₂.setReg idx .nat [] (Tile.scalar cur)) (hAg.setReg idx .nat [] _)
        obtain ⟨t₂, hEx₂', hAgT⟩ := hLoc₂ m₂ hAgM
        exact ⟨t₂, by rw [stepForRangeAux.step_lt (by omega) hlt, hEx₁']; exact hEx₂', hAgT⟩
  obtain ⟨t₁, hEx, hW, hLoc, hInv⟩ := hAux (stop - start) start (le_refl _) (by omega) s hInit
  exact ⟨t₁, ⟨by simp [stepStmts, hEx], hW, fun s₂ hAg => by
    obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
    exact ⟨t₂, by simp [stepStmts, hEx₂], hAg₂⟩⟩, hInv⟩

/-- Structural rule for `.forRangeDyn idx startOp stopOp stepOp body` with stride 1 and `a ≤ b`. -/
private theorem ExecStruct.forRangeDyn_one {W : WriteFootprint} {idx : RegName}
    {startOp stopOp stepOp : Op .nat []} {body : List Stmt}
    {a b : Nat} {A : Nat → WriteFootprint} {Inv : Nat → BlockState → Prop}
    {s : BlockState} (hle : a ≤ b)
    (ha : OpStruct (A a) s startOp (Tile.scalar a))
    (hb : OpStruct (A a) s stopOp (Tile.scalar b))
    (hstep : OpStruct (A a) s stepOp (Tile.scalar 1))
    (hInit : Inv a s)
    (hBody : ∀ k, a ≤ k → k < b → ∀ st, Inv k st →
      ExecStruct W (A k) (A (k + 1)) body (st.setReg idx .nat [] (Tile.scalar k)) (Inv (k + 1))) :
    ExecStruct W (A a) (A b) [.forRangeDyn idx startOp stopOp stepOp body] s (Inv b) := by
  obtain ⟨t₁, ⟨hEx, hW, hLoc⟩, hInv⟩ :=
    ExecStruct.forRange_one (W := W) (idx := idx) (body := body) (A := A) (Inv := Inv) hle hInit hBody
  have hEx' : stepForRangeAux idx a b 1 body s = some t₁ := by
    rw [stepStmts] at hEx
    cases hs : stepForRangeAux idx a b 1 body s with
    | none => simp [hs] at hEx
    | some u =>
      simp only [stepStmt, hs, stepStmts, Option.some.injEq] at hEx
      rw [hEx]
  refine ⟨t₁, ⟨by simp [stepStmts, ha.1, hb.1, hstep.1, hEx'], hW, fun s₂ hAg => ?_⟩, hInv⟩
  obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
  have hEx₂' : stepForRangeAux idx a b 1 body s₂ = some t₂ := by
    rw [stepStmts] at hEx₂
    cases hs : stepForRangeAux idx a b 1 body s₂ with
    | none => simp [hs] at hEx₂
    | some u =>
      simp only [stepStmt, hs, stepStmts, Option.some.injEq] at hEx₂
      rw [hEx₂]
  exact ⟨t₂, by simp [stepStmts, ha.2 s₂ hAg, hb.2 s₂ hAg, hstep.2 s₂ hAg, hEx₂'], hAg₂⟩

/-- Structural rule for `.forRangeInt idx startOp stopOp stepOp body` with stride 1 and `a ≤ b`. -/
private theorem ExecStruct.forRangeInt_one {W : WriteFootprint} {idx : RegName}
    {startOp stopOp : Op .int []} {stepOp : Op .nat []} {body : List Stmt}
    {a b : Int} {A : Int → WriteFootprint} {Inv : Int → BlockState → Prop}
    {s : BlockState} (hle : a ≤ b)
    (ha : OpStruct (A a) s startOp (Tile.scalar a))
    (hb : OpStruct (A a) s stopOp (Tile.scalar b))
    (hstep : OpStruct (A a) s stepOp (Tile.scalar 1))
    (hInit : Inv a s)
    (hBody : ∀ k : Int, a ≤ k → k < b → ∀ st, Inv k st →
      ExecStruct W (A k) (A (k + 1)) body (st.setReg idx .int [] (Tile.scalar k)) (Inv (k + 1))) :
    ExecStruct W (A a) (A b) [.forRangeInt idx startOp stopOp stepOp body] s (Inv b) := by
  have hAux : ∀ rem : Nat, ∀ cur : Int, a ≤ cur → cur + (rem : Int) = b → ∀ st, Inv cur st →
      ∃ t₁, stepForRangeIntAux idx cur b 1 body st = some t₁ ∧
        BlockState.WriteWithin W st t₁ ∧
        (∀ st₂, st.AgreeOn (fun r o => A cur (r, o)) st₂ →
          ∃ t₂, stepForRangeIntAux idx cur b 1 body st₂ = some t₂ ∧
            t₁.AgreeOn (fun r o => A b (r, o)) t₂) ∧
        Inv b t₁ := by
    intro rem
    induction rem with
    | zero =>
      intro cur _ hEq st hInv
      have hcb : cur = b := by omega
      subst hcb
      refine ⟨st, by rw [stepForRangeIntAux.step_ge (by omega) (by omega)], writeWithin_refl W st, ?_, hInv⟩
      intro st₂ hAg
      exact ⟨st₂, by rw [stepForRangeIntAux.step_ge (by omega) (by omega)], hAg⟩
    | succ rem ih =>
      intro cur hge hEq st hInv
      have hlt : cur < b := by omega
      obtain ⟨m₁, ⟨hEx₁, hW₁, hLoc₁⟩, hInvM⟩ := hBody cur hge hlt st hInv
      obtain ⟨t₁, hEx₂, hW₂, hLoc₂, hInvT⟩ := ih (cur + 1) (by omega) (by omega) m₁ hInvM
      refine ⟨t₁, ?_, writeWithin_trans (writeWithin_of_mem rfl) (writeWithin_trans hW₁ hW₂), ?_, hInvT⟩
      · rw [stepForRangeIntAux.step_lt (by omega) hlt, hEx₁]; exact hEx₂
      · intro st₂ hAg
        obtain ⟨m₂, hEx₁', hAgM⟩ := hLoc₁ (st₂.setReg idx .int [] (Tile.scalar cur)) (hAg.setReg idx .int [] _)
        obtain ⟨t₂, hEx₂', hAgT⟩ := hLoc₂ m₂ hAgM
        exact ⟨t₂, by rw [stepForRangeIntAux.step_lt (by omega) hlt, hEx₁']; exact hEx₂', hAgT⟩
  obtain ⟨t₁, hEx, hW, hLoc, hInv⟩ := hAux (b - a).toNat a (le_refl _) (by omega) s hInit
  refine ⟨t₁, ⟨by simp [stepStmts, ha.1, hb.1, hstep.1, hEx], hW, fun s₂ hAg => ?_⟩, hInv⟩
  obtain ⟨t₂, hEx₂, hAg₂⟩ := hLoc s₂ hAg
  exact ⟨t₂, by simp [stepStmts, ha.2 s₂ hAg, hb.2 s₂ hAg, hstep.2 s₂ hAg, hEx₂], hAg₂⟩

/-- Convenience wrapper for running a `pureBlockOk`-certified prefix before `rest`. -/
private theorem ExecStruct.pureBlock {W A₀ A₁ : WriteFootprint} {X : List RegName}
    {S S' : List RegKey} {l rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hS : RegsDef S s) (hok : pureBlockOk X S l = some S')
    (hrest : ∀ m, PurePost X S' s m → ExecStruct W A₀ A₁ rest m Q) :
    ExecStruct W A₀ A₁ (l ++ rest) s Q :=
  ExecStruct.seq (pureBlockOk_sound W A₀ X l S S' s hS hok) hrest

/-! ### Common `evalOp` & `natRequire`/`intRequire` Helpers -/

@[local simp] private theorem evalOp_constInt_l (n : Int) (s : BlockState) :
    evalOp (.constInt n) s = some (Tile.scalar n) := by simp [evalOp]

@[local simp] private theorem evalOp_constBool_l (b : Bool) (s : BlockState) :
    evalOp (.constBool b) s = some (Tile.scalar b) := by simp [evalOp]

@[local simp] private theorem evalOp_castNatToInt_l {sh : TileShape} (e : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt e) s = (evalOp e s).bind (fun v => some ⟨fun i => Int.ofNat (v.data i)⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_castIntToNat_l {sh : TileShape} (e : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat e) s = (evalOp e s).bind (fun v => some ⟨fun i => (v.data i).toNat⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_ptrBase_l {d : TileDType} (r : Region d) (s : BlockState) :
    evalOp (.ptrBase r) s = some (Tile.scalar (Region.cast r, 0)) := by simp [evalOp]

private theorem evalOp_natRequire_eq {sh : TileShape} (c : Op .bool sh) (a : Op .nat sh)
    (s : BlockState) {vc : Tile .bool sh} {va : Tile .nat sh}
    (hc : evalOp c s = some vc) (ha : evalOp a s = some va)
    (hall : ∀ i, vc.data i = Bool.true) :
    evalOp (.natRequire c a) s = some va := by
  simp only [evalOp, hc, ha, bind, Option.bind_some, List.all_eq_true]
  exact if_pos (fun i _ => hall i)

private theorem evalOp_intRequire_eq {sh : TileShape} (c : Op .bool sh) (a : Op .int sh)
    (s : BlockState) {vc : Tile .bool sh} {va : Tile .int sh}
    (hc : evalOp c s = some vc) (ha : evalOp a s = some va)
    (hall : ∀ i, vc.data i = Bool.true) :
    evalOp (.intRequire c a) s = some va := by
  simp only [evalOp, hc, ha, bind, Option.bind_some, List.all_eq_true]
  exact if_pos (fun i _ => hall i)

private theorem int_tdiv_nat (a b : Nat) : Int.tdiv (a : Int) (b : Int) = ((a / b : Nat) : Int) := by
  rw [Int.tdiv_eq_ediv_of_nonneg (Int.natCast_nonneg a)]
  exact (Int.natCast_ediv a b).symm

private theorem int_tmod_nat (a b : Nat) : Int.tmod (a : Int) (b : Int) = ((a % b : Nat) : Int) := by
  rw [Int.tmod_eq_emod_of_nonneg (Int.natCast_nonneg a)]
  exact (Int.natCast_emod a b).symm

@[local simp] private theorem evalOp_boolNot_l {sh : TileShape} (a : Op .bool sh) (s : BlockState) :
    evalOp (.boolNot a) s = (do let va ← evalOp a s; some (Tile.uop (fun x : Bool => !x) va)) := by
  simp [evalOp]

private theorem int_cdiv_nat (a b : Nat) (hb : 0 < b) :
    Int.tdiv ((a : Int) + ((b : Int) - 1)) (b : Int) = (((a + b - 1) / b : Nat) : Int) := by
  have h1 : (a : Int) + ((b : Int) - 1) = ((a + b - 1 : Nat) : Int) := by omega
  rw [h1, int_tdiv_nat]

private theorem int_nat_sub_toNat {a b : Nat} (h : b ≤ a) :
    ((a : Int) - (b : Int)).toNat = a - b := by omega

private theorem min_int_nat (a b : Nat) :
    min (a : Int) (b : Int) = ((min a b : Nat) : Int) := by omega

private theorem RegsDef.of_eq {S : List RegKey} {s₁ s₂ : BlockState}
    (hS : RegsDef S s₁) (h : s₂.regs = s₁.regs) : RegsDef S s₂ := by
  intro k hk; rw [h]; exact hS k hk

private theorem RegsDef.sub {S₁ S₂ : List RegKey} {s : BlockState}
    (hS : RegsDef S₂ s) (hSub : ∀ k ∈ S₁, k ∈ S₂) : RegsDef S₁ s :=
  fun k hk => hS k (hSub k hk)

/-! ## Row 9: `diag_ssm_triton` (`DiagSsmTriton.forwardKernel`, `backwardKernel`, `complexForwardKernel`, `complexBackwardKernel`) -/

section DiagSsmTritonRow

open VeriTile.Bench.Repairs.DiagSsmTriton
open VeriTile.Bench.TritonBenchG.DiagSsmTriton.TypedSource

/-- Owned output cells of 1D program `pid0` in `diag_ssm_triton` forward (`y_ptr`). -/
def diagSsmFwdOwn (y_ptr : RegionName) (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fun a => a.1 = y_ptr ∧
    ∃ t : Nat, t < length ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
      a.2 = t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)

/-- Exact read domain of 1D program `pid0` in `diag_ssm_triton` forward (`s_ptr`, `lambda_ptr`, `x_ptr`). -/
def diagSsmFwdRead (s_ptr x_ptr lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = pid0 * BLOCK_SIZE + j)
      (fun a => a.1 = lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = (pid0 * BLOCK_SIZE + j) % dim))
    (fun a => a.1 = x_ptr ∧ ∃ t : Nat, t < length ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
      pid0 * BLOCK_SIZE + j < batch_size * dim ∧
      a.2 = t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j))

theorem diag_ssm_triton_forward_toAlgorithm_ok (storage : Storage)
    (s_ptr x_ptr lambda_ptr y_ptr : RegionName) (length batch_size dim BLOCK_SIZE : Nat) :
    let ck := forwardKernel storage s_ptr x_ptr lambda_ptr y_ptr length batch_size dim BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;> rfl

theorem diag_ssm_triton_backward_toAlgorithm_ok (storage : Storage)
    (s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE : Nat) :
    let ck := backwardKernel storage s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr
      length batch_size dim BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;> rfl

theorem diag_ssm_triton_complexForward_toAlgorithm_ok
    (s_ptr x_ptr y_ptr lambda_ptr : RegionName) (length batch_size dim BLOCK_SIZE : Nat) :
    let ck := complexForwardKernel s_ptr x_ptr y_ptr lambda_ptr length batch_size dim BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := rfl

theorem diag_ssm_triton_complexBackward_toAlgorithm_ok
    (s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE : Nat) :
    let ck := complexBackwardKernel s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr
      length batch_size dim BLOCK_SIZE
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := rfl

private abbrev diagSsmStorageDType : Storage → TileDType
  | .fp32 => .real
  | .fp16 => .fp16
  | .bf16 => .bf16

private theorem diag_ssm_triton_forward_program (storage : Storage)
    (s_ptr x_ptr lambda_ptr y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    ProgramStructural
      (forwardKernel storage s_ptr x_ptr lambda_ptr y_ptr length batch_size dim BLOCK_SIZE).toAlgKernel
      (diagSsmFwdOwn y_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      (diagSsmFwdRead s_ptr x_ptr lambda_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      s := by
  let stDType : TileDType := diagSsmStorageDType storage
  cases storage with
  | fp32 | fp16 | bf16 =>
    let p0 := s.pids 0
    let W := diagSsmFwdOwn y_ptr length batch_size dim BLOCK_SIZE p0
    let R := diagSsmFwdRead s_ptr x_ptr lambda_ptr length batch_size dim BLOCK_SIZE p0
    let A : Int → WriteFootprint := fun k a =>
      R a ∨ (a.1 = y_ptr ∧ ∃ t : Nat, (t : Int) < k ∧ t < length ∧
        ∃ j : Nat, j < BLOCK_SIZE ∧ p0 * BLOCK_SIZE + j < batch_size * dim ∧
          a.2 = t * (batch_size * dim) + (p0 * BLOCK_SIZE + j))
    let colTile : Tile .int [BLOCK_SIZE] := ⟨fun i => Int.ofNat (p0 * BLOCK_SIZE + i.1.val)⟩
    let maskTile : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)⟩
    refine ProgramStructural.ofExecStruct (A₁ := A (length : Int)) (P := fun _ => True) ?_
      (fun a ha => Or.inr (by
        rcases ha with ⟨hr, t, ht, j, hj, hbd, ho⟩
        exact ⟨hr, t, by omega, ht, j, hj, hbd, ho⟩))
    dsimp only [forwardKernel, forwardSignature, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind]
    -- Step 1-6: length, batch_size, dim, col_idx, col_offsets, mask
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro s1 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro s2 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro s3 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.mul]; rfl))) ?_
    rintro s4 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := colTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.add, colTile]
      funext i
      change ((p0 : Int) * (BLOCK_SIZE : Int)) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int)
      push_cast; ring))) ?_
    rintro s5 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, Tile.cop, NumericDType.mul, ComparableDType.lt, colTile, maskTile]
      funext i
      change decide (((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) < (batch_size : Int) * (dim : Int)) =
             decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)
      rw [← Int.natCast_mul]
      exact decide_eq_decide.mpr Int.ofNat_lt))) ?_
    rintro _ rfl
    -- Step 7: s = tl.load(s_ptr + col_offsets, mask=mask, other=0)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vs => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := ⟨fun i => p0 * BLOCK_SIZE + i.1.val⟩) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [colTile]; funext i; omega))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (by simp [opPureTotal])
        (fun i hi => by
          left; left
          exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    -- Step 8: Lambda = tl.load(lambda_ptr + col_offsets % dim, mask=mask, other=0)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vl => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) % dim⟩) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp only [evalOp_castIntToNat_l, eval_truncMod]
          rw [evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl)
            (by simp; rfl) (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega)]
          simp [Tile.bop, colTile]
          funext i
          have hc : (p0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by push_cast; ring
          rw [hc, int_tmod_nat, Int.toNat_natCast]))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (by simp [opPureTotal])
        (fun i hi => by
          left; right
          exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    -- Step 9: for t in range(length)
    let Inv : Int → BlockState → Prop := fun _ st =>
      st.regs .int [] "length" = some (Tile.scalar (length : Int)) ∧
      st.regs .int [] "batch_size" = some (Tile.scalar (batch_size : Int)) ∧
      st.regs .int [] "dim" = some (Tile.scalar (dim : Int)) ∧
      st.regs .int [BLOCK_SIZE] "col_offsets" = some colTile ∧
      st.regs .bool [BLOCK_SIZE] "mask" = some maskTile ∧
      (st.regs stDType [BLOCK_SIZE] "s").isSome = Bool.true ∧
      (st.regs stDType [BLOCK_SIZE] "Lambda").isSome = Bool.true
    refine (ExecStruct.mono_init (ExecStruct.forRangeInt_one (W := W) (A := A) (Inv := Inv) (a := 0) (b := (length : Int))
      (Int.natCast_nonneg length) ?_ ?_ ?_ ?_ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, ht, _⟩; exact hR; omega)).weaken (fun _ h => h) (fun _ _ => trivial)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [BlockState.setReg_same, BlockState.setReg_ne_name])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · refine ⟨by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [stDType, BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [stDType, BlockState.setReg_same, BlockState.setReg_ne_name]⟩
    · intro k hk0 hkL st hInv
      obtain ⟨hLen, hBsz, hDimR, hCol, hMask, hSdef, hLdef⟩ := hInv
      let st0 := st.setReg "t" .int [] (Tile.scalar k)
      let kn := k.toNat
      have hkn : (kn : Int) = k := Int.toNat_of_nonneg hk0
      have hknLt : kn < length := by omega
      let offTile : Tile .int [BLOCK_SIZE] :=
        ⟨fun i => Int.ofNat (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val))⟩
      -- offsets = t * batch_size * dim + col_offsets
      refine ExecStruct.cons (ExecStruct.assign_op (v := offTile) (OpStruct.of_memFree (A := A k) (by simp [opMemFree]) (by
        simp [evalOp, st0, hBsz, hDimR, hCol, Tile.bop, NumericDType.mul, NumericDType.add,
          colTile, offTile, BlockState.setReg_same, BlockState.setReg_ne_name]
        funext i
        change k * (batch_size : Int) * (dim : Int) + ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) =
               Int.ofNat (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val))
        rw [← hkn, Int.ofNat_eq_natCast]; push_cast; ring))) ?_
      rintro _ rfl
      -- x = tl.load(x_ptr + offsets, mask=mask, other=0)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vx => ?_)
      · exact OpStruct.load_region_maskOther_pure
          (offs := ⟨fun i => kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)⟩) (masks := maskTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; right
            exact ⟨rfl, kn, hknLt, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      -- s = s * Lambda + x (pure opaque FP!)
      refine ExecStruct.cons_assign_pureTotal
        (S := [⟨stDType, [BLOCK_SIZE], "s"⟩, ⟨stDType, [BLOCK_SIZE], "Lambda"⟩, ⟨stDType, [BLOCK_SIZE], "x"⟩]) ?_ (by simp [opPureTotal, stDType]) (fun vs' => ?_)
      · intro rk hrk
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl
        · simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hSdef
        · simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hLdef
        · simp [stDType, BlockState.setReg_same]
      -- tl.store(y_ptr + offsets, s, mask=mask)
      refine (ExecStruct.store_region_mask (W := W) (A₀ := A k) (A₁ := A (k + 1))
        (offs := (⟨fun i => kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)⟩ : Tile .nat [BLOCK_SIZE]))
        (v := vs') (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [offTile, Int.ofNat_eq_natCast, BlockState.setReg_same, BlockState.setReg_ne_name]; funext i; norm_cast))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [BlockState.setReg_same]))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [st0, hMask, BlockState.setReg_same, BlockState.setReg_ne_name]))
        (fun i hi => ⟨rfl, kn, hknLt, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨hr, t, ht, htL, j, hj, hbd, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases htk : (t : Int) < k
            · exact Or.inl (Or.inr ⟨hr, t, htk, htL, j, hj, hbd, ho⟩)
            · have htEq : t = kn := by omega
              subst htEq
              exact Or.inr ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)).weaken
        (fun _ h => h) ?_
      rintro st4 ⟨hregs4, _, _, _⟩
      refine ⟨by rw [hregs4]; simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hLen,
              by rw [hregs4]; simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hBsz,
              by rw [hregs4]; simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hDimR,
              by rw [hregs4]; simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hCol,
              by rw [hregs4]; simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hMask,
              by rw [hregs4]; simp [stDType, BlockState.setReg_same],
              by rw [hregs4]; simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hLdef⟩

/-- Per-kernel in-bounds write theorem for `diag_ssm_triton` real forward kernel
(`y` allocated with extent `length * (batch_size * dim)`). -/
theorem diag_ssm_triton_forward_foot_inBounds (y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (hOwn : diagSsmFwdOwn y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a) :
    a.1 = y_ptr ∧ a.2 < length * (batch_size * dim) := by
  rcases hOwn with ⟨hr, t, ht, j, _, hbd, ho⟩
  exact ⟨hr, ho ▸ linear2_lt ht hbd⟩

/-- Whole-grid structural theorem for `diag_ssm_triton` real forward kernel
(`DiagSsmTriton.forwardKernel`). Host launcher: `diag_ssm_triton.py:256-277`
(`grid = (cdiv(batch_size * dim, BLOCK_SIZE),)`). Holds for any grid size `G`,
requiring `0 < dim` (for `col_offsets % dim`). -/
theorem diag_ssm_triton_forward_structural (storage : Storage)
    (s_ptr x_ptr lambda_ptr y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    GridStructural
      (forwardKernel storage s_ptr x_ptr lambda_ptr y_ptr length batch_size dim BLOCK_SIZE).toAlgKernel
      ⟨[G]⟩
      (fun idx => diagSsmFwdOwn y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      (fun idx => diagSsmFwdRead s_ptr x_ptr lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      s ∧
    (∀ (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat), diagSsmFwdOwn y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a →
      a.1 = y_ptr ∧ a.2 < length * (batch_size * dim)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_),
    fun idx a ha => diag_ssm_triton_forward_foot_inBounds y_ptr length batch_size dim BLOCK_SIZE G idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      diag_ssm_triton_forward_program storage s_ptr x_ptr lambda_ptr y_ptr
        length batch_size dim BLOCK_SIZE hDim (st.withGridIndex idx)
  · rcases h₁ with ⟨_, t₁, _, j₁, hj₁, hbd₁, ho₁⟩
    rcases h₂ with ⟨_, t₂, _, j₂, hj₂, hbd₂, ho₂⟩
    have hEq := ho₁.symm.trans ho₂
    have ⟨_, hColEq⟩ := stride2_inj hbd₁ hbd₂ hEq
    have ⟨hPidEq, _⟩ := stride2_inj hj₁ hj₂ hColEq
    exact hne (grid1_ext hPidEq)

/-- Owned output cells of 1D program `pid0` in `diag_ssm_triton` real backward
(`grad_x_ptr`, `grad_s_ptr`, `grad_lambda_ptr`). -/
def diagSsmBwdOwn (grad_s_ptr grad_x_ptr grad_lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fpOr
    (fun a => a.1 = grad_x_ptr ∧ ∃ t : Nat, t < length ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
        a.2 = t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j))
    (fpOr
      (fun a => a.1 = grad_s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = pid0 * BLOCK_SIZE + j)
      (fun a => a.1 = grad_lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = pid0 * BLOCK_SIZE + j))

/-- Exact read domain of 1D program `pid0` in `diag_ssm_triton` real backward
(`lambda_ptr`, `grad_y_ptr`, `y_ptr` for `t < length - 1`, and `s_ptr` when `0 < length`). -/
def diagSsmBwdRead (s_ptr lambda_ptr y_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = (pid0 * BLOCK_SIZE + j) % dim)
      (fun a => a.1 = grad_y_ptr ∧ ∃ t : Nat, t < length ∧
        ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
          a.2 = t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)))
    (fpOr
      (fun a => a.1 = y_ptr ∧ ∃ t : Nat, t + 1 < length ∧
        ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
          a.2 = t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j))
      (fun a => 0 < length ∧ a.1 = s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = pid0 * BLOCK_SIZE + j))

private theorem diag_ssm_triton_backward_program (storage : Storage)
    (s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    ProgramStructural
      (backwardKernel storage s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr
        length batch_size dim BLOCK_SIZE).toAlgKernel
      (diagSsmBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      (diagSsmBwdRead s_ptr lambda_ptr y_ptr grad_y_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      s := by
  let stDType : TileDType := diagSsmStorageDType storage
  cases storage with
  | fp32 | fp16 | bf16 =>
    let p0 := s.pids 0
    let W := diagSsmBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE p0
    let R := diagSsmBwdRead s_ptr lambda_ptr y_ptr grad_y_ptr length batch_size dim BLOCK_SIZE p0
    let ALoop : Int → WriteFootprint := fun k a =>
      R a ∨ (a.1 = grad_x_ptr ∧ ∃ i : Nat, (i : Int) < k ∧ i < length ∧
        ∃ j : Nat, j < BLOCK_SIZE ∧ p0 * BLOCK_SIZE + j < batch_size * dim ∧
          a.2 = (length - 1 - i) * (batch_size * dim) + (p0 * BLOCK_SIZE + j))
    let A1 : WriteFootprint := fun a =>
      ALoop (length : Int) a ∨ (a.1 = grad_s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        p0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = p0 * BLOCK_SIZE + j)
    let A2 : WriteFootprint := fun a =>
      A1 a ∨ (a.1 = grad_lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        p0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = p0 * BLOCK_SIZE + j)
    let colTile : Tile .int [BLOCK_SIZE] := ⟨fun i => Int.ofNat (p0 * BLOCK_SIZE + i.1.val)⟩
    let maskTile : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)⟩
    refine ProgramStructural.ofExecStruct (A₁ := A2) (P := fun _ => True) ?_
      (fun a ha => by
        rcases ha with ⟨hr, t, ht, j, hj, hbd, ho⟩ | (⟨hr, j, hj, hbd, ho⟩ | ⟨hr, j, hj, hbd, ho⟩)
        · left; left; right
          refine ⟨hr, length - 1 - t, by omega, by omega, j, hj, hbd, ?_⟩
          have : length - 1 - (length - 1 - t) = t := by omega
          rw [this]; exact ho
        · left; right; exact ⟨hr, j, hj, hbd, ho⟩
        · right; exact ⟨hr, j, hj, hbd, ho⟩)
    dsimp only [backwardKernel, backwardSignature, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind]
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro s1 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro s2 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro s3 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.mul]; rfl))) ?_
    rintro s4 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := colTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.add, colTile]
      funext i
      change ((p0 : Int) * (BLOCK_SIZE : Int)) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int)
      push_cast; ring))) ?_
    rintro s5 rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, Tile.cop, NumericDType.mul, ComparableDType.lt, colTile, maskTile]
      funext i
      change decide (((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) < (batch_size : Int) * (dim : Int)) =
             decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)
      rw [← Int.natCast_mul]
      exact decide_eq_decide.mpr Int.ofNat_lt))) ?_
    rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vl => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) % dim⟩) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp only [evalOp_castIntToNat_l, eval_truncMod]
          rw [evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl)
            (by simp; rfl) (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega)]
          simp [Tile.bop, colTile]
          funext i
          have hc : (p0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by push_cast; ring
          rw [hc, int_tmod_nat, Int.toNat_natCast]))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (by simp [opPureTotal])
        (fun i hi => by
          left; left
          exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
    -- grad_s = zeros_like(Lambda); grad_Lambda = zeros_like(Lambda)
    refine ExecStruct.cons_assign_op_ex (OpStruct.of_pureTotal_nil (by simp [opPureTotal])) (fun _ => ?_)
    refine ExecStruct.cons_assign_op_ex (OpStruct.of_pureTotal_nil (by simp [opPureTotal])) (fun _ => ?_)
    let Inv : Int → BlockState → Prop := fun _ st =>
      st.regs .int [] "length" = some (Tile.scalar (length : Int)) ∧
      st.regs .int [] "batch_size" = some (Tile.scalar (batch_size : Int)) ∧
      st.regs .int [] "dim" = some (Tile.scalar (dim : Int)) ∧
      st.regs .int [BLOCK_SIZE] "col_offsets" = some colTile ∧
      st.regs .bool [BLOCK_SIZE] "mask" = some maskTile ∧
      (st.regs stDType [BLOCK_SIZE] "Lambda").isSome = Bool.true ∧
      (st.regs stDType [BLOCK_SIZE] "grad_s").isSome = Bool.true ∧
      (st.regs stDType [BLOCK_SIZE] "grad_Lambda").isSome = Bool.true
    refine ExecStruct.cons (ExecStruct.mono_init (ExecStruct.forRangeInt_one (W := W) (A := ALoop) (Inv := Inv)
      (a := 0) (b := (length : Int)) (Int.natCast_nonneg length) ?_ ?_ ?_ ?_ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, hk, _⟩; exact hR; omega)) ?_
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [BlockState.setReg_same, BlockState.setReg_ne_name])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · refine ⟨by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [stDType, BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [stDType, BlockState.setReg_same, BlockState.setReg_ne_name],
              by simp [stDType, BlockState.setReg_same, BlockState.setReg_ne_name]⟩
    · intro k hk0 hkL st hInv
      obtain ⟨hLen, hBsz, hDimR, hCol, hMask, hLdef, hGSdef, hGLdef⟩ := hInv
      let st0 := st.setReg "i" .int [] (Tile.scalar k)
      let kn := k.toNat
      have hkn : (kn : Int) = k := Int.toNat_of_nonneg hk0
      have hknLt : kn < length := by omega
      let tn := length - 1 - kn
      have htnLt : tn < length := by omega
      have htnInt : (length : Int) - 1 - k = (tn : Int) := by omega
      let offTile : Tile .int [BLOCK_SIZE] :=
        ⟨fun i => Int.ofNat (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val))⟩
      -- t = length - 1 - i
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (tn : Int))
        (OpStruct.of_memFree (A := ALoop k) (by simp [opMemFree]) (by
          simp [evalOp, st0, hLen, Tile.bop, NumericDType.sub, htnInt, BlockState.setReg_same, BlockState.setReg_ne_name]))) ?_
      rintro st1 rfl
      -- offsets = t * batch_size * dim + col_offsets
      refine ExecStruct.cons (ExecStruct.assign_op (v := offTile)
        (OpStruct.of_memFree (A := ALoop k) (by simp [opMemFree]) (by
          simp [evalOp, st0, hBsz, hDimR, hCol, Tile.bop, NumericDType.mul, NumericDType.add,
            colTile, offTile, BlockState.setReg_same, BlockState.setReg_ne_name]
          funext i
          change (tn : Int) * (batch_size : Int) * (dim : Int) + ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) =
                 Int.ofNat (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val))
          rw [Int.ofNat_eq_natCast]; push_cast; ring))) ?_
      rintro _ rfl
      -- grad_y = tl.load(grad_y_ptr + offsets, mask=mask, other=0)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vgy => ?_)
      · exact OpStruct.load_region_maskOther_pure
          (offs := ⟨fun i => tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)⟩) (masks := maskTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right
            exact ⟨rfl, tn, htnLt, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      -- if t > 0: s = load(y_ptr + offsets - batch_size * dim) else s = load(s_ptr + col_offsets)
      refine ExecStruct.cons (A₁ := ALoop k)
        (P := fun st4 => ∃ vs : Tile stDType [BLOCK_SIZE],
          st4 = (((st0.setReg "t" .int [] (Tile.scalar (tn : Int))).setReg "offsets" .int [BLOCK_SIZE] offTile).setReg "grad_y" stDType [BLOCK_SIZE] vgy).setReg "s" stDType [BLOCK_SIZE] vs)
        (ExecStruct.ifThenElse (b := decide (0 < tn))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [Tile.cop, ComparableDType.gt])) ?_) ?_
      · by_cases htnPos : 0 < tn
        · simp only [decide_eq_true htnPos, ↓reduceIte]
          refine ExecStruct.assign_op_ex ?_ (fun vs => ⟨vs, rfl⟩)
          exact OpStruct.load_region_maskOther_pure
            (offs := ⟨fun i => (tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)⟩) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              simp [st0, hBsz, hDimR, Tile.bop, NumericDType.mul, NumericDType.sub, offTile, Int.ofNat_eq_natCast]
              funext i
              have hmul : tn * (batch_size * dim) = (tn - 1) * (batch_size * dim) + batch_size * dim := by
                have h1 : tn = (tn - 1) + 1 := by omega
                conv_lhs => rw [h1]
                rw [Nat.add_mul, Nat.one_mul]
              have heq : ((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val) : Nat) : Int) -
                  (batch_size : Int) * (dim : Int) = (((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val) : Nat) : Int) := by
                rw [hmul]; push_cast; ring
              change Int.toNat (((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val) : Nat) : Int) -
                (batch_size : Int) * (dim : Int)) = (tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)
              rw [heq, Int.toNat_natCast]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
            (by simp [opPureTotal])
            (fun i hi => by
              left; right; left
              exact ⟨rfl, tn - 1, by omega, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        · simp only [decide_eq_false htnPos, Bool.false_eq_true, ↓reduceIte]
          refine ExecStruct.assign_op_ex ?_ (fun vs => ⟨vs, rfl⟩)
          exact OpStruct.load_region_maskOther_pure
            (offs := ⟨fun i => p0 * BLOCK_SIZE + i.1.val⟩) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hCol, colTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
            (by simp [opPureTotal])
            (fun i hi => by
              left; right; right
              exact ⟨by omega, rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      · rintro _ ⟨vs, rfl⟩
        -- 4 pure FP statements: grad_s, grad_x, grad_Lambda, grad_s
        refine ExecStruct.pureBlock
          (S := [⟨stDType, [BLOCK_SIZE], "grad_y"⟩, ⟨stDType, [BLOCK_SIZE], "grad_s"⟩,
            ⟨stDType, [BLOCK_SIZE], "s"⟩, ⟨stDType, [BLOCK_SIZE], "grad_Lambda"⟩, ⟨stDType, [BLOCK_SIZE], "Lambda"⟩])
          (X := ["length", "batch_size", "dim", "col_offsets", "mask", "offsets", "Lambda"])
          (l := [_, _, _, _]) (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl | rfl | rfl
            · simp [stDType, BlockState.setReg_same, BlockState.setReg_ne_name]
            · simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hGSdef
            · simp [stDType, BlockState.setReg_same]
            · simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hGLdef
            · simpa [st0, BlockState.setReg_same, BlockState.setReg_ne_name] using hLdef)
          (by simp [pureBlockOk, pureStmtOk, opPureTotal, stDType, -List.contains_eq_mem]; rfl) ?_
        intro st5 hP5
        have hGXdef : (st5.regs stDType [BLOCK_SIZE] "grad_x").isSome = Bool.true :=
          hP5.2.2.2.2.2 ⟨stDType, [BLOCK_SIZE], "grad_x"⟩ (by simp [stDType])
        cases hGXeq : st5.regs stDType [BLOCK_SIZE] "grad_x" with
        | none => simp [hGXeq] at hGXdef
        | some vgx =>
          refine ExecStruct.weaken (P := fun t => t.regs = st5.regs ∧ t.pids = st5.pids ∧ t.numPids = st5.numPids ∧ t.undef = st5.undef) ?_ (fun _ h => h) ?_
          · refine ExecStruct.store_region_mask (W := W) (A₀ := ALoop k) (A₁ := ALoop (k + 1))
              (offs := (⟨fun i => tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)⟩ : Tile .nat [BLOCK_SIZE]))
              (v := vgx) (masks := maskTile)
              (OpStruct.of_memFree (by simp [opMemFree]) (by
                have hOff5 := hP5.2.2.2.2.1 "offsets" (by decide) .int [BLOCK_SIZE]
                simp [hOff5, offTile, BlockState.setReg_same, BlockState.setReg_ne_name, Int.ofNat_eq_natCast]
                funext i; norm_cast))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [stDType, hGXeq]))
              (OpStruct.of_memFree (by simp [opMemFree]) (by
                have hM5 := hP5.2.2.2.2.1 "mask" (by decide) .bool [BLOCK_SIZE]
                simp [hM5, st0, hMask, BlockState.setReg_same, BlockState.setReg_ne_name]))
              (fun i hi => Or.inl ⟨rfl, tn, htnLt, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)
              (fun reg o hA1 => by
                rcases hA1 with hR | ⟨hr, i', hi', hiL, j, hj, hbd, ho⟩
                · exact Or.inl (Or.inl hR)
                · by_cases hik : (i' : Int) < k
                  · exact Or.inl (Or.inr ⟨hr, i', hik, hiL, j, hj, hbd, ho⟩)
                  · have hiEq : i' = kn := by omega
                    subst hiEq
                    exact Or.inr ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)
          · rintro st6 ⟨hregs6, _, _, _⟩
            refine ⟨by rw [hregs6, hP5.2.2.2.2.1 "length" (by decide)]; simpa [st0, BlockState.setReg_ne_name] using hLen,
                    by rw [hregs6, hP5.2.2.2.2.1 "batch_size" (by decide)]; simpa [st0, BlockState.setReg_ne_name] using hBsz,
                    by rw [hregs6, hP5.2.2.2.2.1 "dim" (by decide)]; simpa [st0, BlockState.setReg_ne_name] using hDimR,
                    by rw [hregs6, hP5.2.2.2.2.1 "col_offsets" (by decide)]; simpa [st0, BlockState.setReg_ne_name] using hCol,
                    by rw [hregs6, hP5.2.2.2.2.1 "mask" (by decide)]; simpa [st0, BlockState.setReg_ne_name] using hMask,
                    by rw [hregs6, hP5.2.2.2.2.1 "Lambda" (by decide)]; simpa [st0, BlockState.setReg_ne_name] using hLdef,
                    by rw [hregs6]; exact hP5.2.2.2.2.2 ⟨stDType, [BLOCK_SIZE], "grad_s"⟩ (by simp [stDType]),
                    by rw [hregs6]; exact hP5.2.2.2.2.2 ⟨stDType, [BLOCK_SIZE], "grad_Lambda"⟩ (by simp [stDType])⟩
    · intro sEnd hInvEnd
      obtain ⟨_, _, _, hCol, hMask, _, hGSdef, hGLdef⟩ := hInvEnd
      cases hGSeq : sEnd.regs stDType [BLOCK_SIZE] "grad_s" with
      | none => simp [hGSeq] at hGSdef
      | some vgs =>
        cases hGLeq : sEnd.regs stDType [BLOCK_SIZE] "grad_Lambda" with
        | none => simp [hGLeq] at hGLdef
        | some vgl =>
          refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := ALoop (length : Int)) (A₁ := A1)
            (offs := (⟨fun i => p0 * BLOCK_SIZE + i.1.val⟩ : Tile .nat [BLOCK_SIZE])) (v := vgs) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hCol, colTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [stDType, hGSeq]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hMask]))
            (fun i hi => Or.inr (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩))
            (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
              ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
          rintro sEnd2 ⟨hregs2, _, _, _⟩
          apply ExecStruct.weaken (hA := fun _ h => h) (hPQ := fun _ _ => trivial)
          refine ExecStruct.store_region_mask (W := W) (A₀ := A1) (A₁ := A2)
            (offs := (⟨fun i => p0 * BLOCK_SIZE + i.1.val⟩ : Tile .nat [BLOCK_SIZE])) (v := vgl) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hregs2, hCol, colTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [stDType, hregs2, hGLeq]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hregs2, hMask]))
            (fun i hi => Or.inr (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩))
            (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
              ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)

/-- Per-kernel in-bounds write theorem for `diag_ssm_triton` real backward kernel. -/
theorem diag_ssm_triton_backward_foot_inBounds (grad_s_ptr grad_x_ptr grad_lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (hOwn : diagSsmBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a) :
    (a.1 = grad_x_ptr ∧ a.2 < length * (batch_size * dim)) ∨
    (a.1 = grad_s_ptr ∧ a.2 < batch_size * dim) ∨
    (a.1 = grad_lambda_ptr ∧ a.2 < batch_size * dim) := by
  rcases hOwn with ⟨hr, t, ht, j, _, hbd, ho⟩ | (⟨hr, j, _, hbd, ho⟩ | ⟨hr, j, _, hbd, ho⟩)
  · exact Or.inl ⟨hr, ho ▸ linear2_lt ht hbd⟩
  · exact Or.inr (Or.inl ⟨hr, ho ▸ hbd⟩)
  · exact Or.inr (Or.inr ⟨hr, ho ▸ hbd⟩)

/-- Whole-grid structural theorem for `diag_ssm_triton` real backward kernel
(`DiagSsmTriton.backwardKernel`). Host launcher: `diag_ssm_triton.py:283-315`.
Notice cross-program write-disjointness holds even without region-distinctness hypotheses
because every output cell's offset modulo `batch_size * dim` uniquely identifies `col = pid0 * BLOCK_SIZE + j`. -/
theorem diag_ssm_triton_backward_structural (storage : Storage)
    (s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    GridStructural
      (backwardKernel storage s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr
        length batch_size dim BLOCK_SIZE).toAlgKernel
      ⟨[G]⟩
      (fun idx => diagSsmBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      (fun idx => diagSsmBwdRead s_ptr lambda_ptr y_ptr grad_y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      s ∧
    (∀ (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat), diagSsmBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a →
      (a.1 = grad_x_ptr ∧ a.2 < length * (batch_size * dim)) ∨
      (a.1 = grad_s_ptr ∧ a.2 < batch_size * dim) ∨
      (a.1 = grad_lambda_ptr ∧ a.2 < batch_size * dim)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_),
    fun idx a ha => diag_ssm_triton_backward_foot_inBounds grad_s_ptr grad_x_ptr grad_lambda_ptr
      length batch_size dim BLOCK_SIZE G idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      diag_ssm_triton_backward_program storage s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr
        grad_lambda_ptr grad_y_ptr length batch_size dim BLOCK_SIZE hDim (st.withGridIndex idx)
  · have extract : ∀ (i : GridIndex ⟨[G]⟩),
        diagSsmBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (i.toPids 0) (r, o) →
        ∃ t j, j < BLOCK_SIZE ∧ i.toPids 0 * BLOCK_SIZE + j < batch_size * dim ∧
          o = t * (batch_size * dim) + (i.toPids 0 * BLOCK_SIZE + j) := by
      intro i hi
      rcases hi with ⟨_, t, _, j, hj, hbd, ho⟩ | (⟨_, j, hj, hbd, ho⟩ | ⟨_, j, hj, hbd, ho⟩)
      · exact ⟨t, j, hj, hbd, ho⟩
      · exact ⟨0, j, hj, hbd, by simpa using ho⟩
      · exact ⟨0, j, hj, hbd, by simpa using ho⟩
    obtain ⟨t₁, j₁, hj₁, hbd₁, ho₁⟩ := extract i₁ h₁
    obtain ⟨t₂, j₂, hj₂, hbd₂, ho₂⟩ := extract i₂ h₂
    have ⟨_, hColEq⟩ := stride2_inj hbd₁ hbd₂ (ho₁.symm.trans ho₂)
    have ⟨hPidEq, _⟩ := stride2_inj hj₁ hj₂ hColEq
    exact hne (grid1_ext hPidEq)

/-- Owned output cells of 1D program `pid0` in `diag_ssm_triton` complex forward (`y_ptr`,
interleaved real/imag pairs `2 * (t * (batch_size * dim) + col) + c` for `c < 2`). -/
def diagSsmComplexFwdOwn (y_ptr : RegionName) (length batch_size dim BLOCK_SIZE pid0 : Nat) :
    WriteFootprint :=
  fun a => a.1 = y_ptr ∧
    ∃ t : Nat, t < length ∧
    ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
    ∃ c : Nat, c < 2 ∧ a.2 = (t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)) * 2 + c

/-- Exact read domain of 1D program `pid0` in `diag_ssm_triton` complex forward. -/
def diagSsmComplexFwdRead (s_ptr x_ptr lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
        a.2 = (pid0 * BLOCK_SIZE + j) * 2 + c)
      (fun a => a.1 = lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
        a.2 = ((pid0 * BLOCK_SIZE + j) % dim) * 2 + c))
    (fun a => a.1 = x_ptr ∧ ∃ t : Nat, t < length ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
      pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
      a.2 = (t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)) * 2 + c)

private theorem diag_ssm_triton_complexForward_program
    (s_ptr x_ptr y_ptr lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    ProgramStructural
      (complexForwardKernel s_ptr x_ptr y_ptr lambda_ptr length batch_size dim BLOCK_SIZE).toAlgKernel
      (diagSsmComplexFwdOwn y_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      (diagSsmComplexFwdRead s_ptr x_ptr lambda_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      s := by
  let p0 := s.pids 0
  let W := diagSsmComplexFwdOwn y_ptr length batch_size dim BLOCK_SIZE p0
  let R := diagSsmComplexFwdRead s_ptr x_ptr lambda_ptr length batch_size dim BLOCK_SIZE p0
  let A : Int → WriteFootprint := fun k a =>
    R a ∨ (a.1 = y_ptr ∧ ∃ t : Nat, (t : Int) < k ∧ t < length ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ p0 * BLOCK_SIZE + j < batch_size * dim ∧
      ∃ c : Nat, c < 2 ∧ a.2 = (t * (batch_size * dim) + (p0 * BLOCK_SIZE + j)) * 2 + c)
  let colTile : Tile .int [BLOCK_SIZE] := ⟨fun i => Int.ofNat (p0 * BLOCK_SIZE + i.1.val)⟩
  let maskTile : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)⟩
  refine ProgramStructural.ofExecStruct (A₁ := A (length : Int)) (P := fun _ => True) ?_
    (fun a ha => Or.inr (by
      rcases ha with ⟨hr, t, ht, j, hj, hbd, c, hc, ho⟩
      exact ⟨hr, t, by omega, ht, j, hj, hbd, c, hc, ho⟩))
  dsimp only [complexForwardKernel, complexForwardSignature, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- Steps 1-6: length, batch_size, dim, col_idx, col_offsets, mask
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s1 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s2 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s3 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, NumericDType.mul]; rfl))) ?_
  rintro s4 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := colTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, NumericDType.add, colTile]
    funext i
    change ((p0 : Int) * (BLOCK_SIZE : Int)) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int)
    push_cast; ring))) ?_
  rintro s5 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := maskTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, Tile.cop, NumericDType.mul, ComparableDType.lt, colTile, maskTile]
    funext i
    change decide (((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) < (batch_size : Int) * (dim : Int)) =
           decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)
    rw [← Int.natCast_mul]
    exact decide_eq_decide.mpr Int.ofNat_lt))) ?_
  rintro _ rfl
  -- Steps 7-8: s_real, s_imag
  refine ExecStruct.cons_assign_op_ex ?_ (fun vsr => ?_)
  · exact OpStruct.load_region_maskOther_pure
      (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2⟩) (masks := maskTile)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, NumericDType.mul, colTile]; funext i; omega))
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (by simp [opPureTotal])
      (fun i hi => by left; left; exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
  refine ExecStruct.cons_assign_op_ex ?_ (fun vsi => ?_)
  · exact OpStruct.load_region_maskOther_pure
      (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2 + 1⟩) (masks := maskTile)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, NumericDType.mul, NumericDType.add, colTile]; funext i; omega))
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (by simp [opPureTotal])
      (fun i hi => by left; left; exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
  -- Steps 9-10: lambda_real, lambda_imag
  refine ExecStruct.cons_assign_op_ex ?_ (fun vlr => ?_)
  · exact OpStruct.load_region_maskOther_pure
      (offs := ⟨fun i => ((p0 * BLOCK_SIZE + i.1.val) % dim) * 2⟩) (masks := maskTile)
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        simp only [evalOp_castIntToNat_l, evalOp_mul, eval_truncMod]
        rw [evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl)
          (by simp; rfl) (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega)]
        simp [Tile.bop, NumericDType.mul, colTile]
        funext i
        have hc : (p0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by push_cast; ring
        rw [hc, int_tmod_nat]; omega))
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (by simp [opPureTotal])
      (fun i hi => by left; right; exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
  refine ExecStruct.cons_assign_op_ex ?_ (fun vli => ?_)
  · exact OpStruct.load_region_maskOther_pure
      (offs := ⟨fun i => ((p0 * BLOCK_SIZE + i.1.val) % dim) * 2 + 1⟩) (masks := maskTile)
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        simp only [evalOp_castIntToNat_l, evalOp_add, evalOp_mul, eval_truncMod]
        rw [evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl)
          (by simp; rfl) (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega)]
        simp [Tile.bop, NumericDType.mul, NumericDType.add, colTile]
        funext i
        have hc : (p0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by push_cast; ring
        rw [hc, int_tmod_nat]; omega))
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (by simp [opPureTotal])
      (fun i hi => by left; right; exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
  -- Step 11: for t in range(length)
  let Inv : Int → BlockState → Prop := fun _ st =>
    st.regs .int [] "length" = some (Tile.scalar (length : Int)) ∧
    st.regs .int [] "batch_size" = some (Tile.scalar (batch_size : Int)) ∧
    st.regs .int [] "dim" = some (Tile.scalar (dim : Int)) ∧
    st.regs .int [BLOCK_SIZE] "col_offsets" = some colTile ∧
    st.regs .bool [BLOCK_SIZE] "mask" = some maskTile ∧
    (st.regs .real [BLOCK_SIZE] "s_real").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "s_imag").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "lambda_real").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "lambda_imag").isSome = Bool.true
  refine (ExecStruct.mono_init (ExecStruct.forRangeInt_one (W := W) (A := A) (Inv := Inv) (a := 0) (b := (length : Int))
    (Int.natCast_nonneg length) ?_ ?_ ?_ ?_ ?_)
    (fun _ h => by rcases h with hR | ⟨_, _, ht, _⟩; exact hR; omega)).weaken (fun _ h => h) (fun _ _ => trivial)
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · refine ⟨by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp⟩
  · intro k hk0 hkL st hInv
    obtain ⟨hLen, hBsz, hDimR, hCol, hMask, hSR, hSI, hLR, hLI⟩ := hInv
    let st0 := st.setReg "t" .int [] (Tile.scalar k)
    let kn := k.toNat
    have hkn : (kn : Int) = k := Int.toNat_of_nonneg hk0
    have hknLt : kn < length := by omega
    let offTile : Tile .int [BLOCK_SIZE] :=
      ⟨fun i => Int.ofNat ((kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2)⟩
    refine ExecStruct.cons (ExecStruct.assign_op (v := offTile) (OpStruct.of_memFree (A := A k) (by simp [opMemFree]) (by
      simp [st0, hBsz, hDimR, hCol, Tile.bop, NumericDType.mul, NumericDType.add, colTile, offTile]
      funext i
      change (k * (batch_size : Int) * (dim : Int) + ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int)) * 2 =
             Int.ofNat ((kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2)
      rw [← hkn, Int.ofNat_eq_natCast]; push_cast; ring))) ?_
    rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vxr => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := ⟨fun i => (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2⟩) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
        (by simp [opPureTotal])
        (fun i hi => by left; right; exact ⟨rfl, kn, hknLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vxi => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := ⟨fun i => (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1⟩) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, NumericDType.add, offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
        (by simp [opPureTotal])
        (fun i hi => by left; right; exact ⟨rfl, kn, hknLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
    -- 2 pure FP statements: new_s_real, new_s_imag
    refine ExecStruct.pureBlock (S := [⟨.real, [BLOCK_SIZE], "s_real"⟩, ⟨.real, [BLOCK_SIZE], "s_imag"⟩,
        ⟨.real, [BLOCK_SIZE], "lambda_real"⟩, ⟨.real, [BLOCK_SIZE], "lambda_imag"⟩,
        ⟨.real, [BLOCK_SIZE], "x_real"⟩, ⟨.real, [BLOCK_SIZE], "x_imag"⟩])
      (X := ["length", "batch_size", "dim", "col_offsets", "mask", "offsets", "lambda_real", "lambda_imag"])
      (l := [_, _]) ?_ (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
    · intro rk hrk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl
      · simpa [st0] using hSR
      · simpa [st0] using hSI
      · simpa [st0] using hLR
      · simpa [st0] using hLI
      · simp
      · simp
    intro st4 hP4
    have hNSRdef := hP4.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "new_s_real"⟩ (by simp)
    have hNSIdef := hP4.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "new_s_imag"⟩ (by simp)
    cases hNSR : st4.regs .real [BLOCK_SIZE] "new_s_real" with
    | none => simp [hNSR] at hNSRdef
    | some vnsr =>
      cases hNSI : st4.regs .real [BLOCK_SIZE] "new_s_imag" with
      | none => simp [hNSI] at hNSIdef
      | some vnsi =>
        let AMid : WriteFootprint := fun a =>
          A k a ∨ (a.1 = y_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧ p0 * BLOCK_SIZE + j < batch_size * dim ∧
            a.2 = (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + j)) * 2)
        refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := A k) (A₁ := AMid)
          (offs := ⟨fun i => (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2⟩)
          (v := vnsr) (masks := maskTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have hOff4 := hP4.2.2.2.2.1 "offsets" (by decide) .int [BLOCK_SIZE]
            simp [hOff4, offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hNSR]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have hM4 := hP4.2.2.2.2.1 "mask" (by decide) .bool [BLOCK_SIZE]
            simp [hM4, st0, hMask]))
          (fun i hi => ⟨rfl, kn, hknLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
          (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
            ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
        rintro st5 ⟨hregs5, _, _, _⟩
        refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := AMid) (A₁ := A (k + 1))
          (offs := ⟨fun i => (kn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1⟩)
          (v := vnsi) (masks := maskTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have hOff4 := hP4.2.2.2.2.1 "offsets" (by decide) .int [BLOCK_SIZE]
            simp [hregs5, hOff4, Tile.bop, NumericDType.add, offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hregs5, hNSI]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have hM4 := hP4.2.2.2.2.1 "mask" (by decide) .bool [BLOCK_SIZE]
            simp [hregs5, hM4, st0, hMask]))
          (fun i hi => ⟨rfl, kn, hknLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
          (fun reg o hA1 => by
            rcases hA1 with hR | ⟨hr, t, ht, htL, j, hj, hbd, c, hc, ho⟩
            · exact Or.inl (Or.inl (Or.inl hR))
            · by_cases htk : (t : Int) < k
              · exact Or.inl (Or.inl (Or.inr ⟨hr, t, htk, htL, j, hj, hbd, c, hc, ho⟩))
              · have htEq : t = kn := by omega
                subst htEq
                have hc01 : c = 0 ∨ c = 1 := by omega
                rcases hc01 with rfl | rfl
                · exact Or.inl (Or.inr ⟨hr, j, hj, hbd, by simpa using ho⟩)
                · exact Or.inr ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
        rintro st6 ⟨hregs6, _, _, _⟩
        -- Final tuple update `s_real, s_imag = new_s_real, new_s_imag` (lowered as `ifThen true [...]`)
        have hS6 : RegsDef [⟨.real, [BLOCK_SIZE], "new_s_real"⟩, ⟨.real, [BLOCK_SIZE], "new_s_imag"⟩] st6 := by
          intro rk hrk
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl <;> simp [hregs6, hregs5, hNSR, hNSI]
        refine (pureBlockOk_sound W (A (k + 1)) ["length", "batch_size", "dim", "col_offsets", "mask", "lambda_real", "lambda_imag"]
          [_] [⟨.real, [BLOCK_SIZE], "new_s_real"⟩, ⟨.real, [BLOCK_SIZE], "new_s_imag"⟩] _ st6 hS6 (by simp [pureBlockOk, pureStmtOk, opPureTotal, isConstTrue]; rfl)).weaken
          (fun _ h => h) ?_
        intro st7 hP7
        refine ⟨by rw [hP7.2.2.2.2.1 "length" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "length" (by decide)]; simpa [st0] using hLen,
                by rw [hP7.2.2.2.2.1 "batch_size" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "batch_size" (by decide)]; simpa [st0] using hBsz,
                by rw [hP7.2.2.2.2.1 "dim" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "dim" (by decide)]; simpa [st0] using hDimR,
                by rw [hP7.2.2.2.2.1 "col_offsets" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "col_offsets" (by decide)]; simpa [st0] using hCol,
                by rw [hP7.2.2.2.2.1 "mask" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "mask" (by decide)]; simpa [st0] using hMask,
                hP7.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "s_real"⟩ (by simp),
                hP7.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "s_imag"⟩ (by simp),
                by rw [hP7.2.2.2.2.1 "lambda_real" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "lambda_real" (by decide)]; simpa [st0] using hLR,
                by rw [hP7.2.2.2.2.1 "lambda_imag" (by decide), hregs6, hregs5, hP4.2.2.2.2.1 "lambda_imag" (by decide)]; simpa [st0] using hLI⟩

/-- Per-kernel in-bounds write theorem for `diag_ssm_triton` complex forward kernel
(`y` allocated with `length * (batch_size * dim) * 2` interleaved real/imag scalars). -/
theorem diag_ssm_triton_complexForward_foot_inBounds (y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (hOwn : diagSsmComplexFwdOwn y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a) :
    a.1 = y_ptr ∧ a.2 < length * (batch_size * dim) * 2 := by
  rcases hOwn with ⟨hr, t, ht, j, _, hbd, c, hc, ho⟩
  exact ⟨hr, ho ▸ linear2_lt (linear2_lt ht hbd) hc⟩

/-- Whole-grid structural theorem for `diag_ssm_triton` complex forward kernel
(`DiagSsmTriton.complexForwardKernel`). Host launcher: `diag_ssm_triton.py:256-273`. -/
theorem diag_ssm_triton_complexForward_structural
    (s_ptr x_ptr y_ptr lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    GridStructural
      (complexForwardKernel s_ptr x_ptr y_ptr lambda_ptr length batch_size dim BLOCK_SIZE).toAlgKernel
      ⟨[G]⟩
      (fun idx => diagSsmComplexFwdOwn y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      (fun idx => diagSsmComplexFwdRead s_ptr x_ptr lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      s ∧
    (∀ (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat), diagSsmComplexFwdOwn y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a →
      a.1 = y_ptr ∧ a.2 < length * (batch_size * dim) * 2) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_),
    fun idx a ha => diag_ssm_triton_complexForward_foot_inBounds y_ptr length batch_size dim BLOCK_SIZE G idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      diag_ssm_triton_complexForward_program s_ptr x_ptr y_ptr lambda_ptr
        length batch_size dim BLOCK_SIZE hDim (st.withGridIndex idx)
  · rcases h₁ with ⟨_, t₁, _, j₁, hj₁, hbd₁, c₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, t₂, _, j₂, hj₂, hbd₂, c₂, hc₂, ho₂⟩
    have ⟨hPair, _⟩ := stride2_inj hc₁ hc₂ (ho₁.symm.trans ho₂)
    have ⟨_, hColEq⟩ := stride2_inj hbd₁ hbd₂ hPair
    have ⟨hPidEq, _⟩ := stride2_inj hj₁ hj₂ hColEq
    exact hne (grid1_ext hPidEq)

/-- Owned output cells of 1D program `pid0` in `diag_ssm_triton` complex backward
(`grad_x_ptr`, `grad_s_ptr`, `grad_lambda_ptr`, interleaved real/imag pairs). -/
def diagSsmComplexBwdOwn (grad_s_ptr grad_x_ptr grad_lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fpOr
    (fun a => a.1 = grad_x_ptr ∧ ∃ t : Nat, t < length ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
      ∃ c : Nat, c < 2 ∧ a.2 = (t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)) * 2 + c)
    (fpOr
      (fun a => a.1 = grad_s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
        a.2 = (pid0 * BLOCK_SIZE + j) * 2 + c)
      (fun a => a.1 = grad_lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
        a.2 = (pid0 * BLOCK_SIZE + j) * 2 + c))

/-- Exact read domain of 1D program `pid0` in `diag_ssm_triton` complex backward. -/
def diagSsmComplexBwdRead (s_ptr lambda_ptr y_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE pid0 : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
        a.2 = ((pid0 * BLOCK_SIZE + j) % dim) * 2 + c)
      (fun a => a.1 = grad_y_ptr ∧ ∃ t : Nat, t < length ∧
        ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
        ∃ c : Nat, c < 2 ∧ a.2 = (t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)) * 2 + c))
    (fpOr
      (fun a => a.1 = y_ptr ∧ ∃ t : Nat, t + 1 < length ∧
        ∃ j : Nat, j < BLOCK_SIZE ∧ pid0 * BLOCK_SIZE + j < batch_size * dim ∧
        ∃ c : Nat, c < 2 ∧ a.2 = (t * (batch_size * dim) + (pid0 * BLOCK_SIZE + j)) * 2 + c)
      (fun a => 0 < length ∧ a.1 = s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
        pid0 * BLOCK_SIZE + j < batch_size * dim ∧ ∃ c : Nat, c < 2 ∧
        a.2 = (pid0 * BLOCK_SIZE + j) * 2 + c))

private theorem diag_ssm_triton_complexBackward_program
    (s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    ProgramStructural
      (complexBackwardKernel s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr
        length batch_size dim BLOCK_SIZE).toAlgKernel
      (diagSsmComplexBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      (diagSsmComplexBwdRead s_ptr lambda_ptr y_ptr grad_y_ptr length batch_size dim BLOCK_SIZE (s.pids 0))
      s := by
  let p0 := s.pids 0
  let W := diagSsmComplexBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE p0
  let R := diagSsmComplexBwdRead s_ptr lambda_ptr y_ptr grad_y_ptr length batch_size dim BLOCK_SIZE p0
  let ALoop : Int → WriteFootprint := fun k a =>
    R a ∨ (a.1 = grad_x_ptr ∧ ∃ i : Nat, (i : Int) < k ∧ i < length ∧
      ∃ j : Nat, j < BLOCK_SIZE ∧ p0 * BLOCK_SIZE + j < batch_size * dim ∧
      ∃ c : Nat, c < 2 ∧ a.2 = ((length - 1 - i) * (batch_size * dim) + (p0 * BLOCK_SIZE + j)) * 2 + c)
  let As0 : WriteFootprint := fun a =>
    ALoop (length : Int) a ∨ (a.1 = grad_s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
      p0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = (p0 * BLOCK_SIZE + j) * 2)
  let As1 : WriteFootprint := fun a =>
    As0 a ∨ (a.1 = grad_s_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
      p0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = (p0 * BLOCK_SIZE + j) * 2 + 1)
  let Al0 : WriteFootprint := fun a =>
    As1 a ∨ (a.1 = grad_lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
      p0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = (p0 * BLOCK_SIZE + j) * 2)
  let Al1 : WriteFootprint := fun a =>
    Al0 a ∨ (a.1 = grad_lambda_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧
      p0 * BLOCK_SIZE + j < batch_size * dim ∧ a.2 = (p0 * BLOCK_SIZE + j) * 2 + 1)
  let colTile : Tile .int [BLOCK_SIZE] := ⟨fun i => Int.ofNat (p0 * BLOCK_SIZE + i.1.val)⟩
  let maskTile : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)⟩
  refine ProgramStructural.ofExecStruct (A₁ := Al1) (P := fun _ => True) ?_
    (fun a ha => by
      rcases ha with ⟨hr, t, ht, j, hj, hbd, c, hc, ho⟩ |
        (⟨hr, j, hj, hbd, c, hc, ho⟩ | ⟨hr, j, hj, hbd, c, hc, ho⟩)
      · exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inr (by
          refine ⟨hr, length - 1 - t, by omega, by omega, j, hj, hbd, c, hc, ?_⟩
          have : length - 1 - (length - 1 - t) = t := by omega
          rw [this]; exact ho)))))
      · have hc01 : c = 0 ∨ c = 1 := by omega
        rcases hc01 with rfl | rfl
        · exact Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hj, hbd, by simpa using ho⟩)))
        · exact Or.inl (Or.inl (Or.inr ⟨hr, j, hj, hbd, ho⟩))
      · have hc01 : c = 0 ∨ c = 1 := by omega
        rcases hc01 with rfl | rfl
        · exact Or.inl (Or.inr ⟨hr, j, hj, hbd, by simpa using ho⟩)
        · exact Or.inr ⟨hr, j, hj, hbd, ho⟩)
  dsimp only [complexBackwardKernel, complexBackwardSignature, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s1 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s2 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s3 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, NumericDType.mul]; rfl))) ?_
  rintro s4 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := colTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, NumericDType.add, colTile]
    funext i
    change ((p0 : Int) * (BLOCK_SIZE : Int)) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int)
    push_cast; ring))) ?_
  rintro s5 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := maskTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, Tile.cop, NumericDType.mul, ComparableDType.lt, colTile, maskTile]
    funext i
    change decide (((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) < (batch_size : Int) * (dim : Int)) =
           decide (p0 * BLOCK_SIZE + i.1.val < batch_size * dim)
    rw [← Int.natCast_mul]
    exact decide_eq_decide.mpr Int.ofNat_lt))) ?_
  rintro _ rfl
  -- lambda_real, lambda_imag
  refine ExecStruct.cons_assign_op_ex ?_ (fun vlr => ?_)
  · exact OpStruct.load_region_maskOther_pure
      (offs := ⟨fun i => ((p0 * BLOCK_SIZE + i.1.val) % dim) * 2⟩) (masks := maskTile)
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        simp only [evalOp_castIntToNat_l, evalOp_mul, eval_truncMod]
        rw [evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl)
          (by simp; rfl) (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega)]
        simp [Tile.bop, NumericDType.mul, colTile]
        funext i
        have hc : (p0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by push_cast; ring
        rw [hc, int_tmod_nat]; omega))
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (by simp [opPureTotal])
      (fun i hi => by left; left; exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
  refine ExecStruct.cons_assign_op_ex ?_ (fun vli => ?_)
  · exact OpStruct.load_region_maskOther_pure
      (offs := ⟨fun i => ((p0 * BLOCK_SIZE + i.1.val) % dim) * 2 + 1⟩) (masks := maskTile)
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        simp only [evalOp_castIntToNat_l, evalOp_add, evalOp_mul, eval_truncMod]
        rw [evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl)
          (by simp; rfl) (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega)]
        simp [Tile.bop, NumericDType.mul, NumericDType.add, colTile]
        funext i
        have hc : (p0 : Int) * (BLOCK_SIZE : Int) + (i.1.val : Int) = ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int) := by push_cast; ring
        rw [hc, int_tmod_nat]; omega))
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (by simp [opPureTotal])
      (fun i hi => by left; left; exact ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
  -- 4 zeros_like initializations via pureBlock!
  refine ExecStruct.pureBlock (S := [⟨.real, [BLOCK_SIZE], "lambda_real"⟩, ⟨.real, [BLOCK_SIZE], "lambda_imag"⟩])
    (X := ["length", "batch_size", "dim", "col_offsets", "mask"])
    (l := [_, _, _, _]) ?_ (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  · intro rk hrk
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
    rcases hrk with rfl | rfl <;> simp
  intro s12 hP12
  let Inv : Int → BlockState → Prop := fun _ st =>
    st.regs .int [] "length" = some (Tile.scalar (length : Int)) ∧
    st.regs .int [] "batch_size" = some (Tile.scalar (batch_size : Int)) ∧
    st.regs .int [] "dim" = some (Tile.scalar (dim : Int)) ∧
    st.regs .int [BLOCK_SIZE] "col_offsets" = some colTile ∧
    st.regs .bool [BLOCK_SIZE] "mask" = some maskTile ∧
    (st.regs .real [BLOCK_SIZE] "lambda_real").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "lambda_imag").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "grad_s_real").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "grad_s_imag").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "grad_lambda_real").isSome = Bool.true ∧
    (st.regs .real [BLOCK_SIZE] "grad_lambda_imag").isSome = Bool.true
  refine ExecStruct.cons (ExecStruct.mono_init (ExecStruct.forRangeInt_one (W := W) (A := ALoop) (Inv := Inv)
    (a := 0) (b := (length : Int)) (Int.natCast_nonneg length) ?_ ?_ ?_ ?_ ?_)
    (fun _ h => by rcases h with hR | ⟨_, _, hk, _⟩; exact hR; omega)) ?_
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by
      have hL12 := hP12.2.2.2.2.1 "length" (by decide) .int []
      simp [hL12])
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · refine ⟨by rw [hP12.2.2.2.2.1 "length" (by decide)]; simp,
            by rw [hP12.2.2.2.2.1 "batch_size" (by decide)]; simp,
            by rw [hP12.2.2.2.2.1 "dim" (by decide)]; simp,
            by rw [hP12.2.2.2.2.1 "col_offsets" (by decide)]; simp,
            by rw [hP12.2.2.2.2.1 "mask" (by decide)]; simp,
            hP12.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "lambda_real"⟩ (by simp),
            hP12.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "lambda_imag"⟩ (by simp),
            hP12.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_s_real"⟩ (by simp),
            hP12.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_s_imag"⟩ (by simp),
            hP12.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_lambda_real"⟩ (by simp),
            hP12.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_lambda_imag"⟩ (by simp)⟩
  · intro k hk0 hkL st hInv
    obtain ⟨hLen, hBsz, hDimR, hCol, hMask, hLR, hLI, hGSR, hGSI, hGLR, hGLI⟩ := hInv
    let st0 := st.setReg "i" .int [] (Tile.scalar k)
    let kn := k.toNat
    have hknLt : kn < length := by omega
    let tn := length - 1 - kn
    have htnLt : tn < length := by omega
    have htnInt : (length : Int) - 1 - k = (tn : Int) := by omega
    let offTile : Tile .int [BLOCK_SIZE] :=
      ⟨fun i => Int.ofNat ((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2)⟩
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (tn : Int))
      (OpStruct.of_memFree (A := ALoop k) (by simp [opMemFree]) (by
        simp [st0, hLen, Tile.bop, NumericDType.sub, htnInt]))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := offTile)
      (OpStruct.of_memFree (A := ALoop k) (by simp [opMemFree]) (by
        simp [st0, hBsz, hDimR, hCol, Tile.bop, NumericDType.mul, NumericDType.add, colTile, offTile]
        funext i
        change ((tn : Int) * (batch_size : Int) * (dim : Int) + ((p0 * BLOCK_SIZE + i.1.val : Nat) : Int)) * 2 =
               Int.ofNat ((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2)
        rw [Int.ofNat_eq_natCast]; push_cast; ring))) ?_
    rintro _ rfl
    -- grad_y_real, grad_y_imag (= -tl.load(...))
    refine ExecStruct.cons_assign_op_ex ?_ (fun vgyr => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := ⟨fun i => (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2⟩) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
        (by simp [opPureTotal])
        (fun i hi => by left; left; right; exact ⟨rfl, tn, htnLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
    refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun vtmp vgyi => ?_)
    · exact OpStruct.load_region_maskOther_pure
        (offs := (⟨fun i => (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1⟩ : Tile .nat [BLOCK_SIZE])) (masks := maskTile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, NumericDType.add, offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
        (by simp [opPureTotal])
        (fun i hi => by left; left; right; exact ⟨rfl, tn, htnLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
    -- if t > 0: load s_real, s_imag from y_ptr else from s_ptr
    refine ExecStruct.cons (A₁ := ALoop k)
      (P := fun st5 => ∃ vsr vsi, st5 = ((((((st0.setReg "t" .int [] (Tile.scalar (tn : Int))).setReg "offsets" .int [BLOCK_SIZE] offTile).setReg "grad_y_real" .real [BLOCK_SIZE] vgyr).setReg "__veritile_load_0" .real [BLOCK_SIZE] vtmp).setReg "grad_y_imag" .real [BLOCK_SIZE] vgyi).setReg "s_real" .real [BLOCK_SIZE] vsr).setReg "s_imag" .real [BLOCK_SIZE] vsi)
      (ExecStruct.ifThenElse (b := decide (0 < tn))
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [Tile.cop, ComparableDType.gt])) ?_) ?_
    · by_cases htnPos : 0 < tn
      · simp only [decide_eq_true htnPos, ↓reduceIte]
        refine ExecStruct.cons_assign_op_ex ?_ (fun vsr => ?_)
        · exact OpStruct.load_region_maskOther_pure
            (offs := ⟨fun i => ((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2⟩) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              simp [st0, hBsz, hDimR, Tile.bop, NumericDType.mul, NumericDType.sub, offTile, Int.ofNat_eq_natCast]
              funext i
              have hmul : tn * (batch_size * dim) = (tn - 1) * (batch_size * dim) + batch_size * dim := by
                have h1 : tn = (tn - 1) + 1 := by omega
                conv_lhs => rw [h1]
                rw [Nat.add_mul, Nat.one_mul]
              have heq : (((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 : Nat) : Int) -
                  2 * (batch_size : Int) * (dim : Int) = ((((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 : Nat) : Int) := by
                rw [hmul]; push_cast; ring
              change Int.toNat ((((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 : Nat) : Int) -
                2 * (batch_size : Int) * (dim : Int)) = ((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2
              rw [heq, Int.toNat_natCast]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
            (by simp [opPureTotal])
            (fun i hi => by left; right; left; exact ⟨rfl, tn - 1, by omega, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
        refine ExecStruct.assign_op_ex ?_ (fun vsi => ⟨vsr, vsi, rfl⟩)
        exact OpStruct.load_region_maskOther_pure
          (offs := ⟨fun i => ((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1⟩) (masks := maskTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            simp [st0, hBsz, hDimR, Tile.bop, NumericDType.mul, NumericDType.sub, NumericDType.add, offTile, Int.ofNat_eq_natCast]
            funext i
            have hmul : tn * (batch_size * dim) = (tn - 1) * (batch_size * dim) + batch_size * dim := by
              have h1 : tn = (tn - 1) + 1 := by omega
              conv_lhs => rw [h1]
              rw [Nat.add_mul, Nat.one_mul]
            have heq : (((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 : Nat) : Int) -
                2 * (batch_size : Int) * (dim : Int) + 1 = ((((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1 : Nat) : Int) := by
              rw [hmul]; push_cast; ring
            change Int.toNat ((((tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 : Nat) : Int) -
              2 * (batch_size : Int) * (dim : Int) + 1) = ((tn - 1) * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1
            rw [heq, Int.toNat_natCast]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
          (by simp [opPureTotal])
          (fun i hi => by left; right; left; exact ⟨rfl, tn - 1, by omega, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
      · simp only [decide_eq_false htnPos, Bool.false_eq_true, ↓reduceIte]
        refine ExecStruct.cons_assign_op_ex ?_ (fun vsr => ?_)
        · exact OpStruct.load_region_maskOther_pure
            (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2⟩) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              simp [st0, hCol, Tile.bop, NumericDType.mul, colTile]
              funext i; omega))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
            (by simp [opPureTotal])
            (fun i hi => by left; right; right; exact ⟨by omega, rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
        refine ExecStruct.assign_op_ex ?_ (fun vsi => ⟨vsr, vsi, rfl⟩)
        exact OpStruct.load_region_maskOther_pure
          (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2 + 1⟩) (masks := maskTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            simp [st0, hCol, Tile.bop, NumericDType.mul, NumericDType.add, colTile]
            funext i; omega))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMask]))
          (by simp [opPureTotal])
          (fun i hi => by left; right; right; exact ⟨by omega, rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩)
    · rintro _ ⟨vsr, vsi, rfl⟩
      -- 8 pure FP statements collapsed into ONE pureBlock!
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BLOCK_SIZE], "grad_y_real"⟩, ⟨.real, [BLOCK_SIZE], "grad_y_imag"⟩,
          ⟨.real, [BLOCK_SIZE], "s_real"⟩, ⟨.real, [BLOCK_SIZE], "s_imag"⟩,
          ⟨.real, [BLOCK_SIZE], "grad_s_real"⟩, ⟨.real, [BLOCK_SIZE], "grad_s_imag"⟩,
          ⟨.real, [BLOCK_SIZE], "grad_lambda_real"⟩, ⟨.real, [BLOCK_SIZE], "grad_lambda_imag"⟩,
          ⟨.real, [BLOCK_SIZE], "lambda_real"⟩, ⟨.real, [BLOCK_SIZE], "lambda_imag"⟩])
        (X := ["length", "batch_size", "dim", "col_offsets", "mask", "offsets", "lambda_real", "lambda_imag"])
        (l := [_, _, _, _, _, _, _, _]) (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · simp
          · simp
          · simp
          · simp
          · simpa [st0] using hGSR
          · simpa [st0] using hGSI
          · simpa [st0] using hGLR
          · simpa [st0] using hGLI
          · simpa [st0] using hLR
          · simpa [st0] using hLI)
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
      intro st6 hP6
      have hGXRdef := hP6.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_x_real"⟩ (by simp)
      have hGXIdef := hP6.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_x_imag"⟩ (by simp)
      cases hGXR : st6.regs .real [BLOCK_SIZE] "grad_x_real" with
      | none => simp [hGXR] at hGXRdef
      | some vgxr =>
        cases hGXI : st6.regs .real [BLOCK_SIZE] "grad_x_imag" with
        | none => simp [hGXI] at hGXIdef
        | some vgxi =>
          let AMid : WriteFootprint := fun a =>
            ALoop k a ∨ (a.1 = grad_x_ptr ∧ ∃ j : Nat, j < BLOCK_SIZE ∧ p0 * BLOCK_SIZE + j < batch_size * dim ∧
              a.2 = (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + j)) * 2)
          refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := ALoop k) (A₁ := AMid)
            (offs := (⟨fun i => (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2⟩ : Tile .nat [BLOCK_SIZE]))
            (v := vgxr) (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have hOff6 := hP6.2.2.2.2.1 "offsets" (by decide) .int [BLOCK_SIZE]
              simp [hOff6, offTile, Int.ofNat_eq_natCast]; funext i; norm_cast))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hGXR]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have hM6 := hP6.2.2.2.2.1 "mask" (by decide) .bool [BLOCK_SIZE]
              simp [hM6, st0, hMask]))
            (fun i hi => Or.inl ⟨rfl, tn, htnLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩)
            (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
              ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
          rintro st7 ⟨hregs7, _, _, _⟩
          refine (ExecStruct.store_region_mask (W := W) (A₀ := AMid) (A₁ := ALoop (k + 1))
            (offs := (⟨fun i => (tn * (batch_size * dim) + (p0 * BLOCK_SIZE + i.1.val)) * 2 + 1⟩ : Tile .nat [BLOCK_SIZE]))
            (masks := maskTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have hOff6 := hP6.2.2.2.2.1 "offsets" (by decide) .int [BLOCK_SIZE]
              simp [hregs7, hOff6, offTile, Tile.bop, NumericDType.add, Int.ofNat_eq_natCast]
              funext i; norm_cast))
            (OpStruct.negFloat (d := .real) (v := vgxi) (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hregs7, hGXI])))
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have hM6 := hP6.2.2.2.2.1 "mask" (by decide) .bool [BLOCK_SIZE]
              simp [hregs7, hM6, st0, hMask]))
            (fun i hi => Or.inl ⟨rfl, tn, htnLt, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, rfl⟩)
            (fun reg o hA1 => by
              rcases hA1 with hR | ⟨hr, i', hi', hiL, j, hj, hbd, c, hc, ho⟩
              · exact Or.inl (Or.inl (Or.inl hR))
              · by_cases hik : (i' : Int) < k
                · exact Or.inl (Or.inl (Or.inr ⟨hr, i', hik, hiL, j, hj, hbd, c, hc, ho⟩))
                · have hiEq : i' = kn := by omega
                  subst hiEq
                  have hc01 : c = 0 ∨ c = 1 := by omega
                  rcases hc01 with rfl | rfl
                  · exact Or.inl (Or.inr ⟨hr, j, hj, hbd, by simpa using ho⟩)
                  · exact Or.inr ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)).weaken
            (fun _ h => h) ?_
          rintro st8 ⟨hregs8, _, _, _⟩
          refine ⟨by rw [hregs8, hregs7, hP6.2.2.2.2.1 "length" (by decide)]; simpa [st0] using hLen,
                  by rw [hregs8, hregs7, hP6.2.2.2.2.1 "batch_size" (by decide)]; simpa [st0] using hBsz,
                  by rw [hregs8, hregs7, hP6.2.2.2.2.1 "dim" (by decide)]; simpa [st0] using hDimR,
                  by rw [hregs8, hregs7, hP6.2.2.2.2.1 "col_offsets" (by decide)]; simpa [st0] using hCol,
                  by rw [hregs8, hregs7, hP6.2.2.2.2.1 "mask" (by decide)]; simpa [st0] using hMask,
                  by rw [hregs8, hregs7, hP6.2.2.2.2.1 "lambda_real" (by decide)]; simpa [st0] using hLR,
                  by rw [hregs8, hregs7, hP6.2.2.2.2.1 "lambda_imag" (by decide)]; simpa [st0] using hLI,
                  by rw [hregs8, hregs7]; exact hP6.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_s_real"⟩ (by simp),
                  by rw [hregs8, hregs7]; exact hP6.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_s_imag"⟩ (by simp),
                  by rw [hregs8, hregs7]; exact hP6.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_lambda_real"⟩ (by simp),
                  by rw [hregs8, hregs7]; exact hP6.2.2.2.2.2 ⟨.real, [BLOCK_SIZE], "grad_lambda_imag"⟩ (by simp)⟩
  · intro sEnd hInvEnd
    obtain ⟨_, _, _, hCol, hMask, _, _, hGSRdef, hGSIdef, hGLRdef, hGLIdef⟩ := hInvEnd
    cases hGSR : sEnd.regs .real [BLOCK_SIZE] "grad_s_real" with
    | none => simp [hGSR] at hGSRdef
    | some vgsr =>
      cases hGSI : sEnd.regs .real [BLOCK_SIZE] "grad_s_imag" with
      | none => simp [hGSI] at hGSIdef
      | some vgsi =>
        cases hGLR : sEnd.regs .real [BLOCK_SIZE] "grad_lambda_real" with
        | none => simp [hGLR] at hGLRdef
        | some vglr =>
          cases hGLI : sEnd.regs .real [BLOCK_SIZE] "grad_lambda_imag" with
          | none => simp [hGLI] at hGLIdef
          | some vgli =>
            have hOff0 : ∀ st : BlockState, st.regs .int [BLOCK_SIZE] "col_offsets" = some colTile →
                evalOp (.castIntToNat (.mul .int Broadcast.scalarR (.ref .int [BLOCK_SIZE] "col_offsets") (.constInt 2))) st =
                some ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2⟩ := by
              intro st hc
              simp [hc, Tile.bop, NumericDType.mul, colTile]; funext i; omega
            have hOff1 : ∀ st : BlockState, st.regs .int [BLOCK_SIZE] "col_offsets" = some colTile →
                evalOp (.castIntToNat (.add .int Broadcast.scalarR
                  (.mul .int Broadcast.scalarR (.ref .int [BLOCK_SIZE] "col_offsets") (.constInt 2))
                  (.castNatToInt (.constNat 1)))) st =
                some ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2 + 1⟩ := by
              intro st hc
              simp [hc, Tile.bop, NumericDType.mul, NumericDType.add, colTile]; funext i; omega
            refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := ALoop (length : Int)) (A₁ := As0)
              (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2⟩) (v := vgsr) (masks := maskTile)
              (OpStruct.of_memFree (by simp [opMemFree]) (hOff0 sEnd hCol))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hGSR]))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hMask]))
              (fun i hi => Or.inr (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩))
              (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
                ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
            rintro sE1 ⟨hr1, _, _, _⟩
            refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := As0) (A₁ := As1)
              (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2 + 1⟩) (masks := maskTile)
              (OpStruct.of_memFree (by simp [opMemFree]) (hOff1 sE1 (hr1.symm ▸ hCol)))
              (OpStruct.negFloat (d := .real) (v := vgsi) (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hr1, hGSI])))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hr1, hMask]))
              (fun i hi => Or.inr (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, by ring⟩))
              (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
                ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
            rintro sE2 ⟨hr2, _, _, _⟩
            refine ExecStruct.cons (ExecStruct.store_region_mask (W := W) (A₀ := As1) (A₁ := Al0)
              (offs := ⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2⟩) (v := vglr) (masks := maskTile)
              (OpStruct.of_memFree (by simp [opMemFree]) (hOff0 sE2 (by rw [hr2, hr1]; exact hCol)))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hr2, hr1, hGLR]))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hr2, hr1, hMask]))
              (fun i hi => Or.inr (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 0, by omega, by ring⟩))
              (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
                ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)) ?_
            rintro sE3 ⟨hr3, _, _, _⟩
            refine (ExecStruct.store_region_mask (W := W) (A₀ := Al0) (A₁ := Al1)
              (offs := (⟨fun i => (p0 * BLOCK_SIZE + i.1.val) * 2 + 1⟩ : Tile .nat [BLOCK_SIZE])) (masks := maskTile)
              (OpStruct.of_memFree (by simp [opMemFree]) (hOff1 sE3 (by rw [hr3, hr2, hr1]; exact hCol)))
              (OpStruct.negFloat (d := .real) (v := vgli) (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hr3, hr2, hr1, hGLI])))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hr3, hr2, hr1, hMask]))
              (fun i hi => Or.inr (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, 1, by omega, rfl⟩))
              (fun reg o h => h.imp_right fun ⟨hr, j, hj, hbd, ho⟩ =>
                ⟨(⟨j, hj⟩, PUnit.unit), decide_eq_true hbd, hr.symm, ho.symm⟩)).weaken
              (fun _ h => h) (fun _ _ => trivial)

/-- Per-kernel in-bounds write theorem for `diag_ssm_triton` complex backward kernel. -/
theorem diag_ssm_triton_complexBackward_foot_inBounds
    (grad_s_ptr grad_x_ptr grad_lambda_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat)
    (hOwn : diagSsmComplexBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a) :
    (a.1 = grad_x_ptr ∧ a.2 < length * (batch_size * dim) * 2) ∨
    (a.1 = grad_s_ptr ∧ a.2 < batch_size * dim * 2) ∨
    (a.1 = grad_lambda_ptr ∧ a.2 < batch_size * dim * 2) := by
  rcases hOwn with ⟨hr, t, ht, j, _, hbd, c, hc, ho⟩ |
    (⟨hr, j, _, hbd, c, hc, ho⟩ | ⟨hr, j, _, hbd, c, hc, ho⟩)
  · exact Or.inl ⟨hr, ho ▸ linear2_lt (linear2_lt ht hbd) hc⟩
  · exact Or.inr (Or.inl ⟨hr, ho ▸ linear2_lt hbd hc⟩)
  · exact Or.inr (Or.inr ⟨hr, ho ▸ linear2_lt hbd hc⟩)

/-- Whole-grid structural theorem for `diag_ssm_triton` complex backward kernel
(`DiagSsmTriton.complexBackwardKernel`). Host launcher: `diag_ssm_triton.py:283-307`. -/
theorem diag_ssm_triton_complexBackward_structural
    (s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr : RegionName)
    (length batch_size dim BLOCK_SIZE G : Nat)
    (hDim : 0 < dim) (s : BlockState) :
    GridStructural
      (complexBackwardKernel s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr grad_lambda_ptr grad_y_ptr
        length batch_size dim BLOCK_SIZE).toAlgKernel
      ⟨[G]⟩
      (fun idx => diagSsmComplexBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      (fun idx => diagSsmComplexBwdRead s_ptr lambda_ptr y_ptr grad_y_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0))
      s ∧
    (∀ (idx : GridIndex ⟨[G]⟩) (a : RegionName × Nat), diagSsmComplexBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (idx.toPids 0) a →
      (a.1 = grad_x_ptr ∧ a.2 < length * (batch_size * dim) * 2) ∨
      (a.1 = grad_s_ptr ∧ a.2 < batch_size * dim * 2) ∨
      (a.1 = grad_lambda_ptr ∧ a.2 < batch_size * dim * 2)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_),
    fun idx a ha => diag_ssm_triton_complexBackward_foot_inBounds grad_s_ptr grad_x_ptr grad_lambda_ptr
      length batch_size dim BLOCK_SIZE G idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      diag_ssm_triton_complexBackward_program s_ptr lambda_ptr y_ptr grad_s_ptr grad_x_ptr
        grad_lambda_ptr grad_y_ptr length batch_size dim BLOCK_SIZE hDim (st.withGridIndex idx)
  · have extract : ∀ (i : GridIndex ⟨[G]⟩),
        diagSsmComplexBwdOwn grad_s_ptr grad_x_ptr grad_lambda_ptr length batch_size dim BLOCK_SIZE (i.toPids 0) (r, o) →
        ∃ t j c, j < BLOCK_SIZE ∧ i.toPids 0 * BLOCK_SIZE + j < batch_size * dim ∧ c < 2 ∧
          o = (t * (batch_size * dim) + (i.toPids 0 * BLOCK_SIZE + j)) * 2 + c := by
      intro i hi
      rcases hi with ⟨_, t, _, j, hj, hbd, c, hc, ho⟩ |
        (⟨_, j, hj, hbd, c, hc, ho⟩ | ⟨_, j, hj, hbd, c, hc, ho⟩)
      · exact ⟨t, j, c, hj, hbd, hc, ho⟩
      · exact ⟨0, j, c, hj, hbd, hc, by simpa using ho⟩
      · exact ⟨0, j, c, hj, hbd, hc, by simpa using ho⟩
    obtain ⟨t₁, j₁, c₁, hj₁, hbd₁, hc₁, ho₁⟩ := extract i₁ h₁
    obtain ⟨t₂, j₂, c₂, hj₂, hbd₂, hc₂, ho₂⟩ := extract i₂ h₂
    have ⟨hPair, _⟩ := stride2_inj hc₁ hc₂ (ho₁.symm.trans ho₂)
    have ⟨_, hColEq⟩ := stride2_inj hbd₁ hbd₂ hPair
    have ⟨hPidEq, _⟩ := stride2_inj hj₁ hj₂ hColEq
    exact hne (grid1_ext hPidEq)

end DiagSsmTritonRow

/-! ## Row 3: `chunk_delta_fwd` (`ChunkDeltaFwd.sourceKernel`) -/

section ChunkDeltaFwdRow

open VeriTile.Bench.Repairs.ChunkDeltaFwd

/-- Owned output cells of 3D program `(0, i_v, i_bh)` in `chunk_delta_fwd`
(`"history"`, `"corrected"`, and optionally `"final"`). -/
def chunkDeltaFwdOwn (p : Parameters) (i_v i_bh : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = "history" ∧ ∃ i_t : Nat, i_t < p.NT ∧
        ∃ r : Nat, r < p.BK ∧ r < p.K ∧
        ∃ c : Nat, c < p.BV ∧ i_v * p.BV + c < p.V ∧
          a.2 = i_bh * (p.NT * p.K * p.V) + i_t * (p.K * p.V) + r * p.V + (i_v * p.BV + c))
      (fun a => a.1 = "corrected" ∧ ∃ i_t : Nat, i_t < p.NT ∧
        ∃ i_c : Nat, i_c < (p.BT + p.BC - 1) / p.BC ∧
        ∃ r : Nat, r < p.BC ∧ i_t * p.BT + i_c * p.BC + r < p.T ∧
        ∃ c : Nat, c < p.BV ∧ i_v * p.BV + c < p.V ∧
          a.2 = i_bh * (p.T * p.V) + (i_t * p.BT + i_c * p.BC + r) * p.V + (i_v * p.BV + c)))
    (fun a => p.storeFinal = Bool.true ∧ a.1 = "final" ∧
      ∃ r : Nat, r < p.BK ∧ r < p.K ∧
      ∃ c : Nat, c < p.BV ∧ i_v * p.BV + c < p.V ∧
        a.2 = i_bh * (p.K * p.V) + r * p.V + (i_v * p.BV + c))

/-- Exact read domain of 3D program `(0, i_v, i_bh)` in `chunk_delta_fwd`
(`"initial"` when `useSeed`, `"key"`, `"weight"`, `"value"`). -/
def chunkDeltaFwdRead (p : Parameters) (i_v i_bh : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => p.useSeed = Bool.true ∧ a.1 = "initial" ∧
        ∃ r : Nat, r < p.BK ∧ r < p.K ∧
        ∃ c : Nat, c < p.BV ∧ i_v * p.BV + c < p.V ∧
          a.2 = i_bh * (p.K * p.V) + r * p.V + (i_v * p.BV + c))
      (fun a => a.1 = "key" ∧ ∃ i_t : Nat, i_t < p.NT ∧
        ∃ i_c : Nat, i_c < (p.BT + p.BC - 1) / p.BC ∧
        ∃ r : Nat, r < p.BK ∧ r < p.K ∧
        ∃ c : Nat, c < p.BC ∧ i_t * p.BT + i_c * p.BC + c < p.T ∧
          a.2 = i_bh * (p.T * p.K) + r + (i_t * p.BT + i_c * p.BC + c) * p.K))
    (fpOr
      (fun a => a.1 = "weight" ∧ ∃ i_t : Nat, i_t < p.NT ∧
        ∃ i_c : Nat, i_c < (p.BT + p.BC - 1) / p.BC ∧
        ∃ r : Nat, r < p.BC ∧ i_t * p.BT + i_c * p.BC + r < p.T ∧
        ∃ c : Nat, c < p.BK ∧ c < p.K ∧
          a.2 = (i_bh / p.H) * p.wBatch + (i_bh % p.H) * p.wHead +
                (i_t * p.BT + i_c * p.BC + r) * p.wTime + c * p.wDim)
      (fun a => a.1 = "value" ∧ ∃ i_t : Nat, i_t < p.NT ∧
        ∃ i_c : Nat, i_c < (p.BT + p.BC - 1) / p.BC ∧
        ∃ r : Nat, r < p.BC ∧ i_t * p.BT + i_c * p.BC + r < p.T ∧
        ∃ c : Nat, c < p.BV ∧ i_v * p.BV + c < p.V ∧
          a.2 = i_bh * (p.T * p.V) + (i_t * p.BT + i_c * p.BC + r) * p.V + (i_v * p.BV + c)))

theorem chunk_delta_fwd_toAlgorithm_ok (p : Parameters) :
    let ck := sourceKernel p
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  rfl

private theorem chunk_delta_fwd_program (p : Parameters) (hH : 0 < p.H)
    (s : BlockState) (hik0 : s.pids 0 = 0) :
    ProgramStructural (sourceKernel p).toAlgKernel
      (chunkDeltaFwdOwn p (s.pids 1) (s.pids 2))
      (chunkDeltaFwdRead p (s.pids 1) (s.pids 2))
      s := by
  let iv := s.pids 1
  let ibh := s.pids 2
  let NC := (p.BT + p.BC - 1) / p.BC
  let W := chunkDeltaFwdOwn p iv ibh
  let R := chunkDeltaFwdRead p iv ibh
  let AOuter : Nat → WriteFootprint := fun t a =>
    R a ∨
    (a.1 = "history" ∧ ∃ i_t : Nat, i_t < t ∧ i_t < p.NT ∧
      ∃ r : Nat, r < p.BK ∧ r < p.K ∧
      ∃ c : Nat, c < p.BV ∧ iv * p.BV + c < p.V ∧
        a.2 = ibh * (p.NT * p.K * p.V) + i_t * (p.K * p.V) + r * p.V + (iv * p.BV + c)) ∨
    (a.1 = "corrected" ∧ ∃ i_t : Nat, i_t < t ∧ i_t < p.NT ∧
      ∃ i_c : Nat, i_c < NC ∧
      ∃ r : Nat, r < p.BC ∧ i_t * p.BT + i_c * p.BC + r < p.T ∧
      ∃ c : Nat, c < p.BV ∧ iv * p.BV + c < p.V ∧
        a.2 = ibh * (p.T * p.V) + (i_t * p.BT + i_c * p.BC + r) * p.V + (iv * p.BV + c))
  let AFinal : WriteFootprint := fun a =>
    AOuter p.NT a ∨ (p.storeFinal = Bool.true ∧ a.1 = "final" ∧
      ∃ r : Nat, r < p.BK ∧ r < p.K ∧
      ∃ c : Nat, c < p.BV ∧ iv * p.BV + c < p.V ∧
        a.2 = ibh * (p.K * p.V) + r * p.V + (iv * p.BV + c))
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_
    (fun a ha => by
      rcases ha with (⟨hr, it, hit, r, hrB, hrK, c, hcB, hcV, ho⟩ |
        ⟨hr, it, hit, ic, hic, r, hrB, hrT, c, hcB, hcV, ho⟩) | ⟨hsf, hr, r, hrB, hrK, c, hcB, hcV, ho⟩
      · exact Or.inl (Or.inr (Or.inl ⟨hr, it, hit, hit, r, hrB, hrK, c, hcB, hcV, ho⟩))
      · exact Or.inl (Or.inr (Or.inr ⟨hr, it, hit, hit, ic, hic, r, hrB, hrT, c, hcB, hcV, ho⟩))
      · exact Or.inr ⟨hsf, hr, r, hrB, hrK, c, hcB, hcV, ho⟩)
  dsimp only [sourceKernel, callSignature, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- Stmt 1: tuple assign i_k, i_v, i_bh = pid(0), pid(1), pid(2)
  refine ExecStruct.flatten_ifThen_true ?_
  dsimp only [List.cons_append, List.nil_append]
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [hik0]; rfl))) ?_
  rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro _ rfl
  -- Stmt 2: b_h = tl.zeros([BK, BV], float32)
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [evalOp]; rfl))) ?_
  rintro _ rfl
  -- Stmt 3: if USE_INITIAL_STATE: p_h0 = ...; b_h = load(p_h0)
  refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R)
      (P := fun st =>
        st.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
        st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
        st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
        (st.regs .real [p.BK, p.BV] "b_h").isSome = Bool.true)
      (b := p.useSeed) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
  · cases hseed : p.useSeed with
    | «false» =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨⟨by simp, by simp [iv], by simp [ibh], by simp⟩, fun _ h => h⟩
    | «true» =>
      simp only [↓reduceIte]
      let bp0 : BlockPtr := BlockPtr.mk "initial" (ibh * p.K * p.V) [p.K, p.V] [p.BK, p.BV] [p.V, 1] [0, iv * p.BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bp0⟩) (OpStruct.of_memFree (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, Tile.bop, NumericDType.mul, bp0]; rfl))) ?_
      rintro _ rfl
      refine ExecStruct.hoisted_load
        (P := fun st => st.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
          st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
          st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
          (st.regs .real [p.BK, p.BV] "b_h").isSome = Bool.true)
        [] ?_ (fun _ h => by cases h) (by simp [opPureTotal])
        (fun _ _ => ⟨by simp, by simp [iv], by simp [ibh], by simp⟩)
      exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bp0⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bp0, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
          left; left
          exact ⟨hseed, rfl, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, by ring⟩)
  · intro s8 ⟨hIK8, hIV8, hIBH8, hBH8⟩
    -- Stmt 4: for i_t in range(NT)
    let InvOuter : Nat → BlockState → Prop := fun _ st =>
      st.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
      st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
      st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
      (st.regs .real [p.BK, p.BV] "b_h").isSome = Bool.true
    refine ExecStruct.cons (ExecStruct.mono_init (ExecStruct.forLoop (W := W) (A := AOuter) (Inv := InvOuter)
      ⟨hIK8, hIV8, hIBH8, hBH8⟩ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, h0, _⟩ | ⟨_, _, h0, _⟩; exact hR; omega; omega)) ?_
    · intro it hit st ⟨hIK, hIV, hIBH, hBH⟩
      let st0 := st.setReg "i_t" .nat [] (Tile.scalar it)
      -- p_h = make_block_ptr("history" + i_bh * s_h_h + i_t * K * V, ...)
      let bph : BlockPtr := BlockPtr.mk "history" (ibh * (p.NT * p.K * p.V) + it * p.K * p.V) [p.K, p.V] [p.BK, p.BV] [p.V, 1] [0, iv * p.BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (A := AOuter it) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, st0, hIK, hIV, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]))) ?_
      rintro st1 rfl
      -- tl.store(p_h, b_h, boundary_check=(0, 1))
      cases hBHeq : st.regs .real [p.BK, p.BV] "b_h" with
      | none => simp [hBHeq] at hBH
      | some vbh =>
        let AInner : Nat → WriteFootprint := fun ic a =>
          AOuter it a ∨
          (a.1 = "history" ∧ ∃ r : Nat, r < p.BK ∧ r < p.K ∧
            ∃ c : Nat, c < p.BV ∧ iv * p.BV + c < p.V ∧
              a.2 = ibh * (p.NT * p.K * p.V) + it * (p.K * p.V) + r * p.V + (iv * p.BV + c)) ∨
          (a.1 = "corrected" ∧ ∃ i_c : Nat, i_c < ic ∧ i_c < NC ∧
            ∃ r : Nat, r < p.BC ∧ it * p.BT + i_c * p.BC + r < p.T ∧
            ∃ c : Nat, c < p.BV ∧ iv * p.BV + c < p.V ∧
              a.2 = ibh * (p.T * p.V) + (it * p.BT + i_c * p.BC + r) * p.V + (iv * p.BV + c))
        refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := AOuter it) (A₁ := AInner 0)
          (S := [⟨.real, [p.BK, p.BV], "b_h"⟩])
          (ptrs := ⟨fun _ => bph⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp [st0, hBHeq])
          (by simp [opPureTotal])
          (fun i hi => by
            simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
            left; left
            exact ⟨rfl, it, hit, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, by ring⟩)
          (fun reg o hA => by
            rcases hA with hO | ⟨hr, r, hrB, hrK, c, hcB, hcV, ho⟩ | ⟨_, ic, hic, _⟩
            · exact Or.inl hO
            · refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bph, hrK, hcV]
              · simp [TileShape.indexToList, bph]; dsimp at ho; rw [ho]; ring
            · omega)) ?_
        rintro st2 ⟨hr2, _, _, _⟩
        -- b_h_cumsum = zeros([BK, BV], float32)
        refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := AInner 0) (by simp [opMemFree]) (by simp [evalOp]; rfl))) ?_
        rintro st3 rfl
        -- Inner loop: for i_c in range(cdiv(BT, BC))
        let InvInner : Nat → BlockState → Prop := fun _ sti =>
          sti.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
          sti.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
          sti.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
          sti.regs .nat [] "i_t" = some (Tile.scalar it) ∧
          (sti.regs .real [p.BK, p.BV] "b_h").isSome = Bool.true ∧
          (sti.regs .real [p.BK, p.BV] "b_h_cumsum").isSome = Bool.true
        refine ExecStruct.cons (ExecStruct.forLoop (W := W) (A := AInner) (Inv := InvInner)
          ⟨by simp [hr2, st0, hIK], by simp [hr2, st0, hIV], by simp [hr2, st0, hIBH],
           by simp [hr2, st0], by simp [hr2, st0, hBHeq], by simp⟩ ?_) ?_
        · intro ic hic sti ⟨hIKi, hIVi, hIBHi, hITi, hBHi, hCumI⟩
          let sti0 := sti.setReg "i_c" .nat [] (Tile.scalar ic)
          let bpk : BlockPtr := BlockPtr.mk "key" (ibh * (p.T * p.K)) [p.K, p.T] [p.BK, p.BC] [1, p.K] [0, it * p.BT + ic * p.BC]
          let bpd : BlockPtr := BlockPtr.mk "weight" ((ibh / p.H) * p.wBatch + (ibh % p.H) * p.wHead) [p.T, p.K] [p.BC, p.BK] [p.wTime, p.wDim] [it * p.BT + ic * p.BC, 0]
          let bpv : BlockPtr := BlockPtr.mk "value" (ibh * (p.T * p.V)) [p.T, p.V] [p.BC, p.BV] [p.V, 1] [it * p.BT + ic * p.BC, iv * p.BV]
          let bpvn : BlockPtr := BlockPtr.mk "corrected" (ibh * (p.T * p.V)) [p.T, p.V] [p.BC, p.BV] [p.V, 1] [it * p.BT + ic * p.BC, iv * p.BV]
          -- p_k, p_d, p_v, p_v_new
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩)
            (OpStruct.of_memFree (A := AInner ic) (by simp [opMemFree, opMemFreeList]) (by
              simp [evalOp, sti0, hIKi, hIBHi, hITi, Tile.bop, NumericDType.mul, NumericDType.add, bpk]))) ?_
          rintro _ rfl
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpd⟩)
            (OpStruct.of_memFree (A := AInner ic) (by simp [opMemFree, opMemFreeList]) (by
              have hHne : p.H ≠ 0 := by omega
              simp [evalOp, sti0, hIKi, hIBHi, hITi, hHne, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add,
                ComparableDType.ne, IntegralDType.floorDiv, IntegralDType.mod, bpd]))) ?_
          rintro _ rfl
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩)
            (OpStruct.of_memFree (A := AInner ic) (by simp [opMemFree, opMemFreeList]) (by
              simp [evalOp, sti0, hIVi, hIBHi, hITi, Tile.bop, NumericDType.mul, NumericDType.add, bpv]))) ?_
          rintro _ rfl
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpvn⟩)
            (OpStruct.of_memFree (A := AInner ic) (by simp [opMemFree, opMemFreeList]) (by
              simp [evalOp, sti0, hIVi, hIBHi, hITi, Tile.bop, NumericDType.mul, NumericDType.add, bpvn]))) ?_
          rintro _ rfl
          -- Load b_k, b_d, b_v
          refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
          · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
              (fun i hi => by
                simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                  decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
                exact Or.inl (Or.inl (Or.inl (Or.inr ⟨rfl, it, hit, ic, hic, i.1.val, i.1.isLt, hi.1,
                  i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))))
          refine ExecStruct.cons_assign_op_ex ?_ (fun vbd => ?_)
          · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpd⟩)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
              (fun i hi => by
                simp only [TileShape.indexToList, bpd, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                  decide_eq_true_eq, Nat.zero_add] at hi ⊢
                exact Or.inl (Or.inl (Or.inr (Or.inl ⟨rfl, it, hit, ic, hic, i.1.val, i.1.isLt, hi.1,
                  i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))))
          refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
          · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
              (fun i hi => by
                simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                  decide_eq_true_eq, Nat.mul_one] at hi ⊢
                exact Or.inl (Or.inl (Or.inr (Or.inr ⟨rfl, it, hit, ic, hic, i.1.val, i.1.isLt, hi.1,
                  i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))))
          -- b_v -= tl.dot(b_d, b_h, allow_tf32=False) (pure opaque FP!)
          refine ExecStruct.cons_assign_pureTotal (S := [⟨.real, [p.BC, p.BV], "b_v"⟩, ⟨.real, [p.BC, p.BK], "b_d"⟩,
              ⟨.real, [p.BK, p.BV], "b_h"⟩]) ?_ (by simp [opPureTotal]) (fun vbv' => ?_)
          · intro rk hrk
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl
            · simp
            · simp
            · simpa [sti0] using hBHi
          -- tl.store(p_v_new, b_v, boundary_check=(0, 1))
          refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := AInner ic) (A₁ := AInner (ic + 1))
            (S := [⟨.real, [p.BC, p.BV], "b_v"⟩])
            (ptrs := ⟨fun _ => bpvn⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [TileShape.indexToList, bpvn, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              exact Or.inl (Or.inr ⟨rfl, it, hit, ic, hic, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))
            (fun reg o hA1 => by
              rcases hA1 with hO | hH1 | ⟨hr, ic', hic', hicNC, r, hrB, hrT, c, hcB, hcV, ho⟩
              · exact Or.inl (Or.inl hO)
              · exact Or.inl (Or.inr (Or.inl hH1))
              · by_cases hlt : ic' < ic
                · exact Or.inl (Or.inr (Or.inr ⟨hr, ic', hlt, hicNC, r, hrB, hrT, c, hcB, hcV, ho⟩))
                · have hEq : ic' = ic := by omega
                  subst hEq
                  refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
                  · simp [TileShape.indexToList, bpvn, hrT, hcV]
                  · simp [TileShape.indexToList, bpvn]; dsimp at ho; rw [ho])) ?_
          rintro sti9 ⟨hri9, _, _, _⟩
          -- b_h_cumsum += tl.dot(b_k, b_v, allow_tf32=False) (pure opaque FP!)
          have hSi9 : RegsDef [⟨.real, [p.BK, p.BV], "b_h_cumsum"⟩, ⟨.real, [p.BK, p.BC], "b_k"⟩,
              ⟨.real, [p.BC, p.BV], "b_v"⟩] sti9 := by
            intro rk hrk
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl
            · rw [hri9]; simpa [sti0] using hCumI
            · rw [hri9]; simp
            · rw [hri9]; simp
          refine (ExecStruct.assign_pureTotal (W := W) (A := AInner (ic + 1)) hSi9 (by simp [opPureTotal])).weaken
            (fun _ h => h) ?_
          rintro sti10 ⟨_, rfl⟩
          exact ⟨by simp [hri9, sti0, hIKi], by simp [hri9, sti0, hIVi], by simp [hri9, sti0, hIBHi],
                 by simp [hri9, sti0, hITi], by simpa [hri9, sti0] using hBHi, by simp⟩
        · intro stAfterInner ⟨hIKa, hIVa, hIBHa, _, hBHa, hCumA⟩
          -- b_h += b_h_cumsum
          have hSa : RegsDef [⟨.real, [p.BK, p.BV], "b_h"⟩, ⟨.real, [p.BK, p.BV], "b_h_cumsum"⟩] stAfterInner := by
            intro rk hrk
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl
            · exact hBHa
            · exact hCumA
          refine (ExecStruct.assign_pureTotal (W := W) (A := AInner NC) hSa (by simp [opPureTotal])).weaken
            (fun a ha => by
              rcases ha with hR | ⟨hr, it', hit', hitNT, r, hrB, hrK, c, hcB, hcV, ho⟩ |
                ⟨hr, it', hit', hitNT, ic, hic, r, hrB, hrT, c, hcB, hcV, ho⟩
              · exact Or.inl (Or.inl hR)
              · by_cases hlt : it' < it
                · exact Or.inl (Or.inr (Or.inl ⟨hr, it', hlt, hitNT, r, hrB, hrK, c, hcB, hcV, ho⟩))
                · have hEq : it' = it := by omega
                  subst hEq
                  exact Or.inr (Or.inl ⟨hr, r, hrB, hrK, c, hcB, hcV, ho⟩)
              · by_cases hlt : it' < it
                · exact Or.inl (Or.inr (Or.inr ⟨hr, it', hlt, hitNT, ic, hic, r, hrB, hrT, c, hcB, hcV, ho⟩))
                · have hEq : it' = it := by omega
                  subst hEq
                  exact Or.inr (Or.inr ⟨hr, ic, hic, hic, r, hrB, hrT, c, hcB, hcV, ho⟩)) ?_
          rintro _ ⟨_, rfl⟩
          exact ⟨by simp [hIKa], by simp [hIVa], by simp [hIBHa], by simp⟩
    · intro sAfterLoop ⟨hIKl, hIVl, hIBHl, hBHl⟩
      -- Stmt 5: if STORE_FINAL_STATE: p_ht = ...; store(p_ht, b_h)
      refine (ExecStruct.ifThen (W := W) (A₀ := AOuter p.NT) (A₁ := AFinal) (b := p.storeFinal) (P := fun _ => True)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_).weaken (fun _ h => h) (fun _ _ => trivial)
      cases hsf : p.storeFinal with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨trivial, fun a ha => ?_⟩
        rcases ha with hO | ⟨habs, _⟩
        · exact hO
        · simp [hsf] at habs
      | «true» =>
        simp only [↓reduceIte]
        let bpht : BlockPtr := BlockPtr.mk "final" (ibh * p.K * p.V) [p.K, p.V] [p.BK, p.BV] [p.V, 1] [0, iv * p.BV]
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpht⟩)
          (OpStruct.of_memFree (by simp [opMemFree, opMemFreeList]) (by
            simp [evalOp, hIKl, hIVl, hIBHl, Tile.bop, NumericDType.mul, bpht]))) ?_
        rintro _ rfl
        cases hBHeq : sAfterLoop.regs .real [p.BK, p.BV] "b_h" with
        | none => simp [hBHeq] at hBHl
        | some vbh =>
          refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := AOuter p.NT) (A₁ := AFinal)
            (S := [⟨.real, [p.BK, p.BV], "b_h"⟩])
            (ptrs := ⟨fun _ => bpht⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp [hBHeq])
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [TileShape.indexToList, bpht, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
              exact Or.inr ⟨hsf, rfl, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, by ring⟩)
            (fun reg o hA => by
              rcases hA with hO | ⟨_, hr, r, hrB, hrK, c, hcB, hcV, ho⟩
              · exact Or.inl hO
              · refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
                · simp [TileShape.indexToList, bpht, hrK, hcV]
                · simp [TileShape.indexToList, bpht]; dsimp at ho; rw [ho]; ring)).weaken
            (fun _ h => h) (fun _ _ => trivial)

/-- Per-kernel in-bounds write theorem for `chunk_delta_fwd` (`ChunkDeltaFwd.sourceKernel`). -/
theorem chunk_delta_fwd_foot_inBounds (p : Parameters) (NV BH : Nat)
    (idx : GridIndex ⟨[1, NV, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkDeltaFwdOwn p (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = "history" ∧ a.2 < BH * (p.NT * p.K * p.V)) ∨
    (a.1 = "corrected" ∧ a.2 < BH * (p.T * p.V)) ∨
    (p.storeFinal = Bool.true ∧ a.1 = "final" ∧ a.2 < BH * (p.K * p.V)) := by
  rcases hOwn with (⟨hr, it, hit, r, _, hrK, c, _, hcV, ho⟩ |
      ⟨hr, it, _, ic, _, r, _, hrT, c, _, hcV, ho⟩) |
      ⟨hsf, hr, r, _, hrK, c, _, hcV, ho⟩
  · left; refine ⟨hr, ?_⟩
    have h1 : it * (p.K * p.V) + (r * p.V + (idx.toPids 1 * p.BV + c)) < p.NT * p.K * p.V := by
      rw [Nat.mul_assoc]; exact linear2_lt hit (linear2_lt hrK hcV)
    have h2 := linear2_lt (grid3_pid2_lt idx) h1
    rw [ho]; omega
  · right; left; refine ⟨hr, ?_⟩
    have h2 := linear2_lt (grid3_pid2_lt idx) (linear2_lt hrT hcV)
    rw [ho]; omega
  · right; right; refine ⟨hsf, hr, ?_⟩
    have h2 := linear2_lt (grid3_pid2_lt idx) (linear2_lt hrK hcV)
    rw [ho]; omega

/-- Whole-grid structural theorem for `chunk_delta_fwd` (`ChunkDeltaFwd.sourceKernel`).
Host launcher: `chunk_delta_fwd.py:155` launches grid `(1, NV, B * H)` (axis 0 fixed to `1`
so `i_k = 0`, preventing cross-program write races on `"corrected"` which omits `i_k`).
Only `0 < p.H` is required (for `i_bh // H` and `i_bh % H`); cross-program write-disjointness
holds for any `NV` and `BH` from the canonical dense tensor strides embedded in `sourceKernel`. -/
theorem chunk_delta_fwd_structural (p : Parameters) (NV BH : Nat) (hH : 0 < p.H) (s : BlockState) :
    GridStructural (sourceKernel p).toAlgKernel ⟨[1, NV, BH]⟩
      (fun idx => chunkDeltaFwdOwn p (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkDeltaFwdRead p (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[1, NV, BH]⟩) (a : RegionName × Nat), chunkDeltaFwdOwn p (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = "history" ∧ a.2 < BH * (p.NT * p.K * p.V)) ∨
      (a.1 = "corrected" ∧ a.2 < BH * (p.T * p.V)) ∨
      (p.storeFinal = Bool.true ∧ a.1 = "final" ∧ a.2 < BH * (p.K * p.V))) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_),
    fun idx a ha => chunk_delta_fwd_foot_inBounds p NV BH idx a ha⟩
  · have hik0 : (st.withGridIndex idx).pids 0 = 0 := by
      have hlt : idx.toPids 0 < 1 := grid3_pid0_lt idx
      simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using (by omega : idx.toPids 0 = 0)
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunk_delta_fwd_program p hH (st.withGridIndex idx) hik0
  · have h0eq : i₁.toPids 0 = i₂.toPids 0 := by
      have := grid3_pid0_lt i₁; have := grid3_pid0_lt i₂; omega
    rcases h₁ with (⟨hr₁, it₁, hit₁, r₁, _, hrK₁, c₁, hcB₁, hcV₁, ho₁⟩ |
        ⟨hr₁, it₁, _, ic₁, _, r₁, _, hrT₁, c₁, hcB₁, hcV₁, ho₁⟩) |
        ⟨_, hr₁, r₁, _, hrK₁, c₁, hcB₁, hcV₁, ho₁⟩
    · rcases h₂ with (⟨_, it₂, hit₂, r₂, _, hrK₂, c₂, hcB₂, hcV₂, ho₂⟩ | ⟨hr₂, _⟩) | ⟨_, hr₂, _⟩
      · have hEq : i₁.toPids 2 * (p.NT * p.K * p.V) + (it₁ * (p.K * p.V) + (r₁ * p.V + (i₁.toPids 1 * p.BV + c₁))) =
                   i₂.toPids 2 * (p.NT * p.K * p.V) + (it₂ * (p.K * p.V) + (r₂ * p.V + (i₂.toPids 1 * p.BV + c₂))) := by
          have := ho₁.symm.trans ho₂; omega
        have hb₁ : it₁ * (p.K * p.V) + (r₁ * p.V + (i₁.toPids 1 * p.BV + c₁)) < p.NT * p.K * p.V := by
          rw [Nat.mul_assoc]; exact linear2_lt hit₁ (linear2_lt hrK₁ hcV₁)
        have hb₂ : it₂ * (p.K * p.V) + (r₂ * p.V + (i₂.toPids 1 * p.BV + c₂)) < p.NT * p.K * p.V := by
          rw [Nat.mul_assoc]; exact linear2_lt hit₂ (linear2_lt hrK₂ hcV₂)
        have ⟨h2eq, hrem1⟩ := stride2_inj hb₁ hb₂ hEq
        have ⟨_, hrem2⟩ := stride2_inj (linear2_lt hrK₁ hcV₁) (linear2_lt hrK₂ hcV₂) hrem1
        have ⟨_, hrem3⟩ := stride2_inj hcV₁ hcV₂ hrem2
        have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hrem3
        exact hne (grid3_ext h0eq h1eq h2eq)
      · exact absurd (hr₁.symm.trans hr₂) (by decide)
      · exact absurd (hr₁.symm.trans hr₂) (by decide)
    · rcases h₂ with (⟨hr₂, _⟩ | ⟨_, it₂, _, ic₂, _, r₂, _, hrT₂, c₂, hcB₂, hcV₂, ho₂⟩) | ⟨_, hr₂, _⟩
      · exact absurd (hr₁.symm.trans hr₂) (by decide)
      · have hEq : i₁.toPids 2 * (p.T * p.V) + ((it₁ * p.BT + ic₁ * p.BC + r₁) * p.V + (i₁.toPids 1 * p.BV + c₁)) =
                   i₂.toPids 2 * (p.T * p.V) + ((it₂ * p.BT + ic₂ * p.BC + r₂) * p.V + (i₂.toPids 1 * p.BV + c₂)) := by
          have := ho₁.symm.trans ho₂; omega
        have ⟨h2eq, hrem1⟩ := stride2_inj (linear2_lt hrT₁ hcV₁) (linear2_lt hrT₂ hcV₂) hEq
        have ⟨_, hrem2⟩ := stride2_inj hcV₁ hcV₂ hrem1
        have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hrem2
        exact hne (grid3_ext h0eq h1eq h2eq)
      · exact absurd (hr₁.symm.trans hr₂) (by decide)
    · rcases h₂ with (⟨hr₂, _⟩ | ⟨hr₂, _⟩) | ⟨_, _, r₂, _, hrK₂, c₂, hcB₂, hcV₂, ho₂⟩
      · exact absurd (hr₁.symm.trans hr₂) (by decide)
      · exact absurd (hr₁.symm.trans hr₂) (by decide)
      · have hEq : i₁.toPids 2 * (p.K * p.V) + (r₁ * p.V + (i₁.toPids 1 * p.BV + c₁)) =
                   i₂.toPids 2 * (p.K * p.V) + (r₂ * p.V + (i₂.toPids 1 * p.BV + c₂)) := by
          have := ho₁.symm.trans ho₂; omega
        have ⟨h2eq, hrem1⟩ := stride2_inj (linear2_lt hrK₁ hcV₁) (linear2_lt hrK₂ hcV₂) hEq
        have ⟨_, hrem2⟩ := stride2_inj hcV₁ hcV₂ hrem1
        have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hrem2
        exact hne (grid3_ext h0eq h1eq h2eq)

end ChunkDeltaFwdRow

/-! ## Row 6: `chunk_gla_simple` (`ChunkGlaSimpleMinDotTile.originalKernel`) -/

section ChunkGlaSimpleRow

open VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile

/-- Owned output cells of 3D program `(i_v, i_t, i_bh)` in `chunk_gla_simple` (`o`). -/
def chunkGlaSimpleOwn (o : RegionName) (s_v_h s_v_t T V BT BV i_v i_t i_bh : Nat) : WriteFootprint :=
  fun a => a.1 = o ∧
    ∃ r : Nat, r < BT ∧ i_t * BT + r < T ∧
    ∃ c : Nat, c < BV ∧ i_v * BV + c < V ∧
      a.2 = i_bh * s_v_h + (i_t * BT + r) * s_v_t + (i_v * BV + c)

/-- Exact read domain of 3D program `(i_v, i_t, i_bh)` in `chunk_gla_simple`
(`q`, `k`, `h`, `g`, `v`, balanced binary `fpOr`-tree). -/
def chunkGlaSimpleRead (q k v h g : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV i_v i_t i_bh : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = q ∧ ∃ ik : Nat, ik < (K + BK - 1) / BK ∧
        ∃ r : Nat, r < BT ∧ i_t * BT + r < T ∧
        ∃ j : Nat, j < BK ∧ ik * BK + j < K ∧
          a.2 = i_bh * s_k_h + (i_t * BT + r) * s_k_t + (ik * BK + j))
      (fun a => a.1 = k ∧ ∃ ik : Nat, ik < (K + BK - 1) / BK ∧
        ∃ j : Nat, j < BK ∧ ik * BK + j < K ∧
        ∃ r : Nat, r < BT ∧ i_t * BT + r < T ∧
          a.2 = i_bh * s_k_h + (ik * BK + j) + (i_t * BT + r) * s_k_t))
    (fpOr
      (fun a => a.1 = h ∧ ∃ ik : Nat, ik < (K + BK - 1) / BK ∧
        ∃ j : Nat, j < BK ∧ ik * BK + j < K ∧
        ∃ c : Nat, c < BV ∧ i_v * BV + c < V ∧
          a.2 = i_bh * s_h_h + i_t * K * V + (ik * BK + j) * s_h_t + (i_v * BV + c))
      (fpOr
        (fun a => a.1 = g ∧ ∃ r : Nat, r < BT ∧ i_t * BT + r < T ∧
          a.2 = i_bh * T + (i_t * BT + r))
        (fun a => a.1 = v ∧ ∃ r : Nat, r < BT ∧ i_t * BT + r < T ∧
          ∃ c : Nat, c < BV ∧ i_v * BV + c < V ∧
            a.2 = i_bh * s_v_h + (i_t * BT + r) * s_v_t + (i_v * BV + c))))

theorem chunk_gla_simple_toAlgorithm_ok (out_dtype : FloatDType) (q k v h g o : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t : Nat) (scale : ℝ) (T K V BT BK BV : Nat) :
    let ck := originalKernel out_dtype q k v h g o s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := rfl

private theorem chunk_gla_simple_program (out_dtype : FloatDType) (q k v h g o : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t : Nat) (scale : ℝ) (T K V BT BK BV : Nat)
    (s : BlockState) :
    ProgramStructural
      (originalKernel out_dtype q k v h g o s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgKernel
      (chunkGlaSimpleOwn o s_v_h s_v_t T V BT BV (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGlaSimpleRead q k v h g s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let iv := s.pids 0
  let it := s.pids 1
  let ibh := s.pids 2
  let NK := (K + BK - 1) / BK
  let W := chunkGlaSimpleOwn o s_v_h s_v_t T V BT BV iv it ibh
  let R := chunkGlaSimpleRead q k v h g s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV iv it ibh
  let AFinal : WriteFootprint := fun a => R a ∨ W a
  let rowsTile : Tile .int [BT] := ⟨fun i => Int.ofNat (it * BT + i.1.val)⟩
  let colsTile : Tile .int [BV] := ⟨fun i => Int.ofNat (iv * BV + i.1.val)⟩
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ ha => Or.inr ha)
  dsimp only [originalKernel, callSignature, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- Stmts 1-3: i_v, i_t, i_bh
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (iv : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s1 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (it : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s2 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro s3 rfl
  -- Stmts 4-9: tuple casts s_k_h, s_k_t; s_v_h, s_v_t; s_h_h, s_h_t
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (s_k_h : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_
  rintro s4 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (s_k_t : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_
  rintro s5 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (s_v_h : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_
  rintro s6 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (s_v_t : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_
  rintro s7 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (s_h_h : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_
  rintro s8 rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (s_h_t : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_
  rintro s9 rfl
  -- Stmts 10-13: o_i, m_s, b_o, b_s via pureBlock!
  refine ExecStruct.pureBlock (S := []) (X := ["i_v", "i_t", "i_bh", "s_k_h", "s_k_t", "s_v_h", "s_v_t", "s_h_h", "s_h_t"])
    (l := [_, _, _, _]) (fun _ hk => by cases hk)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  intro s13 hP13
  -- Stmts 14-15: rows, cols
  refine ExecStruct.cons (ExecStruct.assign_op (v := rowsTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    have hit13 := hP13.2.2.2.2.1 "i_t" (by decide) .int []
    simp [hit13, Tile.bop, NumericDType.mul, NumericDType.add, rowsTile]))) ?_
  rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := colsTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    have hiv13 := hP13.2.2.2.2.1 "i_v" (by decide) .int []
    simp [hiv13, Tile.bop, NumericDType.mul, NumericDType.add, colsTile]))) ?_
  rintro _ rfl
  -- Stmt 16: for i_k in range(cdiv(K, BK))
  let Inv : Int → BlockState → Prop := fun _ st =>
    st.regs .int [] "i_v" = some (Tile.scalar (iv : Int)) ∧
    st.regs .int [] "i_t" = some (Tile.scalar (it : Int)) ∧
    st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧
    st.regs .int [] "s_k_h" = some (Tile.scalar (s_k_h : Int)) ∧
    st.regs .int [] "s_k_t" = some (Tile.scalar (s_k_t : Int)) ∧
    st.regs .int [] "s_v_h" = some (Tile.scalar (s_v_h : Int)) ∧
    st.regs .int [] "s_v_t" = some (Tile.scalar (s_v_t : Int)) ∧
    st.regs .int [] "s_h_h" = some (Tile.scalar (s_h_h : Int)) ∧
    st.regs .int [] "s_h_t" = some (Tile.scalar (s_h_t : Int)) ∧
    st.regs .int [BT] "rows" = some rowsTile ∧
    st.regs .int [BV] "cols" = some colsTile ∧
    (st.regs .bool [BT, BT] "m_s").isSome = Bool.true ∧
    (st.regs .real [BT, BV] "b_o").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "b_s").isSome = Bool.true
  refine ExecStruct.cons (ExecStruct.forRangeInt_one (W := W) (A := fun _ => R) (Inv := Inv)
    (a := 0) (b := (NK : Int)) (Int.natCast_nonneg NK) ?_ ?_ ?_ ?_ ?_) ?_
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp; rfl)
  · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
  · refine ⟨by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "i_v" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "i_t" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "i_bh" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "s_k_h" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "s_k_t" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "s_v_h" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "s_v_t" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "s_h_h" (by decide)]; simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hP13.2.2.2.2.1 "s_h_t" (by decide)]; simp,
            by simp, by simp,
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hP13.2.2.2.2.2 ⟨.bool, [BT, BT], "m_s"⟩ (by simp),
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hP13.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp),
            by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hP13.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp)⟩
  · intro ik hik0 hikN st hInv
    obtain ⟨hIV, hIT, hIBH, hSKH, hSKT, hSVH, hSVT, hSHH, hSHT, hRows, hCols, hMS, hBO, hBS⟩ := hInv
    let st0 := st.setReg "i_k" .int [] (Tile.scalar ik)
    let ikn := ik.toNat
    have hikn : (ikn : Int) = ik := Int.toNat_of_nonneg hik0
    have hiknLt : ikn < NK := by omega
    let keysTile : Tile .int [BK] := ⟨fun i => Int.ofNat (ikn * BK + i.1.val)⟩
    let pqTile : Tile .ptr [BT, BK] :=
      ⟨fun i => (q, ibh * s_k_h + (it * BT + i.1.val) * s_k_t + (ikn * BK + i.2.1.val))⟩
    let pkTile : Tile .ptr [BK, BT] :=
      ⟨fun i => (k, ibh * s_k_h + (ikn * BK + i.1.val) + (it * BT + i.2.1.val) * s_k_t)⟩
    let phTile : Tile .ptr [BK, BV] :=
      ⟨fun i => (h, ibh * s_h_h + it * K * V + (ikn * BK + i.1.val) * s_h_t + (iv * BV + i.2.1.val))⟩
    -- keys, p_q, p_k, p_h
    refine ExecStruct.cons (ExecStruct.assign_op (v := keysTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [st0, Tile.bop, NumericDType.mul, NumericDType.add, keysTile]
      funext i
      change ik * (BK : Int) + (i.1.val : Int) = Int.ofNat (ikn * BK + i.1.val)
      rw [← hikn, Int.ofNat_eq_natCast]; push_cast; ring))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pqTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [st0, hIBH, hSKH, hSKT, hRows, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        rowsTile, keysTile, pqTile]
      funext i; apply Prod.ext
      · rfl
      · change Int.toNat ((ibh : Int) * (s_k_h : Int) + ((it * BT + i.1.val : Nat) : Int) * (s_k_t : Int) +
          ((ikn * BK + i.2.1.val : Nat) : Int)) =
          ibh * s_k_h + (it * BT + i.1.val) * s_k_t + (ikn * BK + i.2.1.val)
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pkTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [st0, hIBH, hSKH, hSKT, hRows, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        rowsTile, keysTile, pkTile]
      funext i; apply Prod.ext
      · rfl
      · change Int.toNat ((ibh : Int) * (s_k_h : Int) + ((ikn * BK + i.1.val : Nat) : Int) +
          ((it * BT + i.2.1.val : Nat) : Int) * (s_k_t : Int)) =
          ibh * s_k_h + (ikn * BK + i.1.val) + (it * BT + i.2.1.val) * s_k_t
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := phTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [st0, hIBH, hIT, hSHH, hSHT, hCols, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        colsTile, keysTile, phTile]
      funext i; apply Prod.ext
      · rfl
      · change Int.toNat ((ibh : Int) * (s_h_h : Int) + (it : Int) * (K : Int) * (V : Int) +
          ((ikn * BK + i.1.val : Nat) : Int) * (s_h_t : Int) + ((iv * BV + i.2.1.val : Nat) : Int)) =
          ibh * s_h_h + it * K * V + (ikn * BK + i.1.val) * s_h_t + (iv * BV + i.2.1.val)
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
          ← Int.natCast_add, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_
    rintro _ rfl
    -- Loads b_q, b_k, b_h
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_ptr_maskOther_pure (ptrs := pqTile)
        (masks := ⟨fun i => decide (it * BT + i.1.val < T) && decide (ikn * BK + i.2.1.val < K)⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [st0, hRows, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, rowsTile, keysTile]
          funext i; congr 1 <;> exact decide_eq_decide.mpr (by zify)))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
          exact Or.inl (Or.inl ⟨rfl, ikn, hiknLt, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
    · exact OpStruct.load_ptr_maskOther_pure (ptrs := pkTile)
        (masks := ⟨fun i => decide (ikn * BK + i.1.val < K) && decide (it * BT + i.2.1.val < T)⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [st0, hRows, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, rowsTile, keysTile]
          funext i; congr 1 <;> exact decide_eq_decide.mpr (by zify)))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
          exact Or.inl (Or.inr ⟨rfl, ikn, hiknLt, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbh => ?_)
    · exact OpStruct.load_ptr_maskOther_pure (ptrs := phTile)
        (masks := ⟨fun i => decide (ikn * BK + i.1.val < K) && decide (iv * BV + i.2.1.val < V)⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [st0, hCols, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, colsTile, keysTile]
          funext i; congr 1 <;> exact decide_eq_decide.mpr (by zify)))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
          exact Or.inr (Or.inl ⟨rfl, ikn, hiknLt, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, rfl⟩))
    -- 2 pure FP dots: b_o += dot(b_q, b_h); b_s += dot(b_q, b_k)
    refine (pureBlockOk_sound W R ["i_v", "i_t", "i_bh", "s_k_h", "s_k_t", "s_v_h", "s_v_t", "s_h_h", "s_h_t", "rows", "cols", "m_s"]
      [_, _] [⟨.real, [BT, BV], "b_o"⟩, ⟨.real, [BT, BT], "b_s"⟩,
        ⟨.real, [BT, BK], "b_q"⟩, ⟨.real, [BK, BT], "b_k"⟩, ⟨.real, [BK, BV], "b_h"⟩] _ _ ?_
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl)).weaken (fun _ h => h) ?_
    · intro rk hrk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl | rfl | rfl
      · simpa [st0] using hBO
      · simpa [st0] using hBS
      · simp
      · simp
      · simp
    intro st8 hP8
    refine ⟨by rw [hP8.2.2.2.2.1 "i_v" (by decide)]; simpa [st0] using hIV,
            by rw [hP8.2.2.2.2.1 "i_t" (by decide)]; simpa [st0] using hIT,
            by rw [hP8.2.2.2.2.1 "i_bh" (by decide)]; simpa [st0] using hIBH,
            by rw [hP8.2.2.2.2.1 "s_k_h" (by decide)]; simpa [st0] using hSKH,
            by rw [hP8.2.2.2.2.1 "s_k_t" (by decide)]; simpa [st0] using hSKT,
            by rw [hP8.2.2.2.2.1 "s_v_h" (by decide)]; simpa [st0] using hSVH,
            by rw [hP8.2.2.2.2.1 "s_v_t" (by decide)]; simpa [st0] using hSVT,
            by rw [hP8.2.2.2.2.1 "s_h_h" (by decide)]; simpa [st0] using hSHH,
            by rw [hP8.2.2.2.2.1 "s_h_t" (by decide)]; simpa [st0] using hSHT,
            by rw [hP8.2.2.2.2.1 "rows" (by decide)]; simpa [st0] using hRows,
            by rw [hP8.2.2.2.2.1 "cols" (by decide)]; simpa [st0] using hCols,
            by rw [hP8.2.2.2.2.1 "m_s" (by decide)]; simpa [st0] using hMS,
            hP8.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp),
            hP8.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp)⟩
  · intro sA hInvA
    obtain ⟨_, _, hIBH, _, _, hSVH, hSVT, _, _, hRows, hCols, hMS, hBO, hBS⟩ := hInvA
    -- p_g = g + i_bh * T + rows; b_g = load(p_g, mask=rows < T)
    let pgTile : Tile .ptr [BT] := ⟨fun i => (g, ibh * T + (it * BT + i.1.val))⟩
    refine ExecStruct.cons (ExecStruct.assign_op (v := pgTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [hIBH, hRows, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, rowsTile, pgTile]
      funext i; apply Prod.ext
      · rfl
      · change Int.toNat ((ibh : Int) * (T : Int) + ((it * BT + i.1.val : Nat) : Int)) =
               ibh * T + (it * BT + i.1.val)
        rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_
    rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbg => ?_)
    · exact OpStruct.load_ptr_maskOther_pure (ptrs := pgTile)
        (masks := ⟨fun i => decide (it * BT + i.1.val < T)⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [hRows, Tile.cop, ComparableDType.lt, rowsTile]
          funext i; exact decide_eq_decide.mpr (by zify)))
        (by simp [opPureTotal])
        (fun i hi => Or.inr (Or.inr (Or.inl ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true hi, rfl⟩)))
    -- 3 pure FP ops: b_o = b_o * exp(b_g)[:, None]; b_s = ...; b_s = where(m_s, b_s, 0)
    refine ExecStruct.pureBlock (S := [⟨.real, [BT, BV], "b_o"⟩, ⟨.real, [BT, BT], "b_s"⟩,
        ⟨.real, [BT], "b_g"⟩, ⟨.bool, [BT, BT], "m_s"⟩])
      (X := ["i_bh", "s_v_h", "s_v_t", "rows", "cols"])
      (l := [_, _, _]) ?_ (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
    · intro rk hrk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl | rfl
      · simpa using hBO
      · simpa using hBS
      · simp
      · simpa using hMS
    intro sA3 hPA3
    -- p_v = v + i_bh * s_v_h + rows[:, None] * s_v_t + cols[None, :]; b_v = load(p_v)
    let pvTile : Tile .ptr [BT, BV] :=
      ⟨fun i => (v, ibh * s_v_h + (it * BT + i.1.val) * s_v_t + (iv * BV + i.2.1.val))⟩
    let poTile : Tile .ptr [BT, BV] :=
      ⟨fun i => (o, ibh * s_v_h + (it * BT + i.1.val) * s_v_t + (iv * BV + i.2.1.val))⟩
    refine ExecStruct.cons (ExecStruct.assign_op (v := pvTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have h1 := hPA3.2.2.2.2.1 "i_bh" (by decide) .int []
      have h2 := hPA3.2.2.2.2.1 "s_v_h" (by decide) .int []
      have h3 := hPA3.2.2.2.2.1 "s_v_t" (by decide) .int []
      have h4 := hPA3.2.2.2.2.1 "rows" (by decide) .int [BT]
      have h5 := hPA3.2.2.2.2.1 "cols" (by decide) .int [BV]
      simp [h1, h2, h3, h4, h5, hIBH, hSVH, hSVT, hRows, hCols,
        Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        rowsTile, colsTile, pvTile]
      funext i; apply Prod.ext
      · rfl
      · change Int.toNat ((ibh : Int) * (s_v_h : Int) + ((it * BT + i.1.val : Nat) : Int) * (s_v_t : Int) +
          ((iv * BV + i.2.1.val : Nat) : Int)) =
          ibh * s_v_h + (it * BT + i.1.val) * s_v_t + (iv * BV + i.2.1.val)
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_
    rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
    · exact OpStruct.load_ptr_maskOther_pure (ptrs := pvTile)
        (masks := ⟨fun i => decide (it * BT + i.1.val < T) && decide (iv * BV + i.2.1.val < V)⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h4 := hPA3.2.2.2.2.1 "rows" (by decide) .int [BT]
          have h5 := hPA3.2.2.2.2.1 "cols" (by decide) .int [BV]
          simp [h4, h5, hRows, hCols, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, rowsTile, colsTile]
          funext i; congr 1 <;> exact decide_eq_decide.mpr (by zify)))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
          exact Or.inr (Or.inr (Or.inr ⟨rfl, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, rfl⟩)))
    -- b_o = (b_o + dot(b_s, b_v)) * scale
    refine ExecStruct.cons_assign_pureTotal (S := [⟨.real, [BT, BV], "b_o"⟩, ⟨.real, [BT, BT], "b_s"⟩, ⟨.real, [BT, BV], "b_v"⟩])
      ?_ (by simp [opPureTotal]) (fun vbo' => ?_)
    · intro rk hrk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl
      · simpa using hPA3.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp)
      · simpa using hPA3.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp)
      · simp
    -- p_o = o + i_bh * s_v_h + rows[:, None] * s_v_t + cols[None, :]
    refine ExecStruct.cons (ExecStruct.assign_op (v := poTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have h1 := hPA3.2.2.2.2.1 "i_bh" (by decide) .int []
      have h2 := hPA3.2.2.2.2.1 "s_v_h" (by decide) .int []
      have h3 := hPA3.2.2.2.2.1 "s_v_t" (by decide) .int []
      have h4 := hPA3.2.2.2.2.1 "rows" (by decide) .int [BT]
      have h5 := hPA3.2.2.2.2.1 "cols" (by decide) .int [BV]
      simp [h1, h2, h3, h4, h5, hIBH, hSVH, hSVT, hRows, hCols,
        Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        rowsTile, colsTile, poTile]
      funext i; apply Prod.ext
      · rfl
      · change Int.toNat ((ibh : Int) * (s_v_h : Int) + ((it * BT + i.1.val : Nat) : Int) * (s_v_t : Int) +
          ((iv * BV + i.2.1.val : Nat) : Int)) =
          ibh * s_v_h + (it * BT + i.1.val) * s_v_t + (iv * BV + i.2.1.val)
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_
    rintro _ rfl
    -- tl.store(p_o, b_o.to(out_dtype), mask=(rows[:, None] < T) & (cols[None, :] < V))
    refine (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := R) (A₁ := AFinal)
      (S := [⟨.real, [BT, BV], "b_o"⟩])
      (ptrs := poTile)
      (masks := ⟨fun i => decide (it * BT + i.1.val < T) && decide (iv * BV + i.2.1.val < V)⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
      (by simp [opPureTotal])
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        have h4 := hPA3.2.2.2.2.1 "rows" (by decide) .int [BT]
        have h5 := hPA3.2.2.2.2.1 "cols" (by decide) .int [BV]
        simp [h4, h5, hRows, hCols, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, rowsTile, colsTile]
        funext i; congr 1 <;> exact decide_eq_decide.mpr (by zify)))
      (fun i hi => by
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
        exact ⟨rfl, i.1.val, i.1.isLt, hi.1, i.2.1.val, i.2.1.isLt, hi.2, rfl⟩)
      (fun reg off hA => hA.imp_right fun ⟨hr, r, hrB, hrT, c, hcB, hcV, ho⟩ =>
        ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), by simp [hrT, hcV], hr.symm, ho.symm⟩)).weaken
      (fun _ h => h) (fun _ _ => trivial)

/-- Per-kernel in-bounds write theorem for `chunk_gla_simple` (`ChunkGlaSimpleMinDotTile.originalKernel`). -/
theorem chunk_gla_simple_foot_inBounds (o : RegionName)
    (s_v_h s_v_t T V BT BV NV NT BH : Nat)
    (hSVT : V ≤ s_v_t) (hSVH : T * s_v_t ≤ s_v_h)
    (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkGlaSimpleOwn o s_v_h s_v_t T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = o ∧ a.2 < BH * s_v_h := by
  rcases hOwn with ⟨hr, r, _, hrT, c, _, hcV, ho⟩
  have hb : (idx.toPids 1 * BT + r) * s_v_t + (idx.toPids 0 * BV + c) < s_v_h :=
    Nat.lt_of_lt_of_le (linear2_lt hrT (Nat.lt_of_lt_of_le hcV hSVT)) hSVH
  have h1 := linear2_lt (grid3_pid2_lt idx) hb
  exact ⟨hr, by rw [ho]; omega⟩

/-- Whole-grid structural theorem for `chunk_gla_simple` (`ChunkGlaSimpleMinDotTile.originalKernel`).
Host launcher: `chunk_gla_simple.py:132-136` launches grid `(NV, NT, B * H)` with contiguous
strides `s_v_t = V` and `s_v_h = T * V`, satisfying the general stride separation hypotheses
`V ≤ s_v_t` and `T * s_v_t ≤ s_v_h`. -/
theorem chunk_gla_simple_structural (out_dtype : FloatDType) (q k v h g o : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t : Nat) (scale : ℝ) (T K V BT BK BV NV NT BH : Nat)
    (hSVT : V ≤ s_v_t) (hSVH : T * s_v_t ≤ s_v_h) (s : BlockState) :
    GridStructural
      (originalKernel out_dtype q k v h g o s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgKernel
      ⟨[NV, NT, BH]⟩
      (fun idx => chunkGlaSimpleOwn o s_v_h s_v_t T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGlaSimpleRead q k v h g s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat), chunkGlaSimpleOwn o s_v_h s_v_t T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = o ∧ a.2 < BH * s_v_h) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨r, off⟩ h₁ h₂ => ?_),
    fun idx a ha => chunk_gla_simple_foot_inBounds o s_v_h s_v_t T V BT BV NV NT BH hSVT hSVH idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunk_gla_simple_program out_dtype q k v h g o s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t
        scale T K V BT BK BV (st.withGridIndex idx)
  · rcases h₁ with ⟨_, r₁, hrB₁, hrT₁, c₁, hcB₁, hcV₁, ho₁⟩
    rcases h₂ with ⟨_, r₂, hrB₂, hrT₂, c₂, hcB₂, hcV₂, ho₂⟩
    have hEq : i₁.toPids 2 * s_v_h + ((i₁.toPids 1 * BT + r₁) * s_v_t + (i₁.toPids 0 * BV + c₁)) =
               i₂.toPids 2 * s_v_h + ((i₂.toPids 1 * BT + r₂) * s_v_t + (i₂.toPids 0 * BV + c₂)) := by
      have := ho₁.symm.trans ho₂; omega
    have hb₁ : (i₁.toPids 1 * BT + r₁) * s_v_t + (i₁.toPids 0 * BV + c₁) < s_v_h :=
      Nat.lt_of_lt_of_le (linear2_lt hrT₁ (Nat.lt_of_lt_of_le hcV₁ hSVT)) hSVH
    have hb₂ : (i₂.toPids 1 * BT + r₂) * s_v_t + (i₂.toPids 0 * BV + c₂) < s_v_h :=
      Nat.lt_of_lt_of_le (linear2_lt hrT₂ (Nat.lt_of_lt_of_le hcV₂ hSVT)) hSVH
    have ⟨h2eq, hrem⟩ := stride2_inj hb₁ hb₂ hEq
    have ⟨hRowEq, hColEq⟩ := stride2_inj (Nat.lt_of_lt_of_le hcV₁ hSVT) (Nat.lt_of_lt_of_le hcV₂ hSVT) hrem
    have ⟨h1eq, _⟩ := stride2_inj hrB₁ hrB₂ hRowEq
    have ⟨h0eq, _⟩ := stride2_inj hcB₁ hcB₂ hColEq
    exact hne (grid3_ext h0eq h1eq h2eq)

end ChunkGlaSimpleRow

/-! ## Row 4: `chunk_gate_recurrence` (`forwardKernel`, `backwardKernel`)

Host launcher: `bench/tritonbench_g/chunk_gate_recurrence/chunk_gate_recurrence.py:213-299`.
- Forward (`chunk_gate_recurrence.py:218-253`): launches grid `(B * H, D_k // BLOCK_MODEL_K, D_v // BLOCK_MODEL_V)`
  with `D_k % BLOCK_MODEL_K == 0`, `D_v % BLOCK_MODEL_V == 0`, and `N > 0` (`NUM_BLOCK ≥ 1`, line 232).
  Optional `last_kv` is present when `hasSeed = true`, with positive `NUM_HEAD` (`H > 0`).
- Backward (`chunk_gate_recurrence.py:259-293`): launches the same 3D grid with three freshly allocated
  output tensors `DI`, `DG`, `DL` (lines 280-282). Note that while the host checks `N > 0` (line 270),
  the lowered Triton IR evaluates `(NUM_BLOCK - 2)` unconditionally before the `range(NUM_BLOCK - 1)` loop
  as a `natRequire (2 ≤ NUM_BLOCK)`, so our backward theorem explicitly requires `2 ≤ NUM_BLOCK`
  (stronger than the host's `N > 0` guard; `N = 1` would underflow the unsigned `NUM_BLOCK - 2` pointer
  offset before the loop).
-/

section ChunkGateRecurrenceRow

open VeriTile.Bench.Repairs.ChunkGateRecurrence.Kernels
open VeriTile.Bench.TritonBenchG.ChunkGateRecurrence.TypedSource

/-- `toAlgorithm?` acceptance for `chunk_gate_recurrence` `forwardKernel`. -/
theorem chunk_gate_recurrence_forward_toAlgorithm
    (S d O last_kv : RegionName) (NUM_HEAD NUM_BLOCK : Nat)
    (D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V : Nat)
    (hasSeed : Bool) :
    (forwardKernel S d O last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
      BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed).toAlgorithm? =
    Except.ok (forwardKernel S d O last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
      BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed).toAlgKernel := by
  rfl

/-- `toAlgorithm?` acceptance for `chunk_gate_recurrence` `backwardKernel`. -/
theorem chunk_gate_recurrence_backward_toAlgorithm
    (source : FloatDType) (gate incoming : Storage) (S d DI DG DL DS : RegionName)
    (NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V : Nat) :
    (backwardKernel source gate incoming S d DI DG DL DS NUM_HEAD NUM_BLOCK
      D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V).toAlgorithm? =
    Except.ok (backwardKernel source gate incoming S d DI DG DL DS NUM_HEAD NUM_BLOCK
      D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V).toAlgKernel := by
  cases gate <;> cases incoming <;> rfl

/-- Tight per-program owned output footprint for `chunk_gate_recurrence` forward. -/
def chunkGateRecFwdOwn (O : RegionName) (NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V : Nat)
    (obh od os : Nat) : WriteFootprint := fun a =>
  a.1 = O ∧ ∃ b : Nat, b < NUM_BLOCK ∧
    ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
      a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + b * (D_MODEL_K * D_MODEL_V) +
        (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c)

/-- Tight per-program read domain for `chunk_gate_recurrence` forward. -/
def chunkGateRecFwdRead (S d last_kv : RegionName)
    (NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V : Nat)
    (hasSeed : Bool) (obh od os : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => hasSeed = Bool.true ∧ a.1 = last_kv ∧
        ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
          a.2 = (obh / NUM_HEAD) * SEED_B + (obh % NUM_HEAD) * SEED_H +
            (od * BLOCK_MODEL_K + r) * SEED_K + (os * BLOCK_MODEL_V + c) * SEED_V)
      (fun a => a.1 = d ∧ ∃ i : Nat, i < NUM_BLOCK - 1 ∧ a.2 = obh * NUM_BLOCK + i))
    (fun a => a.1 = S ∧ ∃ i : Nat, i < NUM_BLOCK - 1 ∧
      ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
        a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + i * (D_MODEL_K * D_MODEL_V) +
          (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c))

private theorem chunk_gate_recurrence_forward_program
    (S d O last_kv : RegionName) (NUM_HEAD NUM_BLOCK : Nat)
    (D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V : Nat)
    (hasSeed : Bool) (hNB : 1 ≤ NUM_BLOCK) (hNH : hasSeed = Bool.true → 0 < NUM_HEAD)
    (s : BlockState) :
    ProgramStructural
      (forwardKernel S d O last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
        BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed).toAlgKernel
      (chunkGateRecFwdOwn O NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGateRecFwdRead S d last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
        BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let obh := s.pids 0
  let od := s.pids 1
  let os := s.pids 2
  let W := chunkGateRecFwdOwn O NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V obh od os
  let R := chunkGateRecFwdRead S d last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
    BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed obh od os
  let KV := D_MODEL_K * D_MODEL_V
  let baseTile (r c : Nat) : Nat :=
    obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c)
  let sPtr (k : Nat) : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
    ⟨fun i => (S, baseTile i.1.val i.2.1.val + k * KV)⟩
  let oPtr (k : Nat) : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
    ⟨fun i => (O, baseTile i.1.val i.2.1.val + k * KV)⟩
  let dPtr (k : Nat) : Tile .ptr [] := Tile.scalar (d, obh * NUM_BLOCK + k)
  let ALoop : Nat → WriteFootprint := fun k a =>
    R a ∨ (a.1 = O ∧ ∃ b : Nat, b ≤ k ∧ b < NUM_BLOCK ∧
      ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
        a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + b * KV +
          (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c))
  refine ProgramStructural.ofExecStruct (A₁ := ALoop (NUM_BLOCK - 1)) (P := fun _ => True) ?_
    (fun a ⟨hr, b, hb, r, hrB, c, hcB, ho⟩ => Or.inr ⟨hr, b, by omega, hb, r, hrB, c, hcB, ho⟩)
  dsimp only [forwardKernel, forwardSignature, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Except.bind, bind]
  -- offset_bh, offset_d, offset_s
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar obh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar od) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar os) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
  rintro _ rfl
  -- S, O pointer tiles
  refine ExecStruct.cons (ExecStruct.assign_op (v := sPtr 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, sPtr, baseTile]
    funext i; apply Prod.ext; · rfl
    · change obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + od * D_MODEL_V * BLOCK_MODEL_K +
        i.1.val * D_MODEL_V + os * BLOCK_MODEL_V + i.2.1.val = _
      ring))) ?_
  rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := oPtr 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, oPtr, baseTile]
    funext i; apply Prod.ext; · rfl
    · change obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + od * D_MODEL_V * BLOCK_MODEL_K +
        i.1.val * D_MODEL_V + os * BLOCK_MODEL_V + i.2.1.val = _
      ring))) ?_
  rintro _ rfl
  -- if last_kv is not None: ... else: acc = zeros
  refine ExecStruct.cons (ExecStruct.ifThenElse (W := W) (A₀ := R) (A₁ := R)
    (P := fun st =>
      st.regs .nat [] "offset_bh" = some (Tile.scalar obh) ∧
      st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "S" = some (sPtr 0) ∧
      st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "O" = some (oPtr 0) ∧
      (st.regs .real [BLOCK_MODEL_K, BLOCK_MODEL_V] "acc").isSome = Bool.true)
    (b := hasSeed) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
  · cases hsd : hasSeed with
    | «false» =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine ExecStruct.assign_op_ex (OpStruct.of_pureTotal_nil (by simp [opPureTotal])) ?_
      intro _; exact ⟨by simp, by simp, by simp, by simp⟩
    | «true» =>
      simp only [↓reduceIte]
      have hNHpos : 0 < NUM_HEAD := hNH hsd
      let seedPtr : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
        ⟨fun i => (last_kv, (obh / NUM_HEAD) * SEED_B + (obh % NUM_HEAD) * SEED_H +
          (od * BLOCK_MODEL_K + i.1.val) * SEED_K + (os * BLOCK_MODEL_V + i.2.1.val) * SEED_V)⟩
      refine ExecStruct.cons (ExecStruct.assign_op (v := seedPtr) (OpStruct.of_memFree (by simp [opMemFree]) (by
        have hNHne : NUM_HEAD ≠ 0 := by omega
        simp [evalOp, hNHne, Tile.ptrAdd, Tile.bop, Tile.cop, Tile.expandDim, NumericDType.mul, NumericDType.add,
          ComparableDType.ne, IntegralDType.floorDiv, IntegralDType.mod, seedPtr]))) ?_
      rintro _ rfl
      refine ExecStruct.hoisted_load
        (P := fun st =>
          st.regs .nat [] "offset_bh" = some (Tile.scalar obh) ∧
          st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "S" = some (sPtr 0) ∧
          st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "O" = some (oPtr 0) ∧
          (st.regs .real [BLOCK_MODEL_K, BLOCK_MODEL_V] "acc").isSome = Bool.true)
        [] ?_ (fun _ h => by cases h) (by simp [opPureTotal])
        (fun _ _ => ⟨by simp, by simp, by simp, by simp⟩)
      exact OpStruct.load_ptr_none (ptrs := seedPtr)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i => Or.inl (Or.inl ⟨hsd, rfl, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, rfl⟩))
  · intro s1 ⟨hOBH1, hS1, hO1, hAcc1⟩
    -- tl.store(O, acc.to(O.dtype.element_ty))
    refine ExecStruct.cons (ExecStruct.store_ptr_none_pure (W := W) (A₀ := R) (A₁ := ALoop 0)
      (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "acc"⟩])
      (ptrs := oPtr 0)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hO1]))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hAcc1)
      (by simp [opPureTotal])
      (fun i => ⟨rfl, 0, by omega, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by simp [oPtr, baseTile]⟩)
      (fun reg off hA => by
        rcases hA with hR | ⟨hr, b, hb0, _, r, hrB, c, hcB, ho⟩
        · exact Or.inl hR
        · have hbEq : b = 0 := by omega
          subst hbEq
          refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), hr.symm, ?_⟩
          simp [oPtr, baseTile]; dsimp at ho; rw [ho]; ring)) ?_
    rintro s2 ⟨hregs2, _, _, _⟩
    -- O += D_MODEL_K * D_MODEL_V
    refine ExecStruct.cons (ExecStruct.assign_op (v := oPtr 1) (OpStruct.of_memFree (A := ALoop 0) (by simp [opMemFree]) (by
      simp [hregs2, hO1, Tile.ptrAdd, Tile.bop, NumericDType.mul, oPtr, KV]))) ?_
    rintro _ rfl
    -- d = d + offset_bh * NUM_BLOCK
    refine ExecStruct.cons (ExecStruct.assign_op (v := dPtr 0) (OpStruct.of_memFree (A := ALoop 0) (by simp [opMemFree]) (by
      simp [hregs2, hOBH1, Tile.ptrAdd, Tile.bop, NumericDType.mul, dPtr]))) ?_
    rintro _ rfl
    -- for i in range(NUM_BLOCK - 1)
    let Inv : Nat → BlockState → Prop := fun k st =>
      st.regs .ptr [] "d" = some (dPtr k) ∧
      st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "S" = some (sPtr k) ∧
      st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "O" = some (oPtr (k + 1)) ∧
      (st.regs .real [BLOCK_MODEL_K, BLOCK_MODEL_V] "acc").isSome = Bool.true
    refine (ExecStruct.forRangeDyn_one (W := W) (A := ALoop) (Inv := Inv)
      (a := 0) (b := NUM_BLOCK - 1) (Nat.zero_le _) ?_ ?_ ?_ ?_ ?_).weaken (fun _ h => h) (fun _ _ => trivial)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [evalOp, Tile.bop, Tile.cop, NumericDType.sub, ComparableDType.ge, hNB])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact ⟨by simp, by simp [hregs2, hS1], by simp, by simp [hregs2, hAcc1]⟩
    · intro k _ hkLt st ⟨hdK, hSK, hOK, hAccK⟩
      let st0 := st.setReg "i" .nat [] (Tile.scalar k)
      -- d_i = tl.load(d)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vdi => ?_)
      · exact OpStruct.load_ptr_none (ptrs := dPtr k)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hdK]))
          (fun _ => Or.inl (Or.inl (Or.inr ⟨rfl, k, hkLt, rfl⟩)))
      -- S_i = tl.load(S)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vSi => ?_)
      · exact OpStruct.load_ptr_none (ptrs := sPtr k)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hSK]))
          (fun i => Or.inl (Or.inr ⟨rfl, k, hkLt, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by
            simp [sPtr, baseTile, KV]; ring⟩))
      -- acc = acc * d_i + S_i
      refine ExecStruct.cons_assign_pureTotal
        (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "acc"⟩, ⟨.real, [], "d_i"⟩,
          ⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "S_i"⟩]) ?_ (by simp [opPureTotal]) (fun vacc => ?_)
      · intro rk hrk
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl
        · simpa [st0] using hAccK
        · simp
        · simp
      -- tl.store(O, acc.to(O.dtype.element_ty))
      refine ExecStruct.cons (ExecStruct.store_ptr_none_pure (W := W) (A₀ := ALoop k) (A₁ := ALoop (k + 1))
        (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "acc"⟩])
        (ptrs := oPtr (k + 1))
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hOK]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
        (by simp [opPureTotal])
        (fun i => ⟨rfl, k + 1, by omega, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by
          simp [oPtr, baseTile, KV]; ring⟩)
        (fun reg off hA1 => by
          rcases hA1 with hR | ⟨hr, b, hbLe, hbN, r, hrB, c, hcB, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : b ≤ k
            · exact Or.inl (Or.inr ⟨hr, b, hlt, hbN, r, hrB, c, hcB, ho⟩)
            · have hbEq : b = k + 1 := by omega
              subst hbEq
              refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), hr.symm, ?_⟩
              simp [oPtr, baseTile, KV]; dsimp at ho; rw [ho]; ring)) ?_
      rintro stA ⟨hregsA, _, _, _⟩
      -- d += 1; S += D_MODEL_K * D_MODEL_V; O += D_MODEL_K * D_MODEL_V
      refine ExecStruct.cons (ExecStruct.assign_op (v := dPtr (k + 1)) (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
        simp [hregsA, st0, hdK, Tile.ptrAdd, dPtr]; ring))) ?_
      rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := sPtr (k + 1)) (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
        simp [hregsA, st0, hSK, Tile.ptrAdd, Tile.bop, NumericDType.mul, sPtr, KV]
        funext i; apply Prod.ext; · rfl
        · ring))) ?_
      rintro _ rfl
      refine (ExecStruct.assign_op (v := oPtr (k + 2)) (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
        simp [hregsA, st0, hOK, Tile.ptrAdd, Tile.bop, NumericDType.mul, oPtr, KV]
        funext i; apply Prod.ext; · rfl
        · ring))).weaken (fun _ h => h) ?_
      rintro _ rfl
      exact ⟨by simp, by simp, by simp, by simp [hregsA]⟩

/-- Per-kernel in-bounds write theorem for `chunk_gate_recurrence` forward kernel. -/
theorem chunk_gate_recurrence_forward_foot_inBounds (O : RegionName)
    (NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V BH DK DV : Nat)
    (hDK : DK * BLOCK_MODEL_K ≤ D_MODEL_K) (hDV : DV * BLOCK_MODEL_V ≤ D_MODEL_V)
    (idx : GridIndex ⟨[BH, DK, DV]⟩) (a : RegionName × Nat)
    (hOwn : chunkGateRecFwdOwn O NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = O ∧ a.2 < BH * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V)) := by
  rcases hOwn with ⟨hr, b, hb, r, hrB, c, hcB, ho⟩
  have hd : idx.toPids 1 * BLOCK_MODEL_K + r < D_MODEL_K :=
    Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt idx) hrB) hDK
  have hv : idx.toPids 2 * BLOCK_MODEL_V + c < D_MODEL_V :=
    Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt idx) hcB) hDV
  have h1 := linear2_lt (grid3_pid0_lt idx) (linear2_lt hb (linear2_lt hd hv))
  refine ⟨hr, ?_⟩
  rw [ho]
  linarith [mul_assoc (idx.toPids 0) NUM_BLOCK D_MODEL_K,
    mul_assoc (idx.toPids 0 * NUM_BLOCK) D_MODEL_K D_MODEL_V,
    mul_assoc (idx.toPids 0) NUM_BLOCK (D_MODEL_K * D_MODEL_V)]

/-- Whole-grid structural theorem for `chunk_gate_recurrence` forward kernel.
Host launcher: `chunk_gate_recurrence.py:218-253` launches `(B * H, D_k // BLOCK_MODEL_K, D_v // BLOCK_MODEL_V)`
with `N > 0`, `H > 0`, `D_k % BLOCK_MODEL_K == 0`, `D_v % BLOCK_MODEL_V == 0`. -/
theorem chunk_gate_recurrence_forward_structural
    (S d O last_kv : RegionName) (NUM_HEAD NUM_BLOCK : Nat)
    (D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V : Nat)
    (hasSeed : Bool) (BH DK DV : Nat)
    (hNB : 1 ≤ NUM_BLOCK) (hNH : hasSeed = Bool.true → 0 < NUM_HEAD)
    (hDK : DK * BLOCK_MODEL_K ≤ D_MODEL_K) (hDV : DV * BLOCK_MODEL_V ≤ D_MODEL_V)
    (s : BlockState) :
    GridStructural
      (forwardKernel S d O last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
        BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed).toAlgKernel
      ⟨[BH, DK, DV]⟩
      (fun idx => chunkGateRecFwdOwn O NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGateRecFwdRead S d last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
        BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[BH, DK, DV]⟩) (a : RegionName × Nat), chunkGateRecFwdOwn O NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = O ∧ a.2 < BH * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V))) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨reg, off⟩ h₁ h₂ => ?_),
    fun idx a ha => chunk_gate_recurrence_forward_foot_inBounds O NUM_BLOCK D_MODEL_K D_MODEL_V
      BLOCK_MODEL_K BLOCK_MODEL_V BH DK DV hDK hDV idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunk_gate_recurrence_forward_program S d O last_kv NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V
        BLOCK_MODEL_K BLOCK_MODEL_V SEED_B SEED_H SEED_K SEED_V hasSeed hNB hNH (st.withGridIndex idx)
  · rcases h₁ with ⟨_, b₁, hb₁, r₁, hr₁, c₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, b₂, hb₂, r₂, hr₂, c₂, hc₂, ho₂⟩
    have hd1 : i₁.toPids 1 * BLOCK_MODEL_K + r₁ < D_MODEL_K :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₁) hr₁) hDK
    have hd2 : i₂.toPids 1 * BLOCK_MODEL_K + r₂ < D_MODEL_K :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₂) hr₂) hDK
    have hv1 : i₁.toPids 2 * BLOCK_MODEL_V + c₁ < D_MODEL_V :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt i₁) hc₁) hDV
    have hv2 : i₂.toPids 2 * BLOCK_MODEL_V + c₂ < D_MODEL_V :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt i₂) hc₂) hDV
    have hkv1 : (i₁.toPids 1 * BLOCK_MODEL_K + r₁) * D_MODEL_V + (i₁.toPids 2 * BLOCK_MODEL_V + c₁) <
        D_MODEL_K * D_MODEL_V := linear2_lt hd1 hv1
    have hkv2 : (i₂.toPids 1 * BLOCK_MODEL_K + r₂) * D_MODEL_V + (i₂.toPids 2 * BLOCK_MODEL_V + c₂) <
        D_MODEL_K * D_MODEL_V := linear2_lt hd2 hv2
    have hEq : i₁.toPids 0 * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V)) +
        (b₁ * (D_MODEL_K * D_MODEL_V) + ((i₁.toPids 1 * BLOCK_MODEL_K + r₁) * D_MODEL_V + (i₁.toPids 2 * BLOCK_MODEL_V + c₁))) =
        i₂.toPids 0 * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V)) +
        (b₂ * (D_MODEL_K * D_MODEL_V) + ((i₂.toPids 1 * BLOCK_MODEL_K + r₂) * D_MODEL_V + (i₂.toPids 2 * BLOCK_MODEL_V + c₂))) := by
      have := ho₁.symm.trans ho₂; linarith [mul_assoc (i₁.toPids 0) NUM_BLOCK D_MODEL_K,
        mul_assoc (i₁.toPids 0 * NUM_BLOCK) D_MODEL_K D_MODEL_V,
        mul_assoc (i₂.toPids 0) NUM_BLOCK D_MODEL_K,
        mul_assoc (i₂.toPids 0 * NUM_BLOCK) D_MODEL_K D_MODEL_V,
        mul_assoc (i₁.toPids 0) NUM_BLOCK (D_MODEL_K * D_MODEL_V),
        mul_assoc (i₂.toPids 0) NUM_BLOCK (D_MODEL_K * D_MODEL_V)]
    have ⟨h0eq, hrem1⟩ := stride2_inj (linear2_lt hb₁ hkv1) (linear2_lt hb₂ hkv2) hEq
    have ⟨_, hrem2⟩ := stride2_inj hkv1 hkv2 hrem1
    have ⟨hKeq, hVeq⟩ := stride2_inj hv1 hv2 hrem2
    have ⟨h1eq, _⟩ := stride2_inj hr₁ hr₂ hKeq
    have ⟨h2eq, _⟩ := stride2_inj hc₁ hc₂ hVeq
    exact hne (grid3_ext h0eq h1eq h2eq)

/-- Tight per-program owned output footprint for `chunk_gate_recurrence` backward. -/
def chunkGateRecBwdOwn (DI DG DL : RegionName)
    (NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V : Nat)
    (obh od os : Nat) : WriteFootprint :=
  let NUM_K := D_MODEL_K / BLOCK_MODEL_K
  let NUM_V := D_MODEL_V / BLOCK_MODEL_V
  fpOr
    (fpOr
      (fun a => a.1 = DI ∧ ∃ b : Nat, b < NUM_BLOCK - 1 ∧
        ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
          a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + b * (D_MODEL_K * D_MODEL_V) +
            (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c))
      (fun a => a.1 = DG ∧ ∃ b : Nat, b < NUM_BLOCK - 1 ∧
        a.2 = obh * NUM_BLOCK * NUM_K * NUM_V + b * (NUM_K * NUM_V) + od * NUM_V + os))
    (fun a => a.1 = DL ∧ ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
      a.2 = obh * D_MODEL_K * D_MODEL_V + (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c))

/-- Tight per-program read domain for `chunk_gate_recurrence` backward. -/
def chunkGateRecBwdRead (S d DS : RegionName)
    (NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V : Nat)
    (obh od os : Nat) : WriteFootprint :=
  fpOr
    (fpOr
      (fun a => a.1 = S ∧ ∃ b : Nat, b < NUM_BLOCK - 1 ∧
        ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
          a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + b * (D_MODEL_K * D_MODEL_V) +
            (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c))
      (fun a => a.1 = DS ∧ ∃ b : Nat, b < NUM_BLOCK ∧
        ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
          a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + b * (D_MODEL_K * D_MODEL_V) +
            (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c)))
    (fun a => a.1 = d ∧ ∃ b : Nat, b < NUM_BLOCK ∧ a.2 = obh * NUM_BLOCK + b)

private theorem chunk_gate_recurrence_backward_program
    (source : FloatDType) (gate incoming : Storage) (S d DI DG DL DS : RegionName)
    (NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V : Nat)
    (hNB : 2 ≤ NUM_BLOCK) (hBK : 0 < BLOCK_MODEL_K) (hBV : 0 < BLOCK_MODEL_V)
    (s : BlockState) :
    ProgramStructural
      (backwardKernel source gate incoming S d DI DG DL DS NUM_HEAD NUM_BLOCK
        D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V).toAlgKernel
      (chunkGateRecBwdOwn DI DG DL NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGateRecBwdRead S d DS NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let obh := s.pids 0
  let od := s.pids 1
  let os := s.pids 2
  let NUM_K := D_MODEL_K / BLOCK_MODEL_K
  let NUM_V := D_MODEL_V / BLOCK_MODEL_V
  let KV := D_MODEL_K * D_MODEL_V
  let NKV := NUM_K * NUM_V
  let dDType : TileDType := match gate with | .fp32 => .real | .fp16 => .fp16 | .bf16 => .bf16
  let dsDType : TileDType := match incoming with | .fp32 => .real | .fp16 => .fp16 | .bf16 => .bf16
  let W := chunkGateRecBwdOwn DI DG DL NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V obh od os
  let R := chunkGateRecBwdRead S d DS NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V obh od os
  let baseTile (r c : Nat) : Nat :=
    obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c)
  let sPtr (b : Nat) : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
    ⟨fun i => (S, baseTile i.1.val i.2.1.val + b * KV)⟩
  let diPtr (b : Nat) : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
    ⟨fun i => (DI, baseTile i.1.val i.2.1.val + b * KV)⟩
  let dsPtr (b : Nat) : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
    ⟨fun i => (DS, baseTile i.1.val i.2.1.val + b * KV)⟩
  let dgPtr (b : Nat) : Tile .ptr [] :=
    Tile.scalar (DG, obh * NUM_BLOCK * NUM_K * NUM_V + od * NUM_V + os + b * NKV)
  let dPtr (b : Nat) : Tile .ptr [] := Tile.scalar (d, obh * NUM_BLOCK + b)
  let dlPtr : Tile .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] :=
    ⟨fun i => (DL, obh * D_MODEL_K * D_MODEL_V + (od * BLOCK_MODEL_K + i.1.val) * D_MODEL_V + (os * BLOCK_MODEL_V + i.2.1.val))⟩
  let ALoop : Nat → WriteFootprint := fun k a =>
    R a ∨
    (a.1 = DI ∧ ∃ j : Nat, j < k ∧ j < NUM_BLOCK - 1 ∧
      ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
        a.2 = obh * NUM_BLOCK * D_MODEL_K * D_MODEL_V + (NUM_BLOCK - 2 - j) * KV +
          (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c)) ∨
    (a.1 = DG ∧ ∃ j : Nat, j < k ∧ j < NUM_BLOCK - 1 ∧
      a.2 = obh * NUM_BLOCK * NUM_K * NUM_V + (NUM_BLOCK - 2 - j) * NKV + od * NUM_V + os)
  let AFinal : WriteFootprint := fun a =>
    ALoop (NUM_BLOCK - 1) a ∨
    (a.1 = DL ∧ ∃ r : Nat, r < BLOCK_MODEL_K ∧ ∃ c : Nat, c < BLOCK_MODEL_V ∧
      a.2 = obh * D_MODEL_K * D_MODEL_V + (od * BLOCK_MODEL_K + r) * D_MODEL_V + (os * BLOCK_MODEL_V + c))
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_
    (fun a ha => by
      rcases ha with (⟨hr, b, hb, r, hrB, c, hcB, ho⟩ | ⟨hr, b, hb, ho⟩) | ⟨hr, r, hrB, c, hcB, ho⟩
      · refine Or.inl (Or.inr (Or.inl ⟨hr, NUM_BLOCK - 2 - b, by omega, by omega, r, hrB, c, hcB, ?_⟩))
        have hsub : NUM_BLOCK - 2 - (NUM_BLOCK - 2 - b) = b := by omega
        rw [hsub]; exact ho
      · refine Or.inl (Or.inr (Or.inr ⟨hr, NUM_BLOCK - 2 - b, by omega, by omega, ?_⟩))
        have hsub : NUM_BLOCK - 2 - (NUM_BLOCK - 2 - b) = b := by omega
        rw [hsub]; exact ho
      · exact Or.inr ⟨hr, r, hrB, c, hcB, ho⟩)
  cases gate <;> cases incoming <;>
  ( dsimp only [backwardKernel, backwardSignature, ComputeKernel.toAlgKernel,
      ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
      Except.bind, bind]
    -- offset_bh, offset_d, offset_s, NUM_K, NUM_V
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar obh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar od) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar os) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp; rfl))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar NUM_K) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hBKne : BLOCK_MODEL_K ≠ 0 := by omega
      simp [evalOp, hBKne, Tile.bop, Tile.cop, ComparableDType.ne, IntegralDType.floorDiv, NUM_K]))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar NUM_V) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hBVne : BLOCK_MODEL_V ≠ 0 := by omega
      simp [evalOp, hBVne, Tile.bop, Tile.cop, ComparableDType.ne, IntegralDType.floorDiv, NUM_V]))) ?_
    rintro _ rfl
    have hNB1 : 1 ≤ NUM_BLOCK := by omega
    -- S, DI, DS, DG, d initial pointer assignments
    refine ExecStruct.cons (ExecStruct.assign_op (v := sPtr (NUM_BLOCK - 2)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hNB, Tile.ptrAdd, Tile.bop, Tile.cop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, sPtr, baseTile, KV]
      funext i; apply Prod.ext; · rfl
      · ring))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := diPtr (NUM_BLOCK - 2)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hNB, Tile.ptrAdd, Tile.bop, Tile.cop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, diPtr, baseTile, KV]
      funext i; apply Prod.ext; · rfl
      · ring))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := dsPtr (NUM_BLOCK - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hNB1, Tile.ptrAdd, Tile.bop, Tile.cop, Tile.expandDim, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, dsPtr, baseTile, KV]
      funext i; apply Prod.ext; · rfl
      · ring))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := dgPtr (NUM_BLOCK - 2)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hNB, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, dgPtr, NKV]
      ring))) ?_
    rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := dPtr (NUM_BLOCK - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hNB1, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, dPtr]))) ?_
    rintro _ rfl
    -- Dacc = tl.zeros([BLOCK_MODEL_K, BLOCK_MODEL_V], float32)
    refine ExecStruct.cons_assign_op_ex (OpStruct.of_pureTotal_nil (by simp [opPureTotal])) (fun _ => ?_)
    -- Loop invariant: DS and d are exact for all k ≤ NUM_BLOCK - 1; S, DI, DG are exact while k < NUM_BLOCK - 1.
    let Inv : Nat → BlockState → Prop := fun k st =>
      st.regs .nat [] "offset_bh" = some (Tile.scalar obh) ∧
      st.regs .nat [] "offset_d" = some (Tile.scalar od) ∧
      st.regs .nat [] "offset_s" = some (Tile.scalar os) ∧
      st.regs .nat [] "NUM_K" = some (Tile.scalar NUM_K) ∧
      st.regs .nat [] "NUM_V" = some (Tile.scalar NUM_V) ∧
      st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "DS" = some (dsPtr (NUM_BLOCK - 1 - k)) ∧
      st.regs .ptr [] "d" = some (dPtr (NUM_BLOCK - 1 - k)) ∧
      (k < NUM_BLOCK - 1 → st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "S" = some (sPtr (NUM_BLOCK - 2 - k))) ∧
      (k < NUM_BLOCK - 1 → st.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "DI" = some (diPtr (NUM_BLOCK - 2 - k))) ∧
      (k < NUM_BLOCK - 1 → st.regs .ptr [] "DG" = some (dgPtr (NUM_BLOCK - 2 - k))) ∧
      (st.regs .real [BLOCK_MODEL_K, BLOCK_MODEL_V] "Dacc").isSome = Bool.true
    refine ExecStruct.cons (ExecStruct.mono_init
      (ExecStruct.forRangeDyn_one (W := W) (A := ALoop) (Inv := Inv)
        (a := 0) (b := NUM_BLOCK - 1) (Nat.zero_le _) ?_ ?_ ?_ ?_ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, h0, _⟩ | ⟨_, _, h0, _⟩; exact hR; omega; omega)) ?_
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [evalOp, hNB1, Tile.bop, Tile.cop, NumericDType.sub, ComparableDType.ge])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact ⟨by simp, by simp, by simp, by simp, by simp,
        by simp, by simp, fun _ => by simp, fun _ => by simp, fun _ => by simp, by simp⟩
    · intro k _ hkLt st ⟨hOBH, hOD, hOS, hNK, hNV, hDS, hd, hS, hDI, hDG, hDacc⟩
      let st0 := st.setReg "i" .nat [] (Tile.scalar k)
      have hSk := hS hkLt
      have hDIk := hDI hkLt
      have hDGk := hDG hkLt
      -- S_i = tl.load(S); DS_i = tl.load(DS); d_i = tl.load(d)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vSi => ?_)
      · exact OpStruct.load_ptr_none (ptrs := sPtr (NUM_BLOCK - 2 - k))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hSk]))
          (fun i => Or.inl (Or.inl (Or.inl ⟨rfl, NUM_BLOCK - 2 - k, by omega,
            i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by simp [sPtr, baseTile, KV]; ring⟩)))
      refine ExecStruct.cons_assign_op_ex ?_ (fun vDSi => ?_)
      · exact OpStruct.load_ptr_none (ptrs := dsPtr (NUM_BLOCK - 1 - k))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hDS]))
          (fun i => Or.inl (Or.inl (Or.inr ⟨rfl, NUM_BLOCK - 1 - k, by omega,
            i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by simp [dsPtr, baseTile, KV]; ring⟩)))
      refine ExecStruct.cons_assign_op_ex ?_ (fun vdi => ?_)
      · exact OpStruct.load_ptr_none (ptrs := dPtr (NUM_BLOCK - 1 - k))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hd]))
          (fun _ => Or.inl (Or.inr ⟨rfl, NUM_BLOCK - 1 - k, by omega, rfl⟩))
      -- Dacc = Dacc * d_i + DS_i; DG_i = tl.sum(Dacc * S_i.to(float32))
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "Dacc"⟩,
          ⟨source.toTileDType, [BLOCK_MODEL_K, BLOCK_MODEL_V], "S_i"⟩,
          ⟨dsDType, [BLOCK_MODEL_K, BLOCK_MODEL_V], "DS_i"⟩,
          ⟨dDType, [], "d_i"⟩])
        (X := ["offset_bh", "offset_d", "offset_s", "NUM_K", "NUM_V", "S", "DI", "DS", "DG", "d"])
        (l := [_, _]) ?_ (by simp [pureBlockOk, pureStmtOk, opPureTotal, dsDType, dDType, -List.contains_eq_mem]; rfl) ?_
      · intro rk hrk
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl | rfl
        · simpa [st0] using hDacc
        · simp
        · simp [dsDType]
        · simp [dDType]
      intro stP hPP
      let AMid : WriteFootprint := fun a =>
        ALoop k a ∨ (a.1 = DG ∧ a.2 = obh * NUM_BLOCK * NUM_K * NUM_V + (NUM_BLOCK - 2 - k) * NKV + od * NUM_V + os)
      -- tl.store(DG, DG_i.to(...))
      refine ExecStruct.cons (ExecStruct.store_ptr_none_pure (W := W) (A₀ := ALoop k) (A₁ := AMid)
        (S := [⟨.real, [], "DG_i"⟩])
        (ptrs := dgPtr (NUM_BLOCK - 2 - k))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h := hPP.2.2.2.2.1 "DG" (by decide) .ptr []
          simp [h, st0, hDGk]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [], "DG_i"⟩ (by simp))
        (by simp [opPureTotal])
        (fun _ => Or.inl (Or.inr ⟨rfl, NUM_BLOCK - 2 - k, by omega, by simp [dgPtr, NKV]; ring⟩))
        (fun reg off hA => hA.imp_right fun ⟨hr, ho⟩ => ⟨PUnit.unit, hr.symm, by simp [dgPtr, NKV]; dsimp at ho; rw [ho]; ring⟩)) ?_
      rintro stS1 ⟨hregsS1, _, _, _⟩
      -- tl.store(DI, Dacc.to(...))
      refine ExecStruct.cons (ExecStruct.store_ptr_none_pure (W := W) (A₀ := AMid) (A₁ := ALoop (k + 1))
        (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "Dacc"⟩])
        (ptrs := diPtr (NUM_BLOCK - 2 - k))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h := hPP.2.2.2.2.1 "DI" (by decide) .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V]
          simp [hregsS1, h, st0, hDIk]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; rw [hregsS1]; exact hPP.2.2.2.2.2 ⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "Dacc"⟩ (by simp))
        (by simp [opPureTotal])
        (fun i => Or.inl (Or.inl ⟨rfl, NUM_BLOCK - 2 - k, by omega, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by
          simp [diPtr, baseTile, KV]; ring⟩))
        (fun reg off hA1 => by
          rcases hA1 with hR | ⟨hr, j, hj, hjN, r, hrB, c, hcB, ho⟩ | ⟨hr, j, hj, hjN, ho⟩
          · exact Or.inl (Or.inl (Or.inl hR))
          · by_cases hlt : j < k
            · exact Or.inl (Or.inl (Or.inr (Or.inl ⟨hr, j, hlt, hjN, r, hrB, c, hcB, ho⟩)))
            · have hjEq : j = k := by omega
              subst hjEq
              exact Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), hr.symm, by simp [diPtr, baseTile, KV]; dsimp at ho; rw [ho]; ring⟩
          · by_cases hlt : j < k
            · exact Or.inl (Or.inl (Or.inr (Or.inr ⟨hr, j, hlt, hjN, ho⟩)))
            · have hjEq : j = k := by omega
              subst hjEq
              exact Or.inl (Or.inr ⟨hr, ho⟩))) ?_
      rintro stS2 ⟨hregsS2, _, _, _⟩
      -- S -= KV; DI -= KV; DS -= KV; DG -= NUM_K * NUM_V; d -= 1
      have hS_pre : stS2.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "S" = some (sPtr (NUM_BLOCK - 2 - k)) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "S" (by decide)]; simpa [st0] using hSk
      have hDI_pre : stS2.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "DI" = some (diPtr (NUM_BLOCK - 2 - k)) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "DI" (by decide)]; simpa [st0] using hDIk
      have hDS_pre : stS2.regs .ptr [BLOCK_MODEL_K, BLOCK_MODEL_V] "DS" = some (dsPtr (NUM_BLOCK - 1 - k)) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "DS" (by decide)]; simpa [st0] using hDS
      have hDG_pre : stS2.regs .ptr [] "DG" = some (dgPtr (NUM_BLOCK - 2 - k)) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "DG" (by decide)]; simpa [st0] using hDGk
      have hd_pre : stS2.regs .ptr [] "d" = some (dPtr (NUM_BLOCK - 1 - k)) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "d" (by decide)]; simpa [st0] using hd
      have hNK_pre : stS2.regs .nat [] "NUM_K" = some (Tile.scalar NUM_K) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "NUM_K" (by decide)]; simpa [st0] using hNK
      have hNV_pre : stS2.regs .nat [] "NUM_V" = some (Tile.scalar NUM_V) := by
        rw [hregsS2, hregsS1, hPP.2.2.2.2.1 "NUM_V" (by decide)]; simpa [st0] using hNV
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (sPtr (NUM_BLOCK - 2 - k)) (Tile.scalar KV))
        (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
          simp [hS_pre, Tile.bop, NumericDType.mul, KV]))) ?_
      rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (diPtr (NUM_BLOCK - 2 - k)) (Tile.scalar KV))
        (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
          simp [hDI_pre, Tile.bop, NumericDType.mul, KV]))) ?_
      rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := dsPtr (NUM_BLOCK - 1 - (k + 1)))
        (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
          simp [hDS_pre, Tile.ptrSub, Tile.bop, NumericDType.mul, dsPtr, KV]
          funext i; apply Prod.ext; · rfl
          · have hsub : NUM_BLOCK - 1 - k = (NUM_BLOCK - 1 - (k + 1)) + 1 := by omega
            rw [hsub, Nat.add_mul, Nat.one_mul, ← Nat.add_assoc, Nat.add_sub_cancel]))) ?_
      rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.nil (dgPtr (NUM_BLOCK - 2 - k)) (Tile.scalar NKV))
        (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
          simp [hDG_pre, hNK_pre, hNV_pre, Tile.bop, NumericDType.mul, NKV]))) ?_
      rintro _ rfl
      refine (ExecStruct.assign_op (v := dPtr (NUM_BLOCK - 1 - (k + 1)))
        (OpStruct.of_memFree (A := ALoop (k + 1)) (by simp [opMemFree]) (by
          simp [hd_pre, Tile.ptrSub, dPtr]
          have hsub : NUM_BLOCK - 1 - k = (NUM_BLOCK - 1 - (k + 1)) + 1 := by omega
          rw [hsub, ← Nat.add_assoc, Nat.add_sub_cancel]))).weaken (fun _ h => h) ?_
      rintro _ rfl
      refine ⟨by simp [hregsS2, hregsS1, hPP.2.2.2.2.1 "offset_bh" (by decide), st0, hOBH],
              by simp [hregsS2, hregsS1, hPP.2.2.2.2.1 "offset_d" (by decide), st0, hOD],
              by simp [hregsS2, hregsS1, hPP.2.2.2.2.1 "offset_s" (by decide), st0, hOS],
              by simp [hNK_pre], by simp [hNV_pre], by simp, by simp, ?_, ?_, ?_, ?_⟩
      · intro hlt1
        simp [BlockState.setReg_same, BlockState.setReg_ne_name]
        apply Tile.ext; intro i; apply Prod.ext; · rfl
        · simp [Tile.ptrSub, sPtr, KV, baseTile]
          have hsub : NUM_BLOCK - 2 - k = (NUM_BLOCK - 2 - (k + 1)) + 1 := by omega
          rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hlt1
        simp [BlockState.setReg_same, BlockState.setReg_ne_name]
        apply Tile.ext; intro i; apply Prod.ext; · rfl
        · simp [Tile.ptrSub, diPtr, KV, baseTile]
          have hsub : NUM_BLOCK - 2 - k = (NUM_BLOCK - 2 - (k + 1)) + 1 := by omega
          rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hlt1
        simp [BlockState.setReg_same, BlockState.setReg_ne_name]
        apply Tile.ext; intro _; apply Prod.ext; · rfl
        · simp [Tile.ptrSub, dgPtr, NKV]
          have hsub : NUM_BLOCK - 2 - k = (NUM_BLOCK - 2 - (k + 1)) + 1 := by omega
          rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · simp [hregsS2, hregsS1, hPP.2.2.2.2.2 ⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "Dacc"⟩ (by simp)]
    · -- Post-loop: DL = ...; DS_i = load(DS); d_i = load(d); Dacc = Dacc * d_i + DS_i; store(DL, Dacc)
      intro sEnd ⟨hOBH, hOD, hOS, _, _, hDS, hd, _, _, _, hDacc⟩
      have hSubZero : NUM_BLOCK - 1 - (NUM_BLOCK - 1) = 0 := Nat.sub_self _
      rw [hSubZero] at hDS hd
      refine ExecStruct.cons (ExecStruct.assign_op (v := dlPtr) (OpStruct.of_memFree (A := ALoop (NUM_BLOCK - 1)) (by simp [opMemFree]) (by
        simp [hOBH, hOD, hOS, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, dlPtr]
        funext i; apply Prod.ext; · rfl
        · change obh * D_MODEL_K * D_MODEL_V + od * D_MODEL_V * BLOCK_MODEL_K +
            i.1.val * D_MODEL_V + os * BLOCK_MODEL_V + i.2.1.val = _
          ring))) ?_
      rintro _ rfl
      refine ExecStruct.cons_assign_op_ex ?_ (fun vDS0 => ?_)
      · exact OpStruct.load_ptr_none (ptrs := dsPtr 0)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hDS]))
          (fun i => Or.inl (Or.inl (Or.inr ⟨rfl, 0, by omega, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, by
            simp [dsPtr, baseTile, KV]⟩)))
      refine ExecStruct.cons_assign_op_ex ?_ (fun vd0 => ?_)
      · exact OpStruct.load_ptr_none (ptrs := dPtr 0)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hd]))
          (fun _ => Or.inl (Or.inr ⟨rfl, 0, by omega, rfl⟩))
      refine ExecStruct.cons_assign_pureTotal
        (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "Dacc"⟩,
          ⟨dsDType, [BLOCK_MODEL_K, BLOCK_MODEL_V], "DS_i"⟩, ⟨dDType, [], "d_i"⟩])
        ?_ (by simp [opPureTotal, dsDType, dDType, -List.contains_eq_mem]) (fun _ => ?_)
      · intro rk hrk
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl
        · simpa using hDacc
        · simp [dsDType]
        · simp [dDType]
      refine (ExecStruct.store_ptr_none_pure (W := W) (A₀ := ALoop (NUM_BLOCK - 1)) (A₁ := AFinal)
        (S := [⟨.real, [BLOCK_MODEL_K, BLOCK_MODEL_V], "Dacc"⟩])
        (ptrs := dlPtr)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
        (by simp [opPureTotal])
        (fun i => Or.inr ⟨rfl, i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, rfl⟩)
        (fun reg off hA => hA.imp_right fun ⟨hr, r, hrB, c, hcB, ho⟩ =>
          ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), hr.symm, ho.symm⟩)).weaken
        (fun _ h => h) (fun _ _ => trivial) )

/-- Per-kernel in-bounds write theorem for `chunk_gate_recurrence` backward kernel. -/
theorem chunk_gate_recurrence_backward_foot_inBounds (DI DG DL : RegionName)
    (NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V BH DK DV : Nat)
    (hNB : 2 ≤ NUM_BLOCK)
    (hDK : DK ≤ D_MODEL_K / BLOCK_MODEL_K) (hDV : DV ≤ D_MODEL_V / BLOCK_MODEL_V)
    (idx : GridIndex ⟨[BH, DK, DV]⟩) (a : RegionName × Nat)
    (hOwn : chunkGateRecBwdOwn DI DG DL NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = DI ∧ a.2 < BH * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V))) ∨
    (a.1 = DG ∧ a.2 < BH * (NUM_BLOCK * ((D_MODEL_K / BLOCK_MODEL_K) * (D_MODEL_V / BLOCK_MODEL_V)))) ∨
    (a.1 = DL ∧ a.2 < BH * (D_MODEL_K * D_MODEL_V)) := by
  have hDKmul : DK * BLOCK_MODEL_K ≤ D_MODEL_K :=
    Nat.le_trans (Nat.mul_le_mul_right BLOCK_MODEL_K hDK) (Nat.div_mul_le_self D_MODEL_K BLOCK_MODEL_K)
  have hDVmul : DV * BLOCK_MODEL_V ≤ D_MODEL_V :=
    Nat.le_trans (Nat.mul_le_mul_right BLOCK_MODEL_V hDV) (Nat.div_mul_le_self D_MODEL_V BLOCK_MODEL_V)
  rcases hOwn with (⟨hr, b, hb, r, hrB, c, hcB, ho⟩ | ⟨hr, b, hb, ho⟩) | ⟨hr, r, hrB, c, hcB, ho⟩
  · left; refine ⟨hr, ?_⟩
    have hd : idx.toPids 1 * BLOCK_MODEL_K + r < D_MODEL_K :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt idx) hrB) hDKmul
    have hv : idx.toPids 2 * BLOCK_MODEL_V + c < D_MODEL_V :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt idx) hcB) hDVmul
    have h1 := linear2_lt (grid3_pid0_lt idx) (linear2_lt (by omega : b < NUM_BLOCK) (linear2_lt hd hv))
    rw [ho]
    linarith [mul_assoc (idx.toPids 0) NUM_BLOCK D_MODEL_K,
      mul_assoc (idx.toPids 0 * NUM_BLOCK) D_MODEL_K D_MODEL_V,
      mul_assoc (idx.toPids 0) NUM_BLOCK (D_MODEL_K * D_MODEL_V)]
  · right; left; refine ⟨hr, ?_⟩
    set NK := D_MODEL_K / BLOCK_MODEL_K
    set NV := D_MODEL_V / BLOCK_MODEL_V
    have hk : idx.toPids 1 < NK := Nat.lt_of_lt_of_le (grid3_pid1_lt idx) hDK
    have hv : idx.toPids 2 < NV := Nat.lt_of_lt_of_le (grid3_pid2_lt idx) hDV
    have h1 := linear2_lt (grid3_pid0_lt idx) (linear2_lt (by omega : b < NUM_BLOCK) (linear2_lt hk hv))
    rw [ho]
    linarith [mul_assoc (idx.toPids 0) NUM_BLOCK NK,
      mul_assoc (idx.toPids 0 * NUM_BLOCK) NK NV,
      mul_assoc (idx.toPids 0) NUM_BLOCK (NK * NV)]
  · right; right; refine ⟨hr, ?_⟩
    have hd : idx.toPids 1 * BLOCK_MODEL_K + r < D_MODEL_K :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt idx) hrB) hDKmul
    have hv : idx.toPids 2 * BLOCK_MODEL_V + c < D_MODEL_V :=
      Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt idx) hcB) hDVmul
    have h1 := linear2_lt (grid3_pid0_lt idx) (linear2_lt hd hv)
    rw [ho]
    linarith [mul_assoc (idx.toPids 0) D_MODEL_K D_MODEL_V]

/-- Whole-grid structural theorem for `chunk_gate_recurrence` backward kernel.
Host launcher: `chunk_gate_recurrence.py:259-293` launches `(B * H, D_k // BLOCK_MODEL_K, D_v // BLOCK_MODEL_V)`
with three freshly allocated output tensors `DI`, `DG`, `DL` (lines 280-282).
Requires `2 ≤ NUM_BLOCK` (stronger than host's `N > 0` guard at line 270 due to the lowered
unconditional `NUM_BLOCK - 2` offset before the loop) and `0 < BLOCK_MODEL_K`, `0 < BLOCK_MODEL_V`. -/
theorem chunk_gate_recurrence_backward_structural
    (source : FloatDType) (gate incoming : Storage) (S d DI DG DL DS : RegionName)
    (NUM_HEAD NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V BH DK DV : Nat)
    (hNB : 2 ≤ NUM_BLOCK) (hBK : 0 < BLOCK_MODEL_K) (hBV : 0 < BLOCK_MODEL_V)
    (hDK : DK ≤ D_MODEL_K / BLOCK_MODEL_K) (hDV : DV ≤ D_MODEL_V / BLOCK_MODEL_V)
    (hDIDG : DI ≠ DG) (hDIDL : DI ≠ DL) (hDGDL : DG ≠ DL)
    (s : BlockState) :
    GridStructural
      (backwardKernel source gate incoming S d DI DG DL DS NUM_HEAD NUM_BLOCK
        D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V).toAlgKernel
      ⟨[BH, DK, DV]⟩
      (fun idx => chunkGateRecBwdOwn DI DG DL NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGateRecBwdRead S d DS NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[BH, DK, DV]⟩) (a : RegionName × Nat), chunkGateRecBwdOwn DI DG DL NUM_BLOCK D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = DI ∧ a.2 < BH * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V))) ∨
      (a.1 = DG ∧ a.2 < BH * (NUM_BLOCK * ((D_MODEL_K / BLOCK_MODEL_K) * (D_MODEL_V / BLOCK_MODEL_V)))) ∨
      (a.1 = DL ∧ a.2 < BH * (D_MODEL_K * D_MODEL_V))) := by
  have hDKmul : DK * BLOCK_MODEL_K ≤ D_MODEL_K :=
    Nat.le_trans (Nat.mul_le_mul_right BLOCK_MODEL_K hDK) (Nat.div_mul_le_self D_MODEL_K BLOCK_MODEL_K)
  have hDVmul : DV * BLOCK_MODEL_V ≤ D_MODEL_V :=
    Nat.le_trans (Nat.mul_le_mul_right BLOCK_MODEL_V hDV) (Nat.div_mul_le_self D_MODEL_V BLOCK_MODEL_V)
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne ⟨reg, off⟩ h₁ h₂ => ?_),
    fun idx a ha => chunk_gate_recurrence_backward_foot_inBounds DI DG DL NUM_BLOCK D_MODEL_K D_MODEL_V
      BLOCK_MODEL_K BLOCK_MODEL_V BH DK DV hNB hDK hDV idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunk_gate_recurrence_backward_program source gate incoming S d DI DG DL DS NUM_HEAD NUM_BLOCK
        D_MODEL_K D_MODEL_V BLOCK_MODEL_K BLOCK_MODEL_V hNB hBK hBV (st.withGridIndex idx)
  · rcases h₁ with (⟨hr₁, b₁, hb₁, r₁, hrB₁, c₁, hcB₁, ho₁⟩ | ⟨hr₁, b₁, hb₁, ho₁⟩) | ⟨hr₁, r₁, hrB₁, c₁, hcB₁, ho₁⟩ <;>
    rcases h₂ with (⟨hr₂, b₂, hb₂, r₂, hrB₂, c₂, hcB₂, ho₂⟩ | ⟨hr₂, b₂, hb₂, ho₂⟩) | ⟨hr₂, r₂, hrB₂, c₂, hcB₂, ho₂⟩
    · -- DI vs DI
      have hd1 : i₁.toPids 1 * BLOCK_MODEL_K + r₁ < D_MODEL_K :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₁) hrB₁) hDKmul
      have hd2 : i₂.toPids 1 * BLOCK_MODEL_K + r₂ < D_MODEL_K :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₂) hrB₂) hDKmul
      have hv1 : i₁.toPids 2 * BLOCK_MODEL_V + c₁ < D_MODEL_V :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt i₁) hcB₁) hDVmul
      have hv2 : i₂.toPids 2 * BLOCK_MODEL_V + c₂ < D_MODEL_V :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt i₂) hcB₂) hDVmul
      have hkv1 := linear2_lt hd1 hv1
      have hkv2 := linear2_lt hd2 hv2
      have hEq : i₁.toPids 0 * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V)) +
          (b₁ * (D_MODEL_K * D_MODEL_V) + ((i₁.toPids 1 * BLOCK_MODEL_K + r₁) * D_MODEL_V + (i₁.toPids 2 * BLOCK_MODEL_V + c₁))) =
          i₂.toPids 0 * (NUM_BLOCK * (D_MODEL_K * D_MODEL_V)) +
          (b₂ * (D_MODEL_K * D_MODEL_V) + ((i₂.toPids 1 * BLOCK_MODEL_K + r₂) * D_MODEL_V + (i₂.toPids 2 * BLOCK_MODEL_V + c₂))) := by
        have := ho₁.symm.trans ho₂; linarith [mul_assoc (i₁.toPids 0) NUM_BLOCK D_MODEL_K,
          mul_assoc (i₁.toPids 0 * NUM_BLOCK) D_MODEL_K D_MODEL_V,
          mul_assoc (i₂.toPids 0) NUM_BLOCK D_MODEL_K,
          mul_assoc (i₂.toPids 0 * NUM_BLOCK) D_MODEL_K D_MODEL_V,
          mul_assoc (i₁.toPids 0) NUM_BLOCK (D_MODEL_K * D_MODEL_V),
          mul_assoc (i₂.toPids 0) NUM_BLOCK (D_MODEL_K * D_MODEL_V)]
      have ⟨h0eq, hrem1⟩ := stride2_inj (linear2_lt (by omega : b₁ < NUM_BLOCK) hkv1) (linear2_lt (by omega : b₂ < NUM_BLOCK) hkv2) hEq
      have ⟨_, hrem2⟩ := stride2_inj hkv1 hkv2 hrem1
      have ⟨hKeq, hVeq⟩ := stride2_inj hv1 hv2 hrem2
      have ⟨h1eq, _⟩ := stride2_inj hrB₁ hrB₂ hKeq
      have ⟨h2eq, _⟩ := stride2_inj hcB₁ hcB₂ hVeq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDIDG (hr₁.symm.trans hr₂)
    · exact hDIDL (hr₁.symm.trans hr₂)
    · exact hDIDG (hr₂.symm.trans hr₁)
    · -- DG vs DG
      set NK := D_MODEL_K / BLOCK_MODEL_K
      set NV := D_MODEL_V / BLOCK_MODEL_V
      have hk1 : i₁.toPids 1 < NK := Nat.lt_of_lt_of_le (grid3_pid1_lt i₁) hDK
      have hk2 : i₂.toPids 1 < NK := Nat.lt_of_lt_of_le (grid3_pid1_lt i₂) hDK
      have hv1 : i₁.toPids 2 < NV := Nat.lt_of_lt_of_le (grid3_pid2_lt i₁) hDV
      have hv2 : i₂.toPids 2 < NV := Nat.lt_of_lt_of_le (grid3_pid2_lt i₂) hDV
      have hkv1 := linear2_lt hk1 hv1
      have hkv2 := linear2_lt hk2 hv2
      have hEq : i₁.toPids 0 * (NUM_BLOCK * (NK * NV)) + (b₁ * (NK * NV) + (i₁.toPids 1 * NV + i₁.toPids 2)) =
          i₂.toPids 0 * (NUM_BLOCK * (NK * NV)) + (b₂ * (NK * NV) + (i₂.toPids 1 * NV + i₂.toPids 2)) := by
        have := ho₁.symm.trans ho₂; linarith [mul_assoc (i₁.toPids 0) NUM_BLOCK NK,
          mul_assoc (i₁.toPids 0 * NUM_BLOCK) NK NV,
          mul_assoc (i₂.toPids 0) NUM_BLOCK NK,
          mul_assoc (i₂.toPids 0 * NUM_BLOCK) NK NV,
          mul_assoc (i₁.toPids 0) NUM_BLOCK (NK * NV),
          mul_assoc (i₂.toPids 0) NUM_BLOCK (NK * NV)]
      have ⟨h0eq, hrem1⟩ := stride2_inj (linear2_lt (by omega : b₁ < NUM_BLOCK) hkv1) (linear2_lt (by omega : b₂ < NUM_BLOCK) hkv2) hEq
      have ⟨_, hrem2⟩ := stride2_inj hkv1 hkv2 hrem1
      have ⟨h1eq, h2eq⟩ := stride2_inj hv1 hv2 hrem2
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDGDL (hr₁.symm.trans hr₂)
    · exact hDIDL (hr₂.symm.trans hr₁)
    · exact hDGDL (hr₂.symm.trans hr₁)
    · -- DL vs DL
      have hd1 : i₁.toPids 1 * BLOCK_MODEL_K + r₁ < D_MODEL_K :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₁) hrB₁) hDKmul
      have hd2 : i₂.toPids 1 * BLOCK_MODEL_K + r₂ < D_MODEL_K :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₂) hrB₂) hDKmul
      have hv1 : i₁.toPids 2 * BLOCK_MODEL_V + c₁ < D_MODEL_V :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt i₁) hcB₁) hDVmul
      have hv2 : i₂.toPids 2 * BLOCK_MODEL_V + c₂ < D_MODEL_V :=
        Nat.lt_of_lt_of_le (linear2_lt (grid3_pid2_lt i₂) hcB₂) hDVmul
      have hkv1 := linear2_lt hd1 hv1
      have hkv2 := linear2_lt hd2 hv2
      have hEq : i₁.toPids 0 * (D_MODEL_K * D_MODEL_V) + ((i₁.toPids 1 * BLOCK_MODEL_K + r₁) * D_MODEL_V + (i₁.toPids 2 * BLOCK_MODEL_V + c₁)) =
          i₂.toPids 0 * (D_MODEL_K * D_MODEL_V) + ((i₂.toPids 1 * BLOCK_MODEL_K + r₂) * D_MODEL_V + (i₂.toPids 2 * BLOCK_MODEL_V + c₂)) := by
        have := ho₁.symm.trans ho₂; linarith [mul_assoc (i₁.toPids 0) D_MODEL_K D_MODEL_V,
          mul_assoc (i₂.toPids 0) D_MODEL_K D_MODEL_V]
      have ⟨h0eq, hrem⟩ := stride2_inj hkv1 hkv2 hEq
      have ⟨hKeq, hVeq⟩ := stride2_inj hv1 hv2 hrem
      have ⟨h1eq, _⟩ := stride2_inj hrB₁ hrB₂ hKeq
      have ⟨h2eq, _⟩ := stride2_inj hcB₁ hcB₂ hVeq
      exact hne (grid3_ext h0eq h1eq h2eq)

end ChunkGateRecurrenceRow

/-! ## Row 1: `bmm_chunk_fwd` (`BmmChunkFwd.originalKernel`, `BmmChunkFwd.clearUpperKernel`) -/

section BmmChunkFwdRow

open VeriTile.Bench.Repairs.BmmChunkFwd
open VeriTile.Bench.TritonBenchG.BmmChunkFwd.TypedSource

/-- Owned output cells of 3D program `(pid0, pid_b, pid_ch)` in `bmm_chunk_fwd.originalKernel`.
On causally skipped upper-triangular tiles (`IS_CAUSAL = true` and `pid_n * BLOCK_SIZE_N ≥ (pid_m + 1) * BLOCK_SIZE_M`),
the kernel returns early and writes nothing. -/
def bmmChunkFwdOwn (out_ptr : RegionName)
    (chunk_size ngroups stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      BLOCK_SIZE_M BLOCK_SIZE_N : Nat) (IS_CAUSAL : Bool)
    (pid0 pid_b pid_ch : Nat) : WriteFootprint :=
  let num_pid_n := (chunk_size + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
  let pid_m := pid0 / num_pid_n
  let pid_n := pid0 % num_pid_n
  let pid_c := pid_ch / ngroups
  let pid_h := pid_ch % ngroups
  fun a =>
    ¬ (IS_CAUSAL = Bool.true ∧ pid_n * BLOCK_SIZE_N ≥ (pid_m + 1) * BLOCK_SIZE_M) ∧
    a.1 = out_ptr ∧
    ∃ r c : Nat, r < BLOCK_SIZE_M ∧ c < BLOCK_SIZE_N ∧
      pid_m * BLOCK_SIZE_M + r < chunk_size ∧
      pid_n * BLOCK_SIZE_N + c < chunk_size ∧
      a.2 = pid_b * stride_out_batch + pid_c * stride_out_chunk + pid_h * stride_out_head +
        (stride_outm * (pid_m * BLOCK_SIZE_M + r) + (pid_n * BLOCK_SIZE_N + c) * stride_outn)

/-- Tight per-program read footprint for `bmm_chunk_fwd.originalKernel`: exact active `a_ptr`, `b_ptr`,
and (when `HAS_SEQ_IDX = true`) `seq_idx_ptr` indices for tile `(pid_b, pid_c, pid_h, pid_m, pid_n)`.
Empty on causally skipped tiles. -/
def bmmChunkFwdReadDom (a_ptr b_ptr : RegionName) (seq_idx_ptr : Region .int)
    (seqlen chunk_size K ngroups
      stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N : Nat) (IS_CAUSAL HAS_SEQ_IDX : Bool)
    (pid0 pid_b pid_ch : Nat) : WriteFootprint :=
  let num_pid_n := (chunk_size + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
  let pid_m := pid0 / num_pid_n
  let pid_n := pid0 % num_pid_n
  let pid_c := pid_ch / ngroups
  let pid_h := pid_ch % ngroups
  let active := ¬ (IS_CAUSAL = Bool.true ∧ pid_n * BLOCK_SIZE_N ≥ (pid_m + 1) * BLOCK_SIZE_M)
  let readA : WriteFootprint := fun a =>
    active ∧ a.1 = a_ptr ∧
    ∃ r col : Nat, r < BLOCK_SIZE_M ∧ col < K ∧
      pid_m * BLOCK_SIZE_M + r < chunk_size ∧
      pid_c * chunk_size + (pid_m * BLOCK_SIZE_M + r) < seqlen ∧
      a.2 = pid_b * stride_a_batch + pid_c * chunk_size * stride_a_seqlen + pid_h * stride_a_head +
        ((pid_m * BLOCK_SIZE_M + r) * stride_a_seqlen + col * stride_ak)
  let readB : WriteFootprint := fun a =>
    active ∧ a.1 = b_ptr ∧
    ∃ c col : Nat, c < BLOCK_SIZE_N ∧ col < K ∧
      pid_n * BLOCK_SIZE_N + c < chunk_size ∧
      pid_c * chunk_size + (pid_n * BLOCK_SIZE_N + c) < seqlen ∧
      a.2 = pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_h * stride_b_head +
        (col * stride_bk + (pid_n * BLOCK_SIZE_N + c) * stride_b_seqlen)
  let readSeq : WriteFootprint := fun a =>
    active ∧ HAS_SEQ_IDX = Bool.true ∧ a.1 = Region.cast seq_idx_ptr ∧
    ((∃ r : Nat, r < BLOCK_SIZE_M ∧
        pid_m * BLOCK_SIZE_M + r < chunk_size ∧
        pid_c * chunk_size + (pid_m * BLOCK_SIZE_M + r) < seqlen ∧
        a.2 = pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen +
          (pid_m * BLOCK_SIZE_M + r) * stride_seq_idx_seqlen) ∨
     (∃ c : Nat, c < BLOCK_SIZE_N ∧
        pid_n * BLOCK_SIZE_N + c < chunk_size ∧
        pid_c * chunk_size + (pid_n * BLOCK_SIZE_N + c) < seqlen ∧
        a.2 = pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen +
          (pid_n * BLOCK_SIZE_N + c) * stride_seq_idx_seqlen))
  fpOr (fpOr readA readB) readSeq

set_option maxHeartbeats 8000000 in
theorem bmmChunkFwd_original_toAlgorithm
    (a_dtype b_dtype : Storage) (out_dtype dot_dtype : FloatDType) (a_ptr b_ptr out_ptr : RegionName)
    (seq_idx_ptr : Region .int)
    (seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K : Nat) (IS_CAUSAL HAS_SEQ_IDX : Bool) :
    (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
      seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgorithm? =
    Except.ok (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
      seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel := by
  cases a_dtype <;> cases b_dtype <;> cases dot_dtype <;> rfl

private def getBmmInner : List Stmt → List Stmt
  | [.ifThen _ inner] => inner
  | _ :: tl => getBmmInner tl
  | [] => []

private def extractBmmInnerLoop : List Stmt → List Stmt
  | [] => []
  | .forRangeInt _ _ _ _ body :: _ => body
  | _ :: tl => extractBmmInnerLoop tl

private def replaceBmmInnerLoop (newLoop : List Stmt) : List Stmt → List Stmt
  | [] => []
  | .forRangeInt n s e st _ :: tl => .forRangeInt n s e st newLoop :: tl
  | hd :: tl => hd :: replaceBmmInnerLoop newLoop tl

private def replaceBmmTopLoop (newLoop : List Stmt) : List Stmt → List Stmt
  | [] => []
  | [.ifThen c inner] => [.ifThen c (replaceBmmInnerLoop newLoop inner)]
  | hd :: tl => hd :: replaceBmmTopLoop newLoop tl

set_option maxHeartbeats 8000000 in
private theorem bmmChunkFwd_body_eq
    (a_dtype b_dtype : Storage) (out_dtype dot_dtype : FloatDType) (a_ptr b_ptr out_ptr : RegionName)
    (seq_idx_ptr : Region .int)
    (seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K : Nat)
    (IS_CAUSAL HAS_SEQ_IDX : Bool) :
    (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
      seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel.body =
    replaceBmmTopLoop
      (extractBmmInnerLoop (getBmmInner (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
        seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel.body))
      (BmmChunkFwd.originalKernel .fp32 .fp32 out_dtype .fp32 a_ptr b_ptr out_ptr seq_idx_ptr
        seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel.body := by
  cases a_dtype <;> cases b_dtype <;> cases dot_dtype <;> rfl

set_option maxHeartbeats 16000000 in
private theorem bmmChunkFwd_original_program
    (a_dtype b_dtype : Storage) (out_dtype dot_dtype : FloatDType) (a_ptr b_ptr out_ptr : RegionName)
    (seq_idx_ptr : Region .int)
    (seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K : Nat)
    (IS_CAUSAL HAS_SEQ_IDX : Bool)
    (hChunk : 0 < chunk_size) (hNg : 0 < ngroups)
    (hBN : 0 < BLOCK_SIZE_N) (hBK : 0 < BLOCK_SIZE_K)
    (s : BlockState) :
    ProgramStructural
      (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
        seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel
      (bmmChunkFwdOwn out_ptr chunk_size ngroups
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL (s.pids 0) (s.pids 1) (s.pids 2))
      (bmmChunkFwdReadDom a_ptr b_ptr seq_idx_ptr seqlen chunk_size K ngroups
        stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL HAS_SEQ_IDX (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  have hNumPidNPos : 0 < (chunk_size + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N := cdiv_pos hChunk hBN
  let p0 := s.pids 0
  let pb := s.pids 1
  let pch := s.pids 2
  let num_pid_n := (chunk_size + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
  let pm := p0 / num_pid_n
  let pn := p0 % num_pid_n
  let pc := pch / ngroups
  let ph := pch % ngroups
  let W := bmmChunkFwdOwn out_ptr chunk_size ngroups
    stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
    BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL p0 pb pch
  let R := bmmChunkFwdReadDom a_ptr b_ptr seq_idx_ptr seqlen chunk_size K ngroups
    stride_a_batch stride_a_seqlen stride_a_head stride_ak
    stride_b_batch stride_b_seqlen stride_b_head stride_bk
    stride_seq_idx_batch stride_seq_idx_seqlen
    BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL HAS_SEQ_IDX p0 pb pch
  let AFinal : WriteFootprint := fpOr R W
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => Or.inr hw)
  change ExecStruct W R AFinal
    (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
      seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel.body
    s (fun _ => True)
  rw [bmmChunkFwd_body_eq]
  dsimp only [BmmChunkFwd.originalKernel, ComputeKernel.toAlgKernel, BmmChunkFwd.signature,
    replaceBmmTopLoop, replaceBmmInnerLoop]
  -- Stmts 1..21: 19 scalar int64 casts + pid_b + pid_ch
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (seqlen : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (chunk_size : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (K : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ngroups : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_a_batch : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_a_seqlen : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_a_head : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_ak : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_b_batch : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_b_seqlen : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_b_head : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_bk : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_out_batch : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_out_chunk : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_out_head : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_outm : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_outn : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_seq_idx_batch : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (stride_seq_idx_seqlen : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (pb : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [pb]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (pch : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [pch]))) ?_; rintro _ rfl
  -- Stmt 22: pid_c = pid_ch // ngroups
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (pc : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonDiv]
    rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar (pch : Int)) (Tile.scalar (ngroups : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tdiv_nat, pc]))) ?_; rintro _ rfl
  -- Stmt 23: pid_h = pid_ch - pid_c * ngroups
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ph : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [Tile.bop, NumericDType.sub, NumericDType.mul]
    apply congrArg Tile.scalar
    have hdm := Nat.div_add_mod pch ngroups
    have hdmI : ((ngroups : Int) * (pc : Int) + (ph : Int)) = (pch : Int) := by exact_mod_cast hdm
    linarith))) ?_; rintro _ rfl
  -- Stmt 24: num_pid_n = tl.cdiv(chunk_size, BLOCK_SIZE_N)
  have hBN1 : 1 ≤ BLOCK_SIZE_N := hBN
  have hBK1 : 1 ≤ BLOCK_SIZE_K := hBK
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (num_pid_n : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonDiv]
    rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar ((chunk_size : Int) + ((BLOCK_SIZE_N : Int) - 1)))
      (Tile.scalar (BLOCK_SIZE_N : Int))
      (by simp [hBN1, Tile.bop, NumericDType.add, NumericDType.sub])
      (by simp)]
    simp [Tile.bop, int_cdiv_nat chunk_size BLOCK_SIZE_N hBN, num_pid_n]))) ?_; rintro _ rfl
  -- Stmt 25: pid_m = pid0 // num_pid_n
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (pm : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonDiv]
    rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar (p0 : Int)) (Tile.scalar (num_pid_n : Int)) (by simp [p0])
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tdiv_nat, pm]))) ?_; rintro _ rfl
  -- Stmt 26: pid_n = pid0 % num_pid_n
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (pn : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (p0 : Int)) (Tile.scalar (num_pid_n : Int)) (by simp [p0])
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat, pn]))) ?_; rintro _ rfl
  -- Stmt 27: guarded causal early return `.ifThen (.boolNot (ite IS_CAUSAL (ite (pn*BN >= (pm+1)*BM) true false) false)) [body]`
  by_cases hSkip : IS_CAUSAL = Bool.true ∧ pn * BLOCK_SIZE_N ≥ (pm + 1) * BLOCK_SIZE_M
  · refine ExecStruct.ifThen (b := Bool.false)
      (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        rcases hSkip with ⟨hC, hGe⟩
        have hGeI : ((pm : Int) + 1) * (BLOCK_SIZE_M : Int) ≤ (pn : Int) * (BLOCK_SIZE_N : Int) := by
          exact_mod_cast hGe
        simp [hC, evalOp, Tile.bop, Tile.cop, Tile.uop, NumericDType.add, NumericDType.mul,
          ComparableDType.ge, hGeI])) ?_
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨trivial, fun a ha => ha.elim id (fun hw => absurd hSkip hw.1)⟩
  · have hActive : ¬ (IS_CAUSAL = Bool.true ∧ pn * BLOCK_SIZE_N ≥ (pm + 1) * BLOCK_SIZE_M) := hSkip
    refine ExecStruct.ifThen (b := Bool.true)
      (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        cases hC : IS_CAUSAL with
        | «false» => simp [evalOp, Tile.uop]
        | «true» =>
          have hLt : pn * BLOCK_SIZE_N < (pm + 1) * BLOCK_SIZE_M := by
            by_contra hGe; exact hActive ⟨hC, by omega⟩
          have hLtI : ¬ (((pm : Int) + 1) * (BLOCK_SIZE_M : Int) ≤ (pn : Int) * (BLOCK_SIZE_N : Int)) := by
            have : (pn * BLOCK_SIZE_N : Int) < ((pm + 1) * BLOCK_SIZE_M : Int) := by exact_mod_cast hLt
            push_cast at this; omega
          simp [evalOp, Tile.bop, Tile.cop, Tile.uop, NumericDType.add, NumericDType.mul,
            ComparableDType.ge, hLtI])) ?_
    simp only [↓reduceIte]
    let a0 : Nat := pb * stride_a_batch + pc * chunk_size * stride_a_seqlen + ph * stride_a_head
    let b0 : Nat := pb * stride_b_batch + pc * chunk_size * stride_b_seqlen + ph * stride_b_head
    let seq0 : Nat := pb * stride_seq_idx_batch + pc * chunk_size * stride_seq_idx_seqlen
    let cslim : Int := min (chunk_size : Int) ((seqlen : Int) - ((pc * chunk_size : Nat) : Int))
    let offsMTile : Tile .int [BLOCK_SIZE_M] := ⟨fun i => Int.ofNat (pm * BLOCK_SIZE_M + i.1.val)⟩
    let offsNTile : Tile .int [BLOCK_SIZE_N] := ⟨fun i => Int.ofNat (pn * BLOCK_SIZE_N + i.1.val)⟩
    let offsKTile : Tile .int [BLOCK_SIZE_K] := ⟨fun i => Int.ofNat i.1.val⟩
    let aPtrsAt : Nat → Tile .ptr [BLOCK_SIZE_M, BLOCK_SIZE_K] := fun k =>
      ⟨fun i => (a_ptr, a0 + ((pm * BLOCK_SIZE_M + i.1.val) * stride_a_seqlen + (k * BLOCK_SIZE_K + i.2.1.val) * stride_ak))⟩
    let bPtrsAt : Nat → Tile .ptr [BLOCK_SIZE_K, BLOCK_SIZE_N] := fun k =>
      ⟨fun i => (b_ptr, b0 + ((k * BLOCK_SIZE_K + i.1.val) * stride_bk + (pn * BLOCK_SIZE_N + i.2.1.val) * stride_b_seqlen))⟩
    -- a_ptr += ...; b_ptr += ...
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (a_ptr, a0))
      (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, a0]
        apply congrArg Tile.scalar; apply Prod.ext; · rfl
        · change Int.toNat ((pb : Int) * (stride_a_batch : Int) + (pc : Int) * (chunk_size : Int) * (stride_a_seqlen : Int) +
            (ph : Int) * (stride_a_head : Int)) = _
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
            ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (b_ptr, b0))
      (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, b0]
        apply congrArg Tile.scalar; apply Prod.ext; · rfl
        · change Int.toNat ((pb : Int) * (stride_b_batch : Int) + (pc : Int) * (chunk_size : Int) * (stride_b_seqlen : Int) +
            (ph : Int) * (stride_b_head : Int)) = _
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
            ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
    -- if HAS_SEQ_IDX: seq_idx_ptr += ...
    refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R)
      (P := fun st =>
        st.regs .ptr [] "a_ptr" = some (Tile.scalar (a_ptr, a0)) ∧
        st.regs .ptr [] "b_ptr" = some (Tile.scalar (b_ptr, b0)) ∧
        (HAS_SEQ_IDX = Bool.true → st.regs .ptr [] "seq_idx_ptr" = some (Tile.scalar (Region.cast seq_idx_ptr, seq0))) ∧
        st.regs .int [] "pid_b" = some (Tile.scalar (pb : Int)) ∧
        st.regs .int [] "pid_c" = some (Tile.scalar (pc : Int)) ∧
        st.regs .int [] "pid_h" = some (Tile.scalar (ph : Int)) ∧
        st.regs .int [] "pid_m" = some (Tile.scalar (pm : Int)) ∧
        st.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)) ∧
        st.regs .int [] "seqlen" = some (Tile.scalar (seqlen : Int)) ∧
        st.regs .int [] "chunk_size" = some (Tile.scalar (chunk_size : Int)) ∧
        st.regs .int [] "K" = some (Tile.scalar (K : Int)) ∧
        st.regs .int [] "stride_a_seqlen" = some (Tile.scalar (stride_a_seqlen : Int)) ∧
        st.regs .int [] "stride_ak" = some (Tile.scalar (stride_ak : Int)) ∧
        st.regs .int [] "stride_b_seqlen" = some (Tile.scalar (stride_b_seqlen : Int)) ∧
        st.regs .int [] "stride_bk" = some (Tile.scalar (stride_bk : Int)) ∧
        st.regs .int [] "stride_out_batch" = some (Tile.scalar (stride_out_batch : Int)) ∧
        st.regs .int [] "stride_out_chunk" = some (Tile.scalar (stride_out_chunk : Int)) ∧
        st.regs .int [] "stride_out_head" = some (Tile.scalar (stride_out_head : Int)) ∧
        st.regs .int [] "stride_outm" = some (Tile.scalar (stride_outm : Int)) ∧
        st.regs .int [] "stride_outn" = some (Tile.scalar (stride_outn : Int)) ∧
        st.regs .int [] "stride_seq_idx_seqlen" = some (Tile.scalar (stride_seq_idx_seqlen : Int)))
      (b := HAS_SEQ_IDX) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
    · cases hseq : HAS_SEQ_IDX with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact ⟨⟨by simp, by simp, fun h => by simp [hseq] at h,
          by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp,
          by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp⟩,
          fun _ h => h⟩
      | «true» =>
        simp only [↓reduceIte]
        refine (ExecStruct.assign_op (v := Tile.scalar (Region.cast seq_idx_ptr, seq0))
          (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
            simp [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, seq0]
            apply congrArg Tile.scalar; apply Prod.ext; · rfl
            · change Int.toNat ((pb : Int) * (stride_seq_idx_batch : Int) +
                (pc : Int) * (chunk_size : Int) * (stride_seq_idx_seqlen : Int)) = _
              rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
                ← Int.natCast_add, Int.toNat_natCast]))).weaken (fun _ h => h) ?_
        rintro _ rfl
        exact ⟨by simp, by simp, fun _ => by simp,
          by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp,
          by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp, by simp⟩
    · rintro s1 ⟨hA1, hB1, hSeq1, hPB1, hPC1, hPH1, hPM1, hPN1, hSL1, hCS1, hK1,
        hSAS1, hSAK1, hSBS1, hSBK1, hSOB1, hSOC1, hSOH1, hSOM1, hSON1, hSIS1⟩
      -- offs_m, offs_n, offs_k, a_ptrs, b_ptrs, chunk_size_limit, acc
      refine ExecStruct.cons (ExecStruct.assign_op (v := offsMTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [hPM1, Tile.bop, NumericDType.mul, NumericDType.add, offsMTile]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := offsNTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [hPN1, Tile.bop, NumericDType.mul, NumericDType.add, offsNTile]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := offsKTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [offsKTile]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := aPtrsAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [hA1, hSAS1, hSAK1, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
          offsMTile, offsKTile, aPtrsAt]
        funext i; apply Prod.ext; · rfl
        · change a0 + Int.toNat (((pm * BLOCK_SIZE_M + i.1.val : Nat) : Int) * (stride_a_seqlen : Int) +
            (i.2.1.val : Int) * (stride_ak : Int)) = _
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := bPtrsAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [hB1, hSBS1, hSBK1, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add,
          offsNTile, offsKTile, bPtrsAt]
        funext i; apply Prod.ext; · rfl
        · change b0 + Int.toNat ((i.1.val : Int) * (stride_bk : Int) +
            ((pn * BLOCK_SIZE_N + i.2.1.val : Nat) : Int) * (stride_b_seqlen : Int)) = _
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar cslim) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [hCS1, hSL1, hPC1]; apply Tile.ext; intro _
        simp [Tile.select, Tile.cop, Tile.bop, NumericDType.sub, NumericDType.mul, ComparableDType.lt,
          TileCarrier, cslim, min_def, decide_eq_true_eq]
        split_ifs <;> omega))) ?_; rintro _ rfl
      refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
      -- Loop: for k in range(0, tl.cdiv(K, BLOCK_SIZE_K))
      let nK := (K + BLOCK_SIZE_K - 1) / BLOCK_SIZE_K
      let Inv : Int → BlockState → Prop := fun k st =>
        0 ≤ k ∧
        (st.regs .real [BLOCK_SIZE_M, BLOCK_SIZE_N] "acc").isSome = Bool.true ∧
        st.regs .ptr [BLOCK_SIZE_M, BLOCK_SIZE_K] "a_ptrs" = some (aPtrsAt k.toNat) ∧
        st.regs .ptr [BLOCK_SIZE_K, BLOCK_SIZE_N] "b_ptrs" = some (bPtrsAt k.toNat) ∧
        st.regs .int [BLOCK_SIZE_M] "offs_m" = some offsMTile ∧
        st.regs .int [BLOCK_SIZE_N] "offs_n" = some offsNTile ∧
        st.regs .int [BLOCK_SIZE_K] "offs_k" = some offsKTile ∧
        st.regs .int [] "chunk_size_limit" = some (Tile.scalar cslim) ∧
        st.regs .int [] "K" = some (Tile.scalar (K : Int)) ∧
        st.regs .int [] "stride_ak" = some (Tile.scalar (stride_ak : Int)) ∧
        st.regs .int [] "stride_bk" = some (Tile.scalar (stride_bk : Int)) ∧
        st.regs .int [] "pid_b" = some (Tile.scalar (pb : Int)) ∧
        st.regs .int [] "pid_c" = some (Tile.scalar (pc : Int)) ∧
        st.regs .int [] "pid_h" = some (Tile.scalar (ph : Int)) ∧
        st.regs .int [] "pid_m" = some (Tile.scalar (pm : Int)) ∧
        st.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)) ∧
        st.regs .int [] "seqlen" = some (Tile.scalar (seqlen : Int)) ∧
        st.regs .int [] "chunk_size" = some (Tile.scalar (chunk_size : Int)) ∧
        st.regs .int [] "stride_out_batch" = some (Tile.scalar (stride_out_batch : Int)) ∧
        st.regs .int [] "stride_out_chunk" = some (Tile.scalar (stride_out_chunk : Int)) ∧
        st.regs .int [] "stride_out_head" = some (Tile.scalar (stride_out_head : Int)) ∧
        st.regs .int [] "stride_outm" = some (Tile.scalar (stride_outm : Int)) ∧
        st.regs .int [] "stride_outn" = some (Tile.scalar (stride_outn : Int)) ∧
        st.regs .int [] "stride_seq_idx_seqlen" = some (Tile.scalar (stride_seq_idx_seqlen : Int)) ∧
        (HAS_SEQ_IDX = Bool.true → st.regs .ptr [] "seq_idx_ptr" = some (Tile.scalar (Region.cast seq_idx_ptr, seq0)))
      refine ExecStruct.cons (ExecStruct.forRangeInt_one (W := W) (A := fun _ => R) (Inv := Inv)
        (a := (0 : Int)) (b := (nK : Int)) (Int.natCast_nonneg nK) ?_ ?_ ?_ ?_ ?_) ?_
      · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
      · exact OpStruct.of_memFree (by simp [opMemFree]) (by
          try dsimp only [Op.tritonDiv]
          rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar ((K : Int) + ((BLOCK_SIZE_K : Int) - 1)))
            (Tile.scalar (BLOCK_SIZE_K : Int))
            (by simp [hK1, hBK1, Tile.bop, NumericDType.add, NumericDType.sub])
            (by simp)]
          simp [Tile.bop, int_cdiv_nat K BLOCK_SIZE_K hBK, nK])
      · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
      · refine ⟨le_refl _, by simp, by simp, by simp, by simp, by simp, by simp, by simp,
          by simp [hK1], by simp [hSAK1], by simp [hSBK1], by simp [hPB1], by simp [hPC1],
          by simp [hPH1], by simp [hPM1], by simp [hPN1], by simp [hSL1], by simp [hCS1],
          by simp [hSOB1], by simp [hSOC1], by simp [hSOH1], by simp [hSOM1], by simp [hSON1],
          by simp [hSIS1], fun h => by simp [hSeq1 h]⟩
      · intro k hk0 _ stI hInv
        rcases hInv with ⟨_, hAccI, hApI, hBpI, hOmI, hOnI, hOkI, hCslI, hKI, hSakI, hSbkI,
          hPbI, hPcI, hPhI, hPmI, hPnI, hSlI, hCsI, hSobI, hSocI, hSohI, hSomI, hSonI, hSisI, hSeqI⟩
        let st0 := stI.setReg "k" .int [] (Tile.scalar k)
        have hkn : (k.toNat : Int) = k := Int.toNat_of_nonneg hk0
        let dotDT : TileDType := match dot_dtype with
          | .real => .real | .fp32 => .real | .fp16 => .fp16 | .bf16 => .bf16 | .f8e4 => .f8e4 | .f8e5 => .f8e5
        cases a_dtype <;> cases b_dtype <;> cases dot_dtype <;> (
        dsimp only [extractBmmInnerLoop, getBmmInner, BmmChunkFwd.originalKernel, ComputeKernel.toAlgKernel, BmmChunkFwd.signature]
        have hkMul : ((k.toNat * BLOCK_SIZE_K : Nat) : Int) = k * (BLOCK_SIZE_K : Int) := by
          rw [Int.natCast_mul, hkn]
        -- a = tl.load(a_ptrs, mask=..., other=0.0).to(dot_dtype)
        refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ va => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := aPtrsAt k.toNat)
            (masks := ⟨fun i : TileIndex [BLOCK_SIZE_M, BLOCK_SIZE_K] =>
              decide (Int.ofNat (pm * BLOCK_SIZE_M + i.1.val) < cslim) &&
              decide (Int.ofNat i.2.1.val < (K : Int) - k * (BLOCK_SIZE_K : Int))⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hApI]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              simp [st0, hOmI, hOkI, hCslI, hKI, Tile.bop, Tile.cop, Tile.expandDim,
                NumericDType.sub, NumericDType.mul, ComparableDType.lt, offsMTile, offsKTile]))
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast] at hi
              left; left
              refine ⟨hActive, rfl, i.1.val, k.toNat * BLOCK_SIZE_K + i.2.1.val, i.1.isLt, ?_, ?_, ?_, rfl⟩
              · have h2 := hi.2; rw [← hkMul] at h2; omega
              · have h1 := lt_of_lt_of_le hi.1 (min_le_left _ _); exact Nat.cast_lt.mp h1
              · have h1 := lt_of_lt_of_le hi.1 (min_le_right _ _)
                have hlt : ((pc * chunk_size + (pm * BLOCK_SIZE_M + i.1.val) : Nat) : Int) < (seqlen : Int) := by
                  push_cast at h1 ⊢; omega
                exact Int.ofNat_lt.mp (by simpa using hlt))
        -- b = tl.load(b_ptrs, mask=..., other=0.0).to(dot_dtype)
        refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vb => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := bPtrsAt k.toNat)
            (masks := ⟨fun i : TileIndex [BLOCK_SIZE_K, BLOCK_SIZE_N] =>
              decide (Int.ofNat i.1.val < (K : Int) - k * (BLOCK_SIZE_K : Int)) &&
              decide (Int.ofNat (pn * BLOCK_SIZE_N + i.2.1.val) < cslim)⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hBpI]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              simp [st0, hOnI, hOkI, hCslI, hKI, Tile.bop, Tile.cop, Tile.expandDim,
                NumericDType.sub, NumericDType.mul, ComparableDType.lt, offsNTile, offsKTile]))
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast] at hi
              left; right
              refine ⟨hActive, rfl, i.2.1.val, k.toNat * BLOCK_SIZE_K + i.1.val, i.2.1.isLt, ?_, ?_, ?_, rfl⟩
              · have h1 := hi.1; rw [← hkMul] at h1; omega
              · have h2 := lt_of_lt_of_le hi.2 (min_le_left _ _); exact Nat.cast_lt.mp h2
              · have h2 := lt_of_lt_of_le hi.2 (min_le_right _ _)
                have hlt : ((pc * chunk_size + (pn * BLOCK_SIZE_N + i.2.1.val) : Nat) : Int) < (seqlen : Int) := by
                  push_cast at h2 ⊢; omega
                exact Int.ofNat_lt.mp (by simpa using hlt))
        -- acc += tl.dot(a, b)
        refine ExecStruct.cons_assign_pureTotal
          (S := [⟨.real, [BLOCK_SIZE_M, BLOCK_SIZE_N], "acc"⟩,
            ⟨dotDT, [BLOCK_SIZE_M, BLOCK_SIZE_K], "a"⟩,
            ⟨dotDT, [BLOCK_SIZE_K, BLOCK_SIZE_N], "b"⟩])
          (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl
            · simpa [st0] using hAccI
            · simp [dotDT]
            · simp [dotDT])
          (by simp [opPureTotal, dotDT, -List.contains_eq_mem]) (fun vacc' => ?_)
        -- a_ptrs += BLOCK_SIZE_K * stride_ak; b_ptrs += BLOCK_SIZE_K * stride_bk
        refine ExecStruct.cons (ExecStruct.assign_op (v := aPtrsAt (k + 1).toNat)
          (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
            simp [st0, hApI, hSakI, Tile.ptrAdd, Tile.bop, NumericDType.mul, aPtrsAt]
            funext i; apply Prod.ext; · rfl
            · change _ + Int.toNat ((BLOCK_SIZE_K : Int) * (stride_ak : Int)) = _
              rw [← Int.natCast_mul, Int.toNat_natCast]
              have hkt : (k + 1).toNat = k.toNat + 1 := by omega
              rw [hkt]; ring))) ?_; rintro _ rfl
        refine (ExecStruct.assign_op (v := bPtrsAt (k + 1).toNat)
          (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
            simp [st0, hBpI, hSbkI, Tile.ptrAdd, Tile.bop, NumericDType.mul, bPtrsAt]
            funext i; apply Prod.ext; · rfl
            · change _ + Int.toNat ((BLOCK_SIZE_K : Int) * (stride_bk : Int)) = _
              rw [← Int.natCast_mul, Int.toNat_natCast]
              have hkt : (k + 1).toNat = k.toNat + 1 := by omega
              rw [hkt]; ring))).weaken (fun _ h => h) ?_
        rintro _ rfl
        exact ⟨by omega, by simp, by simp, by simp, by simp [st0, hOmI], by simp [st0, hOnI],
          by simp [st0, hOkI], by simp [st0, hCslI], by simp [st0, hKI], by simp [st0, hSakI],
          by simp [st0, hSbkI], by simp [st0, hPbI], by simp [st0, hPcI], by simp [st0, hPhI],
          by simp [st0, hPmI], by simp [st0, hPnI], by simp [st0, hSlI], by simp [st0, hCsI],
          by simp [st0, hSobI], by simp [st0, hSocI], by simp [st0, hSohI], by simp [st0, hSomI],
          by simp [st0, hSonI], by simp [st0, hSisI], fun h => by simp [st0, hSeqI h]⟩)
      · rintro stL ⟨_, hAccL, _, _, _, _, _, _, _, _, _, hPbL, hPcL, hPhL, hPmL, hPnL,
          hSlL, hCsL, hSobL, hSocL, hSohL, hSomL, hSonL, hSisL, hSeqL⟩
        -- Recompute offs_m, offs_n
        refine ExecStruct.cons (ExecStruct.assign_op (v := offsMTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [hPmL, Tile.bop, NumericDType.mul, NumericDType.add, offsMTile]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := offsNTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [hPnL, Tile.bop, NumericDType.mul, NumericDType.add, offsNTile]))) ?_; rintro _ rfl
        -- Optional HAS_SEQ_IDX mask
        refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R)
          (P := fun st =>
            (st.regs .real [BLOCK_SIZE_M, BLOCK_SIZE_N] "acc").isSome = Bool.true ∧
            st.regs .int [BLOCK_SIZE_M] "offs_m" = some offsMTile ∧
            st.regs .int [BLOCK_SIZE_N] "offs_n" = some offsNTile ∧
            st.regs .int [] "pid_b" = some (Tile.scalar (pb : Int)) ∧
            st.regs .int [] "pid_c" = some (Tile.scalar (pc : Int)) ∧
            st.regs .int [] "pid_h" = some (Tile.scalar (ph : Int)) ∧
            st.regs .int [] "chunk_size" = some (Tile.scalar (chunk_size : Int)) ∧
            st.regs .int [] "stride_out_batch" = some (Tile.scalar (stride_out_batch : Int)) ∧
            st.regs .int [] "stride_out_chunk" = some (Tile.scalar (stride_out_chunk : Int)) ∧
            st.regs .int [] "stride_out_head" = some (Tile.scalar (stride_out_head : Int)) ∧
            st.regs .int [] "stride_outm" = some (Tile.scalar (stride_outm : Int)) ∧
            st.regs .int [] "stride_outn" = some (Tile.scalar (stride_outn : Int)))
          (b := HAS_SEQ_IDX) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
        · cases hseq : HAS_SEQ_IDX with
          | «false» =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            exact ⟨⟨by simp [hAccL], by simp, by simp, by simp [hPbL], by simp [hPcL], by simp [hPhL],
              by simp [hCsL], by simp [hSobL], by simp [hSocL], by simp [hSohL], by simp [hSomL], by simp [hSonL]⟩,
              fun _ h => h⟩
          | «true» =>
            simp only [↓reduceIte]
            refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar cslim) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
              simp [hCsL, hSlL, hPcL]; apply Tile.ext; intro _
              simp [Tile.select, Tile.cop, Tile.bop, NumericDType.sub, NumericDType.mul, ComparableDType.lt,
                TileCarrier, cslim, min_def, decide_eq_true_eq]
              split_ifs <;> omega))) ?_; rintro _ rfl
            let seqMPtrs : Tile .ptr [BLOCK_SIZE_M] :=
              ⟨fun i => (Region.cast seq_idx_ptr, seq0 + (pm * BLOCK_SIZE_M + i.1.val) * stride_seq_idx_seqlen)⟩
            let seqNPtrs : Tile .ptr [BLOCK_SIZE_N] :=
              ⟨fun i => (Region.cast seq_idx_ptr, seq0 + (pn * BLOCK_SIZE_N + i.1.val) * stride_seq_idx_seqlen)⟩
            refine ExecStruct.cons_assign_op_ex ?_ (fun vsm => ?_)
            · exact OpStruct.load_ptr_maskOther_pure (ptrs := seqMPtrs)
                (masks := ⟨fun i => decide (Int.ofNat (pm * BLOCK_SIZE_M + i.1.val) < cslim)⟩)
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  simp [hSeqL hseq, hSisL, Tile.ptrAdd, Tile.bop, NumericDType.mul, offsMTile, seqMPtrs]
                  funext i; apply Prod.ext; · rfl
                  · change seq0 + Int.toNat (((pm * BLOCK_SIZE_M + i.1.val : Nat) : Int) * (stride_seq_idx_seqlen : Int)) = _
                    rw [← Int.natCast_mul, Int.toNat_natCast]))
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  simp [Tile.cop, ComparableDType.lt, offsMTile]))
                (by simp [opPureTotal])
                (fun i hi => by
                  simp only [decide_eq_true_eq, Int.ofNat_eq_natCast] at hi
                  right; refine ⟨hActive, hseq, rfl, Or.inl ⟨i.1.val, i.1.isLt, ?_, ?_, rfl⟩⟩
                  · exact Nat.cast_lt.mp (lt_of_lt_of_le hi (min_le_left _ _))
                  · have h1 := lt_of_lt_of_le hi (min_le_right _ _)
                    have hlt : ((pc * chunk_size + (pm * BLOCK_SIZE_M + i.1.val) : Nat) : Int) < (seqlen : Int) := by
                      push_cast at h1 ⊢; omega
                    exact Int.ofNat_lt.mp (by simpa using hlt))
            refine ExecStruct.cons_assign_op_ex ?_ (fun vsn => ?_)
            · exact OpStruct.load_ptr_maskOther_pure (ptrs := seqNPtrs)
                (masks := ⟨fun i => decide (Int.ofNat (pn * BLOCK_SIZE_N + i.1.val) < cslim)⟩)
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  simp [hSeqL hseq, hSisL, Tile.ptrAdd, Tile.bop, NumericDType.mul, offsNTile, seqNPtrs]
                  funext i; apply Prod.ext; · rfl
                  · change seq0 + Int.toNat (((pn * BLOCK_SIZE_N + i.1.val : Nat) : Int) * (stride_seq_idx_seqlen : Int)) = _
                    rw [← Int.natCast_mul, Int.toNat_natCast]))
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  simp [Tile.cop, ComparableDType.lt, offsNTile]))
                (by simp [opPureTotal])
                (fun i hi => by
                  simp only [decide_eq_true_eq, Int.ofNat_eq_natCast] at hi
                  right; refine ⟨hActive, hseq, rfl, Or.inr ⟨i.1.val, i.1.isLt, ?_, ?_, rfl⟩⟩
                  · exact Nat.cast_lt.mp (lt_of_lt_of_le hi (min_le_left _ _))
                  · have h1 := lt_of_lt_of_le hi (min_le_right _ _)
                    have hlt : ((pc * chunk_size + (pn * BLOCK_SIZE_N + i.1.val) : Nat) : Int) < (seqlen : Int) := by
                      push_cast at h1 ⊢; omega
                    exact Int.ofNat_lt.mp (by simpa using hlt))
            refine (ExecStruct.assign_pureTotal (W := W) (A := R)
              (S := [⟨.int, [BLOCK_SIZE_M], "seq_idx_m"⟩, ⟨.int, [BLOCK_SIZE_N], "seq_idx_n"⟩,
                ⟨.real, [BLOCK_SIZE_M, BLOCK_SIZE_N], "acc"⟩])
              (fun rk hrk => by
                simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
                rcases hrk with rfl | rfl | rfl
                · simp
                · simp
                · simp [hAccL])
              (by simp [opPureTotal])).weaken (fun _ h => h) ?_
            rintro _ ⟨_, rfl⟩
            exact ⟨by simp, by simp, by simp, by simp [hPbL], by simp [hPcL], by simp [hPhL],
              by simp [hCsL], by simp [hSobL], by simp [hSocL], by simp [hSohL], by simp [hSomL], by simp [hSonL]⟩
        · rintro stS ⟨hAccS, hOmS, hOnS, hPbS, hPcS, hPhS, hCsS, hSobS, hSocS, hSohS, hSomS, hSonS⟩
          -- out = acc.to(out_ptr.dtype.element_ty)
          refine ExecStruct.cons_assign_pureTotal
            (S := [⟨.real, [BLOCK_SIZE_M, BLOCK_SIZE_N], "acc"⟩])
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hAccS)
            (by simp [opPureTotal]) (fun vout => ?_)
          let out0 : Nat := pb * stride_out_batch + pc * stride_out_chunk + ph * stride_out_head
          let outPtrs : Tile .ptr [BLOCK_SIZE_M, BLOCK_SIZE_N] :=
            ⟨fun i => (out_ptr, out0 + (stride_outm * (pm * BLOCK_SIZE_M + i.1.val) + (pn * BLOCK_SIZE_N + i.2.1.val) * stride_outn))⟩
          -- out_ptr += ...; out_ptrs = ...
          refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (out_ptr, out0))
            (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
              simp [hPbS, hPcS, hPhS, hSobS, hSocS, hSohS, Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, out0]
              apply congrArg Tile.scalar; apply Prod.ext; · rfl
              · change Int.toNat ((pb : Int) * (stride_out_batch : Int) + (pc : Int) * (stride_out_chunk : Int) +
                  (ph : Int) * (stride_out_head : Int)) = _
                rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
                  ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
          refine ExecStruct.cons (ExecStruct.assign_op (v := outPtrs)
            (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
              simp [hOmS, hOnS, hSomS, hSonS, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.add, NumericDType.mul,
                offsMTile, offsNTile, outPtrs]
              funext i; apply Prod.ext; · rfl
              · change out0 + Int.toNat ((stride_outm : Int) * ((pm * BLOCK_SIZE_M + i.1.val : Nat) : Int) +
                  ((pn * BLOCK_SIZE_N + i.2.1.val : Nat) : Int) * (stride_outn : Int)) = _
                rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
          -- tl.store(out_ptrs, out, mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size))
          refine (ExecStruct.store_ptr_mask (W := W) (A₀ := R) (A₁ := AFinal)
            (ptrs := outPtrs) (v := vout)
            (masks := ⟨fun i : TileIndex [BLOCK_SIZE_M, BLOCK_SIZE_N] =>
              decide (Int.ofNat (pm * BLOCK_SIZE_M + i.1.val) < (chunk_size : Int)) &&
              decide (Int.ofNat (pn * BLOCK_SIZE_N + i.2.1.val) < (chunk_size : Int))⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              simp [hOmS, hOnS, hCsS, Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, offsMTile, offsNTile]))
            (fun i hi => by
              simp only [Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast, Nat.cast_lt] at hi
              exact ⟨hActive, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, rfl⟩)
            (fun reg o hA => by
              rcases hA with hR | ⟨_, hr, r, c, hrB, hcB, hrm, hcn, ho⟩
              · exact Or.inl hR
              · refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ho.symm⟩
                simp only [Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast, Nat.cast_lt]; exact ⟨hrm, hcn⟩)).weaken
            (fun _ h => h) (fun _ _ => trivial)

/-- Per-kernel in-bounds write theorem for `bmm_chunk_fwd.originalKernel`. -/
theorem bmmChunkFwd_original_foot_inBounds (out_ptr : RegionName)
    (chunk_size ngroups stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      BLOCK_SIZE_M BLOCK_SIZE_N n_mn batch nchunks n_ch : Nat)
    (IS_CAUSAL : Bool)
    (hNg : 0 < ngroups) (hNch : n_ch ≤ nchunks * ngroups)
    (hOutN : 0 < stride_outn) (hOutM : chunk_size * stride_outn ≤ stride_outm)
    (hOutHead : ngroups = 1 ∨ (chunk_size * stride_outm ≤ stride_out_head ∧ ngroups * stride_out_head ≤ stride_out_chunk))
    (hOutChunk : chunk_size * stride_outm ≤ stride_out_chunk)
    (hOutBatch : nchunks * stride_out_chunk ≤ stride_out_batch)
    (idx : GridIndex ⟨[n_mn, batch, n_ch]⟩) (a : RegionName × Nat)
    (hOwn : bmmChunkFwdOwn out_ptr chunk_size ngroups
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = out_ptr ∧ a.2 < batch * stride_out_batch := by
  rcases hOwn with ⟨_, hr, r, c, _, _, hrm, hcn, ho⟩
  set num_pid_n := (chunk_size + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
  set pm := idx.toPids 0 / num_pid_n; set pn := idx.toPids 0 % num_pid_n
  set pc := idx.toPids 2 / ngroups; set ph := idx.toPids 2 % ngroups
  have hpc : pc < nchunks := Nat.div_lt_of_lt_mul (by
    have := grid3_pid2_lt idx; exact Nat.lt_of_lt_of_le this (by rw [Nat.mul_comm]; exact hNch))
  have hph : ph < ngroups := Nat.mod_lt _ hNg
  have hcnLt : (pn * BLOCK_SIZE_N + c) * stride_outn < stride_outm :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcn hOutN) hOutM
  have hmn : stride_outm * (pm * BLOCK_SIZE_M + r) + (pn * BLOCK_SIZE_N + c) * stride_outn < chunk_size * stride_outm := by
    have h2 := linear2_lt hrm hcnLt
    linarith [mul_comm stride_outm (pm * BLOCK_SIZE_M + r)]
  refine ⟨hr, ?_⟩
  rcases hOutHead with hNg1 | ⟨hHeadM, hChunkH⟩
  · have hphz : ph = 0 := by omega
    have hrem : pc * stride_out_chunk + (stride_outm * (pm * BLOCK_SIZE_M + r) + (pn * BLOCK_SIZE_N + c) * stride_outn) < stride_out_batch :=
      Nat.lt_of_lt_of_le (linear2_lt hpc (Nat.lt_of_lt_of_le hmn hOutChunk)) hOutBatch
    have h1 := linear2_lt (grid3_pid1_lt idx) hrem
    rw [ho, hphz]; omega
  · have hh : ph * stride_out_head + (stride_outm * (pm * BLOCK_SIZE_M + r) + (pn * BLOCK_SIZE_N + c) * stride_outn) < stride_out_chunk :=
      Nat.lt_of_lt_of_le (linear2_lt hph (Nat.lt_of_lt_of_le hmn hHeadM)) hChunkH
    have hrem : pc * stride_out_chunk + (ph * stride_out_head + (stride_outm * (pm * BLOCK_SIZE_M + r) + (pn * BLOCK_SIZE_N + c) * stride_outn)) < stride_out_batch :=
      Nat.lt_of_lt_of_le (linear2_lt hpc hh) hOutBatch
    have h1 := linear2_lt (grid3_pid1_lt idx) hrem
    rw [ho]; omega

/-- Structural opaque-FP theorem for `bmm_chunk_fwd` (`BmmChunkFwd.originalKernel`).

Host invariants from `bench/tritonbench_g/bmm_chunk_fwd/bmm_chunk_fwd.py:144-185`:
- `grid = (cdiv(chunk_size, BLOCK_SIZE_M) * cdiv(chunk_size, BLOCK_SIZE_N), batch, nchunks * ngroups)` (lines 176-179).
- Rank-3 inputs (`has_groups = False`, lines 148-150) set `ngroups = 1` and `stride_out_head = 0`;
  rank-4 inputs (`has_groups = True`, lines 151-153, 181-183) allocate `(batch, nchunks, ngroups, chunk_size, chunk_size)`.
  The disjunction `hOutHead` covers both rank-3 (`ngroups = 1`) and rank-4 (`chunk_size * stride_outm ≤ stride_out_head ∧ ngroups * stride_out_head ≤ stride_out_chunk`) layouts.
- Region-model note: `a_ptr`, `b_ptr`, `seq_idx_ptr`, and `out_ptr` are modeled as named regions;
  disjointness of cross-program writes requires no region-aliasing assumption because `originalKernel` writes only to `out_ptr`. -/
theorem bmmChunkFwd_original_structural
    (a_dtype b_dtype : Storage) (out_dtype dot_dtype : FloatDType) (a_ptr b_ptr out_ptr : RegionName)
    (seq_idx_ptr : Region .int)
    (seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
      stride_b_batch stride_b_seqlen stride_b_head stride_bk
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      stride_seq_idx_batch stride_seq_idx_seqlen
      BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K n_mn batch nchunks n_ch : Nat)
    (IS_CAUSAL HAS_SEQ_IDX : Bool)
    (hChunk : 0 < chunk_size) (hNg : 0 < ngroups)
    (hBN : 0 < BLOCK_SIZE_N) (hBK : 0 < BLOCK_SIZE_K)
    (hNch : n_ch ≤ nchunks * ngroups)
    (hOutN : 0 < stride_outn)
    (hOutM : chunk_size * stride_outn ≤ stride_outm)
    (hOutHead : ngroups = 1 ∨ (chunk_size * stride_outm ≤ stride_out_head ∧ ngroups * stride_out_head ≤ stride_out_chunk))
    (hOutChunk : chunk_size * stride_outm ≤ stride_out_chunk)
    (hOutBatch : nchunks * stride_out_chunk ≤ stride_out_batch)
    (s : BlockState) :
    GridStructural
      (BmmChunkFwd.originalKernel a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
        seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX).toAlgKernel
      ⟨[n_mn, batch, n_ch]⟩
      (fun idx => bmmChunkFwdOwn out_ptr chunk_size ngroups
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => bmmChunkFwdReadDom a_ptr b_ptr seq_idx_ptr seqlen chunk_size K ngroups
        stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL HAS_SEQ_IDX (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[n_mn, batch, n_ch]⟩) (a : RegionName × Nat), bmmChunkFwdOwn out_ptr chunk_size ngroups
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        BLOCK_SIZE_M BLOCK_SIZE_N IS_CAUSAL (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = out_ptr ∧ a.2 < batch * stride_out_batch) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => bmmChunkFwd_original_foot_inBounds out_ptr chunk_size ngroups
      stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
      BLOCK_SIZE_M BLOCK_SIZE_N n_mn batch nchunks n_ch IS_CAUSAL
      hNg hNch hOutN hOutM hOutHead hOutChunk hOutBatch idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      bmmChunkFwd_original_program a_dtype b_dtype out_dtype dot_dtype a_ptr b_ptr out_ptr seq_idx_ptr
        seqlen chunk_size K ngroups stride_a_batch stride_a_seqlen stride_a_head stride_ak
        stride_b_batch stride_b_seqlen stride_b_head stride_bk
        stride_out_batch stride_out_chunk stride_out_head stride_outm stride_outn
        stride_seq_idx_batch stride_seq_idx_seqlen
        BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K IS_CAUSAL HAS_SEQ_IDX
        hChunk hNg hBN hBK (st.withGridIndex idx)
  · rcases h₁ with ⟨_, _, r₁, c₁, hrB₁, hcB₁, hrm₁, hcn₁, ho₁⟩
    rcases h₂ with ⟨_, _, r₂, c₂, hrB₂, hcB₂, hrm₂, hcn₂, ho₂⟩
    set num_pid_n := (chunk_size + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N
    set pm₁ := i₁.toPids 0 / num_pid_n; set pn₁ := i₁.toPids 0 % num_pid_n
    set pm₂ := i₂.toPids 0 / num_pid_n; set pn₂ := i₂.toPids 0 % num_pid_n
    set pc₁ := i₁.toPids 2 / ngroups; set ph₁ := i₁.toPids 2 % ngroups
    set pc₂ := i₂.toPids 2 / ngroups; set ph₂ := i₂.toPids 2 % ngroups
    have hpc₁ : pc₁ < nchunks := Nat.div_lt_of_lt_mul (by
      have := grid3_pid2_lt i₁; exact Nat.lt_of_lt_of_le this (by rw [Nat.mul_comm]; exact hNch))
    have hpc₂ : pc₂ < nchunks := Nat.div_lt_of_lt_mul (by
      have := grid3_pid2_lt i₂; exact Nat.lt_of_lt_of_le this (by rw [Nat.mul_comm]; exact hNch))
    have hph₁ : ph₁ < ngroups := Nat.mod_lt _ hNg
    have hph₂ : ph₂ < ngroups := Nat.mod_lt _ hNg
    have hcnLt1 : (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn < stride_outm :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcn₁ hOutN) hOutM
    have hcnLt2 : (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn < stride_outm :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcn₂ hOutN) hOutM
    have hmn₁ : stride_outm * (pm₁ * BLOCK_SIZE_M + r₁) + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn < chunk_size * stride_outm := by
      have h2 := linear2_lt hrm₁ hcnLt1
      linarith [mul_comm stride_outm (pm₁ * BLOCK_SIZE_M + r₁)]
    have hmn₂ : stride_outm * (pm₂ * BLOCK_SIZE_M + r₂) + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn < chunk_size * stride_outm := by
      have h2 := linear2_lt hrm₂ hcnLt2
      linarith [mul_comm stride_outm (pm₂ * BLOCK_SIZE_M + r₂)]
    have hEq := ho₁.symm.trans ho₂
    rcases hOutHead with hNg1 | ⟨hHeadM, hChunkH⟩
    · have hph1z : ph₁ = 0 := by omega
      have hph2z : ph₂ = 0 := by omega
      rw [hph1z, hph2z] at hEq
      have hrem1 : pc₁ * stride_out_chunk + (stride_outm * (pm₁ * BLOCK_SIZE_M + r₁) + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn) < stride_out_batch :=
        Nat.lt_of_lt_of_le (linear2_lt hpc₁ (Nat.lt_of_lt_of_le hmn₁ hOutChunk)) hOutBatch
      have hrem2 : pc₂ * stride_out_chunk + (stride_outm * (pm₂ * BLOCK_SIZE_M + r₂) + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn) < stride_out_batch :=
        Nat.lt_of_lt_of_le (linear2_lt hpc₂ (Nat.lt_of_lt_of_le hmn₂ hOutChunk)) hOutBatch
      have hEq' : i₁.toPids 1 * stride_out_batch + (pc₁ * stride_out_chunk + (stride_outm * (pm₁ * BLOCK_SIZE_M + r₁) + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn)) =
          i₂.toPids 1 * stride_out_batch + (pc₂ * stride_out_chunk + (stride_outm * (pm₂ * BLOCK_SIZE_M + r₂) + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn)) := by omega
      have ⟨hbEq, hEqC⟩ := stride2_inj hrem1 hrem2 hEq'
      have ⟨hcEq, hEqMN⟩ := stride2_inj (Nat.lt_of_lt_of_le hmn₁ hOutChunk) (Nat.lt_of_lt_of_le hmn₂ hOutChunk) hEqC
      have hEqMN' : (pm₁ * BLOCK_SIZE_M + r₁) * stride_outm + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn =
          (pm₂ * BLOCK_SIZE_M + r₂) * stride_outm + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn := by
        linarith [mul_comm stride_outm (pm₁ * BLOCK_SIZE_M + r₁), mul_comm stride_outm (pm₂ * BLOCK_SIZE_M + r₂)]
      have ⟨hmEq, hnMulEq⟩ := stride2_inj hcnLt1 hcnLt2 hEqMN'
      have hnEq : pn₁ * BLOCK_SIZE_N + c₁ = pn₂ * BLOCK_SIZE_N + c₂ :=
        Nat.eq_of_mul_eq_mul_right hOutN hnMulEq
      have ⟨hpmEq, _⟩ := stride2_inj hrB₁ hrB₂ hmEq
      have ⟨hpnEq, _⟩ := stride2_inj hcB₁ hcB₂ hnEq
      exact hne (grid3_ext (divmod_ext hpmEq hpnEq) hbEq (divmod_ext hcEq (hph1z.trans hph2z.symm)))
    · have hh1 : ph₁ * stride_out_head + (stride_outm * (pm₁ * BLOCK_SIZE_M + r₁) + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn) < stride_out_chunk :=
        Nat.lt_of_lt_of_le (linear2_lt hph₁ (Nat.lt_of_lt_of_le hmn₁ hHeadM)) hChunkH
      have hh2 : ph₂ * stride_out_head + (stride_outm * (pm₂ * BLOCK_SIZE_M + r₂) + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn) < stride_out_chunk :=
        Nat.lt_of_lt_of_le (linear2_lt hph₂ (Nat.lt_of_lt_of_le hmn₂ hHeadM)) hChunkH
      have hrem1 : pc₁ * stride_out_chunk + (ph₁ * stride_out_head + (stride_outm * (pm₁ * BLOCK_SIZE_M + r₁) + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn)) < stride_out_batch :=
        Nat.lt_of_lt_of_le (linear2_lt hpc₁ hh1) hOutBatch
      have hrem2 : pc₂ * stride_out_chunk + (ph₂ * stride_out_head + (stride_outm * (pm₂ * BLOCK_SIZE_M + r₂) + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn)) < stride_out_batch :=
        Nat.lt_of_lt_of_le (linear2_lt hpc₂ hh2) hOutBatch
      have hEq' : i₁.toPids 1 * stride_out_batch + (pc₁ * stride_out_chunk + (ph₁ * stride_out_head + (stride_outm * (pm₁ * BLOCK_SIZE_M + r₁) + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn))) =
          i₂.toPids 1 * stride_out_batch + (pc₂ * stride_out_chunk + (ph₂ * stride_out_head + (stride_outm * (pm₂ * BLOCK_SIZE_M + r₂) + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn))) := by omega
      have ⟨hbEq, hEqC⟩ := stride2_inj hrem1 hrem2 hEq'
      have ⟨hcEq, hEqH⟩ := stride2_inj hh1 hh2 hEqC
      have ⟨hhEq, hEqMN⟩ := stride2_inj (Nat.lt_of_lt_of_le hmn₁ hHeadM) (Nat.lt_of_lt_of_le hmn₂ hHeadM) hEqH
      have hEqMN' : (pm₁ * BLOCK_SIZE_M + r₁) * stride_outm + (pn₁ * BLOCK_SIZE_N + c₁) * stride_outn =
          (pm₂ * BLOCK_SIZE_M + r₂) * stride_outm + (pn₂ * BLOCK_SIZE_N + c₂) * stride_outn := by
        linarith [mul_comm stride_outm (pm₁ * BLOCK_SIZE_M + r₁), mul_comm stride_outm (pm₂ * BLOCK_SIZE_M + r₂)]
      have ⟨hmEq, hnMulEq⟩ := stride2_inj hcnLt1 hcnLt2 hEqMN'
      have hnEq : pn₁ * BLOCK_SIZE_N + c₁ = pn₂ * BLOCK_SIZE_N + c₂ :=
        Nat.eq_of_mul_eq_mul_right hOutN hnMulEq
      have ⟨hpmEq, _⟩ := stride2_inj hrB₁ hrB₂ hmEq
      have ⟨hpnEq, _⟩ := stride2_inj hcB₁ hcB₂ hnEq
      exact hne (grid3_ext (divmod_ext hpmEq hpnEq) hbEq (divmod_ext hcEq hhEq))

/-- Owned output cells of 3D program `(pid, batch_id, chunk_head)` in `bmm_chunk_fwd.clearUpperKernel`. -/
def bmmChunkClearUpperOwn (Out : RegionName) (chunk_size chunk_heads BLOCK_M BLOCK_N : Nat)
    (pid batch_id chunk_head : Nat) : WriteFootprint :=
  let tiles_n := (chunk_size + BLOCK_N - 1) / BLOCK_N
  let pm := pid / tiles_n
  let pn := pid % tiles_n
  fun a =>
    a.1 = Out ∧
    ∃ r c : Nat, r < BLOCK_M ∧ c < BLOCK_N ∧
      pm * BLOCK_M + r < chunk_size ∧
      pn * BLOCK_N + c < chunk_size ∧
      pm * BLOCK_M + r < pn * BLOCK_N + c ∧
      a.2 = (batch_id * chunk_heads + chunk_head) * chunk_size * chunk_size +
        (pm * BLOCK_M + r) * chunk_size + (pn * BLOCK_N + c)

theorem bmmChunkFwd_clearUpper_toAlgorithm (out_dtype : FloatDType) (Out : RegionName)
    (chunk_size chunk_heads BLOCK_M BLOCK_N : Nat) :
    (BmmChunkFwd.clearUpperKernel out_dtype Out chunk_size chunk_heads BLOCK_M BLOCK_N).toAlgorithm? =
    Except.ok (BmmChunkFwd.clearUpperKernel out_dtype Out chunk_size chunk_heads BLOCK_M BLOCK_N).toAlgKernel := by
  rfl

private theorem bmmChunkFwd_clearUpper_program (out_dtype : FloatDType) (Out : RegionName)
    (chunk_size chunk_heads BLOCK_M BLOCK_N : Nat)
    (hChunk : 0 < chunk_size) (hBN : 0 < BLOCK_N)
    (s : BlockState) :
    ProgramStructural
      (BmmChunkFwd.clearUpperKernel out_dtype Out chunk_size chunk_heads BLOCK_M BLOCK_N).toAlgKernel
      (bmmChunkClearUpperOwn Out chunk_size chunk_heads BLOCK_M BLOCK_N (s.pids 0) (s.pids 1) (s.pids 2))
      fpEmpty s := by
  have hTilesPos : 0 < (chunk_size + BLOCK_N - 1) / BLOCK_N := cdiv_pos hChunk hBN
  let pid := s.pids 0
  let bid := s.pids 1
  let ch := s.pids 2
  let tiles_n := (chunk_size + BLOCK_N - 1) / BLOCK_N
  let pm := pid / tiles_n
  let pn := pid % tiles_n
  let W := bmmChunkClearUpperOwn Out chunk_size chunk_heads BLOCK_M BLOCK_N pid bid ch
  refine ProgramStructural.ofExecStruct (A₁ := W) (P := fun _ => True) ?_ (fun _ hw => hw)
  change ExecStruct W fpEmpty W
    (BmmChunkFwd.clearUpperKernel out_dtype Out chunk_size chunk_heads BLOCK_M BLOCK_N).toAlgKernel.body
    s (fun _ => True)
  dsimp only [BmmChunkFwd.clearUpperKernel, ComputeKernel.toAlgKernel, BmmChunkFwd.clearSignature]
  let rowTile : Tile .int [BLOCK_M] := ⟨fun i => Int.ofNat (pm * BLOCK_M + i.1.val)⟩
  let colTile : Tile .int [BLOCK_N] := ⟨fun i => Int.ofNat (pn * BLOCK_N + i.1.val)⟩
  let offTile : Tile .int [BLOCK_M, BLOCK_N] :=
    ⟨fun i => Int.ofNat ((bid * chunk_heads + ch) * chunk_size * chunk_size +
      (pm * BLOCK_M + i.1.val) * chunk_size + (pn * BLOCK_N + i.2.1.val))⟩
  let ptrTile : Tile .ptr [BLOCK_M, BLOCK_N] :=
    ⟨fun i => (Out, (bid * chunk_heads + ch) * chunk_size * chunk_size +
      (pm * BLOCK_M + i.1.val) * chunk_size + (pn * BLOCK_N + i.2.1.val))⟩
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (pid : Int)) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by simp [pid]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (bid : Int)) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by simp [bid]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ch : Int)) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by simp [ch]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (chunk_size : Int)) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (chunk_heads : Int)) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (tiles_n : Int)) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by
    dsimp only [Op.tritonDiv]
    rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar ((chunk_size : Int) + ((BLOCK_N : Int) - 1)))
      (Tile.scalar (BLOCK_N : Int))
      (by simp [Tile.bop, NumericDType.add, NumericDType.sub])
      (by simp)]
    simp [Tile.bop, int_cdiv_nat chunk_size BLOCK_N hBN, tiles_n]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := rowTile) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by
    rw [evalOp_add, evalOp_mul, eval_truncDiv_of_eq _ _ _ _ (Tile.scalar (pid : Int)) (Tile.scalar (tiles_n : Int))
      (by simp) (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, NumericDType.mul, NumericDType.add, int_tdiv_nat, pm, rowTile]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := colTile) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by
    rw [evalOp_add, evalOp_mul, eval_truncMod_of_eq _ _ _ _ (Tile.scalar (pid : Int)) (Tile.scalar (tiles_n : Int))
      (by simp) (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, NumericDType.mul, NumericDType.add, int_tmod_nat, pn, colTile]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := offTile) (OpStruct.of_memFree (A := fpEmpty) (by simp [opMemFree]) (by
    simp [Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, rowTile, colTile, offTile]))) ?_; rintro _ rfl
  let offsNat : Tile .nat [BLOCK_M, BLOCK_N] :=
    ⟨fun i => (bid * chunk_heads + ch) * chunk_size * chunk_size +
      (pm * BLOCK_M + i.1.val) * chunk_size + (pn * BLOCK_N + i.2.1.val)⟩
  apply ExecStruct.weaken (hA := fun _ h => h) (hPQ := fun _ _ => trivial)
  refine ExecStruct.store_region_mask (W := W) (A₀ := fpEmpty) (A₁ := W)
    (offs := offsNat)
    (masks := ⟨fun i : TileIndex [BLOCK_M, BLOCK_N] =>
      (decide (((pm * BLOCK_M + i.1.val : Nat) : Int) < (chunk_size : Int)) &&
       decide (((pn * BLOCK_N + i.2.1.val : Nat) : Int) < (chunk_size : Int))) &&
      decide (((pm * BLOCK_M + i.1.val : Nat) : Int) < ((pn * BLOCK_N + i.2.1.val : Nat) : Int))⟩)
    (OpStruct.of_memFree (by simp [opMemFree]) (by
      simp [offTile, offsNat, Int.ofNat_eq_natCast]; funext i; norm_cast))
    (OpStruct.of_memFree (by simp [opMemFree]) (by simp [evalOp]; rfl))
    (OpStruct.of_memFree (by simp [opMemFree]) (by
      simp [Tile.bop, Tile.cop, Tile.expandDim, ComparableDType.lt, ComparableDType.gt, rowTile, colTile]))
    (fun i hi => by
      simp only [Bool.and_eq_true, decide_eq_true_eq, Nat.cast_lt] at hi
      exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1.1, hi.1.2, hi.2, rfl⟩)
    (fun reg o hA => by
      rcases hA with ⟨hr, r, c, hrB, hcB, hrm, hcn, hlt, ho⟩
      refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ho.symm⟩
      simp only [Bool.and_eq_true, decide_eq_true_eq, Nat.cast_lt]; exact ⟨⟨hrm, hcn⟩, hlt⟩)

/-- Per-kernel in-bounds write theorem for `bmm_chunk_fwd.clearUpperKernel`. -/
theorem bmmChunkFwd_clearUpper_foot_inBounds (Out : RegionName)
    (chunk_size chunk_heads BLOCK_M BLOCK_N n_mn batch : Nat)
    (idx : GridIndex ⟨[n_mn, batch, chunk_heads]⟩) (a : RegionName × Nat)
    (hOwn : bmmChunkClearUpperOwn Out chunk_size chunk_heads BLOCK_M BLOCK_N
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = Out ∧ a.2 < batch * chunk_heads * (chunk_size * chunk_size) := by
  rcases hOwn with ⟨hr, r, c, _, _, hrm, hcn, _, ho⟩
  have hbc : idx.toPids 1 * chunk_heads + idx.toPids 2 < batch * chunk_heads :=
    linear2_lt (grid3_pid1_lt idx) (grid3_pid2_lt idx)
  have h1 := linear2_lt hbc (linear2_lt hrm hcn)
  refine ⟨hr, ?_⟩
  rw [ho]
  linarith [mul_assoc (idx.toPids 1 * chunk_heads + idx.toPids 2) chunk_size chunk_size]

/-- Structural opaque-FP theorem for `bmm_chunk_fwd.clearUpperKernel` (writes `0.0` to the strict upper
triangle `column > row` and reads zero memory cells, so `readDom = fpEmpty`).
Host launch site: `bench/tritonbench_g/bmm_chunk_fwd/bmm_chunk_fwd.py:186-188` (`out.triu_(1)`). -/
theorem bmmChunkFwd_clearUpper_structural (out_dtype : FloatDType) (Out : RegionName)
    (chunk_size chunk_heads BLOCK_M BLOCK_N n_mn batch : Nat)
    (hChunk : 0 < chunk_size) (hBN : 0 < BLOCK_N)
    (s : BlockState) :
    GridStructural
      (BmmChunkFwd.clearUpperKernel out_dtype Out chunk_size chunk_heads BLOCK_M BLOCK_N).toAlgKernel
      ⟨[n_mn, batch, chunk_heads]⟩
      (fun idx => bmmChunkClearUpperOwn Out chunk_size chunk_heads BLOCK_M BLOCK_N
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun _ => fpEmpty)
      s ∧
    (∀ (idx : GridIndex ⟨[n_mn, batch, chunk_heads]⟩) (a : RegionName × Nat), bmmChunkClearUpperOwn Out chunk_size chunk_heads BLOCK_M BLOCK_N
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = Out ∧ a.2 < batch * chunk_heads * (chunk_size * chunk_size)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => bmmChunkFwd_clearUpper_foot_inBounds Out chunk_size chunk_heads BLOCK_M BLOCK_N
      n_mn batch idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      bmmChunkFwd_clearUpper_program out_dtype Out chunk_size chunk_heads BLOCK_M BLOCK_N
        hChunk hBN (st.withGridIndex idx)
  · rcases h₁ with ⟨_, r₁, c₁, hrB₁, hcB₁, hrm₁, hcn₁, _, ho₁⟩
    rcases h₂ with ⟨_, r₂, c₂, hrB₂, hcB₂, hrm₂, hcn₂, _, ho₂⟩
    set tiles_n := (chunk_size + BLOCK_N - 1) / BLOCK_N
    set pm₁ := i₁.toPids 0 / tiles_n; set pn₁ := i₁.toPids 0 % tiles_n
    set pm₂ := i₂.toPids 0 / tiles_n; set pn₂ := i₂.toPids 0 % tiles_n
    have hrc1 : (pm₁ * BLOCK_M + r₁) * chunk_size + (pn₁ * BLOCK_N + c₁) < chunk_size * chunk_size :=
      linear2_lt hrm₁ hcn₁
    have hrc2 : (pm₂ * BLOCK_M + r₂) * chunk_size + (pn₂ * BLOCK_N + c₂) < chunk_size * chunk_size :=
      linear2_lt hrm₂ hcn₂
    have hEq : (i₁.toPids 1 * chunk_heads + i₁.toPids 2) * (chunk_size * chunk_size) +
        ((pm₁ * BLOCK_M + r₁) * chunk_size + (pn₁ * BLOCK_N + c₁)) =
      (i₂.toPids 1 * chunk_heads + i₂.toPids 2) * (chunk_size * chunk_size) +
        ((pm₂ * BLOCK_M + r₂) * chunk_size + (pn₂ * BLOCK_N + c₂)) := by
      have := ho₁.symm.trans ho₂
      linarith [mul_assoc (i₁.toPids 1 * chunk_heads + i₁.toPids 2) chunk_size chunk_size,
        mul_assoc (i₂.toPids 1 * chunk_heads + i₂.toPids 2) chunk_size chunk_size]
    have ⟨hbcEq, hrcEq⟩ := stride2_inj hrc1 hrc2 hEq
    have ⟨hbEq, hchEq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hbcEq
    have ⟨hrowEq, hcolEq⟩ := stride2_inj hcn₁ hcn₂ hrcEq
    have ⟨hpmEq, _⟩ := stride2_inj hrB₁ hrB₂ hrowEq
    have ⟨hpnEq, _⟩ := stride2_inj hcB₁ hcB₂ hcolEq
    exact hne (grid3_ext (divmod_ext hpmEq hpnEq) hbEq hchEq)

end BmmChunkFwdRow

/-! ## Row 2: `chunk_bwd_dqkg` (`ChunkBwdDqkg.TypedSource.originalKernel`) -/

section ChunkBwdDqkgRow

open VeriTile.Bench.Repairs.ChunkBwdDqkg.TypedSource

/-- Owned output cells of 3D program `(i_k, i_t, i_bh)` in `chunk_bwd_dqkg.originalKernel`
(`dq`, `dk`, and `dg`). -/
def chunkBwdDqkgOwn (dq dk dg : RegionName) (s_k_h s_k_t T K BT BK BH : Nat)
    (i_k i_t i_bh : Nat) : WriteFootprint :=
  let ownDq : WriteFootprint := fun a =>
    a.1 = dq ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + dr) * s_k_t + (i_k * BK + dc)
  let ownDk : WriteFootprint := fun a =>
    a.1 = dk ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + dr) * s_k_t + (i_k * BK + dc)
  let ownDg : WriteFootprint := fun a =>
    a.1 = dg ∧ ∃ dr : Nat, dr < BT ∧ i_t * BT + dr < T ∧
      a.2 = (i_k * BH + i_bh) * T + (i_t * BT + dr)
  fpOr (fpOr ownDq ownDk) ownDg

/-- Tight per-program read footprint for `chunk_bwd_dqkg.originalKernel` across its 7 input regions
(`g`, `v`, `do`, `h`, `dh`, `q`, `k`), organized as a balanced binary `fpOr` tree (depth 3). -/
def chunkBwdDqkgReadDom (q k v h g «do» dh : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK : Nat)
    (i_k i_t i_bh : Nat) : WriteFootprint :=
  let readG : WriteFootprint := fun a =>
    a.1 = g ∧ ((∃ dr : Nat, dr < BT ∧ i_t * BT + dr < T ∧ a.2 = i_bh * T + (i_t * BT + dr)) ∨
      a.2 = i_bh * T + (min (i_t * BT + BT) T - 1))
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ dr cv : Nat, dr < BT ∧ i_t * BT + dr < T ∧ cv < V ∧
      a.2 = i_bh * s_v_h + (i_t * BT + dr) * s_v_t + cv
  let readDo : WriteFootprint := fun a =>
    a.1 = «do» ∧ ∃ dr cv : Nat, dr < BT ∧ i_t * BT + dr < T ∧ cv < V ∧
      a.2 = i_bh * s_v_h + (i_t * BT + dr) * s_v_t + cv
  let readH : WriteFootprint := fun a =>
    a.1 = h ∧ ∃ cv dc : Nat, cv < V ∧ dc < BK ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_h_h + i_t * (K * s_h_t) + cv + (i_k * BK + dc) * s_h_t
  let readDh : WriteFootprint := fun a =>
    a.1 = dh ∧ ∃ cv dc : Nat, cv < V ∧ dc < BK ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_h_h + i_t * (K * s_h_t) + cv + (i_k * BK + dc) * s_h_t
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + dr) * s_k_t + (i_k * BK + dc)
  let readK : WriteFootprint := fun a =>
    a.1 = k ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + dr) * s_k_t + (i_k * BK + dc)
  fpOr (fpOr (fpOr readG readV) (fpOr readDo readH)) (fpOr (fpOr readDh readQ) readK)

theorem chunkBwdDqkg_original_toAlgorithm
    (dtype out_dtype : FloatDType) (hist dhist : Storage) (q k v h g «do» dh dq dk dg : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT : Nat) (scale : ℝ) :
    (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
      s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgorithm? =
    Except.ok (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
      s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel := by
  cases hist <;> cases dhist <;> rfl

private abbrev dqkgStorageDType : ChunkBwdDqkg.TypedSource.Storage → TileDType
  | .fp32 => .real
  | .fp16 => .fp16
  | .bf16 => .bf16

private def extractDqkgForLoop : List Stmt → List Stmt
  | [] => []
  | .forLoop _ _ body :: _ => body
  | _ :: tl => extractDqkgForLoop tl

private def replaceDqkgForLoop (newBody : List Stmt) : List Stmt → List Stmt
  | [] => []
  | .forLoop n cnt _ :: tl => .forLoop n cnt newBody :: tl
  | hd :: tl => hd :: replaceDqkgForLoop newBody tl

private theorem chunkBwdDqkg_body_eq
    (dtype out_dtype : FloatDType) (hist dhist : Storage) (q k v h g «do» dh dq dk dg : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT : Nat) (scale : ℝ) :
    (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
      s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel.body =
    replaceDqkgForLoop
      (extractDqkgForLoop (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
        s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel.body)
      (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype .fp32 .fp32 q k v h g «do» dh dq dk dg
        s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel.body := by
  cases hist <;> cases dhist <;> rfl

set_option maxHeartbeats 8000000 in
private theorem chunkBwdDqkg_original_program
    (dtype out_dtype : FloatDType) (hist dhist : Storage) (q k v h g «do» dh dq dk dg : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT : Nat) (scale : ℝ)
    (hBT : 0 < BT) (_hBV : 0 < BV)
    (s : BlockState) (hitBT : s.pids 1 * BT < T) :
    ProgramStructural
      (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
        s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel
      (chunkBwdDqkgOwn dq dk dg s_k_h s_k_t T K BT BK (s.numPids 2) (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkBwdDqkgReadDom q k v h g «do» dh s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let it := s.pids 1
  have hitBT' : it * BT < T := hitBT
  let ibh := s.pids 2
  let nbh := s.numPids 2
  let W := chunkBwdDqkgOwn dq dk dg s_k_h s_k_t T K BT BK nbh ik it ibh
  let R := chunkBwdDqkgReadDom q k v h g «do» dh s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK ik it ibh
  let ownDq : WriteFootprint := fun a =>
    a.1 = dq ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ it * BT + dr < T ∧ ik * BK + dc < K ∧
      a.2 = ibh * s_k_h + (it * BT + dr) * s_k_t + (ik * BK + dc)
  let ownDk : WriteFootprint := fun a =>
    a.1 = dk ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ it * BT + dr < T ∧ ik * BK + dc < K ∧
      a.2 = ibh * s_k_h + (it * BT + dr) * s_k_t + (ik * BK + dc)
  let A1 : WriteFootprint := fpOr R ownDq
  let A2 : WriteFootprint := fpOr A1 ownDk
  let A3 : WriteFootprint := fpOr R W
  let histDT := dqkgStorageDType hist
  let dhistDT := dqkgStorageDType dhist
  let qkDT := dtype.toTileDType
  let vDT := out_dtype.toTileDType
  refine ProgramStructural.ofExecStruct (A₁ := A3) (P := fun _ => True) ?_ (fun _ hw => Or.inr hw)
  change ExecStruct W R A3
    (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
      s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel.body
    s (fun _ => True)
  rw [chunkBwdDqkg_body_eq]
  dsimp only [ChunkBwdDqkg.TypedSource.originalKernel, ComputeKernel.toAlgKernel,
    ChunkBwdDqkg.TypedSource.callSignature, replaceDqkgForLoop]
  -- Tuple: i_k, i_t, i_bh = pid(0), pid(1), pid(2)
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar nbh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [nbh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [evalOp]; rfl))) ?_; rintro _ rfl
  -- p_g, b_g
  let bpg : BlockPtr := BlockPtr.mk g (ibh * T) [T] [BT] [1] [it * BT]
  refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpg⟩)
    (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, Tile.bop, NumericDType.mul, bpg]))) ?_; rintro _ rfl
  refine ExecStruct.cons_assign_op_ex ?_ (fun vbg => ?_)
  · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpg⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (fun i hi => by
        simp only [TileShape.indexToList, bpg, BlockPtr.inBounds_1d, BlockPtr.address_1d,
          decide_eq_true_eq, Nat.mul_one] at hi ⊢
        left; left; left; exact ⟨rfl, Or.inl ⟨i.1.val, i.1.isLt, hi, rfl⟩⟩)
  -- last_idx = min(i_t * BT + BT, T) - 1; b_g_last = tl.load(g + i_bh * T + last_idx)
  have hMinPos : 1 ≤ min (it * BT + BT) T := by omega
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (min (it * BT + BT) T - 1))
    (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      exact evalOp_natRequire_eq _ _ _ (vc := Tile.scalar (decide (1 ≤ min (it * BT + BT) T))) (by
          simp; apply Tile.ext; intro _
          simp [Tile.cop, Tile.select, Tile.bop, NumericDType.mul, NumericDType.add,
            ComparableDType.lt, ComparableDType.ge, Nat.min_def, decide_eq_true_eq]
          split_ifs <;> simp <;> omega)
        (by simp; apply Tile.ext; intro _
            simp [Tile.select, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add,
              NumericDType.sub, ComparableDType.lt, TileCarrier, Nat.min_def, decide_eq_true_eq]
            split_ifs <;> omega)
        (fun _ => by simp [hMinPos])))) ?_; rintro _ rfl
  refine ExecStruct.cons_assign_op_ex ?_ (fun vbgl => ?_)
  · exact OpStruct.load_region_none (offs := Tile.scalar (ibh * T + (min (it * BT + BT) T - 1)))
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [Tile.bop, NumericDType.mul, NumericDType.add]))
      (fun _ => by left; left; left; exact ⟨rfl, Or.inr rfl⟩)
  -- b_dq, b_dk, b_ds, b_dg_last, b_dg = zeros(...) via pureBlock
  refine ExecStruct.pureBlock (S := [])
    (X := ["i_k", "i_t", "i_bh", "n_bh", "o_i", "b_g", "b_g_last"])
    (l := [_, _, _, _, _]) (fun _ hk => by cases hk)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  -- Loop: for i_v in range(tl.cdiv(V, BV))
  let nV := (V + BV - 1) / BV
  let Inv : Nat → BlockState → Prop := fun _ st =>
    st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧
    st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
    st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
    st.regs .nat [] "n_bh" = some (Tile.scalar nbh) ∧
    (st.regs .nat [BT] "o_i").isSome = Bool.true ∧
    (st.regs .real [BT] "b_g").isSome = Bool.true ∧
    (st.regs .real [] "b_g_last").isSome = Bool.true ∧
    (st.regs .real [BT, BK] "b_dq").isSome = Bool.true ∧
    (st.regs .real [BT, BK] "b_dk").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "b_ds").isSome = Bool.true ∧
    (st.regs .real [1] "b_dg_last").isSome = Bool.true ∧
    (st.regs .real [BT] "b_dg").isSome = Bool.true
  refine ExecStruct.cons (ExecStruct.forLoop (W := W) (A := fun _ => R) (Inv := Inv) (n := nV)
    ?_ ?_) ?_
  · refine ⟨by rw [hP0.2.2.2.2.1 "i_k" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "i_t" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "n_bh" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "o_i" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "b_g" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "b_g_last" (by decide)]; simp,
      hP0.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [BT, BT], "b_ds"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [1], "b_dg_last"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [BT], "b_dg"⟩ (by simp)⟩
  · intro iv _ stI hInv
    rcases hInv with ⟨hIK, hIT, hIBH, hNBH, hOI, hBG, hBGL, hBDQ, hBDK, hBDS, hBDGL, hBDG⟩
    let sti0 := stI.setReg "i_v" .nat [] (Tile.scalar iv)
    let bpv : BlockPtr := BlockPtr.mk v (ibh * s_v_h) [T, V] [BT, BV] [s_v_t, 1] [it * BT, iv * BV]
    let bph : BlockPtr := BlockPtr.mk h (ibh * s_h_h + it * (K * s_h_t)) [V, K] [BV, BK] [1, s_h_t] [iv * BV, ik * BK]
    let bpdo : BlockPtr := BlockPtr.mk «do» (ibh * s_v_h) [T, V] [BT, BV] [s_v_t, 1] [it * BT, iv * BV]
    let bpdh : BlockPtr := BlockPtr.mk dh (ibh * s_h_h + it * (K * s_h_t)) [V, K] [BV, BK] [1, s_h_t] [iv * BV, ik * BK]
    cases hist <;> cases dhist <;> (
    dsimp only [extractDqkgForLoop, ChunkBwdDqkg.TypedSource.originalKernel, ComputeKernel.toAlgKernel,
      ChunkBwdDqkg.TypedSource.callSignature]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpv]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdo⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpdo]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdh⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bpdh]))) ?_; rintro _ rfl
    -- Loads b_v, b_do, b_h, b_dh
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbdo => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdo⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpdo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; right; left; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbh => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; right; right; exact ⟨rfl, iv * BV + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbdh => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdh⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpdh, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          right; left; left; exact ⟨rfl, iv * BV + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    -- 4 pure FP updates via pureBlockOk_sound
    refine (pureBlockOk_sound W R ["i_k", "i_t", "i_bh", "n_bh", "o_i", "b_g", "b_g_last", "b_dg"]
      [_, _, _, _]
      [⟨.real, [1], "b_dg_last"⟩, ⟨.real, [BT, BT], "b_ds"⟩, ⟨.real, [BT, BK], "b_dq"⟩, ⟨.real, [BT, BK], "b_dk"⟩,
       ⟨vDT, [BT, BV], "b_v"⟩, ⟨vDT, [BT, BV], "b_do"⟩, ⟨histDT, [BV, BK], "b_h"⟩, ⟨dhistDT, [BV, BK], "b_dh"⟩] _ _ ?_
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, vDT, histDT, dhistDT, -List.contains_eq_mem]; rfl)).weaken (fun _ h => h) ?_
    · intro rk hrk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · simpa [sti0] using hBDGL
      · simpa [sti0] using hBDS
      · simpa [sti0] using hBDQ
      · simpa [sti0] using hBDK
      · simp [vDT]
      · simp [vDT]
      · simp [histDT]
      · simp [dhistDT]
    · intro stE hPE
      refine ⟨by rw [hPE.2.2.2.2.1 "i_k" (by decide)]; simpa [sti0] using hIK,
        by rw [hPE.2.2.2.2.1 "i_t" (by decide)]; simpa [sti0] using hIT,
        by rw [hPE.2.2.2.2.1 "i_bh" (by decide)]; simpa [sti0] using hIBH,
        by rw [hPE.2.2.2.2.1 "n_bh" (by decide)]; simpa [sti0] using hNBH,
        by rw [hPE.2.2.2.2.1 "o_i" (by decide)]; simpa [sti0] using hOI,
        by rw [hPE.2.2.2.2.1 "b_g" (by decide)]; simpa [sti0] using hBG,
        by rw [hPE.2.2.2.2.1 "b_g_last" (by decide)]; simpa [sti0] using hBGL,
        hPE.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp),
        hPE.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp),
        hPE.2.2.2.2.2 ⟨.real, [BT, BT], "b_ds"⟩ (by simp),
        hPE.2.2.2.2.2 ⟨.real, [1], "b_dg_last"⟩ (by simp),
        by rw [hPE.2.2.2.2.1 "b_dg" (by decide)]; simpa [sti0] using hBDG⟩)
  · rintro stL ⟨hIK, hIT, hIBH, hNBH, hOI, hBG, hBGL, hBDQ, hBDK, hBDS, hBDGL, hBDG⟩
    -- p_q, p_k, b_k, b_q
    let bpq : BlockPtr := BlockPtr.mk q (ibh * s_k_h) [T, K] [BT, BK] [s_k_t, 1] [it * BT, ik * BK]
    let bpk : BlockPtr := BlockPtr.mk k (ibh * s_k_h) [T, K] [BT, BK] [s_k_t, 1] [it * BT, ik * BK]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, bpq]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, bpk]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          right; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          right; left; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
    -- 9 pure FP updates via pureBlock
    refine ExecStruct.pureBlock
      (S := [⟨.real, [1], "b_dg_last"⟩, ⟨.real, [], "b_g_last"⟩, ⟨.real, [BT, BK], "b_dq"⟩,
        ⟨.real, [BT], "b_g"⟩, ⟨.real, [BT, BK], "b_dk"⟩, ⟨qkDT, [BT, BK], "b_k"⟩,
        ⟨qkDT, [BT, BK], "b_q"⟩, ⟨.nat, [BT], "o_i"⟩, ⟨.real, [BT, BT], "b_ds"⟩, ⟨.real, [BT], "b_dg"⟩])
      (X := ["i_k", "i_t", "i_bh", "n_bh", "o_i"])
      (l := [_, _, _, _, _, _, _, _, _])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · simpa using hBDGL
        · simpa using hBGL
        · simpa using hBDQ
        · simpa using hBG
        · simpa using hBDK
        · simp [qkDT]
        · simp [qkDT]
        · simpa using hOI
        · simpa using hBDS
        · simpa using hBDG)
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, qkDT, -List.contains_eq_mem]; rfl) ?_
    intro stA hPA
    -- b_dg = tl.where(o_i < min(BT, T - i_t * BT) - 1, b_dg, b_dg + b_dg_last)
    have hOI_A : (stA.regs .nat [BT] "o_i").isSome = Bool.true := by
      rw [hPA.2.2.2.2.1 "o_i" (by decide)]; simpa using hOI
    have hIT_A : stA.regs .nat [] "i_t" = some (Tile.scalar it) := by
      rw [hPA.2.2.2.2.1 "i_t" (by decide)]; simpa using hIT
    have hBDG_A : (stA.regs .real [BT] "b_dg").isSome = Bool.true :=
      hPA.2.2.2.2.2 ⟨.real, [BT], "b_dg"⟩ (by simp)
    have hBDGL_A : (stA.regs .real [1] "b_dg_last").isSome = Bool.true :=
      hPA.2.2.2.2.2 ⟨.real, [1], "b_dg_last"⟩ (by simp)
    have hBDQ_A : (stA.regs .real [BT, BK] "b_dq").isSome = Bool.true :=
      hPA.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp)
    have hBDK_A : (stA.regs .real [BT, BK] "b_dk").isSome = Bool.true :=
      hPA.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp)
    cases hOIeq : stA.regs .nat [BT] "o_i" with
    | none => simp [hOIeq] at hOI_A
    | some voi =>
      cases hBDGeq : stA.regs .real [BT] "b_dg" with
      | none => simp [hBDGeq] at hBDG_A
      | some vdg =>
        cases hBDGLeq : stA.regs .real [1] "b_dg_last" with
        | none => simp [hBDGLeq] at hBDGL_A
        | some vdgl =>
          have hSubT : evalOp (.natRequire (.ge .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))
              (.sub .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))) stA =
              some (Tile.scalar (T - it * BT)) := by
            exact evalOp_natRequire_eq _ _ stA (vc := Tile.scalar (decide (it * BT ≤ T)))
              (by simp [hIT_A, Tile.cop, Tile.bop, NumericDType.mul, ComparableDType.ge])
              (by simp [hIT_A, Tile.bop, NumericDType.mul, NumericDType.sub])
              (fun _ => by simp; omega)
          have hTailPos : 1 ≤ min BT (T - it * BT) := by omega
          have hTail : evalOp (.natRequire (.ge .nat Broadcast.nil
                (.where (.lt .nat Broadcast.nil (.constNat BT)
                  (.natRequire (.ge .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))
                    (.sub .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))))
                  (.constNat BT)
                  (.natRequire (.ge .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))
                    (.sub .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))))
                (.constNat 1))
              (.sub .nat Broadcast.nil
                (.where (.lt .nat Broadcast.nil (.constNat BT)
                  (.natRequire (.ge .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))
                    (.sub .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))))
                  (.constNat BT)
                  (.natRequire (.ge .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))
                    (.sub .nat Broadcast.nil (.constNat T) (.mul .nat Broadcast.nil (.ref .nat [] "i_t") (.constNat BT)))))
                (.constNat 1))) stA = some (Tile.scalar (min BT (T - it * BT) - 1)) := by
            exact evalOp_natRequire_eq _ _ stA (vc := Tile.scalar (decide (1 ≤ min BT (T - it * BT))))
              (by simp [hSubT]
                  apply Tile.ext; intro _
                  simp [Tile.cop, Tile.select, ComparableDType.lt, ComparableDType.ge, Nat.min_def, decide_eq_true_eq]
                  split_ifs <;> simp <;> omega)
              (by simp [hSubT]
                  apply Tile.ext; intro _
                  simp [Tile.select, Tile.cop, Tile.bop, NumericDType.sub, ComparableDType.lt, TileCarrier, Nat.min_def, decide_eq_true_eq]
                  split_ifs <;> omega)
              (fun _ => by simp [hTailPos])
          refine ExecStruct.cons_assign_op_ex ?_ (fun vdg2 => ?_)
          · dsimp only [ComputeDType.eraseDType]
            refine OpStruct.of_memFree_ex (by simp [opMemFree]) ?_
            rw [evalOp_where_l, evalOp_lt_l, hTail]
            simp [evalOp, hOIeq, hBDGeq, hBDGLeq]
          -- p_dq, p_dk, p_dg
          let bpdq : BlockPtr := BlockPtr.mk dq (ibh * s_k_h) [T, K] [BT, BK] [s_k_t, 1] [it * BT, ik * BK]
          let bpdk : BlockPtr := BlockPtr.mk dk (ibh * s_k_h) [T, K] [BT, BK] [s_k_t, 1] [it * BT, ik * BK]
          let bpdg : BlockPtr := BlockPtr.mk dg ((ik * nbh + ibh) * T) [T] [BT] [1] [it * BT]
          have hIK_A : stA.regs .nat [] "i_k" = some (Tile.scalar ik) := by
            rw [hPA.2.2.2.2.1 "i_k" (by decide)]; simpa using hIK
          have hIBH_A : stA.regs .nat [] "i_bh" = some (Tile.scalar ibh) := by
            rw [hPA.2.2.2.2.1 "i_bh" (by decide)]; simpa using hIBH
          have hNBH_A : stA.regs .nat [] "n_bh" = some (Tile.scalar nbh) := by
            rw [hPA.2.2.2.2.1 "n_bh" (by decide)]; simpa using hNBH
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
            simp [evalOp, hIK_A, hIT_A, hIBH_A, Tile.bop, NumericDType.mul, bpdq]))) ?_; rintro _ rfl
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
            simp [evalOp, hIK_A, hIT_A, hIBH_A, Tile.bop, NumericDType.mul, bpdk]))) ?_; rintro _ rfl
          refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdg⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
            simp [evalOp, hIK_A, hIT_A, hIBH_A, hNBH_A, Tile.bop, NumericDType.mul, NumericDType.add, bpdg]))) ?_; rintro _ rfl
          -- 3 stores growing R -> A1 -> A2 -> A3
          refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := R) (A₁ := A1)
            (S := [⟨.real, [BT, BK], "b_dq"⟩]) (ptrs := ⟨fun _ => bpdq⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hBDQ_A)
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [TileShape.indexToList, bpdq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              left; left; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
            (fun reg o hA => by
              rcases hA with hR | ⟨hr, dr, dc, hdr, hdc, ht, hk, ho⟩
              · exact Or.inl hR
              · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
                · simp [TileShape.indexToList, bpdq, BlockPtr.inBounds_2d_offsets, ht, hk]
                · dsimp only at ho; simp [TileShape.indexToList, bpdq, BlockPtr.address_2d_offsets, ho])) ?_
          rintro sS1 ⟨hrS1, _, _, _⟩
          refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := A1) (A₁ := A2)
            (S := [⟨.real, [BT, BK], "b_dk"⟩]) (ptrs := ⟨fun _ => bpdk⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1]))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [hrS1] using hBDK_A)
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [TileShape.indexToList, bpdk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              left; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
            (fun reg o hA => by
              rcases hA with hA1 | ⟨hr, dr, dc, hdr, hdc, ht, hk, ho⟩
              · exact Or.inl hA1
              · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
                · simp [TileShape.indexToList, bpdk, BlockPtr.inBounds_2d_offsets, ht, hk]
                · dsimp only at ho; simp [TileShape.indexToList, bpdk, BlockPtr.address_2d_offsets, ho])) ?_
          rintro sS2 ⟨hrS2, _, _, _⟩
          refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := A2) (A₁ := A3)
            (S := [⟨.real, [BT], "b_dg"⟩]) (ptrs := ⟨fun _ => bpdg⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS2, hrS1]))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp [hrS2, hrS1])
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [TileShape.indexToList, bpdg, BlockPtr.inBounds_1d, BlockPtr.address_1d,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              right; exact ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩)
            (fun reg o hA => by
              rcases hA with hR | ((hDq | hDk) | ⟨hr, dr, hdr, ht, ho⟩)
              · exact Or.inl (Or.inl (Or.inl hR))
              · exact Or.inl (Or.inl (Or.inr hDq))
              · exact Or.inl (Or.inr hDk)
              · refine Or.inr ⟨(⟨dr, hdr⟩, PUnit.unit), ?_, hr.symm, ?_⟩
                · simp [TileShape.indexToList, bpdg, BlockPtr.inBounds_1d, ht]
                · dsimp only at ho; simp [TileShape.indexToList, bpdg, BlockPtr.address_1d, ho])).weaken
            (fun _ h => h) (fun _ _ => trivial)

/-- Per-kernel in-bounds write theorem for `chunk_bwd_dqkg.originalKernel`. -/
theorem chunkBwdDqkg_original_foot_inBounds (dq dk dg : RegionName)
    (s_k_h s_k_t T K BT BK NT NK BH : Nat)
    (hSkt : K ≤ s_k_t) (hSkh : T * s_k_t ≤ s_k_h)
    (idx : GridIndex ⟨[NK, NT, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkBwdDqkgOwn dq dk dg s_k_h s_k_t T K BT BK BH
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = dq ∧ a.2 < BH * s_k_h) ∨
    (a.1 = dk ∧ a.2 < BH * s_k_h) ∨
    (a.1 = dg ∧ a.2 < NK * BH * T) := by
  rcases hOwn with (⟨hr, dr, dc, _, _, ht, hk, ho⟩ | ⟨hr, dr, dc, _, _, ht, hk, ho⟩) | ⟨hr, dr, _, ht, ho⟩
  · left; refine ⟨hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt ht (Nat.lt_of_lt_of_le hk hSkt)) hSkh)
    rw [ho]; omega
  · right; left; refine ⟨hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt ht (Nat.lt_of_lt_of_le hk hSkt)) hSkh)
    rw [ho]; omega
  · right; right; refine ⟨hr, ?_⟩
    have hkbh := linear2_lt (grid3_pid0_lt idx) (grid3_pid2_lt idx)
    have h1 := linear2_lt hkbh ht
    rw [ho]; omega

/-- Structural opaque-FP theorem for `chunk_bwd_dqkg` (`ChunkBwdDqkg.TypedSource.originalKernel`).

Host invariants from `bench/tritonbench_g/chunk_bwd_dqkg/chunk_bwd_dqkg.py:168-193`:
- `grid = (NK, NT, B * H)` (line 174), with `NK = cdiv(K, BK)`, `NT = cdiv(T, BT)` (`hNT : NT ≤ (T + BT - 1) / BT`
  ensures `i_t * BT < T` so the `.nat` tail subtractions `min(i_t*BT+BT, T) - 1` and `min(BT, T - i_t*BT) - 1` do not underflow).
- Fresh disjoint outputs `dq`, `dk`, `dg` (lines 175-177); `dq` and `dk` share the `(B*H, T, K)` strides
  `(s_k_h, s_k_t, 1)` (`K ≤ s_k_t`, `T * s_k_t ≤ s_k_h`), while `dg` uses `(NK, B*H, T)` contiguous layout
  indexed via `n_bh = tl.num_programs(2)`.
- Region-model note: `dq`, `dk`, `dg` are modeled as pairwise distinct named regions (`hDqDk`, `hDqDg`, `hDkDg`). -/
theorem chunkBwdDqkg_original_structural
    (dtype out_dtype : FloatDType) (hist dhist : Storage) (q k v h g «do» dh dq dk dg : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT NK BH : Nat) (scale : ℝ)
    (hBT : 0 < BT) (hBV : 0 < BV) (hNT : NT ≤ (T + BT - 1) / BT)
    (hSkt : K ≤ s_k_t) (hSkh : T * s_k_t ≤ s_k_h)
    (hDqDk : dq ≠ dk) (hDqDg : dq ≠ dg) (hDkDg : dk ≠ dg)
    (s : BlockState) :
    GridStructural
      (ChunkBwdDqkg.TypedSource.originalKernel dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
        s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale).toAlgKernel
      ⟨[NK, NT, BH]⟩
      (fun idx => chunkBwdDqkgOwn dq dk dg s_k_h s_k_t T K BT BK BH
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkBwdDqkgReadDom q k v h g «do» dh
        s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NT, BH]⟩) (a : RegionName × Nat), chunkBwdDqkgOwn dq dk dg s_k_h s_k_t T K BT BK BH
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = dq ∧ a.2 < BH * s_k_h) ∨
      (a.1 = dk ∧ a.2 < BH * s_k_h) ∨
      (a.1 = dg ∧ a.2 < NK * BH * T)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkBwdDqkg_original_foot_inBounds dq dk dg s_k_h s_k_t T K BT BK NT NK BH
      hSkt hSkh idx a ha⟩
  · have hitBT : idx.toPids 1 * BT < T := by
      have h1 : idx.toPids 1 + 1 ≤ (T + BT - 1) / BT := Nat.le_trans (grid3_pid1_lt idx) hNT
      have h2 : (idx.toPids 1 + 1) * BT ≤ (T + BT - 1) / BT * BT := Nat.mul_le_mul_right BT h1
      have h3 : (T + BT - 1) / BT * BT ≤ T + BT - 1 := Nat.div_mul_le_self _ _
      rw [Nat.add_mul, Nat.one_mul] at h2; omega
    have hProg := chunkBwdDqkg_original_program dtype out_dtype hist dhist q k v h g «do» dh dq dk dg
      s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BK BV NT scale hBT hBV (st.withGridIndex idx)
      (by simpa [BlockState.withGridIndex, BlockState.withPids] using hitBT)
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
      withGridIndex_numPids_3d_2] using hProg
  · rcases h₁ with (⟨hr₁, dr₁, dc₁, hdr₁, hdc₁, ht₁, hk₁, ho₁⟩ | ⟨hr₁, dr₁, dc₁, hdr₁, hdc₁, ht₁, hk₁, ho₁⟩) | ⟨hr₁, dr₁, hdr₁, ht₁, ho₁⟩ <;>
    rcases h₂ with (⟨hr₂, dr₂, dc₂, hdr₂, hdc₂, ht₂, hk₂, ho₂⟩ | ⟨hr₂, dr₂, dc₂, hdr₂, hdc₂, ht₂, hk₂, ho₂⟩) | ⟨hr₂, dr₂, hdr₂, ht₂, ho₂⟩
    · have h1 := linear2_lt ht₁ (Nat.lt_of_lt_of_le hk₁ hSkt)
      have h2 := linear2_lt ht₂ (Nat.lt_of_lt_of_le hk₂ hSkt)
      have hEq : i₁.toPids 2 * s_k_h + ((i₁.toPids 1 * BT + dr₁) * s_k_t + (i₁.toPids 0 * BK + dc₁)) =
          i₂.toPids 2 * s_k_h + ((i₂.toPids 1 * BT + dr₂) * s_k_t + (i₂.toPids 0 * BK + dc₂)) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le h1 hSkh) (Nat.lt_of_lt_of_le h2 hSkh) hEq
      have ⟨hteq, hkeq⟩ := stride2_inj (Nat.lt_of_lt_of_le hk₁ hSkt) (Nat.lt_of_lt_of_le hk₂ hSkt) hrem
      have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
      have ⟨h0eq, _⟩ := stride2_inj hdc₁ hdc₂ hkeq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDqDk (hr₁.symm.trans hr₂)
    · exact hDqDg (hr₁.symm.trans hr₂)
    · exact hDqDk (hr₂.symm.trans hr₁)
    · have h1 := linear2_lt ht₁ (Nat.lt_of_lt_of_le hk₁ hSkt)
      have h2 := linear2_lt ht₂ (Nat.lt_of_lt_of_le hk₂ hSkt)
      have hEq : i₁.toPids 2 * s_k_h + ((i₁.toPids 1 * BT + dr₁) * s_k_t + (i₁.toPids 0 * BK + dc₁)) =
          i₂.toPids 2 * s_k_h + ((i₂.toPids 1 * BT + dr₂) * s_k_t + (i₂.toPids 0 * BK + dc₂)) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le h1 hSkh) (Nat.lt_of_lt_of_le h2 hSkh) hEq
      have ⟨hteq, hkeq⟩ := stride2_inj (Nat.lt_of_lt_of_le hk₁ hSkt) (Nat.lt_of_lt_of_le hk₂ hSkt) hrem
      have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
      have ⟨h0eq, _⟩ := stride2_inj hdc₁ hdc₂ hkeq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDkDg (hr₁.symm.trans hr₂)
    · exact hDqDg (hr₂.symm.trans hr₁)
    · exact hDkDg (hr₂.symm.trans hr₁)
    · have ⟨hkbhEq, hteq⟩ := stride2_inj ht₁ ht₂ (ho₁.symm.trans ho₂)
      have ⟨h0eq, h2eq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hkbhEq
      have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
      exact hne (grid3_ext h0eq h1eq h2eq)

end ChunkBwdDqkgRow

/-! ## Row 5: `chunk_gla_fwd` (`interOriginalKernel`, `intraOriginalKernel`, `splitOriginalKernel`, `mergeOriginalKernel`, `outputOriginalKernel`) -/

section ChunkGlaFwdRow

open VeriTile.Bench.Repairs.ChunkGlaFwd

/-- Owned output cells of 3D program `(i_t, i_c, i_bh)` in `chunk_gla_fwd.interOriginalKernel`.
Empty on early-return tiles (`i_t * BT + i_i * BC ≥ T` or `i_i ≤ i_j`). -/
def chunkGlaInterOwn (A : RegionName) (T BT BC NC i_t i_c i_bh : Nat) : WriteFootprint :=
  let i_i := i_c / NC
  let i_j := i_c % NC
  fun a =>
    i_t * BT + i_i * BC < T ∧ i_j < i_i ∧ a.1 = A ∧
    ∃ dr dc : Nat, dr < BC ∧ dc < BC ∧
      i_t * BT + i_i * BC + dr < T ∧ i_j * BC + dc < BT ∧
      a.2 = i_bh * T * BT + (i_t * BT + i_i * BC + dr) * BT + (i_j * BC + dc)

/-- Tight per-program read footprint for `chunk_gla_fwd.interOriginalKernel` (`q`, `k`, `g`). -/
def chunkGlaInterReadDom (q k g : RegionName) (s_k_h s_k_t T K BT BC NC i_t i_c i_bh : Nat) :
    WriteFootprint :=
  let i_i := i_c / NC
  let i_j := i_c % NC
  let active := i_t * BT + i_i * BC < T ∧ i_j < i_i
  let readQ : WriteFootprint := fun a =>
    active ∧ a.1 = q ∧ ∃ dr ck : Nat, dr < BC ∧ i_t * BT + i_i * BC + dr < T ∧ ck < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + dr) * s_k_t + ck
  let readK : WriteFootprint := fun a =>
    active ∧ a.1 = k ∧ ∃ ck dc : Nat, ck < K ∧ dc < BC ∧ i_t * BT + i_j * BC + dc < T ∧
      a.2 = i_bh * s_k_h + ck + (i_t * BT + i_j * BC + dc) * s_k_t
  let readG : WriteFootprint := fun a =>
    active ∧ a.1 = g ∧
    ((∃ dr ck : Nat, dr < BC ∧ i_t * BT + i_i * BC + dr < T ∧ ck < K ∧
        a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + dr) * s_k_t + ck) ∨
     ((∃ ck dc : Nat, ck < K ∧ dc < BC ∧ i_t * BT + i_j * BC + dc < T ∧
        a.2 = i_bh * s_k_h + ck + (i_t * BT + i_j * BC + dc) * s_k_t) ∨
      (∃ ck : Nat, ck < K ∧ a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC) * K + ck)))
  fpOr (fpOr readQ readK) readG

theorem chunkGlaFwd_inter_toAlgorithm (qStorage kStorage : ChunkGlaFwd.TypedOutput.Storage)
    (gStorage : ChunkGlaFwd.GateStorage) (out_dtype : FloatDType) (q k g A : RegionName)
    (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC : Nat) :
    (ChunkGlaFwd.interOriginalKernel qStorage kStorage gStorage out_dtype q k g A
      s_k_h s_k_t scale T K BT BC BK NC).toAlgorithm? =
    Except.ok (ChunkGlaFwd.interOriginalKernel qStorage kStorage gStorage out_dtype q k g A
      s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel := by
  cases qStorage <;> cases kStorage <;> cases gStorage <;> rfl

private abbrev glaStorageDType : ChunkGlaFwd.TypedOutput.Storage → TileDType
  | .fp32 => .real
  | .fp16 => .fp16
  | .bf16 => .bf16

/-- Per-kernel in-bounds write theorem for `chunk_gla_fwd.interOriginalKernel`: every written offset in `A`
lies strictly inside the wrapper-allocated `(BH, T, BT)` extent `BH * T * BT`. -/
theorem chunkGlaFwd_inter_foot_inBounds (A : RegionName) (T BT BC NC NT BH : Nat)
    (idx : GridIndex ⟨[NT, NC * NC, BH]⟩) (a : RegionName × Nat)
    (h : chunkGlaInterOwn A T BT BC NC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = A ∧ a.2 < BH * T * BT := by
  rcases h with ⟨_, _, hr, dr, dc, _, _, ht, hc, ho⟩
  refine ⟨hr, ?_⟩
  have h1 := linear2_lt (grid3_pid2_lt idx) (linear2_lt ht hc)
  rw [ho]; linarith [mul_assoc (idx.toPids 2) T BT, mul_assoc BH T BT]

set_option maxHeartbeats 12000000 in
private theorem chunkGlaFwd_inter_program (qStorage kStorage : ChunkGlaFwd.TypedOutput.Storage)
    (gStorage : ChunkGlaFwd.GateStorage) (out_dtype : FloatDType) (q k g A : RegionName)
    (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC : Nat)
    (hNC : 0 < NC) (_hBK : 0 < BK) (s : BlockState) :
    ProgramStructural
      (ChunkGlaFwd.interOriginalKernel qStorage kStorage gStorage out_dtype q k g A
        s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel
      (chunkGlaInterOwn A T BT BC NC (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGlaInterReadDom q k g s_k_h s_k_t T K BT BC NC (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let it := s.pids 0
  let ic := s.pids 1
  let ibh := s.pids 2
  let ii := ic / NC
  let ij := ic % NC
  let W := chunkGlaInterOwn A T BT BC NC it ic ibh
  let R := chunkGlaInterReadDom q k g s_k_h s_k_t T K BT BC NC it ic ibh
  let AFinal : WriteFootprint := fpOr R W
  let qDT := glaStorageDType qStorage
  let kDT := glaStorageDType kStorage
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => Or.inr hw)
  cases qStorage <;> cases kStorage <;> cases gStorage <;> (
  change ExecStruct W R AFinal
    (ChunkGlaFwd.interOriginalKernel _ _ _ out_dtype q k g A
      s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkGlaFwd.interOriginalKernel, ComputeKernel.toAlgKernel, ChunkGlaFwd.interSignature]
  -- Tuple 1: i_t, i_c, i_bh
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ic) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ic]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  -- Tuple 2: i_i, i_j = i_c // NC, i_c % NC
  refine ExecStruct.flatten_ifThen_true ?_
  have hNCne : NC ≠ 0 := by omega
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ii) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [evalOp, hNCne, Tile.bop, Tile.cop, ComparableDType.ne, IntegralDType.floorDiv, ii]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ij) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [evalOp, hNCne, Tile.bop, Tile.cop, ComparableDType.ne, IntegralDType.mod, ij]))) ?_; rintro _ rfl
  -- Early return 1: if i_t * BT + i_i * BC >= T: return
  by_cases hT : it * BT + ii * BC < T
  · refine ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hNot : ¬ (T ≤ it * BT + ii * BC) := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hNot])) ?_
    simp only [↓reduceIte]
    -- Early return 2: if i_i <= i_j: return
    by_cases hIJ : ij < ii
    · refine ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        have hNot : ¬ (ii ≤ ij) := by omega
        simp [Tile.uop, Tile.cop, ComparableDType.le, hNot])) ?_
      simp only [↓reduceIte]
      -- b_A = zeros([BC, BC])
      refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
      -- Loop: for i_k in range(tl.cdiv(K, BK))
      let nK := (K + BK - 1) / BK
      let Inv : Nat → BlockState → Prop := fun _ st =>
        (st.regs .real [BC, BC] "b_A").isSome = Bool.true ∧
        st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
        st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
        st.regs .nat [] "i_i" = some (Tile.scalar ii) ∧
        st.regs .nat [] "i_j" = some (Tile.scalar ij)
      refine ExecStruct.cons (ExecStruct.forRange_one (W := W) (A := fun _ => R) (Inv := Inv)
        (Nat.zero_le nK) ?_ ?_) ?_
      · exact ⟨by simp, by simp, by simp, by simp, by simp⟩
      · intro ik _ _ stI ⟨hbA, hIT, hIBH, hII, hIJr⟩
        let st0 := stI.setReg "i_k" .nat [] (Tile.scalar ik)
        let okTile : Tile .nat [BK] := ⟨fun i => ik * BK + i.1.val⟩
        let mkTile : Tile .bool [BK] := ⟨fun i => decide (ik * BK + i.1.val < K)⟩
        let bpq : BlockPtr := BlockPtr.mk q (ibh * s_k_h) [T, K] [BC, BK] [s_k_t, 1] [it * BT + ii * BC, ik * BK]
        let bpg : BlockPtr := BlockPtr.mk g (ibh * s_k_h) [T, K] [BC, BK] [s_k_t, 1] [it * BT + ii * BC, ik * BK]
        let bpk : BlockPtr := BlockPtr.mk k (ibh * s_k_h) [K, T] [BK, BC] [1, s_k_t] [ik * BK, it * BT + ij * BC]
        let bpgk : BlockPtr := BlockPtr.mk g (ibh * s_k_h) [K, T] [BK, BC] [1, s_k_t] [ik * BK, it * BT + ij * BC]
        let pgnTile : Tile .ptr [BK] := ⟨fun i => (g, ibh * s_k_h + (it * BT + ii * BC) * K + (ik * BK + i.1.val))⟩
        refine ExecStruct.cons (ExecStruct.assign_op (v := okTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [st0, Tile.bop, NumericDType.mul, NumericDType.add, okTile]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := mkTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [Tile.cop, ComparableDType.lt, okTile, mkTile]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, st0, hIT, hIBH, hII, Tile.bop, NumericDType.mul, NumericDType.add, bpq]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpg⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, st0, hIT, hIBH, hII, Tile.bop, NumericDType.mul, NumericDType.add, bpg]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, st0, hIT, hIBH, hIJr, Tile.bop, NumericDType.mul, NumericDType.add, bpk]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpgk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, st0, hIT, hIBH, hIJr, Tile.bop, NumericDType.mul, NumericDType.add, bpgk]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := pgnTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [st0, hIT, hIBH, hII, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, okTile, pgnTile]))) ?_; rintro _ rfl
        -- Loads b_gn, b_q, b_g; pure b_qg; loads b_k, b_gk; pure b_kg, b_A
        refine ExecStruct.cons_assign_op_ex ?_ (fun vbgn => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := pgnTile) (masks := mkTile)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (by simp [opPureTotal])
            (fun i hi => by right; exact ⟨⟨hT, hIJ⟩, rfl, Or.inr (Or.inr ⟨ik * BK + i.1.val, of_decide_eq_true hi, rfl⟩)⟩)
        refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
        · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun i hi => by
              simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              left; left; exact ⟨⟨hT, hIJ⟩, rfl, i.1.val, ik * BK + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
        refine ExecStruct.cons_assign_op_ex ?_ (fun vbg => ?_)
        · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpg⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun i hi => by
              simp only [TileShape.indexToList, bpg, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              right; exact ⟨⟨hT, hIJ⟩, rfl, Or.inl ⟨i.1.val, ik * BK + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩⟩)
        refine ExecStruct.cons_assign_pureTotal
          (S := [⟨qDT, [BC, BK], "b_q"⟩, ⟨.real, [BC, BK], "b_g"⟩, ⟨.real, [BK], "b_gn"⟩])
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; rcases hrk with rfl | rfl | rfl <;> simp [qDT])
          (by simp [opPureTotal, qDT]) (fun vbqg => ?_)
        refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
        · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun i hi => by
              simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              left; right; exact ⟨⟨hT, hIJ⟩, rfl, ik * BK + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
        refine ExecStruct.cons_assign_op_ex ?_ (fun vbgk => ?_)
        · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpgk⟩)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun i hi => by
              simp only [TileShape.indexToList, bpgk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
                decide_eq_true_eq, Nat.mul_one] at hi ⊢
              right; exact ⟨⟨hT, hIJ⟩, rfl, Or.inr (Or.inl ⟨ik * BK + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)⟩)
        refine (pureBlockOk_sound W R ["i_t", "i_bh", "i_i", "i_j"] [_, _]
          [⟨.real, [BC, BC], "b_A"⟩, ⟨.real, [BC, BK], "b_qg"⟩, ⟨.real, [BK], "b_gn"⟩,
           ⟨kDT, [BK, BC], "b_k"⟩, ⟨.real, [BK, BC], "b_gk"⟩] _ _
          (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl | rfl | rfl
            · simpa [st0] using hbA
            · simp
            · simp
            · simp [kDT]
            · simp)
          (by simp [pureBlockOk, pureStmtOk, opPureTotal, kDT, -List.contains_eq_mem]; rfl)).weaken (fun _ h => h) ?_
        intro stE hPE
        exact ⟨hPE.2.2.2.2.2 ⟨.real, [BC, BC], "b_A"⟩ (by simp),
          by rw [hPE.2.2.2.2.1 "i_t" (by decide)]; simpa [st0] using hIT,
          by rw [hPE.2.2.2.2.1 "i_bh" (by decide)]; simpa [st0] using hIBH,
          by rw [hPE.2.2.2.2.1 "i_i" (by decide)]; simpa [st0] using hII,
          by rw [hPE.2.2.2.2.1 "i_j" (by decide)]; simpa [st0] using hIJr⟩
      · rintro stL ⟨hbA, hIT, hIBH, hII, hIJr⟩
        let bpA : BlockPtr := BlockPtr.mk A (ibh * T * BT) [T, BT] [BC, BC] [BT, 1] [it * BT + ii * BC, ij * BC]
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpA⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, hIT, hIBH, hII, hIJr, Tile.bop, NumericDType.mul, NumericDType.add, bpA]))) ?_; rintro _ rfl
        refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := R) (A₁ := AFinal)
          (S := [⟨.real, [BC, BC], "b_A"⟩]) (ptrs := ⟨fun _ => bpA⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hbA)
          (by simp [opPureTotal])
          (fun i hi => by
            simp only [TileShape.indexToList, bpA, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.mul_one] at hi ⊢
            exact ⟨hT, hIJ, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
          (fun reg o hA => by
            rcases hA with hR | ⟨_, _, hr, dr, dc, hdr, hdc, ht, hc, ho⟩
            · exact Or.inl hR
            · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp only [TileShape.indexToList, bpA, BlockPtr.inBounds_2d_offsets, Bool.and_eq_true, decide_eq_true_eq]
                exact ⟨ht, hc⟩
              · dsimp only at ho; simp [TileShape.indexToList, bpA, BlockPtr.address_2d_offsets, ii, ij, ho])).weaken
          (fun _ h => h) (fun _ _ => trivial)
    · refine ExecStruct.ifThen (b := Bool.false) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        have hLe : ii ≤ ij := by omega
        simp [Tile.uop, Tile.cop, ComparableDType.le, hLe])) ?_
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, fun a ha => ha.elim id (fun hw => absurd hw.2.1 hIJ)⟩
  · refine ExecStruct.ifThen (b := Bool.false) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hGe : T ≤ it * BT + ii * BC := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hGe])) ?_
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨trivial, fun a ha => ha.elim id (fun hw => absurd hw.1 hT)⟩)

/-- Structural opaque-FP theorem for `chunk_gla_fwd.interOriginalKernel`.
Host launch site: `bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py:339` (`grid = (NT, NC * NC, B * H)`). -/
theorem chunkGlaFwd_inter_structural (qStorage kStorage : ChunkGlaFwd.TypedOutput.Storage)
    (gStorage : ChunkGlaFwd.GateStorage) (out_dtype : FloatDType) (q k g A : RegionName)
    (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC NT BH : Nat)
    (hNC : 0 < NC) (hBK : 0 < BK) (hSub : NC * BC ≤ BT)
    (s : BlockState) :
    GridStructural
      (ChunkGlaFwd.interOriginalKernel qStorage kStorage gStorage out_dtype q k g A
        s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel
      ⟨[NT, NC * NC, BH]⟩
      (fun idx => chunkGlaInterOwn A T BT BC NC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGlaInterReadDom q k g s_k_h s_k_t T K BT BC NC
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NT, NC * NC, BH]⟩) (a : RegionName × Nat), chunkGlaInterOwn A T BT BC NC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = A ∧ a.2 < BH * T * BT) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkGlaFwd_inter_foot_inBounds A T BT BC NC NT BH idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkGlaFwd_inter_program qStorage kStorage gStorage out_dtype q k g A
        s_k_h s_k_t scale T K BT BC BK NC hNC hBK (st.withGridIndex idx)
  · rcases h₁ with ⟨_, _, _, dr₁, dc₁, hdr₁, hdc₁, ht₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, _, _, dr₂, dc₂, hdr₂, hdc₂, ht₂, hc₂, ho₂⟩
    have hii1 : i₁.toPids 1 / NC < NC := Nat.div_lt_of_lt_mul (grid3_pid1_lt i₁)
    have hii2 : i₂.toPids 1 / NC < NC := Nat.div_lt_of_lt_mul (grid3_pid1_lt i₂)
    have hsub1 : i₁.toPids 1 / NC * BC + dr₁ < BT := Nat.lt_of_lt_of_le (linear2_lt hii1 hdr₁) hSub
    have hsub2 : i₂.toPids 1 / NC * BC + dr₂ < BT := Nat.lt_of_lt_of_le (linear2_lt hii2 hdr₂) hSub
    have ht₁' : i₁.toPids 0 * BT + (i₁.toPids 1 / NC * BC + dr₁) < T := by omega
    have ht₂' : i₂.toPids 0 * BT + (i₂.toPids 1 / NC * BC + dr₂) < T := by omega
    have hrc1 := linear2_lt ht₁' hc₁
    have hrc2 := linear2_lt ht₂' hc₂
    have hEq : i₁.toPids 2 * (T * BT) + ((i₁.toPids 0 * BT + (i₁.toPids 1 / NC * BC + dr₁)) * BT + (i₁.toPids 1 % NC * BC + dc₁)) =
        i₂.toPids 2 * (T * BT) + ((i₂.toPids 0 * BT + (i₂.toPids 1 / NC * BC + dr₂)) * BT + (i₂.toPids 1 % NC * BC + dc₂)) := by
      have := ho₁.symm.trans ho₂
      linarith [mul_assoc (i₁.toPids 2) T BT, mul_assoc (i₂.toPids 2) T BT]
    have ⟨h2eq, hrem⟩ := stride2_inj hrc1 hrc2 hEq
    have ⟨hreq, hceq⟩ := stride2_inj hc₁ hc₂ hrem
    have ⟨h0eq, hiidr⟩ := stride2_inj hsub1 hsub2 hreq
    have ⟨hiieq, _⟩ := stride2_inj hdr₁ hdr₂ hiidr
    have ⟨hijeq, _⟩ := stride2_inj hdc₁ hdc₂ hceq
    exact hne (grid3_ext h0eq (divmod_ext hiieq hijeq) h2eq)

/-- Owned output cells of 3D program `(i_t, i_i, i_bh)` in `chunk_gla_fwd.intraOriginalKernel`. -/
def chunkGlaIntraOwn (A : RegionName) (T BT BC i_t i_i i_bh : Nat) : WriteFootprint :=
  fun a =>
    i_t * BT + i_i * BC < T ∧ a.1 = A ∧
    ∃ dr j : Nat, dr < BC ∧ j < min BC (T - i_t * BT - i_i * BC) ∧
      i_t * BT + i_i * BC + dr < T ∧
      a.2 = i_bh * T * BT + (i_t * BT + i_i * BC + dr) * BT + i_i * BC + j

/-- Tight per-program read footprint for `chunk_gla_fwd.intraOriginalKernel` (`q`, `k`, `g`). -/
def chunkGlaIntraReadDom (q k g : RegionName) (s_k_h s_k_t T K BT BC BK i_t i_i i_bh : Nat) :
    WriteFootprint :=
  let active := i_t * BT + i_i * BC < T
  let readQ : WriteFootprint := fun a =>
    active ∧ a.1 = q ∧ ∃ dr ck : Nat, dr < BC ∧ i_t * BT + i_i * BC + dr < T ∧ ck < BK ∧ ck < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + dr) * s_k_t + ck
  let readK : WriteFootprint := fun a =>
    active ∧ a.1 = k ∧ ∃ j ck : Nat, j < min BC (T - i_t * BT - i_i * BC) ∧ ck < BK ∧ ck < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + j) * K + ck
  let readG : WriteFootprint := fun a =>
    active ∧ a.1 = g ∧
    ((∃ dr ck : Nat, dr < BC ∧ i_t * BT + i_i * BC + dr < T ∧ ck < BK ∧ ck < K ∧
        a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + dr) * s_k_t + ck) ∨
     (∃ j ck : Nat, j < min BC (T - i_t * BT - i_i * BC) ∧ ck < BK ∧ ck < K ∧
        a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + j) * K + ck))
  fpOr (fpOr readQ readK) readG

theorem chunkGlaFwd_intra_toAlgorithm (qStorage kStorage gStorage : ChunkGlaFwd.TypedOutput.Storage)
    (q k g A : RegionName) (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK : Nat) :
    (ChunkGlaFwd.intraOriginalKernel qStorage kStorage gStorage q k g A
      s_k_h s_k_t scale T K BT BC BK).toAlgorithm? =
    Except.ok (ChunkGlaFwd.intraOriginalKernel qStorage kStorage gStorage q k g A
      s_k_h s_k_t scale T K BT BC BK).toAlgKernel := by
  cases qStorage <;> cases kStorage <;> cases gStorage <;> rfl

/-- Per-kernel in-bounds write theorem for `chunk_gla_fwd.intraOriginalKernel`. -/
theorem chunkGlaFwd_intra_foot_inBounds (A : RegionName) (T BT BC NC NT BH : Nat)
    (hSub : NC * BC ≤ BT)
    (idx : GridIndex ⟨[NT, NC, BH]⟩) (a : RegionName × Nat)
    (h : chunkGlaIntraOwn A T BT BC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = A ∧ a.2 < BH * T * BT := by
  rcases h with ⟨_, hr, dr, j, _, hj, ht, ho⟩
  refine ⟨hr, ?_⟩
  have hcol : idx.toPids 1 * BC + j < BT :=
    Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt idx) (Nat.lt_of_lt_of_le hj (Nat.min_le_left _ _))) hSub
  have h1 := linear2_lt (grid3_pid2_lt idx) (linear2_lt ht hcol)
  rw [ho]; linarith [mul_assoc (idx.toPids 2) T BT, mul_assoc BH T BT]

set_option maxHeartbeats 16000000 in
private theorem chunkGlaFwd_intra_program (qStorage kStorage gStorage : ChunkGlaFwd.TypedOutput.Storage)
    (q k g A : RegionName) (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK : Nat)
    (s : BlockState) :
    ProgramStructural
      (ChunkGlaFwd.intraOriginalKernel qStorage kStorage gStorage q k g A
        s_k_h s_k_t scale T K BT BC BK).toAlgKernel
      (chunkGlaIntraOwn A T BT BC (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGlaIntraReadDom q k g s_k_h s_k_t T K BT BC BK (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let it := s.pids 0
  let ii := s.pids 1
  let ibh := s.pids 2
  let W := chunkGlaIntraOwn A T BT BC it ii ibh
  let R := chunkGlaIntraReadDom q k g s_k_h s_k_t T K BT BC BK it ii ibh
  let jStop := min BC (T - it * BT - ii * BC)
  let ALoop : Nat → WriteFootprint := fun k a =>
    R a ∨ (it * BT + ii * BC < T ∧ a.1 = A ∧
      ∃ dr j : Nat, dr < BC ∧ j < k ∧ j < jStop ∧ it * BT + ii * BC + dr < T ∧
        a.2 = ibh * T * BT + (it * BT + ii * BC + dr) * BT + ii * BC + j)
  let qDT := glaStorageDType qStorage
  let gDT := glaStorageDType gStorage
  refine ProgramStructural.ofExecStruct (A₁ := ALoop jStop) (P := fun _ => True) ?_
    (fun _ hw => Or.inr ⟨hw.1, hw.2.1, let ⟨dr, j, hdr, hj, ht, ho⟩ := hw.2.2; ⟨dr, j, hdr, hj, hj, ht, ho⟩⟩)
  cases qStorage <;> cases kStorage <;> cases gStorage <;> (
  change ExecStruct W R (ALoop jStop)
    (ChunkGlaFwd.intraOriginalKernel _ _ _ q k g A
      s_k_h s_k_t scale T K BT BC BK).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkGlaFwd.intraOriginalKernel, ComputeKernel.toAlgKernel, ChunkGlaFwd.intraSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ii) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ii]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ii) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  by_cases hT : it * BT + ii * BC < T
  · refine ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hNot : ¬ (T ≤ it * BT + ii * BC) := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hNot])) ?_
    simp only [↓reduceIte]
    let oATile : Tile .nat [BC] := ⟨fun i => ibh * T * BT + (it * BT + ii * BC + i.1.val) * BT + ii * BC⟩
    let mkTile : Tile .bool [BK] := ⟨fun i => decide (i.1.val < K)⟩
    let mATile : Tile .bool [BC] := ⟨fun i => decide (it * BT + ii * BC + i.1.val < T)⟩
    let bpq : BlockPtr := BlockPtr.mk q (ibh * s_k_h) [T, K] [BC, BK] [s_k_t, 1] [it * BT + ii * BC, 0]
    let bpg : BlockPtr := BlockPtr.mk g (ibh * s_k_h) [T, K] [BC, BK] [s_k_t, 1] [it * BT + ii * BC, 0]
    let pkAt : Nat → Tile .ptr [BK] := fun j => ⟨fun i => (k, ibh * s_k_h + (it * BT + ii * BC + j) * K + i.1.val)⟩
    let pgkAt : Nat → Tile .ptr [BK] := fun j => ⟨fun i => (g, ibh * s_k_h + (it * BT + ii * BC + j) * K + i.1.val)⟩
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [evalOp]; rfl))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := (⟨fun i => i.1.val⟩ : Tile .nat [BK])) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [evalOp]; rfl))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := oATile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.mul, NumericDType.add, oATile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := mkTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, ComparableDType.lt, mkTile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := mATile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.lt, mATile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, bpq]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpg⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, bpg]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pkAt]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pgkAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pgkAt]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
          left; left; exact ⟨hT, rfl, i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbg => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpg⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpg, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
          right; exact ⟨hT, rfl, Or.inl ⟨i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, by ring⟩⟩)
    -- Dynamic loop: for j in range(0, min(BC, T - i_t*BT - i_i*BC))
    let Inv : Nat → BlockState → Prop := fun j st =>
      st.regs .ptr [BK] "p_k" = some (pkAt j) ∧
      st.regs .ptr [BK] "p_gk" = some (pgkAt j) ∧
      st.regs .bool [BK] "m_k" = some mkTile ∧
      st.regs .bool [BC] "m_A" = some mATile ∧
      st.regs .nat [BC] "o_A" = some oATile ∧
      (st.regs .nat [BC] "o_i").isSome = Bool.true ∧
      (st.regs qDT [BC, BK] "b_q").isSome = Bool.true ∧
      (st.regs gDT [BC, BK] "b_g").isSome = Bool.true
    have hGe1 : it * BT ≤ T := by omega
    have hGe2 : ii * BC ≤ T - it * BT := by omega
    refine (ExecStruct.mono_init
      (ExecStruct.forRangeDyn_one (W := W) (A := ALoop) (Inv := Inv) (a := 0) (b := jStop)
        (Nat.zero_le jStop) ?_ ?_ ?_ ?_ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, _, _, _, h0, _⟩; exact hR; omega)).weaken
      (fun _ h => h) (fun _ _ => trivial)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [evalOp, hGe1, hGe2, Tile.select, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.sub,
          ComparableDType.lt, ComparableDType.le, ComparableDType.ge, TileCarrier, decide_eq_true_eq]
        apply Tile.ext; intro _
        simp [Tile.scalar_data, TileCarrier, jStop, Nat.min_def]
        split_ifs <;> omega)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact ⟨by simp, by simp, by simp, by simp, by simp, by simp, by simp [qDT], by simp [gDT]⟩
    · intro j _ hjlt stI ⟨hPk, hPgk, hMk, hMA, hOA, hOI, hBQ, hBG⟩
      let st0 := stI.setReg "j" .nat [] (Tile.scalar j)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pkAt j) (masks := mkTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPk]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMk]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right; exact ⟨hT, rfl, j, i.1.val, hjlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbgk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pgkAt j) (masks := mkTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPgk]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMk]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; right; exact ⟨hT, rfl, Or.inr ⟨j, i.1.val, hjlt, i.1.isLt, of_decide_eq_true hi, rfl⟩⟩)
      refine ExecStruct.pureBlock
        (S := [⟨qDT, [BC, BK], "b_q"⟩, ⟨.real, [BK], "b_k"⟩, ⟨gDT, [BC, BK], "b_g"⟩,
               ⟨.real, [BK], "b_gk"⟩, ⟨.nat, [BC], "o_i"⟩, ⟨.nat, [], "j"⟩])
        (X := ["p_k", "p_gk", "m_k", "m_A", "o_A", "o_i", "b_q", "b_g", "j"])
        (l := [_, _])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl
          · simpa [st0] using hBQ
          · simp
          · simpa [st0] using hBG
          · simp
          · simpa [st0] using hOI
          · simp [st0])
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, qDT, gDT, -List.contains_eq_mem]; rfl) ?_
      intro stP hPP
      let storeOffs : Tile .nat [BC] :=
        ⟨fun i => ibh * T * BT + (it * BT + ii * BC + i.1.val) * BT + ii * BC + j⟩
      refine ExecStruct.cons (ExecStruct.store_region_mask_pure (W := W) (A₀ := ALoop j) (A₁ := ALoop (j + 1))
        (S := [⟨.real, [BC], "b_A"⟩]) (offs := storeOffs) (masks := mATile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "o_A" (by decide) .nat [BC]
          have h2 := hPP.2.2.2.2.1 "j" (by decide) .nat []
          simp [h1, h2, st0, hOA, Tile.bop, NumericDType.add, oATile, storeOffs]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BC], "b_A"⟩ (by simp))
        (by simp [opPureTotal])
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "m_A" (by decide) .bool [BC]
          simp [h1, st0, hMA]))
        (fun i hi => ⟨hT, rfl, i.1.val, j, i.1.isLt, hjlt, of_decide_eq_true hi, rfl⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨_, hr, dr, j', hdr, hj', hjS, ht, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : j' < j
            · exact Or.inl (Or.inr ⟨hT, hr, dr, j', hdr, hlt, hjS, ht, ho⟩)
            · have hjEq : j' = j := by omega
              subst hjEq
              exact Or.inr ⟨(⟨dr, hdr⟩, PUnit.unit), decide_eq_true ht, hr.symm, ho.symm⟩)) ?_
      rintro stS ⟨hrS, _, _, _⟩
      have hPkS : stS.regs .ptr [BK] "p_k" = some (pkAt j) := by
        rw [hrS, hPP.2.2.2.2.1 "p_k" (by decide)]; simpa [st0] using hPk
      have hPgkS : stS.regs .ptr [BK] "p_gk" = some (pgkAt j) := by
        rw [hrS, hPP.2.2.2.2.1 "p_gk" (by decide)]; simpa [st0] using hPgk
      refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt (j + 1)) (OpStruct.of_memFree (A := ALoop (j + 1)) (by simp [opMemFree]) (by
        simp [hPkS, Tile.ptrAdd, pkAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine (ExecStruct.assign_op (v := pgkAt (j + 1)) (OpStruct.of_memFree (A := ALoop (j + 1)) (by simp [opMemFree]) (by
        simp [hPgkS, Tile.ptrAdd, pgkAt]; funext i; apply Prod.ext <;> first | rfl | ring))).weaken (fun _ h => h) ?_
      rintro _ rfl
      refine ⟨by simp, by simp, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "m_k" (by decide)]; simpa [st0] using hMk
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "m_A" (by decide)]; simpa [st0] using hMA
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "o_A" (by decide)]; simpa [st0] using hOA
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "o_i" (by decide)]; simpa [st0] using hOI
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "b_q" (by decide)]; simpa [st0] using hBQ
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "b_g" (by decide)]; simpa [st0] using hBG
  · refine ExecStruct.ifThen (b := Bool.false) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hGe : T ≤ it * BT + ii * BC := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hGe])) ?_
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨trivial, fun a ha => ha.elim id (fun hw => absurd hw.1 hT)⟩)

/-- Structural opaque-FP theorem for `chunk_gla_fwd.intraOriginalKernel`.
Host launch site: `bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py:344` (`grid = (NT, NC, B * H)`). -/
theorem chunkGlaFwd_intra_structural (qStorage kStorage gStorage : ChunkGlaFwd.TypedOutput.Storage)
    (q k g A : RegionName) (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC NT BH : Nat)
    (hSub : NC * BC ≤ BT) (s : BlockState) :
    GridStructural
      (ChunkGlaFwd.intraOriginalKernel qStorage kStorage gStorage q k g A
        s_k_h s_k_t scale T K BT BC BK).toAlgKernel
      ⟨[NT, NC, BH]⟩
      (fun idx => chunkGlaIntraOwn A T BT BC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGlaIntraReadDom q k g s_k_h s_k_t T K BT BC BK
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NT, NC, BH]⟩) (a : RegionName × Nat), chunkGlaIntraOwn A T BT BC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = A ∧ a.2 < BH * T * BT) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkGlaFwd_intra_foot_inBounds A T BT BC NC NT BH hSub idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkGlaFwd_intra_program qStorage kStorage gStorage q k g A
        s_k_h s_k_t scale T K BT BC BK (st.withGridIndex idx)
  · rcases h₁ with ⟨_, _, dr₁, j₁, hdr₁, hj₁, ht₁, ho₁⟩
    rcases h₂ with ⟨_, _, dr₂, j₂, hdr₂, hj₂, ht₂, ho₂⟩
    have hjB1 : j₁ < BC := Nat.lt_of_lt_of_le hj₁ (Nat.min_le_left _ _)
    have hjB2 : j₂ < BC := Nat.lt_of_lt_of_le hj₂ (Nat.min_le_left _ _)
    have hsub1 : i₁.toPids 1 * BC + dr₁ < BT := Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₁) hdr₁) hSub
    have hsub2 : i₂.toPids 1 * BC + dr₂ < BT := Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₂) hdr₂) hSub
    have hcol1 : i₁.toPids 1 * BC + j₁ < BT := Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₁) hjB1) hSub
    have hcol2 : i₂.toPids 1 * BC + j₂ < BT := Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₂) hjB2) hSub
    have ht₁' : i₁.toPids 0 * BT + (i₁.toPids 1 * BC + dr₁) < T := by omega
    have ht₂' : i₂.toPids 0 * BT + (i₂.toPids 1 * BC + dr₂) < T := by omega
    have hrc1 := linear2_lt ht₁' hcol1
    have hrc2 := linear2_lt ht₂' hcol2
    have hEq : i₁.toPids 2 * (T * BT) + ((i₁.toPids 0 * BT + (i₁.toPids 1 * BC + dr₁)) * BT + (i₁.toPids 1 * BC + j₁)) =
        i₂.toPids 2 * (T * BT) + ((i₂.toPids 0 * BT + (i₂.toPids 1 * BC + dr₂)) * BT + (i₂.toPids 1 * BC + j₂)) := by
      have := ho₁.symm.trans ho₂
      linarith [mul_assoc (i₁.toPids 2) T BT, mul_assoc (i₂.toPids 2) T BT]
    have ⟨h2eq, hrem⟩ := stride2_inj hrc1 hrc2 hEq
    have ⟨hreq, _⟩ := stride2_inj hcol1 hcol2 hrem
    have ⟨h0eq, hiidr⟩ := stride2_inj hsub1 hsub2 hreq
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hiidr
    exact hne (grid3_ext h0eq h1eq h2eq)

/-- Owned output cells of 3D program `(i_k, i_tc, i_bh)` in `chunk_gla_fwd.splitOriginalKernel`. -/
def chunkGlaSplitOwn (A : RegionName) (T BT BC NC BH i_k i_tc i_bh : Nat) : WriteFootprint :=
  let i_t := i_tc / NC
  let i_i := i_tc % NC
  fun a =>
    i_t * BT + i_i * BC < T ∧ a.1 = A ∧
    ∃ dr j : Nat, dr < BC ∧ j < min BC (T - i_t * BT - i_i * BC) ∧
      i_t * BT + i_i * BC + dr < T ∧
      a.2 = (i_bh + i_k * BH) * T * BC + (i_t * BT + i_i * BC + dr) * BC + j

/-- Tight per-program read footprint for `chunk_gla_fwd.splitOriginalKernel` (`q`, `k`, `g`). -/
def chunkGlaSplitReadDom (q k g : RegionName) (s_k_h s_k_t T K BT BC BK NC i_k i_tc i_bh : Nat) :
    WriteFootprint :=
  let i_t := i_tc / NC
  let i_i := i_tc % NC
  let active := i_t * BT + i_i * BC < T
  let readQ : WriteFootprint := fun a =>
    active ∧ a.1 = q ∧ ∃ dr dc : Nat, dr < BC ∧ i_t * BT + i_i * BC + dr < T ∧
      dc < BK ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + dr) * s_k_t + (i_k * BK + dc)
  let readK : WriteFootprint := fun a =>
    active ∧ a.1 = k ∧ ∃ j dc : Nat, j < min BC (T - i_t * BT - i_i * BC) ∧
      dc < BK ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + j) * K + (i_k * BK + dc)
  let readG : WriteFootprint := fun a =>
    active ∧ a.1 = g ∧
    ((∃ dr dc : Nat, dr < BC ∧ i_t * BT + i_i * BC + dr < T ∧ dc < BK ∧ i_k * BK + dc < K ∧
        a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + dr) * s_k_t + (i_k * BK + dc)) ∨
     (∃ j dc : Nat, j < min BC (T - i_t * BT - i_i * BC) ∧ dc < BK ∧ i_k * BK + dc < K ∧
        a.2 = i_bh * s_k_h + (i_t * BT + i_i * BC + j) * K + (i_k * BK + dc)))
  fpOr (fpOr readQ readK) readG

theorem chunkGlaFwd_split_toAlgorithm (qStorage kStorage gStorage : ChunkGlaFwd.TypedOutput.Storage)
    (q k g A : RegionName) (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC : Nat) :
    (ChunkGlaFwd.splitOriginalKernel qStorage kStorage gStorage q k g A
      s_k_h s_k_t scale T K BT BC BK NC).toAlgorithm? =
    Except.ok (ChunkGlaFwd.splitOriginalKernel qStorage kStorage gStorage q k g A
      s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel := by
  cases qStorage <;> cases kStorage <;> cases gStorage <;> rfl

/-- Per-kernel in-bounds write theorem for `chunk_gla_fwd.splitOriginalKernel`: every written offset in `A`
lies inside the wrapper-allocated `(NK, BH, T, BC)` extent `NK * BH * T * BC`. -/
theorem chunkGlaFwd_split_foot_inBounds (A : RegionName) (T BT BC NC NK NT BH : Nat)
    (idx : GridIndex ⟨[NK, NT * NC, BH]⟩) (a : RegionName × Nat)
    (h : chunkGlaSplitOwn A T BT BC NC BH (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = A ∧ a.2 < NK * BH * T * BC := by
  rcases h with ⟨_, hr, dr, j, _, hj, ht, ho⟩
  refine ⟨hr, ?_⟩
  have hkbh : idx.toPids 2 + idx.toPids 0 * BH < NK * BH := by
    have := linear2_lt (grid3_pid0_lt idx) (grid3_pid2_lt idx); omega
  have hrc := linear2_lt ht (Nat.lt_of_lt_of_le hj (Nat.min_le_left _ _))
  have h1 := linear2_lt hkbh hrc
  rw [ho]; linarith [mul_assoc (idx.toPids 2 + idx.toPids 0 * BH) T BC,
    mul_assoc (NK * BH) T BC]

set_option maxHeartbeats 16000000 in
private theorem chunkGlaFwd_split_program (qStorage kStorage gStorage : ChunkGlaFwd.TypedOutput.Storage)
    (q k g A : RegionName) (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC : Nat)
    (hNC : 0 < NC) (s : BlockState) :
    ProgramStructural
      (ChunkGlaFwd.splitOriginalKernel qStorage kStorage gStorage q k g A
        s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel
      (chunkGlaSplitOwn A T BT BC NC (s.numPids 2) (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGlaSplitReadDom q k g s_k_h s_k_t T K BT BC BK NC (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let itc := s.pids 1
  let ibh := s.pids 2
  let nbh := s.numPids 2
  let it := itc / NC
  let ii := itc % NC
  let W := chunkGlaSplitOwn A T BT BC NC nbh ik itc ibh
  let R := chunkGlaSplitReadDom q k g s_k_h s_k_t T K BT BC BK NC ik itc ibh
  let jStop := min BC (T - it * BT - ii * BC)
  let ALoop : Nat → WriteFootprint := fun k a =>
    R a ∨ (it * BT + ii * BC < T ∧ a.1 = A ∧
      ∃ dr j : Nat, dr < BC ∧ j < k ∧ j < jStop ∧ it * BT + ii * BC + dr < T ∧
        a.2 = (ibh + ik * nbh) * T * BC + (it * BT + ii * BC + dr) * BC + j)
  let qDT := glaStorageDType qStorage
  let gDT := glaStorageDType gStorage
  refine ProgramStructural.ofExecStruct (A₁ := ALoop jStop) (P := fun _ => True) ?_
    (fun _ hw => Or.inr ⟨hw.1, hw.2.1, let ⟨dr, j, hdr, hj, ht, ho⟩ := hw.2.2; ⟨dr, j, hdr, hj, hj, ht, ho⟩⟩)
  cases qStorage <;> cases kStorage <;> cases gStorage <;> (
  change ExecStruct W R (ALoop jStop)
    (ChunkGlaFwd.splitOriginalKernel _ _ _ q k g A
      s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkGlaFwd.splitOriginalKernel, ComputeKernel.toAlgKernel, ChunkGlaFwd.splitSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar itc) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [itc]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.flatten_ifThen_true ?_
  have hNCne : NC ≠ 0 := by omega
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [evalOp, hNCne, Tile.bop, Tile.cop, ComparableDType.ne, IntegralDType.floorDiv, it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ii) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    simp [evalOp, hNCne, Tile.bop, Tile.cop, ComparableDType.ne, IntegralDType.mod, ii]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ii) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar nbh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [nbh]))) ?_; rintro _ rfl
  by_cases hT : it * BT + ii * BC < T
  · refine ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hNot : ¬ (T ≤ it * BT + ii * BC) := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hNot])) ?_
    simp only [↓reduceIte]
    let okTile : Tile .nat [BK] := ⟨fun i => ik * BK + i.1.val⟩
    let oATile : Tile .nat [BC] := ⟨fun i => (ibh + ik * nbh) * T * BC + (it * BT + ii * BC + i.1.val) * BC⟩
    let mkTile : Tile .bool [BK] := ⟨fun i => decide (ik * BK + i.1.val < K)⟩
    let mATile : Tile .bool [BC] := ⟨fun i => decide (it * BT + ii * BC + i.1.val < T)⟩
    let bpq : BlockPtr := BlockPtr.mk q (ibh * s_k_h) [T, K] [BC, BK] [s_k_t, 1] [it * BT + ii * BC, ik * BK]
    let bpg : BlockPtr := BlockPtr.mk g (ibh * s_k_h) [T, K] [BC, BK] [s_k_t, 1] [it * BT + ii * BC, ik * BK]
    let pkAt : Nat → Tile .ptr [BK] := fun j => ⟨fun i => (k, ibh * s_k_h + (it * BT + ii * BC + j) * K + (ik * BK + i.1.val))⟩
    let pgkAt : Nat → Tile .ptr [BK] := fun j => ⟨fun i => (g, ibh * s_k_h + (it * BT + ii * BC + j) * K + (ik * BK + i.1.val))⟩
    refine ExecStruct.cons (ExecStruct.assign_op (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [evalOp]; rfl))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := okTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.mul, NumericDType.add, okTile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := oATile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, NumericDType.mul, NumericDType.add, oATile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := mkTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, ComparableDType.lt, okTile, mkTile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := mATile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.lt, mATile]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, bpq]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpg⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, bpg]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, okTile, pkAt]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pgkAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, okTile, pgkAt]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; exact ⟨hT, rfl, i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbg => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpg⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpg, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          right; exact ⟨hT, rfl, Or.inl ⟨i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, by ring⟩⟩)
    let Inv : Nat → BlockState → Prop := fun j st =>
      st.regs .ptr [BK] "p_k" = some (pkAt j) ∧
      st.regs .ptr [BK] "p_gk" = some (pgkAt j) ∧
      st.regs .bool [BK] "m_k" = some mkTile ∧
      st.regs .bool [BC] "m_A" = some mATile ∧
      st.regs .nat [BC] "o_A" = some oATile ∧
      (st.regs .nat [BC] "o_i").isSome = Bool.true ∧
      (st.regs qDT [BC, BK] "b_q").isSome = Bool.true ∧
      (st.regs gDT [BC, BK] "b_g").isSome = Bool.true
    have hGe1 : it * BT ≤ T := by omega
    have hGe2 : ii * BC ≤ T - it * BT := by omega
    refine (ExecStruct.mono_init
      (ExecStruct.forRangeDyn_one (W := W) (A := ALoop) (Inv := Inv) (a := 0) (b := jStop)
        (Nat.zero_le jStop) ?_ ?_ ?_ ?_ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, _, _, _, h0, _⟩; exact hR; omega)).weaken
      (fun _ h => h) (fun _ _ => trivial)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [evalOp, hGe1, hGe2, Tile.select, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.sub,
          ComparableDType.lt, ComparableDType.le, ComparableDType.ge, TileCarrier, decide_eq_true_eq]
        apply Tile.ext; intro _
        simp [Tile.scalar_data, TileCarrier, jStop, Nat.min_def]
        split_ifs <;> omega)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · exact ⟨by simp, by simp, by simp, by simp, by simp, by simp, by simp [qDT], by simp [gDT]⟩
    · intro j _ hjlt stI ⟨hPk, hPgk, hMk, hMA, hOA, hOI, hBQ, hBG⟩
      let st0 := stI.setReg "j" .nat [] (Tile.scalar j)
      refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pkAt j) (masks := mkTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPk]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMk]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right; exact ⟨hT, rfl, j, i.1.val, hjlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbgk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pgkAt j) (masks := mkTile)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPgk]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMk]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; right; exact ⟨hT, rfl, Or.inr ⟨j, i.1.val, hjlt, i.1.isLt, of_decide_eq_true hi, rfl⟩⟩)
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BC], "b_A"⟩, ⟨qDT, [BC, BK], "b_q"⟩, ⟨.real, [BK], "b_k"⟩,
               ⟨gDT, [BC, BK], "b_g"⟩, ⟨.real, [BK], "b_gk"⟩, ⟨.nat, [BC], "o_i"⟩, ⟨.nat, [], "j"⟩])
        (X := ["p_k", "p_gk", "m_k", "m_A", "o_A", "o_i", "b_q", "b_g", "j"])
        (l := [_, _])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · simp
          · simpa [st0] using hBQ
          · simp
          · simpa [st0] using hBG
          · simp
          · simpa [st0] using hOI
          · simp [st0])
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, qDT, gDT, -List.contains_eq_mem]; rfl) ?_
      intro stP hPP
      let storeOffs : Tile .nat [BC] :=
        ⟨fun i => (ibh + ik * nbh) * T * BC + (it * BT + ii * BC + i.1.val) * BC + j⟩
      refine ExecStruct.cons (ExecStruct.store_region_mask_pure (W := W) (A₀ := ALoop j) (A₁ := ALoop (j + 1))
        (S := [⟨.real, [BC], "b_A"⟩]) (offs := storeOffs) (masks := mATile)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "o_A" (by decide) .nat [BC]
          have h2 := hPP.2.2.2.2.1 "j" (by decide) .nat []
          simp [h1, h2, st0, hOA, Tile.bop, NumericDType.add, oATile, storeOffs]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BC], "b_A"⟩ (by simp))
        (by simp [opPureTotal])
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "m_A" (by decide) .bool [BC]
          simp [h1, st0, hMA]))
        (fun i hi => ⟨hT, rfl, i.1.val, j, i.1.isLt, hjlt, of_decide_eq_true hi, rfl⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨_, hr, dr, j', hdr, hj', hjS, ht, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : j' < j
            · exact Or.inl (Or.inr ⟨hT, hr, dr, j', hdr, hlt, hjS, ht, ho⟩)
            · have hjEq : j' = j := by omega
              subst hjEq
              exact Or.inr ⟨(⟨dr, hdr⟩, PUnit.unit), decide_eq_true ht, hr.symm, ho.symm⟩)) ?_
      rintro stS ⟨hrS, _, _, _⟩
      have hPkS : stS.regs .ptr [BK] "p_k" = some (pkAt j) := by
        rw [hrS, hPP.2.2.2.2.1 "p_k" (by decide)]; simpa [st0] using hPk
      have hPgkS : stS.regs .ptr [BK] "p_gk" = some (pgkAt j) := by
        rw [hrS, hPP.2.2.2.2.1 "p_gk" (by decide)]; simpa [st0] using hPgk
      refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt (j + 1)) (OpStruct.of_memFree (A := ALoop (j + 1)) (by simp [opMemFree]) (by
        simp [hPkS, Tile.ptrAdd, pkAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine (ExecStruct.assign_op (v := pgkAt (j + 1)) (OpStruct.of_memFree (A := ALoop (j + 1)) (by simp [opMemFree]) (by
        simp [hPgkS, Tile.ptrAdd, pgkAt]; funext i; apply Prod.ext <;> first | rfl | ring))).weaken (fun _ h => h) ?_
      rintro _ rfl
      refine ⟨by simp, by simp, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "m_k" (by decide)]; simpa [st0] using hMk
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "m_A" (by decide)]; simpa [st0] using hMA
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "o_A" (by decide)]; simpa [st0] using hOA
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "o_i" (by decide)]; simpa [st0] using hOI
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "b_q" (by decide)]; simpa [st0] using hBQ
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hrS, hPP.2.2.2.2.1 "b_g" (by decide)]; simpa [st0] using hBG
  · refine ExecStruct.ifThen (b := Bool.false) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hGe : T ≤ it * BT + ii * BC := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hGe])) ?_
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨trivial, fun a ha => ha.elim id (fun hw => absurd hw.1 hT)⟩)

/-- Structural opaque-FP theorem for `chunk_gla_fwd.splitOriginalKernel`.
Host launch site: `bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py:356` (`grid = (NK, NT * NC, B * H)`). -/
theorem chunkGlaFwd_split_structural (qStorage kStorage gStorage : ChunkGlaFwd.TypedOutput.Storage)
    (q k g A : RegionName) (s_k_h s_k_t : Nat) (scale : ℝ) (T K BT BC BK NC NK NT BH : Nat)
    (hNC : 0 < NC) (hSub : NC * BC ≤ BT) (s : BlockState) :
    GridStructural
      (ChunkGlaFwd.splitOriginalKernel qStorage kStorage gStorage q k g A
        s_k_h s_k_t scale T K BT BC BK NC).toAlgKernel
      ⟨[NK, NT * NC, BH]⟩
      (fun idx => chunkGlaSplitOwn A T BT BC NC BH (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGlaSplitReadDom q k g s_k_h s_k_t T K BT BC BK NC
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NT * NC, BH]⟩) (a : RegionName × Nat), chunkGlaSplitOwn A T BT BC NC BH (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = A ∧ a.2 < NK * BH * T * BC) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkGlaFwd_split_foot_inBounds A T BT BC NC NK NT BH idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
      withGridIndex_numPids_3d_2] using
      chunkGlaFwd_split_program qStorage kStorage gStorage q k g A
        s_k_h s_k_t scale T K BT BC BK NC hNC (st.withGridIndex idx)
  · rcases h₁ with ⟨_, _, dr₁, j₁, hdr₁, hj₁, ht₁, ho₁⟩
    rcases h₂ with ⟨_, _, dr₂, j₂, hdr₂, hj₂, ht₂, ho₂⟩
    have hjB1 : j₁ < BC := Nat.lt_of_lt_of_le hj₁ (Nat.min_le_left _ _)
    have hjB2 : j₂ < BC := Nat.lt_of_lt_of_le hj₂ (Nat.min_le_left _ _)
    have hsub1 : i₁.toPids 1 % NC * BC + dr₁ < BT := Nat.lt_of_lt_of_le (linear2_lt (Nat.mod_lt _ hNC) hdr₁) hSub
    have hsub2 : i₂.toPids 1 % NC * BC + dr₂ < BT := Nat.lt_of_lt_of_le (linear2_lt (Nat.mod_lt _ hNC) hdr₂) hSub
    have ht₁' : i₁.toPids 1 / NC * BT + (i₁.toPids 1 % NC * BC + dr₁) < T := by omega
    have ht₂' : i₂.toPids 1 / NC * BT + (i₂.toPids 1 % NC * BC + dr₂) < T := by omega
    have hrc1 := linear2_lt ht₁' hjB1
    have hrc2 := linear2_lt ht₂' hjB2
    have hEq : (i₁.toPids 2 + i₁.toPids 0 * BH) * (T * BC) + ((i₁.toPids 1 / NC * BT + (i₁.toPids 1 % NC * BC + dr₁)) * BC + j₁) =
        (i₂.toPids 2 + i₂.toPids 0 * BH) * (T * BC) + ((i₂.toPids 1 / NC * BT + (i₂.toPids 1 % NC * BC + dr₂)) * BC + j₂) := by
      have := ho₁.symm.trans ho₂
      linarith [mul_assoc (i₁.toPids 2 + i₁.toPids 0 * BH) T BC, mul_assoc (i₂.toPids 2 + i₂.toPids 0 * BH) T BC]
    have ⟨hkbhEq, hrem⟩ := stride2_inj hrc1 hrc2 hEq
    have hkbhEq' : i₁.toPids 0 * BH + i₁.toPids 2 = i₂.toPids 0 * BH + i₂.toPids 2 := by omega
    have ⟨h0eq, h2eq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hkbhEq'
    have ⟨hreq, _⟩ := stride2_inj hjB1 hjB2 hrem
    have ⟨hiteq, hiidr⟩ := stride2_inj hsub1 hsub2 hreq
    have ⟨hiieq, _⟩ := stride2_inj hdr₁ hdr₂ hiidr
    exact hne (grid3_ext h0eq (divmod_ext hiteq hiieq) h2eq)

/-- Owned output cells of 3D program `(i_t, i_c, i_bh)` in `chunk_gla_fwd.mergeOriginalKernel`. -/
def chunkGlaMergeOwn (A2 : RegionName) (T BT BC i_t i_c i_bh : Nat) : WriteFootprint :=
  fun a =>
    i_t * BT + i_c * BC < T ∧ a.1 = A2 ∧
    ∃ dr dc : Nat, dr < BC ∧ dc < BC ∧
      i_t * BT + i_c * BC + dr < T ∧ i_c * BC + dc < BT ∧
      a.2 = i_bh * T * BT + (i_t * BT + i_c * BC + dr) * BT + (i_c * BC + dc)

/-- Tight per-program read footprint for `chunk_gla_fwd.mergeOriginalKernel` (`A`). -/
def chunkGlaMergeReadDom (A : RegionName) (T BT BC NK BH i_t i_c i_bh : Nat) : WriteFootprint :=
  fun a =>
    i_t * BT + i_c * BC < T ∧ a.1 = A ∧
    ∃ ik dr dc : Nat, ik < NK ∧ dr < BC ∧ dc < BC ∧ i_t * BT + i_c * BC + dr < T ∧
      a.2 = (i_bh + ik * BH) * T * BC + (i_t * BT + i_c * BC + dr) * BC + dc

theorem chunkGlaFwd_merge_toAlgorithm (out_dtype : FloatDType) (A A2 : RegionName) (T BT BC NK : Nat) :
    (ChunkGlaFwd.mergeOriginalKernel out_dtype A A2 T BT BC NK).toAlgorithm? =
    Except.ok (ChunkGlaFwd.mergeOriginalKernel out_dtype A A2 T BT BC NK).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_gla_fwd.mergeOriginalKernel`. -/
theorem chunkGlaFwd_merge_foot_inBounds (A2 : RegionName) (T BT BC NC NT BH : Nat)
    (idx : GridIndex ⟨[NT, NC, BH]⟩) (a : RegionName × Nat)
    (h : chunkGlaMergeOwn A2 T BT BC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = A2 ∧ a.2 < BH * T * BT := by
  rcases h with ⟨_, hr, dr, dc, _, _, ht, hc, ho⟩
  refine ⟨hr, ?_⟩
  have h1 := linear2_lt (grid3_pid2_lt idx) (linear2_lt ht hc)
  rw [ho]; linarith [mul_assoc (idx.toPids 2) T BT, mul_assoc BH T BT]

private theorem chunkGlaFwd_merge_program (out_dtype : FloatDType) (A A2 : RegionName)
    (T BT BC NK : Nat) (s : BlockState) :
    ProgramStructural
      (ChunkGlaFwd.mergeOriginalKernel out_dtype A A2 T BT BC NK).toAlgKernel
      (chunkGlaMergeOwn A2 T BT BC (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGlaMergeReadDom A T BT BC NK (s.numPids 2) (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let it := s.pids 0
  let ic := s.pids 1
  let ibh := s.pids 2
  let nbh := s.numPids 2
  let W := chunkGlaMergeOwn A2 T BT BC it ic ibh
  let R := chunkGlaMergeReadDom A T BT BC NK nbh it ic ibh
  let AFinal : WriteFootprint := fpOr R W
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => Or.inr hw)
  change ExecStruct W R AFinal
    (ChunkGlaFwd.mergeOriginalKernel out_dtype A A2 T BT BC NK).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkGlaFwd.mergeOriginalKernel, ComputeKernel.toAlgKernel, ChunkGlaFwd.mergeSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ic) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ic]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  by_cases hT : it * BT + ic * BC < T
  · refine ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hNot : ¬ (T ≤ it * BT + ic * BC) := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hNot])) ?_
    simp only [↓reduceIte]
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar nbh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [nbh]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
    let Inv : Nat → BlockState → Prop := fun _ st =>
      (st.regs .real [BC, BC] "b_A").isSome = Bool.true ∧
      st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
      st.regs .nat [] "i_c" = some (Tile.scalar ic) ∧
      st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
      st.regs .nat [] "n_bh" = some (Tile.scalar nbh)
    refine ExecStruct.cons (ExecStruct.forRange_one (W := W) (A := fun _ => R) (Inv := Inv)
      (Nat.zero_le NK) ⟨by simp, by simp, by simp, by simp, by simp⟩ ?_) ?_
    · intro ik _ hiklt stI ⟨hbA, hIT, hIC, hIBH, hNBH⟩
      let st0 := stI.setReg "i_k" .nat [] (Tile.scalar ik)
      let bpA : BlockPtr := BlockPtr.mk A ((ibh + ik * nbh) * T * BC) [T, BC] [BC, BC] [BC, 1] [it * BT + ic * BC, 0]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpA⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, st0, hIT, hIC, hIBH, hNBH, Tile.bop, NumericDType.mul, NumericDType.add, bpA]))) ?_; rintro _ rfl
      cases hbAeq : stI.regs .real [BC, BC] "b_A" with
      | none => simp [hbAeq] at hbA
      | some vbA =>
        refine ExecStruct.hoisted_load (P := Inv (ik + 1)) [⟨.real, [BC, BC], "b_A"⟩] ?_
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp [st0, hbAeq])
          (by simp [opPureTotal])
          (fun _ _ => ⟨by simp, by simp [st0, hIT], by simp [st0, hIC], by simp [st0, hIBH], by simp [st0, hNBH]⟩)
        exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpA⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun i hi => by
            simp only [TileShape.indexToList, bpA, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
            exact ⟨hT, rfl, ik, i.1.val, i.2.1.val, hiklt, i.1.isLt, i.2.1.isLt, hi.1, by ring⟩)
    · rintro stL ⟨hbA, hIT, hIC, hIBH, _⟩
      let bpA2 : BlockPtr := BlockPtr.mk A2 (ibh * T * BT) [T, BT] [BC, BC] [BT, 1] [it * BT + ic * BC, ic * BC]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpA2⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIT, hIC, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bpA2]))) ?_; rintro _ rfl
      refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := R) (A₁ := AFinal)
        (S := [⟨.real, [BC, BC], "b_A"⟩]) (ptrs := ⟨fun _ => bpA2⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hbA)
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bpA2, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          exact ⟨hT, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA => by
          rcases hA with hR | ⟨_, hr, dr, dc, hdr, hdc, ht, hc, ho⟩
          · exact Or.inl hR
          · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
            · simp [TileShape.indexToList, bpA2, BlockPtr.inBounds_2d_offsets, ht, hc]
            · dsimp only at ho; simp [TileShape.indexToList, bpA2, BlockPtr.address_2d_offsets, ho])).weaken
        (fun _ h => h) (fun _ _ => trivial)
  · refine ExecStruct.ifThen (b := Bool.false) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      have hGe : T ≤ it * BT + ic * BC := by omega
      simp [Tile.uop, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.ge, hGe])) ?_
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨trivial, fun a ha => ha.elim id (fun hw => absurd hw.1 hT)⟩

/-- Structural opaque-FP theorem for `chunk_gla_fwd.mergeOriginalKernel`.
Host launch site: `bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py:361` (`grid = (NT, NC, B * H)`). -/
theorem chunkGlaFwd_merge_structural (out_dtype : FloatDType) (A A2 : RegionName)
    (T BT BC NK NC NT BH : Nat) (hSub : NC * BC ≤ BT) (s : BlockState) :
    GridStructural
      (ChunkGlaFwd.mergeOriginalKernel out_dtype A A2 T BT BC NK).toAlgKernel
      ⟨[NT, NC, BH]⟩
      (fun idx => chunkGlaMergeOwn A2 T BT BC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGlaMergeReadDom A T BT BC NK BH (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NT, NC, BH]⟩) (a : RegionName × Nat), chunkGlaMergeOwn A2 T BT BC (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = A2 ∧ a.2 < BH * T * BT) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkGlaFwd_merge_foot_inBounds A2 T BT BC NC NT BH idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
      withGridIndex_numPids_3d_2] using
      chunkGlaFwd_merge_program out_dtype A A2 T BT BC NK (st.withGridIndex idx)
  · rcases h₁ with ⟨_, _, dr₁, dc₁, hdr₁, hdc₁, ht₁, hc₁, ho₁⟩
    rcases h₂ with ⟨_, _, dr₂, dc₂, hdr₂, hdc₂, ht₂, hc₂, ho₂⟩
    have hsub1 : i₁.toPids 1 * BC + dr₁ < BT := Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₁) hdr₁) hSub
    have hsub2 : i₂.toPids 1 * BC + dr₂ < BT := Nat.lt_of_lt_of_le (linear2_lt (grid3_pid1_lt i₂) hdr₂) hSub
    have ht₁' : i₁.toPids 0 * BT + (i₁.toPids 1 * BC + dr₁) < T := by omega
    have ht₂' : i₂.toPids 0 * BT + (i₂.toPids 1 * BC + dr₂) < T := by omega
    have hrc1 := linear2_lt ht₁' hc₁
    have hrc2 := linear2_lt ht₂' hc₂
    have hEq : i₁.toPids 2 * (T * BT) + ((i₁.toPids 0 * BT + (i₁.toPids 1 * BC + dr₁)) * BT + (i₁.toPids 1 * BC + dc₁)) =
        i₂.toPids 2 * (T * BT) + ((i₂.toPids 0 * BT + (i₂.toPids 1 * BC + dr₂)) * BT + (i₂.toPids 1 * BC + dc₂)) := by
      have := ho₁.symm.trans ho₂
      linarith [mul_assoc (i₁.toPids 2) T BT, mul_assoc (i₂.toPids 2) T BT]
    have ⟨h2eq, hrem⟩ := stride2_inj hrc1 hrc2 hEq
    have ⟨hreq, _⟩ := stride2_inj hc₁ hc₂ hrem
    have ⟨h0eq, hicdr⟩ := stride2_inj hsub1 hsub2 hreq
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hicdr
    exact hne (grid3_ext h0eq h1eq h2eq)

/-- Owned output cells of 3D program `(i_v, i_t, i_bh)` in `chunk_gla_fwd.outputOriginalKernel` (`o`). -/
def chunkGlaOutputOwn (o : RegionName) (s_v_h s_v_t T V BT BV i_v i_t i_bh : Nat) : WriteFootprint :=
  fun a =>
    a.1 = o ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BV ∧ i_t * BT + dr < T ∧ i_v * BV + dc < V ∧
      a.2 = i_bh * s_v_h + (i_t * BT + dr) * s_v_t + (i_v * BV + dc)

/-- Tight per-program read footprint for `chunk_gla_fwd.outputOriginalKernel` (`q`, `g`, `h`, `v`, `A`). -/
def chunkGlaOutputReadDom (q v g h A : RegionName) (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BV : Nat)
    (i_v i_t i_bh : Nat) : WriteFootprint :=
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ dr ck : Nat, dr < BT ∧ i_t * BT + dr < T ∧ ck < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + dr) * s_k_t + ck
  let readG : WriteFootprint := fun a =>
    a.1 = g ∧ ∃ dr ck : Nat, dr < BT ∧ i_t * BT + dr < T ∧ ck < K ∧
      a.2 = i_bh * s_k_h + (i_t * BT + dr) * s_k_t + ck
  let readH : WriteFootprint := fun a =>
    a.1 = h ∧ ∃ ck dc : Nat, ck < K ∧ dc < BV ∧ i_v * BV + dc < V ∧
      a.2 = i_bh * s_h_h + i_t * K * V + ck * s_h_t + (i_v * BV + dc)
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BV ∧ i_t * BT + dr < T ∧ i_v * BV + dc < V ∧
      a.2 = i_bh * s_v_h + (i_t * BT + dr) * s_v_t + (i_v * BV + dc)
  let readA : WriteFootprint := fun a =>
    a.1 = A ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BT ∧ i_t * BT + dr < T ∧
      a.2 = i_bh * T * BT + (i_t * BT + dr) * BT + dc
  fpOr (fpOr (fpOr readQ readG) (fpOr readH readV)) readA

theorem chunkGlaFwd_output_toAlgorithm (queryStorage valueStorage : ChunkGlaFwd.TypedOutput.Storage)
    (gateStorage : ChunkGlaFwd.GateStorage) (dtype out_dtype : FloatDType) (q v g h o A : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t : Nat) (scale : ℝ) (T K V BT BK BV : Nat) :
    (ChunkGlaFwd.outputOriginalKernel queryStorage valueStorage gateStorage dtype out_dtype
      q v g h o A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgorithm? =
    Except.ok (ChunkGlaFwd.outputOriginalKernel queryStorage valueStorage gateStorage dtype out_dtype
      q v g h o A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgKernel := by
  cases queryStorage <;> cases valueStorage <;> cases gateStorage <;> rfl

/-- Per-kernel in-bounds write theorem for `chunk_gla_fwd.outputOriginalKernel`. -/
theorem chunkGlaFwd_output_foot_inBounds (o : RegionName) (s_v_h s_v_t T V BT BV NV NT BH : Nat)
    (hSvt : V ≤ s_v_t) (hSvh : T * s_v_t ≤ s_v_h)
    (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat)
    (h : chunkGlaOutputOwn o s_v_h s_v_t T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = o ∧ a.2 < BH * s_v_h := by
  rcases h with ⟨hr, dr, dc, _, _, ht, hv, ho⟩
  refine ⟨hr, ?_⟩
  have h1 := Nat.lt_of_lt_of_le (linear2_lt ht (Nat.lt_of_lt_of_le hv hSvt)) hSvh
  have h2 := linear2_lt (grid3_pid2_lt idx) h1
  rw [ho]; omega

set_option maxHeartbeats 12000000 in
private theorem chunkGlaFwd_output_program (queryStorage valueStorage : ChunkGlaFwd.TypedOutput.Storage)
    (gateStorage : ChunkGlaFwd.GateStorage) (dtype out_dtype : FloatDType) (q v g h o A : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t : Nat) (scale : ℝ) (T K V BT BK BV : Nat)
    (_hBK : 0 < BK) (s : BlockState) :
    ProgramStructural
      (ChunkGlaFwd.outputOriginalKernel queryStorage valueStorage gateStorage dtype out_dtype
        q v g h o A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgKernel
      (chunkGlaOutputOwn o s_v_h s_v_t T V BT BV (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkGlaOutputReadDom q v g h A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BV
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let iv := s.pids 0
  let it := s.pids 1
  let ibh := s.pids 2
  let W := chunkGlaOutputOwn o s_v_h s_v_t T V BT BV iv it ibh
  let R := chunkGlaOutputReadDom q v g h A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BV iv it ibh
  let AFinal : WriteFootprint := fpOr R W
  let qDT := glaStorageDType queryStorage
  let vDT := glaStorageDType valueStorage
  let dDT := dtype.toTileDType
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => Or.inr hw)
  cases queryStorage <;> cases valueStorage <;> cases gateStorage <;> (
  change ExecStruct W R AFinal
    (ChunkGlaFwd.outputOriginalKernel _ _ _ dtype out_dtype
      q v g h o A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgKernel.body
    s (fun _ => True)
  dsimp only [ChunkGlaFwd.outputOriginalKernel, ComputeKernel.toAlgKernel, ChunkGlaFwd.outputSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.pureBlock (S := []) (X := ["i_v", "i_t", "i_bh"]) (l := [_, _])
    (fun _ hk => by cases hk) (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  let nK := (K + BK - 1) / BK
  let Inv : Nat → BlockState → Prop := fun _ st =>
    (st.regs .real [BT, BV] "b_o").isSome = Bool.true ∧
    (st.regs .bool [BT, BT] "m_s").isSome = Bool.true ∧
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
    st.regs .nat [] "i_bh" = some (Tile.scalar ibh)
  refine ExecStruct.cons (ExecStruct.forRange_one (W := W) (A := fun _ => R) (Inv := Inv)
    (Nat.zero_le nK) ?_ ?_) ?_
  · exact ⟨hP0.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.bool, [BT, BT], "m_s"⟩ (by simp),
      by rw [hP0.2.2.2.2.1 "i_v" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "i_t" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp⟩
  · intro ik _ _ stI ⟨hBO, hMS, hIV, hIT, hIBH⟩
    let sti0 := stI.setReg "i_k" .nat [] (Tile.scalar ik)
    let bpq : BlockPtr := BlockPtr.mk q (ibh * s_k_h) [T, K] [BT, BK] [s_k_t, 1] [it * BT, ik * BK]
    let bpg : BlockPtr := BlockPtr.mk g (ibh * s_k_h) [T, K] [BT, BK] [s_k_t, 1] [it * BT, ik * BK]
    let bph : BlockPtr := BlockPtr.mk h (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpq]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpg⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpg]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIV, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; left; exact ⟨rfl, i.1.val, ik * BK + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_pureTotal (S := [⟨qDT, [BT, BK], "b_q"⟩])
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp [qDT])
      (by simp [opPureTotal, qDT]) (fun vbq1 => ?_)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbg => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpg⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpg, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; right; exact ⟨rfl, i.1.val, ik * BK + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_pureTotal (S := [⟨qDT, [BT, BK], "b_q"⟩, ⟨.real, [BT, BK], "b_g"⟩])
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; rcases hrk with rfl | rfl <;> simp [qDT])
      (by simp [opPureTotal, qDT]) (fun vbqg => ?_)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbh => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; right; left; exact ⟨rfl, ik * BK + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    -- if i_k >= 0: b_o += tl.dot(b_qg, b_h.to(b_qg.dtype))
    refine ExecStruct.ifThen (b := Bool.true) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [sti0, Tile.cop, ComparableDType.ge])) ?_
    simp only [↓reduceIte]
    refine (ExecStruct.assign_pureTotal (W := W) (A := R)
      (S := [⟨.real, [BT, BV], "b_o"⟩, ⟨qDT, [BT, BK], "b_qg"⟩, ⟨dDT, [BK, BV], "b_h"⟩])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl
        · simpa [sti0] using hBO
        · simp [qDT]
        · simp [dDT])
      (by simp [opPureTotal, qDT, dDT])).weaken (fun _ h => h) ?_
    rintro _ ⟨_, rfl⟩
    exact ⟨by simp, by simpa [sti0] using hMS, by simpa [sti0] using hIV,
      by simpa [sti0] using hIT, by simpa [sti0] using hIBH⟩
  · rintro stL ⟨hBO, hMS, hIV, hIT, hIBH⟩
    let bpv : BlockPtr := BlockPtr.mk v (ibh * s_v_h) [T, V] [BT, BV] [s_v_t, 1] [it * BT, iv * BV]
    let bpo : BlockPtr := BlockPtr.mk o (ibh * s_v_h) [T, V] [BT, BV] [s_v_t, 1] [it * BT, iv * BV]
    let bpA : BlockPtr := BlockPtr.mk A (ibh * T * BT) [T, BT] [BT, BT] [BT, 1] [it * BT, 0]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIV, hIT, hIBH, Tile.bop, NumericDType.mul, bpv]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpo⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIV, hIT, hIBH, Tile.bop, NumericDType.mul, bpo]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpA⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIT, hIBH, Tile.bop, NumericDType.mul, bpA]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; right; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbA => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpA⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpA, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hi ⊢
          right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, by ring⟩)
    refine ExecStruct.pureBlock
      (S := [⟨.bool, [BT, BT], "m_s"⟩, ⟨dDT, [BT, BT], "b_A"⟩, ⟨.real, [BT, BV], "b_o"⟩, ⟨vDT, [BT, BV], "b_v"⟩])
      (X := ["p_o"]) (l := [_, _])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl | rfl
        · simpa using hMS
        · simp [dDT]
        · simpa using hBO
        · simp [vDT])
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, dDT, vDT, -List.contains_eq_mem]; rfl) ?_
    intro stP hPP
    refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := R) (A₁ := AFinal)
      (S := [⟨.real, [BT, BV], "b_o"⟩]) (ptrs := ⟨fun _ => bpo⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        have h1 := hPP.2.2.2.2.1 "p_o" (by decide) .blockPtr [BT, BV]
        simp only [evalOp, h1]
        rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        simp))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp))
      (by simp [opPureTotal])
      (fun i hi => by
        simp only [TileShape.indexToList, bpo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq, Nat.mul_one] at hi ⊢
        exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      (fun reg o hA => by
        rcases hA with hR | ⟨hr, dr, dc, hdr, hdc, ht, hv, ho⟩
        · exact Or.inl hR
        · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
          · simp [TileShape.indexToList, bpo, BlockPtr.inBounds_2d_offsets, ht, hv]
          · dsimp only at ho; simp [TileShape.indexToList, bpo, BlockPtr.address_2d_offsets, ho])).weaken
      (fun _ h => h) (fun _ _ => trivial))

/-- Structural opaque-FP theorem for `chunk_gla_fwd.outputOriginalKernel`.
Host launch site: `bench/tritonbench_g/chunk_gla_fwd/chunk_gla_fwd.py:392` (`grid = (NV, NT, B * H)`). -/
theorem chunkGlaFwd_output_structural (queryStorage valueStorage : ChunkGlaFwd.TypedOutput.Storage)
    (gateStorage : ChunkGlaFwd.GateStorage) (dtype out_dtype : FloatDType) (q v g h o A : RegionName)
    (s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t : Nat) (scale : ℝ) (T K V BT BK BV NV NT BH : Nat)
    (hBK : 0 < BK) (hSvt : V ≤ s_v_t) (hSvh : T * s_v_t ≤ s_v_h)
    (s : BlockState) :
    GridStructural
      (ChunkGlaFwd.outputOriginalKernel queryStorage valueStorage gateStorage dtype out_dtype
        q v g h o A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV).toAlgKernel
      ⟨[NV, NT, BH]⟩
      (fun idx => chunkGlaOutputOwn o s_v_h s_v_t T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkGlaOutputReadDom q v g h A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t T K V BT BV
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat), chunkGlaOutputOwn o s_v_h s_v_t T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = o ∧ a.2 < BH * s_v_h) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkGlaFwd_output_foot_inBounds o s_v_h s_v_t T V BT BV NV NT BH hSvt hSvh idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkGlaFwd_output_program queryStorage valueStorage gateStorage dtype out_dtype
        q v g h o A s_k_h s_k_t s_v_h s_v_t s_h_h s_h_t scale T K V BT BK BV hBK (st.withGridIndex idx)
  · rcases h₁ with ⟨_, dr₁, dc₁, hdr₁, hdc₁, ht₁, hv₁, ho₁⟩
    rcases h₂ with ⟨_, dr₂, dc₂, hdr₂, hdc₂, ht₂, hv₂, ho₂⟩
    have h1 := linear2_lt ht₁ (Nat.lt_of_lt_of_le hv₁ hSvt)
    have h2 := linear2_lt ht₂ (Nat.lt_of_lt_of_le hv₂ hSvt)
    have hEq : i₁.toPids 2 * s_v_h + ((i₁.toPids 1 * BT + dr₁) * s_v_t + (i₁.toPids 0 * BV + dc₁)) =
        i₂.toPids 2 * s_v_h + ((i₂.toPids 1 * BT + dr₂) * s_v_t + (i₂.toPids 0 * BV + dc₂)) := by
      have := ho₁.symm.trans ho₂; omega
    have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le h1 hSvh) (Nat.lt_of_lt_of_le h2 hSvh) hEq
    have ⟨hteq, hveq⟩ := stride2_inj (Nat.lt_of_lt_of_le hv₁ hSvt) (Nat.lt_of_lt_of_le hv₂ hSvt) hrem
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
    have ⟨h0eq, _⟩ := stride2_inj hdc₁ hdc₂ hveq
    exact hne (grid3_ext h0eq h1eq h2eq)

end ChunkGlaFwdRow

/-! ## Row 7: `chunk_retention` (`forwardHKernel`, `forwardOKernel`, `backwardQKVKernel`, `backwardHKernel`) -/

section ChunkRetentionRow

open VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels

/-- Owned output cells of 3D program `(i_k, i_v, i_bh)` in `chunk_retention.forwardHKernel`
(`h` across all `NT` chunks, plus `final_state` when `STORE_FINAL_STATE = true`). -/
def chunkRetFwdHOwn (h final_state : RegionName) (s_h_h s_h_t K V BK BV NT : Nat)
    (STORE_FINAL_STATE : Bool) (i_k i_v i_bh : Nat) : WriteFootprint :=
  let ownH : WriteFootprint := fun a =>
    a.1 = h ∧ ∃ it : Nat, it < NT ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ i_k * BK + r < K ∧ i_v * BV + c < V ∧
        a.2 = i_bh * s_h_h + it * K * V + (i_k * BK + r) * s_h_t + (i_v * BV + c)
  let ownHt : WriteFootprint := fun a =>
    STORE_FINAL_STATE = Bool.true ∧ a.1 = final_state ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ i_k * BK + r < K ∧ i_v * BV + c < V ∧
        a.2 = i_bh * K * V + (i_k * BK + r) * V + (i_v * BV + c)
  fpOr ownH ownHt

/-- Tight per-program read footprint for `chunk_retention.forwardHKernel` (`k`, `v`, and optionally `initial_state`). -/
def chunkRetFwdHReadDom (k v initial_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT : Nat)
    (USE_INITIAL_STATE : Bool) (i_k i_v i_bh : Nat) : WriteFootprint :=
  let readInit : WriteFootprint := fun a =>
    USE_INITIAL_STATE = Bool.true ∧ a.1 = initial_state ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ i_k * BK + r < K ∧ i_v * BV + c < V ∧
        a.2 = i_bh * K * V + (i_k * BK + r) * V + (i_v * BV + c)
  let readK : WriteFootprint := fun a =>
    a.1 = k ∧ ∃ it : Nat, it < NT ∧
      ∃ r dt : Nat, r < BK ∧ dt < BT ∧ i_k * BK + r < K ∧ it * BT + dt < T ∧
        a.2 = i_bh * s_qk_h + (i_k * BK + r) * s_qk_d + (it * BT + dt) * s_qk_t
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ it : Nat, it < NT ∧
      ∃ dt c : Nat, dt < BT ∧ c < BV ∧ it * BT + dt < T ∧ i_v * BV + c < V ∧
        a.2 = i_bh * s_vo_h + (it * BT + dt) * s_vo_t + (i_v * BV + c) * s_vo_d
  fpOr (fpOr readInit readK) readV

theorem chunkRetention_forwardH_toAlgorithm (k v h initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool) :
    (ChunkRetention.Whole001.Kernels.forwardHKernel k v h initial_state final_state
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgorithm? =
    Except.ok (ChunkRetention.Whole001.Kernels.forwardHKernel k v h initial_state final_state
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention.forwardHKernel`. -/
theorem chunkRetention_forwardH_foot_inBounds (h final_state : RegionName)
    (s_h_h s_h_t K V BK BV NT NK NV BH : Nat) (STORE_FINAL_STATE : Bool)
    (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetFwdHOwn h final_state s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = h ∧ a.2 < BH * s_h_h) ∨
    (STORE_FINAL_STATE = Bool.true ∧ a.1 = final_state ∧ a.2 < BH * K * V) := by
  rcases hOwn with ⟨hr, it, hit, r, c, _, _, hk, hv, ho⟩ | ⟨hsf, hr, r, c, _, _, hk, hv, ho⟩
  · left; refine ⟨hr, ?_⟩
    have hkv := linear2_lt hk hv
    have htkv := Nat.lt_of_lt_of_le (linear2_lt hit hkv) hShh
    have htot := linear2_lt (grid3_pid2_lt idx) htkv
    rw [ho, hSht]; linarith [mul_assoc it K V]
  · right; refine ⟨hsf, hr, ?_⟩
    have htot := linear2_lt (grid3_pid2_lt idx) (linear2_lt hk hv)
    rw [ho]; linarith [mul_assoc (idx.toPids 2) K V, mul_assoc BH K V]

private theorem chunkRetention_forwardH_program (k v h initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool)
    (hH : 0 < H) (hBT : 0 < BT) (s : BlockState) :
    ProgramStructural
      (ChunkRetention.Whole001.Kernels.forwardHKernel k v h initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel
      (chunkRetFwdHOwn h final_state s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
        (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkRetFwdHReadDom k v initial_state s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT
        USE_INITIAL_STATE (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let iv := s.pids 1
  let ibh := s.pids 2
  let W := chunkRetFwdHOwn h final_state s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE ik iv ibh
  let R := chunkRetFwdHReadDom k v initial_state s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT
    USE_INITIAL_STATE ik iv ibh
  let ALoop : Nat → WriteFootprint := fun lim a =>
    R a ∨ (a.1 = h ∧ ∃ it : Nat, it < lim ∧ it < NT ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ ik * BK + r < K ∧ iv * BV + c < V ∧
        a.2 = ibh * s_h_h + it * K * V + (ik * BK + r) * s_h_t + (iv * BV + c))
  let AFinal : WriteFootprint := fpOr (ALoop NT)
    (fun a => STORE_FINAL_STATE = Bool.true ∧ a.1 = final_state ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ ik * BK + r < K ∧ iv * BV + c < V ∧
        a.2 = ibh * K * V + (ik * BK + r) * V + (iv * BV + c))
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with ⟨hr, it, hit, r, c, hrB, hcB, hk, hv, ho⟩ | hht
    · exact Or.inl (Or.inr ⟨hr, it, hit, hit, r, c, hrB, hcB, hk, hv, ho⟩)
    · exact Or.inr hht)
  change ExecStruct W R AFinal
    (ChunkRetention.Whole001.Kernels.forwardHKernel k v h initial_state final_state
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkRetention.Whole001.Kernels.forwardHKernel, ComputeKernel.toAlgKernel,
    ChunkRetention.Whole001.Kernels.forwardHSignature]
  -- Tuple: i_k, i_v, i_bh = pid(0), pid(1), pid(2).to(int64)
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  -- i_h = i_bh % H
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ((ibh % H : Nat) : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (ibh : Int)) (Tile.scalar (H : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat]))) ?_; rintro _ rfl
  -- b_b, o_i, (d_b, d_i), b_h via pureBlock
  refine ExecStruct.pureBlock (S := [⟨.int, [], "i_h"⟩]) (X := ["i_k", "i_v", "i_bh"])
    (l := [_, _, _, _])
    (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, isConstTrue, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  -- if USE_INITIAL_STATE: p_h0 = ...; b_h = load(p_h0).to(float32)
  have hIK0 : st0.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP0.2.2.2.2.1 "i_k" (by decide)]; simp
  have hIV0 : st0.regs .nat [] "i_v" = some (Tile.scalar iv) := by rw [hP0.2.2.2.2.1 "i_v" (by decide)]; simp
  have hIBH0 : st0.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp
  have hBB0 : (st0.regs .real [] "b_b").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [], "b_b"⟩ (by simp)
  have hOI0 : (st0.regs .int [BT] "o_i").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.int, [BT], "o_i"⟩ (by simp)
  have hDB0 : (st0.regs .real [] "d_b").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [], "d_b"⟩ (by simp)
  have hDI0 : (st0.regs .real [BT] "d_i").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BT], "d_i"⟩ (by simp)
  have hBH0 : (st0.regs .real [BK, BV] "b_h").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BK, BV], "b_h"⟩ (by simp)
  let Inv : Nat → BlockState → Prop := fun _ st =>
    st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧
    (st.regs .real [] "b_b").isSome = Bool.true ∧
    (st.regs .int [BT] "o_i").isSome = Bool.true ∧
    (st.regs .real [] "d_b").isSome = Bool.true ∧
    (st.regs .real [BT] "d_i").isSome = Bool.true ∧
    (st.regs .real [BK, BV] "b_h").isSome = Bool.true
  refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R) (P := Inv 0)
    (b := USE_INITIAL_STATE) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
  · cases huse : USE_INITIAL_STATE with
    | «false» =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨⟨hIK0, hIV0, hIBH0, hBB0, hOI0, hDB0, hDI0, hBH0⟩, fun _ h => h⟩
    | «true» =>
      simp only [↓reduceIte]
      let bp0 : BlockPtr := BlockPtr.mk initial_state (ibh * K * V) [K, V] [BK, BV] [V, 1] [ik * BK, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bp0⟩)
        (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, hIK0, hIV0, hIBH0, Tile.bop, NumericDType.mul, bp0]
          rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.hoisted_load (P := Inv 0) [] ?_ (fun _ h => by cases h) (by simp [opPureTotal])
        (fun _ _ => ⟨by simp [hIK0], by simp [hIV0], by simp [hIBH0], by simp [hBB0], by simp [hOI0],
          by simp [hDB0], by simp [hDI0], by simp⟩)
      exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bp0⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bp0, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; exact ⟨huse, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
  · intro st1 hInv0
    -- Loop: for i_t in range(NT)
    refine ExecStruct.cons (ExecStruct.mono_init
      (ExecStruct.forRange_one (W := W) (A := ALoop) (Inv := Inv) (Nat.zero_le NT) hInv0 ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, h0, _⟩; exact hR; omega)) ?_
    · intro it _ hit stI ⟨hIK, hIV, hIBH, hBB, hOI, hDB, hDI, hBH⟩
      let sti0 := stI.setReg "i_t" .nat [] (Tile.scalar it)
      let bpk : BlockPtr := BlockPtr.mk k (ibh * s_qk_h) [K, T] [BK, BT] [s_qk_d, s_qk_t] [ik * BK, it * BT]
      let bpv : BlockPtr := BlockPtr.mk v (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
      let bph : BlockPtr := BlockPtr.mk h (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩) (OpStruct.of_memFree (A := ALoop it) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIK, hIBH, Tile.bop, NumericDType.mul, bpk]
        rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩) (OpStruct.of_memFree (A := ALoop it) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIV, hIBH, Tile.bop, NumericDType.mul, bpv]
        rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := ALoop it) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIK, hIV, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      -- tl.store(p_h, b_h.to(...), boundary_check=(0, 1))
      refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop it) (A₁ := ALoop (it + 1))
        (S := [⟨.real, [BK, BV], "b_h"⟩]) (ptrs := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [sti0] using hBH)
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; exact ⟨rfl, it, hit, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨hr, it', hit', hitN, r, c, hrB, hcB, hk, hv, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : it' < it
            · exact Or.inl (Or.inr ⟨hr, it', hlt, hitN, r, c, hrB, hcB, hk, hv, ho⟩)
            · have hEq : it' = it := by omega
              subst hEq
              refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, hk, hv]
              · dsimp only at ho; simp [TileShape.indexToList, bph, BlockPtr.address_2d_offsets, ho])) ?_
      rintro stS ⟨hrS, _, _, _⟩
      -- b_k = load(p_k), b_v = load(p_v)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS]))
          (fun i hi => by
            simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; left; right; exact ⟨rfl, it, hit, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS]))
          (fun i hi => by
            simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; right; exact ⟨rfl, it, hit, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      -- if i_t == NT - 1 and (T % BT) != 0: d_b = ...; d_i = ...
      have hNT1 : 1 ≤ NT := by omega
      have hBTne : BT ≠ 0 := by omega
      refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := ALoop (it + 1)) (A₁ := ALoop (it + 1))
        (P := fun st => Inv (it + 1) st ∧ (st.regs .real [BK, BT] "b_k").isSome = Bool.true ∧
          (st.regs .real [BT, BV] "b_v").isSome = Bool.true)
        (b := decide (it = NT - 1) && decide (T % BT ≠ 0))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [evalOp, hrS, sti0, hNT1, hBTne, Tile.bop, Tile.cop, NumericDType.sub,
            ComparableDType.ge, ComparableDType.eq, ComparableDType.ne, IntegralDType.mod])) ?_) ?_
      · by_cases hTail : (decide (it = NT - 1) && decide (T % BT ≠ 0)) = Bool.true
        · simp only [hTail, ↓reduceIte]
          refine (pureBlockOk_sound W (ALoop (it + 1)) ["i_k", "i_v", "i_bh", "b_b", "o_i", "b_h", "b_k", "b_v"]
            [_, _] [⟨.real, [], "b_b"⟩, ⟨.int, [BT], "o_i"⟩] _ _
            (fun rk hrk => by
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
              rcases hrk with rfl | rfl
              · simpa [hrS, sti0] using hBB
              · simpa [hrS, sti0] using hOI)
            (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl)).weaken (fun _ h => h) ?_
          intro stT hPT
          exact ⟨⟨by rw [hPT.2.2.2.2.1 "i_k" (by decide)]; simpa [hrS, sti0] using hIK,
            by rw [hPT.2.2.2.2.1 "i_v" (by decide)]; simpa [hrS, sti0] using hIV,
            by rw [hPT.2.2.2.2.1 "i_bh" (by decide)]; simpa [hrS, sti0] using hIBH,
            by rw [hPT.2.2.2.2.1 "b_b" (by decide)]; simpa [hrS, sti0] using hBB,
            by rw [hPT.2.2.2.2.1 "o_i" (by decide)]; simpa [hrS, sti0] using hOI,
            hPT.2.2.2.2.2 ⟨.real, [], "d_b"⟩ (by simp),
            hPT.2.2.2.2.2 ⟨.real, [BT], "d_i"⟩ (by simp),
            by rw [hPT.2.2.2.2.1 "b_h" (by decide)]; simpa [hrS, sti0] using hBH⟩,
            by rw [hPT.2.2.2.2.1 "b_k" (by decide)]; simp,
            by rw [hPT.2.2.2.2.1 "b_v" (by decide)]; simp⟩
        · simp only [hTail, ↓reduceIte]
          exact ⟨⟨⟨by simpa [hrS, sti0] using hIK, by simpa [hrS, sti0] using hIV,
            by simpa [hrS, sti0] using hIBH, by simpa [hrS, sti0] using hBB,
            by simpa [hrS, sti0] using hOI, by simpa [hrS, sti0] using hDB,
            by simpa [hrS, sti0] using hDI, by simpa [hrS, sti0] using hBH⟩,
            by simp, by simp⟩, fun _ h => h⟩
      · rintro stT ⟨⟨hIKt, hIVt, hIBHt, hBBt, hOIt, hDBt, hDIt, hBHt⟩, hBKt, hBVt⟩
        -- b_h = d_b * b_h + dot(b_k, (b_v * d_i[:, None]).to(b_k.dtype))
        refine (ExecStruct.assign_pureTotal (W := W) (A := ALoop (it + 1))
          (S := [⟨.real, [], "d_b"⟩, ⟨.real, [BK, BV], "b_h"⟩, ⟨.real, [BK, BT], "b_k"⟩,
            ⟨.real, [BT, BV], "b_v"⟩, ⟨.real, [BT], "d_i"⟩])
          (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl | rfl | rfl <;> assumption)
          (by simp [opPureTotal])).weaken (fun _ h => h) ?_
        rintro _ ⟨_, rfl⟩
        exact ⟨by simp [hIKt], by simp [hIVt], by simp [hIBHt], by simp [hBBt], by simp [hOIt],
          by simp [hDBt], by simp [hDIt], by simp⟩
    · rintro stL ⟨hIK, hIV, hIBH, _, _, _, _, hBH⟩
      -- if STORE_FINAL_STATE: p_ht = ...; tl.store(p_ht, b_h.to(...), boundary_check=(0, 1))
      refine ExecStruct.ifThen (W := W) (A₀ := ALoop NT) (A₁ := AFinal) (P := fun _ => True)
        (b := STORE_FINAL_STATE) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_
      cases hsf : STORE_FINAL_STATE with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact ⟨trivial, fun a ha => ha.elim id (fun h => by simp [hsf] at h)⟩
      | «true» =>
        simp only [↓reduceIte]
        let bpht : BlockPtr := BlockPtr.mk final_state (ibh * K * V) [K, V] [BK, BV] [V, 1] [ik * BK, iv * BV]
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpht⟩)
          (OpStruct.of_memFree (A := ALoop NT) (by simp [opMemFree, opMemFreeList]) (by
            simp [evalOp, hIK, hIV, hIBH, Tile.bop, NumericDType.mul, bpht]
            rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
        refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop NT) (A₁ := AFinal)
          (S := [⟨.real, [BK, BV], "b_h"⟩]) (ptrs := ⟨fun _ => bpht⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hBH)
          (by simp [opPureTotal])
          (fun i hi => by
            simp only [TileShape.indexToList, bpht, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.mul_one] at hi ⊢
            right; exact ⟨hsf, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
          (fun reg o hA => by
            rcases hA with hL | ⟨_, hr, r, c, hrB, hcB, hk, hv, ho⟩
            · exact Or.inl hL
            · refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bpht, BlockPtr.inBounds_2d_offsets, hk, hv]
              · dsimp only at ho; simp [TileShape.indexToList, bpht, BlockPtr.address_2d_offsets, ho])).weaken
          (fun _ h => h) (fun _ _ => trivial)

/-- Structural opaque-FP theorem for `chunk_retention.forwardHKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention/chunk_retention.py:366` (`grid = (NK, NV, B * H)`). -/
theorem chunkRetention_forwardH_structural (k v h initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT NK NV BH : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool)
    (hH : 0 < H) (hBT : 0 < BT) (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (hDisjOut : STORE_FINAL_STATE = Bool.true → h ≠ final_state)
    (s : BlockState) :
    GridStructural
      (ChunkRetention.Whole001.Kernels.forwardHKernel k v h initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel
      ⟨[NK, NV, BH]⟩
      (fun idx => chunkRetFwdHOwn h final_state s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetFwdHReadDom k v initial_state s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        T K V BT BK BV NT USE_INITIAL_STATE (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat), chunkRetFwdHOwn h final_state s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = h ∧ a.2 < BH * s_h_h) ∨
      (STORE_FINAL_STATE = Bool.true ∧ a.1 = final_state ∧ a.2 < BH * K * V)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkRetention_forwardH_foot_inBounds h final_state s_h_h s_h_t K V BK BV NT NK NV BH
      STORE_FINAL_STATE hSht hShh idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkRetention_forwardH_program k v h initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
        USE_INITIAL_STATE STORE_FINAL_STATE hH hBT (st.withGridIndex idx)
  · rcases h₁ with ⟨hr₁, it₁, hit₁, r₁, c₁, hrB₁, hcB₁, hk₁, hv₁, ho₁⟩ | ⟨hsf, hr₁, r₁, c₁, hrB₁, hcB₁, hk₁, hv₁, ho₁⟩ <;>
    rcases h₂ with ⟨hr₂, it₂, hit₂, r₂, c₂, hrB₂, hcB₂, hk₂, hv₂, ho₂⟩ | ⟨hsf₂, hr₂, r₂, c₂, hrB₂, hcB₂, hk₂, hv₂, ho₂⟩
    · have hkv1 := linear2_lt hk₁ hv₁
      have hkv2 := linear2_lt hk₂ hv₂
      have htkv1 := Nat.lt_of_lt_of_le (linear2_lt hit₁ hkv1) hShh
      have htkv2 := Nat.lt_of_lt_of_le (linear2_lt hit₂ hkv2) hShh
      have hEq : i₁.toPids 2 * s_h_h + (it₁ * (K * V) + ((i₁.toPids 0 * BK + r₁) * V + (i₁.toPids 1 * BV + c₁))) =
          i₂.toPids 2 * s_h_h + (it₂ * (K * V) + ((i₂.toPids 0 * BK + r₂) * V + (i₂.toPids 1 * BV + c₂))) := by
        have := ho₁.symm.trans ho₂; rw [hSht] at this
        linarith [mul_assoc it₁ K V, mul_assoc it₂ K V]
      have ⟨h2eq, hrem⟩ := stride2_inj htkv1 htkv2 hEq
      have ⟨_, hkvEq⟩ := stride2_inj hkv1 hkv2 hrem
      have ⟨hkeq, hveq⟩ := stride2_inj hv₁ hv₂ hkvEq
      have ⟨h0eq, _⟩ := stride2_inj hrB₁ hrB₂ hkeq
      have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDisjOut hsf₂ (hr₁.symm.trans hr₂)
    · exact hDisjOut hsf (hr₂.symm.trans hr₁)
    · have hkv1 := linear2_lt hk₁ hv₁
      have hkv2 := linear2_lt hk₂ hv₂
      have hEq : i₁.toPids 2 * (K * V) + ((i₁.toPids 0 * BK + r₁) * V + (i₁.toPids 1 * BV + c₁)) =
          i₂.toPids 2 * (K * V) + ((i₂.toPids 0 * BK + r₂) * V + (i₂.toPids 1 * BV + c₂)) := by
        have := ho₁.symm.trans ho₂
        linarith [mul_assoc (i₁.toPids 2) K V, mul_assoc (i₂.toPids 2) K V]
      have ⟨h2eq, hkvEq⟩ := stride2_inj hkv1 hkv2 hEq
      have ⟨hkeq, hveq⟩ := stride2_inj hv₁ hv₂ hkvEq
      have ⟨h0eq, _⟩ := stride2_inj hrB₁ hrB₂ hkeq
      have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)

/-- Owned output cells of 3D program `(i_v, i_t, i_bh)` in `chunk_retention.forwardOKernel`. -/
def chunkRetFwdOOwn (o : RegionName) (s_vo_h s_vo_t s_vo_d T V BT BV i_v i_t i_bh : Nat) :
    WriteFootprint :=
  fun a =>
    a.1 = o ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BV ∧ i_t * BT + dr < T ∧ i_v * BV + dc < V ∧
      a.2 = i_bh * s_vo_h + (i_t * BT + dr) * s_vo_t + (i_v * BV + dc) * s_vo_d

/-- Tight per-program read footprint for `chunk_retention.forwardOKernel` (`q`, `k`, `h`, `v`). -/
def chunkRetFwdOReadDom (q k v h : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BV i_v i_t i_bh : Nat) :
    WriteFootprint :=
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ dr ck : Nat, dr < BT ∧ i_t * BT + dr < T ∧ ck < K ∧
      a.2 = i_bh * s_qk_h + (i_t * BT + dr) * s_qk_t + ck * s_qk_d
  let readK : WriteFootprint := fun a =>
    a.1 = k ∧ ∃ ck dr : Nat, ck < K ∧ dr < BT ∧ i_t * BT + dr < T ∧
      a.2 = i_bh * s_qk_h + ck * s_qk_d + (i_t * BT + dr) * s_qk_t
  let readH : WriteFootprint := fun a =>
    a.1 = h ∧ ∃ ck dc : Nat, ck < K ∧ dc < BV ∧ i_v * BV + dc < V ∧
      a.2 = i_bh * s_h_h + i_t * K * V + ck * s_h_t + (i_v * BV + dc)
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BV ∧ i_t * BT + dr < T ∧ i_v * BV + dc < V ∧
      a.2 = i_bh * s_vo_h + (i_t * BT + dr) * s_vo_t + (i_v * BV + dc) * s_vo_d
  fpOr (fpOr readQ readK) (fpOr readH readV)

theorem chunkRetention_forwardO_toAlgorithm (q k v h o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV : Nat) :
    (ChunkRetention.Whole001.Kernels.forwardOKernel q k v h o
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgorithm? =
    Except.ok (ChunkRetention.Whole001.Kernels.forwardOKernel q k v h o
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention.forwardOKernel`. -/
theorem chunkRetention_forwardO_foot_inBounds (o : RegionName) (s_vo_h s_vo_t s_vo_d T V BT BV NV NT BH : Nat)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = o ∧ a.2 < BH * s_vo_h := by
  rcases hOwn with ⟨hr, dr, dc, _, _, ht, hv, ho⟩
  refine ⟨hr, ?_⟩
  have h1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hv hSvd) hSvt
  have h2 := Nat.lt_of_lt_of_le (linear2_lt ht h1) hSvh
  have h3 := linear2_lt (grid3_pid2_lt idx) h2
  rw [ho]; omega

private theorem chunkRetention_forwardO_program (q k v h o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV : Nat) (hH : 0 < H) (_hBK : 0 < BK) (s : BlockState) :
    ProgramStructural
      (ChunkRetention.Whole001.Kernels.forwardOKernel q k v h o
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgKernel
      (chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkRetFwdOReadDom q k v h s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BV
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let iv := s.pids 0
  let it := s.pids 1
  let ibh := s.pids 2
  let W := chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV iv it ibh
  let R := chunkRetFwdOReadDom q k v h s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BV iv it ibh
  let AFinal : WriteFootprint := fpOr R W
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => Or.inr hw)
  change ExecStruct W R AFinal
    (ChunkRetention.Whole001.Kernels.forwardOKernel q k v h o
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgKernel.body
    s (fun _ => True)
  dsimp only [ChunkRetention.Whole001.Kernels.forwardOKernel, ComputeKernel.toAlgKernel,
    ChunkRetention.Whole001.Kernels.forwardOSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ((ibh % H : Nat) : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (ibh : Int)) (Tile.scalar (H : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat]))) ?_; rintro _ rfl
  -- b_b, o_i, d_i, m_s, d_s, b_o, b_s via pureBlock
  refine ExecStruct.pureBlock (S := [⟨.int, [], "i_h"⟩]) (X := ["i_v", "i_t", "i_bh"])
    (l := [_, _, _, _, _, _, _])
    (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  let nK := (K + BK - 1) / BK
  let Inv : Nat → BlockState → Prop := fun _ st =>
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
    st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧
    (st.regs .real [BT] "d_i").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "d_s").isSome = Bool.true ∧
    (st.regs .real [BT, BV] "b_o").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "b_s").isSome = Bool.true
  refine ExecStruct.cons (ExecStruct.forRange_one (W := W) (A := fun _ => R) (Inv := Inv)
    (Nat.zero_le nK) ?_ ?_) ?_
  · exact ⟨by rw [hP0.2.2.2.2.1 "i_v" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "i_t" (by decide)]; simp,
      by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp,
      hP0.2.2.2.2.2 ⟨.real, [BT], "d_i"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [BT, BT], "d_s"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp),
      hP0.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp)⟩
  · intro ik _ _ stI ⟨hIV, hIT, hIBH, hDI, hDS, hBO, hBS⟩
    let sti0 := stI.setReg "i_k" .nat [] (Tile.scalar ik)
    let bpq : BlockPtr := BlockPtr.mk q (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
    let bpk : BlockPtr := BlockPtr.mk k (ibh * s_qk_h) [K, T] [BK, BT] [s_qk_d, s_qk_t] [ik * BK, it * BT]
    let bph : BlockPtr := BlockPtr.mk h (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpq]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpk]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIV, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]
      rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; left; exact ⟨rfl, i.1.val, ik * BK + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; right; exact ⟨rfl, ik * BK + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbh => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          right; left; exact ⟨rfl, ik * BK + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    refine (pureBlockOk_sound W R ["i_v", "i_t", "i_bh", "d_i", "d_s"] [_, _]
      [⟨.real, [BT, BV], "b_o"⟩, ⟨.real, [BT, BT], "b_s"⟩, ⟨.real, [BT], "d_i"⟩,
       ⟨.real, [BT, BK], "b_q"⟩, ⟨.real, [BK, BT], "b_k"⟩, ⟨.real, [BK, BV], "b_h"⟩] _ _
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl
        · simpa [sti0] using hBO
        · simpa [sti0] using hBS
        · simpa [sti0] using hDI
        · simp
        · simp
        · simp)
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl)).weaken (fun _ h => h) ?_
    intro stE hPE
    exact ⟨by rw [hPE.2.2.2.2.1 "i_v" (by decide)]; simpa [sti0] using hIV,
      by rw [hPE.2.2.2.2.1 "i_t" (by decide)]; simpa [sti0] using hIT,
      by rw [hPE.2.2.2.2.1 "i_bh" (by decide)]; simpa [sti0] using hIBH,
      by rw [hPE.2.2.2.2.1 "d_i" (by decide)]; simpa [sti0] using hDI,
      by rw [hPE.2.2.2.2.1 "d_s" (by decide)]; simpa [sti0] using hDS,
      hPE.2.2.2.2.2 ⟨.real, [BT, BV], "b_o"⟩ (by simp),
      hPE.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp)⟩
  · rintro stL ⟨hIV, hIT, hIBH, _, hDS, hBO, hBS⟩
    -- b_s *= d_s; p_v; b_v; b_o; p_o; store p_o
    refine ExecStruct.cons_assign_pureTotal (S := [⟨.real, [BT, BT], "b_s"⟩, ⟨.real, [BT, BT], "d_s"⟩])
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; rcases hrk with rfl | rfl <;> assumption)
      (by simp [opPureTotal]) (fun vbs1 => ?_)
    let bpv : BlockPtr := BlockPtr.mk v (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
    let bpo : BlockPtr := BlockPtr.mk o (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIV, hIT, hIBH, Tile.bop, NumericDType.mul, bpv]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          right; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_pureTotal
      (S := [⟨.real, [BT, BV], "b_o"⟩, ⟨.real, [BT, BT], "b_s"⟩, ⟨.real, [BT, BV], "b_v"⟩])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl
        · simpa using hBO
        · simp
        · simp)
      (by simp [opPureTotal]) (fun vbo1 => ?_)
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpo⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIV, hIT, hIBH, Tile.bop, NumericDType.mul, bpo]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := R) (A₁ := AFinal)
      (S := [⟨.real, [BT, BV], "b_o"⟩]) (ptrs := ⟨fun _ => bpo⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
      (by simp [opPureTotal])
      (fun i hi => by
        simp only [TileShape.indexToList, bpo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq] at hi ⊢
        exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      (fun reg off hA => by
        rcases hA with hR | ⟨hr, dr, dc, hdr, hdc, ht, hv, ho⟩
        · exact Or.inl hR
        · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
          · simp [TileShape.indexToList, bpo, BlockPtr.inBounds_2d_offsets, ht, hv]
          · dsimp only at ho; simp [TileShape.indexToList, bpo, BlockPtr.address_2d_offsets, ho])).weaken
      (fun _ h => h) (fun _ _ => trivial)

/-- Structural opaque-FP theorem for `chunk_retention.forwardOKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention/chunk_retention.py:374` (`grid = (NV, NT, B * H)`). -/
theorem chunkRetention_forwardO_structural (q k v h o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NV NT BH : Nat)
    (hH : 0 < H) (hBK : 0 < BK) (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (s : BlockState) :
    GridStructural
      (ChunkRetention.Whole001.Kernels.forwardOKernel q k v h o
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgKernel
      ⟨[NV, NT, BH]⟩
      (fun idx => chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetFwdOReadDom q k v h s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t
        T K V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat), chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = o ∧ a.2 < BH * s_vo_h) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkRetention_forwardO_foot_inBounds o s_vo_h s_vo_t s_vo_d T V BT BV NV NT BH
      hSvd hSvt hSvh idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkRetention_forwardO_program q k v h o
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV hH hBK (st.withGridIndex idx)
  · rcases h₁ with ⟨_, dr₁, dc₁, hdr₁, hdc₁, ht₁, hv₁, ho₁⟩
    rcases h₂ with ⟨_, dr₂, dc₂, hdr₂, hdc₂, ht₂, hv₂, ho₂⟩
    have hvLt1 : (i₁.toPids 0 * BV + dc₁) * s_vo_d < s_vo_t :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hv₁ hSvd) hSvt
    have hvLt2 : (i₂.toPids 0 * BV + dc₂) * s_vo_d < s_vo_t :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hv₂ hSvd) hSvt
    have h1 := Nat.lt_of_lt_of_le (linear2_lt ht₁ hvLt1) hSvh
    have h2 := Nat.lt_of_lt_of_le (linear2_lt ht₂ hvLt2) hSvh
    have hEq : i₁.toPids 2 * s_vo_h + ((i₁.toPids 1 * BT + dr₁) * s_vo_t + (i₁.toPids 0 * BV + dc₁) * s_vo_d) =
        i₂.toPids 2 * s_vo_h + ((i₂.toPids 1 * BT + dr₂) * s_vo_t + (i₂.toPids 0 * BV + dc₂) * s_vo_d) := by
      have := ho₁.symm.trans ho₂; omega
    have ⟨h2eq, hrem⟩ := stride2_inj h1 h2 hEq
    have ⟨hteq, hvMulEq⟩ := stride2_inj hvLt1 hvLt2 hrem
    have hveq := Nat.eq_of_mul_eq_mul_right hSvd hvMulEq
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
    have ⟨h0eq, _⟩ := stride2_inj hdc₁ hdc₂ hveq
    exact hne (grid3_ext h0eq h1eq h2eq)

/-- Owned output cells of 3D program `(i_k, i_t, i_bh)` in `chunk_retention.backwardQKVKernel`
and `chunk_retention_ops.backwardQKVKernel` (`dq`, `dk`, and `dv`). -/
def chunkRetBwdQKVOwn (dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH : Nat)
    (i_k i_t i_bh : Nat) : WriteFootprint :=
  let ownDq : WriteFootprint := fun a =>
    a.1 = dq ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_qk_h + (i_t * BT + dr) * s_qk_t + (i_k * BK + dc) * s_qk_d
  let ownDk : WriteFootprint := fun a =>
    a.1 = dk ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_qk_h + (i_t * BT + dr) * s_qk_t + (i_k * BK + dc) * s_qk_d
  let ownDv : WriteFootprint := fun a =>
    a.1 = dv ∧ ∃ dr cv : Nat, dr < BT ∧ i_t * BT + dr < T ∧ cv < V ∧
      a.2 = (i_k * BH + i_bh) * s_vo_h + (i_t * BT + dr) * s_vo_t + cv * s_vo_d
  fpOr (fpOr ownDq ownDk) ownDv

/-- Tight per-program read footprint for `chunk_retention` / `chunk_retention_ops` `backwardQKVKernel`
across its 6 input regions (`q`, `k`, `v`, `do`, `h`, `dh`), as a balanced binary `fpOr` tree. -/
def chunkRetBwdQKVReadDom (q k v h «do» dh : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BK : Nat)
    (i_k i_t i_bh : Nat) : WriteFootprint :=
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ dc dr : Nat, dc < BK ∧ dr < BT ∧ i_k * BK + dc < K ∧ i_t * BT + dr < T ∧
      a.2 = i_bh * s_qk_h + (i_k * BK + dc) * s_qk_d + (i_t * BT + dr) * s_qk_t
  let readK : WriteFootprint := fun a =>
    a.1 = k ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ i_t * BT + dr < T ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_qk_h + (i_t * BT + dr) * s_qk_t + (i_k * BK + dc) * s_qk_d
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ dr cv : Nat, dr < BT ∧ i_t * BT + dr < T ∧ cv < V ∧
      a.2 = i_bh * s_vo_h + (i_t * BT + dr) * s_vo_t + cv * s_vo_d
  let readDo : WriteFootprint := fun a =>
    a.1 = «do» ∧ ∃ dr cv : Nat, dr < BT ∧ i_t * BT + dr < T ∧ cv < V ∧
      a.2 = i_bh * s_vo_h + (i_t * BT + dr) * s_vo_t + cv * s_vo_d
  let readH : WriteFootprint := fun a =>
    a.1 = h ∧ ∃ cv dc : Nat, cv < V ∧ dc < BK ∧ i_k * BK + dc < K ∧
      a.2 = i_bh * s_h_h + i_t * K * V + cv + (i_k * BK + dc) * s_h_t
  let readDh : WriteFootprint := fun a =>
    a.1 = dh ∧ ∃ dc cv : Nat, dc < BK ∧ i_k * BK + dc < K ∧ cv < V ∧
      a.2 = i_bh * s_h_h + i_t * K * V + (i_k * BK + dc) * s_h_t + cv
  fpOr (fpOr (fpOr readQ readK) (fpOr readV readDo)) (fpOr readH readDh)

theorem chunkRetention_backwardQKV_toAlgorithm (q k v h «do» dh dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) :
    (ChunkRetention.Whole001.Kernels.backwardQKVKernel q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgorithm? =
    Except.ok (ChunkRetention.Whole001.Kernels.backwardQKVKernel q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention` / `chunk_retention_ops` `backwardQKVKernel`. -/
theorem chunkRetention_backwardQKV_foot_inBounds (dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK NK NT BH : Nat)
    (hSqkd : 0 < s_qk_d) (hSqkt : K * s_qk_d ≤ s_qk_t) (hSqkh : T * s_qk_t ≤ s_qk_h)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (idx : GridIndex ⟨[NK, NT, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = dq ∧ a.2 < BH * s_qk_h) ∨
    (a.1 = dk ∧ a.2 < BH * s_qk_h) ∨
    (a.1 = dv ∧ a.2 < NK * BH * s_vo_h) := by
  rcases hOwn with (⟨hr, dr, dc, _, _, ht, hk, ho⟩ | ⟨hr, dr, dc, _, _, ht, hk, ho⟩) | ⟨hr, dr, cv, _, ht, hv, ho⟩
  · left; refine ⟨hr, ?_⟩
    have h1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk hSqkd) hSqkt
    have h2 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt ht h1) hSqkh)
    rw [ho]; omega
  · right; left; refine ⟨hr, ?_⟩
    have h1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk hSqkd) hSqkt
    have h2 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt ht h1) hSqkh)
    rw [ho]; omega
  · right; right; refine ⟨hr, ?_⟩
    have h1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hv hSvd) hSvt
    have h2 := linear2_lt (linear2_lt (grid3_pid0_lt idx) (grid3_pid2_lt idx))
      (Nat.lt_of_lt_of_le (linear2_lt ht h1) hSvh)
    rw [ho]; linarith [mul_assoc NK BH s_vo_h]

private theorem chunkRetention_backwardQKV_disjoint (dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK NK NT BH : Nat)
    (hSqkd : 0 < s_qk_d) (hSqkt : K * s_qk_d ≤ s_qk_t) (hSqkh : T * s_qk_t ≤ s_qk_h)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (hDqDk : dq ≠ dk) (hDqDv : dq ≠ dv) (hDkDv : dk ≠ dv) :
    ∀ (i₁ i₂ : GridIndex ⟨[NK, NT, BH]⟩), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
          (i₁.toPids 0) (i₁.toPids 1) (i₁.toPids 2))
        (chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
          (i₂.toPids 0) (i₂.toPids 1) (i₂.toPids 2)) := by
  intro i₁ i₂ hne a h₁ h₂
  rcases h₁ with (⟨hr₁, dr₁, dc₁, hdr₁, hdc₁, ht₁, hk₁, ho₁⟩ | ⟨hr₁, dr₁, dc₁, hdr₁, hdc₁, ht₁, hk₁, ho₁⟩) | ⟨hr₁, dr₁, cv₁, hdr₁, ht₁, hv₁, ho₁⟩ <;>
  rcases h₂ with (⟨hr₂, dr₂, dc₂, hdr₂, hdc₂, ht₂, hk₂, ho₂⟩ | ⟨hr₂, dr₂, dc₂, hdr₂, hdc₂, ht₂, hk₂, ho₂⟩) | ⟨hr₂, dr₂, cv₂, hdr₂, ht₂, hv₂, ho₂⟩
  · have hkLt1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk₁ hSqkd) hSqkt
    have hkLt2 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk₂ hSqkd) hSqkt
    have hEq : i₁.toPids 2 * s_qk_h + ((i₁.toPids 1 * BT + dr₁) * s_qk_t + (i₁.toPids 0 * BK + dc₁) * s_qk_d) =
        i₂.toPids 2 * s_qk_h + ((i₂.toPids 1 * BT + dr₂) * s_qk_t + (i₂.toPids 0 * BK + dc₂) * s_qk_d) := by
      have := ho₁.symm.trans ho₂; omega
    have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hkLt1) hSqkh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hkLt2) hSqkh) hEq
    have ⟨hteq, hkMul⟩ := stride2_inj hkLt1 hkLt2 hrem
    have hkeq := Nat.eq_of_mul_eq_mul_right hSqkd hkMul
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
    have ⟨h0eq, _⟩ := stride2_inj hdc₁ hdc₂ hkeq
    exact hne (grid3_ext h0eq h1eq h2eq)
  · exact hDqDk (hr₁.symm.trans hr₂)
  · exact hDqDv (hr₁.symm.trans hr₂)
  · exact hDqDk (hr₂.symm.trans hr₁)
  · have hkLt1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk₁ hSqkd) hSqkt
    have hkLt2 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk₂ hSqkd) hSqkt
    have hEq : i₁.toPids 2 * s_qk_h + ((i₁.toPids 1 * BT + dr₁) * s_qk_t + (i₁.toPids 0 * BK + dc₁) * s_qk_d) =
        i₂.toPids 2 * s_qk_h + ((i₂.toPids 1 * BT + dr₂) * s_qk_t + (i₂.toPids 0 * BK + dc₂) * s_qk_d) := by
      have := ho₁.symm.trans ho₂; omega
    have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hkLt1) hSqkh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hkLt2) hSqkh) hEq
    have ⟨hteq, hkMul⟩ := stride2_inj hkLt1 hkLt2 hrem
    have hkeq := Nat.eq_of_mul_eq_mul_right hSqkd hkMul
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
    have ⟨h0eq, _⟩ := stride2_inj hdc₁ hdc₂ hkeq
    exact hne (grid3_ext h0eq h1eq h2eq)
  · exact hDkDv (hr₁.symm.trans hr₂)
  · exact hDqDv (hr₂.symm.trans hr₁)
  · exact hDkDv (hr₂.symm.trans hr₁)
  · have hvLt1 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hv₁ hSvd) hSvt
    have hvLt2 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hv₂ hSvd) hSvt
    have hEq : (i₁.toPids 0 * BH + i₁.toPids 2) * s_vo_h + ((i₁.toPids 1 * BT + dr₁) * s_vo_t + cv₁ * s_vo_d) =
        (i₂.toPids 0 * BH + i₂.toPids 2) * s_vo_h + ((i₂.toPids 1 * BT + dr₂) * s_vo_t + cv₂ * s_vo_d) := by
      have := ho₁.symm.trans ho₂; omega
    have ⟨hkbhEq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hvLt1) hSvh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hvLt2) hSvh) hEq
    have ⟨h0eq, h2eq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hkbhEq
    have ⟨hteq, _⟩ := stride2_inj hvLt1 hvLt2 hrem
    have ⟨h1eq, _⟩ := stride2_inj hdr₁ hdr₂ hteq
    exact hne (grid3_ext h0eq h1eq h2eq)

private theorem chunkRetention_backwardQKV_program (q k v h «do» dh dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) (hH : 0 < H) (hBT : 0 < BT) (hBV : 0 < BV) (hNT1 : 1 ≤ NT)
    (s : BlockState) :
    ProgramStructural
      (ChunkRetention.Whole001.Kernels.backwardQKVKernel q k v h «do» dh dq dk dv
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel
      (chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK (s.numPids 2)
        (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkRetBwdQKVReadDom q k v h «do» dh s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BK
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let it := s.pids 1
  let ibh := s.pids 2
  let nbh := s.numPids 2
  let W := chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK nbh ik it ibh
  let R := chunkRetBwdQKVReadDom q k v h «do» dh s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BK ik it ibh
  let nV := (V + BV - 1) / BV
  let ALoop : Nat → WriteFootprint := fun lim a =>
    R a ∨ (a.1 = dv ∧ ∃ iv : Nat, iv < lim ∧ iv < nV ∧
      ∃ dr dc : Nat, dr < BT ∧ dc < BV ∧ it * BT + dr < T ∧ iv * BV + dc < V ∧
        a.2 = (ik * nbh + ibh) * s_vo_h + (it * BT + dr) * s_vo_t + (iv * BV + dc) * s_vo_d)
  let ADq : WriteFootprint := fpOr (ALoop nV)
    (fun a => a.1 = dq ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ it * BT + dr < T ∧ ik * BK + dc < K ∧
      a.2 = ibh * s_qk_h + (it * BT + dr) * s_qk_t + (ik * BK + dc) * s_qk_d)
  let AFinal : WriteFootprint := fpOr ADq
    (fun a => a.1 = dk ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ it * BT + dr < T ∧ ik * BK + dc < K ∧
      a.2 = ibh * s_qk_h + (it * BT + dr) * s_qk_t + (ik * BK + dc) * s_qk_d)
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with (hDq | hDk) | ⟨hr, dr, cv, hdr, ht, hv, ho⟩
    · exact Or.inl (Or.inr hDq)
    · exact Or.inr hDk
    · have hiv : cv / BV < nV := by
        have h1 : cv / BV * BV ≤ cv := Nat.div_mul_le_self cv BV
        have h2 : cv / BV * BV + BV ≤ V + BV - 1 := by omega
        have h3 : (cv / BV + 1) * BV ≤ V + BV - 1 := by rw [Nat.add_mul, Nat.one_mul]; exact h2
        exact Nat.lt_of_succ_le ((Nat.le_div_iff_mul_le hBV).mpr h3)
      exact Or.inl (Or.inl (Or.inr ⟨hr, cv / BV, hiv, hiv, dr, cv % BV, hdr, Nat.mod_lt cv hBV, ht,
        by rw [Nat.mul_comm, Nat.div_add_mod]; exact hv,
        by rw [Nat.mul_comm (cv / BV) BV, Nat.div_add_mod]; exact ho⟩)))
  change ExecStruct W R AFinal
    (ChunkRetention.Whole001.Kernels.backwardQKVKernel q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel.body
    s (fun _ => True)
  dsimp only [ChunkRetention.Whole001.Kernels.backwardQKVKernel, ComputeKernel.toAlgKernel,
    ChunkRetention.Whole001.Kernels.backwardQKVSignature]
  -- Tuple: i_k, i_t, i_bh
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  -- i_h = i_bh % H; n_bh = num_programs(2).to(int64)
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ((ibh % H : Nat) : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (ibh : Int)) (Tile.scalar (H : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (nbh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [nbh]))) ?_; rintro _ rfl
  -- b_b, o_i, (d_q, d_k) via pureBlock
  refine ExecStruct.pureBlock (S := [⟨.int, [], "i_h"⟩]) (X := ["i_k", "i_t", "i_bh", "n_bh"])
    (l := [_, _, _])
    (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, isConstTrue, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  -- if i_t == NT - 1 and (T % BT) != 0: d_k = exp2(((T % BT) - o_i - 1) * b_b)
  have hBTne : BT ≠ 0 := by omega
  have hIK0 : st0.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP0.2.2.2.2.1 "i_k" (by decide)]; simp
  have hIT0 : st0.regs .nat [] "i_t" = some (Tile.scalar it) := by rw [hP0.2.2.2.2.1 "i_t" (by decide)]; simp
  have hIBH0 : st0.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp
  have hNBH0 : st0.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) := by rw [hP0.2.2.2.2.1 "n_bh" (by decide)]; simp
  have hBB0 : (st0.regs .real [] "b_b").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [], "b_b"⟩ (by simp)
  have hOI0 : (st0.regs .int [BT] "o_i").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.int, [BT], "o_i"⟩ (by simp)
  have hDQ0 : (st0.regs .real [BT] "d_q").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BT], "d_q"⟩ (by simp)
  have hDK0 : (st0.regs .real [BT] "d_k").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BT], "d_k"⟩ (by simp)
  refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R)
    (P := fun st =>
      st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧ st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
      st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧ st.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) ∧
      (st.regs .real [] "b_b").isSome = Bool.true ∧ (st.regs .int [BT] "o_i").isSome = Bool.true ∧
      (st.regs .real [BT] "d_q").isSome = Bool.true ∧ (st.regs .real [BT] "d_k").isSome = Bool.true)
    (b := decide (it = NT - 1) && decide (T % BT ≠ 0))
    (OpStruct.of_memFree (by simp [opMemFree]) (by
      simp [evalOp, hIT0, hNT1, hBTne, Tile.bop, Tile.cop, NumericDType.sub,
        ComparableDType.ge, ComparableDType.eq, ComparableDType.ne, IntegralDType.mod])) ?_) ?_
  · by_cases hTail : (decide (it = NT - 1) && decide (T % BT ≠ 0)) = Bool.true
    · simp only [hTail, ↓reduceIte]
      refine (ExecStruct.assign_pureTotal (W := W) (A := R)
        (S := [⟨.real, [], "b_b"⟩, ⟨.int, [BT], "o_i"⟩])
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; rcases hrk with rfl | rfl <;> assumption)
        (by simp [opPureTotal])).weaken (fun _ h => h) ?_
      rintro _ ⟨_, rfl⟩
      exact ⟨by simp [hIK0], by simp [hIT0], by simp [hIBH0], by simp [hNBH0],
        by simp [hBB0], by simp [hOI0], by simp [hDQ0], by simp⟩
    · simp only [hTail, ↓reduceIte]
      exact ⟨⟨hIK0, hIT0, hIBH0, hNBH0, hBB0, hOI0, hDQ0, hDK0⟩, fun _ h => h⟩
  · rintro st1 ⟨hIK1, hIT1, hIBH1, hNBH1, hBB1, hOI1, hDQ1, hDK1⟩
    -- d_q, m_s, d_s via pureBlock
    refine ExecStruct.pureBlock (S := [⟨.real, [BT], "d_q"⟩, ⟨.int, [BT], "o_i"⟩, ⟨.real, [], "b_b"⟩])
      (X := ["i_k", "i_t", "i_bh", "n_bh", "d_k"]) (l := [_, _, _])
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; rcases hrk with rfl | rfl | rfl <;> assumption)
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
    intro st2 hP2
    have hIK2 : st2.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP2.2.2.2.2.1 "i_k" (by decide)]; exact hIK1
    have hIT2 : st2.regs .nat [] "i_t" = some (Tile.scalar it) := by rw [hP2.2.2.2.2.1 "i_t" (by decide)]; exact hIT1
    have hIBH2 : st2.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP2.2.2.2.2.1 "i_bh" (by decide)]; exact hIBH1
    have hNBH2 : st2.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) := by rw [hP2.2.2.2.2.1 "n_bh" (by decide)]; exact hNBH1
    have hDK2 : (st2.regs .real [BT] "d_k").isSome = Bool.true := by rw [hP2.2.2.2.2.1 "d_k" (by decide)]; exact hDK1
    have hDQ2 : (st2.regs .real [BT] "d_q").isSome = Bool.true := hP2.2.2.2.2.2 ⟨.real, [BT], "d_q"⟩ (by simp)
    have hDS2 : (st2.regs .real [BT, BT] "d_s").isSome = Bool.true := hP2.2.2.2.2.2 ⟨.real, [BT, BT], "d_s"⟩ (by simp)
    -- p_q, p_k, b_q, b_k
    let bpq : BlockPtr := BlockPtr.mk q (ibh * s_qk_h) [K, T] [BK, BT] [s_qk_d, s_qk_t] [ik * BK, it * BT]
    let bpk : BlockPtr := BlockPtr.mk k (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIK2, hIT2, hIBH2, Tile.bop, NumericDType.mul, bpq]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIK2, hIT2, hIBH2, Tile.bop, NumericDType.mul, bpk]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; left; left; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; left; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
    -- b_s, b_dq, b_dk, b_ds via pureBlock
    refine ExecStruct.pureBlock (S := [⟨.real, [BT, BK], "b_k"⟩, ⟨.real, [BK, BT], "b_q"⟩, ⟨.real, [BT, BT], "d_s"⟩])
      (X := ["i_k", "i_t", "i_bh", "n_bh", "d_q", "d_k", "d_s", "b_q", "b_k"]) (l := [_, _, _, _])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl
        · simp
        · simp
        · simpa using hDS2)
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
    intro st3 hP3
    let Inv : Nat → BlockState → Prop := fun _ st =>
      st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧ st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
      st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧ st.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) ∧
      (st.regs .real [BT] "d_q").isSome = Bool.true ∧ (st.regs .real [BT] "d_k").isSome = Bool.true ∧
      (st.regs .real [BT, BT] "d_s").isSome = Bool.true ∧
      (st.regs .real [BK, BT] "b_q").isSome = Bool.true ∧ (st.regs .real [BT, BK] "b_k").isSome = Bool.true ∧
      (st.regs .real [BT, BT] "b_s").isSome = Bool.true ∧
      (st.regs .real [BT, BK] "b_dq").isSome = Bool.true ∧ (st.regs .real [BT, BK] "b_dk").isSome = Bool.true ∧
      (st.regs .real [BT, BT] "b_ds").isSome = Bool.true
    refine ExecStruct.cons (ExecStruct.mono_init
      (ExecStruct.forRange_one (W := W) (A := ALoop) (Inv := Inv) (start := 0) (stop := nV)
        (Nat.zero_le nV) ?_ ?_)
      (fun _ h => by rcases h with hR | ⟨_, _, h0, _⟩; exact hR; omega)) ?_
    · exact ⟨by rw [hP3.2.2.2.2.1 "i_k" (by decide)]; simpa using hIK2,
        by rw [hP3.2.2.2.2.1 "i_t" (by decide)]; simpa using hIT2,
        by rw [hP3.2.2.2.2.1 "i_bh" (by decide)]; simpa using hIBH2,
        by rw [hP3.2.2.2.2.1 "n_bh" (by decide)]; simpa using hNBH2,
        by rw [hP3.2.2.2.2.1 "d_q" (by decide)]; simpa using hDQ2,
        by rw [hP3.2.2.2.2.1 "d_k" (by decide)]; simpa using hDK2,
        by rw [hP3.2.2.2.2.1 "d_s" (by decide)]; simpa using hDS2,
        by rw [hP3.2.2.2.2.1 "b_q" (by decide)]; simp,
        by rw [hP3.2.2.2.2.1 "b_k" (by decide)]; simp,
        hP3.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp),
        hP3.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp),
        hP3.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp),
        hP3.2.2.2.2.2 ⟨.real, [BT, BT], "b_ds"⟩ (by simp)⟩
    · intro iv _ hivlt stI ⟨hIK, hIT, hIBH, hNBH, hDQ, hDK, hDS, hBQ, hBK, hBS, hBDQ, hBDK, hBDS⟩
      let sti0 := stI.setReg "i_v" .nat [] (Tile.scalar iv)
      let bpv : BlockPtr := BlockPtr.mk v (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
      let bph : BlockPtr := BlockPtr.mk h (ibh * s_h_h + it * K * V) [V, K] [BV, BK] [1, s_h_t] [iv * BV, ik * BK]
      let bpdo : BlockPtr := BlockPtr.mk «do» (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
      let bpdh : BlockPtr := BlockPtr.mk dh (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
      let bpdv : BlockPtr := BlockPtr.mk dv ((ik * nbh + ibh) * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpv]
        rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdo⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpdo]
        rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdh⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bpdh]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdv⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, sti0, hIK, hIT, hIBH, hNBH, Tile.bop, NumericDType.mul, NumericDType.add, bpdv]
        rw [← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      -- Loads b_v, b_do, b_h, b_dh
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun i hi => by
            simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; left; right; left; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbdo => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdo⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun i hi => by
            simp only [TileShape.indexToList, bpdo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; left; right; right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbh => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bph⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun i hi => by
            simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.mul_one] at hi ⊢
            left; right; left; exact ⟨rfl, iv * BV + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbdh => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdh⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun i hi => by
            simp only [TileShape.indexToList, bpdh, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.mul_one] at hi ⊢
            left; right; right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
      -- 4 pure updates via pureBlock
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BT, BT], "b_ds"⟩, ⟨.real, [BT, BK], "b_dq"⟩, ⟨.real, [BT, BK], "b_dk"⟩,
          ⟨.real, [BT, BV], "b_v"⟩, ⟨.real, [BT, BV], "b_do"⟩, ⟨.real, [BV, BK], "b_h"⟩,
          ⟨.real, [BK, BV], "b_dh"⟩, ⟨.real, [BT, BK], "b_k"⟩, ⟨.real, [BT], "d_k"⟩,
          ⟨.real, [BT, BT], "b_s"⟩])
        (X := ["i_k", "i_t", "i_bh", "n_bh", "d_q", "d_k", "d_s", "b_q", "b_k", "b_s", "p_dv"])
        (l := [_, _, _, _])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · simpa [sti0] using hBDS
          · simpa [sti0] using hBDQ
          · simpa [sti0] using hBDK
          · simp
          · simp
          · simp
          · simp
          · simpa [sti0] using hBK
          · simpa [sti0] using hDK
          · simpa [sti0] using hBS)
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
      intro stP hPP
      refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop iv) (A₁ := ALoop (iv + 1))
        (S := [⟨.real, [BT, BV], "b_dv"⟩]) (ptrs := ⟨fun _ => bpdv⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "p_dv" (by decide) .blockPtr [BT, BV]
          simp [h1]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BT, BV], "b_dv"⟩ (by simp))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bpdv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨hr, iv', hiv', hivN, dr, dc, hdr, hdc, ht, hv, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : iv' < iv
            · exact Or.inl (Or.inr ⟨hr, iv', hlt, hivN, dr, dc, hdr, hdc, ht, hv, ho⟩)
            · have hEq : iv' = iv := by omega
              subst hEq
              refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bpdv, BlockPtr.inBounds_2d_offsets, ht, hv]
              · dsimp only at ho; simp [TileShape.indexToList, bpdv, BlockPtr.address_2d_offsets, ho])).weaken
        (fun _ h => h) ?_
      rintro stE ⟨hrE, _, _, _⟩
      exact ⟨by rw [hrE, hPP.2.2.2.2.1 "i_k" (by decide)]; simpa [sti0] using hIK,
        by rw [hrE, hPP.2.2.2.2.1 "i_t" (by decide)]; simpa [sti0] using hIT,
        by rw [hrE, hPP.2.2.2.2.1 "i_bh" (by decide)]; simpa [sti0] using hIBH,
        by rw [hrE, hPP.2.2.2.2.1 "n_bh" (by decide)]; simpa [sti0] using hNBH,
        by rw [hrE, hPP.2.2.2.2.1 "d_q" (by decide)]; simpa [sti0] using hDQ,
        by rw [hrE, hPP.2.2.2.2.1 "d_k" (by decide)]; simpa [sti0] using hDK,
        by rw [hrE, hPP.2.2.2.2.1 "d_s" (by decide)]; simpa [sti0] using hDS,
        by rw [hrE, hPP.2.2.2.2.1 "b_q" (by decide)]; simpa [sti0] using hBQ,
        by rw [hrE, hPP.2.2.2.2.1 "b_k" (by decide)]; simpa [sti0] using hBK,
        by rw [hrE, hPP.2.2.2.2.1 "b_s" (by decide)]; simpa [sti0] using hBS,
        by rw [hrE]; exact hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp),
        by rw [hrE]; exact hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp),
        by rw [hrE]; exact hPP.2.2.2.2.2 ⟨.real, [BT, BT], "b_ds"⟩ (by simp)⟩
    · rintro stL ⟨hIK, hIT, hIBH, _, hDQ, hDK, hDS, hBQ, hBK, _, hBDQ, hBDK, hBDS⟩
      -- 3 pure updates: b_ds, b_dq, b_dk
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BT, BT], "b_ds"⟩, ⟨.real, [BT, BT], "d_s"⟩, ⟨.real, [BT, BK], "b_dq"⟩,
          ⟨.real, [BT], "d_q"⟩, ⟨.real, [BT, BK], "b_k"⟩, ⟨.real, [BT, BK], "b_dk"⟩,
          ⟨.real, [BT], "d_k"⟩, ⟨.real, [BK, BT], "b_q"⟩])
        (X := ["i_k", "i_t", "i_bh"]) (l := [_, _, _])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> assumption)
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
      intro stP hPP
      have hIKp : stP.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hPP.2.2.2.2.1 "i_k" (by decide)]; exact hIK
      have hITp : stP.regs .nat [] "i_t" = some (Tile.scalar it) := by rw [hPP.2.2.2.2.1 "i_t" (by decide)]; exact hIT
      have hIBHp : stP.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hPP.2.2.2.2.1 "i_bh" (by decide)]; exact hIBH
      let bpdq : BlockPtr := BlockPtr.mk dq (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
      let bpdk : BlockPtr := BlockPtr.mk dk (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdq⟩) (OpStruct.of_memFree (A := ALoop nV) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIKp, hITp, hIBHp, Tile.bop, NumericDType.mul, bpdq]
        rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdk⟩) (OpStruct.of_memFree (A := ALoop nV) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIKp, hITp, hIBHp, Tile.bop, NumericDType.mul, bpdk]
        rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop nV) (A₁ := ADq)
        (S := [⟨.real, [BT, BK], "b_dq"⟩]) (ptrs := ⟨fun _ => bpdq⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bpdq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; left; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA => by
          rcases hA with hL | ⟨hr, dr, dc, hdr, hdc, ht, hk, ho⟩
          · exact Or.inl hL
          · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
            · simp [TileShape.indexToList, bpdq, BlockPtr.inBounds_2d_offsets, ht, hk]
            · dsimp only at ho; simp [TileShape.indexToList, bpdq, BlockPtr.address_2d_offsets, ho])) ?_
      rintro stS1 ⟨hrS1, _, _, _⟩
      refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ADq) (A₁ := AFinal)
        (S := [⟨.real, [BT, BK], "b_dk"⟩]) (ptrs := ⟨fun _ => bpdk⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [hrS1] using hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp))
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bpdk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA => by
          rcases hA with hD | ⟨hr, dr, dc, hdr, hdc, ht, hk, ho⟩
          · exact Or.inl hD
          · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
            · simp [TileShape.indexToList, bpdk, BlockPtr.inBounds_2d_offsets, ht, hk]
            · dsimp only at ho; simp [TileShape.indexToList, bpdk, BlockPtr.address_2d_offsets, ho])).weaken
        (fun _ h => h) (fun _ _ => trivial)

/-- Structural opaque-FP theorem for `chunk_retention.backwardQKVKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention/chunk_retention.py:415` (`grid = (NK, NT, B * H)`). -/
theorem chunkRetention_backwardQKV_structural (q k v h «do» dh dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT NK BH : Nat)
    (hH : 0 < H) (hBT : 0 < BT) (hBV : 0 < BV)
    (hSqkd : 0 < s_qk_d) (hSqkt : K * s_qk_d ≤ s_qk_t) (hSqkh : T * s_qk_t ≤ s_qk_h)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (hDqDk : dq ≠ dk) (hDqDv : dq ≠ dv) (hDkDv : dk ≠ dv)
    (s : BlockState) :
    GridStructural
      (ChunkRetention.Whole001.Kernels.backwardQKVKernel q k v h «do» dh dq dk dv
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel
      ⟨[NK, NT, BH]⟩
      (fun idx => chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetBwdQKVReadDom q k v h «do» dh s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t
        T K V BT BK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NT, BH]⟩) (a : RegionName × Nat), chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = dq ∧ a.2 < BH * s_qk_h) ∨
      (a.1 = dk ∧ a.2 < BH * s_qk_h) ∨
      (a.1 = dv ∧ a.2 < NK * BH * s_vo_h)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_)
      (chunkRetention_backwardQKV_disjoint dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        T K V BT BK NK NT BH hSqkd hSqkt hSqkh hSvd hSvt hSvh hDqDk hDqDv hDkDv),
    fun idx a ha => chunkRetention_backwardQKV_foot_inBounds dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      T K V BT BK NK NT BH hSqkd hSqkt hSqkh hSvd hSvt hSvh idx a ha⟩
  have hNT1 : 1 ≤ NT := Nat.succ_le_of_lt (Nat.zero_lt_of_lt (grid3_pid1_lt idx))
  simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
    withGridIndex_numPids_3d_2] using
    chunkRetention_backwardQKV_program q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      hH hBT hBV hNT1 (st.withGridIndex idx)

/-- Owned output cells of 3D program `(i_k, i_v, i_bh)` in `chunk_retention.backwardHKernel`
(and `chunk_retention_ops.backwardHKernel` with optional `d_h0`). -/
def chunkRetBwdHOwn (dh d_h0 : RegionName) (s_h_h s_h_t K V BK BV NT : Nat)
    (STORE_INITIAL_GRAD : Bool) (i_k i_v i_bh : Nat) : WriteFootprint :=
  let ownDh : WriteFootprint := fun a =>
    a.1 = dh ∧ ∃ it : Nat, it < NT ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ i_k * BK + r < K ∧ i_v * BV + c < V ∧
        a.2 = i_bh * s_h_h + it * K * V + (i_k * BK + r) * s_h_t + (i_v * BV + c)
  let ownDh0 : WriteFootprint := fun a =>
    STORE_INITIAL_GRAD = Bool.true ∧ a.1 = d_h0 ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ i_k * BK + r < K ∧ i_v * BV + c < V ∧
        a.2 = i_bh * K * V + (i_k * BK + r) * V + (i_v * BV + c)
  fpOr ownDh ownDh0

/-- Tight per-program read footprint for `chunk_retention` / `chunk_retention_ops` `backwardHKernel`. -/
def chunkRetBwdHReadDom (q «do» d_ht : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT : Nat)
    (USE_FINAL_GRAD : Bool) (i_k i_v i_bh : Nat) : WriteFootprint :=
  let readDht : WriteFootprint := fun a =>
    USE_FINAL_GRAD = Bool.true ∧ a.1 = d_ht ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ i_k * BK + r < K ∧ i_v * BV + c < V ∧
        a.2 = i_bh * K * V + (i_k * BK + r) * V + (i_v * BV + c)
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ it : Nat, it < NT ∧
      ∃ r dt : Nat, r < BK ∧ dt < BT ∧ i_k * BK + r < K ∧ it * BT + dt < T ∧
        a.2 = i_bh * s_qk_h + (i_k * BK + r) * s_qk_d + (it * BT + dt) * s_qk_t
  let readDo : WriteFootprint := fun a =>
    a.1 = «do» ∧ ∃ it : Nat, it < NT ∧
      ∃ dt c : Nat, dt < BT ∧ c < BV ∧ it * BT + dt < T ∧ i_v * BV + c < V ∧
        a.2 = i_bh * s_vo_h + (it * BT + dt) * s_vo_t + (i_v * BV + c) * s_vo_d
  fpOr (fpOr readDht readQ) readDo

theorem chunkRetention_backwardH_toAlgorithm (q «do» dh d_ht : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) (USE_FINAL_GRAD : Bool) :
    (ChunkRetention.Whole001.Kernels.backwardHKernel q «do» dh d_ht
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      USE_FINAL_GRAD).toAlgorithm? =
    Except.ok (ChunkRetention.Whole001.Kernels.backwardHKernel q «do» dh d_ht
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      USE_FINAL_GRAD).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention.backwardHKernel`. -/
theorem chunkRetention_backwardH_foot_inBounds (dh : RegionName)
    (s_h_h s_h_t K V BK BV NT NK NV BH : Nat)
    (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetBwdHOwn dh dh s_h_h s_h_t K V BK BV NT Bool.false
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = dh ∧ a.2 < BH * s_h_h := by
  rcases hOwn with ⟨hr, it, hit, r, c, _, _, hk, hv, ho⟩ | ⟨hF, _⟩
  · refine ⟨hr, ?_⟩
    have htkv := Nat.lt_of_lt_of_le (linear2_lt hit (linear2_lt hk hv)) hShh
    have htot := linear2_lt (grid3_pid2_lt idx) htkv
    rw [ho, hSht]; linarith [mul_assoc it K V]
  · exact absurd hF Bool.false_ne_true

private theorem chunkRetention_backwardH_program (q «do» dh d_ht : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) (USE_FINAL_GRAD : Bool)
    (hH : 0 < H) (hBT : 0 < BT) (hNT1 : 1 ≤ NT) (s : BlockState) :
    ProgramStructural
      (ChunkRetention.Whole001.Kernels.backwardHKernel q «do» dh d_ht
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
        USE_FINAL_GRAD).toAlgKernel
      (chunkRetBwdHOwn dh dh s_h_h s_h_t K V BK BV NT Bool.false (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkRetBwdHReadDom q «do» d_ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT
        USE_FINAL_GRAD (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let iv := s.pids 1
  let ibh := s.pids 2
  let W := chunkRetBwdHOwn dh dh s_h_h s_h_t K V BK BV NT Bool.false ik iv ibh
  let R := chunkRetBwdHReadDom q «do» d_ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT
    USE_FINAL_GRAD ik iv ibh
  -- Reverse loop variable `rev` runs from `-(NT - 1 : Int)` to `(1 : Int)`; `it = (-rev).toNat`.
  let ALoop : Int → WriteFootprint := fun rev a =>
    R a ∨ (a.1 = dh ∧ ∃ it : Nat, (-(it : Int)) < rev ∧ it < NT ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ ik * BK + r < K ∧ iv * BV + c < V ∧
        a.2 = ibh * s_h_h + it * K * V + (ik * BK + r) * s_h_t + (iv * BV + c))
  refine ProgramStructural.ofExecStruct (A₁ := ALoop 1) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with ⟨hr, it, hit, r, c, hrB, hcB, hk, hv, ho⟩ | ⟨hF, _⟩
    · exact Or.inr ⟨hr, it, by omega, hit, r, c, hrB, hcB, hk, hv, ho⟩
    · exact absurd hF Bool.false_ne_true)
  change ExecStruct W R (ALoop 1)
    (ChunkRetention.Whole001.Kernels.backwardHKernel q «do» dh d_ht
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      USE_FINAL_GRAD).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkRetention.Whole001.Kernels.backwardHKernel, ComputeKernel.toAlgKernel,
    ChunkRetention.Whole001.Kernels.backwardHSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ((ibh % H : Nat) : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (ibh : Int)) (Tile.scalar (H : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat]))) ?_; rintro _ rfl
  refine ExecStruct.pureBlock (S := [⟨.int, [], "i_h"⟩]) (X := ["i_k", "i_v", "i_bh"])
    (l := [_, _, _, _])
    (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, isConstTrue, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  let Inv : Int → BlockState → Prop := fun _ st =>
    st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧
    (st.regs .real [] "b_b").isSome = Bool.true ∧
    (st.regs .real [BT] "d_i").isSome = Bool.true ∧
    (st.regs .real [BK, BV] "b_dh").isSome = Bool.true
  have hIK0 : st0.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP0.2.2.2.2.1 "i_k" (by decide)]; simp
  have hIV0 : st0.regs .nat [] "i_v" = some (Tile.scalar iv) := by rw [hP0.2.2.2.2.1 "i_v" (by decide)]; simp
  have hIBH0 : st0.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp
  have hBB0 : (st0.regs .real [] "b_b").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [], "b_b"⟩ (by simp)
  have hDI0 : (st0.regs .real [BT] "d_i").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BT], "d_i"⟩ (by simp)
  have hBDH0 : (st0.regs .real [BK, BV] "b_dh").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BK, BV], "b_dh"⟩ (by simp)
  refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R) (P := Inv (-((NT - 1 : Nat) : Int)))
    (b := USE_FINAL_GRAD) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
  · cases huse : USE_FINAL_GRAD with
    | «false» =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨⟨hIK0, hIV0, hIBH0, hBB0, hDI0, hBDH0⟩, fun _ h => h⟩
    | «true» =>
      simp only [↓reduceIte]
      let bpdht : BlockPtr := BlockPtr.mk d_ht (ibh * K * V) [K, V] [BK, BV] [V, 1] [ik * BK, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdht⟩)
        (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, hIK0, hIV0, hIBH0, Tile.bop, NumericDType.mul, bpdht]
          rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.hoisted_load (P := Inv (-((NT - 1 : Nat) : Int))) [] ?_ (fun _ h => by cases h) (by simp [opPureTotal])
        (fun _ _ => ⟨by simp [hIK0], by simp [hIV0], by simp [hIBH0], by simp [hBB0], by simp [hDI0], by simp⟩)
      exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdht⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpdht, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; exact ⟨huse, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
  · intro st1 hInv0
    -- Reverse loop: for i_t in range(NT - 1, -1, -1)
    refine (ExecStruct.mono_init
      (ExecStruct.forRangeInt_one (W := W) (A := ALoop) (Inv := Inv)
        (a := -((NT - 1 : Nat) : Int)) (b := (1 : Int)) (by omega) ?_ ?_ ?_ hInv0 ?_)
      (fun _ h => by rcases h with hR | ⟨_, it, hlt, hit, _⟩; exact hR; omega)).weaken
      (fun _ h => h) (fun _ _ => trivial)
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [evalOp, hNT1, Tile.bop, Tile.cop, NumericDType.sub, ComparableDType.ge])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, NumericDType.sub])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · intro rev hrevLo hrevHi stI ⟨hIK, hIV, hIBH, hBB, hDI, hBDH⟩
      let it : Nat := (-rev).toNat
      have hitInt : (it : Int) = -rev := Int.toNat_of_nonneg (by omega)
      have hitLt : it < NT := by omega
      -- First stmt inside reverse loop: i_t := 0 - rev
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (it : Int))
        (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree]) (by
          simp [Tile.bop, NumericDType.sub]; apply congrArg Tile.scalar; exact hitInt.symm))) ?_; rintro _ rfl
      let bpo : BlockPtr := BlockPtr.mk «do» (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
      let bpq : BlockPtr := BlockPtr.mk q (ibh * s_qk_h) [K, T] [BK, BT] [s_qk_d, s_qk_t] [ik * BK, it * BT]
      let bph : BlockPtr := BlockPtr.mk dh (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpo⟩) (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIV, hIBH, Tile.bop, NumericDType.mul, bpo]
        rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIK, hIBH, Tile.bop, NumericDType.mul, bpq]
        rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIK, hIV, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      -- tl.store(p_h, b_dh.to(...), boundary_check=(0, 1))
      refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop rev) (A₁ := ALoop (rev + 1))
        (S := [⟨.real, [BK, BV], "b_dh"⟩]) (ptrs := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hBDH)
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; exact ⟨rfl, it, hitLt, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨hr, it', hit', hitN, r, c, hrB, hcB, hk, hv, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : -(it' : Int) < rev
            · exact Or.inl (Or.inr ⟨hr, it', hlt, hitN, r, c, hrB, hcB, hk, hv, ho⟩)
            · have hEq : it' = it := by omega
              subst hEq
              refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, hk, hv]
              · dsimp only at ho; simp [TileShape.indexToList, bph, BlockPtr.address_2d_offsets, ho])) ?_
      rintro stS ⟨hrS, _, _, _⟩
      -- b_o = load(p_o), b_q = load(p_q)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbo => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpo⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS]))
          (fun i hi => by
            simp only [TileShape.indexToList, bpo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; right; exact ⟨rfl, it, hitLt, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS]))
          (fun i hi => by
            simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; left; right; exact ⟨rfl, it, hitLt, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      -- if i_t == NT - 1 and (T % BT) != 0: d_b = ... else: d_b = ...
      have hBTne : BT ≠ 0 := by omega
      refine ExecStruct.cons (ExecStruct.ifThenElse (W := W) (A₀ := ALoop (rev + 1)) (A₁ := ALoop (rev + 1))
        (P := fun st => Inv (rev + 1) st ∧ (st.regs .real [] "d_b").isSome = Bool.true ∧
          (st.regs .real [BT, BV] "b_o").isSome = Bool.true ∧ (st.regs .real [BK, BT] "b_q").isSome = Bool.true)
        (b := decide ((it : Int) = ((NT - 1 : Nat) : Int)) && decide (T % BT ≠ 0))
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          simp [evalOp, hrS, hNT1, hBTne, Tile.bop, Tile.cop, NumericDType.sub,
            ComparableDType.ge, ComparableDType.eq, ComparableDType.ne, IntegralDType.mod])) ?_) ?_
      · by_cases hTail : (decide ((it : Int) = ((NT - 1 : Nat) : Int)) && decide (T % BT ≠ 0)) = Bool.true
        · simp only [hTail, ↓reduceIte]
          refine (ExecStruct.assign_pureTotal (W := W) (A := ALoop (rev + 1)) (S := [⟨.real, [], "b_b"⟩])
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [hrS] using hBB)
            (by simp [opPureTotal])).weaken (fun _ h => h) ?_
          rintro _ ⟨_, rfl⟩
          exact ⟨⟨by simpa [hrS] using hIK, by simpa [hrS] using hIV, by simpa [hrS] using hIBH,
            by simpa [hrS] using hBB, by simpa [hrS] using hDI, by simpa [hrS] using hBDH⟩,
            by simp, by simp, by simp⟩
        · simp only [hTail, ↓reduceIte]
          refine (ExecStruct.assign_pureTotal (W := W) (A := ALoop (rev + 1)) (S := [⟨.real, [], "b_b"⟩])
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [hrS] using hBB)
            (by simp [opPureTotal])).weaken (fun _ h => h) ?_
          rintro _ ⟨_, rfl⟩
          exact ⟨⟨by simpa [hrS] using hIK, by simpa [hrS] using hIV, by simpa [hrS] using hIBH,
            by simpa [hrS] using hBB, by simpa [hrS] using hDI, by simpa [hrS] using hBDH⟩,
            by simp, by simp, by simp⟩
      · rintro stT ⟨⟨hIKt, hIVt, hIBHt, hBBt, hDIt, hBDHt⟩, hDBt, hBOt, hBQt⟩
        refine (ExecStruct.assign_pureTotal (W := W) (A := ALoop (rev + 1))
          (S := [⟨.real, [], "d_b"⟩, ⟨.real, [BK, BV], "b_dh"⟩, ⟨.real, [BK, BT], "b_q"⟩,
            ⟨.real, [BT, BV], "b_o"⟩, ⟨.real, [BT], "d_i"⟩])
          (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl | rfl | rfl <;> assumption)
          (by simp [opPureTotal])).weaken (fun _ h => h) ?_
        rintro _ ⟨_, rfl⟩
        exact ⟨by simp [hIKt], by simp [hIVt], by simp [hIBHt], by simp [hBBt], by simp [hDIt], by simp⟩

/-- Structural opaque-FP theorem for `chunk_retention.backwardHKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention/chunk_retention.py:410` (`grid = (NK, NV, B * H)`). -/
theorem chunkRetention_backwardH_structural (q «do» dh d_ht : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT NK NV BH : Nat) (USE_FINAL_GRAD : Bool)
    (hH : 0 < H) (hBT : 0 < BT) (hNT1 : 1 ≤ NT) (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (s : BlockState) :
    GridStructural
      (ChunkRetention.Whole001.Kernels.backwardHKernel q «do» dh d_ht
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
        USE_FINAL_GRAD).toAlgKernel
      ⟨[NK, NV, BH]⟩
      (fun idx => chunkRetBwdHOwn dh dh s_h_h s_h_t K V BK BV NT Bool.false
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetBwdHReadDom q «do» d_ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        T K V BT BK BV NT USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat), chunkRetBwdHOwn dh dh s_h_h s_h_t K V BK BV NT Bool.false
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = dh ∧ a.2 < BH * s_h_h) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkRetention_backwardH_foot_inBounds dh s_h_h s_h_t K V BK BV NT NK NV BH
      hSht hShh idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkRetention_backwardH_program q «do» dh d_ht
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
        USE_FINAL_GRAD hH hBT hNT1 (st.withGridIndex idx)
  · rcases h₁ with ⟨_, it₁, hit₁, r₁, c₁, hrB₁, hcB₁, hk₁, hv₁, ho₁⟩ | ⟨hF, _⟩
    · rcases h₂ with ⟨_, it₂, hit₂, r₂, c₂, hrB₂, hcB₂, hk₂, hv₂, ho₂⟩ | ⟨hF, _⟩
      · have hkv1 := linear2_lt hk₁ hv₁
        have hkv2 := linear2_lt hk₂ hv₂
        have htkv1 := Nat.lt_of_lt_of_le (linear2_lt hit₁ hkv1) hShh
        have htkv2 := Nat.lt_of_lt_of_le (linear2_lt hit₂ hkv2) hShh
        have hEq : i₁.toPids 2 * s_h_h + (it₁ * (K * V) + ((i₁.toPids 0 * BK + r₁) * V + (i₁.toPids 1 * BV + c₁))) =
            i₂.toPids 2 * s_h_h + (it₂ * (K * V) + ((i₂.toPids 0 * BK + r₂) * V + (i₂.toPids 1 * BV + c₂))) := by
          have := ho₁.symm.trans ho₂; rw [hSht] at this
          linarith [mul_assoc it₁ K V, mul_assoc it₂ K V]
        have ⟨h2eq, hrem⟩ := stride2_inj htkv1 htkv2 hEq
        have ⟨_, hkvEq⟩ := stride2_inj hkv1 hkv2 hrem
        have ⟨hkeq, hveq⟩ := stride2_inj hv₁ hv₂ hkvEq
        have ⟨h0eq, _⟩ := stride2_inj hrB₁ hrB₂ hkeq
        have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hveq
        exact hne (grid3_ext h0eq h1eq h2eq)
      · exact absurd hF Bool.false_ne_true
    · exact absurd hF Bool.false_ne_true

end ChunkRetentionRow

/-! ## Row 8: `chunk_retention_ops` (`forwardHKernel`, `forwardOKernel`, `backwardQKVKernel`, `backwardHKernel`) -/

section ChunkRetentionOpsRow

theorem chunkRetentionOps_forwardH_toAlgorithm (k v h h0 ht : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool) :
    (ChunkRetentionOps.Whole001.Source.forwardHKernel k v h h0 ht
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgorithm? =
    Except.ok (ChunkRetentionOps.Whole001.Source.forwardHKernel k v h h0 ht
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention_ops.forwardHKernel`. -/
theorem chunkRetentionOps_forwardH_foot_inBounds (h ht : RegionName)
    (s_h_h s_h_t K V BK BV NT NK NV BH : Nat) (STORE_FINAL_STATE : Bool)
    (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetFwdHOwn h ht s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = h ∧ a.2 < BH * s_h_h) ∨
    (STORE_FINAL_STATE = Bool.true ∧ a.1 = ht ∧ a.2 < BH * K * V) :=
  chunkRetention_forwardH_foot_inBounds h ht s_h_h s_h_t K V BK BV NT NK NV BH
    STORE_FINAL_STATE hSht hShh idx a hOwn

/-- Structural opaque-FP theorem for `chunk_retention_ops.forwardHKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention_ops/chunk_retention_ops.py:271`. -/
theorem chunkRetentionOps_forwardH_structural (k v h h0 ht : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT NK NV BH : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool)
    (hH : 0 < H) (hBT : 0 < BT) (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (hDisjOut : STORE_FINAL_STATE = Bool.true → h ≠ ht) (s : BlockState) :
    GridStructural
      (ChunkRetentionOps.Whole001.Source.forwardHKernel k v h h0 ht
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t H T K V BT BK BV NT
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel
      ⟨[NK, NV, BH]⟩
      (fun idx => chunkRetFwdHOwn h ht s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetFwdHReadDom k v h0 s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        T K V BT BK BV NT USE_INITIAL_STATE (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat), chunkRetFwdHOwn h ht s_h_h s_h_t K V BK BV NT STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = h ∧ a.2 < BH * s_h_h) ∨
      (STORE_FINAL_STATE = Bool.true ∧ a.1 = ht ∧ a.2 < BH * K * V)) :=
  chunkRetention_forwardH_structural k v h h0 ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
    s_h_h s_h_t H T K V BT BK BV NT NK NV BH USE_INITIAL_STATE STORE_FINAL_STATE
    hH hBT hSht hShh hDisjOut s

theorem chunkRetentionOps_forwardO_toAlgorithm (q k v h o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV : Nat) :
    (ChunkRetentionOps.Whole001.Source.forwardOKernel q k v h o
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgorithm? =
    Except.ok (ChunkRetentionOps.Whole001.Source.forwardOKernel q k v h o
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention_ops.forwardOKernel`. -/
theorem chunkRetentionOps_forwardO_foot_inBounds (o : RegionName) (s_vo_h s_vo_t s_vo_d T V BT BV NV NT BH : Nat)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = o ∧ a.2 < BH * s_vo_h :=
  chunkRetention_forwardO_foot_inBounds o s_vo_h s_vo_t s_vo_d T V BT BV NV NT BH hSvd hSvt hSvh idx a hOwn

/-- Structural opaque-FP theorem for `chunk_retention_ops.forwardOKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention_ops/chunk_retention_ops.py:298`. -/
theorem chunkRetentionOps_forwardO_structural (q k v h o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NV NT BH : Nat)
    (hH : 0 < H) (hBK : 0 < BK) (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (s : BlockState) :
    GridStructural
      (ChunkRetentionOps.Whole001.Source.forwardOKernel q k v h o
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV).toAlgKernel
      ⟨[NV, NT, BH]⟩
      (fun idx => chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetFwdOReadDom q k v h s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t
        T K V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NV, NT, BH]⟩) (a : RegionName × Nat), chunkRetFwdOOwn o s_vo_h s_vo_t s_vo_d T V BT BV (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      a.1 = o ∧ a.2 < BH * s_vo_h) :=
  chunkRetention_forwardO_structural q k v h o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t
    scale H T K V BT BK BV NV NT BH hH hBK hSvd hSvt hSvh s

theorem chunkRetentionOps_backwardQKV_toAlgorithm (q k v h «do» dh dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) :
    (ChunkRetentionOps.Whole001.Source.backwardQKVKernel q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgorithm? =
    Except.ok (ChunkRetentionOps.Whole001.Source.backwardQKVKernel q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention_ops.backwardQKVKernel`. -/
theorem chunkRetentionOps_backwardQKV_foot_inBounds (dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK NK NT BH : Nat)
    (hSqkd : 0 < s_qk_d) (hSqkt : K * s_qk_d ≤ s_qk_t) (hSqkh : T * s_qk_t ≤ s_qk_h)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (idx : GridIndex ⟨[NK, NT, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = dq ∧ a.2 < BH * s_qk_h) ∨
    (a.1 = dk ∧ a.2 < BH * s_qk_h) ∨
    (a.1 = dv ∧ a.2 < NK * BH * s_vo_h) :=
  chunkRetention_backwardQKV_foot_inBounds dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
    T K V BT BK NK NT BH hSqkd hSqkt hSqkh hSvd hSvt hSvh idx a hOwn

private theorem chunkRetentionOps_backwardQKV_program (q k v h «do» dh dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) (hH : 0 < H) (hBV : 0 < BV)
    (s : BlockState) (hitLe : s.pids 1 * BT ≤ T) :
    ProgramStructural
      (ChunkRetentionOps.Whole001.Source.backwardQKVKernel q k v h «do» dh dq dk dv
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel
      (chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK (s.numPids 2)
        (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkRetBwdQKVReadDom q k v h «do» dh s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BK
        (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let it := s.pids 1
  have hitLe' : it * BT ≤ T := hitLe
  let ibh := s.pids 2
  let nbh := s.numPids 2
  let W := chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK nbh ik it ibh
  let R := chunkRetBwdQKVReadDom q k v h «do» dh s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t T K V BT BK ik it ibh
  let nV := (V + BV - 1) / BV
  let ALoop : Nat → WriteFootprint := fun lim a =>
    R a ∨ (a.1 = dv ∧ ∃ iv : Nat, iv < lim ∧ iv < nV ∧
      ∃ dr dc : Nat, dr < BT ∧ dc < BV ∧ it * BT + dr < T ∧ iv * BV + dc < V ∧
        a.2 = (ik * nbh + ibh) * s_vo_h + (it * BT + dr) * s_vo_t + (iv * BV + dc) * s_vo_d)
  let ADq : WriteFootprint := fpOr (ALoop nV)
    (fun a => a.1 = dq ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ it * BT + dr < T ∧ ik * BK + dc < K ∧
      a.2 = ibh * s_qk_h + (it * BT + dr) * s_qk_t + (ik * BK + dc) * s_qk_d)
  let AFinal : WriteFootprint := fpOr ADq
    (fun a => a.1 = dk ∧ ∃ dr dc : Nat, dr < BT ∧ dc < BK ∧ it * BT + dr < T ∧ ik * BK + dc < K ∧
      a.2 = ibh * s_qk_h + (it * BT + dr) * s_qk_t + (ik * BK + dc) * s_qk_d)
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with (hDq | hDk) | ⟨hr, dr, cv, hdr, ht, hv, ho⟩
    · exact Or.inl (Or.inr hDq)
    · exact Or.inr hDk
    · have hiv : cv / BV < nV := by
        have h1 : cv / BV * BV ≤ cv := Nat.div_mul_le_self cv BV
        have h2 : (cv / BV + 1) * BV ≤ V + BV - 1 := by rw [Nat.add_mul, Nat.one_mul]; omega
        exact Nat.lt_of_succ_le ((Nat.le_div_iff_mul_le hBV).mpr h2)
      exact Or.inl (Or.inl (Or.inr ⟨hr, cv / BV, hiv, hiv, dr, cv % BV, hdr, Nat.mod_lt cv hBV, ht,
        by rw [Nat.mul_comm, Nat.div_add_mod]; exact hv,
        by rw [Nat.mul_comm (cv / BV) BV, Nat.div_add_mod]; exact ho⟩)))
  change ExecStruct W R AFinal
    (ChunkRetentionOps.Whole001.Source.backwardQKVKernel q k v h «do» dh dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel.body
    s (fun _ => True)
  dsimp only [ChunkRetentionOps.Whole001.Source.backwardQKVKernel, ComputeKernel.toAlgKernel,
    ChunkRetentionOps.Whole001.Source.backwardQKVSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar it) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [it]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ((ibh % H : Nat) : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (ibh : Int)) (Tile.scalar (H : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (nbh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [nbh]))) ?_; rintro _ rfl
  -- b_b, o_i via pureBlock
  refine ExecStruct.pureBlock (S := [⟨.int, [], "i_h"⟩]) (X := ["i_k", "i_t", "i_bh", "n_bh"])
    (l := [_, _])
    (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  -- actual_length = tl.minimum(BT, T - i_t * BT)
  have hIK0 : st0.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP0.2.2.2.2.1 "i_k" (by decide)]; simp
  have hIT0 : st0.regs .nat [] "i_t" = some (Tile.scalar it) := by rw [hP0.2.2.2.2.1 "i_t" (by decide)]; simp
  have hIBH0 : st0.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp
  have hNBH0 : st0.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) := by rw [hP0.2.2.2.2.1 "n_bh" (by decide)]; simp
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (min BT (T - it * BT)))
    (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hIT0, hitLe', Tile.select, Tile.cop, Tile.bop, NumericDType.mul, NumericDType.sub,
        ComparableDType.lt, ComparableDType.le, ComparableDType.ge, TileCarrier, decide_eq_true_eq]
      apply Tile.ext; intro _
      simp [Tile.scalar_data, TileCarrier, Nat.min_def]
      split_ifs <;> omega))) ?_; rintro _ rfl
  -- (d_q, d_k), d_q, m_s, d_s via pureBlock
  refine ExecStruct.pureBlock (S := [⟨.real, [], "b_b"⟩, ⟨.int, [BT], "o_i"⟩, ⟨.nat, [], "actual_length"⟩])
    (X := ["i_k", "i_t", "i_bh", "n_bh"]) (l := [_, _, _, _])
    (fun rk hrk => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl
      · simpa using hP0.2.2.2.2.2 ⟨.real, [], "b_b"⟩ (by simp)
      · simpa using hP0.2.2.2.2.2 ⟨.int, [BT], "o_i"⟩ (by simp)
      · simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, isConstTrue, -List.contains_eq_mem]; rfl) ?_
  intro st2 hP2
  have hIK2 : st2.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP2.2.2.2.2.1 "i_k" (by decide)]; simpa using hIK0
  have hIT2 : st2.regs .nat [] "i_t" = some (Tile.scalar it) := by rw [hP2.2.2.2.2.1 "i_t" (by decide)]; simpa using hIT0
  have hIBH2 : st2.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP2.2.2.2.2.1 "i_bh" (by decide)]; simpa using hIBH0
  have hNBH2 : st2.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) := by rw [hP2.2.2.2.2.1 "n_bh" (by decide)]; simpa using hNBH0
  have hDK2 : (st2.regs .real [BT] "d_k").isSome = Bool.true := hP2.2.2.2.2.2 ⟨.real, [BT], "d_k"⟩ (by simp)
  have hDQ2 : (st2.regs .real [BT] "d_q").isSome = Bool.true := hP2.2.2.2.2.2 ⟨.real, [BT], "d_q"⟩ (by simp)
  have hDS2 : (st2.regs .real [BT, BT] "d_s").isSome = Bool.true := hP2.2.2.2.2.2 ⟨.real, [BT, BT], "d_s"⟩ (by simp)
  -- Remainder identical to chunk_retention.backwardQKVKernel
  let bpq : BlockPtr := BlockPtr.mk q (ibh * s_qk_h) [K, T] [BK, BT] [s_qk_d, s_qk_t] [ik * BK, it * BT]
  let bpk : BlockPtr := BlockPtr.mk k (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
  refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
    simp [evalOp, hIK2, hIT2, hIBH2, Tile.bop, NumericDType.mul, bpq]
    rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpk⟩) (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
    simp [evalOp, hIK2, hIT2, hIBH2, Tile.bop, NumericDType.mul, bpk]
    rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
  refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
  · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (fun i hi => by
        simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq] at hi ⊢
        left; left; left; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
  refine ExecStruct.cons_assign_op_ex ?_ (fun vbk => ?_)
  · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpk⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (fun i hi => by
        simp only [TileShape.indexToList, bpk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq] at hi ⊢
        left; left; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
  refine ExecStruct.pureBlock (S := [⟨.real, [BT, BK], "b_k"⟩, ⟨.real, [BK, BT], "b_q"⟩, ⟨.real, [BT, BT], "d_s"⟩])
    (X := ["i_k", "i_t", "i_bh", "n_bh", "d_q", "d_k", "d_s", "b_q", "b_k"]) (l := [_, _, _, _])
    (fun rk hrk => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
      rcases hrk with rfl | rfl | rfl
      · simp
      · simp
      · simpa using hDS2)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
  intro st3 hP3
  let Inv : Nat → BlockState → Prop := fun _ st =>
    st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧ st.regs .nat [] "i_t" = some (Tile.scalar it) ∧
    st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧ st.regs .int [] "n_bh" = some (Tile.scalar (nbh : Int)) ∧
    (st.regs .real [BT] "d_q").isSome = Bool.true ∧ (st.regs .real [BT] "d_k").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "d_s").isSome = Bool.true ∧
    (st.regs .real [BK, BT] "b_q").isSome = Bool.true ∧ (st.regs .real [BT, BK] "b_k").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "b_s").isSome = Bool.true ∧
    (st.regs .real [BT, BK] "b_dq").isSome = Bool.true ∧ (st.regs .real [BT, BK] "b_dk").isSome = Bool.true ∧
    (st.regs .real [BT, BT] "b_ds").isSome = Bool.true
  refine ExecStruct.cons (ExecStruct.mono_init
    (ExecStruct.forRange_one (W := W) (A := ALoop) (Inv := Inv) (start := 0) (stop := nV)
      (Nat.zero_le nV) ?_ ?_)
    (fun _ h => by rcases h with hR | ⟨_, _, h0, _⟩; exact hR; omega)) ?_
  · exact ⟨by rw [hP3.2.2.2.2.1 "i_k" (by decide)]; simpa using hIK2,
      by rw [hP3.2.2.2.2.1 "i_t" (by decide)]; simpa using hIT2,
      by rw [hP3.2.2.2.2.1 "i_bh" (by decide)]; simpa using hIBH2,
      by rw [hP3.2.2.2.2.1 "n_bh" (by decide)]; simpa using hNBH2,
      by rw [hP3.2.2.2.2.1 "d_q" (by decide)]; simpa using hDQ2,
      by rw [hP3.2.2.2.2.1 "d_k" (by decide)]; simpa using hDK2,
      by rw [hP3.2.2.2.2.1 "d_s" (by decide)]; simpa using hDS2,
      by rw [hP3.2.2.2.2.1 "b_q" (by decide)]; simp,
      by rw [hP3.2.2.2.2.1 "b_k" (by decide)]; simp,
      hP3.2.2.2.2.2 ⟨.real, [BT, BT], "b_s"⟩ (by simp),
      hP3.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp),
      hP3.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp),
      hP3.2.2.2.2.2 ⟨.real, [BT, BT], "b_ds"⟩ (by simp)⟩
  · intro iv _ hivlt stI ⟨hIK, hIT, hIBH, hNBH, hDQ, hDK, hDS, hBQ, hBK, hBS, hBDQ, hBDK, hBDS⟩
    let sti0 := stI.setReg "i_v" .nat [] (Tile.scalar iv)
    let bpv : BlockPtr := BlockPtr.mk v (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
    let bph : BlockPtr := BlockPtr.mk h (ibh * s_h_h + it * K * V) [V, K] [BV, BK] [1, s_h_t] [iv * BV, ik * BK]
    let bpdo : BlockPtr := BlockPtr.mk «do» (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
    let bpdh : BlockPtr := BlockPtr.mk dh (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
    let bpdv : BlockPtr := BlockPtr.mk dv ((ik * nbh + ibh) * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpv⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpv]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bph⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bph]
      rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdo⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIT, hIBH, Tile.bop, NumericDType.mul, bpdo]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdh⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIK, hIT, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bpdh]
      rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdv⟩) (OpStruct.of_memFree (A := ALoop iv) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, sti0, hIK, hIT, hIBH, hNBH, Tile.bop, NumericDType.mul, NumericDType.add, bpdv]
      rw [← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbv => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpv⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; left; right; left; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbdo => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdo⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpdo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq] at hi ⊢
          left; left; right; right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbh => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bph⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bph, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; right; left; exact ⟨rfl, iv * BV + i.1.val, i.2.1.val, hi.1, i.2.1.isLt, hi.2, by ring⟩)
    refine ExecStruct.cons_assign_op_ex ?_ (fun vbdh => ?_)
    · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdh⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpdh, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; right; right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
    refine ExecStruct.pureBlock
      (S := [⟨.real, [BT, BT], "b_ds"⟩, ⟨.real, [BT, BK], "b_dq"⟩, ⟨.real, [BT, BK], "b_dk"⟩,
        ⟨.real, [BT, BV], "b_v"⟩, ⟨.real, [BT, BV], "b_do"⟩, ⟨.real, [BV, BK], "b_h"⟩,
        ⟨.real, [BK, BV], "b_dh"⟩, ⟨.real, [BT, BK], "b_k"⟩, ⟨.real, [BT], "d_k"⟩,
        ⟨.real, [BT, BT], "b_s"⟩])
      (X := ["i_k", "i_t", "i_bh", "n_bh", "d_q", "d_k", "d_s", "b_q", "b_k", "b_s", "p_dv"])
      (l := [_, _, _, _])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · simpa [sti0] using hBDS
        · simpa [sti0] using hBDQ
        · simpa [sti0] using hBDK
        · simp
        · simp
        · simp
        · simp
        · simpa [sti0] using hBK
        · simpa [sti0] using hDK
        · simpa [sti0] using hBS)
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
    intro stP hPP
    refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop iv) (A₁ := ALoop (iv + 1))
      (S := [⟨.real, [BT, BV], "b_dv"⟩]) (ptrs := ⟨fun _ => bpdv⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by
        have h1 := hPP.2.2.2.2.1 "p_dv" (by decide) .blockPtr [BT, BV]
        simp [h1]))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BT, BV], "b_dv"⟩ (by simp))
      (by simp [opPureTotal])
      (fun i hi => by
        simp only [TileShape.indexToList, bpdv, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq] at hi ⊢
        right; exact ⟨rfl, i.1.val, iv * BV + i.2.1.val, i.1.isLt, hi.1, hi.2, by ring⟩)
      (fun reg o hA1 => by
        rcases hA1 with hR | ⟨hr, iv', hiv', hivN, dr, dc, hdr, hdc, ht, hv, ho⟩
        · exact Or.inl (Or.inl hR)
        · by_cases hlt : iv' < iv
          · exact Or.inl (Or.inr ⟨hr, iv', hlt, hivN, dr, dc, hdr, hdc, ht, hv, ho⟩)
          · have hEq : iv' = iv := by omega
            subst hEq
            refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
            · simp [TileShape.indexToList, bpdv, BlockPtr.inBounds_2d_offsets, ht, hv]
            · dsimp only at ho; simp [TileShape.indexToList, bpdv, BlockPtr.address_2d_offsets, ho])).weaken
      (fun _ h => h) ?_
    rintro stE ⟨hrE, _, _, _⟩
    exact ⟨by rw [hrE, hPP.2.2.2.2.1 "i_k" (by decide)]; simpa [sti0] using hIK,
      by rw [hrE, hPP.2.2.2.2.1 "i_t" (by decide)]; simpa [sti0] using hIT,
      by rw [hrE, hPP.2.2.2.2.1 "i_bh" (by decide)]; simpa [sti0] using hIBH,
      by rw [hrE, hPP.2.2.2.2.1 "n_bh" (by decide)]; simpa [sti0] using hNBH,
      by rw [hrE, hPP.2.2.2.2.1 "d_q" (by decide)]; simpa [sti0] using hDQ,
      by rw [hrE, hPP.2.2.2.2.1 "d_k" (by decide)]; simpa [sti0] using hDK,
      by rw [hrE, hPP.2.2.2.2.1 "d_s" (by decide)]; simpa [sti0] using hDS,
      by rw [hrE, hPP.2.2.2.2.1 "b_q" (by decide)]; simpa [sti0] using hBQ,
      by rw [hrE, hPP.2.2.2.2.1 "b_k" (by decide)]; simpa [sti0] using hBK,
      by rw [hrE, hPP.2.2.2.2.1 "b_s" (by decide)]; simpa [sti0] using hBS,
      by rw [hrE]; exact hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp),
      by rw [hrE]; exact hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp),
      by rw [hrE]; exact hPP.2.2.2.2.2 ⟨.real, [BT, BT], "b_ds"⟩ (by simp)⟩
  · rintro stL ⟨hIK, hIT, hIBH, _, hDQ, hDK, hDS, hBQ, hBK, _, hBDQ, hBDK, hBDS⟩
    refine ExecStruct.pureBlock
      (S := [⟨.real, [BT, BT], "b_ds"⟩, ⟨.real, [BT, BT], "d_s"⟩, ⟨.real, [BT, BK], "b_dq"⟩,
        ⟨.real, [BT], "d_q"⟩, ⟨.real, [BT, BK], "b_k"⟩, ⟨.real, [BT, BK], "b_dk"⟩,
        ⟨.real, [BT], "d_k"⟩, ⟨.real, [BK, BT], "b_q"⟩])
      (X := ["i_k", "i_t", "i_bh"]) (l := [_, _, _])
      (fun rk hrk => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
        rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> assumption)
      (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
    intro stP hPP
    have hIKp : stP.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hPP.2.2.2.2.1 "i_k" (by decide)]; exact hIK
    have hITp : stP.regs .nat [] "i_t" = some (Tile.scalar it) := by rw [hPP.2.2.2.2.1 "i_t" (by decide)]; exact hIT
    have hIBHp : stP.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hPP.2.2.2.2.1 "i_bh" (by decide)]; exact hIBH
    let bpdq : BlockPtr := BlockPtr.mk dq (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
    let bpdk : BlockPtr := BlockPtr.mk dk (ibh * s_qk_h) [T, K] [BT, BK] [s_qk_t, s_qk_d] [it * BT, ik * BK]
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdq⟩) (OpStruct.of_memFree (A := ALoop nV) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIKp, hITp, hIBHp, Tile.bop, NumericDType.mul, bpdq]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdk⟩) (OpStruct.of_memFree (A := ALoop nV) (by simp [opMemFree, opMemFreeList]) (by
      simp [evalOp, hIKp, hITp, hIBHp, Tile.bop, NumericDType.mul, bpdk]
      rw [← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop nV) (A₁ := ADq)
      (S := [⟨.real, [BT, BK], "b_dq"⟩]) (ptrs := ⟨fun _ => bpdq⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dq"⟩ (by simp))
      (by simp [opPureTotal])
      (fun i hi => by
        simp only [TileShape.indexToList, bpdq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq] at hi ⊢
        left; left; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      (fun reg o hA => by
        rcases hA with hL | ⟨hr, dr, dc, hdr, hdc, ht, hk, ho⟩
        · exact Or.inl hL
        · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
          · simp [TileShape.indexToList, bpdq, BlockPtr.inBounds_2d_offsets, ht, hk]
          · dsimp only at ho; simp [TileShape.indexToList, bpdq, BlockPtr.address_2d_offsets, ho])) ?_
    rintro stS1 ⟨hrS1, _, _, _⟩
    refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ADq) (A₁ := AFinal)
      (S := [⟨.real, [BT, BK], "b_dk"⟩]) (ptrs := ⟨fun _ => bpdk⟩)
      (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1]))
      (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [hrS1] using hPP.2.2.2.2.2 ⟨.real, [BT, BK], "b_dk"⟩ (by simp))
      (by simp [opPureTotal])
      (fun i hi => by
        simp only [TileShape.indexToList, bpdk, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
          decide_eq_true_eq] at hi ⊢
        left; right; exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      (fun reg o hA => by
        rcases hA with hD | ⟨hr, dr, dc, hdr, hdc, ht, hk, ho⟩
        · exact Or.inl hD
        · refine Or.inr ⟨(⟨dr, hdr⟩, ⟨dc, hdc⟩, PUnit.unit), ?_, hr.symm, ?_⟩
          · simp [TileShape.indexToList, bpdk, BlockPtr.inBounds_2d_offsets, ht, hk]
          · dsimp only at ho; simp [TileShape.indexToList, bpdk, BlockPtr.address_2d_offsets, ho])).weaken
      (fun _ h => h) (fun _ _ => trivial)

/-- Structural opaque-FP theorem for `chunk_retention_ops.backwardQKVKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention_ops/chunk_retention_ops.py:356` (`grid = (NK, NT, B * H)`). -/
theorem chunkRetentionOps_backwardQKV_structural (q k v h «do» dh dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT NK BH : Nat)
    (hH : 0 < H) (hBT : 0 < BT) (hBV : 0 < BV) (hNT : NT ≤ (T + BT - 1) / BT)
    (hSqkd : 0 < s_qk_d) (hSqkt : K * s_qk_d ≤ s_qk_t) (hSqkh : T * s_qk_t ≤ s_qk_h)
    (hSvd : 0 < s_vo_d) (hSvt : V * s_vo_d ≤ s_vo_t) (hSvh : T * s_vo_t ≤ s_vo_h)
    (hDqDk : dq ≠ dk) (hDqDv : dq ≠ dv) (hDkDv : dk ≠ dv)
    (s : BlockState) :
    GridStructural
      (ChunkRetentionOps.Whole001.Source.backwardQKVKernel q k v h «do» dh dq dk dv
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT).toAlgKernel
      ⟨[NK, NT, BH]⟩
      (fun idx => chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetBwdQKVReadDom q k v h «do» dh s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t
        T K V BT BK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NT, BH]⟩) (a : RegionName × Nat), chunkRetBwdQKVOwn dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BH
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = dq ∧ a.2 < BH * s_qk_h) ∨
      (a.1 = dk ∧ a.2 < BH * s_qk_h) ∨
      (a.1 = dv ∧ a.2 < NK * BH * s_vo_h)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_)
      (chunkRetention_backwardQKV_disjoint dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        T K V BT BK NK NT BH hSqkd hSqkt hSqkh hSvd hSvt hSvh hDqDk hDqDv hDkDv),
    fun idx a ha => chunkRetentionOps_backwardQKV_foot_inBounds dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      T K V BT BK NK NT BH hSqkd hSqkt hSqkh hSvd hSvt hSvh idx a ha⟩
  have hitLe : idx.toPids 1 * BT ≤ T := by
    have h1 : idx.toPids 1 + 1 ≤ (T + BT - 1) / BT := Nat.le_trans (grid3_pid1_lt idx) hNT
    have h2 : (idx.toPids 1 + 1) * BT ≤ (T + BT - 1) / BT * BT := Nat.mul_le_mul_right BT h1
    have h3 : (T + BT - 1) / BT * BT ≤ T + BT - 1 := Nat.div_mul_le_self _ _
    rw [Nat.add_mul, Nat.one_mul] at h2; omega
  have hProg := chunkRetentionOps_backwardQKV_program q k v h «do» dh dq dk dv
    s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
    hH hBV (st.withGridIndex idx) (by simpa [BlockState.withGridIndex, BlockState.withPids] using hitLe)
  simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
    withGridIndex_numPids_3d_2] using hProg

theorem chunkRetentionOps_backwardH_toAlgorithm (q «do» dh d_ht d_h0 : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) (USE_FINAL_GRAD STORE_INITIAL_GRAD : Bool) :
    (ChunkRetentionOps.Whole001.Source.backwardHKernel q «do» dh d_ht d_h0
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      USE_FINAL_GRAD STORE_INITIAL_GRAD).toAlgorithm? =
    Except.ok (ChunkRetentionOps.Whole001.Source.backwardHKernel q «do» dh d_ht d_h0
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      USE_FINAL_GRAD STORE_INITIAL_GRAD).toAlgKernel := by
  rfl

/-- Per-kernel in-bounds write theorem for `chunk_retention_ops.backwardHKernel`. -/
theorem chunkRetentionOps_backwardH_foot_inBounds (dh d_h0 : RegionName)
    (s_h_h s_h_t K V BK BV NT NK NV BH : Nat) (STORE_INITIAL_GRAD : Bool)
    (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat)
    (hOwn : chunkRetBwdHOwn dh d_h0 s_h_h s_h_t K V BK BV NT STORE_INITIAL_GRAD
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = dh ∧ a.2 < BH * s_h_h) ∨
    (STORE_INITIAL_GRAD = Bool.true ∧ a.1 = d_h0 ∧ a.2 < BH * K * V) :=
  chunkRetention_forwardH_foot_inBounds dh d_h0 s_h_h s_h_t K V BK BV NT NK NV BH
    STORE_INITIAL_GRAD hSht hShh idx a hOwn

private theorem chunkRetentionOps_backwardH_program (q «do» dh d_ht d_h0 : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT : Nat) (USE_FINAL_GRAD STORE_INITIAL_GRAD : Bool)
    (hH : 0 < H) (hNT1 : 1 ≤ NT) (s : BlockState) :
    ProgramStructural
      (ChunkRetentionOps.Whole001.Source.backwardHKernel q «do» dh d_ht d_h0
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
        USE_FINAL_GRAD STORE_INITIAL_GRAD).toAlgKernel
      (chunkRetBwdHOwn dh d_h0 s_h_h s_h_t K V BK BV NT STORE_INITIAL_GRAD (s.pids 0) (s.pids 1) (s.pids 2))
      (chunkRetBwdHReadDom q «do» d_ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT
        USE_FINAL_GRAD (s.pids 0) (s.pids 1) (s.pids 2))
      s := by
  let ik := s.pids 0
  let iv := s.pids 1
  let ibh := s.pids 2
  let W := chunkRetBwdHOwn dh d_h0 s_h_h s_h_t K V BK BV NT STORE_INITIAL_GRAD ik iv ibh
  let R := chunkRetBwdHReadDom q «do» d_ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d T K V BT BK BV NT
    USE_FINAL_GRAD ik iv ibh
  let ALoop : Int → WriteFootprint := fun rev a =>
    R a ∨ (a.1 = dh ∧ ∃ it : Nat, (-(it : Int)) < rev ∧ it < NT ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ ik * BK + r < K ∧ iv * BV + c < V ∧
        a.2 = ibh * s_h_h + it * K * V + (ik * BK + r) * s_h_t + (iv * BV + c))
  let AFinal : WriteFootprint := fpOr (ALoop 1)
    (fun a => STORE_INITIAL_GRAD = Bool.true ∧ a.1 = d_h0 ∧
      ∃ r c : Nat, r < BK ∧ c < BV ∧ ik * BK + r < K ∧ iv * BV + c < V ∧
        a.2 = ibh * K * V + (ik * BK + r) * V + (iv * BV + c))
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with ⟨hr, it, hit, r, c, hrB, hcB, hk, hv, ho⟩ | h0
    · exact Or.inl (Or.inr ⟨hr, it, by omega, hit, r, c, hrB, hcB, hk, hv, ho⟩)
    · exact Or.inr h0)
  change ExecStruct W R AFinal
    (ChunkRetentionOps.Whole001.Source.backwardHKernel q «do» dh d_ht d_h0
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
      USE_FINAL_GRAD STORE_INITIAL_GRAD).toAlgKernel.body s (fun _ => True)
  dsimp only [ChunkRetentionOps.Whole001.Source.backwardHKernel, ComputeKernel.toAlgKernel,
    ChunkRetentionOps.Whole001.Source.backwardHSignature]
  refine ExecStruct.flatten_ifThen_true ?_
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ik) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ik]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (ibh : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
  refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ((ibh % H : Nat) : Int)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
    try dsimp only [Op.tritonMod]
    rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (ibh : Int)) (Tile.scalar (H : Int)) (by simp)
      (evalOp_intRequire_eq _ _ _ (by simp [Tile.cop, ComparableDType.ne]; rfl) (by simp)
        (fun _ => by simp [Tile.cop, ComparableDType.ne]; omega))]
    simp [Tile.bop, int_tmod_nat]))) ?_; rintro _ rfl
  refine ExecStruct.pureBlock (S := [⟨.int, [], "i_h"⟩]) (X := ["i_k", "i_v", "i_bh"])
    (l := [_, _, _, _])
    (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
    (by simp [pureBlockOk, pureStmtOk, opPureTotal, isConstTrue, -List.contains_eq_mem]; rfl) ?_
  intro st0 hP0
  let Inv : Int → BlockState → Prop := fun _ st =>
    st.regs .nat [] "i_k" = some (Tile.scalar ik) ∧
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) ∧
    (st.regs .real [] "b_b").isSome = Bool.true ∧
    (st.regs .real [BT] "d_i").isSome = Bool.true ∧
    (st.regs .real [BK, BV] "b_dh").isSome = Bool.true
  have hIK0 : st0.regs .nat [] "i_k" = some (Tile.scalar ik) := by rw [hP0.2.2.2.2.1 "i_k" (by decide)]; simp
  have hIV0 : st0.regs .nat [] "i_v" = some (Tile.scalar iv) := by rw [hP0.2.2.2.2.1 "i_v" (by decide)]; simp
  have hIBH0 : st0.regs .int [] "i_bh" = some (Tile.scalar (ibh : Int)) := by rw [hP0.2.2.2.2.1 "i_bh" (by decide)]; simp
  have hBB0 : (st0.regs .real [] "b_b").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [], "b_b"⟩ (by simp)
  have hDI0 : (st0.regs .real [BT] "d_i").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BT], "d_i"⟩ (by simp)
  have hBDH0 : (st0.regs .real [BK, BV] "b_dh").isSome = Bool.true := hP0.2.2.2.2.2 ⟨.real, [BK, BV], "b_dh"⟩ (by simp)
  refine ExecStruct.cons (ExecStruct.ifThen (W := W) (A₀ := R) (A₁ := R) (P := Inv (-((NT - 1 : Nat) : Int)))
    (b := USE_FINAL_GRAD) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_) ?_
  · cases huse : USE_FINAL_GRAD with
    | «false» =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨⟨hIK0, hIV0, hIBH0, hBB0, hDI0, hBDH0⟩, fun _ h => h⟩
    | «true» =>
      simp only [↓reduceIte]
      let bpdht : BlockPtr := BlockPtr.mk d_ht (ibh * K * V) [K, V] [BK, BV] [V, 1] [ik * BK, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdht⟩)
        (OpStruct.of_memFree (A := R) (by simp [opMemFree, opMemFreeList]) (by
          simp [evalOp, hIK0, hIV0, hIBH0, Tile.bop, NumericDType.mul, bpdht]
          rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.assign_op_ex (P := Inv (-((NT - 1 : Nat) : Int))) ?_
        (fun _ => ⟨by simp [hIK0], by simp [hIV0], by simp [hIBH0], by simp [hBB0], by simp [hDI0], by simp⟩)
      exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdht⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun i hi => by
          simp only [TileShape.indexToList, bpdht, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; left; exact ⟨huse, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
  · intro st1 hInv0
    refine ExecStruct.cons (ExecStruct.mono_init
      (ExecStruct.forRangeInt_one (W := W) (A := ALoop) (Inv := Inv)
        (a := -((NT - 1 : Nat) : Int)) (b := (1 : Int)) (by omega) ?_ ?_ ?_ hInv0 ?_)
      (fun _ h => by rcases h with hR | ⟨_, it, hlt, hit, _⟩; exact hR; omega)) ?_
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by
        simp [evalOp, hNT1, Tile.bop, Tile.cop, NumericDType.sub, ComparableDType.ge])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, NumericDType.sub])
    · exact OpStruct.of_memFree (by simp [opMemFree]) (by simp)
    · intro rev hrevLo hrevHi stI ⟨hIK, hIV, hIBH, hBB, hDI, hBDH⟩
      let it : Nat := (-rev).toNat
      have hitInt : (it : Int) = -rev := Int.toNat_of_nonneg (by omega)
      have hitLt : it < NT := by omega
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (it : Int))
        (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree]) (by
          simp [Tile.bop, NumericDType.sub]; apply congrArg Tile.scalar; exact hitInt.symm))) ?_; rintro _ rfl
      let bpq : BlockPtr := BlockPtr.mk q (ibh * s_qk_h) [K, T] [BK, BT] [s_qk_d, s_qk_t] [ik * BK, it * BT]
      let bpdo : BlockPtr := BlockPtr.mk «do» (ibh * s_vo_h) [T, V] [BT, BV] [s_vo_t, s_vo_d] [it * BT, iv * BV]
      let bpdh : BlockPtr := BlockPtr.mk dh (ibh * s_h_h + it * K * V) [K, V] [BK, BV] [s_h_t, 1] [ik * BK, iv * BV]
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpq⟩) (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIK, hIBH, Tile.bop, NumericDType.mul, bpq]
        rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdo⟩) (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIV, hIBH, Tile.bop, NumericDType.mul, bpdo]
        rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdh⟩) (OpStruct.of_memFree (A := ALoop rev) (by simp [opMemFree, opMemFreeList]) (by
        simp [evalOp, hIK, hIV, hIBH, Tile.bop, NumericDType.mul, NumericDType.add, bpdh]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop rev) (A₁ := ALoop (rev + 1))
        (S := [⟨.real, [BK, BV], "b_dh"⟩]) (ptrs := ⟨fun _ => bpdh⟩)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hBDH)
        (by simp [opPureTotal])
        (fun i hi => by
          simp only [TileShape.indexToList, bpdh, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
            decide_eq_true_eq, Nat.mul_one] at hi ⊢
          left; exact ⟨rfl, it, hitLt, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
        (fun reg o hA1 => by
          rcases hA1 with hR | ⟨hr, it', hit', hitN, r, c, hrB, hcB, hk, hv, ho⟩
          · exact Or.inl (Or.inl hR)
          · by_cases hlt : -(it' : Int) < rev
            · exact Or.inl (Or.inr ⟨hr, it', hlt, hitN, r, c, hrB, hcB, hk, hv, ho⟩)
            · have hEq : it' = it := by omega
              subst hEq
              refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bpdh, BlockPtr.inBounds_2d_offsets, hk, hv]
              · dsimp only at ho; simp [TileShape.indexToList, bpdh, BlockPtr.address_2d_offsets, ho])) ?_
      rintro stS ⟨hrS, _, _, _⟩
      -- b_q = load(p_q); b_q = (b_q * scale).to(b_q.dtype); b_do = load(p_do)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbq => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpq⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS]))
          (fun i hi => by
            simp only [TileShape.indexToList, bpq, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; left; right; exact ⟨rfl, it, hitLt, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      refine ExecStruct.cons_assign_pureTotal (S := [⟨.real, [BK, BT], "b_q"⟩])
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
        (by simp [opPureTotal]) (fun vbq1 => ?_)
      refine ExecStruct.cons_assign_op_ex ?_ (fun vbdo => ?_)
      · exact OpStruct.load_blockPtr_none (ptrs := ⟨fun _ => bpdo⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS]))
          (fun i hi => by
            simp only [TileShape.indexToList, bpdo, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq] at hi ⊢
            left; right; exact ⟨rfl, it, hitLt, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
      -- actual_length, d_b, b_dh via pureBlock (i_t is .int so T - i_t*BT is signed Int subtraction)
      refine (pureBlockOk_sound W (ALoop (rev + 1)) ["i_k", "i_v", "i_bh", "b_b", "d_i"] [_, _, _]
        [⟨.int, [], "i_t"⟩, ⟨.real, [], "b_b"⟩, ⟨.real, [BK, BV], "b_dh"⟩,
         ⟨.real, [BK, BT], "b_q"⟩, ⟨.real, [BT, BV], "b_do"⟩, ⟨.real, [BT], "d_i"⟩] _ _
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl
          · simp [hrS]
          · simpa [hrS] using hBB
          · simpa [hrS] using hBDH
          · simp
          · simp
          · simpa [hrS] using hDI)
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl)).weaken (fun _ h => h) ?_
      intro stE hPE
      exact ⟨by rw [hPE.2.2.2.2.1 "i_k" (by decide)]; simpa [hrS] using hIK,
        by rw [hPE.2.2.2.2.1 "i_v" (by decide)]; simpa [hrS] using hIV,
        by rw [hPE.2.2.2.2.1 "i_bh" (by decide)]; simpa [hrS] using hIBH,
        by rw [hPE.2.2.2.2.1 "b_b" (by decide)]; simpa [hrS] using hBB,
        by rw [hPE.2.2.2.2.1 "d_i" (by decide)]; simpa [hrS] using hDI,
        hPE.2.2.2.2.2 ⟨.real, [BK, BV], "b_dh"⟩ (by simp)⟩
    · rintro stL ⟨hIK, hIV, hIBH, _, _, hBDH⟩
      refine ExecStruct.ifThen (W := W) (A₀ := ALoop 1) (A₁ := AFinal) (P := fun _ => True)
        (b := STORE_INITIAL_GRAD) (OpStruct.of_memFree (by simp [opMemFree]) (by simp)) ?_
      cases hsg : STORE_INITIAL_GRAD with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact ⟨trivial, fun a ha => ha.elim id (fun h => by simp [hsg] at h)⟩
      | «true» =>
        simp only [↓reduceIte]
        let bpdh0 : BlockPtr := BlockPtr.mk d_h0 (ibh * K * V) [K, V] [BK, BV] [V, 1] [ik * BK, iv * BV]
        refine ExecStruct.cons (ExecStruct.assign_op (v := ⟨fun _ => bpdh0⟩)
          (OpStruct.of_memFree (A := ALoop 1) (by simp [opMemFree, opMemFreeList]) (by
            simp [evalOp, hIK, hIV, hIBH, Tile.bop, NumericDType.mul, bpdh0]
            rw [← Int.natCast_mul, ← Int.natCast_mul, Int.toNat_natCast]))) ?_; rintro _ rfl
        refine (ExecStruct.store_blockPtr_none_pure (W := W) (A₀ := ALoop 1) (A₁ := AFinal)
          (S := [⟨.real, [BK, BV], "b_dh"⟩]) (ptrs := ⟨fun _ => bpdh0⟩)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hBDH)
          (by simp [opPureTotal])
          (fun i hi => by
            simp only [TileShape.indexToList, bpdh0, BlockPtr.inBounds_2d_offsets, BlockPtr.address_2d_offsets,
              decide_eq_true_eq, Nat.mul_one] at hi ⊢
            right; exact ⟨hsg, rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi.1, hi.2, by ring⟩)
          (fun reg o hA => by
            rcases hA with hL | ⟨_, hr, r, c, hrB, hcB, hk, hv, ho⟩
            · exact Or.inl hL
            · refine Or.inr ⟨(⟨r, hrB⟩, ⟨c, hcB⟩, PUnit.unit), ?_, hr.symm, ?_⟩
              · simp [TileShape.indexToList, bpdh0, BlockPtr.inBounds_2d_offsets, hk, hv]
              · dsimp only at ho; simp [TileShape.indexToList, bpdh0, BlockPtr.address_2d_offsets, ho])).weaken
          (fun _ h => h) (fun _ _ => trivial)

/-- Structural opaque-FP theorem for `chunk_retention_ops.backwardHKernel`.
Host launch site: `bench/tritonbench_g/chunk_retention_ops/chunk_retention_ops.py:331` (`grid = (NK, NV, B * H)`). -/
theorem chunkRetentionOps_backwardH_structural (q «do» dh d_ht d_h0 : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t : Nat) (scale : ℝ)
    (H T K V BT BK BV NT NK NV BH : Nat) (USE_FINAL_GRAD STORE_INITIAL_GRAD : Bool)
    (hH : 0 < H) (hNT1 : 1 ≤ NT) (hSht : s_h_t = V) (hShh : NT * (K * V) ≤ s_h_h)
    (hDisjOut : STORE_INITIAL_GRAD = Bool.true → dh ≠ d_h0) (s : BlockState) :
    GridStructural
      (ChunkRetentionOps.Whole001.Source.backwardHKernel q «do» dh d_ht d_h0
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
        USE_FINAL_GRAD STORE_INITIAL_GRAD).toAlgKernel
      ⟨[NK, NV, BH]⟩
      (fun idx => chunkRetBwdHOwn dh d_h0 s_h_h s_h_t K V BK BV NT STORE_INITIAL_GRAD
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => chunkRetBwdHReadDom q «do» d_ht s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        T K V BT BK BV NT USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NK, NV, BH]⟩) (a : RegionName × Nat), chunkRetBwdHOwn dh d_h0 s_h_h s_h_t K V BK BV NT STORE_INITIAL_GRAD
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a →
      (a.1 = dh ∧ a.2 < BH * s_h_h) ∨
      (STORE_INITIAL_GRAD = Bool.true ∧ a.1 = d_h0 ∧ a.2 < BH * K * V)) := by
  refine ⟨GridStructural.ofProgram (fun st idx _ _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => chunkRetentionOps_backwardH_foot_inBounds dh d_h0 s_h_h s_h_t K V BK BV NT NK NV BH
      STORE_INITIAL_GRAD hSht hShh idx a ha⟩
  · simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using
      chunkRetentionOps_backwardH_program q «do» dh d_ht d_h0
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d s_h_h s_h_t scale H T K V BT BK BV NT
        USE_FINAL_GRAD STORE_INITIAL_GRAD hH hNT1 (st.withGridIndex idx)
  · rcases h₁ with ⟨hr₁, it₁, hit₁, r₁, c₁, hrB₁, hcB₁, hk₁, hv₁, ho₁⟩ | ⟨hsg, hr₁, r₁, c₁, hrB₁, hcB₁, hk₁, hv₁, ho₁⟩ <;>
    rcases h₂ with ⟨hr₂, it₂, hit₂, r₂, c₂, hrB₂, hcB₂, hk₂, hv₂, ho₂⟩ | ⟨hsg₂, hr₂, r₂, c₂, hrB₂, hcB₂, hk₂, hv₂, ho₂⟩
    · have hkv1 := linear2_lt hk₁ hv₁
      have hkv2 := linear2_lt hk₂ hv₂
      have htkv1 := Nat.lt_of_lt_of_le (linear2_lt hit₁ hkv1) hShh
      have htkv2 := Nat.lt_of_lt_of_le (linear2_lt hit₂ hkv2) hShh
      have hEq : i₁.toPids 2 * s_h_h + (it₁ * (K * V) + ((i₁.toPids 0 * BK + r₁) * V + (i₁.toPids 1 * BV + c₁))) =
          i₂.toPids 2 * s_h_h + (it₂ * (K * V) + ((i₂.toPids 0 * BK + r₂) * V + (i₂.toPids 1 * BV + c₂))) := by
        have := ho₁.symm.trans ho₂; rw [hSht] at this
        linarith [mul_assoc it₁ K V, mul_assoc it₂ K V]
      have ⟨h2eq, hrem⟩ := stride2_inj htkv1 htkv2 hEq
      have ⟨_, hkvEq⟩ := stride2_inj hkv1 hkv2 hrem
      have ⟨hkeq, hveq⟩ := stride2_inj hv₁ hv₂ hkvEq
      have ⟨h0eq, _⟩ := stride2_inj hrB₁ hrB₂ hkeq
      have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDisjOut hsg₂ (hr₁.symm.trans hr₂)
    · exact hDisjOut hsg (hr₂.symm.trans hr₁)
    · have hkv1 := linear2_lt hk₁ hv₁
      have hkv2 := linear2_lt hk₂ hv₂
      have hEq : i₁.toPids 2 * (K * V) + ((i₁.toPids 0 * BK + r₁) * V + (i₁.toPids 1 * BV + c₁)) =
          i₂.toPids 2 * (K * V) + ((i₂.toPids 0 * BK + r₂) * V + (i₂.toPids 1 * BV + c₂)) := by
        have := ho₁.symm.trans ho₂
        linarith [mul_assoc (i₁.toPids 2) K V, mul_assoc (i₂.toPids 2) K V]
      have ⟨h2eq, hkvEq⟩ := stride2_inj hkv1 hkv2 hEq
      have ⟨hkeq, hveq⟩ := stride2_inj hv₁ hv₂ hkvEq
      have ⟨h0eq, _⟩ := stride2_inj hrB₁ hrB₂ hkeq
      have ⟨h1eq, _⟩ := stride2_inj hcB₁ hcB₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)

end ChunkRetentionOpsRow

/-! ## Row 10: `fused_recurrent_delta` (`FusedRecurrentDelta.Runtime.forwardKernel`, `backwardKernel`) -/

section FusedRecurrentDeltaRow

open VeriTile.Bench.Repairs.FusedRecurrentDelta.Runtime

/-- Owned output cells of 3D program `(i_v, 0, i_bh)` in `fused_recurrent_delta.forwardKernel`
(in-place `v`, output `o`, and optional `ht` when `STORE_FINAL_STATE = true`; host asserts `NK = 1` so `i_k = 0`). -/
def fusedRecDeltaFwdOwn (v o ht : RegionName) (s_vo_h T K V BK BV : Nat)
    (STORE_FINAL_STATE : Bool) (i_v i_bh : Nat) : WriteFootprint :=
  let ownV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ t dv : Nat, t < T ∧ dv < BV ∧ i_v * BV + dv < V ∧
      a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv)
  let ownO : WriteFootprint := fun a =>
    a.1 = o ∧ ∃ t dv : Nat, t < T ∧ dv < BV ∧ i_v * BV + dv < V ∧
      a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv)
  let ownHt : WriteFootprint := fun a =>
    STORE_FINAL_STATE = Bool.true ∧ a.1 = ht ∧
      ∃ dk dv : Nat, dk < BK ∧ dk < K ∧ dv < BV ∧ i_v * BV + dv < V ∧
        a.2 = i_bh * K * V + dk * V + (i_v * BV + dv)
  fpOr (fpOr ownV ownO) ownHt

/-- Tight per-program read footprint for `fused_recurrent_delta.forwardKernel` (`q`, `k`, `v`, `beta`,
and optional `h0` when `USE_INITIAL_STATE = true`). -/
def fusedRecDeltaFwdReadDom (q k v beta h0 : RegionName)
    (s_qk_h s_vo_h T K V BK BV : Nat) (USE_INITIAL_STATE IS_HEADWISE_BETA : Bool)
    (i_v i_bh : Nat) : WriteFootprint :=
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ t dk : Nat, t < T ∧ dk < BK ∧ dk < K ∧ a.2 = i_bh * s_qk_h + t * K + dk
  let readK : WriteFootprint := fun a =>
    a.1 = k ∧ ∃ t dk : Nat, t < T ∧ dk < BK ∧ dk < K ∧ a.2 = i_bh * s_qk_h + t * K + dk
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ t dv : Nat, t < T ∧ dv < BV ∧ i_v * BV + dv < V ∧
      a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv)
  let readBeta : WriteFootprint := fun a =>
    a.1 = beta ∧
    if IS_HEADWISE_BETA = Bool.true then
      ∃ t dv : Nat, t < T ∧ dv < BV ∧ i_v * BV + dv < V ∧
        a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv)
    else
      ∃ t : Nat, t < T ∧ a.2 = i_bh * T + t
  let readH0 : WriteFootprint := fun a =>
    USE_INITIAL_STATE = Bool.true ∧ a.1 = h0 ∧
      ∃ dk dv : Nat, dk < BK ∧ dk < K ∧ dv < BV ∧ i_v * BV + dv < V ∧
        a.2 = i_bh * K * V + dk * V + (i_v * BV + dv)
  fpOr (fpOr (fpOr readQ readK) (fpOr readV readBeta)) readH0

theorem fusedRecurrentDelta_forward_toAlgorithm
    (q k v beta o h0 ht : RegionName) (s_qk_h s_vo_h B H T K V BK BV : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA : Bool) :
    (FusedRecurrentDelta.Runtime.forwardKernel q k v beta o h0 ht s_qk_h s_vo_h B H T K V BK BV
      USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA).toAlgorithm? =
    Except.ok (FusedRecurrentDelta.Runtime.forwardKernel q k v beta o h0 ht s_qk_h s_vo_h B H T K V BK BV
      USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA).toAlgKernel := by
  cases USE_INITIAL_STATE <;> cases STORE_FINAL_STATE <;> cases IS_HEADWISE_BETA <;> rfl

/-- Per-kernel in-bounds write theorem for `fused_recurrent_delta.forwardKernel`. -/
theorem fusedRecurrentDelta_forward_foot_inBounds (v o ht : RegionName)
    (s_vo_h T K V BK BV NV BH : Nat) (STORE_FINAL_STATE : Bool)
    (hSvh : T * V ≤ s_vo_h)
    (idx : GridIndex ⟨[NV, 1, BH]⟩) (a : RegionName × Nat)
    (hOwn : fusedRecDeltaFwdOwn v o ht s_vo_h T K V BK BV STORE_FINAL_STATE (idx.toPids 0) (idx.toPids 2) a) :
    (a.1 = v ∧ a.2 < BH * s_vo_h) ∨
    (a.1 = o ∧ a.2 < BH * s_vo_h) ∨
    (STORE_FINAL_STATE = Bool.true ∧ a.1 = ht ∧ a.2 < BH * K * V) := by
  rcases hOwn with (⟨hr, t, dv, htlt, _, hv, ho⟩ | ⟨hr, t, dv, htlt, _, hv, ho⟩) | ⟨hsf, hr, dk, dv, _, hk, _, hv, ho⟩
  · left; refine ⟨hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt htlt hv) hSvh)
    rw [ho]; omega
  · right; left; refine ⟨hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt htlt hv) hSvh)
    rw [ho]; omega
  · right; right; refine ⟨hsf, hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (linear2_lt hk hv)
    rw [ho]; linarith [mul_assoc (idx.toPids 2) K V, mul_assoc BH K V]

private theorem fusedRecurrentDelta_forward_program
    (q k v beta o h0 ht : RegionName) (s_qk_h s_vo_h B H T K V BK BV : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA : Bool)
    (s : BlockState) (hik0 : s.pids 1 = 0)
    (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    ProgramStructural
      (FusedRecurrentDelta.Runtime.forwardKernel q k v beta o h0 ht s_qk_h s_vo_h B H T K V BK BV
        USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA).toAlgKernel
      (fusedRecDeltaFwdOwn v o ht s_vo_h T K V BK BV STORE_FINAL_STATE (s.pids 0) (s.pids 2))
      (fusedRecDeltaFwdReadDom q k v beta h0 s_qk_h s_vo_h T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA
        (s.pids 0) (s.pids 2))
      s := by
  let iv := s.pids 0
  let ibh := s.pids 2
  let W := fusedRecDeltaFwdOwn v o ht s_vo_h T K V BK BV STORE_FINAL_STATE iv ibh
  let R := fusedRecDeltaFwdReadDom q k v beta h0 s_qk_h s_vo_h T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA iv ibh
  let ALoop : Nat → WriteFootprint := fun lim a =>
    R a ∨
    (a.1 = v ∧ ∃ t dv : Nat, t < lim ∧ t < T ∧ dv < BV ∧ iv * BV + dv < V ∧
      a.2 = ibh * s_vo_h + t * V + (iv * BV + dv)) ∨
    (a.1 = o ∧ ∃ t dv : Nat, t < lim ∧ t < T ∧ dv < BV ∧ iv * BV + dv < V ∧
      a.2 = ibh * s_vo_h + t * V + (iv * BV + dv))
  let AFinal : WriteFootprint := fpOr (ALoop T)
    (fun a => STORE_FINAL_STATE = Bool.true ∧ a.1 = ht ∧
      ∃ dk dv : Nat, dk < BK ∧ dk < K ∧ dv < BV ∧ iv * BV + dv < V ∧
        a.2 = ibh * K * V + dk * V + (iv * BV + dv))
  refine ProgramStructural.ofExecStruct (A₁ := AFinal) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with (⟨hr, t, dv, htlt, hdv, hv, ho⟩ | ⟨hr, t, dv, htlt, hdv, hv, ho⟩) | hht
    · exact Or.inl (Or.inr (Or.inl ⟨hr, t, dv, htlt, htlt, hdv, hv, ho⟩))
    · exact Or.inl (Or.inr (Or.inr ⟨hr, t, dv, htlt, htlt, hdv, hv, ho⟩))
    · exact Or.inr hht)
  let pqAt : Nat → Tile .ptr [BK] := fun t => ⟨fun i => (q, ibh * s_qk_h + t * K + i.1.val)⟩
  let pkAt : Nat → Tile .ptr [BK] := fun t => ⟨fun i => (k, ibh * s_qk_h + t * K + i.1.val)⟩
  let pvAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (v, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let poAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (o, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pbVecAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (beta, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pbScAt : Nat → Tile .ptr [] := fun t => Tile.scalar (beta, ibh * T + t)
  let maskBK : Tile .bool [BK] := ⟨fun i => decide (i.1.val < K)⟩
  let maskBV : Tile .bool [BV] := ⟨fun i => decide (iv * BV + i.1.val < V)⟩
  let maskKV : Tile .bool [BV, BK] := ⟨fun i => decide (i.2.1.val < K) && decide (iv * BV + i.1.val < V)⟩
  let ph0Tile : Tile .ptr [BV, BK] := ⟨fun i => (h0, ibh * K * V + i.2.1.val * V + (iv * BV + i.1.val))⟩
  let phtTile : Tile .ptr [BV, BK] := ⟨fun i => (ht, ibh * K * V + i.2.1.val * V + (iv * BV + i.1.val))⟩
  -- Shared loop invariant specialized to `IS_HEADWISE_BETA`
  let Inv : Nat → BlockState → Prop := fun t st =>
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
    st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
    st.regs .ptr [BK] "p_q" = some (pqAt t) ∧
    st.regs .ptr [BK] "p_k" = some (pkAt t) ∧
    st.regs .ptr [BV] "p_v" = some (pvAt t) ∧
    st.regs .ptr [BV] "p_o" = some (poAt t) ∧
    (if IS_HEADWISE_BETA = Bool.true then st.regs .ptr [BV] "p_beta" = some (pbVecAt t)
     else st.regs .ptr [] "p_beta" = some (pbScAt t)) ∧
    st.regs .bool [BK] "mask_bk" = some maskBK ∧
    st.regs .bool [BV] "mask_bv" = some maskBV ∧
    st.regs .bool [BV, BK] "mask_kv" = some maskKV ∧
    (st.regs .real [BV, BK] "h").isSome = Bool.true ∧
    (st.regs .real [] "scale").isSome = Bool.true
  let betaShape : TileShape := cond IS_HEADWISE_BETA [BV] []
  -- Prove all 8 Boolean specializations uniformly
  cases USE_INITIAL_STATE <;> cases STORE_FINAL_STATE <;> cases IS_HEADWISE_BETA
  all_goals
    dsimp only [FusedRecurrentDelta.Runtime.forwardKernel, ComputeKernel.toAlgKernel,
      FusedRecurrentDelta.Runtime.forwardSignature]
    -- Prologue: i_v, i_k, i_bh, p_q, p_k, p_v, p_beta, p_o, mask_bk, mask_bv, mask_kv, h
    refine ExecStruct.flatten_ifThen_true ?_
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [hik0]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pqAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pqAt]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pkAt]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pvAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pvAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    first
      | (refine ExecStruct.cons (ExecStruct.assign_op (v := pbVecAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pbVecAt]
          funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl)
      | (refine ExecStruct.cons (ExecStruct.assign_op (v := pbScAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, pbScAt]))) ?_; rintro _ rfl)
    refine ExecStruct.cons (ExecStruct.assign_op (v := poAt 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, poAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskBK) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.lt, maskBK]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskBV) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.lt, maskBV]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskKV) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.bop, Tile.expandDim, maskBK, maskBV, maskKV]))) ?_; rintro _ rfl
    refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
    -- Optional USE_INITIAL_STATE block (only present when USE_INITIAL_STATE = true)
    try (
      refine ExecStruct.cons (ExecStruct.assign_op (v := ph0Tile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, ph0Tile]))) ?_; rintro _ rfl
      refine ExecStruct.cons_hoisted_load [⟨.real, [BV, BK], "h"⟩] ?_
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
        (by simp [opPureTotal]) (fun _ vh1 => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := ph0Tile) (masks := maskKV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (by simp [opPureTotal])
          (fun i hi => by
            simp only [maskKV, Bool.and_eq_true, decide_eq_true_eq] at hi
            right; exact ⟨rfl, rfl, i.2.1.val, i.1.val, i.2.1.isLt, hi.1, i.1.isLt, hi.2, rfl⟩))
    -- Time loop: for _ in range(0, T)
    refine ExecStruct.cons (A₁ := ALoop T) (P := Inv T) ?_ ?_
    · refine ExecStruct.mono_init (A₀' := ALoop 0) ?_ ?_
      · refine ExecStruct.forRange_one (W := W) (A := ALoop) (Inv := Inv) (start := 0) (stop := T)
          (Nat.zero_le T)
          (by simp [Inv, hScale]) ?_
        intro t _ htlt stI ⟨hIV, hIK, hIBH, hPQ, hPK, hPV, hPO, hPB, hMBK, hMBV, hMKV, hHreg, hSc⟩
        let st0 := stI.setReg "_" .nat [] (Tile.scalar t)
        -- b_k = load(p_k); b_v = load(p_v); b_q = load(p_q) * scale
        refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbk => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := pkAt t) (masks := maskBK)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPK]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBK]))
            (by simp [opPureTotal])
            (fun i hi => by
              left; left; left; right; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbv => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := pvAt t) (masks := maskBV)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPV]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBV]))
            (by simp [opPureTotal])
            (fun i hi => by
              left; left; right; left; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        refine ExecStruct.cons_hoisted_load [⟨.real, [], "scale"⟩] ?_
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [st0] using hSc)
          (by simp [opPureTotal]) (fun _ vbq => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := pqAt t) (masks := maskBK)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPQ]))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBK]))
            (by simp [opPureTotal])
            (fun i hi => by
              left; left; left; left; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        -- _v_minus = sum(h * b_k[None, :], 1); b_v -= _v_minus
        refine ExecStruct.pureBlock
          (S := [⟨.real, [BV, BK], "h"⟩, ⟨.real, [BK], "b_k"⟩, ⟨.real, [BV], "b_v"⟩])
          (X := ["i_v", "i_k", "i_bh", "p_q", "p_k", "p_v", "p_o", "p_beta", "mask_bk", "mask_bv", "mask_kv", "h", "b_k", "b_q", "scale"])
          (l := [_, _])
          (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl
            · simpa [st0] using hHreg
            · simp
            · simp)
          (by simp [pureBlockOk, pureStmtOk, opPureTotal, -List.contains_eq_mem]; rfl) ?_
        intro stP1 hPP1
        -- b_beta = load(p_beta, ...)
        refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbb => ?_)
        · first
            | exact OpStruct.load_ptr_maskOther_pure (ptrs := pbVecAt t) (masks := maskBV)
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  have h1 := hPP1.2.2.2.2.1 "p_beta" (by decide) .ptr [BV]
                  simp [h1, st0]; simpa using hPB))
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  have h1 := hPP1.2.2.2.2.1 "mask_bv" (by decide) .bool [BV]
                  simp [h1, st0, hMBV]))
                (by simp [opPureTotal])
                (fun i hi => by
                  left; left; right; right; exact ⟨rfl, by simp only [↓reduceIte]; exact ⟨t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩⟩)
            | exact OpStruct.load_ptr_none (ptrs := pbScAt t)
                (OpStruct.of_memFree (by simp [opMemFree]) (by
                  have h1 := hPP1.2.2.2.2.1 "p_beta" (by decide) .ptr []
                  simp [h1, st0]; simpa using hPB))
                (fun _ => by
                  left; left; right; right; exact ⟨rfl, by simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨t, htlt, rfl⟩⟩)
        -- tl.store(p_v, b_v.to(...), mask=mask_bv) -> grows ALoop t to AMid
        let AMid : WriteFootprint := fun a =>
          ALoop t a ∨ (a.1 = v ∧ ∃ dv : Nat, dv < BV ∧ iv * BV + dv < V ∧
            a.2 = ibh * s_vo_h + t * V + (iv * BV + dv))
        refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := ALoop t) (A₁ := AMid)
          (S := [⟨.real, [BV], "b_v"⟩]) (ptrs := pvAt t) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have h1 := hPP1.2.2.2.2.1 "p_v" (by decide) .ptr [BV]
            simp [h1, st0, hPV]))
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hPP1.2.2.2.2.2 ⟨.real, [BV], "b_v"⟩ (by simp))
          (by simp [opPureTotal])
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have h1 := hPP1.2.2.2.2.1 "mask_bv" (by decide) .bool [BV]
            simp [h1, st0, hMBV]))
          (fun i hi => by left; left; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
          (fun reg off hA => hA.imp_right fun ⟨hr, dv, hdv, hv, ho⟩ =>
            ⟨(⟨dv, hdv⟩, PUnit.unit), decide_eq_true hv, hr.symm, ho.symm⟩)) ?_
        rintro stS1 ⟨hrS1, _, _, _⟩
        -- b_v *= b_beta; h += b_k[None, :] * b_v[:, None]; _o = h * b_q[None, :]; _o = sum(_o, 1)
        refine ExecStruct.pureBlock
          (S := [⟨.real, [BV], "b_v"⟩, ⟨.real, betaShape, "b_beta"⟩, ⟨.real, [BV, BK], "h"⟩,
            ⟨.real, [BK], "b_k"⟩, ⟨.real, [BK], "b_q"⟩])
          (X := ["i_v", "i_k", "i_bh", "p_q", "p_k", "p_v", "p_o", "p_beta", "mask_bk", "mask_bv", "mask_kv", "scale"])
          (l := [_, _, _, _])
          (fun rk hrk => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
            rcases hrk with rfl | rfl | rfl | rfl | rfl
            · rw [hrS1]; simpa using hPP1.2.2.2.2.2 ⟨.real, [BV], "b_v"⟩ (by simp)
            · simp [hrS1, betaShape]
            · rw [hrS1]; simp [hPP1.2.2.2.2.1 "h" (by decide), st0, hHreg]
            · rw [hrS1]; simp [hPP1.2.2.2.2.1 "b_k" (by decide)]
            · rw [hrS1]; simp [hPP1.2.2.2.2.1 "b_q" (by decide)])
          (by simp [pureBlockOk, pureStmtOk, opPureTotal, betaShape, -List.contains_eq_mem]; rfl) ?_
        intro stP2 hPP2
        -- tl.store(p_o, _o.to(...), mask=mask_bv) -> grows AMid to ALoop (t + 1)
        refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := AMid) (A₁ := ALoop (t + 1))
          (S := [⟨.real, [BV], "_o"⟩]) (ptrs := poAt t) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have h1 := hPP2.2.2.2.2.1 "p_o" (by decide) .ptr [BV]
            have h2 := hPP1.2.2.2.2.1 "p_o" (by decide) .ptr [BV]
            simp [h1, hrS1, h2, st0, hPO]))
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP2.2.2.2.2.2 ⟨.real, [BV], "_o"⟩ (by simp))
          (by simp [opPureTotal])
          (OpStruct.of_memFree (by simp [opMemFree]) (by
            have h1 := hPP2.2.2.2.2.1 "mask_bv" (by decide) .bool [BV]
            have h2 := hPP1.2.2.2.2.1 "mask_bv" (by decide) .bool [BV]
            simp [h1, hrS1, h2, st0, hMBV]))
          (fun i hi => by left; right; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
          (fun reg off hA1 => by
            rcases hA1 with hR | ⟨hr, t', dv, ht', htT, hdv, hv, ho⟩ | ⟨hr, t', dv, ht', htT, hdv, hv, ho⟩
            · exact Or.inl (Or.inl (Or.inl hR))
            · by_cases hlt : t' < t
              · exact Or.inl (Or.inl (Or.inr (Or.inl ⟨hr, t', dv, hlt, htT, hdv, hv, ho⟩)))
              · have hEq : t' = t := by omega
                subst hEq; exact Or.inl (Or.inr ⟨hr, dv, hdv, hv, ho⟩)
            · by_cases hlt : t' < t
              · exact Or.inl (Or.inl (Or.inr (Or.inr ⟨hr, t', dv, hlt, htT, hdv, hv, ho⟩)))
              · have hEq : t' = t := by omega
                subst hEq; exact Or.inr ⟨(⟨dv, hdv⟩, PUnit.unit), decide_eq_true hv, hr.symm, ho.symm⟩)) ?_
        rintro stS2 ⟨hrS2, _, _, _⟩
        -- Advance pointers: p_q += K; p_k += K; p_o += V; p_v += V; p_beta += (V or 1)
        have hPQ2 : stS2.regs .ptr [BK] "p_q" = some (pqAt t) := by
          rw [hrS2, hPP2.2.2.2.2.1 "p_q" (by decide), hrS1]; simpa [hPP1.2.2.2.2.1 "p_q" (by decide), st0] using hPQ
        have hPK2 : stS2.regs .ptr [BK] "p_k" = some (pkAt t) := by
          rw [hrS2, hPP2.2.2.2.2.1 "p_k" (by decide), hrS1]; simpa [hPP1.2.2.2.2.1 "p_k" (by decide), st0] using hPK
        have hPO2 : stS2.regs .ptr [BV] "p_o" = some (poAt t) := by
          rw [hrS2, hPP2.2.2.2.2.1 "p_o" (by decide), hrS1]; simpa [hPP1.2.2.2.2.1 "p_o" (by decide), st0] using hPO
        have hPV2 : stS2.regs .ptr [BV] "p_v" = some (pvAt t) := by
          rw [hrS2, hPP2.2.2.2.2.1 "p_v" (by decide), hrS1]; simpa [hPP1.2.2.2.2.1 "p_v" (by decide), st0] using hPV
        refine ExecStruct.cons (ExecStruct.assign_op (v := pqAt (t + 1)) (OpStruct.of_memFree (A := ALoop (t + 1)) (by simp [opMemFree]) (by
          simp [hPQ2, Tile.ptrAdd, pqAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt (t + 1)) (OpStruct.of_memFree (A := ALoop (t + 1)) (by simp [opMemFree]) (by
          simp [hPK2, Tile.ptrAdd, pkAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := poAt (t + 1)) (OpStruct.of_memFree (A := ALoop (t + 1)) (by simp [opMemFree]) (by
          simp [hPO2, Tile.ptrAdd, poAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := pvAt (t + 1)) (OpStruct.of_memFree (A := ALoop (t + 1)) (by simp [opMemFree]) (by
          simp [hPV2, Tile.ptrAdd, pvAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
        first
          | (have hPB2 : stS2.regs .ptr [BV] "p_beta" = some (pbVecAt t) := by
              rw [hrS2, hPP2.2.2.2.2.1 "p_beta" (by decide), hrS1]; simpa [hPP1.2.2.2.2.1 "p_beta" (by decide), st0] using hPB
             refine (ExecStruct.assign_op (v := pbVecAt (t + 1)) (OpStruct.of_memFree (A := ALoop (t + 1)) (by simp [opMemFree]) (by
              simp [hPB2, Tile.ptrAdd, pbVecAt]; funext i; apply Prod.ext <;> first | rfl | ring))).weaken (fun _ h => h) ?_)
          | (have hPB2 : stS2.regs .ptr [] "p_beta" = some (pbScAt t) := by
              rw [hrS2, hPP2.2.2.2.2.1 "p_beta" (by decide), hrS1]; simpa [hPP1.2.2.2.2.1 "p_beta" (by decide), st0] using hPB
             refine (ExecStruct.assign_op (v := pbScAt (t + 1)) (OpStruct.of_memFree (A := ALoop (t + 1)) (by simp [opMemFree]) (by
              simp [hPB2, Tile.ptrAdd, pbScAt]; rw [Nat.add_assoc]))).weaken (fun _ h => h) ?_)
        rintro _ rfl
        refine ⟨?_, ?_, ?_, by simp, by simp, by simp, by simp, by simp, ?_, ?_, ?_, ?_, ?_⟩
        · simp [hrS2, hPP2.2.2.2.2.1 "i_v" (by decide), hrS1, hPP1.2.2.2.2.1 "i_v" (by decide), st0, hIV]
        · simp [hrS2, hPP2.2.2.2.2.1 "i_k" (by decide), hrS1, hPP1.2.2.2.2.1 "i_k" (by decide), st0, hIK]
        · simp [hrS2, hPP2.2.2.2.2.1 "i_bh" (by decide), hrS1, hPP1.2.2.2.2.1 "i_bh" (by decide), st0, hIBH]
        · simp [hrS2, hPP2.2.2.2.2.1 "mask_bk" (by decide), hrS1, hPP1.2.2.2.2.1 "mask_bk" (by decide), st0, hMBK]
        · simp [hrS2, hPP2.2.2.2.2.1 "mask_bv" (by decide), hrS1, hPP1.2.2.2.2.1 "mask_bv" (by decide), st0, hMBV]
        · simp [hrS2, hPP2.2.2.2.2.1 "mask_kv" (by decide), hrS1, hPP1.2.2.2.2.1 "mask_kv" (by decide), st0, hMKV]
        · simp [hrS2]; exact hPP2.2.2.2.2.2 ⟨.real, [BV, BK], "h"⟩ (by simp)
        · simp [hrS2, hPP2.2.2.2.2.1 "scale" (by decide), hrS1, hPP1.2.2.2.2.1 "scale" (by decide), st0, hSc]
      · intro _ h; rcases h with hR | ⟨_, _, _, h0, _⟩ | ⟨_, _, _, h0, _⟩; exact hR; omega; omega
    · -- Post-loop: either nil (STORE_FINAL_STATE = false) or p_ht + store (STORE_FINAL_STATE = true)
      rintro stL ⟨hIV, hIK, hIBH, _, _, _, _, _, _, _, hMKV, hHreg, _⟩
      first
        | exact ExecStruct.nil trivial (fun a ha => ha.elim id (fun h => absurd h.1 Bool.false_ne_true))
        | (refine ExecStruct.cons (ExecStruct.assign_op (v := phtTile) (OpStruct.of_memFree (A := ALoop T) (by simp [opMemFree]) (by
            simp [hIV, hIK, hIBH, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, phtTile]))) ?_; rintro _ rfl
           refine (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := ALoop T) (A₁ := AFinal)
            (S := [⟨.real, [BV, BK], "h"⟩]) (ptrs := phtTile) (masks := maskKV)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hHreg)
            (by simp [opPureTotal])
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hMKV]))
            (fun i hi => by
              simp only [maskKV, Bool.and_eq_true, decide_eq_true_eq] at hi
              right; exact ⟨rfl, rfl, i.2.1.val, i.1.val, i.2.1.isLt, hi.1, i.1.isLt, hi.2, rfl⟩)
            (fun reg off hA => by
              rcases hA with hL | ⟨_, hr, dk, dv, hdk, hk, hdv, hv, ho⟩
              · exact Or.inl hL
              · refine Or.inr ⟨(⟨dv, hdv⟩, ⟨dk, hdk⟩, PUnit.unit), ?_, hr.symm, ho.symm⟩
                simp [maskKV, hk, hv])).weaken (fun _ h => h) (fun _ _ => trivial))

/-- Structural opaque-FP theorem for `fused_recurrent_delta.forwardKernel`.

Host invariants from `bench/tritonbench_g/fused_recurrent_delta/fused_recurrent_delta.py:283-310`:
- `NK = triton.cdiv(K, BK); assert NK == 1` (line 287), `grid = (NV, NK, B * H)` (line 291).
- `v` is updated in-place across the `T` time steps; each `(i_v, 0, i_bh)` owns disjoint `(t, i_v*BV+dv)` slices
  of `v`, `o`, and (when `STORE_FINAL_STATE = true`) `ht`.
- Region-model note: `v`, `o`, and (when `STORE_FINAL_STATE = true`) `ht` are modeled as pairwise distinct regions.
- Runtime scalar binding note: `forwardSignature` leaves the FP scalar `scale` as an unbound scalar register
  (`Op.ref .real [] "scale"`), so `hScale` requires `s.regs .real [] "scale"` to be initialized before launch. -/
theorem fusedRecurrentDelta_forward_structural
    (q k v beta o h0 ht : RegionName) (s_qk_h s_vo_h B H T K V BK BV NV BH : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA : Bool)
    (hSvh : T * V ≤ s_vo_h)
    (hVO : v ≠ o) (hVHt : STORE_FINAL_STATE = Bool.true → v ≠ ht) (hOHt : STORE_FINAL_STATE = Bool.true → o ≠ ht)
    (s : BlockState) (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    GridStructural
      (FusedRecurrentDelta.Runtime.forwardKernel q k v beta o h0 ht s_qk_h s_vo_h B H T K V BK BV
        USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA).toAlgKernel
      ⟨[NV, 1, BH]⟩
      (fun idx => fusedRecDeltaFwdOwn v o ht s_vo_h T K V BK BV STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 2))
      (fun idx => fusedRecDeltaFwdReadDom q k v beta h0 s_qk_h s_vo_h T K V BK BV
        USE_INITIAL_STATE IS_HEADWISE_BETA (idx.toPids 0) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NV, 1, BH]⟩) (a : RegionName × Nat), fusedRecDeltaFwdOwn v o ht s_vo_h T K V BK BV STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 2) a →
      (a.1 = v ∧ a.2 < BH * s_vo_h) ∨
      (a.1 = o ∧ a.2 < BH * s_vo_h) ∨
      (STORE_FINAL_STATE = Bool.true ∧ a.1 = ht ∧ a.2 < BH * K * V)) := by
  refine ⟨GridStructural.ofProgram (fun st idx hregs _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => fusedRecurrentDelta_forward_foot_inBounds v o ht s_vo_h T K V BK BV NV BH
      STORE_FINAL_STATE hSvh idx a ha⟩
  · have hik0 : idx.toPids 1 = 0 := Nat.lt_one_iff.mp (grid3_pid1_lt idx)
    have hProg := fusedRecurrentDelta_forward_program q k v beta o h0 ht s_qk_h s_vo_h B H T K V BK BV
      USE_INITIAL_STATE STORE_FINAL_STATE IS_HEADWISE_BETA (st.withGridIndex idx)
      (by simpa [BlockState.withGridIndex, BlockState.withPids] using hik0)
      (by simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids, hregs] using hScale)
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using hProg
  · have h1eq : i₁.toPids 1 = i₂.toPids 1 := by
      have a1 := Nat.lt_one_iff.mp (grid3_pid1_lt i₁)
      have a2 := Nat.lt_one_iff.mp (grid3_pid1_lt i₂)
      omega
    rcases h₁ with (⟨hr₁, t₁, dv₁, ht₁, hdv₁, hv₁, ho₁⟩ | ⟨hr₁, t₁, dv₁, ht₁, hdv₁, hv₁, ho₁⟩) | ⟨hsf₁, hr₁, dk₁, dv₁, _, hk₁, hdv₁, hv₁, ho₁⟩ <;>
    rcases h₂ with (⟨hr₂, t₂, dv₂, ht₂, hdv₂, hv₂, ho₂⟩ | ⟨hr₂, t₂, dv₂, ht₂, hdv₂, hv₂, ho₂⟩) | ⟨hsf₂, hr₂, dk₂, dv₂, _, hk₂, hdv₂, hv₂, ho₂⟩
    · have hEq : i₁.toPids 2 * s_vo_h + (t₁ * V + (i₁.toPids 0 * BV + dv₁)) =
          i₂.toPids 2 * s_vo_h + (t₂ * V + (i₂.toPids 0 * BV + dv₂)) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hv₁) hSvh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hv₂) hSvh) hEq
      have ⟨_, hveq⟩ := stride2_inj hv₁ hv₂ hrem
      have ⟨h0eq, _⟩ := stride2_inj hdv₁ hdv₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hVO (hr₁.symm.trans hr₂)
    · exact hVHt hsf₂ (hr₁.symm.trans hr₂)
    · exact hVO (hr₂.symm.trans hr₁)
    · have hEq : i₁.toPids 2 * s_vo_h + (t₁ * V + (i₁.toPids 0 * BV + dv₁)) =
          i₂.toPids 2 * s_vo_h + (t₂ * V + (i₂.toPids 0 * BV + dv₂)) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hv₁) hSvh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hv₂) hSvh) hEq
      have ⟨_, hveq⟩ := stride2_inj hv₁ hv₂ hrem
      have ⟨h0eq, _⟩ := stride2_inj hdv₁ hdv₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hOHt hsf₂ (hr₁.symm.trans hr₂)
    · exact hVHt hsf₁ (hr₂.symm.trans hr₁)
    · exact hOHt hsf₁ (hr₂.symm.trans hr₁)
    · have hEq : i₁.toPids 2 * (K * V) + (dk₁ * V + (i₁.toPids 0 * BV + dv₁)) =
          i₂.toPids 2 * (K * V) + (dk₂ * V + (i₂.toPids 0 * BV + dv₂)) := by
        have := ho₁.symm.trans ho₂
        linarith [mul_assoc (i₁.toPids 2) K V, mul_assoc (i₂.toPids 2) K V]
      have ⟨h2eq, hrem⟩ := stride2_inj (linear2_lt hk₁ hv₁) (linear2_lt hk₂ hv₂) hEq
      have ⟨_, hveq⟩ := stride2_inj hv₁ hv₂ hrem
      have ⟨h0eq, _⟩ := stride2_inj hdv₁ hdv₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)

/-- Owned output cells of 3D program `(i_v, 0, i_bh)` in `fused_recurrent_delta.backwardKernel`
(`dk`, `dv`, `dbeta`, `dq`, and optional `dh0` when `USE_DH0 = true`), organized as a balanced `fpOr` tree. -/
def fusedRecDeltaBwdOwn (dk dv dbeta dq dh0 : RegionName)
    (s_qk_h s_vo_h NK B H T K V BK BV : Nat) (IS_HEADWISE_BETA USE_DH0 : Bool)
    (i_v i_bh : Nat) : WriteFootprint :=
  let ownDk : WriteFootprint := fun a =>
    a.1 = dk ∧ ∃ t dk_ : Nat, t < T ∧ dk_ < BK ∧ dk_ < K ∧
      a.2 = (i_bh + i_v * (B * H)) * s_qk_h + t * K + dk_
  let ownDv : WriteFootprint := fun a =>
    a.1 = dv ∧ ∃ t dv_ : Nat, t < T ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
      a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv_)
  let ownDbeta : WriteFootprint := fun a =>
    a.1 = dbeta ∧
    if IS_HEADWISE_BETA = Bool.true then
      ∃ t dv_ : Nat, t < T ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
        a.2 = (i_bh + i_v * (B * H) * NK) * s_vo_h + t * V + (i_v * BV + dv_)
    else
      ∃ t : Nat, t < T ∧ a.2 = (i_bh + i_v * (B * H)) * T + t
  let ownDq : WriteFootprint := fun a =>
    a.1 = dq ∧ ∃ t dk_ : Nat, t < T ∧ dk_ < BK ∧ dk_ < K ∧
      a.2 = (i_bh + i_v * (B * H)) * s_qk_h + t * K + dk_
  let ownDh0 : WriteFootprint := fun a =>
    USE_DH0 = Bool.true ∧ a.1 = dh0 ∧
      ∃ dk_ dv_ : Nat, dk_ < BK ∧ dk_ < K ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
        a.2 = i_bh * K * V + dk_ * V + (i_v * BV + dv_)
  fpOr (fpOr (fpOr ownDk ownDv) (fpOr ownDbeta ownDq)) ownDh0

/-- Tight per-program read footprint for `fused_recurrent_delta.backwardKernel` (`q`, `k`, `v`, `beta`,
`do`, optional `dht`, optional `h0`). Note that `dk` and `dv` are strictly OMITTED from `readDom`:
Loop 2 reloads only cells of `dk` and `dv` written by this same program during Loop 1. -/
def fusedRecDeltaBwdReadDom (q k v beta do_ dht h0 : RegionName)
    (s_qk_h s_vo_h T K V BK BV : Nat) (USE_INITIAL_STATE IS_HEADWISE_BETA USE_DHT : Bool)
    (i_v i_bh : Nat) : WriteFootprint :=
  let readQ : WriteFootprint := fun a =>
    a.1 = q ∧ ∃ t dk_ : Nat, t < T ∧ dk_ < BK ∧ dk_ < K ∧ a.2 = i_bh * s_qk_h + t * K + dk_
  let readK : WriteFootprint := fun a =>
    a.1 = k ∧ ∃ t dk_ : Nat, t < T ∧ dk_ < BK ∧ dk_ < K ∧ a.2 = i_bh * s_qk_h + t * K + dk_
  let readV : WriteFootprint := fun a =>
    a.1 = v ∧ ∃ t dv_ : Nat, t < T ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
      a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv_)
  let readDo : WriteFootprint := fun a =>
    a.1 = do_ ∧ ∃ t dv_ : Nat, t < T ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
      a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv_)
  let readBeta : WriteFootprint := fun a =>
    a.1 = beta ∧
    if IS_HEADWISE_BETA = Bool.true then
      ∃ t dv_ : Nat, t < T ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
        a.2 = i_bh * s_vo_h + t * V + (i_v * BV + dv_)
    else
      ∃ t : Nat, t < T ∧ a.2 = i_bh * T + t
  let readDht : WriteFootprint := fun a =>
    USE_DHT = Bool.true ∧ a.1 = dht ∧
      ∃ dk_ dv_ : Nat, dk_ < BK ∧ dk_ < K ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
        a.2 = i_bh * K * V + dk_ * V + (i_v * BV + dv_)
  let readH0 : WriteFootprint := fun a =>
    USE_INITIAL_STATE = Bool.true ∧ a.1 = h0 ∧
      ∃ dk_ dv_ : Nat, dk_ < BK ∧ dk_ < K ∧ dv_ < BV ∧ i_v * BV + dv_ < V ∧
        a.2 = i_bh * K * V + dk_ * V + (i_v * BV + dv_)
  fpOr (fpOr (fpOr readQ readK) (fpOr readV readDo)) (fpOr (fpOr readBeta readDht) readH0)

theorem fusedRecurrentDelta_backward_toAlgorithm
    (q k v beta dht dh0 do_ dq dk dv dbeta h0 : RegionName)
    (s_qk_h s_vo_h NK B H T K V BK BV : Nat)
    (USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT : Bool) :
    (FusedRecurrentDelta.Runtime.backwardKernel q k v beta dht dh0 do_ dq dk dv dbeta h0
      s_qk_h s_vo_h NK B H T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT).toAlgorithm? =
    Except.ok (FusedRecurrentDelta.Runtime.backwardKernel q k v beta dht dh0 do_ dq dk dv dbeta h0
      s_qk_h s_vo_h NK B H T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT).toAlgKernel := by
  cases USE_INITIAL_STATE <;> cases IS_HEADWISE_BETA <;> cases USE_DH0 <;> cases USE_DHT <;> rfl

/-- Per-kernel in-bounds write theorem for `fused_recurrent_delta.backwardKernel`. -/
theorem fusedRecurrentDelta_backward_foot_inBounds (dk dv dbeta dq dh0 : RegionName)
    (s_qk_h s_vo_h NK B H T K V BK BV NV : Nat) (IS_HEADWISE_BETA USE_DH0 : Bool)
    (hNK : 0 < NK) (hSqkh : T * K ≤ s_qk_h) (hSvh : T * V ≤ s_vo_h)
    (idx : GridIndex ⟨[NV, 1, B * H]⟩) (a : RegionName × Nat)
    (hOwn : fusedRecDeltaBwdOwn dk dv dbeta dq dh0 s_qk_h s_vo_h NK B H T K V BK BV
      IS_HEADWISE_BETA USE_DH0 (idx.toPids 0) (idx.toPids 2) a) :
    (((a.1 = dk ∧ a.2 < NV * (B * H) * s_qk_h) ∨
      (a.1 = dv ∧ a.2 < (B * H) * s_vo_h)) ∨
     ((a.1 = dbeta ∧ a.2 < if IS_HEADWISE_BETA = Bool.true then NV * NK * (B * H) * s_vo_h else NV * (B * H) * T) ∨
      (a.1 = dq ∧ a.2 < NV * (B * H) * s_qk_h))) ∨
    (USE_DH0 = Bool.true ∧ a.1 = dh0 ∧ a.2 < (B * H) * K * V) := by
  have hbh : idx.toPids 2 + idx.toPids 0 * (B * H) < NV * (B * H) := by
    have := linear2_lt (grid3_pid0_lt idx) (grid3_pid2_lt idx); omega
  rcases hOwn with (((⟨hr, t, dk_, ht, _, hk, ho⟩ | ⟨hr, t, dv_, ht, _, hv, ho⟩) |
      (⟨hr, hdb⟩ | ⟨hr, t, dk_, ht, _, hk, ho⟩)) | ⟨hdh, hr, dk_, dv_, _, hk, _, hv, ho⟩)
  · left; left; left; refine ⟨hr, ?_⟩
    have h1 := linear2_lt hbh (Nat.lt_of_lt_of_le (linear2_lt ht hk) hSqkh)
    rw [ho]; omega
  · left; left; right; refine ⟨hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (Nat.lt_of_lt_of_le (linear2_lt ht hv) hSvh)
    rw [ho]; omega
  · left; right; left; refine ⟨hr, ?_⟩
    cases hH : IS_HEADWISE_BETA with
    | «true» =>
      simp only [hH, ↓reduceIte] at hdb ⊢
      rcases hdb with ⟨t, dv_, ht, _, hv, ho⟩
      have h0 : idx.toPids 2 + idx.toPids 0 * (B * H) * NK < NV * NK * (B * H) := by
        have hNK1 : idx.toPids 0 * NK < NV * NK :=
          Nat.mul_lt_mul_of_pos_right (grid3_pid0_lt idx) hNK
        have h2 := linear2_lt hNK1 (grid3_pid2_lt idx)
        linarith [mul_comm (B * H) NK, mul_assoc (idx.toPids 0) (B * H) NK, mul_assoc (idx.toPids 0) NK (B * H)]
      have h1 := linear2_lt h0 (Nat.lt_of_lt_of_le (linear2_lt ht hv) hSvh)
      rw [ho]; omega
    | «false» =>
      simp only [hH, Bool.false_eq_true, ↓reduceIte] at hdb ⊢
      rcases hdb with ⟨t, ht, ho⟩
      have h1 := linear2_lt hbh ht
      rw [ho]; omega
  · left; right; right; refine ⟨hr, ?_⟩
    have h1 := linear2_lt hbh (Nat.lt_of_lt_of_le (linear2_lt ht hk) hSqkh)
    rw [ho]; omega
  · right; refine ⟨hdh, hr, ?_⟩
    have h1 := linear2_lt (grid3_pid2_lt idx) (linear2_lt hk hv)
    rw [ho]; linarith [mul_assoc (idx.toPids 2) K V, mul_assoc (B * H) K V]

set_option maxHeartbeats 16000000 in
private theorem fusedRecurrentDelta_backward_program
    (q k v beta dht dh0 do_ dq dk dv dbeta h0 : RegionName)
    (s_qk_h s_vo_h NK B H T K V BK BV : Nat)
    (USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT : Bool)
    (hT : 1 ≤ T) (s : BlockState) (hik0 : s.pids 1 = 0)
    (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    ProgramStructural
      (FusedRecurrentDelta.Runtime.backwardKernel q k v beta dht dh0 do_ dq dk dv dbeta h0
        s_qk_h s_vo_h NK B H T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT).toAlgKernel
      (fusedRecDeltaBwdOwn dk dv dbeta dq dh0 s_qk_h s_vo_h NK B H T K V BK BV
        IS_HEADWISE_BETA USE_DH0 (s.pids 0) (s.pids 2))
      (fusedRecDeltaBwdReadDom q k v beta do_ dht h0 s_qk_h s_vo_h T K V BK BV
        USE_INITIAL_STATE IS_HEADWISE_BETA USE_DHT (s.pids 0) (s.pids 2))
      s := by
  let iv := s.pids 0
  let ibh := s.pids 2
  let W := fusedRecDeltaBwdOwn dk dv dbeta dq dh0 s_qk_h s_vo_h NK B H T K V BK BV
    IS_HEADWISE_BETA USE_DH0 iv ibh
  let R := fusedRecDeltaBwdReadDom q k v beta do_ dht h0 s_qk_h s_vo_h T K V BK BV
    USE_INITIAL_STATE IS_HEADWISE_BETA USE_DHT iv ibh
  -- Agreed set after `k` backward iterations of Loop 1 (writes `t = T - 1 - j` for `j < k`)
  let ALoop1 : Nat → WriteFootprint := fun k a =>
    R a ∨
    ((a.1 = dk ∧ ∃ j dk_ : Nat, j < k ∧ j < T ∧ dk_ < BK ∧ dk_ < K ∧
        a.2 = (ibh + iv * (B * H)) * s_qk_h + (T - 1 - j) * K + dk_) ∨
     (a.1 = dv ∧ ∃ j dv_ : Nat, j < k ∧ j < T ∧ dv_ < BV ∧ iv * BV + dv_ < V ∧
        a.2 = ibh * s_vo_h + (T - 1 - j) * V + (iv * BV + dv_))) ∨
    (a.1 = dbeta ∧
      if IS_HEADWISE_BETA = Bool.true then
        ∃ j dv_ : Nat, j < k ∧ j < T ∧ dv_ < BV ∧ iv * BV + dv_ < V ∧
          a.2 = (ibh + iv * (B * H) * NK) * s_vo_h + (T - 1 - j) * V + (iv * BV + dv_)
      else
        ∃ j : Nat, j < k ∧ j < T ∧ a.2 = (ibh + iv * (B * H)) * T + (T - 1 - j))
  -- Agreed set after optional dh0 store
  let APost1 : WriteFootprint := fpOr (ALoop1 T)
    (fun a => USE_DH0 = Bool.true ∧ a.1 = dh0 ∧
      ∃ dk_ dv_ : Nat, dk_ < BK ∧ dk_ < K ∧ dv_ < BV ∧ iv * BV + dv_ < V ∧
        a.2 = ibh * K * V + dk_ * V + (iv * BV + dv_))
  -- Agreed set after `t` forward iterations of Loop 2 (adds `dq` for `t' < t`)
  let ALoop2 : Nat → WriteFootprint := fun lim a =>
    APost1 a ∨
    (a.1 = dq ∧ ∃ t dk_ : Nat, t < lim ∧ t < T ∧ dk_ < BK ∧ dk_ < K ∧
      a.2 = (ibh + iv * (B * H)) * s_qk_h + t * K + dk_)
  refine ProgramStructural.ofExecStruct (A₁ := ALoop2 T) (P := fun _ => True) ?_ (fun _ hw => by
    rcases hw with (((⟨hr, t, dk_, ht, hdk, hk, ho⟩ | ⟨hr, t, dv_, ht, hdv, hv, ho⟩) |
        (⟨hr, hdb⟩ | ⟨hr, t, dk_, ht, hdk, hk, ho⟩)) | hdh0)
    · exact Or.inl (Or.inl (Or.inr (Or.inl (Or.inl ⟨hr, T - 1 - t, dk_, by omega, by omega, hdk, hk,
        by have hsub : T - 1 - (T - 1 - t) = t := (by omega); rw [hsub]; exact ho⟩))))
    · exact Or.inl (Or.inl (Or.inr (Or.inl (Or.inr ⟨hr, T - 1 - t, dv_, by omega, by omega, hdv, hv,
        by have hsub : T - 1 - (T - 1 - t) = t := (by omega); rw [hsub]; exact ho⟩))))
    · refine Or.inl (Or.inl (Or.inr (Or.inr ⟨hr, ?_⟩)))
      cases hH : IS_HEADWISE_BETA with
      | «true» =>
        simp only [hH, ↓reduceIte] at hdb ⊢
        rcases hdb with ⟨t, dv_, ht, hdv, hv, ho⟩
        exact ⟨T - 1 - t, dv_, by omega, by omega, hdv, hv,
          by have hsub : T - 1 - (T - 1 - t) = t := (by omega); rw [hsub]; exact ho⟩
      | «false» =>
        simp only [hH, Bool.false_eq_true, ↓reduceIte] at hdb ⊢
        rcases hdb with ⟨t, ht, ho⟩
        exact ⟨T - 1 - t, by omega, by omega,
          by have hsub : T - 1 - (T - 1 - t) = t := (by omega); rw [hsub]; exact ho⟩
    · exact Or.inr ⟨hr, t, dk_, ht, ht, hdk, hk, ho⟩
    · exact Or.inl (Or.inr hdh0))
  -- Pointer trajectory families
  let pqAt : Nat → Tile .ptr [BK] := fun t => ⟨fun i => (q, ibh * s_qk_h + t * K + i.1.val)⟩
  let pkAt : Nat → Tile .ptr [BK] := fun t => ⟨fun i => (k, ibh * s_qk_h + t * K + i.1.val)⟩
  let pvAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (v, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pdoAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (do_, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pbVecAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (beta, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pbScAt : Nat → Tile .ptr [] := fun t => Tile.scalar (beta, ibh * T + t)
  let pdkAt : Nat → Tile .ptr [BK] := fun t => ⟨fun i => (dk, (ibh + iv * (B * H)) * s_qk_h + t * K + i.1.val)⟩
  let pdvAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (dv, ibh * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pdbVecAt : Nat → Tile .ptr [BV] := fun t => ⟨fun i => (dbeta, (ibh + iv * (B * H) * NK) * s_vo_h + t * V + (iv * BV + i.1.val))⟩
  let pdbScAt : Nat → Tile .ptr [] := fun t => Tile.scalar (dbeta, (ibh + iv * (B * H)) * T + t)
  let pdqAt : Nat → Tile .ptr [BK] := fun t => ⟨fun i => (dq, (ibh + iv * (B * H)) * s_qk_h + t * K + i.1.val)⟩
  let maskBK : Tile .bool [BK] := ⟨fun i => decide (i.1.val < K)⟩
  let maskBV : Tile .bool [BV] := ⟨fun i => decide (iv * BV + i.1.val < V)⟩
  let maskKV : Tile .bool [BK, BV] := ⟨fun i => decide (i.1.val < K) && decide (iv * BV + i.2.1.val < V)⟩
  let pdhtTile : Tile .ptr [BK, BV] := ⟨fun i => (dht, ibh * K * V + i.1.val * V + (iv * BV + i.2.1.val))⟩
  let pdh0Tile : Tile .ptr [BK, BV] := ⟨fun i => (dh0, ibh * K * V + i.1.val * V + (iv * BV + i.2.1.val))⟩
  let ph0Tile : Tile .ptr [BK, BV] := ⟨fun i => (h0, ibh * K * V + i.1.val * V + (iv * BV + i.2.1.val))⟩
  let Inv1 : Nat → BlockState → Prop := fun step st =>
    st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
    st.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
    st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
    st.regs .bool [BK] "mask_bk" = some maskBK ∧
    st.regs .bool [BV] "mask_bv" = some maskBV ∧
    (step < T → st.regs .ptr [BK] "p_q" = some (pqAt (T - 1 - step))) ∧
    (step < T → st.regs .ptr [BK] "p_k" = some (pkAt (T - 1 - step))) ∧
    (step < T → st.regs .ptr [BV] "p_v" = some (pvAt (T - 1 - step))) ∧
    (step < T → st.regs .ptr [BV] "p_do" = some (pdoAt (T - 1 - step))) ∧
    (step < T → st.regs .ptr [BK] "p_dk" = some (pdkAt (T - 1 - step))) ∧
    (step < T → st.regs .ptr [BV] "p_dv" = some (pdvAt (T - 1 - step))) ∧
    (step < T → if IS_HEADWISE_BETA = Bool.true then st.regs .ptr [BV] "p_beta" = some (pbVecAt (T - 1 - step))
                else st.regs .ptr [] "p_beta" = some (pbScAt (T - 1 - step))) ∧
    (step < T → if IS_HEADWISE_BETA = Bool.true then st.regs .ptr [BV] "p_dbeta" = some (pdbVecAt (T - 1 - step))
                else st.regs .ptr [] "p_dbeta" = some (pdbScAt (T - 1 - step))) ∧
    (st.regs .real [BK, BV] "d_h").isSome = Bool.true ∧
    (st.regs .real [] "scale").isSome = Bool.true
  let Inv2 : Nat → BlockState → Prop := fun t st =>
    st.regs .bool [BK] "mask_bk" = some maskBK ∧
    st.regs .bool [BV] "mask_bv" = some maskBV ∧
    st.regs .ptr [BK] "p_k" = some (pkAt t) ∧
    st.regs .ptr [BV] "p_v" = some (pvAt t) ∧
    st.regs .ptr [BV] "p_do" = some (pdoAt t) ∧
    st.regs .ptr [BK] "p_dk" = some (pdkAt t) ∧
    st.regs .ptr [BV] "p_dv" = some (pdvAt t) ∧
    st.regs .ptr [BK] "p_dq" = some (pdqAt t) ∧
    (if IS_HEADWISE_BETA = Bool.true then st.regs .ptr [BV] "p_beta" = some (pbVecAt t)
     else st.regs .ptr [] "p_beta" = some (pbScAt t)) ∧
    (st.regs .real [BK, BV] "h").isSome = Bool.true ∧
    (st.regs .real [] "scale").isSome = Bool.true
  let betaShape : TileShape := cond IS_HEADWISE_BETA [BV] []
  -- Prove all 16 Boolean specializations uniformly
  cases USE_INITIAL_STATE <;> cases IS_HEADWISE_BETA <;> cases USE_DH0 <;> cases USE_DHT
  all_goals
    dsimp only [FusedRecurrentDelta.Runtime.backwardKernel, ComputeKernel.toAlgKernel,
      FusedRecurrentDelta.Runtime.backwardSignature]
    -- Prologue: i_v, i_k, i_bh, mask_bk, mask_bv, p_q, p_k, p_do, p_v, p_beta, p_dk, p_dv, p_dbeta, d_h
    refine ExecStruct.flatten_ifThen_true ?_
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar iv) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [iv]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar 0) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [hik0]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar ibh) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by simp [ibh]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskBK) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.lt, maskBK]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := maskBV) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [Tile.cop, Tile.bop, NumericDType.mul, NumericDType.add, ComparableDType.lt, maskBV]))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pqAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pqAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pkAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pdoAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pdoAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pvAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pvAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    first
      | (refine ExecStruct.cons (ExecStruct.assign_op (v := pbVecAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pbVecAt]
          funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl)
      | (refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (beta, ibh * T + T)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [evalOp, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add]))) ?_; rintro _ rfl
         refine ExecStruct.cons (ExecStruct.assign_op (v := pbScAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [evalOp, Tile.ptrSub, pbScAt]; rw [Nat.add_sub_assoc hT]))) ?_; rintro _ rfl)
    refine ExecStruct.cons (ExecStruct.assign_op (v := pdkAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pdkAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    refine ExecStruct.cons (ExecStruct.assign_op (v := pdvAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
      simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pdvAt]
      funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
    first
      | (refine ExecStruct.cons (ExecStruct.assign_op (v := pdbVecAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [evalOp, hT, Tile.ptrAdd, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, pdbVecAt]
          funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl)
      | (refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.scalar (dbeta, (ibh + iv * (B * H)) * T + T)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [evalOp, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add]; rw [Nat.mul_assoc iv B H]))) ?_; rintro _ rfl
         refine ExecStruct.cons (ExecStruct.assign_op (v := pdbScAt (T - 1)) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
          simp [evalOp, Tile.ptrSub, pdbScAt]; rw [Nat.add_sub_assoc hT]))) ?_; rintro _ rfl)
    refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
    -- Optional USE_DHT block
    try (
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdhtTile) (OpStruct.of_memFree (A := R) (by simp [opMemFree]) (by
        simp [Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, pdhtTile]))) ?_; rintro _ rfl
      refine ExecStruct.cons_hoisted_load [⟨.real, [BK, BV], "d_h"⟩] ?_
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
        (by simp [opPureTotal]) (fun _ vdh1 => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pdhtTile) (masks := maskKV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [Tile.bop, Tile.expandDim, maskBK, maskBV, maskKV]))
          (by simp [opPureTotal])
          (fun i hi => by
            simp only [maskKV, Bool.and_eq_true, decide_eq_true_eq] at hi
            right; left; right; exact ⟨rfl, rfl, i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, rfl⟩))
    -- Loop 1: backward pass `for _ in range(T)`
    refine ExecStruct.cons (A₁ := ALoop1 T) (P := Inv1 T) ?_ ?_
    · refine ExecStruct.mono_init (A₀' := ALoop1 0) ?_
        (fun _ h => by rcases h with hR | (⟨_, _, _, h0, _⟩ | ⟨_, _, _, h0, _⟩) | ⟨_, hdb⟩
                       · exact hR
                       · omega
                       · omega
                       · simp at hdb)
      refine ExecStruct.forRange_one (W := W) (A := ALoop1) (Inv := Inv1) (start := 0) (stop := T)
        (Nat.zero_le T)
        (by simp [Inv1, hScale]) ?_
      intro step _ hstepLt stI ⟨hIV, hIK, hIBH, hMBK, hMBV, hPQ, hPK, hPV, hPDO, hPDK, hPDV, hPB, hPDB, hDH, hSc⟩
      let st0 := stI.setReg "_" .nat [] (Tile.scalar step)
      let tcur := T - 1 - step
      have htcurLt : tcur < T := by omega
      -- b_q, b_k, b_v, b_do, b_beta
      refine ExecStruct.cons_hoisted_load [⟨.real, [], "scale"⟩] ?_
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa [st0] using hSc)
        (by simp [opPureTotal]) (fun _ vbq => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pqAt tcur) (masks := maskBK)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, tcur, hPQ hstepLt]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBK]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; left; left; exact ⟨rfl, tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pkAt tcur) (masks := maskBK)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, tcur, hPK hstepLt]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBK]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; left; right; exact ⟨rfl, tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbv => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pvAt tcur) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, tcur, hPV hstepLt]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBV]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right; left; exact ⟨rfl, tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbdo => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pdoAt tcur) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, tcur, hPDO hstepLt]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBV]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right; right; exact ⟨rfl, tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbb => ?_)
      · first
          | exact OpStruct.load_ptr_maskOther_pure (ptrs := pbVecAt tcur) (masks := maskBV)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0]; simpa [tcur] using hPB hstepLt))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBV]))
              (by simp [opPureTotal])
              (fun i hi => by
                left; right; left; left; exact ⟨rfl, by simp only [↓reduceIte]; exact ⟨tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩⟩)
          | exact OpStruct.load_ptr_none (ptrs := pbScAt tcur)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0]; simpa [tcur] using hPB hstepLt))
              (fun _ => by
                left; right; left; left; exact ⟨rfl, by simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨tcur, htcurLt, rfl⟩⟩)
      -- 5 pure FP updates: d_h, d_k, d_v, d_beta, d_v
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BK, BV], "d_h"⟩, ⟨.real, [BK], "b_q"⟩, ⟨.real, [BK], "b_k"⟩,
          ⟨.real, [BV], "b_v"⟩, ⟨.real, [BV], "b_do"⟩, ⟨.real, betaShape, "b_beta"⟩])
        (X := ["i_v", "i_k", "i_bh", "mask_bk", "mask_bv", "p_q", "p_k", "p_v", "p_do", "p_dk", "p_dv", "p_beta", "p_dbeta", "b_k", "scale"])
        (l := [_, _, _, _, _])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl
          · simpa [st0] using hDH
          · simp
          · simp
          · simp
          · simp
          · simp [betaShape])
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, betaShape, -List.contains_eq_mem]; rfl) ?_
      intro stP hPP
      -- 3 stores: p_dk, p_dv, p_dbeta growing ALoop1 step -> AMid1 -> AMid2 -> ALoop1 (step + 1)
      let AMid1 : WriteFootprint := fun a =>
        ALoop1 step a ∨ (a.1 = dk ∧ ∃ dk_ : Nat, dk_ < BK ∧ dk_ < K ∧
          a.2 = (ibh + iv * (B * H)) * s_qk_h + tcur * K + dk_)
      let AMid2 : WriteFootprint := fun a =>
        AMid1 a ∨ (a.1 = dv ∧ ∃ dv_ : Nat, dv_ < BV ∧ iv * BV + dv_ < V ∧
          a.2 = ibh * s_vo_h + tcur * V + (iv * BV + dv_))
      refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := ALoop1 step) (A₁ := AMid1)
        (S := [⟨.real, [BK], "d_k"⟩]) (ptrs := pdkAt tcur) (masks := maskBK)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "p_dk" (by decide) .ptr [BK]
          simp [h1, st0, tcur, hPDK hstepLt]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BK], "d_k"⟩ (by simp))
        (by simp [opPureTotal])
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "mask_bk" (by decide) .bool [BK]
          simp [h1, st0, hMBK]))
        (fun i hi => by left; left; left; exact ⟨rfl, tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        (fun reg off hA => hA.imp_right fun ⟨hr, dk_, hdk, hk, ho⟩ =>
          ⟨(⟨dk_, hdk⟩, PUnit.unit), decide_eq_true hk, hr.symm, ho.symm⟩)) ?_
      rintro stS1 ⟨hrS1, _, _, _⟩
      refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := AMid1) (A₁ := AMid2)
        (S := [⟨.real, [BV], "d_v"⟩]) (ptrs := pdvAt tcur) (masks := maskBV)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "p_dv" (by decide) .ptr [BV]
          simp [hrS1, h1, st0, tcur, hPDV hstepLt]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; rw [hrS1]; exact hPP.2.2.2.2.2 ⟨.real, [BV], "d_v"⟩ (by simp))
        (by simp [opPureTotal])
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "mask_bv" (by decide) .bool [BV]
          simp [hrS1, h1, st0, hMBV]))
        (fun i hi => by left; left; right; exact ⟨rfl, tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        (fun reg off hA => hA.imp_right fun ⟨hr, dv_, hdv, hv, ho⟩ =>
          ⟨(⟨dv_, hdv⟩, PUnit.unit), decide_eq_true hv, hr.symm, ho.symm⟩)) ?_
      rintro stS2 ⟨hrS2, _, _, _⟩
      first
        | refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := AMid2) (A₁ := ALoop1 (step + 1))
            (S := [⟨.real, [BV], "d_beta"⟩]) (ptrs := pdbVecAt tcur) (masks := maskBV)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have h1 := hPP.2.2.2.2.1 "p_dbeta" (by decide) .ptr [BV]
              simp [hrS2, hrS1, h1, st0]; simpa [tcur] using hPDB hstepLt))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; rw [hrS2, hrS1]; exact hPP.2.2.2.2.2 ⟨.real, [BV], "d_beta"⟩ (by simp))
            (by simp [opPureTotal])
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have h1 := hPP.2.2.2.2.1 "mask_bv" (by decide) .bool [BV]
              simp [hrS2, hrS1, h1, st0, hMBV]))
            (fun i hi => by left; right; left; exact ⟨rfl, by simp only [↓reduceIte]; exact ⟨tcur, i.1.val, htcurLt, i.1.isLt, of_decide_eq_true hi, rfl⟩⟩)
            (fun reg off hA1 => by
              rcases hA1 with hR | (⟨hr, j, dk_, hj, hjT, hdk, hk, ho⟩ | ⟨hr, j, dv_, hj, hjT, hdv, hv, ho⟩) | ⟨hr, hdb⟩
              · exact Or.inl (Or.inl (Or.inl (Or.inl hR)))
              · by_cases hlt : j < step
                · exact Or.inl (Or.inl (Or.inl (Or.inr (Or.inl (Or.inl ⟨hr, j, dk_, hlt, hjT, hdk, hk, ho⟩)))))
                · have hEq : j = step := by omega
                  subst hEq; exact Or.inl (Or.inl (Or.inr ⟨hr, dk_, hdk, hk, ho⟩))
              · by_cases hlt : j < step
                · exact Or.inl (Or.inl (Or.inl (Or.inr (Or.inl (Or.inr ⟨hr, j, dv_, hlt, hjT, hdv, hv, ho⟩)))))
                · have hEq : j = step := by omega
                  subst hEq; exact Or.inl (Or.inr ⟨hr, dv_, hdv, hv, ho⟩)
              · simp only [↓reduceIte] at hdb
                rcases hdb with ⟨j, dv_, hj, hjT, hdv, hv, ho⟩
                by_cases hlt : j < step
                · exact Or.inl (Or.inl (Or.inl (Or.inr (Or.inr ⟨hr, by simp only [↓reduceIte]; exact ⟨j, dv_, hlt, hjT, hdv, hv, ho⟩⟩))))
                · have hEq : j = step := by omega
                  subst hEq; exact Or.inr ⟨(⟨dv_, hdv⟩, PUnit.unit), decide_eq_true hv, hr.symm, ho.symm⟩)) ?_
        | refine ExecStruct.cons (ExecStruct.store_ptr_none_pure (W := W) (A₀ := AMid2) (A₁ := ALoop1 (step + 1))
            (S := [⟨.real, [], "d_beta"⟩]) (ptrs := pdbScAt tcur)
            (OpStruct.of_memFree (by simp [opMemFree]) (by
              have h1 := hPP.2.2.2.2.1 "p_dbeta" (by decide) .ptr []
              simp [hrS2, hrS1, h1, st0]; simpa [tcur] using hPDB hstepLt))
            (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; rw [hrS2, hrS1]; exact hPP.2.2.2.2.2 ⟨.real, [], "d_beta"⟩ (by simp))
            (by simp [opPureTotal])
            (fun _ => by left; right; left; exact ⟨rfl, by simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨tcur, htcurLt, rfl⟩⟩)
            (fun reg off hA1 => by
              rcases hA1 with hR | (⟨hr, j, dk_, hj, hjT, hdk, hk, ho⟩ | ⟨hr, j, dv_, hj, hjT, hdv, hv, ho⟩) | ⟨hr, hdb⟩
              · exact Or.inl (Or.inl (Or.inl (Or.inl hR)))
              · by_cases hlt : j < step
                · exact Or.inl (Or.inl (Or.inl (Or.inr (Or.inl (Or.inl ⟨hr, j, dk_, hlt, hjT, hdk, hk, ho⟩)))))
                · have hEq : j = step := by omega
                  subst hEq; exact Or.inl (Or.inl (Or.inr ⟨hr, dk_, hdk, hk, ho⟩))
              · by_cases hlt : j < step
                · exact Or.inl (Or.inl (Or.inl (Or.inr (Or.inl (Or.inr ⟨hr, j, dv_, hlt, hjT, hdv, hv, ho⟩)))))
                · have hEq : j = step := by omega
                  subst hEq; exact Or.inl (Or.inr ⟨hr, dv_, hdv, hv, ho⟩)
              · simp only [Bool.false_eq_true, ↓reduceIte] at hdb
                rcases hdb with ⟨j, hj, hjT, ho⟩
                by_cases hlt : j < step
                · exact Or.inl (Or.inl (Or.inl (Or.inr (Or.inr ⟨hr, by simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨j, hlt, hjT, ho⟩⟩))))
                · have hEq : j = step := by omega
                  subst hEq; exact Or.inr ⟨PUnit.unit, hr.symm, ho.symm⟩)) ?_
      rintro stS3 ⟨hrS3, _, _, _⟩
      -- d_h -= b_k[:, None] * d_v[None, :]
      refine ExecStruct.cons_assign_pureTotal
        (S := [⟨.real, [BK, BV], "d_h"⟩, ⟨.real, [BK], "b_k"⟩, ⟨.real, [BV], "d_v"⟩])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl
          · rw [hrS3, hrS2, hrS1]; exact hPP.2.2.2.2.2 ⟨.real, [BK, BV], "d_h"⟩ (by simp)
          · rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "b_k" (by decide)]; simp
          · rw [hrS3, hrS2, hrS1]; exact hPP.2.2.2.2.2 ⟨.real, [BV], "d_v"⟩ (by simp))
        (by simp [opPureTotal]) (fun vdh' => ?_)
      -- Decrement all 8 pointers: p_do, p_q, p_k, p_v, p_dk, p_dv, p_dbeta, p_beta
      have hPDOs : stS3.regs .ptr [BV] "p_do" = some (pdoAt tcur) := by
        rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_do" (by decide)]; simpa [st0, tcur] using hPDO hstepLt
      have hPQs : stS3.regs .ptr [BK] "p_q" = some (pqAt tcur) := by
        rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_q" (by decide)]; simpa [st0, tcur] using hPQ hstepLt
      have hPKs : stS3.regs .ptr [BK] "p_k" = some (pkAt tcur) := by
        rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_k" (by decide)]; simpa [st0, tcur] using hPK hstepLt
      have hPVs : stS3.regs .ptr [BV] "p_v" = some (pvAt tcur) := by
        rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_v" (by decide)]; simpa [st0, tcur] using hPV hstepLt
      have hPDKs : stS3.regs .ptr [BK] "p_dk" = some (pdkAt tcur) := by
        rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_dk" (by decide)]; simpa [st0, tcur] using hPDK hstepLt
      have hPDVs : stS3.regs .ptr [BV] "p_dv" = some (pdvAt tcur) := by
        rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_dv" (by decide)]; simpa [st0, tcur] using hPDV hstepLt
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pdoAt tcur) (Tile.scalar V))
        (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPDOs]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pqAt tcur) (Tile.scalar K))
        (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPQs]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pkAt tcur) (Tile.scalar K))
        (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPKs]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pvAt tcur) (Tile.scalar V))
        (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPVs]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pdkAt tcur) (Tile.scalar K))
        (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPDKs]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pdvAt tcur) (Tile.scalar V))
        (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPDVs]))) ?_; rintro _ rfl
      first
        | (have hPDBs : stS3.regs .ptr [BV] "p_dbeta" = some (pdbVecAt tcur) := by
            rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_dbeta" (by decide)]; simpa [st0, tcur] using hPDB hstepLt
           have hPBs : stS3.regs .ptr [BV] "p_beta" = some (pbVecAt tcur) := by
            rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_beta" (by decide)]; simpa [st0, tcur] using hPB hstepLt
           refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pdbVecAt tcur) (Tile.scalar V))
            (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPDBs]))) ?_; rintro _ rfl
           refine (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.scalarR (pbVecAt tcur) (Tile.scalar V))
            (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPBs]))).weaken (fun _ h => h) ?_)
        | (have hPDBs : stS3.regs .ptr [] "p_dbeta" = some (pdbScAt tcur) := by
            rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_dbeta" (by decide)]; simpa [st0, tcur] using hPDB hstepLt
           have hPBs : stS3.regs .ptr [] "p_beta" = some (pbScAt tcur) := by
            rw [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "p_beta" (by decide)]; simpa [st0, tcur] using hPB hstepLt
           refine ExecStruct.cons (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.nil (pdbScAt tcur) (Tile.scalar 1))
            (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPDBs]))) ?_; rintro _ rfl
           refine (ExecStruct.assign_op (v := Tile.ptrSub Broadcast.nil (pbScAt tcur) (Tile.scalar 1))
            (OpStruct.of_memFree (A := ALoop1 (step + 1)) (by simp [opMemFree]) (by simp [hPBs]))).weaken (fun _ h => h) ?_)
      rintro _ rfl
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by simp, ?_⟩
      · simp [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "i_v" (by decide), st0, hIV]
      · simp [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "i_k" (by decide), st0, hIK]
      · simp [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "i_bh" (by decide), st0, hIBH]
      · simp [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "mask_bk" (by decide), st0, hMBK]
      · simp [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "mask_bv" (by decide), st0, hMBV]
      · intro hN; simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pqAt, tcur]
        have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
        rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hN; simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pkAt, tcur]
        have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
        rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hN; simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pvAt, tcur]
        have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
        rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hN; simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pdoAt, tcur]
        have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
        rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hN; simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pdkAt, tcur]
        have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
        rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hN; simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pdvAt, tcur]
        have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
        rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring)
      · intro hN
        first
          | (simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pbVecAt, tcur]
             have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
             rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring))
          | (simp; apply Tile.ext; intro _; simp [Tile.ptrSub, pbScAt, tcur]; omega)
      · intro hN
        first
          | (simp; apply Tile.ext; intro i; simp [Tile.ptrSub, pdbVecAt, tcur]
             have hsub : T - 1 - step = (T - 1 - (step + 1)) + 1 := by omega
             rw [hsub]; exact Nat.sub_eq_of_eq_add (by ring))
          | (simp; apply Tile.ext; intro _; simp [Tile.ptrSub, pdbScAt, tcur]; omega)
      · simp [hrS3, hrS2, hrS1, hPP.2.2.2.2.1 "scale" (by decide), st0, hSc]
    · -- Post-Loop 1: optional USE_DH0, debug_barrier(), re-init pointers, optional USE_INITIAL_STATE, Loop 2
      rintro stL1 ⟨hIV, hIK, hIBH, hMBK, hMBV, _, _, _, _, _, _, _, _, hDH, hScL1⟩
      -- Optional USE_DH0 store (grows ALoop1 T to APost1; when USE_DH0 = false, ALoop1 T covers APost1)
      let PPost1 : BlockState → Prop := fun st =>
        st.regs .nat [] "i_v" = some (Tile.scalar iv) ∧
        st.regs .nat [] "i_k" = some (Tile.scalar 0) ∧
        st.regs .nat [] "i_bh" = some (Tile.scalar ibh) ∧
        st.regs .bool [BK] "mask_bk" = some maskBK ∧
        st.regs .bool [BV] "mask_bv" = some maskBV ∧
        (st.regs .real [] "scale").isSome = Bool.true
      first
        | (refine ExecStruct.seq (A₁ := APost1) (l₁ := [_, _]) (P := PPost1) ?_ ?_
           · refine ExecStruct.cons (ExecStruct.assign_op (v := pdh0Tile) (OpStruct.of_memFree (A := ALoop1 T) (by simp [opMemFree]) (by
               simp [hIV, hIK, hIBH, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, pdh0Tile]))) ?_; rintro _ rfl
             refine (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := ALoop1 T) (A₁ := APost1)
               (S := [⟨.real, [BK, BV], "d_h"⟩]) (ptrs := pdh0Tile) (masks := maskKV)
               (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
               (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simpa using hDH)
               (by simp [opPureTotal])
               (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hMBK, hMBV, Tile.bop, Tile.expandDim, maskBK, maskBV, maskKV]))
               (fun i hi => by
                 simp only [maskKV, Bool.and_eq_true, decide_eq_true_eq] at hi
                 right; exact ⟨rfl, rfl, i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, rfl⟩)
               (fun reg off hA => by
                 rcases hA with hL | ⟨_, hr, dk_, dv_, hdk, hk, hdv, hv, ho⟩
                 · exact Or.inl hL
                 · refine Or.inr ⟨(⟨dk_, hdk⟩, ⟨dv_, hdv⟩, PUnit.unit), ?_, hr.symm, ho.symm⟩
                   simp [maskKV, hk, hv])).weaken (fun _ h => h) ?_
             rintro stD ⟨hrD, _, _, _⟩
             exact ⟨by simp [hrD, hIV], by simp [hrD, hIK], by simp [hrD, hIBH], by simp [hrD, hMBK], by simp [hrD, hMBV], by simp [hrD, hScL1]⟩)
        | (refine ExecStruct.seq (A₁ := APost1) (l₁ := []) (P := PPost1) ?_ ?_
           · exact ExecStruct.nil ⟨hIV, hIK, hIBH, hMBK, hMBV, hScL1⟩
               (fun a ha => ha.elim id (fun h => absurd h.1 Bool.false_ne_true)))
      rintro stB ⟨hIVb, hIKb, hIBHb, hMBKb, hMBVb, hScB⟩
      -- tl.debug_barrier() = .ifThen (.constBool false) []
      refine ExecStruct.cons (ExecStruct.ifThen (b := Bool.false) (A₁ := APost1) (P := fun st => st = stB)
        (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by simp))
        (by simp)) ?_; rintro _ rfl
      -- h = zeros; p_q, p_k, p_v, p_beta, p_do, p_dq, p_dv, p_dk
      refine ExecStruct.cons_assign_pureTotal (S := []) (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ => ?_)
      refine ExecStruct.cons (ExecStruct.assign_op (v := pqAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIKb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pqAt]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIKb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pkAt]))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pvAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIVb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pvAt]
        funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      first
        | (refine ExecStruct.cons (ExecStruct.assign_op (v := pbVecAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
            simp [hIVb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pbVecAt]
            funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl)
        | (refine ExecStruct.cons (ExecStruct.assign_op (v := pbScAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
            simp [hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, pbScAt]))) ?_; rintro _ rfl)
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdoAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIVb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pdoAt]
        funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdqAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIVb, hIKb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pdqAt]
        funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdvAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIVb, hIKb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pdvAt]
        funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdkAt 0) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
        simp [hIVb, hIKb, hIBHb, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add, pdkAt]
        funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      -- Optional USE_INITIAL_STATE block
      try (
        refine ExecStruct.cons (ExecStruct.assign_op (v := maskKV) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
          simp [hMBKb, hMBVb, Tile.bop, Tile.expandDim, maskBK, maskBV, maskKV]))) ?_; rintro _ rfl
        refine ExecStruct.cons (ExecStruct.assign_op (v := ph0Tile) (OpStruct.of_memFree (A := APost1) (by simp [opMemFree]) (by
          simp [hIVb, hIKb, hIBHb, Tile.ptrAdd, Tile.bop, Tile.expandDim, NumericDType.mul, NumericDType.add, ph0Tile]))) ?_; rintro _ rfl
        refine ExecStruct.cons_hoisted_load [⟨.real, [BK, BV], "h"⟩] ?_
          (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
          (by simp [opPureTotal]) (fun _ vh1 => ?_)
        · exact OpStruct.load_ptr_maskOther_pure (ptrs := ph0Tile) (masks := maskKV)
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (OpStruct.of_memFree (by simp [opMemFree]) (by simp))
            (by simp [opPureTotal])
            (fun i hi => by
              simp only [maskKV, Bool.and_eq_true, decide_eq_true_eq] at hi
              left; left; right; right; exact ⟨rfl, rfl, i.1.val, i.2.1.val, i.1.isLt, hi.1, i.2.1.isLt, hi.2, rfl⟩))
      -- Loop 2: forward pass `for i in range(0, T)` reloading own-written `dk`, `dv` from `APost1`!
      refine ExecStruct.weaken (A₁ := ALoop2 T) (P := Inv2 T) ?_ (fun _ h => h) (fun _ _ => trivial)
      refine ExecStruct.mono_init (A₀' := ALoop2 0) ?_
        (fun _ h => by rcases h with hP | ⟨_, _, _, h0, _⟩; exact hP; omega)
      refine ExecStruct.forRange_one (W := W) (A := ALoop2) (Inv := Inv2) (start := 0) (stop := T)
        (Nat.zero_le T)
        (by simp [Inv2, hMBKb, hMBVb, hScB]) ?_
      intro t _ htlt stI ⟨hMBK2, hMBV2, hPK2, hPV2, hPDO2, hPDK2, hPDV2, hPDQ2, hPB2, hH2, hSc2⟩
      let st0 := stI.setReg "i" .nat [] (Tile.scalar t)
      -- Reload d_k and d_v from ALoop1 T (strictly inside APost1 ⊆ ALoop2 t — NOT in R!)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vdk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pdkAt t) (masks := maskBK)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPDK2]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBK2]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right; left; left
            refine ⟨rfl, T - 1 - t, i.1.val, by omega, by omega, i.1.isLt, of_decide_eq_true hi, ?_⟩
            have hsub : T - 1 - (T - 1 - t) = t := (by omega)
            rw [hsub])
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vdv => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pdvAt t) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPDV2]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBV2]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; right; left; right
            refine ⟨rfl, T - 1 - t, i.1.val, by omega, by omega, i.1.isLt, of_decide_eq_true hi, ?_⟩
            have hsub : T - 1 - (T - 1 - t) = t := (by omega)
            rw [hsub])
      -- d_k -= sum(d_v[None, :] * h, 1)
      refine ExecStruct.cons_assign_pureTotal
        (S := [⟨.real, [BK], "d_k"⟩, ⟨.real, [BV], "d_v"⟩, ⟨.real, [BK, BV], "h"⟩])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl
          · simp
          · simp
          · simpa [st0] using hH2)
        (by simp [opPureTotal]) (fun vdk' => ?_)
      -- tl.store(p_dk, d_k.to(...), mask=mask_bk) (already in ALoop2 t!)
      refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := ALoop2 t) (A₁ := ALoop2 t)
        (S := [⟨.real, [BK], "d_k"⟩]) (ptrs := pdkAt t) (masks := maskBK)
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hPDK2]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; simp)
        (by simp [opPureTotal])
        (OpStruct.of_memFree (by simp [opMemFree]) (by simp [st0, hMBK2]))
        (fun i hi => by left; left; left; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        (fun _ _ h => Or.inl h)) ?_
      rintro stS1 ⟨hrS1, _, _, _⟩
      -- b_k, b_v, b_do, b_beta
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbk => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pkAt t) (masks := maskBK)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hPK2]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hMBK2]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; left; left; left; right
            exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbv => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pvAt t) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hPV2]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hMBV2]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; left; left; right; left
            exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbdo => ?_)
      · exact OpStruct.load_ptr_maskOther_pure (ptrs := pdoAt t) (masks := maskBV)
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hPDO2]))
          (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hMBV2]))
          (by simp [opPureTotal])
          (fun i hi => by
            left; left; left; left; right; right
            exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
      refine ExecStruct.cons_hoisted_load [] ?_ (fun _ h => by cases h) (by simp [opPureTotal]) (fun _ vbb => ?_)
      · first
          | exact OpStruct.load_ptr_maskOther_pure (ptrs := pbVecAt t) (masks := maskBV)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0]; simpa using hPB2))
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0, hMBV2]))
              (by simp [opPureTotal])
              (fun i hi => by
                left; left; left; right; left; left
                exact ⟨rfl, by simp only [↓reduceIte]; exact ⟨t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩⟩)
          | exact OpStruct.load_ptr_none (ptrs := pbScAt t)
              (OpStruct.of_memFree (by simp [opMemFree]) (by simp [hrS1, st0]; simpa using hPB2))
              (fun _ => by
                left; left; left; right; left; left
                exact ⟨rfl, by simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨t, htlt, rfl⟩⟩)
      -- 4 pure updates: b_v *= b_beta; h += ...; _d_q = ...; d_q = ...
      refine ExecStruct.pureBlock
        (S := [⟨.real, [BV], "b_v"⟩, ⟨.real, betaShape, "b_beta"⟩, ⟨.real, [BK, BV], "h"⟩,
          ⟨.real, [BK], "b_k"⟩, ⟨.real, [BV], "b_do"⟩, ⟨.real, [], "scale"⟩])
        (X := ["mask_bk", "mask_bv", "p_k", "p_v", "p_do", "p_dk", "p_dv", "p_dq", "p_beta", "scale"])
        (l := [_, _, _, _])
        (fun rk hrk => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk
          rcases hrk with rfl | rfl | rfl | rfl | rfl | rfl
          · simp
          · simp [betaShape]
          · simpa [hrS1, st0] using hH2
          · simp
          · simp
          · simpa [hrS1, st0] using hSc2)
        (by simp [pureBlockOk, pureStmtOk, opPureTotal, betaShape, -List.contains_eq_mem]; rfl) ?_
      intro stP hPP
      -- tl.store(p_dq, d_q.to(...), mask=mask_bk) -> grows ALoop2 t to ALoop2 (t + 1)
      refine ExecStruct.cons (ExecStruct.store_ptr_mask_pure (W := W) (A₀ := ALoop2 t) (A₁ := ALoop2 (t + 1))
        (S := [⟨.real, [BK], "d_q"⟩]) (ptrs := pdqAt t) (masks := maskBK)
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "p_dq" (by decide) .ptr [BK]
          simp [h1, hrS1, st0, hPDQ2]))
        (fun rk hrk => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hrk; subst hrk; exact hPP.2.2.2.2.2 ⟨.real, [BK], "d_q"⟩ (by simp))
        (by simp [opPureTotal])
        (OpStruct.of_memFree (by simp [opMemFree]) (by
          have h1 := hPP.2.2.2.2.1 "mask_bk" (by decide) .bool [BK]
          simp [h1, hrS1, st0, hMBK2]))
        (fun i hi => by left; right; right; exact ⟨rfl, t, i.1.val, htlt, i.1.isLt, of_decide_eq_true hi, rfl⟩)
        (fun reg off hA1 => by
          rcases hA1 with hP | ⟨hr, t', dk_, ht', htT, hdk, hk, ho⟩
          · exact Or.inl (Or.inl hP)
          · by_cases hlt : t' < t
            · exact Or.inl (Or.inr ⟨hr, t', dk_, hlt, htT, hdk, hk, ho⟩)
            · have hEq : t' = t := by omega
              subst hEq; exact Or.inr ⟨(⟨dk_, hdk⟩, PUnit.unit), decide_eq_true hk, hr.symm, ho.symm⟩)) ?_
      rintro stS2 ⟨hrS2, _, _, _⟩
      -- Advance 7 pointers: p_k, p_do, p_v, p_dk, p_dv, p_dq, p_beta
      have hPKs : stS2.regs .ptr [BK] "p_k" = some (pkAt t) := by
        rw [hrS2, hPP.2.2.2.2.1 "p_k" (by decide)]; simpa [hrS1, st0] using hPK2
      have hPDOs : stS2.regs .ptr [BV] "p_do" = some (pdoAt t) := by
        rw [hrS2, hPP.2.2.2.2.1 "p_do" (by decide)]; simpa [hrS1, st0] using hPDO2
      have hPVs : stS2.regs .ptr [BV] "p_v" = some (pvAt t) := by
        rw [hrS2, hPP.2.2.2.2.1 "p_v" (by decide)]; simpa [hrS1, st0] using hPV2
      have hPDKs : stS2.regs .ptr [BK] "p_dk" = some (pdkAt t) := by
        rw [hrS2, hPP.2.2.2.2.1 "p_dk" (by decide)]; simpa [hrS1, st0] using hPDK2
      have hPDVs : stS2.regs .ptr [BV] "p_dv" = some (pdvAt t) := by
        rw [hrS2, hPP.2.2.2.2.1 "p_dv" (by decide)]; simpa [hrS1, st0] using hPDV2
      have hPDQs : stS2.regs .ptr [BK] "p_dq" = some (pdqAt t) := by
        rw [hrS2, hPP.2.2.2.2.1 "p_dq" (by decide)]; simpa [hrS1, st0] using hPDQ2
      refine ExecStruct.cons (ExecStruct.assign_op (v := pkAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
        simp [hPKs, Tile.ptrAdd, pkAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdoAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
        simp [hPDOs, Tile.ptrAdd, pdoAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pvAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
        simp [hPVs, Tile.ptrAdd, pvAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdkAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
        simp [hPDKs, Tile.ptrAdd, pdkAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdvAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
        simp [hPDVs, Tile.ptrAdd, pdvAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      refine ExecStruct.cons (ExecStruct.assign_op (v := pdqAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
        simp [hPDQs, Tile.ptrAdd, pdqAt]; funext i; apply Prod.ext <;> first | rfl | ring))) ?_; rintro _ rfl
      first
        | (have hPBs : stS2.regs .ptr [BV] "p_beta" = some (pbVecAt t) := by
            rw [hrS2, hPP.2.2.2.2.1 "p_beta" (by decide)]; simpa [hrS1, st0] using hPB2
           refine (ExecStruct.assign_op (v := pbVecAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
            simp [hPBs, Tile.ptrAdd, pbVecAt]; funext i; apply Prod.ext <;> first | rfl | ring))).weaken (fun _ h => h) ?_)
        | (have hPBs : stS2.regs .ptr [] "p_beta" = some (pbScAt t) := by
            rw [hrS2, hPP.2.2.2.2.1 "p_beta" (by decide)]; simpa [hrS1, st0] using hPB2
           refine (ExecStruct.assign_op (v := pbScAt (t + 1)) (OpStruct.of_memFree (A := ALoop2 (t + 1)) (by simp [opMemFree]) (by
            simp [hPBs, Tile.ptrAdd, pbScAt]; rw [Nat.add_assoc]))).weaken (fun _ h => h) ?_)
      rintro _ rfl
      refine ⟨?_, ?_, by simp, by simp, by simp, by simp, by simp, by simp, by simp, ?_, ?_⟩
      · simp [hrS2, hPP.2.2.2.2.1 "mask_bk" (by decide), hrS1, st0, hMBK2]
      · simp [hrS2, hPP.2.2.2.2.1 "mask_bv" (by decide), hrS1, st0, hMBV2]
      · simp [hrS2]; exact hPP.2.2.2.2.2 ⟨.real, [BK, BV], "h"⟩ (by simp)
      · simp [hrS2, hPP.2.2.2.2.1 "scale" (by decide), hrS1, st0, hSc2]

/-- Structural opaque-FP theorem for `fused_recurrent_delta.backwardKernel`.

Host invariants from `bench/tritonbench_g/fused_recurrent_delta/fused_recurrent_delta.py:336-365`:
- `NK = triton.cdiv(K, BK); assert NK == 1` (line 338), `grid = (NV, NK, B * H)` (line 346).
- `1 ≤ T` ensures the initial `(T - 1)` pointer offsets do not underflow.
- Tight `readDom` strictly excludes `dk` and `dv`: Loop 2 reloads only cells written by Loop 1 in the same program.
- Region-model note: `dk`, `dv`, `dbeta`, `dq`, and (when `USE_DH0 = true`) `dh0` are modeled as pairwise distinct regions.
- Runtime scalar binding note: `backwardSignature` leaves the FP scalar `scale` as an unbound scalar register
  (`Op.ref .real [] "scale"`), so `hScale` requires `s.regs .real [] "scale"` to be initialized before launch. -/
theorem fusedRecurrentDelta_backward_structural
    (q k v beta dht dh0 do_ dq dk dv dbeta h0 : RegionName)
    (s_qk_h s_vo_h NK B H T K V BK BV NV : Nat)
    (USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT : Bool)
    (hT : 1 ≤ T) (hNK : 0 < NK) (hSqkh : T * K ≤ s_qk_h) (hSvh : T * V ≤ s_vo_h)
    (hDkDv : dk ≠ dv) (hDkDb : dk ≠ dbeta) (hDkDq : dk ≠ dq)
    (hDvDb : dv ≠ dbeta) (hDvDq : dv ≠ dq) (hDbDq : dbeta ≠ dq)
    (hDh0 : USE_DH0 = Bool.true → dh0 ≠ dk ∧ dh0 ≠ dv ∧ dh0 ≠ dbeta ∧ dh0 ≠ dq)
    (s : BlockState) (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    GridStructural
      (FusedRecurrentDelta.Runtime.backwardKernel q k v beta dht dh0 do_ dq dk dv dbeta h0
        s_qk_h s_vo_h NK B H T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT).toAlgKernel
      ⟨[NV, 1, B * H]⟩
      (fun idx => fusedRecDeltaBwdOwn dk dv dbeta dq dh0 s_qk_h s_vo_h NK B H T K V BK BV
        IS_HEADWISE_BETA USE_DH0 (idx.toPids 0) (idx.toPids 2))
      (fun idx => fusedRecDeltaBwdReadDom q k v beta do_ dht h0 s_qk_h s_vo_h T K V BK BV
        USE_INITIAL_STATE IS_HEADWISE_BETA USE_DHT (idx.toPids 0) (idx.toPids 2))
      s ∧
    (∀ (idx : GridIndex ⟨[NV, 1, B * H]⟩) (a : RegionName × Nat), fusedRecDeltaBwdOwn dk dv dbeta dq dh0 s_qk_h s_vo_h NK B H T K V BK BV
        IS_HEADWISE_BETA USE_DH0 (idx.toPids 0) (idx.toPids 2) a →
      (((a.1 = dk ∧ a.2 < NV * (B * H) * s_qk_h) ∨
        (a.1 = dv ∧ a.2 < (B * H) * s_vo_h)) ∨
       ((a.1 = dbeta ∧ a.2 < if IS_HEADWISE_BETA = Bool.true then NV * NK * (B * H) * s_vo_h else NV * (B * H) * T) ∨
        (a.1 = dq ∧ a.2 < NV * (B * H) * s_qk_h))) ∨
      (USE_DH0 = Bool.true ∧ a.1 = dh0 ∧ a.2 < (B * H) * K * V)) := by
  refine ⟨GridStructural.ofProgram (fun st idx hregs _ => ?_) (fun i₁ i₂ hne a h₁ h₂ => ?_),
    fun idx a ha => fusedRecurrentDelta_backward_foot_inBounds dk dv dbeta dq dh0 s_qk_h s_vo_h
      NK B H T K V BK BV NV IS_HEADWISE_BETA USE_DH0 hNK hSqkh hSvh idx a ha⟩
  · have hik0 : idx.toPids 1 = 0 := Nat.lt_one_iff.mp (grid3_pid1_lt idx)
    have hProg := fusedRecurrentDelta_backward_program q k v beta dht dh0 do_ dq dk dv dbeta h0
      s_qk_h s_vo_h NK B H T K V BK BV USE_INITIAL_STATE IS_HEADWISE_BETA USE_DH0 USE_DHT hT
      (st.withGridIndex idx) (by simpa [BlockState.withGridIndex, BlockState.withPids] using hik0)
      (by simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids, hregs] using hScale)
    simpa [BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids] using hProg
  · have h1eq : i₁.toPids 1 = i₂.toPids 1 := by
      have a1 := Nat.lt_one_iff.mp (grid3_pid1_lt i₁)
      have a2 := Nat.lt_one_iff.mp (grid3_pid1_lt i₂)
      omega
    rcases h₁ with (((⟨hr₁, t₁, dk₁, ht₁, _, hk₁, ho₁⟩ | ⟨hr₁, t₁, dv₁, ht₁, hdv₁, hv₁, ho₁⟩) |
        (⟨hr₁, hdb₁⟩ | ⟨hr₁, t₁, dk₁, ht₁, _, hk₁, ho₁⟩)) | ⟨hdh₁, hr₁, dk₁, dv₁, _, hk₁, hdv₁, hv₁, ho₁⟩) <;>
    rcases h₂ with (((⟨hr₂, t₂, dk₂, ht₂, _, hk₂, ho₂⟩ | ⟨hr₂, t₂, dv₂, ht₂, hdv₂, hv₂, ho₂⟩) |
        (⟨hr₂, hdb₂⟩ | ⟨hr₂, t₂, dk₂, ht₂, _, hk₂, ho₂⟩)) | ⟨hdh₂, hr₂, dk₂, dv₂, _, hk₂, hdv₂, hv₂, ho₂⟩)
    · have hEq : (i₁.toPids 2 + i₁.toPids 0 * (B * H)) * s_qk_h + (t₁ * K + dk₁) =
          (i₂.toPids 2 + i₂.toPids 0 * (B * H)) * s_qk_h + (t₂ * K + dk₂) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨hbhEq, _⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hk₁) hSqkh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hk₂) hSqkh) hEq
      have hbhEq' : i₁.toPids 0 * (B * H) + i₁.toPids 2 = i₂.toPids 0 * (B * H) + i₂.toPids 2 := by omega
      have ⟨h0eq, h2eq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hbhEq'
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDkDv (hr₁.symm.trans hr₂)
    · exact hDkDb (hr₁.symm.trans hr₂)
    · exact hDkDq (hr₁.symm.trans hr₂)
    · exact (hDh0 hdh₂).1 (hr₂.symm.trans hr₁)
    · exact hDkDv (hr₂.symm.trans hr₁)
    · have hEq : i₁.toPids 2 * s_vo_h + (t₁ * V + (i₁.toPids 0 * BV + dv₁)) =
          i₂.toPids 2 * s_vo_h + (t₂ * V + (i₂.toPids 0 * BV + dv₂)) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨h2eq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hv₁) hSvh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hv₂) hSvh) hEq
      have ⟨_, hveq⟩ := stride2_inj hv₁ hv₂ hrem
      have ⟨h0eq, _⟩ := stride2_inj hdv₁ hdv₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDvDb (hr₁.symm.trans hr₂)
    · exact hDvDq (hr₁.symm.trans hr₂)
    · exact (hDh0 hdh₂).2.1 (hr₂.symm.trans hr₁)
    · exact hDkDb (hr₂.symm.trans hr₁)
    · exact hDvDb (hr₂.symm.trans hr₁)
    · cases hH : IS_HEADWISE_BETA with
      | «true» =>
        simp only [hH, ↓reduceIte] at hdb₁ hdb₂
        rcases hdb₁ with ⟨t₁, dv₁, ht₁, hdv₁, hv₁, ho₁⟩
        rcases hdb₂ with ⟨t₂, dv₂, ht₂, hdv₂, hv₂, ho₂⟩
        have hEq : (i₁.toPids 2 + i₁.toPids 0 * (B * H) * NK) * s_vo_h + (t₁ * V + (i₁.toPids 0 * BV + dv₁)) =
            (i₂.toPids 2 + i₂.toPids 0 * (B * H) * NK) * s_vo_h + (t₂ * V + (i₂.toPids 0 * BV + dv₂)) := by
          have := ho₁.symm.trans ho₂; omega
        have ⟨hbhEq, hrem⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hv₁) hSvh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hv₂) hSvh) hEq
        have ⟨_, hveq⟩ := stride2_inj hv₁ hv₂ hrem
        have ⟨h0eq, _⟩ := stride2_inj hdv₁ hdv₂ hveq
        have h2eq : i₁.toPids 2 = i₂.toPids 2 := by rw [h0eq] at hbhEq; omega
        exact hne (grid3_ext h0eq h1eq h2eq)
      | «false» =>
        simp only [hH, Bool.false_eq_true, ↓reduceIte] at hdb₁ hdb₂
        rcases hdb₁ with ⟨t₁, ht₁, ho₁⟩
        rcases hdb₂ with ⟨t₂, ht₂, ho₂⟩
        have ⟨hbhEq, _⟩ := stride2_inj ht₁ ht₂ (ho₁.symm.trans ho₂)
        have hbhEq' : i₁.toPids 0 * (B * H) + i₁.toPids 2 = i₂.toPids 0 * (B * H) + i₂.toPids 2 := by omega
        have ⟨h0eq, h2eq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hbhEq'
        exact hne (grid3_ext h0eq h1eq h2eq)
    · exact hDbDq (hr₁.symm.trans hr₂)
    · exact (hDh0 hdh₂).2.2.1 (hr₂.symm.trans hr₁)
    · exact hDkDq (hr₂.symm.trans hr₁)
    · exact hDvDq (hr₂.symm.trans hr₁)
    · exact hDbDq (hr₂.symm.trans hr₁)
    · have hEq : (i₁.toPids 2 + i₁.toPids 0 * (B * H)) * s_qk_h + (t₁ * K + dk₁) =
          (i₂.toPids 2 + i₂.toPids 0 * (B * H)) * s_qk_h + (t₂ * K + dk₂) := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨hbhEq, _⟩ := stride2_inj (Nat.lt_of_lt_of_le (linear2_lt ht₁ hk₁) hSqkh) (Nat.lt_of_lt_of_le (linear2_lt ht₂ hk₂) hSqkh) hEq
      have hbhEq' : i₁.toPids 0 * (B * H) + i₁.toPids 2 = i₂.toPids 0 * (B * H) + i₂.toPids 2 := by omega
      have ⟨h0eq, h2eq⟩ := stride2_inj (grid3_pid2_lt i₁) (grid3_pid2_lt i₂) hbhEq'
      exact hne (grid3_ext h0eq h1eq h2eq)
    · exact (hDh0 hdh₂).2.2.2 (hr₂.symm.trans hr₁)
    · exact (hDh0 hdh₁).1 (hr₁.symm.trans hr₂)
    · exact (hDh0 hdh₁).2.1 (hr₁.symm.trans hr₂)
    · exact (hDh0 hdh₁).2.2.1 (hr₁.symm.trans hr₂)
    · exact (hDh0 hdh₁).2.2.2 (hr₁.symm.trans hr₂)
    · have hEq : i₁.toPids 2 * (K * V) + (dk₁ * V + (i₁.toPids 0 * BV + dv₁)) =
          i₂.toPids 2 * (K * V) + (dk₂ * V + (i₂.toPids 0 * BV + dv₂)) := by
        have := ho₁.symm.trans ho₂
        linarith [mul_assoc (i₁.toPids 2) K V, mul_assoc (i₂.toPids 2) K V]
      have ⟨h2eq, hrem⟩ := stride2_inj (linear2_lt hk₁ hv₁) (linear2_lt hk₂ hv₂) hEq
      have ⟨_, hveq⟩ := stride2_inj hv₁ hv₂ hrem
      have ⟨h0eq, _⟩ := stride2_inj hdv₁ hdv₂ hveq
      exact hne (grid3_ext h0eq h1eq h2eq)

end FusedRecurrentDeltaRow

/-! ## Section 11: Concrete Zero-Binder Non-Vacuity Witnesses (All 10 Rows)

Each witness theorem below carries zero binders, discharges every precondition of the
corresponding row's structural theorem on concrete non-degenerate dimensions (multi-program
grids), and exercises:
1. Ordinary disjoint-write whole-grid launch existence (`∃ F, Nonempty (Kernel.GridLaunchedOrdinary ...)`),
2. Exterior write-frame preservation (both an out-of-extent output cell and an input region cell),
3. Cross-program `read_locality` under a genuine single-cell memory perturbation (`MemCell.real 1` vs
   `MemCell.real 0`) targeting another program's input cell strictly outside `readDom idx0`, and
4. Active-footprint in-bounds containment.
All 10 Batch-5 rows (10/10) are concretely witnessed. -/

section ConcreteWitnesses
open VeriTile.Bench.Repairs

private def witnessState : BlockState := default

private def perturbAt (r0 : RegionName) (o0 : Nat) : RegionName → Nat → MemCell :=
  fun r o => if r = r0 ∧ o = o0 then MemCell.real 1 else witnessState.mem r o

private theorem perturbAt_eq_of_ne {r0 r : RegionName} {o0 o : Nat}
    (h : ¬ (r = r0 ∧ o = o0)) : perturbAt r0 o0 r o = witnessState.mem r o :=
  if_neg h

private def idx1_zero {n0 : Nat} (h0 : 0 < n0) : GridIndex ⟨[n0]⟩ :=
  fun ax => match ax with
    | ⟨0, _⟩ => ⟨0, by simpa [Grid.dim] using h0⟩

@[simp] private theorem idx1_zero_pid0 {n0 : Nat} (h0 : 0 < n0) :
    (idx1_zero h0).toPids 0 = 0 := by
  simp [idx1_zero, GridIndex.toPids, Grid.rank]

private def idx3_mk {n0 n1 n2 : Nat} (a b c : Nat)
    (ha : a < n0) (hb : b < n1) (hc : c < n2) : GridIndex ⟨[n0, n1, n2]⟩ :=
  fun ax => match ax with
    | ⟨0, _⟩ => ⟨a, by simpa [Grid.dim] using ha⟩
    | ⟨1, _⟩ => ⟨b, by simpa [Grid.dim] using hb⟩
    | ⟨2, _⟩ => ⟨c, by simpa [Grid.dim] using hc⟩

@[simp] private theorem idx3_mk_pid0 {n0 n1 n2 a b c : Nat} (ha : a < n0) (hb : b < n1) (hc : c < n2) :
    (idx3_mk a b c ha hb hc).toPids 0 = a := by
  simp [idx3_mk, GridIndex.toPids, Grid.rank]

@[simp] private theorem idx3_mk_pid1 {n0 n1 n2 a b c : Nat} (ha : a < n0) (hb : b < n1) (hc : c < n2) :
    (idx3_mk a b c ha hb hc).toPids 1 = b := by
  simp [idx3_mk, GridIndex.toPids, Grid.rank]

@[simp] private theorem idx3_mk_pid2 {n0 n1 n2 a b c : Nat} (ha : a < n0) (hb : b < n1) (hc : c < n2) :
    (idx3_mk a b c ha hb hc).toPids 2 = c := by
  simp [idx3_mk, GridIndex.toPids, Grid.rank]

/-- **Row 1 concrete zero-binder witness (`bmm_chunk_fwd`):**
2-batch × 2-chunk grid (`seqlen = 4, chunk_size = 2, K = 2, ngroups = 1, BM = BN = BK = 2`).
Perturbs batch 1's input cell `("a", 8)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_bmm_chunk_fwd :
    let k := (BmmChunkFwd.originalKernel .fp32 .fp32 .real .real "a" "b" "out" ⟨"seq"⟩
      4 2 2 1 8 2 2 1 8 2 2 1 8 4 4 2 1 4 1 2 2 2 Bool.false Bool.false).toAlgKernel
    let g : Grid := ⟨[1, 2, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "out" 16 = witnessState.mem "out" 16 ∧
      F.mem "a" 0 = witnessState.mem "a" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "a" 8 } F₂ →
      ∀ r o, bmmChunkFwdOwn "out" 2 1 8 4 4 2 1 2 2 Bool.false
        (idx0.toPids 0) (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idx0
  have hs := bmmChunkFwd_original_structural .fp32 .fp32 .real .real "a" "b" "out" ⟨"seq"⟩
    4 2 2 1 8 2 2 1 8 2 2 1 8 4 4 2 1 4 1 2 2 2 1 2 2 2 Bool.false Bool.false
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (Or.inl rfl) (by decide) (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "out" 16 (fun idx hown => by have := hs.2 idx ("out", 16) hown; omega)
  · exact hs.1.frame F hL "a" 0 (fun idx hown => by have := (hs.2 idx ("a", 0) hown).1; exact absurd this (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "a" 8) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [bmmChunkFwdReadDom, fpOr, idx0, idx3_mk_pid0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with (⟨_, _, r_, col_, hr, hcol, _, _, ho⟩ | ⟨_, hr, _⟩) | ⟨_, _, hr, _⟩
    · omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)

/-- **Row 2 concrete zero-binder witness (`chunk_bwd_dqkg`):**
`NK = 1, NT = 2, BH = 2` grid (`T = 4, K = 2, V = 2, BT = BK = BV = 2`).
Perturbs head 1's gate cell `("g", 4)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_chunk_bwd_dqkg :
    let k := (ChunkBwdDqkg.TypedSource.originalKernel .real .real .fp32 .fp32
      "q" "k" "v" "h" "g" "do" "dh" "dq" "dk" "dg" 8 2 8 2 8 2 4 2 2 2 2 2 2 1).toAlgKernel
    let g : Grid := ⟨[1, 2, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "dq" 16 = witnessState.mem "dq" 16 ∧
      F.mem "q" 0 = witnessState.mem "q" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "g" 4 } F₂ →
      ∀ r o, chunkBwdDqkgOwn "dq" "dk" "dg" 8 2 4 2 2 2 2
        (idx0.toPids 0) (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idx0
  have hs := chunkBwdDqkg_original_structural .real .real .fp32 .fp32
    "q" "k" "v" "h" "g" "do" "dh" "dq" "dk" "dg" 8 2 8 2 8 2 4 2 2 2 2 2 2 1 2 1
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "dq" 16 (fun idx hown => by
      rcases hs.2 idx ("dq", 16) hown with ⟨_, hlt⟩ | ⟨hr, _⟩ | ⟨hr, _⟩
      · omega
      · exact absurd hr (by decide)
      · exact absurd hr (by decide))
  · exact hs.1.frame F hL "q" 0 (fun idx hown => by
      rcases hs.2 idx ("q", 0) hown with ⟨hr, _⟩ | ⟨hr, _⟩ | ⟨hr, _⟩ <;> exact absurd hr (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "g" 4) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [chunkBwdDqkgReadDom, fpOr, idx0, idx3_mk_pid0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with ((⟨_, hG⟩ | ⟨hr, _⟩) | (⟨hr, _⟩ | ⟨hr, _⟩)) | ((⟨hr, _⟩ | ⟨hr, _⟩) | ⟨hr, _⟩)
    · rcases hG with ⟨dr, hdr, _, ho⟩ | ho <;> omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)

/-- **Row 3 concrete zero-binder witness (`chunk_delta_fwd`):**
`1 × 1 × 2` grid (`B = 2, H = 1, T = 4, K = 2, V = 2, BT = BC = BK = BV = 2, NT = 2`).
Perturbs head 1's key cell `("key", 8)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_chunk_delta_fwd :
    let p : ChunkDeltaFwd.Parameters :=
      { B := 2, H := 1, T := 4, K := 2, V := 2, BT := 2, BC := 2, BK := 2, BV := 2, NT := 2,
        wBatch := 8, wHead := 8, wTime := 2, wDim := 1, useSeed := Bool.false, storeFinal := Bool.false }
    let k := (ChunkDeltaFwd.sourceKernel p).toAlgKernel
    let g : Grid := ⟨[1, 1, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "history" 16 = witnessState.mem "history" 16 ∧
      F.mem "key" 0 = witnessState.mem "key" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "key" 8 } F₂ →
      ∀ r o, chunkDeltaFwdOwn p (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro p k g idx0
  have hs := chunk_delta_fwd_structural p 1 2 (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "history" 16 (fun idx hown => by
      rcases hs.2 idx ("history", 16) hown with ⟨_, hlt⟩ | ⟨hr, _⟩ | ⟨hf, _, _⟩
      · simp [p] at hlt
      · exact absurd hr (by decide)
      · exact absurd hf (by decide))
  · exact hs.1.frame F hL "key" 0 (fun idx hown => by
      rcases hs.2 idx ("key", 0) hown with ⟨hr, _⟩ | ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> exact absurd hr (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "key" 8) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [chunkDeltaFwdRead, fpOr, p, idx0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with (⟨_, hr, _⟩ | ⟨_, it, hit, ic, hic, r_, hr, hrK, c_, hc, ht, ho⟩) | (⟨hr, _⟩ | ⟨hr, _⟩)
    · exact absurd hr (by decide)
    · omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)

/-- **Row 4 concrete zero-binder witness (`chunk_gate_recurrence`):**
`2 × 2 × 2` grid (`NUM_HEAD = 2, NUM_BLOCK = 2, D_MODEL_K = D_MODEL_V = 4, BLOCK_MODEL_K = BLOCK_MODEL_V = 2`).
Perturbs head 1's decay cell `("d", 2)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_chunk_gate_recurrence :
    let k := (ChunkGateRecurrence.Kernels.forwardKernel "S" "d" "O" "last_kv"
      2 2 4 4 2 2 0 0 0 0 Bool.false).toAlgKernel
    let g : Grid := ⟨[2, 2, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "O" 64 = witnessState.mem "O" 64 ∧
      F.mem "S" 0 = witnessState.mem "S" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "d" 2 } F₂ →
      ∀ r o, chunkGateRecFwdOwn "O" 2 4 4 2 2
        (idx0.toPids 0) (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idx0
  have hs := chunk_gate_recurrence_forward_structural "S" "d" "O" "last_kv"
    2 2 4 4 2 2 0 0 0 0 Bool.false 2 2 2
    (by decide) (fun h => absurd h (by decide)) (by decide) (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "O" 64 (fun idx hown => by have := hs.2 idx ("O", 64) hown; omega)
  · exact hs.1.frame F hL "S" 0 (fun idx hown => by have := (hs.2 idx ("S", 0) hown).1; exact absurd this (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "d" 2) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [chunkGateRecFwdRead, fpOr, idx0, idx3_mk_pid0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with (⟨hf, _⟩ | ⟨_, i, hi, ho⟩) | ⟨hr, _⟩
    · exact absurd hf (by decide)
    · omega
    · exact absurd hr (by decide)

/-- **Row 5 concrete zero-binder witness (`chunk_gla_fwd`):**
`2 × (2 * 2) × 2` grid (`T = 8, K = 2, BT = 4, BC = 2, BK = 2, NC = 2, NT = 2, BH = 2`) with
active sub-tile program `(0, 2, 0)` (`i_i = 1, i_j = 0 < 1`).
Perturbs head 1's query cell `("q", 16)` outside program `(0, 2, 0)`'s `readDom`. -/
theorem witness_chunk_gla_fwd :
    let k := (ChunkGlaFwd.interOriginalKernel .fp32 .fp32 .fp32 .real
      "q" "k" "g" "A" 16 2 1 8 2 4 2 2 2).toAlgKernel
    let g : Grid := ⟨[2, 2 * 2, 2]⟩
    let idxAct : GridIndex g := idx3_mk 0 2 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "A" 64 = witnessState.mem "A" 64 ∧
      F.mem "q" 0 = witnessState.mem "q" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "q" 16 } F₂ →
      ∀ r o, chunkGlaInterOwn "A" 8 4 2 2
        (idxAct.toPids 0) (idxAct.toPids 1) (idxAct.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idxAct
  have hs := chunkGlaFwd_inter_structural .fp32 .fp32 .fp32 .real
    "q" "k" "g" "A" 16 2 1 8 2 4 2 2 2 2 2 (by decide) (by decide) (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "A" 64 (fun idx hown => by have := hs.2 idx ("A", 64) hown; omega)
  · exact hs.1.frame F hL "q" 0 (fun idx hown => by have := (hs.2 idx ("q", 0) hown).1; exact absurd this (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "q" 16) F₁ F₂ hL₁ hL₂ idxAct (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [chunkGlaInterReadDom, fpOr, idxAct, idx3_mk_pid0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with (⟨_, _, dr, ck, hdr, _, hck, ho⟩ | ⟨_, hr, _⟩) | ⟨_, hr, _⟩
    · omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)

/-- **Row 6 concrete zero-binder witness (`chunk_gla_simple`):**
`1 × 2 × 2` grid (`T = 4, K = 2, V = 2, BT = BK = BV = 2, s_k_h = s_v_h = s_h_h = 8, s_k_t = s_v_t = s_h_t = 2`).
Perturbs head 1's query cell `("q", 8)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_chunk_gla_simple :
    let k := (ChunkGlaSimpleMinDotTile.originalKernel .real
      "q" "k" "v" "h" "g" "o" 8 2 8 2 8 2 1 4 2 2 2 2 2).toAlgKernel
    let g : Grid := ⟨[1, 2, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "o" 16 = witnessState.mem "o" 16 ∧
      F.mem "q" 0 = witnessState.mem "q" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "q" 8 } F₂ →
      ∀ r o, chunkGlaSimpleOwn "o" 8 2 4 2 2 2
        (idx0.toPids 0) (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idx0
  have hs := chunk_gla_simple_structural .real
    "q" "k" "v" "h" "g" "o" 8 2 8 2 8 2 1 4 2 2 2 2 2 1 2 2 (by decide) (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "o" 16 (fun idx hown => by have := hs.2 idx ("o", 16) hown; omega)
  · exact hs.1.frame F hL "q" 0 (fun idx hown => by have := (hs.2 idx ("q", 0) hown).1; exact absurd this (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "q" 8) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [chunkGlaSimpleRead, fpOr, idx0, idx3_mk_pid0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with (⟨_, ik, hik, r_, hr, _, j_, hj, hjk, ho⟩ | ⟨hr, _⟩) | (⟨hr, _⟩ | (⟨hr, _⟩ | ⟨hr, _⟩))
    · omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)

/-- **Row 7 concrete zero-binder witness (`chunk_retention`):**
`1 × 1 × 2` grid (`H = 2, T = 4, K = 2, V = 2, BT = BK = BV = 2, NT = 2, s_h_h = 8, s_h_t = 2`).
Perturbs head 1's key cell `("k", 8)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_chunk_retention :
    let k := (ChunkRetention.Whole001.Kernels.forwardHKernel "k" "v" "h" "h0" "ht"
      8 2 1 8 2 1 8 2 2 4 2 2 2 2 2 2 Bool.false Bool.false).toAlgKernel
    let g : Grid := ⟨[1, 1, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "h" 16 = witnessState.mem "h" 16 ∧
      F.mem "k" 0 = witnessState.mem "k" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "k" 8 } F₂ →
      ∀ r o, chunkRetFwdHOwn "h" "ht" 8 2 2 2 2 2 2 Bool.false
        (idx0.toPids 0) (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idx0
  have hs := chunkRetention_forwardH_structural "k" "v" "h" "h0" "ht"
    8 2 1 8 2 1 8 2 2 4 2 2 2 2 2 2 1 1 2 Bool.false Bool.false
    (by decide) (by decide) rfl (by decide) (fun h => absurd h (by decide)) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "h" 16 (fun idx hown => by
      rcases hs.2 idx ("h", 16) hown with ⟨_, hlt⟩ | ⟨hf, _, _⟩
      · omega
      · exact absurd hf (by decide))
  · exact hs.1.frame F hL "k" 0 (fun idx hown => by
      rcases hs.2 idx ("k", 0) hown with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> exact absurd hr (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "k" 8) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [chunkRetFwdHReadDom, fpOr, idx0, idx3_mk_pid0, idx3_mk_pid1, idx3_mk_pid2] at hR
    rcases hR with (⟨hf, _⟩ | ⟨_, it, hit, r_, dt, hr, hdt, hrK, ht, ho⟩) | ⟨hr, _⟩
    · exact absurd hf (by decide)
    · omega
    · exact absurd hr (by decide)

/-- **Row 8 concrete zero-binder witness (`chunk_retention_ops`):**
`1 × 1 × 2` grid (`H = 2, T = 4, K = 2, V = 2, BT = BK = BV = 2, NT = 2, s_h_h = 8, s_h_t = 2`).
Perturbs head 1's key cell `("k", 8)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_chunk_retention_ops :
    let k := (ChunkRetentionOps.Whole001.Source.forwardHKernel "k" "v" "h" "h0" "ht"
      8 2 1 8 2 1 8 2 2 4 2 2 2 2 2 2 Bool.false Bool.false).toAlgKernel
    let g : Grid := ⟨[1, 1, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "h" 16 = witnessState.mem "h" 16 ∧
      F.mem "k" 0 = witnessState.mem "k" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "k" 8 } F₂ →
      ∀ r o, chunkRetFwdHOwn "h" "ht" 8 2 2 2 2 2 2 Bool.false
        (idx0.toPids 0) (idx0.toPids 1) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) :=
  witness_chunk_retention

/-- **Row 9 concrete zero-binder witness (`diag_ssm_triton`):**
2-program 1D grid (`length = 2, batch_size = 2, dim = 2, BLOCK_SIZE = 2, G = 2`).
Perturbs program 1's state cell `("s", 2)` outside program `0`'s `readDom`. -/
theorem witness_diag_ssm_triton :
    let k := (DiagSsmTriton.forwardKernel .fp32 "s" "x" "lam" "y" 2 2 2 2).toAlgKernel
    let g : Grid := ⟨[2]⟩
    let idx0 : GridIndex g := idx1_zero (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g witnessState F) ∧
      F.mem "y" 8 = witnessState.mem "y" 8 ∧
      F.mem "x" 0 = witnessState.mem "x" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g witnessState F₁ →
      Kernel.GridLaunchedOrdinary k g { witnessState with mem := perturbAt "s" 2 } F₂ →
      ∀ r o, diagSsmFwdOwn "y" 2 2 2 2 (idx0.toPids 0) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro k g idx0
  have hs := diag_ssm_triton_forward_structural .fp32 "s" "x" "lam" "y" 2 2 2 2 2 (by decide) witnessState
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "y" 8 (fun idx hown => by have := hs.2 idx ("y", 8) hown; omega)
  · exact hs.1.frame F hL "x" 0 (fun idx hown => by have := (hs.2 idx ("x", 0) hown).1; exact absurd this (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "s" 2) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [diagSsmFwdRead, fpOr, idx0, idx1_zero_pid0] at hR
    rcases hR with (⟨_, j, hj, _, ho⟩ | ⟨hr, _⟩) | ⟨hr, _⟩
    · omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)

/-- **Row 10 concrete zero-binder witness (`fused_recurrent_delta`):**
`1 × 1 × 2` grid (`B = 1, H = 2, T = 4, K = 2, V = 2, BK = BV = 2, s_qk_h = s_vo_h = 8`) with
runtime scalar register `"scale"` bound to `1`.
Perturbs head 1's query cell `("q", 8)` outside program `(0, 0, 0)`'s `readDom`. -/
theorem witness_fused_recurrent_delta :
    let s0 : BlockState := witnessState.setReg "scale" .real [] (Tile.scalar 1)
    let k := (FusedRecurrentDelta.Runtime.forwardKernel "q" "k" "v" "beta" "o" "h0" "ht"
      8 8 1 2 4 2 2 2 2 Bool.false Bool.false Bool.false).toAlgKernel
    let g : Grid := ⟨[1, 1, 2]⟩
    let idx0 : GridIndex g := idx3_mk 0 0 0 (by decide) (by decide) (by decide)
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s0 F) ∧
      F.mem "o" 16 = s0.mem "o" 16 ∧
      F.mem "q" 0 = s0.mem "q" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s0 F₁ →
      Kernel.GridLaunchedOrdinary k g { s0 with mem := perturbAt "q" 8 } F₂ →
      ∀ r o, fusedRecDeltaFwdOwn "v" "o" "ht" 8 4 2 2 2 2 Bool.false
        (idx0.toPids 0) (idx0.toPids 2) (r, o) →
      F₂.mem r o = F₁.mem r o) := by
  intro s0 k g idx0
  have hs := fusedRecurrentDelta_forward_structural "q" "k" "v" "beta" "o" "h0" "ht"
    8 8 1 2 4 2 2 2 2 1 2 Bool.false Bool.false Bool.false
    (by decide) (by decide) (fun h => absurd h (by decide)) (fun h => absurd h (by decide))
    s0 (by simp [s0])
  obtain ⟨F, ⟨hL⟩⟩ := hs.1.launch_exists
  refine ⟨⟨F, ⟨hL⟩, ?_, ?_⟩, ?_⟩
  · exact hs.1.frame F hL "o" 16 (fun idx hown => by
      rcases hs.2 idx ("o", 16) hown with ⟨hr, _⟩ | ⟨_, hlt⟩ | ⟨hf, _, _⟩
      · exact absurd hr (by decide)
      · omega
      · exact absurd hf (by decide))
  · exact hs.1.frame F hL "q" 0 (fun idx hown => by
      rcases hs.2 idx ("q", 0) hown with ⟨hr, _⟩ | ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> exact absurd hr (by decide))
  · intro F₁ F₂ hL₁ hL₂ r o hown
    refine hs.1.read_locality (perturbAt "q" 8) F₁ F₂ hL₁ hL₂ idx0 (fun r' o' hR => ?_) r o hown
    have hmem : s0.mem r' o' = witnessState.mem r' o' := rfl
    rw [hmem]
    apply perturbAt_eq_of_ne
    rintro ⟨rfl, rfl⟩
    simp only [fusedRecDeltaFwdReadDom, fpOr, idx0, idx3_mk_pid0, idx3_mk_pid2] at hR
    rcases hR with ((⟨_, t, dk_, ht, hdk, _, ho⟩ | ⟨hr, _⟩) | (⟨hr, _⟩ | ⟨hr, _⟩)) | ⟨hf, _⟩
    · omega
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hr (by decide)
    · exact absurd hf (by decide)

end ConcreteWitnesses

/-! ## Section 12: Axiom and Trust-Assumption Audits -/
#axiomsClean GridStructural.ofProgram
#axiomsClean diag_ssm_triton_forward_toAlgorithm_ok
#axiomsClean diag_ssm_triton_backward_toAlgorithm_ok
#axiomsClean diag_ssm_triton_complexForward_toAlgorithm_ok
#axiomsClean diag_ssm_triton_complexBackward_toAlgorithm_ok
#axiomsClean diag_ssm_triton_forward_foot_inBounds
#axiomsClean diag_ssm_triton_forward_structural
#axiomsClean diag_ssm_triton_backward_foot_inBounds
#axiomsClean diag_ssm_triton_backward_structural
#axiomsClean diag_ssm_triton_complexForward_foot_inBounds
#axiomsClean diag_ssm_triton_complexForward_structural
#axiomsClean diag_ssm_triton_complexBackward_foot_inBounds
#axiomsClean diag_ssm_triton_complexBackward_structural
#axiomsClean chunk_delta_fwd_toAlgorithm_ok
#axiomsClean chunk_delta_fwd_foot_inBounds
#axiomsClean chunk_delta_fwd_structural
#axiomsClean chunk_gla_simple_toAlgorithm_ok
#axiomsClean chunk_gla_simple_foot_inBounds
#axiomsClean chunk_gla_simple_structural
#axiomsClean chunk_gate_recurrence_forward_toAlgorithm
#axiomsClean chunk_gate_recurrence_backward_toAlgorithm
#axiomsClean chunk_gate_recurrence_forward_foot_inBounds
#axiomsClean chunk_gate_recurrence_forward_structural
#axiomsClean chunk_gate_recurrence_backward_foot_inBounds
#axiomsClean chunk_gate_recurrence_backward_structural
#axiomsClean bmmChunkFwd_original_toAlgorithm
#axiomsClean bmmChunkFwd_original_foot_inBounds
#axiomsClean bmmChunkFwd_original_structural
#axiomsClean bmmChunkFwd_clearUpper_toAlgorithm
#axiomsClean bmmChunkFwd_clearUpper_foot_inBounds
#axiomsClean bmmChunkFwd_clearUpper_structural
#axiomsClean chunkBwdDqkg_original_toAlgorithm
#axiomsClean chunkBwdDqkg_original_foot_inBounds
#axiomsClean chunkBwdDqkg_original_structural
#axiomsClean chunkGlaFwd_inter_toAlgorithm
#axiomsClean chunkGlaFwd_inter_foot_inBounds
#axiomsClean chunkGlaFwd_inter_structural
#axiomsClean chunkGlaFwd_intra_toAlgorithm
#axiomsClean chunkGlaFwd_intra_foot_inBounds
#axiomsClean chunkGlaFwd_intra_structural
#axiomsClean chunkGlaFwd_split_toAlgorithm
#axiomsClean chunkGlaFwd_split_foot_inBounds
#axiomsClean chunkGlaFwd_split_structural
#axiomsClean chunkGlaFwd_merge_toAlgorithm
#axiomsClean chunkGlaFwd_merge_foot_inBounds
#axiomsClean chunkGlaFwd_merge_structural
#axiomsClean chunkGlaFwd_output_toAlgorithm
#axiomsClean chunkGlaFwd_output_foot_inBounds
#axiomsClean chunkGlaFwd_output_structural
#axiomsClean chunkRetention_forwardH_toAlgorithm
#axiomsClean chunkRetention_forwardH_foot_inBounds
#axiomsClean chunkRetention_forwardH_structural
#axiomsClean chunkRetention_forwardO_toAlgorithm
#axiomsClean chunkRetention_forwardO_foot_inBounds
#axiomsClean chunkRetention_forwardO_structural
#axiomsClean chunkRetention_backwardQKV_toAlgorithm
#axiomsClean chunkRetention_backwardQKV_foot_inBounds
#axiomsClean chunkRetention_backwardQKV_structural
#axiomsClean chunkRetention_backwardH_toAlgorithm
#axiomsClean chunkRetention_backwardH_foot_inBounds
#axiomsClean chunkRetention_backwardH_structural
#axiomsClean chunkRetentionOps_forwardH_toAlgorithm
#axiomsClean chunkRetentionOps_forwardH_foot_inBounds
#axiomsClean chunkRetentionOps_forwardH_structural
#axiomsClean chunkRetentionOps_forwardO_toAlgorithm
#axiomsClean chunkRetentionOps_forwardO_foot_inBounds
#axiomsClean chunkRetentionOps_forwardO_structural
#axiomsClean chunkRetentionOps_backwardQKV_toAlgorithm
#axiomsClean chunkRetentionOps_backwardQKV_foot_inBounds
#axiomsClean chunkRetentionOps_backwardQKV_structural
#axiomsClean chunkRetentionOps_backwardH_toAlgorithm
#axiomsClean chunkRetentionOps_backwardH_foot_inBounds
#axiomsClean chunkRetentionOps_backwardH_structural
#axiomsClean fusedRecurrentDelta_forward_toAlgorithm
#axiomsClean fusedRecurrentDelta_forward_foot_inBounds
#axiomsClean fusedRecurrentDelta_forward_structural
#axiomsClean fusedRecurrentDelta_backward_toAlgorithm
#axiomsClean fusedRecurrentDelta_backward_foot_inBounds
#axiomsClean fusedRecurrentDelta_backward_structural
#axiomsClean witness_bmm_chunk_fwd
#axiomsClean witness_chunk_bwd_dqkg
#axiomsClean witness_chunk_delta_fwd
#axiomsClean witness_chunk_gate_recurrence
#axiomsClean witness_chunk_gla_fwd
#axiomsClean witness_chunk_gla_simple
#axiomsClean witness_chunk_retention
#axiomsClean witness_chunk_retention_ops
#axiomsClean witness_diag_ssm_triton
#axiomsClean witness_fused_recurrent_delta

/--
info: Trust assumptions used by GridStructural.ofProgram:
  none
-/
#guard_msgs in #print_trust_assumptions GridStructural.ofProgram

/--
info: Trust assumptions used by diag_ssm_triton_forward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_forward_toAlgorithm_ok

/--
info: Trust assumptions used by diag_ssm_triton_backward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_backward_toAlgorithm_ok

/--
info: Trust assumptions used by diag_ssm_triton_complexForward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_complexForward_toAlgorithm_ok

/--
info: Trust assumptions used by diag_ssm_triton_complexBackward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_complexBackward_toAlgorithm_ok

/--
info: Trust assumptions used by diag_ssm_triton_forward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_forward_foot_inBounds

/--
info: Trust assumptions used by diag_ssm_triton_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_forward_structural

/--
info: Trust assumptions used by diag_ssm_triton_backward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_backward_foot_inBounds

/--
info: Trust assumptions used by diag_ssm_triton_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_backward_structural

/--
info: Trust assumptions used by diag_ssm_triton_complexForward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_complexForward_foot_inBounds

/--
info: Trust assumptions used by diag_ssm_triton_complexForward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_complexForward_structural

/--
info: Trust assumptions used by diag_ssm_triton_complexBackward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_complexBackward_foot_inBounds

/--
info: Trust assumptions used by diag_ssm_triton_complexBackward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions diag_ssm_triton_complexBackward_structural

/--
info: Trust assumptions used by chunk_delta_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_delta_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by chunk_delta_fwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_delta_fwd_foot_inBounds

/--
info: Trust assumptions used by chunk_delta_fwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_delta_fwd_structural

/--
info: Trust assumptions used by chunk_gla_simple_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gla_simple_toAlgorithm_ok

/--
info: Trust assumptions used by chunk_gla_simple_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gla_simple_foot_inBounds

/--
info: Trust assumptions used by chunk_gla_simple_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gla_simple_structural

/--
info: Trust assumptions used by chunk_gate_recurrence_forward_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gate_recurrence_forward_toAlgorithm

/--
info: Trust assumptions used by chunk_gate_recurrence_backward_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gate_recurrence_backward_toAlgorithm

/--
info: Trust assumptions used by chunk_gate_recurrence_forward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gate_recurrence_forward_foot_inBounds

/--
info: Trust assumptions used by chunk_gate_recurrence_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gate_recurrence_forward_structural

/--
info: Trust assumptions used by chunk_gate_recurrence_backward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gate_recurrence_backward_foot_inBounds

/--
info: Trust assumptions used by chunk_gate_recurrence_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_gate_recurrence_backward_structural

/--
info: Trust assumptions used by bmmChunkFwd_original_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions bmmChunkFwd_original_toAlgorithm

/--
info: Trust assumptions used by bmmChunkFwd_original_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions bmmChunkFwd_original_foot_inBounds

/--
info: Trust assumptions used by bmmChunkFwd_original_structural:
  none
-/
#guard_msgs in #print_trust_assumptions bmmChunkFwd_original_structural

/--
info: Trust assumptions used by bmmChunkFwd_clearUpper_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions bmmChunkFwd_clearUpper_toAlgorithm

/--
info: Trust assumptions used by bmmChunkFwd_clearUpper_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions bmmChunkFwd_clearUpper_foot_inBounds

/--
info: Trust assumptions used by bmmChunkFwd_clearUpper_structural:
  none
-/
#guard_msgs in #print_trust_assumptions bmmChunkFwd_clearUpper_structural

/--
info: Trust assumptions used by chunkBwdDqkg_original_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkBwdDqkg_original_toAlgorithm

/--
info: Trust assumptions used by chunkBwdDqkg_original_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkBwdDqkg_original_foot_inBounds

/--
info: Trust assumptions used by chunkBwdDqkg_original_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkBwdDqkg_original_structural

/--
info: Trust assumptions used by chunkGlaFwd_inter_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_inter_toAlgorithm

/--
info: Trust assumptions used by chunkGlaFwd_inter_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_inter_foot_inBounds

/--
info: Trust assumptions used by chunkGlaFwd_inter_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_inter_structural

/--
info: Trust assumptions used by chunkGlaFwd_intra_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_intra_toAlgorithm

/--
info: Trust assumptions used by chunkGlaFwd_intra_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_intra_foot_inBounds

/--
info: Trust assumptions used by chunkGlaFwd_intra_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_intra_structural

/--
info: Trust assumptions used by chunkGlaFwd_split_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_split_toAlgorithm

/--
info: Trust assumptions used by chunkGlaFwd_split_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_split_foot_inBounds

/--
info: Trust assumptions used by chunkGlaFwd_split_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_split_structural

/--
info: Trust assumptions used by chunkGlaFwd_merge_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_merge_toAlgorithm

/--
info: Trust assumptions used by chunkGlaFwd_merge_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_merge_foot_inBounds

/--
info: Trust assumptions used by chunkGlaFwd_merge_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_merge_structural

/--
info: Trust assumptions used by chunkGlaFwd_output_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_output_toAlgorithm

/--
info: Trust assumptions used by chunkGlaFwd_output_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_output_foot_inBounds

/--
info: Trust assumptions used by chunkGlaFwd_output_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkGlaFwd_output_structural

/--
info: Trust assumptions used by chunkRetention_forwardH_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_forwardH_toAlgorithm

/--
info: Trust assumptions used by chunkRetention_forwardH_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_forwardH_foot_inBounds

/--
info: Trust assumptions used by chunkRetention_forwardH_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_forwardH_structural

/--
info: Trust assumptions used by chunkRetention_forwardO_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_forwardO_toAlgorithm

/--
info: Trust assumptions used by chunkRetention_forwardO_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_forwardO_foot_inBounds

/--
info: Trust assumptions used by chunkRetention_forwardO_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_forwardO_structural

/--
info: Trust assumptions used by chunkRetention_backwardQKV_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_backwardQKV_toAlgorithm

/--
info: Trust assumptions used by chunkRetention_backwardQKV_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_backwardQKV_foot_inBounds

/--
info: Trust assumptions used by chunkRetention_backwardQKV_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_backwardQKV_structural

/--
info: Trust assumptions used by chunkRetention_backwardH_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_backwardH_toAlgorithm

/--
info: Trust assumptions used by chunkRetention_backwardH_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_backwardH_foot_inBounds

/--
info: Trust assumptions used by chunkRetention_backwardH_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetention_backwardH_structural

/--
info: Trust assumptions used by chunkRetentionOps_forwardH_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_forwardH_toAlgorithm

/--
info: Trust assumptions used by chunkRetentionOps_forwardH_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_forwardH_foot_inBounds

/--
info: Trust assumptions used by chunkRetentionOps_forwardH_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_forwardH_structural

/--
info: Trust assumptions used by chunkRetentionOps_forwardO_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_forwardO_toAlgorithm

/--
info: Trust assumptions used by chunkRetentionOps_forwardO_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_forwardO_foot_inBounds

/--
info: Trust assumptions used by chunkRetentionOps_forwardO_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_forwardO_structural

/--
info: Trust assumptions used by chunkRetentionOps_backwardQKV_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_backwardQKV_toAlgorithm

/--
info: Trust assumptions used by chunkRetentionOps_backwardQKV_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_backwardQKV_foot_inBounds

/--
info: Trust assumptions used by chunkRetentionOps_backwardQKV_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_backwardQKV_structural

/--
info: Trust assumptions used by chunkRetentionOps_backwardH_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_backwardH_toAlgorithm

/--
info: Trust assumptions used by chunkRetentionOps_backwardH_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_backwardH_foot_inBounds

/--
info: Trust assumptions used by chunkRetentionOps_backwardH_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunkRetentionOps_backwardH_structural

/--
info: Trust assumptions used by fusedRecurrentDelta_forward_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions fusedRecurrentDelta_forward_toAlgorithm

/--
info: Trust assumptions used by fusedRecurrentDelta_forward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fusedRecurrentDelta_forward_foot_inBounds

/--
info: Trust assumptions used by fusedRecurrentDelta_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fusedRecurrentDelta_forward_structural

/--
info: Trust assumptions used by fusedRecurrentDelta_backward_toAlgorithm:
  none
-/
#guard_msgs in #print_trust_assumptions fusedRecurrentDelta_backward_toAlgorithm

/--
info: Trust assumptions used by fusedRecurrentDelta_backward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fusedRecurrentDelta_backward_foot_inBounds

/--
info: Trust assumptions used by fusedRecurrentDelta_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fusedRecurrentDelta_backward_structural

/--
info: Trust assumptions used by witness_bmm_chunk_fwd:
  none
-/
#guard_msgs in #print_trust_assumptions witness_bmm_chunk_fwd

/--
info: Trust assumptions used by witness_chunk_bwd_dqkg:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_bwd_dqkg

/--
info: Trust assumptions used by witness_chunk_delta_fwd:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_delta_fwd

/--
info: Trust assumptions used by witness_chunk_gate_recurrence:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_gate_recurrence

/--
info: Trust assumptions used by witness_chunk_gla_fwd:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_gla_fwd

/--
info: Trust assumptions used by witness_chunk_gla_simple:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_gla_simple

/--
info: Trust assumptions used by witness_chunk_retention:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_retention

/--
info: Trust assumptions used by witness_chunk_retention_ops:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_retention_ops

/--
info: Trust assumptions used by witness_diag_ssm_triton:
  none
-/
#guard_msgs in #print_trust_assumptions witness_diag_ssm_triton

/--
info: Trust assumptions used by witness_fused_recurrent_delta:
  none
-/
#guard_msgs in #print_trust_assumptions witness_fused_recurrent_delta


end
end VeriTile.Bench.Equiv.Examples.StructuralRecurrent1
