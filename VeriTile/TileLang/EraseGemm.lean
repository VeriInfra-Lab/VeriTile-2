import VeriTile.TileLang.Erase
import VeriTile.TileLang.MultiVersionPipeline
import VeriTile.TileLang.Parallel
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.TileOps
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce

/-! Unsigned (#102, A5.8 GEMM acceptance): pipelined GEMM equals serial GEMM for every
`num_stages : Nat`, plus real A5 GEMM negative examples where a `stage` list reorders a dependent
pair and fails the commutation obligation.

All definitions and theorems in this module are unsigned and sit beside the frozen A5.8 R2/R3 rows
in `VeriTile.TileLang.Erase` (which are untouched).

Two layers connect the quoted TileLang GEMM to its A5 `DistState` execution:
1. **Quoted-source erasure (`LoopForm.erasePipelining`, Q1):** `quotedGemmPipelined` quotes the
   pinned `examples/gemm/example_gemm.py` (root 8) pattern with `num_stages` as an outer
   parameter; `quotedGemmSerial` is the identical kernel with `T.Serial`. For every
   `num_stages block_M block_N block_K : Nat`, both bind cleanly and pass admission, erasing the
   pipelined loop with `LoopForm.erasePipelining` yields the exact `LoopForm` list of the serial
   GEMM (`quotedGemm_erasePipelining_eq_serial`), and the loop body elaborates via
   `Statement.tileOp` to the three contract calls `[T.copy, T.copy, T.gemm]`
   (`quotedGemm_body_tileOps`).
2. **A5 `DistState` contract execution for every `numStages : Nat`:** a tiled GEMM kernel
   (`T.clear(C_local)` → K-loop of `[T.copy(A_tile, A_shared), T.copy(B_tile, B_shared),
   T.gemm(A_shared, B_shared, C_local)]` over `numTiles` tiles → `T.copy(C_local, C_tile)`)
   executed through the real A5 contracts (`clearContract`, `copyContract`, `gemmContract`).
   * For every `numStages : Nat`, `gemmScheduleChecked numTiles numStages` is accepted by the
     Q5c (i′) source-narrowed checker `Erase.pipelineStepsChecked` with `order = [0, 1, 2]` and
     `stage = if numStages ≤ 1 then [0, 0, 0] else [0, 0, numStages - 1]`.
   * With `numStages` shared-buffer versions (`A_shared`, `B_shared` indexed by
     `if numStages ≤ 1 then 0 else i % numStages`), every reversed pair `(copy i₁, gemm i₂)`
     satisfies `i₁ % numStages ≠ i₂ % numStages`, so their footprints are disjoint and they
     commute on `Option DistState` via signed `Parallel.commute` (`gemmLoop_obligation`).
   * Applying signed `Erase.pipelineSteps_eq_serial` (through `Erase.pipelineStepsChecked_eq_serial`)
     gives exact `Option DistState` equality between the pipelined loop and the multi-version
     serial loop (`pipelinedGemmLoop_eq_mvSerial`).
   * Because every iteration overwrites `A_shared` and `B_shared` from global tiles before
     `T.gemm` reads them, the multi-version serial loop agrees with the unpipelined single-buffer
     serial loop on every cell outside the CTA's scratch shared memory (`AgreesOutsideShared`),
     yielding `pipelinedGemmKernel_eq_serialGemmKernel`: for every `numStages numTiles : Nat`,
     every rounding model `R`, and every initial `DistState σ`, the pipelined GEMM kernel succeeds
     iff the serial GEMM kernel succeeds and leaves every non-shared cell (including `C_local`
     and global `C`) identical.
3. **Negative examples on the A5 GEMM body:**
   * `stage = [1, 1, 0]` reorders the dependent `(T.copy A_shared, T.gemm)` pair within every
     iteration and fails the commutation obligation for EVERY `numStages : Nat` (even with
     multi-version shared buffers), changing `C_local` concretely on `DistState`.
   * Single-buffer (`numStages = 1`) `stage = [0, 0, 1]` reorders `(T.copy A_shared (i=1),
     T.gemm (i=0))` and fails the commutation obligation on `DistState`. -/
namespace VeriTile.TileLang.EraseGemm

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr
open VeriTile.Triton (MemCell TileDType RoundingModel RegionName)

/-! ### Part 1: Lifting A5 contracts to `Erase` steps via signed `Parallel.commute` -/

/-- Unsigned (#102). Run a contract step on `Option DistState` (`none` propagates failure). -/
def runContractOpt (k : Contract) (s : Option DistState) : Option DistState :=
  s.bind k.run

/-- Unsigned (#102). Every `Contract.update` keeps local state (`numRanks` and `context`)
unchanged (`Parallel.KeepsLocal`). -/
theorem update_keepsLocal {ι : Type} (agent : Agent) (pre : Prop) [Decidable pre]
    (reads : Set Addr) (js : List ι) (dst : ι → Addr) (val : DistState → ι → MemCell) :
    Parallel.KeepsLocal (Contract.update agent pre reads js dst val).segment := by
  intro σ σ' h
  obtain ⟨-, rfl⟩ := (Contract.run_eq_some_iff _).1 h
  rfl

/-- Unsigned (#102). Every `writeContract` keeps local state unchanged (`Parallel.KeepsLocal`). -/
theorem writeContract_keepsLocal (agent : Agent) (ok : Prop) [Decidable ok]
    (R W : Set Addr) (g : (Addr → MemCell) → Addr → MemCell) :
    Parallel.KeepsLocal (writeContract agent ok R W g).segment := by
  intro σ σ' h
  obtain ⟨-, rfl⟩ := (Contract.run_eq_some_iff _).1 h
  rfl

/-- Unsigned (#102). `copyContract` keeps local state unchanged. -/
theorem copyContract_keepsLocal (R : RoundingModel) (agent : Agent) (src dst : Region) :
    Parallel.KeepsLocal (copyContract R agent src dst).segment :=
  update_keepsLocal _ _ _ _ _ _

/-- Unsigned (#102). `gemmContract` keeps local state unchanged. -/
theorem gemmContract_keepsLocal (support : GemmSupport) (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) :
    Parallel.KeepsLocal
      (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).segment :=
  update_keepsLocal _ _ _ _ _ _

/-- Unsigned (#102). Two sound local-preserving contracts with mutually disjoint footprints
commute on `Option DistState`, via signed `Parallel.commute`. -/
theorem contract_commutes_of_disjoint {k₁ k₂ : Contract}
    (hs₁ : k₁.Sound) (hs₂ : k₂.Sound)
    (hl₁ : Parallel.KeepsLocal k₁.segment) (hl₂ : Parallel.KeepsLocal k₂.segment)
    (h₁₂ : ∀ σ, Disjoint (k₁.writes σ) (k₂.reads σ ∪ k₂.writes σ))
    (h₂₁ : ∀ σ, Disjoint (k₂.writes σ) (k₁.reads σ ∪ k₁.writes σ)) :
    ∀ s : Option DistState, runContractOpt k₁ (runContractOpt k₂ s) =
      runContractOpt k₂ (runContractOpt k₁ s)
  | none => rfl
  | some σ => by
    change (k₂.run σ).bind k₁.run = (k₁.run σ).bind k₂.run
    exact (Parallel.commute hs₁ hs₂ (h₁₂ σ) (h₂₁ σ) (Or.inr ⟨hl₁, hl₂⟩)).symm

/-- Every cell of a region carries its base's region name. -/
theorem region_of_mem_cells {r : Region} {p : Addr} (hp : p ∈ r.cells) :
    p.region = r.base.region := by
  obtain ⟨_, _, h, rfl⟩ := hp
  exact (Region.select_base h).2.1

/-- Two regions in different spaces or with different region names have disjoint cell sets. -/
theorem disjoint_cells_of_space_or_region {r₁ r₂ : Region}
    (h : r₁.base.space ≠ r₂.base.space ∨ r₁.base.region ≠ r₂.base.region) :
    Disjoint r₁.cells r₂.cells := by
  rw [Set.disjoint_left]
  intro p hp₁ hp₂
  rcases h with hs | hr
  · exact hs ((Region.space_of_mem_cells hp₁).symm.trans (Region.space_of_mem_cells hp₂))
  · exact hr ((region_of_mem_cells hp₁).symm.trans (region_of_mem_cells hp₂))

/-! ### Part 2: Tiled A5 GEMM configuration and `numStages`-versioned shared buffers -/

/-- Unsigned (#102). Unary tag distinguishing shared-buffer versions (`""`, `"'"`, `"''"`, …).
Slot `0` has tag `""`, keeping the unversioned buffer names `"A_shared"` and `"B_shared"`. -/
def versionTag : Nat → String
  | 0 => ""
  | n + 1 => versionTag n ++ "'"

private theorem versionTag_length (n : Nat) : (versionTag n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [versionTag, String.length_append, ih]
    rfl

private theorem versionTag_inj {m n : Nat} (h : versionTag m = versionTag n) : m = n := by
  have hl := congrArg String.length h
  simpa [versionTag_length] using hl

/-- Unsigned (#102). Shared-buffer version name for `A_shared` at slot `v`. -/
def sharedAName (v : Nat) : RegionName := ⟨"A_shared" ++ versionTag v⟩

/-- Unsigned (#102). Shared-buffer version name for `B_shared` at slot `v`. -/
def sharedBName (v : Nat) : RegionName := ⟨"B_shared" ++ versionTag v⟩

theorem sharedAName_inj {v₁ v₂ : Nat} (h : sharedAName v₁ = sharedAName v₂) : v₁ = v₂ := by
  have hs : "A_shared" ++ versionTag v₁ = "A_shared" ++ versionTag v₂ :=
    congrArg VeriTile.Triton.Region.name h
  have hl := congrArg String.length hs
  simp only [String.length_append, versionTag_length] at hl
  omega

theorem sharedBName_inj {v₁ v₂ : Nat} (h : sharedBName v₁ = sharedBName v₂) : v₁ = v₂ := by
  have hs : "B_shared" ++ versionTag v₁ = "B_shared" ++ versionTag v₂ :=
    congrArg VeriTile.Triton.Region.name h
  have hl := congrArg String.length hs
  simp only [String.length_append, versionTag_length] at hl
  omega

theorem sharedAName_ne_sharedBName (v₁ v₂ : Nat) : sharedAName v₁ ≠ sharedBName v₂ := by
  intro h
  have hs : "A_shared" ++ versionTag v₁ = "B_shared" ++ versionTag v₂ :=
    congrArg VeriTile.Triton.Region.name h
  have h1 : ("A_shared" ++ versionTag v₁).toList.head? =
      ("B_shared" ++ versionTag v₂).toList.head? := congrArg (fun s => s.toList.head?) hs
  simp [String.toList_append] at h1

/-- Unsigned (#102). Support-predicate invariance under renaming shared-buffer versions
(keeping space, axes, offset, and dtype identical). Holds trivially for `supportConservative`. -/
def SupportVersionInvariant (support : GemmSupport) : Prop :=
  ∀ (A B C : Region) (nA nB : RegionName) (transA transB : Bool),
    support { A with base := { A.base with region := nA } }
      { B with base := { B.base with region := nB } } C transA transB =
      support A B C transA transB

theorem supportConservative_versionInvariant : SupportVersionInvariant supportConservative := by
  intro A B C nA nB transA transB
  rfl

/-- Unsigned (#102). Configuration of a tiled A5 GEMM kernel for one CTA (`T.clear(C_local)`,
K-loop of `T.copy(tileA k, A_shared)`, `T.copy(tileB k, B_shared)`, `T.gemm(A_shared, B_shared,
C_local)`, followed by epilogue `T.copy(C_local, tileC)`). -/
structure GemmTileConfig where
  cta : Cta
  blockM : Nat
  blockN : Nat
  blockK : Nat
  inputDType : TileDType := .fp16
  accumDType : TileDType := .fp32
  transA : Bool := false
  transB : Bool := false
  tileA : Nat → Region
  tileB : Nat → Region
  accumName : RegionName := ⟨"C_local"⟩
  tileC : Region
  tileA_global : ∀ k, (tileA k).base.space = .global cta.rank
  tileB_global : ∀ k, (tileB k).base.space = .global cta.rank
  tileC_global : tileC.base.space = .global cta.rank

namespace GemmTileConfig

/-- Unsigned (#102). Version slot `if numStages ≤ 1 then 0 else i % numStages` for iteration `i`. -/
def slot (numStages i : Nat) : Nat :=
  if numStages ≤ 1 then 0 else i % numStages

/-- Unsigned (#102). Shared-memory buffer `A_shared` at version slot `v`. -/
def sharedA (cfg : GemmTileConfig) (v : Nat) : Region :=
  let shape := if cfg.transA then [cfg.blockK, cfg.blockM] else [cfg.blockM, cfg.blockK]
  { base := ⟨.shared cfg.cta, sharedAName v, 0⟩
    axes := denseAxes shape
    dtype := cfg.inputDType }

/-- Unsigned (#102). Shared-memory buffer `B_shared` at version slot `v`. -/
def sharedB (cfg : GemmTileConfig) (v : Nat) : Region :=
  let shape := if cfg.transB then [cfg.blockN, cfg.blockK] else [cfg.blockK, cfg.blockN]
  { base := ⟨.shared cfg.cta, sharedBName v, 0⟩
    axes := denseAxes shape
    dtype := cfg.inputDType }

/-- Unsigned (#102). Fragment accumulator `C_local` of CTA `cfg.cta`. -/
def accumC (cfg : GemmTileConfig) : Region :=
  { base := ⟨.fragment cfg.cta, cfg.accumName, 0⟩
    axes := denseAxes [cfg.blockM, cfg.blockN]
    dtype := cfg.accumDType }

/-- Unsigned (#102). Canonical `order` list `[0, 1, 2]` for the 3-statement GEMM loop body
(`copy A`, `copy B`, `gemm`). -/
def gemmOrder : List Nat := [0, 1, 2]

/-- Unsigned (#102). Pipeline `stage` list for depth `numStages`: `[0, 0, 0]` when
`numStages ≤ 1` (no overlap), and `[0, 0, numStages - 1]` when `numStages ≥ 2` (loads in stage 0,
GEMM in stage `numStages - 1`). -/
def gemmStage (numStages : Nat) : List Nat :=
  if numStages ≤ 1 then [0, 0, 0] else [0, 0, numStages - 1]

/-- Unsigned (#102 Q5c (i′)). For every `numStages : Nat`, `(gemmOrder, gemmStage numStages)`
is source-accepted (`ValidStageOrder 3`). -/
theorem gemmStageOrder_valid (numStages : Nat) :
    ValidStageOrder 3 gemmOrder (gemmStage numStages) := by
  unfold gemmOrder gemmStage
  split
  · exact ⟨by decide, rfl⟩
  · exact ⟨by decide, rfl⟩

/-- Unsigned (#102 Q5c (i′)). Checked pipeline schedule for `numTiles` K-iterations at depth
`numStages`. Always returns `some (pipelineSteps numTiles 3 gemmOrder (gemmStage numStages))`. -/
def scheduleChecked (numTiles numStages : Nat) : Option (List (Nat × Nat)) :=
  pipelineStepsChecked numTiles 3 gemmOrder (gemmStage numStages)

theorem scheduleChecked_eq_some (numTiles numStages : Nat) :
    scheduleChecked numTiles numStages =
      some (pipelineSteps numTiles 3 gemmOrder (gemmStage numStages)) := by
  rw [scheduleChecked, pipelineStepsChecked_eq_some_iff]
  exact ⟨gemmStageOrder_valid numStages, rfl⟩

/-- Unsigned (#102). Contract for step `(i, j)` of the `numStages`-versioned GEMM loop body:
* `j = 0`: `T.copy(tileA i, sharedA (slot numStages i))`
* `j = 1`: `T.copy(tileB i, sharedB (slot numStages i))`
* `j ≥ 2`: `T.gemm(sharedA (slot numStages i), sharedB (slot numStages i), accumC)` -/
noncomputable def loopContract (cfg : GemmTileConfig) (R : RoundingModel) (support : GemmSupport)
    (numStages : Nat) : Nat × Nat → Contract
  | (i, 0) => copyContract R (.cta cfg.cta) (cfg.tileA i) (cfg.sharedA (slot numStages i))
  | (i, 1) => copyContract R (.cta cfg.cta) (cfg.tileB i) (cfg.sharedB (slot numStages i))
  | (i, _) =>
    let sA := cfg.sharedA (slot numStages i)
    let sB := cfg.sharedB (slot numStages i)
    gemmContract support (.cta cfg.cta) sA sB cfg.accumC
      sA.extents sB.extents cfg.accumC.extents cfg.transA cfg.transB false

/-- Unsigned (#102). Step function on `Option DistState` for the `numStages`-versioned GEMM loop. -/
noncomputable def loopStep (cfg : GemmTileConfig) (R : RoundingModel) (support : GemmSupport)
    (numStages : Nat) (step : Nat × Nat) : Option DistState → Option DistState :=
  runContractOpt (cfg.loopContract R support numStages step)

/-- Unsigned (#102). Run the `numStages`-pipelined GEMM K-loop via `scheduleChecked` (falling back
to `none` if the schedule check ever failed, which `scheduleChecked_eq_some` rules out). -/
noncomputable def runPipelinedLoop (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numTiles numStages : Nat) (s : Option DistState) : Option DistState :=
  match scheduleChecked numTiles numStages with
  | none => none
  | some sched => runSteps (cfg.loopStep R support numStages) sched s

/-- Unsigned (#102). Run the single-buffer serial GEMM K-loop (`numStages = 0`, `serialSteps`). -/
noncomputable def runSerialLoop (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numTiles : Nat) (s : Option DistState) : Option DistState :=
  runSteps (cfg.loopStep R support 0) (serialSteps numTiles 3) s

/-- Unsigned (#102). Full `numStages`-pipelined GEMM kernel: `T.clear(C_local)` →
`runPipelinedLoop` → epilogue `T.copy(C_local, tileC)`. -/
noncomputable def runPipelinedKernel (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numTiles numStages : Nat) (σ : DistState) : Option DistState :=
  let s₁ := (clearContract (.cta cfg.cta) cfg.accumC).run σ
  let s₂ := cfg.runPipelinedLoop R support numTiles numStages s₁
  runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) s₂

/-- Unsigned (#102). Full single-buffer serial GEMM kernel: `T.clear(C_local)` →
`runSerialLoop` → epilogue `T.copy(C_local, tileC)`. -/
noncomputable def runSerialKernel (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numTiles : Nat) (σ : DistState) : Option DistState :=
  let s₁ := (clearContract (.cta cfg.cta) cfg.accumC).run σ
  let s₂ := cfg.runSerialLoop R support numTiles s₁
  runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) s₂

/-! ### Part 3: Discharging the A5.8 commutation obligation for every `numStages : Nat` -/

private theorem loopContract_sound (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numStages : Nat) (step : Nat × Nat) :
    (cfg.loopContract R support numStages step).Sound := by
  rcases step with ⟨i, j⟩
  cases j with
  | zero => exact copyContract_sound R (.cta cfg.cta) _ _
  | succ j' =>
    cases j' with
    | zero => exact copyContract_sound R (.cta cfg.cta) _ _
    | succ _ => exact gemmContract_sound support (.cta cfg.cta) _ _ _ _ _ _ _ _ _

private theorem loopContract_keepsLocal (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numStages : Nat) (step : Nat × Nat) :
    Parallel.KeepsLocal (cfg.loopContract R support numStages step).segment := by
  rcases step with ⟨i, j⟩
  cases j with
  | zero => exact copyContract_keepsLocal R (.cta cfg.cta) _ _
  | succ j' =>
    cases j' with
    | zero => exact copyContract_keepsLocal R (.cta cfg.cta) _ _
    | succ _ => exact gemmContract_keepsLocal support (.cta cfg.cta) _ _ _ _ _ _ _ _ _

private theorem copyA_commutes_gemm (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numStages i₁ i₂ : Nat)
    (hslot : slot numStages i₁ ≠ slot numStages i₂) :
    Commutes (cfg.loopStep R support numStages) (i₁, 0) (i₂, 2) := by
  intro s
  apply contract_commutes_of_disjoint
    (cfg.loopContract_sound R support numStages (i₁, 0))
    (cfg.loopContract_sound R support numStages (i₂, 2))
    (cfg.loopContract_keepsLocal R support numStages (i₁, 0))
    (cfg.loopContract_keepsLocal R support numStages (i₂, 2))
  · intro σ
    have hw : (cfg.loopContract R support numStages (i₁, 0)).writes σ ⊆
        (cfg.sharedA (slot numStages i₁)).cells :=
      copyContract_writes_subset R (.cta cfg.cta) _ _ σ
    have hgw : (cfg.loopContract R support numStages (i₂, 2)).writes σ ⊆ cfg.accumC.cells :=
      gemmContract_writes_subset support (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ
    have hgr : (cfg.loopContract R support numStages (i₂, 2)).reads σ =
        (cfg.sharedA (slot numStages i₂)).cells ∪ (cfg.sharedB (slot numStages i₂)).cells ∪
          cfg.accumC.cells := rfl
    have dA : Disjoint (cfg.sharedA (slot numStages i₁)).cells
        (cfg.sharedA (slot numStages i₂)).cells :=
      disjoint_cells_of_space_or_region (Or.inr fun h => hslot (sharedAName_inj h))
    have dB : Disjoint (cfg.sharedA (slot numStages i₁)).cells
        (cfg.sharedB (slot numStages i₂)).cells :=
      disjoint_cells_of_space_or_region (Or.inr (sharedAName_ne_sharedBName _ _))
    have dC : Disjoint (cfg.sharedA (slot numStages i₁)).cells cfg.accumC.cells :=
      disjoint_cells_of_space_or_region (Or.inl (by simp [sharedA, accumC]))
    refine Disjoint.mono hw (Set.union_subset (by rw [hgr]) (hgw.trans Set.subset_union_right)) ?_
    exact Disjoint.union_right (Disjoint.union_right dA dB) dC
  · intro σ
    have hw : (cfg.loopContract R support numStages (i₂, 2)).writes σ ⊆ cfg.accumC.cells :=
      gemmContract_writes_subset support (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ
    have hcw : (cfg.loopContract R support numStages (i₁, 0)).writes σ ⊆
        (cfg.sharedA (slot numStages i₁)).cells :=
      copyContract_writes_subset R (.cta cfg.cta) _ _ σ
    have hcr : (cfg.loopContract R support numStages (i₁, 0)).reads σ = (cfg.tileA i₁).cells := rfl
    have dTile : Disjoint cfg.accumC.cells (cfg.tileA i₁).cells :=
      disjoint_cells_of_space_or_region (Or.inl (by simp [accumC, cfg.tileA_global]))
    have dSh : Disjoint cfg.accumC.cells (cfg.sharedA (slot numStages i₁)).cells :=
      disjoint_cells_of_space_or_region (Or.inl (by simp [accumC, sharedA]))
    refine Disjoint.mono hw (Set.union_subset (by rw [hcr]; exact Set.subset_union_left)
      (hcw.trans Set.subset_union_right)) ?_
    exact Disjoint.union_right dTile dSh

private theorem copyB_commutes_gemm (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numStages i₁ i₂ : Nat)
    (hslot : slot numStages i₁ ≠ slot numStages i₂) :
    Commutes (cfg.loopStep R support numStages) (i₁, 1) (i₂, 2) := by
  intro s
  apply contract_commutes_of_disjoint
    (cfg.loopContract_sound R support numStages (i₁, 1))
    (cfg.loopContract_sound R support numStages (i₂, 2))
    (cfg.loopContract_keepsLocal R support numStages (i₁, 1))
    (cfg.loopContract_keepsLocal R support numStages (i₂, 2))
  · intro σ
    have hw : (cfg.loopContract R support numStages (i₁, 1)).writes σ ⊆
        (cfg.sharedB (slot numStages i₁)).cells :=
      copyContract_writes_subset R (.cta cfg.cta) _ _ σ
    have hgw : (cfg.loopContract R support numStages (i₂, 2)).writes σ ⊆ cfg.accumC.cells :=
      gemmContract_writes_subset support (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ
    have hgr : (cfg.loopContract R support numStages (i₂, 2)).reads σ =
        (cfg.sharedA (slot numStages i₂)).cells ∪ (cfg.sharedB (slot numStages i₂)).cells ∪
          cfg.accumC.cells := rfl
    have dA : Disjoint (cfg.sharedB (slot numStages i₁)).cells
        (cfg.sharedA (slot numStages i₂)).cells :=
      disjoint_cells_of_space_or_region (Or.inr fun h => sharedAName_ne_sharedBName _ _ h.symm)
    have dB : Disjoint (cfg.sharedB (slot numStages i₁)).cells
        (cfg.sharedB (slot numStages i₂)).cells :=
      disjoint_cells_of_space_or_region (Or.inr fun h => hslot (sharedBName_inj h))
    have dC : Disjoint (cfg.sharedB (slot numStages i₁)).cells cfg.accumC.cells :=
      disjoint_cells_of_space_or_region (Or.inl (by simp [sharedB, accumC]))
    refine Disjoint.mono hw (Set.union_subset (by rw [hgr]) (hgw.trans Set.subset_union_right)) ?_
    exact Disjoint.union_right (Disjoint.union_right dA dB) dC
  · intro σ
    have hw : (cfg.loopContract R support numStages (i₂, 2)).writes σ ⊆ cfg.accumC.cells :=
      gemmContract_writes_subset support (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ
    have hcw : (cfg.loopContract R support numStages (i₁, 1)).writes σ ⊆
        (cfg.sharedB (slot numStages i₁)).cells :=
      copyContract_writes_subset R (.cta cfg.cta) _ _ σ
    have hcr : (cfg.loopContract R support numStages (i₁, 1)).reads σ = (cfg.tileB i₁).cells := rfl
    have dTile : Disjoint cfg.accumC.cells (cfg.tileB i₁).cells :=
      disjoint_cells_of_space_or_region (Or.inl (by simp [accumC, cfg.tileB_global]))
    have dSh : Disjoint cfg.accumC.cells (cfg.sharedB (slot numStages i₁)).cells :=
      disjoint_cells_of_space_or_region (Or.inl (by simp [accumC, sharedB]))
    refine Disjoint.mono hw (Set.union_subset (by rw [hcr]; exact Set.subset_union_left)
      (hcw.trans Set.subset_union_right)) ?_
    exact Disjoint.union_right dTile dSh

/-- Unsigned (#102). The A5.8 commutation obligation holds for the `numStages`-pipelined GEMM
schedule for EVERY `numStages : Nat` and EVERY `numTiles : Nat`. -/
theorem gemmLoop_obligation (cfg : GemmTileConfig) (R : RoundingModel) (support : GemmSupport)
    (numTiles numStages : Nat) :
    ∀ x y, [x, y].Sublist (pipelineSteps numTiles 3 gemmOrder (gemmStage numStages)) →
      [y, x].Sublist (serialSteps numTiles 3) →
      Commutes (cfg.loopStep R support numStages) x y := by
  intro x y hp hs
  obtain ⟨⟨_, hx2, _, hy2⟩, hcases⟩ := MultiVersionPipeline.pipelineSteps_reversed_cases hp hs
  by_cases hle : numStages ≤ 1
  · -- When `numStages ≤ 1`, `gemmStage numStages = [0, 0, 0]`, so `pipelineSteps = serialSteps`
    -- and no pair is reversed.
    have hstg : gemmStage numStages = [0, 0, 0] := by simp [gemmStage, hle]
    rw [hstg] at hcases
    rcases x with ⟨i₁, j₁⟩
    rcases y with ⟨i₂, j₂⟩
    dsimp only at hx2 hy2 hcases
    have hx_cases : j₁ = 0 ∨ j₁ = 1 ∨ j₁ = 2 := by omega
    have hy_cases : j₂ = 0 ∨ j₂ = 1 ∨ j₂ = 2 := by omega
    rcases hcases with ⟨_, hstmt, hkey⟩ | ⟨_, hstg_lt, _⟩
    · rcases hx_cases with rfl | rfl | rfl <;> rcases hy_cases with rfl | rfl | rfl <;>
        simp [gemmOrder] at hstmt hkey
    · rcases hx_cases with rfl | rfl | rfl <;> rcases hy_cases with rfl | rfl | rfl <;>
        simp at hstg_lt
  · have hge2 : 2 ≤ numStages := by omega
    have hstg : gemmStage numStages = [0, 0, numStages - 1] := by simp [gemmStage, hle]
    rw [hstg] at hcases
    rcases x with ⟨i₁, j₁⟩
    rcases y with ⟨i₂, j₂⟩
    dsimp only at hx2 hy2 hcases
    have hx_cases : j₁ = 0 ∨ j₁ = 1 ∨ j₁ = 2 := by omega
    have hy_cases : j₂ = 0 ∨ j₂ = 1 ∨ j₂ = 2 := by omega
    rcases hcases with ⟨_, hstmt, hkey⟩ | ⟨hiter, hstg_lt, hdiff⟩
    · -- Intra-iteration reversal is impossible because `stage` and `order` are both monotone.
      rcases hx_cases with rfl | rfl | rfl <;> rcases hy_cases with rfl | rfl | rfl <;>
        simp [gemmOrder] at hstmt hkey
    · -- Cross-iteration reversal: `j₁ ∈ {0, 1}`, `j₂ = 2`, and `i₁ - i₂ < numStages`.
      have hslot : slot numStages i₁ ≠ slot numStages i₂ := by
        have hlt_ns : i₁ - i₂ < numStages := by
          rcases hx_cases with rfl | rfl | rfl <;> rcases hy_cases with rfl | rfl | rfl <;>
            simp [gemmOrder] at hstg_lt hdiff <;> omega
        simpa [slot, MultiVersionPipeline.versionSlot, hle] using
          MultiVersionPipeline.versionSlot_ne_of_sub_lt (fun (_ : Unit) => numStages) (b := ())
            hiter hlt_ns
      rcases hx_cases with rfl | rfl | rfl <;> rcases hy_cases with rfl | rfl | rfl
      · simp at hstg_lt
      · simp at hstg_lt
      · exact cfg.copyA_commutes_gemm R support numStages i₁ i₂ hslot
      · simp at hstg_lt
      · simp at hstg_lt
      · exact cfg.copyB_commutes_gemm R support numStages i₁ i₂ hslot
      · simp at hstg_lt
      · simp at hstg_lt
      · simp at hstg_lt

/-- Unsigned (#102). Pipelined GEMM K-loop equals the multi-version serial GEMM K-loop on
`Option DistState` for EVERY `numStages : Nat` and EVERY `numTiles : Nat`, applying signed
`Erase.pipelineSteps_eq_serial` through Q5c (i′) `Erase.pipelineStepsChecked_eq_serial`. -/
theorem pipelinedGemmLoop_eq_mvSerial (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (numTiles numStages : Nat) (s : Option DistState) :
    cfg.runPipelinedLoop R support numTiles numStages s =
      runSteps (cfg.loopStep R support numStages) (serialSteps numTiles 3) s := by
  unfold runPipelinedLoop
  rw [scheduleChecked_eq_some]
  exact pipelineStepsChecked_eq_serial (cfg.loopStep R support numStages) numTiles 3
    gemmOrder (gemmStage numStages) (scheduleChecked_eq_some numTiles numStages)
    (cfg.gemmLoop_obligation R support numTiles numStages) s

/-! ### Part 4: Multi-version serial GEMM equals single-buffer serial GEMM outside scratch shared -/

/-- Unsigned (#102). Two distributed states agree everywhere outside CTA `cta`'s scratch shared
memory (same `numRanks`, same `context`, same global memory, same fragments, same other CTAs). -/
def AgreesOutsideShared (cta : Cta) (σ₁ σ₂ : DistState) : Prop :=
  σ₁.numRanks = σ₂.numRanks ∧
  σ₁.context = σ₂.context ∧
  ∀ p : Addr, p.space ≠ .shared cta → σ₁.cell p = σ₂.cell p

/-- Lift `AgreesOutsideShared` to `Option DistState`: both fail or both succeed and agree. -/
def OptAgreesOutsideShared (cta : Cta) : Option DistState → Option DistState → Prop
  | none, none => True
  | some σ₁, some σ₂ => AgreesOutsideShared cta σ₁ σ₂
  | _, _ => False

theorem optAgreesOutsideShared_refl (cta : Cta) (s : Option DistState) :
    OptAgreesOutsideShared cta s s := by
  cases s with
  | none => trivial
  | some σ => exact ⟨rfl, rfl, fun _ _ => rfl⟩

private theorem rename_addrAt (r : Region) (name : RegionName) (idx : List Nat) :
    ({ r with base := { r.base with region := name } }).addrAt idx =
      { r.addrAt idx with region := name } := rfl

private theorem rename_addrs_nodup_iff (r : Region) (name : RegionName) (js : List (List Nat)) :
    (js.map fun j => ({ r with base := { r.base with region := name } }).addrAt j).Nodup ↔
      (js.map fun j => r.addrAt j).Nodup := by
  have hmap : (js.map fun j => ({ r with base := { r.base with region := name } }).addrAt j) =
      (js.map fun j => r.addrAt j).map (fun p => { p with region := name }) := by
    rw [List.map_map]; rfl
  rw [hmap]
  constructor
  · intro h
    exact List.Nodup.of_map _ h
  · intro h
    rw [List.Nodup, List.pairwise_map]
    refine h.imp_of_mem fun {p₁ p₂} hp₁ hp₂ hne heq => hne ?_
    obtain ⟨j₁, _, rfl⟩ := List.mem_map.1 hp₁
    obtain ⟨j₂, _, rfl⟩ := List.mem_map.1 hp₂
    cases heq' : r.addrAt j₁
    cases heq'' : r.addrAt j₂
    have hsp : (r.addrAt j₁).space = (r.addrAt j₂).space := by
      have := congrArg Addr.space heq; exact this
    have hoff : (r.addrAt j₁).offset = (r.addrAt j₂).offset := by
      have := congrArg Addr.offset heq; exact this
    have hreg : (r.addrAt j₁).region = (r.addrAt j₂).region := rfl
    rw [heq'] at hsp hoff hreg
    rw [heq''] at hsp hoff hreg
    cases hsp; cases hoff; cases hreg
    rfl

theorem copyAdmits_shared_rename (cta : Cta) (src dst : Region)
    (hsrc : src.base.space = .global cta.rank) (hdst : dst.base.space = .shared cta)
    (name : RegionName) :
    copyAdmits (.cta cta) src { dst with base := { dst.base with region := name } } =
      copyAdmits (.cta cta) src dst := by
  let dst' : Region := { dst with base := { dst.base with region := name } }
  have hdisj : ∀ (d : Region), d.base.space = .shared cta →
      src.addrs.all (fun p => !d.addrs.contains p) = true := by
    intro d hd
    rw [List.all_eq_true]
    intro p hp
    cases hc : d.addrs.contains p with
    | false => rfl
    | true =>
      have hpd : p ∈ d.addrs := List.contains_iff_mem.mp hc
      have h1 : p.space = .global cta.rank := (space_of_mem_addrs hp).trans hsrc
      have h2 : p.space = .shared cta := (space_of_mem_addrs hpd).trans hd
      rw [h1] at h2; cases h2
  have hnd : decide ((copyIndices dst').map (fun j => dst'.addrAt (expand dst'.extents j))).Nodup =
      decide ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup := by
    have h1 : ((copyIndices dst').map (fun j => dst'.addrAt (expand dst'.extents j))).Nodup ↔
        ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup := by
      have : (copyIndices dst').map (fun j => dst'.addrAt (expand dst'.extents j)) =
          ((copyIndices dst).map (expand dst.extents)).map dst'.addrAt := by
        rw [List.map_map]; rfl
      have this2 : (copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j)) =
          ((copyIndices dst).map (expand dst.extents)).map dst.addrAt := by
        rw [List.map_map]; rfl
      rw [this, this2]
      exact rename_addrs_nodup_iff dst name _
    exact decide_eq_decide.mpr h1
  show copyAdmits (.cta cta) src dst' = copyAdmits (.cta cta) src dst
  unfold copyAdmits
  have hdisj1 : src.addrs.all (fun p => !dst'.addrs.contains p) = true := hdisj dst' hdst
  have hdisj2 : src.addrs.all (fun p => !dst.addrs.contains p) = true := hdisj dst hdst
  rw [hdisj1, hdisj2, hnd]
  rfl

/-- Use a source allocation name in place of a pipeline version tag. -/
def namedA (cfg : GemmTileConfig) (name : RegionName) : Region :=
  { cfg.sharedA 0 with base := { (cfg.sharedA 0).base with region := name } }

def namedB (cfg : GemmTileConfig) (name : RegionName) : Region :=
  { cfg.sharedB 0 with base := { (cfg.sharedB 0).base with region := name } }

private theorem gemmAdmits_named (cfg : GemmTileConfig) (support : GemmSupport)
    (hinv : SupportVersionInvariant support) (a b : RegionName) :
    gemmAdmits support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b) cfg.accumC
      (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents cfg.transA cfg.transB =
    gemmAdmits support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
      (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents cfg.transA cfg.transB := by
  have hdisj : ∀ (x y : RegionName),
      cfg.accumC.addrs.all (fun p => !(cfg.namedA x).addrs.contains p &&
        !(cfg.namedB y).addrs.contains p) = true := by
    intro x y
    rw [List.all_eq_true]
    intro p hp
    have h1 : p.space = .fragment cfg.cta := space_of_mem_addrs hp
    have hA : (cfg.namedA x).addrs.contains p = false := by
      cases hc : (cfg.namedA x).addrs.contains p with
      | false => rfl
      | true =>
        have h2 : p.space = .shared cfg.cta := space_of_mem_addrs (List.contains_iff_mem.mp hc)
        rw [h1] at h2; cases h2
    have hB : (cfg.namedB y).addrs.contains p = false := by
      cases hc : (cfg.namedB y).addrs.contains p with
      | false => rfl
      | true =>
        have h2 : p.space = .shared cfg.cta := space_of_mem_addrs (List.contains_iff_mem.mp hc)
        rw [h1] at h2; cases h2
    rw [hA, hB]; rfl
  have hsup : support (cfg.namedA a) (cfg.namedB b) cfg.accumC cfg.transA cfg.transB =
      support (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC cfg.transA cfg.transB := by
    exact hinv (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC a b cfg.transA cfg.transB
  have zero : cfg.accumC.addrs.all (fun p => !(cfg.sharedA 0).addrs.contains p &&
      !(cfg.sharedB 0).addrs.contains p) = true := hdisj (sharedAName 0) (sharedBName 0)
  unfold gemmAdmits
  rw [hsup, hdisj a b, zero]
  rfl

theorem gemmAdmits_shared_rename (cfg : GemmTileConfig) (support : GemmSupport)
    (hinv : SupportVersionInvariant support) (v : Nat) :
    gemmAdmits support (.cta cfg.cta) (cfg.sharedA v) (cfg.sharedB v) cfg.accumC
      (cfg.sharedA v).extents (cfg.sharedB v).extents cfg.accumC.extents cfg.transA cfg.transB =
    gemmAdmits support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
      (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents cfg.transA cfg.transB :=
  gemmAdmits_named cfg support hinv (sharedAName v) (sharedBName v)

private theorem copy_shared_step_agrees (cfg : GemmTileConfig) (R : RoundingModel)
    (src dst0 : Region) (hsrc : src.base.space = .global cfg.cta.rank)
    (hdst : dst0.base.space = .shared cfg.cta) (name : RegionName)
    {σ₁ σ₂ : DistState} (hag : AgreesOutsideShared cfg.cta σ₁ σ₂) :
    let dstV : Region := { dst0 with base := { dst0.base with region := name } }
    match (copyContract R (.cta cfg.cta) src dstV).run σ₁,
          (copyContract R (.cta cfg.cta) src dst0).run σ₂ with
    | none, none => True
    | some σ₁', some σ₂' =>
      AgreesOutsideShared cfg.cta σ₁' σ₂' ∧
      (∀ idx, inBounds idx dst0.extents = true →
        σ₁'.cell (dstV.addrAt idx) = σ₂'.cell (dst0.addrAt idx)) ∧
      (∀ p, p ∉ dstV.cells → σ₁'.cell p = σ₁.cell p) ∧
      (∀ p, p ∉ dst0.cells → σ₂'.cell p = σ₂.cell p)
    | _, _ => False := by
  intro dstV
  have hadm : copyAdmits (.cta cfg.cta) src dstV = copyAdmits (.cta cfg.cta) src dst0 :=
    copyAdmits_shared_rename cfg.cta src dst0 hsrc hdst name
  cases h1 : (copyContract R (.cta cfg.cta) src dstV).run σ₁ with
  | none =>
    cases h2 : (copyContract R (.cta cfg.cta) src dst0).run σ₂ with
    | none => trivial
    | some σ₂' =>
      have h1s := copyContract_run_isSome R (.cta cfg.cta) src dstV σ₁
      have h2s := copyContract_run_isSome R (.cta cfg.cta) src dst0 σ₂
      rw [h1] at h1s; rw [h2] at h2s; simp_all
  | some σ₁' =>
    cases h2 : (copyContract R (.cta cfg.cta) src dst0).run σ₂ with
    | none =>
      have h1s := copyContract_run_isSome R (.cta cfg.cta) src dstV σ₁
      have h2s := copyContract_run_isSome R (.cta cfg.cta) src dst0 σ₂
      rw [h1] at h1s; rw [h2] at h2s; simp_all
    | some σ₂' =>
      have hfr1 : ∀ p, p ∉ dstV.cells → σ₁'.cell p = σ₁.cell p := fun p hp =>
        (copyContract_sound R (.cta cfg.cta) src dstV).frame h1 fun hw =>
          hp (copyContract_writes_subset R (.cta cfg.cta) src dstV σ₁ hw)
      have hfr2 : ∀ p, p ∉ dst0.cells → σ₂'.cell p = σ₂.cell p := fun p hp =>
        (copyContract_sound R (.cta cfg.cta) src dst0).frame h2 fun hw =>
          hp (copyContract_writes_subset R (.cta cfg.cta) src dst0 σ₂ hw)
      have hkl1 := copyContract_keepsLocal R (.cta cfg.cta) src dstV σ₁ σ₁' h1
      have hkl2 := copyContract_keepsLocal R (.cta cfg.cta) src dst0 σ₂ σ₂' h2
      refine ⟨⟨?_, ?_, ?_⟩, ?_, hfr1, hfr2⟩
      · rw [congrArg DistState.numRanks hkl1, congrArg DistState.numRanks hkl2]; exact hag.1
      · rw [congrArg DistState.context hkl1, congrArg DistState.context hkl2]; exact hag.2.1
      · intro p hp
        have hp1 : p ∉ dstV.cells := fun hm => hp ((Region.space_of_mem_cells hm).trans hdst)
        have hp2 : p ∉ dst0.cells := fun hm => hp ((Region.space_of_mem_cells hm).trans hdst)
        rw [hfr1 p hp1, hfr2 p hp2]
        exact hag.2.2 p hp
      · intro idx hidx
        obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hidx
        have hsq' : inBounds (squeezeIdx dst0.extents idx) (squeeze dstV.extents) = true := hsq
        have hr1 := copyContract_read_expand (.cta cfg.cta) h1 hsq'
        have hr2 := copyContract_read_expand (.cta cfg.cta) h2 hsq
        have hexp' : expand dstV.extents (squeezeIdx dst0.extents idx) = idx := hexp
        rw [hexp'] at hr1
        rw [hexp] at hr2
        rw [hr1, hr2]
        have hsp_src : (src.addrAt (expand src.extents (squeezeIdx dst0.extents idx))).space ≠
            .shared cfg.cta := by
          rw [addrAt_space, hsrc]; intro h; cases h
        have hcell := hag.2.2 _ hsp_src
        rw [hcell]

private theorem gemm_step_agrees (cfg : GemmTileConfig) (support : GemmSupport)
    (hinv : SupportVersionInvariant support) (a b : RegionName)
    {σ₁ σ₂ : DistState} (hag : AgreesOutsideShared cfg.cta σ₁ σ₂)
    (hA : ∀ idx, inBounds idx (cfg.sharedA 0).extents = true →
      σ₁.cell ((cfg.namedA a).addrAt idx) = σ₂.cell ((cfg.sharedA 0).addrAt idx))
    (hB : ∀ idx, inBounds idx (cfg.sharedB 0).extents = true →
      σ₁.cell ((cfg.namedB b).addrAt idx) = σ₂.cell ((cfg.sharedB 0).addrAt idx)) :
    OptAgreesOutsideShared cfg.cta
      ((gemmContract support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b) cfg.accumC
        (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents
        cfg.transA cfg.transB false).run σ₁)
      ((gemmContract support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
        (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        cfg.transA cfg.transB false).run σ₂) := by
  have hadm := gemmAdmits_named cfg support hinv a b
  cases h1 : (gemmContract support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b) cfg.accumC
      (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents
      cfg.transA cfg.transB false).run σ₁ with
  | none =>
    cases h2 : (gemmContract support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
        (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        cfg.transA cfg.transB false).run σ₂ with
    | none => trivial
    | some σ₂' =>
      have h1s := gemmContract_run_isSome support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b)
        cfg.accumC (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents
        cfg.transA cfg.transB false σ₁
      have h2s := gemmContract_run_isSome support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0)
        cfg.accumC (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        cfg.transA cfg.transB false σ₂
      rw [h1] at h1s; rw [h2] at h2s; simp_all
  | some σ₁' =>
    cases h2 : (gemmContract support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
        (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        cfg.transA cfg.transB false).run σ₂ with
    | none =>
      have h1s := gemmContract_run_isSome support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b)
        cfg.accumC (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents
        cfg.transA cfg.transB false σ₁
      have h2s := gemmContract_run_isSome support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0)
        cfg.accumC (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        cfg.transA cfg.transB false σ₂
      rw [h1] at h1s; rw [h2] at h2s; simp_all
    | some σ₂' =>
      have hkl1 := gemmContract_keepsLocal support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b)
        cfg.accumC (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents
        cfg.transA cfg.transB false σ₁ σ₁' h1
      have hkl2 := gemmContract_keepsLocal support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0)
        cfg.accumC (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        cfg.transA cfg.transB false σ₂ σ₂' h2
      have hdimsV : gemmDims? (cfg.namedA a) (cfg.namedB b) cfg.accumC cfg.transA cfg.transB =
          some (cfg.blockM, cfg.blockN, cfg.blockK) := by
        rw [gemmDims?_eq_some]
        refine ⟨by simp [accumC, Region.extents, denseAxes_extents], ?_, ?_⟩
        · cases hta : cfg.transA <;> simp [namedA, sharedA, hta, Region.extents, denseAxes_extents]
        · cases htb : cfg.transB <;> simp [namedB, sharedB, htb, Region.extents, denseAxes_extents]
      have hdims0 : gemmDims? (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC cfg.transA cfg.transB =
          some (cfg.blockM, cfg.blockN, cfg.blockK) := by
        rw [gemmDims?_eq_some]
        refine ⟨by simp [accumC, Region.extents, denseAxes_extents], ?_, ?_⟩
        · cases hta : cfg.transA <;> simp [sharedA, hta, Region.extents, denseAxes_extents]
        · cases htb : cfg.transB <;> simp [sharedB, htb, Region.extents, denseAxes_extents]
      refine ⟨?_, ?_, ?_⟩
      · rw [congrArg DistState.numRanks hkl1, congrArg DistState.numRanks hkl2]; exact hag.1
      · rw [congrArg DistState.context hkl1, congrArg DistState.context hkl2]; exact hag.2.1
      · intro p hp
        by_cases hpC : p ∈ cfg.accumC.cells
        · obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 (mem_cells.1 hpC)
          have hbound := mem_indices.1 hidx
          have hCe : cfg.accumC.extents = [cfg.blockM, cfg.blockN] := by
            simp [accumC, Region.extents, denseAxes_extents]
          rw [hCe] at hbound
          rcases idx with _ | ⟨m, _ | ⟨n, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hbound
          obtain ⟨hm, hn⟩ := hbound
          rw [gemmContract_read h1 hdimsV hm hn, gemmContract_read h2 hdims0 hm hn]
          have hCeq : σ₁.cell (cfg.accumC.addrAt [m, n]) = σ₂.cell (cfg.accumC.addrAt [m, n]) :=
            hag.2.2 _ (by simp [accumC, addrAt_space])
          have hdot : gemmDot (cfg.namedA a) (cfg.namedB b) cfg.transA cfg.transB cfg.blockK
              m n σ₁ =
              gemmDot (cfg.sharedA 0) (cfg.sharedB 0) cfg.transA cfg.transB cfg.blockK m n σ₂ := by
            unfold gemmDot
            congr 1
            apply List.map_congr_left
            intro k hk
            have hk' : k < cfg.blockK := List.mem_range.1 hk
            have hAeq : σ₁.cell (gemmA (cfg.namedA a) cfg.transA m k) =
                σ₂.cell (gemmA (cfg.sharedA 0) cfg.transA m k) := by
              unfold gemmA
              cases hta : cfg.transA
              · simp only [Bool.false_eq_true, ↓reduceIte]
                exact hA [m, k] (by simp [sharedA, hta, Region.extents, denseAxes_extents,
                  inBounds, hm, hk'])
              · simp only [↓reduceIte]
                exact hA [k, m] (by simp [sharedA, hta, Region.extents, denseAxes_extents,
                  inBounds, hm, hk'])
            have hBeq : σ₁.cell (gemmB (cfg.namedB b) cfg.transB k n) =
                σ₂.cell (gemmB (cfg.sharedB 0) cfg.transB k n) := by
              unfold gemmB
              cases htb : cfg.transB
              · simp only [Bool.false_eq_true, ↓reduceIte]
                exact hB [k, n] (by simp [sharedB, htb, Region.extents, denseAxes_extents,
                  inBounds, hk', hn])
              · simp only [↓reduceIte]
                exact hB [n, k] (by simp [sharedB, htb, Region.extents, denseAxes_extents,
                  inBounds, hk', hn])
            rw [hAeq, hBeq]
          rw [hCeq, hdot]
        · have hfr1 := (gemmContract_sound support (.cta cfg.cta) (cfg.namedA a) (cfg.namedB b)
            cfg.accumC (cfg.namedA a).extents (cfg.namedB b).extents cfg.accumC.extents
            cfg.transA cfg.transB false).frame h1 fun hw =>
              hpC (gemmContract_writes_subset support (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ₁ hw)
          have hfr2 := (gemmContract_sound support (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0)
            cfg.accumC (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
            cfg.transA cfg.transB false).frame h2 fun hw =>
              hpC (gemmContract_writes_subset support (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ₂ hw)
          rw [hfr1, hfr2]
          exact hag.2.2 p hp

/-- One serial iteration at two explicit shared allocation names. -/
noncomputable def namedStep (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (a b : RegionName) (i : Nat) (s : Option DistState) : Option DistState :=
  let A := cfg.namedA a
  let B := cfg.namedB b
  let u := runContractOpt (copyContract R (.cta cfg.cta) (cfg.tileA i) A) s
  let v := runContractOpt (copyContract R (.cta cfg.cta) (cfg.tileB i) B) u
  runContractOpt (gemmContract support (.cta cfg.cta) A B cfg.accumC
    A.extents B.extents cfg.accumC.extents cfg.transA cfg.transB false) v

/-- Distinct shared allocation names are immaterial to state outside CTA shared memory. -/
theorem namedStep_agrees (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (hinv : SupportVersionInvariant support)
    (a b : RegionName) (distinct : a ≠ b) (i : Nat) {s₁ s₂ : Option DistState}
    (hag : OptAgreesOutsideShared cfg.cta s₁ s₂) :
    OptAgreesOutsideShared cfg.cta
      (cfg.namedStep R support a b i s₁)
      (runSteps (cfg.loopStep R support 0) [(i, 0), (i, 1), (i, 2)] s₂) := by
  cases s₁ with
  | none =>
    cases s₂ with
    | none => simp [namedStep, runSteps, loopStep, runContractOpt, OptAgreesOutsideShared]
    | some _ => cases hag
  | some σ₁ =>
    cases s₂ with
    | none => cases hag
    | some σ₂ =>
      have hslot0 : slot 0 i = 0 := by simp [slot]
      simp only [namedStep, runSteps, List.foldl, loopStep, runContractOpt, Option.bind_some, loopContract,
        hslot0]
      have hAstep := copy_shared_step_agrees cfg R (cfg.tileA i) (cfg.sharedA 0)
        (cfg.tileA_global i) rfl a hag
      dsimp only at hAstep
      have hshA : ({ cfg.sharedA 0 with
          base := { (cfg.sharedA 0).base with region := a } }) =
          cfg.namedA a := rfl
      rw [hshA] at hAstep
      cases hcA1 : (copyContract R (.cta cfg.cta) (cfg.tileA i)
          (cfg.namedA a)).run σ₁ with
      | none =>
        cases hcA2 : (copyContract R (.cta cfg.cta) (cfg.tileA i) (cfg.sharedA 0)).run σ₂ with
        | none => simp [OptAgreesOutsideShared]
        | some _ => rw [hcA1, hcA2] at hAstep; cases hAstep
      | some σ₁A =>
        cases hcA2 : (copyContract R (.cta cfg.cta) (cfg.tileA i) (cfg.sharedA 0)).run σ₂ with
        | none => rw [hcA1, hcA2] at hAstep; cases hAstep
        | some σ₂A =>
          rw [hcA1, hcA2] at hAstep
          obtain ⟨hagA, hA_eq, _, _⟩ := hAstep
          simp only [Option.bind_some]
          have hBstep := copy_shared_step_agrees cfg R (cfg.tileB i) (cfg.sharedB 0)
            (cfg.tileB_global i) rfl b hagA
          dsimp only at hBstep
          have hshB : ({ cfg.sharedB 0 with
              base := { (cfg.sharedB 0).base with region := b } }) =
              cfg.namedB b := rfl
          rw [hshB] at hBstep
          cases hcB1 : (copyContract R (.cta cfg.cta) (cfg.tileB i)
              (cfg.namedB b)).run σ₁A with
          | none =>
            cases hcB2 : (copyContract R (.cta cfg.cta) (cfg.tileB i) (cfg.sharedB 0)).run σ₂A with
            | none => simp [OptAgreesOutsideShared]
            | some _ => rw [hcB1, hcB2] at hBstep; cases hBstep
          | some σ₁B =>
            cases hcB2 : (copyContract R (.cta cfg.cta) (cfg.tileB i) (cfg.sharedB 0)).run σ₂A with
            | none => rw [hcB1, hcB2] at hBstep; cases hBstep
            | some σ₂B =>
              rw [hcB1, hcB2] at hBstep
              obtain ⟨hagB, hB_eq, hfrB1, hfrB2⟩ := hBstep
              have hA_preserved : ∀ idx, inBounds idx (cfg.sharedA 0).extents = true →
                  σ₁B.cell ((cfg.namedA a).addrAt idx) =
                    σ₂B.cell ((cfg.sharedA 0).addrAt idx) := by
                intro idx hidx
                have hna1 : (cfg.namedA a).addrAt idx ∉
                    (cfg.namedB b).cells := by
                  intro hm
                  have hr := region_of_mem_cells hm
                  exact distinct hr
                have hna2 : (cfg.sharedA 0).addrAt idx ∉ (cfg.sharedB 0).cells := by
                  intro hm
                  have hr := region_of_mem_cells hm
                  exact sharedAName_ne_sharedBName _ _ hr
                rw [hfrB1 _ hna1, hfrB2 _ hna2]
                exact hA_eq idx hidx
              simp only [Option.bind_some]
              exact gemm_step_agrees cfg support hinv a b hagB hA_preserved hB_eq

private theorem one_iter_mv_agrees_sv (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (hinv : SupportVersionInvariant support)
    (numStages i : Nat) {s₁ s₂ : Option DistState}
    (hag : OptAgreesOutsideShared cfg.cta s₁ s₂) :
    OptAgreesOutsideShared cfg.cta
      (runSteps (cfg.loopStep R support numStages) [(i, 0), (i, 1), (i, 2)] s₁)
      (runSteps (cfg.loopStep R support 0) [(i, 0), (i, 1), (i, 2)] s₂) :=
  namedStep_agrees cfg R support hinv (sharedAName (slot numStages i))
    (sharedBName (slot numStages i)) (sharedAName_ne_sharedBName _ _) i hag

private theorem runSteps_append {α σ : Type} (run : α → σ → σ) :
    ∀ (l₁ l₂ : List α) (s : σ),
      runSteps run (l₁ ++ l₂) s = runSteps run l₂ (runSteps run l₁ s)
  | [], _, _ => rfl
  | a :: l₁, l₂, s => by
    simp only [List.cons_append, runSteps_cons]
    exact runSteps_append run l₁ l₂ (run a s)

/-- Unsigned (#102). The multi-version serial GEMM loop agrees with the single-buffer serial GEMM
loop everywhere outside the CTA's scratch shared memory, for every `numStages` and `numTiles`. -/
theorem mvSerialGemmLoop_agrees_svSerial (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (hinv : SupportVersionInvariant support)
    (numTiles numStages : Nat) {s₁ s₂ : Option DistState}
    (hag : OptAgreesOutsideShared cfg.cta s₁ s₂) :
    OptAgreesOutsideShared cfg.cta
      (runSteps (cfg.loopStep R support numStages) (serialSteps numTiles 3) s₁)
      (cfg.runSerialLoop R support numTiles s₂) := by
  unfold runSerialLoop serialSteps
  suffices ∀ (iters : List Nat) (s₁ s₂ : Option DistState),
      OptAgreesOutsideShared cfg.cta s₁ s₂ →
      OptAgreesOutsideShared cfg.cta
        (runSteps (cfg.loopStep R support numStages)
          (iters.flatMap fun i => (List.range 3).map (i, ·)) s₁)
        (runSteps (cfg.loopStep R support 0)
          (iters.flatMap fun i => (List.range 3).map (i, ·)) s₂) from
    this (List.range numTiles) s₁ s₂ hag
  intro iters
  induction iters with
  | nil => intro s₁ s₂ h; exact h
  | cons i rest ih =>
    intro s₁ s₂ h
    simp only [List.flatMap_cons]
    rw [runSteps_append, runSteps_append]
    apply ih
    have h3 : (List.range 3).map (i, ·) = [(i, 0), (i, 1), (i, 2)] := rfl
    rw [h3]
    exact one_iter_mv_agrees_sv cfg R support hinv numStages i h

/-- Unsigned (#102). Headline loop theorem: for EVERY `numStages : Nat` and EVERY `numTiles : Nat`,
the `numStages`-pipelined A5 GEMM K-loop agrees with the single-buffer serial GEMM K-loop on
success/failure and on every cell outside CTA `cfg.cta`'s scratch shared memory (including
`C_local` and all global tensors). -/
theorem pipelinedGemmLoop_eq_serialGemmLoop (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (hinv : SupportVersionInvariant support)
    (numTiles numStages : Nat) (s : Option DistState) :
    OptAgreesOutsideShared cfg.cta
      (cfg.runPipelinedLoop R support numTiles numStages s)
      (cfg.runSerialLoop R support numTiles s) := by
  rw [cfg.pipelinedGemmLoop_eq_mvSerial R support numTiles numStages s]
  exact cfg.mvSerialGemmLoop_agrees_svSerial R support hinv numTiles numStages
    (optAgreesOutsideShared_refl cfg.cta s)

private theorem epilogue_copy_agrees (cfg : GemmTileConfig) (R : RoundingModel)
    {s₁ s₂ : Option DistState} (hag : OptAgreesOutsideShared cfg.cta s₁ s₂) :
    OptAgreesOutsideShared cfg.cta
      (runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) s₁)
      (runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) s₂) := by
  cases s₁ with
  | none =>
    cases s₂ with
    | none => trivial
    | some _ => cases hag
  | some σ₁ =>
    cases s₂ with
    | none => cases hag
    | some σ₂ =>
      simp only [runContractOpt, Option.bind_some]
      cases h1 : (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).run σ₁ with
      | none =>
        cases h2 : (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).run σ₂ with
        | none => trivial
        | some σ₂' =>
          have h1s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₁
          have h2s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂
          rw [h1] at h1s; rw [h2] at h2s; simp_all
      | some σ₁' =>
        cases h2 : (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).run σ₂ with
        | none =>
          have h1s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₁
          have h2s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂
          rw [h1] at h1s; rw [h2] at h2s; simp_all
        | some σ₂' =>
          have hkl1 := copyContract_keepsLocal R (.cta cfg.cta) cfg.accumC cfg.tileC σ₁ σ₁' h1
          have hkl2 := copyContract_keepsLocal R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂ σ₂' h2
          refine ⟨?_, ?_, ?_⟩
          · rw [congrArg DistState.numRanks hkl1, congrArg DistState.numRanks hkl2]; exact hag.1
          · rw [congrArg DistState.context hkl1, congrArg DistState.context hkl2]; exact hag.2.1
          · intro p hp
            by_cases hpw : p ∈ (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).writes σ₁
            · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hpw
              have hjb := mem_indices.1 hj
              rw [copyContract_read_expand (.cta cfg.cta) h1 hjb,
                  copyContract_read_expand (.cta cfg.cta) h2 hjb]
              have hsp : (cfg.accumC.addrAt (expand cfg.accumC.extents j)).space ≠
                  .shared cfg.cta := by
                simp [accumC, addrAt_space]
              rw [hag.2.2 _ hsp]
            · have hpw2 : p ∉ (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).writes σ₂ :=
                hpw
              rw [(copyContract_sound R (.cta cfg.cta) cfg.accumC cfg.tileC).frame h1 hpw,
                  (copyContract_sound R (.cta cfg.cta) cfg.accumC cfg.tileC).frame h2 hpw2]
              exact hag.2.2 p hp

/-- Unsigned (#102). Headline kernel theorem: for EVERY `numStages : Nat`, EVERY `numTiles : Nat`,
EVERY rounding model `R`, EVERY version-invariant GEMM support predicate (including
`supportConservative`), and EVERY initial `DistState σ`, the full `numStages`-pipelined A5 GEMM
kernel (`T.clear` → `T.Pipelined` K-loop → epilogue `T.copy`) agrees with the unpipelined
single-buffer serial GEMM kernel on success/failure and on every cell outside CTA `cfg.cta`'s
scratch shared memory (including `C_local` and global output `C`). -/
theorem pipelinedGemmKernel_eq_serialGemmKernel (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (hinv : SupportVersionInvariant support)
    (numTiles numStages : Nat) (σ : DistState) :
    OptAgreesOutsideShared cfg.cta
      (cfg.runPipelinedKernel R support numTiles numStages σ)
      (cfg.runSerialKernel R support numTiles σ) :=
  cfg.epilogue_copy_agrees R
    (cfg.pipelinedGemmLoop_eq_serialGemmLoop R support hinv numTiles numStages
      ((clearContract (.cta cfg.cta) cfg.accumC).run σ))

/-- Unsigned (#102). Direct global-output corollary: whenever the serial GEMM kernel succeeds in
state `σ_s`, the `numStages`-pipelined GEMM kernel also succeeds in a state `σ_p` with the exact
same value at every cell of global output `tileC` (and every non-shared cell), for ALL
`numStages : Nat`. -/
theorem pipelinedGemmKernel_output_eq_serial (cfg : GemmTileConfig) (R : RoundingModel)
    (support : GemmSupport) (hinv : SupportVersionInvariant support)
    (numTiles numStages : Nat) {σ σ_s : DistState}
    (hser : cfg.runSerialKernel R support numTiles σ = some σ_s) :
    ∃ σ_p, cfg.runPipelinedKernel R support numTiles numStages σ = some σ_p ∧
      (∀ p ∈ cfg.tileC.cells, σ_p.cell p = σ_s.cell p) ∧
      (∀ p ∈ cfg.accumC.cells, σ_p.cell p = σ_s.cell p) := by
  have hag := cfg.pipelinedGemmKernel_eq_serialGemmKernel R support hinv numTiles numStages σ
  rw [hser] at hag
  cases hp : cfg.runPipelinedKernel R support numTiles numStages σ with
  | none => rw [hp] at hag; cases hag
  | some σ_p =>
    rw [hp] at hag
    refine ⟨σ_p, rfl, ?_, ?_⟩
    · intro p hpC
      exact hag.2.2 p (by rw [Region.space_of_mem_cells hpC, cfg.tileC_global]; intro h; cases h)
    · intro p hpAcc
      exact hag.2.2 p (by rw [Region.space_of_mem_cells hpAcc]; simp [accumC])

end GemmTileConfig

/-! ### Part 5: Quoted TileLang GEMM and `LoopForm.erasePipelining` for all `num_stages` -/

/-- Unsigned (#102). Quoted TileLang pipelined GEMM (matching pinned `examples/gemm/example_gemm.py`
root 8, with `num_stages` as an outer parameter). -/
def quotedGemmPipelined : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
        T.copy(A[by * block_M, k * block_K], A_shared);
        T.copy(B[k * block_K, bx * block_N], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, C[by * block_M, bx * block_N])
    };
    return C
  }
}

/-- Unsigned (#102). Quoted TileLang serial GEMM: identical to `quotedGemmPipelined` with
`T.Serial` replacing `T.Pipelined(..., num_stages=num_stages)`. -/
def quotedGemmSerial : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      T.clear(C_local);
      for k in T.Serial(T.ceildiv(K, block_K)): {
        T.copy(A[by * block_M, k * block_K], A_shared);
        T.copy(B[k * block_K, bx * block_N], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, C[by * block_M, bx * block_N])
    };
    return C
  }
}

/-- Bind `quotedGemmPipelined` at symbolic `num_stages`, `block_M`, `block_N`, `block_K`. -/
def quotedGemmPipelinedAt (num_stages block_M block_N block_K : Nat) : Except String Program :=
  quotedGemmPipelined.bind
    [(`num_stages, .integer num_stages), (`block_M, .integer block_M),
     (`block_N, .integer block_N), (`block_K, .integer block_K)]

/-- Bind `quotedGemmSerial` at symbolic `block_M`, `block_N`, `block_K`. -/
def quotedGemmSerialAt (block_M block_N block_K : Nat) : Except String Program :=
  quotedGemmSerial.bind
    [(`block_M, .integer block_M), (`block_N, .integer block_N), (`block_K, .integer block_K)]

theorem quotedGemmPipelined_accepted : quotedGemmPipelined.accepted = true := by decide +kernel

theorem quotedGemmSerial_accepted : quotedGemmSerial.accepted = true := by decide +kernel

/-- Extract the top-level `for` loops inside the direct kernel launch and elaborate them via
`Statement.loopForm` (structurally recursive so it reduces symbolically on free `Nat` parameters). -/
def directKernelLoopForms (p : Program) : Except String (List LoopForm) :=
  match p.definition with
  | .direct f =>
    let loops := f.body.flatMap fun
      | .kernel _ _ body => body.filter fun | .loop .. => true | _ => false
      | _ => []
    loops.mapM Statement.loopForm
  | _ => .error "expected direct kernel"

/-- Unsigned (#102, Q1). Erasing pipelining (`LoopForm.erasePipelining`) on the elaborated loop of
the quoted pipelined GEMM yields the exact `LoopForm` list of the quoted serial GEMM, for EVERY
`num_stages block_M block_N block_K : Nat`. -/
theorem quotedGemm_erasePipelining_eq_serial (num_stages block_M block_N block_K : Nat) :
    ((quotedGemmPipelinedAt num_stages block_M block_N block_K).bind directKernelLoopForms).map
      (List.map LoopForm.erasePipelining) =
    (quotedGemmSerialAt block_M block_N block_K).bind directKernelLoopForms := rfl

/-- Unsigned (#102). The quoted GEMM loop body elaborates via `Statement.tileOp` to the exact
three tile-operator contracts `[T.copy, T.copy, T.gemm]` modelled by `GemmTileConfig.loopContract`,
for every `num_stages block_M block_N block_K : Nat`. -/
theorem quotedGemm_body_tileOps (num_stages block_M block_N block_K : Nat) :
    (((quotedGemmPipelinedAt num_stages block_M block_N block_K).bind directKernelLoopForms).bind
      (fun ls => (ls.flatMap (·.body)).mapM Statement.tileOp)).map (List.map (·.contract)) =
    .ok [`T.copy, `T.copy, `T.gemm] := rfl

/-! ### Part 6: Concrete non-vacuous A5 GEMM instance and dependent-pair `stage` negative examples -/

/-- Concrete 2×2 tiled GEMM configuration over `K = 4` (`blockM = blockN = blockK = 2`,
2 K-tiles, `fp16` inputs, `fp32` accumulator, CTA `⟨0, [0]⟩`). -/
def concreteGemmCfg : GemmTileConfig where
  cta := ⟨0, [0]⟩
  blockM := 2
  blockN := 2
  blockK := 2
  inputDType := .fp16
  accumDType := .fp32
  transA := false
  transB := false
  tileA k :=
    { base := ⟨.global 0, ⟨"A"⟩, k * 2⟩
      axes := [⟨2, 4⟩, ⟨2, 1⟩]
      dtype := .fp16 }
  tileB k :=
    { base := ⟨.global 0, ⟨"B"⟩, k * 4⟩
      axes := [⟨2, 2⟩, ⟨2, 1⟩]
      dtype := .fp16 }
  accumName := ⟨"C_local"⟩
  tileC :=
    { base := ⟨.global 0, ⟨"C"⟩, 0⟩
      axes := denseAxes [2, 2]
      dtype := .fp16 }
  tileA_global _ := rfl
  tileB_global _ := rfl
  tileC_global := rfl

/-- Initial `DistState` for `concreteGemmCfg`: all-ones `A` (`2 × 4` fp16), all-ones `B`
(`4 × 2` fp16), zero-initialized shared/fragment/output buffers. Every entry of `A * B` equals `4`. -/
noncomputable def concreteGemmInit : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space == .global 0 && p.region == ⟨"A"⟩ then ⟨.fp16, some 1⟩
      else if p.space == .global 0 && p.region == ⟨"B"⟩ then ⟨.fp16, some 1⟩
      else if p.space == .shared ⟨0, [0]⟩ then ⟨.fp16, some 0⟩
      else if p.space == .fragment ⟨0, [0]⟩ then ⟨.fp32, some 0⟩
      else ⟨.fp16, some 0⟩ }

/-- Exact (identity) rounding model used to evaluate concrete real-valued GEMM outputs cleanly. -/
abbrev exactRounding : RoundingModel := RoundingModel.triv

private theorem concreteGemm_clear_runs (σ : DistState) :
    ((clearContract (.cta concreteGemmCfg.cta) concreteGemmCfg.accumC).run σ).isSome = true := by
  have hpre : FillOk (.cta concreteGemmCfg.cta) concreteGemmCfg.accumC
      (MemCell.of concreteGemmCfg.accumC.dtype
        (VeriTile.Triton.BlockState.defaultCarrier concreteGemmCfg.accumC.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [concreteGemmCfg, GemmTileConfig.accumC, Accessible, Agent.within, Agent.cta?]
  simp [clearContract, fillContract, writeContract, Contract.run, hpre]

private theorem concreteGemm_copyA_admits (k v : Nat) :
    copyAdmits (.cta concreteGemmCfg.cta) (concreteGemmCfg.tileA k)
      (concreteGemmCfg.sharedA v) = true := by
  rw [show concreteGemmCfg.sharedA v =
      { concreteGemmCfg.sharedA 0 with
        base := { (concreteGemmCfg.sharedA 0).base with region := sharedAName v } } from rfl]
  rw [GemmTileConfig.copyAdmits_shared_rename concreteGemmCfg.cta (concreteGemmCfg.tileA k)
    (concreteGemmCfg.sharedA 0) rfl rfl (sharedAName v)]
  unfold copyAdmits
  have hdisj : (concreteGemmCfg.tileA k).addrs.all
      (fun p => !(concreteGemmCfg.sharedA 0).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    cases hc : (concreteGemmCfg.sharedA 0).addrs.contains p with
    | false => rfl
    | true =>
      have h1 : p.space = .global 0 := space_of_mem_addrs hp
      have h2 : p.space = .shared ⟨0, [0]⟩ := space_of_mem_addrs (List.contains_iff_mem.mp hc)
      rw [h1] at h2; cases h2
  rw [hdisj]
  simp only [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, Region.layout,
    copySpace, copyDTypes, isFragment, squeeze, copyIndices]
  decide

private theorem concreteGemm_copyB_admits (k v : Nat) :
    copyAdmits (.cta concreteGemmCfg.cta) (concreteGemmCfg.tileB k)
      (concreteGemmCfg.sharedB v) = true := by
  rw [show concreteGemmCfg.sharedB v =
      { concreteGemmCfg.sharedB 0 with
        base := { (concreteGemmCfg.sharedB 0).base with region := sharedBName v } } from rfl]
  rw [GemmTileConfig.copyAdmits_shared_rename concreteGemmCfg.cta (concreteGemmCfg.tileB k)
    (concreteGemmCfg.sharedB 0) rfl rfl (sharedBName v)]
  unfold copyAdmits
  have hdisj : (concreteGemmCfg.tileB k).addrs.all
      (fun p => !(concreteGemmCfg.sharedB 0).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    cases hc : (concreteGemmCfg.sharedB 0).addrs.contains p with
    | false => rfl
    | true =>
      have h1 : p.space = .global 0 := space_of_mem_addrs hp
      have h2 : p.space = .shared ⟨0, [0]⟩ := space_of_mem_addrs (List.contains_iff_mem.mp hc)
      rw [h1] at h2; cases h2
  rw [hdisj]
  simp only [concreteGemmCfg, GemmTileConfig.sharedB, Region.extents, Region.layout,
    copySpace, copyDTypes, isFragment, squeeze, copyIndices]
  decide

private theorem concreteGemm_gemm_admits (v : Nat) :
    gemmAdmits supportConservative (.cta concreteGemmCfg.cta)
      (concreteGemmCfg.sharedA v) (concreteGemmCfg.sharedB v) concreteGemmCfg.accumC
      (concreteGemmCfg.sharedA v).extents (concreteGemmCfg.sharedB v).extents
      concreteGemmCfg.accumC.extents false false = true := by
  change gemmAdmits supportConservative (.cta concreteGemmCfg.cta)
      (concreteGemmCfg.sharedA v) (concreteGemmCfg.sharedB v) concreteGemmCfg.accumC
      (concreteGemmCfg.sharedA v).extents (concreteGemmCfg.sharedB v).extents
      concreteGemmCfg.accumC.extents concreteGemmCfg.transA concreteGemmCfg.transB = true
  rw [GemmTileConfig.gemmAdmits_shared_rename concreteGemmCfg supportConservative
    supportConservative_versionInvariant v]
  decide

private theorem concreteGemm_epilogue_admits :
    copyAdmits (.cta concreteGemmCfg.cta) concreteGemmCfg.accumC concreteGemmCfg.tileC = true := by
  decide

/-- Unsigned (#102). Non-vacuity: for EVERY `numTiles : Nat`, EVERY `numStages : Nat`, EVERY
rounding model `R`, and EVERY initial `DistState σ`, both the serial and the `numStages`-pipelined
A5 GEMM kernel succeed (`isSome = true`, never `none`). -/
theorem concreteGemm_serial_succeeds (R : RoundingModel) (numTiles : Nat) (σ : DistState) :
    (concreteGemmCfg.runSerialKernel R supportConservative numTiles σ).isSome = true := by
  unfold GemmTileConfig.runSerialKernel
  have hcl := concreteGemm_clear_runs σ
  obtain ⟨σ₁, hσ₁⟩ := Option.isSome_iff_exists.1 hcl
  rw [hσ₁]
  have hloop : ∀ (l : List (Nat × Nat)) (s : DistState),
      (runSteps (concreteGemmCfg.loopStep R supportConservative 0) l (some s)).isSome = true := by
    intro l
    induction l with
    | nil => intro s; rfl
    | cons step rest ih =>
      intro s
      simp only [runSteps_cons, GemmTileConfig.loopStep, runContractOpt, Option.bind_some]
      rcases step with ⟨i, j⟩
      have hstep : ((concreteGemmCfg.loopContract R supportConservative 0 (i, j)).run s).isSome =
          true := by
        cases j with
        | zero =>
          rw [GemmTileConfig.loopContract, copyContract_run_isSome]
          exact concreteGemm_copyA_admits i 0
        | succ j' =>
          cases j' with
          | zero =>
            rw [GemmTileConfig.loopContract, copyContract_run_isSome]
            exact concreteGemm_copyB_admits i 0
          | succ _ =>
            simp only [GemmTileConfig.loopContract, gemmContract_run_isSome]
            exact concreteGemm_gemm_admits 0
      obtain ⟨s', hs'⟩ := Option.isSome_iff_exists.1 hstep
      rw [hs']
      exact ih s'
  obtain ⟨σ₂, hσ₂⟩ := Option.isSome_iff_exists.1 (hloop (serialSteps numTiles 3) σ₁)
  unfold GemmTileConfig.runSerialLoop
  dsimp only
  rw [hσ₂]
  simp only [runContractOpt, Option.bind_some, copyContract_run_isSome]
  exact concreteGemm_epilogue_admits

/-- Unsigned (#102). For EVERY `numTiles : Nat`, EVERY `numStages : Nat`, EVERY rounding model `R`,
and EVERY initial `DistState σ`, the `numStages`-pipelined A5 GEMM kernel succeeds AND agrees with
the serial GEMM kernel on every cell of `C` and `C_local`. -/
theorem concreteGemm_pipelined_eq_serial_succeeds (R : RoundingModel)
    (numTiles numStages : Nat) (σ : DistState) :
    ∃ σ_p σ_s,
      concreteGemmCfg.runPipelinedKernel R supportConservative numTiles numStages σ = some σ_p ∧
      concreteGemmCfg.runSerialKernel R supportConservative numTiles σ = some σ_s ∧
      (∀ p ∈ concreteGemmCfg.tileC.cells, σ_p.cell p = σ_s.cell p) ∧
      (∀ p ∈ concreteGemmCfg.accumC.cells, σ_p.cell p = σ_s.cell p) := by
  obtain ⟨σ_s, hser⟩ := Option.isSome_iff_exists.1 (concreteGemm_serial_succeeds R numTiles σ)
  obtain ⟨σ_p, hpip, hC, hAcc⟩ :=
    concreteGemmCfg.pipelinedGemmKernel_output_eq_serial R supportConservative
      supportConservative_versionInvariant numTiles numStages hser
  exact ⟨σ_p, σ_s, hpip, hser, hC, hAcc⟩

/-- Unsigned (#102). Concrete schedule check: at `numStages = 3` (matching root 8's
`num_stages = 3`) and `numTiles = 2`, the pipelined GEMM schedule genuinely reorders relative to
the serial schedule (running iteration 1's copies before iteration 0's `T.gemm`). -/
theorem gemm_stage3_reorders :
    pipelineSteps 2 3 GemmTileConfig.gemmOrder (GemmTileConfig.gemmStage 3) =
      [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)] ∧
    pipelineSteps 2 3 GemmTileConfig.gemmOrder (GemmTileConfig.gemmStage 3) ≠
      serialSteps 2 3 := by
  have hsched : pipelineSteps 2 3 GemmTileConfig.gemmOrder (GemmTileConfig.gemmStage 3) =
      [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)] := by
    have hs : serialSteps 2 3 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] := by decide
    have hperm : ([(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)] : List (Nat × Nat)).Perm
        (serialSteps 2 3) := by rw [hs]; decide
    exact (pipelineSteps_unique_of_validOrder
      (GemmTileConfig.gemmStageOrder_valid 3).1 hperm (by decide)).symm
  exact ⟨hsched, by rw [hsched]; decide⟩

/-- Schedule of the A5 GEMM negative example (`order = [0, 1, 2]`, `stage = [1, 1, 0]`):
`T.gemm` runs BEFORE the `T.copy` calls of its own iteration. -/
theorem gemm_stage110_schedule :
    pipelineSteps 2 3 [0, 1, 2] [1, 1, 0] =
      [(0, 2), (0, 0), (0, 1), (1, 2), (1, 0), (1, 1)] := by
  have hs : serialSteps 2 3 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] := by decide
  have hperm : ([(0, 2), (0, 0), (0, 1), (1, 2), (1, 0), (1, 1)] : List (Nat × Nat)).Perm
      (serialSteps 2 3) := by rw [hs]; decide
  exact (pipelineSteps_unique_of_validOrder (by decide) hperm (by decide)).symm

private theorem copyA_gemm_same_slot_not_commutes (numStages : Nat) :
    ¬ Commutes (concreteGemmCfg.loopStep exactRounding supportConservative numStages)
        (0, 2) (0, 0) := by
  intro hcomm
  -- Prepare a state where `B_shared` holds `1`s while `A_shared` holds `0`s so that
  -- `gemm` before `copy A` accumulates `0`, whereas `copy A` before `gemm` accumulates `2`.
  let s0 : DistState :=
    { concreteGemmInit with
      cell := fun p =>
        if p.space == .shared ⟨0, [0]⟩ && p.region == sharedBName (GemmTileConfig.slot numStages 0)
        then ⟨.fp16, some 1⟩
        else concreteGemmInit.cell p }
  have hst' := hcomm (some s0)
  have hcopyA_ok := concreteGemm_copyA_admits 0 (GemmTileConfig.slot numStages 0)
  have hgemm_ok := concreteGemm_gemm_admits (GemmTileConfig.slot numStages 0)
  let cA := concreteGemmCfg.loopContract exactRounding supportConservative numStages (0, 0)
  let cG := concreteGemmCfg.loopContract exactRounding supportConservative numStages (0, 2)
  have hcA_some : ∀ σ, (cA.run σ).isSome = true := fun σ => by
    simp only [cA, GemmTileConfig.loopContract, copyContract_run_isSome]
    exact hcopyA_ok
  have hcG_some : ∀ σ, (cG.run σ).isSome = true := fun σ => by
    simp only [cG, GemmTileConfig.loopContract, gemmContract_run_isSome]
    exact hgemm_ok
  obtain ⟨σA, hσA⟩ := Option.isSome_iff_exists.1 (hcA_some s0)
  obtain ⟨σAG, hσAG⟩ := Option.isSome_iff_exists.1 (hcG_some σA)
  obtain ⟨σG, hσG⟩ := Option.isSome_iff_exists.1 (hcG_some s0)
  obtain ⟨σGA, hσGA⟩ := Option.isSome_iff_exists.1 (hcA_some σG)
  change runContractOpt cG (runContractOpt cA (some s0)) =
      runContractOpt cA (runContractOpt cG (some s0)) at hst'
  simp only [runContractOpt, Option.bind_some, hσA, hσAG, hσG, hσGA, Option.some.injEq] at hst'
  -- Compare `C_local[0, 0]` in `σAG` (after `copy A` then `gemm`: `2`) vs `σGA` (after `gemm` then `copy A`: `0`).
  have hdims : gemmDims? (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0))
      (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0))
      concreteGemmCfg.accumC false false = some (2, 2, 2) := by
    rw [gemmDims?_eq_some]; simp [concreteGemmCfg, GemmTileConfig.sharedA,
      GemmTileConfig.sharedB, GemmTileConfig.accumC, Region.extents, denseAxes_extents]
  have hGA_frame : σGA.cell (concreteGemmCfg.accumC.addrAt [0, 0]) =
      σG.cell (concreteGemmCfg.accumC.addrAt [0, 0]) := by
    apply (copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hσGA
    intro hw
    have hm := copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ σG hw
    have hsp := Region.space_of_mem_cells hm
    simp [concreteGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA, addrAt_space] at hsp
  have hval_GA : σGA.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
    have hσG' : (gemmContract supportConservative (.cta concreteGemmCfg.cta)
        (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0))
        (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0)) concreteGemmCfg.accumC
        (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0)).extents
        (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0)).extents
        concreteGemmCfg.accumC.extents false false false).run s0 = some σG := hσG
    rw [hGA_frame, gemmContract_read hσG' hdims (by decide : 0 < 2) (by decide : 0 < 2)]
    have hC0 : s0.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
      simp [s0, concreteGemmInit, concreteGemmCfg, GemmTileConfig.accumC, addrAt_space]
    have hA0 : ∀ k < 2, s0.cell (gemmA (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0))
        false 0 k) = ⟨.fp16, some 0⟩ := by
      intro k _
      have hne : sharedAName (GemmTileConfig.slot numStages 0) ≠
          sharedBName (GemmTileConfig.slot numStages 0) := sharedAName_ne_sharedBName _ _
      simp [s0, concreteGemmInit, concreteGemmCfg, GemmTileConfig.sharedA, gemmA,
        Region.addrAt, hne]
    have hB0 : ∀ k < 2, s0.cell (gemmB (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0))
        false k 0) = ⟨.fp16, some 1⟩ := by
      intro k _
      simp [s0, concreteGemmCfg, GemmTileConfig.sharedB, gemmB, Region.addrAt]
    simp only [Bool.false_eq_true, ↓reduceIte, gemmDot,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    rw [hC0, hA0 0 (by decide), hA0 1 (by decide), hB0 0 (by decide), hB0 1 (by decide)]
    simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
      concreteGemmCfg, GemmTileConfig.accumC]
    have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
      fun _ _ => rfl
    have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
    have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
  have hval_AG : σAG.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 2⟩ := by
    have hσAG' : (gemmContract supportConservative (.cta concreteGemmCfg.cta)
        (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0))
        (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0)) concreteGemmCfg.accumC
        (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0)).extents
        (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0)).extents
        concreteGemmCfg.accumC.extents false false false).run σA = some σAG := hσAG
    have hσA' : (copyContract exactRounding (.cta concreteGemmCfg.cta)
        (concreteGemmCfg.tileA 0)
        (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0))).run s0 = some σA := hσA
    rw [gemmContract_read hσAG' hdims (by decide : 0 < 2) (by decide : 0 < 2)]
    have hfrA_C : σA.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
      rw [(copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hσA' (fun hw => by
        have hm := copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ s0 hw
        have hsp := Region.space_of_mem_cells hm
        simp [concreteGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA, addrAt_space] at hsp)]
      simp [s0, concreteGemmInit, concreteGemmCfg, GemmTileConfig.accumC, addrAt_space]
    have hfrA_B : ∀ k < 2,
        σA.cell (gemmB (concreteGemmCfg.sharedB (GemmTileConfig.slot numStages 0)) false k 0) =
          ⟨.fp16, some 1⟩ := by
      intro k _
      rw [(copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hσA' (fun hw => by
        have hm := copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ s0 hw
        have hreg := region_of_mem_cells hm
        exact sharedAName_ne_sharedBName _ _ hreg.symm)]
      simp [s0, concreteGemmCfg, GemmTileConfig.sharedB, gemmB, Region.addrAt]
    have hA1 : ∀ k < 2,
        σA.cell (gemmA (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0)) false 0 k) =
          ⟨.fp16, some 1⟩ := by
      intro k hk
      have hjb : inBounds [0, k] (squeeze (concreteGemmCfg.sharedA
          (GemmTileConfig.slot numStages 0)).extents) = true := by
        simp [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes_extents,
          squeeze, inBounds, hk]
      have hr := copyContract_read_expand (.cta concreteGemmCfg.cta) hσA' hjb
      have hexp : expand (concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0)).extents
          [0, k] = [0, k] := by
        simp [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes_extents, expand]
      have hexpS : expand (concreteGemmCfg.tileA 0).extents [0, k] = [0, k] := by
        simp [concreteGemmCfg, Region.extents, expand]
      rw [hexp, hexpS] at hr
      change σA.cell ((concreteGemmCfg.sharedA (GemmTileConfig.slot numStages 0)).addrAt [0, k]) = _
      rw [hr]
      have hs0A : s0.cell ((concreteGemmCfg.tileA 0).addrAt [0, k]) = ⟨.fp16, some 1⟩ := by
        simp [s0, concreteGemmInit, concreteGemmCfg, Region.addrAt]
      rw [hs0A]
      simp [copyCell, concreteGemmCfg, GemmTileConfig.sharedA, floatDType?, readFloat,
        Expr.storeCell, exactRounding, MemCell.readAs, MemCell.of,
        VeriTile.Triton.FloatDType.ofWithBot, VeriTile.Triton.FloatDType.toWithBot,
        VeriTile.Triton.RoundingModel.storeValue, VeriTile.Triton.FloatDType.storeValue,
        VeriTile.Triton.FloatDType.ofReal]
    simp only [Bool.false_eq_true, ↓reduceIte, gemmDot,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    rw [hfrA_C, hA1 0 (by decide), hA1 1 (by decide), hfrA_B 0 (by decide), hfrA_B 1 (by decide)]
    simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
      concreteGemmCfg, GemmTileConfig.accumC]
    have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
      fun _ _ => rfl
    have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
    have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
  have hcellEq := congrArg (fun σ => σ.cell (concreteGemmCfg.accumC.addrAt [0, 0])) hst'
  dsimp only at hcellEq
  rw [hval_AG, hval_GA] at hcellEq
  have h20 : (2 : ℝ) = 0 := Option.some.inj (congrArg realValue hcellEq)
  norm_num at h20

/-- Unsigned (#102). Real A5 GEMM negative example: `stage = [1, 1, 0]` (with source-valid
`order = [0, 1, 2]`) delays `T.copy` behind `T.gemm` and FAILS the commutation obligation of
`pipelineSteps_eq_serial` / `pipelineStepsChecked_eq_serial` for EVERY `numStages : Nat` (even
with multi-version shared buffers, because `(0, 2)` and `(0, 0)` share iteration 0). -/
theorem gemm_stage110_fails_obligation (numStages : Nat) :
    ValidStageOrder 3 [0, 1, 2] [1, 1, 0] ∧
    ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 3 [0, 1, 2] [1, 1, 0]) →
      [y, x].Sublist (serialSteps 2 3) →
      Commutes (concreteGemmCfg.loopStep exactRounding supportConservative numStages) x y := by
  refine ⟨by decide, fun h => ?_⟩
  have hc := h (0, 2) (0, 0) (by rw [gemm_stage110_schedule]; decide) (by decide)
  exact copyA_gemm_same_slot_not_commutes numStages hc

/-- Unsigned (#102). Single-buffer A5 GEMM negative example: with `numStages = 1` (single shared
buffer), `stage = [0, 0, 1]` reorders iteration 1's `T.copy(A)` before iteration 0's `T.gemm`
and fails the commutation obligation on `DistState`. -/
theorem gemm_singleBuf_stage001_fails_obligation :
    ValidStageOrder 3 [0, 1, 2] [0, 0, 1] ∧
    ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 3 [0, 1, 2] [0, 0, 1]) →
      [y, x].Sublist (serialSteps 2 3) →
      Commutes (concreteGemmCfg.loopStep exactRounding supportConservative 1) x y := by
  have hsched : pipelineSteps 2 3 [0, 1, 2] [0, 0, 1] =
      [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)] := by
    have hs : serialSteps 2 3 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] := by decide
    have hperm : ([(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)] : List (Nat × Nat)).Perm
        (serialSteps 2 3) := by rw [hs]; decide
    exact (pipelineSteps_unique_of_validOrder (by decide) hperm (by decide)).symm
  refine ⟨by decide, fun h => ?_⟩
  have hcomm := h (1, 0) (0, 2) (by rw [hsched]; decide) (by decide)
  -- Use a state where `tileA 1` holds `1`s, `A_shared` holds `0`s, `B_shared` holds `1`s:
  -- running `copy A(1)` before `gemm(0)` overwrites the single `A_shared` with `1`s (`C[0,0] = 2`),
  -- whereas running `gemm(0)` before `copy A(1)` reads `0`s (`C[0,0] = 0`).
  let s0 : DistState :=
    { concreteGemmInit with
      cell := fun p =>
        if p.space == .shared ⟨0, [0]⟩ && p.region == sharedBName 0 then ⟨.fp16, some 1⟩
        else concreteGemmInit.cell p }
  have hst := hcomm (some s0)
  let cA1 := concreteGemmCfg.loopContract exactRounding supportConservative 1 (1, 0)
  let cG0 := concreteGemmCfg.loopContract exactRounding supportConservative 1 (0, 2)
  have hcA1_some : ∀ σ, (cA1.run σ).isSome = true := fun σ => by
    simp only [cA1, GemmTileConfig.loopContract, copyContract_run_isSome]
    exact concreteGemm_copyA_admits 1 0
  have hcG0_some : ∀ σ, (cG0.run σ).isSome = true := fun σ => by
    simp only [cG0, GemmTileConfig.loopContract, gemmContract_run_isSome]
    exact concreteGemm_gemm_admits 0
  obtain ⟨σG, hσG⟩ := Option.isSome_iff_exists.1 (hcG0_some s0)
  obtain ⟨σGA, hσGA⟩ := Option.isSome_iff_exists.1 (hcA1_some σG)
  obtain ⟨σA, hσA⟩ := Option.isSome_iff_exists.1 (hcA1_some s0)
  obtain ⟨σAG, hσAG⟩ := Option.isSome_iff_exists.1 (hcG0_some σA)
  change runContractOpt cA1 (runContractOpt cG0 (some s0)) =
      runContractOpt cG0 (runContractOpt cA1 (some s0)) at hst
  simp only [runContractOpt, Option.bind_some, hσG, hσGA, hσA, hσAG, Option.some.injEq] at hst
  have hdims : gemmDims? (concreteGemmCfg.sharedA 0) (concreteGemmCfg.sharedB 0)
      concreteGemmCfg.accumC false false = some (2, 2, 2) := by
    rw [gemmDims?_eq_some]; simp [concreteGemmCfg, GemmTileConfig.sharedA,
      GemmTileConfig.sharedB, GemmTileConfig.accumC, Region.extents, denseAxes_extents]
  have hGA_frame : σGA.cell (concreteGemmCfg.accumC.addrAt [0, 0]) =
      σG.cell (concreteGemmCfg.accumC.addrAt [0, 0]) := by
    apply (copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hσGA
    intro hw
    have hm := copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ σG hw
    have hsp := Region.space_of_mem_cells hm
    simp [concreteGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA, addrAt_space] at hsp
  have hval_GA : σGA.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
    have hσG' : (gemmContract supportConservative (.cta concreteGemmCfg.cta)
        (concreteGemmCfg.sharedA 0) (concreteGemmCfg.sharedB 0) concreteGemmCfg.accumC
        (concreteGemmCfg.sharedA 0).extents (concreteGemmCfg.sharedB 0).extents
        concreteGemmCfg.accumC.extents false false false).run s0 = some σG := hσG
    rw [hGA_frame, gemmContract_read hσG' hdims (by decide : 0 < 2) (by decide : 0 < 2)]
    have hC0 : s0.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
      simp [s0, concreteGemmInit, concreteGemmCfg, GemmTileConfig.accumC, addrAt_space]
    have hA0 : ∀ k < 2, s0.cell (gemmA (concreteGemmCfg.sharedA 0) false 0 k) = ⟨.fp16, some 0⟩ := by
      intro k _
      have hne : sharedAName 0 ≠ sharedBName 0 := sharedAName_ne_sharedBName 0 0
      simp [s0, concreteGemmInit, concreteGemmCfg, GemmTileConfig.sharedA, gemmA,
        Region.addrAt, hne]
    have hB0 : ∀ k < 2, s0.cell (gemmB (concreteGemmCfg.sharedB 0) false k 0) = ⟨.fp16, some 1⟩ := by
      intro k _
      simp [s0, concreteGemmCfg, GemmTileConfig.sharedB, gemmB, Region.addrAt]
    simp only [Bool.false_eq_true, ↓reduceIte, gemmDot,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    rw [hC0, hA0 0 (by decide), hA0 1 (by decide), hB0 0 (by decide), hB0 1 (by decide)]
    simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
      concreteGemmCfg, GemmTileConfig.accumC]
    have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
      fun _ _ => rfl
    have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
    have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
  have hval_AG : σAG.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 2⟩ := by
    have hσAG' : (gemmContract supportConservative (.cta concreteGemmCfg.cta)
        (concreteGemmCfg.sharedA 0) (concreteGemmCfg.sharedB 0) concreteGemmCfg.accumC
        (concreteGemmCfg.sharedA 0).extents (concreteGemmCfg.sharedB 0).extents
        concreteGemmCfg.accumC.extents false false false).run σA = some σAG := hσAG
    have hσA' : (copyContract exactRounding (.cta concreteGemmCfg.cta)
        (concreteGemmCfg.tileA 1) (concreteGemmCfg.sharedA 0)).run s0 = some σA := hσA
    rw [gemmContract_read hσAG' hdims (by decide : 0 < 2) (by decide : 0 < 2)]
    have hfrA_C : σA.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
      rw [(copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hσA' (fun hw => by
        have hm := copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ s0 hw
        have hsp := Region.space_of_mem_cells hm
        simp [concreteGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA, addrAt_space] at hsp)]
      simp [s0, concreteGemmInit, concreteGemmCfg, GemmTileConfig.accumC, addrAt_space]
    have hfrA_B : ∀ k < 2,
        σA.cell (gemmB (concreteGemmCfg.sharedB 0) false k 0) = ⟨.fp16, some 1⟩ := by
      intro k _
      rw [(copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hσA' (fun hw => by
        have hm := copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ s0 hw
        have hreg := region_of_mem_cells hm
        exact sharedAName_ne_sharedBName 0 0 hreg.symm)]
      simp [s0, concreteGemmCfg, GemmTileConfig.sharedB, gemmB, Region.addrAt]
    have hA1 : ∀ k < 2,
        σA.cell (gemmA (concreteGemmCfg.sharedA 0) false 0 k) = ⟨.fp16, some 1⟩ := by
      intro k hk
      have hjb : inBounds [0, k] (squeeze (concreteGemmCfg.sharedA 0).extents) = true := by
        simp [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes_extents,
          squeeze, inBounds, hk]
      have hr := copyContract_read_expand (.cta concreteGemmCfg.cta) hσA' hjb
      have hexp : expand (concreteGemmCfg.sharedA 0).extents [0, k] = [0, k] := by
        simp [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes_extents, expand]
      have hexpS : expand (concreteGemmCfg.tileA 1).extents [0, k] = [0, k] := by
        simp [concreteGemmCfg, Region.extents, expand]
      rw [hexp, hexpS] at hr
      change σA.cell ((concreteGemmCfg.sharedA 0).addrAt [0, k]) = _
      rw [hr]
      have hs0A : s0.cell ((concreteGemmCfg.tileA 1).addrAt [0, k]) = ⟨.fp16, some 1⟩ := by
        simp [s0, concreteGemmInit, concreteGemmCfg, Region.addrAt]
      rw [hs0A]
      simp [copyCell, concreteGemmCfg, GemmTileConfig.sharedA, floatDType?, readFloat,
        Expr.storeCell, exactRounding, MemCell.readAs, MemCell.of,
        VeriTile.Triton.FloatDType.ofWithBot, VeriTile.Triton.FloatDType.toWithBot,
        VeriTile.Triton.RoundingModel.storeValue, VeriTile.Triton.FloatDType.storeValue,
        VeriTile.Triton.FloatDType.ofReal]
    simp only [Bool.false_eq_true, ↓reduceIte, gemmDot,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    rw [hfrA_C, hA1 0 (by decide), hA1 1 (by decide), hfrA_B 0 (by decide), hfrA_B 1 (by decide)]
    simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
      concreteGemmCfg, GemmTileConfig.accumC]
    have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
      fun _ _ => rfl
    have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
    have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
  have hcellEq := congrArg (fun σ => σ.cell (concreteGemmCfg.accumC.addrAt [0, 0])) hst
  dsimp only at hcellEq
  rw [hval_GA, hval_AG] at hcellEq
  have h02 : (0 : ℝ) = 2 := Option.some.inj (congrArg realValue hcellEq)
  norm_num at h02

end VeriTile.TileLang.EraseGemm
