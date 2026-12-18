import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.equiv.nanogpt_fusion.Frames
import bench.nanogpt.gelu.triton.Grid

/-!
# Whole-Grid Equivalence and Negative Controls for nanoGPT Fusion (V3.9 / #257)

Proves exact whole-grid equivalence between two-pass non-fused nanoGPT pipelines
and single-pass fused matmul-epilogue kernels for two pairs from the K-N.1 map:

1. **Pair 1 (`MLP.c_fc` → `nn.GELU()`):**
   - `pair1_twoPass_equiv_fused`: `AllOrdersSucceed`, `BlocksIndependent`, exact
     whole-grid output-set equivalence `TwoPassOutput ↔ GridOutput` across
     arbitrary independent legal `BlockOrder` schedules of pass 1
     (`matrixGrid rows outputs`) and pass 2 (`flatGrid rows outputs`) versus
     the single-pass fused kernel (`matrixGrid rows outputs`), plus frame
     preservation.
   - `pair1_ordinary_launch_equiv`: whole-grid `Kernel.GridLaunchedOrdinary`
     existence, cell-for-cell agreement, direct link to `Linear.forward` and
     exact-erf `GELU.forward` (`linearGeluSpec`), and frame preservation.
   - `pair1_twoPass_links_upstream_gelu_grid`: explicitly invokes
     `VeriTile.Bench.NanoGPT.GELU.Triton.forward_grid` on the intermediate state.

2. **Pair 2 (`c_proj` → Residual Add at `dropout = 0.0`, `Block.forward`):**
   - `pair2_twoPass_equiv_fused`: `AllOrdersSucceed`, `BlocksIndependent`, and
     exact `TwoPassOutput ↔ GridOutput` over arbitrary independent block orders.
   - `pair2_ordinary_launch_equiv`: whole-grid `Kernel.GridLaunchedOrdinary`
     existence, cell-for-cell agreement, direct link to `linearResidualSpec`
     (`res + Linear.forward x w bias`), and frame preservation.

3. **Three Load-Bearing Negative Controls:**
   - `neg_pair1_dropped_gelu_not_equiv`: dropping the GELU epilogue fails
     equivalence against both `fusedLinearGeluAlg` and the two-pass pipeline on
     a concrete non-degenerate 2×2×2 witness.
   - `neg_pair2_dropped_residual_not_equiv`: dropping the residual add epilogue
     fails equivalence against both `fusedLinearResidualAlg` and the two-pass
     pipeline on a concrete non-degenerate 2×2×2 witness.
   - `neg_pair1_tanh_gelu_not_equiv`: substituting the cubic-tanh GELU epilogue
     fails whole-grid equivalence against exact-erf Linear → GELU on the
     explicit concrete counterexample state `tanhCounterexampleState`
     (`z₀ = 7`), alongside `GELU.pytorch_tanh_not_exact`.
-/

namespace VeriTile.Bench.Equiv.NanoGPTFusion

open VeriTile.Triton
open VeriTile.Equiv
open VeriTile.NanoGPT.Linear
open VeriTile.Bench.NanoGPT.GELU

noncomputable section

/-! ## Whole-grid two-pass relations -/

/-- Whole-grid output of two sequential kernel launches (`k1` on `g1` followed by
`k2` on `g2`), each executed in an arbitrary independent legal `BlockOrder`,
with memory threaded from pass 1 to pass 2. -/
def TwoPassOutput (R : RoundingModel) (k1 k2 : AlgKernel) (g1 g2 : Grid)
    (s : BlockState) (observe : Mem → O) (out : O) : Prop :=
  ∃ (o1 : BlockOrder (.grid g1)) (o2 : BlockOrder (.grid g2)) (s1 s2 : BlockState),
    runPartition R k1 o1 s = some s1 ∧
    runPartition R k2 o2 { s with mem := s1.mem } = some s2 ∧
    observe s2.mem = out

/-- Whole-grid sequential composition of two ordinary grid launches
(`Kernel.GridLaunchedOrdinary`). -/
def TwoPassOrdinaryLaunch (k1 k2 : AlgKernel) (g1 g2 : Grid)
    (s sFinal : BlockState) : Prop :=
  ∃ sMid,
    Nonempty (Kernel.GridLaunchedOrdinary k1 g1 s sMid) ∧
    Nonempty (Kernel.GridLaunchedOrdinary k2 g2 sMid sFinal)

/-! ## Expected output tables -/

def expectedLinearGeluMatrix (rows inputs outputs block : Nat) (addBias : Bool) (mem : Mem) :
    Fin rows → Fin outputs → MemCell :=
  fun r c => MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (linearVal mem inputs block addBias r.val c.val))

def expectedLinearNoGeluMatrix (rows inputs outputs block : Nat) (addBias : Bool) (mem : Mem) :
    Fin rows → Fin outputs → MemCell :=
  fun r c => MemCell.real (linearVal mem inputs block addBias r.val c.val)

def expectedLinearTanhGeluMatrix (rows inputs outputs block : Nat) (addBias : Bool) (mem : Mem) :
    Fin rows → Fin outputs → MemCell :=
  fun r c => MemCell.real (VeriTile.Examples.approxGeLUScalar (linearVal mem inputs block addBias r.val c.val))

def expectedLinearResidualMatrix (rows inputs outputs block : Nat) (addBias : Bool) (mem : Mem) :
    Fin rows → Fin outputs → MemCell :=
  fun r c => MemCell.real (readCell mem ⟨"res"⟩ (r.val * outputs + c.val) +
    linearVal mem inputs block addBias r.val c.val)

private theorem readCell_of_mem_real {mem : Mem} {reg : RegionName} {off : Nat} {v : ℝ}
    (h : mem reg off = MemCell.real v) :
    readCell mem reg off = v := by
  unfold readCell BlockState.readMem
  simp only [h]
  rfl

private theorem memCell_real_inj {a b : ℝ} (h : MemCell.real a = MemCell.real b) : a = b := by
  have h1 : (MemCell.real a).readAs .real = (MemCell.real b).readAs .real :=
    congrArg (fun c => c.readAs .real) h
  exact Option.some.inj (Option.some.inj h1)

/-! ## Deterministic output characterizations -/

theorem fusedLinearGelu_gridOutput_iff (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (out : Fin rows → Fin outputs → MemCell) :
    GridOutput .triv (fusedLinearGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      out = expectedLinearGeluMatrix rows inputs outputs block addBias s.mem := by
  constructor
  · rintro ⟨o, f, hf, rfl⟩
    have hmem := (fusedLinearGelu_runPartition_mem rows inputs outputs block addBias s o hf).1
    funext r c
    exact hmem r c
  · rintro rfl
    obtain ⟨f, hf⟩ := fusedLinearGelu_allOrders rows inputs outputs block addBias s
      (BlockOrder.canonical (matrixGrid rows outputs))
    refine ⟨BlockOrder.canonical (matrixGrid rows outputs), f, hf, ?_⟩
    funext r c
    exact (fusedLinearGelu_runPartition_mem rows inputs outputs block addBias s _ hf).1 r c

theorem fusedLinearNoGelu_gridOutput_iff (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (out : Fin rows → Fin outputs → MemCell) :
    GridOutput .triv (fusedLinearNoGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      out = expectedLinearNoGeluMatrix rows inputs outputs block addBias s.mem := by
  constructor
  · rintro ⟨o, f, hf, rfl⟩
    have hmem := (fusedLinearNoGelu_runPartition_mem rows inputs outputs block addBias s o hf).1
    funext r c
    exact hmem r c
  · rintro rfl
    obtain ⟨f, hf⟩ := fusedLinearNoGelu_allOrders rows inputs outputs block addBias s
      (BlockOrder.canonical (matrixGrid rows outputs))
    refine ⟨BlockOrder.canonical (matrixGrid rows outputs), f, hf, ?_⟩
    funext r c
    exact (fusedLinearNoGelu_runPartition_mem rows inputs outputs block addBias s _ hf).1 r c

theorem fusedLinearTanhGelu_gridOutput_iff (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (out : Fin rows → Fin outputs → MemCell) :
    GridOutput .triv (fusedLinearTanhGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      out = expectedLinearTanhGeluMatrix rows inputs outputs block addBias s.mem := by
  constructor
  · rintro ⟨o, f, hf, rfl⟩
    have hmem := (fusedLinearTanhGelu_runPartition_mem rows inputs outputs block addBias s o hf).1
    funext r c
    exact hmem r c
  · rintro rfl
    obtain ⟨f, hf⟩ := fusedLinearTanhGelu_allOrders rows inputs outputs block addBias s
      (BlockOrder.canonical (matrixGrid rows outputs))
    refine ⟨BlockOrder.canonical (matrixGrid rows outputs), f, hf, ?_⟩
    funext r c
    exact (fusedLinearTanhGelu_runPartition_mem rows inputs outputs block addBias s _ hf).1 r c

theorem fusedLinearResidual_gridOutput_iff (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (out : Fin rows → Fin outputs → MemCell) :
    GridOutput .triv (fusedLinearResidualAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      out = expectedLinearResidualMatrix rows inputs outputs block addBias s.mem := by
  constructor
  · rintro ⟨o, f, hf, rfl⟩
    have hmem := (fusedLinearResidual_runPartition_mem rows inputs outputs block addBias s o hf).1
    funext r c
    exact hmem r c
  · rintro rfl
    obtain ⟨f, hf⟩ := fusedLinearResidual_allOrders rows inputs outputs block addBias s
      (BlockOrder.canonical (matrixGrid rows outputs))
    refine ⟨BlockOrder.canonical (matrixGrid rows outputs), f, hf, ?_⟩
    funext r c
    exact (fusedLinearResidual_runPartition_mem rows inputs outputs block addBias s _ hf).1 r c

theorem pair1_twoPassOutput_iff (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (out : Fin rows → Fin outputs → MemCell) :
    TwoPassOutput .triv (linearToScratchAlg inputs outputs block addBias) geluPassAlg
      (matrixGrid rows outputs) (flatGrid rows outputs) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      out = expectedLinearGeluMatrix rows inputs outputs block addBias s.mem := by
  constructor
  · rintro ⟨o1, o2, s1, s2, hs1, hs2, rfl⟩
    have h1 := (linearToScratch_runPartition_mem rows inputs outputs block addBias s o1 hs1).1
    have h2 := (geluPass_runPartition_mem rows outputs { s with mem := s1.mem } o2 hs2).1
    funext r c
    have hz : readCell s1.mem ⟨"z"⟩ (r.val * outputs + c.val) =
        linearVal s.mem inputs block addBias r.val c.val :=
      readCell_of_mem_real (h1 r c)
    simpa [observeMatrix, expectedLinearGeluMatrix, pairToFlat, hz] using h2 (pairToFlat r c)
  · rintro rfl
    obtain ⟨s1, hs1⟩ := linearToScratch_allOrders rows inputs outputs block addBias s
      (BlockOrder.canonical (matrixGrid rows outputs))
    obtain ⟨s2, hs2⟩ := geluPass_allOrders rows outputs { s with mem := s1.mem }
      (BlockOrder.canonical (flatGrid rows outputs))
    refine ⟨_, _, s1, s2, hs1, hs2, ?_⟩
    have h1 := (linearToScratch_runPartition_mem rows inputs outputs block addBias s _ hs1).1
    have h2 := (geluPass_runPartition_mem rows outputs { s with mem := s1.mem } _ hs2).1
    funext r c
    have hz : readCell s1.mem ⟨"z"⟩ (r.val * outputs + c.val) =
        linearVal s.mem inputs block addBias r.val c.val :=
      readCell_of_mem_real (h1 r c)
    simpa [observeMatrix, expectedLinearGeluMatrix, pairToFlat, hz] using h2 (pairToFlat r c)

theorem pair2_twoPassOutput_iff (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (out : Fin rows → Fin outputs → MemCell) :
    TwoPassOutput .triv (linearToScratchAlg inputs outputs block addBias) residualAddPassAlg
      (matrixGrid rows outputs) (flatGrid rows outputs) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      out = expectedLinearResidualMatrix rows inputs outputs block addBias s.mem := by
  constructor
  · rintro ⟨o1, o2, s1, s2, hs1, hs2, rfl⟩
    have h1 := linearToScratch_runPartition_mem rows inputs outputs block addBias s o1 hs1
    have h2 := (residualAddPass_runPartition_mem rows outputs { s with mem := s1.mem } o2 hs2).1
    funext r c
    have hz : readCell s1.mem ⟨"z"⟩ (r.val * outputs + c.val) =
        linearVal s.mem inputs block addBias r.val c.val :=
      readCell_of_mem_real (h1.1 r c)
    have hres_cell : s1.mem ⟨"res"⟩ (r.val * outputs + c.val) =
        s.mem ⟨"res"⟩ (r.val * outputs + c.val) :=
      h1.2 ⟨"res"⟩ (r.val * outputs + c.val) (Or.inl (by decide))
    have hres : readCell s1.mem ⟨"res"⟩ (r.val * outputs + c.val) =
        readCell s.mem ⟨"res"⟩ (r.val * outputs + c.val) := by
      simp [readCell, BlockState.readMem, hres_cell]
    simpa [observeMatrix, expectedLinearResidualMatrix, pairToFlat, hz, hres] using
      h2 (pairToFlat r c)
  · rintro rfl
    obtain ⟨s1, hs1⟩ := linearToScratch_allOrders rows inputs outputs block addBias s
      (BlockOrder.canonical (matrixGrid rows outputs))
    obtain ⟨s2, hs2⟩ := residualAddPass_allOrders rows outputs { s with mem := s1.mem }
      (BlockOrder.canonical (flatGrid rows outputs))
    refine ⟨_, _, s1, s2, hs1, hs2, ?_⟩
    have h1 := linearToScratch_runPartition_mem rows inputs outputs block addBias s _ hs1
    have h2 := (residualAddPass_runPartition_mem rows outputs { s with mem := s1.mem } _ hs2).1
    funext r c
    have hz : readCell s1.mem ⟨"z"⟩ (r.val * outputs + c.val) =
        linearVal s.mem inputs block addBias r.val c.val :=
      readCell_of_mem_real (h1.1 r c)
    have hres_cell : s1.mem ⟨"res"⟩ (r.val * outputs + c.val) =
        s.mem ⟨"res"⟩ (r.val * outputs + c.val) :=
      h1.2 ⟨"res"⟩ (r.val * outputs + c.val) (Or.inl (by decide))
    have hres : readCell s1.mem ⟨"res"⟩ (r.val * outputs + c.val) =
        readCell s.mem ⟨"res"⟩ (r.val * outputs + c.val) := by
      simp [readCell, BlockState.readMem, hres_cell]
    simpa [observeMatrix, expectedLinearResidualMatrix, pairToFlat, hz, hres] using
      h2 (pairToFlat r c)

/-! ## Headline Equivalence Theorems: Pair 1 (Linear → exact-erf GELU ≡ Fused Linear+GELU) -/

/-- **Headline Pair 1 (V3.9 / #257):** Whole-grid equivalence between the two-pass
non-fused pipeline (`linearToScratch` on `matrixGrid rows outputs` → `geluPass`
on `flatGrid rows outputs`) and the single-pass fused matmul-epilogue kernel
(`fusedLinearGelu` on `matrixGrid rows outputs`), including all-orders totality,
block independence, exact output-set equivalence over every legal schedule, and
exact frame preservation outside `"y"` (and `"z"` for two-pass). -/
theorem pair1_twoPass_equiv_fused (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    AllOrdersSucceed .triv (linearToScratchAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s ∧
    (∀ s1, AllOrdersSucceed .triv geluPassAlg (.grid (flatGrid rows outputs)) s1) ∧
    AllOrdersSucceed .triv (fusedLinearGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s ∧
    BlocksIndependent .triv (linearToScratchAlg inputs outputs block addBias) s
      (.grid (matrixGrid rows outputs)) ∧
    (∀ s1, BlocksIndependent .triv geluPassAlg s1 (.grid (flatGrid rows outputs))) ∧
    BlocksIndependent .triv (fusedLinearGeluAlg inputs outputs block addBias) s
      (.grid (matrixGrid rows outputs)) ∧
    (∀ out,
      TwoPassOutput .triv (linearToScratchAlg inputs outputs block addBias) geluPassAlg
        (matrixGrid rows outputs) (flatGrid rows outputs) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      GridOutput .triv (fusedLinearGeluAlg inputs outputs block addBias)
        (.grid (matrixGrid rows outputs)) s (observeMatrix ⟨"y"⟩ rows outputs) out) := by
  refine ⟨linearToScratch_allOrders rows inputs outputs block addBias s,
    fun s1 => geluPass_allOrders rows outputs s1,
    fusedLinearGelu_allOrders rows inputs outputs block addBias s,
    (linearToScratchFrame_independent rows inputs outputs block addBias s).blocks,
    fun s1 => (geluPassFrame_independent rows outputs s1).blocks,
    (fusedLinearGeluFrame_independent rows inputs outputs block addBias s).blocks,
    fun out => (pair1_twoPassOutput_iff rows inputs outputs block addBias s out).trans
      (fusedLinearGelu_gridOutput_iff rows inputs outputs block addBias s out).symm⟩

/-- **Headline Pair 1 (`GridLaunchedOrdinary` + nanoGPT specs):** Whole-grid
ordinary launch equivalence linking both the two-pass pipeline and the fused
kernel directly to `VeriTile.NanoGPT.Linear.forward` and exact-erf
`VeriTile.Bench.NanoGPT.GELU.forward` (`linearGeluSpec`), with full frame
preservation (including untouched scratch `"z"` for the fused kernel). -/
theorem pair1_ordinary_launch_equiv {rows inputs outputs : Nat} (block : Nat)
    (s : BlockState) (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (cover : inputs ≤ block)
    (hx : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"x"⟩ x)
    (hw : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"w"⟩ w)
    (hb : VeriTile.NanoGPT.Linear.Triton.BiasLoaded s bias) :
    (∃ sTwoPass, TwoPassOrdinaryLaunch
      (linearToScratchAlg inputs outputs block bias.isSome) geluPassAlg
      (matrixGrid rows outputs) (flatGrid rows outputs) s sTwoPass) ∧
    (∃ sFused, Nonempty (Kernel.GridLaunchedOrdinary
      (fusedLinearGeluAlg inputs outputs block bias.isSome) (matrixGrid rows outputs) s sFused)) ∧
    (∀ sTwoPass sFused,
      TwoPassOrdinaryLaunch (linearToScratchAlg inputs outputs block bias.isSome) geluPassAlg
        (matrixGrid rows outputs) (flatGrid rows outputs) s sTwoPass →
      Kernel.GridLaunchedOrdinary (fusedLinearGeluAlg inputs outputs block bias.isSome)
        (matrixGrid rows outputs) s sFused →
      (∀ r : Fin rows, ∀ o : Fin outputs,
        sTwoPass.mem ⟨"y"⟩ (r.val * outputs + o.val) =
          sFused.mem ⟨"y"⟩ (r.val * outputs + o.val)) ∧
      (∀ r : Fin rows, ∀ o : Fin outputs,
        sFused.mem ⟨"y"⟩ (r.val * outputs + o.val) =
          MemCell.real (linearGeluSpec x w bias r o)) ∧
      (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → sFused.mem reg n = s.mem reg n) ∧
      (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → (reg ≠ ⟨"z"⟩ ∨ rows * outputs ≤ n) →
        sTwoPass.mem reg n = s.mem reg n)) := by
  have hPass1 := pointwise_ordinary_launch (linearToScratchAlg inputs outputs block bias.isSome)
    (matrixGrid rows outputs) s ⟨"z"⟩ matrixOffset
    (fun m p => linearVal m inputs block bias.isSome (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun p => by simpa [matrixOffset] using linearToScratch_exec inputs outputs block bias.isSome (s.withGridIndex p))
    matrixOffset_injective
  have hPass2 : ∀ sMid : BlockState,
      (∃ final, Nonempty (Kernel.GridLaunchedOrdinary geluPassAlg (flatGrid rows outputs) sMid final)) ∧
      ∀ sFinal, Kernel.GridLaunchedOrdinary geluPassAlg (flatGrid rows outputs) sMid sFinal →
        (∀ p : GridIndex (flatGrid rows outputs),
          sFinal.mem ⟨"y"⟩ (flatOffset p) =
            MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (readCell sMid.mem ⟨"z"⟩ (flatOffset p)))) ∧
        (∀ r n, (∀ p : GridIndex (flatGrid rows outputs), (r, n) ≠ (⟨"y"⟩, flatOffset p)) →
          sFinal.mem r n = sMid.mem r n) := fun sMid =>
    pointwise_ordinary_launch geluPassAlg (flatGrid rows outputs) sMid ⟨"y"⟩ flatOffset
      (fun m p => VeriTile.Bench.NanoGPT.GELU.forward (readCell m ⟨"z"⟩ (flatOffset p)))
      (fun p => by simpa [flatOffset] using geluPass_exec (sMid.withGridIndex p))
      flatOffset_injective
  have hFused := pointwise_ordinary_launch (fusedLinearGeluAlg inputs outputs block bias.isSome)
    (matrixGrid rows outputs) s ⟨"y"⟩ matrixOffset
    (fun m p => VeriTile.Bench.NanoGPT.GELU.forward
      (linearVal m inputs block bias.isSome (p (0 : Fin 2)).val (p (1 : Fin 2)).val))
    (fun p => by simpa [matrixOffset] using fusedLinearGelu_exec inputs outputs block bias.isSome (s.withGridIndex p))
    matrixOffset_injective
  obtain ⟨sMid0, hMid0⟩ := hPass1.1
  obtain ⟨sTwo0, hTwo0⟩ := (hPass2 sMid0).1
  refine ⟨⟨sTwo0, sMid0, hMid0, hTwo0⟩, hFused.1, ?_⟩
  rintro sTwoPass sFused ⟨sMid, ⟨hL1⟩, ⟨hL2⟩⟩ hLF
  obtain ⟨hMidVal, hMidFrame⟩ := hPass1.2 sMid hL1
  obtain ⟨hTwoVal, hTwoFrame⟩ := (hPass2 sMid).2 sTwoPass hL2
  obtain ⟨hFusedVal, hFusedFrame⟩ := hFused.2 sFused hLF
  have hFusedSpec : ∀ (r : Fin rows) (o : Fin outputs),
      sFused.mem ⟨"y"⟩ (r.val * outputs + o.val) = MemCell.real (linearGeluSpec x w bias r o) := by
    intro r o
    have h := hFusedVal (matrixIdx r o)
    simpa [linearGeluSpec, linearVal_eq_forward s x w bias block cover hx hw hb r o] using h
  refine ⟨?_, hFusedSpec, ?_, ?_⟩
  · intro r o
    have hz : readCell sMid.mem ⟨"z"⟩ (r.val * outputs + o.val) =
        linearVal s.mem inputs block bias.isSome r.val o.val :=
      readCell_of_mem_real (by simpa using hMidVal (matrixIdx r o))
    have h2 := hTwoVal (flatIdx (pairToFlat r o))
    rw [hFusedSpec r o]
    simpa [pairToFlat, hz, linearGeluSpec,
      linearVal_eq_forward s x w bias block cover hx hw hb r o] using h2
  · intro reg n hout
    apply hFusedFrame reg n
    intro p hp
    rcases hout with hreg | hn
    · exact hreg (congrArg Prod.fst hp)
    · have hlt := matrixOffset_lt p
      have hEq := congrArg Prod.snd hp
      omega
  · intro reg n houtY houtZ
    have h2 : sTwoPass.mem reg n = sMid.mem reg n := by
      apply hTwoFrame reg n
      intro p hp
      rcases houtY with hreg | hn
      · exact hreg (congrArg Prod.fst hp)
      · have hlt : flatOffset p < rows * outputs := (p (0 : Fin 1)).isLt
        have hEq := congrArg Prod.snd hp
        omega
    have h1 : sMid.mem reg n = s.mem reg n := by
      apply hMidFrame reg n
      intro p hp
      rcases houtZ with hreg | hn
      · exact hreg (congrArg Prod.fst hp)
      · have hlt := matrixOffset_lt p
        have hEq := congrArg Prod.snd hp
        omega
    exact h2.trans h1

/-- Explicit bridge showing Pair 1 pass 2 directly satisfies the upstream
`VeriTile.Bench.NanoGPT.GELU.Triton.forward_grid` theorem on any intermediate
state `sMid` produced by pass 1. -/
theorem pair1_twoPass_links_upstream_gelu_grid {rows inputs outputs : Nat} (block : Nat)
    (s sMid : BlockState) (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (cover : inputs ≤ block)
    (hx : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"x"⟩ x)
    (hw : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"w"⟩ w)
    (hb : VeriTile.NanoGPT.Linear.Triton.BiasLoaded s bias)
    (hMid : Kernel.GridLaunchedOrdinary (linearToScratchAlg inputs outputs block bias.isSome)
      (matrixGrid rows outputs) s sMid) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary geluPassAlg (flatGrid rows outputs) sMid final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary geluPassAlg (flatGrid rows outputs) sMid sFinal →
      (∀ r : Fin rows, ∀ o : Fin outputs,
        sFinal.mem ⟨"y"⟩ (r.val * outputs + o.val) =
          MemCell.of .real (some (linearGeluSpec x w bias r o))) ∧
      (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → sFinal.mem reg n = sMid.mem reg n) := by
  let zs : Fin (rows * outputs) → ℝ := fun j =>
    VeriTile.NanoGPT.Linear.forward x w bias
      ⟨j.val / outputs, Nat.div_lt_of_lt_mul (lt_of_lt_of_eq j.isLt (Nat.mul_comm rows outputs))⟩
      ⟨j.val % outputs, Nat.mod_lt j.val (Nat.pos_of_ne_zero (fun h0 => by
        have := j.isLt; simp [h0] at this))⟩
  have hPass1 := (pointwise_ordinary_launch (linearToScratchAlg inputs outputs block bias.isSome)
    (matrixGrid rows outputs) s ⟨"z"⟩ matrixOffset
    (fun m p => linearVal m inputs block bias.isSome (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun p => by simpa [matrixOffset] using linearToScratch_exec inputs outputs block bias.isSome (s.withGridIndex p))
    matrixOffset_injective).2 sMid hMid
  have hzs : ∀ j : Fin (rows * outputs), sMid.readMemValue .real ⟨"z"⟩ j.val = some (zs j) := by
    intro j
    have houtPos : 0 < outputs := Nat.pos_of_ne_zero fun h0 => by
      have := j.isLt; simp [h0] at this
    let r : Fin rows := ⟨j.val / outputs, Nat.div_lt_of_lt_mul (lt_of_lt_of_eq j.isLt (Nat.mul_comm rows outputs))⟩
    let o : Fin outputs := ⟨j.val % outputs, Nat.mod_lt j.val houtPos⟩
    have hdiv : r.val * outputs + o.val = j.val := by
      have := Nat.div_add_mod j.val outputs
      simpa [r, o, Nat.mul_comm] using this
    have hcell := hPass1.1 (matrixIdx r o)
    rw [matrixOffset_matrixIdx, hdiv, matrixIdx_0, matrixIdx_1,
      linearVal_eq_forward s x w bias block cover hx hw hb r o] at hcell
    rw [BlockState.readMemValue_real]
    congr 1
    exact readCell_of_mem_real hcell
  obtain ⟨hex, hall⟩ :=
    VeriTile.Bench.NanoGPT.GELU.Triton.forward_grid ⟨"z"⟩ ⟨"y"⟩ (rows * outputs) sMid zs hzs
  refine ⟨hex, fun sFinal hL => ?_⟩
  obtain ⟨hmem, _, hframe⟩ := hall sFinal hL
  refine ⟨fun r o => ?_, hframe⟩
  have hlt := (pairToFlat r o).isLt
  have houtPos : 0 < outputs := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hlt
  have h := hmem (pairToFlat r o)
  have hdiv : (r.val * outputs + o.val) / outputs = r.val := by
    rw [Nat.mul_comm r.val outputs, Nat.mul_add_div houtPos, Nat.div_eq_of_lt o.isLt, Nat.add_zero]
  have hmod : (r.val * outputs + o.val) % outputs = o.val := by
    rw [Nat.mul_comm r.val outputs, Nat.mul_add_mod, Nat.mod_eq_of_lt o.isLt]
  have hzs_eq : zs (pairToFlat r o) = VeriTile.NanoGPT.Linear.forward x w bias r o := by
    dsimp only [zs, pairToFlat]
    congr 1
    · exact Fin.ext hdiv
    · exact Fin.ext hmod
  rw [hzs_eq] at h
  simpa only [pairToFlat, linearGeluSpec] using h

/-! ## Headline Equivalence Theorems: Pair 2 (Linear → Residual Add (`dropout = 0.0`) ≡ Fused Linear+Residual) -/

/-- **Headline Pair 2 (V3.9 / #257):** Whole-grid equivalence between the two-pass
non-fused pipeline (`linearToScratch` on `matrixGrid rows outputs` → `residualAddPass`
on `flatGrid rows outputs`, modeling nanoGPT `Block.forward` with `dropout = 0.0`)
and the single-pass fused matmul-epilogue kernel (`fusedLinearResidual` on
`matrixGrid rows outputs`), including all-orders totality, block independence,
and exact output-set equivalence `TwoPassOutput ↔ GridOutput`. -/
theorem pair2_twoPass_equiv_fused (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    AllOrdersSucceed .triv (linearToScratchAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s ∧
    (∀ s1, AllOrdersSucceed .triv residualAddPassAlg (.grid (flatGrid rows outputs)) s1) ∧
    AllOrdersSucceed .triv (fusedLinearResidualAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s ∧
    BlocksIndependent .triv (linearToScratchAlg inputs outputs block addBias) s
      (.grid (matrixGrid rows outputs)) ∧
    (∀ s1, BlocksIndependent .triv residualAddPassAlg s1 (.grid (flatGrid rows outputs))) ∧
    BlocksIndependent .triv (fusedLinearResidualAlg inputs outputs block addBias) s
      (.grid (matrixGrid rows outputs)) ∧
    (∀ out,
      TwoPassOutput .triv (linearToScratchAlg inputs outputs block addBias) residualAddPassAlg
        (matrixGrid rows outputs) (flatGrid rows outputs) s (observeMatrix ⟨"y"⟩ rows outputs) out ↔
      GridOutput .triv (fusedLinearResidualAlg inputs outputs block addBias)
        (.grid (matrixGrid rows outputs)) s (observeMatrix ⟨"y"⟩ rows outputs) out) := by
  refine ⟨linearToScratch_allOrders rows inputs outputs block addBias s,
    fun s1 => residualAddPass_allOrders rows outputs s1,
    fusedLinearResidual_allOrders rows inputs outputs block addBias s,
    (linearToScratchFrame_independent rows inputs outputs block addBias s).blocks,
    fun s1 => (residualAddPassFrame_independent rows outputs s1).blocks,
    (fusedLinearResidualFrame_independent rows inputs outputs block addBias s).blocks,
    fun out => (pair2_twoPassOutput_iff rows inputs outputs block addBias s out).trans
      (fusedLinearResidual_gridOutput_iff rows inputs outputs block addBias s out).symm⟩

/-- **Headline Pair 2 (`GridLaunchedOrdinary` + nanoGPT specs):** Whole-grid
ordinary launch equivalence linking both the two-pass pipeline and the fused
kernel directly to `linearResidualSpec` (`res r o + Linear.forward x w bias r o`),
with full frame preservation (including untouched scratch `"z"` for the fused kernel). -/
theorem pair2_ordinary_launch_equiv {rows inputs outputs : Nat} (block : Nat)
    (s : BlockState) (res : Matrix rows outputs) (x : Matrix rows inputs)
    (w : Matrix outputs inputs) (bias : Option (Fin outputs → ℝ)) (cover : inputs ≤ block)
    (hres : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"res"⟩ res)
    (hx : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"x"⟩ x)
    (hw : VeriTile.NanoGPT.Linear.Triton.Loaded s ⟨"w"⟩ w)
    (hb : VeriTile.NanoGPT.Linear.Triton.BiasLoaded s bias) :
    (∃ sTwoPass, TwoPassOrdinaryLaunch
      (linearToScratchAlg inputs outputs block bias.isSome) residualAddPassAlg
      (matrixGrid rows outputs) (flatGrid rows outputs) s sTwoPass) ∧
    (∃ sFused, Nonempty (Kernel.GridLaunchedOrdinary
      (fusedLinearResidualAlg inputs outputs block bias.isSome) (matrixGrid rows outputs) s sFused)) ∧
    (∀ sTwoPass sFused,
      TwoPassOrdinaryLaunch (linearToScratchAlg inputs outputs block bias.isSome) residualAddPassAlg
        (matrixGrid rows outputs) (flatGrid rows outputs) s sTwoPass →
      Kernel.GridLaunchedOrdinary (fusedLinearResidualAlg inputs outputs block bias.isSome)
        (matrixGrid rows outputs) s sFused →
      (∀ r : Fin rows, ∀ o : Fin outputs,
        sTwoPass.mem ⟨"y"⟩ (r.val * outputs + o.val) =
          sFused.mem ⟨"y"⟩ (r.val * outputs + o.val)) ∧
      (∀ r : Fin rows, ∀ o : Fin outputs,
        sFused.mem ⟨"y"⟩ (r.val * outputs + o.val) =
          MemCell.real (linearResidualSpec res x w bias r o)) ∧
      (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → sFused.mem reg n = s.mem reg n) ∧
      (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → (reg ≠ ⟨"z"⟩ ∨ rows * outputs ≤ n) →
        sTwoPass.mem reg n = s.mem reg n)) := by
  have hPass1 := pointwise_ordinary_launch (linearToScratchAlg inputs outputs block bias.isSome)
    (matrixGrid rows outputs) s ⟨"z"⟩ matrixOffset
    (fun m p => linearVal m inputs block bias.isSome (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun p => by simpa [matrixOffset] using linearToScratch_exec inputs outputs block bias.isSome (s.withGridIndex p))
    matrixOffset_injective
  have hPass2 : ∀ sMid : BlockState,
      (∃ final, Nonempty (Kernel.GridLaunchedOrdinary residualAddPassAlg (flatGrid rows outputs) sMid final)) ∧
      ∀ sFinal, Kernel.GridLaunchedOrdinary residualAddPassAlg (flatGrid rows outputs) sMid sFinal →
        (∀ p : GridIndex (flatGrid rows outputs),
          sFinal.mem ⟨"y"⟩ (flatOffset p) =
            MemCell.real (readCell sMid.mem ⟨"res"⟩ (flatOffset p) + readCell sMid.mem ⟨"z"⟩ (flatOffset p))) ∧
        (∀ r n, (∀ p : GridIndex (flatGrid rows outputs), (r, n) ≠ (⟨"y"⟩, flatOffset p)) →
          sFinal.mem r n = sMid.mem r n) := fun sMid =>
    pointwise_ordinary_launch residualAddPassAlg (flatGrid rows outputs) sMid ⟨"y"⟩ flatOffset
      (fun m p => readCell m ⟨"res"⟩ (flatOffset p) + readCell m ⟨"z"⟩ (flatOffset p))
      (fun p => by simpa [flatOffset] using residualAddPass_exec (sMid.withGridIndex p))
      flatOffset_injective
  have hFused := pointwise_ordinary_launch (fusedLinearResidualAlg inputs outputs block bias.isSome)
    (matrixGrid rows outputs) s ⟨"y"⟩ matrixOffset
    (fun m p => readCell m ⟨"res"⟩ (matrixOffset p) +
      linearVal m inputs block bias.isSome (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun p => by simpa [matrixOffset] using fusedLinearResidual_exec inputs outputs block bias.isSome (s.withGridIndex p))
    matrixOffset_injective
  obtain ⟨sMid0, hMid0⟩ := hPass1.1
  obtain ⟨sTwo0, hTwo0⟩ := (hPass2 sMid0).1
  refine ⟨⟨sTwo0, sMid0, hMid0, hTwo0⟩, hFused.1, ?_⟩
  rintro sTwoPass sFused ⟨sMid, ⟨hL1⟩, ⟨hL2⟩⟩ hLF
  obtain ⟨hMidVal, hMidFrame⟩ := hPass1.2 sMid hL1
  obtain ⟨hTwoVal, hTwoFrame⟩ := (hPass2 sMid).2 sTwoPass hL2
  obtain ⟨hFusedVal, hFusedFrame⟩ := hFused.2 sFused hLF
  have hFusedSpec : ∀ (r : Fin rows) (o : Fin outputs),
      sFused.mem ⟨"y"⟩ (r.val * outputs + o.val) = MemCell.real (linearResidualSpec res x w bias r o) := by
    intro r o
    have h := hFusedVal (matrixIdx r o)
    have hr := hres r o
    simpa [linearResidualSpec, readCell_eq_readMem, hr,
      linearVal_eq_forward s x w bias block cover hx hw hb r o] using h
  refine ⟨?_, hFusedSpec, ?_, ?_⟩
  · intro r o
    have hz : readCell sMid.mem ⟨"z"⟩ (r.val * outputs + o.val) =
        linearVal s.mem inputs block bias.isSome r.val o.val :=
      readCell_of_mem_real (by simpa using hMidVal (matrixIdx r o))
    have hresMid : sMid.mem ⟨"res"⟩ (r.val * outputs + o.val) = s.mem ⟨"res"⟩ (r.val * outputs + o.val) :=
      hMidFrame ⟨"res"⟩ (r.val * outputs + o.val) (fun p hp => (by decide : (⟨"res"⟩ : RegionName) ≠ ⟨"z"⟩) (congrArg Prod.fst hp))
    have hr : readCell sMid.mem ⟨"res"⟩ (r.val * outputs + o.val) = res r o := by
      have := hres r o
      simpa [readCell, BlockState.readMem, hresMid] using this
    have h2 := hTwoVal (flatIdx (pairToFlat r o))
    rw [hFusedSpec r o]
    simpa [pairToFlat, hz, hr, linearResidualSpec,
      linearVal_eq_forward s x w bias block cover hx hw hb r o] using h2
  · intro reg n hout
    apply hFusedFrame reg n
    intro p hp
    rcases hout with hreg | hn
    · exact hreg (congrArg Prod.fst hp)
    · have hlt := matrixOffset_lt p
      have hEq := congrArg Prod.snd hp
      omega
  · intro reg n houtY houtZ
    have h2 : sTwoPass.mem reg n = sMid.mem reg n := by
      apply hTwoFrame reg n
      intro p hp
      rcases houtY with hreg | hn
      · exact hreg (congrArg Prod.fst hp)
      · have hlt : flatOffset p < rows * outputs := (p (0 : Fin 1)).isLt
        have hEq := congrArg Prod.snd hp
        omega
    have h1 : sMid.mem reg n = s.mem reg n := by
      apply hMidFrame reg n
      intro p hp
      rcases houtZ with hreg | hn
      · exact hreg (congrArg Prod.fst hp)
      · have hlt := matrixOffset_lt p
        have hEq := congrArg Prod.snd hp
        omega
    exact h2.trans h1

/-! ## Concrete 2×2×2 Witness State and Load-Bearing Negative Controls -/

/-- Concrete 2×2 input matrix `X = [[1, 2], [-1, 1]]` (exact in all float dtypes). -/
def witnessX : Matrix 2 2 := ![![1, 2], ![-1, 1]]

/-- Concrete 2×2 weight matrix `W = [[1, -1], [2, 1]]` (exact in all float dtypes). -/
def witnessW : Matrix 2 2 := ![![1, -1], ![2, 1]]

/-- Concrete length-2 bias vector `b = [0, 1]`. -/
def witnessB : Fin 2 → ℝ := ![0, 1]

/-- Concrete 2×2 residual matrix `R = [[5, -2], [3, 4]]`. -/
def witnessRes : Matrix 2 2 := ![![5, -2], ![3, 4]]

/-- Concrete 2×2×2 initial `BlockState` with non-zero untouched exterior
sentinels (`"y"[4] = 99`, `"z"[0] = 77`, `"other"[0] = 42`). -/
def witnessState : BlockState :=
  { (default : BlockState) with
    mem := fun reg off =>
      if reg = ⟨"x"⟩ then
        if off = 0 then MemCell.real 1
        else if off = 1 then MemCell.real 2
        else if off = 2 then MemCell.real (-1)
        else if off = 3 then MemCell.real 1
        else MemCell.real 0
      else if reg = ⟨"w"⟩ then
        if off = 0 then MemCell.real 1
        else if off = 1 then MemCell.real (-1)
        else if off = 2 then MemCell.real 2
        else if off = 3 then MemCell.real 1
        else MemCell.real 0
      else if reg = ⟨"b"⟩ then
        if off = 0 then MemCell.real 0
        else if off = 1 then MemCell.real 1
        else MemCell.real 0
      else if reg = ⟨"res"⟩ then
        if off = 0 then MemCell.real 5
        else if off = 1 then MemCell.real (-2)
        else if off = 2 then MemCell.real 3
        else if off = 3 then MemCell.real 4
        else MemCell.real 0
      else if reg = ⟨"y"⟩ ∧ off = 4 then MemCell.real 99
      else if reg = ⟨"z"⟩ ∧ off = 0 then MemCell.real 77
      else if reg = ⟨"other"⟩ ∧ off = 0 then MemCell.real 42
      else MemCell.real 0 }

theorem witnessState_loadedX : VeriTile.NanoGPT.Linear.Triton.Loaded witnessState ⟨"x"⟩ witnessX := by
  intro i j
  fin_cases i <;> fin_cases j <;> simp [witnessState, witnessX, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]

theorem witnessState_loadedW : VeriTile.NanoGPT.Linear.Triton.Loaded witnessState ⟨"w"⟩ witnessW := by
  intro i j
  fin_cases i <;> fin_cases j <;> simp [witnessState, witnessW, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]

theorem witnessState_loadedB : VeriTile.NanoGPT.Linear.Triton.BiasLoaded witnessState (some witnessB) := by
  rintro b h o
  injection h with h
  subst h
  fin_cases o <;> simp [witnessState, witnessB, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]

theorem witnessState_loadedRes : VeriTile.NanoGPT.Linear.Triton.Loaded witnessState ⟨"res"⟩ witnessRes := by
  intro i j
  fin_cases i <;> fin_cases j <;> simp [witnessState, witnessRes, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]

private theorem gelu_neg_one_ne_neg_one : VeriTile.Bench.NanoGPT.GELU.forward (-1) ≠ -1 := by
  rw [VeriTile.Bench.NanoGPT.GELU.forward_eq, VeriTile.Bench.NanoGPT.GELU.normalCdf]
  have hpos : (0 : ℝ) ≤ 1 / Real.sqrt 2 := by positivity
  have h01 := VeriTile.Math.realErf_mem_unitInterval_of_nonneg hpos
  have hneg : VeriTile.Math.realErf (-1 / Real.sqrt 2) = -VeriTile.Math.realErf (1 / Real.sqrt 2) := by
    rw [neg_div, VeriTile.Math.realErf_neg]
  rw [hneg]
  linarith

/-- **Negative Control 1 (Dropped GELU epilogue):** On the concrete 2×2×2 witness
`witnessState`, cell `(0, 0)` has pre-activation `z = -1`, where
`GELU.forward (-1) ≠ -1`. Thus dropping the GELU epilogue (`fusedLinearNoGeluAlg`)
breaks both `GridEquiv` against `fusedLinearGeluAlg` and whole-grid equivalence
against the two-pass Linear → exact-erf GELU pipeline. -/
theorem neg_pair1_dropped_gelu_not_equiv :
    ¬ GridEquiv .triv (fusedLinearGeluAlg 2 2 2 Bool.true) (fusedLinearNoGeluAlg 2 2 2 Bool.true)
      (.grid (matrixGrid 2 2)) (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) ∧
    ¬ (∀ out,
      TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState (observeMatrix ⟨"y"⟩ 2 2) out ↔
      GridOutput .triv (fusedLinearNoGeluAlg 2 2 2 Bool.true)
        (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) out) := by
  let outG := expectedLinearGeluMatrix 2 2 2 2 Bool.true witnessState.mem
  have hG : GridOutput .triv (fusedLinearGeluAlg 2 2 2 Bool.true) (.grid (matrixGrid 2 2))
      witnessState (observeMatrix ⟨"y"⟩ 2 2) outG :=
    (fusedLinearGelu_gridOutput_iff 2 2 2 2 Bool.true witnessState outG).mpr rfl
  have hTwo : TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
      (matrixGrid 2 2) (flatGrid 2 2) witnessState (observeMatrix ⟨"y"⟩ 2 2) outG :=
    (pair1_twoPassOutput_iff 2 2 2 2 Bool.true witnessState outG).mpr rfl
  have hz00 : linearVal witnessState.mem 2 2 Bool.true 0 0 = -1 := by
    have h := linearVal_eq_forward witnessState witnessX witnessW (some witnessB) 2 (by decide)
      witnessState_loadedX witnessState_loadedW witnessState_loadedB ⟨0, by decide⟩ ⟨0, by decide⟩
    norm_num [VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  have hne : outG ≠ expectedLinearNoGeluMatrix 2 2 2 2 Bool.true witnessState.mem := by
    intro hEq
    have hcell := congrFun (congrFun hEq ⟨0, by decide⟩) ⟨0, by decide⟩
    simp only [outG, expectedLinearGeluMatrix, expectedLinearNoGeluMatrix, hz00] at hcell
    exact gelu_neg_one_ne_neg_one (memCell_real_inj hcell)
  constructor
  · intro hEq
    exact hne ((fusedLinearNoGelu_gridOutput_iff 2 2 2 2 Bool.true witnessState outG).mp ((hEq outG).mp hG))
  · intro hEq
    exact hne ((fusedLinearNoGelu_gridOutput_iff 2 2 2 2 Bool.true witnessState outG).mp ((hEq outG).mp hTwo))

/-- **Negative Control 2 (Dropped Residual Add epilogue):** On the concrete 2×2×2
witness `witnessState`, cell `(0, 0)` has `res = 5` and `linear = -1`, so
Linear+Residual outputs `4` while dropped-residual outputs `-1 ≠ 4`. Thus
dropping the residual add epilogue (`fusedLinearNoResidualAlg`) breaks both
`GridEquiv` against `fusedLinearResidualAlg` and whole-grid equivalence against
the two-pass Linear → Residual Add pipeline. -/
theorem neg_pair2_dropped_residual_not_equiv :
    ¬ GridEquiv .triv (fusedLinearResidualAlg 2 2 2 Bool.true) (fusedLinearNoResidualAlg 2 2 2 Bool.true)
      (.grid (matrixGrid 2 2)) (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) ∧
    ¬ (∀ out,
      TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) residualAddPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState (observeMatrix ⟨"y"⟩ 2 2) out ↔
      GridOutput .triv (fusedLinearNoResidualAlg 2 2 2 Bool.true)
        (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) out) := by
  let outR := expectedLinearResidualMatrix 2 2 2 2 Bool.true witnessState.mem
  have hR : GridOutput .triv (fusedLinearResidualAlg 2 2 2 Bool.true) (.grid (matrixGrid 2 2))
      witnessState (observeMatrix ⟨"y"⟩ 2 2) outR :=
    (fusedLinearResidual_gridOutput_iff 2 2 2 2 Bool.true witnessState outR).mpr rfl
  have hTwo : TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) residualAddPassAlg
      (matrixGrid 2 2) (flatGrid 2 2) witnessState (observeMatrix ⟨"y"⟩ 2 2) outR :=
    (pair2_twoPassOutput_iff 2 2 2 2 Bool.true witnessState outR).mpr rfl
  have hz00 : linearVal witnessState.mem 2 2 Bool.true 0 0 = -1 := by
    have h := linearVal_eq_forward witnessState witnessX witnessW (some witnessB) 2 (by decide)
      witnessState_loadedX witnessState_loadedW witnessState_loadedB ⟨0, by decide⟩ ⟨0, by decide⟩
    norm_num [VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  have hres00 : readCell witnessState.mem ⟨"res"⟩ 0 = 5 := by
    simp [readCell, witnessState, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]
  have hne : outR ≠ expectedLinearNoGeluMatrix 2 2 2 2 Bool.true witnessState.mem := by
    intro hEq
    have hcell := congrFun (congrFun hEq ⟨0, by decide⟩) ⟨0, by decide⟩
    simp only [outR, expectedLinearResidualMatrix, expectedLinearNoGeluMatrix, hz00, hres00,
      Nat.zero_mul, Nat.add_zero] at hcell
    have hval := memCell_real_inj hcell
    norm_num at hval
  constructor
  · intro hEq
    exact hne ((fusedLinearNoGelu_gridOutput_iff 2 2 2 2 Bool.true witnessState outR).mp ((hEq outR).mp hR))
  · intro hEq
    exact hne ((fusedLinearNoGelu_gridOutput_iff 2 2 2 2 Bool.true witnessState outR).mp ((hEq outR).mp hTwo))

/-- Parameterized 2×2×2 state feeding scalar `z₀` into cell `(0, 0)` of the
Linear pre-activation (`X = [[z₀, 0], [0, 1]]`, `W = I₂`, `b = [0, 0]`). -/
def diagInputState (z0 : ℝ) : BlockState :=
  { (default : BlockState) with
    mem := fun reg off =>
      if reg = ⟨"x"⟩ then
        if off = 0 then MemCell.real z0
        else if off = 3 then MemCell.real 1
        else MemCell.real 0
      else if reg = ⟨"w"⟩ then
        if off = 0 then MemCell.real 1
        else if off = 3 then MemCell.real 1
        else MemCell.real 0
      else MemCell.real 0 }

/-- Concrete 2×2×2 counterexample state feeding `z₀ = 7` into cell `(0, 0)` of
the Linear pre-activation (`X = [[7, 0], [0, 1]]`, `W = I₂`, `b = [0, 0]`). At
`z₀ = 7`, `approxGeLUScalar 7 ≠ GELU.forward 7` because `1 - tanh u` decays
cubically (`< 2 * exp(-35.6)`) whereas `1 - realErf (7 / √2)` decays quadratically
(`> (1 / 2) * exp(-31)`). -/
def tanhCounterexampleState : BlockState := diagInputState 7

private theorem approxGeLUScalar_seven_ne_forward :
    VeriTile.Examples.approxGeLUScalar 7 ≠ VeriTile.Bench.NanoGPT.GELU.forward 7 := by
  rw [VeriTile.Bench.NanoGPT.GELU.approxGeLUScalar_eq_tanhApprox]
  intro hEq
  set c : ℝ := 7978845608028654 / 10000000000000000
  set k : ℝ := 44715 / 1000000
  set u : ℝ := c * (7 + k * (7 : ℝ) ^ 3)
  set y : ℝ := 7 / Real.sqrt 2
  have hTeq : Real.tanh u = VeriTile.Math.realErf y := by
    change 1 / 2 * 7 * (1 + Real.tanh u) = 1 / 2 * 7 * (1 + VeriTile.Math.realErf y) at hEq
    exact add_left_cancel (mul_left_cancel₀ (by norm_num : (1 / 2 : ℝ) * 7 ≠ 0) hEq)
  have hu_gt : (178 : ℝ) / 10 < u := by
    dsimp only [u, c, k]
    norm_num
  have htanh_gap : 1 - Real.tanh u < 2 * Real.exp (-((356 : ℝ) / 10)) := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have hpos : (0 : ℝ) < Real.exp u + Real.exp (-u) := by positivity
    have hstep1 : 1 - (Real.exp u - Real.exp (-u)) / 2 / ((Real.exp u + Real.exp (-u)) / 2) =
        2 * Real.exp (-u) / (Real.exp u + Real.exp (-u)) := by
      field_simp [hpos.ne']
      ring
    rw [hstep1]
    have hlt_den : Real.exp u < Real.exp u + Real.exp (-u) := by linarith [Real.exp_pos (-u)]
    have hstep2 : 2 * Real.exp (-u) / (Real.exp u + Real.exp (-u)) < 2 * Real.exp (-u) / Real.exp u :=
      div_lt_div_of_pos_left (by positivity) (Real.exp_pos u) hlt_den
    have hstep3 : 2 * Real.exp (-u) / Real.exp u = 2 * Real.exp (-(2 * u)) := by
      rw [mul_div_assoc, ← Real.exp_sub]
      congr 2; ring
    have hstep4 : Real.exp (-(2 * u)) < Real.exp (-((356 : ℝ) / 10)) :=
      Real.exp_lt_exp.mpr (by linarith)
    linarith
  have hy_pos : 0 < y := div_pos (by norm_num) (Real.sqrt_pos.mpr (by norm_num))
  have hsqrt2_gt : (14 : ℝ) / 10 < Real.sqrt 2 := by
    rw [Real.lt_sqrt (by norm_num)]
    norm_num
  have hy_lt5 : y < 5 := by
    dsimp only [y]
    rw [div_lt_iff₀ (Real.sqrt_pos.mpr (by norm_num))]
    linarith
  have herf_gap : (1 / 2 : ℝ) * Real.exp (-31) < 1 - VeriTile.Math.realErf y := by
    rw [VeriTile.Math.one_sub_realErf_eq hy_pos.le]
    have hsub : Set.Ioc y (y + 1 / 2) ⊆ Set.Ioi y := fun _ ht => ht.1
    have hmono1 : ∫ t in Set.Ioc y (y + 1 / 2), VeriTile.Math.gaussianKernel t ≤
        ∫ t in Set.Ioi y, VeriTile.Math.gaussianKernel t :=
      MeasureTheory.setIntegral_mono_set
        (VeriTile.Math.integrableOn_gaussianKernel_Ioi y)
        (Filter.Eventually.of_forall fun t => VeriTile.Math.gaussianKernel_nonneg t)
        (Filter.Eventually.of_forall fun t ht => hsub ht)
    have hmono2 : ∫ _ in Set.Ioc y (y + 1 / 2), Real.exp (-31) ≤
        ∫ t in Set.Ioc y (y + 1 / 2), VeriTile.Math.gaussianKernel t := by
      refine MeasureTheory.setIntegral_mono_on
        (MeasureTheory.integrableOn_const (hs := by simp [Real.volume_Ioc]))
        (VeriTile.Math.integrable_gaussianKernel.integrableOn)
        measurableSet_Ioc ?_
      intro t ht
      have ht0 : 0 ≤ t := le_trans hy_pos.le ht.1.le
      have ht1 : t ≤ (11 : ℝ) / 2 := by linarith [ht.2, hy_lt5]
      have htsq : t * t ≤ 31 := by nlinarith
      unfold VeriTile.Math.gaussianKernel
      exact Real.exp_le_exp.mpr (by linarith)
    have hconst_int : ∫ _ in Set.Ioc y (y + 1 / 2), Real.exp (-31) =
        (1 / 2 : ℝ) * Real.exp (-31) := by
      rw [MeasureTheory.setIntegral_const, MeasureTheory.Measure.real, Real.volume_Ioc,
        show y + 1 / 2 - y = (1 / 2 : ℝ) by ring,
        ENNReal.toReal_ofReal (by norm_num), smul_eq_mul]
    have hcoeff : (1 : ℝ) < 2 / Real.sqrt Real.pi := by
      have hsq : Real.sqrt Real.pi < 2 := by
        rw [Real.sqrt_lt' (by norm_num)]
        linarith [Real.pi_lt_four]
      rw [one_lt_div (Real.sqrt_pos.mpr Real.pi_pos)]
      exact hsq
    have hint_ge : (1 / 2 : ℝ) * Real.exp (-31) ≤ ∫ t in Set.Ioi y, VeriTile.Math.gaussianKernel t := by
      linarith [hconst_int, hmono2, hmono1]
    have hpos_int : (0 : ℝ) < ∫ t in Set.Ioi y, VeriTile.Math.gaussianKernel t :=
      lt_of_lt_of_le (by positivity) hint_ge
    nlinarith
  have hsep : 2 * Real.exp (-((356 : ℝ) / 10)) < (1 / 2 : ℝ) * Real.exp (-31) := by
    have hexp : (4 : ℝ) < Real.exp ((46 : ℝ) / 10) := by
      linarith [Real.add_one_le_exp ((46 : ℝ) / 10)]
    have hmul := mul_lt_mul_of_pos_right hexp
      (mul_pos (by norm_num : (0 : ℝ) < 1 / 2) (Real.exp_pos (-((356 : ℝ) / 10))))
    have hL : (4 : ℝ) * (1 / 2 * Real.exp (-((356 : ℝ) / 10))) = 2 * Real.exp (-((356 : ℝ) / 10)) := by ring
    have hR : Real.exp ((46 : ℝ) / 10) * (1 / 2 * Real.exp (-((356 : ℝ) / 10))) =
        (1 / 2 : ℝ) * Real.exp (-31) := by
      rw [mul_left_comm, ← Real.exp_add]
      congr 2; norm_num
    linarith
  rw [hTeq] at htanh_gap
  exact lt_irrefl _ (htanh_gap.trans (hsep.trans herf_gap))

/-- **Negative Control 3 (Tanh-GELU epilogue ≠ exact-erf GELU):** Directly
exhibits the explicit concrete 2×2×2 counterexample state
`tanhCounterexampleState` (`X = [[7, 0], [0, 1]]`, `W = I₂`, `b = [0, 0]`,
cell `(0, 0)` pre-activation `z₀ = 7`), where substituting the cubic-tanh GELU
epilogue (`fusedLinearTanhGeluAlg`) disagrees with both `fusedLinearGeluAlg`
and the two-pass Linear → exact-erf GELU pipeline, alongside
`VeriTile.Bench.NanoGPT.GELU.pytorch_tanh_not_exact`. -/
theorem neg_pair1_tanh_gelu_not_equiv :
    (¬ GridEquiv .triv (fusedLinearGeluAlg 2 2 2 Bool.true) (fusedLinearTanhGeluAlg 2 2 2 Bool.true)
        (.grid (matrixGrid 2 2)) (.grid (matrixGrid 2 2)) tanhCounterexampleState (observeMatrix ⟨"y"⟩ 2 2) ∧
      ¬ (∀ out,
        TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
          (matrixGrid 2 2) (flatGrid 2 2) tanhCounterexampleState (observeMatrix ⟨"y"⟩ 2 2) out ↔
        GridOutput .triv (fusedLinearTanhGeluAlg 2 2 2 Bool.true)
          (.grid (matrixGrid 2 2)) tanhCounterexampleState (observeMatrix ⟨"y"⟩ 2 2) out)) ∧
    VeriTile.Bench.NanoGPT.GELU.tanhApprox (Real.sqrt (2 / Real.pi)) (44715 / 1000000) ≠
      VeriTile.Bench.NanoGPT.GELU.forward := by
  refine ⟨⟨?_, ?_⟩, VeriTile.Bench.NanoGPT.GELU.pytorch_tanh_not_exact⟩
  · let outE := expectedLinearGeluMatrix 2 2 2 2 Bool.true tanhCounterexampleState.mem
    have hE : GridOutput .triv (fusedLinearGeluAlg 2 2 2 Bool.true) (.grid (matrixGrid 2 2))
        tanhCounterexampleState (observeMatrix ⟨"y"⟩ 2 2) outE :=
      (fusedLinearGelu_gridOutput_iff 2 2 2 2 Bool.true tanhCounterexampleState outE).mpr rfl
    have hval00 : linearVal tanhCounterexampleState.mem 2 2 Bool.true 0 0 = 7 := by
      simp [linearVal, dotSumMem, tanhCounterexampleState, diagInputState, readCell, BlockState.readMem,
        MemCell.real, MemCell.of, MemCell.readAs, Fin.sum_univ_succ]
    intro hEq
    have hT := (fusedLinearTanhGelu_gridOutput_iff 2 2 2 2 Bool.true tanhCounterexampleState outE).mp ((hEq outE).mp hE)
    have hcell := congrFun (congrFun hT ⟨0, by decide⟩) ⟨0, by decide⟩
    simp only [outE, expectedLinearGeluMatrix, expectedLinearTanhGeluMatrix, hval00] at hcell
    exact approxGeLUScalar_seven_ne_forward (memCell_real_inj hcell).symm
  · let outE := expectedLinearGeluMatrix 2 2 2 2 Bool.true tanhCounterexampleState.mem
    have hTwo : TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) tanhCounterexampleState (observeMatrix ⟨"y"⟩ 2 2) outE :=
      (pair1_twoPassOutput_iff 2 2 2 2 Bool.true tanhCounterexampleState outE).mpr rfl
    have hval00 : linearVal tanhCounterexampleState.mem 2 2 Bool.true 0 0 = 7 := by
      simp [linearVal, dotSumMem, tanhCounterexampleState, diagInputState, readCell, BlockState.readMem,
        MemCell.real, MemCell.of, MemCell.readAs, Fin.sum_univ_succ]
    intro hEq
    have hT := (fusedLinearTanhGelu_gridOutput_iff 2 2 2 2 Bool.true tanhCounterexampleState outE).mp ((hEq outE).mp hTwo)
    have hcell := congrFun (congrFun hT ⟨0, by decide⟩) ⟨0, by decide⟩
    simp only [outE, expectedLinearGeluMatrix, expectedLinearTanhGeluMatrix, hval00] at hcell
    exact approxGeLUScalar_seven_ne_forward (memCell_real_inj hcell).symm

/-! ## Axiom and trust-assumption audits on every headline theorem -/

#axiomsClean pair1_twoPass_equiv_fused
#axiomsClean pair1_ordinary_launch_equiv
#axiomsClean pair1_twoPass_links_upstream_gelu_grid
#axiomsClean pair2_twoPass_equiv_fused
#axiomsClean pair2_ordinary_launch_equiv
#axiomsClean neg_pair1_dropped_gelu_not_equiv
#axiomsClean neg_pair2_dropped_residual_not_equiv
#axiomsClean neg_pair1_tanh_gelu_not_equiv

/--
info: Trust assumptions used by pair1_twoPass_equiv_fused:
  none
-/
#guard_msgs in
#print_trust_assumptions pair1_twoPass_equiv_fused

/--
info: Trust assumptions used by pair1_ordinary_launch_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions pair1_ordinary_launch_equiv

/--
info: Trust assumptions used by pair1_twoPass_links_upstream_gelu_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions pair1_twoPass_links_upstream_gelu_grid

/--
info: Trust assumptions used by pair2_twoPass_equiv_fused:
  none
-/
#guard_msgs in
#print_trust_assumptions pair2_twoPass_equiv_fused

/--
info: Trust assumptions used by pair2_ordinary_launch_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions pair2_ordinary_launch_equiv

/--
info: Trust assumptions used by neg_pair1_dropped_gelu_not_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_pair1_dropped_gelu_not_equiv

/--
info: Trust assumptions used by neg_pair2_dropped_residual_not_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_pair2_dropped_residual_not_equiv

/--
info: Trust assumptions used by neg_pair1_tanh_gelu_not_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_pair1_tanh_gelu_not_equiv

end
end VeriTile.Bench.Equiv.NanoGPTFusion
