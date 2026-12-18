import VeriTile.Meta.StatementAudit
import bench.equiv.nanogpt_fusion.Exec
import VeriTile.Equiv.Grid
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.KernelLemmas.OffsetInjective

/-!
# Grid Access Frames, Block Independence, and Launch Readback (V3.9 / #257)

Constructs `GridAccessFrame .triv`, `GridAccessFrame.Independent` (hence
`BlocksIndependent .triv`), `AllOrdersSucceed .triv`, deterministic
`runPartition .triv` readback, and `Kernel.GridLaunchedOrdinary` existence and
exact readback/frame preservation for every kernel in `bench/equiv/nanogpt_fusion`.
-/

namespace VeriTile.Bench.Equiv.NanoGPTFusion

open VeriTile.Triton
open VeriTile.Equiv

noncomputable section

/-! ## Grids, indices, and row-major offset bijection -/

/-- 2D grid launching one block per output element `(r, o)`. -/
abbrev matrixGrid (rows outputs : Nat) : Grid := ⟨[rows, outputs]⟩

/-- 1D flattened grid launching one block per element `j < rows * outputs`. -/
abbrev flatGrid (rows outputs : Nat) : Grid := ⟨[rows * outputs]⟩

/-- Row-major flat offset owned by 2D block `p`. -/
def matrixOffset {rows outputs : Nat} (p : GridIndex (matrixGrid rows outputs)) : Nat :=
  (p (0 : Fin 2)).val * outputs + (p (1 : Fin 2)).val

/-- Flat offset owned by 1D block `p`. -/
def flatOffset {rows outputs : Nat} (p : GridIndex (flatGrid rows outputs)) : Nat :=
  (p (0 : Fin 1)).val

/-- Build a 2D `GridIndex` from `(r, c)`. -/
def matrixIdx {rows outputs : Nat} (r : Fin rows) (c : Fin outputs) :
    GridIndex (matrixGrid rows outputs) := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 2 := ha
  match a with
  | 0 => exact r
  | 1 => exact c

/-- Build a 1D `GridIndex` from `j < rows * outputs`. -/
def flatIdx {rows outputs : Nat} (j : Fin (rows * outputs)) :
    GridIndex (flatGrid rows outputs) := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact j

/-- Row-major linear index `r * outputs + c` as a `Fin (rows * outputs)`. -/
def pairToFlat {rows outputs : Nat} (r : Fin rows) (c : Fin outputs) :
    Fin (rows * outputs) :=
  ⟨r.val * outputs + c.val, by
    have hr : r.val + 1 ≤ rows := r.isLt
    calc
      r.val * outputs + c.val < r.val * outputs + outputs := Nat.add_lt_add_left c.isLt _
      _ = (r.val + 1) * outputs := by ring
      _ ≤ rows * outputs := Nat.mul_le_mul_right outputs hr⟩

@[simp] theorem matrixIdx_0 {rows outputs : Nat} (r : Fin rows) (c : Fin outputs) :
    matrixIdx r c (0 : Fin 2) = r := rfl

@[simp] theorem matrixIdx_1 {rows outputs : Nat} (r : Fin rows) (c : Fin outputs) :
    matrixIdx r c (1 : Fin 2) = c := rfl

@[simp] theorem flatIdx_0 {rows outputs : Nat} (j : Fin (rows * outputs)) :
    flatIdx j (0 : Fin 1) = j := rfl

@[simp] theorem matrixOffset_matrixIdx {rows outputs : Nat} (r : Fin rows) (c : Fin outputs) :
    matrixOffset (matrixIdx r c) = r.val * outputs + c.val := rfl

@[simp] theorem flatOffset_flatIdx {rows outputs : Nat} (j : Fin (rows * outputs)) :
    flatOffset (flatIdx j) = j.val := rfl

theorem matrixOffset_injective {rows outputs : Nat} :
    Function.Injective (@matrixOffset rows outputs) := by
  intro p q equal
  have h :
      ((p (0 : Fin 2), p (1 : Fin 2), PUnit.unit) : TileIndex [rows, outputs]) =
        (q (0 : Fin 2), q (1 : Fin 2), PUnit.unit) :=
    rowMajor2D_inj 0 outputs (le_refl outputs) (by simpa [matrixOffset] using equal)
  have h0 := congrArg Prod.fst h
  have h1 := congrArg (fun z : TileIndex [rows, outputs] => z.2.1) h
  funext j
  change Fin 2 at j
  fin_cases j
  · exact h0
  · exact h1

theorem flatOffset_injective {rows outputs : Nat} :
    Function.Injective (@flatOffset rows outputs) := by
  intro p q equal
  funext j
  change Fin 1 at j
  fin_cases j
  exact Fin.ext equal

theorem matrixOffset_lt {rows outputs : Nat} (p : GridIndex (matrixGrid rows outputs)) :
    matrixOffset p < rows * outputs :=
  (pairToFlat (p (0 : Fin 2)) (p (1 : Fin 2))).isLt

@[simp] theorem withGridIndex_matrix_pid0 {rows outputs : Nat} (s : BlockState)
    (p : GridIndex (matrixGrid rows outputs)) :
    (s.withGridIndex p).pids 0 = (p (0 : Fin 2)).val :=
  BlockState.withGridIndex_pids_in_rank s p (0 : Fin 2)

@[simp] theorem withGridIndex_matrix_pid1 {rows outputs : Nat} (s : BlockState)
    (p : GridIndex (matrixGrid rows outputs)) :
    (s.withGridIndex p).pids 1 = (p (1 : Fin 2)).val :=
  BlockState.withGridIndex_pids_in_rank s p (1 : Fin 2)

@[simp] theorem withGridIndex_flat_pid0 {rows outputs : Nat} (s : BlockState)
    (p : GridIndex (flatGrid rows outputs)) :
    (s.withGridIndex p).pids 0 = (p (0 : Fin 1)).val :=
  BlockState.withGridIndex_pids_in_rank s p (0 : Fin 1)

/-! ## Matrix output observation -/

/-- Observe the `(rows × outputs)` row-major matrix stored in region `out`. -/
def observeMatrix (out : RegionName) (rows outputs : Nat) (mem : Mem) :
    Fin rows → Fin outputs → MemCell :=
  fun r c => mem out (r.val * outputs + c.val)

/-- Set of physical cells belonging to the `(rows × outputs)` matrix in `out`. -/
def matrixCells (out : RegionName) (rows outputs : Nat) : Set (RegionName × Nat) :=
  { a | a.1 = out ∧ ∃ (r : Fin rows) (c : Fin outputs), a.2 = r.val * outputs + c.val }

theorem observeMatrix_depends_only (out : RegionName) (rows outputs : Nat) (m t : Mem)
    (h : ∀ r n, (r, n) ∈ matrixCells out rows outputs → m r n = t r n) :
    observeMatrix out rows outputs m = observeMatrix out rows outputs t := by
  funext r c
  exact h out (r.val * outputs + c.val) ⟨rfl, r, c, rfl⟩

/-! ## Region-level read sets and straight-line footprint helpers -/

/-- All cells belonging to any region listed in `regs`. -/
def regionCells (regs : List RegionName) : Set (RegionName × Nat) :=
  { a | a.1 ∈ regs }

/-- Helper: stepping a single `.assign` preserves `regs` for every other register. -/
private theorem stepStmt_assign_regs_ne {d td : TileDType} {sh tsh : TileShape}
    {name target : RegName} {e : Op d sh} {s s' : BlockState}
    (hne : target ≠ name) (hstep : stepStmt (.assign d sh name e) s = some s') :
    s'.regs td tsh target = s.regs td tsh target := by
  simp only [stepStmt] at hstep
  cases hv : evalOp e s with
  | none => simp [hv] at hstep
  | some v =>
    simp [hv] at hstep
    subst hstep
    simp [BlockState.setReg, hne]

/-- Helper: `RoundedFootprint.stmtsFoot .triv` over an `.assign` cons. -/
private theorem stmtsFoot_triv_assign_cons {d : TileDType} {sh : TileShape}
    (name : RegName) (e : Op d sh) (rest : List Stmt) (s : BlockState)
    (R W : Set (RegionName × Nat))
    (hReads : VeriTile.Dist.opReads e s ⊆ R)
    (hRest : ∀ s', stepStmt (.assign d sh name e) s = some s' →
      (RoundedFootprint.stmtsFoot .triv rest s').1 ⊆ R ∧
      (RoundedFootprint.stmtsFoot .triv rest s').2 ⊆ W) :
    (RoundedFootprint.stmtsFoot .triv (.assign d sh name e :: rest) s).1 ⊆ R ∧
    (RoundedFootprint.stmtsFoot .triv (.assign d sh name e :: rest) s).2 ⊆ W := by
  rw [RoundedFootprint.stmtsFoot, stepStmtR_triv]
  cases hstep : stepStmt (.assign d sh name e) s with
  | none =>
    simp [RoundedFootprint.stmtFoot, VeriTile.Dist.stmtFoot, VeriTile.Dist.Foot.seq, hReads]
  | some s' =>
    obtain ⟨h1, h2⟩ := hRest s' hstep
    simp [RoundedFootprint.stmtFoot, VeriTile.Dist.stmtFoot, VeriTile.Dist.Foot.seq]
    exact ⟨⟨hReads, h1⟩, h2⟩

/-- Helper: `RoundedFootprint.stmtsFoot .triv` over a final scalar `.store`. -/
private theorem stmtsFoot_triv_store_singleton (out : RegionName) (off : Op .nat [])
    (val : Op .real []) (s : BlockState) (targetOff : Nat) (R : Set (RegionName × Nat))
    (hoffReads : VeriTile.Dist.opReads off s ⊆ R)
    (hvalReads : VeriTile.Dist.opReads val s ⊆ R)
    (hoffEval : evalOp off s = some (Tile.scalar targetOff)) :
    (RoundedFootprint.stmtsFoot .triv [.store .real [] (.region out off) val .none] s).1 ⊆ R ∧
    (RoundedFootprint.stmtsFoot .triv [.store .real [] (.region out off) val .none] s).2 ⊆
      {(out, targetOff)} := by
  rw [RoundedFootprint.stmtsFoot_singleton]
  simp only [RoundedFootprint.stmtFoot, VeriTile.Dist.stmtFoot, VeriTile.Dist.memReads,
    VeriTile.Dist.maskReads]
  constructor
  · exact Set.union_subset hoffReads (Set.union_subset hvalReads (Set.empty_subset _))
  · intro c hc
    rcases hc with ⟨offs, heval, i, _, rfl⟩
    rw [hoffEval, Option.some.injEq] at heval
    subst heval
    exact Set.mem_singleton_iff.mpr rfl

/-- Recursive footprint checker for straight-line assign-then-store kernels. -/
private def StraightLineSpec (R : Set (RegionName × Nat)) (out : RegionName) (targetOff : Nat)
    (Inv : BlockState → Prop) : List Stmt → Prop
  | [.store .real [] (.region o off) val .none] =>
      o = out ∧
      ∀ t, Inv t →
        VeriTile.Dist.opReads off t ⊆ R ∧
        VeriTile.Dist.opReads val t ⊆ R ∧
        evalOp off t = some (Tile.scalar targetOff)
  | .assign d sh name e :: rest =>
      (∀ t, VeriTile.Dist.opReads e t ⊆ R) ∧
      (∀ t t', Inv t → stepStmt (.assign d sh name e) t = some t' → Inv t') ∧
      StraightLineSpec R out targetOff Inv rest
  | _ => False

private theorem stmtsFoot_triv_of_straightLine (R : Set (RegionName × Nat))
    (out : RegionName) (targetOff : Nat) (Inv : BlockState → Prop) :
    ∀ (body : List Stmt) (s : BlockState),
      Inv s → StraightLineSpec R out targetOff Inv body →
      (RoundedFootprint.stmtsFoot .triv body s).1 ⊆ R ∧
      (RoundedFootprint.stmtsFoot .triv body s).2 ⊆ {(out, targetOff)} := by
  intro body
  induction body with
  | nil => intro _ _ h; exact False.elim h
  | cons st rest ih =>
    intro s hInv hSpec
    cases st with
    | assign d sh name e =>
      rcases hSpec with ⟨hReads, hPres, hRest⟩
      exact stmtsFoot_triv_assign_cons name e rest s R {(out, targetOff)} (hReads s)
        (fun s' hstep => ih s' (hPres s s' hInv hstep) hRest)
    | store d sh mem val mask =>
      cases rest with
      | cons _ _ => simp [StraightLineSpec] at hSpec
      | nil =>
        cases d <;> cases sh <;> cases mem <;> cases mask <;> try (simp [StraightLineSpec] at hSpec)
        rcases hSpec with ⟨hOut, hStore⟩
        subst hOut
        obtain ⟨h1, h2, h3⟩ := hStore s hInv
        exact stmtsFoot_triv_store_singleton _ _ val s targetOff R h1 h2 h3
    | _ => simp [StraightLineSpec] at hSpec

/-- Helper: `accessCells (.region reg off) s active ⊆ regionCells regs` whenever `reg ∈ regs`. -/
private theorem accessCells_region_subset {d : TileDType} {sh : TileShape}
    (reg : RegionName) (off : Op .nat sh) (s : BlockState) (active : TileIndex sh → Prop)
    (regs : List RegionName) (hmem : reg ∈ regs) :
    VeriTile.Dist.accessCells (d := d) (.region reg off) s active ⊆ regionCells regs := by
  rintro ⟨r, n⟩ ⟨offs, _, i, _, hEq⟩
  injection hEq with hr _
  subst hr
  exact hmem

/-! ## Generic single-cell frame, independence, totality, and launch lemmas -/

/-- Generic `GridAccessFrame .triv` for any kernel whose block `i` writes only
`(out, off i)` with value `val mem i` depending only on `reads i`. -/
def pointwiseFrame (k : AlgKernel) (g : Grid) (s : BlockState)
    (out : RegionName) (off : GridIndex g → Nat)
    (reads : GridIndex g → Set (RegionName × Nat))
    (val : Mem → GridIndex g → ℝ)
    (hExec : ∀ (t : BlockState) (i : GridIndex g),
      ExecWrites k (t.withGridIndex i) out (off i) (val t.mem i))
    (hDet : ∀ i m₁ m₂, (∀ r n, (r, n) ∈ reads i → m₁ r n = m₂ r n) → val m₁ i = val m₂ i)
    (hCovers : ∀ i m,
      let accessed := RoundedFootprint.stmtsFoot .triv k.body ({ s with mem := m }.withGridIndex i)
      accessed.1 ⊆ reads i ∧ accessed.2 ⊆ {(out, off i)}) :
    GridAccessFrame .triv k g s where
  reads := reads
  writes := fun i => {(out, off i)}
  evalAgrees := fun e _ t => evalOpR_triv e t
  covers := hCovers
  determined := by
    intro i m₁ m₂ hAgree f₁ hf₁
    obtain ⟨t₁, ht₁, hm₁⟩ := execWrites_execR_triv (hExec { s with mem := m₁ } i)
    obtain ⟨t₂, ht₂, hm₂⟩ := execWrites_execR_triv (hExec { s with mem := m₂ } i)
    have hEq₁ : f₁ = t₁ := Option.some.inj (hf₁.symm.trans ht₁)
    subst hEq₁
    refine ⟨t₂, ht₂, ?_⟩
    intro r n hmem
    rcases Set.mem_singleton_iff.mp hmem with hpair
    injection hpair with hr hn
    subst hr; subst hn
    rw [hm₁, hm₂]
    simp [BlockState.writeMem_mem, hDet i m₁ m₂ hAgree]
  frame := by
    intro i m f hf r n hnot
    obtain ⟨t, ht, hm⟩ := execWrites_execR_triv (hExec { s with mem := m } i)
    have hEq : f = t := Option.some.inj (hf.symm.trans ht)
    subst hEq
    rw [hm, BlockState.writeMem_mem]
    have hne : ¬ (r = out ∧ n = off i) := fun ⟨hr, hn⟩ =>
      hnot (Set.mem_singleton_iff.mpr (Prod.ext hr hn))
    simp [hne]

theorem pointwiseFrame_independent (k : AlgKernel) (g : Grid) (s : BlockState)
    (out : RegionName) (off : GridIndex g → Nat)
    (reads : GridIndex g → Set (RegionName × Nat))
    (val : Mem → GridIndex g → ℝ)
    (hExec : ∀ (t : BlockState) (i : GridIndex g),
      ExecWrites k (t.withGridIndex i) out (off i) (val t.mem i))
    (hDet : ∀ i m₁ m₂, (∀ r n, (r, n) ∈ reads i → m₁ r n = m₂ r n) → val m₁ i = val m₂ i)
    (hCovers : ∀ i m,
      let accessed := RoundedFootprint.stmtsFoot .triv k.body ({ s with mem := m }.withGridIndex i)
      accessed.1 ⊆ reads i ∧ accessed.2 ⊆ {(out, off i)})
    (hInj : Function.Injective off)
    (hDisj : ∀ i j, (out, off i) ∉ reads j) :
    (pointwiseFrame k g s out off reads val hExec hDet hCovers).Independent := by
  intro i j hij
  rw [Set.disjoint_left]
  intro a ha hmem
  rcases Set.mem_singleton_iff.mp ha with rfl
  rcases hmem with hr | hw
  · exact hDisj i j hr
  · exact hij (hInj (congrArg Prod.snd (Set.mem_singleton_iff.mp hw)))

theorem pointwise_allOrders (k : AlgKernel) (g : Grid) (s : BlockState)
    (hExec : ∀ t : BlockState, ∃ f, exec k t = some f) :
    AllOrdersSucceed .triv k (.grid g) s :=
  allOrdersSucceed_of_total .triv k (.grid g) s fun t => by
    rw [execR_triv]
    exact hExec t

theorem pointwise_runPartition_mem (k : AlgKernel) (g : Grid) (s : BlockState)
    (out : RegionName) (off : GridIndex g → Nat)
    (reads : GridIndex g → Set (RegionName × Nat))
    (val : Mem → GridIndex g → ℝ)
    (hExec : ∀ (t : BlockState) (i : GridIndex g),
      ExecWrites k (t.withGridIndex i) out (off i) (val t.mem i))
    (hDet : ∀ i m₁ m₂, (∀ r n, (r, n) ∈ reads i → m₁ r n = m₂ r n) → val m₁ i = val m₂ i)
    (hCovers : ∀ i m,
      let accessed := RoundedFootprint.stmtsFoot .triv k.body ({ s with mem := m }.withGridIndex i)
      accessed.1 ⊆ reads i ∧ accessed.2 ⊆ {(out, off i)})
    (hInj : Function.Injective off)
    (hDisj : ∀ i j, (out, off i) ∉ reads j)
    (o : BlockOrder (.grid g)) {f : BlockState} (hf : runPartition .triv k o s = some f) :
    (∀ i : GridIndex g, f.mem out (off i) = MemCell.real (val s.mem i)) ∧
    (∀ r n, (∀ i : GridIndex g, (r, n) ≠ (out, off i)) → f.mem r n = s.mem r n) := by
  let F := pointwiseFrame k g s out off reads val hExec hDet hCovers
  have hIndep := pointwiseFrame_independent k g s out off reads val hExec hDet hCovers hInj hDisj
  have hfc := F.final_cells hIndep o hf
  constructor
  · intro i
    obtain ⟨fb, hfb, hval⟩ := hfc.2 i
    obtain ⟨fb', hfb', hmem⟩ := execWrites_execR_triv (hExec s i)
    have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
    subst hEq
    have hw : (out, off i) ∈ F.writes i := Set.mem_singleton _
    rw [hval out (off i) hw, hmem, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
  · intro r n hAway
    exact hfc.1 r n fun i hmem => hAway i (Set.mem_singleton_iff.mp hmem)

/-- Generic `Kernel.GridLaunchedOrdinary` existence, exact cell readback, and
full frame preservation for any injective single-cell writer. -/
theorem pointwise_ordinary_launch (k : AlgKernel) (g : Grid) (s : BlockState)
    (out : RegionName) (off : GridIndex g → Nat) (val : Mem → GridIndex g → ℝ)
    (hExec : ∀ i : GridIndex g, ExecWrites k (s.withGridIndex i) out (off i) (val s.mem i))
    (hInj : Function.Injective off) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k g s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k g s sFinal →
      (∀ i : GridIndex g, sFinal.mem out (off i) = MemCell.real (val s.mem i)) ∧
      (∀ r n, (∀ i : GridIndex g, (r, n) ≠ (out, off i)) → sFinal.mem r n = s.mem r n) := by
  classical
  let frames : Kernel.GridFrames k g s := fun idx => {
    final := (hExec idx).choose
    h_exec := (hExec idx).choose_spec.1
    writes := fun a => a = (out, off idx)
    h_writeWithin := by
      intro r n hnot
      rw [(hExec idx).choose_spec.2, BlockState.writeMem_mem]
      have hne : ¬ (r = out ∧ n = off idx) := fun ⟨hr, hn⟩ => hnot (Prod.ext hr hn)
      simp [hne] }
  have disjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne a hp hq
    exact hne (hInj (congrArg Prod.snd (hp.symm.trans hq)))
  refine ⟨⟨Kernel.mergeFrames g s frames, ⟨⟨frames, disjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hFinal_mem : ∀ m : GridIndex g,
      (hLaunch.frames m).final.mem = ((s.withGridIndex m).writeMem out (off m) (val s.mem m)).mem := by
    intro m
    obtain ⟨t, hEx, hMem⟩ := hExec m
    have h := (hLaunch.frames m).h_exec
    rw [hEx, Option.some.injEq] at h
    rw [← h, hMem]
  have hFinal_other : ∀ (m : GridIndex g) (r : RegionName) (n : Nat),
      (r, n) ≠ (out, off m) → (hLaunch.frames m).final.mem r n = s.mem r n := by
    intro m r n hne
    rw [hFinal_mem m, BlockState.writeMem_mem]
    have hne' : ¬ (r = out ∧ n = off m) := fun ⟨hr, hn⟩ => hne (Prod.ext hr hn)
    simp [hne']
  constructor
  · intro i
    have hi_val : (hLaunch.frames i).final.mem out (off i) = MemCell.real (val s.mem i) := by
      rw [hFinal_mem i, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    by_cases hw : (hLaunch.frames i).writes (out, off i)
    · rw [hLaunch.observeOrdinaryCell i out (off i) hw, hi_val]
    · have hs : s.mem out (off i) = MemCell.real (val s.mem i) := by
        rw [← hi_val]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes i (hLaunch.frames i) out (off i) hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (out, off i)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ i := fun h => hw (h ▸ hm)
        have hne : (out, off i) ≠ (out, off m) := fun h => hmi (hInj (congrArg Prod.snd h)).symm
        rw [hLaunch.observeOrdinaryCell m out (off i) hm, hFinal_other m out (off i) hne, hs]
      · rw [hLaunch.observeUnwrittenCell out (off i) hfp, hs]
  · intro r n hAway
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, n)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m r n hm]
      exact hFinal_other m r n (hAway m)
    · exact hLaunch.observeUnwrittenCell r n hfp

/-! ## Local simplification helpers for `covers` proofs -/

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  VeriTile.Triton.Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def VeriTile.Triton.eraseDType
  NumericDType.eraseDType ComparableDType.eraseDType IntegralDType.eraseDType ComputeDType.eraseDType

/-- Register invariant after assigning `"r"` and `"c"` in 2D kernels. -/
private def HasRC (r c : Nat) (t : BlockState) : Prop :=
  t.regs .int [] "r" = some (Tile.scalar (r : Int)) ∧
  t.regs .int [] "c" = some (Tile.scalar (c : Int))

private theorem hasRC_pres {d : TileDType} {sh : TileShape} {name : RegName} {e : Op d sh}
    {r c : Nat} {t t' : BlockState} (hr : "r" ≠ name) (hc : "c" ≠ name)
    (hInv : HasRC r c t) (hstep : stepStmt (.assign d sh name e) t = some t') :
    HasRC r c t' :=
  ⟨(stepStmt_assign_regs_ne hr hstep).trans hInv.1,
   (stepStmt_assign_regs_ne hc hstep).trans hInv.2⟩

private theorem eval_rc_offset_any {r c outputs : Nat} {t : BlockState} (hInv : HasRC r c t)
    {e : Op .int []} (he : evalOp e t = some (Tile.scalar (outputs : Int))) :
    evalOp (.castIntToNat
      (.add .int .nil
        (.mul .int .nil (.ref .int [] "r") e)
        (.ref .int [] "c"))) t =
      some (Tile.scalar (r * outputs + c)) := by
  simp only [evalOp, hInv.1, hInv.2, he, Bind.bind, Option.bind,
    Tile.bop, Tile.scalar, NumericDType.mul, NumericDType.add]
  congr 1

/-- Step past the two initial 2D PID assignments (`r = program_id(0).to(int64)`,
`c = program_id(1).to(int64)`), establishing `HasRC (s.pids 0) (s.pids 1)`. -/
private theorem stmtsFoot_triv_2d_header (rest : List Stmt) (s : BlockState)
    (R : Set (RegionName × Nat)) (out : RegionName) (targetOff : Nat)
    (hRest : StraightLineSpec R out targetOff (HasRC (s.pids 0) (s.pids 1)) rest) :
    (RoundedFootprint.stmtsFoot .triv
      (.assign .int [] "r" (.castNatToInt (.programId 0)) ::
       .assign .int [] "c" (.castNatToInt (.programId 1)) :: rest) s).1 ⊆ R ∧
    (RoundedFootprint.stmtsFoot .triv
      (.assign .int [] "r" (.castNatToInt (.programId 0)) ::
       .assign .int [] "c" (.castNatToInt (.programId 1)) :: rest) s).2 ⊆ {(out, targetOff)} := by
  apply stmtsFoot_triv_assign_cons
  · simp [VeriTile.Dist.opReads]
  · intro s1 hs1
    simp only [stepStmt, evalOp, Bind.bind, Option.bind, Tile.scalar,
      Option.some.injEq] at hs1
    subst hs1
    apply stmtsFoot_triv_assign_cons
    · simp [VeriTile.Dist.opReads]
    · intro s2 hs2
      simp only [stepStmt, evalOp, Bind.bind, Option.bind, Tile.scalar,
        Option.some.injEq] at hs2
      subst hs2
      apply stmtsFoot_triv_of_straightLine R out targetOff (HasRC (s.pids 0) (s.pids 1)) rest _ _ hRest
      refine ⟨?_, ?_⟩ <;> simp [BlockState.setReg, -Tile.scalar_eta, Tile.scalar]

/-- Helper for `opReads` of any load from a listed region with no nested loads. -/
private theorem opReads_load_subset {d : TileDType} {sh : TileShape}
    (reg : RegionName) (off : Op .nat sh) (mask : MaskOpt d sh) (regs : List RegionName)
    (hmem : reg ∈ regs)
    (hoff : ∀ t, VeriTile.Dist.opReads off t = ∅)
    (hmask : ∀ t, (match mask with
      | .none => (∅ : Set (RegionName × Nat))
      | .mask m => VeriTile.Dist.opReads m t
      | .maskOther m other => VeriTile.Dist.opReads m t ∪ VeriTile.Dist.opReads other t) = ∅)
    (t : BlockState) :
    VeriTile.Dist.opReads (.load d (.region reg off) mask) t ⊆ regionCells regs := by
  have hm := hmask t
  rw [VeriTile.Dist.opReads.eq_def]
  cases mask <;> simp only [hoff t, Set.empty_union] at hm ⊢
  · exact accessCells_region_subset reg off t _ regs hmem
  · rw [hm, Set.empty_union]
    exact accessCells_region_subset reg off t _ regs hmem
  · rw [hm, Set.empty_union]
    exact accessCells_region_subset reg off t _ regs hmem

/-! ## Region read sets for the 7 kernels -/

/-- Read regions for Linear / FusedLinearGelu / FusedLinearNoGelu / FusedLinearTanhGelu. -/
def linearReadRegs : List RegionName := [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩]

/-- Read regions for `fusedLinearResidual`. -/
def linearResidualReadRegs : List RegionName := [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩, ⟨"res"⟩]

/-- Read regions for `geluPass`. -/
def geluReadRegs : List RegionName := [⟨"z"⟩]

/-- Read regions for `residualAddPass`. -/
def residualAddReadRegs : List RegionName := [⟨"res"⟩, ⟨"z"⟩]

private theorem linearVal_det_regs {rows outputs : Nat} (inputs block : Nat) (addBias : Bool)
    (regs : List RegionName) (hx : ⟨"x"⟩ ∈ regs) (hw : ⟨"w"⟩ ∈ regs) (hb : ⟨"b"⟩ ∈ regs)
    (p : GridIndex (matrixGrid rows outputs)) (m₁ m₂ : Mem)
    (h : ∀ r n, (r, n) ∈ regionCells regs → m₁ r n = m₂ r n) :
    linearVal m₁ inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val =
      linearVal m₂ inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val := by
  apply linearVal_congr
  · intro k _; exact h ⟨"x"⟩ _ hx
  · intro k _; exact h ⟨"w"⟩ _ hw
  · intro _; exact h ⟨"b"⟩ _ hb

/-! ## `covers` proofs for all 7 kernels -/

private theorem opReads_reduceSum_mul_subset {block : Nat} (a b : RegName) (regs : List RegionName)
    (t : BlockState) :
    VeriTile.Dist.opReads
      (.reduceSum (shape := [block]) 0 Bool.false
        (.mul .real (.consSame .nil) (.ref .real [block] a) (.ref .real [block] b))) t ⊆
      regionCells regs := by
  rw [VeriTile.Dist.opReads.eq_def]
  simp [VeriTile.Dist.opReads]

private theorem dot_covers (out : RegionName) (inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (r c : Nat) (hr : s.pids 0 = r) (hc : s.pids 1 = c) :
    (RoundedFootprint.stmtsFoot .triv
      (VeriTile.NanoGPT.Linear.Triton.dot ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ out
        inputs block inputs 1 inputs 1 outputs addBias).toAlgKernel.body s).1 ⊆
      regionCells linearReadRegs ∧
    (RoundedFootprint.stmtsFoot .triv
      (VeriTile.NanoGPT.Linear.Triton.dot ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ out
        inputs block inputs 1 inputs 1 outputs addBias).toAlgKernel.body s).2 ⊆
      {(out, r * outputs + c)} := by
  cases addBias <;>
    simp only [VeriTile.NanoGPT.Linear.Triton.dot, VeriTile.NanoGPT.Linear.Triton.sourceDot,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, VeriTile.Triton.Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
      MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
      ComparableDType.eraseDType, ComputeDType.eraseDType,
      Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind]
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"b"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩

private theorem fusedLinearGelu_covers (inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (r c : Nat) (hr : s.pids 0 = r) (hc : s.pids 1 = c) :
    (RoundedFootprint.stmtsFoot .triv
      (fusedLinearGeluAlg inputs outputs block addBias).body s).1 ⊆
      regionCells linearReadRegs ∧
    (RoundedFootprint.stmtsFoot .triv
      (fusedLinearGeluAlg inputs outputs block addBias).body s).2 ⊆
      {(⟨"y"⟩, r * outputs + c)} := by
  cases addBias <;>
    simp only [fusedLinearGeluAlg, fusedLinearGelu, sourceFusedLinearGelu,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, VeriTile.Triton.Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
      MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
      ComparableDType.eraseDType, ComputeDType.eraseDType,
      Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind]
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"b"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩

private theorem fusedLinearTanhGelu_covers (inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (r c : Nat) (hr : s.pids 0 = r) (hc : s.pids 1 = c) :
    (RoundedFootprint.stmtsFoot .triv
      (fusedLinearTanhGeluAlg inputs outputs block addBias).body s).1 ⊆
      regionCells linearReadRegs ∧
    (RoundedFootprint.stmtsFoot .triv
      (fusedLinearTanhGeluAlg inputs outputs block addBias).body s).2 ⊆
      {(⟨"y"⟩, r * outputs + c)} := by
  cases addBias <;>
    simp only [fusedLinearTanhGeluAlg, fusedLinearTanhGelu, sourceFusedLinearTanhGelu,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, VeriTile.Triton.Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
      MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
      ComparableDType.eraseDType, ComputeDType.eraseDType,
      Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind]
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"b"⟩ _ _ linearReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩

private theorem fusedLinearResidual_covers (inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (r c : Nat) (hr : s.pids 0 = r) (hc : s.pids 1 = c) :
    (RoundedFootprint.stmtsFoot .triv
      (fusedLinearResidualAlg inputs outputs block addBias).body s).1 ⊆
      regionCells linearResidualReadRegs ∧
    (RoundedFootprint.stmtsFoot .triv
      (fusedLinearResidualAlg inputs outputs block addBias).body s).2 ⊆
      {(⟨"y"⟩, r * outputs + c)} := by
  cases addBias <;>
    simp only [fusedLinearResidualAlg, fusedLinearResidual, sourceFusedLinearResidual,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, VeriTile.Triton.Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
      MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
      ComparableDType.eraseDType, ComputeDType.eraseDType,
      Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind]
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearResidualReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"res"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩
  · rw [← hr, ← hc]
    apply stmtsFoot_triv_2d_header
    refine ⟨fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"x"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"w"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => by simp [VeriTile.Dist.opReads]) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_reduceSum_mul_subset "x" "w" linearResidualReadRegs t, fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"b"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun t => opReads_load_subset ⟨"res"⟩ _ _ linearResidualReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      fun _ => by simp [VeriTile.Dist.opReads], fun _ _ h hs => hasRC_pres (by decide) (by decide) h hs,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads], eval_rc_offset_any ht (by simp only [evalOp, Bind.bind, Option.bind, Tile.scalar]; rfl)⟩⟩

private theorem geluPass_covers (s : BlockState) :
    (RoundedFootprint.stmtsFoot .triv geluPassAlg.body s).1 ⊆ regionCells geluReadRegs ∧
    (RoundedFootprint.stmtsFoot .triv geluPassAlg.body s).2 ⊆ {(⟨"y"⟩, s.pids 0)} := by
  have hbody : geluPassAlg.body =
      [.assign .nat [] "i" (.programId 0),
       .assign .real [] "x" (.load .real (.region ⟨"z"⟩ (.ref .nat [] "i")) .none),
       .assign .real [] "cdf"
         (.div .real .nil
           (.add .real .nil (.const 1.0)
             (.erf (.div .real .nil (.ref .real [] "x") (.sqrt (.const 2.0)))))
           (.const 2.0)),
       .store .real [] (.region ⟨"y"⟩ (.ref .nat [] "i"))
         (.mul .real .nil (.ref .real [] "x") (.ref .real [] "cdf")) .none] := by rfl'
  rw [hbody]
  apply stmtsFoot_triv_assign_cons
  · simp [VeriTile.Dist.opReads]
  · intro s1 hs1
    simp only [stepStmt, evalOp, Bind.bind, Option.bind, Tile.scalar, Option.some.injEq] at hs1
    subst hs1
    let Inv : BlockState → Prop := fun t => t.regs .nat [] "i" = some (Tile.scalar (s.pids 0))
    apply stmtsFoot_triv_of_straightLine (regionCells geluReadRegs) ⟨"y"⟩ (s.pids 0) Inv _ _
      (by simp [Inv, BlockState.setReg, -Tile.scalar_eta, Tile.scalar])
    refine ⟨fun t => opReads_load_subset ⟨"z"⟩ _ _ geluReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => (stepStmt_assign_regs_ne (by decide) hs).trans h,
      fun _ => by simp [VeriTile.Dist.opReads],
      fun _ _ h hs => (stepStmt_assign_regs_ne (by decide) hs).trans h,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads],
        by dsimp only [Inv] at ht; simp only [evalOp, ht]⟩⟩

private theorem residualAddPass_covers (s : BlockState) :
    (RoundedFootprint.stmtsFoot .triv residualAddPassAlg.body s).1 ⊆ regionCells residualAddReadRegs ∧
    (RoundedFootprint.stmtsFoot .triv residualAddPassAlg.body s).2 ⊆ {(⟨"y"⟩, s.pids 0)} := by
  simp only [residualAddPassAlg, residualAddPass, sourceResidualAdd,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, VeriTile.Triton.Kernel.eraseDType,
    Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
    MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    ComputeDType.eraseDType, Bind.bind, Except.bind]
  apply stmtsFoot_triv_assign_cons
  · simp [VeriTile.Dist.opReads]
  · intro s1 hs1
    simp only [stepStmt, evalOp, Bind.bind, Option.bind, Tile.scalar,
      Option.some.injEq] at hs1
    subst hs1
    let Inv : BlockState → Prop := fun t => t.regs .int [] "i" = some (Tile.scalar ((s.pids 0 : Nat) : Int))
    apply stmtsFoot_triv_of_straightLine (regionCells residualAddReadRegs) ⟨"y"⟩ (s.pids 0) Inv _ _
      (by simp [Inv, BlockState.setReg, -Tile.scalar_eta, Tile.scalar])
    refine ⟨fun t => opReads_load_subset ⟨"res"⟩ _ _ residualAddReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => (stepStmt_assign_regs_ne (by decide) hs).trans h,
      fun _ => by simp [VeriTile.Dist.opReads],
      fun _ _ h hs => (stepStmt_assign_regs_ne (by decide) hs).trans h,
      fun t => opReads_load_subset ⟨"z"⟩ _ _ residualAddReadRegs (by decide) (fun _ => by simp [VeriTile.Dist.opReads]) (fun _ => rfl) t,
      fun _ _ h hs => (stepStmt_assign_regs_ne (by decide) hs).trans h,
      fun _ => by simp [VeriTile.Dist.opReads],
      fun _ _ h hs => (stepStmt_assign_regs_ne (by decide) hs).trans h,
      rfl, fun t ht => ⟨by simp [VeriTile.Dist.opReads], by simp [VeriTile.Dist.opReads],
        by
          dsimp only [Inv] at ht
          simp only [evalOp, ht, Bind.bind, Option.bind, Tile.scalar]
          congr 1⟩⟩

/-! ## Instantiated frames, independence, totality, and readback for all 7 kernels -/

/-- Access frame for pass 1 (`linearToScratchAlg` writing `"z"`). -/
def linearToScratchFrame (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    GridAccessFrame .triv (linearToScratchAlg inputs outputs block addBias)
      (matrixGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"z"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun t p => by simpa [matrixOffset] using linearToScratch_exec inputs outputs block addBias (t.withGridIndex p))
    (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide))
    (fun p m => by
      simpa [matrixOffset, linearToScratchAlg, linearToScratch] using
        dot_covers ⟨"z"⟩ inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))

theorem linearToScratchFrame_independent (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    (linearToScratchFrame rows inputs outputs block addBias s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"z"⟩ matrixOffset (fun _ => regionCells linearReadRegs) _ _ _ _
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h)

theorem linearToScratch_allOrders (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    AllOrdersSucceed .triv (linearToScratchAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := linearToScratch_exec inputs outputs block addBias t; ⟨f, hf⟩

theorem linearToScratch_runPartition_mem (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (o : BlockOrder (.grid (matrixGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv (linearToScratchAlg inputs outputs block addBias) o s = some f) :
    (∀ r : Fin rows, ∀ c : Fin outputs,
      f.mem ⟨"z"⟩ (r.val * outputs + c.val) =
        MemCell.real (linearVal s.mem inputs block addBias r.val c.val)) ∧
    (∀ reg n, (reg ≠ ⟨"z"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"z"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun t p => by simpa [matrixOffset] using linearToScratch_exec inputs outputs block addBias (t.withGridIndex p))
    (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide))
    (fun p m => by
      simpa [matrixOffset, linearToScratchAlg, linearToScratch] using
        dot_covers ⟨"z"⟩ inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h) o hf
  refine ⟨fun r c => by simpa using h.1 (matrixIdx r c), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt := matrixOffset_lt p
    have hEq := congrArg Prod.snd hp
    omega

/-- Access frame for Pair 1 pass 2 (`geluPassAlg` reading `"z"` and writing `"y"`). -/
def geluPassFrame (rows outputs : Nat) (s : BlockState) :
    GridAccessFrame .triv geluPassAlg (flatGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"y"⟩ flatOffset (fun _ => regionCells geluReadRegs)
    (fun m p => VeriTile.Bench.NanoGPT.GELU.forward (readCell m ⟨"z"⟩ (flatOffset p)))
    (fun t p => by simpa [flatOffset] using geluPass_exec (t.withGridIndex p))
    (fun i m₁ m₂ h => by
      have hz := h ⟨"z"⟩ (flatOffset i) (by simp [regionCells, geluReadRegs])
      simp [readCell, BlockState.readMem, hz])
    (fun p m => by simpa [flatOffset] using geluPass_covers ({ s with mem := m }.withGridIndex p))

theorem geluPassFrame_independent (rows outputs : Nat) (s : BlockState) :
    (geluPassFrame rows outputs s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"y"⟩ flatOffset (fun _ => regionCells geluReadRegs) _ _ _ _
    flatOffset_injective (fun _ _ h => by simp [regionCells, geluReadRegs] at h)

theorem geluPass_allOrders (rows outputs : Nat) (s : BlockState) :
    AllOrdersSucceed .triv geluPassAlg (.grid (flatGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := geluPass_exec t; ⟨f, hf⟩

theorem geluPass_runPartition_mem (rows outputs : Nat) (s : BlockState)
    (o : BlockOrder (.grid (flatGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv geluPassAlg o s = some f) :
    (∀ j : Fin (rows * outputs),
      f.mem ⟨"y"⟩ j.val =
        MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (readCell s.mem ⟨"z"⟩ j.val))) ∧
    (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"y"⟩ flatOffset (fun _ => regionCells geluReadRegs)
    (fun m p => VeriTile.Bench.NanoGPT.GELU.forward (readCell m ⟨"z"⟩ (flatOffset p)))
    (fun t p => by simpa [flatOffset] using geluPass_exec (t.withGridIndex p))
    (fun i m₁ m₂ h => by
      have hz := h ⟨"z"⟩ (flatOffset i) (by simp [regionCells, geluReadRegs])
      simp [readCell, BlockState.readMem, hz])
    (fun p m => by simpa [flatOffset] using geluPass_covers ({ s with mem := m }.withGridIndex p))
    flatOffset_injective (fun _ _ h => by simp [regionCells, geluReadRegs] at h) o hf
  refine ⟨fun j => by simpa using h.1 (flatIdx j), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt : flatOffset p < rows * outputs := (p (0 : Fin 1)).isLt
    have hEq := congrArg Prod.snd hp
    omega

/-- Access frame for Pair 1 fused kernel (`fusedLinearGeluAlg`). -/
def fusedLinearGeluFrame (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    GridAccessFrame .triv (fusedLinearGeluAlg inputs outputs block addBias)
      (matrixGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => VeriTile.Bench.NanoGPT.GELU.forward
      (linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val))
    (fun t p => by simpa [matrixOffset] using fusedLinearGelu_exec inputs outputs block addBias (t.withGridIndex p))
    (fun i m₁ m₂ h => congrArg VeriTile.Bench.NanoGPT.GELU.forward
      (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide) i m₁ m₂ h))
    (fun p m => by
      simpa [matrixOffset] using
        fusedLinearGelu_covers inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))

theorem fusedLinearGeluFrame_independent (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    (fusedLinearGeluFrame rows inputs outputs block addBias s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs) _ _ _ _
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h)

theorem fusedLinearGelu_allOrders (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    AllOrdersSucceed .triv (fusedLinearGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := fusedLinearGelu_exec inputs outputs block addBias t; ⟨f, hf⟩

theorem fusedLinearGelu_runPartition_mem (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (o : BlockOrder (.grid (matrixGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv (fusedLinearGeluAlg inputs outputs block addBias) o s = some f) :
    (∀ r : Fin rows, ∀ c : Fin outputs,
      f.mem ⟨"y"⟩ (r.val * outputs + c.val) =
        MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward
          (linearVal s.mem inputs block addBias r.val c.val))) ∧
    (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => VeriTile.Bench.NanoGPT.GELU.forward
      (linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val))
    (fun t p => by simpa [matrixOffset] using fusedLinearGelu_exec inputs outputs block addBias (t.withGridIndex p))
    (fun i m₁ m₂ h => congrArg VeriTile.Bench.NanoGPT.GELU.forward
      (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide) i m₁ m₂ h))
    (fun p m => by
      simpa [matrixOffset] using
        fusedLinearGelu_covers inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h) o hf
  refine ⟨fun r c => by simpa using h.1 (matrixIdx r c), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt := matrixOffset_lt p
    have hEq := congrArg Prod.snd hp
    omega

/-- Access frame for negative control `fusedLinearNoGeluAlg` (= `fusedLinearNoResidualAlg`). -/
def fusedLinearNoGeluFrame (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    GridAccessFrame .triv (fusedLinearNoGeluAlg inputs outputs block addBias)
      (matrixGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun t p => by simpa [matrixOffset] using fusedLinearNoGelu_exec inputs outputs block addBias (t.withGridIndex p))
    (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide))
    (fun p m => by
      simpa [matrixOffset, fusedLinearNoGeluAlg, fusedLinearNoGelu,
        VeriTile.NanoGPT.Linear.Triton.Kernel.forward] using
        dot_covers ⟨"y"⟩ inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))

theorem fusedLinearNoGeluFrame_independent (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    (fusedLinearNoGeluFrame rows inputs outputs block addBias s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs) _ _ _ _
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h)

theorem fusedLinearNoGelu_allOrders (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    AllOrdersSucceed .triv (fusedLinearNoGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := fusedLinearNoGelu_exec inputs outputs block addBias t; ⟨f, hf⟩

theorem fusedLinearNoGelu_runPartition_mem (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (o : BlockOrder (.grid (matrixGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv (fusedLinearNoGeluAlg inputs outputs block addBias) o s = some f) :
    (∀ r : Fin rows, ∀ c : Fin outputs,
      f.mem ⟨"y"⟩ (r.val * outputs + c.val) =
        MemCell.real (linearVal s.mem inputs block addBias r.val c.val)) ∧
    (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun t p => by simpa [matrixOffset] using fusedLinearNoGelu_exec inputs outputs block addBias (t.withGridIndex p))
    (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide))
    (fun p m => by
      simpa [matrixOffset, fusedLinearNoGeluAlg, fusedLinearNoGelu,
        VeriTile.NanoGPT.Linear.Triton.Kernel.forward] using
        dot_covers ⟨"y"⟩ inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h) o hf
  refine ⟨fun r c => by simpa using h.1 (matrixIdx r c), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt := matrixOffset_lt p
    have hEq := congrArg Prod.snd hp
    omega

/-- Access frame for negative control 1B (`fusedLinearTanhGeluAlg`). -/
def fusedLinearTanhGeluFrame (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    GridAccessFrame .triv (fusedLinearTanhGeluAlg inputs outputs block addBias)
      (matrixGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => VeriTile.Examples.approxGeLUScalar
      (linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val))
    (fun t p => by simpa [matrixOffset] using fusedLinearTanhGelu_exec inputs outputs block addBias (t.withGridIndex p))
    (fun i m₁ m₂ h => congrArg VeriTile.Examples.approxGeLUScalar
      (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide) i m₁ m₂ h))
    (fun p m => by
      simpa [matrixOffset] using
        fusedLinearTanhGelu_covers inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))

theorem fusedLinearTanhGeluFrame_independent (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    (fusedLinearTanhGeluFrame rows inputs outputs block addBias s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs) _ _ _ _
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h)

theorem fusedLinearTanhGelu_allOrders (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    AllOrdersSucceed .triv (fusedLinearTanhGeluAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := fusedLinearTanhGelu_exec inputs outputs block addBias t; ⟨f, hf⟩

theorem fusedLinearTanhGelu_runPartition_mem (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (o : BlockOrder (.grid (matrixGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv (fusedLinearTanhGeluAlg inputs outputs block addBias) o s = some f) :
    (∀ r : Fin rows, ∀ c : Fin outputs,
      f.mem ⟨"y"⟩ (r.val * outputs + c.val) =
        MemCell.real (VeriTile.Examples.approxGeLUScalar
          (linearVal s.mem inputs block addBias r.val c.val))) ∧
    (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearReadRegs)
    (fun m p => VeriTile.Examples.approxGeLUScalar
      (linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val))
    (fun t p => by simpa [matrixOffset] using fusedLinearTanhGelu_exec inputs outputs block addBias (t.withGridIndex p))
    (fun i m₁ m₂ h => congrArg VeriTile.Examples.approxGeLUScalar
      (linearVal_det_regs inputs block addBias linearReadRegs (by decide) (by decide) (by decide) i m₁ m₂ h))
    (fun p m => by
      simpa [matrixOffset] using
        fusedLinearTanhGelu_covers inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearReadRegs] at h) o hf
  refine ⟨fun r c => by simpa using h.1 (matrixIdx r c), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt := matrixOffset_lt p
    have hEq := congrArg Prod.snd hp
    omega

/-- Access frame for Pair 2 pass 2 (`residualAddPassAlg` reading `"res"` and `"z"`, writing `"y"`). -/
def residualAddPassFrame (rows outputs : Nat) (s : BlockState) :
    GridAccessFrame .triv residualAddPassAlg (flatGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"y"⟩ flatOffset (fun _ => regionCells residualAddReadRegs)
    (fun m p => readCell m ⟨"res"⟩ (flatOffset p) + readCell m ⟨"z"⟩ (flatOffset p))
    (fun t p => by simpa [flatOffset] using residualAddPass_exec (t.withGridIndex p))
    (fun i m₁ m₂ h => by
      have hr := h ⟨"res"⟩ (flatOffset i) (by simp [regionCells, residualAddReadRegs])
      have hz := h ⟨"z"⟩ (flatOffset i) (by simp [regionCells, residualAddReadRegs])
      simp [readCell, BlockState.readMem, hr, hz])
    (fun p m => by simpa [flatOffset] using residualAddPass_covers ({ s with mem := m }.withGridIndex p))

theorem residualAddPassFrame_independent (rows outputs : Nat) (s : BlockState) :
    (residualAddPassFrame rows outputs s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"y"⟩ flatOffset (fun _ => regionCells residualAddReadRegs) _ _ _ _
    flatOffset_injective (fun _ _ h => by simp [regionCells, residualAddReadRegs] at h)

theorem residualAddPass_allOrders (rows outputs : Nat) (s : BlockState) :
    AllOrdersSucceed .triv residualAddPassAlg (.grid (flatGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := residualAddPass_exec t; ⟨f, hf⟩

theorem residualAddPass_runPartition_mem (rows outputs : Nat) (s : BlockState)
    (o : BlockOrder (.grid (flatGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv residualAddPassAlg o s = some f) :
    (∀ j : Fin (rows * outputs),
      f.mem ⟨"y"⟩ j.val =
        MemCell.real (readCell s.mem ⟨"res"⟩ j.val + readCell s.mem ⟨"z"⟩ j.val)) ∧
    (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"y"⟩ flatOffset (fun _ => regionCells residualAddReadRegs)
    (fun m p => readCell m ⟨"res"⟩ (flatOffset p) + readCell m ⟨"z"⟩ (flatOffset p))
    (fun t p => by simpa [flatOffset] using residualAddPass_exec (t.withGridIndex p))
    (fun i m₁ m₂ h => by
      have hr := h ⟨"res"⟩ (flatOffset i) (by simp [regionCells, residualAddReadRegs])
      have hz := h ⟨"z"⟩ (flatOffset i) (by simp [regionCells, residualAddReadRegs])
      simp [readCell, BlockState.readMem, hr, hz])
    (fun p m => by simpa [flatOffset] using residualAddPass_covers ({ s with mem := m }.withGridIndex p))
    flatOffset_injective (fun _ _ h => by simp [regionCells, residualAddReadRegs] at h) o hf
  refine ⟨fun j => by simpa using h.1 (flatIdx j), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt : flatOffset p < rows * outputs := (p (0 : Fin 1)).isLt
    have hEq := congrArg Prod.snd hp
    omega

/-- Access frame for Pair 2 fused kernel (`fusedLinearResidualAlg`). -/
def fusedLinearResidualFrame (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    GridAccessFrame .triv (fusedLinearResidualAlg inputs outputs block addBias)
      (matrixGrid rows outputs) s :=
  pointwiseFrame _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearResidualReadRegs)
    (fun m p => readCell m ⟨"res"⟩ (matrixOffset p) +
      linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun t p => by simpa [matrixOffset] using fusedLinearResidual_exec inputs outputs block addBias (t.withGridIndex p))
    (fun i m₁ m₂ h => by
      have hres := h ⟨"res"⟩ (matrixOffset i) (by simp [regionCells, linearResidualReadRegs])
      have hlin := linearVal_det_regs inputs block addBias linearResidualReadRegs
        (by decide) (by decide) (by decide) i m₁ m₂ h
      simp [readCell, BlockState.readMem, hres, hlin])
    (fun p m => by
      simpa [matrixOffset] using
        fusedLinearResidual_covers inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))

theorem fusedLinearResidualFrame_independent (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) :
    (fusedLinearResidualFrame rows inputs outputs block addBias s).Independent :=
  pointwiseFrame_independent _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearResidualReadRegs) _ _ _ _
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearResidualReadRegs] at h)

theorem fusedLinearResidual_allOrders (rows inputs outputs block : Nat) (addBias : Bool) (s : BlockState) :
    AllOrdersSucceed .triv (fusedLinearResidualAlg inputs outputs block addBias)
      (.grid (matrixGrid rows outputs)) s :=
  pointwise_allOrders _ _ s fun t =>
    let ⟨f, hf, _⟩ := fusedLinearResidual_exec inputs outputs block addBias t; ⟨f, hf⟩

theorem fusedLinearResidual_runPartition_mem (rows inputs outputs block : Nat) (addBias : Bool)
    (s : BlockState) (o : BlockOrder (.grid (matrixGrid rows outputs))) {f : BlockState}
    (hf : runPartition .triv (fusedLinearResidualAlg inputs outputs block addBias) o s = some f) :
    (∀ r : Fin rows, ∀ c : Fin outputs,
      f.mem ⟨"y"⟩ (r.val * outputs + c.val) =
        MemCell.real (readCell s.mem ⟨"res"⟩ (r.val * outputs + c.val) +
          linearVal s.mem inputs block addBias r.val c.val)) ∧
    (∀ reg n, (reg ≠ ⟨"y"⟩ ∨ rows * outputs ≤ n) → f.mem reg n = s.mem reg n) := by
  have h := pointwise_runPartition_mem _ _ s ⟨"y"⟩ matrixOffset (fun _ => regionCells linearResidualReadRegs)
    (fun m p => readCell m ⟨"res"⟩ (matrixOffset p) +
      linearVal m inputs block addBias (p (0 : Fin 2)).val (p (1 : Fin 2)).val)
    (fun t p => by simpa [matrixOffset] using fusedLinearResidual_exec inputs outputs block addBias (t.withGridIndex p))
    (fun i m₁ m₂ h => by
      have hres := h ⟨"res"⟩ (matrixOffset i) (by simp [regionCells, linearResidualReadRegs])
      have hlin := linearVal_det_regs inputs block addBias linearResidualReadRegs
        (by decide) (by decide) (by decide) i m₁ m₂ h
      simp [readCell, BlockState.readMem, hres, hlin])
    (fun p m => by
      simpa [matrixOffset] using
        fusedLinearResidual_covers inputs outputs block addBias ({ s with mem := m }.withGridIndex p)
          (p (0 : Fin 2)).val (p (1 : Fin 2)).val (by simp) (by simp))
    matrixOffset_injective (fun _ _ h => by simp [regionCells, linearResidualReadRegs] at h) o hf
  refine ⟨fun r c => by simpa using h.1 (matrixIdx r c), fun reg n hout => h.2 reg n fun p hp => ?_⟩
  rcases hout with hreg | hn
  · exact hreg (congrArg Prod.fst hp)
  · have hlt := matrixOffset_lt p
    have hEq := congrArg Prod.snd hp
    omega

#axiomsClean linearToScratchFrame_independent
#axiomsClean linearToScratch_allOrders
#axiomsClean linearToScratch_runPartition_mem
#axiomsClean geluPassFrame_independent
#axiomsClean geluPass_allOrders
#axiomsClean geluPass_runPartition_mem
#axiomsClean fusedLinearGeluFrame_independent
#axiomsClean fusedLinearGelu_allOrders
#axiomsClean fusedLinearGelu_runPartition_mem
#axiomsClean fusedLinearNoGeluFrame_independent
#axiomsClean fusedLinearNoGelu_allOrders
#axiomsClean fusedLinearNoGelu_runPartition_mem
#axiomsClean fusedLinearTanhGeluFrame_independent
#axiomsClean fusedLinearTanhGelu_allOrders
#axiomsClean fusedLinearTanhGelu_runPartition_mem
#axiomsClean residualAddPassFrame_independent
#axiomsClean residualAddPass_allOrders
#axiomsClean residualAddPass_runPartition_mem
#axiomsClean fusedLinearResidualFrame_independent
#axiomsClean fusedLinearResidual_allOrders
#axiomsClean fusedLinearResidual_runPartition_mem

end
end VeriTile.Bench.Equiv.NanoGPTFusion
