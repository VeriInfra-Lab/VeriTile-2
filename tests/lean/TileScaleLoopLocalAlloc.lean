import VeriTile.TileLang.Scale.LoopLocalAlloc
import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 gap 2, option (c) (owner list 85): state-dependent arbitrary-value in-loop `T.alloc_local`
semantics (`DistState → Addr → MemCell`), store-before-read obligation, K28 `Program.threadBody` /
`UnifiedLaunch.launchBody` admission, K28 universal-oracle theorems, stale-value and
iteration-varying executor probes, and K22 missing-`T.clear` refusal retention. -/

namespace VeriTile.Tests.TileScaleLoopLocalAlloc
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.LoopLocalAlloc

private def k22 := VeriTile.Bench.References.GetDispatchLayout.program
private def k28 := VeriTile.Bench.References.CombinePatched.programP1
private def k28Norm := UnifiedLaunch.dropRankTensor k28

private def kernelBody (p : Program) : List Statement :=
  match Alloc.parts p with | .ok pts => pts.body | .error _ => []

private def outerOf (p : Program) : List Name :=
  match Alloc.parts p with | .ok pts => pts.host ++ pts.binders | .error _ => []

private def bindersOf (p : Program) : List Name :=
  match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]

mutual
private def mapLoopsS (f : List Statement → List Statement) : Statement → Statement
  | .loop bs it args body => .loop bs it args (f (mapLoopsL f body))
  | .branch c a b => .branch c (mapLoopsL f a) (mapLoopsL f b)
  | .whileLoop c body => .whileLoop c (mapLoopsL f body)
  | s => s

private def mapLoopsL (f : List Statement → List Statement) : List Statement → List Statement
  | [] => []
  | s :: ss => mapLoopsS f s :: mapLoopsL f ss
end

private def mapLoops (f : List Statement → List Statement) (ss : List Statement) : List Statement :=
  mapLoopsL f ss

mutual
private def collectStmtsS (p : Statement → Bool) : Statement → List Statement
  | s@(.branch _ y n) => (if p s then [s] else []) ++ collectStmtsL p y ++ collectStmtsL p n
  | s@(.loop _ _ _ b) => (if p s then [s] else []) ++ collectStmtsL p b
  | s@(.whileLoop _ b) => (if p s then [s] else []) ++ collectStmtsL p b
  | s@(.role _ b) => (if p s then [s] else []) ++ collectStmtsL p b
  | s@(.kernel _ _ b) => (if p s then [s] else []) ++ collectStmtsL p b
  | s => if p s then [s] else []

private def collectStmtsL (p : Statement → Bool) : List Statement → List Statement
  | [] => []
  | s :: ss => collectStmtsS p s ++ collectStmtsL p ss
end

private def collectStmts (p : Statement → Bool) (ss : List Statement) : List Statement :=
  collectStmtsL p ss

/-! ## 1. K28 enters `Program.threadBody` and `UnifiedLaunch.launchBody` -/

-- K28 enters `Program.threadBody` and records all four in-loop `T.alloc_local` buffers
-- (`topk_ranks` DC:294, `slot_indices` DC:295, `recv_value` DC:305, `values` DC:306).
#guard match k28.threadBody with
  | .ok tb =>
    [`topk_ranks, `slot_indices, `recv_value, `values].all fun n =>
      tb.allocs.any fun a => a.name == n && (a.form matches .local ..)
  | .error _ => Bool.false

-- K28 enters `UnifiedLaunch.launchBody` cleanly.
#guard match UnifiedLaunch.launchBody (outerOf k28Norm) (kernelBody k28Norm) with
  | .ok (some allocs, _) =>
    [`topk_ranks, `slot_indices, `recv_value, `values].all fun n =>
      allocs.any fun a => a.name == n && (a.form matches .local ..)
  | _ => Bool.false

/-! ## 2. K22 missing-`T.clear` refusal stays RED, and read-before-store on K28 is refused RED -/

private def isClearInRank (s : Statement) : Bool :=
  s matches .invoke `T.clear [.pos (.ident `is_in_rank)]

private def refusalOf (p : Program) (body : List Statement) : String :=
  match Alloc.parts p with
  | .error e => e
  | .ok pts =>
    match Scale.scopedBody p.mode (pts.host ++ pts.binders ++ Macro.stmtsRefs pts.outside) body with
    | .ok _ => "accepted"
    | .error e => e

-- K22 with `T.clear(is_in_rank)` present stays accepted.
#guard refusalOf k22 (kernelBody k22) == "accepted"

-- K22 with `T.clear(is_in_rank)` removed MUST stay refused (read-modify-write `is_in_rank[rank_idx] += 1`
-- reads before any pure store).
#guard refusalOf k22 (mapLoops (·.filter (!isClearInRank ·)) (kernelBody k22)) ==
  "only scalar allocations inside serial loops"

-- Mutating K28 by inserting a read of `topk_ranks[0]` right after `topk_ranks = T.alloc_local(...)`
-- (before the store loop `for i`) MUST be refused.
private def readTopkEarly : Statement :=
  .assign (.variable `bad_probe) (.index `topk_ranks [.atIndex (.integer 0)])

private def insertAfterTopkAlloc : List Statement → List Statement
  | [] => []
  | s@(.assign (.variable `topk_ranks) (.call `T.alloc_local _)) :: ss =>
    s :: readTopkEarly :: ss
  | s :: ss => s :: insertAfterTopkAlloc ss

#guard refusalOf k28 (mapLoops insertAfterTopkAlloc (kernelBody k28)) ==
  "only scalar allocations inside serial loops"

-- Non-local forms (`T.alloc_shared`, `T.alloc_fragment`) inside loops stay refused even if stored.
private def loopSharedStore : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 2)]
    [.assign (.variable `s) (.call `T.alloc_shared [.pos (.list [.integer 4]), .pos (.string "int32")]),
     .assign (.index `s [.atIndex (.integer 0)]) (.integer 1)]]

#guard match Scale.scopedBody .tileScale [] loopSharedStore with
  | .error "only scalar allocations inside serial loops" => Bool.true
  | _ => Bool.false

-- `localFirstStoreOK` unit guards:
-- pure store then read -> true; augmented update before store -> false; no store -> false.
private def z0 : List Index := [.atIndex (.integer 0)]
#guard Scale.localFirstStoreOK `a [.assign (.index `a z0) (.integer 1), .assign (.variable `y) (.index `a z0)] == Bool.true
#guard Scale.localFirstStoreOK `a [.update (.index `a z0) .add (.integer 1)] == Bool.false
#guard Scale.localFirstStoreOK `a [.assign (.variable `y) (.index `a z0), .assign (.index `a z0) (.integer 1)] == Bool.false
#guard Scale.localFirstStoreOK `a [.invoke `T.clear [.pos (.ident `b)]] == Bool.false

/-! ## 3. K28 quoted-launch start & cleared rows after Option (c) -/

private def σ2 : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private def baseConsts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 2),
   (`num_experts, .integer 4),
   (`num_channels, .integer 2),
   (`num_tokens, .integer 4),
   (`num_recv_tokens, .integer 4),
   (`hidden, .integer 8),
   (`num_topk, .integer 2),
   (`expert_alignment, .integer 1),
   (`num_max_send_tokens, .integer 2),
   (`num_recv_buffer_tokens, .integer 4),
   (`num_worst_tokens, .integer 0),
   (`num_warps_per_rank, .integer 3),
   (`num_threads_per_rank, .integer 96),
   (`warps_per_rank, .integer 3),
   (`threads_per_rank, .integer 96),
   (`warps, .integer 24),
   (`num_warps, .integer 24),
   (`threads, .integer 768),
   (`experts_per_sm, .integer 2),
   (`ranks_per_sm, .integer 1),
   (`num_local_experts, .integer 2)]

private def k28Start (bx tx : Nat) : Except String Cursor := do
  let (allocs?, code) ← UnifiedLaunch.launchBody (outerOf k28Norm) (kernelBody k28Norm)
  let a0 : ScaleArgs :=
    { rank := 0, numRanks := 2, cta := ⟨0, [bx]⟩, grid := [2], binders := bindersOf k28Norm,
      threads := [768, 1, 1], threadCoord := [tx, 0, 0], tensors := [], allocs := [],
      consts := baseConsts, support := Ops.supportConservative }
  UnifiedLaunch.generatedStart (Nested.entry allocs? a0) σ2 code [] none

-- K28 quoted-launch start succeeds for both sender (`bx = 0, tx = 0`) and receiver (`bx = 1, tx = 0`),
-- clearing `T.shuffle_elect`, `T.tvm_warp_shuffle`, `T.warp_any`, `continue`, `T.vectorized`, and `**`.
#guard match k28Start 0 0, k28Start 1 0 with
  | .ok c0, .ok c1 =>
    !ShuffleElect.hasElectL c0.todo && !ShuffleElect.hasElectL c1.todo &&
    !LoopControl.hasContinue c0.todo && !LoopControl.hasContinue c1.todo &&
    !VectorizedDesugar.hasVectorized c0.todo && !VectorizedDesugar.hasVectorized c1.todo &&
    (collectStmts (fun | .loop [`token_idx] `T.serial _ _ => Bool.true | _ => Bool.false) c1.todo).length == 1
  | _, _ => Bool.false

-- On K28's quoted launch, `topk_ranks` (DC:294), `slot_indices` (DC:295), and `values` (DC:306)
-- clear `Exec.allocate` (while `recv_value` DC:305 uses symbolic `dtype`, which clears
-- `Exec.regionWithDtypes` once `dtype` is bound).
#guard match UnifiedLaunch.launchBody (outerOf k28Norm) (kernelBody k28Norm) with
  | .ok (some allocs, _) =>
    let a0 : ScaleArgs :=
      { rank := 0, numRanks := 2, cta := ⟨0, [1]⟩, grid := [2], binders := bindersOf k28Norm,
        threads := [768, 1, 1], threadCoord := [0, 0, 0], tensors := [], allocs := [],
        consts := baseConsts, support := Ops.supportConservative }
    let a := Nested.entry (some allocs) a0
    let w := a.worker
    let f0 : Expr.Frame := ⟨σ2, [], [], none⟩
    [`topk_ranks, `slot_indices, `values].all fun nm =>
      match a.allocs.find? (·.name == nm) with
      | some al => (Exec.allocate w.storage w.cta f0 al w.tid w.consts).isOk
      | none => Bool.false
  | _ => Bool.false

/-! ## 4. Real executor havoc probes & universal-oracle theorems on the QUOTED K28 (`CombinePatched`)
and K22 (`GetDispatchLayout`) bodies -/

/-- Incoming memory where every cell holds `7` (representing stale data from a prior iteration). -/
private def σPrev7 : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (7 : Int), (DistState.single default).context⟩

private def oracleConst (v : Int) : DistState → Addr → VeriTile.Triton.MemCell :=
  fun _ _ => VeriTile.Triton.MemCell.of .int v

private def oracleStale : DistState → Addr → VeriTile.Triton.MemCell :=
  fun σ p => σ.cell p

private def oracleStep10 : DistState → Addr → VeriTile.Triton.MemCell :=
  fun σ p => match (σ.cell p).readAs .int with
    | some v => VeriTile.Triton.MemCell.of .int (v + 10)
    | none => VeriTile.Triton.MemCell.of .int (0 : Int)

private def k28Worker (oracle : DistState → Addr → VeriTile.Triton.MemCell) : Option Worker :=
  match UnifiedLaunch.launchBody (outerOf k28Norm) (kernelBody k28Norm) with
  | .ok (some allocs, _) =>
    let a0 : ScaleArgs :=
      { rank := 0, numRanks := 2, cta := ⟨0, [1]⟩, grid := [2], binders := bindersOf k28Norm,
        threads := [768, 1, 1], threadCoord := [0, 0, 0], tensors := [], allocs := [],
        consts := baseConsts, support := Ops.supportConservative }
    let w := (Nested.entry (some allocs) a0).worker
    some { w with toContext := { w.toContext with localAllocOracle := oracle } }
  | _ => none

/-- Structurally recursive extractor for `nm = T.alloc_local(shape, dtype)` directly from the
quoted kernel AST (no `partial`, kernel-reducible). -/
private def quotedLocalAllocOf (body : List Statement) (nm : Name) : Option Allocation :=
  match (collectStmts (fun
    | .assign (.variable m) (.call `T.alloc_local [.pos _, .pos _]) => m == nm
    | _ => Bool.false) body).head? with
  | some (.assign (.variable m) (.call `T.alloc_local [.pos sh, .pos ty])) =>
    some ⟨m, .local sh ty⟩
  | _ => none

/-- Helper: extract the `Allocation` record for `nm` directly from the quoted
`CombinePatched.programP1` kernel body (also cross-checked against `k28.threadBody` above). -/
private def k28QuotedAlloc (nm : Name) : Option Allocation :=
  quotedLocalAllocOf (kernelBody k28) nm

/-- Helper: extract K28's OWN `DC:294` `topk_ranks = T.alloc_local(...)` statement directly from
the quoted `CombinePatched.programP1` kernel body. -/
private def k28QuotedTopkStmt : Option Statement :=
  (collectStmts (fun
    | .assign (.variable `topk_ranks) (.call `T.alloc_local _) => Bool.true
    | _ => Bool.false) (kernelBody k28)).head?

/-- Helper: extract K22's OWN `DL:128` `is_in_rank = T.alloc_local(...)` record directly from
`GetDispatchLayout.program`. -/
private def k22QuotedInRankAlloc : Option Allocation :=
  quotedLocalAllocOf (kernelBody k22) `is_in_rank

/-- Helper: extract K22's OWN inner `for` loop body starting at `DL:128` (`is_in_rank = T.alloc_local(...)`)
directly from `GetDispatchLayout.program`. -/
private def k22QuotedInRankLoopBody : List Statement :=
  match (collectStmts (fun
    | .loop _ `T.serial _ b =>
      b.any fun
        | .assign (.variable `is_in_rank) (.call `T.alloc_local _) => Bool.true
        | _ => Bool.false
    | _ => Bool.false) (kernelBody k22)).head? with
  | some (.loop _ _ _ b) => b
  | _ => []

/-- Allocate a quoted record with `Exec.allocate` under `oracle` starting from incoming memory
`σPrev7` (every cell `7`), then immediately evaluate `nm[idx]` before any store. -/
private def probeAllocThenRead (al : Allocation) (idx : Nat) (consts : List (Name × Expr.Scalar))
    (oracle : DistState → Addr → VeriTile.Triton.MemCell) : Except String Expr.Scalar := do
  let f0 : Expr.Frame := ⟨σPrev7, [], [], none⟩
  let f1 ← Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ f0 al (some 0) consts oracle Bool.true
  Expr.eval f1 (.index al.name [.atIndex (.integer idx)])

/-- Symbolic proof helper for `probeAllocThenRead` under a constant fresh-garbage oracle. -/
private theorem probeAllocThenRead_const_eq (nm : Name) (sh ty : Value)
    (consts : List (Name × Expr.Scalar)) (n idx : Nat) (v : Int) (hn : idx < n) (hi : idx < 2 ^ 31)
    (r : Expr.Region)
    (hreg : Exec.region { (Allocation.mk nm (.local sh ty)).addr ⟨0, [1]⟩ 0 0 with
        region := ⟨nm.toString⟩ } sh ty consts = .ok r)
    (haxes : r.axes = Expr.denseAxes [n]) (hdtype : r.dtype = .int) (hi64 : r.int64 = Bool.false) :
    probeAllocThenRead ⟨nm, .local sh ty⟩ idx consts (oracleConst v) =
      .ok (.integer (Int32.ofInt v).toInt) := by
  obtain ⟨f1, hAlloc, hNames, hIn, _⟩ :=
    LoopLocalAlloc.exec_allocate_local_havocs_const (fun n => n.toString) ⟨0, [1]⟩
      ⟨σPrev7, [], [], none⟩ nm sh ty (some 0) consts (fun _ => VeriTile.Triton.MemCell.of .int v) r hreg
  have hp : LoopLocalAlloc.InRegion r { r.base with offset := r.base.offset + idx } := by
    simp [LoopLocalAlloc.InRegion, Exec.regionSize, haxes, Expr.denseAxes, hn]
  have hcell : (f1.memory.cell { r.base with offset := r.base.offset + idx }).readAs .int = some v := by
    rw [hIn _ hp]; simp
  have hlu : f1.names.lookup nm = some (.region ⟨r.base, Expr.denseAxes [n], .int, Bool.false⟩) := by
    rw [hNames]
    cases r with
    | mk base axes dtype int64 =>
      simp only at haxes hdtype hi64; subst haxes; subst hdtype; subst hi64
      simp [List.lookup]
  have heval := LoopLocalAlloc.eval_index_1d_int f1 nm r.base n idx v hn hi hlu hcell
  unfold probeAllocThenRead oracleConst
  simp only [Bind.bind, Except.bind]
  rw [hAlloc]
  exact heval

/-- **Universal-oracle K28 `DC:294` (`topk_ranks`) theorem:** for EVERY state-dependent oracle `o`
and EVERY incoming frame `f`, allocating K28's quoted `DC:294` `topk_ranks` record through
`Exec.allocate` writes `o (maskedRegionState r f.memory) p` to every cell `p ∈ r` and leaves all
other cells untouched. -/
theorem k28_quoted_dc294_alloc_forall_oracle
    (o : DistState → Addr → VeriTile.Triton.MemCell) (f : Expr.Frame) :
    let r : Expr.Region :=
      ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`topk_ranks).toString⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
    ∃ al f', k28QuotedAlloc `topk_ranks = some al ∧
      Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ f al (some 0) baseConsts o Bool.true = .ok f' ∧
      (∀ p, InRegion r p → f'.memory.cell p = o (maskedRegionState r f.memory) p) ∧
      (∀ p, ¬ InRegion r p → f'.memory.cell p = f.memory.cell p) := by
  intro r
  have hlu : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
  have hreg : Exec.region { (Allocation.mk `topk_ranks (.local (.list [.ident `num_ranks]) (.string "int32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`topk_ranks).toString⟩ } (.list [.ident `num_ranks]) (.string "int32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, hlu, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  obtain ⟨f', hA, -, hIn, hOut⟩ :=
    LoopLocalAlloc.exec_allocate_local_havocs (fun n => n.toString) ⟨0, [1]⟩ f
      `topk_ranks (.list [.ident `num_ranks]) (.string "int32") (some 0) baseConsts o r hreg
  exact ⟨⟨`topk_ranks, .local (.list [.ident `num_ranks]) (.string "int32")⟩, f', rfl, hA, hIn, hOut⟩

/-- **Quoted K28 `DC:294` (`topk_ranks`) fresh-garbage witness:** starting from `σPrev7` (every cell
`7`), allocating K28's quoted `DC:294` `topk_ranks` record and reading `topk_ranks[1]` before any
store yields `11` under `oracleConst 11` and `29` under `oracleConst 29`. -/
theorem k28_quoted_dc294_alloc_havocs :
    ∃ al, k28QuotedAlloc `topk_ranks = some al ∧
      probeAllocThenRead al 1 baseConsts (oracleConst 11) = .ok (.integer 11) ∧
      probeAllocThenRead al 1 baseConsts (oracleConst 29) = .ok (.integer 29) := by
  let r : Expr.Region := ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`topk_ranks).toString⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
  have hlu : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
  have hreg : Exec.region { (Allocation.mk `topk_ranks (.local (.list [.ident `num_ranks]) (.string "int32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`topk_ranks).toString⟩ } (.list [.ident `num_ranks]) (.string "int32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, hlu, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  refine ⟨⟨`topk_ranks, .local (.list [.ident `num_ranks]) (.string "int32")⟩, rfl, ?_, ?_⟩
  · simpa using probeAllocThenRead_const_eq `topk_ranks (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 11 (by decide) (by decide) r hreg rfl rfl rfl
  · simpa using probeAllocThenRead_const_eq `topk_ranks (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 29 (by decide) (by decide) r hreg rfl rfl rfl

/-- **Universal-oracle K28 `DC:295` (`slot_indices`) theorem:** for EVERY state-dependent oracle `o`
and incoming frame `f`, allocating K28's quoted `DC:295` record writes `o (maskedRegionState r f.memory) p`
on `r` and preserves all cells outside `r`. -/
theorem k28_quoted_dc295_alloc_forall_oracle
    (o : DistState → Addr → VeriTile.Triton.MemCell) (f : Expr.Frame) :
    let r : Expr.Region :=
      ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`slot_indices).toString⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
    ∃ al f', k28QuotedAlloc `slot_indices = some al ∧
      Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ f al (some 0) baseConsts o Bool.true = .ok f' ∧
      (∀ p, InRegion r p → f'.memory.cell p = o (maskedRegionState r f.memory) p) ∧
      (∀ p, ¬ InRegion r p → f'.memory.cell p = f.memory.cell p) := by
  intro r
  have hlu : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
  have hreg : Exec.region { (Allocation.mk `slot_indices (.local (.list [.ident `num_ranks]) (.string "int32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`slot_indices).toString⟩ } (.list [.ident `num_ranks]) (.string "int32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, hlu, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  obtain ⟨f', hA, -, hIn, hOut⟩ :=
    LoopLocalAlloc.exec_allocate_local_havocs (fun n => n.toString) ⟨0, [1]⟩ f
      `slot_indices (.list [.ident `num_ranks]) (.string "int32") (some 0) baseConsts o r hreg
  exact ⟨⟨`slot_indices, .local (.list [.ident `num_ranks]) (.string "int32")⟩, f', rfl, hA, hIn, hOut⟩

/-- **Quoted K28 `DC:295` (`slot_indices`) fresh-garbage witness:** allocating K28's quoted `DC:295`
record on `σPrev7` and reading `slot_indices[1]` before any store yields `11` vs `29`. -/
theorem k28_quoted_dc295_alloc_havocs :
    ∃ al, k28QuotedAlloc `slot_indices = some al ∧
      probeAllocThenRead al 1 baseConsts (oracleConst 11) = .ok (.integer 11) ∧
      probeAllocThenRead al 1 baseConsts (oracleConst 29) = .ok (.integer 29) := by
  let r : Expr.Region := ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`slot_indices).toString⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
  have hlu : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
  have hreg : Exec.region { (Allocation.mk `slot_indices (.local (.list [.ident `num_ranks]) (.string "int32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`slot_indices).toString⟩ } (.list [.ident `num_ranks]) (.string "int32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, hlu, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  refine ⟨⟨`slot_indices, .local (.list [.ident `num_ranks]) (.string "int32")⟩, rfl, ?_, ?_⟩
  · simpa using probeAllocThenRead_const_eq `slot_indices (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 11 (by decide) (by decide) r hreg rfl rfl rfl
  · simpa using probeAllocThenRead_const_eq `slot_indices (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 29 (by decide) (by decide) r hreg rfl rfl rfl

/-- **Universal-oracle K28 `DC:306` (`values`) theorem:** for EVERY state-dependent oracle `o` and
incoming frame `f`, allocating K28's quoted `DC:306` float32 `[8]` buffer writes
`o (maskedRegionState r f.memory) p` on `r` and preserves all cells outside `r`. -/
theorem k28_quoted_dc306_alloc_forall_oracle
    (o : DistState → Addr → VeriTile.Triton.MemCell) (f : Expr.Frame) :
    let r : Expr.Region :=
      ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`values).toString⟩, 0⟩, Expr.denseAxes [8], .fp32, Bool.false⟩
    ∃ al f', k28QuotedAlloc `values = some al ∧
      Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ f al (some 0) baseConsts o Bool.true = .ok f' ∧
      (∀ p, InRegion r p → f'.memory.cell p = o (maskedRegionState r f.memory) p) ∧
      (∀ p, ¬ InRegion r p → f'.memory.cell p = f.memory.cell p) := by
  intro r
  have hreg : Exec.region { (Allocation.mk `values (.local (.list [.integer 8]) (.string "float32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`values).toString⟩ } (.list [.integer 8]) (.string "float32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  obtain ⟨f', hA, -, hIn, hOut⟩ :=
    LoopLocalAlloc.exec_allocate_local_havocs (fun n => n.toString) ⟨0, [1]⟩ f
      `values (.list [.integer 8]) (.string "float32") (some 0) baseConsts o r hreg
  exact ⟨⟨`values, .local (.list [.integer 8]) (.string "float32")⟩, f', rfl, hA, hIn, hOut⟩

/-- **Universal-oracle K28 `DC:305` (`recv_value`) theorem:** for EVERY state-dependent oracle `o`
and incoming state `σ`, resolving K28's quoted `DC:305` record with `"bfloat16"` via
`Exec.regionWithDtypes` and applying `Exec.havocLocalRegion` writes
`o (maskedRegionState r σ) p` on `r` and preserves all cells outside `r`. -/
theorem k28_quoted_dc305_regionWithDtypes_forall_oracle
    (o : DistState → Addr → VeriTile.Triton.MemCell) (σ : DistState) :
    let r : Expr.Region :=
      ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`recv_value).toString⟩, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩
    ∃ al, k28QuotedAlloc `recv_value = some al ∧
      al.form = .local (.list [.ident `num_ranks, .integer 8]) (.ident `dtype) ∧
      Exec.regionWithDtypes (al.addr ⟨0, [1]⟩ 0 0) (.list [.ident `num_ranks, .integer 8]) (.ident `dtype)
        baseConsts [(`dtype, "bfloat16")] = .ok r ∧
      (∀ p, InRegion r p → (Exec.havocLocalRegion r o σ).cell p = o (maskedRegionState r σ) p) ∧
      (∀ p, ¬ InRegion r p → (Exec.havocLocalRegion r o σ).cell p = σ.cell p) := by
  intro r
  refine ⟨⟨`recv_value, .local (.list [.ident `num_ranks, .integer 8]) (.ident `dtype)⟩, rfl, rfl, ?_, ?_, ?_⟩
  · have hlu : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
    have hdt : ([(`dtype, "bfloat16")] : List (Name × String)).lookup `dtype = some "bfloat16" := by decide
    simp only [Exec.regionWithDtypes, hdt, Exec.region, List.mapM, List.mapM.loop, hlu,
      Allocation.addr, AllocForm.space, Bind.bind, Except.bind, Pure.pure, Except.pure,
      List.reverse, List.reverseAux, r]
  · intro p hp
    exact Exec.havocLocalRegion_cell_in r o σ hp
  · intro p hp
    exact Exec.havocLocalRegion_cell_out r o σ hp

/-- **Universal-oracle K28 `DC:294` through `Exec.execStmt`:** for EVERY rounding model `R`, EVERY
state-dependent oracle `o`, and EVERY incoming frame `f`, stepping K28's extracted `DC:294`
`topk_ranks = T.alloc_local(...)` statement under `{ ... with localAllocOracle := o }` binds
`topk_ranks` and writes `o (maskedRegionState r f.memory) p` to every cell `p ∈ r` while preserving
all other cells. -/
theorem k28_quoted_execStmt_dc294_forall_oracle (R : VeriTile.Triton.RoundingModel)
    (o : DistState → Addr → VeriTile.Triton.MemCell) (f : Expr.Frame) :
    let al : Allocation := ⟨`topk_ranks, .local (.list [.ident `num_ranks]) (.string "int32")⟩
    let r : Expr.Region :=
      ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`topk_ranks).toString⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
    let c : Exec.Context :=
      { mode := .tileScale, rounding := R, support := Ops.supportConservative,
        allocs := [al], cta := ⟨0, [1]⟩, consts := baseConsts,
        localAllocOracle := o }
    ∃ st f',
      k28QuotedTopkStmt = some st ∧
      k28QuotedAlloc `topk_ranks = some al ∧
      Exec.execStmt c f st = .ok f' ∧
      f'.names = (`topk_ranks, .region r) :: f.names ∧
      (∀ p, InRegion r p → f'.memory.cell p = o (maskedRegionState r f.memory) p) ∧
      (∀ p, ¬ InRegion r p → f'.memory.cell p = f.memory.cell p) := by
  intro al r c
  let st : Statement := .assign (.variable `topk_ranks)
    (.call `T.alloc_local [.pos (.list [.ident `num_ranks]), .pos (.string "int32")])
  have hlu' : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
  have hreg : Exec.region { (Allocation.mk `topk_ranks (.local (.list [.ident `num_ranks]) (.string "int32"))).addr c.cta 0 0 with
      region := ⟨c.storage `topk_ranks⟩ } (.list [.ident `num_ranks]) (.string "int32") c.consts = .ok r := by
    simp only [c, Exec.region, List.mapM, List.mapM.loop, hlu', Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  obtain ⟨f', hAlloc, hNames, hIn, hOut⟩ :=
    LoopLocalAlloc.exec_allocate_local_havocs c.storage c.cta f
      `topk_ranks (.list [.ident `num_ranks]) (.string "int32") none c.consts o r hreg
  have hStep : Exec.execStmt c f st = .ok f' := by
    rw [Exec.execStmt_assign]
    simpa [c, st, al] using hAlloc
  exact ⟨st, f', rfl, rfl, hStep, hNames, hIn, hOut⟩

/-- **K28 worker context oracle wiring:** for EVERY state-dependent oracle `o`, whenever
`UnifiedLaunch.launchBody` succeeds on `k28Norm` (verified by the `#guard` in §1), `k28Worker o`
returns `some w` with `w.localAllocOracle = o`. -/
theorem k28Worker_has_oracle (o : DistState → Addr → VeriTile.Triton.MemCell)
    (allocs : List Allocation) (code : List Statement)
    (h : UnifiedLaunch.launchBody (outerOf k28Norm) (kernelBody k28Norm) = .ok (some allocs, code)) :
    ∃ w, k28Worker o = some w ∧ w.localAllocOracle = o := by
  unfold k28Worker
  rw [h]
  exact ⟨_, rfl, rfl⟩

/-! ## 5. Stale-value reuse, iteration-varying garbage, and fresh-garbage loop probes -/

private def staleCta : Cta := ⟨0, [0]⟩
private def aAlloc : Allocation := ⟨`a, .local (.list [.integer 1]) (.string "int32")⟩
private def rA : Expr.Region :=
  ⟨⟨.local staleCta 0, ⟨"a"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
private def rOut4 : Expr.Region :=
  ⟨⟨.global 0, ⟨"out"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

/-- Reviewer item 2 counterexample body:
`for i in T.serial(4): a = T.alloc_local([1], "int32"); if i % 2 == 0: a[0] = i; out[i] = a[0]`. -/
private def staleLoopBody : List Statement :=
  [.assign (.variable `a) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")]),
   .branch (.binary .eq (.binary .mod (.ident `i) (.integer 2)) (.integer 0))
     [.assign (.index `a [.atIndex (.integer 0)]) (.ident `i)]
     [],
   .assign (.index `out [.atIndex (.ident `i)]) (.index `a [.atIndex (.integer 0)])]

private def staleLoopStmt : Statement :=
  .loop [`i] `T.serial [.pos (.integer 4)] staleLoopBody

-- `localFirstStoreOK` admits the counterexample loop body (path-insensitive pre-check, option 2A).
#guard Scale.localFirstStoreOK `a (staleLoopBody.drop 1) == Bool.true
#guard match Scale.scopedBody .tileScale [`out] [staleLoopStmt] with | .ok _ => Bool.true | .error _ => Bool.false

/-- Store-free loop body for iteration-varying oracle probe:
`for i in T.serial(4): a = T.alloc_local([1], "int32"); out[i] = a[0]`. -/
private def noStoreLoopBody : List Statement :=
  [.assign (.variable `a) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")]),
   .assign (.index `out [.atIndex (.ident `i)]) (.index `a [.atIndex (.integer 0)])]

private def noStoreLoopStmt : Statement :=
  .loop [`i] `T.serial [.pos (.integer 4)] noStoreLoopBody

private def loopCtx (R : VeriTile.Triton.RoundingModel)
    (o : DistState → Addr → VeriTile.Triton.MemCell) : Exec.Context :=
  { mode := .tileScale, rounding := R, support := Ops.supportConservative,
    allocs := [aAlloc], cta := staleCta, storage := fun _ => "a", consts := [],
    localAllocOracle := o }

private theorem alloc_a_ok (c : Exec.Context) (f : Expr.Frame) (hc : c.cta = staleCta)
    (hsto : c.storage `a = "a") (hall : c.allocs = [aAlloc]) :
    Exec.execStmt c f (.assign (.variable `a)
      (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])) =
      .ok { f with
            memory := Exec.havocLocalRegion rA c.localAllocOracle f.memory,
            names := (`a, .region rA) :: f.names,
            fixed := `a :: f.fixed } := by
  have hreg : Exec.region { (Allocation.mk `a (.local (.list [.integer 1]) (.string "int32"))).addr c.cta 0 0 with
      region := ⟨c.storage `a⟩ } (.list [.integer 1]) (.string "int32") c.consts = .ok rA := by
    simp only [Exec.region, List.mapM, List.mapM.loop, Allocation.addr, AllocForm.space,
      hc, hsto, Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, rA]
  have hfind : c.allocs.find? (·.name == `a) = some aAlloc := by rw [hall]; rfl
  rw [Exec.execStmt_assign]
  simp only [hfind]
  unfold Exec.allocate
  simp only [aAlloc, Option.getD_none, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [hreg]
  rfl

open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem eval_mod2_eq0 (f : Expr.Frame) (k : Nat) (hk : k < 4)
    (hi : f.names.lookup `i = some (.integer k)) :
    Expr.eval f (.binary .eq (.binary .mod (.ident `i) (.integer 2)) (.integer 0)) =
      .ok (.boolean (decide (k % 2 = 0))) := by
  have hmf : (Binary.mod == Binary.floorDiv) = Bool.false := by decide
  have hk2 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
  rcases hk2 with rfl | rfl | rfl | rfl <;>
    simp [Expr.eval, Expr.binary, Expr.intOf, Expr.signed, Expr.int32, hi, hmf,
      Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.lookupView Expr.assign Expr.narrow Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem exec_stale_iter (R : VeriTile.Triton.RoundingModel)
    (o : DistState → Addr → VeriTile.Triton.MemCell) (σ : DistState)
    (k : Nat) (hk : k < 4) (vAfterAlloc : Int)
    (hv : ((Exec.havocLocalRegion rA o σ).cell rA.base).readAs .int = some vAfterAlloc) :
    let c := loopCtx R o
    let f0 : Expr.Frame := ⟨σ, [(`out, .region rOut4)], [], none⟩
    let σ1 := Exec.havocLocalRegion rA o σ
    let σ2 := if k % 2 = 0 then σ1.putCell rA.base (.of .int k) else σ1
    let readVal : Int := if k % 2 = 0 then (k : Int) else (Int32.ofInt vAfterAlloc).toInt
    Exec.iteration (Exec.execStmts c · staleLoopBody) f0 [(`i, .integer k)] =
      .ok { f0 with memory := σ2.putCell { rOut4.base with offset := k } (.of .int readVal) } := by
  intro c f0 σ1 σ2 readVal
  let fIn : Expr.Frame :=
    { f0 with names := (`i, .integer k) :: f0.names, fixed := `i :: f0.fixed }
  have h1 : Exec.execStmt c fIn
      (.assign (.variable `a) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])) =
      .ok { fIn with memory := σ1, names := (`a, .region rA) :: fIn.names, fixed := `a :: fIn.fixed } :=
    alloc_a_ok c fIn rfl rfl rfl
  let f1 : Expr.Frame :=
    { fIn with memory := σ1, names := (`a, .region rA) :: fIn.names, fixed := `a :: fIn.fixed }
  have hIA : (`i == `a) = Bool.false := by decide
  have hOA : (`out == `a) = Bool.false := by decide
  have hOI : (`out == `i) = Bool.false := by decide
  have hLookupI : f1.names.lookup `i = some (.integer k) := by
    simp [f1, fIn, List.lookup, hIA]
  have hCond : Expr.eval f1 (.binary .eq (.binary .mod (.ident `i) (.integer 2)) (.integer 0)) =
      .ok (.boolean (decide (k % 2 = 0))) :=
    eval_mod2_eq0 f1 k hk hLookupI
  have hBranch : Exec.execStmt c f1
      (.branch (.binary .eq (.binary .mod (.ident `i) (.integer 2)) (.integer 0))
        [.assign (.index `a [.atIndex (.integer 0)]) (.ident `i)] []) =
      .ok { f1 with memory := σ2 } := by
    unfold Exec.execStmt
    rw [Exec.Runtime.runStmt]
    change (do
      let .boolean b ← Expr.eval f1 (.binary .eq (.binary .mod (.ident `i) (.integer 2)) (.integer 0))
        | throw (Exec.localRuntime c).branchError
      if b then Exec.execStmts c f1 [.assign (.index `a [.atIndex (.integer 0)]) (.ident `i)]
      else Exec.execStmts c f1 []) = _
    rw [hCond]
    simp only [Bind.bind, Except.bind]
    by_cases hev : k % 2 = 0
    · simp only [hev, decide_true, ↓reduceIte]
      rw [Exec.execStmts_cons, Exec.execStmt_assign]
      have hEvalI : Expr.eval f1 (.ident `i) = .ok (.integer k) := by
        simp [Expr.eval, hLookupI, Pure.pure, Except.pure]
      have hStepA : Expr.step f1 (.assign (.index `a [.atIndex (.integer 0)]) (.ident `i)) =
          .ok { f1 with memory := σ1.putCell rA.base (.of .int (Int32.ofInt k).toInt) } := by
        simpa [rA, f1] using LoopLocalAlloc.step_assign_1d_int f1 `a rA.base 1 0 (.ident `i) k
          (by decide) (by decide) (by simp [f1, List.lookup, rA]) hEvalI
      have hK32 : (Int32.ofInt (k : Int)).toInt = (k : Int) := by
        have hk4 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
        rcases hk4 with rfl | rfl | rfl | rfl <;> decide
      rw [hK32] at hStepA
      simp only [hStepA, Bind.bind, Except.bind, Exec.execStmts_nil, σ2, hev, ↓reduceIte]
    · simp only [hev, decide_false, Bool.false_eq_true, ↓reduceIte]
      rw [Exec.execStmts_nil]
      simp only [σ2, hev, ↓reduceIte]
      rfl
  let f2 : Expr.Frame := { f1 with memory := σ2 }
  have hCellA : (f2.memory.cell rA.base).readAs .int = some (if k % 2 = 0 then (k : Int) else vAfterAlloc) := by
    by_cases hev : k % 2 = 0
    · simp [f2, σ2, hev, DistState.putCell, Function.update]
    · simp only [f2, σ2, hev, ↓reduceIte]; exact hv
  have hEvalA : Expr.eval f2 (.index `a [.atIndex (.integer 0)]) = .ok (.integer readVal) := by
    have he := LoopLocalAlloc.eval_index_1d_int f2 `a rA.base 1 0
      (if k % 2 = 0 then (k : Int) else vAfterAlloc) (by decide) (by decide)
      (by simp [f2, f1, List.lookup, rA]) (by simpa [rA] using hCellA)
    by_cases hev : k % 2 = 0
    · have hK32 : (Int32.ofInt (k : Int)).toInt = (k : Int) := by
        have hk4 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
        rcases hk4 with rfl | rfl | rfl | rfl <;> decide
      simpa [readVal, hev, hK32] using he
    · simpa [readVal, hev] using he
  have hEvalI2 : Expr.eval f2 (.ident `i) = .ok (.integer k) := by
    simp [Expr.eval, f2, hLookupI, Pure.pure, Except.pure]
  have hStepOut : Exec.execStmt c f2 (.assign (.index `out [.atIndex (.ident `i)])
      (.index `a [.atIndex (.integer 0)])) =
      .ok { f2 with memory := σ2.putCell { rOut4.base with offset := k } (.of .int readVal) } := by
    rw [Exec.execStmt_assign]
    have hK32 : (Int32.ofInt readVal).toInt = readVal := by
      by_cases hev : k % 2 = 0
      · have hk4 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
        simp only [readVal, hev, ↓reduceIte]
        rcases hk4 with rfl | rfl | rfl | rfl <;> decide
      · simp only [readVal, hev, ↓reduceIte]
        exact congrArg Int32.toInt (Int32.ofInt_toInt _)
    have hsub : Expr.subscripts f2 [.atIndex (.ident `i)] = .ok [.point k] := by
      simp [Expr.subscripts, Expr.integer, hEvalI2, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : rOut4.select [.point k] = .ok ⟨{ rOut4.base with offset := k }, [], .int, Bool.false⟩ := by
      unfold Expr.Region.select
      simp [rOut4, Expr.denseAxes, hk, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hluOut : Expr.lookupView f2 `out = .ok rOut4 := by
      simp [Expr.lookupView, f2, f1, fIn, f0, List.lookup, hOA, hOI]
    simp only [Expr.step, hEvalA, Bind.bind, Except.bind, Expr.assign, hluOut, hsub, hsel,
      List.isEmpty_nil, ↓reduceIte, Bool.false_eq_true, Expr.narrow, hK32, Pure.pure, Except.pure, f2]
  have hBody : Exec.execStmts c fIn staleLoopBody =
      .ok { f2 with memory := σ2.putCell { rOut4.base with offset := k } (.of .int readVal) } := by
    simp only [staleLoopBody, Exec.execStmts_cons, Exec.execStmts_nil, Bind.bind, Except.bind]
    rw [h1]; dsimp only
    rw [hBranch]; dsimp only
    rw [hStepOut]
  simp only [Exec.iteration, List.map, List.cons_append, List.nil_append, Bind.bind, Except.bind,
    Pure.pure, Except.pure]
  dsimp only [fIn] at hBody
  rw [hBody]

open private Exec.runSerial Exec.intBound from VeriTile.TileLang.Exec.Stmt in
open private LoopForm.span LoopForm.single from VeriTile.TileLang.DSL.Loops in
/-- **Stale-value reuse probe (reviewer item 2 counterexample):**
Running `for i in T.serial(4): a = T.alloc_local([1], "int32"); if i % 2 == 0: a[0] = i; out[i] = a[0]`
through `Exec.execStmt` under the state-dependent stale-reuse oracle `oracleStale := fun σ p => σ.cell p`
produces `out = [0, 0, 2, 2]`, and explicitly `out[1] ≠ out[3]`. This shows that stale values
carried across loop iterations (register reuse) are reachable in the model. -/
theorem stale_reuse_counterexample_reachable (R : VeriTile.Triton.RoundingModel) :
    let c := loopCtx R oracleStale
    let f0 : Expr.Frame := ⟨σ2, [(`out, .region rOut4)], [], none⟩
    ∃ f', Exec.execStmt c f0 staleLoopStmt = .ok f' ∧
      f'.memory.cell { rOut4.base with offset := 0 } = .of .int (0 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 1 } = .of .int (0 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 2 } = .of .int (2 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 3 } = .of .int (2 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 1 } ≠ f'.memory.cell { rOut4.base with offset := 3 } := by
  intro c f0
  have hInA : rA.base ∈ Exec.regionCells rA := by
    simp [Exec.regionCells, Exec.regionSize, rA, Expr.denseAxes]
  have hStale : ∀ σ, (Exec.havocLocalRegion rA oracleStale σ).cell rA.base = σ.cell rA.base :=
    fun σ => Exec.havocLocalRegion_cell_in_stale rA σ hInA
  have hNeAO : ∀ k : Nat, rA.base ≠ { rOut4.base with offset := k } := fun k h => by
    have := congrArg Addr.space h; simp [rA, rOut4] at this
  have hLoop : Exec.execStmt c f0 staleLoopStmt =
      (List.range 4).foldlM (fun acc (k : Nat) =>
        Exec.iteration (Exec.execStmts c · staleLoopBody) acc [(`i, .integer (0 + 1 * k))]) f0 := by
    rw [staleLoopStmt, Exec.execStmt_loopForm]
    simp [Statement.loopForm, LoopForm.span, LoopForm.single, Exec.runLoop, Exec.runSerial,
      Exec.intBound, Expr.eval, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [hLoop]
  have hRange : List.range 4 = [0, 1, 2, 3] := rfl
  rw [hRange]
  simp only [List.foldlM_cons, List.foldlM_nil, Int.zero_add, Int.one_mul]
  have h0 : ((Exec.havocLocalRegion rA oracleStale σ2).cell rA.base).readAs .int = some 0 := by
    rw [hStale]; simp [σ2]
  have hi0 := exec_stale_iter R oracleStale σ2 0 (by decide) 0 h0
  dsimp only at hi0
  simp only [↓reduceIte] at hi0
  rw [hi0]
  simp only [Bind.bind, Except.bind]
  set σA0 := (Exec.havocLocalRegion rA oracleStale σ2).putCell rA.base (.of .int (0 : Nat))
  set σB0 := σA0.putCell { rOut4.base with offset := 0 } (.of .int (0 : Nat))
  have h1 : ((Exec.havocLocalRegion rA oracleStale σB0).cell rA.base).readAs .int = some 0 := by
    rw [hStale]; simp [σB0, σA0, DistState.putCell, Function.update, hNeAO 0]
  have hi1 := exec_stale_iter R oracleStale σB0 1 (by decide) 0 h1
  dsimp only at hi1
  simp only [Nat.one_mod, one_ne_zero, ↓reduceIte] at hi1
  rw [hi1]
  dsimp only
  set σB1 := (Exec.havocLocalRegion rA oracleStale σB0).putCell { rOut4.base with offset := 1 }
    (.of .int (Int32.ofInt 0).toInt)
  have h2 : ((Exec.havocLocalRegion rA oracleStale σB1).cell rA.base).readAs .int = some 0 := by
    rw [hStale]; simp [σB1, DistState.putCell, Function.update, hNeAO 1, hStale, σB0, σA0, hNeAO 0]
  have hi2 := exec_stale_iter R oracleStale σB1 2 (by decide) 0 h2
  dsimp only at hi2
  simp only [Nat.mod_self, ↓reduceIte] at hi2
  rw [hi2]
  dsimp only
  set σA2 := (Exec.havocLocalRegion rA oracleStale σB1).putCell rA.base (.of .int (2 : Nat))
  set σB2 := σA2.putCell { rOut4.base with offset := 2 } (.of .int (2 : Nat))
  have h3 : ((Exec.havocLocalRegion rA oracleStale σB2).cell rA.base).readAs .int = some 2 := by
    rw [hStale]; simp [σB2, σA2, DistState.putCell, Function.update, hNeAO 2]
  have hi3 := exec_stale_iter R oracleStale σB2 3 (by decide) 2 h3
  dsimp only at hi3
  simp only [show (3 : Nat) % 2 ≠ 0 by decide, ↓reduceIte] at hi3
  rw [hi3]
  simp only [Pure.pure, Except.pure]
  have hOutNotA : ∀ k : Nat, { rOut4.base with offset := k } ∉ Exec.regionCells rA := fun k h => by
    have := h.1; simp [rA, rOut4] at this
  have hOutPres : ∀ σ k, (Exec.havocLocalRegion rA oracleStale σ).cell { rOut4.base with offset := k } =
      σ.cell { rOut4.base with offset := k } :=
    fun σ k => Exec.havocLocalRegion_cell_out rA oracleStale σ (hOutNotA k)
  have hI0 : (Int32.ofInt 0).toInt = 0 := by decide
  have hI2 : (Int32.ofInt 2).toInt = 2 := by decide
  have hNeOA : ∀ k : Nat, ({ rOut4.base with offset := k } : Addr) ≠ rA.base :=
    fun k h => hNeAO k h.symm
  have hNeOO : ∀ j k : Nat, j ≠ k → ({ rOut4.base with offset := j } : Addr) ≠ { rOut4.base with offset := k } :=
    fun _ _ hne h => hne (congrArg Addr.offset h)
  refine ⟨_, rfl, ?_, ?_, ?_, ?_, ?_⟩
  · simp [DistState.putCell, Function.update, hOutPres, σB2, σA2, σB1, σB0, σA0, hNeOA,
      hNeOO 0 3 (by decide), hNeOO 0 2 (by decide), hNeOO 0 1 (by decide)]
  · simp [DistState.putCell, Function.update, hOutPres, σB2, σA2, σB1, hNeOA,
      hNeOO 1 3 (by decide), hNeOO 1 2 (by decide)]
  · simp [DistState.putCell, Function.update, hOutPres, σB2, hNeOO 2 3 (by decide)]
  · simp [DistState.putCell, Function.update]
  · simp only [DistState.putCell, Function.update, hOutPres, σB2, σA2, σB1, hNeOA, hI0, hI2,
      hNeOO 1 3 (by decide), hNeOO 1 2 (by decide)]
    intro hEq
    have hR := congrArg (fun m => m.readAs .int) hEq
    simp at hR

open private Expr.lookupView Expr.assign Expr.narrow Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem exec_noStore_iter (R : VeriTile.Triton.RoundingModel)
    (o : DistState → Addr → VeriTile.Triton.MemCell) (σ : DistState)
    (k : Nat) (hk : k < 4) (vAfterAlloc : Int)
    (hv : ((Exec.havocLocalRegion rA o σ).cell rA.base).readAs .int = some vAfterAlloc) :
    let c := loopCtx R o
    let f0 : Expr.Frame := ⟨σ, [(`out, .region rOut4)], [], none⟩
    let σ1 := Exec.havocLocalRegion rA o σ
    let readVal : Int := (Int32.ofInt vAfterAlloc).toInt
    Exec.iteration (Exec.execStmts c · noStoreLoopBody) f0 [(`i, .integer k)] =
      .ok { f0 with memory := σ1.putCell { rOut4.base with offset := k } (.of .int readVal) } := by
  intro c f0 σ1 readVal
  let fIn : Expr.Frame :=
    { f0 with names := (`i, .integer k) :: f0.names, fixed := `i :: f0.fixed }
  have h1 : Exec.execStmt c fIn
      (.assign (.variable `a) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])) =
      .ok { fIn with memory := σ1, names := (`a, .region rA) :: fIn.names, fixed := `a :: fIn.fixed } :=
    alloc_a_ok c fIn rfl rfl rfl
  let f1 : Expr.Frame :=
    { fIn with memory := σ1, names := (`a, .region rA) :: fIn.names, fixed := `a :: fIn.fixed }
  have hIA : (`i == `a) = Bool.false := by decide
  have hOA : (`out == `a) = Bool.false := by decide
  have hOI : (`out == `i) = Bool.false := by decide
  have hEvalA : Expr.eval f1 (.index `a [.atIndex (.integer 0)]) = .ok (.integer readVal) :=
    LoopLocalAlloc.eval_index_1d_int f1 `a rA.base 1 0 vAfterAlloc (by decide) (by decide)
      (by simp [f1, List.lookup, rA]) (by simpa [rA, f1] using hv)
  have hEvalI : Expr.eval f1 (.ident `i) = .ok (.integer k) := by
    simp [Expr.eval, f1, fIn, List.lookup, hIA, Pure.pure, Except.pure]
  have hStepOut : Exec.execStmt c f1 (.assign (.index `out [.atIndex (.ident `i)])
      (.index `a [.atIndex (.integer 0)])) =
      .ok { f1 with memory := σ1.putCell { rOut4.base with offset := k } (.of .int readVal) } := by
    rw [Exec.execStmt_assign]
    have hK32 : (Int32.ofInt readVal).toInt = readVal :=
      congrArg Int32.toInt (Int32.ofInt_toInt _)
    have hsub : Expr.subscripts f1 [.atIndex (.ident `i)] = .ok [.point k] := by
      simp [Expr.subscripts, Expr.integer, hEvalI, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : rOut4.select [.point k] = .ok ⟨{ rOut4.base with offset := k }, [], .int, Bool.false⟩ := by
      unfold Expr.Region.select
      simp [rOut4, Expr.denseAxes, hk, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hluOut : Expr.lookupView f1 `out = .ok rOut4 := by
      simp [Expr.lookupView, f1, fIn, f0, List.lookup, hOA, hOI]
    simp only [Expr.step, hEvalA, Bind.bind, Except.bind, Expr.assign, hluOut, hsub, hsel,
      List.isEmpty_nil, ↓reduceIte, Bool.false_eq_true, Expr.narrow, hK32, Pure.pure, Except.pure, f1]
  have hBody : Exec.execStmts c fIn noStoreLoopBody =
      .ok { f1 with memory := σ1.putCell { rOut4.base with offset := k } (.of .int readVal) } := by
    simp only [noStoreLoopBody, Exec.execStmts_cons, Exec.execStmts_nil, Bind.bind, Except.bind]
    rw [h1]; dsimp only
    rw [hStepOut]
  simp only [Exec.iteration, List.map, List.cons_append, List.nil_append, Bind.bind, Except.bind,
    Pure.pure, Except.pure]
  dsimp only [fIn] at hBody
  rw [hBody]

open private Exec.runSerial Exec.intBound from VeriTile.TileLang.Exec.Stmt in
open private LoopForm.span LoopForm.single from VeriTile.TileLang.DSL.Loops in
/-- **Iteration-varying garbage probe:** even with ZERO stores to `a` inside the loop, the
state-dependent oracle `oracleStep10` advances `a[0]` by `+10` on each iteration, producing
`out = [10, 20, 30, 40]` across the 4 iterations of `for i in T.serial(4)`. -/
theorem iter_varying_garbage_reachable (R : VeriTile.Triton.RoundingModel) :
    let c := loopCtx R oracleStep10
    let f0 : Expr.Frame := ⟨σ2, [(`out, .region rOut4)], [], none⟩
    ∃ f', Exec.execStmt c f0 noStoreLoopStmt = .ok f' ∧
      f'.memory.cell { rOut4.base with offset := 0 } = .of .int (10 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 1 } = .of .int (20 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 2 } = .of .int (30 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 3 } = .of .int (40 : Int) := by
  intro c f0
  have hInA : rA.base ∈ Exec.regionCells rA := by
    simp [Exec.regionCells, Exec.regionSize, rA, Expr.denseAxes]
  have hStep : ∀ σ (v : Int), (σ.cell rA.base).readAs .int = some v →
      ((Exec.havocLocalRegion rA oracleStep10 σ).cell rA.base).readAs .int = some (v + 10) := by
    intro σ v hv
    rw [Exec.havocLocalRegion_cell_in rA oracleStep10 σ hInA]
    dsimp only [oracleStep10]
    have hsz : Exec.regionSize rA = 1 := rfl
    simp only [hsz, beq_self_eq_true, Bool.and_self, Nat.le_refl, true_and,
      Nat.lt_add_one, decide_true, ↓reduceIte, hv]
    simp
  have hNeAO : ∀ k : Nat, rA.base ≠ { rOut4.base with offset := k } := fun k h => by
    have := congrArg Addr.space h; simp [rA, rOut4] at this
  have hLoop : Exec.execStmt c f0 noStoreLoopStmt =
      (List.range 4).foldlM (fun acc (k : Nat) =>
        Exec.iteration (Exec.execStmts c · noStoreLoopBody) acc [(`i, .integer (0 + 1 * k))]) f0 := by
    rw [noStoreLoopStmt, Exec.execStmt_loopForm]
    simp [Statement.loopForm, LoopForm.span, LoopForm.single, Exec.runLoop, Exec.runSerial,
      Exec.intBound, Expr.eval, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [hLoop]
  have hRange : List.range 4 = [0, 1, 2, 3] := rfl
  rw [hRange]
  simp only [List.foldlM_cons, List.foldlM_nil, Int.zero_add, Int.one_mul]
  have hI10 : (Int32.ofInt 10).toInt = 10 := by decide
  have hI20 : (Int32.ofInt 20).toInt = 20 := by decide
  have hI30 : (Int32.ofInt 30).toInt = 30 := by decide
  have hI40 : (Int32.ofInt 40).toInt = 40 := by decide
  have h0 : ((Exec.havocLocalRegion rA oracleStep10 σ2).cell rA.base).readAs .int = some 10 :=
    hStep σ2 0 (by simp [σ2])
  have hi0 := exec_noStore_iter R oracleStep10 σ2 0 (by decide) 10 h0
  dsimp only at hi0; rw [hI10] at hi0
  rw [hi0]
  simp only [Bind.bind, Except.bind]
  set σB0 := (Exec.havocLocalRegion rA oracleStep10 σ2).putCell { rOut4.base with offset := 0 } (.of .int 10)
  have h1 : ((Exec.havocLocalRegion rA oracleStep10 σB0).cell rA.base).readAs .int = some 20 :=
    hStep σB0 10 (by simp [σB0, DistState.putCell, Function.update, hNeAO 0, h0])
  have hi1 := exec_noStore_iter R oracleStep10 σB0 1 (by decide) 20 h1
  dsimp only at hi1; rw [hI20] at hi1
  rw [hi1]
  dsimp only
  set σB1 := (Exec.havocLocalRegion rA oracleStep10 σB0).putCell { rOut4.base with offset := 1 } (.of .int 20)
  have h2 : ((Exec.havocLocalRegion rA oracleStep10 σB1).cell rA.base).readAs .int = some 30 :=
    hStep σB1 20 (by simp [σB1, DistState.putCell, Function.update, hNeAO 1, h1])
  have hi2 := exec_noStore_iter R oracleStep10 σB1 2 (by decide) 30 h2
  dsimp only at hi2; rw [hI30] at hi2
  rw [hi2]
  dsimp only
  set σB2 := (Exec.havocLocalRegion rA oracleStep10 σB1).putCell { rOut4.base with offset := 2 } (.of .int 30)
  have h3 : ((Exec.havocLocalRegion rA oracleStep10 σB2).cell rA.base).readAs .int = some 40 :=
    hStep σB2 30 (by simp [σB2, DistState.putCell, Function.update, hNeAO 2, h2])
  have hi3 := exec_noStore_iter R oracleStep10 σB2 3 (by decide) 40 h3
  dsimp only at hi3; rw [hI40] at hi3
  rw [hi3]
  simp only [Pure.pure, Except.pure]
  have hOutNotA : ∀ k : Nat, { rOut4.base with offset := k } ∉ Exec.regionCells rA := fun k h => by
    have := h.1; simp [rA, rOut4] at this
  have hOutPres : ∀ σ k, (Exec.havocLocalRegion rA oracleStep10 σ).cell { rOut4.base with offset := k } =
      σ.cell { rOut4.base with offset := k } :=
    fun σ k => Exec.havocLocalRegion_cell_out rA oracleStep10 σ (hOutNotA k)
  have hNeOO : ∀ j k : Nat, j ≠ k → ({ rOut4.base with offset := j } : Addr) ≠ { rOut4.base with offset := k } :=
    fun _ _ hne h => hne (congrArg Addr.offset h)
  refine ⟨_, rfl, ?_, ?_, ?_, ?_⟩
  · simp [DistState.putCell, Function.update, hOutPres, σB2, σB1, σB0,
      hNeOO 0 3 (by decide), hNeOO 0 2 (by decide), hNeOO 0 1 (by decide)]
  · simp [DistState.putCell, Function.update, hOutPres, σB2, σB1,
      hNeOO 1 3 (by decide), hNeOO 1 2 (by decide)]
  · simp [DistState.putCell, Function.update, hOutPres, σB2, hNeOO 2 3 (by decide)]
  · simp [DistState.putCell, Function.update]

open private Exec.runSerial Exec.intBound from VeriTile.TileLang.Exec.Stmt in
open private LoopForm.span LoopForm.single from VeriTile.TileLang.DSL.Loops in
/-- **Fresh-garbage witness on the counterexample loop:** under `oracleConst 11`, every odd
iteration observes the fresh oracle value `11` (`out[1] = 11`, `out[3] = 11`) while even
iterations overwrite `a[0]` with `i` (`out[0] = 0`, `out[2] = 2`). -/
theorem fresh_garbage_loop_witness (R : VeriTile.Triton.RoundingModel) :
    let c := loopCtx R (oracleConst 11)
    let f0 : Expr.Frame := ⟨σ2, [(`out, .region rOut4)], [], none⟩
    ∃ f', Exec.execStmt c f0 staleLoopStmt = .ok f' ∧
      f'.memory.cell { rOut4.base with offset := 0 } = .of .int (0 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 1 } = .of .int (11 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 2 } = .of .int (2 : Int) ∧
      f'.memory.cell { rOut4.base with offset := 3 } = .of .int (11 : Int) := by
  intro c f0
  have hInA : rA.base ∈ Exec.regionCells rA := by
    simp [Exec.regionCells, Exec.regionSize, rA, Expr.denseAxes]
  have hConst : ∀ σ, ((Exec.havocLocalRegion rA (oracleConst 11) σ).cell rA.base).readAs .int = some 11 := by
    intro σ
    unfold oracleConst
    rw [Exec.havocLocalRegion_cell_in_const rA (fun _ => .of .int 11) σ hInA]
    simp
  have hNeAO : ∀ k : Nat, rA.base ≠ { rOut4.base with offset := k } := fun k h => by
    have := congrArg Addr.space h; simp [rA, rOut4] at this
  have hLoop : Exec.execStmt c f0 staleLoopStmt =
      (List.range 4).foldlM (fun acc (k : Nat) =>
        Exec.iteration (Exec.execStmts c · staleLoopBody) acc [(`i, .integer (0 + 1 * k))]) f0 := by
    rw [staleLoopStmt, Exec.execStmt_loopForm]
    simp [Statement.loopForm, LoopForm.span, LoopForm.single, Exec.runLoop, Exec.runSerial,
      Exec.intBound, Expr.eval, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [hLoop]
  have hRange : List.range 4 = [0, 1, 2, 3] := rfl
  rw [hRange]
  simp only [List.foldlM_cons, List.foldlM_nil, Int.zero_add, Int.one_mul]
  have hI11 : (Int32.ofInt 11).toInt = 11 := by decide
  have hi0 := exec_stale_iter R (oracleConst 11) σ2 0 (by decide) 11 (hConst σ2)
  dsimp only at hi0
  simp only [↓reduceIte] at hi0
  rw [hi0]
  simp only [Bind.bind, Except.bind]
  set σB0 := ((Exec.havocLocalRegion rA (oracleConst 11) σ2).putCell rA.base (.of .int (0 : Nat))).putCell
    { rOut4.base with offset := 0 } (.of .int (0 : Nat))
  have hi1 := exec_stale_iter R (oracleConst 11) σB0 1 (by decide) 11 (hConst σB0)
  dsimp only at hi1
  simp only [Nat.one_mod, one_ne_zero, ↓reduceIte, hI11] at hi1
  rw [hi1]
  dsimp only
  set σB1 := (Exec.havocLocalRegion rA (oracleConst 11) σB0).putCell { rOut4.base with offset := 1 } (.of .int 11)
  have hi2 := exec_stale_iter R (oracleConst 11) σB1 2 (by decide) 11 (hConst σB1)
  dsimp only at hi2
  simp only [Nat.mod_self, ↓reduceIte] at hi2
  rw [hi2]
  dsimp only
  set σB2 := ((Exec.havocLocalRegion rA (oracleConst 11) σB1).putCell rA.base (.of .int (2 : Nat))).putCell
    { rOut4.base with offset := 2 } (.of .int (2 : Nat))
  have hi3 := exec_stale_iter R (oracleConst 11) σB2 3 (by decide) 11 (hConst σB2)
  dsimp only at hi3
  simp only [show (3 : Nat) % 2 ≠ 0 by decide, ↓reduceIte, hI11] at hi3
  rw [hi3]
  simp only [Pure.pure, Except.pure]
  have hOutNotA : ∀ k : Nat, { rOut4.base with offset := k } ∉ Exec.regionCells rA := fun k h => by
    have := h.1; simp [rA, rOut4] at this
  have hOutPres : ∀ σ k, (Exec.havocLocalRegion rA (oracleConst 11) σ).cell { rOut4.base with offset := k } =
      σ.cell { rOut4.base with offset := k } :=
    fun σ k => Exec.havocLocalRegion_cell_out rA (oracleConst 11) σ (hOutNotA k)
  have hNeOA : ∀ k : Nat, ({ rOut4.base with offset := k } : Addr) ≠ rA.base :=
    fun k h => hNeAO k h.symm
  have hNeOO : ∀ j k : Nat, j ≠ k → ({ rOut4.base with offset := j } : Addr) ≠ { rOut4.base with offset := k } :=
    fun _ _ hne h => hne (congrArg Addr.offset h)
  refine ⟨_, rfl, ?_, ?_, ?_, ?_⟩
  · simp [DistState.putCell, Function.update, hOutPres, σB2, σB1, σB0, hNeOA,
      hNeOO 0 3 (by decide), hNeOO 0 2 (by decide), hNeOO 0 1 (by decide)]
  · simp [DistState.putCell, Function.update, hOutPres, σB2, σB1, hNeOA,
      hNeOO 1 3 (by decide), hNeOO 1 2 (by decide)]
  · simp [DistState.putCell, Function.update, hOutPres, σB2, hNeOO 2 3 (by decide)]
  · simp [DistState.putCell, Function.update]

/-! ## 6. Quoted K22 refusal & havoc theorems -/

/-- **Quoted K22 missing-`T.clear` refusal theorem:**
On K22's extracted `DL:128` serial-loop body from `GetDispatchLayout.program`, removing
`T.clear(is_in_rank)` fails `Scale.localFirstStoreOK` (returning `false` at `is_in_rank[rank_idx] += 1`). -/
theorem k22_quoted_missing_clear_refused :
    Scale.localFirstStoreOK `is_in_rank
      ((k22QuotedInRankLoopBody.filter (!isClearInRank ·)).drop 1) = Bool.false := by
  decide

/-- **Quoted K22 `DL:128` (`is_in_rank`) executor havoc theorem:**
Allocating K22's extracted `DL:128` `is_in_rank` record on `σPrev7` and reading `is_in_rank[0]`
before any store/clear returns `11` vs `29`. -/
theorem k22_quoted_is_in_rank_alloc_havocs :
    ∃ al, k22QuotedInRankAlloc = some al ∧
      probeAllocThenRead al 0 baseConsts (oracleConst 11) = .ok (.integer 11) ∧
      probeAllocThenRead al 0 baseConsts (oracleConst 29) = .ok (.integer 29) := by
  let r : Expr.Region := ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`is_in_rank).toString⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
  have hlu : baseConsts.lookup `ranks_per_sm = some (.integer 1) := by decide
  have hreg : Exec.region { (Allocation.mk `is_in_rank (.local (.list [.ident `ranks_per_sm]) (.string "int32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`is_in_rank).toString⟩ } (.list [.ident `ranks_per_sm]) (.string "int32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, hlu, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  refine ⟨⟨`is_in_rank, .local (.list [.ident `ranks_per_sm]) (.string "int32")⟩, rfl, ?_, ?_⟩
  · simpa using probeAllocThenRead_const_eq `is_in_rank (.list [.ident `ranks_per_sm]) (.string "int32")
      baseConsts 1 0 11 (by decide) (by decide) r hreg rfl rfl rfl
  · simpa using probeAllocThenRead_const_eq `is_in_rank (.list [.ident `ranks_per_sm]) (.string "int32")
      baseConsts 1 0 29 (by decide) (by decide) r hreg rfl rfl rfl

/-! ## 7. Axiom audit -/

#axiomsClean LoopLocalAlloc.inRegionB_eq_true_iff
#axiomsClean LoopLocalAlloc.maskedRegionState_cell_in
#axiomsClean LoopLocalAlloc.havocRegion_mem_in
#axiomsClean LoopLocalAlloc.havocRegion_mem_in_const
#axiomsClean LoopLocalAlloc.havocRegion_mem_in_stale
#axiomsClean LoopLocalAlloc.havocRegion_mem_out
#axiomsClean LoopLocalAlloc.havocLocalRegion_cell_eq_havocRegion
#axiomsClean LoopLocalAlloc.exec_allocate_local_havocs
#axiomsClean LoopLocalAlloc.exec_allocate_local_havocs_const
#axiomsClean LoopLocalAlloc.exec_allocate_local_havocs_stale
#axiomsClean LoopLocalAlloc.exec_allocate_local_two_oracles
#axiomsClean LoopLocalAlloc.havocRegion_putCell_independent
#axiomsClean LoopLocalAlloc.havocRegion_read_before_store_depends
#axiomsClean LoopLocalAlloc.step_assign_1d_int
#axiomsClean LoopLocalAlloc.eval_index_1d_int
#axiomsClean LoopLocalAlloc.toy_store_then_read_ok
#axiomsClean LoopLocalAlloc.toy_unstored_slot_not_storeBeforeRead
#axiomsClean LoopLocalAlloc.toy_missing_clear_not_storeBeforeRead
#axiomsClean k28_quoted_dc294_alloc_forall_oracle
#axiomsClean k28_quoted_dc294_alloc_havocs
#axiomsClean k28_quoted_dc295_alloc_forall_oracle
#axiomsClean k28_quoted_dc295_alloc_havocs
#axiomsClean k28_quoted_dc306_alloc_forall_oracle
#axiomsClean k28_quoted_dc305_regionWithDtypes_forall_oracle
#axiomsClean k28_quoted_execStmt_dc294_forall_oracle
#axiomsClean k28Worker_has_oracle
#axiomsClean stale_reuse_counterexample_reachable
#axiomsClean iter_varying_garbage_reachable
#axiomsClean fresh_garbage_loop_witness
#axiomsClean k22_quoted_missing_clear_refused
#axiomsClean k22_quoted_is_in_rank_alloc_havocs

end VeriTile.Tests.TileScaleLoopLocalAlloc
