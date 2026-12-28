import VeriTile.TileLang.Scale.LoopLocalAlloc
import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 gap 2, option (c) (owner list 85): arbitrary-value in-loop `T.alloc_local` semantics,
store-before-read obligation, K28 `Program.threadBody` / `UnifiedLaunch.launchBody` admission,
K22 missing-`T.clear` refusal retention, and K28 quoted-launch row-inventory guards. -/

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

-- On K28's quoted launch, `topk_ranks` (DC:294) and `slot_indices` (DC:295) clear `Exec.allocate`,
-- and `values` (DC:306) clears `Exec.allocate` (while `recv_value` DC:305 uses symbolic `dtype`,
-- which clears `Exec.regionWithDtypes` once `dtype` is bound).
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

/-! ## 4. Real executor havoc probes & theorems on the QUOTED K28 (`CombinePatched`) and K22
(`GetDispatchLayout`) bodies (Items 1 & 3) -/

/-- Incoming memory where every cell holds `7` (representing stale data from a prior iteration). -/
private def σPrev7 : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (7 : Int), (DistState.single default).context⟩

private def oracleConst (v : Int) : Addr → VeriTile.Triton.MemCell :=
  fun _ => VeriTile.Triton.MemCell.of .int v

private def k28Worker (oracle : Addr → VeriTile.Triton.MemCell) : Option Worker :=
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
`σPrev7` (every cell `7`), then immediately evaluate `nm[idx]` before any store! -/
private def probeAllocThenRead (al : Allocation) (idx : Nat) (consts : List (Name × Expr.Scalar))
    (oracle : Addr → VeriTile.Triton.MemCell) : Except String Expr.Scalar := do
  let f0 : Expr.Frame := ⟨σPrev7, [], [], none⟩
  let f1 ← Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ f0 al (some 0) consts oracle Bool.true
  Expr.eval f1 (.index al.name [.atIndex (.integer idx)])

/-- Symbolic proof helper for `probeAllocThenRead`: directly invokes `exec_allocate_local_havocs`
and `eval_index_1d_int` so every quoted-kernel havoc test proves cleanly with standard axioms. -/
private theorem probeAllocThenRead_eq (nm : Name) (sh ty : Value) (consts : List (Name × Expr.Scalar))
    (n idx : Nat) (v : Int) (hn : idx < n) (hi : idx < 2 ^ 31)
    (r : Expr.Region)
    (hreg : Exec.region { (Allocation.mk nm (.local sh ty)).addr ⟨0, [1]⟩ 0 0 with
        region := ⟨nm.toString⟩ } sh ty consts = .ok r)
    (haxes : r.axes = Expr.denseAxes [n]) (hdtype : r.dtype = .int) (hi64 : r.int64 = Bool.false) :
    probeAllocThenRead ⟨nm, .local sh ty⟩ idx consts (oracleConst v) =
      .ok (.integer (Int32.ofInt v).toInt) := by
  obtain ⟨f1, hAlloc, hNames, hIn, _⟩ :=
    LoopLocalAlloc.exec_allocate_local_havocs (fun n => n.toString) ⟨0, [1]⟩
      ⟨σPrev7, [], [], none⟩ nm sh ty (some 0) consts (oracleConst v) r hreg
  have hp : LoopLocalAlloc.InRegion r { r.base with offset := r.base.offset + idx } := by
    simp [LoopLocalAlloc.InRegion, LoopLocalAlloc.regionSize, haxes, Expr.denseAxes, hn]
  have hcell : (f1.memory.cell { r.base with offset := r.base.offset + idx }).readAs .int = some v := by
    rw [hIn _ hp]; simp [oracleConst]
  have hlu : f1.names.lookup nm = some (.region ⟨r.base, Expr.denseAxes [n], .int, Bool.false⟩) := by
    rw [hNames]
    cases r with
    | mk base axes dtype int64 =>
      simp only at haxes hdtype hi64; subst haxes; subst hdtype; subst hi64
      simp [List.lookup]
  have heval := LoopLocalAlloc.eval_index_1d_int f1 nm r.base n idx v hn hi hlu hcell
  simp only [probeAllocThenRead, Bind.bind, Except.bind, hAlloc, heval]

/-- **Quoted K28 `DC:294` (`topk_ranks`) executor havoc probe (Item 1 & Item 3):**
Starting from `σPrev7` (every cell holds `7` from the prior iteration), allocating K28's OWN
`DC:294` `topk_ranks` record from `CombinePatched.programP1.threadBody` and immediately reading
`topk_ranks[1]` before any store yields `11` under `oracleConst 11` and `29` under `oracleConst 29`
(both differing from the prior iteration's `7` AND from each other!). -/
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
  · simpa using probeAllocThenRead_eq `topk_ranks (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 11 (by decide) (by decide) r hreg rfl rfl rfl
  · simpa using probeAllocThenRead_eq `topk_ranks (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 29 (by decide) (by decide) r hreg rfl rfl rfl

/-- **Quoted K28 `DC:295` (`slot_indices`) executor havoc probe (Item 1 & Item 3):**
Allocating K28's OWN `DC:295` `slot_indices` record from `CombinePatched.programP1.threadBody` on
`σPrev7` and immediately reading `slot_indices[1]` before any store yields `11` vs `29` (both `≠ 7`). -/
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
  · simpa using probeAllocThenRead_eq `slot_indices (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 11 (by decide) (by decide) r hreg rfl rfl rfl
  · simpa using probeAllocThenRead_eq `slot_indices (.list [.ident `num_ranks]) (.string "int32")
      baseConsts 2 1 29 (by decide) (by decide) r hreg rfl rfl rfl

/-- **Quoted K28 `DC:306` (`values`) executor havoc probe (Item 1 & Item 3):**
Allocating K28's OWN `DC:306` `values` record from `CombinePatched.programP1.threadBody` on
`σPrev7` (float32 `[8]` buffer) overwrites `values[0]` with `oracleConst` rather than keeping `7`. -/
theorem k28_quoted_dc306_alloc_havocs :
    ∃ al, k28QuotedAlloc `values = some al ∧
      (do
        let f1 ← Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ ⟨σPrev7, [], [], none⟩ al (some 0)
          baseConsts (oracleConst 11) Bool.true
        return (f1.memory.cell (al.addr ⟨0, [1]⟩ 0 0)).readAs .int) = .ok (some 11) ∧
      (do
        let f2 ← Exec.allocate (fun n => n.toString) ⟨0, [1]⟩ ⟨σPrev7, [], [], none⟩ al (some 0)
          baseConsts (oracleConst 29) Bool.true
        return (f2.memory.cell (al.addr ⟨0, [1]⟩ 0 0)).readAs .int) = .ok (some 29) := by
  let r : Expr.Region := ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`values).toString⟩, 0⟩, Expr.denseAxes [8], .fp32, Bool.false⟩
  have hreg : Exec.region { (Allocation.mk `values (.local (.list [.integer 8]) (.string "float32"))).addr ⟨0, [1]⟩ 0 0 with
      region := ⟨(`values).toString⟩ } (.list [.integer 8]) (.string "float32") baseConsts = .ok r := by
    simp only [Exec.region, List.mapM, List.mapM.loop, Allocation.addr, AllocForm.space,
      Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
  have hBase : LoopLocalAlloc.InRegion r r.base := by
    simp [LoopLocalAlloc.InRegion, LoopLocalAlloc.regionSize, r, Expr.denseAxes]
  refine ⟨⟨`values, .local (.list [.integer 8]) (.string "float32")⟩, rfl, ?_, ?_⟩
  · obtain ⟨f1, hA, _, hIn, _⟩ :=
      LoopLocalAlloc.exec_allocate_local_havocs (fun n => n.toString) ⟨0, [1]⟩
        ⟨σPrev7, [], [], none⟩ `values (.list [.integer 8]) (.string "float32") (some 0)
        baseConsts (oracleConst 11) r hreg
    have hc : (f1.memory.cell r.base).readAs .int = some 11 := by rw [hIn _ hBase]; simp [oracleConst]
    simpa [r, Bind.bind, Except.bind, Pure.pure, Except.pure, hA] using hc
  · obtain ⟨f2, hA, _, hIn, _⟩ :=
      LoopLocalAlloc.exec_allocate_local_havocs (fun n => n.toString) ⟨0, [1]⟩
        ⟨σPrev7, [], [], none⟩ `values (.list [.integer 8]) (.string "float32") (some 0)
        baseConsts (oracleConst 29) r hreg
    have hc : (f2.memory.cell r.base).readAs .int = some 29 := by rw [hIn _ hBase]; simp [oracleConst]
    simpa [r, Bind.bind, Except.bind, Pure.pure, Except.pure, hA] using hc

/-- **Quoted K28 `DC:305` (`recv_value`) havoc probe (Item 3):**
On K28's OWN `DC:305` `recv_value` record (shape `[num_ranks, 8]`, symbolic `dtype`), resolving
with `"bfloat16"` via `Exec.regionWithDtypes` and applying `Exec.havocLocalRegion` overwrites
`recv_value[0, 0]` with `oracleConst 11` vs `oracleConst 29` (both differing from `σPrev7`'s `7`). -/
theorem k28_quoted_dc305_regionWithDtypes_havocs :
    ∃ al r, k28QuotedAlloc `recv_value = some al ∧
      al.form = .local (.list [.ident `num_ranks, .integer 8]) (.ident `dtype) ∧
      Exec.regionWithDtypes (al.addr ⟨0, [1]⟩ 0 0) (.list [.ident `num_ranks, .integer 8]) (.ident `dtype)
        baseConsts [(`dtype, "bfloat16")] = .ok r ∧
      ((Exec.havocLocalRegion r (oracleConst 11) σPrev7).cell (al.addr ⟨0, [1]⟩ 0 0)).readAs .int = some 11 ∧
      ((Exec.havocLocalRegion r (oracleConst 29) σPrev7).cell (al.addr ⟨0, [1]⟩ 0 0)).readAs .int = some 29 := by
  let r : Expr.Region := ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`recv_value).toString⟩, 0⟩, Expr.denseAxes [2, 8], .bf16, Bool.false⟩
  have hBase : LoopLocalAlloc.InRegion r r.base := by
    simp [LoopLocalAlloc.InRegion, LoopLocalAlloc.regionSize, r, Expr.denseAxes]
  refine ⟨⟨`recv_value, .local (.list [.ident `num_ranks, .integer 8]) (.ident `dtype)⟩, r, rfl, rfl, ?_, ?_, ?_⟩
  · have hlu : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
    have hdt : ([(`dtype, "bfloat16")] : List (Name × String)).lookup `dtype = some "bfloat16" := by decide
    simp only [Exec.regionWithDtypes, hdt, Exec.region, List.mapM, List.mapM.loop, hlu,
      Allocation.addr, AllocForm.space, Bind.bind, Except.bind, Pure.pure, Except.pure,
      List.reverse, List.reverseAux, r]
  · show ((Exec.havocLocalRegion r (oracleConst 11) σPrev7).cell r.base).readAs .int = some 11
    rw [LoopLocalAlloc.havocLocalRegion_cell_eq_havocRegion σPrev7 r (oracleConst 11) r.base,
        LoopLocalAlloc.havocRegion_mem_in σPrev7 r (oracleConst 11) hBase]
    simp [oracleConst]
  · show ((Exec.havocLocalRegion r (oracleConst 29) σPrev7).cell r.base).readAs .int = some 29
    rw [LoopLocalAlloc.havocLocalRegion_cell_eq_havocRegion σPrev7 r (oracleConst 29) r.base,
        LoopLocalAlloc.havocRegion_mem_in σPrev7 r (oracleConst 29) hBase]
    simp [oracleConst]

/-- **Quoted K28 `DC:294` through `Exec.execStmt` (Item 1 & Item 3):**
Running `Exec.execStmt` on K28's OWN extracted `DC:294` `topk_ranks = T.alloc_local(...)`
statement (with K28's own quoted `Allocation` record and `baseConsts`) on `σPrev7` (every cell `7`)
overwrites `topk_ranks[1]` with `ctx.localAllocOracle` — so reading `topk_ranks[1]` immediately
afterwards returns `11` under `oracleConst 11` and `29` under `oracleConst 29`, NOT `7`! -/
theorem k28_quoted_execStmt_dc294_havocs (R : VeriTile.Triton.RoundingModel) :
    ∃ st al c1 c2 f1 f2,
      k28QuotedTopkStmt = some st ∧
      k28QuotedAlloc `topk_ranks = some al ∧
      c1 = ({ mode := .tileScale, rounding := R, support := Ops.supportConservative,
              allocs := [al], cta := ⟨0, [1]⟩, consts := baseConsts,
              localAllocOracle := oracleConst 11 } : Exec.Context) ∧
      c2 = ({ mode := .tileScale, rounding := R, support := Ops.supportConservative,
              allocs := [al], cta := ⟨0, [1]⟩, consts := baseConsts,
              localAllocOracle := oracleConst 29 } : Exec.Context) ∧
      Exec.execStmt c1 ⟨σPrev7, [], [], none⟩ st = .ok f1 ∧
      Exec.execStmt c2 ⟨σPrev7, [], [], none⟩ st = .ok f2 ∧
      Expr.eval f1 (.index `topk_ranks [.atIndex (.integer 1)]) = .ok (.integer 11) ∧
      Expr.eval f2 (.index `topk_ranks [.atIndex (.integer 1)]) = .ok (.integer 29) := by
  let st : Statement := .assign (.variable `topk_ranks)
    (.call `T.alloc_local [.pos (.list [.ident `num_ranks]), .pos (.string "int32")])
  let al : Allocation := ⟨`topk_ranks, .local (.list [.ident `num_ranks]) (.string "int32")⟩
  let r : Expr.Region :=
    ⟨⟨.local ⟨0, [1]⟩ 0, ⟨(`topk_ranks).toString⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
  have hRunOracle : ∀ (v : Int),
      let c : Exec.Context :=
        { mode := .tileScale, rounding := R, support := Ops.supportConservative,
          allocs := [al], cta := ⟨0, [1]⟩, consts := baseConsts,
          localAllocOracle := oracleConst v }
      ∃ f, Exec.execStmt c ⟨σPrev7, [], [], none⟩ st = .ok f ∧
        Expr.eval f (.index `topk_ranks [.atIndex (.integer 1)]) = .ok (.integer (Int32.ofInt v).toInt) := by
    intro v c
    have hlu' : baseConsts.lookup `num_ranks = some (.integer 2) := by decide
    have hreg : Exec.region { (Allocation.mk `topk_ranks (.local (.list [.ident `num_ranks]) (.string "int32"))).addr c.cta 0 0 with
        region := ⟨c.storage `topk_ranks⟩ } (.list [.ident `num_ranks]) (.string "int32") c.consts = .ok r := by
      simp only [c, Exec.region, List.mapM, List.mapM.loop, hlu', Allocation.addr, AllocForm.space,
        Bind.bind, Except.bind, Pure.pure, Except.pure, List.reverse, List.reverseAux, r]
    obtain ⟨f, hAlloc, hNames, hIn, _⟩ :=
      LoopLocalAlloc.exec_allocate_local_havocs c.storage c.cta
        ⟨σPrev7, [], [], none⟩ `topk_ranks (.list [.ident `num_ranks]) (.string "int32")
        none c.consts (oracleConst v) r hreg
    have hStep : Exec.execStmt c ⟨σPrev7, [], [], none⟩ st = .ok f := by
      rw [Exec.execStmt_assign]
      simpa [c, st, al] using hAlloc
    have hp : LoopLocalAlloc.InRegion r { r.base with offset := r.base.offset + 1 } := by
      simp [LoopLocalAlloc.InRegion, LoopLocalAlloc.regionSize, r, Expr.denseAxes]
    have hcell : (f.memory.cell { r.base with offset := r.base.offset + 1 }).readAs .int = some v := by
      rw [hIn _ hp]; simp [oracleConst]
    have hlu : f.names.lookup `topk_ranks = some (.region r) := by
      rw [hNames]; simp [List.lookup]
    exact ⟨f, hStep, LoopLocalAlloc.eval_index_1d_int f `topk_ranks r.base 2 1 v
      (by decide) (by decide) hlu hcell⟩
  obtain ⟨f1, hS1, hE1⟩ := hRunOracle 11
  obtain ⟨f2, hS2, hE2⟩ := hRunOracle 29
  exact ⟨st, al, _, _, f1, f2, rfl, rfl, rfl, rfl, hS1, hS2, by simpa using hE1, by simpa using hE2⟩

/-- **Quoted K22 missing-`T.clear` refusal theorem (Item 3):**
On K22's OWN extracted `DL:128` serial-loop body from `GetDispatchLayout.program`, removing
`T.clear(is_in_rank)` fails `Scale.localFirstStoreOK` (returning `false` at `is_in_rank[rank_idx] += 1`),
whereas K22's full loop body with `T.clear(is_in_rank)` clears the admission check (also cross-checked
against `Scale.scopedBody` on the full `k22` body above). -/
theorem k22_quoted_missing_clear_refused :
    Scale.localFirstStoreOK `is_in_rank
      ((k22QuotedInRankLoopBody.filter (!isClearInRank ·)).drop 1) = Bool.false := by
  decide

/-- **Quoted K22 `DL:128` (`is_in_rank`) executor havoc theorem (Item 3):**
Allocating K22's OWN `DL:128` `is_in_rank` record on `σPrev7` and reading `is_in_rank[0]` before
any store/clear returns `11` vs `29` (both differing from `7` and from each other!). -/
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
  · simpa using probeAllocThenRead_eq `is_in_rank (.list [.ident `ranks_per_sm]) (.string "int32")
      baseConsts 1 0 11 (by decide) (by decide) r hreg rfl rfl rfl
  · simpa using probeAllocThenRead_eq `is_in_rank (.list [.ident `ranks_per_sm]) (.string "int32")
      baseConsts 1 0 29 (by decide) (by decide) r hreg rfl rfl rfl

/-! ## 5. Axiom audit -/

#axiomsClean LoopLocalAlloc.inRegionB_eq_true_iff
#axiomsClean LoopLocalAlloc.havocRegion_mem_in
#axiomsClean LoopLocalAlloc.havocRegion_mem_out
#axiomsClean LoopLocalAlloc.havocLocalRegion_cell_eq_havocRegion
#axiomsClean LoopLocalAlloc.exec_allocate_local_havocs
#axiomsClean LoopLocalAlloc.exec_allocate_local_two_oracles
#axiomsClean LoopLocalAlloc.havocRegion_putCell_independent
#axiomsClean LoopLocalAlloc.havocRegion_read_before_store_depends
#axiomsClean LoopLocalAlloc.step_assign_1d_int
#axiomsClean LoopLocalAlloc.eval_index_1d_int
#axiomsClean LoopLocalAlloc.toy_store_then_read_ok
#axiomsClean LoopLocalAlloc.toy_unstored_slot_not_storeBeforeRead
#axiomsClean LoopLocalAlloc.toy_missing_clear_not_storeBeforeRead
#axiomsClean k28_quoted_dc294_alloc_havocs
#axiomsClean k28_quoted_dc295_alloc_havocs
#axiomsClean k28_quoted_dc306_alloc_havocs
#axiomsClean k28_quoted_dc305_regionWithDtypes_havocs
#axiomsClean k28_quoted_execStmt_dc294_havocs
#axiomsClean k22_quoted_missing_clear_refused
#axiomsClean k22_quoted_is_in_rank_alloc_havocs

end VeriTile.Tests.TileScaleLoopLocalAlloc
