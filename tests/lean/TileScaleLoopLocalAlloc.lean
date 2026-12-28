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

private partial def mapLoops (f : List Statement → List Statement) : List Statement → List Statement :=
  List.map fun
    | .loop bs it args body => .loop bs it args (f (mapLoops f body))
    | .branch c a b => .branch c (mapLoops f a) (mapLoops f b)
    | .whileLoop c body => .whileLoop c (mapLoops f body)
    | s => s

private partial def collectStmts (p : Statement → Bool) : List Statement → List Statement
  | [] => []
  | s :: ss =>
    (if p s then [s] else []) ++
    (match s with
     | .branch _ y n => collectStmts p y ++ collectStmts p n
     | .loop _ _ _ b | .whileLoop _ b | .role _ b | .kernel _ _ b => collectStmts p b
     | _ => []) ++
    collectStmts p ss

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

private def configVal (n : Name) : Nat :=
  match n.toString with
  | "num_ranks" => 2 | "num_experts" => 4 | "num_channels" => 2 | "num_tokens" => 4
  | "num_recv_tokens" => 4 | "hidden" => 8 | "num_topk" => 2 | "expert_alignment" => 1
  | "num_max_send_tokens" => 2 | "num_recv_buffer_tokens" => 4 | "num_worst_tokens" => 0
  | "num_warps_per_rank" => 3 | "num_threads_per_rank" => 96 | "warps_per_rank" => 3
  | "threads_per_rank" => 96 | "warps" => 24 | "num_warps" => 24 | "threads" => 768
  | "experts_per_sm" => 2 | "ranks_per_sm" => 1 | "num_local_experts" => 2
  | _ => 2

private def baseConsts : List (Name × Expr.Scalar) :=
  [`num_ranks, `num_experts, `num_channels, `num_tokens, `num_recv_tokens, `hidden, `num_topk,
   `expert_alignment, `num_max_send_tokens, `num_recv_buffer_tokens, `num_worst_tokens,
   `num_warps_per_rank, `num_threads_per_rank, `warps_per_rank, `threads_per_rank, `warps,
   `num_warps, `threads, `experts_per_sm, `ranks_per_sm, `num_local_experts].map
    fun n => (n, .integer (configVal n))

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

/-! ## 4. Axiom audit -/

#axiomsClean LoopLocalAlloc.inRegionB_eq_true_iff
#axiomsClean LoopLocalAlloc.havocRegion_mem_in
#axiomsClean LoopLocalAlloc.havocRegion_mem_out
#axiomsClean LoopLocalAlloc.havocRegion_putCell_independent
#axiomsClean LoopLocalAlloc.havocRegion_read_before_store_depends
#axiomsClean LoopLocalAlloc.step_assign_1d_int
#axiomsClean LoopLocalAlloc.eval_index_1d_int
#axiomsClean LoopLocalAlloc.k28_topk_store_before_read
#axiomsClean LoopLocalAlloc.k28_unstored_slot_not_storeBeforeRead
#axiomsClean LoopLocalAlloc.k22_missing_clear_not_storeBeforeRead

end VeriTile.Tests.TileScaleLoopLocalAlloc
