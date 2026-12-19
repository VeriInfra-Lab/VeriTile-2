import bench.dist.moe.all_to_all_vdev_2d_offset.Kernels
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.OffsetLayout
import VeriTile.Triton.KernelLemmas.EvalHelpers
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), part 2: the compiled exchange computes the transcribed indices

Connects the compiled V1 root `all_to_all_v_2d_kernel` (`Kernels.lean`, the frontend's
elaboration of pinned D2:203–293 with the exchange helper D2:146–199 inlined) to the index
functions of `OffsetLayout` (`Route.exPeer`, `exExpert`, `exDst`, `exLd`), for every payload
type, both routes, both `has_input_off`, all region names and all constexprs:

1. **`v1_exchange_loop`.** In the lane program of the `pid == 0` branch (D2:242), the first
   top-level loop is the exchange's SIMT loop `for idx in range(thread_idx, nsplits,
   threads_per_block)` (D2:180): the three statements before it bind its start, stop and step
   registers to `thread_idx`, `nsplits` and `threads_per_block`; its index code is exactly
   `indexStmts` (D2:181–191 after constexpr folding); and its sites are, in order, the two
   loads (`ld`, D2:192–193), the two `dl.symm_at` (D2:194–195) and the two stores (`st`,
   D2:196–197). Proved by reduction of the actual root (`rfl`), case by case.
2. **`index_eval`.** For nonempty exchanges (`0 < W * E`), executing `indexStmts` (`stepStmts`) from any block state in which `rank`,
   `world_size` and `idx` hold `r`, `W` and `i` sets `peer`, `e`, `dst_offset` and `ld_idx` to
   `exPeer r i`, `exExpert i`, `exDst r i` and `exLd r i`.
3. **`v1_exchange_exactly_once`.** The conjunction of both with `exchange_writes_exactly_once`
   (no loop semantics is proved): over all ranks and loop indices, `(exPeer, exDst)` hits
   cell `k` of rank `d` exactly once, from rank `taskPeer k` with
   `exLd = sendIdx d (taskExpert k)`.
   `exchange_thread_split` (OffsetLayout) adds that each `idx` runs on one thread.

Instance `instance_index`; negative `routes_differ` (the route flag selects different code).

Not covered: the store and `symm_at` operands are matched by site order and register
assignment shape, not by evaluating the pointer arithmetic `in_splits + ld_idx` and
`symm_at(out_splits, peer) + dst_offset` or by lowering the sites to S2 events; the SIMT
entry/exit handoff (A14), the K11 barriers around the loop (`FlagReuse`) and the
visibility of the stored metadata to the scan and the gets are separate steps. The register
names are those the frontend generates; the theorem fixes them. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ExchangeBridge
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout

/-- The lane program of a role-selected body. -/
def laneNodes? (b : Body) : Option (List Node) :=
  match b.nodes with
  | [.site sel, .branch _ lanes _] =>
    match sel.call with
    | .selectRole _ => some lanes
    | _ => none
  | _ => none

/-- The first top-level loop and the code node right before it. -/
def loopWithPrelude? : List Node → Option (List Stmt × RegName × LoopBounds × List Node)
  | .code pre :: .loop i b body :: _ => some (pre, i, b, body)
  | _ :: rest => loopWithPrelude? rest
  | [] => none

/-- Kind of a site, for the shape check. -/
def siteKind : Node → Option String
  | .site s => some (match s.call with
    | .extra (.memory ..) => "mem"
    | .dl (.symmAt ..) => "symm_at"
    | _ => "other")
  | _ => none

/-- The first top-level branch's `then` arm: in V1's lane program, the `pid == 0` branch (D2:242). -/
def firstBranchThen? : List Node → Option (List Node)
  | .branch _ yes _ :: _ => some yes
  | _ :: rest => firstBranchThen? rest
  | [] => none

/-- The exchange loop in V1's `pid == 0` lane program: its index register, its bounds, the last
three statements before it (the bound assignments), its index code (the loop's first code node
without its last statement, which prepares the first load's pointer) and its site kinds. -/
def v1ExchangeLoop? (b : Body) :
    Option (RegName × LoopBounds × List Stmt × List Stmt × List String) := do
  let lanes ← laneNodes? b
  let pid0 ← firstBranchThen? lanes
  let (pre, i, bounds, body) ← loopWithPrelude? pid0
  match body with
  | .code idx :: _ => some (i, bounds, pre.drop (pre.length - 3), idx.dropLast, body.filterMap siteKind)
  | _ => none

private abbrev R (name : String) : Op .nat [] := .ref .nat [] name

/-- `start, stop, step := thread_idx, nsplits, threads_per_block` (D2:180). -/
def boundStmts (c0 c1 c2 : RegName) : List Stmt :=
  [.assign .nat [] c0 (R "vt_dist_proc_0_thread_idx"),
   .assign .nat [] c1 (R "vt_dist_proc_0_nsplits"),
   .assign .nat [] c2 (R "vt_dist_proc_0_threads_per_block")]

private def divisor (d : Op .nat []) : Op .nat [] :=
  .natRequire (.ne .nat .nil d (.constNat 0)) d

/-- D2:181–191 after constexpr folding of `rank_in_row` and `num_expert_per_rank = E`. -/
def indexStmts (rankInRow : Bool) (E : Nat) : List Stmt :=
  if rankInRow then
    [.assign .nat [] "vt_dist_proc_0_peer_off"
        (.floorDiv .nat .nil (R "vt_dist_proc_0_idx") (divisor (.constNat E))),
     .assign .nat [] "vt_dist_proc_0_peer"
        (.mod .nat .nil (.add .nat .nil (R "vt_dist_proc_0_rank") (R "vt_dist_proc_0_peer_off"))
          (divisor (R "vt_dist_proc_0_world_size"))),
     .assign .nat [] "vt_dist_proc_0_e" (.mod .nat .nil (R "vt_dist_proc_0_idx") (divisor (.constNat E))),
     .assign .nat [] "vt_dist_proc_0_dst_offset"
        (.add .nat .nil (.mul .nat .nil (R "vt_dist_proc_0_e") (R "vt_dist_proc_0_world_size"))
          (R "vt_dist_proc_0_rank")),
     .assign .nat [] "vt_dist_proc_0_ld_idx"
        (.add .nat .nil (.mul .nat .nil (R "vt_dist_proc_0_peer") (.constNat E)) (R "vt_dist_proc_0_e"))]
  else
    [.assign .nat [] "vt_dist_proc_0_peer"
        (.mod .nat .nil (R "vt_dist_proc_0_idx") (divisor (R "vt_dist_proc_0_world_size"))),
     .assign .nat [] "vt_dist_proc_0_e"
        (.floorDiv .nat .nil (R "vt_dist_proc_0_idx") (divisor (R "vt_dist_proc_0_world_size"))),
     .assign .nat [] "vt_dist_proc_0_dst_offset"
        (.add .nat .nil (.mul .nat .nil (R "vt_dist_proc_0_rank") (.constNat E)) (R "vt_dist_proc_0_e")),
     .assign .nat [] "vt_dist_proc_0_ld_idx" (R "vt_dist_proc_0_idx")]

set_option maxRecDepth 24000 in
set_option maxHeartbeats 4000000 in
/-- **Headline 1 (compiled exchange loop).** For every payload type, route, `has_input_off`,
region names and constexprs, the `pid == 0` lane program of the compiled V1 root has a SIMT loop
over `range(thread_idx, nsplits, threads_per_block)` whose index code is `indexStmts` and whose
sites are, in order, two loads, two `symm_at` and two stores (D2:180–197). -/
theorem v1_exchange_loop (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    ∃ c0 c1 c2, v1ExchangeLoop? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      some ("vt_dist_proc_0_idx", .natRange c0 c1 c2, boundStmts c0 c1 c2, indexStmts rankInRow E,
        ["mem", "mem", "symm_at", "symm_at", "mem", "mem"]) := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> exact ⟨_, _, _, rfl⟩

/-- **Headline 2 (compiled index arithmetic).** For a nonempty exchange, from any block state where `rank`,
`world_size` and `idx` hold `r`, `W` and `i`, the compiled index code sets `peer`, `e`,
`dst_offset` and `ld_idx` to the transcribed `exPeer r i`, `exExpert i`, `exDst r i` and
`exLd r i`. -/
theorem index_eval (p : Route) (s : BlockState) (r i : Nat) (live : 0 < p.nsplits)
    (hr : s.regs .nat [] "vt_dist_proc_0_rank" = some (Tile.scalar r))
    (hw : s.regs .nat [] "vt_dist_proc_0_world_size" = some (Tile.scalar p.W))
    (hi : s.regs .nat [] "vt_dist_proc_0_idx" = some (Tile.scalar i)) :
    ∃ s', stepStmts (indexStmts p.rankInRow p.E) s = some s' ∧
      s'.regs .nat [] "vt_dist_proc_0_peer" = some (Tile.scalar (p.exPeer r i)) ∧
      s'.regs .nat [] "vt_dist_proc_0_e" = some (Tile.scalar (p.exExpert i)) ∧
      s'.regs .nat [] "vt_dist_proc_0_dst_offset" = some (Tile.scalar (p.exDst r i)) ∧
      s'.regs .nat [] "vt_dist_proc_0_ld_idx" = some (Tile.scalar (p.exLd r i)) := by
  obtain ⟨W, E, rr⟩ := p
  change 0 < W * E at live
  have hW : W ≠ 0 := by rintro rfl; simp at live
  have hE : E ≠ 0 := by rintro rfl; simp at live
  have ne (op : Op .nat []) (t : BlockState) :
      evalOp (.ne .nat .nil op (.constNat 0)) t =
        (do let v ← evalOp op t
            pure (Tile.scalar (decide (v.data () ≠ 0)))) := by
    rw [evalOp, evalOp_constNat]
    cases evalOp op t <;> rfl
  cases rr <;>
    simp [indexStmts, stepStmts, stepStmt, evalOp_mod, evalOp_floorDiv, hr, hw, hi,
      divisor, ne, TileShape.allIndices, hW, hE,
      Route.exPeer, Route.exExpert, Route.exDst, Route.exLd, Tile.bop, NumericDType.nat_add,
      NumericDType.nat_mul]

/-- **Headline 3 (link to `exchange_writes_exactly_once`).** A conjunction of three parts; no
loop semantics is proved. (i) Shape: the compiled V1 root's first top-level loop in the
`pid == 0` lane program has the exchange's bounds, index code `indexStmts` and site kinds
(`v1_exchange_loop`). (ii) Index code: executing `indexStmts` from a block state whose `rank`,
`world_size` and `idx` registers hold `r`, `W` and `i` sets `peer`, `dst_offset` and `ld_idx`
to `exPeer r i`, `exDst r i` and `exLd r i` (`index_eval`; nothing ties these registers to the
launch's rank and `W` or to the loop variable). (iii) The abstract
`exchange_writes_exactly_once`: over all ranks and loop indices, cell `k` of rank `d` is hit
by exactly one `(rank, idx)`, namely rank `taskPeer k` loading its entry
`sendIdx d (taskExpert k)`. -/
theorem v1_exchange_exactly_once (p : Route) (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride align warps : Nat) (hasInputOff : Bool)
    {d k : Nat} (hd : d < p.W) (hk : k < p.nsplits) :
    (∃ c0 c1 c2, v1ExchangeLoop? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv
        send stride p.E align warps p.rankInRow hasInputOff) =
      some ("vt_dist_proc_0_idx", .natRange c0 c1 c2, boundStmts c0 c1 c2,
        indexStmts p.rankInRow p.E, ["mem", "mem", "symm_at", "symm_at", "mem", "mem"])) ∧
    (∀ (s : BlockState) (r i : Nat), s.regs .nat [] "vt_dist_proc_0_rank" = some (Tile.scalar r) →
      s.regs .nat [] "vt_dist_proc_0_world_size" = some (Tile.scalar p.W) →
      s.regs .nat [] "vt_dist_proc_0_idx" = some (Tile.scalar i) →
      ∃ s', stepStmts (indexStmts p.rankInRow p.E) s = some s' ∧
        s'.regs .nat [] "vt_dist_proc_0_peer" = some (Tile.scalar (p.exPeer r i)) ∧
        s'.regs .nat [] "vt_dist_proc_0_dst_offset" = some (Tile.scalar (p.exDst r i)) ∧
        s'.regs .nat [] "vt_dist_proc_0_ld_idx" = some (Tile.scalar (p.exLd r i))) ∧
    (∃! w : Nat × Nat, w.1 < p.W ∧ w.2 < p.nsplits ∧ p.exPeer w.1 w.2 = d ∧ p.exDst w.1 w.2 = k) ∧
    (∀ s idx, s < p.W → idx < p.nsplits → p.exPeer s idx = d → p.exDst s idx = k →
      s = p.taskPeer k ∧ p.exLd s idx = p.sendIdx d (p.taskExpert k)) := by
  refine ⟨v1_exchange_loop _ _ _ _ _ _ _ _ _ _ _ _ _ _ _, ?_,
    (p.exchange_writes_exactly_once hd hk).1, (p.exchange_writes_exactly_once hd hk).2⟩
  intro s r i hr hw hi
  obtain ⟨s', h, h1, _, h3, h4⟩ := index_eval p s r i (Nat.zero_le k |>.trans_lt hk) hr hw hi
  exact ⟨s', h, h1, h3, h4⟩

/-! ## The two K11 calls around the exchange use the same flags -/

private def isCas (n : Node) : Bool :=
  match n with
  | .site s => match s.call with
    | .extra (.compareExchangeSpin ..) => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Top-level phase tags of the `pid == 0` lane program: a branch holding a CAS spin site
(K11's guarded CAS loops), the exchange loop, a CTA barrier. -/
def phaseTags (nodes : List Node) : List String :=
  nodes.flatMap fun n => match n with
    | .branch _ yes no => if yes.any isCas || no.any isCas then ["cas"] else []
    | .loop .. => ["loop"]
    | .site s => match s.call with
      | .extra .barrier => ["sync"]
      | _ => []
    | _ => []

/-- The `flags` operand bound by each inlined K11 call in the `pid == 0` lane program (the
frontend names the first call's registers `__triton_dist_k11_*`, the second `__triton_dist_call_1_k11_*`). -/
def k11Flags (nodes : List Node) : List (Op .ptr []) :=
  nodes.flatMap fun n => match n with
    | .code ss => ss.filterMap fun st => match st with
      | .assign .ptr [] name op =>
        if name == "__triton_dist_k11_flags" || name == "__triton_dist_call_1_k11_flags" then some op
        else none
      | _ => none
    | _ => []

set_option maxRecDepth 24000 in
set_option maxHeartbeats 4000000 in
/-- **Headline 4 (two K11 calls on the same flags).** In the compiled V1 root, the `pid == 0`
lane program runs K11 (two guarded CAS loops and a CTA barrier, D2:243), then the exchange loop,
then K11 again (D2:199), and both calls bind the same `flags` operand. This is the shape that
`FlagReuse.v1Script` projects. The theorem proves syntactic equality only. The operand is a
register reference, `barrier_ptr + 0`; evaluating the root (fp32, both flags `true`) shows that
the lane program assigns `barrier_ptr` once, to `signal_pad_ptr + 0` before the `pid == 0`
branch (D2:237), and never between the two calls. That evaluation is a check, not a theorem. -/
theorem v1_two_k11_same_flags (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    ∃ flags, ((laneNodes? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).bind firstBranchThen?).map
        (fun nodes => (phaseTags nodes, k11Flags nodes)) =
      some (["cas", "cas", "sync", "loop", "cas", "cas", "sync"], [flags, flags]) := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> exact ⟨_, rfl⟩

/-! ## Instance and negative -/

/-- Instance: two ranks, two experts, rank-major, rank `1`, loop index `3`: the compiled code
targets rank `0`, cell `3` (expert `1` from rank `1`) and loads entry `1` (`peer 0, expert 1`). -/
theorem instance_index (s : BlockState)
    (hr : s.regs .nat [] "vt_dist_proc_0_rank" = some (Tile.scalar 1))
    (hw : s.regs .nat [] "vt_dist_proc_0_world_size" = some (Tile.scalar 2))
    (hi : s.regs .nat [] "vt_dist_proc_0_idx" = some (Tile.scalar 3)) :
    ∃ s', stepStmts (indexStmts Bool.true 2) s = some s' ∧
      s'.regs .nat [] "vt_dist_proc_0_peer" = some (Tile.scalar 0) ∧
      s'.regs .nat [] "vt_dist_proc_0_dst_offset" = some (Tile.scalar 3) ∧
      s'.regs .nat [] "vt_dist_proc_0_ld_idx" = some (Tile.scalar 1) := by
  obtain ⟨s', h, h1, _, h3, h4⟩ := index_eval ⟨2, 2, Bool.true⟩ s 1 3 (by decide) hr hw hi
  exact ⟨s', h, h1, h3, h4⟩

/-- Negative: the compiled rank-major index code is not the expert-major one (the route flag
is not ignored by the frontend). -/
theorem routes_differ (E : Nat) : indexStmts Bool.true E ≠ indexStmts Bool.false E := by
  simp [indexStmts]

#axiomsClean v1_exchange_loop
#axiomsClean index_eval
#axiomsClean v1_exchange_exactly_once
#axiomsClean instance_index
#axiomsClean v1_two_k11_same_flags
#axiomsClean routes_differ
#print_trust_assumptions v1_exchange_exactly_once
#print_trust_assumptions instance_index

end VeriTile.Bench.AllToAllVdev2DOffset.ExchangeBridge
