import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! # #2597 K23: the generated per-thread launch of `notify_dispatch_main`, and its wrapper

UNSIGNED, CANDIDATE, NO CLAIM. Owner list 81 item 6a: the K23 generated launch on main (F21
landed), with the K24 package's construction. It states no ledger result, changes no signed
statement and no frozen definition.

**The generated launch.** `genK23Launch` is `Nested.threadLaunchAtCells` (F15 with the F20
cell-aware DL-120 check) on the body that the front end produces from the quoted patched
reference `References.NotifyDispatchPatched.programP1` (F9, the K23 repaired variant):

- `k23Scoped`, `k23Allocs`: the Scoped lowering `Program.threadBody` (F14) of the reference, its
  code and its three allocations (`barrier_acq`, `sum`, `cnt`); checked by `#guard`, because
  `Program.threadBody` uses well-founded recursion and the kernel does not reduce it.
- `k23Code`: `Nested.hoists k23Scoped` (F16): the two memory-reading `T.st` values of `DD:66` and
  `DD:68` are bound to `MemCut.valueName` first. Checked by `#guard` and by `k23Code_eq`.
- `facts`: the launch facts before the body. The factory parameters (`num_ranks = N`,
  `num_experts = E`, `num_channels = C`, `expert_alignment = A`), which the caller specializes;
  the factory statements before the prim_func, quoted as they are (`threads = 128`,
  `num_local_experts = num_experts // num_ranks`, `num_warps = threads // 32`), except the
  dynamic shape `num_tokens = T.dynamic("num_tokens")`, which the caller specializes to
  `num_tokens = T`; the rewrite P1′ of DL-166 (owner list 80 item 1 (c)), `rank = T.get_rank()`
  at the head of the body, with the scalar parameter `rank` removed (the threads bind no `rank`
  tensor); the F5 block thread count (128); the F1 world size and the DeepEP 9ba8a605 reading tag;
  and the F4 rendezvous facts (key `0`, `128 * N` arrivals per epoch: the threads of CTA `bx = 0`
  of every rank). `facts_factory` checks the quoted factory statements by `#guard`.
- `genThreads`: thread `tx < 128` of CTA `bx ≤ N` (`T.Kernel(num_ranks + 1, threads=threads)`) on
  rank `r < N`, under its own warp index `tx / 32`.

P1′ is applied here, at the launch, because it is not implemented in the front end yet (DL-166):
the quoted reference still elaborates with P1 (DL-150), whose tensor parameter `rank` no
statement of the code uses as a tensor. The declared host premise of DL-166 (the host passes this
rank's index as `rank`) is what makes `rank = T.get_rank()` the source's value.

**Proved here** (symbolic in `N`, `E`, `C`, `A`, `T`, the fill plan and the environment):
`genK23_uniform_at` (the cell-aware DL-120 check passes at one configuration; symbolically it is the premise `K23Uniform`), `genK23_program`, `genK23_start`,
`genK23_start_some`, `genK23_localNext` (the `localNext` field of `SoundLaunch`) and
`genK23_pidLength` (the `pidLength` field, under the named premise `K23GridRank`).

**The wrapper (owner list 81 item 14, option (d)).** `k23WrapLaunch` is
`ReachWrap.wrapLaunch genK23Launch`. `k23Wrap_soundLaunch` assembles its `SoundLaunch` with
`localNext` and `pidLength` discharged; the open K23 obligations are its hypotheses, each at
reachable program states only: `footprints` (`K23FootReach`), the CAS shape of groups
(`K23CasReach`), the actor of group members (`ReachWrap.OwnActor`), and `rosters`.
`k23Wrap_implementsAll` reduces `ImplementsAll` of the wrapper to the same obligations plus DRF,
`¬ Fault` and the postcondition of the generated launch. The simulation from generated runs to
wrapper runs is `ReachWrap.wrap_run_rev_initial`, and its converse `ReachWrap.wrap_run_sim`.

**Not proved here:** any of those hypotheses; the per-thread stages of K23 (the analogue of the
K24 `Stage` analysis); the simulation onto the hand model `repairedK23Launch`; the CTAs
`bx ≥ 1` (`DD:100`–`DD:118`), which the hand model does not have. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The generated body -/

private abbrev vi (n : Name) : Value := .ident n
private abbrev vz (i : Nat) : Value := .integer i
private abbrev bin (o : Binary) (a b : Value) : Value := .binary o a b
/-- A read `n[i, …]`. -/
private def rd (n : Name) (is : List Value) : Value := .index n (is.map Index.atIndex)
/-- A place `n[i, …]`. -/
private def wr (n : Name) (is : List Value) : Place := .index n (is.map Index.atIndex)

/-- `DD:56`. -/
def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
/-- `DD:57`. -/
def lanes : Statement :=
  .assign (.unpack [`lane_id, `warp_id]) (.tuple [bin .mod (vi `tx) (vz 32), bin .floorDiv (vi `tx) (vz 32)])
/-- `DD:61` `T.sync_blocks(barrier_signal)`. -/
def dd61 : Statement := Cursor.rendezvousCall Bool.false `barrier_signal
/-- `DD:70`/patched `103` `T.barrier_blocks(barrier_signal)`. -/
def dd70 : Statement := Cursor.rendezvousCall Bool.true `barrier_signal
/-- The F16 hoist of a memory-reading `T.st` value. -/
def stValue (v : Value) : Statement := .assign (.variable MemCut.valueName) v
/-- `DD:66` after the hoist. -/
def st66 : Statement := .invoke `T.st [.pos (rd `per_rank_buffer [vi `rank, vi `tx]),
  .pos (vi MemCut.valueName), .keyword `dst_pe (vi `tx)]
/-- `DD:68` after the hoist. -/
def st68 : Statement := .invoke `T.st [.pos (rd `per_expert_buffer [vi `rank, vi `i]),
  .pos (vi MemCut.valueName), .keyword `dst_pe (vi `tx)]
/-- `DD:65`–`DD:68`, the stores of the hoisted values. -/
def if65 (hoist : Bool) : Statement :=
  let v66 := rd `num_tokens_per_rank [vi `tx]
  let v68 := rd `num_tokens_per_expert [bin .add (bin .mul (vi `tx) (vi `num_local_experts)) (vi `i)]
  let s66 := Statement.invoke `T.st [.pos (rd `per_rank_buffer [vi `rank, vi `tx]), .pos v66,
    .keyword `dst_pe (vi `tx)]
  let s68 := Statement.invoke `T.st [.pos (rd `per_expert_buffer [vi `rank, vi `i]), .pos v68,
    .keyword `dst_pe (vi `tx)]
  .branch (bin .lt (vi `tx) (vi `num_ranks))
    ((if hoist then [stValue v66, st66] else [s66]) ++
      [.loop [`i] `T.serial [.pos (vi `num_local_experts)]
        (if hoist then [stValue v68, st68] else [s68])]) []
/-- Patched `71`/`104`. -/
def acq : Statement := .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])
/-- Patched `72`–`73`/`105`–`106`. -/
def ldAcq : Statement := .branch (bin .lt (vi `tx) (vi `num_ranks))
  [.invoke `T.ld [.pos (rd `barrier_signal [vi `tx]), .pos (rd `barrier_acq [vz 0]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]] []
/-- `T.sync_threads()` (patched `74`, `DD:87`, patched `107`, `DD:114`). -/
def sync : Statement := .invoke `T.sync_threads []
/-- `DD:73`–`DD:77`. -/
def prefix73 : Statement := .branch (bin .lt (vi `tx) (vi `num_ranks))
  [.loop [`i] `T.serial [.pos (vz 1), .pos (vi `num_ranks)]
     [.update (wr `per_rank_buffer [vi `i, vi `tx]) .add
        (rd `per_rank_buffer [bin .sub (vi `i) (vz 1), vi `tx])],
   .branch (bin .eq (vi `tx) (vi `rank))
     [.assign (wr `moe_recv_counter_mapped [vz 0])
        (rd `per_rank_buffer [bin .sub (vi `num_ranks) (vz 1), vi `rank])] []] []
/-- `DD:80`–`DD:86`. -/
def expert80 : Statement := .branch (bin .lt (vi `tx) (vi `num_local_experts))
  [.assign (.variable `sum) (.call `T.alloc_local [.pos (.list [vz 1]), .pos (.string "int32")]),
   .assign (wr `sum [vz 0]) (vz 0),
   .loop [`i] `T.serial [.pos (vz 0), .pos (vi `num_ranks)]
     [.update (wr `sum [vz 0]) .add (rd `per_expert_buffer [vi `i, vi `tx])],
   .assign (wr `sum [vz 0])
     (bin .mul (.call `T.ceildiv [.pos (rd `sum [vz 0]), .pos (vi `expert_alignment)])
       (vi `expert_alignment)),
   .assign (wr `moe_recv_expert_counter_mapped [vi `tx]) (rd `sum [vz 0])] []
/-- `DD:91`. -/
def copy91 : Statement := .invoke `T.copy [.pos (vi `per_rank_buffer), .pos (vi `rank_prefix_matrix)]
/-- `T.clear(n)`. -/
def clearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]
/-- `DD:94`–`DD:97`. -/
def k23Clears : List Statement :=
  [clearCall `channel_start_offset, clearCall `channel_end_offset, clearCall `channel_head_idx,
   clearCall `channel_tail_idx]
/-- The branch `bx == 0` (`DD:59`–`DD:99` with patched `71`–`74` and `104`–`107`). -/
def bx0 (hoist : Bool) : List Statement :=
  [dd61, if65 hoist, dd70, acq, ldAcq, sync, prefix73, expert80, sync, copy91] ++ k23Clears ++
    [dd70, acq, ldAcq, sync]
/-- `DD:102`–`DD:113`, the channel loop of a CTA `bx ≥ 1`. -/
def chanLoop : Statement :=
  .loop [`channel_id] `T.serial [.pos (vi `warp_id), .pos (vi `num_channels), .pos (vi `num_warps)]
    [.assign (.variable `num_tokens_per_channel) (.call `T.truncdiv
        [.pos (bin .sub (bin .add (vi `num_tokens) (vi `num_channels)) (vz 1)), .pos (vi `num_channels)]),
     .assign (.variable `token_start_idx) (.call `T.min
        [.pos (bin .mul (vi `num_tokens_per_channel) (vi `channel_id)), .pos (vi `num_tokens)]),
     .assign (.variable `token_end_idx) (.call `T.min
        [.pos (bin .add (vi `token_start_idx) (vi `num_tokens_per_channel)), .pos (vi `num_tokens)]),
     .assign (.variable `cnt) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (wr `cnt [vz 0]) (vz 0),
     .loop [`i] `T.serial [.pos (bin .add (vi `token_start_idx) (vi `lane_id)), .pos (vi `token_end_idx),
        .pos (vz 32)]
       [.update (wr `cnt [vz 0]) .add (rd `is_token_in_rank [vi `i, vi `dst_rank])],
     .assign (wr `cnt [vz 0]) (.call `T.warp_reduce_sum [.pos (rd `cnt [vz 0])]),
     .branch (.call `T.shuffle_elect [.pos (vz 32)])
       [.assign (wr `channel_prefix_matrix [vi `dst_rank, vi `channel_id]) (rd `cnt [vz 0])] []]
/-- The `else` branch (`DD:100`–`DD:118`). -/
def bxRest : List Statement :=
  [.assign (.variable `dst_rank) (bin .sub (vi `bx) (vz 1)), chanLoop, sync,
   .branch (bin .eq (vi `tx) (vz 0))
     [.loop [`i] `T.serial [.pos (vz 1), .pos (vi `num_channels)]
       [.update (wr `channel_prefix_matrix [vi `dst_rank, vi `i]) .add
          (rd `channel_prefix_matrix [vi `dst_rank, bin .sub (vi `i) (vz 1)])]] []]

/-- The Scoped lowering of the kernel body (`DD:56`–`DD:118`, patched). -/
def k23Scoped : List Statement := [tid, lanes, .branch (bin .eq (vi `bx) (vz 0)) (bx0 Bool.false) bxRest]

/-- The F16 hoists applied to `k23Scoped`. -/
def k23Code : List Statement := [tid, lanes, .branch (bin .eq (vi `bx) (vz 0)) (bx0 Bool.true) bxRest]

/-- The three allocations of the Scoped lowering. -/
def k23Allocs : List Allocation :=
  [⟨`barrier_acq, .var (.string "int32") none⟩, ⟨`sum, .local (.list [.integer 1]) (.string "int32")⟩,
   ⟨`cnt, .var (.string "int32") none⟩]

open VeriTile.Bench.References.NotifyDispatchPatched in
/- `Program.threadBody` (F14) lowers the quoted patched reference to exactly `k23Allocs` and
`k23Scoped` (evaluation, not proof). -/
#guard match programP1.threadBody with
  | .ok b => b.allocs == k23Allocs && b.code == k23Scoped
  | .error _ => Bool.false

/- The F16 hoists turn `k23Scoped` into `k23Code` (evaluation; `k23Code_eq` below is the proof). -/
#guard Nested.hoists k23Scoped == k23Code

/-! ## The launch facts and the threads -/

/-- The factory statements before the prim_func, with the dynamic shape specialized to `T`. -/
def factoryFacts (T : Nat) : List Statement :=
  [.assign (.variable `threads) (vz 128),
   .assign (.variable `num_local_experts) (bin .floorDiv (vi `num_experts) (vi `num_ranks)),
   .assign (.variable `num_warps) (bin .floorDiv (vi `threads) (vz 32)),
   .assign (.variable `num_tokens) (vz T)]

open VeriTile.Bench.References.NotifyDispatchPatched in
/- The first three factory statements are quoted as they are; the fourth is the dynamic shape. -/
#guard match programP1.definition with
  | .factory f _ _ _ => f.body.take 3 == (factoryFacts 0).take 3 &&
      f.body.drop 3 == [.assign (.variable `num_tokens) (.call `T.dynamic [.pos (.string "num_tokens")])]
  | _ => Bool.false

/-- The rewrite P1′ of DL-166: `rank = T.get_rank()` at the head of the body. -/
def p1Prime : Statement := .assign (.variable `rank) (.call `T.get_rank [])

/-- The launch facts: factory parameters, factory statements, P1′, then the F5, F1 and F4 facts. -/
def facts (N E C A T : Nat) : List Statement :=
  [.assign (.variable `num_ranks) (vz N), .assign (.variable `num_experts) (vz E),
   .assign (.variable `num_channels) (vz C), .assign (.variable `expert_alignment) (vz A)] ++
  factoryFacts T ++
  [p1Prime, SyncCut.declareThreads 128, MemCut.declareRanks N, MemCut.declareDeepEP] ++
  BlocksCut.declare `barrier_signal 0 (128 * N)

/-- The launch body. -/
def genBody (N E C A T : Nat) : List Statement := facts N E C A T ++ k23Code

/-- A dense int32 (or other `dt`) tensor of rank `r`. -/
def view (r : Nat) (n : String) (shape : List Nat) (dt : VeriTile.Triton.TileDType := .int) : Expr.Region :=
  { base := ⟨.global r, ⟨n⟩, 0⟩, axes := Expr.denseAxes shape, dtype := dt }

/-- The tensor bindings of rank `r`: every prim_func parameter except `rank` (P1′). -/
def tensors (N E C T r : Nat) : List (Name × Expr.Scalar) :=
  [(`num_tokens_per_rank, .region (view r "num_tokens_per_rank" [N])),
   (`num_tokens_per_expert, .region (view r "num_tokens_per_expert" [E])),
   (`is_token_in_rank, .region (view r "is_token_in_rank" [T, N] VeriTile.Triton.TileDType.bool)),
   (`moe_recv_counter_mapped, .region (view r "moe_recv_counter_mapped" [1])),
   (`moe_recv_expert_counter_mapped, .region (view r "moe_recv_expert_counter_mapped" [E / N])),
   (`per_rank_buffer, .region (view r "per_rank_buffer" [N, N])),
   (`per_expert_buffer, .region (view r "per_expert_buffer" [N, E / N])),
   (`barrier_signal, .region (view r "barrier_signal" [N])),
   (`rank_prefix_matrix, .region (view r "rank_prefix_matrix" [N, N])),
   (`channel_prefix_matrix, .region (view r "channel_prefix_matrix" [N, C])),
   (`channel_start_offset, .region (view r "channel_start_offset" [C, N])),
   (`channel_end_offset, .region (view r "channel_end_offset" [C, N])),
   (`channel_head_idx, .region (view r "channel_head_idx" [C, N])),
   (`channel_tail_idx, .region (view r "channel_tail_idx" [C, N]))]

/-- Thread `tx` of CTA `bx` on rank `r`. -/
def genArgs (N E C T r bx tx : Nat) : ScaleArgs where
  rank := r
  numRanks := N
  cta := ⟨r, [bx]⟩
  grid := [N + 1]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := tensors N E C T r
  allocs := k23Allocs
  support := Ops.supportConservative

/-- The thread agent of thread `tx` of CTA `bx` on rank `r`. -/
def genAgent (r bx tx : Nat) : Agent := .thread ⟨r, [bx]⟩ (tx / 32) tx

theorem genArgs_agent (N E C T r bx tx : Nat) :
    (genArgs N E C T r bx tx).threadAgent = genAgent r bx tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, genArgs, genAgent,
    warpSize]

/-- The participating threads: 128 per CTA, `N + 1` CTAs per rank `r < N`. -/
def genThreads (N E C T : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [bx]⟩ w tx =>
    if r < N ∧ bx < N + 1 ∧ tx < 128 ∧ w = tx / 32 then some (genArgs N E C T r bx tx) else none
  | _ => none

theorem genThreads_args {N E C T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    genThreads N E C T (genArgs N E C T r bx tx).threadAgent = some (genArgs N E C T r bx tx) := by
  rw [genArgs_agent]; simp [genThreads, genAgent, hr, hbx, htx]

theorem genThreads_some {N E C T : Nat} {a : Agent} {args : ScaleArgs}
    (h : genThreads N E C T a = some args) :
    ∃ r bx tx, r < N ∧ bx < N + 1 ∧ tx < 128 ∧ a = genAgent r bx tx ∧
      args = genArgs N E C T r bx tx := by
  unfold genThreads at h
  split at h
  · rename_i r bx w tx
    by_cases hc : r < N ∧ bx < N + 1 ∧ tx < 128 ∧ w = tx / 32
    · rw [if_pos hc] at h
      obtain ⟨h1, h2, h3, rfl⟩ := hc
      exact ⟨r, bx, tx, h1, h2, h3, rfl, (Option.some.inj h).symm⟩
    · rw [if_neg hc] at h; cases h
  · cases h

/-- UNSIGNED, CANDIDATE (#2597, owner list 81 item 6a). **The generated K23 launch.** -/
noncomputable def genK23Launch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAtCells plan env σ₀ (genThreads N E C T) k23Allocs (genBody N E C A T) []

/-! ## Start, program, `localNext`, `pidLength` -/

/-- The DL-120 check, as a premise. `genK23_uniform_at` proves it at one configuration; the
symbolic proof by `rfl` times out at four million heartbeats (the body has 14 launch facts and
about 40 statements), so it is left open. -/
def K23Uniform (N E C A T : Nat) : Prop :=
  Nested.Cells.uniformCheck (Nested.Cells.scalarCells k23Allocs) (genBody N E C A T) = .ok ()

theorem except_unit_of_isOk {e : Except String Unit} (h : e.isOk = Bool.true) : e = .ok () := by
  cases e with
  | error x => simp [Except.isOk, Except.toBool] at h
  | ok u => rfl

/-- **The cell-aware DL-120 check passes** (F20) at `N = 8`, `E = 256`, `C = 12`, `A = 128`,
`T = 4096`: every CTA-collective site of the body sits in CTA-uniform control flow. Checked by
the kernel. -/
theorem genK23_uniform_at : K23Uniform 8 256 12 128 4096 :=
  except_unit_of_isOk (by decide +kernel)

theorem k23Code_eq : Nested.hoists k23Scoped = k23Code := by rfl

/-- The per-thread library of thread `tx` of CTA `bx` on rank `r`. -/
noncomputable def genLib (plan : Ops.FillPlan) (N E C T r bx tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (genArgs N E C T r bx tx).worker.mode (genArgs N E C T r bx tx).worker.support
    (genArgs N E C T r bx tx).worker.rounding plan

/-- **Program.** Each thread runs the nested-site program with its per-thread library. -/
theorem genK23_program (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    (genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx) =
      Nested.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx) := by
  have := Nested.threadLaunchAt_program (plan := plan) (env := env) (σ := σ₀)
    (body := genBody N E C A T) (signals := []) (floats := none) (genThreads_args (E := E) (C := C) (T := T) hr hbx htx)
  rw [genArgs_agent] at this
  rw [genK23Launch, Nested.threadLaunchAtCells_program]
  exact this

/-- **Start.** Every participating thread starts at the initial cursor of the launch body. -/
theorem genK23_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hu : K23Uniform N E C A T) (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) :
    (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) =
      some ((genArgs N E C T r bx tx).initialCursor σ₀ (genBody N E C A T) [] none) := by
  rw [genK23Launch, Nested.threadLaunchAtCells_start hu, ← genArgs_agent N E C T r bx tx]
  simp [Scale.threadLaunchAt, Scale.threadLaunch, genThreads_args (E := E) (C := C) (T := T) hr hbx htx]

/-- Only the participating threads start. -/
theorem genK23_start_some {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {N E C A T : Nat} {a : Agent} {pc : Except String Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start a = some pc) :
    ∃ r bx tx, r < N ∧ bx < N + 1 ∧ tx < 128 ∧ a = genAgent r bx tx := by
  rw [genK23Launch] at h
  cases hu : Nested.Cells.uniformCheck (Nested.Cells.scalarCells k23Allocs) (genBody N E C A T) with
  | ok u =>
    rw [Nested.threadLaunchAtCells_start hu] at h
    simp only [Scale.threadLaunchAt, Scale.threadLaunch, Option.map_eq_some_iff] at h
    obtain ⟨x, hx, -⟩ := h
    obtain ⟨r, bx, tx, h1, h2, h3, rfl, -⟩ := genThreads_some hx
    exact ⟨r, bx, tx, h1, h2, h3, rfl⟩
  | error e =>
    rw [Nested.threadLaunchAtCells_refused hu a] at h
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨x, hx, -⟩ := h
    obtain ⟨r, bx, tx, h1, h2, h3, rfl, -⟩ := genThreads_some hx
    exact ⟨r, bx, tx, h1, h2, h3, rfl⟩

theorem sameLocal_symm' {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at *
  rw [← h]

/-- `localNext` of the nested-site program (the K24 package's `nested_nextLocal`, restated here
because that package has not landed). -/
theorem nested_nextLocal {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (Nested.program ctx layout lib).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | error e => rfl
  | ok p =>
    have hag' : DistState.AgreesOn ((Nested.walk ctx layout p lib).reads (p.frame σ)) σ τ := hag
    have hl' : DistState.SameLocal ctx.agent σ τ := hl
    cases hr : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      exact (Nested.next_determine_lib hk ha hag' hl' hr).symm
    | error e =>
      have hτ : ∀ g, (Nested.walk ctx layout p lib).run (p.frame τ) ≠ .ok g := by
        intro g hg
        have hS := (Nested.walk_sound_lib hk ha layout p).fx
        have hr' := (hS.determine (p.frame σ) τ hag' hl').1
        obtain ⟨-, -, hrun⟩ := hS.determine (p.frame τ) σ (fun q hq => by
            have hq' : q ∈ (Nested.walk ctx layout p lib).fx.reads (p.frame σ) := by
              rw [← hr']; exact hq
            exact (hag' q hq').symm) (sameLocal_symm' hl')
        obtain ⟨υ, hυ, -⟩ := hrun g.1 (by show Prod.fst <$> _ = _; rw [hg]; rfl)
        change Prod.fst <$> (Nested.walk ctx layout p lib).run (p.frame σ) = _ at hυ
        rw [hr] at hυ
        cases hυ
      cases hτr : (Nested.walk ctx layout p lib).run (p.frame τ) with
      | ok g => exact absurd hτr (hτ g)
      | error e' =>
        show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= _).toOption.getD
            VeriTile.Dist.Next.finish =
          ((Nested.walk ctx layout p lib).run (p.frame τ) >>= _).toOption.getD
            VeriTile.Dist.Next.finish
        rw [hr, hτr]; rfl

/-- **The `localNext` field of `SoundLaunch`** for the generated launch, for every fill plan. -/
theorem genK23_localNext (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : ∀ a, ((genK23Launch plan env σ₀ N E C A T).program a).NextLocal := by
  intro a
  rw [genK23Launch, Nested.threadLaunchAtCells_program]
  simp only [Nested.threadLaunchAt, Nested.threadLaunch]
  split
  · rename_i args hargs
    split
    · obtain ⟨r, bx, tx, -, -, -, -, rfl⟩ := genThreads_some hargs
      exact nested_nextLocal (contractsSoundAt_threadLibraryAt _ plan) (thread_allocsScoped _ _ _) _
    · intro _ _ _ _ _; rfl
  · intro _ _ _ _ _; rfl

/-- **Launch premise (grid), named.** The environment gives every rank a one-dimensional grid; the
generated launch takes `gridRank` from it. Source: `DD:54` `T.Kernel(num_ranks + 1, …)` has one
grid extent; no pinned host line sets the grid rank of the model's environment. -/
def K23GridRank (env : Dist.Launch Unit) (N : Nat) : Prop := ∀ r, r < N → env.gridRank r = 1

/-- **The `pidLength` field of `SoundLaunch`** for the generated launch, under `K23GridRank`. -/
theorem genK23_pidLength (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N) :
    ∀ a c, ((genK23Launch plan env σ₀ N E C A T).start a).isSome → a.cta? = some c →
      c.pid.length = (genK23Launch plan env σ₀ N E C A T).gridRank c.rank := by
  intro a c hs hc
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hs
  obtain ⟨r, bx, tx, hr, -, -, rfl⟩ := genK23_start_some hpc
  simp only [genAgent, Agent.cta?, Option.some.injEq] at hc
  subst hc
  exact (hg r hr).symm

/-! ## CANDIDATE (owner list 81 item 14, option (d)): the K23 wrapper -/

/-- CANDIDATE. **The K23 wrapper launch** (`ReachWrap.wrapLaunch`). -/
noncomputable def k23WrapLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : Dist.Launch (RPC (genK23Launch plan env σ₀ N E C A T)) :=
  wrapLaunch (genK23Launch plan env σ₀ N E C A T)

/-- Open K23 obligation: `footprints` at the reachable program states of the generated launch. -/
def K23FootReach (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound

/-- Open K23 obligation: every reachable group of the generated launch is a `CASGroup`. -/
def K23CasReach (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t

/-- CANDIDATE, NO CLAIM. **The K23 wrapper's `SoundLaunch`**, with `localNext` and `pidLength`
discharged (`genK23_localNext`, `genK23_pidLength` under `K23GridRank`); the hypotheses are the
open K23 obligations, at reachable program states only. -/
theorem k23Wrap_soundLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N)
    (hfp : K23FootReach (genK23Launch plan env σ₀ N E C A T))
    (hcas : K23CasReach (genK23Launch plan env σ₀ N E C A T))
    (hact : OwnActor (genK23Launch plan env σ₀ N E C A T))
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  wrap_soundLaunch (genK23_localNext plan env σ₀ N E C A T) hfp (genK23_pidLength plan env σ₀ hg)
    hcas hact hros

/-- CANDIDATE, NO CLAIM. **The K23 wrapper's `ImplementsAll`** for a specification of the final
machine, from the open obligations of `k23Wrap_soundLaunch` and the judgments of the generated
launch. -/
theorem k23Wrap_implementsAll (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {spec : Machine → Prop} (hg : K23GridRank env N)
    (hfp : K23FootReach (genK23Launch plan env σ₀ N E C A T))
    (hcas : K23CasReach (genK23Launch plan env σ₀ N E C A T))
    (hact : OwnActor (genK23Launch plan env σ₀ N E C A T))
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    (hd : DRF (genK23Launch plan env σ₀ N E C A T) σ)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f)
    (hp : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f → Complete f → spec f.toMachine) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σ (fun f => spec f.toMachine) :=
  wrap_implementsAll (k23Wrap_soundLaunch plan env σ₀ hg hfp hcas hact hros) hd hf hp

/-- CANDIDATE. **Generated runs are wrapper runs** (the simulation from generated runs to wrapper
runs, `ReachWrap.wrap_run_rev_initial`, at the K23 launch). -/
theorem k23Wrap_of_gen_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {xs : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σ) xs f') :
    ∃ f, Run (k23WrapLaunch plan env σ₀ N E C A T)
      ((k23WrapLaunch plan env σ₀ N E C A T).initial σ) xs f ∧
      CfgRel (genK23Launch plan env σ₀ N E C A T) f f' :=
  wrap_run_rev_initial run

#axiomsClean genArgs_agent
#axiomsClean genThreads_args
#axiomsClean genThreads_some
#axiomsClean genK23_uniform_at
#axiomsClean k23Code_eq
#axiomsClean genK23_program
#axiomsClean genK23_start
#axiomsClean genK23_start_some
#axiomsClean nested_nextLocal
#axiomsClean genK23_localNext
#axiomsClean genK23_pidLength
#axiomsClean k23Wrap_soundLaunch
#axiomsClean k23Wrap_implementsAll
#axiomsClean k23Wrap_of_gen_run

#print axioms genArgs_agent
#print axioms genThreads_args
#print axioms genThreads_some
#print axioms genK23_uniform_at
#print axioms except_unit_of_isOk
#print axioms k23Code_eq
#print axioms genK23_program
#print axioms genK23_start
#print axioms genK23_start_some
#print axioms sameLocal_symm'
#print axioms nested_nextLocal
#print axioms genK23_localNext
#print axioms genK23_pidLength
#print axioms k23Wrap_soundLaunch
#print axioms k23Wrap_implementsAll
#print axioms k23Wrap_of_gen_run

end VeriTile.Bench.DeepEP.GeneratedK23
