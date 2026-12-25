import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched

/-! # #2597 K27: the generated per-thread launch of the patched `cached_notify_combine_main`

UNSIGNED, CANDIDATE. No ledger row, no signed statement and no frozen definition changes.

The generated launch is `Nested.threadLaunchAt` (F15) on the thread body that
`Program.threadBody` (F14) lowers from the quoted patched reference
`References.CachedNotifyCombinePatched` (F13): `T.Kernel(num_channels + 1,
threads=max(128, 32 * num_ranks))`, so `C + 1` CTAs of `T = max 128 (32 * N)` threads per rank.
CTA `0` runs the clear arm (`DC:36`–`DC:39`, patched 40–43): the rendezvous of `DC:36`, the two
clears, the word-release barrier of `DC:39` (F21) and the patched system-scope acquire of
`barrier_signal[tx]`, then `T.sync_threads()`. CTAs `1..C` run the scan arm (`DC:40`–`DC:69`).

Launch facts ahead of the body: the factory parameters `num_ranks = N`, `num_channels = C` and
the dynamic extent `num_recv_tokens = M` (the caller specializes them), the F5 block thread
count `T`, and the F4 rendezvous facts of `barrier_signal` (key `0`, `T * N` arrivals per epoch:
every thread of CTA `0` of every rank arrives, and no thread of another CTA does).

What is proved here, symbolically in `N`, `C`, `M`, the rank `r`, the CTA `b` and the thread `tx`:
- `k27Code`, `k27Allocs` (checked by `#guard` against `Program.threadBody`), `genK27_uniform`,
  `genK27_program`, `genK27_start`: the lowered body, its `uniformCheck` (DL-120), the per-thread
  nested program with the F10b library, and the start cursor of every thread of every CTA.
- `genK27_dc52_refused`: on a scan CTA the walk refuses the `DC:52` loop (patched 56) in every
  frame, for every library and continuation, with `Nested.loopRefusal` (DL-121): the loop hides
  the `DC:56` load (patched 60) and is not a branch the walk splices. F7c (`Unroll`) admits only
  literal bounds with a one-site body, and `Nested.threadLaunchAt` does not unroll.

Not proved here: any event of the clear arm past the start, any `SoundLaunch` field, and any
simulation onto a hand model. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-! ## The generated body -/

/-- `DC:31`, `tx = T.get_thread_binding()`. -/
def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])

/-- `T.clear(n)`. -/
def clearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]

/-- Patched 40, after the F14 lowering (the cell is the hoisted allocation). -/
def acq : Statement :=
  .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])

/-- Patched 42, with the F14 scalar rewrite `barrier_acq` → `barrier_acq[0]`. -/
def ld42 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
    .pos (.index `barrier_acq [.atIndex (.integer 0)]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]

/-- Patched 41–42. -/
def if41 : Statement := .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld42] []

/-- Patched 43. -/
def sync43 : Statement := .invoke `T.sync_threads []

/-- The clear arm (`DC:36`–`DC:39`, patched 40–43). -/
def k27Clear : List Statement :=
  [Cursor.rendezvousCall Bool.false `barrier_signal, clearCall `channel_head_idx,
   clearCall `channel_tail_idx, Cursor.rendezvousCall Bool.true `barrier_signal, acq, if41, sync43]

/-- The scan arm (`DC:41`–`DC:69`, patched 45–73), as `Program.threadBody` lowers it. -/
def k27Scan : List Statement :=
  [Statement.assign
     (Place.variable `channel_id)
     (Value.binary
       (Binary.sub)
       (Value.ident `bx)
       (Value.integer 1)),
   Statement.assign
     (Place.variable `rank_id)
     (Value.binary
       (Binary.floorDiv)
       (Value.ident `tx)
       (Value.integer 32)),
   Statement.assign
     (Place.variable `lane_id)
     (Value.binary
       (Binary.mod)
       (Value.ident `tx)
       (Value.integer 32)),
   Statement.branch
     (Value.binary
       (Binary.ge)
       (Value.ident `rank_id)
       (Value.ident `num_ranks))
     [Statement.invoke `T.thread_return []]
     [],
   Statement.assign
     (Place.variable `tokens_per_channel)
     (Value.call
       `T.ceildiv
       [Argument.pos (Value.ident `num_recv_tokens),
        Argument.pos (Value.ident `num_channels)]),
   Statement.assign
     (Place.variable `token_start_idx)
     (Value.call
       `T.min
       [Argument.pos
          (Value.binary
            (Binary.mul)
            (Value.ident `tokens_per_channel)
            (Value.ident `channel_id)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign
     (Place.variable `token_end_idx)
     (Value.call
       `T.min
       [Argument.pos
          (Value.binary
            (Binary.add)
            (Value.ident `token_start_idx)
            (Value.ident `tokens_per_channel)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign
     (Place.variable `last_head)
     (Value.call
       `T.alloc_var
       [Argument.pos (Value.string "int32")]),
   Statement.assign
     (Place.index `last_head [Index.atIndex (Value.integer 0)])
     (Value.integer 33554432),
   Statement.loop
     [`token_idx_tail]
     `T.serial
     [Argument.pos
        (Value.binary
          (Binary.sub)
          (Value.ident `token_end_idx)
          (Value.integer 1)),
      Argument.pos
        (Value.binary
          (Binary.sub)
          (Value.ident `token_start_idx)
          (Value.integer 1)),
      Argument.pos (Value.neg (Value.integer 32))]
     [Statement.assign
        (Place.variable `token_idx)
        (Value.binary
          (Binary.sub)
          (Value.ident `token_idx_tail)
          (Value.ident `lane_id)),
      Statement.assign
        (Place.variable `current_head)
        (Value.call
          `T.alloc_var
          [Argument.pos (Value.string "int32")]),
      Statement.branch
        (Value.binary
          (Binary.ge)
          (Value.ident `token_idx)
          (Value.ident `token_start_idx))
        [Statement.invoke
           `T.ld
           [Argument.pos
              (Value.index
                `send_head
                [Index.atIndex (Value.ident `token_idx),
                 Index.atIndex (Value.ident `rank_id)]),
            Argument.pos
              (Value.index
                `current_head
                [Index.atIndex (Value.integer 0)]),
            Argument.keyword `nc (Value.boolean Bool.true)]]
        [Statement.assign
           (Place.index
             `current_head
             [Index.atIndex (Value.integer 0)])
           (Value.neg (Value.integer 1))],
      Statement.assign
        (Place.variable `expected_head)
        (Value.call
          `T.alloc_var
          [Argument.pos (Value.string "int32")]),
      Statement.assign
        (Place.index
          `expected_head
          [Index.atIndex (Value.integer 0)])
        (Value.integer 0),
      Statement.loop
        [`j]
        `T.serial
        [Argument.pos
           (Value.call
             `T.min
             [Argument.pos (Value.integer 32),
              Argument.pos
                (Value.binary
                  (Binary.add)
                  (Value.binary
                    (Binary.sub)
                    (Value.ident `token_idx_tail)
                    (Value.ident `token_start_idx))
                  (Value.integer 1))])]
        [Statement.assign
           (Place.variable `head)
           (Value.call
             `T.tvm_warp_shuffle
             [Argument.pos (Value.neg (Value.integer 1)),
              Argument.pos
                (Value.index
                  `current_head
                  [Index.atIndex (Value.integer 0)]),
              Argument.pos (Value.ident `j),
              Argument.pos (Value.integer 32),
              Argument.pos (Value.integer 32)]),
         Statement.branch
           (Value.binary
             (Binary.lt)
             (Value.ident `head)
             (Value.integer 0))
           [Statement.branch
              (Value.binary
                (Binary.eq)
                (Value.ident `lane_id)
                (Value.ident `j))
              [Statement.assign
                 (Place.index
                   `expected_head
                   [Index.atIndex (Value.integer 0)])
                 (Value.binary
                   (Binary.sub)
                   (Value.neg
                     (Value.index
                       `last_head
                       [Index.atIndex (Value.integer 0)]))
                   (Value.integer 1))]
              []]
           [Statement.assign
              (Place.index
                `last_head
                [Index.atIndex (Value.integer 0)])
              (Value.ident `head)]],
      Statement.branch
        (Value.binary
          (Binary.and)
          (Value.binary
            (Binary.lt)
            (Value.index
              `current_head
              [Index.atIndex (Value.integer 0)])
            (Value.integer 0))
          (Value.binary
            (Binary.ge)
            (Value.ident `token_idx)
            (Value.ident `token_start_idx)))
        [Statement.assign
           (Place.index
             `send_head
             [Index.atIndex (Value.ident `token_idx),
              Index.atIndex (Value.ident `rank_id)])
           (Value.index
             `expected_head
             [Index.atIndex (Value.integer 0)])]
        []]]

/-- `DC:35`, the CTA test. -/
def bx0 : Value := .binary .eq (.ident `bx) (.integer 0)

/-- The lowered body: `DC:31`, then the two arms of `DC:35`. -/
def k27Code : List Statement := [tid, .branch bx0 k27Clear k27Scan]

/-- The hoisted allocations: four int32 scalars with no initializer (`last_head`'s initializer
`2 ** 25` becomes a store of `33554432` into `last_head[0]` in the scan arm). -/
def k27Allocs : List Allocation :=
  [⟨`barrier_acq, .var (.string "int32") none⟩, ⟨`last_head, .var (.string "int32") none⟩,
   ⟨`current_head, .var (.string "int32") none⟩, ⟨`expected_head, .var (.string "int32") none⟩]

/- The generated thread body: `Program.threadBody` (F14) lowers the quoted patched reference to
exactly this allocation list and statement list (checked by evaluation; `Program.threadBody` uses
well-founded recursion, so the kernel does not reduce it). -/
#guard match VeriTile.Bench.References.CachedNotifyCombinePatched.program.threadBody with
  | .ok b => b == ⟨k27Allocs, k27Code⟩
  | .error _ => Bool.false

/-- `DC:52` (patched 56), the backward token loop of the scan arm. -/
def dc52 : Statement := k27Scan.getLast (by simp [k27Scan])

/-- The scan arm is its local prefix (`DC:41`–`DC:51`) and then `DC:52`. -/
theorem k27Scan_eq : k27Scan = k27Scan.dropLast ++ [dc52] := by
  simp [dc52, List.dropLast_append_getLast]

/-! ## Launch facts and arguments -/

/-- The block thread count `max(128, 32 * num_ranks)` of `DC:32`. -/
def threadsOf (N : Nat) : Nat := max 128 (32 * N)

/-- A factory parameter or dynamic extent, specialized by the caller. -/
def fact (n : Name) (v : Nat) : Statement := .assign (.variable n) (.integer v)

/-- The launch facts (factory parameters, F5 block thread count, F4 rendezvous), then the body. -/
def genBody (N C M : Nat) : List Statement :=
  fact `num_ranks N :: fact `num_channels C :: fact `num_recv_tokens M ::
    SyncCut.declareThreads (threadsOf N) ::
    (BlocksCut.declare `barrier_signal 0 (threadsOf N * N) ++ k27Code)

/-- `barrier_signal: T.Tensor((num_ranks,), "int32")` on rank `r`. -/
def barrierView (N r : Nat) : Expr.Region :=
  ⟨⟨.global r, "barrier_signal", 0⟩, [⟨N, 1⟩], .int, Bool.false⟩

/-- A dense int32 global tensor of rank `r`. -/
def denseView (r : Nat) (region : String) (shape : List Nat) : Expr.Region :=
  { base := ⟨.global r, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }

/-- The tensor bindings of rank `r`. -/
def tensors (N C M r : Nat) : List (Name × Expr.Scalar) :=
  [(`send_head, .region (denseView r "send_head" [M, N])),
   (`channel_head_idx, .region (denseView r "channel_head_idx" [C, N])),
   (`channel_tail_idx, .region (denseView r "channel_tail_idx" [C, N])),
   (`barrier_signal, .region (barrierView N r))]

/-- Thread `tx` of CTA `b` (`T.Kernel(num_channels + 1, threads=threads) as bx`) on rank `r`. -/
def genArgs (N C M r b tx : Nat) : ScaleArgs where
  rank := r
  numRanks := N
  cta := ⟨r, [b]⟩
  grid := [C + 1]
  binders := [`bx]
  threads := [threadsOf N, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := tensors N C M r
  allocs := k27Allocs
  support := Ops.supportConservative

/-- The thread agent of thread `tx` of CTA `b` on rank `r`. -/
def genAgent (r b tx : Nat) : Agent := .thread ⟨r, [b]⟩ (tx / 32) tx

theorem genArgs_agent (N C M r b tx : Nat) : (genArgs N C M r b tx).threadAgent = genAgent r b tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, genArgs, genAgent,
    warpSize]

/-- The participating threads: `T` per CTA, `C + 1` CTAs per rank `r < N`, each under its own
warp index `tx / 32`. -/
def genThreads (N C M : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [b]⟩ w tx =>
    if r < N ∧ b ≤ C ∧ tx < threadsOf N ∧ w = tx / 32 then some (genArgs N C M r b tx) else none
  | _ => none

theorem genThreads_some {N C M : Nat} {a : Agent} {args : ScaleArgs}
    (h : genThreads N C M a = some args) :
    ∃ r b tx, r < N ∧ b ≤ C ∧ tx < threadsOf N ∧ a = genAgent r b tx ∧
      args = genArgs N C M r b tx := by
  match a, h with
  | .thread ⟨r, [b]⟩ w tx, h =>
    simp only [genThreads] at h
    split at h
    · rename_i hc
      obtain ⟨hr, hb, htx, rfl⟩ := hc
      exact ⟨r, b, tx, hr, hb, htx, rfl, (Option.some.inj h).symm⟩
    · cases h

/-- UNSIGNED, CANDIDATE (#2597). The generated K27 launch: F15's nested-site program with the
F10b library and the fill plan `plan` (DL-130), no signal words. -/
noncomputable def genK27Launch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAt plan env σ₀ (genThreads N C M) (genBody N C M) []

/-- The library of thread `tx` of CTA `b` on rank `r`. -/
noncomputable def genLib (plan : Ops.FillPlan) (N C M r b tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (genArgs N C M r b tx).worker.mode (genArgs N C M r b tx).worker.support
    (genArgs N C M r b tx).worker.rounding plan

/-- The launch frame of CTA `b` on rank `r`. -/
def frame0 (N C M r b : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`bx, .integer b)] ++ tensors N C M r, (tensors N C M r).map Prod.fst ++ [`bx], none⟩

theorem genArgs_valid {N C M r b tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit)
    (hC : C + 1 < int32Limit) (hb : b ≤ C) (htx : tx < threadsOf N) :
    (genArgs N C M r b tx).valid = Bool.true := by
  have hT : threadsOf N < int32Limit := by unfold threadsOf int32Limit at *; omega
  have hnd : ((tensors N C M r).map Prod.fst ++ [`bx]).Nodup := by
    first | decide | simp [tensors]
  rw [ScaleArgs.valid_iff]
  refine ⟨hr, ?_, rfl, by simp [genArgs], by simp [genArgs], rfl,
    rfl, ?_, ?_, rfl, rfl, ?_, ?_, ?_, hnd, ?_⟩
  · show N < int32Limit; unfold int32Limit at *; omega
  · intro n hn; simp only [genArgs, List.mem_singleton] at hn; subst hn; omega
  · simp [genArgs, Expr.inBounds]; omega
  · intro n hn; simp only [genArgs, List.mem_cons, List.mem_nil_iff, or_false] at hn
    rcases hn with rfl | rfl | rfl
    · exact ⟨by unfold threadsOf; omega, hT⟩
    all_goals exact ⟨by decide, by unfold int32Limit; omega⟩
  · show [threadsOf N, 1, 1].prod < int32Limit; simpa using hT
  · simp [genArgs, Expr.inBounds, htx]
  · intro e he; simp [genArgs, tensors] at he; rcases he with rfl | rfl | rfl | rfl <;> rfl

/-! ## Program and start -/

/-- The launch facts. -/
def factsOf (N C M : Nat) : List Statement :=
  [fact `num_ranks N, fact `num_channels C, fact `num_recv_tokens M,
    SyncCut.declareThreads (threadsOf N)] ++ BlocksCut.declare `barrier_signal 0 (threadsOf N * N)

theorem genBody_eq (N C M : Nat) : genBody N C M = factsOf N C M ++ k27Code := by
  simp [genBody, factsOf]

theorem stmtsRefs_append (xs ys : List Statement) :
    VeriTile.TileLang.Macro.stmtsRefs (xs ++ ys) = VeriTile.TileLang.Macro.stmtsRefs xs ++ VeriTile.TileLang.Macro.stmtsRefs ys := by
  induction xs with
  | nil => simp [VeriTile.TileLang.Macro.stmtsRefs]
  | cons s ss ih => simp [VeriTile.TileLang.Macro.stmtsRefs, ih]

theorem writtenList_append (xs ys : List Statement) :
    Params.writtenList (xs ++ ys) = Params.writtenList xs ++ Params.writtenList ys := by
  induction xs with
  | nil => simp [Params.writtenList]
  | cons s ss ih => simp [Params.writtenList, ih]

theorem checkL_append (u : List Name) (uni : Bool) (xs ys : List Statement) :
    Nested.checkL u uni (xs ++ ys) = (Nested.checkL u uni xs >>= fun u' => Nested.checkL u' uni ys) := by
  induction xs generalizing u with
  | nil => simp [Nested.checkL, bind, Except.bind, pure, Except.pure]
  | cons s ss ih =>
    simp only [List.cons_append, Nested.checkL]
    cases h : Nested.checkS u uni s with
    | error e => rfl
    | ok u1 => exact ih u1

/-- The launch facts contribute the same names whatever their values. -/
theorem facts_refs (N C M : Nat) : VeriTile.TileLang.Macro.stmtsRefs (factsOf N C M) = VeriTile.TileLang.Macro.stmtsRefs (factsOf 0 0 0) := by
  simp [factsOf, fact, SyncCut.declareThreads, BlocksCut.declare, VeriTile.TileLang.Macro.stmtsRefs, VeriTile.TileLang.Macro.stmtRefs,
    Params.placeNames, VeriTile.TileLang.Macro.placeRefs, Params.valueRefs]

theorem facts_written (N C M : Nat) :
    Params.writtenList (factsOf N C M) = Params.writtenList (factsOf 0 0 0) := by
  simp [factsOf, fact, SyncCut.declareThreads, BlocksCut.declare, Params.writtenList,
    Params.writtenNames, Params.placeTargets, Params.placeCoords, Params.valueCoords]

theorem facts_check (N C M : Nat) (u : List Name) :
    Nested.checkL u Bool.true (factsOf N C M) = Nested.checkL u Bool.true (factsOf 0 0 0) := by
  simp [factsOf, fact, SyncCut.declareThreads, BlocksCut.declare, Nested.checkL, Nested.checkS,
    Nested.uniformV, bind, Except.bind]

/-- The body passes the uniformity check of DL-120: `DC:35` tests the CTA index, and the
`T.ld` under `if tx < num_ranks` is per-thread. The launch-fact values do not enter the check,
so it reduces to the closed instance, which the kernel evaluates. -/
theorem genK27_uniform (N C M : Nat) : Nested.uniformCheck (genBody N C M) = .ok () := by
  have h0 : Nested.uniformCheck (genBody 0 0 0) = .ok () := by decide +kernel
  rw [genBody_eq] at h0 ⊢
  unfold Nested.uniformCheck at h0 ⊢
  rw [stmtsRefs_append, writtenList_append, checkL_append] at h0 ⊢
  rw [facts_refs N C M, facts_written N C M, facts_check N C M]
  exact h0

/-- Each thread runs the nested-site program with its per-thread library. -/
theorem genK27_program (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M r b tx : Nat} (hr : r < N) (hb : b ≤ C) (htx : tx < threadsOf N) :
    (genK27Launch plan env σ₀ N C M).program (genAgent r b tx) =
      Nested.program (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
        (genLib plan N C M r b tx) := by
  have h : genThreads N C M (genArgs N C M r b tx).threadAgent = some (genArgs N C M r b tx) := by
    rw [genArgs_agent]; simp [genThreads, genAgent, hr, hb, htx]
  have := Nested.threadLaunchAt_program (plan := plan) (env := env) (σ := σ₀)
    (body := genBody N C M) (signals := []) (floats := none) h
  rw [genArgs_agent] at this
  exact this

/-- `DC:31` lowered at thread `tx`. -/
def tidL (tx : Nat) : Statement := .assign (.variable `tx) (.integer tx)

/-- The start body of thread `tx`: `genBody` with `DC:31` lowered. -/
def genBodyL (N C M tx : Nat) : List Statement :=
  fact `num_ranks N :: fact `num_channels C :: fact `num_recv_tokens M ::
    SyncCut.declareThreads (threadsOf N) ::
    (BlocksCut.declare `barrier_signal 0 (threadsOf N * N) ++ [tidL tx, .branch bx0 k27Clear k27Scan])

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
/-- The lowering leaves the two arms and the CTA test unchanged. -/
theorem lower_arms (a : ScaleArgs) : lowerBody a k27Clear = .ok k27Clear ∧
    lowerBody a k27Scan = .ok k27Scan ∧ lowerScaleQueries a queryFrame bx0 = .ok bx0 := by
  refine ⟨?_, ?_, ?_⟩ <;>
  simp [k27Clear, k27Scan, bx0, tid, acq, if41, ld42, sync43, clearCall, Cursor.rendezvousCall,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs,
    lowerScaleQueriesIndices, isScaleScalarQuery, bind, Except.bind, pure, Except.pure]

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- **The start.** Every thread of every CTA starts on the launch frame of its CTA and the body
with `DC:31` lowered to `tx = <its index>`. -/
theorem genK27_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r b tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hb : b ≤ C) (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N) :
    (genK27Launch plan env σ₀ N C M).start (genAgent r b tx) =
      some (.ok (Cursor.start (frame0 N C M r b σ₀) (genBodyL N C M tx) [])) := by
  have ha := (genArgs_agent N C M r b tx).symm
  rw [genK27Launch, Nested.threadLaunchAt_start (genK27_uniform N C M)]
  simp only [Scale.threadLaunchAt, threadLaunch, genThreads, genAgent, hr, hb, htx, and_self,
    true_and, if_true, Option.map_some, Option.some.injEq]
  split
  swap
  · rename_i h; exact absurd ha h
  have hv := genArgs_valid (M := M) hr hN hC hb htx
  have h32 : tx < int32Limit := by unfold threadsOf int32Limit at *; omega
  simp only [ScaleArgs.initialCursor, ScaleArgs.toExecFrame, hv]
  simp only [Bool.not_true, Bool.false_eq_true, if_false, genArgs, hσ, bne_self_eq_false]
  obtain ⟨h1, h2, h3⟩ := lower_arms (genArgs N C M r b tx)
  simp only [genArgs] at h1 h2 h3
  simp [genBody, genBodyL, k27Code, tid, tidL, fact, SyncCut.declareThreads, BlocksCut.declare, h1, h2, h3,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs,
    lowerScaleQueriesIndices, evalQueryNat, isScaleScalarQuery,
    checkedNat, h32, bind, Except.bind, pure, Except.pure, frame0, htx]

/-! ## The first refusal on a scan CTA -/

/-- `DC:52` hides the `DC:56` load (patched 60), and is not itself a site. -/
theorem dc52_hides_site : Cursor.site [] dc52 = Bool.false ∧
    Macro.anyNested (Cursor.site []) dc52 = Bool.true := by
  constructor <;> rfl

/-- **The first refusal on a scan CTA.** In every frame, for every library and every
continuation, the nested walk refuses `DC:52` (patched 56) with `Nested.loopRefusal` (DL-121).
Clearing it needs a loop admission beyond F7c: symbolic bounds, a negative step and a body with
local statements around the site. -/
theorem genK27_dc52_refused (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (lib : Ops.Library) :
    Nested.walkS ctx [] chk dc52 after K lib = .fail Nested.loopRefusal := by
  have h := dc52_hides_site
  have hl : ∃ v vs a body, dc52 = .loop v vs a body := ⟨_, _, _, _, rfl⟩
  obtain ⟨v, vs, a, body, he⟩ := hl
  rw [he] at h ⊢
  simp only [Nested.walkS, Nested.plain, h.1, h.2, Bool.false_eq_true, if_false, if_true]

#axiomsClean genArgs_agent
#axiomsClean genThreads_some
#axiomsClean genArgs_valid
#axiomsClean checkL_append
#axiomsClean facts_check
#axiomsClean genK27_uniform
#axiomsClean genK27_program
#axiomsClean genK27_start
#axiomsClean dc52_hides_site
#axiomsClean genK27_dc52_refused

#print axioms genK27_program
#print axioms genK27_start
#print axioms genK27_dc52_refused

end VeriTile.Bench.DeepEP.GeneratedK27
