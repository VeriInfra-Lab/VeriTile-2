import VeriTile.TileLang.Scale.Cursor

/-! UNSIGNED candidate (#2597, owner list 84 item 4, reading (a)). The warp-scope barrier
reading of `T.sync_warp()` on the TileScale cursor, additive: `Cursor.resolveCut` keeps its
refusal "sync_warp has no warp-barrier cut" (DL-153), and callers that opt into the warp
reading use `Cursor.resolveCutWithWarp` / `Cursor.cutAfterWithWarp`.

The pin is TileScale `9ba8a605`: `sync_warp()` takes no operand (`builtin.py:1082-1084`) and is
printed as `__syncwarp()`, the full mask (`codegen_cuda.cc:2752-2753`).

**Reuse of the #1557 named-barrier object (owner list 84 item 4).** The event is not new. It is
the existing `Primitive.tileWarpBarrier` (PrimitiveSources.md §7 A5 (c), no mask): one round
of the same `phaseRound` shape that `tileNamedBarrier` uses for #1557, on the per-warp phase
object `Counter.phase c (warpPhaseId named w)`. What cannot be reused is #1557's *admission*:
its reading takes only an id in the launch's declared `named` list, and the warp object's id is
never in that list (signed `warpPhaseId_ne_named`). Taking the warp number itself as a named id
fails too: the K25/K26/K28 named ids are rank numbers `0..R-1`, so warp `w` would share the
counter of the group barrier of rank `w`, and id `0` is the block counter under #1557's
decision (c). No signed definition changes here.

Per-thread state lives in a cursor binding no source identifier can spell:
- `phaseName`: how many warp-barrier events this thread has issued (even = next event is the
  arrival, odd = the return; missing = 0). One tally per thread suffices: a thread is in one
  warp, and the warp selects the counter.

The rendezvous is the docstring "Synchronize all threads in a warp." (E-TS18). The memory order
across it is A5 (c) (`tilescale_barrier_orders_memory`); a kernel theorem built on this cut must
declare A5 (c). Not covered: `T.sync_warp` with a mask, a block that is not whole warps,
lanes of one warp that reach different `T.sync_warp` statements (the counter does not tell
statements apart, so such lanes rendezvous with each other, as `__syncwarp` does on SM 70 and
later), and **exited lanes**: CUDA's `__syncwarp` waits only for the lanes of the mask that have not
exited, while this reading always waits for 32 arrivals, so a warp with a lane that has left the
kernel rendezvous on hardware but deadlocks here, and every conclusion after that barrier is
vacuous. (A live lane that skips the call is outside the CUDA contract, which requires every
non-exited lane of the mask to execute a matching `__syncwarp`: undefined on hardware, a deadlock in
the model.) The cut sees one thread's cursor only, so it
cannot refuse that case; it is a limits row, not a refusal.

**Coupling of the lists.** The only exposed resolver is `Cursor.resolveCutWithWarp`, whose base is
`Cursor.resolveCut` and whose warp objects use `named = []`, the list of `resolveCut`'s block
counter `SyncCut.phaseObject` (`blockPhaseId []`). With a non-empty list against that base the
objects alias: warp 1 of `List.range 8` is `SyncCut.phaseObject c 256` (both `.phase c 9`, see the
test). The `named`-parametric form waits for #1557's `resolveCutWithNamed` and an isolation lemma
against its `blockPhaseObjectWithNamed named`.

**Reach.** No launch path calls `resolveCutWithWarp` / `cutAfterWithWarp` yet, and no generated
launch binds `SyncCut.threadsName` (DL-110): the reading runs only on hand-built cursors, and no
kernel theorem uses it.

**Refusals.** Eight distinct strings: six cursor refusals (no thread count, non-positive count,
not whole warps, warp index outside the block, not a thread agent, a mask), two phase refusals
(negative, not an integer), and the fallback "sync_warp has no warp-barrier instance", which is
unreachable: `tileWarpBarrier` returns `some` for a thread agent with no mask, epoch at least 1 and
width 32. "Warp index outside" and "mask" are defensive: `threadAgent` never builds the first, and
the pin's `sync_warp()` has no operand. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace WarpSyncCut

open private phaseRound from VeriTile.Dist.Event.Instances

/-- The physical warp width. -/
def width : Nat := 32

/-- Not a Python identifier, so no source name collides with it. -/
def phaseName : Name := .str .anonymous "#warp_barrier_phase"

/-- The number of warp-barrier events issued so far. -/
def phaseOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup phaseName with
  | none => .ok 0
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error "negative warp barrier phase"
  | some _ => .error "warp barrier phase is not an integer"

/-- The block's thread count, from the binding `SyncCut.threadsName`. -/
def threadsOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup SyncCut.threadsName with
  | some (.integer n) => if 0 < n then .ok n.toNat else .error "sync_warp needs a positive block thread count"
  | _ => .error "sync_warp needs the block thread count"

/-- The per-warp phase object of warp `w` of CTA `c`. -/
def phaseObject (named : List Nat) (c : Cta) (w : Nat) : Counter :=
  .phase c (Primitive.warpPhaseId named w)

/-- Event `k` of a thread of warp `w`, written out: the arrival of call `k / 2 + 1` for an even
`k`, its return for an odd `k`. -/
def half (named : List Nat) (c : Cta) (w k : Nat) : Event :=
  if k % 2 = 0 then .bump ⟨phaseObject named c w, .add, 1, .atomic .cta .release⟩
  else .wait (phaseObject named c w) .ge ((k / 2 + 1) * width) (.atomic .cta .acquire)

/-- Event `k` of a thread's warp barriers, from the A5 (c) instance `tileWarpBarrier`. -/
def warpEvent (named : List Nat) (a : Agent) (threads k : Nat) : Except String Event := do
  let .thread _ w _ := a | throw "sync_warp needs a thread agent"
  unless threads % width = 0 do throw "sync_warp needs a block of whole warps"
  unless w < threads / width do throw "sync_warp: warp index outside the block"
  match Primitive.tileWarpBarrier named a none (k / 2 + 1) width with
  | some (.barrier bump wait _) => .ok (if k % 2 = 0 then bump else wait)
  | _ => throw "sync_warp has no warp-barrier instance" -- unreachable, see the module docstring

/-- The two halves are those of `tileWarpBarrier` on the per-warp object, with the return
threshold `(k / 2 + 1) * 32`. -/
theorem warpEvent_eq (named : List Nat) {c : Cta} {w t threads : Nat} (k : Nat)
    (hd : threads % width = 0) (hw : w < threads / width) :
    warpEvent named (.thread c w t) threads k = .ok (half named c w k) := by
  by_cases h : k % 2 = 0 <;>
    simp [warpEvent, Primitive.tileWarpBarrier, half, phaseObject, width, hd, hw, h,
      phaseRound, bind, Except.bind, pure, Except.pure] at hd hw ⊢ <;> first | rfl | exact hw

theorem warpEvent_nonThread (named : List Nat) {a : Agent} (h : ∀ c w t, a ≠ .thread c w t)
    (threads k : Nat) : warpEvent named a threads k = .error "sync_warp needs a thread agent" := by
  cases a with
  | thread c w t => exact absurd rfl (h c w t)
  | _ => rfl

theorem warpEvent_partial (named : List Nat) (c : Cta) (w t : Nat) {threads : Nat}
    (hd : threads % width ≠ 0) (k : Nat) :
    warpEvent named (.thread c w t) threads k = .error "sync_warp needs a block of whole warps" := by
  simp [warpEvent, hd, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

theorem warpEvent_outside (named : List Nat) (c : Cta) {w t threads : Nat}
    (hd : threads % width = 0) (hw : ¬ w < threads / width) (k : Nat) :
    warpEvent named (.thread c w t) threads k = .error "sync_warp: warp index outside the block" := by
  simp [warpEvent, hd, hw, bind, Except.bind, pure, Except.pure, MonadExceptOf.throw]

/-! ### Isolation, from the signed facts of `Instances.lean` -/

/-- Two warps never share a counter (`warpPhaseId_injective`). -/
theorem phaseObject_ne {named : List Nat} (c : Cta) {w v : Nat} (h : w ≠ v) :
    phaseObject named c w ≠ phaseObject named c v := fun e =>
  h (Primitive.warpPhaseId_injective named (Counter.phase.inj e).2)

/-- A warp counter is no named barrier of the launch (`warpPhaseId_ne_named`). This is also why
#1557's admission (`barrierId ∈ named`) cannot take it. -/
theorem phaseObject_ne_named {named : List Nat} {id : Nat} (hm : id ∈ named) (c : Cta) (w : Nat) :
    phaseObject named c w ≠ .phase c id := fun e =>
  Primitive.warpPhaseId_ne_named hm w (Counter.phase.inj e).2

/-- A warp counter is not the block barrier's of the same launch (`blockPhaseId_ne_warpPhaseId`). -/
theorem phaseObject_ne_block (named : List Nat) (c : Cta) {warps w : Nat} (h : w < warps) :
    phaseObject named c w ≠ .phase c (Primitive.blockPhaseId named warps) := fun e =>
  Primitive.blockPhaseId_ne_warpPhaseId named h (Counter.phase.inj e).2.symm

/-- With `named = []`, as `Cursor.resolveCut` uses, the warp counters miss `SyncCut.phaseObject`. -/
theorem phaseObject_ne_syncCut (c : Cta) {threads w : Nat} (h : w < (threads + 31) / 32) :
    phaseObject [] c w ≠ SyncCut.phaseObject c threads :=
  phaseObject_ne_block [] c h

end WarpSyncCut

/-! ## Additive cursor connection -/

namespace Cursor

/-- After one half-step at phase `k`: the tally becomes `k + 1`, and the statement stays at the
head of `todo` after the arrival. -/
def warpBarrierNext (q : Cursor) (s : Statement) (k : Nat) : Cursor :=
  { q with
    names := (WarpSyncCut.phaseName, .integer (k + 1)) :: q.names
    todo := if k % 2 = 0 then s :: q.todo else q.todo }

/-- Resolve `T.sync_warp()` (no operand) on the per-warp counter of the calling thread. -/
def resolveWarpBarrier (named : List Nat) (q : Cursor) (s : Statement) (a : Agent) :
    Except String (Next (Except String Cursor)) := do
  let threads ← WarpSyncCut.threadsOf q.names
  let k ← WarpSyncCut.phaseOf q.names
  let e ← WarpSyncCut.warpEvent named a threads k
  return .emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok (q.warpBarrierNext s k)

/-- Additive resolver: `T.sync_warp()` gets the warp reading on the counters of `named = []`, a
masked `T.sync_warp` is refused by name, and every other statement goes to `Cursor.resolveCut`,
whose block counter uses the same empty list (`phaseObject_ne_syncCut`). -/
noncomputable def resolveCutWithWarp (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.sync_warp [] => q.resolveWarpBarrier [] s a
  | .invoke `T.sync_warp (_ :: _) => .error "sync_warp with a mask has no reading"
  | _ => q.resolveCut s a layout

/-- `cutAfter` with `resolveCutWithWarp`. -/
noncomputable def cutAfterWithWarp (ctx : Worker) (p : Cursor) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, p.rest with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithWarp s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- The additive cut agrees with `resolveCut` at every site but `T.sync_warp`. -/
theorem resolveCutWithWarp_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (h : ∀ args, s ≠ .invoke `T.sync_warp args) :
    q.resolveCutWithWarp s a layout = q.resolveCut s a layout := by
  unfold resolveCutWithWarp
  split
  · exact absurd rfl (h _)
  · exact absurd rfl (h _)
  · rfl

/-- **The cut of `T.sync_warp()`**: one event of the A5 (c) warp barrier of the thread's warp. -/
theorem resolveWarpBarrier_spec (named : List Nat) (q : Cursor) (s : Statement)
    {c : Cta} {w t threads k : Nat}
    (ht : WarpSyncCut.threadsOf q.names = .ok threads) (hk : WarpSyncCut.phaseOf q.names = .ok k)
    (hd : threads % WarpSyncCut.width = 0) (hw : w < threads / WarpSyncCut.width) :
    q.resolveWarpBarrier named s (.thread c w t) =
      .ok (.emitGroup ⟨.thread c w t, WarpSyncCut.half named c w k, .noValue⟩ []
        fun _ => .ok (q.warpBarrierNext s k)) := by
  simp [resolveWarpBarrier, ht, hk, WarpSyncCut.warpEvent_eq named k hd hw, bind, Except.bind,
    pure, Except.pure]

theorem resolveCutWithWarp_sync_warp (q : Cursor) (a : Agent) (layout) :
    q.resolveCutWithWarp (.invoke `T.sync_warp []) a layout =
      q.resolveWarpBarrier [] (.invoke `T.sync_warp []) a := rfl

theorem resolveCutWithWarp_mask (q : Cursor) (a : Agent) (layout)
    (x : Argument) (xs : List Argument) :
    q.resolveCutWithWarp (.invoke `T.sync_warp (x :: xs)) a layout =
      .error "sync_warp with a mask has no reading" := rfl

end Cursor

end VeriTile.TileLang.Scale
