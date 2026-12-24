import VeriTile.Dist.Event.TileLangSync
import VeriTile.TileLang.DSL.Expr

/-! UNSIGNED (#2804 F5). Launch facts and per-thread barrier state for the
`T.sync_threads()` cut of the TileScale cursor (`Cursor.resolveCut`).

The cursor holds only lexical state, so both facts live in its bindings, under
names that no source identifier can spell:

- `threadsName`: the block's thread count. A launch binds it once, for example
  with the statement `declareThreads n` ahead of the body.
- `phaseName`: how many block-barrier events this thread has issued. An even
  count means the next event is an arrival, an odd one a return. A missing
  binding is the count 0.

`blockEvent` generates the events of the D8 row `TileLangSync.blockBarrier` with
`named = []`: the cursor refuses every named barrier, so an admitted run has no
named phase object. The events are D8's, but the memory order is not documented
D8: at TileScale `9ba8a605` no documentation names `__syncthreads` for
`T.sync_threads()`, so the memory order of `DD:87`, `DD:114` and `DC:237` rests on
the registered assumption A5 (a) (`tilescale_barrier_orders_memory`). A kernel
theorem built on this cut must declare A5 (a). -/

namespace VeriTile.TileLang.Scale.SyncCut
open Lean VeriTile.Dist

/-- Not a Python identifier, so no source name collides with it. -/
def threadsName : Name := .str .anonymous "#block_threads"

/-- Not a Python identifier, so no source name collides with it. -/
def phaseName : Name := .str .anonymous "#block_barrier_phase"

/-- Binds the block's thread count for the barrier cut. -/
def declareThreads (n : Nat) : Statement := .assign (.variable threadsName) (.integer n)

/-- The number of block-barrier events issued so far. -/
def phaseOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup phaseName with
  | none => .ok 0
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error "negative barrier phase"
  | some _ => .error "barrier phase is not an integer"

/-- The block's thread count from the bindings. -/
def threadsOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup threadsName with
  | some (.integer n) => if 0 < n then .ok n.toNat else .error "sync_threads needs a positive block thread count"
  | _ => .error "sync_threads needs the block thread count"

/-- The signed D8 arguments of the `k / 2 + 1`-th call. -/
def args (a : Agent) (threads k : Nat) : Primitive.TileLangSync.Args :=
  { issuer := a, barrier := ⟨.global a.rankOf, ⟨""⟩, 0⟩, epoch := k / 2 + 1,
    threads, warps := (threads + 31) / 32 }

/-- Event `k` of a thread's block barriers: the arrival of call `k / 2 + 1` for an
even `k`, its return for an odd `k`. -/
def blockEvent (a : Agent) (threads k : Nat) : Except String Event :=
  match Primitive.TileLangSync.blockBarrier (args a threads k) with
  | some (.barrier bump wait _) => .ok (if k % 2 = 0 then bump else wait)
  | _ => .error "sync_threads needs a thread agent"

/-- The phase object of the block barrier of CTA `c`. -/
def phaseObject (c : Cta) (threads : Nat) : Counter :=
  .phase c (Primitive.blockPhaseId [] ((threads + 31) / 32))

/-- Event `k` of a thread of CTA `c`, written out. -/
def half (c : Cta) (threads k : Nat) : Event :=
  if k % 2 = 0 then .bump ⟨phaseObject c threads, .add, 1, .atomic .cta .release⟩
  else .wait (phaseObject c threads) .ge ((k / 2 + 1) * threads) (.atomic .cta .acquire)

/-- The two halves are those of the signed reading `blockBarrier_eq`, on the block
phase object, with the return threshold `(k / 2 + 1) * threads`. -/
theorem blockEvent_eq {c : Cta} {g t threads : Nat} (k : Nat) (ht : 0 < threads) :
    blockEvent (.thread c g t) threads k = .ok (half c threads k) := by
  unfold blockEvent
  rw [Primitive.TileLangSync.blockBarrier_eq (args (.thread c g t) threads k) rfl
    (Nat.succ_pos _) ht rfl]
  by_cases h : k % 2 = 0 <;> simp [half, phaseObject, args, h]

theorem threadsOf_pos {names : List (Name × Expr.Scalar)} {n : Nat}
    (h : threadsOf names = .ok n) : 0 < n := by
  unfold threadsOf at h
  split at h
  · rename_i m _
    split at h
    · cases h; omega
    · cases h
  · cases h

/-- A CTA, warp-group or rank agent has no block-barrier reading. -/
theorem blockEvent_nonThread {a : Agent} (h : ∀ c g t, a ≠ .thread c g t) (threads k : Nat) :
    blockEvent a threads k = .error "sync_threads needs a thread agent" := by
  unfold blockEvent Primitive.TileLangSync.blockBarrier
  cases a with
  | thread c g t => exact absurd rfl (h c g t)
  | _ => rfl

end VeriTile.TileLang.Scale.SyncCut
