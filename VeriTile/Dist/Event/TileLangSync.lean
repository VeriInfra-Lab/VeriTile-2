import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.TileLang.DSL.Sync

/-! Signed (#1362, owner list 9 of 2026-12-12). A3.7 step 2 of #89 (owner decision of
2026-12-09: Q1 (a), Q2 (a); sign-package decisions of 2026-12-10: 1 (a), 2 (a), 3 (a), 4 (b),
5 (a), and #1298 Q1 (b)): the S2 reading of the base TileLang synchronization calls that
`Statement.syncOp` parses, `documents/dist/PrimitiveSources.md` §5.10 and the named assumption
A19 of §7 (`Assumption.tilelang_barrier_phase_reading`, built-in registry). The block barrier's
phase object `blockPhaseId` is beside `warpPhaseId` in `VeriTile/Dist/Event/Instances.lean`;
the witnesses are in `tests/lean/dist/TileLangSyncWitness.lean`.

What is read here, row by row of §5.10:

- `T.sync_threads()` is the block barrier of D8 (documented: the TileLang programming
  guide at 35850c06 names `__syncthreads()`), on the phase object `blockPhaseId`.
- `T.sync_threads(id, count)` and `T.named_barrier_arrive(id, count)` have no reading: no base
  TileLang kernel in scope calls a named barrier (the owner's rule of 2026-11-12 and decision
  1 (a) of 2026-12-10; deferred to #1557).
- `T.mbarrier_arrive`, `T.mbarrier_expect_tx`, `T.mbarrier_wait_parity` and the load form
  of `T.tma_copy(…, barrier=)` act on the mbarrier as a counter word (A19). A parity
  operand other than 0 or 1 has no reading (#1298 Q1 (b)).
- `T.ws(role)` has no event; it selects the threads of a role (documented, roles 0 and 1).

The evaluation of operands, the launch facts (`phases`, `weight`, `named`, `warps`) and the
admission of a program stay with their layers, as for `Row.instantiate`. -/

namespace VeriTile.Dist.Primitive

namespace TileLangSync

open VeriTile.TileLang (SyncOp)

/-- Signed (#1362, owner list 9 of 2026-12-12). One admitted synchronization call after its operands were evaluated at
the source, with the launch facts it needs. -/
structure Args where
  /-- The calling agent. For `tma_copy`, `.group c g` is the 128-thread role of `T.ws(g)` (the
  leader-election scope); in `warpPhaseId` the index of a group is a warp, not a role. -/
  issuer : Agent
  /-- The evaluated `mbarrier` (or `barrier=`) operand. -/
  barrier : Addr
  /-- The evaluated `parity` operand. -/
  parity : Nat := 0
  /-- For a wait: the number of completed phases of the mbarrier the wait stands for. -/
  phases : Nat := 0
  /-- The arrive count plus the expected transaction count of every phase of the mbarrier. -/
  weight : Nat := 1
  /-- The transaction count (bytes) of a `tma_copy` load. -/
  bytes : Nat := 0
  src : List Addr := []
  dst : List Addr := []
  /-- One-based number of this call among the issuer's calls at the same barrier. -/
  epoch : Nat := 1
  /-- Every named barrier id of the launch. -/
  named : List Nat := []
  /-- The thread count of the block. -/
  threads : Nat := 0
  /-- The warp count of the launch, `threads / 32` rounded up. -/
  warps : Nat := 0

/-- Signed (#1362, owner list 9 of 2026-12-12). PrimitiveSources.md §5.10 `sync_threads` without operands, read by D8
(documented). Every thread of the block takes part; the phase object is `blockPhaseId`. -/
def blockBarrier (x : Args) : Option Instance := do
  let .thread c _ _ := x.issuer | none
  guard (0 < x.epoch ∧ 0 < x.threads ∧ x.warps = (x.threads + 31) / 32)
  let counter := Counter.phase c (blockPhaseId x.named x.warps)
  return .barrier (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
    (.wait counter .ge (x.epoch * x.threads) (.atomic .cta .acquire)) Bool.false

/-- Signed (#1362, owner list 9 of 2026-12-12). PrimitiveSources.md §5.10 rows read by A19. The block barrier is
`blockBarrier` (D8), not this reading, so `.blockBarrier` gives `none` here. The named
barriers have no reading (owner decision 1 (a) of 2026-12-10). -/
def underReading (_ : Assumption.tilelang_barrier_phase_reading) : SyncOp → Args → Option Instance
  | .blockBarrier, _ => none
  | .namedBarrier .., _ => none
  | .namedArrive .., _ => none
  | .mbarrierArrive _, x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrier.space = .barrier c)
    return .events [.bump ⟨.word x.barrier, .add, 1, .atomic .cta .release⟩]
  | .mbarrierExpectTx .., x => do
    -- A19: the expected count is part of `weight`; the call has no event of its own.
    let .thread c _ _ := x.issuer | none
    guard (x.barrier.space = .barrier c)
    return .events []
  | .mbarrierWaitParity .., x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrier.space = .barrier c ∧ 0 < x.weight ∧ x.parity = (x.phases + 1) % 2)
    return .events [.wait (.word x.barrier) .ge (x.phases * x.weight) (.atomic .cta .acquire)]
  | .tmaCopy .., x => do
    -- A load is one transfer per role (leader election, E-TL4); its issuer is the role.
    let .group c _ := x.issuer | none
    guard (x.barrier.space = .barrier c ∧ x.src.length = x.dst.length ∧ 0 < x.bytes ∧
      x.dst.all (·.space == .shared c))
    return .transfer ⟨x.issuer,
      ⟨x.src, x.dst, Bool.true, some ⟨.word x.barrier, .add, x.bytes, .atomic .cta .release⟩⟩,
      Bool.false⟩

/-- Signed (#1362, owner list 9 of 2026-12-12). PrimitiveSources.md §5.10 `ws`, documented by the docstring's two
examples only: whether the thread with `tx = tid` of a one-dimensional block runs the body of
`T.ws(role)`. Every other role, also `-1` and several operands, has no reading (`none`). -/
def wsRole (role tid : Nat) : Option Bool :=
  if role < 2 then some (decide (128 * role ≤ tid ∧ tid < 128 * (role + 1))) else none

/-- Signed (#1362, owner list 9 of 2026-12-12). A19: a wait stands for the phase whose parity it names, and
returns once that many phases of `weight` each have completed on the mbarrier word. -/
theorem mbarrierWaitParity_eq (r : Assumption.tilelang_barrier_phase_reading) (b p : TileLang.Value)
    (x : Args) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (hs : x.barrier.space = .barrier c) (hw : 0 < x.weight) (hp : x.parity = (x.phases + 1) % 2) :
    underReading r (.mbarrierWaitParity b p) x =
      some (.events [.wait (.word x.barrier) .ge (x.phases * x.weight) (.atomic .cta .acquire)]) := by
  simp [underReading, hi, hs, hw, hp]

/-- Signed (#1362, owner list 9 of 2026-12-12). A wait whose parity is not that of the phase it stands for has no reading;
so has every parity operand other than 0 or 1 (#1298 Q1 (b)). -/
theorem mbarrierWaitParity_parity (r : Assumption.tilelang_barrier_phase_reading)
    (b p : TileLang.Value) (x : Args) (hp : x.parity ≠ (x.phases + 1) % 2) :
    underReading r (.mbarrierWaitParity b p) x = none := by
  simp only [underReading]
  split <;> simp [hp]

/-- Signed (#1362, owner list 9 of 2026-12-12). A19: a `tma_copy` load is one transfer of the role whose completion
adds its byte count to the mbarrier word with a CTA-scope release. -/
theorem tmaCopy_eq (r : Assumption.tilelang_barrier_phase_reading) (s d b : TileLang.Value)
    (x : Args) {c : Cta} {g : Nat} (hi : x.issuer = .group c g)
    (hs : x.barrier.space = .barrier c) (hl : x.src.length = x.dst.length) (hb : 0 < x.bytes)
    (hd : x.dst.all (·.space == .shared c)) :
    underReading r (.tmaCopy s d b) x = some (.transfer ⟨x.issuer,
      ⟨x.src, x.dst, Bool.true, some ⟨.word x.barrier, .add, x.bytes, .atomic .cta .release⟩⟩,
      Bool.false⟩) := by
  simp [underReading, hi, hs, hl, hb, hd]

/-- Signed (#1362, owner list 9 of 2026-12-12). D8 for `T.sync_threads()`: one round of every thread of the block on the
phase object `blockPhaseId`, a CTA-scope release on arrival and acquire on return. -/
theorem blockBarrier_eq (x : Args) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (he : 0 < x.epoch) (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    blockBarrier x = some (.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false) := by
  simp [blockBarrier, hi, he, ht, hw]

/-- Signed (#1362, owner list 9 of 2026-12-12). `T.ws(0)` and `T.ws(1)` select the threads `128·role ≤ tid < 128·(role+1)`. -/
theorem wsRole_eq {role : Nat} (tid : Nat) (h : role < 2) :
    wsRole role tid = some (decide (128 * role ≤ tid ∧ tid < 128 * (role + 1))) := by
  simp [wsRole, h]

end TileLangSync

end VeriTile.Dist.Primitive
