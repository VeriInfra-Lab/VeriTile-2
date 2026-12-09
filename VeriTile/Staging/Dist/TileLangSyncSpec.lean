import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.TileLang.DSL.Sync

/-! UNSIGNED (#1362). A3.7 step 2 of #89 (owner decision of 2026-12-09: Q1 (a), Q2 (a)):
the S2 reading of the base TileLang synchronization calls that `Statement.syncOp` parses,
`documents/dist/PrimitiveSources.md` §5.10 and the named assumption A19 of §7.

Everything here waits for the owner's signature; nothing is in `FrozenStatements.tsv`.
No module of a main target imports this file. Each declaration has its final name and
namespace: on signature, `blockPhaseId` and its theorems move beside `warpPhaseId` in
`VeriTile/Dist/Event/Instances.lean`, A19 into the built-in registry of
`VeriTile/Dist/Assumptions.lean`, and the instance table to a main Dist module.

What is read here, row by row of §5.10:

- `T.sync_threads()` is the block barrier of D8 (documented: the TileLang programming
  guide at 35850c06 names `__syncthreads()`), on the phase object `blockPhaseId`.
- `T.sync_threads(id, count)` and `T.named_barrier_arrive(id, count)` are a group barrier
  on `Counter.phase c id`, as A4 and A5 (b) read the TileScale form; the base TileLang
  form takes that reading from A19 (b).
- `T.mbarrier_arrive`, `T.mbarrier_expect_tx`, `T.mbarrier_wait_parity` and the load form
  of `T.tma_copy(…, barrier=)` act on the mbarrier as a counter word (A19 (a)).
- `T.ws(role)` has no event; it selects the threads of a role (documented, roles 0 and 1).

The evaluation of operands, the launch facts (`phases`, `weight`, `roster`, `named`,
`warps`) and the admission of a program stay with their layers, as for
`Row.instantiate`. -/

namespace VeriTile.Dist

namespace Assumption

/-- A19, UNSIGNED (#1362). Opaque, like A1–A16, pending the trace semantics that can
state the reading; PrimitiveSources.md §7 A19 holds its text. -/
opaque tilelang_barrier_phase_reading : Prop

end Assumption

namespace TrustAssumptions

/-- UNSIGNED (#1362). Registry entry of A19. -/
def tilelang_barrier_phase_reading : TrustAssumption where
  name := `tilelang_barrier_phase_reading
  statement := Assumption.tilelang_barrier_phase_reading
  sourceOrRationale := "PrimitiveSources.md §7 A19 (UNSIGNED, #1362); TileLang 35850c06."
  affectedKernels := ["TileLang example_warp_specialize_gemm_barrierpipe_stage2.py"]
  assumptionClass := .semanticSource

end TrustAssumptions

attribute [trust_assumption TrustAssumptions.tilelang_barrier_phase_reading]
  Assumption.tilelang_barrier_phase_reading

namespace Primitive

/-- UNSIGNED (#1362; owner decision Q1 (a) on #89, 2026-12-09). The phase object of the
whole-block barrier `T.sync_threads()`: one above the phase objects of the launch's
`warps` warps, which `warpPhaseId named w` gives for `w < warps`. -/
def blockPhaseId (named : List Nat) (warps : Nat) : Nat := named.foldr max 0 + 1 + warps

/-- UNSIGNED (#1362). The block barrier is not the CTA barrier object 0. -/
theorem blockPhaseId_ne_cta (named : List Nat) (warps : Nat) : blockPhaseId named warps ≠ 0 := by
  unfold blockPhaseId
  omega

/-- UNSIGNED (#1362). The block barrier is no named barrier of the launch. -/
theorem blockPhaseId_ne_named {named : List Nat} {id : Nat} (h : id ∈ named) (warps : Nat) :
    blockPhaseId named warps ≠ id :=
  warpPhaseId_ne_named h warps

/-- UNSIGNED (#1362). The block barrier is no warp barrier of the launch's warps; the
premise `w < warps` is the one Q1 (a) accepts. -/
theorem blockPhaseId_ne_warpPhaseId (named : List Nat) {warps w : Nat} (h : w < warps) :
    blockPhaseId named warps ≠ warpPhaseId named w := by
  unfold blockPhaseId warpPhaseId
  omega

namespace TileLangSync

open VeriTile.TileLang (SyncOp)

/-- UNSIGNED (#1362). One admitted synchronization call after its operands were evaluated at
the source, with the launch facts it needs. -/
structure Args where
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
  /-- The evaluated `barrier_id` operand. -/
  id : Nat := 0
  /-- The evaluated `arrive_count` or `thread_count` operand. -/
  count : Nat := 0
  /-- One-based number of this call among the issuer's calls at the same barrier. -/
  epoch : Nat := 1
  /-- The threads that take part in the named barrier `id` throughout the invocation. -/
  roster : List Agent := []
  /-- Every named barrier id of the launch. -/
  named : List Nat := []
  /-- The thread count of the block. -/
  threads : Nat := 0
  /-- The warp count of the launch, `threads / 32` rounded up. -/
  warps : Nat := 0

/-- UNSIGNED (#1362). PrimitiveSources.md §5.10 `sync_threads` without operands, read by D8
(documented). Every thread of the block takes part; the phase object is `blockPhaseId`. -/
def blockBarrier (x : Args) : Option Instance := do
  let .thread c _ _ := x.issuer | none
  guard (0 < x.epoch ∧ 0 < x.threads ∧ x.warps = (x.threads + 31) / 32)
  let counter := Counter.phase c (blockPhaseId x.named x.warps)
  return .barrier (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
    (.wait counter .ge (x.epoch * x.threads) (.atomic .cta .acquire)) Bool.false

/-- UNSIGNED (#1362). PrimitiveSources.md §5.10 rows read by A19. The block barrier is
`blockBarrier` (D8), not this reading, so `.blockBarrier` gives `none` here. -/
def underReading (_ : Assumption.tilelang_barrier_phase_reading) : SyncOp → Args → Option Instance
  | .blockBarrier, _ => none
  | .namedBarrier .., x => do
    let c ← x.issuer.cta?
    tileNamedBarrier c x.id x.count x.epoch x.roster x.issuer
  | .namedArrive .., x => do
    let c ← x.issuer.cta?
    -- A19 (b): the arrival of the same round, without its wait.
    let .barrier arrive _ _ ← tileNamedBarrier c x.id x.count x.epoch x.roster x.issuer | none
    return .events [arrive]
  | .mbarrierArrive _, x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrier.space = .barrier c)
    return .events [.bump ⟨.word x.barrier, .add, 1, .atomic .cta .release⟩]
  | .mbarrierExpectTx .., x => do
    -- A19 (a): the expected count is part of `weight`; the call has no event of its own.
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

/-- UNSIGNED (#1362). PrimitiveSources.md §5.10 `ws`, documented by the docstring's two
examples only: whether thread `tid` of the block runs the body of `T.ws(role)`. Every
other role, also `-1` and several operands, has no reading (`none`). -/
def wsRole (role tid : Nat) : Option Bool :=
  if role < 2 then some (decide (128 * role ≤ tid ∧ tid < 128 * (role + 1))) else none

/-- UNSIGNED (#1362). A19 (a): a wait stands for the phase whose parity it names, and
returns once that many phases of `weight` each have completed on the mbarrier word. -/
theorem mbarrierWaitParity_eq (r : Assumption.tilelang_barrier_phase_reading) (b p : TileLang.Value)
    (x : Args) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (hs : x.barrier.space = .barrier c) (hw : 0 < x.weight) (hp : x.parity = (x.phases + 1) % 2) :
    underReading r (.mbarrierWaitParity b p) x =
      some (.events [.wait (.word x.barrier) .ge (x.phases * x.weight) (.atomic .cta .acquire)]) := by
  simp [underReading, hi, hs, hw, hp]

/-- UNSIGNED (#1362). A wait whose parity is not that of the phase it stands for has no reading. -/
theorem mbarrierWaitParity_parity (r : Assumption.tilelang_barrier_phase_reading)
    (b p : TileLang.Value) (x : Args) (hp : x.parity ≠ (x.phases + 1) % 2) :
    underReading r (.mbarrierWaitParity b p) x = none := by
  simp only [underReading]
  split <;> simp [hp]

/-- UNSIGNED (#1362). A19 (a): a `tma_copy` load is one transfer of the role whose completion
adds its byte count to the mbarrier word with a CTA-scope release. -/
theorem tmaCopy_eq (r : Assumption.tilelang_barrier_phase_reading) (s d b : TileLang.Value)
    (x : Args) {c : Cta} {g : Nat} (hi : x.issuer = .group c g)
    (hs : x.barrier.space = .barrier c) (hl : x.src.length = x.dst.length) (hb : 0 < x.bytes)
    (hd : x.dst.all (·.space == .shared c)) :
    underReading r (.tmaCopy s d b) x = some (.transfer ⟨x.issuer,
      ⟨x.src, x.dst, Bool.true, some ⟨.word x.barrier, .add, x.bytes, .atomic .cta .release⟩⟩,
      Bool.false⟩) := by
  simp [underReading, hi, hs, hl, hb, hd]

/-- UNSIGNED (#1362). D8 for `T.sync_threads()`: one round of every thread of the block on the
phase object `blockPhaseId`, a CTA-scope release on arrival and acquire on return. -/
theorem blockBarrier_eq (x : Args) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (he : 0 < x.epoch) (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    blockBarrier x = some (.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false) := by
  simp [blockBarrier, hi, he, ht, hw]

/-- UNSIGNED (#1362). `T.ws(0)` and `T.ws(1)` select the threads `128·role ≤ tid < 128·(role+1)`. -/
theorem wsRole_eq {role : Nat} (tid : Nat) (h : role < 2) :
    wsRole role tid = some (decide (128 * role ≤ tid ∧ tid < 128 * (role + 1))) := by
  simp [wsRole, h]

end TileLangSync

/-! ## Witnesses and refusals -/

section Checks
open TileLangSync VeriTile.TileLang

private def cta : Cta := ⟨0, [0]⟩
private def mbar : Addr := ⟨.barrier cta, "mbars", 0⟩
private def consumer : Agent := .thread cta 0 5
private def producer : Agent := .group cta 1

-- Q1: the premise `w < warps` is needed; at `w = warps` the two objects coincide.
example : blockPhaseId [3] 8 = warpPhaseId [3] 8 := rfl
example : blockPhaseId [3] 8 = 12 := rfl

-- The consumer's wait of the pinned example at ko = 2 (parity `(2 // 2) % 2 = 1`) stands for
-- phase 1, the second phase: two phases of 128 arrivals plus two fp16 tiles of 128 × 64
-- (2 · 16384 bytes) each.
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierWaitParity (.ident `m) (.ident `p))
      { issuer := consumer, barrier := mbar, parity := 1, phases := 2, weight := 128 + 32768 } =
    some (.events [.wait (.word mbar) .ge 65792 (.atomic .cta .acquire)]) :=
  mbarrierWaitParity_eq r _ _ _ rfl rfl (by decide) rfl

-- The producer's first wait (parity 1) stands for no completed phase and returns at once.
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierWaitParity (.ident `m) (.ident `p))
      { issuer := consumer, barrier := mbar, parity := 1, weight := 256 } =
    some (.events [.wait (.word mbar) .ge 0 (.atomic .cta .acquire)]) :=
  mbarrierWaitParity_eq r _ _ _ rfl rfl (by decide) rfl

-- Refused: a parity that is not the phase's, a barrier of another CTA, a thread-issued load.
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierWaitParity (.ident `m) (.ident `p))
      { issuer := consumer, barrier := mbar, parity := 0, phases := 2 } = none :=
  mbarrierWaitParity_parity r _ _ _ (by decide)
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierArrive (.ident `m))
      { issuer := .thread ⟨0, [1]⟩ 0 0, barrier := mbar } = none := by
  simp [underReading, mbar, cta]
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.tmaCopy (.ident `a) (.ident `s) (.ident `m))
      { issuer := consumer, barrier := mbar, src := [⟨.global 0, "A", 0⟩],
        dst := [⟨.shared cta, "A_shared", 0⟩], bytes := 2 } = none := by
  simp [underReading, consumer]
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r .blockBarrier { issuer := consumer, barrier := mbar } = none := rfl

example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.tmaCopy (.ident `a) (.ident `s) (.ident `m))
      { issuer := producer, barrier := mbar, src := [⟨.global 0, "A", 0⟩],
        dst := [⟨.shared cta, "A_shared", 0⟩], bytes := 2 } =
    some (.transfer ⟨producer, ⟨[⟨.global 0, "A", 0⟩], [⟨.shared cta, "A_shared", 0⟩], Bool.true,
      some ⟨.word mbar, .add, 2, .atomic .cta .release⟩⟩, Bool.false⟩) :=
  tmaCopy_eq r _ _ _ _ rfl rfl rfl (by decide) (by decide)

-- The block barrier of a 256-thread block (8 warps) with no named barrier, second call.
example : blockBarrier
      { issuer := consumer, barrier := mbar, epoch := 2, threads := 256, warps := 8 } =
    some (.barrier (.bump ⟨.phase cta 9, .add, 1, .atomic .cta .release⟩)
      (.wait (.phase cta 9) .ge 512 (.atomic .cta .acquire)) Bool.false) := rfl
example : blockBarrier { issuer := consumer, barrier := mbar, threads := 256, warps := 7 } =
    none := rfl

-- `T.ws`: the two documented roles; any other role stays refused.
example : wsRole 0 127 = some Bool.true ∧ wsRole 0 128 = some Bool.false ∧
    wsRole 1 128 = some Bool.true ∧ wsRole 1 256 = some Bool.false := by decide
example : wsRole 2 300 = none := rfl

-- An unmapped primitive stays refused: no synchronization reading for these calls.
example : syncSignature? `T.mbarrier_arrive_expect_tx = none := rfl
example : syncSignature? `T.sync_warp = none := rfl
example : ((Statement.invoke `T.mbarrier_arrive_expect_tx
    [.pos (.ident `m), .pos (.integer 8)]).syncOp).toOption = none := rfl

end Checks

end Primitive
end VeriTile.Dist

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangSync.mbarrierWaitParity_eq:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangSync.mbarrierWaitParity_eq

#axiomsClean VeriTile.Dist.Primitive.blockPhaseId_ne_cta
#axiomsClean VeriTile.Dist.Primitive.blockPhaseId_ne_named
#axiomsClean VeriTile.Dist.Primitive.blockPhaseId_ne_warpPhaseId
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.mbarrierWaitParity_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.mbarrierWaitParity_parity
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.tmaCopy_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.blockBarrier_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.wsRole_eq
