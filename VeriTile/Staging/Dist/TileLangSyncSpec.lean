import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.TileLang.DSL.Sync

/-! UNSIGNED (#1362). A3.7 step 2 of #89 (owner decision of 2026-12-09: Q1 (a), Q2 (a);
sign-package decisions of 2026-12-10: 1 (a), 2 (a), 3 (a), 4 (b), 5 (a), and #1298 Q1 (b)):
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
- `T.sync_threads(id, count)` and `T.named_barrier_arrive(id, count)` have no reading: no base
  TileLang kernel in scope calls a named barrier (the owner's rule of 2026-11-12 and decision
  1 (a) of 2026-12-10; deferred to #1557).
- `T.mbarrier_arrive`, `T.mbarrier_expect_tx`, `T.mbarrier_wait_parity` and the load form
  of `T.tma_copy(…, barrier=)` act on the mbarrier as a counter word (A19). A parity
  operand other than 0 or 1 has no reading (#1298 Q1 (b)).
- `T.ws(role)` has no event; it selects the threads of a role (documented, roles 0 and 1).

The evaluation of operands, the launch facts (`phases`, `weight`, `named`, `warps`) and the
admission of a program stay with their layers, as for `Row.instantiate`. -/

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

/-- UNSIGNED (#1362). PrimitiveSources.md §5.10 `sync_threads` without operands, read by D8
(documented). Every thread of the block takes part; the phase object is `blockPhaseId`. -/
def blockBarrier (x : Args) : Option Instance := do
  let .thread c _ _ := x.issuer | none
  guard (0 < x.epoch ∧ 0 < x.threads ∧ x.warps = (x.threads + 31) / 32)
  let counter := Counter.phase c (blockPhaseId x.named x.warps)
  return .barrier (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
    (.wait counter .ge (x.epoch * x.threads) (.atomic .cta .acquire)) Bool.false

/-- UNSIGNED (#1362). PrimitiveSources.md §5.10 rows read by A19. The block barrier is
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

/-- UNSIGNED (#1362). PrimitiveSources.md §5.10 `ws`, documented by the docstring's two
examples only: whether the thread with `tx = tid` of a one-dimensional block runs the body of
`T.ws(role)`. Every other role, also `-1` and several operands, has no reading (`none`). -/
def wsRole (role tid : Nat) : Option Bool :=
  if role < 2 then some (decide (128 * role ≤ tid ∧ tid < 128 * (role + 1))) else none

/-- UNSIGNED (#1362). A19: a wait stands for the phase whose parity it names, and
returns once that many phases of `weight` each have completed on the mbarrier word. -/
theorem mbarrierWaitParity_eq (r : Assumption.tilelang_barrier_phase_reading) (b p : TileLang.Value)
    (x : Args) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (hs : x.barrier.space = .barrier c) (hw : 0 < x.weight) (hp : x.parity = (x.phases + 1) % 2) :
    underReading r (.mbarrierWaitParity b p) x =
      some (.events [.wait (.word x.barrier) .ge (x.phases * x.weight) (.atomic .cta .acquire)]) := by
  simp [underReading, hi, hs, hw, hp]

/-- UNSIGNED (#1362). A wait whose parity is not that of the phase it stands for has no reading;
so has every parity operand other than 0 or 1 (#1298 Q1 (b)). -/
theorem mbarrierWaitParity_parity (r : Assumption.tilelang_barrier_phase_reading)
    (b p : TileLang.Value) (x : Args) (hp : x.parity ≠ (x.phases + 1) % 2) :
    underReading r (.mbarrierWaitParity b p) x = none := by
  simp only [underReading]
  split <;> simp [hp]

/-- UNSIGNED (#1362). A19: a `tma_copy` load is one transfer of the role whose completion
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

namespace TileLangSync.Witness

/-! Named witnesses, one or more per UNSIGNED statement, each going through its statement;
the rows for `FrozenWitnesses.tsv` are listed in the sign package of #1362. Root 9 is
`example_warp_specialize_gemm_barrierpipe_stage2.py` at TileLang 35850c06: 256 threads
(8 warps), no named barrier, `mbars = T.alloc_barrier([128, 128] * 2)`, fp16 tiles of
128 × 64 (A) and 64 × 128 (B). -/

open VeriTile.TileLang (Value)

/-- A CTA of root 9. -/
def cta : Cta := ⟨0, [0]⟩
/-- `mbars[0]`, the full barrier of stage 0: 128 arrivals and both tiles per phase. -/
def fullBar : Addr := ⟨.barrier cta, "mbars", 0⟩
/-- `mbars[2]`, the empty barrier of stage 0: 128 arrivals per phase. -/
def emptyBar : Addr := ⟨.barrier cta, "mbars", 2⟩
/-- A consumer thread (`T.ws(0)`). -/
def consumer : Agent := .thread cta 0 5
/-- A producer thread (`T.ws(1)`). -/
def producer : Agent := .thread cta 1 130
/-- The producer role `T.ws(1)` as the issuer of a load. -/
def producerRole : Agent := .group cta 1
/-- The source operand `mbars[ko % num_stages]`. -/
def slotBar : Value := .index `mbars [.atIndex (.binary .mod (.ident `ko) (.ident `num_stages))]
/-- The source operand `(ko // num_stages) % num_stages`. -/
def slotParity : Value :=
  .binary .mod (.binary .floorDiv (.ident `ko) (.ident `num_stages)) (.ident `num_stages)

/-- Witness of `blockPhaseId_ne_cta`: root 9's block barrier object (no named barrier,
8 warps) is not 0. -/
theorem blockPhaseId_ne_cta_root9 : blockPhaseId [] 8 ≠ 0 := blockPhaseId_ne_cta [] 8

/-- Witness of `blockPhaseId_ne_named`: with named barriers 3 and 7, the block barrier is
not barrier 7. -/
theorem blockPhaseId_ne_named_37 : blockPhaseId [3, 7] 8 ≠ 7 :=
  blockPhaseId_ne_named (by decide) 8

/-- Witness of `blockPhaseId_ne_warpPhaseId`: root 9's block barrier is not the barrier of
its last warp, warp 7. -/
theorem blockPhaseId_ne_lastWarp_root9 : blockPhaseId [] 8 ≠ warpPhaseId [] 7 :=
  blockPhaseId_ne_warpPhaseId [] (by decide)

/-- Witness of `blockBarrier_eq`: the second `T.sync_threads()` of a root-9 thread is a CTA
round on phase object 9 that returns at 512 arrivals. -/
theorem blockBarrier_root9 :
    blockBarrier
        { issuer := consumer, barrier := fullBar, epoch := 2, threads := 256, warps := 8 } =
    some (.barrier (.bump ⟨.phase cta 9, .add, 1, .atomic .cta .release⟩)
      (.wait (.phase cta 9) .ge 512 (.atomic .cta .acquire)) Bool.false) :=
  blockBarrier_eq _ rfl (by decide) (by decide) rfl

/-- Witness of `wsRole_eq`: thread `tx = 200` runs the body of `T.ws(1)`. -/
theorem wsRole_root9 : wsRole 1 200 = some Bool.true :=
  (wsRole_eq 200 (by decide)).trans (by decide)

/-- Witness of `mbarrierWaitParity_eq`: the consumer's wait `R9:43` at `ko = 2` (parity
`(2 // 2) % 2 = 1`) stands for phase 1 of `mbars[0]`, so for two completed phases of
128 arrivals and 2 · 16384 bytes each. -/
theorem consumerWait_root9 (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierWaitParity slotBar slotParity)
      { issuer := consumer, barrier := fullBar, parity := 1, phases := 2,
        weight := 128 + 32768 } =
    some (.events [.wait (.word fullBar) .ge 65792 (.atomic .cta .acquire)]) :=
  mbarrierWaitParity_eq r _ _ _ rfl rfl (by decide) rfl

/-- Witness of `mbarrierWaitParity_eq`: the producer's first wait `R9:30` (`ko = 0`, parity
`0 ^ 1 = 1`) on `mbars[2]` stands for no completed phase and returns at once. -/
theorem producerFirstWait_root9 (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierWaitParity slotBar slotParity)
      { issuer := producer, barrier := emptyBar, parity := 1, phases := 0, weight := 128 } =
    some (.events [.wait (.word emptyBar) .ge 0 (.atomic .cta .acquire)]) :=
  mbarrierWaitParity_eq r _ _ _ rfl rfl (by decide) rfl

/-- Witness of `mbarrierWaitParity_parity`: a parity-0 wait cannot stand for phase 1. -/
theorem wrongParity_root9 (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierWaitParity slotBar slotParity)
      { issuer := consumer, barrier := fullBar, parity := 0, phases := 2,
        weight := 128 + 32768 } = none :=
  mbarrierWaitParity_parity r _ _ _ (by decide)

/-- Witness of `tmaCopy_eq`: the producer role's load of the A tile (`R9:31–35`, 16384 bytes)
into stage 0 completes by adding 16384 to `mbars[0]`. -/
theorem producerLoad_root9 (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.tmaCopy (.ident `A) (.ident `A_shared) slotBar)
      { issuer := producerRole, barrier := fullBar, src := [⟨.global 0, "A", 0⟩],
        dst := [⟨.shared cta, "A_shared", 0⟩], bytes := 16384 } =
    some (.transfer ⟨producerRole, ⟨[⟨.global 0, "A", 0⟩], [⟨.shared cta, "A_shared", 0⟩],
      Bool.true, some ⟨.word fullBar, .add, 16384, .atomic .cta .release⟩⟩, Bool.false⟩) :=
  tmaCopy_eq r _ _ _ _ rfl rfl rfl (by decide) (by decide)

end TileLangSync.Witness

/-! ## Refusals and the Q1 premise -/

section Checks
open TileLangSync TileLangSync.Witness VeriTile.TileLang

-- Q1: the premise `w < warps` is needed; at `w = warps` the two objects coincide.
example : blockPhaseId [3] 8 = warpPhaseId [3] 8 := rfl
example : blockPhaseId [3] 8 = 12 := rfl

-- Refused: a barrier of another CTA, a thread-issued load, the block barrier under A19.
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.mbarrierArrive slotBar)
      { issuer := .thread ⟨0, [1]⟩ 0 0, barrier := fullBar } = none := by
  simp [underReading, fullBar, cta]
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r (.tmaCopy (.ident `A) (.ident `A_shared) slotBar)
      { issuer := producer, barrier := fullBar, src := [⟨.global 0, "A", 0⟩],
        dst := [⟨.shared cta, "A_shared", 0⟩], bytes := 2 } = none := by
  simp [underReading, producer]
example (r : Assumption.tilelang_barrier_phase_reading) :
    underReading r .blockBarrier { issuer := consumer, barrier := fullBar } = none := rfl

-- Refused (owner decision 1 (a) of 2026-12-10): both named-barrier calls for every argument
-- record, and a parity operand of 2 (#1298 Q1 (b)).
example (r : Assumption.tilelang_barrier_phase_reading) (x : TileLangSync.Args) :
    underReading r (.namedBarrier (.integer 1) (.integer 128)) x = none := rfl
example (r : Assumption.tilelang_barrier_phase_reading) (x : TileLangSync.Args) :
    underReading r (.namedArrive (.integer 1) (.integer 128)) x = none := rfl
example (r : Assumption.tilelang_barrier_phase_reading) (n : Nat) :
    underReading r (.mbarrierWaitParity slotBar slotParity)
      { issuer := consumer, barrier := fullBar, parity := 2, phases := n,
        weight := 128 + 32768 } = none :=
  mbarrierWaitParity_parity r _ _ _ (show (2 : Nat) ≠ (n + 1) % 2 by omega)

-- A warp count that is not `⌈threads / 32⌉` is refused.
example : blockBarrier { issuer := consumer, barrier := fullBar, threads := 256, warps := 7 } =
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
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.blockPhaseId_ne_cta_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.blockPhaseId_ne_named_37
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.blockPhaseId_ne_lastWarp_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.blockBarrier_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.wsRole_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.consumerWait_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.producerFirstWait_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.wrongParity_root9
#axiomsClean VeriTile.Dist.Primitive.TileLangSync.Witness.producerLoad_root9
