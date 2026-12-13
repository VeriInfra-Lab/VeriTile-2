import VeriTile.Dist.Event.TileLangSync
import VeriTile.Meta.StatementAudit

/-! Witnesses, refusals and the trust report of the signed TileLang synchronization reading
(#1362; `VeriTile/Dist/Event/TileLangSync.lean`, PrimitiveSources.md §5.10 and §7 A19). -/

namespace VeriTile.Dist.Primitive

namespace TileLangSync.Witness

/-! Named witnesses, one or more per signed statement, each going through its statement;
the rows of `FrozenWitnesses.tsv` (#1362). Root 9 is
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

end VeriTile.Dist.Primitive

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
