-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py:5-50
-- Licence: MIT
-- Changes: transcribed to Lean (census root 9, as in tests/lean/TileLangSync.lean)
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.MbarrierRing
import VeriTile.Dist.Roster
import VeriTile.TileLang.DSL.Syntax

/-! #1298: Per-kernel S2 link from the #253 warp-specialised mbarrier GEMM
(census root 9: `example_warp_specialize_gemm_barrierpipe_stage2.py`) through the
signed S2 TileLang synchronization reading (`VeriTile.Dist.Primitive.TileLangSync.underReading`,
#1362/#1475, A19 `Assumption.tilelang_barrier_phase_reading`) to:

1. An executable S4 `Launch` (`ringLaunch cfg r`) whose every synchronization
   emission and TMA transfer is literally produced by `TileLangSync.underReading r`
   from the 6 `SyncOp`s of `root9Program.syncSteps`.
2. A step-by-step simulation (`ringLaunch_simulates_mbarrierRing`) from reachable
   S4 configurations to `MbarrierRing.Reachable` states of
   `MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.iters .lowBit`,
   inheriting `NoPrematureRead` and `NoPrematureOverwrite` (`MbarrierRing.barrierPipe_safe`).
3. Full S4.9 judgments without C3: `SoundLaunch`, `DRF` (via S4.9 `SyncEdge.hb_of_readsFrom`
   on CTA-atomic barriers, transfer init→deliver edges, and program order; zero direct
   `CountingEdge`s), `no_fault`, `Safe`,
   `CanCompleteFromEveryPrefix`, and `Completes` for all `stages > 0`, `iters`,
   `arriveCount > 0`, `bytesA > 0`, and `bytesB > 0`.
4. Per-kernel negative controls at S2 and S4:
   - `wrongParity_underReading_none`: flipped consumer parity refused by A19 (`= none`).
   - `upstream_stages_ge3_underReading_none`: upstream `(ko // ns) % ns` at
     `ko = 2 * ns` (`ns ≥ 3`, parity `2`) refused by A19 (`= none`, #1298 Q1 (b)).
   - `noEmptyWaitLaunch_dataRace` / `noEmptyWaitLaunch_not_drf` /
     `noEmptyWaitLaunch_not_safe`: dropping the producer's empty-barrier wait
     produces a concrete S4 `DataRace` on `stages = 2, iters = 3` where producer
     iteration 2 overwrites slot 0 concurrently with consumer iteration 0 reading it.

## Scope & Limits (all statements unsigned; rests on signed A19 #1362/#1475)
- **Single-CTA `ko` loop only:** `ringLaunch cfg r` models one threadblock (`cta`) running
  the `ko` barrier-pipe loop; `T.clear` before the loop, `T.copy` after the loop, and
  multi-CTA grid launches are not modelled.
- **Footprint-only `gemmSegment`:** `gemmSegment` models `T.gemm`'s memory footprint
  (reads `aSlot s`, `bSlot s`, `cCell k`; writes `cCell k`; `run := some`) and proves
  synchronization/DRF/liveness, not FP16/FP32 matrix-multiply value equality (`ImplementsAll`).
- **Per-kernel S2 construction:** `root9Program` is quoted verbatim from the pinned source
  and `root9Program_syncSteps` extracts its exact 6 `SyncOp`s; `ringLaunch` applies signed
  `TileLangSync.underReading r` to those 6 `SyncOp`s using `RingConfig`'s per-iteration
  `TileLangSync.Args` (there is no automatic whole-kernel TileLang-to-S4 compiler pass).
  For `stages = 2`, `root9_parity_args` proves that the parity operands `ringLaunch` passes to
  signed `TileLangSync.underReading` (`consFullWaitArgs`, `prodEmptyWaitArgs`) equal root 9's
  pinned operands `ko / 2 % 2` and `(ko / 2 % 2) ^^^ 1`; for `stages ≥ 3`, `ringLaunch` uses
  `% 2` parity per #1298 Q1 (b). -/

namespace VeriTile.Dist.MbarrierRingS2

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRing (uses uses_slot uses_succ uses_mono slot_add_div xor_one_mod_two)
open VeriTile.Triton (MemCell)
open VeriTile.TileLang (Program SyncOp Value)

/-! ## 1. Census Root 9 (`example_warp_specialize_gemm_barrierpipe_stage2.py`) -/

/-- Census root 9: `example_warp_specialize_gemm_barrierpipe_stage2.py:5-50`
(`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`, MIT), identical to
`tests/lean/TileLangSync.lean`. -/
def root9Program : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    num_stages = 2;
    mbarrier_list = [128, 128] * num_stages;
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by): {
      A_shared = T.alloc_shared((num_stages, block_M, block_K), dtype);
      B_shared = T.alloc_shared((num_stages, block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      mbars = T.alloc_barrier(mbarrier_list);
      with T.ws(0): {
        T.clear(C_local)
      };
      for ko in range(T.ceildiv(K, block_K)): {
        with T.ws(1): {
          T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages + num_stages], parity=ko // num_stages % num_stages ^ 1);
          T.tma_copy(A[by * block_M:(by + 1) * block_M, ko * block_K:(ko + 1) * block_K], A_shared[ko % num_stages, :, :], barrier=mbars[ko % num_stages]);
          T.tma_copy(B[ko * block_K:(ko + 1) * block_K, bx * block_N:(bx + 1) * block_N], B_shared[ko % num_stages, :, :], barrier=mbars[ko % num_stages]);
          T.mbarrier_arrive(mbarrier=mbars[ko % num_stages])
        };
        with T.ws(0): {
          T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages], parity=ko // num_stages % num_stages);
          T.gemm(A_shared[ko % num_stages, :, :], B_shared[ko % num_stages, :, :], C_local);
          T.mbarrier_arrive(mbarrier=mbars[ko % num_stages + num_stages])
        }
      };
      with T.ws(0): {
        T.copy(C_local, C[by * block_M, bx * block_N])
      }
    };
    return C
  }
}

/-- Source value `ko % num_stages`. -/
def srcSlot : Value := .binary .mod (.ident `ko) (.ident `num_stages)

/-- Source value `mbars[v]`. -/
def srcMbar (v : Value) : Value := .index `mbars [.atIndex v]

/-- Source value `(ko // num_stages) % num_stages`. -/
def srcParity : Value :=
  .binary .mod (.binary .floorDiv (.ident `ko) (.ident `num_stages)) (.ident `num_stages)

/-- SyncOp 0 of root 9 (`T.ws(1)`): producer empty-barrier wait. -/
def opProducerEmptyWait : SyncOp :=
  .mbarrierWaitParity (srcMbar (.binary .add srcSlot (.ident `num_stages)))
    (.binary .xor srcParity (.integer 1))

/-- SyncOp 1 of root 9 (`T.ws(1)`): producer TMA load of A tile. -/
def opProducerTmaA : SyncOp :=
  .tmaCopy
    (.index `A [
      .slice (some (.binary .mul (.ident `by) (.ident `block_M)))
        (some (.binary .mul (.binary .add (.ident `by) (.integer 1)) (.ident `block_M))),
      .slice (some (.binary .mul (.ident `ko) (.ident `block_K)))
        (some (.binary .mul (.binary .add (.ident `ko) (.integer 1)) (.ident `block_K)))])
    (.index `A_shared [.atIndex srcSlot, .slice none none, .slice none none])
    (srcMbar srcSlot)

/-- SyncOp 2 of root 9 (`T.ws(1)`): producer TMA load of B tile. -/
def opProducerTmaB : SyncOp :=
  .tmaCopy
    (.index `B [
      .slice (some (.binary .mul (.ident `ko) (.ident `block_K)))
        (some (.binary .mul (.binary .add (.ident `ko) (.integer 1)) (.ident `block_K))),
      .slice (some (.binary .mul (.ident `bx) (.ident `block_N)))
        (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.ident `block_N)))])
    (.index `B_shared [.atIndex srcSlot, .slice none none, .slice none none])
    (srcMbar srcSlot)

/-- SyncOp 3 of root 9 (`T.ws(1)`): producer full-barrier arrive. -/
def opProducerFullArrive : SyncOp :=
  .mbarrierArrive (srcMbar srcSlot)

/-- SyncOp 4 of root 9 (`T.ws(0)`): consumer full-barrier wait. -/
def opConsumerFullWait : SyncOp :=
  .mbarrierWaitParity (srcMbar srcSlot) srcParity

/-- SyncOp 5 of root 9 (`T.ws(0)`): consumer empty-barrier arrive. -/
def opConsumerEmptyArrive : SyncOp :=
  .mbarrierArrive (srcMbar (.binary .add srcSlot (.ident `num_stages)))

/-- Census root 9 is accepted by the TileLang front end. -/
theorem root9Program_accepted : root9Program.accepted = Bool.true := by decide +kernel

/-- `root9Program.syncSteps` yields the exact 6 synchronization operations in source order
with their enclosing `T.ws(1)` / `T.ws(0)` role annotations. -/
theorem root9Program_syncSteps :
    root9Program.syncSteps = .ok [
      (some (.integer 1), opProducerEmptyWait),
      (some (.integer 1), opProducerTmaA),
      (some (.integer 1), opProducerTmaB),
      (some (.integer 1), opProducerFullArrive),
      (some (.integer 0), opConsumerFullWait),
      (some (.integer 0), opConsumerEmptyArrive)
    ] := by
  unfold Program.syncSteps
  rw [root9Program_accepted]
  have hm : root9Program.mode = .tileLang := rfl
  rw [hm]
  simp only [show (VeriTile.TileLang.Mode.tileLang == .tileLang && Bool.true) = Bool.true from rfl,
    ↓reduceIte, bind, Except.bind, pure, Except.pure, root9Program, List.flatMap, List.map,
    List.flatten, List.append, List.attach, List.attachWith, List.pmap,
    VeriTile.TileLang.Statement.syncSteps]
  rfl

/-- Root 9's `T.ws(1)` selects producer threads `128 ≤ tid < 256`. -/
theorem root9_wsRole_producer (k : Fin 128) :
    TileLangSync.wsRole 1 (128 + k.val) = some Bool.true := by
  rw [TileLangSync.wsRole_eq _ (by decide)]
  congr 1; simp; omega

/-- Root 9's `T.ws(0)` selects consumer threads `0 ≤ tid < 128`. -/
theorem root9_wsRole_consumer (k : Fin 128) :
    TileLangSync.wsRole 0 k.val = some Bool.true := by
  rw [TileLangSync.wsRole_eq _ (by decide)]
  congr 1; simp

/-! ## 2. Ring GEMM Configuration & Disjoint Layout -/

/-- Parameterized warp-specialised mbarrier ring GEMM configuration. -/
structure RingConfig where
  stages : Nat
  stages_pos : 0 < stages
  iters : Nat
  cta : Cta
  gridRank : Rank → Nat
  cta_pid_len : cta.pid.length = gridRank cta.rank
  bytesA : Nat
  bytesA_pos : 0 < bytesA
  bytesB : Nat
  bytesB_pos : 0 < bytesB
  arriveCount : Nat
  arriveCount_pos : 0 < arriveCount
  prodTid : Fin arriveCount → Nat
  prodTid_inj : Function.Injective prodTid
  consTid : Fin arriveCount → Nat
  consTid_inj : Function.Injective consTid
  cells : CellWrites

namespace RingConfig

variable (cfg : RingConfig)

/-- Slot `ko % stages` for iteration `ko`. -/
def slot (ko : Nat) : Fin cfg.stages := ⟨ko % cfg.stages, Nat.mod_lt _ cfg.stages_pos⟩

/-- Total counter weight of one full barrier phase: `arriveCount + bytesA + bytesB`. -/
def fullWeight : Nat := cfg.arriveCount + cfg.bytesA + cfg.bytesB

/-- Total counter weight of one empty barrier phase: `arriveCount`. -/
def emptyWeight : Nat := cfg.arriveCount

theorem fullWeight_pos : 0 < cfg.fullWeight := by
  unfold fullWeight; have := cfg.arriveCount_pos; omega

theorem emptyWeight_pos : 0 < cfg.emptyWeight := cfg.arriveCount_pos

/-- Producer role leader agent (`T.ws(1)`), issuer of TMA loads (E-TL4). -/
def prodLeader : Agent := .group cfg.cta 1

/-- Producer thread `k` (`T.ws(1)`). -/
def prodThread (k : Fin cfg.arriveCount) : Agent := .thread cfg.cta 1 (cfg.prodTid k)

/-- Program agent running producer slot `k`: `prodLeader` for `k = 0`, `prodThread k` for `k > 0`. -/
def prodProg (k : Fin cfg.arriveCount) : Agent :=
  if k.val = 0 then cfg.prodLeader else cfg.prodThread k

/-- Consumer thread `k` (`T.ws(0)`). -/
def consThread (k : Fin cfg.arriveCount) : Agent := .thread cfg.cta 0 (cfg.consTid k)

/-- Leader index `0 : Fin cfg.arriveCount`. -/
def leaderIdx : Fin cfg.arriveCount := ⟨0, cfg.arriveCount_pos⟩

@[simp] theorem prodProg_leader : cfg.prodProg cfg.leaderIdx = cfg.prodLeader := rfl

theorem prodThread_within_prodProg (k : Fin cfg.arriveCount) :
    (cfg.prodThread k).within (cfg.prodProg k) := by
  unfold prodProg prodLeader prodThread
  split_ifs <;> simp [Agent.within]

theorem prodLeader_within_prodLeader : cfg.prodLeader.within cfg.prodLeader := by
  simp [prodLeader, Agent.within]

theorem consThread_within_consThread (k : Fin cfg.arriveCount) :
    (cfg.consThread k).within (cfg.consThread k) := by
  simp [consThread, Agent.within]

theorem prodProg_injective : Function.Injective cfg.prodProg := by
  intro k₁ k₂ h
  unfold prodProg prodLeader prodThread at h
  by_cases h1 : k₁.val = 0 <;> by_cases h2 : k₂.val = 0 <;> simp [h1, h2] at h
  · exact Fin.ext (by omega)
  · exact cfg.prodTid_inj h

theorem consThread_injective : Function.Injective cfg.consThread := by
  intro k₁ k₂ h
  unfold consThread at h
  have ht : cfg.consTid k₁ = cfg.consTid k₂ := by
    simpa using h
  exact cfg.consTid_inj ht

theorem prodProg_ne_consThread (k₁ k₂ : Fin cfg.arriveCount) :
    cfg.prodProg k₁ ≠ cfg.consThread k₂ := by
  unfold prodProg prodLeader prodThread consThread
  split_ifs <;> intro h <;> cases h

theorem prodThread_ne_consThread (k₁ k₂ : Fin cfg.arriveCount) :
    cfg.prodThread k₁ ≠ cfg.consThread k₂ := by
  intro h; cases h

/-- Global source cell for A tile at iteration `ko`. -/
def srcA (ko : Nat) : Addr := ⟨.global cfg.cta.rank, "A", ko⟩

/-- Global source cell for B tile at iteration `ko`. -/
def srcB (ko : Nat) : Addr := ⟨.global cfg.cta.rank, "B", ko⟩

/-- Shared-memory A tile slot `s`. -/
def aSlot (s : Fin cfg.stages) : Addr := ⟨.shared cfg.cta, "A_shared", s.val⟩

/-- Shared-memory B tile slot `s`. -/
def bSlot (s : Fin cfg.stages) : Addr := ⟨.shared cfg.cta, "B_shared", s.val⟩

/-- Consumer thread `k`'s fragment accumulator cell (`C_local`). -/
def cCell (k : Fin cfg.arriveCount) : Addr := ⟨.fragment cfg.cta, "C_local", k.val⟩

/-- Full mbarrier word `mbars[s]` for slot `s`. -/
def fullBar (s : Fin cfg.stages) : Addr := ⟨.barrier cfg.cta, "mbars", s.val⟩

/-- Empty mbarrier word `mbars[s + stages]` for slot `s`. -/
def emptyBar (s : Fin cfg.stages) : Addr := ⟨.barrier cfg.cta, "mbars", s.val + cfg.stages⟩

theorem aSlot_injective : Function.Injective cfg.aSlot := by
  intro s₁ s₂ h; injection h with _ _ ho; exact Fin.ext ho

theorem bSlot_injective : Function.Injective cfg.bSlot := by
  intro s₁ s₂ h; injection h with _ _ ho; exact Fin.ext ho

theorem cCell_injective : Function.Injective cfg.cCell := by
  intro k₁ k₂ h; injection h with _ _ ho; exact Fin.ext ho

theorem fullBar_injective : Function.Injective cfg.fullBar := by
  intro s₁ s₂ h; injection h with _ _ ho; exact Fin.ext ho

theorem emptyBar_injective : Function.Injective cfg.emptyBar := by
  intro s₁ s₂ h; injection h with _ _ ho; exact Fin.ext (by omega)

theorem fullBar_ne_emptyBar (s₁ s₂ : Fin cfg.stages) :
    cfg.fullBar s₁ ≠ cfg.emptyBar s₂ := by
  intro h; injection h with _ _ ho; have := s₁.isLt; omega

theorem aSlot_ne_bSlot (s₁ s₂ : Fin cfg.stages) :
    cfg.aSlot s₁ ≠ cfg.bSlot s₂ := by
  intro h; have hr := congrArg Addr.region h; simp [aSlot, bSlot] at hr

theorem aSlot_ne_fullBar (s₁ s₂ : Fin cfg.stages) : cfg.aSlot s₁ ≠ cfg.fullBar s₂ := by
  intro h; cases h

theorem bSlot_ne_fullBar (s₁ s₂ : Fin cfg.stages) : cfg.bSlot s₁ ≠ cfg.fullBar s₂ := by
  intro h; cases h

theorem aSlot_ne_emptyBar (s₁ s₂ : Fin cfg.stages) : cfg.aSlot s₁ ≠ cfg.emptyBar s₂ := by
  intro h; cases h

theorem bSlot_ne_emptyBar (s₁ s₂ : Fin cfg.stages) : cfg.bSlot s₁ ≠ cfg.emptyBar s₂ := by
  intro h; cases h

theorem cCell_ne_aSlot (k : Fin cfg.arriveCount) (s : Fin cfg.stages) : cfg.cCell k ≠ cfg.aSlot s := by
  intro h; cases h

theorem cCell_ne_bSlot (k : Fin cfg.arriveCount) (s : Fin cfg.stages) : cfg.cCell k ≠ cfg.bSlot s := by
  intro h; cases h

theorem cCell_ne_fullBar (k : Fin cfg.arriveCount) (s : Fin cfg.stages) : cfg.cCell k ≠ cfg.fullBar s := by
  intro h; cases h

theorem cCell_ne_emptyBar (k : Fin cfg.arriveCount) (s : Fin cfg.stages) : cfg.cCell k ≠ cfg.emptyBar s := by
  intro h; cases h

/-- Computable lookup of a producer index from an agent. -/
def findProd (a : Agent) : Option (Fin cfg.arriveCount) :=
  (List.finRange cfg.arriveCount).find? (fun k => decide (cfg.prodProg k = a))

/-- Computable lookup of a consumer index from an agent. -/
def findCons (a : Agent) : Option (Fin cfg.arriveCount) :=
  (List.finRange cfg.arriveCount).find? (fun k => decide (cfg.consThread k = a))

theorem findProd_eq_some_iff {a : Agent} {k : Fin cfg.arriveCount} :
    cfg.findProd a = some k ↔ a = cfg.prodProg k := by
  constructor
  · intro h
    unfold findProd at h
    have hsat := List.find?_some h
    exact (of_decide_eq_true hsat).symm
  · rintro rfl
    unfold findProd
    cases hf : (List.finRange cfg.arriveCount).find? (fun k' => decide (cfg.prodProg k' = cfg.prodProg k)) with
    | none =>
      have hnone := List.find?_eq_none.mp hf k (List.mem_finRange k)
      simp at hnone
    | some k' =>
      have hsat := List.find?_some hf
      exact congrArg some (cfg.prodProg_injective (of_decide_eq_true hsat))

theorem findCons_eq_some_iff {a : Agent} {k : Fin cfg.arriveCount} :
    cfg.findCons a = some k ↔ a = cfg.consThread k := by
  constructor
  · intro h
    unfold findCons at h
    have hsat := List.find?_some h
    exact (of_decide_eq_true hsat).symm
  · rintro rfl
    unfold findCons
    cases hf : (List.finRange cfg.arriveCount).find? (fun k' => decide (cfg.consThread k' = cfg.consThread k)) with
    | none =>
      have hnone := List.find?_eq_none.mp hf k (List.mem_finRange k)
      simp at hnone
    | some k' =>
      have hsat := List.find?_some hf
      exact congrArg some (cfg.consThread_injective (of_decide_eq_true hsat))

@[simp] theorem findProd_prodProg (k : Fin cfg.arriveCount) :
    cfg.findProd (cfg.prodProg k) = some k := cfg.findProd_eq_some_iff.mpr rfl

@[simp] theorem findCons_consThread (k : Fin cfg.arriveCount) :
    cfg.findCons (cfg.consThread k) = some k := cfg.findCons_eq_some_iff.mpr rfl

@[simp] theorem findProd_consThread (k : Fin cfg.arriveCount) :
    cfg.findProd (cfg.consThread k) = none := by
  cases h : cfg.findProd (cfg.consThread k) with
  | none => rfl
  | some k' => exact absurd (cfg.findProd_eq_some_iff.mp h).symm (cfg.prodProg_ne_consThread k' k)

@[simp] theorem findCons_prodProg (k : Fin cfg.arriveCount) :
    cfg.findCons (cfg.prodProg k) = none := by
  cases h : cfg.findCons (cfg.prodProg k) with
  | none => rfl
  | some k' => exact absurd (cfg.findCons_eq_some_iff.mp h) (cfg.prodProg_ne_consThread k k')

/-! ## 3. Exact Signed S2 Correspondence (`TileLangSync.underReading r`) -/

/-- `TileLangSync.Args` for producer thread `k`'s empty-barrier wait at iteration `ko`. -/
def prodEmptyWaitArgs (k : Fin cfg.arriveCount) (ko : Nat) : TileLangSync.Args where
  issuer := cfg.prodThread k
  barrier := cfg.emptyBar (cfg.slot ko)
  parity := ((ko / cfg.stages) % 2) ^^^ 1
  phases := ko / cfg.stages
  weight := cfg.emptyWeight

/-- `TileLangSync.Args` for producer leader's TMA A load at iteration `ko`. -/
def prodTmaAArgs (ko : Nat) : TileLangSync.Args where
  issuer := cfg.prodLeader
  barrier := cfg.fullBar (cfg.slot ko)
  bytes := cfg.bytesA
  src := [cfg.srcA ko]
  dst := [cfg.aSlot (cfg.slot ko)]

/-- `TileLangSync.Args` for producer leader's TMA B load at iteration `ko`. -/
def prodTmaBArgs (ko : Nat) : TileLangSync.Args where
  issuer := cfg.prodLeader
  barrier := cfg.fullBar (cfg.slot ko)
  bytes := cfg.bytesB
  src := [cfg.srcB ko]
  dst := [cfg.bSlot (cfg.slot ko)]

/-- `TileLangSync.Args` for producer thread `k`'s full-barrier arrive at iteration `ko`. -/
def prodFullArriveArgs (k : Fin cfg.arriveCount) (ko : Nat) : TileLangSync.Args where
  issuer := cfg.prodThread k
  barrier := cfg.fullBar (cfg.slot ko)

/-- `TileLangSync.Args` for consumer thread `k`'s full-barrier wait at iteration `ko`. -/
def consFullWaitArgs (k : Fin cfg.arriveCount) (ko : Nat) : TileLangSync.Args where
  issuer := cfg.consThread k
  barrier := cfg.fullBar (cfg.slot ko)
  parity := (ko / cfg.stages) % 2
  phases := ko / cfg.stages + 1
  weight := cfg.fullWeight

/-- `TileLangSync.Args` for consumer thread `k`'s empty-barrier arrive at iteration `ko`. -/
def consEmptyArriveArgs (k : Fin cfg.arriveCount) (ko : Nat) : TileLangSync.Args where
  issuer := cfg.consThread k
  barrier := cfg.emptyBar (cfg.slot ko)

/-- Per-kernel parity link at root 9's `num_stages = 2`: the parity operands passed by
`ringLaunch` to signed `TileLangSync.underReading` (`consFullWaitArgs` and `prodEmptyWaitArgs`)
equal root 9's pinned source operands `ko // num_stages % num_stages` and `... ^ 1` at
`num_stages = 2`. -/
theorem root9_parity_args (h : cfg.stages = 2) (k : Fin cfg.arriveCount) (ko : Nat) :
    (cfg.consFullWaitArgs k ko).parity = ko / 2 % 2 ∧
    (cfg.prodEmptyWaitArgs k ko).parity = (ko / 2 % 2) ^^^ 1 := by
  simp [consFullWaitArgs, prodEmptyWaitArgs, h]

/-- Expected S2 event for producer empty wait. -/
def prodEmptyWaitEvent (ko : Nat) : Event :=
  .wait (.word (cfg.emptyBar (cfg.slot ko))) .ge ((ko / cfg.stages) * cfg.emptyWeight)
    (.atomic .cta .acquire)

/-- Expected S2 transfer for producer TMA A load. -/
def tmaATransfer (ko : Nat) : Transfer :=
  ⟨[cfg.srcA ko], [cfg.aSlot (cfg.slot ko)], Bool.true,
    some ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩⟩

/-- Expected S2 transfer for producer TMA B load. -/
def tmaBTransfer (ko : Nat) : Transfer :=
  ⟨[cfg.srcB ko], [cfg.bSlot (cfg.slot ko)], Bool.true,
    some ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩⟩

/-- Expected S2 event for producer full arrive. -/
def prodFullArriveEvent (ko : Nat) : Event :=
  .bump ⟨.word (cfg.fullBar (cfg.slot ko)), .add, 1, .atomic .cta .release⟩

/-- Expected S2 event for consumer full wait. -/
def consFullWaitEvent (ko : Nat) : Event :=
  .wait (.word (cfg.fullBar (cfg.slot ko))) .ge ((ko / cfg.stages + 1) * cfg.fullWeight)
    (.atomic .cta .acquire)

/-- Expected S2 event for consumer empty arrive. -/
def consEmptyArriveEvent (ko : Nat) : Event :=
  .bump ⟨.word (cfg.emptyBar (cfg.slot ko)), .add, 1, .atomic .cta .release⟩

theorem prodEmptyWait_parity_ok (ko : Nat) :
    ((ko / cfg.stages) % 2) ^^^ 1 = (ko / cfg.stages + 1) % 2 := by
  rcases Nat.mod_two_eq_zero_or_one (ko / cfg.stages) with h | h
  · rw [h, (by omega : (ko / cfg.stages + 1) % 2 = 1)]; decide
  · rw [h, (by omega : (ko / cfg.stages + 1) % 2 = 0)]; decide

theorem consFullWait_parity_ok (ko : Nat) :
    (ko / cfg.stages) % 2 = (ko / cfg.stages + 1 + 1) % 2 := by omega

/-- Signed S2 reading of SyncOp 0 (`opProducerEmptyWait`). -/
theorem prodEmptyWait_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs k ko) =
      some (.events [cfg.prodEmptyWaitEvent ko]) :=
  TileLangSync.mbarrierWaitParity_eq r _ _ (cfg.prodEmptyWaitArgs k ko) rfl rfl cfg.emptyWeight_pos
    (cfg.prodEmptyWait_parity_ok ko)

/-- Signed S2 reading of SyncOp 1 (`opProducerTmaA`). -/
theorem prodTmaA_underReading (r : Assumption.tilelang_barrier_phase_reading) (ko : Nat) :
    TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs ko) =
      some (.transfer ⟨cfg.prodLeader, cfg.tmaATransfer ko, Bool.false⟩) :=
  TileLangSync.tmaCopy_eq r _ _ _ (cfg.prodTmaAArgs ko) rfl rfl rfl cfg.bytesA_pos
    (by simp [prodTmaAArgs, aSlot])

/-- Signed S2 reading of SyncOp 2 (`opProducerTmaB`). -/
theorem prodTmaB_underReading (r : Assumption.tilelang_barrier_phase_reading) (ko : Nat) :
    TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs ko) =
      some (.transfer ⟨cfg.prodLeader, cfg.tmaBTransfer ko, Bool.false⟩) :=
  TileLangSync.tmaCopy_eq r _ _ _ (cfg.prodTmaBArgs ko) rfl rfl rfl cfg.bytesB_pos
    (by simp [prodTmaBArgs, bSlot])

/-- Signed S2 reading of SyncOp 3 (`opProducerFullArrive`). -/
theorem prodFullArrive_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs k ko) =
      some (.events [cfg.prodFullArriveEvent ko]) := by
  simp [TileLangSync.underReading, opProducerFullArrive, prodFullArriveArgs, prodThread, fullBar,
    prodFullArriveEvent]

/-- Signed S2 reading of SyncOp 4 (`opConsumerFullWait`). -/
theorem consFullWait_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs k ko) =
      some (.events [cfg.consFullWaitEvent ko]) :=
  TileLangSync.mbarrierWaitParity_eq r _ _ _ rfl rfl cfg.fullWeight_pos
    (cfg.consFullWait_parity_ok ko)

/-- Signed S2 reading of SyncOp 5 (`opConsumerEmptyArrive`). -/
theorem consEmptyArrive_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs k ko) =
      some (.events [cfg.consEmptyArriveEvent ko]) := by
  simp [TileLangSync.underReading, opConsumerEmptyArrive, consEmptyArriveArgs, consThread, emptyBar,
    consEmptyArriveEvent]

/-- Extract the S4 `Event` from a signed `TileLangSync.underReading` instance. -/
def eventOfInstance : Option Primitive.Instance → Event
  | some (.events [e]) => e
  | some (.transfer plan) => .initiate plan.transfer
  | _ => .fence .plain

/-- Producer empty-barrier wait emission, constructed directly from signed `underReading r`. -/
def prodEmptyWaitEmission (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) : Emission :=
  ⟨cfg.prodThread k,
    eventOfInstance (TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs k ko)),
    .noValue⟩

/-- Producer TMA A load emission, constructed directly from signed `underReading r`. -/
def prodTmaAEmission (r : Assumption.tilelang_barrier_phase_reading) (ko : Nat) : Emission :=
  ⟨cfg.prodLeader,
    eventOfInstance (TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs ko)),
    .noValue⟩

/-- Producer TMA B load emission, constructed directly from signed `underReading r`. -/
def prodTmaBEmission (r : Assumption.tilelang_barrier_phase_reading) (ko : Nat) : Emission :=
  ⟨cfg.prodLeader,
    eventOfInstance (TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs ko)),
    .noValue⟩

/-- Producer full-barrier arrive emission, constructed directly from signed `underReading r`. -/
def prodFullArriveEmission (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) : Emission :=
  ⟨cfg.prodThread k,
    eventOfInstance (TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs k ko)),
    .noValue⟩

/-- Consumer full-barrier wait emission, constructed directly from signed `underReading r`. -/
def consFullWaitEmission (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) : Emission :=
  ⟨cfg.consThread k,
    eventOfInstance (TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs k ko)),
    .noValue⟩

/-- Consumer empty-barrier arrive emission, constructed directly from signed `underReading r`. -/
def consEmptyArriveEmission (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) : Emission :=
  ⟨cfg.consThread k,
    eventOfInstance (TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs k ko)),
    .noValue⟩

@[simp] theorem prodEmptyWaitEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    (cfg.prodEmptyWaitEmission r k ko).event = cfg.prodEmptyWaitEvent ko := by
  simp [prodEmptyWaitEmission, cfg.prodEmptyWait_underReading r k ko, eventOfInstance]

@[simp] theorem prodTmaAEmission_event (r : Assumption.tilelang_barrier_phase_reading) (ko : Nat) :
    (cfg.prodTmaAEmission r ko).event = .initiate (cfg.tmaATransfer ko) := by
  simp [prodTmaAEmission, cfg.prodTmaA_underReading r ko, eventOfInstance]

@[simp] theorem prodTmaBEmission_event (r : Assumption.tilelang_barrier_phase_reading) (ko : Nat) :
    (cfg.prodTmaBEmission r ko).event = .initiate (cfg.tmaBTransfer ko) := by
  simp [prodTmaBEmission, cfg.prodTmaB_underReading r ko, eventOfInstance]

@[simp] theorem prodFullArriveEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    (cfg.prodFullArriveEmission r k ko).event = cfg.prodFullArriveEvent ko := by
  simp [prodFullArriveEmission, cfg.prodFullArrive_underReading r k ko, eventOfInstance]

@[simp] theorem consFullWaitEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    (cfg.consFullWaitEmission r k ko).event = cfg.consFullWaitEvent ko := by
  simp [consFullWaitEmission, cfg.consFullWait_underReading r k ko, eventOfInstance]

@[simp] theorem consEmptyArriveEmission_event (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    (cfg.consEmptyArriveEmission r k ko).event = cfg.consEmptyArriveEvent ko := by
  simp [consEmptyArriveEmission, cfg.consEmptyArrive_underReading r k ko, eventOfInstance]

/-- **Headline S2 correspondence (`#1298`):** every synchronization event and TMA transfer
issued by `ringLaunch cfg r` is literally the image of the corresponding `SyncOp` from
`root9Program.syncSteps` under the signed S2 reading `TileLangSync.underReading r`. -/
theorem s2_events_from_underReading (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) (ko : Nat) :
    root9Program.syncSteps = .ok [
      (some (.integer 1), opProducerEmptyWait),
      (some (.integer 1), opProducerTmaA),
      (some (.integer 1), opProducerTmaB),
      (some (.integer 1), opProducerFullArrive),
      (some (.integer 0), opConsumerFullWait),
      (some (.integer 0), opConsumerEmptyArrive)
    ] ∧
    TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs k ko) =
      some (.events [(cfg.prodEmptyWaitEmission r k ko).event]) ∧
    TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs ko) =
      some (.transfer ⟨cfg.prodLeader, cfg.tmaATransfer ko, Bool.false⟩) ∧
    (cfg.prodTmaAEmission r ko).event = .initiate (cfg.tmaATransfer ko) ∧
    TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs ko) =
      some (.transfer ⟨cfg.prodLeader, cfg.tmaBTransfer ko, Bool.false⟩) ∧
    (cfg.prodTmaBEmission r ko).event = .initiate (cfg.tmaBTransfer ko) ∧
    TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs k ko) =
      some (.events [(cfg.prodFullArriveEmission r k ko).event]) ∧
    TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs k ko) =
      some (.events [(cfg.consFullWaitEmission r k ko).event]) ∧
    TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs k ko) =
      some (.events [(cfg.consEmptyArriveEmission r k ko).event]) := by
  refine ⟨root9Program_syncSteps, ?_, cfg.prodTmaA_underReading r ko, cfg.prodTmaAEmission_event r ko,
    cfg.prodTmaB_underReading r ko, cfg.prodTmaBEmission_event r ko, ?_, ?_, ?_⟩
  · rw [cfg.prodEmptyWaitEmission_event]; exact cfg.prodEmptyWait_underReading r k ko
  · rw [cfg.prodFullArriveEmission_event]; exact cfg.prodFullArrive_underReading r k ko
  · rw [cfg.consFullWaitEmission_event]; exact cfg.consFullWait_underReading r k ko
  · rw [cfg.consEmptyArriveEmission_event]; exact cfg.consEmptyArrive_underReading r k ko

theorem srcA_ne_aSlot (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcA ko ≠ cfg.aSlot sl := by intro h; cases h
theorem srcB_ne_aSlot (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcB ko ≠ cfg.aSlot sl := by intro h; cases h
theorem srcA_ne_bSlot (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcA ko ≠ cfg.bSlot sl := by intro h; cases h
theorem srcB_ne_bSlot (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcB ko ≠ cfg.bSlot sl := by intro h; cases h
theorem srcA_ne_cCell (cfg : RingConfig) (ko : Nat) (kc : Fin cfg.arriveCount) :
    cfg.srcA ko ≠ cfg.cCell kc := by intro h; cases h
theorem srcB_ne_cCell (cfg : RingConfig) (ko : Nat) (kc : Fin cfg.arriveCount) :
    cfg.srcB ko ≠ cfg.cCell kc := by intro h; cases h
theorem srcA_ne_fullBar (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcA ko ≠ cfg.fullBar sl := by intro h; cases h
theorem srcB_ne_fullBar (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcB ko ≠ cfg.fullBar sl := by intro h; cases h
theorem srcA_ne_emptyBar (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcA ko ≠ cfg.emptyBar sl := by intro h; cases h
theorem srcB_ne_emptyBar (cfg : RingConfig) (ko : Nat) (sl : Fin cfg.stages) :
    cfg.srcB ko ≠ cfg.emptyBar sl := by intro h; cases h

end RingConfig

/-! ## 4. Per-Kernel S4 `Launch` (`ringLaunch`) -/

/-- Program counter for producer and consumer agents in the mbarrier ring GEMM. -/
inductive RingPC where
  | prodWait (ko : Nat)
  | prodIssueA (ko : Nat)
  | prodIssueB (ko : Nat)
  | prodArrive (ko : Nat)
  | consWait (ko : Nat)
  | consGemm (ko : Nat)
  deriving DecidableEq, Repr

/-- No-op sequential segment owned by agent `a`. -/
def emptySegment (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- Synchronous consumer GEMM segment (`T.gemm(A_shared[s], B_shared[s], C_local)`):
reads `aSlot s`, `bSlot s`, and `cCell k`, and accumulates into `cCell k`. -/
def gemmSegment (cfg : RingConfig) (k : Fin cfg.arriveCount) (s : Fin cfg.stages) : Segment where
  agent := cfg.consThread k
  run := some
  reads := fun _ => {cfg.aSlot s, cfg.bSlot s, cfg.cCell k}
  writes := fun _ => {cfg.cCell k}

private theorem setView_view_nonrank (σ : DistState) (a : Agent) (h : ∀ r, a ≠ .rank r) :
    σ.setView a (σ.view a) = σ := by
  cases a with
  | rank r => exact absurd rfl (h r)
  | cta c => exact DistState.setBlock_block σ c.rank c.pid
  | group c g => exact DistState.setSubView_subView σ (.group c g)
  | thread c g t => exact DistState.setSubView_subView σ (.thread c g t)

theorem emptySegment_sound (a : Agent) : (emptySegment a).FootprintSound := by
  constructor
  · intro σ σ' h p _; cases h; rfl
  · intro σ σ' h
    cases h
    refine ⟨?_, fun _ _ _ => rfl⟩
    cases a with
    | rank r => exact ⟨default, rfl⟩
    | cta c => exact ⟨σ.view (.cta c), (DistState.setBlock_block σ c.rank c.pid).symm⟩
    | group c g => exact ⟨σ.view (.group c g), (DistState.setSubView_subView σ (.group c g)).symm⟩
    | thread c g t => exact ⟨σ.view (.thread c g t), (DistState.setSubView_subView σ (.thread c g t)).symm⟩
  · intro σ₁ σ₂ _ hl
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    exact ⟨σ₂, rfl, fun _ hp => False.elim hp, hl⟩

theorem gemmSegment_sound (cfg : RingConfig) (k : Fin cfg.arriveCount) (s : Fin cfg.stages) :
    (gemmSegment cfg k s).FootprintSound := by
  constructor
  · intro σ σ' h p _; cases h; rfl
  · intro σ σ' h
    cases h
    exact ⟨⟨σ.view (cfg.consThread k),
      (setView_view_nonrank σ (cfg.consThread k) (by intro _ h; cases h)).symm⟩,
      fun _ _ _ => rfl⟩
  · intro σ₁ σ₂ hag hl
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    refine ⟨σ₂, rfl, fun p hp => ?_, hl⟩
    simp only [gemmSegment, Set.mem_singleton_iff] at hp
    subst hp
    exact hag (cfg.cCell k) (by simp [gemmSegment])

/-- Producer agent program for producer index `k` (`k = 0` is leader `.group cta 1`,
`k > 0` is helper `.thread cta 1 (prodTid k)`). -/
def prodProgram (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) : AgentProgram RingPC where
  segment _ := emptySegment (cfg.prodProg k)
  next pc _ :=
    match pc with
    | .prodWait ko =>
      if ko < cfg.iters then
        .emitGroup (cfg.prodEmptyWaitEmission r k ko) []
          (fun _ => if k.val = 0 then .prodIssueA ko else .prodArrive ko)
      else .finish
    | .prodIssueA ko =>
      if k.val = 0 then
        .emitGroup (cfg.prodTmaAEmission r ko) [] (fun _ => .prodIssueB ko)
      else .finish
    | .prodIssueB ko =>
      if k.val = 0 then
        .emitGroup (cfg.prodTmaBEmission r ko) [] (fun _ => .prodArrive ko)
      else .finish
    | .prodArrive ko =>
      .emitGroup (cfg.prodFullArriveEmission r k ko) [] (fun _ => .prodWait (ko + 1))
    | _ => .finish

/-- Consumer agent program for consumer thread `k`. -/
def consProgram (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) : AgentProgram RingPC where
  segment
    | .consGemm ko => gemmSegment cfg k (cfg.slot ko)
    | _ => emptySegment (cfg.consThread k)
  next pc _ :=
    match pc with
    | .consWait ko =>
      if ko < cfg.iters then
        .emitGroup (cfg.consFullWaitEmission r k ko) [] (fun _ => .consGemm ko)
      else .finish
    | .consGemm ko =>
      .emitGroup (cfg.consEmptyArriveEmission r k ko) [] (fun _ => .consWait (ko + 1))
    | _ => .finish

/-- Per-kernel S4 `Launch` for the warp-specialised mbarrier ring GEMM, with every
synchronization event and TMA transfer generated via signed `TileLangSync.underReading r`. -/
def ringLaunch (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading) :
    Launch RingPC where
  program a :=
    match cfg.findProd a with
    | some k => prodProgram cfg r k
    | none =>
      match cfg.findCons a with
      | some k => consProgram cfg r k
      | none => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
  start a :=
    match cfg.findProd a with
    | some _ => some (.prodWait 0)
    | none =>
      match cfg.findCons a with
      | some _ => some (.consWait 0)
      | none => none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := cfg.gridRank
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := cfg.cells

/-- Initial-state validity: every full and empty mbarrier word starts at natural `0`. -/
def ValidInit (cfg : RingConfig) (init : DistState) : Prop :=
  (∀ s : Fin cfg.stages, (init.cell (cfg.fullBar s)).readAs .nat = some 0) ∧
  (∀ s : Fin cfg.stages, (init.cell (cfg.emptyBar s)).readAs .nat = some 0)

/-! ## 5. Arithmetic Helpers for Multi-Thread Phase Sums -/

private theorem list_sum_le {α : Type} {l : List α} {f : α → Nat} {m : Nat}
    (h : ∀ x ∈ l, f x ≤ m) : (l.map f).sum ≤ l.length * m := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    have hx := h x (List.mem_cons_self ..)
    have hxs := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    omega

private theorem fin_sum_le {n : Nat} {f : Fin n → Nat} {m : Nat}
    (h : ∀ k : Fin n, f k ≤ m) : ((List.finRange n).map f).sum ≤ n * m := by
  simpa using list_sum_le (l := List.finRange n) (f := f) (m := m) (fun k _ => h k)

private theorem fin_sum_ge {n : Nat} {f : Fin n → Nat} {m : Nat}
    (h : ∀ k : Fin n, m ≤ f k) : n * m ≤ ((List.finRange n).map f).sum := by
  have hgo : ∀ (l : List (Fin n)), l.length * m ≤ (l.map f).sum := by
    intro l
    induction l with
    | nil => simp
    | cons x xs ih =>
      simp only [List.length_cons, List.map_cons, List.sum_cons, Nat.add_mul, Nat.one_mul]
      have hx := h x
      omega
  simpa using hgo (List.finRange n)

private theorem fin_sum_lt_of_exists_lt {n : Nat} {f : Fin n → Nat} {m : Nat}
    (hle : ∀ k : Fin n, f k ≤ m) {k₀ : Fin n} (hlt : f k₀ < m) :
    ((List.finRange n).map f).sum < n * m := by
  have hmem : k₀ ∈ List.finRange n := List.mem_finRange k₀
  have hgo : ∀ (l : List (Fin n)), k₀ ∈ l → (l.map f).sum < l.length * m := by
    intro l hl
    induction l with
    | nil => cases hl
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
      by_cases hx : x = k₀
      · subst hx
        have hrest := list_sum_le (l := xs) (f := f) (m := m) (fun y _ => hle y)
        omega
      · have hxs : k₀ ∈ xs := (List.mem_cons.mp hl).resolve_left (Ne.symm hx)
        have h1 := ih hxs
        have h2 := hle x
        omega
  simpa using hgo (List.finRange n) hmem

private theorem fin_sum_update_succ {n : Nat} (f : Fin n → Nat) (k₀ : Fin n) :
    ((List.finRange n).map (Function.update f k₀ (f k₀ + 1))).sum =
      ((List.finRange n).map f).sum + 1 := by
  have hgo : ∀ (l : List (Fin n)), l.Nodup → k₀ ∈ l →
      (l.map (Function.update f k₀ (f k₀ + 1))).sum = (l.map f).sum + 1 := by
    intro l hnd hmem
    induction l with
    | nil => cases hmem
    | cons x xs ih =>
      rw [List.nodup_cons] at hnd
      simp only [List.map_cons, List.sum_cons]
      by_cases hx : x = k₀
      · subst hx
        have hmap : xs.map (Function.update f x (f x + 1)) = xs.map f := by
          refine List.map_congr_left fun y hy => ?_
          have hne : y ≠ x := fun e => hnd.1 (e ▸ hy)
          simp [Function.update, hne]
        rw [hmap, Function.update_self]; omega
      · have hxs : k₀ ∈ xs := (List.mem_cons.mp hmem).resolve_left (Ne.symm hx)
        rw [Function.update_of_ne hx, ih hnd.2 hxs]; omega
  exact hgo (List.finRange n) (List.nodup_finRange n) (List.mem_finRange k₀)

private theorem fin_sum_zero {n : Nat} : ((List.finRange n).map (fun _ : Fin n => 0)).sum = 0 := by
  simp

private theorem fin_min_exists {n : Nat} (hn : 0 < n) (f : Fin n → Nat) :
    ∃ m : Nat, (∀ k, m ≤ f k) ∧ (∃ k, f k = m) := by
  have hgo : ∀ (l : List (Fin n)), l ≠ [] → ∃ m, (∀ k ∈ l, m ≤ f k) ∧ (∃ k ∈ l, f k = m) := by
    intro l hl
    induction l with
    | nil => exact absurd rfl hl
    | cons x xs ih =>
      cases xs with
      | nil => exact ⟨f x, by simp, ⟨x, by simp⟩⟩
      | cons y ys =>
        obtain ⟨m, hle, ⟨k, hk, hfk⟩⟩ := ih (by simp)
        by_cases h : f x ≤ m
        · refine ⟨f x, fun z hz => ?_, ⟨x, List.mem_cons_self .., rfl⟩⟩
          rcases List.mem_cons.mp hz with rfl | hz'
          · exact Nat.le_refl _
          · exact Nat.le_trans h (hle z hz')
        · refine ⟨m, fun z hz => ?_, ⟨k, List.mem_cons_of_mem x hk, hfk⟩⟩
          rcases List.mem_cons.mp hz with rfl | hz'
          · omega
          · exact hle z hz'
  have hne : List.finRange n ≠ [] := by
    intro h
    have := List.mem_finRange ⟨0, hn⟩
    rw [h] at this; cases this
  obtain ⟨m, hle, ⟨k, _, hfk⟩⟩ := hgo (List.finRange n) hne
  exact ⟨m, fun z => hle z (List.mem_finRange z), ⟨k, hfk⟩⟩

/-- Computable minimum of `f : Fin n → Nat` for `0 < n`. -/
def finMin {n : Nat} (hn : 0 < n) (f : Fin n → Nat) : Nat :=
  (List.finRange n).foldl (fun acc k => min acc (f k)) (f ⟨0, hn⟩)

theorem finMin_le {n : Nat} (hn : 0 < n) (f : Fin n → Nat) (k : Fin n) :
    finMin hn f ≤ f k := by
  have hfold : ∀ (l : List (Fin n)) (init : Nat),
      l.foldl (fun acc z => min acc (f z)) init ≤ init ∧
      ∀ z ∈ l, l.foldl (fun acc z => min acc (f z)) init ≤ f z := by
    intro l
    induction l with
    | nil => intro init; exact ⟨Nat.le_refl _, fun _ h => by cases h⟩
    | cons x xs ih =>
      intro init
      simp only [List.foldl_cons]
      have ⟨h1, h2⟩ := ih (min init (f x))
      refine ⟨Nat.le_trans h1 (Nat.min_le_left _ _), fun z hz => ?_⟩
      rcases List.mem_cons.mp hz with rfl | hz'
      · exact Nat.le_trans h1 (Nat.min_le_right _ _)
      · exact h2 z hz'
  exact (hfold (List.finRange n) (f ⟨0, hn⟩)).2 k (List.mem_finRange k)

theorem le_finMin {n : Nat} (hn : 0 < n) (f : Fin n → Nat) {m : Nat}
    (h : ∀ k, m ≤ f k) : m ≤ finMin hn f := by
  have hfold : ∀ (l : List (Fin n)) (init : Nat),
      m ≤ init → m ≤ l.foldl (fun acc z => min acc (f z)) init := by
    intro l
    induction l with
    | nil => intro init hi; exact hi
    | cons x xs ih =>
      intro init hi
      simp only [List.foldl_cons]
      exact ih (min init (f x)) (Nat.le_min.mpr ⟨hi, h x⟩)
  exact hfold (List.finRange n) (f ⟨0, hn⟩) (h ⟨0, hn⟩)

theorem finMin_attained {n : Nat} (hn : 0 < n) (f : Fin n → Nat) :
    ∃ k : Fin n, f k = finMin hn f := by
  obtain ⟨m, hle, ⟨k, hfk⟩⟩ := fin_min_exists hn f
  have h1 : m ≤ finMin hn f := le_finMin hn f hle
  have h2 : finMin hn f ≤ m := hfk ▸ finMin_le hn f k
  exact ⟨k, by omega⟩

theorem finMin_eq_iff {n : Nat} (hn : 0 < n) (f : Fin n → Nat) (m : Nat) :
    finMin hn f = m ↔ (∀ k, m ≤ f k) ∧ (∃ k, f k = m) := by
  constructor
  · rintro rfl; exact ⟨finMin_le hn f, finMin_attained hn f⟩
  · rintro ⟨hle, ⟨k, hfk⟩⟩
    have h1 := le_finMin hn f hle
    have h2 := hfk ▸ finMin_le hn f k
    omega

/-! ## 6. State Inspection & Inductive Invariant -/

namespace RingLaunchProof

variable (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)

/-- Producer iteration counter read from `s.pc (cfg.prodProg k)`. -/
def pIter (s : Config RingPC) (k : Fin cfg.arriveCount) : Nat :=
  match s.pc (cfg.prodProg k) with
  | some (.ready (.prodWait ko)) => ko
  | some (.ready (.prodIssueA ko)) => ko
  | some (.ready (.prodIssueB ko)) => ko
  | some (.ready (.prodArrive ko)) => ko
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodIssueA ko => ko
    | .prodIssueB ko => ko
    | .prodArrive ko => ko
    | .prodWait n => n - 1
    | _ => cfg.iters
  | _ => cfg.iters

/-- Whether producer `k` is past `emptyWait` of its current iteration `pIter s k`. -/
def pPastWait (s : Config RingPC) (k : Fin cfg.arriveCount) : Bool :=
  match s.pc (cfg.prodProg k) with
  | some (.ready (.prodIssueA _)) => Bool.true
  | some (.ready (.prodIssueB _)) => Bool.true
  | some (.ready (.prodArrive _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodIssueB _ => Bool.true
    | .prodArrive _ => k.val == 0
    | .prodWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Whether `prodLeader` (`k = 0`) is past `prodIssueA` of its current iteration. -/
def pPastIssueA (s : Config RingPC) : Bool :=
  match s.pc cfg.prodLeader with
  | some (.ready (.prodIssueB _)) => Bool.true
  | some (.ready (.prodArrive _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodArrive _ => Bool.true
    | .prodWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Whether `prodLeader` (`k = 0`) is past `prodIssueB` of its current iteration. -/
def pPastIssueB (s : Config RingPC) : Bool :=
  match s.pc cfg.prodLeader with
  | some (.ready (.prodArrive _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Consumer iteration counter read from `s.pc (cfg.consThread k)`. -/
def cIter (s : Config RingPC) (k : Fin cfg.arriveCount) : Nat :=
  match s.pc (cfg.consThread k) with
  | some (.ready (.consWait ko)) => ko
  | some (.ready (.consGemm ko)) => ko
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consGemm ko => ko
    | .consWait n => n - 1
    | _ => cfg.iters
  | _ => cfg.iters

/-- Whether consumer `k` is past `fullWait` of its current iteration `cIter s k`. -/
def cPastWait (s : Config RingPC) (k : Fin cfg.arriveCount) : Bool :=
  match s.pc (cfg.consThread k) with
  | some (.ready (.consGemm _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Whether consumer `k` has already executed the `gemm` segment of its current iteration
(and is now waiting to fire `emptyArrive`). -/
def cPastGemm (s : Config RingPC) (k : Fin cfg.arriveCount) : Bool :=
  match s.pc (cfg.consThread k) with
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Completed `fullArrive` count of producer `k` on slot `sl`. -/
def pArr (s : Config RingPC) (k : Fin cfg.arriveCount) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s k) sl

/-- Passed `emptyWait` count of producer `k` on slot `sl`. -/
def pWait (s : Config RingPC) (k : Fin cfg.arriveCount) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s k) sl +
    if pPastWait cfg s k = Bool.true ∧ cfg.slot (pIter cfg s k) = sl then 1 else 0

/-- Initiated `tmaA` count on slot `sl`. -/
def tmaAIssued (s : Config RingPC) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s cfg.leaderIdx) sl +
    if pPastIssueA cfg s = Bool.true ∧ cfg.slot (pIter cfg s cfg.leaderIdx) = sl then 1 else 0

/-- Initiated `tmaB` count on slot `sl`. -/
def tmaBIssued (s : Config RingPC) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s cfg.leaderIdx) sl +
    if pPastIssueB cfg s = Bool.true ∧ cfg.slot (pIter cfg s cfg.leaderIdx) = sl then 1 else 0

/-- Completed `emptyArrive` count of consumer `k` on slot `sl`. -/
def cArr (s : Config RingPC) (k : Fin cfg.arriveCount) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (cIter cfg s k) sl

/-- Passed `fullWait` count of consumer `k` on slot `sl`. -/
def cWait (s : Config RingPC) (k : Fin cfg.arriveCount) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (cIter cfg s k) sl +
    if cPastWait cfg s k = Bool.true ∧ cfg.slot (cIter cfg s k) = sl then 1 else 0

/-- Whether an occurrence is a `tmaA` delivery for slot `sl`. -/
def isDelivA (sl : Fin cfg.stages) : Occurrence → Bool
  | .delivered a t _ =>
    decide (a = cfg.prodLeader ∧ t.dst = [cfg.aSlot sl])
  | _ => Bool.false

/-- Whether an occurrence is a `tmaB` delivery for slot `sl`. -/
def isDelivB (sl : Fin cfg.stages) : Occurrence → Bool
  | .delivered a t _ =>
    decide (a = cfg.prodLeader ∧ t.dst = [cfg.bSlot sl])
  | _ => Bool.false

/-- Number of delivered `tmaA` transfers for slot `sl` in `s.history`. -/
def tmaADeliv (s : Config RingPC) (sl : Fin cfg.stages) : Nat :=
  s.history.countP (isDelivA cfg sl)

/-- Number of delivered `tmaB` transfers for slot `sl` in `s.history`. -/
def tmaBDeliv (s : Config RingPC) (sl : Fin cfg.stages) : Nat :=
  s.history.countP (isDelivB cfg sl)

/-- Whether a pending transfer is a `tmaA` transfer for slot `sl`. -/
def isPendA (sl : Fin cfg.stages) (o : Outstanding) : Bool :=
  decide (o.owner = cfg.prodLeader ∧ o.transfer.dst = [cfg.aSlot sl])

/-- Whether a pending transfer is a `tmaB` transfer for slot `sl`. -/
def isPendB (sl : Fin cfg.stages) (o : Outstanding) : Bool :=
  decide (o.owner = cfg.prodLeader ∧ o.transfer.dst = [cfg.bSlot sl])

/-- Expected physical value of `fullBar sl`. -/
def valFull (s : Config RingPC) (sl : Fin cfg.stages) : Nat :=
  ((List.finRange cfg.arriveCount).map (fun k => pArr cfg s k sl)).sum +
    tmaADeliv cfg s sl * cfg.bytesA + tmaBDeliv cfg s sl * cfg.bytesB

/-- Expected physical value of `emptyBar sl`. -/
def valEmpty (s : Config RingPC) (sl : Fin cfg.stages) : Nat :=
  ((List.finRange cfg.arriveCount).map (fun k => cArr cfg s k sl)).sum

/-- Well-formed cursor shapes for every agent of `ringLaunch cfg r`. -/
def CursorShape (s : Config RingPC) : Prop :=
  (∀ a, cfg.findProd a = none → cfg.findCons a = none → s.pc a = none) ∧
  (∀ k : Fin cfg.arriveCount,
    match s.pc (cfg.prodProg k) with
    | none => True
    | some (.ready (.prodWait ko)) => ko ≤ cfg.iters
    | some (.ready (.prodIssueA ko)) => k.val = 0 ∧ ko < cfg.iters
    | some (.ready (.prodIssueB ko)) => k.val = 0 ∧ ko < cfg.iters
    | some (.ready (.prodArrive ko)) => ko < cfg.iters
    | some (.waiting h t cont) =>
      t = [] ∧
      ((∃ ko < cfg.iters, h = cfg.prodEmptyWaitEmission r k ko ∧
          cont = fun _ => if k.val = 0 then .prodIssueA ko else .prodArrive ko) ∨
       (k.val = 0 ∧ ∃ ko < cfg.iters, h = cfg.prodTmaAEmission r ko ∧
          cont = fun _ => .prodIssueB ko) ∨
       (k.val = 0 ∧ ∃ ko < cfg.iters, h = cfg.prodTmaBEmission r ko ∧
          cont = fun _ => .prodArrive ko) ∨
       (∃ ko < cfg.iters, h = cfg.prodFullArriveEmission r k ko ∧
          cont = fun _ => .prodWait (ko + 1)))
    | _ => False) ∧
  (∀ k : Fin cfg.arriveCount,
    match s.pc (cfg.consThread k) with
    | none => True
    | some (.ready (.consWait ko)) => ko ≤ cfg.iters
    | some (.ready (.consGemm ko)) => ko < cfg.iters
    | some (.waiting h t cont) =>
      t = [] ∧
      ((∃ ko < cfg.iters, h = cfg.consFullWaitEmission r k ko ∧
          cont = fun _ => .consGemm ko) ∨
       (∃ ko < cfg.iters, h = cfg.consEmptyArriveEmission r k ko ∧
          cont = fun _ => .consWait (ko + 1)))
    | _ => False)

private theorem or5_last {A B C D E : Prop} (h : E) : A ∨ B ∨ C ∨ D ∨ E :=
  let h3 : C ∨ D ∨ E := Or.inr (Or.inr h)
  Or.inr (Or.inr h3)

/-- Classification of every occurrence in a reachable history of `ringLaunch cfg r`. -/
def OccShape (x : Occurrence) : Prop :=
  (∃ a, (cfg.findProd a ≠ none ∨ cfg.findCons a ≠ none) ∧ x = .segment a ∅ ∅) ∨
  (∃ (k : Fin cfg.arriveCount) (sl : Fin cfg.stages),
    x = .segment (cfg.consThread k) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell k} {cfg.cCell k}) ∨
  (∃ (k : Fin cfg.arriveCount) (ko : Nat), ko < cfg.iters ∧
    (x = .issued (cfg.prodProg k) (cfg.prodEmptyWaitEmission r k ko) ∨
     x = .issued (cfg.prodProg k) (cfg.prodFullArriveEmission r k ko))) ∨
  (∃ ko : Nat, ko < cfg.iters ∧
    (x = .issued cfg.prodLeader (cfg.prodTmaAEmission r ko) ∨
     x = .issued cfg.prodLeader (cfg.prodTmaBEmission r ko))) ∨
  (∃ (k : Fin cfg.arriveCount) (ko : Nat), ko < cfg.iters ∧
    (x = .issued (cfg.consThread k) (cfg.consFullWaitEmission r k ko) ∨
     x = .issued (cfg.consThread k) (cfg.consEmptyArriveEmission r k ko))) ∨
  (∃ (ko start : Nat), ko < cfg.iters ∧
    (x = .delivered cfg.prodLeader (cfg.tmaATransfer ko) start ∨
     x = .delivered cfg.prodLeader (cfg.tmaBTransfer ko) start))

/-- Whether an occurrence is a `consEmptyArrive` by consumer `kc` on slot `sl`. -/
def isConsArr (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages) : Occurrence → Bool
  | .issued a e =>
    decide (a = cfg.consThread kc ∧ e.actor = cfg.consThread kc ∧
      e.event = .bump ⟨.word (cfg.emptyBar sl), .add, 1, .atomic .cta .release⟩)
  | _ => Bool.false

/-- Full inductive invariant for `ringLaunch cfg r`. -/
structure RingInv (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (s : Config RingPC) : Prop where
  cursors : CursorShape cfg r s
  fullWords : ∀ sl : Fin cfg.stages,
    (s.mem.cell (cfg.fullBar sl)).readAs .nat = some (valFull cfg s sl)
  emptyWords : ∀ sl : Fin cfg.stages,
    (s.mem.cell (cfg.emptyBar sl)).readAs .nat = some (valEmpty cfg s sl)
  /-- Core lockstep invariant (I4): producer never gets more than 1 epoch ahead of any consumer. -/
  prodBehindCons : ∀ sl k k', pWait cfg s k sl ≤ cArr cfg s k' sl + 1
  /-- Core lockstep invariant (I5): consumer never passes fullWait until all producers & TMAs done. -/
  consBehindProd : ∀ sl k k', cWait cfg s k' sl ≤ pArr cfg s k sl
  consBehindTmaA : ∀ sl k', cWait cfg s k' sl ≤ tmaADeliv cfg s sl
  consBehindTmaB : ∀ sl k', cWait cfg s k' sl ≤ tmaBDeliv cfg s sl
  /-- Delivery count never exceeds initiation count. -/
  delivALeIssued : ∀ sl, tmaADeliv cfg s sl ≤ tmaAIssued cfg s sl
  delivBLeIssued : ∀ sl, tmaBDeliv cfg s sl ≤ tmaBIssued cfg s sl
  /-- At most one pending TMA A and one pending TMA B per slot, matching `issued - deliv`. -/
  pendACount : ∀ sl, s.pending.countP (isPendA cfg sl) = tmaAIssued cfg s sl - tmaADeliv cfg s sl
  pendBCount : ∀ sl, s.pending.countP (isPendB cfg sl) = tmaBIssued cfg s sl - tmaBDeliv cfg s sl
  /-- Every pending transfer is a well-formed TMA A or TMA B for the next undelivered epoch. -/
  pendShape : ∀ o ∈ s.pending,
    o.owner = cfg.prodLeader ∧ o.values = none ∧
    ∃ ko < cfg.iters,
      ((o.transfer = cfg.tmaATransfer ko ∧
        ko / cfg.stages = tmaADeliv cfg s (cfg.slot ko) ∧
        tmaADeliv cfg s (cfg.slot ko) + 1 = tmaAIssued cfg s (cfg.slot ko) ∧
        s.history[o.start]? = some (Occurrence.issued cfg.prodLeader (cfg.prodTmaAEmission r ko))) ∨
       (o.transfer = cfg.tmaBTransfer ko ∧
        ko / cfg.stages = tmaBDeliv cfg s (cfg.slot ko) ∧
        tmaBDeliv cfg s (cfg.slot ko) + 1 = tmaBIssued cfg s (cfg.slot ko) ∧
        s.history[o.start]? = some (Occurrence.issued cfg.prodLeader (cfg.prodTmaBEmission r ko))))
  /-- Trace completion count never exceeds initiation count, and difference equals `s.pending` count. -/
  traceCompLeInit : ∀ t : Transfer,
    s.trace.countP (fun x => decide (x.2 = .complete t)) ≤
      s.trace.countP (fun x => decide (x.2 = .initiate t))
  tracePending : ∀ t : Transfer,
    t.pending s.trace = s.pending.countP (fun o => decide (o.transfer = t))
  /-- Every history entry has one of the 6 legal shapes. -/
  histShape : ∀ x ∈ s.history, OccShape cfg r x
  /-- Count of `consEmptyArrive` occurrences by `kc` on slot `sl` equals `cArr cfg s kc sl`. -/
  consArrCount : ∀ (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages),
    s.history.countP (isConsArr cfg kc sl) = cArr cfg s kc sl
  /-- History order for `HB`: every `tmaA` delivery records its initiation and epoch. -/
  delivAValid : ∀ (d ko start : Nat),
    s.history[d]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaATransfer ko) start) →
    start < d ∧ ko / cfg.stages < tmaADeliv cfg s (cfg.slot ko) ∧
    s.history[start]? = some (Occurrence.issued cfg.prodLeader (cfg.prodTmaAEmission r ko))
  /-- History order for `HB`: every `tmaB` delivery records its initiation and epoch. -/
  delivBValid : ∀ (d ko start : Nat),
    s.history[d]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaBTransfer ko) start) →
    start < d ∧ ko / cfg.stages < tmaBDeliv cfg s (cfg.slot ko) ∧
    s.history[start]? = some (Occurrence.issued cfg.prodLeader (cfg.prodTmaBEmission r ko))
  /-- Every `tmaA` / `tmaB` initiation is preceded by `prodLeader`'s `emptyWait` for the same `ko`. -/
  initAfterProdWait : ∀ (idx ko : Nat),
    (s.history[idx]? = some (Occurrence.issued cfg.prodLeader (cfg.prodTmaAEmission r ko)) ∨
     s.history[idx]? = some (Occurrence.issued cfg.prodLeader (cfg.prodTmaBEmission r ko))) →
    ∃ pw : Nat, pw < idx ∧
      s.history[pw]? = some (Occurrence.issued cfg.prodLeader (cfg.prodEmptyWaitEmission r cfg.leaderIdx ko))
  /-- Every `prodEmptyWait` at `pw` for `ko` (slot `sl`, epoch `e = ko / stages`) has at least
  `e` prior `consEmptyArrive` occurrences by every consumer `kc` on slot `sl`. -/
  prodWaitConsArrCount : ∀ (pw : Nat) (kp : Fin cfg.arriveCount) (ko : Nat),
    s.history[pw]? = some (Occurrence.issued (cfg.prodProg kp) (cfg.prodEmptyWaitEmission r kp ko)) →
    ∀ kc : Fin cfg.arriveCount, ko / cfg.stages ≤ (s.history.take pw).countP (isConsArr cfg kc (cfg.slot ko))
  /-- The `e`-th `consEmptyArrive` of consumer `kc` on slot `sl` (at index `a`) is preceded by
  `consFullWait` for `ko = sl.val + e * stages`. -/
  consArrAfterConsWait : ∀ (a : Nat) (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages) (x : Occurrence),
    s.history[a]? = some x → isConsArr cfg kc sl x = Bool.true →
    ∃ w : Nat, w < a ∧
      s.history[w]? = some (Occurrence.issued (cfg.consThread kc)
        (cfg.consFullWaitEmission r kc (sl.val + (s.history.take a).countP (isConsArr cfg kc sl) * cfg.stages)))
  /-- Every `consFullWait` at `w` for `ko` (slot `sl`, epoch `e = ko / stages`) is preceded by
  the delivery of `tmaA` and `tmaB` for every `e' ≤ e`. -/
  consWaitAfterDeliv : ∀ (w : Nat) (kc : Fin cfg.arriveCount) (ko : Nat),
    s.history[w]? = some (Occurrence.issued (cfg.consThread kc) (cfg.consFullWaitEmission r kc ko)) →
    ∀ e' : Nat, e' ≤ ko / cfg.stages →
      (∃ (dA startA : Nat), dA < w ∧
        s.history[dA]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaATransfer ((cfg.slot ko).val + e' * cfg.stages)) startA)) ∧
      (∃ (dB startB : Nat), dB < w ∧
        s.history[dB]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaBTransfer ((cfg.slot ko).val + e' * cfg.stages)) startB))
  /-- Existence of deliveries for all completed epochs `< tmaADeliv` / `< tmaBDeliv`. -/
  delivAExists : ∀ (sl : Fin cfg.stages) (e : Nat), e < tmaADeliv cfg s sl →
    ∃ (d start : Nat), s.history[d]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaATransfer (sl.val + e * cfg.stages)) start)
  delivBExists : ∀ (sl : Fin cfg.stages) (e : Nat), e < tmaBDeliv cfg s sl →
    ∃ (d start : Nat), s.history[d]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaBTransfer (sl.val + e * cfg.stages)) start)
  /-- Uniqueness of `tmaA`/`tmaB` deliveries per `(sl, e)` (no duplicate delivery of same `ko`). -/
  delivAUnique : ∀ (d₁ d₂ ko start₁ start₂ : Nat),
    s.history[d₁]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaATransfer ko) start₁) →
    s.history[d₂]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaATransfer ko) start₂) →
    d₁ = d₂
  delivBUnique : ∀ (d₁ d₂ ko start₁ start₂ : Nat),
    s.history[d₁]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaBTransfer ko) start₁) →
    s.history[d₂]? = some (Occurrence.delivered cfg.prodLeader (cfg.tmaBTransfer ko) start₂) →
    d₁ = d₂
  /-- Every `gemm` segment in history at `g` belongs to some iteration `ko` on slot `sl`:
  preceded by `consFullWait` for `ko`, preceded by `ko / stages` arrivals of `kc` on `sl`,
  and either `kc` is still at `waiting [consEmptyArrive ko]` or followed by the `(ko / stages)`-th
  `consEmptyArrive` of `kc` on `sl`. -/
  gemmBracket : ∀ (g : Nat) (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages),
    s.history[g]? = some (Occurrence.segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc}) →
    ∃ ko < cfg.iters, cfg.slot ko = sl ∧
      (∃ w : Nat, w < g ∧ s.history[w]? = some (Occurrence.issued (cfg.consThread kc) (cfg.consFullWaitEmission r kc ko))) ∧
      (s.history.take g).countP (isConsArr cfg kc sl) = ko / cfg.stages ∧
      ((cPastGemm cfg s kc = Bool.true ∧ cIter cfg s kc = ko) ∨
       ∃ (a : Nat) (x : Occurrence), g < a ∧ s.history[a]? = some x ∧
         isConsArr cfg kc sl x = Bool.true ∧
         (s.history.take a).countP (isConsArr cfg kc sl) = ko / cfg.stages)
  /-- While `prodLeader` is past `emptyWait` (before `fullArrive`), its `emptyWait` is in history. -/
  prodWaitInHist : pPastWait cfg s cfg.leaderIdx = Bool.true →
    ∃ pw : Nat, s.history[pw]? =
      some (Occurrence.issued cfg.prodLeader (cfg.prodEmptyWaitEmission r cfg.leaderIdx (pIter cfg s cfg.leaderIdx)))
  /-- While consumer `kc` is past `fullWait` (at `consGemm` or `waiting [consEmptyArrive]`),
  its `fullWait` is in history. -/
  consWaitInHist : ∀ kc : Fin cfg.arriveCount, cPastWait cfg s kc = Bool.true →
    ∃ w : Nat, s.history[w]? =
      some (Occurrence.issued (cfg.consThread kc) (cfg.consFullWaitEmission r kc (cIter cfg s kc)))

/-! ### Helper lemmas for history, transfers, and PC updates -/

theorem lt_length_of_getElem?_eq_some {α : Type} {l : List α} {i : Nat} {x : α}
    (h : l[i]? = some x) : i < l.length :=
  (List.getElem?_eq_some_iff.mp h).1

theorem getElem?_snoc_lt {α : Type} {l : List α} {x : α} {i : Nat} (hi : i < l.length) :
    (l ++ [x])[i]? = l[i]? := List.getElem?_append_left hi

theorem getElem?_snoc_self {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by simp

theorem getElem?_snoc_iff {α : Type} {l : List α} {x y : α} {i : Nat} :
    (l ++ [x])[i]? = some y ↔ (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hlt : i < l.length
  · simp [List.getElem?_append_left hlt, hlt, Nat.ne_of_lt hlt]
  · by_cases heq : i = l.length
    · subst heq; simp [eq_comm]
    · have hgt : (l ++ [x]).length ≤ i := by simp; omega
      simp [List.getElem?_eq_none hgt, hlt, heq]

theorem take_snoc_of_le {α : Type} {l : List α} {x : α} {i : Nat} (hi : i ≤ l.length) :
    (l ++ [x]).take i = l.take i := by
  rw [List.take_append_of_le_length hi]

theorem countP_take_mono {α : Type} (p : α → Bool) (l : List α) {i j : Nat} (h : i ≤ j) :
    (l.take i).countP p ≤ (l.take j).countP p := by
  have hsub : l.take i <+: l.take j := by
    have heq : (l.take j).take i = l.take i := by
      rw [List.take_take, Nat.min_eq_left h]
    rw [← heq]
    exact List.take_prefix i (l.take j)
  exact hsub.sublist.countP_le

theorem tmaATransfer_ne_tmaBTransfer {cfg : RingConfig} (ko₁ ko₂ : Nat) :
    cfg.tmaATransfer ko₁ ≠ cfg.tmaBTransfer ko₂ := by
  intro h
  have hd := congrArg Transfer.dst h
  simp only [RingConfig.tmaATransfer, RingConfig.tmaBTransfer, List.cons.injEq] at hd
  exact cfg.aSlot_ne_bSlot _ _ hd.1

theorem tmaATransfer_inj {cfg : RingConfig} {ko₁ ko₂ : Nat}
    (h : cfg.tmaATransfer ko₁ = cfg.tmaATransfer ko₂) : ko₁ = ko₂ := by
  have hs := congrArg Transfer.src h
  simp only [RingConfig.tmaATransfer, List.cons.injEq, RingConfig.srcA, Addr.mk.injEq] at hs
  exact hs.1.2.2

theorem tmaBTransfer_inj {cfg : RingConfig} {ko₁ ko₂ : Nat}
    (h : cfg.tmaBTransfer ko₁ = cfg.tmaBTransfer ko₂) : ko₁ = ko₂ := by
  have hs := congrArg Transfer.src h
  simp only [RingConfig.tmaBTransfer, List.cons.injEq, RingConfig.srcB, Addr.mk.injEq] at hs
  exact hs.1.2.2

theorem slot_add_epoch {cfg : RingConfig} (sl : Fin cfg.stages) (e : Nat) :
    cfg.slot (sl.val + e * cfg.stages) = sl ∧ (sl.val + e * cfg.stages) / cfg.stages = e := by
  have hpos := cfg.stages_pos
  have hlt := sl.isLt
  constructor
  · apply Fin.ext
    simp only [RingConfig.slot]
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt]
  · rw [Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hlt, Nat.zero_add]

theorem slot_mul_eq {cfg : RingConfig} (ko : Nat) :
    (cfg.slot ko).val + (ko / cfg.stages) * cfg.stages = ko :=
  slot_add_div ko (cfg.slot ko) rfl

theorem uses_eq_div_of_slot {cfg : RingConfig} (ko : Nat) :
    uses cfg.stages ko (cfg.slot ko) = ko / cfg.stages :=
  uses_slot ko (cfg.slot ko) rfl

theorem uses_succ_eq {cfg : RingConfig} (ko : Nat) (sl : Fin cfg.stages) :
    uses cfg.stages (ko + 1) sl = uses cfg.stages ko sl + if cfg.slot ko = sl then 1 else 0 := by
  rw [uses_succ cfg.stages_pos]
  congr 1
  by_cases h : cfg.slot ko = sl
  · subst h; simp [RingConfig.slot]
  · have hne : ¬ ko % cfg.stages = sl.val := fun e => h (Fin.ext e)
    simp [h, hne]

/-- Lockstep inequalities derived from `CursorShape`. -/
theorem pArr_le_pWait {cfg : RingConfig} {s : Config RingPC} (k : Fin cfg.arriveCount)
    (sl : Fin cfg.stages) :
    pArr cfg s k sl ≤ pWait cfg s k sl ∧ pWait cfg s k sl ≤ pArr cfg s k sl + 1 := by
  unfold pArr pWait; split_ifs <;> omega

theorem cArr_le_cWait {cfg : RingConfig} {s : Config RingPC} (k : Fin cfg.arriveCount)
    (sl : Fin cfg.stages) :
    cArr cfg s k sl ≤ cWait cfg s k sl ∧ cWait cfg s k sl ≤ cArr cfg s k sl + 1 := by
  unfold cArr cWait; split_ifs <;> omega

theorem tmaAIssued_le_pWait {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (hc : CursorShape cfg r s) (sl : Fin cfg.stages) :
    pArr cfg s cfg.leaderIdx sl ≤ tmaAIssued cfg s sl ∧
    tmaAIssued cfg s sl ≤ pWait cfg s cfg.leaderIdx sl := by
  have h1 := hc.2.1 cfg.leaderIdx
  unfold pArr pWait tmaAIssued pPastWait pPastIssueA
  rw [cfg.prodProg_leader] at h1 ⊢
  cases hpc : s.pc cfg.prodLeader with
  | none => simp
  | some cur =>
    rw [hpc] at h1
    cases cur with
    | ready pc =>
      cases pc <;> simp at h1 ⊢
    | waiting h t cont =>
      simp only at h1
      obtain ⟨rfl, hcases⟩ := h1
      rcases hcases with ⟨ko, _, rfl, rfl⟩ | ⟨_, ko, _, rfl, rfl⟩ | ⟨_, ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
      all_goals simp [RingConfig.leaderIdx]

theorem tmaBIssued_le_tmaAIssued {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (hc : CursorShape cfg r s) (sl : Fin cfg.stages) :
    pArr cfg s cfg.leaderIdx sl ≤ tmaBIssued cfg s sl ∧
    tmaBIssued cfg s sl ≤ tmaAIssued cfg s sl := by
  have h1 := hc.2.1 cfg.leaderIdx
  unfold pArr tmaAIssued tmaBIssued pPastIssueA pPastIssueB
  rw [cfg.prodProg_leader] at h1
  cases hpc : s.pc cfg.prodLeader with
  | none => simp
  | some cur =>
    rw [hpc] at h1
    cases cur with
    | ready pc =>
      cases pc <;> simp at h1 ⊢
    | waiting h t cont =>
      simp only at h1
      obtain ⟨rfl, hcases⟩ := h1
      rcases hcases with ⟨ko, _, rfl, rfl⟩ | ⟨_, ko, _, rfl, rfl⟩ | ⟨_, ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
      all_goals simp [RingConfig.leaderIdx]

theorem pIter_le_iters {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (hc : CursorShape cfg r s) (k : Fin cfg.arriveCount) :
    pIter cfg s k ≤ cfg.iters := by
  have h1 := hc.2.1 k
  unfold pIter
  cases hpc : s.pc (cfg.prodProg k) with
  | none => simp
  | some cur =>
    rw [hpc] at h1
    cases cur with
    | ready pc => cases pc <;> simp at h1 ⊢ <;> omega
    | waiting h t cont =>
      simp only at h1
      obtain ⟨rfl, hcases⟩ := h1
      rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨_, ko, hlt, rfl, rfl⟩ |
        ⟨_, ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩
      · simp; split_ifs <;> simp <;> omega
      · simp; omega
      · simp; omega
      · simp; omega

theorem cIter_le_iters {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (hc : CursorShape cfg r s) (k : Fin cfg.arriveCount) :
    cIter cfg s k ≤ cfg.iters := by
  have h1 := hc.2.2 k
  unfold cIter
  cases hpc : s.pc (cfg.consThread k) with
  | none => simp
  | some cur =>
    rw [hpc] at h1
    cases cur with
    | ready pc => cases pc <;> simp at h1 ⊢ <;> omega
    | waiting h t cont =>
      simp only at h1
      obtain ⟨rfl, hcases⟩ := h1
      rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ <;> (simp; omega)

/-! ### Initial invariant -/

theorem RingInv.init {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {init : DistState} (hinit : ValidInit cfg init) :
    RingInv cfg r ((ringLaunch cfg r).initial init) := by
  have hpc_prod : ∀ k : Fin cfg.arriveCount,
      ((ringLaunch cfg r).initial init).pc (cfg.prodProg k) = some (.ready (.prodWait 0)) := by
    intro k; simp [Launch.initial, ringLaunch]
  have hpc_cons : ∀ k : Fin cfg.arriveCount,
      ((ringLaunch cfg r).initial init).pc (cfg.consThread k) = some (.ready (.consWait 0)) := by
    intro k; simp [Launch.initial, ringLaunch]
  have hpi : ∀ k, pIter cfg ((ringLaunch cfg r).initial init) k = 0 := by
    intro k; simp [pIter, hpc_prod k]
  have hpw : ∀ k, pPastWait cfg ((ringLaunch cfg r).initial init) k = Bool.false := by
    intro k; simp [pPastWait, hpc_prod k]
  have hpia : pPastIssueA cfg ((ringLaunch cfg r).initial init) = Bool.false := by
    have := hpc_prod cfg.leaderIdx
    rw [cfg.prodProg_leader] at this
    simp [pPastIssueA, this]
  have hpib : pPastIssueB cfg ((ringLaunch cfg r).initial init) = Bool.false := by
    have := hpc_prod cfg.leaderIdx
    rw [cfg.prodProg_leader] at this
    simp [pPastIssueB, this]
  have hci : ∀ k, cIter cfg ((ringLaunch cfg r).initial init) k = 0 := by
    intro k; simp [cIter, hpc_cons k]
  have hcw : ∀ k, cPastWait cfg ((ringLaunch cfg r).initial init) k = Bool.false := by
    intro k; simp [cPastWait, hpc_cons k]
  have hpArr0 : ∀ k sl, pArr cfg ((ringLaunch cfg r).initial init) k sl = 0 := by
    intro k sl; simp [pArr, hpi, uses]
  have hcArr0 : ∀ k sl, cArr cfg ((ringLaunch cfg r).initial init) k sl = 0 := by
    intro k sl; simp [cArr, hci, uses]
  have hpWait0 : ∀ k sl, pWait cfg ((ringLaunch cfg r).initial init) k sl = 0 := by
    intro k sl; simp [pWait, hpi, hpw, uses]
  have hcWait0 : ∀ k sl, cWait cfg ((ringLaunch cfg r).initial init) k sl = 0 := by
    intro k sl; simp [cWait, hci, hcw, uses]
  have hissA0 : ∀ sl, tmaAIssued cfg ((ringLaunch cfg r).initial init) sl = 0 := by
    intro sl; simp [tmaAIssued, hpi, hpia, uses]
  have hissB0 : ∀ sl, tmaBIssued cfg ((ringLaunch cfg r).initial init) sl = 0 := by
    intro sl; simp [tmaBIssued, hpi, hpib, uses]
  have hdelA0 : ∀ sl, tmaADeliv cfg ((ringLaunch cfg r).initial init) sl = 0 := by
    intro sl; simp [tmaADeliv, Launch.initial]
  have hdelB0 : ∀ sl, tmaBDeliv cfg ((ringLaunch cfg r).initial init) sl = 0 := by
    intro sl; simp [tmaBDeliv, Launch.initial]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨fun a h1 h2 => by simp [Launch.initial, ringLaunch, h1, h2],
      fun k => by simp [hpc_prod k], fun k => by simp [hpc_cons k]⟩
  · intro sl; rw [valFull]; simp only [hpArr0, hdelA0, hdelB0, fin_sum_zero]; simpa [Launch.initial] using hinit.1 sl
  · intro sl; rw [valEmpty]; simp only [hcArr0, fin_sum_zero]; simpa [Launch.initial] using hinit.2 sl
  · intro sl k k'; simp [hpWait0, hcArr0]
  · intro sl k k'; simp [hcWait0, hpArr0]
  · intro sl k'; simp [hcWait0, hdelA0]
  · intro sl k'; simp [hcWait0, hdelB0]
  · intro sl; simp [hdelA0, hissA0]
  · intro sl; simp [hdelB0, hissB0]
  · intro sl; rw [hissA0, hdelA0]; simp [Launch.initial]
  · intro sl; rw [hissB0, hdelB0]; simp [Launch.initial]
  · intro o ho; simp [Launch.initial] at ho
  · intro t; simp [Launch.initial, Machine.trace]
  · intro t; simp [Launch.initial, Machine.trace, Transfer.pending]
  · intro x hx; simp [Launch.initial] at hx
  · intro kc sl; rw [hcArr0]; simp [Launch.initial]
  · intro d ko start h; simp [Launch.initial] at h
  · intro d ko start h; simp [Launch.initial] at h
  · intro idx ko h; simp [Launch.initial] at h
  · intro pw kp ko h; simp [Launch.initial] at h
  · intro a kc sl x h; simp [Launch.initial] at h
  · intro w kc ko h; simp [Launch.initial] at h
  · intro sl e h; simp [hdelA0] at h
  · intro sl e h; simp [hdelB0] at h
  · intro d₁ d₂ ko s₁ s₂ h; simp [Launch.initial] at h
  · intro d₁ d₂ ko s₁ s₂ h; simp [Launch.initial] at h
  · intro g kc sl h; simp [Launch.initial] at h
  · intro h; simp [hpw] at h
  · intro kc h; simp [hcw] at h

/-! ### Step preservation helpers -/

theorem isConsArr_segment {cfg : RingConfig} (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages)
    (a : Agent) (rs ws : Set Addr) :
    isConsArr cfg kc sl (.segment a rs ws) = Bool.false := rfl

theorem isConsArr_delivered {cfg : RingConfig} (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages)
    (a : Agent) (t : Transfer) (st : Nat) :
    isConsArr cfg kc sl (.delivered a t st) = Bool.false := rfl

theorem isConsArr_prod {cfg : RingConfig} (kc : Fin cfg.arriveCount) (sl : Fin cfg.stages)
    (kp : Fin cfg.arriveCount) (e : Emission) :
    isConsArr cfg kc sl (.issued (cfg.prodProg kp) e) = Bool.false := by
  simp [isConsArr, cfg.prodProg_ne_consThread kp kc]

theorem isConsArr_consWait {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (kc kc' : Fin cfg.arriveCount) (sl : Fin cfg.stages) (ko : Nat) :
    isConsArr cfg kc sl (.issued (cfg.consThread kc') (cfg.consFullWaitEmission r kc' ko)) = Bool.false := by
  simp [isConsArr, RingConfig.consFullWaitEvent]

theorem isConsArr_consArr {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (kc kc' : Fin cfg.arriveCount) (sl : Fin cfg.stages) (ko : Nat) :
    isConsArr cfg kc sl (.issued (cfg.consThread kc') (cfg.consEmptyArriveEmission r kc' ko)) =
      decide (kc' = kc ∧ cfg.slot ko = sl) := by
  dsimp only [isConsArr]
  rw [cfg.consEmptyArriveEmission_event r kc' ko]
  have hact : (cfg.consEmptyArriveEmission r kc' ko).actor = cfg.consThread kc' := rfl
  rw [hact]
  unfold RingConfig.consEmptyArriveEvent
  by_cases hk : kc' = kc
  · subst hk
    by_cases hsl : cfg.slot ko = sl
    · subst hsl; simp
    · simp only [hsl, and_false, decide_false, decide_eq_false_iff_not]
      intro h
      injection h.2.2 with hbump
      have hbar := congrArg Bump.counter hbump
      injection hbar with hb
      exact hsl (cfg.emptyBar_injective hb)
  · simp only [hk, false_and, decide_false, decide_eq_false_iff_not]
    intro h
    exact hk (cfg.consThread_injective h.1)

theorem isDelivA_nonDeliv {cfg : RingConfig} (sl : Fin cfg.stages) (a : Agent) (e : Emission) :
    isDelivA cfg sl (.issued a e) = Bool.false := rfl

theorem isDelivB_nonDeliv {cfg : RingConfig} (sl : Fin cfg.stages) (a : Agent) (e : Emission) :
    isDelivB cfg sl (.issued a e) = Bool.false := rfl

theorem isDelivA_tmaA {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isDelivA cfg sl (.delivered cfg.prodLeader (cfg.tmaATransfer ko) start) =
      decide (cfg.slot ko = sl) := by
  simp only [isDelivA, RingConfig.tmaATransfer, true_and, List.cons.injEq, and_true]
  by_cases h : cfg.slot ko = sl
  · subst h; simp
  · simp only [h, decide_false, decide_eq_false_iff_not]
    exact fun e => h (cfg.aSlot_injective e)

theorem isDelivA_tmaB {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isDelivA cfg sl (.delivered cfg.prodLeader (cfg.tmaBTransfer ko) start) = Bool.false := by
  simp only [isDelivA, RingConfig.tmaBTransfer, true_and, List.cons.injEq, and_true,
    decide_eq_false_iff_not]
  exact fun h => cfg.aSlot_ne_bSlot sl (cfg.slot ko) h.symm

theorem isDelivB_tmaB {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isDelivB cfg sl (.delivered cfg.prodLeader (cfg.tmaBTransfer ko) start) =
      decide (cfg.slot ko = sl) := by
  simp only [isDelivB, RingConfig.tmaBTransfer, true_and, List.cons.injEq, and_true]
  by_cases h : cfg.slot ko = sl
  · subst h; simp
  · simp only [h, decide_false, decide_eq_false_iff_not]
    exact fun e => h (cfg.bSlot_injective e)

theorem isDelivB_tmaA {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isDelivB cfg sl (.delivered cfg.prodLeader (cfg.tmaATransfer ko) start) = Bool.false := by
  simp only [isDelivB, RingConfig.tmaATransfer, true_and, List.cons.injEq, and_true,
    decide_eq_false_iff_not]
  exact fun h => cfg.aSlot_ne_bSlot (cfg.slot ko) sl h

theorem isPendA_tmaA {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isPendA cfg sl ⟨cfg.prodLeader, cfg.tmaATransfer ko, start, none⟩ = decide (cfg.slot ko = sl) := by
  simp only [isPendA, RingConfig.tmaATransfer, true_and, List.cons.injEq, and_true]
  by_cases h : cfg.slot ko = sl
  · subst h; simp
  · simp only [h, decide_false, decide_eq_false_iff_not]
    exact fun e => h (cfg.aSlot_injective e)

theorem isPendA_tmaB {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isPendA cfg sl ⟨cfg.prodLeader, cfg.tmaBTransfer ko, start, none⟩ = Bool.false := by
  simp only [isPendA, RingConfig.tmaBTransfer, true_and, List.cons.injEq, and_true,
    decide_eq_false_iff_not]
  exact fun h => cfg.aSlot_ne_bSlot sl (cfg.slot ko) h.symm

theorem isPendB_tmaB {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isPendB cfg sl ⟨cfg.prodLeader, cfg.tmaBTransfer ko, start, none⟩ = decide (cfg.slot ko = sl) := by
  simp only [isPendB, RingConfig.tmaBTransfer, true_and, List.cons.injEq, and_true]
  by_cases h : cfg.slot ko = sl
  · subst h; simp
  · simp only [h, decide_false, decide_eq_false_iff_not]
    exact fun e => h (cfg.bSlot_injective e)

theorem isPendB_tmaA {cfg : RingConfig} (sl : Fin cfg.stages) (ko start : Nat) :
    isPendB cfg sl ⟨cfg.prodLeader, cfg.tmaATransfer ko, start, none⟩ = Bool.false := by
  simp only [isPendB, RingConfig.tmaATransfer, true_and, List.cons.injEq, and_true,
    decide_eq_false_iff_not]
  exact fun h => cfg.aSlot_ne_bSlot (cfg.slot ko) sl h

/-- Exact memory reads after delivering a single-cell TMA A transfer. -/
theorem deliver_tmaA_cell_fullBar {cfg : RingConfig} (s : Machine) (ko start old : Nat)
    (sl : Fin cfg.stages) :
    let o : Outstanding := ⟨cfg.prodLeader, cfg.tmaATransfer ko, start, none⟩
    let copied := (o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
      (fun acc (p, v) => cfg.cells.put acc p v) s.mem
    (cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (old + cfg.bytesA))).cell (cfg.fullBar sl) =
      if sl = cfg.slot ko then .of .nat (old + cfg.bytesA) else s.mem.cell (cfg.fullBar sl) := by
  dsimp only [RingConfig.tmaATransfer, Option.getD, List.map, List.zip, List.zipWith, List.foldl]
  by_cases h : sl = cfg.slot ko
  · subst h; simp [cfg.cells.read_same]
  · simp only [h, ↓reduceIte]
    rw [cfg.cells.read_other _ _ _ _ (fun e => h (cfg.fullBar_injective e))]
    rw [cfg.cells.read_other _ _ _ _ (cfg.aSlot_ne_fullBar _ _).symm]

theorem deliver_tmaA_cell_emptyBar {cfg : RingConfig} (s : Machine) (ko start old : Nat)
    (sl : Fin cfg.stages) :
    let o : Outstanding := ⟨cfg.prodLeader, cfg.tmaATransfer ko, start, none⟩
    let copied := (o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
      (fun acc (p, v) => cfg.cells.put acc p v) s.mem
    (cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (old + cfg.bytesA))).cell (cfg.emptyBar sl) =
      s.mem.cell (cfg.emptyBar sl) := by
  dsimp only [RingConfig.tmaATransfer, Option.getD, List.map, List.zip, List.zipWith, List.foldl]
  rw [cfg.cells.read_other _ _ _ _ (cfg.fullBar_ne_emptyBar _ _).symm]
  rw [cfg.cells.read_other _ _ _ _ (cfg.aSlot_ne_emptyBar _ _).symm]

theorem deliver_tmaB_cell_fullBar {cfg : RingConfig} (s : Machine) (ko start old : Nat)
    (sl : Fin cfg.stages) :
    let o : Outstanding := ⟨cfg.prodLeader, cfg.tmaBTransfer ko, start, none⟩
    let copied := (o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
      (fun acc (p, v) => cfg.cells.put acc p v) s.mem
    (cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (old + cfg.bytesB))).cell (cfg.fullBar sl) =
      if sl = cfg.slot ko then .of .nat (old + cfg.bytesB) else s.mem.cell (cfg.fullBar sl) := by
  dsimp only [RingConfig.tmaBTransfer, Option.getD, List.map, List.zip, List.zipWith, List.foldl]
  by_cases h : sl = cfg.slot ko
  · subst h; simp [cfg.cells.read_same]
  · simp only [h, ↓reduceIte]
    rw [cfg.cells.read_other _ _ _ _ (fun e => h (cfg.fullBar_injective e))]
    rw [cfg.cells.read_other _ _ _ _ (cfg.bSlot_ne_fullBar _ _).symm]

theorem deliver_tmaB_cell_emptyBar {cfg : RingConfig} (s : Machine) (ko start old : Nat)
    (sl : Fin cfg.stages) :
    let o : Outstanding := ⟨cfg.prodLeader, cfg.tmaBTransfer ko, start, none⟩
    let copied := (o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
      (fun acc (p, v) => cfg.cells.put acc p v) s.mem
    (cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (old + cfg.bytesB))).cell (cfg.emptyBar sl) =
      s.mem.cell (cfg.emptyBar sl) := by
  dsimp only [RingConfig.tmaBTransfer, Option.getD, List.map, List.zip, List.zipWith, List.foldl]
  rw [cfg.cells.read_other _ _ _ _ (cfg.fullBar_ne_emptyBar _ _).symm]
  rw [cfg.cells.read_other _ _ _ _ (cfg.bSlot_ne_emptyBar _ _).symm]

/-- Lockstep arithmetic: producer passing `emptyWait` at epoch `e` implies every consumer
has completed at least `e` releases on that slot. -/
theorem emptyWait_lockstep {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {kp : Fin cfg.arriveCount} {ko : Nat}
    (harr : pArr cfg s kp (cfg.slot ko) = ko / cfg.stages)
    (hen : (ko / cfg.stages) * cfg.emptyWeight ≤ valEmpty cfg s (cfg.slot ko)) :
    ∀ kc : Fin cfg.arriveCount, ko / cfg.stages ≤ cArr cfg s kc (cfg.slot ko) := by
  intro kc
  by_contra hlt
  have hlt' : cArr cfg s kc (cfg.slot ko) < ko / cfg.stages := Nat.lt_of_not_le hlt
  have hle : ∀ k' : Fin cfg.arriveCount, cArr cfg s k' (cfg.slot ko) ≤ ko / cfg.stages := fun k' => by
    have h1 := (cArr_le_cWait (s := s) k' (cfg.slot ko)).1
    have h2 := inv.consBehindProd (cfg.slot ko) kp k'
    omega
  have hsum := fin_sum_lt_of_exists_lt hle hlt'
  unfold valEmpty at hen
  unfold RingConfig.emptyWeight at hen
  rw [Nat.mul_comm] at hen
  omega

/-- Lockstep arithmetic: consumer passing `fullWait` at epoch `e` implies all producers
and both TMA transfers have completed at least `e + 1` phases on that slot. -/
theorem fullWait_lockstep {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {kc : Fin cfg.arriveCount} {ko : Nat}
    (harr : cArr cfg s kc (cfg.slot ko) = ko / cfg.stages)
    (hen : (ko / cfg.stages + 1) * cfg.fullWeight ≤ valFull cfg s (cfg.slot ko)) :
    (∀ kp : Fin cfg.arriveCount, ko / cfg.stages + 1 ≤ pArr cfg s kp (cfg.slot ko)) ∧
    ko / cfg.stages + 1 ≤ tmaADeliv cfg s (cfg.slot ko) ∧
    ko / cfg.stages + 1 ≤ tmaBDeliv cfg s (cfg.slot ko) := by
  set sl := cfg.slot ko
  set e := ko / cfg.stages
  have hpLe : ∀ kp : Fin cfg.arriveCount, pArr cfg s kp sl ≤ e + 1 := fun kp => by
    have h1 := (pArr_le_pWait (s := s) kp sl).1
    have h2 := inv.prodBehindCons sl kp kc
    omega
  have hALe : tmaADeliv cfg s sl ≤ e + 1 := by
    have h1 := inv.delivALeIssued sl
    have h2 := (tmaAIssued_le_pWait inv.cursors sl).2
    have h3 := inv.prodBehindCons sl cfg.leaderIdx kc
    omega
  have hBLe : tmaBDeliv cfg s sl ≤ e + 1 := by
    have h1 := inv.delivBLeIssued sl
    have h2 := (tmaBIssued_le_tmaAIssued inv.cursors sl).2
    have h3 := (tmaAIssued_le_pWait inv.cursors sl).2
    have h4 := inv.prodBehindCons sl cfg.leaderIdx kc
    omega
  have hsumLe : ((List.finRange cfg.arriveCount).map (fun kp => pArr cfg s kp sl)).sum ≤
      cfg.arriveCount * (e + 1) := fin_sum_le hpLe
  have hfw : (e + 1) * cfg.fullWeight =
      cfg.arriveCount * (e + 1) + (e + 1) * cfg.bytesA + (e + 1) * cfg.bytesB := by
    unfold RingConfig.fullWeight
    rw [Nat.mul_add, Nat.mul_add, Nat.mul_comm (e + 1) cfg.arriveCount]
  unfold valFull at hen
  rw [hfw] at hen
  refine ⟨fun kp => ?_, ?_, ?_⟩
  · by_contra hlt
    have hlt' : pArr cfg s kp sl < e + 1 := Nat.lt_of_not_le hlt
    have hsumLt := fin_sum_lt_of_exists_lt hpLe hlt'
    have hA' : tmaADeliv cfg s sl * cfg.bytesA ≤ (e + 1) * cfg.bytesA := Nat.mul_le_mul_right _ hALe
    have hB' : tmaBDeliv cfg s sl * cfg.bytesB ≤ (e + 1) * cfg.bytesB := Nat.mul_le_mul_right _ hBLe
    omega
  · by_contra hlt
    have hlt' : tmaADeliv cfg s sl + 1 ≤ e + 1 := by omega
    have hA' : tmaADeliv cfg s sl * cfg.bytesA + cfg.bytesA ≤ (e + 1) * cfg.bytesA := by
      calc tmaADeliv cfg s sl * cfg.bytesA + cfg.bytesA
          = (tmaADeliv cfg s sl + 1) * cfg.bytesA := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ (e + 1) * cfg.bytesA := Nat.mul_le_mul_right _ hlt'
    have hB' : tmaBDeliv cfg s sl * cfg.bytesB ≤ (e + 1) * cfg.bytesB := Nat.mul_le_mul_right _ hBLe
    have hposA := cfg.bytesA_pos
    omega
  · by_contra hlt
    have hlt' : tmaBDeliv cfg s sl + 1 ≤ e + 1 := by omega
    have hB' : tmaBDeliv cfg s sl * cfg.bytesB + cfg.bytesB ≤ (e + 1) * cfg.bytesB := by
      calc tmaBDeliv cfg s sl * cfg.bytesB + cfg.bytesB
          = (tmaBDeliv cfg s sl + 1) * cfg.bytesB := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ (e + 1) * cfg.bytesB := Nat.mul_le_mul_right _ hlt'
    have hA' : tmaADeliv cfg s sl * cfg.bytesA ≤ (e + 1) * cfg.bytesA := Nat.mul_le_mul_right _ hALe
    have hposB := cfg.bytesB_pos
    omega

/-- Unfold a singleton `FireGroup`. -/
theorem fireGroup_singleton {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {h : Emission} {values : List (Option MemCell)}
    (fg : FireGroup l a s [h] final values) :
    ∃ mem pending v,
      Fire l s h mem pending v ∧
      final = ⟨mem, s.history ++ [.issued a h], pending⟩ ∧
      values = [v] := by
  cases fg with
  | cons _ _ _ fire rest =>
    cases rest
    exact ⟨_, _, _, fire, rfl, rfl⟩

/-! ### Preservation under `step.segment` -/

theorem RingInv.step_segment {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s)
    {a : Agent} {pc : RingPC} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((ringLaunch cfg r).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    RingInv cfg r { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((ringLaunch cfg r).program a).next pc s.mem).cursor } := by
  set s' : Config RingPC := { s with
    mem := mem
    history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc a (((ringLaunch cfg r).program a).next pc s.mem).cursor }
  -- First, mem = s.mem for every segment in ringLaunch, and a is either a producer or consumer.
  have hact : (∃ k, a = cfg.prodProg k) ∨ (∃ k, a = cfg.consThread k) := by
    cases hp : cfg.findProd a with
    | some k => exact Or.inl ⟨k, cfg.findProd_eq_some_iff.mp hp⟩
    | none =>
      cases hc : cfg.findCons a with
      | some k => exact Or.inr ⟨k, cfg.findCons_eq_some_iff.mp hc⟩
      | none =>
        have hnone := inv.cursors.1 a hp hc
        rw [hnone] at atPC; cases atPC
  have hmem : mem = s.mem := by
    rcases hact with ⟨k, rfl⟩ | ⟨k, rfl⟩
    · simp only [ringLaunch, cfg.findProd_prodProg, prodProgram, emptySegment] at code
      rw [code] at success; cases success; rfl
    · simp only [ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread, consProgram] at code
      cases pc <;> simp only [gemmSegment, emptySegment] at code <;> (rw [code] at success; cases success; rfl)
  -- Track how pIter, pPastWait, pPastIssueA, pPastIssueB, cIter, cPastWait, cPastGemm change.
  have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := by
    intro sl; simp [s', tmaADeliv, List.countP_append, isDelivA]
  have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := by
    intro sl; simp [s', tmaBDeliv, List.countP_append, isDelivB]
  have htr : s'.trace = s.trace := by
    simp [s', Machine.trace, List.filterMap_append, Occurrence.event?]
  have hconsCount : ∀ kc sl, s'.history.countP (isConsArr cfg kc sl) =
      s.history.countP (isConsArr cfg kc sl) := by
    intro kc sl; simp [s', List.countP_append, isConsArr]
  -- Now prove the cursor invariants & unchanged counters by splitting producer vs consumer.
  have hstate :
      CursorShape cfg r s' ∧
      (∀ k, pIter cfg s' k = pIter cfg s k) ∧
      (∀ k, pPastWait cfg s' k = pPastWait cfg s k) ∧
      pPastIssueA cfg s' = pPastIssueA cfg s ∧
      pPastIssueB cfg s' = pPastIssueB cfg s ∧
      (∀ k, cIter cfg s' k = cIter cfg s k) ∧
      (∀ k, cPastWait cfg s' k = cPastWait cfg s k) ∧
      (∀ k, cPastGemm cfg s k = Bool.true → cPastGemm cfg s' k = Bool.true) ∧
      OccShape cfg r (.segment a (seg.reads s.mem) (seg.writes s.mem)) ∧
      (∀ kc sl, Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem) =
        Occurrence.segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc} →
        ∃ ko < cfg.iters, cfg.slot ko = sl ∧ cIter cfg s kc = ko ∧
          cPastWait cfg s kc = Bool.true ∧ cPastGemm cfg s' kc = Bool.true) := by
    rcases hact with ⟨k₀, rfl⟩ | ⟨k₀, rfl⟩
    · have hcur0 := inv.cursors.2.1 k₀
      rw [atPC] at hcur0
      have hseg0 : seg = emptySegment (cfg.prodProg k₀) := by
        simpa [ringLaunch, prodProgram] using code
      have hupd : ∀ b, s'.pc b =
          Function.update s.pc (cfg.prodProg k₀) ((prodProgram cfg r k₀).next pc s.mem).cursor b := by
        intro b; simp [s', ringLaunch]
      have hpi : ∀ k, pIter cfg s' k = pIter cfg s k := by
        intro k
        by_cases hk : k = k₀
        · subst hk
          unfold pIter; rw [hupd, Function.update_self, atPC]
          cases pc with
          | prodWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp [prodProgram, Next.cursor, hlt]; split_ifs <;> rfl
            · have heq : ko = cfg.iters := by omega
              simp [prodProgram, Next.cursor, heq]
          | prodIssueA ko =>
            simp only [prodProgram, hcur0.1, ↓reduceIte, Next.cursor]
          | prodIssueB ko =>
            simp only [prodProgram, hcur0.1, ↓reduceIte, Next.cursor]
          | prodArrive ko =>
            simp [prodProgram, Next.cursor]
          | consWait _ => exact False.elim hcur0
          | consGemm _ => exact False.elim hcur0
        · unfold pIter; rw [hupd, Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
      have hpw : ∀ k, pPastWait cfg s' k = pPastWait cfg s k := by
        intro k
        by_cases hk : k = k₀
        · subst hk
          unfold pPastWait; rw [hupd, Function.update_self, atPC]
          cases pc with
          | prodWait ko =>
            by_cases hlt : ko < cfg.iters
            · by_cases hz : k.val = 0 <;> simp [prodProgram, Next.cursor, hlt, hz]
            · simp [prodProgram, Next.cursor, hlt]
          | prodIssueA ko => simp [prodProgram, hcur0.1, Next.cursor]
          | prodIssueB ko => simp [prodProgram, hcur0.1, Next.cursor]
          | prodArrive ko => simp [prodProgram, Next.cursor]
          | consWait _ => exact False.elim hcur0
          | consGemm _ => exact False.elim hcur0
        · unfold pPastWait; rw [hupd, Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk
          unfold pPastIssueA
          have hupdL := hupd cfg.prodLeader
          rw [cfg.prodProg_leader] at hupdL atPC
          rw [hupdL, Function.update_self, atPC]
          cases pc with
          | prodWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp [prodProgram, RingConfig.leaderIdx, Next.cursor, hlt]
            · simp [prodProgram, Next.cursor, hlt]
          | prodIssueA ko => simp [prodProgram, RingConfig.leaderIdx, Next.cursor]
          | prodIssueB ko => simp [prodProgram, RingConfig.leaderIdx, Next.cursor]
          | prodArrive ko => simp [prodProgram, Next.cursor]
          | consWait _ => exact False.elim hcur0
          | consGemm _ => exact False.elim hcur0
        · unfold pPastIssueA
          rw [hupd, Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
      have hpib : pPastIssueB cfg s' = pPastIssueB cfg s := by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk
          unfold pPastIssueB
          have hupdL := hupd cfg.prodLeader
          rw [cfg.prodProg_leader] at hupdL atPC
          rw [hupdL, Function.update_self, atPC]
          cases pc with
          | prodWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp [prodProgram, RingConfig.leaderIdx, Next.cursor, hlt]
            · simp [prodProgram, Next.cursor, hlt]
          | prodIssueA ko => simp [prodProgram, RingConfig.leaderIdx, Next.cursor]
          | prodIssueB ko => simp [prodProgram, RingConfig.leaderIdx, Next.cursor]
          | prodArrive ko => simp [prodProgram, Next.cursor]
          | consWait _ => exact False.elim hcur0
          | consGemm _ => exact False.elim hcur0
        · unfold pPastIssueB
          rw [hupd, Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
      have hci : ∀ k, cIter cfg s' k = cIter cfg s k := by
        intro k; unfold cIter
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k₀ k).symm]
      have hcw : ∀ k, cPastWait cfg s' k = cPastWait cfg s k := by
        intro k; unfold cPastWait
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k₀ k).symm]
      have hcg : ∀ k, cPastGemm cfg s k = Bool.true → cPastGemm cfg s' k = Bool.true := by
        intro k h; unfold cPastGemm at h ⊢
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k₀ k).symm]; exact h
      refine ⟨⟨?_, ?_, ?_⟩, hpi, hpw, hpia, hpib, hci, hcw, hcg, ?_, ?_⟩
      · intro b hb1 hb2
        rw [hupd, Function.update_of_ne (fun e => by subst e; simp at hb1)]
        exact inv.cursors.1 b hb1 hb2
      · intro k
        by_cases hk : k = k₀
        · subst hk; rw [hupd, Function.update_self]
          cases pc with
          | prodWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp only [prodProgram, hlt, ↓reduceIte, Next.cursor]
              exact ⟨trivial, Or.inl ⟨ko, hlt, rfl, rfl⟩⟩
            · simp [prodProgram, hlt, Next.cursor]
          | prodIssueA ko =>
            simp only [prodProgram, hcur0.1, ↓reduceIte, Next.cursor]
            exact ⟨trivial, Or.inr (Or.inl ⟨trivial, ko, hcur0.2, rfl, rfl⟩)⟩
          | prodIssueB ko =>
            simp only [prodProgram, hcur0.1, ↓reduceIte, Next.cursor]
            exact ⟨trivial, Or.inr (Or.inr (Or.inl ⟨trivial, ko, hcur0.2, rfl, rfl⟩))⟩
          | prodArrive ko =>
            simp only [prodProgram, Next.cursor]
            exact ⟨trivial, Or.inr (Or.inr (Or.inr ⟨ko, hcur0, rfl, rfl⟩))⟩
          | consWait _ => exact False.elim hcur0
          | consGemm _ => exact False.elim hcur0
        · rw [hupd, Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
          exact inv.cursors.2.1 k
      · intro k
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k₀ k).symm]
        exact inv.cursors.2.2 k
      · left; exact ⟨cfg.prodProg k₀, Or.inl (by simp), by simp [hseg0, emptySegment]⟩
      · intro kc sl heq
        injection heq with ha
        exact absurd ha (cfg.prodProg_ne_consThread k₀ kc)
    · have hcur0 := inv.cursors.2.2 k₀
      rw [atPC] at hcur0
      have hupd : ∀ b, s'.pc b =
          Function.update s.pc (cfg.consThread k₀) ((consProgram cfg r k₀).next pc s.mem).cursor b := by
        intro b; simp [s', ringLaunch]
      have hpi : ∀ k, pIter cfg s' k = pIter cfg s k := by
        intro k; unfold pIter
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k k₀)]
      have hpw : ∀ k, pPastWait cfg s' k = pPastWait cfg s k := by
        intro k; unfold pPastWait
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k k₀)]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        unfold pPastIssueA
        rw [hupd, Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hpib : pPastIssueB cfg s' = pPastIssueB cfg s := by
        unfold pPastIssueB
        rw [hupd, Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hci : ∀ k, cIter cfg s' k = cIter cfg s k := by
        intro k
        by_cases hk : k = k₀
        · subst hk; unfold cIter; rw [hupd, Function.update_self, atPC]
          cases pc with
          | consWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp [consProgram, Next.cursor, hlt]
            · have heq : ko = cfg.iters := by omega
              simp [consProgram, Next.cursor, heq]
          | consGemm ko => simp [consProgram, Next.cursor]
          | prodWait _ => exact False.elim hcur0
          | prodIssueA _ => exact False.elim hcur0
          | prodIssueB _ => exact False.elim hcur0
          | prodArrive _ => exact False.elim hcur0
        · unfold cIter; rw [hupd, Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      have hcw : ∀ k, cPastWait cfg s' k = cPastWait cfg s k := by
        intro k
        by_cases hk : k = k₀
        · subst hk; unfold cPastWait; rw [hupd, Function.update_self, atPC]
          cases pc with
          | consWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp [consProgram, Next.cursor, hlt]
            · simp [consProgram, Next.cursor, hlt]
          | consGemm ko => simp [consProgram, Next.cursor]
          | prodWait _ => exact False.elim hcur0
          | prodIssueA _ => exact False.elim hcur0
          | prodIssueB _ => exact False.elim hcur0
          | prodArrive _ => exact False.elim hcur0
        · unfold cPastWait; rw [hupd, Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      have hcg : ∀ k, cPastGemm cfg s k = Bool.true → cPastGemm cfg s' k = Bool.true := by
        intro k h
        by_cases hk : k = k₀
        · subst hk; unfold cPastGemm at h; rw [atPC] at h; cases h
        · unfold cPastGemm at h ⊢
          rw [hupd, Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; exact h
      refine ⟨⟨?_, ?_, ?_⟩, hpi, hpw, hpia, hpib, hci, hcw, hcg, ?_, ?_⟩
      · intro b hb1 hb2
        rw [hupd, Function.update_of_ne (fun e => by subst e; simp at hb2)]
        exact inv.cursors.1 b hb1 hb2
      · intro k
        rw [hupd, Function.update_of_ne (cfg.prodProg_ne_consThread k k₀)]
        exact inv.cursors.2.1 k
      · intro k
        by_cases hk : k = k₀
        · subst hk; rw [hupd, Function.update_self]
          cases pc with
          | consWait ko =>
            by_cases hlt : ko < cfg.iters
            · simp only [consProgram, hlt, ↓reduceIte, Next.cursor]
              exact ⟨trivial, Or.inl ⟨ko, hlt, rfl, rfl⟩⟩
            · simp [consProgram, hlt, Next.cursor]
          | consGemm ko =>
            simp only [consProgram, Next.cursor]
            exact ⟨trivial, Or.inr ⟨ko, hcur0, rfl, rfl⟩⟩
          | prodWait _ => exact False.elim hcur0
          | prodIssueA _ => exact False.elim hcur0
          | prodIssueB _ => exact False.elim hcur0
          | prodArrive _ => exact False.elim hcur0
        · rw [hupd, Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
          exact inv.cursors.2.2 k
      · cases pc with
        | consGemm ko =>
          have hseg0 : seg = gemmSegment cfg k₀ (cfg.slot ko) := by
            simpa [ringLaunch, consProgram] using code
          right; left; exact ⟨k₀, cfg.slot ko, by simp [hseg0, gemmSegment]⟩
        | consWait ko =>
          have hseg0 : seg = emptySegment (cfg.consThread k₀) := by
            simpa [ringLaunch, consProgram] using code
          left; exact ⟨cfg.consThread k₀, Or.inr (by simp), by simp [hseg0, emptySegment]⟩
        | prodWait _ => exact False.elim hcur0
        | prodIssueA _ => exact False.elim hcur0
        | prodIssueB _ => exact False.elim hcur0
        | prodArrive _ => exact False.elim hcur0
      · intro kc sl heq
        injection heq with ha hrs hws
        obtain rfl : kc = k₀ := (cfg.consThread_injective ha).symm
        cases pc with
        | consGemm ko =>
          have hseg0 : seg = gemmSegment cfg kc (cfg.slot ko) := by
            simpa [ringLaunch, consProgram] using code
          rw [hseg0] at hrs
          simp only [gemmSegment] at hrs
          have hmemA : cfg.aSlot sl ∈ ({cfg.aSlot (cfg.slot ko), cfg.bSlot (cfg.slot ko), cfg.cCell kc} : Set Addr) := by
            rw [hrs]; simp
          simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemA
          have hsl : cfg.slot ko = sl := by
            rcases hmemA with h1 | h2 | h3
            · exact (cfg.aSlot_injective h1).symm
            · exact absurd h2 (cfg.aSlot_ne_bSlot _ _)
            · exact absurd h3.symm (cfg.cCell_ne_aSlot _ _)
          refine ⟨ko, hcur0, hsl, by simp [cIter, atPC], by simp [cPastWait, atPC], ?_⟩
          unfold cPastGemm; rw [hupd, Function.update_self]; simp [consProgram, Next.cursor]
        | consWait ko =>
          have hseg0 : seg = emptySegment (cfg.consThread kc) := by
            simpa [ringLaunch, consProgram] using code
          rw [hseg0] at hws
          simp only [emptySegment] at hws
          have : cfg.cCell kc ∈ (∅ : Set Addr) := by rw [hws]; simp
          exact False.elim this
        | prodWait _ => exact False.elim hcur0
        | prodIssueA _ => exact False.elim hcur0
        | prodIssueB _ => exact False.elim hcur0
        | prodArrive _ => exact False.elim hcur0
  obtain ⟨hcur', hpi, hpw, hpia, hpib, hci, hcw, hcg, hocc, hgemmNew⟩ := hstate
  have hpArr : ∀ k sl, pArr cfg s' k sl = pArr cfg s k sl := fun k sl => by simp [pArr, hpi]
  have hpWait : ∀ k sl, pWait cfg s' k sl = pWait cfg s k sl := fun k sl => by simp [pWait, hpi, hpw]
  have hcArr : ∀ k sl, cArr cfg s' k sl = cArr cfg s k sl := fun k sl => by simp [cArr, hci]
  have hcWait : ∀ k sl, cWait cfg s' k sl = cWait cfg s k sl := fun k sl => by simp [cWait, hci, hcw]
  have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
  have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun sl => by simp [tmaBIssued, hpi, hpib]
  have hvFull : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
  have hvEmpty : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
  refine ⟨hcur', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro sl; rw [hvFull]; simpa [s', hmem] using inv.fullWords sl
  · intro sl; rw [hvEmpty]; simpa [s', hmem] using inv.emptyWords sl
  · intro sl k k'; rw [hpWait, hcArr]; exact inv.prodBehindCons sl k k'
  · intro sl k k'; rw [hcWait, hpArr]; exact inv.consBehindProd sl k k'
  · intro sl k'; rw [hcWait, hdelA]; exact inv.consBehindTmaA sl k'
  · intro sl k'; rw [hcWait, hdelB]; exact inv.consBehindTmaB sl k'
  · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
  · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
  · intro sl; rw [hissA, hdelA]; exact inv.pendACount sl
  · intro sl; rw [hissB, hdelB]; exact inv.pendBCount sl
  · intro o ho
    obtain ⟨hown, hval, ko, hlt, hAB⟩ := inv.pendShape o ho
    refine ⟨hown, hval, ko, hlt, ?_⟩
    rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
    · left; refine ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA]; exact hi, ?_⟩
      simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst
    · right; refine ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB]; exact hi, ?_⟩
      simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst
  · intro t; rw [htr]; exact inv.traceCompLeInit t
  · intro t; rw [htr]; exact inv.tracePending t
  · intro x hx
    simp only [s', List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact inv.histShape x hx
    · exact hocc
  · intro kc sl; rw [hconsCount, hcArr]; exact inv.consArrCount kc sl
  · intro d ko start hd
    simp only [s', getElem?_snoc_iff] at hd
    rcases hd with ⟨hlt, hd⟩ | ⟨_, hne⟩
    · obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko start hd
      exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
    · cases hne
  · intro d ko start hd
    simp only [s', getElem?_snoc_iff] at hd
    rcases hd with ⟨hlt, hd⟩ | ⟨_, hne⟩
    · obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko start hd
      exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
    · cases hne
  · intro idx ko hidx
    simp only [s', getElem?_snoc_iff] at hidx
    rcases hidx with (⟨_, hi⟩ | ⟨_, hne⟩) | (⟨_, hi⟩ | ⟨_, hne⟩)
    · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko (Or.inl hi)
      exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
    · cases hne
    · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko (Or.inr hi)
      exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
    · cases hne
  · intro pw kp ko hpw' kc
    simp only [s', getElem?_snoc_iff] at hpw'
    rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, hne⟩
    · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
      exact inv.prodWaitConsArrCount pw kp ko hpw' kc
    · cases hne
  · intro idx kc sl x hx his
    simp only [s', getElem?_snoc_iff] at hx
    rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
    · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
      obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
      exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
    · simp [isConsArr] at his
  · intro w kc ko hw e' he'
    simp only [s', getElem?_snoc_iff] at hw
    rcases hw with ⟨hlt, hw⟩ | ⟨_, hne⟩
    · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko hw e' he'
      exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
        ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
    · cases hne
  · intro sl e he; rw [hdelA] at he
    obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
    exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
  · intro sl e he; rw [hdelB] at he
    obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
    exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
  · intro d₁ d₂ ko s₁ s₂ h1 h2
    simp only [s', getElem?_snoc_iff] at h1 h2
    rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
    rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
    exact inv.delivAUnique d₁ d₂ ko s₁ s₂ h1 h2
  · intro d₁ d₂ ko s₁ s₂ h1 h2
    simp only [s', getElem?_snoc_iff] at h1 h2
    rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
    rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
    exact inv.delivBUnique d₁ d₂ ko s₁ s₂ h1 h2
  · intro g kc sl hg
    simp only [s', getElem?_snoc_iff] at hg
    rcases hg with ⟨hlt, hg⟩ | ⟨rfl, heq⟩
    · obtain ⟨ko, hltko, hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
      refine ⟨ko, hltko, hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
        by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
      rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
      · left; exact ⟨hcg kc hpg, by rw [hci]; exact hci'⟩
      · right
        have hlta := lt_length_of_getElem?_eq_some hxa
        exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
    · obtain ⟨ko, hltko, hsl, hci', hcw', hcg'⟩ := hgemmNew kc sl heq.symm
      obtain ⟨w, hw⟩ := inv.consWaitInHist kc hcw'
      rw [hci'] at hw
      have hltw := lt_length_of_getElem?_eq_some hw
      refine ⟨ko, hltko, hsl, ⟨w, hltw, by simpa [s', getElem?_snoc_lt hltw] using hw⟩, ?_,
        Or.inl ⟨hcg', by rw [hci]; exact hci'⟩⟩
      simp only [s', take_snoc_of_le (Nat.le_refl _), List.take_length]
      rw [inv.consArrCount kc sl, cArr, hci', ← hsl, uses_eq_div_of_slot]
  · intro h; rw [hpw] at h
    obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
    rw [hpi]
    exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
  · intro kc h; rw [hcw] at h
    obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
    rw [hci]
    exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩

/-! ### Preservation under `step.fire` -/

private theorem prodEmptyWait_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {k : Fin cfg.arriveCount} {ko : Nat}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodEmptyWaitEmission r k ko) mem pend v) :
    mem = s.mem ∧ pend = s.pending ∧ (ko / cfg.stages) * cfg.emptyWeight ≤ valEmpty cfg s (cfg.slot ko) := by
  have hev : cfg.prodEmptyWaitEmission r k ko = ⟨cfg.prodThread k, cfg.prodEmptyWaitEvent ko, .noValue⟩ := by
    cases h : cfg.prodEmptyWaitEmission r k ko with
    | mk a e d =>
      have h1 : a = cfg.prodThread k := congrArg Emission.actor h.symm
      have h2 : e = cfg.prodEmptyWaitEvent ko := by
        rw [← cfg.prodEmptyWaitEmission_event r k ko, h]
      have h3 : d = .noValue := congrArg Emission.data h.symm
      rw [h1, h2, h3]
  rw [hev] at hf
  cases hf with
  | wait _ _ _ _ _ old hread hen =>
    simp only [Machine.count?] at hread
    have hval := inv.emptyWords (cfg.slot ko)
    rw [hval, Option.some.injEq] at hread
    subst hread
    exact ⟨rfl, rfl, hen⟩

private theorem prodTmaA_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} {ko : Nat}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodTmaAEmission r ko) mem pend v) :
    mem = s.mem ∧ pend = ⟨cfg.prodLeader, cfg.tmaATransfer ko, s.history.length, none⟩ :: s.pending := by
  have hev : cfg.prodTmaAEmission r ko = ⟨cfg.prodLeader, .initiate (cfg.tmaATransfer ko), .noValue⟩ := by
    cases h : cfg.prodTmaAEmission r ko with
    | mk a e d =>
      have h1 : a = cfg.prodLeader := congrArg Emission.actor h.symm
      have h2 : e = .initiate (cfg.tmaATransfer ko) := by rw [← cfg.prodTmaAEmission_event r ko, h]
      have h3 : d = .noValue := congrArg Emission.data h.symm
      rw [h1, h2, h3]
  rw [hev] at hf
  cases hf with
  | initiate _ _ _ => exact ⟨rfl, rfl⟩

private theorem prodTmaB_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} {ko : Nat}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodTmaBEmission r ko) mem pend v) :
    mem = s.mem ∧ pend = ⟨cfg.prodLeader, cfg.tmaBTransfer ko, s.history.length, none⟩ :: s.pending := by
  have hev : cfg.prodTmaBEmission r ko = ⟨cfg.prodLeader, .initiate (cfg.tmaBTransfer ko), .noValue⟩ := by
    cases h : cfg.prodTmaBEmission r ko with
    | mk a e d =>
      have h1 : a = cfg.prodLeader := congrArg Emission.actor h.symm
      have h2 : e = .initiate (cfg.tmaBTransfer ko) := by rw [← cfg.prodTmaBEmission_event r ko, h]
      have h3 : d = .noValue := congrArg Emission.data h.symm
      rw [h1, h2, h3]
  rw [hev] at hf
  cases hf with
  | initiate _ _ _ => exact ⟨rfl, rfl⟩

private theorem prodFullArrive_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {k : Fin cfg.arriveCount} {ko : Nat}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodFullArriveEmission r k ko) mem pend v) :
    mem = cfg.cells.put s.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (valFull cfg s (cfg.slot ko) + 1)) ∧
    pend = s.pending := by
  have hev : cfg.prodFullArriveEmission r k ko = ⟨cfg.prodThread k, cfg.prodFullArriveEvent ko, .noValue⟩ := by
    cases h : cfg.prodFullArriveEmission r k ko with
    | mk a e d =>
      have h1 : a = cfg.prodThread k := congrArg Emission.actor h.symm
      have h2 : e = cfg.prodFullArriveEvent ko := by rw [← cfg.prodFullArriveEmission_event r k ko, h]
      have h3 : d = .noValue := congrArg Emission.data h.symm
      rw [h1, h2, h3]
  rw [hev] at hf
  cases hf with
  | bump _ _ old hread =>
    have hread' := hread rfl
    simp only [Machine.count?] at hread'
    have hval := inv.fullWords (cfg.slot ko)
    rw [hval, Option.some.injEq] at hread'
    subst hread'
    exact ⟨rfl, rfl⟩

private theorem consFullWait_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {kc : Fin cfg.arriveCount} {ko : Nat}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (ringLaunch cfg r) s.toMachine (cfg.consFullWaitEmission r kc ko) mem pend v) :
    mem = s.mem ∧ pend = s.pending ∧
      (ko / cfg.stages + 1) * cfg.fullWeight ≤ valFull cfg s (cfg.slot ko) := by
  have hev : cfg.consFullWaitEmission r kc ko = ⟨cfg.consThread kc, cfg.consFullWaitEvent ko, .noValue⟩ := by
    cases h : cfg.consFullWaitEmission r kc ko with
    | mk a e d =>
      have h1 : a = cfg.consThread kc := congrArg Emission.actor h.symm
      have h2 : e = cfg.consFullWaitEvent ko := by rw [← cfg.consFullWaitEmission_event r kc ko, h]
      have h3 : d = .noValue := congrArg Emission.data h.symm
      rw [h1, h2, h3]
  rw [hev] at hf
  cases hf with
  | wait _ _ _ _ _ old hread hen =>
    simp only [Machine.count?] at hread
    have hval := inv.fullWords (cfg.slot ko)
    rw [hval, Option.some.injEq] at hread
    subst hread
    exact ⟨rfl, rfl, hen⟩

private theorem consEmptyArrive_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {kc : Fin cfg.arriveCount} {ko : Nat}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (ringLaunch cfg r) s.toMachine (cfg.consEmptyArriveEmission r kc ko) mem pend v) :
    mem = cfg.cells.put s.mem (cfg.emptyBar (cfg.slot ko)) (.of .nat (valEmpty cfg s (cfg.slot ko) + 1)) ∧
    pend = s.pending := by
  have hev : cfg.consEmptyArriveEmission r kc ko = ⟨cfg.consThread kc, cfg.consEmptyArriveEvent ko, .noValue⟩ := by
    cases h : cfg.consEmptyArriveEmission r kc ko with
    | mk a e d =>
      have h1 : a = cfg.consThread kc := congrArg Emission.actor h.symm
      have h2 : e = cfg.consEmptyArriveEvent ko := by rw [← cfg.consEmptyArriveEmission_event r kc ko, h]
      have h3 : d = .noValue := congrArg Emission.data h.symm
      rw [h1, h2, h3]
  rw [hev] at hf
  cases hf with
  | bump _ _ old hread =>
    have hread' := hread rfl
    simp only [Machine.count?] at hread'
    have hval := inv.emptyWords (cfg.slot ko)
    rw [hval, Option.some.injEq] at hread'
    subst hread'
    exact ⟨rfl, rfl⟩

/-- Helper: trace `countP` for a non-initiate, non-complete issued event. -/
private theorem trace_nonTransfer_snoc {a : Agent} {e : Emission} {s : Config RingPC}
    (hni : ∀ t, e.event ≠ Event.initiate t) (hnc : ∀ t, e.event ≠ Event.complete t) (t : Transfer) :
    (s.history ++ [Occurrence.issued a e]).filterMap Occurrence.event? = s.trace ++ [(e.actor, e.event)] ∧
    ((s.history ++ [Occurrence.issued a e]).filterMap Occurrence.event?).countP (fun x => decide (x.2 = Event.initiate t)) =
      s.trace.countP (fun x => decide (x.2 = Event.initiate t)) ∧
    ((s.history ++ [Occurrence.issued a e]).filterMap Occurrence.event?).countP (fun x => decide (x.2 = Event.complete t)) =
      s.trace.countP (fun x => decide (x.2 = Event.complete t)) := by
  have hfm : (s.history ++ [Occurrence.issued a e]).filterMap Occurrence.event? = s.trace ++ [(e.actor, e.event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨hfm, ?_, ?_⟩
  · rw [hfm, List.countP_append]; simp [hni t]
  · rw [hfm, List.countP_append]; simp [hnc t]

/-- Disjointness between our 6 emission kinds (so `getElem?_snoc_iff` resolves cleanly). -/
private theorem prodEmptyWait_ne_tmaA {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodEmptyWaitEmission r k ko₁ ≠ cfg.prodTmaAEmission r ko₂ := by
  intro h; have := congrArg Emission.event h; simp [RingConfig.prodEmptyWaitEvent] at this

private theorem prodEmptyWait_ne_tmaB {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodEmptyWaitEmission r k ko₁ ≠ cfg.prodTmaBEmission r ko₂ := by
  intro h; have := congrArg Emission.event h; simp [RingConfig.prodEmptyWaitEvent] at this

private theorem prodFullArrive_ne_tmaA {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodFullArriveEmission r k ko₁ ≠ cfg.prodTmaAEmission r ko₂ := by
  intro h; have := congrArg Emission.event h; simp [RingConfig.prodFullArriveEvent] at this

private theorem prodFullArrive_ne_tmaB {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodFullArriveEmission r k ko₁ ≠ cfg.prodTmaBEmission r ko₂ := by
  intro h; have := congrArg Emission.event h; simp [RingConfig.prodFullArriveEvent] at this

private theorem prodFullArrive_ne_emptyWait {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k₁ k₂ : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodFullArriveEmission r k₁ ko₁ ≠ cfg.prodEmptyWaitEmission r k₂ ko₂ := by
  intro h; have := congrArg Emission.event h
  simp [RingConfig.prodFullArriveEvent, RingConfig.prodEmptyWaitEvent] at this

private theorem prodTmaA_ne_emptyWait {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodTmaAEmission r ko₁ ≠ cfg.prodEmptyWaitEmission r k ko₂ :=
  (prodEmptyWait_ne_tmaA k ko₂ ko₁).symm

private theorem prodTmaB_ne_emptyWait {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (k : Fin cfg.arriveCount) (ko₁ ko₂ : Nat) :
    cfg.prodTmaBEmission r ko₁ ≠ cfg.prodEmptyWaitEmission r k ko₂ :=
  (prodEmptyWait_ne_tmaB k ko₂ ko₁).symm

private theorem prodEmptyWait_inj_ko {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {k : Fin cfg.arriveCount} {ko₁ ko₂ : Nat}
    (h : cfg.prodEmptyWaitEmission r k ko₁ = cfg.prodEmptyWaitEmission r k ko₂) : ko₁ = ko₂ := by
  have he := congrArg Emission.event h
  simp only [RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent,
    Event.wait.injEq, Counter.word.injEq] at he
  have hsl := cfg.emptyBar_injective he.1
  have hmul : ko₁ / cfg.stages = ko₂ / cfg.stages :=
    Nat.eq_of_mul_eq_mul_right cfg.emptyWeight_pos he.2.2.1
  have h1 := slot_mul_eq (cfg := cfg) ko₁
  have h2 := slot_mul_eq (cfg := cfg) ko₂
  rw [hsl, hmul] at h1
  omega

private theorem consFullWait_inj_ko {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {kc : Fin cfg.arriveCount} {ko₁ ko₂ : Nat}
    (h : cfg.consFullWaitEmission r kc ko₁ = cfg.consFullWaitEmission r kc ko₂) : ko₁ = ko₂ := by
  have he := congrArg Emission.event h
  simp only [RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent,
    Event.wait.injEq, Counter.word.injEq] at he
  have hsl := cfg.fullBar_injective he.1
  have hmul : ko₁ / cfg.stages + 1 = ko₂ / cfg.stages + 1 :=
    Nat.eq_of_mul_eq_mul_right cfg.fullWeight_pos he.2.2.1
  have hmul' : ko₁ / cfg.stages = ko₂ / cfg.stages := by omega
  have h1 := slot_mul_eq (cfg := cfg) ko₁
  have h2 := slot_mul_eq (cfg := cfg) ko₂
  rw [hsl, hmul'] at h1
  omega

private theorem prodTmaA_inj_ko {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {ko₁ ko₂ : Nat} (h : cfg.prodTmaAEmission r ko₁ = cfg.prodTmaAEmission r ko₂) : ko₁ = ko₂ := by
  have he := congrArg Emission.event h
  simp only [RingConfig.prodTmaAEmission_event, Event.initiate.injEq] at he
  exact tmaATransfer_inj he

private theorem prodTmaB_inj_ko {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {ko₁ ko₂ : Nat} (h : cfg.prodTmaBEmission r ko₁ = cfg.prodTmaBEmission r ko₂) : ko₁ = ko₂ := by
  have he := congrArg Emission.event h
  simp only [RingConfig.prodTmaBEmission_event, Event.initiate.injEq] at he
  exact tmaBTransfer_inj he

private theorem prodTmaA_ne_tmaB {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (ko₁ ko₂ : Nat) : cfg.prodTmaAEmission r ko₁ ≠ cfg.prodTmaBEmission r ko₂ := by
  intro h
  have he := congrArg Emission.event h
  simp only [RingConfig.prodTmaAEmission_event, RingConfig.prodTmaBEmission_event, Event.initiate.injEq] at he
  exact tmaATransfer_ne_tmaBTransfer ko₁ ko₂ he

theorem RingInv.step_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → RingPC}
    {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (events : FireGroup (ringLaunch cfg r) a s.toMachine (h :: t) final values) :
    RingInv cfg r { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
  have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
    cases hp : cfg.findProd a with
    | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
    | none =>
      cases hc : cfg.findCons a with
      | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
      | none =>
        have hnone := inv.cursors.1 a hp hc
        rw [hnone] at atPC; cases atPC
  rcases hact with ⟨k₀, rfl⟩ | ⟨k₀, rfl⟩
  · -- Producer fire: 4 subcases from CursorShape
    have hcur0 := inv.cursors.2.1 k₀
    rw [atPC] at hcur0
    obtain ⟨rfl, hcases⟩ := hcur0
    obtain ⟨mem, pend, v, hfire, rfl, rfl⟩ := fireGroup_singleton events
    rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨hk0, ko, hltko, rfl, rfl⟩ |
      ⟨hk0, ko, hltko, rfl, rfl⟩ | ⟨ko, hltko, rfl, rfl⟩
    · -- Case P1: prodEmptyWait
      obtain ⟨rfl, rfl, hen⟩ := prodEmptyWait_fire inv hfire
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued (cfg.prodProg k₀) (cfg.prodEmptyWaitEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.prodProg k₀)
          (some (.ready (if k₀.val = 0 then .prodIssueA ko else .prodArrive ko))) }
      have hpi0 : pIter cfg s k₀ = ko := by unfold pIter; rw [atPC]; by_cases hz : k₀.val = 0 <;> simp [hz]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := by
        intro kp; by_cases hk : kp = k₀
        · subst hk; rw [hpi0]; unfold pIter; dsimp only [s']; rw [Function.update_self]; split_ifs <;> rfl
        · unfold pIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
      have hpw : ∀ kp, pPastWait cfg s' kp = if kp = k₀ then Bool.true else pPastWait cfg s kp := by
        intro kp; by_cases hk : kp = k₀
        · subst hk; simp only [↓reduceIte]; unfold pPastWait; dsimp only [s']; rw [Function.update_self]; split_ifs <;> rfl
        · unfold pPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]; simp [hk]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk; unfold pPastIssueA; dsimp only [s']
          rw [cfg.prodProg_leader] at atPC ⊢; rw [Function.update_self, atPC]; simp [RingConfig.leaderIdx]
        · unfold pPastIssueA; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
      have hpib : pPastIssueB cfg s' = pPastIssueB cfg s := by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk; unfold pPastIssueB; dsimp only [s']
          rw [cfg.prodProg_leader] at atPC ⊢; rw [Function.update_self, atPC]; simp [RingConfig.leaderIdx]
        · unfold pPastIssueB; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcg : ∀ kc, cPastGemm cfg s' kc = cPastGemm cfg s kc := fun kc => by
        unfold cPastGemm; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hcWait : ∀ kc sl, cWait cfg s' kc sl = cWait cfg s kc sl := fun kc sl => by simp [cWait, hci, hcw]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun sl => by simp [tmaBIssued, hpi, hpib]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hlock := emptyWait_lockstep inv (kp := k₀) (ko := ko)
        (by rw [pArr, hpi0, uses_eq_div_of_slot]) hen
      have htrN : ∀ t, (s'.trace.countP fun x => decide (x.2 = .initiate t)) =
          (s.trace.countP fun x => decide (x.2 = .initiate t)) ∧
          (s'.trace.countP fun x => decide (x.2 = .complete t)) =
          (s.trace.countP fun x => decide (x.2 = .complete t)) := fun t => by
        have h := trace_nonTransfer_snoc (a := cfg.prodProg k₀) (e := cfg.prodEmptyWaitEmission r k₀ ko)
          (s := s) (fun _ e => by simp [RingConfig.prodEmptyWaitEvent] at e)
          (fun _ e => by simp [RingConfig.prodEmptyWaitEvent] at e) t
        exact ⟨h.2.1, h.2.2⟩
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨fun b hb1 hb2 => ?_, fun kp => ?_, fun kc => ?_⟩
        · dsimp only [s']; rw [Function.update_of_ne (fun e => by subst e; simp at hb1)]
          exact inv.cursors.1 b hb1 hb2
        · by_cases hk : kp = k₀
          · subst hk; dsimp only [s']; rw [Function.update_self]; split_ifs with hz
            · exact ⟨hz, hltko⟩
            · exact hltko
          · dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
            exact inv.cursors.2.1 kp
        · dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
          exact inv.cursors.2.2 kc
      · intro sl; simpa [s', valFull, hpArr, hdelA, hdelB] using inv.fullWords sl
      · intro sl; simpa [s', valEmpty, hcArr] using inv.emptyWords sl
      · intro sl kp kc
        rw [hcArr]
        by_cases hk : kp = k₀
        · subst hk; unfold pWait; rw [hpi, hpi0, hpw]; simp only [↓reduceIte]
          by_cases hsl : cfg.slot ko = sl
          · subst hsl; rw [uses_eq_div_of_slot]; simp only [and_self, ↓reduceIte]; have := hlock kc; omega
          · simp only [hsl, and_false, ↓reduceIte, Nat.add_zero]
            have h1 := (pArr_le_pWait (s := s) kp sl).1
            have h2 := inv.prodBehindCons sl kp kc
            rw [pArr, hpi0] at h1; omega
        · have heq : pWait cfg s' kp sl = pWait cfg s kp sl := by
            unfold pWait; rw [hpi, hpw]; simp [hk]
          rw [heq]; exact inv.prodBehindCons sl kp kc
      · intro sl kp kc; rw [hcWait, hpArr]; exact inv.consBehindProd sl kp kc
      · intro sl kc; rw [hcWait, hdelA]; exact inv.consBehindTmaA sl kc
      · intro sl kc; rw [hcWait, hdelB]; exact inv.consBehindTmaB sl kc
      · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
      · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
      · intro sl; rw [hissA, hdelA]; exact inv.pendACount sl
      · intro sl; rw [hissB, hdelB]; exact inv.pendBCount sl
      · intro o ho
        obtain ⟨hown, hval, ko', hlt', hAB⟩ := inv.pendShape o ho
        refine ⟨hown, hval, ko', hlt', ?_⟩
        rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
        · left; exact ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
        · right; exact ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
      · intro t; rw [(htrN t).1, (htrN t).2]; exact inv.traceCompLeInit t
      · intro t; unfold Transfer.pending; rw [(htrN t).1, (htrN t).2]; exact inv.tracePending t
      · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact Or.inr (Or.inr (Or.inl ⟨k₀, ko, hltko, Or.inl rfl⟩))
      · intro kc sl; simp only [s', List.countP_append, List.countP_cons, List.countP_nil,
          isConsArr_prod, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hcArr]; exact inv.consArrCount kc sl
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
        rcases hi with (⟨_, hi⟩ | ⟨_, hne⟩) | (⟨_, hi⟩ | ⟨_, hne⟩)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection hne with _ he; exact absurd he.symm (prodEmptyWait_ne_tmaA k₀ ko ko')
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection hne with _ he; exact absurd he.symm (prodEmptyWait_ne_tmaB k₀ ko ko')
      · intro pw kp ko' hpw' kc
        simp only [s', getElem?_snoc_iff] at hpw'
        rcases hpw' with ⟨hlt, hpw'⟩ | ⟨rfl, heq⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
        · injection heq with ha he
          obtain rfl : kp = k₀ := cfg.prodProg_injective ha
          have hkoEq : ko' = ko := prodEmptyWait_inj_ko he
          rw [hkoEq]
          simp only [s', take_snoc_of_le (Nat.le_refl _), List.take_length]
          rw [inv.consArrCount kc (cfg.slot ko)]
          exact hlock kc
      · intro idx kc sl x hx his
        simp only [s', getElem?_snoc_iff] at hx
        rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
        · rw [isConsArr_prod] at his; cases his
      · intro w kc ko' hw e' he'
        simp only [s', getElem?_snoc_iff] at hw
        rcases hw with ⟨_, hw⟩ | ⟨_, hne⟩
        · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
        · injection hne with ha _; exact absurd ha.symm (cfg.prodProg_ne_consThread k₀ kc)
      · intro sl e he; rw [hdelA] at he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro sl e he; rw [hdelB] at he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro d₁ d₂ ko' s₁ s₂ h1 h2
        simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro d₁ d₂ ko' s₁ s₂ h1 h2
        simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro g kc sl hg
        simp only [s', getElem?_snoc_iff] at hg
        rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
        refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
        rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
        · left; exact ⟨by rw [hcg]; exact hpg, by rw [hci]; exact hci'⟩
        · right; have hlta := lt_length_of_getElem?_eq_some hxa
          exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
            by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
      · intro h
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk; rw [hpi, hpi0]
          refine ⟨s.history.length, ?_⟩
          simp only [s', cfg.prodProg_leader, getElem?_snoc_self]
        · rw [hpw, if_neg (Ne.symm hk)] at h
          obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
          rw [hpi]
          exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · intro kc h; rw [hcw] at h
        obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
        rw [hci]
        exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
    · -- Case P2: prodTmaA (leader only)
      obtain rfl : k₀ = cfg.leaderIdx := Fin.ext hk0
      obtain ⟨rfl, rfl⟩ := prodTmaA_fire hfire
      rw [cfg.prodProg_leader] at atPC ⊢
      set newO : Outstanding := ⟨cfg.prodLeader, cfg.tmaATransfer ko, s.history.length, none⟩
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued cfg.prodLeader (cfg.prodTmaAEmission r ko)],
        pending := newO :: s.pending,
        pc := Function.update s.pc cfg.prodLeader (some (.ready (.prodIssueB ko))) }
      have hpi0 : pIter cfg s cfg.leaderIdx = ko := by
        unfold pIter; rw [cfg.prodProg_leader, atPC]
      have hpw0 : pPastWait cfg s cfg.leaderIdx = Bool.true := by
        unfold pPastWait; rw [cfg.prodProg_leader, atPC]
      have hpia0 : pPastIssueA cfg s = Bool.false := by unfold pPastIssueA; rw [atPC]
      have hpib0 : pPastIssueB cfg s = Bool.false := by unfold pPastIssueB; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        by_cases hk : kp = cfg.leaderIdx
        · subst hk; rw [hpi0]; unfold pIter; rw [cfg.prodProg_leader]; dsimp only [s']; rw [Function.update_self]
        · unfold pIter; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
      have hpw : ∀ kp, pPastWait cfg s' kp = pPastWait cfg s kp := fun kp => by
        by_cases hk : kp = cfg.leaderIdx
        · subst hk; rw [hpw0]; unfold pPastWait; rw [cfg.prodProg_leader]; dsimp only [s']; rw [Function.update_self]
        · unfold pPastWait; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
      have hpia : pPastIssueA cfg s' = Bool.true := by
        unfold pPastIssueA; dsimp only [s']; rw [Function.update_self]
      have hpib : pPastIssueB cfg s' = Bool.false := by
        unfold pPastIssueB; dsimp only [s']; rw [Function.update_self]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hcg : ∀ kc, cPastGemm cfg s' kc = cPastGemm cfg s kc := fun kc => by
        unfold cPastGemm; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hpWait : ∀ kp sl, pWait cfg s' kp sl = pWait cfg s kp sl := fun kp sl => by simp [pWait, hpi, hpw]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hcWait : ∀ kc sl, cWait cfg s' kc sl = cWait cfg s kc sl := fun kc sl => by simp [cWait, hci, hcw]
      have hissA : ∀ sl, tmaAIssued cfg s' sl =
          tmaAIssued cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
        unfold tmaAIssued; rw [hpi, hpi0, hpia, hpia0]; simp
      have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun sl => by
        unfold tmaBIssued; rw [hpi, hpib, hpib0]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      -- Crucial: previous TMA A for slot (cfg.slot ko) has already delivered!
      have hdelA_eq : tmaADeliv cfg s (cfg.slot ko) = ko / cfg.stages := by
        have hle : tmaADeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages := by
          have h1 := inv.delivALeIssued (cfg.slot ko)
          unfold tmaAIssued at h1; rw [hpi0, hpia0, uses_eq_div_of_slot] at h1; simpa using h1
        have hge : ko / cfg.stages ≤ tmaADeliv cfg s (cfg.slot ko) := by
          have hpw_eq : pWait cfg s cfg.leaderIdx (cfg.slot ko) = ko / cfg.stages + 1 := by
            unfold pWait; rw [hpi0, hpw0, uses_eq_div_of_slot]; simp
          have h1 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
          have h2 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
          have h3 := inv.consBehindTmaA (cfg.slot ko) cfg.leaderIdx
          omega
        omega
      have hissA_eq : tmaAIssued cfg s (cfg.slot ko) = ko / cfg.stages := by
        unfold tmaAIssued; rw [hpi0, hpia0, uses_eq_div_of_slot]; simp
      have htr : s'.trace = s.trace ++ [(cfg.prodLeader, .initiate (cfg.tmaATransfer ko))] := by
        simp [s', Machine.trace, List.filterMap_append, Occurrence.event?, RingConfig.prodTmaAEmission_event]
        rfl
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨fun b hb1 hb2 => ?_, fun kp => ?_, fun kc => ?_⟩
        · dsimp only [s']
          have hne : b ≠ cfg.prodLeader := fun e => by
            subst e; rw [← cfg.prodProg_leader, cfg.findProd_prodProg] at hb1; cases hb1
          rw [Function.update_of_ne hne]
          exact inv.cursors.1 b hb1 hb2
        · by_cases hk : kp = cfg.leaderIdx
          · subst hk; dsimp only [s']; rw [cfg.prodProg_leader, Function.update_self]; exact ⟨rfl, hltko⟩
          · dsimp only [s']
            rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
            exact inv.cursors.2.1 kp
        · dsimp only [s']
          rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
          exact inv.cursors.2.2 kc
      · intro sl; simpa [s', valFull, hpArr, hdelA, hdelB] using inv.fullWords sl
      · intro sl; simpa [s', valEmpty, hcArr] using inv.emptyWords sl
      · intro sl kp kc; rw [hpWait, hcArr]; exact inv.prodBehindCons sl kp kc
      · intro sl kp kc; rw [hcWait, hpArr]; exact inv.consBehindProd sl kp kc
      · intro sl kc; rw [hcWait, hdelA]; exact inv.consBehindTmaA sl kc
      · intro sl kc; rw [hcWait, hdelB]; exact inv.consBehindTmaB sl kc
      · intro sl; rw [hdelA, hissA]; have := inv.delivALeIssued sl; split_ifs <;> omega
      · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
      · intro sl; simp only [s', newO, List.countP_cons, isPendA_tmaA]
        rw [hissA, hdelA, inv.pendACount sl]
        have := inv.delivALeIssued sl
        by_cases h : cfg.slot ko = sl <;> simp only [h, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte] <;> omega
      · intro sl; simp only [s', newO, List.countP_cons, isPendB_tmaA, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hissB, hdelB]; exact inv.pendBCount sl
      · intro o ho; simp only [s', List.mem_cons] at ho
        rcases ho with rfl | ho
        · refine ⟨rfl, rfl, ko, hltko, Or.inl ⟨rfl, by rw [hdelA, hdelA_eq], ?_, ?_⟩⟩
          · rw [hdelA, hissA]; simp [hdelA_eq, hissA_eq]
          · simp [s', newO]
        · obtain ⟨hown, hval, ko', hlt', hAB⟩ := inv.pendShape o ho
          refine ⟨hown, hval, ko', hlt', ?_⟩
          rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
          · have hne : cfg.slot ko ≠ cfg.slot ko' := by
              intro heq; rw [← heq, hdelA_eq, hissA_eq] at hi; omega
            left; exact ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA, if_neg hne]; exact hi,
              by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
          · right; exact ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB]; exact hi,
              by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
      · intro t; rw [htr, List.countP_append, List.countP_append]
        have := inv.traceCompLeInit t
        simp only [List.countP_cons, List.countP_nil, decide_eq_true_eq, reduceCtorEq, ↓reduceIte]
        split_ifs <;> omega
      · intro t; unfold Transfer.pending; rw [htr, List.countP_append, List.countP_append]
        have hle := inv.traceCompLeInit t
        have hpe := inv.tracePending t
        unfold Transfer.pending at hpe
        simp only [s', newO, List.countP_cons, List.countP_nil, decide_eq_true_eq, reduceCtorEq, Event.initiate.injEq, ↓reduceIte]
        by_cases ht : cfg.tmaATransfer ko = t <;> simp only [ht, ↓reduceIte] <;> omega
      · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨ko, hltko, Or.inl rfl⟩)))
      · intro kc sl
        simp only [s', List.countP_append, List.countP_cons, List.countP_nil]
        have hca : isConsArr cfg kc sl (.issued cfg.prodLeader (cfg.prodTmaAEmission r ko)) = Bool.false := by
          rw [← cfg.prodProg_leader]; exact isConsArr_prod kc sl cfg.leaderIdx _
        rw [hca]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hcArr kc sl]; exact inv.consArrCount kc sl
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
        rcases hi with (⟨_, hi⟩ | ⟨rfl, heq⟩) | (⟨_, hi⟩ | ⟨_, heq⟩)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with _ he
          obtain rfl : ko' = ko := prodTmaA_inj_ko he
          obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist hpw0
          rw [hpi0] at hpw'
          have hlt := lt_length_of_getElem?_eq_some hpw'
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt hlt] using hpw'⟩
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with _ he; exact absurd he.symm (prodTmaA_ne_tmaB ko ko')
      · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
        rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, heq⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
        · injection heq with _ he; exact absurd he.symm (prodTmaA_ne_emptyWait kp ko ko')
      · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
        rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
        · rw [← cfg.prodProg_leader, isConsArr_prod] at his; cases his
      · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
        rcases hw with ⟨_, hw⟩ | ⟨_, heq⟩
        · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
        · injection heq with ha _; rw [← cfg.prodProg_leader] at ha
          exact absurd ha.symm (cfg.prodProg_ne_consThread cfg.leaderIdx kc)
      · intro sl e he; rw [hdelA] at he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro sl e he; rw [hdelB] at he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
        rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
        refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
        rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
        · left; exact ⟨by rw [hcg]; exact hpg, by rw [hci]; exact hci'⟩
        · right; have hlta := lt_length_of_getElem?_eq_some hxa
          exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
            by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
      · intro h; rw [hpw] at h
        obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
        rw [hpi]
        exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · intro kc h; rw [hcw] at h
        obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
        rw [hci]
        exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
    · -- Case P3: prodTmaB (leader only)
      obtain rfl : k₀ = cfg.leaderIdx := Fin.ext hk0
      obtain ⟨rfl, rfl⟩ := prodTmaB_fire hfire
      rw [cfg.prodProg_leader] at atPC ⊢
      set newO : Outstanding := ⟨cfg.prodLeader, cfg.tmaBTransfer ko, s.history.length, none⟩
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued cfg.prodLeader (cfg.prodTmaBEmission r ko)],
        pending := newO :: s.pending,
        pc := Function.update s.pc cfg.prodLeader (some (.ready (.prodArrive ko))) }
      have hpi0 : pIter cfg s cfg.leaderIdx = ko := by
        unfold pIter; rw [cfg.prodProg_leader, atPC]
      have hpw0 : pPastWait cfg s cfg.leaderIdx = Bool.true := by
        unfold pPastWait; rw [cfg.prodProg_leader, atPC]; rfl
      have hpia0 : pPastIssueA cfg s = Bool.true := by unfold pPastIssueA; rw [atPC]
      have hpib0 : pPastIssueB cfg s = Bool.false := by unfold pPastIssueB; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        by_cases hk : kp = cfg.leaderIdx
        · subst hk; rw [hpi0]; unfold pIter; rw [cfg.prodProg_leader]; dsimp only [s']; rw [Function.update_self]
        · unfold pIter; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
      have hpw : ∀ kp, pPastWait cfg s' kp = pPastWait cfg s kp := fun kp => by
        by_cases hk : kp = cfg.leaderIdx
        · subst hk; rw [hpw0]; unfold pPastWait; rw [cfg.prodProg_leader]; dsimp only [s']; rw [Function.update_self]
        · unfold pPastWait; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
      have hpia : pPastIssueA cfg s' = Bool.true := by
        unfold pPastIssueA; dsimp only [s']; rw [Function.update_self]
      have hpib : pPastIssueB cfg s' = Bool.true := by
        unfold pPastIssueB; dsimp only [s']; rw [Function.update_self]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hcg : ∀ kc, cPastGemm cfg s' kc = cPastGemm cfg s kc := fun kc => by
        unfold cPastGemm; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hpWait : ∀ kp sl, pWait cfg s' kp sl = pWait cfg s kp sl := fun kp sl => by simp [pWait, hpi, hpw]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hcWait : ∀ kc sl, cWait cfg s' kc sl = cWait cfg s kc sl := fun kc sl => by simp [cWait, hci, hcw]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by
        unfold tmaAIssued; rw [hpi, hpia, hpia0]
      have hissB : ∀ sl, tmaBIssued cfg s' sl =
          tmaBIssued cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
        unfold tmaBIssued; rw [hpi, hpi0, hpib, hpib0]; simp
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hdelB_eq : tmaBDeliv cfg s (cfg.slot ko) = ko / cfg.stages := by
        have hle : tmaBDeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages := by
          have h1 := inv.delivBLeIssued (cfg.slot ko)
          unfold tmaBIssued at h1; rw [hpi0, hpib0, uses_eq_div_of_slot] at h1; simpa using h1
        have hge : ko / cfg.stages ≤ tmaBDeliv cfg s (cfg.slot ko) := by
          have hpw_eq : pWait cfg s cfg.leaderIdx (cfg.slot ko) = ko / cfg.stages + 1 := by
            unfold pWait; rw [hpi0, hpw0, uses_eq_div_of_slot]; simp
          have h1 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
          have h2 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
          have h3 := inv.consBehindTmaB (cfg.slot ko) cfg.leaderIdx
          omega
        omega
      have hissB_eq : tmaBIssued cfg s (cfg.slot ko) = ko / cfg.stages := by
        unfold tmaBIssued; rw [hpi0, hpib0, uses_eq_div_of_slot]; simp
      have htr : s'.trace = s.trace ++ [(cfg.prodLeader, .initiate (cfg.tmaBTransfer ko))] := by
        simp [s', Machine.trace, List.filterMap_append, Occurrence.event?, RingConfig.prodTmaBEmission_event]
        rfl
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨fun b hb1 hb2 => ?_, fun kp => ?_, fun kc => ?_⟩
        · dsimp only [s']
          have hne : b ≠ cfg.prodLeader := fun e => by
            subst e; rw [← cfg.prodProg_leader, cfg.findProd_prodProg] at hb1; cases hb1
          rw [Function.update_of_ne hne]
          exact inv.cursors.1 b hb1 hb2
        · by_cases hk : kp = cfg.leaderIdx
          · subst hk; dsimp only [s']; rw [cfg.prodProg_leader, Function.update_self]; exact hltko
          · dsimp only [s']
            rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
            exact inv.cursors.2.1 kp
        · dsimp only [s']
          rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
          exact inv.cursors.2.2 kc
      · intro sl; simpa [s', valFull, hpArr, hdelA, hdelB] using inv.fullWords sl
      · intro sl; simpa [s', valEmpty, hcArr] using inv.emptyWords sl
      · intro sl kp kc; rw [hpWait, hcArr]; exact inv.prodBehindCons sl kp kc
      · intro sl kp kc; rw [hcWait, hpArr]; exact inv.consBehindProd sl kp kc
      · intro sl kc; rw [hcWait, hdelA]; exact inv.consBehindTmaA sl kc
      · intro sl kc; rw [hcWait, hdelB]; exact inv.consBehindTmaB sl kc
      · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
      · intro sl; rw [hdelB, hissB]; have := inv.delivBLeIssued sl; split_ifs <;> omega
      · intro sl; simp only [s', newO, List.countP_cons, isPendA_tmaB, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hissA, hdelA]; exact inv.pendACount sl
      · intro sl; simp only [s', newO, List.countP_cons, isPendB_tmaB]
        rw [hissB, hdelB, inv.pendBCount sl]
        have := inv.delivBLeIssued sl
        by_cases h : cfg.slot ko = sl <;> simp only [h, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte] <;> omega
      · intro o ho; simp only [s', List.mem_cons] at ho
        rcases ho with rfl | ho
        · refine ⟨rfl, rfl, ko, hltko, Or.inr ⟨rfl, by rw [hdelB, hdelB_eq], ?_, ?_⟩⟩
          · rw [hdelB, hissB]; simp [hdelB_eq, hissB_eq]
          · simp [s', newO]
        · obtain ⟨hown, hval, ko', hlt', hAB⟩ := inv.pendShape o ho
          refine ⟨hown, hval, ko', hlt', ?_⟩
          rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
          · left; exact ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA]; exact hi,
              by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
          · have hne : cfg.slot ko ≠ cfg.slot ko' := by
              intro heq; rw [← heq, hdelB_eq, hissB_eq] at hi; omega
            right; exact ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB, if_neg hne]; exact hi,
              by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
      · intro t; rw [htr, List.countP_append, List.countP_append]
        have := inv.traceCompLeInit t
        simp only [List.countP_cons, List.countP_nil, decide_eq_true_eq, reduceCtorEq, ↓reduceIte]
        split_ifs <;> omega
      · intro t; unfold Transfer.pending; rw [htr, List.countP_append, List.countP_append]
        have hle := inv.traceCompLeInit t
        have hpe := inv.tracePending t
        unfold Transfer.pending at hpe
        simp only [s', newO, List.countP_cons, List.countP_nil, decide_eq_true_eq, reduceCtorEq, Event.initiate.injEq, ↓reduceIte]
        by_cases ht : cfg.tmaBTransfer ko = t <;> simp only [ht, ↓reduceIte] <;> omega
      · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨ko, hltko, Or.inr rfl⟩)))
      · intro kc sl
        simp only [s', List.countP_append, List.countP_cons, List.countP_nil]
        have hca : isConsArr cfg kc sl (.issued cfg.prodLeader (cfg.prodTmaBEmission r ko)) = Bool.false := by
          rw [← cfg.prodProg_leader]; exact isConsArr_prod kc sl cfg.leaderIdx _
        rw [hca]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hcArr kc sl]; exact inv.consArrCount kc sl
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
        rcases hi with (⟨_, hi⟩ | ⟨_, heq⟩) | (⟨_, hi⟩ | ⟨rfl, heq⟩)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with _ he; exact absurd he (prodTmaA_ne_tmaB ko' ko)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with _ he
          obtain rfl : ko' = ko := prodTmaB_inj_ko he
          obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist hpw0
          rw [hpi0] at hpw'
          have hlt := lt_length_of_getElem?_eq_some hpw'
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt hlt] using hpw'⟩
      · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
        rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, heq⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
        · injection heq with _ he; exact absurd he.symm (prodTmaB_ne_emptyWait kp ko ko')
      · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
        rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
        · rw [← cfg.prodProg_leader, isConsArr_prod] at his; cases his
      · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
        rcases hw with ⟨_, hw⟩ | ⟨_, heq⟩
        · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
        · injection heq with ha _; rw [← cfg.prodProg_leader] at ha
          exact absurd ha.symm (cfg.prodProg_ne_consThread cfg.leaderIdx kc)
      · intro sl e he; rw [hdelA] at he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro sl e he; rw [hdelB] at he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
        rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
        refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
        rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
        · left; exact ⟨by rw [hcg]; exact hpg, by rw [hci]; exact hci'⟩
        · right; have hlta := lt_length_of_getElem?_eq_some hxa
          exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
            by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
      · intro h; rw [hpw] at h
        obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
        rw [hpi]
        exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · intro kc h; rw [hcw] at h
        obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
        rw [hci]
        exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
    · -- Case P4: prodFullArrive
      obtain ⟨rfl, rfl⟩ := prodFullArrive_fire inv hfire
      set s' : Config RingPC := {
        mem := cfg.cells.put s.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (valFull cfg s (cfg.slot ko) + 1)),
        history := s.history ++ [.issued (cfg.prodProg k₀) (cfg.prodFullArriveEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.prodProg k₀) (some (.ready (.prodWait (ko + 1)))) }
      have hpi0 : pIter cfg s k₀ = ko := by unfold pIter; rw [atPC]; simp
      have hpw0 : pPastWait cfg s k₀ = Bool.true := by unfold pPastWait; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = if kp = k₀ then ko + 1 else pIter cfg s kp := fun kp => by
        by_cases hk : kp = k₀
        · subst hk; unfold pIter; dsimp only [s']; rw [Function.update_self]; simp
        · unfold pIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]; simp [hk]
      have hpw : ∀ kp, pPastWait cfg s' kp = if kp = k₀ then Bool.false else pPastWait cfg s kp := fun kp => by
        by_cases hk : kp = k₀
        · subst hk; unfold pPastWait; dsimp only [s']; rw [Function.update_self]; simp
        · unfold pPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]; simp [hk]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcg : ∀ kc, cPastGemm cfg s' kc = cPastGemm cfg s kc := fun kc => by
        unfold cPastGemm; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl =
          if kp = k₀ then pArr cfg s kp sl + (if cfg.slot ko = sl then 1 else 0) else pArr cfg s kp sl := fun kp sl => by
        by_cases hk : kp = k₀
        · subst hk; simp only [pArr, hpi, ↓reduceIte, hpi0, uses_succ_eq]
        · simp only [pArr, hpi, hk, ↓reduceIte]
      have hpWait : ∀ kp sl, pWait cfg s' kp sl = pWait cfg s kp sl := fun kp sl => by
        by_cases hk : kp = k₀
        · subst hk; unfold pWait; rw [hpi, hpw, if_pos rfl, if_pos rfl, hpi0, hpw0, uses_succ_eq]; simp
        · unfold pWait; rw [hpi, hpw, if_neg hk, if_neg hk]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk
          have hpia0 : pPastIssueA cfg s = Bool.true := by
            unfold pPastIssueA; rw [← cfg.prodProg_leader, atPC]
          have hpia' : pPastIssueA cfg s' = Bool.false := by
            unfold pPastIssueA; dsimp only [s']; rw [← cfg.prodProg_leader, Function.update_self]
          unfold tmaAIssued; rw [hpi, if_pos rfl, hpi0, hpia', hpia0, uses_succ_eq]; simp
        · have hpia' : pPastIssueA cfg s' = pPastIssueA cfg s := by
            unfold pPastIssueA; dsimp only [s']
            rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
          unfold tmaAIssued; rw [hpi, if_neg (Ne.symm hk), hpia']
      have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun sl => by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk
          have hpib0 : pPastIssueB cfg s = Bool.true := by
            unfold pPastIssueB; rw [← cfg.prodProg_leader, atPC]
          have hpib' : pPastIssueB cfg s' = Bool.false := by
            unfold pPastIssueB; dsimp only [s']; rw [← cfg.prodProg_leader, Function.update_self]
          unfold tmaBIssued; rw [hpi, if_pos rfl, hpi0, hpib', hpib0, uses_succ_eq]; simp
        · have hpib' : pPastIssueB cfg s' = pPastIssueB cfg s := by
            unfold pPastIssueB; dsimp only [s']
            rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
          unfold tmaBIssued; rw [hpi, if_neg (Ne.symm hk), hpib']
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hcWait : ∀ kc sl, cWait cfg s' kc sl = cWait cfg s kc sl := fun kc sl => by simp [cWait, hci, hcw]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hvFull : ∀ sl, valFull cfg s' sl = valFull cfg s sl + if sl = cfg.slot ko then 1 else 0 := fun sl => by
        unfold valFull; rw [hdelA, hdelB]
        by_cases hsl : sl = cfg.slot ko
        · subst hsl
          have hfn : (fun kp => pArr cfg s' kp (cfg.slot ko)) =
              Function.update (fun kp => pArr cfg s kp (cfg.slot ko)) k₀ (pArr cfg s k₀ (cfg.slot ko) + 1) := by
            funext kp; by_cases hk : kp = k₀ <;> simp [hpArr, hk, Function.update]
          rw [hfn, fin_sum_update_succ]; simp; omega
        · have hfn : (fun kp => pArr cfg s' kp sl) = (fun kp => pArr cfg s kp sl) := by
            funext kp; by_cases hk : kp = k₀ <;> simp [hpArr, hk, Ne.symm hsl]
          rw [hfn]; simp [hsl]
      have htrN : ∀ t, (s'.trace.countP fun x => decide (x.2 = .initiate t)) =
          (s.trace.countP fun x => decide (x.2 = .initiate t)) ∧
          (s'.trace.countP fun x => decide (x.2 = .complete t)) =
          (s.trace.countP fun x => decide (x.2 = .complete t)) := fun t => by
        have h := trace_nonTransfer_snoc (a := cfg.prodProg k₀) (e := cfg.prodFullArriveEmission r k₀ ko)
          (s := s) (fun _ e => by simp [RingConfig.prodFullArriveEvent] at e)
          (fun _ e => by simp [RingConfig.prodFullArriveEvent] at e) t
        exact ⟨h.2.1, h.2.2⟩
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨fun b hb1 hb2 => ?_, fun kp => ?_, fun kc => ?_⟩
        · dsimp only [s']; rw [Function.update_of_ne (fun e => by subst e; simp at hb1)]
          exact inv.cursors.1 b hb1 hb2
        · by_cases hk : kp = k₀
          · subst hk; dsimp only [s']; rw [Function.update_self]; omega
          · dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
            exact inv.cursors.2.1 kp
        · dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
          exact inv.cursors.2.2 kc
      · intro sl; rw [hvFull]; dsimp only [s']
        by_cases hsl : sl = cfg.slot ko
        · subst hsl; rw [cfg.cells.read_same]; simp
        · rw [cfg.cells.read_other _ _ _ _ (fun e => hsl (cfg.fullBar_injective e)), if_neg hsl, Nat.add_zero]
          exact inv.fullWords sl
      · intro sl; dsimp only [s']
        rw [cfg.cells.read_other _ _ _ _ (cfg.fullBar_ne_emptyBar _ _).symm]
        have hv : valEmpty cfg s' sl = valEmpty cfg s sl := by simp [valEmpty, hcArr]
        rw [hv]; exact inv.emptyWords sl
      · intro sl kp kc; rw [hpWait, hcArr]; exact inv.prodBehindCons sl kp kc
      · intro sl kp kc; rw [hcWait, hpArr]
        have := inv.consBehindProd sl kp kc; split_ifs <;> omega
      · intro sl kc; rw [hcWait, hdelA]; exact inv.consBehindTmaA sl kc
      · intro sl kc; rw [hcWait, hdelB]; exact inv.consBehindTmaB sl kc
      · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
      · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
      · intro sl; rw [hissA, hdelA]; exact inv.pendACount sl
      · intro sl; rw [hissB, hdelB]; exact inv.pendBCount sl
      · intro o ho
        obtain ⟨hown, hval, ko', hlt', hAB⟩ := inv.pendShape o ho
        refine ⟨hown, hval, ko', hlt', ?_⟩
        rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
        · left; exact ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
        · right; exact ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
      · intro t; rw [(htrN t).1, (htrN t).2]; exact inv.traceCompLeInit t
      · intro t; unfold Transfer.pending; rw [(htrN t).1, (htrN t).2]; exact inv.tracePending t
      · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact Or.inr (Or.inr (Or.inl ⟨k₀, ko, hltko, Or.inr rfl⟩))
      · intro kc sl; simp only [s', List.countP_append, List.countP_cons, List.countP_nil,
          isConsArr_prod, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hcArr]; exact inv.consArrCount kc sl
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
        rcases hi with (⟨_, hi⟩ | ⟨_, heq⟩) | (⟨_, hi⟩ | ⟨_, heq⟩)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with _ he; exact absurd he.symm (prodFullArrive_ne_tmaA k₀ ko ko')
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with _ he; exact absurd he.symm (prodFullArrive_ne_tmaB k₀ ko ko')
      · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
        rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, heq⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
        · injection heq with _ he; exact absurd he.symm (prodFullArrive_ne_emptyWait k₀ kp ko ko')
      · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
        rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
        · rw [isConsArr_prod] at his; cases his
      · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
        rcases hw with ⟨_, hw⟩ | ⟨_, heq⟩
        · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
        · injection heq with ha _; exact absurd ha.symm (cfg.prodProg_ne_consThread k₀ kc)
      · intro sl e he; rw [hdelA] at he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro sl e he; rw [hdelB] at he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
        rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
        refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
        rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
        · left; exact ⟨by rw [hcg]; exact hpg, by rw [hci]; exact hci'⟩
        · right; have hlta := lt_length_of_getElem?_eq_some hxa
          exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
            by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
      · intro h
        by_cases hk : cfg.leaderIdx = k₀
        · rw [hpw, if_pos hk] at h; cases h
        · rw [hpw, if_neg hk] at h
          obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
          rw [hpi, if_neg hk]
          exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · intro kc h; rw [hcw] at h
        obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
        rw [hci]
        exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
  · -- Consumer fire: 2 subcases from CursorShape
    have hcur0 := inv.cursors.2.2 k₀
    rw [atPC] at hcur0
    obtain ⟨rfl, hcases⟩ := hcur0
    obtain ⟨mem, pend, v, hfire, rfl, rfl⟩ := fireGroup_singleton events
    rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨ko, hltko, rfl, rfl⟩
    · -- Case C1: consFullWait
      obtain ⟨rfl, rfl, hen⟩ := consFullWait_fire inv hfire
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued (cfg.consThread k₀) (cfg.consFullWaitEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.consThread k₀) (some (.ready (.consGemm ko))) }
      have hci0 : cIter cfg s k₀ = ko := by unfold cIter; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        unfold pIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hpw : ∀ kp, pPastWait cfg s' kp = pPastWait cfg s kp := fun kp => by
        unfold pPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        unfold pPastIssueA; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hpib : pPastIssueB cfg s' = pPastIssueB cfg s := by
        unfold pPastIssueB; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; rw [hci0]; unfold cIter; dsimp only [s']; rw [Function.update_self]
        · unfold cIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      have hcw : ∀ kc, cPastWait cfg s' kc = if kc = k₀ then Bool.true else cPastWait cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cPastWait; dsimp only [s']; rw [Function.update_self]; simp
        · unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hcg : ∀ kc, cPastGemm cfg s' kc = cPastGemm cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cPastGemm; dsimp only [s']; rw [Function.update_self, atPC]
        · unfold cPastGemm; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hpWait : ∀ kp sl, pWait cfg s' kp sl = pWait cfg s kp sl := fun kp sl => by simp [pWait, hpi, hpw]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun sl => by simp [tmaBIssued, hpi, hpib]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hlock := fullWait_lockstep inv (kc := k₀) (ko := ko)
        (by rw [cArr, hci0, uses_eq_div_of_slot]) hen
      have htrN : ∀ t, (s'.trace.countP fun x => decide (x.2 = .initiate t)) =
          (s.trace.countP fun x => decide (x.2 = .initiate t)) ∧
          (s'.trace.countP fun x => decide (x.2 = .complete t)) =
          (s.trace.countP fun x => decide (x.2 = .complete t)) := fun t => by
        have h := trace_nonTransfer_snoc (a := cfg.consThread k₀) (e := cfg.consFullWaitEmission r k₀ ko)
          (s := s) (fun _ e => by simp [RingConfig.consFullWaitEvent] at e)
          (fun _ e => by simp [RingConfig.consFullWaitEvent] at e) t
        exact ⟨h.2.1, h.2.2⟩
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨fun b hb1 hb2 => ?_, fun kp => ?_, fun kc => ?_⟩
        · dsimp only [s']; rw [Function.update_of_ne (fun e => by subst e; simp at hb2)]
          exact inv.cursors.1 b hb1 hb2
        · dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
          exact inv.cursors.2.1 kp
        · by_cases hk : kc = k₀
          · subst hk; dsimp only [s']; rw [Function.update_self]; exact hltko
          · dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
            exact inv.cursors.2.2 kc
      · intro sl; simpa [s', valFull, hpArr, hdelA, hdelB] using inv.fullWords sl
      · intro sl; simpa [s', valEmpty, hcArr] using inv.emptyWords sl
      · intro sl kp kc; rw [hpWait, hcArr]; exact inv.prodBehindCons sl kp kc
      · intro sl kp kc
        rw [hpArr]
        by_cases hk : kc = k₀
        · subst hk; unfold cWait; rw [hci, hci0, hcw]; simp only [↓reduceIte]
          by_cases hsl : cfg.slot ko = sl
          · subst hsl; rw [uses_eq_div_of_slot]; simp only [and_self, ↓reduceIte]; exact hlock.1 kp
          · simp only [hsl, and_false, ↓reduceIte, Nat.add_zero]
            have h1 := (cArr_le_cWait (s := s) kc sl).1
            have h2 := inv.consBehindProd sl kp kc
            rw [cArr, hci0] at h1; omega
        · have heq : cWait cfg s' kc sl = cWait cfg s kc sl := by
            unfold cWait; rw [hci, hcw]; simp [hk]
          rw [heq]; exact inv.consBehindProd sl kp kc
      · intro sl kc
        rw [hdelA]
        by_cases hk : kc = k₀
        · subst hk; unfold cWait; rw [hci, hci0, hcw]; simp only [↓reduceIte]
          by_cases hsl : cfg.slot ko = sl
          · subst hsl; rw [uses_eq_div_of_slot]; simp only [and_self, ↓reduceIte]; exact hlock.2.1
          · simp only [hsl, and_false, ↓reduceIte, Nat.add_zero]
            have h1 := (cArr_le_cWait (s := s) kc sl).1
            have h2 := inv.consBehindTmaA sl kc
            rw [cArr, hci0] at h1; omega
        · have heq : cWait cfg s' kc sl = cWait cfg s kc sl := by
            unfold cWait; rw [hci, hcw]; simp [hk]
          rw [heq]; exact inv.consBehindTmaA sl kc
      · intro sl kc
        rw [hdelB]
        by_cases hk : kc = k₀
        · subst hk; unfold cWait; rw [hci, hci0, hcw]; simp only [↓reduceIte]
          by_cases hsl : cfg.slot ko = sl
          · subst hsl; rw [uses_eq_div_of_slot]; simp only [and_self, ↓reduceIte]; exact hlock.2.2
          · simp only [hsl, and_false, ↓reduceIte, Nat.add_zero]
            have h1 := (cArr_le_cWait (s := s) kc sl).1
            have h2 := inv.consBehindTmaB sl kc
            rw [cArr, hci0] at h1; omega
        · have heq : cWait cfg s' kc sl = cWait cfg s kc sl := by
            unfold cWait; rw [hci, hcw]; simp [hk]
          rw [heq]; exact inv.consBehindTmaB sl kc
      · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
      · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
      · intro sl; rw [hissA, hdelA]; exact inv.pendACount sl
      · intro sl; rw [hissB, hdelB]; exact inv.pendBCount sl
      · intro o ho
        obtain ⟨hown, hval, ko', hlt', hAB⟩ := inv.pendShape o ho
        refine ⟨hown, hval, ko', hlt', ?_⟩
        rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
        · left; exact ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
        · right; exact ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
      · intro t; rw [(htrN t).1, (htrN t).2]; exact inv.traceCompLeInit t
      · intro t; unfold Transfer.pending; rw [(htrN t).1, (htrN t).2]; exact inv.tracePending t
      · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact or5_last (Or.inl ⟨k₀, ko, hltko, Or.inl rfl⟩)
      · intro kc sl; simp only [s', List.countP_append, List.countP_cons, List.countP_nil,
          isConsArr_consWait, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [hcArr]; exact inv.consArrCount kc sl
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
        rcases hi with (⟨_, hi⟩ | ⟨_, heq⟩) | (⟨_, hi⟩ | ⟨_, heq⟩)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with ha _; rw [← cfg.prodProg_leader] at ha
          exact absurd ha (cfg.prodProg_ne_consThread cfg.leaderIdx k₀)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with ha _; rw [← cfg.prodProg_leader] at ha
          exact absurd ha (cfg.prodProg_ne_consThread cfg.leaderIdx k₀)
      · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
        rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, heq⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
        · injection heq with ha _; exact absurd ha (cfg.prodProg_ne_consThread kp k₀)
      · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
        rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
        · rw [isConsArr_consWait] at his; cases his
      · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
        rcases hw with ⟨_, hw⟩ | ⟨rfl, heq⟩
        · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
        · injection heq with ha he
          obtain rfl : kc = k₀ := cfg.consThread_injective ha
          have hkoEq : ko' = ko := consFullWait_inj_ko he
          rw [hkoEq] at he' ⊢
          obtain ⟨dA, sA, hdA⟩ := inv.delivAExists (cfg.slot ko) e' (by have := hlock.2.1; omega)
          obtain ⟨dB, sB, hdB⟩ := inv.delivBExists (cfg.slot ko) e' (by have := hlock.2.2; omega)
          have hltA := lt_length_of_getElem?_eq_some hdA
          have hltB := lt_length_of_getElem?_eq_some hdB
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt hltA] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt hltB] using hdB⟩⟩
      · intro sl e he; rw [hdelA] at he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro sl e he; rw [hdelB] at he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
        rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
        refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
        rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
        · left; exact ⟨by rw [hcg]; exact hpg, by rw [hci]; exact hci'⟩
        · right; have hlta := lt_length_of_getElem?_eq_some hxa
          exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
            by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
      · intro h; rw [hpw] at h
        obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
        rw [hpi]
        exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · intro kc h
        by_cases hk : kc = k₀
        · subst hk; rw [hci, hci0]
          exact ⟨s.history.length, by simp [s']⟩
        · rw [hcw, if_neg hk] at h
          obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
          rw [hci]
          exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
    · -- Case C2: consEmptyArrive
      obtain ⟨rfl, rfl⟩ := consEmptyArrive_fire inv hfire
      set s' : Config RingPC := {
        mem := cfg.cells.put s.mem (cfg.emptyBar (cfg.slot ko)) (.of .nat (valEmpty cfg s (cfg.slot ko) + 1)),
        history := s.history ++ [.issued (cfg.consThread k₀) (cfg.consEmptyArriveEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.consThread k₀) (some (.ready (.consWait (ko + 1)))) }
      have hci0 : cIter cfg s k₀ = ko := by unfold cIter; rw [atPC]; simp
      have hcw0 : cPastWait cfg s k₀ = Bool.true := by unfold cPastWait; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        unfold pIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hpw : ∀ kp, pPastWait cfg s' kp = pPastWait cfg s kp := fun kp => by
        unfold pPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        unfold pPastIssueA; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hpib : pPastIssueB cfg s' = pPastIssueB cfg s := by
        unfold pPastIssueB; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hci : ∀ kc, cIter cfg s' kc = if kc = k₀ then ko + 1 else cIter cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cIter; dsimp only [s']; rw [Function.update_self]; simp
        · unfold cIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hcw : ∀ kc, cPastWait cfg s' kc = if kc = k₀ then Bool.false else cPastWait cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cPastWait; dsimp only [s']; rw [Function.update_self]; simp
        · unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hcg : ∀ kc, cPastGemm cfg s' kc = if kc = k₀ then Bool.false else cPastGemm cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cPastGemm; dsimp only [s']; rw [Function.update_self]; simp
        · unfold cPastGemm; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hpWait : ∀ kp sl, pWait cfg s' kp sl = pWait cfg s kp sl := fun kp sl => by simp [pWait, hpi, hpw]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl =
          if kc = k₀ then cArr cfg s kc sl + (if cfg.slot ko = sl then 1 else 0) else cArr cfg s kc sl := fun kc sl => by
        by_cases hk : kc = k₀
        · subst hk; simp only [cArr, hci, ↓reduceIte, hci0, uses_succ_eq]
        · simp only [cArr, hci, hk, ↓reduceIte]
      have hcWait : ∀ kc sl, cWait cfg s' kc sl = cWait cfg s kc sl := fun kc sl => by
        by_cases hk : kc = k₀
        · subst hk; unfold cWait; rw [hci, hcw, if_pos rfl, if_pos rfl, hci0, hcw0, uses_succ_eq]; simp
        · unfold cWait; rw [hci, hcw, if_neg hk, if_neg hk]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun sl => by simp [tmaBIssued, hpi, hpib]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hvEmpty : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl + if sl = cfg.slot ko then 1 else 0 := fun sl => by
        unfold valEmpty
        by_cases hsl : sl = cfg.slot ko
        · subst hsl
          have hfn : (fun kc => cArr cfg s' kc (cfg.slot ko)) =
              Function.update (fun kc => cArr cfg s kc (cfg.slot ko)) k₀ (cArr cfg s k₀ (cfg.slot ko) + 1) := by
            funext kc; by_cases hk : kc = k₀ <;> simp [hcArr, hk, Function.update]
          rw [hfn, fin_sum_update_succ]; simp
        · have hfn : (fun kc => cArr cfg s' kc sl) = (fun kc => cArr cfg s kc sl) := by
            funext kc; by_cases hk : kc = k₀ <;> simp [hcArr, hk, Ne.symm hsl]
          rw [hfn]; simp [hsl]
      have htrN : ∀ t, (s'.trace.countP fun x => decide (x.2 = .initiate t)) =
          (s.trace.countP fun x => decide (x.2 = .initiate t)) ∧
          (s'.trace.countP fun x => decide (x.2 = .complete t)) =
          (s.trace.countP fun x => decide (x.2 = .complete t)) := fun t => by
        have h := trace_nonTransfer_snoc (a := cfg.consThread k₀) (e := cfg.consEmptyArriveEmission r k₀ ko)
          (s := s) (fun _ e => by simp [RingConfig.consEmptyArriveEvent] at e)
          (fun _ e => by simp [RingConfig.consEmptyArriveEvent] at e) t
        exact ⟨h.2.1, h.2.2⟩
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · refine ⟨fun b hb1 hb2 => ?_, fun kp => ?_, fun kc => ?_⟩
        · dsimp only [s']; rw [Function.update_of_ne (fun e => by subst e; simp at hb2)]
          exact inv.cursors.1 b hb1 hb2
        · dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
          exact inv.cursors.2.1 kp
        · by_cases hk : kc = k₀
          · subst hk; dsimp only [s']; rw [Function.update_self]; omega
          · dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
            exact inv.cursors.2.2 kc
      · intro sl; dsimp only [s']
        rw [cfg.cells.read_other _ _ _ _ (cfg.fullBar_ne_emptyBar _ _)]
        have hv : valFull cfg s' sl = valFull cfg s sl := by simp [valFull, hpArr, hdelA, hdelB]
        rw [hv]; exact inv.fullWords sl
      · intro sl; rw [hvEmpty]; dsimp only [s']
        by_cases hsl : sl = cfg.slot ko
        · subst hsl; rw [cfg.cells.read_same]; simp
        · rw [cfg.cells.read_other _ _ _ _ (fun e => hsl (cfg.emptyBar_injective e)), if_neg hsl, Nat.add_zero]
          exact inv.emptyWords sl
      · intro sl kp kc; rw [hpWait, hcArr]
        have := inv.prodBehindCons sl kp kc; split_ifs <;> omega
      · intro sl kp kc; rw [hcWait, hpArr]; exact inv.consBehindProd sl kp kc
      · intro sl kc; rw [hcWait, hdelA]; exact inv.consBehindTmaA sl kc
      · intro sl kc; rw [hcWait, hdelB]; exact inv.consBehindTmaB sl kc
      · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
      · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
      · intro sl; rw [hissA, hdelA]; exact inv.pendACount sl
      · intro sl; rw [hissB, hdelB]; exact inv.pendBCount sl
      · intro o ho
        obtain ⟨hown, hval, ko', hlt', hAB⟩ := inv.pendShape o ho
        refine ⟨hown, hval, ko', hlt', ?_⟩
        rcases hAB with ⟨ht, hd, hi, hst⟩ | ⟨ht, hd, hi, hst⟩
        · left; exact ⟨ht, by rw [hdelA]; exact hd, by rw [hdelA, hissA]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
        · right; exact ⟨ht, by rw [hdelB]; exact hd, by rw [hdelB, hissB]; exact hi,
            by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst)] using hst⟩
      · intro t; rw [(htrN t).1, (htrN t).2]; exact inv.traceCompLeInit t
      · intro t; unfold Transfer.pending; rw [(htrN t).1, (htrN t).2]; exact inv.tracePending t
      · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact or5_last (Or.inl ⟨k₀, ko, hltko, Or.inr rfl⟩)
      · intro kc sl
        simp only [s', List.countP_append, List.countP_cons, List.countP_nil, isConsArr_consArr]
        rw [inv.consArrCount kc sl, hcArr]
        by_cases hk : kc = k₀
        · subst hk; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · simp [hk, Ne.symm hk]
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
        rcases hd with ⟨_, hd⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
        rcases hi with (⟨_, hi⟩ | ⟨_, heq⟩) | (⟨_, hi⟩ | ⟨_, heq⟩)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with ha _; rw [← cfg.prodProg_leader] at ha
          exact absurd ha (cfg.prodProg_ne_consThread cfg.leaderIdx k₀)
        · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
          exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
        · injection heq with ha _; rw [← cfg.prodProg_leader] at ha
          exact absurd ha (cfg.prodProg_ne_consThread cfg.leaderIdx k₀)
      · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
        rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, heq⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
        · injection heq with ha _; exact absurd ha (cfg.prodProg_ne_consThread kp k₀)
      · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
        rcases hx with ⟨hlt, hx⟩ | ⟨rfl, rfl⟩
        · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
          obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
        · rw [isConsArr_consArr, decide_eq_true_eq] at his
          obtain ⟨rfl, rfl⟩ := his
          simp only [s', take_snoc_of_le (Nat.le_refl _), List.take_length]
          rw [inv.consArrCount k₀ (cfg.slot ko), cArr, hci0, uses_eq_div_of_slot, slot_mul_eq]
          obtain ⟨w, hw⟩ := inv.consWaitInHist k₀ hcw0
          rw [hci0] at hw
          have hltw := lt_length_of_getElem?_eq_some hw
          exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt hltw] using hw⟩
      · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
        rcases hw with ⟨_, hw⟩ | ⟨_, heq⟩
        · obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
          exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
            ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
        · injection heq with _ he
          have hev := congrArg Emission.event he
          simp [RingConfig.consFullWaitEvent, RingConfig.consEmptyArriveEvent] at hev
      · intro sl e he; rw [hdelA] at he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro sl e he; rw [hdelB] at he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
        rcases h1 with ⟨_, h1⟩ | ⟨_, hne⟩; swap; cases hne
        rcases h2 with ⟨_, h2⟩ | ⟨_, hne⟩; swap; cases hne
        exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
        rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
        obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
        refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
        rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
        · by_cases hk : kc = k₀
          · subst hk
            have hkoEq : ko' = ko := hci'.symm.trans hci0
            rw [hkoEq] at hsl ⊢
            right
            refine ⟨s.history.length, .issued (cfg.consThread kc) (cfg.consEmptyArriveEmission r kc ko),
              hlt, by simp [s'], ?_, ?_⟩
            · rw [isConsArr_consArr, decide_eq_true_eq]; exact ⟨rfl, hsl⟩
            · simp only [s', take_snoc_of_le (Nat.le_refl _), List.take_length]
              rw [inv.consArrCount kc sl, cArr, hci0, ← hsl, uses_eq_div_of_slot]
          · left; exact ⟨by rw [hcg, if_neg hk]; exact hpg, by rw [hci, if_neg hk]; exact hci'⟩
        · right; have hlta := lt_length_of_getElem?_eq_some hxa
          exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
            by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
      · intro h; rw [hpw] at h
        obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
        rw [hpi]
        exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · intro kc h
        by_cases hk : kc = k₀
        · rw [hcw, if_pos hk] at h; cases h
        · rw [hcw, if_neg hk] at h
          obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
          rw [hci, if_neg hk]
          exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩

/-! ### Preservation under `step.deliver` -/

theorem RingInv.step_deliver {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? (ringLaunch cfg r).initialCount b.counter = some old) :
    RingInv cfg r { s with
      mem :=
        let data := o.values.getD (o.transfer.src.map s.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s.mem
        match b.counter with
        | .word p => cfg.cells.put copied p (.of .nat (b.op.apply old b.amount))
        | _ => copied
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have ho_mem : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨hown, hval, ko, hltko, hAB⟩ := inv.pendShape o ho_mem
  have hpend_drop : ∀ p : Outstanding → Bool,
      (pre ++ post).countP p + (if p o then 1 else 0) = s.pending.countP p := by
    intro p; rw [outstanding]; simp only [List.countP_append, List.countP_cons]; omega
  rcases hAB with ⟨ht, hdelEq, hissEq, hst⟩ | ⟨ht, hdelEq, hissEq, hst⟩
  · -- TMA A delivery
    have hb : b = ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩ := by
      rw [ht] at bound; simp [RingConfig.tmaATransfer] at bound; exact bound.symm
    subst hb
    have hold : old = valFull cfg s (cfg.slot ko) := by
      have hc := counter rfl
      simp only [Machine.count?] at hc
      rw [inv.fullWords (cfg.slot ko), Option.some.injEq] at hc
      exact hc.symm
    subst hold
    dsimp only [SignalOp.apply]
    set s' : Config RingPC := { s with
      mem :=
        let data := o.values.getD (o.transfer.src.map s.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s.mem
        cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (valFull cfg s (cfg.slot ko) + cfg.bytesA))
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
    have ho_eq : o = ⟨cfg.prodLeader, cfg.tmaATransfer ko, o.start, none⟩ := by
      cases o; simp_all
    have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
      simp only [s', tmaADeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivA_tmaA]
      by_cases h : cfg.slot ko = sl <;> simp [h]
    have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
      simp only [s', tmaBDeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivB_tmaA]
      simp
    have htr : s'.trace = s.trace ++ [(cfg.prodLeader, .complete (cfg.tmaATransfer ko))] := by
      simp [s', Machine.trace, List.filterMap_append, Occurrence.event?, hown, ht]
    have hpc_eq : s'.pc = s.pc := rfl
    have hpi : ∀ k, pIter cfg s' k = pIter cfg s k := fun _ => rfl
    have hpw : ∀ k, pPastWait cfg s' k = pPastWait cfg s k := fun _ => rfl
    have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := rfl
    have hpib : pPastIssueB cfg s' = pPastIssueB cfg s := rfl
    have hci : ∀ k, cIter cfg s' k = cIter cfg s k := fun _ => rfl
    have hcw : ∀ k, cPastWait cfg s' k = cPastWait cfg s k := fun _ => rfl
    have hcg : ∀ k, cPastGemm cfg s' k = cPastGemm cfg s k := fun _ => rfl
    have hpArr : ∀ k sl, pArr cfg s' k sl = pArr cfg s k sl := fun _ _ => rfl
    have hpWait : ∀ k sl, pWait cfg s' k sl = pWait cfg s k sl := fun _ _ => rfl
    have hcArr : ∀ k sl, cArr cfg s' k sl = cArr cfg s k sl := fun _ _ => rfl
    have hcWait : ∀ k sl, cWait cfg s' k sl = cWait cfg s k sl := fun _ _ => rfl
    have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun _ => rfl
    have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun _ => rfl
    have hvFull : ∀ sl, valFull cfg s' sl = valFull cfg s sl + if sl = cfg.slot ko then cfg.bytesA else 0 := fun sl => by
      unfold valFull; rw [hdelA, hdelB]
      have hp : (fun k => pArr cfg s' k sl) = (fun k => pArr cfg s k sl) := rfl
      rw [hp]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl; simp only [↓reduceIte, Nat.add_mul, Nat.one_mul]; omega
      · simp only [hsl, Ne.symm hsl, ↓reduceIte, Nat.add_zero]
    refine ⟨inv.cursors, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro sl; rw [hvFull]
      have hm : s'.mem.cell (cfg.fullBar sl) =
          if sl = cfg.slot ko then .of .nat (valFull cfg s (cfg.slot ko) + cfg.bytesA)
          else s.mem.cell (cfg.fullBar sl) := by
        dsimp only [s']; rw [ho_eq]
        exact deliver_tmaA_cell_fullBar (cfg := cfg) s.toMachine ko o.start (valFull cfg s (cfg.slot ko)) sl
      rw [hm]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl; simp
      · simp [hsl, inv.fullWords sl]
    · intro sl
      have hm : s'.mem.cell (cfg.emptyBar sl) = s.mem.cell (cfg.emptyBar sl) := by
        dsimp only [s']; rw [ho_eq]
        exact deliver_tmaA_cell_emptyBar (cfg := cfg) s.toMachine ko o.start (valFull cfg s (cfg.slot ko)) sl
      rw [hm]; exact inv.emptyWords sl
    · exact inv.prodBehindCons
    · exact inv.consBehindProd
    · intro sl kc; rw [hdelA]; have hcw : cWait cfg s' kc sl = cWait cfg s kc sl := rfl; rw [hcw]; have := inv.consBehindTmaA sl kc; split_ifs <;> omega
    · intro sl kc; rw [hdelB]; exact inv.consBehindTmaB sl kc
    · intro sl; rw [hdelA, hissA]
      by_cases hsl : cfg.slot ko = sl
      · subst hsl; simp; omega
      · simp [hsl, inv.delivALeIssued sl]
    · intro sl; rw [hdelB, hissB]; exact inv.delivBLeIssued sl
    · intro sl; rw [hissA, hdelA]
      have hd := hpend_drop (isPendA cfg sl)
      rw [inv.pendACount sl, ho_eq, isPendA_tmaA] at hd
      dsimp only [s']
      by_cases hsl : cfg.slot ko = sl <;> simp only [hsl, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte] at hd ⊢ <;> omega
    · intro sl; rw [hissB, hdelB]
      have hd := hpend_drop (isPendB cfg sl)
      rw [inv.pendBCount sl, ho_eq, isPendB_tmaA] at hd
      dsimp only [s']; simpa using hd
    · intro o' ho'
      have ho'_old : o' ∈ s.pending := by
        dsimp only [s'] at ho'; rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
      obtain ⟨hown', hval', ko', hlt', hAB'⟩ := inv.pendShape o' ho'_old
      refine ⟨hown', hval', ko', hlt', ?_⟩
      rcases hAB' with ⟨ht', hd', hi', hst'⟩ | ⟨ht', hd', hi', hst'⟩
      · have hne : cfg.slot ko ≠ cfg.slot ko' := by
          intro heq
          have hcnt := hpend_drop (isPendA cfg (cfg.slot ko))
          rw [inv.pendACount (cfg.slot ko), ho_eq, isPendA_tmaA] at hcnt
          simp only [decide_true, ↓reduceIte] at hcnt
          have hzero : (pre ++ post).countP (isPendA cfg (cfg.slot ko)) = 0 := by omega
          have hpos : 0 < (pre ++ post).countP (isPendA cfg (cfg.slot ko)) := by
            rw [List.countP_pos_iff]
            refine ⟨o', ho', ?_⟩
            have ho'_eq : o' = ⟨cfg.prodLeader, cfg.tmaATransfer ko', o'.start, none⟩ := by
              cases o'; dsimp at hown' ht' hval'; subst hown'; subst ht'; subst hval'; rfl
            rw [ho'_eq, isPendA_tmaA, heq]; simp
          omega
        left; exact ⟨ht', by rw [hdelA, if_neg hne, Nat.add_zero]; exact hd',
          by rw [hdelA, hissA, if_neg hne, Nat.add_zero]; exact hi',
          by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst')] using hst'⟩
      · right; exact ⟨ht', by rw [hdelB]; exact hd', by rw [hdelB, hissB]; exact hi',
          by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst')] using hst'⟩
    · intro t; rw [htr, List.countP_append, List.countP_append]
      have hle := inv.traceCompLeInit t
      have hpe := inv.tracePending t
      unfold Transfer.pending at hpe
      have hd := hpend_drop (fun x => decide (x.transfer = t))
      simp only [List.countP_cons, List.countP_nil, decide_eq_true_eq]
      by_cases hteq : cfg.tmaATransfer ko = t
      · subst hteq; simp only [ht, reduceCtorEq, decide_true, ↓reduceIte] at hd ⊢; omega
      · simp only [hteq, ht, Event.complete.injEq, reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hd ⊢; omega
    · intro t; unfold Transfer.pending; rw [htr, List.countP_append, List.countP_append]
      have hle := inv.traceCompLeInit t
      have hpe := inv.tracePending t
      unfold Transfer.pending at hpe
      have hd := hpend_drop (fun x => decide (x.transfer = t))
      simp only [s', List.countP_cons, List.countP_nil, decide_eq_true_eq]
      by_cases hteq : cfg.tmaATransfer ko = t
      · subst hteq; simp only [ht, reduceCtorEq, decide_true, ↓reduceIte] at hd ⊢; omega
      · simp only [hteq, ht, Event.complete.injEq, reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hd ⊢; omega
    · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.histShape x hx
      · exact or5_last (Or.inr ⟨ko, o.start, hltko, Or.inl (by rw [hown, ht])⟩)
    · intro kc sl; simp only [s', List.countP_append, List.countP_cons, List.countP_nil,
        isConsArr_delivered, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact inv.consArrCount kc sl
    · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
      rcases hd with ⟨_, hd⟩ | ⟨rfl, heq⟩
      · obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; omega, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · rw [hown, ht] at heq
        injection heq with _ htrEq hstEq
        obtain rfl : ko' = ko := tmaATransfer_inj htrEq
        subst hstEq
        have hlt := lt_length_of_getElem?_eq_some hst
        exact ⟨hlt, by rw [hdelA]; simp [hdelEq], by simpa [s', getElem?_snoc_lt hlt] using hst⟩
    · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
      rcases hd with ⟨_, hd⟩ | ⟨_, heq⟩
      · obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · rw [hown, ht] at heq; injection heq with _ htrEq _; exact absurd htrEq.symm (tmaATransfer_ne_tmaBTransfer ko ko')
    · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
      rcases hi with (⟨_, hi⟩ | ⟨_, hne⟩) | (⟨_, hi⟩ | ⟨_, hne⟩)
      · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
        exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · cases hne
      · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
        exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · cases hne
    · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
      rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, hne⟩; swap; cases hne
      simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
      exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
    · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
      rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
      · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
        obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
        exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
      · rw [isConsArr_delivered] at his; cases his
    · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
      rcases hw with ⟨_, hw⟩ | ⟨_, hne⟩; swap; cases hne
      obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
      exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
        ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
    · intro sl e he; rw [hdelA] at he
      by_cases h : cfg.slot ko = sl ∧ e = tmaADeliv cfg s sl
      · obtain ⟨rfl, rfl⟩ := h
        refine ⟨s.history.length, o.start, ?_⟩
        rw [← hdelEq, slot_mul_eq]
        simp [s', hown, ht]
      · have he' : e < tmaADeliv cfg s sl := by
          by_cases hsl : cfg.slot ko = sl
          · simp [hsl] at he; omega
          · simp [hsl] at he; exact he
        obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he'
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
    · intro sl e he; rw [hdelB] at he
      obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he
      exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
    · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
      rcases h1 with ⟨_, h1⟩ | ⟨rfl, heq1⟩ <;> rcases h2 with ⟨_, h2⟩ | ⟨rfl, heq2⟩
      · exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · rw [hown, ht] at heq2; injection heq2 with _ htrEq _
        have hkoEq : ko' = ko := tmaATransfer_inj htrEq
        rw [hkoEq] at h1
        have := (inv.delivAValid d₁ ko s₁ h1).2.1; omega
      · rw [hown, ht] at heq1; injection heq1 with _ htrEq _
        have hkoEq : ko' = ko := tmaATransfer_inj htrEq
        rw [hkoEq] at h2
        have := (inv.delivAValid d₂ ko s₂ h2).2.1; omega
      · rfl
    · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
      rcases h1 with ⟨_, h1⟩ | ⟨_, heq⟩
      · rcases h2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
        · rw [hown, ht] at heq2; injection heq2 with _ htrEq _; exact absurd htrEq.symm (tmaATransfer_ne_tmaBTransfer ko ko')
      · rw [hown, ht] at heq; injection heq with _ htrEq _; exact absurd htrEq.symm (tmaATransfer_ne_tmaBTransfer ko ko')
    · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
      rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
      obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
      refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
        by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
      rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
      · left; exact ⟨hpg, hci'⟩
      · right; have hlta := lt_length_of_getElem?_eq_some hxa
        exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
    · intro h
      obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
      exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
    · intro kc h
      obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
      exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
  · -- TMA B delivery
    have hb : b = ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩ := by
      rw [ht] at bound; simp [RingConfig.tmaBTransfer] at bound; exact bound.symm
    subst hb
    have hold : old = valFull cfg s (cfg.slot ko) := by
      have hc := counter rfl
      simp only [Machine.count?] at hc
      rw [inv.fullWords (cfg.slot ko), Option.some.injEq] at hc
      exact hc.symm
    subst hold
    dsimp only [SignalOp.apply]
    set s' : Config RingPC := { s with
      mem :=
        let data := o.values.getD (o.transfer.src.map s.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s.mem
        cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (valFull cfg s (cfg.slot ko) + cfg.bytesB))
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
    have ho_eq : o = ⟨cfg.prodLeader, cfg.tmaBTransfer ko, o.start, none⟩ := by
      cases o; simp_all
    have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
      simp only [s', tmaADeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivA_tmaB]
      simp
    have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
      simp only [s', tmaBDeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivB_tmaB]
      by_cases h : cfg.slot ko = sl <;> simp [h]
    have htr : s'.trace = s.trace ++ [(cfg.prodLeader, .complete (cfg.tmaBTransfer ko))] := by
      simp [s', Machine.trace, List.filterMap_append, Occurrence.event?, hown, ht]
    have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun _ => rfl
    have hissB : ∀ sl, tmaBIssued cfg s' sl = tmaBIssued cfg s sl := fun _ => rfl
    have hvFull : ∀ sl, valFull cfg s' sl = valFull cfg s sl + if sl = cfg.slot ko then cfg.bytesB else 0 := fun sl => by
      unfold valFull; rw [hdelA, hdelB]
      have hp : (fun k => pArr cfg s' k sl) = (fun k => pArr cfg s k sl) := rfl
      rw [hp]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl; simp only [↓reduceIte, Nat.add_mul, Nat.one_mul]; omega
      · simp only [hsl, Ne.symm hsl, ↓reduceIte, Nat.add_zero]
    refine ⟨inv.cursors, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro sl; rw [hvFull]
      have hm : s'.mem.cell (cfg.fullBar sl) =
          if sl = cfg.slot ko then .of .nat (valFull cfg s (cfg.slot ko) + cfg.bytesB)
          else s.mem.cell (cfg.fullBar sl) := by
        dsimp only [s']; rw [ho_eq]
        exact deliver_tmaB_cell_fullBar (cfg := cfg) s.toMachine ko o.start (valFull cfg s (cfg.slot ko)) sl
      rw [hm]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl; simp
      · simp [hsl, inv.fullWords sl]
    · intro sl
      have hm : s'.mem.cell (cfg.emptyBar sl) = s.mem.cell (cfg.emptyBar sl) := by
        dsimp only [s']; rw [ho_eq]
        exact deliver_tmaB_cell_emptyBar (cfg := cfg) s.toMachine ko o.start (valFull cfg s (cfg.slot ko)) sl
      rw [hm]; exact inv.emptyWords sl
    · exact inv.prodBehindCons
    · exact inv.consBehindProd
    · intro sl kc; rw [hdelA]; exact inv.consBehindTmaA sl kc
    · intro sl kc; rw [hdelB]; have hcw : cWait cfg s' kc sl = cWait cfg s kc sl := rfl; rw [hcw]; have := inv.consBehindTmaB sl kc; split_ifs <;> omega
    · intro sl; rw [hdelA, hissA]; exact inv.delivALeIssued sl
    · intro sl; rw [hdelB, hissB]
      by_cases hsl : cfg.slot ko = sl
      · subst hsl; simp; omega
      · simp [hsl, inv.delivBLeIssued sl]
    · intro sl; rw [hissA, hdelA]
      have hd := hpend_drop (isPendA cfg sl)
      rw [inv.pendACount sl, ho_eq, isPendA_tmaB] at hd
      dsimp only [s']; simpa using hd
    · intro sl; rw [hissB, hdelB]
      have hd := hpend_drop (isPendB cfg sl)
      rw [inv.pendBCount sl, ho_eq, isPendB_tmaB] at hd
      dsimp only [s']
      by_cases hsl : cfg.slot ko = sl <;> simp only [hsl, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte] at hd ⊢ <;> omega
    · intro o' ho'
      have ho'_old : o' ∈ s.pending := by
        dsimp only [s'] at ho'; rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
      obtain ⟨hown', hval', ko', hlt', hAB'⟩ := inv.pendShape o' ho'_old
      refine ⟨hown', hval', ko', hlt', ?_⟩
      rcases hAB' with ⟨ht', hd', hi', hst'⟩ | ⟨ht', hd', hi', hst'⟩
      · left; exact ⟨ht', by rw [hdelA]; exact hd', by rw [hdelA, hissA]; exact hi',
          by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst')] using hst'⟩
      · have hne : cfg.slot ko ≠ cfg.slot ko' := by
          intro heq
          have hcnt := hpend_drop (isPendB cfg (cfg.slot ko))
          rw [inv.pendBCount (cfg.slot ko), ho_eq, isPendB_tmaB] at hcnt
          simp only [decide_true, ↓reduceIte] at hcnt
          have hzero : (pre ++ post).countP (isPendB cfg (cfg.slot ko)) = 0 := by omega
          have hpos : 0 < (pre ++ post).countP (isPendB cfg (cfg.slot ko)) := by
            rw [List.countP_pos_iff]
            refine ⟨o', ho', ?_⟩
            have ho'_eq : o' = ⟨cfg.prodLeader, cfg.tmaBTransfer ko', o'.start, none⟩ := by
              cases o'; dsimp at hown' ht' hval'; subst hown'; subst ht'; subst hval'; rfl
            rw [ho'_eq, isPendB_tmaB, heq]; simp
          omega
        right; exact ⟨ht', by rw [hdelB, if_neg hne, Nat.add_zero]; exact hd',
          by rw [hdelB, hissB, if_neg hne, Nat.add_zero]; exact hi',
          by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hst')] using hst'⟩
    · intro t; rw [htr, List.countP_append, List.countP_append]
      have hle := inv.traceCompLeInit t
      have hpe := inv.tracePending t
      unfold Transfer.pending at hpe
      have hd := hpend_drop (fun x => decide (x.transfer = t))
      simp only [List.countP_cons, List.countP_nil, decide_eq_true_eq]
      by_cases hteq : cfg.tmaBTransfer ko = t
      · subst hteq; simp only [ht, reduceCtorEq, decide_true, ↓reduceIte] at hd ⊢; omega
      · simp only [hteq, ht, Event.complete.injEq, reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hd ⊢; omega
    · intro t; unfold Transfer.pending; rw [htr, List.countP_append, List.countP_append]
      have hle := inv.traceCompLeInit t
      have hpe := inv.tracePending t
      unfold Transfer.pending at hpe
      have hd := hpend_drop (fun x => decide (x.transfer = t))
      simp only [s', List.countP_cons, List.countP_nil, decide_eq_true_eq]
      by_cases hteq : cfg.tmaBTransfer ko = t
      · subst hteq; simp only [ht, reduceCtorEq, decide_true, ↓reduceIte] at hd ⊢; omega
      · simp only [hteq, ht, Event.complete.injEq, reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hd ⊢; omega
    · intro x hx; simp only [s', List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.histShape x hx
      · exact or5_last (Or.inr ⟨ko, o.start, hltko, Or.inr (by rw [hown, ht])⟩)
    · intro kc sl; simp only [s', List.countP_append, List.countP_cons, List.countP_nil,
        isConsArr_delivered, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact inv.consArrCount kc sl
    · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
      rcases hd with ⟨_, hd⟩ | ⟨_, heq⟩
      · obtain ⟨h1, h2, h3⟩ := inv.delivAValid d ko' st hd
        exact ⟨h1, by rw [hdelA]; exact h2, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · rw [hown, ht] at heq; injection heq with _ htrEq _; exact absurd htrEq (tmaATransfer_ne_tmaBTransfer ko' ko)
    · intro d ko' st hd; simp only [s', getElem?_snoc_iff] at hd
      rcases hd with ⟨_, hd⟩ | ⟨rfl, heq⟩
      · obtain ⟨h1, h2, h3⟩ := inv.delivBValid d ko' st hd
        exact ⟨h1, by rw [hdelB]; omega, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some h3)] using h3⟩
      · rw [hown, ht] at heq
        injection heq with _ htrEq hstEq
        obtain rfl : ko' = ko := tmaBTransfer_inj htrEq
        subst hstEq
        have hlt := lt_length_of_getElem?_eq_some hst
        exact ⟨hlt, by rw [hdelB]; simp [hdelEq], by simpa [s', getElem?_snoc_lt hlt] using hst⟩
    · intro idx ko' hi; simp only [s', getElem?_snoc_iff] at hi
      rcases hi with (⟨_, hi⟩ | ⟨_, hne⟩) | (⟨_, hi⟩ | ⟨_, hne⟩)
      · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inl hi)
        exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · cases hne
      · obtain ⟨pw, hlt, hpw'⟩ := inv.initAfterProdWait idx ko' (Or.inr hi)
        exact ⟨pw, hlt, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
      · cases hne
    · intro pw kp ko' hpw' kc; simp only [s', getElem?_snoc_iff] at hpw'
      rcases hpw' with ⟨hlt, hpw'⟩ | ⟨_, hne⟩; swap; cases hne
      simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
      exact inv.prodWaitConsArrCount pw kp ko' hpw' kc
    · intro idx kc sl x hx his; simp only [s', getElem?_snoc_iff] at hx
      rcases hx with ⟨hlt, hx⟩ | ⟨_, rfl⟩
      · simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]
        obtain ⟨w, hltw, hw⟩ := inv.consArrAfterConsWait idx kc sl x hx his
        exact ⟨w, hltw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩
      · rw [isConsArr_delivered] at his; cases his
    · intro w kc ko' hw e' he'; simp only [s', getElem?_snoc_iff] at hw
      rcases hw with ⟨_, hw⟩ | ⟨_, hne⟩; swap; cases hne
      obtain ⟨⟨dA, sA, hltA, hdA⟩, ⟨dB, sB, hltB, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko' hw e' he'
      exact ⟨⟨dA, sA, hltA, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdA)] using hdA⟩,
        ⟨dB, sB, hltB, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hdB)] using hdB⟩⟩
    · intro sl e he; rw [hdelA] at he
      obtain ⟨d, st, hd⟩ := inv.delivAExists sl e he
      exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
    · intro sl e he; rw [hdelB] at he
      by_cases h : cfg.slot ko = sl ∧ e = tmaBDeliv cfg s sl
      · obtain ⟨rfl, rfl⟩ := h
        refine ⟨s.history.length, o.start, ?_⟩
        rw [← hdelEq, slot_mul_eq]
        simp [s', hown, ht]
      · have he' : e < tmaBDeliv cfg s sl := by
          by_cases hsl : cfg.slot ko = sl
          · simp [hsl] at he; omega
          · simp [hsl] at he; exact he
        obtain ⟨d, st, hd⟩ := inv.delivBExists sl e he'
        exact ⟨d, st, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hd)] using hd⟩
    · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
      rcases h1 with ⟨_, h1⟩ | ⟨_, heq⟩
      · rcases h2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.delivAUnique d₁ d₂ ko' s₁ s₂ h1 h2
        · rw [hown, ht] at heq2; injection heq2 with _ htrEq _; exact absurd htrEq (tmaATransfer_ne_tmaBTransfer ko' ko)
      · rw [hown, ht] at heq; injection heq with _ htrEq _; exact absurd htrEq (tmaATransfer_ne_tmaBTransfer ko' ko)
    · intro d₁ d₂ ko' s₁ s₂ h1 h2; simp only [s', getElem?_snoc_iff] at h1 h2
      rcases h1 with ⟨_, h1⟩ | ⟨rfl, heq1⟩ <;> rcases h2 with ⟨_, h2⟩ | ⟨rfl, heq2⟩
      · exact inv.delivBUnique d₁ d₂ ko' s₁ s₂ h1 h2
      · rw [hown, ht] at heq2; injection heq2 with _ htrEq _
        have hkoEq : ko' = ko := tmaBTransfer_inj htrEq
        rw [hkoEq] at h1
        have := (inv.delivBValid d₁ ko s₁ h1).2.1; omega
      · rw [hown, ht] at heq1; injection heq1 with _ htrEq _
        have hkoEq : ko' = ko := tmaBTransfer_inj htrEq
        rw [hkoEq] at h2
        have := (inv.delivBValid d₂ ko s₂ h2).2.1; omega
      · rfl
    · intro g kc sl hg; simp only [s', getElem?_snoc_iff] at hg
      rcases hg with ⟨hlt, hg⟩ | ⟨_, hne⟩; swap; cases hne
      obtain ⟨ko', hltko', hsl, ⟨w, hwg, hw⟩, hcnt, hright⟩ := inv.gemmBracket g kc sl hg
      refine ⟨ko', hltko', hsl, ⟨w, hwg, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩,
        by simp only [s', take_snoc_of_le (Nat.le_of_lt hlt)]; exact hcnt, ?_⟩
      rcases hright with ⟨hpg, hci'⟩ | ⟨idx, x, hga, hxa, his, hcnta⟩
      · left; exact ⟨hpg, hci'⟩
      · right; have hlta := lt_length_of_getElem?_eq_some hxa
        exact ⟨idx, x, hga, by simpa [s', getElem?_snoc_lt hlta] using hxa, his,
          by simp only [s', take_snoc_of_le (Nat.le_of_lt hlta)]; exact hcnta⟩
    · intro h
      obtain ⟨pw, hpw'⟩ := inv.prodWaitInHist h
      exact ⟨pw, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hpw')] using hpw'⟩
    · intro kc h
      obtain ⟨w, hw⟩ := inv.consWaitInHist kc h
      exact ⟨w, by simpa [s', getElem?_snoc_lt (lt_length_of_getElem?_eq_some hw)] using hw⟩

/-- `RingInv` is preserved by every `step` of `ringLaunch cfg r`. -/
theorem RingInv.step {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s t : Config RingPC} {ch : Choice} (inv : RingInv cfg r s)
    (mv : step (ringLaunch cfg r) s ch t) : RingInv cfg r t := by
  cases mv with
  | segment atPC code _ _ success => exact inv.step_segment atPC code success
  | fire atPC _ events => exact inv.step_fire atPC events
  | deliver outstanding bound counter _ _ _ _ => exact inv.step_deliver outstanding bound counter

/-- `RingInv` holds on every reachable configuration from any `ValidInit`. -/
theorem RingInv.run {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {init : DistState} (hinit : ValidInit cfg init) {sched : Schedule} {final : Config RingPC}
    (r_ : Run (ringLaunch cfg r) ((ringLaunch cfg r).initial init) sched final) :
    RingInv cfg r final := by
  have go : ∀ {s u : Config RingPC} {cs : Schedule},
      Run (ringLaunch cfg r) s cs u → RingInv cfg r s → RingInv cfg r u := by
    intro s u cs run
    induction run with
    | nil => exact id
    | cons mv _ ih => exact fun inv => ih (inv.step mv)
  exact go r_ (RingInv.init hinit)

/-! ### `SoundLaunch` helper (without `ValidInit`, for arbitrary start states `s`) -/

private def SimpleOcc (cfg : RingConfig) (x : Occurrence) : Prop :=
  (∃ a, x.program? = some a ∧ x.owner = a ∧
    ∀ c g t, x.owner = .thread c g t → a = .thread c g t) ∨
  (x.program? = some cfg.prodLeader ∧ x.owner = cfg.prodThread cfg.leaderIdx) ∨
  x.program? = none

private theorem SimpleOcc.of_emitted {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {a : Agent} {pc : RingPC} {σ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → RingPC}
    (nx : ((ringLaunch cfg r).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor.within a ∧ SimpleOcc cfg (.issued a h) := by
  simp only [ringLaunch] at nx
  cases hp : cfg.findProd a with
  | some kp =>
    obtain rfl := cfg.findProd_eq_some_iff.mp hp
    simp only [hp, prodProgram] at nx
    cases pc with
    | prodWait ko =>
      by_cases hlt : ko < cfg.iters
      · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at nx
        obtain ⟨rfl, rfl, _⟩ := nx
        refine ⟨rfl, cfg.prodThread_within_prodProg kp, ?_⟩
        by_cases hz : kp.val = 0
        · obtain rfl : kp = cfg.leaderIdx := Fin.ext hz
          right; left; exact ⟨by simp [Occurrence.program?], rfl⟩
        · left
          have hp_eq : cfg.prodProg kp = cfg.prodThread kp := by simp [RingConfig.prodProg, hz]
          exact ⟨cfg.prodProg kp, rfl, by simp [Occurrence.owner, RingConfig.prodEmptyWaitEmission, hp_eq],
            fun c g t ho => by simp [Occurrence.owner, RingConfig.prodEmptyWaitEmission] at ho; rw [hp_eq, ho]⟩
      · simp [hlt] at nx
    | prodIssueA ko =>
      by_cases hz : kp.val = 0
      · obtain rfl : kp = cfg.leaderIdx := Fin.ext hz
        simp only [RingConfig.leaderIdx, ↓reduceIte, Next.emitGroup.injEq] at nx
        obtain ⟨rfl, rfl, _⟩ := nx
        refine ⟨rfl, by rw [cfg.prodProg_leader]; exact cfg.prodLeader_within_prodLeader, ?_⟩
        left; exact ⟨cfg.prodLeader, by simp [Occurrence.program?], rfl,
          fun _ _ _ ho => by simp [Occurrence.owner, RingConfig.prodTmaAEmission, RingConfig.prodLeader] at ho⟩
      · simp [hz] at nx
    | prodIssueB ko =>
      by_cases hz : kp.val = 0
      · obtain rfl : kp = cfg.leaderIdx := Fin.ext hz
        simp only [RingConfig.leaderIdx, ↓reduceIte, Next.emitGroup.injEq] at nx
        obtain ⟨rfl, rfl, _⟩ := nx
        refine ⟨rfl, by rw [cfg.prodProg_leader]; exact cfg.prodLeader_within_prodLeader, ?_⟩
        left; exact ⟨cfg.prodLeader, by simp [Occurrence.program?], rfl,
          fun _ _ _ ho => by simp [Occurrence.owner, RingConfig.prodTmaBEmission, RingConfig.prodLeader] at ho⟩
      · simp [hz] at nx
    | prodArrive ko =>
      simp only [Next.emitGroup.injEq] at nx
      obtain ⟨rfl, rfl, _⟩ := nx
      refine ⟨rfl, cfg.prodThread_within_prodProg kp, ?_⟩
      by_cases hz : kp.val = 0
      · obtain rfl : kp = cfg.leaderIdx := Fin.ext hz
        right; left; exact ⟨by simp [Occurrence.program?], rfl⟩
      · left
        have hp_eq : cfg.prodProg kp = cfg.prodThread kp := by simp [RingConfig.prodProg, hz]
        exact ⟨cfg.prodProg kp, rfl, by simp [Occurrence.owner, RingConfig.prodFullArriveEmission, hp_eq],
          fun c g t ho => by simp [Occurrence.owner, RingConfig.prodFullArriveEmission] at ho; rw [hp_eq, ho]⟩
    | consWait _ => cases nx
    | consGemm _ => cases nx
  | none =>
    cases hc : cfg.findCons a with
    | some kc =>
      obtain rfl := cfg.findCons_eq_some_iff.mp hc
      simp only [hp, hc, consProgram] at nx
      cases pc with
      | consWait ko =>
        by_cases hlt : ko < cfg.iters
        · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at nx
          obtain ⟨rfl, rfl, _⟩ := nx
          refine ⟨rfl, cfg.consThread_within_consThread kc, Or.inl ⟨cfg.consThread kc, rfl, rfl, fun _ _ _ ho => ho⟩⟩
        · simp [hlt] at nx
      | consGemm ko =>
        simp only [Next.emitGroup.injEq] at nx
        obtain ⟨rfl, rfl, _⟩ := nx
        refine ⟨rfl, cfg.consThread_within_consThread kc, Or.inl ⟨cfg.consThread kc, rfl, rfl, fun _ _ _ ho => ho⟩⟩
      | prodWait _ => cases nx
      | prodIssueA _ => cases nx
      | prodIssueB _ => cases nx
      | prodArrive _ => cases nx
    | none => simp [hp, hc] at nx

private def SimpleInv (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (s : Config RingPC) : Prop :=
  (∀ x ∈ s.history, SimpleOcc cfg x) ∧
  (∀ a h t k, s.pc a = some (.waiting h t k) →
    ∃ pc σ, ((ringLaunch cfg r).program a).next pc σ = .emitGroup h t k)

private theorem SimpleInv.step {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s u : Config RingPC} {ch : Choice} (inv : SimpleInv cfg r s)
    (mv : step (ringLaunch cfg r) s ch u) : SimpleInv cfg r u := by
  cases mv with
  | @segment a pc seg mem atPC _ _ _ _ =>
    refine ⟨fun x hx => ?_, fun b h t k hb => ?_⟩
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.1 x hx
      · exact Or.inl ⟨a, rfl, rfl, fun _ _ _ ho => ho⟩
    · by_cases hba : b = a
      · subst hba; simp only [Function.update_self] at hb
        cases hnx : ((ringLaunch cfg r).program b).next pc s.mem with
        | finish => simp [hnx, Next.cursor] at hb
        | emitGroup h' t' k' =>
          simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hb
          obtain ⟨rfl, rfl, rfl⟩ := hb; exact ⟨pc, s.mem, hnx⟩
      · simp only [Function.update_of_ne hba] at hb; exact inv.2 b h t k hb
  | @fire a h t k final values atPC _ events =>
    obtain ⟨pc, σ, hnx⟩ := inv.2 a h t k atPC
    obtain ⟨rfl, _, hocc⟩ := SimpleOcc.of_emitted hnx
    obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton events
    refine ⟨fun x hx => ?_, fun b h' t' k' hb => ?_⟩
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.1 x hx
      · exact hocc
    · by_cases hba : b = a
      · subst hba; simp at hb
      · simp only [Function.update_of_ne hba] at hb; exact inv.2 b h' t' k' hb
  | deliver =>
    refine ⟨fun x hx => ?_, inv.2⟩
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact inv.1 x hx
    · exact Or.inr (Or.inr rfl)

private theorem SimpleInv.run {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {init : DistState} {sched : Schedule} {f : Config RingPC}
    (r_ : Run (ringLaunch cfg r) ((ringLaunch cfg r).initial init) sched f) :
    SimpleInv cfg r f := by
  have go : ∀ {s u : Config RingPC} {cs : Schedule},
      Run (ringLaunch cfg r) s cs u → SimpleInv cfg r s → SimpleInv cfg r u := by
    intro s u cs run
    induction run with
    | nil => exact id
    | cons mv _ ih => exact fun inv => ih (inv.step mv)
  exact go r_ ⟨by simp [Launch.initial], fun a h t k hp => by
    cases hs : (ringLaunch cfg r).start a <;> simp [Launch.initial, hs] at hp⟩

end RingLaunchProof

/-! ## 7. `SoundLaunch` for `ringLaunch` -/

/-- **Headline (`#1298`):** `ringLaunch cfg r` is a `SoundLaunch` for arbitrary
`stages > 0`, `iters`, `arriveCount > 0`, `bytesA > 0`, and `bytesB > 0`. -/
theorem ringLaunch_soundLaunch (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading) :
    SoundLaunch (ringLaunch cfg r) where
  localNext := by
    intro a pc σ τ _ _
    simp only [ringLaunch]
    cases cfg.findProd a with
    | some k => rfl
    | none =>
      cases cfg.findCons a with
      | some k => rfl
      | none => rfl
  footprints := by
    intro a pc
    simp only [ringLaunch]
    cases cfg.findProd a with
    | some k => exact emptySegment_sound _
    | none =>
      cases cfg.findCons a with
      | some k =>
        cases pc <;> first | exact gemmSegment_sound cfg k _ | exact emptySegment_sound _
      | none => exact emptySegment_sound _
  pidLength := by
    intro a c hstart hcta
    simp only [ringLaunch] at hstart
    cases hp : cfg.findProd a with
    | some kp =>
      obtain rfl := cfg.findProd_eq_some_iff.mp hp
      unfold RingConfig.prodProg RingConfig.prodLeader RingConfig.prodThread at hcta
      split_ifs at hcta <;> simp only [Agent.cta?, Option.some.injEq] at hcta <;>
        (subst hcta; exact cfg.cta_pid_len)
    | none =>
      cases hc : cfg.findCons a with
      | some kc =>
        obtain rfl := cfg.findCons_eq_some_iff.mp hc
        simp only [RingConfig.consThread, Agent.cta?, Option.some.injEq] at hcta
        subst hcta; exact cfg.cta_pid_len
      | none => simp [hp, hc] at hstart
  groups := by
    intro a pc σ h t k hnx
    obtain ⟨rfl, hwin, _⟩ := RingLaunchProof.SimpleOcc.of_emitted hnx
    exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact hwin⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    have inv := RingLaunchProof.SimpleInv.run run
    rcases inv.1 x hx with ⟨ax, hpx, hox, _⟩ | ⟨hpx, hox⟩ | hpx
    · rw [px, Option.some.injEq] at hpx; subst hpx
      rcases inv.1 y hy with ⟨ay, hpy, hoy, _⟩ | ⟨hpy, hoy⟩ | hpy
      · rw [py, Option.some.injEq] at hpy; subst hpy
        rw [hox, hoy]; left; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
      · rw [py, Option.some.injEq] at hpy; subst hpy
        rw [hox, hoy]; right; exact cfg.prodThread_within_prodProg cfg.leaderIdx
      · rw [py] at hpy; cases hpy
    · rw [px, Option.some.injEq] at hpx; subst hpx
      rcases inv.1 y hy with ⟨ay, hpy, hoy, _⟩ | ⟨hpy, hoy⟩ | hpy
      · rw [py, Option.some.injEq] at hpy; subst hpy
        rw [hox, hoy]; left; exact cfg.prodThread_within_prodProg cfg.leaderIdx
      · rw [py, Option.some.injEq] at hpy
        rw [hox, hoy]; left; simp [RingConfig.prodThread, Agent.within]
      · rw [py] at hpy; cases hpy
    · rw [px] at hpx; cases hpx
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g t hox hoy a b px py
    have inv := RingLaunchProof.SimpleInv.run run
    have hno : (ringLaunch cfg r).start (cfg.prodThread cfg.leaderIdx) = none := by
      simp only [ringLaunch]
      cases hp : cfg.findProd (cfg.prodThread cfg.leaderIdx) with
      | some kp =>
        exfalso
        have hpeq := cfg.findProd_eq_some_iff.mp hp
        by_cases hz : kp.val = 0
        · simp [RingConfig.prodProg, RingConfig.prodLeader, RingConfig.prodThread, hz] at hpeq
        · simp [RingConfig.prodProg, RingConfig.prodThread, hz] at hpeq
          exact hz (by rw [← cfg.prodTid_inj hpeq]; rfl)
      | none =>
        cases hc : cfg.findCons (cfg.prodThread cfg.leaderIdx) with
        | some kc =>
          exact absurd (cfg.findCons_eq_some_iff.mp hc) (cfg.prodThread_ne_consThread cfg.leaderIdx kc)
        | none => rfl
    have hactive : ∀ {s0 u0 : Config RingPC} {cs : Schedule},
        Run (ringLaunch cfg r) s0 cs u0 →
        (∀ o ∈ s0.history, o.program? ≠ some (cfg.prodThread cfg.leaderIdx)) →
        s0.pc (cfg.prodThread cfg.leaderIdx) = none →
        (∀ o ∈ u0.history, o.program? ≠ some (cfg.prodThread cfg.leaderIdx)) ∧
        u0.pc (cfg.prodThread cfg.leaderIdx) = none := by
      intro s0 u0 cs r0
      induction r0 with
      | nil => intro h1 h2; exact ⟨h1, h2⟩
      | cons mv _ ih =>
        intro h1 h2
        cases mv with
        | @segment a' _ _ _ atPC _ _ _ _ =>
          have hne : a' ≠ cfg.prodThread cfg.leaderIdx := fun e => by rw [e, h2] at atPC; cases atPC
          refine ih (fun o ho => ?_) (by dsimp only; rw [Function.update_of_ne hne.symm]; exact h2)
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact h1 o ho
          · simp [Occurrence.program?, hne]
        | @fire a' _ _ _ _ _ atPC _ events =>
          have hne : a' ≠ cfg.prodThread cfg.leaderIdx := fun e => by rw [e, h2] at atPC; cases atPC
          have hg : ∀ {m0 m1 : Machine} {es vs},
              FireGroup (ringLaunch cfg r) a' m0 es m1 vs →
              (∀ o ∈ m0.history, o.program? ≠ some (cfg.prodThread cfg.leaderIdx)) →
              ∀ o ∈ m1.history, o.program? ≠ some (cfg.prodThread cfg.leaderIdx) := by
            intro m0 m1 es vs fg
            induction fg with
            | nil => exact id
            | cons _ _ _ _ _ ihg =>
              intro hm; apply ihg
              intro o ho; simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hm o ho
              · simp [Occurrence.program?, hne]
          exact ih (hg events h1) (by dsimp only; rw [Function.update_of_ne hne.symm]; exact h2)
        | deliver =>
          refine ih (fun o ho => ?_) h2
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact h1 o ho
          · simp [Occurrence.program?]
    have hnever : ∀ z ∈ f.history, z.program? ≠ some (cfg.prodThread cfg.leaderIdx) :=
      (hactive run (by simp [Launch.initial]) (by simp [Launch.initial, hno])).1
    have hcase : ∀ z ∈ f.history, ∀ p, z.owner = .thread c g t → z.program? = some p →
        p = .thread c g t ∨ (p = cfg.prodLeader ∧ .thread c g t = cfg.prodThread cfg.leaderIdx) := by
      intro z hz p hoz hpz
      rcases inv.1 z hz with ⟨az, hpz', hoz', hth⟩ | ⟨hpz', hoz'⟩ | hpz'
      · rw [hpz, Option.some.injEq] at hpz'; subst hpz'; left; exact hth c g t hoz
      · rw [hpz, Option.some.injEq] at hpz'; subst hpz'; right; exact ⟨rfl, hoz.symm.trans hoz'⟩
      · rw [hpz] at hpz'; cases hpz'
    have hx' := hcase x hx a hox px
    have hy' := hcase y hy b hoy py
    rcases hx' with rfl | ⟨rfl, hthx⟩
    · rcases hy' with rfl | ⟨rfl, hthy⟩
      · rfl
      · exact absurd (by rw [px, hthy]) (hnever x hx)
    · rcases hy' with rfl | ⟨rfl, _⟩
      · exact absurd (by rw [py, hthx]) (hnever y hy)
      · rfl
  rosters := Launch.BarrierFree.rosters fun x ⟨a, pc, σ, h, t, k, hnx, hx⟩ => by
    simp only [ringLaunch] at hnx
    cases hp : cfg.findProd a with
    | some kp =>
      simp only [hp, prodProgram] at hnx
      cases pc with
      | prodWait ko =>
        by_cases hlt : ko < cfg.iters
        · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx; simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩
          · simp [RingConfig.prodEmptyWaitEvent, Event.bump?] at hb
          · simp [RingConfig.prodEmptyWaitEvent] at h
        · simp [hlt] at hnx
      | prodIssueA ko =>
        by_cases hz : kp.val = 0
        · simp only [hz, ↓reduceIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx; simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun t' b hi hc => ?_⟩
          · simp [Event.bump?] at hb
          · simp only [RingConfig.prodTmaAEmission_event, Event.initiate.injEq] at hi
            subst hi; simp [RingConfig.tmaATransfer] at hc; subst hc; simp [Counter.IsBarrier]
        · simp [hz] at hnx
      | prodIssueB ko =>
        by_cases hz : kp.val = 0
        · simp only [hz, ↓reduceIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx; simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun t' b hi hc => ?_⟩
          · simp [Event.bump?] at hb
          · simp only [RingConfig.prodTmaBEmission_event, Event.initiate.injEq] at hi
            subst hi; simp [RingConfig.tmaBTransfer] at hc; subst hc; simp [Counter.IsBarrier]
        · simp [hz] at hnx
      | prodArrive ko =>
        simp only [Next.emitGroup.injEq] at hnx
        obtain ⟨rfl, rfl, _⟩ := hnx; simp only [List.mem_singleton] at hx; subst hx
        refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩
        · simp [RingConfig.prodFullArriveEvent, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier]
        · simp [RingConfig.prodFullArriveEvent] at h
      | consWait _ => cases hnx
      | consGemm _ => cases hnx
    | none =>
      cases hc : cfg.findCons a with
      | some kc =>
        simp only [hp, hc, consProgram] at hnx
        cases pc with
        | consWait ko =>
          by_cases hlt : ko < cfg.iters
          · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, rfl, _⟩ := hnx; simp only [List.mem_singleton] at hx; subst hx
            refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩
            · simp [RingConfig.consFullWaitEvent, Event.bump?] at hb
            · simp [RingConfig.consFullWaitEvent] at h
          · simp [hlt] at hnx
        | consGemm ko =>
          simp only [Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx; simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩
          · simp [RingConfig.consEmptyArriveEvent, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier]
          · simp [RingConfig.consEmptyArriveEvent] at h
        | prodWait _ => cases hnx
        | prodIssueA _ => cases hnx
        | prodIssueB _ => cases hnx
        | prodArrive _ => cases hnx
      | none => simp [hp, hc] at hnx

/-! ## 8. Simulation to `MbarrierRing.barrierPipe` -/

/-- The abstract protocol kernel corresponding to `cfg` (parity `% 2`, `lowBit` reading). -/
def abstractKernel (cfg : RingConfig) : MbarrierRing.Kernel :=
  MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.iters .lowBit

/-- Projection from a concrete S4 `Config RingPC` of `ringLaunch cfg r` to the
abstract protocol state `MbarrierRing.State cfg.stages`. Works for arbitrary
`stages > 0`, `iters`, and `arriveCount > 0`. -/
def projectState (cfg : RingConfig) (s : Config RingPC) : MbarrierRing.State cfg.stages where
  i := RingLaunchProof.pIter cfg s cfg.leaderIdx
  pp := match s.pc cfg.prodLeader with
    | some (.ready (.prodIssueA _)) => .issue
    | some (.waiting _ _ cont) =>
      match cont [] with
      | .prodIssueA _ => .wait
      | .prodIssueB _ => .issue
      | .prodArrive _ => .arrive
      | .prodWait _ => .arrive
      | _ => .wait
    | some (.ready (.prodIssueB _)) => .arrive
    | some (.ready (.prodArrive _)) => .arrive
    | _ => .wait
  j := finMin cfg.arriveCount_pos (RingLaunchProof.cIter cfg s)
  cp :=
    let j := finMin cfg.arriveCount_pos (RingLaunchProof.cIter cfg s)
    if (List.finRange cfg.arriveCount).all (fun kc =>
        decide (j < RingLaunchProof.cIter cfg s kc) || RingLaunchProof.cPastWait cfg s kc)
    then .read else .wait
  fullBar sl := RingLaunchProof.valFull cfg s sl / cfg.fullWeight
  emptyBar sl := RingLaunchProof.valEmpty cfg s sl / cfg.emptyWeight
  arrived sl :=
    decide (RingLaunchProof.valFull cfg s sl / cfg.fullWeight <
      RingLaunchProof.pArr cfg s cfg.leaderIdx sl)
  pending sl :=
    if min (RingLaunchProof.tmaADeliv cfg s sl) (RingLaunchProof.tmaBDeliv cfg s sl) <
        RingLaunchProof.tmaAIssued cfg s sl
    then some (sl.val + (RingLaunchProof.tmaAIssued cfg s sl - 1) * cfg.stages)
    else none
  tag sl :=
    let m := min (RingLaunchProof.tmaADeliv cfg s sl) (RingLaunchProof.tmaBDeliv cfg s sl)
    if m = 0 then none else some (sl.val + (m - 1) * cfg.stages)

namespace RingLaunchProof

private theorem uses_monotone_le {ns : Nat} (hpos : 0 < ns) {a b : Nat} (hab : a ≤ b)
    (sl : Fin ns) : MbarrierRing.uses ns a sl ≤ MbarrierRing.uses ns b sl := by
  induction hab with
  | refl => exact Nat.le_refl _
  | @step m _ ih => exact Nat.le_trans ih (MbarrierRing.uses_mono hpos m sl)

/-- Exact floor-division characterization of `valFull`: because every contributor
(`pArr kp sl`, `tmaADeliv sl`, `tmaBDeliv sl`) lies in `{m, m + 1}` where `m` is their
minimum, `valFull / fullWeight = m`. -/
theorem valFull_div_fullWeight {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) (sl : Fin cfg.stages) :
    valFull cfg s sl / cfg.fullWeight =
      min (finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp sl))
          (min (tmaADeliv cfg s sl) (tmaBDeliv cfg s sl)) := by
  set mP := finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp sl)
  set mD := min (tmaADeliv cfg s sl) (tmaBDeliv cfg s sl)
  set m := min mP mD
  have hgeP : ∀ kp, m ≤ pArr cfg s kp sl := fun kp =>
    Nat.le_trans (Nat.min_le_left _ _) (finMin_le cfg.arriveCount_pos _ kp)
  have hgeA : m ≤ tmaADeliv cfg s sl := Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)
  have hgeB : m ≤ tmaBDeliv cfg s sl := Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)
  -- Upper bound: every contributor ≤ m + 1
  have hle_m : ∀ kc : Fin cfg.arriveCount, cArr cfg s kc sl ≤ m := by
    intro kc
    have hcP : ∀ kp, cArr cfg s kc sl ≤ pArr cfg s kp sl := fun kp =>
      Nat.le_trans (cArr_le_cWait (s := s) kc sl).1 (inv.consBehindProd sl kp kc)
    have hcA : cArr cfg s kc sl ≤ tmaADeliv cfg s sl :=
      Nat.le_trans (cArr_le_cWait (s := s) kc sl).1 (inv.consBehindTmaA sl kc)
    have hcB : cArr cfg s kc sl ≤ tmaBDeliv cfg s sl :=
      Nat.le_trans (cArr_le_cWait (s := s) kc sl).1 (inv.consBehindTmaB sl kc)
    have hcMP : cArr cfg s kc sl ≤ mP := le_finMin cfg.arriveCount_pos _ hcP
    omega
  have hcm := hle_m cfg.leaderIdx
  have hleP : ∀ kp, pArr cfg s kp sl ≤ m + 1 := fun kp => by
    have h1 := (pArr_le_pWait (s := s) kp sl).1
    have h2 := inv.prodBehindCons sl kp cfg.leaderIdx
    omega
  have hleA : tmaADeliv cfg s sl ≤ m + 1 := by
    have h1 := inv.delivALeIssued sl
    have h2 := tmaAIssued_le_pWait inv.cursors sl
    have h3 := inv.prodBehindCons sl cfg.leaderIdx cfg.leaderIdx
    omega
  have hleB : tmaBDeliv cfg s sl ≤ m + 1 := by
    have h1 := inv.delivBLeIssued sl
    have h2 := Nat.le_trans (tmaBIssued_le_tmaAIssued inv.cursors sl).2 (tmaAIssued_le_pWait inv.cursors sl).2
    have h3 := inv.prodBehindCons sl cfg.leaderIdx cfg.leaderIdx
    omega
  -- Lower bound on valFull: m * fullWeight ≤ valFull
  have hlo : m * cfg.fullWeight ≤ valFull cfg s sl := by
    have hs := fin_sum_ge (f := fun kp => pArr cfg s kp sl) (m := m) hgeP
    have hA : m * cfg.bytesA ≤ tmaADeliv cfg s sl * cfg.bytesA := Nat.mul_le_mul_right _ hgeA
    have hB : m * cfg.bytesB ≤ tmaBDeliv cfg s sl * cfg.bytesB := Nat.mul_le_mul_right _ hgeB
    unfold valFull RingConfig.fullWeight
    have := Nat.mul_comm cfg.arriveCount m
    have := Nat.mul_add m (cfg.arriveCount + cfg.bytesA) cfg.bytesB
    have := Nat.mul_add m cfg.arriveCount cfg.bytesA
    omega
  -- Strict upper bound: valFull < (m + 1) * fullWeight because some contributor equals m
  have hhi : valFull cfg s sl < (m + 1) * cfg.fullWeight := by
    have hsumLe := fin_sum_le (f := fun kp => pArr cfg s kp sl) (m := m + 1) hleP
    have hALe : tmaADeliv cfg s sl * cfg.bytesA ≤ (m + 1) * cfg.bytesA := Nat.mul_le_mul_right _ hleA
    have hBLe : tmaBDeliv cfg s sl * cfg.bytesB ≤ (m + 1) * cfg.bytesB := Nat.mul_le_mul_right _ hleB
    have hbytesA := cfg.bytesA_pos
    have hbytesB := cfg.bytesB_pos
    unfold valFull RingConfig.fullWeight
    have := Nat.mul_comm cfg.arriveCount (m + 1)
    have hmul1 := Nat.mul_add (m + 1) (cfg.arriveCount + cfg.bytesA) cfg.bytesB
    have hmul2 := Nat.mul_add (m + 1) cfg.arriveCount cfg.bytesA
    have hcases : m = mP ∨ m = tmaADeliv cfg s sl ∨ m = tmaBDeliv cfg s sl := by omega
    rcases hcases with hmP | hmA | hmB
    · obtain ⟨kp₀, hkp₀⟩ := finMin_attained cfg.arriveCount_pos (fun kp => pArr cfg s kp sl)
      have hlt0 : pArr cfg s kp₀ sl < m + 1 := by omega
      have hsumLt := fin_sum_lt_of_exists_lt (f := fun kp => pArr cfg s kp sl) (m := m + 1)
        hleP (k₀ := kp₀) hlt0
      omega
    · have hALt : tmaADeliv cfg s sl * cfg.bytesA < (m + 1) * cfg.bytesA := by
        rw [← hmA, Nat.succ_mul]; omega
      omega
    · have hBLt : tmaBDeliv cfg s sl * cfg.bytesB < (m + 1) * cfg.bytesB := by
        rw [← hmB, Nat.succ_mul]; omega
      omega
  have hpos := cfg.fullWeight_pos
  have hdiv1 : m ≤ valFull cfg s sl / cfg.fullWeight :=
    (Nat.le_div_iff_mul_le hpos).mpr hlo
  have hdiv2 : valFull cfg s sl / cfg.fullWeight < m + 1 :=
    (Nat.div_lt_iff_lt_mul hpos).mpr hhi
  omega

/-- Exact floor-division characterization of `valEmpty`:
`valEmpty / emptyWeight = min_kc (cArr kc sl) = uses stages (min_kc cIter kc) sl`. -/
theorem valEmpty_div_emptyWeight {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) (sl : Fin cfg.stages) :
    valEmpty cfg s sl / cfg.emptyWeight =
      MbarrierRing.uses cfg.stages (finMin cfg.arriveCount_pos (cIter cfg s)) sl := by
  set j := finMin cfg.arriveCount_pos (cIter cfg s)
  set m := MbarrierRing.uses cfg.stages j sl
  have hgeC : ∀ kc, m ≤ cArr cfg s kc sl := fun kc => by
    unfold cArr; exact uses_monotone_le cfg.stages_pos (finMin_le cfg.arriveCount_pos _ kc) sl
  obtain ⟨kc₀, hkc₀⟩ := finMin_attained cfg.arriveCount_pos (cIter cfg s)
  have heq0 : cArr cfg s kc₀ sl = m := by unfold cArr; rw [hkc₀]
  have hleC : ∀ kc, cArr cfg s kc sl ≤ m + 1 := fun kc => by
    have h1 := (cArr_le_cWait (s := s) kc sl).1
    have h2 := inv.consBehindProd sl cfg.leaderIdx kc
    have h3 := (pArr_le_pWait (s := s) cfg.leaderIdx sl).1
    have h4 := inv.prodBehindCons sl cfg.leaderIdx kc₀
    omega
  have hlo : m * cfg.emptyWeight ≤ valEmpty cfg s sl := by
    unfold valEmpty RingConfig.emptyWeight
    rw [Nat.mul_comm]
    exact fin_sum_ge (f := fun kc => cArr cfg s kc sl) (m := m) hgeC
  have hhi : valEmpty cfg s sl < (m + 1) * cfg.emptyWeight := by
    unfold valEmpty RingConfig.emptyWeight
    rw [Nat.mul_comm]
    have hlt0 : cArr cfg s kc₀ sl < m + 1 := by omega
    exact fin_sum_lt_of_exists_lt (f := fun kc => cArr cfg s kc sl) (m := m + 1)
      hleC (k₀ := kc₀) hlt0
  have hpos := cfg.emptyWeight_pos
  have hdiv1 : m ≤ valEmpty cfg s sl / cfg.emptyWeight :=
    (Nat.le_div_iff_mul_le hpos).mpr hlo
  have hdiv2 : valEmpty cfg s sl / cfg.emptyWeight < m + 1 :=
    (Nat.div_lt_iff_lt_mul hpos).mpr hhi
  omega

/-- `projectState` on the initial configuration equals `(abstractKernel cfg).init`. -/
theorem projectState_init {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {init : DistState} :
    projectState cfg ((ringLaunch cfg r).initial init) = (abstractKernel cfg).init := by
  set s₀ := (ringLaunch cfg r).initial init
  have hp0 : ∀ kp, pIter cfg s₀ kp = 0 := fun kp => by
    unfold pIter; simp [s₀, Launch.initial, ringLaunch, cfg.findProd_prodProg]
  have hc0 : ∀ kc, cIter cfg s₀ kc = 0 := fun kc => by
    unfold cIter; simp [s₀, Launch.initial, ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread]
  have hcw0 : ∀ kc, cPastWait cfg s₀ kc = Bool.false := fun kc => by
    unfold cPastWait; simp [s₀, Launch.initial, ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread]
  have hpp0 : s₀.pc cfg.prodLeader = some (.ready (.prodWait 0)) := by
    rw [← cfg.prodProg_leader]
    simp only [s₀, Launch.initial, ringLaunch, cfg.findProd_prodProg, Option.map]
  have hj0 : finMin cfg.arriveCount_pos (cIter cfg s₀) = 0 := by
    have := finMin_le cfg.arriveCount_pos (cIter cfg s₀) cfg.leaderIdx
    rw [hc0] at this; omega
  have hpArr0 : ∀ kp sl, pArr cfg s₀ kp sl = 0 := fun kp sl => by simp [pArr, hp0, MbarrierRing.uses]
  have hcArr0 : ∀ kc sl, cArr cfg s₀ kc sl = 0 := fun kc sl => by simp [cArr, hc0, MbarrierRing.uses]
  have hdelA0 : ∀ sl, tmaADeliv cfg s₀ sl = 0 := fun sl => by simp [s₀, Launch.initial, tmaADeliv]
  have hdelB0 : ∀ sl, tmaBDeliv cfg s₀ sl = 0 := fun sl => by simp [s₀, Launch.initial, tmaBDeliv]
  have hissA0 : ∀ sl, tmaAIssued cfg s₀ sl = 0 := fun sl => by
    simp [tmaAIssued, hp0, pPastIssueA, hpp0, MbarrierRing.uses]
  have hvF0 : ∀ sl, valFull cfg s₀ sl = 0 := fun sl => by
    unfold valFull; rw [hdelA0, hdelB0]
    have hfn : (fun kp => pArr cfg s₀ kp sl) = (fun _ => 0) := funext fun kp => hpArr0 kp sl
    rw [hfn, fin_sum_zero]; simp
  have hvE0 : ∀ sl, valEmpty cfg s₀ sl = 0 := fun sl => by
    unfold valEmpty
    have hfn : (fun kc => cArr cfg s₀ kc sl) = (fun _ => 0) := funext fun kc => hcArr0 kc sl
    rw [hfn, fin_sum_zero]
  apply MbarrierRing.State.ext
  · exact hp0 cfg.leaderIdx
  · simp [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hpp0]
  · exact hj0
  · simp only [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hj0]
    have hnotall : (List.finRange cfg.arriveCount).all
        (fun kc => decide (0 < cIter cfg s₀ kc) || cPastWait cfg s₀ kc) = Bool.false := by
      by_cases hall : (List.finRange cfg.arriveCount).all
          (fun kc => decide (0 < cIter cfg s₀ kc) || cPastWait cfg s₀ kc) = Bool.true
      · rw [List.all_eq_true] at hall
        have hmem := hall cfg.leaderIdx (List.mem_finRange _)
        simp [hc0, hcw0] at hmem
      · exact Bool.eq_false_iff.mpr hall
    simp [hnotall]
  · funext sl; simp [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hvF0]
  · funext sl; simp [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hvE0]
  · funext sl; simp [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hvF0, hpArr0]
  · funext sl; simp [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hdelA0, hdelB0, hissA0]
  · funext sl; simp [projectState, abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.init, hdelA0, hdelB0]

/-- Helper: `projectState` is preserved by `step.segment` (0 abstract steps). -/
theorem projectState_step_segment {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s)
    {a : Agent} {pc : RingPC} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((ringLaunch cfg r).program a).segment pc)
    (_success : seg.run s.mem = some mem) :
    projectState cfg { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((ringLaunch cfg r).program a).next pc s.mem).cursor } =
    projectState cfg s := by
  set s' : Config RingPC := { s with
    mem := mem
    history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc a (((ringLaunch cfg r).program a).next pc s.mem).cursor }
  -- Every counter and abstract PC is unchanged by a segment step!
  have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
    cases hp : cfg.findProd a with
    | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
    | none =>
      cases hc : cfg.findCons a with
      | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
      | none =>
        have hnone := inv.cursors.1 a hp hc
        rw [hnone] at atPC; cases atPC
  have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
    simp [s', tmaADeliv, List.countP_append, isDelivA]
  have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
    simp [s', tmaBDeliv, List.countP_append, isDelivB]
  rcases hact with ⟨k₀, rfl⟩ | ⟨k₀, rfl⟩
  · have hcur0 := inv.cursors.2.1 k₀; rw [atPC] at hcur0
    have hnx : ((ringLaunch cfg r).program (cfg.prodProg k₀)).next pc s.mem =
        (prodProgram cfg r k₀).next pc s.mem := by
      simp [ringLaunch, cfg.findProd_prodProg]
    have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
      by_cases hk : kp = k₀
      · subst hk; unfold pIter; dsimp only [s']; rw [Function.update_self, hnx, atPC]
        cases pc with
        | prodWait ko =>
          by_cases hlt : ko < cfg.iters
          · simp [prodProgram, hlt, Next.cursor]; by_cases hz : kp.val = 0 <;> simp [hz]
          · have hko : ko = cfg.iters := by omega
            subst hko; simp [prodProgram, Next.cursor]
        | prodIssueA ko =>
          rcases hcur0 with ⟨hz, _⟩; simp [prodProgram, hz, Next.cursor]
        | prodIssueB ko =>
          rcases hcur0 with ⟨hz, _⟩; simp [prodProgram, hz, Next.cursor]
        | prodArrive ko => simp [prodProgram, Next.cursor]
        | consWait _ => exact absurd hcur0 id
        | consGemm _ => exact absurd hcur0 id
      · unfold pIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
    have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
      by_cases hk : k₀ = cfg.leaderIdx
      · subst hk; unfold pPastIssueA; dsimp only [s']
        rw [cfg.prodProg_leader] at atPC hnx ⊢; rw [Function.update_self, hnx, atPC]
        cases pc with
        | prodWait ko =>
          by_cases hlt : ko < cfg.iters
          · simp [prodProgram, hlt, Next.cursor, RingConfig.leaderIdx]
          · simp [prodProgram, hlt, Next.cursor]
        | prodIssueA ko => simp [prodProgram, Next.cursor, RingConfig.leaderIdx]
        | prodIssueB ko => simp [prodProgram, Next.cursor, RingConfig.leaderIdx]
        | prodArrive ko => simp [prodProgram, Next.cursor]
        | consWait _ => exact absurd hcur0 id
        | consGemm _ => exact absurd hcur0 id
      · unfold pPastIssueA; dsimp only [s']
        rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
    have hpp : (projectState cfg s').pp = (projectState cfg s).pp := by
      by_cases hk : k₀ = cfg.leaderIdx
      · subst hk; dsimp only [projectState, s']
        rw [cfg.prodProg_leader] at atPC hnx ⊢; rw [Function.update_self, hnx, atPC]
        cases pc with
        | prodWait ko =>
          by_cases hlt : ko < cfg.iters <;> simp [prodProgram, hlt, Next.cursor, RingConfig.leaderIdx]
        | prodIssueA ko => simp [prodProgram, Next.cursor, RingConfig.leaderIdx]
        | prodIssueB ko => simp [prodProgram, Next.cursor, RingConfig.leaderIdx]
        | prodArrive ko => simp [prodProgram, Next.cursor]
        | consWait _ => exact absurd hcur0 id
        | consGemm _ => exact absurd hcur0 id
      · dsimp only [projectState, s']
        rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
    have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
      unfold cIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
    have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
      unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
    have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
    have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
    have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
    have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
    have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
    apply MbarrierRing.State.ext
    · exact hpi cfg.leaderIdx
    · exact hpp
    · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
    · simp only [projectState]
      have hfn1 : cIter cfg s' = cIter cfg s := funext hci
      have hfn2 : cPastWait cfg s' = cPastWait cfg s := funext hcw
      rw [hfn1, hfn2]
    · funext sl; simp [projectState, hvF]
    · funext sl; simp [projectState, hvE]
    · funext sl; simp [projectState, hvF, hpArr]
    · funext sl; simp [projectState, hdelA, hdelB, hissA]
    · funext sl; simp [projectState, hdelA, hdelB]
  · have hcur0 := inv.cursors.2.2 k₀; rw [atPC] at hcur0
    have hnx : ((ringLaunch cfg r).program (cfg.consThread k₀)).next pc s.mem =
        (consProgram cfg r k₀).next pc s.mem := by
      simp [ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread]
    have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
      unfold pIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
    have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
      unfold pPastIssueA; dsimp only [s']
      rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
    have hpp : (projectState cfg s').pp = (projectState cfg s).pp := by
      dsimp only [projectState, s']
      rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
    have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
      by_cases hk : kc = k₀
      · subst hk; unfold cIter; dsimp only [s']; rw [Function.update_self, hnx, atPC]
        cases pc with
        | consWait ko =>
          by_cases hlt : ko < cfg.iters
          · simp [consProgram, hlt, Next.cursor]
          · have hko : ko = cfg.iters := by omega
            subst hko; simp [consProgram, Next.cursor]
        | consGemm ko => simp [consProgram, Next.cursor]
        | prodWait _ => exact absurd hcur0 id
        | prodIssueA _ => exact absurd hcur0 id
        | prodIssueB _ => exact absurd hcur0 id
        | prodArrive _ => exact absurd hcur0 id
      · unfold cIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
    have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
      by_cases hk : kc = k₀
      · subst hk; unfold cPastWait; dsimp only [s']; rw [Function.update_self, hnx, atPC]
        cases pc with
        | consWait ko =>
          by_cases hlt : ko < cfg.iters <;> simp [consProgram, hlt, Next.cursor]
        | consGemm ko => simp [consProgram, Next.cursor]
        | prodWait _ => exact absurd hcur0 id
        | prodIssueA _ => exact absurd hcur0 id
        | prodIssueB _ => exact absurd hcur0 id
        | prodArrive _ => exact absurd hcur0 id
      · unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
    have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
    have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
    have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
    have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
    have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
    apply MbarrierRing.State.ext
    · exact hpi cfg.leaderIdx
    · exact hpp
    · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
    · simp only [projectState]
      have hfn1 : cIter cfg s' = cIter cfg s := funext hci
      have hfn2 : cPastWait cfg s' = cPastWait cfg s := funext hcw
      rw [hfn1, hfn2]
    · funext sl; simp [projectState, hvF]
    · funext sl; simp [projectState, hvE]
    · funext sl; simp [projectState, hvF, hpArr]
    · funext sl; simp [projectState, hdelA, hdelB, hissA]
    · funext sl; simp [projectState, hdelA, hdelB]

/-- Helper: `Reachable` preservation under `step.fire` (0, 1, or 2 abstract steps). -/
theorem projectState_step_fire {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s)
    (hreach : (abstractKernel cfg).Reachable (projectState cfg s))
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → RingPC}
    {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (events : FireGroup (ringLaunch cfg r) a s.toMachine (h :: t) final values) :
    (abstractKernel cfg).Reachable
      (projectState cfg { final with pc := Function.update s.pc a (some (.ready (k values))) }) := by
  have inv' : RingInv cfg r { final with pc := Function.update s.pc a (some (.ready (k values))) } :=
    inv.step_fire atPC events
  have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
    cases hp : cfg.findProd a with
    | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
    | none =>
      cases hc : cfg.findCons a with
      | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
      | none =>
        have hnone := inv.cursors.1 a hp hc
        rw [hnone] at atPC; cases atPC
  rcases hact with ⟨k₀, rfl⟩ | ⟨k₀, rfl⟩
  · have hcur0 := inv.cursors.2.1 k₀; rw [atPC] at hcur0
    obtain ⟨rfl, hcases⟩ := hcur0
    obtain ⟨mem, pend, v, hfire, rfl, rfl⟩ := fireGroup_singleton events
    rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨hk0, ko, hltko, rfl, rfl⟩ |
      ⟨hk0, ko, hltko, rfl, rfl⟩ | ⟨ko, hltko, rfl, rfl⟩
    · -- Case P1: prodEmptyWait
      obtain ⟨rfl, rfl, hen⟩ := prodEmptyWait_fire inv hfire
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued (cfg.prodProg k₀) (cfg.prodEmptyWaitEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.prodProg k₀)
          (some (.ready (if k₀.val = 0 then .prodIssueA ko else .prodArrive ko))) }
      have hpi0 : pIter cfg s k₀ = ko := by unfold pIter; rw [atPC]; by_cases hz : k₀.val = 0 <;> simp [hz]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        by_cases hk : kp = k₀
        · subst hk; rw [hpi0]; unfold pIter; dsimp only [s']; rw [Function.update_self]; split_ifs <;> rfl
        · unfold pIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk; unfold pPastIssueA; dsimp only [s']
          rw [cfg.prodProg_leader] at atPC ⊢; rw [Function.update_self, atPC]; simp [RingConfig.leaderIdx]
        · unfold pPastIssueA; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
      have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
      by_cases hk : k₀ = cfg.leaderIdx
      · subst hk
        have hlock := emptyWait_lockstep inv (kp := cfg.leaderIdx) (ko := ko)
          (by rw [pArr, hpi0, uses_eq_div_of_slot]) hen
        have heq_empty : (projectState cfg s).emptyBar ((abstractKernel cfg).slot (projectState cfg s).i) =
            ko / cfg.stages := by
          have hsl_eq : (abstractKernel cfg).slot (projectState cfg s).i = cfg.slot ko :=
            Fin.ext (by simp [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.slot,
              projectState, hpi0, RingConfig.slot])
          rw [hsl_eq]; dsimp only [projectState]
          rw [valEmpty_div_emptyWeight inv]
          obtain ⟨kc₀, hkc₀⟩ := finMin_attained cfg.arriveCount_pos (cIter cfg s)
          have hge : ko / cfg.stages ≤ MbarrierRing.uses cfg.stages (finMin cfg.arriveCount_pos (cIter cfg s)) (cfg.slot ko) := by
            rw [← hkc₀]; exact hlock kc₀
          have hle : MbarrierRing.uses cfg.stages (finMin cfg.arriveCount_pos (cIter cfg s)) (cfg.slot ko) ≤ ko / cfg.stages := by
            rw [← hkc₀]
            have h1 := (cArr_le_cWait (s := s) kc₀ (cfg.slot ko)).1
            have h2 := inv.consBehindProd (cfg.slot ko) cfg.leaderIdx kc₀
            rw [pArr, hpi0, uses_eq_div_of_slot] at h2; unfold cArr at h1; omega
          omega
        have hpass : (abstractKernel cfg).reading.passes
            ((projectState cfg s).emptyBar ((abstractKernel cfg).slot (projectState cfg s).i))
            ((abstractKernel cfg).emptyParity (projectState cfg s).i) := by
          rw [heq_empty]
          simp only [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Reading.passes, projectState, hpi0,
            MbarrierRing.xor_one_mod_two]
          omega
        have hpp_old : (projectState cfg s).pp = .wait := by
          dsimp only [projectState]; rw [cfg.prodProg_leader] at atPC; rw [atPC]; simp [RingConfig.leaderIdx]
        have hstep := MbarrierRing.Kernel.Step.producerWait (k := abstractKernel cfg) (projectState cfg s)
          hpp_old (by dsimp only [projectState, abstractKernel, MbarrierRing.barrierPipe]; rw [hpi0]; exact hltko) hpass
        have hst : projectState cfg s' = { projectState cfg s with pp := .issue } := by
          apply MbarrierRing.State.ext
          · exact hpi cfg.leaderIdx
          · dsimp only [projectState, s']
            rw [cfg.prodProg_leader, Function.update_self]; simp [RingConfig.leaderIdx]
          · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
          · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci,
              show cPastWait cfg s' = cPastWait cfg s from funext hcw]
          · funext sl; dsimp only [projectState]; rw [hvF]
          · funext sl; dsimp only [projectState]; rw [hvE]
          · funext sl; dsimp only [projectState]; rw [hvF, hpArr]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB]
        rw [hst]; exact hreach.step hstep
      · -- Non-leader empty wait: pure stutter!
        have hst : projectState cfg s' = projectState cfg s := by
          apply MbarrierRing.State.ext
          · exact hpi cfg.leaderIdx
          · dsimp only [projectState, s']
            rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
          · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
          · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci,
              show cPastWait cfg s' = cPastWait cfg s from funext hcw]
          · funext sl; dsimp only [projectState]; rw [hvF]
          · funext sl; dsimp only [projectState]; rw [hvE]
          · funext sl; dsimp only [projectState]; rw [hvF, hpArr]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB]
        rw [hst]; exact hreach
    · -- Case P2: prodTmaA (1 abstract step: producerIssue)
      obtain rfl : k₀ = cfg.leaderIdx := Fin.ext hk0
      rw [cfg.prodProg_leader] at atPC ⊢
      obtain ⟨rfl, rfl, rfl⟩ := prodTmaA_fire hfire
      set newO : Outstanding := ⟨cfg.prodLeader, cfg.tmaATransfer ko, s.history.length, none⟩
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued cfg.prodLeader (cfg.prodTmaAEmission r ko)],
        pending := newO :: s.pending,
        pc := Function.update s.pc cfg.prodLeader (some (.ready (.prodIssueB ko))) }
      have hpi0 : pIter cfg s cfg.leaderIdx = ko := by unfold pIter; rw [cfg.prodProg_leader, atPC]
      have hpw0 : pPastWait cfg s cfg.leaderIdx = Bool.true := by unfold pPastWait; rw [cfg.prodProg_leader, atPC]
      have hpia0 : pPastIssueA cfg s = Bool.false := by unfold pPastIssueA; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        by_cases hk : kp = cfg.leaderIdx
        · subst hk; rw [hpi0]; unfold pIter; rw [cfg.prodProg_leader]; dsimp only [s']; rw [Function.update_self]
        · unfold pIter; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
      have hpia : pPastIssueA cfg s' = Bool.true := by unfold pPastIssueA; dsimp only [s']; rw [Function.update_self]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
        unfold tmaAIssued; rw [hpi, hpi0, hpia, hpia0]; simp
      have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
      have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
      have hdelA_eq : tmaADeliv cfg s (cfg.slot ko) = ko / cfg.stages := by
        have h1 := inv.delivALeIssued (cfg.slot ko)
        unfold tmaAIssued at h1; rw [hpi0, hpia0, uses_eq_div_of_slot] at h1; simp at h1
        have hpw_eq : pWait cfg s cfg.leaderIdx (cfg.slot ko) = ko / cfg.stages + 1 := by
          unfold pWait; rw [hpi0, hpw0, uses_eq_div_of_slot]; simp
        have h2 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
        have h3 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
        have h4 := inv.consBehindTmaA (cfg.slot ko) cfg.leaderIdx
        omega
      have hissA_eq : tmaAIssued cfg s (cfg.slot ko) = ko / cfg.stages := by
        unfold tmaAIssued; rw [hpi0, hpia0, uses_eq_div_of_slot]; simp
      have hpp_old : (projectState cfg s).pp = .issue := by
        dsimp only [projectState]; rw [atPC]
      have hstep := MbarrierRing.Kernel.Step.producerIssue (k := abstractKernel cfg) (projectState cfg s) hpp_old
      have hst : projectState cfg s' =
          { projectState cfg s with
            pp := .arrive,
            pending := Function.update (projectState cfg s).pending
              ((abstractKernel cfg).slot (projectState cfg s).i) (some (projectState cfg s).i) } := by
        apply MbarrierRing.State.ext
        · exact hpi cfg.leaderIdx
        · dsimp only [projectState, s']; rw [Function.update_self]
        · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
        · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci,
            show cPastWait cfg s' = cPastWait cfg s from funext hcw]
        · funext sl; simp [projectState, hvF]
        · funext sl; simp [projectState, hvE]
        · funext sl; simp [projectState, hvF, hpArr]
        · funext sl
          have hsl_eq : (abstractKernel cfg).slot (projectState cfg s).i = cfg.slot ko :=
            Fin.ext (by simp [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.slot,
              projectState, hpi0, RingConfig.slot])
          rw [hsl_eq]; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
          by_cases hsl : sl = cfg.slot ko
          · subst hsl
            simp only [Function.update_self, ↓reduceIte, hissA_eq, Nat.add_sub_cancel]
            have hlt : min (tmaADeliv cfg s (cfg.slot ko)) (tmaBDeliv cfg s (cfg.slot ko)) < ko / cfg.stages + 1 := by
              rw [hdelA_eq]; omega
            rw [if_pos hlt, slot_mul_eq, hpi0]
          · simp only [Function.update_of_ne hsl, Ne.symm hsl, ↓reduceIte, Nat.add_zero]
        · funext sl; simp [projectState, hdelA, hdelB]
      rw [hst]; exact hreach.step hstep
    · -- Case P3: prodTmaB (pure stutter: 0 abstract steps)
      obtain rfl : k₀ = cfg.leaderIdx := Fin.ext hk0
      rw [cfg.prodProg_leader] at atPC ⊢
      obtain ⟨rfl, rfl, rfl⟩ := prodTmaB_fire hfire
      set newO : Outstanding := ⟨cfg.prodLeader, cfg.tmaBTransfer ko, s.history.length, none⟩
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued cfg.prodLeader (cfg.prodTmaBEmission r ko)],
        pending := newO :: s.pending,
        pc := Function.update s.pc cfg.prodLeader (some (.ready (.prodArrive ko))) }
      have hpi0 : pIter cfg s cfg.leaderIdx = ko := by unfold pIter; rw [cfg.prodProg_leader, atPC]
      have hpia0 : pPastIssueA cfg s = Bool.true := by unfold pPastIssueA; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        by_cases hk : kp = cfg.leaderIdx
        · subst hk; rw [hpi0]; unfold pIter; rw [cfg.prodProg_leader]; dsimp only [s']; rw [Function.update_self]
        · unfold pIter; dsimp only [s']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e)))]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        rw [hpia0]; unfold pPastIssueA; dsimp only [s']; rw [Function.update_self]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx kc).symm)]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
      have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
      have hst : projectState cfg s' = projectState cfg s := by
        apply MbarrierRing.State.ext
        · exact hpi cfg.leaderIdx
        · dsimp only [projectState, s']; rw [Function.update_self, atPC]
        · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
        · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci,
            show cPastWait cfg s' = cPastWait cfg s from funext hcw]
        · funext sl; dsimp only [projectState]; rw [hvF]
        · funext sl; dsimp only [projectState]; rw [hvE]
        · funext sl; dsimp only [projectState]; rw [hvF, hpArr]
        · funext sl; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
        · funext sl; dsimp only [projectState]; rw [hdelA, hdelB]
      rw [hst]; exact hreach
    · -- Case P4: prodFullArrive (0, 1, or 2 abstract steps: producerArrive and/or complete)
      obtain ⟨rfl, rfl, rfl⟩ := prodFullArrive_fire inv hfire
      set s' : Config RingPC := {
        mem := cfg.cells.put s.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (valFull cfg s (cfg.slot ko) + 1)),
        history := s.history ++ [.issued (cfg.prodProg k₀) (cfg.prodFullArriveEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.prodProg k₀) (some (.ready (.prodWait (ko + 1)))) }
      have hpi0 : pIter cfg s k₀ = ko := by unfold pIter; rw [atPC]; simp
      have hpi : ∀ kp, pIter cfg s' kp = if kp = k₀ then ko + 1 else pIter cfg s kp := fun kp => by
        by_cases hk : kp = k₀
        · subst hk; unfold pIter; dsimp only [s']; rw [Function.update_self]; simp
        · unfold pIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]; simp [hk]
      have hpia0_lead : k₀ = cfg.leaderIdx → pPastIssueA cfg s = Bool.true := fun h => by
        subst h; unfold pPastIssueA; rw [cfg.prodProg_leader] at atPC; rw [atPC]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl =
          pArr cfg s kp sl + if kp = k₀ ∧ cfg.slot ko = sl then 1 else 0 := fun kp sl => by
        by_cases hk : kp = k₀
        · subst hk; unfold pArr; rw [hpi, if_pos rfl, hpi0, uses_succ_eq]
          by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · unfold pArr; rw [hpi, if_neg hk]; simp [hk]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by
        by_cases hk : k₀ = cfg.leaderIdx
        · subst hk; unfold tmaAIssued
          have hpia' : pPastIssueA cfg s' = Bool.false := by
            unfold pPastIssueA; dsimp only [s']; rw [cfg.prodProg_leader, Function.update_self]
          rw [hpi, if_pos rfl, hpi0, hpia', hpia0_lead rfl, uses_succ_eq]; simp
        · have hpia' : pPastIssueA cfg s' = pPastIssueA cfg s := by
            unfold pPastIssueA; dsimp only [s']
            rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
          unfold tmaAIssued; rw [hpi, if_neg (Ne.symm hk), hpia']
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        unfold cIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcw : ∀ kc, cPastWait cfg s' kc = cPastWait cfg s kc := fun kc => by
        unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
      have hfb_other : ∀ sl, sl ≠ cfg.slot ko →
          valFull cfg s' sl / cfg.fullWeight = valFull cfg s sl / cfg.fullWeight := fun sl hsl => by
        have hv : valFull cfg s' sl = valFull cfg s sl := by
          unfold valFull; rw [hdelA, hdelB]
          have hfn : (fun kp => pArr cfg s' kp sl) = (fun kp => pArr cfg s kp sl) := by
            funext kp; rw [hpArr]; simp [Ne.symm hsl]
          rw [hfn]
        rw [hv]
      -- Compute fullBar at `cfg.slot ko` before and after
      have hfb_old := valFull_div_fullWeight inv (cfg.slot ko)
      have hfb_new := valFull_div_fullWeight inv' (cfg.slot ko)
      have hmin_old_le : valFull cfg s (cfg.slot ko) / cfg.fullWeight ≤ ko / cfg.stages := by
        rw [hfb_old]
        have h1 := finMin_le cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) k₀
        rw [pArr, hpi0, uses_eq_div_of_slot] at h1; omega
      have hmin_new_le : valFull cfg s' (cfg.slot ko) / cfg.fullWeight ≤ ko / cfg.stages + 1 := by
        rw [hfb_new]
        have h1 := finMin_le cfg.arriveCount_pos (fun kp => pArr cfg s' kp (cfg.slot ko)) k₀
        rw [hpArr, if_pos ⟨rfl, rfl⟩, pArr, hpi0, uses_eq_div_of_slot] at h1; omega
      have hmin_mono : valFull cfg s (cfg.slot ko) / cfg.fullWeight ≤
          valFull cfg s' (cfg.slot ko) / cfg.fullWeight := by
        rw [hfb_old, hfb_new, hdelA, hdelB]
        have hmP : finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) ≤
            finMin cfg.arriveCount_pos (fun kp => pArr cfg s' kp (cfg.slot ko)) := by
          apply le_finMin; intro kp
          have := finMin_le cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) kp
          rw [hpArr]; omega
        omega
      have hfb_eq : valFull cfg s (cfg.slot ko) / cfg.fullWeight = ko / cfg.stages := by
        rw [hfb_old]
        have hpw_eq : pWait cfg s k₀ (cfg.slot ko) = ko / cfg.stages + 1 := by
          have hpw0 : pPastWait cfg s k₀ = Bool.true := by unfold pPastWait; rw [atPC]
          unfold pWait; rw [hpi0, hpw0, uses_eq_div_of_slot]; simp
        have hcm := inv.prodBehindCons (cfg.slot ko) k₀ cfg.leaderIdx
        have hgeP : ko / cfg.stages ≤ finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) := by
          apply le_finMin; intro kp
          have h1 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
          have h2 := inv.consBehindProd (cfg.slot ko) kp cfg.leaderIdx
          omega
        have hgeA : ko / cfg.stages ≤ tmaADeliv cfg s (cfg.slot ko) := by
          have h1 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
          have h2 := inv.consBehindTmaA (cfg.slot ko) cfg.leaderIdx; omega
        have hgeB : ko / cfg.stages ≤ tmaBDeliv cfg s (cfg.slot ko) := by
          have h1 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
          have h2 := inv.consBehindTmaB (cfg.slot ko) cfg.leaderIdx; omega
        have hle := hmin_old_le; rw [hfb_old] at hle; omega
      have hmin_step : valFull cfg s' (cfg.slot ko) / cfg.fullWeight ≤
          valFull cfg s (cfg.slot ko) / cfg.fullWeight + 1 := by
        rw [hfb_old, hfb_new, hdelA, hdelB]
        obtain ⟨kp₁, hkp₁⟩ := finMin_attained cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko))
        have h1 := finMin_le cfg.arriveCount_pos (fun kp => pArr cfg s' kp (cfg.slot ko)) kp₁
        rw [hpArr] at h1; split_ifs at h1 <;> omega
      by_cases hk : k₀ = cfg.leaderIdx
      · subst hk
        -- Leader fires `prodFullArrive`: first `producerArrive`, then possibly `complete`
        have hpp_old : (projectState cfg s).pp = .arrive := by
          dsimp only [projectState]; rw [cfg.prodProg_leader] at atPC; rw [atPC]
        have hsl_eq : (abstractKernel cfg).slot (projectState cfg s).i = cfg.slot ko :=
          Fin.ext (by simp [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.slot,
            projectState, hpi0, RingConfig.slot])
        have hstep1 := MbarrierRing.Kernel.Step.producerArrive (k := abstractKernel cfg)
          (projectState cfg s) hpp_old
        have hreach1 := hreach.step hstep1
        set mid := { projectState cfg s with
          pp := .wait, i := (projectState cfg s).i + 1,
          arrived := Function.update (projectState cfg s).arrived
            ((abstractKernel cfg).slot (projectState cfg s).i) Bool.true }
        by_cases hinc : valFull cfg s' (cfg.slot ko) / cfg.fullWeight =
            valFull cfg s (cfg.slot ko) / cfg.fullWeight
        · -- Only `producerArrive`!
          have hst : projectState cfg s' = mid := by
            apply MbarrierRing.State.ext
            · simp [projectState, mid, hpi, hpi0]
            · dsimp only [projectState, mid, s']; rw [cfg.prodProg_leader, Function.update_self]
            · simp only [projectState, mid]; rw [show cIter cfg s' = cIter cfg s from funext hci]
            · simp only [projectState, mid]; rw [show cIter cfg s' = cIter cfg s from funext hci,
                show cPastWait cfg s' = cPastWait cfg s from funext hcw]
            · funext sl; dsimp only [projectState, mid]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl; exact hinc
              · exact hfb_other sl hsl
            · funext sl; dsimp only [projectState, mid]; rw [hvE]
            · funext sl; dsimp only [mid]; rw [hsl_eq]; dsimp only [projectState]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl
                rw [Function.update_self, hinc, hpArr, if_pos ⟨rfl, rfl⟩, pArr, hpi0, uses_eq_div_of_slot]
                simp only [decide_eq_true_eq]; omega
              · rw [Function.update_of_ne hsl, hfb_other sl hsl, hpArr, if_neg (fun h => hsl h.2.symm), Nat.add_zero]
            · funext sl; dsimp only [projectState, mid]; rw [hdelA, hdelB, hissA]
            · funext sl; dsimp only [projectState, mid]; rw [hdelA, hdelB]
          rw [hst]; exact hreach1
        · -- Both `producerArrive` AND `complete`!
          have hinc' : valFull cfg s' (cfg.slot ko) / cfg.fullWeight =
              valFull cfg s (cfg.slot ko) / cfg.fullWeight + 1 := by omega
          have hpend_none : mid.pending (cfg.slot ko) = none := by
            dsimp only [mid, projectState]
            have hmd_ge : ko / cfg.stages + 1 ≤ min (tmaADeliv cfg s (cfg.slot ko)) (tmaBDeliv cfg s (cfg.slot ko)) := by
              rw [hfb_new, hdelA, hdelB] at hinc'; omega
            have hiss_eq : tmaAIssued cfg s (cfg.slot ko) = ko / cfg.stages + 1 := by
              unfold tmaAIssued; rw [hpi0, hpia0_lead rfl, uses_eq_div_of_slot]; simp
            rw [if_neg (by omega)]
          have hstep2 := MbarrierRing.Kernel.Step.complete (k := abstractKernel cfg) mid (cfg.slot ko)
            (by dsimp only [mid]; rw [hsl_eq, Function.update_self]) hpend_none
          have hst : projectState cfg s' = { mid with
              arrived := Function.update mid.arrived (cfg.slot ko) Bool.false,
              fullBar := Function.update mid.fullBar (cfg.slot ko) (mid.fullBar (cfg.slot ko) + 1) } := by
            apply MbarrierRing.State.ext
            · simp [projectState, mid, hpi, hpi0]
            · dsimp only [projectState, mid, s']; rw [cfg.prodProg_leader, Function.update_self]
            · simp only [projectState, mid]; rw [show cIter cfg s' = cIter cfg s from funext hci]
            · simp only [projectState, mid]; rw [show cIter cfg s' = cIter cfg s from funext hci,
                show cPastWait cfg s' = cPastWait cfg s from funext hcw]
            · funext sl; dsimp only [projectState, mid]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl; rw [Function.update_self]; exact hinc'
              · rw [Function.update_of_ne hsl]; exact hfb_other sl hsl
            · funext sl; dsimp only [projectState, mid]; rw [hvE]
            · funext sl; dsimp only [mid]; rw [hsl_eq]; dsimp only [projectState]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl
                rw [Function.update_self, hinc', hfb_eq, hpArr, if_pos ⟨rfl, rfl⟩, pArr, hpi0, uses_eq_div_of_slot]
                simp
              · rw [Function.update_of_ne hsl, Function.update_of_ne hsl, hfb_other sl hsl,
                  hpArr, if_neg (fun h => hsl h.2.symm), Nat.add_zero]
            · funext sl; dsimp only [projectState, mid]; rw [hdelA, hdelB, hissA]
            · funext sl; dsimp only [projectState, mid]; rw [hdelA, hdelB]
          rw [hst]; exact hreach1.step hstep2
      · -- Non-leader fires `prodFullArrive`: either stutter or `complete`!
        by_cases hinc : valFull cfg s' (cfg.slot ko) / cfg.fullWeight =
            valFull cfg s (cfg.slot ko) / cfg.fullWeight
        · have hst : projectState cfg s' = projectState cfg s := by
            apply MbarrierRing.State.ext
            · simp [projectState, hpi, Ne.symm hk]
            · dsimp only [projectState, s']
              rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
            · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
            · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci,
                show cPastWait cfg s' = cPastWait cfg s from funext hcw]
            · funext sl; dsimp only [projectState]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl; exact hinc
              · exact hfb_other sl hsl
            · funext sl; simp [projectState, hvE]
            · funext sl; dsimp only [projectState]
              rw [hpArr, if_neg (fun h => hk h.1.symm), Nat.add_zero]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl; rw [hinc]
              · rw [hfb_other sl hsl]
            · funext sl; simp [projectState, hdelA, hdelB, hissA]
            · funext sl; simp [projectState, hdelA, hdelB]
          rw [hst]; exact hreach
        · -- Non-leader completes the full barrier phase!
          have hinc' : valFull cfg s' (cfg.slot ko) / cfg.fullWeight =
              valFull cfg s (cfg.slot ko) / cfg.fullWeight + 1 := by omega
          have hlead_ge : ko / cfg.stages + 1 ≤ pArr cfg s cfg.leaderIdx (cfg.slot ko) := by
            rw [hfb_new] at hinc'
            have h1 := finMin_le cfg.arriveCount_pos (fun kp => pArr cfg s' kp (cfg.slot ko)) cfg.leaderIdx
            rw [hpArr, if_neg (fun h => hk h.1.symm), Nat.add_zero] at h1; omega
          have hlead_le : pArr cfg s cfg.leaderIdx (cfg.slot ko) ≤ ko / cfg.stages + 1 := by
            have h1 := (pArr_le_pWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
            have h2 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
            have h3 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
            have h4 := inv.consBehindProd (cfg.slot ko) k₀ cfg.leaderIdx
            rw [pArr, hpi0, uses_eq_div_of_slot] at h4; omega
          have hlead_eq : pArr cfg s cfg.leaderIdx (cfg.slot ko) = ko / cfg.stages + 1 := by omega
          have harr_old : (projectState cfg s).arrived (cfg.slot ko) = Bool.true := by
            dsimp only [projectState]; rw [hfb_eq, hlead_eq]; simp
          have hpend_none : (projectState cfg s).pending (cfg.slot ko) = none := by
            dsimp only [projectState]
            have hmd_ge : ko / cfg.stages + 1 ≤ min (tmaADeliv cfg s (cfg.slot ko)) (tmaBDeliv cfg s (cfg.slot ko)) := by
              rw [hfb_new, hdelA, hdelB] at hinc'; omega
            have hiss_le : tmaAIssued cfg s (cfg.slot ko) ≤ ko / cfg.stages + 1 := by
              have h1 := tmaAIssued_le_pWait inv.cursors (cfg.slot ko)
              have h2 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
              have h3 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
              have h4 := inv.consBehindProd (cfg.slot ko) k₀ cfg.leaderIdx
              rw [pArr, hpi0, uses_eq_div_of_slot] at h4; omega
            rw [if_neg (by omega)]
          have hstep := MbarrierRing.Kernel.Step.complete (k := abstractKernel cfg) (projectState cfg s)
            (cfg.slot ko) harr_old hpend_none
          have hst : projectState cfg s' = { projectState cfg s with
              arrived := Function.update (projectState cfg s).arrived (cfg.slot ko) Bool.false,
              fullBar := Function.update (projectState cfg s).fullBar (cfg.slot ko)
                ((projectState cfg s).fullBar (cfg.slot ko) + 1) } := by
            apply MbarrierRing.State.ext
            · simp [projectState, hpi, Ne.symm hk]
            · dsimp only [projectState, s']
              rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective (by rw [cfg.prodProg_leader]; exact e.symm)))]
            · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci]
            · simp only [projectState]; rw [show cIter cfg s' = cIter cfg s from funext hci,
                show cPastWait cfg s' = cPastWait cfg s from funext hcw]
            · funext sl; dsimp only [projectState]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl; rw [Function.update_self]; exact hinc'
              · rw [Function.update_of_ne hsl]; exact hfb_other sl hsl
            · funext sl; simp [projectState, hvE]
            · funext sl; dsimp only [projectState]
              rw [hpArr, if_neg (fun h => hk h.1.symm), Nat.add_zero]
              by_cases hsl : sl = cfg.slot ko
              · subst hsl; rw [Function.update_self, hinc', hfb_eq, hlead_eq]; simp
              · rw [Function.update_of_ne hsl, hfb_other sl hsl]
            · funext sl; simp [projectState, hdelA, hdelB, hissA]
            · funext sl; simp [projectState, hdelA, hdelB]
          rw [hst]; exact hreach.step hstep
  · -- Consumer fire: 2 subcases
    have hcur0 := inv.cursors.2.2 k₀; rw [atPC] at hcur0
    obtain ⟨rfl, hcases⟩ := hcur0
    obtain ⟨mem, pend, v, hfire, rfl, rfl⟩ := fireGroup_singleton events
    rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨ko, hltko, rfl, rfl⟩
    · -- Case C1: consFullWait (0 or 1 abstract step: consumerWait)
      obtain ⟨rfl, rfl, hen⟩ := consFullWait_fire inv hfire
      set s' : Config RingPC := {
        mem := s.mem, history := s.history ++ [.issued (cfg.consThread k₀) (cfg.consFullWaitEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.consThread k₀) (some (.ready (.consGemm ko))) }
      have hci0 : cIter cfg s k₀ = ko := by unfold cIter; rw [atPC]
      have hcw0 : cPastWait cfg s k₀ = Bool.false := by unfold cPastWait; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        unfold pIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        unfold pPastIssueA; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hci : ∀ kc, cIter cfg s' kc = cIter cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; rw [hci0]; unfold cIter; dsimp only [s']; rw [Function.update_self]
        · unfold cIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      have hcw : ∀ kc, cPastWait cfg s' kc = if kc = k₀ then Bool.true else cPastWait cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; simp only [↓reduceIte]; unfold cPastWait; dsimp only [s']; rw [Function.update_self]
        · unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hcArr : ∀ kc sl, cArr cfg s' kc sl = cArr cfg s kc sl := fun kc sl => by simp [cArr, hci]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
      have hvE : ∀ sl, valEmpty cfg s' sl = valEmpty cfg s sl := fun sl => by simp [valEmpty, hcArr]
      have hpp : (projectState cfg s').pp = (projectState cfg s).pp := by
        dsimp only [projectState, s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hj_eq : (projectState cfg s').j = (projectState cfg s).j := by
        simp only [projectState]; congr 1; funext kc; exact hci kc
      by_cases hcp_same : (projectState cfg s').cp = (projectState cfg s).cp
      · have hst : projectState cfg s' = projectState cfg s := by
          apply MbarrierRing.State.ext
          · exact hpi cfg.leaderIdx
          · exact hpp
          · exact hj_eq
          · exact hcp_same
          · funext sl; dsimp only [projectState]; rw [hvF]
          · funext sl; dsimp only [projectState]; rw [hvE]
          · funext sl; dsimp only [projectState]; rw [hvF, hpArr]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB]
        rw [hst]; exact hreach
      · -- `cp` flipped from `.wait` to `.read`!
        have hcp_old : (projectState cfg s).cp = .wait := by
          cases h1 : (projectState cfg s).cp with
          | wait => rfl
          | read =>
            exfalso
            have hall1 : (List.finRange cfg.arriveCount).all (fun kc =>
                decide ((projectState cfg s).j < cIter cfg s kc) || cPastWait cfg s kc) = Bool.true := by
              dsimp only [projectState] at h1
              split_ifs at h1 with hall
              exact hall
            have hall2 : (List.finRange cfg.arriveCount).all (fun kc =>
                decide ((projectState cfg s').j < cIter cfg s' kc) || cPastWait cfg s' kc) = Bool.true := by
              rw [List.all_eq_true] at hall1 ⊢
              intro kc hmem
              have := hall1 kc hmem
              rw [hj_eq, hci, hcw]
              by_cases hk : kc = k₀
              · subst hk; simp
              · simpa [hk] using this
            have hcp2 : (projectState cfg s').cp = .read := by
              dsimp only [projectState] at hall2 ⊢; exact if_pos hall2
            exact hcp_same (hcp2.trans h1.symm)
        have hcp_new : (projectState cfg s').cp = .read := by
          cases h2 : (projectState cfg s').cp with
          | read => rfl
          | wait => exact absurd (h2.trans hcp_old.symm) hcp_same
        -- Therefore `k₀` attained `j` (so `j = ko < iters`)!
        have hj_ko : (projectState cfg s).j = ko := by
          have hle := finMin_le cfg.arriveCount_pos (cIter cfg s) k₀
          rw [hci0] at hle
          by_contra hne
          dsimp only [projectState] at hne
          have hlt : finMin cfg.arriveCount_pos (cIter cfg s) < ko := by omega
          have hall2 : (List.finRange cfg.arriveCount).all (fun kc =>
              decide ((projectState cfg s').j < cIter cfg s' kc) || cPastWait cfg s' kc) = Bool.true := by
            dsimp only [projectState] at hcp_new
            split_ifs at hcp_new with hall
            exact hall
          have hall1 : (List.finRange cfg.arriveCount).all (fun kc =>
              decide ((projectState cfg s).j < cIter cfg s kc) || cPastWait cfg s kc) = Bool.true := by
            rw [List.all_eq_true] at hall2 ⊢
            intro kc hmem
            have := hall2 kc hmem
            rw [hj_eq, hci, hcw] at this
            by_cases hk : kc = k₀
            · subst hk; simp [projectState, hci0, hlt]
            · simpa [hk] using this
          have hcp1 : (projectState cfg s).cp = .read := by
            dsimp only [projectState] at hall1 ⊢; exact if_pos hall1
          rw [hcp1] at hcp_old; cases hcp_old
        have hlock := fullWait_lockstep inv (kc := k₀) (ko := ko)
          (by rw [cArr, hci0, uses_eq_div_of_slot]) hen
        have hfb_eq : (projectState cfg s).fullBar ((abstractKernel cfg).slot (projectState cfg s).j) =
            ko / cfg.stages + 1 := by
          have hsl_eq : (abstractKernel cfg).slot (projectState cfg s).j = cfg.slot ko :=
            Fin.ext (by simp [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.slot,
              hj_ko, RingConfig.slot])
          rw [hsl_eq]; dsimp only [projectState]; rw [valFull_div_fullWeight inv]
          have hgeP := le_finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) hlock.1
          have hleA : tmaADeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages + 1 := by
            have h1 := inv.delivALeIssued (cfg.slot ko)
            have h2 := tmaAIssued_le_pWait inv.cursors (cfg.slot ko)
            have h3 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx k₀
            rw [cArr, hci0, uses_eq_div_of_slot] at h3; omega
          have := hlock.2.1; have := hlock.2.2; omega
        have hpass : (abstractKernel cfg).reading.passes
            ((projectState cfg s).fullBar ((abstractKernel cfg).slot (projectState cfg s).j))
            ((abstractKernel cfg).fullParity (projectState cfg s).j) := by
          rw [hfb_eq]
          simp only [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Reading.passes, hj_ko]
          omega
        have hstep := MbarrierRing.Kernel.Step.consumerWait (k := abstractKernel cfg) (projectState cfg s)
          hcp_old (by dsimp only [abstractKernel, MbarrierRing.barrierPipe]; rw [hj_ko]; exact hltko) hpass
        have hst : projectState cfg s' = { projectState cfg s with cp := .read } := by
          apply MbarrierRing.State.ext
          · exact hpi cfg.leaderIdx
          · exact hpp
          · exact hj_eq
          · exact hcp_new
          · funext sl; dsimp only [projectState]; rw [hvF]
          · funext sl; dsimp only [projectState]; rw [hvE]
          · funext sl; dsimp only [projectState]; rw [hvF, hpArr]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB]
        rw [hst]; exact hreach.step hstep
    · -- Case C2: consEmptyArrive (0 or 1 abstract step: consumerRelease)
      obtain ⟨rfl, rfl, rfl⟩ := consEmptyArrive_fire inv hfire
      set s' : Config RingPC := {
        mem := cfg.cells.put s.mem (cfg.emptyBar (cfg.slot ko)) (.of .nat (valEmpty cfg s (cfg.slot ko) + 1)),
        history := s.history ++ [.issued (cfg.consThread k₀) (cfg.consEmptyArriveEmission r k₀ ko)],
        pending := s.pending,
        pc := Function.update s.pc (cfg.consThread k₀) (some (.ready (.consWait (ko + 1)))) }
      have hci0 : cIter cfg s k₀ = ko := by unfold cIter; rw [atPC]; simp
      have hcw0 : cPastWait cfg s k₀ = Bool.true := by unfold cPastWait; rw [atPC]
      have hpi : ∀ kp, pIter cfg s' kp = pIter cfg s kp := fun kp => by
        unfold pIter; dsimp only [s']; rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hpia : pPastIssueA cfg s' = pPastIssueA cfg s := by
        unfold pPastIssueA; dsimp only [s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      have hci : ∀ kc, cIter cfg s' kc = if kc = k₀ then ko + 1 else cIter cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cIter; dsimp only [s']; rw [Function.update_self]; simp
        · unfold cIter; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hcw : ∀ kc, cPastWait cfg s' kc = if kc = k₀ then Bool.false else cPastWait cfg s kc := fun kc => by
        by_cases hk : kc = k₀
        · subst hk; unfold cPastWait; dsimp only [s']; rw [Function.update_self]; simp
        · unfold cPastWait; dsimp only [s']; rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]; simp [hk]
      have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
        simp [s', tmaADeliv, List.countP_append, isDelivA]
      have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
        simp [s', tmaBDeliv, List.countP_append, isDelivB]
      have hpArr : ∀ kp sl, pArr cfg s' kp sl = pArr cfg s kp sl := fun kp sl => by simp [pArr, hpi]
      have hissA : ∀ sl, tmaAIssued cfg s' sl = tmaAIssued cfg s sl := fun sl => by simp [tmaAIssued, hpi, hpia]
      have hvF : ∀ sl, valFull cfg s' sl = valFull cfg s sl := fun sl => by simp [valFull, hpArr, hdelA, hdelB]
      have hpp : (projectState cfg s').pp = (projectState cfg s).pp := by
        dsimp only [projectState, s']
        rw [Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx k₀)]
      by_cases hj_same : (projectState cfg s').j = (projectState cfg s).j
      · -- Another consumer is still at `j`, so pure stutter!
        have hcp_same : (projectState cfg s').cp = (projectState cfg s).cp := by
          dsimp only [projectState]
          have hjj : finMin cfg.arriveCount_pos (cIter cfg s') = finMin cfg.arriveCount_pos (cIter cfg s) := hj_same
          rw [hjj]
          have heq_all :
              (List.finRange cfg.arriveCount).all (fun kc =>
                decide (finMin cfg.arriveCount_pos (cIter cfg s) < cIter cfg s' kc) || cPastWait cfg s' kc) =
              (List.finRange cfg.arriveCount).all (fun kc =>
                decide (finMin cfg.arriveCount_pos (cIter cfg s) < cIter cfg s kc) || cPastWait cfg s kc) := by
            congr 1; funext kc
            by_cases hk : kc = k₀
            · subst hk; rw [hci, hcw, if_pos rfl, if_pos rfl, hcw0]
              have hle := finMin_le cfg.arriveCount_pos (cIter cfg s) kc
              rw [hci0] at hle
              simp [show finMin cfg.arriveCount_pos (cIter cfg s) < ko + 1 by omega]
            · rw [hci, hcw, if_neg hk, if_neg hk]
          rw [heq_all]
        have hst : projectState cfg s' = projectState cfg s := by
          apply MbarrierRing.State.ext
          · exact hpi cfg.leaderIdx
          · exact hpp
          · exact hj_same
          · exact hcp_same
          · funext sl; simp [projectState, hvF]
          · funext sl; dsimp only [projectState]
            rw [valEmpty_div_emptyWeight inv', valEmpty_div_emptyWeight inv,
              show finMin cfg.arriveCount_pos (cIter cfg s') = finMin cfg.arriveCount_pos (cIter cfg s) from hj_same]
          · funext sl; simp [projectState, hvF, hpArr]
          · funext sl; simp [projectState, hdelA, hdelB, hissA]
          · funext sl; simp [projectState, hdelA, hdelB]
        rw [hst]; exact hreach
      · -- `k₀` was the LAST consumer at `j`, so `j' = j + 1`, `cp = .read -> .wait`: `consumerRelease`!
        have hle_j : (projectState cfg s).j ≤ ko := by
          have := finMin_le cfg.arriveCount_pos (cIter cfg s) k₀; rw [hci0] at this; exact this
        have hj_ko : (projectState cfg s).j = ko := by
          by_contra hne
          obtain ⟨kc₁, hkc₁⟩ := finMin_attained cfg.arriveCount_pos (cIter cfg s)
          have hne1 : kc₁ ≠ k₀ := fun e => by subst e; rw [hci0] at hkc₁; exact hne hkc₁.symm
          have h1 := finMin_le cfg.arriveCount_pos (cIter cfg s') kc₁
          rw [hci, if_neg hne1, hkc₁] at h1
          have h2 : finMin cfg.arriveCount_pos (cIter cfg s) ≤ finMin cfg.arriveCount_pos (cIter cfg s') := by
            apply le_finMin; intro kc
            have := finMin_le cfg.arriveCount_pos (cIter cfg s) kc
            by_cases hk : kc = k₀
            · subst hk; rw [hci, if_pos rfl]; rw [hci0] at this; omega
            · rw [hci, if_neg hk]; exact this
          exact hj_same (by dsimp only [projectState]; omega)
        have hgt_other : ∀ kc, kc ≠ k₀ → ko < cIter cfg s kc := by
          intro kc hne
          have hle := finMin_le cfg.arriveCount_pos (cIter cfg s) kc
          rw [show finMin cfg.arriveCount_pos (cIter cfg s) = ko from hj_ko] at hle
          by_contra hng
          have heq : cIter cfg s kc = ko := by omega
          have h1 := finMin_le cfg.arriveCount_pos (cIter cfg s') kc
          rw [hci, if_neg hne, heq] at h1
          have h2 : ko ≤ finMin cfg.arriveCount_pos (cIter cfg s') := by
            apply le_finMin; intro kc'
            have := finMin_le cfg.arriveCount_pos (cIter cfg s) kc'
            rw [show finMin cfg.arriveCount_pos (cIter cfg s) = ko from hj_ko] at this
            rw [hci]; split_ifs <;> omega
          exact hj_same (by dsimp only [projectState]; rw [show finMin cfg.arriveCount_pos (cIter cfg s) = ko from hj_ko]; omega)
        have hj_succ : (projectState cfg s').j = ko + 1 := by
          have h1 := finMin_le cfg.arriveCount_pos (cIter cfg s') k₀
          rw [hci, if_pos rfl] at h1
          have h2 : ko + 1 ≤ finMin cfg.arriveCount_pos (cIter cfg s') := by
            apply le_finMin; intro kc
            by_cases hk : kc = k₀
            · subst hk; rw [hci, if_pos rfl]
            · rw [hci, if_neg hk]; have := hgt_other kc hk; omega
          dsimp only [projectState]; omega
        have hcp_old : (projectState cfg s).cp = .read := by
          dsimp only [projectState]
          have hall : (List.finRange cfg.arriveCount).all (fun kc =>
              decide (finMin cfg.arriveCount_pos (cIter cfg s) < cIter cfg s kc) || cPastWait cfg s kc) = Bool.true := by
            rw [List.all_eq_true]; intro kc _
            rw [show finMin cfg.arriveCount_pos (cIter cfg s) = ko from hj_ko]
            by_cases hk : kc = k₀
            · subst hk; simp [hcw0]
            · simp [hgt_other kc hk]
          rw [hall]; rfl
        have hcp_new : (projectState cfg s').cp = .wait := by
          dsimp only [projectState]
          have hnot : (List.finRange cfg.arriveCount).all (fun kc =>
              decide (finMin cfg.arriveCount_pos (cIter cfg s') < cIter cfg s' kc) || cPastWait cfg s' kc) = Bool.false := by
            by_cases hall : (List.finRange cfg.arriveCount).all (fun kc =>
                decide (finMin cfg.arriveCount_pos (cIter cfg s') < cIter cfg s' kc) || cPastWait cfg s' kc) = Bool.true
            · rw [List.all_eq_true] at hall
              have hm := hall k₀ (List.mem_finRange _)
              rw [show finMin cfg.arriveCount_pos (cIter cfg s') = ko + 1 from hj_succ,
                hci, hcw, if_pos rfl, if_pos rfl] at hm
              simp at hm
            · exact Bool.eq_false_iff.mpr hall
          rw [hnot]; rfl
        have hstep := MbarrierRing.Kernel.Step.consumerRelease (k := abstractKernel cfg)
          (projectState cfg s) hcp_old
        have hst : projectState cfg s' = { projectState cfg s with
            cp := .wait, j := (projectState cfg s).j + 1,
            emptyBar := Function.update (projectState cfg s).emptyBar
              ((abstractKernel cfg).slot (projectState cfg s).j)
              ((projectState cfg s).emptyBar ((abstractKernel cfg).slot (projectState cfg s).j) + 1) } := by
          have hsl_eq : (abstractKernel cfg).slot (projectState cfg s).j = cfg.slot ko :=
            Fin.ext (by simp [abstractKernel, MbarrierRing.barrierPipe, MbarrierRing.Kernel.slot,
              hj_ko, RingConfig.slot])
          apply MbarrierRing.State.ext
          · exact hpi cfg.leaderIdx
          · exact hpp
          · rw [hj_succ, hj_ko]
          · exact hcp_new
          · funext sl; simp [projectState, hvF]
          · funext sl
            rw [hsl_eq]; dsimp only [projectState]
            rw [valEmpty_div_emptyWeight inv', valEmpty_div_emptyWeight inv,
              show finMin cfg.arriveCount_pos (cIter cfg s') = ko + 1 from hj_succ,
              show finMin cfg.arriveCount_pos (cIter cfg s) = ko from hj_ko, uses_succ_eq]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, if_pos rfl]
            · rw [Function.update_of_ne hsl, if_neg (Ne.symm hsl), Nat.add_zero]
              rw [valEmpty_div_emptyWeight inv,
                show finMin cfg.arriveCount_pos (cIter cfg s) = ko from hj_ko]
          · funext sl; dsimp only [projectState]; rw [hvF, hpArr]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB, hissA]
          · funext sl; dsimp only [projectState]; rw [hdelA, hdelB]
        rw [hst]; exact hreach.step hstep

/-- Helper: `Reachable` preservation under `step.deliver` (0, 1, or 2 abstract steps:
`land` and/or `complete`). -/
theorem projectState_step_deliver {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s)
    (hreach : (abstractKernel cfg).Reachable (projectState cfg s))
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? (ringLaunch cfg r).initialCount b.counter = some old) :
    (abstractKernel cfg).Reachable (projectState cfg { s with
      mem :=
        let data := o.values.getD (o.transfer.src.map s.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s.mem
        match b.counter with
        | .word p => cfg.cells.put copied p (.of .nat (b.op.apply old b.amount))
        | _ => copied
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }) := by
  have inv' := inv.step_deliver outstanding bound counter
  set s' : Config RingPC := { s with
    mem :=
      let data := o.values.getD (o.transfer.src.map s.mem.cell)
      let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s.mem
      match b.counter with
      | .word p => cfg.cells.put copied p (.of .nat (b.op.apply old b.amount))
      | _ => copied
    pending := pre ++ post
    history := s.history ++ [.delivered o.owner o.transfer o.start] }
  have ho_mem : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨hown, hval, ko, hltko, hAB⟩ := inv.pendShape o ho_mem
  have hpc_eq : s'.pc = s.pc := rfl
  -- Shared proof once we know `min (tmaADeliv sl) (tmaBDeliv sl)` either stays or increments by 1 at `cfg.slot ko`
  have hgo : ∀ (hother : ∀ sl, sl ≠ cfg.slot ko →
        tmaADeliv cfg s' sl = tmaADeliv cfg s sl ∧ tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl)
      (hinc_le : min (tmaADeliv cfg s' (cfg.slot ko)) (tmaBDeliv cfg s' (cfg.slot ko)) =
          min (tmaADeliv cfg s (cfg.slot ko)) (tmaBDeliv cfg s (cfg.slot ko)) ∨
        (min (tmaADeliv cfg s (cfg.slot ko)) (tmaBDeliv cfg s (cfg.slot ko)) = ko / cfg.stages ∧
         min (tmaADeliv cfg s' (cfg.slot ko)) (tmaBDeliv cfg s' (cfg.slot ko)) = ko / cfg.stages + 1 ∧
         tmaAIssued cfg s (cfg.slot ko) = ko / cfg.stages + 1)),
      (abstractKernel cfg).Reachable (projectState cfg s') := by
    intro hother hinc_le
    have hfb_other : ∀ sl, sl ≠ cfg.slot ko →
        valFull cfg s' sl / cfg.fullWeight = valFull cfg s sl / cfg.fullWeight := fun sl hsl => by
      have ⟨hA, hB⟩ := hother sl hsl
      have hv : valFull cfg s' sl = valFull cfg s sl := by
        unfold valFull; rw [hA, hB]; rfl
      rw [hv]
    rcases hinc_le with hsame | ⟨hmd_old, hmd_new, hiss_eq⟩
    · -- Pure stutter! `min (tmaADeliv sl) (tmaBDeliv sl)` unchanged at every slot!
      have hfb_same : valFull cfg s' (cfg.slot ko) / cfg.fullWeight =
          valFull cfg s (cfg.slot ko) / cfg.fullWeight := by
        rw [valFull_div_fullWeight inv', valFull_div_fullWeight inv, hsame]; rfl
      have hst : projectState cfg s' = projectState cfg s := by
        apply MbarrierRing.State.ext
        · rfl
        · rfl
        · rfl
        · rfl
        · funext sl; dsimp only [projectState]
          by_cases hsl : sl = cfg.slot ko
          · subst hsl; exact hfb_same
          · exact hfb_other sl hsl
        · funext sl; rfl
        · funext sl; dsimp only [projectState]
          by_cases hsl : sl = cfg.slot ko
          · subst hsl; rw [hfb_same]; rfl
          · rw [hfb_other sl hsl]; rfl
        · funext sl; dsimp only [projectState]
          by_cases hsl : sl = cfg.slot ko
          · subst hsl; rw [hsame]; rfl
          · rw [(hother sl hsl).1, (hother sl hsl).2]; rfl
        · funext sl; dsimp only [projectState]
          by_cases hsl : sl = cfg.slot ko
          · subst hsl; rw [hsame]
          · rw [(hother sl hsl).1, (hother sl hsl).2]
      rw [hst]; exact hreach
    · -- `min (tmaADeliv sl) (tmaBDeliv sl)` incremented `ko / stages -> ko / stages + 1`: `land` (+ possibly `complete`)!
      have hpend_old : (projectState cfg s).pending (cfg.slot ko) = some ko := by
        dsimp only [projectState]
        rw [hmd_old, hiss_eq, if_pos (by omega), Nat.add_sub_cancel, slot_mul_eq]
      have hstep1 := MbarrierRing.Kernel.Step.land (k := abstractKernel cfg) (projectState cfg s)
        (cfg.slot ko) ko hpend_old
      have hreach1 := hreach.step hstep1
      set mid := { projectState cfg s with
        pending := Function.update (projectState cfg s).pending (cfg.slot ko) none,
        tag := Function.update (projectState cfg s).tag (cfg.slot ko) (some ko) }
      have hfb_old := valFull_div_fullWeight inv (cfg.slot ko)
      have hfb_new := valFull_div_fullWeight inv' (cfg.slot ko)
      by_cases hfb_same : valFull cfg s' (cfg.slot ko) / cfg.fullWeight =
          valFull cfg s (cfg.slot ko) / cfg.fullWeight
      · -- Only `land`!
        have hst : projectState cfg s' = mid := by
          apply MbarrierRing.State.ext
          · rfl
          · rfl
          · rfl
          · rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; exact hfb_same
            · exact hfb_other sl hsl
          · funext sl; rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [hfb_same]; rfl
            · rw [hfb_other sl hsl]; rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, hmd_new]
              change (if ko / cfg.stages + 1 < tmaAIssued cfg s (cfg.slot ko) then _ else none) = none
              rw [hiss_eq, if_neg (by omega)]
            · rw [Function.update_of_ne hsl, (hother sl hsl).1, (hother sl hsl).2]; rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, hmd_new]
              simp only [Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel, slot_mul_eq]
            · rw [Function.update_of_ne hsl, (hother sl hsl).1, (hother sl hsl).2]
        rw [hst]; exact hreach1
      · -- Both `land` AND `complete`!
        have hminP_ge : ko / cfg.stages + 1 ≤ finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) := by
          rw [hfb_old, hmd_old] at hfb_same
          rw [hfb_new, hmd_new] at hfb_same
          have hp_same : finMin cfg.arriveCount_pos (fun kp => pArr cfg s' kp (cfg.slot ko)) =
              finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) := rfl
          rw [hp_same] at hfb_same
          omega
        have hfb_eq : valFull cfg s (cfg.slot ko) / cfg.fullWeight = ko / cfg.stages := by
          rw [hfb_old, hmd_old]; omega
        have hfb_inc : valFull cfg s' (cfg.slot ko) / cfg.fullWeight = ko / cfg.stages + 1 := by
          rw [hfb_new, hmd_new]
          have hp_same : finMin cfg.arriveCount_pos (fun kp => pArr cfg s' kp (cfg.slot ko)) =
              finMin cfg.arriveCount_pos (fun kp => pArr cfg s kp (cfg.slot ko)) := rfl
          rw [hp_same]; omega
        have hlead_ge : ko / cfg.stages + 1 ≤ pArr cfg s cfg.leaderIdx (cfg.slot ko) :=
          Nat.le_trans hminP_ge (finMin_le cfg.arriveCount_pos _ cfg.leaderIdx)
        have hlead_le : pArr cfg s cfg.leaderIdx (cfg.slot ko) ≤ ko / cfg.stages + 1 := by
          have h1 : pArr cfg s cfg.leaderIdx (cfg.slot ko) ≤ tmaAIssued cfg s (cfg.slot ko) := by
            unfold pArr tmaAIssued; omega
          omega
        have harr_mid : mid.arrived (cfg.slot ko) = Bool.true := by
          dsimp only [mid, projectState]; rw [hfb_eq]; simp only [decide_eq_true_eq]; omega
        have hpend_mid : mid.pending (cfg.slot ko) = none := by
          dsimp only [mid]; rw [Function.update_self]
        have hstep2 := MbarrierRing.Kernel.Step.complete (k := abstractKernel cfg) mid (cfg.slot ko)
          harr_mid hpend_mid
        have hst : projectState cfg s' = { mid with
            arrived := Function.update mid.arrived (cfg.slot ko) Bool.false,
            fullBar := Function.update mid.fullBar (cfg.slot ko) (mid.fullBar (cfg.slot ko) + 1) } := by
          apply MbarrierRing.State.ext
          · rfl
          · rfl
          · rfl
          · rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, hfb_inc, hfb_eq]
            · rw [Function.update_of_ne hsl]; exact hfb_other sl hsl
          · funext sl; rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, hfb_inc]
              change decide (ko / cfg.stages + 1 < pArr cfg s cfg.leaderIdx (cfg.slot ko)) = Bool.false
              simp only [decide_eq_false_iff_not]; omega
            · rw [Function.update_of_ne hsl, hfb_other sl hsl]; rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, hmd_new]
              change (if ko / cfg.stages + 1 < tmaAIssued cfg s (cfg.slot ko) then _ else none) = none
              rw [hiss_eq, if_neg (by omega)]
            · rw [Function.update_of_ne hsl, (hother sl hsl).1, (hother sl hsl).2]; rfl
          · funext sl; dsimp only [projectState, mid]
            by_cases hsl : sl = cfg.slot ko
            · subst hsl; rw [Function.update_self, hmd_new]
              simp only [Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel, slot_mul_eq]
            · rw [Function.update_of_ne hsl, (hother sl hsl).1, (hother sl hsl).2]
        rw [hst]; exact hreach1.step hstep2
  -- Dispatch on TMA A vs TMA B delivery
  rcases hAB with ⟨ht, hdelEq, hissEq, _⟩ | ⟨ht, hdelEq, hissEq, _⟩
  · have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
      simp only [s', tmaADeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivA_tmaA]
      by_cases h : cfg.slot ko = sl <;> simp [h]
    have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl := fun sl => by
      simp only [s', tmaBDeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivB_tmaA]; simp
    apply hgo
    · intro sl hsl; exact ⟨by rw [hdelA, if_neg (Ne.symm hsl), Nat.add_zero], hdelB sl⟩
    · rw [hdelA, hdelB, if_pos rfl]
      have hB_le : tmaBDeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages + 1 := by
        have h1 := inv.delivBLeIssued (cfg.slot ko)
        have h2 := tmaBIssued_le_tmaAIssued inv.cursors (cfg.slot ko)
        omega
      by_cases hB : tmaBDeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages
      · left; omega
      · right; omega
  · have hdelA : ∀ sl, tmaADeliv cfg s' sl = tmaADeliv cfg s sl := fun sl => by
      simp only [s', tmaADeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivA_tmaB]; simp
    have hdelB : ∀ sl, tmaBDeliv cfg s' sl = tmaBDeliv cfg s sl + if cfg.slot ko = sl then 1 else 0 := fun sl => by
      simp only [s', tmaBDeliv, List.countP_append, List.countP_cons, List.countP_nil, hown, ht, isDelivB_tmaB]
      by_cases h : cfg.slot ko = sl <;> simp [h]
    apply hgo
    · intro sl hsl; exact ⟨hdelA sl, by rw [hdelB, if_neg (Ne.symm hsl), Nat.add_zero]⟩
    · rw [hdelA, hdelB, if_pos rfl]
      have hA_le : tmaADeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages + 1 := by
        have h1 := inv.delivALeIssued (cfg.slot ko)
        have h2 := tmaAIssued_le_pWait inv.cursors (cfg.slot ko)
        have h3 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
        have h4 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
        have h5 := inv.consBehindTmaB (cfg.slot ko) cfg.leaderIdx
        omega
      have hissA_eq : tmaAIssued cfg s (cfg.slot ko) = ko / cfg.stages + 1 := by
        have h1 := tmaBIssued_le_tmaAIssued inv.cursors (cfg.slot ko)
        have h2 := tmaAIssued_le_pWait inv.cursors (cfg.slot ko)
        have h3 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx cfg.leaderIdx
        have h4 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
        have h5 := inv.consBehindTmaB (cfg.slot ko) cfg.leaderIdx
        omega
      by_cases hA : tmaADeliv cfg s (cfg.slot ko) ≤ ko / cfg.stages
      · left; omega
      · right; omega

/-- Helper: `projectState` preserves `MbarrierRing.Reachable` under any `step`. -/
theorem projectState_step {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s u : Config RingPC} {ch : Choice} (inv : RingInv cfg r s)
    (hreach : (abstractKernel cfg).Reachable (projectState cfg s))
    (mv : step (ringLaunch cfg r) s ch u) :
    (abstractKernel cfg).Reachable (projectState cfg u) := by
  cases mv with
  | segment atPC code _ _ success =>
    rw [projectState_step_segment inv atPC code success]; exact hreach
  | fire atPC _ events =>
    exact projectState_step_fire inv hreach atPC events
  | deliver outstanding bound counter _ _ _ _ =>
    exact projectState_step_deliver inv hreach outstanding bound counter

end RingLaunchProof

/-- **Headline (`#1298`):** Forward simulation from the concrete S4 `ringLaunch cfg r`
(built via signed `TileLangSync.underReading r`) to the abstract protocol model
`MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.iters .lowBit`. -/
theorem ringLaunch_simulates_mbarrierRing (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init)
    {sched : Schedule} {final : Config RingPC}
    (run : Run (ringLaunch cfg r) ((ringLaunch cfg r).initial init) sched final) :
    (MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.iters .lowBit).Reachable
      (projectState cfg final) := by
  have go : ∀ {s u : Config RingPC} {cs : Schedule},
      Run (ringLaunch cfg r) s cs u →
      RingLaunchProof.RingInv cfg r s →
      (abstractKernel cfg).Reachable (projectState cfg s) →
      (abstractKernel cfg).Reachable (projectState cfg u) := by
    intro s u cs r0
    induction r0 with
    | nil => intro _ hr; exact hr
    | cons mv _ ih => intro inv hr; exact ih (inv.step mv) (RingLaunchProof.projectState_step inv hr mv)
  exact go run (RingLaunchProof.RingInv.init hinit)
    (by rw [RingLaunchProof.projectState_init (r := r)]; exact .init)

/-- **Headline (`#1298`):** Every reachable S4 state of `ringLaunch cfg r` satisfies
`MbarrierRing`'s `NoPrematureRead` and `NoPrematureOverwrite` via `MbarrierRing.barrierPipe_safe`. -/
theorem ringLaunch_projects_safe (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init)
    {sched : Schedule} {final : Config RingPC}
    (run : Run (ringLaunch cfg r) ((ringLaunch cfg r).initial init) sched final) :
    (MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.iters .lowBit).NoPrematureRead
      (projectState cfg final) ∧
    (MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.iters .lowBit).NoPrematureOverwrite
      (projectState cfg final) :=
  MbarrierRing.barrierPipe_safe cfg.stages cfg.stages_pos cfg.iters .lowBit
    (ringLaunch_simulates_mbarrierRing cfg r hinit run)

/-! ## 9. Data-Race Freedom (`DRF`), No Faults, and `Safe` (S4.9, NO C3) -/

namespace RingLaunchProof

private theorem emission_eq_mk (e : Emission) {a : Agent} {ev : Event} {d : AccessValue}
    (ha : e.actor = a) (hev : e.event = ev) (hd : e.data = d) : e = ⟨a, ev, d⟩ := by
  cases e; subst ha; subst hev; subst hd; rfl

/-- Finding the `e`-th occurrence matching `p` in `l.take n` when `e < (l.take n).countP p`. -/
private theorem exists_index_of_lt_countP_take {α : Type} (l : List α) (p : α → Bool)
    (n e : Nat) (h : e < (l.take n).countP p) :
    ∃ idx < n, ∃ x, l[idx]? = some x ∧ p x = Bool.true ∧ (l.take idx).countP p = e := by
  induction n generalizing e with
  | zero => simp at h
  | succ m ih =>
    cases hget : l[m]? with
    | none =>
      have hlen : l.length ≤ m := List.getElem?_eq_none_iff.mp hget
      have htk : l.take (m + 1) = l.take m := by
        rw [List.take_of_length_le (by omega), List.take_of_length_le hlen]
      rw [htk] at h
      obtain ⟨idx, hlt, x, hx, hp, hc⟩ := ih e h
      exact ⟨idx, by omega, x, hx, hp, hc⟩
    | some x =>
      have htk : l.take (m + 1) = l.take m ++ [x] := by
        rw [List.take_add_one, hget, Option.toList_some]
      rw [htk, List.countP_append, List.countP_cons, List.countP_nil] at h
      by_cases hlt' : e < (l.take m).countP p
      · obtain ⟨idx, hlt, y, hy, hp, hc⟩ := ih e hlt'
        exact ⟨idx, by omega, y, hy, hp, hc⟩
      · have hpx : p x = Bool.true := by
          by_cases hp : p x = Bool.true
          · exact hp
          · simp [hp] at h; omega
        have heq : (l.take m).countP p = e := by simp [hpx] at h; omega
        exact ⟨m, by omega, x, hget, hpx, heq⟩

/-- Every occurrence in `OccShape` only adds to `fullBar sl` and `emptyBar sl`. -/
private theorem occShape_onlyAddsTo_fullBar {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : OccShape cfg r x) (sl : Fin cfg.stages) :
    x.onlyAddsTo (.word (cfg.fullBar sl)) := by
  rcases hx with ⟨_, _, rfl⟩ | ⟨kc, sl', rfl⟩ | ⟨kp, ko, _, rfl | rfl⟩ |
      ⟨ko, _, rfl | rfl⟩ | ⟨kc, ko, _, rfl | rfl⟩ | ⟨ko, st, _, rfl | rfl⟩
  · intro q _ hmem; exact hmem
  · intro q hq hmem
    simp only [Counter.word.injEq] at hq
    simp only [Set.mem_singleton_iff] at hmem
    exact cfg.cCell_ne_fullBar kc sl (hmem.symm.trans hq.symm)
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.prodEmptyWaitEvent]
  · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.prodFullArriveEmission_event,
      RingConfig.prodFullArriveEvent]
    intro _; exact ⟨trivial, by intro h; cases h⟩
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.consFullWaitEvent]
  · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.consEmptyArriveEmission_event,
      RingConfig.consEmptyArriveEvent]
    intro _; exact ⟨trivial, by intro h; cases h⟩
  · refine ⟨fun b hb _ => ?_, fun q hq => ?_⟩
    · simp only [RingConfig.tmaATransfer, Option.mem_def, Option.some.injEq] at hb
      subst hb; exact ⟨rfl, by intro h; cases h⟩
    · simp only [RingConfig.tmaATransfer, List.mem_singleton] at hq
      subst hq; intro h; injection h with heq
      exact cfg.aSlot_ne_fullBar (cfg.slot ko) sl heq.symm
  · refine ⟨fun b hb _ => ?_, fun q hq => ?_⟩
    · simp only [RingConfig.tmaBTransfer, Option.mem_def, Option.some.injEq] at hb
      subst hb; exact ⟨rfl, by intro h; cases h⟩
    · simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hq
      subst hq; intro h; injection h with heq
      exact cfg.bSlot_ne_fullBar (cfg.slot ko) sl heq.symm

private theorem occShape_onlyAddsTo_emptyBar {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : OccShape cfg r x) (sl : Fin cfg.stages) :
    x.onlyAddsTo (.word (cfg.emptyBar sl)) := by
  rcases hx with ⟨_, _, rfl⟩ | ⟨kc, sl', rfl⟩ | ⟨kp, ko, _, rfl | rfl⟩ |
      ⟨ko, _, rfl | rfl⟩ | ⟨kc, ko, _, rfl | rfl⟩ | ⟨ko, st, _, rfl | rfl⟩
  · intro q _ hmem; exact hmem
  · intro q hq hmem
    simp only [Counter.word.injEq] at hq
    simp only [Set.mem_singleton_iff] at hmem
    exact cfg.cCell_ne_emptyBar kc sl (hmem.symm.trans hq.symm)
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.prodEmptyWaitEvent]
  · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.prodFullArriveEmission_event,
      RingConfig.prodFullArriveEvent]
    intro _; exact ⟨trivial, by intro h; cases h⟩
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.consFullWaitEvent]
  · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, RingConfig.consEmptyArriveEmission_event,
      RingConfig.consEmptyArriveEvent]
    intro _; exact ⟨trivial, by intro h; cases h⟩
  · refine ⟨fun b hb _ => ?_, fun q hq => ?_⟩
    · simp only [RingConfig.tmaATransfer, Option.mem_def, Option.some.injEq] at hb
      subst hb; exact ⟨rfl, by intro h; cases h⟩
    · simp only [RingConfig.tmaATransfer, List.mem_singleton] at hq
      subst hq; intro h; injection h with heq
      exact cfg.aSlot_ne_emptyBar (cfg.slot ko) sl heq.symm
  · refine ⟨fun b hb _ => ?_, fun q hq => ?_⟩
    · simp only [RingConfig.tmaBTransfer, Option.mem_def, Option.some.injEq] at hb
      subst hb; exact ⟨rfl, by intro h; cases h⟩
    · simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hq
      subst hq; intro h; injection h with heq
      exact cfg.bSlot_ne_emptyBar (cfg.slot ko) sl heq.symm

/-- Every occurrence in `OccShape` extends a CUDA-atomic release sequence on `fullBar sl`. -/
private theorem occShape_extendsRelease_fullBar {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : OccShape cfg r x) (sl : Fin cfg.stages) :
    x.extendsRelease (.word (cfg.fullBar sl)) := by
  intro k m hacc hw
  rcases hx with ⟨a, _, rfl⟩ | ⟨kc, sl', rfl⟩ | ⟨kp, ko, _, rfl | rfl⟩ |
      ⟨ko, _, rfl | rfl⟩ | ⟨kc, ko, _, rfl | rfl⟩ | ⟨ko, st, _, rfl | rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · simp [AccessKind.writes] at hw
    · exact absurd hacc.symm (cfg.cCell_ne_fullBar kc sl)
  · simp [Occurrence.access, RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent,
      Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hacc
  · simp [Occurrence.access, RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent,
      Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, RingConfig.consEmptyArriveEmission_event, RingConfig.consEmptyArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, heq, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, rfl⟩
    · exact absurd heq.symm (cfg.aSlot_ne_fullBar (cfg.slot ko) sl)
    · simp [AccessKind.writes] at hw
    · exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, heq, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, rfl⟩
    · exact absurd heq.symm (cfg.bSlot_ne_fullBar (cfg.slot ko) sl)
    · simp [AccessKind.writes] at hw
    · exact ⟨rfl, .cta, .release, rfl⟩

/-- Every occurrence in `OccShape` extends a CUDA-atomic release sequence on `emptyBar sl`. -/
private theorem occShape_extendsRelease_emptyBar {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : OccShape cfg r x) (sl : Fin cfg.stages) :
    x.extendsRelease (.word (cfg.emptyBar sl)) := by
  intro k m hacc hw
  rcases hx with ⟨a, _, rfl⟩ | ⟨kc, sl', rfl⟩ | ⟨kp, ko, _, rfl | rfl⟩ |
      ⟨ko, _, rfl | rfl⟩ | ⟨kc, ko, _, rfl | rfl⟩ | ⟨ko, st, _, rfl | rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · simp [AccessKind.writes] at hw
    · exact absurd hacc.symm (cfg.cCell_ne_emptyBar kc sl)
  · simp [Occurrence.access, RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent,
      Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hacc
  · simp [Occurrence.access, RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent,
      Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, RingConfig.consEmptyArriveEmission_event, RingConfig.consEmptyArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, heq, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, rfl⟩
    · exact absurd heq.symm (cfg.aSlot_ne_emptyBar (cfg.slot ko) sl)
    · simp [AccessKind.writes] at hw
    · exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, heq, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, rfl⟩
    · exact absurd heq.symm (cfg.bSlot_ne_emptyBar (cfg.slot ko) sl)
    · simp [AccessKind.writes] at hw
    · exact ⟨rfl, .cta, .release, rfl⟩

/-- Direct program-order `HB` edge between two positions on the same program agent. -/
private theorem hb_po {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (ringLaunch cfg r) h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

/-- Direct transfer initiation-to-delivery `HB` edge. -/
private theorem hb_init_deliv {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {h : History} {p : Addr} {st d : Nat} {e : Emission} {a : Agent} {t : Transfer}
    (hlt : st < d) (hst : h[st]? = some (.issued a e)) (hd : h[d]? = some (.delivered a t st))
    (hact : e.actor = a) (hev : e.event = .initiate t) :
    HB (ringLaunch cfg r) h p st d :=
  .single ⟨.issued a e, .delivered a t st, hst, hd, hlt,
    Or.inr (Or.inr (Or.inl ⟨a, t, by simp [Occurrence.event?, hact, hev], rfl⟩))⟩

/-- S4.9 `SyncEdge.hb_of_readsFrom` from a delivered TMA A transfer to a consumer full wait on the same slot. -/
private theorem hb_delivA_to_consWait {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {p : Addr} {d w ko_p ko_c st : Nat} {kc : Fin cfg.arriveCount}
    (hlt : d < w) (hsl : cfg.slot ko_p = cfg.slot ko_c)
    (hd : s.history[d]? = some (.delivered cfg.prodLeader (cfg.tmaATransfer ko_p) st))
    (hw : s.history[w]? = some (.issued (cfg.consThread kc) (cfg.consFullWaitEmission r kc ko_c))) :
    HB (ringLaunch cfg r) s.history p d w := by
  have hrel : (Event.complete (cfg.tmaATransfer ko_p)).releaseOf? =
      some (.word (cfg.fullBar (cfg.slot ko_c)), .atomic .cta .release) := by
    simp [Event.releaseOf?, RingConfig.tmaATransfer, hsl]
  have hacq : (cfg.consFullWaitEmission r kc ko_c).event.acquireOf? =
      some (.word (cfg.fullBar (cfg.slot ko_c)), .atomic .cta .acquire) := by
    simp [RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent, Event.acquireOf?]
  have hedge : SyncEdge (ringLaunch cfg r).reach p
      (cfg.prodLeader, Event.complete (cfg.tmaATransfer ko_p))
      (cfg.consThread kc, (cfg.consFullWaitEmission r kc ko_c).event) :=
    ⟨.word (cfg.fullBar (cfg.slot ko_c)), .atomic .cta .release, .atomic .cta .acquire,
      hrel, hacq, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        RingConfig.prodLeader, RingConfig.consThread, Agent.cta?]⟩
  exact SyncEdge.hb_of_readsFrom hedge
    (by rw [hd]; rfl)
    (by rw [hw]; simp [Occurrence.event?, RingConfig.consFullWaitEmission])
    hrel
    ⟨hlt, fun k x _ _ hkx => occShape_extendsRelease_fullBar
      (inv.histShape x (List.mem_of_getElem? hkx)) (cfg.slot ko_c),
      by simp [Counter.IsBarrier]⟩

/-- S4.9 `SyncEdge.hb_of_readsFrom` from a delivered TMA B transfer to a consumer full wait on the same slot. -/
private theorem hb_delivB_to_consWait {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {p : Addr} {d w ko_p ko_c st : Nat} {kc : Fin cfg.arriveCount}
    (hlt : d < w) (hsl : cfg.slot ko_p = cfg.slot ko_c)
    (hd : s.history[d]? = some (.delivered cfg.prodLeader (cfg.tmaBTransfer ko_p) st))
    (hw : s.history[w]? = some (.issued (cfg.consThread kc) (cfg.consFullWaitEmission r kc ko_c))) :
    HB (ringLaunch cfg r) s.history p d w := by
  have hrel : (Event.complete (cfg.tmaBTransfer ko_p)).releaseOf? =
      some (.word (cfg.fullBar (cfg.slot ko_c)), .atomic .cta .release) := by
    simp [Event.releaseOf?, RingConfig.tmaBTransfer, hsl]
  have hacq : (cfg.consFullWaitEmission r kc ko_c).event.acquireOf? =
      some (.word (cfg.fullBar (cfg.slot ko_c)), .atomic .cta .acquire) := by
    simp [RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent, Event.acquireOf?]
  have hedge : SyncEdge (ringLaunch cfg r).reach p
      (cfg.prodLeader, Event.complete (cfg.tmaBTransfer ko_p))
      (cfg.consThread kc, (cfg.consFullWaitEmission r kc ko_c).event) :=
    ⟨.word (cfg.fullBar (cfg.slot ko_c)), .atomic .cta .release, .atomic .cta .acquire,
      hrel, hacq, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        RingConfig.prodLeader, RingConfig.consThread, Agent.cta?]⟩
  exact SyncEdge.hb_of_readsFrom hedge
    (by rw [hd]; rfl)
    (by rw [hw]; simp [Occurrence.event?, RingConfig.consFullWaitEmission])
    hrel
    ⟨hlt, fun k x _ _ hkx => occShape_extendsRelease_fullBar
      (inv.histShape x (List.mem_of_getElem? hkx)) (cfg.slot ko_c),
      by simp [Counter.IsBarrier]⟩

/-- S4.9 `SyncEdge.hb_of_readsFrom` from a consumer empty arrive to a producer empty wait on the same slot. -/
private theorem hb_consArr_to_prodWait {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {p : Addr} {idx pw ko_p : Nat} {kc : Fin cfg.arriveCount} {x : Occurrence}
    (hlt : idx < pw)
    (hx : s.history[idx]? = some x) (his : isConsArr cfg kc (cfg.slot ko_p) x = Bool.true)
    (hpw : s.history[pw]? = some (.issued cfg.prodLeader (cfg.prodEmptyWaitEmission r cfg.leaderIdx ko_p))) :
    HB (ringLaunch cfg r) s.history p idx pw := by
  cases x with
  | segment _ _ _ => simp [isConsArr] at his
  | delivered _ _ _ => simp [isConsArr] at his
  | issued prog em =>
    simp only [isConsArr, decide_eq_true_eq] at his
    obtain ⟨hprog, hact, hev⟩ := his
    have hrel : em.event.releaseOf? =
        some (.word (cfg.emptyBar (cfg.slot ko_p)), .atomic .cta .release) := by
      rw [hev]; rfl
    have hacq : (cfg.prodEmptyWaitEmission r cfg.leaderIdx ko_p).event.acquireOf? =
        some (.word (cfg.emptyBar (cfg.slot ko_p)), .atomic .cta .acquire) := by
      simp [RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent, Event.acquireOf?]
    have hedge : SyncEdge (ringLaunch cfg r).reach p
        (cfg.consThread kc, em.event)
        (cfg.prodThread cfg.leaderIdx, (cfg.prodEmptyWaitEmission r cfg.leaderIdx ko_p).event) :=
      ⟨.word (cfg.emptyBar (cfg.slot ko_p)), .atomic .cta .release, .atomic .cta .acquire,
        hrel, hacq, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
          RingConfig.prodThread, RingConfig.consThread, Agent.cta?]⟩
    exact SyncEdge.hb_of_readsFrom hedge
      (by rw [hx]; simp [Occurrence.event?, hact])
      (by rw [hpw]; simp [Occurrence.event?, RingConfig.prodEmptyWaitEmission])
      hrel
      ⟨hlt, fun k y _ _ hky => occShape_extendsRelease_emptyBar
        (inv.histShape y (List.mem_of_getElem? hky)) (cfg.slot ko_p),
        by simp [Counter.IsBarrier]⟩

/-- Extract concrete `OccShape` owner-CTA for any occurrence that actually performs a memory access. -/
private theorem access_implies_owner_cta {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hx : OccShape cfg r x) (hacc : x.access p k m) : x.owner.cta? = some cfg.cta := by
  rcases hx with ⟨a, _, rfl⟩ | ⟨kc, sl, rfl⟩ | ⟨kp, ko, _, rfl | rfl⟩ |
      ⟨ko, _, rfl | rfl⟩ | ⟨kc, ko, _, rfl | rfl⟩ | ⟨ko, st, _, rfl | rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  all_goals simp [Occurrence.owner, RingConfig.prodLeader, RingConfig.prodThread,
    RingConfig.consThread, RingConfig.prodEmptyWaitEmission, RingConfig.prodFullArriveEmission,
    RingConfig.prodTmaAEmission, RingConfig.prodTmaBEmission, RingConfig.consFullWaitEmission,
    RingConfig.consEmptyArriveEmission, Agent.cta?]

/-- Classification of every memory access in `OccShape`. -/
private theorem occShape_access_cases {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hx : OccShape cfg r x) (hacc : x.access p k m) :
    (∃ ko st, x = .delivered cfg.prodLeader (cfg.tmaATransfer ko) st ∧ p = cfg.aSlot (cfg.slot ko) ∧ k = .store ∧ m = .plain) ∨
    (∃ ko st, x = .delivered cfg.prodLeader (cfg.tmaBTransfer ko) st ∧ p = cfg.bSlot (cfg.slot ko) ∧ k = .store ∧ m = .plain) ∨
    (∃ kc sl, x = .segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc} ∧
      ((p = cfg.aSlot sl ∧ k = .load ∧ m = .plain) ∨
       (p = cfg.bSlot sl ∧ k = .load ∧ m = .plain) ∨
       (p = cfg.cCell kc ∧ m = .plain))) ∨
    (k = .load ∧ m = .plain ∧ (∃ ko, p = cfg.srcA ko ∨ p = cfg.srcB ko)) ∨
    ((∃ sl, p = cfg.fullBar sl ∨ p = cfg.emptyBar sl) ∧ ∃ o, m = .atomic .cta o) := by
  rcases hx with ⟨a, _, rfl⟩ | ⟨kc, sl, rfl⟩ | ⟨kp, ko, _, rfl | rfl⟩ |
      ⟨ko, _, rfl | rfl⟩ | ⟨kc, ko, _, rfl | rfl⟩ | ⟨ko, st, _, rfl | rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · rcases hacc with rfl | rfl | rfl
      · exact Or.inr (Or.inr (Or.inl ⟨kc, sl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩))
      · exact Or.inr (Or.inr (Or.inl ⟨kc, sl, rfl, Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)⟩))
      · exact Or.inr (Or.inr (Or.inl ⟨kc, sl, rfl, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩))
    · subst hacc
      exact Or.inr (Or.inr (Or.inl ⟨kc, sl, rfl, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩))
  · simp [Occurrence.access, RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact or5_last ⟨⟨cfg.slot ko, Or.inr rfl⟩, .acquire, rfl⟩
  · simp [Occurrence.access, RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact or5_last ⟨⟨cfg.slot ko, Or.inl rfl⟩, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hacc
  · simp [Occurrence.access, RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact or5_last ⟨⟨cfg.slot ko, Or.inl rfl⟩, .acquire, rfl⟩
  · simp [Occurrence.access, RingConfig.consEmptyArriveEmission_event, RingConfig.consEmptyArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact or5_last ⟨⟨cfg.slot ko, Or.inr rfl⟩, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · exact Or.inl ⟨ko, st, rfl, rfl, rfl, rfl⟩
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, ko, Or.inl rfl⟩)))
    · exact or5_last ⟨⟨cfg.slot ko, Or.inl rfl⟩, .release, rfl⟩
  · simp [Occurrence.access, RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · exact Or.inr (Or.inl ⟨ko, st, rfl, rfl, rfl, rfl⟩)
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, ko, Or.inr rfl⟩)))
    · exact or5_last ⟨⟨cfg.slot ko, Or.inl rfl⟩, .release, rfl⟩

/-- Core HB proof for TMA A delivery vs consumer GEMM segment on `aSlot sl`. -/
private theorem hb_delivA_gemm {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {i j ko_p st : Nat} {kc : Fin cfg.arriveCount}
    {sl : Fin cfg.stages} (hlt : i < j) (hslp : cfg.slot ko_p = sl)
    (hi : s.history[i]? = some (.delivered cfg.prodLeader (cfg.tmaATransfer ko_p) st))
    (hj : s.history[j]? = some (.segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc})) :
    HB (ringLaunch cfg r) s.history (cfg.aSlot sl) i j := by
  obtain ⟨ko_c, _, hslc, ⟨w, hwj, hw⟩, hcntj, _⟩ := inv.gemmBracket j kc sl hj
  by_cases hle : ko_p / cfg.stages ≤ ko_c / cfg.stages
  · obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w kc ko_c hw (ko_p / cfg.stages) hle
    have hko_eq : (cfg.slot ko_c).val + ko_p / cfg.stages * cfg.stages = ko_p := by
      rw [hslc, ← hslp, slot_mul_eq]
    rw [hko_eq] at hdA
    have hdi : dA = i := inv.delivAUnique dA i ko_p sA st hdA hi
    subst hdi
    have h1 := hb_delivA_to_consWait inv (p := cfg.aSlot sl) hdAw (hslp.trans hslc.symm) hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := cfg.aSlot sl) hwj hw hj rfl rfl
    exact h1.trans h2
  · exfalso
    obtain ⟨hsti, _, hst⟩ := inv.delivAValid i ko_p st hi
    obtain ⟨pw, hpws, hpw⟩ := inv.initAfterProdWait st ko_p (Or.inl hst)
    have hge := inv.prodWaitConsArrCount pw cfg.leaderIdx ko_p (by rw [cfg.prodProg_leader]; exact hpw) kc
    rw [hslp] at hge
    have hmono := countP_take_mono (isConsArr cfg kc sl) s.history (by omega : pw ≤ j)
    omega

/-- Core HB proof for consumer GEMM segment vs TMA A delivery on `aSlot sl`. -/
private theorem hb_gemm_delivA {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {i j ko_p st : Nat} {kc : Fin cfg.arriveCount}
    {sl : Fin cfg.stages} (hlt : i < j) (hslp : cfg.slot ko_p = sl)
    (hi : s.history[i]? = some (.segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc}))
    (hj : s.history[j]? = some (.delivered cfg.prodLeader (cfg.tmaATransfer ko_p) st)) :
    HB (ringLaunch cfg r) s.history (cfg.aSlot sl) i j := by
  obtain ⟨ko_c, _, hslc, ⟨w, hwi, hw⟩, hcnti, hright⟩ := inv.gemmBracket i kc sl hi
  by_cases hle : ko_p / cfg.stages ≤ ko_c / cfg.stages
  · exfalso
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w kc ko_c hw (ko_p / cfg.stages) hle
    have hko_eq : (cfg.slot ko_c).val + ko_p / cfg.stages * cfg.stages = ko_p := by
      rw [hslc, ← hslp, slot_mul_eq]
    rw [hko_eq] at hdA
    have hdj : dA = j := inv.delivAUnique dA j ko_p sA st hdA hj
    omega
  · obtain ⟨hstj, _, hst⟩ := inv.delivAValid j ko_p st hj
    obtain ⟨pw, hpws, hpw⟩ := inv.initAfterProdWait st ko_p (Or.inl hst)
    have hge := inv.prodWaitConsArrCount pw cfg.leaderIdx ko_p (by rw [cfg.prodProg_leader]; exact hpw) kc
    rw [hslp] at hge
    rcases hright with ⟨_, hci'⟩ | ⟨idx, x, hiidx, hidx, his, hcntidx⟩
    · exfalso
      have htot := inv.consArrCount kc sl
      have hle_tot : (s.history.take pw).countP (isConsArr cfg kc sl) ≤ s.history.countP (isConsArr cfg kc sl) := by
        simpa [List.take_length] using countP_take_mono (isConsArr cfg kc sl) s.history
          (Nat.le_of_lt (lt_length_of_getElem?_eq_some hpw))
      rw [htot, cArr, hci', ← hslc, uses_eq_div_of_slot] at hle_tot
      rw [← hslc] at hge; omega
    · have hidx_lt_pw : idx < pw := by
        by_contra hng
        have hmono := countP_take_mono (isConsArr cfg kc sl) s.history (by omega : pw ≤ idx)
        omega
      have hprogx : x.program? = some (cfg.consThread kc) := by
        cases x with
        | segment _ _ _ => simp [isConsArr] at his
        | delivered _ _ _ => simp [isConsArr] at his
        | issued prog em => simp [isConsArr] at his; exact congrArg some his.1
      have h1 := hb_po (cfg := cfg) (r := r) (p := cfg.aSlot sl) hiidx hi hidx rfl hprogx
      have h2 := hb_consArr_to_prodWait inv (p := cfg.aSlot sl) hidx_lt_pw hidx (by rw [hslp]; exact his) hpw
      have h3 := hb_po (cfg := cfg) (r := r) (p := cfg.aSlot sl) hpws hpw hst rfl rfl
      have h4 := hb_init_deliv (cfg := cfg) (r := r) (p := cfg.aSlot sl) hstj hst hj rfl
        (cfg.prodTmaAEmission_event r ko_p)
      exact ((h1.trans h2).trans h3).trans h4

/-- Core HB proof for TMA B delivery vs consumer GEMM segment on `bSlot sl`. -/
private theorem hb_delivB_gemm {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {i j ko_p st : Nat} {kc : Fin cfg.arriveCount}
    {sl : Fin cfg.stages} (hlt : i < j) (hslp : cfg.slot ko_p = sl)
    (hi : s.history[i]? = some (.delivered cfg.prodLeader (cfg.tmaBTransfer ko_p) st))
    (hj : s.history[j]? = some (.segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc})) :
    HB (ringLaunch cfg r) s.history (cfg.bSlot sl) i j := by
  obtain ⟨ko_c, _, hslc, ⟨w, hwj, hw⟩, hcntj, _⟩ := inv.gemmBracket j kc sl hj
  by_cases hle : ko_p / cfg.stages ≤ ko_c / cfg.stages
  · obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko_c hw (ko_p / cfg.stages) hle
    have hko_eq : (cfg.slot ko_c).val + ko_p / cfg.stages * cfg.stages = ko_p := by
      rw [hslc, ← hslp, slot_mul_eq]
    rw [hko_eq] at hdB
    have hdi : dB = i := inv.delivBUnique dB i ko_p sB st hdB hi
    subst hdi
    have h1 := hb_delivB_to_consWait inv (p := cfg.bSlot sl) hdBw (hslp.trans hslc.symm) hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := cfg.bSlot sl) hwj hw hj rfl rfl
    exact h1.trans h2
  · exfalso
    obtain ⟨hsti, _, hst⟩ := inv.delivBValid i ko_p st hi
    obtain ⟨pw, hpws, hpw⟩ := inv.initAfterProdWait st ko_p (Or.inr hst)
    have hge := inv.prodWaitConsArrCount pw cfg.leaderIdx ko_p (by rw [cfg.prodProg_leader]; exact hpw) kc
    rw [hslp] at hge
    have hmono := countP_take_mono (isConsArr cfg kc sl) s.history (by omega : pw ≤ j)
    omega

/-- Core HB proof for consumer GEMM segment vs TMA B delivery on `bSlot sl`. -/
private theorem hb_gemm_delivB {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {i j ko_p st : Nat} {kc : Fin cfg.arriveCount}
    {sl : Fin cfg.stages} (hlt : i < j) (hslp : cfg.slot ko_p = sl)
    (hi : s.history[i]? = some (.segment (cfg.consThread kc) {cfg.aSlot sl, cfg.bSlot sl, cfg.cCell kc} {cfg.cCell kc}))
    (hj : s.history[j]? = some (.delivered cfg.prodLeader (cfg.tmaBTransfer ko_p) st)) :
    HB (ringLaunch cfg r) s.history (cfg.bSlot sl) i j := by
  obtain ⟨ko_c, _, hslc, ⟨w, hwi, hw⟩, hcnti, hright⟩ := inv.gemmBracket i kc sl hi
  by_cases hle : ko_p / cfg.stages ≤ ko_c / cfg.stages
  · exfalso
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w kc ko_c hw (ko_p / cfg.stages) hle
    have hko_eq : (cfg.slot ko_c).val + ko_p / cfg.stages * cfg.stages = ko_p := by
      rw [hslc, ← hslp, slot_mul_eq]
    rw [hko_eq] at hdB
    have hdj : dB = j := inv.delivBUnique dB j ko_p sB st hdB hj
    omega
  · obtain ⟨hstj, _, hst⟩ := inv.delivBValid j ko_p st hj
    obtain ⟨pw, hpws, hpw⟩ := inv.initAfterProdWait st ko_p (Or.inr hst)
    have hge := inv.prodWaitConsArrCount pw cfg.leaderIdx ko_p (by rw [cfg.prodProg_leader]; exact hpw) kc
    rw [hslp] at hge
    rcases hright with ⟨_, hci'⟩ | ⟨idx, x, hiidx, hidx, his, hcntidx⟩
    · exfalso
      have htot := inv.consArrCount kc sl
      have hle_tot : (s.history.take pw).countP (isConsArr cfg kc sl) ≤ s.history.countP (isConsArr cfg kc sl) := by
        simpa [List.take_length] using countP_take_mono (isConsArr cfg kc sl) s.history
          (Nat.le_of_lt (lt_length_of_getElem?_eq_some hpw))
      rw [htot, cArr, hci', ← hslc, uses_eq_div_of_slot] at hle_tot
      rw [← hslc] at hge; omega
    · have hidx_lt_pw : idx < pw := by
        by_contra hng
        have hmono := countP_take_mono (isConsArr cfg kc sl) s.history (by omega : pw ≤ idx)
        omega
      have hprogx : x.program? = some (cfg.consThread kc) := by
        cases x with
        | segment _ _ _ => simp [isConsArr] at his
        | delivered _ _ _ => simp [isConsArr] at his
        | issued prog em => simp [isConsArr] at his; exact congrArg some his.1
      have h1 := hb_po (cfg := cfg) (r := r) (p := cfg.bSlot sl) hiidx hi hidx rfl hprogx
      have h2 := hb_consArr_to_prodWait inv (p := cfg.bSlot sl) hidx_lt_pw hidx (by rw [hslp]; exact his) hpw
      have h3 := hb_po (cfg := cfg) (r := r) (p := cfg.bSlot sl) hpws hpw hst rfl rfl
      have h4 := hb_init_deliv (cfg := cfg) (r := r) (p := cfg.bSlot sl) hstj hst hj rfl
        (cfg.prodTmaBEmission_event r ko_p)
      exact ((h1.trans h2).trans h3).trans h4

/-- Core HB proof for consecutive TMA A deliveries on the same slot. -/
private theorem hb_delivA_delivA {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {i j ko₁ ko₂ st₁ st₂ : Nat} {sl : Fin cfg.stages}
    (hlt : i < j) (hs1 : cfg.slot ko₁ = sl) (hs2 : cfg.slot ko₂ = sl)
    (hi : s.history[i]? = some (.delivered cfg.prodLeader (cfg.tmaATransfer ko₁) st₁))
    (hj : s.history[j]? = some (.delivered cfg.prodLeader (cfg.tmaATransfer ko₂) st₂)) :
    HB (ringLaunch cfg r) s.history (cfg.aSlot sl) i j := by
  have hne : ko₁ / cfg.stages ≠ ko₂ / cfg.stages := by
    intro heq
    have hko : ko₁ = ko₂ := by
      have h1 := slot_mul_eq (cfg := cfg) ko₁
      have h2 := slot_mul_eq (cfg := cfg) ko₂
      rw [hs1, heq, ← hs2] at h1; omega
    subst hko
    have := inv.delivAUnique i j ko₁ st₁ st₂ hi hj
    omega
  by_cases hlt_e : ko₁ / cfg.stages < ko₂ / cfg.stages
  · obtain ⟨hstj, _, hst2⟩ := inv.delivAValid j ko₂ st₂ hj
    obtain ⟨pw2, hpws2, hpw2⟩ := inv.initAfterProdWait st₂ ko₂ (Or.inl hst2)
    have hge := inv.prodWaitConsArrCount pw2 cfg.leaderIdx ko₂
      (by rw [cfg.prodProg_leader]; exact hpw2) cfg.leaderIdx
    rw [hs2] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg cfg.leaderIdx sl) pw2 (ko₁ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx cfg.leaderIdx sl x hidx his
    rw [hcnt] at hw
    have hko1_eq : sl.val + ko₁ / cfg.stages * cfg.stages = ko₁ := by rw [← hs1, slot_mul_eq]
    rw [hko1_eq] at hw
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w cfg.leaderIdx ko₁ hw (ko₁ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdA
    have hdi : dA = i := inv.delivAUnique dA i ko₁ sA st₁ hdA hi
    subst hdi
    have hprogx : x.program? = some (cfg.consThread cfg.leaderIdx) := by
      cases x with
      | segment _ _ _ => simp [isConsArr] at his
      | delivered _ _ _ => simp [isConsArr] at his
      | issued prog em => simp [isConsArr] at his; exact congrArg some his.1
    have h1 := hb_delivA_to_consWait inv (p := cfg.aSlot sl) hdAw rfl hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := cfg.aSlot sl) hwi hw hidx rfl hprogx
    have h3 := hb_consArr_to_prodWait inv (p := cfg.aSlot sl) hidx_lt hidx (by rw [hs2]; exact his) hpw2
    have h4 := hb_po (cfg := cfg) (r := r) (p := cfg.aSlot sl) hpws2 hpw2 hst2 rfl rfl
    have h5 := hb_init_deliv (cfg := cfg) (r := r) (p := cfg.aSlot sl) hstj hst2 hj rfl
      (cfg.prodTmaAEmission_event r ko₂)
    exact (((h1.trans h2).trans h3).trans h4).trans h5
  · exfalso
    obtain ⟨hsti, _, hst1⟩ := inv.delivAValid i ko₁ st₁ hi
    obtain ⟨pw1, hpws1, hpw1⟩ := inv.initAfterProdWait st₁ ko₁ (Or.inl hst1)
    have hge := inv.prodWaitConsArrCount pw1 cfg.leaderIdx ko₁
      (by rw [cfg.prodProg_leader]; exact hpw1) cfg.leaderIdx
    rw [hs1] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg cfg.leaderIdx sl) pw1 (ko₂ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx cfg.leaderIdx sl x hidx his
    rw [hcnt] at hw
    have hko2_eq : sl.val + ko₂ / cfg.stages * cfg.stages = ko₂ := by rw [← hs2, slot_mul_eq]
    rw [hko2_eq] at hw
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w cfg.leaderIdx ko₂ hw (ko₂ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdA
    have hdj : dA = j := inv.delivAUnique dA j ko₂ sA st₂ hdA hj
    omega

/-- Core HB proof for consecutive TMA B deliveries on the same slot. -/
private theorem hb_delivB_delivB {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {i j ko₁ ko₂ st₁ st₂ : Nat} {sl : Fin cfg.stages}
    (hlt : i < j) (hs1 : cfg.slot ko₁ = sl) (hs2 : cfg.slot ko₂ = sl)
    (hi : s.history[i]? = some (.delivered cfg.prodLeader (cfg.tmaBTransfer ko₁) st₁))
    (hj : s.history[j]? = some (.delivered cfg.prodLeader (cfg.tmaBTransfer ko₂) st₂)) :
    HB (ringLaunch cfg r) s.history (cfg.bSlot sl) i j := by
  have hne : ko₁ / cfg.stages ≠ ko₂ / cfg.stages := by
    intro heq
    have hko : ko₁ = ko₂ := by
      have h1 := slot_mul_eq (cfg := cfg) ko₁
      have h2 := slot_mul_eq (cfg := cfg) ko₂
      rw [hs1, heq, ← hs2] at h1; omega
    subst hko
    have := inv.delivBUnique i j ko₁ st₁ st₂ hi hj
    omega
  by_cases hlt_e : ko₁ / cfg.stages < ko₂ / cfg.stages
  · obtain ⟨hstj, _, hst2⟩ := inv.delivBValid j ko₂ st₂ hj
    obtain ⟨pw2, hpws2, hpw2⟩ := inv.initAfterProdWait st₂ ko₂ (Or.inr hst2)
    have hge := inv.prodWaitConsArrCount pw2 cfg.leaderIdx ko₂
      (by rw [cfg.prodProg_leader]; exact hpw2) cfg.leaderIdx
    rw [hs2] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg cfg.leaderIdx sl) pw2 (ko₁ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx cfg.leaderIdx sl x hidx his
    rw [hcnt] at hw
    have hko1_eq : sl.val + ko₁ / cfg.stages * cfg.stages = ko₁ := by rw [← hs1, slot_mul_eq]
    rw [hko1_eq] at hw
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w cfg.leaderIdx ko₁ hw (ko₁ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdB
    have hdi : dB = i := inv.delivBUnique dB i ko₁ sB st₁ hdB hi
    subst hdi
    have hprogx : x.program? = some (cfg.consThread cfg.leaderIdx) := by
      cases x with
      | segment _ _ _ => simp [isConsArr] at his
      | delivered _ _ _ => simp [isConsArr] at his
      | issued prog em => simp [isConsArr] at his; exact congrArg some his.1
    have h1 := hb_delivB_to_consWait inv (p := cfg.bSlot sl) hdBw rfl hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := cfg.bSlot sl) hwi hw hidx rfl hprogx
    have h3 := hb_consArr_to_prodWait inv (p := cfg.bSlot sl) hidx_lt hidx (by rw [hs2]; exact his) hpw2
    have h4 := hb_po (cfg := cfg) (r := r) (p := cfg.bSlot sl) hpws2 hpw2 hst2 rfl rfl
    have h5 := hb_init_deliv (cfg := cfg) (r := r) (p := cfg.bSlot sl) hstj hst2 hj rfl
      (cfg.prodTmaBEmission_event r ko₂)
    exact (((h1.trans h2).trans h3).trans h4).trans h5
  · exfalso
    obtain ⟨hsti, _, hst1⟩ := inv.delivBValid i ko₁ st₁ hi
    obtain ⟨pw1, hpws1, hpw1⟩ := inv.initAfterProdWait st₁ ko₁ (Or.inr hst1)
    have hge := inv.prodWaitConsArrCount pw1 cfg.leaderIdx ko₁
      (by rw [cfg.prodProg_leader]; exact hpw1) cfg.leaderIdx
    rw [hs1] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg cfg.leaderIdx sl) pw1 (ko₂ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx cfg.leaderIdx sl x hidx his
    rw [hcnt] at hw
    have hko2_eq : sl.val + ko₂ / cfg.stages * cfg.stages = ko₂ := by rw [← hs2, slot_mul_eq]
    rw [hko2_eq] at hw
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w cfg.leaderIdx ko₂ hw (ko₂ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdB
    have hdj : dB = j := inv.delivBUnique dB j ko₂ sB st₂ hdB hj
    omega

/-- No data race holds on any configuration satisfying `RingInv`. -/
theorem no_dataRace_of_inv {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) : ¬ DataRace (ringLaunch cfg r) s.history := by
  intro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, haccX, haccY, hwr, hnotAt, hnotHB⟩
  have hxShape := inv.histShape x (List.mem_of_getElem? hi)
  have hyShape := inv.histShape y (List.mem_of_getElem? hj)
  have hxCta := access_implies_owner_cta hxShape haccX
  have hyCta := access_implies_owner_cta hyShape haccY
  rcases occShape_access_cases hxShape haccX with
    ⟨ko₁, st₁, rfl, rfl, rfl, rfl⟩ |
    ⟨ko₁, st₁, rfl, rfl, rfl, rfl⟩ |
    ⟨kc₁, sl₁, rfl, hseg1⟩ |
    ⟨rfl, rfl, ko₁, hp1⟩ |
    ⟨hbar1, o₁, rfl⟩
  · -- x = delivA(ko₁), p = aSlot (slot ko₁)
    rcases occShape_access_cases hyShape haccY with
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨kc₂, sl₂, rfl, hseg2⟩ |
      ⟨rfl, rfl, ko₂, hp2⟩ |
      ⟨hbar2, _, rfl⟩
    · have hs := cfg.aSlot_injective hp2
      exact hnotHB (hb_delivA_delivA inv hlt rfl hs.symm hi hj)
    · exact absurd hp2 (cfg.aSlot_ne_bSlot _ _)
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · have hs := cfg.aSlot_injective hp2; subst hs
        exact hnotHB (hb_delivA_gemm inv hlt rfl hi hj)
      · exact absurd hp2 (cfg.aSlot_ne_bSlot _ _)
      · exact absurd hp2.symm (cfg.cCell_ne_aSlot _ _)
    · rcases hp2 with hp2 | hp2
      · exact absurd hp2.symm (cfg.srcA_ne_aSlot _ _)
      · exact absurd hp2.symm (cfg.srcB_ne_aSlot _ _)
    · rcases hbar2 with ⟨sl, hp2 | hp2⟩
      · exact absurd hp2 (cfg.aSlot_ne_fullBar _ _)
      · exact absurd hp2 (cfg.aSlot_ne_emptyBar _ _)
  · -- x = delivB(ko₁), p = bSlot (slot ko₁)
    rcases occShape_access_cases hyShape haccY with
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨kc₂, sl₂, rfl, hseg2⟩ |
      ⟨rfl, rfl, ko₂, hp2⟩ |
      ⟨hbar2, _, rfl⟩
    · exact absurd hp2.symm (cfg.aSlot_ne_bSlot _ _)
    · have hs := cfg.bSlot_injective hp2
      exact hnotHB (hb_delivB_delivB inv hlt rfl hs.symm hi hj)
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · exact absurd hp2.symm (cfg.aSlot_ne_bSlot _ _)
      · have hs := cfg.bSlot_injective hp2; subst hs
        exact hnotHB (hb_delivB_gemm inv hlt rfl hi hj)
      · exact absurd hp2.symm (cfg.cCell_ne_bSlot _ _)
    · rcases hp2 with hp2 | hp2
      · exact absurd hp2.symm (cfg.srcA_ne_bSlot _ _)
      · exact absurd hp2.symm (cfg.srcB_ne_bSlot _ _)
    · rcases hbar2 with ⟨sl, hp2 | hp2⟩
      · exact absurd hp2 (cfg.bSlot_ne_fullBar _ _)
      · exact absurd hp2 (cfg.bSlot_ne_emptyBar _ _)
  · -- x = gemm(kc₁, sl₁)
    rcases hseg1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl⟩
    · -- p = aSlot sl₁, k = .load
      rcases occShape_access_cases hyShape haccY with
        ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
        ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
        ⟨kc₂, sl₂, rfl, hseg2⟩ |
        ⟨rfl, rfl, _, _⟩ |
        ⟨hbar2, _, rfl⟩
      · have hs := cfg.aSlot_injective hp2
        exact hnotHB (hb_gemm_delivA inv hlt hs.symm hi hj)
      · exact absurd hp2 (cfg.aSlot_ne_bSlot _ _)
      · rcases hseg2 with ⟨_, rfl, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
        · simp [AccessKind.writes] at hwr
        · exact absurd hp2 (cfg.aSlot_ne_bSlot _ _)
        · exact absurd hp2.symm (cfg.cCell_ne_aSlot _ _)
      · simp [AccessKind.writes] at hwr
      · rcases hbar2 with ⟨sl, hp2 | hp2⟩
        · exact absurd hp2 (cfg.aSlot_ne_fullBar _ _)
        · exact absurd hp2 (cfg.aSlot_ne_emptyBar _ _)
    · -- p = bSlot sl₁, k = .load
      rcases occShape_access_cases hyShape haccY with
        ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
        ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
        ⟨kc₂, sl₂, rfl, hseg2⟩ |
        ⟨rfl, rfl, _, _⟩ |
        ⟨hbar2, _, rfl⟩
      · exact absurd hp2.symm (cfg.aSlot_ne_bSlot _ _)
      · have hs := cfg.bSlot_injective hp2
        exact hnotHB (hb_gemm_delivB inv hlt hs.symm hi hj)
      · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨_, rfl, _⟩ | ⟨hp2, _⟩
        · exact absurd hp2.symm (cfg.aSlot_ne_bSlot _ _)
        · simp [AccessKind.writes] at hwr
        · exact absurd hp2.symm (cfg.cCell_ne_bSlot _ _)
      · simp [AccessKind.writes] at hwr
      · rcases hbar2 with ⟨sl, hp2 | hp2⟩
        · exact absurd hp2 (cfg.bSlot_ne_fullBar _ _)
        · exact absurd hp2 (cfg.bSlot_ne_emptyBar _ _)
    · -- p = cCell kc₁: only `consThread kc₁` accesses `cCell kc₁` -> program order!
      rcases occShape_access_cases hyShape haccY with
        ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
        ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
        ⟨kc₂, sl₂, rfl, hseg2⟩ |
        ⟨rfl, rfl, ko₂, hp2⟩ |
        ⟨hbar2, _, rfl⟩
      · exact absurd hp2 (cfg.cCell_ne_aSlot _ _)
      · exact absurd hp2 (cfg.cCell_ne_bSlot _ _)
      · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
        · exact absurd hp2 (cfg.cCell_ne_aSlot _ _)
        · exact absurd hp2 (cfg.cCell_ne_bSlot _ _)
        · have hk := cfg.cCell_injective hp2; subst hk
          exact hnotHB (hb_po (cfg := cfg) (r := r) hlt hi hj rfl rfl)
      · rcases hp2 with hp2 | hp2
        · exact absurd hp2.symm (cfg.srcA_ne_cCell _ _)
        · exact absurd hp2.symm (cfg.srcB_ne_cCell _ _)
      · rcases hbar2 with ⟨sl, hp2 | hp2⟩
        · exact absurd hp2 (cfg.cCell_ne_fullBar _ _)
        · exact absurd hp2 (cfg.cCell_ne_emptyBar _ _)
  · -- x reads srcA/srcB: nothing ever writes srcA/srcB!
    rcases occShape_access_cases hyShape haccY with
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨kc₂, sl₂, rfl, hseg2⟩ |
      ⟨rfl, rfl, _, _⟩ |
      ⟨hbar2, _, rfl⟩
    · rcases hp1 with rfl | rfl
      · exact absurd hp2 (cfg.srcA_ne_aSlot _ _)
      · exact absurd hp2 (cfg.srcB_ne_aSlot _ _)
    · rcases hp1 with rfl | rfl
      · exact absurd hp2 (cfg.srcA_ne_bSlot _ _)
      · exact absurd hp2 (cfg.srcB_ne_bSlot _ _)
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · rcases hp1 with rfl | rfl
        · exact absurd hp2 (cfg.srcA_ne_aSlot _ _)
        · exact absurd hp2 (cfg.srcB_ne_aSlot _ _)
      · rcases hp1 with rfl | rfl
        · exact absurd hp2 (cfg.srcA_ne_bSlot _ _)
        · exact absurd hp2 (cfg.srcB_ne_bSlot _ _)
      · rcases hp1 with rfl | rfl
        · exact absurd hp2 (cfg.srcA_ne_cCell _ _)
        · exact absurd hp2 (cfg.srcB_ne_cCell _ _)
    · simp [AccessKind.writes] at hwr
    · rcases hbar2 with ⟨sl, hp2 | hp2⟩ <;> rcases hp1 with rfl | rfl
      · exact absurd hp2 (cfg.srcA_ne_fullBar _ _)
      · exact absurd hp2 (cfg.srcB_ne_fullBar _ _)
      · exact absurd hp2 (cfg.srcA_ne_emptyBar _ _)
      · exact absurd hp2 (cfg.srcB_ne_emptyBar _ _)
  · -- x is CTA-atomic on fullBar/emptyBar: y must also be CTA-atomic on that barrier word!
    rcases occShape_access_cases hyShape haccY with
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨ko₂, st₂, rfl, hp2, rfl, rfl⟩ |
      ⟨kc₂, sl₂, rfl, hseg2⟩ |
      ⟨rfl, rfl, ko₂, hp2⟩ |
      ⟨_, o₂, rfl⟩
    · rcases hbar1 with ⟨sl, rfl | rfl⟩
      · exact absurd hp2.symm (cfg.aSlot_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.aSlot_ne_emptyBar _ _)
    · rcases hbar1 with ⟨sl, rfl | rfl⟩
      · exact absurd hp2.symm (cfg.bSlot_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.bSlot_ne_emptyBar _ _)
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩ <;> rcases hbar1 with ⟨sl, rfl | rfl⟩
      · exact absurd hp2.symm (cfg.aSlot_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.aSlot_ne_emptyBar _ _)
      · exact absurd hp2.symm (cfg.bSlot_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.bSlot_ne_emptyBar _ _)
      · exact absurd hp2.symm (cfg.cCell_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.cCell_ne_emptyBar _ _)
    · rcases hp2 with hp2 | hp2 <;> rcases hbar1 with ⟨sl, rfl | rfl⟩
      · exact absurd hp2.symm (cfg.srcA_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.srcA_ne_emptyBar _ _)
      · exact absurd hp2.symm (cfg.srcB_ne_fullBar _ _)
      · exact absurd hp2.symm (cfg.srcB_ne_emptyBar _ _)
    · apply hnotAt
      simp [Mode.AtomicFor, Scope.covers, hxCta, hyCta]

/-- Helper: `InFlight s.trace p` implies some `o ∈ s.pending` has `p ∈ o.transfer.dst`. -/
private theorem inFlight_imp_exists_pending {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {p : Addr} (hinf : InFlight s.trace p) :
    ∃ o ∈ s.pending, p ∈ o.transfer.dst := by
  obtain ⟨t, hpos, hdst⟩ := hinf
  have hpend := inv.tracePending t
  rw [hpend, List.countP_pos_iff] at hpos
  obtain ⟨o, ho, hteq⟩ := hpos
  simp only [decide_eq_true_eq] at hteq
  exact ⟨o, ho, hteq ▸ hdst⟩

/-- Helper: cells outside `aSlot`/`bSlot` are never `InFlight` under `RingInv`. -/
private theorem not_inFlight_nonSlot {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {p : Addr} (hneA : ∀ sl, p ≠ cfg.aSlot sl) (hneB : ∀ sl, p ≠ cfg.bSlot sl) :
    ¬ InFlight s.trace p := by
  intro hinf
  obtain ⟨o, ho, hdst⟩ := inFlight_imp_exists_pending inv hinf
  obtain ⟨_, _, ko, _, hAB⟩ := inv.pendShape o ho
  rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, _, _⟩
  · rw [ht] at hdst; simp only [RingConfig.tmaATransfer, List.mem_singleton] at hdst
    exact hneA (cfg.slot ko) hdst
  · rw [ht] at hdst; simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hdst
    exact hneB (cfg.slot ko) hdst

/-- Helper: `AccessibleAt` for any CTA-local or global address under `ringLaunch`. -/
private theorem accessibleAt_ring {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {a : Agent} {p : Addr} (hacc : Accessible a p.space) (hns : ∀ rk, p.space = .global rk → rk = a.rankOf) :
    AccessibleAt (ringLaunch cfg r).symm a p := by
  refine ⟨hacc, ?_⟩
  cases hsp : p.space with
  | global rk =>
    exact Or.inl (hns rk hsp)
  | _ => trivial

/-- No `PendingFault` holds on any configuration satisfying `RingInv`. -/
private theorem no_pendingFault_of_inv {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {o : Outstanding} (ho : o ∈ s.pending) : ¬ PendingFault (ringLaunch cfg r) s o := by
  obtain ⟨hown, hval, ko, hltko, hAB⟩ := inv.pendShape o ho
  -- First show `cfg.cta` is live because consumer `leaderIdx` has `cIter < cfg.iters`!
  have hcons_live : s.pc (cfg.consThread cfg.leaderIdx) ≠ none := by
    intro hnone
    have hci_eq : cIter cfg s cfg.leaderIdx = cfg.iters := by unfold cIter; rw [hnone]
    have hcArr_ge : ko / cfg.stages + 1 ≤ cArr cfg s cfg.leaderIdx (cfg.slot ko) := by
      unfold cArr; rw [hci_eq]
      have h1 : MbarrierRing.uses cfg.stages (ko + 1) (cfg.slot ko) ≤
          MbarrierRing.uses cfg.stages cfg.iters (cfg.slot ko) :=
        uses_monotone_le cfg.stages_pos (by omega) (cfg.slot ko)
      rw [uses_succ_eq, if_pos rfl, uses_eq_div_of_slot] at h1; exact h1
    rcases hAB with ⟨_, hdelEq, _, _⟩ | ⟨_, hdelEq, _, _⟩
    · have h1 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
      have h2 := inv.consBehindTmaA (cfg.slot ko) cfg.leaderIdx; omega
    · have h1 := (cArr_le_cWait (s := s) cfg.leaderIdx (cfg.slot ko)).1
      have h2 := inv.consBehindTmaB (cfg.slot ko) cfg.leaderIdx; omega
  have hcta_live : ∀ sp : Space, (sp = .shared cfg.cta ∨ sp = .barrier cfg.cta) → sp.live s.Running := by
    intro sp hsp
    rcases hsp with rfl | rfl <;>
      exact ⟨cfg.consTid cfg.leaderIdx, cfg.consThread cfg.leaderIdx, 0, hcons_live,
        by simp [RingConfig.consThread, Agent.within]⟩
  intro hf
  rcases hf with hnotacc | ⟨k, p, m, hmem, hdead⟩ | ⟨b, hcomp, hop, hnone⟩ | ⟨b, p, hcomp, hword, hdst⟩
  · apply hnotacc; intro k p m hmem
    rw [hown]
    rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, _, _⟩
    · rw [ht] at hmem
      simp [RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hmem
      rcases hmem with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact accessibleAt_ring (by simp [RingConfig.aSlot, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.aSlot])
      · exact accessibleAt_ring (by simp [RingConfig.srcA, Accessible])
          (fun rk hrk => by simp [RingConfig.srcA, RingConfig.prodLeader, Agent.rankOf] at hrk ⊢; exact hrk.symm)
      · exact accessibleAt_ring (by simp [RingConfig.fullBar, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.fullBar])
    · rw [ht] at hmem
      simp [RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hmem
      rcases hmem with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact accessibleAt_ring (by simp [RingConfig.bSlot, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.bSlot])
      · exact accessibleAt_ring (by simp [RingConfig.srcB, Accessible])
          (fun rk hrk => by simp [RingConfig.srcB, RingConfig.prodLeader, Agent.rankOf] at hrk ⊢; exact hrk.symm)
      · exact accessibleAt_ring (by simp [RingConfig.fullBar, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.fullBar])
  · rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, _, _⟩
    · rw [ht] at hmem
      simp [RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hmem
      rcases hmem with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact hdead (hcta_live _ (Or.inl rfl))
      · exact hdead trivial
      · exact hdead (hcta_live _ (Or.inr rfl))
    · rw [ht] at hmem
      simp [RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hmem
      rcases hmem with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact hdead (hcta_live _ (Or.inl rfl))
      · exact hdead trivial
      · exact hdead (hcta_live _ (Or.inr rfl))
  · rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, _, _⟩
    · rw [ht] at hcomp; simp [RingConfig.tmaATransfer] at hcomp; subst hcomp
      simp only [Machine.count?] at hnone; rw [inv.fullWords (cfg.slot ko)] at hnone; cases hnone
    · rw [ht] at hcomp; simp [RingConfig.tmaBTransfer] at hcomp; subst hcomp
      simp only [Machine.count?] at hnone; rw [inv.fullWords (cfg.slot ko)] at hnone; cases hnone
  · rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, _, _⟩
    · rw [ht] at hcomp hdst; simp [RingConfig.tmaATransfer] at hcomp hdst; subst hcomp; subst hdst
      injection hword with heq; exact cfg.aSlot_ne_fullBar _ _ heq.symm
    · rw [ht] at hcomp hdst; simp [RingConfig.tmaBTransfer] at hcomp hdst; subst hcomp; subst hdst
      injection hword with heq; exact cfg.bSlot_ne_fullBar _ _ heq.symm

/-- Any ready cursor in a `RingInv` configuration can execute `step.segment`. -/
private theorem ready_has_step {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) {a : Agent} {pc : RingPC}
    (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step (ringLaunch cfg r) s (.agent a) next := by
  have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
    cases hp : cfg.findProd a with
    | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
    | none =>
      cases hc : cfg.findCons a with
      | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
      | none =>
        have hnone := inv.cursors.1 a hp hc; rw [hnone] at atPC; cases atPC
  rcases hact with ⟨kp, rfl⟩ | ⟨kc, rfl⟩
  · -- Producer segment is always `emptySegment`
    have hseg : ((ringLaunch cfg r).program (cfg.prodProg kp)).segment pc = emptySegment (cfg.prodProg kp) := by
      simp [ringLaunch, cfg.findProd_prodProg, prodProgram]
    exact ⟨_, step.segment atPC hseg.symm rfl (fun p hp => by simp [emptySegment] at hp) rfl⟩
  · -- Consumer segment: `gemmSegment` at `consGemm`, `emptySegment` otherwise
    have hcur := inv.cursors.2.2 kc; rw [atPC] at hcur
    cases pc with
    | consGemm ko =>
      have hseg : ((ringLaunch cfg r).program (cfg.consThread kc)).segment (.consGemm ko) =
          gemmSegment cfg kc (cfg.slot ko) := by
        simp [ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread, consProgram]
      have hci0 : cIter cfg s kc = ko := by unfold cIter; rw [atPC]
      have hcw0 : cPastWait cfg s kc = Bool.true := by unfold cPastWait; rw [atPC]
      have hnoA : ¬ InFlight s.trace (cfg.aSlot (cfg.slot ko)) := by
        intro hinf
        obtain ⟨o, ho, hdst⟩ := inFlight_imp_exists_pending inv hinf
        obtain ⟨_, _, ko', _, hAB⟩ := inv.pendShape o ho
        rcases hAB with ⟨ht, _, hissEq, _⟩ | ⟨ht, _, _, _⟩
        · rw [ht] at hdst; simp only [RingConfig.tmaATransfer, List.mem_singleton] at hdst
          have hsl := cfg.aSlot_injective hdst
          have h1 := inv.consBehindTmaA (cfg.slot ko) kc
          have h2 := (tmaAIssued_le_pWait inv.cursors (cfg.slot ko)).2
          have h3 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx kc
          unfold cWait at h1; rw [hci0, hcw0, uses_eq_div_of_slot] at h1
          unfold cArr at h3; rw [hci0, uses_eq_div_of_slot] at h3
          rw [hsl] at h1 h2 h3; simp at h1; omega
        · rw [ht] at hdst; simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hdst
          exact cfg.aSlot_ne_bSlot _ _ hdst
      have hnoB : ¬ InFlight s.trace (cfg.bSlot (cfg.slot ko)) := by
        intro hinf
        obtain ⟨o, ho, hdst⟩ := inFlight_imp_exists_pending inv hinf
        obtain ⟨_, _, ko', _, hAB⟩ := inv.pendShape o ho
        rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, hissEq, _⟩
        · rw [ht] at hdst; simp only [RingConfig.tmaATransfer, List.mem_singleton] at hdst
          exact cfg.aSlot_ne_bSlot _ _ hdst.symm
        · rw [ht] at hdst; simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hdst
          have hsl := cfg.bSlot_injective hdst
          have h1 := inv.consBehindTmaB (cfg.slot ko) kc
          have h2 := Nat.le_trans (tmaBIssued_le_tmaAIssued inv.cursors (cfg.slot ko)).2
            (tmaAIssued_le_pWait inv.cursors (cfg.slot ko)).2
          have h3 := inv.prodBehindCons (cfg.slot ko) cfg.leaderIdx kc
          unfold cWait at h1; rw [hci0, hcw0, uses_eq_div_of_slot] at h1
          unfold cArr at h3; rw [hci0, uses_eq_div_of_slot] at h3
          rw [hsl] at h1 h2 h3; simp at h1; omega
      have hnoC : ¬ InFlight s.trace (cfg.cCell kc) :=
        not_inFlight_nonSlot inv (fun sl => cfg.cCell_ne_aSlot kc sl) (fun sl => cfg.cCell_ne_bSlot kc sl)
      refine ⟨_, step.segment atPC hseg.symm rfl (fun p hp => ?_) rfl⟩
      simp only [gemmSegment, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
      rcases hp with (rfl | rfl | rfl) | rfl
      · exact ⟨accessibleAt_ring (by simp [RingConfig.aSlot, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.aSlot]), hnoA⟩
      · exact ⟨accessibleAt_ring (by simp [RingConfig.bSlot, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.bSlot]), hnoB⟩
      · exact ⟨accessibleAt_ring (by simp [RingConfig.cCell, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.cCell]), hnoC⟩
      · exact ⟨accessibleAt_ring (by simp [RingConfig.cCell, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.cCell]), hnoC⟩
    | consWait ko =>
      have hseg : ((ringLaunch cfg r).program (cfg.consThread kc)).segment (.consWait ko) =
          emptySegment (cfg.consThread kc) := by
        simp [ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread, consProgram]
      exact ⟨_, step.segment atPC hseg.symm rfl (fun p hp => by simp [emptySegment] at hp) rfl⟩
    | prodWait _ => exact absurd hcur id
    | prodIssueA _ => exact absurd hcur id
    | prodIssueB _ => exact absurd hcur id
    | prodArrive _ => exact absurd hcur id

/-- Every waiting cursor in a `RingInv` configuration either fires or is a `BlockedGroup`. -/
private theorem waiting_fire_or_blocked {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s : Config RingPC} (inv : RingInv cfg r s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → RingPC}
    (atPC : s.pc a = some (.waiting h t k)) :
    (∃ next, step (ringLaunch cfg r) s (.agent a) next) ∨
    ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup (ringLaunch cfg r) a s.toMachine (h :: t)) := by
  have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
    cases hp : cfg.findProd a with
    | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
    | none =>
      cases hc : cfg.findCons a with
      | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
      | none =>
        have hnone := inv.cursors.1 a hp hc; rw [hnone] at atPC; cases atPC
  rcases hact with ⟨kp, rfl⟩ | ⟨kc, rfl⟩
  · have hcur := inv.cursors.2.1 kp; rw [atPC] at hcur
    obtain ⟨rfl, hcases⟩ := hcur
    rcases hcases with ⟨ko, _, rfl, rfl⟩ | ⟨hk0, ko, _, rfl, rfl⟩ | ⟨hk0, ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
    · -- prodEmptyWait
      have hacc : (cfg.prodEmptyWaitEmission r kp ko).event.AccessibleBy (ringLaunch cfg r).symm
          (cfg.prodEmptyWaitEmission r kp ko).actor := by
        intro kind p mode hmem
        simp [RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent, Event.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact accessibleAt_ring (by simp [RingConfig.emptyBar, RingConfig.prodEmptyWaitEmission,
          RingConfig.prodThread, Accessible, Agent.within, Agent.cta?]) (by simp [RingConfig.emptyBar])
      have hfree : ∀ kind p mode, (kind, p, mode) ∈ (cfg.prodEmptyWaitEmission r kp ko).event.accesses →
          ¬ InFlight s.trace p := by
        intro kind p mode hmem
        simp [RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent, Event.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact not_inFlight_nonSlot inv (fun sl => (cfg.aSlot_ne_emptyBar sl _).symm)
          (fun sl => (cfg.bSlot_ne_emptyBar sl _).symm)
      have hcnt : s.count? (ringLaunch cfg r).initialCount (.word (cfg.emptyBar (cfg.slot ko))) =
          some (valEmpty cfg s (cfg.slot ko)) := by
        simp [Machine.count?, inv.emptyWords]
      have hwin : ∀ x ∈ [cfg.prodEmptyWaitEmission r kp ko], x.actor.within (cfg.prodProg kp) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact cfg.prodThread_within_prodProg kp
      by_cases hen : (ko / cfg.stages) * cfg.emptyWeight ≤ valEmpty cfg s (cfg.slot ko)
      · left
        have hord : ¬ PendingFence s.toMachine (cfg.prodEmptyWaitEmission r kp ko) := by
          intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
            (rw [cfg.prodEmptyWaitEmission_event] at hev; simp [RingConfig.prodEmptyWaitEvent] at hev)
        have hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodEmptyWaitEmission r kp ko) s.mem s.pending
            (some (.of .nat (valEmpty cfg s (cfg.slot ko)))) := by
          rw [emission_eq_mk (cfg.prodEmptyWaitEmission r kp ko) rfl (cfg.prodEmptyWaitEmission_event r kp ko) rfl]
          exact Fire.wait (cfg.prodThread kp) (.word (cfg.emptyBar (cfg.slot ko))) .ge
            ((ko / cfg.stages) * cfg.emptyWeight) (.atomic .cta .acquire) (valEmpty cfg s (cfg.slot ko)) hcnt hen
        exact ⟨_, step.fire atPC hwin (.cons hacc hfree hord hf (.nil _))⟩
      · right
        refine ⟨hwin, [], cfg.prodEmptyWaitEmission r kp ko, [], s.toMachine, [], rfl, .nil _,
          hacc, hfree, Or.inr ⟨.word (cfg.emptyBar (cfg.slot ko)), .ge, (ko / cfg.stages) * cfg.emptyWeight,
            .atomic .cta .acquire, valEmpty cfg s (cfg.slot ko), rfl, cfg.prodEmptyWaitEmission_event r kp ko,
            hcnt, hen⟩⟩
    · -- prodTmaA: always fires!
      obtain rfl : kp = cfg.leaderIdx := Fin.ext hk0
      left
      have hacc : (cfg.prodTmaAEmission r ko).event.AccessibleBy (ringLaunch cfg r).symm
          (cfg.prodTmaAEmission r ko).actor := by
        intro kind p mode hmem
        simp [RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hmem
      have hfree : ∀ kind p mode, (kind, p, mode) ∈ (cfg.prodTmaAEmission r ko).event.accesses →
          ¬ InFlight s.trace p := by
        intro kind p mode hmem
        simp [RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hmem
      have hwin : ∀ x ∈ [cfg.prodTmaAEmission r ko], x.actor.within (cfg.prodProg cfg.leaderIdx) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        rw [cfg.prodProg_leader]; exact cfg.prodLeader_within_prodLeader
      have hord : ¬ PendingFence s.toMachine (cfg.prodTmaAEmission r ko) := by
        intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
          (rw [cfg.prodTmaAEmission_event] at hev; cases hev)
      have hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodTmaAEmission r ko) s.mem
          (⟨cfg.prodLeader, cfg.tmaATransfer ko, s.history.length, none⟩ :: s.pending) none := by
        rw [emission_eq_mk (cfg.prodTmaAEmission r ko) rfl (cfg.prodTmaAEmission_event r ko) rfl]
        exact Fire.initiate cfg.prodLeader (cfg.tmaATransfer ko) rfl
      exact ⟨_, step.fire atPC hwin (.cons hacc hfree hord hf (.nil _))⟩
    · -- prodTmaB: always fires!
      obtain rfl : kp = cfg.leaderIdx := Fin.ext hk0
      left
      have hacc : (cfg.prodTmaBEmission r ko).event.AccessibleBy (ringLaunch cfg r).symm
          (cfg.prodTmaBEmission r ko).actor := by
        intro kind p mode hmem
        simp [RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hmem
      have hfree : ∀ kind p mode, (kind, p, mode) ∈ (cfg.prodTmaBEmission r ko).event.accesses →
          ¬ InFlight s.trace p := by
        intro kind p mode hmem
        simp [RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hmem
      have hwin : ∀ x ∈ [cfg.prodTmaBEmission r ko], x.actor.within (cfg.prodProg cfg.leaderIdx) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        rw [cfg.prodProg_leader]; exact cfg.prodLeader_within_prodLeader
      have hord : ¬ PendingFence s.toMachine (cfg.prodTmaBEmission r ko) := by
        intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
          (rw [cfg.prodTmaBEmission_event] at hev; cases hev)
      have hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodTmaBEmission r ko) s.mem
          (⟨cfg.prodLeader, cfg.tmaBTransfer ko, s.history.length, none⟩ :: s.pending) none := by
        rw [emission_eq_mk (cfg.prodTmaBEmission r ko) rfl (cfg.prodTmaBEmission_event r ko) rfl]
        exact Fire.initiate cfg.prodLeader (cfg.tmaBTransfer ko) rfl
      exact ⟨_, step.fire atPC hwin (.cons hacc hfree hord hf (.nil _))⟩
    · -- prodFullArrive: always fires!
      left
      have hacc : (cfg.prodFullArriveEmission r kp ko).event.AccessibleBy (ringLaunch cfg r).symm
          (cfg.prodFullArriveEmission r kp ko).actor := by
        intro kind p mode hmem
        simp [RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent, Event.accesses, Bump.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact accessibleAt_ring (by simp [RingConfig.fullBar, RingConfig.prodFullArriveEmission,
          RingConfig.prodThread, Accessible, Agent.within, Agent.cta?]) (by simp [RingConfig.fullBar])
      have hfree : ∀ kind p mode, (kind, p, mode) ∈ (cfg.prodFullArriveEmission r kp ko).event.accesses →
          ¬ InFlight s.trace p := by
        intro kind p mode hmem
        simp [RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent, Event.accesses, Bump.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact not_inFlight_nonSlot inv (fun sl => (cfg.aSlot_ne_fullBar sl _).symm)
          (fun sl => (cfg.bSlot_ne_fullBar sl _).symm)
      have hwin : ∀ x ∈ [cfg.prodFullArriveEmission r kp ko], x.actor.within (cfg.prodProg kp) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact cfg.prodThread_within_prodProg kp
      have hcnt : s.count? (ringLaunch cfg r).initialCount (.word (cfg.fullBar (cfg.slot ko))) =
          some (valFull cfg s (cfg.slot ko)) := by
        simp [Machine.count?, inv.fullWords]
      have hord : ¬ PendingFence s.toMachine (cfg.prodFullArriveEmission r kp ko) := by
        intro hpf
        rcases hpf with ⟨_, _, _, _, b, _, _, _, _, _, _, hev, _, ⟨_, hsh⟩, _⟩ | ⟨⟨_, _, hev⟩, _⟩
        · rw [cfg.prodFullArriveEmission_event] at hev; simp [RingConfig.prodFullArriveEvent] at hev
          subst hev; cases hsh
        · rw [cfg.prodFullArriveEmission_event] at hev; simp [RingConfig.prodFullArriveEvent] at hev
      have hf : Fire (ringLaunch cfg r) s.toMachine (cfg.prodFullArriveEmission r kp ko)
          (cfg.cells.put s.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (valFull cfg s (cfg.slot ko) + 1)))
          s.pending (some (.of .nat (valFull cfg s (cfg.slot ko)))) := by
        rw [emission_eq_mk (cfg.prodFullArriveEmission r kp ko) rfl (cfg.prodFullArriveEmission_event r kp ko) rfl]
        exact Fire.bump (cfg.prodThread kp)
          ⟨.word (cfg.fullBar (cfg.slot ko)), .add, 1, .atomic .cta .release⟩
          (valFull cfg s (cfg.slot ko)) (fun _ => hcnt)
      exact ⟨_, step.fire atPC hwin (.cons hacc hfree hord hf (.nil _))⟩
  · -- Consumer waiting: 2 cases
    have hcur := inv.cursors.2.2 kc; rw [atPC] at hcur
    obtain ⟨rfl, hcases⟩ := hcur
    rcases hcases with ⟨ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
    · -- consFullWait
      have hacc : (cfg.consFullWaitEmission r kc ko).event.AccessibleBy (ringLaunch cfg r).symm
          (cfg.consFullWaitEmission r kc ko).actor := by
        intro kind p mode hmem
        simp [RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent, Event.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact accessibleAt_ring (by simp [RingConfig.fullBar, RingConfig.consFullWaitEmission,
          RingConfig.consThread, Accessible, Agent.within, Agent.cta?]) (by simp [RingConfig.fullBar])
      have hfree : ∀ kind p mode, (kind, p, mode) ∈ (cfg.consFullWaitEmission r kc ko).event.accesses →
          ¬ InFlight s.trace p := by
        intro kind p mode hmem
        simp [RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent, Event.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact not_inFlight_nonSlot inv (fun sl => (cfg.aSlot_ne_fullBar sl _).symm)
          (fun sl => (cfg.bSlot_ne_fullBar sl _).symm)
      have hcnt : s.count? (ringLaunch cfg r).initialCount (.word (cfg.fullBar (cfg.slot ko))) =
          some (valFull cfg s (cfg.slot ko)) := by
        simp [Machine.count?, inv.fullWords]
      have hwin : ∀ x ∈ [cfg.consFullWaitEmission r kc ko], x.actor.within (cfg.consThread kc) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact cfg.consThread_within_consThread kc
      by_cases hen : (ko / cfg.stages + 1) * cfg.fullWeight ≤ valFull cfg s (cfg.slot ko)
      · left
        have hord : ¬ PendingFence s.toMachine (cfg.consFullWaitEmission r kc ko) := by
          intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
            (rw [cfg.consFullWaitEmission_event] at hev; simp [RingConfig.consFullWaitEvent] at hev)
        have hf : Fire (ringLaunch cfg r) s.toMachine (cfg.consFullWaitEmission r kc ko) s.mem s.pending
            (some (.of .nat (valFull cfg s (cfg.slot ko)))) := by
          rw [emission_eq_mk (cfg.consFullWaitEmission r kc ko) rfl (cfg.consFullWaitEmission_event r kc ko) rfl]
          exact Fire.wait (cfg.consThread kc) (.word (cfg.fullBar (cfg.slot ko))) .ge
            ((ko / cfg.stages + 1) * cfg.fullWeight) (.atomic .cta .acquire) (valFull cfg s (cfg.slot ko)) hcnt hen
        exact ⟨_, step.fire atPC hwin (.cons hacc hfree hord hf (.nil _))⟩
      · right
        refine ⟨hwin, [], cfg.consFullWaitEmission r kc ko, [], s.toMachine, [], rfl, .nil _,
          hacc, hfree, Or.inr ⟨.word (cfg.fullBar (cfg.slot ko)), .ge, (ko / cfg.stages + 1) * cfg.fullWeight,
            .atomic .cta .acquire, valFull cfg s (cfg.slot ko), rfl, cfg.consFullWaitEmission_event r kc ko,
            hcnt, hen⟩⟩
    · -- consEmptyArrive: always fires!
      left
      have hacc : (cfg.consEmptyArriveEmission r kc ko).event.AccessibleBy (ringLaunch cfg r).symm
          (cfg.consEmptyArriveEmission r kc ko).actor := by
        intro kind p mode hmem
        simp [RingConfig.consEmptyArriveEmission_event, RingConfig.consEmptyArriveEvent, Event.accesses, Bump.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact accessibleAt_ring (by simp [RingConfig.emptyBar, RingConfig.consEmptyArriveEmission,
          RingConfig.consThread, Accessible, Agent.within, Agent.cta?]) (by simp [RingConfig.emptyBar])
      have hfree : ∀ kind p mode, (kind, p, mode) ∈ (cfg.consEmptyArriveEmission r kc ko).event.accesses →
          ¬ InFlight s.trace p := by
        intro kind p mode hmem
        simp [RingConfig.consEmptyArriveEmission_event, RingConfig.consEmptyArriveEvent, Event.accesses, Bump.accesses] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        exact not_inFlight_nonSlot inv (fun sl => (cfg.aSlot_ne_emptyBar sl _).symm)
          (fun sl => (cfg.bSlot_ne_emptyBar sl _).symm)
      have hwin : ∀ x ∈ [cfg.consEmptyArriveEmission r kc ko], x.actor.within (cfg.consThread kc) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact cfg.consThread_within_consThread kc
      have hcnt : s.count? (ringLaunch cfg r).initialCount (.word (cfg.emptyBar (cfg.slot ko))) =
          some (valEmpty cfg s (cfg.slot ko)) := by
        simp [Machine.count?, inv.emptyWords]
      have hord : ¬ PendingFence s.toMachine (cfg.consEmptyArriveEmission r kc ko) := by
        intro hpf
        rcases hpf with ⟨_, _, _, _, b, _, _, _, _, _, _, hev, _, ⟨_, hsh⟩, _⟩ | ⟨⟨_, _, hev⟩, _⟩
        · rw [cfg.consEmptyArriveEmission_event] at hev; simp [RingConfig.consEmptyArriveEvent] at hev
          subst hev; cases hsh
        · rw [cfg.consEmptyArriveEmission_event] at hev; simp [RingConfig.consEmptyArriveEvent] at hev
      have hf : Fire (ringLaunch cfg r) s.toMachine (cfg.consEmptyArriveEmission r kc ko)
          (cfg.cells.put s.mem (cfg.emptyBar (cfg.slot ko)) (.of .nat (valEmpty cfg s (cfg.slot ko) + 1)))
          s.pending (some (.of .nat (valEmpty cfg s (cfg.slot ko)))) := by
        rw [emission_eq_mk (cfg.consEmptyArriveEmission r kc ko) rfl (cfg.consEmptyArriveEmission_event r kc ko) rfl]
        exact Fire.bump (cfg.consThread kc)
          ⟨.word (cfg.emptyBar (cfg.slot ko)), .add, 1, .atomic .cta .release⟩
          (valEmpty cfg s (cfg.slot ko)) (fun _ => hcnt)
      exact ⟨_, step.fire atPC hwin (.cons hacc hfree hord hf (.nil _))⟩

theorem no_fault_of_inv {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) : ¬ Fault (ringLaunch cfg r) s := by
  intro hf
  rcases hf with ⟨a, cursor, atPC, hno, hbad⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact hno (ready_has_step inv atPC)
    | waiting h t k =>
      rcases waiting_fire_or_blocked inv atPC with hstep | hblk
      · exact hno hstep
      · exact hbad hblk
  · exact no_pendingFault_of_inv inv ho hpf

end RingLaunchProof

/-- **Headline (`#1298`):** S4.9 data-race freedom (`DRF`) of `ringLaunch cfg r` for arbitrary
`stages > 0`, `iters`, `arriveCount > 0`, `bytesA > 0`, and `bytesB > 0` (without C3). -/
theorem ringLaunch_drf (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init) :
    DRF (ringLaunch cfg r) init :=
  fun _ _ run => RingLaunchProof.no_dataRace_of_inv (RingLaunchProof.RingInv.run hinit run)

/-- **Headline (`#1298`):** No reachable configuration of `ringLaunch cfg r` faults. -/
theorem ringLaunch_no_fault (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init)
    {sched : Schedule} {final : Config RingPC}
    (run : Run (ringLaunch cfg r) ((ringLaunch cfg r).initial init) sched final) :
    ¬ Fault (ringLaunch cfg r) final :=
  RingLaunchProof.no_fault_of_inv (RingLaunchProof.RingInv.run hinit run)

/-- **Headline (`#1298`):** Full S4.9 `Safe` judgment for `ringLaunch cfg r` (combining
`SoundLaunch`, `DRF`, and fault freedom — NO C3). -/
theorem ringLaunch_safe (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init) :
    Safe (ringLaunch cfg r) init :=
  ⟨ringLaunch_soundLaunch cfg r, ringLaunch_drf cfg r hinit,
    fun _ _ run => ringLaunch_no_fault cfg r hinit run⟩

/-! ## 10. Deadlock Freedom (`CanCompleteFromEveryPrefix` and `Completes`) -/

namespace RingLaunchProof

/-- Remaining weighted steps for producer `kp` to finish. Weighted so that issuing a TMA
transfer decreases `prodRem` by 2 while increasing `s.pending.length` by 1 (net drop ≥ 1). -/
private def prodRem (cfg : RingConfig) (s : Config RingPC) (kp : Fin cfg.arriveCount) : Nat :=
  match s.pc (cfg.prodProg kp) with
  | none => 0
  | some (.ready (.prodWait ko)) => 1 + 16 * (cfg.iters - ko)
  | some (.ready (.prodIssueA ko)) => 13 + 16 * (cfg.iters - 1 - ko)
  | some (.ready (.prodIssueB ko)) => 9 + 16 * (cfg.iters - 1 - ko)
  | some (.ready (.prodArrive ko)) => 5 + 16 * (cfg.iters - 1 - ko)
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodIssueA ko => 15 + 16 * (cfg.iters - 1 - ko)
    | .prodIssueB ko => 11 + 16 * (cfg.iters - 1 - ko)
    | .prodArrive ko => if kp.val = 0 then 7 + 16 * (cfg.iters - 1 - ko) else 15 + 16 * (cfg.iters - 1 - ko)
    | .prodWait n => 3 + 16 * (cfg.iters - n)
    | _ => 0
  | _ => 0

/-- Remaining steps for consumer `kc` to finish. -/
private def consRem (cfg : RingConfig) (s : Config RingPC) (kc : Fin cfg.arriveCount) : Nat :=
  match s.pc (cfg.consThread kc) with
  | none => 0
  | some (.ready (.consWait ko)) => 1 + 8 * (cfg.iters - ko)
  | some (.ready (.consGemm ko)) => 5 + 8 * (cfg.iters - 1 - ko)
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consGemm ko => 7 + 8 * (cfg.iters - 1 - ko)
    | .consWait n => 3 + 8 * (cfg.iters - n)
    | _ => 0
  | _ => 0

/-- Strictly decreasing termination measure for `CanCompleteFromEveryPrefix`. -/
private def remainingSteps (cfg : RingConfig) (s : Config RingPC) : Nat :=
  ((List.finRange cfg.arriveCount).map (prodRem cfg s)).sum +
  ((List.finRange cfg.arriveCount).map (consRem cfg s)).sum +
  s.pending.length

private theorem fin_sum_update_lt {n : Nat} {f : Fin n → Nat} {k₀ : Fin n} {v : Nat}
    (hlt : v < f k₀) :
    ((List.finRange n).map (Function.update f k₀ v)).sum < ((List.finRange n).map f).sum := by
  have hmem : k₀ ∈ List.finRange n := List.mem_finRange k₀
  have hnodup : (List.finRange n).Nodup := List.nodup_finRange n
  have go : ∀ l : List (Fin n), l.Nodup → k₀ ∈ l →
      (l.map (Function.update f k₀ v)).sum < (l.map f).sum := by
    intro l hnd hm
    induction l with
    | nil => cases hm
    | cons a t ih =>
      simp only [List.nodup_cons] at hnd
      simp only [List.map_cons, List.sum_cons]
      rcases List.mem_cons.mp hm with rfl | hm'
      · have hrest : t.map (Function.update f k₀ v) = t.map f := by
          apply List.map_congr_left; intro b hb
          rw [Function.update_of_ne (fun e => by subst e; exact hnd.1 hb)]
        rw [Function.update_self, hrest]; omega
      · have hne : a ≠ k₀ := fun e => hnd.1 (e ▸ hm')
        rw [Function.update_of_ne hne]
        have := ih hnd.2 hm'
        omega
  exact go (List.finRange n) hnodup hmem

private theorem fin_sum_update_add_le {n : Nat} {f : Fin n → Nat} {k₀ : Fin n} {v d : Nat}
    (h : v + d ≤ f k₀) :
    ((List.finRange n).map (Function.update f k₀ v)).sum + d ≤ ((List.finRange n).map f).sum := by
  have hmem : k₀ ∈ List.finRange n := List.mem_finRange k₀
  have hnodup : (List.finRange n).Nodup := List.nodup_finRange n
  have go : ∀ l : List (Fin n), l.Nodup → k₀ ∈ l →
      (l.map (Function.update f k₀ v)).sum + d ≤ (l.map f).sum := by
    intro l hnd hm
    induction l with
    | nil => cases hm
    | cons a t ih =>
      simp only [List.nodup_cons] at hnd
      simp only [List.map_cons, List.sum_cons]
      rcases List.mem_cons.mp hm with rfl | hm'
      · have hrest : t.map (Function.update f k₀ v) = t.map f := by
          apply List.map_congr_left; intro b hb
          rw [Function.update_of_ne (fun e => by subst e; exact hnd.1 hb)]
        rw [Function.update_self, hrest]; omega
      · have hne : a ≠ k₀ := fun e => hnd.1 (e ▸ hm')
        rw [Function.update_of_ne hne]
        have := ih hnd.2 hm'
        omega
  exact go (List.finRange n) hnodup hmem

/-- Every step of `ringLaunch cfg r` from a `RingInv` state strictly decreases `remainingSteps`. -/
private theorem remainingSteps_step_lt {cfg : RingConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {s u : Config RingPC} {ch : Choice}
    (inv : RingInv cfg r s) (mv : step (ringLaunch cfg r) s ch u) :
    remainingSteps cfg u < remainingSteps cfg s := by
  cases mv with
  | @segment a pc seg mem atPC _ _ _ _ =>
    set u' : Config RingPC := { s with
      mem := mem, history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)],
      pc := Function.update s.pc a (((ringLaunch cfg r).program a).next pc s.mem).cursor }
    have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
      cases hp : cfg.findProd a with
      | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
      | none =>
        cases hc : cfg.findCons a with
        | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
        | none =>
          have hnone := inv.cursors.1 a hp hc; rw [hnone] at atPC; cases atPC
    rcases hact with ⟨k₀, rfl⟩ | ⟨k₀, rfl⟩
    · have hcur := inv.cursors.2.1 k₀; rw [atPC] at hcur
      have hnx : ((ringLaunch cfg r).program (cfg.prodProg k₀)).next pc s.mem =
          (prodProgram cfg r k₀).next pc s.mem := by simp [ringLaunch, cfg.findProd_prodProg]
      have hdrop : prodRem cfg u' k₀ < prodRem cfg s k₀ := by
        unfold prodRem; dsimp only [u']; rw [Function.update_self, hnx, atPC]
        cases pc with
        | prodWait ko =>
          by_cases hlt : ko < cfg.iters
          · simp only [prodProgram, hlt, ↓reduceIte, Next.cursor]
            by_cases hz : k₀.val = 0 <;> simp [hz] <;> omega
          · simp only [prodProgram, hlt, ↓reduceIte, Next.cursor]; omega
        | prodIssueA ko => rcases hcur with ⟨hz, _⟩; simp [prodProgram, hz, Next.cursor]
        | prodIssueB ko => rcases hcur with ⟨hz, _⟩; simp [prodProgram, hz, Next.cursor]
        | prodArrive ko => simp [prodProgram, Next.cursor]; omega
        | consWait _ => exact absurd hcur id
        | consGemm _ => exact absurd hcur id
      have hpFn : prodRem cfg u' = Function.update (prodRem cfg s) k₀ (prodRem cfg u' k₀) := by
        funext kp; by_cases hk : kp = k₀
        · subst hk; simp [Function.update_self]
        · rw [Function.update_of_ne hk]; unfold prodRem; dsimp only [u']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
      have hcFn : consRem cfg u' = consRem cfg s := by
        funext kc; unfold consRem; dsimp only [u']
        rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      unfold remainingSteps; rw [hpFn, hcFn]
      have hp_eq : u'.pending = s.pending := rfl
      rw [hp_eq]
      have := fin_sum_update_lt hdrop; omega
    · have hcur := inv.cursors.2.2 k₀; rw [atPC] at hcur
      have hnx : ((ringLaunch cfg r).program (cfg.consThread k₀)).next pc s.mem =
          (consProgram cfg r k₀).next pc s.mem := by
        simp [ringLaunch, cfg.findProd_consThread, cfg.findCons_consThread]
      have hdrop : consRem cfg u' k₀ < consRem cfg s k₀ := by
        unfold consRem; dsimp only [u']; rw [Function.update_self, hnx, atPC]
        cases pc with
        | consWait ko =>
          by_cases hlt : ko < cfg.iters <;> simp only [consProgram, hlt, ↓reduceIte, Next.cursor] <;> omega
        | consGemm ko => simp [consProgram, Next.cursor]; omega
        | prodWait _ => exact absurd hcur id
        | prodIssueA _ => exact absurd hcur id
        | prodIssueB _ => exact absurd hcur id
        | prodArrive _ => exact absurd hcur id
      have hpFn : prodRem cfg u' = prodRem cfg s := by
        funext kp; unfold prodRem; dsimp only [u']
        rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hcFn : consRem cfg u' = Function.update (consRem cfg s) k₀ (consRem cfg u' k₀) := by
        funext kc; by_cases hk : kc = k₀
        · subst hk; simp [Function.update_self]
        · rw [Function.update_of_ne hk]; unfold consRem; dsimp only [u']
          rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      unfold remainingSteps; rw [hpFn, hcFn]
      have hp_eq : u'.pending = s.pending := rfl
      rw [hp_eq]
      have := fin_sum_update_lt hdrop; omega
  | @fire a h t k final values atPC _ events =>
    have hact : (∃ kp, a = cfg.prodProg kp) ∨ (∃ kc, a = cfg.consThread kc) := by
      cases hp : cfg.findProd a with
      | some kp => exact Or.inl ⟨kp, cfg.findProd_eq_some_iff.mp hp⟩
      | none =>
        cases hc : cfg.findCons a with
        | some kc => exact Or.inr ⟨kc, cfg.findCons_eq_some_iff.mp hc⟩
        | none =>
          have hnone := inv.cursors.1 a hp hc; rw [hnone] at atPC; cases atPC
    rcases hact with ⟨k₀, rfl⟩ | ⟨k₀, rfl⟩
    · have hcur := inv.cursors.2.1 k₀; rw [atPC] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      obtain ⟨mem, pend, v, hfire, rfl, rfl⟩ := fireGroup_singleton events
      set u' : Config RingPC := {
        toMachine := { mem := mem, history := s.history ++ [.issued (cfg.prodProg k₀) h], pending := pend },
        pc := Function.update s.pc (cfg.prodProg k₀) (some (.ready (k [v]))) }
      have hpend_le : pend.length ≤ s.pending.length + 1 := by
        cases hfire <;> simp
      have hdrop : prodRem cfg u' k₀ + 2 ≤ prodRem cfg s k₀ := by
        unfold prodRem; dsimp only [u']; rw [Function.update_self, atPC]
        rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨hk0, ko, hltko, rfl, rfl⟩ |
          ⟨hk0, ko, hltko, rfl, rfl⟩ | ⟨ko, hltko, rfl, rfl⟩
        · by_cases hz : k₀.val = 0 <;> simp [hz] <;> omega
        · simp; omega
        · simp [hk0]; omega
        · simp; omega
      have hpFn : prodRem cfg u' = Function.update (prodRem cfg s) k₀ (prodRem cfg u' k₀) := by
        funext kp; by_cases hk : kp = k₀
        · subst hk; simp [Function.update_self]
        · rw [Function.update_of_ne hk]; unfold prodRem; dsimp only [u']
          rw [Function.update_of_ne (fun e => hk (cfg.prodProg_injective e))]
      have hcFn : consRem cfg u' = consRem cfg s := by
        funext kc; unfold consRem; dsimp only [u']
        rw [Function.update_of_ne (cfg.prodProg_ne_consThread k₀ kc).symm]
      unfold remainingSteps; rw [hpFn, hcFn]
      have hp_eq : u'.pending = pend := rfl
      rw [hp_eq]
      have := fin_sum_update_add_le hdrop; omega
    · have hcur := inv.cursors.2.2 k₀; rw [atPC] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      obtain ⟨mem, pend, v, hfire, rfl, rfl⟩ := fireGroup_singleton events
      set u' : Config RingPC := {
        toMachine := { mem := mem, history := s.history ++ [.issued (cfg.consThread k₀) h], pending := pend },
        pc := Function.update s.pc (cfg.consThread k₀) (some (.ready (k [v]))) }
      have hpend_eq : pend.length = s.pending.length := by
        rcases hcases with ⟨ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
        · obtain ⟨_, rfl, _⟩ := consFullWait_fire inv hfire; rfl
        · obtain ⟨_, rfl, _⟩ := consEmptyArrive_fire inv hfire; rfl
      have hdrop : consRem cfg u' k₀ < consRem cfg s k₀ := by
        unfold consRem; dsimp only [u']; rw [Function.update_self, atPC]
        rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨ko, hltko, rfl, rfl⟩
        · simp
        · simp
      have hpFn : prodRem cfg u' = prodRem cfg s := by
        funext kp; unfold prodRem; dsimp only [u']
        rw [Function.update_of_ne (cfg.prodProg_ne_consThread kp k₀)]
      have hcFn : consRem cfg u' = Function.update (consRem cfg s) k₀ (consRem cfg u' k₀) := by
        funext kc; by_cases hk : kc = k₀
        · subst hk; simp [Function.update_self]
        · rw [Function.update_of_ne hk]; unfold consRem; dsimp only [u']
          rw [Function.update_of_ne (fun e => hk (cfg.consThread_injective e))]
      unfold remainingSteps; rw [hpFn, hcFn]
      have hp_eq : u'.pending = pend := rfl
      rw [hp_eq]
      have := fin_sum_update_lt hdrop; omega
  | @deliver pre post o _ _ outstanding _ _ _ _ _ _ =>
    unfold remainingSteps; dsimp only
    change ((List.finRange cfg.arriveCount).map (prodRem cfg s)).sum +
      ((List.finRange cfg.arriveCount).map (consRem cfg s)).sum + (pre ++ post).length < _
    rw [outstanding]; simp

/-- Progress theorem: any non-complete `RingInv` configuration admits a legal S4 step! -/
private theorem progress_of_inv {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} (inv : RingInv cfg r s) (hnc : ¬ Complete s) :
    ∃ ch u, step (ringLaunch cfg r) s ch u := by
  -- 1. If any transfer is pending, deliver the head transfer `o`!
  cases hpend : s.pending with
  | cons o rest =>
    have ho_mem : o ∈ s.pending := by rw [hpend]; simp
    obtain ⟨hown, hval, ko, hltko, hAB⟩ := inv.pendShape o ho_mem
    have hno_fence : ∀ prior ∈ ([] ++ rest), ¬ FencedBefore s.toMachine prior o := by
      intro prior _ hfb
      obtain ⟨_, _, ⟨caller, idx, m, _, _, _, _, hev⟩, _⟩ := hfb
      obtain ⟨x, hx, hex⟩ := Option.bind_eq_some_iff.mp hev
      have hsh := inv.histShape x (List.mem_of_getElem? hx)
      rcases hsh with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl | rfl⟩ |
        ⟨_, _, rfl | rfl⟩ | ⟨_, _, _, rfl | rfl⟩ | ⟨_, _, _, rfl | rfl⟩ <;>
        simp [Occurrence.event?, RingConfig.prodEmptyWaitEvent, RingConfig.prodFullArriveEvent,
          RingConfig.consFullWaitEvent, RingConfig.consEmptyArriveEvent] at hex
    have hnpf := no_pendingFault_of_inv inv ho_mem
    have hacc : (Event.complete o.transfer).AccessibleBy (ringLaunch cfg r).symm o.owner := by
      by_contra h; exact hnpf (Or.inl h)
    -- Disjointness of `o`'s accesses from `other ∈ rest`'s destinations (`pendACount ≤ 1`, `pendBCount ≤ 1`)
    have hpend_drop : ∀ p : Outstanding → Bool,
        rest.countP p + (if p o then 1 else 0) = s.pending.countP p := by
      intro p; rw [hpend, List.countP_cons]
    have ho_eq_A : o.transfer = cfg.tmaATransfer ko → o = ⟨cfg.prodLeader, cfg.tmaATransfer ko, o.start, none⟩ := by
      intro ht; cases o; dsimp at hown hval ht; subst hown; subst hval; subst ht; rfl
    have ho_eq_B : o.transfer = cfg.tmaBTransfer ko → o = ⟨cfg.prodLeader, cfg.tmaBTransfer ko, o.start, none⟩ := by
      intro ht; cases o; dsimp at hown hval ht; subst hown; subst hval; subst ht; rfl
    have hfree : ∀ k p m, (k, p, m) ∈ (Event.complete o.transfer).accesses →
        ∀ other ∈ ([] ++ rest), p ∉ other.transfer.dst := by
      intro k p m hmem other hother hdst
      have hother_old : other ∈ s.pending := by rw [hpend]; exact List.mem_cons_of_mem _ hother
      obtain ⟨hown', hval', ko', _, hAB'⟩ := inv.pendShape other hother_old
      have hdst_cases : (p = cfg.aSlot (cfg.slot ko') ∧ other.transfer = cfg.tmaATransfer ko') ∨
          (p = cfg.bSlot (cfg.slot ko') ∧ other.transfer = cfg.tmaBTransfer ko') := by
        rcases hAB' with ⟨ht', _, _, _⟩ | ⟨ht', _, _, _⟩
        · rw [ht'] at hdst; simp only [RingConfig.tmaATransfer, List.mem_singleton] at hdst
          exact Or.inl ⟨hdst, ht'⟩
        · rw [ht'] at hdst; simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hdst
          exact Or.inr ⟨hdst, ht'⟩
      rcases hAB with ⟨ht, _, hissEq, _⟩ | ⟨ht, _, hissEq, _⟩
      · rw [ht] at hmem
        simp [RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hmem
        rcases hmem with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
        · rcases hdst_cases with ⟨hp, ht'⟩ | ⟨hp, _⟩
          · have hsl := cfg.aSlot_injective hp
            have hcnt := hpend_drop (isPendA cfg (cfg.slot ko))
            rw [inv.pendACount (cfg.slot ko), ho_eq_A ht, isPendA_tmaA] at hcnt
            simp only [decide_true, ↓reduceIte] at hcnt
            have hpos : 0 < rest.countP (isPendA cfg (cfg.slot ko)) := by
              rw [List.countP_pos_iff]; refine ⟨other, hother, ?_⟩
              have ho' : other = ⟨cfg.prodLeader, cfg.tmaATransfer ko', other.start, none⟩ := by
                cases other; dsimp at hown' hval' ht'; subst hown'; subst hval'; subst ht'; rfl
              rw [ho', isPendA_tmaA, hsl.symm]; simp
            omega
          · exact cfg.aSlot_ne_bSlot _ _ hp
        · rcases hdst_cases with ⟨hp, _⟩ | ⟨hp, _⟩
          · exact cfg.srcA_ne_aSlot _ _ hp
          · exact cfg.srcA_ne_bSlot _ _ hp
        · rcases hdst_cases with ⟨hp, _⟩ | ⟨hp, _⟩
          · exact cfg.aSlot_ne_fullBar _ _ hp.symm
          · exact cfg.bSlot_ne_fullBar _ _ hp.symm
      · rw [ht] at hmem
        simp [RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hmem
        rcases hmem with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
        · rcases hdst_cases with ⟨hp, _⟩ | ⟨hp, ht'⟩
          · exact cfg.aSlot_ne_bSlot _ _ hp.symm
          · have hsl := cfg.bSlot_injective hp
            have hcnt := hpend_drop (isPendB cfg (cfg.slot ko))
            rw [inv.pendBCount (cfg.slot ko), ho_eq_B ht, isPendB_tmaB] at hcnt
            simp only [decide_true, ↓reduceIte] at hcnt
            have hpos : 0 < rest.countP (isPendB cfg (cfg.slot ko)) := by
              rw [List.countP_pos_iff]; refine ⟨other, hother, ?_⟩
              have ho' : other = ⟨cfg.prodLeader, cfg.tmaBTransfer ko', other.start, none⟩ := by
                cases other; dsimp at hown' hval' ht'; subst hown'; subst hval'; subst ht'; rfl
              rw [ho', isPendB_tmaB, hsl.symm]; simp
            omega
        · rcases hdst_cases with ⟨hp, _⟩ | ⟨hp, _⟩
          · exact cfg.srcB_ne_aSlot _ _ hp
          · exact cfg.srcB_ne_bSlot _ _ hp
        · rcases hdst_cases with ⟨hp, _⟩ | ⟨hp, _⟩
          · exact cfg.aSlot_ne_fullBar _ _ hp.symm
          · exact cfg.bSlot_ne_fullBar _ _ hp.symm
    rcases hAB with ⟨ht, _, _, _⟩ | ⟨ht, _, _, _⟩
    · have hcomp : o.transfer.completion = some ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩ := by
        rw [ht]; rfl
      have hcnt : ∀ (_ : SignalOp.add = .add), s.count? (ringLaunch cfg r).initialCount (.word (cfg.fullBar (cfg.slot ko))) =
          some (valFull cfg s (cfg.slot ko)) := fun _ => by simp [Machine.count?, inv.fullWords]
      have hdisj : ∀ p, Counter.word (cfg.fullBar (cfg.slot ko)) = .word p → p ∉ o.transfer.dst := by
        intro p hp hmem; injection hp with heq; subst heq
        rw [ht] at hmem; simp only [RingConfig.tmaATransfer, List.mem_singleton] at hmem
        exact cfg.aSlot_ne_fullBar _ _ hmem.symm
      exact ⟨.delivery o.start, _, step.deliver (pre := []) (post := rest) (by simp [hpend]) hcomp hcnt
        hno_fence hdisj hacc hfree⟩
    · have hcomp : o.transfer.completion = some ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩ := by
        rw [ht]; rfl
      have hcnt : ∀ (_ : SignalOp.add = .add), s.count? (ringLaunch cfg r).initialCount (.word (cfg.fullBar (cfg.slot ko))) =
          some (valFull cfg s (cfg.slot ko)) := fun _ => by simp [Machine.count?, inv.fullWords]
      have hdisj : ∀ p, Counter.word (cfg.fullBar (cfg.slot ko)) = .word p → p ∉ o.transfer.dst := by
        intro p hp hmem; injection hp with heq; subst heq
        rw [ht] at hmem; simp only [RingConfig.tmaBTransfer, List.mem_singleton] at hmem
        exact cfg.bSlot_ne_fullBar _ _ hmem.symm
      exact ⟨.delivery o.start, _, step.deliver (pre := []) (post := rest) (by simp [hpend]) hcomp hcnt
        hno_fence hdisj hacc hfree⟩
  | nil =>
    -- 2. `s.pending = []`. Check if any agent already has an enabled step; otherwise derive contradiction from minimal iteration!
    by_contra hnostep
    push Not at hnostep
    -- Every active agent must be waiting on `prodEmptyWait` or `consFullWait` (since ready & non-wait always step)
    have hprod_wait : ∀ kp, s.pc (cfg.prodProg kp) = none ∨
        ∃ ko < cfg.iters, s.pc (cfg.prodProg kp) = some (.waiting (cfg.prodEmptyWaitEmission r kp ko) []
          (fun _ => if kp.val = 0 then .prodIssueA ko else .prodArrive ko)) ∧
          valEmpty cfg s (cfg.slot ko) < (ko / cfg.stages) * cfg.emptyWeight := by
      intro kp
      cases hpc : s.pc (cfg.prodProg kp) with
      | none => exact Or.inl rfl
      | some cur =>
        cases cur with
        | ready pc =>
          obtain ⟨u, hst⟩ := ready_has_step inv hpc
          exact absurd hst (hnostep _ u)
        | waiting h t k =>
          have hcur := inv.cursors.2.1 kp; rw [hpc] at hcur
          obtain ⟨rfl, hcases⟩ := hcur
          rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨hk0, ko, _, rfl, rfl⟩ |
            ⟨hk0, ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
          · rcases waiting_fire_or_blocked inv hpc with ⟨u, hst⟩ | ⟨_, pre, x, post, mid, vs, hsplit, hfg, _, _, hblk⟩
            · exact absurd hst (hnostep _ u)
            · cases pre with
              | cons _ _ => simp at hsplit
              | nil =>
                cases hsplit; cases hfg
                rcases hblk with hpf | ⟨c, cmp, n, m, actual, _, hev, hcnt, hnot⟩
                · simp [PendingFence, RingConfig.prodEmptyWaitEmission_event, RingConfig.prodEmptyWaitEvent] at hpf
                · rw [cfg.prodEmptyWaitEmission_event] at hev
                  simp [RingConfig.prodEmptyWaitEvent] at hev
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                  simp only [Machine.count?, inv.emptyWords, Option.some.injEq] at hcnt; subst hcnt
                  exact Or.inr ⟨ko, hltko, rfl, by simp [Cmp.holds] at hnot; omega⟩
          · -- TMA A always steps
            rcases waiting_fire_or_blocked inv hpc with ⟨u, hst⟩ | ⟨_, pre, x, post, mid, vs, hsplit, hfg, _, _, hblk⟩
            · exact absurd hst (hnostep _ u)
            · cases pre with
              | cons _ _ => simp at hsplit
              | nil =>
                cases hsplit; cases hfg
                rcases hblk with hpf | ⟨_, _, _, _, _, _, hev, _, _⟩
                · simp [PendingFence, RingConfig.prodTmaAEmission_event] at hpf
                · rw [cfg.prodTmaAEmission_event] at hev; cases hev
          · -- TMA B always steps
            rcases waiting_fire_or_blocked inv hpc with ⟨u, hst⟩ | ⟨_, pre, x, post, mid, vs, hsplit, hfg, _, _, hblk⟩
            · exact absurd hst (hnostep _ u)
            · cases pre with
              | cons _ _ => simp at hsplit
              | nil =>
                cases hsplit; cases hfg
                rcases hblk with hpf | ⟨_, _, _, _, _, _, hev, _, _⟩
                · simp [PendingFence, RingConfig.prodTmaBEmission_event] at hpf
                · rw [cfg.prodTmaBEmission_event] at hev; cases hev
          · -- prodFullArrive always steps
            rcases waiting_fire_or_blocked inv hpc with ⟨u, hst⟩ | ⟨_, pre, x, post, mid, vs, hsplit, hfg, _, _, hblk⟩
            · exact absurd hst (hnostep _ u)
            · cases pre with
              | cons _ _ => simp at hsplit
              | nil =>
                cases hsplit; cases hfg
                rcases hblk with hpf | ⟨_, _, _, _, _, _, hev, _, _⟩
                · simp [PendingFence, RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent] at hpf
                · rw [cfg.prodFullArriveEmission_event] at hev; simp [RingConfig.prodFullArriveEvent] at hev
    have hcons_wait : ∀ kc, s.pc (cfg.consThread kc) = none ∨
        ∃ ko < cfg.iters, s.pc (cfg.consThread kc) = some (.waiting (cfg.consFullWaitEmission r kc ko) []
          (fun _ => .consGemm ko)) ∧
          valFull cfg s (cfg.slot ko) < (ko / cfg.stages + 1) * cfg.fullWeight := by
      intro kc
      cases hpc : s.pc (cfg.consThread kc) with
      | none => exact Or.inl rfl
      | some cur =>
        cases cur with
        | ready pc =>
          obtain ⟨u, hst⟩ := ready_has_step inv hpc
          exact absurd hst (hnostep _ u)
        | waiting h t k =>
          have hcur := inv.cursors.2.2 kc; rw [hpc] at hcur
          obtain ⟨rfl, hcases⟩ := hcur
          rcases hcases with ⟨ko, hltko, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
          · rcases waiting_fire_or_blocked inv hpc with ⟨u, hst⟩ | ⟨_, pre, x, post, mid, vs, hsplit, hfg, _, _, hblk⟩
            · exact absurd hst (hnostep _ u)
            · cases pre with
              | cons _ _ => simp at hsplit
              | nil =>
                cases hsplit; cases hfg
                rcases hblk with hpf | ⟨c, cmp, n, m, actual, _, hev, hcnt, hnot⟩
                · simp [PendingFence, RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent] at hpf
                · rw [cfg.consFullWaitEmission_event] at hev
                  simp [RingConfig.consFullWaitEvent] at hev
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                  simp only [Machine.count?, inv.fullWords, Option.some.injEq] at hcnt; subst hcnt
                  exact Or.inr ⟨ko, hltko, rfl, by simp [Cmp.holds] at hnot; omega⟩
          · rcases waiting_fire_or_blocked inv hpc with ⟨u, hst⟩ | ⟨_, pre, x, post, mid, vs, hsplit, hfg, _, _, hblk⟩
            · exact absurd hst (hnostep _ u)
            · cases pre with
              | cons _ _ => simp at hsplit
              | nil =>
                cases hsplit; cases hfg
                rcases hblk with hpf | ⟨_, _, _, _, _, _, hev, _, _⟩
                · simp [PendingFence, RingConfig.consEmptyArriveEmission_event, RingConfig.consEmptyArriveEvent] at hpf
                · rw [cfg.consEmptyArriveEmission_event] at hev; simp [RingConfig.consEmptyArriveEvent] at hev
    -- Compare minimum producer iteration `mP` and minimum consumer iteration `mC`
    set mP := finMin cfg.arriveCount_pos (pIter cfg s)
    set mC := finMin cfg.arriveCount_pos (cIter cfg s)
    obtain ⟨kp₀, hkp₀⟩ := finMin_attained cfg.arriveCount_pos (pIter cfg s)
    obtain ⟨kc₀, hkc₀⟩ := finMin_attained cfg.arriveCount_pos (cIter cfg s)
    have hlt_min : min mP mC < cfg.iters := by
      by_contra hge
      apply hnc
      refine ⟨fun a => ?_, by simp [hpend]⟩
      cases hp : cfg.findProd a with
      | some kp =>
        obtain rfl := cfg.findProd_eq_some_iff.mp hp
        rcases hprod_wait kp with hnone | ⟨ko, hltko, hpc, _⟩
        · exact hnone
        · have h1 := finMin_le cfg.arriveCount_pos (pIter cfg s) kp
          have hpi : pIter cfg s kp = ko := by unfold pIter; rw [hpc]; by_cases hz : kp.val = 0 <;> simp [hz]
          omega
      | none =>
        cases hc : cfg.findCons a with
        | some kc =>
          obtain rfl := cfg.findCons_eq_some_iff.mp hc
          rcases hcons_wait kc with hnone | ⟨ko, hltko, hpc, _⟩
          · exact hnone
          · have h1 := finMin_le cfg.arriveCount_pos (cIter cfg s) kc
            have hci : cIter cfg s kc = ko := by unfold cIter; rw [hpc]
            omega
        | none => exact inv.cursors.1 a hp hc
    by_cases hcmp : mP ≤ mC
    · -- `kp₀` is at `mP < iters` waiting on `emptyBar`, but EVERY consumer has `cIter ≥ mC ≥ mP`!
      rcases hprod_wait kp₀ with hnone | ⟨ko, hltko, hpc, hlt_val⟩
      · have : pIter cfg s kp₀ = cfg.iters := by unfold pIter; rw [hnone]
        omega
      · have hko : ko = mP := by
          have : pIter cfg s kp₀ = ko := by unfold pIter; rw [hpc]; by_cases hz : kp₀.val = 0 <;> simp [hz]
          omega
        rw [hko] at hlt_val
        have hcGe : ∀ kc, mP / cfg.stages ≤ cArr cfg s kc (cfg.slot mP) := fun kc => by
          have h1 := finMin_le cfg.arriveCount_pos (cIter cfg s) kc
          unfold cArr
          have h2 := uses_monotone_le cfg.stages_pos (by omega : mP ≤ cIter cfg s kc) (cfg.slot mP)
          rw [uses_eq_div_of_slot] at h2; exact h2
        have hsum := fin_sum_ge (f := fun kc => cArr cfg s kc (cfg.slot mP)) (m := mP / cfg.stages) hcGe
        unfold valEmpty RingConfig.emptyWeight at hlt_val
        rw [Nat.mul_comm] at hsum; omega
    · -- `kc₀` is at `mC < iters` waiting on `fullBar`, but EVERY producer has `pIter ≥ mP ≥ mC + 1` and `s.pending = []`!
      rcases hcons_wait kc₀ with hnone | ⟨ko, hltko, hpc, hlt_val⟩
      · have : cIter cfg s kc₀ = cfg.iters := by unfold cIter; rw [hnone]
        omega
      · have hko : ko = mC := by
          have : cIter cfg s kc₀ = ko := by unfold cIter; rw [hpc]
          omega
        rw [hko] at hlt_val
        have hpGe : ∀ kp, mC / cfg.stages + 1 ≤ pArr cfg s kp (cfg.slot mC) := fun kp => by
          have h1 := finMin_le cfg.arriveCount_pos (pIter cfg s) kp
          unfold pArr
          have h2 := uses_monotone_le cfg.stages_pos (by omega : mC + 1 ≤ pIter cfg s kp) (cfg.slot mC)
          rw [uses_succ_eq, if_pos rfl, uses_eq_div_of_slot] at h2; exact h2
        have hdelA_ge : mC / cfg.stages + 1 ≤ tmaADeliv cfg s (cfg.slot mC) := by
          have h1 := inv.pendACount (cfg.slot mC); rw [hpend] at h1; simp at h1
          have h2 := (tmaAIssued_le_pWait inv.cursors (cfg.slot mC)).1
          have h3 := hpGe cfg.leaderIdx; omega
        have hdelB_ge : mC / cfg.stages + 1 ≤ tmaBDeliv cfg s (cfg.slot mC) := by
          have h1 := inv.pendBCount (cfg.slot mC); rw [hpend] at h1; simp at h1
          have h2 := (tmaBIssued_le_tmaAIssued inv.cursors (cfg.slot mC)).1
          have h3 := hpGe cfg.leaderIdx; omega
        have hsum := fin_sum_ge (f := fun kp => pArr cfg s kp (cfg.slot mC)) (m := mC / cfg.stages + 1) hpGe
        have hA := Nat.mul_le_mul_right cfg.bytesA hdelA_ge
        have hB := Nat.mul_le_mul_right cfg.bytesB hdelB_ge
        unfold valFull RingConfig.fullWeight at hlt_val
        have := Nat.mul_comm cfg.arriveCount (mC / cfg.stages + 1)
        have := Nat.mul_add (mC / cfg.stages + 1) (cfg.arriveCount + cfg.bytesA) cfg.bytesB
        have := Nat.mul_add (mC / cfg.stages + 1) cfg.arriveCount cfg.bytesA
        omega

/-- Strong induction on `remainingSteps` builds a completing continuation from any `RingInv` state. -/
theorem canComplete_of_inv {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading} :
    ∀ n (s : Config RingPC), RingInv cfg r s → remainingSteps cfg s ≤ n →
      ∃ rest g, Run (ringLaunch cfg r) s rest g ∧ Complete g := by
  intro n
  induction n with
  | zero =>
    intro s inv hle
    by_cases hc : Complete s
    · exact ⟨[], s, .nil s, hc⟩
    · exfalso
      obtain ⟨ch, u, mv⟩ := progress_of_inv inv hc
      have hlt := remainingSteps_step_lt inv mv
      omega
  | succ m ih =>
    intro s inv hle
    by_cases hc : Complete s
    · exact ⟨[], s, .nil s, hc⟩
    · obtain ⟨ch, u, mv⟩ := progress_of_inv inv hc
      have hlt := remainingSteps_step_lt inv mv
      obtain ⟨rest, g, run, hcomp⟩ := ih u (inv.step mv) (by omega)
      exact ⟨ch :: rest, g, .cons mv run, hcomp⟩

end RingLaunchProof

/-- **Headline (`#1298`):** Deadlock freedom (`CanCompleteFromEveryPrefix`) for `ringLaunch cfg r`
at arbitrary `stages > 0`, `iters`, `arriveCount > 0`, `bytesA > 0`, and `bytesB > 0`. -/
theorem ringLaunch_canCompleteFromEveryPrefix (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init) :
    CanCompleteFromEveryPrefix (ringLaunch cfg r) init := by
  intro sched f run
  have inv := RingLaunchProof.RingInv.run hinit run
  exact RingLaunchProof.canComplete_of_inv (RingLaunchProof.remainingSteps cfg f) f inv (Nat.le_refl _)

/-- **Headline (`#1298`):** `Completes` for `ringLaunch cfg r` at arbitrary `stages > 0`,
`iters`, `arriveCount > 0`, `bytesA > 0`, and `bytesB > 0`. -/
theorem ringLaunch_completes (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    {init : DistState} (hinit : ValidInit cfg init) :
    Completes (ringLaunch cfg r) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    ringLaunch_canCompleteFromEveryPrefix cfg r hinit [] ((ringLaunch cfg r).initial init) (.nil _)
  exact ⟨sched, final, run, hcomp, ringLaunch_drf cfg r hinit sched final run⟩

/-! ## 11. Per-Kernel Negative Controls (S2 and S4) -/

/-- **Negative Control 1 (S2, wrong/off-by-one parity):** Flipping the consumer's parity
operand on `opConsumerFullWait` (`((ko / stages) % 2) ^^^ 1` for `phases = ko / stages + 1`)
is rejected by signed `TileLangSync.underReading r` (`= none`). -/
theorem wrongParity_underReading_none (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (kc : Fin cfg.arriveCount) (ko : Nat) :
    TileLangSync.underReading r opConsumerFullWait
      { cfg.consFullWaitArgs kc ko with parity := ((ko / cfg.stages) % 2) ^^^ 1 } = none := by
  have hne : ((ko / cfg.stages) % 2) ^^^ 1 ≠ (ko / cfg.stages + 1 + 1) % 2 := by
    have hx := MbarrierRing.xor_one_mod_two (ko / cfg.stages % 2)
    have hlt : ((ko / cfg.stages) % 2) ^^^ 1 < 2 := by
      rcases Nat.mod_two_eq_zero_or_one (ko / cfg.stages) with h | h <;> rw [h] <;> decide
    omega
  simp [TileLangSync.underReading, opConsumerFullWait, RingConfig.consFullWaitArgs,
    RingConfig.consThread, hne]

/-- **Negative Control 1 paired with protocol model:** Wrong parity fails both at the signed
S2 boundary (`TileLangSync.underReading r = none`) and in the abstract protocol model
(`MbarrierRing.offByOne_rejected`). -/
theorem wrongParity_rejected_both_levels (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (kc : Fin cfg.arriveCount) (hiters : 0 < cfg.iters) :
    TileLangSync.underReading r opConsumerFullWait
      { cfg.consFullWaitArgs kc 0 with parity := ((0 / cfg.stages) % 2) ^^^ 1 } = none ∧
    ∃ s, (MbarrierRing.offByOne cfg.stages cfg.stages_pos cfg.iters .lowBit).Reachable s ∧
      ¬ (MbarrierRing.offByOne cfg.stages cfg.stages_pos cfg.iters .lowBit).NoPrematureRead s :=
  ⟨wrongParity_underReading_none cfg r kc 0,
    MbarrierRing.offByOne_rejected cfg.stages cfg.stages_pos cfg.iters hiters .lowBit⟩

/-- **Negative Control 2 (S2, upstream `% num_stages` for `stages ≥ 3`, owner decision Q1 (b)):**
At `ko = 2 * cfg.stages`, the upstream parity expression `(ko / stages) % stages` evaluates to
`2`, which is refused (`= none`) by signed `TileLangSync.underReading r` under A19. -/
theorem upstream_stages_ge3_underReading_none (cfg : RingConfig)
    (hge3 : 3 ≤ cfg.stages) (r : Assumption.tilelang_barrier_phase_reading)
    (kc : Fin cfg.arriveCount) :
    TileLangSync.underReading r opConsumerFullWait
      { cfg.consFullWaitArgs kc (2 * cfg.stages) with
        parity := ((2 * cfg.stages) / cfg.stages) % cfg.stages } = none := by
  have hdiv : (2 * cfg.stages) / cfg.stages = 2 := Nat.mul_div_left 2 cfg.stages_pos
  have hmod : 2 % cfg.stages = 2 := Nat.mod_eq_of_lt (by omega)
  simp [TileLangSync.underReading, opConsumerFullWait, RingConfig.consFullWaitArgs,
    RingConfig.consThread, hdiv, hmod]

/-- Concrete specialization of Negative Control 2 for `stages = 3, ko = 6` (`(6 / 3) % 3 = 2`). -/
theorem upstream_stages3_ko6_underReading_none (cfg : RingConfig)
    (hst : cfg.stages = 3) (r : Assumption.tilelang_barrier_phase_reading)
    (kc : Fin cfg.arriveCount) :
    TileLangSync.underReading r opConsumerFullWait
      { cfg.consFullWaitArgs kc 6 with parity := (6 / 3) % 3 } = none := by
  have h := upstream_stages_ge3_underReading_none cfg (by omega) r kc
  have h6 : 2 * cfg.stages = 6 := by omega
  simpa only [h6, hst] using h

/-! ### Negative Control 3 (S4): Missing empty-barrier wait causes a concrete `DataRace` -/

/-- Producer program identical to `prodProgram` except the empty-barrier wait at `prodWait ko`
is omitted: the producer jumps directly to TMA initiation (`prodIssueA` / `prodTmaA`) or
`prodFullArrive`. -/
def noEmptyWaitProdProgram (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin cfg.arriveCount) : AgentProgram RingPC where
  segment _ := emptySegment (cfg.prodProg k)
  next pc _ :=
    match pc with
    | .prodWait ko =>
      if ko < cfg.iters then
        if k.val = 0 then
          .emitGroup (cfg.prodTmaAEmission r ko) [] (fun _ => .prodIssueB ko)
        else
          .emitGroup (cfg.prodFullArriveEmission r k ko) [] (fun _ => .prodWait (ko + 1))
      else .finish
    | .prodIssueA ko =>
      if k.val = 0 then .emitGroup (cfg.prodTmaAEmission r ko) [] (fun _ => .prodIssueB ko)
      else .finish
    | .prodIssueB ko =>
      if k.val = 0 then .emitGroup (cfg.prodTmaBEmission r ko) [] (fun _ => .prodArrive ko)
      else .finish
    | .prodArrive ko =>
      .emitGroup (cfg.prodFullArriveEmission r k ko) [] (fun _ => .prodWait (ko + 1))
    | _ => .finish

/-- S4 `Launch` identical to `ringLaunch cfg r` except the producer drops its `emptyBar` wait. -/
def noEmptyWaitLaunch (cfg : RingConfig) (r : Assumption.tilelang_barrier_phase_reading) :
    Launch RingPC where
  cells := cfg.cells
  symm _ := Bool.false
  gridRank _ := cfg.cta.pid.length
  reach := .ownRank
  abstractInitial _ := 0
  roster _ := none
  start a :=
    match cfg.findProd a with
    | some _ => some (.prodWait 0)
    | none =>
      match cfg.findCons a with
      | some _ => some (.consWait 0)
      | none => none
  program a :=
    match cfg.findProd a with
    | some k => noEmptyWaitProdProgram cfg r k
    | none =>
      match cfg.findCons a with
      | some k => consProgram cfg r k
      | none =>
        { segment := fun _ => emptySegment a
          next := fun _ _ => .finish }

namespace NoEmptyWaitProof

private theorem emission_eq_mk (e : Emission) {a : Agent} {ev : Event} {d : AccessValue}
    (ha : e.actor = a) (hev : e.event = ev) (hd : e.data = d) : e = ⟨a, ev, d⟩ := by
  cases e; subst ha; subst hev; subst hd; rfl

private theorem accessibleAt_neg {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {a : Agent} {p : Addr} (hacc : Accessible a p.space) (hns : ∀ rk, p.space = .global rk → rk = a.rankOf) :
    AccessibleAt (noEmptyWaitLaunch cfg r).symm a p := by
  refine ⟨hacc, ?_⟩
  cases hsp : p.space with
  | global rk => exact Or.inl (hns rk hsp)
  | _ => trivial

/-- Helper: when an occurrence's `event? = none` and no later history entry shares its `program?`,
no `DirectHB` (and hence no `HB`) edge can leave that position. -/
private theorem not_hb_of_segment_no_later_po {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {a : Agent} {rs ws : Set Addr}
    (hi : h[i]? = some (.segment a rs ws))
    (hnopo : ∀ k y, i < k → h[k]? = some y → y.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hhb
  have hdir : ∃ m, DirectHB l h p i m := by
    induction hhb with
    | single e => exact ⟨_, e⟩
    | tail _ _ ih => exact ih
  obtain ⟨m, x, y, hx, hy, hlt, hcases⟩ := hdir
  rw [hi, Option.some.injEq] at hx; subst hx
  rcases hcases with ⟨a', hpa, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ |
      hcnt | hbar | hquiet
  · simp only [Occurrence.program?, Option.some.injEq] at hpa; subst hpa
    exact hnopo m y hlt hy hpy
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
    rw [hi] at hev; simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
    rw [hi] at hev; simp [Occurrence.event?] at hev
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hi] at hdel; cases hdel
  · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hi] at hdel; cases hdel

/-- Helper: executing one full producer iteration `ko` (TMA A initiate + deliver, TMA B initiate +
deliver, fullArrive) in `noEmptyWaitLaunch` with `pending = []` and empty-wait omitted. -/
private theorem run_prod_iter {cfg : RingConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config RingPC} {ko oldFull : Nat}
    (hko : ko < cfg.iters)
    (hpc : s.pc cfg.prodLeader = some (.ready (.prodWait ko)))
    (hpend : s.pending = [])
    (hnoinf : ∀ p, ¬ InFlight s.trace p)
    (hfull : (s.mem.cell (cfg.fullBar (cfg.slot ko))).readAs .nat = some oldFull)
    (hno_fence : ∀ (idx : Nat) (x : Occurrence), s.history[idx]? = some x →
      ∀ (a : Agent) (m : MemOrder), x.event? ≠ some (a, .fence (.shmem m))) :
    ∃ (cs : Schedule) (u : Config RingPC),
      Run (noEmptyWaitLaunch cfg r) s cs u ∧
      u.pc = Function.update s.pc cfg.prodLeader (some (.ready (.prodWait (ko + 1)))) ∧
      u.pending = [] ∧
      (∀ p, ¬ InFlight u.trace p) ∧
      (u.mem.cell (cfg.fullBar (cfg.slot ko))).readAs .nat = some (oldFull + cfg.bytesA + cfg.bytesB + 1) ∧
      (∀ sl, sl ≠ cfg.slot ko → u.mem.cell (cfg.fullBar sl) = s.mem.cell (cfg.fullBar sl)) ∧
      (∃ tail : List Occurrence, u.history = s.history ++ tail ∧
        ∀ x ∈ tail, x.program? = some cfg.prodLeader ∨ x.program? = none) ∧
      (∀ (idx : Nat) (x : Occurrence), u.history[idx]? = some x →
        ∀ (a : Agent) (m : MemOrder), x.event? ≠ some (a, .fence (.shmem m))) := by
  set L := noEmptyWaitLaunch cfg r
  have hprod_prog : L.program cfg.prodLeader = noEmptyWaitProdProgram cfg r cfg.leaderIdx := by
    rw [← cfg.prodProg_leader]
    simp only [L, noEmptyWaitLaunch, cfg.findProd_prodProg]
  have hwinL : ∀ x : Emission, x.actor = cfg.prodLeader → x.actor.within cfg.prodLeader := fun x h => by
    rw [h]; exact cfg.prodLeader_within_prodLeader
  have hwinT : ∀ x : Emission, x.actor = cfg.prodThread cfg.leaderIdx → x.actor.within cfg.prodLeader := fun x h => by
    rw [h, ← cfg.prodProg_leader]; exact cfg.prodThread_within_prodProg cfg.leaderIdx
  -- Step 1: segment at `prodWait ko` -> waiting `tmaA ko`
  have st1 : step L s (.agent cfg.prodLeader)
      { s with
        history := s.history ++ [.segment cfg.prodLeader ∅ ∅]
        pc := Function.update s.pc cfg.prodLeader
          (some (.waiting (cfg.prodTmaAEmission r ko) [] (fun _ => .prodIssueB ko))) } := by
    have hnx : (L.program cfg.prodLeader).next (.prodWait ko) s.mem =
        .emitGroup (cfg.prodTmaAEmission r ko) [] (fun _ => .prodIssueB ko) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, hko, RingConfig.leaderIdx]
    have hseg : emptySegment cfg.prodLeader = (L.program cfg.prodLeader).segment (.prodWait ko) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, cfg.prodProg_leader]
    have hstep := step.segment (l := L) (s := s) (seg := emptySegment cfg.prodLeader) hpc hseg rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [hnx, Next.cursor] using hstep
  set s1 : Config RingPC := { s with
    history := s.history ++ [.segment cfg.prodLeader ∅ ∅]
    pc := Function.update s.pc cfg.prodLeader
      (some (.waiting (cfg.prodTmaAEmission r ko) [] (fun _ => .prodIssueB ko))) }
  -- Step 2: fire `tmaA ko` -> ready `prodIssueB ko`, pending = [oA]
  set oA : Outstanding := ⟨cfg.prodLeader, cfg.tmaATransfer ko, s1.history.length, none⟩
  have st2 : step L s1 (.agent cfg.prodLeader)
      { mem := s.mem
        history := s1.history ++ [.issued cfg.prodLeader (cfg.prodTmaAEmission r ko)]
        pending := [oA]
        pc := Function.update s1.pc cfg.prodLeader (some (.ready (.prodIssueB ko))) } := by
    have hacc : (cfg.prodTmaAEmission r ko).event.AccessibleBy L.symm (cfg.prodTmaAEmission r ko).actor := by
      intro _ _ _ hm; simp [RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hm
    have hfr : ∀ k p m, (k, p, m) ∈ (cfg.prodTmaAEmission r ko).event.accesses → ¬ InFlight s1.trace p := by
      intro _ _ _ hm; simp [RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hm
    have hord : ¬ PendingFence s1.toMachine (cfg.prodTmaAEmission r ko) := by
      intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
        (rw [cfg.prodTmaAEmission_event] at hev; cases hev)
    have hf : Fire L s1.toMachine (cfg.prodTmaAEmission r ko) s.mem [oA] none := by
      rw [emission_eq_mk (cfg.prodTmaAEmission r ko) rfl (cfg.prodTmaAEmission_event r ko) rfl]
      simpa [s1, hpend, oA] using Fire.initiate (l := L) (s := s1.toMachine) cfg.prodLeader (cfg.tmaATransfer ko) rfl
    exact step.fire (l := L) (s := s1) (a := cfg.prodLeader) (k := fun _ => .prodIssueB ko)
      (by simp [s1]) (fun x hx => by simp at hx; subst hx; exact hwinL _ rfl)
      (.cons hacc hfr hord hf (.nil _))
  set s2 : Config RingPC := {
    mem := s.mem
    history := s1.history ++ [.issued cfg.prodLeader (cfg.prodTmaAEmission r ko)]
    pending := [oA]
    pc := Function.update s1.pc cfg.prodLeader (some (.ready (.prodIssueB ko))) }
  -- Step 3: deliver `oA` -> pending = [], fullBar += bytesA
  have hcompA : oA.transfer.completion =
      some ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩ := rfl
  have hcntA : ∀ (_ : SignalOp.add = .add),
      s2.count? L.initialCount (.word (cfg.fullBar (cfg.slot ko))) = some oldFull := fun _ => by
    simp [s2, Machine.count?, hfull]
  have haccA : (Event.complete oA.transfer).AccessibleBy L.symm oA.owner := by
    intro k p m hm
    dsimp only [oA]
    simp [oA, RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hm
    rcases hm with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · exact accessibleAt_neg (by simp [RingConfig.aSlot, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.aSlot])
    · exact accessibleAt_neg (by simp [RingConfig.srcA, Accessible])
        (fun rk hrk => by simp [RingConfig.srcA, RingConfig.prodLeader, Agent.rankOf] at hrk ⊢; exact hrk.symm)
    · exact accessibleAt_neg (by simp [RingConfig.fullBar, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.fullBar])
  have hdisjA : ∀ p, Counter.word (cfg.fullBar (cfg.slot ko)) = .word p → p ∉ oA.transfer.dst := by
    intro p hp hm; injection hp with heq; subst heq
    simp [oA, RingConfig.tmaATransfer] at hm; exact cfg.aSlot_ne_fullBar _ _ hm.symm
  have st3 := step.deliver (l := L) (s := s2) (pre := []) (post := []) (o := oA)
    (b := ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩) (old := oldFull)
    rfl hcompA hcntA (fun _ h => by cases h) hdisjA haccA (fun _ _ _ _ _ h => by cases h)
  set s3 : Config RingPC := { s2 with
    mem :=
      let data := oA.values.getD (oA.transfer.src.map s2.mem.cell)
      let copied := (oA.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s2.mem
      cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (oldFull + cfg.bytesA))
    pending := []
    history := s2.history ++ [.delivered oA.owner oA.transfer oA.start] }
  have hfull3 : s3.mem.cell (cfg.fullBar (cfg.slot ko)) = .of .nat (oldFull + cfg.bytesA) := by
    have := RingLaunchProof.deliver_tmaA_cell_fullBar (cfg := cfg) s2.toMachine ko oA.start oldFull (cfg.slot ko)
    simpa [s3, oA] using this
  have hfull3_other : ∀ sl, sl ≠ cfg.slot ko → s3.mem.cell (cfg.fullBar sl) = s.mem.cell (cfg.fullBar sl) := by
    intro sl hsl
    have := RingLaunchProof.deliver_tmaA_cell_fullBar (cfg := cfg) s2.toMachine ko oA.start oldFull sl
    simpa [s3, s2, oA, hsl] using this
  -- Step 4: segment at `prodIssueB ko` -> waiting `tmaB ko`
  have st4 : step L s3 (.agent cfg.prodLeader)
      { s3 with
        history := s3.history ++ [.segment cfg.prodLeader ∅ ∅]
        pc := Function.update s3.pc cfg.prodLeader
          (some (.waiting (cfg.prodTmaBEmission r ko) [] (fun _ => .prodArrive ko))) } := by
    have hnx : (L.program cfg.prodLeader).next (.prodIssueB ko) s3.mem =
        .emitGroup (cfg.prodTmaBEmission r ko) [] (fun _ => .prodArrive ko) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, RingConfig.leaderIdx]
    have hseg : emptySegment cfg.prodLeader = (L.program cfg.prodLeader).segment (.prodIssueB ko) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, cfg.prodProg_leader]
    have hpc3 : s3.pc cfg.prodLeader = some (.ready (.prodIssueB ko)) := by simp [s3, s2]
    have hstep := step.segment (l := L) (s := s3) (seg := emptySegment cfg.prodLeader) hpc3 hseg rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [hnx, Next.cursor] using hstep
  set s4 : Config RingPC := { s3 with
    history := s3.history ++ [.segment cfg.prodLeader ∅ ∅]
    pc := Function.update s3.pc cfg.prodLeader
      (some (.waiting (cfg.prodTmaBEmission r ko) [] (fun _ => .prodArrive ko))) }
  -- Step 5: fire `tmaB ko` -> ready `prodArrive ko`, pending = [oB]
  set oB : Outstanding := ⟨cfg.prodLeader, cfg.tmaBTransfer ko, s4.history.length, none⟩
  have st5 : step L s4 (.agent cfg.prodLeader)
      { mem := s3.mem
        history := s4.history ++ [.issued cfg.prodLeader (cfg.prodTmaBEmission r ko)]
        pending := [oB]
        pc := Function.update s4.pc cfg.prodLeader (some (.ready (.prodArrive ko))) } := by
    have hacc : (cfg.prodTmaBEmission r ko).event.AccessibleBy L.symm (cfg.prodTmaBEmission r ko).actor := by
      intro _ _ _ hm; simp [RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hm
    have hfr : ∀ k p m, (k, p, m) ∈ (cfg.prodTmaBEmission r ko).event.accesses → ¬ InFlight s4.trace p := by
      intro _ _ _ hm; simp [RingConfig.prodTmaBEmission_event, RingConfig.tmaBTransfer, Event.accesses] at hm
    have hord : ¬ PendingFence s4.toMachine (cfg.prodTmaBEmission r ko) := by
      intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
        (rw [cfg.prodTmaBEmission_event] at hev; cases hev)
    have hf : Fire L s4.toMachine (cfg.prodTmaBEmission r ko) s3.mem [oB] none := by
      rw [emission_eq_mk (cfg.prodTmaBEmission r ko) rfl (cfg.prodTmaBEmission_event r ko) rfl]
      simpa [s4, s3, oB] using Fire.initiate (l := L) (s := s4.toMachine) cfg.prodLeader (cfg.tmaBTransfer ko) rfl
    exact step.fire (l := L) (s := s4) (a := cfg.prodLeader) (k := fun _ => .prodArrive ko)
      (by simp [s4]) (fun x hx => by simp at hx; subst hx; exact hwinL _ rfl)
      (.cons hacc hfr hord hf (.nil _))
  set s5 : Config RingPC := {
    mem := s3.mem
    history := s4.history ++ [.issued cfg.prodLeader (cfg.prodTmaBEmission r ko)]
    pending := [oB]
    pc := Function.update s4.pc cfg.prodLeader (some (.ready (.prodArrive ko))) }
  -- Step 6: deliver `oB` -> pending = [], fullBar += bytesB
  have hcompB : oB.transfer.completion =
      some ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩ := rfl
  have hcntB : ∀ (_ : SignalOp.add = .add),
      s5.count? L.initialCount (.word (cfg.fullBar (cfg.slot ko))) = some (oldFull + cfg.bytesA) := fun _ => by
    simp [s5, Machine.count?, hfull3]
  have haccB : (Event.complete oB.transfer).AccessibleBy L.symm oB.owner := by
    intro k p m hm
    dsimp only [oB]
    simp [oB, RingConfig.tmaBTransfer, Event.accesses, Bump.accesses] at hm
    rcases hm with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · exact accessibleAt_neg (by simp [RingConfig.bSlot, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.bSlot])
    · exact accessibleAt_neg (by simp [RingConfig.srcB, Accessible])
        (fun rk hrk => by simp [RingConfig.srcB, RingConfig.prodLeader, Agent.rankOf] at hrk ⊢; exact hrk.symm)
    · exact accessibleAt_neg (by simp [RingConfig.fullBar, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.fullBar])
  have hdisjB : ∀ p, Counter.word (cfg.fullBar (cfg.slot ko)) = .word p → p ∉ oB.transfer.dst := by
    intro p hp hm; injection hp with heq; subst heq
    simp [oB, RingConfig.tmaBTransfer] at hm; exact cfg.bSlot_ne_fullBar _ _ hm.symm
  have st6 := step.deliver (l := L) (s := s5) (pre := []) (post := []) (o := oB)
    (b := ⟨.word (cfg.fullBar (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩) (old := oldFull + cfg.bytesA)
    rfl hcompB hcntB (fun _ h => by cases h) hdisjB haccB (fun _ _ _ _ _ h => by cases h)
  set s6 : Config RingPC := { s5 with
    mem :=
      let data := oB.values.getD (oB.transfer.src.map s5.mem.cell)
      let copied := (oB.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s5.mem
      cfg.cells.put copied (cfg.fullBar (cfg.slot ko)) (.of .nat (oldFull + cfg.bytesA + cfg.bytesB))
    pending := []
    history := s5.history ++ [.delivered oB.owner oB.transfer oB.start] }
  have hfull6 : s6.mem.cell (cfg.fullBar (cfg.slot ko)) = .of .nat (oldFull + cfg.bytesA + cfg.bytesB) := by
    have := RingLaunchProof.deliver_tmaB_cell_fullBar (cfg := cfg) s5.toMachine ko oB.start (oldFull + cfg.bytesA) (cfg.slot ko)
    simpa [s6, oB] using this
  have hfull6_other : ∀ sl, sl ≠ cfg.slot ko → s6.mem.cell (cfg.fullBar sl) = s.mem.cell (cfg.fullBar sl) := by
    intro sl hsl
    have := RingLaunchProof.deliver_tmaB_cell_fullBar (cfg := cfg) s5.toMachine ko oB.start (oldFull + cfg.bytesA) sl
    have h1 : s6.mem.cell (cfg.fullBar sl) = s3.mem.cell (cfg.fullBar sl) := by simpa [s6, s5, oB, hsl] using this
    rw [h1, hfull3_other sl hsl]
  -- Step 7: segment at `prodArrive ko` -> waiting `fullArrive ko`
  have st7 : step L s6 (.agent cfg.prodLeader)
      { s6 with
        history := s6.history ++ [.segment cfg.prodLeader ∅ ∅]
        pc := Function.update s6.pc cfg.prodLeader
          (some (.waiting (cfg.prodFullArriveEmission r cfg.leaderIdx ko) [] (fun _ => .prodWait (ko + 1)))) } := by
    have hnx : (L.program cfg.prodLeader).next (.prodArrive ko) s6.mem =
        .emitGroup (cfg.prodFullArriveEmission r cfg.leaderIdx ko) [] (fun _ => .prodWait (ko + 1)) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram]
    have hseg : emptySegment cfg.prodLeader = (L.program cfg.prodLeader).segment (.prodArrive ko) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, cfg.prodProg_leader]
    have hpc6 : s6.pc cfg.prodLeader = some (.ready (.prodArrive ko)) := by simp [s6, s5]
    have hstep := step.segment (l := L) (s := s6) (seg := emptySegment cfg.prodLeader) hpc6 hseg rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [hnx, Next.cursor] using hstep
  set s7 : Config RingPC := { s6 with
    history := s6.history ++ [.segment cfg.prodLeader ∅ ∅]
    pc := Function.update s6.pc cfg.prodLeader
      (some (.waiting (cfg.prodFullArriveEmission r cfg.leaderIdx ko) [] (fun _ => .prodWait (ko + 1)))) }
  -- Trace pending count is preserved (each initiate matched by its deliver)!
  have htr7 : ∀ (t : Transfer), t.pending s7.trace = t.pending s.trace := by
    intro t
    have htr_eq : s7.trace = s.trace ++
        [(cfg.prodLeader, .initiate (cfg.tmaATransfer ko)),
         (cfg.prodLeader, .complete (cfg.tmaATransfer ko)),
         (cfg.prodLeader, .initiate (cfg.tmaBTransfer ko)),
         (cfg.prodLeader, .complete (cfg.tmaBTransfer ko))] := by
      simp [s7, s6, s5, s4, s3, s2, s1, oA, oB, Machine.trace, List.filterMap_append, Occurrence.event?,
        RingConfig.prodTmaAEmission_event, RingConfig.prodTmaBEmission_event, List.append_assoc]
      exact ⟨rfl, rfl⟩
    unfold Transfer.pending; rw [htr_eq, List.countP_append, List.countP_append]
    simp only [List.countP_cons, List.countP_nil, decide_eq_true_eq, reduceCtorEq,
      Event.initiate.injEq, Event.complete.injEq, ↓reduceIte]
    by_cases h1 : cfg.tmaATransfer ko = t <;> by_cases h2 : cfg.tmaBTransfer ko = t <;>
      simp [h1, h2]
  have hnoinf7 : ∀ p, ¬ InFlight s7.trace p := by
    intro p ⟨t, hpos, hdst⟩; rw [htr7] at hpos; exact hnoinf p ⟨t, hpos, hdst⟩
  -- Step 8: fire `fullArrive ko` -> ready `prodWait (ko + 1)`, fullBar += 1
  have st8 : step L s7 (.agent cfg.prodLeader)
      { mem := cfg.cells.put s6.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (oldFull + cfg.bytesA + cfg.bytesB + 1))
        history := s7.history ++ [.issued cfg.prodLeader (cfg.prodFullArriveEmission r cfg.leaderIdx ko)]
        pending := []
        pc := Function.update s7.pc cfg.prodLeader (some (.ready (.prodWait (ko + 1)))) } := by
    have hacc : (cfg.prodFullArriveEmission r cfg.leaderIdx ko).event.AccessibleBy L.symm
        (cfg.prodFullArriveEmission r cfg.leaderIdx ko).actor := by
      intro k p m hm
      simp [RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent, Event.accesses, Bump.accesses] at hm
      obtain ⟨rfl, rfl, rfl⟩ := hm
      exact accessibleAt_neg (by simp [RingConfig.fullBar, RingConfig.prodFullArriveEmission,
        RingConfig.prodThread, Accessible, Agent.within, Agent.cta?]) (by simp [RingConfig.fullBar])
    have hfr : ∀ k p m, (k, p, m) ∈ (cfg.prodFullArriveEmission r cfg.leaderIdx ko).event.accesses →
        ¬ InFlight s7.trace p := fun _ p _ _ => hnoinf7 p
    have hord : ¬ PendingFence s7.toMachine (cfg.prodFullArriveEmission r cfg.leaderIdx ko) := by
      intro hpf
      rcases hpf with ⟨_, _, _, _, b, _, _, _, _, _, _, hev, _, ⟨_, hsh⟩, _⟩ | ⟨⟨_, _, hev⟩, _⟩
      · rw [cfg.prodFullArriveEmission_event] at hev; simp [RingConfig.prodFullArriveEvent] at hev
        subst hev; cases hsh
      · rw [cfg.prodFullArriveEmission_event] at hev; simp [RingConfig.prodFullArriveEvent] at hev
    have hcnt : s7.count? L.initialCount (.word (cfg.fullBar (cfg.slot ko))) =
        some (oldFull + cfg.bytesA + cfg.bytesB) := by
      simp [s7, Machine.count?, hfull6]
    have hf : Fire L s7.toMachine (cfg.prodFullArriveEmission r cfg.leaderIdx ko)
        (cfg.cells.put s6.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (oldFull + cfg.bytesA + cfg.bytesB + 1)))
        [] (some (.of .nat (oldFull + cfg.bytesA + cfg.bytesB))) := by
      rw [emission_eq_mk (cfg.prodFullArriveEmission r cfg.leaderIdx ko) rfl
        (cfg.prodFullArriveEmission_event r cfg.leaderIdx ko) rfl]
      exact Fire.bump (l := L) (s := s7.toMachine) (cfg.prodThread cfg.leaderIdx)
        ⟨.word (cfg.fullBar (cfg.slot ko)), .add, 1, .atomic .cta .release⟩
        (oldFull + cfg.bytesA + cfg.bytesB) (fun _ => hcnt)
    exact step.fire (l := L) (s := s7) (a := cfg.prodLeader) (k := fun _ => .prodWait (ko + 1))
      (by simp [s7]) (fun x hx => by simp at hx; subst hx; exact hwinT _ rfl)
      (.cons hacc hfr hord hf (.nil _))
  set u : Config RingPC := {
    mem := cfg.cells.put s6.mem (cfg.fullBar (cfg.slot ko)) (.of .nat (oldFull + cfg.bytesA + cfg.bytesB + 1))
    history := s7.history ++ [.issued cfg.prodLeader (cfg.prodFullArriveEmission r cfg.leaderIdx ko)]
    pending := []
    pc := Function.update s7.pc cfg.prodLeader (some (.ready (.prodWait (ko + 1)))) }
  refine ⟨_, u, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8 (.nil u)))))))),
    ?_, rfl, ?_, ?_, ?_, ?_, ?_⟩
  · funext a; by_cases ha : a = cfg.prodLeader <;> simp [u, s7, s6, s5, s4, s3, s2, s1, ha]
  · intro p ⟨t, hpos, hdst⟩
    have htr_u : u.trace = s7.trace ++ [(cfg.prodThread cfg.leaderIdx, cfg.prodFullArriveEvent ko)] := by
      simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, RingConfig.prodFullArriveEmission_event]; rfl
    have hpu : t.pending u.trace = t.pending s7.trace := by
      unfold Transfer.pending; rw [htr_u, List.countP_append, List.countP_append]
      simp [RingConfig.prodFullArriveEvent]
    rw [hpu] at hpos; exact hnoinf7 p ⟨t, hpos, hdst⟩
  · simp [u, cfg.cells.read_same]
  · intro sl hsl; simp only [u]
    rw [cfg.cells.read_other _ _ _ _ (fun e => hsl (cfg.fullBar_injective e)), hfull6_other sl hsl]
  · refine ⟨[.segment cfg.prodLeader ∅ ∅, .issued cfg.prodLeader (cfg.prodTmaAEmission r ko),
      .delivered oA.owner oA.transfer oA.start, .segment cfg.prodLeader ∅ ∅,
      .issued cfg.prodLeader (cfg.prodTmaBEmission r ko), .delivered oB.owner oB.transfer oB.start,
      .segment cfg.prodLeader ∅ ∅, .issued cfg.prodLeader (cfg.prodFullArriveEmission r cfg.leaderIdx ko)],
      by simp [u, s7, s6, s5, s4, s3, s2, s1, List.append_assoc], ?_⟩
    intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.program?]
  · intro idx x hx a m hev
    have hmem := List.mem_of_getElem? hx
    have hhist : u.history = s.history ++
        [.segment cfg.prodLeader ∅ ∅, .issued cfg.prodLeader (cfg.prodTmaAEmission r ko),
         .delivered oA.owner oA.transfer oA.start, .segment cfg.prodLeader ∅ ∅,
         .issued cfg.prodLeader (cfg.prodTmaBEmission r ko), .delivered oB.owner oB.transfer oB.start,
         .segment cfg.prodLeader ∅ ∅, .issued cfg.prodLeader (cfg.prodFullArriveEmission r cfg.leaderIdx ko)] := by
      simp [u, s7, s6, s5, s4, s3, s2, s1, List.append_assoc]
    rw [hhist] at hx
    by_cases hlt : idx < s.history.length
    · rw [List.getElem?_append_left hlt] at hx
      exact hno_fence idx x hx a m hev
    · rw [List.getElem?_append_right (by omega)] at hx
      have hm := List.mem_of_getElem? hx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?, RingConfig.prodTmaAEmission_event, RingConfig.prodTmaBEmission_event,
          RingConfig.prodFullArriveEmission_event, RingConfig.prodFullArriveEvent] at hev

/-- Helper: concatenate two `Run`s. -/
private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r₁ : Run l s cs₁ t) (r₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r₁ with
  | nil => exact r₂
  | cons mv _ ih => exact .cons mv (ih r₂)

end NoEmptyWaitProof

/-- **Negative Control 3 (S4, missing empty-barrier wait):** On `stages = 2`, `3 ≤ iters`,
`arriveCount = 1`, `noEmptyWaitLaunch cfg r` admits a concrete S4 `Run` exhibiting a `DataRace`
where producer iteration 2 overwrites `aSlot 0` concurrently with consumer iteration 0's GEMM read
of `aSlot 0`. -/
theorem noEmptyWaitLaunch_dataRace (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (hst : cfg.stages = 2) (hit : 3 ≤ cfg.iters) (harr : cfg.arriveCount = 1)
    {init : DistState} (hinit : ValidInit cfg init) :
    ∃ sched final, Run (noEmptyWaitLaunch cfg r) ((noEmptyWaitLaunch cfg r).initial init) sched final ∧
      DataRace (noEmptyWaitLaunch cfg r) final.history := by
  set L := noEmptyWaitLaunch cfg r
  set s0 := L.initial init
  have hpcP0 : s0.pc cfg.prodLeader = some (.ready (.prodWait 0)) := by
    rw [← cfg.prodProg_leader]
    simp only [s0, Launch.initial, L, noEmptyWaitLaunch, cfg.findProd_prodProg, Option.map]
  have hpcC0 : s0.pc (cfg.consThread cfg.leaderIdx) = some (.ready (.consWait 0)) := by
    simp only [s0, Launch.initial, L, noEmptyWaitLaunch, cfg.findProd_consThread, cfg.findCons_consThread, Option.map]
  have hnoinf0 : ∀ p, ¬ InFlight s0.trace p := by
    intro p ⟨t, hpos, _⟩; simp [s0, Launch.initial, Machine.trace, Transfer.pending] at hpos
  -- Phase 1: Producer executes iteration 0 (slot 0) completely -> fullBar 0 = bytesA + bytesB + 1 = fullWeight!
  obtain ⟨cs1, s1, r1, hpc1, hpend1, hnoinf1, hfull1, hfull1_oth, _, hnf1⟩ :=
    NoEmptyWaitProof.run_prod_iter (cfg := cfg) (r := r) (s := s0) (ko := 0) (oldFull := 0)
      (by omega) hpcP0 rfl hnoinf0 (hinit.1 (cfg.slot 0)) (fun idx x hx => by simp [s0, Launch.initial] at hx)
  -- Phase 2: Consumer executes iteration 0 `consWait 0` -> `consFullWait 0` -> `consGemm 0` (and STOPS!)
  have hcons_prog : L.program (cfg.consThread cfg.leaderIdx) = consProgram cfg r cfg.leaderIdx := by
    simp [L, noEmptyWaitLaunch, cfg.findProd_consThread, cfg.findCons_consThread]
  have hpcC1 : s1.pc (cfg.consThread cfg.leaderIdx) = some (.ready (.consWait 0)) := by
    rw [hpc1, Function.update_of_ne (by rw [← cfg.prodProg_leader]; exact (cfg.prodProg_ne_consThread cfg.leaderIdx cfg.leaderIdx).symm)]
    exact hpcC0
  have stC1 : step L s1 (.agent (cfg.consThread cfg.leaderIdx))
      { s1 with
        history := s1.history ++ [.segment (cfg.consThread cfg.leaderIdx) ∅ ∅]
        pc := Function.update s1.pc (cfg.consThread cfg.leaderIdx)
          (some (.waiting (cfg.consFullWaitEmission r cfg.leaderIdx 0) [] (fun _ => .consGemm 0))) } := by
    have hnx : (L.program (cfg.consThread cfg.leaderIdx)).next (.consWait 0) s1.mem =
        .emitGroup (cfg.consFullWaitEmission r cfg.leaderIdx 0) [] (fun _ => .consGemm 0) := by
      rw [hcons_prog]; simp [consProgram, show 0 < cfg.iters by omega]
    have hseg : emptySegment (cfg.consThread cfg.leaderIdx) =
        (L.program (cfg.consThread cfg.leaderIdx)).segment (.consWait 0) := by
      rw [hcons_prog]; simp [consProgram]
    have hstep := step.segment (l := L) (s := s1) (seg := emptySegment (cfg.consThread cfg.leaderIdx))
      hpcC1 hseg rfl (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [hnx, Next.cursor] using hstep
  set s2 : Config RingPC := { s1 with
    history := s1.history ++ [.segment (cfg.consThread cfg.leaderIdx) ∅ ∅]
    pc := Function.update s1.pc (cfg.consThread cfg.leaderIdx)
      (some (.waiting (cfg.consFullWaitEmission r cfg.leaderIdx 0) [] (fun _ => .consGemm 0))) }
  have htr2 : s2.trace = s1.trace := by simp [s2, Machine.trace, List.filterMap_append, Occurrence.event?]
  have stC2 : step L s2 (.agent (cfg.consThread cfg.leaderIdx))
      { mem := s1.mem
        history := s2.history ++ [.issued (cfg.consThread cfg.leaderIdx) (cfg.consFullWaitEmission r cfg.leaderIdx 0)]
        pending := []
        pc := Function.update s2.pc (cfg.consThread cfg.leaderIdx) (some (.ready (.consGemm 0))) } := by
    have hacc : (cfg.consFullWaitEmission r cfg.leaderIdx 0).event.AccessibleBy L.symm
        (cfg.consFullWaitEmission r cfg.leaderIdx 0).actor := by
      intro k p m hm
      simp [RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent, Event.accesses] at hm
      obtain ⟨rfl, rfl, rfl⟩ := hm
      exact NoEmptyWaitProof.accessibleAt_neg
        (by simp [RingConfig.fullBar, RingConfig.consFullWaitEmission, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.fullBar])
    have hfr : ∀ k p m, (k, p, m) ∈ (cfg.consFullWaitEmission r cfg.leaderIdx 0).event.accesses →
        ¬ InFlight s2.trace p := fun _ p _ _ => by rw [htr2]; exact hnoinf1 p
    have hord : ¬ PendingFence s2.toMachine (cfg.consFullWaitEmission r cfg.leaderIdx 0) := by
      intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
        (rw [cfg.consFullWaitEmission_event] at hev; simp [RingConfig.consFullWaitEvent] at hev)
    have hcnt : s2.count? L.initialCount (.word (cfg.fullBar (cfg.slot 0))) =
        some (0 + cfg.bytesA + cfg.bytesB + 1) := by
      simp [s2, Machine.count?, hfull1]
    have hen : Cmp.ge.holds (0 + cfg.bytesA + cfg.bytesB + 1) ((0 / cfg.stages + 1) * cfg.fullWeight) := by
      simp only [Cmp.holds, RingConfig.fullWeight, harr, Nat.zero_div, Nat.zero_add, Nat.one_mul]; omega
    have hf : Fire L s2.toMachine (cfg.consFullWaitEmission r cfg.leaderIdx 0) s1.mem []
        (some (.of .nat (0 + cfg.bytesA + cfg.bytesB + 1))) := by
      rw [NoEmptyWaitProof.emission_eq_mk (cfg.consFullWaitEmission r cfg.leaderIdx 0) rfl
        (cfg.consFullWaitEmission_event r cfg.leaderIdx 0) rfl]
      have hfw := Fire.wait (l := L) (s := s2.toMachine) (cfg.consThread cfg.leaderIdx)
        (.word (cfg.fullBar (cfg.slot 0))) .ge ((0 / cfg.stages + 1) * cfg.fullWeight)
        (.atomic .cta .acquire) (0 + cfg.bytesA + cfg.bytesB + 1) hcnt hen
      have hpend2 : s2.toMachine.pending = [] := hpend1
      have hmem2 : s2.toMachine.mem = s1.mem := rfl
      rw [hpend2, hmem2] at hfw; exact hfw
    exact step.fire (l := L) (s := s2) (a := cfg.consThread cfg.leaderIdx) (k := fun _ => .consGemm 0)
      (by simp [s2]) (fun x hx => by simp at hx; subst hx; exact cfg.consThread_within_consThread cfg.leaderIdx)
      (.cons hacc hfr hord hf (.nil _))
  set s3 : Config RingPC := {
    mem := s1.mem
    history := s2.history ++ [.issued (cfg.consThread cfg.leaderIdx) (cfg.consFullWaitEmission r cfg.leaderIdx 0)]
    pending := []
    pc := Function.update s2.pc (cfg.consThread cfg.leaderIdx) (some (.ready (.consGemm 0))) }
  have hnoinf3 : ∀ p, ¬ InFlight s3.trace p := by
    intro p ⟨t, hpos, hdst⟩
    have htr3 : s3.trace = s1.trace ++ [(cfg.consThread cfg.leaderIdx, cfg.consFullWaitEvent 0)] := by
      simp [s3, s2, Machine.trace, List.filterMap_append, Occurrence.event?, RingConfig.consFullWaitEmission_event]
      rfl
    have hp3 : t.pending s3.trace = t.pending s1.trace := by
      unfold Transfer.pending; rw [htr3, List.countP_append, List.countP_append]
      simp [RingConfig.consFullWaitEvent]
    rw [hp3] at hpos; exact hnoinf1 p ⟨t, hpos, hdst⟩
  -- Consumer executes `consGemm 0` (READS `aSlot (slot 0)`) at index `g := s3.history.length`!
  set gIdx : Nat := s3.history.length
  have stC3 : step L s3 (.agent (cfg.consThread cfg.leaderIdx))
      { s3 with
        history := s3.history ++ [.segment (cfg.consThread cfg.leaderIdx)
          {cfg.aSlot (cfg.slot 0), cfg.bSlot (cfg.slot 0), cfg.cCell cfg.leaderIdx}
          {cfg.cCell cfg.leaderIdx}]
        pc := Function.update s3.pc (cfg.consThread cfg.leaderIdx)
          (some (.waiting (cfg.consEmptyArriveEmission r cfg.leaderIdx 0) [] (fun _ => .consWait 1))) } := by
    have hnx : (L.program (cfg.consThread cfg.leaderIdx)).next (.consGemm 0) s3.mem =
        .emitGroup (cfg.consEmptyArriveEmission r cfg.leaderIdx 0) [] (fun _ => .consWait 1) := by
      rw [hcons_prog]; simp [consProgram]
    have hseg : gemmSegment cfg cfg.leaderIdx (cfg.slot 0) =
        (L.program (cfg.consThread cfg.leaderIdx)).segment (.consGemm 0) := by
      rw [hcons_prog]; simp [consProgram]
    have hpc3 : s3.pc (cfg.consThread cfg.leaderIdx) = some (.ready (.consGemm 0)) := by simp [s3]
    have hstep := step.segment (l := L) (s := s3) (seg := gemmSegment cfg cfg.leaderIdx (cfg.slot 0))
      hpc3 hseg rfl (fun p hp => by
      simp only [gemmSegment, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
      rcases hp with (rfl | rfl | rfl) | rfl
      · exact ⟨NoEmptyWaitProof.accessibleAt_neg
          (by simp [RingConfig.aSlot, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.aSlot]), hnoinf3 _⟩
      · exact ⟨NoEmptyWaitProof.accessibleAt_neg
          (by simp [RingConfig.bSlot, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.bSlot]), hnoinf3 _⟩
      · exact ⟨NoEmptyWaitProof.accessibleAt_neg
          (by simp [RingConfig.cCell, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.cCell]), hnoinf3 _⟩
      · exact ⟨NoEmptyWaitProof.accessibleAt_neg
          (by simp [RingConfig.cCell, RingConfig.consThread, Accessible, Agent.within, Agent.cta?])
          (by simp [RingConfig.cCell]), hnoinf3 _⟩) rfl
    simpa only [hnx, Next.cursor, gemmSegment] using hstep
  set s4 : Config RingPC := { s3 with
    history := s3.history ++ [.segment (cfg.consThread cfg.leaderIdx)
      {cfg.aSlot (cfg.slot 0), cfg.bSlot (cfg.slot 0), cfg.cCell cfg.leaderIdx}
      {cfg.cCell cfg.leaderIdx}]
    pc := Function.update s3.pc (cfg.consThread cfg.leaderIdx)
      (some (.waiting (cfg.consEmptyArriveEmission r cfg.leaderIdx 0) [] (fun _ => .consWait 1))) }
  have hnoinf4 : ∀ p, ¬ InFlight s4.trace p := by
    have htr4 : s4.trace = s3.trace := by simp [s4, Machine.trace, List.filterMap_append, Occurrence.event?]
    intro p; rw [htr4]; exact hnoinf3 p
  have hnf4 : ∀ (idx : Nat) (x : Occurrence), s4.history[idx]? = some x →
      ∀ (a : Agent) (m : MemOrder), x.event? ≠ some (a, .fence (.shmem m)) := by
    intro idx x hx a m hev
    have hhist : s4.history = s1.history ++
        [.segment (cfg.consThread cfg.leaderIdx) ∅ ∅,
         .issued (cfg.consThread cfg.leaderIdx) (cfg.consFullWaitEmission r cfg.leaderIdx 0),
         .segment (cfg.consThread cfg.leaderIdx)
           {cfg.aSlot (cfg.slot 0), cfg.bSlot (cfg.slot 0), cfg.cCell cfg.leaderIdx}
           {cfg.cCell cfg.leaderIdx}] := by
      simp [s4, s3, s2, List.append_assoc]
    rw [hhist] at hx
    by_cases hlt : idx < s1.history.length
    · rw [List.getElem?_append_left hlt] at hx; exact hnf1 idx x hx a m hev
    · rw [List.getElem?_append_right (by omega)] at hx
      have hm := List.mem_of_getElem? hx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl | rfl <;>
        simp [Occurrence.event?, RingConfig.consFullWaitEmission_event, RingConfig.consFullWaitEvent] at hev
  -- Phase 3: Producer executes iteration 1 (slot 1) completely!
  have hpcP4 : s4.pc cfg.prodLeader = some (.ready (.prodWait 1)) := by
    have hne : cfg.prodLeader ≠ cfg.consThread cfg.leaderIdx := by
      rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx cfg.leaderIdx
    simp [s4, s3, s2, hpc1, hne]
  have hsl1_ne_0 : cfg.slot 1 ≠ cfg.slot 0 := by
    intro h; have := congrArg Fin.val h; simp [RingConfig.slot, hst] at this
  have hfull4_1 : (s4.mem.cell (cfg.fullBar (cfg.slot 1))).readAs .nat = some 0 := by
    simp only [s4, s3]; rw [hfull1_oth (cfg.slot 1) hsl1_ne_0]; exact hinit.1 (cfg.slot 1)
  obtain ⟨cs5, s5, r5, hpc5, hpend5, hnoinf5, _, hfull5_oth, ⟨tail5, hhist5, htail5⟩, hnf5⟩ :=
    NoEmptyWaitProof.run_prod_iter (cfg := cfg) (r := r) (s := s4) (ko := 1) (oldFull := 0)
      (by omega) hpcP4 rfl hnoinf4 hfull4_1 hnf4
  -- Phase 4: Producer executes iteration 2 (slot 0!) segment + TMA A initiate + TMA A deliver -> OVERWRITES `aSlot 0`!
  have hsl2_eq_0 : cfg.slot 2 = cfg.slot 0 := Fin.ext (by simp [RingConfig.slot, hst])
  have hfull5_0 : (s5.mem.cell (cfg.fullBar (cfg.slot 2))).readAs .nat = some (0 + cfg.bytesA + cfg.bytesB + 1) := by
    rw [hsl2_eq_0, hfull5_oth (cfg.slot 0) hsl1_ne_0.symm]; exact hfull1
  have hprod_prog : L.program cfg.prodLeader = noEmptyWaitProdProgram cfg r cfg.leaderIdx := by
    rw [← cfg.prodProg_leader]
    simp only [L, noEmptyWaitLaunch, cfg.findProd_prodProg]
  have stP2_1 : step L s5 (.agent cfg.prodLeader)
      { s5 with
        history := s5.history ++ [.segment cfg.prodLeader ∅ ∅]
        pc := Function.update s5.pc cfg.prodLeader
          (some (.waiting (cfg.prodTmaAEmission r 2) [] (fun _ => .prodIssueB 2))) } := by
    have hnx : (L.program cfg.prodLeader).next (.prodWait 2) s5.mem =
        .emitGroup (cfg.prodTmaAEmission r 2) [] (fun _ => .prodIssueB 2) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, show 2 < cfg.iters by omega, RingConfig.leaderIdx]
    have hseg : emptySegment cfg.prodLeader = (L.program cfg.prodLeader).segment (.prodWait 2) := by
      rw [hprod_prog]; simp [noEmptyWaitProdProgram, cfg.prodProg_leader]
    have hpc5' : s5.pc cfg.prodLeader = some (.ready (.prodWait 2)) := by rw [hpc5, Function.update_self]
    have hstep := step.segment (l := L) (s := s5) (seg := emptySegment cfg.prodLeader) hpc5' hseg rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [hnx, Next.cursor] using hstep
  set s6 : Config RingPC := { s5 with
    history := s5.history ++ [.segment cfg.prodLeader ∅ ∅]
    pc := Function.update s5.pc cfg.prodLeader
      (some (.waiting (cfg.prodTmaAEmission r 2) [] (fun _ => .prodIssueB 2))) }
  set oA2 : Outstanding := ⟨cfg.prodLeader, cfg.tmaATransfer 2, s6.history.length, none⟩
  have stP2_2 : step L s6 (.agent cfg.prodLeader)
      { mem := s5.mem
        history := s6.history ++ [.issued cfg.prodLeader (cfg.prodTmaAEmission r 2)]
        pending := [oA2]
        pc := Function.update s6.pc cfg.prodLeader (some (.ready (.prodIssueB 2))) } := by
    have hacc : (cfg.prodTmaAEmission r 2).event.AccessibleBy L.symm (cfg.prodTmaAEmission r 2).actor := by
      intro _ _ _ hm; simp [RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hm
    have hfr : ∀ k p m, (k, p, m) ∈ (cfg.prodTmaAEmission r 2).event.accesses → ¬ InFlight s6.trace p := by
      intro _ _ _ hm; simp [RingConfig.prodTmaAEmission_event, RingConfig.tmaATransfer, Event.accesses] at hm
    have hord : ¬ PendingFence s6.toMachine (cfg.prodTmaAEmission r 2) := by
      intro hpf; rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hev, _⟩ | ⟨⟨_, _, hev⟩, _⟩ <;>
        (rw [cfg.prodTmaAEmission_event] at hev; cases hev)
    have hf : Fire L s6.toMachine (cfg.prodTmaAEmission r 2) s5.mem [oA2] none := by
      rw [NoEmptyWaitProof.emission_eq_mk (cfg.prodTmaAEmission r 2) rfl (cfg.prodTmaAEmission_event r 2) rfl]
      simpa [s6, hpend5, oA2] using Fire.initiate (l := L) (s := s6.toMachine) cfg.prodLeader (cfg.tmaATransfer 2) rfl
    exact step.fire (l := L) (s := s6) (a := cfg.prodLeader) (k := fun _ => .prodIssueB 2)
      (by simp [s6]) (fun x hx => by simp at hx; subst hx; exact cfg.prodLeader_within_prodLeader)
      (.cons hacc hfr hord hf (.nil _))
  set s7 : Config RingPC := {
    mem := s5.mem
    history := s6.history ++ [.issued cfg.prodLeader (cfg.prodTmaAEmission r 2)]
    pending := [oA2]
    pc := Function.update s6.pc cfg.prodLeader (some (.ready (.prodIssueB 2))) }
  have hcompA2 : oA2.transfer.completion =
      some ⟨.word (cfg.fullBar (cfg.slot 2)), .add, cfg.bytesA, .atomic .cta .release⟩ := rfl
  have hcntA2 : ∀ (_ : SignalOp.add = .add),
      s7.count? L.initialCount (.word (cfg.fullBar (cfg.slot 2))) = some (0 + cfg.bytesA + cfg.bytesB + 1) := fun _ => by
    simp [s7, Machine.count?, hfull5_0]
  have haccA2 : (Event.complete oA2.transfer).AccessibleBy L.symm oA2.owner := by
    intro k p m hm
    dsimp only [oA2]
    simp [oA2, RingConfig.tmaATransfer, Event.accesses, Bump.accesses] at hm
    rcases hm with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · exact NoEmptyWaitProof.accessibleAt_neg
        (by simp [RingConfig.aSlot, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.aSlot])
    · exact NoEmptyWaitProof.accessibleAt_neg (by simp [RingConfig.srcA, Accessible])
        (fun rk hrk => by simp [RingConfig.srcA, RingConfig.prodLeader, Agent.rankOf] at hrk ⊢; exact hrk.symm)
    · exact NoEmptyWaitProof.accessibleAt_neg
        (by simp [RingConfig.fullBar, RingConfig.prodLeader, Accessible, Agent.within, Agent.cta?])
        (by simp [RingConfig.fullBar])
  have hdisjA2 : ∀ p, Counter.word (cfg.fullBar (cfg.slot 2)) = .word p → p ∉ oA2.transfer.dst := by
    intro p hp hm; injection hp with heq; subst heq
    simp [oA2, RingConfig.tmaATransfer] at hm; exact cfg.aSlot_ne_fullBar _ _ hm.symm
  have stP2_3 := step.deliver (l := L) (s := s7) (pre := []) (post := []) (o := oA2)
    (b := ⟨.word (cfg.fullBar (cfg.slot 2)), .add, cfg.bytesA, .atomic .cta .release⟩)
    (old := 0 + cfg.bytesA + cfg.bytesB + 1)
    rfl hcompA2 hcntA2 (fun _ h => by cases h) hdisjA2 haccA2 (fun _ _ _ _ _ h => by cases h)
  set sFinal : Config RingPC := { s7 with
    mem :=
      let data := oA2.values.getD (oA2.transfer.src.map s7.mem.cell)
      let copied := (oA2.transfer.dst.zip data).foldl (fun acc (p, v) => cfg.cells.put acc p v) s7.mem
      cfg.cells.put copied (cfg.fullBar (cfg.slot 2)) (.of .nat (0 + cfg.bytesA + cfg.bytesB + 1 + cfg.bytesA))
    pending := []
    history := s7.history ++ [.delivered oA2.owner oA2.transfer oA2.start] }
  have hrun : Run L s0 (cs1 ++ [.agent (cfg.consThread cfg.leaderIdx),
      .agent (cfg.consThread cfg.leaderIdx), .agent (cfg.consThread cfg.leaderIdx)] ++
      cs5 ++ [.agent cfg.prodLeader, .agent cfg.prodLeader, .delivery oA2.start]) sFinal :=
    NoEmptyWaitProof.run_append
      (NoEmptyWaitProof.run_append
        (NoEmptyWaitProof.run_append r1 (.cons stC1 (.cons stC2 (.cons stC3 (.nil s4)))))
        r5)
      (.cons stP2_1 (.cons stP2_2 (.cons stP2_3 (.nil sFinal))))
  -- Assemble the `DataRace` between `gIdx` (consumer GEMM read of `aSlot 0`) and `dIdx := s7.history.length` (producer TMA A 2 write of `aSlot 0`)!
  set dIdx : Nat := s7.history.length
  have hhist_final : sFinal.history = s3.history ++
      [.segment (cfg.consThread cfg.leaderIdx)
        {cfg.aSlot (cfg.slot 0), cfg.bSlot (cfg.slot 0), cfg.cCell cfg.leaderIdx}
        {cfg.cCell cfg.leaderIdx}] ++
      (tail5 ++ [.segment cfg.prodLeader ∅ ∅, .issued cfg.prodLeader (cfg.prodTmaAEmission r 2),
        .delivered oA2.owner oA2.transfer oA2.start]) := by
    simp [sFinal, s7, s6, hhist5, s4, List.append_assoc]
  have hlt_gd : gIdx < dIdx := by
    have : s7.history = s3.history ++
        [.segment (cfg.consThread cfg.leaderIdx)
          {cfg.aSlot (cfg.slot 0), cfg.bSlot (cfg.slot 0), cfg.cCell cfg.leaderIdx}
          {cfg.cCell cfg.leaderIdx}] ++
        (tail5 ++ [.segment cfg.prodLeader ∅ ∅, .issued cfg.prodLeader (cfg.prodTmaAEmission r 2)]) := by
      simp [s7, s6, hhist5, s4, List.append_assoc]
    simp [gIdx, dIdx, this]
  have hg_at : sFinal.history[gIdx]? = some (.segment (cfg.consThread cfg.leaderIdx)
      {cfg.aSlot (cfg.slot 0), cfg.bSlot (cfg.slot 0), cfg.cCell cfg.leaderIdx}
      {cfg.cCell cfg.leaderIdx}) := by
    rw [hhist_final, List.getElem?_append_left (by simp [gIdx]), List.getElem?_append_right (by simp [gIdx])]
    simp [gIdx]
  have hd_at : sFinal.history[dIdx]? = some (.delivered cfg.prodLeader (cfg.tmaATransfer 2) oA2.start) := by
    simp [sFinal, dIdx, oA2]
  have hnopo : ∀ k y, gIdx < k → sFinal.history[k]? = some y → y.program? ≠ some (cfg.consThread cfg.leaderIdx) := by
    intro k y hlt hy
    rw [hhist_final, List.getElem?_append_right (by simp; omega)] at hy
    have hm := List.mem_of_getElem? hy
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hm
    have hne : cfg.prodLeader ≠ cfg.consThread cfg.leaderIdx := by
      rw [← cfg.prodProg_leader]; exact cfg.prodProg_ne_consThread cfg.leaderIdx cfg.leaderIdx
    rcases hm with ht5 | rfl | rfl | rfl
    · rcases htail5 y ht5 with hp | hp <;> simp [hp, hne]
    · simp [Occurrence.program?, hne]
    · simp [Occurrence.program?, hne]
    · simp [Occurrence.program?]
  have hnoHB := NoEmptyWaitProof.not_hb_of_segment_no_later_po (l := L) (p := cfg.aSlot (cfg.slot 0))
    (j := dIdx) hg_at hnopo
  refine ⟨_, sFinal, hrun, gIdx, dIdx, _, _, cfg.aSlot (cfg.slot 0), .load, .store, .plain, .plain,
    hlt_gd, hg_at, hd_at, ?_, ?_, Or.inr rfl, ?_, hnoHB⟩
  · simp [Occurrence.access]
  · simp [Occurrence.access, RingConfig.tmaATransfer, Event.accesses, hsl2_eq_0]
  · simp [Mode.AtomicFor]

/-- **Negative Control 3 corollary:** `noEmptyWaitLaunch` fails `DRF` on `stages = 2, 3 ≤ iters, arriveCount = 1`. -/
theorem noEmptyWaitLaunch_not_drf (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (hst : cfg.stages = 2) (hit : 3 ≤ cfg.iters) (harr : cfg.arriveCount = 1)
    {init : DistState} (hinit : ValidInit cfg init) :
    ¬ DRF (noEmptyWaitLaunch cfg r) init := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := noEmptyWaitLaunch_dataRace cfg r hst hit harr hinit
  exact hdrf sched final run hrace

/-- **Negative Control 3 corollary:** `noEmptyWaitLaunch` fails `Safe` on `stages = 2, 3 ≤ iters, arriveCount = 1`. -/
theorem noEmptyWaitLaunch_not_safe (cfg : RingConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (hst : cfg.stages = 2) (hit : 3 ≤ cfg.iters) (harr : cfg.arriveCount = 1)
    {init : DistState} (hinit : ValidInit cfg init) :
    ¬ Safe (noEmptyWaitLaunch cfg r) init :=
  fun hsafe => noEmptyWaitLaunch_not_drf cfg r hst hit harr hinit hsafe.2.1

end VeriTile.Dist.MbarrierRingS2
