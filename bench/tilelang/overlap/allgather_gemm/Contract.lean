-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351
-- Licence: MIT
-- Changes: transcribed to Lean; concrete 2-rank S4 launch model, correctness proof, and negative controls
import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import bench.tilelang.overlap.allgather_gemm.Kernels
import Mathlib.Tactic.FinCases

/-!
# K-S.2 (`#291`): TileScale `allgather_gemm` — Kernel-Checked Two-Rank S4 Contract (`Contract.lean`)

Hand-written S4 `Dist.Launch` transcription of `example_allgather_gemm_overlapped_fixed.py`
(and single-change variants isolating the pinned original `example_allgather_gemm_overlapped.py`
and sync/scope/heap defects) for the concrete 2-rank fixture (`WORLD_SIZE = 2`,
`M_per_rank = 1`, `M = 2`, `K = 2`, `N_per_rank = 1`, `block_M = 1`, `block_N = 1`,
`block_K = 2`).

## Launch Design (6 Concurrent CTAs, Singleton Event Groups, Zero Transfers)
For each rank `r : Fin 2` (with remote peer `q = otherRank r`):
- `prodAgent r = .cta ⟨r.val, [0]⟩`: `allgather_pull_producer_kernel` CTA executing
  `T.get_block` (W1 plain loads from read-only `ag_buffer[q][q, 0..1]` + plain stores to
  `ag_buffer[r][q, 0..1]`), followed by signal publication on `signal_buffer[r][q]`:
  - `fixedVariant`: `T.st(..., 1, scope="sys", sem="release")` (`.atomic .sys .release`);
  - `origHostSignalVariant`: `Rows.Host.set_signal` / `cuStreamWriteValue32` (`.plain`, `LIT-b09`);
  - `relaxedSignalVariant`: `T.st(..., 1, scope="sys", sem="relaxed")` (`.atomic .sys .relaxed`).
- `gemmLocalAgent r = .cta ⟨r.val, [1]⟩`: `gemm_kernel` CTA for `owner_rank == r` (no wait):
  loads `ag_buffer[r][r, 0..1]` and `B[r][0..1, 0]` and stores `C[r][r, 0]`.
- `gemmRemoteAgent r = .cta ⟨r.val, [2]⟩`: `gemm_kernel` CTA for `owner_rank == q`:
  executes `T.wait_eq(signal_buffer[r][q], 1, scope="sys", semantics="acquire")`
  (when `waitEnabled = true`), then loads `ag_buffer[r][q, 0..1]` and `B[r][0..1, 0]` and
  stores `C[r][q, 0]`.

## Kernel-Checked Results (Zero `#guard`-Only Claims)
1. **Positive (`fixedVariant`):** `agGemm_fixed_correct` proves unconditionally:
   `SoundLaunch`, `DRF`, fault freedom (`¬ Fault`), `Safe`, `Completes`,
   `CanCompleteFromEveryPrefix`, and `ImplementsAll` against signed S7.1
   `VeriTile.Dist.allGatherGemm` (every complete run stores `C[0] = [19, 43]`,
   `C[1] = [14, 30]`).
2. **Four single-change negative controls:**
   - `neg_origHostSignal_dataRace` (`signalMode := .plain`): models original
     `example_allgather_gemm_overlapped.py`'s `cuStreamWriteValue32` (`LIT-b09`), exhibiting
     a concrete S4 `DataRace` (`¬ DRF`) on `signal_buffer[0][1]`.
   - `neg_droppedWait_corrupts_output` (`waitEnabled := false`): a GEMM tile started before
     its chunk's ready flag completes with corrupt `C[0][1, 0] = 1188 ≠ 43 = allGatherGemm`.
   - `neg_relaxedSignal_dataRace` (`signalMode := .atomic .sys .relaxed`): relaxed signal
     store creates no `SyncEdge`, exhibiting a concrete `DataRace` (`¬ DRF`) on
     `ag_buffer[0][1, 0]`.
   - `neg_nonSymmetric_fault` (`symmetric := false`): 1-step cross-rank `Fault` (`¬ Safe`).
-/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Contract

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.TileScale.AllGatherGemm.Kernels

/-! ## 1. Agents, Addresses, and Protocol Variants -/

def otherRank (r : Fin 2) : Fin 2 := ⟨1 - r.val, by omega⟩

@[simp] theorem otherRank_otherRank (r : Fin 2) : otherRank (otherRank r) = r := by
  fin_cases r <;> rfl

theorem otherRank_ne (r : Fin 2) : otherRank r ≠ r := by
  fin_cases r <;> decide

def prodAgent (r : Fin 2) : Agent := .cta ⟨r.val, [0]⟩
def gemmLocalAgent (r : Fin 2) : Agent := .cta ⟨r.val, [1]⟩
def gemmRemoteAgent (r : Fin 2) : Agent := .cta ⟨r.val, [2]⟩

def agAddr (rank row k : Nat) : Addr := ⟨.global rank, "ag_buffer", row * 2 + k⟩
def bAddr (rank k : Nat) : Addr := ⟨.global rank, "B", k⟩
def sigAddr (rank src : Nat) : Addr := ⟨.global rank, "signal_buffer", src⟩
def cAddr (rank row : Nat) : Addr := ⟨.global rank, "C", row⟩

/-- Uninitialized sentinel for remote `ag_buffer` slots before pull copy completes. -/
def sentinelA : Nat := 99

/-- Uninitialized sentinel for `C` output cells before GEMM writes them. -/
def sentinelC : Nat := 777

/-- Protocol configuration for positive and single-change negative variants. -/
structure AGVariant where
  /-- Mode of signal publication on `signal_buffer[r][q]`:
  `.atomic .sys .release` in fixed variant; `.plain` in original (`cuStreamWriteValue32`,
  `LIT-b09`); `.atomic .sys .relaxed` in relaxed-store negative control. -/
  signalMode : Mode := .atomic .sys .release
  /-- Whether `gemmRemoteAgent` executes `T.wait_eq(signal_buffer[r][q], 1)` before reading
  `ag_buffer[r][q, :]`. -/
  waitEnabled : Bool := Bool.true
  /-- Symmetric heap accessibility across ranks (`false` faults on peer `T.get_block`). -/
  symmetric : Bool := Bool.true
  deriving DecidableEq, Repr

/-- Repaired overlapped pull variant (`example_allgather_gemm_overlapped_fixed.py`). -/
def fixedVariant : AGVariant := {}

/-- Negative control 1 (single change): original host `cuStreamWriteValue32` (`.plain`, `LIT-b09`). -/
def origHostSignalVariant : AGVariant := { signalMode := .plain }

/-- Negative control 2 (single change): GEMM tile started before its chunk's ready flag. -/
def droppedWaitVariant : AGVariant := { waitEnabled := Bool.false }

/-- Negative control 3 (single change): relaxed `T.st(sys, relaxed)` instead of `release`. -/
def relaxedSignalVariant : AGVariant := { signalMode := .atomic .sys .relaxed }

/-- Negative control 4 (single change): non-symmetric allocation (`symmetric = false`). -/
def nonSymmetricVariant : AGVariant := { symmetric := Bool.false }

/-! ## 2. Singleton-Event Program State & Launch Definition -/

inductive AGPC where
  | pLd0
  | pSt0 (a0 : Nat)
  | pLd1
  | pSt1 (a1 : Nat)
  | pSig
  | gWait
  | gLdA0
  | gLdA1 (a0 : Nat)
  | gLdB0 (a0 a1 : Nat)
  | gLdB1 (a0 a1 b0 : Nat)
  | gStC (acc : Nat)
  | done
  deriving DecidableEq, Repr

private def readNatD (v : Option MemCell) : Nat :=
  match v with
  | some c => (c.readAs .nat).getD 0
  | none => 0

@[simp] private theorem readNatD_of_nat (n : Nat) :
    readNatD (some (.of .nat n)) = n := rfl

private def sysAcq : Mode := .atomic .sys .acquire

private def stNat (a : Agent) (p : Addr) (m : Mode) (n : Nat) : Emission :=
  ⟨a, .access .store p m, .store (.of .nat n)⟩

private def ldPlain (a : Agent) (p : Addr) : Emission :=
  ⟨a, .access .load p .plain, .noValue⟩

private def waitEqOne (a : Agent) (p : Addr) : Emission :=
  ⟨a, .wait (.word p) .eq 1 sysAcq, .noValue⟩

/-- Singleton-event transitions for `prodAgent r` (`allgather_pull_producer_kernel`). -/
def prodNext (v : AGVariant) (r : Fin 2) : AGPC → Next AGPC
  | .pLd0 =>
    let q := otherRank r
    .emitGroup (ldPlain (prodAgent r) (agAddr q.val q.val 0)) []
      (fun vs => .pSt0 (readNatD (vs[0]?.join)))
  | .pSt0 a0 =>
    let q := otherRank r
    .emitGroup (stNat (prodAgent r) (agAddr r.val q.val 0) .plain a0) []
      (fun _ => .pLd1)
  | .pLd1 =>
    let q := otherRank r
    .emitGroup (ldPlain (prodAgent r) (agAddr q.val q.val 1)) []
      (fun vs => .pSt1 (readNatD (vs[0]?.join)))
  | .pSt1 a1 =>
    let q := otherRank r
    .emitGroup (stNat (prodAgent r) (agAddr r.val q.val 1) .plain a1) []
      (fun _ => .pSig)
  | .pSig =>
    let q := otherRank r
    .emitGroup (stNat (prodAgent r) (sigAddr r.val q.val) v.signalMode 1) []
      (fun _ => .done)
  | _ => .finish

/-- Singleton-event transitions for a GEMM tile CTA on rank `r` owning row `row`. -/
def gemmNext (a : Agent) (r row : Fin 2) : AGPC → Next AGPC
  | .gWait =>
    .emitGroup (waitEqOne a (sigAddr r.val row.val)) []
      (fun _ => .gLdA0)
  | .gLdA0 =>
    .emitGroup (ldPlain a (agAddr r.val row.val 0)) []
      (fun vs => .gLdA1 (readNatD (vs[0]?.join)))
  | .gLdA1 a0 =>
    .emitGroup (ldPlain a (agAddr r.val row.val 1)) []
      (fun vs => .gLdB0 a0 (readNatD (vs[0]?.join)))
  | .gLdB0 a0 a1 =>
    .emitGroup (ldPlain a (bAddr r.val 0)) []
      (fun vs => .gLdB1 a0 a1 (readNatD (vs[0]?.join)))
  | .gLdB1 a0 a1 b0 =>
    .emitGroup (ldPlain a (bAddr r.val 1)) []
      (fun vs => .gStC (a0 * b0 + a1 * readNatD (vs[0]?.join)))
  | .gStC acc =>
    .emitGroup (stNat a (cAddr r.val row.val) .plain acc) []
      (fun _ => .done)
  | _ => .finish

def agProgram (v : AGVariant) (a : Agent) : AgentProgram AGPC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match a with
    | .cta ⟨r, [0]⟩ =>
      if hr : r < 2 then prodNext v ⟨r, hr⟩ pc else .finish
    | .cta ⟨r, [1]⟩ =>
      if hr : r < 2 then gemmNext a ⟨r, hr⟩ ⟨r, hr⟩ pc else .finish
    | .cta ⟨r, [2]⟩ =>
      if hr : r < 2 then gemmNext a ⟨r, hr⟩ (otherRank ⟨r, hr⟩) pc else .finish
    | _ => .finish

def canonicalCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Two-rank TileScale `allgather_gemm` S4 launch (6 CTAs, `gridRank := 1`, `reach := .global`,
zero NVSHMEM transfers, singleton event groups). -/
def agGemmLaunch (v : AGVariant) : Launch AGPC where
  program := agProgram v
  start a :=
    match a with
    | .cta ⟨r, [0]⟩ => if r < 2 then some .pLd0 else none
    | .cta ⟨r, [1]⟩ => if r < 2 then some .gLdA0 else none
    | .cta ⟨r, [2]⟩ => if r < 2 then some (if v.waitEnabled then .gWait else .gLdA0) else none
    | _ => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-! ## 3. Initial State & Signed S7.1 `allGatherGemm` Postcondition -/

/-- Pre-launch state after host bootstrap (`A` local shards populated, remote `ag_buffer`
slots holding `sentinelA = 99`, `B` weights populated, `signal_buffer` cleared to `0`, `C`
holding `sentinelC = 777`). -/
def agInit : DistState :=
  let initCells : List (Addr × Nat) :=
    [ (agAddr 0 0 0, fixtureA 0 0), (agAddr 0 0 1, fixtureA 0 1),
      (agAddr 0 1 0, sentinelA),    (agAddr 0 1 1, sentinelA),
      (agAddr 1 0 0, sentinelA),    (agAddr 1 0 1, sentinelA),
      (agAddr 1 1 0, fixtureA 1 0), (agAddr 1 1 1, fixtureA 1 1),
      (bAddr 0 0, fixtureB 0 0), (bAddr 0 1, fixtureB 0 1),
      (bAddr 1 0, fixtureB 1 0), (bAddr 1 1, fixtureB 1 1),
      (sigAddr 0 0, 0), (sigAddr 0 1, 0),
      (sigAddr 1 0, 0), (sigAddr 1 1, 0),
      (cAddr 0 0, sentinelC), (cAddr 0 1, sentinelC),
      (cAddr 1 0, sentinelC), (cAddr 1 1, sentinelC) ]
  initCells.foldl (fun s c => s.putCell c.1 (.of .nat c.2)) (DistState.single default)

/-- Final postcondition: every rank `r` and row `q` holds `C[r][q, 0] = fixtureExpected r q`
(which equals signed S7.1 `VeriTile.Dist.allGatherGemm`), `ag_buffer[r][q, k] = fixtureA q k`,
and `signal_buffer[r][otherRank r] = 1`. -/
def agGemmPost (f : Config AGPC) : Prop :=
  (∀ r q : Fin 2, f.mem.cell (cAddr r.val q.val) = .of .nat (fixtureExpected r q)) ∧
  (∀ r q k : Fin 2, f.mem.cell (agAddr r.val q.val k.val) = .of .nat (fixtureA q k)) ∧
  (∀ r : Fin 2, f.mem.cell (sigAddr r.val (otherRank r).val) = .of .nat 1)

/-- Read the real-valued `C` output tensor out of a `DistState`. -/
noncomputable def cTensorOfState (s : DistState) : RankTensor 2 (TileIndex [2, 1]) :=
  fun r idx => ((s.cell (cAddr r.val idx.1.val)).readAs .nat |>.getD 0 : ℝ)

/-- `agGemmPost` directly implies exact equality of `cTensorOfState f.mem` with signed S7.1
`VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor` at every rank and row. -/
theorem agGemmPost_implies_allGatherGemm {f : Config AGPC} (h : agGemmPost f)
    (r q : Fin 2) :
    cTensorOfState f.mem r (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit) =
      VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor r
        (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit) := by
  rw [fixture_matches_allGatherGemm]
  have hval := h.1 r q
  have hfin : (finProdFinEquiv (q, (0 : Fin 1))).val = q.val := by
    fin_cases q <;> rfl
  simp only [cTensorOfState, hfin]
  rw [hval]
  simp [MemCell.readAs, MemCell.of]

/-! ## 4. SoundLaunch (Unconditional for Every `AGVariant`) -/

private theorem agProgram_next_actor {v : AGVariant} {a : Agent} {pc : AGPC} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → AGPC}
    (hn : (agProgram v a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧
    (∃ r : Fin 2, a = prodAgent r ∨ a = gemmLocalAgent r ∨ a = gemmRemoteAgent r) := by
  simp only [agProgram] at hn
  match a with
  | .cta ⟨r, [0]⟩ =>
    by_cases hr : r < 2
    · simp only [hr, ↓reduceDIte, prodNext] at hn
      cases pc <;> simp only at hn <;> cases hn <;> exact ⟨rfl, rfl, ⟨⟨r, hr⟩, .inl rfl⟩⟩
    · simp [hr] at hn
  | .cta ⟨r, [1]⟩ =>
    by_cases hr : r < 2
    · simp only [hr, ↓reduceDIte, gemmNext] at hn
      cases pc <;> simp only at hn <;> cases hn <;> exact ⟨rfl, rfl, ⟨⟨r, hr⟩, .inr (.inl rfl)⟩⟩
    · simp [hr] at hn
  | .cta ⟨r, [2]⟩ =>
    by_cases hr : r < 2
    · simp only [hr, ↓reduceDIte, gemmNext] at hn
      cases pc <;> simp only at hn <;> cases hn <;> exact ⟨rfl, rfl, ⟨⟨r, hr⟩, .inr (.inr rfl)⟩⟩
    · simp [hr] at hn
  | .rank _ | .cta ⟨_, []⟩ | .cta ⟨_, [_, _]⟩ | .cta ⟨_, _ :: _ :: _ :: _⟩
  | .group .. | .thread .. => simp at hn
  | .cta ⟨_, [_ + 3]⟩ => simp at hn

private theorem agProgram_no_barriers {v : AGVariant} {a : Agent} {pc : AGPC} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → AGPC}
    (hn : (agProgram v a).next pc σ = .emitGroup h t k) :
    (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ c, h.event.bump?.map Bump.counter = some c → ¬ c.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) := by
  simp only [agProgram] at hn
  match a with
  | .cta ⟨r, [0]⟩ =>
    by_cases hr : r < 2
    · simp only [hr, ↓reduceDIte, prodNext] at hn
      cases pc <;> simp only at hn <;> cases hn <;>
        exact ⟨(fun _ e => by cases e),
               (fun c hc => by simp [Event.bump?, ldPlain, stNat] at hc),
               (fun _ _ _ _ e => by cases e)⟩
    · simp [hr] at hn
  | .cta ⟨r, [1]⟩ =>
    by_cases hr : r < 2
    · simp only [hr, ↓reduceDIte, gemmNext] at hn
      cases pc <;> simp only at hn <;> cases hn <;>
        exact ⟨(fun _ e => by cases e),
               (fun c hc => by simp [Event.bump?, ldPlain, stNat, waitEqOne] at hc),
               (fun c _ _ _ e => by cases e <;> simp [Counter.IsBarrier])⟩
    · simp [hr] at hn
  | .cta ⟨r, [2]⟩ =>
    by_cases hr : r < 2
    · simp only [hr, ↓reduceDIte, gemmNext] at hn
      cases pc <;> simp only at hn <;> cases hn <;>
        exact ⟨(fun _ e => by cases e),
               (fun c hc => by simp [Event.bump?, ldPlain, stNat, waitEqOne] at hc),
               (fun c _ _ _ e => by cases e <;> simp [Counter.IsBarrier])⟩
    · simp [hr] at hn
  | .rank _ | .cta ⟨_, []⟩ | .cta ⟨_, [_, _]⟩ | .cta ⟨_, _ :: _ :: _ :: _⟩
  | .group .. | .thread .. => simp at hn
  | .cta ⟨_, [_ + 3]⟩ => simp at hn

private structure StructuralInv (v : AGVariant) (f : Config AGPC) : Prop where
  pending_empty : f.pending = []
  pc_ctas : ∀ a cur, f.pc a = some cur →
    (∃ r : Fin 2, a = prodAgent r ∨ a = gemmLocalAgent r ∨ a = gemmRemoteAgent r) ∧
    (∀ h t k, cur = .waiting h t k →
      t = [] ∧ h.actor = a ∧
      (∀ tr, h.event ≠ .initiate tr) ∧
      (∀ c, h.event.bump?.map Bump.counter = some c → ¬ c.IsBarrier) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier))
  hist_ok : ∀ x ∈ f.history,
    (∀ a, x.program? = some a → x.owner = a ∧ ∃ c, a = .cta c) ∧
    (∀ a tr, x.event? ≠ some (a, .initiate tr)) ∧
    (∀ c, (x.event?.map Prod.snd >>= Event.bump?).map Bump.counter = some c → ¬ c.IsBarrier) ∧
    (∀ c cmp n m, x.event?.map Prod.snd = some (.wait c cmp n m) → ¬ c.IsBarrier)

private theorem structuralInv_initial (v : AGVariant) (s : DistState) :
    StructuralInv v ((agGemmLaunch v).initial s) where
  pending_empty := rfl
  pc_ctas a cur hpc := by
    simp only [Launch.initial, agGemmLaunch] at hpc
    match a with
    | .cta ⟨r, [0]⟩ =>
      by_cases hr : r < 2
      · simp [hr] at hpc; subst hpc
        exact ⟨⟨⟨r, hr⟩, .inl rfl⟩, fun _ _ _ h => by cases h⟩
      · simp [hr] at hpc
    | .cta ⟨r, [1]⟩ =>
      by_cases hr : r < 2
      · simp [hr] at hpc; subst hpc
        exact ⟨⟨⟨r, hr⟩, .inr (.inl rfl)⟩, fun _ _ _ h => by cases h⟩
      · simp [hr] at hpc
    | .cta ⟨r, [2]⟩ =>
      by_cases hr : r < 2
      · simp [hr] at hpc; subst hpc
        exact ⟨⟨⟨r, hr⟩, .inr (.inr rfl)⟩, fun _ _ _ h => by cases h⟩
      · simp [hr] at hpc
    | .rank _ | .cta ⟨_, []⟩ | .cta ⟨_, [_, _]⟩ | .cta ⟨_, _ :: _ :: _ :: _⟩
    | .group .. | .thread .. => simp at hpc
    | .cta ⟨_, [_ + 3]⟩ => simp at hpc
  hist_ok _ hx := by cases hx

private theorem structuralInv_step {v : AGVariant} {c c' : Config AGPC} {ch : Choice}
    (inv : StructuralInv v c) (st : step (agGemmLaunch v) c ch c') :
    StructuralInv v c' := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have ⟨hctas, _⟩ := inv.pc_ctas a (.ready pc) atPC
    refine ⟨inv.pending_empty, ?_, ?_⟩
    · intro b cur hcur
      by_cases hba : b = a
      · subst hba
        dsimp only at hcur
        rw [Function.update_self] at hcur
        cases hn : (agProgram v b).next pc c.mem with
        | finish => simp [agGemmLaunch, hn, Next.cursor] at hcur
        | emitGroup h t k =>
          simp [agGemmLaunch, hn, Next.cursor] at hcur
          subst hcur
          have ⟨ht, hact, hctas'⟩ := agProgram_next_actor hn
          have hnob := agProgram_no_barriers hn
          exact ⟨hctas', fun h' t' k' heq => by
            cases heq; exact ⟨ht, hact, hnob.1, hnob.2.1, hnob.2.2⟩⟩
      · dsimp only at hcur
        rw [Function.update_of_ne hba] at hcur
        exact inv.pc_ctas b cur hcur
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.hist_ok x hx
      · simp only [List.mem_singleton] at hx; subst hx
        refine ⟨fun b hb => ?_, fun _ _ h => by simp [Occurrence.event?] at h,
          fun _ hc => by simp [Occurrence.event?] at hc,
          fun _ _ _ _ hw => by simp [Occurrence.event?] at hw⟩
        simp [Occurrence.program?] at hb; subst hb
        rcases hctas with ⟨r, rfl | rfl | rfl⟩ <;> exact ⟨rfl, _, rfl⟩
  | @fire a h t k final values atPC owned events =>
    have ⟨hctas, hwait⟩ := inv.pc_ctas a (.waiting h t k) atPC
    have ⟨ht, hact, hnoinit, hnobump, hnowait⟩ := hwait h t k rfl
    subst ht
    cases events with
    | cons _ _ _ hfire hnil =>
      cases hnil
      refine ⟨?_, ?_, ?_⟩
      · cases hfire with
        | initiate _ _ _ => exact absurd rfl (hnoinit _)
        | load | store | update | fence | wait | bump | discardAdd => exact inv.pending_empty
      · intro b cur hcur
        by_cases hba : b = a
        · subst hba
          dsimp only at hcur
          rw [Function.update_self] at hcur
          cases hcur
          exact ⟨hctas, fun _ _ _ e => by cases e⟩
        · dsimp only at hcur
          rw [Function.update_of_ne hba] at hcur
          exact inv.pc_ctas b cur hcur
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact inv.hist_ok x hx
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun b hb => ?_, fun _ tr hev => ?_, fun c hc => ?_, fun c cmp n m hw => ?_⟩
          · simp [Occurrence.program?] at hb; subst hb
            rcases hctas with ⟨r, rfl | rfl | rfl⟩ <;> exact ⟨hact, _, rfl⟩
          · simp [Occurrence.event?] at hev
            exact hnoinit tr hev.2
          · simp only [Occurrence.event?, Option.map_some] at hc
            exact hnobump c hc
          · simp [Occurrence.event?] at hw
            exact hnowait c cmp n m hw
  | deliver hout _ _ _ _ _ _ =>
    rw [inv.pending_empty] at hout
    simp at hout

private theorem structuralInv_run {v : AGVariant} {s : DistState} {sched : Schedule}
    {f : Config AGPC} (hrun : Run (agGemmLaunch v) ((agGemmLaunch v).initial s) sched f) :
    StructuralInv v f := by
  suffices ∀ {c f : Config AGPC} {sched : Schedule},
      StructuralInv v c → Run (agGemmLaunch v) c sched f → StructuralInv v f from
    this (structuralInv_initial v s) hrun
  intro c f sched hinv hrun
  induction hrun with
  | nil => exact hinv
  | cons st _ ih => exact ih (structuralInv_step hinv st)

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem agGemm_soundLaunch (v : AGVariant) : SoundLaunch (agGemmLaunch v) where
  localNext a pc _ _ _ := fun _ => rfl
  footprints a pc := by
    refine ⟨?_, ?_, ?_⟩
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
  pidLength a c hs hcta := by
    match a with
    | .cta ⟨r, [0]⟩ | .cta ⟨r, [1]⟩ | .cta ⟨r, [2]⟩ =>
      simp [Agent.cta?] at hcta
      subst hcta
      rfl
    | .rank _ | .cta ⟨_, []⟩ | .cta ⟨_, [_, _]⟩ | .cta ⟨_, _ :: _ :: _ :: _⟩
    | .group .. | .thread .. => simp [agGemmLaunch] at hs
    | .cta ⟨_, [_ + 3]⟩ => simp [agGemmLaunch] at hs
  groups a pc s h t k hn := by
    have ⟨ht, hact, _⟩ := agProgram_next_actor hn
    subst ht
    refine ⟨.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx; subst hx
    rw [hact]
    exact agent_within_refl a
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have hinv := structuralInv_run hrun
    have ⟨hox, _⟩ := (hinv.hist_ok x hx).1 a hpx
    have ⟨hoy, _⟩ := (hinv.hist_ok y hy).1 a hpy
    rw [hox, hoy]
    exact .inl (agent_within_refl a)
  uniqueThreadPath s sched f hrun x hx y _ c g t hox _ a _ hpx _ := by
    have hinv := structuralInv_run hrun
    have ⟨hx1, ⟨cta, hcta⟩⟩ := (hinv.hist_ok x hx).1 a hpx
    rw [hox, hcta] at hx1
    cases hx1
  rosters s sched f hrun := by
    have hinv := structuralInv_run hrun
    intro pre x post htr c hbar
    have hxmem : x ∈ f.trace := by rw [htr]; simp
    simp only [Machine.trace, List.mem_filterMap] at hxmem
    obtain ⟨o, ho, hev⟩ := hxmem
    refine ⟨?_, ?_⟩
    · intro b hb hbc
      exfalso
      exact (hinv.hist_ok o ho).2.2.1 c (by simp [hev, hb, hbc]) hbar
    · intro cmp n m _ hw _
      exfalso
      exact (hinv.hist_ok o ho).2.2.2 c cmp n m (by simp [hev, hw]) hbar

/-! ## 5. Exact Inductive Invariant, Fault Freedom, DRF, and `ImplementsAll` (`fixedVariant`) -/

private theorem agInit_ag_own (r k : Fin 2) :
    agInit.cell (agAddr r.val r.val k.val) = .of .nat (fixtureA r k) := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem agInit_b (r k : Fin 2) :
    agInit.cell (bAddr r.val k.val) = .of .nat (fixtureB r k) := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem agInit_sig (r q : Fin 2) :
    agInit.cell (sigAddr r.val q.val) = .of .nat 0 := by
  fin_cases r <;> fin_cases q <;> rfl

private theorem fixtureExpected_eq (r q : Fin 2) :
    fixtureA q 0 * fixtureB r 0 + fixtureA q 1 * fixtureB r 1 = fixtureExpected r q := by
  fin_cases r <;> fin_cases q <;> decide

private theorem prodAgent_ne_local (r1 r2 : Fin 2) : prodAgent r1 ≠ gemmLocalAgent r2 := by
  fin_cases r1 <;> fin_cases r2 <;> decide
private theorem prodAgent_ne_remote (r1 r2 : Fin 2) : prodAgent r1 ≠ gemmRemoteAgent r2 := by
  fin_cases r1 <;> fin_cases r2 <;> decide
private theorem local_ne_remote (r1 r2 : Fin 2) : gemmLocalAgent r1 ≠ gemmRemoteAgent r2 := by
  fin_cases r1 <;> fin_cases r2 <;> decide
private theorem prodAgent_inj {r1 r2 : Fin 2} (h : prodAgent r1 = prodAgent r2) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> first | rfl | cases h
private theorem localAgent_inj {r1 r2 : Fin 2} (h : gemmLocalAgent r1 = gemmLocalAgent r2) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> first | rfl | cases h
private theorem remoteAgent_inj {r1 r2 : Fin 2} (h : gemmRemoteAgent r1 = gemmRemoteAgent r2) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> first | rfl | cases h

private theorem agAddr_ne_own_remote (r1 k1 r2 k2 : Fin 2) :
    agAddr r1.val r1.val k1.val ≠ agAddr r2.val (otherRank r2).val k2.val := by
  fin_cases r1 <;> fin_cases k1 <;> fin_cases r2 <;> fin_cases k2 <;> decide

private theorem agAddr_ne_own_remote0 (r1 k1 r2 : Fin 2) :
    agAddr r1.val r1.val k1.val ≠ agAddr r2.val (otherRank r2).val 0 :=
  agAddr_ne_own_remote r1 k1 r2 0

private theorem agAddr_ne_own_remote1 (r1 k1 r2 : Fin 2) :
    agAddr r1.val r1.val k1.val ≠ agAddr r2.val (otherRank r2).val 1 :=
  agAddr_ne_own_remote r1 k1 r2 1

private theorem agAddr_ne_remote_ranks {r1 r2 : Fin 2} (k1 k2 : Fin 2) (hne : r1 ≠ r2) :
    agAddr r1.val (otherRank r1).val k1.val ≠ agAddr r2.val (otherRank r2).val k2.val := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases k1 <;> fin_cases k2 <;> first | contradiction | decide

private theorem agAddr_ne_remote_ranks00 {r1 r2 : Fin 2} (hne : r1 ≠ r2) :
    agAddr r1.val (otherRank r1).val 0 ≠ agAddr r2.val (otherRank r2).val 0 :=
  agAddr_ne_remote_ranks 0 0 hne

private theorem agAddr_ne_remote_ranks10 {r1 r2 : Fin 2} (hne : r1 ≠ r2) :
    agAddr r1.val (otherRank r1).val 1 ≠ agAddr r2.val (otherRank r2).val 0 :=
  agAddr_ne_remote_ranks 1 0 hne

private theorem agAddr_ne_remote_ranks11 {r1 r2 : Fin 2} (hne : r1 ≠ r2) :
    agAddr r1.val (otherRank r1).val 1 ≠ agAddr r2.val (otherRank r2).val 1 :=
  agAddr_ne_remote_ranks 1 1 hne

private theorem sigAddr_ne_of_ne {r1 r2 : Fin 2} (hne : r1 ≠ r2) :
    sigAddr r1.val (otherRank r1).val ≠ sigAddr r2.val (otherRank r2).val := by
  fin_cases r1 <;> fin_cases r2 <;> first | exact absurd rfl hne | decide

private theorem agAddr_ne_b (r1 row1 k1 r2 k2 : Nat) : agAddr r1 row1 k1 ≠ bAddr r2 k2 := by
  intro h; have hreg := congrArg Addr.region h; simp [agAddr, bAddr] at hreg
private theorem agAddr_ne_sig (r1 row1 k1 r2 s2 : Nat) : agAddr r1 row1 k1 ≠ sigAddr r2 s2 := by
  intro h; have hreg := congrArg Addr.region h; simp [agAddr, sigAddr] at hreg
private theorem agAddr_ne_c (r1 row1 k1 r2 row2 : Nat) : agAddr r1 row1 k1 ≠ cAddr r2 row2 := by
  intro h; have hreg := congrArg Addr.region h; simp [agAddr, cAddr] at hreg
private theorem bAddr_ne_sig (r1 k1 r2 s2 : Nat) : bAddr r1 k1 ≠ sigAddr r2 s2 := by
  intro h; have hreg := congrArg Addr.region h; simp [bAddr, sigAddr] at hreg
private theorem bAddr_ne_c (r1 k1 r2 row2 : Nat) : bAddr r1 k1 ≠ cAddr r2 row2 := by
  intro h; have hreg := congrArg Addr.region h; simp [bAddr, cAddr] at hreg
private theorem sigAddr_ne_c (r1 s1 r2 row2 : Nat) : sigAddr r1 s1 ≠ cAddr r2 row2 := by
  intro h; have hreg := congrArg Addr.region h; simp [sigAddr, cAddr] at hreg

/-- Exact discrete stage of `prodAgent r` (0..11):
- `2*k` = `.ready` at step `k`
- `2*k+1` = `.waiting` at step `k`
- `10` = `.ready .done`, `11` = `none` (finished). -/
private def prodCursor (r : Fin 2) : Fin 12 → Option (Cursor AGPC)
  | ⟨0, _⟩  => some (.ready .pLd0)
  | ⟨1, _⟩  => (prodNext fixedVariant r .pLd0).cursor
  | ⟨2, _⟩  => some (.ready (.pSt0 (fixtureA (otherRank r) 0)))
  | ⟨3, _⟩  => (prodNext fixedVariant r (.pSt0 (fixtureA (otherRank r) 0))).cursor
  | ⟨4, _⟩  => some (.ready .pLd1)
  | ⟨5, _⟩  => (prodNext fixedVariant r .pLd1).cursor
  | ⟨6, _⟩  => some (.ready (.pSt1 (fixtureA (otherRank r) 1)))
  | ⟨7, _⟩  => (prodNext fixedVariant r (.pSt1 (fixtureA (otherRank r) 1))).cursor
  | ⟨8, _⟩  => some (.ready .pSig)
  | ⟨9, _⟩  => (prodNext fixedVariant r .pSig).cursor
  | ⟨10, _⟩ => some (.ready .done)
  | ⟨11, _⟩ => none

/-- Exact discrete stage of `gemmLocalAgent r` (0..11). -/
private def localCursor (r : Fin 2) : Fin 12 → Option (Cursor AGPC)
  | ⟨0, _⟩  => some (.ready .gLdA0)
  | ⟨1, _⟩  => (gemmNext (gemmLocalAgent r) r r .gLdA0).cursor
  | ⟨2, _⟩  => some (.ready (.gLdA1 (fixtureA r 0)))
  | ⟨3, _⟩  => (gemmNext (gemmLocalAgent r) r r (.gLdA1 (fixtureA r 0))).cursor
  | ⟨4, _⟩  => some (.ready (.gLdB0 (fixtureA r 0) (fixtureA r 1)))
  | ⟨5, _⟩  => (gemmNext (gemmLocalAgent r) r r (.gLdB0 (fixtureA r 0) (fixtureA r 1))).cursor
  | ⟨6, _⟩  => some (.ready (.gLdB1 (fixtureA r 0) (fixtureA r 1) (fixtureB r 0)))
  | ⟨7, _⟩  => (gemmNext (gemmLocalAgent r) r r (.gLdB1 (fixtureA r 0) (fixtureA r 1) (fixtureB r 0))).cursor
  | ⟨8, _⟩  => some (.ready (.gStC (fixtureExpected r r)))
  | ⟨9, _⟩  => (gemmNext (gemmLocalAgent r) r r (.gStC (fixtureExpected r r))).cursor
  | ⟨10, _⟩ => some (.ready .done)
  | ⟨11, _⟩ => none

/-- Exact discrete stage of `gemmRemoteAgent r` (0..13):
stages `0, 1` are before/at `T.wait_eq`; stages `2..13` are after `T.wait_eq` fired. -/
private def remoteCursor (r : Fin 2) : Fin 14 → Option (Cursor AGPC)
  | ⟨0, _⟩  => some (.ready .gWait)
  | ⟨1, _⟩  => (gemmNext (gemmRemoteAgent r) r (otherRank r) .gWait).cursor
  | ⟨2, _⟩  => some (.ready .gLdA0)
  | ⟨3, _⟩  => (gemmNext (gemmRemoteAgent r) r (otherRank r) .gLdA0).cursor
  | ⟨4, _⟩  => some (.ready (.gLdA1 (fixtureA (otherRank r) 0)))
  | ⟨5, _⟩  => (gemmNext (gemmRemoteAgent r) r (otherRank r) (.gLdA1 (fixtureA (otherRank r) 0))).cursor
  | ⟨6, _⟩  => some (.ready (.gLdB0 (fixtureA (otherRank r) 0) (fixtureA (otherRank r) 1)))
  | ⟨7, _⟩  => (gemmNext (gemmRemoteAgent r) r (otherRank r) (.gLdB0 (fixtureA (otherRank r) 0) (fixtureA (otherRank r) 1))).cursor
  | ⟨8, _⟩  => some (.ready (.gLdB1 (fixtureA (otherRank r) 0) (fixtureA (otherRank r) 1) (fixtureB r 0)))
  | ⟨9, _⟩  => (gemmNext (gemmRemoteAgent r) r (otherRank r) (.gLdB1 (fixtureA (otherRank r) 0) (fixtureA (otherRank r) 1) (fixtureB r 0))).cursor
  | ⟨10, _⟩ => some (.ready (.gStC (fixtureExpected r (otherRank r))))
  | ⟨11, _⟩ => (gemmNext (gemmRemoteAgent r) r (otherRank r) (.gStC (fixtureExpected r (otherRank r)))).cursor
  | ⟨12, _⟩ => some (.ready .done)
  | ⟨13, _⟩ => none

/-- Exact inductive invariant on reachable configurations of `agGemmLaunch fixedVariant`. -/
private structure FixedInv (f : Config AGPC) where
  pending_empty : f.pending = []
  pStage : Fin 2 → Fin 12
  lStage : Fin 2 → Fin 12
  rStage : Fin 2 → Fin 14
  pc_prod : ∀ r, f.pc (prodAgent r) = prodCursor r (pStage r)
  pc_local : ∀ r, f.pc (gemmLocalAgent r) = localCursor r (lStage r)
  pc_remote : ∀ r, f.pc (gemmRemoteAgent r) = remoteCursor r (rStage r)
  pc_other : ∀ a,
    (∀ r : Fin 2, a ≠ prodAgent r ∧ a ≠ gemmLocalAgent r ∧ a ≠ gemmRemoteAgent r) →
    f.pc a = none
  -- Memory invariants
  own_a : ∀ r k : Fin 2, f.mem.cell (agAddr r.val r.val k.val) = .of .nat (fixtureA r k)
  b_const : ∀ r k : Fin 2, f.mem.cell (bAddr r.val k.val) = .of .nat (fixtureB r k)
  rem_a0 : ∀ r : Fin 2, 4 ≤ (pStage r).val →
    f.mem.cell (agAddr r.val (otherRank r).val 0) = .of .nat (fixtureA (otherRank r) 0)
  rem_a1 : ∀ r : Fin 2, 8 ≤ (pStage r).val →
    f.mem.cell (agAddr r.val (otherRank r).val 1) = .of .nat (fixtureA (otherRank r) 1)
  sig_val : ∀ r : Fin 2,
    f.mem.cell (sigAddr r.val (otherRank r).val) =
      .of .nat (if 10 ≤ (pStage r).val then 1 else 0)
  c_local : ∀ r : Fin 2, 10 ≤ (lStage r).val →
    f.mem.cell (cAddr r.val r.val) = .of .nat (fixtureExpected r r)
  c_remote : ∀ r : Fin 2, 12 ≤ (rStage r).val →
    f.mem.cell (cAddr r.val (otherRank r).val) = .of .nat (fixtureExpected r (otherRank r))
  -- Synchronization ordering invariants
  wait_needs_sig : ∀ r : Fin 2, 2 ≤ (rStage r).val → 10 ≤ (pStage r).val
  -- Exact history invariants for DRF
  hist_access : ∀ (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode),
    f.history[i]? = some x → x.access p k m →
    ((∃ r : Fin 2, x.program? = some (prodAgent r) ∧ x.owner = prodAgent r ∧
      ((p = agAddr (otherRank r).val (otherRank r).val 0 ∧ k = .load ∧ m = .plain) ∨
       (p = agAddr r.val (otherRank r).val 0 ∧ k = .store ∧ m = .plain) ∨
       (p = agAddr (otherRank r).val (otherRank r).val 1 ∧ k = .load ∧ m = .plain) ∨
       (p = agAddr r.val (otherRank r).val 1 ∧ k = .store ∧ m = .plain) ∨
       (p = sigAddr r.val (otherRank r).val ∧ k = .store ∧ m = .atomic .sys .release))) ∨
     (∃ r : Fin 2, x.program? = some (gemmLocalAgent r) ∧ x.owner = gemmLocalAgent r ∧
      ((p = agAddr r.val r.val 0 ∧ k = .load ∧ m = .plain) ∨
       (p = agAddr r.val r.val 1 ∧ k = .load ∧ m = .plain) ∨
       (p = bAddr r.val 0 ∧ k = .load ∧ m = .plain) ∨
       (p = bAddr r.val 1 ∧ k = .load ∧ m = .plain) ∨
       (p = cAddr r.val r.val ∧ k = .store ∧ m = .plain))) ∨
     (∃ r : Fin 2, x.program? = some (gemmRemoteAgent r) ∧ x.owner = gemmRemoteAgent r ∧
      ((p = sigAddr r.val (otherRank r).val ∧ k = .load ∧ m = sysAcq) ∨
       (p = agAddr r.val (otherRank r).val 0 ∧ k = .load ∧ m = .plain) ∨
       (p = agAddr r.val (otherRank r).val 1 ∧ k = .load ∧ m = .plain) ∨
       (p = bAddr r.val 0 ∧ k = .load ∧ m = .plain) ∨
       (p = bAddr r.val 1 ∧ k = .load ∧ m = .plain) ∨
       (p = cAddr r.val (otherRank r).val ∧ k = .store ∧ m = .plain))))
  -- Unique producer signal occurrence when `10 ≤ pStage r`
  sig_idx : ∀ r : Fin 2, 10 ≤ (pStage r).val →
    ∃ s,
      (f.history[s]? >>= Occurrence.event?) =
        some (prodAgent r, .access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .release)) ∧
      (f.history[s]? >>= Occurrence.program?) = some (prodAgent r) ∧
      (∀ (i : Nat) (x : Occurrence), f.history[i]? = some x → x.program? = some (prodAgent r) →
        (∃ p k m, x.access p k m) → i ≤ s) ∧
      (∀ (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode),
        f.history[i]? = some x → x.access p k m →
        p = sigAddr r.val (otherRank r).val → k.writes = Bool.true → i = s)
  -- Consumer wait occurrence when `2 ≤ rStage r`
  wait_idx : ∀ r : Fin 2, 2 ≤ (rStage r).val →
    ∃ s w, s < w ∧
      (f.history[s]? >>= Occurrence.event?) =
        some (prodAgent r, .access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .release)) ∧
      (f.history[s]? >>= Occurrence.program?) = some (prodAgent r) ∧
      (f.history[w]? >>= Occurrence.event?) =
        some (gemmRemoteAgent r, .wait (.word (sigAddr r.val (otherRank r).val)) .eq 1 sysAcq) ∧
      (f.history[w]? >>= Occurrence.program?) = some (gemmRemoteAgent r) ∧
      (∀ (i : Nat) (x : Occurrence), f.history[i]? = some x → x.program? = some (gemmRemoteAgent r) →
        (∃ p k m, x.access p k m) → w ≤ i)
  -- No signal write before `10 ≤ pStage r`; no remote GEMM access before `2 ≤ rStage r`
  no_sig_before : ∀ r : Fin 2, (pStage r).val < 10 →
    ∀ (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode),
      f.history[i]? = some x → x.access p k m →
      p = sigAddr r.val (otherRank r).val → k.writes ≠ Bool.true
  no_rem_before : ∀ r : Fin 2, (rStage r).val < 2 →
    ∀ (i : Nat) (x : Occurrence), f.history[i]? = some x → x.program? = some (gemmRemoteAgent r) →
      ¬ (∃ p k m, x.access p k m)

private theorem FixedInv.own_a0 {f : Config AGPC} (inv : FixedInv f) (r : Fin 2) :
    f.mem.cell (agAddr r.val r.val 0) = .of .nat (fixtureA r 0) := inv.own_a r 0
private theorem FixedInv.own_a1 {f : Config AGPC} (inv : FixedInv f) (r : Fin 2) :
    f.mem.cell (agAddr r.val r.val 1) = .of .nat (fixtureA r 1) := inv.own_a r 1
private theorem FixedInv.b0 {f : Config AGPC} (inv : FixedInv f) (r : Fin 2) :
    f.mem.cell (bAddr r.val 0) = .of .nat (fixtureB r 0) := inv.b_const r 0
private theorem FixedInv.b1 {f : Config AGPC} (inv : FixedInv f) (r : Fin 2) :
    f.mem.cell (bAddr r.val 1) = .of .nat (fixtureB r 1) := inv.b_const r 1

private theorem fixedInv_initial : Nonempty (FixedInv ((agGemmLaunch fixedVariant).initial agInit)) :=
  ⟨{
    pending_empty := rfl
    pStage _ := ⟨0, by decide⟩
    lStage _ := ⟨0, by decide⟩
    rStage _ := ⟨0, by decide⟩
    pc_prod r := by fin_cases r <;> rfl
    pc_local r := by fin_cases r <;> rfl
    pc_remote r := by fin_cases r <;> rfl
    pc_other a hne := by
      match a with
      | .cta ⟨0, [0]⟩ => exact absurd rfl (hne 0).1
      | .cta ⟨1, [0]⟩ => exact absurd rfl (hne 1).1
      | .cta ⟨0, [1]⟩ => exact absurd rfl (hne 0).2.1
      | .cta ⟨1, [1]⟩ => exact absurd rfl (hne 1).2.1
      | .cta ⟨0, [2]⟩ => exact absurd rfl (hne 0).2.2
      | .cta ⟨1, [2]⟩ => exact absurd rfl (hne 1).2.2
      | .cta ⟨n + 2, [0]⟩ | .cta ⟨n + 2, [1]⟩ | .cta ⟨n + 2, [2]⟩ =>
        simp [Launch.initial, agGemmLaunch]
      | .rank _ | .cta ⟨_, []⟩ | .cta ⟨_, [_, _]⟩ | .cta ⟨_, _ :: _ :: _ :: _⟩
      | .group .. | .thread .. | .cta ⟨_, [_ + 3]⟩ =>
        simp [Launch.initial, agGemmLaunch]
    own_a := agInit_ag_own
    b_const := agInit_b
    rem_a0 _ h := by simp at h
    rem_a1 _ h := by simp at h
    sig_val r := by simpa using agInit_sig r (otherRank r)
    c_local _ h := by simp at h
    c_remote _ h := by simp at h
    wait_needs_sig _ h := by simp at h
    hist_access _ _ _ _ _ h := by simp [Launch.initial] at h
    sig_idx _ h := by simp at h
    wait_idx _ h := by simp at h
    no_sig_before _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
    no_rem_before _ _ _ _ h := by simp [Launch.initial] at h
  }⟩

private theorem getElem?_append_one {α : Type*} {xs : List α} {y : α} {i : Nat} {z : α}
    (h : (xs ++ [y])[i]? = some z) :
    (i < xs.length ∧ xs[i]? = some z) ∨ (i = xs.length ∧ z = y) := by
  by_cases hlt : i < xs.length
  · rw [List.getElem?_append_left hlt] at h
    exact .inl ⟨hlt, h⟩
  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at h
    have hi : i - xs.length = 0 := by
      by_contra hne
      have hge : 1 ≤ i - xs.length := by omega
      simp [List.getElem?_eq_none (show ([y] : List α).length ≤ i - xs.length by simpa using hge)] at h
    have heq : i = xs.length := by omega
    subst heq
    simp at h
    exact .inr ⟨rfl, h.symm⟩

private theorem getElem?_append_left_some {α : Type*} {xs : List α} {y : α} {i : Nat} {z : α}
    (h : xs[i]? = some z) : (xs ++ [y])[i]? = some z := by
  have hlt : i < xs.length := (List.getElem?_eq_some_iff.mp h).1
  rw [List.getElem?_append_left hlt, h]

private theorem bind_append_left {α β : Type} {xs : List α} {y : α} {i : Nat}
    {f : α → Option β} {z : β} (h : (xs[i]? >>= f) = some z) :
    ((xs ++ [y])[i]? >>= f) = some z := by
  obtain ⟨x, hx, hfx⟩ := Option.bind_eq_some_iff.mp h
  rw [getElem?_append_left_some hx]
  exact hfx

private theorem segment_no_access (a : Agent) (p : Addr) (k : AccessKind) (m : Mode) :
    ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem hist_lt_len {xs : List Occurrence} {i : Nat} {x : Occurrence}
    (h : xs[i]? = some x) : i < xs.length :=
  (List.getElem?_eq_some_iff.mp h).1

private theorem fixedInv_step {c c' : Config AGPC} {ch : Choice}
    (hinv : Nonempty (FixedInv c)) (st : step (agGemmLaunch fixedVariant) c ch c') :
    Nonempty (FixedInv c') := by
  obtain ⟨inv⟩ := hinv
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have hmem : mem = c.mem := by
      simp only [agGemmLaunch, agProgram] at code
      subst code
      simp at success
      exact success.symm
    subst hmem
    have hreads : seg.reads c.mem = ∅ := by
      simp only [agGemmLaunch, agProgram] at code; subst code; rfl
    have hwrites : seg.writes c.mem = ∅ := by
      simp only [agGemmLaunch, agProgram] at code; subst code; rfl
    -- Classify which of the 6 CTAs took the segment step
    by_cases hp0 : a = prodAgent 0
    · subst hp0
      have hpc := inv.pc_prod 0; rw [atPC] at hpc
      rcases hst : inv.pStage 0 with ⟨k, hk⟩
      rw [hst] at hpc
      have hnew : Function.update c.pc (prodAgent 0) (((agGemmLaunch fixedVariant).program (prodAgent 0)).next pc c.mem).cursor (prodAgent 0) =
          prodCursor 0 ⟨k + 1, by
            match k with
            | 0 | 2 | 4 | 6 | 8 | 10 => omega
            | 1 | 3 | 5 | 7 | 9 | 11 => simp [prodCursor, prodNext, Next.cursor] at hpc⟩ := by
        dsimp only; rw [Function.update_self]
        match k with
        | 0 => simp [prodCursor] at hpc; cases hpc; rfl
        | 2 => simp [prodCursor] at hpc; cases hpc; rfl
        | 4 => simp [prodCursor] at hpc; cases hpc; rfl
        | 6 => simp [prodCursor] at hpc; cases hpc; rfl
        | 8 => simp [prodCursor] at hpc; cases hpc; rfl
        | 10 => simp [prodCursor] at hpc; cases hpc; rfl
        | 1 | 3 | 5 | 7 | 9 | 11 => simp [prodCursor, prodNext, Next.cursor] at hpc
      have hk_even : k % 2 = 0 ∧ k ≤ 10 := by
        match k with
        | 0 | 2 | 4 | 6 | 8 | 10 => exact ⟨by decide, by decide⟩
        | 1 | 3 | 5 | 7 | 9 | 11 => simp [prodCursor, prodNext, Next.cursor] at hpc
      let pS' : Fin 2 → Fin 12 := Function.update inv.pStage 0 ⟨k + 1, by omega⟩
      refine Nonempty.intro
        { pending_empty := inv.pending_empty
          pStage := pS'
          lStage := inv.lStage
          rStage := inv.rStage
          pc_prod := fun r => by
            fin_cases r
            · simpa [pS'] using hnew
            · dsimp only; rw [show (⟨1, by omega⟩ : Fin 2) = 1 from rfl, Function.update_of_ne (by decide : prodAgent 1 ≠ prodAgent 0)]; simp [pS', inv.pc_prod 1]
          pc_local := fun r => by
            dsimp only; rw [Function.update_of_ne (prodAgent_ne_local 0 r).symm]; exact inv.pc_local r
          pc_remote := fun r => by
            dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote 0 r).symm]; exact inv.pc_remote r
          pc_other := fun b hne => by
            dsimp only; rw [Function.update_of_ne (hne 0).1]; exact inv.pc_other b hne
          own_a := inv.own_a
          b_const := inv.b_const
          rem_a0 := fun r h4 => by
            fin_cases r
            · apply inv.rem_a0 0; simp [pS', hst] at h4 ⊢; omega
            · exact inv.rem_a0 1 (by simpa [pS'] using h4)
          rem_a1 := fun r h8 => by
            fin_cases r
            · apply inv.rem_a1 0; simp [pS', hst] at h8 ⊢; omega
            · exact inv.rem_a1 1 (by simpa [pS'] using h8)
          sig_val := fun r => by
            fin_cases r
            · have hiff : (10 ≤ (pS' 0).val) ↔ (10 ≤ (inv.pStage 0).val) := by
                simp [pS', hst]; omega
              simpa [hiff] using inv.sig_val 0
            · simpa [pS'] using inv.sig_val 1
          c_local := inv.c_local
          c_remote := inv.c_remote
          wait_needs_sig := fun r hw => by
            have h0 := inv.wait_needs_sig r hw
            fin_cases r
            · simp [pS', hst] at h0 ⊢; omega
            · simpa [pS'] using h0
          hist_access := fun i x p ka m hi hacc => by
            rw [hreads, hwrites] at hi
            rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.hist_access i x p ka m hi' hacc
            · exact absurd hacc (segment_no_access _ _ _ _)
          sig_idx := fun r h10 => by
            have h10' : 10 ≤ (inv.pStage r).val := by
              fin_cases r
              · simp [pS', hst] at h10 ⊢; omega
              · simpa [pS'] using h10
            obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10'
            rw [hreads, hwrites]
            refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
            · intro i x hi hpr ha
              rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
              · exact hle i x hi' hpr ha
              · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
            · intro i x p ka m hi hacc hp hw
              rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
              · exact huniq i x p ka m hi' hacc hp hw
              · exact absurd hacc (segment_no_access _ _ _ _)
          wait_idx := fun r h2 => by
            obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
            rw [hreads, hwrites]
            refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
              bind_append_left hw, bind_append_left hwp, ?_⟩
            intro i x hi hpr ha
            rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact hge i x hi' hpr ha
            · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
          no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
            have hlt' : (inv.pStage r).val < 10 := by
              fin_cases r
              · simp [pS', hst] at hlt ⊢; omega
              · simpa [pS'] using hlt
            rw [hreads, hwrites] at hi
            rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.no_sig_before r hlt' i x p ka m hi' hacc hp hw
            · exact absurd hacc (segment_no_access _ _ _ _)
          no_rem_before := fun r hlt i x hi hpr ha => by
            rw [hreads, hwrites] at hi
            rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.no_rem_before r hlt i x hi' hpr ha
            · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _) }
    · by_cases hp1 : a = prodAgent 1
      · subst hp1
        have hpc := inv.pc_prod 1; rw [atPC] at hpc
        rcases hst : inv.pStage 1 with ⟨k, hk⟩
        rw [hst] at hpc
        have hk_even : k % 2 = 0 ∧ k ≤ 10 := by
          match k with
          | 0 | 2 | 4 | 6 | 8 | 10 => exact ⟨by decide, by decide⟩
          | 1 | 3 | 5 | 7 | 9 | 11 => simp [prodCursor, prodNext, Next.cursor] at hpc
        have hnew : Function.update c.pc (prodAgent 1) (((agGemmLaunch fixedVariant).program (prodAgent 1)).next pc c.mem).cursor (prodAgent 1) =
            prodCursor 1 ⟨k + 1, by omega⟩ := by
          dsimp only; rw [Function.update_self]
          match k with
          | 0 | 2 | 4 | 6 | 8 | 10 => simp [prodCursor] at hpc; cases hpc; rfl
          | 1 | 3 | 5 | 7 | 9 | 11 => simp [prodCursor, prodNext, Next.cursor] at hpc
        let pS' : Fin 2 → Fin 12 := Function.update inv.pStage 1 ⟨k + 1, by omega⟩
        refine Nonempty.intro
          { pending_empty := inv.pending_empty
            pStage := pS'
            lStage := inv.lStage
            rStage := inv.rStage
            pc_prod := fun r => by
              fin_cases r
              · dsimp only; rw [show (⟨0, by omega⟩ : Fin 2) = 0 from rfl, Function.update_of_ne (by decide : prodAgent 0 ≠ prodAgent 1)]; simp [pS', inv.pc_prod 0]
              · simpa [pS'] using hnew
            pc_local := fun r => by
              dsimp only; rw [Function.update_of_ne (prodAgent_ne_local 1 r).symm]; exact inv.pc_local r
            pc_remote := fun r => by
              dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote 1 r).symm]; exact inv.pc_remote r
            pc_other := fun b hne => by
              dsimp only; rw [Function.update_of_ne (hne 1).1]; exact inv.pc_other b hne
            own_a := inv.own_a
            b_const := inv.b_const
            rem_a0 := fun r h4 => by
              fin_cases r
              · exact inv.rem_a0 0 (by simpa [pS'] using h4)
              · apply inv.rem_a0 1; simp [pS', hst] at h4 ⊢; omega
            rem_a1 := fun r h8 => by
              fin_cases r
              · exact inv.rem_a1 0 (by simpa [pS'] using h8)
              · apply inv.rem_a1 1; simp [pS', hst] at h8 ⊢; omega
            sig_val := fun r => by
              fin_cases r
              · simpa [pS'] using inv.sig_val 0
              · have hiff : (10 ≤ (pS' 1).val) ↔ (10 ≤ (inv.pStage 1).val) := by
                  simp [pS', hst]; omega
                simpa [hiff] using inv.sig_val 1
            c_local := inv.c_local
            c_remote := inv.c_remote
            wait_needs_sig := fun r hw => by
              have h0 := inv.wait_needs_sig r hw
              fin_cases r
              · simpa [pS'] using h0
              · simp [pS', hst] at h0 ⊢; omega
            hist_access := fun i x p ka m hi hacc => by
              rw [hreads, hwrites] at hi
              rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
              · exact inv.hist_access i x p ka m hi' hacc
              · exact absurd hacc (segment_no_access _ _ _ _)
            sig_idx := fun r h10 => by
              have h10' : 10 ≤ (inv.pStage r).val := by
                fin_cases r
                · simpa [pS'] using h10
                · simp [pS', hst] at h10 ⊢; omega
              obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10'
              rw [hreads, hwrites]
              refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
              · intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hle i x hi' hpr ha
                · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
              · intro i x p ka m hi hacc hp hw
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact huniq i x p ka m hi' hacc hp hw
                · exact absurd hacc (segment_no_access _ _ _ _)
            wait_idx := fun r h2 => by
              obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
              rw [hreads, hwrites]
              refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                bind_append_left hw, bind_append_left hwp, ?_⟩
              intro i x hi hpr ha
              rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
              · exact hge i x hi' hpr ha
              · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
            no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
              have hlt' : (inv.pStage r).val < 10 := by
                fin_cases r
                · simpa [pS'] using hlt
                · simp [pS', hst] at hlt ⊢; omega
              rw [hreads, hwrites] at hi
              rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
              · exact inv.no_sig_before r hlt' i x p ka m hi' hacc hp hw
              · exact absurd hacc (segment_no_access _ _ _ _)
            no_rem_before := fun r hlt i x hi hpr ha => by
              rw [hreads, hwrites] at hi
              rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
              · exact inv.no_rem_before r hlt i x hi' hpr ha
              · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _) }
      · by_cases hl0 : a = gemmLocalAgent 0
        · subst hl0
          have hpc := inv.pc_local 0; rw [atPC] at hpc
          rcases hst : inv.lStage 0 with ⟨k, hk⟩
          rw [hst] at hpc
          have hk_even : k % 2 = 0 ∧ k ≤ 10 := by
            match k with
            | 0 | 2 | 4 | 6 | 8 | 10 => exact ⟨by decide, by decide⟩
            | 1 | 3 | 5 | 7 | 9 | 11 => simp [localCursor, gemmNext, Next.cursor] at hpc
          have hnew : Function.update c.pc (gemmLocalAgent 0) (((agGemmLaunch fixedVariant).program (gemmLocalAgent 0)).next pc c.mem).cursor (gemmLocalAgent 0) =
              localCursor 0 ⟨k + 1, by omega⟩ := by
            dsimp only; rw [Function.update_self]
            match k with
            | 0 | 2 | 4 | 6 | 8 | 10 => simp [localCursor] at hpc; cases hpc; rfl
            | 1 | 3 | 5 | 7 | 9 | 11 => simp [localCursor, gemmNext, Next.cursor] at hpc
          let lS' : Fin 2 → Fin 12 := Function.update inv.lStage 0 ⟨k + 1, by omega⟩
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := inv.pStage
              lStage := lS'
              rStage := inv.rStage
              pc_prod := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r 0)]; exact inv.pc_prod r
              pc_local := fun r => by
                fin_cases r
                · simpa [lS'] using hnew
                · dsimp only; rw [show (⟨1, by omega⟩ : Fin 2) = 1 from rfl, Function.update_of_ne (by decide : gemmLocalAgent 1 ≠ gemmLocalAgent 0)]; simp [lS', inv.pc_local 1]
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (local_ne_remote 0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne 0).2.1]; exact inv.pc_other b hne
              own_a := inv.own_a
              b_const := inv.b_const
              rem_a0 := inv.rem_a0
              rem_a1 := inv.rem_a1
              sig_val := inv.sig_val
              c_local := fun r h10 => by
                fin_cases r
                · apply inv.c_local 0; simp [lS', hst] at h10 ⊢; omega
                · exact inv.c_local 1 (by simpa [lS'] using h10)
              c_remote := inv.c_remote
              wait_needs_sig := inv.wait_needs_sig
              hist_access := fun i x p ka m hi hacc => by
                rw [hreads, hwrites] at hi
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · exact absurd hacc (segment_no_access _ _ _ _)
              sig_idx := fun r h10 => by
                obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                rw [hreads, hwrites]
                refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                · intro i x hi hpr ha
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact hle i x hi' hpr ha
                  · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                · intro i x p ka m hi hacc hp hw
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact huniq i x p ka m hi' hacc hp hw
                  · exact absurd hacc (segment_no_access _ _ _ _)
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                rw [hreads, hwrites]
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rw [hreads, hwrites] at hi
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                · exact absurd hacc (segment_no_access _ _ _ _)
              no_rem_before := fun r hlt i x hi hpr ha => by
                rw [hreads, hwrites] at hi
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _) }
        · by_cases hl1 : a = gemmLocalAgent 1
          · subst hl1
            have hpc := inv.pc_local 1; rw [atPC] at hpc
            rcases hst : inv.lStage 1 with ⟨k, hk⟩
            rw [hst] at hpc
            have hk_even : k % 2 = 0 ∧ k ≤ 10 := by
              match k with
              | 0 | 2 | 4 | 6 | 8 | 10 => exact ⟨by decide, by decide⟩
              | 1 | 3 | 5 | 7 | 9 | 11 => simp [localCursor, gemmNext, Next.cursor] at hpc
            have hnew : Function.update c.pc (gemmLocalAgent 1) (((agGemmLaunch fixedVariant).program (gemmLocalAgent 1)).next pc c.mem).cursor (gemmLocalAgent 1) =
                localCursor 1 ⟨k + 1, by omega⟩ := by
              dsimp only; rw [Function.update_self]
              match k with
              | 0 | 2 | 4 | 6 | 8 | 10 => simp [localCursor] at hpc; cases hpc; rfl
              | 1 | 3 | 5 | 7 | 9 | 11 => simp [localCursor, gemmNext, Next.cursor] at hpc
            let lS' : Fin 2 → Fin 12 := Function.update inv.lStage 1 ⟨k + 1, by omega⟩
            refine Nonempty.intro
              { pending_empty := inv.pending_empty
                pStage := inv.pStage
                lStage := lS'
                rStage := inv.rStage
                pc_prod := fun r => by
                  dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r 1)]; exact inv.pc_prod r
                pc_local := fun r => by
                  fin_cases r
                  · dsimp only; rw [show (⟨0, by omega⟩ : Fin 2) = 0 from rfl, Function.update_of_ne (by decide : gemmLocalAgent 0 ≠ gemmLocalAgent 1)]; simp [lS', inv.pc_local 0]
                  · simpa [lS'] using hnew
                pc_remote := fun r => by
                  dsimp only; rw [Function.update_of_ne (local_ne_remote 1 r).symm]; exact inv.pc_remote r
                pc_other := fun b hne => by
                  dsimp only; rw [Function.update_of_ne (hne 1).2.1]; exact inv.pc_other b hne
                own_a := inv.own_a
                b_const := inv.b_const
                rem_a0 := inv.rem_a0
                rem_a1 := inv.rem_a1
                sig_val := inv.sig_val
                c_local := fun r h10 => by
                  fin_cases r
                  · exact inv.c_local 0 (by simpa [lS'] using h10)
                  · apply inv.c_local 1; simp [lS', hst] at h10 ⊢; omega
                c_remote := inv.c_remote
                wait_needs_sig := inv.wait_needs_sig
                hist_access := fun i x p ka m hi hacc => by
                  rw [hreads, hwrites] at hi
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i x p ka m hi' hacc
                  · exact absurd hacc (segment_no_access _ _ _ _)
                sig_idx := fun r h10 => by
                  obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                  rw [hreads, hwrites]
                  refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle i x hi' hpr ha
                    · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq i x p ka m hi' hacc hp hw
                    · exact absurd hacc (segment_no_access _ _ _ _)
                wait_idx := fun r h2 => by
                  obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                  rw [hreads, hwrites]
                  refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                    bind_append_left hw, bind_append_left hwp, ?_⟩
                  intro i x hi hpr ha
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact hge i x hi' hpr ha
                  · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                  rw [hreads, hwrites] at hi
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                  · exact absurd hacc (segment_no_access _ _ _ _)
                no_rem_before := fun r hlt i x hi hpr ha => by
                  rw [hreads, hwrites] at hi
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.no_rem_before r hlt i x hi' hpr ha
                  · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _) }
          · by_cases hr0 : a = gemmRemoteAgent 0
            · subst hr0
              have hpc := inv.pc_remote 0; rw [atPC] at hpc
              rcases hst : inv.rStage 0 with ⟨k, hk⟩
              rw [hst] at hpc
              have hk_even : k % 2 = 0 ∧ k ≤ 12 := by
                match k with
                | 0 | 2 | 4 | 6 | 8 | 10 | 12 => exact ⟨by decide, by decide⟩
                | 1 | 3 | 5 | 7 | 9 | 11 | 13 => simp [remoteCursor, gemmNext, Next.cursor] at hpc
              have hnew : Function.update c.pc (gemmRemoteAgent 0) (((agGemmLaunch fixedVariant).program (gemmRemoteAgent 0)).next pc c.mem).cursor (gemmRemoteAgent 0) =
                  remoteCursor 0 ⟨k + 1, by omega⟩ := by
                dsimp only; rw [Function.update_self]
                match k with
                | 0 | 2 | 4 | 6 | 8 | 10 | 12 => simp [remoteCursor] at hpc; cases hpc; rfl
                | 1 | 3 | 5 | 7 | 9 | 11 | 13 => simp [remoteCursor, gemmNext, Next.cursor] at hpc
              let rS' : Fin 2 → Fin 14 := Function.update inv.rStage 0 ⟨k + 1, by omega⟩
              refine Nonempty.intro
                { pending_empty := inv.pending_empty
                  pStage := inv.pStage
                  lStage := inv.lStage
                  rStage := rS'
                  pc_prod := fun r => by
                    dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r 0)]; exact inv.pc_prod r
                  pc_local := fun r => by
                    dsimp only; rw [Function.update_of_ne (local_ne_remote r 0)]; exact inv.pc_local r
                  pc_remote := fun r => by
                    fin_cases r
                    · simpa [rS'] using hnew
                    · dsimp only; rw [show (⟨1, by omega⟩ : Fin 2) = 1 from rfl, Function.update_of_ne (by decide : gemmRemoteAgent 1 ≠ gemmRemoteAgent 0)]; simp [rS', inv.pc_remote 1]
                  pc_other := fun b hne => by
                    dsimp only; rw [Function.update_of_ne (hne 0).2.2]; exact inv.pc_other b hne
                  own_a := inv.own_a
                  b_const := inv.b_const
                  rem_a0 := inv.rem_a0
                  rem_a1 := inv.rem_a1
                  sig_val := inv.sig_val
                  c_local := inv.c_local
                  c_remote := fun r h12 => by
                    fin_cases r
                    · apply inv.c_remote 0; simp [rS', hst] at h12 ⊢; omega
                    · exact inv.c_remote 1 (by simpa [rS'] using h12)
                  wait_needs_sig := fun r h2 => by
                    fin_cases r
                    · apply inv.wait_needs_sig 0; simp [rS', hst] at h2 ⊢; omega
                    · exact inv.wait_needs_sig 1 (by simpa [rS'] using h2)
                  hist_access := fun i x p ka m hi hacc => by
                    rw [hreads, hwrites] at hi
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact inv.hist_access i x p ka m hi' hacc
                    · exact absurd hacc (segment_no_access _ _ _ _)
                  sig_idx := fun r h10 => by
                    obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                    rw [hreads, hwrites]
                    refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                    · intro i x hi hpr ha
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                      · exact hle i x hi' hpr ha
                      · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                    · intro i x p ka m hi hacc hp hw
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                      · exact huniq i x p ka m hi' hacc hp hw
                      · exact absurd hacc (segment_no_access _ _ _ _)
                  wait_idx := fun r h2 => by
                    have h2' : 2 ≤ (inv.rStage r).val := by
                      fin_cases r
                      · simp [rS', hst] at h2 ⊢; omega
                      · simpa [rS'] using h2
                    obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2'
                    rw [hreads, hwrites]
                    refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                      bind_append_left hw, bind_append_left hwp, ?_⟩
                    intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hge i x hi' hpr ha
                    · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                  no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                    rw [hreads, hwrites] at hi
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                    · exact absurd hacc (segment_no_access _ _ _ _)
                  no_rem_before := fun r hlt i x hi hpr ha => by
                    have hlt' : (inv.rStage r).val < 2 := by
                      fin_cases r
                      · simp [rS', hst] at hlt ⊢; omega
                      · simpa [rS'] using hlt
                    rw [hreads, hwrites] at hi
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact inv.no_rem_before r hlt' i x hi' hpr ha
                    · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _) }
            · by_cases hr1 : a = gemmRemoteAgent 1
              · subst hr1
                have hpc := inv.pc_remote 1; rw [atPC] at hpc
                rcases hst : inv.rStage 1 with ⟨k, hk⟩
                rw [hst] at hpc
                have hk_even : k % 2 = 0 ∧ k ≤ 12 := by
                  match k with
                  | 0 | 2 | 4 | 6 | 8 | 10 | 12 => exact ⟨by decide, by decide⟩
                  | 1 | 3 | 5 | 7 | 9 | 11 | 13 => simp [remoteCursor, gemmNext, Next.cursor] at hpc
                have hnew : Function.update c.pc (gemmRemoteAgent 1) (((agGemmLaunch fixedVariant).program (gemmRemoteAgent 1)).next pc c.mem).cursor (gemmRemoteAgent 1) =
                    remoteCursor 1 ⟨k + 1, by omega⟩ := by
                  dsimp only; rw [Function.update_self]
                  match k with
                  | 0 | 2 | 4 | 6 | 8 | 10 | 12 => simp [remoteCursor] at hpc; cases hpc; rfl
                  | 1 | 3 | 5 | 7 | 9 | 11 | 13 => simp [remoteCursor, gemmNext, Next.cursor] at hpc
                let rS' : Fin 2 → Fin 14 := Function.update inv.rStage 1 ⟨k + 1, by omega⟩
                refine Nonempty.intro
                  { pending_empty := inv.pending_empty
                    pStage := inv.pStage
                    lStage := inv.lStage
                    rStage := rS'
                    pc_prod := fun r => by
                      dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r 1)]; exact inv.pc_prod r
                    pc_local := fun r => by
                      dsimp only; rw [Function.update_of_ne (local_ne_remote r 1)]; exact inv.pc_local r
                    pc_remote := fun r => by
                      fin_cases r
                      · dsimp only; rw [show (⟨0, by omega⟩ : Fin 2) = 0 from rfl, Function.update_of_ne (by decide : gemmRemoteAgent 0 ≠ gemmRemoteAgent 1)]; simp [rS', inv.pc_remote 0]
                      · simpa [rS'] using hnew
                    pc_other := fun b hne => by
                      dsimp only; rw [Function.update_of_ne (hne 1).2.2]; exact inv.pc_other b hne
                    own_a := inv.own_a
                    b_const := inv.b_const
                    rem_a0 := inv.rem_a0
                    rem_a1 := inv.rem_a1
                    sig_val := inv.sig_val
                    c_local := inv.c_local
                    c_remote := fun r h12 => by
                      fin_cases r
                      · exact inv.c_remote 0 (by simpa [rS'] using h12)
                      · apply inv.c_remote 1; simp [rS', hst] at h12 ⊢; omega
                    wait_needs_sig := fun r h2 => by
                      fin_cases r
                      · exact inv.wait_needs_sig 0 (by simpa [rS'] using h2)
                      · apply inv.wait_needs_sig 1; simp [rS', hst] at h2 ⊢; omega
                    hist_access := fun i x p ka m hi hacc => by
                      rw [hreads, hwrites] at hi
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                      · exact inv.hist_access i x p ka m hi' hacc
                      · exact absurd hacc (segment_no_access _ _ _ _)
                    sig_idx := fun r h10 => by
                      obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                      rw [hreads, hwrites]
                      refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                      · intro i x hi hpr ha
                        rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                        · exact hle i x hi' hpr ha
                        · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                      · intro i x p ka m hi hacc hp hw
                        rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                        · exact huniq i x p ka m hi' hacc hp hw
                        · exact absurd hacc (segment_no_access _ _ _ _)
                    wait_idx := fun r h2 => by
                      have h2' : 2 ≤ (inv.rStage r).val := by
                        fin_cases r
                        · simpa [rS'] using h2
                        · simp [rS', hst] at h2 ⊢; omega
                      obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2'
                      rw [hreads, hwrites]
                      refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                        bind_append_left hw, bind_append_left hwp, ?_⟩
                      intro i x hi hpr ha
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                      · exact hge i x hi' hpr ha
                      · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _)
                    no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                      rw [hreads, hwrites] at hi
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                      · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                      · exact absurd hacc (segment_no_access _ _ _ _)
                    no_rem_before := fun r hlt i x hi hpr ha => by
                      have hlt' : (inv.rStage r).val < 2 := by
                        fin_cases r
                        · simpa [rS'] using hlt
                        · simp [rS', hst] at hlt ⊢; omega
                      rw [hreads, hwrites] at hi
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                      · exact inv.no_rem_before r hlt' i x hi' hpr ha
                      · obtain ⟨p, ka, m, hacc⟩ := ha; exact absurd hacc (segment_no_access _ _ _ _) }
              · exfalso
                have hnone := inv.pc_other a (fun r => by
                  fin_cases r
                  · exact ⟨hp0, hl0, hr0⟩
                  · exact ⟨hp1, hl1, hr1⟩)
                rw [hnone] at atPC; cases atPC
  | @fire a h t k final values atPC owned events =>
    -- Identify which of the 6 CTAs fired and at which odd stage
    have hcases : (∃ r : Fin 2, a = prodAgent r) ∨
        (∃ r : Fin 2, a = gemmLocalAgent r) ∨
        (∃ r : Fin 2, a = gemmRemoteAgent r) := by
      by_cases h0 : a = prodAgent 0; · exact .inl ⟨0, h0⟩
      by_cases h1 : a = prodAgent 1; · exact .inl ⟨1, h1⟩
      by_cases h2 : a = gemmLocalAgent 0; · exact .inr (.inl ⟨0, h2⟩)
      by_cases h3 : a = gemmLocalAgent 1; · exact .inr (.inl ⟨1, h3⟩)
      by_cases h4 : a = gemmRemoteAgent 0; · exact .inr (.inr ⟨0, h4⟩)
      by_cases h5 : a = gemmRemoteAgent 1; · exact .inr (.inr ⟨1, h5⟩)
      exfalso
      have hnone := inv.pc_other a (fun r => by
        fin_cases r <;> exact ⟨‹_›, ‹_›, ‹_›⟩)
      rw [hnone] at atPC; cases atPC
    rcases hcases with ⟨r0, rfl⟩ | ⟨r0, rfl⟩ | ⟨r0, rfl⟩
    · -- Producer CTA `prodAgent r0` fires at odd stage `1, 3, 5, 7, 9`
      have hpc := inv.pc_prod r0; rw [atPC] at hpc
      rcases hst : inv.pStage r0 with ⟨stIdx, hstLt⟩
      rw [hst] at hpc
      match stIdx with
      | 0 | 2 | 4 | 6 | 8 | 10 | 11 =>
        simp [prodCursor] at hpc
      | 1 =>
        -- `pLd0`: plain load of `agAddr (otherRank r0) (otherRank r0) 0`
        simp [prodCursor, prodNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let pS' : Fin 2 → Fin 12 := Function.update inv.pStage r0 ⟨2, by decide⟩
          have hval : readNatD (some (c.mem.cell (agAddr (otherRank r0).val (otherRank r0).val 0))) =
              fixtureA (otherRank r0) 0 := by
            rw [inv.own_a0 (otherRank r0)]; rfl
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := pS', lStage := inv.lStage, rStage := inv.rStage
              pc_prod := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [pS', prodCursor, hval]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (prodAgent_inj e))]
                  simp [pS', Function.update_of_ne hr, inv.pc_prod r]
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r0 r).symm]; exact inv.pc_local r
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).1]; exact inv.pc_other b hne
              own_a := inv.own_a, b_const := inv.b_const
              rem_a0 := fun r h4 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h4
                · exact inv.rem_a0 r (by simpa [pS', Function.update_of_ne hr] using h4)
              rem_a1 := fun r h8 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h8
                · exact inv.rem_a1 r (by simpa [pS', Function.update_of_ne hr] using h8)
              sig_val := fun r => by
                by_cases hr : r = r0
                · subst r; simpa [pS', hst] using inv.sig_val r0
                · simpa [pS', Function.update_of_ne hr] using inv.sig_val r
              c_local := inv.c_local, c_remote := inv.c_remote
              wait_needs_sig := fun r h2 => by
                have h0 := inv.wait_needs_sig r h2
                by_cases hr : r = r0
                · subst r; rw [hst] at h0; simp at h0
                · simpa [pS', Function.update_of_ne hr] using h0
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inl ⟨r0, rfl, rfl, .inl ⟨rfl, rfl, rfl⟩⟩
              sig_idx := fun r h10 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h10
                · obtain ⟨s, hs, hsp, hle, huniq⟩ :=
                    inv.sig_idx r (by simpa [pS', Function.update_of_ne hr] using h10)
                  refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (prodAgent_inj hpr).symm hr
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq i x p ka m hi' hacc hp hw
                    · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                      obtain ⟨rfl, _, _⟩ := hacc; cases hw
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · have hlt' : (inv.pStage r).val < 10 := by
                    by_cases hr : r = r0
                    · subst r; simp [hst]
                    · simpa [pS', Function.update_of_ne hr] using hlt
                  exact inv.no_sig_before r hlt' i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, _, _⟩ := hacc; cases hw
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r) }
      | 3 =>
        -- `pSt0`: plain store of `fixtureA (otherRank r0) 0` to `agAddr r0 (otherRank r0) 0`
        simp [prodCursor, prodNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let pS' : Fin 2 → Fin 12 := Function.update inv.pStage r0 ⟨4, by decide⟩
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := pS', lStage := inv.lStage, rStage := inv.rStage
              pc_prod := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [pS', prodCursor]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (prodAgent_inj e))]
                  simp [pS', Function.update_of_ne hr, inv.pc_prod r]
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r0 r).symm]; exact inv.pc_local r
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).1]; exact inv.pc_other b hne
              own_a := fun r k => by
                dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_own_remote0 r k r0)]
                exact inv.own_a r k
              b_const := fun r k => by
                dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_b _ _ _ _ _).symm]
                exact inv.b_const r k
              rem_a0 := fun r h4 => by
                by_cases hr : r = r0
                · subst r; dsimp only [agGemmLaunch]; exact canonicalCellWrites.read_same ..
                · dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_remote_ranks00 hr)]
                  exact inv.rem_a0 r (by simpa [pS', Function.update_of_ne hr] using h4)
              rem_a1 := fun r h8 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h8
                · dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_remote_ranks10 hr)]
                  exact inv.rem_a1 r (by simpa [pS', Function.update_of_ne hr] using h8)
              sig_val := fun r => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_sig _ _ _ _ _).symm]
                by_cases hr : r = r0
                · subst r; simpa [pS', hst] using inv.sig_val r0
                · simpa [pS', Function.update_of_ne hr] using inv.sig_val r
              c_local := fun r h10 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _).symm]
                exact inv.c_local r h10
              c_remote := fun r h12 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _).symm]
                exact inv.c_remote r h12
              wait_needs_sig := fun r h2 => by
                have h0 := inv.wait_needs_sig r h2
                by_cases hr : r = r0
                · subst r; rw [hst] at h0; simp at h0
                · simpa [pS', Function.update_of_ne hr] using h0
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inl ⟨r0, rfl, rfl, .inr (.inl ⟨rfl, rfl, rfl⟩)⟩
              sig_idx := fun r h10 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h10
                · obtain ⟨s, hs, hsp, hle, huniq⟩ :=
                    inv.sig_idx r (by simpa [pS', Function.update_of_ne hr] using h10)
                  refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (prodAgent_inj hpr).symm hr
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq i x p ka m hi' hacc hp hw
                    · simp [Occurrence.access, stNat, Event.accesses] at hacc
                      obtain ⟨_, rfl, _⟩ := hacc
                      exact absurd hp (agAddr_ne_sig _ _ _ _ _)
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · have hlt' : (inv.pStage r).val < 10 := by
                    by_cases hr : r = r0
                    · subst r; simp [hst]
                    · simpa [pS', Function.update_of_ne hr] using hlt
                  exact inv.no_sig_before r hlt' i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨_, rfl, _⟩ := hacc
                  exact absurd hp (agAddr_ne_sig _ _ _ _ _)
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r) }
      | 5 =>
        -- `pLd1`: plain load of `agAddr (otherRank r0) (otherRank r0) 1`
        simp [prodCursor, prodNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let pS' : Fin 2 → Fin 12 := Function.update inv.pStage r0 ⟨6, by decide⟩
          have hval : readNatD (some (c.mem.cell (agAddr (otherRank r0).val (otherRank r0).val 1))) =
              fixtureA (otherRank r0) 1 := by
            rw [inv.own_a1 (otherRank r0)]; rfl
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := pS', lStage := inv.lStage, rStage := inv.rStage
              pc_prod := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [pS', prodCursor, hval]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (prodAgent_inj e))]
                  simp [pS', Function.update_of_ne hr, inv.pc_prod r]
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r0 r).symm]; exact inv.pc_local r
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).1]; exact inv.pc_other b hne
              own_a := inv.own_a, b_const := inv.b_const
              rem_a0 := fun r h4 => by
                by_cases hr : r = r0
                · subst r; exact inv.rem_a0 r0 (by simp [hst])
                · exact inv.rem_a0 r (by simpa [pS', Function.update_of_ne hr] using h4)
              rem_a1 := fun r h8 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h8
                · exact inv.rem_a1 r (by simpa [pS', Function.update_of_ne hr] using h8)
              sig_val := fun r => by
                by_cases hr : r = r0
                · subst r; simpa [pS', hst] using inv.sig_val r0
                · simpa [pS', Function.update_of_ne hr] using inv.sig_val r
              c_local := inv.c_local, c_remote := inv.c_remote
              wait_needs_sig := fun r h2 => by
                have h0 := inv.wait_needs_sig r h2
                by_cases hr : r = r0
                · subst r; rw [hst] at h0; simp at h0
                · simpa [pS', Function.update_of_ne hr] using h0
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inl ⟨r0, rfl, rfl, .inr (.inr (.inl ⟨rfl, rfl, rfl⟩))⟩
              sig_idx := fun r h10 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h10
                · obtain ⟨s, hs, hsp, hle, huniq⟩ :=
                    inv.sig_idx r (by simpa [pS', Function.update_of_ne hr] using h10)
                  refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (prodAgent_inj hpr).symm hr
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq i x p ka m hi' hacc hp hw
                    · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                      obtain ⟨rfl, _, _⟩ := hacc; cases hw
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · have hlt' : (inv.pStage r).val < 10 := by
                    by_cases hr : r = r0
                    · subst r; simp [hst]
                    · simpa [pS', Function.update_of_ne hr] using hlt
                  exact inv.no_sig_before r hlt' i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, _, _⟩ := hacc; cases hw
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r) }
      | 7 =>
        -- `pSt1`: plain store of `fixtureA (otherRank r0) 1` to `agAddr r0 (otherRank r0) 1`
        simp [prodCursor, prodNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let pS' : Fin 2 → Fin 12 := Function.update inv.pStage r0 ⟨8, by decide⟩
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := pS', lStage := inv.lStage, rStage := inv.rStage
              pc_prod := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [pS', prodCursor]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (prodAgent_inj e))]
                  simp [pS', Function.update_of_ne hr, inv.pc_prod r]
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r0 r).symm]; exact inv.pc_local r
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).1]; exact inv.pc_other b hne
              own_a := fun r k => by
                dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_own_remote1 r k r0)]
                exact inv.own_a r k
              b_const := fun r k => by
                dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_b _ _ _ _ _).symm]
                exact inv.b_const r k
              rem_a0 := fun r h4 => by
                have hne : agAddr r.val (otherRank r).val 0 ≠ agAddr r0.val (otherRank r0).val 1 := by
                  fin_cases r <;> fin_cases r0 <;> decide
                dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ hne]
                by_cases hr : r = r0
                · subst r; exact inv.rem_a0 r0 (by simp [hst])
                · exact inv.rem_a0 r (by simpa [pS', Function.update_of_ne hr] using h4)
              rem_a1 := fun r h8 => by
                by_cases hr : r = r0
                · subst r; dsimp only [agGemmLaunch]; exact canonicalCellWrites.read_same ..
                · dsimp only [agGemmLaunch]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_remote_ranks11 hr)]
                  exact inv.rem_a1 r (by simpa [pS', Function.update_of_ne hr] using h8)
              sig_val := fun r => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_sig _ _ _ _ _).symm]
                by_cases hr : r = r0
                · subst r; simpa [pS', hst] using inv.sig_val r0
                · simpa [pS', Function.update_of_ne hr] using inv.sig_val r
              c_local := fun r h10 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _).symm]
                exact inv.c_local r h10
              c_remote := fun r h12 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _).symm]
                exact inv.c_remote r h12
              wait_needs_sig := fun r h2 => by
                have h0 := inv.wait_needs_sig r h2
                by_cases hr : r = r0
                · subst r; rw [hst] at h0; simp at h0
                · simpa [pS', Function.update_of_ne hr] using h0
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inl ⟨r0, rfl, rfl, .inr (.inr (.inr (.inl ⟨rfl, rfl, rfl⟩)))⟩
              sig_idx := fun r h10 => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at h10
                · obtain ⟨s, hs, hsp, hle, huniq⟩ :=
                    inv.sig_idx r (by simpa [pS', Function.update_of_ne hr] using h10)
                  refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (prodAgent_inj hpr).symm hr
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq i x p ka m hi' hacc hp hw
                    · simp [Occurrence.access, stNat, Event.accesses] at hacc
                      obtain ⟨_, rfl, _⟩ := hacc
                      exact absurd hp (agAddr_ne_sig _ _ _ _ _)
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · have hlt' : (inv.pStage r).val < 10 := by
                    by_cases hr : r = r0
                    · subst r; simp [hst]
                    · simpa [pS', Function.update_of_ne hr] using hlt
                  exact inv.no_sig_before r hlt' i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨_, rfl, _⟩ := hacc
                  exact absurd hp (agAddr_ne_sig _ _ _ _ _)
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r) }
      | 9 =>
        -- `pSig`: release store of `1` to `sigAddr r0 (otherRank r0)`
        simp [prodCursor, prodNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let pS' : Fin 2 → Fin 12 := Function.update inv.pStage r0 ⟨10, by decide⟩
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := pS', lStage := inv.lStage, rStage := inv.rStage
              pc_prod := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [pS', prodCursor]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (prodAgent_inj e))]
                  simp [pS', Function.update_of_ne hr, inv.pc_prod r]
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r0 r).symm]; exact inv.pc_local r
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).1]; exact inv.pc_other b hne
              own_a := fun r k => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_sig _ _ _ _ _)]
                exact inv.own_a r k
              b_const := fun r k => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (bAddr_ne_sig _ _ _ _)]
                exact inv.b_const r k
              rem_a0 := fun r h4 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_sig _ _ _ _ _)]
                by_cases hr : r = r0
                · subst r; exact inv.rem_a0 r0 (by simp [hst])
                · exact inv.rem_a0 r (by simpa [pS', Function.update_of_ne hr] using h4)
              rem_a1 := fun r h8 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_sig _ _ _ _ _)]
                by_cases hr : r = r0
                · subst r; exact inv.rem_a1 r0 (by simp [hst])
                · exact inv.rem_a1 r (by simpa [pS', Function.update_of_ne hr] using h8)
              sig_val := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only [agGemmLaunch]; simp [pS', canonicalCellWrites.read_same]
                · have hne : sigAddr r.val (otherRank r).val ≠ sigAddr r0.val (otherRank r0).val := by
                    fin_cases r <;> fin_cases r0 <;> first | contradiction | decide
                  dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ hne]
                  simpa [pS', Function.update_of_ne hr] using inv.sig_val r
              c_local := fun r h10 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (sigAddr_ne_c _ _ _ _).symm]
                exact inv.c_local r h10
              c_remote := fun r h12 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (sigAddr_ne_c _ _ _ _).symm]
                exact inv.c_remote r h12
              wait_needs_sig := fun r h2 => by
                have h0 := inv.wait_needs_sig r h2
                by_cases hr : r = r0
                · subst r; simp [pS']
                · simpa [pS', Function.update_of_ne hr] using h0
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, stNat, fixedVariant, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inl ⟨r0, rfl, rfl, by simp⟩
              sig_idx := fun r h10 => by
                by_cases hr : r = r0
                · subst r
                  refine ⟨c.history.length, ?_, ?_, ?_, ?_⟩
                  · simp [stNat, fixedVariant, Occurrence.event?]
                  · simp [Occurrence.program?]
                  · intro i x hi _ _
                    rcases getElem?_append_one hi with ⟨hlt, _⟩ | ⟨heq, _⟩ <;> omega
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨heq, _⟩
                    · exact absurd hw (inv.no_sig_before r0 (by simp [hst]) i x p ka m hi' hacc hp)
                    · exact heq
                · obtain ⟨s, hs, hsp, hle, huniq⟩ :=
                    inv.sig_idx r (by simpa [pS', Function.update_of_ne hr] using h10)
                  refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (prodAgent_inj hpr).symm hr
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq i x p ka m hi' hacc hp hw
                    · simp [Occurrence.access, stNat, Event.accesses] at hacc
                      obtain ⟨_, rfl, _⟩ := hacc
                      exact absurd hp (sigAddr_ne_of_ne (Ne.symm hr))
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                by_cases hr : r = r0
                · subst r; simp [pS'] at hlt
                · rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.no_sig_before r (by simpa [pS', Function.update_of_ne hr] using hlt)
                      i x p ka m hi' hacc hp hw
                  · simp [Occurrence.access, stNat, Event.accesses] at hacc
                    obtain ⟨_, rfl, _⟩ := hacc
                    exact absurd hp (sigAddr_ne_of_ne (Ne.symm hr))
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (prodAgent_ne_remote r0 r) }
    · -- Local GEMM CTA `gemmLocalAgent r0` fires at odd stage `1, 3, 5, 7, 9`
      have hpc := inv.pc_local r0; rw [atPC] at hpc
      rcases hst : inv.lStage r0 with ⟨stIdx, hstLt⟩
      rw [hst] at hpc
      match stIdx with
      | 0 | 2 | 4 | 6 | 8 | 10 | 11 =>
        simp [localCursor] at hpc
      | 1 | 3 | 5 | 7 =>
        -- Pure local loads from read-only `agAddr r0 r0 _` or `bAddr r0 _`
        have hstep : ∃ (pLd : Addr) (nextSt : Fin 12)
            (haccShape : (pLd = agAddr r0.val r0.val 0) ∨ (pLd = agAddr r0.val r0.val 1) ∨
              (pLd = bAddr r0.val 0) ∨ (pLd = bAddr r0.val 1)),
            nextSt.val < 10 ∧
            h = ldPlain (gemmLocalAgent r0) pLd ∧ t = [] ∧
            some (.ready (k [some (c.mem.cell pLd)])) = localCursor r0 nextSt := by
          simp [localCursor, gemmNext, Next.cursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          first
          | (refine ⟨agAddr r0.val r0.val 0, ⟨2, by decide⟩, .inl rfl, by decide, rfl, rfl, ?_⟩
             simp [localCursor, inv.own_a0 r0])
          | (refine ⟨agAddr r0.val r0.val 1, ⟨4, by decide⟩, .inr (.inl rfl), by decide, rfl, rfl, ?_⟩
             simp [localCursor, inv.own_a1 r0])
          | (refine ⟨bAddr r0.val 0, ⟨6, by decide⟩, .inr (.inr (.inl rfl)), by decide, rfl, rfl, ?_⟩
             simp [localCursor, inv.b0 r0])
          | (refine ⟨bAddr r0.val 1, ⟨8, by decide⟩, .inr (.inr (.inr rfl)), by decide, rfl, rfl, ?_⟩
             simp [localCursor, inv.b1 r0, fixtureExpected_eq])
        obtain ⟨pLd, nextSt, hshape, hnextLt, rfl, rfl, hcurEq⟩ := hstep
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let lS' : Fin 2 → Fin 12 := Function.update inv.lStage r0 nextSt
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := inv.pStage, lStage := lS', rStage := inv.rStage
              pc_prod := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r r0)]; exact inv.pc_prod r
              pc_local := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simpa [lS'] using hcurEq
                · dsimp only; rw [Function.update_of_ne (fun e => hr (localAgent_inj e))]
                  simp [lS', Function.update_of_ne hr, inv.pc_local r]
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (local_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).2.1]; exact inv.pc_other b hne
              own_a := inv.own_a, b_const := inv.b_const
              rem_a0 := inv.rem_a0, rem_a1 := inv.rem_a1, sig_val := inv.sig_val
              c_local := fun r h10 => by
                by_cases hr : r = r0
                · subst r; simp [lS'] at h10; omega
                · exact inv.c_local r (by simpa [lS', Function.update_of_ne hr] using h10)
              c_remote := inv.c_remote, wait_needs_sig := inv.wait_needs_sig
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  rcases hshape with rfl | rfl | rfl | rfl
                  · exact .inr (.inl ⟨r0, rfl, rfl, .inl ⟨rfl, rfl, rfl⟩⟩)
                  · exact .inr (.inl ⟨r0, rfl, rfl, .inr (.inl ⟨rfl, rfl, rfl⟩)⟩)
                  · exact .inr (.inl ⟨r0, rfl, rfl, .inr (.inr (.inl ⟨rfl, rfl, rfl⟩))⟩)
                  · exact .inr (.inl ⟨r0, rfl, rfl, .inr (.inr (.inr (.inl ⟨rfl, rfl, rfl⟩)))⟩)
              sig_idx := fun r h10 => by
                obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                · intro i x hi hpr ha
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact hle i x hi' hpr ha
                  · simp [Occurrence.program?] at hpr
                    exact absurd hpr.symm (prodAgent_ne_local r r0)
                · intro i x p ka m hi hacc hp hw
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact huniq i x p ka m hi' hacc hp hw
                  · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                    obtain ⟨rfl, _, _⟩ := hacc; cases hw
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (local_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, _, _⟩ := hacc; cases hw
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (local_ne_remote r0 r) }
      | 9 =>
        -- `gStC`: plain store of `fixtureExpected r0 r0` to `cAddr r0 r0`
        simp [localCursor, gemmNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let lS' : Fin 2 → Fin 12 := Function.update inv.lStage r0 ⟨10, by decide⟩
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := inv.pStage, lStage := lS', rStage := inv.rStage
              pc_prod := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_local r r0)]; exact inv.pc_prod r
              pc_local := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [lS', localCursor]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (localAgent_inj e))]
                  simp [lS', Function.update_of_ne hr, inv.pc_local r]
              pc_remote := fun r => by
                dsimp only; rw [Function.update_of_ne (local_ne_remote r0 r).symm]; exact inv.pc_remote r
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).2.1]; exact inv.pc_other b hne
              own_a := fun r k => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _)]
                exact inv.own_a r k
              b_const := fun r k => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (bAddr_ne_c _ _ _ _)]
                exact inv.b_const r k
              rem_a0 := fun r h4 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _)]
                exact inv.rem_a0 r h4
              rem_a1 := fun r h8 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _)]
                exact inv.rem_a1 r h8
              sig_val := fun r => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (sigAddr_ne_c _ _ _ _)]
                exact inv.sig_val r
              c_local := fun r h10 => by
                by_cases hr : r = r0
                · subst r; dsimp only [agGemmLaunch]; exact canonicalCellWrites.read_same ..
                · have hne : cAddr r.val r.val ≠ cAddr r0.val r0.val := by
                    fin_cases r <;> fin_cases r0 <;> first | contradiction | decide
                  dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ hne]
                  exact inv.c_local r (by simpa [lS', Function.update_of_ne hr] using h10)
              c_remote := fun r h12 => by
                have hne : cAddr r.val (otherRank r).val ≠ cAddr r0.val r0.val := by
                  fin_cases r <;> fin_cases r0 <;> decide
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ hne]
                exact inv.c_remote r h12
              wait_needs_sig := inv.wait_needs_sig
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inr (.inl ⟨r0, rfl, rfl, by simp⟩)
              sig_idx := fun r h10 => by
                obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                · intro i x hi hpr ha
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact hle i x hi' hpr ha
                  · simp [Occurrence.program?] at hpr
                    exact absurd hpr.symm (prodAgent_ne_local r r0)
                · intro i x p ka m hi hacc hp hw
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact huniq i x p ka m hi' hacc hp hw
                  · simp [Occurrence.access, stNat, Event.accesses] at hacc
                    obtain ⟨_, rfl, _⟩ := hacc
                    exact absurd hp (sigAddr_ne_c _ _ _ _).symm
              wait_idx := fun r h2 => by
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact hge i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (local_ne_remote r0 r)
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨_, rfl, _⟩ := hacc
                  exact absurd hp (sigAddr_ne_c _ _ _ _).symm
              no_rem_before := fun r hlt i x hi hpr ha => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_rem_before r hlt i x hi' hpr ha
                · simp [Occurrence.program?] at hpr
                  exact absurd hpr (local_ne_remote r0 r) }
    · -- Remote GEMM CTA `gemmRemoteAgent r0` fires at odd stage `1, 3, 5, 7, 9, 11`
      have hpc := inv.pc_remote r0; rw [atPC] at hpc
      rcases hst : inv.rStage r0 with ⟨stIdx, hstLt⟩
      rw [hst] at hpc
      match stIdx with
      | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 13 =>
        simp [remoteCursor] at hpc
      | 1 =>
        -- `gWait`: `T.wait_eq(sigAddr r0 (otherRank r0), 1, sys, acquire)`
        simp [remoteCursor, gemmNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil
          cases hfire with
          | wait _ _ _ _ _ old hread henab =>
            have hsig1 : 10 ≤ (inv.pStage r0).val := by
              by_contra hlt
              have h0 := inv.sig_val r0
              simp [hlt] at h0
              simp only [Machine.count?] at hread
              rw [h0] at hread
              simp [MemCell.readAs, MemCell.of] at hread
              subst hread
              simp [Cmp.holds] at henab
            obtain ⟨s, hs, hsp, _, _⟩ := inv.sig_idx r0 hsig1
            have hslt : s < c.history.length := by
              obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hs
              exact hist_lt_len hx
            let rS' : Fin 2 → Fin 14 := Function.update inv.rStage r0 ⟨2, by decide⟩
            refine Nonempty.intro
              { pending_empty := inv.pending_empty
                pStage := inv.pStage, lStage := inv.lStage, rStage := rS'
                pc_prod := fun r => by
                  dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r r0)]; exact inv.pc_prod r
                pc_local := fun r => by
                  dsimp only; rw [Function.update_of_ne (local_ne_remote r r0)]; exact inv.pc_local r
                pc_remote := fun r => by
                  by_cases hr : r = r0
                  · subst r; dsimp only; rw [Function.update_self]; simp [rS', remoteCursor]
                  · dsimp only; rw [Function.update_of_ne (fun e => hr (remoteAgent_inj e))]
                    simp [rS', Function.update_of_ne hr, inv.pc_remote r]
                pc_other := fun b hne => by
                  dsimp only; rw [Function.update_of_ne (hne r0).2.2]; exact inv.pc_other b hne
                own_a := inv.own_a, b_const := inv.b_const
                rem_a0 := inv.rem_a0, rem_a1 := inv.rem_a1, sig_val := inv.sig_val
                c_local := inv.c_local
                c_remote := fun r h12 => by
                  by_cases hr : r = r0
                  · subst r; simp [rS'] at h12
                  · exact inv.c_remote r (by simpa [rS', Function.update_of_ne hr] using h12)
                wait_needs_sig := fun r h2 => by
                  by_cases hr : r = r0
                  · subst r; exact hsig1
                  · exact inv.wait_needs_sig r (by simpa [rS', Function.update_of_ne hr] using h2)
                hist_access := fun i x p ka m hi hacc => by
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i x p ka m hi' hacc
                  · simp [Occurrence.access, waitEqOne, Event.accesses] at hacc
                    obtain ⟨rfl, rfl, rfl⟩ := hacc
                    exact .inr (.inr ⟨r0, rfl, rfl, .inl ⟨rfl, rfl, rfl⟩⟩)
                sig_idx := fun r h10 => by
                  obtain ⟨s', hs', hsp', hle', huniq'⟩ := inv.sig_idx r h10
                  refine ⟨s', bind_append_left hs', bind_append_left hsp', ?_, ?_⟩
                  · intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hle' i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd hpr.symm (prodAgent_ne_remote r r0)
                  · intro i x p ka m hi hacc hp hw
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact huniq' i x p ka m hi' hacc hp hw
                    · simp [Occurrence.access, waitEqOne, Event.accesses] at hacc
                      obtain ⟨rfl, _, _⟩ := hacc; cases hw
                wait_idx := fun r h2 => by
                  by_cases hr : r = r0
                  · subst r
                    refine ⟨s, c.history.length, hslt, bind_append_left hs, bind_append_left hsp,
                      ?_, ?_, ?_⟩
                    · simp [waitEqOne, Occurrence.event?]
                    · simp [Occurrence.program?]
                    · intro i x hi hpr ha
                      rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨heq, _⟩
                      · exact absurd ha (inv.no_rem_before r0 (by simp [hst]) i x hi' hpr)
                      · omega
                  · obtain ⟨s', w', hsw', hs', hsp', hw', hwp', hge'⟩ :=
                      inv.wait_idx r (by simpa [rS', Function.update_of_ne hr] using h2)
                    refine ⟨s', w', hsw', bind_append_left hs', bind_append_left hsp',
                      bind_append_left hw', bind_append_left hwp', ?_⟩
                    intro i x hi hpr ha
                    rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact hge' i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (remoteAgent_inj hpr).symm hr
                no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                  · simp [Occurrence.access, waitEqOne, Event.accesses] at hacc
                    obtain ⟨rfl, _, _⟩ := hacc; cases hw
                no_rem_before := fun r hlt i x hi hpr ha => by
                  by_cases hr : r = r0
                  · subst r; simp [rS'] at hlt
                  · rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                    · exact inv.no_rem_before r (by simpa [rS', Function.update_of_ne hr] using hlt)
                        i x hi' hpr ha
                    · simp [Occurrence.program?] at hpr
                      exact absurd (remoteAgent_inj hpr).symm hr }
      | 3 | 5 | 7 | 9 =>
        -- Loads after `gWait` fired: `10 ≤ pStage r0`, so `agAddr r0 (otherRank r0) 0/1` hold `fixtureA`
        have h2r0 : 2 ≤ (inv.rStage r0).val := by simp [hst]
        have hpDone : 10 ≤ (inv.pStage r0).val := inv.wait_needs_sig r0 h2r0
        have ha0 := inv.rem_a0 r0 (by omega)
        have ha1 := inv.rem_a1 r0 (by omega)
        have hstep : ∃ (pLd : Addr) (nextSt : Fin 14)
            (haccShape : (pLd = agAddr r0.val (otherRank r0).val 0) ∨
              (pLd = agAddr r0.val (otherRank r0).val 1) ∨
              (pLd = bAddr r0.val 0) ∨ (pLd = bAddr r0.val 1)),
            2 ≤ nextSt.val ∧ nextSt.val < 12 ∧
            h = ldPlain (gemmRemoteAgent r0) pLd ∧ t = [] ∧
            some (.ready (k [some (c.mem.cell pLd)])) = remoteCursor r0 nextSt := by
          simp [remoteCursor, gemmNext, Next.cursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          first
          | (refine ⟨agAddr r0.val (otherRank r0).val 0, ⟨4, by decide⟩, .inl rfl,
              by decide, by decide, rfl, rfl, ?_⟩
             simp [remoteCursor, ha0])
          | (refine ⟨agAddr r0.val (otherRank r0).val 1, ⟨6, by decide⟩, .inr (.inl rfl),
              by decide, by decide, rfl, rfl, ?_⟩
             simp [remoteCursor, ha1])
          | (refine ⟨bAddr r0.val 0, ⟨8, by decide⟩, .inr (.inr (.inl rfl)),
              by decide, by decide, rfl, rfl, ?_⟩
             simp [remoteCursor, inv.b0 r0])
          | (refine ⟨bAddr r0.val 1, ⟨10, by decide⟩, .inr (.inr (.inr rfl)),
              by decide, by decide, rfl, rfl, ?_⟩
             simp [remoteCursor, inv.b1 r0, fixtureExpected_eq])
        obtain ⟨pLd, nextSt, hshape, hnextGe2, hnextLt12, rfl, rfl, hcurEq⟩ := hstep
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let rS' : Fin 2 → Fin 14 := Function.update inv.rStage r0 nextSt
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := inv.pStage, lStage := inv.lStage, rStage := rS'
              pc_prod := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r r0)]; exact inv.pc_prod r
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (local_ne_remote r r0)]; exact inv.pc_local r
              pc_remote := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simpa [rS'] using hcurEq
                · dsimp only; rw [Function.update_of_ne (fun e => hr (remoteAgent_inj e))]
                  simp [rS', Function.update_of_ne hr, inv.pc_remote r]
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).2.2]; exact inv.pc_other b hne
              own_a := inv.own_a, b_const := inv.b_const
              rem_a0 := inv.rem_a0, rem_a1 := inv.rem_a1, sig_val := inv.sig_val
              c_local := inv.c_local
              c_remote := fun r h12 => by
                by_cases hr : r = r0
                · subst r; simp [rS'] at h12; omega
                · exact inv.c_remote r (by simpa [rS', Function.update_of_ne hr] using h12)
              wait_needs_sig := fun r h2 => by
                by_cases hr : r = r0
                · subst r; exact hpDone
                · exact inv.wait_needs_sig r (by simpa [rS', Function.update_of_ne hr] using h2)
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  rcases hshape with rfl | rfl | rfl | rfl
                  · exact .inr (.inr ⟨r0, rfl, rfl, .inr (.inl ⟨rfl, rfl, rfl⟩)⟩)
                  · exact .inr (.inr ⟨r0, rfl, rfl, .inr (.inr (.inl ⟨rfl, rfl, rfl⟩))⟩)
                  · exact .inr (.inr ⟨r0, rfl, rfl, .inr (.inr (.inr (.inl ⟨rfl, rfl, rfl⟩)))⟩)
                  · exact .inr (.inr ⟨r0, rfl, rfl, by simp⟩)
              sig_idx := fun r h10 => by
                obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                · intro i x hi hpr ha
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact hle i x hi' hpr ha
                  · simp [Occurrence.program?] at hpr
                    exact absurd hpr.symm (prodAgent_ne_remote r r0)
                · intro i x p ka m hi hacc hp hw
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact huniq i x p ka m hi' hacc hp hw
                  · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                    obtain ⟨rfl, _, _⟩ := hacc; cases hw
              wait_idx := fun r h2 => by
                have h2' : 2 ≤ (inv.rStage r).val := by
                  by_cases hr : r = r0
                  · subst r; exact h2r0
                  · simpa [rS', Function.update_of_ne hr] using h2
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2'
                have hwlt : w < c.history.length := by
                  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hw
                  exact hist_lt_len hx
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨heq, _⟩
                · exact hge i x hi' hpr ha
                · omega
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, ldPlain, Event.accesses] at hacc
                  obtain ⟨rfl, _, _⟩ := hacc; cases hw
              no_rem_before := fun r hlt i x hi hpr ha => by
                by_cases hr : r = r0
                · subst r; simp [rS'] at hlt; omega
                · rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.no_rem_before r (by simpa [rS', Function.update_of_ne hr] using hlt)
                      i x hi' hpr ha
                  · simp [Occurrence.program?] at hpr
                    exact absurd (remoteAgent_inj hpr).symm hr }
      | 11 =>
        -- `gStC`: plain store of `fixtureExpected r0 (otherRank r0)` to `cAddr r0 (otherRank r0)`
        have h2r0 : 2 ≤ (inv.rStage r0).val := by simp [hst]
        have hpDone : 10 ≤ (inv.pStage r0).val := inv.wait_needs_sig r0 h2r0
        simp [remoteCursor, gemmNext, Next.cursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        cases events with
        | cons _ _ _ hfire hnil =>
          cases hnil; cases hfire
          let rS' : Fin 2 → Fin 14 := Function.update inv.rStage r0 ⟨12, by decide⟩
          refine Nonempty.intro
            { pending_empty := inv.pending_empty
              pStage := inv.pStage, lStage := inv.lStage, rStage := rS'
              pc_prod := fun r => by
                dsimp only; rw [Function.update_of_ne (prodAgent_ne_remote r r0)]; exact inv.pc_prod r
              pc_local := fun r => by
                dsimp only; rw [Function.update_of_ne (local_ne_remote r r0)]; exact inv.pc_local r
              pc_remote := fun r => by
                by_cases hr : r = r0
                · subst r; dsimp only; rw [Function.update_self]; simp [rS', remoteCursor]
                · dsimp only; rw [Function.update_of_ne (fun e => hr (remoteAgent_inj e))]
                  simp [rS', Function.update_of_ne hr, inv.pc_remote r]
              pc_other := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne r0).2.2]; exact inv.pc_other b hne
              own_a := fun r k => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _)]
                exact inv.own_a r k
              b_const := fun r k => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (bAddr_ne_c _ _ _ _)]
                exact inv.b_const r k
              rem_a0 := fun r h4 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _)]
                exact inv.rem_a0 r h4
              rem_a1 := fun r h8 => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (agAddr_ne_c _ _ _ _ _)]
                exact inv.rem_a1 r h8
              sig_val := fun r => by
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ (sigAddr_ne_c _ _ _ _)]
                exact inv.sig_val r
              c_local := fun r h10 => by
                have hne : cAddr r.val r.val ≠ cAddr r0.val (otherRank r0).val := by
                  fin_cases r <;> fin_cases r0 <;> decide
                dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ hne]
                exact inv.c_local r h10
              c_remote := fun r h12 => by
                by_cases hr : r = r0
                · subst r; dsimp only [agGemmLaunch]; exact canonicalCellWrites.read_same ..
                · have hne : cAddr r.val (otherRank r).val ≠ cAddr r0.val (otherRank r0).val := by
                    fin_cases r <;> fin_cases r0 <;> first | contradiction | decide
                  dsimp only [agGemmLaunch, Fin.val_zero, Fin.val_one]; rw [canonicalCellWrites.read_other _ _ _ _ hne]
                  exact inv.c_remote r (by simpa [rS', Function.update_of_ne hr] using h12)
              wait_needs_sig := fun r h2 => by
                by_cases hr : r = r0
                · subst r; exact hpDone
                · exact inv.wait_needs_sig r (by simpa [rS', Function.update_of_ne hr] using h2)
              hist_access := fun i x p ka m hi hacc => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.hist_access i x p ka m hi' hacc
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .inr (.inr ⟨r0, rfl, rfl, by simp⟩)
              sig_idx := fun r h10 => by
                obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r h10
                refine ⟨s, bind_append_left hs, bind_append_left hsp, ?_, ?_⟩
                · intro i x hi hpr ha
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact hle i x hi' hpr ha
                  · simp [Occurrence.program?] at hpr
                    exact absurd hpr.symm (prodAgent_ne_remote r r0)
                · intro i x p ka m hi hacc hp hw
                  rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact huniq i x p ka m hi' hacc hp hw
                  · simp [Occurrence.access, stNat, Event.accesses] at hacc
                    obtain ⟨_, rfl, _⟩ := hacc
                    exact absurd hp (sigAddr_ne_c _ _ _ _).symm
              wait_idx := fun r h2 => by
                have h2' : 2 ≤ (inv.rStage r).val := by
                  by_cases hr : r = r0
                  · subst r; exact h2r0
                  · simpa [rS', Function.update_of_ne hr] using h2
                obtain ⟨s, w, hsw, hs, hsp, hw, hwp, hge⟩ := inv.wait_idx r h2'
                have hwlt : w < c.history.length := by
                  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hw
                  exact hist_lt_len hx
                refine ⟨s, w, hsw, bind_append_left hs, bind_append_left hsp,
                  bind_append_left hw, bind_append_left hwp, ?_⟩
                intro i x hi hpr ha
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨heq, _⟩
                · exact hge i x hi' hpr ha
                · omega
              no_sig_before := fun r hlt i x p ka m hi hacc hp hw => by
                rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                · exact inv.no_sig_before r hlt i x p ka m hi' hacc hp hw
                · simp [Occurrence.access, stNat, Event.accesses] at hacc
                  obtain ⟨_, rfl, _⟩ := hacc
                  exact absurd hp (sigAddr_ne_c _ _ _ _).symm
              no_rem_before := fun r hlt i x hi hpr ha => by
                by_cases hr : r = r0
                · subst r; simp [rS'] at hlt
                · rcases getElem?_append_one hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
                  · exact inv.no_rem_before r (by simpa [rS', Function.update_of_ne hr] using hlt)
                      i x hi' hpr ha
                  · simp [Occurrence.program?] at hpr
                    exact absurd (remoteAgent_inj hpr).symm hr }
  | deliver hout _ _ _ _ _ _ =>
    rw [inv.pending_empty] at hout; simp at hout

private theorem fixedInv_run {sched : Schedule} {f : Config AGPC}
    (hrun : Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial agInit) sched f) :
    Nonempty (FixedInv f) := by
  suffices ∀ {c f : Config AGPC} {sched : Schedule},
      Nonempty (FixedInv c) → Run (agGemmLaunch fixedVariant) c sched f → Nonempty (FixedInv f) from
    this fixedInv_initial hrun
  intro c f sched hinv hrun
  induction hrun with
  | nil => exact hinv
  | cons st _ ih => exact ih (fixedInv_step hinv st)

/-! ### 5.1 Fault Freedom, DRF, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` -/

private theorem no_inFlight_of_structural {v : AGVariant} {f : Config AGPC}
    (sinv : StructuralInv v f) (p : Addr) : ¬ InFlight f.trace p := by
  rintro ⟨t, hpos, _⟩
  have hinit : 0 < f.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    simp only [Transfer.pending] at hpos; omega
  obtain ⟨ae, hmem, hdec⟩ := List.countP_pos_iff.mp hinit
  have heq : ae.2 = .initiate t := of_decide_eq_true hdec
  simp only [Machine.trace, List.mem_filterMap] at hmem
  obtain ⟨x, hx, hev⟩ := hmem
  have : x.event? = some (ae.1, .initiate t) := by rw [hev, ← heq]
  exact (sinv.hist_ok x hx).2.1 ae.1 t this

private theorem no_pendingFence_of_empty {s : Machine} (hp : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> rw [hp] at hold <;> cases hold

private theorem accessible_global_true (a : Agent) (p : Addr) (hp : ∃ r, p.space = .global r) :
    AccessibleAt (fun _ => Bool.true) a p := by
  obtain ⟨r, hr⟩ := hp
  simp [AccessibleAt, Accessible, hr]

private theorem agGemm_accessible_of_fixed {f : Config AGPC} (inv : FixedInv f)
    (a : Agent) (h : Emission) (t : List Emission) (k : List (Option MemCell) → AGPC)
    (hpc : f.pc a = some (.waiting h t k)) :
    t = [] ∧ h.actor = a ∧ h.event.AccessibleBy (agGemmLaunch fixedVariant).symm a ∧
    ((∃ (p : Addr) (m : Mode), h = ldPlain a p ∧ (∃ r, p.space = .global r) ∧ m = .plain) ∨
     (∃ (p : Addr) (m : Mode) (n : Nat), h = stNat a p m n ∧ (∃ r, p.space = .global r)) ∨
     (∃ r : Fin 2, a = gemmRemoteAgent r ∧ h = waitEqOne a (sigAddr r.val (otherRank r).val))) := by
  have hcases : (∃ r : Fin 2, a = prodAgent r) ∨
      (∃ r : Fin 2, a = gemmLocalAgent r) ∨
      (∃ r : Fin 2, a = gemmRemoteAgent r) := by
    by_cases h0 : a = prodAgent 0; · exact .inl ⟨0, h0⟩
    by_cases h1 : a = prodAgent 1; · exact .inl ⟨1, h1⟩
    by_cases h2 : a = gemmLocalAgent 0; · exact .inr (.inl ⟨0, h2⟩)
    by_cases h3 : a = gemmLocalAgent 1; · exact .inr (.inl ⟨1, h3⟩)
    by_cases h4 : a = gemmRemoteAgent 0; · exact .inr (.inr ⟨0, h4⟩)
    by_cases h5 : a = gemmRemoteAgent 1; · exact .inr (.inr ⟨1, h5⟩)
    exfalso
    have hnone := inv.pc_other a (fun r => by fin_cases r <;> exact ⟨‹_›, ‹_›, ‹_›⟩)
    rw [hnone] at hpc; cases hpc
  rcases hcases with ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩
  · have hpc' := inv.pc_prod r; rw [hpc] at hpc'
    rcases hst : inv.pStage r with ⟨stIdx, hlt⟩; rw [hst] at hpc'
    match stIdx with
    | 0 | 2 | 4 | 6 | 8 | 10 | 11 => simp [prodCursor] at hpc'
    | 1 =>
      simp [prodCursor, prodNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inl ⟨_, .plain, rfl, ⟨_, rfl⟩, rfl⟩⟩
      rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, agAddr]
    | 3 =>
      simp [prodCursor, prodNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inr (.inl ⟨_, .plain, _, rfl, ⟨_, rfl⟩⟩)⟩
      rintro _ _ _ h1; simp [stNat, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, agAddr]
    | 5 =>
      simp [prodCursor, prodNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inl ⟨_, .plain, rfl, ⟨_, rfl⟩, rfl⟩⟩
      rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, agAddr]
    | 7 =>
      simp [prodCursor, prodNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inr (.inl ⟨_, .plain, _, rfl, ⟨_, rfl⟩⟩)⟩
      rintro _ _ _ h1; simp [stNat, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, agAddr]
    | 9 =>
      simp [prodCursor, prodNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inr (.inl ⟨_, _, _, rfl, ⟨_, rfl⟩⟩)⟩
      rintro _ _ _ h1; simp [stNat, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, sigAddr]
  · have hpc' := inv.pc_local r; rw [hpc] at hpc'
    rcases hst : inv.lStage r with ⟨stIdx, hlt⟩; rw [hst] at hpc'
    match stIdx with
    | 0 | 2 | 4 | 6 | 8 | 10 | 11 => simp [localCursor] at hpc'
    | 1 | 3 =>
      simp [localCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inl ⟨_, .plain, rfl, ⟨_, rfl⟩, rfl⟩⟩
      rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, agAddr]
    | 5 | 7 =>
      simp [localCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inl ⟨_, .plain, rfl, ⟨_, rfl⟩, rfl⟩⟩
      rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, bAddr]
    | 9 =>
      simp [localCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inr (.inl ⟨_, .plain, _, rfl, ⟨_, rfl⟩⟩)⟩
      rintro _ _ _ h1; simp [stNat, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, cAddr]
  · have hpc' := inv.pc_remote r; rw [hpc] at hpc'
    rcases hst : inv.rStage r with ⟨stIdx, hlt⟩; rw [hst] at hpc'
    match stIdx with
    | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 13 => simp [remoteCursor] at hpc'
    | 1 =>
      simp [remoteCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inr (.inr ⟨r, rfl, rfl⟩)⟩
      rintro _ _ _ h1; simp [waitEqOne, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, sigAddr]
    | 3 | 5 =>
      simp [remoteCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inl ⟨_, .plain, rfl, ⟨_, rfl⟩, rfl⟩⟩
      rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, agAddr]
    | 7 | 9 =>
      simp [remoteCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inl ⟨_, .plain, rfl, ⟨_, rfl⟩, rfl⟩⟩
      rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, bAddr]
    | 11 =>
      simp [remoteCursor, gemmNext, Next.cursor] at hpc'
      obtain ⟨rfl, rfl, _⟩ := hpc'
      refine ⟨rfl, rfl, ?_, .inr (.inl ⟨_, .plain, _, rfl, ⟨_, rfl⟩⟩)⟩
      rintro _ _ _ h1; simp [stNat, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, fixedVariant, cAddr]

theorem agGemm_noFault :
    ∀ sched f, Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial agInit) sched f →
      ¬ Fault (agGemmLaunch fixedVariant) f := by
  intro sched f hrun hfault
  obtain ⟨inv⟩ := fixedInv_run hrun
  have sinv := structuralInv_run hrun
  rcases hfault with ⟨a, cursor, hpc, hnostep, hnotblk⟩ | ⟨o, ho, _⟩
  · cases cursor with
    | ready pc =>
      apply hnostep
      refine ⟨_, step.segment hpc rfl rfl ?_ rfl⟩
      intro p hp; simp [agGemmLaunch, agProgram] at hp
    | waiting h t k =>
      obtain ⟨rfl, hact, hacc, hkind⟩ := agGemm_accessible_of_fixed inv a h t k hpc
      have hown : ∀ x ∈ [h], x.actor.within a := by
        intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a
      have hfree : ∀ ka p m, (ka, p, m) ∈ h.event.accesses → ¬ InFlight f.trace p :=
        fun _ p _ _ => no_inFlight_of_structural sinv p
      have hord : ¬ PendingFence f.toMachine h := no_pendingFence_of_empty inv.pending_empty h
      rcases hkind with ⟨p, _, rfl, _, _⟩ | ⟨p, m, n, rfl, _⟩ | ⟨r, rfl, rfl⟩
      · exact hnostep ⟨_, step.fire hpc hown
          (.cons hacc hfree hord (.load _ _ _) (.nil _))⟩
      · exact hnostep ⟨_, step.fire hpc hown
          (.cons hacc hfree hord (.store _ _ _ _) (.nil _))⟩
      · by_cases hsig : 10 ≤ (inv.pStage r).val
        · have hv := inv.sig_val r; simp [hsig] at hv
          exact hnostep ⟨_, step.fire hpc hown
            (.cons hacc hfree hord
              (.wait _ _ _ _ _ 1 (by simp only [Machine.count?]; rw [hv]; simp [MemCell.readAs, MemCell.of]) rfl) (.nil _))⟩
        · apply hnotblk
          refine ⟨hown, [], waitEqOne (gemmRemoteAgent r) (sigAddr r.val (otherRank r).val),
            [], f.toMachine, [], rfl, .nil _, hacc, hfree, .inr ?_⟩
          have hv := inv.sig_val r; simp [hsig] at hv
          exact ⟨.word (sigAddr r.val (otherRank r).val), .eq, 1, sysAcq, 0, rfl, rfl,
            by simp only [Machine.count?]; rw [hv]; simp [MemCell.readAs, MemCell.of], by simp [Cmp.holds]⟩
  · rw [inv.pending_empty] at ho; cases ho

private theorem directHB_po {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hij, .inl ⟨a, hpx, hpy⟩⟩

theorem agGemm_drf : DRF (agGemmLaunch fixedVariant) agInit := by
  intro sched f hrun hrace
  obtain ⟨inv⟩ := fixedInv_run hrun
  obtain ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hx, hy, hacc1, hacc2, hwr, hnotAt, hnoHB⟩ := hrace
  have hs1 := inv.hist_access i x p k1 m1 hx hacc1
  have hs2 := inv.hist_access j y p k2 m2 hy hacc2
  -- Same-program case: directly ordered by PO
  have hsame : ∀ a, x.program? = some a → y.program? = some a → False :=
    fun a hpx hpy => hnoHB (directHB_po hij hx hy hpx hpy)
  rcases hs1 with ⟨r1, hpx1, hox1, he1⟩ | ⟨r1, hpx1, hox1, he1⟩ | ⟨r1, hpx1, hox1, he1⟩ <;>
  rcases hs2 with ⟨r2, hpx2, hox2, he2⟩ | ⟨r2, hpx2, hox2, he2⟩ | ⟨r2, hpx2, hox2, he2⟩
  · -- prod r1 vs prod r2
    by_cases heq : r1 = r2
    · subst heq; exact hsame _ hpx1 hpx2
    · rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
      rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
      first
      | (simp [AccessKind.writes] at hwr; done)
      | (fin_cases r1 <;> fin_cases r2 <;> first | exact absurd rfl heq | exact absurd hp2 (by decide))
  · -- prod r1 vs local r2
    rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
    first
    | (simp [AccessKind.writes] at hwr; done)
    | (fin_cases r1 <;> fin_cases r2 <;> exact absurd hp2 (by decide))
  · -- prod r1 vs remote r2 (the ONLY cross-CTA shared cells: `sigAddr` and `agAddr r (otherRank r) k`)
    rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩
    all_goals try (simp [AccessKind.writes] at hwr; done)
    all_goals try (fin_cases r1 <;> fin_cases r2 <;> exact absurd hp2 (by decide))
    · -- Case 1: `prod r1` stores `agAddr r1 (otherRank r1) 0`, `remote r2` loads it
      have hr : r1 = r2 := by
        fin_cases r1 <;> fin_cases r2 <;> first | rfl | exact absurd hp2 (by decide)
      subst hr
      have hrGe2 : 2 ≤ (inv.rStage r1).val := by
        by_contra hlt
        exact inv.no_rem_before r1 (by omega) j y hy hpx2 ⟨_, _, _, hacc2⟩
      have hpGe10 : 10 ≤ (inv.pStage r1).val := inv.wait_needs_sig r1 hrGe2
      obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r1 hpGe10
      obtain ⟨s', w, hsw, hs', hsp', hw, hwp, hge⟩ := inv.wait_idx r1 hrGe2
      have hss' : s' = s := by
        obtain ⟨xs', hxs', hevs'⟩ := Option.bind_eq_some_iff.mp hs'
        have haccs' : xs'.access (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release) := by
          cases xs' with
          | issued _ e =>
            simp [Occurrence.event?] at hevs'
            obtain ⟨_, hev⟩ := hevs'
            simp [Occurrence.access, hev, Event.accesses]
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hevs'
        exact huniq s' xs' (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release)
          hxs' haccs' rfl rfl
      subst s'
      have his : i < s := by
        have hle' := hle i x hx hpx1 ⟨_, _, _, hacc1⟩
        have hne : i ≠ s := by
          intro heq; subst heq
          rw [hx] at hs
          cases x with
          | issued _ e =>
            simp [Occurrence.event?] at hs
            obtain ⟨_, hev⟩ := hs
            simp [Occurrence.access, hev, Event.accesses] at hacc1
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hs
        omega
      have hwj : w < j := by
        have hge' := hge j y hy hpx2 ⟨_, _, _, hacc2⟩
        have hne : w ≠ j := by
          intro heq; subst heq
          rw [hy] at hw
          cases y with
          | issued _ e =>
            simp [Occurrence.event?] at hw
            obtain ⟨_, hev⟩ := hw
            simp [Occurrence.access, hev, Event.accesses] at hacc2
            exact agAddr_ne_sig _ _ _ _ _ hacc2.1
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hw
        omega
      have hPO1 : HB (agGemmLaunch fixedVariant) f.history (agAddr r1.val (otherRank r1).val 0) i s := by
        obtain ⟨xs, hxs, hps⟩ := Option.bind_eq_some_iff.mp hsp
        exact directHB_po his hx hxs hpx1 hps
      have hRF : ReadsFrom f.history s w (.word (sigAddr r1.val (otherRank r1).val)) := by
        refine ⟨hsw, ?_, by simp [Counter.IsBarrier]⟩
        intro t z ht1 ht2 hz kz mz haccz hkz
        have hts := huniq t z (sigAddr r1.val (otherRank r1).val) kz mz hz haccz rfl hkz
        omega
      have hSync : HB (agGemmLaunch fixedVariant) f.history (agAddr r1.val (otherRank r1).val 0) s w :=
        SyncEdge.hb_of_readsFrom
          (fixed_pull_scopeConsistent (prodAgent r1) (gemmRemoteAgent r1)
            (sigAddr r1.val (otherRank r1).val) (agAddr r1.val (otherRank r1).val 0) .global).2.1
          hs hw rfl hRF
      have hPO2 : HB (agGemmLaunch fixedVariant) f.history (agAddr r1.val (otherRank r1).val 0) w j := by
        obtain ⟨xw, hxw, hpw⟩ := Option.bind_eq_some_iff.mp hwp
        exact directHB_po hwj hxw hy hpw hpx2
      exact hnoHB ((hPO1.trans hSync).trans hPO2)
    · -- Case 2: `prod r1` stores `agAddr r1 (otherRank r1) 1`, `remote r2` loads it
      have hr : r1 = r2 := by
        fin_cases r1 <;> fin_cases r2 <;> first | rfl | exact absurd hp2 (by decide)
      subst hr
      have hrGe2 : 2 ≤ (inv.rStage r1).val := by
        by_contra hlt
        exact inv.no_rem_before r1 (by omega) j y hy hpx2 ⟨_, _, _, hacc2⟩
      have hpGe10 : 10 ≤ (inv.pStage r1).val := inv.wait_needs_sig r1 hrGe2
      obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r1 hpGe10
      obtain ⟨s', w, hsw, hs', hsp', hw, hwp, hge⟩ := inv.wait_idx r1 hrGe2
      have hss' : s' = s := by
        obtain ⟨xs', hxs', hevs'⟩ := Option.bind_eq_some_iff.mp hs'
        have haccs' : xs'.access (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release) := by
          cases xs' with
          | issued _ e =>
            simp [Occurrence.event?] at hevs'
            obtain ⟨_, hev⟩ := hevs'
            simp [Occurrence.access, hev, Event.accesses]
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hevs'
        exact huniq s' xs' (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release)
          hxs' haccs' rfl rfl
      subst s'
      have his : i < s := by
        have hle' := hle i x hx hpx1 ⟨_, _, _, hacc1⟩
        have hne : i ≠ s := by
          intro heq; subst heq
          rw [hx] at hs
          cases x with
          | issued _ e =>
            simp [Occurrence.event?] at hs
            obtain ⟨_, hev⟩ := hs
            simp [Occurrence.access, hev, Event.accesses] at hacc1
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hs
        omega
      have hwj : w < j := by
        have hge' := hge j y hy hpx2 ⟨_, _, _, hacc2⟩
        have hne : w ≠ j := by
          intro heq; subst heq
          rw [hy] at hw
          cases y with
          | issued _ e =>
            simp [Occurrence.event?] at hw
            obtain ⟨_, hev⟩ := hw
            simp [Occurrence.access, hev, Event.accesses] at hacc2
            exact agAddr_ne_sig _ _ _ _ _ hacc2.1
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hw
        omega
      have hPO1 : HB (agGemmLaunch fixedVariant) f.history (agAddr r1.val (otherRank r1).val 1) i s := by
        obtain ⟨xs, hxs, hps⟩ := Option.bind_eq_some_iff.mp hsp
        exact directHB_po his hx hxs hpx1 hps
      have hRF : ReadsFrom f.history s w (.word (sigAddr r1.val (otherRank r1).val)) := by
        refine ⟨hsw, ?_, by simp [Counter.IsBarrier]⟩
        intro t z ht1 ht2 hz kz mz haccz hkz
        have hts := huniq t z (sigAddr r1.val (otherRank r1).val) kz mz hz haccz rfl hkz
        omega
      have hSync : HB (agGemmLaunch fixedVariant) f.history (agAddr r1.val (otherRank r1).val 1) s w :=
        SyncEdge.hb_of_readsFrom
          (fixed_pull_scopeConsistent (prodAgent r1) (gemmRemoteAgent r1)
            (sigAddr r1.val (otherRank r1).val) (agAddr r1.val (otherRank r1).val 1) .global).2.1
          hs hw rfl hRF
      have hPO2 : HB (agGemmLaunch fixedVariant) f.history (agAddr r1.val (otherRank r1).val 1) w j := by
        obtain ⟨xw, hxw, hpw⟩ := Option.bind_eq_some_iff.mp hwp
        exact directHB_po hwj hxw hy hpw hpx2
      exact hnoHB ((hPO1.trans hSync).trans hPO2)
    · -- Case 3: `prod r1` stores `sigAddr` (`.atomic .sys .release`) vs `remote r2` waits (`sysAcq`)
      exact hnotAt (by simp [Mode.AtomicFor, sysAcq, Scope.covers])
  · -- local r1 vs prod r2
    rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
    first
    | (simp [AccessKind.writes] at hwr; done)
    | (fin_cases r1 <;> fin_cases r2 <;> exact absurd hp2 (by decide))
  · -- local r1 vs local r2
    by_cases heq : r1 = r2
    · subst heq; exact hsame _ hpx1 hpx2
    · rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
      rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
      first
      | (simp [AccessKind.writes] at hwr; done)
      | (fin_cases r1 <;> fin_cases r2 <;> first | exact absurd rfl heq | exact absurd hp2 (by decide))
  · -- local r1 vs remote r2
    rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
    first
    | (simp [AccessKind.writes] at hwr; done)
    | (fin_cases r1 <;> fin_cases r2 <;> exact absurd hp2 (by decide))
  · -- remote r1 vs prod r2 (impossible for remote load/wait to precede prod store on same rank!)
    rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩
    all_goals try (simp [AccessKind.writes] at hwr; done)
    all_goals try (fin_cases r1 <;> fin_cases r2 <;> exact absurd hp2 (by decide))
    · -- `remote r1` wait vs `prod r2` signal store: both `.atomic .sys`
      exact hnotAt (by simp [Mode.AtomicFor, sysAcq, Scope.covers])
    · -- `remote r1` load `agAddr 0` before `prod r1` store `agAddr 0`: impossible (`i ≥ w > s ≥ j`)
      have hr : r1 = r2 := by
        fin_cases r1 <;> fin_cases r2 <;> first | rfl | exact absurd hp2 (by decide)
      subst hr
      have hrGe2 : 2 ≤ (inv.rStage r1).val := by
        by_contra hlt; exact inv.no_rem_before r1 (by omega) i x hx hpx1 ⟨_, _, _, hacc1⟩
      have hpGe10 : 10 ≤ (inv.pStage r1).val := inv.wait_needs_sig r1 hrGe2
      obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r1 hpGe10
      obtain ⟨s', w, hsw, hs', _, _, _, hge⟩ := inv.wait_idx r1 hrGe2
      have hss' : s' = s := by
        obtain ⟨xs', hxs', hevs'⟩ := Option.bind_eq_some_iff.mp hs'
        have haccs' : xs'.access (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release) := by
          cases xs' with
          | issued _ e =>
            simp [Occurrence.event?] at hevs'; obtain ⟨_, hev⟩ := hevs'
            simp [Occurrence.access, hev, Event.accesses]
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hevs'
        exact huniq s' xs' (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release)
          hxs' haccs' rfl rfl
      subst s'
      have hjs := hle j y hy hpx2 ⟨_, _, _, hacc2⟩
      have hwi := hge i x hx hpx1 ⟨_, _, _, hacc1⟩
      omega
    · -- `remote r1` load `agAddr 1` before `prod r1` store `agAddr 1`: impossible (`i ≥ w > s ≥ j`)
      have hr : r1 = r2 := by
        fin_cases r1 <;> fin_cases r2 <;> first | rfl | exact absurd hp2 (by decide)
      subst hr
      have hrGe2 : 2 ≤ (inv.rStage r1).val := by
        by_contra hlt; exact inv.no_rem_before r1 (by omega) i x hx hpx1 ⟨_, _, _, hacc1⟩
      have hpGe10 : 10 ≤ (inv.pStage r1).val := inv.wait_needs_sig r1 hrGe2
      obtain ⟨s, hs, hsp, hle, huniq⟩ := inv.sig_idx r1 hpGe10
      obtain ⟨s', w, hsw, hs', _, _, _, hge⟩ := inv.wait_idx r1 hrGe2
      have hss' : s' = s := by
        obtain ⟨xs', hxs', hevs'⟩ := Option.bind_eq_some_iff.mp hs'
        have haccs' : xs'.access (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release) := by
          cases xs' with
          | issued _ e =>
            simp [Occurrence.event?] at hevs'; obtain ⟨_, hev⟩ := hevs'
            simp [Occurrence.access, hev, Event.accesses]
          | segment _ _ _ | delivered _ _ _ => simp [Occurrence.event?] at hevs'
        exact huniq s' xs' (sigAddr r1.val (otherRank r1).val) .store (.atomic .sys .release)
          hxs' haccs' rfl rfl
      subst s'
      have hjs := hle j y hy hpx2 ⟨_, _, _, hacc2⟩
      have hwi := hge i x hx hpx1 ⟨_, _, _, hacc1⟩
      omega
  · -- remote r1 vs local r2
    rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
    first
    | (simp [AccessKind.writes] at hwr; done)
    | (fin_cases r1 <;> fin_cases r2 <;> exact absurd hp2 (by decide))
  · -- remote r1 vs remote r2
    by_cases heq : r1 = r2
    · subst heq; exact hsame _ hpx1 hpx2
    · rcases he1 with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
      rcases he2 with ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ | ⟨hp2, rfl, rfl⟩ <;>
      first
      | (simp [AccessKind.writes] at hwr; done)
      | (fin_cases r1 <;> fin_cases r2 <;> first | exact absurd rfl heq | exact absurd hp2 (by decide))

/-- Universal postcondition: every complete S4 run of `agGemmLaunch fixedVariant` from
`agInit` satisfies `agGemmPost` (and hence signed S7.1 `VeriTile.Dist.allGatherGemm`). -/
theorem agGemm_implementsAll :
    ImplementsAll (agGemmLaunch fixedVariant) agInit agGemmPost := by
  refine ⟨⟨agGemm_soundLaunch fixedVariant, agGemm_drf, agGemm_noFault⟩, ?_⟩
  intro sched f hrun hcomp
  obtain ⟨inv⟩ := fixedInv_run hrun
  have hp11 : ∀ r : Fin 2, (inv.pStage r).val = 11 := by
    intro r
    have hnone := hcomp.1 (prodAgent r)
    rw [inv.pc_prod r] at hnone
    rcases hst : inv.pStage r with ⟨k, hk⟩; rw [hst] at hnone
    match k with
    | 11 => rfl
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 =>
      simp [prodCursor, prodNext, Next.cursor] at hnone
  have hl11 : ∀ r : Fin 2, (inv.lStage r).val = 11 := by
    intro r
    have hnone := hcomp.1 (gemmLocalAgent r)
    rw [inv.pc_local r] at hnone
    rcases hst : inv.lStage r with ⟨k, hk⟩; rw [hst] at hnone
    match k with
    | 11 => rfl
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 =>
      simp [localCursor, gemmNext, Next.cursor] at hnone
  have hr13 : ∀ r : Fin 2, (inv.rStage r).val = 13 := by
    intro r
    have hnone := hcomp.1 (gemmRemoteAgent r)
    rw [inv.pc_remote r] at hnone
    rcases hst : inv.rStage r with ⟨k, hk⟩; rw [hst] at hnone
    match k with
    | 13 => rfl
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 =>
      simp [remoteCursor, gemmNext, Next.cursor] at hnone
  refine ⟨?_, ?_, ?_⟩
  · intro r q
    by_cases hqr : q = r
    · subst q; exact inv.c_local r (by rw [hl11 r]; decide)
    · have hqo : q = otherRank r := by fin_cases r <;> fin_cases q <;> first | rfl | contradiction
      subst hqo; exact inv.c_remote r (by rw [hr13 r]; decide)
  · intro r q k
    by_cases hqr : q = r
    · subst q; exact inv.own_a r k
    · have hqo : q = otherRank r := by fin_cases r <;> fin_cases q <;> first | rfl | contradiction
      subst hqo
      fin_cases k
      · exact inv.rem_a0 r (by rw [hp11 r]; decide)
      · exact inv.rem_a1 r (by rw [hp11 r]; decide)
  · intro r
    have hs := inv.sig_val r
    simp [hp11 r] at hs
    exact hs

/-! ### 5.2 Progress (`CanCompleteFromEveryPrefix` & `Completes`) and Combined Bundle -/

private def remainingWork (inv : FixedInv f) : Nat :=
  (11 - (inv.pStage 0).val) + (11 - (inv.pStage 1).val) +
  (11 - (inv.lStage 0).val) + (11 - (inv.lStage 1).val) +
  (13 - (inv.rStage 0).val) + (13 - (inv.rStage 1).val)

private theorem prodCursor_inj {r : Fin 2} {k1 k2 : Fin 12}
    (h : prodCursor r k1 = prodCursor r k2) : k1 = k2 := by
  fin_cases k1 <;> fin_cases k2 <;>
    first | rfl | (simp [prodCursor, prodNext, Next.cursor, ldPlain, stNat, agAddr, sigAddr] at h)

private theorem localCursor_inj {r : Fin 2} {k1 k2 : Fin 12}
    (h : localCursor r k1 = localCursor r k2) : k1 = k2 := by
  fin_cases k1 <;> fin_cases k2 <;>
    first | rfl | (simp [localCursor, gemmNext, Next.cursor, ldPlain, stNat, agAddr, bAddr, cAddr] at h)

private theorem remoteCursor_inj {r : Fin 2} {k1 k2 : Fin 14}
    (h : remoteCursor r k1 = remoteCursor r k2) : k1 = k2 := by
  fin_cases k1 <;> fin_cases k2 <;>
    first | rfl | (simp [remoteCursor, gemmNext, Next.cursor, waitEqOne, ldPlain, stNat, agAddr, bAddr, sigAddr, cAddr] at h)

private theorem pc_unchanged_eq {f f' : Config AGPC} (inv : FixedInv f) (inv' : FixedInv f')
    {a : Agent} (hupd : ∀ b, b ≠ a → f'.pc b = f.pc b) :
    (∀ r, prodAgent r ≠ a → inv'.pStage r = inv.pStage r) ∧
    (∀ r, gemmLocalAgent r ≠ a → inv'.lStage r = inv.lStage r) ∧
    (∀ r, gemmRemoteAgent r ≠ a → inv'.rStage r = inv.rStage r) :=
  ⟨fun r hne => prodCursor_inj (by rw [← inv'.pc_prod r, ← inv.pc_prod r, hupd _ hne]),
   fun r hne => localCursor_inj (by rw [← inv'.pc_local r, ← inv.pc_local r, hupd _ hne]),
   fun r hne => remoteCursor_inj (by rw [← inv'.pc_remote r, ← inv.pc_remote r, hupd _ hne])⟩

private theorem step_advances_prod {f f' : Config AGPC} (inv : FixedInv f) (inv' : FixedInv f') (r : Fin 2)
    (st : step (agGemmLaunch fixedVariant) f (.agent (prodAgent r)) f') :
    (inv'.pStage r).val = (inv.pStage r).val + 1 := by
  have h1 := inv.pc_prod r
  have h2 := inv'.pc_prod r
  rcases hst1 : inv.pStage r with ⟨k1, hk1⟩; rw [hst1] at h1
  rcases hst2 : inv'.pStage r with ⟨k2, hk2⟩; rw [hst2] at h2
  change k2 = k1 + 1
  cases st with
  | segment atPC _ _ _ _ =>
    rw [atPC] at h1; dsimp only at h2; rw [Function.update_self] at h2
    have hprog : ∀ pc, (((agGemmLaunch fixedVariant).program (prodAgent r)).next pc f.mem).cursor =
        (prodNext fixedVariant r pc).cursor := by
      intro pc; fin_cases r <;> simp [agGemmLaunch, agProgram, prodAgent]
    rw [hprog] at h2
    match k1 with
    | 1 | 3 | 5 | 7 | 9 | 11 => simp [prodCursor, prodNext, Next.cursor] at h1
    | 0 => simp [prodCursor] at h1; cases h1
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨1, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 2 => simp [prodCursor] at h1; cases h1
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨3, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 4 => simp [prodCursor] at h1; cases h1
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨5, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 6 => simp [prodCursor] at h1; cases h1
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨7, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 8 => simp [prodCursor] at h1; cases h1
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨9, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 10 => simp [prodCursor] at h1; cases h1
            have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨11, by decide⟩ := by rw [← h2]; rfl
            exact congrArg Fin.val (prodCursor_inj this)
  | fire atPC _ events =>
    rw [atPC] at h1; dsimp only at h2; rw [Function.update_self] at h2
    match k1 with
    | 0 | 2 | 4 | 6 | 8 | 10 | 11 => simp [prodCursor] at h1
    | 1 => simp [prodCursor, prodNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨2, by decide⟩ := by
             rw [← h2]; simp [prodCursor, inv.own_a0 (otherRank r)]
           exact congrArg Fin.val (prodCursor_inj this)
    | 3 => simp [prodCursor, prodNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨4, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 5 => simp [prodCursor, prodNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨6, by decide⟩ := by
             rw [← h2]; simp [prodCursor, inv.own_a1 (otherRank r)]
           exact congrArg Fin.val (prodCursor_inj this)
    | 7 => simp [prodCursor, prodNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨8, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)
    | 9 => simp [prodCursor, prodNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           have : prodCursor r ⟨k2, hk2⟩ = prodCursor r ⟨10, by decide⟩ := by rw [← h2]; rfl
           exact congrArg Fin.val (prodCursor_inj this)

private theorem step_advances_local {f f' : Config AGPC} (inv : FixedInv f) (inv' : FixedInv f') (r : Fin 2)
    (st : step (agGemmLaunch fixedVariant) f (.agent (gemmLocalAgent r)) f') :
    (inv'.lStage r).val = (inv.lStage r).val + 1 := by
  have h1 := inv.pc_local r; have h2 := inv'.pc_local r
  rcases hst1 : inv.lStage r with ⟨k1, hk1⟩; rw [hst1] at h1
  rcases hst2 : inv'.lStage r with ⟨k2, hk2⟩; rw [hst2] at h2
  change k2 = k1 + 1
  cases st with
  | segment atPC _ _ _ _ =>
    rw [atPC] at h1; dsimp only at h2; rw [Function.update_self] at h2
    have hprog : ∀ pc, (((agGemmLaunch fixedVariant).program (gemmLocalAgent r)).next pc f.mem).cursor =
        (gemmNext (gemmLocalAgent r) r r pc).cursor := by
      intro pc; fin_cases r <;> simp [agGemmLaunch, agProgram, gemmLocalAgent]
    rw [hprog] at h2
    match k1 with
    | 1 | 3 | 5 | 7 | 9 | 11 => simp [localCursor, gemmNext, Next.cursor] at h1
    | 0 => simp [localCursor] at h1; cases h1
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (1 : Fin 12)))
    | 2 => simp [localCursor] at h1; cases h1
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (3 : Fin 12)))
    | 4 => simp [localCursor] at h1; cases h1
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (5 : Fin 12)))
    | 6 => simp [localCursor] at h1; cases h1
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (7 : Fin 12)))
    | 8 => simp [localCursor] at h1; cases h1
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (9 : Fin 12)))
    | 10 => simp [localCursor] at h1; cases h1
            exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (11 : Fin 12)))
  | fire atPC _ events =>
    rw [atPC] at h1; dsimp only at h2; rw [Function.update_self] at h2
    match k1 with
    | 0 | 2 | 4 | 6 | 8 | 10 | 11 => simp [localCursor] at h1
    | 1 => simp [localCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; simp [localCursor, inv.own_a0 r] : localCursor r ⟨k2, hk2⟩ = localCursor r (2 : Fin 12)))
    | 3 => simp [localCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; simp [localCursor, inv.own_a1 r] : localCursor r ⟨k2, hk2⟩ = localCursor r (4 : Fin 12)))
    | 5 => simp [localCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; simp [localCursor, inv.b0 r] : localCursor r ⟨k2, hk2⟩ = localCursor r (6 : Fin 12)))
    | 7 => simp [localCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; simp [localCursor, inv.b1 r, fixtureExpected_eq] : localCursor r ⟨k2, hk2⟩ = localCursor r (8 : Fin 12)))
    | 9 => simp [localCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (localCursor_inj (by rw [← h2]; rfl : localCursor r ⟨k2, hk2⟩ = localCursor r (10 : Fin 12)))

private theorem step_advances_remote {f f' : Config AGPC} (inv : FixedInv f) (inv' : FixedInv f') (r : Fin 2)
    (st : step (agGemmLaunch fixedVariant) f (.agent (gemmRemoteAgent r)) f') :
    (inv'.rStage r).val = (inv.rStage r).val + 1 := by
  have h1 := inv.pc_remote r; have h2 := inv'.pc_remote r
  rcases hst1 : inv.rStage r with ⟨k1, hk1⟩; rw [hst1] at h1
  rcases hst2 : inv'.rStage r with ⟨k2, hk2⟩; rw [hst2] at h2
  change k2 = k1 + 1
  cases st with
  | segment atPC _ _ _ _ =>
    rw [atPC] at h1; dsimp only at h2; rw [Function.update_self] at h2
    have hprog : ∀ pc, (((agGemmLaunch fixedVariant).program (gemmRemoteAgent r)).next pc f.mem).cursor =
        (gemmNext (gemmRemoteAgent r) r (otherRank r) pc).cursor := by
      intro pc; fin_cases r <;> simp [agGemmLaunch, agProgram, gemmRemoteAgent, otherRank]
    rw [hprog] at h2
    match k1 with
    | 1 | 3 | 5 | 7 | 9 | 11 | 13 => simp [remoteCursor, gemmNext, Next.cursor] at h1
    | 0 => simp [remoteCursor] at h1; cases h1
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (1 : Fin 14)))
    | 2 => simp [remoteCursor] at h1; cases h1
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (3 : Fin 14)))
    | 4 => simp [remoteCursor] at h1; cases h1
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (5 : Fin 14)))
    | 6 => simp [remoteCursor] at h1; cases h1
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (7 : Fin 14)))
    | 8 => simp [remoteCursor] at h1; cases h1
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (9 : Fin 14)))
    | 10 => simp [remoteCursor] at h1; cases h1
            exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (11 : Fin 14)))
    | 12 => simp [remoteCursor] at h1; cases h1
            exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (13 : Fin 14)))
  | fire atPC _ events =>
    rw [atPC] at h1; dsimp only at h2; rw [Function.update_self] at h2
    match k1 with
    | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 13 => simp [remoteCursor] at h1
    | 1 => simp [remoteCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (2 : Fin 14)))
    | 3 =>
      have hpDone := inv.wait_needs_sig r (by simp [hst1])
      simp [remoteCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
      rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
      exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; simp [remoteCursor, inv.rem_a0 r (by omega)] : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (4 : Fin 14)))
    | 5 =>
      have hpDone := inv.wait_needs_sig r (by simp [hst1])
      simp [remoteCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
      rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
      exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; simp [remoteCursor, inv.rem_a1 r (by omega)] : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (6 : Fin 14)))
    | 7 => simp [remoteCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; simp [remoteCursor, inv.b0 r] : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (8 : Fin 14)))
    | 9 => simp [remoteCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
           rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
           exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; simp [remoteCursor, inv.b1 r, fixtureExpected_eq] : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (10 : Fin 14)))
    | 11 => simp [remoteCursor, gemmNext, Next.cursor] at h1; obtain ⟨rfl, rfl, rfl⟩ := h1
            rcases events with _ | ⟨_, _, _, hf, hn⟩; cases hn; cases hf
            exact congrArg Fin.val (remoteCursor_inj (by rw [← h2]; rfl : remoteCursor r ⟨k2, hk2⟩ = remoteCursor r (12 : Fin 14)))

private theorem step_preserves_other_pc {f f' : Config AGPC} {a : Agent}
    (st : step (agGemmLaunch fixedVariant) f (.agent a) f') :
    ∀ b, b ≠ a → f'.pc b = f.pc b := by
  intro b hne
  cases st with
  | segment => exact Function.update_of_ne hne _ _
  | fire => exact Function.update_of_ne hne _ _

private theorem step_enabled_of_unblocked {f : Config AGPC}
    (inv : FixedInv f) (sinv : StructuralInv fixedVariant f) (a : Agent)
    (hwaitOk : ∀ r : Fin 2, a = gemmRemoteAgent r → (inv.rStage r).val = 1 → 10 ≤ (inv.pStage r).val)
    (hne : f.pc a ≠ none) :
    ∃ f', step (agGemmLaunch fixedVariant) f (.agent a) f' := by
  cases hpc : f.pc a with
  | none => exact absurd hpc hne
  | some cur =>
    cases cur with
    | ready pc =>
      refine ⟨_, step.segment hpc rfl rfl ?_ rfl⟩
      intro p hp; simp [agGemmLaunch, agProgram] at hp
    | waiting h t k =>
      obtain ⟨rfl, hact, hacc, hkind⟩ := agGemm_accessible_of_fixed inv a h t k hpc
      have hown : ∀ x ∈ [h], x.actor.within a := by
        intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a
      have hfree : ∀ ka p m, (ka, p, m) ∈ h.event.accesses → ¬ InFlight f.trace p :=
        fun _ p _ _ => no_inFlight_of_structural sinv p
      have hord : ¬ PendingFence f.toMachine h := no_pendingFence_of_empty inv.pending_empty h
      rcases hkind with ⟨p, _, rfl, _, _⟩ | ⟨p, m, n, rfl, _⟩ | ⟨r, rfl, rfl⟩
      · exact ⟨_, step.fire hpc hown (.cons hacc hfree hord (.load _ _ _) (.nil _))⟩
      · exact ⟨_, step.fire hpc hown (.cons hacc hfree hord (.store _ _ _ _) (.nil _))⟩
      · have hr1 : (inv.rStage r).val = 1 := by
          have hpc' := inv.pc_remote r; rw [hpc] at hpc'
          rcases hst : inv.rStage r with ⟨stIdx, _⟩; rw [hst] at hpc'
          match stIdx with
          | 1 => rfl
          | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 =>
            simp [remoteCursor, gemmNext, Next.cursor, waitEqOne, ldPlain, stNat] at hpc'
        have h10 := hwaitOk r rfl hr1
        have hv := inv.sig_val r; simp [h10] at hv
        exact ⟨_, step.fire hpc hown
          (.cons hacc hfree hord
            (.wait _ _ _ _ _ 1 (by simp only [Machine.count?]; rw [hv]; simp [MemCell.readAs, MemCell.of]) rfl) (.nil _))⟩

private theorem canComplete_aux : ∀ (n : Nat) {f : Config AGPC} (inv : FixedInv f),
    StructuralInv fixedVariant f →
    remainingWork inv ≤ n →
    ∃ rest g, Run (agGemmLaunch fixedVariant) f rest g ∧ Complete g
  | 0, f, inv, _, hle => by
    have hz : remainingWork inv = 0 := Nat.eq_zero_of_le_zero hle
    have hp0 : (inv.pStage 0).val = 11 := by unfold remainingWork at hz; omega
    have hp1 : (inv.pStage 1).val = 11 := by unfold remainingWork at hz; omega
    have hl0 : (inv.lStage 0).val = 11 := by unfold remainingWork at hz; omega
    have hl1 : (inv.lStage 1).val = 11 := by unfold remainingWork at hz; omega
    have hr0 : (inv.rStage 0).val = 13 := by unfold remainingWork at hz; omega
    have hr1 : (inv.rStage 1).val = 13 := by unfold remainingWork at hz; omega
    refine ⟨[], f, .nil f, ?_, fun o ho => by rw [inv.pending_empty] at ho; cases ho⟩
    intro a
    by_cases h0 : a = prodAgent 0; · subst h0; rw [inv.pc_prod 0, show inv.pStage 0 = ⟨11, by decide⟩ from Fin.ext hp0]; rfl
    by_cases h1 : a = prodAgent 1; · subst h1; rw [inv.pc_prod 1, show inv.pStage 1 = ⟨11, by decide⟩ from Fin.ext hp1]; rfl
    by_cases h2 : a = gemmLocalAgent 0; · subst h2; rw [inv.pc_local 0, show inv.lStage 0 = ⟨11, by decide⟩ from Fin.ext hl0]; rfl
    by_cases h3 : a = gemmLocalAgent 1; · subst h3; rw [inv.pc_local 1, show inv.lStage 1 = ⟨11, by decide⟩ from Fin.ext hl1]; rfl
    by_cases h4 : a = gemmRemoteAgent 0; · subst h4; rw [inv.pc_remote 0, show inv.rStage 0 = ⟨13, by decide⟩ from Fin.ext hr0]; rfl
    by_cases h5 : a = gemmRemoteAgent 1; · subst h5; rw [inv.pc_remote 1, show inv.rStage 1 = ⟨13, by decide⟩ from Fin.ext hr1]; rfl
    exact inv.pc_other a (fun r => by fin_cases r <;> exact ⟨‹_›, ‹_›, ‹_›⟩)
  | n + 1, f, inv, sinv, hle => by
    by_cases hz : remainingWork inv = 0
    · exact canComplete_aux 0 inv sinv (Nat.le_of_eq hz)
    · -- Pick an enabled unfinished CTA: producers first so remote waits are always satisfied
      by_cases hp0 : (inv.pStage 0).val < 11
      · have hne : f.pc (prodAgent 0) ≠ none := by
          rw [inv.pc_prod 0]; rcases hst : inv.pStage 0 with ⟨k, _⟩
          match k with | 11 => simp [hst] at hp0 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 => simp [prodCursor, prodNext, Next.cursor]
        obtain ⟨f', st⟩ := step_enabled_of_unblocked inv sinv (prodAgent 0) (fun r h => absurd h (prodAgent_ne_remote 0 r)) hne
        obtain ⟨inv'⟩ := fixedInv_step ⟨inv⟩ st
        have hadv := step_advances_prod inv inv' 0 st
        have hkeep := pc_unchanged_eq inv inv' (step_preserves_other_pc st)
        have hw' : remainingWork inv' ≤ n := by
          have hp1 := congrArg Fin.val (hkeep.1 1 (by decide))
          have hl0 := congrArg Fin.val (hkeep.2.1 0 (prodAgent_ne_local 0 0).symm)
          have hl1 := congrArg Fin.val (hkeep.2.1 1 (prodAgent_ne_local 0 1).symm)
          have hr0 := congrArg Fin.val (hkeep.2.2 0 (prodAgent_ne_remote 0 0).symm)
          have hr1 := congrArg Fin.val (hkeep.2.2 1 (prodAgent_ne_remote 0 1).symm)
          unfold remainingWork at hle ⊢; omega
        obtain ⟨rest, g, hrun', hcomp⟩ := canComplete_aux n inv' (structuralInv_step sinv st) hw'
        exact ⟨.agent (prodAgent 0) :: rest, g, .cons st hrun', hcomp⟩
      · by_cases hp1 : (inv.pStage 1).val < 11
        · have hne : f.pc (prodAgent 1) ≠ none := by
            rw [inv.pc_prod 1]; rcases hst : inv.pStage 1 with ⟨k, _⟩
            match k with | 11 => simp [hst] at hp1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 => simp [prodCursor, prodNext, Next.cursor]
          obtain ⟨f', st⟩ := step_enabled_of_unblocked inv sinv (prodAgent 1) (fun r h => absurd h (prodAgent_ne_remote 1 r)) hne
          obtain ⟨inv'⟩ := fixedInv_step ⟨inv⟩ st
          have hadv := step_advances_prod inv inv' 1 st
          have hkeep := pc_unchanged_eq inv inv' (step_preserves_other_pc st)
          have hw' : remainingWork inv' ≤ n := by
            have hp0' := congrArg Fin.val (hkeep.1 0 (by decide))
            have hl0 := congrArg Fin.val (hkeep.2.1 0 (prodAgent_ne_local 1 0).symm)
            have hl1 := congrArg Fin.val (hkeep.2.1 1 (prodAgent_ne_local 1 1).symm)
            have hr0 := congrArg Fin.val (hkeep.2.2 0 (prodAgent_ne_remote 1 0).symm)
            have hr1 := congrArg Fin.val (hkeep.2.2 1 (prodAgent_ne_remote 1 1).symm)
            unfold remainingWork at hle ⊢; omega
          obtain ⟨rest, g, hrun', hcomp⟩ := canComplete_aux n inv' (structuralInv_step sinv st) hw'
          exact ⟨.agent (prodAgent 1) :: rest, g, .cons st hrun', hcomp⟩
        · by_cases hl0 : (inv.lStage 0).val < 11
          · have hne : f.pc (gemmLocalAgent 0) ≠ none := by
              rw [inv.pc_local 0]; rcases hst : inv.lStage 0 with ⟨k, _⟩
              match k with | 11 => simp [hst] at hl0 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 => simp [localCursor, gemmNext, Next.cursor]
            obtain ⟨f', st⟩ := step_enabled_of_unblocked inv sinv (gemmLocalAgent 0) (fun r h => absurd h (local_ne_remote 0 r)) hne
            obtain ⟨inv'⟩ := fixedInv_step ⟨inv⟩ st
            have hadv := step_advances_local inv inv' 0 st
            have hkeep := pc_unchanged_eq inv inv' (step_preserves_other_pc st)
            have hw' : remainingWork inv' ≤ n := by
              have hp0' := congrArg Fin.val (hkeep.1 0 (prodAgent_ne_local 0 0))
              have hp1' := congrArg Fin.val (hkeep.1 1 (prodAgent_ne_local 1 0))
              have hl1 := congrArg Fin.val (hkeep.2.1 1 (by decide))
              have hr0 := congrArg Fin.val (hkeep.2.2 0 (local_ne_remote 0 0).symm)
              have hr1 := congrArg Fin.val (hkeep.2.2 1 (local_ne_remote 0 1).symm)
              unfold remainingWork at hle ⊢; omega
            obtain ⟨rest, g, hrun', hcomp⟩ := canComplete_aux n inv' (structuralInv_step sinv st) hw'
            exact ⟨.agent (gemmLocalAgent 0) :: rest, g, .cons st hrun', hcomp⟩
          · by_cases hl1 : (inv.lStage 1).val < 11
            · have hne : f.pc (gemmLocalAgent 1) ≠ none := by
                rw [inv.pc_local 1]; rcases hst : inv.lStage 1 with ⟨k, _⟩
                match k with | 11 => simp [hst] at hl1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 => simp [localCursor, gemmNext, Next.cursor]
              obtain ⟨f', st⟩ := step_enabled_of_unblocked inv sinv (gemmLocalAgent 1) (fun r h => absurd h (local_ne_remote 1 r)) hne
              obtain ⟨inv'⟩ := fixedInv_step ⟨inv⟩ st
              have hadv := step_advances_local inv inv' 1 st
              have hkeep := pc_unchanged_eq inv inv' (step_preserves_other_pc st)
              have hw' : remainingWork inv' ≤ n := by
                have hp0' := congrArg Fin.val (hkeep.1 0 (prodAgent_ne_local 0 1))
                have hp1' := congrArg Fin.val (hkeep.1 1 (prodAgent_ne_local 1 1))
                have hl0' := congrArg Fin.val (hkeep.2.1 0 (by decide))
                have hr0 := congrArg Fin.val (hkeep.2.2 0 (local_ne_remote 1 0).symm)
                have hr1 := congrArg Fin.val (hkeep.2.2 1 (local_ne_remote 1 1).symm)
                unfold remainingWork at hle ⊢; omega
              obtain ⟨rest, g, hrun', hcomp⟩ := canComplete_aux n inv' (structuralInv_step sinv st) hw'
              exact ⟨.agent (gemmLocalAgent 1) :: rest, g, .cons st hrun', hcomp⟩
            · by_cases hr0 : (inv.rStage 0).val < 13
              · have hne : f.pc (gemmRemoteAgent 0) ≠ none := by
                  rw [inv.pc_remote 0]; rcases hst : inv.rStage 0 with ⟨k, _⟩
                  match k with | 13 => simp [hst] at hr0 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 => simp [remoteCursor, gemmNext, Next.cursor]
                obtain ⟨f', st⟩ := step_enabled_of_unblocked inv sinv (gemmRemoteAgent 0)
                  (fun r h _ => by have := remoteAgent_inj h; subst this; omega) hne
                obtain ⟨inv'⟩ := fixedInv_step ⟨inv⟩ st
                have hadv := step_advances_remote inv inv' 0 st
                have hkeep := pc_unchanged_eq inv inv' (step_preserves_other_pc st)
                have hw' : remainingWork inv' ≤ n := by
                  have hp0' := congrArg Fin.val (hkeep.1 0 (prodAgent_ne_remote 0 0))
                  have hp1' := congrArg Fin.val (hkeep.1 1 (prodAgent_ne_remote 1 0))
                  have hl0' := congrArg Fin.val (hkeep.2.1 0 (local_ne_remote 0 0))
                  have hl1' := congrArg Fin.val (hkeep.2.1 1 (local_ne_remote 1 0))
                  have hr1 := congrArg Fin.val (hkeep.2.2 1 (by decide))
                  unfold remainingWork at hle ⊢; omega
                obtain ⟨rest, g, hrun', hcomp⟩ := canComplete_aux n inv' (structuralInv_step sinv st) hw'
                exact ⟨.agent (gemmRemoteAgent 0) :: rest, g, .cons st hrun', hcomp⟩
              · have hr1 : (inv.rStage 1).val < 13 := by unfold remainingWork at hz; omega
                have hne : f.pc (gemmRemoteAgent 1) ≠ none := by
                  rw [inv.pc_remote 1]; rcases hst : inv.rStage 1 with ⟨k, _⟩
                  match k with | 13 => simp [hst] at hr1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 => simp [remoteCursor, gemmNext, Next.cursor]
                obtain ⟨f', st⟩ := step_enabled_of_unblocked inv sinv (gemmRemoteAgent 1)
                  (fun r h _ => by have := remoteAgent_inj h; subst this; omega) hne
                obtain ⟨inv'⟩ := fixedInv_step ⟨inv⟩ st
                have hadv := step_advances_remote inv inv' 1 st
                have hkeep := pc_unchanged_eq inv inv' (step_preserves_other_pc st)
                have hw' : remainingWork inv' ≤ n := by
                  have hp0' := congrArg Fin.val (hkeep.1 0 (prodAgent_ne_remote 0 1))
                  have hp1' := congrArg Fin.val (hkeep.1 1 (prodAgent_ne_remote 1 1))
                  have hl0' := congrArg Fin.val (hkeep.2.1 0 (local_ne_remote 0 1))
                  have hl1' := congrArg Fin.val (hkeep.2.1 1 (local_ne_remote 1 1))
                  have hr0' := congrArg Fin.val (hkeep.2.2 0 (by decide))
                  unfold remainingWork at hle ⊢; omega
                obtain ⟨rest, g, hrun', hcomp⟩ := canComplete_aux n inv' (structuralInv_step sinv st) hw'
                exact ⟨.agent (gemmRemoteAgent 1) :: rest, g, .cons st hrun', hcomp⟩

theorem agGemm_canCompleteFromEveryPrefix :
    CanCompleteFromEveryPrefix (agGemmLaunch fixedVariant) agInit := by
  intro sched f hrun
  obtain ⟨inv⟩ := fixedInv_run hrun
  exact canComplete_aux (remainingWork inv) inv (structuralInv_run hrun) (Nat.le_refl _)

theorem agGemm_completes : Completes (agGemmLaunch fixedVariant) agInit := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    agGemm_canCompleteFromEveryPrefix [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, agGemm_drf sched final hrun⟩

/-- Combined kernel-checked positive bundle for `example_allgather_gemm_overlapped_fixed.py`:
`SoundLaunch`, `DRF`, fault freedom (`¬ Fault`), `Completes`, `CanCompleteFromEveryPrefix`,
and `ImplementsAll` matching signed S7.1 `VeriTile.Dist.allGatherGemm`. -/
theorem agGemm_fixed_correct :
    ImplementsAll (agGemmLaunch fixedVariant) agInit agGemmPost ∧
    Completes (agGemmLaunch fixedVariant) agInit ∧
    CanCompleteFromEveryPrefix (agGemmLaunch fixedVariant) agInit ∧
    (∀ sched f, Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial agInit) sched f →
      Complete f → ∀ r q : Fin 2,
        cTensorOfState f.mem r (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit) =
          VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor r
            (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit)) := by
  refine ⟨agGemm_implementsAll, agGemm_completes, agGemm_canCompleteFromEveryPrefix, ?_⟩
  intro sched f hrun hcomp r q
  exact agGemmPost_implies_allGatherGemm (agGemm_implementsAll.2 sched f hrun hcomp) r q

/-! ## 6. Four Single-Change Kernel-Checked Negative Controls -/

private theorem run_append {l : Launch P} {a b c : Config P} {s1 s2 : Schedule}
    (r1 : Run l a s1 b) (r2 : Run l b s2 c) : Run l a (s1 ++ s2) c := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem seg_step {v : AGVariant} {c : Config AGPC} {a : Agent} {pc : AGPC}
    (hpc : c.pc a = some (.ready pc)) :
    step (agGemmLaunch v) c (.agent a)
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((agGemmLaunch v).program a).next pc c.mem).cursor } :=
  step.segment hpc rfl rfl (fun _ hp => by simp [agGemmLaunch, agProgram] at hp) rfl

private theorem fire_load_step {v : AGVariant} (hsym : v.symmetric = Bool.true)
    {c : Config AGPC} (hpend : c.pending = []) (hnoinf : ∀ q, ¬ InFlight c.trace q)
    (a : Agent) {p : Addr} {k : List (Option MemCell) → AGPC}
    (hpc : c.pc a = some (.waiting (ldPlain a p) [] k))
    (hpGlob : ∃ r, p.space = .global r) :
    step (agGemmLaunch v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a (ldPlain a p)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) } := by
  obtain ⟨r, hr⟩ := hpGlob
  exact step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl a)
    (.cons (by rintro _ _ _ h1; simp [ldPlain, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, hsym, hr])
      (fun _ q _ _ => hnoinf q) (no_pendingFence_of_empty hpend _) (.load a p .plain) (.nil _))

private theorem fire_store_step {v : AGVariant} (hsym : v.symmetric = Bool.true)
    {c : Config AGPC} (hpend : c.pending = []) (hnoinf : ∀ q, ¬ InFlight c.trace q)
    (a : Agent) {p : Addr} {m : Mode} {n : Nat} {k : List (Option MemCell) → AGPC}
    (hpc : c.pc a = some (.waiting (stNat a p m n) [] k))
    (hpGlob : ∃ r, p.space = .global r) :
    step (agGemmLaunch v) c (.agent a)
      { mem := c.mem.putCell p (.of .nat n)
        history := c.history ++ [.issued a (stNat a p m n)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [none]))) } := by
  obtain ⟨r, hr⟩ := hpGlob
  exact step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl a)
    (.cons (by rintro _ _ _ h1; simp [stNat, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, hsym, hr])
      (fun _ q _ _ => hnoinf q) (no_pendingFence_of_empty hpend _) (.store a p m (.of .nat n)) (.nil _))

private theorem fire_wait_step {v : AGVariant} (hsym : v.symmetric = Bool.true)
    {c : Config AGPC} (hpend : c.pending = []) (hnoinf : ∀ q, ¬ InFlight c.trace q)
    (a : Agent) {p : Addr} {k : List (Option MemCell) → AGPC}
    (hpc : c.pc a = some (.waiting (waitEqOne a p) [] k))
    (hpGlob : ∃ r, p.space = .global r)
    (hval : c.mem.cell p = .of .nat 1) :
    step (agGemmLaunch v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a (waitEqOne a p)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (.of .nat 1)]))) } := by
  obtain ⟨r, hr⟩ := hpGlob
  exact step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl a)
    (.cons (by rintro _ _ _ h1; simp [waitEqOne, Event.accesses] at h1; rcases h1 with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, agGemmLaunch, hsym, hr])
      (fun _ q _ _ => hnoinf q) (no_pendingFence_of_empty hpend _)
      (.wait a (.word p) .eq 1 sysAcq 1 (by simp only [Machine.count?]; rw [hval]; simp [MemCell.readAs, MemCell.of]) rfl) (.nil _))

private def stepTarget {l : Launch P} {s t : Config P} {c : Choice} (_ : step l s c t) : Config P := t

/-- Helper: execute all 10 steps of `prodAgent 0` from initial state for any symmetric variant
with signal mode `v.signalMode` (does not depend on `waitEnabled`), producing `sigAddr 0 1 = 1`,
recording `pSt0` at history index `3` and `pSig` at history index `9`, and characterizing every
entry of `c10.history`. -/
private def prod0Run {v : AGVariant} (hsym : v.symmetric = Bool.true) :
    ∃ (sched : Schedule) (c10 : Config AGPC),
      Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) sched c10 ∧
      c10.pending = [] ∧
      c10.mem.cell (agAddr 0 1 0) = .of .nat 3 ∧
      c10.mem.cell (agAddr 0 1 1) = .of .nat 4 ∧
      c10.mem.cell (sigAddr 0 1) = .of .nat 1 ∧
      c10.pc (gemmRemoteAgent 0) = some (.ready (if v.waitEnabled then .gWait else .gLdA0)) ∧
      c10.history.length = 10 ∧
      c10.history[3]? = some (.issued (prodAgent 0) (stNat (prodAgent 0) (agAddr 0 1 0) .plain 3)) ∧
      c10.history[9]? = some (.issued (prodAgent 0) (stNat (prodAgent 0) (sigAddr 0 1) v.signalMode 1)) ∧
      (∀ (k : Nat) (x : Occurrence), c10.history[k]? = some x →
        x.program? = some (prodAgent 0) ∧
        (x = .segment (prodAgent 0) ∅ ∅ ∨
         (∃ q, x = .issued (prodAgent 0) (ldPlain (prodAgent 0) q)) ∨
         (∃ q n, x = .issued (prodAgent 0) (stNat (prodAgent 0) q .plain n)) ∨
         x = .issued (prodAgent 0) (stNat (prodAgent 0) (sigAddr 0 1) v.signalMode 1))) := by
  let l := agGemmLaunch v
  let c0 := l.initial agInit
  -- Step 1-2: pLd0
  have s1 := seg_step (v := v) (c := c0) (a := prodAgent 0) (pc := .pLd0) rfl
  let c1 := stepTarget s1; have r1 : Run l c0 [.agent (prodAgent 0)] c1 := .cons s1 (.nil _)
  have s2 := fire_load_step (v := v) (c := c1) hsym rfl (no_inFlight_of_structural (structuralInv_run r1))
    (prodAgent 0) (p := agAddr 1 1 0) (by dsimp only [c1, stepTarget]; rw [Function.update_self]; rfl) ⟨1, rfl⟩
  let c2 := stepTarget s2; have r2 : Run l c0 _ c2 := run_append r1 (.cons s2 (.nil _))
  -- Step 3-4: pSt0 (3)
  have ha10 : agInit.cell (agAddr 1 1 0) = .of .nat 3 := agInit_ag_own 1 0
  have hpc2 : c2.pc (prodAgent 0) = some (.ready (.pSt0 3)) := by
    simp [c2, c1, c0, l, stepTarget, Launch.initial, ha10]
  have s3 := seg_step (v := v) (c := c2) (a := prodAgent 0) (pc := .pSt0 3) hpc2
  let c3 := stepTarget s3; have r3 : Run l c0 _ c3 := run_append r2 (.cons s3 (.nil _))
  have s4 := fire_store_step (v := v) (c := c3) hsym rfl (no_inFlight_of_structural (structuralInv_run r3))
    (prodAgent 0) (p := agAddr 0 1 0) (by dsimp only [c3, stepTarget]; rw [Function.update_self]; rfl) ⟨0, rfl⟩
  let c4 := stepTarget s4; have r4 : Run l c0 _ c4 := run_append r3 (.cons s4 (.nil _))
  -- Step 5-6: pLd1
  have s5 := seg_step (v := v) (c := c4) (a := prodAgent 0) (pc := .pLd1) (by simp [c4, stepTarget])
  let c5 := stepTarget s5; have r5 : Run l c0 _ c5 := run_append r4 (.cons s5 (.nil _))
  have s6 := fire_load_step (v := v) (c := c5) hsym rfl (no_inFlight_of_structural (structuralInv_run r5))
    (prodAgent 0) (p := agAddr 1 1 1) (by dsimp only [c5, stepTarget]; rw [Function.update_self]; rfl) ⟨1, rfl⟩
  let c6 := stepTarget s6; have r6 : Run l c0 _ c6 := run_append r5 (.cons s6 (.nil _))
  -- Step 7-8: pSt1 (4)
  have ha11 : c5.mem.cell (agAddr 1 1 1) = .of .nat 4 := by
    change (agInit.putCell (agAddr 0 1 0) (.of .nat 3)).cell (agAddr 1 1 1) = .of .nat 4
    rw [DistState.cell_putCell_ne _ (by decide)]
    exact agInit_ag_own 1 1
  have hpc6 : c6.pc (prodAgent 0) = some (.ready (.pSt1 4)) := by
    simp [c6, stepTarget, ha11]
  have s7 := seg_step (v := v) (c := c6) (a := prodAgent 0) (pc := .pSt1 4) hpc6
  let c7 := stepTarget s7; have r7 : Run l c0 _ c7 := run_append r6 (.cons s7 (.nil _))
  have s8 := fire_store_step (v := v) (c := c7) hsym rfl (no_inFlight_of_structural (structuralInv_run r7))
    (prodAgent 0) (p := agAddr 0 1 1) (by dsimp only [c7, stepTarget]; rw [Function.update_self]; rfl) ⟨0, rfl⟩
  let c8 := stepTarget s8; have r8 : Run l c0 _ c8 := run_append r7 (.cons s8 (.nil _))
  -- Step 9-10: pSig
  have s9 := seg_step (v := v) (c := c8) (a := prodAgent 0) (pc := .pSig) (by simp [c8, stepTarget])
  let c9 := stepTarget s9; have r9 : Run l c0 _ c9 := run_append r8 (.cons s9 (.nil _))
  have s10 := fire_store_step (v := v) (c := c9) hsym rfl (no_inFlight_of_structural (structuralInv_run r9))
    (prodAgent 0) (p := sigAddr 0 1) (by dsimp only [c9, stepTarget]; rw [Function.update_self]; rfl) ⟨0, rfl⟩
  let c10 := stepTarget s10; have r10 : Run l c0 _ c10 := run_append r9 (.cons s10 (.nil _))
  refine ⟨_, c10, r10, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · change (((agInit.putCell (agAddr 0 1 0) (.of .nat 3)).putCell (agAddr 0 1 1) (.of .nat 4)).putCell (sigAddr 0 1) (.of .nat 1)).cell (agAddr 0 1 0) = .of .nat 3
    rw [DistState.cell_putCell_ne _ (by decide),
        DistState.cell_putCell_ne _ (by decide),
        DistState.cell_putCell]
  · change (((agInit.putCell (agAddr 0 1 0) (.of .nat 3)).putCell (agAddr 0 1 1) (.of .nat 4)).putCell (sigAddr 0 1) (.of .nat 1)).cell (agAddr 0 1 1) = .of .nat 4
    rw [DistState.cell_putCell_ne _ (by decide),
        DistState.cell_putCell]
  · exact DistState.cell_putCell ..
  · simp only [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, l, stepTarget,
      Function.update_of_ne (prodAgent_ne_remote 0 0).symm]
    rfl
  · simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, stepTarget, Launch.initial]
  · simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, stepTarget, Launch.initial]
  · simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, stepTarget, Launch.initial]
  · intro k x hx
    have hklt : k < 10 := by
      have := hist_lt_len hx
      simpa [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, stepTarget, Launch.initial] using this
    simp only [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, stepTarget, Launch.initial, List.nil_append,
      List.cons_append] at hx
    interval_cases k <;> simp at hx <;> subst hx
    · exact ⟨rfl, .inl rfl⟩
    · exact ⟨rfl, .inr (.inl ⟨_, rfl⟩)⟩
    · exact ⟨rfl, .inl rfl⟩
    · exact ⟨rfl, .inr (.inr (.inl ⟨_, _, rfl⟩))⟩
    · exact ⟨rfl, .inl rfl⟩
    · exact ⟨rfl, .inr (.inl ⟨_, rfl⟩)⟩
    · exact ⟨rfl, .inl rfl⟩
    · exact ⟨rfl, .inr (.inr (.inl ⟨_, _, rfl⟩))⟩
    · exact ⟨rfl, .inl rfl⟩
    · exact ⟨rfl, .inr (.inr (.inr rfl))⟩

/-- Helper: in any history where indices `< 10` are `prodAgent 0` events (with `pSig` mode
that is NOT releasing: `v.signalMode = .plain ∨ v.signalMode = .atomic .sys .relaxed`),
indices `≥ 10` are `gemmRemoteAgent 0` events, and there are zero barrier/transfer occurrences,
there is NO `HB` edge from any `i < 10` to any `j ≥ 10`. -/
private theorem no_hb_from_nonreleasing_prod {v : AGVariant} {h : History} {p : Addr}
    (hnonrel : v.signalMode = .plain ∨ v.signalMode = .atomic .sys .relaxed)
    (hshape : ∀ k x, h[k]? = some x →
      (k < 10 ∧ x.program? = some (prodAgent 0) ∧
        (x = .segment (prodAgent 0) ∅ ∅ ∨
         (∃ q, x = .issued (prodAgent 0) (ldPlain (prodAgent 0) q)) ∨
         (∃ q n, x = .issued (prodAgent 0) (stNat (prodAgent 0) q .plain n)) ∨
         x = .issued (prodAgent 0) (stNat (prodAgent 0) (sigAddr 0 1) v.signalMode 1))) ∨
      (10 ≤ k ∧ x.program? = some (gemmRemoteAgent 0))) :
    ∀ i j, i < 10 → 10 ≤ j → ¬ HB (agGemmLaunch v) h p i j := by
  have hnoDirect : ∀ a b, a < 10 → 10 ≤ b → ¬ DirectHB (agGemmLaunch v) h p a b := by
    intro a b ha hb hdir
    obtain ⟨x, y, hx, hy, _, hbody⟩ := hdir
    have hsx := (hshape a x hx).resolve_right (by omega)
    have hsy := (hshape b y hy).resolve_left (by omega)
    rcases hbody with ⟨ag, hpa, hpb⟩ | hround | ⟨ag, tr, hinit, _⟩ |
      ⟨rel, acq, c, m, hex, _, _, _, ⟨c', mr, ma, hrel', _, hpairs⟩⟩ | hcnt | hbar | hquiet
    · rw [hsx.2.1] at hpa; rw [hsy.2] at hpb
      cases hpa; exact prodAgent_ne_remote 0 0 (Option.some.inj hpb).symm
    · obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hround
      simp [agGemmLaunch] at hros
    · rcases hsx.2.2 with rfl | ⟨q, rfl⟩ | ⟨q, n, rfl⟩ | rfl <;>
        simp [Occurrence.event?, ldPlain, stNat] at hinit
    · rcases hsx.2.2 with rfl | ⟨q, rfl⟩ | ⟨q, n, rfl⟩ | rfl
      · simp [Occurrence.event?] at hex
      · simp [Occurrence.event?, ldPlain] at hex; subst hex
        simp [Event.releaseOf?, AccessKind.writes] at hrel'
      · simp [Occurrence.event?, stNat] at hex; subst hex
        simp [Event.releaseOf?, AccessKind.writes] at hrel'
        obtain ⟨_, rfl⟩ := hrel'
        simp [Mode.Pairs] at hpairs
      · simp [Occurrence.event?, stNat] at hex; subst hex
        simp [Event.releaseOf?, AccessKind.writes] at hrel'
        obtain ⟨_, rfl⟩ := hrel'
        rcases hnonrel with hm | hm <;> rw [hm] at hpairs <;>
          cases ma <;> simp [Mode.Pairs, MemOrder.releases] at hpairs
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hxev, hbump, _, _⟩ := hcnt
      rw [hx] at hxev
      rcases hsx.2.2 with rfl | ⟨q, rfl⟩ | ⟨q, n, rfl⟩ | rfl
      · simp [Occurrence.event?] at hxev
      · simp [Occurrence.event?, ldPlain] at hxev; obtain ⟨_, rfl⟩ := hxev; simp [Event.bump?] at hbump
      · simp [Occurrence.event?, stNat] at hxev; obtain ⟨_, rfl⟩ := hxev; simp [Event.bump?] at hbump
      · simp [Occurrence.event?, stNat] at hxev; obtain ⟨_, rfl⟩ := hxev; simp [Event.bump?] at hbump
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [hx] at hdel
      rcases hsx.2.2 with rfl | ⟨q, rfl⟩ | ⟨q, n, rfl⟩ | rfl <;> cases hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
      rw [hx] at hdel
      rcases hsx.2.2 with rfl | ⟨q, rfl⟩ | ⟨q, n, rfl⟩ | rfl <;> cases hdel
  intro i j hi hj hhb
  induction hhb with
  | single hd => exact hnoDirect i _ hi hj hd
  | @tail b c _ hbc ih =>
    by_cases hb : b < 10
    · exact hnoDirect b c hb hj hbc
    · exact ih (by omega)

/-- **Negative control 1 (Finding O1 — original `example_allgather_gemm_overlapped.py`, `LIT-b09`):**
single change `signalMode := .plain` (modeling `cuStreamWriteValue32` / `Rows.Host.set_signal`,
E-TS12 / W6). Exhibits a concrete 12-step S4 `Run` with a `DataRace` (`¬ DRF`) on
`signal_buffer[0][1]` between `prodAgent 0`'s plain signal write and `gemmRemoteAgent 0`'s
`T.wait_eq(sys, acquire)`. -/
theorem neg_origHostSignal_dataRace : ¬ DRF (agGemmLaunch origHostSignalVariant) agInit := by
  intro hdrf
  let v := origHostSignalVariant
  obtain ⟨sched0, c10, r10, hpend10, _, _, hsig1, hpcRem, hlen10, _, h9, h10shape⟩ :=
    prod0Run (v := v) rfl
  have hpcRem' : c10.pc (gemmRemoteAgent 0) = some (.ready .gWait) := hpcRem
  have s11 := seg_step (v := v) (c := c10) (a := gemmRemoteAgent 0) (pc := .gWait) hpcRem'
  let c11 := stepTarget s11; have r11 : Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) _ c11 :=
    run_append r10 (.cons s11 (.nil _))
  have s12 := fire_wait_step (v := v) (c := c11) rfl hpend10
    (no_inFlight_of_structural (structuralInv_run r11)) (gemmRemoteAgent 0) (p := sigAddr 0 1)
    (by dsimp only [c11, stepTarget]; rw [Function.update_self]; rfl)
    ⟨0, rfl⟩ (by exact hsig1)
  let c12 := stepTarget s12; have r12 : Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) _ c12 :=
    run_append r11 (.cons s12 (.nil _))
  apply hdrf _ c12 r12
  have h9' : c12.history[9]? = some (.issued (prodAgent 0) (stNat (prodAgent 0) (sigAddr 0 1) .plain 1)) := by
    simp only [c12, c11, stepTarget, List.append_assoc]
    rw [List.getElem?_append_left (by omega)]; exact h9
  have h11' : c12.history[11]? = some (.issued (gemmRemoteAgent 0) (waitEqOne (gemmRemoteAgent 0) (sigAddr 0 1))) := by
    simp only [c12, c11, stepTarget, List.append_assoc]
    rw [List.getElem?_append_right (by omega : c10.history.length ≤ 11), hlen10]; rfl
  refine ⟨9, 11, _, _, sigAddr 0 1, .store, .load, .plain, sysAcq, by decide, h9', h11',
    by simp [Occurrence.access, stNat, Event.accesses],
    by simp [Occurrence.access, waitEqOne, Event.accesses],
    .inl rfl,
    by simp [Mode.AtomicFor],
    ?_⟩
  refine no_hb_from_nonreleasing_prod (v := v) (.inl rfl) ?_ 9 11 (by decide) (by decide)
  intro k x hx
  simp only [c12, c11, stepTarget, List.append_assoc] at hx
  by_cases hk : k < 10
  · rw [List.getElem?_append_left (by omega)] at hx
    exact .inl ⟨hk, h10shape k x hx⟩
  · right
    rw [List.getElem?_append_right (by omega), hlen10] at hx
    have hk2 : k - 10 < 2 := by
      have := hist_lt_len hx; simpa using this
    interval_cases (k - 10) <;> simp at hx <;> subst hx <;> exact ⟨by omega, rfl⟩

/-- **Negative control 3 (single change — relaxed signal store):** `signalMode := .atomic .sys .relaxed`.
Because a relaxed store forms no `SyncEdge` with `T.wait_eq(sys, acquire)`, exhibits a concrete
14-step S4 `Run` with a `DataRace` (`¬ DRF`) on `ag_buffer[0][1, 0]`. -/
theorem neg_relaxedSignal_dataRace : ¬ DRF (agGemmLaunch relaxedSignalVariant) agInit := by
  intro hdrf
  let v := relaxedSignalVariant
  obtain ⟨sched0, c10, r10, hpend10, _, _, hsig1, hpcRem, hlen10, h3, _, h10shape⟩ :=
    prod0Run (v := v) rfl
  have hpcRem' : c10.pc (gemmRemoteAgent 0) = some (.ready .gWait) := hpcRem
  have s11 := seg_step (v := v) (c := c10) (a := gemmRemoteAgent 0) (pc := .gWait) hpcRem'
  let c11 := stepTarget s11; have r11 : Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) _ c11 :=
    run_append r10 (.cons s11 (.nil _))
  have s12 := fire_wait_step (v := v) (c := c11) rfl hpend10
    (no_inFlight_of_structural (structuralInv_run r11)) (gemmRemoteAgent 0) (p := sigAddr 0 1)
    (by dsimp only [c11, stepTarget]; rw [Function.update_self]; rfl)
    ⟨0, rfl⟩ (by exact hsig1)
  let c12 := stepTarget s12; have r12 : Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) _ c12 :=
    run_append r11 (.cons s12 (.nil _))
  have s13 := seg_step (v := v) (c := c12) (a := gemmRemoteAgent 0) (pc := .gLdA0) (by simp [c12, stepTarget])
  let c13 := stepTarget s13; have r13 : Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) _ c13 :=
    run_append r12 (.cons s13 (.nil _))
  have s14 := fire_load_step (v := v) (c := c13) rfl hpend10
    (no_inFlight_of_structural (structuralInv_run r13)) (gemmRemoteAgent 0) (p := agAddr 0 1 0)
    (by dsimp only [c13, stepTarget]; rw [Function.update_self]; rfl) ⟨0, rfl⟩
  let c14 := stepTarget s14; have r14 : Run (agGemmLaunch v) ((agGemmLaunch v).initial agInit) _ c14 :=
    run_append r13 (.cons s14 (.nil _))
  apply hdrf _ c14 r14
  have h3' : c14.history[3]? = some (.issued (prodAgent 0) (stNat (prodAgent 0) (agAddr 0 1 0) .plain 3)) := by
    simp only [c14, c13, c12, c11, stepTarget, List.append_assoc]
    rw [List.getElem?_append_left (by omega)]; exact h3
  have h13' : c14.history[13]? = some (.issued (gemmRemoteAgent 0) (ldPlain (gemmRemoteAgent 0) (agAddr 0 1 0))) := by
    simp only [c14, c13, c12, c11, stepTarget, List.append_assoc]
    rw [List.getElem?_append_right (by omega : c10.history.length ≤ 13), hlen10]; rfl
  refine ⟨3, 13, _, _, agAddr 0 1 0, .store, .load, .plain, .plain, by decide, h3', h13',
    by simp [Occurrence.access, stNat, Event.accesses],
    by simp [Occurrence.access, ldPlain, Event.accesses],
    .inl rfl,
    by simp [Mode.AtomicFor],
    ?_⟩
  refine no_hb_from_nonreleasing_prod (v := v) (.inr rfl) ?_ 3 13 (by decide) (by decide)
  intro k x hx
  simp only [c14, c13, c12, c11, stepTarget, List.append_assoc] at hx
  by_cases hk : k < 10
  · rw [List.getElem?_append_left (by omega)] at hx
    exact .inl ⟨hk, h10shape k x hx⟩
  · right
    rw [List.getElem?_append_right (by omega), hlen10] at hx
    have hk4 : k - 10 < 4 := by
      have := hist_lt_len hx; simpa using this
    interval_cases (k - 10) <;> simp at hx <;> subst hx <;> exact ⟨by omega, rfl⟩

/-- Helper: retire one GEMM CTA (without wait) from any reachable configuration `c` where
`c.pc a = some (.ready .gLdA0)`, preserving every cell other than `cAddr r row` and every
other agent's PC, and writing `a0 * b0 + a1 * b1` into `cAddr r row`. -/
private def retireGemmNoWait {v : AGVariant} (hsym : v.symmetric = Bool.true)
    {c : Config AGPC} (sinv : StructuralInv v c)
    (a : Agent) (r row : Fin 2)
    (ha : (a = gemmLocalAgent r ∧ row = r) ∨ (a = gemmRemoteAgent r ∧ row = otherRank r))
    (hpc : c.pc a = some (.ready .gLdA0))
    {a0 a1 b0 b1 : Nat}
    (ha0 : c.mem.cell (agAddr r.val row.val 0) = .of .nat a0)
    (ha1 : c.mem.cell (agAddr r.val row.val 1) = .of .nat a1)
    (hb0 : c.mem.cell (bAddr r.val 0) = .of .nat b0)
    (hb1 : c.mem.cell (bAddr r.val 1) = .of .nat b1) :
    ∃ sched c',
      Run (agGemmLaunch v) c sched c' ∧
      StructuralInv v c' ∧
      c'.mem = c.mem.putCell (cAddr r.val row.val) (.of .nat (a0 * b0 + a1 * b1)) ∧
      c'.pc = Function.update c.pc a none := by
  let l := agGemmLaunch v
  have hnext : ∀ pc s, (l.program a).next pc s = gemmNext a r row pc := by
    intro pc s
    rcases ha with ⟨ha1, hrow⟩ | ⟨ha1, hrow⟩
    · subst ha1; subst row
      fin_cases r <;> simp [l, agGemmLaunch, agProgram, gemmLocalAgent]
    · subst ha1; subst row
      fin_cases r <;> simp [l, agGemmLaunch, agProgram, gemmRemoteAgent, otherRank]
  have s1 := seg_step (v := v) (c := c) (a := a) (pc := .gLdA0) hpc
  let c1 := stepTarget s1; have si1 := structuralInv_step sinv s1
  have s2 := fire_load_step (v := v) (c := c1) hsym si1.pending_empty (no_inFlight_of_structural si1)
    a (p := agAddr r.val row.val 0) (by dsimp only [c1, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c2 := stepTarget s2; have si2 := structuralInv_step si1 s2
  have hpc2 : c2.pc a = some (.ready (.gLdA1 a0)) := by
    simp [c2, c1, stepTarget, ha0]
  have s3 := seg_step (v := v) (c := c2) (a := a) (pc := .gLdA1 a0) hpc2
  let c3 := stepTarget s3; have si3 := structuralInv_step si2 s3
  have s4 := fire_load_step (v := v) (c := c3) hsym si3.pending_empty (no_inFlight_of_structural si3)
    a (p := agAddr r.val row.val 1) (by dsimp only [c3, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c4 := stepTarget s4; have si4 := structuralInv_step si3 s4
  have hpc4 : c4.pc a = some (.ready (.gLdB0 a0 a1)) := by
    simp [c4, c3, c2, c1, stepTarget, ha1]
  have s5 := seg_step (v := v) (c := c4) (a := a) (pc := .gLdB0 a0 a1) hpc4
  let c5 := stepTarget s5; have si5 := structuralInv_step si4 s5
  have s6 := fire_load_step (v := v) (c := c5) hsym si5.pending_empty (no_inFlight_of_structural si5)
    a (p := bAddr r.val 0) (by dsimp only [c5, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c6 := stepTarget s6; have si6 := structuralInv_step si5 s6
  have hpc6 : c6.pc a = some (.ready (.gLdB1 a0 a1 b0)) := by
    simp [c6, c5, c4, c3, c2, c1, stepTarget, hb0]
  have s7 := seg_step (v := v) (c := c6) (a := a) (pc := .gLdB1 a0 a1 b0) hpc6
  let c7 := stepTarget s7; have si7 := structuralInv_step si6 s7
  have s8 := fire_load_step (v := v) (c := c7) hsym si7.pending_empty (no_inFlight_of_structural si7)
    a (p := bAddr r.val 1) (by dsimp only [c7, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c8 := stepTarget s8; have si8 := structuralInv_step si7 s8
  have hpc8 : c8.pc a = some (.ready (.gStC (a0 * b0 + a1 * b1))) := by
    simp [c8, c7, c6, c5, c4, c3, c2, c1, stepTarget, hb1]
  have s9 := seg_step (v := v) (c := c8) (a := a) (pc := .gStC (a0 * b0 + a1 * b1)) hpc8
  let c9 := stepTarget s9; have si9 := structuralInv_step si8 s9
  have s10 := fire_store_step (v := v) (c := c9) hsym si9.pending_empty (no_inFlight_of_structural si9)
    a (p := cAddr r.val row.val) (by dsimp only [c9, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c10 := stepTarget s10; have si10 := structuralInv_step si9 s10
  have s11 := seg_step (v := v) (c := c10) (a := a) (pc := .done) (by simp [c10, stepTarget])
  let c11 := stepTarget s11; have si11 := structuralInv_step si10 s11
  refine ⟨_, c11,
    .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6
      (.cons s7 (.cons s8 (.cons s9 (.cons s10 (.cons s11 (.nil _))))))))))),
    si11, rfl, ?_⟩
  funext b
  by_cases hba : b = a
  · subst hba
    dsimp only [c11, stepTarget]
    rw [Function.update_self, Function.update_self, show (agGemmLaunch v).program b = l.program b from rfl, hnext]
    rfl
  · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, stepTarget, Function.update_of_ne hba]

/-- Helper: retire one producer CTA `prodAgent r` from any reachable configuration `c` where
`c.pc (prodAgent r) = some (.ready .pLd0)`, preserving `cAddr` cells and every other agent's PC. -/
private def retireProd {v : AGVariant} (hsym : v.symmetric = Bool.true)
    {c : Config AGPC} (sinv : StructuralInv v c) (r : Fin 2)
    (hpc : c.pc (prodAgent r) = some (.ready .pLd0)) :
    ∃ sched c',
      Run (agGemmLaunch v) c sched c' ∧
      StructuralInv v c' ∧
      (∀ rk row, c'.mem.cell (cAddr rk row) = c.mem.cell (cAddr rk row)) ∧
      c'.pc = Function.update c.pc (prodAgent r) none := by
  let l := agGemmLaunch v
  let a := prodAgent r
  let q := otherRank r
  have hnext : ∀ pc s, (l.program a).next pc s = prodNext v r pc := by
    intro pc s; fin_cases r <;> simp [l, a, agGemmLaunch, agProgram, prodAgent]
  have s1 := seg_step (v := v) (c := c) (a := a) (pc := .pLd0) hpc
  let c1 := stepTarget s1; have si1 := structuralInv_step sinv s1
  have s2 := fire_load_step (v := v) (c := c1) hsym si1.pending_empty (no_inFlight_of_structural si1)
    a (p := agAddr q.val q.val 0) (by dsimp only [c1, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨q.val, rfl⟩
  let c2 := stepTarget s2; have si2 := structuralInv_step si1 s2
  let v0 := readNatD (some (c.mem.cell (agAddr q.val q.val 0)))
  have hpc2 : c2.pc a = some (.ready (.pSt0 v0)) := by simp [c2, c1, stepTarget, v0]
  have s3 := seg_step (v := v) (c := c2) (a := a) (pc := .pSt0 v0) hpc2
  let c3 := stepTarget s3; have si3 := structuralInv_step si2 s3
  have s4 := fire_store_step (v := v) (c := c3) hsym si3.pending_empty (no_inFlight_of_structural si3)
    a (p := agAddr r.val q.val 0) (by dsimp only [c3, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c4 := stepTarget s4; have si4 := structuralInv_step si3 s4
  have s5 := seg_step (v := v) (c := c4) (a := a) (pc := .pLd1) (by simp [c4, stepTarget])
  let c5 := stepTarget s5; have si5 := structuralInv_step si4 s5
  have s6 := fire_load_step (v := v) (c := c5) hsym si5.pending_empty (no_inFlight_of_structural si5)
    a (p := agAddr q.val q.val 1) (by dsimp only [c5, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨q.val, rfl⟩
  let c6 := stepTarget s6; have si6 := structuralInv_step si5 s6
  let v1 := readNatD (some (c5.mem.cell (agAddr q.val q.val 1)))
  have hpc6 : c6.pc a = some (.ready (.pSt1 v1)) := by simp [c6, stepTarget, v1]
  have s7 := seg_step (v := v) (c := c6) (a := a) (pc := .pSt1 v1) hpc6
  let c7 := stepTarget s7; have si7 := structuralInv_step si6 s7
  have s8 := fire_store_step (v := v) (c := c7) hsym si7.pending_empty (no_inFlight_of_structural si7)
    a (p := agAddr r.val q.val 1) (by dsimp only [c7, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c8 := stepTarget s8; have si8 := structuralInv_step si7 s8
  have s9 := seg_step (v := v) (c := c8) (a := a) (pc := .pSig) (by simp [c8, stepTarget])
  let c9 := stepTarget s9; have si9 := structuralInv_step si8 s9
  have s10 := fire_store_step (v := v) (c := c9) hsym si9.pending_empty (no_inFlight_of_structural si9)
    a (p := sigAddr r.val q.val) (by dsimp only [c9, stepTarget]; rw [Function.update_self, hnext]; rfl) ⟨r.val, rfl⟩
  let c10 := stepTarget s10; have si10 := structuralInv_step si9 s10
  have s11 := seg_step (v := v) (c := c10) (a := a) (pc := .done) (by simp [c10, stepTarget])
  let c11 := stepTarget s11; have si11 := structuralInv_step si10 s11
  refine ⟨_, c11,
    .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6
      (.cons s7 (.cons s8 (.cons s9 (.cons s10 (.cons s11 (.nil _))))))))))),
    si11, ?_, ?_⟩
  · intro rk row
    simp only [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, stepTarget]
    rw [DistState.cell_putCell_ne _ (sigAddr_ne_c _ _ _ _).symm,
        DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _).symm,
        DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _).symm]
  · funext b
    by_cases hba : b = a
    · subst hba
      dsimp only [c11, stepTarget]
      rw [Function.update_self, show Function.update c.pc (prodAgent r) none a = none from Function.update_self a none c.pc,
          show (agGemmLaunch v).program a = l.program a from rfl, hnext]
      rfl
    · simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, stepTarget, a, Function.update_of_ne hba]

/-- **Negative control 2 (single change — GEMM tile started before chunk ready flag):**
`waitEnabled := false` (dropping `T.wait_eq` on `gemmRemoteAgent`). Exhibits a concrete
complete S4 `Run` where `gemmRemoteAgent 0` executes before `prodAgent 0`, reads stale
`sentinelA = 99` from `ag_buffer[0][1, 0..1]`, and completes with corrupt
`C[0][1, 0] = 99 * 5 + 99 * 7 = 1188 ≠ 43 = allGatherGemm`. -/
theorem neg_droppedWait_corrupts_output :
    ∃ sched final,
      Run (agGemmLaunch droppedWaitVariant) ((agGemmLaunch droppedWaitVariant).initial agInit) sched final ∧
      Complete final ∧
      final.mem.cell (cAddr 0 1) = .of .nat 1188 ∧
      cTensorOfState final.mem 0 (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1)), (0 : Fin 1), PUnit.unit) ≠
        VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor 0
          (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1)), (0 : Fin 1), PUnit.unit) := by
  let v := droppedWaitVariant
  let c0 := (agGemmLaunch v).initial agInit
  have si0 := structuralInv_initial v agInit
  have hrem0_0 : agInit.cell (agAddr 0 1 0) = .of .nat sentinelA := rfl
  have hrem0_1 : agInit.cell (agAddr 0 1 1) = .of .nat sentinelA := rfl
  have hrem1_0 : agInit.cell (agAddr 1 0 0) = .of .nat sentinelA := rfl
  have hrem1_1 : agInit.cell (agAddr 1 0 1) = .of .nat sentinelA := rfl
  -- 1. Retire `gemmRemoteAgent 0` FIRST (before `prodAgent 0` copies A[1]!) -> writes 1188 to `cAddr 0 1`
  obtain ⟨sc1, c1, r1, si1, hm1, hpc1⟩ :=
    retireGemmNoWait (v := v) rfl si0 (gemmRemoteAgent 0) 0 1 (.inr ⟨rfl, rfl⟩) rfl
      hrem0_0 hrem0_1 (agInit_b 0 0) (agInit_b 0 1)
  -- 2. Retire `gemmRemoteAgent 1`
  obtain ⟨sc2, c2, r2, si2, hm2, hpc2⟩ :=
    retireGemmNoWait (v := v) rfl si1 (gemmRemoteAgent 1) 1 0 (.inr ⟨rfl, rfl⟩)
      (by rw [hpc1, Function.update_of_ne (by decide)]; rfl)
      (by rw [hm1, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _)]; exact hrem1_0)
      (by rw [hm1, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _)]; exact hrem1_1)
      (by rw [hm1, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _)]; exact agInit_b 1 0)
      (by rw [hm1, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _)]; exact agInit_b 1 1)
  -- 3. Retire `gemmLocalAgent 0`
  obtain ⟨sc3, c3, r3, si3, hm3, hpc3⟩ :=
    retireGemmNoWait (v := v) rfl si2 (gemmLocalAgent 0) 0 0 (.inl ⟨rfl, rfl⟩)
      (by rw [hpc2, Function.update_of_ne (local_ne_remote 0 1),
              hpc1, Function.update_of_ne (local_ne_remote 0 0)]; rfl)
      (by rw [hm2, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _)]; exact agInit_ag_own 0 0)
      (by rw [hm2, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _)]; exact agInit_ag_own 0 1)
      (by rw [hm2, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _)]; exact agInit_b 0 0)
      (by rw [hm2, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _)]; exact agInit_b 0 1)
  -- 4. Retire `gemmLocalAgent 1`
  obtain ⟨sc4, c4, r4, si4, hm4, hpc4⟩ :=
    retireGemmNoWait (v := v) rfl si3 (gemmLocalAgent 1) 1 1 (.inl ⟨rfl, rfl⟩)
      (by rw [hpc3, Function.update_of_ne (by decide),
              hpc2, Function.update_of_ne (local_ne_remote 1 1),
              hpc1, Function.update_of_ne (local_ne_remote 1 0)]; rfl)
      (by rw [hm3, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _),
              hm2, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _)]; exact agInit_ag_own 1 0)
      (by rw [hm3, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _),
              hm2, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (agAddr_ne_c _ _ _ _ _)]; exact agInit_ag_own 1 1)
      (by rw [hm3, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _),
              hm2, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _)]; exact agInit_b 1 0)
      (by rw [hm3, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _),
              hm2, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _),
              hm1, DistState.cell_putCell_ne _ (bAddr_ne_c _ _ _ _)]; exact agInit_b 1 1)
  -- 5. Retire `prodAgent 0`
  obtain ⟨sc5, c5, r5, si5, hc5, hpc5⟩ :=
    retireProd (v := v) rfl si4 0
      (by rw [hpc4, Function.update_of_ne (prodAgent_ne_local 0 1),
              hpc3, Function.update_of_ne (prodAgent_ne_local 0 0),
              hpc2, Function.update_of_ne (prodAgent_ne_remote 0 1),
              hpc1, Function.update_of_ne (prodAgent_ne_remote 0 0)]; rfl)
  -- 6. Retire `prodAgent 1`
  obtain ⟨sc6, c6, r6, si6, hc6, hpc6⟩ :=
    retireProd (v := v) rfl si5 1
      (by rw [hpc5, Function.update_of_ne (by decide),
              hpc4, Function.update_of_ne (prodAgent_ne_local 1 1),
              hpc3, Function.update_of_ne (prodAgent_ne_local 1 0),
              hpc2, Function.update_of_ne (prodAgent_ne_remote 1 1),
              hpc1, Function.update_of_ne (prodAgent_ne_remote 1 0)]; rfl)
  have rAll := run_append r1 (run_append r2 (run_append r3 (run_append r4 (run_append r5 r6))))
  have hcomp : Complete c6 := by
    refine ⟨?_, fun o ho => by rw [si6.pending_empty] at ho; cases ho⟩
    intro a
    by_cases h0 : a = prodAgent 1; · subst h0; rw [hpc6, Function.update_self]
    rw [hpc6, Function.update_of_ne h0]
    by_cases h1 : a = prodAgent 0; · subst h1; rw [hpc5, Function.update_self]
    rw [hpc5, Function.update_of_ne h1]
    by_cases h2 : a = gemmLocalAgent 1; · subst h2; rw [hpc4, Function.update_self]
    rw [hpc4, Function.update_of_ne h2]
    by_cases h3 : a = gemmLocalAgent 0; · subst h3; rw [hpc3, Function.update_self]
    rw [hpc3, Function.update_of_ne h3]
    by_cases h4 : a = gemmRemoteAgent 1; · subst h4; rw [hpc2, Function.update_self]
    rw [hpc2, Function.update_of_ne h4]
    by_cases h5 : a = gemmRemoteAgent 0; · subst h5; rw [hpc1, Function.update_self]
    rw [hpc1, Function.update_of_ne h5]
    match a with
    | .cta ⟨0, [0]⟩ => exact absurd rfl h1
    | .cta ⟨1, [0]⟩ => exact absurd rfl h0
    | .cta ⟨0, [1]⟩ => exact absurd rfl h3
    | .cta ⟨1, [1]⟩ => exact absurd rfl h2
    | .cta ⟨0, [2]⟩ => exact absurd rfl h5
    | .cta ⟨1, [2]⟩ => exact absurd rfl h4
    | .cta ⟨n + 2, [0]⟩ | .cta ⟨n + 2, [1]⟩ | .cta ⟨n + 2, [2]⟩ =>
      simp [Launch.initial, agGemmLaunch]
    | .rank _ | .cta ⟨_, []⟩ | .cta ⟨_, [_, _]⟩ | .cta ⟨_, _ :: _ :: _ :: _⟩
    | .group .. | .thread .. | .cta ⟨_, [_ + 3]⟩ =>
      simp [Launch.initial, agGemmLaunch]
  have hc01 : c6.mem.cell (cAddr 0 1) = .of .nat 1188 := by
    rw [hc6 0 1, hc5 0 1, hm4]; dsimp only [Fin.val_zero, Fin.val_one]
    rw [DistState.cell_putCell_ne _ (by decide : cAddr 0 1 ≠ cAddr 1 1),
        hm3]; dsimp only [Fin.val_zero, Fin.val_one]
    rw [DistState.cell_putCell_ne _ (by decide : cAddr 0 1 ≠ cAddr 0 0),
        hm2]; dsimp only [Fin.val_zero, Fin.val_one]
    rw [DistState.cell_putCell_ne _ (by decide : cAddr 0 1 ≠ cAddr 1 0),
        hm1]; dsimp only [Fin.val_zero, Fin.val_one]
    rw [DistState.cell_putCell]
    rfl
  refine ⟨_, c6, rAll, hcomp, hc01, ?_⟩
  rw [fixture_matches_allGatherGemm]
  simp only [cTensorOfState]
  have hfin : cAddr (0 : Fin 2).val (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1))).val = cAddr 0 1 := rfl
  rw [hfin, hc01]
  simp [MemCell.readAs, MemCell.of, fixtureExpected]

/-- **Negative control 4 (single change — non-symmetric heap):** `symmetric := false`.
Exhibits a concrete 1-step S4 `Run` reaching a `Fault` (`¬ Safe`) when `prodAgent 0`
attempts `T.get_block` from remote `ag_buffer[1][1, 0]`. -/
theorem neg_nonSymmetric_fault :
    ∃ sched f,
      Run (agGemmLaunch nonSymmetricVariant) ((agGemmLaunch nonSymmetricVariant).initial agInit) sched f ∧
      Fault (agGemmLaunch nonSymmetricVariant) f := by
  let v := nonSymmetricVariant
  let c0 := (agGemmLaunch v).initial agInit
  have s1 := seg_step (v := v) (c := c0) (a := prodAgent 0) (pc := .pLd0) rfl
  let c1 := stepTarget s1
  refine ⟨[.agent (prodAgent 0)], c1, .cons s1 (.nil _),
    .inl ⟨prodAgent 0,
      .waiting (ldPlain (prodAgent 0) (agAddr 1 1 0)) [] (fun vs => .pSt0 (readNatD (vs[0]?.join))),
      ?_, ?_, ?_⟩⟩
  · dsimp only [c1, stepTarget]; rw [Function.update_self]; rfl
  · rintro ⟨next, hst⟩
    cases hst with
    | segment atPC _ _ _ _ => simp [c1, stepTarget, agGemmLaunch, agProgram, prodAgent, prodNext, Next.cursor] at atPC
    | fire atPC _ events =>
      simp [c1, stepTarget, agGemmLaunch, agProgram, prodAgent, prodNext, Next.cursor] at atPC
      obtain ⟨rfl, rfl, rfl⟩ := atPC
      cases events with
      | cons hacc _ _ _ _ =>
        have hbad := hacc .load (agAddr 1 1 0) .plain (by simp [ldPlain, Event.accesses, otherRank])
        simp [AccessibleAt, agGemmLaunch, nonSymmetricVariant, agAddr, ldPlain, Agent.rankOf] at hbad
  · rintro ⟨_, hblk⟩
    obtain ⟨pre, x, post, mid, vs, heq, hpre, hacc, _⟩ := hblk
    cases pre with
    | nil =>
      simp at heq; obtain ⟨rfl, rfl⟩ := heq
      have hbad := hacc .load (agAddr 1 1 0) .plain (by simp [ldPlain, Event.accesses])
      simp [AccessibleAt, agGemmLaunch, nonSymmetricVariant, agAddr, prodAgent, ldPlain, Agent.rankOf] at hbad
    | cons _ _ => simp at heq

end VeriTile.Bench.TileScale.AllGatherGemm.Contract


