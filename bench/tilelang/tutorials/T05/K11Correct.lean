import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T05.References.K11AtomicCasBarrier
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 05 (K11) — Intra-Node Peer Atomic Barrier S4 Proof (#2587 Part 3A)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`), cross-rank arrival-to-acquire
happens-before (`k11_hb_arrival_before_acquire`, pure CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`,
zero `CountingEdge`s), flag-reset postcondition (`K11FlagsZero`), and completion (`Completes`) on
the elaborated `tilescale { ... }` quotation `References.K11AtomicCasBarrier.program` (a
project-authored port targeting TileScale `71e71457`; the pinned upstream TileScale tree has no
Tutorial 05 K11 barrier tutorial and lacks device-side `atomic_cas`), lowered through the
bench-local AST lowerer in `Common.lean` reusing `#2595`/`#2655`'s argument, expression, and row
lowerers (not `Scale.Cursor.program`).

## Scope disclosure
- **Project-authored port & surface correspondence:** Mirrors Triton-distributed K11
  (`bench/dist/tutorials/T05/common_ops_k11.py`, `barrier_all_intra_node_atomic_cas_block`).
  Because pinned TileScale `71e71457` does not expose device-side `atomic_cas`, this port uses
  admitted system-scope `T.wait_eq` (`scope="sys", semantics="acquire"`) and `T.st`
  (`scope="sys", sem="release"`) around `T.sync_threads()`.
- **Reduced geometry proved:** 3-rank intra-node barrier (`LOCAL_WORLD_SIZE = 3`,
  `SIGNAL_VALUE = 1`, `RESET_VALUE = 0`, `THREADS = 128`, `reach := .global`), single round from
  zeroed flags (`K11FreshFlags init`). 9 active thread actors `.thread ⟨r, [0]⟩ 0 tx` (`r, tx < 3`),
  plus `k11_inactive_thread_empty` verifying inactive threads (`tx = 3`) lower to `[]`. The
  trailing `T.sync_threads()` site is verified via `Statement.syncOp` + signed
  `TileLangSync.blockBarrier`.
- **Three single-change AST negative controls directly on `K11AtomicCasBarrier.program`:**
  1. `k11_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` directly in `k11Spec`
     produces a reachable S4 `DataRace` (`¬ DRF`) on `symm_flag`.
  2. `k11_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"`
     directly in `k11Spec` produces a reachable S4 `DataRace` (`¬ DRF`) on `symm_flag`.
  3. `k11_neg_nonzero_reset`: specializing unmodified `K11AtomicCasBarrier.program` with
     `RESET_VALUE = 2` completes with `symm_flag = 2 ≠ 0` (`¬ ImplementsAll` against
     `K11FlagsZero`), mirroring the GPU batch's deterministic negative control.

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T05.K11Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T05.References

/-! ## 1. AST Specialization, Symmetric Heap, Actors, and Source-to-Launch Correspondence -/

def flagAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_flag, off⟩

def k11SymmNames : List Name := [`symm_flag]
def k11Symm : RegionName → Bool := symmOfNames k11SymmNames

private theorem flagAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    flagAddr r1 o1 = flagAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem flagAddr_ne_of_ne {r1 o1 r2 o2 : Nat} (h : r1 ≠ r2 ∨ o1 ≠ o2) :
    flagAddr r1 o1 ≠ flagAddr r2 o2 := by
  intro heq; rw [flagAddr_eq_iff] at heq
  rcases h with h1 | h2
  · exact h1 heq.1
  · exact h2 heq.2

def k11SpecOf? (resetVal : Nat) : Except String Program :=
  K11AtomicCasBarrier.program.bind
    [(`LOCAL_WORLD_SIZE, .integer 3), (`SIGNAL_VALUE, .integer 1),
     (`RESET_VALUE, .integer resetVal), (`THREADS, .integer 128)]

def k11Spec? : Except String Program := k11SpecOf? 0
def k11Spec : Program := k11Spec?.toOption.getD K11AtomicCasBarrier.program

theorem k11Spec_valid :
    k11Spec? = .ok k11Spec ∧
    k11Spec.accepted = Bool.true ∧
    k11Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- The `T.sync_threads()` barrier extracted from verbatim `K11AtomicCasBarrier.program` lowers via
`Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
theorem k11_barriers_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarriers K11AtomicCasBarrier.program).map (fun s => lowerBlockBarrierStmt s x) =
      [expected] := by
  have hbar : extractBarriers K11AtomicCasBarrier.program = [.invoke `T.sync_threads []] := rfl
  rw [hbar]
  simp only [List.map_cons, List.map_nil, syncThreads_lower_tilelangSync x hi he ht hw]

def k11Actor (r tx : Nat) : Agent := .thread ⟨r, [0]⟩ 0 tx

/-- Active thread coordinate map for K11: 3 ranks × 3 active threads (`tx < 3`). -/
def k11Actors : Agent → Option (Nat × List Nat × List Nat)
  | .thread ⟨r, [0]⟩ 0 tx => if r < 3 ∧ tx < 3 then some (r, [0], [tx, 0, 0]) else none
  | _ => none

def k11LaunchOf (p : Program) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch p 3 k11Symm (emptyState 3) k11Actors w

abbrev k11Launch (w : CellWrites) : Launch (List Protocol.Instr) := k11LaunchOf k11Spec w

def k11SymCode (sm wm : Dist.Mode) (resetVal r tx : Nat) : List SymInstr :=
  [.waitEq ⟨.global tx, `symm_flag, r⟩ 0 wm,
   .store ⟨.global tx, `symm_flag, r⟩ sm (.of .nat 1),
   .waitEq ⟨.global r, `symm_flag, tx⟩ 1 wm,
   .store ⟨.global r, `symm_flag, tx⟩ sm (.of .nat resetVal)]

def k11Code (sm wm : Dist.Mode) (resetVal r tx : Nat) : List Protocol.Instr :=
  [.emit (.wait (.word (flagAddr tx r)) .eq 0 wm) .noValue,
   .emit (.access .store (flagAddr tx r) sm) (.store (.of .nat 1)),
   .emit (.wait (.word (flagAddr r tx)) .eq 1 wm) .noValue,
   .emit (.access .store (flagAddr r tx) sm) (.store (.of .nat resetVal))]

private theorem k11SymCode_map (sm wm : Dist.Mode) (resetVal r tx : Nat) :
    (k11SymCode sm wm resetVal r tx).map SymInstr.toInstr = k11Code sm wm resetVal r tx := rfl

def k11ExpectedBody (sm wm : Dist.Mode) (resetVal : Nat) : Agent → Option (List Protocol.Instr)
  | .thread ⟨r, [0]⟩ 0 tx => if r < 3 ∧ tx < 3 then some (k11Code sm wm resetVal r tx) else none
  | _ => none

private theorem k11_lower_table :
    ∀ r tx : Fin 3,
      lowerProgramAgent k11Spec r.val 3 [0] [tx.val, 0, 0] k11Symm (k11Actor r.val tx.val) (emptyState 3) =
        .ok (k11Code (.atomic .sys .release) (.atomic .sys .acquire) 0 r.val tx.val) := by
  intro r tx
  rw [← k11SymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k11Spec_valid.2.1 k11Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k11SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases tx <;> exact ⟨rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases tx <;> decide +kernel)

/-- Verify inactive thread `tx = 3` lowers to `[]` directly from `k11Spec`. -/
theorem k11_inactive_thread_empty :
    ∀ r : Fin 3,
      lowerProgramAgent k11Spec r.val 3 [0] [3, 0, 0] k11Symm (k11Actor r.val 3) (emptyState 3) =
        .ok [] := by
  intro r
  exact lowerProgramAgent_eq_of_checkSym (expected := []) k11Spec_valid.2.1 k11Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k11SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> exact ⟨rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for K11: `astBody` lowered directly from
`K11AtomicCasBarrier.program` equals `k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0`. -/
theorem k11_body_eq :
    astBody k11Spec 3 k11Symm (emptyState 3) k11Actors =
      k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 := by
  funext a
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              simp only [astBody, k11Actors, k11ExpectedBody]
              by_cases h : r < 3 ∧ tx < 3
              · rw [if_pos h, if_pos h]
                have hl := k11_lower_table ⟨r, h.1⟩ ⟨tx, h.2⟩
                change (lowerProgramAgent k11Spec r 3 [0] [tx, 0, 0] k11Symm (k11Actor r tx) (emptyState 3)).toOption = _
                rw [hl]; rfl
              · rw [if_neg h, if_neg h]
            | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
          | cons _ _ => simp [astBody, k11Actors, k11ExpectedBody]
      | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
  | _ => rfl

theorem k11_launch_eq (w : CellWrites) :
    k11Launch w = Protocol.launch (mkEnv k11Symm w)
      (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0) := by
  unfold k11Launch k11LaunchOf astLaunch
  rw [k11_body_eq]

/-! ## 2. Specification, S4 Safety (`SoundLaunch`, `DRF`, `NoFault`), and Cross-Rank HB -/

/-- Precondition for single-round K11: every `symm_flag[r, p]` starts at `0`. -/
def K11FreshFlags (s : DistState) : Prop :=
  ∀ r p : Fin 3, s.cell (flagAddr r.val p.val) = .of .nat 0

/-- Postcondition for single-round K11: every `symm_flag[r, p]` returns to `0`. -/
def K11FlagsZero (s : DistState) : Prop :=
  ∀ r p : Fin 3, s.cell (flagAddr r.val p.val) = .of .nat 0

private theorem k11_acc_flag (a : Agent) (r off : Nat) : AccessibleAt k11Symm a (flagAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k11SymmNames]))⟩

private theorem k11_supported (sm wm : Dist.Mode) (rv : Nat) :
    ∀ a code, k11ExpectedBody sm wm rv a = some code → SupportedCode k11Symm a code := by
  intro a code hb
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k11ExpectedBody] at hb
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              simp only [k11ExpectedBody] at hb; split at hb
              · cases hb; intro ins hm
                simp only [k11Code, List.mem_cons, List.not_mem_nil, or_false] at hm
                rcases hm with rfl | rfl | rfl | rfl <;> exact k11_acc_flag _ _ _
              · cases hb
            | succ _ => simp [k11ExpectedBody] at hb
          | cons _ _ => simp [k11ExpectedBody] at hb
      | succ _ => simp [k11ExpectedBody] at hb
  | _ => simp [k11ExpectedBody] at hb

private theorem k11_dims (sm wm : Dist.Mode) (rv : Nat) :
    ∀ a c, (k11ExpectedBody sm wm rv a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hs hcta
  cases a with
  | thread c' g tx =>
    cases hcta; cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k11ExpectedBody] at hs
        | cons pid rest =>
          cases rest with
          | nil => cases pid with | zero => rfl | succ _ => simp [k11ExpectedBody] at hs
          | cons _ _ => simp [k11ExpectedBody] at hs
      | succ _ => simp [k11ExpectedBody] at hs
  | _ => simp [k11ExpectedBody] at hs

private theorem k11_access_char {sm wm : Dist.Mode} {rv : Nat} {a : Agent} {e : Event}
    {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k11ExpectedBody sm wm rv a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    ∃ r tx, r < 3 ∧ tx < 3 ∧ a = k11Actor r tx ∧
      ((k = .load ∧ m = wm ∧ (p = flagAddr tx r ∨ p = flagAddr r tx)) ∨
       (k = .store ∧ m = sm ∧ (p = flagAddr tx r ∨ p = flagAddr r tx))) := by
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k11ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              by_cases h : r < 3 ∧ tx < 3
              · simp only [k11ExpectedBody] at hmem; rw [if_pos h] at hmem
                simp only [Option.getD_some, k11Code, scriptTrace, List.mem_cons, List.not_mem_nil,
                  or_false, Prod.mk.injEq] at hmem
                refine ⟨r, tx, h.1, h.2, rfl, ?_⟩
                rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                  (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
                   rcases hacc with ⟨rfl, rfl, rfl⟩)
                · exact Or.inl ⟨rfl, rfl, Or.inl rfl⟩
                · exact Or.inr ⟨rfl, rfl, Or.inl rfl⟩
                · exact Or.inl ⟨rfl, rfl, Or.inr rfl⟩
                · exact Or.inr ⟨rfl, rfl, Or.inr rfl⟩
              · simp only [k11ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
            | succ _ => simp [k11ExpectedBody, scriptTrace] at hmem
          | cons _ _ => simp [k11ExpectedBody, scriptTrace] at hmem
      | succ _ => simp [k11ExpectedBody, scriptTrace] at hmem
  | _ => simp [k11ExpectedBody, scriptTrace] at hmem

/-- K11 is race-free across ALL reachable prefixes and ALL schedules (`DRF`). -/
theorem k11_drf (w : CellWrites) (init : DistState) : DRF (k11Launch w) init := by
  rw [k11_launch_eq]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, _, hi, hj, hacc1, hacc2, _, hnatom, _⟩
  have hsup := k11_supported (.atomic .sys .release) (.atomic .sys .acquire) 0
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued hsup run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued hsup run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 a1).getD []) :=
    (actorIssued_prefix hsup run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec hsup run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 a2).getD []) :=
    (actorIssued_prefix hsup run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec hsup run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  obtain ⟨_, _, _, _, rfl, hc1⟩ := k11_access_char hs1 ha1
  obtain ⟨_, _, _, _, rfl, hc2⟩ := k11_access_char hs2 ha2
  rcases hc1 with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
  rcases hc2 with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
  exact hnatom (by simp [Mode.AtomicFor, Scope.covers])

/-- K11 is fault-free across all reachable schedules from any `K11FreshFlags init`. -/
theorem k11_no_fault (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) :
    ¬ Fault (k11Launch w) f := by
  rw [k11_launch_eq] at run ⊢
  have hsup := k11_supported (.atomic .sys .release) (.atomic .sys .acquire) 0
  refine protocol_no_fault hsup ?_ run
  intro a p n m hmem
  have hacc : (AccessKind.load, p, m) ∈ (Event.wait (.word p) .eq n m).accesses := by simp [Event.accesses]
  obtain ⟨r, tx, hr, htx, rfl, hc⟩ := k11_access_char hmem hacc
  have hinitNat : ∃ k, (init.cell p).readAs .nat = some k := by
    rcases hc with ⟨_, _, rfl | rfl⟩ | ⟨hk, _⟩
    · exact ⟨0, by rw [hfresh ⟨tx, htx⟩ ⟨r, hr⟩]; rfl⟩
    · exact ⟨0, by rw [hfresh ⟨r, hr⟩ ⟨tx, htx⟩]; rfl⟩
    · cases hk
  refine protocol_nat_cell_preserved hsup hinitNat
    (fun b code hb m' v hm' => by
      cases b with
      | thread c g tb =>
        cases c with | mk rb pids =>
          cases g with
          | zero =>
            cases pids with
            | nil => simp [k11ExpectedBody] at hb
            | cons pb rest =>
              cases rest with
              | nil =>
                cases pb with
                | zero =>
                  simp only [k11ExpectedBody] at hb; split at hb
                  · cases hb; simp only [k11Code, List.mem_cons, List.not_mem_nil, or_false] at hm'
                    rcases hm' with h | h | h | h
                    · cases h
                    · injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨1, rfl⟩
                    · cases h
                    · injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨0, rfl⟩
                  · cases hb
                | succ _ => simp [k11ExpectedBody] at hb
              | cons _ _ => simp [k11ExpectedBody] at hb
          | succ _ => simp [k11ExpectedBody] at hb
      | _ => simp [k11ExpectedBody] at hb)
    (fun b code hb src hm' => by
      cases b with
      | thread c g tb =>
        cases c with | mk rb pids =>
          cases g with
          | zero =>
            cases pids with
            | nil => simp [k11ExpectedBody] at hb
            | cons pb rest =>
              cases rest with
              | nil =>
                cases pb with
                | zero =>
                  simp only [k11ExpectedBody] at hb; split at hb
                  · cases hb; simp [k11Code] at hm'
                  · cases hb
                | succ _ => simp [k11ExpectedBody] at hb
              | cons _ _ => simp [k11ExpectedBody] at hb
          | succ _ => simp [k11ExpectedBody] at hb
      | _ => simp [k11ExpectedBody] at hb)
    run

/-- Classify every store to `flagAddr dst src`: it is either `k11Actor src dst` writing `1` at
script pos 1, or `k11Actor dst src` writing `0` at script pos 3. -/
private theorem k11_flag_store_pos {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0))
      ((Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0)).initial init) cs f)
    {dst src : Fin 3} {i : Nat} {a : Agent} {m : Dist.Mode} {v : MemCell}
    (hi : f.history[i]? = some (.issued a ⟨a, .access .store (flagAddr dst.val src.val) m, .store v⟩)) :
    m = .atomic .sys .release ∧
    ((a = k11Actor src.val dst.val ∧ v = .of .nat 1 ∧
        (actorIssued a f.history)[1]? = some (i, .access .store (flagAddr dst.val src.val) m, .store v)) ∨
     (a = k11Actor dst.val src.val ∧ v = .of .nat 0 ∧
        (actorIssued a f.history)[3]? = some (i, .access .store (flagAddr dst.val src.val) m, .store v))) := by
  have hsup := k11_supported (.atomic .sys .release) (.atomic .sys .acquire) 0
  obtain ⟨pos, _, hget, hscr⟩ := issued_has_script_pos hsup run hi
  have hmem : (a, Event.access .store (flagAddr dst.val src.val) m) ∈
      scriptTrace a ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 a).getD []) :=
    (actorIssued_prefix hsup run a).subset
      (List.mem_map.mpr ⟨(i, _, _), ((actorIssued_spec hsup run a).2.2 i _ _).mpr hi, rfl⟩)
  obtain ⟨r, tx, hr, htx, rfl, hc⟩ := k11_access_char (k := .store) (p := flagAddr dst.val src.val) (m := m)
    hmem (by simp [Event.accesses])
  rcases hc with ⟨hk, _⟩ | ⟨-, rfl, haddr⟩
  · cases hk
  · refine ⟨rfl, ?_⟩
    have hbd : (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 (k11Actor r tx)).getD [] =
        k11Code (.atomic .sys .release) (.atomic .sys .acquire) 0 r tx := by
      simp [k11Actor, k11ExpectedBody, hr, htx]
    rw [hbd] at hscr
    simp only [k11Code, scriptTrace] at hscr
    match pos with
    | 0 | 2 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq] at hscr
      cases hscr.2
    | 1 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq, Event.access.injEq] at hscr
      have hfq := hscr.2.2.1; rw [flagAddr_eq_iff] at hfq
      rcases hfq with ⟨rfl, rfl⟩
      have hval : AccessValue.store v = .store (.of .nat 1) := by
        apply actorIssued_emit_data_at_pos hsup run hget
        rw [hbd]; rfl
      injection hval with hv; subst hv
      exact Or.inl ⟨rfl, rfl, hget⟩
    | 3 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq, Event.access.injEq] at hscr
      have hfq := hscr.2.2.1; rw [flagAddr_eq_iff] at hfq
      rcases hfq with ⟨rfl, rfl⟩
      have hval : AccessValue.store v = .store (.of .nat 0) := by
        apply actorIssued_emit_data_at_pos hsup run hget
        rw [hbd]; rfl
      injection hval with hv; subst hv
      exact Or.inr ⟨rfl, rfl, hget⟩
    | n + 4 => simp at hscr

/-- **Cross-rank arrival-to-acquire HB ordering (zero `CountingEdge`s):**
On every completed schedule of K11 from `K11FreshFlags init`, for every pair of ranks `src, dst : Fin 3`,
`k11Actor src dst`'s arrival release (`store 1`) happens-before (`HB` via pure CUDA `ReadsFrom` +
`SyncEdge.hb_of_readsFrom`) `k11Actor dst src`'s acquire wait (`wait_eq 1`), which happens-before
`k11Actor dst src`'s reset store (`store 0`). -/
theorem k11_hb_arrival_before_acquire (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init)
    {cs f} (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) (done : Complete f)
    (src dst : Fin 3) (p : Addr) :
    ∃ iRel iAcq iRst,
      f.history[iRel]? = some (.issued (k11Actor src.val dst.val)
        ⟨k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 1)⟩) ∧
      f.history[iAcq]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩) ∧
      f.history[iRst]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 0)⟩) ∧
      HB (k11Launch w) f.history p iRel iAcq ∧
      HB (k11Launch w) f.history p iAcq iRst := by
  rw [k11_launch_eq] at run ⊢
  have hsup := k11_supported (.atomic .sys .release) (.atomic .sys .acquire) 0
  let aD := k11Actor dst.val src.val
  have hbodyD : k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 aD =
      some (k11Code (.atomic .sys .release) (.atomic .sys .acquire) 0 dst.val src.val) := by
    simp [aD, k11Actor, k11ExpectedBody, dst.isLt, src.isLt]
  have hlenD : (actorIssued aD f.history).length = 4 := by
    have h := congrArg List.length (actorIssued_complete hsup run done aD)
    simp [hbodyD, k11Code, scriptTrace] at h; exact h
  have hscrAcq : (scriptTrace aD ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 aD).getD []))[2]? =
      some (aD, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire)) := by
    rw [hbodyD]; rfl
  have hscrRst : (scriptTrace aD ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 aD).getD []))[3]? =
      some (aD, .access .store (flagAddr dst.val src.val) (.atomic .sys .release)) := by
    rw [hbodyD]; rfl
  obtain ⟨iAcq, dAcq, hgetAcq, hAcq⟩ := actorIssued_at_pos hsup run (by omega) hscrAcq
  obtain ⟨iRst, dRst, hgetRst, hRst⟩ := actorIssued_at_pos hsup run (by omega) hscrRst
  have hdAcq : dAcq = .noValue := by
    cases protocol_history_supported hsup run _ (List.mem_of_getElem? hAcq); rfl
  subst hdAcq
  have hdRst : dRst = .store (.of .nat 0) := by
    apply actorIssued_emit_data_at_pos hsup run hgetRst
    rw [hbodyD]; rfl
  subst hdRst
  have hneInit : (init.cell (flagAddr dst.val src.val)).readAs .nat ≠ some 1 := by
    rw [hfresh dst src]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hltRelAcq, hRel, hvRel, hclean⟩ :=
    last_write_before_wait hsup run hAcq hneInit
  obtain ⟨rfl, hcases⟩ := k11_flag_store_pos run hRel
  rcases hcases with ⟨rfl, rfl, _⟩ | ⟨_, rfl, _⟩
  · have hltAcqRst : iAcq < iRst :=
      pairwise_lt_of_getElem? (actorIssued_spec hsup run aD).2.1 (by omega) hgetAcq hgetRst
    have hhb1 : HB (Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0)) f.history p iRel iAcq :=
      hb_of_sys_rel_acq hltRelAcq hRel hAcq (fun idx x h1 h2 hidx kind mode hacc => by
        cases hw : kind.writes
        · rfl
        · exact False.elim (hclean idx x h1 h2 hidx ⟨kind, mode, hacc, hw⟩))
    have hhb2 : HB (Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0)) f.history p iAcq iRst :=
      hb_of_po hltAcqRst hAcq hRst
    exact ⟨iRel, iAcq, iRst, hRel, hAcq, hRst, hhb1, hhb2⟩
  · simp [MemCell.readAs, MemCell.of] at hvRel

/-- All-schedules K11 postcondition: on every completed run from `K11FreshFlags init`, every flag
word `symm_flag[dst, src]` returns to `0`. -/
theorem k11_post (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) (done : Complete f) :
    K11FlagsZero f.mem := by
  intro dst src
  rw [k11_launch_eq] at run
  have hsup := k11_supported (.atomic .sys .release) (.atomic .sys .acquire) 0
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  let aD := k11Actor dst.val src.val
  have hbodyD : k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 aD =
      some (k11Code (.atomic .sys .release) (.atomic .sys .acquire) 0 dst.val src.val) := by
    simp [aD, k11Actor, k11ExpectedBody, dst.isLt, src.isLt]
  have hlenD : (actorIssued aD f.history).length = 4 := by
    have h := congrArg List.length (actorIssued_complete hsup run done aD)
    simp [hbodyD, k11Code, scriptTrace] at h; exact h
  have hscrAcq : (scriptTrace aD ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 aD).getD []))[2]? =
      some (aD, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire)) := by
    rw [hbodyD]; rfl
  have hscrRst : (scriptTrace aD ((k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 0 aD).getD []))[3]? =
      some (aD, .access .store (flagAddr dst.val src.val) (.atomic .sys .release)) := by
    rw [hbodyD]; rfl
  obtain ⟨iAcq, dAcq, hgetAcq, hAcq⟩ := actorIssued_at_pos hsup run (by omega) hscrAcq
  obtain ⟨iRst, dRst, hgetRst, hRst⟩ := actorIssued_at_pos hsup run (by omega) hscrRst
  have hdAcq : dAcq = .noValue := by
    cases protocol_history_supported hsup run _ (List.mem_of_getElem? hAcq); rfl
  subst hdAcq
  have hltAcqRst : iAcq < iRst :=
    pairwise_lt_of_getElem? (actorIssued_spec hsup run aD).2.1 (by omega) hgetAcq hgetRst
  have hneInit : (init.cell (flagAddr dst.val src.val)).readAs .nat ≠ some 1 := by
    rw [hfresh dst src]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hltRelAcq, hRel, hvRel, _⟩ :=
    last_write_before_wait hsup run hAcq hneInit
  obtain ⟨rfl, hcasesRel⟩ := k11_flag_store_pos run hRel
  have hgetRel : (actorIssued (k11Actor src.val dst.val) f.history)[1]? =
      some (iRel, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), .store (.of .nat 1)) := by
    rcases hcasesRel with ⟨rfl, rfl, hg⟩ | ⟨_, rfl, _⟩
    · exact hg
    · simp [MemCell.readAs, MemCell.of] at hvRel
  rw [hmem]
  rcases replayMem_cases w init f.history (flagAddr dst.val src.val) hsupp with
    ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hlast, hcellEq, hnoneAfter⟩
  · exact False.elim (hnoW iRst _ hRst ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩)
  · obtain ⟨rfl, hcasesL⟩ := k11_flag_store_pos run hlast
    rcases hcasesL with ⟨rfl, rfl, hgetL⟩ | ⟨_, rfl, _⟩
    · -- Cannot be `iRel` because `iRel < iAcq < iRst` and `hnoneAfter` forbids writes after `ilast`!
      rw [hgetRel] at hgetL
      injection hgetL with hp; injection hp with hEqIdx
      subst hEqIdx
      exact False.elim (hnoneAfter iRst _ (by omega) hRst
        ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩)
    · exact hcellEq

/-! ## 3. Completing Run and `ImplementsAll ∧ Completes` -/

private theorem k11_run_phase1 {rv : Nat} (w : CellWrites) (r tx : Nat)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k11Actor r tx) = some (.ready (k11Code (.atomic .sys .release) (.atomic .sys .acquire) rv r tx)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hzero : s.mem.cell (flagAddr tx r) = .of .nat 0) :
    ∃ cs t, Run (Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv)) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k11Actor r tx)
        (some (.ready
          [.emit (.wait (.word (flagAddr r tx)) .eq 1 (.atomic .sys .acquire)) .noValue,
           .emit (.access .store (flagAddr r tx) (.atomic .sys .release)) (.store (.of .nat rv))])) ∧
      t.mem.cell (flagAddr tx r) = .of .nat 1 ∧
      ∀ q, q ≠ flagAddr tx r → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k11Symm w
  let body := k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv
  let a := k11Actor r tx
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k11_acc_flag a _ _) (by rw [hzero]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k11_acc_flag a _ _)
  refine ⟨_, s2, run_trans r1 r2, p2, cl2, ?_, ?_, fun q hne => ?_⟩
  · rw [pc2, pc1]; simp [a, Function.update_idem]
  · rw [m2]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · rw [m2]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m1]

private theorem k11_run_phase2 {rv : Nat} (w : CellWrites) (r tx : Nat)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k11Actor r tx) = some (.ready
      [.emit (.wait (.word (flagAddr r tx)) .eq 1 (.atomic .sys .acquire)) .noValue,
       .emit (.access .store (flagAddr r tx) (.atomic .sys .release)) (.store (.of .nat rv))]))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hone : s.mem.cell (flagAddr r tx) = .of .nat 1) :
    ∃ cs t, Run (Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv)) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k11Actor r tx) none ∧
      t.mem.cell (flagAddr r tx) = .of .nat rv ∧
      ∀ q, q ≠ flagAddr r tx → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k11Symm w
  let body := k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv
  let a := k11Actor r tx
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k11_acc_flag a _ _) (by rw [hone]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k11_acc_flag a _ _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_finish (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2
  refine ⟨_, s3, run_trans r1 (run_trans r2 r3), p3, cl3, ?_, ?_, fun q hne => ?_⟩
  · rw [pc3, pc2, pc1]; simp [a, Function.update_idem]
  · rw [m3, m2]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · rw [m3, m2]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m1]

/-- Complete a 9-actor barrier run for arbitrary `resetVal`: all 9 Phase-1 arrivals, then all 9
Phase-2 acquires+resets, leaving every `flagAddr r tx = .of .nat resetVal`. -/
private theorem k11_complete_with_reset (rv : Nat) (w : CellWrites) (init : DistState)
    (hfresh : K11FreshFlags init) :
    ∃ cs f, Run (Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv))
      ((Protocol.launch (mkEnv k11Symm w)
        (k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv)).initial init) cs f ∧
      Complete f ∧ f.mem.cell (flagAddr 0 0) = .of .nat rv := by
  let env := mkEnv k11Symm w
  let body := k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) rv
  let s0 := (Protocol.launch env body).initial init
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hA0 : ∀ r t, r < 3 → t < 3 →
      s0.pc (k11Actor r t) = some (.ready (k11Code (.atomic .sys .release) (.atomic .sys .acquire) rv r t)) := by
    intro r t hr ht
    simp only [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, k11Actor]
    rw [if_pos ⟨hr, ht⟩]; rfl
  have hz0 : ∀ r t : Fin 3, s0.mem.cell (flagAddr r.val t.val) = .of .nat 0 := fun r t => hfresh r t
  -- Phase 1: all 9 actors wait 0 and set remote slot to 1.
  obtain ⟨_, s1, r1, p1, cl1, pc1, f00, fr1⟩ := k11_run_phase1 w 0 0 (hA0 0 0 (by decide) (by decide)) hp0 hcl0 (hz0 0 0)
  obtain ⟨_, s2, r2, p2, cl2, pc2, f10, fr2⟩ := k11_run_phase1 w 0 1 (by rw [pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 (by decide) (by decide)) p1 cl1 (by rw [fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 1 0)
  obtain ⟨_, s3, r3, p3, cl3, pc3, f20, fr3⟩ := k11_run_phase1 w 0 2 (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 2 (by decide) (by decide)) p2 cl2 (by rw [fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 2 0)
  obtain ⟨_, s4, r4, p4, cl4, pc4, f01, fr4⟩ := k11_run_phase1 w 1 0 (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 (by decide) (by decide)) p3 cl3 (by rw [fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 0 1)
  obtain ⟨_, s5, r5, p5, cl5, pc5, f11, fr5⟩ := k11_run_phase1 w 1 1 (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 (by decide) (by decide)) p4 cl4 (by rw [fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 1 1)
  obtain ⟨_, s6, r6, p6, cl6, pc6, f21, fr6⟩ := k11_run_phase1 w 1 2 (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 2 (by decide) (by decide)) p5 cl5 (by rw [fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 2 1)
  obtain ⟨_, s7, r7, p7, cl7, pc7, f02, fr7⟩ := k11_run_phase1 w 2 0 (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 (by decide) (by decide)) p6 cl6 (by rw [fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 0 2)
  obtain ⟨_, s8, r8, p8, cl8, pc8, f12, fr8⟩ := k11_run_phase1 w 2 1 (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 (by decide) (by decide)) p7 cl7 (by rw [fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 1 2)
  obtain ⟨_, s9, r9, p9, cl9, pc9, f22, fr9⟩ := k11_run_phase1 w 2 2 (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 2 (by decide) (by decide)) p8 cl8 (by rw [fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 2 2)
  have h1_00 : s9.mem.cell (flagAddr 0 0) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), f00]
  have h1_01 : s9.mem.cell (flagAddr 0 1) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), f01]
  have h1_02 : s9.mem.cell (flagAddr 0 2) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), f02]
  have h1_10 : s9.mem.cell (flagAddr 1 0) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), f10]
  have h1_11 : s9.mem.cell (flagAddr 1 1) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), f11]
  have h1_12 : s9.mem.cell (flagAddr 1 2) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), f12]
  have h1_20 : s9.mem.cell (flagAddr 2 0) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), f20]
  have h1_21 : s9.mem.cell (flagAddr 2 1) = .of .nat 1 := by
    rw [fr9 _ (flagAddr_ne_of_ne (by decide)), fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), f21]
  have h1_22 : s9.mem.cell (flagAddr 2 2) = .of .nat 1 := f22
  -- Phase 2: all 9 actors wait 1 and reset local slot to `rv`.
  obtain ⟨_, t1, q1, qp1, qcl1, qpc1, g00, gfr1⟩ := k11_run_phase2 w 0 0 (by rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_self]) p9 cl9 h1_00
  obtain ⟨_, t2, q2, qp2, qcl2, qpc2, _, gfr2⟩ := k11_run_phase2 w 0 1 (by rw [qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_self]) qp1 qcl1 (by rw [gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_01)
  obtain ⟨_, t3, q3, qp3, qcl3, qpc3, _, gfr3⟩ := k11_run_phase2 w 0 2 (by rw [qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_self]) qp2 qcl2 (by rw [gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_02)
  obtain ⟨_, t4, q4, qp4, qcl4, qpc4, _, gfr4⟩ := k11_run_phase2 w 1 0 (by rw [qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_self]) qp3 qcl3 (by rw [gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_10)
  obtain ⟨_, t5, q5, qp5, qcl5, qpc5, _, gfr5⟩ := k11_run_phase2 w 1 1 (by rw [qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_self]) qp4 qcl4 (by rw [gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_11)
  obtain ⟨_, t6, q6, qp6, qcl6, qpc6, _, gfr6⟩ := k11_run_phase2 w 1 2 (by rw [qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_self]) qp5 qcl5 (by rw [gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_12)
  obtain ⟨_, t7, q7, qp7, qcl7, qpc7, _, gfr7⟩ := k11_run_phase2 w 2 0 (by rw [qpc6, Function.update_of_ne (by decide), qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_self]) qp6 qcl6 (by rw [gfr6 _ (flagAddr_ne_of_ne (by decide)), gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_20)
  obtain ⟨_, t8, q8, qp8, qcl8, qpc8, _, gfr8⟩ := k11_run_phase2 w 2 1 (by rw [qpc7, Function.update_of_ne (by decide), qpc6, Function.update_of_ne (by decide), qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_self]) qp7 qcl7 (by rw [gfr7 _ (flagAddr_ne_of_ne (by decide)), gfr6 _ (flagAddr_ne_of_ne (by decide)), gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_21)
  obtain ⟨_, t9, q9, qp9, _, qpc9, _, gfr9⟩ := k11_run_phase2 w 2 2 (by rw [qpc8, Function.update_of_ne (by decide), qpc7, Function.update_of_ne (by decide), qpc6, Function.update_of_ne (by decide), qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_self]) qp8 qcl8 (by rw [gfr8 _ (flagAddr_ne_of_ne (by decide)), gfr7 _ (flagAddr_ne_of_ne (by decide)), gfr6 _ (flagAddr_ne_of_ne (by decide)), gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_22)
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
    (run_trans r7 (run_trans r8 (run_trans r9 (run_trans q1 (run_trans q2 (run_trans q3
      (run_trans q4 (run_trans q5 (run_trans q6 (run_trans q7 (run_trans q8 q9))))))))))))))))
  have h00final : t9.mem.cell (flagAddr 0 0) = .of .nat rv := by
    rw [gfr9 _ (flagAddr_ne_of_ne (by decide)), gfr8 _ (flagAddr_ne_of_ne (by decide)),
        gfr7 _ (flagAddr_ne_of_ne (by decide)), gfr6 _ (flagAddr_ne_of_ne (by decide)),
        gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)),
        gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), g00]
  refine ⟨_, t9, hrun, ⟨?_, by rw [qp9]; intro o ho; cases ho⟩, h00final⟩
  intro a
  rw [qpc9, qpc8, qpc7, qpc6, qpc5, qpc4, qpc3, qpc2, qpc1, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, Function.update, k11Actor]
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              by_cases h : r < 3 ∧ tx < 3
              · rcases h with ⟨hr, ht⟩
                interval_cases r <;> interval_cases tx <;> simp [Function.update, k11Actor]
              · have hne : ∀ r' t', r' < 3 → t' < 3 → Agent.thread ⟨r, [0]⟩ 0 tx ≠ k11Actor r' t' := by
                  intro r' t' hr' ht' heq; cases heq; exact h ⟨hr', ht'⟩
                simp only [
                  Function.update_of_ne (hne 2 2 (by decide) (by decide)),
                  Function.update_of_ne (hne 2 1 (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 (by decide) (by decide)),
                  Function.update_of_ne (hne 1 2 (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 (by decide) (by decide)),
                  Function.update_of_ne (hne 0 2 (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 (by decide) (by decide))]
                simp only [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody]
                rw [if_neg h]; rfl
            | succ _ => simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, Function.update, k11Actor]
          | cons _ _ => simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, Function.update, k11Actor]
      | succ _ => simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, Function.update, k11Actor]
  | _ => simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, Function.update, k11Actor]

/-- **Main K11 S4 Correctness Theorem:** The AST-derived intra-node K11 barrier launch
(`k11Launch w`, lowered directly from `References.K11AtomicCasBarrier.program`) satisfies
`ImplementsAll` against `K11FlagsZero` and `Completes` for every `CellWrites` and every
zero-flag initial state. -/
theorem k11_implementsAll_completes (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ImplementsAll (k11Launch w) init (fun f => K11FlagsZero f.mem) ∧
    Completes (k11Launch w) init := by
  have hsound : SoundLaunch (k11Launch w) := by
    rw [k11_launch_eq]
    exact protocol_sound k11Symm w _ (k11_dims _ _ _) (k11_supported _ _ _)
  have hdrf := k11_drf w init
  obtain ⟨cs, f, run, done, _⟩ := k11_complete_with_reset 0 w init hfresh
  have run' : Run (k11Launch w) ((k11Launch w).initial init) cs f := by
    rw [k11_launch_eq]; exact run
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k11_no_fault w init hfresh r⟩,
          fun _ _ r d => k11_post w init hfresh r d⟩,
         ⟨cs, f, run', done, hdrf cs f run'⟩⟩

/-! ## 4. Concrete Zero-Binder Non-Vacuity Witness -/

def k11WitnessInit : DistState where
  numRanks := 3
  context := (emptyState 3).context
  cell _ := .of .nat 0

theorem k11_witness_fresh : K11FreshFlags k11WitnessInit :=
  fun _ _ => rfl

/-- Concrete 3-rank zero-binder witness: `k11Launch` completes race-free, restores all 9 flags to 0,
and exhibits cross-rank arrival→acquire→reset happens-before between rank 0 and rank 1. -/
theorem k11_concrete_witness :
    ∃ cs f, Run (k11Launch stdCells) ((k11Launch stdCells).initial k11WitnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k11Launch stdCells) f.history ∧ K11FlagsZero f.mem ∧
      ∃ iRel iAcq iRst,
        HB (k11Launch stdCells) f.history (flagAddr 1 0) iRel iAcq ∧
        HB (k11Launch stdCells) f.history (flagAddr 1 0) iAcq iRst := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k11_implementsAll_completes stdCells k11WitnessInit k11_witness_fresh
  obtain ⟨iRel, iAcq, iRst, _, _, _, h1, h2⟩ :=
    k11_hb_arrival_before_acquire stdCells k11WitnessInit k11_witness_fresh run done 0 1 (flagAddr 1 0)
  exact ⟨cs, f, run, done, hnr, hpost cs f run done, iRel, iAcq, iRst, h1, h2⟩

/-! ## 5. Single-Change AST Negative Controls Directly on `K11AtomicCasBarrier.program` -/

/-- Mutated K11 AST with `scope="sys"` downgraded to `scope="gpu"`. -/
def k11SpecGpu : Program := Program.mutateKwString `scope "sys" "gpu" k11Spec

/-- Mutated K11 AST with `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k11SpecVolatile : Program := Program.mutateKwString `semantics "acquire" "volatile" k11Spec

/-- Unmodified K11 AST specialized with nonzero `RESET_VALUE = 2` (matching GPU negative control). -/
def k11SpecReset2 : Program := (k11SpecOf? 2).toOption.getD K11AtomicCasBarrier.program

private theorem k11SpecGpu_valid :
    k11SpecGpu.accepted = Bool.true ∧ k11SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k11SpecVolatile_valid :
    k11SpecVolatile.accepted = Bool.true ∧ k11SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k11SpecReset2_valid :
    k11SpecOf? 2 = .ok k11SpecReset2 ∧
    k11SpecReset2.accepted = Bool.true ∧ k11SpecReset2.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

private theorem k11_gpu_lower_table (r tx : Fin 3) :
    lowerProgramAgent k11SpecGpu r.val 3 [0] [tx.val, 0, 0] k11Symm (k11Actor r.val tx.val) (emptyState 3) =
      .ok (k11Code (.atomic .gpu .release) (.atomic .gpu .acquire) 0 r.val tx.val) := by
  fin_cases r <;> fin_cases tx <;>
    (rw [← k11SymCode_map];
     exact lowerProgramAgent_eq_of_checkSym k11SpecGpu_valid.1 k11SpecGpu_valid.2
       rfl (symmSound_of_symmOfNames k11SymmNames) (noMeta_sound _ _)
       ⟨rfl, rfl, rfl, trivial⟩ (by decide +kernel))

private theorem k11_gpu_body_eq :
    astBody k11SpecGpu 3 k11Symm (emptyState 3) k11Actors =
      k11ExpectedBody (.atomic .gpu .release) (.atomic .gpu .acquire) 0 := by
  funext a
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              simp only [astBody, k11Actors, k11ExpectedBody]
              by_cases h : r < 3 ∧ tx < 3
              · rw [if_pos h, if_pos h]
                have hl := k11_gpu_lower_table ⟨r, h.1⟩ ⟨tx, h.2⟩
                change (lowerProgramAgent k11SpecGpu r 3 [0] [tx, 0, 0] k11Symm (k11Actor r tx) (emptyState 3)).toOption = _
                rw [hl]; rfl
              · rw [if_neg h, if_neg h]
            | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
          | cons _ _ => simp [astBody, k11Actors, k11ExpectedBody]
      | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
  | _ => rfl

private theorem k11_volatile_lower_table (r tx : Fin 3) :
    lowerProgramAgent k11SpecVolatile r.val 3 [0] [tx.val, 0, 0] k11Symm (k11Actor r.val tx.val) (emptyState 3) =
      .ok (k11Code (.atomic .sys .release) .plain 0 r.val tx.val) := by
  fin_cases r <;> fin_cases tx <;>
    (rw [← k11SymCode_map];
     exact lowerProgramAgent_eq_of_checkSym k11SpecVolatile_valid.1 k11SpecVolatile_valid.2
       rfl (symmSound_of_symmOfNames k11SymmNames) (noMeta_sound _ _)
       ⟨rfl, rfl, rfl, trivial⟩ (by decide +kernel))

private theorem k11_volatile_body_eq :
    astBody k11SpecVolatile 3 k11Symm (emptyState 3) k11Actors =
      k11ExpectedBody (.atomic .sys .release) .plain 0 := by
  funext a
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              simp only [astBody, k11Actors, k11ExpectedBody]
              by_cases h : r < 3 ∧ tx < 3
              · rw [if_pos h, if_pos h]
                have hl := k11_volatile_lower_table ⟨r, h.1⟩ ⟨tx, h.2⟩
                change (lowerProgramAgent k11SpecVolatile r 3 [0] [tx, 0, 0] k11Symm (k11Actor r tx) (emptyState 3)).toOption = _
                rw [hl]; rfl
              · rw [if_neg h, if_neg h]
            | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
          | cons _ _ => simp [astBody, k11Actors, k11ExpectedBody]
      | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
  | _ => rfl

private theorem k11_reset2_lower_table (r tx : Fin 3) :
    lowerProgramAgent k11SpecReset2 r.val 3 [0] [tx.val, 0, 0] k11Symm (k11Actor r.val tx.val) (emptyState 3) =
      .ok (k11Code (.atomic .sys .release) (.atomic .sys .acquire) 2 r.val tx.val) := by
  fin_cases r <;> fin_cases tx <;>
    (rw [← k11SymCode_map];
     exact lowerProgramAgent_eq_of_checkSym k11SpecReset2_valid.2.1 k11SpecReset2_valid.2.2
       rfl (symmSound_of_symmOfNames k11SymmNames) (noMeta_sound _ _)
       ⟨rfl, rfl, rfl, trivial⟩ (by decide +kernel))

private theorem k11_reset2_body_eq :
    astBody k11SpecReset2 3 k11Symm (emptyState 3) k11Actors =
      k11ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) 2 := by
  funext a
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            cases pid with
            | zero =>
              simp only [astBody, k11Actors, k11ExpectedBody]
              by_cases h : r < 3 ∧ tx < 3
              · rw [if_pos h, if_pos h]
                have hl := k11_reset2_lower_table ⟨r, h.1⟩ ⟨tx, h.2⟩
                change (lowerProgramAgent k11SpecReset2 r 3 [0] [tx, 0, 0] k11Symm (k11Actor r tx) (emptyState 3)).toOption = _
                rw [hl]; rfl
              · rw [if_neg h, if_neg h]
            | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
          | cons _ _ => simp [astBody, k11Actors, k11ExpectedBody]
      | succ _ => simp [astBody, k11Actors, k11ExpectedBody]
  | _ => rfl

/-- Shared helper for K11 negative race controls: actor `(0, 1)` waits 0 and writes 1 to
`flagAddr 1 0`, then actor `(1, 0)` waits 0, writes 1 to `flagAddr 0 1`, and waits 1 on
`flagAddr 1 0`. Whenever `(sm, wm)` fails `Mode.AtomicFor` and `Mode.Pairs` across ranks 0 and 1,
the store on `flagAddr 1 0` by rank 0 races with the wait on `flagAddr 1 0` by rank 1. -/
private theorem k11_neg_flag_race (sm wm : Dist.Mode) (w : CellWrites) (init : DistState)
    (hfresh : K11FreshFlags init)
    (hnatom : ¬ Mode.AtomicFor (k11Actor 0 1) (k11Actor 1 0) sm wm)
    (hnpairs : ¬ Mode.Pairs .global (flagAddr 1 0) (k11Actor 0 1) (k11Actor 1 0) sm wm) :
    ¬ DRF (Protocol.launch (mkEnv k11Symm w) (k11ExpectedBody sm wm 0)) init := by
  intro hdrf
  let env := mkEnv k11Symm w
  let body := k11ExpectedBody sm wm 0
  let s0 := (Protocol.launch env body).initial init
  let a0 := k11Actor 0 1
  let a1 := k11Actor 1 0
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hpc0 : s0.pc a0 = some (.ready (k11Code sm wm 0 0 1)) := by
    simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, a0, k11Actor]
  obtain ⟨_, s1, r1, m1, h1, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc0 hp0 hcl0 (k11_acc_flag a0 _ _)
      (by
        have hf10 : init.cell (flagAddr 1 0) = .of .nat 0 := hfresh 1 0
        change (init.cell (flagAddr 1 0)).readAs .nat = some 0
        rw [hf10]; rfl)
  obtain ⟨_, s2, r2, m2, h2, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k11_acc_flag a0 _ _)
  have hne10 : a1 ≠ a0 := by decide
  have hpc1 : s2.pc a1 = some (.ready (k11Code sm wm 0 1 0)) := by
    rw [pc2, Function.update_of_ne hne10, pc1, Function.update_of_ne hne10]
    simp [s0, Launch.initial, Protocol.launch, body, k11ExpectedBody, a1, k11Actor]
  have hf01 : s2.mem.cell (flagAddr 0 1) = .of .nat 0 := by
    rw [m2]; dsimp only [env, mkEnv]
    rw [w.read_other _ _ _ _ (flagAddr_ne_of_ne (by decide)), m1]
    exact hfresh 0 1
  obtain ⟨_, s3, r3, m3, h3, p3, cl3, pc3⟩ :=
    run_emit_wait (env := env) (body := body) hpc1 p2 cl2 (k11_acc_flag a1 _ _) (by rw [hf01]; rfl)
  obtain ⟨_, s4, r4, m4, h4, p4, cl4, pc4⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3 (k11_acc_flag a1 _ _)
  have hf10 : s4.mem.cell (flagAddr 1 0) = .of .nat 1 := by
    rw [m4]; dsimp only [env, mkEnv]
    rw [w.read_other _ _ _ _ (flagAddr_ne_of_ne (by decide)), m3, m2]
    dsimp only [env, mkEnv]; exact w.read_same _ _ _
  obtain ⟨_, s5, r5, _, h5, _, _, _⟩ :=
    run_emit_wait (env := env) (body := body) (by rw [pc4, Function.update_self]) p4 cl4 (k11_acc_flag a1 _ _) (by rw [hf10]; rfl)
  have hrun := run_trans (run_trans (run_trans (run_trans r1 r2) r3) r4) r5
  have hhist : s5.history =
      [.segment a0 ∅ ∅, .issued a0 ⟨a0, .wait (.word (flagAddr 1 0)) .eq 0 wm, .noValue⟩,
       .segment a0 ∅ ∅, .issued a0 ⟨a0, .access .store (flagAddr 1 0) sm, .store (.of .nat 1)⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .wait (.word (flagAddr 0 1)) .eq 0 wm, .noValue⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .access .store (flagAddr 0 1) sm, .store (.of .nat 1)⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .wait (.word (flagAddr 1 0)) .eq 1 wm, .noValue⟩] := by
    rw [h5, h4, h3, h2, h1]; rfl
  apply hdrf _ _ hrun
  refine ⟨3, 9,
    .issued a0 ⟨a0, .access .store (flagAddr 1 0) sm, .store (.of .nat 1)⟩,
    .issued a1 ⟨a1, .wait (.word (flagAddr 1 0)) .eq 1 wm, .noValue⟩,
    flagAddr 1 0, .store, .load, sm, wm, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hnatom, ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s5.history, SupportedOcc x := protocol_history_supported (k11_supported sm wm 0) hrun
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i ≤ 3)
    (fun i j x y _ hx hy hprog hi => by
      rw [hhist] at hx hy
      have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
      rcases hi' with rfl | rfl | rfl | rfl <;> (
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        match j with
        | 0 | 1 | 2 | 3 => omega
        | 4 | 5 | 6 | 7 | 8 | 9 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
          simp [Occurrence.program?] at hprog
          exact absurd hprog.symm hne10
        | n + 10 => simp at hy))
    (fun i j a1' a2' q m1' m2' v1 n2 _ hi hj hpairs hile => by
      rw [hhist] at hi hj
      match j with
      | 0 | 1 | 2 | 3 => omega
      | 4 | 6 | 7 | 8 => simp at hj
      | 5 =>
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
          Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hj
        rcases hj with ⟨rfl, -, ⟨rfl, -, -, rfl⟩, -⟩
        have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
        rcases hi' with rfl | rfl | rfl | rfl <;>
          simp [flagAddr] at hi
      | 9 =>
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
          Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hj
        rcases hj with ⟨rfl, -, ⟨rfl, -, -, rfl⟩, -⟩
        have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
        rcases hi' with rfl | rfl | rfl | rfl
        · simp at hi
        · simp at hi
        · simp at hi
        · simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Occurrence.issued.injEq, Emission.mk.injEq, Event.access.injEq] at hi
          rcases hi with ⟨rfl, -, ⟨-, -, rfl⟩, -⟩
          exact absurd hpairs hnpairs
      | n + 10 => simp at hj)
    3 9 hhb (by omega)
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` directly in `K11AtomicCasBarrier.program`):**
Breaks cross-rank `DRF` (`¬ DRF`) on `symm_flag`. -/
theorem k11_neg_scope_gpu (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ¬ DRF (k11LaunchOf k11SpecGpu w) init := by
  unfold k11LaunchOf astLaunch
  rw [k11_gpu_body_eq]
  exact k11_neg_flag_race (.atomic .gpu .release) (.atomic .gpu .acquire) w init hfresh
    (by simp [Mode.AtomicFor, Scope.covers, k11Actor, Agent.rankOf])
    (by simp [Mode.Pairs, Scope.covers, k11Actor, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K11AtomicCasBarrier.program`):**
Lowers `T.wait_eq` to a W1 `.plain` poll, breaking `DRF` (`¬ DRF`). -/
theorem k11_neg_volatile_wait (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ¬ DRF (k11LaunchOf k11SpecVolatile w) init := by
  unfold k11LaunchOf astLaunch
  rw [k11_volatile_body_eq]
  exact k11_neg_flag_race (.atomic .sys .release) .plain w init hfresh
    (by simp [Mode.AtomicFor]) (by simp [Mode.Pairs])

/-- **Negative Control 3 (`RESET_VALUE = 2` on unmodified `K11AtomicCasBarrier.program`):**
Completes leaving `symm_flag[0, 0] = 2 ≠ 0`, refuting `ImplementsAll` against `K11FlagsZero`
(mirroring the GPU batch's deterministic negative control). -/
theorem k11_neg_nonzero_reset (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ¬ ImplementsAll (k11LaunchOf k11SpecReset2 w) init (fun f => K11FlagsZero f.mem) := by
  intro himp
  unfold k11LaunchOf astLaunch at himp
  rw [k11_reset2_body_eq] at himp
  obtain ⟨cs, f, run, done, hf00⟩ := k11_complete_with_reset 2 w init hfresh
  have hzero : f.mem.cell (flagAddr 0 0) = .of .nat 0 := (himp.2 cs f run done) 0 0
  rw [hf00] at hzero
  simp [MemCell.of] at hzero

#axiomsClean k11Spec_valid
#axiomsClean k11_barriers_lower
#axiomsClean k11_inactive_thread_empty
#axiomsClean k11_body_eq
#axiomsClean k11_launch_eq
#axiomsClean k11_drf
#axiomsClean k11_no_fault
#axiomsClean k11_hb_arrival_before_acquire
#axiomsClean k11_post
#axiomsClean k11_implementsAll_completes
#axiomsClean k11_witness_fresh
#axiomsClean k11_concrete_witness
#axiomsClean k11_neg_scope_gpu
#axiomsClean k11_neg_volatile_wait
#axiomsClean k11_neg_nonzero_reset

/--
info: Trust assumptions used by k11Spec_valid:
  none
-/
#guard_msgs in #print_trust_assumptions k11Spec_valid
/--
info: Trust assumptions used by k11_barriers_lower:
  none
-/
#guard_msgs in #print_trust_assumptions k11_barriers_lower
/--
info: Trust assumptions used by k11_inactive_thread_empty:
  none
-/
#guard_msgs in #print_trust_assumptions k11_inactive_thread_empty
/--
info: Trust assumptions used by k11_body_eq:
  none
-/
#guard_msgs in #print_trust_assumptions k11_body_eq
/--
info: Trust assumptions used by k11_launch_eq:
  none
-/
#guard_msgs in #print_trust_assumptions k11_launch_eq
/--
info: Trust assumptions used by k11_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k11_drf
/--
info: Trust assumptions used by k11_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions k11_no_fault
/--
info: Trust assumptions used by k11_hb_arrival_before_acquire:
  none
-/
#guard_msgs in #print_trust_assumptions k11_hb_arrival_before_acquire
/--
info: Trust assumptions used by k11_post:
  none
-/
#guard_msgs in #print_trust_assumptions k11_post
/--
info: Trust assumptions used by k11_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k11_implementsAll_completes
/--
info: Trust assumptions used by k11_witness_fresh:
  none
-/
#guard_msgs in #print_trust_assumptions k11_witness_fresh
/--
info: Trust assumptions used by k11_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k11_concrete_witness
/--
info: Trust assumptions used by k11_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k11_neg_scope_gpu
/--
info: Trust assumptions used by k11_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k11_neg_volatile_wait
/--
info: Trust assumptions used by k11_neg_nonzero_reset:
  none
-/
#guard_msgs in #print_trust_assumptions k11_neg_nonzero_reset

end VeriTile.Bench.TileScaleTutorials.T05.K11Correct
