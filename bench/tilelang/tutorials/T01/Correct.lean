import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T01.References.K1NotifyWait
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 01 (K1) — Distributed Notify-Wait Ring S4 Proof (#2587 Part 2)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) and completion (`Completes`)
for the reduced 2-rank, 2-slot, **2-epoch wrap-around** producer-consumer ring on the elaborated
`tilescale { ... }` quotation `References.K1NotifyWait.program` (a project-authored port
targeting TileScale `71e71457`; the pinned upstream TileScale tree has no such tutorial),
lowered through the bench-local AST lowerer in `Common.lean` reusing `#2595`/`#2655`'s argument,
expression, and row lowerers (not `Scale.Cursor.program`, which cannot yet resolve `put_block`,
`st`, or `wait_eq`).

## Scope disclosure
- **Project-authored port & bench-local AST lowering:** `References.K1NotifyWait.program` is a
  project-authored port of repaired T01 lowered via `Common.lean` (`T.sync_threads` emits no
  runtime instruction under A5(a) CTA abstraction while verified via `TileLangSync.blockBarrier`;
  CTA actors run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64).
- **Reduced geometry proved:** 2 ranks, 2 queue slots (`QUEUE_SIZE = 2`), 4 inputs per rank
  (`NUM_INPUTS = 4`, so every queue slot is reused across **2 full epochs**: epoch 0 for items
  `0, 1` and epoch 1 for items `2, 3`), `BLOCK_SIZE = 2`, `NUM_PRODUCER_SMS = 1`,
  `NUM_CONSUMER_SMS = 1`, `THREADS = 128`, `dtype = "float32"`, `reach := .global`.
- **CTA-level abstraction (A5(a)):** each producer CTA (`pid = 0`) and consumer CTA (`pid = 1`)
  is modeled as one CTA actor `.cta ⟨rank, [pid]⟩` executing thread-0's `T.wait_eq` / `T.st`
  around CTA-level `T.put_block`. All four `T.sync_threads()` sites are verified via
  `Statement.syncOp` + signed `TileLangSync.blockBarrier`.
- **Zero `CountingEdge`s:** cross-rank release-acquire synchronization for both epochs (and
  slot-reuse back-pressure `consumer release 2 → producer wait 2`) uses pure CUDA `ReadsFrom` +
  `SyncEdge.hb_of_readsFrom`.
- **AST negative controls directly on `K1NotifyWait.program` (one kind of change, applied to
  every matching site):**
  1. `k1_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` directly in `k1Spec`
     produces a reachable S4 **payload `DataRace`** on `queue_buf` (`¬ DRF`).
  2. `k1_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"`
     directly in `k1Spec` produces a reachable S4 **payload `DataRace`** on `queue_buf` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T01.Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T01.References

/-! ## 1. AST Specialization, Symmetric Heap, Actors, and Source-to-Launch Correspondence -/

def inAddr (r off : Nat) : Addr := ⟨.global r, bufReg `input_buf, off⟩
def outAddr (r off : Nat) : Addr := ⟨.global r, bufReg `output_buf, off⟩
def qAddr (r off : Nat) : Addr := ⟨.global r, bufReg `queue_buf, off⟩
def sigAddr (r off : Nat) : Addr := ⟨.global r, bufReg `signal_buf, off⟩

def k1SymmNames : List Name := [`queue_buf, `signal_buf]

def k1Symm : RegionName → Bool := symmOfNames k1SymmNames

private theorem in_ne_out : bufReg `input_buf ≠ bufReg `output_buf := regName_ne
private theorem in_ne_q : bufReg `input_buf ≠ bufReg `queue_buf := regName_ne
private theorem in_ne_sig : bufReg `input_buf ≠ bufReg `signal_buf := regName_ne
private theorem out_ne_q : bufReg `output_buf ≠ bufReg `queue_buf := regName_ne
private theorem out_ne_sig : bufReg `output_buf ≠ bufReg `signal_buf := regName_ne
private theorem q_ne_sig : bufReg `queue_buf ≠ bufReg `signal_buf := regName_ne

private theorem sigAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    sigAddr r1 o1 = sigAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem sigAddr_ne_of_ne {r1 o1 r2 o2 : Nat} (h : r1 ≠ r2 ∨ o1 ≠ o2) :
    sigAddr r1 o1 ≠ sigAddr r2 o2 := by
  intro heq; rw [sigAddr_eq_iff] at heq
  rcases h with h1 | h2
  · exact h1 heq.1
  · exact h2 heq.2

private theorem qAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    qAddr r1 o1 = qAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem outAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    outAddr r1 o1 = outAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

def k1Spec? : Except String Program :=
  K1NotifyWait.program.bind
    [(`NUM_INPUTS, .integer 4), (`QUEUE_SIZE, .integer 2), (`BLOCK_SIZE, .integer 2),
     (`NUM_PRODUCER_SMS, .integer 1), (`NUM_CONSUMER_SMS, .integer 1),
     (`THREADS, .integer 128)]

def k1Spec : Program := k1Spec?.toOption.getD K1NotifyWait.program

theorem k1Spec_valid :
    k1Spec? = .ok k1Spec ∧
    k1Spec.accepted = Bool.true ∧
    k1Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- All 4 `T.sync_threads()` barriers extracted from verbatim `K1NotifyWait.program` lower via
`Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
theorem k1_barriers_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarriers K1NotifyWait.program).map (fun s => lowerBlockBarrierStmt s x) =
      [expected, expected, expected, expected] := by
  have hbar : extractBarriers K1NotifyWait.program =
      [.invoke `T.sync_threads [], .invoke `T.sync_threads [],
       .invoke `T.sync_threads [], .invoke `T.sync_threads []] := rfl
  rw [hbar]
  simp only [List.map_cons, List.map_nil, syncThreads_lower_tilelangSync x hi he ht hw]

def k1Prod (r : Nat) : Agent := .cta ⟨r, [0]⟩
def k1Cons (r : Nat) : Agent := .cta ⟨r, [1]⟩

/-- Active CTA coordinate map for K1: 2 ranks × {producer CTA 0, consumer CTA 1}. -/
def k1Actors : Agent → Option (Nat × List Nat × List Nat)
  | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < 2 then some (r, [pid], [0, 0, 0]) else none
  | _ => none

def k1LaunchOf (p : Program) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch p 2 k1Symm (emptyState 2) k1Actors w

abbrev k1Launch (w : CellWrites) : Launch (List Protocol.Instr) := k1LaunchOf k1Spec w

def k1ProdSymStep (sm wm : Dist.Mode) (r i : Nat) : List SymInstr :=
  let peer := (r + 1) % 2
  let slot := i % 2
  let rep := i / 2
  [.waitEq ⟨.global peer, `signal_buf, slot⟩ (rep * 2) wm,
   .copy ⟨.global r, `input_buf, i * 2⟩ ⟨.global peer, `queue_buf, slot * 2⟩,
   .copy ⟨.global r, `input_buf, i * 2 + 1⟩ ⟨.global peer, `queue_buf, slot * 2 + 1⟩,
   .store ⟨.global peer, `signal_buf, slot⟩ sm (.of .nat (rep * 2 + 1))]

def k1ConsSymStep (sm wm : Dist.Mode) (r i : Nat) : List SymInstr :=
  let slot := i % 2
  let rep := i / 2
  [.waitEq ⟨.global r, `signal_buf, slot⟩ (rep * 2 + 1) wm,
   .copy ⟨.global r, `queue_buf, slot * 2⟩ ⟨.global r, `output_buf, i * 2⟩,
   .copy ⟨.global r, `queue_buf, slot * 2 + 1⟩ ⟨.global r, `output_buf, i * 2 + 1⟩,
   .store ⟨.global r, `signal_buf, slot⟩ sm (.of .nat (rep * 2 + 2))]

def k1ProdSymCode (sm wm : Dist.Mode) (r : Nat) : List SymInstr :=
  k1ProdSymStep sm wm r 0 ++ k1ProdSymStep sm wm r 1 ++ k1ProdSymStep sm wm r 2 ++ k1ProdSymStep sm wm r 3

def k1ConsSymCode (sm wm : Dist.Mode) (r : Nat) : List SymInstr :=
  k1ConsSymStep sm wm r 0 ++ k1ConsSymStep sm wm r 1 ++ k1ConsSymStep sm wm r 2 ++ k1ConsSymStep sm wm r 3

def k1ProdStep (sm wm : Dist.Mode) (r i : Nat) : List Protocol.Instr :=
  let peer := (r + 1) % 2
  let slot := i % 2
  let rep := i / 2
  [.emit (.wait (.word (sigAddr peer slot)) .eq (rep * 2) wm) .noValue,
   .copy (inAddr r (i * 2)) (qAddr peer (slot * 2)),
   .copy (inAddr r (i * 2 + 1)) (qAddr peer (slot * 2 + 1)),
   .emit (.access .store (sigAddr peer slot) sm) (.store (.of .nat (rep * 2 + 1)))]

def k1ConsStep (sm wm : Dist.Mode) (r i : Nat) : List Protocol.Instr :=
  let slot := i % 2
  let rep := i / 2
  [.emit (.wait (.word (sigAddr r slot)) .eq (rep * 2 + 1) wm) .noValue,
   .copy (qAddr r (slot * 2)) (outAddr r (i * 2)),
   .copy (qAddr r (slot * 2 + 1)) (outAddr r (i * 2 + 1)),
   .emit (.access .store (sigAddr r slot) sm) (.store (.of .nat (rep * 2 + 2)))]

def k1ProdCode (sm wm : Dist.Mode) (r : Nat) : List Protocol.Instr :=
  k1ProdStep sm wm r 0 ++ k1ProdStep sm wm r 1 ++ k1ProdStep sm wm r 2 ++ k1ProdStep sm wm r 3

def k1ConsCode (sm wm : Dist.Mode) (r : Nat) : List Protocol.Instr :=
  k1ConsStep sm wm r 0 ++ k1ConsStep sm wm r 1 ++ k1ConsStep sm wm r 2 ++ k1ConsStep sm wm r 3

private theorem k1ProdSymCode_map (sm wm : Dist.Mode) (r : Nat) :
    (k1ProdSymCode sm wm r).map SymInstr.toInstr = k1ProdCode sm wm r := rfl

private theorem k1ConsSymCode_map (sm wm : Dist.Mode) (r : Nat) :
    (k1ConsSymCode sm wm r).map SymInstr.toInstr = k1ConsCode sm wm r := rfl

def k1ExpectedBody (sm wm : Dist.Mode) : Agent → Option (List Protocol.Instr)
  | .cta ⟨r, [0]⟩ => if r < 2 then some (k1ProdCode sm wm r) else none
  | .cta ⟨r, [1]⟩ => if r < 2 then some (k1ConsCode sm wm r) else none
  | _ => none

private theorem k1_lower_prod_table :
    ∀ r : Fin 2,
      lowerProgramAgent k1Spec r.val 2 [0] [0, 0, 0] k1Symm (k1Prod r.val) (emptyState 2) =
        .ok (k1ProdCode (.atomic .sys .release) (.atomic .sys .acquire) r.val) := by
  intro r
  rw [← k1ProdSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k1Spec_valid.2.1 k1Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k1SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> decide +kernel)

private theorem k1_lower_cons_table :
    ∀ r : Fin 2,
      lowerProgramAgent k1Spec r.val 2 [1] [0, 0, 0] k1Symm (k1Cons r.val) (emptyState 2) =
        .ok (k1ConsCode (.atomic .sys .release) (.atomic .sys .acquire) r.val) := by
  intro r
  rw [← k1ConsSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k1Spec_valid.2.1 k1Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k1SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for K1: `astBody` lowered directly from
`K1NotifyWait.program` equals `k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)`. -/
theorem k1_body_eq :
    astBody k1Spec 2 k1Symm (emptyState 2) k1Actors =
      k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          match pid with
          | 0 =>
            simp only [astBody, k1Actors, k1ExpectedBody]
            by_cases hr : r < 2
            · simp only [hr, show (0 : Nat) < 2 by decide, and_self, ↓reduceIte]
              have hl := k1_lower_prod_table ⟨r, hr⟩
              simp only [k1Prod] at hl; rw [hl]; rfl
            · simp [hr]
          | 1 =>
            simp only [astBody, k1Actors, k1ExpectedBody]
            by_cases hr : r < 2
            · simp only [hr, show (1 : Nat) < 2 by decide, and_self, ↓reduceIte]
              have hl := k1_lower_cons_table ⟨r, hr⟩
              simp only [k1Cons] at hl; rw [hl]; rfl
            · simp [hr]
          | n + 2 =>
            simp [astBody, k1Actors, k1ExpectedBody]
        | cons _ _ => simp [astBody, k1Actors, k1ExpectedBody]
  | _ => rfl

theorem k1_launch_eq (w : CellWrites) :
    k1Launch w = Protocol.launch (mkEnv k1Symm w)
      (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)) := by
  unfold k1Launch k1LaunchOf astLaunch
  rw [k1_body_eq]

/-! ## 2. Specification, Supportedness, and Multi-Epoch Slot Synchronization Chain -/

/-- Host precondition for K1: every `signal_buf[r, slot]` starts at `0`. -/
def K1FreshSignals (s : DistState) : Prop :=
  ∀ r slot : Fin 2, s.cell (sigAddr r.val slot.val) = .of .nat 0

/-- K1 postcondition across both ranks, all 4 items (2 full epochs), and both lanes:
rank `(r + 1) % 2`'s `output_buf[i, k]` equals rank `r`'s initial `input_buf[i, k]`. -/
def K1Result (init s : DistState) : Prop :=
  ∀ r : Fin 2, ∀ i : Fin 4, ∀ k : Fin 2,
    s.cell (outAddr ((r.val + 1) % 2) (i.val * 2 + k.val)) =
      init.cell (inAddr r.val (i.val * 2 + k.val))

/-- All `signal_buf` slots advance to final epoch value `4` (`2 * (NUM_INPUTS / QUEUE_SIZE)`). -/
def K1FinalSignals (s : DistState) : Prop :=
  ∀ r slot : Fin 2, s.cell (sigAddr r.val slot.val) = .of .nat 4

private theorem k1_acc_in (r off : Nat) : AccessibleAt k1Symm (k1Prod r) (inAddr r off) :=
  ⟨trivial, Or.inl rfl⟩

private theorem k1_acc_out (r off : Nat) : AccessibleAt k1Symm (k1Cons r) (outAddr r off) :=
  ⟨trivial, Or.inl rfl⟩

private theorem k1_acc_q (a : Agent) (r off : Nat) : AccessibleAt k1Symm a (qAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by decide))⟩

private theorem k1_acc_sig (a : Agent) (r off : Nat) : AccessibleAt k1Symm a (sigAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by decide))⟩

private theorem k1_supported (sm wm : Dist.Mode) :
    ∀ a code, k1ExpectedBody sm wm a = some code → SupportedCode k1Symm a code := by
  intro a code hb
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k1ExpectedBody] at hb
      | cons pid rest =>
        cases rest with
        | nil =>
          match pid with
          | 0 =>
            simp only [k1ExpectedBody] at hb; split at hb
            · cases hb; intro ins hm
              simp only [k1ProdCode, k1ProdStep, List.append_assoc, List.cons_append,
                List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals first
                | exact k1_acc_sig _ _ _
                | exact ⟨k1_acc_in r _, k1_acc_q _ _ _⟩
            · cases hb
          | 1 =>
            simp only [k1ExpectedBody] at hb; split at hb
            · cases hb; intro ins hm
              simp only [k1ConsCode, k1ConsStep, List.append_assoc, List.cons_append,
                List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals first
                | exact k1_acc_sig _ _ _
                | exact ⟨k1_acc_q _ _ _, k1_acc_out r _⟩
            · cases hb
          | _ + 2 => simp [k1ExpectedBody] at hb
        | cons _ _ => simp [k1ExpectedBody] at hb
  | _ => simp [k1ExpectedBody] at hb

private theorem k1_dims (sm wm : Dist.Mode) :
    ∀ a c, (k1ExpectedBody sm wm a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hs hcta
  cases a with
  | cta c' =>
    cases hcta; cases c with | mk r pids =>
      cases pids with
      | nil => simp [k1ExpectedBody] at hs
      | cons pid rest =>
        cases rest with | nil => rfl | cons _ _ => simp [k1ExpectedBody] at hs
  | _ => simp [k1ExpectedBody] at hs

/-- Script positions in producer/consumer traces (`6` events per iteration:
`0`: wait, `1`: load lane 0, `2`: store lane 0, `3`: load lane 1, `4`: store lane 1, `5`: signal release). -/
private theorem k1_prod_trace_len (sm wm : Dist.Mode) (r : Nat) :
    (scriptTrace (k1Prod r) (k1ProdCode sm wm r)).length = 24 := rfl

private theorem k1_cons_trace_len (sm wm : Dist.Mode) (r : Nat) :
    (scriptTrace (k1Cons r) (k1ConsCode sm wm r)).length = 24 := rfl

private theorem k1_prod_trace_at (sm wm : Dist.Mode) (r : Nat) (i : Fin 4) :
    let a := k1Prod r
    let tr := scriptTrace a (k1ProdCode sm wm r)
    let peer := (r + 1) % 2
    let slot := i.val % 2
    let rep := i.val / 2
    tr[6 * i.val]? = some (a, .wait (.word (sigAddr peer slot)) .eq (rep * 2) wm) ∧
    tr[6 * i.val + 1]? = some (a, .access .load (inAddr r (i.val * 2)) .plain) ∧
    tr[6 * i.val + 2]? = some (a, .access .store (qAddr peer (slot * 2)) .plain) ∧
    tr[6 * i.val + 3]? = some (a, .access .load (inAddr r (i.val * 2 + 1)) .plain) ∧
    tr[6 * i.val + 4]? = some (a, .access .store (qAddr peer (slot * 2 + 1)) .plain) ∧
    tr[6 * i.val + 5]? = some (a, .access .store (sigAddr peer slot) sm) := by
  fin_cases i <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem k1_cons_trace_at (sm wm : Dist.Mode) (r : Nat) (i : Fin 4) :
    let a := k1Cons r
    let tr := scriptTrace a (k1ConsCode sm wm r)
    let slot := i.val % 2
    let rep := i.val / 2
    tr[6 * i.val]? = some (a, .wait (.word (sigAddr r slot)) .eq (rep * 2 + 1) wm) ∧
    tr[6 * i.val + 1]? = some (a, .access .load (qAddr r (slot * 2)) .plain) ∧
    tr[6 * i.val + 2]? = some (a, .access .store (outAddr r (i.val * 2)) .plain) ∧
    tr[6 * i.val + 3]? = some (a, .access .load (qAddr r (slot * 2 + 1)) .plain) ∧
    tr[6 * i.val + 4]? = some (a, .access .store (outAddr r (i.val * 2 + 1)) .plain) ∧
    tr[6 * i.val + 5]? = some (a, .access .store (sigAddr r slot) sm) := by
  fin_cases i <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Exact characterization of EVERY access in `k1ExpectedBody`. -/
private theorem k1_access_char {sm wm : Dist.Mode} {a : Agent} {e : Event}
    {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k1ExpectedBody sm wm a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    (∃ r : Fin 2, a = k1Prod r.val ∧
      let peer := (r.val + 1) % 2
      ((k = .load ∧ m = .plain ∧ ∃ off < 8, p = inAddr r.val off) ∨
       (k = .store ∧ m = .plain ∧ ∃ slot < 2, ∃ lane < 2, p = qAddr peer (slot * 2 + lane)) ∨
       (k = .load ∧ m = wm ∧ ∃ slot < 2, p = sigAddr peer slot) ∨
       (k = .store ∧ m = sm ∧ ∃ slot < 2, p = sigAddr peer slot))) ∨
    (∃ r : Fin 2, a = k1Cons r.val ∧
      ((k = .load ∧ m = .plain ∧ ∃ slot < 2, ∃ lane < 2, p = qAddr r.val (slot * 2 + lane)) ∨
       (k = .store ∧ m = .plain ∧ ∃ off < 8, p = outAddr r.val off) ∨
       (k = .load ∧ m = wm ∧ ∃ slot < 2, p = sigAddr r.val slot) ∨
       (k = .store ∧ m = sm ∧ ∃ slot < 2, p = sigAddr r.val slot))) := by
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k1ExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          match pid with
          | 0 =>
            by_cases hr : r < 2
            · simp only [k1ExpectedBody, hr, ↓reduceIte, Option.getD_some] at hmem
              simp only [k1ProdCode, k1ProdStep, scriptTrace, List.append_assoc, List.cons_append,
                List.nil_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hmem
              left; refine ⟨⟨r, hr⟩, rfl, ?_⟩
              rcases hmem with
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
                 rcases hacc with ⟨rfl, rfl, rfl⟩)
              all_goals first
                | exact Or.inl ⟨rfl, rfl, _, by omega, rfl⟩
                | exact Or.inr (Or.inl ⟨rfl, rfl, 0, by decide, 0, by decide, rfl⟩)
                | exact Or.inr (Or.inl ⟨rfl, rfl, 0, by decide, 1, by decide, rfl⟩)
                | exact Or.inr (Or.inl ⟨rfl, rfl, 1, by decide, 0, by decide, rfl⟩)
                | exact Or.inr (Or.inl ⟨rfl, rfl, 1, by decide, 1, by decide, rfl⟩)
                | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, 0, by decide, rfl⟩))
                | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, 1, by decide, rfl⟩))
                | exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, 0, by decide, rfl⟩))
                | exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, 1, by decide, rfl⟩))
            · simp [k1ExpectedBody, hr, scriptTrace] at hmem
          | 1 =>
            by_cases hr : r < 2
            · simp only [k1ExpectedBody, hr, ↓reduceIte, Option.getD_some] at hmem
              simp only [k1ConsCode, k1ConsStep, scriptTrace, List.append_assoc, List.cons_append,
                List.nil_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hmem
              right; refine ⟨⟨r, hr⟩, rfl, ?_⟩
              rcases hmem with
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
                ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
                 rcases hacc with ⟨rfl, rfl, rfl⟩)
              all_goals first
                | exact Or.inl ⟨rfl, rfl, 0, by decide, 0, by decide, rfl⟩
                | exact Or.inl ⟨rfl, rfl, 0, by decide, 1, by decide, rfl⟩
                | exact Or.inl ⟨rfl, rfl, 1, by decide, 0, by decide, rfl⟩
                | exact Or.inl ⟨rfl, rfl, 1, by decide, 1, by decide, rfl⟩
                | exact Or.inr (Or.inl ⟨rfl, rfl, _, by omega, rfl⟩)
                | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, 0, by decide, rfl⟩))
                | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, 1, by decide, rfl⟩))
                | exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, 0, by decide, rfl⟩))
                | exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, 1, by decide, rfl⟩))
            · simp [k1ExpectedBody, hr, scriptTrace] at hmem
          | _ + 2 => simp [k1ExpectedBody, scriptTrace] at hmem
        | cons _ _ => simp [k1ExpectedBody, scriptTrace] at hmem
  | _ => simp [k1ExpectedBody, scriptTrace] at hmem

/-- Every store to `signal_buf` in K1 is `.of .nat n` matching the exact producer (`1`/`3`) or
consumer (`2`/`4`) parity: producer writes odd (`1` or `3`), consumer writes even (`2` or `4`). -/
private theorem k1_signal_store_parity {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f) :
    ∀ x ∈ f.history, ∀ a dst slot m v,
      x = .issued a ⟨a, .access .store (sigAddr dst slot) m, .store v⟩ →
      m = .atomic .sys .release ∧
      ((a = k1Prod ((dst + 1) % 2) ∧ (v = .of .nat 1 ∨ v = .of .nat 3)) ∨
       (a = k1Cons dst ∧ (v = .of .nat 2 ∨ v = .of .nat 4))) := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hP := protocol_store_val_pred
    (fun a q m v => ∀ dst slot, q = sigAddr dst slot →
      m = .atomic .sys .release ∧
      ((a = k1Prod ((dst + 1) % 2) ∧ (v = .of .nat 1 ∨ v = .of .nat 3)) ∨
       (a = k1Cons dst ∧ (v = .of .nat 2 ∨ v = .of .nat 4))))
    hsup
    (fun b code hb q m v hm dst slot hq => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k1ExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              match pb with
              | 0 =>
                by_cases hrbLt : rb < 2
                · simp only [k1ExpectedBody, hrbLt, ↓reduceIte, Option.some.injEq] at hb; subst hb
                  simp only [k1ProdCode, k1ProdStep, List.append_assoc, List.cons_append,
                    List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h | h | h | h | h | h | h |
                    h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with he hv; injection he with _ hqp hm'; injection hv with hv'
                       subst hm'; subst hv'; rw [hq, sigAddr_eq_iff] at hqp
                       rcases hqp with ⟨hdst, -⟩
                       have hrb : rb = (dst + 1) % 2 := (by
                         have hlt := hrbLt
                         rw [hdst]
                         rcases Nat.lt_succ_iff_lt_or_eq.mp hlt with h0 | rfl
                         · have h0' : rb = 0 := Nat.lt_one_iff.mp h0; subst h0'; rfl
                         · rfl)
                       exact ⟨rfl, Or.inl ⟨by simp [k1Prod, hrb], by first | exact Or.inl rfl | exact Or.inr rfl⟩⟩)
                · simp [k1ExpectedBody, hrbLt] at hb
              | 1 =>
                simp only [k1ExpectedBody] at hb; split at hb
                · cases hb
                  simp only [k1ConsCode, k1ConsStep, List.append_assoc, List.cons_append,
                    List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h | h | h | h | h | h | h |
                    h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with he hv; injection he with _ hqp hm'; injection hv with hv'
                       subst hm'; subst hv'; rw [hq, sigAddr_eq_iff] at hqp
                       rcases hqp with ⟨hdst, -⟩; subst hdst
                       exact ⟨rfl, Or.inr ⟨rfl, by first | exact Or.inl rfl | exact Or.inr rfl⟩⟩)
                · cases hb
              | _ + 2 => simp [k1ExpectedBody] at hb
            | cons _ _ => simp [k1ExpectedBody] at hb
      | _ => simp [k1ExpectedBody] at hb)
    (fun b code hb src dst' hm _ dst slot hq => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k1ExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              match pb with
              | 0 =>
                simp only [k1ExpectedBody] at hb; split at hb
                · cases hb
                  simp only [k1ProdCode, k1ProdStep, List.append_assoc, List.cons_append,
                    List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h | h | h | h | h | h | h |
                    h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with _ hd; subst hd; exact absurd (congrArg Addr.region hq) q_ne_sig)
                · cases hb
              | 1 =>
                simp only [k1ExpectedBody] at hb; split at hb
                · cases hb
                  simp only [k1ConsCode, k1ConsStep, List.append_assoc, List.cons_append,
                    List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h | h | h | h | h | h | h |
                    h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with _ hd; subst hd; exact absurd (congrArg Addr.region hq) out_ne_sig)
                · cases hb
              | _ + 2 => simp [k1ExpectedBody] at hb
            | cons _ _ => simp [k1ExpectedBody] at hb
      | _ => simp [k1ExpectedBody] at hb)
    run
  intro x hx a dst slot m v hEq
  exact hP x hx a (sigAddr dst slot) m v hEq dst slot rfl

/-- Exact value written by a producer/consumer signal store at script position `6 * i + 5`.
Wait: we prove a clean lemma linking the producer's/consumer's unique write of value `1`/`2`/`3`/`4`
to `sigAddr dst slot` directly to script position `6 * i + 5`! -/
private theorem k1_sig_pos_value {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot : Fin 2} {i : Nat} {a : Agent} {m : Dist.Mode} {v : MemCell}
    (hi : f.history[i]? = some (.issued a ⟨a, .access .store (sigAddr dst.val slot.val) m, .store v⟩)) :
    let src := (dst.val + 1) % 2
    (a = k1Prod src ∧
      (∃ pos, (pos = 6 * slot.val + 5 ∨ pos = 6 * (slot.val + 2) + 5) ∧
        (actorIssued a f.history)[pos]? = some (i, .access .store (sigAddr dst.val slot.val) m, .store v))) ∨
    (a = k1Cons dst.val ∧
      (∃ pos, (pos = 6 * slot.val + 5 ∨ pos = 6 * (slot.val + 2) + 5) ∧
        (actorIssued a f.history)[pos]? = some (i, .access .store (sigAddr dst.val slot.val) m, .store v))) := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨hm, hpar⟩ := k1_signal_store_parity run _ (List.mem_of_getElem? hi) a dst.val slot.val m v rfl
  subst hm
  obtain ⟨pos, _, hget, hscr⟩ := issued_has_script_pos hsup run hi
  rcases hpar with ⟨rfl, _⟩ | ⟨rfl, _⟩
  · left; refine ⟨rfl, pos, ?_, hget⟩
    have hsrc : (dst.val + 1) % 2 < 2 := by omega
    simp only [k1Prod, k1ExpectedBody, hsrc, ↓reduceIte, Option.getD_some, k1ProdCode,
      k1ProdStep, scriptTrace, List.append_assoc, List.cons_append, List.nil_append] at hscr
    have hmod : ((dst.val + 1) % 2 + 1) % 2 = dst.val := by omega
    rw [hmod] at hscr
    match pos with
    | 0 | 1 | 2 | 3 | 4 | 6 | 7 | 8 | 9 | 10 | 12 | 13 | 14 | 15 | 16 | 18 | 19 | 20 | 21 | 22 =>
      simp [inAddr, qAddr, sigAddr, in_ne_sig, q_ne_sig, in_ne_sig.symm, q_ne_sig.symm] at hscr
    | 5 => simp [sigAddr] at hscr; left; omega
    | 11 => simp [sigAddr] at hscr; left; omega
    | 17 => simp [sigAddr] at hscr; right; omega
    | 23 => simp [sigAddr] at hscr; right; omega
    | n + 24 => simp at hscr
  · right; refine ⟨rfl, pos, ?_, hget⟩
    simp only [k1Cons, k1ExpectedBody, dst.isLt, ↓reduceIte, Option.getD_some, k1ConsCode,
      k1ConsStep, scriptTrace, List.append_assoc, List.cons_append, List.nil_append] at hscr
    match pos with
    | 0 | 1 | 2 | 3 | 4 | 6 | 7 | 8 | 9 | 10 | 12 | 13 | 14 | 15 | 16 | 18 | 19 | 20 | 21 | 22 =>
      simp [outAddr, qAddr, sigAddr, out_ne_sig, q_ne_sig, out_ne_sig.symm, q_ne_sig.symm] at hscr
    | 5 => simp [sigAddr] at hscr; left; omega
    | 11 => simp [sigAddr] at hscr; left; omega
    | 17 => simp [sigAddr] at hscr; right; omega
    | 23 => simp [sigAddr] at hscr; right; omega
    | n + 24 => simp at hscr

/-- Every write to `sigAddr dst slot` with `.readAs .nat = some target` (`target ∈ {1, 2, 3, 4}`)
belongs to the exact unique producer or consumer script position for that epoch! -/
private theorem k1_sig_write_unique {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot : Fin 2} {i : Nat} {a : Agent} {m : Dist.Mode} {v : MemCell} {target : Nat}
    (hi : f.history[i]? = some (.issued a ⟨a, .access .store (sigAddr dst.val slot.val) m, .store v⟩))
    (hv : v.readAs .nat = some target) :
    let src := (dst.val + 1) % 2
    m = .atomic .sys .release ∧
    ((target = 1 ∧ a = k1Prod src ∧ (actorIssued a f.history)[6 * slot.val + 5]? =
        some (i, .access .store (sigAddr dst.val slot.val) m, .store v)) ∨
     (target = 2 ∧ a = k1Cons dst.val ∧ (actorIssued a f.history)[6 * slot.val + 5]? =
        some (i, .access .store (sigAddr dst.val slot.val) m, .store v)) ∨
     (target = 3 ∧ a = k1Prod src ∧ (actorIssued a f.history)[6 * (slot.val + 2) + 5]? =
        some (i, .access .store (sigAddr dst.val slot.val) m, .store v)) ∨
     (target = 4 ∧ a = k1Cons dst.val ∧ (actorIssued a f.history)[6 * (slot.val + 2) + 5]? =
        some (i, .access .store (sigAddr dst.val slot.val) m, .store v))) := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨hm, _⟩ := k1_signal_store_parity run _ (List.mem_of_getElem? hi) a dst.val slot.val m v rfl
  subst hm
  refine ⟨rfl, ?_⟩
  rcases k1_sig_pos_value run hi with ⟨rfl, pos, hpos, hget⟩ | ⟨rfl, pos, hpos, hget⟩
  · have hsrc : (dst.val + 1) % 2 < 2 := by omega
    have hbd : (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Prod ((dst.val + 1) % 2))).getD [] =
        k1ProdCode (.atomic .sys .release) (.atomic .sys .acquire) ((dst.val + 1) % 2) := by
      simp [k1Prod, k1ExpectedBody, hsrc]
    rcases hpos with rfl | rfl
    · have hval : AccessValue.store v = .store (.of .nat 1) := by
        apply actorIssued_emit_data_at_pos hsup run hget
        rw [hbd]; fin_cases slot <;> rfl
      injection hval with hv'; subst hv'; simp [MemCell.readAs, MemCell.of] at hv; subst hv
      exact Or.inl ⟨rfl, rfl, hget⟩
    · have hval : AccessValue.store v = .store (.of .nat 3) := by
        apply actorIssued_emit_data_at_pos hsup run hget
        rw [hbd]; fin_cases slot <;> rfl
      injection hval with hv'; subst hv'; simp [MemCell.readAs, MemCell.of] at hv; subst hv
      exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, hget⟩))
  · have hbd : (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Cons dst.val)).getD [] =
        k1ConsCode (.atomic .sys .release) (.atomic .sys .acquire) dst.val := by
      simp [k1Cons, k1ExpectedBody, dst.isLt]
    rcases hpos with rfl | rfl
    · have hval : AccessValue.store v = .store (.of .nat 2) := by
        apply actorIssued_emit_data_at_pos hsup run hget
        rw [hbd]; fin_cases slot <;> rfl
      injection hval with hv'; subst hv'; simp [MemCell.readAs, MemCell.of] at hv; subst hv
      exact Or.inr (Or.inl ⟨rfl, rfl, hget⟩)
    · have hval : AccessValue.store v = .store (.of .nat 4) := by
        apply actorIssued_emit_data_at_pos hsup run hget
        rw [hbd]; fin_cases slot <;> rfl
      injection hval with hv'; subst hv'; simp [MemCell.readAs, MemCell.of] at hv; subst hv
      exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, hget⟩))

/-- The three cross-rank release-acquire handshakes per slot `s ∈ {0, 1}` on rank `dst`
(`src = (dst + 1) % 2`):
1. Epoch-0 consumer wait (`== 1`) is ordered strictly after (`<` and `HB`) Epoch-0 producer release (`= 1`).
2. Epoch-1 producer wait (`== 2`) is ordered strictly after (`<` and `HB`) Epoch-0 consumer release (`= 2`).
3. Epoch-1 consumer wait (`== 3`) is ordered strictly after (`<` and `HB`) Epoch-1 producer release (`= 3`). -/
private theorem k1_wait_epoch0_cons {w : CellWrites} {init : DistState} (hfresh : K1FreshSignals init)
    {cs f} (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot : Fin 2} {j : Nat} {p : Addr}
    (hj : f.history[j]? = some (.issued (k1Cons dst.val)
      ⟨k1Cons dst.val, .wait (.word (sigAddr dst.val slot.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩)) :
    let src := (dst.val + 1) % 2
    ∃ iRel dRel,
      (actorIssued (k1Prod src) f.history)[6 * slot.val + 5]? =
        some (iRel, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dRel) ∧
      iRel < j ∧
      HB (Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
        f.history p iRel j := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hneInit : (init.cell (sigAddr dst.val slot.val)).readAs .nat ≠ some 1 := by
    rw [hfresh dst slot]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hlt, hRel, hvRel, hclean⟩ := last_write_before_wait hsup run hj hneInit
  obtain ⟨rfl, hcases⟩ := k1_sig_write_unique run hRel hvRel
  rcases hcases with ⟨-, rfl, hget⟩ | ⟨h2, _⟩ | ⟨h3, _⟩ | ⟨h4, _⟩
  · refine ⟨iRel, .store vRel, hget, hlt, ?_⟩
    exact hb_of_sys_rel_acq hlt hRel hj (fun idx x h1 h2 hidx kind mode hacc => by
      cases hw : kind.writes
      · rfl
      · exact False.elim (hclean idx x h1 h2 hidx ⟨kind, mode, hacc, hw⟩))
  · omega
  · omega
  · omega

private theorem k1_wait_epoch1_prod {w : CellWrites} {init : DistState} (hfresh : K1FreshSignals init)
    {cs f} (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot : Fin 2} {j : Nat} {p : Addr}
    (hj : f.history[j]? = some (.issued (k1Prod ((dst.val + 1) % 2))
      ⟨k1Prod ((dst.val + 1) % 2), .wait (.word (sigAddr dst.val slot.val)) .eq 2 (.atomic .sys .acquire), .noValue⟩)) :
    ∃ iRel dRel,
      (actorIssued (k1Cons dst.val) f.history)[6 * slot.val + 5]? =
        some (iRel, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dRel) ∧
      iRel < j ∧
      HB (Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
        f.history p iRel j := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hneInit : (init.cell (sigAddr dst.val slot.val)).readAs .nat ≠ some 2 := by
    rw [hfresh dst slot]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hlt, hRel, hvRel, hclean⟩ := last_write_before_wait hsup run hj hneInit
  obtain ⟨rfl, hcases⟩ := k1_sig_write_unique run hRel hvRel
  rcases hcases with ⟨h1, _⟩ | ⟨-, rfl, hget⟩ | ⟨h3, _⟩ | ⟨h4, _⟩
  · omega
  · refine ⟨iRel, .store vRel, hget, hlt, ?_⟩
    exact hb_of_sys_rel_acq hlt hRel hj (fun idx x h1 h2 hidx kind mode hacc => by
      cases hw : kind.writes
      · rfl
      · exact False.elim (hclean idx x h1 h2 hidx ⟨kind, mode, hacc, hw⟩))
  · omega
  · omega

private theorem k1_wait_epoch1_cons {w : CellWrites} {init : DistState} (hfresh : K1FreshSignals init)
    {cs f} (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot : Fin 2} {j : Nat} {p : Addr}
    (hj : f.history[j]? = some (.issued (k1Cons dst.val)
      ⟨k1Cons dst.val, .wait (.word (sigAddr dst.val slot.val)) .eq 3 (.atomic .sys .acquire), .noValue⟩)) :
    let src := (dst.val + 1) % 2
    ∃ iRel dRel,
      (actorIssued (k1Prod src) f.history)[6 * (slot.val + 2) + 5]? =
        some (iRel, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dRel) ∧
      iRel < j ∧
      HB (Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
        f.history p iRel j := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hneInit : (init.cell (sigAddr dst.val slot.val)).readAs .nat ≠ some 3 := by
    rw [hfresh dst slot]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hlt, hRel, hvRel, hclean⟩ := last_write_before_wait hsup run hj hneInit
  obtain ⟨rfl, hcases⟩ := k1_sig_write_unique run hRel hvRel
  rcases hcases with ⟨h1, _⟩ | ⟨h2, _⟩ | ⟨-, rfl, hget⟩ | ⟨h4, _⟩
  · omega
  · omega
  · refine ⟨iRel, .store vRel, hget, hlt, ?_⟩
    exact hb_of_sys_rel_acq hlt hRel hj (fun idx x h1 h2 hidx kind mode hacc => by
      cases hw : kind.writes
      · rfl
      · exact False.elim (hclean idx x h1 h2 hidx ⟨kind, mode, hacc, hw⟩))
  · omega

/-- Helper: given any issued event of `a` at script position `pos2`, and any earlier position
`pos1 < pos2`, the earlier event was issued strictly earlier (`i1 < i2`) and happens-before `i2`! -/
private theorem k1_po_earlier {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {a : Agent} {pos1 pos2 i2 : Nat} {e1 e2 : Event} {d2 : AccessValue} {p : Addr}
    (hpos : pos1 < pos2)
    (hget2 : (actorIssued a f.history)[pos2]? = some (i2, e2, d2))
    (hscr1 : (scriptTrace a ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))[pos1]? = some (a, e1)) :
    ∃ i1 d1,
      (actorIssued a f.history)[pos1]? = some (i1, e1, d1) ∧
      f.history[i1]? = some (.issued a ⟨a, e1, d1⟩) ∧
      i1 < i2 ∧
      HB (Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
        f.history p i1 i2 := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hlen2 : pos2 < (actorIssued a f.history).length := (List.getElem?_eq_some_iff.mp hget2).1
  obtain ⟨i1, d1, hget1, hi1⟩ := actorIssued_at_pos hsup run (by omega) hscr1
  have hi2 : f.history[i2]? = some (.issued a ⟨a, e2, d2⟩) :=
    ((actorIssued_spec hsup run a).2.2 i2 e2 d2).mp (List.mem_of_getElem? hget2)
  have hlt : i1 < i2 := pairwise_lt_of_getElem? (actorIssued_spec hsup run a).2.1 hpos hget1 hget2
  exact ⟨i1, d1, hget1, hi1, hlt, hb_of_po hlt hi1 hi2⟩

/-- Helper: characterize the exact script positions where producer `src` stores to `qAddr dst (slot*2+lane)`
(`pos = 6*slot + (2*lane+2)` for epoch 0, or `pos = 6*(slot+2) + (2*lane+2)` for epoch 1). -/
private theorem k1_prod_qstore_pos {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot lane : Fin 2} {i : Nat} {d : AccessValue}
    (hi : f.history[i]? = some (.issued (k1Prod ((dst.val + 1) % 2))
      ⟨k1Prod ((dst.val + 1) % 2), .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain, d⟩)) :
    let a := k1Prod ((dst.val + 1) % 2)
    (actorIssued a f.history)[6 * slot.val + 2 * lane.val + 2]? =
        some (i, .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain, d) ∨
    (actorIssued a f.history)[6 * (slot.val + 2) + 2 * lane.val + 2]? =
        some (i, .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain, d) := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨pos, _, hget, hscr⟩ := issued_has_script_pos hsup run hi
  have hsrc : (dst.val + 1) % 2 < 2 := by omega
  simp only [k1Prod, k1ExpectedBody, hsrc, ↓reduceIte, Option.getD_some, k1ProdCode,
    k1ProdStep, scriptTrace, List.append_assoc, List.cons_append, List.nil_append] at hscr
  have hmod : ((dst.val + 1) % 2 + 1) % 2 = dst.val := by omega
  rw [hmod] at hscr
  have := slot.isLt; have := lane.isLt
  match pos with
  | 0 | 1 | 3 | 5 | 6 | 7 | 9 | 11 | 12 | 13 | 15 | 17 | 18 | 19 | 21 | 23 =>
    simp [inAddr, qAddr, sigAddr, in_ne_q, q_ne_sig, in_ne_q.symm, q_ne_sig.symm] at hscr
  | 2 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 2 = 2 := (by omega); rwa [this]
  | 4 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 2 = 4 := (by omega); rwa [this]
  | 8 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 2 = 8 := (by omega); rwa [this]
  | 10 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 2 = 10 := (by omega); rwa [this]
  | 14 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 2 = 14 := (by omega); rwa [this]
  | 16 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 2 = 16 := (by omega); rwa [this]
  | 20 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 2 = 20 := (by omega); rwa [this]
  | 22 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 2 = 22 := (by omega); rwa [this]
  | n + 24 => simp at hscr

/-- Helper: characterize the exact script positions where consumer `dst` loads from `qAddr dst (slot*2+lane)`
(`pos = 6*slot + (2*lane+1)` for epoch 0, or `pos = 6*(slot+2) + (2*lane+1)` for epoch 1). -/
private theorem k1_cons_qload_pos {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot lane : Fin 2} {i : Nat} {d : AccessValue}
    (hi : f.history[i]? = some (.issued (k1Cons dst.val)
      ⟨k1Cons dst.val, .access .load (qAddr dst.val (slot.val * 2 + lane.val)) .plain, d⟩)) :
    let a := k1Cons dst.val
    (actorIssued a f.history)[6 * slot.val + 2 * lane.val + 1]? =
        some (i, .access .load (qAddr dst.val (slot.val * 2 + lane.val)) .plain, d) ∨
    (actorIssued a f.history)[6 * (slot.val + 2) + 2 * lane.val + 1]? =
        some (i, .access .load (qAddr dst.val (slot.val * 2 + lane.val)) .plain, d) := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨pos, _, hget, hscr⟩ := issued_has_script_pos hsup run hi
  simp only [k1Cons, k1ExpectedBody, dst.isLt, ↓reduceIte, Option.getD_some, k1ConsCode,
    k1ConsStep, scriptTrace, List.append_assoc, List.cons_append, List.nil_append] at hscr
  have := slot.isLt; have := lane.isLt
  match pos with
  | 0 | 2 | 4 | 5 | 6 | 8 | 10 | 11 | 12 | 14 | 16 | 17 | 18 | 20 | 22 | 23 =>
    simp [outAddr, qAddr, sigAddr, out_ne_q, q_ne_sig, out_ne_q.symm, q_ne_sig.symm] at hscr
  | 1 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 1 = 1 := (by omega); rwa [this]
  | 3 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 1 = 3 := (by omega); rwa [this]
  | 7 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 1 = 7 := (by omega); rwa [this]
  | 9 => simp [qAddr] at hscr; left; have : 6 * slot.val + 2 * lane.val + 1 = 9 := (by omega); rwa [this]
  | 13 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 1 = 13 := (by omega); rwa [this]
  | 15 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 1 = 15 := (by omega); rwa [this]
  | 19 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 1 = 19 := (by omega); rwa [this]
  | 21 => simp [qAddr] at hscr; right; have : 6 * (slot.val + 2) + 2 * lane.val + 1 = 21 := (by omega); rwa [this]
  | n + 24 => simp at hscr

/-- Helper: HB between any producer queue store and any consumer queue load on the same cell
`qAddr dst (slot*2+lane)` across both wrap-around epochs! -/
private theorem k1_queue_hb_ordered {w : CellWrites} {init : DistState} (hfresh : K1FreshSignals init)
    {cs f} (run : Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {dst slot lane : Fin 2} {iP iC : Nat} {dP dC : AccessValue}
    (hP : f.history[iP]? = some (.issued (k1Prod ((dst.val + 1) % 2))
      ⟨k1Prod ((dst.val + 1) % 2), .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain, dP⟩))
    (hC : f.history[iC]? = some (.issued (k1Cons dst.val)
      ⟨k1Cons dst.val, .access .load (qAddr dst.val (slot.val * 2 + lane.val)) .plain, dC⟩)) :
    let L := Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))
    let q := qAddr dst.val (slot.val * 2 + lane.val)
    (iP < iC ∧ HB L f.history q iP iC) ∨ (iC < iP ∧ HB L f.history q iC iP) := by
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  let L := Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))
  let q := qAddr dst.val (slot.val * 2 + lane.val)
  let src := (dst.val + 1) % 2
  have hsrc : src < 2 := by omega
  have hmod : (src + 1) % 2 = dst.val := by omega
  have hbdP : (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Prod src)).getD [] =
      k1ProdCode (.atomic .sys .release) (.atomic .sys .acquire) src := by
    simp [k1Prod, k1ExpectedBody, hsrc]
  have hbdC : (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Cons dst.val)).getD [] =
      k1ConsCode (.atomic .sys .release) (.atomic .sys .acquire) dst.val := by
    simp [k1Cons, k1ExpectedBody, dst.isLt]
  rcases k1_prod_qstore_pos run hP with hP0 | hP1 <;> rcases k1_cons_qload_pos run hC with hC0 | hC1
  · -- Epoch 0 store vs Epoch 0 load: `pSt0 < pRel0 < cWait0 < cLd0`
    have hscrCW0 : (scriptTrace (k1Cons dst.val) ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Cons dst.val)).getD []))[6 * slot.val]? =
        some (k1Cons dst.val, .wait (.word (sigAddr dst.val slot.val)) .eq 1 (.atomic .sys .acquire)) := by
      rw [hbdC]; fin_cases slot <;> rfl
    obtain ⟨iCW0, dCW0, _, hiCW0, hltCW0, hhbCW0⟩ :=
      k1_po_earlier run (p := q) (by omega) hC0 hscrCW0
    have hdCW0 : dCW0 = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCW0); rfl
    subst hdCW0
    obtain ⟨iPR0, dPR0, hgetPR0, hltPR0, hhbPR0⟩ := k1_wait_epoch0_cons hfresh run (p := q) hiCW0
    have hiPR0 : f.history[iPR0]? = some (.issued (k1Prod src) ⟨k1Prod src, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dPR0⟩) :=
      ((actorIssued_spec hsup run (k1Prod src)).2.2 iPR0 _ dPR0).mp (List.mem_of_getElem? hgetPR0)
    have hltP0PR0 : iP < iPR0 :=
      pairwise_lt_of_getElem? (actorIssued_spec hsup run (k1Prod src)).2.1 (by omega) hP0 hgetPR0
    exact Or.inl ⟨by omega, Relation.TransGen.trans (hb_of_po hltP0PR0 hP hiPR0) (Relation.TransGen.trans hhbPR0 hhbCW0)⟩
  · -- Epoch 0 store vs Epoch 1 load: `pSt0 < pRel1 < cWait1 < cLd1`
    have hscrCW1 : (scriptTrace (k1Cons dst.val) ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Cons dst.val)).getD []))[6 * (slot.val + 2)]? =
        some (k1Cons dst.val, .wait (.word (sigAddr dst.val slot.val)) .eq 3 (.atomic .sys .acquire)) := by
      rw [hbdC]; fin_cases slot <;> rfl
    obtain ⟨iCW1, dCW1, _, hiCW1, hltCW1, hhbCW1⟩ :=
      k1_po_earlier run (p := q) (by omega) hC1 hscrCW1
    have hdCW1 : dCW1 = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCW1); rfl
    subst hdCW1
    obtain ⟨iPR1, dPR1, hgetPR1, hltPR1, hhbPR1⟩ := k1_wait_epoch1_cons hfresh run (p := q) hiCW1
    have hiPR1 : f.history[iPR1]? = some (.issued (k1Prod src) ⟨k1Prod src, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dPR1⟩) :=
      ((actorIssued_spec hsup run (k1Prod src)).2.2 iPR1 _ dPR1).mp (List.mem_of_getElem? hgetPR1)
    have hltP0PR1 : iP < iPR1 :=
      pairwise_lt_of_getElem? (actorIssued_spec hsup run (k1Prod src)).2.1 (by omega) hP0 hgetPR1
    exact Or.inl ⟨by omega, Relation.TransGen.trans (hb_of_po hltP0PR1 hP hiPR1) (Relation.TransGen.trans hhbPR1 hhbCW1)⟩
  · -- Epoch 1 store vs Epoch 0 load: `cLd0 < cRel0 < pWait1 < pSt1`! (Wrap-around back-pressure!)
    have hscrPW1 : (scriptTrace (k1Prod src) ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Prod src)).getD []))[6 * (slot.val + 2)]? =
        some (k1Prod src, .wait (.word (sigAddr dst.val slot.val)) .eq 2 (.atomic .sys .acquire)) := by
      rw [hbdP]; dsimp only [src]; fin_cases slot <;> fin_cases dst <;> rfl
    obtain ⟨iPW1, dPW1, _, hiPW1, hltPW1, hhbPW1⟩ :=
      k1_po_earlier run (p := q) (by omega) hP1 hscrPW1
    have hdPW1 : dPW1 = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiPW1); rfl
    subst hdPW1
    obtain ⟨iCR0, dCR0, hgetCR0, hltCR0, hhbCR0⟩ := k1_wait_epoch1_prod hfresh run (p := q) hiPW1
    have hiCR0 : f.history[iCR0]? = some (.issued (k1Cons dst.val) ⟨k1Cons dst.val, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dCR0⟩) :=
      ((actorIssued_spec hsup run (k1Cons dst.val)).2.2 iCR0 _ dCR0).mp (List.mem_of_getElem? hgetCR0)
    have hltC0CR0 : iC < iCR0 :=
      pairwise_lt_of_getElem? (actorIssued_spec hsup run (k1Cons dst.val)).2.1 (by omega) hC0 hgetCR0
    exact Or.inr ⟨by omega, Relation.TransGen.trans (hb_of_po hltC0CR0 hC hiCR0) (Relation.TransGen.trans hhbCR0 hhbPW1)⟩
  · -- Epoch 1 store vs Epoch 1 load: `pSt1 < pRel1 < cWait1 < cLd1`
    have hscrCW1 : (scriptTrace (k1Cons dst.val) ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k1Cons dst.val)).getD []))[6 * (slot.val + 2)]? =
        some (k1Cons dst.val, .wait (.word (sigAddr dst.val slot.val)) .eq 3 (.atomic .sys .acquire)) := by
      rw [hbdC]; fin_cases slot <;> rfl
    obtain ⟨iCW1, dCW1, _, hiCW1, hltCW1, hhbCW1⟩ :=
      k1_po_earlier run (p := q) (by omega) hC1 hscrCW1
    have hdCW1 : dCW1 = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCW1); rfl
    subst hdCW1
    obtain ⟨iPR1, dPR1, hgetPR1, hltPR1, hhbPR1⟩ := k1_wait_epoch1_cons hfresh run (p := q) hiCW1
    have hiPR1 : f.history[iPR1]? = some (.issued (k1Prod src) ⟨k1Prod src, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release), dPR1⟩) :=
      ((actorIssued_spec hsup run (k1Prod src)).2.2 iPR1 _ dPR1).mp (List.mem_of_getElem? hgetPR1)
    have hltP1PR1 : iP < iPR1 :=
      pairwise_lt_of_getElem? (actorIssued_spec hsup run (k1Prod src)).2.1 (by omega) hP1 hgetPR1
    exact Or.inl ⟨by omega, Relation.TransGen.trans (hb_of_po hltP1PR1 hP hiPR1) (Relation.TransGen.trans hhbPR1 hhbCW1)⟩

/-! ## 3. Safety (`DRF`, `NoFault`) and All-Schedules Postcondition -/

/-- Repaired K1 is race-free across ALL reachable prefixes and ALL schedules (`DRF`), including
across wrap-around slot reuse between epoch 0 and epoch 1. -/
theorem k1_drf (w : CellWrites) (init : DistState) (hfresh : K1FreshSignals init) :
    DRF (k1Launch w) init := by
  rw [k1_launch_eq]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, hnatom, hnhb⟩
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued hsup run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued hsup run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a1).getD []) :=
    (actorIssued_prefix hsup run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec hsup run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a2).getD []) :=
    (actorIssued_prefix hsup run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec hsup run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  rcases k1_access_char hs1 ha1 with ⟨r1, rfl, hc1⟩ | ⟨r1, rfl, hc1⟩ <;>
  rcases k1_access_char hs2 ha2 with ⟨r2, rfl, hc2⟩ | ⟨r2, rfl, hc2⟩
  · -- Prod vs Prod: any shared address implies same rank -> same actor -> PO HB!
    have hr : r1 = r2 := by
      have hr1 := r1.isLt; have hr2 := r2.isLt
      rcases hc1 with ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, _, _, rfl⟩ |
          ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ <;>
      rcases hc2 with ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, _, _, heq⟩ |
          ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩ <;>
        (simp only [inAddr, qAddr, sigAddr, Addr.mk.injEq, Space.global.injEq,
          in_ne_q, in_ne_sig, q_ne_sig, in_ne_q.symm, in_ne_sig.symm, q_ne_sig.symm,
          and_false, false_and] at heq;
         try (rcases heq with ⟨hsp, -, -⟩; fin_cases r1 <;> fin_cases r2 <;> simp at hsp ⊢))
    subst hr; exact hnhb (hb_of_po hij hi hj)
  · -- Prod vs Cons: only shared addresses are `qAddr` (ordered by `k1_queue_hb_ordered`!) or `sigAddr` (`.atomic .sys`!)
    rcases hc1 with ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, s1, hs1', l1, hl1', rfl⟩ |
        ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ <;>
    rcases hc2 with ⟨rfl, rfl, s2, hs2', l2, hl2', heq⟩ | ⟨rfl, rfl, _, _, heq⟩ |
        ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩
    all_goals try (simp only [inAddr, outAddr, qAddr, sigAddr, Addr.mk.injEq,
      in_ne_out, in_ne_q, in_ne_sig, out_ne_q, out_ne_sig, q_ne_sig,
      in_ne_out.symm, in_ne_q.symm, in_ne_sig.symm, out_ne_q.symm, out_ne_sig.symm, q_ne_sig.symm,
      and_false, false_and] at heq; done)
    all_goals try (apply hnatom; simp [Occurrence.owner, Mode.AtomicFor, Scope.covers]; done)
    -- Prod store `qAddr ((r1+1)%2) (s1*2+l1)` vs Cons load `qAddr r2 (s2*2+l2)`
    rw [qAddr_eq_iff] at heq
    rcases heq with ⟨hrEq, hoffEq⟩
    have hr1 := r1.isLt; have hr2 := r2.isLt
    have hr1Eq : r1.val = (r2.val + 1) % 2 := by omega
    have hsEq : s1 = s2 := by omega
    have hlEq : l1 = l2 := by omega
    subst hsEq; subst hlEq
    have he1 : e1 = .access .store (qAddr r2.val (s1 * 2 + l1)) .plain := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hi) <;>
        simp [Event.accesses] at ha1; rcases ha1 with ⟨rfl, rfl, rfl⟩; simp [hrEq]
    have he2 : e2 = .access .load (qAddr r2.val (s1 * 2 + l1)) .plain := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj) with
      | load => simp [Event.accesses] at ha2; rcases ha2 with ⟨rfl, rfl, rfl⟩; simp [hrEq]
      | store => simp [Event.accesses] at ha2
      | wait =>
        simp [Event.accesses] at ha2; rcases ha2 with ⟨_, rfl, rfl⟩
        have hr2' := r2.isLt; interval_cases r2v : r2.val
        all_goals simp [k1Cons, k1ExpectedBody, k1ConsCode, k1ConsStep, scriptTrace, qAddr, sigAddr, Addr.mk.injEq, q_ne_sig, q_ne_sig.symm, r2v] at hs2
    subst he1; subst he2
    rw [hr1Eq] at hi
    rcases k1_queue_hb_ordered hfresh run (dst := r2) (slot := ⟨s1, hs1'⟩) (lane := ⟨l1, hl1'⟩) hi hj with
      ⟨_, hhb⟩ | ⟨hltji, _⟩
    · exact hnhb (by simpa [hrEq] using hhb)
    · omega
  · -- Cons vs Prod: symmetric to above!
    rcases hc1 with ⟨rfl, rfl, s1, hs1', l1, hl1', rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ |
        ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ <;>
    rcases hc2 with ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, s2, hs2', l2, hl2', heq⟩ |
        ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩
    all_goals try (simp only [inAddr, outAddr, qAddr, sigAddr, Addr.mk.injEq,
      in_ne_out, in_ne_q, in_ne_sig, out_ne_q, out_ne_sig, q_ne_sig,
      in_ne_out.symm, in_ne_q.symm, in_ne_sig.symm, out_ne_q.symm, out_ne_sig.symm, q_ne_sig.symm,
      and_false, false_and] at heq; done)
    all_goals try (apply hnatom; simp [Occurrence.owner, Mode.AtomicFor, Scope.covers]; done)
    rw [qAddr_eq_iff] at heq
    rcases heq with ⟨hrEq, hoffEq⟩
    have hr1 := r1.isLt; have hr2 := r2.isLt
    have hr2Eq : r2.val = (r1.val + 1) % 2 := by omega
    have hsEq : s1 = s2 := by omega
    have hlEq : l1 = l2 := by omega
    subst hsEq; subst hlEq
    have he1 : e1 = .access .load (qAddr r1.val (s1 * 2 + l1)) .plain := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hi) with
      | load => simp [Event.accesses] at ha1; rcases ha1 with ⟨rfl, rfl, rfl⟩; rfl
      | store => simp [Event.accesses] at ha1
      | wait =>
        simp [Event.accesses] at ha1; rcases ha1 with ⟨_, rfl, rfl⟩
        have hr1' := r1.isLt; interval_cases r1v : r1.val
        all_goals simp [k1Cons, k1ExpectedBody, k1ConsCode, k1ConsStep, scriptTrace, qAddr, sigAddr, Addr.mk.injEq, q_ne_sig, q_ne_sig.symm, r1v] at hs1
    have he2 : e2 = .access .store (qAddr r1.val (s1 * 2 + l1)) .plain := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj) <;>
        simp [Event.accesses] at ha2; rcases ha2 with ⟨rfl, rfl, rfl⟩; simp [hrEq]
    subst he1; subst he2
    rw [hr2Eq] at hj
    rcases k1_queue_hb_ordered hfresh run (dst := r1) (slot := ⟨s1, hs1'⟩) (lane := ⟨l1, hl1'⟩) hj hi with
      ⟨hltji, _⟩ | ⟨_, hhb⟩
    · omega
    · exact hnhb hhb
  · -- Cons vs Cons: any shared address implies same rank -> same actor -> PO HB!
    have hr : r1 = r2 := by
      have hr1 := r1.isLt; have hr2 := r2.isLt
      rcases hc1 with ⟨rfl, rfl, _, _, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ |
          ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ <;>
      rcases hc2 with ⟨rfl, rfl, _, _, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩ |
          ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩ <;>
        (simp only [outAddr, qAddr, sigAddr, Addr.mk.injEq, Space.global.injEq,
          out_ne_q, out_ne_sig, q_ne_sig, out_ne_q.symm, out_ne_sig.symm, q_ne_sig.symm,
          and_false, false_and] at heq;
         try (rcases heq with ⟨hsp, -, -⟩; fin_cases r1 <;> fin_cases r2 <;> simp at hsp ⊢))
    subst hr; exact hnhb (hb_of_po hij hi hj)

/-- Repaired K1 is fault-free across all reachable schedules from any `K1FreshSignals init`. -/
theorem k1_no_fault (w : CellWrites) (init : DistState) (hfresh : K1FreshSignals init) {cs f}
    (run : Run (k1Launch w) ((k1Launch w).initial init) cs f) :
    ¬ Fault (k1Launch w) f := by
  rw [k1_launch_eq] at run ⊢
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  refine protocol_no_fault hsup ?_ run
  intro a p n m hmem
  have hpSig : ∃ dst slot : Fin 2, p = sigAddr dst.val slot.val := by
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => simp [k1ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            match pid with
            | 0 =>
              by_cases hr : r < 2
              · simp only [k1ExpectedBody, hr, ↓reduceIte, Option.getD_some, k1ProdCode, k1ProdStep,
                  scriptTrace, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
                  or_false, false_or, Prod.mk.injEq, Event.wait.injEq, Counter.word.injEq, reduceCtorEq,
                  and_false] at hmem
                rcases hmem with ⟨-, rfl, -, -, -⟩ | ⟨-, rfl, -, -, -⟩ | ⟨-, rfl, -, -, -⟩ | ⟨-, rfl, -, -, -⟩
                · exact ⟨⟨(r + 1) % 2, by omega⟩, ⟨0, by decide⟩, rfl⟩
                · exact ⟨⟨(r + 1) % 2, by omega⟩, ⟨1, by decide⟩, rfl⟩
                · exact ⟨⟨(r + 1) % 2, by omega⟩, ⟨0, by decide⟩, rfl⟩
                · exact ⟨⟨(r + 1) % 2, by omega⟩, ⟨1, by decide⟩, rfl⟩
              · simp [k1ExpectedBody, hr, scriptTrace] at hmem
            | 1 =>
              by_cases hr : r < 2
              · simp only [k1ExpectedBody, hr, ↓reduceIte, Option.getD_some, k1ConsCode, k1ConsStep,
                  scriptTrace, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
                  or_false, false_or, Prod.mk.injEq, Event.wait.injEq, Counter.word.injEq, reduceCtorEq,
                  and_false] at hmem
                rcases hmem with ⟨-, rfl, -, -, -⟩ | ⟨-, rfl, -, -, -⟩ | ⟨-, rfl, -, -, -⟩ | ⟨-, rfl, -, -, -⟩
                · exact ⟨⟨r, hr⟩, ⟨0, by decide⟩, rfl⟩
                · exact ⟨⟨r, hr⟩, ⟨1, by decide⟩, rfl⟩
                · exact ⟨⟨r, hr⟩, ⟨0, by decide⟩, rfl⟩
                · exact ⟨⟨r, hr⟩, ⟨1, by decide⟩, rfl⟩
              · simp [k1ExpectedBody, hr, scriptTrace] at hmem
            | _ + 2 => simp [k1ExpectedBody, scriptTrace] at hmem
          | cons _ _ => simp [k1ExpectedBody, scriptTrace] at hmem
    | _ => simp [k1ExpectedBody, scriptTrace] at hmem
  obtain ⟨dst, slot, rfl⟩ := hpSig
  have hmemEq := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  rw [hmemEq]
  rcases replayMem_cases w init f.history (sigAddr dst.val slot.val) hsupp with
    ⟨_, hEq⟩ | ⟨i, aw, mw, vw, _, hi, hEq, _⟩
  · rw [hEq, hfresh dst slot]; exact ⟨0, rfl⟩
  · rw [hEq]
    obtain ⟨_, hpar⟩ := k1_signal_store_parity run _ (List.mem_of_getElem? hi) aw dst.val slot.val mw vw rfl
    rcases hpar with ⟨_, rfl | rfl⟩ | ⟨_, rfl | rfl⟩
    · exact ⟨1, rfl⟩
    · exact ⟨3, rfl⟩
    · exact ⟨2, rfl⟩
    · exact ⟨4, rfl⟩

/-- Every completed schedule of the AST-derived K1 launch delivers all 4 items × 2 lanes per rank
across both wrap-around epochs (`K1Result`) and advances every `signal_buf` slot to `4`. -/
theorem k1_post (w : CellWrites) (init : DistState) (hfresh : K1FreshSignals init) {cs f}
    (run : Run (k1Launch w) ((k1Launch w).initial init) cs f) (done : Complete f) :
    K1Result init f.mem ∧ K1FinalSignals f.mem := by
  rw [k1_launch_eq] at run
  have hsup := k1_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  have hnoWriteIn : ∀ r : Fin 2, ∀ off (idx : Nat) x,
      f.history[idx]? = some x → ¬ writesCell (inAddr r.val off) x := by
    intro r off idx x hidx ⟨kind, mode, hacc, hw⟩
    obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued hsup run hidx hacc
    have hs : (a, e) ∈ scriptTrace a ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []) :=
      (actorIssued_prefix hsup run a).subset
        (List.mem_map.mpr ⟨(idx, e, d), ((actorIssued_spec hsup run a).2.2 idx e d).mpr hidx, rfl⟩)
    rcases k1_access_char hs ha with ⟨_, _, hc⟩ | ⟨_, _, hc⟩
    · rcases hc with ⟨rfl, _⟩ | ⟨_, _, _, _, _, _, heq⟩ | ⟨rfl, _⟩ | ⟨_, _, _, _, heq⟩ <;>
        first | (simp [AccessKind.writes] at hw; done) | (simp only [inAddr, qAddr, sigAddr, Addr.mk.injEq, in_ne_q, in_ne_sig, and_false, false_and] at heq; done)
    · rcases hc with ⟨rfl, _⟩ | ⟨_, _, _, _, heq⟩ | ⟨rfl, _⟩ | ⟨_, _, _, _, heq⟩ <;>
        first | (simp [AccessKind.writes] at hw; done) | (simp only [inAddr, outAddr, qAddr, sigAddr, Addr.mk.injEq, in_ne_out, in_ne_q, in_ne_sig, and_false, false_and] at heq; done)
  constructor
  · intro src item lane
    let dst : Fin 2 := ⟨(src.val + 1) % 2, by omega⟩
    let slot : Fin 2 := ⟨item.val % 2, by omega⟩
    let aP := k1Prod src.val
    let aC := k1Cons dst.val
    have hsrcMod : (dst.val + 1) % 2 = src.val := by dsimp [dst]; omega
    have hbdP : k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aP =
        some (k1ProdCode (.atomic .sys .release) (.atomic .sys .acquire) src.val) := by
      simp [aP, k1Prod, k1ExpectedBody, src.isLt]
    have hbdC : k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC =
        some (k1ConsCode (.atomic .sys .release) (.atomic .sys .acquire) dst.val) := by
      simp [aC, k1Cons, k1ExpectedBody, dst.isLt]
    have hlenP : (actorIssued aP f.history).length = 24 := by
      have h := congrArg List.length (actorIssued_complete hsup run done aP)
      simpa [hbdP, k1_prod_trace_len] using h
    have hlenC : (actorIssued aC f.history).length = 24 := by
      have h := congrArg List.length (actorIssued_complete hsup run done aC)
      simpa [hbdC, k1_cons_trace_len] using h
    -- Producer copy `(inAddr src (item*2+lane)) → (qAddr dst (slot*2+lane))`
    have hscrPL : (scriptTrace aP ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aP).getD []))[6 * item.val + 2 * lane.val + 1]? =
        some (aP, .access .load (inAddr src.val (item.val * 2 + lane.val)) .plain) := by
      rw [hbdP]; have hp := k1_prod_trace_at (.atomic .sys .release) (.atomic .sys .acquire) src.val item
      fin_cases lane
      · simpa using hp.2.1
      · simpa using hp.2.2.2.1
    have hscrPS : (scriptTrace aP ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aP).getD []))[6 * item.val + 2 * lane.val + 2]? =
        some (aP, .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain) := by
      rw [hbdP]; have hp := k1_prod_trace_at (.atomic .sys .release) (.atomic .sys .acquire) src.val item
      fin_cases lane
      · simpa [dst, slot] using hp.2.2.1
      · simpa [dst, slot] using hp.2.2.2.2.1
    obtain ⟨iPL, dPL, hgetPL, hiPL⟩ := actorIssued_at_pos hsup run (by omega) hscrPL
    obtain ⟨iPS, dPS, hgetPS, hiPS⟩ := actorIssued_at_pos hsup run (by omega) hscrPS
    obtain ⟨hltPLPS, hnoBetP⟩ := actorIssued_consecutive_no_between hsup run hgetPL hgetPS
    have hdPL : dPL = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiPL); rfl
    subst hdPL
    obtain ⟨_, hEvPS, hValPS⟩ := protocol_copy_value hsup run hltPLPS hiPL hiPS hnoBetP
    injection hEvPS with hqEq; subst hValPS
    -- `inAddr` is read-only before `iPL`
    have hinVal : (replayMem w init (f.history.take iPL)).cell (inAddr src.val (item.val * 2 + lane.val)) =
        init.cell (inAddr src.val (item.val * 2 + lane.val)) := by
      rcases replayMem_cases w init (f.history.take iPL) (inAddr src.val (item.val * 2 + lane.val))
          (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
        ⟨_, hEq⟩ | ⟨iw, _, mw, _, hiwlt, hiw, _, _⟩
      · exact hEq
      · exfalso
        have hiwlt' : iw < iPL := by have := List.length_take_le iPL f.history; omega
        rw [List.getElem?_take_of_lt hiwlt'] at hiw
        exact hnoWriteIn src (item.val * 2 + lane.val) iw _ hiw
          ⟨.store, mw, by simp [Occurrence.access, Event.accesses], rfl⟩
    -- Consumer copy `(qAddr dst (slot*2+lane)) → (outAddr dst (item*2+lane))`
    have hscrCL : (scriptTrace aC ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC).getD []))[6 * item.val + 2 * lane.val + 1]? =
        some (aC, .access .load (qAddr dst.val (slot.val * 2 + lane.val)) .plain) := by
      rw [hbdC]; have hc := k1_cons_trace_at (.atomic .sys .release) (.atomic .sys .acquire) dst.val item
      fin_cases lane
      · simpa [slot] using hc.2.1
      · simpa [slot] using hc.2.2.2.1
    have hscrCS : (scriptTrace aC ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC).getD []))[6 * item.val + 2 * lane.val + 2]? =
        some (aC, .access .store (outAddr dst.val (item.val * 2 + lane.val)) .plain) := by
      rw [hbdC]; have hc := k1_cons_trace_at (.atomic .sys .release) (.atomic .sys .acquire) dst.val item
      fin_cases lane
      · simpa using hc.2.2.1
      · simpa using hc.2.2.2.2.1
    obtain ⟨iCL, dCL, hgetCL, hiCL⟩ := actorIssued_at_pos hsup run (by omega) hscrCL
    obtain ⟨iCS, dCS, hgetCS, hiCS⟩ := actorIssued_at_pos hsup run (by omega) hscrCS
    obtain ⟨hltCLCS, hnoBetC⟩ := actorIssued_consecutive_no_between hsup run hgetCL hgetCS
    have hdCL : dCL = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCL); rfl
    subst hdCL
    obtain ⟨_, hEvCS, hValCS⟩ := protocol_copy_value hsup run hltCLCS hiCL hiCS hnoBetC
    injection hEvCS with houtEq; subst hValCS
    -- Prove `iPS` is the LAST write to `qAddr dst (slot*2+lane)` before `iCL`!
    have hqVal : (replayMem w init (f.history.take iCL)).cell (qAddr dst.val (slot.val * 2 + lane.val)) =
        init.cell (inAddr src.val (item.val * 2 + lane.val)) := by
      -- First show `iPS < iCL`!
      have hltPSCL : iPS < iCL := by
        have hiPS' : f.history[iPS]? = some (.issued (k1Prod ((dst.val + 1) % 2))
            ⟨k1Prod ((dst.val + 1) % 2), .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain,
              .store ((replayMem w init (f.history.take iPL)).cell (inAddr src.val (item.val * 2 + lane.val)))⟩) := by
          simpa [aP, hsrcMod] using hiPS
        -- Same epoch: if `item < 2` then `pSt0 < pRel0 < cWait0 < cLd0`; if `item ≥ 2` then `pSt1 < pRel1 < cWait1 < cLd1`
        by_cases hlt2 : item.val < 2
        · have hslotEq : slot.val = item.val := by dsimp [slot]; omega
          have hscrCW : (scriptTrace aC ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC).getD []))[6 * slot.val]? =
              some (aC, .wait (.word (sigAddr dst.val slot.val)) .eq 1 (.atomic .sys .acquire)) := by
            rw [hbdC]
            have hs : slot.val = 0 ∨ slot.val = 1 := by have := slot.isLt; omega
            rcases hs with hs | hs <;> simp only [hs] <;> rfl
          obtain ⟨iCW, dCW, _, hiCW, hltCW, _⟩ :=
            k1_po_earlier run (p := qAddr dst.val (slot.val * 2 + lane.val)) (by omega) hgetCL hscrCW
          have hdCW : dCW = .noValue := by
            cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCW); rfl
          subst hdCW
          obtain ⟨iPR, _, hgetPR, hltPR, _⟩ := k1_wait_epoch0_cons hfresh run (p := qAddr dst.val (slot.val * 2 + lane.val)) hiCW
          rw [hsrcMod] at hgetPR
          have hltP : iPS < iPR :=
            pairwise_lt_of_getElem? (actorIssued_spec hsup run aP).2.1 (by omega) hgetPS hgetPR
          omega
        · have hslotEq : slot.val + 2 = item.val := by dsimp [slot]; omega
          have hscrCW : (scriptTrace aC ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC).getD []))[6 * (slot.val + 2)]? =
              some (aC, .wait (.word (sigAddr dst.val slot.val)) .eq 3 (.atomic .sys .acquire)) := by
            rw [hbdC]
            have hs : slot.val = 0 ∨ slot.val = 1 := by have := slot.isLt; omega
            rcases hs with hs | hs <;> simp only [hs] <;> rfl
          obtain ⟨iCW, dCW, _, hiCW, hltCW, _⟩ :=
            k1_po_earlier run (p := qAddr dst.val (slot.val * 2 + lane.val)) (by omega) hgetCL hscrCW
          have hdCW : dCW = .noValue := by
            cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCW); rfl
          subst hdCW
          obtain ⟨iPR, _, hgetPR, hltPR, _⟩ := k1_wait_epoch1_cons hfresh run (p := qAddr dst.val (slot.val * 2 + lane.val)) hiCW
          rw [hsrcMod] at hgetPR
          have hltP : iPS < iPR :=
            pairwise_lt_of_getElem? (actorIssued_spec hsup run aP).2.1 (by omega) hgetPS hgetPR
          omega
      rcases replayMem_cases w init (f.history.take iCL) (qAddr dst.val (slot.val * 2 + lane.val))
          (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
        ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, hilastLt, hilast, hcellEq, hnoneAfter⟩
      · exfalso
        have hltTake : iPS < (f.history.take iCL).length := by
          have hCLlen : iCL < f.history.length := (List.getElem?_eq_some_iff.mp hiCL).1
          rw [List.length_take]; omega
        have hiPS' : (f.history.take iCL)[iPS]? = some (.issued aP ⟨aP, .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain,
            .store ((replayMem w init (f.history.take iPL)).cell (inAddr src.val (item.val * 2 + lane.val)))⟩) := by
          rw [List.getElem?_take_of_lt hltPSCL]; exact hiPS
        exact hnoW iPS _ hiPS' ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
      · have hilastLtCL : ilast < iCL := by have := List.length_take_le iCL f.history; omega
        rw [List.getElem?_take_of_lt hilastLtCL] at hilast
        -- Any write to `qAddr dst (slot*2+lane)` is by `aP`!
        have hsLast : (alast, Event.access .store (qAddr dst.val (slot.val * 2 + lane.val)) mlast) ∈
            scriptTrace alast ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) alast).getD []) :=
          (actorIssued_prefix hsup run alast).subset
            (List.mem_map.mpr ⟨(ilast, _, _), ((actorIssued_spec hsup run alast).2.2 ilast _ _).mpr hilast, rfl⟩)
        have ⟨halast, hmlast⟩ : alast = aP ∧ mlast = .plain := by
          rcases k1_access_char (k := .store) (p := qAddr dst.val (slot.val * 2 + lane.val)) (m := mlast)
              hsLast (by simp [Event.accesses]) with ⟨r1, rfl, hc⟩ | ⟨r1, rfl, hc⟩
          · rcases hc with ⟨hk, _⟩ | ⟨_, rfl, _, _, _, _, heq⟩ | ⟨hk, _⟩ | ⟨_, _, _, _, heq⟩
            · cases hk
            · rw [qAddr_eq_iff] at heq
              have hr1 := r1.isLt; have hsrc := src.isLt
              have hEq : r1.val = src.val := by dsimp [dst] at heq; omega
              exact ⟨by simp [aP, k1Prod, hEq], rfl⟩
            · cases hk
            · exact absurd (congrArg Addr.region heq) q_ne_sig
          · rcases hc with ⟨hk, _⟩ | ⟨_, _, _, _, heq⟩ | ⟨hk, _⟩ | ⟨_, _, _, _, heq⟩
            · cases hk
            · exact absurd (congrArg Addr.region heq) out_ne_q.symm
            · cases hk
            · exact absurd (congrArg Addr.region heq) q_ne_sig
        subst halast; subst hmlast
        -- Show `ilast = iPS`: the ONLY two positions writing `qAddr dst (slot*2+lane)` are epoch 0 and epoch 1!
        have hilast' : f.history[ilast]? = some (.issued (k1Prod ((dst.val + 1) % 2))
            ⟨k1Prod ((dst.val + 1) % 2), .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain, .store vlast⟩) := by
          simpa [aP, hsrcMod] using hilast
        rcases k1_prod_qstore_pos run hilast' with hL0 | hL1
        · rw [hsrcMod] at hL0
          by_cases hlt2 : item.val < 2
          · have hposEq : 6 * slot.val + 2 * lane.val + 2 = 6 * item.val + 2 * lane.val + 2 := by
              dsimp [slot]; omega
            rw [hposEq, hgetPS] at hL0
            injection hL0 with hpair; injection hpair with _ hpair2; injection hpair2 with _ hvEq
            injection hvEq with hv'; rw [hcellEq, ← hv', hinVal]
          · -- Epoch 1 item: `ilast` is epoch 0, so `ilast < iPS < iCL`, contradicting `hnoneAfter`!
            exfalso
            have hltL0PS : ilast < iPS :=
              pairwise_lt_of_getElem? (actorIssued_spec hsup run aP).2.1 (by dsimp [slot]; omega) hL0 hgetPS
            have hiPS_take : (f.history.take iCL)[iPS]? = some (.issued aP ⟨aP, .access .store (qAddr dst.val (slot.val * 2 + lane.val)) .plain,
                .store ((replayMem w init (f.history.take iPL)).cell (inAddr src.val (item.val * 2 + lane.val)))⟩) := by
              rw [List.getElem?_take_of_lt hltPSCL]; exact hiPS
            exact hnoneAfter iPS _ hltL0PS hiPS_take ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
        · rw [hsrcMod] at hL1
          by_cases hlt2 : item.val < 2
          · -- Epoch 0 item: `ilast` is epoch 1, so `iCL < ilast` by back-pressure `cLd0 < cRel0 < pWait1 < pSt1`, contradicting `ilast < iCL`!
            exfalso
            have hscrPW1 : (scriptTrace aP ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aP).getD []))[6 * (slot.val + 2)]? =
                some (aP, .wait (.word (sigAddr dst.val slot.val)) .eq 2 (.atomic .sys .acquire)) := by
              rw [hbdP]
              have hs : slot.val = 0 ∨ slot.val = 1 := by have := slot.isLt; omega
              rcases hs with hs | hs <;> (simp only [hs]; dsimp only [dst]; fin_cases src <;> rfl)
            obtain ⟨iPW1, dPW1, _, hiPW1, hltPW1, _⟩ :=
              k1_po_earlier run (p := qAddr dst.val (slot.val * 2 + lane.val)) (by omega) hL1 hscrPW1
            have hdPW1 : dPW1 = .noValue := by
              cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiPW1); rfl
            subst hdPW1
            have hiPW1' : f.history[iPW1]? = some (.issued (k1Prod ((dst.val + 1) % 2))
                ⟨k1Prod ((dst.val + 1) % 2), .wait (.word (sigAddr dst.val slot.val)) .eq 2 (.atomic .sys .acquire), .noValue⟩) := by
              simpa [aP, hsrcMod] using hiPW1
            obtain ⟨iCR0, _, hgetCR0, hltCR0, _⟩ := k1_wait_epoch1_prod hfresh run (p := qAddr dst.val (slot.val * 2 + lane.val)) hiPW1'
            have hltCLCR0 : iCL < iCR0 :=
              pairwise_lt_of_getElem? (actorIssued_spec hsup run aC).2.1 (by dsimp [slot]; omega) hgetCL hgetCR0
            omega
          · have hposEq : 6 * (slot.val + 2) + 2 * lane.val + 2 = 6 * item.val + 2 * lane.val + 2 := by
              dsimp [slot]; omega
            rw [hposEq, hgetPS] at hL1
            injection hL1 with hpair; injection hpair with _ hpair2; injection hpair2 with _ hvEq
            injection hvEq with hv'; rw [hcellEq, ← hv', hinVal]
    -- Finally, `iCS` is the UNIQUE write in `f.history` to `outAddr dst (item*2+lane)`!
    rw [hmem]
    rcases replayMem_cases w init f.history (outAddr dst.val (item.val * 2 + lane.val)) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
    · exfalso
      exact hnoW iCS _ hiCS ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
    · have hsLast : (alast, Event.access .store (outAddr dst.val (item.val * 2 + lane.val)) mlast) ∈
          scriptTrace alast ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) alast).getD []) :=
        (actorIssued_prefix hsup run alast).subset
          (List.mem_map.mpr ⟨(ilast, _, _), ((actorIssued_spec hsup run alast).2.2 ilast _ _).mpr hilast, rfl⟩)
      have ⟨halast, hmlast⟩ : alast = aC ∧ mlast = .plain := by
        rcases k1_access_char (k := .store) (p := outAddr dst.val (item.val * 2 + lane.val)) (m := mlast)
            hsLast (by simp [Event.accesses]) with ⟨_, _, hc⟩ | ⟨r1, rfl, hc⟩
        · rcases hc with ⟨hk, _⟩ | ⟨_, _, _, _, _, _, heq⟩ | ⟨hk, _⟩ | ⟨_, _, _, _, heq⟩ <;>
            first | (cases hk; done) | (simp only [outAddr, qAddr, sigAddr, Addr.mk.injEq, out_ne_q, out_ne_sig, and_false, false_and] at heq; done)
        · rcases hc with ⟨hk, _⟩ | ⟨_, rfl, _, _, heq⟩ | ⟨hk, _⟩ | ⟨_, _, _, _, heq⟩
          · cases hk
          · rw [outAddr_eq_iff] at heq
            exact ⟨by simp [aC, k1Cons, heq.1], rfl⟩
          · cases hk
          · exact absurd (congrArg Addr.region heq) out_ne_sig
      subst halast; subst hmlast
      obtain ⟨posL, _, hgetL, hscrL⟩ := issued_has_script_pos hsup run hilast
      have hposEq : posL = 6 * item.val + 2 * lane.val + 2 := by
        rw [hbdC] at hscrL
        simp only [Option.getD_some, k1ConsCode, k1ConsStep, scriptTrace,
          List.append_assoc, List.cons_append, List.nil_append] at hscrL
        have hItem := item.isLt; have hLane := lane.isLt
        match posL with
        | 0 | 1 | 3 | 5 | 6 | 7 | 9 | 11 | 12 | 13 | 15 | 17 | 18 | 19 | 21 | 23 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Prod.mk.injEq, Event.access.injEq, reduceCtorEq, outAddr, qAddr, sigAddr, Addr.mk.injEq,
            out_ne_q, out_ne_sig, out_ne_q.symm, out_ne_sig.symm, and_false, false_and] at hscrL
        | 2 | 4 | 8 | 10 | 14 | 16 | 20 | 22 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Prod.mk.injEq, Event.access.injEq, outAddr, Addr.mk.injEq] at hscrL
          rcases hscrL with ⟨-, -, ⟨-, -, hoff⟩, -⟩; omega
        | n + 24 => simp at hscrL
      subst hposEq
      rw [hgetCS] at hgetL
      injection hgetL with hpair; injection hpair with _ hpair2; injection hpair2 with _ hvEq
      injection hvEq with hv'; rw [hcellEq, ← hv', hqVal]
  · -- Final signals: consumer `dst`'s epoch-1 release (`pos = 6*(slot+2)+5`, value `4`) is strictly AFTER all 3 earlier writes!
    intro dst slot
    let src := (dst.val + 1) % 2
    let aP := k1Prod src
    let aC := k1Cons dst.val
    have hsrc : src < 2 := by omega
    have hbdP : k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aP =
        some (k1ProdCode (.atomic .sys .release) (.atomic .sys .acquire) src) := by
      simp [aP, k1Prod, k1ExpectedBody, hsrc]
    have hbdC : k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC =
        some (k1ConsCode (.atomic .sys .release) (.atomic .sys .acquire) dst.val) := by
      simp [aC, k1Cons, k1ExpectedBody, dst.isLt]
    have hlenC : (actorIssued aC f.history).length = 24 := by
      have h := congrArg List.length (actorIssued_complete hsup run done aC)
      simpa [hbdC, k1_cons_trace_len] using h
    have hscrCR1 : (scriptTrace aC ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC).getD []))[6 * (slot.val + 2) + 5]? =
        some (aC, .access .store (sigAddr dst.val slot.val) (.atomic .sys .release)) := by
      rw [hbdC]; fin_cases slot <;> rfl
    obtain ⟨iCR1, dCR1, hgetCR1, hiCR1⟩ := actorIssued_at_pos hsup run (by omega) hscrCR1
    have hdCR1 : dCR1 = .store (.of .nat 4) := by
      apply actorIssued_emit_data_at_pos hsup run hgetCR1
      rw [hbdC]; fin_cases slot <;> rfl
    subst hdCR1
    rw [hmem]
    rcases replayMem_cases w init f.history (sigAddr dst.val slot.val) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, hnoneAfter⟩
    · exfalso
      exact hnoW iCR1 _ hiCR1 ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
    · -- Show `ilast = iCR1`: every other write to `sigAddr dst slot` precedes `iCR1`!
      have hscrCW1 : (scriptTrace aC ((k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aC).getD []))[6 * (slot.val + 2)]? =
          some (aC, .wait (.word (sigAddr dst.val slot.val)) .eq 3 (.atomic .sys .acquire)) := by
        rw [hbdC]; fin_cases slot <;> rfl
      obtain ⟨iCW1, dCW1, _, hiCW1, hltCW1CR1, _⟩ :=
        k1_po_earlier run (p := sigAddr dst.val slot.val) (by omega) hgetCR1 hscrCW1
      have hdCW1 : dCW1 = .noValue := by
        cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiCW1); rfl
      subst hdCW1
      obtain ⟨iPR1, _, hgetPR1, hltPR1CW1, _⟩ := k1_wait_epoch1_cons hfresh run (p := sigAddr dst.val slot.val) hiCW1
      rcases k1_sig_pos_value run hilast with ⟨rfl, pos, hpos, hgetL⟩ | ⟨rfl, pos, hpos, hgetL⟩
      · -- Producer write (`pos = 6*slot+5` or `pos = 6*(slot+2)+5`) ≤ `iPR1 < iCW1 < iCR1`, contradicting `hnoneAfter`!
        exfalso
        have hle : ilast ≤ iPR1 := by
          rcases hpos with rfl | rfl
          · exact Nat.le_of_lt (pairwise_lt_of_getElem? (actorIssued_spec hsup run aP).2.1 (by omega) hgetL hgetPR1)
          · rw [hgetPR1] at hgetL; injection hgetL with hp; injection hp with h1; exact Nat.le_of_eq h1.symm
        exact hnoneAfter iCR1 _ (by omega) hiCR1 ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
      · rcases hpos with rfl | rfl
        · -- Consumer epoch-0 write (`pos = 6*slot+5`) < `iCR1`, contradicting `hnoneAfter`!
          exfalso
          have hlt : ilast < iCR1 :=
            pairwise_lt_of_getElem? (actorIssued_spec hsup run aC).2.1 (by omega) hgetL hgetCR1
          exact hnoneAfter iCR1 _ hlt hiCR1 ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
        · rw [hgetCR1] at hgetL
          injection hgetL with hp; injection hp with _ hp2; injection hp2 with _ hvEq
          injection hvEq with hv'; rw [hcellEq, ← hv']

/-! ## 4. Constructive Completing Run (2 Full Wrap-Around Epochs) & `ImplementsAll ∧ Completes` -/

private theorem k1_run_prod_step (w : CellWrites) (r i : Nat) (rest : List Protocol.Instr)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k1Prod r) = some (.ready (k1ProdStep (.atomic .sys .release) (.atomic .sys .acquire) r i ++ rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hsig : s.mem.cell (sigAddr ((r + 1) % 2) (i % 2)) = .of .nat ((i / 2) * 2)) :
    ∃ cs t, Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k1Prod r) (some (.ready rest)) ∧
      t.mem.cell (sigAddr ((r + 1) % 2) (i % 2)) = .of .nat ((i / 2) * 2 + 1) ∧
      ∀ q, q.region = bufReg `signal_buf → q ≠ sigAddr ((r + 1) % 2) (i % 2) → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k1Symm w
  let body := k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k1Prod r
  simp only [k1ProdStep, List.cons_append, List.nil_append] at hpc
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k1_acc_sig a _ _) (by rw [hsig]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k1_acc_in r _) (k1_acc_q a _ _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_copy (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k1_acc_in r _) (k1_acc_q a _ _)
  obtain ⟨_, s4, r4, m4, _, p4, cl4, pc4⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3 (k1_acc_sig a _ _)
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_, ?_, fun q hreg hne => ?_⟩
  · rw [pc4, pc3, pc2, pc1]; simp [a, Function.update_idem]
  · rw [m4]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · have hne1 : qAddr ((r + 1) % 2) ((i % 2) * 2) ≠ q := by intro h; subst h; exact q_ne_sig hreg
    have hne2 : qAddr ((r + 1) % 2) ((i % 2) * 2 + 1) ≠ q := by intro h; subst h; exact q_ne_sig hreg
    rw [m4]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m3]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne2.symm, m2]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne1.symm, m1]

private theorem k1_run_cons_step (w : CellWrites) (r i : Nat) (rest : List Protocol.Instr)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k1Cons r) = some (.ready (k1ConsStep (.atomic .sys .release) (.atomic .sys .acquire) r i ++ rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hsig : s.mem.cell (sigAddr r (i % 2)) = .of .nat ((i / 2) * 2 + 1)) :
    ∃ cs t, Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k1Cons r) (some (.ready rest)) ∧
      t.mem.cell (sigAddr r (i % 2)) = .of .nat ((i / 2) * 2 + 2) ∧
      ∀ q, q.region = bufReg `signal_buf → q ≠ sigAddr r (i % 2) → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k1Symm w
  let body := k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k1Cons r
  simp only [k1ConsStep, List.cons_append, List.nil_append] at hpc
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k1_acc_sig a _ _) (by rw [hsig]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k1_acc_q a _ _) (k1_acc_out r _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_copy (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k1_acc_q a _ _) (k1_acc_out r _)
  obtain ⟨_, s4, r4, m4, _, p4, cl4, pc4⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3 (k1_acc_sig a _ _)
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_, ?_, fun q hreg hne => ?_⟩
  · rw [pc4, pc3, pc2, pc1]; simp [a, Function.update_idem]
  · rw [m4]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · have hne1 : outAddr r (i * 2) ≠ q := by intro h; subst h; exact out_ne_sig hreg
    have hne2 : outAddr r (i * 2 + 1) ≠ q := by intro h; subst h; exact out_ne_sig hreg
    rw [m4]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m3]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne2.symm, m2]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne1.symm, m1]

/-- Run one full rank-pair channel (`k1Prod src` + `k1Cons dst` with `dst = (src + 1) % 2`)
through all 4 items (2 full epochs) in alternating producer/consumer steps, leaving the other
rank-pair's signals and PCs completely untouched! -/
private theorem k1_run_channel (w : CellWrites) (src dst : Nat) (hpeer : (src + 1) % 2 = dst) (hne : src ≠ dst)
    {s : Config (List Protocol.Instr)}
    (hpcP : s.pc (k1Prod src) = some (.ready (k1ProdCode (.atomic .sys .release) (.atomic .sys .acquire) src)))
    (hpcC : s.pc (k1Cons dst) = some (.ready (k1ConsCode (.atomic .sys .release) (.atomic .sys .acquire) dst)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hsig0 : s.mem.cell (sigAddr dst 0) = .of .nat 0)
    (hsig1 : s.mem.cell (sigAddr dst 1) = .of .nat 0) :
    ∃ cs t, Run (Protocol.launch (mkEnv k1Symm w)
        (k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update (Function.update s.pc (k1Prod src) none) (k1Cons dst) none ∧
      ∀ q, q.region = bufReg `signal_buf → q ≠ sigAddr dst 0 → q ≠ sigAddr dst 1 → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k1Symm w
  let body := k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  have hnePC : k1Cons dst ≠ k1Prod src := by simp [k1Cons, k1Prod]
  have hneCP : k1Prod src ≠ k1Cons dst := Ne.symm hnePC
  have hneSig01 : sigAddr dst 0 ≠ sigAddr dst 1 := sigAddr_ne_of_ne (Or.inr (by decide))
  have hneSig10 : sigAddr dst 1 ≠ sigAddr dst 0 := Ne.symm hneSig01
  simp only [k1ProdCode, List.append_assoc] at hpcP
  simp only [k1ConsCode, List.append_assoc] at hpcC
  -- Item 0 (slot 0, epoch 0): prod then cons
  obtain ⟨_, s1, r1, p1, cl1, pc1, f1, fr1⟩ := k1_run_prod_step w src 0 _ hpcP hp hclean (by rw [hpeer]; exact hsig0)
  obtain ⟨_, s2, r2, p2, cl2, pc2, f2, fr2⟩ := k1_run_cons_step w dst 0 _ (by rw [pc1, Function.update_of_ne hnePC]; exact hpcC) p1 cl1 (by rw [← hpeer]; exact f1)
  -- Item 1 (slot 1, epoch 0): prod then cons
  obtain ⟨_, s3, r3, p3, cl3, pc3, f3, fr3⟩ := k1_run_prod_step w src 1 _ (by rw [pc2, Function.update_of_ne hneCP, pc1, Function.update_self]) p2 cl2 (by rw [hpeer, fr2 _ rfl hneSig10, fr1 _ rfl (by rw [hpeer]; exact hneSig10)]; exact hsig1)
  obtain ⟨_, s4, r4, p4, cl4, pc4, f4, fr4⟩ := k1_run_cons_step w dst 1 _ (by rw [pc3, Function.update_of_ne hnePC, pc2, Function.update_self]) p3 cl3 (by rw [← hpeer]; exact f3)
  -- Item 2 (slot 0, epoch 1 — wrap-around!): prod then cons
  obtain ⟨_, s5, r5, p5, cl5, pc5, f5, fr5⟩ := k1_run_prod_step w src 2 _ (by rw [pc4, Function.update_of_ne hneCP, pc3, Function.update_self]) p4 cl4 (by rw [hpeer, fr4 _ rfl hneSig01, fr3 _ rfl (by rw [hpeer]; exact hneSig01)]; exact f2)
  obtain ⟨_, s6, r6, p6, cl6, pc6, f6, fr6⟩ := k1_run_cons_step w dst 2 _ (by rw [pc5, Function.update_of_ne hnePC, pc4, Function.update_self]) p5 cl5 (by rw [← hpeer]; exact f5)
  -- Item 3 (slot 1, epoch 1 — wrap-around!): prod then cons
  obtain ⟨_, s7, r7, p7, cl7, pc7, f7, fr7⟩ := k1_run_prod_step w src 3 [] (by rw [pc6, Function.update_of_ne hneCP, pc5, Function.update_self]; simp) p6 cl6 (by rw [hpeer, fr6 _ rfl hneSig10, fr5 _ rfl (by rw [hpeer]; exact hneSig10)]; exact f4)
  obtain ⟨_, s8, r8, p8, cl8, pc8, f8, fr8⟩ := k1_run_cons_step w dst 3 [] (by rw [pc7, Function.update_of_ne hnePC, pc6, Function.update_self]; simp) p7 cl7 (by rw [← hpeer]; exact f7)
  -- Finish both actors
  obtain ⟨_, s9, r9, m9, _, p9, cl9, pc9⟩ := run_finish (env := env) (body := body) (by rw [pc8, Function.update_of_ne hneCP, pc7, Function.update_self]) p8 cl8
  obtain ⟨_, s10, r10, m10, _, p10, cl10, pc10⟩ := run_finish (env := env) (body := body) (by rw [pc9, Function.update_of_ne hnePC, pc8, Function.update_self]) p9 cl9
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6 (run_trans r7 (run_trans r8 (run_trans r9 r10))))))))
  refine ⟨_, s10, hrun, p10, cl10, ?_, fun q hreg hne0 hne1 => ?_⟩
  · funext a
    rw [pc10, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    by_cases h1 : a = k1Cons dst
    · subst a; simp
    · by_cases h2 : a = k1Prod src
      · subst a; simp [hneCP]
      · simp [h1, h2]
  · rw [m10, m9, fr8 _ hreg hne1, fr7 _ hreg (by rw [hpeer]; exact hne1),
        fr6 _ hreg hne0, fr5 _ hreg (by rw [hpeer]; exact hne0),
        fr4 _ hreg hne1, fr3 _ hreg (by rw [hpeer]; exact hne1),
        fr2 _ hreg hne0, fr1 _ hreg (by rw [hpeer]; exact hne0)]

/-- **Main K1 S4 Correctness Theorem:** The AST-derived 2-rank, 2-slot, 2-epoch wrap-around K1
launch (`k1Launch w`, constructed directly from `References.K1NotifyWait.program`) satisfies
`ImplementsAll` against `K1Result ∧ K1FinalSignals` and `Completes` for every `CellWrites` and
every zero-signal initial state. -/
theorem k1_implementsAll_completes (w : CellWrites) (init : DistState) (hfresh : K1FreshSignals init) :
    ImplementsAll (k1Launch w) init (fun f => K1Result init f.mem ∧ K1FinalSignals f.mem) ∧
    Completes (k1Launch w) init := by
  have hsound : SoundLaunch (k1Launch w) := by
    rw [k1_launch_eq]
    exact protocol_sound k1Symm w _ (k1_dims _ _) (k1_supported _ _)
  have hdrf := k1_drf w init hfresh
  have hcomp : ∃ cs f, Run (k1Launch w) ((k1Launch w).initial init) cs f ∧ Complete f := by
    rw [k1_launch_eq]
    let env := mkEnv k1Symm w
    let body := k1ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
    let s0 := (Protocol.launch env body).initial init
    have hp0 : s0.pending = [] := rfl
    have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
    obtain ⟨_, s1, r1, p1, cl1, pc1, fr1⟩ := k1_run_channel w 0 1 rfl (by decide)
      (by simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, k1Prod])
      (by simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, k1Cons])
      hp0 hcl0 (hfresh 1 0) (hfresh 1 1)
    obtain ⟨_, s2, r2, p2, cl2, pc2, _⟩ := k1_run_channel w 1 0 rfl (by decide)
      (by rw [pc1, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, k1Prod])
      (by rw [pc1, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]; simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, k1Cons])
      p1 cl1
      (by rw [fr1 _ rfl (sigAddr_ne_of_ne (by decide)) (sigAddr_ne_of_ne (by decide))]; exact hfresh 0 0)
      (by rw [fr1 _ rfl (sigAddr_ne_of_ne (by decide)) (sigAddr_ne_of_ne (by decide))]; exact hfresh 0 1)
    refine ⟨_, s2, run_trans r1 r2, ?_, by rw [p2]; intro o ho; cases ho⟩
    intro a
    rw [pc2, pc1]
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, Function.update, k1Prod, k1Cons]
        | cons pid rest =>
          cases rest with
          | nil =>
            match pid with
            | 0 =>
              by_cases hr : r < 2
              · interval_cases r <;> simp [Function.update, k1Prod, k1Cons]
              · have hneP : ∀ r', r' < 2 → Agent.cta ⟨r, [0]⟩ ≠ k1Prod r' := by
                  intro r' hr' heq; cases heq; exact hr hr'
                have hneC : ∀ r', Agent.cta ⟨r, [0]⟩ ≠ k1Cons r' := by intro _ heq; cases heq
                simp only [Function.update_of_ne (hneC _),
                  Function.update_of_ne (hneP 1 (by decide)),
                  Function.update_of_ne (hneP 0 (by decide))]
                simp only [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody]
                rw [if_neg hr]; rfl
            | 1 =>
              by_cases hr : r < 2
              · interval_cases r <;> simp [Function.update, k1Prod, k1Cons]
              · have hneC : ∀ r', r' < 2 → Agent.cta ⟨r, [1]⟩ ≠ k1Cons r' := by
                  intro r' hr' heq; cases heq; exact hr hr'
                have hneP : ∀ r', Agent.cta ⟨r, [1]⟩ ≠ k1Prod r' := by intro _ heq; cases heq
                simp only [Function.update_of_ne (hneP _),
                  Function.update_of_ne (hneC 1 (by decide)),
                  Function.update_of_ne (hneC 0 (by decide))]
                simp only [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody]
                rw [if_neg hr]; rfl
            | _ + 2 => simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, Function.update, k1Prod, k1Cons]
          | cons _ _ => simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, Function.update, k1Prod, k1Cons]
    | _ => simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, Function.update, k1Prod, k1Cons]
  obtain ⟨cs, f, run, done⟩ := hcomp
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k1_no_fault w init hfresh r⟩,
          fun _ _ r d => k1_post w init hfresh r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 5. Concrete Non-Vacuity Witness (16 Distinct Float32 Inputs Across 2 Epochs) -/

noncomputable def witnessInit : DistState where
  numRanks := 2
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `input_buf then .of .fp32 ((r * 8 + p.offset + 1 : Nat) : WithBot ℝ)
      else if p.region = bufReg `output_buf then .of .fp32 ((0 : ℝ) : WithBot ℝ)
      else if p.region = bufReg `queue_buf then .of .fp32 ((0 : ℝ) : WithBot ℝ)
      else .of .nat 0
    | _ => .of .nat 0

theorem witness_initial_not_result : ¬ K1Result witnessInit witnessInit := by
  intro h
  have h00 := h 0 0 0
  simp only [witnessInit, inAddr, outAddr, in_ne_out.symm, ↓reduceIte] at h00
  revert h00; norm_num [MemCell.of]

theorem witness_fresh : K1FreshSignals witnessInit := by
  intro r slot; simp [witnessInit, sigAddr, in_ne_sig.symm, out_ne_sig.symm, q_ne_sig.symm]

/-- Concrete 2-rank, 2-epoch non-vacuity witness on 16 distinct float32 inputs (`1..16`):
initial state fails `K1Result`, and `k1Launch` completes race-free with exact readback across
both epochs and final `signal_buf = 4`. -/
theorem k1_concrete_witness :
    ¬ K1Result witnessInit witnessInit ∧
    ∃ cs f, Run (k1Launch stdCells) ((k1Launch stdCells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k1Launch stdCells) f.history ∧
      K1Result witnessInit f.mem ∧ K1FinalSignals f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k1_implementsAll_completes stdCells witnessInit witness_fresh
  obtain ⟨hres, hsig⟩ := hpost cs f run done
  exact ⟨witness_initial_not_result, cs, f, run, done, hnr, hres, hsig⟩

/-! ## 6. AST Negative Controls Directly on `K1NotifyWait.program` (One Kind of Change, Every Site) -/

/-- Mutated K1 AST with `scope="sys"` downgraded to `scope="gpu"`. -/
def k1SpecGpu : Program := Program.mutateKwString `scope "sys" "gpu" k1Spec

/-- Mutated K1 AST with `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k1SpecVolatile : Program := Program.mutateKwString `semantics "acquire" "volatile" k1Spec

private theorem k1SpecGpu_valid :
    k1SpecGpu.accepted = Bool.true ∧ k1SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k1SpecVolatile_valid :
    k1SpecVolatile.accepted = Bool.true ∧ k1SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k1_gpu_body_eq :
    astBody k1SpecGpu 2 k1Symm (emptyState 2) k1Actors =
      k1ExpectedBody (.atomic .gpu .release) (.atomic .gpu .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          match pid with
          | 0 =>
            simp only [astBody, k1Actors, k1ExpectedBody]
            by_cases hr : r < 2
            · simp only [hr, show (0 : Nat) < 2 by decide, and_self, ↓reduceIte]
              have hl : lowerProgramAgent k1SpecGpu r 2 [0] [0, 0, 0] k1Symm (k1Prod r) (emptyState 2) =
                  .ok (k1ProdCode (.atomic .gpu .release) (.atomic .gpu .acquire) r) := by
                rw [← k1ProdSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k1SpecGpu_valid.1 k1SpecGpu_valid.2
                  rfl (symmSound_of_symmOfNames k1SymmNames) (noMeta_sound r _)
                  (by interval_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases r <;> decide +kernel)
              simp only [k1Prod] at hl; rw [hl]; rfl
            · simp [hr]
          | 1 =>
            simp only [astBody, k1Actors, k1ExpectedBody]
            by_cases hr : r < 2
            · simp only [hr, show (1 : Nat) < 2 by decide, and_self, ↓reduceIte]
              have hl : lowerProgramAgent k1SpecGpu r 2 [1] [0, 0, 0] k1Symm (k1Cons r) (emptyState 2) =
                  .ok (k1ConsCode (.atomic .gpu .release) (.atomic .gpu .acquire) r) := by
                rw [← k1ConsSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k1SpecGpu_valid.1 k1SpecGpu_valid.2
                  rfl (symmSound_of_symmOfNames k1SymmNames) (noMeta_sound r _)
                  (by interval_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases r <;> decide +kernel)
              simp only [k1Cons] at hl; rw [hl]; rfl
            · simp [hr]
          | _ + 2 => simp [astBody, k1Actors, k1ExpectedBody]
        | cons _ _ => simp [astBody, k1Actors, k1ExpectedBody]
  | _ => rfl

private theorem k1_volatile_body_eq :
    astBody k1SpecVolatile 2 k1Symm (emptyState 2) k1Actors =
      k1ExpectedBody (.atomic .sys .release) .plain := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          match pid with
          | 0 =>
            simp only [astBody, k1Actors, k1ExpectedBody]
            by_cases hr : r < 2
            · simp only [hr, show (0 : Nat) < 2 by decide, and_self, ↓reduceIte]
              have hl : lowerProgramAgent k1SpecVolatile r 2 [0] [0, 0, 0] k1Symm (k1Prod r) (emptyState 2) =
                  .ok (k1ProdCode (.atomic .sys .release) .plain r) := by
                rw [← k1ProdSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k1SpecVolatile_valid.1 k1SpecVolatile_valid.2
                  rfl (symmSound_of_symmOfNames k1SymmNames) (noMeta_sound r _)
                  (by interval_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases r <;> decide +kernel)
              simp only [k1Prod] at hl; rw [hl]; rfl
            · simp [hr]
          | 1 =>
            simp only [astBody, k1Actors, k1ExpectedBody]
            by_cases hr : r < 2
            · simp only [hr, show (1 : Nat) < 2 by decide, and_self, ↓reduceIte]
              have hl : lowerProgramAgent k1SpecVolatile r 2 [1] [0, 0, 0] k1Symm (k1Cons r) (emptyState 2) =
                  .ok (k1ConsCode (.atomic .sys .release) .plain r) := by
                rw [← k1ConsSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k1SpecVolatile_valid.1 k1SpecVolatile_valid.2
                  rfl (symmSound_of_symmOfNames k1SymmNames) (noMeta_sound r _)
                  (by interval_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases r <;> decide +kernel)
              simp only [k1Cons] at hl; rw [hl]; rfl
            · simp [hr]
          | _ + 2 => simp [astBody, k1Actors, k1ExpectedBody]
        | cons _ _ => simp [astBody, k1Actors, k1ExpectedBody]
  | _ => rfl

/-- Shared payload-race witness for K1 negative controls: running producer 0's item 0 followed by
consumer 1's wait + first queue load produces a genuine **payload `DataRace`** on `qAddr 1 0`
whenever `(sm, wm)` fails `Mode.Pairs` across ranks 0 and 1! -/
private theorem k1_neg_payload_race (sm wm : Dist.Mode) (w : CellWrites) (init : DistState)
    (hsig0 : init.cell (sigAddr 1 0) = .of .nat 0)
    (hnpairs : ¬ Mode.Pairs .global (sigAddr 1 0) (k1Prod 0) (k1Cons 1) sm wm) :
    ¬ DRF (Protocol.launch (mkEnv k1Symm w) (k1ExpectedBody sm wm)) init := by
  intro hdrf
  let env := mkEnv k1Symm w
  let body := k1ExpectedBody sm wm
  let s0 := (Protocol.launch env body).initial init
  let aP := k1Prod 0
  let aC := k1Cons 1
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hpcP : s0.pc aP = some (.ready (k1ProdStep sm wm 0 0 ++
      (k1ProdStep sm wm 0 1 ++ k1ProdStep sm wm 0 2 ++ k1ProdStep sm wm 0 3))) := by
    simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, aP, k1Prod, k1ProdCode, List.append_assoc]
  simp only [k1ProdStep, List.cons_append, List.nil_append] at hpcP
  obtain ⟨_, s1, r1, m1, h1, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpcP hp0 hcl0 (k1_acc_sig aP _ _)
      (by change (init.cell (sigAddr 1 0)).readAs .nat = some 0; rw [hsig0]; rfl)
  obtain ⟨_, s2, r2, m2, h2, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k1_acc_in 0 _) (k1_acc_q aP _ _)
  obtain ⟨_, s3, r3, m3, h3, p3, cl3, pc3⟩ :=
    run_copy (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k1_acc_in 0 _) (k1_acc_q aP _ _)
  obtain ⟨_, s4, r4, m4, h4, p4, cl4, pc4⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3 (k1_acc_sig aP _ _)
  have hneCP : aC ≠ aP := by decide
  have hpcC : s4.pc aC = some (.ready (k1ConsStep sm wm 1 0 ++
      (k1ConsStep sm wm 1 1 ++ k1ConsStep sm wm 1 2 ++ k1ConsStep sm wm 1 3))) := by
    rw [pc4, Function.update_of_ne hneCP, pc3, Function.update_of_ne hneCP,
        pc2, Function.update_of_ne hneCP, pc1, Function.update_of_ne hneCP]
    simp [s0, Launch.initial, Protocol.launch, body, k1ExpectedBody, aC, k1Cons, k1ConsCode, List.append_assoc]
  simp only [k1ConsStep, List.cons_append, List.nil_append] at hpcC
  obtain ⟨_, s5, r5, m5, h5, p5, cl5, pc5⟩ :=
    run_emit_wait (env := env) (body := body) hpcC p4 cl4 (k1_acc_sig aC _ _)
      (by rw [m4]; dsimp only [env, mkEnv]; have h := w.read_same s3.mem (sigAddr 1 0) (.of .nat 1); change (w.put s3.mem (sigAddr 1 0) (.of .nat 1)).cell (sigAddr 1 0) = _ at h; exact congrArg (·.readAs .nat) h)
  obtain ⟨_, s6, r6, _, h6, _, _, _⟩ :=
    run_copy (env := env) (body := body) (by rw [pc5, Function.update_self]) p5 cl5 (k1_acc_q aC _ _) (k1_acc_out 1 _)
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 r6))))
  have hhist : s6.history =
      [.segment aP ∅ ∅, .issued aP ⟨aP, .wait (.word (sigAddr 1 0)) .eq 0 wm, .noValue⟩,
       .segment aP ∅ ∅, .issued aP ⟨aP, .access .load (inAddr 0 0) .plain, .noValue⟩,
       .segment aP ∅ ∅, .issued aP ⟨aP, .access .store (qAddr 1 0) .plain, .store (s1.mem.cell (inAddr 0 0))⟩,
       .segment aP ∅ ∅, .issued aP ⟨aP, .access .load (inAddr 0 1) .plain, .noValue⟩,
       .segment aP ∅ ∅, .issued aP ⟨aP, .access .store (qAddr 1 1) .plain, .store (s2.mem.cell (inAddr 0 1))⟩,
       .segment aP ∅ ∅, .issued aP ⟨aP, .access .store (sigAddr 1 0) sm, .store (.of .nat 1)⟩,
       .segment aC ∅ ∅, .issued aC ⟨aC, .wait (.word (sigAddr 1 0)) .eq 1 wm, .noValue⟩,
       .segment aC ∅ ∅, .issued aC ⟨aC, .access .load (qAddr 1 0) .plain, .noValue⟩,
       .segment aC ∅ ∅, .issued aC ⟨aC, .access .store (outAddr 1 0) .plain, .store (s5.mem.cell (qAddr 1 0))⟩] := by
    rw [h6, h5, h4, h3, h2, h1]; rfl
  apply hdrf _ _ hrun
  -- Index 5: producer 0 plain store to `qAddr 1 0`; Index 15: consumer 1 plain load from `qAddr 1 0`!
  refine ⟨5, 15, _, _, qAddr 1 0, .store, .load, .plain, .plain, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s6.history, SupportedOcc x := protocol_history_supported (k1_supported sm wm) hrun
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i ≤ 11)
    (fun i j x y _ hx hy hprog hi => by
      rw [hhist] at hx hy
      have hi' : i < 12 := by omega
      interval_cases i <;> (
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        by_cases hj : j < 12
        · omega
        · by_cases hj18 : j < 18
          · interval_cases j <;> (
              simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
              simp [Occurrence.program?] at hprog
              exact absurd hprog.symm hneCP)
          · have hlen := (List.getElem?_eq_some_iff.mp hy).1; simp at hlen; omega))
    (fun i j a1 a2 q m1 m2 v1 n2 _ hi hj hpairs hile => by
      rw [hhist] at hi hj
      by_cases hj12 : j < 12
      · omega
      · by_cases hj18 : j < 18
        · interval_cases j
          all_goals try (simp at hj; done)
          -- Only `j = 13` is a wait (`aC` wait on `sigAddr 1 0`)!
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hj
          rcases hj with ⟨rfl, -, ⟨rfl, -, -, rfl⟩, -⟩
          have hi' : i < 12 := by omega
          interval_cases i
          all_goals try (simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Occurrence.issued.injEq, Emission.mk.injEq, Event.access.injEq, reduceCtorEq,
            inAddr, qAddr, sigAddr, Addr.mk.injEq, in_ne_sig, q_ne_sig, in_ne_sig.symm, q_ne_sig.symm,
            and_false, false_and] at hi; done)
          -- Only `i = 11` is a store to `sigAddr 1 0`!
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Occurrence.issued.injEq, Emission.mk.injEq, Event.access.injEq] at hi
          rcases hi with ⟨rfl, -, ⟨-, -, rfl⟩, -⟩
          exact absurd hpairs hnpairs
        · have hlen := (List.getElem?_eq_some_iff.mp hj).1; simp at hlen; omega)
    5 15 hhb (by omega)
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` directly in `K1NotifyWait.program`):**
Mutating `"sys"` to `"gpu"` in the elaborated K1 AST yields an S4 **payload `DataRace`** on
`queue_buf[1, 0]` (`¬ DRF`). -/
theorem k1_neg_scope_gpu (w : CellWrites) (init : DistState) (hfresh : K1FreshSignals init) :
    ¬ DRF (k1LaunchOf k1SpecGpu w) init := by
  unfold k1LaunchOf astLaunch
  rw [k1_gpu_body_eq]
  exact k1_neg_payload_race (.atomic .gpu .release) (.atomic .gpu .acquire) w init (hfresh 1 0)
    (by simp [Mode.Pairs, Scope.covers, k1Prod, k1Cons, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K1NotifyWait.program`):**
Mutating `"acquire"` to `"volatile"` in the elaborated K1 AST lowers `T.wait_eq` to a W1 `.plain`
poll, yielding an S4 **payload `DataRace`** on `queue_buf[1, 0]` (`¬ DRF`). -/
theorem k1_neg_volatile_wait (w : CellWrites) (init : DistState) (hfresh : K1FreshSignals init) :
    ¬ DRF (k1LaunchOf k1SpecVolatile w) init := by
  unfold k1LaunchOf astLaunch
  rw [k1_volatile_body_eq]
  exact k1_neg_payload_race (.atomic .sys .release) .plain w init (hfresh 1 0)
    (by simp [Mode.Pairs])

#axiomsClean k1Spec_valid
#axiomsClean k1_barriers_lower
#axiomsClean k1_body_eq
#axiomsClean k1_drf
#axiomsClean k1_no_fault
#axiomsClean k1_post
#axiomsClean k1_implementsAll_completes
#axiomsClean k1_concrete_witness
#axiomsClean k1_neg_scope_gpu
#axiomsClean k1_neg_volatile_wait

/--
info: Trust assumptions used by k1_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k1_implementsAll_completes
/--
info: Trust assumptions used by k1_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k1_neg_scope_gpu
/--
info: Trust assumptions used by k1_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k1_neg_volatile_wait

end VeriTile.Bench.TileScaleTutorials.T01.Correct
