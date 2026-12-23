import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T02.References.K2AllGather
import VeriTile.Dist.Spec.AllGather
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 02 (K2) — AST-Derived S4 Correctness & Negative Controls (#2587 Part 2)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) against S7 `allGather`
and completion (`Completes`) on the elaborated `tilescale { ... }` quotation
`References.K2AllGather.program` (a project-authored port targeting TileScale `71e71457`; the
pinned upstream TileScale tree has no such tutorial), specialized via `Program.bind` and lowered
through the bench-local AST lowerer in `Common.lean` reusing `#2595`/`#2655`'s
`ScaleArgs.ofProgram`, `evalAddressRange`, `evalPeerOperand`, `ScaleArgs.putArgs`/`memArgs`,
`Scale.Mem.lower .tileScale71e7145`, `Rows.TileScale.«put_block»`, `Cursor.site`, and
`TileLangSync.blockBarrier` (not `Scale.Cursor.program`, which cannot yet resolve `put_block`,
`st`, or `wait_eq`).

## Scope disclosure
- **Project-authored port & bench-local AST lowering:** `References.K2AllGather.program` is a
  project-authored port of repaired T02 lowered via `Common.lean` (`T.sync_threads` emits no
  runtime instruction under A5(a) CTA abstraction while verified via `TileLangSync.blockBarrier`;
  CTA actors run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64).
- **Reduced geometry proved:** 3-rank intra-node ring (`WORLD_SIZE = 3`, `M_PER_RANK = 1`, `N = 2`,
  repaired `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1 = 2`, `SIGNAL_TARGET = 1`, `THREADS = 128`,
  `reach := .global`, E-TS1).
- **CTA-level abstraction (A5(a)):** each CTA `(rank, pid)` is modeled as one CTA actor
  `.cta ⟨rank, [pid]⟩` executing thread-0's signal release after the CTA-level `T.put_block`;
  intra-CTA thread interleavings around `T.sync_threads()` are abstracted while the barrier
  itself is verified via `Statement.syncOp` + signed `TileLangSync.blockBarrier`.
- **Launch-parameter negative controls directly on `K2AllGather.program`:**
  1. `k2_neg_self_put_race`: binding `DISPATCH_BLOCK_NUM = 3` (original T02 self-put) yields a
     concrete reachable S4 `DataRace` (`¬ DRF`) on `ag_buffer[0, 0]`.
  2. `k2_neg_missing_peer`: binding `DISPATCH_BLOCK_NUM = 1` completes with a missing peer slice
     (`¬ K2Result`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T02.Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T02.References

/-! ## 1. AST Specialization, Symmetric Heap, Actors, and Source-to-Launch Link -/

def agAddr (r off : Nat) : Addr := ⟨.global r, bufReg `ag_buffer, off⟩
def sigAddr (r off : Nat) : Addr := ⟨.global r, bufReg `signal_buffer, off⟩

def k2SymmNames : List Name := [`ag_buffer, `signal_buffer]

def k2Symm : RegionName → Bool := symmOfNames k2SymmNames

private theorem ag_ne_sig : bufReg `ag_buffer ≠ bufReg `signal_buffer := regName_ne

private theorem agAddr_ne_sigAddr (r1 o1 r2 o2 : Nat) : agAddr r1 o1 ≠ sigAddr r2 o2 :=
  fun h => ag_ne_sig (congrArg Addr.region h)

private theorem agAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    agAddr r1 o1 = agAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem sigAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    sigAddr r1 o1 = sigAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem mod3_peer_ne {r pid : Nat} (hr : r < 3) (hp : pid < 2) :
    (r + pid + 1) % 3 ≠ r := by
  rcases (by omega : r = 0 ∨ r = 1 ∨ r = 2) with rfl | rfl | rfl <;> omega

private theorem mod3_peer_inj {r pid1 pid2 : Nat} (hr : r < 3) (h1 : pid1 < 2) (h2 : pid2 < 2)
    (heq : (r + pid1 + 1) % 3 = (r + pid2 + 1) % 3) : pid1 = pid2 := by
  rcases (by omega : r = 0 ∨ r = 1 ∨ r = 2) with rfl | rfl | rfl <;> omega

/-- Specialize verbatim `K2AllGather.program` via `Program.bind` for 3 ranks, 1 row/rank,
width 2, and configurable `dispatchBlocks`. -/
def k2Spec? (dispatchBlocks : Nat) : Except String Program :=
  K2AllGather.program.bind
    [(`WORLD_SIZE, .integer 3), (`M_PER_RANK, .integer 1), (`N, .integer 2),
     (`DISPATCH_BLOCK_NUM, .integer dispatchBlocks), (`SIGNAL_TARGET, .integer 1),
     (`THREADS, .integer 128)]

def k2Spec (dispatchBlocks : Nat) : Program :=
  (k2Spec? dispatchBlocks).toOption.getD K2AllGather.program

theorem k2Spec_repaired_valid :
    k2Spec? 2 = .ok (k2Spec 2) ∧
    (k2Spec 2).accepted = Bool.true ∧
    (k2Spec 2).noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k2Spec_selfPut_valid :
    k2Spec? 3 = .ok (k2Spec 3) ∧
    (k2Spec 3).accepted = Bool.true ∧
    (k2Spec 3).noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem k2Spec_missingPeer_valid :
    k2Spec? 1 = .ok (k2Spec 1) ∧
    (k2Spec 1).accepted = Bool.true ∧
    (k2Spec 1).noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- The `T.sync_threads()` barrier extracted from verbatim `K2AllGather.program` lowers via
`Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
theorem k2_barriers_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    (extractBarriers K2AllGather.program).map (fun s => lowerBlockBarrierStmt s x) =
      [some (Primitive.Instance.barrier
        (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
          (.atomic .cta .acquire)) Bool.false)] := by
  have hbar : extractBarriers K2AllGather.program = [.invoke `T.sync_threads []] := rfl
  rw [hbar]
  simp only [List.map_cons, List.map_nil, syncThreads_lower_tilelangSync x hi he ht hw]

/-- Active CTA coordinate map for K2: 3 ranks × 3 CTAs. -/
def k2Actors : Agent → Option (Nat × List Nat × List Nat)
  | .cta ⟨r, [pid]⟩ => if r < 3 ∧ pid < 3 then some (r, [pid], [0, 0, 0]) else none
  | _ => none

def k2Cta (r pid : Nat) : Agent := .cta ⟨r, [pid]⟩

/-- S4 `Launch` constructed directly from the elaborated `K2AllGather.program` AST (`reach := .global`). -/
def k2Launch (dispatchBlocks : Nat) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch (k2Spec dispatchBlocks) 3 k2Symm (emptyState 3) k2Actors w

/-- Symbolic expected lowered per-CTA instruction stream for K2 (`dispatchBlocks` active CTAs per rank). -/
def k2CtaSymCode (dispatchBlocks r pid : Nat) : List SymInstr :=
  if pid < dispatchBlocks then
    let peer := (r + pid + 1) % 3
    [.copy ⟨.global r, `ag_buffer, r * 2⟩ ⟨.global peer, `ag_buffer, r * 2⟩,
     .copy ⟨.global r, `ag_buffer, r * 2 + 1⟩ ⟨.global peer, `ag_buffer, r * 2 + 1⟩,
     .store ⟨.global peer, `signal_buffer, r⟩ (.atomic .sys .release) (.of .nat 1)]
  else []

/-- Expected lowered per-CTA instruction stream for K2 (`dispatchBlocks` active CTAs per rank). -/
def k2CtaCode (dispatchBlocks r pid : Nat) : List Protocol.Instr :=
  if pid < dispatchBlocks then
    let peer := (r + pid + 1) % 3
    [.copy (agAddr r (r * 2)) (agAddr peer (r * 2)),
     .copy (agAddr r (r * 2 + 1)) (agAddr peer (r * 2 + 1)),
     .emit (.access .store (sigAddr peer r) (.atomic .sys .release)) (.store (.of .nat 1))]
  else []

private theorem k2CtaSymCode_map (d r pid : Nat) :
    (k2CtaSymCode d r pid).map SymInstr.toInstr = k2CtaCode d r pid := by
  unfold k2CtaSymCode k2CtaCode
  split <;> rfl

def k2ExpectedBody (dispatchBlocks : Nat) : Agent → Option (List Protocol.Instr)
  | .cta ⟨r, [pid]⟩ => if r < 3 ∧ pid < 3 then some (k2CtaCode dispatchBlocks r pid) else none
  | _ => none

private theorem k2_lower_repaired_table :
    ∀ r : Fin 3, ∀ pid : Fin 3,
      lowerProgramAgent (k2Spec 2) r.val 3 [pid.val] [0, 0, 0] k2Symm (k2Cta r.val pid.val) (emptyState 3) =
        .ok (k2CtaCode 2 r.val pid.val) := by
  intro r pid
  rw [← k2CtaSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k2Spec_repaired_valid.2.1 k2Spec_repaired_valid.2.2
    rfl (symmSound_of_symmOfNames k2SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases pid <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> decide +kernel)

private theorem k2_lower_selfPut_table :
    ∀ r : Fin 3, ∀ pid : Fin 3,
      lowerProgramAgent (k2Spec 3) r.val 3 [pid.val] [0, 0, 0] k2Symm (k2Cta r.val pid.val) (emptyState 3) =
        .ok (k2CtaCode 3 r.val pid.val) := by
  intro r pid
  rw [← k2CtaSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k2Spec_selfPut_valid.2.1 k2Spec_selfPut_valid.2.2
    rfl (symmSound_of_symmOfNames k2SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases pid <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> decide +kernel)

private theorem k2_lower_missingPeer_table :
    ∀ r : Fin 3, ∀ pid : Fin 3,
      lowerProgramAgent (k2Spec 1) r.val 3 [pid.val] [0, 0, 0] k2Symm (k2Cta r.val pid.val) (emptyState 3) =
        .ok (k2CtaCode 1 r.val pid.val) := by
  intro r pid
  rw [← k2CtaSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k2Spec_missingPeer_valid.2.1 k2Spec_missingPeer_valid.2.2
    rfl (symmSound_of_symmOfNames k2SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases pid <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for repaired K2 (`DISPATCH_BLOCK_NUM = 2`):
`astBody` lowered directly from `K2AllGather.program` equals `k2ExpectedBody 2` on every `Agent`. -/
theorem k2_repaired_body_eq :
    astBody (k2Spec 2) 3 k2Symm (emptyState 3) k2Actors = k2ExpectedBody 2 := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k2Actors, k2ExpectedBody]
          by_cases h : r < 3 ∧ pid < 3
          · simp only [h, ↓reduceIte]
            have hl := k2_lower_repaired_table ⟨r, h.1⟩ ⟨pid, h.2⟩
            change (lowerProgramAgent (k2Spec 2) r 3 [pid] [0, 0, 0] k2Symm (k2Cta r pid) (emptyState 3)).toOption = _
            rw [hl]; rfl
          · simp [h]
        | cons _ _ => rfl
  | _ => rfl

theorem k2_repaired_launch_eq (w : CellWrites) :
    k2Launch 2 w = Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody 2) := by
  unfold k2Launch astLaunch
  rw [k2_repaired_body_eq]

theorem k2_selfPut_launch_eq (w : CellWrites) :
    k2Launch 3 w = Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody 3) := by
  unfold k2Launch astLaunch
  have hbody : astBody (k2Spec 3) 3 k2Symm (emptyState 3) k2Actors = k2ExpectedBody 3 := by
    funext a
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [astBody, k2Actors, k2ExpectedBody]
            by_cases h : r < 3 ∧ pid < 3
            · simp only [h, ↓reduceIte]
              have hl := k2_lower_selfPut_table ⟨r, h.1⟩ ⟨pid, h.2⟩
              change (lowerProgramAgent (k2Spec 3) r 3 [pid] [0, 0, 0] k2Symm (k2Cta r pid) (emptyState 3)).toOption = _
              rw [hl]; rfl
            · simp [h]
          | cons _ _ => rfl
    | _ => rfl
  rw [hbody]

theorem k2_missingPeer_launch_eq (w : CellWrites) :
    k2Launch 1 w = Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody 1) := by
  unfold k2Launch astLaunch
  have hbody : astBody (k2Spec 1) 3 k2Symm (emptyState 3) k2Actors = k2ExpectedBody 1 := by
    funext a
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [astBody, k2Actors, k2ExpectedBody]
            by_cases h : r < 3 ∧ pid < 3
            · simp only [h, ↓reduceIte]
              have hl := k2_lower_missingPeer_table ⟨r, h.1⟩ ⟨pid, h.2⟩
              change (lowerProgramAgent (k2Spec 1) r 3 [pid] [0, 0, 0] k2Symm (k2Cta r pid) (emptyState 3)).toOption = _
              rw [hl]; rfl
            · simp [h]
          | cons _ _ => rfl
    | _ => rfl
  rw [hbody]

/-! ## 2. S7 Specification and Repaired K2 Safety (`SoundLaunch`, `NoFault`, `DRF`) -/

/-- Staged local FP16 input slices in `ag_buffer[r, r * 2 + k]` (`M_PER_RANK = 1, N = 2`). -/
def K2Inputs (x : RankTensor 3 (Fin 1 × Fin 2)) (s : DistState) : Prop :=
  ∀ r : Fin 3, ∀ k : Fin 2, s.cell (agAddr r.val (r.val * 2 + k.val)) = .of .fp16 (x r (0, k))

/-- Host precondition for repaired T02: each rank initializes its own ready word `signal_buffer[r] = 1`. -/
def K2HostSignals (s : DistState) : Prop :=
  ∀ r : Fin 3, s.cell (sigAddr r.val r.val) = .of .nat 1

/-- S7 AllGather postcondition across all 3 ranks × 3 source slices × 2 columns. -/
def K2Result (x : RankTensor 3 (Fin 1 × Fin 2)) (s : DistState) : Prop :=
  ∀ dst src : Fin 3, ∀ k : Fin 2,
    s.cell (agAddr dst.val (src.val * 2 + k.val)) =
      .of .fp16 (allGather x dst (finProdFinEquiv (src, (0 : Fin 1)), k))

/-- All 3 × 3 `signal_buffer` entries equal `SIGNAL_TARGET = 1`. -/
def K2Signals (s : DistState) : Prop :=
  ∀ dst src : Fin 3, s.cell (sigAddr dst.val src.val) = .of .nat 1

private theorem k2_acc_ag (a : Agent) (r off : Nat) : AccessibleAt k2Symm a (agAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k2SymmNames]))⟩

private theorem k2_acc_sig (a : Agent) (r off : Nat) : AccessibleAt k2Symm a (sigAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k2SymmNames]))⟩

private theorem k2_supported (d : Nat) :
    ∀ a code, k2ExpectedBody d a = some code → SupportedCode k2Symm a code := by
  intro a code hb
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k2ExpectedBody] at hb
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [k2ExpectedBody] at hb
          split at hb
          · cases hb
            intro ins hmem
            unfold k2CtaCode at hmem
            split at hmem
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
              rcases hmem with rfl | rfl | rfl
              · exact ⟨k2_acc_ag _ _ _, k2_acc_ag _ _ _⟩
              · exact ⟨k2_acc_ag _ _ _, k2_acc_ag _ _ _⟩
              · exact k2_acc_sig _ _ _
            · cases hmem
          · cases hb
        | cons _ _ => simp [k2ExpectedBody] at hb
  | _ => simp [k2ExpectedBody] at hb

private theorem k2_dims (d : Nat) :
    ∀ a c, (k2ExpectedBody d a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hsome hcta
  cases a with
  | cta c' =>
    cases hcta
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k2ExpectedBody] at hsome
      | cons pid rest =>
        cases rest with
        | nil => rfl
        | cons _ _ => simp [k2ExpectedBody] at hsome
  | _ => simp [k2ExpectedBody] at hsome

/-- Every access in repaired K2 (`dispatchBlocks = 2`) belongs to a unique owner:
reads touch only self-slices `agAddr r (r*2+k)` (never written by any CTA), and every written
cell `agAddr peer (r*2+k)` or `sigAddr peer r` (with `peer ≠ r`) has a unique writer CTA `(r, pid)`. -/
private theorem k2_repaired_access_char {a : Agent} {e : Event} {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k2ExpectedBody 2 a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    ∃ r pid, r < 3 ∧ pid < 2 ∧ a = k2Cta r pid ∧
      let peer := (r + pid + 1) % 3
      peer ≠ r ∧
      ((k = .load ∧ (p = agAddr r (r * 2) ∨ p = agAddr r (r * 2 + 1))) ∨
       (k = .store ∧ (p = agAddr peer (r * 2) ∨ p = agAddr peer (r * 2 + 1) ∨ p = sigAddr peer r))) := by
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k2ExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases hlt : r < 3 ∧ pid < 3
          · simp only [k2ExpectedBody, hlt, and_self, ↓reduceIte, Option.getD_some, k2CtaCode] at hmem
            by_cases hp2 : pid < 2
            · simp only [hp2, ↓reduceIte, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                Prod.mk.injEq] at hmem
              have hr := hlt.1
              have hne : (r + pid + 1) % 3 ≠ r := mod3_peer_ne hr hp2
              refine ⟨r, pid, hr, hp2, rfl, hne, ?_⟩
              rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc <;>
                rcases hacc with ⟨rfl, rfl, -⟩
              · exact Or.inl ⟨rfl, Or.inl rfl⟩
              · exact Or.inr ⟨rfl, Or.inl rfl⟩
              · exact Or.inl ⟨rfl, Or.inr rfl⟩
              · exact Or.inr ⟨rfl, Or.inr (Or.inl rfl)⟩
              · exact Or.inr ⟨rfl, Or.inr (Or.inr rfl)⟩
            · simp [hp2, scriptTrace] at hmem
          · simp [k2ExpectedBody, hlt, scriptTrace] at hmem
        | cons _ _ => simp [k2ExpectedBody, scriptTrace] at hmem
  | _ => simp [k2ExpectedBody, scriptTrace] at hmem

/-- Repaired K2 has zero data races across ALL reachable prefixes and ALL schedules (`DRF`). -/
theorem k2_drf (w : CellWrites) (init : DistState) : DRF (k2Launch 2 w) init := by
  rw [k2_repaired_launch_eq]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, _, hnhb⟩
  obtain ⟨a1, e1, d1, rfl, ha1, ht1⟩ := protocol_access_issued (k2_supported 2) run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, ht2⟩ := protocol_access_issued (k2_supported 2) run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k2ExpectedBody 2 a1).getD []) := by
    have hpre := (actorIssued_prefix (k2_supported 2) run a1).subset
    exact hpre (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec (k2_supported 2) run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k2ExpectedBody 2 a2).getD []) := by
    have hpre := (actorIssued_prefix (k2_supported 2) run a2).subset
    exact hpre (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec (k2_supported 2) run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  obtain ⟨r1, pid1, hr1, hp1, rfl, hne1, hc1⟩ := k2_repaired_access_char hs1 ha1
  obtain ⟨r2, pid2, hr2, hp2, rfl, hne2, hc2⟩ := k2_repaired_access_char hs2 ha2
  -- Show `r1 = r2` and `pid1 = pid2` (so same actor -> PO HB!)
  have hsame : k2Cta r1 pid1 = k2Cta r2 pid2 := by
    rcases hc1 with ⟨rfl, hload1⟩ | ⟨rfl, hst1⟩ <;> rcases hc2 with ⟨rfl, hload2⟩ | ⟨rfl, hst2⟩
    · simp [AccessKind.writes] at hwr
    · rcases hload1 with rfl | rfl <;> rcases hst2 with heq | heq | heq
      all_goals first
        | exact absurd heq (agAddr_ne_sigAddr _ _ _ _)
        | (rw [agAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩;
           first | omega | (have hrEq : r1 = r2 := by omega; subst hrEq; exact absurd hsp.symm hne2))
    · rcases hst1 with rfl | rfl | rfl <;> rcases hload2 with heq | heq
      all_goals first
        | exact absurd heq.symm (agAddr_ne_sigAddr _ _ _ _)
        | (rw [agAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩;
           first | omega | (have hrEq : r1 = r2 := by omega; subst hrEq; exact absurd hsp hne1))
    · rcases hst1 with rfl | rfl | rfl <;> rcases hst2 with heq | heq | heq
      all_goals first
        | exact absurd heq (agAddr_ne_sigAddr _ _ _ _)
        | exact absurd heq.symm (agAddr_ne_sigAddr _ _ _ _)
        | (rw [agAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩;
           first | omega |
             (have hrEq : r1 = r2 := by omega;
              rw [hrEq] at hsp;
              have hpEq : pid1 = pid2 := mod3_peer_inj hr2 hp1 hp2 hsp;
              rw [hrEq, hpEq]))
        | (rw [sigAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩;
           rw [hoff] at hsp;
           have hpEq : pid1 = pid2 := mod3_peer_inj hr2 hp1 hp2 hsp;
           rw [hoff, hpEq])
  rw [hsame] at hi
  exact hnhb (hb_of_po hij hi hj)

/-- Repaired K2 is fault-free across all reachable schedules (it issues no waits and all cells are symmetric). -/
theorem k2_no_fault (w : CellWrites) (init : DistState) {cs f}
    (run : Run (k2Launch 2 w) ((k2Launch 2 w).initial init) cs f) :
    ¬ Fault (k2Launch 2 w) f := by
  rw [k2_repaired_launch_eq] at run ⊢
  refine protocol_no_fault (k2_supported 2) ?_ run
  intro a p n m hmem
  have hacc : (AccessKind.load, p, m) ∈ (Event.wait (.word p) .eq n m).accesses := by simp [Event.accesses]
  obtain ⟨r, pid, _, _, _, _, hc⟩ := k2_repaired_access_char hmem hacc
  rcases hc with ⟨_, hp | hp⟩ | ⟨hc, _⟩
  · -- Wait is never in k2ExpectedBody!
    cases a with
    | cta c =>
      cases c with | mk r' pids =>
        cases pids with
        | nil => simp [k2ExpectedBody, scriptTrace] at hmem
        | cons pid' rest =>
          cases rest with
          | nil =>
            by_cases h : r' < 3 ∧ pid' < 3
            · simp only [k2ExpectedBody, h, and_self, ↓reduceIte, Option.getD_some, k2CtaCode] at hmem
              split at hmem <;> simp [scriptTrace] at hmem
            · simp [k2ExpectedBody, h, scriptTrace] at hmem
          | cons _ _ => simp [k2ExpectedBody, scriptTrace] at hmem
    | _ => simp [k2ExpectedBody, scriptTrace] at hmem
  · cases a with
    | cta c =>
      cases c with | mk r' pids =>
        cases pids with
        | nil => simp [k2ExpectedBody, scriptTrace] at hmem
        | cons pid' rest =>
          cases rest with
          | nil =>
            by_cases h : r' < 3 ∧ pid' < 3
            · simp only [k2ExpectedBody, h, and_self, ↓reduceIte, Option.getD_some, k2CtaCode] at hmem
              split at hmem <;> simp [scriptTrace] at hmem
            · simp [k2ExpectedBody, h, scriptTrace] at hmem
          | cons _ _ => simp [k2ExpectedBody, scriptTrace] at hmem
    | _ => simp [k2ExpectedBody, scriptTrace] at hmem
  · cases hc

/-! ## 3. All-Schedules S7 AllGather Postcondition and Completing Run -/

private theorem k2_no_write_self (w : CellWrites) (init : DistState) {cs f}
    (run : Run (Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody 2))
      ((Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody 2)).initial init) cs f)
    (r : Fin 3) :
    (∀ k : Fin 2, ∀ (idx : Nat) x, f.history[idx]? = some x → ¬ writesCell (agAddr r.val (r.val * 2 + k.val)) x) ∧
    (∀ (idx : Nat) x, f.history[idx]? = some x → ¬ writesCell (sigAddr r.val r.val) x) := by
  constructor
  · intro k idx x hidx ⟨kind, mode, hacc, hw⟩
    obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued (k2_supported 2) run hidx hacc
    have hs : (a, e) ∈ scriptTrace a ((k2ExpectedBody 2 a).getD []) :=
      (actorIssued_prefix (k2_supported 2) run a).subset
        (List.mem_map.mpr ⟨(idx, e, d), ((actorIssued_spec (k2_supported 2) run a).2.2 idx e d).mpr hidx, rfl⟩)
    obtain ⟨r1, pid1, hr1, hp1, -, hne1, hc⟩ := k2_repaired_access_char hs ha
    rcases hc with ⟨rfl, _⟩ | ⟨rfl, hst⟩
    · simp [AccessKind.writes] at hw
    · rcases hst with heq | heq | heq
      · rw [agAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩
        have hrEq : r1 = r.val := by omega
        subst hrEq; exact absurd hsp.symm hne1
      · rw [agAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩
        have hrEq : r1 = r.val := by omega
        subst hrEq; exact absurd hsp.symm hne1
      · exact absurd heq (agAddr_ne_sigAddr _ _ _ _)
  · intro idx x hidx ⟨kind, mode, hacc, hw⟩
    obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued (k2_supported 2) run hidx hacc
    have hs : (a, e) ∈ scriptTrace a ((k2ExpectedBody 2 a).getD []) :=
      (actorIssued_prefix (k2_supported 2) run a).subset
        (List.mem_map.mpr ⟨(idx, e, d), ((actorIssued_spec (k2_supported 2) run a).2.2 idx e d).mpr hidx, rfl⟩)
    obtain ⟨r1, pid1, hr1, hp1, -, hne1, hc⟩ := k2_repaired_access_char hs ha
    rcases hc with ⟨rfl, _⟩ | ⟨rfl, hst⟩
    · simp [AccessKind.writes] at hw
    · rcases hst with heq | heq | heq
      · exact absurd heq.symm (agAddr_ne_sigAddr _ _ _ _)
      · exact absurd heq.symm (agAddr_ne_sigAddr _ _ _ _)
      · rw [sigAddr_eq_iff] at heq; rcases heq with ⟨hsp, hoff⟩
        subst hoff; exact absurd hsp.symm hne1

/-- Every completed schedule of the AST-derived repaired K2 launch produces the exact S7 `allGather`
tensor and sets every `signal_buffer[dst, src] = 1`. -/
theorem k2_post (w : CellWrites) (init : DistState) (x : RankTensor 3 (Fin 1 × Fin 2))
    (hin : K2Inputs x init) (hsig : K2HostSignals init) {cs f}
    (run : Run (k2Launch 2 w) ((k2Launch 2 w).initial init) cs f)
    (done : Complete f) :
    K2Result x f.mem ∧ K2Signals f.mem := by
  rw [k2_repaired_launch_eq] at run
  have hmem := (protocol_mem_eq_and_waits (k2_supported 2) run).1
  have hsupp := protocol_history_supported (k2_supported 2) run
  constructor
  · intro dst src k
    rw [allGather_apply]
    by_cases heq : dst = src
    · subst heq
      rw [hmem]
      rcases replayMem_cases w init f.history (agAddr dst.val (dst.val * 2 + k.val)) hsupp with
        ⟨_, hcell⟩ | ⟨idx, a, m, v, _, hidx, _, _⟩
      · rw [hcell]; exact hin dst k
      · exfalso
        exact (k2_no_write_self w init run dst).1 k idx _ hidx
          ⟨.store, m, by simp [Occurrence.access, Event.accesses], rfl⟩
    · -- `dst ≠ src`: unique CTA `pid = (dst + 3 - src - 1) % 3 < 2` on rank `src` writes `agAddr dst (src*2+k)`
      let pid : Nat := if dst.val = (src.val + 1) % 3 then 0 else 1
      have hpid2 : pid < 2 := by dsimp [pid]; split <;> omega
      have hpeer : (src.val + pid + 1) % 3 = dst.val := by
        dsimp [pid]; split <;> omega
      let a := k2Cta src.val pid
      have hcomp := actorIssued_complete (k2_supported 2) run done a
      have hbodyA : k2ExpectedBody 2 a = some (k2CtaCode 2 src.val pid) := by
        simp [a, k2Cta, k2ExpectedBody, src.isLt, show pid < 3 by omega]
      have hlen : (actorIssued a f.history).length = 5 := by
        have h := congrArg List.length hcomp
        simp only [List.length_map, hbodyA, Option.getD_some, k2CtaCode, hpid2, ↓reduceIte,
          scriptTrace, List.length_cons, List.length_nil] at h
        exact h
      -- Position `2*k` is load of `agAddr src (src*2+k)`, position `2*k+1` is store to `agAddr dst (src*2+k)`
      have hloadPos : 2 * k.val < (actorIssued a f.history).length := by omega
      have hstorePos : 2 * k.val + 1 < (actorIssued a f.history).length := by omega
      have hscriptL : (scriptTrace a ((k2ExpectedBody 2 a).getD []))[2 * k.val]? =
          some (a, .access .load (agAddr src.val (src.val * 2 + k.val)) .plain) := by
        rw [hbodyA]; simp only [Option.getD_some, k2CtaCode, hpid2, ↓reduceIte, scriptTrace]
        fin_cases k <;> rfl
      have hscriptS : (scriptTrace a ((k2ExpectedBody 2 a).getD []))[2 * k.val + 1]? =
          some (a, .access .store (agAddr dst.val (src.val * 2 + k.val)) .plain) := by
        rw [hbodyA]; simp only [Option.getD_some, k2CtaCode, hpid2, ↓reduceIte, scriptTrace, hpeer]
        fin_cases k <;> rfl
      obtain ⟨idxL, dL, hgetL, hhistL⟩ := actorIssued_at_pos (k2_supported 2) run hloadPos hscriptL
      obtain ⟨idxS, dS, hgetS, hhistS⟩ := actorIssued_at_pos (k2_supported 2) run hstorePos hscriptS
      obtain ⟨hltLS, hnoBetween⟩ := actorIssued_consecutive_no_between (k2_supported 2) run hgetL hgetS
      -- `dL` must be `.noValue` since `SupportedOcc`
      have hdL : dL = .noValue := by
        cases protocol_history_supported (k2_supported 2) run _ (List.mem_of_getElem? hhistL); rfl
      subst hdL
      obtain ⟨dst', hEvS, hValS⟩ := protocol_copy_value (k2_supported 2) run hltLS hhistL hhistS hnoBetween
      have hdst' : dst' = agAddr dst.val (src.val * 2 + k.val) := by
        cases hEvS; rfl
      subst hdst'; subst hValS
      -- Source cell `agAddr src (src*2+k)` is untouched before `idxL`
      have hsrcVal : (replayMem w init (f.history.take idxL)).cell (agAddr src.val (src.val * 2 + k.val)) =
          init.cell (agAddr src.val (src.val * 2 + k.val)) := by
        have hs_take : ∀ y ∈ f.history.take idxL, SupportedOcc y :=
          fun y hy => hsupp y (List.mem_of_mem_take hy)
        rcases replayMem_cases w init (f.history.take idxL) (agAddr src.val (src.val * 2 + k.val)) hs_take with
          ⟨_, heqCell⟩ | ⟨iw, aw, mw, vw, hiwlt, hiw, _, _⟩
        · exact heqCell
        · exfalso
          have hiwlt' : iw < idxL := by
            have := List.length_take_le idxL f.history; omega
          rw [List.getElem?_take_of_lt hiwlt'] at hiw
          exact (k2_no_write_self w init run src).1 k iw _ hiw
            ⟨.store, mw, by simp [Occurrence.access, Event.accesses], rfl⟩
      -- Destination cell `agAddr dst (src*2+k)` has `idxS` as its UNIQUE write in `f.history`!
      rw [hmem]
      rcases replayMem_cases w init f.history (agAddr dst.val (src.val * 2 + k.val)) hsupp with
        ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hlast, hcellEq, _⟩
      · exfalso
        exact hnoW idxS _ hhistS ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
      · -- Show `ilast = idxS`!
        have hsLast : (alast, Event.access .store (agAddr dst.val (src.val * 2 + k.val)) mlast) ∈
            scriptTrace alast ((k2ExpectedBody 2 alast).getD []) :=
          (actorIssued_prefix (k2_supported 2) run alast).subset
            (List.mem_map.mpr ⟨(ilast, _, _), ((actorIssued_spec (k2_supported 2) run alast).2.2 ilast _ _).mpr hlast, rfl⟩)
        obtain ⟨r1, pid1, hr1, hp1, haEq, hne1, hc⟩ :=
          k2_repaired_access_char (k := .store) (p := agAddr dst.val (src.val * 2 + k.val)) (m := mlast)
            hsLast (by simp [Event.accesses])
        have hsameActor : alast = a := by
          rw [haEq]
          rcases hc with ⟨hcBad, _⟩ | ⟨_, hst⟩
          · cases hcBad
          · rcases hst with hEq | hEq | hEq
            · rw [agAddr_eq_iff] at hEq; rcases hEq with ⟨hsp, hoff⟩
              have hrEq : r1 = src.val := by omega
              subst hrEq
              have hpEq : pid1 = pid := mod3_peer_inj hr1 hp1 hpid2 (hsp.symm.trans hpeer.symm)
              subst hpEq; rfl
            · rw [agAddr_eq_iff] at hEq; rcases hEq with ⟨hsp, hoff⟩
              have hrEq : r1 = src.val := by omega
              subst hrEq
              have hpEq : pid1 = pid := mod3_peer_inj hr1 hp1 hpid2 (hsp.symm.trans hpeer.symm)
              subst hpEq; rfl
            · exact absurd hEq (agAddr_ne_sigAddr _ _ _ _)
        subst hsameActor
        obtain ⟨posL, hposLlt, hposLget, hposLscr⟩ := issued_has_script_pos (k2_supported 2) run hlast
        have hposEq : posL = 2 * k.val + 1 := by
          rw [hbodyA] at hposLscr
          simp only [Option.getD_some, k2CtaCode, hpid2, ↓reduceIte, scriptTrace, hpeer] at hposLscr
          fin_cases k <;> (match posL with
            | 0 | 1 | 2 | 3 | 4 =>
              simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                Prod.mk.injEq, Event.access.injEq] at hposLscr
              first
                | rfl
                | (rcases hposLscr with ⟨-, h0, -, -⟩; cases h0; done)
                | (rcases hposLscr with ⟨-, -, haddr, -⟩;
                   first | exact absurd haddr.symm (agAddr_ne_sigAddr _ _ _ _) |
                     (rw [agAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩;
                      (try simp only [Fin.val_zero, Fin.val_one] at hoff); omega))
            | n + 5 => simp at hposLscr)
        subst hposEq
        rw [hgetS] at hposLget
        injection hposLget with hpair
        injection hpair with _ hpair2
        injection hpair2 with _ hvalEq
        injection hvalEq with hveq
        rw [hcellEq, ← hveq, hsrcVal]
        exact hin src k
  · intro dst src
    by_cases heq : dst = src
    · subst heq
      rw [hmem]
      rcases replayMem_cases w init f.history (sigAddr dst.val dst.val) hsupp with
        ⟨_, hcell⟩ | ⟨idx, _, m, _, _, hidx, _, _⟩
      · rw [hcell]; exact hsig dst
      · exfalso
        exact (k2_no_write_self w init run dst).2 idx _ hidx
          ⟨.store, m, by simp [Occurrence.access, Event.accesses], rfl⟩
    · let pid : Nat := if dst.val = (src.val + 1) % 3 then 0 else 1
      have hpid2 : pid < 2 := by dsimp [pid]; split <;> omega
      have hpeer : (src.val + pid + 1) % 3 = dst.val := by dsimp [pid]; split <;> omega
      let a := k2Cta src.val pid
      have hcomp := actorIssued_complete (k2_supported 2) run done a
      have hbodyA : k2ExpectedBody 2 a = some (k2CtaCode 2 src.val pid) := by
        simp [a, k2Cta, k2ExpectedBody, src.isLt, show pid < 3 by omega]
      have hlen : (actorIssued a f.history).length = 5 := by
        have h := congrArg List.length hcomp
        simp only [List.length_map, hbodyA, Option.getD_some, k2CtaCode, hpid2, ↓reduceIte,
          scriptTrace, List.length_cons, List.length_nil] at h
        exact h
      have hscriptSig : (scriptTrace a ((k2ExpectedBody 2 a).getD []))[4]? =
          some (a, .access .store (sigAddr dst.val src.val) (.atomic .sys .release)) := by
        rw [hbodyA]; simp [k2CtaCode, hpid2, scriptTrace, hpeer]
      obtain ⟨idxSig, dSig, hgetSig, hhistSig⟩ := actorIssued_at_pos (k2_supported 2) run (by omega) hscriptSig
      -- Show `f.history` has a write to `sigAddr dst src`, and every store to `sigAddr dst src` stores `.of .nat 1`!
      -- Wait: in `Protocol.launch`, `dSig` for `.emit (.access .store p m) (.store v)` is `.store v`!
      -- Let's prove `store_val_of_emit`:
      rw [hmem]
      rcases replayMem_cases w init f.history (sigAddr dst.val src.val) hsupp with
        ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hlast, hcellEq, _⟩
      · exfalso
        have : ∃ v, dSig = .store v := by
          cases protocol_history_supported (k2_supported 2) run _ (List.mem_of_getElem? hhistSig)
          exact ⟨_, rfl⟩
        exact hnoW idxSig _ hhistSig ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
      · have hvalOne := protocol_store_val_pred
          (fun _ q _ val => q.region = bufReg `signal_buffer → val = .of .nat 1)
          (k2_supported 2)
          (fun b code hb q m val hm hreg => by
            cases b with
            | cta c =>
              cases c with | mk rb pids =>
                cases pids with
                | nil => simp [k2ExpectedBody] at hb
                | cons pb rest =>
                  cases rest with
                  | nil =>
                    simp only [k2ExpectedBody] at hb
                    split at hb
                    · cases hb; unfold k2CtaCode at hm; split at hm
                      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
                        rcases hm with h | h | h
                        · cases h
                        · cases h
                        · injection h with _ hval; injection hval
                      · cases hm
                    · cases hb
                  | cons _ _ => simp [k2ExpectedBody] at hb
            | _ => simp [k2ExpectedBody] at hb)
          (fun b code hb src' dst' hm _ hreg => by
            cases b with
            | cta c =>
              cases c with | mk rb pids =>
                cases pids with
                | nil => simp [k2ExpectedBody] at hb
                | cons pb rest =>
                  cases rest with
                  | nil =>
                    simp only [k2ExpectedBody] at hb
                    split at hb
                    · cases hb; unfold k2CtaCode at hm; split at hm
                      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
                        rcases hm with h | h | h
                        · injection h with _ hd; subst hd; exact absurd hreg ag_ne_sig
                        · injection h with _ hd; subst hd; exact absurd hreg ag_ne_sig
                        · cases h
                      · cases hm
                    · cases hb
                  | cons _ _ => simp [k2ExpectedBody] at hb
            | _ => simp [k2ExpectedBody] at hb)
          run
        rw [hcellEq]
        exact hvalOne _ (List.mem_of_getElem? hlast) alast (sigAddr dst.val src.val) mlast vlast rfl rfl

/-! ## 4. Constructive Completing Run & Top-Level `ImplementsAll ∧ Completes` -/

private theorem k2_run_active_cta (d : Nat) (w : CellWrites) (r pid : Nat) (hpid : pid < d)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k2Cta r pid) = some (.ready (k2CtaCode d r pid)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody d)) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k2Cta r pid) none := by
  let env := mkEnv k2Symm w
  let body := k2ExpectedBody d
  let a := k2Cta r pid
  let peer := (r + pid + 1) % 3
  have hcode : k2CtaCode d r pid =
      [.copy (agAddr r (r * 2)) (agAddr peer (r * 2)),
       .copy (agAddr r (r * 2 + 1)) (agAddr peer (r * 2 + 1)),
       .emit (.access .store (sigAddr peer r) (.atomic .sys .release)) (.store (.of .nat 1))] := by
    simp [k2CtaCode, hpid, peer]
  rw [hcode] at hpc
  obtain ⟨_, s1, r1, _, _, p1, cl1, pc1⟩ :=
    run_copy (env := env) (body := body) hpc hp hclean (k2_acc_ag a _ _) (k2_acc_ag a _ _)
  obtain ⟨_, s2, r2, _, _, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k2_acc_ag a _ _) (k2_acc_ag a _ _)
  obtain ⟨_, s3, r3, _, _, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k2_acc_sig a _ _)
  obtain ⟨_, s4, r4, _, _, p4, cl4, pc4⟩ :=
    run_finish (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_⟩
  rw [pc4, pc3, pc2, pc1]; simp [a, Function.update_idem]

private theorem k2_run_inactive_cta (d : Nat) (w : CellWrites) (r pid : Nat) (hpid : ¬ pid < d)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k2Cta r pid) = some (.ready (k2CtaCode d r pid)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody d)) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k2Cta r pid) none := by
  have hcode : k2CtaCode d r pid = [] := by simp [k2CtaCode, hpid]
  rw [hcode] at hpc
  refine ⟨_, _, step_finish hpc, hp, ?_, rfl⟩
  simpa [Machine.trace, Occurrence.event?, List.filterMap_append] using hclean

private theorem k2_exists_complete_run (d : Nat) (w : CellWrites) (init : DistState) :
    ∃ cs f, Run (Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody d))
      ((Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody d)).initial init) cs f ∧
      Complete f := by
  let runOne (r pid : Nat) (s : Config (List Protocol.Instr))
      (hpc : s.pc (k2Cta r pid) = some (.ready (k2CtaCode d r pid)))
      (hp : s.pending = [])
      (hcl : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
      ∃ cs t, Run (Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody d)) s cs t ∧
        t.pending = [] ∧ (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
        t.pc = Function.update s.pc (k2Cta r pid) none :=
    if h : pid < d then k2_run_active_cta d w r pid h hpc hp hcl
    else k2_run_inactive_cta d w r pid h hpc hp hcl
  let s0 := (Protocol.launch (mkEnv k2Symm w) (k2ExpectedBody d)).initial init
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hinitPc : ∀ r pid, r < 3 → pid < 3 → s0.pc (k2Cta r pid) = some (.ready (k2CtaCode d r pid)) := by
    intro r pid hr hp; simp [s0, Launch.initial, Protocol.launch, k2Cta, k2ExpectedBody, hr, hp]
  have hneCta : ∀ r1 p1 r2 p2, (r1 ≠ r2 ∨ p1 ≠ p2) → k2Cta r1 p1 ≠ k2Cta r2 p2 := by
    intro r1 p1 r2 p2 h heq
    simp only [k2Cta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at heq
    rcases heq with ⟨rfl, rfl⟩
    rcases h with h | h <;> exact h rfl
  obtain ⟨c1, s1, r1, p1, cl1, pc1⟩ := runOne 0 0 s0 (hinitPc 0 0 (by decide) (by decide)) hp0 hcl0
  obtain ⟨c2, s2, r2, p2, cl2, pc2⟩ := runOne 0 1 s1 (by rw [pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 0 1 (by decide) (by decide)) p1 cl1
  obtain ⟨c3, s3, r3, p3, cl3, pc3⟩ := runOne 0 2 s2 (by rw [pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 0 2 (by decide) (by decide)) p2 cl2
  obtain ⟨c4, s4, r4, p4, cl4, pc4⟩ := runOne 1 0 s3 (by rw [pc3, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 1 0 (by decide) (by decide)) p3 cl3
  obtain ⟨c5, s5, r5, p5, cl5, pc5⟩ := runOne 1 1 s4 (by rw [pc4, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc3, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 1 1 (by decide) (by decide)) p4 cl4
  obtain ⟨c6, s6, r6, p6, cl6, pc6⟩ := runOne 1 2 s5 (by rw [pc5, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc4, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc3, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 1 2 (by decide) (by decide)) p5 cl5
  obtain ⟨c7, s7, r7, p7, cl7, pc7⟩ := runOne 2 0 s6 (by rw [pc6, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc5, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc4, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc3, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 2 0 (by decide) (by decide)) p6 cl6
  obtain ⟨c8, s8, r8, p8, cl8, pc8⟩ := runOne 2 1 s7 (by rw [pc7, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc6, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc5, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc4, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc3, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 2 1 (by decide) (by decide)) p7 cl7
  obtain ⟨c9, s9, r9, p9, cl9, pc9⟩ := runOne 2 2 s8 (by rw [pc8, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc7, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc6, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc5, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc4, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc3, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc2, Function.update_of_ne (hneCta _ _ _ _ (by decide)), pc1, Function.update_of_ne (hneCta _ _ _ _ (by decide))]; exact hinitPc 2 2 (by decide) (by decide)) p8 cl8
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6 (run_trans r7 (run_trans r8 r9)))))))
  refine ⟨_, s9, hrun, ?_, by rw [p9]; intro o ho; cases ho⟩
  intro a
  rw [pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [s0, Launch.initial, Protocol.launch, k2ExpectedBody, Function.update, k2Cta]
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : r < 3 ∧ pid < 3
          · rcases h with ⟨hr, hp⟩
            interval_cases r <;> interval_cases pid <;> simp [Function.update, k2Cta]
          · simp [s0, Launch.initial, Protocol.launch, k2ExpectedBody, Function.update, k2Cta, h]
        | cons _ _ => simp [s0, Launch.initial, Protocol.launch, k2ExpectedBody, Function.update, k2Cta]
  | _ => simp [s0, Launch.initial, Protocol.launch, k2ExpectedBody, Function.update, k2Cta]

/-- **Main K2 S4 Correctness Theorem:** The AST-derived repaired K2 launch (`k2Launch 2 w`,
constructed directly from `References.K2AllGather.program` with `DISPATCH_BLOCK_NUM = 2`)
satisfies `ImplementsAll` against S7 `allGather` + `K2Signals` (including `SoundLaunch`, `DRF`,
and `NoFault`) and `Completes` for every `CellWrites` and every staged initial state. -/
theorem k2_implementsAll_completes (w : CellWrites) (init : DistState)
    (x : RankTensor 3 (Fin 1 × Fin 2)) (hin : K2Inputs x init) (hsig : K2HostSignals init) :
    ImplementsAll (k2Launch 2 w) init (fun f => K2Result x f.mem ∧ K2Signals f.mem) ∧
    Completes (k2Launch 2 w) init := by
  have hsound : SoundLaunch (k2Launch 2 w) := by
    rw [k2_repaired_launch_eq]
    exact protocol_sound k2Symm w (k2ExpectedBody 2) (k2_dims 2) (k2_supported 2)
  have hdrf := k2_drf w init
  obtain ⟨cs, f, run, done⟩ := k2_exists_complete_run 2 w init
  rw [← k2_repaired_launch_eq] at run
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k2_no_fault w init r⟩,
          fun _ _ r d => k2_post w init x hin hsig r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 5. Concrete Non-Vacuity Witness -/

/-- Six distinct FP16 inputs across 3 ranks (`1, 2, 3, 4, 5, 6`). -/
def witnessX : RankTensor 3 (Fin 1 × Fin 2) :=
  fun r k => ((r.val * 2 + k.2.val + 1 : Nat) : ℝ)

/-- Concrete 3-rank initial state: each rank stages its own slice; remote slices start at `0`. -/
noncomputable def witnessInit : DistState where
  numRanks := 3
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `ag_buffer then
        if p.offset / 2 = r then .of .fp16 ((p.offset + 1 : Nat) : WithBot ℝ)
        else .of .fp16 ((0 : ℝ) : WithBot ℝ)
      else if p.region = bufReg `signal_buffer then
        .of .nat (if p.offset = r then 1 else 0)
      else .of .nat 0
    | _ => .of .nat 0

theorem witness_initial_not_result : ¬ K2Result witnessX witnessInit := by
  intro h
  have h01 := h 1 0 0
  rw [allGather_apply] at h01
  revert h01
  norm_num [witnessInit, witnessX, agAddr, MemCell.of]

theorem witness_inputs : K2Inputs witnessX witnessInit := by
  intro r k
  fin_cases r <;> fin_cases k <;> norm_num [witnessInit, witnessX, agAddr]

theorem witness_host_signals : K2HostSignals witnessInit := by
  intro r
  fin_cases r <;> simp [witnessInit, sigAddr, ag_ne_sig.symm]

/-- Concrete non-vacuity witness on 6 distinct FP16 inputs across 3 ranks: initial state does not
satisfy `K2Result`, and the AST-derived repaired launch completes race-free with exact readback. -/
theorem k2_concrete_witness :
    ¬ K2Result witnessX witnessInit ∧
    ∃ cs f, Run (k2Launch 2 stdCells) ((k2Launch 2 stdCells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k2Launch 2 stdCells) f.history ∧
      K2Result witnessX f.mem ∧ K2Signals f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k2_implementsAll_completes stdCells witnessInit witnessX witness_inputs witness_host_signals
  obtain ⟨hres, hsig⟩ := hpost cs f run done
  exact ⟨witness_initial_not_result, cs, f, run, done, hnr, hres, hsig⟩

/-! ## 6. Launch-Parameter Negative Controls Directly on `K2AllGather.program` -/

/-- **Negative Control 1 (Original T02 Self-Put Data Race):**
Specializing verbatim `K2AllGather.program` with `DISPATCH_BLOCK_NUM = 3` (`WORLD_SIZE`) instead
of `2` (`WORLD_SIZE - 1`) activates CTA `pid = 2` with `peer = (0 + 2 + 1) % 3 = 0`, producing
an AST-derived S4 `DataRace` (`¬ DRF`) on `ag_buffer[0, 0]` between CTA `(0, 0)`'s plain load
and CTA `(0, 2)`'s plain self-store! -/
theorem k2_neg_self_put_race (w : CellWrites) (init : DistState) :
    ¬ DRF (k2Launch 3 w) init := by
  rw [k2_selfPut_launch_eq]
  intro hdrf
  let env := mkEnv k2Symm w
  let body := k2ExpectedBody 3
  let s0 := (Protocol.launch env body).initial init
  let a0 := k2Cta 0 0
  let a2 := k2Cta 0 2
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  -- Step CTA (0, 0) through its first load of `agAddr 0 0` (2 steps: segment + fire load)
  let cont0 : List (Option MemCell) → List Protocol.Instr := fun rs =>
    match rs with
    | [some v] => Protocol.store (agAddr 1 0) v ::
        [.copy (agAddr 0 1) (agAddr 1 1),
         .emit (.access .store (sigAddr 1 0) (.atomic .sys .release)) (.store (.of .nat 1))]
    | _ => []
  have hpc0 : s0.pc a0 = some (.ready
      [.copy (agAddr 0 0) (agAddr 1 0),
       .copy (agAddr 0 1) (agAddr 1 1),
       .emit (.access .store (sigAddr 1 0) (.atomic .sys .release)) (.store (.of .nat 1))]) := by
    simp [s0, Launch.initial, Protocol.launch, a0, k2Cta, body, k2ExpectedBody, k2CtaCode]
  have st1 : step (Protocol.launch env body) s0 (.agent a0)
      { s0 with
        history := [Occurrence.segment a0 ∅ ∅]
        pc := Function.update s0.pc a0 (some (.waiting ⟨a0, .access .load (agAddr 0 0) .plain, .noValue⟩ [] cont0)) } :=
    step.segment (seg := idleSegment a0) hpc0 rfl rfl (by simp [idleSegment]) rfl
  have haccL : (Event.access .load (agAddr 0 0) .plain).AccessibleBy (Protocol.launch env body).symm a0 := by
    intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact k2_acc_ag a0 0 0
  have st2 := step.fire (l := Protocol.launch env body) (a := a0) (k := cont0)
    (s := { s0 with
      history := [Occurrence.segment a0 ∅ ∅]
      pc := Function.update s0.pc a0 (some (.waiting ⟨a0, .access .load (agAddr 0 0) .plain, .noValue⟩ [] cont0)) })
    (by simp)
    (by intro x hx; simp at hx; subst hx; exact Protocol.withinSelf a0)
    (.cons haccL (fun _ q _ _ => by
      rintro ⟨tr, hpos, _⟩; simp [Transfer.pending, Machine.trace, Occurrence.event?] at hpos)
      (by rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [hp0] at hm)
      (.load a0 (agAddr 0 0) .plain) (.nil _))
  let s1 : Config (List Protocol.Instr) :=
    { mem := init
      history := [Occurrence.segment a0 ∅ ∅, Occurrence.issued a0 ⟨a0, .access .load (agAddr 0 0) .plain, .noValue⟩]
      pending := []
      pc := Function.update (Function.update s0.pc a0
        (some (.waiting ⟨a0, .access .load (agAddr 0 0) .plain, .noValue⟩ [] cont0))) a0
        (some (.ready (cont0 [some (init.cell (agAddr 0 0))]))) }
  have r12 : Run (Protocol.launch env body) s0 [.agent a0, .agent a0] s1 :=
    Run.cons st1 (Run.cons st2 (Run.nil _))
  -- Now step CTA (0, 2) through `.copy (agAddr 0 0) (agAddr 0 0)` (self-put!)
  have hne02 : a2 ≠ a0 := by decide
  have hpc2 : s1.pc a2 = some (.ready
      [.copy (agAddr 0 0) (agAddr 0 0),
       .copy (agAddr 0 1) (agAddr 0 1),
       .emit (.access .store (sigAddr 0 0) (.atomic .sys .release)) (.store (.of .nat 1))]) := by
    simp only [s1, Function.update_of_ne hne02, s0, Launch.initial, Protocol.launch, a2, k2Cta,
      body, k2ExpectedBody, k2CtaCode]; rfl
  have hcl1 : ∀ x ∈ s1.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr
    simp only [s1, Machine.trace, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
      List.mem_singleton] at hx
    subst hx; intro b; cases b
  obtain ⟨cs36, s2, r36, _, hhist2, _, _, _⟩ :=
    run_copy (env := env) (body := body) hpc2 rfl hcl1 (k2_acc_ag a2 0 0) (k2_acc_ag a2 0 0)
  have hrun := run_trans r12 r36
  apply hdrf _ _ hrun
  -- `DataRace` at index 1 (CTA (0,0) plain load `agAddr 0 0`) and index 5 (CTA (0,2) plain store `agAddr 0 0`)!
  refine ⟨1, 5, _, _, agAddr 0 0, .load, .store, .plain, .plain, by decide,
    by rw [hhist2]; rfl, by rw [hhist2]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s2.history, SupportedOcc x := protocol_history_supported (k2_supported 3) hrun
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i ≤ 1)
    (fun i j x y hlt hx hy hprog hi => by
      rw [hhist2] at hx hy
      have hi' : i = 0 ∨ i = 1 := by omega
      rcases hi' with rfl | rfl <;> (
        simp only [s1, List.cons_append, List.nil_append, List.getElem?_cons_zero,
          List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        match j with
        | 0 | 1 => omega
        | 2 | 3 | 4 | 5 =>
          simp only [s1, List.cons_append, List.nil_append, List.getElem?_cons_zero,
            List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
          simp [Occurrence.program?] at hprog
          exact absurd hprog.symm hne02
        | n + 6 => simp [s1, List.cons_append] at hy))
    (fun i j a1 a2 q m1 m2 v1 n2 _ _ hj _ _ => by
      rw [hhist2] at hj
      match j with
      | 0 | 1 | 2 | 3 | 4 | 5 => simp [s1, List.cons_append] at hj
      | n + 6 => simp [s1, List.cons_append] at hj)
    1 5 hhb (by omega)
  omega

/-- **Negative Control 2 (Missing Peer Slice):**
Specializing verbatim `K2AllGather.program` with `DISPATCH_BLOCK_NUM = 1` (`WORLD_SIZE - 2`)
completes cleanly, yet leaves rank 2's slice of rank 0 untouched (`0 ≠ 1`), failing `K2Result`. -/
theorem k2_neg_missing_peer :
    ∃ cs f, Run (k2Launch 1 stdCells) ((k2Launch 1 stdCells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ K2Result witnessX f.mem := by
  obtain ⟨cs, f, run, done⟩ := k2_exists_complete_run 1 stdCells witnessInit
  refine ⟨cs, f, ?_, done, ?_⟩
  · rwa [k2_missingPeer_launch_eq]
  · intro hres
    have h20 := hres 2 0 0
    rw [allGather_apply] at h20
    have hmem := (protocol_mem_eq_and_waits (k2_supported 1) run).1
    have hsupp := protocol_history_supported (k2_supported 1) run
    rw [hmem] at h20
    rcases replayMem_cases stdCells witnessInit f.history (agAddr 2 0) hsupp with
      ⟨_, hcell⟩ | ⟨idx, a, m, v, _, hidx, _, _⟩
    · dsimp only [Fin.val_zero, Fin.val_two, Nat.zero_mul, Nat.add_zero] at h20
      rw [hcell] at h20; revert h20; norm_num [witnessInit, witnessX, agAddr, MemCell.of]
    · -- No actor in `k2ExpectedBody 1` ever writes `agAddr 2 0`!
      have hs : (a, Event.access .store (agAddr 2 0) m) ∈ scriptTrace a ((k2ExpectedBody 1 a).getD []) :=
        (actorIssued_prefix (k2_supported 1) run a).subset
          (List.mem_map.mpr ⟨(idx, _, _), ((actorIssued_spec (k2_supported 1) run a).2.2 idx _ _).mpr hidx, rfl⟩)
      cases a with
      | cta c =>
        cases c with | mk r pids =>
          cases pids with
          | nil => simp [k2ExpectedBody, scriptTrace] at hs
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases hlt : r < 3 ∧ pid < 3
              · simp only [k2ExpectedBody, hlt, and_self, ↓reduceIte, Option.getD_some, k2CtaCode] at hs
                by_cases hp1 : pid < 1
                · simp only [hp1, ↓reduceIte, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                    Prod.mk.injEq, Event.access.injEq] at hs
                  rcases hs with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩
                  · cases h.1
                  · rcases h with ⟨_, haddr, _⟩
                    rw [agAddr_eq_iff] at haddr; rcases haddr with ⟨hsp, hoff⟩
                    have : r = 0 := by omega
                    have : pid = 0 := by omega
                    subst_vars; simp at hsp
                  · cases h.1
                  · rcases h with ⟨_, haddr, _⟩
                    rw [agAddr_eq_iff] at haddr; omega
                  · rcases h with ⟨_, haddr, _⟩
                    exact absurd haddr (agAddr_ne_sigAddr _ _ _ _)
                · simp [hp1, scriptTrace] at hs
              · simp [k2ExpectedBody, hlt, scriptTrace] at hs
            | cons _ _ => simp [k2ExpectedBody, scriptTrace] at hs
      | _ => simp [k2ExpectedBody, scriptTrace] at hs

#axiomsClean k2Spec_repaired_valid
#axiomsClean k2_barriers_lower
#axiomsClean k2_repaired_body_eq
#axiomsClean k2_drf
#axiomsClean k2_no_fault
#axiomsClean k2_post
#axiomsClean k2_implementsAll_completes
#axiomsClean k2_concrete_witness
#axiomsClean k2_neg_self_put_race
#axiomsClean k2_neg_missing_peer

/--
info: Trust assumptions used by k2_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k2_implementsAll_completes
/--
info: Trust assumptions used by k2_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k2_concrete_witness
/--
info: Trust assumptions used by k2_neg_self_put_race:
  none
-/
#guard_msgs in #print_trust_assumptions k2_neg_self_put_race

end VeriTile.Bench.TileScaleTutorials.T02.Correct
