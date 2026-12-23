import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T03.References.K3AllGatherPush1D
import VeriTile.Dist.Spec.AllGather
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 03 (K3) — Intra-Node 1D Push AllGather S4 Proof (#2587 Part 2)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) against S7 `allGather`,
cross-rank delivery-to-wait `HB` (via pure CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`,
zero `CountingEdge`s), and completion (`Completes`) on the elaborated `tilescale { ... }`
quotation `References.K3AllGatherPush1D.program` (a project-authored port targeting TileScale
`71e71457`; the pinned upstream TileScale tree has no such tutorial), lowered through the
bench-local AST lowerer in `Common.lean` reusing `#2595`/`#2655`'s argument, expression, and
row lowerers (not `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or
`wait_eq`).

## Scope disclosure (E-TS1)
- **Project-authored port & bench-local AST lowering:** `References.K3AllGatherPush1D.program`
  is a project-authored port of repaired T03 K3 lowered via `Common.lean` (`T.sync_threads` emits
  no runtime instruction under A5(a) CTA abstraction while verified via `TileLangSync.blockBarrier`;
  sender CTAs run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64).
- **Intra-node only (E-TS1):** TileScale `71e71457` provides single-node multi-GPU CUDA IPC/VMM
  peer operations (`reach := .global`). Physical multi-node RDMA/NVSHMEM is outside TileScale scope.
- **Reduced geometry & `dtype` specialization:** 3-rank intra-node 1D push (`WORLD_SIZE = 3`,
  `ELEMS_PER_RANK = 2`, `SIGNAL_VALUE = 11`, `THREADS = 128`); the factory parameter `dtype` of
  `all_gather_push_1d_kernel` is specialized to `"int32"` so `ScaleArgs.ofProgram` admits the
  tensor declarations directly (the 6 admitted `Params.DType` values do not include `int8`).
- **Actor representation:** 6 sender CTAs `.cta ⟨r, [pid]⟩` (`pid ≠ r`) and 6 waiting threads
  `.thread ⟨r, [r]⟩ 0 tx` (`tx < 3, tx ≠ r`), each lowered directly from `K3AllGatherPush1D.program`.
  Both `T.sync_threads()` sites are verified via `Statement.syncOp` + signed `TileLangSync.blockBarrier`.
- **AST negative controls directly on `K3AllGatherPush1D.program` (one kind of change, applied to
  every matching site):**
  1. `k3_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` directly in `k3Spec` lowers
     via `astLaunch` to a launch with a concrete reachable S4 `DataRace` (`¬ DRF`) on `symm_flag`.
  2. `k3_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"` directly
     in `k3Spec` lowers via `astLaunch` to a launch with a concrete reachable S4 `DataRace` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T03.K3Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T03.References

/-! ## 1. AST Specialization, Actors, and Source-to-Launch Correspondence -/

def bufAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_buf, off⟩
def flagAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_flag, off⟩

def k3SymmNames : List Name := [`symm_buf, `symm_flag]

def k3Symm : RegionName → Bool := symmOfNames k3SymmNames

private theorem buf_ne_flag : bufReg `symm_buf ≠ bufReg `symm_flag := regName_ne

private theorem bufAddr_ne_flagAddr (r1 o1 r2 o2 : Nat) : bufAddr r1 o1 ≠ flagAddr r2 o2 :=
  fun h => buf_ne_flag (congrArg Addr.region h)

private theorem bufAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    bufAddr r1 o1 = bufAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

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
  intro heq
  rw [flagAddr_eq_iff] at heq
  rcases h with h1 | h2
  · exact h1 heq.1
  · exact h2 heq.2

def k3Spec? : Except String Program :=
  K3AllGatherPush1D.program.bind
    [(`WORLD_SIZE, .integer 3), (`ELEMS_PER_RANK, .integer 2),
     (`SIGNAL_VALUE, .integer 11), (`THREADS, .integer 128), (`dtype, .string "int32")]

def k3Spec : Program := k3Spec?.toOption.getD K3AllGatherPush1D.program

theorem k3Spec_valid :
    k3Spec? = .ok k3Spec ∧
    k3Spec.accepted = Bool.true ∧
    k3Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- Both `T.sync_threads()` barriers extracted from verbatim `K3AllGatherPush1D.program` lower via
`Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
theorem k3_barriers_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarriers K3AllGatherPush1D.program).map (fun s => lowerBlockBarrierStmt s x) =
      [expected, expected] := by
  have hbar : extractBarriers K3AllGatherPush1D.program =
      [.invoke `T.sync_threads [], .invoke `T.sync_threads []] := rfl
  rw [hbar]
  simp only [List.map_cons, List.map_nil, syncThreads_lower_tilelangSync x hi he ht hw]

def k3Sender (r pid : Nat) : Agent := .cta ⟨r, [pid]⟩
def k3Waiter (r tx : Nat) : Agent := .thread ⟨r, [r]⟩ 0 tx

/-- Active actor coordinate map for K3: 6 sender CTAs (`pid ≠ r`) + 6 waiting threads (`tx ≠ r`). -/
def k3Actors : Agent → Option (Nat × List Nat × List Nat)
  | .cta ⟨r, [pid]⟩ => if r < 3 ∧ pid < 3 ∧ pid ≠ r then some (r, [pid], [0, 0, 0]) else none
  | .thread ⟨r, [pid]⟩ 0 tx =>
      if r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r then some (r, [r], [tx, 0, 0]) else none
  | _ => none

/-- AST-derived S4 `Launch` for verbatim `K3AllGatherPush1D.program` (or an AST mutation thereof). -/
def k3LaunchOf (p : Program) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch p 3 k3Symm (emptyState 3) k3Actors w

abbrev k3Launch (w : CellWrites) : Launch (List Protocol.Instr) := k3LaunchOf k3Spec w

/-- Symbolic parameterized lowered body (matching exact AST-lowered release/acquire modes). -/
def k3SenderSymCode (stMode : Dist.Mode) (r pid : Nat) : List SymInstr :=
  [.copy ⟨.global r, `symm_buf, r * 2⟩ ⟨.global pid, `symm_buf, r * 2⟩,
   .copy ⟨.global r, `symm_buf, r * 2 + 1⟩ ⟨.global pid, `symm_buf, r * 2 + 1⟩,
   .store ⟨.global pid, `symm_flag, r⟩ stMode (.of .nat 11)]

def k3WaiterSymCode (waitMode : Dist.Mode) (r tx : Nat) : List SymInstr :=
  [.waitEq ⟨.global r, `symm_flag, tx⟩ 11 waitMode]

/-- Parameterized lowered body (matching exact AST-lowered release/acquire modes). -/
def k3SenderCode (stMode : Dist.Mode) (r pid : Nat) : List Protocol.Instr :=
  [.copy (bufAddr r (r * 2)) (bufAddr pid (r * 2)),
   .copy (bufAddr r (r * 2 + 1)) (bufAddr pid (r * 2 + 1)),
   .emit (.access .store (flagAddr pid r) stMode) (.store (.of .nat 11))]

def k3WaiterCode (waitMode : Dist.Mode) (r tx : Nat) : List Protocol.Instr :=
  [.emit (.wait (.word (flagAddr r tx)) .eq 11 waitMode) .noValue]

private theorem k3SenderSymCode_map (sm : Dist.Mode) (r pid : Nat) :
    (k3SenderSymCode sm r pid).map SymInstr.toInstr = k3SenderCode sm r pid := rfl

private theorem k3WaiterSymCode_map (wm : Dist.Mode) (r tx : Nat) :
    (k3WaiterSymCode wm r tx).map SymInstr.toInstr = k3WaiterCode wm r tx := rfl

def k3ExpectedBody (stMode waitMode : Dist.Mode) : Agent → Option (List Protocol.Instr)
  | .cta ⟨r, [pid]⟩ => if r < 3 ∧ pid < 3 ∧ pid ≠ r then some (k3SenderCode stMode r pid) else none
  | .thread ⟨r, [pid]⟩ 0 tx =>
      if r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r then some (k3WaiterCode waitMode r tx) else none
  | _ => none

private theorem k3_lower_sender_table :
    ∀ r pid : Fin 3, pid.val ≠ r.val →
      lowerProgramAgent k3Spec r.val 3 [pid.val] [0, 0, 0] k3Symm (k3Sender r.val pid.val) (emptyState 3) =
        .ok (k3SenderCode (.atomic .sys .release) r.val pid.val) := by
  intro r pid hne
  rw [← k3SenderSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k3Spec_valid.2.1 k3Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases pid <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> first | exact absurd rfl hne | decide +kernel)

private theorem k3_lower_waiter_table :
    ∀ r tx : Fin 3, tx.val ≠ r.val →
      lowerProgramAgent k3Spec r.val 3 [r.val] [tx.val, 0, 0] k3Symm (k3Waiter r.val tx.val) (emptyState 3) =
        .ok (k3WaiterCode (.atomic .sys .acquire) r.val tx.val) := by
  intro r tx hne
  rw [← k3WaiterSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k3Spec_valid.2.1 k3Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases tx <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases tx <;> first | exact absurd rfl hne | decide +kernel)

/-- Verify inactive waiting thread `tx = r` lowers to `[]` directly from `k3Spec`. -/
theorem k3_inactive_wait_thread_empty :
    ∀ r : Fin 3,
      lowerProgramAgent k3Spec r.val 3 [r.val] [r.val, 0, 0] k3Symm (k3Waiter r.val r.val) (emptyState 3) =
        .ok [] := by
  intro r
  exact lowerProgramAgent_eq_of_checkSym (expected := []) k3Spec_valid.2.1 k3Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for K3: `astBody` lowered directly from
`K3AllGatherPush1D.program` equals `k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)`. -/
theorem k3_body_eq :
    astBody k3Spec 3 k3Symm (emptyState 3) k3Actors =
      k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k3Actors, k3ExpectedBody]
          by_cases h : r < 3 ∧ pid < 3 ∧ pid ≠ r
          · rw [if_pos h, if_pos h]
            have hl := k3_lower_sender_table ⟨r, h.1⟩ ⟨pid, h.2.1⟩ h.2.2
            change (lowerProgramAgent k3Spec r 3 [pid] [0, 0, 0] k3Symm (k3Sender r pid) (emptyState 3)).toOption = _
            rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [astBody, k3Actors, k3ExpectedBody]
            by_cases h : r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r
            · rw [if_pos h, if_pos h]
              rcases h with ⟨hr, rfl, htx, hne⟩
              have hl := k3_lower_waiter_table ⟨pid, hr⟩ ⟨tx, htx⟩ hne
              change (lowerProgramAgent k3Spec pid 3 [pid] [tx, 0, 0] k3Symm (k3Waiter pid tx) (emptyState 3)).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k3Actors, k3ExpectedBody]
  | _ => rfl

theorem k3_launch_eq (w : CellWrites) :
    k3Launch w = Protocol.launch (mkEnv k3Symm w)
      (k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)) := by
  unfold k3Launch k3LaunchOf astLaunch
  rw [k3_body_eq]

/-! ## 2. S7 Specification, Safety (`SoundLaunch`, `DRF`, `NoFault`), and Cross-Rank HB -/

/-- Host precondition for repaired T03 K3: `(WORLD_SIZE,)` `symm_flag` is zero-initialized. -/
def K3FreshFlags (s : DistState) : Prop :=
  ∀ r p : Fin 3, r ≠ p → s.cell (flagAddr r.val p.val) = .of .nat 0

/-- S7 AllGather postcondition across all 3 ranks × 3 segments × 2 elements. -/
def K3Result (init s : DistState) : Prop :=
  ∀ dst src : Fin 3, ∀ k : Fin 2,
    s.cell (bufAddr dst.val (src.val * 2 + k.val)) = init.cell (bufAddr src.val (src.val * 2 + k.val))

/-- All remote signal flags equal `SIGNAL_VALUE = 11`. -/
def K3Flags (s : DistState) : Prop :=
  ∀ dst src : Fin 3, dst ≠ src → s.cell (flagAddr dst.val src.val) = .of .nat 11

private theorem k3_acc_buf (a : Agent) (r off : Nat) : AccessibleAt k3Symm a (bufAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k3SymmNames]))⟩

private theorem k3_acc_flag (a : Agent) (r off : Nat) : AccessibleAt k3Symm a (flagAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k3SymmNames]))⟩

private theorem k3_supported (sm wm : Dist.Mode) :
    ∀ a code, k3ExpectedBody sm wm a = some code → SupportedCode k3Symm a code := by
  intro a code hb
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k3ExpectedBody] at hb
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [k3ExpectedBody] at hb; split at hb
          · cases hb; intro ins hm
            simp only [k3SenderCode, List.mem_cons, List.not_mem_nil, or_false] at hm
            rcases hm with rfl | rfl | rfl
            · exact ⟨k3_acc_buf _ _ _, k3_acc_buf _ _ _⟩
            · exact ⟨k3_acc_buf _ _ _, k3_acc_buf _ _ _⟩
            · exact k3_acc_flag _ _ _
          · cases hb
        | cons _ _ => simp [k3ExpectedBody] at hb
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k3ExpectedBody] at hb
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [k3ExpectedBody] at hb; split at hb
            · cases hb; intro ins hm
              simp only [k3WaiterCode, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl; exact k3_acc_flag _ _ _
            · cases hb
          | cons _ _ => simp [k3ExpectedBody] at hb
      | succ _ => simp [k3ExpectedBody] at hb
  | _ => simp [k3ExpectedBody] at hb

private theorem k3_dims (sm wm : Dist.Mode) :
    ∀ a c, (k3ExpectedBody sm wm a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hs hcta
  cases a with
  | cta c' =>
    cases hcta; cases c with | mk r pids =>
      cases pids with
      | nil => simp [k3ExpectedBody] at hs
      | cons pid rest =>
        cases rest with | nil => rfl | cons _ _ => simp [k3ExpectedBody] at hs
  | thread c' g tx =>
    cases hcta; cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k3ExpectedBody] at hs
        | cons pid rest =>
          cases rest with | nil => rfl | cons _ _ => simp [k3ExpectedBody] at hs
      | succ _ => simp [k3ExpectedBody] at hs
  | _ => simp [k3ExpectedBody] at hs

private theorem k3_access_char {sm wm : Dist.Mode} {a : Agent} {e : Event}
    {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k3ExpectedBody sm wm a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    (∃ r pid, r < 3 ∧ pid < 3 ∧ pid ≠ r ∧ a = k3Sender r pid ∧
      ((k = .load ∧ m = .plain ∧ (p = bufAddr r (r * 2) ∨ p = bufAddr r (r * 2 + 1))) ∨
       (k = .store ∧ m = .plain ∧ (p = bufAddr pid (r * 2) ∨ p = bufAddr pid (r * 2 + 1))) ∨
       (k = .store ∧ m = sm ∧ p = flagAddr pid r))) ∨
    (∃ r tx, r < 3 ∧ tx < 3 ∧ tx ≠ r ∧ a = k3Waiter r tx ∧
      k = .load ∧ m = wm ∧ p = flagAddr r tx) := by
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k3ExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : r < 3 ∧ pid < 3 ∧ pid ≠ r
          · simp only [k3ExpectedBody] at hmem; rw [if_pos h] at hmem
            simp only [Option.getD_some, k3SenderCode, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
              Prod.mk.injEq] at hmem
            left; refine ⟨r, pid, h.1, h.2.1, h.2.2, rfl, ?_⟩
            rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
              (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
               rcases hacc with ⟨rfl, rfl, rfl⟩)
            · exact Or.inl ⟨rfl, rfl, Or.inl rfl⟩
            · exact Or.inr (Or.inl ⟨rfl, rfl, Or.inl rfl⟩)
            · exact Or.inl ⟨rfl, rfl, Or.inr rfl⟩
            · exact Or.inr (Or.inl ⟨rfl, rfl, Or.inr rfl⟩)
            · exact Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)
          · simp only [k3ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
        | cons _ _ => simp [k3ExpectedBody, scriptTrace] at hmem
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k3ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r
            · simp only [k3ExpectedBody] at hmem; rw [if_pos h] at hmem
              rcases h with ⟨hr, rfl, htx, hne⟩
              simp only [Option.getD_some, k3WaiterCode, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                Prod.mk.injEq] at hmem
              rcases hmem with ⟨-, rfl⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              rcases hacc with ⟨rfl, rfl, rfl⟩
              exact Or.inr ⟨pid, tx, hr, htx, hne, rfl, rfl, rfl, rfl⟩
            · simp only [k3ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k3ExpectedBody, scriptTrace] at hmem
      | succ _ => simp [k3ExpectedBody, scriptTrace] at hmem
  | _ => simp [k3ExpectedBody, scriptTrace] at hmem

/-- Repaired K3 is race-free across ALL reachable prefixes and ALL schedules (`DRF`). -/
theorem k3_drf (w : CellWrites) (init : DistState) : DRF (k3Launch w) init := by
  rw [k3_launch_eq]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, hnatom, hnhb⟩
  have hsup := k3_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued hsup run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued hsup run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a1).getD []) :=
    (actorIssued_prefix hsup run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec hsup run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a2).getD []) :=
    (actorIssued_prefix hsup run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec hsup run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  rcases k3_access_char hs1 ha1 with
    ⟨r1, p1, hr1, hp1, hne1, rfl, hc1⟩ | ⟨r1, t1, hr1, ht1, hne1, rfl, rfl, rfl, rfl⟩ <;>
  rcases k3_access_char hs2 ha2 with
    ⟨r2, p2, hr2, hp2, hne2, rfl, hc2⟩ | ⟨r2, t2, hr2, ht2, hne2, rfl, rfl, rfl, hp2'⟩
  · -- Sender vs Sender
    have hsame : k3Sender r1 p1 = k3Sender r2 p2 := by
      rcases hc1 with ⟨rfl, rfl, hl1⟩ | ⟨rfl, rfl, hs1'⟩ | ⟨rfl, rfl, rfl⟩ <;>
      rcases hc2 with ⟨rfl, rfl, hl2⟩ | ⟨rfl, rfl, hs2'⟩ | ⟨rfl, rfl, heq⟩
      · simp [AccessKind.writes] at hwr
      · rcases hl1 with rfl | rfl <;> rcases hs2' with heq | heq <;>
          (rw [bufAddr_eq_iff] at heq; rcases heq with ⟨h1, h2⟩; omega)
      · rcases hl1 with rfl | rfl <;> exact absurd heq (bufAddr_ne_flagAddr _ _ _ _)
      · rcases hs1' with rfl | rfl <;> rcases hl2 with heq | heq <;>
          (rw [bufAddr_eq_iff] at heq; rcases heq with ⟨h1, h2⟩; omega)
      · rcases hs1' with rfl | rfl <;> rcases hs2' with heq | heq <;>
          (rw [bufAddr_eq_iff] at heq; rcases heq with ⟨h1, h2⟩;
           first | omega | (have hrEq : r1 = r2 := (by omega); rw [hrEq, h1]))
      · rcases hs1' with rfl | rfl <;> exact absurd heq (bufAddr_ne_flagAddr _ _ _ _)
      · rcases hl2 with heq | heq <;> exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _)
      · rcases hs2' with heq | heq <;> exact absurd heq.symm (bufAddr_ne_flagAddr _ _ _ _)
      · rw [flagAddr_eq_iff] at heq; rcases heq with ⟨rfl, rfl⟩; rfl
    rw [hsame] at hi
    exact hnhb (hb_of_po hij hi hj)
  · -- Sender vs Waiter: only match is on `flagAddr`, where both are `.atomic .sys` -> `Mode.AtomicFor`!
    rcases hc1 with ⟨rfl, rfl, hl1⟩ | ⟨rfl, rfl, hs1'⟩ | ⟨rfl, rfl, heq⟩
    · rcases hl1 with h | h <;> exact absurd (h.symm.trans hp2') (bufAddr_ne_flagAddr _ _ _ _)
    · rcases hs1' with h | h <;> exact absurd (h.symm.trans hp2') (bufAddr_ne_flagAddr _ _ _ _)
    · exact hnatom (by simp [Occurrence.owner, Mode.AtomicFor, Scope.covers])
  · -- Waiter vs Sender: only match is on `flagAddr`, where both are `.atomic .sys` -> `Mode.AtomicFor`!
    rcases hc2 with ⟨rfl, rfl, hl2⟩ | ⟨rfl, rfl, hs2'⟩ | ⟨rfl, rfl, heq⟩
    · rcases hl2 with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _)
    · rcases hs2' with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _)
    · exact hnatom (by simp [Occurrence.owner, Mode.AtomicFor, Scope.covers])
  · -- Waiter vs Waiter: neither writes!
    simp [AccessKind.writes] at hwr

/-- Repaired K3 is fault-free across all reachable schedules from any `K3FreshFlags init`. -/
theorem k3_no_fault (w : CellWrites) (init : DistState) (hfresh : K3FreshFlags init) {cs f}
    (run : Run (k3Launch w) ((k3Launch w).initial init) cs f) :
    ¬ Fault (k3Launch w) f := by
  rw [k3_launch_eq] at run ⊢
  have hsup := k3_supported (.atomic .sys .release) (.atomic .sys .acquire)
  refine protocol_no_fault hsup ?_ run
  intro a p n m hmem
  have hacc : (AccessKind.load, p, m) ∈ (Event.wait (.word p) .eq n m).accesses := by simp [Event.accesses]
  rcases k3_access_char hmem hacc with
    ⟨r, pid, hr, hp, hne, rfl, _⟩ | ⟨r, tx, hr, htx, hne, rfl, -, -, rfl⟩
  · simp [k3Sender, k3ExpectedBody, hr, hp, hne, k3SenderCode, scriptTrace] at hmem
  · refine protocol_nat_cell_preserved hsup
      ⟨0, by rw [hfresh ⟨r, hr⟩ ⟨tx, htx⟩ (fun h => hne (congrArg Fin.val h).symm)]; rfl⟩
      (fun b code hb m' v hm' => by
        cases b with
        | cta c =>
          cases c with | mk rb pids =>
            cases pids with
            | nil => simp [k3ExpectedBody] at hb
            | cons pb rest =>
              cases rest with
              | nil =>
                simp only [k3ExpectedBody] at hb; split at hb
                · cases hb; simp only [k3SenderCode, List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h
                  · cases h
                  · cases h
                  · injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨11, rfl⟩
                · cases hb
              | cons _ _ => simp [k3ExpectedBody] at hb
        | thread c g t =>
          cases c with | mk rb pids =>
            cases g with
            | zero =>
              cases pids with
              | nil => simp [k3ExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k3ExpectedBody] at hb; split at hb
                  · cases hb; simp [k3WaiterCode] at hm'
                  · cases hb
                | cons _ _ => simp [k3ExpectedBody] at hb
            | succ _ => simp [k3ExpectedBody] at hb
        | _ => simp [k3ExpectedBody] at hb)
      (fun b code hb src hm' => by
        cases b with
        | cta c =>
          cases c with | mk rb pids =>
            cases pids with
            | nil => simp [k3ExpectedBody] at hb
            | cons pb rest =>
              cases rest with
              | nil =>
                simp only [k3ExpectedBody] at hb; split at hb
                · cases hb; simp only [k3SenderCode, List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h
                  · injection h with _ hd; exact absurd hd.symm (bufAddr_ne_flagAddr _ _ _ _)
                  · injection h with _ hd; exact absurd hd.symm (bufAddr_ne_flagAddr _ _ _ _)
                  · cases h
                · cases hb
              | cons _ _ => simp [k3ExpectedBody] at hb
        | thread c g t =>
          cases c with | mk rb pids =>
            cases g with
            | zero =>
              cases pids with
              | nil => simp [k3ExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k3ExpectedBody] at hb; split at hb
                  · cases hb; simp [k3WaiterCode] at hm'
                  · cases hb
                | cons _ _ => simp [k3ExpectedBody] at hb
            | succ _ => simp [k3ExpectedBody] at hb
        | _ => simp [k3ExpectedBody] at hb)
      run

/-- **Cross-rank delivery-to-wait HB ordering (zero `CountingEdge`s):**
On every completed schedule of K3, for every `src ≠ dst` and every `k : Fin 2`, sender CTA
`(src, dst)`'s store to `symm_buf[dst, src * 2 + k]` happens-before (`HB`) waiting thread
`(dst, src)`'s acquire wait on `symm_flag[dst, src]` via program order + pure CUDA `ReadsFrom` +
`SyncEdge.hb_of_readsFrom`. -/
theorem k3_hb_delivery_before_wait (w : CellWrites) (init : DistState) (hfresh : K3FreshFlags init)
    {cs f} (run : Run (k3Launch w) ((k3Launch w).initial init) cs f) (done : Complete f)
    (src dst : Fin 3) (hne : src ≠ dst) (k : Fin 2) :
    ∃ i j dS,
      f.history[i]? = some (.issued (k3Sender src.val dst.val)
        ⟨k3Sender src.val dst.val, .access .store (bufAddr dst.val (src.val * 2 + k.val)) .plain, dS⟩) ∧
      f.history[j]? = some (.issued (k3Waiter dst.val src.val)
        ⟨k3Waiter dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire), .noValue⟩) ∧
      HB (k3Launch w) f.history (bufAddr dst.val (src.val * 2 + k.val)) i j := by
  rw [k3_launch_eq] at run ⊢
  have hsup := k3_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hneV : dst.val ≠ src.val := fun h => hne (Fin.ext h.symm)
  have hneV' : src.val ≠ dst.val := fun h => hne (Fin.ext h)
  let aW := k3Waiter dst.val src.val
  let aS := k3Sender src.val dst.val
  have hbodyW : k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aW =
      some (k3WaiterCode (.atomic .sys .acquire) dst.val src.val) := by
    simp [aW, k3Waiter, k3ExpectedBody, dst.isLt, src.isLt, hneV']
  have hcompW := actorIssued_complete hsup run done aW
  have hlenW : (actorIssued aW f.history).length = 1 := by
    have h := congrArg List.length hcompW
    simp [hbodyW, k3WaiterCode, scriptTrace] at h; exact h
  have hscrW : (scriptTrace aW ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aW).getD []))[0]? =
      some (aW, .wait (.word (flagAddr dst.val src.val)) .eq 11 (.atomic .sys .acquire)) := by
    rw [hbodyW]; rfl
  obtain ⟨j, dW, _, hj⟩ := actorIssued_at_pos hsup run (by omega) hscrW
  have hdW : dW = .noValue := by
    cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj); rfl
  subst hdW
  have hneInit : (init.cell (flagAddr dst.val src.val)).readAs .nat ≠ some 11 := by
    rw [hfresh dst src hne.symm]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hltRelW, hRel, _, hclean⟩ :=
    last_write_before_wait hsup run hj hneInit
  -- `aRel` MUST be `aS` and `mRel` MUST be `.atomic .sys .release`!
  have hsRel : (aRel, Event.access .store (flagAddr dst.val src.val) mRel) ∈
      scriptTrace aRel ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aRel).getD []) :=
    (actorIssued_prefix hsup run aRel).subset
      (List.mem_map.mpr ⟨(iRel, _, _), ((actorIssued_spec hsup run aRel).2.2 iRel _ _).mpr hRel, rfl⟩)
  have ⟨haRel, hmRel⟩ : aRel = aS ∧ mRel = .atomic .sys .release := by
    rcases k3_access_char (k := .store) (p := flagAddr dst.val src.val) (m := mRel)
        hsRel (by simp [Event.accesses]) with
      ⟨r1, p1, hr1, hp1, hne1, haEq, hc⟩ | ⟨_, _, _, _, _, _, hk, _, _⟩
    · rcases hc with ⟨hcBad, _⟩ | ⟨_, _, hs'⟩ | ⟨_, hmEq, heq⟩
      · cases hcBad
      · rcases hs' with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _)
      · rw [flagAddr_eq_iff] at heq; rcases heq with ⟨rfl, rfl⟩; exact ⟨haEq, hmEq⟩
    · cases hk
  subst haRel; subst hmRel
  -- Find sender's payload store at position `2 * k.val + 1 < 4` (where release is at position `4`)
  have hbodyS : k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aS =
      some (k3SenderCode (.atomic .sys .release) src.val dst.val) := by
    simp [aS, k3Sender, k3ExpectedBody, src.isLt, dst.isLt, hneV]
  obtain ⟨posRel, hposRelLt, hposRelGet, hposRelScr⟩ := issued_has_script_pos hsup run hRel
  have hposRel4 : posRel = 4 := by
    rw [hbodyS] at hposRelScr
    simp only [Option.getD_some, k3SenderCode, scriptTrace] at hposRelScr
    match posRel with
    | 0 | 2 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq, Event.access.injEq] at hposRelScr
      exact absurd hposRelScr.2.1 (by decide)
    | 1 | 3 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq, Event.access.injEq] at hposRelScr
      exact absurd hposRelScr.2.2.1 (bufAddr_ne_flagAddr _ _ _ _)
    | 4 => rfl
    | n + 5 => simp at hposRelScr
  subst hposRel4
  have hscrStore : (scriptTrace aS ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aS).getD []))[2 * k.val + 1]? =
      some (aS, .access .store (bufAddr dst.val (src.val * 2 + k.val)) .plain) := by
    rw [hbodyS]; fin_cases k <;> rfl
  obtain ⟨iSt, dSt, hgetSt, hhistSt⟩ := actorIssued_at_pos hsup run (by omega) hscrStore
  have hltStRel : iSt < iRel :=
    pairwise_lt_of_getElem? (actorIssued_spec hsup run aS).2.1 (by omega) hgetSt hposRelGet
  have hhb1 : HB (Protocol.launch (mkEnv k3Symm w) (k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      f.history (bufAddr dst.val (src.val * 2 + k.val)) iSt iRel :=
    hb_of_po hltStRel hhistSt hRel
  have hhb2 : HB (Protocol.launch (mkEnv k3Symm w) (k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      f.history (bufAddr dst.val (src.val * 2 + k.val)) iRel j :=
    hb_of_sys_rel_acq hltRelW hRel hj (fun idx x h1 h2 hidx kind mode hacc => by
      cases hw : kind.writes
      · rfl
      · exact False.elim (hclean idx x h1 h2 hidx ⟨kind, mode, hacc, hw⟩))
  exact ⟨iSt, j, dSt, hhistSt, hj, Relation.TransGen.trans hhb1 hhb2⟩

/-! ## 3. All-Schedules Postcondition, Completing Run, and `ImplementsAll ∧ Completes` -/

theorem k3_post (w : CellWrites) (init : DistState) {cs f}
    (run : Run (k3Launch w) ((k3Launch w).initial init) cs f) (done : Complete f) :
    K3Result init f.mem ∧ K3Flags f.mem := by
  rw [k3_launch_eq] at run
  have hsup := k3_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  have hnoSelf : ∀ r : Fin 3, ∀ k : Fin 2, ∀ (idx : Nat) x,
      f.history[idx]? = some x → ¬ writesCell (bufAddr r.val (r.val * 2 + k.val)) x := by
    intro r k idx x hidx ⟨kind, mode, hacc, hw⟩
    obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued hsup run hidx hacc
    have hs : (a, e) ∈ scriptTrace a ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []) :=
      (actorIssued_prefix hsup run a).subset
        (List.mem_map.mpr ⟨(idx, e, d), ((actorIssued_spec hsup run a).2.2 idx e d).mpr hidx, rfl⟩)
    rcases k3_access_char hs ha with ⟨r1, p1, hr1, hp1, hne1, -, hc⟩ | ⟨_, _, _, _, _, _, rfl, _, _⟩
    · rcases hc with ⟨rfl, _⟩ | ⟨rfl, _, hst⟩ | ⟨rfl, _, heq⟩
      · simp [AccessKind.writes] at hw
      · rcases hst with h | h <;> (rw [bufAddr_eq_iff] at h; omega)
      · exact absurd heq (bufAddr_ne_flagAddr _ _ _ _)
    · simp [AccessKind.writes] at hw
  constructor
  · intro dst src k
    by_cases heq : dst = src
    · subst heq; rw [hmem]
      rcases replayMem_cases w init f.history (bufAddr dst.val (dst.val * 2 + k.val)) hsupp with
        ⟨_, hcell⟩ | ⟨idx, _, m, _, _, hidx, _, _⟩
      · exact hcell
      · exact False.elim (hnoSelf dst k idx _ hidx ⟨.store, m, by simp [Occurrence.access, Event.accesses], rfl⟩)
    · have hneV : dst.val ≠ src.val := fun h => heq (Fin.ext h)
      let a := k3Sender src.val dst.val
      have hbodyA : k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a =
          some (k3SenderCode (.atomic .sys .release) src.val dst.val) := by
        simp [a, k3Sender, k3ExpectedBody, src.isLt, dst.isLt, hneV]
      have hlen : (actorIssued a f.history).length = 5 := by
        have h := congrArg List.length (actorIssued_complete hsup run done a)
        simp [hbodyA, k3SenderCode, scriptTrace] at h; exact h
      have hscrL : (scriptTrace a ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))[2 * k.val]? =
          some (a, .access .load (bufAddr src.val (src.val * 2 + k.val)) .plain) := by
        rw [hbodyA]; fin_cases k <;> rfl
      have hscrS : (scriptTrace a ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))[2 * k.val + 1]? =
          some (a, .access .store (bufAddr dst.val (src.val * 2 + k.val)) .plain) := by
        rw [hbodyA]; fin_cases k <;> rfl
      obtain ⟨idxL, dL, hgetL, hhistL⟩ := actorIssued_at_pos hsup run (by omega) hscrL
      obtain ⟨idxS, dS, hgetS, hhistS⟩ := actorIssued_at_pos hsup run (by omega) hscrS
      obtain ⟨hltLS, hnoB⟩ := actorIssued_consecutive_no_between hsup run hgetL hgetS
      have hdL : dL = .noValue := by
        cases protocol_history_supported hsup run _ (List.mem_of_getElem? hhistL); rfl
      subst hdL
      obtain ⟨dst', hEvS, hValS⟩ := protocol_copy_value hsup run hltLS hhistL hhistS hnoB
      have hdst' : dst' = bufAddr dst.val (src.val * 2 + k.val) := by cases hEvS; rfl
      subst hdst'; subst hValS
      have hsrcVal : (replayMem w init (f.history.take idxL)).cell (bufAddr src.val (src.val * 2 + k.val)) =
          init.cell (bufAddr src.val (src.val * 2 + k.val)) := by
        have hs_take : ∀ y ∈ f.history.take idxL, SupportedOcc y := fun y hy => hsupp y (List.mem_of_mem_take hy)
        rcases replayMem_cases w init (f.history.take idxL) (bufAddr src.val (src.val * 2 + k.val)) hs_take with
          ⟨_, hcell⟩ | ⟨iw, _, mw, _, hiwlt, hiw, _, _⟩
        · exact hcell
        · have hiwlt' : iw < idxL := by have := List.length_take_le idxL f.history; omega
          rw [List.getElem?_take_of_lt hiwlt'] at hiw
          exact False.elim (hnoSelf src k iw _ hiw ⟨.store, mw, by simp [Occurrence.access, Event.accesses], rfl⟩)
      rw [hmem]
      rcases replayMem_cases w init f.history (bufAddr dst.val (src.val * 2 + k.val)) hsupp with
        ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hlast, hcellEq, _⟩
      · exact False.elim (hnoW idxS _ hhistS ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩)
      · have hsLast : (alast, Event.access .store (bufAddr dst.val (src.val * 2 + k.val)) mlast) ∈
            scriptTrace alast ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) alast).getD []) :=
          (actorIssued_prefix hsup run alast).subset
            (List.mem_map.mpr ⟨(ilast, _, _), ((actorIssued_spec hsup run alast).2.2 ilast _ _).mpr hlast, rfl⟩)
        have haEq : alast = a := by
          rcases k3_access_char (k := .store) (p := bufAddr dst.val (src.val * 2 + k.val)) (m := mlast)
              hsLast (by simp [Event.accesses]) with
            ⟨r1, p1, hr1, hp1, hne1, rfl, hc⟩ | ⟨_, _, _, _, _, _, hk, _, _⟩
          · rcases hc with ⟨hk, _⟩ | ⟨_, _, hst⟩ | ⟨_, _, heq⟩
            · cases hk
            · rcases hst with h | h <;>
                (rw [bufAddr_eq_iff] at h; rcases h with ⟨h1, h2⟩;
                 first | omega | (have hrEq : r1 = src.val := (by omega); rw [hrEq, ← h1]))
            · exact absurd heq (bufAddr_ne_flagAddr _ _ _ _)
          · cases hk
        subst haEq
        obtain ⟨posL, _, hposLget, hposLscr⟩ := issued_has_script_pos hsup run hlast
        have hposEq : posL = 2 * k.val + 1 := by
          rw [hbodyA] at hposLscr; simp only [Option.getD_some, k3SenderCode, scriptTrace] at hposLscr
          fin_cases k <;> (match posL with
            | 0 | 2 =>
              simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                Prod.mk.injEq, Event.access.injEq] at hposLscr
              exact absurd hposLscr.2.1 (by decide)
            | 1 | 3 =>
              simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                Prod.mk.injEq, Event.access.injEq] at hposLscr
              first
                | rfl
                | (have haddr := hposLscr.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega)
            | 4 =>
              simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                Prod.mk.injEq, Event.access.injEq] at hposLscr
              exact absurd hposLscr.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
            | n + 5 => simp at hposLscr)
        subst hposEq
        rw [hgetS] at hposLget
        injection hposLget with hp; injection hp with _ hp2; injection hp2 with _ hveq; injection hveq with hveq'
        rw [hcellEq, ← hveq', hsrcVal]
  · intro dst src hne
    have hneV : dst.val ≠ src.val := fun h => hne (Fin.ext h)
    let a := k3Sender src.val dst.val
    have hbodyA : k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a =
        some (k3SenderCode (.atomic .sys .release) src.val dst.val) := by
      simp [a, k3Sender, k3ExpectedBody, src.isLt, dst.isLt, hneV]
    have hlen : (actorIssued a f.history).length = 5 := by
      have h := congrArg List.length (actorIssued_complete hsup run done a)
      simp [hbodyA, k3SenderCode, scriptTrace] at h; exact h
    have hscrSig : (scriptTrace a ((k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))[4]? =
        some (a, .access .store (flagAddr dst.val src.val) (.atomic .sys .release)) := by
      rw [hbodyA]; rfl
    obtain ⟨idxSig, dSig, _, hhistSig⟩ := actorIssued_at_pos hsup run (by omega) hscrSig
    rw [hmem]
    rcases replayMem_cases w init f.history (flagAddr dst.val src.val) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hlast, hcellEq, _⟩
    · exact False.elim (hnoW idxSig _ hhistSig ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩)
    · have hval11 := protocol_store_val_pred
        (fun _ q _ val => q.region = bufReg `symm_flag → val = .of .nat 11) hsup
        (fun b code hb q m val hm hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k3ExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k3ExpectedBody] at hb; split at hb
                  · cases hb; simp only [k3SenderCode, List.mem_cons, List.not_mem_nil, or_false] at hm
                    rcases hm with h | h | h
                    · cases h
                    · cases h
                    · injection h with _ hv; injection hv
                  · cases hb
                | cons _ _ => simp [k3ExpectedBody] at hb
          | thread c g t =>
            cases c with | mk rb pids =>
              cases g with
              | zero =>
                cases pids with
                | nil => simp [k3ExpectedBody] at hb
                | cons pb rest =>
                  cases rest with
                  | nil =>
                    simp only [k3ExpectedBody] at hb; split at hb
                    · cases hb; simp [k3WaiterCode] at hm
                    · cases hb
                  | cons _ _ => simp [k3ExpectedBody] at hb
              | succ _ => simp [k3ExpectedBody] at hb
          | _ => simp [k3ExpectedBody] at hb)
        (fun b code hb src' dst' hm _ hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k3ExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k3ExpectedBody] at hb; split at hb
                  · cases hb; simp only [k3SenderCode, List.mem_cons, List.not_mem_nil, or_false] at hm
                    rcases hm with h | h | h
                    · injection h with _ hd; subst hd; exact absurd hreg buf_ne_flag
                    · injection h with _ hd; subst hd; exact absurd hreg buf_ne_flag
                    · cases h
                  · cases hb
                | cons _ _ => simp [k3ExpectedBody] at hb
          | thread c g t =>
            cases c with | mk rb pids =>
              cases g with
              | zero =>
                cases pids with
                | nil => simp [k3ExpectedBody] at hb
                | cons pb rest =>
                  cases rest with
                  | nil =>
                    simp only [k3ExpectedBody] at hb; split at hb
                    · cases hb; simp [k3WaiterCode] at hm
                    · cases hb
                  | cons _ _ => simp [k3ExpectedBody] at hb
              | succ _ => simp [k3ExpectedBody] at hb
          | _ => simp [k3ExpectedBody] at hb)
        run
      rw [hcellEq]
      exact hval11 _ (List.mem_of_getElem? hlast) alast (flagAddr dst.val src.val) mlast vlast rfl rfl

private theorem k3_run_sender (w : CellWrites) (r pid : Nat) {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k3Sender r pid) = some (.ready (k3SenderCode (.atomic .sys .release) r pid)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k3Symm w) (k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k3Sender r pid) none ∧
      t.mem.cell (flagAddr pid r) = .of .nat 11 ∧
      ∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr pid r → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k3Symm w
  let body := k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k3Sender r pid
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_copy (env := env) (body := body) hpc hp hclean (k3_acc_buf a _ _) (k3_acc_buf a _ _)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k3_acc_buf a _ _) (k3_acc_buf a _ _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k3_acc_flag a _ _)
  obtain ⟨_, s4, r4, m4, _, p4, cl4, pc4⟩ :=
    run_finish (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_, ?_, fun q hreg hne => ?_⟩
  · rw [pc4, pc3, pc2, pc1]; simp [a, Function.update_idem]
  · rw [m4, m3]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · have hne1 : bufAddr pid (r * 2) ≠ q := by intro h; subst h; exact buf_ne_flag hreg
    have hne2 : bufAddr pid (r * 2 + 1) ≠ q := by intro h; subst h; exact buf_ne_flag hreg
    rw [m4, m3]; dsimp only [env, mkEnv]
    rw [w.read_other _ _ _ _ hne, m2]; dsimp only [env, mkEnv]
    rw [w.read_other _ _ _ _ hne2.symm, m1]; dsimp only [env, mkEnv]
    rw [w.read_other _ _ _ _ hne1.symm]

private theorem k3_run_waiter (w : CellWrites) (r tx : Nat) {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k3Waiter r tx) = some (.ready (k3WaiterCode (.atomic .sys .acquire) r tx)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hflag : s.mem.cell (flagAddr r tx) = .of .nat 11) :
    ∃ cs t, Run (Protocol.launch (mkEnv k3Symm w) (k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k3Waiter r tx) none ∧
      t.mem = s.mem := by
  let env := mkEnv k3Symm w
  let body := k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k3Waiter r tx
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k3_acc_flag a _ _) (by rw [hflag]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_finish (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1
  refine ⟨_, s2, run_trans r1 r2, p2, cl2, ?_, by rw [m2, m1]⟩
  rw [pc2, pc1]; simp [a, Function.update_idem]

/-- **Main K3 S4 Correctness Theorem:** The AST-derived intra-node K3 launch (`k3Launch w`,
constructed directly from `References.K3AllGatherPush1D.program`) satisfies `ImplementsAll`
against S7 `allGather` + `K3Flags` and `Completes` for every `CellWrites` and every zero-flag
initial state. -/
theorem k3_implementsAll_completes (w : CellWrites) (init : DistState) (hfresh : K3FreshFlags init) :
    ImplementsAll (k3Launch w) init (fun f => K3Result init f.mem ∧ K3Flags f.mem) ∧
    Completes (k3Launch w) init := by
  have hsound : SoundLaunch (k3Launch w) := by
    rw [k3_launch_eq]
    exact protocol_sound k3Symm w _ (k3_dims _ _) (k3_supported _ _)
  have hdrf := k3_drf w init
  -- Constructive completing run: all 6 senders first, then all 6 waiters!
  have hcomp : ∃ cs f, Run (k3Launch w) ((k3Launch w).initial init) cs f ∧ Complete f := by
    rw [k3_launch_eq]
    let env := mkEnv k3Symm w
    let body := k3ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
    let s0 := (Protocol.launch env body).initial init
    have hp0 : s0.pending = [] := rfl
    have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
    have hS0 : ∀ r p, r < 3 → p < 3 → p ≠ r → s0.pc (k3Sender r p) = some (.ready (k3SenderCode (.atomic .sys .release) r p)) := by
      intro r p hr hp hne; simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, k3Sender, hr, hp, hne]
    have hW0 : ∀ r t, r < 3 → t < 3 → t ≠ r → s0.pc (k3Waiter r t) = some (.ready (k3WaiterCode (.atomic .sys .acquire) r t)) := by
      intro r t hr ht hne; simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, k3Waiter, hr, ht, hne]
    obtain ⟨_, s1, r1, p1, cl1, pc1, f1, fr1⟩ := k3_run_sender w 0 1 (hS0 0 1 (by decide) (by decide) (by decide)) hp0 hcl0
    obtain ⟨_, s2, r2, p2, cl2, pc2, f2, fr2⟩ := k3_run_sender w 0 2 (by rw [pc1, Function.update_of_ne (by decide)]; exact hS0 0 2 (by decide) (by decide) (by decide)) p1 cl1
    obtain ⟨_, s3, r3, p3, cl3, pc3, f3, fr3⟩ := k3_run_sender w 1 0 (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hS0 1 0 (by decide) (by decide) (by decide)) p2 cl2
    obtain ⟨_, s4, r4, p4, cl4, pc4, f4, fr4⟩ := k3_run_sender w 1 2 (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hS0 1 2 (by decide) (by decide) (by decide)) p3 cl3
    obtain ⟨_, s5, r5, p5, cl5, pc5, f5, fr5⟩ := k3_run_sender w 2 0 (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hS0 2 0 (by decide) (by decide) (by decide)) p4 cl4
    obtain ⟨_, s6, r6, p6, cl6, pc6, f6, fr6⟩ := k3_run_sender w 2 1 (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hS0 2 1 (by decide) (by decide) (by decide)) p5 cl5
    have hfl10 : s6.mem.cell (flagAddr 1 0) = .of .nat 11 := by
      rw [fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)),
          fr4 _ rfl (flagAddr_ne_of_ne (by decide)), fr3 _ rfl (flagAddr_ne_of_ne (by decide)),
          fr2 _ rfl (flagAddr_ne_of_ne (by decide)), f1]
    have hfl20 : s6.mem.cell (flagAddr 2 0) = .of .nat 11 := by
      rw [fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)),
          fr4 _ rfl (flagAddr_ne_of_ne (by decide)), fr3 _ rfl (flagAddr_ne_of_ne (by decide)), f2]
    have hfl01 : s6.mem.cell (flagAddr 0 1) = .of .nat 11 := by
      rw [fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)),
          fr4 _ rfl (flagAddr_ne_of_ne (by decide)), f3]
    have hfl21 : s6.mem.cell (flagAddr 2 1) = .of .nat 11 := by
      rw [fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)), f4]
    have hfl02 : s6.mem.cell (flagAddr 0 2) = .of .nat 11 := by
      rw [fr6 _ rfl (flagAddr_ne_of_ne (by decide)), f5]
    have hfl12 : s6.mem.cell (flagAddr 1 2) = .of .nat 11 := f6
    have hW6 : ∀ r t, r < 3 → t < 3 → t ≠ r → s6.pc (k3Waiter r t) = some (.ready (k3WaiterCode (.atomic .sys .acquire) r t)) := by
      intro r t hr ht hne
      rw [pc6, Function.update_of_ne (by intro h; cases h), pc5, Function.update_of_ne (by intro h; cases h),
          pc4, Function.update_of_ne (by intro h; cases h), pc3, Function.update_of_ne (by intro h; cases h),
          pc2, Function.update_of_ne (by intro h; cases h), pc1, Function.update_of_ne (by intro h; cases h)]
      exact hW0 r t hr ht hne
    obtain ⟨_, s7, r7, p7, cl7, pc7, m7⟩ := k3_run_waiter w 0 1 (hW6 0 1 (by decide) (by decide) (by decide)) p6 cl6 hfl01
    obtain ⟨_, s8, r8, p8, cl8, pc8, m8⟩ := k3_run_waiter w 0 2 (by rw [pc7, Function.update_of_ne (by decide)]; exact hW6 0 2 (by decide) (by decide) (by decide)) p7 cl7 (m7 ▸ hfl02)
    obtain ⟨_, s9, r9, p9, cl9, pc9, m9⟩ := k3_run_waiter w 1 0 (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide)]; exact hW6 1 0 (by decide) (by decide) (by decide)) p8 cl8 (m8 ▸ m7 ▸ hfl10)
    obtain ⟨_, s10, r10, p10, cl10, pc10, m10⟩ := k3_run_waiter w 1 2 (by rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide)]; exact hW6 1 2 (by decide) (by decide) (by decide)) p9 cl9 (m9 ▸ m8 ▸ m7 ▸ hfl12)
    obtain ⟨_, s11, r11, p11, cl11, pc11, m11⟩ := k3_run_waiter w 2 0 (by rw [pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide)]; exact hW6 2 0 (by decide) (by decide) (by decide)) p10 cl10 (m10 ▸ m9 ▸ m8 ▸ m7 ▸ hfl20)
    obtain ⟨_, s12, r12, p12, cl12, pc12, _⟩ := k3_run_waiter w 2 1 (by rw [pc11, Function.update_of_ne (by decide), pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide)]; exact hW6 2 1 (by decide) (by decide) (by decide)) p11 cl11 (m11 ▸ m10 ▸ m9 ▸ m8 ▸ m7 ▸ hfl21)
    have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
      (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10 (run_trans r11 r12))))))))))
    refine ⟨_, s12, hrun, ?_, by rw [p12]; intro o ho; cases ho⟩
    intro a
    rw [pc12, pc11, pc10, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, Function.update, k3Sender, k3Waiter]
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 3 ∧ pid < 3 ∧ pid ≠ r
            · rcases h with ⟨hr, hp, hne⟩
              interval_cases r <;> interval_cases pid <;>
                first | exact absurd rfl hne | simp [Function.update, k3Sender, k3Waiter]
            · have hneS : ∀ r' p', r' < 3 → p' < 3 → p' ≠ r' → Agent.cta ⟨r, [pid]⟩ ≠ k3Sender r' p' := by
                intro r' p' hr' hp' hne' heq; cases heq; exact h ⟨hr', hp', hne'⟩
              have hneW : ∀ r' t', Agent.cta ⟨r, [pid]⟩ ≠ k3Waiter r' t' := by intro _ _ heq; cases heq
              simp only [Function.update_of_ne (hneW _ _),
                Function.update_of_ne (hneS 2 1 (by decide) (by decide) (by decide)),
                Function.update_of_ne (hneS 2 0 (by decide) (by decide) (by decide)),
                Function.update_of_ne (hneS 1 2 (by decide) (by decide) (by decide)),
                Function.update_of_ne (hneS 1 0 (by decide) (by decide) (by decide)),
                Function.update_of_ne (hneS 0 2 (by decide) (by decide) (by decide)),
                Function.update_of_ne (hneS 0 1 (by decide) (by decide) (by decide))]
              simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, if_neg h]
          | cons _ _ => simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, Function.update, k3Sender, k3Waiter]
    | thread c g tx =>
      cases c with | mk r pids =>
        cases g with
        | zero =>
          cases pids with
          | nil => simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, Function.update, k3Sender, k3Waiter]
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases h : r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r
              · rcases h with ⟨hr, rfl, htx, hne⟩
                interval_cases pid <;> interval_cases tx <;>
                  first | exact absurd rfl hne | simp [Function.update, k3Sender, k3Waiter]
              · have hneW : ∀ r' t', r' < 3 → t' < 3 → t' ≠ r' → Agent.thread ⟨r, [pid]⟩ 0 tx ≠ k3Waiter r' t' := by
                  intro r' t' hr' ht' hne' heq; cases heq; exact h ⟨hr', rfl, ht', hne'⟩
                have hneS : ∀ r' p', Agent.thread ⟨r, [pid]⟩ 0 tx ≠ k3Sender r' p' := by intro _ _ heq; cases heq
                simp only [Function.update_of_ne (hneS _ _),
                  Function.update_of_ne (hneW 2 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneW 2 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneW 1 2 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneW 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneW 0 2 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneW 0 1 (by decide) (by decide) (by decide))]
                simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, if_neg h]
            | cons _ _ => simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, Function.update, k3Sender, k3Waiter]
        | succ _ => simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, Function.update, k3Sender, k3Waiter]
    | _ => simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, Function.update, k3Sender, k3Waiter]
  obtain ⟨cs, f, run, done⟩ := hcomp
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k3_no_fault w init hfresh r⟩,
          fun _ _ r d => k3_post w init r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 4. Concrete Non-Vacuity Witness -/

def witnessInit : DistState where
  numRanks := 3
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `symm_buf then
        if p.offset / 2 = r then .of .int (Int.ofNat (p.offset + 1)) else .of .int 0
      else .of .nat 0
    | _ => .of .nat 0

theorem witness_initial_not_result : ¬ K3Result witnessInit witnessInit := by
  intro h
  have h10 := h 1 0 0
  simp [witnessInit, bufAddr, MemCell.of] at h10

theorem witness_fresh : K3FreshFlags witnessInit := by
  intro r p _; simp [witnessInit, flagAddr, buf_ne_flag.symm]

/-- Concrete 3-rank non-vacuity witness on 6 distinct int32 inputs (`1..6`):
initial state fails `K3Result`, and `k3Launch` completes race-free with exact readback. -/
theorem k3_concrete_witness :
    ¬ K3Result witnessInit witnessInit ∧
    ∃ cs f, Run (k3Launch stdCells) ((k3Launch stdCells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k3Launch stdCells) f.history ∧
      K3Result witnessInit f.mem ∧ K3Flags f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k3_implementsAll_completes stdCells witnessInit witness_fresh
  obtain ⟨hres, hfl⟩ := hpost cs f run done
  exact ⟨witness_initial_not_result, cs, f, run, done, hnr, hres, hfl⟩

/-! ## 5. AST Negative Controls Directly on `K3AllGatherPush1D.program` (One Kind of Change, Every Site) -/

/-- Mutated K3 AST with `scope="sys"` downgraded to `scope="gpu"`. -/
def k3SpecGpu : Program := Program.mutateKwString `scope "sys" "gpu" k3Spec

/-- Mutated K3 AST with `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k3SpecVolatile : Program := Program.mutateKwString `semantics "acquire" "volatile" k3Spec

private theorem k3SpecGpu_valid :
    k3SpecGpu.accepted = Bool.true ∧ k3SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k3SpecVolatile_valid :
    k3SpecVolatile.accepted = Bool.true ∧ k3SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k3_gpu_body_eq :
    astBody k3SpecGpu 3 k3Symm (emptyState 3) k3Actors =
      k3ExpectedBody (.atomic .gpu .release) (.atomic .gpu .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k3Actors, k3ExpectedBody]
          by_cases h : r < 3 ∧ pid < 3 ∧ pid ≠ r
          · rw [if_pos h, if_pos h]
            rcases h with ⟨hr, hp, hne⟩
            have hl : lowerProgramAgent k3SpecGpu r 3 [pid] [0, 0, 0] k3Symm (k3Sender r pid) (emptyState 3) =
                .ok (k3SenderCode (.atomic .gpu .release) r pid) := by
              rw [← k3SenderSymCode_map]
              exact lowerProgramAgent_eq_of_checkSym k3SpecGpu_valid.1 k3SpecGpu_valid.2
                rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound r _)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | decide +kernel)
            change (lowerProgramAgent k3SpecGpu r 3 [pid] [0, 0, 0] k3Symm (k3Sender r pid) (emptyState 3)).toOption = _
            rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [astBody, k3Actors, k3ExpectedBody]
            by_cases h : r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r
            · rw [if_pos h, if_pos h]
              rcases h with ⟨hr, rfl, htx, hne⟩
              have hl : lowerProgramAgent k3SpecGpu pid 3 [pid] [tx, 0, 0] k3Symm (k3Waiter pid tx) (emptyState 3) =
                  .ok (k3WaiterCode (.atomic .gpu .acquire) pid tx) := by
                rw [← k3WaiterSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k3SpecGpu_valid.1 k3SpecGpu_valid.2
                  rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound pid _)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | decide +kernel)
              change (lowerProgramAgent k3SpecGpu pid 3 [pid] [tx, 0, 0] k3Symm (k3Waiter pid tx) (emptyState 3)).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k3Actors, k3ExpectedBody]
  | _ => rfl

private theorem k3_volatile_body_eq :
    astBody k3SpecVolatile 3 k3Symm (emptyState 3) k3Actors =
      k3ExpectedBody (.atomic .sys .release) .plain := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k3Actors, k3ExpectedBody]
          by_cases h : r < 3 ∧ pid < 3 ∧ pid ≠ r
          · rw [if_pos h, if_pos h]
            rcases h with ⟨hr, hp, hne⟩
            have hl : lowerProgramAgent k3SpecVolatile r 3 [pid] [0, 0, 0] k3Symm (k3Sender r pid) (emptyState 3) =
                .ok (k3SenderCode (.atomic .sys .release) r pid) := by
              rw [← k3SenderSymCode_map]
              exact lowerProgramAgent_eq_of_checkSym k3SpecVolatile_valid.1 k3SpecVolatile_valid.2
                rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound r _)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | decide +kernel)
            change (lowerProgramAgent k3SpecVolatile r 3 [pid] [0, 0, 0] k3Symm (k3Sender r pid) (emptyState 3)).toOption = _
            rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => rfl
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [astBody, k3Actors, k3ExpectedBody]
            by_cases h : r < 3 ∧ pid = r ∧ tx < 3 ∧ tx ≠ r
            · rw [if_pos h, if_pos h]
              rcases h with ⟨hr, rfl, htx, hne⟩
              have hl : lowerProgramAgent k3SpecVolatile pid 3 [pid] [tx, 0, 0] k3Symm (k3Waiter pid tx) (emptyState 3) =
                  .ok (k3WaiterCode .plain pid tx) := by
                rw [← k3WaiterSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k3SpecVolatile_valid.1 k3SpecVolatile_valid.2
                  rfl (symmSound_of_symmOfNames k3SymmNames) (noMeta_sound pid _)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | decide +kernel)
              change (lowerProgramAgent k3SpecVolatile pid 3 [pid] [tx, 0, 0] k3Symm (k3Waiter pid tx) (emptyState 3)).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k3Actors, k3ExpectedBody]
  | _ => rfl

/-- Shared helper for K3 negative controls: running sender `(0, 1)` then waiter `(1, 0)` produces
an S4 `DataRace` on `flagAddr 1 0` whenever `(stMode, waitMode)` fails `Mode.AtomicFor` and
`Mode.Pairs` across ranks 0 and 1. -/
private theorem k3_neg_flag_race (sm wm : Dist.Mode) (w : CellWrites) (init : DistState)
    (hnatom : ¬ Mode.AtomicFor (k3Sender 0 1) (k3Waiter 1 0) sm wm)
    (hnpairs : ¬ Mode.Pairs .global (flagAddr 1 0) (k3Sender 0 1) (k3Waiter 1 0) sm wm) :
    ¬ DRF (Protocol.launch (mkEnv k3Symm w) (k3ExpectedBody sm wm)) init := by
  intro hdrf
  let env := mkEnv k3Symm w
  let body := k3ExpectedBody sm wm
  let s0 := (Protocol.launch env body).initial init
  let aS := k3Sender 0 1
  let aW := k3Waiter 1 0
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hpcS : s0.pc aS = some (.ready (k3SenderCode sm 0 1)) := by
    simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, aS, k3Sender]
  obtain ⟨_, s1, r1, m1, h1, p1, cl1, pc1⟩ :=
    run_copy (env := env) (body := body) hpcS hp0 hcl0 (k3_acc_buf aS _ _) (k3_acc_buf aS _ _)
  obtain ⟨_, s2, r2, m2, h2, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k3_acc_buf aS _ _) (k3_acc_buf aS _ _)
  obtain ⟨_, s3, r3, m3, h3, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k3_acc_flag aS _ _)
  have hneWS : aW ≠ aS := by decide
  have hpcW : s3.pc aW = some (.ready (k3WaiterCode wm 1 0)) := by
    rw [pc3, Function.update_of_ne hneWS, pc2, Function.update_of_ne hneWS, pc1, Function.update_of_ne hneWS]
    simp [s0, Launch.initial, Protocol.launch, body, k3ExpectedBody, aW, k3Waiter]
  obtain ⟨_, s4, r4, _, h4, _, _, _⟩ :=
    run_emit_wait (env := env) (body := body) hpcW p3 cl3 (k3_acc_flag aW _ _)
      (by rw [m3]; dsimp only [env, mkEnv]; rw [w.read_same]; rfl)
  have hrun := run_trans (run_trans (run_trans r1 r2) r3) r4
  have hhist : s4.history =
      [.segment aS ∅ ∅, .issued aS ⟨aS, .access .load (bufAddr 0 0) .plain, .noValue⟩,
       .segment aS ∅ ∅, .issued aS ⟨aS, .access .store (bufAddr 1 0) .plain, .store (s0.mem.cell (bufAddr 0 0))⟩,
       .segment aS ∅ ∅, .issued aS ⟨aS, .access .load (bufAddr 0 1) .plain, .noValue⟩,
       .segment aS ∅ ∅, .issued aS ⟨aS, .access .store (bufAddr 1 1) .plain, .store (s1.mem.cell (bufAddr 0 1))⟩,
       .segment aS ∅ ∅, .issued aS ⟨aS, .access .store (flagAddr 1 0) sm, .store (.of .nat 11)⟩,
       .segment aW ∅ ∅, .issued aW ⟨aW, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩] := by
    rw [h4, h3, h2, h1]; rfl
  apply hdrf _ _ hrun
  refine ⟨9, 11,
    .issued aS ⟨aS, .access .store (flagAddr 1 0) sm, .store (.of .nat 11)⟩,
    .issued aW ⟨aW, .wait (.word (flagAddr 1 0)) .eq 11 wm, .noValue⟩,
    flagAddr 1 0, .store, .load, sm, wm, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hnatom, ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s4.history, SupportedOcc x := protocol_history_supported (k3_supported sm wm) hrun
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i ≤ 9)
    (fun i j x y _ hx hy hprog hi => by
      rw [hhist] at hx hy
      have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨ i = 8 ∨ i = 9 := by omega
      rcases hi' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        match j with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => omega
        | 10 | 11 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
          simp [Occurrence.program?] at hprog
          exact absurd hprog.symm hneWS
        | n + 12 => simp at hy))
    (fun i j a1 a2 q m1 m2 v1 n2 _ hi hj hpairs hile => by
      rw [hhist] at hi hj
      match j with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => omega
      | 10 => simp at hj
      | 11 =>
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
          Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hj
        rcases hj with ⟨rfl, -, ⟨rfl, -, -, rfl⟩, -⟩
        have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨ i = 8 ∨ i = 9 := by omega
        rcases hi' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals (
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Occurrence.issued.injEq, Emission.mk.injEq, Event.access.injEq] at hi
          try (cases hi; done)
          try (exact absurd hi.2.2.1.1 (by decide))
          try (exact absurd hi.2.2.1.2.1 (bufAddr_ne_flagAddr _ _ _ _)))
        rcases hi with ⟨rfl, -, ⟨-, -, rfl⟩, -⟩
        exact absurd hpairs hnpairs
      | n + 12 => simp at hj)
    9 11 hhb (by omega)
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` directly in `K3AllGatherPush1D.program`):**
Mutating `"sys"` to `"gpu"` in the elaborated K3 AST breaks cross-rank `DRF` (`¬ DRF`). -/
theorem k3_neg_scope_gpu (w : CellWrites) (init : DistState) :
    ¬ DRF (k3LaunchOf k3SpecGpu w) init := by
  unfold k3LaunchOf astLaunch
  rw [k3_gpu_body_eq]
  exact k3_neg_flag_race (.atomic .gpu .release) (.atomic .gpu .acquire) w init
    (by simp [Mode.AtomicFor, Scope.covers, k3Sender, k3Waiter, Agent.rankOf])
    (by simp [Mode.Pairs, Scope.covers, k3Sender, k3Waiter, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K3AllGatherPush1D.program`):**
Mutating `"acquire"` to `"volatile"` in the elaborated K3 AST lowers `T.wait_eq` to a W1 `.plain`
poll, breaking `DRF` (`¬ DRF`). -/
theorem k3_neg_volatile_wait (w : CellWrites) (init : DistState) :
    ¬ DRF (k3LaunchOf k3SpecVolatile w) init := by
  unfold k3LaunchOf astLaunch
  rw [k3_volatile_body_eq]
  exact k3_neg_flag_race (.atomic .sys .release) .plain w init
    (by simp [Mode.AtomicFor]) (by simp [Mode.Pairs])

#axiomsClean k3Spec_valid
#axiomsClean k3_barriers_lower
#axiomsClean k3_inactive_wait_thread_empty
#axiomsClean k3_body_eq
#axiomsClean k3_drf
#axiomsClean k3_no_fault
#axiomsClean k3_hb_delivery_before_wait
#axiomsClean k3_post
#axiomsClean k3_implementsAll_completes
#axiomsClean k3_concrete_witness
#axiomsClean k3_neg_scope_gpu
#axiomsClean k3_neg_volatile_wait

/--
info: Trust assumptions used by k3_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k3_implementsAll_completes
/--
info: Trust assumptions used by k3_hb_delivery_before_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k3_hb_delivery_before_wait
/--
info: Trust assumptions used by k3_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k3_neg_scope_gpu

end VeriTile.Bench.TileScaleTutorials.T03.K3Correct
