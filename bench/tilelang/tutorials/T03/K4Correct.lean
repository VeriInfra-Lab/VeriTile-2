import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T03.References.K4AllGatherPush2D
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 03 (K4) — Intra-Node / Logical-Node 2D Push-Relay AllGather S4 Proof (#2587 Part 2)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`), explicit 2-hop relay
`HB` (Hop-1 store → Hop-1 release → Hop-2 acquire wait → Hop-2 relay load, zero `CountingEdge`s),
and completion (`Completes`) on the elaborated `tilescale { ... }` quotation
`References.K4AllGatherPush2D.program` (a project-authored port targeting TileScale `71e71457`;
the pinned upstream TileScale tree has no such tutorial), lowered through the bench-local AST
lowerer in `Common.lean` reusing `#2595`/`#2655`'s argument, expression, and row lowerers
(not `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or `wait_eq`).

## Scope disclosure (E-TS1)
- **Project-authored port & bench-local AST lowering:** `References.K4AllGatherPush2D.program`
  is a project-authored port of repaired T03 K4 lowered via `Common.lean` (`T.sync_threads` emits
  no runtime instruction under A5(a) CTA abstraction while verified via `TileLangSync.blockBarrier`;
  sender/relay CTAs run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64).
- **Intra-node / logical-node 2D only (E-TS1):** TileScale `71e71457` provides single-node
  multi-GPU CUDA IPC/VMM peer operations (`reach := .global`). Physical multi-node RDMA/NVSHMEM
  is outside TileScale scope; here the reduced instance `NNODES = 2`, `WORLD_SIZE = 4` (`2 × 2`
  logical nodes of `LOCAL_WORLD_SIZE = 2` ranks each) exercises the complete 2D push-relay
  algorithm including all 4 Hop-1 cross-logical-node transfers, all 4 intra-node direct transfers,
  all 4 Hop-2 relays, and all 12 waiting threads.
- **`dtype` specialization:** the factory parameter `dtype` of `all_gather_push_2d_kernel` is
  specialized to `"int32"` so `ScaleArgs.ofProgram` admits the tensor declarations directly
  (the 6 admitted `Params.DType` values do not include `int8`).
- **Actor representation:** 12 sender/relay CTAs `.cta ⟨r, [pid]⟩` (`pid ≠ r`) and 12 waiting
  threads `.thread ⟨r, [r]⟩ 0 tx` (`tx < 4, tx ≠ r`), each lowered directly from
  `K4AllGatherPush2D.program`. All 4 `T.sync_threads()` sites are verified via `Statement.syncOp`
  + signed `TileLangSync.blockBarrier`.
- **AST negative controls directly on `K4AllGatherPush2D.program` (one kind of change, applied to
  every matching site):**
  1. `k4_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` directly in `k4Spec` yields
     a reachable S4 **2-hop relay payload `DataRace`** on `symm_buf[0, 4]` (`¬ DRF`).
  2. `k4_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"` directly
     in `k4Spec` yields a reachable S4 **2-hop relay payload `DataRace`** on `symm_buf[0, 4]` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T03.K4Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T03.References

/-! ## 1. AST Specialization, 2×2 Actors, and Source-to-Launch Correspondence -/

def bufAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_buf, off⟩
def flagAddr (r off : Nat) : Addr := ⟨.global r, bufReg `symm_flag, off⟩

def k4SymmNames : List Name := [`symm_buf, `symm_flag]

def k4Symm : RegionName → Bool := symmOfNames k4SymmNames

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

def k4Spec? : Except String Program :=
  K4AllGatherPush2D.program.bind
    [(`NNODES, .integer 2), (`WORLD_SIZE, .integer 4), (`ELEMS_PER_RANK, .integer 2),
     (`SIGNAL_VALUE, .integer 11), (`THREADS, .integer 128), (`dtype, .string "int32")]

def k4Spec : Program := k4Spec?.toOption.getD K4AllGatherPush2D.program

theorem k4Spec_valid :
    k4Spec? = .ok k4Spec ∧
    k4Spec.accepted = Bool.true ∧
    k4Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- All 4 `T.sync_threads()` barriers extracted from verbatim `K4AllGatherPush2D.program` lower
via `Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
theorem k4_barriers_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarriers K4AllGatherPush2D.program).map (fun s => lowerBlockBarrierStmt s x) =
      [expected, expected, expected, expected] := by
  have hbar : extractBarriers K4AllGatherPush2D.program =
      [.invoke `T.sync_threads [], .invoke `T.sync_threads [],
       .invoke `T.sync_threads [], .invoke `T.sync_threads []] := rfl
  rw [hbar]
  simp only [List.map_cons, List.map_nil, syncThreads_lower_tilelangSync x hi he ht hw]

def k4Cta (r pid : Nat) : Agent := .cta ⟨r, [pid]⟩
def k4Waiter (r tx : Nat) : Agent := .thread ⟨r, [r]⟩ 0 tx

/-- Active actor coordinate map for K4 (2×2): 12 sender/relay CTAs (`pid ≠ r`) + 12 waiters (`tx ≠ r`). -/
def k4Actors : Agent → Option (Nat × List Nat × List Nat)
  | .cta ⟨r, [pid]⟩ => if r < 4 ∧ pid < 4 ∧ pid ≠ r then some (r, [pid], [0, 0, 0]) else none
  | .thread ⟨r, [pid]⟩ 0 tx =>
      if r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r then some (r, [r], [tx, 0, 0]) else none
  | _ => none

def k4LaunchOf (p : Program) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch p 4 k4Symm (emptyState 4) k4Actors w

abbrev k4Launch (w : CellWrites) : Launch (List Protocol.Instr) := k4LaunchOf k4Spec w

/-- Destination peer and source segment for each active CTA `(r, pid)` (`pid ≠ r`) in 2×2 K4. -/
def k4Peer (r pid : Nat) : Nat :=
  if pid % 2 = r % 2 then (pid / 2) * 2 + r % 2 else (r / 2) * 2 + pid % 2

def k4Seg (r pid : Nat) : Nat :=
  if pid % 2 = r % 2 then r else (pid / 2) * 2 + r % 2

def k4IsRelay (r pid : Nat) : Bool :=
  decide (pid % 2 ≠ r % 2 ∧ pid / 2 ≠ r / 2)

/-- Symbolic lowered instruction stream for each active CTA `(r, pid)` (`pid ≠ r`). -/
def k4CtaSymCode (sm wm : Dist.Mode) (r pid : Nat) : List SymInstr :=
  let peer := k4Peer r pid
  let seg := k4Seg r pid
  let push :=
    [.copy ⟨.global r, `symm_buf, seg * 2⟩ ⟨.global peer, `symm_buf, seg * 2⟩,
     .copy ⟨.global r, `symm_buf, seg * 2 + 1⟩ ⟨.global peer, `symm_buf, seg * 2 + 1⟩,
     .store ⟨.global peer, `symm_flag, seg⟩ sm (.of .nat 11)]
  if k4IsRelay r pid then
    .waitEq ⟨.global r, `symm_flag, seg⟩ 11 wm :: push
  else push

def k4WaiterSymCode (wm : Dist.Mode) (r tx : Nat) : List SymInstr :=
  [.waitEq ⟨.global r, `symm_flag, tx⟩ 11 wm]

/-- Lowered instruction stream for each active CTA `(r, pid)` (`pid ≠ r`). -/
def k4CtaCode (sm wm : Dist.Mode) (r pid : Nat) : List Protocol.Instr :=
  let peer := k4Peer r pid
  let seg := k4Seg r pid
  let push :=
    [.copy (bufAddr r (seg * 2)) (bufAddr peer (seg * 2)),
     .copy (bufAddr r (seg * 2 + 1)) (bufAddr peer (seg * 2 + 1)),
     .emit (.access .store (flagAddr peer seg) sm) (.store (.of .nat 11))]
  if k4IsRelay r pid then
    .emit (.wait (.word (flagAddr r seg)) .eq 11 wm) .noValue :: push
  else push

def k4WaiterCode (wm : Dist.Mode) (r tx : Nat) : List Protocol.Instr :=
  [.emit (.wait (.word (flagAddr r tx)) .eq 11 wm) .noValue]

private theorem k4CtaSymCode_map (sm wm : Dist.Mode) (r pid : Nat) :
    (k4CtaSymCode sm wm r pid).map SymInstr.toInstr = k4CtaCode sm wm r pid := by
  unfold k4CtaSymCode k4CtaCode
  split <;> rfl

private theorem k4WaiterSymCode_map (wm : Dist.Mode) (r tx : Nat) :
    (k4WaiterSymCode wm r tx).map SymInstr.toInstr = k4WaiterCode wm r tx := rfl

def k4ExpectedBody (sm wm : Dist.Mode) : Agent → Option (List Protocol.Instr)
  | .cta ⟨r, [pid]⟩ => if r < 4 ∧ pid < 4 ∧ pid ≠ r then some (k4CtaCode sm wm r pid) else none
  | .thread ⟨r, [pid]⟩ 0 tx =>
      if r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r then some (k4WaiterCode wm r tx) else none
  | _ => none

private theorem k4_lower_cta_table :
    ∀ r pid : Fin 4, pid.val ≠ r.val →
      lowerProgramAgent k4Spec r.val 4 [pid.val] [0, 0, 0] k4Symm (k4Cta r.val pid.val) (emptyState 4) =
        .ok (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) := by
  intro r pid hne
  rw [← k4CtaSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k4Spec_valid.2.1 k4Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases pid <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> first | exact absurd rfl hne | decide +kernel)

private theorem k4_lower_waiter_table :
    ∀ r tx : Fin 4, tx.val ≠ r.val →
      lowerProgramAgent k4Spec r.val 4 [r.val] [tx.val, 0, 0] k4Symm (k4Waiter r.val tx.val) (emptyState 4) =
        .ok (k4WaiterCode (.atomic .sys .acquire) r.val tx.val) := by
  intro r tx hne
  rw [← k4WaiterSymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k4Spec_valid.2.1 k4Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> fin_cases tx <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases tx <;> first | exact absurd rfl hne | decide +kernel)

/-- Verify inactive waiting thread `tx = r` lowers to `[]` directly from `k4Spec`. -/
theorem k4_inactive_wait_thread_empty :
    ∀ r : Fin 4,
      lowerProgramAgent k4Spec r.val 4 [r.val] [r.val, 0, 0] k4Symm (k4Waiter r.val r.val) (emptyState 4) =
        .ok [] := by
  intro r
  exact lowerProgramAgent_eq_of_checkSym (expected := []) k4Spec_valid.2.1 k4Spec_valid.2.2
    rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound r.val _)
    (by fin_cases r <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for 2×2 K4: `astBody` lowered directly from
`K4AllGatherPush2D.program` equals `k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)`. -/
theorem k4_body_eq :
    astBody k4Spec 4 k4Symm (emptyState 4) k4Actors =
      k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k4Actors, k4ExpectedBody]
          by_cases h : r < 4 ∧ pid < 4 ∧ pid ≠ r
          · rw [if_pos h, if_pos h]
            have hl := k4_lower_cta_table ⟨r, h.1⟩ ⟨pid, h.2.1⟩ h.2.2
            change (lowerProgramAgent k4Spec r 4 [pid] [0, 0, 0] k4Symm (k4Cta r pid) (emptyState 4)).toOption = _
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
            simp only [astBody, k4Actors, k4ExpectedBody]
            by_cases h : r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r
            · rw [if_pos h, if_pos h]
              rcases h with ⟨hr, rfl, htx, hne⟩
              have hl := k4_lower_waiter_table ⟨pid, hr⟩ ⟨tx, htx⟩ hne
              change (lowerProgramAgent k4Spec pid 4 [pid] [tx, 0, 0] k4Symm (k4Waiter pid tx) (emptyState 4)).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k4Actors, k4ExpectedBody]
  | _ => rfl

theorem k4_launch_eq (w : CellWrites) :
    k4Launch w = Protocol.launch (mkEnv k4Symm w)
      (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)) := by
  unfold k4Launch k4LaunchOf astLaunch
  rw [k4_body_eq]

/-! ## 2. Specification, Supportedness, and 2-Hop Relay HB -/

/-- Host precondition for repaired T03 K4: `(WORLD_SIZE,)` `symm_flag` is zero-initialized. -/
def K4FreshFlags (s : DistState) : Prop :=
  ∀ r p : Fin 4, r ≠ p → s.cell (flagAddr r.val p.val) = .of .nat 0

/-- AllGather postcondition across all 4 ranks × 4 segments × 2 elements (including all 4
diagonal 2-hop relayed segments!). -/
def K4Result (init s : DistState) : Prop :=
  ∀ dst src : Fin 4, ∀ k : Fin 2,
    s.cell (bufAddr dst.val (src.val * 2 + k.val)) = init.cell (bufAddr src.val (src.val * 2 + k.val))

/-- All 4 × 3 remote signal flags equal `SIGNAL_VALUE = 11`. -/
def K4Flags (s : DistState) : Prop :=
  ∀ dst src : Fin 4, dst ≠ src → s.cell (flagAddr dst.val src.val) = .of .nat 11

private theorem k4_acc_buf (a : Agent) (r off : Nat) : AccessibleAt k4Symm a (bufAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k4SymmNames]))⟩

private theorem k4_acc_flag (a : Agent) (r off : Nat) : AccessibleAt k4Symm a (flagAddr r off) :=
  ⟨trivial, Or.inr (symmOfNames_mem (by simp [k4SymmNames]))⟩

private theorem k4_supported (sm wm : Dist.Mode) :
    ∀ a code, k4ExpectedBody sm wm a = some code → SupportedCode k4Symm a code := by
  intro a code hb
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k4ExpectedBody] at hb
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [k4ExpectedBody] at hb; split at hb
          · cases hb; intro ins hm
            unfold k4CtaCode at hm; split at hm
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl | rfl
              · exact k4_acc_flag _ _ _
              · exact ⟨k4_acc_buf _ _ _, k4_acc_buf _ _ _⟩
              · exact ⟨k4_acc_buf _ _ _, k4_acc_buf _ _ _⟩
              · exact k4_acc_flag _ _ _
            · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl
              · exact ⟨k4_acc_buf _ _ _, k4_acc_buf _ _ _⟩
              · exact ⟨k4_acc_buf _ _ _, k4_acc_buf _ _ _⟩
              · exact k4_acc_flag _ _ _
          · cases hb
        | cons _ _ => simp [k4ExpectedBody] at hb
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k4ExpectedBody] at hb
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [k4ExpectedBody] at hb; split at hb
            · cases hb; intro ins hm
              simp only [k4WaiterCode, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl; exact k4_acc_flag _ _ _
            · cases hb
          | cons _ _ => simp [k4ExpectedBody] at hb
      | succ _ => simp [k4ExpectedBody] at hb
  | _ => simp [k4ExpectedBody] at hb

private theorem k4_dims (sm wm : Dist.Mode) :
    ∀ a c, (k4ExpectedBody sm wm a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hs hcta
  cases a with
  | cta c' =>
    cases hcta; cases c with | mk r pids =>
      cases pids with
      | nil => simp [k4ExpectedBody] at hs
      | cons pid rest => cases rest with | nil => rfl | cons _ _ => simp [k4ExpectedBody] at hs
  | thread c' g tx =>
    cases hcta; cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k4ExpectedBody] at hs
        | cons pid rest => cases rest with | nil => rfl | cons _ _ => simp [k4ExpectedBody] at hs
      | succ _ => simp [k4ExpectedBody] at hs
  | _ => simp [k4ExpectedBody] at hs

/-- Every CTA `(r, pid)` (`pid ≠ r`) writes a UNIQUE `(peer, seg)` pair with `peer ≠ seg`! -/
private theorem k4_peer_seg_unique :
    ∀ r1 p1 r2 p2 : Fin 4, p1 ≠ r1 → p2 ≠ r2 →
      k4Peer r1.val p1.val = k4Peer r2.val p2.val →
      k4Seg r1.val p1.val = k4Seg r2.val p2.val →
      r1 = r2 ∧ p1 = p2 := by
  intro r1 p1 r2 p2 h1 h2 hp hs
  fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;>
    simp [k4Peer, k4Seg] at h1 h2 hp hs ⊢

private theorem k4_peer_ne_seg :
    ∀ r p : Fin 4, p ≠ r → k4Peer r.val p.val ≠ k4Seg r.val p.val := by
  intro r p hne; fin_cases r <;> fin_cases p <;> simp [k4Peer, k4Seg] at hne ⊢

/-- Exact characterization of EVERY access in `k4ExpectedBody`. -/
private theorem k4_access_char {sm wm : Dist.Mode} {a : Agent} {e : Event}
    {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k4ExpectedBody sm wm a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    (∃ r pid : Fin 4, pid ≠ r ∧ a = k4Cta r.val pid.val ∧
      let peer := k4Peer r.val pid.val
      let seg := k4Seg r.val pid.val
      ((k4IsRelay r.val pid.val = Bool.true ∧ k = .load ∧ m = wm ∧ p = flagAddr r.val seg) ∨
       (k = .load ∧ m = .plain ∧ (p = bufAddr r.val (seg * 2) ∨ p = bufAddr r.val (seg * 2 + 1))) ∨
       (k = .store ∧ m = .plain ∧ (p = bufAddr peer (seg * 2) ∨ p = bufAddr peer (seg * 2 + 1))) ∨
       (k = .store ∧ m = sm ∧ p = flagAddr peer seg))) ∨
    (∃ r tx : Fin 4, tx ≠ r ∧ a = k4Waiter r.val tx.val ∧
      k = .load ∧ m = wm ∧ p = flagAddr r.val tx.val) := by
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k4ExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : r < 4 ∧ pid < 4 ∧ pid ≠ r
          · simp only [k4ExpectedBody] at hmem; rw [if_pos h] at hmem
            simp only [Option.getD_some] at hmem
            left; refine ⟨⟨r, h.1⟩, ⟨pid, h.2.1⟩, fun heq => h.2.2 (congrArg Fin.val heq), rfl, ?_⟩
            unfold k4CtaCode at hmem
            cases hrel : k4IsRelay r pid
            · simp only [hrel, Bool.false_eq_true, ↓reduceIte, scriptTrace, List.mem_cons,
                List.not_mem_nil, or_false, Prod.mk.injEq] at hmem
              rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
                 rcases hacc with ⟨rfl, rfl, rfl⟩)
              · exact Or.inr (Or.inl ⟨rfl, rfl, Or.inl rfl⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl rfl⟩))
              · exact Or.inr (Or.inl ⟨rfl, rfl, Or.inr rfl⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr rfl⟩))
              · exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩))
            · simp only [hrel, ↓reduceIte, scriptTrace, List.mem_cons,
                List.not_mem_nil, or_false, Prod.mk.injEq] at hmem
              rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
                 rcases hacc with ⟨rfl, rfl, rfl⟩)
              · exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
              · exact Or.inr (Or.inl ⟨rfl, rfl, Or.inl rfl⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl rfl⟩))
              · exact Or.inr (Or.inl ⟨rfl, rfl, Or.inr rfl⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr rfl⟩))
              · exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩))
          · simp only [k4ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
        | cons _ _ => simp [k4ExpectedBody, scriptTrace] at hmem
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k4ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r
            · simp only [k4ExpectedBody] at hmem; rw [if_pos h] at hmem
              rcases h with ⟨hr, rfl, htx, hne⟩
              simp only [Option.getD_some, k4WaiterCode, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                Prod.mk.injEq] at hmem
              rcases hmem with ⟨-, rfl⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              rcases hacc with ⟨rfl, rfl, rfl⟩
              exact Or.inr ⟨⟨pid, hr⟩, ⟨tx, htx⟩, fun heq => hne (congrArg Fin.val heq), rfl, rfl, rfl, rfl⟩
            · simp only [k4ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k4ExpectedBody, scriptTrace] at hmem
      | succ _ => simp [k4ExpectedBody, scriptTrace] at hmem
  | _ => simp [k4ExpectedBody, scriptTrace] at hmem

/-- **Core 2-Hop Relay HB Lemma (zero `CountingEdge`s):**
Whenever a Hop-2 Relay CTA `(mid, pid)` (`k4IsRelay mid pid = true`) issues its plain load of
`bufAddr mid (seg * 2 + lane)` (at index `jLd`), the unique Hop-1 CTA `(seg, mid)` already stored
`bufAddr mid (seg * 2 + lane)` at some `iSt < jLd` with `HB ... iSt jLd` via Hop-1's release of
`flagAddr mid seg = 11` and Hop-2's acquire wait on `flagAddr mid seg == 11`! -/
private theorem k4_hop1_hb_before_hop2_load {w : CellWrites} {init : DistState} (hfresh : K4FreshFlags init)
    {cs f} (run : Run (Protocol.launch (mkEnv k4Symm w)
        (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k4Symm w)
        (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {mid pid : Fin 4} (hrel : k4IsRelay mid.val pid.val = Bool.true)
    {lane : Fin 2} {jLd : Nat} {dLd : AccessValue}
    (hjLd : f.history[jLd]? = some (.issued (k4Cta mid.val pid.val)
      ⟨k4Cta mid.val pid.val, .access .load (bufAddr mid.val (k4Seg mid.val pid.val * 2 + lane.val)) .plain, dLd⟩)) :
    let seg := k4Seg mid.val pid.val
    let aH1 := k4Cta seg mid.val
    ∃ iSt dSt,
      f.history[iSt]? = some (.issued aH1
        ⟨aH1, .access .store (bufAddr mid.val (seg * 2 + lane.val)) .plain, dSt⟩) ∧
      (actorIssued aH1 f.history)[2 * lane.val + 1]? =
        some (iSt, .access .store (bufAddr mid.val (seg * 2 + lane.val)) .plain, dSt) ∧
      iSt < jLd ∧
      HB (Protocol.launch (mkEnv k4Symm w) (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
        f.history (bufAddr mid.val (seg * 2 + lane.val)) iSt jLd := by
  have hsup := k4_supported (.atomic .sys .release) (.atomic .sys .acquire)
  let body := k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let seg := k4Seg mid.val pid.val
  have hsegLt : seg < 4 := by dsimp [seg]; fin_cases mid <;> fin_cases pid <;> simp [k4Seg] at hrel ⊢
  have hsegNeMid : seg ≠ mid.val := by dsimp [seg]; fin_cases mid <;> fin_cases pid <;> simp [k4Seg, k4IsRelay] at hrel ⊢
  have hpidNeMid : pid.val ≠ mid.val := by fin_cases mid <;> fin_cases pid <;> simp [k4IsRelay] at hrel ⊢
  have hH1Peer : k4Peer seg mid.val = mid.val := by dsimp [seg]; fin_cases mid <;> fin_cases pid <;> simp [k4Peer, k4Seg, k4IsRelay] at hrel ⊢
  have hH1Seg : k4Seg seg mid.val = seg := by dsimp [seg]; fin_cases mid <;> fin_cases pid <;> simp [k4Seg, k4IsRelay] at hrel ⊢
  have hH1NotRelay : k4IsRelay seg mid.val = Bool.false := by dsimp [seg]; fin_cases mid <;> fin_cases pid <;> simp [k4Seg, k4IsRelay] at hrel ⊢
  let aH2 := k4Cta mid.val pid.val
  let aH1 := k4Cta seg mid.val
  have hbdH2 : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k4Cta mid.val pid.val) =
      some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) mid.val pid.val) := by
    simp [k4ExpectedBody, k4Cta, mid.isLt, pid.isLt, hpidNeMid]
  have hbdH1 : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k4Cta seg mid.val) =
      some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) seg mid.val) := by
    simp [k4ExpectedBody, k4Cta, hsegLt, mid.isLt, Ne.symm hsegNeMid]
  -- Hop-2 wait is at script position 0, and load is at position `2 * lane + 1`!
  obtain ⟨posLd, hposLdLt, hgetLd, hscrLd⟩ := issued_has_script_pos hsup run hjLd
  have hposLdPos : 0 < posLd := by
    rw [hbdH2] at hscrLd
    simp only [Option.getD_some, k4CtaCode, hrel, ↓reduceIte, scriptTrace] at hscrLd
    cases posLd with
    | zero => simp at hscrLd
    | succ _ => omega
  have hscrW : (scriptTrace aH2 ((body aH2).getD []))[0]? =
      some (aH2, .wait (.word (flagAddr mid.val seg)) .eq 11 (.atomic .sys .acquire)) := by
    dsimp only [body, aH2]; rw [hbdH2]; simp [k4CtaCode, hrel, scriptTrace, seg]
  obtain ⟨jW, dW, hgetW, hjW⟩ := actorIssued_at_pos hsup run (Nat.lt_trans hposLdPos hposLdLt) hscrW
  have hdW : dW = .noValue := by
    cases protocol_history_supported hsup run _ (List.mem_of_getElem? hjW); rfl
  subst hdW
  have hltWLd : jW < jLd :=
    pairwise_lt_of_getElem? (actorIssued_spec hsup run aH2).2.1 hposLdPos hgetW hgetLd
  have hhbWLd : HB (Protocol.launch (mkEnv k4Symm w) body) f.history (bufAddr mid.val (seg * 2 + lane.val)) jW jLd :=
    hb_of_po hltWLd hjW hjLd
  -- Last write before wait `hjW` on `flagAddr mid seg` MUST be Hop-1 CTA `aH1`!
  have hneInit : (init.cell (flagAddr mid.val seg)).readAs .nat ≠ some 11 := by
    rw [hfresh mid ⟨seg, hsegLt⟩ (fun h => hsegNeMid (congrArg Fin.val h).symm)]; decide
  obtain ⟨iRel, aRel, mRel, vRel, hltRelW, hRel, _, hclean⟩ :=
    last_write_before_wait hsup run hjW hneInit
  have hsRel : (aRel, Event.access .store (flagAddr mid.val seg) mRel) ∈ scriptTrace aRel ((body aRel).getD []) :=
    (actorIssued_prefix hsup run aRel).subset
      (List.mem_map.mpr ⟨(iRel, _, _), ((actorIssued_spec hsup run aRel).2.2 iRel _ _).mpr hRel, rfl⟩)
  have ⟨haRel, hmRel⟩ : aRel = aH1 ∧ mRel = .atomic .sys .release := by
    rcases k4_access_char (k := .store) (p := flagAddr mid.val seg) (m := mRel)
        hsRel (by simp [Event.accesses]) with
      ⟨r1, p1, hne1, haEq, hc⟩ | ⟨_, _, _, _, hk, _, _⟩
    · rcases hc with ⟨_, hk, _⟩ | ⟨hk, _⟩ | ⟨_, _, hbuf | hbuf⟩ | ⟨_, hmEq, heq⟩
      · cases hk
      · cases hk
      · exact absurd hbuf.symm (bufAddr_ne_flagAddr _ _ _ _)
      · exact absurd hbuf.symm (bufAddr_ne_flagAddr _ _ _ _)
      · rw [flagAddr_eq_iff] at heq
        rcases heq with ⟨hpEq, hsEq⟩
        obtain ⟨hrEq, hpEq'⟩ := k4_peer_seg_unique r1 p1 ⟨seg, hsegLt⟩ mid hne1
          (fun h => hsegNeMid (congrArg Fin.val h).symm)
          (hpEq.symm.trans hH1Peer.symm) (hsEq.symm.trans hH1Seg.symm)
        subst hrEq; subst hpEq'; exact ⟨haEq, hmEq⟩
    · cases hk
  subst haRel; subst hmRel
  -- Hop-1 release is at script position 4 (`k4IsRelay seg mid = false`), payload store at `2 * lane + 1 < 4`!
  obtain ⟨posRel, hposRelLt, hgetRel, hscrRel⟩ := issued_has_script_pos hsup run hRel
  have hposRel4 : posRel = 4 := by
    rw [hbdH1] at hscrRel
    simp only [Option.getD_some, k4CtaCode, hH1NotRelay, Bool.false_eq_true, ↓reduceIte,
      hH1Peer, hH1Seg, scriptTrace] at hscrRel
    match posRel with
    | 0 | 2 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq, Event.access.injEq] at hscrRel
      exact absurd hscrRel.2.1 (by decide)
    | 1 | 3 =>
      simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
        Prod.mk.injEq, Event.access.injEq] at hscrRel
      exact absurd hscrRel.2.2.1 (bufAddr_ne_flagAddr _ _ _ _)
    | 4 => rfl
    | n + 5 => simp at hscrRel
  subst hposRel4
  have hscrSt : (scriptTrace aH1 ((body aH1).getD []))[2 * lane.val + 1]? =
      some (aH1, .access .store (bufAddr mid.val (seg * 2 + lane.val)) .plain) := by
    dsimp only [body, aH1]; rw [hbdH1]; simp only [Option.getD_some, k4CtaCode, hH1NotRelay, Bool.false_eq_true, ↓reduceIte,
      hH1Peer, hH1Seg, scriptTrace]
    fin_cases lane <;> rfl
  obtain ⟨iSt, dSt, hgetSt, hiSt⟩ := actorIssued_at_pos hsup run (by omega) hscrSt
  have hltStRel : iSt < iRel :=
    pairwise_lt_of_getElem? (actorIssued_spec hsup run aH1).2.1 (by omega) hgetSt hgetRel
  have hhbStRel : HB (Protocol.launch (mkEnv k4Symm w) body) f.history (bufAddr mid.val (seg * 2 + lane.val)) iSt iRel :=
    hb_of_po hltStRel hiSt hRel
  have hhbRelW : HB (Protocol.launch (mkEnv k4Symm w) body) f.history (bufAddr mid.val (seg * 2 + lane.val)) iRel jW :=
    hb_of_sys_rel_acq hltRelW hRel hjW (fun idx x h1 h2 hidx kind mode hacc => by
      cases hw : kind.writes
      · rfl
      · exact False.elim (hclean idx x h1 h2 hidx ⟨kind, mode, hacc, hw⟩))
  exact ⟨iSt, dSt, hiSt, hgetSt, by omega, Relation.TransGen.trans hhbStRel (Relation.TransGen.trans hhbRelW hhbWLd)⟩

/-! ## 3. Safety (`DRF`, `NoFault`) and All-Schedules 2D AllGather Postcondition -/

private theorem k4_relay_match_hop1 (r1 p1 r2 p2 : Fin 4)
    (hne1 : p1 ≠ r1) (hne2 : p2 ≠ r2)
    (hrEq : r1.val = k4Peer r2.val p2.val) (hsegEq : k4Seg r1.val p1.val = k4Seg r2.val p2.val) :
    k4IsRelay r1.val p1.val = Bool.true ∧ r2.val = k4Seg r1.val p1.val ∧ p2.val = r1.val := by
  revert r1 p1 r2 p2; decide

private theorem k4_hop1_props (r1 p1 : Fin 4) (hrel : k4IsRelay r1.val p1.val = Bool.true) :
    k4IsRelay (k4Seg r1.val p1.val) r1.val = Bool.false ∧
    k4Peer (k4Seg r1.val p1.val) r1.val = r1.val ∧
    k4Seg (k4Seg r1.val p1.val) r1.val = k4Seg r1.val p1.val := by
  revert r1 p1; decide

private theorem k4_no_wait_on_buf {a : Agent} {r off n : Nat} {cmp : Cmp} {m : Dist.Mode}
    (hmem : (a, Event.wait (.word (bufAddr r off)) cmp n m) ∈
      scriptTrace a ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD [])) :
    False := by
  have hacc : (AccessKind.load, bufAddr r off, m) ∈ (Event.wait (.word (bufAddr r off)) cmp n m).accesses := by
    simp [Event.accesses]
  cases a with
  | cta c =>
    cases c with | mk rc pids =>
      cases pids with
      | nil => simp [k4ExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : rc < 4 ∧ pid < 4 ∧ pid ≠ rc
          · simp only [k4ExpectedBody] at hmem; rw [if_pos h] at hmem
            simp only [Option.getD_some, k4CtaCode] at hmem
            cases hrel : k4IsRelay rc pid
            · simp [hrel, scriptTrace] at hmem
            · simp only [hrel, ↓reduceIte, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                Prod.mk.injEq, Event.wait.injEq, Counter.word.injEq, reduceCtorEq, and_false] at hmem
              exact bufAddr_ne_flagAddr _ _ _ _ hmem.2.1
          · simp only [k4ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
        | cons _ _ => simp [k4ExpectedBody, scriptTrace] at hmem
  | thread c g tx =>
    cases c with | mk rc pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k4ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : rc < 4 ∧ pid = rc ∧ tx < 4 ∧ tx ≠ rc
            · simp only [k4ExpectedBody] at hmem; rw [if_pos h] at hmem
              simp only [Option.getD_some, k4WaiterCode, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                Prod.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hmem
              exact bufAddr_ne_flagAddr _ _ _ _ hmem.2.1
            · simp only [k4ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k4ExpectedBody, scriptTrace] at hmem
      | succ _ => simp [k4ExpectedBody, scriptTrace] at hmem
  | _ => simp [k4ExpectedBody, scriptTrace] at hmem

/-- Repaired 2×2 K4 is race-free across ALL reachable prefixes and ALL schedules (`DRF`),
including the 2-hop relay handoff on `symm_buf[mid, seg * 2 + k]`! -/
theorem k4_drf (w : CellWrites) (init : DistState) (hfresh : K4FreshFlags init) :
    DRF (k4Launch w) init := by
  rw [k4_launch_eq]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, hnatom, hnhb⟩
  have hsup := k4_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued hsup run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued hsup run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a1).getD []) :=
    (actorIssued_prefix hsup run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec hsup run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a2).getD []) :=
    (actorIssued_prefix hsup run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec hsup run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  rcases k4_access_char hs1 ha1 with ⟨r1, p1, hne1, rfl, hc1⟩ | ⟨r1, t1, hne1, rfl, rfl, rfl, rfl⟩ <;>
  rcases k4_access_char hs2 ha2 with ⟨r2, p2, hne2, rfl, hc2⟩ | ⟨r2, t2, hne2, rfl, rfl, rfl, hp2'⟩
  · -- CTA vs CTA
    rcases hc1 with ⟨hrel1, rfl, rfl, rfl⟩ | ⟨rfl, rfl, hl1⟩ | ⟨rfl, rfl, hst1⟩ | ⟨rfl, rfl, rfl⟩ <;>
    rcases hc2 with ⟨hrel2, rfl, rfl, heq⟩ | ⟨rfl, rfl, hl2⟩ | ⟨rfl, rfl, hst2⟩ | ⟨rfl, rfl, heq⟩
    all_goals try (simp [AccessKind.writes] at hwr; done)
    all_goals try (apply hnatom; simp [Occurrence.owner, Mode.AtomicFor, Scope.covers]; done)
    all_goals try (rcases hl1 with h | h <;> exact absurd (h.symm.trans heq) (bufAddr_ne_flagAddr _ _ _ _))
    all_goals try (rcases hst1 with h | h <;> exact absurd (h.symm.trans heq) (bufAddr_ne_flagAddr _ _ _ _))
    all_goals try (rcases hl2 with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _))
    all_goals try (rcases hst2 with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _))
    · -- CTA1 buf load vs CTA2 buf store (`i < j`): impossible for CTA1 to load before CTA2 stores!
      -- Only match is when CTA1 is Hop-2 relay loading `bufAddr r1 (seg1*2+lane)` and CTA2 is Hop-1 storing it!
      -- By `k4_hop1_hb_before_hop2_load`, CTA2's unique store happens STRICTLY BEFORE `i` (`iSt < i`),
      -- which forces `j = iSt < i`, contradicting `i < j`!
      rcases hl1 with rfl | rfl <;> rcases hst2 with heq | heq <;>
        (rw [bufAddr_eq_iff] at heq; rcases heq with ⟨hrEq, hsEq⟩)
      all_goals try omega
      · have hsegEq : k4Seg r1.val p1.val = k4Seg r2.val p2.val := by omega
        obtain ⟨hrel1, hr2Eq, hp2Eq⟩ := k4_relay_match_hop1 r1 p1 r2 p2 hne1 hne2 hrEq hsegEq
        obtain ⟨hnr, hpH1, hsH1⟩ := k4_hop1_props r1 p1 hrel1
        have he1 : e1 = .access .load (bufAddr r1.val (k4Seg r1.val p1.val * 2 + 0)) .plain := by
          cases protocol_history_supported hsup run _ (List.mem_of_getElem? hi) with
          | load => simp [Event.accesses] at ha1; rcases ha1 with ⟨rfl, rfl, rfl⟩; rfl
          | store => simp [Event.accesses] at ha1
          | wait => simp [Event.accesses] at ha1; rcases ha1 with ⟨hpEq, rfl⟩; rw [← hpEq] at hs1; exact False.elim (k4_no_wait_on_buf hs1)
        subst he1
        obtain ⟨iSt, dSt, _, hgetSt, hltSti, _⟩ :=
          k4_hop1_hb_before_hop2_load (lane := 0) hfresh run hrel1 hi
        have hactEq : k4Cta r2.val p2.val = k4Cta (k4Seg r1.val p1.val) r1.val := by
          simp [k4Cta, hr2Eq, hp2Eq]
        rw [hactEq] at hj
        obtain ⟨posJ, _, hgetJ, hscrJ⟩ := issued_has_script_pos hsup run hj
        have hposEq : posJ = 1 := by
          have hbdH1 : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k4Cta (k4Seg r1.val p1.val) r1.val) =
              some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) (k4Seg r1.val p1.val) r1.val) := by
            rw [← hactEq, ← hr2Eq, ← hp2Eq]; simp [k4ExpectedBody, k4Cta, r2.isLt, p2.isLt, show p2.val ≠ r2.val from fun h => hne2 (Fin.ext h)]
          rw [hbdH1] at hscrJ
          have he2 : e2 = .access .store (bufAddr r1.val (k4Seg r1.val p1.val * 2 + 0)) .plain := by
            cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj) with
            | load => simp [Event.accesses] at ha2
            | store => simp [Event.accesses] at ha2; rcases ha2 with ⟨rfl, rfl, rfl⟩; simp [hrEq, hsegEq]
            | wait => simp [Event.accesses] at ha2
          rw [he2] at hscrJ
          simp only [Option.getD_some, k4CtaCode, hnr, Bool.false_eq_true, ↓reduceIte, hpH1, hsH1, scriptTrace] at hscrJ
          match posJ with
          | 0 | 2 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrJ
            exact absurd hscrJ.2.1 (by decide)
          | 1 => rfl
          | 3 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrJ
            have haddr := hscrJ.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega
          | 4 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrJ
            exact absurd hscrJ.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
          | n + 5 => simp at hscrJ
        rw [hposEq] at hgetJ; simp only [Fin.val_zero] at hgetSt; rw [hgetSt] at hgetJ
        injection hgetJ with hp; injection hp with hjEq; omega
      · have hsegEq : k4Seg r1.val p1.val = k4Seg r2.val p2.val := by omega
        obtain ⟨hrel1, hr2Eq, hp2Eq⟩ := k4_relay_match_hop1 r1 p1 r2 p2 hne1 hne2 hrEq hsegEq
        obtain ⟨hnr, hpH1, hsH1⟩ := k4_hop1_props r1 p1 hrel1
        have he1 : e1 = .access .load (bufAddr r1.val (k4Seg r1.val p1.val * 2 + 1)) .plain := by
          cases protocol_history_supported hsup run _ (List.mem_of_getElem? hi) with
          | load => simp [Event.accesses] at ha1; rcases ha1 with ⟨rfl, rfl, rfl⟩; rfl
          | store => simp [Event.accesses] at ha1
          | wait => simp [Event.accesses] at ha1; rcases ha1 with ⟨hpEq, rfl⟩; rw [← hpEq] at hs1; exact False.elim (k4_no_wait_on_buf hs1)
        subst he1
        obtain ⟨iSt, dSt, _, hgetSt, hltSti, _⟩ :=
          k4_hop1_hb_before_hop2_load (lane := 1) hfresh run hrel1 hi
        have hactEq : k4Cta r2.val p2.val = k4Cta (k4Seg r1.val p1.val) r1.val := by
          simp [k4Cta, hr2Eq, hp2Eq]
        rw [hactEq] at hj
        obtain ⟨posJ, _, hgetJ, hscrJ⟩ := issued_has_script_pos hsup run hj
        have hposEq : posJ = 3 := by
          have hbdH1 : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k4Cta (k4Seg r1.val p1.val) r1.val) =
              some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) (k4Seg r1.val p1.val) r1.val) := by
            rw [← hactEq, ← hr2Eq, ← hp2Eq]; simp [k4ExpectedBody, k4Cta, r2.isLt, p2.isLt, show p2.val ≠ r2.val from fun h => hne2 (Fin.ext h)]
          rw [hbdH1] at hscrJ
          have he2 : e2 = .access .store (bufAddr r1.val (k4Seg r1.val p1.val * 2 + 1)) .plain := by
            cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj) with
            | load => simp [Event.accesses] at ha2
            | store => simp [Event.accesses] at ha2; rcases ha2 with ⟨rfl, rfl, rfl⟩; simp [hrEq, hsegEq]
            | wait => simp [Event.accesses] at ha2
          rw [he2] at hscrJ
          simp only [Option.getD_some, k4CtaCode, hnr, Bool.false_eq_true, ↓reduceIte, hpH1, hsH1, scriptTrace] at hscrJ
          match posJ with
          | 0 | 2 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrJ
            exact absurd hscrJ.2.1 (by decide)
          | 1 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrJ
            have haddr := hscrJ.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega
          | 3 => rfl
          | 4 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrJ
            exact absurd hscrJ.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
          | n + 5 => simp at hscrJ
        rw [hposEq] at hgetJ; simp only [Fin.val_one] at hgetSt; rw [hgetSt] at hgetJ
        injection hgetJ with hp; injection hp with hjEq; omega
    · -- CTA1 buf store vs CTA2 buf load (`i < j`): CTA1 is Hop-1, CTA2 is Hop-2 -> `k4_hop1_hb_before_hop2_load` gives `HB i j`!
      rcases hst1 with rfl | rfl <;> rcases hl2 with heq | heq <;>
        (rw [bufAddr_eq_iff] at heq; rcases heq with ⟨hrEq, hsEq⟩)
      all_goals try omega
      · have hsegEq : k4Seg r2.val p2.val = k4Seg r1.val p1.val := by omega
        obtain ⟨hrel2, hr1Eq, hp1Eq⟩ := k4_relay_match_hop1 r2 p2 r1 p1 hne2 hne1 hrEq.symm hsegEq
        obtain ⟨hnr, hpH1, hsH1⟩ := k4_hop1_props r2 p2 hrel2
        have he2 : e2 = .access .load (bufAddr r2.val (k4Seg r2.val p2.val * 2 + 0)) .plain := by
          cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj) with
          | load => simp [Event.accesses] at ha2; rcases ha2 with ⟨rfl, rfl, rfl⟩; simp [hrEq, hsegEq]
          | store => simp [Event.accesses] at ha2
          | wait => simp [Event.accesses] at ha2; rcases ha2 with ⟨hpEq, rfl⟩; rw [← hpEq] at hs2; exact False.elim (k4_no_wait_on_buf hs2)
        subst he2
        obtain ⟨iSt, dSt, _, hgetSt, _, hhbSt⟩ :=
          k4_hop1_hb_before_hop2_load (lane := 0) hfresh run hrel2 hj
        have hactEq : k4Cta r1.val p1.val = k4Cta (k4Seg r2.val p2.val) r2.val := by
          simp [k4Cta, hr1Eq, hp1Eq]
        rw [hactEq] at hi
        obtain ⟨posI, _, hgetI, hscrI⟩ := issued_has_script_pos hsup run hi
        have hposEq : posI = 1 := by
          have hbdH1 : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k4Cta (k4Seg r2.val p2.val) r2.val) =
              some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) (k4Seg r2.val p2.val) r2.val) := by
            rw [← hactEq, ← hr1Eq, ← hp1Eq]; simp [k4ExpectedBody, k4Cta, r1.isLt, p1.isLt, show p1.val ≠ r1.val from fun h => hne1 (Fin.ext h)]
          rw [hbdH1] at hscrI
          have he1 : e1 = .access .store (bufAddr r2.val (k4Seg r2.val p2.val * 2 + 0)) .plain := by
            cases protocol_history_supported hsup run _ (List.mem_of_getElem? hi) with
            | load => simp [Event.accesses] at ha1
            | store => simp [Event.accesses] at ha1; rcases ha1 with ⟨rfl, rfl, rfl⟩; simp [hrEq, hsegEq]
            | wait => simp [Event.accesses] at ha1
          rw [he1] at hscrI
          simp only [Option.getD_some, k4CtaCode, hnr, Bool.false_eq_true, ↓reduceIte, hpH1, hsH1, scriptTrace] at hscrI
          match posI with
          | 0 | 2 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrI
            exact absurd hscrI.2.1 (by decide)
          | 1 => rfl
          | 3 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrI
            have haddr := hscrI.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega
          | 4 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrI
            exact absurd hscrI.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
          | n + 5 => simp at hscrI
        rw [hposEq] at hgetI; simp only [Fin.val_zero] at hgetSt; rw [hgetSt] at hgetI
        injection hgetI with hp; injection hp with hiEq; subst hiEq
        exact hnhb (by simpa [hrEq, hsegEq] using hhbSt)
      · have hsegEq : k4Seg r2.val p2.val = k4Seg r1.val p1.val := by omega
        obtain ⟨hrel2, hr1Eq, hp1Eq⟩ := k4_relay_match_hop1 r2 p2 r1 p1 hne2 hne1 hrEq.symm hsegEq
        obtain ⟨hnr, hpH1, hsH1⟩ := k4_hop1_props r2 p2 hrel2
        have he2 : e2 = .access .load (bufAddr r2.val (k4Seg r2.val p2.val * 2 + 1)) .plain := by
          cases protocol_history_supported hsup run _ (List.mem_of_getElem? hj) with
          | load => simp [Event.accesses] at ha2; rcases ha2 with ⟨rfl, rfl, rfl⟩; simp [hrEq, hsegEq]
          | store => simp [Event.accesses] at ha2
          | wait => simp [Event.accesses] at ha2; rcases ha2 with ⟨hpEq, rfl⟩; rw [← hpEq] at hs2; exact False.elim (k4_no_wait_on_buf hs2)
        subst he2
        obtain ⟨iSt, dSt, _, hgetSt, _, hhbSt⟩ :=
          k4_hop1_hb_before_hop2_load (lane := 1) hfresh run hrel2 hj
        have hactEq : k4Cta r1.val p1.val = k4Cta (k4Seg r2.val p2.val) r2.val := by
          simp [k4Cta, hr1Eq, hp1Eq]
        rw [hactEq] at hi
        obtain ⟨posI, _, hgetI, hscrI⟩ := issued_has_script_pos hsup run hi
        have hposEq : posI = 3 := by
          have hbdH1 : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) (k4Cta (k4Seg r2.val p2.val) r2.val) =
              some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) (k4Seg r2.val p2.val) r2.val) := by
            rw [← hactEq, ← hr1Eq, ← hp1Eq]; simp [k4ExpectedBody, k4Cta, r1.isLt, p1.isLt, show p1.val ≠ r1.val from fun h => hne1 (Fin.ext h)]
          rw [hbdH1] at hscrI
          have he1 : e1 = .access .store (bufAddr r2.val (k4Seg r2.val p2.val * 2 + 1)) .plain := by
            cases protocol_history_supported hsup run _ (List.mem_of_getElem? hi) with
            | load => simp [Event.accesses] at ha1
            | store => simp [Event.accesses] at ha1; rcases ha1 with ⟨rfl, rfl, rfl⟩; simp [hrEq, hsegEq]
            | wait => simp [Event.accesses] at ha1
          rw [he1] at hscrI
          simp only [Option.getD_some, k4CtaCode, hnr, Bool.false_eq_true, ↓reduceIte, hpH1, hsH1, scriptTrace] at hscrI
          match posI with
          | 0 | 2 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrI
            exact absurd hscrI.2.1 (by decide)
          | 1 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrI
            have haddr := hscrI.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega
          | 3 => rfl
          | 4 =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq, Prod.mk.injEq, Event.access.injEq] at hscrI
            exact absurd hscrI.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
          | n + 5 => simp at hscrI
        rw [hposEq] at hgetI; simp only [Fin.val_one] at hgetSt; rw [hgetSt] at hgetI
        injection hgetI with hp; injection hp with hiEq; subst hiEq
        exact hnhb (by simpa [hrEq, hsegEq] using hhbSt)
    · -- CTA1 buf store vs CTA2 buf store: unique `(peer, seg)` owner -> same CTA -> PO HB!
      rcases hst1 with rfl | rfl <;> rcases hst2 with heq | heq <;>
        (rw [bufAddr_eq_iff] at heq; rcases heq with ⟨hpEq, hsEq⟩)
      all_goals try omega
      all_goals (
        obtain ⟨rfl, rfl⟩ := k4_peer_seg_unique r1 p1 r2 p2 hne1 hne2 hpEq (by omega)
        exact hnhb (hb_of_po hij hi hj))
  · -- CTA vs Waiter: only match is on `flagAddr` (both `.atomic .sys`!)
    rcases hc1 with ⟨_, rfl, rfl, _⟩ | ⟨rfl, _, hl⟩ | ⟨rfl, _, hs⟩ | ⟨rfl, rfl, _⟩
    · simp [AccessKind.writes] at hwr
    · rcases hl with h | h <;> exact absurd (h.symm.trans hp2') (bufAddr_ne_flagAddr _ _ _ _)
    · rcases hs with h | h <;> exact absurd (h.symm.trans hp2') (bufAddr_ne_flagAddr _ _ _ _)
    · exact hnatom (by simp [Occurrence.owner, Mode.AtomicFor, Scope.covers])
  · -- Waiter vs CTA: only match is on `flagAddr` (both `.atomic .sys`!)
    rcases hc2 with ⟨_, rfl, rfl, _⟩ | ⟨rfl, _, hl⟩ | ⟨rfl, _, hs⟩ | ⟨rfl, rfl, _⟩
    · simp [AccessKind.writes] at hwr
    · rcases hl with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _)
    · rcases hs with h | h <;> exact absurd h.symm (bufAddr_ne_flagAddr _ _ _ _)
    · exact hnatom (by simp [Occurrence.owner, Mode.AtomicFor, Scope.covers])
  · -- Waiter vs Waiter: neither writes!
    simp [AccessKind.writes] at hwr

/-- Repaired 2×2 K4 is fault-free across all reachable schedules from any `K4FreshFlags init`. -/
theorem k4_no_fault (w : CellWrites) (init : DistState) (hfresh : K4FreshFlags init) {cs f}
    (run : Run (k4Launch w) ((k4Launch w).initial init) cs f) :
    ¬ Fault (k4Launch w) f := by
  rw [k4_launch_eq] at run ⊢
  have hsup := k4_supported (.atomic .sys .release) (.atomic .sys .acquire)
  refine protocol_no_fault hsup ?_ run
  intro a p n m hmem
  have hacc : (AccessKind.load, p, m) ∈ (Event.wait (.word p) .eq n m).accesses := by simp [Event.accesses]
  have hpFlag : ∃ dst src : Fin 4, dst ≠ src ∧ p = flagAddr dst.val src.val := by
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => simp [k4ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 4 ∧ pid < 4 ∧ pid ≠ r
            · simp only [k4ExpectedBody] at hmem; rw [if_pos h] at hmem
              simp only [Option.getD_some, k4CtaCode] at hmem
              cases hrel : k4IsRelay r pid
              · simp [hrel, scriptTrace] at hmem
              · simp only [hrel, ↓reduceIte, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                  Prod.mk.injEq, Event.wait.injEq, Counter.word.injEq, reduceCtorEq, and_false, or_false] at hmem
                rcases hmem with ⟨-, rfl, -, -, -⟩
                refine ⟨⟨r, h.1⟩, ⟨k4Seg r pid, ?_⟩, ?_, rfl⟩
                · rcases h with ⟨hr, hp, _⟩; interval_cases r <;> interval_cases pid <;> simp [k4Seg] at hrel ⊢
                · intro heq; have hval := congrArg Fin.val heq
                  rcases h with ⟨hr, hp, _⟩; interval_cases r <;> interval_cases pid <;> simp [k4Seg, k4IsRelay] at hrel hval
            · simp only [k4ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k4ExpectedBody, scriptTrace] at hmem
    | thread c g tx =>
      cases c with | mk r pids =>
        cases g with
        | zero =>
          cases pids with
          | nil => simp [k4ExpectedBody, scriptTrace] at hmem
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases h : r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r
              · simp only [k4ExpectedBody] at hmem; rw [if_pos h] at hmem
                rcases h with ⟨hr, rfl, htx, hne⟩
                simp only [Option.getD_some, k4WaiterCode, scriptTrace, List.mem_cons, List.not_mem_nil, or_false,
                  Prod.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hmem
                rcases hmem with ⟨-, rfl, -, -, -⟩
                exact ⟨⟨pid, hr⟩, ⟨tx, htx⟩, fun heq => hne (congrArg Fin.val heq).symm, rfl⟩
              · simp only [k4ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
            | cons _ _ => simp [k4ExpectedBody, scriptTrace] at hmem
        | succ _ => simp [k4ExpectedBody, scriptTrace] at hmem
    | _ => simp [k4ExpectedBody, scriptTrace] at hmem
  obtain ⟨dst, src, hne, rfl⟩ := hpFlag
  refine protocol_nat_cell_preserved hsup
    ⟨0, by rw [hfresh dst src hne]; rfl⟩
    (fun b code hb m' v hm' => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k4ExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              simp only [k4ExpectedBody] at hb; split at hb
              · cases hb; unfold k4CtaCode at hm'; split at hm'
                · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h | h <;> first | cases h | (injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨11, rfl⟩)
                · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h <;> first | cases h | (injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨11, rfl⟩)
              · cases hb
            | cons _ _ => simp [k4ExpectedBody] at hb
      | thread c g t =>
        cases c with | mk rb pids =>
          cases g with
          | zero =>
            cases pids with
            | nil => simp [k4ExpectedBody] at hb
            | cons pb rest =>
              cases rest with
              | nil =>
                simp only [k4ExpectedBody] at hb; split at hb
                · cases hb; simp [k4WaiterCode] at hm'
                · cases hb
              | cons _ _ => simp [k4ExpectedBody] at hb
          | succ _ => simp [k4ExpectedBody] at hb
      | _ => simp [k4ExpectedBody] at hb)
    (fun b code hb src' hm' => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k4ExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              simp only [k4ExpectedBody] at hb; split at hb
              · cases hb; unfold k4CtaCode at hm'; split at hm'
                · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h | h <;> first | cases h | (injection h with _ hd; exact absurd hd.symm (bufAddr_ne_flagAddr _ _ _ _))
                · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h <;> first | cases h | (injection h with _ hd; exact absurd hd.symm (bufAddr_ne_flagAddr _ _ _ _))
              · cases hb
            | cons _ _ => simp [k4ExpectedBody] at hb
      | thread c g t =>
        cases c with | mk rb pids =>
          cases g with
          | zero =>
            cases pids with
            | nil => simp [k4ExpectedBody] at hb
            | cons pb rest =>
              cases rest with
              | nil =>
                simp only [k4ExpectedBody] at hb; split at hb
                · cases hb; simp [k4WaiterCode] at hm'
                · cases hb
              | cons _ _ => simp [k4ExpectedBody] at hb
          | succ _ => simp [k4ExpectedBody] at hb
      | _ => simp [k4ExpectedBody] at hb)
    run

/-- Unique sender/relay CTA `(senderRank, senderPid)` delivering segment `src` to `dst` (`dst ≠ src`). -/
private def k4Deliverer (dst src : Fin 4) : Fin 4 × Fin 4 :=
  if src.val % 2 = dst.val % 2 then (src, dst)
  else if src.val / 2 = dst.val / 2 then (src, dst)
  else (⟨(dst.val / 2) * 2 + src.val % 2, by omega⟩, ⟨(src.val / 2) * 2 + dst.val % 2, by omega⟩)

private theorem k4_deliverer_spec (dst src : Fin 4) (hne : dst ≠ src) :
    let rp := k4Deliverer dst src
    rp.2 ≠ rp.1 ∧ k4Peer rp.1.val rp.2.val = dst.val ∧ k4Seg rp.1.val rp.2.val = src.val ∧
    (k4IsRelay rp.1.val rp.2.val = Bool.false → rp.1 = src) := by
  fin_cases dst <;> fin_cases src <;> simp [k4Deliverer, k4Peer, k4Seg, k4IsRelay] at hne ⊢

/-- Every completed schedule of AST-derived 2×2 K4 produces the exact 4-rank AllGather tensor
(including all 4 diagonal 2-hop relayed segments) and sets every remote `symm_flag = 11`. -/
theorem k4_post (w : CellWrites) (init : DistState) (hfresh : K4FreshFlags init) {cs f}
    (run : Run (k4Launch w) ((k4Launch w).initial init) cs f) (done : Complete f) :
    K4Result init f.mem ∧ K4Flags f.mem := by
  rw [k4_launch_eq] at run
  have hsup := k4_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  have hnoSelf : ∀ r : Fin 4, ∀ k : Fin 2, ∀ (idx : Nat) x,
      f.history[idx]? = some x → ¬ writesCell (bufAddr r.val (r.val * 2 + k.val)) x := by
    intro r k idx x hidx ⟨kind, mode, hacc, hw⟩
    obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued hsup run hidx hacc
    have hs : (a, e) ∈ scriptTrace a ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []) :=
      (actorIssued_prefix hsup run a).subset
        (List.mem_map.mpr ⟨(idx, e, d), ((actorIssued_spec hsup run a).2.2 idx e d).mpr hidx, rfl⟩)
    rcases k4_access_char hs ha with ⟨r1, p1, hne1, -, hc⟩ | ⟨_, _, _, _, rfl, _, _⟩
    · rcases hc with ⟨_, rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, hst⟩ | ⟨rfl, _, heq⟩
      · simp [AccessKind.writes] at hw
      · simp [AccessKind.writes] at hw
      · rcases hst with h | h <;> (
          rw [bufAddr_eq_iff] at h
          rcases h with ⟨hpEq, hsEq⟩
          have hps := k4_peer_ne_seg r1 p1 hne1; omega)
      · exact absurd heq (bufAddr_ne_flagAddr _ _ _ _)
    · simp [AccessKind.writes] at hw
  -- Helper: any non-relay CTA `(r1, p1)`'s copy delivers `init.cell (bufAddr r1 (r1*2+k))`!
  have hDirectVal : ∀ (r1 p1 : Fin 4) (hne1 : p1 ≠ r1) (hrel1 : k4IsRelay r1.val p1.val = Bool.false)
      (k : Fin 2) (iSt : Nat) (vSt : MemCell),
      f.history[iSt]? = some (.issued (k4Cta r1.val p1.val)
        ⟨k4Cta r1.val p1.val, .access .store (bufAddr (k4Peer r1.val p1.val) (k4Seg r1.val p1.val * 2 + k.val)) .plain, .store vSt⟩) →
      vSt = init.cell (bufAddr r1.val (r1.val * 2 + k.val)) := by
    intro r1 p1 hne1 hrel1 k iSt vSt hiSt
    have hsegR1 : k4Seg r1.val p1.val = r1.val := by
      fin_cases r1 <;> fin_cases p1 <;> simp [k4Seg, k4IsRelay] at hne1 hrel1 ⊢
    let a := k4Cta r1.val p1.val
    have hbd : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a =
        some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) r1.val p1.val) := by
      simp [a, k4Cta, k4ExpectedBody, r1.isLt, p1.isLt, show p1.val ≠ r1.val from fun h => hne1 (Fin.ext h)]
    obtain ⟨posS, hposSLt, hgetS, hscrS⟩ := issued_has_script_pos hsup run hiSt
    have hposEq : posS = 2 * k.val + 1 := by
      rw [hbd] at hscrS
      simp only [Option.getD_some, k4CtaCode, hrel1, Bool.false_eq_true, ↓reduceIte, scriptTrace] at hscrS
      fin_cases k <;> (match posS with
        | 0 | 2 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Prod.mk.injEq, Event.access.injEq] at hscrS
          exact absurd hscrS.2.1 (by decide)
        | 1 | 3 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Prod.mk.injEq, Event.access.injEq] at hscrS
          first
            | rfl
            | (have haddr := hscrS.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega)
        | 4 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Prod.mk.injEq, Event.access.injEq] at hscrS
          exact absurd hscrS.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
        | n + 5 => simp at hscrS)
    subst hposEq
    have hscrL : (scriptTrace a ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))[2 * k.val]? =
        some (a, .access .load (bufAddr r1.val (r1.val * 2 + k.val)) .plain) := by
      rw [hbd]; simp only [Option.getD_some, k4CtaCode, hrel1, Bool.false_eq_true, ↓reduceIte,
        hsegR1, scriptTrace]
      fin_cases k <;> rfl
    obtain ⟨iL, dL, hgetL, hiL⟩ := actorIssued_at_pos hsup run (by dsimp only [a]; omega) hscrL
    obtain ⟨hltLS, hnoBet⟩ := actorIssued_consecutive_no_between hsup run hgetL hgetS
    have hdL : dL = .noValue := by
      cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiL); rfl
    subst hdL
    obtain ⟨_, _, hValEq⟩ := protocol_copy_value hsup run hltLS hiL hiSt hnoBet
    injection hValEq with hv'
    rw [hv']
    rcases replayMem_cases w init (f.history.take iL) (bufAddr r1.val (r1.val * 2 + k.val))
        (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
      ⟨_, hEq⟩ | ⟨iw, _, mw, _, hiwlt, hiw, _, _⟩
    · exact hEq
    · exfalso
      have hiwlt' : iw < iL := by have := List.length_take_le iL f.history; omega
      rw [List.getElem?_take_of_lt hiwlt'] at hiw
      exact hnoSelf r1 k iw _ hiw ⟨.store, mw, by simp [Occurrence.access, Event.accesses], rfl⟩
  constructor
  · intro dst src k
    by_cases heq : dst = src
    · subst heq; rw [hmem]
      rcases replayMem_cases w init f.history (bufAddr dst.val (dst.val * 2 + k.val)) hsupp with
        ⟨_, hcell⟩ | ⟨idx, _, m, _, _, hidx, _, _⟩
      · exact hcell
      · exact False.elim (hnoSelf dst k idx _ hidx ⟨.store, m, by simp [Occurrence.access, Event.accesses], rfl⟩)
    · obtain ⟨hneD, hpeerD, hsegD, hnrD⟩ := k4_deliverer_spec dst src heq
      let rD := (k4Deliverer dst src).1
      let pD := (k4Deliverer dst src).2
      let aD := k4Cta rD.val pD.val
      change k4Peer rD.val pD.val = dst.val at hpeerD
      change k4Seg rD.val pD.val = src.val at hsegD
      have hbdD : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD =
          some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) rD.val pD.val) := by
        simp [aD, k4Cta, k4ExpectedBody, rD.isLt, pD.isLt, show pD.val ≠ rD.val from fun h => hneD (Fin.ext h)]
      have hcompD := actorIssued_complete hsup run done aD
      -- Unique store to `bufAddr dst (src*2+k)` in `f.history` is by `aD`!
      have hUniqueOwner : ∀ (ilast : Nat) alast mlast vlast,
          f.history[ilast]? = some (Occurrence.issued alast ⟨alast, .access .store (bufAddr dst.val (src.val * 2 + k.val)) mlast, .store vlast⟩) →
          alast = aD ∧ mlast = Dist.Mode.plain := by
        intro ilast alast mlast vlast hilast
        have hsL : (alast, Event.access .store (bufAddr dst.val (src.val * 2 + k.val)) mlast) ∈
            scriptTrace alast ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) alast).getD []) :=
          (actorIssued_prefix hsup run alast).subset
            (List.mem_map.mpr ⟨(ilast, _, _), ((actorIssued_spec hsup run alast).2.2 ilast _ _).mpr hilast, rfl⟩)
        rcases k4_access_char (k := .store) (p := bufAddr dst.val (src.val * 2 + k.val)) (m := mlast)
            hsL (by simp [Event.accesses]) with ⟨r1, p1, hne1, haEq, hc⟩ | ⟨_, _, _, _, hk, _, _⟩
        · rcases hc with ⟨_, hk, _⟩ | ⟨hk, _⟩ | ⟨_, hmEq, hst⟩ | ⟨_, _, hfl⟩
          · cases hk
          · cases hk
          · rcases hst with h | h <;> (
              rw [bufAddr_eq_iff] at h
              rcases h with ⟨hpEq, hsEq⟩
              obtain ⟨hrEq, hpEq'⟩ := k4_peer_seg_unique r1 p1 rD pD hne1 hneD
                (by rw [hpeerD]; exact hpEq.symm) (by rw [hsegD]; omega)
              subst hrEq; subst hpEq'; exact ⟨haEq, hmEq⟩)
          · exact absurd hfl (bufAddr_ne_flagAddr _ _ _ _)
        · cases hk
      cases hrelD : k4IsRelay rD.val pD.val
      · -- Direct 1-hop (Hop-1 or Intra-node Direct): `rD = src`!
        have hrDsrc : rD = src := hnrD hrelD
        have hlenD : (actorIssued aD f.history).length = 5 := by
          have h := congrArg List.length hcompD
          simp [hbdD, k4CtaCode, hrelD, scriptTrace] at h; exact h
        have hscrS : (scriptTrace aD ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD).getD []))[2 * k.val + 1]? =
            some (aD, .access .store (bufAddr dst.val (src.val * 2 + k.val)) .plain) := by
          rw [hbdD]; simp only [Option.getD_some, k4CtaCode, hrelD, Bool.false_eq_true, ↓reduceIte,
            hpeerD, hsegD, scriptTrace]
          fin_cases k <;> rfl
        obtain ⟨iS, dS, _, hiS⟩ := actorIssued_at_pos hsup run (by omega) hscrS
        rw [hmem]
        rcases replayMem_cases w init f.history (bufAddr dst.val (src.val * 2 + k.val)) hsupp with
          ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
        · exfalso; exact hnoW iS _ hiS ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
        · obtain ⟨rfl, rfl⟩ := hUniqueOwner ilast alast mlast vlast hilast
          rw [hcellEq]
          have hilast' : f.history[ilast]? = some (.issued (k4Cta rD.val pD.val)
              ⟨k4Cta rD.val pD.val, .access .store (bufAddr (k4Peer rD.val pD.val) (k4Seg rD.val pD.val * 2 + k.val)) .plain, .store vlast⟩) := by
            simpa [aD, hpeerD, hsegD] using hilast
          rw [hDirectVal rD pD hneD hrelD k ilast vlast hilast', hrDsrc]
      · -- Diagonal 2-hop Relay! `aD = (mid, pid)` relays `bufAddr mid (src*2+k)` written by Hop-1 `(src, mid)`!
        have hlenD : (actorIssued aD f.history).length = 6 := by
          have h := congrArg List.length hcompD
          simp [hbdD, k4CtaCode, hrelD, scriptTrace] at h; exact h
        have hscrL : (scriptTrace aD ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD).getD []))[2 * k.val + 1]? =
            some (aD, .access .load (bufAddr rD.val (src.val * 2 + k.val)) .plain) := by
          rw [hbdD]; simp only [Option.getD_some, k4CtaCode, hrelD, ↓reduceIte, hpeerD, hsegD, scriptTrace]
          fin_cases k <;> rfl
        have hscrS : (scriptTrace aD ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD).getD []))[2 * k.val + 2]? =
            some (aD, .access .store (bufAddr dst.val (src.val * 2 + k.val)) .plain) := by
          rw [hbdD]; simp only [Option.getD_some, k4CtaCode, hrelD, ↓reduceIte, hpeerD, hsegD, scriptTrace]
          fin_cases k <;> rfl
        obtain ⟨iL, dL, hgetL, hiL⟩ := actorIssued_at_pos hsup run (by rw [hlenD]; omega) hscrL
        obtain ⟨iS, dS, hgetS, hiS⟩ := actorIssued_at_pos hsup run (by omega) hscrS
        obtain ⟨hltLS, hnoBet⟩ := actorIssued_consecutive_no_between hsup run hgetL hgetS
        have hdL : dL = .noValue := by
          cases protocol_history_supported hsup run _ (List.mem_of_getElem? hiL); rfl
        subst hdL
        obtain ⟨_, hEvS, hValS⟩ := protocol_copy_value hsup run hltLS hiL hiS hnoBet
        cases hEvS; subst hValS
        -- By `k4_hop1_hb_before_hop2_load`, Hop-1 `(src, rD)` stored `bufAddr rD (src*2+k)` at `iH1 < iL`!
        have hiL' : f.history[iL]? = some (.issued (k4Cta rD.val pD.val)
            ⟨k4Cta rD.val pD.val, .access .load (bufAddr rD.val (k4Seg rD.val pD.val * 2 + k.val)) .plain, .noValue⟩) := by
          simpa [aD, hsegD] using hiL
        obtain ⟨iH1, dH1, hiH1, _, hltH1L, _⟩ := k4_hop1_hb_before_hop2_load hfresh run hrelD hiL'
        have hmidVal : (replayMem w init (f.history.take iL)).cell (bufAddr rD.val (src.val * 2 + k.val)) =
            init.cell (bufAddr src.val (src.val * 2 + k.val)) := by
          rcases replayMem_cases w init (f.history.take iL) (bufAddr rD.val (src.val * 2 + k.val))
              (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
            ⟨hnoW, _⟩ | ⟨iw, aw, mw, vw, hiwlt, hiw, hcellEq, _⟩
          · exfalso
            have hiH1_take : (f.history.take iL)[iH1]? = some (.issued (k4Cta src.val rD.val)
                ⟨k4Cta src.val rD.val, .access .store (bufAddr rD.val (src.val * 2 + k.val)) .plain, dH1⟩) := by
              rw [List.getElem?_take_of_lt hltH1L]; simpa [hsegD] using hiH1
            exact hnoW iH1 _ hiH1_take ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
          · have hiwlt' : iw < iL := by have := List.length_take_le iL f.history; omega
            rw [List.getElem?_take_of_lt hiwlt'] at hiw
            have hsW : (aw, Event.access .store (bufAddr rD.val (src.val * 2 + k.val)) mw) ∈
                scriptTrace aw ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aw).getD []) :=
              (actorIssued_prefix hsup run aw).subset
                (List.mem_map.mpr ⟨(iw, _, _), ((actorIssued_spec hsup run aw).2.2 iw _ _).mpr hiw, rfl⟩)
            have hrel_ne : ∀ a b : Fin 4, k4IsRelay a.val b.val = Bool.true → a.val ≠ k4Seg a.val b.val := by decide
            have hneH1 : rD ≠ src := fun h => hrel_ne rD pD hrelD (by rw [hsegD]; exact congrArg Fin.val h)
            obtain ⟨hH1NotRel', hH1Peer', hH1Seg'⟩ := k4_hop1_props rD pD hrelD
            have hH1Peer : k4Peer src.val rD.val = rD.val := by rw [← hsegD]; exact hH1Peer'
            have hH1Seg : k4Seg src.val rD.val = src.val := by rw [← hsegD]; exact hH1Seg'
            have hH1NotRel : k4IsRelay src.val rD.val = Bool.false := by rw [← hsegD]; exact hH1NotRel'
            have ⟨haw, hmw⟩ : aw = k4Cta src.val rD.val ∧ mw = .plain := by
              rcases k4_access_char (k := .store) (p := bufAddr rD.val (src.val * 2 + k.val)) (m := mw)
                  hsW (by simp [Event.accesses]) with ⟨r1, p1, hne1, haEq, hc⟩ | ⟨_, _, _, _, hk, _, _⟩
              · rcases hc with ⟨_, hk, _⟩ | ⟨hk, _⟩ | ⟨_, hmEq, hst⟩ | ⟨_, _, hfl⟩
                · cases hk
                · cases hk
                · rcases hst with h | h <;> (
                    rw [bufAddr_eq_iff] at h
                    rcases h with ⟨hpEq, hsEq⟩
                    obtain ⟨hrEq, hpEq'⟩ := k4_peer_seg_unique r1 p1 src rD hne1 hneH1
                      (by rw [hH1Peer]; exact hpEq.symm) (by rw [hH1Seg]; omega)
                    subst hrEq; subst hpEq'; exact ⟨haEq, hmEq⟩)
                · exact absurd hfl (bufAddr_ne_flagAddr _ _ _ _)
              · cases hk
            subst haw; subst hmw
            rw [hcellEq]
            have hiw' : f.history[iw]? = some (.issued (k4Cta src.val rD.val)
                ⟨k4Cta src.val rD.val, .access .store (bufAddr (k4Peer src.val rD.val) (k4Seg src.val rD.val * 2 + k.val)) .plain, .store vw⟩) := by
              simpa [hH1Peer, hH1Seg] using hiw
            exact hDirectVal src rD hneH1 hH1NotRel k iw vw hiw'
        -- And `iS` is the unique write to `bufAddr dst (src*2+k)` in `f.history`!
        rw [hmem]
        rcases replayMem_cases w init f.history (bufAddr dst.val (src.val * 2 + k.val)) hsupp with
          ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
        · exfalso; exact hnoW iS _ hiS ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
        · obtain ⟨rfl, rfl⟩ := hUniqueOwner ilast alast mlast vlast hilast
          obtain ⟨posL, _, hgetL2, hscrL2⟩ := issued_has_script_pos hsup run hilast
          have hposEq : posL = 2 * k.val + 2 := by
            rw [hbdD] at hscrL2
            simp only [Option.getD_some, k4CtaCode, hrelD, ↓reduceIte, hpeerD, hsegD, scriptTrace] at hscrL2
            fin_cases k <;> (match posL with
              | 0 =>
                simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hscrL2
                cases hscrL2.2
              | 1 | 3 =>
                simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                  Prod.mk.injEq, Event.access.injEq] at hscrL2
                exact absurd hscrL2.2.1 (by decide)
              | 2 | 4 =>
                simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                  Prod.mk.injEq, Event.access.injEq] at hscrL2
                first
                  | rfl
                  | (have haddr := hscrL2.2.2.1; rw [bufAddr_eq_iff] at haddr; rcases haddr with ⟨_, hoff⟩; omega)
              | 5 =>
                simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
                  Prod.mk.injEq, Event.access.injEq] at hscrL2
                exact absurd hscrL2.2.2.1.symm (bufAddr_ne_flagAddr _ _ _ _)
              | n + 6 => simp at hscrL2)
          subst hposEq
          rw [hgetS] at hgetL2
          injection hgetL2 with hp; injection hp with _ hp2; injection hp2 with _ hvEq
          injection hvEq with hv'; rw [hcellEq, ← hv', hmidVal]
  · -- All 12 remote flags equal `11`!
    intro dst src hne
    obtain ⟨hneD, hpeerD, hsegD, _⟩ := k4_deliverer_spec dst src hne
    let rD := (k4Deliverer dst src).1
    let pD := (k4Deliverer dst src).2
    let aD := k4Cta rD.val pD.val
    change k4Peer rD.val pD.val = dst.val at hpeerD
    change k4Seg rD.val pD.val = src.val at hsegD
    have hbdD : k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD =
        some (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) rD.val pD.val) := by
      simp [aD, k4Cta, k4ExpectedBody, rD.isLt, pD.isLt, show pD.val ≠ rD.val from fun h => hneD (Fin.ext h)]
    have hcompD := actorIssued_complete hsup run done aD
    have hSigIssued : ∃ (iSig : Nat) (dSig : AccessValue),
        f.history[iSig]? = some (Occurrence.issued aD ⟨aD, .access .store (flagAddr dst.val src.val) (.atomic .sys .release), dSig⟩) := by
      cases hrelD : k4IsRelay rD.val pD.val
      · have hlenD : (actorIssued aD f.history).length = 5 := by
          have h := congrArg List.length hcompD
          simp [hbdD, k4CtaCode, hrelD, scriptTrace] at h; exact h
        have hscr : (scriptTrace aD ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD).getD []))[4]? =
            some (aD, .access .store (flagAddr dst.val src.val) (.atomic .sys .release)) := by
          rw [hbdD]; simp [k4CtaCode, hrelD, hpeerD, hsegD, scriptTrace]
        obtain ⟨iS, dS, _, hiS⟩ := actorIssued_at_pos hsup run (by rw [hlenD]; omega) hscr
        exact ⟨iS, dS, hiS⟩
      · have hlenD : (actorIssued aD f.history).length = 6 := by
          have h := congrArg List.length hcompD
          simp [hbdD, k4CtaCode, hrelD, scriptTrace] at h; exact h
        have hscr : (scriptTrace aD ((k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aD).getD []))[5]? =
            some (aD, .access .store (flagAddr dst.val src.val) (.atomic .sys .release)) := by
          rw [hbdD]; simp [k4CtaCode, hrelD, hpeerD, hsegD, scriptTrace]
        obtain ⟨iS, dS, _, hiS⟩ := actorIssued_at_pos hsup run (by rw [hlenD]; omega) hscr
        exact ⟨iS, dS, hiS⟩
    obtain ⟨iSig, dSig, hiSig⟩ := hSigIssued
    rw [hmem]
    rcases replayMem_cases w init f.history (flagAddr dst.val src.val) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
    · exfalso; exact hnoW iSig _ hiSig ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
    · have hval11 := protocol_store_val_pred
        (fun _ q _ val => q.region = bufReg `symm_flag → val = .of .nat 11) hsup
        (fun b code hb q m val hm hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k4ExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k4ExpectedBody] at hb; split at hb
                  · cases hb; unfold k4CtaCode at hm; split at hm
                    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h | h <;> first | (cases h; done) | (cases h; rfl)
                    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h <;> first | (cases h; done) | (cases h; rfl)
                  · cases hb
                | cons _ _ => simp [k4ExpectedBody] at hb
          | thread c g t =>
            cases c with | mk rb pids =>
              cases g with
              | zero =>
                cases pids with
                | nil => simp [k4ExpectedBody] at hb
                | cons pb rest =>
                  cases rest with
                  | nil =>
                    simp only [k4ExpectedBody] at hb; split at hb
                    · cases hb; simp [k4WaiterCode] at hm
                    · cases hb
                  | cons _ _ => simp [k4ExpectedBody] at hb
              | succ _ => simp [k4ExpectedBody] at hb
          | _ => simp [k4ExpectedBody] at hb)
        (fun b code hb src' dst' hm _ hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k4ExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k4ExpectedBody] at hb; split at hb
                  · cases hb; unfold k4CtaCode at hm; split at hm
                    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h | h <;> first | (cases h; done) | (injection h with _ hd; subst hd; exact absurd hreg buf_ne_flag)
                    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h <;> first | (cases h; done) | (injection h with _ hd; subst hd; exact absurd hreg buf_ne_flag)
                  · cases hb
                | cons _ _ => simp [k4ExpectedBody] at hb
          | thread c g t =>
            cases c with | mk rb pids =>
              cases g with
              | zero =>
                cases pids with
                | nil => simp [k4ExpectedBody] at hb
                | cons pb rest =>
                  cases rest with
                  | nil =>
                    simp only [k4ExpectedBody] at hb; split at hb
                    · cases hb; simp [k4WaiterCode] at hm
                    · cases hb
                  | cons _ _ => simp [k4ExpectedBody] at hb
              | succ _ => simp [k4ExpectedBody] at hb
          | _ => simp [k4ExpectedBody] at hb)
        run
      rw [hcellEq]
      exact hval11 _ (List.mem_of_getElem? hilast) alast (flagAddr dst.val src.val) mlast vlast rfl rfl

/-! ## 4. Constructive Completing Run (Hop-1 → Intra-Direct → Hop-2 Relay → Waiters) & `ImplementsAll ∧ Completes` -/

private theorem k4_run_direct_cta (w : CellWrites) (r pid : Nat)
    (hrel : k4IsRelay r pid = Bool.false)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k4Cta r pid) = some (.ready (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) r pid)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k4Symm w)
        (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k4Cta r pid) none ∧
      t.mem.cell (flagAddr (k4Peer r pid) (k4Seg r pid)) = .of .nat 11 ∧
      ∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr (k4Peer r pid) (k4Seg r pid) → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k4Symm w
  let body := k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k4Cta r pid
  simp only [k4CtaCode, hrel, Bool.false_eq_true, ↓reduceIte] at hpc
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_copy (env := env) (body := body) hpc hp hclean (k4_acc_buf a _ _) (k4_acc_buf a _ _)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k4_acc_buf a _ _) (k4_acc_buf a _ _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k4_acc_flag a _ _)
  obtain ⟨_, s4, r4, m4, _, p4, cl4, pc4⟩ :=
    run_finish (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_, ?_, fun q hreg hne => ?_⟩
  · rw [pc4, pc3, pc2, pc1]; simp [a, Function.update_idem]
  · rw [m4, m3]; dsimp only [env, mkEnv]; rw [w.read_same]
  · have hne1 : bufAddr (k4Peer r pid) (k4Seg r pid * 2) ≠ q := by intro h; subst h; exact buf_ne_flag hreg
    have hne2 : bufAddr (k4Peer r pid) (k4Seg r pid * 2 + 1) ≠ q := by intro h; subst h; exact buf_ne_flag hreg
    rw [m4, m3]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m2]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne2.symm, m1]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne1.symm]

private theorem k4_run_relay_cta (w : CellWrites) (r pid : Nat)
    (hrel : k4IsRelay r pid = Bool.true)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k4Cta r pid) = some (.ready (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) r pid)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hflag : s.mem.cell (flagAddr r (k4Seg r pid)) = .of .nat 11) :
    ∃ cs t, Run (Protocol.launch (mkEnv k4Symm w)
        (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k4Cta r pid) none ∧
      t.mem.cell (flagAddr (k4Peer r pid) (k4Seg r pid)) = .of .nat 11 ∧
      ∀ q, q.region = bufReg `symm_flag → q ≠ flagAddr (k4Peer r pid) (k4Seg r pid) → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k4Symm w
  let body := k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k4Cta r pid
  simp only [k4CtaCode, hrel, ↓reduceIte] at hpc
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k4_acc_flag a _ _) (by rw [hflag]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k4_acc_buf a _ _) (k4_acc_buf a _ _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_copy (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k4_acc_buf a _ _) (k4_acc_buf a _ _)
  obtain ⟨_, s4, r4, m4, _, p4, cl4, pc4⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3 (k4_acc_flag a _ _)
  obtain ⟨_, s5, r5, m5, _, p5, cl5, pc5⟩ :=
    run_finish (env := env) (body := body) (by rw [pc4, Function.update_self]) p4 cl4
  refine ⟨_, s5, run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 r5))), p5, cl5, ?_, ?_, fun q hreg hne => ?_⟩
  · rw [pc5, pc4, pc3, pc2, pc1]; simp [a, Function.update_idem]
  · rw [m5, m4]; dsimp only [env, mkEnv]; rw [w.read_same]
  · have hne1 : bufAddr (k4Peer r pid) (k4Seg r pid * 2) ≠ q := by intro h; subst h; exact buf_ne_flag hreg
    have hne2 : bufAddr (k4Peer r pid) (k4Seg r pid * 2 + 1) ≠ q := by intro h; subst h; exact buf_ne_flag hreg
    rw [m5, m4]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m3]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne2.symm, m2]
    dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne1.symm, m1]

private theorem k4_run_waiter (w : CellWrites) (r tx : Nat) {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k4Waiter r tx) = some (.ready (k4WaiterCode (.atomic .sys .acquire) r tx)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hflag : s.mem.cell (flagAddr r tx) = .of .nat 11) :
    ∃ cs t, Run (Protocol.launch (mkEnv k4Symm w)
        (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k4Waiter r tx) none ∧
      t.mem = s.mem := by
  let env := mkEnv k4Symm w
  let body := k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
  let a := k4Waiter r tx
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_wait (env := env) (body := body) hpc hp hclean (k4_acc_flag a _ _) (by rw [hflag]; rfl)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_finish (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1
  refine ⟨_, s2, run_trans r1 r2, p2, cl2, ?_, by rw [m2, m1]⟩
  rw [pc2, pc1]; simp [a, Function.update_idem]

/-- Helper: run a list of distinct waiting threads sequentially once all 12 flags are `11`. -/
private theorem k4_run_waiter_list (w : CellWrites) (ws : List (Nat × Nat))
    {s : Config (List Protocol.Instr)}
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hflags : ∀ r tx, (r, tx) ∈ ws → s.mem.cell (flagAddr r tx) = .of .nat 11)
    (hpcs : ∀ r tx, (r, tx) ∈ ws → s.pc (k4Waiter r tx) = some (.ready (k4WaiterCode (.atomic .sys .acquire) r tx)))
    (hnodup : ws.Nodup) :
    ∃ cs t, Run (Protocol.launch (mkEnv k4Symm w)
        (k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      (∀ a, t.pc a = if ∃ p ∈ ws, a = k4Waiter p.1 p.2 then none else s.pc a) := by
  induction ws generalizing s with
  | nil => exact ⟨[], s, Run.nil _, hp, hclean, fun _ => by simp⟩
  | cons hd tl ih =>
    rcases hd with ⟨r, tx⟩
    rw [List.nodup_cons] at hnodup
    obtain ⟨_, s1, r1, p1, cl1, pc1, m1⟩ :=
      k4_run_waiter w r tx (hpcs r tx (List.mem_cons_self ..)) hp hclean (hflags r tx (List.mem_cons_self ..))
    obtain ⟨_, s2, r2, p2, cl2, pc2⟩ := ih p1 cl1
      (fun r' tx' hm => by rw [m1]; exact hflags r' tx' (List.mem_cons_of_mem _ hm))
      (fun r' tx' hm => by
        rw [pc1, Function.update_of_ne]
        · exact hpcs r' tx' (List.mem_cons_of_mem _ hm)
        · intro heq; simp only [k4Waiter, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at heq
          rcases heq with ⟨⟨rfl, -⟩, -, rfl⟩; exact hnodup.1 hm)
      hnodup.2
    refine ⟨_, s2, run_trans r1 r2, p2, cl2, fun a => ?_⟩
    rw [pc2 a]
    by_cases htl : ∃ p ∈ tl, a = k4Waiter p.1 p.2
    · obtain ⟨p, hpM, rfl⟩ := htl
      simp only [show ∃ p' ∈ tl, k4Waiter p.1 p.2 = k4Waiter p'.1 p'.2 from ⟨p, hpM, rfl⟩, ↓reduceIte,
        show ∃ p' ∈ (r, tx) :: tl, k4Waiter p.1 p.2 = k4Waiter p'.1 p'.2 from ⟨p, List.mem_cons_of_mem _ hpM, rfl⟩]
    · simp only [htl, ↓reduceIte, pc1]
      by_cases hhd : a = k4Waiter r tx
      · subst a; simp
      · simp [hhd, htl]

/-- **Main K4 S4 Correctness Theorem:** The AST-derived 2×2 logical-node K4 launch (`k4Launch w`,
constructed directly from `References.K4AllGatherPush2D.program`) satisfies `ImplementsAll`
against `K4Result ∧ K4Flags` and `Completes` for every `CellWrites` and every zero-flag state. -/
theorem k4_implementsAll_completes (w : CellWrites) (init : DistState) (hfresh : K4FreshFlags init) :
    ImplementsAll (k4Launch w) init (fun f => K4Result init f.mem ∧ K4Flags f.mem) ∧
    Completes (k4Launch w) init := by
  have hsound : SoundLaunch (k4Launch w) := by
    rw [k4_launch_eq]
    exact protocol_sound k4Symm w _ (k4_dims _ _) (k4_supported _ _)
  have hdrf := k4_drf w init hfresh
  have hcomp : ∃ cs f, Run (k4Launch w) ((k4Launch w).initial init) cs f ∧ Complete f := by
    rw [k4_launch_eq]
    let env := mkEnv k4Symm w
    let body := k4ExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)
    let s0 := (Protocol.launch env body).initial init
    have hp0 : s0.pending = [] := rfl
    have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
    have hC0 : ∀ r p, r < 4 → p < 4 → p ≠ r →
        s0.pc (k4Cta r p) = some (.ready (k4CtaCode (.atomic .sys .release) (.atomic .sys .acquire) r p)) := by
      intro r p hr hp hne; simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, k4Cta, hr, hp, hne]
    -- Phase 1: 4 Hop-1 CTAs: (0,2)→flag(2,0), (2,0)→flag(0,2), (1,3)→flag(3,1), (3,1)→flag(1,3)
    obtain ⟨_, s1, r1, p1, cl1, pc1, f1, fr1⟩ := k4_run_direct_cta w 0 2 rfl (hC0 0 2 (by decide) (by decide) (by decide)) hp0 hcl0
    obtain ⟨_, s2, r2, p2, cl2, pc2, f2, fr2⟩ := k4_run_direct_cta w 2 0 rfl (by rw [pc1, Function.update_of_ne (by decide)]; exact hC0 2 0 (by decide) (by decide) (by decide)) p1 cl1
    obtain ⟨_, s3, r3, p3, cl3, pc3, f3, fr3⟩ := k4_run_direct_cta w 1 3 rfl (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 1 3 (by decide) (by decide) (by decide)) p2 cl2
    obtain ⟨_, s4, r4, p4, cl4, pc4, f4, fr4⟩ := k4_run_direct_cta w 3 1 rfl (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 3 1 (by decide) (by decide) (by decide)) p3 cl3
    -- Phase 2: 4 Intra-Node Direct CTAs: (0,1)→flag(1,0), (1,0)→flag(0,1), (2,3)→flag(3,2), (3,2)→flag(2,3)
    obtain ⟨_, s5, r5, p5, cl5, pc5, f5, fr5⟩ := k4_run_direct_cta w 0 1 rfl (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 0 1 (by decide) (by decide) (by decide)) p4 cl4
    obtain ⟨_, s6, r6, p6, cl6, pc6, f6, fr6⟩ := k4_run_direct_cta w 1 0 rfl (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 1 0 (by decide) (by decide) (by decide)) p5 cl5
    obtain ⟨_, s7, r7, p7, cl7, pc7, f7, fr7⟩ := k4_run_direct_cta w 2 3 rfl (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 2 3 (by decide) (by decide) (by decide)) p6 cl6
    obtain ⟨_, s8, r8, p8, cl8, pc8, f8, fr8⟩ := k4_run_direct_cta w 3 2 rfl (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 3 2 (by decide) (by decide) (by decide)) p7 cl7
    -- Phase 3: 4 Hop-2 Relay CTAs: (0,3) waits flag(0,2) → flag(1,2); (1,2) waits flag(1,3) → flag(0,3); (2,1) waits flag(2,0) → flag(3,0); (3,0) waits flag(3,1) → flag(2,1)
    have hfl02_8 : s8.mem.cell (flagAddr 0 2) = .of .nat 11 := by rw [fr8 _ rfl (flagAddr_ne_of_ne (by decide)), fr7 _ rfl (flagAddr_ne_of_ne (by decide)), fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)), fr4 _ rfl (flagAddr_ne_of_ne (by decide)), fr3 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f2
    have hfl13_8 : s8.mem.cell (flagAddr 1 3) = .of .nat 11 := by rw [fr8 _ rfl (flagAddr_ne_of_ne (by decide)), fr7 _ rfl (flagAddr_ne_of_ne (by decide)), fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f4
    have hfl20_8 : s8.mem.cell (flagAddr 2 0) = .of .nat 11 := by rw [fr8 _ rfl (flagAddr_ne_of_ne (by decide)), fr7 _ rfl (flagAddr_ne_of_ne (by decide)), fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)), fr4 _ rfl (flagAddr_ne_of_ne (by decide)), fr3 _ rfl (flagAddr_ne_of_ne (by decide)), fr2 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f1
    have hfl31_8 : s8.mem.cell (flagAddr 3 1) = .of .nat 11 := by rw [fr8 _ rfl (flagAddr_ne_of_ne (by decide)), fr7 _ rfl (flagAddr_ne_of_ne (by decide)), fr6 _ rfl (flagAddr_ne_of_ne (by decide)), fr5 _ rfl (flagAddr_ne_of_ne (by decide)), fr4 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f3
    obtain ⟨_, s9, r9, p9, cl9, pc9, f9, fr9⟩ := k4_run_relay_cta w 0 3 rfl (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 0 3 (by decide) (by decide) (by decide)) p8 cl8 hfl02_8
    obtain ⟨_, s10, r10, p10, cl10, pc10, f10, fr10⟩ := k4_run_relay_cta w 1 2 rfl (by rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 1 2 (by decide) (by decide) (by decide)) p9 cl9 (by rw [fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl13_8)
    obtain ⟨_, s11, r11, p11, cl11, pc11, f11, fr11⟩ := k4_run_relay_cta w 2 1 rfl (by rw [pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 2 1 (by decide) (by decide) (by decide)) p10 cl10 (by rw [fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl20_8)
    obtain ⟨_, s12, r12, p12, cl12, pc12, f12, fr12⟩ := k4_run_relay_cta w 3 0 rfl (by rw [pc11, Function.update_of_ne (by decide), pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hC0 3 0 (by decide) (by decide) (by decide)) p11 cl11 (by rw [fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl31_8)
    -- Phase 4: All 12 Waiter Threads!
    let allWaiters : List (Nat × Nat) :=
      [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 3), (3, 0), (3, 1), (3, 2)]
    obtain ⟨_, s13, r13, p13, _, pc13⟩ := k4_run_waiter_list w allWaiters p12 cl12
      (fun r tx hm => by
        simp only [allWaiters, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
        rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide)), fr8 _ rfl (flagAddr_ne_of_ne (by decide)), fr7 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f6
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl02_8
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f10
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide)), fr8 _ rfl (flagAddr_ne_of_ne (by decide)), fr7 _ rfl (flagAddr_ne_of_ne (by decide)), fr6 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f5
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f9
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl13_8
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl20_8
        · exact f12
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f8
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f11
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide))]; exact hfl31_8
        · rw [fr12 _ rfl (flagAddr_ne_of_ne (by decide)), fr11 _ rfl (flagAddr_ne_of_ne (by decide)), fr10 _ rfl (flagAddr_ne_of_ne (by decide)), fr9 _ rfl (flagAddr_ne_of_ne (by decide)), fr8 _ rfl (flagAddr_ne_of_ne (by decide))]; exact f7)
      (fun r tx hm => by
        rw [pc12, Function.update_of_ne (by intro h; cases h), pc11, Function.update_of_ne (by intro h; cases h),
            pc10, Function.update_of_ne (by intro h; cases h), pc9, Function.update_of_ne (by intro h; cases h),
            pc8, Function.update_of_ne (by intro h; cases h), pc7, Function.update_of_ne (by intro h; cases h),
            pc6, Function.update_of_ne (by intro h; cases h), pc5, Function.update_of_ne (by intro h; cases h),
            pc4, Function.update_of_ne (by intro h; cases h), pc3, Function.update_of_ne (by intro h; cases h),
            pc2, Function.update_of_ne (by intro h; cases h), pc1, Function.update_of_ne (by intro h; cases h)]
        simp only [allWaiters, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
        rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
          simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, k4Waiter])
      (by decide)
    have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
      (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10 (run_trans r11 (run_trans r12 r13)))))))))))
    refine ⟨_, s13, hrun, ?_, by rw [p13]; intro o ho; cases ho⟩
    intro a
    rw [pc13 a]
    split
    · rfl
    · rename_i hnw
      rw [pc12, pc11, pc10, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
      cases a with
      | cta c =>
        cases c with | mk r pids =>
          cases pids with
          | nil => simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta]
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases h : r < 4 ∧ pid < 4 ∧ pid ≠ r
              · rcases h with ⟨hr, hp, hne⟩
                interval_cases r <;> interval_cases pid <;>
                  first | exact absurd rfl hne | simp [Function.update, k4Cta]
              · have hneC : ∀ r' p', r' < 4 → p' < 4 → p' ≠ r' → Agent.cta ⟨r, [pid]⟩ ≠ k4Cta r' p' := by
                  intro r' p' hr' hp' hne' heq; cases heq; exact h ⟨hr', hp', hne'⟩
                simp only [
                  Function.update_of_ne (hneC 3 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 2 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 1 2 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 0 3 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 3 2 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 2 3 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 3 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 1 3 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 2 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hneC 0 2 (by decide) (by decide) (by decide))]
                simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, if_neg h]
            | cons _ _ => simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta]
      | thread c g tx =>
        cases c with | mk r pids =>
          cases g with
          | zero =>
            cases pids with
            | nil => simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta]
            | cons pid rest =>
              cases rest with
              | nil =>
                by_cases h : r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r
                · exfalso; rcases h with ⟨hr, rfl, htx, hne⟩
                  apply hnw; interval_cases pid <;> interval_cases tx <;>
                    first | exact absurd rfl hne | exact ⟨(_, _), by simp [allWaiters], rfl⟩
                · simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta, if_neg h]
              | cons _ _ => simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta]
          | succ _ => simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta]
      | _ => simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, Function.update, k4Cta]
  obtain ⟨cs, f, run, done⟩ := hcomp
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k4_no_fault w init hfresh r⟩,
          fun _ _ r d => k4_post w init hfresh r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 5. Concrete Non-Vacuity Witness (8 Distinct Int32 Inputs Across 2×2 Logical Nodes) -/

def witnessInit : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `symm_buf then
        if p.offset / 2 = r then .of .int (Int.ofNat (p.offset + 1)) else .of .int 0
      else .of .nat 0
    | _ => .of .nat 0

theorem witness_initial_not_result : ¬ K4Result witnessInit witnessInit := by
  intro h
  have h12 := h 1 2 0  -- Diagonal 2-hop cell `(dst=1, src=2)`!
  simp [witnessInit, bufAddr, MemCell.of] at h12

theorem witness_fresh : K4FreshFlags witnessInit := by
  intro r p _; simp [witnessInit, flagAddr, buf_ne_flag.symm]

/-- Concrete 2×2 non-vacuity witness on 8 distinct int32 inputs (`1..8`), exercising all 4
diagonal 2-hop relays: initial state fails `K4Result` on diagonal `(dst=1, src=2)`, and `k4Launch`
completes race-free with exact readback across all 4 × 4 × 2 cells. -/
theorem k4_concrete_witness :
    ¬ K4Result witnessInit witnessInit ∧
    ∃ cs f, Run (k4Launch stdCells) ((k4Launch stdCells).initial witnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k4Launch stdCells) f.history ∧
      K4Result witnessInit f.mem ∧ K4Flags f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k4_implementsAll_completes stdCells witnessInit witness_fresh
  obtain ⟨hres, hfl⟩ := hpost cs f run done
  exact ⟨witness_initial_not_result, cs, f, run, done, hnr, hres, hfl⟩

/-! ## 6. AST Negative Controls Directly on `K4AllGatherPush2D.program` (One Kind of Change, Every Site) -/

/-- Mutated K4 AST with `scope="sys"` downgraded to `scope="gpu"`. -/
def k4SpecGpu : Program := Program.mutateKwString `scope "sys" "gpu" k4Spec

/-- Mutated K4 AST with `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k4SpecVolatile : Program := Program.mutateKwString `semantics "acquire" "volatile" k4Spec

private theorem k4SpecGpu_valid :
    k4SpecGpu.accepted = Bool.true ∧ k4SpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k4SpecVolatile_valid :
    k4SpecVolatile.accepted = Bool.true ∧ k4SpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k4_gpu_body_eq :
    astBody k4SpecGpu 4 k4Symm (emptyState 4) k4Actors =
      k4ExpectedBody (.atomic .gpu .release) (.atomic .gpu .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k4Actors, k4ExpectedBody]
          by_cases h : r < 4 ∧ pid < 4 ∧ pid ≠ r
          · rw [if_pos h, if_pos h]
            rcases h with ⟨hr, hp, hne⟩
            have hl : lowerProgramAgent k4SpecGpu r 4 [pid] [0, 0, 0] k4Symm (k4Cta r pid) (emptyState 4) =
                .ok (k4CtaCode (.atomic .gpu .release) (.atomic .gpu .acquire) r pid) := by
              rw [← k4CtaSymCode_map]
              exact lowerProgramAgent_eq_of_checkSym k4SpecGpu_valid.1 k4SpecGpu_valid.2
                rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound r _)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | decide +kernel)
            change (lowerProgramAgent k4SpecGpu r 4 [pid] [0, 0, 0] k4Symm (k4Cta r pid) (emptyState 4)).toOption = _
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
            simp only [astBody, k4Actors, k4ExpectedBody]
            by_cases h : r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r
            · rw [if_pos h, if_pos h]
              rcases h with ⟨hr, rfl, htx, hne⟩
              have hl : lowerProgramAgent k4SpecGpu pid 4 [pid] [tx, 0, 0] k4Symm (k4Waiter pid tx) (emptyState 4) =
                  .ok (k4WaiterCode (.atomic .gpu .acquire) pid tx) := by
                rw [← k4WaiterSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k4SpecGpu_valid.1 k4SpecGpu_valid.2
                  rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound pid _)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | decide +kernel)
              change (lowerProgramAgent k4SpecGpu pid 4 [pid] [tx, 0, 0] k4Symm (k4Waiter pid tx) (emptyState 4)).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k4Actors, k4ExpectedBody]
  | _ => rfl

private theorem k4_volatile_body_eq :
    astBody k4SpecVolatile 4 k4Symm (emptyState 4) k4Actors =
      k4ExpectedBody (.atomic .sys .release) .plain := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k4Actors, k4ExpectedBody]
          by_cases h : r < 4 ∧ pid < 4 ∧ pid ≠ r
          · rw [if_pos h, if_pos h]
            rcases h with ⟨hr, hp, hne⟩
            have hl : lowerProgramAgent k4SpecVolatile r 4 [pid] [0, 0, 0] k4Symm (k4Cta r pid) (emptyState 4) =
                .ok (k4CtaCode (.atomic .sys .release) .plain r pid) := by
              rw [← k4CtaSymCode_map]
              exact lowerProgramAgent_eq_of_checkSym k4SpecVolatile_valid.1 k4SpecVolatile_valid.2
                rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound r _)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                (by interval_cases r <;> interval_cases pid <;> first | exact absurd rfl hne | decide +kernel)
            change (lowerProgramAgent k4SpecVolatile r 4 [pid] [0, 0, 0] k4Symm (k4Cta r pid) (emptyState 4)).toOption = _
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
            simp only [astBody, k4Actors, k4ExpectedBody]
            by_cases h : r < 4 ∧ pid = r ∧ tx < 4 ∧ tx ≠ r
            · rw [if_pos h, if_pos h]
              rcases h with ⟨hr, rfl, htx, hne⟩
              have hl : lowerProgramAgent k4SpecVolatile pid 4 [pid] [tx, 0, 0] k4Symm (k4Waiter pid tx) (emptyState 4) =
                  .ok (k4WaiterCode .plain pid tx) := by
                rw [← k4WaiterSymCode_map]
                exact lowerProgramAgent_eq_of_checkSym k4SpecVolatile_valid.1 k4SpecVolatile_valid.2
                  rfl (symmSound_of_symmOfNames k4SymmNames) (noMeta_sound pid _)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
                  (by interval_cases pid <;> interval_cases tx <;> first | exact absurd rfl hne | decide +kernel)
              change (lowerProgramAgent k4SpecVolatile pid 4 [pid] [tx, 0, 0] k4Symm (k4Waiter pid tx) (emptyState 4)).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k4Actors, k4ExpectedBody]
  | _ => rfl

/-- Shared 2-hop relay payload-race witness for K4 negative controls:
Hop-1 CTA `(2, 0)` pushes `bufAddr 2 4 → bufAddr 0 4` and releases `flagAddr 0 2 = 11`,
then Hop-2 Relay CTA `(0, 3)` waits on `flagAddr 0 2 == 11` and loads `bufAddr 0 4`!
Whenever `(sm, wm)` fails `Mode.Pairs` across ranks 2 and 0, this yields an S4 **payload `DataRace`**
on `bufAddr 0 4`! -/
private theorem k4_neg_relay_payload_race (sm wm : Dist.Mode) (w : CellWrites) (init : DistState)
    (hnpairs : ¬ Mode.Pairs .global (bufAddr 0 4) (k4Cta 2 0) (k4Cta 0 3) sm wm) :
    ¬ DRF (Protocol.launch (mkEnv k4Symm w) (k4ExpectedBody sm wm)) init := by
  intro hdrf
  let env := mkEnv k4Symm w
  let body := k4ExpectedBody sm wm
  let s0 := (Protocol.launch env body).initial init
  let aH1 := k4Cta 2 0
  let aH2 := k4Cta 0 3
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hpc1 : s0.pc aH1 = some (.ready
      [.copy (bufAddr 2 4) (bufAddr 0 4),
       .copy (bufAddr 2 5) (bufAddr 0 5),
       .emit (.access .store (flagAddr 0 2) sm) (.store (.of .nat 11))]) := by
    simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, aH1, k4Cta, k4CtaCode, k4IsRelay, k4Peer, k4Seg]
  obtain ⟨_, s1, r1, m1, h1, p1, cl1, pc1⟩ :=
    run_copy (env := env) (body := body) hpc1 hp0 hcl0 (k4_acc_buf aH1 _ _) (k4_acc_buf aH1 _ _)
  obtain ⟨_, s2, r2, m2, h2, p2, cl2, pc2⟩ :=
    run_copy (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k4_acc_buf aH1 _ _) (k4_acc_buf aH1 _ _)
  obtain ⟨_, s3, r3, m3, h3, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k4_acc_flag aH1 _ _)
  have hne21 : aH2 ≠ aH1 := by decide
  have hpc2 : s3.pc aH2 = some (.ready
      [.emit (.wait (.word (flagAddr 0 2)) .eq 11 wm) .noValue,
       .copy (bufAddr 0 4) (bufAddr 1 4),
       .copy (bufAddr 0 5) (bufAddr 1 5),
       .emit (.access .store (flagAddr 1 2) sm) (.store (.of .nat 11))]) := by
    rw [pc3, Function.update_of_ne hne21, pc2, Function.update_of_ne hne21, pc1, Function.update_of_ne hne21]
    simp [s0, Launch.initial, Protocol.launch, body, k4ExpectedBody, aH2, k4Cta, k4CtaCode, k4IsRelay, k4Peer, k4Seg]
  obtain ⟨_, s4, r4, m4, h4, p4, cl4, pc4⟩ :=
    run_emit_wait (env := env) (body := body) hpc2 p3 cl3 (k4_acc_flag aH2 _ _)
      (by rw [m3]; dsimp only [env, mkEnv]; rw [w.read_same]; rfl)
  obtain ⟨_, s5, r5, _, h5, _, _, _⟩ :=
    run_copy (env := env) (body := body) (by rw [pc4, Function.update_self]) p4 cl4 (k4_acc_buf aH2 _ _) (k4_acc_buf aH2 _ _)
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 r5)))
  have hhist : s5.history =
      [.segment aH1 ∅ ∅, .issued aH1 ⟨aH1, .access .load (bufAddr 2 4) .plain, .noValue⟩,
       .segment aH1 ∅ ∅, .issued aH1 ⟨aH1, .access .store (bufAddr 0 4) .plain, .store (s0.mem.cell (bufAddr 2 4))⟩,
       .segment aH1 ∅ ∅, .issued aH1 ⟨aH1, .access .load (bufAddr 2 5) .plain, .noValue⟩,
       .segment aH1 ∅ ∅, .issued aH1 ⟨aH1, .access .store (bufAddr 0 5) .plain, .store (s1.mem.cell (bufAddr 2 5))⟩,
       .segment aH1 ∅ ∅, .issued aH1 ⟨aH1, .access .store (flagAddr 0 2) sm, .store (.of .nat 11)⟩,
       .segment aH2 ∅ ∅, .issued aH2 ⟨aH2, .wait (.word (flagAddr 0 2)) .eq 11 wm, .noValue⟩,
       .segment aH2 ∅ ∅, .issued aH2 ⟨aH2, .access .load (bufAddr 0 4) .plain, .noValue⟩,
       .segment aH2 ∅ ∅, .issued aH2 ⟨aH2, .access .store (bufAddr 1 4) .plain, .store (s4.mem.cell (bufAddr 0 4))⟩] := by
    rw [h5, h4, h3, h2, h1]; rfl
  apply hdrf _ _ hrun
  -- Index 3: Hop-1 plain store to `bufAddr 0 4`; Index 13: Hop-2 plain load from `bufAddr 0 4`!
  refine ⟨3, 13, _, _, bufAddr 0 4, .store, .load, .plain, .plain, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s5.history, SupportedOcc x := protocol_history_supported (k4_supported sm wm) hrun
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i ≤ 9)
    (fun i j x y _ hx hy hprog hi => by
      rw [hhist] at hx hy
      have hi' : i < 10 := by omega
      interval_cases i <;> (
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        by_cases hj : j < 10
        · omega
        · by_cases hj16 : j < 16
          · interval_cases j <;> (
              simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
              simp [Occurrence.program?] at hprog
              exact absurd hprog.symm hne21)
          · have hlen := (List.getElem?_eq_some_iff.mp hy).1; simp at hlen; omega))
    (fun i j a1 a2 q m1 m2 v1 n2 _ hi hj hpairs hile => by
      rw [hhist] at hi hj
      by_cases hj10 : j < 10
      · omega
      · by_cases hj16 : j < 16
        · interval_cases j
          all_goals try (simp at hj; done)
          -- Only `j = 11` is a wait (`aH2` wait on `flagAddr 0 2`)!
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
            Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hj
          rcases hj with ⟨rfl, -, ⟨rfl, -, -, rfl⟩, -⟩
          have hi' : i < 10 := by omega
          interval_cases i
          all_goals (
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq,
              Occurrence.issued.injEq, Emission.mk.injEq, Event.access.injEq] at hi
            try (cases hi; done)
            try (exact absurd hi.2.2.1.1 (by decide))
            try (exact absurd hi.2.2.1.2.1 (bufAddr_ne_flagAddr _ _ _ _)))
          -- Only `i = 9` is a store to `flagAddr 0 2`!
          rcases hi with ⟨rfl, -, ⟨-, -, rfl⟩, -⟩
          exact absurd hpairs hnpairs
        · have hlen := (List.getElem?_eq_some_iff.mp hj).1; simp at hlen; omega)
    3 13 hhb (by omega)
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` directly in `K4AllGatherPush2D.program`):**
Mutating `"sys"` to `"gpu"` in the elaborated K4 AST yields an S4 **2-hop relay payload `DataRace`**
on `symm_buf[0, 4]` (`¬ DRF`). -/
theorem k4_neg_scope_gpu (w : CellWrites) (init : DistState) :
    ¬ DRF (k4LaunchOf k4SpecGpu w) init := by
  unfold k4LaunchOf astLaunch
  rw [k4_gpu_body_eq]
  exact k4_neg_relay_payload_race (.atomic .gpu .release) (.atomic .gpu .acquire) w init
    (by simp [Mode.Pairs, Scope.covers, k4Cta, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K4AllGatherPush2D.program`):**
Mutating `"acquire"` to `"volatile"` in the elaborated K4 AST lowers `T.wait_eq` to a W1 `.plain`
poll, yielding an S4 **2-hop relay payload `DataRace`** on `symm_buf[0, 4]` (`¬ DRF`). -/
theorem k4_neg_volatile_wait (w : CellWrites) (init : DistState) :
    ¬ DRF (k4LaunchOf k4SpecVolatile w) init := by
  unfold k4LaunchOf astLaunch
  rw [k4_volatile_body_eq]
  exact k4_neg_relay_payload_race (.atomic .sys .release) .plain w init
    (by simp [Mode.Pairs])

#axiomsClean k4Spec_valid
#axiomsClean k4_barriers_lower
#axiomsClean k4_inactive_wait_thread_empty
#axiomsClean k4_body_eq
#axiomsClean k4_drf
#axiomsClean k4_no_fault
#axiomsClean k4_post
#axiomsClean k4_implementsAll_completes
#axiomsClean k4_concrete_witness
#axiomsClean k4_neg_scope_gpu
#axiomsClean k4_neg_volatile_wait

/--
info: Trust assumptions used by k4_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k4_implementsAll_completes
/--
info: Trust assumptions used by k4_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k4_neg_scope_gpu
/--
info: Trust assumptions used by k4_neg_volatile_wait:
  none
-/
#guard_msgs in #print_trust_assumptions k4_neg_volatile_wait

end VeriTile.Bench.TileScaleTutorials.T03.K4Correct
