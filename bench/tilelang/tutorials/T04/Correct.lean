import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T04.References.K6AllToAll
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 04 (K6) — DeepSeek-Style BF16 All-to-All S4 Proof (#2587 Part 2)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) and completion (`Completes`)
for **both** Dispatch (`MODE = 0`) and Combine (`MODE = 1`), plus **end-to-end Dispatch → Combine
Round-Trip token restoration**, on the elaborated `tilescale { ... }` quotation
`References.K6AllToAll.program` (a project-authored port targeting TileScale `71e71457`; the
pinned upstream TileScale tree has no such tutorial), lowered through the bench-local AST
lowerer in `Common.lean` reusing `#2595`/`#2655`'s argument, expression, and row lowerers
(not `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or `wait_eq`).

## Scope disclosure (BF16 Dispatch & Combine only, reduced fixed routing instance)
- **Project-authored port & bench-local AST lowering:** `References.K6AllToAll.program` is a
  project-authored port of repaired T04. `k6DispatchLaunch`/`k6CombineLaunch` lower directly
  against the run's initial state `init` via `Common.lean`'s bench-local lowerer (`T.sync_threads`
  emits no runtime instruction under A5(a) CTA abstraction while verified via `TileLangSync.blockBarrier`;
  CTA actors run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` loop fuel 64).
- **BF16-only scope:** Covers the complete repaired BF16 Dispatch (`MODE = 0`) and Combine
  (`MODE = 1`) protocol of `References.K6AllToAll.program`. The optional inline
  `--online_quant_fp8` pointer-reinterpretation branch of `04-deepseek-infer-all2all-fixed.py`
  is outside TileScale `71e71457` `T.Tensor` typing (disclosed in `T04/REPORT.md`).
- **Reduced geometry & one fixed asymmetric routing instance:** Proved for one reduced
  2-rank instance (`WORLD_SIZE = 2`, `HIDDEN = 2`, `MAX_M = 2`, `NUM_TOT_EXPERTS = 2`,
  `EXPERTS_PER_RANK = 1`, `CALL_COUNT = 2`, `ACT_POS = 0`, `THREADS = 128`,
  `dtype = "bfloat16"`, `reach := .global`) under explicit initial-state metadata preconditions
  `K6DispatchMeta init` and `K6CombineMeta init` fixing one concrete 1/1/2/0 asymmetric routing
  instance (`send_splits_cumsum[0] = [0, 1, 2]`, `send_splits_cumsum[1] = [0, 2, 2]`, exercising
  a 1-row local route, a 1-row remote route, a 2-row remote route, and a **0-row empty route**),
  not arbitrary dynamic split tables.
- **Static shape folding:** `Program.foldStaticParamConds` folds only constant integer-equality
  conditionals in bound parameter shapes (`MAX_M if MODE == 0 else DATA_BANK_ROWS`, etc.);
  all kernel body statements remain untouched from `References.K6AllToAll.program`.
- **AST negative controls directly on `K6AllToAll.program` (one kind of change, applied to every
  matching site):**
  1. `k6_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` directly in `k6DispatchSpec`
     yields a reachable S4 `DataRace` (`¬ DRF`) on `signal`.
  2. `k6_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"`
     directly in `k6DispatchSpec` yields a reachable S4 `DataRace` (`¬ DRF`) on `signal`.

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T04.Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T04.References

/-! ## 1. Addresses, Symmetric Heap, Routing Metadata, and AST Specialization -/

def sendAddr (r off : Nat) : Addr := ⟨.global r, bufReg `send_tensor, off⟩
def dataSrcAddr (r off : Nat) : Addr := ⟨.global r, bufReg `data_src, off⟩
def dataDstAddr (r off : Nat) : Addr := ⟨.global r, bufReg `data_dst, off⟩
def splitsSrcAddr (r off : Nat) : Addr := ⟨.global r, bufReg `splits_src, off⟩
def splitsDstAddr (r off : Nat) : Addr := ⟨.global r, bufReg `splits_dst, off⟩
def sigAddr (r off : Nat) : Addr := ⟨.global r, bufReg `signal, off⟩
def cumsumAddr (r off : Nat) : Addr := ⟨.global r, bufReg `send_splits_cumsum, off⟩
def recvOffAddr (r off : Nat) : Addr := ⟨.global r, bufReg `recv_offset, off⟩

def k6SymmNames : List Name := [`data_src, `data_dst, `splits_src, `splits_dst, `signal]

def k6Symm : RegionName → Bool := symmOfNames k6SymmNames

private def k6AllRegions : List Name :=
  [`send_tensor, `data_src, `data_dst, `splits_src, `splits_dst, `signal]

private theorem send_ne_dataSrc : bufReg `send_tensor ≠ bufReg `data_src := regName_ne
private theorem send_ne_dataDst : bufReg `send_tensor ≠ bufReg `data_dst := regName_ne
private theorem send_ne_splitsSrc : bufReg `send_tensor ≠ bufReg `splits_src := regName_ne
private theorem send_ne_splitsDst : bufReg `send_tensor ≠ bufReg `splits_dst := regName_ne
private theorem send_ne_sig : bufReg `send_tensor ≠ bufReg `signal := regName_ne
private theorem dataSrc_ne_dataDst : bufReg `data_src ≠ bufReg `data_dst := regName_ne
private theorem dataSrc_ne_splitsSrc : bufReg `data_src ≠ bufReg `splits_src := regName_ne
private theorem dataSrc_ne_splitsDst : bufReg `data_src ≠ bufReg `splits_dst := regName_ne
private theorem dataSrc_ne_sig : bufReg `data_src ≠ bufReg `signal := regName_ne
private theorem dataDst_ne_splitsSrc : bufReg `data_dst ≠ bufReg `splits_src := regName_ne
private theorem dataDst_ne_splitsDst : bufReg `data_dst ≠ bufReg `splits_dst := regName_ne
private theorem dataDst_ne_sig : bufReg `data_dst ≠ bufReg `signal := regName_ne
private theorem splitsSrc_ne_splitsDst : bufReg `splits_src ≠ bufReg `splits_dst := regName_ne
private theorem splitsSrc_ne_sig : bufReg `splits_src ≠ bufReg `signal := regName_ne
private theorem splitsDst_ne_sig : bufReg `splits_dst ≠ bufReg `signal := regName_ne
private theorem cumsum_ne_recvOff : bufReg `send_splits_cumsum ≠ bufReg `recv_offset := regName_ne
private theorem send_ne_cumsum : bufReg `send_tensor ≠ bufReg `send_splits_cumsum := regName_ne
private theorem dataDst_ne_cumsum : bufReg `data_dst ≠ bufReg `send_splits_cumsum := regName_ne
private theorem sig_ne_cumsum : bufReg `signal ≠ bufReg `send_splits_cumsum := regName_ne
private theorem send_ne_recvOff : bufReg `send_tensor ≠ bufReg `recv_offset := regName_ne
private theorem sig_ne_recvOff : bufReg `signal ≠ bufReg `recv_offset := regName_ne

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

private theorem k6_bufReg_inj {n1 n2 : Name}
    (h1 : n1 ∈ k6AllRegions) (h2 : n2 ∈ k6AllRegions)
    (heq : bufReg n1 = bufReg n2) : n1 = n2 := by
  simp only [k6AllRegions, List.mem_cons, List.not_mem_nil, or_false] at h1 h2
  rcases h1 with rfl | rfl | rfl | rfl | rfl | rfl <;>
  rcases h2 with rfl | rfl | rfl | rfl | rfl | rfl <;>
  first | rfl | exact absurd heq regName_ne

private theorem k6_symAddr_toAddr_inj {a b : SymAddr}
    (ha : a.region ∈ k6AllRegions) (hb : b.region ∈ k6AllRegions)
    (heq : a.toAddr = b.toAddr) : a = b := by
  cases a with | mk sp1 r1 o1 =>
  cases b with | mk sp2 r2 o2 =>
  have hsp : sp1 = sp2 := congrArg Addr.space heq
  have hreg : bufReg r1 = bufReg r2 := congrArg Addr.region heq
  have hoff : o1 = o2 := congrArg Addr.offset heq
  have hr := k6_bufReg_inj ha hb hreg
  subst hsp; subst hr; subst hoff; rfl

private def symInstrStores : SymInstr → List (Option SymAddr)
  | .copy _ dst => [none, some dst]
  | .store p _ _ => [some p]
  | .waitEq _ _ _ => [none]

private def symStoreAddrs (code : List SymInstr) : List (Option SymAddr) :=
  code.flatMap symInstrStores

private theorem scriptTrace_store_eq_symStoreAddrs (a : Agent) (code : List SymInstr) :
    ∀ (pos : Nat) (p : Addr) (m : Dist.Mode),
      (scriptTrace a (code.map SymInstr.toInstr))[pos]? = some (a, Event.access .store p m) →
      ∃ sp : SymAddr, (symStoreAddrs code)[pos]? = some (some sp) ∧ sp.toAddr = p := by
  induction code with
  | nil => intro pos p m h; simp [scriptTrace] at h
  | cons ins tl ih =>
    intro pos p m h
    cases ins with
    | copy src dst =>
      simp only [List.map_cons, SymInstr.toInstr, scriptTrace, symStoreAddrs, List.flatMap_cons,
        symInstrStores, List.cons_append, List.nil_append] at h ⊢
      cases pos with
      | zero => simp at h
      | succ pos' =>
        cases pos' with
        | zero =>
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq,
            Prod.mk.injEq, Event.access.injEq] at h
          exact ⟨dst, rfl, h.2.2.1⟩
        | succ n =>
          exact ih n p m (by simpa [scriptTrace] using h)
    | store q sm v =>
      simp only [List.map_cons, SymInstr.toInstr, scriptTrace, symStoreAddrs, List.flatMap_cons,
        symInstrStores, List.cons_append, List.nil_append] at h ⊢
      cases pos with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq,
          Event.access.injEq] at h
        exact ⟨q, rfl, h.2.2.1⟩
      | succ n =>
        exact ih n p m (by simpa [scriptTrace] using h)
    | waitEq q n wm =>
      simp only [List.map_cons, SymInstr.toInstr, scriptTrace, symStoreAddrs, List.flatMap_cons,
        symInstrStores, List.cons_append, List.nil_append] at h ⊢
      cases pos with
      | zero => simp at h
      | succ k =>
        exact ih k p m (by simpa [scriptTrace] using h)

def k6Spec? (mode : Nat) : Except String Program := do
  let p ← K6AllToAll.program.bind
    [(`WORLD_SIZE, .integer 2), (`HIDDEN, .integer 2), (`MAX_M, .integer 2),
     (`NUM_TOT_EXPERTS, .integer 2), (`MODE, .integer mode),
     (`CALL_COUNT, .integer 2), (`ACT_POS, .integer 0), (`THREADS, .integer 128)]
  pure (Program.foldStaticParamConds p)

def k6DispatchSpec : Program := (k6Spec? 0).toOption.getD K6AllToAll.program
def k6CombineSpec : Program := (k6Spec? 1).toOption.getD K6AllToAll.program

theorem k6Spec_valid :
    k6Spec? 0 = .ok k6DispatchSpec ∧
    k6DispatchSpec.accepted = Bool.true ∧
    k6DispatchSpec.noncoherentLoadsAccepted = Bool.true ∧
    k6Spec? 1 = .ok k6CombineSpec ∧
    k6CombineSpec.accepted = Bool.true ∧
    k6CombineSpec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel, rfl, by decide +kernel, by decide +kernel⟩

/-- All 4 `T.sync_threads()` barriers extracted from verbatim `K6AllToAll.program` lower via
`Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
theorem k6_barriers_lower (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    let expected := some (Primitive.Instance.barrier
      (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
      (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
        (.atomic .cta .acquire)) Bool.false)
    (extractBarriers K6AllToAll.program).map (fun s => lowerBlockBarrierStmt s x) =
      [expected, expected, expected, expected] := by
  have hbar : extractBarriers K6AllToAll.program =
      [.invoke `T.sync_threads [], .invoke `T.sync_threads [],
       .invoke `T.sync_threads [], .invoke `T.sync_threads []] := rfl
  rw [hbar]
  simp only [List.map_cons, List.map_nil, syncThreads_lower_tilelangSync x hi he ht hw]

def k6DispatchMetaRead (r : Nat) : Name → Nat → Option Int
  | `send_splits_cumsum, 0 => some 0
  | `send_splits_cumsum, 1 => some (if r == 0 then 1 else 2)
  | `send_splits_cumsum, 2 => some 2
  | _, _ => none

/-- Dispatch asymmetric routing metadata state for AST lowering:
- Rank 0: `send_splits_cumsum = [0, 1, 2]` (1 row to rank 0, 1 row to rank 1)
- Rank 1: `send_splits_cumsum = [0, 2, 2]` (2 rows to rank 0, 0 rows to rank 1) -/
def k6DispatchMetaState : DistState where
  numRanks := 2
  context := (emptyState 2).context
  cell p :=
    match p.space with
    | .global 0 =>
      if p.region = bufReg `send_splits_cumsum then
        match p.offset with
        | 0 => .of .int 0 | 1 => .of .int 1 | 2 => .of .int 2 | _ => .of .nat 0
      else .of .nat 0
    | .global 1 =>
      if p.region = bufReg `send_splits_cumsum then
        match p.offset with
        | 0 => .of .int 0 | 1 => .of .int 2 | 2 => .of .int 2 | _ => .of .nat 0
      else .of .nat 0
    | _ => .of .nat 0

private theorem k6DispatchMeta_sound (r : Fin 2) :
    MetaSound r.val k6DispatchMetaState [`send_splits_cumsum] (k6DispatchMetaRead r.val) := by
  constructor
  · intro buf off i h
    match buf, off with
    | `send_splits_cumsum, 0 | `send_splits_cumsum, 1 | `send_splits_cumsum, 2 =>
      exact List.mem_cons_self ..
    | buf, off =>
      dsimp only [k6DispatchMetaRead] at h
      split at h <;> first | exact List.mem_cons_self .. | cases h
  · intro buf off i h
    fin_cases r <;>
    (simp only [Fin.val_zero, Fin.val_one] at h ⊢;
     dsimp only [k6DispatchMetaRead] at h; split at h <;>
      first | (cases h; done) | (injection h with hi; subst hi; simp only [k6DispatchMetaState, ↓reduceIte]; rfl))

/-- Explicit precondition linking an arbitrary Dispatch initial state `init` to the fixed
2-rank asymmetric 1/1/2/0 `send_splits_cumsum` routing instance:
- `init.numRanks = 2`
- Rank 0: `send_splits_cumsum = [0, 1, 2]` (1 row to rank 0, 1 row to rank 1)
- Rank 1: `send_splits_cumsum = [0, 2, 2]` (2 rows to rank 0, 0 rows to rank 1) -/
def K6DispatchMeta (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  ∀ r : Fin 2, ∀ off : Fin 3,
    init.cell (cumsumAddr r.val off.val) = k6DispatchMetaState.cell (cumsumAddr r.val off.val)

private theorem k6DispatchMeta_sound_of {init : DistState} (hmeta : K6DispatchMeta init) (r : Fin 2) :
    MetaSound r.val init [`send_splits_cumsum] (k6DispatchMetaRead r.val) := by
  have hm := k6DispatchMeta_sound r
  refine ⟨hm.1, fun buf off i h => ?_⟩
  have h1 := hm.2 buf off i h
  have hbuf : buf = `send_splits_cumsum := by
    have hmem := hm.1 buf off i h
    simp only [List.mem_singleton] at hmem; exact hmem
  subst hbuf
  have hoff : off < 3 := by
    match off with
    | 0 | 1 | 2 => decide
    | n + 3 => simp [k6DispatchMetaRead] at h
  have hcell : init.cell ⟨.global r.val, bufReg `send_splits_cumsum, off⟩ =
      k6DispatchMetaState.cell ⟨.global r.val, bufReg `send_splits_cumsum, off⟩ :=
    hmeta.2 r ⟨off, hoff⟩
  rw [hcell]; exact h1

def k6CombineMetaRead (r : Nat) : Name → Nat → Option Int
  | `send_splits_cumsum, 0 => some 0
  | `send_splits_cumsum, 1 => some 1
  | `send_splits_cumsum, 2 => some (if r == 0 then 3 else 1)
  | `recv_offset, 0 => some (if r == 0 then 0 else 1)
  | `recv_offset, 1 => some (if r == 0 then 0 else 2)
  | _, _ => none

/-- Combine metadata state derived from Dispatch's delivered `splits_dst` headers:
- Rank 0: `send_splits_cumsum = [0, 1, 3]`, `recv_offset = [0, 0]`
- Rank 1: `send_splits_cumsum = [0, 1, 1]`, `recv_offset = [1, 2]` -/
def k6CombineMetaState : DistState where
  numRanks := 2
  context := (emptyState 2).context
  cell p :=
    match p.space with
    | .global 0 =>
      if p.region = bufReg `send_splits_cumsum then
        match p.offset with
        | 0 => .of .int 0 | 1 => .of .int 1 | 2 => .of .int 3 | _ => .of .nat 0
      else if p.region = bufReg `recv_offset then
        match p.offset with
        | 0 => .of .int 0 | 1 => .of .int 0 | _ => .of .nat 0
      else .of .nat 0
    | .global 1 =>
      if p.region = bufReg `send_splits_cumsum then
        match p.offset with
        | 0 => .of .int 0 | 1 => .of .int 1 | 2 => .of .int 1 | _ => .of .nat 0
      else if p.region = bufReg `recv_offset then
        match p.offset with
        | 0 => .of .int 1 | 1 => .of .int 2 | _ => .of .nat 0
      else .of .nat 0
    | _ => .of .nat 0

private theorem k6CombineMeta_sound (r : Fin 2) :
    MetaSound r.val k6CombineMetaState [`send_splits_cumsum, `recv_offset] (k6CombineMetaRead r.val) := by
  constructor
  · intro buf off i h
    dsimp only [k6CombineMetaRead] at h
    split at h <;> first | exact List.mem_cons_self .. | exact List.mem_cons_of_mem _ (List.mem_cons_self ..) | cases h
  · intro buf off i h
    fin_cases r <;>
    (simp only [Fin.val_zero, Fin.val_one] at h ⊢;
     dsimp only [k6CombineMetaRead] at h; split at h <;>
      first | (cases h; done) | (injection h with hi; subst hi; simp only [k6CombineMetaState, cumsum_ne_recvOff.symm, ↓reduceIte]; rfl))

/-- Explicit precondition linking an arbitrary Combine initial state `init` to the fixed
2-rank asymmetric `send_splits_cumsum` and `recv_offset` routing tables derived from Dispatch's
delivered `splits_dst` headers:
- `init.numRanks = 2`
- Rank 0: `send_splits_cumsum = [0, 1, 3]`, `recv_offset = [0, 0]`
- Rank 1: `send_splits_cumsum = [0, 1, 1]`, `recv_offset = [1, 2]` -/
def K6CombineMeta (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ r : Fin 2, ∀ off : Fin 3,
    init.cell (cumsumAddr r.val off.val) = k6CombineMetaState.cell (cumsumAddr r.val off.val)) ∧
  (∀ r : Fin 2, ∀ off : Fin 2,
    init.cell (recvOffAddr r.val off.val) = k6CombineMetaState.cell (recvOffAddr r.val off.val))

private theorem k6CombineMeta_sound_of {init : DistState} (hmeta : K6CombineMeta init) (r : Fin 2) :
    MetaSound r.val init [`send_splits_cumsum, `recv_offset] (k6CombineMetaRead r.val) := by
  have hm := k6CombineMeta_sound r
  refine ⟨hm.1, fun buf off i h => ?_⟩
  have h1 := hm.2 buf off i h
  have hmem := hm.1 buf off i h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl
  · have hoff : off < 3 := by
      match off with
      | 0 | 1 | 2 => decide
      | n + 3 => simp [k6CombineMetaRead] at h
    have hcell : init.cell ⟨.global r.val, bufReg `send_splits_cumsum, off⟩ =
        k6CombineMetaState.cell ⟨.global r.val, bufReg `send_splits_cumsum, off⟩ :=
      hmeta.2.1 r ⟨off, hoff⟩
    rw [hcell]; exact h1
  · have hoff : off < 2 := by
      match off with
      | 0 | 1 => decide
      | n + 2 => simp [k6CombineMetaRead] at h
    have hcell : init.cell ⟨.global r.val, bufReg `recv_offset, off⟩ =
        k6CombineMetaState.cell ⟨.global r.val, bufReg `recv_offset, off⟩ :=
      hmeta.2.2 r ⟨off, hoff⟩
    rw [hcell]; exact h1

def k6Cta (r pid : Nat) : Agent := .cta ⟨r, [pid]⟩

/-- Active CTA coordinate map for K6: 2 ranks × 2 CTAs (`pid ∈ {0, 1}`). -/
def k6Actors : Agent → Option (Nat × List Nat × List Nat)
  | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < 2 then some (r, [pid], [0, 0, 0]) else none
  | _ => none

def k6DispatchLaunchOf (p : Program) (init : DistState) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch p 2 k6Symm init k6Actors w

abbrev k6DispatchLaunch (init : DistState) (w : CellWrites) : Launch (List Protocol.Instr) :=
  k6DispatchLaunchOf k6DispatchSpec init w

def k6CombineLaunch (init : DistState) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch k6CombineSpec 2 k6Symm init k6Actors w

/-! ## 2. Exact Lowered AST Instruction Streams (Dispatch and Combine) -/

def k6HandshakeSym (sm wm : Dist.Mode) (r pid : Nat) : List SymInstr :=
  [.store ⟨.global pid, `signal, r⟩ sm (.of .nat 2),
   .waitEq ⟨.global r, `signal, pid⟩ 2 wm]

def k6DispatchSymCode (sm wm : Dist.Mode) (r pid : Nat) : List SymInstr :=
  match r, pid with
  | 0, 0 =>
    [.store ⟨.global 0, `splits_src, 0⟩ .plain (.of .int 1),
     .store ⟨.global 0, `splits_src, 1⟩ .plain (.of .int 0),
     .copy ⟨.global 0, `send_tensor, 0⟩ ⟨.global 0, `data_src, 0⟩,
     .copy ⟨.global 0, `send_tensor, 1⟩ ⟨.global 0, `data_src, 1⟩,
     .copy ⟨.global 0, `data_src, 0⟩ ⟨.global 0, `data_dst, 0⟩,
     .copy ⟨.global 0, `data_src, 1⟩ ⟨.global 0, `data_dst, 1⟩,
     .copy ⟨.global 0, `splits_src, 0⟩ ⟨.global 0, `splits_dst, 0⟩,
     .copy ⟨.global 0, `splits_src, 1⟩ ⟨.global 0, `splits_dst, 1⟩] ++ k6HandshakeSym sm wm 0 0
  | 0, 1 =>
    [.store ⟨.global 0, `splits_src, 2⟩ .plain (.of .int 1),
     .store ⟨.global 0, `splits_src, 3⟩ .plain (.of .int 1),
     .copy ⟨.global 0, `send_tensor, 2⟩ ⟨.global 0, `data_src, 2⟩,
     .copy ⟨.global 0, `send_tensor, 3⟩ ⟨.global 0, `data_src, 3⟩,
     .copy ⟨.global 0, `data_src, 2⟩ ⟨.global 1, `data_dst, 0⟩,
     .copy ⟨.global 0, `data_src, 3⟩ ⟨.global 1, `data_dst, 1⟩,
     .copy ⟨.global 0, `splits_src, 2⟩ ⟨.global 1, `splits_dst, 0⟩,
     .copy ⟨.global 0, `splits_src, 3⟩ ⟨.global 1, `splits_dst, 1⟩] ++ k6HandshakeSym sm wm 0 1
  | 1, 0 =>
    [.store ⟨.global 1, `splits_src, 0⟩ .plain (.of .int 2),
     .store ⟨.global 1, `splits_src, 1⟩ .plain (.of .int 0),
     .copy ⟨.global 1, `send_tensor, 0⟩ ⟨.global 1, `data_src, 0⟩,
     .copy ⟨.global 1, `send_tensor, 1⟩ ⟨.global 1, `data_src, 1⟩,
     .copy ⟨.global 1, `send_tensor, 2⟩ ⟨.global 1, `data_src, 2⟩,
     .copy ⟨.global 1, `send_tensor, 3⟩ ⟨.global 1, `data_src, 3⟩,
     .copy ⟨.global 1, `data_src, 0⟩ ⟨.global 0, `data_dst, 4⟩,
     .copy ⟨.global 1, `data_src, 1⟩ ⟨.global 0, `data_dst, 5⟩,
     .copy ⟨.global 1, `data_src, 2⟩ ⟨.global 0, `data_dst, 6⟩,
     .copy ⟨.global 1, `data_src, 3⟩ ⟨.global 0, `data_dst, 7⟩,
     .copy ⟨.global 1, `splits_src, 0⟩ ⟨.global 0, `splits_dst, 2⟩,
     .copy ⟨.global 1, `splits_src, 1⟩ ⟨.global 0, `splits_dst, 3⟩] ++ k6HandshakeSym sm wm 1 0
  | 1, 1 =>
    [.store ⟨.global 1, `splits_src, 2⟩ .plain (.of .int 0),
     .store ⟨.global 1, `splits_src, 3⟩ .plain (.of .int 2),
     .copy ⟨.global 1, `splits_src, 2⟩ ⟨.global 1, `splits_dst, 2⟩,
     .copy ⟨.global 1, `splits_src, 3⟩ ⟨.global 1, `splits_dst, 3⟩] ++ k6HandshakeSym sm wm 1 1
  | _, _ => []

def k6CombineSymCode (sm wm : Dist.Mode) (r pid : Nat) : List SymInstr :=
  match r, pid with
  | 0, 0 =>
    [.copy ⟨.global 0, `send_tensor, 0⟩ ⟨.global 0, `data_src, 0⟩,
     .copy ⟨.global 0, `send_tensor, 1⟩ ⟨.global 0, `data_src, 1⟩,
     .copy ⟨.global 0, `data_src, 0⟩ ⟨.global 0, `data_dst, 0⟩,
     .copy ⟨.global 0, `data_src, 1⟩ ⟨.global 0, `data_dst, 1⟩] ++ k6HandshakeSym sm wm 0 0
  | 0, 1 =>
    [.copy ⟨.global 0, `send_tensor, 2⟩ ⟨.global 0, `data_src, 4⟩,
     .copy ⟨.global 0, `send_tensor, 3⟩ ⟨.global 0, `data_src, 5⟩,
     .copy ⟨.global 0, `send_tensor, 4⟩ ⟨.global 0, `data_src, 6⟩,
     .copy ⟨.global 0, `send_tensor, 5⟩ ⟨.global 0, `data_src, 7⟩,
     .copy ⟨.global 0, `data_src, 4⟩ ⟨.global 1, `data_dst, 0⟩,
     .copy ⟨.global 0, `data_src, 5⟩ ⟨.global 1, `data_dst, 1⟩,
     .copy ⟨.global 0, `data_src, 6⟩ ⟨.global 1, `data_dst, 2⟩,
     .copy ⟨.global 0, `data_src, 7⟩ ⟨.global 1, `data_dst, 3⟩] ++ k6HandshakeSym sm wm 0 1
  | 1, 0 =>
    [.copy ⟨.global 1, `send_tensor, 0⟩ ⟨.global 1, `data_src, 0⟩,
     .copy ⟨.global 1, `send_tensor, 1⟩ ⟨.global 1, `data_src, 1⟩,
     .copy ⟨.global 1, `data_src, 0⟩ ⟨.global 0, `data_dst, 2⟩,
     .copy ⟨.global 1, `data_src, 1⟩ ⟨.global 0, `data_dst, 3⟩] ++ k6HandshakeSym sm wm 1 0
  | 1, 1 =>
    k6HandshakeSym sm wm 1 1
  | _, _ => []

def k6Handshake (sm wm : Dist.Mode) (r pid : Nat) : List Protocol.Instr :=
  [.emit (.access .store (sigAddr pid r) sm) (.store (.of .nat 2)),
   .emit (.wait (.word (sigAddr r pid)) .eq 2 wm) .noValue]

def k6DispatchCode (sm wm : Dist.Mode) (r pid : Nat) : List Protocol.Instr :=
  match r, pid with
  | 0, 0 =>
    [.emit (.access .store (splitsSrcAddr 0 0) .plain) (.store (.of .int 1)),
     .emit (.access .store (splitsSrcAddr 0 1) .plain) (.store (.of .int 0)),
     .copy (sendAddr 0 0) (dataSrcAddr 0 0),
     .copy (sendAddr 0 1) (dataSrcAddr 0 1),
     .copy (dataSrcAddr 0 0) (dataDstAddr 0 0),
     .copy (dataSrcAddr 0 1) (dataDstAddr 0 1),
     .copy (splitsSrcAddr 0 0) (splitsDstAddr 0 0),
     .copy (splitsSrcAddr 0 1) (splitsDstAddr 0 1)] ++ k6Handshake sm wm 0 0
  | 0, 1 =>
    [.emit (.access .store (splitsSrcAddr 0 2) .plain) (.store (.of .int 1)),
     .emit (.access .store (splitsSrcAddr 0 3) .plain) (.store (.of .int 1)),
     .copy (sendAddr 0 2) (dataSrcAddr 0 2),
     .copy (sendAddr 0 3) (dataSrcAddr 0 3),
     .copy (dataSrcAddr 0 2) (dataDstAddr 1 0),
     .copy (dataSrcAddr 0 3) (dataDstAddr 1 1),
     .copy (splitsSrcAddr 0 2) (splitsDstAddr 1 0),
     .copy (splitsSrcAddr 0 3) (splitsDstAddr 1 1)] ++ k6Handshake sm wm 0 1
  | 1, 0 =>
    [.emit (.access .store (splitsSrcAddr 1 0) .plain) (.store (.of .int 2)),
     .emit (.access .store (splitsSrcAddr 1 1) .plain) (.store (.of .int 0)),
     .copy (sendAddr 1 0) (dataSrcAddr 1 0),
     .copy (sendAddr 1 1) (dataSrcAddr 1 1),
     .copy (sendAddr 1 2) (dataSrcAddr 1 2),
     .copy (sendAddr 1 3) (dataSrcAddr 1 3),
     .copy (dataSrcAddr 1 0) (dataDstAddr 0 4),
     .copy (dataSrcAddr 1 1) (dataDstAddr 0 5),
     .copy (dataSrcAddr 1 2) (dataDstAddr 0 6),
     .copy (dataSrcAddr 1 3) (dataDstAddr 0 7),
     .copy (splitsSrcAddr 1 0) (splitsDstAddr 0 2),
     .copy (splitsSrcAddr 1 1) (splitsDstAddr 0 3)] ++ k6Handshake sm wm 1 0
  | 1, 1 =>
    [.emit (.access .store (splitsSrcAddr 1 2) .plain) (.store (.of .int 0)),
     .emit (.access .store (splitsSrcAddr 1 3) .plain) (.store (.of .int 2)),
     .copy (splitsSrcAddr 1 2) (splitsDstAddr 1 2),
     .copy (splitsSrcAddr 1 3) (splitsDstAddr 1 3)] ++ k6Handshake sm wm 1 1
  | _, _ => []

def k6CombineCode (sm wm : Dist.Mode) (r pid : Nat) : List Protocol.Instr :=
  match r, pid with
  | 0, 0 =>
    [.copy (sendAddr 0 0) (dataSrcAddr 0 0),
     .copy (sendAddr 0 1) (dataSrcAddr 0 1),
     .copy (dataSrcAddr 0 0) (dataDstAddr 0 0),
     .copy (dataSrcAddr 0 1) (dataDstAddr 0 1)] ++ k6Handshake sm wm 0 0
  | 0, 1 =>
    [.copy (sendAddr 0 2) (dataSrcAddr 0 4),
     .copy (sendAddr 0 3) (dataSrcAddr 0 5),
     .copy (sendAddr 0 4) (dataSrcAddr 0 6),
     .copy (sendAddr 0 5) (dataSrcAddr 0 7),
     .copy (dataSrcAddr 0 4) (dataDstAddr 1 0),
     .copy (dataSrcAddr 0 5) (dataDstAddr 1 1),
     .copy (dataSrcAddr 0 6) (dataDstAddr 1 2),
     .copy (dataSrcAddr 0 7) (dataDstAddr 1 3)] ++ k6Handshake sm wm 0 1
  | 1, 0 =>
    [.copy (sendAddr 1 0) (dataSrcAddr 1 0),
     .copy (sendAddr 1 1) (dataSrcAddr 1 1),
     .copy (dataSrcAddr 1 0) (dataDstAddr 0 2),
     .copy (dataSrcAddr 1 1) (dataDstAddr 0 3)] ++ k6Handshake sm wm 1 0
  | 1, 1 =>
    k6Handshake sm wm 1 1
  | _, _ => []

private theorem k6DispatchSymCode_map (sm wm : Dist.Mode) (r pid : Fin 2) :
    (k6DispatchSymCode sm wm r.val pid.val).map SymInstr.toInstr = k6DispatchCode sm wm r.val pid.val := by
  fin_cases r <;> fin_cases pid <;> rfl

private theorem k6CombineSymCode_map (sm wm : Dist.Mode) (r pid : Fin 2) :
    (k6CombineSymCode sm wm r.val pid.val).map SymInstr.toInstr = k6CombineCode sm wm r.val pid.val := by
  fin_cases r <;> fin_cases pid <;> rfl

def k6DispatchExpectedBody (sm wm : Dist.Mode) : Agent → Option (List Protocol.Instr)
  | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < 2 then some (k6DispatchCode sm wm r pid) else none
  | _ => none

def k6CombineExpectedBody (sm wm : Dist.Mode) : Agent → Option (List Protocol.Instr)
  | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < 2 then some (k6CombineCode sm wm r pid) else none
  | _ => none

set_option maxHeartbeats 800000 in
private theorem k6_lower_dispatch_table (init : DistState) (hmeta : K6DispatchMeta init) :
    ∀ r pid : Fin 2,
      lowerProgramAgent k6DispatchSpec r.val 2 [pid.val] [0, 0, 0] k6Symm
          (k6Cta r.val pid.val) init =
        .ok (k6DispatchCode (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) := by
  intro r pid
  rw [← k6DispatchSymCode_map _ _ r pid]
  exact lowerProgramAgent_eq_of_checkSym k6Spec_valid.2.1 k6Spec_valid.2.2.1
    hmeta.1 (symmSound_of_symmOfNames k6SymmNames) (k6DispatchMeta_sound_of hmeta r)
    (by fin_cases r <;> fin_cases pid <;>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> decide +kernel)

set_option maxHeartbeats 800000 in
private theorem k6_lower_combine_table (init : DistState) (hmeta : K6CombineMeta init) :
    ∀ r pid : Fin 2,
      lowerProgramAgent k6CombineSpec r.val 2 [pid.val] [0, 0, 0] k6Symm
          (k6Cta r.val pid.val) init =
        .ok (k6CombineCode (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val) := by
  intro r pid
  rw [← k6CombineSymCode_map _ _ r pid]
  exact lowerProgramAgent_eq_of_checkSym k6Spec_valid.2.2.2.2.1 k6Spec_valid.2.2.2.2.2
    hmeta.1 (symmSound_of_symmOfNames k6SymmNames) (k6CombineMeta_sound_of hmeta r)
    (by fin_cases r <;> fin_cases pid <;>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for K6 BF16 Dispatch (`MODE = 0`) against any initial state
satisfying `K6DispatchMeta init`. -/
theorem k6_dispatch_body_eq (init : DistState) (hmeta : K6DispatchMeta init) :
    astBody k6DispatchSpec 2 k6Symm init k6Actors =
      k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k6Actors, k6DispatchExpectedBody]
          by_cases h : r < 2 ∧ pid < 2
          · rw [if_pos h, if_pos h]; dsimp only
            have hl := k6_lower_dispatch_table init hmeta ⟨r, h.1⟩ ⟨pid, h.2⟩
            simp only [k6Cta] at hl; rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | _ => rfl

/-- Exact AST-to-Launch correspondence for K6 BF16 Combine (`MODE = 1`) against any initial state
satisfying `K6CombineMeta init`. -/
theorem k6_combine_body_eq (init : DistState) (hmeta : K6CombineMeta init) :
    astBody k6CombineSpec 2 k6Symm init k6Actors =
      k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k6Actors, k6CombineExpectedBody]
          by_cases h : r < 2 ∧ pid < 2
          · rw [if_pos h, if_pos h]; dsimp only
            have hl := k6_lower_combine_table init hmeta ⟨r, h.1⟩ ⟨pid, h.2⟩
            simp only [k6Cta] at hl; rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | _ => rfl

theorem k6_dispatch_launch_eq (init : DistState) (hmeta : K6DispatchMeta init) (w : CellWrites) :
    k6DispatchLaunch init w = Protocol.launch (mkEnv k6Symm w)
      (k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)) := by
  unfold k6DispatchLaunch k6DispatchLaunchOf astLaunch
  rw [k6_dispatch_body_eq init hmeta]

theorem k6_combine_launch_eq (init : DistState) (hmeta : K6CombineMeta init) (w : CellWrites) :
    k6CombineLaunch init w = Protocol.launch (mkEnv k6Symm w)
      (k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)) := by
  unfold k6CombineLaunch astLaunch
  rw [k6_combine_body_eq init hmeta]

/-! ## 3. Shared Access, Support, and Generic Runner Helpers -/

/-- Host precondition for K6: active-bank `signal` words start at `0` (distinct from `CALL_COUNT = 2`). -/
def K6FreshSignals (s : DistState) : Prop :=
  ∀ r p : Fin 2, s.cell (sigAddr r.val p.val) = .of .nat 0

/-- All active-bank `signal` words equal `CALL_COUNT = 2`. -/
def K6DoneSignals (s : DistState) : Prop :=
  ∀ r p : Fin 2, s.cell (sigAddr r.val p.val) = .of .nat 2

/-- Dispatch postcondition: exact delivered BF16 token rows in `data_dst` AND exact `splits_dst`
headers (`[count, src_offset]`) across all 4 routes (including the 0-row route on `(1, 1)`). -/
def K6DispatchResult (init s : DistState) : Prop :=
  (∀ k : Fin 2,
    s.cell (dataDstAddr 0 (0 + k.val)) = init.cell (sendAddr 0 (0 + k.val)) ∧
    s.cell (dataDstAddr 1 (0 + k.val)) = init.cell (sendAddr 0 (2 + k.val)) ∧
    s.cell (dataDstAddr 0 (4 + k.val)) = init.cell (sendAddr 1 (0 + k.val)) ∧
    s.cell (dataDstAddr 0 (6 + k.val)) = init.cell (sendAddr 1 (2 + k.val))) ∧
  s.cell (splitsDstAddr 0 0) = .of .int 1 ∧ s.cell (splitsDstAddr 0 1) = .of .int 0 ∧
  s.cell (splitsDstAddr 0 2) = .of .int 2 ∧ s.cell (splitsDstAddr 0 3) = .of .int 0 ∧
  s.cell (splitsDstAddr 1 0) = .of .int 1 ∧ s.cell (splitsDstAddr 1 1) = .of .int 1 ∧
  s.cell (splitsDstAddr 1 2) = .of .int 0 ∧ s.cell (splitsDstAddr 1 3) = .of .int 2

/-- Combine postcondition: exact restored BF16 rows in `data_dst` from `combineInit.send_tensor`. -/
def K6CombineResult (combineInit s : DistState) : Prop :=
  ∀ k : Fin 2,
    s.cell (dataDstAddr 0 (0 + k.val)) = combineInit.cell (sendAddr 0 (0 + k.val)) ∧
    s.cell (dataDstAddr 0 (2 + k.val)) = combineInit.cell (sendAddr 1 (0 + k.val)) ∧
    s.cell (dataDstAddr 1 (0 + k.val)) = combineInit.cell (sendAddr 0 (2 + k.val)) ∧
    s.cell (dataDstAddr 1 (2 + k.val)) = combineInit.cell (sendAddr 0 (4 + k.val))

/-- Host compaction bridge between Dispatch's `data_dst` and Combine's `send_tensor` (guided by
Dispatch's delivered `splits_dst` headers):
- Rank 0 compacts its 3 received rows (`data_dst[0, 0]`, `data_dst[0, 2]`, `data_dst[0, 3]`) into `send_tensor[0, 0..2]`
- Rank 1 compacts its 1 received row (`data_dst[1, 0]`) into `send_tensor[1, 0]` -/
def K6CompactedFromDispatch (dispFinal combInit : DistState) : Prop :=
  ∀ k : Fin 2,
    combInit.cell (sendAddr 0 (0 + k.val)) = dispFinal.cell (dataDstAddr 0 (0 + k.val)) ∧
    combInit.cell (sendAddr 0 (2 + k.val)) = dispFinal.cell (dataDstAddr 0 (4 + k.val)) ∧
    combInit.cell (sendAddr 0 (4 + k.val)) = dispFinal.cell (dataDstAddr 0 (6 + k.val)) ∧
    combInit.cell (sendAddr 1 (0 + k.val)) = dispFinal.cell (dataDstAddr 1 (0 + k.val))

/-- End-to-end Round-Trip postcondition: every rank's original 2 BF16 rows × 2 hidden dims
are restored verbatim in `data_dst`! -/
def K6RoundTripRestored (dispInit combFinal : DistState) : Prop :=
  ∀ r : Fin 2, ∀ row : Fin 2, ∀ k : Fin 2,
    combFinal.cell (dataDstAddr r.val (row.val * 2 + k.val)) =
      dispInit.cell (sendAddr r.val (row.val * 2 + k.val))

private theorem k6_acc_send (r pid off : Nat) : AccessibleAt k6Symm (k6Cta r pid) (sendAddr r off) :=
  ⟨trivial, Or.inl rfl⟩

private theorem k6_acc_symm (a : Agent) (r off : Nat) (n : Name)
    (hn : n ∈ k6SymmNames) : AccessibleAt k6Symm a ⟨.global r, bufReg n, off⟩ :=
  ⟨trivial, Or.inr (symmOfNames_mem hn)⟩

private theorem k6_dispatch_supported (sm wm : Dist.Mode) :
    ∀ a code, k6DispatchExpectedBody sm wm a = some code → SupportedCode k6Symm a code := by
  intro a code hb
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k6DispatchExpectedBody] at hb
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [k6DispatchExpectedBody] at hb; split at hb
          · rename_i hlt; cases hb; rcases hlt with ⟨hr, hp⟩
            intro ins hm
            interval_cases r <;> interval_cases pid <;> (
              simp only [k6DispatchCode, k6Handshake, List.cons_append, List.nil_append,
                List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals first
                | exact k6_acc_symm _ _ _ _ (by decide)
                | exact ⟨k6_acc_send _ _ _, k6_acc_symm _ _ _ _ (by decide)⟩
                | exact ⟨k6_acc_symm _ _ _ _ (by decide), k6_acc_symm _ _ _ _ (by decide)⟩)
          · cases hb
        | cons _ _ => simp [k6DispatchExpectedBody] at hb
  | _ => simp [k6DispatchExpectedBody] at hb

private theorem k6_combine_supported (sm wm : Dist.Mode) :
    ∀ a code, k6CombineExpectedBody sm wm a = some code → SupportedCode k6Symm a code := by
  intro a code hb
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k6CombineExpectedBody] at hb
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [k6CombineExpectedBody] at hb; split at hb
          · rename_i hlt; cases hb; rcases hlt with ⟨hr, hp⟩
            intro ins hm
            interval_cases r <;> interval_cases pid <;> (
              simp only [k6CombineCode, k6Handshake, List.cons_append, List.nil_append,
                List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals first
                | exact k6_acc_symm _ _ _ _ (by decide)
                | exact ⟨k6_acc_send _ _ _, k6_acc_symm _ _ _ _ (by decide)⟩
                | exact ⟨k6_acc_symm _ _ _ _ (by decide), k6_acc_symm _ _ _ _ (by decide)⟩)
          · cases hb
        | cons _ _ => simp [k6CombineExpectedBody] at hb
  | _ => simp [k6CombineExpectedBody] at hb

private theorem k6_dims {body : Agent → Option (List Protocol.Instr)}
    (hshape : ∀ a, (body a).isSome → ∃ r pid, a = k6Cta r pid) :
    ∀ a c, (body a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hs hcta
  obtain ⟨r, pid, rfl⟩ := hshape a hs
  simp [k6Cta, Agent.cta?] at hcta; subst hcta; rfl

/-- Generic straight-line runner for any list of `.copy` / `.emit (.access .store ...)` instructions
(leaving `signal` cells untouched when no instruction writes `"signal"`). -/
private theorem run_nonwait_prefix {w : CellWrites} {body : Agent → Option (List Protocol.Instr)}
    {a : Agent} (pref rest : List Protocol.Instr)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc a = some (.ready (pref ++ rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hsup : SupportedCode k6Symm a pref)
    (hnowait : ∀ ins ∈ pref, ∀ c cmp n m d, ins ≠ .emit (.wait c cmp n m) d)
    (hnosig : ∀ ins ∈ pref,
      (∀ src dst, ins = .copy src dst → dst.region ≠ bufReg `signal) ∧
      (∀ p m v, ins = .emit (.access .store p m) (.store v) → p.region ≠ bufReg `signal)) :
    ∃ cs t ext, Run (Protocol.launch (mkEnv k6Symm w) body) s cs t ∧
      t.history = s.history ++ ext ∧
      (∀ x ∈ ext, x.program? = some a ∧
        (∀ p m v, x = .issued a ⟨a, .access .store p m, .store v⟩ → p.region ≠ bufReg `signal) ∧
        (∀ p n m, x ≠ .issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩)) ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc a (some (.ready rest)) ∧
      ∀ q, q.region = bufReg `signal → t.mem.cell q = s.mem.cell q := by
  induction pref generalizing s with
  | nil =>
    refine ⟨[], s, [], Run.nil _, by simp, (fun _ h => by cases h), hp, hclean, ?_, fun _ _ => rfl⟩
    funext b; by_cases hba : b = a
    · subst b; simp [hpc]
    · simp [Function.update_of_ne hba]
  | cons ins tl ih =>
    have hhead := hsup ins (List.mem_cons_self ..)
    have htail : SupportedCode k6Symm a tl := fun x hx => hsup x (List.mem_cons_of_mem _ hx)
    have hnw_hd := hnowait ins (List.mem_cons_self ..)
    have hnw_tl := fun x hx => hnowait x (List.mem_cons_of_mem _ hx)
    have hns_hd := hnosig ins (List.mem_cons_self ..)
    have hns_tl := fun x hx => hnosig x (List.mem_cons_of_mem _ hx)
    simp only [List.cons_append] at hpc
    cases ins with
    | copy src dst =>
      obtain ⟨_, s1, r1, m1, h1, p1, cl1, pc1⟩ :=
        run_copy (env := mkEnv k6Symm w) (body := body) hpc hp hclean hhead.1 hhead.2
      obtain ⟨_, s2, ext2, r2, h2, hext2, p2, cl2, pc2, ms2⟩ :=
        ih (by rw [pc1, Function.update_self]) p1 cl1 htail hnw_tl hns_tl
      let stepExt : List Occurrence :=
        [.segment a ∅ ∅, .issued a ⟨a, .access .load src .plain, .noValue⟩,
         .segment a ∅ ∅, .issued a ⟨a, .access .store dst .plain, .store (s.mem.cell src)⟩]
      refine ⟨_, s2, stepExt ++ ext2, run_trans r1 r2, by rw [h2, h1, List.append_assoc], ?_, p2, cl2, ?_, fun q hreg => ?_⟩
      · intro x hx
        rcases List.mem_append.mp hx with hfst | hsnd
        · simp only [stepExt, List.mem_cons, List.not_mem_nil, or_false] at hfst
          rcases hfst with rfl | rfl | rfl | rfl
          · exact ⟨rfl, (fun _ _ _ h => by cases h), (fun _ _ _ h => by cases h)⟩
          · exact ⟨rfl, (fun _ _ _ h => by cases h), (fun _ _ _ h => by cases h)⟩
          · exact ⟨rfl, (fun _ _ _ h => by cases h), (fun _ _ _ h => by cases h)⟩
          · exact ⟨rfl, (fun p _ _ h => by injection h with _ he; injection he with _ hev _; injection hev with _ hp _; subst hp; exact hns_hd.1 src dst rfl), (fun _ _ _ h => by cases h)⟩
        · exact hext2 x hsnd
      · rw [pc2, pc1]; simp [Function.update_idem]
      · rw [ms2 q hreg, m1]; dsimp only [mkEnv]; rw [w.read_other]
        intro heq; exact hns_hd.1 src dst rfl (heq ▸ hreg)
    | emit e d =>
      cases e with
      | access kind p m =>
        cases kind <;> cases d <;> try exact False.elim hhead
        rename_i v
        obtain ⟨_, s1, r1, m1, h1, p1, cl1, pc1⟩ :=
          run_emit_store (env := mkEnv k6Symm w) (body := body) hpc hp hclean hhead
        obtain ⟨_, s2, ext2, r2, h2, hext2, p2, cl2, pc2, ms2⟩ :=
          ih (by rw [pc1, Function.update_self]) p1 cl1 htail hnw_tl hns_tl
        let stepExt : List Occurrence :=
          [.segment a ∅ ∅, .issued a ⟨a, .access .store p m, .store v⟩]
        refine ⟨_, s2, stepExt ++ ext2, run_trans r1 r2, by rw [h2, h1, List.append_assoc], ?_, p2, cl2, ?_, fun q hreg => ?_⟩
        · intro x hx
          rcases List.mem_append.mp hx with hfst | hsnd
          · simp only [stepExt, List.mem_cons, List.not_mem_nil, or_false] at hfst
            rcases hfst with rfl | rfl
            · exact ⟨rfl, (fun _ _ _ h => by cases h), (fun _ _ _ h => by cases h)⟩
            · exact ⟨rfl, (fun p' _ _ h => by injection h with _ he; injection he with _ hev _; injection hev with _ hp _; subst hp; exact hns_hd.2 p m v rfl), (fun _ _ _ h => by cases h)⟩
          · exact hext2 x hsnd
        · rw [pc2, pc1]; simp [Function.update_idem]
        · rw [ms2 q hreg, m1]; dsimp only [mkEnv]; rw [w.read_other]
          intro heq; exact hns_hd.2 p m v rfl (heq ▸ hreg)
      | wait c cmp n m => exact False.elim (hnw_hd c cmp n m d rfl)
      | _ => exact False.elim hhead

/-! ## 4. K6 Dispatch (`MODE = 0`): `DRF`, `NoFault`, `Post`, and `ImplementsAll ∧ Completes` -/

/-- Disjointness of non-signal cells across the 4 K6 Dispatch CTAs:
every non-signal cell is owned by a unique `(r, pid)` CTA, and all `signal` accesses are
`.atomic .sys`! -/
private def dispOwnerCells (r pid : Nat) : List SymAddr :=
  match r, pid with
  | 0, 0 =>
    [⟨.global 0, `send_tensor, 0⟩, ⟨.global 0, `send_tensor, 1⟩,
     ⟨.global 0, `data_src, 0⟩, ⟨.global 0, `data_src, 1⟩,
     ⟨.global 0, `data_dst, 0⟩, ⟨.global 0, `data_dst, 1⟩,
     ⟨.global 0, `splits_src, 0⟩, ⟨.global 0, `splits_src, 1⟩,
     ⟨.global 0, `splits_dst, 0⟩, ⟨.global 0, `splits_dst, 1⟩]
  | 0, 1 =>
    [⟨.global 0, `send_tensor, 2⟩, ⟨.global 0, `send_tensor, 3⟩,
     ⟨.global 0, `data_src, 2⟩, ⟨.global 0, `data_src, 3⟩,
     ⟨.global 1, `data_dst, 0⟩, ⟨.global 1, `data_dst, 1⟩,
     ⟨.global 0, `splits_src, 2⟩, ⟨.global 0, `splits_src, 3⟩,
     ⟨.global 1, `splits_dst, 0⟩, ⟨.global 1, `splits_dst, 1⟩]
  | 1, 0 =>
    [⟨.global 1, `send_tensor, 0⟩, ⟨.global 1, `send_tensor, 1⟩,
     ⟨.global 1, `send_tensor, 2⟩, ⟨.global 1, `send_tensor, 3⟩,
     ⟨.global 1, `data_src, 0⟩, ⟨.global 1, `data_src, 1⟩,
     ⟨.global 1, `data_src, 2⟩, ⟨.global 1, `data_src, 3⟩,
     ⟨.global 0, `data_dst, 4⟩, ⟨.global 0, `data_dst, 5⟩,
     ⟨.global 0, `data_dst, 6⟩, ⟨.global 0, `data_dst, 7⟩,
     ⟨.global 1, `splits_src, 0⟩, ⟨.global 1, `splits_src, 1⟩,
     ⟨.global 0, `splits_dst, 2⟩, ⟨.global 0, `splits_dst, 3⟩]
  | 1, 1 =>
    [⟨.global 1, `splits_src, 2⟩, ⟨.global 1, `splits_src, 3⟩,
     ⟨.global 1, `splits_dst, 2⟩, ⟨.global 1, `splits_dst, 3⟩]
  | _, _ => []

private theorem dispOwnerCells_in_k6 (r pid : Fin 2) :
    ∀ sp ∈ dispOwnerCells r.val pid.val, sp.region ∈ k6AllRegions := by
  have h : ∀ r pid : Fin 2, (dispOwnerCells r.val pid.val).all (fun sp => sp.region ∈ k6AllRegions) = Bool.true := by
    decide
  intro sp hsp
  have := List.all_eq_true.mp (h r pid) sp hsp
  simpa using this

private theorem dispOwnerCells_disjoint (r1 p1 r2 p2 : Fin 2) (sp : SymAddr)
    (h1 : sp ∈ dispOwnerCells r1.val p1.val) (h2 : sp ∈ dispOwnerCells r2.val p2.val) :
    r1 = r2 ∧ p1 = p2 := by
  have h : ∀ r1 p1 r2 p2 : Fin 2,
      ((dispOwnerCells r1.val p1.val).all (fun q => !(q ∈ dispOwnerCells r2.val p2.val)) ||
        (r1 == r2 && p1 == p2)) = Bool.true := by decide
  have hf := h r1 p1 r2 p2
  rcases Bool.or_eq_true_iff.mp hf with hall | heq
  · have hnot := List.all_eq_true.mp hall sp h1
    simp [h2] at hnot
  · simp only [Bool.and_eq_true, beq_iff_eq] at heq
    exact heq

private def symInstrAllAccesses (owners : List SymAddr) : SymInstr → Bool
  | .copy s d => (s.region != `signal) && (s ∈ owners) && (d.region != `signal) && (d ∈ owners)
  | .store p m _ =>
    if p.region == `signal then m == .atomic .sys .release
    else p ∈ owners
  | .waitEq p _ m => (p.region == `signal) && (m == .atomic .sys .acquire)

private theorem symInstrAllAccesses_sound {a : Agent} {owners : List SymAddr}
    (hreg : ∀ sp ∈ owners, sp.region ∈ k6AllRegions)
    {code : List SymInstr} (hall : code.all (symInstrAllAccesses owners) = Bool.true)
    {e : Event} {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a (code.map SymInstr.toInstr))
    (hacc : (k, p, m) ∈ e.accesses) :
    (p.region = bufReg `signal ∧ (m = .atomic .sys .release ∨ m = .atomic .sys .acquire)) ∨
    (p.region ≠ bufReg `signal ∧ ∃ sp ∈ owners, p = sp.toAddr) := by
  induction code with
  | nil => simp [scriptTrace] at hmem
  | cons ins tl ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hall
    rcases hall with ⟨hhd, htl⟩
    cases ins with
    | copy s d =>
      simp only [symInstrAllAccesses, Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at hhd
      simp only [List.map_cons, SymInstr.toInstr, scriptTrace, List.mem_cons] at hmem
      rcases hmem with h1 | h2 | hrest
      · injection h1 with _ he; subst he
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨-, rfl, -⟩
        exact Or.inr ⟨fun h => hhd.1.1.1 (k6_bufReg_inj (hreg s hhd.1.1.2) (by decide) h), s, hhd.1.1.2, rfl⟩
      · injection h2 with _ he; subst he
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨-, rfl, -⟩
        exact Or.inr ⟨fun h => hhd.1.2 (k6_bufReg_inj (hreg d hhd.2) (by decide) h), d, hhd.2, rfl⟩
      · exact ih htl hrest
    | store sp sm sv =>
      simp only [List.map_cons, SymInstr.toInstr, scriptTrace, List.mem_cons] at hmem
      rcases hmem with h1 | hrest
      · injection h1 with _ he; subst he
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨-, rfl, rfl⟩
        simp only [symInstrAllAccesses] at hhd
        by_cases hsig : sp.region = `signal
        · simp only [hsig, beq_self_eq_true, ↓reduceIte, beq_iff_eq] at hhd
          exact Or.inl ⟨by simp [SymAddr.toAddr, hsig], Or.inl hhd⟩
        · have hbf : (sp.region == `signal) = Bool.false := beq_false_of_ne hsig
          simp only [hbf, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hhd
          exact Or.inr ⟨fun h => hsig (k6_bufReg_inj (hreg sp hhd) (by decide) h), sp, hhd, rfl⟩
      · exact ih htl hrest
    | waitEq sp sn wm =>
      simp only [symInstrAllAccesses, Bool.and_eq_true, beq_iff_eq] at hhd
      simp only [List.map_cons, SymInstr.toInstr, scriptTrace, List.mem_cons] at hmem
      rcases hmem with h1 | hrest
      · injection h1 with _ he; subst he
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
        rcases hacc with ⟨-, rfl, rfl⟩
        exact Or.inl ⟨by simp [SymAddr.toAddr, hhd.1], Or.inr hhd.2⟩
      · exact ih htl hrest

private theorem k6_dispatch_access_owner {a : Agent} {e : Event} {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    (p.region = bufReg `signal ∧ (m = .atomic .sys .release ∨ m = .atomic .sys .acquire)) ∨
    (p.region ≠ bufReg `signal ∧
      ∃ r pid : Fin 2, a = k6Cta r.val pid.val ∧ ∃ sp ∈ dispOwnerCells r.val pid.val, p = sp.toAddr) := by
  have hall : ∀ r pid : Fin 2,
      (k6DispatchSymCode (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).all
        (symInstrAllAccesses (dispOwnerCells r.val pid.val)) = Bool.true := by decide
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k6DispatchExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : r < 2 ∧ pid < 2
          · simp only [k6DispatchExpectedBody] at hmem; rw [if_pos h] at hmem
            simp only [Option.getD_some] at hmem
            rw [← k6DispatchSymCode_map _ _ ⟨r, h.1⟩ ⟨pid, h.2⟩] at hmem
            rcases symInstrAllAccesses_sound (dispOwnerCells_in_k6 ⟨r, h.1⟩ ⟨pid, h.2⟩) (hall ⟨r, h.1⟩ ⟨pid, h.2⟩) hmem hacc with hsig | ⟨hnsig, sp, hsp, hp⟩
            · exact Or.inl hsig
            · exact Or.inr ⟨hnsig, ⟨r, h.1⟩, ⟨pid, h.2⟩, rfl, sp, hsp, hp⟩
          · simp only [k6DispatchExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
        | cons _ _ => simp [k6DispatchExpectedBody, scriptTrace] at hmem
  | _ => simp [k6DispatchExpectedBody, scriptTrace] at hmem

theorem k6_dispatch_drf (w : CellWrites) (init : DistState) (hmeta : K6DispatchMeta init) :
    DRF (k6DispatchLaunch init w) init := by
  rw [k6_dispatch_launch_eq init hmeta]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, _, hnatom, hnhb⟩
  have hsup := k6_dispatch_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued hsup run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued hsup run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k6DispatchExpectedBody _ _ a1).getD []) :=
    (actorIssued_prefix hsup run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec hsup run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k6DispatchExpectedBody _ _ a2).getD []) :=
    (actorIssued_prefix hsup run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec hsup run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  rcases k6_dispatch_access_owner hs1 ha1 with ⟨hreg1, hm1⟩ | ⟨hreg1, r1, p1, rfl, sp1, hsp1, rfl⟩ <;>
  rcases k6_dispatch_access_owner hs2 ha2 with ⟨hreg2, hm2⟩ | ⟨hreg2, r2, p2, rfl, sp2, hsp2, hspEq⟩
  · rcases hm1 with rfl | rfl <;> rcases hm2 with rfl | rfl <;> exact hnatom (by simp [Occurrence.owner, Mode.AtomicFor, Scope.covers])
  · exact absurd hreg1 hreg2
  · exact absurd hreg2 hreg1
  · have hsp : sp1 = sp2 :=
      k6_symAddr_toAddr_inj (dispOwnerCells_in_k6 r1 p1 sp1 hsp1) (dispOwnerCells_in_k6 r2 p2 sp2 hsp2) hspEq
    subst hsp
    obtain ⟨rfl, rfl⟩ := dispOwnerCells_disjoint r1 p1 r2 p2 sp1 hsp1 hsp2
    exact hnhb (hb_of_po hij hi hj)

theorem k6_dispatch_no_fault (w : CellWrites) (init : DistState) (hmeta : K6DispatchMeta init)
    (hfresh : K6FreshSignals init) {cs f}
    (run : Run (k6DispatchLaunch init w) ((k6DispatchLaunch init w).initial init) cs f) :
    ¬ Fault (k6DispatchLaunch init w) f := by
  rw [k6_dispatch_launch_eq init hmeta] at run ⊢
  have hsup := k6_dispatch_supported (.atomic .sys .release) (.atomic .sys .acquire)
  refine protocol_no_fault hsup ?_ run
  intro a p n m hmem
  have hacc : (AccessKind.load, p, m) ∈ (Event.wait (.word p) .eq n m).accesses := by simp [Event.accesses]
  have hpSig : ∃ r q : Fin 2, p = sigAddr r.val q.val := by
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => simp [k6DispatchExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 2 ∧ pid < 2
            · simp only [k6DispatchExpectedBody] at hmem; rw [if_pos h] at hmem
              simp only [Option.getD_some] at hmem
              rcases h with ⟨hr, hp⟩
              interval_cases r <;> interval_cases pid <;> (
                simp [k6DispatchCode, k6Handshake, scriptTrace] at hmem;
                rcases hmem with ⟨rfl, -, -⟩; exact ⟨⟨_, by decide⟩, ⟨_, by decide⟩, rfl⟩)
            · simp only [k6DispatchExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k6DispatchExpectedBody, scriptTrace] at hmem
    | _ => simp [k6DispatchExpectedBody, scriptTrace] at hmem
  obtain ⟨r, q, rfl⟩ := hpSig
  refine protocol_nat_cell_preserved hsup ⟨0, by rw [hfresh r q]; rfl⟩
    (fun b code hb m' v hm' => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k6DispatchExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              simp only [k6DispatchExpectedBody] at hb; split at hb
              · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                interval_cases rb <;> interval_cases pb <;> (
                  simp only [k6DispatchCode, k6Handshake, List.append_assoc, List.cons_append, List.nil_append,
                    List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h | h | h | h | h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with he hv; injection he with _ hqp _; exact absurd (congrArg Addr.region hqp).symm splitsSrc_ne_sig)
                    | (injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨2, rfl⟩))
              · cases hb
            | cons _ _ => simp [k6DispatchExpectedBody] at hb
      | _ => simp [k6DispatchExpectedBody] at hb)
    (fun b code hb src' hm' => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k6DispatchExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              simp only [k6DispatchExpectedBody] at hb; split at hb
              · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                interval_cases rb <;> interval_cases pb <;> (
                  simp only [k6DispatchCode, k6Handshake, List.append_assoc, List.cons_append, List.nil_append,
                    List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h | h | h | h | h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with _ hd; simp only [dataSrcAddr, dataDstAddr, splitsDstAddr, sigAddr, Addr.mk.injEq, dataSrc_ne_sig, dataDst_ne_sig, splitsDst_ne_sig, dataSrc_ne_sig.symm, dataDst_ne_sig.symm, splitsDst_ne_sig.symm, and_false, false_and] at hd))
              · cases hb
            | cons _ _ => simp [k6DispatchExpectedBody] at hb
      | _ => simp [k6DispatchExpectedBody] at hb)
    run

/-- Helper: value of a cell `p` written uniquely by a single CTA `a` at script position `posS`
(when `p` is written by a single `.copy` from `src` at `(posL, posS)` and `src` is never written before `posL`,
OR `src` is written uniquely by `a` at `posW < posL`!). -/
private theorem k6_unique_owner_cell {w : CellWrites} {body : Agent → Option (List Protocol.Instr)}
    {init : DistState} {cs f}
    (hsup : ∀ a code, body a = some code → SupportedCode k6Symm a code)
    (run : Run (Protocol.launch (mkEnv k6Symm w) body) ((Protocol.launch (mkEnv k6Symm w) body).initial init) cs f)
    {a : Agent} {p : Addr} {posS : Nat} {val : MemCell}
    (hgetS : ∃ iS, (actorIssued a f.history)[posS]? = some (iS, .access .store p .plain, .store val))
    (huniq : ∀ i' a' m' v',
      f.history[i']? = some (.issued a' ⟨a', .access .store p m', .store v'⟩) →
      a' = a ∧ (actorIssued a f.history)[posS]? = some (i', .access .store p m', .store v')) :
    f.mem.cell p = val := by
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  obtain ⟨iS, hget⟩ := hgetS
  have hiS : f.history[iS]? = some (.issued a ⟨a, .access .store p .plain, .store val⟩) :=
    ((actorIssued_spec hsup run a).2.2 iS _ _).mp (List.mem_of_getElem? hget)
  rw [hmem]
  rcases replayMem_cases w init f.history p hsupp with
    ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
  · exfalso; exact hnoW iS _ hiS ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
  · obtain ⟨rfl, hgetL⟩ := huniq ilast alast mlast vlast hilast
    rw [hget] at hgetL
    injection hgetL with hp; injection hp with _ hp2; injection hp2 with _ hvEq
    injection hvEq with hv'; rw [hcellEq, ← hv']

/-- Helper: value of a cell written by a 2-step chain inside a single CTA `a`:
1. `a` copies `s0 → s1` at `(pL0, pS0)` (with `s0` read-only in `f.history`),
2. `a` copies `s1 → s2` at `(pL1, pS1)` (with `pS0 < pL1` and `s1` uniquely written at `pS0`),
3. `s2` is uniquely written at `pS1`.
Then `f.mem.cell s2 = init.cell s0`! -/
private theorem k6_two_stage_copy_cell {w : CellWrites} {body : Agent → Option (List Protocol.Instr)}
    {init : DistState} {cs f}
    (hsup : ∀ a code, body a = some code → SupportedCode k6Symm a code)
    (run : Run (Protocol.launch (mkEnv k6Symm w) body) ((Protocol.launch (mkEnv k6Symm w) body).initial init) cs f)
    (done : Complete f)
    {a : Agent} {s0 s1 s2 : Addr} {pL0 pS0 pL1 pS1 : Nat}
    (hS0 : pS0 = pL0 + 1) (hS1 : pS1 = pL1 + 1) (hord : pS0 < pL1)
    (hlen : pS1 < (scriptTrace a ((body a).getD [])).length)
    (hscrL0 : (scriptTrace a ((body a).getD []))[pL0]? = some (a, .access .load s0 .plain))
    (hscrS0 : (scriptTrace a ((body a).getD []))[pS0]? = some (a, .access .store s1 .plain))
    (hscrL1 : (scriptTrace a ((body a).getD []))[pL1]? = some (a, .access .load s1 .plain))
    (hscrS1 : (scriptTrace a ((body a).getD []))[pS1]? = some (a, .access .store s2 .plain))
    (hnoW0 : ∀ (idx : Nat) x, f.history[idx]? = some x → ¬ writesCell s0 x)
    (huniq1 : ∀ i' a' m' v',
      f.history[i']? = some (.issued a' ⟨a', .access .store s1 m', .store v'⟩) →
      a' = a ∧ (actorIssued a f.history)[pS0]? = some (i', .access .store s1 m', .store v'))
    (huniq2 : ∀ i' a' m' v',
      f.history[i']? = some (.issued a' ⟨a', .access .store s2 m', .store v'⟩) →
      a' = a ∧ (actorIssued a f.history)[pS1]? = some (i', .access .store s2 m', .store v')) :
    f.mem.cell s2 = init.cell s0 := by
  have hsupp := protocol_history_supported hsup run
  have hlenAct : (actorIssued a f.history).length = (scriptTrace a ((body a).getD [])).length := by
    have h := congrArg List.length (actorIssued_complete hsup run done a)
    simpa using h
  subst hS0; subst hS1
  obtain ⟨iL0, dL0, hgetL0, hiL0⟩ := actorIssued_at_pos hsup run (by omega) hscrL0
  obtain ⟨iS0, dS0, hgetS0, hiS0⟩ := actorIssued_at_pos hsup run (by omega) hscrS0
  obtain ⟨iL1, dL1, hgetL1, hiL1⟩ := actorIssued_at_pos hsup run (by omega) hscrL1
  obtain ⟨iS1, dS1, hgetS1, hiS1⟩ := actorIssued_at_pos hsup run (by omega) hscrS1
  obtain ⟨hlt0, hnb0⟩ := actorIssued_consecutive_no_between hsup run hgetL0 hgetS0
  obtain ⟨hlt1, hnb1⟩ := actorIssued_consecutive_no_between hsup run hgetL1 hgetS1
  have hdL0 : dL0 = .noValue := by cases hsupp _ (List.mem_of_getElem? hiL0); rfl
  have hdL1 : dL1 = .noValue := by cases hsupp _ (List.mem_of_getElem? hiL1); rfl
  subst hdL0; subst hdL1
  obtain ⟨_, _, hVal0⟩ := protocol_copy_value hsup run hlt0 hiL0 hiS0 hnb0
  obtain ⟨_, _, hVal1⟩ := protocol_copy_value hsup run hlt1 hiL1 hiS1 hnb1
  subst hVal0; subst hVal1
  have hs0Val : (replayMem w init (f.history.take iL0)).cell s0 = init.cell s0 := by
    rcases replayMem_cases w init (f.history.take iL0) s0 (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
      ⟨_, hEq⟩ | ⟨iw, _, mw, _, hiwlt, hiw, _, _⟩
    · exact hEq
    · exfalso; have hiwlt' : iw < iL0 := by have := List.length_take_le iL0 f.history; omega
      rw [List.getElem?_take_of_lt hiwlt'] at hiw
      exact hnoW0 iw _ hiw ⟨.store, mw, by simp [Occurrence.access, Event.accesses], rfl⟩
  have hltS0L1 : iS0 < iL1 :=
    pairwise_lt_of_getElem? (actorIssued_spec hsup run a).2.1 hord hgetS0 hgetL1
  have hs1Val : (replayMem w init (f.history.take iL1)).cell s1 = init.cell s0 := by
    rcases replayMem_cases w init (f.history.take iL1) s1 (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
      ⟨hnoW, _⟩ | ⟨iw, aw, mw, vw, hiwlt, hiw, hcellEq, _⟩
    · exfalso
      have hiS0' : (f.history.take iL1)[iS0]? = some (.issued a ⟨a, .access .store s1 .plain, .store ((replayMem w init (f.history.take iL0)).cell s0)⟩) := by
        rw [List.getElem?_take_of_lt hltS0L1]; exact hiS0
      exact hnoW iS0 _ hiS0' ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
    · have hiwlt' : iw < iL1 := by have := List.length_take_le iL1 f.history; omega
      rw [List.getElem?_take_of_lt hiwlt'] at hiw
      obtain ⟨rfl, hgetW⟩ := huniq1 iw aw mw vw hiw
      rw [hgetS0] at hgetW
      injection hgetW with hp; injection hp with _ hp2; injection hp2 with _ hvEq
      injection hvEq with hv'; rw [hcellEq, ← hv', hs0Val]
  rw [k6_unique_owner_cell hsup run ⟨iS1, hgetS1⟩ huniq2, hs1Val]

/-- Helper: value of a cell written by a 2-step static-store-then-copy chain inside CTA `a`:
1. `a` emits `.store val` to `s1` at `pW`,
2. `a` copies `s1 → s2` at `(pL, pS)` with `pW < pL`,
3. `s1` is uniquely written at `pW` and `s2` is uniquely written at `pS`.
Then `f.mem.cell s2 = val`! -/
private theorem k6_emit_then_copy_cell {w : CellWrites} {body : Agent → Option (List Protocol.Instr)}
    {init : DistState} {cs f}
    (hsup : ∀ a code, body a = some code → SupportedCode k6Symm a code)
    (run : Run (Protocol.launch (mkEnv k6Symm w) body) ((Protocol.launch (mkEnv k6Symm w) body).initial init) cs f)
    (done : Complete f)
    {a : Agent} {s1 s2 : Addr} {pW pL pS : Nat} {val : MemCell}
    (hS : pS = pL + 1) (hord : pW < pL)
    (hlen : pS < (scriptTrace a ((body a).getD [])).length)
    (hscrW : (scriptTrace a ((body a).getD []))[pW]? = some (a, .access .store s1 .plain))
    (hdataW : (instrEmitData ((body a).getD []))[pW]? = some (some val))
    (hscrL : (scriptTrace a ((body a).getD []))[pL]? = some (a, .access .load s1 .plain))
    (hscrS : (scriptTrace a ((body a).getD []))[pS]? = some (a, .access .store s2 .plain))
    (huniq1 : ∀ i' a' m' v',
      f.history[i']? = some (.issued a' ⟨a', .access .store s1 m', .store v'⟩) →
      a' = a ∧ (actorIssued a f.history)[pW]? = some (i', .access .store s1 m', .store v'))
    (huniq2 : ∀ i' a' m' v',
      f.history[i']? = some (.issued a' ⟨a', .access .store s2 m', .store v'⟩) →
      a' = a ∧ (actorIssued a f.history)[pS]? = some (i', .access .store s2 m', .store v')) :
    f.mem.cell s2 = val := by
  have hsupp := protocol_history_supported hsup run
  have hlenAct : (actorIssued a f.history).length = (scriptTrace a ((body a).getD [])).length := by
    have h := congrArg List.length (actorIssued_complete hsup run done a)
    simpa using h
  subst hS
  obtain ⟨iW, dW, hgetW, hiW⟩ := actorIssued_at_pos hsup run (by omega) hscrW
  obtain ⟨iL, dL, hgetL, hiL⟩ := actorIssued_at_pos hsup run (by omega) hscrL
  obtain ⟨iS, dS, hgetS, hiS⟩ := actorIssued_at_pos hsup run (by omega) hscrS
  have hdW : dW = .store val := actorIssued_emit_data_at_pos hsup run hgetW hdataW
  subst hdW
  obtain ⟨hltLS, hnb⟩ := actorIssued_consecutive_no_between hsup run hgetL hgetS
  have hdL : dL = .noValue := by cases hsupp _ (List.mem_of_getElem? hiL); rfl
  subst hdL
  obtain ⟨_, _, hValS⟩ := protocol_copy_value hsup run hltLS hiL hiS hnb
  subst hValS
  have hltWL : iW < iL := pairwise_lt_of_getElem? (actorIssued_spec hsup run a).2.1 hord hgetW hgetL
  have hs1Val : (replayMem w init (f.history.take iL)).cell s1 = val := by
    rcases replayMem_cases w init (f.history.take iL) s1 (fun y hy => hsupp y (List.mem_of_mem_take hy)) with
      ⟨hnoW, _⟩ | ⟨iw, aw, mw, vw, hiwlt, hiw, hcellEq, _⟩
    · exfalso
      have hiW' : (f.history.take iL)[iW]? = some (.issued a ⟨a, .access .store s1 .plain, .store val⟩) := by
        rw [List.getElem?_take_of_lt hltWL]; exact hiW
      exact hnoW iW _ hiW' ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
    · have hiwlt' : iw < iL := by have := List.length_take_le iL f.history; omega
      rw [List.getElem?_take_of_lt hiwlt'] at hiw
      obtain ⟨rfl, hgetW2⟩ := huniq1 iw aw mw vw hiw
      rw [hgetW] at hgetW2
      injection hgetW2 with hp; injection hp with _ hp2; injection hp2 with _ hvEq
      injection hvEq with hv'; rw [hcellEq, ← hv']
  rw [k6_unique_owner_cell hsup run ⟨iS, hgetS⟩ huniq2, hs1Val]

/-- Helper: prove uniqueness of store `(a, pos)` for any cell `p` in a fixed 4-CTA body by finite inspection! -/
private theorem k6_dispatch_store_unique {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k6Symm w)
        (k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k6Symm w)
        (k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    {r pid pos : Nat} {p : Addr}
    (hr : r < 2) (hp : pid < 2)
    (honly : ∀ r' pid' : Fin 2, ∀ pos' e',
      (scriptTrace (k6Cta r'.val pid'.val) (k6DispatchCode (.atomic .sys .release) (.atomic .sys .acquire) r'.val pid'.val))[pos']? =
        some (k6Cta r'.val pid'.val, e') →
      (∃ m', e' = .access .store p m') →
      r'.val = r ∧ pid'.val = pid ∧ pos' = pos) :
    ∀ i' a' m' v',
      f.history[i']? = some (.issued a' ⟨a', .access .store p m', .store v'⟩) →
      a' = k6Cta r pid ∧ (actorIssued (k6Cta r pid) f.history)[pos]? = some (i', .access .store p m', .store v') := by
  have hsup := k6_dispatch_supported (.atomic .sys .release) (.atomic .sys .acquire)
  intro i' a' m' v' hi'
  obtain ⟨pos', _, hget', hscr'⟩ := issued_has_script_pos hsup run hi'
  cases a' with
  | cta c =>
    cases c with | mk r' pids =>
      cases pids with
      | nil => simp [k6DispatchExpectedBody, scriptTrace] at hscr'
      | cons pid' rest =>
        cases rest with
        | nil =>
          by_cases hlt : r' < 2 ∧ pid' < 2
          · simp only [k6DispatchExpectedBody] at hscr'; rw [if_pos hlt] at hscr'
            simp only [Option.getD_some] at hscr'
            obtain ⟨rfl, rfl, rfl⟩ := honly ⟨r', hlt.1⟩ ⟨pid', hlt.2⟩ pos' _ hscr' ⟨m', rfl⟩
            exact ⟨rfl, hget'⟩
          · simp only [k6DispatchExpectedBody] at hscr'; rw [if_neg hlt] at hscr'; simp [scriptTrace] at hscr'
        | cons _ _ => simp [k6DispatchExpectedBody, scriptTrace] at hscr'
  | _ => simp [k6DispatchExpectedBody, scriptTrace] at hscr'

private theorem k6_dispatch_no_write_send {w : CellWrites} {init : DistState} {cs f}
    (run : Run (Protocol.launch (mkEnv k6Symm w)
        (k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire)))
      ((Protocol.launch (mkEnv k6Symm w)
        (k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))).initial init) cs f)
    (r off : Nat) :
    ∀ (idx : Nat) x, f.history[idx]? = some x → ¬ writesCell (sendAddr r off) x := by
  have hsup := k6_dispatch_supported (.atomic .sys .release) (.atomic .sys .acquire)
  intro idx x hidx ⟨kind, mode, hacc, hw⟩
  obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued hsup run hidx hacc
  obtain ⟨pos, _, _, hscr⟩ := issued_has_script_pos hsup run hidx
  have hst : kind = .store := by
    cases protocol_history_supported hsup run _ (List.mem_of_getElem? hidx) <;>
      simp [Event.accesses] at ha <;> rcases ha with ⟨rfl, -, -⟩ <;>
      first | (simp [AccessKind.writes] at hw; done) | rfl
  subst hst
  have heq : e = .access .store (sendAddr r off) mode := by
    cases protocol_history_supported hsup run _ (List.mem_of_getElem? hidx) <;>
      simp [Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩; rfl
  subst heq
  cases a with
  | cta c =>
    cases c with | mk r' pids =>
      cases pids with
      | nil => simp [k6DispatchExpectedBody, scriptTrace] at hscr
      | cons pid' rest =>
        cases rest with
        | nil =>
          by_cases hlt : r' < 2 ∧ pid' < 2
          · simp only [k6DispatchExpectedBody] at hscr; rw [if_pos hlt] at hscr
            simp only [Option.getD_some] at hscr
            rcases hlt with ⟨hr', hp'⟩
            have hmem := List.mem_of_getElem? hscr
            interval_cases r' <;> interval_cases pid' <;>
              simp only [k6DispatchCode, k6Handshake, scriptTrace, List.cons_append, List.nil_append,
                List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq, Event.access.injEq, reduceCtorEq,
                sendAddr, dataSrcAddr, dataDstAddr, splitsSrcAddr, splitsDstAddr, sigAddr, Addr.mk.injEq,
                send_ne_dataSrc, send_ne_dataDst, send_ne_splitsSrc, send_ne_splitsDst, send_ne_sig,
                send_ne_dataSrc.symm, send_ne_dataDst.symm, send_ne_splitsSrc.symm, send_ne_splitsDst.symm, send_ne_sig.symm,
                and_false, false_and, or_self] at hmem
          · simp only [k6DispatchExpectedBody] at hscr; rw [if_neg hlt] at hscr; simp [scriptTrace] at hscr
        | cons _ _ => simp [k6DispatchExpectedBody, scriptTrace] at hscr
  | _ => simp [k6DispatchExpectedBody, scriptTrace] at hscr

/-- Every completed schedule of AST-derived K6 BF16 Dispatch (`MODE = 0`) delivers all BF16 rows,
all `splits_dst` headers, and sets all active-bank `signal` words to `CALL_COUNT = 2`. -/
theorem k6_dispatch_post (w : CellWrites) (init : DistState) (hmeta : K6DispatchMeta init) {cs f}
    (run : Run (k6DispatchLaunch init w) ((k6DispatchLaunch init w).initial init) cs f) (done : Complete f) :
    K6DispatchResult init f.mem ∧ K6DoneSignals f.mem := by
  rw [k6_dispatch_launch_eq init hmeta] at run
  have hsup := k6_dispatch_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  have hUniq : ∀ (r pid pos : Nat) (p : Addr), r < 2 → pid < 2 →
      (∀ r' pid' : Fin 2, ∀ pos' e',
        (scriptTrace (k6Cta r'.val pid'.val) (k6DispatchCode (.atomic .sys .release) (.atomic .sys .acquire) r'.val pid'.val))[pos']? =
          some (k6Cta r'.val pid'.val, e') →
        (∃ m', e' = .access .store p m') → r'.val = r ∧ pid'.val = pid ∧ pos' = pos) →
      ∀ i' a' m' v', f.history[i']? = some (.issued a' ⟨a', .access .store p m', .store v'⟩) →
      a' = k6Cta r pid ∧ (actorIssued (k6Cta r pid) f.history)[pos]? = some (i', .access .store p m', .store v') :=
    fun r pid pos p hr hp ho => k6_dispatch_store_unique run hr hp ho
  -- Finite uniqueness discharge over the 4 CTAs using `SymAddr` (`Name`/`Nat` equality)!
  have checkUniq : ∀ (r pid pos : Nat) (sp : SymAddr), r < 2 → pid < 2 → sp.region ∈ k6AllRegions →
      (∀ r' pid' : Fin 2, ∀ pos' : Fin 24,
        (match (symStoreAddrs (k6DispatchSymCode (.atomic .sys .release) (.atomic .sys .acquire) r'.val pid'.val))[pos'.val]? with
        | some (some q) => (q.region ∈ k6AllRegions) && (!(q == sp) || (r'.val == r && pid'.val == pid && pos'.val == pos))
        | _ => Bool.true) = Bool.true) →
      ∀ i' a' m' v', f.history[i']? = some (.issued a' ⟨a', .access .store sp.toAddr m', .store v'⟩) →
      a' = k6Cta r pid ∧ (actorIssued (k6Cta r pid) f.history)[pos]? = some (i', .access .store sp.toAddr m', .store v') := by
    intro r pid pos sp hr hp hspReg hfin
    refine hUniq r pid pos sp.toAddr hr hp (fun r' pid' pos' e' hscr ⟨m', heq⟩ => ?_)
    subst heq
    have hlt24 : pos' < 24 := by
      have hlt := (List.getElem?_eq_some_iff.mp hscr).1
      fin_cases r' <;> fin_cases pid' <;> simp [k6DispatchCode, k6Handshake, scriptTrace] at hlt <;> omega
    rw [← k6DispatchSymCode_map _ _ r' pid'] at hscr
    obtain ⟨q, hqGet, hqAddr⟩ := scriptTrace_store_eq_symStoreAddrs _ _ pos' sp.toAddr m' hscr
    have hf := hfin r' pid' ⟨pos', hlt24⟩
    rw [hqGet] at hf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
    have hqEq : q = sp := k6_symAddr_toAddr_inj hf.1 hspReg hqAddr
    subst hqEq
    have h2 := hf.2
    simp only [beq_self_eq_true, Bool.not_true, Bool.false_or, Bool.and_eq_true, beq_iff_eq] at h2
    exact ⟨h2.1.1, h2.1.2, h2.2⟩
  constructor
  · refine ⟨fun k => ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · fin_cases k
      · refine ⟨?_, ?_, ?_, ?_⟩
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 0) (pL0 := 2) (pS0 := 3) (pL1 := 6) (pS1 := 7)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 0 0)
            (checkUniq 0 0 3 ⟨.global 0, `data_src, 0⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 0 0 7 ⟨.global 0, `data_dst, 0⟩ (by decide) (by decide) (by decide) (by decide))
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 1) (pL0 := 2) (pS0 := 3) (pL1 := 6) (pS1 := 7)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 0 2)
            (checkUniq 0 1 3 ⟨.global 0, `data_src, 2⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 0 1 7 ⟨.global 1, `data_dst, 0⟩ (by decide) (by decide) (by decide) (by decide))
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 1 0) (pL0 := 2) (pS0 := 3) (pL1 := 10) (pS1 := 11)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 1 0)
            (checkUniq 1 0 3 ⟨.global 1, `data_src, 0⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 1 0 11 ⟨.global 0, `data_dst, 4⟩ (by decide) (by decide) (by decide) (by decide))
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 1 0) (pL0 := 6) (pS0 := 7) (pL1 := 14) (pS1 := 15)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 1 2)
            (checkUniq 1 0 7 ⟨.global 1, `data_src, 2⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 1 0 15 ⟨.global 0, `data_dst, 6⟩ (by decide) (by decide) (by decide) (by decide))
      · refine ⟨?_, ?_, ?_, ?_⟩
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 0) (pL0 := 4) (pS0 := 5) (pL1 := 8) (pS1 := 9)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 0 1)
            (checkUniq 0 0 5 ⟨.global 0, `data_src, 1⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 0 0 9 ⟨.global 0, `data_dst, 1⟩ (by decide) (by decide) (by decide) (by decide))
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 1) (pL0 := 4) (pS0 := 5) (pL1 := 8) (pS1 := 9)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 0 3)
            (checkUniq 0 1 5 ⟨.global 0, `data_src, 3⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 0 1 9 ⟨.global 1, `data_dst, 1⟩ (by decide) (by decide) (by decide) (by decide))
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 1 0) (pL0 := 4) (pS0 := 5) (pL1 := 12) (pS1 := 13)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 1 1)
            (checkUniq 1 0 5 ⟨.global 1, `data_src, 1⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 1 0 13 ⟨.global 0, `data_dst, 5⟩ (by decide) (by decide) (by decide) (by decide))
        · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 1 0) (pL0 := 8) (pS0 := 9) (pL1 := 16) (pS1 := 17)
            rfl rfl (by decide) (by decide) rfl rfl rfl rfl (k6_dispatch_no_write_send run 1 3)
            (checkUniq 1 0 9 ⟨.global 1, `data_src, 3⟩ (by decide) (by decide) (by decide) (by decide))
            (checkUniq 1 0 17 ⟨.global 0, `data_dst, 7⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 0 0) (pW := 0) (pL := 10) (pS := 11)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 0 0 0 ⟨.global 0, `splits_src, 0⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 0 0 11 ⟨.global 0, `splits_dst, 0⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 0 0) (pW := 1) (pL := 12) (pS := 13)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 0 0 1 ⟨.global 0, `splits_src, 1⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 0 0 13 ⟨.global 0, `splits_dst, 1⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 1 0) (pW := 0) (pL := 18) (pS := 19)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 1 0 0 ⟨.global 1, `splits_src, 0⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 1 0 19 ⟨.global 0, `splits_dst, 2⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 1 0) (pW := 1) (pL := 20) (pS := 21)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 1 0 1 ⟨.global 1, `splits_src, 1⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 1 0 21 ⟨.global 0, `splits_dst, 3⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 0 1) (pW := 0) (pL := 10) (pS := 11)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 0 1 0 ⟨.global 0, `splits_src, 2⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 0 1 11 ⟨.global 1, `splits_dst, 0⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 0 1) (pW := 1) (pL := 12) (pS := 13)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 0 1 1 ⟨.global 0, `splits_src, 3⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 0 1 13 ⟨.global 1, `splits_dst, 1⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 1 1) (pW := 0) (pL := 2) (pS := 3)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 1 1 0 ⟨.global 1, `splits_src, 2⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 1 1 3 ⟨.global 1, `splits_dst, 2⟩ (by decide) (by decide) (by decide) (by decide))
    · exact k6_emit_then_copy_cell hsup run done (a := k6Cta 1 1) (pW := 1) (pL := 4) (pS := 5)
        rfl (by decide) (by decide) rfl rfl rfl rfl
        (checkUniq 1 1 1 ⟨.global 1, `splits_src, 3⟩ (by decide) (by decide) (by decide) (by decide))
        (checkUniq 1 1 5 ⟨.global 1, `splits_dst, 3⟩ (by decide) (by decide) (by decide) (by decide))
  · -- All 4 `signal` words equal `2`!
    intro r p
    have hSig : ∀ r' p' : Fin 2, ∃ aSig posSig,
        (scriptTrace aSig ((k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD []))[posSig]? =
          some (aSig, .access .store (sigAddr r'.val p'.val) (.atomic .sys .release)) ∧
        (instrEmitData ((k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD []))[posSig]? = some (some (.of .nat 2)) ∧
        posSig < (scriptTrace aSig ((k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD [])).length := by
      intro r' p'
      fin_cases r' <;> fin_cases p'
      · exact ⟨k6Cta 0 0, 14, rfl, rfl, by decide⟩
      · exact ⟨k6Cta 1 0, 22, rfl, rfl, by decide⟩
      · exact ⟨k6Cta 0 1, 14, rfl, rfl, by decide⟩
      · exact ⟨k6Cta 1 1, 6, rfl, rfl, by decide⟩
    obtain ⟨aSig, posSig, hscr, hdata, hlt⟩ := hSig r p
    have hlenA : (actorIssued aSig f.history).length = (scriptTrace aSig ((k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD [])).length := by
      simpa using congrArg List.length (actorIssued_complete hsup run done aSig)
    obtain ⟨iS, dS, hgetS, hiS⟩ := actorIssued_at_pos hsup run (by omega) hscr
    have hdS : dS = .store (.of .nat 2) := actorIssued_emit_data_at_pos hsup run hgetS hdata
    subst hdS
    rw [hmem]
    rcases replayMem_cases w init f.history (sigAddr r.val p.val) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
    · exfalso; exact hnoW iS _ hiS ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
    · have hval2 := protocol_store_val_pred
        (fun _ q _ val => q.region = bufReg `signal → val = .of .nat 2) hsup
        (fun b code hb q m val hm hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k6DispatchExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k6DispatchExpectedBody] at hb; split at hb
                  · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                    interval_cases rb <;> interval_cases pb <;> (
                      simp only [k6DispatchCode, k6Handshake, List.cons_append, List.nil_append,
                        List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h | h | h | h | h | h | h | h | h | h | h | h
                      all_goals first
                        | (cases h; done)
                        | (injection h with he _; injection he with _ hqp _; subst hqp; exact absurd hreg splitsSrc_ne_sig)
                        | (injection h with _ hv; injection hv))
                  · cases hb
                | cons _ _ => simp [k6DispatchExpectedBody] at hb
          | _ => simp [k6DispatchExpectedBody] at hb)
        (fun b code hb src' dst' hm _ hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k6DispatchExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k6DispatchExpectedBody] at hb; split at hb
                  · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                    interval_cases rb <;> interval_cases pb <;> (
                      simp only [k6DispatchCode, k6Handshake, List.cons_append, List.nil_append,
                        List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h | h | h | h | h | h | h | h | h | h | h | h
                      all_goals first | (cases h; done) | (injection h with _ hd; subst hd; simp only [dataSrcAddr, dataDstAddr, splitsDstAddr, dataSrc_ne_sig, dataDst_ne_sig, splitsDst_ne_sig] at hreg))
                  · cases hb
                | cons _ _ => simp [k6DispatchExpectedBody] at hb
          | _ => simp [k6DispatchExpectedBody] at hb)
        run
      rw [hcellEq]
      exact hval2 _ (List.mem_of_getElem? hilast) alast (sigAddr r.val p.val) mlast vlast rfl rfl

/-- Constructive completing run for any 4-CTA K6 launch whose bodies are `pref r pid ++ k6Handshake`:
1. All 4 CTAs execute their non-wait prefixes + signal release (`signal = 2`),
2. All 4 CTAs execute their signal acquire wait (`signal == 2`) + finish! -/
private theorem k6_exists_complete_run (w : CellWrites) (init : DistState)
    (pref : Nat → Nat → List Protocol.Instr)
    (body : Agent → Option (List Protocol.Instr))
    (hbody : ∀ a, body a = match a with
      | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < 2 then some (pref r pid ++ k6Handshake (.atomic .sys .release) (.atomic .sys .acquire) r pid) else none
      | _ => none)
    (hsup : ∀ r pid, r < 2 → pid < 2 → SupportedCode k6Symm (k6Cta r pid) (pref r pid))
    (hnw : ∀ r pid, r < 2 → pid < 2 → ∀ ins ∈ pref r pid, ∀ c cmp n m d, ins ≠ .emit (.wait c cmp n m) d)
    (hns : ∀ r pid, r < 2 → pid < 2 → ∀ ins ∈ pref r pid,
      (∀ src dst, ins = .copy src dst → dst.region ≠ bufReg `signal) ∧
      (∀ p m v, ins = .emit (.access .store p m) (.store v) → p.region ≠ bufReg `signal)) :
    ∃ cs f, Run (Protocol.launch (mkEnv k6Symm w) body)
      ((Protocol.launch (mkEnv k6Symm w) body).initial init) cs f ∧ Complete f := by
  let env := mkEnv k6Symm w
  let s0 := (Protocol.launch env body).initial init
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have runPrefixAndRel (r pid : Nat) (hr : r < 2) (hp : pid < 2) {s : Config (List Protocol.Instr)}
      (hpc : s.pc (k6Cta r pid) = some (.ready (pref r pid ++ k6Handshake (.atomic .sys .release) (.atomic .sys .acquire) r pid)))
      (hpend : s.pending = []) (hcl : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
      ∃ cs t, Run (Protocol.launch env body) s cs t ∧
        t.pending = [] ∧ (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
        t.pc = Function.update s.pc (k6Cta r pid)
          (some (.ready [.emit (.wait (.word (sigAddr r pid)) .eq 2 (.atomic .sys .acquire)) .noValue])) ∧
        t.mem.cell (sigAddr pid r) = .of .nat 2 ∧
        ∀ q, q.region = bufReg `signal → q ≠ sigAddr pid r → t.mem.cell q = s.mem.cell q := by
    obtain ⟨_, s1, _, r1, _, _, p1, cl1, pc1, ms1⟩ :=
      run_nonwait_prefix (w := w) (body := body) (pref r pid) _ hpc hpend hcl (hsup r pid hr hp) (hnw r pid hr hp) (hns r pid hr hp)
    obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
      run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]; rfl) p1 cl1 (k6_acc_symm _ _ _ _ (by decide))
    refine ⟨_, s2, run_trans r1 r2, p2, cl2, ?_, ?_, fun q hreg hne => ?_⟩
    · rw [pc2, pc1]; simp [Function.update_idem]
    · rw [m2]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
    · rw [m2]; dsimp only [env, mkEnv]; exact (w.read_other _ _ _ _ hne).trans (ms1 q hreg)
  have runWaitFin (r pid : Nat) {s : Config (List Protocol.Instr)}
      (hpc : s.pc (k6Cta r pid) = some (.ready [.emit (.wait (.word (sigAddr r pid)) .eq 2 (.atomic .sys .acquire)) .noValue]))
      (hpend : s.pending = []) (hcl : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
      (hsig : s.mem.cell (sigAddr r pid) = .of .nat 2) :
      ∃ cs t, Run (Protocol.launch env body) s cs t ∧
        t.pending = [] ∧ (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
        t.pc = Function.update s.pc (k6Cta r pid) none ∧ t.mem = s.mem := by
    obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
      run_emit_wait (env := env) (body := body) hpc hpend hcl (k6_acc_symm _ _ _ _ (by decide)) (by rw [hsig]; rfl)
    obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
      run_finish (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1
    refine ⟨_, s2, run_trans r1 r2, p2, cl2, ?_, by rw [m2, m1]⟩
    rw [pc2, pc1]; simp [Function.update_idem]
  have hpcInit : ∀ r pid, r < 2 → pid < 2 →
      s0.pc (k6Cta r pid) = some (.ready (pref r pid ++ k6Handshake (.atomic .sys .release) (.atomic .sys .acquire) r pid)) := by
    intro r pid hr hp
    simp only [s0, Launch.initial, Protocol.launch, hbody, k6Cta]
    rw [if_pos ⟨hr, hp⟩]; rfl
  -- Phase 1: all 4 CTAs execute prefix + release
  obtain ⟨_, s1, r1, p1, cl1, pc1, f1, fr1⟩ := runPrefixAndRel 0 0 (by decide) (by decide) (hpcInit 0 0 (by decide) (by decide)) hp0 hcl0
  obtain ⟨_, s2, r2, p2, cl2, pc2, f2, fr2⟩ := runPrefixAndRel 0 1 (by decide) (by decide) (by rw [pc1, Function.update_of_ne (by decide)]; exact hpcInit 0 1 (by decide) (by decide)) p1 cl1
  obtain ⟨_, s3, r3, p3, cl3, pc3, f3, fr3⟩ := runPrefixAndRel 1 0 (by decide) (by decide) (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hpcInit 1 0 (by decide) (by decide)) p2 cl2
  obtain ⟨_, s4, r4, p4, cl4, pc4, f4, fr4⟩ := runPrefixAndRel 1 1 (by decide) (by decide) (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hpcInit 1 1 (by decide) (by decide)) p3 cl3
  have hs00 : s4.mem.cell (sigAddr 0 0) = .of .nat 2 := by rw [fr4 _ rfl (sigAddr_ne_of_ne (by decide)), fr3 _ rfl (sigAddr_ne_of_ne (by decide)), fr2 _ rfl (sigAddr_ne_of_ne (by decide)), f1]
  have hs10 : s4.mem.cell (sigAddr 1 0) = .of .nat 2 := by rw [fr4 _ rfl (sigAddr_ne_of_ne (by decide)), fr3 _ rfl (sigAddr_ne_of_ne (by decide)), f2]
  have hs01 : s4.mem.cell (sigAddr 0 1) = .of .nat 2 := by rw [fr4 _ rfl (sigAddr_ne_of_ne (by decide)), f3]
  have hs11 : s4.mem.cell (sigAddr 1 1) = .of .nat 2 := f4
  -- Phase 2: all 4 CTAs execute wait + finish
  obtain ⟨_, s5, r5, p5, cl5, pc5, m5⟩ := runWaitFin 0 0 (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_self]) p4 cl4 hs00
  obtain ⟨_, s6, r6, p6, cl6, pc6, m6⟩ := runWaitFin 0 1 (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_self]) p5 cl5 (m5 ▸ hs01)
  obtain ⟨_, s7, r7, p7, cl7, pc7, m7⟩ := runWaitFin 1 0 (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_self]) p6 cl6 (m6 ▸ m5 ▸ hs10)
  obtain ⟨_, s8, r8, p8, _, pc8, _⟩ := runWaitFin 1 1 (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_self]) p7 cl7 (m7 ▸ m6 ▸ m5 ▸ hs11)
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6 (run_trans r7 r8))))))
  refine ⟨_, s8, hrun, ?_, by rw [p8]; intro o ho; cases ho⟩
  intro a
  rw [pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [s0, Launch.initial, Protocol.launch, hbody, Function.update, k6Cta]
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : r < 2 ∧ pid < 2
          · rcases h with ⟨hr, hp⟩; interval_cases r <;> interval_cases pid <;> simp [Function.update, k6Cta]
          · have hneC : ∀ r' p', r' < 2 → p' < 2 → Agent.cta ⟨r, [pid]⟩ ≠ k6Cta r' p' := by
              intro r' p' hr' hp' heq; cases heq; exact h ⟨hr', hp'⟩
            simp only [
              Function.update_of_ne (hneC 1 1 (by decide) (by decide)),
              Function.update_of_ne (hneC 1 0 (by decide) (by decide)),
              Function.update_of_ne (hneC 0 1 (by decide) (by decide)),
              Function.update_of_ne (hneC 0 0 (by decide) (by decide))]
            simp only [s0, Launch.initial, Protocol.launch, hbody]
            rw [if_neg h]; rfl
        | cons _ _ => simp [s0, Launch.initial, Protocol.launch, hbody, Function.update, k6Cta]
  | _ => simp [s0, Launch.initial, Protocol.launch, hbody, Function.update, k6Cta]

/-- **Main K6 BF16 Dispatch S4 Correctness Theorem:** AST-derived `k6DispatchLaunch init w`
(`MODE = 0`) lowered directly against `init` satisfies `ImplementsAll` against
`K6DispatchResult ∧ K6DoneSignals` and `Completes` under `K6DispatchMeta init ∧ K6FreshSignals init`. -/
theorem k6_dispatch_implementsAll_completes (w : CellWrites) (init : DistState)
    (hmeta : K6DispatchMeta init) (hfresh : K6FreshSignals init) :
    ImplementsAll (k6DispatchLaunch init w) init (fun f => K6DispatchResult init f.mem ∧ K6DoneSignals f.mem) ∧
    Completes (k6DispatchLaunch init w) init := by
  have hsound : SoundLaunch (k6DispatchLaunch init w) := by
    rw [k6_dispatch_launch_eq init hmeta]
    refine protocol_sound k6Symm w _ (k6_dims fun a hs => ?_) (k6_dispatch_supported _ _)
    cases a with
    | cta c => cases c with | mk r pids => cases pids with | nil => simp [k6DispatchExpectedBody] at hs | cons p rs => cases rs with | nil => exact ⟨r, p, rfl⟩ | cons _ _ => simp [k6DispatchExpectedBody] at hs
    | _ => simp [k6DispatchExpectedBody] at hs
  have hdrf := k6_dispatch_drf w init hmeta
  let dispPref (r pid : Nat) : List Protocol.Instr :=
    match r, pid with
    | 0, 0 =>
      [.emit (.access .store (splitsSrcAddr 0 0) .plain) (.store (.of .int 1)),
       .emit (.access .store (splitsSrcAddr 0 1) .plain) (.store (.of .int 0)),
       .copy (sendAddr 0 0) (dataSrcAddr 0 0), .copy (sendAddr 0 1) (dataSrcAddr 0 1),
       .copy (dataSrcAddr 0 0) (dataDstAddr 0 0), .copy (dataSrcAddr 0 1) (dataDstAddr 0 1),
       .copy (splitsSrcAddr 0 0) (splitsDstAddr 0 0), .copy (splitsSrcAddr 0 1) (splitsDstAddr 0 1)]
    | 0, 1 =>
      [.emit (.access .store (splitsSrcAddr 0 2) .plain) (.store (.of .int 1)),
       .emit (.access .store (splitsSrcAddr 0 3) .plain) (.store (.of .int 1)),
       .copy (sendAddr 0 2) (dataSrcAddr 0 2), .copy (sendAddr 0 3) (dataSrcAddr 0 3),
       .copy (dataSrcAddr 0 2) (dataDstAddr 1 0), .copy (dataSrcAddr 0 3) (dataDstAddr 1 1),
       .copy (splitsSrcAddr 0 2) (splitsDstAddr 1 0), .copy (splitsSrcAddr 0 3) (splitsDstAddr 1 1)]
    | 1, 0 =>
      [.emit (.access .store (splitsSrcAddr 1 0) .plain) (.store (.of .int 2)),
       .emit (.access .store (splitsSrcAddr 1 1) .plain) (.store (.of .int 0)),
       .copy (sendAddr 1 0) (dataSrcAddr 1 0), .copy (sendAddr 1 1) (dataSrcAddr 1 1),
       .copy (sendAddr 1 2) (dataSrcAddr 1 2), .copy (sendAddr 1 3) (dataSrcAddr 1 3),
       .copy (dataSrcAddr 1 0) (dataDstAddr 0 4), .copy (dataSrcAddr 1 1) (dataDstAddr 0 5),
       .copy (dataSrcAddr 1 2) (dataDstAddr 0 6), .copy (dataSrcAddr 1 3) (dataDstAddr 0 7),
       .copy (splitsSrcAddr 1 0) (splitsDstAddr 0 2), .copy (splitsSrcAddr 1 1) (splitsDstAddr 0 3)]
    | 1, 1 =>
      [.emit (.access .store (splitsSrcAddr 1 2) .plain) (.store (.of .int 0)),
       .emit (.access .store (splitsSrcAddr 1 3) .plain) (.store (.of .int 2)),
       .copy (splitsSrcAddr 1 2) (splitsDstAddr 1 2), .copy (splitsSrcAddr 1 3) (splitsDstAddr 1 3)]
    | _, _ => []
  obtain ⟨cs, f, run, done⟩ := k6_exists_complete_run w init dispPref
    (k6DispatchExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))
    (fun a => by
      cases a with
      | cta c =>
        cases c with | mk r pids =>
          cases pids with
          | nil => rfl
          | cons p rs =>
            cases rs with
            | nil =>
              by_cases h : r < 2 ∧ p < 2
              · rcases h with ⟨hr, hp⟩; interval_cases r <;> interval_cases p <;> rfl
              · simp only [k6DispatchExpectedBody]; rw [if_neg h, if_neg h]
            | cons _ _ => rfl
      | _ => rfl)
    (fun r pid hr hp ins hm => by
      interval_cases r <;> interval_cases pid <;> (
        simp only [dispPref, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals first
          | exact k6_acc_symm _ _ _ _ (by decide)
          | exact ⟨k6_acc_send _ _ _, k6_acc_symm _ _ _ _ (by decide)⟩
          | exact ⟨k6_acc_symm _ _ _ _ (by decide), k6_acc_symm _ _ _ _ (by decide)⟩))
    (fun r pid hr hp ins hm c cmp n m d heq => by
      interval_cases r <;> interval_cases pid <;> simp [dispPref] at hm <;>
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> cases heq)
    (fun r pid hr hp ins hm => by
      interval_cases r <;> interval_cases pid <;> (
        simp only [dispPref, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals refine ⟨fun _ _ h => by first | (cases h; done) | (injection h with _ hd; subst hd; exact regName_ne),
          fun _ _ _ h => by first | (cases h; done) | (injection h with he _; injection he with _ hp _; subst hp; exact regName_ne)⟩))
  rw [← k6_dispatch_launch_eq init hmeta] at run
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k6_dispatch_no_fault w init hmeta hfresh r⟩,
          fun _ _ r d => k6_dispatch_post w init hmeta r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 5. K6 Combine (`MODE = 1`): `DRF`, `NoFault`, `Post`, and `ImplementsAll ∧ Completes` -/

private def combOwnerCells (r pid : Nat) : List SymAddr :=
  match r, pid with
  | 0, 0 =>
    [⟨.global 0, `send_tensor, 0⟩, ⟨.global 0, `send_tensor, 1⟩,
     ⟨.global 0, `data_src, 0⟩, ⟨.global 0, `data_src, 1⟩,
     ⟨.global 0, `data_dst, 0⟩, ⟨.global 0, `data_dst, 1⟩]
  | 0, 1 =>
    [⟨.global 0, `send_tensor, 2⟩, ⟨.global 0, `send_tensor, 3⟩,
     ⟨.global 0, `send_tensor, 4⟩, ⟨.global 0, `send_tensor, 5⟩,
     ⟨.global 0, `data_src, 4⟩, ⟨.global 0, `data_src, 5⟩,
     ⟨.global 0, `data_src, 6⟩, ⟨.global 0, `data_src, 7⟩,
     ⟨.global 1, `data_dst, 0⟩, ⟨.global 1, `data_dst, 1⟩,
     ⟨.global 1, `data_dst, 2⟩, ⟨.global 1, `data_dst, 3⟩]
  | 1, 0 =>
    [⟨.global 1, `send_tensor, 0⟩, ⟨.global 1, `send_tensor, 1⟩,
     ⟨.global 1, `data_src, 0⟩, ⟨.global 1, `data_src, 1⟩,
     ⟨.global 0, `data_dst, 2⟩, ⟨.global 0, `data_dst, 3⟩]
  | _, _ => []

private theorem combOwnerCells_in_k6 (r pid : Fin 2) :
    ∀ sp ∈ combOwnerCells r.val pid.val, sp.region ∈ k6AllRegions := by
  have h : ∀ r pid : Fin 2, (combOwnerCells r.val pid.val).all (fun sp => sp.region ∈ k6AllRegions) = Bool.true := by
    decide
  intro sp hsp
  have := List.all_eq_true.mp (h r pid) sp hsp
  simpa using this

private theorem combOwnerCells_disjoint (r1 p1 r2 p2 : Fin 2) (sp : SymAddr)
    (h1 : sp ∈ combOwnerCells r1.val p1.val) (h2 : sp ∈ combOwnerCells r2.val p2.val) :
    r1 = r2 ∧ p1 = p2 := by
  have h : ∀ r1 p1 r2 p2 : Fin 2,
      ((combOwnerCells r1.val p1.val).all (fun q => !(q ∈ combOwnerCells r2.val p2.val)) ||
        (r1 == r2 && p1 == p2)) = Bool.true := by decide
  have hf := h r1 p1 r2 p2
  rcases Bool.or_eq_true_iff.mp hf with hall | heq
  · have hnot := List.all_eq_true.mp hall sp h1
    simp [h2] at hnot
  · simp only [Bool.and_eq_true, beq_iff_eq] at heq
    exact heq

private theorem k6_combine_access_owner {a : Agent} {e : Event} {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    (p.region = bufReg `signal ∧ (m = .atomic .sys .release ∨ m = .atomic .sys .acquire)) ∨
    (p.region ≠ bufReg `signal ∧
      ∃ r pid : Fin 2, a = k6Cta r.val pid.val ∧ ∃ sp ∈ combOwnerCells r.val pid.val, p = sp.toAddr) := by
  have hall : ∀ r pid : Fin 2,
      (k6CombineSymCode (.atomic .sys .release) (.atomic .sys .acquire) r.val pid.val).all
        (symInstrAllAccesses (combOwnerCells r.val pid.val)) = Bool.true := by decide
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k6CombineExpectedBody, scriptTrace] at hmem
      | cons pid rest =>
        cases rest with
        | nil =>
          by_cases h : r < 2 ∧ pid < 2
          · simp only [k6CombineExpectedBody] at hmem; rw [if_pos h] at hmem
            simp only [Option.getD_some] at hmem
            rw [← k6CombineSymCode_map _ _ ⟨r, h.1⟩ ⟨pid, h.2⟩] at hmem
            rcases symInstrAllAccesses_sound (combOwnerCells_in_k6 ⟨r, h.1⟩ ⟨pid, h.2⟩) (hall ⟨r, h.1⟩ ⟨pid, h.2⟩) hmem hacc with hsig | ⟨hnsig, sp, hsp, hp⟩
            · exact Or.inl hsig
            · exact Or.inr ⟨hnsig, ⟨r, h.1⟩, ⟨pid, h.2⟩, rfl, sp, hsp, hp⟩
          · simp only [k6CombineExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
        | cons _ _ => simp [k6CombineExpectedBody, scriptTrace] at hmem
  | _ => simp [k6CombineExpectedBody, scriptTrace] at hmem

theorem k6_combine_drf (w : CellWrites) (init : DistState) (hmeta : K6CombineMeta init) :
    DRF (k6CombineLaunch init w) init := by
  rw [k6_combine_launch_eq init hmeta]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, _, hnatom, hnhb⟩
  have hsup := k6_combine_supported (.atomic .sys .release) (.atomic .sys .acquire)
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued hsup run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued hsup run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a1).getD []) :=
    (actorIssued_prefix hsup run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec hsup run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) a2).getD []) :=
    (actorIssued_prefix hsup run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec hsup run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  rcases k6_combine_access_owner hs1 ha1 with ⟨hreg1, hm1⟩ | ⟨hreg1, r1, p1, rfl, sp1, hsp1, rfl⟩ <;>
  rcases k6_combine_access_owner hs2 ha2 with ⟨hreg2, hm2⟩ | ⟨hreg2, r2, p2, rfl, sp2, hsp2, hspEq⟩
  · rcases hm1 with rfl | rfl <;> rcases hm2 with rfl | rfl <;> exact hnatom (by simp [Occurrence.owner, Mode.AtomicFor, Scope.covers])
  · exact absurd hreg1 hreg2
  · exact absurd hreg2 hreg1
  · have hsp : sp1 = sp2 :=
      k6_symAddr_toAddr_inj (combOwnerCells_in_k6 r1 p1 sp1 hsp1) (combOwnerCells_in_k6 r2 p2 sp2 hsp2) hspEq
    subst hsp
    obtain ⟨rfl, rfl⟩ := combOwnerCells_disjoint r1 p1 r2 p2 sp1 hsp1 hsp2
    exact hnhb (hb_of_po hij hi hj)

theorem k6_combine_no_fault (w : CellWrites) (init : DistState) (hmeta : K6CombineMeta init)
    (hfresh : K6FreshSignals init) {cs f}
    (run : Run (k6CombineLaunch init w) ((k6CombineLaunch init w).initial init) cs f) :
    ¬ Fault (k6CombineLaunch init w) f := by
  rw [k6_combine_launch_eq init hmeta] at run ⊢
  have hsup := k6_combine_supported (.atomic .sys .release) (.atomic .sys .acquire)
  refine protocol_no_fault hsup ?_ run
  intro a p n m hmem
  have hpSig : ∃ r q : Fin 2, p = sigAddr r.val q.val := by
    cases a with
    | cta c =>
      cases c with | mk r pids =>
        cases pids with
        | nil => simp [k6CombineExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 2 ∧ pid < 2
            · simp only [k6CombineExpectedBody] at hmem; rw [if_pos h] at hmem
              simp only [Option.getD_some] at hmem
              rcases h with ⟨hr, hp⟩
              interval_cases r <;> interval_cases pid <;> (
                simp [k6CombineCode, k6Handshake, scriptTrace] at hmem;
                rcases hmem with ⟨rfl, -, -⟩; exact ⟨⟨_, by decide⟩, ⟨_, by decide⟩, rfl⟩)
            · simp only [k6CombineExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k6CombineExpectedBody, scriptTrace] at hmem
    | _ => simp [k6CombineExpectedBody, scriptTrace] at hmem
  obtain ⟨r, q, rfl⟩ := hpSig
  refine protocol_nat_cell_preserved hsup ⟨0, by rw [hfresh r q]; rfl⟩
    (fun b code hb m' v hm' => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k6CombineExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              simp only [k6CombineExpectedBody] at hb; split at hb
              · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                interval_cases rb <;> interval_cases pb <;> (
                  simp only [k6CombineCode, k6Handshake, List.append_assoc, List.cons_append, List.nil_append,
                    List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with _ hv; injection hv with hv'; subst hv'; exact ⟨2, rfl⟩))
              · cases hb
            | cons _ _ => simp [k6CombineExpectedBody] at hb
      | _ => simp [k6CombineExpectedBody] at hb)
    (fun b code hb src' hm' => by
      cases b with
      | cta c =>
        cases c with | mk rb pids =>
          cases pids with
          | nil => simp [k6CombineExpectedBody] at hb
          | cons pb rest =>
            cases rest with
            | nil =>
              simp only [k6CombineExpectedBody] at hb; split at hb
              · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                interval_cases rb <;> interval_cases pb <;> (
                  simp only [k6CombineCode, k6Handshake, List.append_assoc, List.cons_append, List.nil_append,
                    List.mem_cons, List.not_mem_nil, or_false] at hm'
                  rcases hm' with h | h | h | h | h | h | h | h | h | h
                  all_goals first
                    | (cases h; done)
                    | (injection h with _ hd; simp only [dataSrcAddr, dataDstAddr, sigAddr, Addr.mk.injEq, dataSrc_ne_sig, dataDst_ne_sig, dataSrc_ne_sig.symm, dataDst_ne_sig.symm, and_false, false_and] at hd))
              · cases hb
            | cons _ _ => simp [k6CombineExpectedBody] at hb
      | _ => simp [k6CombineExpectedBody] at hb)
    run

theorem k6_combine_post (w : CellWrites) (init : DistState) (hmeta : K6CombineMeta init) {cs f}
    (run : Run (k6CombineLaunch init w) ((k6CombineLaunch init w).initial init) cs f) (done : Complete f) :
    K6CombineResult init f.mem ∧ K6DoneSignals f.mem := by
  rw [k6_combine_launch_eq init hmeta] at run
  have hsup := k6_combine_supported (.atomic .sys .release) (.atomic .sys .acquire)
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  have hnoSend : ∀ r off (idx : Nat) x, f.history[idx]? = some x → ¬ writesCell (sendAddr r off) x := by
    intro r off idx x hidx ⟨kind, mode, hacc, hw⟩
    obtain ⟨a, e, d, rfl, ha, _⟩ := protocol_access_issued hsup run hidx hacc
    obtain ⟨pos, _, _, hscr⟩ := issued_has_script_pos hsup run hidx
    have hst : kind = .store := by
      cases hsupp _ (List.mem_of_getElem? hidx) <;>
        simp [Event.accesses] at ha <;> rcases ha with ⟨rfl, -, -⟩ <;>
        first | (simp [AccessKind.writes] at hw; done) | rfl
    subst hst
    have heq : e = .access .store (sendAddr r off) mode := by
      cases hsupp _ (List.mem_of_getElem? hidx) <;>
        simp [Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩; rfl
    subst heq
    cases a with
    | cta c =>
      cases c with | mk r' pids =>
        cases pids with
        | nil => simp [k6CombineExpectedBody, scriptTrace] at hscr
        | cons pid' rest =>
          cases rest with
          | nil =>
            by_cases hlt : r' < 2 ∧ pid' < 2
            · simp only [k6CombineExpectedBody] at hscr; rw [if_pos hlt] at hscr
              simp only [Option.getD_some] at hscr
              rcases hlt with ⟨hr', hp'⟩
              have hmem' := List.mem_of_getElem? hscr
              interval_cases r' <;> interval_cases pid' <;>
                simp only [k6CombineCode, k6Handshake, scriptTrace, List.cons_append, List.nil_append,
                  List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq, Event.access.injEq, reduceCtorEq,
                  sendAddr, dataSrcAddr, dataDstAddr, sigAddr, Addr.mk.injEq,
                  send_ne_dataSrc, send_ne_dataDst, send_ne_sig,
                  send_ne_dataSrc.symm, send_ne_dataDst.symm, send_ne_sig.symm,
                  and_false, false_and, or_self] at hmem'
            · simp only [k6CombineExpectedBody] at hscr; rw [if_neg hlt] at hscr; simp [scriptTrace] at hscr
          | cons _ _ => simp [k6CombineExpectedBody, scriptTrace] at hscr
    | _ => simp [k6CombineExpectedBody, scriptTrace] at hscr
  have checkUniq : ∀ (r pid pos : Nat) (sp : SymAddr), r < 2 → pid < 2 → sp.region ∈ k6AllRegions →
      (∀ r' pid' : Fin 2, ∀ pos' : Fin 18,
        (match (symStoreAddrs (k6CombineSymCode (.atomic .sys .release) (.atomic .sys .acquire) r'.val pid'.val))[pos'.val]? with
        | some (some q) => (q.region ∈ k6AllRegions) && (!(q == sp) || (r'.val == r && pid'.val == pid && pos'.val == pos))
        | _ => Bool.true) = Bool.true) →
      ∀ i' a' m' v', f.history[i']? = some (.issued a' ⟨a', .access .store sp.toAddr m', .store v'⟩) →
      a' = k6Cta r pid ∧ (actorIssued (k6Cta r pid) f.history)[pos]? = some (i', .access .store sp.toAddr m', .store v') := by
    intro r pid pos sp hr hp hspReg hfin i' a' m' v' hi'
    obtain ⟨pos', _, hget', hscr'⟩ := issued_has_script_pos hsup run hi'
    cases a' with
    | cta c =>
      cases c with | mk r' pids =>
        cases pids with
        | nil => simp [k6CombineExpectedBody, scriptTrace] at hscr'
        | cons pid' rest =>
          cases rest with
          | nil =>
            by_cases hlt : r' < 2 ∧ pid' < 2
            · simp only [k6CombineExpectedBody] at hscr'; rw [if_pos hlt] at hscr'
              simp only [Option.getD_some] at hscr'
              have hlt18 : pos' < 18 := by
                have hltL := (List.getElem?_eq_some_iff.mp hscr').1
                rcases hlt with ⟨hr', hp'⟩; interval_cases r' <;> interval_cases pid' <;>
                  simp [k6CombineCode, k6Handshake, scriptTrace] at hltL <;> omega
              rw [← k6CombineSymCode_map _ _ ⟨r', hlt.1⟩ ⟨pid', hlt.2⟩] at hscr'
              obtain ⟨q, hqGet, hqAddr⟩ := scriptTrace_store_eq_symStoreAddrs _ _ pos' sp.toAddr m' hscr'
              have hf := hfin ⟨r', hlt.1⟩ ⟨pid', hlt.2⟩ ⟨pos', hlt18⟩
              rw [hqGet] at hf
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
              have hqEq : q = sp := k6_symAddr_toAddr_inj hf.1 hspReg hqAddr
              subst hqEq
              have h2 := hf.2
              simp only [beq_self_eq_true, Bool.not_true, Bool.false_or, Bool.and_eq_true, beq_iff_eq] at h2
              rcases h2 with ⟨⟨rfl, rfl⟩, rfl⟩
              exact ⟨rfl, hget'⟩
            · simp only [k6CombineExpectedBody] at hscr'; rw [if_neg hlt] at hscr'; simp [scriptTrace] at hscr'
          | cons _ _ => simp [k6CombineExpectedBody, scriptTrace] at hscr'
    | _ => simp [k6CombineExpectedBody, scriptTrace] at hscr'
  constructor
  · intro k; fin_cases k
    · refine ⟨?_, ?_, ?_, ?_⟩
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 0) (pL0 := 0) (pS0 := 1) (pL1 := 4) (pS1 := 5)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 0 0)
          (checkUniq 0 0 1 ⟨.global 0, `data_src, 0⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 0 0 5 ⟨.global 0, `data_dst, 0⟩ (by decide) (by decide) (by decide) (by decide))
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 1 0) (pL0 := 0) (pS0 := 1) (pL1 := 4) (pS1 := 5)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 1 0)
          (checkUniq 1 0 1 ⟨.global 1, `data_src, 0⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 1 0 5 ⟨.global 0, `data_dst, 2⟩ (by decide) (by decide) (by decide) (by decide))
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 1) (pL0 := 0) (pS0 := 1) (pL1 := 8) (pS1 := 9)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 0 2)
          (checkUniq 0 1 1 ⟨.global 0, `data_src, 4⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 0 1 9 ⟨.global 1, `data_dst, 0⟩ (by decide) (by decide) (by decide) (by decide))
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 1) (pL0 := 4) (pS0 := 5) (pL1 := 12) (pS1 := 13)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 0 4)
          (checkUniq 0 1 5 ⟨.global 0, `data_src, 6⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 0 1 13 ⟨.global 1, `data_dst, 2⟩ (by decide) (by decide) (by decide) (by decide))
    · refine ⟨?_, ?_, ?_, ?_⟩
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 0) (pL0 := 2) (pS0 := 3) (pL1 := 6) (pS1 := 7)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 0 1)
          (checkUniq 0 0 3 ⟨.global 0, `data_src, 1⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 0 0 7 ⟨.global 0, `data_dst, 1⟩ (by decide) (by decide) (by decide) (by decide))
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 1 0) (pL0 := 2) (pS0 := 3) (pL1 := 6) (pS1 := 7)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 1 1)
          (checkUniq 1 0 3 ⟨.global 1, `data_src, 1⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 1 0 7 ⟨.global 0, `data_dst, 3⟩ (by decide) (by decide) (by decide) (by decide))
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 1) (pL0 := 2) (pS0 := 3) (pL1 := 10) (pS1 := 11)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 0 3)
          (checkUniq 0 1 3 ⟨.global 0, `data_src, 5⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 0 1 11 ⟨.global 1, `data_dst, 1⟩ (by decide) (by decide) (by decide) (by decide))
      · exact k6_two_stage_copy_cell hsup run done (a := k6Cta 0 1) (pL0 := 6) (pS0 := 7) (pL1 := 14) (pS1 := 15)
          rfl rfl (by decide) (by decide) rfl rfl rfl rfl (hnoSend 0 5)
          (checkUniq 0 1 7 ⟨.global 0, `data_src, 7⟩ (by decide) (by decide) (by decide) (by decide))
          (checkUniq 0 1 15 ⟨.global 1, `data_dst, 3⟩ (by decide) (by decide) (by decide) (by decide))
  · intro r p
    have hSig : ∀ r' p' : Fin 2, ∃ aSig posSig,
        (scriptTrace aSig ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD []))[posSig]? =
          some (aSig, .access .store (sigAddr r'.val p'.val) (.atomic .sys .release)) ∧
        (instrEmitData ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD []))[posSig]? = some (some (.of .nat 2)) ∧
        posSig < (scriptTrace aSig ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD [])).length := by
      intro r' p'
      fin_cases r' <;> fin_cases p'
      · exact ⟨k6Cta 0 0, 8, rfl, rfl, by decide⟩
      · exact ⟨k6Cta 1 0, 8, rfl, rfl, by decide⟩
      · exact ⟨k6Cta 0 1, 16, rfl, rfl, by decide⟩
      · exact ⟨k6Cta 1 1, 0, rfl, rfl, by decide⟩
    obtain ⟨aSig, posSig, hscr, hdata, hlt⟩ := hSig r p
    have hlenA : (actorIssued aSig f.history).length = (scriptTrace aSig ((k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire) aSig).getD [])).length := by
      simpa using congrArg List.length (actorIssued_complete hsup run done aSig)
    obtain ⟨iS, dS, hgetS, hiS⟩ := actorIssued_at_pos hsup run (by omega) hscr
    have hdS : dS = .store (.of .nat 2) := actorIssued_emit_data_at_pos hsup run hgetS hdata
    subst hdS
    rw [hmem]
    rcases replayMem_cases w init f.history (sigAddr r.val p.val) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hilast, hcellEq, _⟩
    · exfalso; exact hnoW iS _ hiS ⟨.store, .atomic .sys .release, by simp [Occurrence.access, Event.accesses], rfl⟩
    · have hval2 := protocol_store_val_pred
        (fun _ q _ val => q.region = bufReg `signal → val = .of .nat 2) hsup
        (fun b code hb q m val hm hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k6CombineExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k6CombineExpectedBody] at hb; split at hb
                  · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                    interval_cases rb <;> interval_cases pb <;> (
                      simp only [k6CombineCode, k6Handshake, List.cons_append, List.nil_append,
                        List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h | h | h | h | h | h | h | h
                      all_goals first | (cases h; done) | (injection h with _ hv; injection hv))
                  · cases hb
                | cons _ _ => simp [k6CombineExpectedBody] at hb
          | _ => simp [k6CombineExpectedBody] at hb)
        (fun b code hb src' dst' hm _ hreg => by
          cases b with
          | cta c =>
            cases c with | mk rb pids =>
              cases pids with
              | nil => simp [k6CombineExpectedBody] at hb
              | cons pb rest =>
                cases rest with
                | nil =>
                  simp only [k6CombineExpectedBody] at hb; split at hb
                  · rename_i hlt; cases hb; rcases hlt with ⟨hrb, hpb⟩
                    interval_cases rb <;> interval_cases pb <;> (
                      simp only [k6CombineCode, k6Handshake, List.cons_append, List.nil_append,
                        List.mem_cons, List.not_mem_nil, or_false] at hm
                      rcases hm with h | h | h | h | h | h | h | h | h | h
                      all_goals first | (cases h; done) | (injection h with _ hd; subst hd; simp only [dataSrcAddr, dataDstAddr, dataSrc_ne_sig, dataDst_ne_sig] at hreg))
                  · cases hb
                | cons _ _ => simp [k6CombineExpectedBody] at hb
          | _ => simp [k6CombineExpectedBody] at hb)
        run
      rw [hcellEq]
      exact hval2 _ (List.mem_of_getElem? hilast) alast (sigAddr r.val p.val) mlast vlast rfl rfl

/-- **Main K6 BF16 Combine S4 Correctness Theorem:** AST-derived `k6CombineLaunch init w`
(`MODE = 1`) lowered directly against `init` satisfies `ImplementsAll` against
`K6CombineResult ∧ K6DoneSignals` and `Completes` under `K6CombineMeta init ∧ K6FreshSignals init`. -/
theorem k6_combine_implementsAll_completes (w : CellWrites) (init : DistState)
    (hmeta : K6CombineMeta init) (hfresh : K6FreshSignals init) :
    ImplementsAll (k6CombineLaunch init w) init (fun f => K6CombineResult init f.mem ∧ K6DoneSignals f.mem) ∧
    Completes (k6CombineLaunch init w) init := by
  have hsound : SoundLaunch (k6CombineLaunch init w) := by
    rw [k6_combine_launch_eq init hmeta]
    refine protocol_sound k6Symm w _ (k6_dims fun a hs => ?_) (k6_combine_supported _ _)
    cases a with
    | cta c => cases c with | mk r pids => cases pids with | nil => simp [k6CombineExpectedBody] at hs | cons p rs => cases rs with | nil => exact ⟨r, p, rfl⟩ | cons _ _ => simp [k6CombineExpectedBody] at hs
    | _ => simp [k6CombineExpectedBody] at hs
  have hdrf := k6_combine_drf w init hmeta
  let combPref (r pid : Nat) : List Protocol.Instr :=
    match r, pid with
    | 0, 0 =>
      [.copy (sendAddr 0 0) (dataSrcAddr 0 0), .copy (sendAddr 0 1) (dataSrcAddr 0 1),
       .copy (dataSrcAddr 0 0) (dataDstAddr 0 0), .copy (dataSrcAddr 0 1) (dataDstAddr 0 1)]
    | 0, 1 =>
      [.copy (sendAddr 0 2) (dataSrcAddr 0 4), .copy (sendAddr 0 3) (dataSrcAddr 0 5),
       .copy (sendAddr 0 4) (dataSrcAddr 0 6), .copy (sendAddr 0 5) (dataSrcAddr 0 7),
       .copy (dataSrcAddr 0 4) (dataDstAddr 1 0), .copy (dataSrcAddr 0 5) (dataDstAddr 1 1),
       .copy (dataSrcAddr 0 6) (dataDstAddr 1 2), .copy (dataSrcAddr 0 7) (dataDstAddr 1 3)]
    | 1, 0 =>
      [.copy (sendAddr 1 0) (dataSrcAddr 1 0), .copy (sendAddr 1 1) (dataSrcAddr 1 1),
       .copy (dataSrcAddr 1 0) (dataDstAddr 0 2), .copy (dataSrcAddr 1 1) (dataDstAddr 0 3)]
    | _, _ => []
  obtain ⟨cs, f, run, done⟩ := k6_exists_complete_run w init combPref
    (k6CombineExpectedBody (.atomic .sys .release) (.atomic .sys .acquire))
    (fun a => by
      cases a with
      | cta c =>
        cases c with | mk r pids =>
          cases pids with
          | nil => rfl
          | cons p rs =>
            cases rs with
            | nil =>
              by_cases h : r < 2 ∧ p < 2
              · rcases h with ⟨hr, hp⟩; interval_cases r <;> interval_cases p <;> rfl
              · simp only [k6CombineExpectedBody]; rw [if_neg h, if_neg h]
            | cons _ _ => rfl
      | _ => rfl)
    (fun r pid hr hp ins hm => by
      interval_cases r <;> interval_cases pid <;>
        simp only [combPref, List.mem_cons, List.not_mem_nil, or_false] at hm
      all_goals (
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals first
          | exact ⟨k6_acc_send _ _ _, k6_acc_symm _ _ _ _ (by decide)⟩
          | exact ⟨k6_acc_symm _ _ _ _ (by decide), k6_acc_symm _ _ _ _ (by decide)⟩))
    (fun r pid hr hp ins hm c cmp n m d heq => by
      interval_cases r <;> interval_cases pid <;> simp [combPref] at hm <;>
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> cases heq)
    (fun r pid hr hp ins hm => by
      interval_cases r <;> interval_cases pid <;>
        simp only [combPref, List.mem_cons, List.not_mem_nil, or_false] at hm
      all_goals (
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals refine ⟨fun _ _ h => by first | (cases h; done) | (injection h with _ hd; subst hd; exact regName_ne),
          fun _ _ _ h => by cases h⟩))
  rw [← k6_combine_launch_eq init hmeta] at run
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k6_combine_no_fault w init hmeta hfresh r⟩,
          fun _ _ r d => k6_combine_post w init hmeta r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 6. End-to-End Dispatch → Combine Round-Trip Composition & Concrete Witness -/

/-- **End-to-End BF16 Dispatch → Combine Round-Trip Theorem:**
Composing ANY completed AST-derived Dispatch (`MODE = 0`) run (lowered against `dispInit` under
`K6DispatchMeta dispInit`) with ANY completed AST-derived Combine (`MODE = 1`) run (lowered
against `combInit` under `K6CombineMeta combInit`, across host compaction matching Dispatch's
delivered `splits_dst`) restores EVERY original BF16 token row verbatim on both ranks! -/
theorem k6_roundTrip_correct (w : CellWrites)
    (dispInit combInit : DistState)
    (hmetaD : K6DispatchMeta dispInit) (hmetaC : K6CombineMeta combInit) {csD fD csC fC}
    (runD : Run (k6DispatchLaunch dispInit w) ((k6DispatchLaunch dispInit w).initial dispInit) csD fD) (doneD : Complete fD)
    (hcompact : K6CompactedFromDispatch fD.mem combInit)
    (runC : Run (k6CombineLaunch combInit w) ((k6CombineLaunch combInit w).initial combInit) csC fC) (doneC : Complete fC) :
    K6RoundTripRestored dispInit fC.mem := by
  obtain ⟨⟨hD, _⟩, _⟩ := k6_dispatch_post w dispInit hmetaD runD doneD
  obtain ⟨hC, _⟩ := k6_combine_post w combInit hmetaC runC doneC
  intro r row k
  have hDk := hD k
  have hCk := hC k
  have hBk := hcompact k
  fin_cases r <;> fin_cases row
  · simp only [Fin.val_zero, Nat.zero_mul]; rw [hCk.1, hBk.1, hDk.1]
  · simp only [Fin.val_zero, Fin.val_one, Nat.one_mul]; rw [hCk.2.1, hBk.2.2.2, hDk.2.1]
  · simp only [Fin.val_zero, Fin.val_one, Nat.zero_mul]; rw [hCk.2.2.1, hBk.2.1, hDk.2.2.1]
  · simp only [Fin.val_one, Nat.one_mul]; rw [hCk.2.2.2, hBk.2.2.1, hDk.2.2.2]

/-- Concrete 2-rank BF16 Dispatch initial state with 8 distinct token values (`1..8`) and the
populated 1/1/2/0 `send_splits_cumsum` routing metadata (`K6DispatchMeta witnessDispInit`). -/
noncomputable def witnessDispInit : DistState where
  numRanks := 2
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global r =>
      if p.region = bufReg `send_tensor then .of .bf16 ((r * 4 + p.offset + 1 : Nat) : WithBot ℝ)
      else if p.region = bufReg `data_dst then .of .bf16 ((0 : ℝ) : WithBot ℝ)
      else if p.region = bufReg `send_splits_cumsum then k6DispatchMetaState.cell p
      else .of .nat 0
    | _ => .of .nat 0

/-- Concrete non-vacuity witness for the full BF16 Dispatch → Combine Round-Trip on 8 distinct
BF16 token values (`1..8`): initial `data_dst` does not match `send_tensor`, `witnessDispInit`
populates `send_splits_cumsum` (`K6DispatchMeta`), `combInit` populates `send_splits_cumsum` and
`recv_offset` (`K6CombineMeta`), both AST-lowered launches complete race-free with exact
headers/signals, and the composed round-trip restores every original BF16 token row verbatim! -/
theorem k6_concrete_roundTrip_witness :
    ¬ K6RoundTripRestored witnessDispInit witnessDispInit ∧
    K6DispatchMeta witnessDispInit ∧
    ∃ csD fD csC fC,
      Run (k6DispatchLaunch witnessDispInit stdCells) ((k6DispatchLaunch witnessDispInit stdCells).initial witnessDispInit) csD fD ∧
      Complete fD ∧ ¬ DataRace (k6DispatchLaunch witnessDispInit stdCells) fD.history ∧
      K6DispatchResult witnessDispInit fD.mem ∧ K6DoneSignals fD.mem ∧
      ∃ combInit, K6CombineMeta combInit ∧ K6CompactedFromDispatch fD.mem combInit ∧ K6FreshSignals combInit ∧
        Run (k6CombineLaunch combInit stdCells) ((k6CombineLaunch combInit stdCells).initial combInit) csC fC ∧
        Complete fC ∧ ¬ DataRace (k6CombineLaunch combInit stdCells) fC.history ∧
        K6RoundTripRestored witnessDispInit fC.mem ∧ K6DoneSignals fC.mem := by
  have hnotInit : ¬ K6RoundTripRestored witnessDispInit witnessDispInit := by
    intro h; have h0 := h 0 0 0
    simp only [witnessDispInit, sendAddr, dataDstAddr, send_ne_dataDst.symm, ↓reduceIte] at h0
    revert h0; norm_num [MemCell.of]
  have hmetaD : K6DispatchMeta witnessDispInit :=
    ⟨rfl, fun r off => by
      simp only [witnessDispInit, cumsumAddr, send_ne_cumsum.symm, dataDst_ne_cumsum.symm, ↓reduceIte]⟩
  have hfreshD : K6FreshSignals witnessDispInit := by
    intro r p
    simp only [witnessDispInit, sigAddr, send_ne_sig.symm, dataDst_ne_sig.symm, sig_ne_cumsum, ↓reduceIte]
  obtain ⟨⟨_, hpostD⟩, csD, fD, runD, doneD, hnrD⟩ :=
    k6_dispatch_implementsAll_completes stdCells witnessDispInit hmetaD hfreshD
  obtain ⟨hresD, hsigD⟩ := hpostD csD fD runD doneD
  let combInit : DistState := {
    numRanks := 2
    context := (DistState.single default).context
    cell := fun p =>
      match p.space with
      | .global 0 =>
        if p.region = bufReg `send_tensor then
          match p.offset with
          | 0 => fD.mem.cell (dataDstAddr 0 0)
          | 1 => fD.mem.cell (dataDstAddr 0 1)
          | 2 => fD.mem.cell (dataDstAddr 0 4)
          | 3 => fD.mem.cell (dataDstAddr 0 5)
          | 4 => fD.mem.cell (dataDstAddr 0 6)
          | 5 => fD.mem.cell (dataDstAddr 0 7)
          | _ => .of .nat 0
        else if p.region = bufReg `send_splits_cumsum then k6CombineMetaState.cell p
        else if p.region = bufReg `recv_offset then k6CombineMetaState.cell p
        else .of .nat 0
      | .global 1 =>
        if p.region = bufReg `send_tensor then
          match p.offset with
          | 0 => fD.mem.cell (dataDstAddr 1 0)
          | 1 => fD.mem.cell (dataDstAddr 1 1)
          | _ => .of .nat 0
        else if p.region = bufReg `send_splits_cumsum then k6CombineMetaState.cell p
        else if p.region = bufReg `recv_offset then k6CombineMetaState.cell p
        else .of .nat 0
      | _ => .of .nat 0 }
  have hmetaC : K6CombineMeta combInit := by
    refine ⟨rfl, ?_, ?_⟩
    · intro r off; fin_cases r <;> simp only [combInit, cumsumAddr, send_ne_cumsum.symm, ↓reduceIte]
    · intro r off; fin_cases r <;> simp only [combInit, recvOffAddr, send_ne_recvOff.symm, cumsum_ne_recvOff.symm, ↓reduceIte]
  have hcomp : K6CompactedFromDispatch fD.mem combInit := by
    intro k; fin_cases k <;> simp [combInit, sendAddr]
  have hfreshC : K6FreshSignals combInit := by
    intro r p; fin_cases r <;> fin_cases p <;>
      simp only [combInit, sigAddr, send_ne_sig.symm, sig_ne_cumsum, sig_ne_recvOff, ↓reduceIte]
  obtain ⟨⟨_, hpostC⟩, csC, fC, runC, doneC, hnrC⟩ :=
    k6_combine_implementsAll_completes stdCells combInit hmetaC hfreshC
  obtain ⟨_, hsigC⟩ := hpostC csC fC runC doneC
  have hrt := k6_roundTrip_correct stdCells witnessDispInit combInit hmetaD hmetaC runD doneD hcomp runC doneC
  exact ⟨hnotInit, hmetaD, csD, fD, csC, fC, runD, doneD, hnrD, hresD, hsigD,
    combInit, hmetaC, hcomp, hfreshC, runC, doneC, hnrC, hrt, hsigC⟩

/-! ## 7. AST Negative Controls Directly on `K6AllToAll.program` (One Kind of Change, Every Site) -/

/-- Mutated K6 Dispatch AST with every `scope="sys"` downgraded to `scope="gpu"`. -/
def k6DispatchSpecGpu : Program := Program.mutateKwString `scope "sys" "gpu" k6DispatchSpec

/-- Mutated K6 Dispatch AST with every `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k6DispatchSpecVolatile : Program := Program.mutateKwString `semantics "acquire" "volatile" k6DispatchSpec

private theorem k6DispatchSpecGpu_valid :
    k6DispatchSpecGpu.accepted = Bool.true ∧ k6DispatchSpecGpu.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k6DispatchSpecVolatile_valid :
    k6DispatchSpecVolatile.accepted = Bool.true ∧ k6DispatchSpecVolatile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

set_option maxHeartbeats 800000 in
private theorem k6_gpu_body_eq (init : DistState) (hmeta : K6DispatchMeta init) :
    astBody k6DispatchSpecGpu 2 k6Symm init k6Actors =
      k6DispatchExpectedBody (.atomic .gpu .release) (.atomic .gpu .acquire) := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k6Actors, k6DispatchExpectedBody]
          by_cases h : r < 2 ∧ pid < 2
          · rw [if_pos h, if_pos h]; dsimp only; rcases h with ⟨hr, hp⟩
            have hl : lowerProgramAgent k6DispatchSpecGpu r 2 [pid] [0, 0, 0] k6Symm
                (k6Cta r pid) init =
                .ok (k6DispatchCode (.atomic .gpu .release) (.atomic .gpu .acquire) r pid) := by
              rw [← k6DispatchSymCode_map _ _ ⟨r, hr⟩ ⟨pid, hp⟩]
              exact lowerProgramAgent_eq_of_checkSym k6DispatchSpecGpu_valid.1 k6DispatchSpecGpu_valid.2
                hmeta.1 (symmSound_of_symmOfNames k6SymmNames) (k6DispatchMeta_sound_of hmeta ⟨r, hr⟩)
                (by interval_cases r <;> interval_cases pid <;>
                  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
                (by interval_cases r <;> interval_cases pid <;> simp only [Fin.val_mk] <;> decide +kernel)
            simp only [k6Cta] at hl; rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | _ => rfl

set_option maxHeartbeats 800000 in
private theorem k6_volatile_body_eq (init : DistState) (hmeta : K6DispatchMeta init) :
    astBody k6DispatchSpecVolatile 2 k6Symm init k6Actors =
      k6DispatchExpectedBody (.atomic .sys .release) .plain := by
  funext a
  cases a with
  | cta c =>
    cases c with | mk r pids =>
      cases pids with
      | nil => rfl
      | cons pid rest =>
        cases rest with
        | nil =>
          simp only [astBody, k6Actors, k6DispatchExpectedBody]
          by_cases h : r < 2 ∧ pid < 2
          · rw [if_pos h, if_pos h]; dsimp only; rcases h with ⟨hr, hp⟩
            have hl : lowerProgramAgent k6DispatchSpecVolatile r 2 [pid] [0, 0, 0] k6Symm
                (k6Cta r pid) init =
                .ok (k6DispatchCode (.atomic .sys .release) .plain r pid) := by
              rw [← k6DispatchSymCode_map _ _ ⟨r, hr⟩ ⟨pid, hp⟩]
              exact lowerProgramAgent_eq_of_checkSym k6DispatchSpecVolatile_valid.1 k6DispatchSpecVolatile_valid.2
                hmeta.1 (symmSound_of_symmOfNames k6SymmNames) (k6DispatchMeta_sound_of hmeta ⟨r, hr⟩)
                (by interval_cases r <;> interval_cases pid <;>
                  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩)
                (by interval_cases r <;> interval_cases pid <;> simp only [Fin.val_mk] <;> decide +kernel)
            simp only [k6Cta] at hl; rw [hl]; rfl
          · rw [if_neg h, if_neg h]
        | cons _ _ => rfl
  | _ => rfl

/-- Shared cross-rank signal-race witness for K6 negative controls:
CTA `(0, 1)` finishes its dispatch prefix and releases `signal[1, 0] = 2` with mode `sm`,
then CTA `(1, 0)` finishes its dispatch prefix, releases `signal[0, 1] = 2`, and waits on
`signal[1, 0] == 2` with mode `wm`. Whenever `(sm, wm)` fails `Mode.AtomicFor` and `Mode.Pairs`
across ranks 0 and 1, this yields an S4 `DataRace` on `sigAddr 1 0`! -/
private theorem k6_neg_signal_race (sm wm : Dist.Mode) (w : CellWrites) (init : DistState)
    (hnatom : ¬ Mode.AtomicFor (k6Cta 0 1) (k6Cta 1 0) sm wm)
    (hnpairs : ¬ Mode.Pairs .global (sigAddr 1 0) (k6Cta 0 1) (k6Cta 1 0) sm wm) :
    ¬ DRF (Protocol.launch (mkEnv k6Symm w) (k6DispatchExpectedBody sm wm)) init := by
  intro hdrf
  let env := mkEnv k6Symm w
  let body := k6DispatchExpectedBody sm wm
  let s0 := (Protocol.launch env body).initial init
  let a01 := k6Cta 0 1
  let a10 := k6Cta 1 0
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  -- Run CTA (0, 1)'s non-wait prefix + signal release `sigAddr 1 0`
  let pref01 : List Protocol.Instr :=
    [.emit (.access .store (splitsSrcAddr 0 2) .plain) (.store (.of .int 1)),
     .emit (.access .store (splitsSrcAddr 0 3) .plain) (.store (.of .int 1)),
     .copy (sendAddr 0 2) (dataSrcAddr 0 2), .copy (sendAddr 0 3) (dataSrcAddr 0 3),
     .copy (dataSrcAddr 0 2) (dataDstAddr 1 0), .copy (dataSrcAddr 0 3) (dataDstAddr 1 1),
     .copy (splitsSrcAddr 0 2) (splitsDstAddr 1 0), .copy (splitsSrcAddr 0 3) (splitsDstAddr 1 1)]
  let pref10 : List Protocol.Instr :=
    [.emit (.access .store (splitsSrcAddr 1 0) .plain) (.store (.of .int 2)),
     .emit (.access .store (splitsSrcAddr 1 1) .plain) (.store (.of .int 0)),
     .copy (sendAddr 1 0) (dataSrcAddr 1 0), .copy (sendAddr 1 1) (dataSrcAddr 1 1),
     .copy (sendAddr 1 2) (dataSrcAddr 1 2), .copy (sendAddr 1 3) (dataSrcAddr 1 3),
     .copy (dataSrcAddr 1 0) (dataDstAddr 0 4), .copy (dataSrcAddr 1 1) (dataDstAddr 0 5),
     .copy (dataSrcAddr 1 2) (dataDstAddr 0 6), .copy (dataSrcAddr 1 3) (dataDstAddr 0 7),
     .copy (splitsSrcAddr 1 0) (splitsDstAddr 0 2), .copy (splitsSrcAddr 1 1) (splitsDstAddr 0 3)]
  have hpc01 : s0.pc a01 = some (.ready (pref01 ++ k6Handshake sm wm 0 1)) := by
    simp [s0, Launch.initial, Protocol.launch, body, k6DispatchExpectedBody, a01, k6Cta, k6DispatchCode, pref01]
  obtain ⟨_, s1, ext1, r1, h1, hext1, p1, cl1, pc1, ms1⟩ :=
    run_nonwait_prefix (w := w) (body := body) pref01 _ hpc01 hp0 hcl0
      (fun ins hm => by
        simp only [pref01, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals first | exact k6_acc_symm _ _ _ _ (by decide) | exact ⟨k6_acc_send _ _ _, k6_acc_symm _ _ _ _ (by decide)⟩ | exact ⟨k6_acc_symm _ _ _ _ (by decide), k6_acc_symm _ _ _ _ (by decide)⟩)
      (fun ins hm _ _ _ _ _ heq => by simp [pref01] at hm; rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> cases heq)
      (fun ins hm => by
        simp only [pref01, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals refine ⟨fun _ _ h => by first | (cases h; done) | (injection h with _ hd; subst hd; exact regName_ne),
          fun _ _ _ h => by first | (cases h; done) | (injection h with he _; injection he with _ hp _; subst hp; exact regName_ne)⟩)
  obtain ⟨_, s2, r2, m2, h2, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]; rfl) p1 cl1 (k6_acc_symm _ _ _ _ (by decide))
  have hne10 : a10 ≠ a01 := by decide
  have hpc10 : s2.pc a10 = some (.ready (pref10 ++ k6Handshake sm wm 1 0)) := by
    rw [pc2, Function.update_of_ne hne10, pc1, Function.update_of_ne hne10]
    simp [s0, Launch.initial, Protocol.launch, body, k6DispatchExpectedBody, a10, k6Cta, k6DispatchCode, pref10]
  obtain ⟨_, s3, ext3, r3, h3, hext3, p3, cl3, pc3, ms3⟩ :=
    run_nonwait_prefix (w := w) (body := body) pref10 _ hpc10 p2 cl2
      (fun ins hm => by
        simp only [pref10, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals first | exact k6_acc_symm _ _ _ _ (by decide) | exact ⟨k6_acc_send _ _ _, k6_acc_symm _ _ _ _ (by decide)⟩ | exact ⟨k6_acc_symm _ _ _ _ (by decide), k6_acc_symm _ _ _ _ (by decide)⟩)
      (fun ins hm _ _ _ _ _ heq => by simp [pref10] at hm; rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> cases heq)
      (fun ins hm => by
        simp only [pref10, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        all_goals refine ⟨fun _ _ h => by first | (cases h; done) | (injection h with _ hd; subst hd; exact regName_ne),
          fun _ _ _ h => by first | (cases h; done) | (injection h with he _; injection he with _ hp _; subst hp; exact regName_ne)⟩)
  obtain ⟨_, s4, r4, m4, h4, p4, cl4, pc4⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc3, Function.update_self]; rfl) p3 cl3 (k6_acc_symm _ _ _ _ (by decide))
  obtain ⟨_, s5, r5, _, h5, _, _, _⟩ :=
    run_emit_wait (env := env) (body := body) (by rw [pc4, Function.update_self]; rfl) p4 cl4 (k6_acc_symm _ _ _ _ (by decide))
      (by
        have hcell : s4.mem.cell (sigAddr 1 0) = .of .nat 2 := by
          rw [m4]; dsimp only [env, mkEnv]
          have h1' := w.read_other s3.mem (sigAddr 0 1) (sigAddr 1 0) (.of .nat 2) (sigAddr_ne_of_ne (by decide))
          change (w.put s3.mem (sigAddr 0 1) (.of .nat 2)).cell (sigAddr 1 0) = _
          rw [h1', ms3 (sigAddr 1 0) rfl, m2]; dsimp only [env, mkEnv]
          exact w.read_same s1.mem (sigAddr 1 0) (.of .nat 2)
        change (s4.mem.cell (sigAddr 1 0)).readAs .nat = some 2
        rw [hcell]; rfl)
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 r5)))
  have h0_nil : s0.history = [] := rfl
  have hs1_eq : s1.history = ext1 := by rw [h1, h0_nil, List.nil_append]
  let iRel := ext1.length + 1
  let jWait := ext1.length + 2 + ext3.length + 2 + 1
  have hhist5 : s5.history =
      (ext1 ++ [Occurrence.segment a01 ∅ ∅, Occurrence.issued a01 ⟨a01, .access .store (sigAddr 1 0) sm, .store (.of .nat 2)⟩]) ++
      (ext3 ++ [Occurrence.segment a10 ∅ ∅, Occurrence.issued a10 ⟨a10, .access .store (sigAddr 0 1) sm, .store (.of .nat 2)⟩,
                Occurrence.segment a10 ∅ ∅, Occurrence.issued a10 ⟨a10, .wait (.word (sigAddr 1 0)) .eq 2 wm, .noValue⟩]) := by
    rw [h5, h4, h3, h2, hs1_eq]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
    rfl
  have hiRel : s5.history[iRel]? = some (.issued a01 ⟨a01, .access .store (sigAddr 1 0) sm, .store (.of .nat 2)⟩) := by
    rw [hhist5, List.getElem?_append_left (by simp [iRel]), List.getElem?_append_right (by omega)]
    have : iRel - ext1.length = 1 := by omega
    rw [this]; rfl
  have hjWait : s5.history[jWait]? = some (.issued a10 ⟨a10, .wait (.word (sigAddr 1 0)) .eq 2 wm, .noValue⟩) := by
    rw [hhist5, List.getElem?_append_right (by simp [jWait]; omega)]
    have hsub1 : jWait - (ext1 ++ [Occurrence.segment a01 ∅ ∅, Occurrence.issued a01 ⟨a01, .access .store (sigAddr 1 0) sm, .store (.of .nat 2)⟩]).length =
        ext3.length + 3 := by simp [jWait]; omega
    rw [hsub1, List.getElem?_append_right (by omega)]
    have : ext3.length + 3 - ext3.length = 3 := by omega
    rw [this]; rfl
  apply hdrf _ _ hrun
  refine ⟨iRel, jWait,
    .issued a01 ⟨a01, .access .store (sigAddr 1 0) sm, .store (.of .nat 2)⟩,
    .issued a10 ⟨a10, .wait (.word (sigAddr 1 0)) .eq 2 wm, .noValue⟩,
    sigAddr 1 0, .store, .load, sm, wm, by omega, hiRel, hjWait,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hnatom, ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s5.history, SupportedOcc x := protocol_history_supported (k6_dispatch_supported sm wm) hrun
  let cut := ext1.length + 2
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i < cut)
    (fun i j x y _ hx hy hprog hi => by
      by_contra hge
      have hjge : cut ≤ j := by omega
      rw [hhist5] at hx hy
      rw [List.getElem?_append_left (by simpa [cut] using hi)] at hx
      rw [List.getElem?_append_right (by simpa [cut] using hjge)] at hy
      have hxA : x.program? = some a01 := by
        rcases List.mem_append.mp (List.mem_of_getElem? hx) with h1' | h2'
        · exact (hext1 x h1').1
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at h2'
          rcases h2' with rfl | rfl <;> rfl
      have hyA : y.program? = some a10 := by
        rcases List.mem_append.mp (List.mem_of_getElem? hy) with h1' | h2'
        · exact (hext3 y h1').1
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at h2'
          rcases h2' with rfl | rfl | rfl | rfl <;> rfl
      rw [hxA, hyA] at hprog
      injection hprog with hEq
      exact hne10 hEq.symm)
    (fun i j a1 a2 q m1 m2 v1 n2 _ hi hj hpairs hilt => by
      by_contra hge
      have hjge : cut ≤ j := by omega
      rw [hhist5] at hi hj
      rw [List.getElem?_append_left (by simpa [cut] using hilt)] at hi
      rw [List.getElem?_append_right (by simpa [cut] using hjge)] at hj
      have hjWaitEq : a2 = a10 ∧ q = sigAddr 1 0 ∧ m2 = wm := by
        rcases List.mem_append.mp (List.mem_of_getElem? hj) with h1' | h2'
        · have hp := (hext3 _ h1').1
          simp [Occurrence.program?] at hp; subst hp
          exact False.elim ((hext3 _ h1').2.2 q n2 m2 rfl)
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at h2'
          rcases h2' with h | h | h | h
          · cases h
          · cases h
          · cases h
          · injection h with ha2 hev; subst ha2; injection hev with _ hw _
            injection hw with hq _ _ hm2; injection hq with hq'; exact ⟨rfl, hq', hm2⟩
      obtain ⟨rfl, rfl, rfl⟩ := hjWaitEq
      have hiStEq : a1 = a01 ∧ m1 = sm := by
        rcases List.mem_append.mp (List.mem_of_getElem? hi) with h1' | h2'
        · have hp := (hext1 _ h1').1
          simp [Occurrence.program?] at hp; subst hp
          exact False.elim ((hext1 _ h1').2.1 (sigAddr 1 0) m1 v1 rfl rfl)
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at h2'
          rcases h2' with h | h
          · cases h
          · injection h with ha1 hev; subst ha1; injection hev with _ hst _
            injection hst with _ _ hm1; exact ⟨rfl, hm1⟩
      obtain ⟨rfl, rfl⟩ := hiStEq
      exact hnpairs hpairs)
    iRel jWait hhb (by omega)
  omega

/-- **Negative Control 1 (every `scope="sys"` → `scope="gpu"` directly in `K6AllToAll.program`):**
Mutating every `"sys"` scope keyword to `"gpu"` in the elaborated K6 Dispatch AST yields an S4
`DataRace` on `signal[1, 0]` (`¬ DRF`) for any `init` satisfying `K6DispatchMeta init`. -/
theorem k6_neg_scope_gpu (w : CellWrites) (init : DistState) (hmeta : K6DispatchMeta init) :
    ¬ DRF (k6DispatchLaunchOf k6DispatchSpecGpu init w) init := by
  unfold k6DispatchLaunchOf astLaunch
  rw [k6_gpu_body_eq init hmeta]
  exact k6_neg_signal_race (.atomic .gpu .release) (.atomic .gpu .acquire) w init
    (by simp [Mode.AtomicFor, Scope.covers, k6Cta, Agent.rankOf])
    (by simp [Mode.Pairs, Scope.covers, k6Cta, Agent.rankOf])

/-- **Negative Control 2 (every `semantics="acquire"` → `semantics="volatile"` in `K6AllToAll.program`):**
Mutating every `"acquire"` wait keyword to `"volatile"` in the elaborated K6 Dispatch AST lowers
`T.wait_eq` to a W1 `.plain` poll, yielding an S4 `DataRace` on `signal[1, 0]` (`¬ DRF`) for any
`init` satisfying `K6DispatchMeta init`. -/
theorem k6_neg_volatile_wait (w : CellWrites) (init : DistState) (hmeta : K6DispatchMeta init) :
    ¬ DRF (k6DispatchLaunchOf k6DispatchSpecVolatile init w) init := by
  unfold k6DispatchLaunchOf astLaunch
  rw [k6_volatile_body_eq init hmeta]
  exact k6_neg_signal_race (.atomic .sys .release) .plain w init
    (by simp [Mode.AtomicFor]) (by simp [Mode.Pairs])

#axiomsClean k6Spec_valid
#axiomsClean k6_barriers_lower
#axiomsClean k6_dispatch_body_eq
#axiomsClean k6_combine_body_eq
#axiomsClean k6_dispatch_drf
#axiomsClean k6_dispatch_no_fault
#axiomsClean k6_dispatch_post
#axiomsClean k6_dispatch_implementsAll_completes
#axiomsClean k6_combine_drf
#axiomsClean k6_combine_no_fault
#axiomsClean k6_combine_post
#axiomsClean k6_combine_implementsAll_completes
#axiomsClean k6_roundTrip_correct
#axiomsClean k6_concrete_roundTrip_witness
#axiomsClean k6_neg_scope_gpu
#axiomsClean k6_neg_volatile_wait

/--
info: Trust assumptions used by k6_dispatch_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k6_dispatch_implementsAll_completes
/--
info: Trust assumptions used by k6_combine_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k6_combine_implementsAll_completes
/--
info: Trust assumptions used by k6_roundTrip_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k6_roundTrip_correct
/--
info: Trust assumptions used by k6_neg_scope_gpu:
  none
-/
#guard_msgs in #print_trust_assumptions k6_neg_scope_gpu

end VeriTile.Bench.TileScaleTutorials.T04.Correct
