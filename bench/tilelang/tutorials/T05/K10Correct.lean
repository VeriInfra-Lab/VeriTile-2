import bench.tilelang.tutorials.Common
import bench.tilelang.tutorials.T05.References.K10RingReduce
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! # TileScale Tutorial 05 (K10) — Intra-Node Ring Reduce S4 Proof (#2587 Part 3A)

Proves:
1. Symbolic arbitrary-`num_splits ≥ 1` cyclic ring shard bijection (`k10_ringShard_bijective`) and
   exact integer ring-accumulation equality (`k10_ringAccum_eq_sum`).
2. AST-derived S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) and completion
   (`Completes`) on the elaborated `tilescale { ... }` quotation `References.K10RingReduce.program`
   (a project-authored port targeting TileScale `71e71457`; the pinned upstream TileScale tree has
   no Tutorial 05 ring-reduce tutorial), lowered through the bench-local AST lowerer in
   `Common.lean` reusing `#2595`/`#2655`'s argument, expression, and row lowerers (not
   `Scale.Cursor.program`).

## Scope disclosure
- **Project-authored port & bench-local AST lowering:** `References.K10RingReduce.program` mirrors
  repaired Triton-distributed T05 `kernel_ring_reduce` (`05-intra-node-reduce-scatter-fixed.py`).
  Lowered via `Common.lean` (`T.serial` loop fuel 64; indexed buffer stores update `Expr.Frame.memory`
  for subsequent accumulation reads within the same actor).
- **Reduced geometry & `dtype` specialization:** 3-rank cyclic ring (`NUM_SPLITS = 3`,
  `M_PER_RANK = 2`, `N = 2`, `BLOCK_M = 1`, `BLOCK_N = 2`, `THREADS = 2`, `BEGIN_OFFSET = 0`,
  `reach := .global`); 3 ranks × 2 CTAs × 2 threads = 12 thread actors `.thread ⟨r, [pid]⟩ 0 tx`,
  each lowered directly from `K10RingReduce.program` against `init` satisfying `K10Pre init`.
  The factory parameter `dtype` is specialized to `"int32"` so `Expr.eval` evaluates exact integer
  ring sums directly on the quoted AST (no floating-point/BF16 rounding claim).
- **Pre-gathered buffer precondition:** K10 is the purely local consumer stage running after the
  intra-node scatter and K11 barrier; `K10Pre init` supplies the pre-gathered `c_buf` cells.
- **Three single-change AST negative controls directly on `K10RingReduce.program`:**
  1. `k10_neg_dropped_iter`: mutating `T.serial(1, 3)` → `T.serial(1, 2)` directly in `k10Spec`
     omits shard `begin_idx` and completes with wrong output (`¬ ImplementsAll`).
  2. `k10_neg_wrong_ring_index`: mutating `(i + begin_idx + 1) % 3` → `(i + begin_idx) % 3`
     directly in `k10Spec` double-counts `(begin_idx + 1) % 3` and completes with wrong output
     (`¬ ImplementsAll`).
  3. `k10_neg_tile_collision_race`: mutating `tile_m = pid // 1` → `tile_m = 0` directly in
     `k10Spec` causes CTAs 0 and 1 on rank 0 to collide on `out_buf[0, 0]` with plain stores,
     yielding a reachable S4 `DataRace` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T05.K10Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Bench.TileScaleTutorials.Common
open VeriTile.Bench.TileScaleTutorials.T05.References
open scoped BigOperators

/-! ## 1. Symbolic Arbitrary-`num_splits` Cyclic Ring Bijection & Exact Integer Sum -/

/-- Cyclic shard index at step `s` starting from `(begin_idx + 1) % num_splits`. -/
def k10RingShard (num_splits begin_idx s : Nat) : Nat :=
  (begin_idx + 1 + s) % num_splits

/-- Cyclic shard map on `Fin num_splits`. -/
def k10RingShardFin (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Fin num_splits → Fin num_splits :=
  fun s => ⟨k10RingShard num_splits begin_idx s.val, Nat.mod_lt _ hS⟩

/-- Explicit inverse of `k10RingShardFin`. -/
def k10RingShardInv (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Fin num_splits → Fin num_splits :=
  fun r => ⟨(r.val + num_splits - (begin_idx + 1) % num_splits) % num_splits, Nat.mod_lt _ hS⟩

private theorem k10RingShard_left_inv {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (s : Fin num_splits) :
    k10RingShardInv num_splits hS begin_idx (k10RingShardFin num_splits hS begin_idx s) = s := by
  apply Fin.ext
  dsimp [k10RingShardInv, k10RingShardFin, k10RingShard]
  set b := (begin_idx + 1) % num_splits
  have hb : b < num_splits := Nat.mod_lt _ hS
  have hmod : (begin_idx + 1 + s.val) % num_splits = (b + s.val) % num_splits := by
    rw [Nat.add_mod]
    conv_rhs => rw [Nat.add_mod, Nat.mod_eq_of_lt hb]
  rw [hmod]
  by_cases hlt : b + s.val < num_splits
  · rw [Nat.mod_eq_of_lt hlt]
    have hsub : b + s.val + num_splits - b = num_splits + s.val := by omega
    rw [hsub, Nat.add_mod_left, Nat.mod_eq_of_lt s.isLt]
  · have hlt2 : b + s.val - num_splits < num_splits := by omega
    have heq : (b + s.val) % num_splits = b + s.val - num_splits := by
      have : b + s.val = num_splits + (b + s.val - num_splits) := by omega
      conv_lhs => rw [this]
      rw [Nat.add_mod_left, Nat.mod_eq_of_lt hlt2]
    rw [heq]
    have hsub : b + s.val - num_splits + num_splits - b = s.val := by omega
    rw [hsub, Nat.mod_eq_of_lt s.isLt]

private theorem k10RingShard_right_inv {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (r : Fin num_splits) :
    k10RingShardFin num_splits hS begin_idx (k10RingShardInv num_splits hS begin_idx r) = r := by
  apply Fin.ext
  dsimp [k10RingShardInv, k10RingShardFin, k10RingShard]
  set b := (begin_idx + 1) % num_splits
  have hb : b < num_splits := Nat.mod_lt _ hS
  have hmod : (begin_idx + 1 + (r.val + num_splits - b) % num_splits) % num_splits =
      (b + (r.val + num_splits - b)) % num_splits := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    conv_rhs => rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [hmod]
  have hadd : b + (r.val + num_splits - b) = num_splits + r.val := by omega
  rw [hadd, Nat.add_mod_left, Nat.mod_eq_of_lt r.isLt]

/-- Equivalence `Fin num_splits ≃ Fin num_splits` realizing K10's cyclic shard order. -/
def k10RingShardEquiv (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Fin num_splits ≃ Fin num_splits where
  toFun := k10RingShardFin num_splits hS begin_idx
  invFun := k10RingShardInv num_splits hS begin_idx
  left_inv := k10RingShard_left_inv hS begin_idx
  right_inv := k10RingShard_right_inv hS begin_idx

/-- For arbitrary `num_splits ≥ 1` and `begin_idx`, K10's cyclic shard schedule is a bijection
visiting every shard `0 .. num_splits - 1` exactly once. -/
theorem k10_ringShard_bijective (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Function.Bijective (k10RingShardFin num_splits hS begin_idx) :=
  (k10RingShardEquiv num_splits hS begin_idx).bijective

/-- Exact K10 integer accumulator matching `k10_ring_reduce.py`: initializes at
`cur_rank = (begin_idx + 1) % num_splits`, then adds `i = 1 .. num_splits - 1` at
`cur_rank = (i + begin_idx + 1) % num_splits`. -/
def k10RingAccum (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat)
    (val : Fin num_splits → Int) : Int :=
  (List.range (num_splits - 1)).foldl
    (fun acc k => acc + val ⟨((k + 1) + begin_idx + 1) % num_splits, Nat.mod_lt _ hS⟩)
    (val ⟨(begin_idx + 1) % num_splits, Nat.mod_lt _ hS⟩)

private theorem foldl_add_int (l : List Nat) (f : Nat → Int) (init : Int) :
    l.foldl (fun acc i => acc + f i) init = init + (l.map f).sum := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
    omega

private theorem finRange_map_cons {n : Nat} (hn : 0 < n) {α : Type} (f : Fin n → α) :
    (List.finRange n).map f =
      f ⟨0, hn⟩ :: (List.range (n - 1)).map (fun i =>
        if hi : i + 1 < n then f ⟨i + 1, hi⟩ else f ⟨0, hn⟩) := by
  apply List.ext_getElem
  · simp; omega
  · intro k hk1 _
    cases k with
    | zero => simp
    | succ m =>
      have hm : m < n - 1 := by simp at hk1; omega
      have hm1 : m + 1 < n := by omega
      simp [hm1]

/-- For arbitrary `num_splits ≥ 1`, `begin_idx`, and per-shard integer values `val`, K10's cyclic
ring fold equals the order-independent sum `∑ r : Fin num_splits, val r`. -/
theorem k10_ringAccum_eq_sum (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat)
    (val : Fin num_splits → Int) :
    k10RingAccum num_splits hS begin_idx val = ∑ r : Fin num_splits, val r := by
  unfold k10RingAccum
  rw [foldl_add_int]
  set f : Fin num_splits → Int := fun s => val (k10RingShardFin num_splits hS begin_idx s)
  have hhead : val ⟨(begin_idx + 1) % num_splits, Nat.mod_lt _ hS⟩ = f ⟨0, hS⟩ := by
    simp [f, k10RingShardFin, k10RingShard]
  have htail :
      (List.range (num_splits - 1)).map
        (fun k => val ⟨((k + 1) + begin_idx + 1) % num_splits, Nat.mod_lt _ hS⟩) =
      (List.range (num_splits - 1)).map
        (fun k => if hk : k + 1 < num_splits then f ⟨k + 1, hk⟩ else f ⟨0, hS⟩) := by
    apply List.map_congr_left
    intro k hk
    have hkLt : k < num_splits - 1 := List.mem_range.mp hk
    have hk1 : k + 1 < num_splits := by omega
    rw [dif_pos hk1]
    simp only [f, k10RingShardFin, k10RingShard]
    congr 1; apply Fin.ext; dsimp only; congr 1; omega
  rw [hhead, htail, ← List.sum_cons, ← finRange_map_cons hS f]
  have hperm : ((List.finRange num_splits).map (k10RingShardFin num_splits hS begin_idx)).Perm
      (List.finRange num_splits) := by
    have hnd : ((List.finRange num_splits).map (k10RingShardFin num_splits hS begin_idx)).Nodup :=
      (List.nodup_finRange num_splits).map (k10_ringShard_bijective num_splits hS begin_idx).1
    rw [List.perm_ext_iff_of_nodup hnd (List.nodup_finRange num_splits)]
    intro r
    constructor
    · intro _; exact List.mem_finRange r
    · intro _
      obtain ⟨s, hs⟩ := (k10_ringShard_bijective num_splits hS begin_idx).2 r
      exact List.mem_map.mpr ⟨s, List.mem_finRange s, hs⟩
  have hmap : (List.finRange num_splits).map f =
      ((List.finRange num_splits).map (k10RingShardFin num_splits hS begin_idx)).map val := by
    simp [f, List.map_map, Function.comp]
  rw [hmap, (hperm.map val).sum_eq, ← Fin.sum_univ_def]

/-! ## 2. AST Specialization, Pre-Gathered Fixture, Actors, and Source-to-Launch Bridge -/

def cAddr (r off : Nat) : Addr := ⟨.global r, bufReg `c_buf, off⟩
def outAddr (r off : Nat) : Addr := ⟨.global r, bufReg `out_buf, off⟩

def k10SymmNames : List Name := []
def k10Symm : RegionName → Bool := symmOfNames k10SymmNames

private theorem c_ne_out : bufReg `c_buf ≠ bufReg `out_buf := regName_ne

private theorem outAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    outAddr r1 o1 = outAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

def k10Spec? : Except String Program :=
  K10RingReduce.program.bind
    [(`M_PER_RANK, .integer 2), (`N, .integer 2), (`NUM_SPLITS, .integer 3),
     (`BLOCK_M, .integer 1), (`BLOCK_N, .integer 2), (`THREADS, .integer 2),
     (`BEGIN_OFFSET, .integer 0), (`dtype, .string "int32")]

def k10Spec : Program := k10Spec?.toOption.getD K10RingReduce.program

theorem k10Spec_valid :
    k10Spec? = .ok k10Spec ∧
    k10Spec.accepted = Bool.true ∧
    k10Spec.noncoherentLoadsAccepted = Bool.true :=
  ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- Distinct per-rank, per-shard, per-coordinate pre-gathered `c_buf` values (36 distinct
positive integers across 3 ranks × 3 shards × 2 rows × 2 cols). -/
def k10CellVal (r shard row col : Nat) : Int :=
  Int.ofNat (100 * (r + 1) + 10 * (shard + 1) + 3 * row + col + 1)

def k10MetaRead (r : Nat) : Name → Nat → Option Int
  | `c_buf, off =>
    if off < 12 then
      let shard := off / 4
      let rem := off % 4
      some (k10CellVal r shard (rem / 2) (rem % 2))
    else none
  | _, _ => none

/-- Concrete pre-gathered initial state (`out_buf` zeroed, `c_buf` populated with `k10CellVal`). -/
def k10InitState : DistState where
  numRanks := 3
  context := (emptyState 3).context
  cell p :=
    match p.space with
    | .global r =>
      if r < 3 ∧ p.region = bufReg `c_buf ∧ p.offset < 12 then
        let shard := p.offset / 4
        let rem := p.offset % 4
        .of .int (k10CellVal r shard (rem / 2) (rem % 2))
      else .of .int 0
    | _ => .of .int 0

/-- Pre-gathered buffer precondition for the reduced 3-rank K10 instance. -/
def K10Pre (init : DistState) : Prop :=
  init.numRanks = 3 ∧
  ∀ r : Fin 3, ∀ off : Fin 12,
    init.cell (cAddr r.val off.val) =
      .of .int (k10CellVal r.val (off.val / 4) ((off.val % 4) / 2) ((off.val % 4) % 2))

private theorem k10Meta_sound_of {init : DistState} (hpre : K10Pre init) (r : Fin 3) :
    MetaSound r.val init [`c_buf] (k10MetaRead r.val) := by
  constructor
  · intro buf off i h
    unfold k10MetaRead at h
    split at h
    · exact List.mem_cons_self ..
    · cases h
  · intro buf off i h
    unfold k10MetaRead at h
    split at h
    · by_cases hlt : off < 12
      · simp only [hlt, ↓reduceIte, Option.some.injEq] at h
        subst h
        have hcell := hpre.2 r ⟨off, hlt⟩
        change (init.cell (cAddr r.val off)).readAs .int = _
        rw [hcell]; rfl
      · simp [hlt] at h
    · cases h

def k10Actor (r pid tx : Nat) : Agent := .thread ⟨r, [pid]⟩ 0 tx

/-- Active thread coordinate map for K10: 3 ranks × 2 CTAs (`pid < 2`) × 2 threads (`tx < 2`). -/
def k10Actors : Agent → Option (Nat × List Nat × List Nat)
  | .thread ⟨r, [pid]⟩ 0 tx => if r < 3 ∧ pid < 2 ∧ tx < 2 then some (r, [pid], [tx, 0, 0]) else none
  | _ => none

def k10LaunchOf (p : Program) (init : DistState) (w : CellWrites) : Launch (List Protocol.Instr) :=
  astLaunch p 3 k10Symm init k10Actors w

abbrev k10Launch (init : DistState) (w : CellWrites) : Launch (List Protocol.Instr) :=
  k10LaunchOf k10Spec init w

/-- Expected cyclic partial sums for actor `(r, pid, tx)` starting at `(r + 1) % 3`. -/
def k10Val0 (r pid tx : Nat) : Int :=
  k10CellVal r ((r + 1) % 3) pid tx

def k10Val1 (r pid tx : Nat) : Int :=
  k10Val0 r pid tx + k10CellVal r ((r + 2) % 3) pid tx

def k10Val2 (r pid tx : Nat) : Int :=
  k10Val1 r pid tx + k10CellVal r r pid tx

def k10SymCode (r pid tx : Nat) : List SymInstr :=
  [.store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10Val0 r pid tx)),
   .store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10Val1 r pid tx)),
   .store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10Val2 r pid tx))]

def k10Code (r pid tx : Nat) : List Protocol.Instr :=
  [.emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int (k10Val0 r pid tx))),
   .emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int (k10Val1 r pid tx))),
   .emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int (k10Val2 r pid tx)))]

private theorem k10SymCode_map (r pid tx : Nat) :
    (k10SymCode r pid tx).map SymInstr.toInstr = k10Code r pid tx := rfl

def k10ExpectedBody : Agent → Option (List Protocol.Instr)
  | .thread ⟨r, [pid]⟩ 0 tx => if r < 3 ∧ pid < 2 ∧ tx < 2 then some (k10Code r pid tx) else none
  | _ => none

private theorem k10_lower_table {init : DistState} (hpre : K10Pre init) :
    ∀ r : Fin 3, ∀ pid tx : Fin 2,
      lowerProgramAgent k10Spec r.val 3 [pid.val] [tx.val, 0, 0] k10Symm (k10Actor r.val pid.val tx.val) init =
        .ok (k10Code r.val pid.val tx.val) := by
  intro r pid tx
  rw [← k10SymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k10Spec_valid.2.1 k10Spec_valid.2.2
    hpre.1 (symmSound_of_symmOfNames k10SymmNames) (k10Meta_sound_of hpre r)
    (by fin_cases r <;> fin_cases pid <;> fin_cases tx <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> fin_cases tx <;> decide +kernel)

/-- Exact AST-to-Launch correspondence for K10: `astBody` lowered directly from
`K10RingReduce.program` against any `K10Pre init` equals `k10ExpectedBody`. -/
theorem k10_body_eq {init : DistState} (hpre : K10Pre init) :
    astBody k10Spec 3 k10Symm init k10Actors = k10ExpectedBody := by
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
            simp only [astBody, k10Actors, k10ExpectedBody]
            by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
            · rw [if_pos h, if_pos h]
              have hl := k10_lower_table hpre ⟨r, h.1⟩ ⟨pid, h.2.1⟩ ⟨tx, h.2.2⟩
              change (lowerProgramAgent k10Spec r 3 [pid] [tx, 0, 0] k10Symm (k10Actor r pid tx) init).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k10Actors, k10ExpectedBody]
  | _ => rfl

theorem k10_launch_eq {init : DistState} (hpre : K10Pre init) (w : CellWrites) :
    k10Launch init w = Protocol.launch (mkEnv k10Symm w) k10ExpectedBody := by
  unfold k10Launch k10LaunchOf astLaunch
  rw [k10_body_eq hpre]

/-! ## 3. Specification, S4 Safety (`SoundLaunch`, `DRF`, `NoFault`), Postcondition, Completion -/

/-- K10 postcondition: every `(r, row, col)` in `out_buf` holds the exact 3-shard sum
`∑ s : Fin 3, k10CellVal r s row col`, and `c_buf` is preserved verbatim. -/
def K10Result (init s : DistState) : Prop :=
  (∀ r : Fin 3, ∀ row col : Fin 2,
    s.cell (outAddr r.val (row.val * 2 + col.val)) =
      .of .int (∑ sh : Fin 3, k10CellVal r.val sh.val row.val col.val)) ∧
  (∀ r : Fin 3, ∀ off : Fin 12,
    s.cell (cAddr r.val off.val) = init.cell (cAddr r.val off.val))

private theorem k10Val2_eq_sum (r : Fin 3) (row col : Fin 2) :
    k10Val2 r.val row.val col.val = ∑ sh : Fin 3, k10CellVal r.val sh.val row.val col.val := by
  fin_cases r <;> fin_cases row <;> fin_cases col <;> decide

private theorem k10_acc_out (r pid tx off : Nat) :
    AccessibleAt k10Symm (k10Actor r pid tx) (outAddr r off) :=
  ⟨trivial, Or.inl rfl⟩

private theorem k10_supported :
    ∀ a code, k10ExpectedBody a = some code → SupportedCode k10Symm a code := by
  intro a code hb
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k10ExpectedBody] at hb
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [k10ExpectedBody] at hb; split at hb
            · cases hb; intro ins hm
              simp only [k10Code, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl <;> exact k10_acc_out r pid tx _
            · cases hb
          | cons _ _ => simp [k10ExpectedBody] at hb
      | succ _ => simp [k10ExpectedBody] at hb
  | _ => simp [k10ExpectedBody] at hb

private theorem k10_dims :
    ∀ a c, (k10ExpectedBody a).isSome → a.cta? = some c → c.pid.length = 1 := by
  intro a c hs hcta
  cases a with
  | thread c' g tx =>
    cases hcta; cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k10ExpectedBody] at hs
        | cons pid rest =>
          cases rest with | nil => rfl | cons _ _ => simp [k10ExpectedBody] at hs
      | succ _ => simp [k10ExpectedBody] at hs
  | _ => simp [k10ExpectedBody] at hs

private theorem k10_access_char {a : Agent} {e : Event}
    {k : AccessKind} {p : Addr} {m : Dist.Mode}
    (hmem : (a, e) ∈ scriptTrace a ((k10ExpectedBody a).getD []))
    (hacc : (k, p, m) ∈ e.accesses) :
    ∃ r pid tx, r < 3 ∧ pid < 2 ∧ tx < 2 ∧ a = k10Actor r pid tx ∧
      k = .store ∧ m = .plain ∧ p = outAddr r (pid * 2 + tx) := by
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k10ExpectedBody, scriptTrace] at hmem
        | cons pid rest =>
          cases rest with
          | nil =>
            by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
            · simp only [k10ExpectedBody] at hmem; rw [if_pos h] at hmem
              simp only [Option.getD_some, k10Code, scriptTrace, List.mem_cons, List.not_mem_nil,
                or_false, Prod.mk.injEq] at hmem
              rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
                (simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc;
                 rcases hacc with ⟨rfl, rfl, rfl⟩;
                 exact ⟨r, pid, tx, h.1, h.2.1, h.2.2, rfl, rfl, rfl, rfl⟩)
            · simp only [k10ExpectedBody] at hmem; rw [if_neg h] at hmem; simp [scriptTrace] at hmem
          | cons _ _ => simp [k10ExpectedBody, scriptTrace] at hmem
      | succ _ => simp [k10ExpectedBody, scriptTrace] at hmem
  | _ => simp [k10ExpectedBody, scriptTrace] at hmem

/-- K10 is race-free across ALL reachable prefixes and ALL schedules (`DRF`). -/
theorem k10_drf (w : CellWrites) {init : DistState} (hpre : K10Pre init) :
    DRF (k10Launch init w) init := by
  rw [k10_launch_eq hpre]
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, _, _, hnhb⟩
  obtain ⟨a1, e1, d1, rfl, ha1, _⟩ := protocol_access_issued k10_supported run hi hacc1
  obtain ⟨a2, e2, d2, rfl, ha2, _⟩ := protocol_access_issued k10_supported run hj hacc2
  have hs1 : (a1, e1) ∈ scriptTrace a1 ((k10ExpectedBody a1).getD []) :=
    (actorIssued_prefix k10_supported run a1).subset
      (List.mem_map.mpr ⟨(i, e1, d1), ((actorIssued_spec k10_supported run a1).2.2 i e1 d1).mpr hi, rfl⟩)
  have hs2 : (a2, e2) ∈ scriptTrace a2 ((k10ExpectedBody a2).getD []) :=
    (actorIssued_prefix k10_supported run a2).subset
      (List.mem_map.mpr ⟨(j, e2, d2), ((actorIssued_spec k10_supported run a2).2.2 j e2 d2).mpr hj, rfl⟩)
  obtain ⟨r1, p1, t1, hr1, hp1, ht1, rfl, -, -, hpEq1⟩ := k10_access_char hs1 ha1
  obtain ⟨r2, p2, t2, hr2, hp2, ht2, rfl, -, -, hpEq2⟩ := k10_access_char hs2 ha2
  have hsameAddr := hpEq1.symm.trans hpEq2
  rw [outAddr_eq_iff] at hsameAddr
  rcases hsameAddr with ⟨rfl, hoff⟩
  have hpEq : p1 = p2 := by omega
  have htEq : t1 = t2 := by omega
  subst hpEq; subst htEq
  exact hnhb (hb_of_po hij hi hj)

/-- K10 is fault-free across ALL reachable prefixes and ALL schedules (`NoFault`). -/
theorem k10_no_fault (w : CellWrites) {init : DistState} (hpre : K10Pre init) {cs f}
    (run : Run (k10Launch init w) ((k10Launch init w).initial init) cs f) :
    ¬ Fault (k10Launch init w) f := by
  rw [k10_launch_eq hpre] at run ⊢
  refine protocol_no_fault k10_supported ?_ run
  intro a p n m hmem
  have hacc : (AccessKind.load, p, m) ∈ (Event.wait (.word p) .eq n m).accesses := by simp [Event.accesses]
  obtain ⟨_, _, _, _, _, _, _, hk, _, _⟩ := k10_access_char hmem hacc
  cases hk

/-- K10 all-schedules postcondition: on every completed run, every output cell holds the exact
3-shard cyclic sum and every pre-gathered `c_buf` cell is preserved. -/
theorem k10_post (w : CellWrites) {init : DistState} (hpre : K10Pre init) {cs f}
    (run : Run (k10Launch init w) ((k10Launch init w).initial init) cs f) (done : Complete f) :
    K10Result init f.mem := by
  rw [k10_launch_eq hpre] at run
  have hmem := (protocol_mem_eq_and_waits k10_supported run).1
  have hsupp := protocol_history_supported k10_supported run
  constructor
  · intro r row col
    let a := k10Actor r.val row.val col.val
    have hbodyA : k10ExpectedBody a = some (k10Code r.val row.val col.val) := by
      simp [a, k10Actor, k10ExpectedBody, r.isLt, row.isLt, col.isLt]
    have hlen : (actorIssued a f.history).length = 3 := by
      have h := congrArg List.length (actorIssued_complete k10_supported run done a)
      simp [hbodyA, k10Code, scriptTrace] at h; exact h
    have hscr2 : (scriptTrace a ((k10ExpectedBody a).getD []))[2]? =
        some (a, .access .store (outAddr r.val (row.val * 2 + col.val)) .plain) := by
      rw [hbodyA]; rfl
    obtain ⟨idx2, d2, hget2, hhist2⟩ := actorIssued_at_pos k10_supported run (by omega) hscr2
    have hd2 : d2 = .store (.of .int (k10Val2 r.val row.val col.val)) := by
      apply actorIssued_emit_data_at_pos k10_supported run hget2
      rw [hbodyA]; rfl
    subst hd2
    rw [hmem]
    rcases replayMem_cases w init f.history (outAddr r.val (row.val * 2 + col.val)) hsupp with
      ⟨hnoW, _⟩ | ⟨ilast, alast, mlast, vlast, _, hlast, hcellEq, hnoneAfter⟩
    · exact False.elim (hnoW idx2 _ hhist2 ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩)
    · have hsLast : (alast, Event.access .store (outAddr r.val (row.val * 2 + col.val)) mlast) ∈
          scriptTrace alast ((k10ExpectedBody alast).getD []) :=
        (actorIssued_prefix k10_supported run alast).subset
          (List.mem_map.mpr ⟨(ilast, _, _), ((actorIssued_spec k10_supported run alast).2.2 ilast _ _).mpr hlast, rfl⟩)
      obtain ⟨r1, p1, t1, hr1, hp1, ht1, haEq, -, -, hpEq⟩ :=
        k10_access_char (k := .store) (p := outAddr r.val (row.val * 2 + col.val)) (m := mlast)
          hsLast (by simp [Event.accesses])
      rw [outAddr_eq_iff] at hpEq
      rcases hpEq with ⟨hrEq, hoffEq⟩
      have hsameActor : alast = a := by
        have hp' : p1 = row.val := by omega
        have ht' : t1 = col.val := by omega
        simp [a, haEq, hrEq, hp', ht']
      subst hsameActor
      obtain ⟨posL, hposLLt, hposLget, _⟩ := issued_has_script_pos k10_supported run hlast
      have hposLle : posL ≤ 2 := by
        have : posL < (actorIssued a f.history).length := by omega
        omega
      have hposEq : posL = 2 := by
        by_contra hne
        have hltPos : posL < 2 := by omega
        have hltIdx : ilast < idx2 :=
          pairwise_lt_of_getElem? (actorIssued_spec k10_supported run a).2.1 hltPos hposLget hget2
        exact hnoneAfter idx2 _ hltIdx hhist2 ⟨.store, .plain, by simp [Occurrence.access, Event.accesses], rfl⟩
      subst hposEq
      rw [hget2] at hposLget
      injection hposLget with hp; injection hp with _ hp2; injection hp2 with _ hveq; injection hveq with hveq'
      rw [hcellEq, ← hveq', k10Val2_eq_sum]
  · intro r off
    rw [hmem]
    rcases replayMem_cases w init f.history (cAddr r.val off.val) hsupp with
      ⟨_, hcell⟩ | ⟨iw, aw, mw, vw, _, hiw, _, _⟩
    · exact hcell
    · have hsW : (aw, Event.access .store (cAddr r.val off.val) mw) ∈
          scriptTrace aw ((k10ExpectedBody aw).getD []) :=
        (actorIssued_prefix k10_supported run aw).subset
          (List.mem_map.mpr ⟨(iw, _, _), ((actorIssued_spec k10_supported run aw).2.2 iw _ _).mpr hiw, rfl⟩)
      obtain ⟨_, _, _, _, _, _, _, _, _, hpEq⟩ :=
        k10_access_char (k := .store) (p := cAddr r.val off.val) (m := mw) hsW (by simp [Event.accesses])
      exact absurd (congrArg Addr.region hpEq) c_ne_out

private theorem k10_run_actor (w : CellWrites) (r pid tx : Nat) {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k10Actor r pid tx) = some (.ready (k10Code r pid tx)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k10Symm w) k10ExpectedBody) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k10Actor r pid tx) none := by
  let env := mkEnv k10Symm w
  let a := k10Actor r pid tx
  obtain ⟨_, s1, r1, _, _, p1, cl1, pc1⟩ :=
    run_emit_store (env := env) (body := k10ExpectedBody) hpc hp hclean (k10_acc_out r pid tx _)
  obtain ⟨_, s2, r2, _, _, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := k10ExpectedBody) (by rw [pc1, Function.update_self]) p1 cl1 (k10_acc_out r pid tx _)
  obtain ⟨_, s3, r3, _, _, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := k10ExpectedBody) (by rw [pc2, Function.update_self]) p2 cl2 (k10_acc_out r pid tx _)
  obtain ⟨_, s4, r4, _, _, p4, cl4, pc4⟩ :=
    run_finish (env := env) (body := k10ExpectedBody) (by rw [pc3, Function.update_self]) p3 cl3
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_⟩
  rw [pc4, pc3, pc2, pc1]; simp [Function.update_idem]

/-- **Main K10 S4 Correctness Theorem:** The AST-derived K10 launch (`k10Launch init w`, lowered
directly from `References.K10RingReduce.program`) satisfies `ImplementsAll` against `K10Result`
and `Completes` for every `CellWrites` and every `K10Pre init`. -/
theorem k10_implementsAll_completes (w : CellWrites) {init : DistState} (hpre : K10Pre init) :
    ImplementsAll (k10Launch init w) init (fun f => K10Result init f.mem) ∧
    Completes (k10Launch init w) init := by
  have hsound : SoundLaunch (k10Launch init w) := by
    rw [k10_launch_eq hpre]
    exact protocol_sound k10Symm w _ k10_dims k10_supported
  have hdrf := k10_drf w hpre
  have hcomp : ∃ cs f, Run (k10Launch init w) ((k10Launch init w).initial init) cs f ∧ Complete f := by
    rw [k10_launch_eq hpre]
    let env := mkEnv k10Symm w
    let s0 := (Protocol.launch env k10ExpectedBody).initial init
    have hp0 : s0.pending = [] := rfl
    have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
    have hA0 : ∀ r p t, r < 3 → p < 2 → t < 2 →
        s0.pc (k10Actor r p t) = some (.ready (k10Code r p t)) := by
      intro r p t hr hp ht
      simp only [s0, Launch.initial, Protocol.launch, k10ExpectedBody, k10Actor]
      rw [if_pos ⟨hr, hp, ht⟩]; rfl
    obtain ⟨_, s1, r1, p1, cl1, pc1⟩ := k10_run_actor w 0 0 0 (hA0 0 0 0 (by decide) (by decide) (by decide)) hp0 hcl0
    obtain ⟨_, s2, r2, p2, cl2, pc2⟩ := k10_run_actor w 0 0 1 (by rw [pc1, Function.update_of_ne (by decide)]; exact hA0 0 0 1 (by decide) (by decide) (by decide)) p1 cl1
    obtain ⟨_, s3, r3, p3, cl3, pc3⟩ := k10_run_actor w 0 1 0 (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 0 (by decide) (by decide) (by decide)) p2 cl2
    obtain ⟨_, s4, r4, p4, cl4, pc4⟩ := k10_run_actor w 0 1 1 (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 1 (by decide) (by decide) (by decide)) p3 cl3
    obtain ⟨_, s5, r5, p5, cl5, pc5⟩ := k10_run_actor w 1 0 0 (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 0 (by decide) (by decide) (by decide)) p4 cl4
    obtain ⟨_, s6, r6, p6, cl6, pc6⟩ := k10_run_actor w 1 0 1 (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 1 (by decide) (by decide) (by decide)) p5 cl5
    obtain ⟨_, s7, r7, p7, cl7, pc7⟩ := k10_run_actor w 1 1 0 (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 0 (by decide) (by decide) (by decide)) p6 cl6
    obtain ⟨_, s8, r8, p8, cl8, pc8⟩ := k10_run_actor w 1 1 1 (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 1 (by decide) (by decide) (by decide)) p7 cl7
    obtain ⟨_, s9, r9, p9, cl9, pc9⟩ := k10_run_actor w 2 0 0 (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 0 (by decide) (by decide) (by decide)) p8 cl8
    obtain ⟨_, s10, r10, p10, cl10, pc10⟩ := k10_run_actor w 2 0 1 (by rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 1 (by decide) (by decide) (by decide)) p9 cl9
    obtain ⟨_, s11, r11, p11, cl11, pc11⟩ := k10_run_actor w 2 1 0 (by rw [pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 0 (by decide) (by decide) (by decide)) p10 cl10
    obtain ⟨_, s12, r12, p12, _, pc12⟩ := k10_run_actor w 2 1 1 (by rw [pc11, Function.update_of_ne (by decide), pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 1 (by decide) (by decide) (by decide)) p11 cl11
    have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
      (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10 (run_trans r11 r12))))))))))
    refine ⟨_, s12, hrun, ?_, by rw [p12]; intro o ho; cases ho⟩
    intro a
    rw [pc12, pc11, pc10, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    cases a with
    | thread c g tx =>
      cases c with | mk r pids =>
        cases g with
        | zero =>
          cases pids with
          | nil => simp [s0, Launch.initial, Protocol.launch, k10ExpectedBody, Function.update, k10Actor]
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
              · rcases h with ⟨hr, hp, ht⟩
                interval_cases r <;> interval_cases pid <;> interval_cases tx <;>
                  simp [Function.update, k10Actor]
              · have hne : ∀ r' p' t', r' < 3 → p' < 2 → t' < 2 →
                    Agent.thread ⟨r, [pid]⟩ 0 tx ≠ k10Actor r' p' t' := by
                  intro r' p' t' hr' hp' ht' heq; cases heq; exact h ⟨hr', hp', ht'⟩
                simp only [
                  Function.update_of_ne (hne 2 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 0 (by decide) (by decide) (by decide))]
                simp only [s0, Launch.initial, Protocol.launch, k10ExpectedBody]
                rw [if_neg h]; rfl
            | cons _ _ => simp [s0, Launch.initial, Protocol.launch, k10ExpectedBody, Function.update, k10Actor]
        | succ _ => simp [s0, Launch.initial, Protocol.launch, k10ExpectedBody, Function.update, k10Actor]
    | _ => simp [s0, Launch.initial, Protocol.launch, k10ExpectedBody, Function.update, k10Actor]
  obtain ⟨cs, f, run, done⟩ := hcomp
  exact ⟨⟨⟨hsound, hdrf, fun _ _ r => k10_no_fault w hpre r⟩,
          fun _ _ r d => k10_post w hpre r d⟩,
         ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 4. Concrete Zero-Binder Non-Vacuity Witness -/

theorem k10_initState_pre : K10Pre k10InitState := by
  refine ⟨rfl, fun r off => ?_⟩
  simp [k10InitState, cAddr, r.isLt, off.isLt]

theorem k10_initial_not_result : ¬ K10Result k10InitState k10InitState := by
  intro h
  have h00 : k10InitState.cell (outAddr 0 0) = .of .int (∑ sh : Fin 3, k10CellVal 0 sh.val 0 0) := h.1 0 0 0
  simp only [k10InitState, outAddr, c_ne_out.symm, Fin.sum_univ_three, k10CellVal,
    false_and, and_false, ↓reduceIte] at h00
  have hne : MemCell.of .int 0 ≠ MemCell.of .int (Int.ofNat 111 + Int.ofNat 121 + Int.ofNat 131) := by
    intro heq; simp [MemCell.of] at heq
  exact hne h00

/-- Concrete 3-rank non-vacuity witness on 36 distinct int32 shard inputs:
initial state fails `K10Result`, and `k10Launch` completes race-free with exact cyclic sums. -/
theorem k10_concrete_witness :
    ¬ K10Result k10InitState k10InitState ∧
    ∃ cs f, Run (k10Launch k10InitState stdCells) ((k10Launch k10InitState stdCells).initial k10InitState) cs f ∧
      Complete f ∧ ¬ DataRace (k10Launch k10InitState stdCells) f.history ∧
      K10Result k10InitState f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k10_implementsAll_completes stdCells k10_initState_pre
  exact ⟨k10_initial_not_result, cs, f, run, done, hnr, hpost cs f run done⟩

/-! ## 5. Single-Change AST Negative Controls Directly on `K10RingReduce.program` -/

private def mutateStmtDropIter : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .loop [`i] `T.serial [.pos (.integer 1), .pos (.integer 3)] body =>
      .loop [`i] `T.serial [.pos (.integer 1), .pos (.integer 2)] body
    | .loop bs it as body => .loop bs it as (body.map (mutateStmtDropIter fuel))
    | .kernel g bs body => .kernel g bs (body.map (mutateStmtDropIter fuel))
    | .branch c y n => .branch c (y.map (mutateStmtDropIter fuel)) (n.map (mutateStmtDropIter fuel))
    | other => other

private def mutateProgramStmts (f : Statement → Statement) (p : Program) : Program :=
  match p.definition with
  | .factory fn macros prim ret =>
    { p with definition := .factory fn macros { prim with body := prim.body.map f } ret }
  | .direct proc =>
    { p with definition := .direct { proc with body := proc.body.map f } }

/-- Mutated K10 AST dropping the last ring iteration (`T.serial(1, 3)` → `T.serial(1, 2)`). -/
def k10SpecDropIter : Program := mutateProgramStmts (mutateStmtDropIter 16) k10Spec

private def mutateStmtWrongRing : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .assign (.variable `cur_rank)
        (.binary .mod (.binary .add (.binary .add (.ident `i) (.ident `begin_idx)) (.integer 1)) (.integer 3)) =>
      .assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `i) (.ident `begin_idx)) (.integer 3))
    | .loop bs it as body => .loop bs it as (body.map (mutateStmtWrongRing fuel))
    | .kernel g bs body => .kernel g bs (body.map (mutateStmtWrongRing fuel))
    | .branch c y n => .branch c (y.map (mutateStmtWrongRing fuel)) (n.map (mutateStmtWrongRing fuel))
    | other => other

/-- Mutated K10 AST with off-by-one cyclic ring index (`(i + begin_idx + 1) % 3` → `(i + begin_idx) % 3`). -/
def k10SpecWrongRing : Program := mutateProgramStmts (mutateStmtWrongRing 16) k10Spec

private def mutateStmtCollideTile : Nat → Statement → Statement
  | 0, s => s
  | fuel + 1, s =>
    match s with
    | .assign (.variable `tile_m) _ => .assign (.variable `tile_m) (.integer 0)
    | .loop bs it as body => .loop bs it as (body.map (mutateStmtCollideTile fuel))
    | .kernel g bs body => .kernel g bs (body.map (mutateStmtCollideTile fuel))
    | .branch c y n => .branch c (y.map (mutateStmtCollideTile fuel)) (n.map (mutateStmtCollideTile fuel))
    | other => other

/-- Mutated K10 AST collapsing row tiles (`tile_m = pid // 1` → `tile_m = 0`), creating a
concurrent write-write `DataRace` between CTA 0 and CTA 1 on `out_buf[0, 0]`. -/
def k10SpecCollideTile : Program := mutateProgramStmts (mutateStmtCollideTile 16) k10Spec

private theorem k10SpecDropIter_valid :
    k10SpecDropIter.accepted = Bool.true ∧ k10SpecDropIter.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k10SpecWrongRing_valid :
    k10SpecWrongRing.accepted = Bool.true ∧ k10SpecWrongRing.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

private theorem k10SpecCollideTile_valid :
    k10SpecCollideTile.accepted = Bool.true ∧ k10SpecCollideTile.noncoherentLoadsAccepted = Bool.true :=
  ⟨by decide +kernel, by decide +kernel⟩

def k10DropSymCode (r pid tx : Nat) : List SymInstr :=
  [.store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10Val0 r pid tx)),
   .store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10Val1 r pid tx))]

def k10DropCode (r pid tx : Nat) : List Protocol.Instr :=
  (k10DropSymCode r pid tx).map SymInstr.toInstr

def k10DropExpectedBody : Agent → Option (List Protocol.Instr)
  | .thread ⟨r, [pid]⟩ 0 tx => if r < 3 ∧ pid < 2 ∧ tx < 2 then some (k10DropCode r pid tx) else none
  | _ => none

private theorem k10_drop_lower_table (r : Fin 3) (pid tx : Fin 2) :
    lowerProgramAgent k10SpecDropIter r.val 3 [pid.val] [tx.val, 0, 0] k10Symm
      (k10Actor r.val pid.val tx.val) k10InitState =
      .ok (k10DropCode r.val pid.val tx.val) := by
  exact lowerProgramAgent_eq_of_checkSym k10SpecDropIter_valid.1 k10SpecDropIter_valid.2
    k10_initState_pre.1 (symmSound_of_symmOfNames k10SymmNames) (k10Meta_sound_of k10_initState_pre r)
    (by fin_cases r <;> fin_cases pid <;> fin_cases tx <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> fin_cases tx <;> decide +kernel)

private theorem k10_drop_body_eq :
    astBody k10SpecDropIter 3 k10Symm k10InitState k10Actors = k10DropExpectedBody := by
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
            simp only [astBody, k10Actors, k10DropExpectedBody]
            by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
            · rw [if_pos h, if_pos h]
              have hl := k10_drop_lower_table ⟨r, h.1⟩ ⟨pid, h.2.1⟩ ⟨tx, h.2.2⟩
              change (lowerProgramAgent k10SpecDropIter r 3 [pid] [tx, 0, 0] k10Symm (k10Actor r pid tx) k10InitState).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k10Actors, k10DropExpectedBody]
  | _ => rfl

def k10WrongVal1 (r pid tx : Nat) : Int :=
  k10Val0 r pid tx + k10CellVal r ((r + 1) % 3) pid tx

def k10WrongVal2 (r pid tx : Nat) : Int :=
  k10WrongVal1 r pid tx + k10CellVal r ((r + 2) % 3) pid tx

def k10WrongSymCode (r pid tx : Nat) : List SymInstr :=
  [.store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10Val0 r pid tx)),
   .store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10WrongVal1 r pid tx)),
   .store ⟨.global r, `out_buf, pid * 2 + tx⟩ .plain (.of .int (k10WrongVal2 r pid tx))]

def k10WrongCode (r pid tx : Nat) : List Protocol.Instr :=
  (k10WrongSymCode r pid tx).map SymInstr.toInstr

def k10WrongExpectedBody : Agent → Option (List Protocol.Instr)
  | .thread ⟨r, [pid]⟩ 0 tx => if r < 3 ∧ pid < 2 ∧ tx < 2 then some (k10WrongCode r pid tx) else none
  | _ => none

private theorem k10_wrong_lower_table (r : Fin 3) (pid tx : Fin 2) :
    lowerProgramAgent k10SpecWrongRing r.val 3 [pid.val] [tx.val, 0, 0] k10Symm
      (k10Actor r.val pid.val tx.val) k10InitState =
      .ok (k10WrongCode r.val pid.val tx.val) := by
  exact lowerProgramAgent_eq_of_checkSym k10SpecWrongRing_valid.1 k10SpecWrongRing_valid.2
    k10_initState_pre.1 (symmSound_of_symmOfNames k10SymmNames) (k10Meta_sound_of k10_initState_pre r)
    (by fin_cases r <;> fin_cases pid <;> fin_cases tx <;> exact ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩)
    (by fin_cases r <;> fin_cases pid <;> fin_cases tx <;> decide +kernel)

private theorem k10_wrong_body_eq :
    astBody k10SpecWrongRing 3 k10Symm k10InitState k10Actors = k10WrongExpectedBody := by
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
            simp only [astBody, k10Actors, k10WrongExpectedBody]
            by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
            · rw [if_pos h, if_pos h]
              have hl := k10_wrong_lower_table ⟨r, h.1⟩ ⟨pid, h.2.1⟩ ⟨tx, h.2.2⟩
              change (lowerProgramAgent k10SpecWrongRing r 3 [pid] [tx, 0, 0] k10Symm (k10Actor r pid tx) k10InitState).toOption = _
              rw [hl]; rfl
            · rw [if_neg h, if_neg h]
          | cons _ _ => rfl
      | succ _ => simp [astBody, k10Actors, k10WrongExpectedBody]
  | _ => rfl

private theorem k10_run_actor_of_len2 (body : Agent → Option (List Protocol.Instr))
    (w : CellWrites) (r pid tx : Nat) (v0 v1 : Int)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k10Actor r pid tx) = some (.ready
      [.emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int v0)),
       .emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int v1))]))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k10Symm w) body) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k10Actor r pid tx) none ∧
      t.mem.cell (outAddr r (pid * 2 + tx)) = .of .int v1 ∧
      ∀ q, q ≠ outAddr r (pid * 2 + tx) → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k10Symm w
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_store (env := env) (body := body) hpc hp hclean (k10_acc_out r pid tx _)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k10_acc_out r pid tx _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_finish (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2
  refine ⟨_, s3, run_trans r1 (run_trans r2 r3), p3, cl3, ?_, ?_, fun q hne => ?_⟩
  · rw [pc3, pc2, pc1]; simp [k10Actor, Function.update_idem]
  · rw [m3, m2]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · rw [m3, m2]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m1]; dsimp only [env, mkEnv]
    exact w.read_other _ _ _ _ hne

private theorem k10_run_actor_of_len3 (body : Agent → Option (List Protocol.Instr))
    (w : CellWrites) (r pid tx : Nat) (v0 v1 v2 : Int)
    {s : Config (List Protocol.Instr)}
    (hpc : s.pc (k10Actor r pid tx) = some (.ready
      [.emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int v0)),
       .emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int v1)),
       .emit (.access .store (outAddr r (pid * 2 + tx)) .plain) (.store (.of .int v2))]))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch (mkEnv k10Symm w) body) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc (k10Actor r pid tx) none ∧
      t.mem.cell (outAddr r (pid * 2 + tx)) = .of .int v2 ∧
      ∀ q, q ≠ outAddr r (pid * 2 + tx) → t.mem.cell q = s.mem.cell q := by
  let env := mkEnv k10Symm w
  obtain ⟨_, s1, r1, m1, _, p1, cl1, pc1⟩ :=
    run_emit_store (env := env) (body := body) hpc hp hclean (k10_acc_out r pid tx _)
  obtain ⟨_, s2, r2, m2, _, p2, cl2, pc2⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc1, Function.update_self]) p1 cl1 (k10_acc_out r pid tx _)
  obtain ⟨_, s3, r3, m3, _, p3, cl3, pc3⟩ :=
    run_emit_store (env := env) (body := body) (by rw [pc2, Function.update_self]) p2 cl2 (k10_acc_out r pid tx _)
  obtain ⟨_, s4, r4, m4, _, p4, cl4, pc4⟩ :=
    run_finish (env := env) (body := body) (by rw [pc3, Function.update_self]) p3 cl3
  refine ⟨_, s4, run_trans r1 (run_trans r2 (run_trans r3 r4)), p4, cl4, ?_, ?_, fun q hne => ?_⟩
  · rw [pc4, pc3, pc2, pc1]; simp [k10Actor, Function.update_idem]
  · rw [m4, m3]; dsimp only [env, mkEnv]; exact w.read_same _ _ _
  · rw [m4, m3]; dsimp only [env, mkEnv]; rw [w.read_other _ _ _ _ hne, m2]; dsimp only [env, mkEnv]
    rw [w.read_other _ _ _ _ hne, m1]; dsimp only [env, mkEnv]
    exact w.read_other _ _ _ _ hne

/-- **Negative Control 1 (dropped ring iteration `T.serial(1, 3)` → `T.serial(1, 2)`):**
Completes on the AST-derived launch with `out_buf[0, 0] = k10Val1 0 0 0 = 252 ≠ 363`,
refuting `ImplementsAll` against `K10Result`. -/
theorem k10_neg_dropped_iter (w : CellWrites) :
    ¬ ImplementsAll (k10LaunchOf k10SpecDropIter k10InitState w) k10InitState
      (fun f => K10Result k10InitState f.mem) := by
  intro himp
  unfold k10LaunchOf astLaunch at himp
  rw [k10_drop_body_eq] at himp
  let env := mkEnv k10Symm w
  let s0 := (Protocol.launch env k10DropExpectedBody).initial k10InitState
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hA0 : ∀ r p t, r < 3 → p < 2 → t < 2 →
      s0.pc (k10Actor r p t) = some (.ready (k10DropCode r p t)) := by
    intro r p t hr hp ht
    simp only [s0, Launch.initial, Protocol.launch, k10DropExpectedBody, k10Actor]
    rw [if_pos ⟨hr, hp, ht⟩]; rfl
  obtain ⟨_, s1, r1, p1, cl1, pc1, v00, _⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 0 0 0 _ _ (hA0 0 0 0 (by decide) (by decide) (by decide)) hp0 hcl0
  obtain ⟨_, s2, r2, p2, cl2, pc2, _, fr2⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 0 0 1 _ _ (by rw [pc1, Function.update_of_ne (by decide)]; exact hA0 0 0 1 (by decide) (by decide) (by decide)) p1 cl1
  obtain ⟨_, s3, r3, p3, cl3, pc3, _, fr3⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 0 1 0 _ _ (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 0 (by decide) (by decide) (by decide)) p2 cl2
  obtain ⟨_, s4, r4, p4, cl4, pc4, _, fr4⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 0 1 1 _ _ (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 1 (by decide) (by decide) (by decide)) p3 cl3
  obtain ⟨_, s5, r5, p5, cl5, pc5, _, fr5⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 1 0 0 _ _ (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 0 (by decide) (by decide) (by decide)) p4 cl4
  obtain ⟨_, s6, r6, p6, cl6, pc6, _, fr6⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 1 0 1 _ _ (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 1 (by decide) (by decide) (by decide)) p5 cl5
  obtain ⟨_, s7, r7, p7, cl7, pc7, _, fr7⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 1 1 0 _ _ (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 0 (by decide) (by decide) (by decide)) p6 cl6
  obtain ⟨_, s8, r8, p8, cl8, pc8, _, fr8⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 1 1 1 _ _ (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 1 (by decide) (by decide) (by decide)) p7 cl7
  obtain ⟨_, s9, r9, p9, cl9, pc9, _, fr9⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 2 0 0 _ _ (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 0 (by decide) (by decide) (by decide)) p8 cl8
  obtain ⟨_, s10, r10, p10, cl10, pc10, _, fr10⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 2 0 1 _ _ (by rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 1 (by decide) (by decide) (by decide)) p9 cl9
  obtain ⟨_, s11, r11, p11, cl11, pc11, _, fr11⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 2 1 0 _ _ (by rw [pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 0 (by decide) (by decide) (by decide)) p10 cl10
  obtain ⟨_, s12, r12, p12, _, pc12, _, fr12⟩ := k10_run_actor_of_len2 k10DropExpectedBody w 2 1 1 _ _ (by rw [pc11, Function.update_of_ne (by decide), pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 1 (by decide) (by decide) (by decide)) p11 cl11
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
    (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10 (run_trans r11 r12))))))))))
  have hdone : Complete s12 := by
    refine ⟨?_, by rw [p12]; intro o ho; cases ho⟩
    intro a
    rw [pc12, pc11, pc10, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    cases a with
    | thread c g tx =>
      cases c with | mk r pids =>
        cases g with
        | zero =>
          cases pids with
          | nil => simp [s0, Launch.initial, Protocol.launch, k10DropExpectedBody, Function.update, k10Actor]
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
              · rcases h with ⟨hr, hp, ht⟩; interval_cases r <;> interval_cases pid <;> interval_cases tx <;> simp [Function.update, k10Actor]
              · have hne : ∀ r' p' t', r' < 3 → p' < 2 → t' < 2 → Agent.thread ⟨r, [pid]⟩ 0 tx ≠ k10Actor r' p' t' := by
                  intro r' p' t' hr' hp' ht' heq; cases heq; exact h ⟨hr', hp', ht'⟩
                simp only [
                  Function.update_of_ne (hne 2 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 0 (by decide) (by decide) (by decide))]
                simp only [s0, Launch.initial, Protocol.launch, k10DropExpectedBody]
                rw [if_neg h]; rfl
            | cons _ _ => simp [s0, Launch.initial, Protocol.launch, k10DropExpectedBody, Function.update, k10Actor]
        | succ _ => simp [s0, Launch.initial, Protocol.launch, k10DropExpectedBody, Function.update, k10Actor]
    | _ => simp [s0, Launch.initial, Protocol.launch, k10DropExpectedBody, Function.update, k10Actor]
  have hres : s12.mem.cell (outAddr 0 0) = .of .int (∑ sh : Fin 3, k10CellVal 0 sh.val 0 0) :=
    (himp.2 _ _ hrun hdone).1 0 0 0
  have hval : s12.mem.cell (outAddr 0 0) = .of .int (k10Val1 0 0 0) := by
    rw [fr12 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr11 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr10 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr9 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr8 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr7 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr6 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr5 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr4 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr3 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr2 _ (by intro h; rw [outAddr_eq_iff] at h; omega), v00]
  rw [hval] at hres
  simp only [k10Val1, k10Val0, k10CellVal, Fin.sum_univ_three] at hres
  simp [MemCell.of] at hres

/-- **Negative Control 2 (off-by-one ring index `(i + begin_idx + 1) % 3` → `(i + begin_idx) % 3`):**
Double-counts shard 1 and omits shard 0 on rank 0, completing with `out_buf[0, 0] = 373 ≠ 363` and
refuting `ImplementsAll` against `K10Result`. -/
theorem k10_neg_wrong_ring_index (w : CellWrites) :
    ¬ ImplementsAll (k10LaunchOf k10SpecWrongRing k10InitState w) k10InitState
      (fun f => K10Result k10InitState f.mem) := by
  intro himp
  unfold k10LaunchOf astLaunch at himp
  rw [k10_wrong_body_eq] at himp
  let env := mkEnv k10Symm w
  let s0 := (Protocol.launch env k10WrongExpectedBody).initial k10InitState
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hA0 : ∀ r p t, r < 3 → p < 2 → t < 2 →
      s0.pc (k10Actor r p t) = some (.ready (k10WrongCode r p t)) := by
    intro r p t hr hp ht
    simp only [s0, Launch.initial, Protocol.launch, k10WrongExpectedBody, k10Actor]
    rw [if_pos ⟨hr, hp, ht⟩]; rfl
  obtain ⟨_, s1, r1, p1, cl1, pc1, v00, _⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 0 0 0 _ _ _ (hA0 0 0 0 (by decide) (by decide) (by decide)) hp0 hcl0
  obtain ⟨_, s2, r2, p2, cl2, pc2, _, fr2⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 0 0 1 _ _ _ (by rw [pc1, Function.update_of_ne (by decide)]; exact hA0 0 0 1 (by decide) (by decide) (by decide)) p1 cl1
  obtain ⟨_, s3, r3, p3, cl3, pc3, _, fr3⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 0 1 0 _ _ _ (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 0 (by decide) (by decide) (by decide)) p2 cl2
  obtain ⟨_, s4, r4, p4, cl4, pc4, _, fr4⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 0 1 1 _ _ _ (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 1 1 (by decide) (by decide) (by decide)) p3 cl3
  obtain ⟨_, s5, r5, p5, cl5, pc5, _, fr5⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 1 0 0 _ _ _ (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 0 (by decide) (by decide) (by decide)) p4 cl4
  obtain ⟨_, s6, r6, p6, cl6, pc6, _, fr6⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 1 0 1 _ _ _ (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 0 1 (by decide) (by decide) (by decide)) p5 cl5
  obtain ⟨_, s7, r7, p7, cl7, pc7, _, fr7⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 1 1 0 _ _ _ (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 0 (by decide) (by decide) (by decide)) p6 cl6
  obtain ⟨_, s8, r8, p8, cl8, pc8, _, fr8⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 1 1 1 _ _ _ (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 1 1 (by decide) (by decide) (by decide)) p7 cl7
  obtain ⟨_, s9, r9, p9, cl9, pc9, _, fr9⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 2 0 0 _ _ _ (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 0 (by decide) (by decide) (by decide)) p8 cl8
  obtain ⟨_, s10, r10, p10, cl10, pc10, _, fr10⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 2 0 1 _ _ _ (by rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 0 1 (by decide) (by decide) (by decide)) p9 cl9
  obtain ⟨_, s11, r11, p11, cl11, pc11, _, fr11⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 2 1 0 _ _ _ (by rw [pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 0 (by decide) (by decide) (by decide)) p10 cl10
  obtain ⟨_, s12, r12, p12, _, pc12, _, fr12⟩ := k10_run_actor_of_len3 k10WrongExpectedBody w 2 1 1 _ _ _ (by rw [pc11, Function.update_of_ne (by decide), pc10, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 1 1 (by decide) (by decide) (by decide)) p11 cl11
  have hrun := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
    (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10 (run_trans r11 r12))))))))))
  have hdone : Complete s12 := by
    refine ⟨?_, by rw [p12]; intro o ho; cases ho⟩
    intro a
    rw [pc12, pc11, pc10, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    cases a with
    | thread c g tx =>
      cases c with | mk r pids =>
        cases g with
        | zero =>
          cases pids with
          | nil => simp [s0, Launch.initial, Protocol.launch, k10WrongExpectedBody, Function.update, k10Actor]
          | cons pid rest =>
            cases rest with
            | nil =>
              by_cases h : r < 3 ∧ pid < 2 ∧ tx < 2
              · rcases h with ⟨hr, hp, ht⟩; interval_cases r <;> interval_cases pid <;> interval_cases tx <;> simp [Function.update, k10Actor]
              · have hne : ∀ r' p' t', r' < 3 → p' < 2 → t' < 2 → Agent.thread ⟨r, [pid]⟩ 0 tx ≠ k10Actor r' p' t' := by
                  intro r' p' t' hr' hp' ht' heq; cases heq; exact h ⟨hr', hp', ht'⟩
                simp only [
                  Function.update_of_ne (hne 2 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 2 0 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 1 0 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 1 0 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 1 (by decide) (by decide) (by decide)),
                  Function.update_of_ne (hne 0 0 0 (by decide) (by decide) (by decide))]
                simp only [s0, Launch.initial, Protocol.launch, k10WrongExpectedBody]
                rw [if_neg h]; rfl
            | cons _ _ => simp [s0, Launch.initial, Protocol.launch, k10WrongExpectedBody, Function.update, k10Actor]
        | succ _ => simp [s0, Launch.initial, Protocol.launch, k10WrongExpectedBody, Function.update, k10Actor]
    | _ => simp [s0, Launch.initial, Protocol.launch, k10WrongExpectedBody, Function.update, k10Actor]
  have hres : s12.mem.cell (outAddr 0 0) = .of .int (∑ sh : Fin 3, k10CellVal 0 sh.val 0 0) :=
    (himp.2 _ _ hrun hdone).1 0 0 0
  have hval : s12.mem.cell (outAddr 0 0) = .of .int (k10WrongVal2 0 0 0) := by
    rw [fr12 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr11 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr10 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr9 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr8 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr7 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr6 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr5 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr4 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr3 _ (by intro h; rw [outAddr_eq_iff] at h; omega),
        fr2 _ (by intro h; rw [outAddr_eq_iff] at h; omega), v00]
  rw [hval] at hres
  simp only [k10WrongVal2, k10WrongVal1, k10Val0, k10CellVal, Fin.sum_univ_three] at hres
  simp [MemCell.of] at hres

private theorem k10_collide_lower_000 :
    lowerProgramAgent k10SpecCollideTile 0 3 [0] [0, 0, 0] k10Symm (k10Actor 0 0 0) k10InitState =
      .ok (k10Code 0 0 0) := by
  rw [← k10SymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k10SpecCollideTile_valid.1 k10SpecCollideTile_valid.2
    k10_initState_pre.1 (symmSound_of_symmOfNames k10SymmNames) (k10Meta_sound_of k10_initState_pre 0)
    ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩ (by decide +kernel)

private theorem k10_collide_lower_010 :
    lowerProgramAgent k10SpecCollideTile 0 3 [1] [0, 0, 0] k10Symm (k10Actor 0 1 0) k10InitState =
      .ok (k10Code 0 0 0) := by
  rw [← k10SymCode_map]
  exact lowerProgramAgent_eq_of_checkSym k10SpecCollideTile_valid.1 k10SpecCollideTile_valid.2
    k10_initState_pre.1 (symmSound_of_symmOfNames k10SymmNames) (k10Meta_sound_of k10_initState_pre 0)
    ⟨rfl, rfl, rfl, rfl, rfl, trivial⟩ (by decide +kernel)

/-- **Negative Control 3 (row-tile collision `tile_m = pid // 1` → `tile_m = 0`):**
CTA 0 and CTA 1 on rank 0 both issue plain stores to `out_buf[0, 0]`, yielding a concrete
reachable S4 `DataRace` (`¬ DRF`). -/
theorem k10_neg_tile_collision_race (w : CellWrites) :
    ¬ DRF (k10LaunchOf k10SpecCollideTile k10InitState w) k10InitState := by
  intro hdrf
  let body := astBody k10SpecCollideTile 3 k10Symm k10InitState k10Actors
  let env := mkEnv k10Symm w
  let s0 := (Protocol.launch env body).initial k10InitState
  let a0 := k10Actor 0 0 0
  let a1 := k10Actor 0 1 0
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hpc0 : s0.pc a0 = some (.ready (k10Code 0 0 0)) := by
    simp only [s0, Launch.initial, Protocol.launch, body, astBody, k10Actors, a0, k10Actor]
    change (Option.map Cursor.ready (lowerProgramAgent k10SpecCollideTile 0 3 [0] [0, 0, 0] k10Symm (k10Actor 0 0 0) k10InitState).toOption) = _
    rw [k10_collide_lower_000]; rfl
  obtain ⟨_, s1, r1, _, h1, p1, cl1, pc1⟩ :=
    run_emit_store (env := env) (body := body) hpc0 hp0 hcl0 (k10_acc_out 0 0 0 0)
  have hne01 : a1 ≠ a0 := by decide
  have hpc1 : s1.pc a1 = some (.ready (k10Code 0 0 0)) := by
    rw [pc1, Function.update_of_ne hne01]
    simp only [s0, Launch.initial, Protocol.launch, body, astBody, k10Actors, a1, k10Actor]
    change (Option.map Cursor.ready (lowerProgramAgent k10SpecCollideTile 0 3 [1] [0, 0, 0] k10Symm (k10Actor 0 1 0) k10InitState).toOption) = _
    rw [k10_collide_lower_010]; rfl
  obtain ⟨_, s2, r2, _, h2, _, _, _⟩ :=
    run_emit_store (env := env) (body := body) hpc1 p1 cl1 (k10_acc_out 0 1 0 0)
  have hrun := run_trans r1 r2
  have hhist : s2.history =
      [.segment a0 ∅ ∅, .issued a0 ⟨a0, .access .store (outAddr 0 0) .plain, .store (.of .int (k10Val0 0 0 0))⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .access .store (outAddr 0 0) .plain, .store (.of .int (k10Val0 0 0 0))⟩] := by
    rw [h2, h1]; rfl
  apply hdrf _ _ hrun
  refine ⟨1, 3,
    .issued a0 ⟨a0, .access .store (outAddr 0 0) .plain, .store (.of .int (k10Val0 0 0 0))⟩,
    .issued a1 ⟨a1, .access .store (outAddr 0 0) .plain, .store (.of .int (k10Val0 0 0 0))⟩,
    outAddr 0 0, .store, .store, .plain, .plain, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  have hsupp : ∀ x ∈ s2.history, SupportedOcc x := by
    rw [hhist]
    intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl
    · exact SupportedOcc.seg _
    · exact SupportedOcc.store _ _ _ _
    · exact SupportedOcc.seg _
    · exact SupportedOcc.store _ _ _ _
  have hstay := hb_preserves_of_no_cross hsupp (fun i => i ≤ 1)
    (fun i j x y _ hx hy hprog hi => by
      rw [hhist] at hx hy
      have hi' : i = 0 ∨ i = 1 := by omega
      rcases hi' with rfl | rfl <;> (
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        match j with
        | 0 | 1 => omega
        | 2 | 3 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
          simp [Occurrence.program?] at hprog
          exact absurd hprog.symm hne01
        | n + 4 => simp at hy))
    (fun i j a1' a2' q m1 m2 v1 n2 _ hi hj _ hile => by
      rw [hhist] at hj
      match j with
      | 0 | 1 => omega
      | 2 | 3 => simp at hj
      | n + 4 => simp at hj)
    1 3 hhb (by omega)
  omega

#axiomsClean k10_ringShard_bijective
#axiomsClean k10_ringAccum_eq_sum
#axiomsClean k10Spec_valid
#axiomsClean k10_body_eq
#axiomsClean k10_launch_eq
#axiomsClean k10_drf
#axiomsClean k10_no_fault
#axiomsClean k10_post
#axiomsClean k10_implementsAll_completes
#axiomsClean k10_initState_pre
#axiomsClean k10_initial_not_result
#axiomsClean k10_concrete_witness
#axiomsClean k10_neg_dropped_iter
#axiomsClean k10_neg_wrong_ring_index
#axiomsClean k10_neg_tile_collision_race

/--
info: Trust assumptions used by k10_ringShard_bijective:
  none
-/
#guard_msgs in #print_trust_assumptions k10_ringShard_bijective
/--
info: Trust assumptions used by k10_ringAccum_eq_sum:
  none
-/
#guard_msgs in #print_trust_assumptions k10_ringAccum_eq_sum
/--
info: Trust assumptions used by k10Spec_valid:
  none
-/
#guard_msgs in #print_trust_assumptions k10Spec_valid
/--
info: Trust assumptions used by k10_body_eq:
  none
-/
#guard_msgs in #print_trust_assumptions k10_body_eq
/--
info: Trust assumptions used by k10_launch_eq:
  none
-/
#guard_msgs in #print_trust_assumptions k10_launch_eq
/--
info: Trust assumptions used by k10_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k10_drf
/--
info: Trust assumptions used by k10_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions k10_no_fault
/--
info: Trust assumptions used by k10_post:
  none
-/
#guard_msgs in #print_trust_assumptions k10_post
/--
info: Trust assumptions used by k10_implementsAll_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k10_implementsAll_completes
/--
info: Trust assumptions used by k10_initState_pre:
  none
-/
#guard_msgs in #print_trust_assumptions k10_initState_pre
/--
info: Trust assumptions used by k10_initial_not_result:
  none
-/
#guard_msgs in #print_trust_assumptions k10_initial_not_result
/--
info: Trust assumptions used by k10_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions k10_concrete_witness
/--
info: Trust assumptions used by k10_neg_dropped_iter:
  none
-/
#guard_msgs in #print_trust_assumptions k10_neg_dropped_iter
/--
info: Trust assumptions used by k10_neg_wrong_ring_index:
  none
-/
#guard_msgs in #print_trust_assumptions k10_neg_wrong_ring_index
/--
info: Trust assumptions used by k10_neg_tile_collision_race:
  none
-/
#guard_msgs in #print_trust_assumptions k10_neg_tile_collision_race

end VeriTile.Bench.TileScaleTutorials.T05.K10Correct
