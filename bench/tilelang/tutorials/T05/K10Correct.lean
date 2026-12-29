import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.UnrollScopedReach
import bench.tilelang.tutorials.T05.References.K10RingReduce
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! # TileScale Tutorial 05 (K10) — Intra-Node Ring Reduce S4 Proof (#2587 Part 3A, #2774 Phase 2)

Proves:
1. Symbolic arbitrary-`num_splits ≥ 1` cyclic ring shard bijection (`k10_ringShard_bijective`) and
   exact integer ring-accumulation equality (`k10_ringAccum_eq_sum`).
2. AST-derived S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`) and completion
   (`Completes`) on the elaborated `tilescale { ... }` quotation `References.K10RingReduce.program`
   (a project-authored port targeting TileScale `71e71457`; the pinned upstream TileScale tree has
   no Tutorial 05 ring-reduce tutorial), lowered directly through the shared per-agent TileScale
   front end (`Scale.ScaleArgs.ofProgram`, `Scale.Nested.threadLaunchAt`, `ReachWrap.wrapLaunch`,
   and `UnrollScopedReach`).

## Scope disclosure
- **Project-authored port & shared per-agent front end:** `References.K10RingReduce.program` mirrors
  repaired Triton-distributed T05 `kernel_ring_reduce` (`05-intra-node-reduce-scatter-fixed.py`).
  Lowered via `Scale.ScaleArgs.ofProgram` and `Scale.Nested.threadLaunchAt` wrapped with
  `ReachWrap.wrapLaunch` (zero bench-local AST lowering; the bench only extracts the kernel body
  `k10KernelBody`).
- **Reduced geometry & `dtype` specialization:** 3-rank cyclic ring (`NUM_SPLITS = 3`,
  `M_PER_RANK = 2`, `N = 2`, `BLOCK_M = 1`, `BLOCK_N = 2`, `THREADS = 2`, `BEGIN_OFFSET = 0`,
  `reach := .global`); 3 ranks × 2 CTAs × 2 threads = 12 thread actors `.thread ⟨r, [pid]⟩ 0 tx`,
  each executing its full nested `T.serial` ring-accumulation segment directly via `Exec.stmtsFx`.
  The factory parameter `dtype` is specialized to `"int32"` so `Expr.eval` evaluates exact signed
  32-bit integer ring sums directly on the quoted AST (no floating-point/BF16 rounding claim).
- **Symbolic `c_buf` inputs & real S4 read/write footprints:** `K10Pre val init` is symbolic over
  arbitrary per-rank, per-shard, per-coordinate `int32` cell values `val` bounded by
  `-2^29 ≤ val r sh row col < 2^29` (no signed 32-bit overflow across the 3-shard sum). Each
  thread's S4 `.segment` occurrence carries both its real `c_buf` read footprint and its `out_buf`
  write footprint, so `k10_drf` covers both read-write and write-write races, and `k10_post` links
  the AST-executed cyclic accumulation directly to `k10_ringAccum_eq_sum`.
- **Three single-change AST negative controls directly on `K10RingReduce.program`:**
  1. `k10_neg_dropped_iter`: mutating `T.serial(1, 3)` → `T.serial(1, 2)` directly in `k10Spec`
     omits shard `begin_idx` and completes with wrong output (`¬ ImplementsAll`).
  2. `k10_neg_wrong_ring_index`: mutating `(i + begin_idx + 1) % 3` → `(i + begin_idx) % 3`
     directly in `k10Spec` double-counts `(begin_idx + 1) % 3` and completes with wrong output
     (`¬ ImplementsAll`).
  3. `k10_neg_tile_collision_race`: mutating `tile_m = pid // 1` → `tile_m = 0` directly in
     `k10Spec` causes CTAs 0 and 1 on rank 0 to collide on `out_buf[0, 0]` in `.segment` writes,
     yielding a reachable S4 `DataRace` (`¬ DRF`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none`. -/
namespace VeriTile.Bench.TileScaleTutorials.T05.K10Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.DeepEP.ReachWrap VeriTile.Bench.DeepEP.UnrollScopedReach
open VeriTile.Bench.TileScaleTutorials.T05.References
open scoped BigOperators
open private lowerStmt lowerBody lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch
open private checkedNat evalScalarInt from VeriTile.TileLang.Scale.Args
open private binary int32 signed intOf integer divOperands lookupView read narrow assign from VeriTile.TileLang.DSL.Expr
open private intBound from VeriTile.TileLang.Exec.Stmt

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

/-! ## 2. AST Specialization, Shared `Nested.threadLaunchAt` Front End, and `ReachWrap` -/

def cAddr (r off : Nat) : Addr := ⟨.global r, ⟨(`c_buf).toString⟩, off⟩
def outAddr (r off : Nat) : Addr := ⟨.global r, ⟨(`out_buf).toString⟩, off⟩

def k10Symm : RegionName → Bool := fun _ => Bool.false

private theorem c_ne_out : (⟨(`c_buf).toString⟩ : RegionName) ≠ ⟨(`out_buf).toString⟩ := by
  intro h
  exact @VeriTile.TileLang.DSL.atomicName_toString_ne "c_buf" "out_buf"
    (by decide) (by decide) (by decide) (by decide) (by injection h)

private theorem outAddr_eq_iff {r1 o1 r2 o2 : Nat} :
    outAddr r1 o1 = outAddr r2 o2 ↔ r1 = r2 ∧ o1 = o2 := by
  constructor
  · intro h
    have hsp : Space.global r1 = Space.global r2 := congrArg Addr.space h
    have hoff : o1 = o2 := congrArg Addr.offset h
    exact ⟨Space.global.inj hsp, hoff⟩
  · rintro ⟨rfl, rfl⟩; rfl

private theorem cAddr_ne_outAddr (r1 o1 r2 o2 : Nat) : cAddr r1 o1 ≠ outAddr r2 o2 := by
  intro h; exact c_ne_out (congrArg Addr.region h)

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

/-- Extract the body of the unique `with T.Kernel(...) as ...` block from a specialized `Program`. -/
def k10KernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ =>
    match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | .direct fn =>
    match fn.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []

/-- Empty `DistState` with `n` ranks and zeroed cells. -/
def k10EmptyState (n : Nat) : DistState :=
  { DistState.single default with numRanks := n, cell := fun _ => .of .int 0 }

/-- Standard pure `CellWrites` backed by `DistState.putCell`. -/
def k10StdCells : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, hne]
  local_frame _ _ _ a := by cases a <;> rfl
  commute s p q u v hne := by
    cases s with | mk nr cell ctx =>
      simp only [DistState.putCell, DistState.mk.injEq, true_and, and_true]
      funext x
      by_cases h1 : x = q
      · subst h1; simp [hne.symm]
      · by_cases h2 : x = p
        · subst h2; simp [hne]
        · simp [h1, h2]

def k10Actor (r pid tx : Nat) : Agent := .thread ⟨r, [pid]⟩ 0 tx

/-- Per-thread `ScaleArgs` extracted directly from `p` via `ScaleArgs.ofProgram`. -/
def k10ArgsOf (p : Program) (r pid tx : Nat) : Option ScaleArgs :=
  (ScaleArgs.ofProgram p r 3 [pid] [tx, 0, 0] k10Symm
    (support := Ops.supportConservative)).toOption

/-- Active thread map for K10: 3 ranks × 2 CTAs (`pid < 2`) × 2 threads (`tx < 2`). -/
def k10ThreadsOf (p : Program) : Agent → Option ScaleArgs
  | .thread ⟨r, [pid]⟩ 0 tx =>
    if r < 3 ∧ pid < 2 ∧ tx < 2 then k10ArgsOf p r pid tx else none
  | _ => none

def k10Env (w : CellWrites) : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k10Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

def k10Plan : Ops.FillPlan := fun _ => (0, 2, 1)

/-- Shared per-agent `Nested.threadLaunchAt` launch directly on `p` (before `ReachWrap`). -/
noncomputable def k10BaseLaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (Except String Scale.Cursor) :=
  Scale.Nested.threadLaunchAt k10Plan (k10Env w) (k10EmptyState 3) (k10ThreadsOf p)
    (k10KernelBody p) []

/-- Reachable-state wrapped launch (`ReachWrap.wrapLaunch`) over `k10BaseLaunchOf`. -/
noncomputable def k10LaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (RPC (k10BaseLaunchOf p w)) :=
  wrapLaunch (k10BaseLaunchOf p w)

noncomputable abbrev k10BaseLaunch (w : CellWrites) : Dist.Launch (Except String Scale.Cursor) :=
  k10BaseLaunchOf k10Spec w

noncomputable abbrev k10Launch (w : CellWrites) : Dist.Launch (RPC (k10BaseLaunch w)) :=
  k10LaunchOf k10Spec w

/-! ## 3. Shared `Unroll.program` `NextLocal` & Per-Actor Start / Segment Bridge -/

private theorem sameLocal_symm {a : Agent} {σ τ : DistState}
    (h : DistState.SameLocal a σ τ) : DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at h ⊢
  cases hv1 : σ.view a
  cases hv2 : τ.view a
  rw [hv2] at h
  cases h
  simp [hv1]

private theorem unroll_nextLocal {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (Unroll.program ctx layout lib).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | error e => rfl
  | ok p =>
    have hs := Unroll.walk_sound_lib hk ha layout p
    cases hσ : (Unroll.walk ctx layout p lib).run (p.frame σ) with
    | ok fr =>
      exact (Unroll.next_determine_lib hk ha hag hl hσ).symm
    | error e =>
      have hτ : ∀ g r, (Unroll.walk ctx layout p lib).run (p.frame τ) ≠ .ok (g, r) := by
        intro g r hok
        have ⟨hreads, _, _⟩ := hs.fx.determine (p.frame σ) τ hag hl
        have hreads' : (Unroll.walk ctx layout p lib).reads (p.frame τ) =
            (Unroll.walk ctx layout p lib).reads (p.frame σ) := hreads
        have hag' : DistState.AgreesOn ((Unroll.walk ctx layout p lib).reads (p.frame τ)) τ σ := by
          intro x hx
          have hx' : x ∈ (Unroll.walk ctx layout p lib).reads (p.frame σ) := by
            rw [← hreads']; exact hx
          exact (hag x hx').symm
        obtain ⟨g', hg'⟩ := hs.rest (p.frame τ) σ hag' (sameLocal_symm hl) g r hok
        change (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok (g', r) at hg'
        rw [hσ] at hg'
        cases hg'
      show ((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
          Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
        ((Unroll.walk ctx layout p lib).run (p.frame τ) >>= fun fr =>
          Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
      rw [hσ]
      cases hτ' : (Unroll.walk ctx layout p lib).run (p.frame τ) with
      | error _ => rfl
      | ok fr => exact False.elim (hτ fr.1 fr.2 hτ')

private theorem nestedLaunch_nextLocal {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name} :
    ∀ a, ((Scale.Nested.threadLaunchAt plan env σ threads body signals).program a).NextLocal := by
  intro a
  simp only [Scale.Nested.threadLaunchAt, Unroll.threadLaunchLib]
  cases hth : threads a with
  | none => intro pc s t _ _; rfl
  | some args =>
    by_cases heq : a = args.threadAgent
    · simp only [heq, ↓reduceIte]
      exact unroll_nextLocal (contractsSoundAt_threadLibraryAt args.worker plan)
        (thread_allocsScoped _ _ _) args.signalRegion
    · simp only [heq, ↓reduceIte]
      intro pc s t _ _; rfl

/-- Explicit `ScaleArgs` produced by `ScaleArgs.ofProgram` for any K10-shaped program. -/
def k10Args (r pid tx : Nat) : ScaleArgs where
  rank := r
  numRanks := 3
  cta := ⟨r, [pid]⟩
  grid := [2]
  binders := [`pid]
  threads := [2, 1, 1]
  threadCoord := [tx, 0, 0]
  symmetric := k10Symm
  tensors := [
    (`c_buf, .region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩),
    (`out_buf, .region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩)
  ]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative

private theorem k10Args_ofProgram (r : Fin 3) (pid tx : Fin 2) :
    k10ArgsOf k10Spec r.val pid.val tx.val = some (k10Args r.val pid.val tx.val) := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;>
    (dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Fin.val_zero, Fin.val_one, Fin.val_two];
     unfold k10ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
     simp only [k10Spec_valid.2.1]; rfl)

private theorem k10Args_agent (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).threadAgent = k10Actor r.val pid.val tx.val := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;> rfl

private theorem k10Threads_eq_of {p : Program}
    (hof : ∀ (r : Fin 3) (pid tx : Fin 2), k10ArgsOf p r.val pid.val tx.val = some (k10Args r.val pid.val tx.val))
    (r : Fin 3) (pid tx : Fin 2) :
    k10ThreadsOf p (k10Actor r.val pid.val tx.val) = some (k10Args r.val pid.val tx.val) := by
  simp only [k10ThreadsOf, k10Actor, r.isLt, pid.isLt, tx.isLt, and_self, ↓reduceIte]
  exact hof r pid tx

private theorem k10Threads_char_of {p : Program}
    (hof : ∀ (r : Fin 3) (pid tx : Fin 2), k10ArgsOf p r.val pid.val tx.val = some (k10Args r.val pid.val tx.val))
    {a : Agent} {args : ScaleArgs} (h : k10ThreadsOf p a = some args) :
    ∃ (r : Fin 3) (pid tx : Fin 2), a = k10Actor r.val pid.val tx.val ∧
      args = k10Args r.val pid.val tx.val := by
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases g with
      | zero =>
        cases pids with
        | nil => simp [k10ThreadsOf] at h
        | cons pid rest =>
          cases rest with
          | nil =>
            simp only [k10ThreadsOf] at h
            split at h
            · rename_i hlt
              rw [hof ⟨r, hlt.1⟩ ⟨pid, hlt.2.1⟩ ⟨tx, hlt.2.2⟩] at h
              cases h
              exact ⟨⟨r, hlt.1⟩, ⟨pid, hlt.2.1⟩, ⟨tx, hlt.2.2⟩, rfl, rfl⟩
            · cases h
          | cons _ _ => simp [k10ThreadsOf] at h
      | succ _ => simp [k10ThreadsOf] at h
  | _ => simp [k10ThreadsOf] at h

private theorem k10Args_noBool (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).boolTensorNames = [] := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;> rfl

/-- Exact start `Cursor` for thread `(r, pid, tx)` on a lowered K10 statement stream `code`. -/
def k10CursorWith (r pid : Nat) (code : List Statement) : Scale.Cursor :=
  { names := [(`pid, .integer pid),
      (`c_buf, .region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩),
      (`out_buf, .region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩)]
    fixed := [`c_buf, `out_buf, `pid]
    floats := none
    todo := code
    signals := []
    pending := none
    terminal := none }

private theorem k10CursorWith_scoped (r pid tx : Nat) (code : List Statement) :
    Expr.Scoped (k10Actor r pid tx) (k10CursorWith r pid code).names := by
  intro n reg hm
  simp only [k10CursorWith, List.mem_cons, List.not_mem_nil, Prod.mk.injEq,
    Expr.Scalar.region.injEq, or_false] at hm
  rcases hm with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩
  · cases h
  · subst h; rw [ViewName.visible_iff_accessible]; simp [Accessible, cAddr, k10Actor]
  · subst h; rw [ViewName.visible_iff_accessible]; simp [Accessible, outAddr, k10Actor]

/-- Exact specialized AST expressions produced by `K10RingReduce.program.bind`. -/
def k10NumTilesN : Value := .binary .floorDiv (.integer 2) (.integer 2)
def k10TileElems : Value := .binary .mul (.integer 1) (.integer 2)
def k10TileMExpr : Value := .binary .floorDiv (.ident `pid) k10NumTilesN
def k10CurRankExpr : Value :=
  .binary .mod (.binary .add (.binary .add (.ident `i) (.ident `begin_idx)) (.integer 1)) (.integer 3)

/-- Parameterized K10 lowered statement stream matching `K10RingReduce.program` after
`Program.bind` and query lowering. -/
def k10CodeTemplate (r tx : Nat) (tileMExpr : Value) (loopEnd : Nat) (curRankExpr : Value) :
    List Statement :=
  [.assign (.variable `rank) (.integer r),
   .assign (.variable `tx) (.integer tx),
   .assign (.variable `tile_m) tileMExpr,
   .assign (.variable `tile_n) (.binary .mod (.ident `pid) k10NumTilesN),
   .assign (.variable `begin_idx) (.binary .mod (.binary .add (.ident `rank) (.integer 0)) (.integer 3)),
   .loop [`elem] `T.serial [.pos (.ident `tx), .pos k10TileElems, .pos (.integer 2)]
     [.assign (.variable `local_m) (.binary .floorDiv (.ident `elem) (.integer 2)),
      .assign (.variable `local_n) (.binary .mod (.ident `elem) (.integer 2)),
      .assign (.variable `row) (.binary .add (.binary .mul (.ident `tile_m) (.integer 1)) (.ident `local_m)),
      .assign (.variable `col) (.binary .add (.binary .mul (.ident `tile_n) (.integer 2)) (.ident `local_n)),
      .assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.integer 3)),
      .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
        (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                        .atIndex (.ident `col)]),
      .loop [`i] `T.serial [.pos (.integer 1), .pos (.integer loopEnd)]
        [.assign (.variable `cur_rank) curRankExpr,
         .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
           (.binary .add
             (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
             (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                             .atIndex (.ident `col)]))]]]

def k10StartCursor (r pid tx : Nat) : Scale.Cursor :=
  k10CursorWith r pid (k10CodeTemplate r tx k10TileMExpr 3 k10CurRankExpr)

private def k10PlaceNoQuery : Place → Bool
  | .index _ cs => !indicesHaveScaleQuery cs
  | _ => Bool.true

mutual
private def k10StmtNoQuery : Statement → Bool
  | .assign p v | .update p _ v => k10PlaceNoQuery p && !hasScaleQuery v
  | .annotate _ s d => !hasScaleQuery s && !hasScaleQuery d
  | .invoke _ vs => !argsHaveScaleQuery vs
  | .ret v | .assertStatic v _ => !hasScaleQuery v
  | .branch c t e => !hasScaleQuery c && k10StmtsNoQuery t && k10StmtsNoQuery e
  | .loop _ _ vs body => !argsHaveScaleQuery vs && k10StmtsNoQuery body
  | .kernel .. => Bool.false
  | .role n body | .whileLoop n body => !hasScaleQuery n && k10StmtsNoQuery body
  | .breakLoop | .continueLoop => Bool.true

private def k10StmtsNoQuery : List Statement → Bool
  | [] => Bool.true
  | s :: ss => k10StmtNoQuery s && k10StmtsNoQuery ss
end

private theorem k10LowerPlace_pure (a : ScaleArgs) (p : Place) (h : k10PlaceNoQuery p = Bool.true) :
    lowerPlace a p = .ok p := by
  cases p with
  | index b cs =>
    simp only [k10PlaceNoQuery, Bool.not_eq_true'] at h
    simp [lowerPlace, lowerScaleQueriesIndices_pure _ _ _ h, bind, Except.bind, pure, Except.pure]
  | «variable» _ => simp [lowerPlace]
  | unpack _ => simp [lowerPlace]

mutual
private theorem k10LowerStmt_pure (a : ScaleArgs) : (s : Statement) → k10StmtNoQuery s = Bool.true →
    lowerStmt a s = .ok s
  | .assign p v, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, k10LowerPlace_pure a p h.1, lowerScaleQueries_pure _ _ v h.2, bind,
      Except.bind, pure, Except.pure]
  | .update p op v, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, k10LowerPlace_pure a p h.1, lowerScaleQueries_pure _ _ v h.2, bind,
      Except.bind, pure, Except.pure]
  | .annotate n x y, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ x h.1, lowerScaleQueries_pure _ _ y h.2, bind,
      Except.bind, pure, Except.pure]
  | .invoke n vs, h => by
    simp only [k10StmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueriesArgs_pure _ _ vs h, bind, Except.bind, pure, Except.pure]
  | .ret v, h => by
    simp only [k10StmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ v h, bind, Except.bind, pure, Except.pure]
  | .assertStatic v m, h => by
    simp only [k10StmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ v h, bind, Except.bind, pure, Except.pure]
  | .branch c t e, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ c h.1.1, k10LowerBody_pure a t h.1.2,
      k10LowerBody_pure a e h.2, bind, Except.bind, pure, Except.pure]
  | .loop bs it vs body, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueriesArgs_pure _ _ vs h.1, k10LowerBody_pure a body h.2, bind,
      Except.bind, pure, Except.pure]
  | .kernel .., h => by simp [k10StmtNoQuery] at h
  | .role n body, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ n h.1, k10LowerBody_pure a body h.2, bind,
      Except.bind, pure, Except.pure]
  | .whileLoop n body, h => by
    simp only [k10StmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ n h.1, k10LowerBody_pure a body h.2, bind,
      Except.bind, pure, Except.pure]
  | .breakLoop, _ => by simp [lowerStmt]
  | .continueLoop, _ => by simp [lowerStmt]

private theorem k10LowerBody_pure (a : ScaleArgs) : (b : List Statement) →
    k10StmtsNoQuery b = Bool.true → lowerBody a b = .ok b
  | [], _ => by simp [lowerBody]
  | s :: ss, h => by
    simp only [k10StmtsNoQuery, Bool.and_eq_true] at h
    simp [lowerBody, k10LowerStmt_pure a s h.1, k10LowerBody_pure a ss h.2, bind,
      Except.bind, pure, Except.pure]
end

private theorem k10Args_toExecFrame (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).toExecFrame (k10EmptyState 3) none =
      .ok (Expr.Frame.mk (k10EmptyState 3)
        [(`pid, .integer pid.val),
         (`c_buf, .region ⟨cAddr r.val 0, Expr.denseAxes [6, 2], .int, Bool.false⟩),
         (`out_buf, .region ⟨outAddr r.val 0, Expr.denseAxes [2, 2], .int, Bool.false⟩)]
        [`c_buf, `out_buf, `pid] none) := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;>
    (dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Fin.val_zero, Fin.val_one, Fin.val_two]; rfl)

private theorem k10_initialCursor_of_rest (r : Fin 3) (pid tx : Fin 2)
    (rest : List Statement) (hrest : k10StmtsNoQuery rest = Bool.true) :
    (k10Args r.val pid.val tx.val).initialCursor (k10EmptyState 3)
      (.assign (.variable `rank) (.call `T.get_rank []) ::
       .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]) :: rest) [] =
      .ok (k10CursorWith r.val pid.val
        (.assign (.variable `rank) (.integer r.val) ::
         .assign (.variable `tx) (.integer tx.val) :: rest)) := by
  have hrb : r.val < 2147483648 := by omega
  have htb : tx.val < 2147483648 := by omega
  have hrank : lowerScaleQueries (k10Args r.val pid.val tx.val) queryFrame
      (.call `T.get_rank []) = .ok (.integer r.val) := by
    rw [lowerScaleQueries.eq_def]
    simp [isScaleScalarQuery, evalQueryNat, checkedNat, int32Limit, k10Args, hrb,
      bind, Except.bind, pure, Except.pure]
  have htx : lowerScaleQueries (k10Args r.val pid.val tx.val) queryFrame
      (.call `T.get_thread_binding [.pos (.integer 0)]) = .ok (.integer tx.val) := by
    have h0 : lowerScaleQueries (k10Args r.val pid.val tx.val) queryFrame
        (.integer 0) = .ok (.integer 0) := by
      rw [lowerScaleQueries.eq_def]
    rw [lowerScaleQueries.eq_def]
    simp only [isScaleScalarQuery, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rw [h0]
    simp [Expr.eval, evalScalarInt, evalQueryNat, checkedNat, int32Limit, k10Args,
      htb, tx.isLt, bind, Except.bind, pure, Except.pure]
  have hbody : lowerBody (k10Args r.val pid.val tx.val)
      (.assign (.variable `rank) (.call `T.get_rank []) ::
       .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]) :: rest) =
      .ok (.assign (.variable `rank) (.integer r.val) ::
           .assign (.variable `tx) (.integer tx.val) :: rest) := by
    simp only [lowerBody, lowerStmt, lowerPlace, hrank, htx,
      k10LowerBody_pure (k10Args r.val pid.val tx.val) rest hrest,
      bind, Except.bind, pure, Except.pure]
  unfold ScaleArgs.initialCursor
  rw [k10Args_toExecFrame r pid tx, hbody]
  rfl

private theorem k10StartCursor_eq (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).initialCursor (k10EmptyState 3) (k10KernelBody k10Spec) [] =
      .ok (k10StartCursor r.val pid.val tx.val) :=
  k10_initialCursor_of_rest r pid tx _ (by decide +kernel)

private theorem k10Body_uniform : ThreadReturn.uniformCheck (k10KernelBody k10Spec) = .ok () := by
  decide +kernel

private theorem k10Base_start_active_of {p : Program} {cursorOf : Nat → Nat → Nat → Scale.Cursor}
    (hof : ∀ (r : Fin 3) (pid tx : Fin 2), k10ArgsOf p r.val pid.val tx.val = some (k10Args r.val pid.val tx.val))
    (huni : ThreadReturn.uniformCheck (k10KernelBody p) = .ok ())
    (hnp : Scale.Nested.noPowStmts (k10KernelBody p) = Bool.true)
    (hnb : Scale.Nested.noBoolAnnotStmts (k10KernelBody p) = Bool.true)
    (hnv : VectorizedDesugar.hasVectorized (k10KernelBody p) = Bool.false)
    (hnr : ThreadReturn.hasReturn (k10KernelBody p) = Bool.false)
    (hnw : (WarpShuffle.rewrite (k10KernelBody p)).2 = 0)
    (hne : ShuffleElect.hasElectL (k10KernelBody p) = Bool.false)
    (hcur : ∀ (r : Fin 3) (pid tx : Fin 2),
      (k10Args r.val pid.val tx.val).initialCursor (k10EmptyState 3) (k10KernelBody p) [] =
        .ok (cursorOf r.val pid.val tx.val))
    (w : CellWrites) (r : Fin 3) (pid tx : Fin 2) :
    (k10BaseLaunchOf p w).start (k10Actor r.val pid.val tx.val) =
      some (.ok (cursorOf r.val pid.val tx.val)) := by
  have hth := k10Threads_eq_of hof r pid tx
  rw [← k10Args_agent r pid tx] at hth ⊢
  rw [k10BaseLaunchOf, Scale.Nested.threadLaunchAt_start_pre hth huni]
  rw [Scale.Nested.generatedStart_none
    (Scale.Nested.preLowerBody_id_of_no_bool hnp (k10Args_noBool r pid tx) hnb hnv)
    hnr hnw hne]
  rw [hcur r pid tx]

private theorem k10Base_start_active (w : CellWrites) (r : Fin 3) (pid tx : Fin 2) :
    (k10BaseLaunch w).start (k10Actor r.val pid.val tx.val) =
      some (.ok (k10StartCursor r.val pid.val tx.val)) :=
  k10Base_start_active_of k10Args_ofProgram k10Body_uniform
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    k10StartCursor_eq w r pid tx

private theorem k10Base_start_char {w : CellWrites} {a : Agent} {pc : Except String Scale.Cursor}
    (h : (k10BaseLaunch w).start a = some pc) :
    ∃ (r : Fin 3) (pid tx : Fin 2), a = k10Actor r.val pid.val tx.val ∧
      pc = .ok (k10StartCursor r.val pid.val tx.val) := by
  simp only [k10BaseLaunch, k10BaseLaunchOf, Scale.Nested.threadLaunchAt, k10Body_uniform,
    Option.map_eq_some_iff] at h
  obtain ⟨args, hth, hpc⟩ := h
  obtain ⟨r, pid, tx, rfl, rfl⟩ := k10Threads_char_of k10Args_ofProgram hth
  refine ⟨r, pid, tx, rfl, ?_⟩
  have hst := k10Base_start_active w r pid tx
  simp only [k10BaseLaunch, k10BaseLaunchOf, Scale.Nested.threadLaunchAt, k10Body_uniform,
    k10Threads_eq_of k10Args_ofProgram r pid tx, Option.map_some, Option.some.injEq] at hst
  rw [← hpc, hst]

private theorem k10_unrollStarts (w : CellWrites) : UnrollStarts (k10BaseLaunch w) := by
  intro a pc hs
  obtain ⟨r, pid, tx, rfl, rfl⟩ := k10Base_start_char hs
  refine ⟨fun p hp => by cases hp; exact k10CursorWith_scoped r.val pid.val tx.val _, ?_⟩
  let args := k10Args r.val pid.val tx.val
  have hth : k10ThreadsOf k10Spec args.threadAgent = some args := by
    rw [k10Args_agent]; exact k10Threads_eq_of k10Args_ofProgram r pid tx
  refine ⟨args.worker, args.signalRegion,
    Ops.threadLibraryAt args.worker.mode args.worker.support args.worker.rounding k10Plan,
    ?_, k10Args_agent r pid tx, contractsSoundAt_threadLibraryAt args.worker k10Plan,
    thread_allocsScoped _ _ _⟩
  rw [← k10Args_agent r pid tx]
  exact Scale.Nested.threadLaunchAt_program hth

/-- For any site-free `Cursor`, `Unroll.walk` equals `Exec.stmtsFx` directly via `Nested.flat`, and
`Unroll.program.next` is always `.finish`. -/
private theorem unroll_sitefree_eval {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Scale.Cursor}
    (hsig : p.signals = []) (hpend : p.pending = none) (hterm : p.terminal = none)
    (hflat : Macro.anyNestedList (Cursor.site []) p.todo = Bool.false)
    (hcode : p.code = p.todo) (hrest : p.rest = []) :
    (∀ σ, ((Unroll.program ctx layout lib).segment (.ok p)).run σ =
      ((Exec.stmtsFx ctx p.todo lib).run (p.frame σ)).toOption.map (·.memory)) ∧
    (∀ σ, ((Unroll.program ctx layout lib).segment (.ok p)).writes σ =
      (Exec.stmtsFx ctx p.todo lib).writes (p.frame σ)) ∧
    (∀ σ, ((Unroll.program ctx layout lib).segment (.ok p)).reads σ =
      (Exec.stmtsFx ctx p.todo lib).reads (p.frame σ)) ∧
    (∀ σ, ((Unroll.program ctx layout lib).next (.ok p) σ) = .finish) := by
  have hnoSite : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
    rw [hsig, hcode]; exact hflat
  have hprog := Unroll.program_eq_nested ctx layout lib (p := p) (Or.inr hnoSite)
  have hwalkEq : Nested.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    unfold Nested.walk; rw [hnoSite]; rfl
  have hcut : ∀ f : Expr.Frame, p.cutAfter ctx layout f = .ok .finish := by
    intro f; simp only [Cursor.cutAfter, hterm, hrest]
  have hlp : p.localPrefix = .ok p.todo := by
    unfold Cursor.localPrefix; rw [hnoSite, hcode]; rfl
  have heffRun : ∀ f : Expr.Frame, (p.checkedEffect ctx layout lib).run f =
      (Exec.stmtsFx ctx p.todo lib).run f := by
    intro f
    simp only [Cursor.checkedEffect, Cursor.effect, hpend, hlp, LocalWord.writeback,
      Fx.seq, Fx.ok, Fx.cond, hcut, bind, Except.bind]
    cases (Exec.stmtsFx ctx p.todo lib).run f <;> rfl
  have heffWr : ∀ f : Expr.Frame, (p.checkedEffect ctx layout lib).writes f =
      (Exec.stmtsFx ctx p.todo lib).writes f := by
    intro f
    simp only [Cursor.checkedEffect, Cursor.effect, hpend, hlp, LocalWord.writeback,
      Fx.seq, Fx.ok, Fx.cond, hcut, Set.empty_union, bind, Except.bind]
    cases (Exec.stmtsFx ctx p.todo lib).run f <;> simp
  have heffRd : ∀ f : Expr.Frame, (p.checkedEffect ctx layout lib).reads f =
      (Exec.stmtsFx ctx p.todo lib).reads f := by
    intro f
    simp only [Cursor.checkedEffect, Cursor.effect, hpend, hlp, LocalWord.writeback,
      Fx.seq, Fx.ok, Fx.cond, hcut, Set.empty_union, bind, Except.bind]
    cases (Exec.stmtsFx ctx p.todo lib).run f <;> simp
  refine ⟨fun σ => ?_, fun σ => ?_, fun σ => ?_, fun σ => ?_⟩
  · rw [hprog.1]
    show ((Nested.walk ctx layout p lib).fx.run (p.frame σ)).toOption.map (·.memory) = _
    rw [hwalkEq]
    simp only [Walk.fx, Nested.flat, heffRun, Functor.map, Except.map]
    cases (Exec.stmtsFx ctx p.todo lib).run (p.frame σ) <;> rfl
  · rw [hprog.1]
    show (Nested.walk ctx layout p lib).writes (p.frame σ) = _
    rw [hwalkEq]; exact heffWr (p.frame σ)
  · rw [hprog.1]
    show (Nested.walk ctx layout p lib).reads (p.frame σ) = _
    rw [hwalkEq]; exact heffRd (p.frame σ)
  · rw [hprog.2 σ]
    show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = .finish
    rw [hwalkEq]
    simp only [Nested.flat, heffRun, hrest, Functor.map, Except.map, bind, Except.bind]
    cases (Exec.stmtsFx ctx p.todo lib).run (p.frame σ) with
    | error _ => rfl
    | ok f =>
      simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, List.dropWhile, Except.toOption,
        Option.getD]

/-! ## 4. Linear `Exec.stmtsFx` Evaluator for K10 Templates -/

private theorem fx_seq_eval {A B : Fx} {f g h : Expr.Frame}
    (hA : A.run f = .ok g) (hB : B.run g = .ok h) :
    (Fx.seq A B).run f = .ok h ∧
    (Fx.seq A B).writes f = A.writes f ∪ B.writes g ∧
    (Fx.seq A B).reads f = A.reads f ∪ B.reads g := by
  simp [Fx.seq, hA, hB, bind, Except.bind]

private theorem stmtsFx_cons_eval {ctx : Worker} {lib : Ops.Library} {s : Statement}
    {ss : List Statement} {f g h : Expr.Frame}
    (hS : (Exec.stmtFx ctx s lib).run f = .ok g)
    (hSS : (Exec.stmtsFx ctx ss lib).run g = .ok h) :
    (Exec.stmtsFx ctx (s :: ss) lib).run f = .ok h ∧
    (Exec.stmtsFx ctx (s :: ss) lib).writes f =
      (Exec.stmtFx ctx s lib).writes f ∪ (Exec.stmtsFx ctx ss lib).writes g ∧
    (Exec.stmtsFx ctx (s :: ss) lib).reads f =
      (Exec.stmtFx ctx s lib).reads f ∪ (Exec.stmtsFx ctx ss lib).reads g := by
  rw [Exec.stmtsFx.eq_def]
  exact fx_seq_eval hS hSS

private theorem stmtsFx_cons_step {ctx : Worker} {lib : Ops.Library} {s : Statement}
    {ss : List Statement} {f g h : Expr.Frame} {W1 W2 R1 R2 : Set Addr}
    (hS : (Exec.stmtFx ctx s lib).run f = .ok g ∧
          (Exec.stmtFx ctx s lib).writes f = W1 ∧
          (Exec.stmtFx ctx s lib).reads f = R1)
    (hSS : (Exec.stmtsFx ctx ss lib).run g = .ok h ∧
           (Exec.stmtsFx ctx ss lib).writes g = W2 ∧
           (Exec.stmtsFx ctx ss lib).reads g = R2) :
    (Exec.stmtsFx ctx (s :: ss) lib).run f = .ok h ∧
    (Exec.stmtsFx ctx (s :: ss) lib).writes f = W1 ∪ W2 ∧
    (Exec.stmtsFx ctx (s :: ss) lib).reads f = R1 ∪ R2 := by
  have h0 := stmtsFx_cons_eval hS.1 hSS.1
  exact ⟨h0.1, h0.2.1.trans (by rw [hS.2.1, hSS.2.1]), h0.2.2.trans (by rw [hS.2.2, hSS.2.2])⟩

private theorem stmtsFx_cons_pure {ctx : Worker} {lib : Ops.Library} {s : Statement}
    {ss : List Statement} {f g h : Expr.Frame} {W R : Set Addr}
    (hS : (Exec.stmtFx ctx s lib).run f = .ok g ∧
          (Exec.stmtFx ctx s lib).writes f = ∅ ∧
          (Exec.stmtFx ctx s lib).reads f = ∅)
    (hSS : (Exec.stmtsFx ctx ss lib).run g = .ok h ∧
           (Exec.stmtsFx ctx ss lib).writes g = W ∧
           (Exec.stmtsFx ctx ss lib).reads g = R) :
    (Exec.stmtsFx ctx (s :: ss) lib).run f = .ok h ∧
    (Exec.stmtsFx ctx (s :: ss) lib).writes f = W ∧
    (Exec.stmtsFx ctx (s :: ss) lib).reads f = R := by
  have h0 := stmtsFx_cons_step hS hSS
  exact ⟨h0.1, h0.2.1.trans (Set.empty_union W), h0.2.2.trans (Set.empty_union R)⟩

private theorem stmtsFx_singleton {ctx : Worker} {lib : Ops.Library} {s : Statement}
    {f g : Expr.Frame} {W R : Set Addr}
    (hS : (Exec.stmtFx ctx s lib).run f = .ok g ∧
          (Exec.stmtFx ctx s lib).writes f = W ∧
          (Exec.stmtFx ctx s lib).reads f = R) :
    (Exec.stmtsFx ctx [s] lib).run f = .ok g ∧
    (Exec.stmtsFx ctx [s] lib).writes f = W ∧
    (Exec.stmtsFx ctx [s] lib).reads f = R := by
  have hnil : (Exec.stmtsFx ctx [] lib).run g = .ok g ∧
      (Exec.stmtsFx ctx [] lib).writes g = ∅ ∧
      (Exec.stmtsFx ctx [] lib).reads g = ∅ := by
    rw [Exec.stmtsFx.eq_def]; exact ⟨rfl, rfl, rfl⟩
  have h0 := stmtsFx_cons_step hS hnil
  exact ⟨h0.1, h0.2.1.trans (Set.union_empty W), h0.2.2.trans (Set.union_empty R)⟩

private theorem putCell_idem (s : DistState) (p : Addr) (a b : MemCell) :
    (s.putCell p a).putCell p b = s.putCell p b := by
  cases s with | mk nr cell ctx =>
    simp only [DistState.putCell, DistState.mk.injEq, true_and, and_true]
    funext x; by_cases hx : x = p <;> simp [hx]

private theorem bin_add_ok (fl : Option Expr.Floats) (a b : Int)
    (hb : -2147483648 ≤ a + b ∧ a + b < 2147483648) :
    binary fl .add (.integer a) (.integer b) = .ok (.integer (a + b)) := by
  simp [binary, intOf, signed, int32, hb.1, hb.2, bind, Except.bind, pure, Except.pure]

private theorem bin_mul_ok (fl : Option Expr.Floats) (a b : Int)
    (hb : -2147483648 ≤ a * b ∧ a * b < 2147483648) :
    binary fl .mul (.integer a) (.integer b) = .ok (.integer (a * b)) := by
  simp [binary, intOf, signed, int32, hb.1, hb.2, bind, Except.bind, pure, Except.pure]

private theorem bin_fdiv_ok (fl : Option Expr.Floats) (a b : Int) (hpos : 0 < b)
    (hb : -2147483648 ≤ a / b ∧ a / b < 2147483648) :
    binary fl .floorDiv (.integer a) (.integer b) = .ok (.integer (a / b)) := by
  have hne : (b == 0) = Bool.false := by simp [show b ≠ 0 by omega]
  have hbeq : (Binary.floorDiv == Binary.floorDiv) = Bool.true := rfl
  simp [binary, intOf, signed, int32, hne, hpos, hbeq, hb.1, hb.2,
    bind, Except.bind, pure, Except.pure]

private theorem bin_mod_ok (fl : Option Expr.Floats) (a b : Int) (hpos : 0 < b)
    (hb : -2147483648 ≤ a % b ∧ a % b < 2147483648) :
    binary fl .mod (.integer a) (.integer b) = .ok (.integer (a % b)) := by
  have hne : (b == 0) = Bool.false := by simp [show b ≠ 0 by omega]
  have hbeq : (Binary.mod == Binary.floorDiv) = Bool.false := rfl
  have hmod : a - b * (a / b) = a % b := by have := Int.mul_ediv_add_emod a b; omega
  simp [binary, intOf, signed, int32, hne, hpos, hbeq, hmod, hb.1, hb.2,
    bind, Except.bind, pure, Except.pure]

private theorem eval_var_ok {f : Expr.Frame} {n : Name} {v : Expr.Scalar}
    (h : f.names.lookup n = some v) : Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

private theorem eval_int_ok {f : Expr.Frame} {n : Nat} (h : n < 2147483648) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  simp [Expr.eval, h, bind, Except.bind, pure, Except.pure]

private def binNonShortCircuit : Binary → Bool
  | .and | .or => Bool.false
  | _ => Bool.true

private theorem eval_bin_ok {f : Expr.Frame} {op : Binary} {x y : Value} {vx vy vr : Expr.Scalar}
    (hne : binNonShortCircuit op = Bool.true)
    (hx : Expr.eval f x = .ok vx) (hy : Expr.eval f y = .ok vy)
    (hb : binary f.floats op vx vy = .ok vr) :
    Expr.eval f (.binary op x y) = .ok vr := by
  cases op with
  | «and» => cases hne
  | «or» => cases hne
  | _ =>
    rw [Expr.eval.eq_def]
    simp only [hx, hy, hb, bind, Except.bind]

private theorem eval_index_ok {f : Expr.Frame} {buf : Name} {coords : List Index}
    {reg cell : Expr.Region} {subs : List Expr.Subscript} {val : Expr.Scalar}
    (hlook : f.names.lookup buf = some (.region reg))
    (hsubs : Expr.subscripts f coords = .ok subs)
    (hsel : reg.select subs = .ok cell)
    (hrd : read (f := f) (r := cell) = .ok val) :
    Expr.eval f (.index buf coords) = .ok val := by
  rw [Expr.eval.eq_def]
  simp only [lookupView, hlook, hsubs, hsel, hrd, bind, Except.bind]

private theorem evalReads_ident (f : Expr.Frame) (n : Name) :
    Expr.evalReads f (.ident n) = ∅ := by
  rw [Expr.evalReads.eq_def]

private theorem evalReads_int (f : Expr.Frame) (n : Nat) :
    Expr.evalReads f (.integer n) = ∅ := by
  rw [Expr.evalReads.eq_def]

private theorem evalReads_bin (f : Expr.Frame) (op : Binary) (x y : Value) :
    Expr.evalReads f (.binary op x y) = Expr.evalReads f x ∪ Expr.evalReads f y := by
  cases op <;> rw [Expr.evalReads.eq_def]

private theorem evalReads_index (f : Expr.Frame) (buf : Name) (coords : List Index) :
    Expr.evalReads f (.index buf coords) =
      Expr.indexReads f coords ∪ Expr.indexCell f buf coords := by
  rw [Expr.evalReads.eq_def]

private theorem subscripts_nil (f : Expr.Frame) : Expr.subscripts f [] = .ok [] := by
  rw [Expr.subscripts.eq_def]; rfl

private theorem stmtFx_assign_index (ctx : Worker) (n : Name) (cs : List Index) (v : Value) (lib : Ops.Library) :
    Exec.stmtFx ctx (.assign (.index n cs) v) lib = Exec.stepFx (.assign (.index n cs) v) := by
  rw [Exec.stmtFx.eq_def]

private theorem indexCell_ok {f : Expr.Frame} {buf : Name} {coords : List Index}
    {reg cell : Expr.Region} {subs : List Expr.Subscript}
    (hlook : f.names.lookup buf = some (.region reg))
    (hsubs : Expr.subscripts f coords = .ok subs)
    (hsel : reg.select subs = .ok cell) :
    Expr.indexCell f buf coords = {cell.base} := by
  simp only [Expr.indexCell, lookupView, hlook, hsubs, hsel, bind, Except.bind]

private theorem stmtFx_loop (ctx : Worker) (bs : List Name) (iter : Name) (args : List Argument)
    (code : List Statement) (lib : Ops.Library) :
    Exec.stmtFx ctx (.loop bs iter args code) lib =
      match (Statement.loop bs iter args code).loopForm with
      | .ok l => Fx.cond (Exec.loopPlan · l) (Exec.planReads · l) fun plan =>
          Fx.iter (fun b => Fx.scope b (Exec.stmtsFx ctx code lib)) plan
      | .error e => Fx.fail e := by
  rw [Exec.stmtFx.eq_def]; rfl

private theorem stmtFx_loop_single {ctx : Worker} {bs : List Name} {iter : Name}
    {args : List Argument} {code : List Statement} {lib : Ops.Library}
    {l : LoopForm} {f g : Expr.Frame} {b : List (Name × Expr.Scalar)} {W R : Set Addr}
    (hform : (Statement.loop bs iter args code).loopForm = .ok l)
    (hplan : Exec.loopPlan f l = .ok [b]) (hpr : Exec.planReads f l = ∅)
    (hbody : (Fx.scope b (Exec.stmtsFx ctx code lib)).run f = .ok g ∧
             (Fx.scope b (Exec.stmtsFx ctx code lib)).writes f = W ∧
             (Fx.scope b (Exec.stmtsFx ctx code lib)).reads f = R) :
    (Exec.stmtFx ctx (.loop bs iter args code) lib).run f = .ok g ∧
    (Exec.stmtFx ctx (.loop bs iter args code) lib).writes f = W ∧
    (Exec.stmtFx ctx (.loop bs iter args code) lib).reads f = R := by
  have hseq := fx_seq_eval hbody.1 (rfl : Fx.ok.run g = .ok g)
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx_loop, hform, Fx.cond, hplan, bind, Except.bind, Fx.iter, hseq.1]
  · simp only [stmtFx_loop, hform, Fx.cond, hplan, Fx.iter, hseq.2.1, hbody.2.1]
    exact Set.union_empty W
  · simp only [stmtFx_loop, hform, Fx.cond, hplan, hpr, Fx.iter, hseq.2.2, hbody.2.2]
    rw [Set.empty_union]; exact Set.union_empty R

private theorem stmtsFx_nil (ctx : Worker) (lib : Ops.Library) :
    Exec.stmtsFx ctx [] lib = Fx.ok := by
  rw [Exec.stmtsFx.eq_def]

private theorem subscripts_cons_atIndex {f : Expr.Frame} {x : Value} {xs : List Index}
    {k : Int} {rest : List Expr.Subscript}
    (hx : Expr.eval f x = .ok (.integer k)) (hxs : Expr.subscripts f xs = .ok rest) :
    Expr.subscripts f (.atIndex x :: xs) = .ok (.point k :: rest) := by
  rw [Expr.subscripts.eq_def]
  simp only [hx, integer, hxs, bind, Except.bind, pure, Except.pure]

private theorem indexReads_nil (f : Expr.Frame) : Expr.indexReads f [] = ∅ := by
  rw [Expr.indexReads.eq_def]

private theorem indexReads_cons_atIndex (f : Expr.Frame) (x : Value) (xs : List Index) :
    Expr.indexReads f (.atIndex x :: xs) = Expr.evalReads f x ∪ Expr.indexReads f xs := by
  rw [Expr.indexReads.eq_def]

private theorem narrow_int32 {i : Int} (h : -2147483648 ≤ i ∧ i < 2147483648) :
    narrow i = i := by
  unfold narrow
  rw [Int32.toInt_ofInt]
  have hsz : (Int32.size : Int) = 4294967296 := rfl
  exact Int.bmod_eq_of_le (by omega) (by omega)

private theorem read_int32_cell (f : Expr.Frame) (base : Addr) (v : Int)
    (hcell : f.memory.cell base = .of .int v) (hv : -2147483648 ≤ v ∧ v < 2147483648) :
    read (f := f) (r := Expr.Region.mk base [] .int Bool.false) = .ok (.integer v) := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  dsimp only
  rw [hcell]
  simp [MemCell.readAs, MemCell.of, narrow_int32 hv, bind, Except.bind, pure, Except.pure]

private theorem assign_int_ok {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame}
    {n : Name} {v : Value} {k : Int}
    (halloc : ctx.allocs = [])
    (hev : Expr.eval f v = .ok (.integer k)) (hrd : Expr.evalReads f v = ∅)
    (hnf : f.fixed.contains n = Bool.false)
    (hold : f.names.lookup n = none ∨ ∃ k' : Int, f.names.lookup n = some (.integer k')) :
    (Exec.stmtFx ctx (.assign (.variable n) v) lib).run f =
      .ok { f with names := (n, .integer k) :: f.names } ∧
    (Exec.stmtFx ctx (.assign (.variable n) v) lib).writes f = ∅ ∧
    (Exec.stmtFx ctx (.assign (.variable n) v) lib).reads f = ∅ := by
  have hnf' : n ∉ f.fixed := by
    intro hm
    have hc : f.fixed.contains n = Bool.true := List.contains_iff_mem.mpr hm
    rw [hnf] at hc; cases hc
  have hfx : Exec.stmtFx ctx (.assign (.variable n) v) lib =
      Exec.stepFx (.assign (.variable n) v) := by
    cases v <;> simp [Exec.stmtFx, halloc]
  rw [hfx]
  refine ⟨?_, ?_, ?_⟩
  · rcases hold with hnone | ⟨k', hsome⟩
    · simp [Exec.stepFx, Expr.step, assign, hev, hnf', hnone, bind, Except.bind, pure, Except.pure]
    · simp [Exec.stepFx, Expr.step, assign, hev, hnf', hsome, bind, Except.bind, pure, Except.pure]
  · simp [Exec.stepFx, Expr.stepWrites]
  · simp [Exec.stepFx, Expr.stepReads, hrd]

/-- Evaluate the initial `out_buf[row, col] = c_buf[cur_rank * 2 + row, col]` store in any
frame whose `names` begin with `cur_rank`, `col`, `row`, and carry `c_buf` and `out_buf`. -/
private theorem k10_init_store_eval (ctx : Worker) (lib : Ops.Library)
    (σ : DistState) (r row col sh : Nat) (v : Int)
    (hrow : row < 2) (hcol : col < 2) (hsh : sh < 3)
    (hv : -2147483648 ≤ v ∧ v < 2147483648)
    (hcell : σ.cell (cAddr r (sh * 4 + row * 2 + col)) = .of .int v)
    (rest : List (Name × Expr.Scalar)) (fixed : List Name)
    (hcb : rest.lookup `c_buf = some (.region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩))
    (hob : rest.lookup `out_buf = some (.region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩)) :
    let f : Expr.Frame :=
      ⟨σ, (`cur_rank, .integer sh) :: (`col, .integer col) :: (`row, .integer row) :: rest,
       fixed, none⟩
    let s : Statement :=
      .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
        (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                        .atIndex (.ident `col)])
    (Exec.stmtFx ctx s lib).run f = .ok { f with memory := σ.putCell (outAddr r (row * 2 + col)) (.of .int v) } ∧
    (Exec.stmtFx ctx s lib).writes f = {outAddr r (row * 2 + col)} ∧
    (Exec.stmtFx ctx s lib).reads f = {cAddr r (sh * 4 + row * 2 + col)} := by
  intro f s
  have hoff : (sh * 2 + row) * 2 + col = sh * 4 + row * 2 + col := by omega
  have haddNat : ((sh : Int) * 2 + (row : Int)).toNat = sh * 2 + row := by omega
  have hselC : (Expr.Region.mk (cAddr r 0) (Expr.denseAxes [6, 2]) .int Bool.false).select
      [.point ((sh : Int) * 2 + (row : Int)), .point (col : Int)] =
      .ok (Expr.Region.mk (cAddr r (sh * 4 + row * 2 + col)) [] .int Bool.false) := by
    have hge1 : (0 : Int) ≤ (sh : Int) * 2 + (row : Int) := by omega
    have hlt1 : (sh : Int) * 2 + (row : Int) < 6 := by omega
    have hge2 : (0 : Int) ≤ (col : Int) := by omega
    have hlt2 : (col : Int) < 2 := by omega
    simp [Expr.Region.select, Expr.denseAxes, cAddr, hge1, hlt1, hge2, hlt2, haddNat, hoff,
      bind, Except.bind, pure, Except.pure]
  have hselO : (Expr.Region.mk (outAddr r 0) (Expr.denseAxes [2, 2]) .int Bool.false).select
      [.point (row : Int), .point (col : Int)] =
      .ok (Expr.Region.mk (outAddr r (row * 2 + col)) [] .int Bool.false) := by
    have hge1 : (0 : Int) ≤ (row : Int) := by omega
    have hlt1 : (row : Int) < 2 := by omega
    have hge2 : (0 : Int) ≤ (col : Int) := by omega
    have hlt2 : (col : Int) < 2 := by omega
    simp [Expr.Region.select, Expr.denseAxes, outAddr, hge1, hlt1, hge2, hlt2,
      bind, Except.bind, pure, Except.pure]
  have hlookCur : f.names.lookup `cur_rank = some (.integer sh) := rfl
  have hlookCol : f.names.lookup `col = some (.integer col) := rfl
  have hlookRow : f.names.lookup `row = some (.integer row) := rfl
  have hlookC : f.names.lookup `c_buf = some (.region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩) := by
    change rest.lookup `c_buf = _; exact hcb
  have hlookO : f.names.lookup `out_buf = some (.region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩) := by
    change rest.lookup `out_buf = _; exact hob
  have hsubsC : Expr.subscripts f
      [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
       .atIndex (.ident `col)] = .ok [.point ((sh : Int) * 2 + (row : Int)), .point (col : Int)] := by
    have heMul := eval_bin_ok rfl (eval_var_ok hlookCur)
      (eval_int_ok (by omega : 2 < 2147483648)) (bin_mul_ok f.floats (sh : Int) 2 (by omega))
    have heAdd := eval_bin_ok rfl heMul (eval_var_ok hlookRow)
      (bin_add_ok f.floats ((sh : Int) * 2) (row : Int) (by omega))
    exact subscripts_cons_atIndex heAdd (subscripts_cons_atIndex (eval_var_ok hlookCol) (subscripts_nil f))
  have hsubsO : Expr.subscripts f [.atIndex (.ident `row), .atIndex (.ident `col)] =
      .ok [.point (row : Int), .point (col : Int)] :=
    subscripts_cons_atIndex (eval_var_ok hlookRow) (subscripts_cons_atIndex (eval_var_ok hlookCol) (subscripts_nil f))
  have hrdC := read_int32_cell f (cAddr r (sh * 4 + row * 2 + col)) v hcell hv
  have heRhs := eval_index_ok hlookC hsubsC hselC hrdC
  have hicO := indexCell_ok hlookO hsubsO hselO
  have hicC := indexCell_ok hlookC hsubsC hselC
  refine ⟨?_, ?_, ?_⟩
  · simp only [s, stmtFx_assign_index, Exec.stepFx, Expr.step, assign, heRhs, lookupView,
      hsubsO, hlookO, hselO, narrow_int32 hv,
      List.isEmpty_nil, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rfl
  · simp only [s, stmtFx_assign_index, Exec.stepFx, Expr.stepWrites, hicO]
  · simp only [s, stmtFx_assign_index, Exec.stepFx, Expr.stepReads, evalReads_index, evalReads_bin,
      evalReads_ident, evalReads_int, indexReads_cons_atIndex, indexReads_nil, hicC,
      Set.empty_union, Set.union_empty]

/-- Evaluate one `out_buf[row, col] = out_buf[row, col] + c_buf[cur_rank * 2 + row, col]` update. -/
private theorem k10_accum_store_eval (ctx : Worker) (lib : Ops.Library)
    (σ : DistState) (r row col sh : Nat) (acc v : Int)
    (hrow : row < 2) (hcol : col < 2) (hsh : sh < 3)
    (hacc : -2147483648 ≤ acc ∧ acc < 2147483648)
    (hv : -2147483648 ≤ v ∧ v < 2147483648)
    (hsum : -2147483648 ≤ acc + v ∧ acc + v < 2147483648)
    (hcellO : σ.cell (outAddr r (row * 2 + col)) = .of .int acc)
    (hcellC : σ.cell (cAddr r (sh * 4 + row * 2 + col)) = .of .int v)
    (rest : List (Name × Expr.Scalar)) (fixed : List Name)
    (hcb : rest.lookup `c_buf = some (.region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩))
    (hob : rest.lookup `out_buf = some (.region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩))
    (hrowL : rest.lookup `row = some (.integer row))
    (hcolL : rest.lookup `col = some (.integer col)) :
    let f : Expr.Frame := ⟨σ, (`cur_rank, .integer sh) :: rest, fixed, none⟩
    let s : Statement :=
      .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
        (.binary .add
          (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
          (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                          .atIndex (.ident `col)]))
    (Exec.stmtFx ctx s lib).run f =
      .ok { f with memory := σ.putCell (outAddr r (row * 2 + col)) (.of .int (acc + v)) } ∧
    (Exec.stmtFx ctx s lib).writes f = {outAddr r (row * 2 + col)} ∧
    (Exec.stmtFx ctx s lib).reads f = {outAddr r (row * 2 + col), cAddr r (sh * 4 + row * 2 + col)} := by
  intro f s
  have hoff : (sh * 2 + row) * 2 + col = sh * 4 + row * 2 + col := by omega
  have haddNat : ((sh : Int) * 2 + (row : Int)).toNat = sh * 2 + row := by omega
  have hselC : (Expr.Region.mk (cAddr r 0) (Expr.denseAxes [6, 2]) .int Bool.false).select
      [.point ((sh : Int) * 2 + (row : Int)), .point (col : Int)] =
      .ok (Expr.Region.mk (cAddr r (sh * 4 + row * 2 + col)) [] .int Bool.false) := by
    have hge1 : (0 : Int) ≤ (sh : Int) * 2 + (row : Int) := by omega
    have hlt1 : (sh : Int) * 2 + (row : Int) < 6 := by omega
    have hge2 : (0 : Int) ≤ (col : Int) := by omega
    have hlt2 : (col : Int) < 2 := by omega
    simp [Expr.Region.select, Expr.denseAxes, cAddr, hge1, hlt1, hge2, hlt2, haddNat, hoff,
      bind, Except.bind, pure, Except.pure]
  have hselO : (Expr.Region.mk (outAddr r 0) (Expr.denseAxes [2, 2]) .int Bool.false).select
      [.point (row : Int), .point (col : Int)] =
      .ok (Expr.Region.mk (outAddr r (row * 2 + col)) [] .int Bool.false) := by
    have hge1 : (0 : Int) ≤ (row : Int) := by omega
    have hlt1 : (row : Int) < 2 := by omega
    have hge2 : (0 : Int) ≤ (col : Int) := by omega
    have hlt2 : (col : Int) < 2 := by omega
    simp [Expr.Region.select, Expr.denseAxes, outAddr, hge1, hlt1, hge2, hlt2,
      bind, Except.bind, pure, Except.pure]
  have hlookCur : f.names.lookup `cur_rank = some (.integer sh) := rfl
  have hlookRow : f.names.lookup `row = some (.integer row) := by change rest.lookup `row = _; exact hrowL
  have hlookCol : f.names.lookup `col = some (.integer col) := by change rest.lookup `col = _; exact hcolL
  have hlookC : f.names.lookup `c_buf = some (.region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩) := by
    change rest.lookup `c_buf = _; exact hcb
  have hlookO : f.names.lookup `out_buf = some (.region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩) := by
    change rest.lookup `out_buf = _; exact hob
  have hsubsC : Expr.subscripts f
      [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
       .atIndex (.ident `col)] = .ok [.point ((sh : Int) * 2 + (row : Int)), .point (col : Int)] := by
    have heMul := eval_bin_ok rfl (eval_var_ok hlookCur)
      (eval_int_ok (by omega : 2 < 2147483648)) (bin_mul_ok f.floats (sh : Int) 2 (by omega))
    have heAdd := eval_bin_ok rfl heMul (eval_var_ok hlookRow)
      (bin_add_ok f.floats ((sh : Int) * 2) (row : Int) (by omega))
    exact subscripts_cons_atIndex heAdd (subscripts_cons_atIndex (eval_var_ok hlookCol) (subscripts_nil f))
  have hsubsO : Expr.subscripts f [.atIndex (.ident `row), .atIndex (.ident `col)] =
      .ok [.point (row : Int), .point (col : Int)] :=
    subscripts_cons_atIndex (eval_var_ok hlookRow) (subscripts_cons_atIndex (eval_var_ok hlookCol) (subscripts_nil f))
  have hrdO := read_int32_cell f (outAddr r (row * 2 + col)) acc hcellO hacc
  have hrdC := read_int32_cell f (cAddr r (sh * 4 + row * 2 + col)) v hcellC hv
  have heO := eval_index_ok hlookO hsubsO hselO hrdO
  have heC := eval_index_ok hlookC hsubsC hselC hrdC
  have heRhs := eval_bin_ok rfl heO heC (bin_add_ok f.floats acc v hsum)
  have hicO := indexCell_ok hlookO hsubsO hselO
  have hicC := indexCell_ok hlookC hsubsC hselC
  refine ⟨?_, ?_, ?_⟩
  · simp only [s, stmtFx_assign_index, Exec.stepFx, Expr.step, assign, heRhs, lookupView,
      hsubsO, hlookO, hselO, narrow_int32 hsum,
      List.isEmpty_nil, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rfl
  · simp only [s, stmtFx_assign_index, Exec.stepFx, Expr.stepWrites, hicO]
  · simp only [s, stmtFx_assign_index, Exec.stepFx, Expr.stepReads, evalReads_bin, evalReads_index,
      evalReads_ident, evalReads_int, indexReads_cons_atIndex, indexReads_nil, hicC, hicO,
      Set.empty_union, Set.union_empty]
    ext x; simp [Set.mem_insert_iff, Set.mem_singleton_iff, or_comm]

private theorem fx_scope_eval (bs : List (Name × Expr.Scalar)) (fx : Fx) (f g0 : Expr.Frame)
    {g : Expr.Frame} {W R : Set Addr}
    (hg0 : { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed } = g0)
    (hrun : fx.run g0 = .ok g) (hwr : fx.writes g0 = W) (hrd : fx.reads g0 = R) :
    (Fx.scope bs fx).run f = .ok { f with memory := g.memory } ∧
    (Fx.scope bs fx).writes f = W ∧
    (Fx.scope bs fx).reads f = R := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [Fx.scope, Exec.iteration, hg0, hrun, bind, Except.bind, pure, Except.pure]
  · simp only [Fx.scope, hg0, hwr]
  · simp only [Fx.scope, hg0, hrd]

private theorem k10_outer_loopPlan (f : Expr.Frame) (tx : Nat) (ht : tx < 2)
    (htxL : f.names.lookup `tx = some (.integer tx))
    (hfix : f.fixed.contains `elem = Bool.false) (body : List Statement) :
    Exec.loopPlan f ⟨.serial, [⟨`elem, .ident `tx, k10TileElems, .integer 2⟩], body⟩ =
      .ok [[(`elem, .integer tx)]] := by
  have h1 : Expr.eval f (.integer 1) = .ok (.integer 1) := eval_int_ok (by omega)
  have h2 : Expr.eval f (.integer 2) = .ok (.integer 2) := eval_int_ok (by omega)
  have hte : Expr.eval f k10TileElems = .ok (.integer 2) :=
    eval_bin_ok rfl h1 h2 (bin_mul_ok f.floats 1 2 (by omega))
  have h2gt : (2 : Int) > 0 := by omega
  have h2ne : ((2 : Int) == 0) = Bool.false := rfl
  have hnatAbs : Int.natAbs 2 = 2 := rfl
  have hstep : ((2 - (tx : Int)).toNat + 2 - 1) / 2 = 1 := by omega
  simp only [Exec.loopPlan, Exec.loopPlanWith, intBound, eval_var_ok htxL, hte, h2,
    h2gt, h2ne, hnatAbs, List.map_cons, List.map_nil, List.all_cons, List.all_nil,
    hfix, Bool.not_false, Bool.and_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
  dsimp only [k10TileElems]
  rw [hstep]
  split
  · split
    · contradiction
    · simp only [List.range_succ, List.range_zero, List.nil_append, List.flatMap_cons,
        List.flatMap_nil, List.append_nil, List.map_cons, List.map_nil, Nat.cast_zero,
        Int.mul_zero, Int.add_zero]
  · rename_i hneg; exact absurd (by simp) hneg

private theorem k10_outer_planReads (f : Expr.Frame) (body : List Statement) :
    Exec.planReads f ⟨.serial, [⟨`elem, .ident `tx, k10TileElems, .integer 2⟩], body⟩ = ∅ := by
  ext q
  simp [Exec.planReads, Exec.loopValues, k10TileElems, evalReads_ident, evalReads_bin, evalReads_int]

private def k10ElemBody (loopEnd : Nat) (curRankExpr : Value) : List Statement :=
  [.assign (.variable `local_m) (.binary .floorDiv (.ident `elem) (.integer 2)),
   .assign (.variable `local_n) (.binary .mod (.ident `elem) (.integer 2)),
   .assign (.variable `row) (.binary .add (.binary .mul (.ident `tile_m) (.integer 1)) (.ident `local_m)),
   .assign (.variable `col) (.binary .add (.binary .mul (.ident `tile_n) (.integer 2)) (.ident `local_n)),
   .assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.integer 3)),
   .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
     (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                     .atIndex (.ident `col)]),
   .loop [`i] `T.serial [.pos (.integer 1), .pos (.integer loopEnd)]
     [.assign (.variable `cur_rank) curRankExpr,
      .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
        (.binary .add
          (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
          (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                          .atIndex (.ident `col)]))]]

private theorem k10_exec_elemBody (ctx : Worker) (halloc : ctx.allocs = []) (lib : Ops.Library) (σ : DistState)
    (r pid tx tm : Nat) (hr : r < 3) (ht : tx < 2) (htm : tm < 2)
    (loopEnd : Nat) (hloop : loopEnd = 2 ∨ loopEnd = 3)
    (curRankExpr : Value) (s1 s2 : Nat) (hs1 : s1 < 3) (hs2 : s2 < 3)
    (hcrEval : ∀ (k : Nat) (f : Expr.Frame),
      f.names.lookup `i = some (.integer k) → f.names.lookup `begin_idx = some (.integer r) →
      (k = 1 → Expr.eval f curRankExpr = .ok (.integer s1) ∧ Expr.evalReads f curRankExpr = ∅) ∧
      (k = 2 → Expr.eval f curRankExpr = .ok (.integer s2) ∧ Expr.evalReads f curRankExpr = ∅))
    (v0 v1 v2 : Int)
    (hv0 : -2^29 ≤ v0 ∧ v0 < 2^29) (hv1 : -2^29 ≤ v1 ∧ v1 < 2^29) (hv2 : -2^29 ≤ v2 ∧ v2 < 2^29)
    (hcell0 : σ.cell (cAddr r (((r + 1) % 3) * 4 + tm * 2 + tx)) = .of .int v0)
    (hcell1 : σ.cell (cAddr r (s1 * 4 + tm * 2 + tx)) = .of .int v1)
    (hcell2 : σ.cell (cAddr r (s2 * 4 + tm * 2 + tx)) = .of .int v2) :
    let f5 : Expr.Frame :=
      ⟨σ,
       (`begin_idx, .integer r) :: (`tile_n, .integer 0) :: (`tile_m, .integer tm) ::
         (`tx, .integer tx) :: (`rank, .integer r) :: (`pid, .integer pid) ::
         (`c_buf, .region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩) ::
         (`out_buf, .region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩) :: [],
       [`c_buf, `out_buf, `pid], none⟩
    let resVal := if loopEnd = 2 then v0 + v1 else v0 + v1 + v2
    (Fx.scope [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib)).run f5 =
      .ok { f5 with memory := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int resVal) } ∧
    (Fx.scope [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib)).writes f5 =
      {outAddr r (tm * 2 + tx)} ∧
    (∀ q ∈ (Fx.scope [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib)).reads f5,
      q = cAddr r (((r + 1) % 3) * 4 + tm * 2 + tx) ∨
      q = cAddr r (s1 * 4 + tm * 2 + tx) ∨
      q = cAddr r (s2 * 4 + tm * 2 + tx) ∨
      q = outAddr r (tm * 2 + tx)) := by
  intro f5 resVal
  let g0 : Expr.Frame := { f5 with names := (`elem, .integer tx) :: f5.names, fixed := `elem :: f5.fixed }
  let g1 : Expr.Frame := { g0 with names := (`local_m, .integer 0) :: g0.names }
  let g2 : Expr.Frame := { g1 with names := (`local_n, .integer tx) :: g1.names }
  let g3 : Expr.Frame := { g2 with names := (`row, .integer tm) :: g2.names }
  let g4 : Expr.Frame := { g3 with names := (`col, .integer tx) :: g3.names }
  let s0 := (r + 1) % 3
  let g5 : Expr.Frame := { g4 with names := (`cur_rank, .integer s0) :: g4.names }
  let σ1 := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int v0)
  let g6 : Expr.Frame := { g5 with memory := σ1 }
  have hg1 : (Exec.stmtFx ctx (.assign (.variable `local_m) (.binary .floorDiv (.ident `elem) (.integer 2))) lib).run g0 = .ok g1 ∧
      (Exec.stmtFx ctx (.assign (.variable `local_m) (.binary .floorDiv (.ident `elem) (.integer 2))) lib).writes g0 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `local_m) (.binary .floorDiv (.ident `elem) (.integer 2))) lib).reads g0 = ∅ := by
    have hel : g0.names.lookup `elem = some (.integer tx) := rfl
    have hd0 : (tx : Int) / 2 = 0 := by omega
    have hbd := bin_fdiv_ok g0.floats (tx : Int) 2 (by omega) (by omega)
    rw [hd0] at hbd
    have he := eval_bin_ok rfl (eval_var_ok hel) (eval_int_ok (by omega : 2 < 2147483648)) hbd
    exact assign_int_ok halloc he (by simp only [evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hg2 : (Exec.stmtFx ctx (.assign (.variable `local_n) (.binary .mod (.ident `elem) (.integer 2))) lib).run g1 = .ok g2 ∧
      (Exec.stmtFx ctx (.assign (.variable `local_n) (.binary .mod (.ident `elem) (.integer 2))) lib).writes g1 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `local_n) (.binary .mod (.ident `elem) (.integer 2))) lib).reads g1 = ∅ := by
    have hel : g1.names.lookup `elem = some (.integer tx) := rfl
    have hmod : (tx : Int) % 2 = (tx : Int) := by omega
    have hbm := bin_mod_ok g1.floats (tx : Int) 2 (by omega) (by omega)
    rw [hmod] at hbm
    have he := eval_bin_ok rfl (eval_var_ok hel) (eval_int_ok (by omega : 2 < 2147483648)) hbm
    exact assign_int_ok halloc he (by simp only [evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hg3 : (Exec.stmtFx ctx (.assign (.variable `row) (.binary .add (.binary .mul (.ident `tile_m) (.integer 1)) (.ident `local_m))) lib).run g2 = .ok g3 ∧
      (Exec.stmtFx ctx (.assign (.variable `row) (.binary .add (.binary .mul (.ident `tile_m) (.integer 1)) (.ident `local_m))) lib).writes g2 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `row) (.binary .add (.binary .mul (.ident `tile_m) (.integer 1)) (.ident `local_m))) lib).reads g2 = ∅ := by
    have htmL : g2.names.lookup `tile_m = some (.integer tm) := rfl
    have hlmL : g2.names.lookup `local_m = some (.integer 0) := rfl
    have hm := eval_bin_ok rfl (eval_var_ok htmL) (eval_int_ok (by omega : 1 < 2147483648))
      (bin_mul_ok g2.floats (tm : Int) 1 (by omega))
    have hval : (tm : Int) * 1 + 0 = (tm : Int) := by omega
    have hba := bin_add_ok g2.floats ((tm : Int) * 1) 0 (by omega)
    rw [hval] at hba
    have he := eval_bin_ok rfl hm (eval_var_ok hlmL) hba
    exact assign_int_ok halloc he (by simp only [evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hg4 : (Exec.stmtFx ctx (.assign (.variable `col) (.binary .add (.binary .mul (.ident `tile_n) (.integer 2)) (.ident `local_n))) lib).run g3 = .ok g4 ∧
      (Exec.stmtFx ctx (.assign (.variable `col) (.binary .add (.binary .mul (.ident `tile_n) (.integer 2)) (.ident `local_n))) lib).writes g3 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `col) (.binary .add (.binary .mul (.ident `tile_n) (.integer 2)) (.ident `local_n))) lib).reads g3 = ∅ := by
    have htnL : g3.names.lookup `tile_n = some (.integer 0) := rfl
    have hlnL : g3.names.lookup `local_n = some (.integer tx) := rfl
    have hm := eval_bin_ok rfl (eval_var_ok htnL) (eval_int_ok (by omega : 2 < 2147483648))
      (bin_mul_ok g3.floats 0 2 (by omega))
    have hval : (0 : Int) * 2 + (tx : Int) = (tx : Int) := by omega
    have hba := bin_add_ok g3.floats (0 * 2) (tx : Int) (by omega)
    rw [hval] at hba
    have he := eval_bin_ok rfl hm (eval_var_ok hlnL) hba
    exact assign_int_ok halloc he (by simp only [evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hg5 : (Exec.stmtFx ctx (.assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.integer 3))) lib).run g4 = .ok g5 ∧
      (Exec.stmtFx ctx (.assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.integer 3))) lib).writes g4 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.integer 3))) lib).reads g4 = ∅ := by
    have hbiL : g4.names.lookup `begin_idx = some (.integer r) := rfl
    have ha := eval_bin_ok rfl (eval_var_ok hbiL) (eval_int_ok (by omega : 1 < 2147483648))
      (bin_add_ok g4.floats (r : Int) 1 (by omega))
    have hval : ((r : Int) + 1) % 3 = (s0 : Int) := by omega
    have hbm := bin_mod_ok g4.floats ((r : Int) + 1) 3 (by omega) (by omega)
    rw [hval] at hbm
    have he := eval_bin_ok rfl ha (eval_int_ok (by omega : 3 < 2147483648)) hbm
    exact assign_int_ok halloc he (by simp only [evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hg6 : (Exec.stmtFx ctx
        (.assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
          (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                          .atIndex (.ident `col)])) lib).run g5 = .ok g6 ∧
      (Exec.stmtFx ctx
        (.assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
          (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                          .atIndex (.ident `col)])) lib).writes g5 = {outAddr r (tm * 2 + tx)} ∧
      (Exec.stmtFx ctx
        (.assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
          (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                          .atIndex (.ident `col)])) lib).reads g5 =
        {cAddr r (s0 * 4 + tm * 2 + tx)} :=
    k10_init_store_eval ctx lib σ r tm tx s0 v0 htm ht (Nat.mod_lt _ (by decide))
      (by omega) hcell0 g2.names g0.fixed rfl rfl
  let innerBody : List Statement :=
    [.assign (.variable `cur_rank) curRankExpr,
     .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
       (.binary .add
         (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
         (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                         .atIndex (.ident `col)]))]
  let innerLoop : Statement :=
    .loop [`i] `T.serial [.pos (.integer 1), .pos (.integer loopEnd)] innerBody
  have hIterStep : ∀ (k sh : Nat) (sMem : DistState) (acc v : Int),
      (k = 1 → sh = s1) → (k = 2 → sh = s2) → (k = 1 ∨ k = 2) → sh < 3 →
      (-2147483648 ≤ acc ∧ acc < 2147483648) →
      (-2147483648 ≤ v ∧ v < 2147483648) →
      (-2147483648 ≤ acc + v ∧ acc + v < 2147483648) →
      sMem.cell (outAddr r (tm * 2 + tx)) = .of .int acc →
      sMem.cell (cAddr r (sh * 4 + tm * 2 + tx)) = .of .int v →
      (Fx.scope [(`i, .integer k)] (Exec.stmtsFx ctx innerBody lib)).run { g5 with memory := sMem } =
        .ok { g5 with memory := sMem.putCell (outAddr r (tm * 2 + tx)) (.of .int (acc + v)) } ∧
      (Fx.scope [(`i, .integer k)] (Exec.stmtsFx ctx innerBody lib)).writes { g5 with memory := sMem } =
        {outAddr r (tm * 2 + tx)} ∧
      (Fx.scope [(`i, .integer k)] (Exec.stmtsFx ctx innerBody lib)).reads { g5 with memory := sMem } =
        {outAddr r (tm * 2 + tx), cAddr r (sh * 4 + tm * 2 + tx)} := by
    intro k sh sMem acc v hk1 hk2 hk12 hsh hacc hv hsum hco hcc
    let hIn0 : Expr.Frame := Expr.Frame.mk sMem ((`i, .integer k) :: g5.names) (`i :: g5.fixed) none
    let hIn1 : Expr.Frame := { hIn0 with names := (`cur_rank, .integer sh) :: hIn0.names }
    have hcr : Expr.eval hIn0 curRankExpr = .ok (.integer sh) ∧ Expr.evalReads hIn0 curRankExpr = ∅ := by
      have hl1 : hIn0.names.lookup `i = some (.integer k) := rfl
      have hl2 : hIn0.names.lookup `begin_idx = some (.integer r) := rfl
      rcases hk12 with rfl | rfl
      · have hsh1 := hk1 rfl; subst hsh1; exact (hcrEval 1 hIn0 hl1 hl2).1 rfl
      · have hsh2 := hk2 rfl; subst hsh2; exact (hcrEval 2 hIn0 hl1 hl2).2 rfl
    have hst1 : (Exec.stmtFx ctx (.assign (.variable `cur_rank) curRankExpr) lib).run hIn0 = .ok hIn1 ∧
        (Exec.stmtFx ctx (.assign (.variable `cur_rank) curRankExpr) lib).writes hIn0 = ∅ ∧
        (Exec.stmtFx ctx (.assign (.variable `cur_rank) curRankExpr) lib).reads hIn0 = ∅ :=
      assign_int_ok halloc hcr.1 hcr.2 rfl (Or.inr ⟨(s0 : Int), rfl⟩)
    have hst2 := k10_accum_store_eval ctx lib sMem r tm tx sh acc v htm ht hsh hacc hv hsum hco hcc
      hIn0.names hIn0.fixed rfl rfl rfl rfl
    have hst2_nil := stmtsFx_cons_eval (ss := []) hst2.1 (by rw [stmtsFx_nil]; rfl)
    have hboth := stmtsFx_cons_eval hst1.1 hst2_nil.1
    refine ⟨?_, ?_, ?_⟩
    · have hg5fl : g5.floats = none := rfl
      have hrun : (Exec.stmtsFx ctx innerBody lib).run
          (Expr.Frame.mk sMem ((`i, .integer k) :: g5.names) (`i :: g5.fixed) none) =
          .ok { hIn1 with memory := sMem.putCell (outAddr r (tm * 2 + tx)) (.of .int (acc + v)) } := hboth.1
      simp only [Fx.scope, Exec.iteration, List.cons_append, List.nil_append,
        List.map_cons, List.map_nil, bind, Except.bind, pure, Except.pure, hg5fl]
      rw [hrun]
    · have hg5fl : g5.floats = none := rfl
      simp only [Fx.scope, innerBody, List.cons_append, List.nil_append, List.map_cons, List.map_nil, hg5fl]
      change (Exec.stmtsFx ctx _ lib).writes hIn0 = _
      rw [hboth.2.1, hst1.2.1, hst2_nil.2.1, hst2.2.1, stmtsFx_nil]
      simp [Fx.ok]
    · have hg5fl : g5.floats = none := rfl
      simp only [Fx.scope, innerBody, List.cons_append, List.nil_append, List.map_cons, List.map_nil, hg5fl]
      change (Exec.stmtsFx ctx _ lib).reads hIn0 = _
      rw [hboth.2.2, hst1.2.2, hst2_nil.2.2, hst2.2.2, stmtsFx_nil]
      simp [Fx.ok]
  have hInner :
      (Exec.stmtFx ctx innerLoop lib).run g6 =
        .ok { g5 with memory := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int resVal) } ∧
      (Exec.stmtFx ctx innerLoop lib).writes g6 = {outAddr r (tm * 2 + tx)} ∧
      (∀ q ∈ (Exec.stmtFx ctx innerLoop lib).reads g6,
        q = cAddr r (s1 * 4 + tm * 2 + tx) ∨ q = cAddr r (s2 * 4 + tm * 2 + tx) ∨
        q = outAddr r (tm * 2 + tx)) := by
    have hσ1_o : σ1.cell (outAddr r (tm * 2 + tx)) = .of .int v0 := by simp [σ1, DistState.putCell]
    have hσ1_c1 : σ1.cell (cAddr r (s1 * 4 + tm * 2 + tx)) = .of .int v1 := by
      rw [DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _)]; exact hcell1
    have hstep1 := hIterStep 1 s1 σ1 v0 v1 (fun _ => rfl) (fun h => by cases h) (Or.inl rfl) hs1
      (by omega) (by omega) (by omega) hσ1_o hσ1_c1
    simp only [Nat.cast_one] at hstep1
    rcases hloop with rfl | rfl
    · have hplan : Exec.loopPlan g6 ⟨.serial, [⟨`i, .integer 1, .integer 2, .integer 1⟩], innerBody⟩ =
          .ok [[(`i, .integer 1)]] := by
        have h1 : Expr.eval g6 (.integer 1) = .ok (.integer 1) := eval_int_ok (by omega)
        have h2 : Expr.eval g6 (.integer 2) = .ok (.integer 2) := eval_int_ok (by omega)
        simp only [Exec.loopPlan, Exec.loopPlanWith, intBound, h1, h2,
          bind, Except.bind, pure, Except.pure]
        rfl
      have hpr : Exec.planReads g6 ⟨.serial, [⟨`i, .integer 1, .integer 2, .integer 1⟩], innerBody⟩ = ∅ := by
        ext q; simp [Exec.planReads, Exec.loopValues, evalReads_int]
      have hform : innerLoop.loopForm =
          .ok ⟨.serial, [⟨`i, .integer 1, .integer 2, .integer 1⟩], innerBody⟩ := rfl
      have hiter1 := fx_seq_eval hstep1.1 (rfl : Fx.ok.run _ = .ok _)
      refine ⟨?_, ?_, ?_⟩
      · simp only [innerLoop, stmtFx_loop, hform, Fx.cond, hplan, bind, Except.bind, Fx.iter]
        change ((Fx.scope [(`i, .integer 1)] (Exec.stmtsFx ctx innerBody lib)).seq Fx.ok).run { g5 with memory := σ1 } = _
        rw [hiter1.1]
        simp [resVal, σ1, putCell_idem]
      · simp only [innerLoop, stmtFx_loop, hform, Fx.cond, hplan, Fx.iter]
        change ((Fx.scope [(`i, .integer 1)] (Exec.stmtsFx ctx innerBody lib)).seq Fx.ok).writes { g5 with memory := σ1 } = _
        rw [hiter1.2.1, hstep1.2.1]; simp [Fx.ok]
      · intro q hq
        simp only [innerLoop, stmtFx_loop, hform, Fx.cond, hplan, hpr, Fx.iter, Set.empty_union] at hq
        change q ∈ ((Fx.scope [(`i, .integer 1)] (Exec.stmtsFx ctx innerBody lib)).seq Fx.ok).reads { g5 with memory := σ1 } at hq
        rw [hiter1.2.2, hstep1.2.2] at hq
        simp only [Fx.ok, Set.union_empty, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
        rcases hq with rfl | rfl
        · exact Or.inr (Or.inr rfl)
        · exact Or.inl rfl
    · let σ2 := σ1.putCell (outAddr r (tm * 2 + tx)) (.of .int (v0 + v1))
      have hσ2_o : σ2.cell (outAddr r (tm * 2 + tx)) = .of .int (v0 + v1) := by
        simp [σ2, DistState.putCell]
      have hσ2_c2 : σ2.cell (cAddr r (s2 * 4 + tm * 2 + tx)) = .of .int v2 := by
        rw [DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _),
          DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _)]
        exact hcell2
      have hstep2 := hIterStep 2 s2 σ2 (v0 + v1) v2 (fun h => by cases h) (fun _ => rfl)
        (Or.inr rfl) hs2 (by omega) (by omega) (by omega) hσ2_o hσ2_c2
      simp only [Nat.cast_ofNat] at hstep2
      have hplan : Exec.loopPlan g6 ⟨.serial, [⟨`i, .integer 1, .integer 3, .integer 1⟩], innerBody⟩ =
          .ok [[(`i, .integer 1)], [(`i, .integer 2)]] := by
        have h1 : Expr.eval g6 (.integer 1) = .ok (.integer 1) := eval_int_ok (by omega)
        have h3 : Expr.eval g6 (.integer 3) = .ok (.integer 3) := eval_int_ok (by omega)
        simp only [Exec.loopPlan, Exec.loopPlanWith, intBound, h1, h3,
          bind, Except.bind, pure, Except.pure]
        rfl
      have hpr : Exec.planReads g6 ⟨.serial, [⟨`i, .integer 1, .integer 3, .integer 1⟩], innerBody⟩ = ∅ := by
        ext q; simp [Exec.planReads, Exec.loopValues, evalReads_int]
      have hform : innerLoop.loopForm =
          .ok ⟨.serial, [⟨`i, .integer 1, .integer 3, .integer 1⟩], innerBody⟩ := rfl
      have hiter2 := fx_seq_eval hstep2.1 (rfl : Fx.ok.run _ = .ok _)
      have hiter1 := fx_seq_eval hstep1.1 hiter2.1
      refine ⟨?_, ?_, ?_⟩
      · simp only [innerLoop, stmtFx_loop, hform, Fx.cond, hplan, bind, Except.bind, Fx.iter]
        change ((Fx.scope [(`i, .integer 1)] (Exec.stmtsFx ctx innerBody lib)).seq
          ((Fx.scope [(`i, .integer 2)] (Exec.stmtsFx ctx innerBody lib)).seq Fx.ok)).run { g5 with memory := σ1 } = _
        rw [hiter1.1]
        simp [resVal, σ2, σ1, putCell_idem]
      · simp only [innerLoop, stmtFx_loop, hform, Fx.cond, hplan, Fx.iter]
        change ((Fx.scope [(`i, .integer 1)] (Exec.stmtsFx ctx innerBody lib)).seq
          ((Fx.scope [(`i, .integer 2)] (Exec.stmtsFx ctx innerBody lib)).seq Fx.ok)).writes { g5 with memory := σ1 } = _
        rw [hiter1.2.1, hiter2.2.1, hstep1.2.1, hstep2.2.1]
        simp [Fx.ok]
      · intro q hq
        simp only [innerLoop, stmtFx_loop, hform, Fx.cond, hplan, hpr, Fx.iter, Set.empty_union] at hq
        change q ∈ ((Fx.scope [(`i, .integer 1)] (Exec.stmtsFx ctx innerBody lib)).seq
          ((Fx.scope [(`i, .integer 2)] (Exec.stmtsFx ctx innerBody lib)).seq Fx.ok)).reads { g5 with memory := σ1 } at hq
        rw [hiter1.2.2, hiter2.2.2, hstep1.2.2, hstep2.2.2] at hq
        simp only [Fx.ok, Set.union_empty, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
        rcases hq with (rfl | rfl) | (rfl | rfl)
        · exact Or.inr (Or.inr rfl)
        · exact Or.inl rfl
        · exact Or.inr (Or.inr rfl)
        · exact Or.inr (Or.inl rfl)
  have helem : k10ElemBody loopEnd curRankExpr =
      [.assign (.variable `local_m) (.binary .floorDiv (.ident `elem) (.integer 2)),
       .assign (.variable `local_n) (.binary .mod (.ident `elem) (.integer 2)),
       .assign (.variable `row) (.binary .add (.binary .mul (.ident `tile_m) (.integer 1)) (.ident `local_m)),
       .assign (.variable `col) (.binary .add (.binary .mul (.ident `tile_n) (.integer 2)) (.ident `local_n)),
       .assign (.variable `cur_rank) (.binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.integer 3)),
       .assign (.index `out_buf [.atIndex (.ident `row), .atIndex (.ident `col)])
         (.index `c_buf [.atIndex (.binary .add (.binary .mul (.ident `cur_rank) (.integer 2)) (.ident `row)),
                         .atIndex (.ident `col)]),
       innerLoop] := rfl
  have he7 := stmtsFx_singleton (W := {outAddr r (tm * 2 + tx)})
    (R := (Exec.stmtFx ctx innerLoop lib).reads g6) ⟨hInner.1, hInner.2.1, rfl⟩
  have he6 := stmtsFx_cons_step hg6 he7
  have he1 := stmtsFx_cons_pure hg1 (stmtsFx_cons_pure hg2
    (stmtsFx_cons_pure hg3 (stmtsFx_cons_pure hg4 (stmtsFx_cons_pure hg5 he6))))
  have hsc := fx_scope_eval [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib) f5 g0
    (W := {outAddr r (tm * 2 + tx)})
    (R := {cAddr r (s0 * 4 + tm * 2 + tx)} ∪ (Exec.stmtFx ctx innerLoop lib).reads g6)
    rfl
    (by rw [helem]; exact he1.1)
    (by rw [helem]; exact he1.2.1.trans (Set.union_self _))
    (by rw [helem]; exact he1.2.2)
  refine ⟨hsc.1, hsc.2.1, fun q hq => ?_⟩
  rw [hsc.2.2] at hq
  rcases hq with h1 | hq
  · rw [Set.mem_singleton_iff] at h1; exact Or.inl h1
  · rcases hInner.2.2 q hq with h | h | h
    · exact Or.inr (Or.inl h)
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr h))

/-- Unified fast evaluator for any K10 template (`k10Spec`, `k10SpecDropIter`, `k10SpecWrongRing`,
`k10SpecCollideTile`) in linear time with zero exponential `simp` expansion. -/
private theorem k10_exec_template (ctx : Worker) (halloc : ctx.allocs = []) (lib : Ops.Library) (σ : DistState)
    (r pid tx tm : Nat) (hr : r < 3) (_hp : pid < 2) (ht : tx < 2) (htm : tm < 2)
    (tileMExpr : Value)
    (htmEval : ∀ (f : Expr.Frame),
      f.names = [(`tx, .integer tx), (`rank, .integer r), (`pid, .integer pid),
        (`c_buf, .region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩),
        (`out_buf, .region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩)] →
      Expr.eval f tileMExpr = .ok (.integer tm) ∧ Expr.evalReads f tileMExpr = ∅)
    (loopEnd : Nat) (hloop : loopEnd = 2 ∨ loopEnd = 3)
    (curRankExpr : Value) (s1 s2 : Nat) (hs1 : s1 < 3) (hs2 : s2 < 3)
    (hcrEval : ∀ (k : Nat) (f : Expr.Frame),
      f.names.lookup `i = some (.integer k) → f.names.lookup `begin_idx = some (.integer r) →
      (k = 1 → Expr.eval f curRankExpr = .ok (.integer s1) ∧ Expr.evalReads f curRankExpr = ∅) ∧
      (k = 2 → Expr.eval f curRankExpr = .ok (.integer s2) ∧ Expr.evalReads f curRankExpr = ∅))
    (v0 v1 v2 : Int)
    (hv0 : -2^29 ≤ v0 ∧ v0 < 2^29) (hv1 : -2^29 ≤ v1 ∧ v1 < 2^29) (hv2 : -2^29 ≤ v2 ∧ v2 < 2^29)
    (hcell0 : σ.cell (cAddr r (((r + 1) % 3) * 4 + tm * 2 + tx)) = .of .int v0)
    (hcell1 : σ.cell (cAddr r (s1 * 4 + tm * 2 + tx)) = .of .int v1)
    (hcell2 : σ.cell (cAddr r (s2 * 4 + tm * 2 + tx)) = .of .int v2) :
    let cur := k10CursorWith r pid (k10CodeTemplate r tx tileMExpr loopEnd curRankExpr)
    let resVal := if loopEnd = 2 then v0 + v1 else v0 + v1 + v2
    (Exec.stmtsFx ctx cur.todo lib).run (cur.frame σ) =
      .ok { cur.frame σ with
            memory := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int resVal)
            names := (`begin_idx, .integer r) :: (`tile_n, .integer 0) ::
              (`tile_m, .integer tm) :: (`tx, .integer tx) :: (`rank, .integer r) ::
              (cur.frame σ).names } ∧
    (Exec.stmtsFx ctx cur.todo lib).writes (cur.frame σ) = {outAddr r (tm * 2 + tx)} ∧
    (∀ q ∈ (Exec.stmtsFx ctx cur.todo lib).reads (cur.frame σ),
      q = cAddr r (((r + 1) % 3) * 4 + tm * 2 + tx) ∨
      q = cAddr r (s1 * 4 + tm * 2 + tx) ∨
      q = cAddr r (s2 * 4 + tm * 2 + tx) ∨
      q = outAddr r (tm * 2 + tx)) := by
  intro cur resVal
  let f1 : Expr.Frame := { cur.frame σ with names := (`rank, .integer r) :: (cur.frame σ).names }
  let f2 : Expr.Frame := { f1 with names := (`tx, .integer tx) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`tile_m, .integer tm) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`tile_n, .integer 0) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`begin_idx, .integer r) :: f4.names }
  have hs1_run : (Exec.stmtFx ctx (.assign (.variable `rank) (.integer r)) lib).run (cur.frame σ) = .ok f1 ∧
      (Exec.stmtFx ctx (.assign (.variable `rank) (.integer r)) lib).writes (cur.frame σ) = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `rank) (.integer r)) lib).reads (cur.frame σ) = ∅ :=
    assign_int_ok halloc (eval_int_ok (by omega)) (evalReads_int (cur.frame σ) r) rfl (Or.inl rfl)
  have hs2_run : (Exec.stmtFx ctx (.assign (.variable `tx) (.integer tx)) lib).run f1 = .ok f2 ∧
      (Exec.stmtFx ctx (.assign (.variable `tx) (.integer tx)) lib).writes f1 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `tx) (.integer tx)) lib).reads f1 = ∅ :=
    assign_int_ok halloc (eval_int_ok (by omega)) (evalReads_int f1 tx) rfl (Or.inl rfl)
  have hs3_run : (Exec.stmtFx ctx (.assign (.variable `tile_m) tileMExpr) lib).run f2 = .ok f3 ∧
      (Exec.stmtFx ctx (.assign (.variable `tile_m) tileMExpr) lib).writes f2 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `tile_m) tileMExpr) lib).reads f2 = ∅ :=
    assign_int_ok halloc (htmEval f2 rfl).1 (htmEval f2 rfl).2 rfl (Or.inl rfl)
  have hs4_run : (Exec.stmtFx ctx (.assign (.variable `tile_n) (.binary .mod (.ident `pid) k10NumTilesN)) lib).run f3 = .ok f4 ∧
      (Exec.stmtFx ctx (.assign (.variable `tile_n) (.binary .mod (.ident `pid) k10NumTilesN)) lib).writes f3 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `tile_n) (.binary .mod (.ident `pid) k10NumTilesN)) lib).reads f3 = ∅ := by
    have hpid : f3.names.lookup `pid = some (.integer pid) := rfl
    have h2 : Expr.eval f3 (.integer 2) = .ok (.integer 2) := eval_int_ok (by omega)
    have hnt := eval_bin_ok rfl h2 h2 (bin_fdiv_ok f3.floats 2 2 (by omega) (by omega))
    have hbm := bin_mod_ok f3.floats (pid : Int) 1 (by omega) (by omega)
    rw [Int.emod_one] at hbm
    have he := eval_bin_ok rfl (eval_var_ok hpid) hnt hbm
    exact assign_int_ok halloc he (by simp only [k10NumTilesN, evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hs5_run : (Exec.stmtFx ctx (.assign (.variable `begin_idx)
        (.binary .mod (.binary .add (.ident `rank) (.integer 0)) (.integer 3))) lib).run f4 = .ok f5 ∧
      (Exec.stmtFx ctx (.assign (.variable `begin_idx)
        (.binary .mod (.binary .add (.ident `rank) (.integer 0)) (.integer 3))) lib).writes f4 = ∅ ∧
      (Exec.stmtFx ctx (.assign (.variable `begin_idx)
        (.binary .mod (.binary .add (.ident `rank) (.integer 0)) (.integer 3))) lib).reads f4 = ∅ := by
    have hrk : f4.names.lookup `rank = some (.integer r) := rfl
    have ha := eval_bin_ok rfl (eval_var_ok hrk) (eval_int_ok (by omega : 0 < 2147483648))
      (bin_add_ok f4.floats (r : Int) 0 (by omega))
    have hrmod : ((r : Int) + 0) % 3 = (r : Int) := by omega
    have hbm := bin_mod_ok f4.floats ((r : Int) + 0) 3 (by omega) (by omega)
    rw [hrmod] at hbm
    have he := eval_bin_ok rfl ha (eval_int_ok (by omega : 3 < 2147483648)) hbm
    exact assign_int_ok halloc he (by simp only [evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]) rfl (Or.inl rfl)
  have hElem := k10_exec_elemBody ctx halloc lib σ r pid tx tm hr ht htm loopEnd hloop
    curRankExpr s1 s2 hs1 hs2 hcrEval v0 v1 v2 hv0 hv1 hv2 hcell0 hcell1 hcell2
  have hf5eq : f5 =
      ⟨σ,
       (`begin_idx, .integer r) :: (`tile_n, .integer 0) :: (`tile_m, .integer tm) ::
         (`tx, .integer tx) :: (`rank, .integer r) :: (`pid, .integer pid) ::
         (`c_buf, .region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩) ::
         (`out_buf, .region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩) :: [],
       [`c_buf, `out_buf, `pid], none⟩ := rfl
  let outerLoop : Statement :=
    .loop [`elem] `T.serial [.pos (.ident `tx), .pos k10TileElems, .pos (.integer 2)] (k10ElemBody loopEnd curRankExpr)
  have hOForm : outerLoop.loopForm =
      .ok ⟨.serial, [⟨`elem, .ident `tx, k10TileElems, .integer 2⟩], k10ElemBody loopEnd curRankExpr⟩ := rfl
  have hOPlan := k10_outer_loopPlan f5 tx ht rfl rfl (k10ElemBody loopEnd curRankExpr)
  have hOPr := k10_outer_planReads f5 (k10ElemBody loopEnd curRankExpr)
  have hElem' :
      (Fx.scope [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib)).run f5 =
        .ok { f5 with memory := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int resVal) } ∧
      (Fx.scope [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib)).writes f5 =
        {outAddr r (tm * 2 + tx)} ∧
      (∀ q ∈ (Fx.scope [(`elem, .integer tx)] (Exec.stmtsFx ctx (k10ElemBody loopEnd curRankExpr) lib)).reads f5,
        q = cAddr r (((r + 1) % 3) * 4 + tm * 2 + tx) ∨
        q = cAddr r (s1 * 4 + tm * 2 + tx) ∨
        q = cAddr r (s2 * 4 + tm * 2 + tx) ∨
        q = outAddr r (tm * 2 + tx)) := by
    rw [hf5eq]; exact hElem
  have hOLoop := stmtFx_loop_single hOForm hOPlan hOPr ⟨hElem'.1, hElem'.2.1, rfl⟩
  have ht6 := stmtsFx_singleton hOLoop
  have ht1 := stmtsFx_cons_pure hs1_run (stmtsFx_cons_pure hs2_run
    (stmtsFx_cons_pure hs3_run (stmtsFx_cons_pure hs4_run (stmtsFx_cons_pure hs5_run ht6))))
  have htodo : cur.todo =
      [.assign (.variable `rank) (.integer r),
       .assign (.variable `tx) (.integer tx),
       .assign (.variable `tile_m) tileMExpr,
       .assign (.variable `tile_n) (.binary .mod (.ident `pid) k10NumTilesN),
       .assign (.variable `begin_idx) (.binary .mod (.binary .add (.ident `rank) (.integer 0)) (.integer 3)),
       outerLoop] := rfl
  have hresEq : { f5 with memory := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int resVal) } =
      { cur.frame σ with
        memory := σ.putCell (outAddr r (tm * 2 + tx)) (.of .int resVal)
        names := (`begin_idx, .integer r) :: (`tile_n, .integer 0) ::
          (`tile_m, .integer tm) :: (`tx, .integer tx) :: (`rank, .integer r) ::
          (cur.frame σ).names } := rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [htodo, ← hresEq]; exact ht1.1
  · rw [htodo]; exact ht1.2.1
  · intro q hq
    rw [htodo, ht1.2.2] at hq
    exact hElem'.2.2 q hq

/-! ## 5. Symbolic `K10Pre`, Segment Evaluation, Safety, Postcondition, and Completion -/

/-- Symbolic 3-rank × 3-shard × 2×2 integer input table. -/
abbrev K10Vals := Fin 3 → Fin 3 → Fin 2 → Fin 2 → Int

/-- Symbolic precondition for the reduced 3-rank K10 instance: arbitrary signed `int32` shard
values bounded by `-2^29 ≤ val r sh row col < 2^29` (no signed 32-bit overflow across 3 additions)
stored in `c_buf`. -/
def K10Pre (val : K10Vals) (init : DistState) : Prop :=
  init.numRanks = 3 ∧
  (∀ r sh : Fin 3, ∀ row col : Fin 2, -2^29 ≤ val r sh row col ∧ val r sh row col < 2^29) ∧
  (∀ r sh : Fin 3, ∀ row col : Fin 2,
    init.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (val r sh row col))

/-- Symbolic K10 postcondition: every `(r, row, col)` in `out_buf` holds the exact 3-shard sum
`∑ sh : Fin 3, val r sh row col`, and every `c_buf` cell is preserved verbatim. -/
def K10Result (val : K10Vals) (init s : DistState) : Prop :=
  (∀ r : Fin 3, ∀ row col : Fin 2,
    s.cell (outAddr r.val (row.val * 2 + col.val)) = .of .int (∑ sh : Fin 3, val r sh row col)) ∧
  (∀ r : Fin 3, ∀ off : Fin 12,
    s.cell (cAddr r.val off.val) = init.cell (cAddr r.val off.val))

private theorem k10_tileM_eval (r pid tx : Nat) (hp : pid < 2) (f : Expr.Frame)
    (hf : f.names = [(`tx, .integer tx), (`rank, .integer r), (`pid, .integer pid),
      (`c_buf, .region ⟨cAddr r 0, Expr.denseAxes [6, 2], .int, Bool.false⟩),
      (`out_buf, .region ⟨outAddr r 0, Expr.denseAxes [2, 2], .int, Bool.false⟩)]) :
    Expr.eval f k10TileMExpr = .ok (.integer pid) ∧ Expr.evalReads f k10TileMExpr = ∅ := by
  have hpid : f.names.lookup `pid = some (.integer pid) := by rw [hf]; rfl
  have h2 : Expr.eval f (.integer 2) = .ok (.integer 2) := eval_int_ok (by omega)
  have hnt := eval_bin_ok rfl h2 h2 (bin_fdiv_ok f.floats 2 2 (by omega) (by omega))
  have hbd := bin_fdiv_ok f.floats (pid : Int) 1 (by omega) (by omega)
  rw [Int.ediv_one] at hbd
  have he := eval_bin_ok rfl (eval_var_ok hpid) hnt hbd
  exact ⟨he, by simp only [k10TileMExpr, k10NumTilesN, evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]⟩

private theorem k10_curRank_eval (r : Nat) (hr : r < 3) (k : Nat) (f : Expr.Frame)
    (hi : f.names.lookup `i = some (.integer k))
    (hb : f.names.lookup `begin_idx = some (.integer r)) :
    (k = 1 → Expr.eval f k10CurRankExpr = .ok (.integer ((r + 2) % 3)) ∧
      Expr.evalReads f k10CurRankExpr = ∅) ∧
    (k = 2 → Expr.eval f k10CurRankExpr = .ok (.integer r) ∧
      Expr.evalReads f k10CurRankExpr = ∅) := by
  have h1e : Expr.eval f (.integer 1) = .ok (.integer 1) := eval_int_ok (by omega)
  have h3e : Expr.eval f (.integer 3) = .ok (.integer 3) := eval_int_ok (by omega)
  have hrd : Expr.evalReads f k10CurRankExpr = ∅ := by
    simp only [k10CurRankExpr, evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]
  constructor
  · rintro rfl
    simp only [Nat.cast_one] at hi
    have ha1 := eval_bin_ok rfl (eval_var_ok hi) (eval_var_ok hb) (bin_add_ok f.floats 1 (r : Int) (by omega))
    have ha2 := eval_bin_ok rfl ha1 h1e (bin_add_ok f.floats (1 + (r : Int)) 1 (by omega))
    have hval : (1 + (r : Int) + 1) % 3 = (((r + 2) % 3 : Nat) : Int) := by omega
    have hbm := bin_mod_ok f.floats (1 + (r : Int) + 1) 3 (by omega) (by omega)
    rw [hval] at hbm
    exact ⟨eval_bin_ok rfl ha2 h3e hbm, hrd⟩
  · rintro rfl
    simp only [Nat.cast_ofNat] at hi
    have ha1 := eval_bin_ok rfl (eval_var_ok hi) (eval_var_ok hb) (bin_add_ok f.floats 2 (r : Int) (by omega))
    have ha2 := eval_bin_ok rfl ha1 h1e (bin_add_ok f.floats (2 + (r : Int)) 1 (by omega))
    have hval : (2 + (r : Int) + 1) % 3 = (r : Int) := by omega
    have hbm := bin_mod_ok f.floats (2 + (r : Int) + 1) 3 (by omega) (by omega)
    rw [hval] at hbm
    exact ⟨eval_bin_ok rfl ha2 h3e hbm, hrd⟩

private theorem k10_start_sitefree (r : Fin 3) (pid tx : Fin 2) :
    Macro.anyNestedList (Cursor.site []) (k10StartCursor r.val pid.val tx.val).todo = Bool.false ∧
    (k10StartCursor r.val pid.val tx.val).code = (k10StartCursor r.val pid.val tx.val).todo ∧
    (k10StartCursor r.val pid.val tx.val).rest = [] := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;> exact ⟨by decide +kernel, rfl, rfl⟩

/-- Exact symbolic evaluation of one thread's single segment in `k10BaseLaunch w`. -/
private theorem k10_segment_eval (w : CellWrites) {val : K10Vals} {σ : DistState}
    (hbnd : ∀ r sh : Fin 3, ∀ row col : Fin 2, -2^29 ≤ val r sh row col ∧ val r sh row col < 2^29)
    (hcbuf : ∀ r sh : Fin 3, ∀ row col : Fin 2,
      σ.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (val r sh row col))
    (r : Fin 3) (pid tx : Fin 2) :
    let seg := ((k10BaseLaunch w).program (k10Actor r.val pid.val tx.val)).segment
      (.ok (k10StartCursor r.val pid.val tx.val))
    let acc := k10RingAccum 3 (by decide) r.val (fun sh => val r sh pid tx)
    seg.run σ = some (σ.putCell (outAddr r.val (pid.val * 2 + tx.val)) (.of .int acc)) ∧
    ((k10BaseLaunch w).program (k10Actor r.val pid.val tx.val)).next
      (.ok (k10StartCursor r.val pid.val tx.val)) σ = .finish ∧
    seg.writes σ = {outAddr r.val (pid.val * 2 + tx.val)} ∧
    (∀ p ∈ seg.reads σ, (∃ sh : Fin 3, p = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
      p = outAddr r.val (pid.val * 2 + tx.val)) := by
  have hprog : (k10BaseLaunch w).program (k10Actor r.val pid.val tx.val) =
      Unroll.program (k10Args r.val pid.val tx.val).worker
        (k10Args r.val pid.val tx.val).signalRegion
        (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
          (k10Args r.val pid.val tx.val).worker.support
          (k10Args r.val pid.val tx.val).worker.rounding k10Plan) := by
    have hth : k10ThreadsOf k10Spec (k10Args r.val pid.val tx.val).threadAgent =
        some (k10Args r.val pid.val tx.val) := by
      rw [k10Args_agent]; exact k10Threads_eq_of k10Args_ofProgram r pid tx
    rw [← k10Args_agent r pid tx]
    exact Scale.Nested.threadLaunchAt_program hth
  have hsf := k10_start_sitefree r pid tx
  have ⟨hrunEq, hwrEq, hrdEq, hnxEq⟩ := unroll_sitefree_eval
    (ctx := (k10Args r.val pid.val tx.val).worker)
    (layout := (k10Args r.val pid.val tx.val).signalRegion)
    (lib := Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
      (k10Args r.val pid.val tx.val).worker.support
      (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
    (p := k10StartCursor r.val pid.val tx.val) rfl rfl rfl hsf.1 hsf.2.1 hsf.2.2
  have hev := k10_exec_template (k10Args r.val pid.val tx.val).worker rfl
    (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
      (k10Args r.val pid.val tx.val).worker.support
      (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
    σ r.val pid.val tx.val pid.val r.isLt pid.isLt tx.isLt pid.isLt
    k10TileMExpr (k10_tileM_eval r.val pid.val tx.val pid.isLt)
    3 (Or.inr rfl) k10CurRankExpr ((r.val + 2) % 3) r.val (Nat.mod_lt _ (by decide)) r.isLt
    (k10_curRank_eval r.val r.isLt)
    (val r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    (val r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    (val r r pid tx)
    (hbnd r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    (hbnd r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    (hbnd r r pid tx)
    (hcbuf r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    (hcbuf r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    (hcbuf r r pid tx)
  have hacc : k10RingAccum 3 (by decide) r.val (fun sh => val r sh pid tx) =
      val r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx +
      val r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx +
      val r r pid tx := by
    fin_cases r <;> rfl
  dsimp only at hev ⊢
  rw [hprog, hrunEq, hnxEq, hwrEq, hrdEq, hacc]
  refine ⟨?_, rfl, hev.2.1, ?_⟩
  · unfold k10StartCursor; rw [hev.1]; rfl
  · intro q hq
    rcases hev.2.2 q hq with rfl | rfl | rfl | rfl
    · exact Or.inl ⟨⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
    · exact Or.inl ⟨⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
    · exact Or.inl ⟨r, rfl⟩
    · exact Or.inr rfl

/-- Reachable-state invariant for `k10BaseLaunch w` from any `K10Pre val init`. -/
private structure K10Inv (val : K10Vals) (init : DistState)
    (s : Config (Except String Scale.Cursor)) : Prop where
  pending_nil : s.pending = []
  trace_nil : s.trace = []
  cbuf_eq : ∀ r sh : Fin 3, ∀ row col : Fin 2,
    s.mem.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (val r sh row col)
  cbuf_pres : ∀ r : Fin 3, ∀ off : Fin 12,
    s.mem.cell (cAddr r.val off.val) = init.cell (cAddr r.val off.val)
  active_pc : ∀ (r : Fin 3) (pid tx : Fin 2),
    s.pc (k10Actor r.val pid.val tx.val) = some (.ready (.ok (k10StartCursor r.val pid.val tx.val))) ∨
    (s.pc (k10Actor r.val pid.val tx.val) = none ∧
      s.mem.cell (outAddr r.val (pid.val * 2 + tx.val)) =
        .of .int (k10RingAccum 3 (by decide) r.val (fun sh => val r sh pid tx)))
  inactive_pc : ∀ a, (∀ (r : Fin 3) (pid tx : Fin 2), a ≠ k10Actor r.val pid.val tx.val) →
    s.pc a = none
  hist_shape : ∀ o ∈ s.history,
    ∃ (r : Fin 3) (pid tx : Fin 2) (rd wr : Set Addr),
      o = .segment (k10Actor r.val pid.val tx.val) rd wr ∧
      wr = {outAddr r.val (pid.val * 2 + tx.val)} ∧
      (∀ p ∈ rd, (∃ sh : Fin 3, p = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
        p = outAddr r.val (pid.val * 2 + tx.val))

private theorem k10Inv_initial (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) :
    K10Inv val init ((k10BaseLaunch w).initial init) where
  pending_nil := rfl
  trace_nil := rfl
  cbuf_eq := hpre.2.2
  cbuf_pres _ _ := rfl
  active_pc r pid tx := Or.inl (by simp [Launch.initial, k10Base_start_active w r pid tx])
  inactive_pc a hne := by
    cases hs : (k10BaseLaunch w).start a with
    | none => simp [Launch.initial, hs]
    | some pc =>
      obtain ⟨r, pid, tx, rfl, _⟩ := k10Base_start_char hs
      exact False.elim (hne r pid tx rfl)
  hist_shape o ho := by simp [Launch.initial] at ho

private theorem k10Inv_pc_active {val : K10Vals} {init : DistState}
    {s : Config (Except String Scale.Cursor)} (hinv : K10Inv val init s)
    {a : Agent} {c : VeriTile.Dist.Cursor (Except String Scale.Cursor)}
    (hpc : s.pc a = some c) :
    ∃ (r : Fin 3) (pid tx : Fin 2), a = k10Actor r.val pid.val tx.val ∧
      c = .ready (.ok (k10StartCursor r.val pid.val tx.val)) := by
  by_cases hex : ∃ (r : Fin 3) (pid tx : Fin 2), a = k10Actor r.val pid.val tx.val
  · obtain ⟨r, pid, tx, rfl⟩ := hex
    rcases hinv.active_pc r pid tx with h | ⟨h, _⟩
    · rw [hpc] at h; cases h; exact ⟨r, pid, tx, rfl, rfl⟩
    · rw [hpc] at h; cases h
  · push Not at hex
    have hn := hinv.inactive_pc a hex
    rw [hpc] at hn; cases hn

private theorem k10Inv_step (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) {s t : Config (Except String Scale.Cursor)} {ch : Choice}
    (hinv : K10Inv val init s) (st : step (k10BaseLaunch w) s ch t) :
    K10Inv val init t := by
  cases st with
  | deliver out => rw [hinv.pending_nil] at out; simp at out
  | fire atPC =>
    obtain ⟨_, _, _, _, hc⟩ := k10Inv_pc_active hinv atPC
    cases hc
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    subst code
    obtain ⟨r, pid, tx, rfl, hcr⟩ := k10Inv_pc_active hinv atPC
    cases hcr
    obtain ⟨hrun, hnext, hwr, hrd⟩ := k10_segment_eval w hpre.2.1 hinv.cbuf_eq r pid tx
    rw [hrun] at success
    cases success
    refine ⟨hinv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?,
        List.filterMap_nil, List.append_nil]
      exact hinv.trace_nil
    · intro r' sh' row' col'
      rw [DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _)]
      exact hinv.cbuf_eq r' sh' row' col'
    · intro r' off'
      rw [DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _)]
      exact hinv.cbuf_pres r' off'
    · intro r' p' t'
      by_cases hba : k10Actor r'.val p'.val t'.val = k10Actor r.val pid.val tx.val
      · have hr' : r' = r := Fin.ext (by
          have := congrArg Agent.rankOf hba; simpa [k10Actor, Agent.rankOf] using this)
        have hp' : p' = pid := Fin.ext (by
          unfold k10Actor at hba; injection hba with hc; injection hc with _ hp; injection hp)
        have ht' : t' = tx := Fin.ext (by
          unfold k10Actor at hba; injection hba)
        subst hr'; subst hp'; subst ht'
        right
        exact ⟨by simp [Function.update_self, hnext, Next.cursor], by simp [DistState.putCell]⟩
      · simp only [Function.update_of_ne hba]
        rcases hinv.active_pc r' p' t' with hpc | ⟨hpc, hcell⟩
        · exact Or.inl hpc
        · right
          refine ⟨hpc, ?_⟩
          have hne : outAddr r'.val (p'.val * 2 + t'.val) ≠
              outAddr r.val (pid.val * 2 + tx.val) := by
            intro heq; rw [outAddr_eq_iff] at heq; apply hba
            have hr' : r'.val = r.val := heq.1
            have hp' : p'.val = pid.val := by omega
            have ht' : t'.val = tx.val := by omega
            simp [k10Actor, hr', hp', ht']
          rw [DistState.cell_putCell_ne _ hne]
          exact hcell
    · intro b hne
      simp only [Function.update_of_ne (hne r pid tx)]
      exact hinv.inactive_pc b hne
    · intro o ho
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hinv.hist_shape o ho
      · exact ⟨r, pid, tx, _, _, rfl, hwr, hrd⟩

private theorem k10Inv_run (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) {cs f}
    (run : Run (k10BaseLaunch w) ((k10BaseLaunch w).initial init) cs f) :
    K10Inv val init f := by
  suffices ∀ s, K10Inv val init s → ∀ {cs f}, Run (k10BaseLaunch w) s cs f → K10Inv val init f from
    this _ (k10Inv_initial w hpre) run
  intro s hs cs f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (k10Inv_step w hpre hs st)

private theorem k10_base_rosters (w : CellWrites) :
    ∀ s sched f, Run (k10BaseLaunch w) ((k10BaseLaunch w).initial s) sched f →
      RosterDiscipline (k10BaseLaunch w) f.trace := by
  let R : Agent → Except String Scale.Cursor → Prop := fun a pc =>
    ∃ (r : Fin 3) (pid tx : Fin 2), a = k10Actor r.val pid.val tx.val ∧
      pc = .ok (k10StartCursor r.val pid.val tx.val)
  have hnx : ∀ a pc σ, R a pc → ((k10BaseLaunch w).program a).next pc σ = .finish := by
    rintro a pc σ ⟨r, pid, tx, rfl, rfl⟩
    have hth : k10ThreadsOf k10Spec (k10Args r.val pid.val tx.val).threadAgent =
        some (k10Args r.val pid.val tx.val) := by
      rw [k10Args_agent]; exact k10Threads_eq_of k10Args_ofProgram r pid tx
    have hprog : (k10BaseLaunch w).program (k10Actor r.val pid.val tx.val) =
        Unroll.program (k10Args r.val pid.val tx.val).worker
          (k10Args r.val pid.val tx.val).signalRegion
          (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
            (k10Args r.val pid.val tx.val).worker.support
            (k10Args r.val pid.val tx.val).worker.rounding k10Plan) := by
      rw [← k10Args_agent r pid tx]; exact Scale.Nested.threadLaunchAt_program hth
    have hsf := k10_start_sitefree r pid tx
    rw [hprog]
    exact (unroll_sitefree_eval
      (ctx := (k10Args r.val pid.val tx.val).worker)
      (layout := (k10Args r.val pid.val tx.val).signalRegion)
      (lib := Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
        (k10Args r.val pid.val tx.val).worker.support
        (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
      (p := k10StartCursor r.val pid.val tx.val) rfl rfl rfl hsf.1 hsf.2.1 hsf.2.2).2.2.2 σ
  refine Launch.BarrierFreeWithin.rosters (R := R) ⟨?_, ?_⟩ ?_
  · intro a pc hs; exact k10Base_start_char hs
  · intro a pc σ h t k hr hem
    rw [hnx a pc σ hr] at hem; cases hem
  · intro x ⟨a, pc, σ, h, t, k, hr, hem, _⟩
    rw [hnx a pc σ hr] at hem; cases hem

/-- **Headline `SoundLaunch` theorem for K10** on the shared `Nested.threadLaunchAt` +
`ReachWrap.wrapLaunch` front end. -/
theorem k10_soundLaunch (w : CellWrites) : SoundLaunch (k10Launch w) :=
  wrap_soundLaunch_ownActor
    nestedLaunch_nextLocal
    (unroll_footprints (k10_unrollStarts w))
    (fun a c hs hcta => by
      obtain ⟨pc, hst⟩ := Option.isSome_iff_exists.mp hs
      obtain ⟨r, pid, tx, rfl, rfl⟩ := k10Base_start_char hst
      cases hcta; rfl)
    (fun a h t k hr => (unroll_groups (k10_unrollStarts w) a h t k hr).1)
    (unroll_ownActor (k10_unrollStarts w))
    (k10_base_rosters w)

private theorem k10_base_drf (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) : DRF (k10BaseLaunch w) init := by
  intro cs f run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, _, hnhb⟩
  have hinv := k10Inv_run w hpre run
  obtain ⟨r1, p1, t1, rd1, wr1, rfl, hwr1, hrd1⟩ := hinv.hist_shape x (List.mem_of_getElem? hi)
  obtain ⟨r2, p2, t2, rd2, wr2, rfl, hwr2, hrd2⟩ := hinv.hist_shape y (List.mem_of_getElem? hj)
  have hsame : k10Actor r1.val p1.val t1.val = k10Actor r2.val p2.val t2.val := by
    have hacc_char : ∀ {r : Fin 3} {pid tx : Fin 2} {rd wr : Set Addr} {k : AccessKind} {m : Dist.Mode},
        wr = {outAddr r.val (pid.val * 2 + tx.val)} →
        (∀ q ∈ rd, (∃ sh : Fin 3, q = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
          q = outAddr r.val (pid.val * 2 + tx.val)) →
        (Occurrence.segment (k10Actor r.val pid.val tx.val) rd wr).access p k m →
        (k.writes = Bool.true → p = outAddr r.val (pid.val * 2 + tx.val)) ∧
        ((∃ sh : Fin 3, p = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
          p = outAddr r.val (pid.val * 2 + tx.val)) := by
      intro r pid tx rd wr k m hweq hreq ha
      cases k <;> cases m <;> simp only [Occurrence.access] at ha
      · exact ⟨(fun h => by cases h), hreq p ha⟩
      · rw [hweq, Set.mem_singleton_iff] at ha
        exact ⟨fun _ => ha, Or.inr ha⟩
    have hc1 := hacc_char hwr1 hrd1 hacc1
    have hc2 := hacc_char hwr2 hrd2 hacc2
    have hmatch : outAddr r1.val (p1.val * 2 + t1.val) = outAddr r2.val (p2.val * 2 + t2.val) := by
      rcases hwr with hw1 | hw2
      · have hp1 := hc1.1 hw1
        rcases hc2.2 with ⟨sh2, hp2⟩ | hp2
        · exact False.elim (cAddr_ne_outAddr _ _ _ _ (hp2.symm.trans hp1))
        · exact hp1.symm.trans hp2
      · have hp2 := hc2.1 hw2
        rcases hc1.2 with ⟨sh1, hp1⟩ | hp1
        · exact False.elim (cAddr_ne_outAddr _ _ _ _ (hp1.symm.trans hp2))
        · exact hp1.symm.trans hp2
    rw [outAddr_eq_iff] at hmatch
    have hr : r1.val = r2.val := hmatch.1
    have hp : p1.val = p2.val := by omega
    have ht : t1.val = t2.val := by omega
    simp [k10Actor, hr, hp, ht]
  exact hnhb (.single ⟨_, _, hi, hj, hij, Or.inl ⟨k10Actor r1.val p1.val t1.val, rfl,
    by simp [Occurrence.program?, hsame]⟩⟩)

/-- K10 is race-free across ALL reachable prefixes and ALL schedules (`DRF`), symbolically over
all `K10Pre val init` with real S4 read and write footprints. -/
theorem k10_drf (w : CellWrites) {val : K10Vals} {init : DistState} (hpre : K10Pre val init) :
    DRF (k10Launch w) init :=
  wrap_drf (k10_base_drf w hpre)

private theorem not_inFlight_nil (p : Addr) : ¬ InFlight [] p := by
  rintro ⟨t, hp, _⟩
  simp [Transfer.pending] at hp

private theorem k10_base_no_fault (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) {cs f}
    (run : Run (k10BaseLaunch w) ((k10BaseLaunch w).initial init) cs f) :
    ¬ Fault (k10BaseLaunch w) f := by
  have hinv := k10Inv_run w hpre run
  rintro (⟨a, c, hpc, hns, _⟩ | ⟨o, ho, _⟩)
  · obtain ⟨r, pid, tx, rfl, rfl⟩ := k10Inv_pc_active hinv hpc
    obtain ⟨hrun, _, hwr, hrd⟩ := k10_segment_eval w hpre.2.1 hinv.cbuf_eq r pid tx
    have hacc : ∀ p ∈ (((k10BaseLaunch w).program (k10Actor r.val pid.val tx.val)).segment
          (.ok (k10StartCursor r.val pid.val tx.val))).reads f.mem ∪
        (((k10BaseLaunch w).program (k10Actor r.val pid.val tx.val)).segment
          (.ok (k10StartCursor r.val pid.val tx.val))).writes f.mem,
        AccessibleAt (k10BaseLaunch w).symm (k10Actor r.val pid.val tx.val) p ∧ ¬ InFlight f.trace p := by
      intro p hp
      refine ⟨?_, by rw [hinv.trace_nil]; exact not_inFlight_nil p⟩
      rcases hp with hpr | hpw
      · rcases hrd p hpr with ⟨sh, rfl⟩ | rfl
        · exact ⟨trivial, Or.inl rfl⟩
        · exact ⟨trivial, Or.inl rfl⟩
      · rw [hwr, Set.mem_singleton_iff] at hpw; subst hpw
        exact ⟨trivial, Or.inl rfl⟩
    have hown : (((k10BaseLaunch w).program (k10Actor r.val pid.val tx.val)).segment
        (.ok (k10StartCursor r.val pid.val tx.val))).agent = k10Actor r.val pid.val tx.val := by
      have hth : k10ThreadsOf k10Spec (k10Args r.val pid.val tx.val).threadAgent =
          some (k10Args r.val pid.val tx.val) := by
        rw [k10Args_agent]; exact k10Threads_eq_of k10Args_ofProgram r pid tx
      rw [← k10Args_agent r pid tx, k10BaseLaunch, k10BaseLaunchOf,
        Scale.Nested.threadLaunchAt_program hth]
      rfl
    exact hns ⟨_, .segment hpc rfl hown hacc hrun⟩
  · rw [hinv.pending_nil] at ho; cases ho

/-- K10 is fault-free across ALL reachable prefixes and ALL schedules (`NoFault`), symbolically
over all `K10Pre val init`. -/
theorem k10_no_fault (w : CellWrites) {val : K10Vals} {init : DistState} (hpre : K10Pre val init)
    {cs f} (run : Run (k10Launch w) ((k10Launch w).initial init) cs f) :
    ¬ Fault (k10Launch w) f :=
  wrap_not_fault (fun _ _ r => k10_base_no_fault w hpre r) cs f run

private theorem k10_base_post (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) {cs f}
    (run : Run (k10BaseLaunch w) ((k10BaseLaunch w).initial init) cs f) (done : Complete f) :
    K10Result val init f.mem := by
  have hinv := k10Inv_run w hpre run
  refine ⟨fun r row col => ?_, hinv.cbuf_pres⟩
  have hdone := done.1 (k10Actor r.val row.val col.val)
  rcases hinv.active_pc r row col with hpc | ⟨_, hcell⟩
  · rw [hdone] at hpc; cases hpc
  · rw [hcell, k10_ringAccum_eq_sum 3 (by decide) r.val (fun sh => val r sh row col)]

/-- K10 all-schedules postcondition: on every completed run of the shared `Nested.threadLaunchAt` +
`ReachWrap.wrapLaunch` launch from any symbolic `K10Pre val init`, every output cell holds the exact
3-shard sum `∑ sh : Fin 3, val r sh row col` (linked to `k10_ringAccum_eq_sum`) and every `c_buf`
cell is preserved verbatim. -/
theorem k10_post (w : CellWrites) {val : K10Vals} {init : DistState} (hpre : K10Pre val init)
    {cs f} (run : Run (k10Launch w) ((k10Launch w).initial init) cs f) (done : Complete f) :
    K10Result val init f.mem := by
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k10BaseLaunch w) init) run
  have hmem : f.mem = f'.mem := congrArg Machine.mem hR.1
  rw [hmem]
  exact k10_base_post w hpre run' (wrap_complete hR done)

private def k10AllCoords : List (Fin 3 × Fin 2 × Fin 2) :=
  [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
   (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
   (2, 0, 0), (2, 0, 1), (2, 1, 0), (2, 1, 1)]

private theorem k10AllCoords_nodup : k10AllCoords.Nodup := by decide

private theorem k10AllCoords_mem (r : Fin 3) (pid tx : Fin 2) : (r, pid, tx) ∈ k10AllCoords := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;> decide

/-- Reusable completion runner for any K10-shaped launch whose 12 actors write disjoint `outAddr`
cells and read only `c_buf` and their own `outAddr`. -/
private theorem k10_complete_of_eval {p : Program} {w : CellWrites}
    {val : K10Vals} {init : DistState}
    {cursorOf : Nat → Nat → Nat → Scale.Cursor}
    {valOf : Fin 3 → Fin 2 → Fin 2 → Int}
    (hof : ∀ (r : Fin 3) (pid tx : Fin 2), k10ArgsOf p r.val pid.val tx.val = some (k10Args r.val pid.val tx.val))
    (huni : ThreadReturn.uniformCheck (k10KernelBody p) = .ok ())
    (hstart : ∀ (r : Fin 3) (pid tx : Fin 2),
      (k10BaseLaunchOf p w).start (k10Actor r.val pid.val tx.val) =
        some (.ok (cursorOf r.val pid.val tx.val)))
    (hcbInit : ∀ r sh : Fin 3, ∀ row col : Fin 2,
      init.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (val r sh row col))
    (heval : ∀ {σ : DistState},
      (∀ r sh : Fin 3, ∀ row col : Fin 2,
        σ.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (val r sh row col)) →
      ∀ (r : Fin 3) (pid tx : Fin 2),
        let seg := ((k10BaseLaunchOf p w).program (k10Actor r.val pid.val tx.val)).segment
          (.ok (cursorOf r.val pid.val tx.val))
        seg.run σ = some (σ.putCell (outAddr r.val (pid.val * 2 + tx.val)) (.of .int (valOf r pid tx))) ∧
        ((k10BaseLaunchOf p w).program (k10Actor r.val pid.val tx.val)).next
          (.ok (cursorOf r.val pid.val tx.val)) σ = .finish ∧
        seg.writes σ = {outAddr r.val (pid.val * 2 + tx.val)} ∧
        (∀ q ∈ seg.reads σ, (∃ sh : Fin 3, q = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
          q = outAddr r.val (pid.val * 2 + tx.val))) :
    ∃ cs f, Run (k10BaseLaunchOf p w) ((k10BaseLaunchOf p w).initial init) cs f ∧
      Complete f ∧ f.mem.cell (outAddr 0 0) = .of .int (valOf 0 0 0) := by
  have hgo : ∀ (l : List (Fin 3 × Fin 2 × Fin 2)) (s : Config (Except String Scale.Cursor)),
      l.Nodup → s.trace = [] →
      (∀ r' sh' : Fin 3, ∀ row' col' : Fin 2,
        s.mem.cell (cAddr r'.val (sh'.val * 4 + row'.val * 2 + col'.val)) = .of .int (val r' sh' row' col')) →
      (∀ x ∈ l, s.pc (k10Actor x.1.val x.2.1.val x.2.2.val) =
        some (.ready (.ok (cursorOf x.1.val x.2.1.val x.2.2.val)))) →
      ∃ cs t, Run (k10BaseLaunchOf p w) s cs t ∧ t.pending = s.pending ∧
        (∀ x ∈ l, t.pc (k10Actor x.1.val x.2.1.val x.2.2.val) = none ∧
          t.mem.cell (outAddr x.1.val (x.2.1.val * 2 + x.2.2.val)) = .of .int (valOf x.1 x.2.1 x.2.2)) ∧
        (∀ a, (∀ x ∈ l, a ≠ k10Actor x.1.val x.2.1.val x.2.2.val) → t.pc a = s.pc a) ∧
        (∀ q, (∀ x ∈ l, q ≠ outAddr x.1.val (x.2.1.val * 2 + x.2.2.val)) → t.mem.cell q = s.mem.cell q) := by
    intro l
    induction l with
    | nil =>
      intro s _ _ _ _
      exact ⟨[], s, .nil _, rfl, (fun _ h => by cases h), fun _ _ => rfl, fun _ _ => rfl⟩
    | cons x xs ih =>
      intro s hnd htr hcb hpc
      rw [List.nodup_cons] at hnd
      obtain ⟨hrun, hnext, hwr, hrd⟩ := heval hcb x.1 x.2.1 x.2.2
      have hacc : ∀ q ∈ (((k10BaseLaunchOf p w).program (k10Actor x.1.val x.2.1.val x.2.2.val)).segment
            (.ok (cursorOf x.1.val x.2.1.val x.2.2.val))).reads s.mem ∪
          (((k10BaseLaunchOf p w).program (k10Actor x.1.val x.2.1.val x.2.2.val)).segment
            (.ok (cursorOf x.1.val x.2.1.val x.2.2.val))).writes s.mem,
          AccessibleAt (k10BaseLaunchOf p w).symm (k10Actor x.1.val x.2.1.val x.2.2.val) q ∧
            ¬ InFlight s.trace q := by
        intro q hq
        refine ⟨?_, by rw [htr]; exact not_inFlight_nil q⟩
        rcases hq with hqr | hqw
        · rcases hrd q hqr with ⟨sh, rfl⟩ | rfl
          · exact ⟨trivial, Or.inl rfl⟩
          · exact ⟨trivial, Or.inl rfl⟩
        · rw [hwr, Set.mem_singleton_iff] at hqw; subst hqw; exact ⟨trivial, Or.inl rfl⟩
      have hown : (((k10BaseLaunchOf p w).program (k10Actor x.1.val x.2.1.val x.2.2.val)).segment
          (.ok (cursorOf x.1.val x.2.1.val x.2.2.val))).agent =
          k10Actor x.1.val x.2.1.val x.2.2.val := by
        have hth : k10ThreadsOf p (k10Args x.1.val x.2.1.val x.2.2.val).threadAgent =
            some (k10Args x.1.val x.2.1.val x.2.2.val) := by
          rw [k10Args_agent]; exact k10Threads_eq_of hof x.1 x.2.1 x.2.2
        rw [← k10Args_agent x.1 x.2.1 x.2.2, k10BaseLaunchOf,
          Scale.Nested.threadLaunchAt_program hth]
        rfl
      let st1 := step.segment (hpc x (List.mem_cons_self ..)) rfl hown hacc hrun
      let t1 : Config (Except String Scale.Cursor) :=
        { mem := s.mem.putCell (outAddr x.1.val (x.2.1.val * 2 + x.2.2.val))
            (.of .int (valOf x.1 x.2.1 x.2.2))
          history := s.history ++ [.segment (k10Actor x.1.val x.2.1.val x.2.2.val)
            ((((k10BaseLaunchOf p w).program (k10Actor x.1.val x.2.1.val x.2.2.val)).segment
              (.ok (cursorOf x.1.val x.2.1.val x.2.2.val))).reads s.mem)
            ((((k10BaseLaunchOf p w).program (k10Actor x.1.val x.2.1.val x.2.2.val)).segment
              (.ok (cursorOf x.1.val x.2.1.val x.2.2.val))).writes s.mem)]
          pending := s.pending
          pc := Function.update s.pc (k10Actor x.1.val x.2.1.val x.2.2.val)
            (((k10BaseLaunchOf p w).program (k10Actor x.1.val x.2.1.val x.2.2.val)).next
              (.ok (cursorOf x.1.val x.2.1.val x.2.2.val)) s.mem).cursor }
      have htr1 : t1.trace = [] := by
        simp only [t1, Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?,
          List.filterMap_nil, List.append_nil]; exact htr
      have hactNe : ∀ y ∈ xs, k10Actor y.1.val y.2.1.val y.2.2.val ≠
          k10Actor x.1.val x.2.1.val x.2.2.val := by
        intro y hy heq; apply hnd.1
        have h1 : y.1 = x.1 := Fin.ext (by
          have := congrArg Agent.rankOf heq; simpa [k10Actor, Agent.rankOf] using this)
        have h2 : y.2.1 = x.2.1 := Fin.ext (by
          unfold k10Actor at heq; injection heq with hc; injection hc with _ hp; injection hp)
        have h3 : y.2.2 = x.2.2 := Fin.ext (by unfold k10Actor at heq; injection heq)
        rcases x with ⟨x1, x2, x3⟩; rcases y with ⟨y1, y2, y3⟩; simp_all
      have houtNe : ∀ y ∈ xs, outAddr y.1.val (y.2.1.val * 2 + y.2.2.val) ≠
          outAddr x.1.val (x.2.1.val * 2 + x.2.2.val) := by
        intro y hy heq; rw [outAddr_eq_iff] at heq; apply hactNe y hy
        have h1 : y.1.val = x.1.val := heq.1
        have h2 : y.2.1.val = x.2.1.val := by omega
        have h3 : y.2.2.val = x.2.2.val := by omega
        simp [k10Actor, h1, h2, h3]
      obtain ⟨cs2, t2, r2, hp2, hdone2, hkeep2, hcell2⟩ := ih t1 hnd.2 htr1
        (fun r' sh' row' col' => by
          simp only [t1]; rw [DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _)]
          exact hcb r' sh' row' col')
        (fun y hy => by
          simp only [t1, Function.update_of_ne (hactNe y hy)]; exact hpc y (List.mem_cons_of_mem _ hy))
      refine ⟨_, t2, .cons st1 r2, hp2, ?_, ?_, ?_⟩
      · intro y hy
        rcases List.mem_cons.mp hy with rfl | hy
        · refine ⟨?_, ?_⟩
          · rw [hkeep2 _ (fun z hz => (hactNe z hz).symm)]
            simp [t1, Function.update_self, hnext, Next.cursor]
          · rw [hcell2 _ (fun z hz => (houtNe z hz).symm)]; simp [t1, DistState.putCell]
        · exact hdone2 y hy
      · intro a ha
        rw [hkeep2 a (fun z hz => ha z (List.mem_cons_of_mem _ hz))]
        simp only [t1, Function.update_of_ne (ha x (List.mem_cons_self ..))]
      · intro q hq
        rw [hcell2 q (fun z hz => hq z (List.mem_cons_of_mem _ hz))]
        simp only [t1, DistState.cell_putCell_ne _ (hq x (List.mem_cons_self ..))]
  obtain ⟨cs, f, run, hpend, hdone, hkeep, _⟩ :=
    hgo k10AllCoords ((k10BaseLaunchOf p w).initial init) k10AllCoords_nodup rfl hcbInit
      (fun x _ => by simp [Launch.initial, hstart x.1 x.2.1 x.2.2])
  have hcomp : Complete f := by
    refine ⟨fun a => ?_, by rw [hpend]; intro o ho; cases ho⟩
    by_cases hex : ∃ (r : Fin 3) (pid tx : Fin 2), a = k10Actor r.val pid.val tx.val
    · obtain ⟨r, pid, tx, rfl⟩ := hex
      exact (hdone (r, pid, tx) (k10AllCoords_mem r pid tx)).1
    · push Not at hex
      rw [hkeep a (fun x _ => hex x.1 x.2.1 x.2.2)]
      simp only [Launch.initial]
      cases hs : (k10BaseLaunchOf p w).start a with
      | none => rfl
      | some pc =>
        simp only [k10BaseLaunchOf, Scale.Nested.threadLaunchAt, huni, Option.map_eq_some_iff] at hs
        obtain ⟨args, hth, _⟩ := hs
        obtain ⟨r, pid, tx, rfl, _⟩ := k10Threads_char_of hof hth
        exact False.elim (hex r pid tx rfl)
  exact ⟨cs, f, run, hcomp, (hdone (0, 0, 0) (k10AllCoords_mem 0 0 0)).2⟩

/-- **Main K10 S4 Correctness Theorem:** The shared `Nested.threadLaunchAt` + `ReachWrap.wrapLaunch`
launch (`k10Launch w`, directly from `References.K10RingReduce.program`) satisfies `ImplementsAll`
against symbolic `K10Result val init` and `Completes` for every `CellWrites` and every `K10Pre val init`. -/
theorem k10_implementsAll_completes (w : CellWrites) {val : K10Vals} {init : DistState}
    (hpre : K10Pre val init) :
    ImplementsAll (k10Launch w) init (fun f => K10Result val init f.mem) ∧
    Completes (k10Launch w) init := by
  obtain ⟨cs, f, run, hcomp, _⟩ := k10_complete_of_eval
    (p := k10Spec) (w := w) (val := val) (init := init)
    (cursorOf := k10StartCursor)
    (valOf := fun r pid tx => k10RingAccum 3 (by decide) r.val (fun sh => val r sh pid tx))
    k10Args_ofProgram k10Body_uniform (k10Base_start_active w) hpre.2.2
    (fun hcb r pid tx => k10_segment_eval w hpre.2.1 hcb r pid tx)
  have hbase_comp : Completes (k10BaseLaunch w) init :=
    ⟨cs, f, run, hcomp, k10_base_drf w hpre cs f run⟩
  exact ⟨wrap_implementsAll_mem (k10_soundLaunch w) (k10_base_drf w hpre)
           (fun _ _ r => k10_base_no_fault w hpre r) (fun _ _ r d => k10_base_post w hpre r d),
         wrap_completes hbase_comp⟩

/-! ## 6. Concrete Zero-Binder Non-Vacuity Witness -/

/-- Distinct per-rank, per-shard, per-coordinate pre-gathered `c_buf` values (36 distinct
positive integers across 3 ranks × 3 shards × 2 rows × 2 cols). -/
def k10CellVal (r shard row col : Nat) : Int :=
  Int.ofNat (100 * (r + 1) + 10 * (shard + 1) + 3 * row + col + 1)

def k10WitnessVals : K10Vals :=
  fun r sh row col => k10CellVal r.val sh.val row.val col.val

/-- Concrete pre-gathered initial state (`out_buf` zeroed, `c_buf` populated with `k10CellVal`). -/
def k10InitState : DistState where
  numRanks := 3
  context := (k10EmptyState 3).context
  cell p :=
    match p.space with
    | .global r =>
      if r < 3 ∧ p.region = ⟨(`c_buf).toString⟩ ∧ p.offset < 12 then
        let shard := p.offset / 4
        let rem := p.offset % 4
        .of .int (k10CellVal r shard (rem / 2) (rem % 2))
      else .of .int 0
    | _ => .of .int 0

theorem k10_initState_pre : K10Pre k10WitnessVals k10InitState := by
  refine ⟨rfl, fun r sh row col => ?_, fun r sh row col => ?_⟩
  · fin_cases r <;> fin_cases sh <;> fin_cases row <;> fin_cases col <;> decide
  · fin_cases r <;> fin_cases sh <;> fin_cases row <;> fin_cases col <;>
      simp [k10InitState, cAddr, k10WitnessVals]

theorem k10_initial_not_result : ¬ K10Result k10WitnessVals k10InitState k10InitState := by
  intro h
  have h00 : k10InitState.cell (outAddr 0 0) =
      .of .int (∑ sh : Fin 3, k10WitnessVals 0 sh 0 0) := h.1 0 0 0
  simp only [k10InitState, outAddr, c_ne_out.symm, Fin.sum_univ_three, k10WitnessVals, k10CellVal,
    false_and, and_false, ↓reduceIte] at h00
  have hne : MemCell.of .int 0 ≠ MemCell.of .int (Int.ofNat 111 + Int.ofNat 121 + Int.ofNat 131) := by
    intro heq; simp [MemCell.of] at heq
  exact hne h00

/-- Concrete 3-rank non-vacuity witness on 36 distinct int32 shard inputs:
initial state fails `K10Result`, and `k10Launch` completes race-free with exact cyclic sums. -/
theorem k10_concrete_witness :
    ¬ K10Result k10WitnessVals k10InitState k10InitState ∧
    ∃ cs f, Run (k10Launch k10StdCells) ((k10Launch k10StdCells).initial k10InitState) cs f ∧
      Complete f ∧ ¬ DataRace (k10Launch k10StdCells) f.history ∧
      K10Result k10WitnessVals k10InitState f.mem := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k10_implementsAll_completes k10StdCells k10_initState_pre
  exact ⟨k10_initial_not_result, cs, f, run, done, hnr, hpost cs f run done⟩

/-! ## 7. Single-Change AST Negative Controls Directly on `K10RingReduce.program` -/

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

private theorem k10SpecDropIter_accepted : k10SpecDropIter.accepted = Bool.true := by decide +kernel
private theorem k10SpecWrongRing_accepted : k10SpecWrongRing.accepted = Bool.true := by decide +kernel
private theorem k10SpecCollideTile_accepted : k10SpecCollideTile.accepted = Bool.true := by decide +kernel

private theorem k10DropArgs_ofProgram (r : Fin 3) (pid tx : Fin 2) :
    k10ArgsOf k10SpecDropIter r.val pid.val tx.val = some (k10Args r.val pid.val tx.val) := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;>
    (dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Fin.val_zero, Fin.val_one, Fin.val_two];
     unfold k10ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
     simp only [k10SpecDropIter_accepted]; rfl)

private theorem k10WrongArgs_ofProgram (r : Fin 3) (pid tx : Fin 2) :
    k10ArgsOf k10SpecWrongRing r.val pid.val tx.val = some (k10Args r.val pid.val tx.val) := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;>
    (dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Fin.val_zero, Fin.val_one, Fin.val_two];
     unfold k10ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
     simp only [k10SpecWrongRing_accepted]; rfl)

private theorem k10CollideArgs_ofProgram (r : Fin 3) (pid tx : Fin 2) :
    k10ArgsOf k10SpecCollideTile r.val pid.val tx.val = some (k10Args r.val pid.val tx.val) := by
  fin_cases r <;> fin_cases pid <;> fin_cases tx <;>
    (dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Fin.val_zero, Fin.val_one, Fin.val_two];
     unfold k10ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
     simp only [k10SpecCollideTile_accepted]; rfl)

def k10DropStartCursor (r pid tx : Nat) : Scale.Cursor :=
  k10CursorWith r pid (k10CodeTemplate r tx k10TileMExpr 2 k10CurRankExpr)

def k10WrongCurRankExpr : Value :=
  .binary .mod (.binary .add (.ident `i) (.ident `begin_idx)) (.integer 3)

def k10WrongStartCursor (r pid tx : Nat) : Scale.Cursor :=
  k10CursorWith r pid (k10CodeTemplate r tx k10TileMExpr 3 k10WrongCurRankExpr)

def k10CollideStartCursor (r pid tx : Nat) : Scale.Cursor :=
  k10CursorWith r pid (k10CodeTemplate r tx (.integer 0) 3 k10CurRankExpr)

private theorem k10DropStartCursor_eq (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).initialCursor (k10EmptyState 3) (k10KernelBody k10SpecDropIter) [] =
      .ok (k10DropStartCursor r.val pid.val tx.val) :=
  k10_initialCursor_of_rest r pid tx _ (by decide +kernel)

private theorem k10WrongStartCursor_eq (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).initialCursor (k10EmptyState 3) (k10KernelBody k10SpecWrongRing) [] =
      .ok (k10WrongStartCursor r.val pid.val tx.val) :=
  k10_initialCursor_of_rest r pid tx _ (by decide +kernel)

private theorem k10CollideStartCursor_eq (r : Fin 3) (pid tx : Fin 2) :
    (k10Args r.val pid.val tx.val).initialCursor (k10EmptyState 3) (k10KernelBody k10SpecCollideTile) [] =
      .ok (k10CollideStartCursor r.val pid.val tx.val) :=
  k10_initialCursor_of_rest r pid tx _ (by decide +kernel)

private theorem k10_wrong_curRank_eval (r : Nat) (hr : r < 3) (k : Nat) (f : Expr.Frame)
    (hi : f.names.lookup `i = some (.integer k))
    (hb : f.names.lookup `begin_idx = some (.integer r)) :
    (k = 1 → Expr.eval f k10WrongCurRankExpr = .ok (.integer ((r + 1) % 3)) ∧
      Expr.evalReads f k10WrongCurRankExpr = ∅) ∧
    (k = 2 → Expr.eval f k10WrongCurRankExpr = .ok (.integer ((r + 2) % 3)) ∧
      Expr.evalReads f k10WrongCurRankExpr = ∅) := by
  have h3 : Expr.eval f (.integer 3) = .ok (.integer 3) := eval_int_ok (by omega)
  have hrd : Expr.evalReads f k10WrongCurRankExpr = ∅ := by
    simp only [k10WrongCurRankExpr, evalReads_bin, evalReads_ident, evalReads_int, Set.empty_union]
  constructor
  · rintro rfl
    simp only [Nat.cast_one] at hi
    have ha := eval_bin_ok rfl (eval_var_ok hi) (eval_var_ok hb) (bin_add_ok f.floats 1 (r : Int) (by omega))
    have hval : (1 + (r : Int)) % 3 = (((r + 1) % 3 : Nat) : Int) := by omega
    have hbm := bin_mod_ok f.floats (1 + (r : Int)) 3 (by omega) (by omega)
    rw [hval] at hbm
    exact ⟨eval_bin_ok rfl ha h3 hbm, hrd⟩
  · rintro rfl
    simp only [Nat.cast_ofNat] at hi
    have ha := eval_bin_ok rfl (eval_var_ok hi) (eval_var_ok hb) (bin_add_ok f.floats 2 (r : Int) (by omega))
    have hval : (2 + (r : Int)) % 3 = (((r + 2) % 3 : Nat) : Int) := by omega
    have hbm := bin_mod_ok f.floats (2 + (r : Int)) 3 (by omega) (by omega)
    rw [hval] at hbm
    exact ⟨eval_bin_ok rfl ha h3 hbm, hrd⟩

/-- **Negative Control 1 (dropped ring iteration `T.serial(1, 3)` → `T.serial(1, 2)`):**
Completes on the shared `Nested.threadLaunchAt` + `ReachWrap.wrapLaunch` launch with
`out_buf[0, 0] = 252 ≠ 363`, refuting `ImplementsAll` against `K10Result`. -/
theorem k10_neg_dropped_iter (w : CellWrites) :
    ¬ ImplementsAll (k10LaunchOf k10SpecDropIter w) k10InitState
      (fun f => K10Result k10WitnessVals k10InitState f.mem) := by
  intro himp
  have huni : ThreadReturn.uniformCheck (k10KernelBody k10SpecDropIter) = .ok () := by decide +kernel
  have hstart : ∀ (r : Fin 3) (pid tx : Fin 2),
      (k10BaseLaunchOf k10SpecDropIter w).start (k10Actor r.val pid.val tx.val) =
        some (.ok (k10DropStartCursor r.val pid.val tx.val)) :=
    k10Base_start_active_of k10DropArgs_ofProgram huni
      (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel) (by decide +kernel)
      k10DropStartCursor_eq w
  have heval : ∀ {σ : DistState},
      (∀ r sh : Fin 3, ∀ row col : Fin 2,
        σ.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (k10WitnessVals r sh row col)) →
      ∀ (r : Fin 3) (pid tx : Fin 2),
        let seg := ((k10BaseLaunchOf k10SpecDropIter w).program (k10Actor r.val pid.val tx.val)).segment
          (.ok (k10DropStartCursor r.val pid.val tx.val))
        let expV := k10CellVal r.val ((r.val + 1) % 3) pid.val tx.val +
          k10CellVal r.val ((r.val + 2) % 3) pid.val tx.val
        seg.run σ = some (σ.putCell (outAddr r.val (pid.val * 2 + tx.val)) (.of .int expV)) ∧
        ((k10BaseLaunchOf k10SpecDropIter w).program (k10Actor r.val pid.val tx.val)).next
          (.ok (k10DropStartCursor r.val pid.val tx.val)) σ = .finish ∧
        seg.writes σ = {outAddr r.val (pid.val * 2 + tx.val)} ∧
        (∀ q ∈ seg.reads σ, (∃ sh : Fin 3, q = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
          q = outAddr r.val (pid.val * 2 + tx.val)) := by
    intro σ hcb r pid tx
    have hth : k10ThreadsOf k10SpecDropIter (k10Args r.val pid.val tx.val).threadAgent =
        some (k10Args r.val pid.val tx.val) := by
      rw [k10Args_agent]; exact k10Threads_eq_of k10DropArgs_ofProgram r pid tx
    have hprog : (k10BaseLaunchOf k10SpecDropIter w).program (k10Actor r.val pid.val tx.val) =
        Unroll.program (k10Args r.val pid.val tx.val).worker (k10Args r.val pid.val tx.val).signalRegion
          (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
            (k10Args r.val pid.val tx.val).worker.support
            (k10Args r.val pid.val tx.val).worker.rounding k10Plan) := by
      rw [← k10Args_agent r pid tx]; exact Scale.Nested.threadLaunchAt_program hth
    have hsf : Macro.anyNestedList (Cursor.site []) (k10DropStartCursor r.val pid.val tx.val).todo = Bool.false ∧
        (k10DropStartCursor r.val pid.val tx.val).code = (k10DropStartCursor r.val pid.val tx.val).todo ∧
        (k10DropStartCursor r.val pid.val tx.val).rest = [] := by
      fin_cases r <;> fin_cases pid <;> fin_cases tx <;> exact ⟨by decide +kernel, rfl, rfl⟩
    have ⟨hrunEq, hwrEq, hrdEq, hnxEq⟩ := unroll_sitefree_eval
      (ctx := (k10Args r.val pid.val tx.val).worker)
      (layout := (k10Args r.val pid.val tx.val).signalRegion)
      (lib := Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
        (k10Args r.val pid.val tx.val).worker.support
        (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
      (p := k10DropStartCursor r.val pid.val tx.val) rfl rfl rfl hsf.1 hsf.2.1 hsf.2.2
    have hev := k10_exec_template (k10Args r.val pid.val tx.val).worker rfl
      (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
        (k10Args r.val pid.val tx.val).worker.support
        (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
      σ r.val pid.val tx.val pid.val r.isLt pid.isLt tx.isLt pid.isLt
      k10TileMExpr (k10_tileM_eval r.val pid.val tx.val pid.isLt)
      2 (Or.inl rfl) k10CurRankExpr ((r.val + 2) % 3) r.val (Nat.mod_lt _ (by decide)) r.isLt
      (k10_curRank_eval r.val r.isLt)
      (k10WitnessVals r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10WitnessVals r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10WitnessVals r r pid tx)
      (k10_initState_pre.2.1 r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10_initState_pre.2.1 r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10_initState_pre.2.1 r r pid tx)
      (hcb r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (hcb r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (hcb r r pid tx)
    dsimp only at hev ⊢
    rw [hprog, hrunEq, hnxEq, hwrEq, hrdEq]
    refine ⟨?_, rfl, hev.2.1, ?_⟩
    · unfold k10DropStartCursor; rw [hev.1]; rfl
    · intro q hq
      rcases hev.2.2 q hq with rfl | rfl | rfl | rfl
      · exact Or.inl ⟨⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
      · exact Or.inl ⟨⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
      · exact Or.inl ⟨r, rfl⟩
      · exact Or.inr rfl
  obtain ⟨cs, f', run', done', hval⟩ := k10_complete_of_eval
    (p := k10SpecDropIter) (w := w) (val := k10WitnessVals) (init := k10InitState)
    (cursorOf := k10DropStartCursor)
    (valOf := fun r pid tx =>
      k10CellVal r.val ((r.val + 1) % 3) pid.val tx.val +
      k10CellVal r.val ((r.val + 2) % 3) pid.val tx.val)
    k10DropArgs_ofProgram huni hstart k10_initState_pre.2.2 heval
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial (k10BaseLaunchOf k10SpecDropIter w) run'
  have hres : f.mem.cell (outAddr 0 0) = .of .int (∑ sh : Fin 3, k10WitnessVals 0 sh 0 0) :=
    (himp.2 cs f run (wrap_complete_rev hR done')).1 0 0 0
  rw [show f.mem = f'.mem from congrArg Machine.mem hR.1, hval] at hres
  simp only [Fin.sum_univ_three, k10WitnessVals, k10CellVal, Fin.val_zero, Fin.val_one, Fin.val_two] at hres
  simp [MemCell.of] at hres

/-- **Negative Control 2 (off-by-one ring index `(i + begin_idx + 1) % 3` → `(i + begin_idx) % 3`):**
Double-counts shard 1 and omits shard 0 on rank 0, completing on the shared launch with
`out_buf[0, 0] = 373 ≠ 363` and refuting `ImplementsAll` against `K10Result`. -/
theorem k10_neg_wrong_ring_index (w : CellWrites) :
    ¬ ImplementsAll (k10LaunchOf k10SpecWrongRing w) k10InitState
      (fun f => K10Result k10WitnessVals k10InitState f.mem) := by
  intro himp
  have huni : ThreadReturn.uniformCheck (k10KernelBody k10SpecWrongRing) = .ok () := by decide +kernel
  have hstart : ∀ (r : Fin 3) (pid tx : Fin 2),
      (k10BaseLaunchOf k10SpecWrongRing w).start (k10Actor r.val pid.val tx.val) =
        some (.ok (k10WrongStartCursor r.val pid.val tx.val)) :=
    k10Base_start_active_of k10WrongArgs_ofProgram huni
      (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel) (by decide +kernel)
      k10WrongStartCursor_eq w
  have heval : ∀ {σ : DistState},
      (∀ r sh : Fin 3, ∀ row col : Fin 2,
        σ.cell (cAddr r.val (sh.val * 4 + row.val * 2 + col.val)) = .of .int (k10WitnessVals r sh row col)) →
      ∀ (r : Fin 3) (pid tx : Fin 2),
        let seg := ((k10BaseLaunchOf k10SpecWrongRing w).program (k10Actor r.val pid.val tx.val)).segment
          (.ok (k10WrongStartCursor r.val pid.val tx.val))
        let expV := k10CellVal r.val ((r.val + 1) % 3) pid.val tx.val +
          k10CellVal r.val ((r.val + 1) % 3) pid.val tx.val +
          k10CellVal r.val ((r.val + 2) % 3) pid.val tx.val
        seg.run σ = some (σ.putCell (outAddr r.val (pid.val * 2 + tx.val)) (.of .int expV)) ∧
        ((k10BaseLaunchOf k10SpecWrongRing w).program (k10Actor r.val pid.val tx.val)).next
          (.ok (k10WrongStartCursor r.val pid.val tx.val)) σ = .finish ∧
        seg.writes σ = {outAddr r.val (pid.val * 2 + tx.val)} ∧
        (∀ q ∈ seg.reads σ, (∃ sh : Fin 3, q = cAddr r.val (sh.val * 4 + pid.val * 2 + tx.val)) ∨
          q = outAddr r.val (pid.val * 2 + tx.val)) := by
    intro σ hcb r pid tx
    have hth : k10ThreadsOf k10SpecWrongRing (k10Args r.val pid.val tx.val).threadAgent =
        some (k10Args r.val pid.val tx.val) := by
      rw [k10Args_agent]; exact k10Threads_eq_of k10WrongArgs_ofProgram r pid tx
    have hprog : (k10BaseLaunchOf k10SpecWrongRing w).program (k10Actor r.val pid.val tx.val) =
        Unroll.program (k10Args r.val pid.val tx.val).worker (k10Args r.val pid.val tx.val).signalRegion
          (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
            (k10Args r.val pid.val tx.val).worker.support
            (k10Args r.val pid.val tx.val).worker.rounding k10Plan) := by
      rw [← k10Args_agent r pid tx]; exact Scale.Nested.threadLaunchAt_program hth
    have hsf : Macro.anyNestedList (Cursor.site []) (k10WrongStartCursor r.val pid.val tx.val).todo = Bool.false ∧
        (k10WrongStartCursor r.val pid.val tx.val).code = (k10WrongStartCursor r.val pid.val tx.val).todo ∧
        (k10WrongStartCursor r.val pid.val tx.val).rest = [] := by
      fin_cases r <;> fin_cases pid <;> fin_cases tx <;> exact ⟨by decide +kernel, rfl, rfl⟩
    have ⟨hrunEq, hwrEq, hrdEq, hnxEq⟩ := unroll_sitefree_eval
      (ctx := (k10Args r.val pid.val tx.val).worker)
      (layout := (k10Args r.val pid.val tx.val).signalRegion)
      (lib := Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
        (k10Args r.val pid.val tx.val).worker.support
        (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
      (p := k10WrongStartCursor r.val pid.val tx.val) rfl rfl rfl hsf.1 hsf.2.1 hsf.2.2
    have hev := k10_exec_template (k10Args r.val pid.val tx.val).worker rfl
      (Ops.threadLibraryAt (k10Args r.val pid.val tx.val).worker.mode
        (k10Args r.val pid.val tx.val).worker.support
        (k10Args r.val pid.val tx.val).worker.rounding k10Plan)
      σ r.val pid.val tx.val pid.val r.isLt pid.isLt tx.isLt pid.isLt
      k10TileMExpr (k10_tileM_eval r.val pid.val tx.val pid.isLt)
      3 (Or.inr rfl) k10WrongCurRankExpr ((r.val + 1) % 3) ((r.val + 2) % 3)
      (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
      (k10_wrong_curRank_eval r.val r.isLt)
      (k10WitnessVals r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10WitnessVals r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10WitnessVals r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10_initState_pre.2.1 r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10_initState_pre.2.1 r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (k10_initState_pre.2.1 r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (hcb r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (hcb r ⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
      (hcb r ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩ pid tx)
    dsimp only at hev ⊢
    rw [hprog, hrunEq, hnxEq, hwrEq, hrdEq]
    refine ⟨?_, rfl, hev.2.1, ?_⟩
    · unfold k10WrongStartCursor; rw [hev.1]; rfl
    · intro q hq
      rcases hev.2.2 q hq with rfl | rfl | rfl | rfl
      · exact Or.inl ⟨⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
      · exact Or.inl ⟨⟨(r.val + 1) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
      · exact Or.inl ⟨⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩, rfl⟩
      · exact Or.inr rfl
  obtain ⟨cs, f', run', done', hval⟩ := k10_complete_of_eval
    (p := k10SpecWrongRing) (w := w) (val := k10WitnessVals) (init := k10InitState)
    (cursorOf := k10WrongStartCursor)
    (valOf := fun r pid tx =>
      k10CellVal r.val ((r.val + 1) % 3) pid.val tx.val +
      k10CellVal r.val ((r.val + 1) % 3) pid.val tx.val +
      k10CellVal r.val ((r.val + 2) % 3) pid.val tx.val)
    k10WrongArgs_ofProgram huni hstart k10_initState_pre.2.2 heval
  obtain ⟨f, run, hR⟩ := wrap_run_rev_initial (k10BaseLaunchOf k10SpecWrongRing w) run'
  have hres : f.mem.cell (outAddr 0 0) = .of .int (∑ sh : Fin 3, k10WitnessVals 0 sh 0 0) :=
    (himp.2 cs f run (wrap_complete_rev hR done')).1 0 0 0
  rw [show f.mem = f'.mem from congrArg Machine.mem hR.1, hval] at hres
  simp only [Fin.sum_univ_three, k10WitnessVals, k10CellVal, Fin.val_zero, Fin.val_one, Fin.val_two] at hres
  simp [MemCell.of] at hres

private theorem k10_collide_eval_actor (w : CellWrites) {σ : DistState}
    (hcbuf : ∀ sh : Fin 3, σ.cell (cAddr 0 (sh.val * 4)) = .of .int (k10WitnessVals 0 sh 0 0))
    (pid : Fin 2) :
    let seg := ((k10BaseLaunchOf k10SpecCollideTile w).program (k10Actor 0 pid.val 0)).segment
      (.ok (k10CollideStartCursor 0 pid.val 0))
    seg.run σ = some (σ.putCell (outAddr 0 0)
      (.of .int (k10CellVal 0 1 0 0 + k10CellVal 0 2 0 0 + k10CellVal 0 0 0 0))) ∧
    seg.writes σ = {outAddr 0 0} ∧
    (∀ q ∈ seg.reads σ, (∃ sh : Fin 3, q = cAddr 0 (sh.val * 4)) ∨ q = outAddr 0 0) := by
  have hag : (k10Args 0 pid.val 0).threadAgent = k10Actor 0 pid.val 0 := by
    simpa [Fin.val_zero] using k10Args_agent 0 pid 0
  have hth : k10ThreadsOf k10SpecCollideTile (k10Args 0 pid.val 0).threadAgent =
      some (k10Args 0 pid.val 0) := by
    rw [hag]; simpa [Fin.val_zero] using k10Threads_eq_of k10CollideArgs_ofProgram 0 pid 0
  have hprog : (k10BaseLaunchOf k10SpecCollideTile w).program (k10Actor 0 pid.val 0) =
      Unroll.program (k10Args 0 pid.val 0).worker (k10Args 0 pid.val 0).signalRegion
        (Ops.threadLibraryAt (k10Args 0 pid.val 0).worker.mode
          (k10Args 0 pid.val 0).worker.support
          (k10Args 0 pid.val 0).worker.rounding k10Plan) := by
    rw [← hag]; exact Scale.Nested.threadLaunchAt_program hth
  have hsf : Macro.anyNestedList (Cursor.site []) (k10CollideStartCursor 0 pid.val 0).todo = Bool.false ∧
      (k10CollideStartCursor 0 pid.val 0).code = (k10CollideStartCursor 0 pid.val 0).todo ∧
      (k10CollideStartCursor 0 pid.val 0).rest = [] := by
    fin_cases pid <;> exact ⟨by decide +kernel, rfl, rfl⟩
  have ⟨hrunEq, hwrEq, hrdEq, _⟩ := unroll_sitefree_eval
    (ctx := (k10Args 0 pid.val 0).worker)
    (layout := (k10Args 0 pid.val 0).signalRegion)
    (lib := Ops.threadLibraryAt (k10Args 0 pid.val 0).worker.mode
      (k10Args 0 pid.val 0).worker.support
      (k10Args 0 pid.val 0).worker.rounding k10Plan)
    (p := k10CollideStartCursor 0 pid.val 0) rfl rfl rfl hsf.1 hsf.2.1 hsf.2.2
  have hev := k10_exec_template (k10Args 0 pid.val 0).worker rfl
    (Ops.threadLibraryAt (k10Args 0 pid.val 0).worker.mode
      (k10Args 0 pid.val 0).worker.support
      (k10Args 0 pid.val 0).worker.rounding k10Plan)
    σ 0 pid.val 0 0 (by decide) pid.isLt (by decide) (by decide)
    (.integer 0) (fun _ _ => ⟨eval_int_ok (by omega : 0 < 2147483648), rfl⟩)
    3 (Or.inr rfl) k10CurRankExpr 2 0 (by decide) (by decide)
    (k10_curRank_eval 0 (by decide))
    (k10WitnessVals 0 1 0 0) (k10WitnessVals 0 2 0 0) (k10WitnessVals 0 0 0 0)
    (k10_initState_pre.2.1 0 1 0 0) (k10_initState_pre.2.1 0 2 0 0) (k10_initState_pre.2.1 0 0 0 0)
    (hcbuf 1) (hcbuf 2) (hcbuf 0)
  dsimp only at hev ⊢
  rw [hprog, hrunEq, hwrEq, hrdEq]
  refine ⟨?_, hev.2.1, ?_⟩
  · unfold k10CollideStartCursor; rw [hev.1]; rfl
  · intro q hq
    rcases hev.2.2 q hq with rfl | rfl | rfl | rfl
    · exact Or.inl ⟨1, rfl⟩
    · exact Or.inl ⟨2, rfl⟩
    · exact Or.inl ⟨0, rfl⟩
    · exact Or.inr rfl

/-- **Negative Control 3 (row-tile collision `tile_m = pid // 1` → `tile_m = 0`):**
CTA 0 and CTA 1 on rank 0 both write `out_buf[0, 0]` in `.segment` occurrences on the shared
`Nested.threadLaunchAt` + `ReachWrap.wrapLaunch` launch, yielding a reachable S4 `DataRace`
(`¬ DRF`). -/
theorem k10_neg_tile_collision_race (w : CellWrites) :
    ¬ DRF (k10LaunchOf k10SpecCollideTile w) k10InitState := by
  intro hdrf
  have huni : ThreadReturn.uniformCheck (k10KernelBody k10SpecCollideTile) = .ok () := by decide +kernel
  have hstart : ∀ (r : Fin 3) (pid tx : Fin 2),
      (k10BaseLaunchOf k10SpecCollideTile w).start (k10Actor r.val pid.val tx.val) =
        some (.ok (k10CollideStartCursor r.val pid.val tx.val)) :=
    k10Base_start_active_of k10CollideArgs_ofProgram huni
      (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel) (by decide +kernel)
      k10CollideStartCursor_eq w
  let L := k10BaseLaunchOf k10SpecCollideTile w
  let s0 := L.initial k10InitState
  let a0 := k10Actor 0 0 0
  let a1 := k10Actor 0 1 0
  have hne01 : a1 ≠ a0 := by decide
  have hcb0 : ∀ sh : Fin 3, s0.mem.cell (cAddr 0 (sh.val * 4)) = .of .int (k10WitnessVals 0 sh 0 0) :=
    fun sh => k10_initState_pre.2.2 0 sh 0 0
  obtain ⟨hrun0, hwr0, hrd0⟩ := k10_collide_eval_actor w hcb0 0
  simp only [Fin.val_zero] at hrun0 hwr0 hrd0
  have hpc0 : s0.pc a0 = some (.ready (.ok (k10CollideStartCursor 0 0 0))) := by
    have hs := hstart 0 0 0
    simp only [Fin.val_zero] at hs
    simp only [s0, Launch.initial, L, a0, hs, Option.map_some]
  have hown0 : ((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).agent = a0 := by
    have hag : (k10Args 0 0 0).threadAgent = a0 := by simpa [a0, Fin.val_zero] using k10Args_agent 0 0 0
    have hth : k10ThreadsOf k10SpecCollideTile (k10Args 0 0 0).threadAgent = some (k10Args 0 0 0) := by
      rw [hag]; simpa [a0, Fin.val_zero] using k10Threads_eq_of k10CollideArgs_ofProgram 0 0 0
    rw [← hag]; simp only [L, k10BaseLaunchOf, Scale.Nested.threadLaunchAt_program hth]; rfl
  have hacc0 : ∀ q ∈ ((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).reads s0.mem ∪
        ((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).writes s0.mem,
      AccessibleAt L.symm a0 q ∧ ¬ InFlight s0.trace q := by
    intro q hq
    refine ⟨?_, not_inFlight_nil q⟩
    rcases hq with hqr | hqw
    · rcases hrd0 q hqr with ⟨sh, rfl⟩ | rfl <;> exact ⟨trivial, Or.inl rfl⟩
    · change q ∈ (((k10BaseLaunchOf k10SpecCollideTile w).program (k10Actor 0 0 0)).segment
        (.ok (k10CollideStartCursor 0 0 0))).writes s0.mem at hqw
      rw [hwr0, Set.mem_singleton_iff] at hqw; subst hqw; exact ⟨trivial, Or.inl rfl⟩
  let st1 := step.segment hpc0 rfl hown0 hacc0 hrun0
  let s1 : Config (Except String Scale.Cursor) :=
    { mem := s0.mem.putCell (outAddr 0 0)
        (.of .int (k10CellVal 0 1 0 0 + k10CellVal 0 2 0 0 + k10CellVal 0 0 0 0))
      history := [.segment a0
        (((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).reads s0.mem)
        (((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).writes s0.mem)]
      pending := []
      pc := Function.update s0.pc a0 ((L.program a0).next (.ok (k10CollideStartCursor 0 0 0)) s0.mem).cursor }
  have hcb1 : ∀ sh : Fin 3, s1.mem.cell (cAddr 0 (sh.val * 4)) = .of .int (k10WitnessVals 0 sh 0 0) := by
    intro sh; simp only [s1, DistState.cell_putCell_ne _ (cAddr_ne_outAddr _ _ _ _)]; exact hcb0 sh
  obtain ⟨hrun1, hwr1, hrd1⟩ := k10_collide_eval_actor w hcb1 1
  simp only [Fin.val_one] at hrun1 hwr1 hrd1
  have hpc1 : s1.pc a1 = some (.ready (.ok (k10CollideStartCursor 0 1 0))) := by
    have hs := hstart 0 1 0
    simp only [Fin.val_zero, Fin.val_one] at hs
    simp only [s1, Function.update_of_ne hne01, s0, Launch.initial, L, a1, hs, Option.map_some]
  have hown1 : ((L.program a1).segment (.ok (k10CollideStartCursor 0 1 0))).agent = a1 := by
    have hag : (k10Args 0 1 0).threadAgent = a1 := by
      simpa [a1, Fin.val_zero, Fin.val_one] using k10Args_agent 0 1 0
    have hth : k10ThreadsOf k10SpecCollideTile (k10Args 0 1 0).threadAgent = some (k10Args 0 1 0) := by
      rw [hag]; simpa [a1, Fin.val_zero, Fin.val_one] using k10Threads_eq_of k10CollideArgs_ofProgram 0 1 0
    rw [← hag]; simp only [L, k10BaseLaunchOf, Scale.Nested.threadLaunchAt_program hth]; rfl
  have htr1 : s1.trace = [] := rfl
  have hacc1 : ∀ q ∈ ((L.program a1).segment (.ok (k10CollideStartCursor 0 1 0))).reads s1.mem ∪
        ((L.program a1).segment (.ok (k10CollideStartCursor 0 1 0))).writes s1.mem,
      AccessibleAt L.symm a1 q ∧ ¬ InFlight s1.trace q := by
    intro q hq
    refine ⟨?_, by rw [htr1]; exact not_inFlight_nil q⟩
    rcases hq with hqr | hqw
    · rcases hrd1 q hqr with ⟨sh, rfl⟩ | rfl <;> exact ⟨trivial, Or.inl rfl⟩
    · change q ∈ (((k10BaseLaunchOf k10SpecCollideTile w).program (k10Actor 0 1 0)).segment
        (.ok (k10CollideStartCursor 0 1 0))).writes s1.mem at hqw
      rw [hwr1, Set.mem_singleton_iff] at hqw; subst hqw; exact ⟨trivial, Or.inl rfl⟩
  let st2 := step.segment hpc1 rfl hown1 hacc1 hrun1
  have hrunBase : Run L s0 [.agent a0, .agent a1] _ := .cons st1 (.cons st2 (.nil _))
  obtain ⟨fW, runW, hR⟩ := wrap_run_rev_initial L hrunBase
  apply hdrf _ _ runW
  have hhist : fW.history =
      [.segment a0
        (((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).reads s0.mem) {outAddr 0 0},
       .segment a1
        (((L.program a1).segment (.ok (k10CollideStartCursor 0 1 0))).reads s1.mem) {outAddr 0 0}] := by
    rw [show fW.history = _ from congrArg Machine.history hR.1]
    simp only [s1, List.cons_append, List.nil_append]
    have h0 : ((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).writes s0.mem = {outAddr 0 0} := hwr0
    have h1 : ((L.program a1).segment (.ok (k10CollideStartCursor 0 1 0))).writes s1.mem = {outAddr 0 0} := hwr1
    rw [h0, h1]
  refine ⟨0, 1,
    .segment a0 (((L.program a0).segment (.ok (k10CollideStartCursor 0 0 0))).reads s0.mem) {outAddr 0 0},
    .segment a1 (((L.program a1).segment (.ok (k10CollideStartCursor 0 1 0))).reads s1.mem) {outAddr 0 0},
    outAddr 0 0, .store, .store, .plain, .plain, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access], by simp [Occurrence.access],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  have hdir : ∀ i j, HB (k10LaunchOf k10SpecCollideTile w) fW.history (outAddr 0 0) i j →
      i < j ∧ ∃ m, i < m ∧ m ≤ j ∧ DirectHB (k10LaunchOf k10SpecCollideTile w) fW.history (outAddr 0 0) i m := by
    intro i j h
    induction h with
    | single d =>
      rcases d with ⟨x, y, hx, hy, hlt, hc⟩
      exact ⟨hlt, _, hlt, Nat.le_refl _, ⟨x, y, hx, hy, hlt, hc⟩⟩
    | tail _ d ih =>
      obtain ⟨hlt1, m, hm1, hm2, hd⟩ := ih
      obtain ⟨_, _, _, _, hlt2, _⟩ := d
      exact ⟨Nat.lt_trans hlt1 hlt2, m, hm1, Nat.le_trans hm2 (Nat.le_of_lt hlt2), hd⟩
  obtain ⟨_, m, hm1, hm2, hd⟩ := hdir 0 1 hhb
  have hmEq : m = 1 := by omega
  subst hmEq
  obtain ⟨x, y, hx, hy, _, hcases⟩ := hd
  rw [hhist] at hx hy
  simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx hy
  subst hx; subst hy
  rcases hcases with ⟨a, h1, h2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hce | hbe | hqe
  · simp [Occurrence.program?] at h1 h2; exact hne01 (h2.trans h1.symm)
  · rcases hre with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩
    rw [hhist] at hsrc; simp [Occurrence.event?] at hsrc
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · rcases hce with ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩
    rw [hhist] at hsrc; simp [Occurrence.event?] at hsrc
  · rcases hbe with ⟨_, _, _, _, _, _, hat, _⟩
    rw [hhist] at hat; simp at hat
  · rcases hqe with ⟨_, _, _, _, _, _, _, _, hat, _⟩
    rw [hhist] at hat; simp at hat

#axiomsClean k10_ringShard_bijective
#axiomsClean k10_ringAccum_eq_sum
#axiomsClean k10Spec_valid
#axiomsClean k10_soundLaunch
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
info: Trust assumptions used by k10_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions k10_soundLaunch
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
