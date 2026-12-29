import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.UnrollScopedReach
import bench.tilelang.tutorials.T05.References.K11AtomicCasBarrier
import Mathlib.Tactic.FinCases

/-! # TileScale Tutorial 05 (K11) — Intra-Node Peer Atomic Barrier S4 Proof (#2587 Part 3A, #2774 Phase 2)

Proves S4 safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`), cross-rank arrival-to-acquire
happens-before (`k11_hb_arrival_before_acquire`, pure CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`,
zero `CountingEdge`s), full CTA join happens-before (`k11_hb_cta_join`, chaining
`k11_hb_arrival_before_acquire` through `T.sync_threads()` via `RoundEdge` + `SoundLaunch.no_lag`,
zero `CountingEdge`s), flag-reset postcondition (`K11FlagsZero`), and completion (`Completes`) on
the elaborated `tilescale { ... }` quotation `References.K11AtomicCasBarrier.program` (a
project-authored port targeting TileScale `71e71457`; the pinned upstream TileScale tree has no
Tutorial 05 K11 barrier tutorial and lacks device-side `atomic_cas`), lowered directly through the
shared per-agent TileScale front end (`Scale.ScaleArgs.ofProgram`, `Scale.Nested.threadLaunchAt`,
`ReachWrap.wrapLaunch`, and `UnrollScopedReach`).

## Scope disclosure
- **Project-authored port & shared per-agent front end:** Mirrors Triton-distributed K11
  (`bench/dist/tutorials/T05/common_ops_k11.py`, `barrier_all_intra_node_atomic_cas_block`).
  Because pinned TileScale `71e71457` does not expose device-side `atomic_cas`, this port uses
  admitted system-scope `T.wait_eq` (`scope="sys", semantics="acquire"`) and `T.st`
  (`scope="sys", sem="release"`) around `T.sync_threads()`. Lowered via `Scale.ScaleArgs.ofProgram`
  and `Scale.Nested.threadLaunchAt` wrapped with `ReachWrap.wrapLaunch` (zero bench-local AST
  lowering).
- **Reduced geometry & full CTA barrier execution:** 3-rank intra-node barrier
  (`LOCAL_WORLD_SIZE = 3`, `SIGNAL_VALUE = 1`, `RESET_VALUE = 0`, `THREADS = 128`,
  `reach := .global`), single round from zeroed flags (`K11FreshFlags init`). All 384 thread actors
  `.thread ⟨r, [0]⟩ (tx / 32) tx` (`r < 3, tx < 128`) participate in the launch: threads `tx < 3`
  execute both `if tx < 3` flag phases followed by `T.sync_threads()`, and threads `3 ≤ tx < 128`
  splice the false branches to `[]` and join at the real S2 block barrier `T.sync_threads()` under
  the 128-thread per-CTA roster `k11Roster`.
- **Assumptions & specification boundary:**
  - `T.sync_threads()` is lowered through `Scale.SyncCut` (D8 `TileLangSync.blockBarrier`), whose
    memory ordering rests on registered assumption **A5(a)** (`tilescale_barrier_orders_memory`).
  - `K11FreshFlags` and `K11FlagsZero` both state `∀ r p : Fin 3, cell (flagAddr r p) = .of .nat 0`;
    the non-trivial barrier guarantee is carried by `k11_hb_arrival_before_acquire` (every arrival
    release happens-before every acquire wait and reset) and `k11_hb_cta_join` (every arrival
    release on rank `src` happens-before every thread `tx < 128`'s `T.sync_threads()` return on
    rank `dst`).
- **Three single-change AST negative controls directly on `K11AtomicCasBarrier.program`:**
  1. `k11_neg_scope_gpu`: mutating every `scope="sys"` → `scope="gpu"` directly in `k11Spec`
     produces a reachable S4 `DataRace` (`¬ DRF`) on `symm_flag`.
  2. `k11_neg_volatile_wait`: mutating every `semantics="acquire"` → `semantics="volatile"`
     directly in `k11Spec` produces a reachable S4 `DataRace` (`¬ DRF`) on `symm_flag`.
  3. `k11_neg_nonzero_reset`: specializing unmodified `K11AtomicCasBarrier.program` with
     `RESET_VALUE = 2` completes with `symm_flag[0, 0] = 2 ≠ 0` (`¬ ImplementsAll` against
     `K11FlagsZero`).

Status: UNSIGNED. Standard-axiom kernel-checked proof, zero `CountingEdge`s,
`#print_trust_assumptions` = `none` (external assumption A5(a) disclosed above). -/
namespace VeriTile.Bench.TileScaleTutorials.T05.K11Correct

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.DeepEP.ReachWrap VeriTile.Bench.DeepEP.UnrollScopedReach
open VeriTile.Bench.TileScaleTutorials.T05.References
open private lowerStmt lowerBody lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch
open private checkedNat evalScalarInt evalStaticDim scaleTensorsAt extractLaunchParams validateArgs from VeriTile.TileLang.Scale.Args
open private binary int32 signed intOf integer lookupView assign negate from VeriTile.TileLang.DSL.Expr
open private wordAt from VeriTile.TileLang.Scale.Cursor
open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-! ## 1. AST Specialization, Symmetric Heap, Signal Layout, Actors, and Roster -/

def flagReg : RegionName := ⟨(`symm_flag).toString⟩

def flagAddr (r off : Nat) : Addr := ⟨.global r, flagReg, off⟩

def k11Symm (reg : RegionName) : Bool := decide (reg = flagReg)

def k11SignalRegion (p : Addr) : Option Frontend.SignalRegion.Reading :=
  if p.region = flagReg then some .int32 else none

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

/-- Extract the body of the unique `with T.Kernel(...) as pid` block from a specialized `Program`. -/
def k11RawBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ =>
    match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | .direct fn =>
    match fn.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []

/-- Kernel body passed to `Nested.threadLaunchAt`, prepending the two standard TileScale cut
declarations (`MemCut.declareRanks 3` for peer remapping and `SyncCut.declareThreads 128` for
`T.sync_threads()`). -/
def k11KernelBody (p : Program) : List Statement :=
  [MemCut.declareRanks 3, SyncCut.declareThreads 128] ++ k11RawBody p

/-- Empty `DistState` with `n` ranks and zeroed signal words. -/
def k11EmptyState (n : Nat) : DistState :=
  { DistState.single default with numRanks := n, cell := fun _ => .of .nat 0 }

/-- Standard pure `CellWrites` backed by `DistState.putCell`. -/
def k11StdCells : CellWrites where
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

/-- Thread actor for rank `r` and lane `tx` (matches `ScaleArgs.threadAgent` for all `tx < 128`,
and equals `.thread ⟨r, [0]⟩ 0 tx` for the active threads `tx < 3`). -/
def k11Actor (r tx : Nat) : Agent := .thread ⟨r, [0]⟩ (tx / 32) tx

private theorem k11Actor_inj {r1 t1 r2 t2 : Nat} (h : k11Actor r1 t1 = k11Actor r2 t2) :
    r1 = r2 ∧ t1 = t2 := by
  unfold k11Actor at h
  injection h with hc _ ht
  exact ⟨congrArg Cta.rank hc, ht⟩

private theorem k11Actor_ne {r1 t1 r2 t2 : Nat} (h : r1 ≠ r2 ∨ t1 ≠ t2) :
    k11Actor r1 t1 ≠ k11Actor r2 t2 := by
  intro heq
  have ⟨hr, ht⟩ := k11Actor_inj heq
  rcases h with h1 | h2
  · exact h1 hr
  · exact h2 ht

/-- Block-barrier phase counter for rank `r`'s 128-thread CTA. -/
def k11Phase (r : Nat) : Counter := SyncCut.phaseObject ⟨r, [0]⟩ 128

private theorem k11Phase_eq (r : Nat) :
    k11Phase r = .phase ⟨r, [0]⟩ (Primitive.blockPhaseId [] 4) := rfl

private theorem k11Phase_isBarrier (r : Nat) : (k11Phase r).IsBarrier := trivial

private theorem k11Phase_inj {r1 r2 : Nat} (h : k11Phase r1 = k11Phase r2) : r1 = r2 := by
  rw [k11Phase_eq, k11Phase_eq] at h
  injection h with hc _
  exact congrArg Cta.rank hc

/-- 128-thread CTA roster for rank `r`. -/
def k11RosterMembers (r : Nat) : List Agent := (List.range 128).map (k11Actor r)

private theorem k11RosterMembers_len (r : Nat) : (k11RosterMembers r).length = 128 := by
  simp [k11RosterMembers]

private theorem k11RosterMembers_nodup (r : Nat) : (k11RosterMembers r).Nodup :=
  List.nodup_range.map (fun _ _ h => (k11Actor_inj h).2)

private theorem mem_k11RosterMembers {r tx : Nat} (htx : tx < 128) :
    k11Actor r tx ∈ k11RosterMembers r :=
  List.mem_map.mpr ⟨tx, List.mem_range.mpr htx, rfl⟩

private theorem mem_k11RosterMembers_iff {r : Nat} {a : Agent} :
    a ∈ k11RosterMembers r ↔ ∃ tx, tx < 128 ∧ a = k11Actor r tx := by
  simp only [k11RosterMembers, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨tx, htx, rfl⟩; exact ⟨tx, htx, rfl⟩
  · rintro ⟨tx, htx, rfl⟩; exact ⟨tx, htx, rfl⟩

/-- Per-CTA phase-counter roster for K11's `T.sync_threads()`. -/
def k11Roster : Counter → Option (List Agent)
  | .phase ⟨r, [0]⟩ id =>
    if r < 3 ∧ id = Primitive.blockPhaseId [] 4 then some (k11RosterMembers r) else none
  | _ => none

private theorem k11Roster_phase {r : Nat} (hr : r < 3) :
    k11Roster (k11Phase r) = some (k11RosterMembers r) := by
  simp [k11Roster, k11Phase_eq, hr]

private theorem k11Phase_bump_accesses (r : Nat) (op : SignalOp) (n : Nat) (m : Dist.Mode) :
    (Event.bump ⟨k11Phase r, op, n, m⟩).accesses = [] := by
  simp [Event.accesses, Bump.accesses, k11Phase_eq]

private theorem k11Phase_wait_accesses (r : Nat) (cmp : Cmp) (n : Nat) (m : Dist.Mode) :
    (Event.wait (k11Phase r) cmp n m).accesses = [] := by
  simp [Event.accesses, k11Phase_eq]

/-- Per-thread `ScaleArgs` extracted directly from `p` via `ScaleArgs.ofProgram`. -/
def k11ArgsOf (p : Program) (r tx : Nat) : Option ScaleArgs :=
  (ScaleArgs.ofProgram p r 3 [0] [tx, 0, 0] k11Symm
    (signalRegion := k11SignalRegion) (support := Ops.supportConservative)).toOption

/-- Participating thread map for K11: all 3 ranks × 128 threads (`r < 3, tx < 128`). -/
def k11ThreadsOf (p : Program) : Agent → Option ScaleArgs
  | .thread ⟨r, [0]⟩ g tx =>
    if r < 3 ∧ tx < 128 ∧ g = tx / 32 then k11ArgsOf p r tx else none
  | _ => none

def k11Env (w : CellWrites) : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k11Symm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := k11Roster
  cells := w

def k11Plan : Ops.FillPlan := fun _ => (0, 128, 1)

/-- Shared per-agent `Nested.threadLaunchAt` launch directly on `p` (before `ReachWrap`). -/
noncomputable def k11BaseLaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (Except String Scale.Cursor) :=
  Scale.Nested.threadLaunchAt k11Plan (k11Env w) (k11EmptyState 3) (k11ThreadsOf p)
    (k11KernelBody p) [`symm_flag]

/-- Reachable-state wrapped launch (`ReachWrap.wrapLaunch`) over `k11BaseLaunchOf`. -/
noncomputable def k11LaunchOf (p : Program) (w : CellWrites) :
    Dist.Launch (RPC (k11BaseLaunchOf p w)) :=
  wrapLaunch (k11BaseLaunchOf p w)

noncomputable abbrev k11BaseLaunch (w : CellWrites) : Dist.Launch (Except String Scale.Cursor) :=
  k11BaseLaunchOf k11Spec w

noncomputable abbrev k11Launch (w : CellWrites) : Dist.Launch (RPC (k11BaseLaunch w)) :=
  k11LaunchOf k11Spec w

/-! ## 2. Shared `Unroll.program` `NextLocal`, Symbolic `ScaleArgs`, and Start Cursors -/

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

/-- Explicit `ScaleArgs` produced by `ScaleArgs.ofProgram` for any K11-shaped program and any
`(r, tx)` with `r < 3, tx < 128`. -/
def k11Args (r tx : Nat) : ScaleArgs where
  rank := r
  numRanks := 3
  cta := ⟨r, [0]⟩
  grid := [1]
  binders := [`pid]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  symmetric := k11Symm
  signalRegion := k11SignalRegion
  tensors := [(`symm_flag, .region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩)]
  allocs := []
  rounding := .triv
  support := Ops.supportConservative

private theorem k11Args_valid_sym {r tx : Nat} (hr : r < 3) (htx : tx < 128) :
    (k11Args r tx).valid = Bool.true := by
  have h1 : decide (r < 3) = Bool.true := decide_eq_true hr
  have h2 : Expr.inBounds [tx, 0, 0] [128, 1, 1] = Bool.true := by
    simp [Expr.inBounds, htx]
  have h3 : decide (3 < int32Limit) = Bool.true := by unfold int32Limit; decide
  have h4 : decide (([128, 1, 1] : List Nat).prod < int32Limit) = Bool.true := by
    unfold int32Limit; decide
  have h5 : ([1] : List Nat).all (fun n => decide (0 < n && n < int32Limit)) = Bool.true := by
    unfold int32Limit; decide
  have h6 : ([128, 1, 1] : List Nat).all (fun n => decide (0 < n && n < int32Limit)) = Bool.true := by
    unfold int32Limit; decide
  have h8 : (!isLoweringName `pid) = Bool.true := by decide
  have h9 : Expr.inBounds [0] [1] = Bool.true := by decide
  unfold ScaleArgs.valid k11Args
  dsimp only
  rw [h1, h2, h3, h4, h5, h6, h9]
  simp only [List.all_cons, List.all_nil, List.map_cons, List.map_nil, List.cons_append,
    List.nil_append, List.length_cons, List.length_nil, ScaleArgs.isRegionEntry,
    beq_self_eq_true, h8, Bool.and_true, Bool.true_and]
  rfl

private theorem k11Args_agent (r tx : Nat) :
    (k11Args r tx).threadAgent = k11Actor r tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
    k11Args, k11Actor, warpSize]

private theorem k11Args_noBool (r tx : Nat) :
    (k11Args r tx).boolTensorNames = [] := rfl

private theorem k11Args_ofProgram_of {p : Program}
    (hmode : p.mode = .tileScale)
    (hacc : p.accepted = Bool.true)
    (hstep : ∀ r : Fin 3,
      (do
        let (params, pre) ← extractLaunchParams p
        let ctx ← p.kernelContext
        let grid ← ctx.grid.mapM evalStaticDim
        let threads ← ctx.threads.mapM evalStaticDim
        let tensors ← scaleTensorsAt r.val params pre
        let allocs ← p.allocations
        return (grid, ctx.binders, threads, tensors, allocs)) =
      .ok ([1], [`pid], [128, 1, 1],
        [(`symm_flag, Expr.Scalar.region ⟨flagAddr r.val 0, Expr.denseAxes [3], .int, Bool.false⟩)], []))
    (r : Fin 3) (tx : Fin 128) :
    k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val) := by
  unfold k11ArgsOf ScaleArgs.ofProgram ScaleArgs.ofProgramCore
  have hne : (p.mode != .tileScale) = Bool.false := by rw [hmode]; decide
  simp only [hne, Bool.false_eq_true, ↓reduceIte, hacc, Bool.not_true, Bool.and_false]
  have hs := hstep r
  simp only [bind, Except.bind] at hs ⊢
  cases h1 : extractLaunchParams p with
  | error _ => rw [h1] at hs; cases hs
  | ok pp =>
    rw [h1] at hs; dsimp only at hs ⊢
    cases h2 : p.kernelContext with
    | error _ => rw [h2] at hs; cases hs
    | ok ctx =>
      rw [h2] at hs; dsimp only at hs ⊢
      cases h3 : ctx.grid.mapM evalStaticDim with
      | error _ => rw [h3] at hs; cases hs
      | ok grid =>
        rw [h3] at hs; dsimp only at hs ⊢
        cases h4 : ctx.threads.mapM evalStaticDim with
        | error _ => rw [h4] at hs; cases hs
        | ok threads =>
          rw [h4] at hs; dsimp only at hs ⊢
          cases h5 : scaleTensorsAt r.val pp.1 pp.2 with
          | error _ => rw [h5] at hs; cases hs
          | ok tensors =>
            rw [h5] at hs; dsimp only at hs ⊢
            cases h6 : p.allocations with
            | error _ => rw [h6] at hs; cases hs
            | ok allocs =>
              rw [h6] at hs; dsimp only at hs ⊢
              simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hs
              rcases hs with ⟨rfl, hb, rfl, rfl, rfl⟩
              rw [hb]
              change (validateArgs (k11Args r.val tx.val)).toOption = some (k11Args r.val tx.val)
              unfold validateArgs
              rw [if_pos (k11Args_valid_sym r.isLt tx.isLt)]
              rfl

private theorem k11Args_ofProgram (r : Fin 3) (tx : Fin 128) :
    k11ArgsOf k11Spec r.val tx.val = some (k11Args r.val tx.val) :=
  k11Args_ofProgram_of rfl k11Spec_valid.2.1 (fun r => by fin_cases r <;> rfl) r tx

private theorem k11Threads_eq_of {p : Program}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (r : Fin 3) (tx : Fin 128) :
    k11ThreadsOf p (k11Actor r.val tx.val) = some (k11Args r.val tx.val) := by
  simp only [k11ThreadsOf, k11Actor, r.isLt, tx.isLt, and_self, ↓reduceIte]
  exact hof r tx

private theorem k11Threads_char_of {p : Program}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    {a : Agent} {args : ScaleArgs} (h : k11ThreadsOf p a = some args) :
    ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val ∧ args = k11Args r.val tx.val := by
  cases a with
  | thread c g tx =>
    cases c with | mk r pids =>
      cases pids with
      | nil => simp [k11ThreadsOf] at h
      | cons pid rest =>
        cases rest with
        | nil =>
          cases pid with
          | zero =>
            simp only [k11ThreadsOf] at h
            split at h
            · rename_i hlt
              rcases hlt with ⟨hr, htx, rfl⟩
              rw [hof ⟨r, hr⟩ ⟨tx, htx⟩] at h
              cases h
              exact ⟨⟨r, hr⟩, ⟨tx, htx⟩, rfl, rfl⟩
            · cases h
          | succ _ => simp [k11ThreadsOf] at h
        | cons _ _ => simp [k11ThreadsOf] at h
  | _ => simp [k11ThreadsOf] at h

/-! ## 3. Parameterized K11 AST Templates and Exact 7-State Cursor Automaton -/

def k11Wait1Stmt (sc smW : String) : Statement :=
  .invoke `T.wait_eq [
    .pos (.index `symm_flag [.atIndex (.ident `rank)]),
    .pos (.integer 0),
    .keyword `peer (.ident `tx),
    .keyword `scope (.string sc),
    .keyword `semantics (.string smW)]

def k11St1Stmt (sc smS : String) : Statement :=
  .invoke `T.st [
    .pos (.index `symm_flag [.atIndex (.ident `rank)]),
    .pos (.integer 1),
    .keyword `scope (.string sc),
    .keyword `sem (.string smS),
    .keyword `dst_pe (.ident `tx)]

def k11Wait2Stmt (sc smW : String) : Statement :=
  .invoke `T.wait_eq [
    .pos (.index `symm_flag [.atIndex (.ident `tx)]),
    .pos (.integer 1),
    .keyword `scope (.string sc),
    .keyword `semantics (.string smW)]

def k11St2Stmt (sc smS : String) (rv : Nat) : Statement :=
  .invoke `T.st [
    .pos (.index `symm_flag [.atIndex (.ident `tx)]),
    .pos (.integer rv),
    .keyword `scope (.string sc),
    .keyword `sem (.string smS),
    .keyword `dst_pe (.neg (.integer 1))]

def k11SyncStmt : Statement := .invoke `T.sync_threads []

def k11Branch1 (sc smW smS : String) : Statement :=
  .branch (.binary .lt (.ident `tx) (.integer 3)) [k11Wait1Stmt sc smW, k11St1Stmt sc smS] []

def k11Branch2 (sc smW smS : String) (rv : Nat) : Statement :=
  .branch (.binary .lt (.ident `tx) (.integer 3)) [k11Wait2Stmt sc smW, k11St2Stmt sc smS rv] []

def k11BodyTemplate (sc smW smS : String) (rv : Nat) : List Statement :=
  [MemCut.declareRanks 3,
   SyncCut.declareThreads 128,
   .assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]),
   k11Branch1 sc smW smS,
   k11Branch2 sc smW smS rv,
   k11SyncStmt]

def k11LoweredBody (sc smW smS : String) (rv r tx : Nat) : List Statement :=
  [MemCut.declareRanks 3,
   SyncCut.declareThreads 128,
   .assign (.variable `rank) (.integer r),
   .assign (.variable `tx) (.integer tx),
   k11Branch1 sc smW smS,
   k11Branch2 sc smW smS rv,
   k11SyncStmt]

private structure K11BodyProps (p : Program) (sc smW smS : String) (rv : Nat) : Prop where
  body_eq : k11KernelBody p = k11BodyTemplate sc smW smS rv
  uniform_ok : ThreadReturn.uniformCheck (k11KernelBody p) = .ok ()
  noPow : Scale.Nested.noPowStmts (k11KernelBody p) = Bool.true
  noBoolAnnot : Scale.Nested.noBoolAnnotStmts (k11KernelBody p) = Bool.true
  noVec : VectorizedDesugar.hasVectorized (k11KernelBody p) = Bool.false
  noRet : ThreadReturn.hasReturn (k11KernelBody p) = Bool.false
  noWarp : (WarpShuffle.rewrite (k11KernelBody p)).2 = 0
  noElect : ShuffleElect.hasElectL (k11KernelBody p) = Bool.false

private theorem k11Spec_bodyProps :
    K11BodyProps k11Spec "sys" "acquire" "release" 0 :=
  ⟨rfl, by decide +kernel, rfl, rfl, rfl, rfl, rfl, by decide +kernel⟩

/-- Lexical bindings at start cursor (before prelude assignments). -/
def k11Names0 (r : Nat) : List (Name × Expr.Scalar) :=
  [(`pid, .integer 0),
   (`symm_flag, .region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩)]

/-- Lexical bindings after `[declareRanks 3, declareThreads 128, rank = r, tx = tx]`. -/
def k11Names1 (r tx : Nat) : List (Name × Expr.Scalar) :=
  [(`tx, .integer tx),
   (`rank, .integer r),
   (SyncCut.threadsName, .integer 128),
   (MemCut.ranksName, .integer 3)] ++ k11Names0 r

/-- Lexical bindings after `sync_threads()` arrival (`phase = 1`). -/
def k11NamesArr (r tx : Nat) : List (Name × Expr.Scalar) :=
  (SyncCut.phaseName, .integer 1) :: k11Names1 r tx

/-- Lexical bindings after `sync_threads()` return (`phase = 2`). -/
def k11NamesDone (r tx : Nat) : List (Name × Expr.Scalar) :=
  (SyncCut.phaseName, .integer 2) :: k11NamesArr r tx

/-- Fixed launch-bound names for K11. -/
def k11Fixed : List Name := [`symm_flag, `pid]

/-- Helper constructing a K11 `Scale.Cursor` with standard `fixed`, `floats`, `signals`. -/
def mkK11Cursor (names : List (Name × Expr.Scalar)) (todo : List Statement) : Scale.Cursor :=
  { names, fixed := k11Fixed, floats := none, todo, signals := [`symm_flag],
    pending := none, terminal := none }

/-- The 7 exact cursor states of thread `(r, tx)` (active `tx < 3` visits 0→1→2→3→4→5→6→done;
inactive `3 ≤ tx < 128` visits 0→5→6→done). -/
def k11PC (sc smW smS : String) (rv r tx : Nat) : Fin 7 → Scale.Cursor
  | ⟨0, _⟩ => mkK11Cursor (k11Names0 r) (k11LoweredBody sc smW smS rv r tx)
  | ⟨1, _⟩ => mkK11Cursor (k11Names1 r tx) [k11St1Stmt sc smS, k11Branch2 sc smW smS rv, k11SyncStmt]
  | ⟨2, _⟩ => mkK11Cursor (k11Names1 r tx) [k11Branch2 sc smW smS rv, k11SyncStmt]
  | ⟨3, _⟩ => mkK11Cursor (k11Names1 r tx) [k11St2Stmt sc smS rv, k11SyncStmt]
  | ⟨4, _⟩ => mkK11Cursor (k11Names1 r tx) [k11SyncStmt]
  | ⟨5, _⟩ => mkK11Cursor (k11NamesArr r tx) [k11SyncStmt]
  | ⟨6, _⟩ => mkK11Cursor (k11NamesDone r tx) []

/-! ### Depth-1 safe evaluation lemmas (preventing `WellFounded.fix` kernel recursion) -/

private theorem eval_int_ok (f : Expr.Frame) {n : Nat} (hn : n < 2147483648) :
    Expr.eval f (.integer n) = .ok (.integer (Int.ofNat n)) := by
  rw [Expr.eval.eq_def]
  simp [hn, bind, Except.bind, pure, Except.pure]

private theorem eval_neg_int_ok (f : Expr.Frame) {n : Nat} (hn : n < 2147483648) :
    Expr.eval f (.neg (.integer n)) = .ok (.integer (-(Int.ofNat n))) := by
  have h1 : decide ((-2 ^ 31 : Int) ≤ -(n : Int)) = Bool.true := decide_eq_true (by omega)
  have h2 : decide (-(n : Int) < (2 ^ 31 : Int)) = Bool.true := decide_eq_true (by omega)
  rw [Expr.eval.eq_def]
  simp only [eval_int_ok f hn, negate, int32, Int.ofNat_eq_natCast, h1, h2,
    Bool.and_self, ↓reduceIte, bind, Except.bind, pure, Except.pure]

private theorem eval_var_ok {f : Expr.Frame} {x : Name} {v : Expr.Scalar}
    (h : f.names.lookup x = some v) :
    Expr.eval f (.ident x) = .ok v := by
  rw [Expr.eval.eq_def]; simp [h, pure, Except.pure]

private theorem eval_lt_ok {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .lt x y) = .ok (.boolean (decide (a < b))) := by
  rw [Expr.eval.eq_def]
  simp [hx, hy, binary, intOf, bind, Except.bind, pure, Except.pure]

private theorem evalReads_int (f : Expr.Frame) (n : Nat) :
    Expr.evalReads f (.integer n) = ∅ := by
  rw [Expr.evalReads.eq_def]

private theorem evalReads_ident (f : Expr.Frame) (x : Name) :
    Expr.evalReads f (.ident x) = ∅ := by
  rw [Expr.evalReads.eq_def]

private theorem evalReads_lt (f : Expr.Frame) (x y : Value) :
    Expr.evalReads f (.binary .lt x y) = Expr.evalReads f x ∪ Expr.evalReads f y := by
  rw [Expr.evalReads.eq_def]

private theorem subscripts_nil (f : Expr.Frame) : Expr.subscripts f [] = .ok [] := by
  rw [Expr.subscripts.eq_def]; rfl

private theorem subscripts_singleton_int {f : Expr.Frame} {x : Value} {k : Int}
    (hx : Expr.eval f x = .ok (.integer k)) :
    Expr.subscripts f [.atIndex x] = .ok [.point k] := by
  rw [Expr.subscripts.eq_def]
  simp only [hx, integer, subscripts_nil, bind, Except.bind, pure, Except.pure]

private theorem lowerScaleQueries_pure_val (a : ScaleArgs) (v : Value)
    (h : hasScaleQuery v = Bool.false) :
    lowerScaleQueries a queryFrame v = .ok v :=
  lowerScaleQueries_pure a queryFrame v h

private theorem lowerBody_pure_stmt (a : ScaleArgs) (s : Statement)
    (hs : lowerStmt a s = .ok s) (ss : List Statement) (hss : lowerBody a ss = .ok ss) :
    lowerBody a (s :: ss) = .ok (s :: ss) := by
  unfold lowerBody
  simp only [hs, hss, bind, Except.bind, pure, Except.pure]

private theorem lowerBody_k11 (sc smW smS : String) (rv : Nat) {r tx : Nat}
    (hr : r < 3) (htx : tx < 128) :
    lowerBody (k11Args r tx) (k11BodyTemplate sc smW smS rv) =
      .ok (k11LoweredBody sc smW smS rv r tx) := by
  let a := k11Args r tx
  have hrank_q : lowerScaleQueries a queryFrame (.call `T.get_rank []) = .ok (.integer r) := by
    have hr31 : r < int32Limit := by unfold int32Limit; omega
    rw [lowerScaleQueries.eq_def]
    simp [a, k11Args, isScaleScalarQuery, evalQueryNat, checkedNat, hr, hr31,
      bind, Except.bind, pure, Except.pure]
  have htx_q : lowerScaleQueries a queryFrame (.call `T.get_thread_binding [.pos (.integer 0)]) =
      .ok (.integer tx) := by
    have htx31 : tx < int32Limit := by unfold int32Limit; omega
    have h0q : lowerScaleQueries a queryFrame (.integer 0) = .ok (.integer 0) :=
      lowerScaleQueries_pure_val a (.integer 0) (by simp [hasScaleQuery])
    have h0e : Expr.eval queryFrame (.integer 0) = .ok (.integer 0) := eval_int_ok queryFrame (by omega)
    rw [lowerScaleQueries.eq_def]
    simp only [isScaleScalarQuery, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rw [h0q]; dsimp only
    rw [h0e]; dsimp only
    simp [a, k11Args, evalScalarInt, evalQueryNat, checkedNat, htx, htx31]
  have hdecR : lowerStmt a (MemCut.declareRanks 3) = .ok (MemCut.declareRanks 3) := by
    unfold lowerStmt
    simp [MemCut.declareRanks, lowerPlace, lowerScaleQueries_pure_val a (.integer 3) (by simp [hasScaleQuery]),
      bind, Except.bind, pure, Except.pure]
  have hdecT : lowerStmt a (SyncCut.declareThreads 128) = .ok (SyncCut.declareThreads 128) := by
    unfold lowerStmt
    simp [SyncCut.declareThreads, lowerPlace, lowerScaleQueries_pure_val a (.integer 128) (by simp [hasScaleQuery]),
      bind, Except.bind, pure, Except.pure]
  have hrankS : lowerStmt a (.assign (.variable `rank) (.call `T.get_rank [])) =
      .ok (.assign (.variable `rank) (.integer r)) := by
    unfold lowerStmt
    simp [lowerPlace, hrank_q, bind, Except.bind, pure, Except.pure]
  have htxS : lowerStmt a (.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)])) =
      .ok (.assign (.variable `tx) (.integer tx)) := by
    unfold lowerStmt
    simp [lowerPlace, htx_q, bind, Except.bind, pure, Except.pure]
  have hw1 : lowerStmt a (k11Wait1Stmt sc smW) = .ok (k11Wait1Stmt sc smW) := by
    unfold lowerStmt
    have ha : lowerScaleQueriesArgs a queryFrame [
        .pos (.index `symm_flag [.atIndex (.ident `rank)]),
        .pos (.integer 0),
        .keyword `peer (.ident `tx),
        .keyword `scope (.string sc),
        .keyword `semantics (.string smW)] =
      .ok [.pos (.index `symm_flag [.atIndex (.ident `rank)]),
        .pos (.integer 0),
        .keyword `peer (.ident `tx),
        .keyword `scope (.string sc),
        .keyword `semantics (.string smW)] :=
      lowerScaleQueriesArgs_pure a queryFrame _ (by simp [argsHaveScaleQuery, hasScaleQuery, indicesHaveScaleQuery])
    simp [k11Wait1Stmt, ha, bind, Except.bind, pure, Except.pure]
  have hs1 : lowerStmt a (k11St1Stmt sc smS) = .ok (k11St1Stmt sc smS) := by
    unfold lowerStmt
    have ha : lowerScaleQueriesArgs a queryFrame [
        .pos (.index `symm_flag [.atIndex (.ident `rank)]),
        .pos (.integer 1),
        .keyword `scope (.string sc),
        .keyword `sem (.string smS),
        .keyword `dst_pe (.ident `tx)] =
      .ok [.pos (.index `symm_flag [.atIndex (.ident `rank)]),
        .pos (.integer 1),
        .keyword `scope (.string sc),
        .keyword `sem (.string smS),
        .keyword `dst_pe (.ident `tx)] :=
      lowerScaleQueriesArgs_pure a queryFrame _ (by simp [argsHaveScaleQuery, hasScaleQuery, indicesHaveScaleQuery])
    simp [k11St1Stmt, ha, bind, Except.bind, pure, Except.pure]
  have hw2 : lowerStmt a (k11Wait2Stmt sc smW) = .ok (k11Wait2Stmt sc smW) := by
    unfold lowerStmt
    have ha : lowerScaleQueriesArgs a queryFrame [
        .pos (.index `symm_flag [.atIndex (.ident `tx)]),
        .pos (.integer 1),
        .keyword `scope (.string sc),
        .keyword `semantics (.string smW)] =
      .ok [.pos (.index `symm_flag [.atIndex (.ident `tx)]),
        .pos (.integer 1),
        .keyword `scope (.string sc),
        .keyword `semantics (.string smW)] :=
      lowerScaleQueriesArgs_pure a queryFrame _ (by simp [argsHaveScaleQuery, hasScaleQuery, indicesHaveScaleQuery])
    simp [k11Wait2Stmt, ha, bind, Except.bind, pure, Except.pure]
  have hs2 : lowerStmt a (k11St2Stmt sc smS rv) = .ok (k11St2Stmt sc smS rv) := by
    unfold lowerStmt
    have ha : lowerScaleQueriesArgs a queryFrame [
        .pos (.index `symm_flag [.atIndex (.ident `tx)]),
        .pos (.integer rv),
        .keyword `scope (.string sc),
        .keyword `sem (.string smS),
        .keyword `dst_pe (.neg (.integer 1))] =
      .ok [.pos (.index `symm_flag [.atIndex (.ident `tx)]),
        .pos (.integer rv),
        .keyword `scope (.string sc),
        .keyword `sem (.string smS),
        .keyword `dst_pe (.neg (.integer 1))] :=
      lowerScaleQueriesArgs_pure a queryFrame _ (by simp [argsHaveScaleQuery, hasScaleQuery, indicesHaveScaleQuery])
    simp [k11St2Stmt, ha, bind, Except.bind, pure, Except.pure]
  have hsync : lowerStmt a k11SyncStmt = .ok k11SyncStmt := by
    unfold lowerStmt; simp [k11SyncStmt, lowerScaleQueriesArgs, bind, Except.bind, pure, Except.pure]
  have hb1 : lowerStmt a (k11Branch1 sc smW smS) = .ok (k11Branch1 sc smW smS) := by
    unfold lowerStmt
    have hc := lowerScaleQueries_pure_val a (.binary .lt (.ident `tx) (.integer 3)) (by simp [hasScaleQuery])
    have hy := lowerBody_pure_stmt a _ hw1 _ (lowerBody_pure_stmt a _ hs1 [] rfl)
    have hn : lowerBody a [] = .ok [] := rfl
    simp [k11Branch1, hc, hy, hn, bind, Except.bind, pure, Except.pure]
  have hb2 : lowerStmt a (k11Branch2 sc smW smS rv) = .ok (k11Branch2 sc smW smS rv) := by
    unfold lowerStmt
    have hc := lowerScaleQueries_pure_val a (.binary .lt (.ident `tx) (.integer 3)) (by simp [hasScaleQuery])
    have hy := lowerBody_pure_stmt a _ hw2 _ (lowerBody_pure_stmt a _ hs2 [] rfl)
    have hn : lowerBody a [] = .ok [] := rfl
    simp [k11Branch2, hc, hy, hn, bind, Except.bind, pure, Except.pure]
  have htail : lowerBody a [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt] =
      .ok [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt] :=
    lowerBody_pure_stmt a _ hb1 _ (lowerBody_pure_stmt a _ hb2 _ (lowerBody_pure_stmt a _ hsync [] rfl))
  have hstep4 : lowerBody a (.assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]) ::
      [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt]) =
      .ok (.assign (.variable `tx) (.integer tx) ::
        [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt]) := by
    unfold lowerBody; simp only [htxS, htail, bind, Except.bind, pure, Except.pure]
  have hstep3 : lowerBody a (.assign (.variable `rank) (.call `T.get_rank []) ::
      .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]) ::
      [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt]) =
      .ok (.assign (.variable `rank) (.integer r) :: .assign (.variable `tx) (.integer tx) ::
        [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt]) := by
    unfold lowerBody; simp only [hrankS, hstep4, bind, Except.bind, pure, Except.pure]
  have hstep2 : lowerBody a (SyncCut.declareThreads 128 ::
      .assign (.variable `rank) (.call `T.get_rank []) ::
      .assign (.variable `tx) (.call `T.get_thread_binding [.pos (.integer 0)]) ::
      [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt]) =
      .ok (SyncCut.declareThreads 128 :: .assign (.variable `rank) (.integer r) ::
        .assign (.variable `tx) (.integer tx) ::
        [k11Branch1 sc smW smS, k11Branch2 sc smW smS rv, k11SyncStmt]) := by
    unfold lowerBody; simp only [hdecT, hstep3, bind, Except.bind, pure, Except.pure]
  dsimp only [a] at hdecR hstep2
  unfold k11BodyTemplate k11LoweredBody lowerBody
  rw [hdecR, hstep2]
  rfl

private theorem k11Args_toExecFrame {r tx : Nat} (hr : r < 3) (htx : tx < 128)
    {σ : DistState} (hnum : σ.numRanks = 3) :
    (k11Args r tx).toExecFrame σ none =
      .ok { memory := σ, names := k11Names0 r, fixed := k11Fixed, floats := none } := by
  unfold ScaleArgs.toExecFrame
  rw [k11Args_valid_sym hr htx]
  have hne : (3 != σ.numRanks) = Bool.false := by rw [hnum]; decide
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, k11Args, hne, k11Names0, k11Fixed]
  rfl

private theorem k11_start_of {p : Program} {sc smW smS : String} {rv : Nat}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p sc smW smS rv)
    (w : CellWrites) (r : Fin 3) (tx : Fin 128) :
    (k11BaseLaunchOf p w).start (k11Actor r.val tx.val) =
      some (.ok (k11PC sc smW smS rv r.val tx.val ⟨0, by decide⟩)) := by
  have hth : k11ThreadsOf p (k11Args r.val tx.val).threadAgent = some (k11Args r.val tx.val) := by
    rw [k11Args_agent]; exact k11Threads_eq_of hof r tx
  have hpre : Scale.Nested.preLowerBody (k11Args r.val tx.val) (k11KernelBody p) =
      .ok (k11KernelBody p) :=
    Scale.Nested.preLowerBody_id_of_no_bool hbp.noPow (k11Args_noBool r.val tx.val) hbp.noBoolAnnot hbp.noVec
  unfold k11BaseLaunchOf
  rw [← k11Args_agent r.val tx.val,
    Scale.Nested.threadLaunchAt_start_pre hth hbp.uniform_ok,
    Scale.Nested.generatedStart_none hpre hbp.noRet hbp.noWarp hbp.noElect]
  unfold ScaleArgs.initialCursor
  rw [k11Args_toExecFrame r.isLt tx.isLt rfl, hbp.body_eq, lowerBody_k11 sc smW smS rv r.isLt tx.isLt]
  rfl

private theorem k11_start_none_of {p : Program}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) {a : Agent}
    (h : ∀ (r : Fin 3) (tx : Fin 128), a ≠ k11Actor r.val tx.val) :
    (k11BaseLaunchOf p w).start a = none := by
  have hth : k11ThreadsOf p a = none := by
    cases ht : k11ThreadsOf p a with
    | none => rfl
    | some args =>
      obtain ⟨r, tx, rfl, _⟩ := k11Threads_char_of hof ht
      exact absurd rfl (h r tx)
  unfold k11BaseLaunchOf Scale.Nested.threadLaunchAt
  cases ThreadReturn.uniformCheck (k11KernelBody p) <;> simp [hth]

/-! ### Exact transition theorems for all 7 K11 cursor states -/

private theorem k11_assign_var_fx (ctx : Worker) (lib : Ops.Library)
    {x : Name} {n : Nat} (hn : n < 2147483648) (f : Expr.Frame)
    (hnot : x ∉ f.fixed) (hfresh : f.names.lookup x = none) :
    (Exec.stmtFx ctx (.assign (.variable x) (.integer n)) lib).run f =
      .ok { f with names := (x, .integer (Int.ofNat n)) :: f.names } ∧
    (Exec.stmtFx ctx (.assign (.variable x) (.integer n)) lib).reads f = ∅ ∧
    (Exec.stmtFx ctx (.assign (.variable x) (.integer n)) lib).writes f = ∅ := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Exec.stmtFx.eq_def]
    simp only [Exec.stepFx, Expr.step, eval_int_ok f hn, assign, hnot, hfresh, ↓reduceIte,
      bind, Except.bind, pure, Except.pure]
  · rw [Exec.stmtFx.eq_def]; exact evalReads_int f n
  · rw [Exec.stmtFx.eq_def]; rfl

private theorem k11_signalCell_nat {n : Nat} (hn : n < 2147483648) :
    MemCut.signalCell (.integer (Int.ofNat n)) = .ok (.of .nat n) := by
  unfold MemCut.signalCell
  have hb : (-2 ^ 31 : Int) ≤ (n : Int) ∧ (n : Int) < 2 ^ 31 := by omega
  dsimp only
  rw [Int.ofNat_eq_natCast, if_pos hb]
  have hbv : (BitVec.ofInt 32 (n : Int)).toNat = n := by
    simp only [BitVec.toNat_ofInt]
    have hmod : (n : Int) % ((2 ^ 32 : Nat) : Int) = (n : Int) :=
      Int.emod_eq_of_lt (by omega) (by omega)
    rw [hmod]
    exact Int.toNat_natCast n
  rw [hbv]

private theorem k11_wordAt_symm_flag {names : List (Name × Expr.Scalar)} {r : Nat}
    {idxVar : Name} {idxVal : Nat} {todo : List Statement}
    (hbase : Params.attributeBase idxVar = [])
    (hsym : names.lookup `symm_flag =
      some (.region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩))
    (hidx : names.lookup idxVar = some (.integer (Int.ofNat idxVal)))
    (hlt : idxVal < 3) :
    wordAt (mkK11Cursor names todo) (.index `symm_flag [.atIndex (.ident idxVar)]) =
      .ok ⟨flagAddr r idxVal, [], .int, Bool.false⟩ := by
  unfold wordAt
  have hsub : Expr.subscripts ((mkK11Cursor names todo).frame (.single default))
      [.atIndex (.ident idxVar)] = .ok [.point (Int.ofNat idxVal)] :=
    subscripts_singleton_int (eval_var_ok (f := (mkK11Cursor names todo).frame (.single default)) hidx)
  simp only [mkK11Cursor] at hsub
  have hsel : (Expr.Region.mk (flagAddr r 0) (Expr.denseAxes [3]) .int Bool.false).select
      [.point (Int.ofNat idxVal)] = .ok ⟨flagAddr r idxVal, [], .int, Bool.false⟩ := by
    have hlt' : (0 : Int) ≤ (idxVal : Int) ∧ (idxVal : Int) < 3 := by omega
    simp [Expr.Region.select, Expr.denseAxes, flagAddr, Int.ofNat_eq_natCast, hlt'.1, hlt'.2,
      bind, Except.bind, pure, Except.pure]
  simp only [mkK11Cursor, List.contains_cons, beq_self_eq_true, Bool.true_or, ↓reduceIte,
    List.isEmpty_cons, Bool.not_false, Params.indicesNames, Params.valueNames, hbase,
    List.append_nil, List.isEmpty_nil, Bool.and_self, hsym, hsub, hsel,
    bind, Except.bind, pure, Except.pure]

private theorem k11_memCell_symm_flag {names : List (Name × Expr.Scalar)} {r : Nat}
    {idxVar : Name} {idxVal : Nat} {todo : List Statement}
    (hbase : Params.attributeBase idxVar = [])
    (hsym : names.lookup `symm_flag =
      some (.region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩))
    (hidx : names.lookup idxVar = some (.integer (Int.ofNat idxVal)))
    (hlt : idxVal < 3) :
    (mkK11Cursor names todo).memCell (.index `symm_flag [.atIndex (.ident idxVar)]) =
      .ok ⟨flagAddr r idxVal, [], .int, Bool.false⟩ := by
  unfold Scale.Cursor.memCell
  have hsub : Expr.subscripts ((mkK11Cursor names todo).frame (.single default))
      [.atIndex (.ident idxVar)] = .ok [.point (Int.ofNat idxVal)] :=
    subscripts_singleton_int (eval_var_ok (f := (mkK11Cursor names todo).frame (.single default)) hidx)
  simp only [mkK11Cursor] at hsub
  have hsel : (Expr.Region.mk (flagAddr r 0) (Expr.denseAxes [3]) .int Bool.false).select
      [.point (Int.ofNat idxVal)] = .ok ⟨flagAddr r idxVal, [], .int, Bool.false⟩ := by
    have hlt' : (0 : Int) ≤ (idxVal : Int) ∧ (idxVal : Int) < 3 := by omega
    simp [Expr.Region.select, Expr.denseAxes, flagAddr, Int.ofNat_eq_natCast, hlt'.1, hlt'.2,
      bind, Except.bind, pure, Except.pure]
  simp only [mkK11Cursor, List.isEmpty_cons, Bool.not_false, Params.indicesNames, Params.valueNames,
    hbase, List.append_nil, List.isEmpty_nil, Bool.and_self, beq_self_eq_true,
    ↓reduceIte, hsym, hsub, hsel, bind, Except.bind, pure, Except.pure]

private theorem k11_resolveWait1 {sc smW : String} {wm : CudaMode}
    (hwm : Comm.waitMode sc smW = some wm)
    {r tx : Nat} (hr : r < 3) (htx : tx < 3) (rest : List Statement) :
    (mkK11Cursor (k11Names1 r tx) rest).resolveCut (k11Wait1Stmt sc smW)
      (k11Actor r tx) k11SignalRegion =
      .ok (.emitGroup
        ⟨k11Actor r tx, .wait (.word (flagAddr tx r)) .eq 0 (Ordering.cuda.mode wm), .noValue⟩
        [] (fun _ => .ok (mkK11Cursor (k11Names1 r tx) rest))) := by
  unfold Scale.Cursor.resolveCut Scale.Cursor.resolveWait
  have hsym : (k11Names1 r tx).lookup `symm_flag =
      some (.region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩) := rfl
  have hrank : (k11Names1 r tx).lookup `rank = some (.integer (Int.ofNat r)) := rfl
  have htxLk : (k11Names1 r tx).lookup `tx = some (.integer (Int.ofNat tx)) := rfl
  have hw := k11_wordAt_symm_flag (todo := rest) rfl hsym hrank hr
  have hsrc : MemCut.sourceOf (k11Names1 r tx) = .tileScale71e7145 := rfl
  have hstr : WaitCut.strings (k11Names1 r tx) .eq (some (.string sc)) (some (.string smW)) =
      .ok (sc, smW) := by
    unfold WaitCut.strings; rw [hsrc]; rfl
  have hpe : (mkK11Cursor (k11Names1 r tx) rest).peArg (some (.ident `tx)) =
      .ok (some (Int.ofNat tx)) := by
    unfold Scale.Cursor.peArg
    have hev := eval_var_ok (f := (mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) htxLk
    have hbase : Params.valueNames (.ident `tx) = [] := rfl
    simp [hbase, hev, bind, Except.bind, pure, Except.pure]
  have hpeer : MemCut.peer (k11Actor r tx) (k11Names1 r tx) (flagAddr r r) (some (Int.ofNat tx)) =
      .ok (flagAddr tx r) := by
    unfold MemCut.peer
    have hneg : ¬ ((tx : Int) < 0) := by omega
    have hro : MemCut.ranksOf (k11Names1 r tx) = .ok 3 := rfl
    simp [Int.ofNat_eq_natCast, hneg, hro, htx, flagAddr, k11Actor, Agent.rankOf,
      bind, Except.bind, pure, Except.pure]
  have hsig : k11SignalRegion (flagAddr tx r) = some .int32 := by
    simp [k11SignalRegion, flagAddr]
  have hlw : Comm.lowerWait .eq sc smW { MemCut.args (k11Actor r tx) (flagAddr tx r) with value := 0 } =
      some (.events [.wait (.word (flagAddr tx r)) .eq 0 (Ordering.cuda.mode wm)]) :=
    Comm.lowerWait_eq hwm .eq _
  have hev0 : Expr.eval ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (.integer 0) =
      .ok (.integer 0) := eval_int_ok _ (by omega)
  have hthr : WaitCut.threshold .eq 0 = .ok (.eq, 0) := by
    unfold WaitCut.threshold; simp
  simp only [k11Wait1Stmt, bind, Except.bind, pure, Except.pure]
  change (do
    let (scope, sem) ← WaitCut.strings (k11Names1 r tx) .eq (some (.string sc)) (some (.string smW))
    let .integer e ← Expr.eval ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (.integer 0)
      | throw "expected an integer wait threshold"
    let (rel, n) ← WaitCut.threshold .eq e
    let w : Expr.Region ← wordAt (mkK11Cursor (k11Names1 r tx) rest) (.index `symm_flag [.atIndex (.ident `rank)])
    unless w.dtype == TileDType.int && !w.int64 do throw "expected an int32 signal word"
    let pe ← (mkK11Cursor (k11Names1 r tx) rest).peArg (some (.ident `tx))
    if pe == some (-1) && !Bool.false then throw "non-literal peer -1"
    let p ← MemCut.peer (k11Actor r tx) (k11Names1 r tx) w.base pe
    unless k11SignalRegion p = some Frontend.SignalRegion.Reading.int32 do throw "signal layout mismatch"
    let some (.events [e]) := Comm.lowerWait rel scope sem { MemCut.args (k11Actor r tx) p with value := n }
      | throw "unsupported wait scope or semantics"
    return (Next.emitGroup ⟨k11Actor r tx, e, .noValue⟩ [] fun _ => Except.ok (mkK11Cursor (k11Names1 r tx) rest))) = _
  rw [hstr]; simp only [bind, Except.bind]
  rw [hev0]; dsimp only
  rw [hthr]; dsimp only
  rw [hw]; simp only [beq_self_eq_true, Bool.not_false, Bool.and_self, ↓reduceIte]
  rw [hpe]; dsimp only
  have hne1 : (some (Int.ofNat tx) == some (-1)) = Bool.false := by
    simp only [beq_eq_false_iff_ne, ne_eq, Option.some.injEq, Int.ofNat_eq_natCast]; omega
  rw [hne1]; simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
  rw [hpeer]; simp only [hsig, ↓reduceIte]
  rw [hlw]; rfl

private theorem k11_resolveSt1 {sc smS : String} {sm : Dist.Mode}
    (hsm : ∀ a p, Mem.lower .tileScale71e7145 .st sc smS (MemCut.args a p) =
      some (.lanes [[.access .store p sm]]))
    {r tx : Nat} (hr : r < 3) (htx : tx < 3) (rest : List Statement) :
    (mkK11Cursor (k11Names1 r tx) rest).resolveCut (k11St1Stmt sc smS)
      (k11Actor r tx) k11SignalRegion =
      .ok (.emitGroup
        ⟨k11Actor r tx, .access .store (flagAddr tx r) sm, .store (.of .nat 1)⟩
        [] (fun _ => .ok (mkK11Cursor (k11Names1 r tx) rest))) := by
  unfold Scale.Cursor.resolveCut Scale.Cursor.resolveSt
  have hsym : (k11Names1 r tx).lookup `symm_flag =
      some (.region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩) := rfl
  have hrank : (k11Names1 r tx).lookup `rank = some (.integer (Int.ofNat r)) := rfl
  have htxLk : (k11Names1 r tx).lookup `tx = some (.integer (Int.ofNat tx)) := rfl
  have hmc := k11_memCell_symm_flag (todo := rest) rfl hsym hrank hr
  have hpe : (mkK11Cursor (k11Names1 r tx) rest).peArg (some (.ident `tx)) =
      .ok (some (Int.ofNat tx)) := by
    unfold Scale.Cursor.peArg
    have hev := eval_var_ok (f := (mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) htxLk
    have hbase : Params.valueNames (.ident `tx) = [] := rfl
    simp [hbase, hev, bind, Except.bind, pure, Except.pure]
  have hpeer : MemCut.peer (k11Actor r tx) (k11Names1 r tx) (flagAddr r r) (some (Int.ofNat tx)) =
      .ok (flagAddr tx r) := by
    unfold MemCut.peer
    have hneg : ¬ ((tx : Int) < 0) := by omega
    have hro : MemCut.ranksOf (k11Names1 r tx) = .ok 3 := rfl
    simp [Int.ofNat_eq_natCast, hneg, hro, htx, flagAddr, k11Actor, Agent.rankOf,
      bind, Except.bind, pure, Except.pure]
  have hev1 : Expr.eval ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (.integer 1) =
      .ok (.integer (Int.ofNat 1)) := eval_int_ok _ (by omega)
  have hcell : MemCut.signalCell (.integer (Int.ofNat 1)) = .ok (.of .nat 1) :=
    k11_signalCell_nat (by omega)
  have hsrc : MemCut.sourceOf (k11Names1 r tx) = .tileScale71e7145 := rfl
  have hsigOk : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ [
      .pos (.index `symm_flag [.atIndex (.ident `rank)]),
      .pos (.integer 1),
      .keyword `scope (.string sc),
      .keyword `sem (.string smS),
      .keyword `dst_pe (.ident `tx)] = Bool.true := by
    simp [TileSignature.binds]
  simp only [k11St1Stmt, hsigOk, ↓reduceIte]
  change (do
    let r' ← (mkK11Cursor (k11Names1 r tx) rest).memCell (.index `symm_flag [.atIndex (.ident `rank)])
    let p ← MemCut.peer (k11Actor r tx) (k11Names1 r tx) r'.base
      (← (mkK11Cursor (k11Names1 r tx) rest).peArg (some (.ident `tx)))
    let cell ← MemCut.signalCell (← Expr.eval ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (.integer 1))
    let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf (k11Names1 r tx)) .st sc smS (MemCut.args (k11Actor r tx) p)
      | throw "unsupported st order or scope"
    return (Next.emitGroup ⟨k11Actor r tx, e, .store cell⟩ [] fun _ => Except.ok (mkK11Cursor (k11Names1 r tx) rest))) = _
  rw [hmc]; simp only [bind, Except.bind]
  rw [hpe]; dsimp only
  rw [hpeer]; dsimp only
  rw [hev1]; dsimp only
  rw [hcell]; dsimp only
  rw [hsrc, hsm (k11Actor r tx) (flagAddr tx r)]; rfl

private theorem k11_resolveWait2 {sc smW : String} {wm : CudaMode}
    (hwm : Comm.waitMode sc smW = some wm)
    {r tx : Nat} (htx : tx < 3) (rest : List Statement) :
    (mkK11Cursor (k11Names1 r tx) rest).resolveCut (k11Wait2Stmt sc smW)
      (k11Actor r tx) k11SignalRegion =
      .ok (.emitGroup
        ⟨k11Actor r tx, .wait (.word (flagAddr r tx)) .eq 1 (Ordering.cuda.mode wm), .noValue⟩
        [] (fun _ => .ok (mkK11Cursor (k11Names1 r tx) rest))) := by
  unfold Scale.Cursor.resolveCut Scale.Cursor.resolveWait
  have hsym : (k11Names1 r tx).lookup `symm_flag =
      some (.region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩) := rfl
  have htxLk : (k11Names1 r tx).lookup `tx = some (.integer (Int.ofNat tx)) := rfl
  have hw := k11_wordAt_symm_flag (todo := rest) rfl hsym htxLk htx
  have hsrc : MemCut.sourceOf (k11Names1 r tx) = .tileScale71e7145 := rfl
  have hstr : WaitCut.strings (k11Names1 r tx) .eq (some (.string sc)) (some (.string smW)) =
      .ok (sc, smW) := by
    unfold WaitCut.strings; rw [hsrc]; rfl
  have hpeer : MemCut.peer (k11Actor r tx) (k11Names1 r tx) (flagAddr r tx) none =
      .ok (flagAddr r tx) := by
    simp [MemCut.peer, flagAddr, k11Actor, Agent.rankOf]
  have hsig : k11SignalRegion (flagAddr r tx) = some .int32 := by
    simp [k11SignalRegion, flagAddr]
  have hlw : Comm.lowerWait .eq sc smW { MemCut.args (k11Actor r tx) (flagAddr r tx) with value := 1 } =
      some (.events [.wait (.word (flagAddr r tx)) .eq 1 (Ordering.cuda.mode wm)]) :=
    Comm.lowerWait_eq hwm .eq _
  have hev1 : Expr.eval ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (.integer 1) =
      .ok (.integer 1) := eval_int_ok _ (by omega)
  have hthr : WaitCut.threshold .eq 1 = .ok (.eq, 1) := by
    unfold WaitCut.threshold; simp
  simp only [k11Wait2Stmt]
  change (do
    let (scope, sem) ← WaitCut.strings (k11Names1 r tx) .eq (some (.string sc)) (some (.string smW))
    let .integer e ← Expr.eval ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (.integer 1)
      | throw "expected an integer wait threshold"
    let (rel, n) ← WaitCut.threshold .eq e
    let w : Expr.Region ← wordAt (mkK11Cursor (k11Names1 r tx) rest) (.index `symm_flag [.atIndex (.ident `tx)])
    unless w.dtype == TileDType.int && !w.int64 do throw "expected an int32 signal word"
    let pe ← (mkK11Cursor (k11Names1 r tx) rest).peArg none
    if pe == some (-1) && !Bool.true then throw "non-literal peer -1"
    let p ← MemCut.peer (k11Actor r tx) (k11Names1 r tx) w.base pe
    unless k11SignalRegion p = some Frontend.SignalRegion.Reading.int32 do throw "signal layout mismatch"
    let some (.events [e]) := Comm.lowerWait rel scope sem { MemCut.args (k11Actor r tx) p with value := n }
      | throw "unsupported wait scope or semantics"
    return (Next.emitGroup ⟨k11Actor r tx, e, .noValue⟩ [] fun _ => Except.ok (mkK11Cursor (k11Names1 r tx) rest))) = _
  rw [hstr]; simp only [bind, Except.bind]
  rw [hev1]; dsimp only
  rw [hthr]; dsimp only
  rw [hw]; simp only [beq_self_eq_true, Bool.not_false, Bool.and_self, ↓reduceIte]
  simp only [Scale.Cursor.peArg, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
  rw [hpeer]; simp only [hsig, ↓reduceIte]
  rw [hlw]; rfl

private theorem resolveSt_signal_eq {q : Scale.Cursor} {a : Agent} {args : List Argument}
    {value : Value} {sc smS : String} {peE : Option Value}
    {r' : Expr.Region} {pe : Option Int} {p : Addr} {v : Expr.Scalar} {cell : MemCell}
    {e : Event} {n : Name} {cs : List Index}
    (hsig : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args = Bool.true)
    (h0 : scaleArg? args `dst 0 = some (.index n cs))
    (h1 : scaleArg? args `value 1 = some value)
    (h2 : scaleArg? args `scope 2 = some (.string sc))
    (h3 : scaleArg? args `sem 3 = some (.string smS))
    (h4 : MemCut.naLiteral (scaleArg? args `na 4) = Bool.true)
    (h5 : scaleArg? args `dst_pe 5 = peE)
    (hvn : (Params.valueNames value).isEmpty = Bool.true)
    (hmc : q.memCell (.index n cs) = .ok r')
    (hpe : q.peArg peE = .ok pe)
    (hpeer : MemCut.peer a q.names r'.base pe = .ok p)
    (hsq : q.signals.contains n = Bool.true)
    (hev : Expr.eval (q.frame (.single default)) value = .ok v)
    (hcell : MemCut.signalCell v = .ok cell)
    (hsm : Mem.lower (MemCut.sourceOf q.names) .st sc smS (MemCut.args a p) = some (.lanes [[e]])) :
    q.resolveSt a args = .ok (.emitGroup ⟨a, e, .store cell⟩ [] (fun _ => .ok q)) := by
  unfold Scale.Cursor.resolveSt
  simp only [hsig, h0, h1, h2, h3, h4, h5, hvn, hmc, hpe, hpeer, hsq, hev, hcell, hsm,
    Option.getD, ↓reduceIte, bind, Except.bind, pure, Except.pure]

private theorem k11_resolveSt2 {sc smS : String} {sm : Dist.Mode}
    (hsm : ∀ a p, Mem.lower .tileScale71e7145 .st sc smS (MemCut.args a p) =
      some (.lanes [[.access .store p sm]]))
    {rv : Nat} (hrv : rv < 2147483648)
    {r tx : Nat} (htx : tx < 3) (rest : List Statement) :
    (mkK11Cursor (k11Names1 r tx) rest).resolveCut (k11St2Stmt sc smS rv)
      (k11Actor r tx) k11SignalRegion =
      .ok (.emitGroup
        ⟨k11Actor r tx, .access .store (flagAddr r tx) sm, .store (.of .nat rv)⟩
        [] (fun _ => .ok (mkK11Cursor (k11Names1 r tx) rest))) := by
  unfold Scale.Cursor.resolveCut k11St2Stmt
  have hsym : (k11Names1 r tx).lookup `symm_flag =
      some (.region ⟨flagAddr r 0, Expr.denseAxes [3], .int, Bool.false⟩) := rfl
  have htxLk : (k11Names1 r tx).lookup `tx = some (.integer (Int.ofNat tx)) := rfl
  have hpe : (mkK11Cursor (k11Names1 r tx) rest).peArg (some (.neg (.integer 1))) =
      .ok (some (-1)) := by
    unfold Scale.Cursor.peArg
    have hev := eval_neg_int_ok ((mkK11Cursor (k11Names1 r tx) rest).frame (.single default)) (n := 1) (by omega)
    have hbase : Params.valueNames (.neg (.integer 1)) = [] := rfl
    simp [hbase, hev, bind, Except.bind, pure, Except.pure]
  exact resolveSt_signal_eq
    (by simp [TileSignature.binds]) rfl rfl rfl rfl rfl rfl rfl
    (k11_memCell_symm_flag (todo := rest) rfl hsym htxLk htx)
    hpe
    (by simp [MemCut.peer, flagAddr, k11Actor, Agent.rankOf])
    rfl
    (eval_int_ok _ hrv)
    (k11_signalCell_nat hrv)
    (hsm (k11Actor r tx) (flagAddr r tx))

private theorem k11_resolveSync0 (r tx : Nat) :
    (mkK11Cursor (k11Names1 r tx) []).resolveCut k11SyncStmt (k11Actor r tx) k11SignalRegion =
      .ok (.emitGroup
        ⟨k11Actor r tx, .bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩, .noValue⟩
        [] (fun _ => .ok (mkK11Cursor (k11NamesArr r tx) [k11SyncStmt]))) := by
  unfold Scale.Cursor.resolveCut Scale.Cursor.resolveBlockBarrier k11SyncStmt
  have hth : SyncCut.threadsOf (k11Names1 r tx) = .ok 128 := rfl
  have hph : SyncCut.phaseOf (k11Names1 r tx) = .ok 0 := rfl
  have hbe : SyncCut.blockEvent (k11Actor r tx) 128 0 =
      .ok (.bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩) := by
    simpa [SyncCut.half, k11Phase] using SyncCut.blockEvent_eq (c := ⟨r, [0]⟩) (g := tx / 32) (t := tx)
      (threads := 128) 0 (by decide)
  simp only [mkK11Cursor, hth, hph, hbe, bind, Except.bind, pure, Except.pure,
    Scale.Cursor.barrierNext, k11NamesArr]
  rfl

private theorem k11_resolveSync1 (r tx : Nat) :
    (mkK11Cursor (k11NamesArr r tx) []).resolveCut k11SyncStmt (k11Actor r tx) k11SignalRegion =
      .ok (.emitGroup
        ⟨k11Actor r tx, .wait (k11Phase r) .ge 128 (.atomic .cta .acquire), .noValue⟩
        [] (fun _ => .ok (mkK11Cursor (k11NamesDone r tx) []))) := by
  unfold Scale.Cursor.resolveCut Scale.Cursor.resolveBlockBarrier k11SyncStmt
  have hth : SyncCut.threadsOf (k11NamesArr r tx) = .ok 128 := rfl
  have hph : SyncCut.phaseOf (k11NamesArr r tx) = .ok 1 := rfl
  have hbe : SyncCut.blockEvent (k11Actor r tx) 128 1 =
      .ok (.wait (k11Phase r) .ge 128 (.atomic .cta .acquire)) := by
    simpa [SyncCut.half, k11Phase] using SyncCut.blockEvent_eq (c := ⟨r, [0]⟩) (g := tx / 32) (t := tx)
      (threads := 128) 1 (by decide)
  simp only [mkK11Cursor, hth, hph, hbe, bind, Except.bind, pure, Except.pure,
    Scale.Cursor.barrierNext, k11NamesDone]
  rfl

/-- Parameterized mode specification matching a K11 AST variant (`k11Spec`, `k11SpecGpu`,
`k11SpecVolatile`, `k11SpecReset2`). -/
structure K11ModeSpec where
  sc : String
  smW : String
  smS : String
  rv : Nat
  hrv : rv < 2147483648
  wm : CudaMode
  sm : Dist.Mode
  hwm : Comm.waitMode sc smW = some wm
  hsm : ∀ a p, Mem.lower .tileScale71e7145 .st sc smS (MemCut.args a p) =
    some (.lanes [[.access .store p sm]])

/-- Exact `Next` emitted by state `st : Fin 7` of thread `(r, tx)` under `M`. -/
def k11ExpectedNext (M : K11ModeSpec) (r tx : Nat) : Fin 7 → Next (Except String Scale.Cursor)
  | ⟨0, _⟩ =>
    if tx < 3 then
      .emitGroup ⟨k11Actor r tx, .wait (.word (flagAddr tx r)) .eq 0 (Ordering.cuda.mode M.wm), .noValue⟩ []
        (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨1, by decide⟩))
    else
      .emitGroup ⟨k11Actor r tx, .bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
        (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨5, by decide⟩))
  | ⟨1, _⟩ =>
    .emitGroup ⟨k11Actor r tx, .access .store (flagAddr tx r) M.sm, .store (.of .nat 1)⟩ []
      (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨2, by decide⟩))
  | ⟨2, _⟩ =>
    .emitGroup ⟨k11Actor r tx, .wait (.word (flagAddr r tx)) .eq 1 (Ordering.cuda.mode M.wm), .noValue⟩ []
      (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨3, by decide⟩))
  | ⟨3, _⟩ =>
    .emitGroup ⟨k11Actor r tx, .access .store (flagAddr r tx) M.sm, .store (.of .nat M.rv)⟩ []
      (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨4, by decide⟩))
  | ⟨4, _⟩ =>
    .emitGroup ⟨k11Actor r tx, .bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
      (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨5, by decide⟩))
  | ⟨5, _⟩ =>
    .emitGroup ⟨k11Actor r tx, .wait (k11Phase r) .ge 128 (.atomic .cta .acquire), .noValue⟩ []
      (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨6, by decide⟩))
  | ⟨6, _⟩ => .finish

private theorem walkS_invoke_site_true (ctx : Worker) (sigs : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (n : Name) (args : List Argument) (tail : List Statement) (next : Scale.Walk) (lib : Ops.Library)
    (h : Scale.Cursor.site sigs (.invoke n args) = Bool.true) :
    Scale.Nested.walkS ctx sigs chk (.invoke n args) tail next lib =
      .leaf (chk (.invoke n args :: tail)) (.invoke n args :: tail) := by
  simp [Scale.Nested.walkS, Scale.Nested.plain, h]

/-- Exact segment and `next` behavior for every K11 state `st : Fin 7` (for active `tx < 3` at all
`st`, and for inactive `3 ≤ tx < 128` at `st ∈ {0, 5, 6}`). Every K11 segment has empty reads,
empty writes, leaves memory unchanged, and emits `k11ExpectedNext M r tx st` independently of `σ`. -/
private theorem k11_step_eval {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r : Fin 3) (tx : Fin 128) (st : Fin 7)
    (hreach : tx.val < 3 ∨ st.val = 0 ∨ st.val = 5 ∨ st.val = 6) :
    let prog := (k11BaseLaunchOf p w).program (k11Actor r.val tx.val)
    let pc := Except.ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val st)
    (prog.segment pc).agent = k11Actor r.val tx.val ∧
    (∀ σ, (prog.segment pc).run σ = some σ) ∧
    (∀ σ, (prog.segment pc).reads σ = ∅) ∧
    (∀ σ, (prog.segment pc).writes σ = ∅) ∧
    (∀ σ, prog.next pc σ = k11ExpectedNext M r.val tx.val st) := by
  have hth : k11ThreadsOf p (k11Args r.val tx.val).threadAgent = some (k11Args r.val tx.val) := by
    rw [k11Args_agent]; exact k11Threads_eq_of hof r tx
  set cur := k11PC M.sc M.smW M.smS M.rv r.val tx.val st
  have hnoLoop : Macro.anyNestedList (Unroll.loopHides cur.signals) cur.todo = Bool.false := by
    fin_cases st <;> rfl
  have hbr := Scale.Nested.threadLaunchAt_program_nested (plan := k11Plan) (env := k11Env w)
    (σ := k11EmptyState 3) (threads := k11ThreadsOf p) (body := k11KernelBody p)
    (signals := [`symm_flag]) (floats := none) hth (p := cur) (Or.inl hnoLoop)
  rw [k11Args_agent] at hbr
  set a := k11Args r.val tx.val
  set lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k11Plan
  have hsegEq : ((k11BaseLaunchOf p w).program (k11Actor r.val tx.val)).segment (.ok cur) =
      (Scale.Nested.program a.worker a.signalRegion lib).segment (.ok cur) := hbr.1
  have hnxtEq : ∀ σ, ((k11BaseLaunchOf p w).program (k11Actor r.val tx.val)).next (.ok cur) σ =
      (Scale.Nested.program a.worker a.signalRegion lib).next (.ok cur) σ := hbr.2
  -- Show walk produces `(fOut, restOut)` with empty reads/writes and unchanged memory, and cutAfter = expected
  suffices hwalk : ∀ σ,
      ∃ fOut restOut,
        (Scale.Nested.walk a.worker a.signalRegion cur lib).run (cur.frame σ) = .ok (fOut, restOut) ∧
        fOut.memory = σ ∧
        (Scale.Nested.walk a.worker a.signalRegion cur lib).reads (cur.frame σ) = ∅ ∧
        (Scale.Nested.walk a.worker a.signalRegion cur lib).writes (cur.frame σ) = ∅ ∧
        (Scale.Nested.resume cur restOut).cutAfter a.worker a.signalRegion fOut =
          .ok (k11ExpectedNext M r.val tx.val st) by
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · rw [hsegEq]; exact k11Args_agent r.val tx.val
    · intro σ
      rw [hsegEq]
      obtain ⟨fOut, restOut, hrun, hmem, _, _, _⟩ := hwalk σ
      simp only [Scale.Nested.program, Scale.Walk.fx, Exec.Fx.segment, Functor.map, Except.map]
      have hff : { (cur.frame (.single default)) with memory := σ } = cur.frame σ := rfl
      rw [hff, hrun]
      simp only [Except.toOption, Option.map, hmem]
    · intro σ
      rw [hsegEq]
      obtain ⟨_, _, _, _, hreads, _, _⟩ := hwalk σ
      exact hreads
    · intro σ
      rw [hsegEq]
      obtain ⟨_, _, _, _, _, hwrites, _⟩ := hwalk σ
      exact hwrites
    · intro σ
      rw [hnxtEq]
      obtain ⟨fOut, restOut, hrun, _, _, _, hcut⟩ := hwalk σ
      show (Except.ok cur >>= fun p =>
        (Scale.Nested.walk a.worker a.signalRegion p lib).run (p.frame σ) >>= fun fr =>
        (Scale.Nested.resume p fr.2).cutAfter a.worker a.signalRegion fr.1).toOption.getD .finish = _
      simp only [bind, Except.bind, hrun, hcut, Except.toOption, Option.getD]
  intro σ
  have hctxAgent : a.worker.agent = k11Actor r.val tx.val := k11Args_agent r.val tx.val
  have hsigReg : a.signalRegion = k11SignalRegion := rfl
  -- Helper for flat empty-prefix states (`cur.localPrefix = .ok []`)
  have flatEmpty : ∀ (c : Scale.Cursor) (nxt : Next (Except String Scale.Cursor)),
      c.pending = none → c.code = [] → c.localPrefix = .ok [] →
      c.cutAfter a.worker a.signalRegion (c.frame σ) = .ok nxt →
      (Scale.Nested.walk a.worker a.signalRegion c lib).run (c.frame σ) = .ok (c.frame σ, c.rest) ∧
      (Scale.Nested.walk a.worker a.signalRegion c lib).reads (c.frame σ) = ∅ ∧
      (Scale.Nested.walk a.worker a.signalRegion c lib).writes (c.frame σ) = ∅ := by
    intro c nxt hpend hcode hlp hcut
    have hflat : Macro.anyNestedList (Scale.Cursor.site c.signals) c.code = Bool.false := by
      rw [hcode]; rfl
    have hfxNil : (c.effect a.worker lib).run (c.frame σ) = .ok (c.frame σ) := by
      unfold Scale.Cursor.effect
      rw [hlp, hpend]
      simp only [LocalWord.writeback, Exec.Fx.seq, Exec.Fx.ok, bind, Except.bind]
      rw [Exec.stmtsFx.eq_def]; rfl
    have hfxR : (c.effect a.worker lib).reads (c.frame σ) = ∅ := by
      unfold Scale.Cursor.effect
      rw [hlp, hpend]
      simp only [LocalWord.writeback, Exec.Fx.seq, Exec.Fx.ok]
      rw [Exec.stmtsFx.eq_def]; exact Set.empty_union _
    have hfxW : (c.effect a.worker lib).writes (c.frame σ) = ∅ := by
      unfold Scale.Cursor.effect
      rw [hlp, hpend]
      simp only [LocalWord.writeback, Exec.Fx.seq, Exec.Fx.ok]
      rw [Exec.stmtsFx.eq_def]; exact Set.empty_union _
    refine ⟨?_, ?_, ?_⟩
    · unfold Scale.Nested.walk; rw [if_neg (by rw [hflat]; decide)]
      simp only [Scale.Nested.flat, Scale.Cursor.checkedEffect, Exec.Fx.seq, Exec.Fx.cond,
        Exec.Fx.ok, Functor.map, Except.map, bind, Except.bind, hfxNil, hcut]
    · unfold Scale.Nested.walk; rw [if_neg (by rw [hflat]; decide)]
      simp only [Scale.Nested.flat, Scale.Cursor.checkedEffect, Exec.Fx.seq, Exec.Fx.cond,
        Exec.Fx.ok, hfxNil, hfxR, hcut, Set.empty_union, Set.union_empty]
    · unfold Scale.Nested.walk; rw [if_neg (by rw [hflat]; decide)]
      simp only [Scale.Nested.flat, Scale.Cursor.checkedEffect, Exec.Fx.seq, Exec.Fx.cond,
        Exec.Fx.ok, hfxNil, hfxW, hcut, Set.empty_union, Set.union_empty]
  fin_cases st
  · -- st = 0: prelude assignments + branch1 (+ branch2 if tx ≥ 3)
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := rfl
    have hw0 : Scale.Nested.walk a.worker a.signalRegion cur lib =
        .seq (LocalWord.writeback a.worker none)
          (Scale.Nested.walkL a.worker [`symm_flag]
            (Scale.Nested.check a.worker a.signalRegion cur)
            (k11LoweredBody M.sc M.smW M.smS M.rv r.val tx.val) []
            (.leaf (Scale.Nested.check a.worker a.signalRegion cur []) []) lib) := by
      unfold Scale.Nested.walk; rw [if_pos hnest]; rfl
    rw [hw0]
    let f0 := cur.frame σ
    let f1 := { f0 with names := (MemCut.ranksName, .integer (Int.ofNat 3)) :: f0.names }
    let f2 := { f1 with names := (SyncCut.threadsName, .integer (Int.ofNat 128)) :: f1.names }
    let f3 := { f2 with names := (`rank, .integer (Int.ofNat r.val)) :: f2.names }
    let f4 := { f3 with names := (`tx, .integer (Int.ofNat tx.val)) :: f3.names }
    have hf4Names : f4.names = k11Names1 r.val tx.val := rfl
    have hf4Mem : f4.memory = σ := rfl
    have hfx1 := k11_assign_var_fx a.worker lib (x := MemCut.ranksName) (n := 3) (by omega) f0 (by change MemCut.ranksName ∉ k11Fixed; decide) rfl
    have hfx2 := k11_assign_var_fx a.worker lib (x := SyncCut.threadsName) (n := 128) (by omega) f1 (by change SyncCut.threadsName ∉ k11Fixed; decide) rfl
    have hfx3 := k11_assign_var_fx a.worker lib (x := `rank) (n := r.val) (by have := r.isLt; omega) f2 (by change `rank ∉ k11Fixed; decide) rfl
    have hfx4 := k11_assign_var_fx a.worker lib (x := `tx) (n := tx.val) (by have := tx.isLt; omega) f3 (by change `tx ∉ k11Fixed; decide) rfl
    dsimp only [f1, f2, f3, f4] at hfx2 hfx3 hfx4
    have hcond : Expr.eval f4 (.binary .lt (.ident `tx) (.integer 3)) =
        .ok (.boolean (decide ((Int.ofNat tx.val) < 3))) :=
      eval_lt_ok (eval_var_ok (by rw [hf4Names]; rfl)) (eval_int_ok f4 (by omega))
    have hcondR : Expr.evalReads f4 (.binary .lt (.ident `tx) (.integer 3)) = ∅ := by
      rw [evalReads_lt, evalReads_ident, evalReads_int, Set.union_empty]
    dsimp only [f1, f2, f3, f4] at hcond hcondR
    have hcondRef : (Params.valueRefs (.binary .lt (.ident `tx) (.integer 3))).any [`symm_flag].contains = Bool.false := rfl
    have hsiteB1 : Scale.Cursor.site [`symm_flag] (k11Branch1 M.sc M.smW M.smS) = Bool.false := rfl
    have hsiteB2 : Scale.Cursor.site [`symm_flag] (k11Branch2 M.sc M.smW M.smS M.rv) = Bool.false := rfl
    have hnestW1 : Macro.anyNested (Scale.Cursor.site [`symm_flag]) (k11Wait1Stmt M.sc M.smW) = Bool.true := rfl
    have hnestW2 : Macro.anyNested (Scale.Cursor.site [`symm_flag]) (k11Wait2Stmt M.sc M.smW) = Bool.true := rfl
    have hsiteW1 : Scale.Cursor.site [`symm_flag] (k11Wait1Stmt M.sc M.smW) = Bool.true := rfl
    have hsiteSy : Scale.Cursor.site [`symm_flag] k11SyncStmt = Bool.true := rfl
    by_cases htx3 : tx.val < 3
    · -- Active thread (`tx < 3`): stops at `k11Wait1Stmt`
      have hdecT : decide ((Int.ofNat tx.val) < 3) = Bool.true := by
        rw [Int.ofNat_eq_natCast]; exact decide_eq_true (by omega)
      have hcut1 : (Scale.Nested.resume cur
          [k11Wait1Stmt M.sc M.smW, k11St1Stmt M.sc M.smS,
           k11Branch2 M.sc M.smW M.smS M.rv, k11SyncStmt]).cutAfter a.worker a.signalRegion f4 =
          .ok (k11ExpectedNext M r.val tx.val ⟨0, by decide⟩) := by
        unfold Scale.Cursor.cutAfter Scale.Nested.resume Scale.Cursor.rest Scale.Cursor.start
        simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, hf4Names, hctxAgent, hsigReg,
          k11ExpectedNext, if_pos htx3]
        exact k11_resolveWait1 M.hwm r.isLt htx3 _
      have hchk1 : Scale.Nested.check a.worker a.signalRegion cur
          [k11Wait1Stmt M.sc M.smW, k11St1Stmt M.sc M.smS,
           k11Branch2 M.sc M.smW M.smS M.rv, k11SyncStmt] f4 = .ok () := by
        unfold Scale.Nested.check; rw [hcut1]; rfl
      dsimp only [f1, f2, f3, f4, k11Wait1Stmt] at hchk1
      refine ⟨f4, [k11Wait1Stmt M.sc M.smW, k11St1Stmt M.sc M.smS,
        k11Branch2 M.sc M.smW M.smS M.rv, k11SyncStmt], ?_, hf4Mem, ?_, ?_, hcut1⟩
      · simp only [Scale.Walk.seq, LocalWord.writeback, Exec.Fx.ok, Scale.Nested.walkL, Scale.Nested.walkS,
          Scale.Nested.plain, k11LoweredBody, k11Branch1, MemCut.declareRanks, SyncCut.declareThreads,
          Scale.Cursor.site, hcondRef, hnestW1, Macro.anyNested, Macro.anyNestedList,
          Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
          bind, Except.bind, List.cons_append, List.nil_append]
        rw [hfx1.1]; dsimp only
        rw [hfx2.1]; dsimp only
        rw [hfx3.1]; dsimp only
        rw [hfx4.1]; dsimp only
        simp only [Scale.Walk.cond, hcond, hdecT, bind, Except.bind]
        rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
              (k11Wait1Stmt M.sc M.smW) _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteW1]
        simp only [Scale.Walk.leaf, hchk1, Functor.map, Except.map]; rfl
      · simp only [Scale.Walk.seq, Scale.Walk.fx, Exec.Fx.seq, LocalWord.writeback, Exec.Fx.ok,
          Scale.Nested.walkL, Scale.Nested.walkS,
          Scale.Nested.plain, k11LoweredBody, k11Branch1, MemCut.declareRanks, SyncCut.declareThreads,
          Scale.Cursor.site, hcondRef, hnestW1, Macro.anyNested, Macro.anyNestedList,
          Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
          List.cons_append, List.nil_append, Set.empty_union]
        rw [hfx1.2.1, hfx1.1, Set.empty_union]; dsimp only
        rw [hfx2.2.1, hfx2.1, Set.empty_union]; dsimp only
        rw [hfx3.2.1, hfx3.1, Set.empty_union]; dsimp only
        rw [hfx4.2.1, hfx4.1, Set.empty_union]; dsimp only
        simp only [Scale.Walk.cond, Scale.Walk.fx, Exec.Fx.cond, hcond, hcondR, hdecT, Set.empty_union]
        rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
              (k11Wait1Stmt M.sc M.smW) _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteW1]
        simp only [Scale.Walk.leaf, Exec.Fx.cond, Exec.Fx.ok, hchk1, Set.empty_union]
      · simp only [Scale.Walk.seq, Scale.Walk.fx, Exec.Fx.seq, LocalWord.writeback, Exec.Fx.ok,
          Scale.Nested.walkL, Scale.Nested.walkS,
          Scale.Nested.plain, k11LoweredBody, k11Branch1, MemCut.declareRanks, SyncCut.declareThreads,
          Scale.Cursor.site, hcondRef, hnestW1, Macro.anyNested, Macro.anyNestedList,
          Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
          List.cons_append, List.nil_append, Set.empty_union]
        rw [hfx1.2.2, hfx1.1, Set.empty_union]; dsimp only
        rw [hfx2.2.2, hfx2.1, Set.empty_union]; dsimp only
        rw [hfx3.2.2, hfx3.1, Set.empty_union]; dsimp only
        rw [hfx4.2.2, hfx4.1, Set.empty_union]; dsimp only
        simp only [Scale.Walk.cond, Scale.Walk.fx, Exec.Fx.cond, hcond, hdecT]
        rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
              (k11Wait1Stmt M.sc M.smW) _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteW1]
        simp only [Scale.Walk.leaf, Exec.Fx.cond, Exec.Fx.ok, hchk1, Set.empty_union]
    · -- Inactive thread (`3 ≤ tx < 128`): splices both branches to `[]`, stops at `k11SyncStmt`
      have hdecF : decide ((Int.ofNat tx.val) < 3) = Bool.false := by
        rw [Int.ofNat_eq_natCast]; exact decide_eq_false (by omega)
      have hcutS : (Scale.Nested.resume cur [k11SyncStmt]).cutAfter a.worker a.signalRegion f4 =
          .ok (k11ExpectedNext M r.val tx.val ⟨0, by decide⟩) := by
        unfold Scale.Cursor.cutAfter Scale.Nested.resume Scale.Cursor.rest Scale.Cursor.start
        simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, hf4Names, hctxAgent, hsigReg,
          k11ExpectedNext, if_neg htx3]
        exact k11_resolveSync0 r.val tx.val
      have hchkS : Scale.Nested.check a.worker a.signalRegion cur [k11SyncStmt] f4 = .ok () := by
        unfold Scale.Nested.check; rw [hcutS]; rfl
      dsimp only [f1, f2, f3, f4, k11SyncStmt] at hchkS
      refine ⟨f4, [k11SyncStmt], ?_, hf4Mem, ?_, ?_, hcutS⟩
      · simp only [Scale.Walk.seq, LocalWord.writeback, Exec.Fx.ok, Scale.Nested.walkL, Scale.Nested.walkS,
          Scale.Nested.plain, k11LoweredBody, k11Branch1, k11Branch2, MemCut.declareRanks, SyncCut.declareThreads,
          Scale.Cursor.site, hcondRef, hnestW1, hnestW2, Macro.anyNested, Macro.anyNestedList,
          Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
          bind, Except.bind, List.cons_append, List.nil_append]
        rw [hfx1.1]; dsimp only
        rw [hfx2.1]; dsimp only
        rw [hfx3.1]; dsimp only
        rw [hfx4.1]; dsimp only
        simp only [Scale.Walk.cond, hcond, hdecF, bind, Except.bind]
        rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
              k11SyncStmt _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteSy]
        simp only [Scale.Walk.leaf, hchkS, Functor.map, Except.map]; rfl
      · simp only [Scale.Walk.seq, Scale.Walk.fx, Exec.Fx.seq, LocalWord.writeback, Exec.Fx.ok,
          Scale.Nested.walkL, Scale.Nested.walkS,
          Scale.Nested.plain, k11LoweredBody, k11Branch1, k11Branch2, MemCut.declareRanks, SyncCut.declareThreads,
          Scale.Cursor.site, hcondRef, hnestW1, hnestW2, Macro.anyNested, Macro.anyNestedList,
          Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
          List.cons_append, List.nil_append, Set.empty_union]
        rw [hfx1.2.1, hfx1.1, Set.empty_union]; dsimp only
        rw [hfx2.2.1, hfx2.1, Set.empty_union]; dsimp only
        rw [hfx3.2.1, hfx3.1, Set.empty_union]; dsimp only
        rw [hfx4.2.1, hfx4.1, Set.empty_union]; dsimp only
        simp only [Scale.Walk.cond, Scale.Walk.fx, Exec.Fx.cond, hcond, hcondR, hdecF, Set.empty_union]
        rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
              k11SyncStmt _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteSy]
        simp only [Scale.Walk.leaf, Exec.Fx.cond, Exec.Fx.ok, hchkS, Set.empty_union]
      · simp only [Scale.Walk.seq, Scale.Walk.fx, Exec.Fx.seq, LocalWord.writeback, Exec.Fx.ok,
          Scale.Nested.walkL, Scale.Nested.walkS,
          Scale.Nested.plain, k11LoweredBody, k11Branch1, k11Branch2, MemCut.declareRanks, SyncCut.declareThreads,
          Scale.Cursor.site, hcondRef, hnestW1, hnestW2, Macro.anyNested, Macro.anyNestedList,
          Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
          List.cons_append, List.nil_append, Set.empty_union]
        rw [hfx1.2.2, hfx1.1, Set.empty_union]; dsimp only
        rw [hfx2.2.2, hfx2.1, Set.empty_union]; dsimp only
        rw [hfx3.2.2, hfx3.1, Set.empty_union]; dsimp only
        rw [hfx4.2.2, hfx4.1, Set.empty_union]; dsimp only
        simp only [Scale.Walk.cond, Scale.Walk.fx, Exec.Fx.cond, hcond, hdecF]
        rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
              k11SyncStmt _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteSy]
        simp only [Scale.Walk.leaf, Exec.Fx.cond, Exec.Fx.ok, hchkS, Set.empty_union]
  · -- st = 1 (active only): flat segment at `k11St1Stmt`
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have htx3 : tx.val < 3 := by rcases hreach with h | h | h | h <;> first | exact h | omega
    have hcut : cur.cutAfter a.worker a.signalRegion (cur.frame σ) =
        .ok (k11ExpectedNext M r.val tx.val ⟨1, by decide⟩) := by
      unfold Scale.Cursor.cutAfter Scale.Cursor.rest Scale.Cursor.start
      simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, Scale.Cursor.frame, hctxAgent, hsigReg, k11ExpectedNext]
      exact k11_resolveSt1 M.hsm r.isLt htx3 _
    obtain ⟨hr1, hr2, hr3⟩ := flatEmpty cur _ rfl rfl rfl hcut
    exact ⟨cur.frame σ, cur.rest, hr1, rfl, hr2, hr3, hcut⟩
  · -- st = 2 (active only): nested branch2 stops at `k11Wait2Stmt`
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have htx3 : tx.val < 3 := by rcases hreach with h | h | h | h <;> first | exact h | omega
    have hnest : Macro.anyNestedList (Scale.Cursor.site cur.signals) cur.code = Bool.true := rfl
    have hw2 : Scale.Nested.walk a.worker a.signalRegion cur lib =
        .seq (LocalWord.writeback a.worker none)
          (Scale.Nested.walkL a.worker [`symm_flag]
            (Scale.Nested.check a.worker a.signalRegion cur)
            [k11Branch2 M.sc M.smW M.smS M.rv, k11SyncStmt] []
            (.leaf (Scale.Nested.check a.worker a.signalRegion cur []) []) lib) := by
      unfold Scale.Nested.walk; rw [if_pos hnest]; rfl
    rw [hw2]
    let f0 := cur.frame σ
    have hcond : Expr.eval f0 (.binary .lt (.ident `tx) (.integer 3)) =
        .ok (.boolean (decide ((Int.ofNat tx.val) < 3))) :=
      eval_lt_ok (eval_var_ok rfl) (eval_int_ok f0 (by omega))
    have hdecT : decide ((Int.ofNat tx.val) < 3) = Bool.true := by
      rw [Int.ofNat_eq_natCast]; exact decide_eq_true (by omega)
    have hcondR : Expr.evalReads f0 (.binary .lt (.ident `tx) (.integer 3)) = ∅ := by
      rw [evalReads_lt, evalReads_ident, evalReads_int, Set.union_empty]
    have hcut2 : (Scale.Nested.resume cur
        [k11Wait2Stmt M.sc M.smW, k11St2Stmt M.sc M.smS M.rv, k11SyncStmt]).cutAfter
        a.worker a.signalRegion f0 = .ok (k11ExpectedNext M r.val tx.val ⟨2, by decide⟩) := by
      unfold Scale.Cursor.cutAfter Scale.Nested.resume Scale.Cursor.rest Scale.Cursor.start
      simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, f0, Scale.Cursor.frame, hctxAgent, hsigReg,
        k11ExpectedNext]
      exact k11_resolveWait2 M.hwm htx3 _
    have hchk2 : Scale.Nested.check a.worker a.signalRegion cur
        [k11Wait2Stmt M.sc M.smW, k11St2Stmt M.sc M.smS M.rv, k11SyncStmt] f0 = .ok () := by
      unfold Scale.Nested.check; rw [hcut2]; rfl
    dsimp only [f0, k11Wait2Stmt] at hcond hcondR hchk2
    have hcondRef : (Params.valueRefs (.binary .lt (.ident `tx) (.integer 3))).any [`symm_flag].contains = Bool.false := rfl
    have hnestW2 : Macro.anyNested (Scale.Cursor.site [`symm_flag]) (k11Wait2Stmt M.sc M.smW) = Bool.true := rfl
    have hsiteW2 : Scale.Cursor.site [`symm_flag] (k11Wait2Stmt M.sc M.smW) = Bool.true := rfl
    refine ⟨f0, [k11Wait2Stmt M.sc M.smW, k11St2Stmt M.sc M.smS M.rv, k11SyncStmt],
      ?_, rfl, ?_, ?_, hcut2⟩
    · simp only [Scale.Walk.seq, LocalWord.writeback, Exec.Fx.ok, Scale.Nested.walkL, Scale.Nested.walkS,
        k11Branch2, Scale.Cursor.site, hcondRef, hnestW2,
        Macro.anyNestedList,
        Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
        Scale.Walk.cond, hcond, hdecT, bind, Except.bind, List.cons_append, List.nil_append]
      rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
            (k11Wait2Stmt M.sc M.smW) _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteW2]
      simp only [Scale.Walk.leaf, hchk2, Functor.map, Except.map]; rfl
    · simp only [Scale.Walk.seq, Scale.Walk.fx, Exec.Fx.seq, LocalWord.writeback, Exec.Fx.ok, Exec.Fx.cond,
        Scale.Nested.walkL, Scale.Nested.walkS,
        k11Branch2, Scale.Cursor.site, hcondRef, hnestW2,
        Macro.anyNestedList,
        Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
        Scale.Walk.cond, hcond, hcondR, hdecT,
        List.cons_append, List.nil_append, Set.empty_union]
      rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
            (k11Wait2Stmt M.sc M.smW) _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteW2]
      simp only [Scale.Walk.leaf, Exec.Fx.cond, Exec.Fx.ok, hchk2, Set.empty_union]
    · simp only [Scale.Walk.seq, Scale.Walk.fx, Exec.Fx.seq, LocalWord.writeback, Exec.Fx.ok, Exec.Fx.cond,
        Scale.Nested.walkL, Scale.Nested.walkS,
        k11Branch2, Scale.Cursor.site, hcondRef, hnestW2,
        Macro.anyNestedList,
        Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.true_or,
        Scale.Walk.cond, hcond, hdecT,
        List.cons_append, List.nil_append, Set.empty_union]
      rw [show Scale.Nested.walkS a.worker [`symm_flag] (Scale.Nested.check a.worker a.signalRegion cur)
            (k11Wait2Stmt M.sc M.smW) _ _ lib = _ from walkS_invoke_site_true _ _ _ _ _ _ _ _ hsiteW2]
      simp only [Scale.Walk.leaf, Exec.Fx.cond, Exec.Fx.ok, hchk2, Set.empty_union]
  · -- st = 3 (active only): flat segment at `k11St2Stmt`
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have htx3 : tx.val < 3 := by rcases hreach with h | h | h | h <;> first | exact h | omega
    have hcut : cur.cutAfter a.worker a.signalRegion (cur.frame σ) =
        .ok (k11ExpectedNext M r.val tx.val ⟨3, by decide⟩) := by
      unfold Scale.Cursor.cutAfter Scale.Cursor.rest Scale.Cursor.start
      simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, Scale.Cursor.frame, hctxAgent, hsigReg, k11ExpectedNext]
      exact k11_resolveSt2 M.hsm M.hrv htx3 _
    obtain ⟨hr1, hr2, hr3⟩ := flatEmpty cur _ rfl rfl rfl hcut
    exact ⟨cur.frame σ, cur.rest, hr1, rfl, hr2, hr3, hcut⟩
  · -- st = 4 (active only): flat segment at `k11SyncStmt` (phase 0)
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have hcut : cur.cutAfter a.worker a.signalRegion (cur.frame σ) =
        .ok (k11ExpectedNext M r.val tx.val ⟨4, by decide⟩) := by
      unfold Scale.Cursor.cutAfter Scale.Cursor.rest Scale.Cursor.start
      simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, Scale.Cursor.frame, hctxAgent, hsigReg, k11ExpectedNext]
      exact k11_resolveSync0 r.val tx.val
    obtain ⟨hr1, hr2, hr3⟩ := flatEmpty cur _ rfl rfl rfl hcut
    exact ⟨cur.frame σ, cur.rest, hr1, rfl, hr2, hr3, hcut⟩
  · -- st = 5 (all threads): flat segment at `k11SyncStmt` (phase 1)
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have hcut : cur.cutAfter a.worker a.signalRegion (cur.frame σ) =
        .ok (k11ExpectedNext M r.val tx.val ⟨5, by decide⟩) := by
      unfold Scale.Cursor.cutAfter Scale.Cursor.rest Scale.Cursor.start
      simp only [cur, k11PC, mkK11Cursor, Scale.Cursor.site, Scale.Cursor.frame, hctxAgent, hsigReg, k11ExpectedNext]
      exact k11_resolveSync1 r.val tx.val
    obtain ⟨hr1, hr2, hr3⟩ := flatEmpty cur _ rfl rfl rfl hcut
    exact ⟨cur.frame σ, cur.rest, hr1, rfl, hr2, hr3, hcut⟩
  · -- st = 6 (all threads): flat finish
    dsimp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at cur hreach ⊢
    have hcut : cur.cutAfter a.worker a.signalRegion (cur.frame σ) = .ok .finish := rfl
    obtain ⟨hr1, hr2, hr3⟩ := flatEmpty cur _ rfl rfl rfl hcut
    exact ⟨cur.frame σ, cur.rest, hr1, rfl, hr2, hr3, hcut⟩

/-! ## 4. K11 Modes, Run Invariant, `SoundLaunch`, `DRF`, `NoFault`, `HB`, and `Post` -/

def k11SysMode (rv : Nat) (hrv : rv < 2147483648) : K11ModeSpec where
  sc := "sys"
  smW := "acquire"
  smS := "release"
  rv := rv
  hrv := hrv
  wm := .atomic .sys .acquire
  sm := .atomic .sys .release
  hwm := rfl
  hsm := fun _ _ => rfl

def k11MainMode : K11ModeSpec := k11SysMode 0 (by omega)

/-- Precondition for single-round K11: every `symm_flag[r, p]` starts at `0`. -/
def K11FreshFlags (s : DistState) : Prop :=
  ∀ r p : Fin 3, s.cell (flagAddr r.val p.val) = .of .nat 0

/-- Postcondition for single-round K11: every `symm_flag[r, p]` returns to `0`. -/
def K11FlagsZero (s : DistState) : Prop :=
  ∀ r p : Fin 3, s.cell (flagAddr r.val p.val) = .of .nat 0

/-- Per-actor phase progress counter `0..7` in a K11 run:
- Active (`tx < 3`): `0` (before wait1), `1` (after wait1, before st1), `2` (after st1, before wait2),
  `3` (after wait2, before st2), `4` (after st2, before sync0), `5` (after sync0, before sync1),
  `6` (after sync1, before finish), `7` (finished).
- Inactive (`3 ≤ tx < 128`): `0` (before sync0), `5` (after sync0, before sync1),
  `6` (after sync1, before finish), `7` (finished). -/
private def k11CursorOfStage (M : K11ModeSpec) (r tx stage : Nat) (waiting : Bool) :
    Option (VeriTile.Dist.Cursor (Except String Scale.Cursor)) :=
  if h : stage < 7 then
    if waiting then
      (k11ExpectedNext M r tx ⟨stage, h⟩).cursor
    else
      some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv r tx ⟨stage, h⟩)))
  else
    none

/-- Full list of trace events issued by actor `(r, tx)` under `M`. -/
private def k11ActorTrace (M : K11ModeSpec) (r tx : Nat) : List (Agent × Event) :=
  let a := k11Actor r tx
  if tx < 3 then
    [(a, .wait (.word (flagAddr tx r)) .eq 0 (Ordering.cuda.mode M.wm)),
     (a, .access .store (flagAddr tx r) M.sm),
     (a, .wait (.word (flagAddr r tx)) .eq 1 (Ordering.cuda.mode M.wm)),
     (a, .access .store (flagAddr r tx) M.sm),
     (a, .bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩),
     (a, .wait (k11Phase r) .ge 128 (.atomic .cta .acquire))]
  else
    [(a, .bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩),
     (a, .wait (k11Phase r) .ge 128 (.atomic .cta .acquire))]

/-- Prefix length of `k11ActorTrace M r tx` already emitted at stage `st`. -/
private def k11EmittedCount (tx st : Nat) : Nat :=
  if tx < 3 then min st 6
  else if st < 5 then 0 else if st = 5 then 1 else 2

/-- Next stage after firing the emission at stage `st`. -/
private def k11NextStage (tx st : Nat) : Nat :=
  if st = 0 ∧ ¬ (tx < 3) then 5 else st + 1

private theorem k11ActorTrace_take_next (M : K11ModeSpec) (r tx st : Nat)
    (hst : st < 6) (hreach : tx < 3 ∨ st = 0 ∨ st = 5) :
    (k11ActorTrace M r tx).take (k11EmittedCount tx (k11NextStage tx st)) =
      (k11ActorTrace M r tx).take (k11EmittedCount tx st) ++
        match k11ExpectedNext M r tx ⟨st, by omega⟩ with
        | .emitGroup h _ _ => [(h.actor, h.event)]
        | .finish => [] := by
  by_cases htx : tx < 3
  · have hst' : st = 0 ∨ st = 1 ∨ st = 2 ∨ st = 3 ∨ st = 4 ∨ st = 5 := by omega
    rcases hst' with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [k11ActorTrace, k11EmittedCount, k11NextStage, k11ExpectedNext, htx]
  · rcases hreach with h | rfl | rfl
    · exact absurd h htx
    · simp [k11ActorTrace, k11EmittedCount, k11NextStage, k11ExpectedNext, htx]
    · simp [k11ActorTrace, k11EmittedCount, k11NextStage, k11ExpectedNext, htx]

/-- Base run invariant for `k11BaseLaunchOf p w` from ANY initial state `init` (no `K11FreshFlags`
required): tracks exact per-thread stage, per-actor trace prefix, zero pending transfers, and empty
segment footprints. This alone suffices for `SoundLaunch` (`k11_rosters`) and `DRF`! -/
private structure K11BaseInv (M : K11ModeSpec) (s : Config (Except String Scale.Cursor)) : Type where
  pending_nil : s.pending = []
  stage : Fin 3 → Fin 128 → Nat × Bool
  stage_valid : ∀ r tx,
    let st := (stage r tx).1
    let wt := (stage r tx).2
    st ≤ 7 ∧ (tx.val < 3 ∨ st = 0 ∨ st = 5 ∨ st = 6 ∨ st = 7) ∧ (wt = Bool.true → st < 6)
  pc_in : ∀ r tx,
    s.pc (k11Actor r.val tx.val) = k11CursorOfStage M r.val tx.val (stage r tx).1 (stage r tx).2
  pc_out : ∀ a, (∀ r : Fin 3, ∀ tx : Fin 128, a ≠ k11Actor r.val tx.val) → s.pc a = none
  trace_in : ∀ r tx,
    s.trace.filter (fun y => decide (y.1 = k11Actor r.val tx.val)) =
      (k11ActorTrace M r.val tx.val).take (k11EmittedCount tx.val (stage r tx).1)
  trace_out : ∀ a, (∀ r : Fin 3, ∀ tx : Fin 128, a ≠ k11Actor r.val tx.val) →
    s.trace.filter (fun y => decide (y.1 = a)) = []
  hist_access : ∀ o ∈ s.history,
    (∀ a rd wr, o = .segment a rd wr → rd = ∅ ∧ wr = ∅) ∧
    (∀ a t st, o ≠ .delivered a t st) ∧
    (∀ a em, o = .issued a em →
      ∃ r : Fin 3, ∃ tx : Fin 128, a = k11Actor r.val tx.val ∧ em.actor = a ∧
        (a, em.event) ∈ k11ActorTrace M r.val tx.val)

private def k11BaseInv_init {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p M.sc M.smW M.smS M.rv)
    (w : CellWrites) (init : DistState) :
    K11BaseInv M ((k11BaseLaunchOf p w).initial init) where
  pending_nil := rfl
  stage _ _ := (0, Bool.false)
  stage_valid _ _ := ⟨by omega, Or.inr (Or.inl rfl), fun h => by cases h⟩
  pc_in r tx := by
    simp only [Launch.initial, k11_start_of hof hbp w r tx, Option.map_some, k11CursorOfStage]
    rfl
  pc_out a ha := by
    simp only [Launch.initial, k11_start_none_of hof w ha, Option.map_none]
  trace_in r tx := by
    simp [Launch.initial, Machine.trace, k11EmittedCount]
  trace_out a _ := by
    simp [Launch.initial, Machine.trace]
  hist_access o ho := by
    simp [Launch.initial] at ho

private theorem k11BaseInv_step {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) {s t : Config (Except String Scale.Cursor)} {ch : Choice}
    (inv : K11BaseInv M s) (hst : step (k11BaseLaunchOf p w) s ch t) :
    Nonempty (K11BaseInv M t) := by
  cases hst with
  | deliver outstanding =>
    rw [inv.pending_nil] at outstanding; simp at outstanding
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    have hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val := by
      by_contra hno
      push Not at hno
      rw [inv.pc_out a hno] at atPC; cases atPC
    obtain ⟨r0, tx0, rfl⟩ := hIn
    have hpc0 := inv.pc_in r0 tx0
    rw [atPC] at hpc0
    obtain ⟨hstLe, hreach, hwt⟩ := inv.stage_valid r0 tx0
    unfold k11CursorOfStage at hpc0
    split at hpc0
    · rename_i hlt7
      split at hpc0
      · -- waiting = true: cannot match `.ready pc`
        have hlt6 := hwt ‹_›
        have hreach' : tx0.val < 3 ∨ (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 5 := by
          rcases hreach with h | h | h | h | h <;> first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr h) | omega
        have hcur : ∃ h t k, (k11ExpectedNext M r0.val tx0.val ⟨(inv.stage r0 tx0).1, hlt7⟩) = .emitGroup h t k := by
          by_cases htx : tx0.val < 3
          · have : (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 1 ∨ (inv.stage r0 tx0).1 = 2 ∨
                (inv.stage r0 tx0).1 = 3 ∨ (inv.stage r0 tx0).1 = 4 ∨ (inv.stage r0 tx0).1 = 5 := by omega
            rcases this with h | h | h | h | h | h <;>
              (simp only [h, k11ExpectedNext, htx, ↓reduceIte]; exact ⟨_, _, _, rfl⟩)
          · rcases hreach' with h | h | h
            · exact absurd h htx
            · simp only [h, k11ExpectedNext, htx, ↓reduceIte]; exact ⟨_, _, _, rfl⟩
            · simp only [h, k11ExpectedNext]; exact ⟨_, _, _, rfl⟩
        obtain ⟨h', t', k', heq⟩ := hcur
        rw [heq] at hpc0; simp [Next.cursor] at hpc0
      · rename_i hnotW
        have hwf : (inv.stage r0 tx0).2 = Bool.false := by
          cases hb : (inv.stage r0 tx0).2 <;> simp_all
        simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hpc0
        subst hpc0
        have hreach7 : tx0.val < 3 ∨ (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 5 ∨ (inv.stage r0 tx0).1 = 6 := by
          rcases hreach with h | h | h | h | h <;> first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr (Or.inl h)) | exact Or.inr (Or.inr (Or.inr h)) | omega
        obtain ⟨_, hrun, hreads, hwrites, hnxt⟩ :=
          k11_step_eval (M := M) hof w r0 tx0 ⟨(inv.stage r0 tx0).1, hlt7⟩ hreach7
        have hsegR : seg.reads s.mem = ∅ := by rw [code]; exact hreads s.mem
        have hsegW : seg.writes s.mem = ∅ := by rw [code]; exact hwrites s.mem
        let newStage : Fin 3 → Fin 128 → Nat × Bool := fun r tx =>
          if r = r0 ∧ tx = tx0 then
            if (inv.stage r0 tx0).1 = 6 then (7, Bool.false) else ((inv.stage r0 tx0).1, Bool.true)
          else inv.stage r tx
        exact ⟨{
          pending_nil := inv.pending_nil
          stage := newStage
          stage_valid := fun r tx => by
            dsimp only [newStage]
            split
            · rename_i heq; rcases heq with ⟨rfl, rfl⟩
              split
              · exact ⟨by omega, Or.inr (Or.inr (Or.inr (Or.inr rfl))), fun h => by cases h⟩
              · rename_i hne6
                exact ⟨by omega, hreach, fun _ => by omega⟩
            · exact inv.stage_valid r tx
          pc_in := fun r tx => by
            dsimp only [newStage]
            by_cases hrt : r = r0 ∧ tx = tx0
            · rcases hrt with ⟨rfl, rfl⟩
              simp only [and_self, ↓reduceIte, Function.update_self, hnxt]
              by_cases h6 : (inv.stage r tx).1 = 6
              · simp only [h6, ↓reduceIte, k11ExpectedNext, Next.cursor, k11CursorOfStage]
                rfl
              · simp only [h6, ↓reduceIte, k11CursorOfStage, hlt7, dite_true]
            · have hne : k11Actor r.val tx.val ≠ k11Actor r0.val tx0.val := by
                intro heq; have ⟨h1, h2⟩ := k11Actor_inj heq
                exact hrt ⟨Fin.ext h1, Fin.ext h2⟩
              simp only [hrt, ↓reduceIte, Function.update_of_ne hne]
              exact inv.pc_in r tx
          pc_out := fun a ha => by
            dsimp only
            rw [Function.update_of_ne (ha r0 tx0)]
            exact inv.pc_out a ha
          trace_in := fun r tx => by
            have htr : (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace = s.trace := by
              simp [Machine.trace, Occurrence.event?]
            change (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace.filter _ = _
            rw [htr, inv.trace_in r tx]
            dsimp only [newStage]
            by_cases hrt : r = r0 ∧ tx = tx0
            · rcases hrt with ⟨rfl, rfl⟩
              simp only [and_self, ↓reduceIte]
              split
              · rename_i h6; simp [k11EmittedCount, h6]
              · rfl
            · simp only [hrt, ↓reduceIte]
          trace_out := fun a ha => by
            have htr : (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace = s.trace := by
              simp [Machine.trace, Occurrence.event?]
            change (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace.filter _ = _
            rw [htr]
            exact inv.trace_out a ha
          hist_access := fun o ho => by
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact inv.hist_access o ho
            · exact ⟨fun _ _ _ heq => (by cases heq; exact ⟨hsegR, hsegW⟩),
                fun _ _ _ h => (by cases h), fun _ _ h => (by cases h)⟩
        }⟩
    · cases hpc0
  | fire atPC owned events =>
    rename_i a h t' k final values
    have hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val := by
      by_contra hno
      push Not at hno
      rw [inv.pc_out a hno] at atPC; cases atPC
    obtain ⟨r0, tx0, rfl⟩ := hIn
    have hpc0 := inv.pc_in r0 tx0
    rw [atPC] at hpc0
    obtain ⟨hstLe, hreach, hwt⟩ := inv.stage_valid r0 tx0
    unfold k11CursorOfStage at hpc0
    split at hpc0
    · rename_i hlt7
      split at hpc0
      · rename_i hwaiting
        have hlt6 := hwt hwaiting
        have hreach6 : tx0.val < 3 ∨ (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 5 := by
          rcases hreach with h | h | h | h | h <;>
            first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr h) | omega
        have hfg : ∃ e d,
            k11ExpectedNext M r0.val tx0.val ⟨(inv.stage r0 tx0).1, hlt7⟩ =
              .emitGroup ⟨k11Actor r0.val tx0.val, e, d⟩ []
                (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r0.val tx0.val
                  ⟨k11NextStage tx0.val (inv.stage r0 tx0).1, by
                    unfold k11NextStage; split <;> omega⟩)) ∧
            (k11Actor r0.val tx0.val, e) ∈ k11ActorTrace M r0.val tx0.val := by
          by_cases htx : tx0.val < 3
          · have : (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 1 ∨ (inv.stage r0 tx0).1 = 2 ∨
                (inv.stage r0 tx0).1 = 3 ∨ (inv.stage r0 tx0).1 = 4 ∨ (inv.stage r0 tx0).1 = 5 := by omega
            rcases this with h | h | h | h | h | h <;>
              (simp only [h, k11ExpectedNext, k11NextStage, k11ActorTrace, htx, ↓reduceIte,
                List.mem_cons, List.not_mem_nil, or_false];
               refine ⟨_, _, rfl, by simp⟩)
          · rcases hreach6 with h | h | h
            · exact absurd h htx
            · simp only [h, k11ExpectedNext, k11NextStage, k11ActorTrace, htx, ↓reduceIte,
                not_false_eq_true, and_self, List.mem_cons]
              exact ⟨_, _, rfl, Or.inl rfl⟩
            · simp only [h, k11ExpectedNext, k11NextStage, k11ActorTrace, htx, ↓reduceIte,
                OfNat.ofNat_ne_zero, false_and, List.mem_cons]
              exact ⟨_, _, rfl, Or.inr (Or.inl rfl)⟩
        obtain ⟨e0, d0, hnxEq, heMem⟩ := hfg
        rw [hnxEq] at hpc0
        simp only [Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpc0
        rcases hpc0 with ⟨rfl, rfl, rfl⟩
        cases events with
        | @cons _ _ mem0 pend0 _ _ _ _ _ _ _ fire0 rest0 =>
          cases rest0 with
          | nil =>
            let final : Machine := ⟨mem0, s.history ++ [.issued (k11Actor r0.val tx0.val) ⟨k11Actor r0.val tx0.val, e0, d0⟩], pend0⟩
            have hpend : final.pending = [] := by
              cases fire0 with
              | initiate =>
                simp only [k11ActorTrace] at heMem
                split at heMem <;> simp at heMem
              | _ => exact inv.pending_nil
            have hhist : final.history = s.history ++ [.issued (k11Actor r0.val tx0.val) ⟨k11Actor r0.val tx0.val, e0, d0⟩] := rfl
            let nst := k11NextStage tx0.val (inv.stage r0 tx0).1
            have hnst7 : nst < 7 := by unfold nst k11NextStage; split <;> omega
            let newStage : Fin 3 → Fin 128 → Nat × Bool := fun r tx =>
              if r = r0 ∧ tx = tx0 then (nst, Bool.false) else inv.stage r tx
            exact ⟨{
              pending_nil := hpend
              stage := newStage
              stage_valid := fun r tx => by
                dsimp only [newStage]
                split
                · rename_i heq; rcases heq with ⟨rfl, rfl⟩
                  refine ⟨by omega, ?_, fun h => by cases h⟩
                  by_cases htx : tx.val < 3
                  · exact Or.inl htx
                  · rcases hreach6 with h | h | h
                    · exact absurd h htx
                    · exact Or.inr (Or.inr (Or.inl (by simp [nst, k11NextStage, h, htx])))
                    · exact Or.inr (Or.inr (Or.inr (Or.inl (by simp [nst, k11NextStage, h]))))
                · exact inv.stage_valid r tx
              pc_in := fun r tx => by
                dsimp only [newStage]
                by_cases hrt : r = r0 ∧ tx = tx0
                · rcases hrt with ⟨rfl, rfl⟩
                  simp only [and_self, ↓reduceIte, Function.update_self, k11CursorOfStage, hnst7,
                    dite_true, Bool.false_eq_true]
                  rfl
                · have hne : k11Actor r.val tx.val ≠ k11Actor r0.val tx0.val := by
                    intro heq; have ⟨h1, h2⟩ := k11Actor_inj heq
                    exact hrt ⟨Fin.ext h1, Fin.ext h2⟩
                  simp only [hrt, ↓reduceIte, Function.update_of_ne hne]
                  exact inv.pc_in r tx
              pc_out := fun a ha => by
                dsimp only
                rw [Function.update_of_ne (ha r0 tx0)]
                exact inv.pc_out a ha
              trace_in := fun r tx => by
                have htr : final.trace = s.trace ++ [(k11Actor r0.val tx0.val, e0)] := by
                  simp [Machine.trace, hhist, Occurrence.event?]
                change final.trace.filter _ = _
                rw [htr, List.filter_append]
                dsimp only [newStage]
                by_cases hrt : r = r0 ∧ tx = tx0
                · rcases hrt with ⟨rfl, rfl⟩
                  simp only [and_self, ↓reduceIte, List.filter_cons, decide_true, List.filter_nil]
                  rw [inv.trace_in r tx]
                  have htk := k11ActorTrace_take_next M r.val tx.val (inv.stage r tx).1 hlt6 hreach6
                  rw [hnxEq] at htk
                  exact htk.symm
                · have hne : k11Actor r0.val tx0.val ≠ k11Actor r.val tx.val := by
                    intro heq; have ⟨h1, h2⟩ := k11Actor_inj heq
                    exact hrt ⟨Fin.ext h1.symm, Fin.ext h2.symm⟩
                  simp only [hrt, ↓reduceIte, List.filter_cons, decide_eq_false hne,
                    Bool.false_eq_true, List.filter_nil, List.append_nil]
                  exact inv.trace_in r tx
              trace_out := fun a ha => by
                have htr : final.trace = s.trace ++ [(k11Actor r0.val tx0.val, e0)] := by
                  simp [Machine.trace, hhist, Occurrence.event?]
                change final.trace.filter _ = _
                have hne : k11Actor r0.val tx0.val ≠ a := (ha r0 tx0).symm
                rw [htr, List.filter_append, List.filter_cons, decide_eq_false hne,
                  List.filter_nil]
                simp only [Bool.false_eq_true, ↓reduceIte, List.append_nil]
                exact inv.trace_out a ha
              hist_access := fun o ho => by
                rw [hhist] at ho
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact inv.hist_access o ho
                · exact ⟨fun _ _ _ h => (by cases h), fun _ _ _ h => (by cases h),
                    fun _ _ heq => (by cases heq; exact ⟨r0, tx0, rfl, rfl, heMem⟩)⟩
            }⟩
      · cases hpc0
    · cases hpc0

private theorem k11BaseInv_run {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p M.sc M.smW M.smS M.rv)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (k11BaseLaunchOf p w) ((k11BaseLaunchOf p w).initial init) cs f) :
    Nonempty (K11BaseInv M f) := by
  suffices h : ∀ s, K11BaseInv M s → ∀ {cs f}, Run (k11BaseLaunchOf p w) s cs f → Nonempty (K11BaseInv M f) from
    h _ (k11BaseInv_init hof hbp w init) run
  intro s hs cs f r
  induction r with
  | nil => exact ⟨hs⟩
  | cons st _ ih =>
    obtain ⟨hs'⟩ := k11BaseInv_step hof w hs st
    exact ih hs'

/-! ### `RosterDiscipline`, `SoundLaunch`, and `DRF` -/

private theorem k11_rosters_of {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p M.sc M.smW M.smS M.rv)
    (w : CellWrites) (s : DistState) (sched : Schedule) (f : Config (Except String Scale.Cursor))
    (run : Run (k11BaseLaunchOf p w) ((k11BaseLaunchOf p w).initial s) sched f) :
    RosterDiscipline (k11BaseLaunchOf p w) f.trace := by
  obtain ⟨inv⟩ := k11BaseInv_run hof hbp w s run
  apply RosterDiscipline.of_actors
  intro a
  by_cases hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val
  · obtain ⟨r, tx, rfl⟩ := hIn
    rw [inv.trace_in r tx]
    apply RosterDiscipline.of_prefix (tr' := k11ActorTrace M r.val tx.val) _ (List.take_prefix _ _)
    apply RosterDiscipline.of_entries
    intro i hi c hbar
    by_cases htx : tx.val < 3
    · simp only [k11ActorTrace, htx, ↓reduceIte, List.length_cons, List.length_nil] at hi ⊢
      have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega
      rcases hi' with rfl | rfl | rfl | rfl | rfl | rfl
      · -- wait1 (word, not barrier)
        refine ⟨fun b hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => ?_⟩
        cases hw; cases hbar
      · -- st1
        refine ⟨fun b hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩
      · -- wait2 (word, not barrier)
        refine ⟨fun b hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => ?_⟩
        cases hw; cases hbar
      · -- st2
        refine ⟨fun b hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩
      · -- sync0 bump
        refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw => by cases hw⟩
        simp only [List.getElem_cons_succ, List.getElem_cons_zero, Event.bump?, Option.some.injEq] at hb
        subst hb; subst hc
        refine ⟨k11RosterMembers r.val, .atomic .cta .release, k11Roster_phase r.isLt,
          k11RosterMembers_nodup r.val, rfl, mem_k11RosterMembers tx.isLt, rfl, Or.inl ?_⟩
        simp [Trace.arrivals, Event.bump?]
      · -- sync1 wait
        refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
        simp only [List.getElem_cons_succ, List.getElem_cons_zero, Event.wait.injEq] at hw
        rcases hw with ⟨rfl, rfl, rfl, rfl⟩
        have hro : k11Roster (k11Phase r.val) = some (k11RosterMembers r.val) := k11Roster_phase r.isLt
        change k11Roster (k11Phase r.val) = some members at hr
        rw [hro] at hr; injection hr with hm; subst hm
        have harr : Trace.arrivals
            [(k11Actor r.val tx.val, Event.wait (.word (flagAddr tx.val r.val)) .eq 0 (Ordering.cuda.mode M.wm)),
             (k11Actor r.val tx.val, Event.access .store (flagAddr tx.val r.val) M.sm),
             (k11Actor r.val tx.val, Event.wait (.word (flagAddr r.val tx.val)) .eq 1 (Ordering.cuda.mode M.wm)),
             (k11Actor r.val tx.val, Event.access .store (flagAddr r.val tx.val) M.sm),
             (k11Actor r.val tx.val, Event.bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩)]
            (k11Actor r.val tx.val) (k11Phase r.val) = 1 := by
          simp [Trace.arrivals, Event.bump?]
        exact ⟨mem_k11RosterMembers tx.isLt, rfl,
          by dsimp only [List.take, List.getElem_cons_succ, List.getElem_cons_zero]; rw [harr]; omega,
          by dsimp only [List.take, List.getElem_cons_succ, List.getElem_cons_zero]; rw [harr, k11RosterMembers_len]⟩
    · simp only [k11ActorTrace, htx, ↓reduceIte, List.length_cons, List.length_nil] at hi ⊢
      have hi' : i = 0 ∨ i = 1 := by omega
      rcases hi' with rfl | rfl
      · -- sync0 bump
        refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw => by cases hw⟩
        simp only [List.getElem_cons_zero, Event.bump?, Option.some.injEq] at hb
        subst hb; subst hc
        refine ⟨k11RosterMembers r.val, .atomic .cta .release, k11Roster_phase r.isLt,
          k11RosterMembers_nodup r.val, rfl, mem_k11RosterMembers tx.isLt, rfl, Or.inl rfl⟩
      · -- sync1 wait
        refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
        simp only [List.getElem_cons_succ, List.getElem_cons_zero, Event.wait.injEq] at hw
        rcases hw with ⟨rfl, rfl, rfl, rfl⟩
        have hro : k11Roster (k11Phase r.val) = some (k11RosterMembers r.val) := k11Roster_phase r.isLt
        change k11Roster (k11Phase r.val) = some members at hr
        rw [hro] at hr; injection hr with hm; subst hm
        have harr : Trace.arrivals
            [(k11Actor r.val tx.val, Event.bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩)]
            (k11Actor r.val tx.val) (k11Phase r.val) = 1 := by
          simp [Trace.arrivals, Event.bump?]
        exact ⟨mem_k11RosterMembers tx.isLt, rfl,
          by dsimp only [List.take, List.getElem_cons_succ, List.getElem_cons_zero]; rw [harr]; omega,
          by dsimp only [List.take, List.getElem_cons_succ, List.getElem_cons_zero]; rw [harr, k11RosterMembers_len]⟩
  · push Not at hIn
    rw [inv.trace_out a hIn]
    exact RosterDiscipline.of_quiet (fun _ h => by cases h)

private theorem k11_unrollStarts_of {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p M.sc M.smW M.smS M.rv)
    (w : CellWrites) :
    UnrollStarts (k11BaseLaunchOf p w) := by
  intro a pc hstart
  have hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val := by
    by_contra hno
    push Not at hno
    rw [k11_start_none_of hof w hno] at hstart; cases hstart
  obtain ⟨r, tx, rfl⟩ := hIn
  have hst := k11_start_of hof hbp w r tx
  rw [hst] at hstart; injection hstart with hpc; subst hpc
  have hth : k11ThreadsOf p (k11Args r.val tx.val).threadAgent = some (k11Args r.val tx.val) := by
    rw [k11Args_agent]; exact k11Threads_eq_of hof r tx
  refine ⟨?_, (k11Args r.val tx.val).worker, (k11Args r.val tx.val).signalRegion,
    Ops.threadLibraryAt (k11Args r.val tx.val).worker.mode (k11Args r.val tx.val).worker.support
      (k11Args r.val tx.val).worker.rounding k11Plan,
    ?_, k11Args_agent r.val tx.val,
    contractsSoundAt_threadLibraryAt _ _, thread_allocsScoped _ _ _⟩
  · intro q hq
    injection hq with hq'; subst hq'
    intro m reg hm
    simp only [k11PC, mkK11Cursor, k11Names0, List.mem_cons, List.not_mem_nil, or_false,
      Prod.mk.injEq] at hm
    rcases hm with ⟨_, h⟩ | ⟨_, h⟩
    · cases h
    · cases h
      exact ViewName.visible_global _ _ _ _
  · rw [← k11Args_agent r.val tx.val]
    exact Scale.Nested.threadLaunchAt_program hth

theorem k11_soundLaunch_of {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p M.sc M.smW M.smS M.rv)
    (w : CellWrites) :
    SoundLaunch (k11LaunchOf p w) := by
  have hus := k11_unrollStarts_of hof hbp w
  refine wrap_soundLaunch_ownActor
    nestedLaunch_nextLocal
    (unroll_footprints hus)
    (fun a c hs hcta => by
      by_cases hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val
      · obtain ⟨r, tx, rfl⟩ := hIn
        simp only [k11Actor, Agent.cta?, Option.some.injEq] at hcta
        subst hcta; rfl
      · push Not at hIn
        rw [k11_start_none_of hof w hIn] at hs; simp at hs)
    (fun a h t k hr => (unroll_groups hus a h t k hr).1)
    (unroll_ownActor hus)
    (k11_rosters_of hof hbp w)

/-- K11 satisfies `SoundLaunch` on the shared `Nested.threadLaunchAt` + `ReachWrap` launch
(including `RosterDiscipline` for all 384 threads' `T.sync_threads()` CTA barriers). -/
theorem k11_soundLaunch (w : CellWrites) : SoundLaunch (k11Launch w) :=
  k11_soundLaunch_of (M := k11MainMode) k11Args_ofProgram k11Spec_bodyProps w

private theorem k11Base_drf (w : CellWrites) (init : DistState) :
    DRF (k11BaseLaunch w) init := by
  intro cs f run
  obtain ⟨inv⟩ := k11BaseInv_run (M := k11MainMode) k11Args_ofProgram k11Spec_bodyProps w init run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, _, hi, hj, hacc1, hacc2, _, hnatom, _⟩
  have hmode : ∀ o k m, o ∈ f.history → o.access p k m →
      m = .atomic .sys .acquire ∨ m = .atomic .sys .release := by
    intro o k m hmem hacc
    obtain ⟨hseg, hdel, hiss⟩ := inv.hist_access o hmem
    cases o with
    | segment a rd wr =>
      obtain ⟨rfl, rfl⟩ := hseg a rd wr rfl
      cases k <;> cases m <;> simp [Occurrence.access] at hacc
    | delivered a t st => exact absurd rfl (hdel a t st)
    | issued a em =>
      obtain ⟨r, tx, rfl, _, htr⟩ := hiss a em rfl
      simp only [Occurrence.access] at hacc
      by_cases htx : tx.val < 3
      · simp only [k11ActorTrace, htx, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false,
          Prod.mk.injEq] at htr
        rcases htr with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at hacc
        · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact Or.inl hacc.2.2
        · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact Or.inr hacc.2.2
        · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact Or.inl hacc.2.2
        · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact Or.inr hacc.2.2
        · rw [k11Phase_bump_accesses] at hacc; cases hacc
        · rw [k11Phase_wait_accesses] at hacc; cases hacc
      · simp only [k11ActorTrace, htx, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false,
          Prod.mk.injEq] at htr
        rcases htr with ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at hacc
        · rw [k11Phase_bump_accesses] at hacc; cases hacc
        · rw [k11Phase_wait_accesses] at hacc; cases hacc
  have hm1 := hmode x k1 m1 (List.mem_of_getElem? hi) hacc1
  have hm2 := hmode y k2 m2 (List.mem_of_getElem? hj) hacc2
  rcases hm1 with rfl | rfl <;> rcases hm2 with rfl | rfl <;>
    exact hnatom (by simp [Mode.AtomicFor, Scope.covers])

/-- K11 is race-free across ALL reachable prefixes and ALL schedules (`DRF`). -/
theorem k11_drf (w : CellWrites) (init : DistState) : DRF (k11Launch w) init :=
  wrap_drf (k11Base_drf w init)

/-! ### Stronger Flag-State Run Invariant (from `K11FreshFlags init`) for `NoFault`, `HB`, and `Post` -/

/-- For each flag cell `(dst, src)` (`dst, src : Fin 3`), tracks the exact 3-phase lifecycle
connecting producer `k11Actor src dst` and consumer `k11Actor dst src`, plus every actor's
`sync_threads` arrival/wait history indices. -/
private structure K11FlagInv (rv : Nat) (hrv : rv < 2147483648)
    (s : Config (Except String Scale.Cursor)) extends K11BaseInv (k11SysMode rv hrv) s where
  flag_cell : ∀ dst src : Fin 3,
    let sp := (stage src ⟨dst.val, by omega⟩).1
    let sc := (stage dst ⟨src.val, by omega⟩).1
    -- Phase A: producer has not stored 1 yet (sp ≤ 1)
    (sp ≤ 1 → sc ≤ 2 ∧ s.mem.cell (flagAddr dst.val src.val) = .of .nat 0 ∧
      ∀ (k : Nat) (o : Occurrence), s.history[k]? = some o → ∀ kind mode, o.access (flagAddr dst.val src.val) kind mode →
        kind.writes = Bool.false) ∧
    -- Phase B: producer stored 1, consumer has not reset yet (2 ≤ sp ∧ sc ≤ 3)
    (2 ≤ sp → sc ≤ 3 → s.mem.cell (flagAddr dst.val src.val) = .of .nat 1 ∧
      ∃ (iRel : Nat),
        s.history[iRel]? = some (Occurrence.issued (k11Actor src.val dst.val)
          ⟨k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
           .store (.of .nat 1)⟩) ∧
        (∀ (k : Nat) (o : Occurrence), iRel < k → s.history[k]? = some o → ∀ kind mode,
          o.access (flagAddr dst.val src.val) kind mode → kind.writes = Bool.false) ∧
        (sc = 3 → ∃ (iAcq : Nat), iRel < iAcq ∧
          s.history[iAcq]? = some (Occurrence.issued (k11Actor dst.val src.val)
            ⟨k11Actor dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire),
             .noValue⟩) ∧
          ∀ (k : Nat) (o : Occurrence), iRel < k → k < iAcq → s.history[k]? = some o → ∀ kind mode,
            o.access (flagAddr dst.val src.val) kind mode → kind.writes = Bool.false)) ∧
    -- Phase C: consumer has reset flag to `rv` (4 ≤ sc)
    (4 ≤ sc → s.mem.cell (flagAddr dst.val src.val) = .of .nat rv ∧
      ∃ (iRel iAcq iRst : Nat), iRel < iAcq ∧ iAcq < iRst ∧
        s.history[iRel]? = some (Occurrence.issued (k11Actor src.val dst.val)
          ⟨k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
           .store (.of .nat 1)⟩) ∧
        s.history[iAcq]? = some (Occurrence.issued (k11Actor dst.val src.val)
          ⟨k11Actor dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire),
           .noValue⟩) ∧
        s.history[iRst]? = some (Occurrence.issued (k11Actor dst.val src.val)
          ⟨k11Actor dst.val src.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
           .store (.of .nat rv)⟩) ∧
        ∀ (k : Nat) (o : Occurrence), iRel < k → k < iAcq → s.history[k]? = some o → ∀ kind mode,
          o.access (flagAddr dst.val src.val) kind mode → kind.writes = Bool.false)
  sync_arr : ∀ (r : Fin 3) (tx : Fin 128),
    5 ≤ (stage r tx).1 →
    ∃ (iArr : Nat),
      s.history[iArr]? = some (Occurrence.issued (k11Actor r.val tx.val)
        ⟨k11Actor r.val tx.val, .bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) ∧
      (tx.val < 3 → ∀ (k : Nat) (o : Occurrence), s.history[k]? = some o →
        o = Occurrence.issued (k11Actor r.val tx.val)
          ⟨k11Actor r.val tx.val, .access .store (flagAddr r.val tx.val) (.atomic .sys .release),
           .store (.of .nat rv)⟩ → k < iArr)
  sync_exit : ∀ (r : Fin 3) (tx : Fin 128),
    6 ≤ (stage r tx).1 →
    ∃ (iExit : Nat),
      s.history[iExit]? = some (Occurrence.issued (k11Actor r.val tx.val)
        ⟨k11Actor r.val tx.val, .wait (k11Phase r.val) .ge 128 (.atomic .cta .acquire), .noValue⟩)

private theorem getElem?_append_left {α : Type} {xs ys : List α} {i : Nat} {a : α}
    (h : xs[i]? = some a) : (xs ++ ys)[i]? = some a := by
  have hi : i < xs.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at h; cases h
  rw [List.getElem?_append_left hi]; exact h

private def k11FlagInv_init {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p "sys" "acquire" "release" rv)
    (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    K11FlagInv rv hrv ((k11BaseLaunchOf p w).initial init) where
  toK11BaseInv := k11BaseInv_init (M := k11SysMode rv hrv) hof hbp w init
  flag_cell dst src :=
    ⟨fun _ => ⟨by dsimp only [k11BaseInv_init]; omega, hfresh dst src, fun k o hk => by simp [Launch.initial] at hk⟩,
     fun h => by dsimp only [k11BaseInv_init] at h; omega,
     fun h => by dsimp only [k11BaseInv_init] at h; omega⟩
  sync_arr _ _ h := by dsimp only [k11BaseInv_init] at h; omega
  sync_exit _ _ h := by dsimp only [k11BaseInv_init] at h; omega

private theorem k11FlagInv_step {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) {s t : Config (Except String Scale.Cursor)} {ch : Choice}
    (inv : K11FlagInv rv hrv s) (hst : step (k11BaseLaunchOf p w) s ch t) :
    Nonempty (K11FlagInv rv hrv t) := by
  let M := k11SysMode rv hrv
  cases hst with
  | deliver outstanding =>
    rw [inv.pending_nil] at outstanding; simp at outstanding
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    have hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val := by
      by_contra hno; push Not at hno
      rw [inv.pc_out a hno] at atPC; cases atPC
    obtain ⟨r0, tx0, rfl⟩ := hIn
    have hpc0 := inv.pc_in r0 tx0
    rw [atPC] at hpc0
    obtain ⟨hstLe, hreach, hwt⟩ := inv.stage_valid r0 tx0
    unfold k11CursorOfStage at hpc0
    split at hpc0
    · rename_i hlt7
      split at hpc0
      · have hlt6 := hwt ‹_›
        have hreach' : tx0.val < 3 ∨ (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 5 := by
          rcases hreach with h | h | h | h | h <;>
            first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr h) | omega
        have hcur : ∃ h t k, (k11ExpectedNext M r0.val tx0.val ⟨(inv.stage r0 tx0).1, hlt7⟩) = .emitGroup h t k := by
          by_cases htx : tx0.val < 3
          · have : (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 1 ∨ (inv.stage r0 tx0).1 = 2 ∨
                (inv.stage r0 tx0).1 = 3 ∨ (inv.stage r0 tx0).1 = 4 ∨ (inv.stage r0 tx0).1 = 5 := by omega
            rcases this with h | h | h | h | h | h <;>
              (simp only [h, k11ExpectedNext, htx, ↓reduceIte]; exact ⟨_, _, _, rfl⟩)
          · rcases hreach' with h | h | h
            · exact absurd h htx
            · simp only [h, k11ExpectedNext, htx, ↓reduceIte]; exact ⟨_, _, _, rfl⟩
            · simp only [h, k11ExpectedNext]; exact ⟨_, _, _, rfl⟩
        obtain ⟨h', t', k', heq⟩ := hcur
        rw [heq] at hpc0; simp [Next.cursor] at hpc0
      · rename_i hnotW
        simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hpc0
        subst hpc0
        have hreach7 : tx0.val < 3 ∨ (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 5 ∨ (inv.stage r0 tx0).1 = 6 := by
          rcases hreach with h | h | h | h | h <;>
            first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr (Or.inl h)) | exact Or.inr (Or.inr (Or.inr h)) | omega
        obtain ⟨_, hrun, hreads, hwrites, hnxt⟩ :=
          k11_step_eval (M := M) hof w r0 tx0 ⟨(inv.stage r0 tx0).1, hlt7⟩ hreach7
        have hmemEq : mem = s.mem := by
          rw [code, hrun] at success; cases success; rfl
        have hsegR : seg.reads s.mem = ∅ := by rw [code]; exact hreads s.mem
        have hsegW : seg.writes s.mem = ∅ := by rw [code]; exact hwrites s.mem
        have hnewHist : ∀ k o,
            (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)])[k]? = some o →
            (s.history[k]? = some o) ∨ (k = s.history.length ∧ o = .segment (k11Actor r0.val tx0.val) ∅ ∅) := by
          intro k o hk
          by_cases hlt : k < s.history.length
          · rw [List.getElem?_append_left hlt] at hk; exact Or.inl hk
          · rw [List.getElem?_append_right (by omega)] at hk
            cases hk0 : k - s.history.length with
            | zero =>
              rw [hk0] at hk; simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
              exact Or.inr ⟨by omega, by rw [← hk, hsegR, hsegW]⟩
            | succ m => rw [hk0] at hk; simp at hk
        have hsegNoAcc : ∀ p kind mode,
            ¬ (Occurrence.segment (k11Actor r0.val tx0.val) ∅ ∅).access p kind mode := by
          intro p kind mode ha; cases kind <;> cases mode <;> simp [Occurrence.access] at ha
        let newStage : Fin 3 → Fin 128 → Nat × Bool := fun r tx =>
          if r = r0 ∧ tx = tx0 then
            if (inv.stage r0 tx0).1 = 6 then (7, Bool.false) else ((inv.stage r0 tx0).1, Bool.true)
          else inv.stage r tx
        have hstSame : ∀ r tx, (inv.stage r tx).1 < 6 → (newStage r tx).1 = (inv.stage r tx).1 := by
          intro r tx hlt; dsimp only [newStage]
          split
          · rename_i heq; rcases heq with ⟨rfl, rfl⟩
            rw [if_neg (by omega)]
          · rfl
        have hstGe : ∀ r tx, (inv.stage r tx).1 ≤ (newStage r tx).1 := by
          intro r tx; dsimp only [newStage]
          split
          · rename_i heq; rcases heq with ⟨rfl, rfl⟩
            split <;> omega
          · omega
        have hstLt6_iff : ∀ r tx, (newStage r tx).1 ≤ 5 ↔ (inv.stage r tx).1 ≤ 5 := by
          intro r tx; dsimp only [newStage]
          split
          · rename_i heq; rcases heq with ⟨rfl, rfl⟩
            split <;> omega
          · rfl
        let hbase : K11BaseInv M
            (Config.mk (Machine.mk mem
              (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)])
              s.pending)
              (Function.update s.pc (k11Actor r0.val tx0.val)
                (((k11BaseLaunchOf p w).program (k11Actor r0.val tx0.val)).next
                  (.ok (k11PC M.sc M.smW M.smS M.rv r0.val tx0.val ⟨(inv.stage r0 tx0).1, hlt7⟩)) s.mem).cursor)) := {
            pending_nil := inv.pending_nil
            stage := newStage
            stage_valid := fun r tx => by
              dsimp only [newStage]
              split
              · rename_i heq; rcases heq with ⟨rfl, rfl⟩
                split
                · exact ⟨by omega, Or.inr (Or.inr (Or.inr (Or.inr rfl))), fun h => by cases h⟩
                · rename_i hne6; exact ⟨by omega, hreach, fun _ => by omega⟩
              · exact inv.stage_valid r tx
            pc_in := fun r tx => by
              dsimp only [newStage]
              by_cases hrt : r = r0 ∧ tx = tx0
              · rcases hrt with ⟨rfl, rfl⟩
                simp only [and_self, ↓reduceIte, Function.update_self, hnxt]
                by_cases h6 : (inv.stage r tx).1 = 6
                · simp only [h6, ↓reduceIte, k11ExpectedNext, Next.cursor, k11CursorOfStage]; rfl
                · simp only [h6, ↓reduceIte, k11CursorOfStage, hlt7, dite_true]
              · have hne : k11Actor r.val tx.val ≠ k11Actor r0.val tx0.val := by
                  intro heq; have ⟨h1, h2⟩ := k11Actor_inj heq
                  exact hrt ⟨Fin.ext h1, Fin.ext h2⟩
                simp only [hrt, ↓reduceIte, Function.update_of_ne hne]; exact inv.pc_in r tx
            pc_out := fun a ha => by
              dsimp only; rw [Function.update_of_ne (ha r0 tx0)]; exact inv.pc_out a ha
            trace_in := fun r tx => by
              have htr : (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace = s.trace := by
                simp [Machine.trace, Occurrence.event?]
              change (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace.filter _ = _
              rw [htr, inv.trace_in r tx]; dsimp only [newStage]
              by_cases hrt : r = r0 ∧ tx = tx0
              · rcases hrt with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]
                split
                · rename_i h6; simp [k11EmittedCount, h6, M]
                · rfl
              · simp only [hrt, ↓reduceIte]; rfl
            trace_out := fun a ha => by
              have htr : (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace = s.trace := by
                simp [Machine.trace, Occurrence.event?]
              change (Machine.mk mem (s.history ++ [.segment (k11Actor r0.val tx0.val) (seg.reads s.mem) (seg.writes s.mem)]) s.pending).trace.filter _ = _
              rw [htr]; exact inv.trace_out a ha
            hist_access := fun o ho => by
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact inv.hist_access o ho
              · exact ⟨fun _ _ _ heq => (by cases heq; exact ⟨hsegR, hsegW⟩),
                  fun _ _ _ h => (by cases h), fun _ _ h => (by cases h)⟩
          }
        exact ⟨{
          toK11BaseInv := hbase
          flag_cell := fun dst src => by
            dsimp only [hbase]
            obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
            have hp0 : (newStage src ⟨dst.val, by omega⟩).1 ≤ 1 → (inv.stage src ⟨dst.val, by omega⟩).1 ≤ 1 := by
              have := hstGe src ⟨dst.val, by omega⟩; omega
            have hc3 : (newStage dst ⟨src.val, by omega⟩).1 ≤ 3 → (inv.stage dst ⟨src.val, by omega⟩).1 ≤ 3 := by
              have := hstGe dst ⟨src.val, by omega⟩; omega
            have hp2 : 2 ≤ (newStage src ⟨dst.val, by omega⟩).1 → 2 ≤ (inv.stage src ⟨dst.val, by omega⟩).1 := by
              intro h2
              by_contra hlt; have hlt' : (inv.stage src ⟨dst.val, by omega⟩).1 < 6 := by omega
              rw [hstSame _ _ hlt'] at h2; omega
            have hc4 : 4 ≤ (newStage dst ⟨src.val, by omega⟩).1 → 4 ≤ (inv.stage dst ⟨src.val, by omega⟩).1 := by
              intro h4
              by_contra hlt; have hlt' : (inv.stage dst ⟨src.val, by omega⟩).1 < 6 := by omega
              rw [hstSame _ _ hlt'] at h4; omega
            refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
            · obtain ⟨hsc2, hcell, hnoW⟩ := hA (hp0 hp)
              refine ⟨by rw [hstSame _ _ (by omega)]; exact hsc2, hmemEq ▸ hcell, fun k o hk kind mode ha => ?_⟩
              rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
              · exact hnoW k o hk' kind mode ha
              · exact absurd ha (hsegNoAcc _ _ _)
            · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ := hB (hp2 hp) (hc3 hc)
              refine ⟨hmemEq ▸ hcell, iRel, getElem?_append_left hRel, fun k o hgt hk kind mode ha => ?_, fun hc3' => ?_⟩
              · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                · exact hnoW k o hgt hk' kind mode ha
                · exact absurd ha (hsegNoAcc _ _ _)
              · have hc3old : (inv.stage dst ⟨src.val, by omega⟩).1 = 3 := by
                  have hlt : (inv.stage dst ⟨src.val, by omega⟩).1 < 6 := by have := hc3 hc; omega
                  rw [hstSame _ _ hlt] at hc3'; exact hc3'
                obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq hc3old
                refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                · exact hnoW' k o h1 h2 hk' kind mode ha
                · exact absurd ha (hsegNoAcc _ _ _)
            · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ := hC (hc4 hc)
              refine ⟨hmemEq ▸ hcell, iRel, iAcq, iRst, h1, h2,
                getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                fun k o hk1 hk2 hk kind mode ha => ?_⟩
              rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
              · exact hnoW k o hk1 hk2 hk' kind mode ha
              · exact absurd ha (hsegNoAcc _ _ _)
          sync_arr := fun r tx h5 => by
            dsimp only [hbase] at h5 ⊢
            have h5old : 5 ≤ (inv.stage r tx).1 := by
              by_contra hlt; rw [hstSame r tx (by omega)] at h5; omega
            obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5old
            refine ⟨iArr, getElem?_append_left hA, fun htx3 k o hk ho => ?_⟩
            rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
            · exact hlt htx3 k o hk' ho
            · simp at ho
          sync_exit := fun r tx h6 => by
            dsimp only [hbase] at h6 ⊢
            have h6old : 6 ≤ (inv.stage r tx).1 := by
              by_contra hlt; rw [hstSame r tx (by omega)] at h6; omega
            obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6old
            exact ⟨iExit, getElem?_append_left hE⟩
        }⟩
    · cases hpc0
  | fire atPC owned events =>
    rename_i a h t' k final values
    have hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val := by
      by_contra hno; push Not at hno
      rw [inv.pc_out a hno] at atPC; cases atPC
    obtain ⟨r0, tx0, rfl⟩ := hIn
    have hpc0 := inv.pc_in r0 tx0
    rw [atPC] at hpc0
    obtain ⟨hstLe, hreach, hwt⟩ := inv.stage_valid r0 tx0
    unfold k11CursorOfStage at hpc0
    split at hpc0
    · rename_i hlt7
      split at hpc0
      · rename_i hwaiting
        have hlt6 := hwt hwaiting
        have hreach6 : tx0.val < 3 ∨ (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 5 := by
          rcases hreach with h | h | h | h | h <;>
            first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr h) | omega
        have hfg : ∃ e d,
            k11ExpectedNext M r0.val tx0.val ⟨(inv.stage r0 tx0).1, hlt7⟩ =
              .emitGroup ⟨k11Actor r0.val tx0.val, e, d⟩ []
                (fun _ => .ok (k11PC M.sc M.smW M.smS M.rv r0.val tx0.val
                  ⟨k11NextStage tx0.val (inv.stage r0 tx0).1, by
                    unfold k11NextStage; split <;> omega⟩)) ∧
            (k11Actor r0.val tx0.val, e) ∈ k11ActorTrace M r0.val tx0.val := by
          by_cases htx : tx0.val < 3
          · have : (inv.stage r0 tx0).1 = 0 ∨ (inv.stage r0 tx0).1 = 1 ∨ (inv.stage r0 tx0).1 = 2 ∨
                (inv.stage r0 tx0).1 = 3 ∨ (inv.stage r0 tx0).1 = 4 ∨ (inv.stage r0 tx0).1 = 5 := by omega
            rcases this with h | h | h | h | h | h <;>
              (simp only [h, k11ExpectedNext, k11NextStage, k11ActorTrace, htx, ↓reduceIte,
                List.mem_cons, List.not_mem_nil, or_false];
               refine ⟨_, _, rfl, by simp⟩)
          · rcases hreach6 with h | h | h
            · exact absurd h htx
            · simp only [h, k11ExpectedNext, k11NextStage, k11ActorTrace, htx, ↓reduceIte,
                not_false_eq_true, and_self, List.mem_cons]
              exact ⟨_, _, rfl, Or.inl rfl⟩
            · simp only [h, k11ExpectedNext, k11NextStage, k11ActorTrace, htx, ↓reduceIte,
                OfNat.ofNat_ne_zero, false_and, List.mem_cons]
              exact ⟨_, _, rfl, Or.inr (Or.inl rfl)⟩
        obtain ⟨e0, d0, hnxEq, heMem⟩ := hfg
        rw [hnxEq] at hpc0
        simp only [Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at hpc0
        rcases hpc0 with ⟨rfl, rfl, rfl⟩
        cases events with
        | @cons _ _ mem0 pend0 _ _ _ _ _ _ _ fire0 rest0 =>
          cases rest0 with
          | nil =>
            let final : Machine := ⟨mem0, s.history ++ [.issued (k11Actor r0.val tx0.val) ⟨k11Actor r0.val tx0.val, e0, d0⟩], pend0⟩
            have hpend : final.pending = [] := by
              cases fire0 with
              | initiate =>
                simp only [k11ActorTrace] at heMem
                split at heMem <;> simp at heMem
              | _ => exact inv.pending_nil
            have hhist : final.history = s.history ++ [.issued (k11Actor r0.val tx0.val) ⟨k11Actor r0.val tx0.val, e0, d0⟩] := rfl
            let nst := k11NextStage tx0.val (inv.stage r0 tx0).1
            have hnst7 : nst < 7 := by unfold nst k11NextStage; split <;> omega
            let newStage : Fin 3 → Fin 128 → Nat × Bool := fun r tx =>
              if r = r0 ∧ tx = tx0 then (nst, Bool.false) else inv.stage r tx
            let hbase : K11BaseInv M (Config.mk final (Function.update s.pc (k11Actor r0.val tx0.val)
                (some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv r0.val tx0.val ⟨nst, hnst7⟩)))))) := {
              pending_nil := hpend
              stage := newStage
              stage_valid := fun r tx => by
                dsimp only [newStage]
                split
                · rename_i heq; rcases heq with ⟨rfl, rfl⟩
                  refine ⟨by omega, ?_, fun h => by cases h⟩
                  by_cases htx : tx.val < 3
                  · exact Or.inl htx
                  · rcases hreach6 with h | h | h
                    · exact absurd h htx
                    · exact Or.inr (Or.inr (Or.inl (by simp [nst, k11NextStage, h, htx])))
                    · exact Or.inr (Or.inr (Or.inr (Or.inl (by simp [nst, k11NextStage, h]))))
                · exact inv.stage_valid r tx
              pc_in := fun r tx => by
                dsimp only [newStage]
                by_cases hrt : r = r0 ∧ tx = tx0
                · rcases hrt with ⟨rfl, rfl⟩
                  simp only [and_self, ↓reduceIte, Function.update_self, k11CursorOfStage, hnst7,
                    dite_true, Bool.false_eq_true]
                · have hne : k11Actor r.val tx.val ≠ k11Actor r0.val tx0.val := by
                    intro heq; have ⟨h1, h2⟩ := k11Actor_inj heq
                    exact hrt ⟨Fin.ext h1, Fin.ext h2⟩
                  simp only [hrt, ↓reduceIte, Function.update_of_ne hne]; exact inv.pc_in r tx
              pc_out := fun a ha => by
                dsimp only; rw [Function.update_of_ne (ha r0 tx0)]; exact inv.pc_out a ha
              trace_in := fun r tx => by
                have htr : final.trace = s.trace ++ [(k11Actor r0.val tx0.val, e0)] := by
                  simp [Machine.trace, hhist, Occurrence.event?]
                change final.trace.filter _ = _
                rw [htr, List.filter_append]
                dsimp only [newStage]
                by_cases hrt : r = r0 ∧ tx = tx0
                · rcases hrt with ⟨rfl, rfl⟩
                  simp only [and_self, ↓reduceIte, List.filter_cons, decide_true, List.filter_nil]
                  rw [inv.trace_in r tx]
                  have htk := k11ActorTrace_take_next M r.val tx.val (inv.stage r tx).1 hlt6 hreach6
                  rw [hnxEq] at htk; exact htk.symm
                · have hne : k11Actor r0.val tx0.val ≠ k11Actor r.val tx.val := by
                    intro heq; have ⟨h1, h2⟩ := k11Actor_inj heq
                    exact hrt ⟨Fin.ext h1.symm, Fin.ext h2.symm⟩
                  simp only [hrt, ↓reduceIte, List.filter_cons, decide_eq_false hne,
                    Bool.false_eq_true, List.filter_nil, List.append_nil]
                  exact inv.trace_in r tx
              trace_out := fun a ha => by
                have htr : final.trace = s.trace ++ [(k11Actor r0.val tx0.val, e0)] := by
                  simp [Machine.trace, hhist, Occurrence.event?]
                change final.trace.filter _ = _
                have hne : k11Actor r0.val tx0.val ≠ a := (ha r0 tx0).symm
                rw [htr, List.filter_append, List.filter_cons, decide_eq_false hne,
                  List.filter_nil]
                simp only [Bool.false_eq_true, ↓reduceIte, List.append_nil]
                exact inv.trace_out a ha
              hist_access := fun o ho => by
                rw [hhist] at ho; simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact inv.hist_access o ho
                · exact ⟨fun _ _ _ h => (by cases h), fun _ _ _ h => (by cases h),
                    fun _ _ heq => (by cases heq; exact ⟨r0, tx0, rfl, rfl, heMem⟩)⟩
            }
            have hnewHist : ∀ k o,
                final.history[k]? = some o →
                (s.history[k]? = some o) ∨
                (k = s.history.length ∧ o = .issued (k11Actor r0.val tx0.val) ⟨k11Actor r0.val tx0.val, e0, d0⟩) := by
              intro k o hk
              rw [hhist] at hk
              by_cases hlt : k < s.history.length
              · rw [List.getElem?_append_left hlt] at hk; exact Or.inl hk
              · rw [List.getElem?_append_right (by omega)] at hk
                cases hk0 : k - s.history.length with
                | zero =>
                  rw [hk0] at hk; simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
                  exact Or.inr ⟨by omega, hk.symm⟩
                | succ m => rw [hk0] at hk; simp at hk
            have hlast : final.history[s.history.length]? =
                some (.issued (k11Actor r0.val tx0.val) ⟨k11Actor r0.val tx0.val, e0, d0⟩) := by
              rw [hhist, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
            have hltLen : ∀ k o, s.history[k]? = some o → k < s.history.length := by
              intro k o hk
              by_contra hge; rw [List.getElem?_eq_none (by omega)] at hk; cases hk
            -- Now case-split on the firing event `(st0, tx0 < 3)`!
            have hcases : (tx0.val < 3 ∧ (inv.stage r0 tx0).1 = 0) ∨
                (tx0.val < 3 ∧ (inv.stage r0 tx0).1 = 1) ∨
                (tx0.val < 3 ∧ (inv.stage r0 tx0).1 = 2) ∨
                (tx0.val < 3 ∧ (inv.stage r0 tx0).1 = 3) ∨
                (tx0.val < 3 ∧ (inv.stage r0 tx0).1 = 4) ∨
                (¬ tx0.val < 3 ∧ (inv.stage r0 tx0).1 = 0) ∨
                (inv.stage r0 tx0).1 = 5 := by
              by_cases htx : tx0.val < 3
              · omega
              · rcases hreach6 with h | h | h
                · exact absurd h htx
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨htx, h⟩)))))
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h)))))
            -- Helper: when `final.mem = s.mem` and `e0` does no write to any `flagAddr`, `flag_cell`
            -- is preserved verbatim when stages don't cross boundaries!
            rcases hcases with ⟨htx3, hs0⟩ | ⟨htx3, hs1⟩ | ⟨htx3, hs2⟩ | ⟨htx3, hs3⟩ | ⟨htx3, hs4⟩ | ⟨hntx3, hs0⟩ | hs5
            · -- Active st=0 (`wait_eq 0` on `flagAddr tx0 r0`): mem unchanged, no writes, nst=1
              simp only [hs0, htx3, ↓reduceIte, k11ExpectedNext, M, k11SysMode,
                Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0
              have hnst1 : nst = 1 := by simp [nst, k11NextStage, hs0, htx3]
              exact ⟨{
                toK11BaseInv := hbase
                flag_cell := fun dst src => by
                  dsimp only [hbase]
                  obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                  have hsp : (newStage src ⟨dst.val, by omega⟩).1 ≤ 1 ↔ (inv.stage src ⟨dst.val, by omega⟩).1 ≤ 1 := by
                    dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs0; simp [hs0, hnst1]
                    · rfl
                  have hsc : (newStage dst ⟨src.val, by omega⟩).1 = (inv.stage dst ⟨src.val, by omega⟩).1 ∨
                      (dst = r0 ∧ src.val = tx0.val ∧ (inv.stage dst ⟨src.val, by omega⟩).1 = 0 ∧ (newStage dst ⟨src.val, by omega⟩).1 = 1) := by
                    dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩
                      have htxv : src.val = tx0.val := congrArg Fin.val htxEq
                      exact Or.inr ⟨rfl, htxv, by rw [← htxEq] at hs0; exact hs0, hnst1⟩
                    · exact Or.inl rfl
                  have hnoWlast : ∀ p kind mode,
                      (Occurrence.issued (k11Actor r0.val tx0.val)
                        ⟨k11Actor r0.val tx0.val, .wait (.word (flagAddr tx0.val r0.val)) .eq 0 (.atomic .sys .acquire), .noValue⟩).access p kind mode →
                      kind.writes = Bool.false := by
                    intro p kind mode ha; simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                    rcases ha with ⟨rfl, _, _⟩; rfl
                  refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                  · obtain ⟨hsc2, hcell, hnoW⟩ := hA (hsp.1 hp)
                    refine ⟨by rcases hsc with h | ⟨_, _, _, h⟩ <;> omega, hcell, fun k o hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ := hB (by omega) (by rcases hsc with h | ⟨_, _, _, h⟩ <;> omega)
                    refine ⟨hcell, iRel, getElem?_append_left hRel, fun k o hgt hk kind mode ha => ?_, fun hc3 => ?_⟩
                    · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o hgt hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                    · have hc3' : (inv.stage dst ⟨src.val, by omega⟩).1 = 3 := by
                        rcases hsc with h | ⟨_, _, _, h⟩ <;> omega
                      obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq hc3'
                      refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW' k o h1 h2 hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ :=
                      hC (by rcases hsc with h | ⟨_, _, _, h⟩ <;> omega)
                    refine ⟨hcell, iRel, iAcq, iRst, h1, h2,
                      getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                      fun k o h1' h2' hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o h1' h2' hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                sync_arr := fun r tx h5 => by
                  dsimp only [hbase] at h5 ⊢
                  have h5' : 5 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h5; split at h5
                    · rw [hnst1] at h5; omega
                    · exact h5
                  obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                  refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                  rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                  · exact hlt htx3' k o hk' ho
                  · simp at ho
                sync_exit := fun r tx h6 => by
                  dsimp only [hbase] at h6 ⊢
                  have h6' : 6 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h6; split at h6
                    · rw [hnst1] at h6; omega
                    · exact h6
                  obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                  exact ⟨iExit, getElem?_append_left hE⟩
              }⟩
            · -- Active st=1 (`store 1` on `flagAddr tx0 r0`): transitions cell `(tx0, r0)` from A → B!
              simp only [hs1, k11ExpectedNext, M, k11SysMode,
                Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0
              have hnst2 : nst = 2 := by simp [nst, k11NextStage, hs1, htx3]
              exact ⟨{
                toK11BaseInv := hbase
                flag_cell := fun dst src => by
                  dsimp only [hbase]
                  obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                  by_cases hcellEq : dst.val = tx0.val ∧ src = r0
                  · rcases hcellEq with ⟨hdstEq, rfl⟩
                    have htxFin : (⟨dst.val, by omega⟩ : Fin 128) = tx0 := Fin.ext hdstEq
                    have hspNew : (newStage src ⟨dst.val, by omega⟩).1 = 2 := by
                      dsimp only [newStage]; rw [htxFin, if_pos ⟨rfl, rfl⟩]; exact hnst2
                    have hspOld : (inv.stage src ⟨dst.val, by omega⟩).1 = 1 := by
                      rw [htxFin]; exact hs1
                    obtain ⟨hscOld2, _, _⟩ := hA (by omega)
                    have hscNewLe2 : (newStage dst ⟨src.val, by omega⟩).1 ≤ 2 := by
                      dsimp only [newStage]; split
                      · rename_i heq; rw [hnst2]
                      · exact hscOld2
                    refine ⟨fun hp => by omega, fun _ _ => ?_, fun hc => by omega⟩
                    refine ⟨?_, s.history.length, ?_, fun k o hgt hk => ?_, fun hc3 => by omega⟩
                    · change (w.put s.mem (flagAddr tx0.val src.val) (.of .nat 1)).cell (flagAddr dst.val src.val) = _
                      rw [hdstEq]; exact w.read_same _ _ _
                    · rw [hdstEq]; exact hlast
                    · rcases hnewHist k o hk with hk' | ⟨rfl, _⟩
                      · exact absurd (hltLen k o hk') (by omega)
                      · omega
                  · -- Other cell `(dst, src) ≠ (tx0, r0)`: memory unchanged, no writes to `flagAddr dst src`!
                    have hneAddr : flagAddr dst.val src.val ≠ flagAddr tx0.val r0.val := by
                      apply flagAddr_ne_of_ne
                      by_cases h1 : dst.val = tx0.val
                      · right; intro h2; exact hcellEq ⟨h1, Fin.ext h2⟩
                      · left; exact h1
                    have hmemOther : (w.put s.mem (flagAddr tx0.val r0.val) (.of .nat 1)).cell (flagAddr dst.val src.val) =
                        s.mem.cell (flagAddr dst.val src.val) := w.read_other _ _ _ _ hneAddr
                    have hspSame : (newStage src ⟨dst.val, by omega⟩).1 = (inv.stage src ⟨dst.val, by omega⟩).1 := by
                      dsimp only [newStage]; rw [if_neg (fun ⟨h1, h2⟩ => hcellEq ⟨congrArg Fin.val h2, h1⟩)]
                    have hscOther : (newStage dst ⟨src.val, by omega⟩).1 = (inv.stage dst ⟨src.val, by omega⟩).1 ∨
                        (dst = r0 ∧ src.val = tx0.val ∧ (inv.stage dst ⟨src.val, by omega⟩).1 = 1 ∧ (newStage dst ⟨src.val, by omega⟩).1 = 2) := by
                      dsimp only [newStage]; split
                      · rename_i heq; rcases heq with ⟨rfl, htxEq⟩
                        exact Or.inr ⟨rfl, congrArg Fin.val htxEq, by rw [← htxEq] at hs1; exact hs1, hnst2⟩
                      · exact Or.inl rfl
                    have hnoWlast : ∀ kind mode,
                        (Occurrence.issued (k11Actor r0.val tx0.val)
                          ⟨k11Actor r0.val tx0.val, .access .store (flagAddr tx0.val r0.val) (.atomic .sys .release),
                           .store (.of .nat 1)⟩).access (flagAddr dst.val src.val) kind mode →
                        kind.writes = Bool.false := by
                      intro kind mode ha
                      simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                      exact absurd ha.2.1 hneAddr
                    refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                    · obtain ⟨hsc2, hcell, hnoW⟩ := hA (hspSame ▸ hp)
                      refine ⟨by rcases hscOther with h | ⟨_, _, _, h⟩ <;> omega,
                        hmemOther.trans hcell, fun k o hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o hk' kind mode ha
                      · exact hnoWlast kind mode ha
                    · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ :=
                        hB (hspSame ▸ hp) (by rcases hscOther with h | ⟨_, _, _, h⟩ <;> omega)
                      refine ⟨hmemOther.trans hcell, iRel, getElem?_append_left hRel,
                        fun k o hgt hk kind mode ha => ?_, fun hc3 => ?_⟩
                      · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW k o hgt hk' kind mode ha
                        · exact hnoWlast kind mode ha
                      · have hc3' : (inv.stage dst ⟨src.val, by omega⟩).1 = 3 := by
                          rcases hscOther with h | ⟨_, _, _, h⟩ <;> omega
                        obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq hc3'
                        refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                        rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW' k o h1 h2 hk' kind mode ha
                        · exact hnoWlast kind mode ha
                    · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ :=
                        hC (by rcases hscOther with h | ⟨_, _, _, h⟩ <;> omega)
                      refine ⟨hmemOther.trans hcell, iRel, iAcq, iRst, h1, h2,
                        getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                        fun k o h1' h2' hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o h1' h2' hk' kind mode ha
                      · exact hnoWlast kind mode ha
                sync_arr := fun r tx h5 => by
                  dsimp only [hbase] at h5 ⊢
                  have h5' : 5 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h5; split at h5
                    · rw [hnst2] at h5; omega
                    · exact h5
                  obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                  refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                  rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                  · exact hlt htx3' k o hk' ho
                  · -- Cannot be `st2` because `st1` stores `1` and `st2` stores `rv`, or wait: even if `rv=1`
                    -- `st1` happens at stage 1, whereas `h5'` implies stage ≥ 5, so `(r, tx) ≠ (r0, tx0)`!
                    injection ho with hact _
                    have ⟨hrEq, htEq⟩ := k11Actor_inj hact
                    have : r = r0 ∧ tx = tx0 := ⟨Fin.ext hrEq.symm, Fin.ext htEq.symm⟩
                    rcases this with ⟨rfl, rfl⟩; omega
                sync_exit := fun r tx h6 => by
                  dsimp only [hbase] at h6 ⊢
                  have h6' : 6 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h6; split at h6
                    · rw [hnst2] at h6; omega
                    · exact h6
                  obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                  exact ⟨iExit, getElem?_append_left hE⟩
              }⟩
            · -- Active st=2 (`wait_eq 1` on `flagAddr r0 tx0`): observed 1 ⇒ producer MUST have `sp ≥ 2`!
              simp only [hs2, k11ExpectedNext, M, k11SysMode,
                Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0 with
              | wait _ _ _ _ _ old hread henab =>
                have hnst3 : nst = 3 := by simp [nst, k11NextStage, hs2, htx3]
                have hobs1 : (s.mem.cell (flagAddr r0.val tx0.val)).readAs .nat = some 1 := by
                  simp only [Cmp.holds] at henab
                  subst henab; exact hread
                have hprodGe2 : 2 ≤ (inv.stage ⟨tx0.val, htx3⟩ ⟨r0.val, by omega⟩).1 := by
                  by_contra hlt
                  obtain ⟨_, hcell0, _⟩ := (inv.flag_cell r0 ⟨tx0.val, htx3⟩).1 (by omega)
                  rw [hcell0] at hobs1; simp [MemCell.readAs, MemCell.of] at hobs1
                have hnoWlast : ∀ p kind mode,
                    (Occurrence.issued (k11Actor r0.val tx0.val)
                      ⟨k11Actor r0.val tx0.val, .wait (.word (flagAddr r0.val tx0.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩).access p kind mode →
                    kind.writes = Bool.false := by
                  intro p kind mode ha; simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                  rcases ha with ⟨rfl, _, _⟩; rfl
                exact ⟨{
                  toK11BaseInv := hbase
                  flag_cell := fun dst src => by
                    dsimp only [hbase]
                    obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                    have hspGe : (inv.stage src ⟨dst.val, by omega⟩).1 ≤ (newStage src ⟨dst.val, by omega⟩).1 := by
                      dsimp only [newStage]; split
                      · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs2; rw [hnst3, hs2]; omega
                      · omega
                    have hsp2iff : 2 ≤ (newStage src ⟨dst.val, by omega⟩).1 ↔ 2 ≤ (inv.stage src ⟨dst.val, by omega⟩).1 := by
                      dsimp only [newStage]; split
                      · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs2; simp [hs2, hnst3]
                      · rfl
                    by_cases hcellEq : dst = r0 ∧ src.val = tx0.val
                    · rcases hcellEq with ⟨rfl, hsrcEq⟩
                      have htxFin : (⟨src.val, by omega⟩ : Fin 128) = tx0 := Fin.ext hsrcEq
                      have hsrcFin : src = ⟨tx0.val, htx3⟩ := Fin.ext hsrcEq
                      have hsp2 : 2 ≤ (newStage src ⟨dst.val, by omega⟩).1 := by
                        rw [hsp2iff, hsrcFin]; exact hprodGe2
                      have hscNew3 : (newStage dst ⟨src.val, by omega⟩).1 = 3 := by
                        dsimp only [newStage]; rw [htxFin, if_pos ⟨rfl, rfl⟩]; exact hnst3
                      obtain ⟨hcell1, iRel, hRel, hnoW, _⟩ := hB (hsrcFin ▸ hprodGe2) (by rw [htxFin, hs2]; omega)
                      refine ⟨fun hp => by omega, fun _ _ => ?_, fun hc => by omega⟩
                      refine ⟨hcell1, iRel, getElem?_append_left hRel,
                        fun k o hgt hk kind mode ha => ?_, fun _ => ?_⟩
                      · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW k o hgt hk' kind mode ha
                        · exact hnoWlast _ _ _ ha
                      · refine ⟨s.history.length, hltLen iRel _ hRel, by rw [hsrcEq]; exact hlast,
                          fun k o h1 h2 hk kind mode ha => ?_⟩
                        rcases hnewHist k o hk with hk' | ⟨rfl, _⟩
                        · exact hnoW k o h1 hk' kind mode ha
                        · omega
                    · have hscSame : (newStage dst ⟨src.val, by omega⟩).1 = (inv.stage dst ⟨src.val, by omega⟩).1 := by
                        dsimp only [newStage]
                        rw [if_neg (fun ⟨h1, h2⟩ => hcellEq ⟨h1, congrArg Fin.val h2⟩)]
                      refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                      · obtain ⟨hsc2, hcell, hnoW⟩ := hA (by omega)
                        refine ⟨hscSame ▸ hsc2, hcell, fun k o hk kind mode ha => ?_⟩
                        rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW k o hk' kind mode ha
                        · exact hnoWlast _ _ _ ha
                      · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ := hB (hsp2iff.1 hp) (hscSame ▸ hc)
                        refine ⟨hcell, iRel, getElem?_append_left hRel,
                          fun k o hgt hk kind mode ha => ?_, fun hc3 => ?_⟩
                        · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                          · exact hnoW k o hgt hk' kind mode ha
                          · exact hnoWlast _ _ _ ha
                        · obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq (hscSame ▸ hc3)
                          refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                          rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                          · exact hnoW' k o h1 h2 hk' kind mode ha
                          · exact hnoWlast _ _ _ ha
                      · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ := hC (hscSame ▸ hc)
                        refine ⟨hcell, iRel, iAcq, iRst, h1, h2,
                          getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                          fun k o h1' h2' hk kind mode ha => ?_⟩
                        rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW k o h1' h2' hk' kind mode ha
                        · exact hnoWlast _ _ _ ha
                  sync_arr := fun r tx h5 => by
                    dsimp only [hbase] at h5 ⊢
                    have h5' : 5 ≤ (inv.stage r tx).1 := by
                      dsimp only [newStage] at h5; split at h5
                      · rw [hnst3] at h5; omega
                      · exact h5
                    obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                    refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hlt htx3' k o hk' ho
                    · simp at ho
                  sync_exit := fun r tx h6 => by
                    dsimp only [hbase] at h6 ⊢
                    have h6' : 6 ≤ (inv.stage r tx).1 := by
                      dsimp only [newStage] at h6; split at h6
                      · rw [hnst3] at h6; omega
                      · exact h6
                    obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                    exact ⟨iExit, getElem?_append_left hE⟩
                }⟩
            · -- Active st=3 (`store rv` on `flagAddr r0 tx0`): transitions cell `(r0, tx0)` from B → C!
              simp only [hs3, k11ExpectedNext, M, k11SysMode,
                Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0
              have hnst4 : nst = 4 := by simp [nst, k11NextStage, hs3, htx3]
              exact ⟨{
                toK11BaseInv := hbase
                flag_cell := fun dst src => by
                  dsimp only [hbase]
                  obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                  have hsp2iff : 2 ≤ (newStage src ⟨dst.val, by omega⟩).1 ↔ 2 ≤ (inv.stage src ⟨dst.val, by omega⟩).1 := by
                    dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs3; simp [hs3, hnst4]
                    · rfl
                  by_cases hcellEq : dst = r0 ∧ src.val = tx0.val
                  · rcases hcellEq with ⟨rfl, hsrcEq⟩
                    have htxFin : (⟨src.val, by omega⟩ : Fin 128) = tx0 := Fin.ext hsrcEq
                    have hscOld3 : (inv.stage dst ⟨src.val, by omega⟩).1 = 3 := by rw [htxFin]; exact hs3
                    have hscNew4 : (newStage dst ⟨src.val, by omega⟩).1 = 4 := by
                      dsimp only [newStage]; rw [htxFin, if_pos ⟨rfl, rfl⟩]; exact hnst4
                    have hspOld2 : 2 ≤ (inv.stage src ⟨dst.val, by omega⟩).1 := by
                      by_contra hlt
                      obtain ⟨hsc2, _, _⟩ := hA (by omega); omega
                    obtain ⟨_, iRel, hRel, _, hAcq⟩ := hB hspOld2 (by omega)
                    obtain ⟨iAcq, hltRA, hA', hnoW⟩ := hAcq hscOld3
                    refine ⟨fun hp => by have := hsp2iff.2 hspOld2; omega,
                      fun _ hc => by omega, fun _ => ?_⟩
                    refine ⟨?_, iRel, iAcq, s.history.length, hltRA, hltLen iAcq _ hA',
                      getElem?_append_left hRel, getElem?_append_left hA',
                      by rw [hsrcEq]; exact hlast, fun k o h1 h2 hk kind mode ha => ?_⟩
                    · change (w.put s.mem (flagAddr dst.val tx0.val) (.of .nat rv)).cell (flagAddr dst.val src.val) = _
                      rw [hsrcEq]; exact w.read_same _ _ _
                    · rcases hnewHist k o hk with hk' | ⟨rfl, _⟩
                      · exact hnoW k o h1 h2 hk' kind mode ha
                      · have := hltLen iAcq _ hA'; omega
                  · have hneAddr : flagAddr dst.val src.val ≠ flagAddr r0.val tx0.val := by
                      apply flagAddr_ne_of_ne
                      by_cases h1 : dst = r0
                      · right; intro h2; exact hcellEq ⟨h1, h2⟩
                      · left; intro h; exact h1 (Fin.ext h)
                    have hmemOther : (w.put s.mem (flagAddr r0.val tx0.val) (.of .nat rv)).cell (flagAddr dst.val src.val) =
                        s.mem.cell (flagAddr dst.val src.val) := w.read_other _ _ _ _ hneAddr
                    have hscSame : (newStage dst ⟨src.val, by omega⟩).1 = (inv.stage dst ⟨src.val, by omega⟩).1 := by
                      dsimp only [newStage]
                      rw [if_neg (fun ⟨h1, h2⟩ => hcellEq ⟨h1, congrArg Fin.val h2⟩)]
                    have hnoWlast : ∀ kind mode,
                        (Occurrence.issued (k11Actor r0.val tx0.val)
                          ⟨k11Actor r0.val tx0.val, .access .store (flagAddr r0.val tx0.val) (.atomic .sys .release),
                           .store (.of .nat rv)⟩).access (flagAddr dst.val src.val) kind mode →
                        kind.writes = Bool.false := by
                      intro kind mode ha
                      simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                      exact absurd ha.2.1 hneAddr
                    refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                    · obtain ⟨hsc2, hcell, hnoW⟩ := hA (by have := hsp2iff; omega)
                      refine ⟨hscSame ▸ hsc2, hmemOther.trans hcell, fun k o hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o hk' kind mode ha
                      · exact hnoWlast kind mode ha
                    · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ := hB (hsp2iff.1 hp) (hscSame ▸ hc)
                      refine ⟨hmemOther.trans hcell, iRel, getElem?_append_left hRel,
                        fun k o hgt hk kind mode ha => ?_, fun hc3 => ?_⟩
                      · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW k o hgt hk' kind mode ha
                        · exact hnoWlast kind mode ha
                      · obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq (hscSame ▸ hc3)
                        refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                        rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                        · exact hnoW' k o h1 h2 hk' kind mode ha
                        · exact hnoWlast kind mode ha
                    · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ := hC (hscSame ▸ hc)
                      refine ⟨hmemOther.trans hcell, iRel, iAcq, iRst, h1, h2,
                        getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                        fun k o h1' h2' hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o h1' h2' hk' kind mode ha
                      · exact hnoWlast kind mode ha
                sync_arr := fun r tx h5 => by
                  dsimp only [hbase] at h5 ⊢
                  have h5' : 5 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h5; split at h5
                    · rw [hnst4] at h5; omega
                    · exact h5
                  obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                  refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                  rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                  · exact hlt htx3' k o hk' ho
                  · injection ho with hact _
                    have ⟨hrEq, htEq⟩ := k11Actor_inj hact
                    have : r = r0 ∧ tx = tx0 := ⟨Fin.ext hrEq.symm, Fin.ext htEq.symm⟩
                    rcases this with ⟨rfl, rfl⟩; omega
                sync_exit := fun r tx h6 => by
                  dsimp only [hbase] at h6 ⊢
                  have h6' : 6 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h6; split at h6
                    · rw [hnst4] at h6; omega
                    · exact h6
                  obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                  exact ⟨iExit, getElem?_append_left hE⟩
              }⟩
            · -- Active st=4 (`sync_threads` arrival bump): records `sync_arr`!
              simp only [hs4, k11ExpectedNext, Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0
              have hnst5 : nst = 5 := by simp [nst, k11NextStage, hs4]
              have hnoWlast : ∀ p kind mode,
                  (Occurrence.issued (k11Actor r0.val tx0.val)
                    ⟨k11Actor r0.val tx0.val, .bump ⟨k11Phase r0.val, .add, 1, .atomic .cta .release⟩, .noValue⟩).access p kind mode →
                  kind.writes = Bool.false := by
                intro p kind mode ha; simp only [Occurrence.access, k11Phase_bump_accesses] at ha; cases ha
              have hmemEq : final.mem = s.mem := rfl
              exact ⟨{
                toK11BaseInv := hbase
                flag_cell := fun dst src => by
                  dsimp only [hbase]
                  obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                  have hsp : ∀ n, n ≤ 3 → ((newStage src ⟨dst.val, by omega⟩).1 ≤ n ↔ (inv.stage src ⟨dst.val, by omega⟩).1 ≤ n) := by
                    intro n hn; dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs4; rw [hs4, hnst5]; omega
                    · rfl
                  have hsc : ∀ n, n ≤ 3 → ((newStage dst ⟨src.val, by omega⟩).1 ≤ n ↔ (inv.stage dst ⟨src.val, by omega⟩).1 ≤ n) := by
                    intro n hn; dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs4; rw [hs4, hnst5]; omega
                    · rfl
                  have hsc3 : (newStage dst ⟨src.val, by omega⟩).1 = 3 ↔ (inv.stage dst ⟨src.val, by omega⟩).1 = 3 := by
                    dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs4; rw [hs4, hnst5]; omega
                    · rfl
                  refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                  · obtain ⟨hsc2, hcell, hnoW⟩ := hA ((hsp 1 (by omega)).1 hp)
                    refine ⟨(hsc 2 (by omega)).2 hsc2, hmemEq ▸ hcell, fun k o hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ :=
                      hB (by have := hsp 1 (by omega); omega) ((hsc 3 (by omega)).1 hc)
                    refine ⟨hmemEq ▸ hcell, iRel, getElem?_append_left hRel,
                      fun k o hgt hk kind mode ha => ?_, fun hc3' => ?_⟩
                    · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o hgt hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                    · obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq (hsc3.1 hc3')
                      refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW' k o h1 h2 hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ :=
                      hC (by have := hsc 3 (by omega); omega)
                    refine ⟨hmemEq ▸ hcell, iRel, iAcq, iRst, h1, h2,
                      getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                      fun k o h1' h2' hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o h1' h2' hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                sync_arr := fun r tx h5 => by
                  dsimp only [hbase] at h5 ⊢
                  by_cases hrt : r = r0 ∧ tx = tx0
                  · rcases hrt with ⟨rfl, rfl⟩
                    refine ⟨s.history.length, hlast, fun _ k o hk ho => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hltLen k o hk'
                    · simp at ho
                  · have h5' : 5 ≤ (inv.stage r tx).1 := by
                      dsimp only [newStage] at h5; rw [if_neg hrt] at h5; exact h5
                    obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                    refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hlt htx3' k o hk' ho
                    · simp at ho
                sync_exit := fun r tx h6 => by
                  dsimp only [hbase] at h6 ⊢
                  have h6' : 6 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h6; split at h6
                    · rw [hnst5] at h6; omega
                    · exact h6
                  obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                  exact ⟨iExit, getElem?_append_left hE⟩
              }⟩
            · -- Inactive st=0 (`sync_threads` arrival bump, `tx0 ≥ 3`): never touches any flag stage!
              simp only [hs0, hntx3, ↓reduceIte, k11ExpectedNext, Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0
              have hnst5 : nst = 5 := by simp [nst, k11NextStage, hs0, hntx3]
              have hnoWlast : ∀ p kind mode,
                  (Occurrence.issued (k11Actor r0.val tx0.val)
                    ⟨k11Actor r0.val tx0.val, .bump ⟨k11Phase r0.val, .add, 1, .atomic .cta .release⟩, .noValue⟩).access p kind mode →
                  kind.writes = Bool.false := by
                intro p kind mode ha; simp only [Occurrence.access, k11Phase_bump_accesses] at ha; cases ha
              have hmemEq : final.mem = s.mem := rfl
              have hactiveSame : ∀ (r : Fin 3) (t : Fin 3),
                  (newStage r ⟨t.val, by omega⟩).1 = (inv.stage r ⟨t.val, by omega⟩).1 := by
                intro r t; dsimp only [newStage]
                rw [if_neg (fun ⟨_, ht⟩ => hntx3 (by have := congrArg Fin.val ht; dsimp only at this; omega))]
              exact ⟨{
                toK11BaseInv := hbase
                flag_cell := fun dst src => by
                  dsimp only [hbase]
                  rw [hactiveSame src dst, hactiveSame dst src]
                  obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                  refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                  · obtain ⟨hsc2, hcell, hnoW⟩ := hA hp
                    refine ⟨hsc2, hmemEq ▸ hcell, fun k o hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ := hB hp hc
                    refine ⟨hmemEq ▸ hcell, iRel, getElem?_append_left hRel,
                      fun k o hgt hk kind mode ha => ?_, fun hc3' => ?_⟩
                    · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o hgt hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                    · obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq hc3'
                      refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW' k o h1 h2 hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ := hC hc
                    refine ⟨hmemEq ▸ hcell, iRel, iAcq, iRst, h1, h2,
                      getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                      fun k o h1' h2' hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o h1' h2' hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                sync_arr := fun r tx h5 => by
                  dsimp only [hbase] at h5 ⊢
                  by_cases hrt : r = r0 ∧ tx = tx0
                  · rcases hrt with ⟨rfl, rfl⟩
                    exact ⟨s.history.length, hlast, fun h => absurd h hntx3⟩
                  · have h5' : 5 ≤ (inv.stage r tx).1 := by
                      dsimp only [newStage] at h5; rw [if_neg hrt] at h5; exact h5
                    obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                    refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hlt htx3' k o hk' ho
                    · simp at ho
                sync_exit := fun r tx h6 => by
                  dsimp only [hbase] at h6 ⊢
                  have h6' : 6 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h6; split at h6
                    · rw [hnst5] at h6; omega
                    · exact h6
                  obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                  exact ⟨iExit, getElem?_append_left hE⟩
              }⟩
            · -- st=5 (all threads, `sync_threads` return wait): records `sync_exit`!
              simp only [hs5, k11ExpectedNext, Next.emitGroup.injEq, Emission.mk.injEq] at hnxEq
              rcases hnxEq with ⟨⟨_, rfl, rfl⟩, _, _⟩
              cases fire0
              have hnst6 : nst = 6 := by simp [nst, k11NextStage, hs5]
              have hnoWlast : ∀ p kind mode,
                  (Occurrence.issued (k11Actor r0.val tx0.val)
                    ⟨k11Actor r0.val tx0.val, .wait (k11Phase r0.val) .ge 128 (.atomic .cta .acquire), .noValue⟩).access p kind mode →
                  kind.writes = Bool.false := by
                intro p kind mode ha; simp only [Occurrence.access, k11Phase_wait_accesses] at ha; cases ha
              have hmemEq : final.mem = s.mem := rfl
              exact ⟨{
                toK11BaseInv := hbase
                flag_cell := fun dst src => by
                  dsimp only [hbase]
                  obtain ⟨hA, hB, hC⟩ := inv.flag_cell dst src
                  have hsp : ∀ n, n ≤ 4 → ((newStage src ⟨dst.val, by omega⟩).1 ≤ n ↔ (inv.stage src ⟨dst.val, by omega⟩).1 ≤ n) := by
                    intro n hn; dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs5; rw [hs5, hnst6]; omega
                    · rfl
                  have hsc : ∀ n, n ≤ 3 → ((newStage dst ⟨src.val, by omega⟩).1 ≤ n ↔ (inv.stage dst ⟨src.val, by omega⟩).1 ≤ n) := by
                    intro n hn; dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs5; rw [hs5, hnst6]; omega
                    · rfl
                  have hsc3 : (newStage dst ⟨src.val, by omega⟩).1 = 3 ↔ (inv.stage dst ⟨src.val, by omega⟩).1 = 3 := by
                    dsimp only [newStage]; split
                    · rename_i heq; rcases heq with ⟨rfl, htxEq⟩; rw [← htxEq] at hs5; rw [hs5, hnst6]; omega
                    · rfl
                  refine ⟨fun hp => ?_, fun hp hc => ?_, fun hc => ?_⟩
                  · obtain ⟨hsc2, hcell, hnoW⟩ := hA ((hsp 1 (by omega)).1 hp)
                    refine ⟨(hsc 2 (by omega)).2 hsc2, hmemEq ▸ hcell, fun k o hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, hRel, hnoW, hAcq⟩ :=
                      hB (by have := hsp 1 (by omega); omega) ((hsc 3 (by omega)).1 hc)
                    refine ⟨hmemEq ▸ hcell, iRel, getElem?_append_left hRel,
                      fun k o hgt hk kind mode ha => ?_, fun hc3' => ?_⟩
                    · rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW k o hgt hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                    · obtain ⟨iAcq, hlt, hA', hnoW'⟩ := hAcq (hsc3.1 hc3')
                      refine ⟨iAcq, hlt, getElem?_append_left hA', fun k o h1 h2 hk kind mode ha => ?_⟩
                      rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                      · exact hnoW' k o h1 h2 hk' kind mode ha
                      · exact hnoWlast _ _ _ ha
                  · obtain ⟨hcell, iRel, iAcq, iRst, h1, h2, hRel, hAcq, hRst, hnoW⟩ :=
                      hC (by have := hsc 3 (by omega); omega)
                    refine ⟨hmemEq ▸ hcell, iRel, iAcq, iRst, h1, h2,
                      getElem?_append_left hRel, getElem?_append_left hAcq, getElem?_append_left hRst,
                      fun k o h1' h2' hk kind mode ha => ?_⟩
                    rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                    · exact hnoW k o h1' h2' hk' kind mode ha
                    · exact hnoWlast _ _ _ ha
                sync_arr := fun r tx h5 => by
                  dsimp only [hbase] at h5 ⊢
                  have h5' : 5 ≤ (inv.stage r tx).1 := by
                    dsimp only [newStage] at h5; split at h5
                    · rename_i heq; rcases heq with ⟨rfl, rfl⟩; omega
                    · exact h5
                  obtain ⟨iArr, hA, hlt⟩ := inv.sync_arr r tx h5'
                  refine ⟨iArr, getElem?_append_left hA, fun htx3' k o hk ho => ?_⟩
                  rcases hnewHist k o hk with hk' | ⟨_, rfl⟩
                  · exact hlt htx3' k o hk' ho
                  · simp at ho
                sync_exit := fun r tx h6 => by
                  dsimp only [hbase] at h6 ⊢
                  by_cases hrt : r = r0 ∧ tx = tx0
                  · rcases hrt with ⟨rfl, rfl⟩
                    exact ⟨s.history.length, hlast⟩
                  · have h6' : 6 ≤ (inv.stage r tx).1 := by
                      dsimp only [newStage] at h6; rw [if_neg hrt] at h6; exact h6
                    obtain ⟨iExit, hE⟩ := inv.sync_exit r tx h6'
                    exact ⟨iExit, getElem?_append_left hE⟩
              }⟩
      · cases hpc0
    · cases hpc0

private theorem k11FlagInv_run {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p "sys" "acquire" "release" rv)
    (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11BaseLaunchOf p w) ((k11BaseLaunchOf p w).initial init) cs f) :
    Nonempty (K11FlagInv rv hrv f) := by
  suffices h : ∀ s, K11FlagInv rv hrv s → ∀ {cs f}, Run (k11BaseLaunchOf p w) s cs f → Nonempty (K11FlagInv rv hrv f) from
    h _ (k11FlagInv_init hrv hof hbp w init hfresh) run
  intro s hs cs f r
  induction r with
  | nil => exact ⟨hs⟩
  | cons st _ ih =>
    obtain ⟨hs'⟩ := k11FlagInv_step hrv hof w hs st
    exact ih hs'

private theorem k11_acc_flag (a : Agent) (r off : Nat) :
    AccessibleAt k11Symm a (flagAddr r off) :=
  ⟨trivial, Or.inr (by simp [k11Symm, flagAddr])⟩

private theorem k11_not_inFlight_of_no_init {tr : Trace}
    (h : ∀ x ∈ tr, ∀ tr', x.2 ≠ .initiate tr') (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simp [h x hx t])
  omega

private theorem k11_no_initiate {M : K11ModeSpec} {s : Config (Except String Scale.Cursor)}
    (inv : K11BaseInv M s) : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr := by
  intro x hx tr heq
  obtain ⟨o, ho, hox⟩ := List.mem_filterMap.mp hx
  obtain ⟨hseg, hdel, hiss⟩ := inv.hist_access o ho
  cases o with
  | segment => simp [Occurrence.event?] at hox
  | delivered a t st => exact absurd rfl (hdel a t st)
  | issued a em =>
    simp only [Occurrence.event?, Option.some.injEq] at hox
    subst hox
    obtain ⟨r, tx, rfl, _, htr⟩ := hiss a em rfl
    simp only [k11ActorTrace] at htr
    split at htr
    · simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at htr
      rcases htr with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at heq <;> cases heq
    · simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at htr
      rcases htr with ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at heq <;> cases heq

private theorem k11Base_no_fault (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init)
    {cs f} (run : Run (k11BaseLaunch w) ((k11BaseLaunch w).initial init) cs f) :
    ¬ Fault (k11BaseLaunch w) f := by
  obtain ⟨inv⟩ := k11FlagInv_run (by omega) k11Args_ofProgram k11Spec_bodyProps w init hfresh run
  have hnoInit := k11_no_initiate inv.toK11BaseInv
  have hnotIF := fun p => k11_not_inFlight_of_no_init hnoInit p
  have hnoPF : ∀ x, ¬ PendingFence f.toMachine x := by
    intro x hpf
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [inv.pending_nil] at ho; cases ho)
  rintro (⟨a, cursor, hatPC, hnoStep, hbad⟩ | ⟨o, ho, _⟩)
  · have hIn : ∃ (r : Fin 3) (tx : Fin 128), a = k11Actor r.val tx.val := by
      by_contra hno; push Not at hno
      rw [inv.pc_out a hno] at hatPC; cases hatPC
    obtain ⟨r, tx, rfl⟩ := hIn
    have hpc0 := inv.pc_in r tx
    rw [hatPC] at hpc0
    obtain ⟨hstLe, hreach, hwt⟩ := inv.stage_valid r tx
    unfold k11CursorOfStage at hpc0
    split at hpc0
    · rename_i hlt7
      split at hpc0
      · -- Waiting state
        rename_i hwaiting
        have hlt6 := hwt hwaiting
        have hreach6 : tx.val < 3 ∨ (inv.stage r tx).1 = 0 ∨ (inv.stage r tx).1 = 5 := by
          rcases hreach with h | h | h | h | h <;>
            first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr h) | omega
        have hflagNat : ∀ d s : Fin 3, ∃ v, (f.mem.cell (flagAddr d.val s.val)).readAs .nat = some v := by
          intro d s
          obtain ⟨hA, hB, hC⟩ := inv.flag_cell d s
          by_cases hsp : (inv.stage s ⟨d.val, by omega⟩).1 ≤ 1
          · exact ⟨0, by rw [(hA hsp).2.1]; rfl⟩
          · by_cases hsc : (inv.stage d ⟨s.val, by omega⟩).1 ≤ 3
            · exact ⟨1, by rw [(hB (by omega) hsc).1]; rfl⟩
            · exact ⟨0, by rw [(hC (by omega)).1]; rfl⟩
        -- Case split on the exact waiting event: stores and bumps always fire; waits fire or are BlockedGroup!
        have hcases : (tx.val < 3 ∧ (inv.stage r tx).1 = 0) ∨
            (tx.val < 3 ∧ (inv.stage r tx).1 = 1) ∨
            (tx.val < 3 ∧ (inv.stage r tx).1 = 2) ∨
            (tx.val < 3 ∧ (inv.stage r tx).1 = 3) ∨
            (tx.val < 3 ∧ (inv.stage r tx).1 = 4) ∨
            (¬ tx.val < 3 ∧ (inv.stage r tx).1 = 0) ∨
            (inv.stage r tx).1 = 5 := by
          by_cases htx : tx.val < 3
          · omega
          · rcases hreach6 with h | h | h
            · exact absurd h htx
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨htx, h⟩)))))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h)))))
        rcases hcases with ⟨htx3, hs0⟩ | ⟨htx3, hs1⟩ | ⟨htx3, hs2⟩ | ⟨htx3, hs3⟩ | ⟨htx3, hs4⟩ | ⟨hntx3, hs0⟩ | hs5
        · -- wait1 (`flagAddr tx r`, eq 0)
          simp only [hs0, htx3, ↓reduceIte, k11ExpectedNext, k11SysMode,
            Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          obtain ⟨v, hv⟩ := hflagNat ⟨tx.val, htx3⟩ r
          by_cases hv0 : v = 0
          · subst hv0
            exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
              (.cons (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
                (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hnotIF _)
                (hnoPF _) (.wait _ _ _ _ _ 0 hv rfl) (.nil _))⟩
          · exact hbad ⟨fun _ hx => by simp at hx; subst hx; exact within_self' _,
              [], _, [], f.toMachine, [], rfl, .nil _,
              ⟨fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _,
               fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hnotIF _,
               Or.inr ⟨.word (flagAddr tx.val r.val), .eq, 0, .atomic .sys .acquire, v, rfl, rfl, hv,
                 by simp [Cmp.holds, hv0]⟩⟩⟩
        · -- st1 (`flagAddr tx r`, store 1): always fires
          simp only [hs1, k11ExpectedNext, k11SysMode,
            Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
            (.cons (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
              (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hnotIF _)
              (hnoPF _) (.store _ _ _ _) (.nil _))⟩
        · -- wait2 (`flagAddr r tx`, eq 1)
          simp only [hs2, k11ExpectedNext, k11SysMode,
            Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          obtain ⟨v, hv⟩ := hflagNat r ⟨tx.val, htx3⟩
          by_cases hv1 : v = 1
          · subst hv1
            exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
              (.cons (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
                (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hnotIF _)
                (hnoPF _) (.wait _ _ _ _ _ 1 hv rfl) (.nil _))⟩
          · exact hbad ⟨fun _ hx => by simp at hx; subst hx; exact within_self' _,
              [], _, [], f.toMachine, [], rfl, .nil _,
              ⟨fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _,
               fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hnotIF _,
               Or.inr ⟨.word (flagAddr r.val tx.val), .eq, 1, .atomic .sys .acquire, v, rfl, rfl, hv,
                 by simp [Cmp.holds, hv1]⟩⟩⟩
        · -- st2 (`flagAddr r tx`, store 0): always fires
          simp only [hs3, k11ExpectedNext, k11SysMode,
            Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
            (.cons (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
              (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hnotIF _)
              (hnoPF _) (.store _ _ _ _) (.nil _))⟩
        · -- sync0 bump (active): always fires
          simp only [hs4, k11ExpectedNext, Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
            (.cons (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha)
              (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha)
              (hnoPF _) (.bump _ _ (Counter.value (k11BaseLaunch w).initialCount f.trace (k11Phase r.val)) (fun _ => rfl))
              (.nil _))⟩
        · -- sync0 bump (inactive): always fires
          simp only [hs0, hntx3, ↓reduceIte, k11ExpectedNext, Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
            (.cons (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha)
              (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha)
              (hnoPF _) (.bump _ _ (Counter.value (k11BaseLaunch w).initialCount f.trace (k11Phase r.val)) (fun _ => rfl))
              (.nil _))⟩
        · -- sync1 wait (`k11Phase r`, ge 128): fires if count ≥ 128, else BlockedGroup!
          simp only [hs5, k11ExpectedNext, Next.cursor, Option.some.injEq] at hpc0
          subst hpc0
          let cnt := Counter.value (k11BaseLaunch w).initialCount f.trace (k11Phase r.val)
          have hread : f.toMachine.count? (k11BaseLaunch w).initialCount (k11Phase r.val) = some cnt := rfl
          by_cases hge : 128 ≤ cnt
          · exact hnoStep ⟨_, step.fire hatPC (fun _ hx => by simp at hx; subst hx; exact within_self' _)
              (.cons (fun _ _ _ ha => by rw [k11Phase_wait_accesses] at ha; cases ha)
                (fun _ _ _ ha => by rw [k11Phase_wait_accesses] at ha; cases ha)
                (hnoPF _) (.wait _ _ _ _ _ cnt hread (by simp [Cmp.holds, hge])) (.nil _))⟩
          · exact hbad ⟨fun _ hx => (by simp at hx; subst hx; exact within_self' _),
              [], _, [], f.toMachine, [], rfl, .nil _,
              ⟨fun _ _ _ ha => (by rw [k11Phase_wait_accesses] at ha; cases ha),
               fun _ _ _ ha => (by rw [k11Phase_wait_accesses] at ha; cases ha),
               Or.inr ⟨k11Phase r.val, .ge, 128, .atomic .cta .acquire, cnt, rfl, rfl, hread,
                 by simp [Cmp.holds, hge]⟩⟩⟩
      · -- Ready state: segment always succeeds with empty footprint!
        simp only [Option.some.injEq] at hpc0
        subst hpc0
        have hreach7 : tx.val < 3 ∨ (inv.stage r tx).1 = 0 ∨ (inv.stage r tx).1 = 5 ∨ (inv.stage r tx).1 = 6 := by
          rcases hreach with h | h | h | h | h <;>
            first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr (Or.inl h)) | exact Or.inr (Or.inr (Or.inr h)) | omega
        obtain ⟨hag, hrun, hreads, hwrites, _⟩ :=
          k11_step_eval (M := k11SysMode 0 (by omega)) k11Args_ofProgram w r tx ⟨(inv.stage r tx).1, hlt7⟩ hreach7
        exact hnoStep ⟨_, step.segment hatPC rfl hag
          (fun _ hp => by unfold k11BaseLaunch at hp; rw [hreads, hwrites, Set.union_empty] at hp; cases hp) (hrun f.mem)⟩
    · cases hpc0
  · rw [inv.pending_nil] at ho; cases ho

/-- K11 is fault-free across all reachable schedules from any `K11FreshFlags init`. -/
theorem k11_no_fault (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) :
    ¬ Fault (k11Launch w) f :=
  wrap_not_fault (fun _ _ r => k11Base_no_fault w init hfresh r) cs f run

/-! ### `k11_hb_arrival_before_acquire`, `k11_hb_cta_join`, and `k11_post` -/

private theorem k11Base_complete_stage {M : K11ModeSpec} {f : Config (Except String Scale.Cursor)}
    (inv : K11BaseInv M f) (done : Complete f) (r : Fin 3) (tx : Fin 128) :
    (inv.stage r tx).1 = 7 := by
  have hpc := inv.pc_in r tx
  rw [done.1 (k11Actor r.val tx.val)] at hpc
  obtain ⟨hle, hreach, hwt⟩ := inv.stage_valid r tx
  unfold k11CursorOfStage at hpc
  split at hpc
  · rename_i hlt7
    split at hpc
    · have hlt6 := hwt ‹_›
      have hreach6 : tx.val < 3 ∨ (inv.stage r tx).1 = 0 ∨ (inv.stage r tx).1 = 5 := by
        rcases hreach with h | h | h | h | h <;>
          first | exact Or.inl h | exact Or.inr (Or.inl h) | exact Or.inr (Or.inr h) | omega
      by_cases htx : tx.val < 3
      · have : (inv.stage r tx).1 = 0 ∨ (inv.stage r tx).1 = 1 ∨ (inv.stage r tx).1 = 2 ∨
            (inv.stage r tx).1 = 3 ∨ (inv.stage r tx).1 = 4 ∨ (inv.stage r tx).1 = 5 := by omega
        rcases this with h | h | h | h | h | h <;>
          simp [h, k11ExpectedNext, htx, Next.cursor] at hpc
      · rcases hreach6 with h | h | h
        · exact absurd h htx
        · simp [h, k11ExpectedNext, htx, Next.cursor] at hpc
        · simp [h, k11ExpectedNext, Next.cursor] at hpc
    · cases hpc
  · omega

private theorem k11Base_hb_arrival_before_acquire (w : CellWrites) (init : DistState)
    (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11BaseLaunch w) ((k11BaseLaunch w).initial init) cs f) (done : Complete f)
    (src dst : Fin 3) (p : Addr) :
    ∃ iRel iAcq iRst,
      f.history[iRel]? = some (.issued (k11Actor src.val dst.val)
        ⟨k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
         .store (.of .nat 1)⟩) ∧
      f.history[iAcq]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire),
         .noValue⟩) ∧
      f.history[iRst]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
         .store (.of .nat 0)⟩) ∧
      HB (k11BaseLaunch w) f.history p iRel iAcq ∧
      HB (k11BaseLaunch w) f.history p iAcq iRst := by
  obtain ⟨inv⟩ := k11FlagInv_run (by omega) k11Args_ofProgram k11Spec_bodyProps w init hfresh run
  have hsc7 := k11Base_complete_stage inv.toK11BaseInv done dst ⟨src.val, by omega⟩
  obtain ⟨_, iRel, iAcq, iRst, hlt1, hlt2, hRel, hAcq, hRst, hnoW⟩ :=
    (inv.flag_cell dst src).2.2 (by omega)
  have hrf : ReadsFrom f.history iRel iAcq (.word (flagAddr dst.val src.val)) := by
    refine ⟨hlt1, fun k x h1 h2 hk => ?_, fun h => h⟩
    intro kind mode hacc hwr
    have hf := hnoW k x h1 h2 hk kind mode hacc
    rw [hf] at hwr; cases hwr
  have hsync : SyncEdge (k11BaseLaunch w).reach p
      (k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release))
      (k11Actor dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire)) :=
    ⟨.word (flagAddr dst.val src.val), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
      by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
  have hhb1 : HB (k11BaseLaunch w) f.history p iRel iAcq :=
    SyncEdge.hb_of_readsFrom hsync (by rw [hRel]; rfl) (by rw [hAcq]; rfl) rfl hrf
  have hhb2 : HB (k11BaseLaunch w) f.history p iAcq iRst :=
    .single ⟨_, _, hAcq, hRst, hlt2, Or.inl ⟨k11Actor dst.val src.val, rfl, rfl⟩⟩
  exact ⟨iRel, iAcq, iRst, hRel, hAcq, hRst, hhb1, hhb2⟩

private theorem hb_of_same_fields {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hreach : l1.reach = l2.reach) (hros : l1.roster = l2.roster)
    (hinit : l1.initialCount = l2.initialCount) {h : History} {p : Addr} {i j : Nat}
    (hhb : HB l1 h p i j) : HB l2 h p i j := by
  induction hhb with
  | single d =>
    obtain ⟨x, y, hx, hy, hlt, hd⟩ := d
    refine .single ⟨x, y, hx, hy, hlt, ?_⟩
    rcases hd with hpo | hro | hdel | hsyn | hcnt | hbc | hqc
    · exact Or.inl hpo
    · obtain ⟨c, a, b, m, m', ms, k, hk1, hlr, hnd, ha, hb, hi0, hk0, hij, hi, hj, hall, harr, hmp⟩ := hro
      exact Or.inr (Or.inl ⟨c, a, b, m, m', ms, k, hk1, hros ▸ hlr, hnd, ha, hb,
        hinit ▸ hi0, hk0, hij, hi, hj, hall, harr, hreach ▸ hmp⟩)
    · exact Or.inr (Or.inr (Or.inl hdel))
    · obtain ⟨a, b, c, m, ea, eb, hrel, hrf, hse⟩ := hsyn
      exact Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, c, m, ea, eb, hrel, hrf, hreach ▸ hse⟩)))
    · obtain ⟨a, ev, b, c, am, m, cmp, n, m', hij, hi, hb, hj, hcmp, hnb, hadd, hmp⟩ := hcnt
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, ev, b, c, am, m, cmp, n, m', hij, hi, hb, hj, hcmp, hnb, hadd, hreach ▸ hmp⟩))))
    · obtain ⟨a, t, s, r, n, o, hi, hsr, hr, c, a', b', m, m', ms, k, hk1, hlr, hnd, ha, hb, hi0, hk0, hrj, hri, hji, hall, harr, hmp⟩ := hbc
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, t, s, r, n, o, hi, hsr, hr,
        c, a', b', m, m', ms, k, hk1, hros ▸ hlr, hnd, ha, hb, hinit ▸ hi0, hk0, hrj, hri, hji, hall, harr, hreach ▸ hmp⟩)))))
    · obtain ⟨a, t, s, q, r, b, o, e, hi, hp, hcomp, hc, hqr, hq, hr, hrk, hj, hobs, hpub⟩ := hqc
      refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨a, t, s, q, r, b, o, e, hi, hp, hcomp, hc, hqr, hq, hr, hrk, hj, hreach ▸ hobs, ?_⟩)))))
      rcases hpub with ⟨a', ev, b', c', am, m, cmp, n, m', hij, hi', hb', hj', hcmp, hnb, hadd, hmp⟩ |
                       ⟨rel, c', m, hrr, hrel, hrf, hse⟩
      · exact Or.inl ⟨a', ev, b', c', am, m, cmp, n, m', hij, hi', hb', hj', hcmp, hnb, hadd, hreach ▸ hmp⟩
      · exact Or.inr ⟨rel, c', m, hrr, hrel, hrf, hreach ▸ hse⟩
  | tail _ d ih =>
    exact Relation.TransGen.tail ih (by
      obtain ⟨x, y, hx, hy, hlt, hd⟩ := d
      refine ⟨x, y, hx, hy, hlt, ?_⟩
      rcases hd with hpo | hro | hdel | hsyn | hcnt | hbc | hqc
      · exact Or.inl hpo
      · obtain ⟨c, a, b, m, m', ms, k, hk1, hlr, hnd, ha, hb, hi0, hk0, hij, hi, hj, hall, harr, hmp⟩ := hro
        exact Or.inr (Or.inl ⟨c, a, b, m, m', ms, k, hk1, hros ▸ hlr, hnd, ha, hb,
          hinit ▸ hi0, hk0, hij, hi, hj, hall, harr, hreach ▸ hmp⟩)
      · exact Or.inr (Or.inr (Or.inl hdel))
      · obtain ⟨a, b, c, m, ea, eb, hrel, hrf, hse⟩ := hsyn
        exact Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, c, m, ea, eb, hrel, hrf, hreach ▸ hse⟩)))
      · obtain ⟨a, ev, b, c, am, m, cmp, n, m', hij, hi, hb, hj, hcmp, hnb, hadd, hmp⟩ := hcnt
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, ev, b, c, am, m, cmp, n, m', hij, hi, hb, hj, hcmp, hnb, hadd, hreach ▸ hmp⟩))))
      · obtain ⟨a, t, s, r, n, o, hi, hsr, hr, c, a', b', m, m', ms, k, hk1, hlr, hnd, ha, hb, hi0, hk0, hrj, hri, hji, hall, harr, hmp⟩ := hbc
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, t, s, r, n, o, hi, hsr, hr,
          c, a', b', m, m', ms, k, hk1, hros ▸ hlr, hnd, ha, hb, hinit ▸ hi0, hk0, hrj, hri, hji, hall, harr, hreach ▸ hmp⟩)))))
      · obtain ⟨a, t, s, q, r, b, o, e, hi, hp, hcomp, hc, hqr, hq, hr, hrk, hj, hobs, hpub⟩ := hqc
        refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨a, t, s, q, r, b, o, e, hi, hp, hcomp, hc, hqr, hq, hr, hrk, hj, hreach ▸ hobs, ?_⟩)))))
        rcases hpub with ⟨a', ev, b', c', am, m, cmp, n, m', hij, hi', hb', hj', hcmp, hnb, hadd, hmp⟩ |
                         ⟨rel, c', m, hrr, hrel, hrf, hse⟩
        · exact Or.inl ⟨a', ev, b', c', am, m, cmp, n, m', hij, hi', hb', hj', hcmp, hnb, hadd, hreach ▸ hmp⟩
        · exact Or.inr ⟨rel, c', m, hrr, hrel, hrf, hreach ▸ hse⟩)

/-- **Cross-rank arrival-to-acquire HB ordering (zero `CountingEdge`s):**
On every completed schedule of K11 from `K11FreshFlags init`, for every pair of ranks
`src, dst : Fin 3`, `k11Actor src dst`'s arrival release (`store 1`) happens-before (`HB` via pure
CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`) `k11Actor dst src`'s acquire wait (`wait_eq 1`),
which happens-before `k11Actor dst src`'s reset store (`store 0`). -/
theorem k11_hb_arrival_before_acquire (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init)
    {cs f} (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) (done : Complete f)
    (src dst : Fin 3) (p : Addr) :
    ∃ iRel iAcq iRst,
      f.history[iRel]? = some (.issued (k11Actor src.val dst.val)
        ⟨k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
         .store (.of .nat 1)⟩) ∧
      f.history[iAcq]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .wait (.word (flagAddr dst.val src.val)) .eq 1 (.atomic .sys .acquire),
         .noValue⟩) ∧
      f.history[iRst]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
         .store (.of .nat 0)⟩) ∧
      HB (k11Launch w) f.history p iRel iAcq ∧
      HB (k11Launch w) f.history p iAcq iRst := by
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k11BaseLaunch w) init) run
  have hhist : f.history = f'.history := congrArg Machine.history hR.1
  obtain ⟨iRel, iAcq, iRst, hRel, hAcq, hRst, hhb1, hhb2⟩ :=
    k11Base_hb_arrival_before_acquire w init hfresh run' (wrap_complete hR done) src dst p
  have hi0 : (k11BaseLaunch w).initialCount = (k11Launch w).initialCount := by
    funext c; cases c <;> rfl
  exact ⟨iRel, iAcq, iRst, hhist ▸ hRel, hhist ▸ hAcq, hhist ▸ hRst,
    hhist ▸ hb_of_same_fields rfl rfl hi0 hhb1,
    hhist ▸ hb_of_same_fields rfl rfl hi0 hhb2⟩

private theorem list_filterMap_split_at {α β : Type} (g : α → Option β) {xs : List α} {i : Nat}
    {a : α} {b : β} (hi : xs[i]? = some a) (hg : g a = some b) :
    xs.filterMap g = (xs.take i).filterMap g ++ b :: (xs.drop (i + 1)).filterMap g := by
  have hlt : i < xs.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi; cases hi
  have ha : xs[i] = a := by rw [List.getElem?_eq_getElem hlt] at hi; exact Option.some.inj hi
  have hsplit : xs = xs.take i ++ a :: xs.drop (i + 1) := by
    rw [← ha]
    have h1 := List.take_append_drop i xs
    have h2 : xs.drop i = xs[i] :: xs.drop (i + 1) := List.drop_eq_getElem_cons hlt
    rw [h2] at h1; exact h1.symm
  conv_lhs => rw [hsplit]
  simp [List.filterMap_append, hg]

private theorem countP_arrivals_eq_exact {h : History} {who : Agent} {r : Nat}
    (hall : ∀ x ∈ h, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = k11Phase r →
      ae.2 = .bump ⟨k11Phase r, .add, 1, .atomic .cta .release⟩) :
    (h.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨k11Phase r, .add, 1, .atomic .cta .release⟩)) =
    Trace.arrivals (h.filterMap Occurrence.event?) who (k11Phase r) := by
  unfold Trace.arrivals
  induction h with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.filterMap_cons]
    cases hx : x.event? with
    | none => exact ih (fun y hy => hall y (.tail _ hy))
    | some ae =>
      simp only [List.countP_cons]
      have htail := ih (fun y hy => hall y (.tail _ hy))
      have hpred : decide (ae.1 = who ∧ ae.2.bump? = some ⟨k11Phase r, .add, 1, .atomic .cta .release⟩) =
          decide (ae.1 = who ∧ ae.2.bump?.map Bump.counter = some (k11Phase r)) := by
        cases hb : ae.2.bump? with
        | none => simp
        | some b =>
          by_cases hc : b.counter = k11Phase r
          · have hev := hall x (.head _) ae hx b hb hc
            rw [hev] at hb; simp [Event.bump?] at hb; subst hb
            simp
          · have hne : b ≠ ⟨k11Phase r, .add, 1, .atomic .cta .release⟩ := by
              intro heq; subst heq; exact hc rfl
            simp [hc, hne]
      rw [hpred, htail]

private theorem k11_arrivals_le_one {M : K11ModeSpec} {f : Config (Except String Scale.Cursor)}
    (inv : K11BaseInv M f) (r : Fin 3) (tx : Fin 128) (n : Nat) :
    Trace.arrivals ((f.history.take n).filterMap Occurrence.event?) (k11Actor r.val tx.val) (k11Phase r.val) ≤ 1 := by
  have hpref : (f.history.take n).filterMap Occurrence.event? <+: f.trace := by
    have hsplit : f.history = f.history.take n ++ f.history.drop n := (List.take_append_drop n f.history).symm
    exact ⟨(f.history.drop n).filterMap Occurrence.event?, by
      change (f.history.take n).filterMap Occurrence.event? ++ (f.history.drop n).filterMap Occurrence.event? = f.history.filterMap Occurrence.event?
      rw [← List.filterMap_append, ← hsplit]⟩
  have hle : Trace.arrivals ((f.history.take n).filterMap Occurrence.event?) (k11Actor r.val tx.val) (k11Phase r.val) ≤
      Trace.arrivals f.trace (k11Actor r.val tx.val) (k11Phase r.val) :=
    hpref.sublist.countP_le
  have hfilt : Trace.arrivals f.trace (k11Actor r.val tx.val) (k11Phase r.val) =
      Trace.arrivals (f.trace.filter fun y => decide (y.1 = k11Actor r.val tx.val)) (k11Actor r.val tx.val) (k11Phase r.val) := by
    simp only [Trace.arrivals, List.countP_filter]
    congr 1; funext y; by_cases h : y.1 = k11Actor r.val tx.val <;> simp [h]
  rw [hfilt, inv.trace_in r tx] at hle
  have htake : Trace.arrivals ((k11ActorTrace M r.val tx.val).take (k11EmittedCount tx.val (inv.stage r tx).1))
      (k11Actor r.val tx.val) (k11Phase r.val) ≤
      Trace.arrivals (k11ActorTrace M r.val tx.val) (k11Actor r.val tx.val) (k11Phase r.val) :=
    (List.take_prefix _ _).sublist.countP_le
  have hfull : Trace.arrivals (k11ActorTrace M r.val tx.val) (k11Actor r.val tx.val) (k11Phase r.val) = 1 := by
    by_cases htx : tx.val < 3 <;> simp [k11ActorTrace, htx, Trace.arrivals, Event.bump?]
  omega

/-- **Full CTA-join HB ordering (zero `CountingEdge`s, under A5(a)):**
On every completed schedule of K11 from `K11FreshFlags init`, for every pair of ranks
`src, dst : Fin 3` and every thread `tx : Fin 128` on rank `dst` (both active `tx < 3` and
inactive `3 ≤ tx < 128`), `k11Actor src dst`'s arrival release happens-before `k11Actor dst tx`'s
`T.sync_threads()` exit wait (chaining `k11_hb_arrival_before_acquire` → PO → `RoundEdge` via
`SoundLaunch.no_lag`). -/
theorem k11_hb_cta_join (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init)
    {cs f} (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) (done : Complete f)
    (src dst : Fin 3) (tx : Fin 128) (p : Addr) :
    ∃ iRel iArr iExit,
      f.history[iRel]? = some (.issued (k11Actor src.val dst.val)
        ⟨k11Actor src.val dst.val, .access .store (flagAddr dst.val src.val) (.atomic .sys .release),
         .store (.of .nat 1)⟩) ∧
      f.history[iArr]? = some (.issued (k11Actor dst.val src.val)
        ⟨k11Actor dst.val src.val, .bump ⟨k11Phase dst.val, .add, 1, .atomic .cta .release⟩, .noValue⟩) ∧
      f.history[iExit]? = some (.issued (k11Actor dst.val tx.val)
        ⟨k11Actor dst.val tx.val, .wait (k11Phase dst.val) .ge 128 (.atomic .cta .acquire), .noValue⟩) ∧
      HB (k11Launch w) f.history p iRel iExit ∧
      HB (k11Launch w) f.history p iArr iExit := by
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k11BaseLaunch w) init) run
  have hhist : f.history = f'.history := congrArg Machine.history hR.1
  have htrEq : f.trace = f'.trace := congrArg Machine.trace hR.1
  have done' := wrap_complete hR done
  obtain ⟨inv⟩ := k11FlagInv_run (by omega) k11Args_ofProgram k11Spec_bodyProps w init hfresh run'
  have hsc7 := k11Base_complete_stage inv.toK11BaseInv done' dst ⟨src.val, by omega⟩
  have htx7 := k11Base_complete_stage inv.toK11BaseInv done' dst tx
  obtain ⟨iRel, iAcq, iRst, hRel, hAcq, hRst, hhbRA, hhbAR⟩ :=
    k11Base_hb_arrival_before_acquire w init hfresh run' done' src dst p
  obtain ⟨iArr, hArr, hltRstArr⟩ := inv.sync_arr dst ⟨src.val, by omega⟩ (by omega)
  obtain ⟨iExit, hExit⟩ := inv.sync_exit dst tx (by omega)
  have hltRArr : iRst < iArr := hltRstArr (by simp [src.isLt]) iRst _ hRst rfl
  have hhbRstArr : HB (k11BaseLaunch w) f'.history p iRst iArr :=
    .single ⟨_, _, hRst, hArr, hltRArr, Or.inl ⟨k11Actor dst.val src.val, rfl, rfl⟩⟩
  -- Use `SoundLaunch.no_lag` on `k11_soundLaunch w` at `iExit`!
  have htrSplit : f.trace = (f.history.take iExit).filterMap Occurrence.event? ++
      (k11Actor dst.val tx.val, Event.wait (k11Phase dst.val) .ge 128 (.atomic .cta .acquire)) ::
        (f.history.drop (iExit + 1)).filterMap Occurrence.event? :=
    list_filterMap_split_at Occurrence.event? (hhist ▸ hExit) rfl
  have hnoLag := SoundLaunch.no_lag (k11_soundLaunch w) run (k11Phase_isBarrier dst.val)
    (k11Roster_phase dst.isLt) _ _ _ _ _ _ htrSplit
  -- Also `RosterDiscipline` gives `0 < arrivals pre (k11Actor dst tx) (k11Phase dst)`!
  have hdisc := (k11_soundLaunch w).rosters init cs f run
  have hposSelf : 0 < Trace.arrivals ((f.history.take iExit).filterMap Occurrence.event?)
      (k11Actor dst.val tx.val) (k11Phase dst.val) :=
    ((hdisc _ _ _ htrSplit (k11Phase dst.val) (k11Phase_isBarrier dst.val)).2
      .ge 128 (.atomic .cta .acquire) (k11RosterMembers dst.val) rfl (k11Roster_phase dst.isLt)).2.2.1
  have hallArr : ∀ y ∈ k11RosterMembers dst.val,
      1 ≤ Trace.arrivals ((f'.history.take iExit).filterMap Occurrence.event?) y (k11Phase dst.val) := by
    intro y hy
    have h1 := hnoLag y hy
    rw [hhist] at h1 hposSelf
    omega
  -- Every bump of `k11Phase dst` in `f'.history` is an `add 1` release by a member of `k11RosterMembers dst`!
  have hbumps : ∀ x ∈ f'.history, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = k11Phase dst.val →
      ae.1 ∈ k11RosterMembers dst.val ∧ ae.2 = .bump ⟨k11Phase dst.val, .add, 1, .atomic .cta .release⟩ := by
    intro x hx ae hae b hb hc
    obtain ⟨hseg, hdel, hiss⟩ := inv.hist_access x hx
    cases x with
    | segment => simp [Occurrence.event?] at hae
    | delivered a t st => exact absurd rfl (hdel a t st)
    | issued a em =>
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae
      obtain ⟨r', tx', rfl, hact, htr⟩ := hiss a em rfl
      by_cases htx' : tx'.val < 3
      · simp only [k11ActorTrace, htx', ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false,
          Prod.mk.injEq] at htr
        rcases htr with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at hb
        · simp [Event.bump?] at hb
        · simp [Event.bump?] at hb
        · simp [Event.bump?] at hb
        · simp [Event.bump?] at hb
        · simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hb
          subst hb; have hrEq : r'.val = dst.val := k11Phase_inj hc
          rw [hrEq] at h hact
          exact ⟨hact ▸ mem_k11RosterMembers tx'.isLt, h⟩
        · simp [Event.bump?] at hb
      · simp only [k11ActorTrace, htx', ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false,
          Prod.mk.injEq] at htr
        rcases htr with ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at hb
        · simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hb
          subst hb; have hrEq : r'.val = dst.val := k11Phase_inj hc
          rw [hrEq] at h hact
          exact ⟨hact ▸ mem_k11RosterMembers tx'.isLt, h⟩
        · simp [Event.bump?] at hb
  -- Prove `iArr < iExit` (otherwise `iExit ≤ iArr`, so `k11Actor dst src` would have ≥ 1 arrival in `take iExit` AND another at `iArr`, giving ≥ 2 arrivals, contradicting `k11_arrivals_le_one`!)
  have hltArrExit : iArr < iExit := by
    by_contra hge
    have hle : iExit ≤ iArr := by omega
    have hge1 : 1 ≤ Trace.arrivals ((f'.history.take iExit).filterMap Occurrence.event?)
        (k11Actor dst.val src.val) (k11Phase dst.val) :=
      hallArr (k11Actor dst.val src.val) (mem_k11RosterMembers (by omega))
    have hltLen : iArr < f'.history.length := by
      by_contra h; rw [List.getElem?_eq_none (by omega)] at hArr; cases hArr
    have htake : f'.history.take (iArr + 1) =
        f'.history.take iExit ++ (f'.history.drop iExit).take (iArr - iExit) ++
          [.issued (k11Actor dst.val src.val)
            ⟨k11Actor dst.val src.val, .bump ⟨k11Phase dst.val, .add, 1, .atomic .cta .release⟩, .noValue⟩] := by
      have h1 : f'.history.take (iArr + 1) = f'.history.take iArr ++ [f'.history[iArr]] :=
        List.take_succ_eq_append_getElem hltLen
      have h2 : f'.history[iArr] = .issued (k11Actor dst.val src.val)
          ⟨k11Actor dst.val src.val, .bump ⟨k11Phase dst.val, .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
        rw [List.getElem?_eq_getElem hltLen] at hArr; exact Option.some.inj hArr
      have h3 : f'.history.take iArr = f'.history.take iExit ++ (f'.history.drop iExit).take (iArr - iExit) := by
        have := List.take_append_drop iExit (f'.history.take iArr)
        rw [List.take_take, Nat.min_eq_left hle, List.drop_take] at this
        exact this.symm
      rw [h1, h2, h3]
    have hge2 : 2 ≤ Trace.arrivals ((f'.history.take (iArr + 1)).filterMap Occurrence.event?)
        (k11Actor dst.val src.val) (k11Phase dst.val) := by
      rw [htake]
      unfold Trace.arrivals at hge1 ⊢
      rw [List.filterMap_append, List.filterMap_append, List.countP_append, List.countP_append]
      have hlast1 : ([Occurrence.issued (k11Actor dst.val src.val)
          ⟨k11Actor dst.val src.val, .bump ⟨k11Phase dst.val, .add, 1, .atomic .cta .release⟩, .noValue⟩].filterMap Occurrence.event?).countP
          (fun x => decide (x.1 = k11Actor dst.val src.val ∧ x.2.bump?.map Bump.counter = some (k11Phase dst.val))) = 1 := by
        simp [Occurrence.event?, Event.bump?]
      omega
    have hle1 := k11_arrivals_le_one inv.toK11BaseInv dst ⟨src.val, by omega⟩ (iArr + 1)
    dsimp only at hle1; omega
  -- Arrivals of `k11Actor dst src` in `take (iArr + 1)` equals 1!
  have harrAt1 : Trace.arrivals ((f'.history.take (iArr + 1)).filterMap Occurrence.event?)
      (k11Actor dst.val src.val) (k11Phase dst.val) = 1 := by
    have hle1 := k11_arrivals_le_one inv.toK11BaseInv dst ⟨src.val, by omega⟩ (iArr + 1)
    dsimp only at hle1
    have hltLen : iArr < f'.history.length := by
      by_contra h; rw [List.getElem?_eq_none (by omega)] at hArr; cases hArr
    have hge1 : 1 ≤ Trace.arrivals ((f'.history.take (iArr + 1)).filterMap Occurrence.event?)
        (k11Actor dst.val src.val) (k11Phase dst.val) := by
      rw [List.take_succ_eq_append_getElem hltLen]
      have h2 : f'.history[iArr] = .issued (k11Actor dst.val src.val)
          ⟨k11Actor dst.val src.val, .bump ⟨k11Phase dst.val, .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
        rw [List.getElem?_eq_getElem hltLen] at hArr; exact Option.some.inj hArr
      rw [h2]
      simp [List.filterMap_append, Occurrence.event?, Trace.arrivals, List.countP_append, Event.bump?]
    omega
  -- Construct `RoundEdge` directly between `iArr` and `iExit`!
  have hround : RoundEdge (k11BaseLaunch w) f'.history p iArr iExit := by
    refine ⟨k11Phase dst.val, k11Actor dst.val src.val, k11Actor dst.val tx.val,
      .atomic .cta .release, .atomic .cta .acquire, k11RosterMembers dst.val, 1,
      k11Phase_isBarrier dst.val, k11Roster_phase dst.isLt, k11RosterMembers_nodup dst.val,
      mem_k11RosterMembers (by omega), mem_k11RosterMembers tx.isLt,
      rfl, by omega, hltArrExit,
      by rw [hArr]; rfl,
      by rw [hExit, k11RosterMembers_len]; rfl,
      fun x hx ae hae b hb hc => hbumps x (List.mem_of_mem_take hx) ae hae b hb hc,
      ⟨?_, fun who hwho => ?_⟩,
      by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, k11Actor, Agent.cta?]⟩
    · dsimp only
      rw [countP_arrivals_eq_exact (fun x hx => fun ae hae b hb hc =>
        (hbumps x (List.mem_of_mem_take hx) ae hae b hb hc).2)]
      exact harrAt1
    · dsimp only
      rw [countP_arrivals_eq_exact (fun x hx => fun ae hae b hb hc =>
        (hbumps x (List.mem_of_mem_take hx) ae hae b hb hc).2)]
      exact hallArr who hwho
  have hhbArrExit : HB (k11BaseLaunch w) f'.history p iArr iExit :=
    .single ⟨_, _, hArr, hExit, hltArrExit, Or.inr (Or.inl hround)⟩
  have hhbRelExit : HB (k11BaseLaunch w) f'.history p iRel iExit :=
    hhbRA.trans (hhbAR.trans (hhbRstArr.trans hhbArrExit))
  have hi0 : (k11BaseLaunch w).initialCount = (k11Launch w).initialCount := by
    funext c; cases c <;> rfl
  exact ⟨iRel, iArr, iExit, hhist ▸ hRel, hhist ▸ hArr, hhist ▸ hExit,
    hhist ▸ hb_of_same_fields rfl rfl hi0 hhbRelExit,
    hhist ▸ hb_of_same_fields rfl rfl hi0 hhbArrExit⟩

private theorem k11Base_post (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11BaseLaunch w) ((k11BaseLaunch w).initial init) cs f) (done : Complete f) :
    K11FlagsZero f.mem := by
  intro dst src
  obtain ⟨inv⟩ := k11FlagInv_run (by omega) k11Args_ofProgram k11Spec_bodyProps w init hfresh run
  have hsc7 := k11Base_complete_stage inv.toK11BaseInv done dst ⟨src.val, by omega⟩
  exact (inv.flag_cell dst src).2.2 (by omega) |>.1

/-- All-schedules K11 postcondition: on every completed run from `K11FreshFlags init`, every flag
word `symm_flag[dst, src]` returns to `0`. -/
theorem k11_post (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) {cs f}
    (run : Run (k11Launch w) ((k11Launch w).initial init) cs f) (done : Complete f) :
    K11FlagsZero f.mem := by
  obtain ⟨f', run', hR⟩ := wrap_run_sim (wrap_initial_rel (k11BaseLaunch w) init) run
  have hmem : f.mem = f'.mem := congrArg Machine.mem hR.1
  rw [hmem]
  exact k11Base_post w init hfresh run' (wrap_complete hR done)

/-! ## 5. Completing Schedule for All 384 Threads and `ImplementsAll ∧ Completes` -/

private theorem run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs1 cs2 : Schedule}
    (r1 : Run l s cs1 t) (r2 : Run l t cs2 u) : Run l s (cs1 ++ cs2) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Helper: execute one ready segment + singleton emission firing for `(r, tx)` at `st < 6`. -/
private theorem k11_exec_emit {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r : Fin 3) (tx : Fin 128) (st : Fin 7)
    (hreach : tx.val < 3 ∨ st.val = 0 ∨ st.val = 5 ∨ st.val = 6)
    {e : Event} {d : AccessValue} {nextPC : Scale.Cursor}
    (hnx : k11ExpectedNext M r.val tx.val st = .emitGroup ⟨k11Actor r.val tx.val, e, d⟩ [] (fun _ => .ok nextPC))
    {s : Config (Except String Scale.Cursor)}
    (hpc : s.pc (k11Actor r.val tx.val) = some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val st))))
    (hacc : e.AccessibleBy k11Symm (k11Actor r.val tx.val))
    (hnotIF : ∀ k q m, (k, q, m) ∈ e.accesses → ¬ InFlight s.trace q)
    (hnoPF : ¬ PendingFence s.toMachine ⟨k11Actor r.val tx.val, e, d⟩)
    (hnoInit : ∀ tr, e ≠ .initiate tr)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (k11BaseLaunchOf p w) s.toMachine ⟨k11Actor r.val tx.val, e, d⟩ mem' pend' v) :
    let t : Config (Except String Scale.Cursor) := {
      mem := mem'
      history := s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅,
        .issued (k11Actor r.val tx.val) ⟨k11Actor r.val tx.val, e, d⟩]
      pending := pend'
      pc := Function.update s.pc (k11Actor r.val tx.val) (some (.ready (.ok nextPC)))
    }
    Run (k11BaseLaunchOf p w) s [.agent (k11Actor r.val tx.val), .agent (k11Actor r.val tx.val)] t := by
  obtain ⟨hag, hrun, hreads, hwrites, hnext⟩ := k11_step_eval (M := M) hof w r tx st hreach
  have hseg : step (k11BaseLaunchOf p w) s (.agent (k11Actor r.val tx.val)) {
      mem := s.mem
      history := s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅]
      pending := s.pending
      pc := Function.update s.pc (k11Actor r.val tx.val)
        (some (.waiting ⟨k11Actor r.val tx.val, e, d⟩ [] (fun _ => .ok nextPC))) } := by
    have hstep := step.segment (l := k11BaseLaunchOf p w) (s := s) (a := k11Actor r.val tx.val)
      (pc := .ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val st))
      (seg := ((k11BaseLaunchOf p w).program (k11Actor r.val tx.val)).segment
        (.ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val st)))
      (mem := s.mem) hpc rfl hag
      (fun _ hp => by rw [hreads, hwrites, Set.union_empty] at hp; cases hp) (hrun s.mem)
    simpa only [hreads, hwrites, hnext, hnx, Next.cursor] using hstep
  have htrSame : (Machine.mk s.mem (s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅]) s.pending).trace = s.trace := by
    simp [Machine.trace, Occurrence.event?]
  have hpfSame : ¬ PendingFence (Machine.mk s.mem (s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅]) s.pending)
      ⟨k11Actor r.val tx.val, e, d⟩ := by
    intro hpf; apply hnoPF
    rcases hpf with ⟨o, ho, i, m, b, q, rk, h1, h2, h3, hi, h5, h6, h7, h8, h9⟩ | ⟨h1, o, ho, h2, h3⟩
    · refine Or.inl ⟨o, ho, i, m, b, q, rk, h1, h2, h3, ?_, h5, h6, h7, h8, h9⟩
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi; exact hi
      · rw [List.getElem?_append_right (by omega)] at hi
        cases hsub : i - s.history.length with
        | zero => rw [hsub] at hi; simp [Occurrence.event?] at hi
        | succ _ => rw [hsub] at hi; simp at hi
    · exact Or.inr ⟨h1, o, ho, h2, h3⟩
  have hfire' : Fire (k11BaseLaunchOf p w)
      (Machine.mk s.mem (s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅]) s.pending)
      ⟨k11Actor r.val tx.val, e, d⟩ mem' pend' v := by
    cases hfire with
    | load => exact .load _ _ _
    | store => exact .store _ _ _ _
    | update => exact .update _ _ _ _
    | fence => exact .fence _ _
    | wait _ c cmp n m old hread henab =>
      exact .wait _ c cmp n m old (by cases c <;> simp only [Machine.count?, htrSame] at hread ⊢ <;> exact hread) henab
    | bump _ b old hread =>
      exact .bump _ b old (fun hop => by
        have h := hread hop
        cases hc : b.counter with
        | word q => simp only [hc, Machine.count?] at h ⊢; exact h
        | _ => simp only [hc, Machine.count?, htrSame] at h ⊢; exact h)
    | discardAdd _ q n m old hread => exact .discardAdd _ q n m old hread
    | initiate => exact absurd rfl (hnoInit _)
  have hfg := step.fire (l := k11BaseLaunchOf p w)
    (s := { mem := s.mem, history := s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅],
            pending := s.pending,
            pc := Function.update s.pc (k11Actor r.val tx.val)
              (some (.waiting ⟨k11Actor r.val tx.val, e, d⟩ [] (fun _ => .ok nextPC))) })
    (a := k11Actor r.val tx.val)
    (by dsimp only; exact Function.update_self _ _ _) (fun _ hx => by simp at hx; subst hx; exact within_self' _)
    (.cons (x := ⟨k11Actor r.val tx.val, e, d⟩) hacc (fun k q m ha => by rw [htrSame]; exact hnotIF k q m ha) hpfSame hfire' (.nil _))
  simp only [List.append_assoc, List.cons_append, List.nil_append, Function.update_idem] at hfg
  exact .cons hseg (.cons hfg (.nil _))

/-- Helper: execute the final finishing segment (`st = 6 → none`) for `(r, tx)`. -/
private theorem k11_exec_finish {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r : Fin 3) (tx : Fin 128)
    {s : Config (Except String Scale.Cursor)}
    (hpc : s.pc (k11Actor r.val tx.val) = some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val ⟨6, by decide⟩)))) :
    let t : Config (Except String Scale.Cursor) := {
      mem := s.mem
      history := s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅]
      pending := s.pending
      pc := Function.update s.pc (k11Actor r.val tx.val) none
    }
    Run (k11BaseLaunchOf p w) s [.agent (k11Actor r.val tx.val)] t := by
  obtain ⟨hag, hrun, hreads, hwrites, hnext⟩ :=
    k11_step_eval (M := M) hof w r tx ⟨6, by decide⟩ (Or.inr (Or.inr (Or.inr rfl)))
  have hstep := step.segment (l := k11BaseLaunchOf p w) (s := s) (a := k11Actor r.val tx.val)
    (pc := .ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val ⟨6, by decide⟩))
    (seg := ((k11BaseLaunchOf p w).program (k11Actor r.val tx.val)).segment
      (.ok (k11PC M.sc M.smW M.smS M.rv r.val tx.val ⟨6, by decide⟩)))
    (mem := s.mem) hpc rfl hag
    (fun _ hp => by rw [hreads, hwrites, Set.union_empty] at hp; cases hp) (hrun s.mem)
  rw [hreads, hwrites, hnext] at hstep
  simpa only [k11ExpectedNext, Next.cursor] using Run.cons hstep (.nil _)

private theorem k11_run_phase1 {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r tx : Fin 3)
    {s : Config (Except String Scale.Cursor)}
    (hpc : s.pc (k11Actor r.val tx.val) =
      some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨0, by decide⟩))))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hzero : s.mem.cell (flagAddr tx.val r.val) = .of .nat 0) :
    ∃ cs t, Run (k11BaseLaunchOf p w) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      (∀ r' : Fin 3, Counter.value (k11BaseLaunchOf p w).initialCount t.trace (k11Phase r'.val) =
        Counter.value (k11BaseLaunchOf p w).initialCount s.trace (k11Phase r'.val)) ∧
      t.pc = Function.update s.pc (k11Actor r.val tx.val)
        (some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨2, by decide⟩)))) ∧
      t.mem.cell (flagAddr tx.val r.val) = .of .nat 1 ∧
      ∀ q, q ≠ flagAddr tx.val r.val → t.mem.cell q = s.mem.cell q := by
  let M := k11SysMode rv hrv
  have htx128 : tx.val < 128 := by omega
  have hnoPF : ∀ m x, m.pending = [] → ¬ PendingFence m x := by
    intro m x hnil hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
  have h1 := k11_exec_emit (M := M) hof w r ⟨tx.val, htx128⟩ ⟨0, by decide⟩ (Or.inl tx.isLt)
    (e := .wait (.word (flagAddr tx.val r.val)) .eq 0 (.atomic .sys .acquire))
    (by simp only [k11ExpectedNext, M, k11SysMode, tx.isLt, ↓reduceIte]; rfl) hpc
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hclean _)
    (hnoPF _ _ hp) (fun _ h => by cases h)
    (.wait _ _ _ _ _ 0 (by show (s.mem.cell (flagAddr tx.val r.val)).readAs .nat = some 0; rw [hzero]; rfl) rfl)
  set s1 : Config (Except String Scale.Cursor) := {
    mem := s.mem
    history := s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅,
      .issued (k11Actor r.val tx.val)
        ⟨k11Actor r.val tx.val, .wait (.word (flagAddr tx.val r.val)) .eq 0 (.atomic .sys .acquire), .noValue⟩]
    pending := s.pending
    pc := Function.update s.pc (k11Actor r.val tx.val)
      (some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨1, by decide⟩))))
  }
  have hcl1 : ∀ x ∈ s1.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr heq
    have htr1 : s1.trace = s.trace ++ [(k11Actor r.val tx.val, .wait (.word (flagAddr tx.val r.val)) .eq 0 (.atomic .sys .acquire))] := by
      simp [s1, Machine.trace, Occurrence.event?]
    rw [htr1, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hclean x hx tr heq
    · cases heq
  have h2 := k11_exec_emit (M := M) hof w r ⟨tx.val, htx128⟩ ⟨1, by decide⟩ (Or.inl tx.isLt)
    (by simp only [k11ExpectedNext, M, k11SysMode]; rfl) (s := s1) (by simp [s1, M, k11SysMode])
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl1 _)
    (hnoPF _ _ hp) (fun _ h => by cases h) (.store _ _ _ _)
  refine ⟨_, _, run_trans h1 h2, hp, ?_, ?_, ?_, ?_, fun q hne => ?_⟩
  · intro x hx tr heq
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hcl1 x hx tr heq
    · cases heq
  · intro r'
    change Counter.value (k11BaseLaunchOf p w).initialCount
      ((s1.history ++ [Occurrence.segment (k11Actor r.val tx.val) ∅ ∅,
          Occurrence.issued (k11Actor r.val tx.val)
            ⟨k11Actor r.val tx.val, .access .store (flagAddr tx.val r.val) (.atomic .sys .release), .store (.of .nat 1)⟩]).filterMap Occurrence.event?)
      (k11Phase r'.val) = _
    simp only [s1, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
      Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, Event.bump?]
    rfl
  · simp [s1, Function.update_idem]
  · exact w.read_same _ _ _
  · exact w.read_other _ _ _ _ hne

private theorem k11_run_phase2 {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r tx : Fin 3)
    {s : Config (Except String Scale.Cursor)}
    (hpc : s.pc (k11Actor r.val tx.val) =
      some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨2, by decide⟩))))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hone : s.mem.cell (flagAddr r.val tx.val) = .of .nat 1) :
    ∃ cs t, Run (k11BaseLaunchOf p w) s cs t ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      (∀ r' : Fin 3, Counter.value (k11BaseLaunchOf p w).initialCount t.trace (k11Phase r'.val) =
        Counter.value (k11BaseLaunchOf p w).initialCount s.trace (k11Phase r'.val)) ∧
      t.pc = Function.update s.pc (k11Actor r.val tx.val)
        (some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨4, by decide⟩)))) ∧
      t.mem.cell (flagAddr r.val tx.val) = .of .nat rv ∧
      ∀ q, q ≠ flagAddr r.val tx.val → t.mem.cell q = s.mem.cell q := by
  let M := k11SysMode rv hrv
  have htx128 : tx.val < 128 := by omega
  have hnoPF : ∀ m x, m.pending = [] → ¬ PendingFence m x := by
    intro m x hnil hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
  have h1 := k11_exec_emit (M := M) hof w r ⟨tx.val, htx128⟩ ⟨2, by decide⟩ (Or.inl tx.isLt)
    (e := .wait (.word (flagAddr r.val tx.val)) .eq 1 (.atomic .sys .acquire))
    (by simp only [k11ExpectedNext, M, k11SysMode]; rfl) hpc
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hclean _)
    (hnoPF _ _ hp) (fun _ h => by cases h)
    (.wait _ _ _ _ _ 1 (by show (s.mem.cell (flagAddr r.val tx.val)).readAs .nat = some 1; rw [hone]; rfl) rfl)
  set s1 : Config (Except String Scale.Cursor) := {
    mem := s.mem
    history := s.history ++ [.segment (k11Actor r.val tx.val) ∅ ∅,
      .issued (k11Actor r.val tx.val)
        ⟨k11Actor r.val tx.val, .wait (.word (flagAddr r.val tx.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩]
    pending := s.pending
    pc := Function.update s.pc (k11Actor r.val tx.val)
      (some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨3, by decide⟩))))
  }
  have hcl1 : ∀ x ∈ s1.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr heq
    have htr1 : s1.trace = s.trace ++ [(k11Actor r.val tx.val, .wait (.word (flagAddr r.val tx.val)) .eq 1 (.atomic .sys .acquire))] := by
      simp [s1, Machine.trace, Occurrence.event?]
    rw [htr1, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hclean x hx tr heq
    · cases heq
  have h2 := k11_exec_emit (M := M) hof w r ⟨tx.val, htx128⟩ ⟨3, by decide⟩ (Or.inl tx.isLt)
    (by simp only [k11ExpectedNext, M, k11SysMode]; rfl) (s := s1) (by simp [s1, M, k11SysMode])
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl1 _)
    (hnoPF _ _ hp) (fun _ h => by cases h) (.store _ _ _ _)
  refine ⟨_, _, run_trans h1 h2, hp, ?_, ?_, ?_, ?_, fun q hne => ?_⟩
  · intro x hx tr heq
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hcl1 x hx tr heq
    · cases heq
  · intro r'
    change Counter.value (k11BaseLaunchOf p w).initialCount
      ((s1.history ++ [Occurrence.segment (k11Actor r.val tx.val) ∅ ∅,
          Occurrence.issued (k11Actor r.val tx.val)
            ⟨k11Actor r.val tx.val, .access .store (flagAddr r.val tx.val) (.atomic .sys .release), .store (.of .nat rv)⟩]).filterMap Occurrence.event?)
      (k11Phase r'.val) = _
    simp only [s1, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
      Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, Event.bump?]
    rfl
  · simp [s1, Function.update_idem]
  · exact w.read_same _ _ _
  · exact w.read_other _ _ _ _ hne

/-- Symbolic induction on `k ≤ 128`: advance threads `0 .. k-1` on rank `r` through `sync_threads()`
arrival (`pc4 → pc5` for `tx < 3`, `pc0 → pc5` for `3 ≤ tx < 128`), incrementing `k11Phase r` by `k`
without changing memory or other ranks' counters/PCs. -/
private theorem k11_run_sync_arrive_range {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r : Fin 3) (k : Nat) (hk : k ≤ 128)
    {s : Config (Except String Scale.Cursor)}
    (hp : s.pending = [])
    (hpc : ∀ tx : Nat, tx < k →
      s.pc (k11Actor r.val tx) = some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx
        (if tx < 3 then ⟨4, by decide⟩ else ⟨0, by decide⟩))))) :
    ∃ cs t, Run (k11BaseLaunchOf p w) s cs t ∧
      t.mem = s.mem ∧
      t.pending = [] ∧
      Counter.value (k11BaseLaunchOf p w).initialCount t.trace (k11Phase r.val) =
        Counter.value (k11BaseLaunchOf p w).initialCount s.trace (k11Phase r.val) + k ∧
      (∀ r' : Fin 3, r' ≠ r →
        Counter.value (k11BaseLaunchOf p w).initialCount t.trace (k11Phase r'.val) =
          Counter.value (k11BaseLaunchOf p w).initialCount s.trace (k11Phase r'.val)) ∧
      (∀ tx : Nat, tx < k →
        t.pc (k11Actor r.val tx) = some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx ⟨5, by decide⟩)))) ∧
      (∀ a, (∀ tx, tx < k → a ≠ k11Actor r.val tx) → t.pc a = s.pc a) := by
  let M := k11SysMode rv hrv
  induction k with
  | zero =>
    exact ⟨[], s, .nil _, rfl, hp, by omega, fun _ _ => rfl, fun _ h => by omega, fun _ _ => rfl⟩
  | succ m ih =>
    obtain ⟨cs1, s1, r1, hm1, hp1, hcnt1, hother1, hpc1, hrest1⟩ :=
      ih (by omega) (fun tx htx => hpc tx (by omega))
    have hm128 : m < 128 := by omega
    have hpcM : s1.pc (k11Actor r.val m) =
        some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val m
          (if m < 3 then ⟨4, by decide⟩ else ⟨0, by decide⟩)))) := by
      rw [hrest1 _ (fun tx htx => k11Actor_ne (Or.inr (by omega)))]
      exact hpc m (by omega)
    have hnoPF : ¬ PendingFence s1.toMachine
        ⟨k11Actor r.val m, .bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
      intro hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hp1] at ho; cases ho)
    have hstep : Run (k11BaseLaunchOf p w) s1 [.agent (k11Actor r.val m), .agent (k11Actor r.val m)] {
        mem := s1.mem
        history := s1.history ++ [.segment (k11Actor r.val m) ∅ ∅,
          .issued (k11Actor r.val m)
            ⟨k11Actor r.val m, .bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩, .noValue⟩]
        pending := s1.pending
        pc := Function.update s1.pc (k11Actor r.val m)
          (some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val m ⟨5, by decide⟩)))) } := by
      by_cases hm3 : m < 3
      · rw [if_pos hm3] at hpcM
        exact k11_exec_emit (M := M) hof w r ⟨m, hm128⟩ ⟨4, by decide⟩ (Or.inl hm3)
          (by simp only [k11ExpectedNext, M, k11SysMode]) hpcM
          (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha)
          (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha) hnoPF
          (fun _ h => by cases h)
          (.bump _ _ (Counter.value (k11BaseLaunchOf p w).initialCount s1.trace (k11Phase r.val)) (fun _ => rfl))
      · rw [if_neg hm3] at hpcM
        exact k11_exec_emit (M := M) hof w r ⟨m, hm128⟩ ⟨0, by decide⟩ (Or.inr (Or.inl rfl))
          (by simp only [k11ExpectedNext, M, k11SysMode, hm3, ↓reduceIte]) hpcM
          (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha)
          (fun _ _ _ ha => by rw [k11Phase_bump_accesses] at ha; cases ha) hnoPF
          (fun _ h => by cases h)
          (.bump _ _ (Counter.value (k11BaseLaunchOf p w).initialCount s1.trace (k11Phase r.val)) (fun _ => rfl))
    refine ⟨_, _, run_trans r1 hstep, hm1, hp1, ?_, fun r' hne => ?_, fun tx htx => ?_, fun a ha => ?_⟩
    · change Counter.value (k11BaseLaunchOf p w).initialCount
        ((s1.history ++ [Occurrence.segment (k11Actor r.val m) ∅ ∅,
            Occurrence.issued (k11Actor r.val m)
              ⟨k11Actor r.val m, .bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩, .noValue⟩]).filterMap Occurrence.event?)
        (k11Phase r.val) = _
      have hinc : Counter.value (k11BaseLaunchOf p w).initialCount
          ((s1.history ++ [Occurrence.segment (k11Actor r.val m) ∅ ∅,
              Occurrence.issued (k11Actor r.val m)
                ⟨k11Actor r.val m, .bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩, .noValue⟩]).filterMap Occurrence.event?)
          (k11Phase r.val) =
          Counter.value (k11BaseLaunchOf p w).initialCount s1.trace (k11Phase r.val) + 1 := by
        simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
          Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, Event.bump?,
          ↓reduceIte, SignalOp.apply]
        rfl
      rw [hinc, hcnt1]; omega
    · change Counter.value (k11BaseLaunchOf p w).initialCount
        ((s1.history ++ [Occurrence.segment (k11Actor r.val m) ∅ ∅,
            Occurrence.issued (k11Actor r.val m)
              ⟨k11Actor r.val m, .bump ⟨k11Phase r.val, .add, 1, .atomic .cta .release⟩, .noValue⟩]).filterMap Occurrence.event?)
        (k11Phase r'.val) = _
      have hneP : k11Phase r.val ≠ k11Phase r'.val := fun h => hne (Fin.ext (k11Phase_inj h).symm)
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
        Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, Event.bump?,
        hneP, ↓reduceIte]
      exact hother1 r' hne
    · by_cases htm : tx = m
      · subst htm; simp
      · dsimp only; rw [Function.update_of_ne (k11Actor_ne (Or.inr htm))]
        exact hpc1 tx (by omega)
    · dsimp only; rw [Function.update_of_ne (ha m (by omega))]
      exact hrest1 a (fun tx htx => ha tx (by omega))

/-- Symbolic induction on `k ≤ 128`: advance threads `0 .. k-1` on rank `r` through `sync_threads()`
return wait (`pc5 → pc6`) and final finish (`pc6 → none`) once `k11Phase r = 128`. -/
private theorem k11_run_sync_exit_range {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (w : CellWrites) (r : Fin 3) (k : Nat) (hk : k ≤ 128)
    {s : Config (Except String Scale.Cursor)}
    (hp : s.pending = [])
    (hcnt : Counter.value (k11BaseLaunchOf p w).initialCount s.trace (k11Phase r.val) = 128)
    (hpc : ∀ tx : Nat, tx < k →
      s.pc (k11Actor r.val tx) = some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx ⟨5, by decide⟩)))) :
    ∃ cs t, Run (k11BaseLaunchOf p w) s cs t ∧
      t.mem = s.mem ∧
      t.pending = [] ∧
      (∀ r' : Fin 3, Counter.value (k11BaseLaunchOf p w).initialCount t.trace (k11Phase r'.val) =
        Counter.value (k11BaseLaunchOf p w).initialCount s.trace (k11Phase r'.val)) ∧
      (∀ tx : Nat, tx < k → t.pc (k11Actor r.val tx) = none) ∧
      (∀ a, (∀ tx, tx < k → a ≠ k11Actor r.val tx) → t.pc a = s.pc a) := by
  let M := k11SysMode rv hrv
  induction k with
  | zero =>
    exact ⟨[], s, .nil _, rfl, hp, fun _ => rfl, fun _ h => by omega, fun _ _ => rfl⟩
  | succ m ih =>
    obtain ⟨cs1, s1, r1, hm1, hp1, hcnt1, hpc1, hrest1⟩ :=
      ih (by omega) (fun tx htx => hpc tx (by omega))
    have hm128 : m < 128 := by omega
    have hpcM : s1.pc (k11Actor r.val m) =
        some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val m ⟨5, by decide⟩))) := by
      rw [hrest1 _ (fun tx htx => k11Actor_ne (Or.inr (by omega)))]
      exact hpc m (by omega)
    have hnoPF : ¬ PendingFence s1.toMachine
        ⟨k11Actor r.val m, .wait (k11Phase r.val) .ge 128 (.atomic .cta .acquire), .noValue⟩ := by
      intro hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hp1] at ho; cases ho)
    have hcntS1 : Counter.value (k11BaseLaunchOf p w).initialCount s1.trace (k11Phase r.val) = 128 := by
      rw [hcnt1 r, hcnt]
    have hwait := k11_exec_emit (M := M) hof w r ⟨m, hm128⟩ ⟨5, by decide⟩ (Or.inr (Or.inr (Or.inl rfl)))
      (by simp only [k11ExpectedNext, M, k11SysMode]; rfl) hpcM
      (fun _ _ _ ha => by rw [k11Phase_wait_accesses] at ha; cases ha)
      (fun _ _ _ ha => by rw [k11Phase_wait_accesses] at ha; cases ha) hnoPF (fun _ h => by cases h)
      (.wait _ _ _ _ _ 128 (by show some (Counter.value _ s1.trace (k11Phase r.val)) = some 128; rw [hcntS1]) (by show 128 ≤ 128; omega))
    set s2 : Config (Except String Scale.Cursor) := {
      mem := s1.mem
      history := s1.history ++ [.segment (k11Actor r.val m) ∅ ∅,
        .issued (k11Actor r.val m)
          ⟨k11Actor r.val m, .wait (k11Phase r.val) .ge 128 (.atomic .cta .acquire), .noValue⟩]
      pending := s1.pending
      pc := Function.update s1.pc (k11Actor r.val m)
        (some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val m ⟨6, by decide⟩))))
    }
    have hfin := k11_exec_finish (M := M) hof w r ⟨m, hm128⟩ (s := s2) (by simp [s2, M, k11SysMode])
    refine ⟨_, _, run_trans r1 (run_trans hwait hfin), hm1, hp1, fun r' => ?_, fun tx htx => ?_, fun a ha => ?_⟩
    · change Counter.value (k11BaseLaunchOf p w).initialCount
        ((s2.history ++ [Occurrence.segment (k11Actor r.val m) ∅ ∅]).filterMap Occurrence.event?)
        (k11Phase r'.val) = _
      simp only [s2, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
        Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, Event.bump?]
      exact hcnt1 r'
    · by_cases htm : tx = m
      · subst htm; simp [s2]
      · simp only [s2, Function.update_of_ne (k11Actor_ne (Or.inr htm))]
        exact hpc1 tx (by omega)
    · simp only [s2, Function.update_of_ne (ha m (by omega))]
      exact hrest1 a (fun tx htx => ha tx (by omega))

/-- Complete a full 384-thread K11 barrier run for arbitrary `rv < 2^31`:
Phase 1 (9 active threads wait 0 + store 1), Phase 2 (9 active threads wait 1 + store `rv`),
Phase 3 (all 384 threads arrive at `T.sync_threads()`), Phase 4 (all 384 threads pass
`T.sync_threads()` and finish), leaving every `flagAddr r tx = .of .nat rv`. -/
private theorem k11Base_complete_with_reset {p : Program} {rv : Nat} (hrv : rv < 2147483648)
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p "sys" "acquire" "release" rv)
    (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ∃ cs f, Run (k11BaseLaunchOf p w) ((k11BaseLaunchOf p w).initial init) cs f ∧
      Complete f ∧ f.mem.cell (flagAddr 0 0) = .of .nat rv := by
  let s0 := (k11BaseLaunchOf p w).initial init
  have hp0 : s0.pending = [] := rfl
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hcnt0 : ∀ r : Fin 3, Counter.value (k11BaseLaunchOf p w).initialCount s0.trace (k11Phase r.val) = 0 := by
    intro r; rfl
  have hA0 : ∀ (r : Fin 3) (tx : Fin 128),
      s0.pc (k11Actor r.val tx.val) =
        some (.ready (.ok (k11PC "sys" "acquire" "release" rv r.val tx.val ⟨0, by decide⟩))) := by
    intro r tx
    simp only [s0, Launch.initial, k11_start_of hof hbp w r tx, Option.map_some]
  have hz0 : ∀ r t : Fin 3, s0.mem.cell (flagAddr r.val t.val) = .of .nat 0 := fun r t => hfresh r t
  -- Phase 1: all 9 active actors wait 0 and set remote slot to 1.
  obtain ⟨_, s1, r1, p1, cl1, c1, pc1, f00, fr1⟩ := k11_run_phase1 hrv hof w 0 0 (hA0 0 ⟨0, by decide⟩) hp0 hcl0 (hz0 0 0)
  obtain ⟨_, s2, r2, p2, cl2, c2, pc2, f10, fr2⟩ := k11_run_phase1 hrv hof w 0 1 (by rw [pc1, Function.update_of_ne (by decide)]; exact hA0 0 ⟨1, by decide⟩) p1 cl1 (by rw [fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 1 0)
  obtain ⟨_, s3, r3, p3, cl3, c3, pc3, f20, fr3⟩ := k11_run_phase1 hrv hof w 0 2 (by rw [pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 0 ⟨2, by decide⟩) p2 cl2 (by rw [fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 2 0)
  obtain ⟨_, s4, r4, p4, cl4, c4, pc4, f01, fr4⟩ := k11_run_phase1 hrv hof w 1 0 (by rw [pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 ⟨0, by decide⟩) p3 cl3 (by rw [fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 0 1)
  obtain ⟨_, s5, r5, p5, cl5, c5, pc5, f11, fr5⟩ := k11_run_phase1 hrv hof w 1 1 (by rw [pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 ⟨1, by decide⟩) p4 cl4 (by rw [fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 1 1)
  obtain ⟨_, s6, r6, p6, cl6, c6, pc6, f21, fr6⟩ := k11_run_phase1 hrv hof w 1 2 (by rw [pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 1 ⟨2, by decide⟩) p5 cl5 (by rw [fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 2 1)
  obtain ⟨_, s7, r7, p7, cl7, c7, pc7, f02, fr7⟩ := k11_run_phase1 hrv hof w 2 0 (by rw [pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 ⟨0, by decide⟩) p6 cl6 (by rw [fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 0 2)
  obtain ⟨_, s8, r8, p8, cl8, c8, pc8, f12, fr8⟩ := k11_run_phase1 hrv hof w 2 1 (by rw [pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 ⟨1, by decide⟩) p7 cl7 (by rw [fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 1 2)
  obtain ⟨_, s9, r9, p9, cl9, c9, pc9, f22, fr9⟩ := k11_run_phase1 hrv hof w 2 2 (by rw [pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_of_ne (by decide)]; exact hA0 2 ⟨2, by decide⟩) p8 cl8 (by rw [fr8 _ (flagAddr_ne_of_ne (by decide)), fr7 _ (flagAddr_ne_of_ne (by decide)), fr6 _ (flagAddr_ne_of_ne (by decide)), fr5 _ (flagAddr_ne_of_ne (by decide)), fr4 _ (flagAddr_ne_of_ne (by decide)), fr3 _ (flagAddr_ne_of_ne (by decide)), fr2 _ (flagAddr_ne_of_ne (by decide)), fr1 _ (flagAddr_ne_of_ne (by decide))]; exact hz0 2 2)
  have hv0 : (0 : Fin 3).val = 0 := rfl
  have hv1 : (1 : Fin 3).val = 1 := rfl
  have hv2 : (2 : Fin 3).val = 2 := rfl
  simp only [hv0, hv1, hv2] at f00 f10 f20 f01 f11 f21 f02 f12 f22 fr1 fr2 fr3 fr4 fr5 fr6 fr7 fr8 fr9 pc1 pc2 pc3 pc4 pc5 pc6 pc7 pc8 pc9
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
  -- Phase 2: all 9 active actors wait 1 and reset local slot to `rv` (stopping at `pc4`).
  obtain ⟨_, t1, q1, qp1, qcl1, qc1, qpc1, g00, gfr1⟩ := k11_run_phase2 hrv hof w 0 0 (by simp only [hv0]; rw [pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_of_ne (by decide), pc1, Function.update_self]) p9 cl9 h1_00
  obtain ⟨_, t2, q2, qp2, qcl2, qc2, qpc2, _, gfr2⟩ := k11_run_phase2 hrv hof w 0 1 (by simp only [hv0, hv1]; rw [qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_of_ne (by decide), pc2, Function.update_self]) qp1 qcl1 (by rw [gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_01)
  obtain ⟨_, t3, q3, qp3, qcl3, qc3, qpc3, _, gfr3⟩ := k11_run_phase2 hrv hof w 0 2 (by simp only [hv0, hv2]; rw [qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_of_ne (by decide), pc3, Function.update_self]) qp2 qcl2 (by rw [gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_02)
  obtain ⟨_, t4, q4, qp4, qcl4, qc4, qpc4, _, gfr4⟩ := k11_run_phase2 hrv hof w 1 0 (by simp only [hv0, hv1]; rw [qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_of_ne (by decide), pc4, Function.update_self]) qp3 qcl3 (by rw [gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_10)
  obtain ⟨_, t5, q5, qp5, qcl5, qc5, qpc5, _, gfr5⟩ := k11_run_phase2 hrv hof w 1 1 (by simp only [hv1]; rw [qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_of_ne (by decide), pc5, Function.update_self]) qp4 qcl4 (by rw [gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_11)
  obtain ⟨_, t6, q6, qp6, qcl6, qc6, qpc6, _, gfr6⟩ := k11_run_phase2 hrv hof w 1 2 (by simp only [hv1, hv2]; rw [qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_of_ne (by decide), pc6, Function.update_self]) qp5 qcl5 (by rw [gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_12)
  obtain ⟨_, t7, q7, qp7, qcl7, qc7, qpc7, _, gfr7⟩ := k11_run_phase2 hrv hof w 2 0 (by simp only [hv0, hv2]; rw [qpc6, Function.update_of_ne (by decide), qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_of_ne (by decide), pc7, Function.update_self]) qp6 qcl6 (by rw [gfr6 _ (flagAddr_ne_of_ne (by decide)), gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_20)
  obtain ⟨_, t8, q8, qp8, qcl8, qc8, qpc8, _, gfr8⟩ := k11_run_phase2 hrv hof w 2 1 (by simp only [hv1, hv2]; rw [qpc7, Function.update_of_ne (by decide), qpc6, Function.update_of_ne (by decide), qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_of_ne (by decide), pc8, Function.update_self]) qp7 qcl7 (by rw [gfr7 _ (flagAddr_ne_of_ne (by decide)), gfr6 _ (flagAddr_ne_of_ne (by decide)), gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_21)
  obtain ⟨_, t9, q9, qp9, _, qc9, qpc9, _, gfr9⟩ := k11_run_phase2 hrv hof w 2 2 (by simp only [hv2]; rw [qpc8, Function.update_of_ne (by decide), qpc7, Function.update_of_ne (by decide), qpc6, Function.update_of_ne (by decide), qpc5, Function.update_of_ne (by decide), qpc4, Function.update_of_ne (by decide), qpc3, Function.update_of_ne (by decide), qpc2, Function.update_of_ne (by decide), qpc1, Function.update_of_ne (by decide), pc9, Function.update_self]) qp8 qcl8 (by rw [gfr8 _ (flagAddr_ne_of_ne (by decide)), gfr7 _ (flagAddr_ne_of_ne (by decide)), gfr6 _ (flagAddr_ne_of_ne (by decide)), gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)), gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), gfr1 _ (flagAddr_ne_of_ne (by decide))]; exact h1_22)
  simp only [hv0, hv1, hv2] at g00 gfr1 gfr2 gfr3 gfr4 gfr5 gfr6 gfr7 gfr8 gfr9 qpc1 qpc2 qpc3 qpc4 qpc5 qpc6 qpc7 qpc8 qpc9
  have hrun12 := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6
    (run_trans r7 (run_trans r8 (run_trans r9 (run_trans q1 (run_trans q2 (run_trans q3
      (run_trans q4 (run_trans q5 (run_trans q6 (run_trans q7 (run_trans q8 q9))))))))))))))))
  have h00_t9 : t9.mem.cell (flagAddr 0 0) = .of .nat rv := by
    rw [gfr9 _ (flagAddr_ne_of_ne (by decide)), gfr8 _ (flagAddr_ne_of_ne (by decide)),
        gfr7 _ (flagAddr_ne_of_ne (by decide)), gfr6 _ (flagAddr_ne_of_ne (by decide)),
        gfr5 _ (flagAddr_ne_of_ne (by decide)), gfr4 _ (flagAddr_ne_of_ne (by decide)),
        gfr3 _ (flagAddr_ne_of_ne (by decide)), gfr2 _ (flagAddr_ne_of_ne (by decide)), g00]
  have hcnt_t9 : ∀ r' : Fin 3, Counter.value (k11BaseLaunchOf p w).initialCount t9.trace (k11Phase r'.val) = 0 := by
    intro r'
    rw [qc9, qc8, qc7, qc6, qc5, qc4, qc3, qc2, qc1, c9, c8, c7, c6, c5, c4, c3, c2, c1, hcnt0]
  have hpc_t9 : ∀ (r' : Fin 3) (tx : Nat), tx < 128 →
      t9.pc (k11Actor r'.val tx) = some (.ready (.ok (k11PC "sys" "acquire" "release" rv r'.val tx
        (if tx < 3 then ⟨4, by decide⟩ else ⟨0, by decide⟩)))) := by
    intro r' tx htx
    rw [qpc9, qpc8, qpc7, qpc6, qpc5, qpc4, qpc3, qpc2, qpc1, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    by_cases htx3 : tx < 3
    · rw [if_pos htx3]
      fin_cases r' <;> interval_cases tx <;> simp [Function.update, k11Actor]
    · rw [if_neg htx3]
      have hne : ∀ r0 t0, t0 < 3 → k11Actor r'.val tx ≠ k11Actor r0 t0 :=
        fun r0 t0 ht0 => k11Actor_ne (Or.inr (by omega))
      simp only [
        Function.update_of_ne (hne 2 2 (by decide)), Function.update_of_ne (hne 2 1 (by decide)),
        Function.update_of_ne (hne 2 0 (by decide)), Function.update_of_ne (hne 1 2 (by decide)),
        Function.update_of_ne (hne 1 1 (by decide)), Function.update_of_ne (hne 1 0 (by decide)),
        Function.update_of_ne (hne 0 2 (by decide)), Function.update_of_ne (hne 0 1 (by decide)),
        Function.update_of_ne (hne 0 0 (by decide))]
      exact hA0 r' ⟨tx, htx⟩
  have hpc_t9_out : ∀ a, (∀ (r' : Fin 3) (tx : Fin 128), a ≠ k11Actor r'.val tx.val) → t9.pc a = none := by
    intro a ha
    have ha' : ∀ (r' t' : Nat), r' < 3 → t' < 128 → a ≠ k11Actor r' t' :=
      fun r' t' hr' ht' => ha ⟨r', hr'⟩ ⟨t', ht'⟩
    rw [qpc9, qpc8, qpc7, qpc6, qpc5, qpc4, qpc3, qpc2, qpc1, pc9, pc8, pc7, pc6, pc5, pc4, pc3, pc2, pc1]
    simp only [
      Function.update_of_ne (ha' 2 2 (by decide) (by decide)), Function.update_of_ne (ha' 2 1 (by decide) (by decide)),
      Function.update_of_ne (ha' 2 0 (by decide) (by decide)), Function.update_of_ne (ha' 1 2 (by decide) (by decide)),
      Function.update_of_ne (ha' 1 1 (by decide) (by decide)), Function.update_of_ne (ha' 1 0 (by decide) (by decide)),
      Function.update_of_ne (ha' 0 2 (by decide) (by decide)), Function.update_of_ne (ha' 0 1 (by decide) (by decide)),
      Function.update_of_ne (ha' 0 0 (by decide) (by decide))]
    simp only [s0, Launch.initial, k11_start_none_of hof w ha, Option.map_none]
  -- Phase 3: all 384 threads arrive at `T.sync_threads()` (rank 0, then rank 1, then rank 2).
  obtain ⟨_, u1, ra1, hm_u1, hp_u1, hc_u1, ho_u1, hpc_u1, hr_u1⟩ :=
    k11_run_sync_arrive_range hrv hof w 0 128 (Nat.le_refl _) qp9 (hpc_t9 0)
  obtain ⟨_, u2, ra2, hm_u2, hp_u2, hc_u2, ho_u2, hpc_u2, hr_u2⟩ :=
    k11_run_sync_arrive_range hrv hof w 1 128 (Nat.le_refl _) hp_u1
      (fun tx htx => by rw [hr_u1 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]; exact hpc_t9 1 tx htx)
  obtain ⟨_, u3, ra3, hm_u3, hp_u3, hc_u3, ho_u3, hpc_u3, hr_u3⟩ :=
    k11_run_sync_arrive_range hrv hof w 2 128 (Nat.le_refl _) hp_u2
      (fun tx htx => by
        rw [hr_u2 _ (fun _ _ => k11Actor_ne (Or.inl (by decide))),
            hr_u1 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]
        exact hpc_t9 2 tx htx)
  have hcnt_u3_0 : Counter.value (k11BaseLaunchOf p w).initialCount u3.trace (k11Phase (0 : Fin 3).val) = 128 := by
    rw [ho_u3 0 (by decide), ho_u2 0 (by decide), hc_u1, hcnt_t9 0]
  have hcnt_u3_1 : Counter.value (k11BaseLaunchOf p w).initialCount u3.trace (k11Phase (1 : Fin 3).val) = 128 := by
    rw [ho_u3 1 (by decide), hc_u2, ho_u1 1 (by decide), hcnt_t9 1]
  have hcnt_u3_2 : Counter.value (k11BaseLaunchOf p w).initialCount u3.trace (k11Phase (2 : Fin 3).val) = 128 := by
    rw [hc_u3, ho_u2 2 (by decide), ho_u1 2 (by decide), hcnt_t9 2]
  -- Phase 4: all 384 threads pass `T.sync_threads()` return wait and finish!
  obtain ⟨_, v1, re1, hm_v1, hp_v1, hc_v1, hpc_v1, hr_v1⟩ :=
    k11_run_sync_exit_range hrv hof w 0 128 (Nat.le_refl _) hp_u3 hcnt_u3_0
      (fun tx htx => by
        rw [hr_u3 _ (fun _ _ => k11Actor_ne (Or.inl (by decide))),
            hr_u2 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]
        exact hpc_u1 tx htx)
  obtain ⟨_, v2, re2, hm_v2, hp_v2, hc_v2, hpc_v2, hr_v2⟩ :=
    k11_run_sync_exit_range hrv hof w 1 128 (Nat.le_refl _) hp_v1
      (by rw [hc_v1 1, hcnt_u3_1])
      (fun tx htx => by
        rw [hr_v1 _ (fun _ _ => k11Actor_ne (Or.inl (by decide))),
            hr_u3 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]
        exact hpc_u2 tx htx)
  obtain ⟨_, v3, re3, hm_v3, hp_v3, _, hpc_v3, hr_v3⟩ :=
    k11_run_sync_exit_range hrv hof w 2 128 (Nat.le_refl _) hp_v2
      (by rw [hc_v2 2, hc_v1 2, hcnt_u3_2])
      (fun tx htx => by
        rw [hr_v2 _ (fun _ _ => k11Actor_ne (Or.inl (by decide))),
            hr_v1 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]
        exact hpc_u3 tx htx)
  have hrunAll := run_trans hrun12 (run_trans ra1 (run_trans ra2 (run_trans ra3 (run_trans re1 (run_trans re2 re3)))))
  refine ⟨_, v3, hrunAll, ⟨?_, by rw [hp_v3]; intro o ho; cases ho⟩, ?_⟩
  · intro a
    by_cases hIn : ∃ (r' : Fin 3) (tx : Fin 128), a = k11Actor r'.val tx.val
    · obtain ⟨r', tx, rfl⟩ := hIn
      fin_cases r'
      · rw [hr_v3 _ (fun _ _ => k11Actor_ne (Or.inl (by decide))),
            hr_v2 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]
        exact hpc_v1 tx.val tx.isLt
      · rw [hr_v3 _ (fun _ _ => k11Actor_ne (Or.inl (by decide)))]
        exact hpc_v2 tx.val tx.isLt
      · exact hpc_v3 tx.val tx.isLt
    · push Not at hIn
      rw [hr_v3 a (fun tx htx => hIn 2 ⟨tx, htx⟩),
          hr_v2 a (fun tx htx => hIn 1 ⟨tx, htx⟩),
          hr_v1 a (fun tx htx => hIn 0 ⟨tx, htx⟩),
          hr_u3 a (fun tx htx => hIn 2 ⟨tx, htx⟩),
          hr_u2 a (fun tx htx => hIn 1 ⟨tx, htx⟩),
          hr_u1 a (fun tx htx => hIn 0 ⟨tx, htx⟩)]
      exact hpc_t9_out a hIn
  · rw [hm_v3, hm_v2, hm_v1, hm_u3, hm_u2, hm_u1]; exact h00_t9

/-- **Main K11 S4 Correctness Theorem:** The shared-frontend intra-node K11 barrier launch
(`k11Launch w`, lowered directly from `References.K11AtomicCasBarrier.program` via
`Scale.Nested.threadLaunchAt` + `ReachWrap.wrapLaunch`) satisfies `ImplementsAll` against
`K11FlagsZero` and `Completes` for every `CellWrites` and every zero-flag initial state. -/
theorem k11_implementsAll_completes (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ImplementsAll (k11Launch w) init (fun f => K11FlagsZero f.mem) ∧
    Completes (k11Launch w) init := by
  have hsound := k11_soundLaunch w
  have hdrf := k11Base_drf w init
  obtain ⟨cs, f, run, done, _⟩ :=
    k11Base_complete_with_reset (by omega) k11Args_ofProgram k11Spec_bodyProps w init hfresh
  exact ⟨wrap_implementsAll_mem hsound hdrf
           (fun _ _ r => k11Base_no_fault w init hfresh r)
           (fun _ _ r d => k11Base_post w init hfresh r d),
         wrap_completes ⟨cs, f, run, done, hdrf cs f run⟩⟩

/-! ## 6. Concrete Zero-Binder Non-Vacuity Witness -/

def k11WitnessInit : DistState where
  numRanks := 3
  context := (k11EmptyState 3).context
  cell _ := .of .nat 0

theorem k11_witness_fresh : K11FreshFlags k11WitnessInit :=
  fun _ _ => rfl

/-- Concrete 3-rank 384-thread zero-binder witness: `k11Launch` completes race-free, restores all 9
flags to 0, exhibits cross-rank arrival→acquire→reset happens-before between rank 0 and rank 1, and
exhibits full CTA-join happens-before to an inactive thread (`tx = 64`) on rank 1. -/
theorem k11_concrete_witness :
    ∃ cs f, Run (k11Launch k11StdCells) ((k11Launch k11StdCells).initial k11WitnessInit) cs f ∧
      Complete f ∧ ¬ DataRace (k11Launch k11StdCells) f.history ∧ K11FlagsZero f.mem ∧
      (∃ iRel iAcq iRst,
        HB (k11Launch k11StdCells) f.history (flagAddr 1 0) iRel iAcq ∧
        HB (k11Launch k11StdCells) f.history (flagAddr 1 0) iAcq iRst) ∧
      (∃ iRel iArr iExit,
        HB (k11Launch k11StdCells) f.history (flagAddr 1 0) iRel iExit ∧
        HB (k11Launch k11StdCells) f.history (flagAddr 1 0) iArr iExit) := by
  obtain ⟨⟨_, hpost⟩, cs, f, run, done, hnr⟩ :=
    k11_implementsAll_completes k11StdCells k11WitnessInit k11_witness_fresh
  obtain ⟨iRel, iAcq, iRst, _, _, _, h1, h2⟩ :=
    k11_hb_arrival_before_acquire k11StdCells k11WitnessInit k11_witness_fresh run done 0 1 (flagAddr 1 0)
  obtain ⟨iRel', iArr, iExit, _, _, _, h3, h4⟩ :=
    k11_hb_cta_join k11StdCells k11WitnessInit k11_witness_fresh run done 0 1 ⟨64, by decide⟩ (flagAddr 1 0)
  exact ⟨cs, f, run, done, hnr, hpost cs f run done, ⟨iRel, iAcq, iRst, h1, h2⟩, ⟨iRel', iArr, iExit, h3, h4⟩⟩

/-! ## 7. Single-Change AST Negative Controls Directly on `K11AtomicCasBarrier.program` -/

private def k11MutateKwArgs (key : Name) (oldVal newVal : String) : List Argument → List Argument
  | [] => []
  | .keyword k (.string s) :: rest =>
    (if k == key && s == oldVal then .keyword k (.string newVal) else .keyword k (.string s)) ::
      k11MutateKwArgs key oldVal newVal rest
  | a :: rest => a :: k11MutateKwArgs key oldVal newVal rest

mutual
private def k11MutateKwStmt (key : Name) (oldVal newVal : String) : Statement → Statement
  | .invoke n args => .invoke n (k11MutateKwArgs key oldVal newVal args)
  | .branch c yes no => .branch c (k11MutateKwStmts key oldVal newVal yes) (k11MutateKwStmts key oldVal newVal no)
  | .loop bs it args body => .loop bs it args (k11MutateKwStmts key oldVal newVal body)
  | .kernel args bs body => .kernel args bs (k11MutateKwStmts key oldVal newVal body)
  | .role c body => .role c (k11MutateKwStmts key oldVal newVal body)
  | .whileLoop c body => .whileLoop c (k11MutateKwStmts key oldVal newVal body)
  | s => s

private def k11MutateKwStmts (key : Name) (oldVal newVal : String) : List Statement → List Statement
  | [] => []
  | s :: ss => k11MutateKwStmt key oldVal newVal s :: k11MutateKwStmts key oldVal newVal ss
end

private def k11MutateKwString (key : Name) (oldVal newVal : String) (p : Program) : Program :=
  match p.definition with
  | .factory n ps pf ret =>
    let pf' := { pf with body := k11MutateKwStmts key oldVal newVal pf.body }
    { p with definition := .factory n ps pf' ret }
  | .direct fn =>
    let fn' := { fn with body := k11MutateKwStmts key oldVal newVal fn.body }
    { p with definition := .direct fn' }

/-- Mutated K11 AST with `scope="sys"` downgraded to `scope="gpu"`. -/
def k11SpecGpu : Program := k11MutateKwString `scope "sys" "gpu" k11Spec

/-- Mutated K11 AST with `semantics="acquire"` downgraded to `semantics="volatile"`. -/
def k11SpecVolatile : Program := k11MutateKwString `semantics "acquire" "volatile" k11Spec

/-- Unmodified K11 AST specialized with nonzero `RESET_VALUE = 2`. -/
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

private theorem k11Args_ofProgram_gpu (r : Fin 3) (tx : Fin 128) :
    k11ArgsOf k11SpecGpu r.val tx.val = some (k11Args r.val tx.val) :=
  k11Args_ofProgram_of rfl k11SpecGpu_valid.1 (fun r => by fin_cases r <;> rfl) r tx

private theorem k11Args_ofProgram_volatile (r : Fin 3) (tx : Fin 128) :
    k11ArgsOf k11SpecVolatile r.val tx.val = some (k11Args r.val tx.val) :=
  k11Args_ofProgram_of rfl k11SpecVolatile_valid.1 (fun r => by fin_cases r <;> rfl) r tx

private theorem k11Args_ofProgram_reset2 (r : Fin 3) (tx : Fin 128) :
    k11ArgsOf k11SpecReset2 r.val tx.val = some (k11Args r.val tx.val) :=
  k11Args_ofProgram_of rfl k11SpecReset2_valid.2.1 (fun r => by fin_cases r <;> rfl) r tx

private theorem k11SpecGpu_bodyProps :
    K11BodyProps k11SpecGpu "gpu" "acquire" "release" 0 :=
  ⟨rfl, by decide +kernel, rfl, rfl, rfl, rfl, rfl, by decide +kernel⟩

private theorem k11SpecVolatile_bodyProps :
    K11BodyProps k11SpecVolatile "sys" "volatile" "release" 0 :=
  ⟨rfl, by decide +kernel, rfl, rfl, rfl, rfl, rfl, by decide +kernel⟩

private theorem k11SpecReset2_bodyProps :
    K11BodyProps k11SpecReset2 "sys" "acquire" "release" 2 :=
  ⟨rfl, by decide +kernel, rfl, rfl, rfl, rfl, rfl, by decide +kernel⟩

private def k11GpuMode : K11ModeSpec where
  sc := "gpu"
  smW := "acquire"
  smS := "release"
  rv := 0
  hrv := by omega
  wm := .atomic .gpu .acquire
  sm := .atomic .gpu .release
  hwm := rfl
  hsm := fun _ _ => rfl

private def k11VolatileMode : K11ModeSpec where
  sc := "sys"
  smW := "volatile"
  smS := "release"
  rv := 0
  hrv := by omega
  wm := .plain
  sm := .atomic .sys .release
  hwm := rfl
  hsm := fun _ _ => rfl

private theorem hb_preserves_of_no_cross {P : Type} {l : Launch P} {h : History} {p : Addr}
    (Q : Nat → Prop)
    (hnoDel : ∀ (i : Nat) (x : Occurrence), h[i]? = some x → ∀ a t s, x ≠ .delivered a t s)
    (hnoBar : ∀ (i : Nat) (x : Occurrence), h[i]? = some x → ∀ a b, x.event? = some (a, .bump b) → ¬ b.counter.IsBarrier)
    (hnoBump : ∀ (i : Nat) (x : Occurrence), h[i]? = some x → ∀ a e b, x.event? = some (a, e) → e.bump? = some b → False)
    (hpo : ∀ (i j : Nat) (x y : Occurrence), i < j → h[i]? = some x → h[j]? = some y →
      (∃ a, x.program? = some a ∧ y.program? = some a) → Q i → Q j)
    (hsyn : ∀ (i j : Nat) (x y : Occurrence) a b c m, i < j → h[i]? = some x → h[j]? = some y →
      x.event? = some a → y.event? = some b → a.2.releaseOf? = some (c, m) →
      SyncEdge l.reach p a b → Q i → Q j)
    {i j : Nat} (hhb : HB l h p i j) (hi : Q i) : Q j := by
  induction hhb with
  | single d =>
    obtain ⟨x, y, hx, hy, hlt, hd⟩ := d
    rcases hd with h1 | h2 | h3 | h4 | h5 | h6 | h7
    · exact hpo _ _ x y hlt hx hy h1 hi
    · obtain ⟨c, a, _, m, _, _, _, hbar, _, _, _, _, _, _, _, hi', _, _, _, _⟩ := h2
      obtain ⟨x', hx', ex'⟩ := Option.bind_eq_some_iff.mp hi'
      exact absurd hbar (hnoBar _ x' hx' a _ ex')
    · obtain ⟨a, t, _, rfl⟩ := h3
      exact absurd rfl (hnoDel _ _ hy a t _)
    · obtain ⟨a, b, c, m, ea, eb, hrel, _, hse⟩ := h4
      exact hsyn _ _ x y a b c m hlt hx hy ea eb hrel hse hi
    · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hi', hb, _⟩ := h5
      obtain ⟨x', hx', ex'⟩ := Option.bind_eq_some_iff.mp hi'
      exact False.elim (hnoBump _ x' hx' a ev _ ex' hb)
    · obtain ⟨a, t, s, _, _, _, hi', _⟩ := h6
      exact absurd rfl (hnoDel _ _ hi' a t s)
    · obtain ⟨a, t, s, _, _, _, _, _, hi', _⟩ := h7
      exact absurd rfl (hnoDel _ _ hi' a t s)
  | tail _ d ih =>
    obtain ⟨x, y, hx, hy, hlt, hd⟩ := d
    have hq := ih
    rcases hd with h1 | h2 | h3 | h4 | h5 | h6 | h7
    · exact hpo _ _ x y hlt hx hy h1 hq
    · obtain ⟨c, a, _, m, _, _, _, hbar, _, _, _, _, _, _, _, hi', _, _, _, _⟩ := h2
      obtain ⟨x', hx', ex'⟩ := Option.bind_eq_some_iff.mp hi'
      exact absurd hbar (hnoBar _ x' hx' a _ ex')
    · obtain ⟨a, t, _, rfl⟩ := h3
      exact absurd rfl (hnoDel _ _ hy a t _)
    · obtain ⟨a, b, c, m, ea, eb, hrel, _, hse⟩ := h4
      exact hsyn _ _ x y a b c m hlt hx hy ea eb hrel hse hq
    · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hi', hb, _⟩ := h5
      obtain ⟨x', hx', ex'⟩ := Option.bind_eq_some_iff.mp hi'
      exact False.elim (hnoBump _ x' hx' a ev _ ex' hb)
    · obtain ⟨a, t, s, _, _, _, hi', _⟩ := h6
      exact absurd rfl (hnoDel _ _ hi' a t s)
    · obtain ⟨a, t, s, _, _, _, _, _, hi', _⟩ := h7
      exact absurd rfl (hnoDel _ _ hi' a t s)

/-- Shared helper for K11 negative race controls directly on `k11LaunchOf`:
actor `(0, 1)` waits 0 and writes 1 to `flagAddr 1 0`, then actor `(1, 0)` waits 0, writes 1 to
`flagAddr 0 1`, and waits 1 on `flagAddr 1 0`. Whenever `(M.sm, Ordering.cuda.mode M.wm)` fails
`Mode.AtomicFor` and `Mode.Pairs` across ranks 0 and 1, the store on `flagAddr 1 0` by rank 0 races
with the wait on `flagAddr 1 0` by rank 1. -/
private theorem k11_neg_flag_race {p : Program} {M : K11ModeSpec}
    (hof : ∀ (r : Fin 3) (tx : Fin 128), k11ArgsOf p r.val tx.val = some (k11Args r.val tx.val))
    (hbp : K11BodyProps p M.sc M.smW M.smS M.rv)
    (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init)
    (hnatom : ¬ Mode.AtomicFor (k11Actor 0 1) (k11Actor 1 0) M.sm (Ordering.cuda.mode M.wm))
    (hnpairs : ¬ Mode.Pairs .global (flagAddr 1 0) (k11Actor 0 1) (k11Actor 1 0) M.sm (Ordering.cuda.mode M.wm)) :
    ¬ DRF (k11LaunchOf p w) init := by
  intro hdrf
  let wm := Ordering.cuda.mode M.wm
  let sm := M.sm
  let a0 := k11Actor 0 1
  let a1 := k11Actor 1 0
  let s0 := (k11BaseLaunchOf p w).initial init
  have hnoPF : ∀ m x, m.pending = [] → ¬ PendingFence m x := by
    intro m x hnil hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
  have hcl0 : ∀ x ∈ s0.trace, ∀ tr, x.2 ≠ .initiate tr := by simp [s0, Launch.initial, Machine.trace]
  have hpc0 : s0.pc a0 = some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 0 1 ⟨0, by decide⟩))) := by
    have hst0 := k11_start_of hof hbp w 0 ⟨1, by decide⟩
    exact congrArg (Option.map VeriTile.Dist.Cursor.ready) hst0
  have hr1 := k11_exec_emit (M := M) hof w 0 ⟨1, by decide⟩ ⟨0, by decide⟩ (Or.inl (by decide))
    (e := .wait (.word (flagAddr 1 0)) .eq 0 wm)
    (by simp only [k11ExpectedNext]; rfl) hpc0
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl0 _)
    (hnoPF _ _ rfl) (fun _ h => by cases h)
    (.wait _ _ _ _ _ 0 (by show (init.cell (flagAddr 1 0)).readAs .nat = some 0; rw [show init.cell (flagAddr 1 0) = .of .nat 0 from hfresh 1 0]; rfl) rfl)
  set s1 : Config (Except String Scale.Cursor) := {
    mem := init
    history := [.segment a0 ∅ ∅, .issued a0 ⟨a0, .wait (.word (flagAddr 1 0)) .eq 0 wm, .noValue⟩]
    pending := []
    pc := Function.update s0.pc a0 (some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 0 1 ⟨1, by decide⟩))))
  }
  have hcl1 : ∀ x ∈ s1.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr heq; simp [s1, Machine.trace, Occurrence.event?] at hx; subst hx; cases heq
  have hr2 := k11_exec_emit (M := M) hof w 0 ⟨1, by decide⟩ ⟨1, by decide⟩ (Or.inl (by decide))
    (by simp only [k11ExpectedNext]; rfl) (s := s1) (by simp [s1, a0])
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl1 _)
    (hnoPF _ _ rfl) (fun _ h => by cases h) (.store _ _ _ _)
  set s2 : Config (Except String Scale.Cursor) := {
    mem := w.put init (flagAddr 1 0) (.of .nat 1)
    history := s1.history ++ [.segment a0 ∅ ∅, .issued a0 ⟨a0, .access .store (flagAddr 1 0) sm, .store (.of .nat 1)⟩]
    pending := []
    pc := Function.update s1.pc a0 (some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 0 1 ⟨2, by decide⟩))))
  }
  have hcl2 : ∀ x ∈ s2.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr heq; simp [s2, s1, Machine.trace, Occurrence.event?] at hx
    rcases hx with rfl | rfl <;> cases heq
  have hne10 : a1 ≠ a0 := k11Actor_ne (Or.inl (by decide))
  have hpc1 : s2.pc a1 = some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 1 0 ⟨0, by decide⟩))) := by
    have hst1 := k11_start_of hof hbp w 1 ⟨0, by decide⟩
    simp only [s2, s1, Function.update_of_ne hne10]
    exact congrArg (Option.map VeriTile.Dist.Cursor.ready) hst1
  have hf01 : s2.mem.cell (flagAddr 0 1) = .of .nat 0 := by
    change (w.put init (flagAddr 1 0) (.of .nat 1)).cell (flagAddr 0 1) = .of .nat 0
    rw [w.read_other _ _ _ _ (flagAddr_ne_of_ne (by decide))]; exact hfresh 0 1
  have hr3 := k11_exec_emit (M := M) hof w 1 ⟨0, by decide⟩ ⟨0, by decide⟩ (Or.inl (by decide))
    (e := .wait (.word (flagAddr 0 1)) .eq 0 wm)
    (by simp only [k11ExpectedNext]; rfl) hpc1
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl2 _)
    (hnoPF _ _ rfl) (fun _ h => by cases h)
    (.wait _ _ _ _ _ 0 (by show (s2.mem.cell (flagAddr 0 1)).readAs .nat = some 0; rw [hf01]; rfl) rfl)
  set s3 : Config (Except String Scale.Cursor) := {
    mem := s2.mem
    history := s2.history ++ [.segment a1 ∅ ∅, .issued a1 ⟨a1, .wait (.word (flagAddr 0 1)) .eq 0 wm, .noValue⟩]
    pending := []
    pc := Function.update s2.pc a1 (some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 1 0 ⟨1, by decide⟩))))
  }
  have hcl3 : ∀ x ∈ s3.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr heq; simp [s3, s2, s1, Machine.trace, Occurrence.event?] at hx
    rcases hx with rfl | rfl | rfl <;> cases heq
  have hr4 := k11_exec_emit (M := M) hof w 1 ⟨0, by decide⟩ ⟨1, by decide⟩ (Or.inl (by decide))
    (by simp only [k11ExpectedNext]; rfl) (s := s3) (by simp [s3, a1])
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl3 _)
    (hnoPF _ _ rfl) (fun _ h => by cases h) (.store _ _ _ _)
  set s4 : Config (Except String Scale.Cursor) := {
    mem := w.put s2.mem (flagAddr 0 1) (.of .nat 1)
    history := s3.history ++ [.segment a1 ∅ ∅, .issued a1 ⟨a1, .access .store (flagAddr 0 1) sm, .store (.of .nat 1)⟩]
    pending := []
    pc := Function.update s3.pc a1 (some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 1 0 ⟨2, by decide⟩))))
  }
  have hcl4 : ∀ x ∈ s4.trace, ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr heq; simp [s4, s3, s2, s1, Machine.trace, Occurrence.event?] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> cases heq
  have hf10 : s4.mem.cell (flagAddr 1 0) = .of .nat 1 := by
    change (w.put (w.put init (flagAddr 1 0) (.of .nat 1)) (flagAddr 0 1) (.of .nat 1)).cell (flagAddr 1 0) = .of .nat 1
    rw [w.read_other _ _ _ _ (flagAddr_ne_of_ne (by decide)), w.read_same]
  have hr5 := k11_exec_emit (M := M) hof w 1 ⟨0, by decide⟩ ⟨2, by decide⟩ (Or.inl (by decide))
    (e := .wait (.word (flagAddr 1 0)) .eq 1 wm)
    (by simp only [k11ExpectedNext]; rfl) (s := s4) (by simp [s4, a1])
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_acc_flag _ _ _)
    (fun _ _ _ ha => by simp [Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact k11_not_inFlight_of_no_init hcl4 _)
    (hnoPF _ _ rfl) (fun _ h => by cases h)
    (.wait _ _ _ _ _ 1 (by show (s4.mem.cell (flagAddr 1 0)).readAs .nat = some 1; rw [hf10]; rfl) rfl)
  set s5 : Config (Except String Scale.Cursor) := {
    mem := s4.mem
    history := s4.history ++ [.segment a1 ∅ ∅, .issued a1 ⟨a1, .wait (.word (flagAddr 1 0)) .eq 1 wm, .noValue⟩]
    pending := []
    pc := Function.update s4.pc a1 (some (.ready (.ok (k11PC M.sc M.smW M.smS M.rv 1 0 ⟨3, by decide⟩))))
  }
  have hrunBase : Run (k11BaseLaunchOf p w) ((k11BaseLaunchOf p w).initial init) _ s5 :=
    run_trans (run_trans (run_trans (run_trans hr1 hr2) hr3) hr4) hr5
  obtain ⟨fw, runW, hRW⟩ := wrap_run_rev_initial (k11BaseLaunchOf p w) hrunBase
  have hhist : fw.history =
      [.segment a0 ∅ ∅, .issued a0 ⟨a0, .wait (.word (flagAddr 1 0)) .eq 0 wm, .noValue⟩,
       .segment a0 ∅ ∅, .issued a0 ⟨a0, .access .store (flagAddr 1 0) sm, .store (.of .nat 1)⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .wait (.word (flagAddr 0 1)) .eq 0 wm, .noValue⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .access .store (flagAddr 0 1) sm, .store (.of .nat 1)⟩,
       .segment a1 ∅ ∅, .issued a1 ⟨a1, .wait (.word (flagAddr 1 0)) .eq 1 wm, .noValue⟩] := by
    rw [show fw.history = s5.history from congrArg Machine.history hRW.1]
    simp [s5, s4, s3, s2, s1]
  apply hdrf _ _ runW
  refine ⟨3, 9,
    .issued a0 ⟨a0, .access .store (flagAddr 1 0) sm, .store (.of .nat 1)⟩,
    .issued a1 ⟨a1, .wait (.word (flagAddr 1 0)) .eq 1 wm, .noValue⟩,
    flagAddr 1 0, .store, .load, sm, wm, by decide,
    by rw [hhist]; rfl, by rw [hhist]; rfl,
    by simp [Occurrence.access, Event.accesses], by simp [Occurrence.access, Event.accesses],
    Or.inl rfl, hnatom, ?_⟩
  intro hhb
  have hstay := hb_preserves_of_no_cross (fun i => i ≤ 3)
    (fun i x hx a t s heq => by
      rw [hhist] at hx; subst heq
      have hmem := List.mem_of_getElem? hx; simp at hmem)
    (fun i x hx a b hex => by
      rw [hhist] at hx
      have hmem := List.mem_of_getElem? hx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?] at hex)
    (fun i x hx a e b hex hb => by
      rw [hhist] at hx
      have hmem := List.mem_of_getElem? hx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at hex;
         try (rcases hex with ⟨_, rfl⟩; simp [Event.bump?] at hb)))
    (fun i j x y _ hx hy hprog hi => by
      rw [hhist] at hx hy
      have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
      rcases hi' with rfl | rfl | rfl | rfl <;> (
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx; subst hx
        match j with
        | 0 | 1 | 2 | 3 => omega
        | 4 | 5 | 6 | 7 | 8 | 9 =>
          simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hy; subst hy
          obtain ⟨act, h1, h2⟩ := hprog
          simp only [Occurrence.program?, Option.some.injEq] at h1 h2
          exact absurd (h2.trans h1.symm) hne10
        | n + 10 => simp at hy))
    (fun i j x y a b c m _ hx hy ea eb hrel hse hi => by
      rw [hhist] at hx hy
      have hi' : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
      rcases hi' with rfl | rfl | rfl | rfl
      · simp at hx; subst hx; simp [Occurrence.event?] at ea
      · simp at hx; subst hx; simp [Occurrence.event?] at ea; subst ea; simp [Event.releaseOf?] at hrel
      · simp at hx; subst hx; simp [Occurrence.event?] at ea
      · simp at hx; subst hx; simp [Occurrence.event?] at ea; subst ea
        simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hrel
        rcases hrel with ⟨rfl, rfl⟩
        match j with
        | 0 | 1 | 2 | 3 => omega
        | 4 | 6 | 8 => simp at hy; subst hy; simp [Occurrence.event?] at eb
        | 5 =>
          simp at hy; subst hy; simp [Occurrence.event?] at eb; subst eb
          obtain ⟨c', m1, m2, hr1, ha2, _⟩ := hse
          simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr1
          simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at ha2
          have hcEq : Counter.word (flagAddr 1 0) = Counter.word (flagAddr 0 1) := hr1.1.trans ha2.1.symm
          injection hcEq with haddr
          exact absurd haddr (flagAddr_ne_of_ne (by decide))
        | 7 =>
          simp at hy; subst hy; simp [Occurrence.event?] at eb; subst eb
          obtain ⟨_, _, _, _, ha2, _⟩ := hse; simp [Event.acquireOf?, AccessKind.reads] at ha2
        | 9 =>
          simp at hy; subst hy; simp [Occurrence.event?] at eb; subst eb
          obtain ⟨c', m1, m2, hr1, ha2, hmp⟩ := hse
          simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr1
          simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at ha2
          rcases hr1 with ⟨_, rfl⟩; rcases ha2 with ⟨_, rfl⟩
          exact absurd hmp hnpairs
        | n + 10 => simp at hy)
    hhb (by omega)
  omega

/-- **Negative Control 1 (`scope="sys"` → `scope="gpu"` directly in `K11AtomicCasBarrier.program`):**
Breaks cross-rank `DRF` (`¬ DRF`) on `symm_flag` directly on `k11LaunchOf`. -/
theorem k11_neg_scope_gpu (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ¬ DRF (k11LaunchOf k11SpecGpu w) init :=
  k11_neg_flag_race (M := k11GpuMode) k11Args_ofProgram_gpu k11SpecGpu_bodyProps w init hfresh
    (by
      change ¬ Mode.AtomicFor (k11Actor 0 1) (k11Actor 1 0) (.atomic .gpu .release) (.atomic .gpu .acquire)
      simp [Mode.AtomicFor, Scope.covers, k11Actor, Agent.rankOf])
    (by
      change ¬ Mode.Pairs .global (flagAddr 1 0) (k11Actor 0 1) (k11Actor 1 0) (.atomic .gpu .release) (.atomic .gpu .acquire)
      simp [Mode.Pairs, Scope.covers, k11Actor, Agent.rankOf])

/-- **Negative Control 2 (`semantics="acquire"` → `semantics="volatile"` in `K11AtomicCasBarrier.program`):**
Lowers `T.wait_eq` to a W1 `.plain` poll, breaking `DRF` (`¬ DRF`) directly on `k11LaunchOf`. -/
theorem k11_neg_volatile_wait (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ¬ DRF (k11LaunchOf k11SpecVolatile w) init :=
  k11_neg_flag_race (M := k11VolatileMode) k11Args_ofProgram_volatile k11SpecVolatile_bodyProps w init hfresh
    (by
      change ¬ Mode.AtomicFor (k11Actor 0 1) (k11Actor 1 0) (.atomic .sys .release) .plain
      simp [Mode.AtomicFor])
    (by
      change ¬ Mode.Pairs .global (flagAddr 1 0) (k11Actor 0 1) (k11Actor 1 0) (.atomic .sys .release) .plain
      simp [Mode.Pairs])

/-- **Negative Control 3 (`RESET_VALUE = 2` on unmodified `K11AtomicCasBarrier.program`):**
Completes leaving `symm_flag[0, 0] = 2 ≠ 0`, refuting `ImplementsAll` against `K11FlagsZero`
directly on `k11LaunchOf`. -/
theorem k11_neg_nonzero_reset (w : CellWrites) (init : DistState) (hfresh : K11FreshFlags init) :
    ¬ ImplementsAll (k11LaunchOf k11SpecReset2 w) init (fun f => K11FlagsZero f.mem) := by
  intro himp
  obtain ⟨cs, f, run, done, hf00⟩ :=
    k11Base_complete_with_reset (rv := 2) (by omega) k11Args_ofProgram_reset2 k11SpecReset2_bodyProps w init hfresh
  obtain ⟨fw, runW, hRW⟩ := wrap_run_rev_initial (k11BaseLaunchOf k11SpecReset2 w) run
  have hzero : fw.mem.cell (flagAddr 0 0) = .of .nat 0 :=
    (himp.2 cs fw runW (wrap_complete_rev hRW done)) 0 0
  rw [show fw.mem = f.mem from congrArg Machine.mem hRW.1, hf00] at hzero
  simp [MemCell.of] at hzero

#axiomsClean k11Spec_valid
#axiomsClean k11_soundLaunch
#axiomsClean k11_drf
#axiomsClean k11_no_fault
#axiomsClean k11_hb_arrival_before_acquire
#axiomsClean k11_hb_cta_join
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
info: Trust assumptions used by k11_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions k11_soundLaunch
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
info: Trust assumptions used by k11_hb_cta_join:
  none
-/
#guard_msgs in #print_trust_assumptions k11_hb_cta_join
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
