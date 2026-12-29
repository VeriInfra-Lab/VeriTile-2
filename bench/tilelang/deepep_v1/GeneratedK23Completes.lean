import bench.tilelang.deepep_v1.GeneratedK23Drf2
import bench.tilelang.deepep_v1.GeneratedK23Complete4

/-! # #2597 K23, round 91M: `Completes` of the generated K23 launch

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new, and every name starts with
`genK23CM_`, apart from the review texts `rvF_cell_int`, `rvF_complete_witness` and
`rvG_nonempty`. No earlier statement, signed text, frozen definition, ledger value or limits state
changes. It imports 91G's `GeneratedK23Drf2` (whole-history DRF `genK23DR2_drf`) and 92F's
`GeneratedK23Complete4` (the run to `Complete`, `genK23J_complete`).

**The assembly.** `genK23CM_completes`: the generated K23 launch `Completes` from `σ`, in the shape of
K22's `k22_completes` (`Run ∧ Complete ∧ ¬ DataRace`). The run is `genK23J_complete`'s; its race
freedom is `genK23DR2_drf` applied to that run. The premises are the union of the two theorems':

| premise | meaning | from |
|---|---|---|
| `hN : N < int32Limit` | the rank count is in int32 | both |
| `hS : K23Sizes N E C A T` | the launch sizes are in int32, and `0 < N` | both |
| `hσ : σ₀.numRanks = N` | the launch state has `N` ranks (the `.ok` start) | complete |
| `hP : K23Plan plan N C` | the fill plan gives the copy and the four clears thread range `[0, 128)` | both |
| `hNE : N ≤ E` | at least one expert per rank | both |
| `hTC : T + C + 32 < 2^31` | the token/channel size bound of the `bx ≥ 1` CTAs | complete |
| `hsym : K23SymmUsed env` | `per_rank_buffer`, `per_expert_buffer`, `barrier_signal` are symmetric | complete |
| `hro : K23Roster N (genK23Launch …)` | the named barrier rosters | both |
| `h128 : K23RanksLe128 N` | `N ≤ 128` (named configuration premise of 91G) | DRF |
| `hR : K23Range N E A B σ` | the int32 range of the input | both |
| `hWI : K23WordInit N σ` | every `barrier_signal` word is a `nat` cell below `2^32 - 2` | complete |
| `hb` | every `is_token_in_rank` cell read by a `bx ≥ 1` CTA is a `bool` | complete |
| `hx` | every exchange cell of a `bx ≥ 1` thread reads as an `int` | complete |
| `hX : K23ExchCounts C T r bx σ` | the DL-158 value part: the exchange counts total at most `T` | complete |

No new premise: each premise is one of the two theorems', unchanged.

**`σ₀`.** `σ₀` matters only when `σ₀.numRanks = N`: that is the case in which the generated start
is `.ok` (`genK23_start_ok` needs it). `genK23CM_completes` assumes it (`hσ`); 91G's
`genK23DR2_drf` holds at every `σ₀`, so outside that case its DRF says nothing useful. `hN` is
redundant given `hS` (`128 * N < 2^31`) and is kept, as in 91G's statement.

**Non-empty history.** `genK23CM_completes_ne`: the same premises give a run that ends `Complete`,
has a non-empty history and no data race (`genK23CM_run_ne`: a run with a step has a non-empty
history; thread `(0, 0, 0)` starts and finishes, so the run has a step).

**The witness.** `genK23CM_completes_witness` (the joint K22-style witness of review 8183355105):
at `N = E = 2`, `C = A = T = B = 1`, the plan `k23N2Plan`, the environment
`k23N2Env {e with symm := k23HostSymm}`, the launch state `k23Mem2` (`numRanks = 2`) and the
initial memory `sigNat (itrBool oneMem)`, every premise holds, and one run of 92F's
`genK23J_complete` reaches `Complete` (so it passes the waits at `DD:61`/`70`/`74` and the `73`
acquire), has a non-empty history and has no data race. `rvG_nonempty` is the review's probe,
committed as written there (one segment of thread `(0, 1, 0)`, from `itrBool oneMem`).

**`hlink` discharged.** The six top theorems review 8178480055 lists as still taking
`hlink : K23LinkB N f.trace` get twins without it; each proof supplies `genK23J_linkB plan env σ₀ hS
run`, every other premise unchanged: `genK23CM_noRace_segAll`, `genK23CM_noRace114S`,
`genK23CM_tailB_walk0_x`, `genK23CM_hb74`, `genK23CM_hb87`, `genK23CM_hb107`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## `hlink` discharged at the six top theorems -/

/-- CANDIDATE (round 91M). 89B's `genK23_noRace_segAll` without `hlink`. -/
theorem genK23CM_noRace_segAll (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hph : K23Ph0 plan N C f) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_segAll plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hph hij hoi hoj

/-- CANDIDATE (round 91M). 89B's `genK23_noRace114S` without `hlink`. -/
theorem genK23CM_noRace114S (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hi0 : segN (genAgent r bx t) (f.history.take i) = 0)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true)
    (hj2 : 2 ≤ segN (genAgent r bx tx) (f.history.take j)) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace114S plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr h1 hbx ht htx
    hoi hsi hi0 hoj hsj hj2

/-- CANDIDATE (round 91M). 89B's `genK23_tailB_walk0_x` without `hlink`. -/
theorem genK23CM_tailB_walk0_x (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hX : K23ExchCounts C T r bx σ)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0))))
    {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library} :
    ∃ m, (Nested.walk ctx layout (qB115 N E C A T r bx 0) lib).run ((qB115 N E C A T r bx 0).frame f.mem) =
        .ok ({(qB115 N E C A T r bx 0).frame f.mem with memory := m}, []) ∧
      (∃ z : Nat → Int, (∀ j < C, (f.mem.cell (cpmA C r (bx - 1) j)).readAs .int = some (z j)) ∧
        ∀ j < C, ∃ v, (m.cell (cpmA C r (bx - 1) j)).readAs .int = some v ∧ nw v = psum (fun j => nw (z j)) (j + 1)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = f.mem.cell p :=
  genK23_tailB_walk0_x plan env σ₀ hN hS hP hNE hro hTC hR run (genK23J_linkB plan env σ₀ hS run) hr h1 hbx
    hb hX h0

/-- CANDIDATE (round 91M). 89E's `genK23I2_hb74` without `hlink` (also the `k = 0` case of 90M's
`genK23J_hb0`). -/
theorem genK23CM_hb74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r t tx : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = 0)
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb74 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr ht htx
    hia hk hjr hi hii hj hjj p

/-- CANDIDATE (round 91M). 89E's `genK23I2_hb87` without `hlink` (the `k = 1` case of
`genK23J_hb0`). -/
theorem genK23CM_hb87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r t tx : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = 1)
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb87 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr ht htx
    hia hk hjr hi hii hj hjj p

/-- CANDIDATE (round 91M). 89E's `genK23I2_hb107` without `hlink` (the `k = 2` case of
`genK23J_hb0`). -/
theorem genK23CM_hb107 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r t tx : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = 2)
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb107 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr ht htx
    hia hk hjr hi hii hj hjj p

/-! ## The assembly: `Completes` -/

/-- CANDIDATE (round 91M). **The generated K23 launch `Completes` from `σ`** (K22's
`k22_completes` shape: a run that ends `Complete` and has no data race). The run is 92F's
`genK23J_complete`; its race freedom is 91G's `genK23DR2_drf`. The premises are the union of
the two theorems' (table in the module docstring); only `h128` comes from the DRF alone. -/
theorem genK23CM_completes (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    {σ : DistState} (hR : K23Range N E A B σ) (hWI : K23WordInit N σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    Completes (genK23Launch plan env σ₀ N E C A T) σ := by
  obtain ⟨sched, c, run, hc⟩ := genK23J_complete plan env σ₀ hN hS hσ hP hNE hTC hsym hro hR hWI hb hx hX
  exact ⟨sched, c, run, hc, genK23DR2_drf plan env σ₀ hN hS hP hNE hro h128 hR sched c run⟩

/-! ## A run that ends `Complete` has a non-empty history -/

/-- Round 91M. Every step appends at least one occurrence to the history. -/
theorem genK23CM_step_hist {P : Type} {l : Launch P} {s t : Config P} {c : Choice} (st : step l s c t) :
    ∃ o xs, t.history = s.history ++ o :: xs := by
  cases st with
  | segment => exact ⟨_, [], rfl⟩
  | @fire a h tl k final values atPC owned events =>
    exact ⟨.issued a h, tl.map (.issued a), by simp [fireGroup_history events]⟩
  | deliver => exact ⟨_, [], rfl⟩

/-- Round 91M. A run only extends the history. -/
theorem genK23CM_run_hist {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule} (r : Run l s cs u) :
    ∃ xs, u.history = s.history ++ xs := by
  induction r with
  | nil => exact ⟨[], by simp⟩
  | cons st _ ih =>
    obtain ⟨o, xs, h1⟩ := genK23CM_step_hist st
    obtain ⟨ys, h2⟩ := ih
    exact ⟨o :: xs ++ ys, by rw [h2, h1]; simp⟩

/-- Round 91M. A run with at least one step has a non-empty history. -/
theorem genK23CM_run_ne {P : Type} {l : Launch P} {s u : Config P} {c : Choice} {cs : Schedule}
    (r : Run l s (c :: cs) u) : u.history ≠ [] := by
  cases r with
  | cons st r' =>
    obtain ⟨o, xs, h1⟩ := genK23CM_step_hist st
    obtain ⟨ys, h2⟩ := genK23CM_run_hist r'
    rw [h2, h1]; simp

/-- CANDIDATE (round 91M). **`genK23CM_completes` with a non-empty history**: under the same
premises there is a run that ends `Complete`, has a non-empty history and has no data race. The
run is not empty because thread `(0, 0, 0)` starts (`genK23_start_ok`, which needs `hσ`) and is
finished at the end. -/
theorem genK23CM_completes_ne (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    {σ : DistState} (hR : K23Range N E A B σ) (hWI : K23WordInit N σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∃ sched f, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f ∧
      Complete f ∧ f.history ≠ [] ∧ ¬ DataRace (genK23Launch plan env σ₀ N E C A T) f.history := by
  obtain ⟨sched, c, run, hc⟩ := genK23J_complete plan env σ₀ hN hS hσ hP hNE hTC hsym hro hR hWI hb hx hX
  refine ⟨sched, c, run, hc, ?_, genK23DR2_drf plan env σ₀ hN hS hP hNE hro h128 hR sched c run⟩
  cases sched with
  | cons _ _ => exact genK23CM_run_ne run
  | nil =>
    exfalso
    obtain ⟨p, hp⟩ := genK23_start_ok plan env σ₀ (r := 0) (bx := 0) (tx := 0) hS hσ hS.1 (by omega)
      (by norm_num)
    cases run with
    | nil =>
      have h := hc.1 (genAgent 0 0 0)
      simp [Launch.initial, hp] at h

/-! ## The witness at `N = 2` -/

/-- CANDIDATE (round 91M). **The joint `N = 2` witness of `genK23CM_completes`** (the K22-style
witness of review 8183355105, item 1): at two ranks (`N = E = 2`, `C = A = T = B = 1`), the plan
`k23N2Plan`, the environment `k23N2Env {e with symm := k23HostSymm}` (the host's symmetric buffers,
the `N = 2` rosters), the launch state `k23Mem2` (`numRanks = 2`, so `genK23J_complete`'s run
passes the waits at `DD:61`/`70`/`74` and the `73` acquire) and the initial memory
`sigNat (itrBool oneMem)` (`barrier_signal` words the `nat` `0`, `is_token_in_rank` cells
`bool true`, every other cell the int32 `1`), every premise of `genK23CM_completes` holds, and one
run reaches `Complete`, has a non-empty history and has no data race. -/
theorem genK23CM_completes_witness (e : Dist.Launch Unit) :
    (2 : Nat) < int32Limit ∧ K23Sizes 2 2 1 1 1 ∧ k23Mem2.numRanks = 2 ∧ K23Plan k23N2Plan 2 1 ∧
      (2 : Nat) ≤ 2 ∧ 1 + 1 + 32 < 2^31 ∧ K23SymmUsed (k23N2Env {e with symm := k23HostSymm}) ∧
      K23Roster 2 (genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1) ∧
      K23RanksLe128 2 ∧ K23Range 2 2 1 1 (sigNat (itrBool oneMem)) ∧
      K23WordInit 2 (sigNat (itrBool oneMem)) ∧
      (∀ r bx, r < 2 → 1 ≤ bx → bx < 2 + 1 → ∀ j < 1,
        ∃ b, ((sigNat (itrBool oneMem)).cell (itrAddr 2 r j (bx - 1))).readAs .bool = some b) ∧
      (∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
        ∀ k, ∃ z, ((sigNat (itrBool oneMem)).cell (exA r bx tx k)).readAs .int = some z) ∧
      (∀ r bx, r < 2 → 1 ≤ bx → bx < 2 + 1 → K23ExchCounts 1 1 r bx (sigNat (itrBool oneMem))) ∧
      ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1)
          ((genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1).initial
            (sigNat (itrBool oneMem))) sched f ∧
        Complete f ∧ f.history ≠ [] ∧
        ¬ DataRace (genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1) f.history := by
  have h1 : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  have h2 : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  have hTC : 1 + 1 + 32 < 2^31 := by norm_num
  have hsym : K23SymmUsed (k23N2Env {e with symm := k23HostSymm}) := k23HostSymm_used e
  have h128 : K23RanksLe128 2 := by norm_num [K23RanksLe128]
  have hb : ∀ r bx, r < 2 → 1 ≤ bx → bx < 2 + 1 → ∀ j < 1,
      ∃ b, ((sigNat (itrBool oneMem)).cell (itrAddr 2 r j (bx - 1))).readAs .bool = some b :=
    fun r bx _ _ _ j hj => by
      rw [sigNat_ne _ (by simp [itrAddr])]; exact itrBool_hb oneMem 2 r 1 (bx - 1) j hj
  have hx : ∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
      ∀ k, ∃ z, ((sigNat (itrBool oneMem)).cell (exA r bx tx k)).readAs .int = some z :=
    fun r bx tx _ _ _ _ k => by rw [sigNat_ne _ (by simp [exA])]; exact itrBool_oneMem_hx r bx tx k
  have hX : ∀ r bx, r < 2 → 1 ≤ bx → bx < 2 + 1 → K23ExchCounts 1 1 r bx (sigNat (itrBool oneMem)) :=
    fun r bx _ _ _ => ⟨fun _ => 1, fun c _ => by
      rw [sigNat_ne _ (by simp [exA]), itrBool_ne _ (by simp [exA])]; rfl, by norm_num [psum], by norm_num⟩
  exact ⟨h1, h2, k23Mem2_ranks, k23Plan_sat 2 1 1, le_refl _, hTC, hsym, k23N2_roster_sat _ k23Mem2, h128,
    k23N2_sigOneRange, k23N2_sigOne_wordInit, hb, hx, hX,
    genK23CM_completes_ne k23N2Plan _ k23Mem2 h1 h2 k23Mem2_ranks (k23Plan_sat 2 1 1) (le_refl _) hTC hsym
      (k23N2_roster_sat _ k23Mem2) h128 k23N2_sigOneRange k23N2_sigOne_wordInit hb hx hX⟩

/-! ## Review 8183767662's `N = 2` completion witness (committed as written there)

It instantiates 92F's `genK23J_complete` at the same setting as `genK23CM_completes_witness`
(`sigNat (itrBool oneMem)`, the host-faithful `symm`, `k23Mem2`); that setting also meets 91G's DRF
premises. -/

theorem rvF_cell_int (p : Addr) (h1 : p.region ≠ ⟨"barrier_signal"⟩) (h2 : p.region ≠ ⟨"is_token_in_rank"⟩) :
    ((sigNat (itrBool oneMem)).cell p).readAs .int = some (1 : Int) := by
  simp [sigNat, itrBool, oneMem, h1, h2]

theorem rvF_complete_witness (e : Dist.Launch Unit) :
    ∃ sched c, Run (genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1).initial
        (sigNat (itrBool oneMem))) sched c ∧ Complete c := by
  have hex : ∀ r bx tx k, ((sigNat (itrBool oneMem)).cell (exA r bx tx k)).readAs .int = some (1 : Int) :=
    fun r bx tx k => rvF_cell_int _ (by simp [exA]) (by simp [exA])
  refine genK23J_complete k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1) (B := 1)
    (by norm_num [int32Limit]) (by norm_num [K23Sizes]) rfl (k23Plan_sat 2 1 1) (le_refl _) (by norm_num)
    (k23HostSymm_used e) (k23N2_roster_sat _ _) k23N2_sigOneRange k23N2_sigOne_wordInit ?_ ?_ ?_
  · intro r bx _ _ _ j _
    exact ⟨Bool.true, by simp [sigNat, itrBool, itrAddr]⟩
  · intro r bx tx _ _ _ _ k
    exact ⟨1, hex r bx tx k⟩
  · intro r bx _ _ _
    refine ⟨fun _ => 1, fun c _ => by simpa using hex r bx _ _, ?_, by norm_num⟩
    simp [psum]

/-! ## Review 8183355105's probe (committed as written there) -/

theorem rvG_nonempty (e : Dist.Launch Unit) (σ₀ : DistState) (hσ : σ₀.numRanks = 2) :
    K23Range 2 2 1 1 (itrBool oneMem) ∧ K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    ∃ sched s, Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched s ∧
      s.history ≠ [] ∧ ¬ DataRace (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) s.history := by
  obtain ⟨p, hs⟩ := genK23_start_ok k23N2Plan (k23N2Env e) σ₀ (E := 2) (C := 1) (A := 1) (T := 1)
    (r := 0) (bx := 1) (tx := 0) k23N2_sizes hσ (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨m, hm⟩ := genK23_startB_seg_ok k23N2Plan (k23N2Env e) σ₀ k23N2_hN k23N2_sizes (by norm_num)
    (by norm_num) le_rfl (by norm_num) (by norm_num) hs (σ := itrBool oneMem)
    (itrBool_hb _ _ _ _ _) (itrBool_oneMem_hx _ _ _)
  have hacc := genK23_start_segment_home (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).symm
    k23N2Plan (k23N2Env e) σ₀ k23N2_hN (by norm_num) (by norm_num) (by norm_num) hs (itrBool oneMem)
  have st := step.segment (l := genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
    (s := (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem))
    (a := genAgent 0 1 0) (pc := .ok p) (by simp [Launch.initial, hs]) rfl
    (by rw [genK23_program k23N2Plan (k23N2Env e) σ₀ (by norm_num) (by norm_num) (by norm_num)]; rfl)
    (fun q hq => ⟨hacc q hq, fun ⟨t, ht, _⟩ => by
      rw [show ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)).trace = [] from rfl] at ht
      simp [Transfer.pending] at ht⟩) hm
  refine ⟨k23N2_itrOneRange, k23N2_roster_sat e σ₀, _, _, .cons st (.nil _), by simp, ?_⟩
  exact genK23DR2_drf k23N2Plan (k23N2Env e) σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) (by norm_num [K23RanksLe128]) k23N2_itrOneRange _ _ (.cons st (.nil _))

example : ∃ σ₀ : DistState, σ₀.numRanks = 2 := ⟨{ zeroMem with numRanks := 2 }, rfl⟩

/-! ## Axiom checks -/

#axiomsClean genK23CM_noRace_segAll
#axiomsClean genK23CM_noRace114S
#axiomsClean genK23CM_tailB_walk0_x
#axiomsClean genK23CM_hb74
#axiomsClean genK23CM_hb87
#axiomsClean genK23CM_hb107
#axiomsClean genK23CM_completes
#axiomsClean genK23CM_step_hist
#axiomsClean genK23CM_run_hist
#axiomsClean genK23CM_run_ne
#axiomsClean genK23CM_completes_ne
#axiomsClean genK23CM_completes_witness
#axiomsClean rvF_cell_int
#axiomsClean rvF_complete_witness
#axiomsClean rvG_nonempty
#print axioms genK23CM_completes_witness

end VeriTile.Bench.DeepEP.GeneratedK23
