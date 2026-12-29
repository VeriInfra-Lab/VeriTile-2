import bench.tilelang.deepep_v1.GeneratedK23Frame
import bench.tilelang.deepep_v1.GeneratedK23TailDrf5
import bench.tilelang.deepep_v1.GeneratedK23Roster0
import bench.tilelang.deepep_v1.GeneratedK23Impl2
import bench.tilelang.deepep_v1.GeneratedK23Complete

/-! # #2597 K23, round 90M: the join of the round 89 writer modules

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new, and every name
starts with `genK23J`.

This module imports 89A's `GeneratedK23Frame` together with the 89B (`TailDrf`–`TailDrf5`),
89D (`Roster`, `Roster0`) and 89E (`Impl2`, with 89C and 89F under it) modules. It builds only
because 89A's `k23_step_trace` is now `k23_step_traceA` (89C's name is kept).

**`K23LinkB` (89B's named hypothesis) is a theorem.**
- `genK23J_linkB`: from 89D's `genK23_linkBD`, in every run from every initial memory, with
  `K23Sizes` only (no `hσ`, `hTC`, `hb`, `hx`).
- `genK23J_linkB_S`: from 89A's `genK23_linkB_S`, with `hσ`, `hTC` and `hb`/`hx` for every thread.
- `genK23J_linkB_N2`: from 89A's `genK23_linkB_N2` at `N = 2` from `itrBool oneMem`, only `hσ`.

**89E's `hlink` discharged.** `genK23J_bsWrite`, `genK23J_sync70`, `genK23J_hb0`,
`genK23J_fold74` are 89E's `genK23I2_*` theorems with `hlink` replaced by `genK23J_linkB`.

**Duplicate helpers (noted, both kept).** 89A's `k23_writeCells_acc` and `k23_fireGroup_acc`
against 89B's `writeCells_acc` and `fireGroup_acc`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-- CANDIDATE (round 90M). **`K23LinkB` in every run** (89D's `genK23_linkBD`). -/
theorem genK23J_linkB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σI : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f) :
    K23LinkB N f.trace :=
  fun _ _ _ hr h1 hbx htx => genK23_linkBD plan env σ₀ hS hr h1 hbx htx run

/-- CANDIDATE (round 90M). **`K23LinkB` from 89A's `genK23_linkB_S`**, with the input premises
`hb`/`hx` for every `bx ≥ 1` thread. -/
theorem genK23J_linkB_S (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hTC : T + C + 32 < 2^31)
    {σI : DistState}
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 →
      ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 →
      ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f) :
    K23LinkB N f.trace :=
  fun r bx tx hr h1 hbx htx => genK23_linkB_S plan env σ₀ hS hσ hTC hr h1 hbx htx
    (hb r bx hr h1 hbx) (hx r bx tx hr h1 hbx htx) run

/-- CANDIDATE (round 90M). **`K23LinkB` at `N = 2`** from `itrBool oneMem` (89A's
`genK23_linkB_N2`). -/
theorem genK23J_linkB_N2 (e : Dist.Launch Unit) (σ₀ : DistState) (hσ : σ₀.numRanks = 2)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f) :
    K23LinkB 2 f.trace :=
  fun _ _ _ hr h1 hbx htx => genK23_linkB_N2 e σ₀ hσ hr h1 hbx htx run

/-- CANDIDATE (round 90M). 89E's `genK23I2_bsWrite` without `hlink`. -/
theorem genK23J_bsWrite (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ x ∈ f.history, ∀ (q : Addr) (kd : AccessKind) (m : Dist.Mode), x.access q kd m →
      kd.writes = Bool.true → q.region = ⟨"barrier_signal"⟩ → (∃ d, q.space = .global d) →
      kd = .update ∧ ∃ s o, m = .atomic s o :=
  genK23I2_bsWrite plan env σ₀ hN hS hP hNE hR run (genK23J_linkB plan env σ₀ hS run)

/-- CANDIDATE (round 90M). 89E's `genK23I2_sync70` without `hlink`. -/
theorem genK23J_sync70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {s r ia j : Nat} (hlt : ia < j)
    (hia : (f.history[ia]? >>= Occurrence.event?) =
      some (genAgent s 0 r, BlocksCut.wordRelease (view s "barrier_signal" [N]).base 1 s r))
    (hj : (f.history[j]? >>= Occurrence.event?) = some (genAgent r 0 s, ld72Ev r s)) (p : Addr) :
    DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p ia j :=
  genK23I2_sync70 plan env σ₀ hN hS hP hNE hR run (genK23J_linkB plan env σ₀ hS run) hlt hia hj p

/-- CANDIDATE (round 90M). 89E's `genK23I2_hb0` (E2, E3, patched `107`) without `hlink`. -/
theorem genK23J_hb0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r t tx k : Nat} (hr : r < N) (ht : t < 128) (htx : tx < 128)
    {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 0))
    (hk : Trace.arrivals (k23I2T f.history ia) (genAgent r 0 t) (c114 r 0) = k)
    (hjr : (f.history[jr]? >>= Occurrence.event?) =
      some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * k + 1)))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_hb0 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr ht htx
    hia hk hjr hi hii hj hjj p

/-- CANDIDATE (round 90M). 89E's `genK23I2_fold74` (the acquire fold with E1) without `hlink`. -/
theorem genK23J_fold74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (h128 : N ≤ 128) {s r tx : Nat} (hs : s < N) (hr : r < N)
    (htx : tx < 128) {i jr j : Nat} {q : Addr}
    (hi : (f.history[i]? >>= Occurrence.event?) = some (genAgent s 0 r, .access .store q .plain))
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1))
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23I2_fold74 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) h128 hs hr
    htx hi hjr hj hjj p

#axiomsClean genK23J_linkB
#axiomsClean genK23J_linkB_S
#axiomsClean genK23J_linkB_N2
#axiomsClean genK23J_bsWrite
#axiomsClean genK23J_sync70
#axiomsClean genK23J_hb0
#axiomsClean genK23J_fold74

end VeriTile.Bench.DeepEP.GeneratedK23
