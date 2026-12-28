import bench.tilelang.deepep_v1.GeneratedK23Rest

/-! # #2597 K23, round 86: the round 30–33 theorems without `hrest` and `hrestG`

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and it changes no earlier statement: each theorem here is an original round 30–33
theorem with its premises `hrest : K23RestCol …` and `hrestG : K23RestColG …` discharged by
`genK23_restCol` and `genK23_restColG` (round 85), which need `hN : N < int32Limit`. The three
post-store theorems keep the premise `hdisc` (the roster discipline of the whole trace, the CTAs
`bx ≥ 1` included), which is not proved.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-- CANDIDATE (round 86, Step 3). **`genK23_colPos` with `hrest` discharged** by `genK23_restCol`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_colPos_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {r tx : Nat}
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem) :
    K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_colPos (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (hS := hS) (hP := hP) (hNE := hNE) (r := r) (tx := tx) (σ := σ) (hG := hG) (hrest := genK23_restCol _ _ _ hN)

/-- CANDIDATE (round 86, Step 3). **`genK23_segColQ` with `hrest` discharged** by `genK23_restCol`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_segColQ_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {r tx : Nat}
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segColQ (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (hS := hS) (hP := hP) (hNE := hNE) (r := r) (tx := tx) (σ := σ) (hG := hG) (hrest := genK23_restCol _ _ _ hN)

/-- CANDIDATE (round 86, Step 3). **`genK23_hG_zero` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_hG_zero_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    (hA : 0 < A)
    {σ : DistState}
    (hZ : K23NTZ σ)
    (hC : K23ColZ N E σ) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  genK23_hG_zero (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (hS := hS) (hP := hP) (hNE := hNE) (hA := hA) (σ := σ) (hZ := hZ) (hC := hC) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN)

/-- CANDIDATE (round 86, Step 3). **`genK23_grpColR_zero` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_grpColR_zero_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    (hA : 0 < A)
    {σ : DistState}
    (hZ : K23NTZ σ)
    (hC : K23ColZ N E σ)
    (r tx : Nat) :
    K23GrpColR N E r tx (fun _ => k23Zero) (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_grpColR_zero (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (hS := hS) (hP := hP) (hNE := hNE) (hA := hA) (σ := σ) (hZ := hZ) (hC := hC) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (r := r) (tx := tx)

/-- CANDIDATE (round 86, Step 3). **`genK23_segCol_zero` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_segCol_zero_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    (hA : 0 < A)
    {σ : DistState}
    (hZ : K23NTZ σ)
    (hC : K23ColZ N E σ)
    {r tx : Nat}
    (hr : r < N)
    (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segCol_zero (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (hS := hS) (hP := hP) (hNE := hNE) (hA := hA) (σ := σ) (hZ := hZ) (hC := hC) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (r := r) (tx := tx) (hr := hr) (htx := htx)

/-- CANDIDATE (round 86, Step 3). **`genK23_N2_runInv` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG` (at `N = 2`). Stated next to the
original, which is unchanged. -/
theorem genK23_N2_runInv_closed
    (e : Dist.Launch Unit)
    (σ₀ : DistState) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :=
  genK23_N2_runInv (e := e) (σ₀ := σ₀) (hrest := genK23_restCol _ _ _ (by norm_num [int32Limit])) (hrestG := genK23_restColG _ _ _ (by norm_num [int32Limit]))

/-- CANDIDATE (round 86, Step 3). **`genK23_cta0_rosters_N2D` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG` (at `N = 2`). Stated next to the
original, which is unchanged. -/
theorem genK23_cta0_rosters_N2D_closed
    (e : Dist.Launch Unit)
    (σ₀ : DistState)
    {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters_N2D (e := e) (σ₀ := σ₀) (hrest := genK23_restCol _ _ _ (by norm_num [int32Limit])) (hrestG := genK23_restColG _ _ _ (by norm_num [int32Limit])) (sched := sched) (f := f) (run := run)

/-- CANDIDATE (round 86, Step 3). **`genK23_hSeg_N2` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG` (at `N = 2`). Stated next to the
original, which is unchanged. -/
theorem genK23_hSeg_N2_closed
    (e : Dist.Launch Unit)
    (σ₀ : DistState) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 2 2 r tx → K23SegPre 2 2 1 r tx y c.mem :=
  genK23_hSeg_N2 (e := e) (σ₀ := σ₀) (hrest := genK23_restCol _ _ _ (by norm_num [int32Limit])) (hrestG := genK23_restColG _ _ _ (by norm_num [int32Limit]))

/-- CANDIDATE (round 86, Step 3). **`genK23_h107_N2` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG` (at `N = 2`). Stated next to the
original, which is unchanged. -/
theorem genK23_h107_N2_closed
    (e : Dist.Launch Unit)
    (σ₀ : DistState) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 2 2 r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 2 2 r tx →
      K23SumsInt 2 2 1 r tx c.mem :=
  genK23_h107_N2 (e := e) (σ₀ := σ₀) (hrest := genK23_restCol _ _ _ (by norm_num [int32Limit])) (hrestG := genK23_restColG _ _ _ (by norm_num [int32Limit]))

/-- CANDIDATE (round 86, Step 3). **`genK23_hG_range` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_hG_range_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  genK23_hG_range (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN)

/-- CANDIDATE (round 86, Step 3). **`genK23_grpColR_range` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_grpColR_range_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ)
    (r tx : Nat) :
    K23GrpColR N E r tx (k23SV N E σ) (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_grpColR_range (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (r := r) (tx := tx)

/-- CANDIDATE (round 86, Step 3). **`genK23_segCol_range` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_segCol_range_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ)
    {r tx : Nat}
    (hr : r < N)
    (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segCol_range (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (r := r) (tx := tx) (hr := hr) (htx := htx)

/-- CANDIDATE (round 86, Step 3). **`genK23_cta0_rosters_range` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_cta0_rosters_range_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState}
    (hR : K23Range N E A B σ)
    {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters_range (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (hro := hro) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (sched := sched) (f := f) (run := run)

/-- CANDIDATE (round 86, Step 3). **`genK23_hSeg_range` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_hSeg_range_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem :=
  genK23_hSeg_range (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN)

/-- CANDIDATE (round 86, Step 3). **`genK23_h107_range` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_h107_range_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem :=
  genK23_h107_range (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN)

/-- CANDIDATE (round 86, Step 3). **`genK23_N2_runInvOne` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG` (at `N = 2`). Stated next to the
original, which is unchanged. -/
theorem genK23_N2_runInvOne_closed
    (e : Dist.Launch Unit)
    (σ₀ : DistState) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) oneMem) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (k23SV 2 2 oneMem) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) oneMem) ∧
    (∀ sched (f : Config (Except String Cursor)), Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched f →
      RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1)) :=
  genK23_N2_runInvOne (e := e) (σ₀ := σ₀) (hrest := genK23_restCol _ _ _ (by norm_num [int32Limit])) (hrestG := genK23_restColG _ _ _ (by norm_num [int32Limit]))

/-- CANDIDATE (round 86, Step 3). **`genK23_order70_postStore` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. The premise `hdisc` remains. Stated next to the
original, which is unchanged. -/
theorem genK23_order70_postStore_closed
    (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState}
    (hR : K23Range N E A B σ)
    {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat}
    (hr : r < N)
    {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post)
    {r' tx' : Nat}
    (hr' : r' < N)
    (htx' : tx' < 128)
    (hpre : K23Pre87 N E r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < E / N → r' < 128 → ∀ j < N, f.mem.cell (pebAddr N E r' tx' j) = k23SV N E σ (pebAddr N E r' tx' j)) ∧
    (tx' = r' → ∀ j < N, f.mem.cell (prbAddr N r' tx' j) = k23SV N E σ (prbAddr N r' tx' j)) :=
  genK23_order70_postStore (plan := plan) (env := env) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (hro := hro) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (sched := sched) (f := f) (run := run) (hdisc := hdisc) (r := r) (tx := tx) (hr := hr) (pre := pre) (post := post) (tr := tr) (r' := r') (tx' := tx') (hr' := hr') (htx' := htx') (hpre := hpre)

/-- CANDIDATE (round 86, Step 3). **`genK23_order70_postStore_N2` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG` (at `N = 2`). The premise `hdisc` remains. Stated next to the
original, which is unchanged. -/
theorem genK23_order70_postStore_N2_closed
    (e : Dist.Launch Unit)
    (σ₀ : DistState)
    {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat}
    (hr : r < 2)
    {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post)
    {r' tx' : Nat}
    (hr' : r' < 2)
    (htx' : tx' < 128)
    (hpre : K23Pre87 2 2 r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < 2 / 2 → ∀ j < 2, f.mem.cell (pebAddr 2 2 r' tx' j) = .of .int (1 : Int)) ∧
    (tx' = r' → ∀ j < 2, f.mem.cell (prbAddr 2 r' tx' j) = .of .int (1 : Int)) :=
  genK23_order70_postStore_N2 (e := e) (σ₀ := σ₀) (hrest := genK23_restCol _ _ _ (by norm_num [int32Limit])) (hrestG := genK23_restColG _ _ _ (by norm_num [int32Limit])) (sched := sched) (f := f) (run := run) (hdisc := hdisc) (r := r) (tx := tx) (hr := hr) (pre := pre) (post := post) (tr := tr) (r' := r') (tx' := tx') (hr' := hr') (htx' := htx') (hpre := hpre)

/-- CANDIDATE (round 86, Step 3). **`genK23_cta0_rosters_rangeG` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. Stated next to the
original, which is unchanged. -/
theorem genK23_cta0_rosters_rangeG_closed
    (plan : Ops.FillPlan)
    (e : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ)
    {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters_rangeG (plan := plan) (e := e) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (sched := sched) (f := f) (run := run)

/-- CANDIDATE (round 86, Step 3). **`genK23_order70_postStoreG` with `hrest` and `hrestG` discharged** by `genK23_restCol` and `genK23_restColG`, under `hN : N < int32Limit`. The premise `hdisc` remains. Stated next to the
original, which is unchanged. -/
theorem genK23_order70_postStoreG_closed
    (plan : Ops.FillPlan)
    (e : Dist.Launch Unit)
    (σ₀ : DistState)
    {N E C A T B : Nat}
    (hN : N < int32Limit)
    (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C)
    (hNE : N ≤ E)
    {σ : DistState}
    (hR : K23Range N E A B σ)
    {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) f.trace)
    {r tx : Nat}
    (hr : r < N)
    {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post)
    {r' tx' : Nat}
    (hr' : r' < N)
    (htx' : tx' < 128)
    (hpre : K23Pre87 N E r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < E / N → r' < 128 → ∀ j < N, f.mem.cell (pebAddr N E r' tx' j) = k23SV N E σ (pebAddr N E r' tx' j)) ∧
    (tx' = r' → ∀ j < N, f.mem.cell (prbAddr N r' tx' j) = k23SV N E σ (prbAddr N r' tx' j)) :=
  genK23_order70_postStoreG (plan := plan) (e := e) (σ₀ := σ₀) (N := N) (E := E) (C := C) (A := A) (T := T) (B := B) (hS := hS) (hP := hP) (hNE := hNE) (σ := σ) (hR := hR) (hrest := genK23_restCol _ _ _ hN) (hrestG := genK23_restColG _ _ _ hN) (sched := sched) (f := f) (run := run) (hdisc := hdisc) (r := r) (tx := tx) (hr := hr) (pre := pre) (post := post) (tr := tr) (r' := r') (tx' := tx') (hr' := hr') (htx' := htx') (hpre := hpre)

#axiomsClean genK23_colPos_closed
#axiomsClean genK23_segColQ_closed
#axiomsClean genK23_hG_zero_closed
#axiomsClean genK23_grpColR_zero_closed
#axiomsClean genK23_segCol_zero_closed
#axiomsClean genK23_N2_runInv_closed
#axiomsClean genK23_cta0_rosters_N2D_closed
#axiomsClean genK23_hSeg_N2_closed
#axiomsClean genK23_h107_N2_closed
#axiomsClean genK23_hG_range_closed
#axiomsClean genK23_grpColR_range_closed
#axiomsClean genK23_segCol_range_closed
#axiomsClean genK23_cta0_rosters_range_closed
#axiomsClean genK23_hSeg_range_closed
#axiomsClean genK23_h107_range_closed
#axiomsClean genK23_N2_runInvOne_closed
#axiomsClean genK23_order70_postStore_closed
#axiomsClean genK23_order70_postStore_N2_closed
#axiomsClean genK23_cta0_rosters_rangeG_closed
#axiomsClean genK23_order70_postStoreG_closed

end VeriTile.Bench.DeepEP.GeneratedK23

