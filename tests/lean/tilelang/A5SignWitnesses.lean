import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Ops.Atomic
import VeriTile.TileLang.Ops.Reducer
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Closed concrete sign-off witnesses for A5.5 (#99) and A5.6 (#100):

1. `VeriTile.TileLang.Ops.reduceContract_sound` (`reduceContract_sound_witness`)
2. `VeriTile.TileLang.Ops.cumsumContract_sound` (`cumsumContract_sound_witness`)
3. `VeriTile.TileLang.Ops.atomicRMW_eq` (`atomicRMW_eq_witness`)
4. `VeriTile.TileLang.Ops.atomicRMW_eq_none` (`atomicRMW_eq_none_witness`)
5. `VeriTile.TileLang.Ops.AtomicKind.add_comm_nat` (`add_comm_nat_witness`)
6. `VeriTile.TileLang.Ops.Epoch.read_before_finalize_fails` (`epoch_read_before_finalize_fails_witness`)
7. `VeriTile.TileLang.Ops.Epoch.read_finalize` (`epoch_read_finalize_witness`)
8. `VeriTile.TileLang.Ops.Epoch.finalize_idle` (`epoch_finalize_idle_witness`)
9. `VeriTile.TileLang.Ops.finalizeContract_sound` (`finalizeContract_sound_witness`)

Every witness is a closed zero-binder theorem instantiated with concrete,
asymmetric operand values that distinguish each operand, axis, and output slot,
and directly applies its target theorem in its proof term. -/
namespace VeriTile.Tests.TileLang.A5SignWitnesses
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType)

private def cta0 : Cta := ⟨0, [0]⟩
private def agent0 : Agent := .cta cta0
private def agent1 : Agent := .cta ⟨0, [1]⟩

private def frag (name : String) (axes : List Expr.Axis) (dtype : TileDType := .fp32) :
    Expr.Region :=
  { base := ⟨.fragment cta0, ⟨name⟩, 0⟩, axes := axes, dtype := dtype }

private def shared0 (name : String) (axes : List Expr.Axis) (dtype : TileDType := .fp32) :
    Expr.Region :=
  { base := ⟨.shared cta0, ⟨name⟩, 0⟩, axes := axes, dtype := dtype }

/-- Asymmetric 2×3 shared input matrix `[[2, -5, 11], [13, 17, -23]]` (row-major). -/
private def M : Expr.Region := shared0 "M" [⟨2, 3⟩, ⟨3, 1⟩]
/-- 1D fragment reduction output along `dim = 1`, initially `[100, 200]`. -/
private def R : Expr.Region := frag "R" [⟨2, 1⟩]
/-- 2×3 fragment scan output along `dim = 1`. -/
private def B : Expr.Region := frag "B" [⟨2, 3⟩, ⟨3, 1⟩]
/-- 1D fragment finalize output of shape `[2]`. -/
private def F : Expr.Region := frag "F_out" [⟨2, 1⟩]
/-- Unrelated cell outside `R`, `B`, and `F`, holding sentinel `999`. -/
private def sentinelAddr : Addr := ⟨.fragment cta0, ⟨"sentinel"⟩, 3⟩
/-- Global accumulator cell at non-zero offset `5` for atomic witnesses. -/
private def accAddr : Addr := ⟨.global 0, ⟨"acc"⟩, 5⟩

private def initVal : String → Nat → ℝ
  | "M", 0 => 2
  | "M", 1 => -5
  | "M", 2 => 11
  | "M", 3 => 13
  | "M", 4 => 17
  | "M", 5 => -23
  | "R", 0 => 100
  | "R", 1 => 200
  | "sentinel", 3 => 999
  | _, _ => 0

private def σ₀ : DistState :=
  { DistState.single default with
    cell := fun p => floatCell .fp32 (some (initVal p.region.name p.offset)) }

private theorem read_σ₀ (p : Addr) :
    readFloat .fp32 (σ₀.cell p) = some (initVal p.region.name p.offset) := rfl

attribute [local simp] reduceValue reduceInputs cumsumValue cumsumOrder ReduceKind.fold
  ReduceKind.op ReduceKind.pre lift₂ reduceSrcIdx Expr.Region.pointAddr Expr.Region.extents
  M R B F frag shared0 read_σ₀ initVal floatDType? List.range_succ List.insertIdx WithBot.map

private theorem sentinel_not_mem_R : sentinelAddr ∉ regionCells R := by
  rintro ⟨_, -, haddr⟩
  have h : "R" = "sentinel" := congrArg (·.region.name) haddr
  exact absurd h (by decide)

private theorem sentinel_not_mem_B : sentinelAddr ∉ regionCells B := by
  rintro ⟨_, -, haddr⟩
  have h : "B" = "sentinel" := congrArg (·.region.name) haddr
  exact absurd h (by decide)

private theorem sentinel_not_mem_F : sentinelAddr ∉ regionCells F := by
  rintro ⟨_, -, haddr⟩
  have h : "F_out" = "sentinel" := congrArg (·.region.name) haddr
  exact absurd h (by decide)

/-! ## 1. `reduceContract_sound` (#99) -/

/-- Closed witness for `VeriTile.TileLang.Ops.reduceContract_sound`:
reduces the asymmetric 2×3 shared matrix `M = [[2, -5, 11], [13, 17, -23]]`
along `dim = 1` into fragment `R` with `clear = false` (initial `[100, 200]`),
producing `[108, 207]` and preserving `sentinelAddr = 999` via
`reduceContract_sound`'s frame property. -/
theorem reduceContract_sound_witness :
    ∃ σ', (reduceContract .sum agent0 M R 1 false).run σ₀ = some σ' ∧
      σ'.cell (R.pointAddr [0]) = floatCell .fp32 (some 108) ∧
      σ'.cell (R.pointAddr [1]) = floatCell .fp32 (some 207) ∧
      σ'.cell sentinelAddr = floatCell .fp32 (some 999) := by
  have hok : ReduceOk agent0 M R 1 := by decide
  have hrun := (reduceContract .sum agent0 M R 1 false).run_eq_some_of_pre (σ := σ₀) hok
  have h0 : ((reduceContract .sum agent0 M R 1 false).effect σ₀).cell (R.pointAddr [0]) =
      floatCell .fp32 (some 108) := by
    refine (reduceContract_read .sum agent0 hrun (by decide)).trans ?_
    norm_num
  have h1 : ((reduceContract .sum agent0 M R 1 false).effect σ₀).cell (R.pointAddr [1]) =
      floatCell .fp32 (some 207) := by
    refine (reduceContract_read .sum agent0 hrun (by decide)).trans ?_
    norm_num
  have hframe : ((reduceContract .sum agent0 M R 1 false).effect σ₀).cell sentinelAddr =
      floatCell .fp32 (some 999) :=
    ((reduceContract_sound .sum agent0 M R 1 false).frame hrun sentinel_not_mem_R).trans rfl
  exact ⟨_, hrun, h0, h1, hframe⟩

/-! ## 2. `cumsumContract_sound` (#99) -/

/-- Closed witness for `VeriTile.TileLang.Ops.cumsumContract_sound`:
scans the asymmetric 2×3 shared matrix `M = [[2, -5, 11], [13, 17, -23]]`
forward along `dim = 1` into fragment `B`, producing `[[2, -3, 8], [13, 30, 7]]`
(all 6 cells distinct and axis/direction sensitive) and preserving
`sentinelAddr = 999` via `cumsumContract_sound`'s frame property. -/
theorem cumsumContract_sound_witness :
    ∃ σ', (cumsumContract agent0 M B 1 false).run σ₀ = some σ' ∧
      σ'.cell (B.pointAddr [0, 0]) = floatCell .fp32 (some 2) ∧
      σ'.cell (B.pointAddr [0, 1]) = floatCell .fp32 (some (-3)) ∧
      σ'.cell (B.pointAddr [0, 2]) = floatCell .fp32 (some 8) ∧
      σ'.cell (B.pointAddr [1, 0]) = floatCell .fp32 (some 13) ∧
      σ'.cell (B.pointAddr [1, 1]) = floatCell .fp32 (some 30) ∧
      σ'.cell (B.pointAddr [1, 2]) = floatCell .fp32 (some 7) ∧
      σ'.cell sentinelAddr = floatCell .fp32 (some 999) := by
  have hok : CumsumOk agent0 M B 1 := by decide
  have hrun := (cumsumContract agent0 M B 1 false).run_eq_some_of_pre (σ := σ₀) hok
  have h00 : ((cumsumContract agent0 M B 1 false).effect σ₀).cell (B.pointAddr [0, 0]) =
      floatCell .fp32 (some 2) :=
    (cumsumContract_read agent0 hrun (by decide)).trans (by norm_num)
  have h01 : ((cumsumContract agent0 M B 1 false).effect σ₀).cell (B.pointAddr [0, 1]) =
      floatCell .fp32 (some (-3)) :=
    (cumsumContract_read agent0 hrun (by decide)).trans (by norm_num)
  have h02 : ((cumsumContract agent0 M B 1 false).effect σ₀).cell (B.pointAddr [0, 2]) =
      floatCell .fp32 (some 8) :=
    (cumsumContract_read agent0 hrun (by decide)).trans (by norm_num)
  have h10 : ((cumsumContract agent0 M B 1 false).effect σ₀).cell (B.pointAddr [1, 0]) =
      floatCell .fp32 (some 13) :=
    (cumsumContract_read agent0 hrun (by decide)).trans (by norm_num)
  have h11 : ((cumsumContract agent0 M B 1 false).effect σ₀).cell (B.pointAddr [1, 1]) =
      floatCell .fp32 (some 30) :=
    (cumsumContract_read agent0 hrun (by decide)).trans (by norm_num)
  have h12 : ((cumsumContract agent0 M B 1 false).effect σ₀).cell (B.pointAddr [1, 2]) =
      floatCell .fp32 (some 7) :=
    (cumsumContract_read agent0 hrun (by decide)).trans (by norm_num)
  have hframe : ((cumsumContract agent0 M B 1 false).effect σ₀).cell sentinelAddr =
      floatCell .fp32 (some 999) :=
    ((cumsumContract_sound agent0 M B 1 false).frame hrun sentinel_not_mem_B).trans rfl
  exact ⟨_, hrun, h00, h01, h02, h10, h11, h12, hframe⟩

/-! ## 3. `atomicRMW_eq` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.atomicRMW_eq`:
`T.atomic_add` on global cell `accAddr` (offset 5) by `agent1` with integer delta `17`
and `memory_order = "acq_rel"` emits a `gpu`-scoped `relaxed` update whose payload
transforms initial cell `29` into `46`. -/
theorem atomicRMW_eq_witness :
    atomicRMW .add agent1 accAddr (.of .int 17) (some "acq_rel") =
      some ⟨agent1, .access .update accAddr (.atomic .gpu .relaxed),
        .update (AtomicKind.add.apply (.of .int 17))⟩ ∧
    AtomicKind.add.apply (.of .int 17) (.of .int 29) = .of .int 46 := by
  refine ⟨atomicRMW_eq .add agent1 accAddr (by decide), ?_⟩
  show MemCell.of .int (AtomicKind.add.intOp (((MemCell.of .int 29).readAs .int).getD 0) 17) =
    .of .int 46
  simp [AtomicKind.intOp]

/-! ## 4. `atomicRMW_eq_none` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.atomicRMW_eq_none`:
both an unknown memory-order name (`"strong"` with valid `int` delta `17`) and an
inadmissible `bool` operand (`true` with valid `"relaxed"` order) produce `none`. -/
theorem atomicRMW_eq_none_witness :
    atomicRMW .add agent1 accAddr (.of .int 17) (some "strong") = none ∧
    atomicRMW .max agent1 accAddr (.of .bool true) (some "relaxed") = none :=
  ⟨atomicRMW_eq_none .add agent1 accAddr (by decide),
   atomicRMW_eq_none .max agent1 accAddr (by decide)⟩

/-! ## 5. `AtomicKind.add_comm_nat` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.AtomicKind.add_comm_nat`:
distinct deltas `5` and `19` applied to distinct initial natural cell `11` pass
through distinct intermediate values (`16` vs `30`) and converge to `35` in both orders. -/
theorem add_comm_nat_witness :
    AtomicKind.add.apply (.of .nat 19) (AtomicKind.add.apply (.of .nat 5) (.of .nat 11)) =
      AtomicKind.add.apply (.of .nat 5) (AtomicKind.add.apply (.of .nat 19) (.of .nat 11)) ∧
    AtomicKind.add.apply (.of .nat 5) (.of .nat 11) = .of .nat 16 ∧
    AtomicKind.add.apply (.of .nat 19) (.of .nat 11) = .of .nat 30 ∧
    AtomicKind.add.apply (.of .nat 19) (AtomicKind.add.apply (.of .nat 5) (.of .nat 11)) =
      .of .nat 35 := by
  refine ⟨AtomicKind.add_comm_nat 5 19 (.of .nat 11), ?_, ?_, ?_⟩
  · show MemCell.of .nat (AtomicKind.add.natOp (((MemCell.of .nat 11).readAs .nat).getD 0) 5) =
      .of .nat 16
    simp [AtomicKind.natOp]
  · show MemCell.of .nat (AtomicKind.add.natOp (((MemCell.of .nat 11).readAs .nat).getD 0) 19) =
      .of .nat 30
    simp [AtomicKind.natOp]
  · show MemCell.of .nat
        (AtomicKind.add.natOp
          (((MemCell.of .nat
            (AtomicKind.add.natOp (((MemCell.of .nat 11).readAs .nat).getD 0) 5)).readAs .nat).getD 0)
          19) = .of .nat 35
    simp [AtomicKind.natOp]

/-! ## Reducer epoch fixture for #100 -/

/-- Asymmetric per-index starting values: `[0] ↦ 10`, `[1] ↦ -4`. -/
private def reducerInit : List Nat → WithBot ℝ
  | [0] => some 10
  | [1] => some (-4)
  | _ => some 0

/-- Asymmetric contributions in issue order: `[0] += 3`, `[1] += 12`, `[0] += -7`. -/
private def reducerContribs : List (List Nat × WithBot ℝ) :=
  [([0], some 3), ([1], some 12), ([0], some (-7))]

private def openEpoch : Epoch :=
  .opened (some reducerInit) reducerContribs

private theorem reducer_result_0 :
    Epoch.result .sum (some reducerInit) reducerContribs [0] = some (6 : ℝ) := by
  simp only [Epoch.result, reducerInit, reducerContribs, Option.map_some, Option.toList_some,
    List.filter, List.cons_append, List.nil_append, ReduceKind.op]
  norm_num

private theorem reducer_result_1 :
    Epoch.result .sum (some reducerInit) reducerContribs [1] = some (8 : ℝ) := by
  simp only [Epoch.result, reducerInit, reducerContribs, Option.map_some, Option.toList_some,
    List.filter, List.cons_append, List.nil_append, ReduceKind.op]
  norm_num

/-! ## 6. `Epoch.read_before_finalize_fails` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.Epoch.read_before_finalize_fails`:
reading outputs `[0]` and `[1]` of the populated open epoch `openEpoch`, as well as
reading `[0]` of `Epoch.idle`, all fail (`none`). -/
theorem epoch_read_before_finalize_fails_witness :
    openEpoch.read [0] = none ∧ openEpoch.read [1] = none ∧ Epoch.idle.read [0] = none :=
  ⟨Epoch.read_before_finalize_fails (fun _ h => by cases h) [0],
   Epoch.read_before_finalize_fails (fun _ h => by cases h) [1],
   Epoch.read_before_finalize_fails (fun _ h => by cases h) [0]⟩

/-! ## 7. `Epoch.read_finalize` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.Epoch.read_finalize`:
finalizing `openEpoch` with `.sum` yields distinct folded values `6` at `[0]`
(`10 + 3 - 7`) and `8` at `[1]` (`-4 + 12`). -/
theorem epoch_read_finalize_witness :
    ∃ e, openEpoch.finalize .sum = some e ∧
      e.read [0] = some (some (6 : ℝ)) ∧
      e.read [1] = some (some (8 : ℝ)) := by
  refine ⟨_, rfl, ?_, ?_⟩
  · exact (Epoch.read_finalize .sum (e := .closed (Epoch.result .sum (some reducerInit) reducerContribs)) rfl [0]).trans
      (congrArg some reducer_result_0)
  · exact (Epoch.read_finalize .sum (e := .closed (Epoch.result .sum (some reducerInit) reducerContribs)) rfl [1]).trans
      (congrArg some reducer_result_1)

/-! ## 8. `Epoch.finalize_idle` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.Epoch.finalize_idle`:
finalizing `Epoch.idle` fails (`none`) for `.sum`, `.max`, and `.min`. -/
theorem epoch_finalize_idle_witness :
    Epoch.idle.finalize .sum = none ∧
    Epoch.idle.finalize .max = none ∧
    Epoch.idle.finalize .min = none :=
  ⟨Epoch.finalize_idle .sum, Epoch.finalize_idle .max, Epoch.finalize_idle .min⟩

/-! ## 9. `finalizeContract_sound` (#100) -/

/-- Closed witness for `VeriTile.TileLang.Ops.finalizeContract_sound`:
finalizing `openEpoch` into fragment `F` writes distinct values `6` into `F[0]`
and `8` into `F[1]` while preserving `sentinelAddr = 999` via
`finalizeContract_sound`'s frame property. -/
theorem finalizeContract_sound_witness :
    ∃ σ', (finalizeContract .sum agent0 openEpoch F).run σ₀ = some σ' ∧
      σ'.cell (F.pointAddr [0]) = floatCell .fp32 (some 6) ∧
      σ'.cell (F.pointAddr [1]) = floatCell .fp32 (some 8) ∧
      σ'.cell sentinelAddr = floatCell .fp32 (some 999) := by
  have hok : (finalizeContract .sum agent0 openEpoch F).pre σ₀ := by
    refine ⟨by simp [openEpoch], by decide, by decide, by decide, by decide, by decide⟩
  have hrun := (finalizeContract .sum agent0 openEpoch F).run_eq_some_of_pre (σ := σ₀) hok
  have hnd : ((Expr.indices F.extents).map F.pointAddr).Nodup := by decide
  have h0 : ((finalizeContract .sum agent0 openEpoch F).effect σ₀).cell (F.pointAddr [0]) =
      floatCell .fp32 (some 6) := by
    have hmem : F.pointAddr [0] ∈ regionCells F := ⟨[0], by decide, rfl⟩
    change (overlay σ₀ (regionCells F) _).cell (F.pointAddr [0]) = _
    rw [overlay_cell_of_mem σ₀ _ hmem]
    dsimp only
    rw [pointIndex?_pointAddr hnd (by decide)]
    exact congrArg (floatCell .fp32) reducer_result_0
  have h1 : ((finalizeContract .sum agent0 openEpoch F).effect σ₀).cell (F.pointAddr [1]) =
      floatCell .fp32 (some 8) := by
    have hmem : F.pointAddr [1] ∈ regionCells F := ⟨[1], by decide, rfl⟩
    change (overlay σ₀ (regionCells F) _).cell (F.pointAddr [1]) = _
    rw [overlay_cell_of_mem σ₀ _ hmem]
    dsimp only
    rw [pointIndex?_pointAddr hnd (by decide)]
    exact congrArg (floatCell .fp32) reducer_result_1
  have hframe : ((finalizeContract .sum agent0 openEpoch F).effect σ₀).cell sentinelAddr =
      floatCell .fp32 (some 999) :=
    ((finalizeContract_sound .sum agent0 openEpoch F).frame hrun sentinel_not_mem_F).trans rfl
  exact ⟨_, hrun, h0, h1, hframe⟩

/-! ## Axiom and trust-assumption audits -/

#axiomsClean reduceContract_sound_witness
/--
info: Trust assumptions used by reduceContract_sound_witness:
  none
-/
#guard_msgs in #print_trust_assumptions reduceContract_sound_witness

#axiomsClean cumsumContract_sound_witness
/--
info: Trust assumptions used by cumsumContract_sound_witness:
  none
-/
#guard_msgs in #print_trust_assumptions cumsumContract_sound_witness

#axiomsClean atomicRMW_eq_witness
/--
info: Trust assumptions used by atomicRMW_eq_witness:
  none
-/
#guard_msgs in #print_trust_assumptions atomicRMW_eq_witness

#axiomsClean atomicRMW_eq_none_witness
/--
info: Trust assumptions used by atomicRMW_eq_none_witness:
  none
-/
#guard_msgs in #print_trust_assumptions atomicRMW_eq_none_witness

#axiomsClean add_comm_nat_witness
/--
info: Trust assumptions used by add_comm_nat_witness:
  none
-/
#guard_msgs in #print_trust_assumptions add_comm_nat_witness

#axiomsClean epoch_read_before_finalize_fails_witness
/--
info: Trust assumptions used by epoch_read_before_finalize_fails_witness:
  none
-/
#guard_msgs in #print_trust_assumptions epoch_read_before_finalize_fails_witness

#axiomsClean epoch_read_finalize_witness
/--
info: Trust assumptions used by epoch_read_finalize_witness:
  none
-/
#guard_msgs in #print_trust_assumptions epoch_read_finalize_witness

#axiomsClean epoch_finalize_idle_witness
/--
info: Trust assumptions used by epoch_finalize_idle_witness:
  none
-/
#guard_msgs in #print_trust_assumptions epoch_finalize_idle_witness

#axiomsClean finalizeContract_sound_witness
/--
info: Trust assumptions used by finalizeContract_sound_witness:
  none
-/
#guard_msgs in #print_trust_assumptions finalizeContract_sound_witness

end VeriTile.Tests.TileLang.A5SignWitnesses
