import bench.dist.tutorials.T04.Proofs.QuantFinalMemory
import bench.dist.tutorials.T04.Proofs.QuantSafety

/-!
Public client for VeriTile-2 issue #1374: every-schedule distributed final-memory
theorems for T04 K8 repaired (`_quant_kernel_fixed`, `T04:336` + row bound on
scale mask) and K9 as written (`_dequant_kernel`, `T04:375`), plus negative
controls for the original unrepaired K8 (`_quant_kernel`).

No floating-point values are claimed (owner decision c2 (a) / Q2 (b)): every
client theorem checks placement, uniform per-group / per-element input
dependency (via two-input differential equality and cross-CTA identical-group
equality), non-vacuity (`Completes`), and exterior frame preservation, with
zero numeric floating-point value assertions.
-/

namespace VeriTile.Tests.T04QuantFinalMemory

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T04
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.T04.Proofs.QuantSafety

private def concreteCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s _ _ v hne => DistState.cell_putCell_ne s hne v
  local_frame := fun s p v a => DistState.sameLocal_putCell s p v a
  commute := fun s _ _ u v hne => DistState.putCell_commute s hne u v

private def mkRegs (m : Nat) : RegFile
  | .int, [], "m" => some (Tile.scalar (m : Int))
  | _, _, _ => none

private def mkState (numRanks m : Nat) (mem : Addr → MemCell) : DistState where
  numRanks := numRanks
  cell := mem
  context := fun _ =>
    { regs := mkRegs m
      undef := fun _ _ => 0
      numPids := fun _ => 0 }

private theorem mkState_quantInit (numRanks rank gridSize m : Nat) (mem : Addr → MemCell) :
    QuantInit rank gridSize m (mkState numRanks m mem) := by
  intro _ _
  rfl

private theorem mkState_dequantInit (numRanks rank gridSize m : Nat) (mem : Addr → MemCell) :
    DequantInit rank gridSize m (mkState numRanks m mem) := by
  intro _ _
  rfl

private def noSymm : RegionName → Bool := fun _ => Bool.false

/-! ## 1. Repaired K8 (`_quant_kernel_fixed`) concrete multi-CTA fixture -/

private def k8Out : RegionName := ⟨"out"⟩
private def k8OutScale : RegionName := ⟨"out_scale"⟩
private def k8T : RegionName := ⟨"t"⟩

private theorem plain_k8Out : PlainRegion k8Out := by simp [PlainRegion, k8Out]
private theorem plain_k8OutScale : PlainRegion k8OutScale := by simp [PlainRegion, k8OutScale]
private theorem plain_k8T : PlainRegion k8T := by simp [PlainRegion, k8T]

/-- Input table for `m = 3, N = 4, G = 2, BM = 2` (2 CTAs: CTA 0 owns rows 0–1;
CTA 1 owns row 2 and masks tail row 3). Group `(r=2, g=0)` (`t[8..9]`, CTA 1)
mirrors group `(r=0, g=0)` (`t[0..1]`, CTA 0) to test cross-CTA uniformity of
`qE` and `qS`. Exterior sentinels use `.nat` cells (no floating-point values). -/
private def k8MemA (inp : Nat → MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k8OutScale, 6⟩ then MemCell.of .nat 999
  else if a = ⟨.global 0, k8Out, 12⟩ then MemCell.of .nat 777
  else if a = ⟨.global 1, k8Out, 0⟩ then MemCell.of .nat 555
  else if a = ⟨.global 0, k8T, 8⟩ then inp 0
  else if a = ⟨.global 0, k8T, 9⟩ then inp 1
  else if a.space = .global 0 ∧ a.region = k8T then inp a.offset
  else MemCell.of .nat 0

/-- Differential partner of `k8MemA`: differs ONLY in group `(r=1, g=0)`
(`t[4]` and `t[5]`), while matching `k8MemA` on every other group and exterior cell. -/
private def k8MemB (inp : Nat → MemCell) (alt4 alt5 : MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k8T, 4⟩ then alt4
  else if a = ⟨.global 0, k8T, 5⟩ then alt5
  else k8MemA inp a

private def k8InitA (inp : Nat → MemCell) : DistState :=
  mkState 2 3 (k8MemA inp)

private def k8InitB (inp : Nat → MemCell) (alt4 alt5 : MemCell) : DistState :=
  mkState 2 3 (k8MemB inp alt4 alt5)

private noncomputable def k8FixedConcreteLaunch (reach : ShmemReach) : Launch Unit :=
  quantFixedLaunch k8Out k8OutScale k8T 4 2 2 0 2 noSymm reach concreteCellWrites

/-- Repaired K8 on the 2-CTA, 3-row (`m = 3, N = 4, G = 2, BM = 2`) fixture:
unconditional `SoundLaunch` and existential `(qE, qS)` strictly before `∀ init`,
giving every-schedule `ImplementsAll`, `Completes`, and
`CanCompleteFromEveryPrefix` for arbitrary `reach`. -/
theorem k8_fixed_concrete_judgment (reach : ShmemReach) :
    SoundLaunch (k8FixedConcreteLaunch reach) ∧
    ∃ (qE : (Fin 2 → MemCell) → Fin 2 → MemCell) (qS : (Fin 2 → MemCell) → MemCell),
      ∀ init, QuantInit 0 2 3 init →
        ImplementsAll (k8FixedConcreteLaunch reach) init
          (QuantPost k8Out k8OutScale k8T 4 2 qE qS 3 (by decide) 0 init) ∧
        Completes (k8FixedConcreteLaunch reach) init ∧
        CanCompleteFromEveryPrefix (k8FixedConcreteLaunch reach) init := by
  have hs := quant_fixed_launch_sound k8Out k8OutScale k8T 4 2 2 0 2 noSymm reach concreteCellWrites
  have hfm := quant_fixed_launch_final_memory k8Out k8OutScale k8T 4 2 2 0 2 3
    noSymm reach concreteCellWrites
    (by decide) (by decide) ⟨2, rfl⟩ (by decide)
    plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
  exact ⟨hs, hfm⟩

private theorem k8_group_eq_AB (inp : Nat → MemCell) (alt4 alt5 : MemCell)
    {r g : Nat} (hg : g < 2) (hne : ¬ (r = 1 ∧ g = 0)) :
    groupInputCells (k8InitA inp) 0 k8T 4 2 r g =
      groupInputCells (k8InitB inp alt4 alt5) 0 k8T 4 2 r g := by
  funext l
  simp only [groupInputCells, k8InitA, k8InitB, mkState, k8MemB]
  have h4 : r * 4 + g * 2 + l.val ≠ 4 := by
    intro h; have := l.isLt; exact hne ⟨by omega, by omega⟩
  have h5 : r * 4 + g * 2 + l.val ≠ 5 := by
    intro h; have := l.isLt; exact hne ⟨by omega, by omega⟩
  have ha4 : (⟨.global 0, k8T, r * 4 + g * 2 + l.val⟩ : Addr) ≠ ⟨.global 0, k8T, 4⟩ := by
    intro heq; injection heq with _ _ hoff; exact h4 hoff
  have ha5 : (⟨.global 0, k8T, r * 4 + g * 2 + l.val⟩ : Addr) ≠ ⟨.global 0, k8T, 5⟩ := by
    intro heq; injection heq with _ _ hoff; exact h5 hoff
  simp [ha4, ha5]

private theorem k8_group_00_eq_20 (inp : Nat → MemCell) :
    groupInputCells (k8InitA inp) 0 k8T 4 2 0 0 =
      groupInputCells (k8InitA inp) 0 k8T 4 2 2 0 := by
  funext l
  fin_cases l <;> simp [groupInputCells, k8InitA, mkState, k8MemA, k8Out, k8OutScale, k8T]

/-- Placement, dependency, cross-CTA uniformity, non-vacuity, and frame checks
for repaired K8 (`m = 3, N = 4, G = 2, BM = 2`, arbitrary `inp, alt4, alt5 : MemCell`):
1. Complete runs exist from both `k8InitA inp` and `k8InitB inp alt4 alt5` (`Completes`).
2. Perturbing only group `(r=1, g=0)` leaves EVERY output cell and EVERY scale
   cell of all five unchanged groups literally equal across all complete runs
   `fA` and `fB`.
3. Within `k8InitA inp`, group `(r=0, g=0)` (CTA 0) and group `(r=2, g=0)`
   (CTA 1) share identical input cells, so their output cells and scale cells are
   literally equal across every complete run `fA`.
4. Inputs (`t[0]`, `t[8]`) and exterior cells (`out_scale[6]`, `out[12]`, remote
   rank `⟨.global 1, "out", 0⟩`) preserve their exact initial cells.
Zero numeric floating-point value assertions. -/
theorem k8_fixed_concrete_dependency_and_frame (reach : ShmemReach)
    (inp : Nat → MemCell) (alt4 alt5 : MemCell) :
    let l := k8FixedConcreteLaunch reach
    let initA := k8InitA inp
    let initB := k8InitB inp alt4 alt5
    (∃ schedA fA, Run l (l.initial initA) schedA fA ∧ Complete fA) ∧
    (∃ schedB fB, Run l (l.initial initB) schedB fB ∧ Complete fB) ∧
    (∀ schedA fA schedB fB,
      Run l (l.initial initA) schedA fA → Complete fA →
      Run l (l.initial initB) schedB fB → Complete fB →
      -- Two-input differential dependency: all 5 unchanged groups have identical outputs
      fA.mem.cell ⟨.global 0, k8Out, 0⟩ = fB.mem.cell ⟨.global 0, k8Out, 0⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 1⟩ = fB.mem.cell ⟨.global 0, k8Out, 1⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 2⟩ = fB.mem.cell ⟨.global 0, k8Out, 2⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 3⟩ = fB.mem.cell ⟨.global 0, k8Out, 3⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 6⟩ = fB.mem.cell ⟨.global 0, k8Out, 6⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 7⟩ = fB.mem.cell ⟨.global 0, k8Out, 7⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 8⟩ = fB.mem.cell ⟨.global 0, k8Out, 8⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 9⟩ = fB.mem.cell ⟨.global 0, k8Out, 9⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 10⟩ = fB.mem.cell ⟨.global 0, k8Out, 10⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 11⟩ = fB.mem.cell ⟨.global 0, k8Out, 11⟩ ∧
      -- Two-input differential dependency: all 5 unchanged groups have identical scales
      fA.mem.cell ⟨.global 0, k8OutScale, 0⟩ = fB.mem.cell ⟨.global 0, k8OutScale, 0⟩ ∧
      fA.mem.cell ⟨.global 0, k8OutScale, 1⟩ = fB.mem.cell ⟨.global 0, k8OutScale, 1⟩ ∧
      fA.mem.cell ⟨.global 0, k8OutScale, 3⟩ = fB.mem.cell ⟨.global 0, k8OutScale, 3⟩ ∧
      fA.mem.cell ⟨.global 0, k8OutScale, 4⟩ = fB.mem.cell ⟨.global 0, k8OutScale, 4⟩ ∧
      fA.mem.cell ⟨.global 0, k8OutScale, 5⟩ = fB.mem.cell ⟨.global 0, k8OutScale, 5⟩ ∧
      -- Cross-CTA uniformity: identical input groups (CTA 0 row 0 group 0 vs CTA 1 row 2 group 0)
      fA.mem.cell ⟨.global 0, k8Out, 0⟩ = fA.mem.cell ⟨.global 0, k8Out, 8⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 1⟩ = fA.mem.cell ⟨.global 0, k8Out, 9⟩ ∧
      fA.mem.cell ⟨.global 0, k8OutScale, 0⟩ = fA.mem.cell ⟨.global 0, k8OutScale, 4⟩ ∧
      -- Inputs preserved
      fA.mem.cell ⟨.global 0, k8T, 0⟩ = initA.cell ⟨.global 0, k8T, 0⟩ ∧
      fA.mem.cell ⟨.global 0, k8T, 8⟩ = initA.cell ⟨.global 0, k8T, 8⟩ ∧
      -- Exterior sentinels preserved (including `out_scale[6]`, which original K8 clobbers!)
      fA.mem.cell ⟨.global 0, k8OutScale, 6⟩ = initA.cell ⟨.global 0, k8OutScale, 6⟩ ∧
      fA.mem.cell ⟨.global 0, k8Out, 12⟩ = initA.cell ⟨.global 0, k8Out, 12⟩ ∧
      fA.mem.cell ⟨.global 1, k8Out, 0⟩ = initA.cell ⟨.global 1, k8Out, 0⟩) := by
  obtain ⟨_, qE, qS, hAll⟩ := k8_fixed_concrete_judgment reach
  have hA := hAll (k8InitA inp) (mkState_quantInit 2 0 2 3 (k8MemA inp))
  have hB := hAll (k8InitB inp alt4 alt5) (mkState_quantInit 2 0 2 3 (k8MemB inp alt4 alt5))
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hA.2.1
    exact ⟨sched, f, hrun, hc⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hB.2.1
    exact ⟨sched, f, hrun, hc⟩
  · intro schedA fA schedB fB hrunA hcA hrunB hcB
    obtain ⟨hOutA, hScA, hFrameA⟩ := hA.1.2 schedA fA hrunA hcA
    obtain ⟨hOutB, hScB, _⟩ := hB.1.2 schedB fB hrunB hcB
    have hOutEq : ∀ r (hr : r < 3) c (hc : c < 4), ¬ (r = 1 ∧ c / 2 = 0) →
        fA.mem.cell ⟨.global 0, k8Out, r * 4 + c⟩ = fB.mem.cell ⟨.global 0, k8Out, r * 4 + c⟩ := by
      intro r hr c hc hne
      rw [hOutA r hr c hc, hOutB r hr c hc, k8_group_eq_AB inp alt4 alt5 (by omega) hne]
    have hScEq : ∀ r (hr : r < 3) g (hg : g < 2), ¬ (r = 1 ∧ g = 0) →
        fA.mem.cell ⟨.global 0, k8OutScale, r * 2 + g⟩ = fB.mem.cell ⟨.global 0, k8OutScale, r * 2 + g⟩ := by
      intro r hr g hg hne
      rw [hScA r hr g hg, hScB r hr g hg, k8_group_eq_AB inp alt4 alt5 hg hne]
    refine ⟨
      hOutEq 0 (by decide) 0 (by decide) (by decide),
      hOutEq 0 (by decide) 1 (by decide) (by decide),
      hOutEq 0 (by decide) 2 (by decide) (by decide),
      hOutEq 0 (by decide) 3 (by decide) (by decide),
      hOutEq 1 (by decide) 2 (by decide) (by decide),
      hOutEq 1 (by decide) 3 (by decide) (by decide),
      hOutEq 2 (by decide) 0 (by decide) (by decide),
      hOutEq 2 (by decide) 1 (by decide) (by decide),
      hOutEq 2 (by decide) 2 (by decide) (by decide),
      hOutEq 2 (by decide) 3 (by decide) (by decide),
      hScEq 0 (by decide) 0 (by decide) (by decide),
      hScEq 0 (by decide) 1 (by decide) (by decide),
      hScEq 1 (by decide) 1 (by decide) (by decide),
      hScEq 2 (by decide) 0 (by decide) (by decide),
      hScEq 2 (by decide) 1 (by decide) (by decide),
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · have h0 := hOutA 0 (by decide) 0 (by decide)
      have h8 := hOutA 2 (by decide) 0 (by decide)
      rw [h0, h8, k8_group_00_eq_20 inp]
    · have h1 := hOutA 0 (by decide) 1 (by decide)
      have h9 := hOutA 2 (by decide) 1 (by decide)
      rw [h1, h9, k8_group_00_eq_20 inp]
    · have h0 := hScA 0 (by decide) 0 (by decide)
      have h4 := hScA 2 (by decide) 0 (by decide)
      rw [h0, h4, k8_group_00_eq_20 inp]
    · exact hFrameA ⟨.global 0, k8T, 0⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    · exact hFrameA ⟨.global 0, k8T, 8⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    · exact hFrameA ⟨.global 0, k8OutScale, 6⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
        (fun r hr g hg heq => by injection heq with _ _ hoff; omega)
    · exact hFrameA ⟨.global 0, k8Out, 12⟩
        (fun r hr c hc heq => by injection heq with _ _ hoff; omega)
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    · exact hFrameA ⟨.global 1, k8Out, 0⟩
        (fun _ _ _ _ heq => by injection heq with hspace _ _; exact absurd hspace (by decide))
        (fun _ _ _ _ heq => by injection heq with hspace _ _; exact absurd hspace (by decide))

/-! ## 2. Original unrepaired K8 (`_quant_kernel`) negative controls -/

private noncomputable def k8PinnedConcreteLaunch (reach : ShmemReach) : Launch Unit :=
  quantPinnedLaunch k8Out k8OutScale k8T 4 2 2 0 2 noSymm reach concreteCellWrites

/-- On the exact same `m = 3, N = 4, G = 2, BM = 2` fixture `k8InitA inp` (where
repaired K8 preserves `out_scale[6]`), the pinned unrepaired K8 launch admits a
complete run that changes `out_scale[6]` (`f.mem.cell ≠ init.cell`), fails
`ImplementsAll` on `k8InitA inp` for every `(qE, qS)`, and refutes the headline
`∃ qE qS, ∀ init, QuantInit ... → ImplementsAll ...` statement. -/
theorem k8_pinned_concrete_not_implementsAll (reach : ShmemReach) (inp : Nat → MemCell) :
    let l := k8PinnedConcreteLaunch reach
    let init := k8InitA inp
    (∃ sched f,
      Run l (l.initial init) sched f ∧
      Complete f ∧
      f.mem.cell ⟨.global 0, k8OutScale, 6⟩ ≠ init.cell ⟨.global 0, k8OutScale, 6⟩) ∧
    (∀ (qE : (Fin 2 → MemCell) → Fin 2 → MemCell) (qS : (Fin 2 → MemCell) → MemCell),
      ¬ ImplementsAll l init
          (QuantPost k8Out k8OutScale k8T 4 2 qE qS 3 (by decide) 0 init)) ∧
    ¬ ∃ (qE : (Fin 2 → MemCell) → Fin 2 → MemCell) (qS : (Fin 2 → MemCell) → MemCell),
      ∀ s, QuantInit 0 2 3 s →
        ImplementsAll l s (QuantPost k8Out k8OutScale k8T 4 2 qE qS 3 (by decide) 0 s) := by
  have hExt : ((k8InitA inp).cell ⟨.global 0, k8OutScale, 3 * (4 / 2)⟩).readAs .real = none := by
    simp [k8InitA, mkState, k8MemA, MemCell.readAs, MemCell.of]
  refine ⟨?_, ?_, ?_⟩
  · simpa [k8PinnedConcreteLaunch] using
      quant_pinned_launch_clobbers_oob k8Out k8OutScale k8T 4 2 2 0 2 3
        noSymm reach concreteCellWrites (k8InitA inp)
        (by decide) (by decide) (by decide) (by decide) (by decide)
        plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
        (mkState_quantInit 2 0 2 3 (k8MemA inp)) hExt
  · exact quant_pinned_launch_state_not_implementsAll k8Out k8OutScale k8T 4 2 2 0 2 3
      noSymm reach concreteCellWrites (k8InitA inp)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
      (mkState_quantInit 2 0 2 3 (k8MemA inp)) hExt
  · exact quant_pinned_launch_not_implementsAll k8Out k8OutScale k8T 4 2 2 0 2 3
      noSymm reach concreteCellWrites
      (by decide) (by decide) (by decide) (by decide) (by decide)
      plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)

/-! ## 3. Host-constants K8 comparison (`BM = 16, FP8_GSIZE = 128, m = 17, N = 256`) -/

private def k8HostM17Mem (inp : Nat → MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k8OutScale, 34⟩ then MemCell.of .nat 999
  else if a.space = .global 0 ∧ a.region = k8T then inp a.offset
  else MemCell.of .nat 0

private def k8HostM17State (inp : Nat → MemCell) : DistState :=
  mkState 1 17 (k8HostM17Mem inp)

/-- Host-constants (`T04:410–420`: `BM = 16, FP8_GSIZE = 128`) instantiation for
`m = 17, N = 256` (`grid = (2,)`): repaired K8 satisfies the headline
`∃ qE qS, ∀ init, QuantInit ... → ImplementsAll ∧ Completes ∧ CanCompleteFromEveryPrefix`
theorem and preserves exterior cell `out_scale[34]` on every complete schedule,
whereas pinned unrepaired K8 changes `out_scale[34]`, refutes `ImplementsAll`
for every `(qE, qS)`, and violates `AccessesWithin` on CTA 1. -/
theorem k8_host_m17_fixed_vs_pinned (reach : ShmemReach) (inp : Nat → MemCell) :
    let lFixed := quantFixedLaunch k8Out k8OutScale k8T 256 128 16 0 ((17 + 16 - 1) / 16)
      noSymm reach concreteCellWrites
    let lPinned := quantPinnedLaunch k8Out k8OutScale k8T 256 128 16 0 ((17 + 16 - 1) / 16)
      noSymm reach concreteCellWrites
    let init := k8HostM17State inp
    (∃ (qE : (Fin 128 → MemCell) → Fin 128 → MemCell) (qS : (Fin 128 → MemCell) → MemCell),
      ∀ s, QuantInit 0 ((17 + 16 - 1) / 16) 17 s →
        ImplementsAll lFixed s (QuantPost k8Out k8OutScale k8T 256 128 qE qS 17 (by decide) 0 s) ∧
        Completes lFixed s ∧
        CanCompleteFromEveryPrefix lFixed s) ∧
    (∀ sched f, Run lFixed (lFixed.initial init) sched f → Complete f →
      f.mem.cell ⟨.global 0, k8OutScale, 34⟩ = init.cell ⟨.global 0, k8OutScale, 34⟩) ∧
    (∃ sched f, Run lPinned (lPinned.initial init) sched f ∧ Complete f ∧
      f.mem.cell ⟨.global 0, k8OutScale, 34⟩ ≠ init.cell ⟨.global 0, k8OutScale, 34⟩) ∧
    (¬ ∃ (qE : (Fin 128 → MemCell) → Fin 128 → MemCell) (qS : (Fin 128 → MemCell) → MemCell),
      ∀ s, QuantInit 0 ((17 + 16 - 1) / 16) 17 s →
        ImplementsAll lPinned s (QuantPost k8Out k8OutScale k8T 256 128 qE qS 17 (by decide) 0 s)) ∧
    ¬ AccessesWithin (k8Ok k8Out k8OutScale k8T 256 128 17)
        (_quant_kernel k8Out k8OutScale k8T 256 128 16).toAlgKernel.body
        (init.view (gridAgent 0 1)) := by
  have hFixed := quant_fixed_host_launch_final_memory k8Out k8OutScale k8T 256 0 17
    noSymm reach concreteCellWrites
    ⟨2, rfl⟩ plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
  have hExt : ((k8HostM17State inp).cell ⟨.global 0, k8OutScale, 17 * (256 / 128)⟩).readAs .real = none := by
    simp [k8HostM17State, mkState, k8HostM17Mem, MemCell.readAs, MemCell.of]
  have hPinnedClob :
      ∃ sched f,
        Run (quantPinnedLaunch k8Out k8OutScale k8T 256 128 16 0 ((17 + 16 - 1) / 16)
              noSymm reach concreteCellWrites)
            ((quantPinnedLaunch k8Out k8OutScale k8T 256 128 16 0 ((17 + 16 - 1) / 16)
              noSymm reach concreteCellWrites).initial (k8HostM17State inp)) sched f ∧
        Complete f ∧
        f.mem.cell ⟨.global 0, k8OutScale, 34⟩ ≠ (k8HostM17State inp).cell ⟨.global 0, k8OutScale, 34⟩ := by
    simpa using quant_pinned_launch_clobbers_oob k8Out k8OutScale k8T 256 128 16 0
      ((17 + 16 - 1) / 16) 17 noSymm reach concreteCellWrites (k8HostM17State inp)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
      (mkState_quantInit 1 0 ((17 + 16 - 1) / 16) 17 (k8HostM17Mem inp)) hExt
  have hPinnedNot := quant_pinned_launch_not_implementsAll k8Out k8OutScale k8T 256 128 16 0
    ((17 + 16 - 1) / 16) 17 noSymm reach concreteCellWrites
    (by decide) (by decide) (by decide) (by decide) (by decide)
    plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
  have hNotSafe := quant_not_memory_safe k8Out k8OutScale k8T 256 128 16 17
    ((k8HostM17State inp).view (gridAgent 0 1)) rfl rfl
    (by decide) (by decide) (by decide) (by decide) (by decide)
  refine ⟨hFixed, ?_, hPinnedClob, hPinnedNot, hNotSafe⟩
  obtain ⟨qE, qS, hAll⟩ := hFixed
  have hInit := (hAll (k8HostM17State inp) (mkState_quantInit 1 0 ((17 + 16 - 1) / 16) 17 (k8HostM17Mem inp))).1
  intro sched f hrun hc
  exact (hInit.2 sched f hrun hc).2.2 ⟨.global 0, k8OutScale, 34⟩
    (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    (fun r hr g hg heq => by injection heq with _ _ hoff; omega)

/-! ## 4. K9 (`_dequant_kernel` as written) concrete multi-CTA fixture -/

private def k9Out : RegionName := ⟨"out"⟩
private def k9Input : RegionName := ⟨"input"⟩
private def k9Scales : RegionName := ⟨"scales"⟩

private theorem plain_k9Out : PlainRegion k9Out := by simp [PlainRegion, k9Out]
private theorem plain_k9Input : PlainRegion k9Input := by simp [PlainRegion, k9Input]
private theorem plain_k9Scales : PlainRegion k9Scales := by simp [PlainRegion, k9Scales]

/-- Input + scale fixture for K9 (`m = 3, N = 4, G = 2, BM = 2`, 2 CTAs).
Element `(r=2, c=0)` (`input[8]`, `scales[4]`, CTA 1) mirrors `(r=0, c=0)`
(`input[0]`, `scales[0]`, CTA 0) to check cross-CTA uniformity of `dq`. -/
private def k9MemA (inp sc : Nat → MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k9Out, 12⟩ then MemCell.of .nat 777
  else if a = ⟨.global 0, k9Scales, 6⟩ then MemCell.of .nat 999
  else if a = ⟨.global 1, k9Out, 0⟩ then MemCell.of .nat 555
  else if a = ⟨.global 0, k9Input, 8⟩ then inp 0
  else if a = ⟨.global 0, k9Scales, 4⟩ then sc 0
  else if a.space = .global 0 ∧ a.region = k9Input then inp a.offset
  else if a.space = .global 0 ∧ a.region = k9Scales then sc a.offset
  else MemCell.of .nat 0

/-- Differential partner of `k9MemA`: differs ONLY in group `(r=1, g=0)`
(`input[4]`, `input[5]`, `scales[2]`), while matching `k9MemA` everywhere else. -/
private def k9MemB (inp sc : Nat → MemCell) (altIn4 altIn5 altSc2 : MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k9Input, 4⟩ then altIn4
  else if a = ⟨.global 0, k9Input, 5⟩ then altIn5
  else if a = ⟨.global 0, k9Scales, 2⟩ then altSc2
  else k9MemA inp sc a

private def k9InitA (inp sc : Nat → MemCell) : DistState :=
  mkState 2 3 (k9MemA inp sc)

private def k9InitB (inp sc : Nat → MemCell) (altIn4 altIn5 altSc2 : MemCell) : DistState :=
  mkState 2 3 (k9MemB inp sc altIn4 altIn5 altSc2)

private noncomputable def k9ConcreteLaunch (reach : ShmemReach) : Launch Unit :=
  dequantLaunch k9Out k9Input k9Scales 4 2 2 0 2 noSymm reach concreteCellWrites

/-- K9 (`_dequant_kernel` as written) on the 2-CTA, 3-row (`m = 3, N = 4, G = 2, BM = 2`)
fixture: unconditional `SoundLaunch` and existential `dq` strictly before `∀ init`,
giving every-schedule `ImplementsAll`, `Completes`, and
`CanCompleteFromEveryPrefix` for arbitrary `reach`. -/
theorem k9_concrete_judgment (reach : ShmemReach) :
    SoundLaunch (k9ConcreteLaunch reach) ∧
    ∃ (dq : MemCell → MemCell → MemCell),
      ∀ init, DequantInit 0 2 3 init →
        ImplementsAll (k9ConcreteLaunch reach) init
          (DequantPost k9Out k9Input k9Scales 4 2 dq 3 0 init) ∧
        Completes (k9ConcreteLaunch reach) init ∧
        CanCompleteFromEveryPrefix (k9ConcreteLaunch reach) init := by
  have hs := dequant_launch_sound k9Out k9Input k9Scales 4 2 2 0 2 noSymm reach concreteCellWrites
  have hfm := dequant_launch_final_memory k9Out k9Input k9Scales 4 2 2 0 2 3
    noSymm reach concreteCellWrites
    (by decide) (by decide) ⟨2, rfl⟩ (by decide)
    plain_k9Out plain_k9Input plain_k9Scales (by decide) (by decide)
  exact ⟨hs, hfm⟩

/-- Placement, dependency, cross-CTA uniformity, non-vacuity, and frame checks
for K9 (`_dequant_kernel` as written, `m = 3, N = 4, G = 2, BM = 2`):
1. Complete runs exist from both `k9InitA` and `k9InitB` (`Completes`).
2. Perturbing only group `(r=1, g=0)` (`input[4..5]` and `scales[2]`) leaves all
   10 unaffected output cells (`out[0..3]`, `out[6..11]`) literally equal across
   every pair of complete runs `fA`, `fB`.
3. Within `k9InitA`, CTA 0 element `(r=0, c=0)` and CTA 1 element `(r=2, c=0)`
   share identical input and scale cells, so `fA.mem.cell out[0] = fA.mem.cell out[8]`.
4. Inputs, scales, and exterior sentinels (`out[12]`, `scales[6]`, remote rank
   `⟨.global 1, "out", 0⟩`) preserve their exact initial cells.
Zero numeric floating-point value assertions. -/
theorem k9_concrete_dependency_and_frame (reach : ShmemReach)
    (inp sc : Nat → MemCell) (altIn4 altIn5 altSc2 : MemCell) :
    let l := k9ConcreteLaunch reach
    let initA := k9InitA inp sc
    let initB := k9InitB inp sc altIn4 altIn5 altSc2
    (∃ schedA fA, Run l (l.initial initA) schedA fA ∧ Complete fA) ∧
    (∃ schedB fB, Run l (l.initial initB) schedB fB ∧ Complete fB) ∧
    (∀ schedA fA schedB fB,
      Run l (l.initial initA) schedA fA → Complete fA →
      Run l (l.initial initB) schedB fB → Complete fB →
      -- Two-input differential dependency: all 10 unaffected output cells are literally equal
      fA.mem.cell ⟨.global 0, k9Out, 0⟩ = fB.mem.cell ⟨.global 0, k9Out, 0⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 1⟩ = fB.mem.cell ⟨.global 0, k9Out, 1⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 2⟩ = fB.mem.cell ⟨.global 0, k9Out, 2⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 3⟩ = fB.mem.cell ⟨.global 0, k9Out, 3⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 6⟩ = fB.mem.cell ⟨.global 0, k9Out, 6⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 7⟩ = fB.mem.cell ⟨.global 0, k9Out, 7⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 8⟩ = fB.mem.cell ⟨.global 0, k9Out, 8⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 9⟩ = fB.mem.cell ⟨.global 0, k9Out, 9⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 10⟩ = fB.mem.cell ⟨.global 0, k9Out, 10⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 11⟩ = fB.mem.cell ⟨.global 0, k9Out, 11⟩ ∧
      -- Cross-CTA uniformity: (r=0, c=0) and (r=2, c=0) share identical (input, scale)
      fA.mem.cell ⟨.global 0, k9Out, 0⟩ = fA.mem.cell ⟨.global 0, k9Out, 8⟩ ∧
      -- Inputs & scales preserved
      fA.mem.cell ⟨.global 0, k9Input, 0⟩ = initA.cell ⟨.global 0, k9Input, 0⟩ ∧
      fA.mem.cell ⟨.global 0, k9Scales, 4⟩ = initA.cell ⟨.global 0, k9Scales, 4⟩ ∧
      -- Exterior sentinels preserved
      fA.mem.cell ⟨.global 0, k9Out, 12⟩ = initA.cell ⟨.global 0, k9Out, 12⟩ ∧
      fA.mem.cell ⟨.global 0, k9Scales, 6⟩ = initA.cell ⟨.global 0, k9Scales, 6⟩ ∧
      fA.mem.cell ⟨.global 1, k9Out, 0⟩ = initA.cell ⟨.global 1, k9Out, 0⟩) := by
  obtain ⟨_, dq, hAll⟩ := k9_concrete_judgment reach
  have hA := hAll (k9InitA inp sc) (mkState_dequantInit 2 0 2 3 (k9MemA inp sc))
  have hB := hAll (k9InitB inp sc altIn4 altIn5 altSc2)
    (mkState_dequantInit 2 0 2 3 (k9MemB inp sc altIn4 altIn5 altSc2))
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hA.2.1
    exact ⟨sched, f, hrun, hc⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hB.2.1
    exact ⟨sched, f, hrun, hc⟩
  · intro schedA fA schedB fB hrunA hcA hrunB hcB
    obtain ⟨hOutA, hFrameA⟩ := hA.1.2 schedA fA hrunA hcA
    obtain ⟨hOutB, _⟩ := hB.1.2 schedB fB hrunB hcB
    have hOutEq : ∀ r (hr : r < 3) c (hc : c < 4), ¬ (r = 1 ∧ c / 2 = 0) →
        fA.mem.cell ⟨.global 0, k9Out, r * 4 + c⟩ = fB.mem.cell ⟨.global 0, k9Out, r * 4 + c⟩ := by
      intro r hr c hc hne
      rw [hOutA r hr c hc, hOutB r hr c hc]
      have hInNe4 : r * 4 + c ≠ 4 := by intro h; exact hne ⟨by omega, by omega⟩
      have hInNe5 : r * 4 + c ≠ 5 := by intro h; exact hne ⟨by omega, by omega⟩
      have hScNe2 : r * 2 + c / 2 ≠ 2 := by intro h; exact hne ⟨by omega, by omega⟩
      simp [k9InitA, k9InitB, mkState, k9MemB, k9Input, k9Scales, hInNe4, hInNe5, hScNe2]
    refine ⟨
      hOutEq 0 (by decide) 0 (by decide) (by decide),
      hOutEq 0 (by decide) 1 (by decide) (by decide),
      hOutEq 0 (by decide) 2 (by decide) (by decide),
      hOutEq 0 (by decide) 3 (by decide) (by decide),
      hOutEq 1 (by decide) 2 (by decide) (by decide),
      hOutEq 1 (by decide) 3 (by decide) (by decide),
      hOutEq 2 (by decide) 0 (by decide) (by decide),
      hOutEq 2 (by decide) 1 (by decide) (by decide),
      hOutEq 2 (by decide) 2 (by decide) (by decide),
      hOutEq 2 (by decide) 3 (by decide) (by decide),
      ?_, ?_, ?_, ?_, ?_, ?_⟩
    · have h0 := hOutA 0 (by decide) 0 (by decide)
      have h8 := hOutA 2 (by decide) 0 (by decide)
      have hInEq : (k9InitA inp sc).cell ⟨.global 0, k9Input, 0⟩ =
          (k9InitA inp sc).cell ⟨.global 0, k9Input, 8⟩ := by
        simp [k9InitA, mkState, k9MemA, k9Out, k9Input, k9Scales]
      have hScEq : (k9InitA inp sc).cell ⟨.global 0, k9Scales, 0⟩ =
          (k9InitA inp sc).cell ⟨.global 0, k9Scales, 4⟩ := by
        simp [k9InitA, mkState, k9MemA, k9Out, k9Input, k9Scales]
      rw [h0, h8, hInEq, hScEq]
    · exact hFrameA ⟨.global 0, k9Input, 0⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    · exact hFrameA ⟨.global 0, k9Scales, 4⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    · exact hFrameA ⟨.global 0, k9Out, 12⟩
        (fun r hr c hc heq => by injection heq with _ _ hoff; omega)
    · exact hFrameA ⟨.global 0, k9Scales, 6⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    · exact hFrameA ⟨.global 1, k9Out, 0⟩
        (fun _ _ _ _ heq => by injection heq with hspace _ _; exact absurd hspace (by decide))

/-! ## 5. Host-constants K9 instantiation (`BM = 16, FP8_GSIZE = 128, m = 17, N = 256`) -/

private def k9HostM17MemA (inp sc : Nat → MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k9Out, 4352⟩ then MemCell.of .nat 777
  else if a.space = .global 0 ∧ a.region = k9Input then inp a.offset
  else if a.space = .global 0 ∧ a.region = k9Scales then sc a.offset
  else MemCell.of .nat 0

private def k9HostM17MemB (inp sc : Nat → MemCell) (altIn0 : MemCell) (a : Addr) : MemCell :=
  if a = ⟨.global 0, k9Input, 0⟩ then altIn0
  else k9HostM17MemA inp sc a

private def k9HostM17StateA (inp sc : Nat → MemCell) : DistState :=
  mkState 1 17 (k9HostM17MemA inp sc)

private def k9HostM17StateB (inp sc : Nat → MemCell) (altIn0 : MemCell) : DistState :=
  mkState 1 17 (k9HostM17MemB inp sc altIn0)

/-- Host-constants (`T04:423–428`: `BM = 16, FP8_GSIZE = 128`) instantiation for
K9 at `m = 17, N = 256` (`grid = (2,)`): proves the headline existential
`dequant_host_launch_final_memory` judgment, non-vacuity (`Completes`),
two-input differential equality on CTA 1's output cell `(row 16, col 128) = offset 4224`
when only CTA 0's `input[0]` is perturbed, and exterior frame preservation at
`out[4352]` (one past `17 * 256`). Zero numeric floating-point value assertions. -/
theorem k9_host_m17_dependency_and_frame (reach : ShmemReach)
    (inp sc : Nat → MemCell) (altIn0 : MemCell) :
    let l := dequantLaunch k9Out k9Input k9Scales 256 128 16 0 ((17 + 16 - 1) / 16)
      noSymm reach concreteCellWrites
    let initA := k9HostM17StateA inp sc
    let initB := k9HostM17StateB inp sc altIn0
    (∃ (dq : MemCell → MemCell → MemCell),
      ∀ s, DequantInit 0 ((17 + 16 - 1) / 16) 17 s →
        ImplementsAll l s (DequantPost k9Out k9Input k9Scales 256 128 dq 17 0 s) ∧
        Completes l s ∧
        CanCompleteFromEveryPrefix l s) ∧
    (∃ schedA fA, Run l (l.initial initA) schedA fA ∧ Complete fA) ∧
    (∃ schedB fB, Run l (l.initial initB) schedB fB ∧ Complete fB) ∧
    (∀ schedA fA schedB fB,
      Run l (l.initial initA) schedA fA → Complete fA →
      Run l (l.initial initB) schedB fB → Complete fB →
      fA.mem.cell ⟨.global 0, k9Out, 4224⟩ = fB.mem.cell ⟨.global 0, k9Out, 4224⟩ ∧
      fA.mem.cell ⟨.global 0, k9Out, 4352⟩ = initA.cell ⟨.global 0, k9Out, 4352⟩) := by
  have hfm := dequant_host_launch_final_memory k9Out k9Input k9Scales 256 0 17
    noSymm reach concreteCellWrites
    ⟨2, rfl⟩ plain_k9Out plain_k9Input plain_k9Scales (by decide) (by decide)
  obtain ⟨dq, hAll⟩ := hfm
  have hA := hAll (k9HostM17StateA inp sc)
    (mkState_dequantInit 1 0 ((17 + 16 - 1) / 16) 17 (k9HostM17MemA inp sc))
  have hB := hAll (k9HostM17StateB inp sc altIn0)
    (mkState_dequantInit 1 0 ((17 + 16 - 1) / 16) 17 (k9HostM17MemB inp sc altIn0))
  refine ⟨⟨dq, hAll⟩, ?_, ?_, ?_⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hA.2.1
    exact ⟨sched, f, hrun, hc⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hB.2.1
    exact ⟨sched, f, hrun, hc⟩
  · intro schedA fA schedB fB hrunA hcA hrunB hcB
    obtain ⟨hOutA, hFrameA⟩ := hA.1.2 schedA fA hrunA hcA
    obtain ⟨hOutB, _⟩ := hB.1.2 schedB fB hrunB hcB
    constructor
    · have h1 := hOutA 16 (by decide) 128 (by decide)
      have h2 := hOutB 16 (by decide) 128 (by decide)
      rw [show 16 * 256 + 128 = 4224 from rfl, show 16 * (256 / 128) + 128 / 128 = 33 from rfl] at h1 h2
      rw [h1, h2]
      simp [k9HostM17StateA, k9HostM17StateB, mkState, k9HostM17MemB, k9Input, k9Scales]
    · exact hFrameA ⟨.global 0, k9Out, 4352⟩
        (fun r hr c hc heq => by injection heq with _ _ hoff; omega)

/-! ## Axiom & Trust Audits on All Client Theorems -/

#axiomsClean k8_fixed_concrete_judgment
#axiomsClean k8_fixed_concrete_dependency_and_frame
#axiomsClean k8_pinned_concrete_not_implementsAll
#axiomsClean k8_host_m17_fixed_vs_pinned
#axiomsClean k9_concrete_judgment
#axiomsClean k9_concrete_dependency_and_frame
#axiomsClean k9_host_m17_dependency_and_frame

#print_trust_assumptions k8_fixed_concrete_judgment
#print_trust_assumptions k8_fixed_concrete_dependency_and_frame
#print_trust_assumptions k8_pinned_concrete_not_implementsAll
#print_trust_assumptions k8_host_m17_fixed_vs_pinned
#print_trust_assumptions k9_concrete_judgment
#print_trust_assumptions k9_concrete_dependency_and_frame
#print_trust_assumptions k9_host_m17_dependency_and_frame

end VeriTile.Tests.T04QuantFinalMemory
