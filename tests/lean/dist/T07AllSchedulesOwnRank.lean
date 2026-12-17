import bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank
import bench.dist.tutorials.T02.Correct
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! External public client instantiating T07's `ownRank` companion theorems
(`bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank`, issue `#1794`), sitting beside the
unchanged signed `.global` client `tests/lean/dist/T07AllSchedules.lean`. Zero `open private`.

Exercises all four `ownRank` companion theorems on concrete non-vacuous inputs:
1. Multi-node `2 × 2` (4-rank) persistent AllGather-GEMM with 2 turns/CTA (`sms = 2`),
   multi-K-block partial K tail (`K = 65, BK = 64`), nonzero `C` sentinel `73`, non-local `A`
   sentinel `16`, exterior `"sentinel"` `= 97`, and all four writer paths including 2-hop relay
   (`PE 0 → PE 2 → PE 3`):
   - `multiNode_launchOwnRank_reach`: `(launchOwnRank multiNodeShape writer).reach = .ownRank`,
   - `multiNode_implementsAll_ownRank`: `ImplementsAll` against signed S7.1 `allGatherGemm`,
   - `multiNode_completes_ownRank`: `Completes`, plus concrete completed race-free run reading
     `C[3][0, 0] = 260` (relayed `PE 0 → PE 2 → PE 3`, overwriting `73`), `C[0][128, 0] = 66`
     (intra-node `PE 1 → PE 0`, overwriting `73`), and exterior frame `"sentinel" = 97`,
   - `multiNode_canComplete_ownRank`: `CanCompleteFromEveryPrefix` (zero premise, trust `none`),
   - `multiNode_exterior_frame_ownRank`: exterior frame preservation (`"sentinel" = 97` and `B`)
     across every finite run (zero premise, trust `none`),
   - `multiNode_relay_hb_0_to_3_ownRank`: both own-rank relay HB legs on `PE 0 → PE 2 → PE 3`.
2. Single-node `1 × 2` (2-rank) straddling-tile geometry (`rows = 129, BM = 128`, `K = 64`),
   zero premise (`straddle_no_relay` discharges `RelayStreamOrder` vacuously):
   - `straddle_implementsAll_ownRank`: `ImplementsAll` against signed S7.1 `allGatherGemm`,
   - `straddle_completes_ownRank`: `Completes`, plus concrete completed race-free run reading
     `C[0][129, 0] = 65` and `C[1][0, 0] = 128` (overwriting `73`) and exterior `"sentinel" = 97`,
   - `straddle_canComplete_ownRank`: `CanCompleteFromEveryPrefix` (zero premise, trust `none`).
3. Missing-wait negative client (`multiNode_skipWait_fails_ownRank`): on `skipWaitLaunchOwnRank`
   (`reach = .ownRank`), concrete completed schedule where K17 CTA `(dst = 0, pid = 1)` skips its
   turn-0 `source_pe` wait, reads non-local `A` sentinel `16`, and writes `C[0][128, 0] = 1040 ≠ 66`
   (differing from both `expectedC` and signed S7.1 `allGatherGemm`, zero premise, trust `none`). -/

namespace VeriTile.Tests.T07AllSchedulesOwnRank
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.AllSchedulesOwnRank
open VeriTile.Bench.T07.RelayOrder

noncomputable section

private abbrev writer : CellWrites := VeriTile.Bench.T02.RouteB.Example.writer

/-- 2-node × 2-PE (4-rank) persistent multi-turn, multi-K-block geometry with partial K tail. -/
def multiNodeShape : GlobalShape where
  n := 2
  l := 2
  rows := 128
  bm := 128
  N := 256
  K := 65
  bn := 256
  bk := 64
  sms := ⟨2, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

def multiNodeA (r _row k : Nat) : ℝ :=
  if k = 0 then (r + 1 : ℝ) else 1

def multiNodeB (d _col _k : Nat) : ℝ :=
  (d + 1 : ℝ)

private def k17InitView (g : GlobalShape) (pid : Nat) : BlockState :=
  ({ (default : BlockState) with pids := fun _ => pid } : BlockState)
    |>.setReg "M" .int [] (Tile.scalar (g.M : Int))
    |>.setReg "N" .int [] (Tile.scalar (g.N : Int))
    |>.setReg "K" .int [] (Tile.scalar (g.K : Int))

/-- Initial state with nonzero `C` sentinel `73`, non-local `A` sentinel `16`, exterior
`"sentinel"` cell `97`, and distinct per-rank local `A` and `B`. -/
def makeInit (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) : DistState where
  numRanks := g.w
  context a :=
    match a with
    | .cta ⟨_, [pid, 2]⟩ => (DistState.single (k17InitView g pid)).context a
    | _ => (DistState.single default).context a
  cell p :=
    match p with
    | ⟨.global r, reg, off⟩ =>
      if reg = "ready" then MemCell.of .nat (if off = r then g.value else 0)
      else if reg = "A" then
        let row := off / g.K
        let k := off % g.K
        if row / g.rows = r then MemCell.of .fp16 (some (aIn r (row % g.rows) k))
        else MemCell.of .fp16 (some 16)
      else if reg = "B" then
        MemCell.of .fp16 (some (bIn r (off / g.K) (off % g.K)))
      else if reg = "C" then
        MemCell.of .fp16 (some 73)
      else if reg = "sentinel" then
        MemCell.of .nat 97
      else MemCell.of .nat 0
    | _ => MemCell.of .nat 0

private theorem makeInit_ok (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) :
    g.InitData aIn bIn (makeInit g aIn bIn) where
  numRanks := rfl
  localA := by
    intro r row hrow k hk
    have hdiv : ((r.val * g.rows + row) * g.K + k) / g.K = r.val * g.rows + row := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : ((r.val * g.rows + row) * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    have hdivR : (r.val * g.rows + row) / g.rows = r.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt hrow, Nat.zero_add]
    have hmodR : (r.val * g.rows + row) % g.rows = row := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrow]
    simp [makeInit, GlobalShape.aCell, hdiv, hmod, hdivR, hmodR]
  localB := by
    intro r col _ k hk
    have hdiv : (col * g.K + k) / g.K = col := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : (col * g.K + k) % g.K = k := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
    simp [makeInit, GlobalShape.bCell, hdiv, hmod]
  readyInit := by
    intro dst src
    by_cases heq : src = dst
    · subst heq; simp [makeInit, GlobalShape.readyCell]
    · have hne : src.val ≠ dst.val := fun h => heq (Fin.ext h)
      simp [makeInit, GlobalShape.readyCell, heq, hne]
  relayMarkInit := by
    intro dst src
    simp [makeInit, GlobalShape.relayMarkWord]
  k17Init := by
    intro dst pid
    refine ⟨rfl, ?_, ?_, ?_⟩
    · change (k17InitView g pid.val).regs .int [] "M" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "N" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "K" = _; simp [k17InitView, BlockState.setReg]

/-- Confirm the `ownRank` companion launch fixes `reach = .ownRank`. -/
theorem multiNode_launchOwnRank_reach :
    (launchOwnRank multiNodeShape writer).reach = .ownRank :=
  launchOwnRank_reach multiNodeShape writer

/-- Whole-launch all-schedules signed S7.1 `allGatherGemm` output on the `2 × 2` multi-node
launch strictly at `reach = .ownRank`, given signed B3(b) `order : multiNodeShape.RelayStreamOrder`. -/
theorem multiNode_implementsAll_ownRank (order : multiNodeShape.RelayStreamOrder) :
    ImplementsAll (launchOwnRank multiNodeShape writer) (makeInit multiNodeShape multiNodeA multiNodeB)
      (fun final => ∀ (dst : Fin 4) (r c : Nat) (hr : r < 512) (hc : c < 256),
        final.mem.cell (multiNodeShape.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm
            (specA multiNodeShape multiNodeA) (specB multiNodeShape multiNodeB) dst
            (finProdFinEquiv
              (⟨r / 128, (Nat.div_lt_iff_lt_mul multiNodeShape.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % 128, Nat.mod_lt r multiNodeShape.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) :=
  t07_implementsAll_ownRank multiNodeShape writer (makeInit_ok multiNodeShape multiNodeA multiNodeB) order

/-- Completed race-free schedule on the `2 × 2` multi-node launch at `reach = .ownRank`,
with concrete cell readbacks (`C[3][0, 0] = 260` across the 2-hop relay `PE 0 → PE 2 → PE 3`,
`C[0][128, 0] = 66` across intra-node `PE 1 → PE 0`, overwriting `C = 73`) and exterior frame
(`"sentinel" = 97` on ranks 0 and 3). -/
theorem multiNode_completes_ownRank (order : multiNodeShape.RelayStreamOrder) :
    let l := launchOwnRank multiNodeShape writer
    let init := makeInit multiNodeShape multiNodeA multiNodeB
    l.reach = .ownRank ∧
    Completes l init ∧
    ∃ sched final,
      Run l (l.initial init) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      final.mem.cell (multiNodeShape.cCell 3 0 0) = MemCell.of .fp16 (some (260 : ℝ)) ∧
      final.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
      final.mem.cell ⟨.global 0, "sentinel", 0⟩ = MemCell.of .nat 97 ∧
      final.mem.cell ⟨.global 3, "sentinel", 0⟩ = MemCell.of .nat 97 := by
  intro l init
  have hcomp := t07_completes_ownRank multiNodeShape writer
    (makeInit_ok multiNodeShape multiNodeA multiNodeB) order
  have himpl := multiNode_implementsAll_ownRank order
  rcases hcomp with ⟨sched, final, hrun, hdone, hnoRace⟩
  have hpost := himpl.2 sched final hrun hdone
  have hC30 : final.mem.cell (multiNodeShape.cCell 3 0 0) = MemCell.of .fp16 (some (260 : ℝ)) := by
    have h1 := hpost ⟨3, by decide⟩ 0 0 (by decide) (by decide)
    have h2 := expectedC_eq_allGatherGemm multiNodeShape multiNodeA multiNodeB
      ⟨3, by decide⟩ 0 0 (by decide) (by decide)
    have h3 : final.mem.cell (multiNodeShape.cCell 3 0 0) =
        multiNodeShape.expectedC multiNodeA multiNodeB 3 0 0 := h1.trans h2.symm
    rw [h3]
    unfold GlobalShape.expectedC gemmSum multiNodeA multiNodeB
    dsimp only [multiNodeShape]
    congr 1; congr 1
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hC0128 : final.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) := by
    have h1 := hpost ⟨0, by decide⟩ 128 0 (by decide) (by decide)
    have h2 := expectedC_eq_allGatherGemm multiNodeShape multiNodeA multiNodeB
      ⟨0, by decide⟩ 128 0 (by decide) (by decide)
    have h3 : final.mem.cell (multiNodeShape.cCell 0 128 0) =
        multiNodeShape.expectedC multiNodeA multiNodeB 0 128 0 := h1.trans h2.symm
    rw [h3]
    unfold GlobalShape.expectedC gemmSum multiNodeA multiNodeB
    dsimp only [multiNodeShape]
    congr 1; congr 1
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hsent0 : final.mem.cell ⟨.global 0, "sentinel", 0⟩ = MemCell.of .nat 97 := by
    simpa [init, makeInit] using
      t07_exterior_frame_ownRank multiNodeShape writer
        (makeInit_ok multiNodeShape multiNodeA multiNodeB) hrun
        (p := ⟨.global 0, "sentinel", 0⟩) (by decide) (by decide) (by decide) (by decide)
  have hsent3 : final.mem.cell ⟨.global 3, "sentinel", 0⟩ = MemCell.of .nat 97 := by
    simpa [init, makeInit] using
      t07_exterior_frame_ownRank multiNodeShape writer
        (makeInit_ok multiNodeShape multiNodeA multiNodeB) hrun
        (p := ⟨.global 3, "sentinel", 0⟩) (by decide) (by decide) (by decide) (by decide)
  exact ⟨rfl, ⟨sched, final, hrun, hdone, hnoRace⟩,
    sched, final, hrun, hdone, hnoRace, hC30, hC0128, hsent0, hsent3⟩

/-- Zero-premise `CanCompleteFromEveryPrefix` witness on the `2 × 2` multi-node launch at
`reach = .ownRank` (trust `none`). -/
theorem multiNode_canComplete_ownRank :
    CanCompleteFromEveryPrefix (launchOwnRank multiNodeShape writer)
      (makeInit multiNodeShape multiNodeA multiNodeB) :=
  t07_canCompleteFromEveryPrefix_ownRank multiNodeShape writer
    (makeInit_ok multiNodeShape multiNodeA multiNodeB)

/-- Exterior frame preservation across every finite run of `launchOwnRank multiNodeShape writer`
(zero premise, trust `none`): exterior `"sentinel"` stays `97` and `"B"` stays unchanged. -/
theorem multiNode_exterior_frame_ownRank :
    let l := launchOwnRank multiNodeShape writer
    let init := makeInit multiNodeShape multiNodeA multiNodeB
    ∀ sched final, Run l (l.initial init) sched final →
      final.mem.cell ⟨.global 0, "sentinel", 0⟩ = MemCell.of .nat 97 ∧
      final.mem.cell (multiNodeShape.bCell 3 0 0) = MemCell.of .fp16 (some (4 : ℝ)) := by
  intro l init sched final hrun
  refine ⟨?_, ?_⟩
  · simpa [init, makeInit] using
      t07_exterior_frame_ownRank multiNodeShape writer
        (makeInit_ok multiNodeShape multiNodeA multiNodeB) hrun
        (p := ⟨.global 0, "sentinel", 0⟩) (by decide) (by decide) (by decide) (by decide)
  · have hB := t07_exterior_frame_ownRank multiNodeShape writer
      (makeInit_ok multiNodeShape multiNodeA multiNodeB) hrun
      (p := multiNodeShape.bCell 3 0 0) (by decide) (by decide) (by decide) (by decide)
    rw [hB]
    simp [makeInit, GlobalShape.bCell, multiNodeB]
    norm_num

/-- Both own-rank relay HB legs on `PE 0 → PE 2 → PE 3` across every completed schedule of
`launchOwnRank multiNodeShape writer`. -/
theorem multiNode_relay_hb_0_to_3_ownRank (order : multiNodeShape.RelayStreamOrder)
    {sched : Schedule} {final : Config GlobalShape.T07PC}
    (hrun : Run (launchOwnRank multiNodeShape writer)
      ((launchOwnRank multiNodeShape writer).initial (makeInit multiNodeShape multiNodeA multiNodeB))
      sched final)
    (hcomp : Complete final) :
    ∃ pid : Fin multiNodeShape.activeCtas, ∃ turn : Nat,
      ∃ i_k18 i_rwait i_rstart i_rinit i_rdeliv i_cwait i_cread : Nat,
        multiNodeShape.DeliveredAt ⟨2, by decide⟩ ⟨0, by decide⟩ final.history i_k18 ∧
        multiNodeShape.DeliveredAt ⟨3, by decide⟩ ⟨0, by decide⟩ final.history i_rdeliv ∧
        multiNodeShape.K17TurnDoneAt ⟨3, by decide⟩ pid turn final.history i_cread ∧
        (∀ p : Addr, p.space = .global 2 →
          HB (launchOwnRank multiNodeShape writer) final.history p i_k18 i_rwait ∧
          HB (launchOwnRank multiNodeShape writer) final.history p i_rwait i_rstart ∧
          HB (launchOwnRank multiNodeShape writer) final.history p i_k18 i_rinit) ∧
        (∀ p : Addr, p.space = .global 3 →
          HB (launchOwnRank multiNodeShape writer) final.history p i_rdeliv i_cwait ∧
          HB (launchOwnRank multiNodeShape writer) final.history p i_rdeliv i_cread) := by
  obtain ⟨pid, turn, i, _, hturn, hrEq, _⟩ :=
    multiNodeShape.tile_covers_coord ⟨3, by decide⟩ (r := 0) (c := 0) (by decide) (by decide)
  have hoff0 : (multiNodeShape.shape ⟨3, by decide⟩).offM
      ((multiNodeShape.shape ⟨3, by decide⟩).tileId pid.val turn) = 0 := by omega
  have hrb0 : (multiNodeShape.shape ⟨3, by decide⟩).rankBeg
      ((multiNodeShape.shape ⟨3, by decide⟩).tileId pid.val turn) = 0 := by
    unfold PersistentTurns.Shape.rankBeg; rw [hoff0]; rfl
  obtain ⟨i1, i2, is, i3, i4, i5, i6, h1, _, _, _, h4, _, h6, hhbRel, hhbDst⟩ :=
    t07_relay_hb_ownRank multiNodeShape writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)
      order hrun hcomp (dst := ⟨3, by decide⟩) (src := ⟨0, by decide⟩) (by decide) (by decide)
      (pid := pid) (turn := turn) hturn (by rw [hrb0]) (Nat.zero_le _)
  exact ⟨pid, turn, i1, i2, is, i3, i4, i5, i6, h1, h4, h6, hhbRel, hhbDst⟩

/-- Single-node 2-rank straddling-row-tile geometry (`rows = 129, BM = 128`, `K = 64`):
tile row 1 spans rows `[128, 256)`, covering both PE 0 and PE 1. -/
def straddleShape : GlobalShape where
  n := 1
  l := 2
  rows := 129
  bm := 128
  N := 128
  K := 64
  bn := 128
  bk := 64
  sms := ⟨2, by decide⟩
  value := 1
  posNodes := by decide
  posL := by decide
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    interval_cases r <;> decide
  swizzleFit := by decide

private theorem straddle_no_relay : straddleShape.RelayStreamOrder := by
  intro src dst hnode _
  have hs : src.val < 2 := src.isLt
  have hd : dst.val < 2 := dst.isLt
  exfalso; apply hnode
  change src.val / 2 = dst.val / 2
  omega

/-- Zero-premise `ImplementsAll` witness on the single-node `1 × 2` straddling-tile launch at
`reach = .ownRank` (`RelayStreamOrder` discharged vacuously by `straddle_no_relay`). -/
theorem straddle_implementsAll_ownRank :
    ImplementsAll (launchOwnRank straddleShape writer) (makeInit straddleShape multiNodeA multiNodeB)
      (fun final => ∀ (dst : Fin 2) (r c : Nat) (hr : r < 258) (hc : c < 128),
        final.mem.cell (straddleShape.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm
            (specA straddleShape multiNodeA) (specB straddleShape multiNodeB) dst
            (finProdFinEquiv
              (⟨r / 129, (Nat.div_lt_iff_lt_mul straddleShape.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % 129, Nat.mod_lt r straddleShape.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) :=
  t07_implementsAll_ownRank straddleShape writer
    (makeInit_ok straddleShape multiNodeA multiNodeB) straddle_no_relay

/-- Zero-premise `Completes` witness on the single-node `1 × 2` straddling-tile launch at
`reach = .ownRank`, with concrete outputs (`C[0][129, 0] = 65`, `C[1][0, 0] = 128`, overwriting
`C = 73`) and exterior frame (`"sentinel" = 97`). -/
theorem straddle_completes_ownRank :
    let l := launchOwnRank straddleShape writer
    let init := makeInit straddleShape multiNodeA multiNodeB
    l.reach = .ownRank ∧
    Completes l init ∧
    ∃ sched final,
      Run l (l.initial init) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      final.mem.cell (straddleShape.cCell 0 129 0) = MemCell.of .fp16 (some (65 : ℝ)) ∧
      final.mem.cell (straddleShape.cCell 1 0 0) = MemCell.of .fp16 (some (128 : ℝ)) ∧
      final.mem.cell ⟨.global 0, "sentinel", 0⟩ = MemCell.of .nat 97 := by
  intro l init
  have hcomp := t07_completes_ownRank straddleShape writer
    (makeInit_ok straddleShape multiNodeA multiNodeB) straddle_no_relay
  have himpl := straddle_implementsAll_ownRank
  rcases hcomp with ⟨sched, final, hrun, hdone, hnoRace⟩
  have hpost := himpl.2 sched final hrun hdone
  have hC0 : final.mem.cell (straddleShape.cCell 0 129 0) = MemCell.of .fp16 (some (65 : ℝ)) := by
    have h1 := hpost ⟨0, by decide⟩ 129 0 (by decide) (by decide)
    have h2 := expectedC_eq_allGatherGemm straddleShape multiNodeA multiNodeB
      ⟨0, by decide⟩ 129 0 (by decide) (by decide)
    have h3 : final.mem.cell (straddleShape.cCell 0 129 0) =
        straddleShape.expectedC multiNodeA multiNodeB 0 129 0 := h1.trans h2.symm
    rw [h3]
    unfold GlobalShape.expectedC gemmSum multiNodeA multiNodeB
    dsimp only [straddleShape]
    congr 1; congr 1
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hC1 : final.mem.cell (straddleShape.cCell 1 0 0) = MemCell.of .fp16 (some (128 : ℝ)) := by
    have h1 := hpost ⟨1, by decide⟩ 0 0 (by decide) (by decide)
    have h2 := expectedC_eq_allGatherGemm straddleShape multiNodeA multiNodeB
      ⟨1, by decide⟩ 0 0 (by decide) (by decide)
    have h3 : final.mem.cell (straddleShape.cCell 1 0 0) =
        straddleShape.expectedC multiNodeA multiNodeB 1 0 0 := h1.trans h2.symm
    rw [h3]
    unfold GlobalShape.expectedC gemmSum multiNodeA multiNodeB
    dsimp only [straddleShape]
    congr 1; congr 1
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hsent : final.mem.cell ⟨.global 0, "sentinel", 0⟩ = MemCell.of .nat 97 := by
    simpa [init, makeInit] using
      t07_exterior_frame_ownRank straddleShape writer
        (makeInit_ok straddleShape multiNodeA multiNodeB) hrun
        (p := ⟨.global 0, "sentinel", 0⟩) (by decide) (by decide) (by decide) (by decide)
  exact ⟨rfl, ⟨sched, final, hrun, hdone, hnoRace⟩,
    sched, final, hrun, hdone, hnoRace, hC0, hC1, hsent⟩

/-- Zero-premise `CanCompleteFromEveryPrefix` witness on the single-node `1 × 2` straddling launch
at `reach = .ownRank` (trust `none`). -/
theorem straddle_canComplete_ownRank :
    CanCompleteFromEveryPrefix (launchOwnRank straddleShape writer)
      (makeInit straddleShape multiNodeA multiNodeB) :=
  t07_canCompleteFromEveryPrefix_ownRank straddleShape writer
    (makeInit_ok straddleShape multiNodeA multiNodeB)

/-- Zero-premise missing-wait negative witness on `skipWaitLaunchOwnRank` (`reach = .ownRank`,
trust `none`): K17 CTA `(dst = 0, pid = 1)` skips its turn-0 `source_pe` wait, reads non-local
`A` sentinel `16` before delivery, and writes `C[0][128, 0] = 65 * 16 * 1 = 1040 ≠ 66`,
differing from both `expectedC` and signed S7.1 `allGatherGemm`. -/
theorem multiNode_skipWait_fails_ownRank :
    let dst0 : Fin 4 := ⟨0, by decide⟩
    let pid0 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape multiNodeA multiNodeB
    let Lbad := skipWaitLaunchOwnRank multiNodeShape writer dst0 pid0
    Lbad.reach = .ownRank ∧
    ∃ sched final,
      Run Lbad (Lbad.initial init) sched final ∧
      Complete final ∧
      final.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (1040 : ℝ)) ∧
      final.mem.cell (multiNodeShape.cCell 0 128 0) ≠
        multiNodeShape.expectedC multiNodeA multiNodeB 0 128 0 ∧
      final.mem.cell (multiNodeShape.cCell 0 128 0) ≠
        MemCell.of .fp16 (some (allGatherGemm
          (specA multiNodeShape multiNodeA) (specB multiNodeShape multiNodeB) dst0
          (finProdFinEquiv (⟨1, by decide⟩, ⟨0, by decide⟩), ⟨0, by decide⟩, PUnit.unit))) := by
  intro dst0 pid0 init Lbad
  have hoffM : (multiNodeShape.shape dst0).offM pid0.val = 128 := by decide
  have hoffN : (multiNodeShape.shape dst0).offN pid0.val = 0 := by decide
  have hplainAddr : ∀ (reg : RegionName) (off : Nat), reg.name.toList.head? ≠ some '@' →
      ViewName.address (multiNodeShape.k17Agent dst0 pid0) reg off = ⟨.global 0, reg, off⟩ := by
    intro reg off hreg
    have h1 : ViewName.ofSpace (multiNodeShape.k17Agent dst0 pid0) (.global 0) reg = reg :=
      ViewName.plain_home (multiNodeShape.k17Agent dst0 pid0) reg hreg
    have h2 := ViewName.address_name (multiNodeShape.k17Agent dst0 pid0) ⟨.global 0, reg, off⟩
      (ViewName.visible_global (multiNodeShape.k17Agent dst0 pid0) 0 reg off)
    change ViewName.address (multiNodeShape.k17Agent dst0 pid0)
      (ViewName.ofSpace (multiNodeShape.k17Agent dst0 pid0) (.global 0) reg) off = ⟨.global 0, reg, off⟩ at h2
    rwa [h1] at h2
  have hbacked : (multiNodeShape.shape dst0).TileBacked pid0.val
      (init.view (multiNodeShape.k17Agent dst0 pid0)) (fun _ _ => (16 : ℝ)) (multiNodeB 0) := by
    constructor
    · intro r hr1 hr2 hr3 k hk
      have hk' : k < 65 := hk
      have hr2' : r < 256 := by rw [hoffM] at hr2; exact hr2
      have hr1' : 128 ≤ r := by rw [hoffM] at hr1; exact hr1
      change (init.cell (ViewName.address (multiNodeShape.k17Agent dst0 pid0) "A" (r * 65 + k))).readAs .fp16 = _
      rw [hplainAddr "A" (r * 65 + k) (by decide)]
      have hdivK : (r * 65 + k) / 65 = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 65), Nat.div_eq_of_lt hk', Nat.zero_add]
      have hdivR : r / 128 = 1 := by omega
      simp [init, makeInit, multiNodeShape, hdivK, hdivR]
      rfl
    · intro c hc1 hc2 hc3 k hk
      have hk' : k < 65 := hk
      change (init.cell (ViewName.address (multiNodeShape.k17Agent dst0 pid0) "B" (c * 65 + k))).readAs .fp16 = _
      rw [hplainAddr "B" (c * 65 + k) (by decide)]
      have hdivK : (c * 65 + k) / 65 = c := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 65), Nat.div_eq_of_lt hk', Nat.zero_add]
      have hmodK : (c * 65 + k) % 65 = k := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk']
      simp [init, makeInit, multiNodeShape, hdivK, hmodK]
      rfl
  obtain ⟨sched, final, hrun, hcomp, hcell⟩ :=
    t07_skipWait_fails_ownRank multiNodeShape writer
      (makeInit_ok multiNodeShape multiNodeA multiNodeB)
      dst0 pid0 (fun _ _ => (16 : ℝ)) hbacked
  rw [hoffM, hoffN] at hcell
  have hsumBad : gemmSum (fun _ => (16 : ℝ)) (multiNodeB 0 0) 65 = (1040 : ℝ) := by
    unfold gemmSum multiNodeB
    norm_num [Finset.sum_const, Finset.card_range]
  have hsumExp : gemmSum (fun k => multiNodeA (128 / 128) (128 % 128) k) (multiNodeB 0 0) 65 = (66 : ℝ) := by
    unfold gemmSum multiNodeA multiNodeB
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hval1040 : final.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (1040 : ℝ)) := by
    rw [hcell]
    change MemCell.of .fp16 (some (gemmSum (fun _ => (16 : ℝ)) (multiNodeB 0 0) 65)) = _
    rw [hsumBad]
  have hneExp : final.mem.cell (multiNodeShape.cCell 0 128 0) ≠
      multiNodeShape.expectedC multiNodeA multiNodeB 0 128 0 := by
    rw [hval1040, GlobalShape.expectedC]
    change MemCell.of .fp16 (some (1040 : ℝ)) ≠
      MemCell.of .fp16 (some (gemmSum (fun k => multiNodeA (128 / 128) (128 % 128) k) (multiNodeB 0 0) 65))
    rw [hsumExp]
    intro heq
    have hval := congrArg (fun m => m.readAs .fp16) heq
    simp [MemCell.of, MemCell.readAs] at hval
    have hreal : (1040 : ℝ) = (66 : ℝ) := WithBot.coe_inj.mp hval
    norm_num at hreal
  have hneSpec : final.mem.cell (multiNodeShape.cCell 0 128 0) ≠
      MemCell.of .fp16 (some (allGatherGemm
        (specA multiNodeShape multiNodeA) (specB multiNodeShape multiNodeB) dst0
        (finProdFinEquiv (⟨1, by decide⟩, ⟨0, by decide⟩), ⟨0, by decide⟩, PUnit.unit))) := by
    have heqSpec := expectedC_eq_allGatherGemm multiNodeShape multiNodeA multiNodeB dst0 128 0
      (by decide) (by decide)
    simpa [dst0] using (heqSpec ▸ hneExp)
  exact ⟨rfl, sched, final, hrun, hcomp, hval1040, hneExp, hneSpec⟩

/-! ### Axiom and `#guard_msgs`-pinned trust-assumption audits -/

#axiomsClean multiNode_launchOwnRank_reach
#axiomsClean multiNode_implementsAll_ownRank
#axiomsClean multiNode_completes_ownRank
#axiomsClean multiNode_canComplete_ownRank
#axiomsClean multiNode_exterior_frame_ownRank
#axiomsClean multiNode_relay_hb_0_to_3_ownRank
#axiomsClean straddle_implementsAll_ownRank
#axiomsClean straddle_completes_ownRank
#axiomsClean straddle_canComplete_ownRank
#axiomsClean multiNode_skipWait_fails_ownRank

/--
info: Trust assumptions used by multiNode_launchOwnRank_reach:
  none
-/
#guard_msgs in
#print_trust_assumptions multiNode_launchOwnRank_reach

/--
info: Trust assumptions used by multiNode_implementsAll_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions multiNode_implementsAll_ownRank

/--
info: Trust assumptions used by multiNode_completes_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions multiNode_completes_ownRank

/--
info: Trust assumptions used by multiNode_canComplete_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions multiNode_canComplete_ownRank

/--
info: Trust assumptions used by multiNode_exterior_frame_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions multiNode_exterior_frame_ownRank

/--
info: Trust assumptions used by multiNode_relay_hb_0_to_3_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions multiNode_relay_hb_0_to_3_ownRank

/--
info: Trust assumptions used by straddle_implementsAll_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions straddle_implementsAll_ownRank

/--
info: Trust assumptions used by straddle_completes_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions straddle_completes_ownRank

/--
info: Trust assumptions used by straddle_canComplete_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions straddle_canComplete_ownRank

/--
info: Trust assumptions used by multiNode_skipWait_fails_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions multiNode_skipWait_fails_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank

end
end VeriTile.Tests.T07AllSchedulesOwnRank
