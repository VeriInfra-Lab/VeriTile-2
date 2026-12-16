import bench.dist.tutorials.T07.Correct
import bench.dist.tutorials.T02.Correct
import tests.lean.dist.CurrentStreamOrder
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! External client instantiating T07's whole-launch all-schedules theorems (Option (a2)):
1. Multi-node `2 × 2` (4-rank) persistent AllGather-GEMM with 2 turns/CTA (`sms = 2`),
   multi-K-block partial K tail (`K = 65, BK = 64`), nonzero sentinel `C = 73`,
   all four writer paths including 2-hop relay (`PE 0 → PE 2 → PE 3`), proving
   `ImplementsAll` against signed S7.1 `allGatherGemm` (`T07/Correct.lean`), `Completes`,
   `CanCompleteFromEveryPrefix`, all-schedules 6-hop B3(b)-wired relay `HB`, and per-tile
   int32 swizzle agreement (`t07_swizzle32_exact`). Every remote intra-node/relay hop uses
   E-NV8 `put_segment_signal` (`putmem_signal_block`), leaving only signed B3(b)
   `same_rank_current_stream_order` (`await_forward → put_segment_signal`).
2. Single-node `1 × 2` (2-rank) straddling-tile geometry (`rows = 129, BM = 128`), where
   tile row 1 spans both ranks (`rank_beg = 0, rank_end = 1`) and executes 2 consecutive
   `source_pe` waits via `visitNode` (`prepare_next_wait` + `prepare_turn_finish`), proving
   `ImplementsAll` against signed S7.1 `allGatherGemm`, `Completes`,
   `CanCompleteFromEveryPrefix`, and per-tile int32 swizzle agreement (zero relay hops,
   so `straddle_no_relay` discharges `RelayStreamOrder` vacuously without a caller-supplied
   `order` hypothesis; `#print_trust_assumptions` still lists `same_rank_current_stream_order`
   transitively through the general `t07_implementsAll` theorem).
3. Missing-wait negative client (`multiNode_skipWait_fails`): concrete completed schedule on
   the `2 × 2` fixture where K17 CTA `(dst = 0, pid = 1)` skips its turn-0 `source_pe` wait,
   reads the non-local sentinel `16` before delivery, and writes `C[0][128, 0] = 1040 ≠ 66`
   (both FP16-representable, differing from `expectedC` and signed S7.1 `allGatherGemm`).
4. Quoted `await_forward` and `put_segment_signal` kernel lowering via `Cursor.prepare`. -/

namespace VeriTile.Tests.Dist.T07AllSchedules
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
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

/-- Initial state with nonzero sentinel `C = 73` and distinct per-rank local `A` and `B`. -/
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

/-- Whole-launch all-schedules signed S7.1 `allGatherGemm` output on the 2 × 2 multi-node
persistent launch (S3 real arithmetic, no rounding; overwriting sentinel `C = 73` across
all 4 ranks and all 512 × 256 cells), given signed B3(b) `order : multiNodeShape.RelayStreamOrder`. -/
theorem multiNode_implementsAll (order : multiNodeShape.RelayStreamOrder) :
    ImplementsAll (multiNodeShape.t07Launch writer) (makeInit multiNodeShape multiNodeA multiNodeB)
      (fun final => ∀ (dst : Fin 4) (r c : Nat) (hr : r < 512) (hc : c < 256),
        final.mem.cell (multiNodeShape.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm
            (specA multiNodeShape multiNodeA) (specB multiNodeShape multiNodeB) dst
            (finProdFinEquiv
              (⟨r / 128, (Nat.div_lt_iff_lt_mul multiNodeShape.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % 128, Nat.mod_lt r multiNodeShape.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) :=
  VeriTile.Bench.T07.t07_implementsAll multiNodeShape writer (makeInit_ok multiNodeShape multiNodeA multiNodeB) order

/-- Every executed tile swizzle of the 2 × 2 multi-node launch fits int32 (`swizzle32 = physRow`). -/
theorem multiNode_swizzle32_exact (dst : Fin 4) (pid : Fin multiNodeShape.activeCtas) (turn : Nat)
    (hturn : turn < (multiNodeShape.shape dst).ctaTurns pid.val) :
    Persistent.swizzle32 4 2 128 128 dst.val
        ((multiNodeShape.shape dst).rawRow ((multiNodeShape.shape dst).tileId pid.val turn)) =
      ((multiNodeShape.shape dst).physRow ((multiNodeShape.shape dst).tileId pid.val turn) : Int) :=
  multiNodeShape.t07_swizzle32_exact dst pid turn hturn

theorem multiNode_completes (order : multiNodeShape.RelayStreamOrder) :
    Completes (multiNodeShape.t07Launch writer) (makeInit multiNodeShape multiNodeA multiNodeB) :=
  multiNodeShape.t07_completes writer (makeInit_ok multiNodeShape multiNodeA multiNodeB) order

theorem multiNode_canComplete :
    CanCompleteFromEveryPrefix (multiNodeShape.t07Launch writer) (makeInit multiNodeShape multiNodeA multiNodeB) :=
  multiNodeShape.t07_canCompleteFromEveryPrefix writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)

/-- Explicit 6-hop B3(b)-wired relay HB on PE 0 → PE 2 → PE 3 across every completed schedule
of the 2 × 2 multi-node launch (for every address `p`). -/
theorem multiNode_relay_hb_0_to_3 (order : multiNodeShape.RelayStreamOrder)
    {sched : Schedule} {final : Config GlobalShape.T07PC}
    (hrun : Run (multiNodeShape.t07Launch writer)
      ((multiNodeShape.t07Launch writer).initial (makeInit multiNodeShape multiNodeA multiNodeB))
      sched final)
    (hcomp : Complete final) :
    ∃ pid : Fin multiNodeShape.activeCtas, ∃ turn : Nat,
      ∃ i_k18 i_rwait i_rstart i_rinit i_rdeliv i_cwait i_cread : Nat,
        multiNodeShape.DeliveredAt ⟨2, by decide⟩ ⟨0, by decide⟩ final.history i_k18 ∧
        multiNodeShape.DeliveredAt ⟨3, by decide⟩ ⟨0, by decide⟩ final.history i_rdeliv ∧
        multiNodeShape.K17TurnDoneAt ⟨3, by decide⟩ pid turn final.history i_cread ∧
        ∀ p : Addr,
          HB (multiNodeShape.t07Launch writer) final.history p i_k18 i_rwait ∧
          HB (multiNodeShape.t07Launch writer) final.history p i_rwait i_rstart ∧
          HB (multiNodeShape.t07Launch writer) final.history p i_k18 i_rinit ∧
          HB (multiNodeShape.t07Launch writer) final.history p i_rdeliv i_cwait ∧
          HB (multiNodeShape.t07Launch writer) final.history p i_rdeliv i_cread ∧
          HB (multiNodeShape.t07Launch writer) final.history p i_k18 i_cread := by
  -- Coordinate `(row = 0, col = 0)` on rank `dst = 3` belongs to source shard `src = 0`
  obtain ⟨pid, turn, i, _, hturn, hrEq, _⟩ :=
    multiNodeShape.tile_covers_coord ⟨3, by decide⟩ (r := 0) (c := 0) (by decide) (by decide)
  have hoff0 : (multiNodeShape.shape ⟨3, by decide⟩).offM
      ((multiNodeShape.shape ⟨3, by decide⟩).tileId pid.val turn) = 0 := by omega
  have hrb0 : (multiNodeShape.shape ⟨3, by decide⟩).rankBeg
      ((multiNodeShape.shape ⟨3, by decide⟩).tileId pid.val turn) = 0 := by
    unfold PersistentTurns.Shape.rankBeg; rw [hoff0]; rfl
  obtain ⟨i1, i2, is, i3, i4, i5, i6, h1, _, _, _, h4, _, h6, hhb⟩ :=
    multiNodeShape.t07_relay_hb writer (makeInit_ok multiNodeShape multiNodeA multiNodeB) order
      hrun hcomp (dst := ⟨3, by decide⟩) (src := ⟨0, by decide⟩) (by decide) (by decide)
      (pid := pid) (turn := turn) hturn (by rw [hrb0]) (Nat.zero_le _)
  exact ⟨pid, turn, i1, i2, is, i3, i4, i5, i6, h1, h4, h6, hhb⟩

/-- Single-node 2-rank straddling-row-tile geometry (`rows = 129, BM = 128`):
tile row 1 spans rows `[128, 256)`, covering BOTH PE 0 (row 128) and PE 1 (rows 129..255),
so K17 executes 2 consecutive `source_pe` waits (`q = 0` then `q = 1`) via `visitNode`. -/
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

theorem straddle_implementsAll :
    ImplementsAll (straddleShape.t07Launch writer) (makeInit straddleShape multiNodeA multiNodeB)
      (fun final => ∀ (dst : Fin 2) (r c : Nat) (hr : r < 258) (hc : c < 128),
        final.mem.cell (straddleShape.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm
            (specA straddleShape multiNodeA) (specB straddleShape multiNodeB) dst
            (finProdFinEquiv
              (⟨r / 129, (Nat.div_lt_iff_lt_mul straddleShape.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % 129, Nat.mod_lt r straddleShape.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) :=
  VeriTile.Bench.T07.t07_implementsAll straddleShape writer (makeInit_ok straddleShape multiNodeA multiNodeB) straddle_no_relay

/-- Every executed tile swizzle of the 1 × 2 straddling launch fits int32 (`swizzle32 = physRow`). -/
theorem straddle_swizzle32_exact (dst : Fin 2) (pid : Fin straddleShape.activeCtas) (turn : Nat)
    (hturn : turn < (straddleShape.shape dst).ctaTurns pid.val) :
    Persistent.swizzle32 2 2 129 128 dst.val
        ((straddleShape.shape dst).rawRow ((straddleShape.shape dst).tileId pid.val turn)) =
      ((straddleShape.shape dst).physRow ((straddleShape.shape dst).tileId pid.val turn) : Int) :=
  straddleShape.t07_swizzle32_exact dst pid turn hturn

theorem straddle_completes :
    Completes (straddleShape.t07Launch writer) (makeInit straddleShape multiNodeA multiNodeB) :=
  straddleShape.t07_completes writer (makeInit_ok straddleShape multiNodeA multiNodeB) straddle_no_relay

theorem straddle_canComplete :
    CanCompleteFromEveryPrefix (straddleShape.t07Launch writer) (makeInit straddleShape multiNodeA multiNodeB) :=
  straddleShape.t07_canCompleteFromEveryPrefix writer (makeInit_ok straddleShape multiNodeA multiNodeB)

/-- Missing-wait negative client (#163 acceptance / B3): on the `2 × 2` fixture starting from
the valid `makeInit` state (`ready[0][1] = 0`, non-local `A` sentinel `16`), if K17 CTA
`(dst = 0, pid = 1)` skips its turn-0 `source_pe` wait (`t07SkipWaitLaunch`), there is a
concrete completed schedule (`Complete final`) in which `C[0][128, 0]` reads sentinel `16`
before delivery and evaluates to `65 * 16 * 1 = 1040 ≠ 66` (FP16-representable at every
accumulation step), disagreeing with both `expectedC` and signed S7.1 `allGatherGemm`. -/
theorem multiNode_skipWait_fails :
    let dst0 : Fin 4 := ⟨0, by decide⟩
    let pid0 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape multiNodeA multiNodeB
    let Lbad := multiNodeShape.t07SkipWaitLaunch writer dst0 pid0
    ∃ sched final,
      Run Lbad (Lbad.initial init) sched final ∧
      Complete final ∧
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
    multiNodeShape.t07_skipWait_fails writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)
      dst0 pid0 (fun _ _ => (16 : ℝ)) hbacked
  rw [hoffM, hoffN] at hcell
  have hsumBad : gemmSum (fun _ => (16 : ℝ)) (multiNodeB 0 0) 65 = (1040 : ℝ) := by
    unfold gemmSum multiNodeB
    norm_num [Finset.sum_const, Finset.card_range]
  have hsumExp : gemmSum (fun k => multiNodeA (128 / 128) (128 % 128) k) (multiNodeB 0 0) 65 = (66 : ℝ) := by
    unfold gemmSum multiNodeA multiNodeB
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  have hneExp : final.mem.cell (multiNodeShape.cCell 0 128 0) ≠
      multiNodeShape.expectedC multiNodeA multiNodeB 0 128 0 := by
    rw [hcell, GlobalShape.expectedC]
    change MemCell.of .fp16 (some (gemmSum (fun _ => (16 : ℝ)) (multiNodeB 0 0) 65)) ≠
      MemCell.of .fp16 (some (gemmSum (fun k => multiNodeA (128 / 128) (128 % 128) k) (multiNodeB 0 0) 65))
    rw [hsumBad, hsumExp]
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
  exact ⟨sched, final, hrun, hcomp, hneExp, hneSpec⟩

/-- Quoted `await_forward "ready"` lowers to NVSHMEM `.shmem .acquire` on rank 2 via `Cursor.prepare`. -/
theorem quoted_await_forward_example :
    let s := (default : BlockState).setReg "value" .int [] (Tile.scalar (1 : Int))
    ∃ cut, (await_forward "ready").start.prepare (awaitForwardArgs 4 "ready" (.cta ⟨2, [0]⟩)) s = some cut ∧
      cut.evaluated.state.mem = s.mem ∧
      Concurrent.Footprint.Empty cut.evaluated.code ∧
      cut.next = some (awaitForwardGroup "ready" 2 1, { (await_forward "ready").start with work := [.code []], returned := none }) := by
  intro s
  obtain ⟨cut, h1, h2, h3, h4, _⟩ :=
    await_forward_prepare (w := 4) (r := 2) (val := 1) (by decide) (by decide) "ready" (by decide)
      (a := .cta ⟨2, [0]⟩) rfl rfl s (BlockState.setReg_same ..)
  exact ⟨cut, h1, h2, h3, h4⟩

/-- Quoted `put_segment_signal "A" "ready"` lowers to the E-NV8 NVSHMEM blocking put-with-signal
transfer on rank 2 forwarding PE 0's 128-element slice to PE 3 via `Cursor.prepare`. -/
theorem quoted_put_segment_signal_example :
    let s := (((((default : BlockState)
        |>.setReg "src_rank" .int [] (Tile.scalar (0 : Int)))
        |>.setReg "elem_per_rank" .int [] (Tile.scalar (128 : Int)))
        |>.setReg "size_per_elem" .int [] (Tile.scalar (2 : Int)))
        |>.setReg "signal_target" .int [] (Tile.scalar (1 : Int)))
        |>.setReg "peer" .int [] (Tile.scalar (3 : Int))
    ∃ cut, (put_segment_signal "A" "ready").start.prepare
        (putSegmentArgs 4 128 "A" "ready" (.cta ⟨2, [0]⟩)) s = some cut ∧
      cut.evaluated.state.mem = s.mem ∧
      Concurrent.Footprint.Empty cut.evaluated.code ∧
      cut.next = some (putSegmentGroup "A" "ready" 2 0 3 128 1,
        { (put_segment_signal "A" "ready").start with work := [.code []], returned := none }) := by
  intro s
  obtain ⟨cut, h1, h2, h3, h4, _⟩ :=
    put_segment_signal_prepare (w := 4) (fromR := 2) (src := 0) (peer := 3) (elems := 128) (val := 1)
      (by decide) (by decide) (by decide) (by decide) "A" "ready" (by decide) (by decide) (by decide)
      ⟨2, [0]⟩ rfl rfl s
      (by simp [s, BlockState.setReg])
      (by simp [s, BlockState.setReg])
      (by simp [s, BlockState.setReg])
      (by simp [s, BlockState.setReg])
      (by simp [s, BlockState.setReg])
  exact ⟨cut, h1, h2, h3, h4⟩

theorem relayStreamUse_eq_t07AwaitToPut (g : GlobalShape) (src dst : Fin g.w) :
    g.relayStreamUse src dst =
      VeriTile.Tests.CurrentStreamOrder.t07AwaitToPut
        (RelayOrder.relayRank g.n g.l g.posL dst src).val
        (src.val * g.w + dst.val)
        ⟨(RelayOrder.relayRank g.n g.l g.posL dst src).val, 0⟩
        ⟨(RelayOrder.relayRank g.n g.l g.posL dst src).val, 0⟩ 0 1 :=
  rfl

theorem relayStreamUse_checked (g : GlobalShape) (src dst : Fin g.w) :
    VeriTile.Tests.CurrentStreamOrder.Checked (g.relayStreamUse src dst) := by
  rw [relayStreamUse_eq_t07AwaitToPut]
  exact VeriTile.Tests.CurrentStreamOrder.t07AwaitToPut_checked _ _ _ _ 0 1 rfl rfl (by decide)

theorem putSegmentTransfer_eq_copyTransfer (g : GlobalShape) (fromR src dst : Nat) :
    RelayOrder.putSegmentTransfer "A" "ready" fromR src dst g.sliceSize g.value =
      g.copyTransfer fromR src dst :=
  rfl

#axiomsClean multiNode_implementsAll
#axiomsClean multiNode_swizzle32_exact
#axiomsClean multiNode_completes
#axiomsClean multiNode_canComplete
#axiomsClean multiNode_relay_hb_0_to_3
#axiomsClean straddle_implementsAll
#axiomsClean straddle_swizzle32_exact
#axiomsClean straddle_completes
#axiomsClean straddle_canComplete
#axiomsClean multiNode_skipWait_fails
#axiomsClean quoted_await_forward_example
#axiomsClean quoted_put_segment_signal_example
#axiomsClean relayStreamUse_eq_t07AwaitToPut
#axiomsClean relayStreamUse_checked
#axiomsClean putSegmentTransfer_eq_copyTransfer
#print_trust_assumptions multiNode_implementsAll
#print_trust_assumptions multiNode_relay_hb_0_to_3
#print_trust_assumptions straddle_implementsAll
#print_trust_assumptions multiNode_swizzle32_exact
#print_trust_assumptions multiNode_skipWait_fails
#print_trust_assumptions quoted_put_segment_signal_example
#print_trust_assumptions relayStreamUse_checked
#print_trust_assumptions putSegmentTransfer_eq_copyTransfer

end
end VeriTile.Tests.Dist.T07AllSchedules
