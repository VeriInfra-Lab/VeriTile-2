import bench.dist.tutorials.T07.Proofs.AllSchedules
import bench.dist.tutorials.T02.Correct
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! External client instantiating T07's whole-launch all-schedules theorems:
1. Multi-node `2 × 2` (4-rank) persistent AllGather-GEMM with 2 turns/CTA (`sms = 2`),
   multi-K-block partial K tail (`K = 65, BK = 64`), nonzero sentinel `C = 73`,
   all four writer paths including 2-hop relay (`PE 0 → PE 2 → PE 3`), proving
   `ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`, and all-schedules 5-hop relay `HB`.
2. Single-node `1 × 2` (2-rank) straddling-tile geometry (`rows = 129, BM = 128`), where
   tile row 1 spans both ranks (`rank_beg = 0, rank_end = 1`) and executes 2 consecutive
   `source_pe` waits via `visitNode` (`prepare_next_wait` + `prepare_turn_finish`), proving
   `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix`.
3. Quoted `await_forward` kernel lowering via `Cursor.prepare`. -/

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
        else MemCell.of .fp16 (some 55)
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
  k17Init := by
    intro dst pid
    refine ⟨rfl, ?_, ?_, ?_⟩
    · change (k17InitView g pid.val).regs .int [] "M" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "N" = _; simp [k17InitView, BlockState.setReg]
    · change (k17InitView g pid.val).regs .int [] "K" = _; simp [k17InitView, BlockState.setReg]

/-- Whole-launch all-schedules FP16 AllGather-GEMM output on the 2 × 2 multi-node
persistent launch (overwriting sentinel `C = 73` across all 4 ranks and all 512 × 256 cells). -/
theorem multiNode_implementsAll :
    ImplementsAll (multiNodeShape.t07Launch writer) (makeInit multiNodeShape multiNodeA multiNodeB)
      (fun final => ∀ (dst : Fin 4) (r c : Nat), r < 512 → c < 256 →
        final.mem.cell (multiNodeShape.cCell dst.val r c) =
          multiNodeShape.expectedC multiNodeA multiNodeB dst.val r c) :=
  multiNodeShape.t07_implementsAll writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)

theorem multiNode_completes :
    Completes (multiNodeShape.t07Launch writer) (makeInit multiNodeShape multiNodeA multiNodeB) :=
  multiNodeShape.t07_completes writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)

theorem multiNode_canComplete :
    CanCompleteFromEveryPrefix (multiNodeShape.t07Launch writer) (makeInit multiNodeShape multiNodeA multiNodeB) :=
  multiNodeShape.t07_canCompleteFromEveryPrefix writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)

/-- Explicit 5-hop relay HB on PE 0 → PE 2 → PE 3 across every completed schedule of the
2 × 2 multi-node launch (for every address `p`, using zero `CountingEdge`s). -/
theorem multiNode_relay_hb_0_to_3 {sched : Schedule} {final : Config GlobalShape.T07PC}
    (hrun : Run (multiNodeShape.t07Launch writer)
      ((multiNodeShape.t07Launch writer).initial (makeInit multiNodeShape multiNodeA multiNodeB))
      sched final)
    (hcomp : Complete final) :
    ∃ pid : Fin multiNodeShape.activeCtas, ∃ turn : Nat,
      ∃ i_k18 i_rwait i_rinit i_rdeliv i_cwait i_cread : Nat,
        multiNodeShape.DeliveredAt ⟨2, by decide⟩ ⟨0, by decide⟩ final.history i_k18 ∧
        multiNodeShape.DeliveredAt ⟨3, by decide⟩ ⟨0, by decide⟩ final.history i_rdeliv ∧
        multiNodeShape.K17TurnDoneAt ⟨3, by decide⟩ pid turn final.history i_cread ∧
        ∀ p : Addr,
          HB (multiNodeShape.t07Launch writer) final.history p i_k18 i_rwait ∧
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
  obtain ⟨i1, i2, i3, i4, i5, i6, h1, _, _, h4, _, h6, hhb⟩ :=
    multiNodeShape.t07_relay_hb writer (makeInit_ok multiNodeShape multiNodeA multiNodeB)
      hrun hcomp (dst := ⟨3, by decide⟩) (src := ⟨0, by decide⟩) (by decide) (by decide)
      (pid := pid) (turn := turn) hturn (by rw [hrb0]) (Nat.zero_le _)
  exact ⟨pid, turn, i1, i2, i3, i4, i5, i6, h1, h4, h6, hhb⟩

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

theorem straddle_implementsAll :
    ImplementsAll (straddleShape.t07Launch writer) (makeInit straddleShape multiNodeA multiNodeB)
      (fun final => ∀ (dst : Fin 2) (r c : Nat), r < 258 → c < 128 →
        final.mem.cell (straddleShape.cCell dst.val r c) =
          straddleShape.expectedC multiNodeA multiNodeB dst.val r c) :=
  straddleShape.t07_implementsAll writer (makeInit_ok straddleShape multiNodeA multiNodeB)

theorem straddle_completes :
    Completes (straddleShape.t07Launch writer) (makeInit straddleShape multiNodeA multiNodeB) :=
  straddleShape.t07_completes writer (makeInit_ok straddleShape multiNodeA multiNodeB)

theorem straddle_canComplete :
    CanCompleteFromEveryPrefix (straddleShape.t07Launch writer) (makeInit straddleShape multiNodeA multiNodeB) :=
  straddleShape.t07_canCompleteFromEveryPrefix writer (makeInit_ok straddleShape multiNodeA multiNodeB)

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

#axiomsClean multiNode_implementsAll
#axiomsClean multiNode_completes
#axiomsClean multiNode_canComplete
#axiomsClean multiNode_relay_hb_0_to_3
#axiomsClean straddle_implementsAll
#axiomsClean straddle_completes
#axiomsClean straddle_canComplete
#axiomsClean quoted_await_forward_example
#print_trust_assumptions multiNode_implementsAll

end
end VeriTile.Tests.Dist.T07AllSchedules
