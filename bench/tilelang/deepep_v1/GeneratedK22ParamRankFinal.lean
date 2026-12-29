import bench.tilelang.deepep_v1.GeneratedK22ParamFinish
import bench.tilelang.deepep_v1.GeneratedK22ParamRankValue

/-!
# K22, generated rank output at completion (#2597)

Unsigned. The shared matrix and the frame values at DL:147 follow from
the prefix simulation. No counts, memory views or output values are
assumed at the store.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankFinal
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams K22PC)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamCorrect
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankTransfer
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
open private rank_facts output_dtype from bench.tilelang.deepep_v1.GeneratedK22ParamCorrect

/-- Recover the active column's integer count directly from the last step.
All 256 shared operands are obtained from the rank-barrier invariant. -/
theorem k22P_rank_value_reached (tk : Input) (env : Dist.Launch Unit) (initH : DistState)
    {bx tx : Nat} (hs : tk.L.smBegin ≤ bx) (ht : tx < tk.L.rankCount bx)
    {s : Config (Except String Scale.Cursor)} {u : Config K22PC} {p : Scale.Cursor}
    (hr : reach tk.L tk.rank env initH ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx)))
    (y : Config (Except String Scale.Cursor))
    (st : step (launch tk.L tk.rank env) s
      (.agent (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)) y) :
    y.mem.cell (Layout.numTokensPerRankAddr tk.rank (tk.L.rankBegin bx + tx)) =
      .of .int (tk.L.specNumTokensPerRank
        ⟨tk.L.rankBegin bx + tx, tk.L.rankBegin_add_lt_numRanks ht⟩) := by
  let l := k22WEnvR env
  let σ := k22PMem tk.L tk.L.numRanks tk.rank
  let L := tk.L
  have hh : RankClearBarrier k22WClear := ⟨rfl⟩
  have h256 := tk.h.h256
  have h8e := tk.h.h8
  obtain ⟨-, hstartR⟩ := k22P_startTables tk.hr tk.hw tk.h.hg tk.h.hT tk.h.h4 tk.h.hsm8 tk.h.h8 tk.h.hn
    (by have := tk.h.hnr; omega) (fun _ => Bool.true) l
    (σ := σ) rfl σ k22WCfg k22WClear
  have hscSW := genK22C_hscSW k22DL135StepScoped l σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear
    (k22PThreads_wf _ _ _ _) (fun a _ => k22Worker_allocsScoped a)
  have hsc00 := GeneratedLayout.scopedCursorsW_initial (k22P_scoped_init tk.hr tk.hw tk.h.hg tk.h.hT (fun _ => Bool.true) l
    (σ := σ) rfl σ k22WCfg k22WClear)
  have hP := k22P_hP tk.h tk.hr
  have hros := k22P_hros tk.h tk.hr env
  have hinitK := genK22C_hinitK_of_hinit (L := L)
    (k22WEnvR_roster_hinit env σ (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear L tk.rank).2
  have hall := k22P_hall tk.L tk.L.numRanks tk.rank
  have hviews : ∀ {bx tx : Nat} {a : ScaleArgs} {f : Expr.Frame}, L.smBegin ≤ bx →
      k22PFull L tk.rank a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta tk.rank bx) (tx / 32) tx →
      K22RankLaunchAt k22WCfg k22WClear tk.rank (k22PVals L) (k22PFull L tk.rank) a bx tx f →
      K22RankViews L tk.rank (k22PVals L) a f :=
    fun _ ha _ => k22P_hviews tk.h.hT ha
  have hLb := tk.h.hLb
  obtain ⟨hseg, hmem⟩ := rank_facts tk env initH
  have hR := simReach_rel hr
  obtain ⟨hb, _⟩ := k22Hand_range hR.handRun.choose_spec (by rw [hu]; rfl)
  obtain ⟨hvb, hve, sums⟩ := hmem hr hs hp hu
  have hNT := genK22C_numTokens_of_viewsB tk.h.hSM hstartR hall hviews
  have cells := genK22C_cellsRXBW l σ (k22PFull tk.L tk.rank) k22WCfg k22WClear hh rfl rfl
    L tk.rank initH h256 h8e.le hstartR hseg hscSW hsc00 hros hinitK hP hall hLb hviews hNT
    hr hs hp hu ht
  exact k22P_rank_step_value tk.h hs hb ht hR hp hu hvb hve
    (fun r hl => ⟨(sums ht r hl).1, (sums ht r hl).2.1⟩)
    (fun _ hl => output_dtype hr k22WCfg_loweredAllocs hp (.inr rfl) hl)
    cells st

#axiomsClean k22P_rank_value_reached

private theorem rank_writer {L : LayoutParams} {rank : Rank} {bx tx : Nat}
    (hs : L.smBegin ≤ bx) (ht : tx < L.rankCount bx) (b t j : Nat)
    (ha : K22AccCls L rank b t .store (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) j) :
    b = bx ∧ t = tx := by
  rcases ha with ⟨h, _⟩ | ⟨_, _, (⟨_, h|h⟩ | ⟨_, _, _, _, _, h⟩)⟩ |
    ⟨_, _, (⟨_, _, h⟩ | ⟨hb, hc, h⟩)⟩
  · contradiction
  · cases h
  · cases h
  · exact absurd (congrArg Addr.region h)
      (show ("num_tokens_per_rank" : VeriTile.Triton.RegionName) ≠ "is_token_in_rank" by decide)
  · exact absurd (congrArg Addr.region h)
      (show ("num_tokens_per_rank" : VeriTile.Triton.RegionName) ≠ "num_tokens_per_expert" by decide)
  · exact L.rank_unique hb hs hc ht (congrArg Addr.offset h.symm)

/-- Any generated prefix after the destination's unique writer has
finished already contains the corresponding deduplicated token count. -/
theorem k22P_rank_after_writer (tk : Input) (env : Dist.Launch Unit)
    (r : Fin tk.L.numRanks) {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (done : s.pc (ParamFinal.writer tk (tk.L.smBegin + r.val / tk.L.ranksPerSM)
      (r.val % tk.L.ranksPerSM)) = none) :
    s.mem.cell (Layout.numTokensPerRankAddr tk.rank r.val) =
      .of .int (tk.L.specNumTokensPerRank r) := by
  let L := tk.L
  let bx := L.smBegin + r.val / L.ranksPerSM
  let tx := r.val % L.ranksPerSM
  obtain ⟨hs, hb⟩ := L.rank_bx_bounds r
  have ht := L.rank_col_lt_count r
  have htx : tx < 256 := ht.trans_le ((tk.h.hLb _ hs hb).2.1.trans (by decide))
  let addr := Layout.numTokensPerRankAddr tk.rank r.val
  have hq : Layout.IsK22WrittenAddr L tk.rank addr := .inr (.inr (.inr (.inl ⟨_, r.isLt, rfl⟩)))
  have hw : ∀ b t j, K22AccCls L tk.rank b t .store addr j → b = bx ∧ t = tx := by
    unfold addr
    rw [← L.rank_decomp r]
    exact rank_writer hs ht
  let initH := k22PMem L L.numRanks tk.rank
  refine ParamFinal.finish_value tk env initH hb htx hq rfl rfl hw _ ?_ run done
  intro x u p hr hp hu y st
  have hv := k22P_rank_value_reached tk env initH hs ht hr hp hu y st
  have herr : (⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks ht⟩ : Fin L.numRanks) = r :=
    Fin.ext (L.rank_decomp r)
  change y.mem.cell (Layout.numTokensPerRankAddr tk.rank (L.rankBegin bx + tx)) =
    .of .int (L.specNumTokensPerRank ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks ht⟩) at hv
  rw [herr, show L.rankBegin bx + tx = r.val from L.rank_decomp r] at hv
  exact hv

/-- Rank outputs in every completed run on a single executing rank.
Neither the initial shared counts nor the output values are assumed. -/
theorem k22P_rank_final (tk : Input) (env : Dist.Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (done : Complete s) (r : Fin tk.L.numRanks) :
    s.mem.cell (Layout.numTokensPerRankAddr tk.rank r.val) =
      .of .int (tk.L.specNumTokensPerRank r) :=
  k22P_rank_after_writer tk env r run (done.1 _)

/-- In one completing run the final short CTA's last active writer fires
its second barrier return, destination 10 gets a positive count, and
all 11 destination counts match the specification. -/
theorem k22P_tail_rank_values (env : Dist.Launch Unit) :
    ∃ sched s, Run (launch k22PTail 10 env) (initial k22PTail 10 env) sched s ∧
      Complete s ∧
      (∃ (w : Nat) (e : Emission), s.history[w]? = some (.issued (.thread (Layout.layoutCta 10 10) 0 2) e) ∧
        e.event = SyncCut.half (Layout.layoutCta 10 10) 256 3) ∧
      (∃ n : Nat, 0 < n ∧ s.mem.cell (Layout.numTokensPerRankAddr 10 10) = .of .int (n : Int)) ∧
      ∀ r : Fin k22PTail.numRanks, s.mem.cell (Layout.numTokensPerRankAddr 10 r.val) =
        .of .int (k22PTail.specNumTokensPerRank r) := by
  have hrng : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]; omega
  let tk : Input := ⟨k22PTail, 10, k22PTail_shape, by decide, hrng⟩
  obtain ⟨sched, s, run, hc, waits⟩ := k22P_tail_returns env
  have values := k22P_rank_final tk env run hc
  refine ⟨sched, s, run, hc, waits 10 2 (by decide) (by decide),
    ⟨k22PTail.specNumTokensPerRank ⟨10, by decide⟩, ?_, values (⟨10, by decide⟩ : Fin k22PTail.numRanks)⟩, values⟩
  apply Finset.sum_pos'
  · intro t _; exact Nat.zero_le _
  · exact ⟨⟨30, by decide⟩, Finset.mem_univ _, by decide⟩

#axiomsClean k22P_rank_after_writer
#axiomsClean k22P_rank_final
#axiomsClean k22P_tail_rank_values

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankFinal
