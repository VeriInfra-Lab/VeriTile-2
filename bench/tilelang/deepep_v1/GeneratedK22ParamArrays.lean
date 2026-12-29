import bench.tilelang.deepep_v1.GeneratedK22ParamRankFinal
import bench.tilelang.deepep_v1.GeneratedK22ParamExpertValue
import bench.tilelang.deepep_v1.GeneratedK22ParamOutput
import bench.tilelang.deepep_v1.GeneratedK22ParamWrapper
import bench.tilelang.deepep_v1.GeneratedK22ParamTokenFinal

/-! # Joint K22 array values for a symbolic single executor (#2597)

UNSIGNED. Each result concerns all three arrays in one final memory.
The frame concerns non-shared, non-local storage only. The literal frame in
`GenK22Post` additionally constrains thread-local scratch.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamArrays

open VeriTile.Dist VeriTile.TileLang
open VeriTile.Bench.DeepEP.ReachWrap
open GeneratedK22ParamCorrect (Input k22P_progress k22P_last_return)
open GeneratedK22ParamRankTransfer (launch initial)
open Layout (LayoutParams)

/-- The value map in the three array clauses. Hand counts use naturals,
the generated program stores signed integers, and flags remain booleans. -/
def encode : Triton.MemCell → Triton.MemCell
  | ⟨.nat, n⟩ => .of .int (n : Int)
  | v => v

/-- Pointwise results at the image of each hand address. -/
def Values (L : LayoutParams) (r : Rank) (m : DistState) : Prop :=
  (∀ e : Fin L.numExperts, m.cell (k22φ L (Layout.numTokensPerExpertAddr r e)) =
      encode (.of .nat (L.specNumTokensPerExpert e))) ∧
  (∀ d : Fin L.numRanks, m.cell (k22φ L (Layout.numTokensPerRankAddr r d)) =
      encode (.of .nat (L.specNumTokensPerRank d))) ∧
  (∀ (t : Fin L.numTokens) (d : Fin L.numRanks),
    m.cell (k22φ L (Layout.isTokenInRankAddr r t d)) =
      encode (.of .bool (L.specIsTokenInRank t d)))

/-- The non-scratch part of the hand frame, with the same written set. -/
def Frame (L : LayoutParams) (r : Rank) (m : DistState) : Prop :=
  ∀ p, (∀ c, p.space ≠ .shared c) → (∀ c t, p.space ≠ .local c t) →
    (∀ q, Layout.IsK22WrittenAddr L r q → p ≠ k22φ L q) →
      m.cell p = (k22PMem L L.numRanks r).cell p

open ParamWrapper (Returned)

def Result (tk : Input) (m : Machine) : Prop :=
  Values tk.L tk.rank m.mem ∧ Frame tk.L tk.rank m.mem ∧ Returned tk.L tk.rank m

theorem prefix_frame (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s) :
    Frame tk.L tk.rank s.mem := by
  intro p hs hl outside
  apply ParamOutput.k22P_frame tk.h tk.hr tk.hrng env run hs hl
  rintro (⟨e, he⟩ | ⟨d, hd⟩ | ⟨t, d, h⟩)
  · exact outside _ (.inr (.inr (.inl ⟨e, e.isLt, rfl⟩))) he
  · exact outside _ (.inr (.inr (.inr (.inl ⟨d, d.isLt, rfl⟩)))) hd
  · exact outside _ (GeneratedK22DrfTransfer.isK22Written_tok _ _ t.isLt d.isLt)
      (h.trans (k22φ_tok _ _ _ _).symm)

theorem complete_result (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) : Result tk s.toMachine := by
  refine ⟨⟨ParamExpert.expert_complete tk env run hc,
    GeneratedK22ParamRankFinal.k22P_rank_final tk env run hc, ?_⟩,
    prefix_frame tk env run, k22P_last_return tk env run hc⟩
  intro t d
  rw [k22φ_tok]
  exact ParamToken.k22P_token_final tk env run hc t d

/-- Both generated and wrapper runs include the same three array results.
Completion is possible from each prefix, without a fairness hypothesis. This does not include SoundLaunch. -/
def Verified {P : Type} (tk : Input) (l : Launch P) : Prop :=
  let m := k22PMem tk.L tk.L.numRanks tk.rank
  DRF l m ∧ (∀ sched s, Run l (l.initial m) sched s → ¬ Fault l s) ∧
    CanCompleteFromEveryPrefix l m ∧ Completes l m ∧
    ∀ sched s, Run l (l.initial m) sched s → Complete s → Result tk s.toMachine

theorem generated (tk : Input) (env : Launch Unit) :
    Verified tk (launch tk.L tk.rank env) := by
  obtain ⟨hd, hf, he, hc⟩ := k22P_progress tk.h tk.hr tk.hrng env
  exact ⟨hd, hf, he, hc, fun _ _ r c => complete_result tk env r c⟩

theorem wrapped (tk : Input) (env : Launch Unit) :
    Verified tk (wrapLaunch (launch tk.L tk.rank env)) := by
  obtain ⟨hd, hf, he, hc, -⟩ := ParamWrapper.progress tk.h tk.hr tk.hrng env
  refine ⟨hd, hf, he, hc, ?_⟩
  intro sched w rw hw
  obtain ⟨g, rg, eq⟩ := wrap_run_sim (wrap_initial_rel _ _) rw
  rw [eq.1]
  exact complete_result tk env rg (wrap_complete eq hw)

/-- One schedule on the symbolic size family's tail instance. The last
token is assigned to rank 9 but not rank 10. Both cells change from
the canonical real zero, and the wrapper preserves the whole machine. -/
theorem tail (env : Launch Unit) :
    let l := launch k22PTail 10 env
    let m := k22PMem k22PTail 11 10
    let p := Addr.mk (.global 10) "is_token_in_rank" 2825
    let q := Addr.mk (.global 10) "is_token_in_rank" 2826
    ∃ sched s w, Run l (l.initial m) sched s ∧ Complete s ∧
      Run (wrapLaunch l) ((wrapLaunch l).initial m) sched w ∧ Complete w ∧
      w.toMachine = s.toMachine ∧ Values k22PTail 10 s.mem ∧
      Frame k22PTail 10 s.mem ∧ Returned k22PTail 10 s.toMachine ∧
      s.mem.cell p = .of .bool Bool.true ∧ s.mem.cell q = .of .bool Bool.false ∧
      s.mem.cell p ≠ m.cell p ∧ s.mem.cell q ≠ m.cell q := by
  intro l m p q
  let tk : Input := ⟨k22PTail, 10, k22PTail_shape, by decide, by
    intro t j
    simp only [k22PTail]
    omega⟩
  obtain ⟨sched, s, run, hc, _⟩ := GeneratedK22ParamCorrect.k22P_tail_returns env
  obtain ⟨w, rw, he⟩ := wrap_run_rev_initial l run
  obtain ⟨values, frame, fired⟩ := complete_result tk env run hc
  have cell (r : Fin k22PTail.numRanks) := values.2.2 ⟨256, by decide⟩ r
  have hp : s.mem.cell p = .of .bool Bool.true := by
    have h := cell ⟨9, by decide⟩
    rw [k22φ_tok] at h
    have flag : k22PTail.specIsTokenInRank ⟨256, by decide⟩ ⟨9, by decide⟩ = Bool.true := by decide
    change s.mem.cell p = .of .bool (k22PTail.specIsTokenInRank ⟨256, by decide⟩ ⟨9, by decide⟩) at h
    exact flag ▸ h
  have hq : s.mem.cell q = .of .bool Bool.false := by
    have h := cell ⟨10, by decide⟩
    rw [k22φ_tok] at h
    have flag : k22PTail.specIsTokenInRank ⟨256, by decide⟩ ⟨10, by decide⟩ = Bool.false := by decide
    change s.mem.cell q = .of .bool (k22PTail.specIsTokenInRank ⟨256, by decide⟩ ⟨10, by decide⟩) at h
    exact flag ▸ h
  refine ⟨sched, s, w, run, hc, rw, wrap_complete_rev he hc, he.1, values,
    frame, fired, hp, hq, ?_, ?_⟩
  · rw [hp]; intro h; cases h
  · rw [hq]; intro h; cases h

#axiomsClean tail
#print axioms tail

#axiomsClean prefix_frame
#axiomsClean complete_result
#axiomsClean generated
#axiomsClean wrapped
#print axioms generated
end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamArrays
