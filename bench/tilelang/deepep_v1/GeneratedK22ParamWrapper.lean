import bench.tilelang.deepep_v1.GeneratedK22ParamCorrect
import bench.tilelang.deepep_v1.GeneratedK22Wrapper

/-! # Symbolic generated K22 on reachable cursors (#2597)

UNSIGNED. The barrier-inserted launch uses the canonical memory and
the full block table of one arbitrary executing rank. The wrapper
keeps the generated program's steps, including their barrier events.
The result is existential progress from every prefix. It does not
assert scheduler fairness, physical termination or SoundLaunch. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamWrapper

open VeriTile.Dist VeriTile.TileLang
open VeriTile.Bench.DeepEP.ReachWrap
open GeneratedK22ParamCorrect (Input k22P_progress k22P_last_return)
open GeneratedK22ParamRankTransfer (launch initial)
open Layout (LayoutParams)

/-- Replay a generated schedule with reachable cursors. Completion agrees
in both directions, and pending transfers and history are preserved. -/
theorem to_wrapper (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s) :
    let l := launch tk.L tk.rank env
    ∃ w, Run (wrapLaunch l) ((wrapLaunch l).initial (k22PMem tk.L tk.L.numRanks tk.rank))
      sched w ∧ CfgRel l w s ∧ w.mem = s.mem ∧ w.history = s.history ∧
      w.pending = s.pending ∧ (Complete w ↔ Complete s) := by
  intro l
  obtain ⟨w, r, h⟩ := wrap_run_rev_initial l run
  exact ⟨w, r, h, congrArg Machine.mem h.1, congrArg Machine.history h.1,
    congrArg Machine.pending h.1, wrap_complete h, wrap_complete_rev h⟩

#axiomsClean to_wrapper

/-- Reachability-carrying launch on the symbolic grid. -/
noncomputable abbrev wrapped (L : LayoutParams) (r : Rank) (env : Launch Unit) :=
  wrapLaunch (launch L r env)

/-- All live threads have issued their final barrier returns. -/
def Returned (L : LayoutParams) (r : Rank) (m : Machine) : Prop :=
  ∀ bx tx : Nat, bx < L.numSMs → tx < 256 →
    ∃ (w : Nat) (e : Emission),
      m.history[w]? = some (.issued (.thread (Layout.layoutCta r bx) (tx / 32) tx) e) ∧
      e.event = Scale.SyncCut.half (Layout.layoutCta r bx) 256 (2 * k22J L bx + 1)

/-- Every complete wrapper schedule includes all the generated final returns. -/
theorem last_returns (tk : Input) (env : Launch Unit)
    {sched : Schedule} {w : Config (RPC (launch tk.L tk.rank env))}
    (run : Run (wrapped tk.L tk.rank env)
      ((wrapped tk.L tk.rank env).initial (k22PMem tk.L tk.L.numRanks tk.rank)) sched w)
    (hc : Complete w) : Returned tk.L tk.rank w.toMachine := by
  obtain ⟨g, rg, he⟩ := wrap_run_sim (wrap_initial_rel _ _) run
  rw [he.1]
  exact k22P_last_return tk env rg (wrap_complete he hc)

/-- No schedule or final-state premise. The existential completion
also carries a race-free history. -/
theorem progress {L : LayoutParams} {r : Rank} (h : K22PShape L) (hr : r < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31) (env : Launch Unit) :
    let l := wrapped L r env
    let m := k22PMem L L.numRanks r
    DRF l m ∧ (∀ sched w, Run l (l.initial m) sched w → ¬ Fault l w) ∧
    CanCompleteFromEveryPrefix l m ∧ Completes l m ∧
    ∀ sched w, Run l (l.initial m) sched w → Complete w → Returned L r w.toMachine := by
  obtain ⟨hd, hf, he, hc⟩ := k22P_progress h hr hrng env
  exact ⟨wrap_drf hd, wrap_not_fault hf, GeneratedK22Wrapper.wrap_prefix he, wrap_completes hc,
    fun _ _ => last_returns ⟨L, r, h, hr, hrng⟩ env⟩

/-- Rank 10 of 11, 257 tokens, 33 experts and top-k 3. Thread 255
on the last partial rank block fires, even though its column is inactive. -/
theorem tail (env : Launch Unit) :
    let l := wrapped k22PTail 10 env
    let m := k22PMem k22PTail 11 10
    ∃ sched w, Run l (l.initial m) sched w ∧ Complete w ∧
      ¬ DataRace l w.history ∧ Returned k22PTail 10 w.toMachine ∧
      ∃ (i : Nat) (e : Emission),
        w.history[i]? = some (.issued (.thread (Layout.layoutCta 10 10) 7 255) e) ∧
        e.event = Scale.SyncCut.half (Layout.layoutCta 10 10) 256 3 := by
  intro l m
  have hrng : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]
    omega
  obtain ⟨-, -, -, ⟨sched, w, run, hc, safe⟩, returns⟩ :=
    progress (r := 10) k22PTail_shape (by decide) hrng env
  have hw := returns sched w run hc
  exact ⟨sched, w, run, hc, safe, hw, hw 10 255 (by decide) (by decide)⟩

#axiomsClean progress
#axiomsClean last_returns
#axiomsClean tail
#print axioms progress
#print axioms tail

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamWrapper
