import bench.dist.tutorials.T01.Proofs.Symbolic.SafetyHistory
import bench.dist.tutorials.T01.Proofs.Symbolic.Progress

/-! Fault freedom, data-race freedom and existence of a complete run for
each admissible symbolic host launch. Both wait readings are covered. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open ConsumerOutput (physicalWriter)
open SlotProtocol (Cursors Ordered)
open private t01HB_to_hb from bench.dist.tutorials.T01.Proofs.WholeJudgment
open private not_inFlight_of_noInitiate from bench.dist.tutorials.T01.Proofs.WholeBridge

variable {g : Cfg}

/-- Every reachable prefix of the raw launch is fault-free. -/
theorem hostLaunch_noFault (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f) :
    ¬ Fault (hostLaunch g rd physicalWriter) f := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  let l := hostLaunch g rd physicalWriter
  rintro (⟨a, cursor, hpc, hnostep, hbody⟩ | ⟨o, ho, _⟩)
  · have hex : ∃ q : CTA g, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hpc; cases hpc
    obtain ⟨q, rfl⟩ := hex
    obtain ⟨_, hpcq, _⟩ := inv.ctas q
    rw [hpcq] at hpc
    cases hph : ph q with
    | done => rw [hph] at hpc; cases hpc
    | entry =>
      exact hnostep (step_of_nonWait inv q (by rw [hph]; intro h; cases h) (fun _ h => by rw [hph] at h; cases h))
    | iter j kind =>
      cases kind with
      | waitWait =>
        rw [hph] at hpc
        have hcur : cursor = .waiting (waitEv rd q j) [] (fun _ => curWaitReady q j) :=
          Option.some.inj hpc.symm
        subst hcur
        let d := destRank q
        let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
        obtain ⟨word, hword, _⟩ := stateInv_represented hinit inv d sl
        let thr := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
        by_cases hholds : (waitCmp rd).holds word thr
        · have hfire : Fire l f.toMachine (waitEv rd q j) f.mem f.pending (some (.of .nat word)) := by
            simpa [waitEv, firstWait, sig, d, sl, thr] using
              Fire.wait (l := l) (s := f.toMachine) (ctaAgent q) (.word (sig d sl.val))
                (waitCmp rd) thr (.atomic .sys .acquire) word hword hholds
          exact hnostep (mk_fire_step inv q (waitEv rd q j) (fun _ => curWaitReady q j)
            (by rw [hpcq, hph]; rfl) rfl (waitEv_accessible rd q j) hfire)
        · apply hbody
          refine ⟨?_, [], waitEv rd q j, [], f.toMachine, [], rfl, .nil _, ?_⟩
          · intro x hx
            obtain rfl := List.mem_singleton.mp hx
            exact (show (ctaAgent q).within (ctaAgent q) from rfl)
          · refine ⟨waitEv_accessible rd q j, fun _ p _ _ => not_inFlight_of_noInitiate inv.noInit p, ?_⟩
            exact Or.inr ⟨.word (sig d sl.val), waitCmp rd, thr, .atomic .sys .acquire, word,
              rfl, rfl, hword, hholds⟩
      | waitReady | arrWait | arrReady | phaseWait | phaseReady | shmemWait | shmemReady
      | sysWait | sysReady | setWait | setReady =>
        exact hnostep (step_of_nonWait inv q (by rw [hph]; intro h; cases h)
          (fun _ h => by rw [hph] at h; cases h))
  · rw [inv.pending] at ho; cases ho

/-- The compiled launch is data-race free using program order and
release/acquire synchronization over the physical words. -/
theorem hostLaunch_drf (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    DRF (hostLaunch g rd physicalWriter) initial := by
  intro cs f run
  obtain ⟨_, hinv⟩ := histInv_run rd hinit run
  rintro ⟨(i : Nat), (j : Nat), x, y, p, ak, ak', am, am', hij, hi, hj, hax, hay, hwr, hna, hnhb⟩
  exact hnhb (t01HB_to_hb (hinv.noRace i j x y p ak ak' am am' hij hi hj hax hay hwr hna))

/-- `Completes` for `hostLaunch g rd physicalWriter` from any admissible host initialization
under both `EQ` and `GE`. -/
theorem hostLaunch_completes (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    Completes (hostLaunch g rd physicalWriter) initial := by
  obtain ⟨cs, f, run, hcomp⟩ := canComplete_of_hostInit rd hinit [] _ (.nil _)
  exact ⟨cs, f, run, hcomp, hostLaunch_drf rd hinit cs f run⟩

#axiomsClean hostLaunch_noFault
#print_trust_assumptions hostLaunch_noFault
#axiomsClean hostLaunch_drf
#print_trust_assumptions hostLaunch_drf
#axiomsClean hostLaunch_completes
#print_trust_assumptions hostLaunch_completes

end VeriTile.Bench.T01.Symbolic

#stmtSurfaceSubset VeriTile.Bench.T01.Symbolic.hostLaunch_drf ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter, VeriTile.Bench.T01.Symbolic.Cfg,
   VeriTile.Bench.T01.Symbolic.HostInit, VeriTile.Bench.T01.Symbolic.hostLaunch,
   VeriTile.Dist.DRF, VeriTile.Dist.DistState, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading]

#stmtSurfaceSubset VeriTile.Bench.T01.Symbolic.hostLaunch_noFault ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter, VeriTile.Bench.T01.Symbolic.Cfg,
   VeriTile.Bench.T01.Symbolic.HostInit, VeriTile.Bench.T01.Symbolic.hostLaunch,
   VeriTile.Dist.Config, VeriTile.Dist.DistState, VeriTile.Dist.Fault,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Run, VeriTile.Dist.Schedule]
