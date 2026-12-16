import bench.dist.tutorials.T01.Proofs.Symbolic.Simulation
import bench.dist.tutorials.T01.Proofs.Symbolic.Safety

/-! #1809. The combined judgment for the local implementation, with every rank and payload index quantified. -/

namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open VeriTile.Bench.T01.Fixed.SlotProtocol (Cursors Ordered copies)
open VeriTile.Bench.T01.Fixed.ConsumerOutput
open private blockedGroup_transport from bench.dist.tutorials.T01.Proofs.WholeJudgment
variable {g : Cfg}

theorem dataRace_local_iff_raw (rd : DL.WaitReading) (w : CellWrites) (h : History) :
    DataRace (hostLocalLaunch g rd w) h ↔ DataRace (hostLaunch g rd w) h := Iff.rfl

/-- Data-race freedom (`DRF`) on `hostLocalLaunch g rd physicalWriter` for any admissible host
initialization, under both `EQ` and `GE`. -/
theorem hostLocal_drf (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    DRF (hostLocalLaunch g rd physicalWriter) initial := by
  intro cs fL runL
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  have hhist : fL.history = fR.history := congrArg Machine.history hsim.machine
  rw [hhist, dataRace_local_iff_raw]
  exact hostLaunch_drf rd hinit cs fR runR

/-- Fault freedom (`¬ Fault`) on every reachable prefix of `hostLocalLaunch g rd physicalWriter`
from any admissible host initialization, under both `EQ` and `GE`. -/
theorem hostLocal_noFault (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {fL : Config (T01LocalState g rd)}
    (runL : Run (hostLocalLaunch g rd physicalWriter) ((hostLocalLaunch g rd physicalWriter).initial initial) cs fL) :
    ¬ Fault (hostLocalLaunch g rd physicalWriter) fL := by
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit runR
  intro hfaultL
  apply hostLaunch_noFault rd hinit runR
  rcases hfaultL with ⟨a, curL, hpcL, hnostepL, hbodyL⟩ | ⟨o, ho, hpf⟩
  · left
    have hs := hsim.pc a
    rw [hpcL] at hs
    cases hpcR : fR.pc a with
    | none => rw [hpcR] at hs; cases curL <;> exact False.elim hs
    | some curR =>
      rw [hpcR] at hs
      have hnostepR : ¬ ∃ next, step (hostLaunch g rd physicalWriter) fR (.agent a) next := by
        rintro ⟨tR, stR⟩
        obtain ⟨tL, stL, _⟩ := simConfig_step_backward hsim inv.numRanks stR
        exact hnostepL ⟨tL, stL⟩
      refine ⟨a, curR, hpcR, hnostepR, ?_⟩
      cases curL with
      | ready st =>
        cases curR with
        | ready pc => trivial
        | waiting => exact False.elim hs
      | waiting hd tl k =>
        cases curR with
        | ready => exact False.elim hs
        | waiting hdR tlR kR =>
          obtain ⟨rfl, rfl, _⟩ := hs
          intro ⟨hown, hblk⟩
          apply hbodyL
          refine ⟨hown, ?_⟩
          rw [hsim.machine]
          exact blockedGroup_transport (l1 := hostLaunch g rd physicalWriter)
            (l2 := hostLocalLaunch g rd physicalWriter) rfl rfl rfl hblk
  · rw [congrArg Machine.pending hsim.machine] at ho
    rw [inv.pending] at ho; cases ho

/-- `Safe` (`SoundLaunch ∧ DRF ∧ noFault`) on `hostLocalLaunch g rd physicalWriter` for any
admissible host initialization, under both `EQ` and `GE`. -/
theorem hostLocal_safe (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    Safe (hostLocalLaunch g rd physicalWriter) initial :=
  ⟨hostLocalLaunch_sound g rd physicalWriter,
   hostLocal_drf rd hinit,
   fun _ _ runL => hostLocal_noFault rd hinit runL⟩

/-- Safety, terminal counts per physical slot and output readback on every rank. -/
theorem hostLocal_implementsAll (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    (hfin : ∀ (d : Fin g.n) (i : Item g) (k : Lane),
      ∃ v : ℝ, initial.cell (inputAddr d i k) = .real v) :
    ImplementsAll (hostLocalLaunch g rd physicalWriter) initial
      (fun f => OutputMatches g initial f.mem ∧
        ∀ (d : Fin g.n) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (2 * ((g.D + 31 - p.val) / 32))) := by
  refine ⟨hostLocal_safe rd hinit, fun cs fL runL hcompL => ?_⟩
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  have hcompR : Complete fR := (simConfig_complete hsim).mp hcompL
  have hmem : fL.mem = fR.mem := congrArg Machine.mem hsim.machine
  rw [hmem]
  exact ⟨complete_output_matches rd hinit hfin runR hcompR,
         complete_terminal_words rd hinit runR hcompR⟩

/-- `CanCompleteFromEveryPrefix` on `hostLocalLaunch g rd physicalWriter` for any admissible
host initialization, under both `EQ` and `GE`. -/
theorem hostLocal_canComplete (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    CanCompleteFromEveryPrefix (hostLocalLaunch g rd physicalWriter) initial := by
  intro cs fL runL
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit runR
  obtain ⟨rest, gR, contR, hcompR⟩ := canComplete_of_hostInit rd hinit cs fR runR
  obtain ⟨gL, contL, hsimG⟩ := hostLocal_sim_backward_from hsim inv contR
  exact ⟨rest, gL, contL, (simConfig_complete hsimG).mpr hcompR⟩

/-- `Completes` on `hostLocalLaunch g rd physicalWriter` for any admissible host initialization,
under both `EQ` and `GE`. -/
theorem hostLocal_completes (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    Completes (hostLocalLaunch g rd physicalWriter) initial := by
  obtain ⟨cs, fL, runL, hcompL⟩ := hostLocal_canComplete rd hinit [] _ (.nil _)
  exact ⟨cs, fL, runL, hcompL, hostLocal_drf rd hinit cs fL runL⟩

/-- Full combined distributed judgment on
`hostLocalLaunch g rd physicalWriter` for any admissible host initialization with finite inputs,
under both `EQ` and `GE`. -/
theorem hostLocal_judgment (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    (hfin : ∀ (d : Fin g.n) (i : Item g) (k : Lane),
      ∃ v : ℝ, initial.cell (inputAddr d i k) = .real v) :
    ImplementsAll (hostLocalLaunch g rd physicalWriter) initial
      (fun f => OutputMatches g initial f.mem ∧
        ∀ (d : Fin g.n) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (2 * ((g.D + 31 - p.val) / 32))) ∧
    Completes (hostLocalLaunch g rd physicalWriter) initial ∧
    CanCompleteFromEveryPrefix (hostLocalLaunch g rd physicalWriter) initial :=
  ⟨hostLocal_implementsAll rd hinit hfin,
   hostLocal_completes rd hinit,
   hostLocal_canComplete rd hinit⟩

/-- Output correctness at the finite, two-valued physical fixture. -/
theorem host_complete_output_matches (g : Cfg) (rd : DL.WaitReading) {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter)
      ((hostLaunch g rd physicalWriter).initial (hostState g)) cs f)
    (hcomp : Complete f) :
    OutputMatches g (hostState g) f.mem :=
  complete_output_matches rd (hostInit_hostState g) (finiteInput_hostState g) run hcomp

#axiomsClean host_complete_output_matches
#print_trust_assumptions host_complete_output_matches
#axiomsClean dataRace_local_iff_raw
#print_trust_assumptions dataRace_local_iff_raw
#axiomsClean hostLocal_drf
#print_trust_assumptions hostLocal_drf
#axiomsClean hostLocal_noFault
#print_trust_assumptions hostLocal_noFault
#axiomsClean hostLocal_safe
#print_trust_assumptions hostLocal_safe
#axiomsClean hostLocal_implementsAll
#print_trust_assumptions hostLocal_implementsAll
#axiomsClean hostLocal_canComplete
#print_trust_assumptions hostLocal_canComplete
#axiomsClean hostLocal_completes
#print_trust_assumptions hostLocal_completes
#axiomsClean hostLocal_judgment
#print_trust_assumptions hostLocal_judgment

end VeriTile.Bench.T01.Symbolic

#stmtSurfaceSubset VeriTile.Bench.T01.Symbolic.host_complete_output_matches ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter, VeriTile.Bench.T01.Symbolic.Cfg,
   VeriTile.Bench.T01.Symbolic.OutputMatches, VeriTile.Bench.T01.Symbolic.hostLaunch,
   VeriTile.Bench.T01.Symbolic.hostState, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Run, VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T01.Symbolic.hostLocal_judgment ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter, VeriTile.Bench.T01.Fixed.slots,
   VeriTile.Bench.T01.Symbolic.Cfg, VeriTile.Bench.T01.Symbolic.Cfg.D,
   VeriTile.Bench.T01.Symbolic.Cfg.n, VeriTile.Bench.T01.Symbolic.HostInit,
   VeriTile.Bench.T01.Symbolic.Item, VeriTile.Bench.T01.Symbolic.Lane,
   VeriTile.Bench.T01.Symbolic.OutputMatches, VeriTile.Bench.T01.Symbolic.T01LocalState,
   VeriTile.Bench.T01.Symbolic.hostLocalLaunch, VeriTile.Bench.T01.Symbolic.inputAddr,
   VeriTile.Bench.T01.Symbolic.sig, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Machine.mem, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.MemCell.real, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]
