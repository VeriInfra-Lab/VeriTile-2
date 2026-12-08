import bench.dist.tutorials.T01.Proofs.WholeJudgment

namespace VeriTile.Tests.T01WholeJudgment
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput SourceProgress SlotProtocol WholeBridge WholeJudgment

/-- Lane-dependent, sign-flipped, non-constant input fixture: PE 0 carries positive
1-based offsets `(off + 1 : ℝ)` and PE 1 carries negative `-(off + 1 : ℝ)`. The queue
starts at `-99`, the output starts at `0`, and all 64 physical signal words start at
natural `0`, while every launched CTA retains the host entry context. -/
private noncomputable def variedFixture : DistState :=
  { hostState with cell := fun p =>
      match p.region.name, p.space with
      | "signal", _ => .of .nat 0
      | "queue", _ => .real (-99 : ℝ)
      | "input", .global 0 => .real ((p.offset + 1 : Nat) : ℝ)
      | "input", .global 1 => .real (-((p.offset + 1 : Nat) : ℝ))
      | _, _ => .real (0 : ℝ) }

private theorem sameLocal_with_cell (s : DistState) (c : Addr → MemCell) (a : Agent) :
    DistState.SameLocal a s { s with cell := c } := by
  cases a <;> rfl

private theorem varied_hostInit : HostInit variedFixture :=
  ⟨rfl, fun q => sameLocal_with_cell hostState _ (ctaAgent q), fun d p => by fin_cases d <;> rfl⟩

private theorem varied_finiteInput (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane) :
    ∃ v : ℝ, variedFixture.cell (PayloadTrace.inputAddr d i k) = .real v := by
  fin_cases d
  · exact ⟨-(((i.val * tileWidth + k.val + 1 : Nat) : ℝ)), rfl⟩
  · exact ⟨((i.val * tileWidth + k.val + 1 : Nat) : ℝ), rfl⟩

/-- Pinned two-rank host launch (`hostState` / `typedFixture`) on the reachable-cursor
`agentProgramLocal` launch `hostLocalLaunch rd physicalWriter`: for both `EQ` and `GE`,
unconditional `SoundLaunch`, `DRF`, `noFault`, `ImplementsAll`, `Completes`, and
`CanCompleteFromEveryPrefix` hold, and a complete run exists (`hostLocal_completes`,
derived from progress at the empty prefix) with checked FP32 readback of the final lane
(`11` on PE 1, `29` on PE 0) and exact terminal physical signal counts (`128` on slot 8,
`126` on slot 9 on both PEs). -/
theorem host_local_judgment_client (rd : DL.WaitReading) :
    SoundLaunch (hostLocalLaunch rd physicalWriter) ∧
    DRF (hostLocalLaunch rd physicalWriter) hostState ∧
    ImplementsAll (hostLocalLaunch rd physicalWriter) hostState
      (fun f =>
        OutputMatches 2 hostState f.mem ∧
        (∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (Generations.terminalValue p.val)) ∧
        (∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
          Output.fp32At? f.mem ⟨.global d.val, "output", i.val * tileWidth + k.val⟩ =
            some (typedFixture.cell ⟨.global ((d.val + 1) % 2), "input", i.val * tileWidth + k.val⟩))) ∧
    Completes (hostLocalLaunch rd physicalWriter) hostState ∧
    CanCompleteFromEveryPrefix (hostLocalLaunch rd physicalWriter) hostState ∧
    ∃ cs f,
      Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial hostState) cs f ∧
      Complete f ∧
      ¬ DataRace (hostLocalLaunch rd physicalWriter) f.history ∧
      ¬ Fault (hostLocalLaunch rd physicalWriter) f ∧
      (f.mem.cell (sig 0 8)).readAs .nat = some 128 ∧
      (f.mem.cell (sig 0 9)).readAs .nat = some 126 ∧
      (f.mem.cell (sig 1 8)).readAs .nat = some 128 ∧
      (f.mem.cell (sig 1 9)).readAs .nat = some 126 ∧
      Output.fp32At? f.mem ⟨.global 1, "output", 259199⟩ = some (.of .fp32 (some (11 : ℝ))) ∧
      Output.fp32At? f.mem ⟨.global 0, "output", 259199⟩ = some (.of .fp32 (some (29 : ℝ))) := by
  obtain ⟨himpl, hcomp, hcan⟩ := host_local_judgment rd
  obtain ⟨cs, f, hrun, hdone, hdrf⟩ := hcomp
  obtain ⟨_, hwords, hfp⟩ := himpl.2 cs f hrun hdone
  refine ⟨himpl.1.1, himpl.1.2.1, himpl, ⟨cs, f, hrun, hdone, hdrf⟩, hcan,
    cs, f, hrun, hdone, hdrf, himpl.1.2.2 cs f hrun,
    hwords 0 ⟨8, by decide⟩, hwords 0 ⟨9, by decide⟩,
    hwords 1 ⟨8, by decide⟩, hwords 1 ⟨9, by decide⟩,
    by simpa [typedFixture, tileWidth] using hfp 1 ⟨2024, by decide⟩ ⟨127, by decide⟩,
    by simpa [typedFixture, tileWidth] using hfp 0 ⟨2024, by decide⟩ ⟨127, by decide⟩⟩

/-- Direct theorems on `hostLaunch rd physicalWriter`: `DRF`, `noFault`, `Completes`
(a complete run exists, derived from progress at the empty prefix), and
`CanCompleteFromEveryPrefix` hold directly on `hostLaunch`, while `SoundLaunch` is
explicitly refuted by `hostLaunch_not_soundLaunch` (#1047 `agentProgram` `numRanks` guard). -/
theorem host_raw_judgment_client (rd : DL.WaitReading) :
    DRF (hostLaunch rd physicalWriter) hostState ∧
    (∀ cs f, Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial hostState) cs f →
      ¬ Fault (hostLaunch rd physicalWriter) f) ∧
    Completes (hostLaunch rd physicalWriter) hostState ∧
    CanCompleteFromEveryPrefix (hostLaunch rd physicalWriter) hostState ∧
    ¬ SoundLaunch (hostLaunch rd physicalWriter) :=
  ⟨hostLaunch_drf rd hostInit_hostState,
   fun _ _ run => hostLaunch_noFault rd hostInit_hostState run,
   hostLaunch_completes rd hostInit_hostState,
   host_canComplete rd,
   hostLaunch_not_soundLaunch rd physicalWriter⟩

/-- Non-constant, lane-dependent, sign-flipped full distributed judgment under both `EQ`
and `GE` on `hostLocalLaunch rd physicalWriter`: proves `ImplementsAll`, `Completes`
(a complete run exists, derived from progress at the empty prefix), and
`CanCompleteFromEveryPrefix`, and verifies distinct outputs across item 0, slot-0 reuse
(item 32), and final item 2024 lane 127 on both PEs alongside terminal signal counts. -/
theorem varied_local_judgment_client (rd : DL.WaitReading) :
    ImplementsAll (hostLocalLaunch rd physicalWriter) variedFixture
      (fun f => OutputMatches 2 variedFixture f.mem ∧
        ∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (Generations.terminalValue p.val)) ∧
    Completes (hostLocalLaunch rd physicalWriter) variedFixture ∧
    CanCompleteFromEveryPrefix (hostLocalLaunch rd physicalWriter) variedFixture ∧
    ∃ cs f,
      Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial variedFixture) cs f ∧
      Complete f ∧
      ¬ DataRace (hostLocalLaunch rd physicalWriter) f.history ∧
      ¬ Fault (hostLocalLaunch rd physicalWriter) f ∧
      (f.mem.cell (sig 1 8)).readAs .nat = some 128 ∧
      (f.mem.cell (sig 1 9)).readAs .nat = some 126 ∧
      f.mem.cell ⟨.global 1, "output", 0⟩ = .real (1 : ℝ) ∧
      f.mem.cell ⟨.global 0, "output", 0⟩ = .real (-1 : ℝ) ∧
      f.mem.cell ⟨.global 1, "output", 4096⟩ = .real (4097 : ℝ) ∧
      f.mem.cell ⟨.global 0, "output", 4096⟩ = .real (-4097 : ℝ) ∧
      f.mem.cell ⟨.global 1, "output", 259199⟩ = .real (259200 : ℝ) ∧
      f.mem.cell ⟨.global 0, "output", 259199⟩ = .real (-259200 : ℝ) := by
  obtain ⟨himpl, hcomp, hcan⟩ := hostLocal_judgment rd varied_hostInit varied_finiteInput
  obtain ⟨cs, f, hrun, hdone, hdrf⟩ := hcomp
  obtain ⟨hout, hwords⟩ := himpl.2 cs f hrun hdone
  refine ⟨himpl, ⟨cs, f, hrun, hdone, hdrf⟩, hcan,
    cs, f, hrun, hdone, hdrf, himpl.1.2.2 cs f hrun,
    hwords 1 ⟨8, by decide⟩, hwords 1 ⟨9, by decide⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hout 1 ⟨0, by decide⟩ ⟨0, by decide⟩
    simpa [variedFixture, tileWidth] using h
  · have h := hout 0 ⟨0, by decide⟩ ⟨0, by decide⟩
    simpa [variedFixture, tileWidth] using h
  · have h := hout 1 ⟨32, by decide⟩ ⟨0, by decide⟩
    simpa [variedFixture, tileWidth] using h.trans (by simp [variedFixture, tileWidth]; norm_num)
  · have h := hout 0 ⟨32, by decide⟩ ⟨0, by decide⟩
    simpa [variedFixture, tileWidth] using h.trans (by simp [variedFixture, tileWidth]; norm_num)
  · have h := hout 1 ⟨2024, by decide⟩ ⟨127, by decide⟩
    simpa [variedFixture, tileWidth] using h.trans (by simp [variedFixture, tileWidth]; norm_num)
  · have h := hout 0 ⟨2024, by decide⟩ ⟨127, by decide⟩
    simpa [variedFixture, tileWidth] using h.trans (by simp [variedFixture, tileWidth]; norm_num)

/-- Explicit instantiations for both wait readings (`EQ` and `GE`) on both fixtures. -/
theorem eq_and_ge_judgments :
    Safe (hostLocalLaunch .eq physicalWriter) hostState ∧
    Safe (hostLocalLaunch .ge physicalWriter) hostState ∧
    Safe (hostLocalLaunch .eq physicalWriter) variedFixture ∧
    Safe (hostLocalLaunch .ge physicalWriter) variedFixture ∧
    Completes (hostLocalLaunch .eq physicalWriter) hostState ∧
    Completes (hostLocalLaunch .ge physicalWriter) hostState ∧
    Completes (hostLocalLaunch .eq physicalWriter) variedFixture ∧
    Completes (hostLocalLaunch .ge physicalWriter) variedFixture :=
  ⟨(host_local_judgment_client .eq).2.2.1.1,
   (host_local_judgment_client .ge).2.2.1.1,
   (varied_local_judgment_client .eq).1.1,
   (varied_local_judgment_client .ge).1.1,
   (host_local_judgment_client .eq).2.2.2.1,
   (host_local_judgment_client .ge).2.2.2.1,
   (varied_local_judgment_client .eq).2.1,
   (varied_local_judgment_client .ge).2.1⟩

#print_trust_assumptions host_local_judgment_client
#axiomsClean host_local_judgment_client
#print_trust_assumptions host_raw_judgment_client
#axiomsClean host_raw_judgment_client
#print_trust_assumptions varied_local_judgment_client
#axiomsClean varied_local_judgment_client
#print_trust_assumptions eq_and_ge_judgments
#axiomsClean eq_and_ge_judgments

end VeriTile.Tests.T01WholeJudgment
