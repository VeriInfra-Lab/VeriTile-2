import bench.dist.tutorials.T01.Proofs.WholeBridge

namespace VeriTile.Tests.T01WholeBridge
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput SourceProgress SlotProtocol WholeBridge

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

/-- Pinned two-rank host launch (`hostState` / `typedFixture`): for both `EQ` and `GE`,
signed all-prefix progress holds and a complete run exists (`host_completes`, derived from
progress at the empty prefix) reaching `Complete` with the exact terminal signal table
(`128` on slot 8, `126` on slot 9 on both PEs), checked FP32 readback of the final lane
(`11` on PE 1, `29` on PE 0), and non-trivial `SourceExit` witnesses for producer `(0, 0)`
and consumer `(1, 16)`. -/
theorem host_whole_bridge_client (rd : DL.WaitReading) :
    CanCompleteFromEveryPrefix (hostLaunch rd physicalWriter) hostState ∧
    ∃ cs f,
      Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial hostState) cs f ∧
      Complete f ∧
      (f.mem.cell (sig 0 8)).readAs .nat = some 128 ∧
      (f.mem.cell (sig 0 9)).readAs .nat = some 126 ∧
      (f.mem.cell (sig 1 8)).readAs .nat = some 128 ∧
      (f.mem.cell (sig 1 9)).readAs .nat = some 126 ∧
      Output.fp32At? f.mem ⟨.global 1, "output", 259199⟩ = some (.of .fp32 (some (11 : ℝ))) ∧
      Output.fp32At? f.mem ⟨.global 0, "output", 259199⟩ = some (.of .fp32 (some (29 : ℝ))) ∧
      SourceExit rd hostState (0, ⟨0, by decide⟩) cs f ∧
      SourceExit rd hostState (1, ⟨16, by decide⟩) cs f := by
  refine ⟨host_canComplete rd, ?_⟩
  obtain ⟨cs, f, hrun, hcomp, hwords, _, hexits⟩ := host_completes rd
  refine ⟨cs, f, hrun, hcomp, ?_, ?_, ?_, ?_, ?_, ?_, hexits (0, ⟨0, by decide⟩), hexits (1, ⟨16, by decide⟩)⟩
  · exact hwords 0 ⟨8, by decide⟩
  · exact hwords 0 ⟨9, by decide⟩
  · exact hwords 1 ⟨8, by decide⟩
  · exact hwords 1 ⟨9, by decide⟩
  · exact host_complete_fp32_output rd hrun hcomp 1 ⟨2024, by decide⟩ ⟨127, by decide⟩
  · exact host_complete_fp32_output rd hrun hcomp 0 ⟨2024, by decide⟩ ⟨127, by decide⟩

/-- Non-constant, lane-dependent, sign-flipped whole-source witness under both `EQ` and
`GE`: discharges `CanCompleteFromEveryPrefix`, every `CanRetireCTA`, and
`CanDrainAfterRoster`, and shows a complete run exists (`host_completes`, derived from
progress at the empty prefix) verifying distinct outputs across item 0, slot-0 reuse
(item 32), and final item 2024 lane 127 on both PEs, alongside the terminal signal words
and `SourceExit` instances. -/
theorem varied_whole_bridge_client (rd : DL.WaitReading) :
    CanCompleteFromEveryPrefix (hostLaunch rd physicalWriter) variedFixture ∧
    (∀ q : CTA, CanRetireCTA rd variedFixture q) ∧
    CanDrainAfterRoster rd variedFixture ∧
    ∃ cs f,
      Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial variedFixture) cs f ∧
      Complete f ∧
      (f.mem.cell (sig 1 8)).readAs .nat = some 128 ∧
      (f.mem.cell (sig 1 9)).readAs .nat = some 126 ∧
      f.mem.cell ⟨.global 1, "output", 0⟩ = .real (1 : ℝ) ∧
      f.mem.cell ⟨.global 0, "output", 0⟩ = .real (-1 : ℝ) ∧
      f.mem.cell ⟨.global 1, "output", 4096⟩ = .real (4097 : ℝ) ∧
      f.mem.cell ⟨.global 0, "output", 4096⟩ = .real (-4097 : ℝ) ∧
      f.mem.cell ⟨.global 1, "output", 259199⟩ = .real (259200 : ℝ) ∧
      f.mem.cell ⟨.global 0, "output", 259199⟩ = .real (-259200 : ℝ) ∧
      SourceExit rd variedFixture (0, ⟨0, by decide⟩) cs f ∧
      SourceExit rd variedFixture (1, ⟨16, by decide⟩) cs f := by
  have hcan := canComplete_of_hostInit rd varied_hostInit
  refine ⟨hcan, fun q => canRetireCTA_of_hostInit rd varied_hostInit q,
    canDrainAfterRoster_of_hostInit rd varied_hostInit, ?_⟩
  obtain ⟨cs, f, hrun, hcomp⟩ := hcan [] _ (.nil _)
  have hwords := complete_terminal_words rd varied_hostInit hrun hcomp
  have hout := complete_output_matches rd varied_hostInit varied_finiteInput hrun hcomp
  refine ⟨cs, f, hrun, hcomp, hwords 1 ⟨8, by decide⟩, hwords 1 ⟨9, by decide⟩, ?_, ?_, ?_, ?_, ?_, ?_,
    source_exit_of_run rd (0, ⟨0, by decide⟩) hrun (hcomp.1 _),
    source_exit_of_run rd (1, ⟨16, by decide⟩) hrun (hcomp.1 _)⟩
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

/-- Explicit instantiations for both wait readings (`EQ` and `GE`). -/
theorem eq_and_ge_clients :
    (CanCompleteFromEveryPrefix (hostLaunch .eq physicalWriter) hostState) ∧
    (CanCompleteFromEveryPrefix (hostLaunch .ge physicalWriter) hostState) ∧
    (CanCompleteFromEveryPrefix (hostLaunch .eq physicalWriter) variedFixture) ∧
    (CanCompleteFromEveryPrefix (hostLaunch .ge physicalWriter) variedFixture) :=
  ⟨(host_whole_bridge_client .eq).1, (host_whole_bridge_client .ge).1,
   (varied_whole_bridge_client .eq).1, (varied_whole_bridge_client .ge).1⟩

#print_trust_assumptions host_whole_bridge_client
#axiomsClean host_whole_bridge_client
#print_trust_assumptions varied_whole_bridge_client
#axiomsClean varied_whole_bridge_client
#print_trust_assumptions eq_and_ge_clients
#axiomsClean eq_and_ge_clients

end VeriTile.Tests.T01WholeBridge
