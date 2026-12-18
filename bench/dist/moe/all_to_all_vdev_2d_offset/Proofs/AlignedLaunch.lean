import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExtract
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec

/-! # D2 aligned scan launch probes (#1530), unsigned

The two-rank public V1 geometry with 32 warps. The launch starts from the
compiled scan, after exchange. Only the first emission is read through
`AgentProgram.next`. The longer controls inspect the event addresses requested
by the cursor, without assuming that the barriers can fire. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open AlignedExtract AlignedExtract.Control

abbrev cta : Cta := ⟨0, [0]⟩
abbrev lane (t : Nat) : Agent := .thread cta 0 t
abbrev Shuffle := LanguageExtra.Shuffle → Nat → Nat → Nat → Int

def start (E : Nat) (A : Nat) : Cursor :=
  { work := [.code (v1CompiledAlignedNodes .bf16 "prof" "in" "out" "loc" "psum" "sig"
      "recv" "send" 16 E A 32 Bool.true Bool.false)], wholeSimt := Bool.true }

noncomputable def launch (E : Nat) (sh : Shuffle) (cells : CellWrites) (A : Nat) : Launch Cursor where
  program a := agentProgramLocal { args 0 sh with agent := a }
  start a := match a with
    | .thread c 0 t => if c = cta ∧ t < 1024 then some (start E A) else none
    | _ => none
  symm _ := Bool.true
  -- Match the flat D2 ScanWitnesses launch. Both prefixes are local to rank zero.
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster ctr := if ctr = .phase cta 0 then some ((List.range 1024).map lane) else none
  cells := cells

def state (E : Nat) : DistState where
  numRanks := 2
  cell _ := .of .int 1
  context _ := ⟨(initial E).regs, (initial E).undef, (initial E).numPids⟩

noncomputable def first (L : Launch Cursor) (t : Nat) (s : DistState) : Option Event := do
  let pc ← L.start (lane t)
  match (L.program (lane t)).next pc s with
  | .emitGroup hd [] _ => some hd.event
  | _ => none

noncomputable def prefixAt (E t n : Nat) (value : Int) (sh : Shuffle)
    (cells : CellWrites) : Option (List Event) := do
  let pc ← (launch E sh cells 2).start (lane t)
  project (args t sh) value n pc (initial E)

theorem projects (E t n : Nat) (ht : t < 1024) (value : Int) (sh : Shuffle)
    (cells : CellWrites) :
    prefixAt E t n value sh cells = Control.trace E t n value sh := by
  simp only [prefixAt, launch, lane, ht, and_true, if_true]
  rfl

set_option maxRecDepth 24000
set_option maxHeartbeats 20000000

open Lean Elab Tactic Meta in
local elab "check_first_event" : tactic => liftMetaFinishingTactic fun g => do
  let some (_, lhs, _) := (← whnfR (← g.getType)).eq? | throwError "expected equality"
  g.assign (← mkEqRefl lhs)

theorem invalid_tile_start (sh : Shuffle) (cells : CellWrites) :
    first (launch 2 sh cells 2) 64 (state 2) = some arrival := by
  unfold first launch start
  rw [v1CompiledAlignedNodes_eq]
  check_first_event

theorem last_input_start (cells : CellWrites) :
    first (launch 3 thirdTileShuffle cells 2) 65 (state 3) =
      some (.access .load ⟨.global 0, "out", 5⟩ (.atomic .gpu .relaxed)) := by
  unfold first launch start
  rw [v1CompiledAlignedNodes_eq]
  check_first_event

theorem output_overrun (value : Int) (sh : Shuffle) (cells : CellWrites) :
    prefixAt 2 64 6 value sh cells = some [arrival, gate 1, arrival, gate 2,
      .access .load ⟨.global 0, "psum", 1⟩ (.atomic .gpu .relaxed),
      .access .store ⟨.global 0, "loc", locSize 2⟩ (.atomic .gpu .relaxed)] := by
  rw [projects _ _ _ (by decide)]
  exact (invalidTile value sh).1

theorem partial_overrun (cells : CellWrites) :
    prefixAt 3 65 2 1 thirdTileShuffle cells = some [
      .access .load ⟨.global 0, "out", 5⟩ (.atomic .gpu .relaxed),
      .access .store ⟨.global 0, "psum", psumSize 3⟩ (.atomic .gpu .relaxed)] := by
  rw [projects _ _ _ (by decide)]
  exact shortPartialTable.1

open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

/-- The first projected event really is reached by a successful segment of
the signed machine. This does not discharge any subsequent barrier. -/
theorem reaches_first {A E t : Nat} {sh : Shuffle} {cells : CellWrites} {ev : Event}
    (ht : t < 1024) (hf : first (launch E sh cells A) t (state E) = some ev) :
    ∃ s hd k, Run (launch E sh cells A) ((launch E sh cells A).initial (state E)) [.agent (lane t)] s ∧
      s.pc (lane t) = some (.waiting hd [] k) ∧ hd.event = ev := by
  let a := args t sh
  have hs : (launch E sh cells A).start (lane t) = some (start E A) := by
    simp [launch, lane, ht]
  have hprog : (launch E sh cells A).program (lane t) = agentProgramLocal a := rfl
  unfold first at hf
  rw [hs] at hf
  have hx : ∃ hd k, (agentProgramLocal a).next (start E A) (state E) = .emitGroup hd [] k ∧
      hd.event = ev := by
    rw [hprog] at hf
    cases hh : (agentProgramLocal a).next (start E A) (state E) with
    | finish => simp [hh] at hf
    | emitGroup hd tl k =>
      cases tl with
      | nil => exact ⟨hd, k, rfl, by simpa [hh] using hf⟩
      | cons => simp [hh] at hf
  obtain ⟨hd, k, hnext, he⟩ := hx
  cases hp : prepareLocal a (start E A) (state E) with
  | none => simp [agentProgramLocal, hp] at hnext
  | some cut =>
    have hent : enterDist a (start E A) (state E) = some (state E) := rfl
    have hp' : (start E A).prepare a ((state E).view a.agent) = some cut := hp
    have hr := Cursor.prepare_code_runs hp' (show (start E A).enter ((state E).view a.agent) =
      some ((state E).view a.agent) from rfl)
    have hrun : ((agentProgramLocal a).segment (start E A)).run (state E) =
        some ((state E).setView a.agent cut.evaluated.state) := by
      simp [agentProgramLocal, hp, hent, Segment.ofStmts, hr]
    have st := step.segment (l := launch E sh cells A)
      (s := (launch E sh cells A).initial (state E)) (a := lane t) (pc := start E A)
      (seg := (agentProgramLocal a).segment (start E A))
      (by simp [Launch.initial, hs]) (by rw [hprog]) rfl
      (by
        intro p h
        refine ⟨?_, ?_⟩
        · simp only [Launch.initial, agentProgramLocal, hp, hent, Set.mem_union, Segment.ofStmts,
            Set.mem_setOf_eq] at h
          rcases h with ⟨q, _, rfl⟩ | ⟨q, _, rfl⟩ <;>
            exact ScanExec.accessibleAt_global_symmAll
        · rintro ⟨tr, ht', _⟩
          exact (Nat.lt_irrefl 0) ht')
      hrun
    exact ⟨_, hd, k, .cons st (.nil _), by simp [hprog, Launch.initial, hnext, Next.cursor], he⟩

#axiomsClean reaches_first

#axiomsClean invalid_tile_start
#axiomsClean last_input_start
#axiomsClean output_overrun
#axiomsClean partial_overrun
#print_trust_assumptions partial_overrun

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedLaunch
