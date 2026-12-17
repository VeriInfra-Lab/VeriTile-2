import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLaunch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

/-! D2 (#1530). Execute the first load of an active lane in the compiled
aligned scan after exchange. This covers the first segment and the load
itself, stopping before the first shuffle. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedFirstRun
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedExtract AlignedEntry AlignedLoad
open AlignedLaunch (Shuffle cta lane start)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

def initial (width : Nat) : BlockState :=
  (Control.initial 32).setReg "M" .nat [] (Tile.scalar width)

def oracle (sh : Shuffle) : WarpPremiseOracle :=
  { laneId := fun _ t _ => t % 32, shuffle := sh }

noncomputable def launch (width : Nat) (sh : Shuffle) (cells : CellWrites) (A : Nat) : Launch Cursor :=
  { AlignedLaunch.launch 32 sh cells A with
    program := fun a => agentProgramLocal { args cta width (oracle sh) 0 with agent := a } }

def state (width : Nat) : DistState where
  numRanks := width
  cell p := if p.region = "out" then .of .int (Int.ofNat (p.offset + 1)) else .of .int 0
  context _ := ⟨(initial width).regs, (initial width).undef, (initial width).numPids⟩

def storage := v1SourceStorage .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"

def afterRead (v : Int) (A : Nat) : Cursor :=
  { resumePC Bool.false "loc" "psum" A storage with
    returned := some (⟨siteReg (loadId Bool.false) "_result", .int, []⟩, [(0, .of .int v)]) }

def readAt (t off : Nat) : Emission :=
  ⟨lane t, .access .load ⟨.global 0, "out", off⟩ (.atomic .gpu .relaxed), .noValue⟩

set_option maxRecDepth 12000

/-- The complete observable prefix of the scheduled lane at A = 2, including both
the address and the concrete integer saved for the next segment. -/
def Observed (width t off : Nat) (v : Int) (sh : Shuffle) (cells : CellWrites) : Prop :=
  ∃ s rs ws,
    Run (launch width sh cells 2) ((launch width sh cells 2).initial (state width))
      [.agent (lane t), .agent (lane t)] s ∧
    s.history = [.segment (lane t) rs ws, .issued (lane t) (readAt t off)] ∧
    s.mem.cell ⟨.global 0, "out", off⟩ = .of .int v ∧
    s.pc (lane t) = some (.ready (afterRead v 2))

set_option maxHeartbeats 1200000 in
/-- The fired load leaves the evaluated prefix in the lane view. The resumed
cursor carries the integer result and no transfer is pending. -/
theorem run_loaded {A width t off : Nat} (ht : t < 1024) (sh : Shuffle) (cells : CellWrites)
    (out : Prefix)
    (cut : (start 32 A).prepare (args cta width (oracle sh) t) ((state width).view (lane t)) =
      some ⟨out, some (loadSiteGroup (loadId Bool.false) ⟨.global 0, "out", off⟩,
        resumePC Bool.false "loc" "psum" A storage)⟩)
    (mem : out.state.mem = ((state width).view (lane t)).mem) :
    ∃ s rs ws,
      Run (launch width sh cells A) ((launch width sh cells A).initial (state width))
        [.agent (lane t), .agent (lane t)] s ∧
      s.history = [.segment (lane t) rs ws, .issued (lane t) (readAt t off)] ∧
      s.mem.cell ⟨.global 0, "out", off⟩ = .of .int (Int.ofNat (off + 1)) ∧
      s.pc (lane t) = some (.ready (afterRead (Int.ofNat (off + 1)) A)) ∧
      s.pending = [] ∧ s.mem.view (lane t) = out.state := by
  let a := args cta width (oracle sh) t
  let l := launch width sh cells A
  let init := l.initial (state width)
  let seg := (agentProgramLocal a).segment (start 32 A)
  let post := (state width).setView (lane t) out.state
  let p : Addr := ⟨.global 0, "out", off⟩
  let g := loadSiteGroup (loadId Bool.false) p
  let rest := resumePC Bool.false "loc" "psum" A storage
  let k := rest.resume g
  let h := readAt t off
  have hs : l.start (lane t) = some (start 32 A) := by
    simp [l, launch, AlignedLaunch.launch, lane, ht]
  have hprog : l.program (lane t) = agentProgramLocal a := rfl
  have hp : prepareLocal a (start 32 A) (state width) = some ⟨out, some (g,rest)⟩ := cut
  have hent : enterDist a (start 32 A) (state width) = some (state width) := rfl
  have hr := Cursor.prepare_code_runs cut (show (start 32 A).enter ((state width).view (lane t)) =
    some ((state width).view (lane t)) from rfl)
  have hrun : seg.run (state width) = some post := by
    simp [seg, agentProgramLocal, hp, hent, Segment.ofStmts]
    exact ⟨out.state,hr,rfl⟩
  have next : (l.program (lane t)).next (start 32 A) init.mem = .emitGroup h [] k := by
    rw [hprog]
    simp [init, Launch.initial, agentProgramLocal, hp]
    exact ⟨rfl,rfl,rfl⟩
  let mid : Config Cursor := {
    mem := post
    history := [.segment (lane t) (seg.reads init.mem) (seg.writes init.mem)]
    pc := Function.update init.pc (lane t) (some (.waiting h [] k)) }
  have st : step l init (.agent (lane t)) mid := by
    have st := step.segment (l := l) (s := init) (a := lane t) (pc := start 32 A) (seg := seg)
      (by simp [init, Launch.initial, hs]) (by rw [hprog]) rfl
      (by
        intro q hq
        refine ⟨?_, ?_⟩
        · simp only [init, Launch.initial, seg, agentProgramLocal, hp, hent, Set.mem_union,
            Segment.ofStmts, Set.mem_setOf_eq] at hq
          rcases hq with ⟨u, _, rfl⟩ | ⟨u, _, rfl⟩ <;> exact accessibleAt_global_symmAll
        · rintro ⟨tr, htr, _⟩
          exact (Nat.lt_irrefl 0) htr)
      hrun
    rw [next] at st
    exact st
  have value : post.cell p = .of .int (Int.ofNat (off + 1)) := by
    have visible : ViewName.Visible (lane t) p := ViewName.visible_global _ _ _ _
    change ((state width).setSubView (lane t) out.state).cell p = _
    rw [DistState.cell_setSubView_of_visible _ (c := cta) rfl _ _ visible, mem]
    exact (state width).subView_mem_visible (c := cta) rfl p visible
  have fired : FireGroup l (lane t) mid.toMachine [h]
      ⟨post, mid.history ++ [.issued (lane t) h], []⟩ [some (post.cell p)] := by
    refine .cons ?_ ?_ ?_ (.load _ _ _) (.nil _)
    · intro kind q mode hq
      obtain ⟨rfl,rfl,rfl⟩ := Prod.mk.inj (List.mem_singleton.mp hq)
      exact accessibleAt_global_symmAll (a := lane t) (r := "out") (off := off)
    · rintro _ _ _ _ ⟨tr, htr, _⟩
      exact (Nat.lt_irrefl 0) htr
    · simp [PendingFence, mid]
  have fire := step.fire (s := mid) (k := k) (by simp [mid])
    (by intro x hx; obtain rfl := List.mem_singleton.mp hx; rfl) fired
  refine ⟨_, _, _, .cons st (.cons fire (.nil _)), rfl, value, ?_, rfl, ?_⟩
  · simp only [Function.update_self, value]
    rfl
  · exact DistState.view_setView_after_stepStmts (a := lane t) (c := cta) rfl
      (state width) out.code hr

private theorem run_cut {width t off : Nat} (ht : t < 1024) (sh : Shuffle) (cells : CellWrites)
    (out : Prefix)
    (cut : (start 32 2).prepare (args cta width (oracle sh) t) ((state width).view (lane t)) =
      some ⟨out, some (loadSiteGroup (loadId Bool.false) ⟨.global 0, "out", off⟩,
        resumePC Bool.false "loc" "psum" 2 storage)⟩)
    (mem : out.state.mem = ((state width).view (lane t)).mem) :
    Observed width t off (Int.ofNat (off + 1)) sh cells := by
  obtain ⟨s, rs, ws, run, history, value, pc, _, _⟩ := run_loaded (A := 2) ht sh cells out cut mem
  exact ⟨s, rs, ws, run, history, value, pc⟩

/-- From the compiled entry to a fired load on the signed machine.
The cell at index i stores i+1, so distinct indices give distinct results. -/
theorem active_run {width t : Nat} (hw : 16 ≤ width ∧ width ≤ 32) (ht : t < 1024)
    (active : t % 32 < width) (sh : Shuffle) (cells : CellWrites) :
    offset width t < 32 * width ∧
    Observed width t (offset width t) (Int.ofNat (offset width t + 1)) sh cells := by
  obtain ⟨ev, ready, hmem, entry⟩ := compiled_entry_mem .bf16 "prof" "in" "out" "loc" "psum"
    "sig" "recv" "send" 16 32 2 Bool.true Bool.false cta width (oracle sh) width t
    ((state width).view (lane t)) (show 0 < width by omega) ht (by decide) hw rfl rfl rfl rfl
  obtain ⟨bound, out, mem, load⟩ := active_load_mem ready ⟨by omega, hw.2⟩ ht active
    cta width (oracle sh) "loc" "psum" 2 storage
  exact ⟨bound, run_cut ht sh cells out (entry.trans load) (mem.trans hmem)⟩

/-- Last active lane in the final half-full warp. -/
theorem last_input (sh : Shuffle) (cells : CellWrites) :
    Observed 16 1007 511 512 sh cells :=
  (active_run (width := 16) (t := 1007) (by decide) (by decide) (by decide) sh cells).2

/-- The last thread of the CTA participates when the warp is full. -/
theorem full_last_input (sh : Shuffle) (cells : CellWrites) :
    Observed 32 1023 1023 1024 sh cells :=
  (active_run (width := 32) (t := 1023) (by decide) (by decide) (by decide) sh cells).2

#axiomsClean run_loaded
/--
info: Trust assumptions used by run_loaded:
  none
-/
#guard_msgs in
#print_trust_assumptions run_loaded

#axiomsClean run_cut
/--
info: Trust assumptions used by run_cut:
  none
-/
#guard_msgs in
#print_trust_assumptions run_cut

#axiomsClean active_run
/--
info: Trust assumptions used by active_run:
  none
-/
#guard_msgs in
#print_trust_assumptions active_run

#axiomsClean last_input
/--
info: Trust assumptions used by last_input:
  none
-/
#guard_msgs in
#print_trust_assumptions last_input

#axiomsClean full_last_input
/--
info: Trust assumptions used by full_last_input:
  none
-/
#guard_msgs in
#print_trust_assumptions full_last_input

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedFirstRun
