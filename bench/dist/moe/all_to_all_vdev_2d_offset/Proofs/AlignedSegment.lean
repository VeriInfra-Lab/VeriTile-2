import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedStoreRun

/-! D2 (#1530). Execute a prepared single-site segment on the signed
machine. This step installs any returned scalar, runs the sequential
prefix and stops at the waiting cursor before firing the site. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedSegment
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open AlignedLaunch (cta lane)
open AlignedEntry (args)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

private theorem cells {σ base : DistState} {b : BlockState} {t : Nat}
    (same : σ.cell = base.cell) (mem : b.mem = (base.view (lane t)).mem) :
    (σ.setView (lane t) b).cell = base.cell := by
  funext q
  change (σ.setSubView (lane t) b).cell q = _
  by_cases h : ViewName.Visible (lane t) q
  · rw [DistState.cell_setSubView_of_visible _ (c := cta) rfl _ _ h, mem]
    exact DistState.subView_mem_visible base (c := cta) rfl q h
  · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ h, same]

private theorem entry {σ : DistState} {pc : Cursor} {t n : Nat} {o : WarpPremiseOracle}
    {entered : BlockState}
    (ret : pc.returned = none ∨ ∃ (r : RegName) (v : Int),
      pc.returned = some (⟨r,.int,[]⟩, [(0,.of .int v)]))
    (enter : pc.enter (σ.view (lane t)) = some entered) :
    ∃ start, enterDist (args cta n o t) pc σ = some start ∧
      start.view (lane t) = entered ∧ start.cell = σ.cell ∧
      ∀ i, i ≠ t → start.context (lane i) = σ.context (lane i) := by
  have valid : pc.invalid = Bool.false := by
    cases h : pc.invalid
    · rfl
    · simp [Cursor.enter, h] at enter
  rcases ret with empty | ⟨r, v, scalar⟩
  · refine ⟨σ, by simp [enterDist, empty], ?_, rfl, fun _ _ => rfl⟩
    simpa [Cursor.enter, valid, empty] using enter
  · rw [ScanIter.cursor_enter_int_scalar valid scalar] at enter
    obtain rfl := Option.some.inj enter
    let b := (σ.view (lane t)).setReg r .int [] (Tile.scalar v)
    refine ⟨σ.setView (lane t) b, ?_, ?_, cells rfl rfl, ?_⟩
    · have he := ScanIter.cursor_enter_int_scalar (s := σ.view (lane t)) valid scalar
      simp [enterDist, scalar, show (args cta n o t).agent = lane t from rfl, he, b]
    · change (σ.setSubView (lane t) b).subView (lane t) = _
      rw [DistState.subView_setSubView _ (c := cta) rfl]
      rfl
    · intro i hi
      exact DistState.context_setSubView_ne σ (show lane i ≠ lane t by simp [lane,hi]) b

/-- Issue the sequential prefix, retaining every physical cell and all
other lanes' registers and cursors. No site firing is assumed. -/
theorem issue {l : Launch Cursor} {s : Config Cursor} {pc next : Cursor}
    {t n : Nat} {o : WarpPremiseOracle} {out : Prefix} {g : SiteGroup}
    (prog : l.program (lane t) = agentProgramLocal (args cta n o t))
    (sym : ∀ r, l.symm r = Bool.true)
    (ready : s.pc (lane t) = some (.ready pc)) (clear : ∀ q, ¬ InFlight s.trace q)
    (ret : pc.returned = none ∨ ∃ (r : RegName) (v : Int),
      pc.returned = some (⟨r,.int,[]⟩, [(0,.of .int v)]))
    (tail : g.tail = [])
    (cut : pc.prepare (args cta n o t) (s.mem.view (lane t)) = some ⟨out,some (g,next)⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f rs ws, step l s (.agent (lane t)) f ∧
      f.history = s.history ++ [.segment (lane t) rs ws] ∧ f.pending = s.pending ∧
      f.pc (lane t) = some (.waiting (g.head.emission (lane t)) [] (next.resume g)) ∧
      f.mem.cell = s.mem.cell ∧ f.mem.view (lane t) = out.state ∧
      ∀ i, i ≠ t → f.pc (lane i) = s.pc (lane i) ∧
        (f.mem.view (lane i)).regs = (s.mem.view (lane i)).regs := by
  let a := args cta n o t
  let seg := (agentProgramLocal a).segment pc
  have hp : prepareLocal a pc s.mem = some ⟨out, some (g,next)⟩ := cut
  have init : ∃ b, pc.enter (s.mem.view (lane t)) = some b := by
    unfold Cursor.prepare at cut
    obtain ⟨_, _, work⟩ := Option.bind_eq_some_iff.mp cut
    obtain ⟨b, enter, _⟩ := Option.bind_eq_some_iff.mp work
    exact ⟨b, enter⟩
  obtain ⟨b, enter⟩ := init
  obtain ⟨start, installed, view, frame, other⟩ := entry (n := n) (o := o) ret enter
  let post := start.setView (lane t) out.state
  have code : stepStmts out.code (start.view (lane t)) = some out.state := by
    rw [view]
    exact Cursor.prepare_code_runs cut enter
  have run : seg.run s.mem = some post := by
    simp [seg, agentProgramLocal, hp, show enterDist a pc s.mem = some start from installed,
      Segment.ofStmts]
    exact ⟨out.state, code, rfl⟩
  have action : (l.program (lane t)).next pc s.mem =
      .emitGroup (g.head.emission (lane t)) [] (next.resume g) := by
    rw [prog]
    simp [agentProgramLocal, show prepareLocal (args cta n o t) pc s.mem =
      some ⟨out,some (g,next)⟩ from hp, tail]
    rfl
  have access : ∀ q, q ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt l.symm (lane t) q ∧ ¬ InFlight s.trace q := by
    intro q hq
    refine ⟨?_, clear q⟩
    rw [show l.symm = fun _ => Bool.true from funext sym]
    simp only [seg, agentProgramLocal, hp, show enterDist a pc s.mem = some start from installed,
      Set.mem_union, Segment.ofStmts, Set.mem_setOf_eq] at hq
    rcases hq with ⟨u, _, rfl⟩ | ⟨u, _, rfl⟩ <;> exact ScanExec.accessibleAt_global_symmAll
  have move := step.segment (l := l) (s := s) (a := lane t) (pc := pc) (seg := seg)
    ready (by rw [prog]) rfl access run
  rw [action] at move
  refine ⟨_, seg.reads s.mem, seg.writes s.mem, move, rfl, rfl, ?_, cells frame mem,
    DistState.view_setView_after_stepStmts (a := lane t) (c := cta) rfl start out.code code, ?_⟩
  · simp only [Function.update_self]
    rfl
  · intro i hi
    have different : lane i ≠ lane t := by simp [lane, hi]
    refine ⟨Function.update_of_ne different _ _, ?_⟩
    change ((start.setSubView (lane t) out.state).context (lane i)).regs =
      (s.mem.context (lane i)).regs
    rw [DistState.context_setSubView_ne _ different, other i hi]

#axiomsClean cells
/--
info: Trust assumptions used by cells:
  none
-/
#guard_msgs in
#print_trust_assumptions cells

#axiomsClean entry
/--
info: Trust assumptions used by entry:
  none
-/
#guard_msgs in
#print_trust_assumptions entry

#axiomsClean issue
/--
info: Trust assumptions used by issue:
  none
-/
#guard_msgs in
#print_trust_assumptions issue

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedSegment
