/- #818, the rank-agent question (owner's decision of 2026-12-02, option (0): no
rule is added). Regressions from the owner's probe `ProbeA1.lean`, posted on #818:

- `rank_step_identity`: under `SoundLaunch`, an executed segment step of a rank
  agent leaves memory unchanged;
- `ready_fail_fault`: a ready agent whose segment fails is a `Fault`;
- `ready_owner_fault`: a ready agent whose segment names another agent is a `Fault`.

`single_not_sound` records why the B round lists the scope of `footprints`: the
field quantifies over all agents, so the signed `singleLaunch` is not a
`SoundLaunch` whenever its kernel changes a rank-0 cell. -/
import VeriTile.Dist.Judgment
import VeriTile.Equiv.Judgment
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.RankSegment
open VeriTile.Dist

variable {P : Type}

/-- Under `SoundLaunch`, an executed segment step of a rank agent leaves memory unchanged. -/
theorem rank_step_identity {l : Launch P} (sound : SoundLaunch l) {c c' : Config P} {r : Rank}
    {pc : P} (ready : c.pc (.rank r) = some (.ready pc)) (mv : step l c (.agent (.rank r)) c') :
    c'.mem = c.mem := by
  cases mv with
  | segment atPC code owner access success =>
    subst code
    obtain ⟨b, eq⟩ := ((sound.footprints _ _).confined _ _ success).1
    rw [owner] at eq
    simpa [DistState.setView] using eq
  | fire atPC _ _ => rw [ready] at atPC; cases atPC

/-- A ready agent whose segment fails is a `Fault`. -/
theorem ready_fail_fault (l : Launch P) (c : Config P) (a : Agent) (pc : P)
    (ready : c.pc a = some (.ready pc)) (fail : ((l.program a).segment pc).run c.mem = none) :
    Fault l c := by
  refine .inl ⟨a, .ready pc, ready, ?_, trivial⟩
  rintro ⟨n, mv⟩
  cases mv with
  | segment atPC code owner access success =>
    rw [ready] at atPC; cases atPC; subst code; rw [fail] at success; cases success
  | fire atPC _ _ => rw [ready] at atPC; cases atPC

/-- A ready agent whose segment names another agent is a `Fault`: the program
index and `seg.agent` coincide on every executed segment. -/
theorem ready_owner_fault (l : Launch P) (c : Config P) (a : Agent) (pc : P)
    (ready : c.pc a = some (.ready pc)) (ne : ((l.program a).segment pc).agent ≠ a) :
    Fault l c := by
  refine .inl ⟨a, .ready pc, ready, ?_, trivial⟩
  rintro ⟨n, mv⟩
  cases mv with
  | segment atPC code owner access success =>
    rw [ready] at atPC; cases atPC; subst code; exact ne owner
  | fire atPC _ _ => rw [ready] at atPC; cases atPC

open VeriTile.Equiv VeriTile.Triton in
/-- The signed `singleLaunch` is not a `SoundLaunch` whenever the kernel changes a
rank-0 cell: `footprints` quantifies over every agent, including the rank agent
that `singleLaunch` gives the whole kernel. -/
theorem single_not_sound (w : CellWrites) (R) (k) (s : BlockState) (d : DistState) (f : BlockState)
    (h : execR R k { s with mem := rankZeroMemory d.cell } = some f)
    (p : Addr) (hp : p.space = .global 0) (ne : f.mem p.region p.offset ≠ d.cell p) :
    ¬ SoundLaunch (singleLaunch w R k s) := by
  intro sound
  obtain ⟨b, eq⟩ := ((sound.footprints (.rank 0) ()).confined d
    { d with cell := fun p => if p.space = .global 0 then f.mem p.region p.offset else d.cell p }
    (by simp [singleLaunch, h])).1
  have e := congrArg (fun x => x.cell p) eq
  simp [DistState.setView, hp] at e
  exact ne e

#axiomsClean rank_step_identity
#axiomsClean ready_fail_fault
#axiomsClean ready_owner_fault
#axiomsClean single_not_sound

end VeriTile.Tests.RankSegment
