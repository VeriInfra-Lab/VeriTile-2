import VeriTile.Dist.SegmentBridge
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.FrozenSegments
open VeriTile.Dist VeriTile.Triton
noncomputable section

private def c : Cta := ⟨0, [3]⟩
private def worker : Agent := .thread c 2 1
private def initial : DistState := DistState.single default
private def body : List Stmt := [.assign .nat [] "result" (.programId 0)]
private def value (s : DistState) (a : Agent) :=
  ((s.view a).regs .nat [] "result").map (·.data PUnit.unit)

private theorem observed (a : Agent) (owned : a.cta? = some c) (pid : (initial.view a).pids 0 = 3) :
    ∃ b, stepStmts body (initial.view a) = some b ∧ value (initial.setView a b) a = some 3 := by
  have ok : ∃ b, stepStmts body (initial.view a) = some b ∧
      (b.regs .nat [] "result").map (·.data PUnit.unit) = some 3 := by
    simp [body,stepStmts,stepStmt,BlockState.setReg,pid]
  obtain ⟨b,ran,v⟩ := ok
  exact ⟨b,ran,by simpa only [value,DistState.view_setView_after_stepStmts owned initial body ran] using v⟩

/-- The same PID statement runs in the CTA view and in its named thread. Both fresh result registers receive 3. -/
theorem execute_owners :
    (Segment.ofStmts worker body).agent = worker ∧
    value initial (.cta c) = none ∧ value initial worker = none ∧
    (∃ out, (Segment.ofStmts (.cta c) body).run initial = some out ∧ value out (.cta c) = some 3) ∧
    (∃ out, (Segment.ofStmts worker body).run initial = some out ∧ value out worker = some 3) := by
  refine ⟨Segment.ofStmts_agent worker body, by rfl, by rfl, ?_, ?_⟩
  · obtain ⟨b, hb, v⟩ := observed (.cta c) rfl (by rfl)
    exact ⟨_,by rw [Segment.ofStmts_run]; exact congrArg (Option.map _) hb, v⟩
  · obtain ⟨b, hb, v⟩ := observed worker rfl (by rfl)
    exact ⟨_,by rw [Segment.ofStmts_run_view,hb]; rfl,v⟩

/-- Every competing step on this nonempty program must finish in the observed state. -/
theorem unique_finish :
    ∃ out, (AgentProgram.ofBody worker .executingAgent).Step (body.map Sum.inl) initial out .finish ∧
      value out worker = some 3 ∧ ∀ other next,
        (AgentProgram.ofBody worker .executingAgent).Step (body.map Sum.inl) initial other next →
          other = out ∧ next = .finish := by
  obtain ⟨b, hb, v⟩ := observed worker rfl (by rfl)
  have done : (AgentProgram.ofBody worker .executingAgent).Step (body.map Sum.inl) initial (initial.setView worker b) .finish :=
    (AgentProgram.ofBody_step_noSync _ _ _ _ _ _).mpr ⟨by change (stepStmts body (initial.view worker)).map _ = _; rw [hb]; rfl,rfl⟩
  exact ⟨_,done,v,fun _ _ other => AgentProgram.Step.deterministic other done⟩

private def flag : Addr := ⟨.global 1,"signal",7⟩
private def cut : Emission := ⟨worker,.wait (.word flag) .eq 11 (.atomic .sys .acquire),.noValue⟩
private def tailBody : List Stmt := [.assign .nat [] "observed" (.constNat 23)]

/-- The concrete word wait stays between two distinct nonempty statement lists. -/
theorem wait_between :
    slice worker (body.map Sum.inl ++ Sum.inr cut :: tailBody.map Sum.inl) .executingAgent =
      [.inl (Segment.ofStmts worker body), .inr (.wait (.word flag) .eq 11 (.atomic .sys .acquire)),
       .inl (Segment.ofStmts worker tailBody)] := by
  rw [slice_sync _ _ _ _ .executingAgent, slice_noSync _ _ .executingAgent]
  rfl

#axiomsClean execute_owners
#axiomsClean unique_finish
#axiomsClean wait_between

end
end VeriTile.Tests.FrozenSegments
