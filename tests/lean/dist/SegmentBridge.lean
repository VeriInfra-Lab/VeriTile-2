import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra
import bench.examples.VectorAdd.Kernels

/-! S3.4 (#46) clients of the signed bridge `exec_noSync_eq_exec`. The positive
client is the upstream VectorAdd kernel; the negative one shows that the
no-synchronization hypothesis is needed, on a body holding one `wait` lowered by
the language-extra front end. -/
namespace VeriTile.Tests.SegmentBridge
open VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.Examples.VectorAdd.Kernels (originalKernel)

/-- The upstream VectorAdd kernel (Triton tutorial 01), lowered. -/
private def vectorAdd : Kernel := ((originalKernel 4).toAlgorithm?.toOption).getD default

theorem vectorAdd_lowers : (originalKernel 4).toAlgorithm? = .ok vectorAdd := rfl

/-- Its six statements: program id, offsets, two loads, the sum, the store. -/
theorem vectorAdd_length : vectorAdd.body.length = 6 := rfl

/-- VectorAdd, run as the one segment of a CTA, is upstream `exec`. -/
theorem vectorAdd_bridge (c : Cta) (σ σ' : DistState) (n : Next (List (Stmt ⊕ Emission))) :
    (AgentProgram.ofBody (.cta c)).Step (vectorAdd.body.map Sum.inl) σ σ' n ↔
      (exec vectorAdd (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish :=
  exec_noSync_eq_exec c vectorAdd _ (by simp) (by simp) σ σ' n

/-- The conclusion of the bridge for the empty kernel and the body `[e]`.
That body satisfies `hbody` (it has no statement) but not `hsync`. -/
private def BridgeAt (c : Cta) (e : Emission) : Prop :=
  ∀ σ σ' (n : Next (List (Stmt ⊕ Emission))),
    (AgentProgram.ofBody (.cta c)).Step [.inr e] σ σ' n ↔
      (exec ⟨[], [], []⟩ (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish

private theorem hbody_holds (e : Emission) :
    ([.inr e] : List (Stmt ⊕ Emission)).filterMap Sum.getLeft? = (⟨[], [], []⟩ : Kernel).body := rfl

/-- It fails for every event: the agent runs the empty segment and then emits
`e` instead of finishing. -/
private theorem refuted (c : Cta) (e : Emission) : ¬ BridgeAt c e := by
  intro bridge
  let σ := DistState.single default
  have step : (AgentProgram.ofBody (.cta c)).Step [.inr e] σ
      (σ.setBlock c.rank c.pid (σ.block c.rank c.pid)) (.emitGroup e [] fun _ => []) :=
    ⟨by simp [AgentProgram.ofBody, Segment.ofStmts_run], rfl⟩
  cases ((bridge σ _ _).mp step).2

/-- A polling loop; the front end lowers it to one `wait`. -/
private def spinSource : LanguageExtra.Source := triton { while ld(p) < 1 { } }

private def cta : Cta := ⟨0, [0]⟩

private def flag : Addr := ⟨.global 0, ⟨"flag"⟩, 0⟩

private def spinContext : LanguageExtra.Context Nat where
  agent := .cta cta
  symmetric := fun _ => Bool.true
  evalValue := fun _ _ => some 0
  evalMask := fun _ => some [Bool.true]
  evalWordValue := fun _ => some 1
  laneCount := fun _ => some 1
  evalAddr := fun _ _ => some flag
  threadCoord := fun _ => none

/-- The emissions of the source, one per site that lowers to a single event. -/
private def waits : Option (List Emission) :=
  spinSource.sites.mapM fun site => do
    let .step [event] ← site.call.lower spinContext | none
    return ⟨.cta cta, event, .noValue⟩

theorem oneWait :
    waits.map (·.map (·.event)) = some [.wait (.word flag) .ge 1 (.atomic .gpu .relaxed)] := rfl

/-- The negative example of the acceptance: the front end's one `wait` refutes
the bridge without the no-synchronization hypothesis. -/
theorem needs_noSync :
    ∃ e, waits = some [e] ∧ ¬ BridgeAt cta e :=
  ⟨_, rfl, refuted cta _⟩

#print axioms exec_noSync_eq_exec
#print axioms vectorAdd_lowers
#print axioms vectorAdd_length
#print axioms vectorAdd_bridge
#print axioms oneWait
#print axioms needs_noSync
end VeriTile.Tests.SegmentBridge
