import bench.dist.tutorials.T02.Correct
import bench.dist.tutorials.T02.Proofs.Completion

namespace VeriTile.Bench.T02.RouteB.Dispatch
open VeriTile.Dist VeriTile.Triton

/-! The host always launches one CTA per rank. The parameter is the scalar
argument read by the kernel's branch. Both source variants use one scheduler
program. The repaired dispatch can reuse the proof's compact remote-peer job
identifier. When self-transfers are possible, the identifier is the raw
(rank, PID) pair, including the final CTA. -/

structure Encoding (n : Nat) (P : Type) where
  encode : Fin n → Fin n → Option P
  coords : P → Nat × Nat

def remote (n : Nat) : Encoding n (Job n) where
  encode r p := jobAt n (.cta ⟨r,[p]⟩)
  coords j := (j.src, ctaFor n j.src j.dst)

def raw (n : Nat) : Encoding n (Fin n × Fin n) where
  encode r p := some (r,p)
  coords j := (j.1,j.2)

def encoding (n bound : Nat) : (P : Type) × Encoding n P :=
  if bound ≤ n-1 then ⟨Job n, remote n⟩ else ⟨Fin n × Fin n, raw n⟩

def start (n bound : Nat) (e : Encoding n P) : Agent → Option (Option P)
  | .cta ⟨r,[p]⟩ => if hr : r < n then if hp : p < n then
      if p < bound then (e.encode ⟨r,hr⟩ ⟨p,hp⟩).map some else none
    else none else none
  | _ => none

/-- Execute the original guarded quotation and use its event, with its
actual source and destination. Returning from the guard emits nothing. -/
noncomputable def next (n width bound : Nat) (e : Encoding n P) (a : Agent) : Option P → Next (Option P)
  | none => .finish
  | some id =>
    let (r,p) := e.coords id
    if (.cta ⟨r,[p]⟩ : Agent) = a then
      match sourceTrace n r p width bound with
      | some [.mk event none] => .emitGroup ⟨.cta ⟨r,[p]⟩,event,.noValue⟩ [] (fun _ => none)
      | _ => .finish
    else .finish

noncomputable def program (n width bound : Nat) (w : CellWrites) (e : Encoding n P) :
    Launch (Option P) where
  start := start n bound e
  program a := ⟨fun _ => idle a, fun pc _ => next n width bound e a pc⟩
  symm := (RouteB.launch n width w).symm
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

noncomputable def launch (n width bound : Nat) (w : CellWrites) :
    Launch (Option (encoding n bound).1) :=
  program n width bound w (encoding n bound).2

/-- Every physically dispatched CTA takes the branch selected by the same
scalar as the real kernel. The compact encoding recovers the original PID. -/
theorem active_cta (n width bound : Nat) (w : CellWrites) (r p : Fin n)
    (active : p.val < bound) (s : DistState) :
    ∃ id, (launch n width bound w).start (.cta ⟨r,[p]⟩) = some (some id) ∧
      ((launch n width bound w).program (.cta ⟨r,[p]⟩)).next (some id) s =
        .emitGroup ⟨.cta ⟨r,[p]⟩,.initiate (transfer r ((r.val+p.val+1)%n) width),.noValue⟩ []
          (fun _ => none) := by
  let a : Agent := .cta ⟨r,[p]⟩
  let claim (pkg : (P : Type) × Encoding n P) : Prop :=
    let l := program n width bound w pkg.2
    ∃ id, l.start a = some (some id) ∧ (l.program a).next (some id) s =
      .emitGroup ⟨a,.initiate (transfer r ((r.val+p.val+1)%n) width),.noValue⟩ [] (fun _ => none)
  change claim (encoding n bound)
  by_cases short : bound ≤ n-1
  · have e : encoding n bound = ⟨Job n, remote n⟩ := if_pos short
    rw [e]
    have hp : p.val < n-1 := by omega
    obtain ⟨j, hj⟩ : ∃ j, jobAt n a = some j := by simp [jobAt, a, r.isLt, hp]
    have owner := jobAt_sound hj
    simp [Job.owner, a] at owner
    have pid : ctaFor n r j.dst = p := owner.1 ▸ owner.2
    refine ⟨j, ?_, ?_⟩
    · simpa [a, program, start, remote, r.isLt, p.isLt, active] using congrArg (Option.map some) hj
    · simp [program, next, remote, a, owner.1, pid, source_trace _ _ _ _ _ r.isLt, active]
  · have e : encoding n bound = ⟨Fin n × Fin n, raw n⟩ := if_neg short
    rw [e]
    refine ⟨(r,p), ?_, ?_⟩ <;>
      simp [a, program, start, raw, r.isLt, p.isLt, active, next, source_trace _ _ _ _ _ r.isLt]

#axiomsClean active_cta

private theorem start_repaired : start n (n-1) (remote n) a = (jobAt n a).map some := by
  cases a with
  | thread | rank | group => rfl
  | cta c =>
    rcases c with ⟨r,pids⟩
    cases pids with
    | nil => rfl
    | cons p rest =>
      cases rest with
      | cons => rfl
      | nil =>
        by_cases hr : r < n <;> by_cases hp : p < n-1
        · have hn : p < n := by omega
          simp [start, remote, jobAt, hr, hp, hn]
        · simp [start, jobAt, hr, hp]
        · simp [start, jobAt, hr]
        · simp [start, jobAt, hr]

private theorem next_repaired (j : Job n) (a : Agent) :
    next n width (n-1) (remote n) a (some j) =
      (if j.owner = a then .emitGroup (j.emission width) [] (fun _ => none) else .finish) := by
  obtain ⟨active, routed⟩ := routes_to_each_peer j.src j.dst j.remote
  simp [next, remote, source_trace _ _ _ _ _ j.src.isLt, active, routed, Job.owner, Job.emission]

private theorem program_repaired (w : CellWrites) :
    program n width (n-1) w (remote n) = RouteB.launch n width w := by
  unfold program RouteB.launch
  congr 1
  · funext a
    congr 1
    funext pc s
    cases pc with
    | none => rfl
    | some j => exact next_repaired j a
  · funext a
    exact start_repaired

/-- The original host dispatch uses the raw rank and PID pair at positive rank counts. -/
theorem original_start (w : CellWrites) (r p : Fin n) :
    (program n width n w (raw n)).start (.cta ⟨r,[p]⟩) = some (some (r,p)) := by
  simp [program, start, raw, r.isLt, p.isLt]

/-- Each original CTA reads its own label from the same pinned quotation. -/
theorem original_next (w : CellWrites) (s : DistState) (r p : Fin n) :
    ((program n width n w (raw n)).program (.cta ⟨r,[p]⟩)).next (some (r,p)) s =
      .emitGroup ⟨.cta ⟨r,[p]⟩,.initiate (transfer r ((r.val+p.val+1)%n) width),.noValue⟩ []
        (fun _ => none) := by
  simp [program, next, raw, source_trace n r p width n r.isLt, p.isLt]

theorem original_finish (w : CellWrites) (a : Agent) (s : DistState) :
    ((launch 2 width 2 w).program a).next none s = .finish := by rfl

/-- The same extracted source program at the repaired argument implements
every property proved about the remote-peer scheduler, including ones that
inspect the program counter type. -/
theorem of_repaired_source (w : CellWrites) (n width : Nat)
    (property : (P : Type) → Launch P → Prop)
    (holds : property _ (sourceLaunch n width w)) : property _ (launch n width (n-1) w) := by
  let claim (pkg : (P : Type) × Encoding n P) := property _ (program n width (n-1) w pkg.2)
  change claim (encoding n (n-1))
  have layout : encoding n (n-1) = ⟨Job n, remote n⟩ := if_pos (Nat.le_refl _)
  rw [layout]
  dsimp only [claim]
  rwa [program_repaired, ← sourceLaunch_eq]

/-- The strongest signed-machine correctness statement applies directly
to the fixed host argument of the original source. -/
theorem repaired_implementsAll_completes (w : CellWrites) (s : DistState)
    (x : RankTensor n (Fin width × Unit)) (inputs : Inputs x s) :
    ImplementsAll (launch n width (n-1) w) s (fun f => Result x f.mem) ∧
      Completes (launch n width (n-1) w) s :=
  of_repaired_source w n width
    (fun _ l => ImplementsAll l s (fun f => Result x f.mem) ∧ Completes l s)
    (implementsAll_completes w s x inputs)

#axiomsClean repaired_implementsAll_completes

/-- UNSIGNED (#1735). The source dispatch at the repaired host bound can finish
from every reachable prefix, at every rank count and width. -/
theorem repaired_canCompleteFromEveryPrefix (w : CellWrites) (s : DistState) (n width : Nat) :
    CanCompleteFromEveryPrefix (launch n width (n-1) w) s := by
  apply of_repaired_source w n width (fun _ l => CanCompleteFromEveryPrefix l s)
  rw [sourceLaunch_eq]
  exact launch_canCompleteFromEveryPrefix w s n width

#axiomsClean repaired_canCompleteFromEveryPrefix
#print_trust_assumptions repaired_canCompleteFromEveryPrefix

theorem repaired_drf (w : CellWrites) (s : DistState) (n width : Nat) :
    DRF (launch n width (n-1) w) s :=
  of_repaired_source w n width (fun _ l => DRF l s) (source_drf w s n width)

/-- Completion, all-schedule race freedom and all completed physical
results at the repaired value of the explicit dispatch argument. -/
theorem repaired (w : CellWrites) (s : DistState) (x : RankTensor n (Fin width × Unit))
    (inputs : Inputs x s) :
    Completes (launch n width (n-1) w) s ∧ DRF (launch n width (n-1) w) s ∧
      ∀ cs f, Run (launch n width (n-1) w) ((launch n width (n-1) w).initial s) cs f →
        Complete f → Result x f.mem := by
  apply of_repaired_source w n width (fun _ l => Completes l s ∧ DRF l s ∧
    ∀ cs f, Run l (l.initial s) cs f → Complete f → Result x f.mem)
  exact ⟨(correct w s x inputs).1, source_drf w s n width, (correct w s x inputs).2⟩

#axiomsClean of_repaired_source
#axiomsClean repaired_drf
#axiomsClean repaired
end VeriTile.Bench.T02.RouteB.Dispatch
