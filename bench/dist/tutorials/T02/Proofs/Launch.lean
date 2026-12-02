import bench.dist.tutorials.T02.Proofs.Delivery

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

structure Job (n : Nat) where
  src : Fin n
  dst : Fin n
  remote : src ≠ dst
  deriving DecidableEq

def Job.owner (j : Job n) : Agent := .cta ⟨j.src, [ctaFor n j.src j.dst]⟩

def jobAt (n : Nat) : Agent → Option (Job n)
  | .cta ⟨r,[p]⟩ =>
    if hr : r < n then
      if hp : p < n-1 then
        some ⟨⟨r,hr⟩, ⟨(r+p+1)%n, Nat.mod_lt _ (by omega)⟩, fun h =>
          active_excludes_self ⟨r,hr⟩ p hp (congrArg Fin.val h.symm)⟩
      else none
    else none
  | _ => none

theorem jobAt_owner (j : Job n) : jobAt n j.owner = some j := by
  obtain ⟨src, dst, remote⟩ := j
  obtain ⟨active, correct⟩ := routes_to_each_peer src dst remote
  simp [Job.owner, jobAt, src.isLt, active, correct]

def Job.emission (j : Job n) (width : Nat) : Emission :=
  ⟨j.owner, .initiate (transfer j.src j.dst width), .noValue⟩

def idle (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- Device phase after host initialization. Inactive CTAs contribute no
event. Each active source path exposes the single put until the engine
delivers it, independently of whether its CTA has returned. -/
def launch (n width : Nat) (w : CellWrites) : Launch (Option (Job n)) where
  program a := ⟨fun _ => idle a, fun pc _ => match pc with
    | none => .finish
    | some j => if j.owner = a then .emitGroup (j.emission width) [] (fun _ => none) else .finish⟩
  start a := (jobAt n a).map some
  symm region := region == "payload" || region == "ready"
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def beforePut (j : Job n) (width : Nat) : Cursor (Option (Job n)) :=
  .waiting (j.emission width) [] (fun _ => none)

#axiomsClean jobAt_owner
end VeriTile.Bench.T02.RouteB
