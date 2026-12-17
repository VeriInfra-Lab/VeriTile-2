import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveDisjoint

/-! #1472. Sequential execution of the compiled W receiver CTAs in
any permutation. Every block starts from the output left by its
predecessor. Input slots and split data are preserved by the tile frame. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

abbrev Buffer := Nat → MemCell

def entry (p : Params) (d s : Fin p.W) (recv out : Buffer) : BlockState :=
  { (default : BlockState) with
    pids := fun a => if a = 0 then s.val else 0
    numPids := fun a => if a = 0 then p.W else 1
    mem := fun r i =>
      if r = "output_splits" then
        if hi : i < p.W then .of .int (p.count ⟨i,hi⟩ d : Int) else .of .int (-1)
      else if r = "recv_buf" then recv i
      else if r = "output" then out i
      else .of .bf16 none }

/-- Run a real root and reject a leftover event. -/
noncomputable def runCTA (p : Params) (d : Fin p.W) (rows cols : Nat)
    (recv out : Buffer) (s : Fin p.W) : Option Buffer := do
  let ev ← (root p d rows cols).start.prepare (args p d s) (entry p d s recv out)
  guard ev.next.isNone
  return ev.evaluated.state.mem "output"

noncomputable def grid (p : Params) (d : Fin p.W) (rows cols : Nat)
    (order : List (Fin p.W)) (recv out : Buffer) : Option Buffer :=
  order.foldlM (runCTA p d rows cols recv) out

variable {p : Params} {d s : Fin p.W} {rows cols : Nat}

def Owns (p : Params) (d s : Fin p.W) (o : Nat) : Prop :=
  ∃ i j, i < p.count s d ∧ j < p.H ∧ o = cell p.H (p.recvOffset d s) i j

structure Result (p : Params) (d : Fin p.W) (order : List (Fin p.W)) (recv out f : Buffer) : Prop where
  read : ∀ s ∈ order, ∀ i j, i < p.count s d → j < p.H →
    f (cell p.H (p.recvOffset d s) i j) = CopyGrid.copied (recv (cell p.H (s.val * p.M) i j))
  frame : ∀ o, (∀ s ∈ order, ¬ Owns p d s o) → f o = out o

theorem single (safe : Shape p d s rows cols) (recv out : Buffer) :
    ∃ f, runCTA p d rows cols recv out s = some f ∧ Result p d [s] recv out f := by
  have sp : Splits p d (entry p d s recv out) := by
    intro i
    simp [entry,i.isLt]
  obtain ⟨ev,cut,post⟩ := receive safe (st := entry p d s recv out) rfl sp
  refine ⟨ev.state.mem "output",by simp [runCTA,cut],?_,?_⟩
  · intro t member i j hi hj
    obtain rfl := List.mem_singleton.mp member
    exact post.hit i j (Nat.zero_le _) hi hj
  · intro o free
    exact post.frame "output" o (fun i j _ hi hj h =>
      free s (by simp) ⟨i,j,hi,hj,h.2⟩)

theorem serial (safe : ∀ s, Shape p d s rows cols) (order : List (Fin p.W)) (recv out : Buffer) :
    ∃ f, grid p d rows cols order recv out = some f ∧ Result p d order recv out f := by
  induction order generalizing out with
  | nil => exact ⟨out,rfl,by simp,fun _ _ => rfl⟩
  | cons s tail ih =>
    obtain ⟨mid,first,a⟩ := single (safe s) recv out
    obtain ⟨f,rest,b⟩ := ih mid
    refine ⟨f,?_,?_,?_⟩
    · unfold grid at *
      rw [List.foldlM_cons,first]
      exact rest
    · intro t mem i j hi hj
      by_cases later : t ∈ tail
      · exact b.read t later i j hi hj
      have same := (List.mem_cons.mp mem).resolve_right later
      subst t
      rw [b.frame]
      · exact a.read s (by simp) i j hi hj
      · rintro t ht ⟨u,v,hu,hv,eq⟩
        exact later ((compact_inj hi hj hu hv eq).1.symm ▸ ht)
    · intro o free
      refine (b.frame o (fun t ht => free t (by simp [ht]))).trans (a.frame o ?_)
      intro t ht
      exact free t (by simp [List.mem_singleton.mp ht])

#axiomsClean single
/--
info: Trust assumptions used by single:
  none
-/
#guard_msgs in
#print_trust_assumptions single

#axiomsClean serial
/--
info: Trust assumptions used by serial:
  none
-/
#guard_msgs in
#print_trust_assumptions serial

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
