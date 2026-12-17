import bench.dist.tutorials.T06.Proofs.HostShardSweep
import bench.dist.tutorials.T06.Proofs.HostShardNativeGrid

/-! Unsigned #2071. Split the two scatter and two local reduction sweeps at
each rank into contiguous ranges. Each result and its optional local copy
stay with the thread that reads both contributions at the same flat index. -/
namespace VeriTile.Bench.T06.HostShard.Stream.Sweep
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open LocalReduction
open WholeGrid (GlobalWords GlobalValues LocalExact NodeExact)
open VeriTile.Tests.T05Pilot (senders)
noncomputable section
open Classical

inductive Stage where
  | scatterRound (e : Fin 2)
  | early
  | late

def Stage.read (g : Shape) (r : Fin 4) : Stage → Set Addr
  | .scatterRound e => inputSet g r e
  | .early => localSet g r 0
  | .late => localSet g r 1

def Stage.write (g : Shape) (r : Fin 4) : Stage → Set Addr
  | .scatterRound e => scatterSet g r e
  | .early => resultSet g r 0
  | .late => resultSet g r 1 ∪ ownSet g r

/-- A thread reads just the two cells at j in the same sender order as
`LocalReduction.expected`. Equality with the quoted reader is proved at
the native stream's reduction cut, where the inputs have been published. -/
def partialWord (g : Shape) (e : Fin 2) (s : DistState) (i : Slice g.size) : MemCell :=
  bf16Payload (addWords ((senders (localRank i.1)).map fun q =>
    (readBF16 (s.cell (scatter e (i.1,q,i.2)))).getD (FP.Value.zero .bf16)))

def partials (g : Shape) (e : Fin 2) (s : DistState) : DistState :=
  insert (@result g.size e) (partialWord g e s) s

def Stage.eval (g : Shape) : Stage → DistState → DistState
  | .scatterRound e => copied g.size e
  | .early => partials g 0
  | .late => fun s => copyOwn g.size (partials g 1 s)

/-- k + 1 workers. When the slice is short some ranges may be empty. -/
def lane (r : Fin 4) (i : Nat) : Agent := .thread ⟨r,[0]⟩ 0 i

def worker (g : Shape) (r : Fin 4) (k : Nat) (p : Addr) : Agent :=
  lane r (min k ((p.offset % g.size) / (g.size / (k+1) + 1)))

def workers (g : Shape) (r : Fin 4) (k : Nat) (d : Stage) : Job where
  lanes := (List.range (k+1)).map (lane r)
  reads a := {p | p ∈ d.read g r ∧ worker g r k p = a}
  writes a := {p | p ∈ d.write g r ∧ worker g r k p = a}
  eval _ := d.eval g
  cells := g.w

variable {g : Shape} {r : Fin 4} {k : Nat} {e : Fin 2} {d : Stage}

theorem lane_mem (d : Stage) (p : Addr) :
    worker g r k p ∈ (workers g r k d).lanes :=
  List.mem_map.mpr ⟨_, List.mem_range.mpr (Nat.lt_succ_of_le (min_le_left _ _)), rfl⟩

theorem assigned (g : Shape) (r : Fin 4) (k : Nat) (i : Contribution g.size) (e : Fin 2) :
    worker g r k (input (pull e i)) = worker g r k (scatter e i) ∧
    worker g r k (scatter e i) = worker g r k (result e (i.1,i.2.2)) ∧
    worker g r k (result e (i.1,i.2.2)) = worker g r k (own (i.1,i.2.2)) := by
  have h (n : Nat) : (n*g.size + i.2.2.val) % g.size = i.2.2.val := by
    simp [Nat.add_mod, Nat.mod_eq_of_lt i.2.2.isLt]
  have hs : (scatter e i).offset % g.size = i.2.2.val := by
    change ((target i.1 e).val*(2*g.size)+(i.2.1.val*g.size+i.2.2.val)) % g.size = _
    rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul, h]
  simp only [worker, hs, input, pull, result, own, ShardReaders.slot, h, and_self]

theorem get_partial (g : Shape) (e : Fin 2) (s : DistState) (r : Fin 4) (j : Fin g.size) :
    (partials g e s).cell (result e (r,j)) = partialWord g e s (r,j) :=
  get (fun _ _ eq => (result_inj _ eq).1) _ _ _

theorem late_cells (g : Shape) (s : DistState) (r : Fin 4) (j : Fin g.size) :
    ((Stage.late.eval g) s).cell (result 1 (r,j)) = partialWord g 1 s (r,j) ∧
    ((Stage.late.eval g) s).cell (own (r,j)) = partialWord g 1 s (r,j) := by
  have sep : ∀ i : Slice g.size, own i ≠ result 1 (r,j) := by
    intro i eq; simp [own,ShardReaders.slot,result] at eq
  simp only [Stage.eval,copyOwn,frame sep,get (own_inj _),get_partial,and_self]

theorem pair_agree {s t : DistState} {j : Fin g.size}
    (h : ∀ q : Fin 2, s.cell (scatter e (r,q,j)) = t.cell (scatter e (r,q,j))) :
    partialWord g e s (r,j) = partialWord g e t (r,j) := by
  unfold partialWord
  congr 2
  exact List.map_congr_left (fun q _ => by rw [h q])

theorem range_agree (g : Shape) (r : Fin 4) (k : Nat) (d : Stage) (a : Agent)
    (s t : DistState) (same : DistState.AgreesOn ((workers g r k d).reads a) s t) :
    DistState.AgreesOn ((workers g r k d).writes a) (d.eval g s) (d.eval g t) := by
  rintro p ⟨mem,who⟩
  cases d with
  | scatterRound e =>
    obtain ⟨i,owner,rfl⟩ := mem
    simp only [Stage.eval,copied,get (fun _ _ eq => (scatter_inj _ eq).1)]
    exact same _ ⟨⟨i,owner,rfl⟩,(assigned g r k i e).1.trans who⟩
  | early =>
    obtain ⟨j,rfl⟩ := mem
    rw [Stage.eval,get_partial,get_partial]
    exact pair_agree fun q => same _ ⟨⟨(r,q,j),rfl,rfl⟩,
      (assigned g r k (r,q,j) 0).2.1.trans who⟩
  | late =>
    rcases mem with ⟨j,rfl⟩ | ⟨j,rfl⟩
    · rw [(late_cells g s r j).1,(late_cells g t r j).1]
      exact pair_agree fun q => same _ ⟨⟨(r,q,j),rfl,rfl⟩,
        (assigned g r k (r,q,j) 1).2.1.trans who⟩
    · rw [(late_cells g s r j).2,(late_cells g t r j).2]
      apply pair_agree
      intro q
      obtain ⟨_,h₁,h₂⟩ := assigned g r k (r,q,j) 1
      exact same _ ⟨⟨(r,q,j),rfl,rfl⟩,h₁.trans (h₂.trans who)⟩

theorem independent (g : Shape) (r : Fin 4) (k : Nat) (d : Stage) :
    Independent (workers g r k d) := by
  constructor
  · intro a _ p hp
    have glob : ∃ n, p.space = .global n := by
      rcases hp with ⟨h,_⟩ | ⟨h,_⟩
      · cases d <;> obtain ⟨i,_,rfl⟩ := h <;> exact ⟨_,rfl⟩
      · cases d with
        | scatterRound => obtain ⟨i,_,rfl⟩ := h; exact ⟨_,rfl⟩
        | early => obtain ⟨i,rfl⟩ := h; exact ⟨_,rfl⟩
        | late => rcases h with ⟨i,rfl⟩ | ⟨i,rfl⟩ <;> exact ⟨_,rfl⟩
    obtain ⟨n,eq⟩ := glob
    unfold AccessibleAt
    rw [eq]
    exact ⟨accessible_global _ _,.inr rfl⟩
  · rintro a _ b _ p ⟨h,_⟩ ⟨w,_⟩
    cases d with
    | scatterRound =>
      obtain ⟨i,_,rfl⟩ := h
      obtain ⟨j,_,eq⟩ := w
      simp [scatter,input] at eq
    | early =>
      obtain ⟨i,_,rfl⟩ := h
      obtain ⟨j,eq⟩ := w
      simp [scatter,result] at eq
    | late =>
      obtain ⟨i,_,rfl⟩ := h
      rcases w with ⟨j,eq⟩ | ⟨j,eq⟩ <;> simp [scatter,result,own,ShardReaders.slot] at eq
  · exact fun _ _ _ _ _ h w => h.2.symm.trans w.2
  · exact fun a _ => range_agree g r k d a

#axiomsClean lane_mem
/--
info: Trust assumptions used by lane_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions lane_mem

#axiomsClean assigned
/--
info: Trust assumptions used by assigned:
  none
-/
#guard_msgs in
#print_trust_assumptions assigned

#axiomsClean get_partial
/--
info: Trust assumptions used by get_partial:
  none
-/
#guard_msgs in
#print_trust_assumptions get_partial

#axiomsClean late_cells
/--
info: Trust assumptions used by late_cells:
  none
-/
#guard_msgs in
#print_trust_assumptions late_cells

#axiomsClean pair_agree
/--
info: Trust assumptions used by pair_agree:
  none
-/
#guard_msgs in
#print_trust_assumptions pair_agree

#axiomsClean range_agree
/--
info: Trust assumptions used by range_agree:
  none
-/
#guard_msgs in
#print_trust_assumptions range_agree

#axiomsClean independent
/--
info: Trust assumptions used by independent:
  none
-/
#guard_msgs in
#print_trust_assumptions independent

end
end VeriTile.Bench.T06.HostShard.Stream.Sweep
