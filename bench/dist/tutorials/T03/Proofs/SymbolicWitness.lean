import bench.dist.tutorials.T03.Proofs.HostOverlapResult
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1433. Unsigned client of the two-call K3/K4 grid. Construct an
initial state at the requested width, prove coverage of all physical ranks,
and observe each remote byte and each acquire in the completed run.
The state is a witness for the launch premises, not a host initialization proof. -/

namespace VeriTile.Bench.T03.RoundOrder.Grid.Symbolic
open VeriTile.Dist VeriTile.Triton

noncomputable section

variable {n l width rounds threads : Nat} {k4 : Bool} {reach : ShmemReach}
  {w : CellWrites} {cs : Schedule} {f : Config Nat} {m : DistState}

private def localCell (x : Source n l width) (bank offset : Nat) : MemCell :=
  if hr : offset / width < n*l then
    if hi : offset % width < width then
      byteCell (x bank (finProdFinEquiv.symm ⟨_,hr⟩) ⟨_,hi⟩)
    else .of .int 0
  else .of .int 0

/-- The self slice comes from the corresponding input bank. Leave every
remote slice at -1. Both control and signal words start at zero. -/
def initial (x : Source n l width) : DistState :=
  { DistState.single default with
    numRanks := n*l
    cell := fun a =>
      if a.region.name = "buf0" ∨ a.region.name = "buf1" then
        if a.space = .global (a.offset / width) then
          localCell x (if a.region.name = "buf0" then 0 else 1) a.offset
        else .of .int (-1)
      else .of .nat 0 }

private theorem splitOffset (r : PE n l) (i : Fin width) :
    (rank r * width + i.val) / width = rank r ∧
    (rank r * width + i.val) % width = i.val := by
  have pos : 0 < width := Nat.zero_lt_of_lt i.isLt
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt i.isLt,
      Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]
  exact ⟨rfl, rfl⟩

theorem sources (x : Source n l width) (small : rounds ≤ 2) :
    Sources rounds x (initial x) := by
  intro q r i
  obtain ⟨div,rem⟩ := splitOffset r i
  have decode : finProdFinEquiv.symm (⟨rank r, rank_lt r⟩ : Fin (n*l)) = r :=
    finProdFinEquiv.symm_apply_apply r
  change ((⟨rank r,rank_lt r⟩ : Fin (n*l)).divNat, (⟨rank r,rank_lt r⟩ : Fin (n*l)).modNat) = r at decode
  have range : q.val = 0 ∨ q.val = 1 := by omega
  rcases range with h|h <;>
    simp [initial,addr,h,bankName,dataBank,div,localCell,rem,rank_lt r,i.isLt,decode]

theorem untouched (x : Source n l width) (q : Fin rounds) (p : Pair n l) (i : Fin width) :
    (initial x).cell (addr width q (dst p) (src p) i) = .of .int (-1) := by
  have ne : rank (dst p) ≠ rank (src p) := fun e => p.property (rank_inj e.symm)
  have div := (splitOffset (src p) i).1
  by_cases h : (11 + q.val) % 2 = 0 <;> simp [initial,addr,bankName,h,div,ne]

theorem flags (x : Source n l width) (rounds : Nat) :
    MarkerZero (n:=n) (l:=l) rounds (initial x) ∧ Fresh (n:=n) (l:=l) rounds (initial x) := by
  constructor
  · intro marker
    cases marker <;> rfl
  · intro q p
    refine ⟨0, ?_, by unfold count; omega⟩
    by_cases h : count q % 2 = 0 <;> simp [initial, word, bankName, h]

local notation "L" => launch n l rounds k4 width threads reach w

/-- Every active rank lies in the requested world. Conversely, each rank
starts at least the waiting CTA of the first round. -/
theorem rank_coverage (calls : 0 < rounds) (r : Nat) :
    (∃ a : Agent, a.rankOf = r ∧ ((L).start a).isSome) ↔ r < n*l := by
  constructor
  · rintro ⟨a,rfl,h⟩
    obtain ⟨i,rfl⟩ : ∃ i : Role n l rounds threads, actor k4 i = a := by
      by_contra bad
      simp [launch,script,roleOf,bad] at h
    cases i with
    | put q p => exact rank_lt (issuer k4 p)
    | wait q u | poll q u _ => exact rank_lt u
  · intro hr
    let u : PE n l := finProdFinEquiv.symm ⟨r,hr⟩
    let i : Role n l rounds threads := .wait ⟨0,calls⟩ u
    refine ⟨actor k4 i, ?_, by simp [launch]⟩
    change rank u = r
    exact congrArg Fin.val (finProdFinEquiv.apply_symm_apply (⟨r,hr⟩ : Fin (n*l)))

private theorem finished (run : Run L ((L).initial m) cs f) (done : Complete f)
    (i : Role n l rounds threads) :
    actual (actor k4 i) f.history = emits k4 width i := by
  rcases actual_cursor run i with ⟨_,hist⟩|⟨_,_,_,pos|⟨_,_,pos⟩⟩
  · exact hist
  all_goals rw [done.1 _] at pos; cases pos

/-- The destination's poll and, for a relayed path, the intermediate
thread-zero poll have fired, not merely reached their wait sites. -/
theorem acquires (run : Run L ((L).initial m) cs f) (done : Complete f)
    (cover : n*l ≤ threads) (q : Fin rounds) (p : Pair n l) :
    polled q p f.history ∧ (∀ h : src p ≠ issuer k4 p,
      pollEv q (firstHop k4 p h) ∈ (actual (sender k4 q p) f.history).map Emission.event) := by
  constructor
  · have ne : rank (src p) ≠ rank (dst p) := fun e => p.property (rank_inj e)
    have hist := finished run done (.poll q (dst p) ⟨rank (src p), lt_of_lt_of_le (rank_lt _) cover⟩)
    change actual (lane q (dst p) (rank (src p))) f.history = _ at hist
    unfold polled
    rw [hist]
    simp only [emits,lanePoll,dif_pos (And.intro (rank_lt (src p)) ne)]
    have back : (finProdFinEquiv.symm ⟨rank (src p),rank_lt (src p)⟩ : PE n l) = src p :=
      finProdFinEquiv.symm_apply_apply _
    simp [back]
  · intro h
    have hist := finished run done (.put q p)
    change actual (sender k4 q p) f.history = _ at hist
    rw [hist]
    simp [emits,relay,h]

/-- A physical non-vacuity witness for every positive byte width, node
split with at least two ranks, and one or two covered calls. -/
theorem grid_witness (x : Source n l width) (world : 2 ≤ n*l) (bytes : 0 < width)
    (calls : 0 < rounds) (small : rounds ≤ 2) (cover : n*l ≤ threads) :
    (initial x).numRanks = n*l ∧
    (∀ r, (∃ a : Agent, a.rankOf = r ∧ ((L).start a).isSome) ↔ r < n*l) ∧
    (∃ _ : Pair n l, Nonempty (Fin width)) ∧
    ImplementsAll L (initial x) (Result rounds x) ∧
    CanCompleteFromEveryPrefix L (initial x) ∧
    ∃ cs f, Run L ((L).initial (initial x)) cs f ∧ Complete f ∧ ¬ DataRace L f.history ∧
      Result rounds x f ∧ ∀ (q : Fin rounds) (p : Pair n l),
      published k4 width q p f.history ∧ polled q p f.history ∧
      (∀ h : src p ≠ issuer k4 p, pollEv q (firstHop k4 p h) ∈
        (actual (sender k4 q p) f.history).map Emission.event) ∧
      ∀ i : Fin width, (f.mem.cell (addr width q (dst p) (src p) i)).readAs .int =
        some (signedByte (x (dataBank q) (src p) i)) := by
  obtain ⟨zero,fresh⟩ := flags x rounds
  have init := sources x small
  have result : ImplementsAll L (initial x) (Result rounds x) :=
    grid_implementsAll small cover init zero fresh
  have runExists : Completes L (initial x) := grid_completes small cover zero fresh
  obtain ⟨cs,f,run,done,drf⟩ := runExists
  refine ⟨rfl, rank_coverage calls, ?_, result,
    grid_canCompleteFromEveryPrefix small cover zero fresh,
    cs,f,run,done,drf,result.2 _ _ run done,?_⟩
  · let a : Fin (n*l) := ⟨0, by omega⟩
    let b : Fin (n*l) := ⟨1, by omega⟩
    refine ⟨⟨(finProdFinEquiv.symm a,finProdFinEquiv.symm b), ?_⟩, ⟨⟨0, bytes⟩⟩⟩
    intro h
    have e : a = b := finProdFinEquiv.symm.injective h
    exact (by decide : (0:Nat) ≠ 1) (congrArg Fin.val e)
  · intro q p
    have pub := complete_published run done q p
    obtain ⟨poll,relay⟩ := acquires run done cover q p
    refine ⟨pub,poll,relay,?_⟩
    have inv := packet_values run small init (by
      intro q p h
      obtain ⟨old,eq,ne⟩ := fresh q p
      exact ne (Option.some.inj (eq.symm.trans h)))
    intro i
    rw [inv.visible q p pub i]
    rfl

#axiomsClean splitOffset
#print_trust_assumptions splitOffset
#axiomsClean sources
#print_trust_assumptions sources
#axiomsClean untouched
#print_trust_assumptions untouched
#axiomsClean flags
#print_trust_assumptions flags
#axiomsClean rank_coverage
#print_trust_assumptions rank_coverage
#axiomsClean finished
#print_trust_assumptions finished
#axiomsClean acquires
#print_trust_assumptions acquires
#axiomsClean grid_witness
#print_trust_assumptions grid_witness

end
end VeriTile.Bench.T03.RoundOrder.Grid.Symbolic
