import bench.dist.tutorials.T03.Proofs.HostOverlapSafety

/-! Unsigned #1433. The actual S4 emissions project to a downward-closed set of round actions. In particular the rank-local join orders prior launches without placing a global barrier between them. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}


open Act
local notation "L" => launch n l rounds k4 width threads reach w

def recorded (k4 : Bool) (width : Nat) (h : History) : Act n l rounds → Prop
  | .send q p => issued k4 width q p h
  | .publish q p => published k4 width q p h
  | .poll q p => polled q p h

def project (n l rounds : Nat) (k4 : Bool) (width : Nat) (h : History) :
    Finset (Act n l rounds) :=
  Finset.univ.filter (recorded k4 width h)

@[simp] theorem recorded_iff {a : Act n l rounds} {h : History} :
    a ∈ project n l rounds k4 width h ↔ recorded k4 width h a := by
  simp [project]

private theorem earlier {pre post xs : List Emission} (script : xs <+: pre ++ post)
    {e : Event} (hit : e ∈ xs.map Emission.event) (late : e ∉ pre.map Emission.event) :
    pre.map Emission.event <+: xs.map Emission.event := by
  rcases List.prefix_or_prefix_of_prefix (List.prefix_append pre post) script with ok|bad
  · exact ok.map _
  exact (late ((bad.map Emission.event).subset hit)).elim

theorem submitted (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {q : Fin rounds} {p : Pair n l} (pub : published k4 width q p f.history) :
    issued k4 width q p f.history := by
  obtain ⟨start,h⟩ := pub
  have sent : 0 < f.trace.countP (fun x => x.2 = .initiate (packet k4 width q p)) := by
    rw [packet_balance run]
    have pos : 0 < f.trace.countP (fun x => x.2 = .complete (packet k4 width q p)) :=
      List.countP_pos_iff.mpr ⟨_,List.mem_filterMap.mpr ⟨_,h,rfl⟩,by simp⟩
    omega
  obtain ⟨z,hz,ev⟩ := List.countP_pos_iff.mp sent
  have eq : z.2 = .initiate (packet k4 width q p) := of_decide_eq_true ev
  obtain ⟨o,ho,obs⟩ := List.mem_filterMap.mp hz
  cases o with
  | segment => cases obs
  | delivered => cases obs; cases eq
  | issued a e =>
    cases obs
    obtain ⟨u,rfl,mem⟩ := role_of_issued run ho
    obtain rfl := role_packet mem eq
    exact List.mem_map.mpr ⟨_,actual_mem_iff.mpr ho,eq⟩

private theorem released_send (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {q : Fin rounds} {p : Pair n l}
    (hit : Mark.add (hostWord q (issuer k4 p)) ∈
      (actual (sender k4 q p) f.history).map Emission.event) : issued k4 width q p f.history := by
  have path := actual_prefix run (.put q p)
  simp only [actor,emits] at path
  rw [show ∀ a b : Emission, [a,b] = [a] ++ [b] from fun _ _ => rfl,
    ← List.append_assoc] at path
  have pre := earlier path hit (by
    simp only [relay,gate]
    split_ifs <;> simp [Mark.add,pollEv])
  apply pre.subset
  simp

theorem lanePoll_of_pair (q : Fin rounds) (p : Pair n l) :
    lanePoll q (dst p) (rank (src p)) =
      [⟨lane q (dst p) (rank (src p)),pollEv q p,.noValue⟩] := by
  have ne : rank (src p) ≠ rank (dst p) := fun eq => p.property (rank_inj eq)
  unfold lanePoll
  rw [dif_pos ⟨rank_lt _,ne⟩]
  have same : (finProdFinEquiv.symm ⟨rank (src p),rank_lt _⟩ : PE n l) = src p :=
    finProdFinEquiv.symm_apply_apply _
  have cp : (⟨(finProdFinEquiv.symm ⟨rank (src p),rank_lt _⟩,dst p),
      fun h => p.property (same.symm.trans h)⟩ : Pair n l) = p := pair_inj same rfl
  dsimp only
  rw [cp]

private theorem released_poll (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (cover : n*l ≤ threads) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (p : Pair n l)
    (hit : Mark.add (hostWord q (dst p)) ∈
      (actual (parent q (dst p)) f.history).map Emission.event) : polled q p f.history := by
  have path := actual_prefix run (.wait q (dst p))
  simp only [actor,emits] at path
  rw [show ∀ a b c : Emission, [a,b,c] = [a,b] ++ [c] from fun _ _ _ => rfl,
    ← List.append_assoc] at path
  have pre := earlier path hit (by
    unfold gate
    split <;> simp [ctaEntry,ctaExit,Mark.add,perCta,hostWord])
  let o : Mark n l rounds := .exit q (dst p)
  have seen : Mark.take o.slot (o.need threads) ∈
      (actual (parent q (dst p)) f.history).map Emission.event :=
    pre.subset (by simp [o,Mark.take,Mark.slot,Mark.need,ctaExit])
  let t : Fin threads := ⟨rank (src p),lt_of_lt_of_le (rank_lt _) cover⟩
  have sent := Mark.before run o (zero o) (a:=lane q (dst p) t.val) seen
    (Finset.mem_image.mpr ⟨t,Finset.mem_univ _,rfl⟩)
  have lanePath := actual_prefix run (.poll q (dst p) t)
  simp only [actor,emits,t,lanePoll_of_pair] at lanePath
  have got := earlier lanePath sent (by simp [o,Mark.add,Mark.slot,threadEntry,pollEv])
  exact got.subset (by simp)


private theorem local_order (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (cover : n*l ≤ threads) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (r : PE n l) (a : Agent)
    (entered : (gate a q r).map Emission.event <+: (actual a f.history).map Emission.event) :
    Prior k4 (project n l rounds k4 width f.history) q r := by
  intro t hlt p
  have pos : 0 < q.val := by omega
  let y : Fin rounds := ⟨q.val-1,lt_of_le_of_lt (Nat.sub_le _ _) q.isLt⟩
  have ey : y.val = q.val-1 := rfl
  let o : Mark n l rounds := .host y r
  have seen : Mark.take o.slot (o.need threads) ∈ (actual a f.history).map Emission.event := by
    apply entered.subset
    rw [gate,dif_pos pos]
    exact .head _
  have back := Mark.before run o (zero o) (a:=parent y r) seen
    (Finset.mem_image.mpr ⟨r,Finset.mem_univ _,rfl⟩)
  by_cases immediate : t = y
  · rw [immediate]
    constructor
    · intro eq
      subst r
      exact recorded_iff.mpr (released_poll run cover zero y p back)
    · intro eq
      subst r
      have pub := Mark.before run o (zero o) (a:=sender k4 y p) seen
        (Finset.mem_image.mpr ⟨target k4 p,Finset.mem_univ _,rfl⟩)
      exact recorded_iff.mpr (released_send run pub)
  · have path := actual_prefix run (.wait y r)
    simp only [actor,emits] at path
    have entered' := earlier path back (by
      unfold gate
      split <;> simp [Mark.add])
    have ht : t < y := by omega
    exact local_order run cover zero y r _ entered' t ht p
termination_by q.val
decreasing_by omega

private theorem both_orders (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (cover : n*l ≤ threads) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (p : Pair n l) (sent : issued k4 width q p f.history) :
    Prior k4 (project n l rounds k4 width f.history) q (issuer k4 p) ∧
    ∀ h : src p ≠ issuer k4 p, pollEv q (firstHop k4 p h) ∈
      (actual (sender k4 q p) f.history).map Emission.event := by
  have path := actual_prefix run (.put q p)
  simp only [actor,emits] at path
  have before := earlier path sent (by
    simp only [relay,gate]
    split_ifs <;> simp [pollEv])
  rw [List.map_append] at before
  refine ⟨local_order run cover zero q _ _ ((List.prefix_append _ _).trans before),?_⟩
  intro h
  apply before.subset
  simp [relay,h]

private theorem poll_order (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (cover : n*l ≤ threads) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (p : Pair n l) (observed : polled q p f.history) :
    Prior k4 (project n l rounds k4 width f.history) q (dst p) := by
  let t : Fin threads := ⟨rank (src p),lt_of_lt_of_le (rank_lt _) cover⟩
  have path := actual_prefix run (.poll q (dst p) t)
  simp only [actor,emits,t,List.append_assoc] at path
  have passed := earlier path observed (by simp [pollEv,threadEntry])
  let o : Mark n l rounds := .entry q (dst p)
  have hit : Mark.take o.slot (o.need threads) ∈
      (actual (lane q (dst p) t.val) f.history).map Emission.event := passed.subset (.head _)
  have back := Mark.before run o (zero o) (a:=parent q (dst p)) hit (Finset.mem_singleton_self _)
  have h := actual_prefix run (.wait q (dst p))
  simp only [actor,emits] at h
  exact local_order run cover zero q _ _ (earlier h back (by
    unfold gate
    split <;> simp [Mark.add]))

theorem closed (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (cover : n*l ≤ threads)
    (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (fresh : Fresh (n:=n) (l:=l) rounds m) :
    Closed k4 (project n l rounds k4 width f.history) := by
  have visible (q : Fin rounds) (p : Pair n l) {a : Agent}
      (poll : pollEv q p ∈ (actual a f.history).map Emission.event) :
      Act.publish q p ∈ project n l rounds k4 width f.history := by
    obtain ⟨old,read,ne⟩ := fresh q p
    exact recorded_iff.mpr (poll_published run small q p (by
      rw [read]; exact fun eq => ne (Option.some.inj eq)) poll)
  intro a ha
  rw [recorded_iff] at ha
  cases a with
  | send q p =>
    obtain ⟨ord,hop⟩ := both_orders run cover zero q p ha
    exact ⟨ord,fun h => visible q _ (hop h)⟩
  | publish q p => exact recorded_iff.mpr (submitted run (q:=q) (p:=p) ha)
  | poll q p =>
    exact ⟨visible q p (a:=lane q (dst p) (rank (src p))) ha,
      poll_order run cover zero q p ha⟩


#axiomsClean recorded_iff
#print_trust_assumptions recorded_iff
#axiomsClean submitted
#print_trust_assumptions submitted
#axiomsClean lanePoll_of_pair
#print_trust_assumptions lanePoll_of_pair
#axiomsClean closed
#print_trust_assumptions closed

end
end VeriTile.Bench.T03.RoundOrder.Grid
