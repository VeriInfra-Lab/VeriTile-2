import bench.dist.K6FenceReading
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.FinCases

/-! #1799. Test the independent K6 client without editing T04 or the
built-in assumption registry. The imported module supplies the draft metadata. -/
namespace VeriTile.Tests.K6FenceProbe
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04 VeriTile.Bench.K6FenceReading
open GridCompleted (Params)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open SignalBeforeDelivery
open private fenceTurn announceTurn announced secondReturn secondArrival fenced beforeFence
  firstReturn firstArrival localStep snapshot fired opening from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

set_option maxHeartbeats 450000 in
/-- The weak execution issues the fence, then SET, before the header delivery.
This is a negative test for any proposed order that recognizes the
elected lane as a caller of the source's collective fence. -/
theorem weak_dispatch (w : CellWrites) (s : DistState) :
    ∃ cs f, Run (SignalBeforeDelivery.launch Bool.true w)
      ((SignalBeforeDelivery.launch Bool.true w).initial s) cs f ∧
      f.history[5]? = some (.issued writer (issue (dataPut Bool.true))) ∧
      f.history[7]? = some (.issued writer (issue headerPut)) ∧
      f.history[9]? = some (.issued writer fence) ∧
      f.history[15]? = some (.issued writer notify) ∧
      (∀ d : Nat, f.history[d]? ≠ some (.delivered writer headerPut 7)) := by
  obtain ⟨_, h⟩ := fenceTurn Bool.true w s
  have hw := announceTurn Bool.true w s
  have happ {l : Launch Nat} {u v z : Config Nat} {xs ys : Schedule}
      (h₁ : Run l u xs v) (h₂ : Run l v ys z) : Run l u (xs ++ ys) z := by
    induction h₁ with
    | nil => exact h₂
    | cons one _ ih => exact .cons one (ih h₂)
  refine ⟨_, _, happ h hw, ?_⟩
  simp only [announced,secondReturn,secondArrival,fenced,localStep,beforeFence,snapshot,
    firstReturn,firstArrival,Launch.initial,fired,opening,↓reduceIte,List.nil_append,List.cons_append]
  refine ⟨rfl,rfl,rfl,rfl,?_⟩
  intro d he
  have bad := List.mem_of_getElem? he
  simp at bad

/-- The actual default prefix fails the extra condition at the elected
thread. The test does not choose an arbitrary participation function. -/
theorem weak_excluded (w : CellWrites) (s : DistState) :
    ∃ cs f, Run (SignalBeforeDelivery.launch Bool.true w)
      ((SignalBeforeDelivery.launch Bool.true w).initial s) cs f ∧
      ¬ fenced_nbi_delivery_before_same_pe_update f.history := by
  obtain ⟨cs,f,run,_,head,fencedAt,published,absent⟩ := weak_dispatch w s
  refine ⟨cs,f,run,?_⟩
  intro ord
  obtain ⟨d,_,hd⟩ := ord 7 9 15 writer writer writerLane headerPut flag 2 1
    (by decide) (by decide) (by rw [head]; rfl) (by rw [fencedAt]; rfl)
    (by rw [published]; rfl) rfl (Or.inr ⟨⟨0,[1]⟩,0,0,rfl,rfl⟩)
    (Or.inr ⟨⟨0,[1]⟩,0,0,rfl,rfl⟩) ⟨⟨0,[1]⟩,rfl,fencedAt⟩ rfl
    ⟨addr 1 "splits_dst" 0, by simp [headerPut], rfl⟩
  exact absent d hd

/-- A trace-only control accepts a header delivered after the fence
and before SET. The predicate does not require immediate delivery. -/
theorem header_after_fence :
    let h : History := [.issued writer (issue headerPut), .issued writer fence,
      .delivered writer headerPut 0, .issued writer notify]
    fenced_nbi_delivery_before_same_pe_update h ∧
      ∃ d, 1 < d ∧ d < 3 ∧ h[d]? = some (.delivered writer headerPut 0) := by
  intro h
  refine ⟨?_, 2, by decide, by decide, rfl⟩
  intro i j k a b caller t word value pe ij jk hi hj hk _ _ _ _ _ _
  have le : k < 4 := by
    by_contra ge
    rw [List.getElem?_eq_none (Nat.le_of_not_lt ge)] at hk
    cases hk
  have j1 : j = 1 := by
    by_contra ne
    have : j = 2 := by omega
    subst j
    cases hj
  have i0 : i = 0 := by omega
  subst i
  change some (writer, Event.initiate headerPut) = some (a, Event.initiate t) at hi
  obtain ⟨ha,ht⟩ := Prod.mk.inj (Option.some.inj hi)
  have et := Event.initiate.inj ht
  subst a t
  by_cases eq : k = 2
  · subst k
    cases hk
  · exact ⟨2, by omega, rfl⟩

private def dispatch : Params := ⟨Bool.false,Bool.false,2,1,1,128,1,2,fun _ _ => 1⟩

private noncomputable def input : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun x =>
      match x.space, x.region with
      | .global _, "flag" | .global _, "t04_host_join" => .of .nat 0
      | .global _, "splits_src" => .of .int (if x.offset = 1 then 0 else 1)
      | .global _, "splits_dst" => .of .int 99
      | .global 0, "src" => .of .bf16 (some 41)
      | .global 1, "src" => .of .bf16 (some 53)
      | _, _ => .of .bf16 (some 7) }

set_option maxRecDepth 4096 in
/-- Two ranks, nonempty payload and header, no issuer quiet. Both
deliveries precede SET on 0 → 1. The reciprocal EQ and host read fire,
and the payload and header cells replace their distinct sentinels. -/
theorem dispatch_without_quiet :
    let p := dispatch
    let q : Delivered.Route 2 := (0,1)
    let l := HostReturnGrid.launch p .ownRank putCellWrites
    ∃ cs f, Run l (l.initial input) cs f ∧ Complete f ∧
      fenced_nbi_delivery_before_same_pe_update f.history ∧
      (∃ i u j k d e : Nat, i < j ∧ u < j ∧ j < k ∧ d < k ∧ e < k ∧
        f.history[i]? = some (.issued (Delivered.owner q) (Params.issue q (p.dataTx q))) ∧
        f.history[u]? = some (.issued (Delivered.owner q) (Params.issue q (p.headerTx q))) ∧
        f.history[j]? = some (.issued (Delivered.owner q) (Params.fence q)) ∧
        Participates f.history j (GridSignals.elected q.1 q.2) ∧
        f.history[k]? = some (.issued (Delivered.owner q) (p.notify q)) ∧
        f.history[d]? = some (.delivered (Delivered.owner q) (p.dataTx q) i) ∧
        f.history[e]? = some (.delivered (Delivered.owner q) (p.headerTx q) u)) ∧
      .issued (Delivered.owner (q.2,q.1)) (p.waitFor (q.2,q.1)) ∈ f.history ∧
      .segment (HostReturnGrid.hostActor q.2) (HostReturnGrid.hostReadSet p q.2) ∅ ∈ f.history ∧
      input.cell ⟨.global 1,"dst",256⟩ = .of .bf16 (some 7) ∧
      input.cell ⟨.global 1,"splits_dst",4⟩ = .of .int 99 ∧
      f.mem.cell ⟨.global 1,"dst",256⟩ = .of .bf16 (some 41) ∧
      f.mem.cell ⟨.global 1,"splits_dst",4⟩ = .of .int 1 := by
  intro p q l
  have cap : p.FitsCapacity := by
    intro s d
    change Fin 2 at s d
    fin_cases d <;> rfl
  have width : 0 < p.H := by decide
  obtain ⟨cs,f,run,done,admitted⟩ :=
    strong_run p cap width .ownRank putCellWrites input (fun _ => rfl)
  obtain ⟨j,k,jk,fenceAt,setAt,ordered⟩ :=
    completed_deliveries p _ _ _ run done q admitted
  obtain ⟨i,d,ij,dk,issueD,gotD⟩ := ordered (p.dataTx q) (.inl rfl)
    ⟨.global 1,"dst",256⟩ (by
      unfold Params.dataTx Delivered.transfer
      exact List.mem_map.mpr ⟨0,List.mem_range.mpr (by decide),rfl⟩)
  obtain ⟨u,e,uj,ek,issueH,gotH⟩ := ordered (p.headerTx q) (.inr ⟨rfl,rfl⟩)
    ⟨.global 1,"splits_dst",4⟩ (by
      unfold Params.headerTx Delivered.transfer
      exact List.mem_map.mpr ⟨0,List.mem_range.mpr (by decide),rfl⟩)
  obtain ⟨_,_,waitAt⟩ := wait_fired p _ _ _ run done (q.2,q.1)
  obtain ⟨obs,data,head⟩ := HostReturnGrid.completed_cells p cap width _ _ _ run done
  exact ⟨cs,f,run,done,admitted,
    ⟨i,u,j,k,d,e,ij,uj,jk,dk,ek,issueD,issueH,fenceAt,elected_participates q fenceAt,
      setAt,gotD,gotH⟩, List.mem_of_getElem? waitAt, obs q.2, rfl, rfl,
    data q 0 (by decide),head rfl q 0 (by decide)⟩

#axiomsClean weak_dispatch
/--
info: Trust assumptions used by weak_dispatch:
  none
-/
#guard_msgs in
#print_trust_assumptions weak_dispatch

#axiomsClean weak_excluded
/--
info: Trust assumptions used by weak_excluded:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions weak_excluded

#axiomsClean header_after_fence
/--
info: Trust assumptions used by header_after_fence:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions header_after_fence

#axiomsClean dispatch_without_quiet
/--
info: Trust assumptions used by dispatch_without_quiet:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions dispatch_without_quiet

end VeriTile.Tests.K6FenceProbe
