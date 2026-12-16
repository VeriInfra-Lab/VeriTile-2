import bench.dist.tutorials.T04.Proofs.HostReturnGrid
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1799. Unsigned client of the two-barrier K6 path. The proposed
reading is a hypothesis about allowed histories. The test metadata below
is confined to this client and its importers. No built-in entry or edge
is added to the signed execution semantics. -/
namespace VeriTile.Tests.K6FenceProbe
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04
open GridCompleted (Params)
open private programEvents Position runPosition from bench.dist.tutorials.T04.Proofs.HostReturnGrid

theorem complete_program (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f) (done : Complete f)
    (q : Delivered.Route p.W) :
    programEvents f.history (Delivered.owner q) = p.ctaCode q ++ [HostReturnGrid.ctaExit q] := by
  have h := runPosition run (Delivered.owner q)
  rw [done.1, HostReturnGrid.plan_owner] at h
  exact h

theorem different_actors (p : Params) (q : Delivered.Route p.W) (t : Transfer) :
    (Params.issue q t).actor = (Params.fence q).actor ∧
    (Params.fence q).actor ≠ (p.notify q).actor ∧
    FenceCovers (p.notify q).actor (Params.issue q t).actor := by
  refine ⟨rfl, ?_, Or.inr ⟨Params.ctaOf q, 0, 0, rfl, rfl⟩⟩
  intro h
  change Agent.cta (Params.ctaOf q) = Agent.thread (Params.ctaOf q) 0 0 at h
  cases h

/-- A separate, source-justified fence-participation map is needed.
A projection by literal event actor fails on the unquiet control. -/
def Ordered (participates : Nat → Agent → Prop) (h : History) : Prop :=
  ∀ (i j k : Nat) (a b caller : Agent) (t : Transfer) (word : Addr) (value pe : Nat),
    i < j → j < k →
    (h[i]? >>= Occurrence.event?) = some (a, .initiate t) →
    (h[j]? >>= Occurrence.event?) = some (b, .fence (.shmem .release)) →
    (h[k]? >>= Occurrence.event?) = some
      (caller, .bump ⟨.word word, .set, value, .shmem .release⟩) →
    t.nbi = Bool.true → FenceCovers caller a → FenceCovers caller b → participates j caller →
    word.space = .global pe → (∃ p ∈ t.dst, p.space = .global pe) →
    ∃ d < k, h[d]? = some (.delivered a t i)

/-- Test-only interpretation of the proposed opt-in reading, restricted
to the K6 NBI / fence / SET pattern. No proof of this predicate is assumed
for arbitrary runs of the default model. -/
def fenced_nbi_delivery_before_same_pe_update (part : Nat → Agent → Prop) (h : History) : Prop :=
  Ordered part h

/-- Exercise the same trust printer as the production registry without
changing the built-in assumptions. Replace this test metadata at sign-off. -/
def fenceMetadata (part : Nat → Agent → Prop) (h : History) : TrustAssumption where
  name := `fenced_nbi_delivery_before_same_pe_update
  statement := fenced_nbi_delivery_before_same_pe_update part h
  sourceOrRationale := "Unsigned #1799 client only. E-NV1 and E-NV3 disagree on fence ordering."
  affectedKernels := ["K6"]
  assumptionClass := .semanticSource

attribute [trust_assumption fenceMetadata] fenced_nbi_delivery_before_same_pe_update

open SignalBeforeDelivery
open private fenceTurn announceTurn announced secondReturn secondArrival fenced beforeFence
  firstReturn firstArrival localStep snapshot fired opening from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

/-- K6 consumer of the additional relation: no scheduling or delivery
fact is hidden in the premise saying the caller participated at the fence. -/
theorem delivery_before_set (p : Params) (q : Delivered.Route p.W)
    {part : Nat → Agent → Prop} {h : History}
    (order : fenced_nbi_delivery_before_same_pe_update part h)
    (t : Transfer) (tx : t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))
    {i j k : Nat} (hij : i < j) (hjk : j < k)
    (hi : h[i]? = some (.issued (Delivered.owner q) (Params.issue q t)))
    (hj : h[j]? = some (.issued (Delivered.owner q) (Params.fence q)))
    (hk : h[k]? = some (.issued (Delivered.owner q) (p.notify q)))
    (calls : part j (GridSignals.elected q.1 q.2)) {cell : Addr} (dst : cell ∈ t.dst) :
    ∃ d < k, h[d]? = some (.delivered (Delivered.owner q) t i) := by
  have hnbi : t.nbi = Bool.true := by rcases tx with rfl | ⟨_, rfl⟩ <;> rfl
  refine order i j k (Delivered.owner q) (Delivered.owner q)
    (GridSignals.elected q.1 q.2) t (GridSignals.word p.bank q.1 q.2)
    p.roundCount q.2.val hij hjk
    (by rw [hi]; rfl) (by rw [hj]; rfl) (by rw [hk]; rfl) hnbi
    (different_actors p q t).2.2 (different_actors p q t).2.2 calls rfl ?_
  · refine ⟨cell, dst, ?_⟩
    rcases tx with rfl | ⟨_, rfl⟩ <;>
      simp only [Params.dataTx, Params.headerTx, Delivered.transfer, List.mem_map] at dst
    all_goals obtain ⟨_, _, rfl⟩ := dst; rfl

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
      (∀ part : Nat → Agent → Prop, part 9 writerLane → ¬ Ordered part f.history) := by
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
  intro part cov ord
  obtain ⟨d, hd, he⟩ := ord 7 9 15 writer writer writerLane headerPut flag 2 1
    (by decide) (by decide) rfl rfl rfl rfl
    (Or.inr ⟨⟨0,[1]⟩, 0, 0, rfl, rfl⟩)
    (Or.inr ⟨⟨0,[1]⟩, 0, 0, rfl, rfl⟩) cov rfl
    ⟨addr 1 "splits_dst" 0, by simp [headerPut], rfl⟩
  have bad := List.mem_of_getElem? he
  simp at bad

/-- Project by *program*, retaining the full emission. In particular an
elected thread's SET and the CTA's puts need not have the same actor. -/
private theorem program_sites (h : History) (a : Agent) :
    ∃ atStep : Nat → Nat, StrictMono atStep ∧
      ∀ n x, (programEvents h a)[n]? = some x →
        h[atStep n]? = some (.issued a x) := by
  induction h with
  | nil => exact ⟨id, strictMono_id, by simp [programEvents]⟩
  | cons o h ih =>
    obtain ⟨p,inc,hit⟩ := ih
    by_cases own : ∃ x, o = .issued a x
    · obtain ⟨x,rfl⟩ := own
      refine ⟨fun i => Nat.casesOn i 0 (fun j => p j + 1), ?_, ?_⟩
      · intro i j lt
        cases i <;> cases j
        · omega
        · exact Nat.succ_pos _
        · omega
        · exact Nat.succ_lt_succ (inc (Nat.lt_of_succ_lt_succ lt))
      · intro i e
        have eq : programEvents (.issued a x :: h) a = x :: programEvents h a := by
          simp [programEvents]
        rw [eq]
        cases i with
        | zero =>
          intro he
          cases Option.some.inj he
          rfl
        | succ i => exact hit i e
    · have eq : programEvents (o :: h) a = programEvents h a := by
        cases o with
        | issued b x =>
          have ne : b ≠ a := by rintro rfl; exact own ⟨x, rfl⟩
          simp [programEvents, ne]
        | _ => rfl
      refine ⟨fun i => p i + 1, fun _ _ hlt => Nat.succ_lt_succ (inc hlt), ?_⟩
      rw [eq]
      exact hit

/-- In a complete K6 history the data put and, for dispatch, the
header put precede a common fence and SET. Both quiet settings are
covered. This is an issue-order statement, with no delivery premise. -/
theorem complete_sites (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f) (done : Complete f)
    (q : Delivered.Route p.W) :
    ∃ i j k : Nat, i < j ∧ j < k ∧
      f.history[i]? = some (.issued (Delivered.owner q) (Params.issue q (p.dataTx q))) ∧
      f.history[j]? = some (.issued (Delivered.owner q) (Params.fence q)) ∧
      f.history[k]? = some (.issued (Delivered.owner q) (p.notify q)) ∧
      (p.combine = Bool.false → ∃ u : Nat, i < u ∧ u < j ∧
        f.history[u]? = some (.issued (Delivered.owner q) (Params.issue q (p.headerTx q)))) := by
  obtain ⟨atStep,inc,hit⟩ := program_sites f.history (Delivered.owner q)
  rw [complete_program p reach w init run done q] at hit
  let fenceIdx : Nat := if p.combine then 3 else 4
  let setIdx := fenceIdx + (if p.withQuiet then 4 else 3)
  have ij : 2 < fenceIdx := by unfold fenceIdx; split <;> decide
  have jk : fenceIdx < setIdx := by unfold setIdx; split <;> omega
  refine ⟨atStep 2, atStep fenceIdx, atStep setIdx, inc ij, inc jk,
    hit 2 _ ?_, hit fenceIdx _ ?_, hit setIdx _ ?_, ?_⟩
  · rfl
  · unfold fenceIdx Params.ctaCode
    cases p.combine <;> cases p.withQuiet <;> rfl
  · unfold setIdx fenceIdx Params.ctaCode
    cases p.combine <;> cases p.withQuiet <;> rfl
  · intro dispatch
    refine ⟨atStep 3, inc (by decide), inc (by simp [fenceIdx, dispatch]), hit 3 _ ?_⟩
    unfold Params.ctaCode
    rw [dispatch]
    rfl

/-- Instantiate the proposed reading at the actual shared fence site.
Participation is required only there. A transfer whose destination is
empty makes no same-PE delivery claim. -/
theorem completed_deliveries (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f) (done : Complete f)
    (q : Delivered.Route p.W) {part : Nat → Agent → Prop}
    (ord : fenced_nbi_delivery_before_same_pe_update part f.history) :
    ∃ j k : Nat, j < k ∧
      f.history[j]? = some (.issued (Delivered.owner q) (Params.fence q)) ∧
      f.history[k]? = some (.issued (Delivered.owner q) (p.notify q)) ∧
      (part j (GridSignals.elected q.1 q.2) →
        ∀ t : Transfer, (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q)) →
          ∀ cell ∈ t.dst, ∃ i d : Nat, i < j ∧ d < k ∧
            f.history[i]? = some (.issued (Delivered.owner q) (Params.issue q t)) ∧
            f.history[d]? = some (.delivered (Delivered.owner q) t i)) := by
  obtain ⟨i,j,k,ij,jk,hi,hj,hk,head⟩ := complete_sites p reach w init run done q
  refine ⟨j,k,jk,hj,hk,?_⟩
  intro calls t tx cell dst
  obtain ⟨u,uj,hu⟩ : ∃ u < j,
      f.history[u]? = some (.issued (Delivered.owner q) (Params.issue q t)) := by
    rcases tx with rfl | ⟨dispatch,rfl⟩
    · exact ⟨i,ij,hi⟩
    · obtain ⟨u,_,uj,hu⟩ := head dispatch
      exact ⟨u,uj,hu⟩
  obtain ⟨d,dk,hd⟩ := delivery_before_set p q ord t tx uj jk hu hj hk calls dst
  exact ⟨u,d,uj,dk,hu,hd⟩

/-- Positive control for the trace filter, not a complete schedule.
The two-PE header can be delivered *after* the fence and before the SET.
All three events match the antecedent with the elected thread as caller. -/
theorem header_after_fence :
    let h : History := [.issued writer (issue headerPut), .issued writer fence,
      .delivered writer headerPut 0, .issued writer notify]
    Ordered (fun j a => j = 1 ∧ a = writerLane) h ∧
      ∃ d, 1 < d ∧ d < 3 ∧ h[d]? = some (.delivered writer headerPut 0) := by
  intro h
  refine ⟨?_, 2, by decide, by decide, rfl⟩
  intro i j k a b caller t word value pe ij jk hi _ hk _ _ _ part _ _
  obtain ⟨rfl,rfl⟩ := part
  have zero : i = 0 := by omega
  subst i
  change some (writer, Event.initiate headerPut) = some (a, Event.initiate t) at hi
  obtain ⟨ha,ht⟩ := Prod.mk.inj (Option.some.inj hi)
  have et := Event.initiate.inj ht
  subst a t
  by_cases eq : k = 2
  · subst k
    cases hk
  · exact ⟨2,by omega,rfl⟩

#axiomsClean header_after_fence
/--
info: Trust assumptions used by header_after_fence:
  none
-/
#guard_msgs in
#print_trust_assumptions header_after_fence

#axiomsClean program_sites
/--
info: Trust assumptions used by program_sites:
  none
-/
#guard_msgs in
#print_trust_assumptions program_sites

#axiomsClean complete_sites
/--
info: Trust assumptions used by complete_sites:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_sites

#axiomsClean completed_deliveries
/--
info: Trust assumptions used by completed_deliveries:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions completed_deliveries

#axiomsClean complete_program
/--
info: Trust assumptions used by complete_program:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_program

#axiomsClean different_actors
/--
info: Trust assumptions used by different_actors:
  none
-/
#guard_msgs in
#print_trust_assumptions different_actors

#axiomsClean delivery_before_set
/--
info: Trust assumptions used by delivery_before_set:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_before_set

#axiomsClean weak_dispatch
/--
info: Trust assumptions used by weak_dispatch:
  none
-/
#guard_msgs in
#print_trust_assumptions weak_dispatch

end VeriTile.Tests.K6FenceProbe
