import bench.dist.tutorials.T04.Proofs.StepBound
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1799. Standalone K6 client of the two-barrier communication plan.
The optional reading restricts histories. It adds no transition, HB edge
or assumption to the default model. -/

namespace VeriTile.Bench.K6FenceReading
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04
open GridCompleted (Params)
open private programEvents Position runPosition appendRun deliver_split mem_history_of_mem_programEvents
  from bench.dist.tutorials.T04.Proofs.HostReturnGrid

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

/-- T04:261 is unconditional, above the thread-zero branch at T04:262.
In this CTA projection we need only that elected lane. Recover its
participation from the same CTA's actual fence occurrence, never from
a sibling thread's fence or a separate CTA. -/
def Participates (h : History) (j : Nat) (caller : Agent) : Prop :=
  ∃ c, caller = .thread c 0 0 ∧
    h[j]? = some (.issued (.cta c) ⟨.cta c,.fence (.shmem .release),.noValue⟩)

theorem elected_participates {W : Nat} (q : Delivered.Route W) {h : History} {j : Nat}
    (fence : h[j]? = some (.issued (Delivered.owner q) (Params.fence q))) :
    Participates h j (GridSignals.elected q.1 q.2) :=
  ⟨Params.ctaOf q, rfl, fence⟩

/-- Unsigned interpretation of the optional reading for the K6
NBI / CTA fence / elected SET pattern. This is the sole order premise.
A successful delivery has to name the original issue ticket. -/
def fenced_nbi_delivery_before_same_pe_update (h : History) : Prop :=
  ∀ (i j k : Nat) (a b caller : Agent) (t : Transfer) (word : Addr) (value pe : Nat),
    i < j → j < k →
    (h[i]? >>= Occurrence.event?) = some (a, .initiate t) →
    (h[j]? >>= Occurrence.event?) = some (b, .fence (.shmem .release)) →
    (h[k]? >>= Occurrence.event?) = some
      (caller, .bump ⟨.word word, .set, value, .shmem .release⟩) →
    t.nbi = Bool.true → FenceCovers caller a → FenceCovers caller b → Participates h j caller →
    word.space = .global pe → (∃ p ∈ t.dst, p.space = .global pe) →
    ∃ d < k, h[d]? = some (.delivered a t i)

/-- The owner's signature is pending. Attach metadata to the actual
production premise here and in importing clients. At sign-off replace this local
attribute with the signed registration. -/
def fenceMetadata (h : History) : TrustAssumption where
  name := `fenced_nbi_delivery_before_same_pe_update
  statement := fenced_nbi_delivery_before_same_pe_update h
  sourceOrRationale := "Unsigned #1799. E-NV1 and E-NV3 disagree on fence ordering."
  affectedKernels := ["K6"]
  assumptionClass := .semanticSource

attribute [trust_assumption fenceMetadata] fenced_nbi_delivery_before_same_pe_update

/-- The CTA put and fence include the elected thread that issues SET. -/
theorem delivery_before_set (p : Params) (q : Delivered.Route p.W)
    {h : History}
    (order : fenced_nbi_delivery_before_same_pe_update h)
    (t : Transfer) (tx : t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))
    {i j k : Nat} (hij : i < j) (hjk : j < k)
    (hi : h[i]? = some (.issued (Delivered.owner q) (Params.issue q t)))
    (hj : h[j]? = some (.issued (Delivered.owner q) (Params.fence q)))
    (hk : h[k]? = some (.issued (Delivered.owner q) (p.notify q)))
    {cell : Addr} (dst : cell ∈ t.dst) :
    ∃ d < k, h[d]? = some (.delivered (Delivered.owner q) t i) := by
  have hnbi : t.nbi = Bool.true := by rcases tx with rfl | ⟨_, rfl⟩ <;> rfl
  refine order i j k (Delivered.owner q) (Delivered.owner q)
    (GridSignals.elected q.1 q.2) t (GridSignals.word p.bank q.1 q.2)
    p.roundCount q.2.val hij hjk
    (by rw [hi]; rfl) (by rw [hj]; rfl) (by rw [hk]; rfl) hnbi
    (different_actors p q t).2.2 (different_actors p q t).2.2 (elected_participates q hj) rfl ?_
  · refine ⟨cell, dst, ?_⟩
    rcases tx with rfl | ⟨_, rfl⟩ <;>
      simp only [Params.dataTx, Params.headerTx, Delivered.transfer, List.mem_map] at dst
    all_goals obtain ⟨_, _, rfl⟩ := dst; rfl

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
The elected participant is derived at that fence. A transfer whose
destination is empty makes no same-PE delivery claim. -/
theorem completed_deliveries (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f) (done : Complete f)
    (q : Delivered.Route p.W)
    (ord : fenced_nbi_delivery_before_same_pe_update f.history) :
    ∃ j k : Nat, j < k ∧
      f.history[j]? = some (.issued (Delivered.owner q) (Params.fence q)) ∧
      f.history[k]? = some (.issued (Delivered.owner q) (p.notify q)) ∧
      (∀ t : Transfer, (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q)) →
          ∀ cell ∈ t.dst, ∃ i d : Nat, i < j ∧ d < k ∧
            f.history[i]? = some (.issued (Delivered.owner q) (Params.issue q t)) ∧
            f.history[d]? = some (.delivered (Delivered.owner q) t i)) := by
  obtain ⟨i,j,k,ij,jk,hi,hj,hk,head⟩ := complete_sites p reach w init run done q
  refine ⟨j,k,jk,hj,hk,?_⟩
  intro t tx cell dst
  obtain ⟨u,uj,hu⟩ : ∃ u < j,
      f.history[u]? = some (.issued (Delivered.owner q) (Params.issue q t)) := by
    rcases tx with rfl | ⟨dispatch,rfl⟩
    · exact ⟨i,ij,hi⟩
    · obtain ⟨u,_,uj,hu⟩ := head dispatch
      exact ⟨u,uj,hu⟩
  obtain ⟨d,dk,hd⟩ := delivery_before_set p q ord t tx uj jk hu hj hk dst
  exact ⟨u,d,uj,dk,hu,hd⟩

/-- In a complete run the elected lane really issued the reciprocal EQ,
including when the launch omits quiet. -/
theorem wait_fired (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f) (done : Complete f)
    (q : Delivered.Route p.W) :
    ∃ i < f.history.length, f.history[i]? = some (.issued (Delivered.owner q) (p.waitFor q)) := by
  apply mem_history_of_mem_programEvents
  rw [complete_program p reach w init run done q]
  simp [Params.ctaCode]

/-! ### A complete schedule compatible with the optional reading

Use the prefix-extension result to choose one enabled program step
whenever the packet queue is empty. Deliver its packet immediately, if
any. The step bound for the full K6 launch bounds these choices. -/

private def Eager (h : History) : Prop :=
  ∀ i a t, (h[i]? >>= Occurrence.event?) = some (a,.initiate t) →
    h[i+1]? = some (.delivered a t i)

private theorem eager_append {h xs : History} (past : Eager h)
    (next : ∀ i a t, (xs[i]? >>= Occurrence.event?) = some (a,.initiate t) →
      xs[i+1]? = some (.delivered a t (h.length + i))) : Eager (h ++ xs) := by
  intro i a t hit
  by_cases hi : i < h.length
  · rw [List.getElem?_append_left hi] at hit
    have delivered := past i a t hit
    rwa [List.getElem?_append_left (List.getElem?_eq_some_iff.mp delivered).1]
  · have le := Nat.le_of_not_lt hi
    rw [List.getElem?_append_right le] at hit
    have delivered := next _ a t hit
    rw [Nat.add_sub_of_le le] at delivered
    rw [List.getElem?_append_right (by omega : h.length ≤ i+1),
      show i+1-h.length = i-h.length+1 by omega, delivered]

private theorem singleton_issue {p : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {cs f g c}
    (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f)
    (clear : f.pending = []) (st : step (HostReturnGrid.launch p reach w) f c g) :
    ∃ x, g.history = f.history ++ [x] ∧
      ((g.pending = [] ∧ ∀ a t, x.event? ≠ some (a,.initiate t)) ∨
       ∃ o, g.pending = [o] ∧ x.event? = some (o.owner,.initiate o.transfer) ∧
         o.start = f.history.length) := by
  cases st with
  | segment => exact ⟨_, rfl, .inl ⟨clear, by simp [Occurrence.event?]⟩⟩
  | @fire a _ _ _ _ _ atPC _ events =>
    have pos := runPosition run a
    rw [atPC] at pos
    obtain ⟨_,_,_,_,rfl,_,_⟩ := pos
    cases events with
    | cons _ _ _ fired rest =>
      cases rest
      refine ⟨_, rfl, ?_⟩
      cases fired
      case initiate =>
        simp only [clear]
        exact .inr ⟨_, rfl, rfl, rfl⟩
      all_goals exact .inl ⟨clear, by simp [Occurrence.event?]⟩
  | deliver outstanding => simp [clear] at outstanding

private theorem eager_more {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs f g c}
    (run : Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f)
    (clear : f.pending = []) (past : Eager f.history)
    (st : step (HostReturnGrid.launch p reach w) f c g) :
    ∃ ys z, Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) ys z ∧
      cs.length < ys.length ∧ z.pending = [] ∧ Eager z.history := by
  have run' := appendRun run (.cons st (.nil _))
  obtain ⟨x,hist,empty | ⟨o,pending,issued,start⟩⟩ := singleton_issue run clear st
  · refine ⟨_,_,run',by simp,empty.1,?_⟩
    rw [hist]
    apply eager_append past
    rintro (_|i) a t hit
    · exact (empty.2 a t hit).elim
    · simp at hit
  · obtain ⟨_,step',done,_,record,_⟩ := deliver_split cap width
      (pre := []) (post := []) (o := o) run' pending
    refine ⟨_,_,appendRun run' (.cons step' (.nil _)),by simp,done,?_⟩
    rw [record,hist,List.append_assoc]
    apply eager_append past
    rintro (_|(_|i)) a t hit
    · change x.event? = some (a,.initiate t) at hit
      rw [issued] at hit
      obtain ⟨rfl,eq⟩ := Prod.mk.inj (Option.some.inj hit)
      cases eq
      simp [start]
    · simp [Occurrence.event?] at hit
    · simp at hit

/-- A real complete host-return execution, even without issuer quiet.
The schedule chooses to deliver each packet on the next step. The optional
reading itself allows later deliveries before the corresponding SET. -/
theorem strong_run (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState)
    (joins : HostReturnGrid.InitializedJoinWords p.W init) :
    ∃ cs f, Run (HostReturnGrid.launch p reach w)
      ((HostReturnGrid.launch p reach w).initial init) cs f ∧ Complete f ∧
      fenced_nbi_delivery_before_same_pe_update f.history := by
  let l := HostReturnGrid.launch p reach w
  let bound := 25 * p.W ^ 2 + 3 * p.W
  have progress := HostReturnGrid.can_complete_from_every_prefix p cap width reach w init joins
  suffices ∀ n cs f, Run l (l.initial init) cs f → f.pending = [] → Eager f.history →
      bound ≤ cs.length + n → ∃ xs z, Run l (l.initial init) xs z ∧ Complete z ∧
        fenced_nbi_delivery_before_same_pe_update z.history from
    this bound [] _ (.nil _) rfl (by simp [Eager,Launch.initial]) (by simp)
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro cs f run clear order le
    obtain ⟨_,_,rest,done⟩ := progress cs f run
    cases rest with
    | nil =>
      refine ⟨_,_,run,done,?_⟩
      intro i j k a b caller t word value pe ij jk issue _ _ _ _ _ _ _ _
      exact ⟨i+1,by omega,order i a t issue⟩
    | cons st _ =>
      obtain ⟨ys,z,run',longer,clear',order'⟩ := eager_more cap width run clear order st
      have short : ys.length ≤ bound := HostReturnGrid.step_bound p reach w init run'
      exact ih (n-1) (by omega) ys z run' clear' order' (by omega)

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

#axiomsClean elected_participates
/--
info: Trust assumptions used by elected_participates:
  none
-/
#guard_msgs in
#print_trust_assumptions elected_participates

#axiomsClean delivery_before_set
/--
info: Trust assumptions used by delivery_before_set:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_before_set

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

#axiomsClean eager_append
/--
info: Trust assumptions used by eager_append:
  none
-/
#guard_msgs in
#print_trust_assumptions eager_append

#axiomsClean singleton_issue
/--
info: Trust assumptions used by singleton_issue:
  none
-/
#guard_msgs in
#print_trust_assumptions singleton_issue

#axiomsClean eager_more
/--
info: Trust assumptions used by eager_more:
  none
-/
#guard_msgs in
#print_trust_assumptions eager_more

#axiomsClean strong_run
/--
info: Trust assumptions used by strong_run:
  fenced_nbi_delivery_before_same_pe_update (semantic source)
-/
#guard_msgs in
#print_trust_assumptions strong_run

#axiomsClean wait_fired
/--
info: Trust assumptions used by wait_fired:
  none
-/
#guard_msgs in
#print_trust_assumptions wait_fired

end VeriTile.Bench.K6FenceReading
