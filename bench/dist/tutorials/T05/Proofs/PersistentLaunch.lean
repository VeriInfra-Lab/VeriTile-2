import bench.dist.tutorials.T05.Proofs.PersistentSegment

/-! UNSIGNED (#1570). Standalone K10 after the host has placed the scatter
buffer. The only scheduled agents are the actual persistent CTAs. There is
no event in K10 at which S4 would split the sequential grid-stride loop. -/
namespace VeriTile.Bench.T05.PersistentRoles
open Capped.Persistent
open Capped (sliceReads_eq index_slice slice_lt)
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Tests.E2ReadsFromDetermined (emptySeg)
noncomputable section

variable {g : Geometry} {w : CellWrites} {s f : Config Unit} {c : Choice} {cs : Schedule}

def actor (u : Role g) : Agent := .cta ⟨u.1,[u.2]⟩

theorem actor_inj {u v : Role g} : actor u = actor v ↔ u = v := by
  simp [actor,Prod.ext_iff,Fin.ext_iff]

def decode (g : Geometry) : Agent → Option (Role g)
  | .cta ⟨r,[p]⟩ => if h : r < g.ranks ∧ p < grid g then some (⟨r,h.1⟩,⟨p,h.2⟩) else none
  | _ => none

@[simp] theorem decode_actor (u : Role g) : decode g (actor u) = some u := by
  simp [decode,actor,u.1.isLt,u.2.isLt]

private theorem actor_decode {a : Agent} {u : Role g} (d : decode g a = some u) :
    actor u = a := by
  unfold decode at d
  split at d
  · split at d
    · cases d; rfl
    · contradiction
  · contradiction

def launch (g : Geometry) (w : CellWrites) : Launch Unit where
  program a := ⟨fun _ => match decode g a with
    | some u => segment u
    | none => emptySeg a, fun _ _ => .finish⟩
  start a := (decode g a).map fun _ => ()
  symm := fun _ => Bool.false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def record (u : Role g) : Occurrence := .segment (actor u) (reads u) (writes u)

private theorem read_addr {u : Role g} {p : Addr} (h : p ∈ reads u) :
    p.space = .global u.1 ∧ p.region = "scatter" := by
  obtain ⟨b,_,mem⟩ := h
  rw [sliceReads_eq] at mem
  obtain ⟨_,_,_,_,_,rfl⟩ := mem
  exact ⟨rfl,rfl⟩

private theorem no_alias {v : Role g} {p : Addr} (r : p.region = "scatter") (w : p ∈ writes v) :
    False := by
  obtain ⟨_,_,rfl⟩ := w
  exact (by decide : ("output" : RegionName) ≠ "scatter") r

private theorem one_writer {u v : Role g} {p : Addr} (a : p ∈ writes u) (b : p ∈ writes v) :
    u = v := by
  obtain ⟨i,pi,rfl⟩ := a
  obtain ⟨j,pj,eq⟩ := b
  obtain ⟨rank,rfl⟩ := outputSlot_injective eq
  have pos := Nat.zero_lt_of_lt u.2.isLt
  have cap := lt_of_lt_of_le pos (min_le_right (tiles g) g.sms)
  exact Prod.ext rank ((unique_owner g cap ⟨_,((mem_visits pos).mp pi).1⟩).unique pi pj)

private structure Shape (g : Geometry) (s : Config Unit) : Prop where
  pending : s.pending = []
  history : ∀ o ∈ s.history, ∃ u : Role g, o = record u
  pc : ∀ a cur, s.pc a = some cur → ∃ u : Role g, a = actor u ∧ cur = .ready ()

private theorem initial (g : Geometry) (w : CellWrites) (m : DistState) :
    Shape g ((launch g w).initial m) := by
  refine ⟨rfl,by simp [Launch.initial],?_⟩
  intro a cur h
  cases j : decode g a with
  | none => simp [Launch.initial,launch,j] at h
  | some u => exact ⟨u,(actor_decode j).symm,by simpa [Launch.initial,launch,j] using h.symm⟩

private theorem classify (S : Shape g s) (st : step (launch g w) s c f) :
    ∃ u : Role g, ∃ mem, c = .agent (actor u) ∧ s.pc (actor u) = some (.ready ()) ∧
      (segment u).run s.mem = some mem ∧
      f = {s with mem := mem, history := s.history ++ [record u], pc := Function.update s.pc (actor u) none} := by
  cases st with
  | segment pc code owner access success =>
    obtain ⟨u,rfl,_⟩ := S.pc _ _ pc
    subst code
    simp only [launch,decode_actor] at success ⊢
    exact ⟨u,_,rfl,pc,success,rfl⟩
  | fire pc _ _ =>
    obtain ⟨_,_,contra⟩ := S.pc _ _ pc
    cases contra
  | deliver shape _ _ _ _ =>
    rw [S.pending] at shape
    simp at shape

private theorem advance (S : Shape g s) (st : step (launch g w) s c f) : Shape g f := by
  obtain ⟨u,_,_,_,_,rfl⟩ := classify S st
  refine ⟨S.pending,?_,?_⟩
  · intro o ho; simp at ho; rcases ho with h|rfl; exact S.history _ h; exact ⟨u,rfl⟩
  · intro a cur h
    change Function.update s.pc (actor u) none a = some cur at h
    by_cases eq : a = actor u
    · rw [eq,Function.update_self] at h; cases h
    · exact S.pc _ _ (by simpa [Function.update_of_ne eq] using h)

private theorem shape (run : Run (launch g w) s cs f) (S : Shape g s) : Shape g f := by
  induction run with
  | nil => exact S
  | cons st _ ih => exact ih (advance S st)

private theorem access_cases {u : Role g} {p : Addr} {k : AccessKind} {m : Mode}
    (a : (record u).access p k m) :
    (k = .load ∧ p ∈ reads u) ∨ (k = .store ∧ p ∈ writes u) := by
  cases k <;> cases m <;> simp_all [record,Occurrence.access]

theorem drf (g : Geometry) (w : CellWrites) (m : DistState) : DRF (launch g w) m := by
  rintro sched f run ⟨i,j,x,y,p,k,k',m,m',lt,hx,hy,ax,ay,wr,_,unordered⟩
  have S := shape run (initial _ _ _)
  obtain ⟨u,rfl⟩ := S.history _ (List.mem_of_getElem? hx)
  obtain ⟨v,rfl⟩ := S.history _ (List.mem_of_getElem? hy)
  rcases access_cases ax with ⟨rfl,ar⟩|⟨rfl,aw⟩ <;> rcases access_cases ay with ⟨rfl,br⟩|⟨rfl,bw⟩
  · simp [AccessKind.writes] at wr
  · exact no_alias (read_addr ar).2 bw
  · exact no_alias (read_addr br).2 aw
  · obtain rfl := one_writer aw bw
    exact unordered (.single ⟨_,_,hx,hy,lt,.inl ⟨_,rfl,rfl⟩⟩)

theorem launch_sound (g : Geometry) (w : CellWrites) : SoundLaunch (launch g w) := by
  constructor
  · intro a pc s t _ _; rfl
  · intro a pc
    cases j : decode g a with
    | none =>
      simp only [launch,j]
      exact VeriTile.Tests.FetchAddObservation.emptySound a
    | some u => simpa [launch,j] using sound u
  · intro a c start ha
    cases j : decode g a with
    | none => simp [launch,j] at start
    | some u =>
      rw [← actor_decode j] at ha
      simp [actor,Agent.cta?] at ha; subst c; rfl
  · intro a pc s h t k eq; cases eq
  · intro s sched f run x hx y hy a xa ya
    have S := shape run (initial _ _ _)
    obtain ⟨u,rfl⟩ := S.history _ hx
    obtain ⟨v,rfl⟩ := S.history _ hy
    change some (actor u) = some a at xa
    change some (actor v) = some a at ya
    obtain rfl := actor_inj.mp ((Option.some.inj xa).trans (Option.some.inj ya).symm)
    exact .inl rfl
  · intro s sched f run x hx y hy c g t xt yt a b xa yb
    obtain ⟨u,rfl⟩ := (shape run (initial _ _ _)).history _ hx
    cases xt
  · exact Launch.BarrierFree.rosters fun x ⟨a, pc, σ, h, t, k, nx, hx⟩ => by cases nx

private structure Values (x : Inputs g) (s : Config Unit) : Prop where
  placed : Placed x s.mem
  output : ∀ (u : Role g) (i : Coord g), CapExecution.index i ∈ rounds u →
    s.pc (actor u) = none → s.mem.cell (outputSlot u.1 i.1 i.2) =
      finiteCell (reduceScatter (fun q _ => shapeOrder (senders q)) x u.1 i)

private theorem advance_values {x : Inputs g} (S : Shape g s) (V : Values x s)
    (st : step (launch g w) s c f) : Values x f := by
  obtain ⟨u,after,_,_,exec,rfl⟩ := classify S st
  obtain ⟨_,ez,out⟩ := segment_run x u s.mem V.placed
  rw [ez] at exec; cases exec
  constructor
  · intro r i src
    change (after.cell _).readAs .real = _
    have eq := Segment.frame (sound u) ez (p := scatterSlot r src i.1 i.2)
      (fun mem => no_alias rfl mem)
    exact (congrArg (fun c : MemCell => c.readAs .real) eq).trans (V.placed r i src)
  · intro v i hi pc
    change after.cell _ = _
    by_cases same : v = u
    · subst v; exact out i hi
    · have own : outputSlot v.1 i.1 i.2 ∈ writes v := ⟨i,hi,rfl⟩
      rw [Segment.frame (sound u) ez (fun mem => same (one_writer own mem))]
      exact V.output v i hi ((Function.update_of_ne (actor_inj.not.mpr same) _ _).symm.trans pc)

private theorem reachable {m : DistState} {x : Inputs g} (placed : Placed x m)
    (run : Run (launch g w) ((launch g w).initial m) cs f) : Shape g f ∧ Values x f := by
  suffices ∀ s : Config Unit, Shape g s → Values x s →
      Run (launch g w) s cs f → Shape g f ∧ Values x f from
    this _ (initial _ _ _) ⟨placed,fun u _ _ h => by simp [Launch.initial,launch] at h⟩ run
  clear run
  intro s S V r
  induction r with
  | nil => exact ⟨S,V⟩
  | cons st _ ih => exact ih (advance S st) (advance_values S V st)

/-- A real transition at any prefix consumes one ready role. It commits
every round's results together and frames every address outside the CTA. -/
theorem scheduled {m : DistState} {x : Inputs g} (placed : Placed x m)
    (prefixRun : Run (launch g w) ((launch g w).initial m) cs s) (u : Role g)
    (st : step (launch g w) s (.agent (actor u)) f) :
    s.pc (actor u) = some (.ready ()) ∧ f.pc (actor u) = none ∧
    f.history = s.history ++ [record u] ∧ (segment u).run s.mem = some f.mem ∧
    (∀ i : Coord g, CapExecution.index i ∈ rounds u →
      f.mem.cell (outputSlot u.1 i.1 i.2) =
        finiteCell (reduceScatter (fun q _ => shapeOrder (senders q)) x u.1 i)) ∧
    (∀ p ∉ writes u, f.mem.cell p = s.mem.cell p) := by
  obtain ⟨S,V⟩ := reachable (x := x) placed prefixRun
  obtain ⟨v,after,job,pc,exec,rfl⟩ := classify S st
  obtain rfl := actor_inj.mp (Choice.agent.inj job)
  have gone : Function.update s.pc (actor u) none (actor u) = none := Function.update_self _ _ _
  exact ⟨pc,gone,rfl,exec,fun i hi => (advance_values S V st).output u i hi gone,
    fun _ h => Segment.frame (sound u) exec h⟩

private theorem enabled {x : Inputs g} (S : Shape g s) (V : Values x s)
    (u : Role g) (pc : s.pc (actor u) = some (.ready ())) :
    ∃ f, step (launch g w) s (.agent (actor u)) f := by
  obtain ⟨after,exec,_⟩ := segment_run x u s.mem V.placed
  have code : segment u = ((launch g w).program (actor u)).segment () := by simp [launch]
  refine ⟨_,step.segment pc code rfl ?_ exec⟩
  intro p hp
  have space : p.space = .global u.1 := by
    change p ∈ reads u ∪ writes u at hp
    rcases hp with mem|⟨_,_,rfl⟩
    · exact (read_addr mem).1
    · rfl
  refine ⟨by unfold AccessibleAt; rw [space]; exact ⟨trivial,.inl rfl⟩,?_⟩
  apply VeriTile.Tests.FetchAddObservation.notInFlight
  intro e he _
  obtain ⟨o,ho,oe⟩ := List.mem_filterMap.mp he
  obtain ⟨v,rfl⟩ := S.history _ ho
  contradiction

/-- Any order of the outstanding roles works. Exactly one S4 segment is
recorded per role, irrespective of how many rounds that CTA owns. -/
private theorem finish {x : Inputs g} (w : CellWrites) (jobs : List (Role g)) (nd : jobs.Nodup)
    (S : Shape g s) (V : Values x s)
    (pcs : ∀ u, s.pc (actor u) = if u ∈ jobs then some (.ready ()) else none) :
    ∃ f, Run (launch g w) s (jobs.map (fun u => .agent (actor u))) f ∧
      Complete f ∧ f.history = s.history ++ jobs.map record := by
  induction jobs generalizing s with
  | nil =>
    refine ⟨s,.nil _,⟨fun a => ?_,by rw [S.pending]; simp⟩,by simp⟩
    cases h : s.pc a with
    | none => rfl
    | some cur =>
      obtain ⟨u,rfl,_⟩ := S.pc _ _ h
      rw [pcs] at h
      contradiction
  | cons u rest ih =>
    obtain ⟨nr,nd⟩ := List.nodup_cons.mp nd
    obtain ⟨mid,st⟩ := enabled (w := w) S V u (by simp [pcs])
    obtain ⟨v,_,job,_,_,eq⟩ := classify S st
    obtain rfl := actor_inj.mp (Choice.agent.inj job)
    obtain ⟨f,run,done,hist⟩ := ih nd (advance S st) (advance_values S V st) (by
      intro v
      rw [eq]
      change Function.update s.pc (actor u) none (actor v) = _
      by_cases same : v = u
      · subst v; simp [nr]
      · rw [Function.update_of_ne (actor_inj.not.mpr same),pcs]
        simp [same])
    refine ⟨f,.cons st run,done,?_⟩
    rw [hist,eq]
    simp

theorem run_order {m : DistState} {x : Inputs g} (w : CellWrites) (placed : Placed x m)
    (jobs : List (Role g)) (nd : jobs.Nodup) (all : ∀ u, u ∈ jobs) :
    ∃ f, Run (launch g w) ((launch g w).initial m) (jobs.map (fun u => .agent (actor u))) f ∧
      Complete f ∧ f.history = jobs.map record := by
  simpa only [Launch.initial,List.nil_append] using
    finish (x := x) w jobs nd (initial g w m)
      ⟨placed,fun u _ _ h => by simp [Launch.initial,launch] at h⟩
      (fun u => by simp [Launch.initial,launch,all u])

theorem progress {m : DistState} {x : Inputs g} (w : CellWrites) (placed : Placed x m) :
    CanCompleteFromEveryPrefix (launch g w) m := by
  classical
  intro cs f run
  obtain ⟨S,V⟩ := reachable (x := x) placed run
  let jobs := Finset.univ.toList.filter (fun u : Role g => (f.pc (actor u)).isSome)
  have pcs (u : Role g) : f.pc (actor u) = if u ∈ jobs then some (.ready ()) else none := by
    cases h : f.pc (actor u) with
    | none => simp [jobs,h]
    | some cur =>
      obtain ⟨_,_,rfl⟩ := S.pc _ _ h
      simp [jobs,h]
  obtain ⟨t,r,done,_⟩ := finish w jobs ((Finset.nodup_toList _).filter _) S V pcs
  exact ⟨_,t,r,done⟩

/-- Every prefix is safe and extendible. Every complete run computes S7
from the placed scatter, for arbitrary positive SMS caps and partial tiles. -/
theorem model (g : Geometry) (cap : 0 < g.sms) (w : CellWrites) {m : DistState}
    (x : Inputs g) (placed : Placed x m) :
    ImplementsAll (launch g w) m (fun f => Output x f.mem) ∧
      CanCompleteFromEveryPrefix (launch g w) m ∧ Completes (launch g w) m := by
  have extend := progress (x := x) w placed
  obtain ⟨_,_,run,done⟩ := extend [] _ (.nil _)
  refine ⟨⟨⟨launch_sound _ _,drf _ _ _,?_⟩,?_⟩,extend,_,_,run,done,drf _ _ _ _ _ run⟩
  · rintro cs f r (⟨a,cur,pc,stuck,_⟩ | ⟨o,ho,_⟩)
    · obtain ⟨S,V⟩ := reachable (x := x) placed r
      obtain ⟨u,rfl,rfl⟩ := S.pc _ _ pc
      exact stuck (enabled S V u pc)
    · rw [(shape r (initial _ _ _)).pending] at ho
      contradiction
  · intro cs f r complete rank i
    have bound : CapExecution.index i < tiles g := by
      rw [index_slice]
      exact slice_lt (n := g.ranks) (sms := g.sms) ⟨_,tileIndex_lt_grid i⟩
    obtain ⟨p,hp,_⟩ := unique_owner g cap ⟨_,bound⟩
    exact (reachable (x := x) placed r).2.output (rank,p) i hp (complete.1 _)

#axiomsClean scheduled
#axiomsClean launch_sound
#axiomsClean drf
#axiomsClean run_order
#axiomsClean progress
#axiomsClean model
#print_trust_assumptions run_order
#print_trust_assumptions model

end
end VeriTile.Bench.T05.PersistentRoles
