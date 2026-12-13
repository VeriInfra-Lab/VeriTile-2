import VeriTile.Dist.Judgment

/-! Unsigned #1536. The only extra observable events are word acquires, which
leave counters, transfers, and the barrier roster unchanged. -/
namespace VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Dist

def acq (a : Agent) (p : Addr) : Emission :=
  ⟨a, .wait (.word p) .ge 1 (.atomic .gpu .acquire), .noValue⟩

inductive Passive : Occurrence → Prop
  | idle (a : Agent) : Passive (.segment a ∅ ∅)
  | acquire (a : Agent) (p : Addr) (local_ : p.space = .global a.rankOf)
      (reg : p.region.name = "T06.final.stream") : Passive (.issued a (acq a p))

theorem Passive.access {x : Occurrence} (h : Passive x) {p : Addr} {k m} (a : x.access p k m) :
    k = .load ∧ p.space = .global x.owner.rankOf ∧ p.region.name = "T06.final.stream" ∧
    m = .atomic .gpu .acquire := by
  cases h with
  | idle => cases k <;> cases m <;> simp [Occurrence.access] at a
  | acquire who addr loc reg =>
    change (k,p,m) ∈ [(.load,addr,.atomic .gpu .acquire)] at a
    cases List.mem_singleton.mp a
    exact ⟨rfl,loc,reg,rfl⟩

theorem Passive.extendsRelease {x : Occurrence} (h : Passive x) (c : Counter) :
    x.extendsRelease c := by
  cases c with
  | word => intro k m a wr; rw [(h.access a).1] at wr; contradiction
  | _ =>
    intro e he b hb
    cases h with
    | idle => contradiction
    | acquire => cases he; contradiction

theorem Passive.onlyAddsTo {x : Occurrence} (h : Passive x) (c : Counter) :
    x.onlyAddsTo c := by
  cases h with
  | idle => exact fun _ _ bad => bad.elim
  | acquire => trivial

inductive More : Trace → Trace → Prop
  | nil : More [] []
  | cons {s t} (x : Agent × Event) (p : More s t) : More (x :: s) (x :: t)
  | wait {s t} (a : Agent) (p : Addr) (r : More s t) : More s ((a, (acq a p).event) :: t)

namespace More
variable {s t : Trace}

theorem refl (s : Trace) : More s s := by
  induction s with
  | nil => exact .nil
  | cons a _ ih => exact .cons a ih

theorem append (h : More s t) {s' t'} (k : More s' t') : More (s ++ s') (t ++ t') := by
  induction h with
  | nil => exact k
  | cons x _ ih => exact .cons x ih
  | wait a p _ ih => exact .wait a p ih

theorem idle (h : More s t) {x : Occurrence} (e : Passive x) :
    More s (t ++ [x].filterMap Occurrence.event?) := by
  cases e with
  | idle => simpa [Occurrence.event?] using h
  | acquire a p => simpa [Occurrence.event?] using h.append (s' := []) (.wait a p .nil)

theorem fold (h : More s t) {α : Type} (F : α → Agent × Event → α)
    (skip : ∀ n a p, F n (a,(acq a p).event) = n) (start : α) :
    t.foldl F start = s.foldl F start := by
  induction h generalizing start with
  | nil => rfl
  | cons _ _ ih => exact ih _
  | wait _ _ _ ih => simp [skip,ih]

theorem count (h : More s t) (F : Agent × Event → Bool)
    (skip : ∀ a p, F (a,(acq a p).event) = false) : t.countP F = s.countP F := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [List.countP_cons,ih]
  | wait _ _ _ ih => simp [skip,ih]

theorem value (h : More s t) (init : Counter → Nat) (c : Counter) :
    Counter.value init t c = Counter.value init s c :=
  h.fold _ (fun _ _ _ => rfl) _

theorem inFlight (h : More s t) (p : Addr) : InFlight t p ↔ InFlight s p := by
  have same (tr : Transfer) : tr.pending t = tr.pending s := by
    unfold Transfer.pending
    rw [h.count _ (by intros; rfl), h.count _ (by intros; rfl)]
  simp only [InFlight,same]

theorem arrivals (h : More s t) (a : Agent) (c : Counter) :
    Trace.arrivals t a c = Trace.arrivals s a c :=
  h.count _ (by intros; simp [acq, Event.bump?])

theorem sub (h : More s t) {x} (m : x ∈ s) : x ∈ t := by
  induction h with
  | nil => exact m
  | cons a _ ih =>
    rcases List.mem_cons.mp m with eq | m'
    · exact List.mem_cons.mpr (.inl eq)
    · exact List.mem_cons_of_mem _ (ih m')
  | wait _ _ _ ih => exact List.mem_cons_of_mem _ (ih m)

theorem split (h : More s t) {pre x post} (e : t = pre ++ x :: post) :
    (∃ l r, s = l ++ x :: r ∧ More l pre) ∨ ∃ a p, x = (a,(acq a p).event) := by
  induction h generalizing pre with
  | nil => simp at e
  | @cons s t y h ih =>
    cases pre with
    | nil => cases e; exact .inl ⟨[],s,rfl,.nil⟩
    | cons z pre =>
      obtain ⟨rfl,e'⟩ := List.cons.inj e
      rcases ih e' with ⟨l,r,rfl,sub⟩ | extra
      · exact .inl ⟨y::l,r,rfl,.cons y sub⟩
      · exact .inr extra
  | wait a p _ ih =>
    cases pre with
    | nil => cases e; exact .inr ⟨a,p,rfl⟩
    | cons z pre =>
      obtain ⟨rfl,e'⟩ := List.cons.inj e
      rcases ih e' with ⟨l,r,rfl,sub⟩ | extra
      · exact .inl ⟨l,r,rfl,.wait a p sub⟩
      · exact .inr extra

theorem bump (h : More s t) {x : Agent × Event} (m : x ∈ t) {b} (hb : x.2.bump? = some b) : x ∈ s := by
  obtain ⟨l,r,eq⟩ := List.append_of_mem m
  rcases h.split eq with ⟨l',r',rfl,_⟩ | ⟨_,_,rfl⟩
  · simp
  · contradiction

theorem rosters (h : More s t) {l : Launch Nat} (disc : RosterDiscipline l s) :
    RosterDiscipline l t := by
  intro pre x post e c kind
  rcases h.split e with ⟨l',r',eq,hp⟩ | ⟨a,p,rfl⟩
  · obtain ⟨hb,hw⟩ := disc _ _ _ eq c kind
    rw [hp.arrivals]
    refine ⟨?_,hw⟩
    intro b bump bc
    obtain ⟨members,m,rs,nd,init,mem,eq',zero⟩ := hb b bump bc
    exact ⟨members,m,rs,nd,init,mem,eq',zero.imp_right (fun ⟨mo,hmo⟩ => ⟨mo,hp.sub hmo⟩)⟩
  · constructor
    · intro _ bad; contradiction
    · intro cmp n m members bad; cases bad; contradiction

end More
end VeriTile.Bench.T06.FullHost.Expanded
