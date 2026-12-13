import bench.dist.tutorials.T06.Proofs.FullHostPassive

/-! Unsigned #1536. Inserting zero-footprint segments and their stream acquires preserves
happens-before. Transfer ticket numbers denote positions in the history,
so both pending and delivered operations must follow the order embedding. -/
namespace VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Dist

def ticket (f : Nat → Nat) (o : Outstanding) : Outstanding := {o with start := f o.start}

def shift (f : Nat → Nat) : Occurrence → Occurrence
  | .delivered a t i => .delivered a t (f i)
  | x => x

@[simp] theorem shift_event (f) (o : Occurrence) : (shift f o).event? = o.event? := by
  cases o <;> rfl

@[simp] theorem shift_program (f) (o : Occurrence) : (shift f o).program? = o.program? := by
  cases o <;> rfl

@[simp] theorem shift_owner (f) (o : Occurrence) : (shift f o).owner = o.owner := by
  cases o <;> rfl

@[simp] theorem shift_access (f) (o : Occurrence) (p : Addr) (k m) :
    (shift f o).access p k m = o.access p k m := by
  cases o <;> rfl

structure Pad (h g : History) (f : Nat → Nat) : Prop where
  mono : StrictMono f
  future : ∀ i, f (h.length + i) = g.length + i
  old : ∀ {i : Nat} {x : Occurrence}, h[i]? = some x → g[f i]? = some (shift f x)
  back : ∀ {j : Nat} {y : Occurrence}, g[j]? = some y →
    (∃ i x, h[i]? = some x ∧ j = f i ∧ y = shift f x) ∨ Passive y
  past : ∀ {j : Nat} {a t i}, h[j]? = some (Occurrence.delivered a t i) → i < h.length
  pre : ∀ i, i ≤ h.length → More ((h.take i).filterMap Occurrence.event?)
    ((g.take (f i)).filterMap Occurrence.event?)

namespace Pad
variable {h g : History} {f : Nat → Nat}

theorem empty : Pad [] [] id := by
  constructor
  · exact strictMono_id
  · intro; rfl
  · simp
  · simp
  · simp
  · intro _ _; simp; exact .nil

theorem last (s : Pad h g f) : f h.length = g.length := by simpa using s.future 0

theorem trace (s : Pad h g f) :
    More (h.filterMap Occurrence.event?) (g.filterMap Occurrence.event?) := by
  simpa [s.last] using s.pre h.length (le_refl _)

theorem snoc (s : Pad h g f) (x : Occurrence)
    (bound : ∀ a t i, x = .delivered a t i → i < h.length) :
    Pad (h ++ [x]) (g ++ [shift f x]) f where
  mono := s.mono
  future := by
    intro i
    simp only [List.length_append, List.length_singleton, Nat.add_assoc, s.future]
  old := by
    intro i y hy
    by_cases hi : i < h.length
    · rw [List.getElem?_append_left hi] at hy
      rw [List.getElem?_append_left (s.last ▸ s.mono hi)]
      exact s.old hy
    · rw [List.getElem?_append_right (by omega)] at hy
      have hi' : i = h.length := by
        have := (List.getElem?_eq_some_iff.mp hy).choose
        simp only [List.length_singleton] at this
        omega
      subst i
      simp at hy
      subst y
      simp [s.last]
  back := by
    intro j y hy
    by_cases hj : j < g.length
    · rw [List.getElem?_append_left hj] at hy
      rcases s.back hy with ⟨i, z, hz, eq, eq'⟩ | idle
      · exact .inl ⟨i, z, (List.getElem?_append_left (List.getElem?_eq_some_iff.mp hz).choose).trans hz, eq, eq'⟩
      · exact .inr idle
    · rw [List.getElem?_append_right (by omega)] at hy
      have hj' : j = g.length := by
        have := (List.getElem?_eq_some_iff.mp hy).choose
        simp only [List.length_singleton] at this
        omega
      subst j
      simp at hy
      exact .inl ⟨h.length, x, by simp, s.last.symm, hy.symm⟩
  past := by
    intro j a t i at_
    simp only [List.length_append, List.length_singleton]
    by_cases hj : j < h.length
    · rw [List.getElem?_append_left hj] at at_
      exact Nat.lt_succ_of_lt (s.past at_)
    · have hj' := (List.getElem?_eq_some_iff.mp at_).choose
      simp only [List.length_append, List.length_singleton] at hj'
      have : j = h.length := by omega
      subst j
      simp at at_
      exact Nat.lt_succ_of_lt (bound _ _ _ at_)
  pre := by
    intro i hi
    by_cases lt : i ≤ h.length
    · have le : f i ≤ g.length := by rw [← s.last]; exact s.mono.monotone lt
      rw [List.take_append_of_le_length le, List.take_append_of_le_length lt]
      exact s.pre _ lt
    · simp only [List.length_append, List.length_singleton] at hi
      have : i = h.length + 1 := by omega
      rw [this, s.future]
      rw [List.take_of_length_le (by simp), List.take_of_length_le (by simp)]
      rw [List.filterMap_append,List.filterMap_append]
      apply s.trace.append
      cases x <;> exact .refl _

def skip (h : History) (f : Nat → Nat) (i : Nat) := if i < h.length then f i else f i + 1

theorem idle (s : Pad h g f) {y : Occurrence} (e : Passive y) : Pad h (g ++ [y]) (skip h f) where
  mono := by
    intro i j lt; have := s.mono lt
    unfold skip; split <;> split <;> omega
  future := by
    intro i; simp [skip, s.future]; omega
  old := by
    intro i x hx
    have lt := (List.getElem?_eq_some_iff.mp hx).choose
    have ge : f i < g.length := by rw [← s.last]; exact s.mono lt
    rw [skip, if_pos lt, List.getElem?_append_left ge]
    have eq : shift (skip h f) x = shift f x := by
      cases x with
      | delivered => simp [shift, skip, s.past hx]
      | _ => rfl
    rw [eq]
    exact s.old hx
  back := by
    intro j z hy
    by_cases hj : j < g.length
    · rw [List.getElem?_append_left hj] at hy
      rcases s.back hy with ⟨i, x, hx, rfl, rfl⟩ | idle
      · refine .inl ⟨i, x, hx, by simp [skip, (List.getElem?_eq_some_iff.mp hx).choose], ?_⟩
        cases x with
        | delivered => simp [shift, skip, s.past hx]
        | _ => rfl
      · exact .inr idle
    · have hj' := (List.getElem?_eq_some_iff.mp hy).choose
      simp only [List.length_append, List.length_singleton] at hj'
      have : j = g.length := by omega
      subst j
      simp at hy
      exact .inr (hy ▸ e)
  past := s.past
  pre := by
    intro i hi
    rcases Nat.lt_or_eq_of_le hi with lt | rfl
    · have le : f i ≤ g.length := by rw [← s.last]; exact (s.mono lt).le
      rw [skip, if_pos lt, List.take_append_of_le_length le]
      exact s.pre _ hi
    · rw [skip, if_neg (by omega), s.last, List.take_length, List.take_of_length_le (by simp)]
      rw [List.filterMap_append]
      exact s.trace.idle e

theorem event (s : Pad h g f) {i : Nat} {e} (hx : (h[i]? >>= Occurrence.event?) = some e) :
    (g[f i]? >>= Occurrence.event?) = some e := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hx
  simp [s.old hx, ex]

theorem program (s : Pad h g f) {i : Nat} {a} (hx : (h[i]? >>= Occurrence.program?) = some a) :
    (g[f i]? >>= Occurrence.program?) = some a := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hx
  simp [s.old hx, ex]

theorem event_back (s : Pad h g f) {j : Nat} {a m} (hy : (g[j]? >>= Occurrence.event?) = some (a,.fence m)) :
    ∃ i, j = f i ∧ (h[i]? >>= Occurrence.event?) = some (a,.fence m) := by
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp hy
  rcases s.back hy with ⟨i,x,hx,eq,rfl⟩ | extra
  · exact ⟨i, eq, by simpa [hx] using ey⟩
  · cases extra <;> simp [Occurrence.event?,acq] at ey

theorem reads (s : Pad h g f) {i j c} (r : ReadsFrom h i j c) : ReadsFrom g (f i) (f j) c := by
  refine ⟨s.mono r.1, ?_, r.2.2⟩
  intro k x ik kj hx
  rcases s.back hx with ⟨l,y,hy,rfl,rfl⟩ | extra
  · have p := r.2.1 _ _ (s.mono.lt_iff_lt.mp ik) (s.mono.lt_iff_lt.mp kj) hy
    cases c <;> simp only [Occurrence.extendsRelease, shift_access, shift_event] <;> exact p
  · exact extra.extendsRelease _

variable {l u : Launch Nat} {p : Addr} {i j : Nat}

theorem count (s : Pad h g f) (reach : u.reach = l.reach)
    (r : CountingEdge l h p i j) : CountingEdge u g p (f i) (f j) := by
  obtain ⟨a,e,b,c,n,m,cmp,w,m',lt,ev,bump,acq,cmp',kind,middle,scope⟩ := r
  refine ⟨a,e,b,c,n,m,cmp,w,m',s.mono lt,s.event ev,bump,s.event acq,cmp',kind,?_,reach.symm ▸ scope⟩
  intro k x ik kj hx
  rcases s.back hx with ⟨q,y,hy,rfl,rfl⟩ | extra
  · have good := middle _ _ (s.mono.lt_iff_lt.mp ik) (s.mono.lt_iff_lt.mp kj) hy
    cases y <;> exact good
  · exact extra.onlyAddsTo _

theorem round (s : Pad h g f) (reach : u.reach = l.reach) (roster : u.roster = l.roster)
    (initial : u.initialCount = l.initialCount)
    (r : RoundEdge l h p i j) : RoundEdge u g p (f i) (f j) := by
  obtain ⟨c,a,b,m,m',members,k,kind,rs,nd,ha,hb,init,k0,lt,ei,ej,all_,arr,scope⟩ := r
  obtain ⟨x,hx,_⟩ := Option.bind_eq_some_iff.mp ei
  obtain ⟨y,hy,_⟩ := Option.bind_eq_some_iff.mp ej
  obtain ⟨hi,ex⟩ := List.getElem?_eq_some_iff.mp hx
  obtain ⟨gi,eg⟩ := List.getElem?_eq_some_iff.mp (s.old hx)
  have hj := (List.getElem?_eq_some_iff.mp hy).choose
  refine ⟨c,a,b,m,m',members,k,kind,roster.symm ▸ rs,nd,ha,hb,initial.symm ▸ init,k0,
    s.mono lt,s.event ei,s.event ej,?_,?_,reach.symm ▸ scope⟩
  · intro z hz ae hae b hb bc
    have he := (s.pre j hj.le).bump (List.mem_filterMap.mpr ⟨z,hz,hae⟩) hb
    obtain ⟨v,hv,he⟩ := List.mem_filterMap.mp he
    exact all_ v hv ae he b hb bc
  · have nxt : More ((h.take (i + 1)).filterMap Occurrence.event?)
          ((g.take (f i + 1)).filterMap Occurrence.event?) := by
      rw [List.take_succ_eq_append_getElem gi, List.take_succ_eq_append_getElem hi,
        List.filterMap_append, List.filterMap_append, ex,eg]
      apply (s.pre i hi.le).append
      cases x <;> exact .refl _
    dsimp only
    refine ⟨?_,fun who mem => ?_⟩
    · rw [nxt.count _ (by intros; simp [acq,Event.bump?])]
      exact arr.1
    · rw [(s.pre j hj.le).count _ (by intros; simp [acq,Event.bump?])]
      exact arr.2 who mem

theorem direct (s : Pad h g f) (reach : u.reach = l.reach) (roster : u.roster = l.roster)
    (initial : u.initialCount = l.initialCount)
    (d : DirectHB l h p i j) : DirectHB u g p (f i) (f j) := by
  obtain ⟨x,y,hx,hy,lt,z⟩ := d
  refine ⟨_,_,s.old hx,s.old hy,s.mono lt,?_⟩
  simp only [shift_program, shift_event]
  rcases z with po | re | ⟨a,t,hx,rfl⟩ | ⟨a,b,c,m,ex,ey,rel,rf,sync⟩ | co | be | qe
  · exact .inl po
  · exact .inr (.inl (s.round reach roster initial re))
  · exact .inr (.inr (.inl ⟨a,t,hx,rfl⟩))
  · exact .inr (.inr (.inr (.inl ⟨a,b,c,m,ex,ey,rel,s.reads rf, reach.symm ▸ sync⟩)))
  · exact .inr (.inr (.inr (.inr (.inl (s.count reach co)))))
  · obtain ⟨a,t,q,r,n,o,at_,qr,arr,re⟩ := be
    exact .inr (.inr (.inr (.inr (.inr (.inl ⟨a,t,f q,f r,n,o,s.old at_,s.mono qr,
      s.event arr,s.round reach roster initial re⟩)))))
  · obtain ⟨a,t,b,q,r,z,o,e,at_,dst,comp,co,qr,pq,pr,rank,ev,obs,pub⟩ := qe
    refine .inr (.inr (.inr (.inr (.inr (.inr ⟨a,t,f b,f q,f r,z,o,e,s.old at_,dst,comp,
      s.count rfl co,s.mono qr,s.program pq,s.program pr,rank,s.event ev,reach.symm ▸ obs,?_⟩)))))
    rcases pub with cc | ⟨rel,c,m,er,re,rf,sy⟩
    · exact .inl (s.count reach cc)
    · exact .inr ⟨rel,c,m,s.event er,re,s.reads rf,reach.symm ▸ sy⟩

theorem hb (s : Pad h g f) (reach : u.reach = l.reach) (roster : u.roster = l.roster)
    (initial : u.initialCount = l.initialCount)
    (d : HB l h p i j) : HB u g p (f i) (f j) := by
  induction d with
  | single e => exact .single (s.direct reach roster initial e)
  | tail _ e ih => exact .tail ih (s.direct reach roster initial e)

theorem race (s : Pad h g f) (reach : u.reach = l.reach) (roster : u.roster = l.roster)
    (initial : u.initialCount = l.initialCount) (atomic : ∀ x ∈ h, ∀ p k m, x.access p k m → p.region.name = "T06.final.stream" →
      p.space = .global x.owner.rankOf ∧ ∃ mo, m = .atomic .gpu mo)
    (d : DataRace u g) : DataRace l h := by
  obtain ⟨i,j,x,y,p,k,k',m,m',lt,hx,hy,ax,ay,wr,nonatomic,no⟩ := d
  rcases s.back hx with ⟨ii,xx,hxx,rfl,rfl⟩ | newx
  · rcases s.back hy with ⟨jj,yy,hyy,rfl,rfl⟩ | newy
    · simp only [shift_access,shift_owner] at ax ay nonatomic
      exact ⟨ii,jj,xx,yy,p,k,k',m,m',s.mono.lt_iff_lt.mp lt,hxx,hyy,ax,ay,wr,nonatomic,
        fun hb => no (s.hb reach roster initial hb)⟩
    · obtain ⟨_,sp,reg,rfl⟩ := newy.access ay
      rw [shift_access] at ax
      obtain ⟨eq,mo,rfl⟩ := atomic _ (List.mem_of_getElem? hxx) _ _ _ ax reg
      rw [shift_owner] at nonatomic
      have same := Space.global.inj (eq.symm.trans sp)
      exact (nonatomic ⟨same,same⟩).elim
  · obtain ⟨rfl,sp,reg,rfl⟩ := newx.access ax
    rcases s.back hy with ⟨jj,yy,hyy,rfl,rfl⟩ | newy
    · rw [shift_access] at ay
      obtain ⟨eq,mo,rfl⟩ := atomic _ (List.mem_of_getElem? hyy) _ _ _ ay reg
      rw [shift_owner] at nonatomic
      have same := Space.global.inj (sp.symm.trans eq)
      exact (nonatomic ⟨same,same⟩).elim
    · rw [(newy.access ay).1] at wr
      rcases wr with bad | bad <;> contradiction

end Pad
end VeriTile.Bench.T06.FullHost.Expanded
