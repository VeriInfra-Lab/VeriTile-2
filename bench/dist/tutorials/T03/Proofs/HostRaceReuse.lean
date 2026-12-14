import bench.dist.tutorials.T03.Proofs.HostPacketPending

/-! Unsigned #1433. The two-bank proof cannot be extended across a
reused remote delivery slot at own-rank reach. After a completion, the
first HB edge for that slot ends on its destination rank. Every further
edge stays there, whereas the next delivery is owned by the issuer. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff

variable {n l rounds threads width : Nat} {k4 : Bool} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

namespace Reuse

private def narrow (ev : Event) : Prop :=
  ∀ (c : Counter) (o : MemOrder), ev.acquireOf? ≠ some (c,.atomic .sys o)

private theorem narrow_role {i : Role n l rounds threads} {e : Emission}
    (hp : e ∈ emits k4 width i) :
    (actor k4 i).rankOf = e.actor.rankOf ∧ narrow e.event := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at hp
  all_goals
    split_ifs at hp <;> simp at hp
    repeat' first | (rcases hp with hp|hp) | (subst e)
    all_goals exact ⟨rfl,by simp [narrow,release,ctaEntry,ctaExit,threadEntry,threadExit,
      pollEv,Event.acquireOf?]⟩

private def Within (x : Occurrence) : Prop :=
  (∀ a, x.program? = some a → a.rankOf = x.owner.rankOf) ∧
  (∀ a ev, x.event? = some (a,ev) → narrow ev)

private theorem within_run
    (run : Run (launch n l rounds k4 width threads .ownRank w)
      ((launch n l rounds k4 width threads .ownRank w).initial m) cs f)
    {x} (mem : x ∈ f.history) : Within x := by
  cases x with
  | issued a e =>
    obtain ⟨i,rfl,h⟩ := role_of_issued run mem
    have info := narrow_role h
    simpa [Within,Occurrence.program?,Occurrence.owner,Occurrence.event?] using info
  | segment | delivered =>
    simp [Within,Occurrence.program?,Occurrence.owner,Occurrence.event?,narrow,Event.acquireOf?]

private theorem event_owner {x : Occurrence} {a ev} (eq : x.event? = some (a,ev)) :
    x.owner = a := by
  cases x <;> simp [Occurrence.event?] at eq <;> exact eq.1

private def Seed (r : Rank) (x : Occurrence) : Prop :=
  x.owner.rankOf = r ∨ ∃ a t start b,
    x = .delivered a t start ∧ t.completion = some b ∧ b.mode = .shmem .release

private theorem paired {p : Addr} {r : Rank} {x y : Occurrence} {a b u v c d g g'}
    (space : p.space = .global r) (start : Seed r x) (good : Within y)
    (ex : x.event? = some (a,u)) (ey : y.event? = some (b,v))
    (rel : u.releaseOf? = some (c,g)) (acq : v.acquireOf? = some (d,g'))
    (pair : Mode.Pairs .ownRank p a b g g') : y.owner.rankOf = r := by
  rw [event_owner ey]
  cases g <;> cases g' <;> try contradiction
  · rename_i s o s' o'
    have same : a.rankOf = b.rankOf := by
      by_contra ne
      have sys := Scope.covers_ne_rank_eq_sys pair.2.2.2 ne
      subst s'
      exact good.2 b v ey d o' acq
    rw [← same,← event_owner ex]
    rcases start with here|⟨owner,t,k,bump,rfl,done,signal⟩
    · exact here
    cases ex
    simp [Event.releaseOf?,done,signal] at rel
  · rcases pair.2.2 with impossible|rank
    · cases impossible
    exact Space.global.inj (rank.symm.trans space)

private theorem bump_release {u : Event} {b : Bump} (hit : u.bump? = some b) :
    u.releaseOf? = some (b.counter,b.mode) := by
  cases u <;> simp [Event.bump?] at hit
  · rw [← hit]; rfl
  · simp [Event.releaseOf?,hit]

private theorem direct
    (run : Run (launch n l rounds k4 width threads .ownRank w)
      ((launch n l rounds k4 width threads .ownRank w).initial m) cs f)
    {p : Addr} {r : Rank} {i j : Nat} {x y : Occurrence}
    (space : p.space = .global r) (hi : f.history[i]? = some x) (hj : f.history[j]? = some y)
    (start : Seed r x)
    (edge : DirectHB (launch n l rounds k4 width threads .ownRank w) f.history p i j) :
    y.owner.rankOf = r := by
  have first := within_run run (List.mem_of_getElem? hi)
  have last := within_run run (List.mem_of_getElem? hj)
  obtain ⟨a,b,ha,hb,_,cause⟩ := edge
  rw [hi] at ha; cases ha
  rw [hj] at hb; cases hb
  rcases cause with ⟨actor,ha,hb⟩|round|⟨issuer,t,ha,hb⟩|sync|counting|barrier|quiet
  · rw [← last.1 _ hb,first.1 _ ha]
    rcases start with here|⟨_,_,_,_,rfl,_⟩
    · exact here
    · cases ha
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,ex,ey,_,_,pair⟩ := round
    rw [hi] at ex; rw [hj] at ey
    exact paired space start last ex ey rfl rfl pair
  · subst y
    change issuer.rankOf = r
    rw [← event_owner ha]
    rcases start with here|⟨_,_,_,_,rfl,_⟩
    · exact here
    · cases ha
  · obtain ⟨⟨a,u⟩,⟨b,v⟩,_,_,ex,ey,_,_,_,_,_,rel,acq,pair⟩ := sync
    exact paired space start last ex ey rel acq pair
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,ex,bump,ey,_,_,_,pair⟩ := counting
    rw [hi] at ex; rw [hj] at ey
    exact paired space start last ex ey (bump_release bump) rfl pair
  · obtain ⟨a,t,k,u,e,o,hit,lt,entry,c,b,d,g,h,xs,generation,_,members,_,_,_,_,_,_,ex,_⟩ := barrier
    rw [entry] at ex
    cases ex
    cases members
  · obtain ⟨o,ev,_,_,ey,_,scope⟩ := quiet.target
    rw [hj] at ey
    rw [event_owner ey]
    rcases scope with he|he
    · cases he
    exact Space.global.inj (he.symm.trans space)

private theorem along
    (run : Run (launch n l rounds k4 width threads .ownRank w)
      ((launch n l rounds k4 width threads .ownRank w).initial m) cs f)
    {p : Addr} {r : Rank} {i j : Nat} {x y : Occurrence}
    (space : p.space = .global r) (hi : f.history[i]? = some x) (hj : f.history[j]? = some y)
    (start : Seed r x)
    (edge : HB (launch n l rounds k4 width threads .ownRank w) f.history p i j) :
    y.owner.rankOf = r := by
  induction edge generalizing y with
  | single one => exact direct run space hi hj start one
  | tail _ one ih =>
    obtain ⟨z,_,hz,_⟩ := id one
    exact direct run space hz hj (.inl (ih hz)) one

private theorem stored (k4 : Bool) (q : Fin rounds) (p : Pair n l) (i : Fin width) (start : Nat) :
    (Occurrence.delivered (sender k4 q p) (packet k4 width q p) start).access
      (addr width q (dst p) (src p) i) .store .plain := by
  simp only [Occurrence.access,Event.accesses]
  exact List.mem_append_left _ (List.mem_append_left _ (List.mem_map.mpr
    ⟨_,List.mem_map.mpr ⟨i.val,List.mem_range.mpr i.isLt,rfl⟩,rfl⟩))

private theorem conflict
    (run : Run (launch n l rounds k4 width threads .ownRank w)
      ((launch n l rounds k4 width threads .ownRank w).initial m) cs f)
    {q t : Fin rounds} {p : Pair n l} (remote : issuer k4 p ≠ dst p)
    (same : dataBank q = dataBank t) (u : Fin width) {i j a b : Nat} (lt : i < j)
    (hi : f.history[i]? = some (.delivered (sender k4 q p) (packet k4 width q p) a))
    (hj : f.history[j]? = some (.delivered (sender k4 t p) (packet k4 width t p) b)) :
    DataRace (launch n l rounds k4 width threads .ownRank w) f.history := by
  have physical : addr width q (dst p) (src p) u = addr width t (dst p) (src p) u := by
    unfold dataBank at same
    simp [addr,bankName,same]
  refine ⟨i,j,_,_,_,.store,.store,.plain,.plain,lt,hi,hj,stored _ _ _ u _,?_,.inl rfl,by simp [Mode.AtomicFor],?_⟩
  · rw [physical]; exact stored _ _ _ u _
  intro edge
  have here := along run (r:=rank (dst p)) rfl hi hj
    (.inr ⟨_,_,_,signal q p,rfl,rfl,rfl⟩) edge
  exact remote (rank_inj here)

private theorem complete_published
    (run : Run (launch n l rounds k4 width threads .ownRank w)
      ((launch n l rounds k4 width threads .ownRank w).initial m) cs f)
    (done : Complete f) (q : Fin rounds) (p : Pair n l) :
    published k4 width q p f.history := by
  have sent : issued k4 width q p f.history := by
    rcases actual_cursor run (.put q p) with ⟨_,all⟩|⟨i,_,_,active⟩
    · change actual (sender k4 q p) f.history = _ at all
      simp [issued,all,emits]
    rcases active with ready|⟨e,_,waiting⟩
    · rw [done.1] at ready; cases ready
    · rw [done.1] at waiting; cases waiting
  by_contra no
  obtain ⟨o,mem,_,tr⟩ := pending_of_issued run q p sent no
  have impossible := done.2 o mem
  rw [tr] at impossible
  cases impossible

end Reuse

/-- Reusing a remote packet's destination in this grid gives a write/write
race at own-rank reach. Both deliveries have to occur in the actual run.
Their order need not be prescribed. -/
theorem reuse_race
    (run : Run (launch n l rounds k4 width threads .ownRank w)
      ((launch n l rounds k4 width threads .ownRank w).initial m) cs f)
    {q t : Fin rounds} {p : Pair n l} (remote : issuer k4 p ≠ dst p)
    (ne : q ≠ t) (same : dataBank q = dataBank t) (u : Fin width)
    (one : published k4 width q p f.history) (two : published k4 width t p f.history) :
    DataRace (launch n l rounds k4 width threads .ownRank w) f.history := by
  obtain ⟨a,ma⟩ := one
  obtain ⟨b,mb⟩ := two
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp ma
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp mb
  rcases lt_trichotomy i j with lt|rfl|gt
  · exact Reuse.conflict run remote same u lt hi hj
  · rw [hi] at hj
    exact (ne (senderCtaId_inj (Agent.cta.inj (Occurrence.delivered.inj
      (Option.some.inj hj)).1)).1).elim
  · exact Reuse.conflict run remote same.symm u gt hj hi

/-- At least three calls require one remote packet's same physical slot
twice. A complete grid run would issue and deliver both. Thus no complete
*race-free* run exists at own-rank reach. This does not assert existence
or absence of a complete run when race freedom is dropped. -/
theorem reuse_not_completes (three : 3 ≤ rounds) (positive : 0 < width)
    (p : Pair n l) (remote : issuer k4 p ≠ dst p) :
    ¬ Completes (launch n l rounds k4 width threads .ownRank w) m := by
  rintro ⟨_,_,run,done,safe⟩
  let q : Fin rounds := ⟨0,by omega⟩
  let t : Fin rounds := ⟨2,by omega⟩
  exact safe (reuse_race run remote (q:=q) (t:=t) (by simp [q,t]) (by norm_num [dataBank,q,t]) ⟨0,positive⟩
    (Reuse.complete_published run done q p) (Reuse.complete_published run done t p))

#axiomsClean reuse_race
#print_trust_assumptions reuse_race
#axiomsClean reuse_not_completes
#print_trust_assumptions reuse_not_completes

end VeriTile.Bench.T03.RoundOrder.Grid
