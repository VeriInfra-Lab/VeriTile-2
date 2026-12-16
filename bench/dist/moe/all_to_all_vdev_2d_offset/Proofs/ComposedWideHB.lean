import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWide

/-! Widening the D2 scan footprint preserves happens-before edges. In
particular the extra writes cannot break a live release sequence or
add-only prefix, because their words have no accesses in the old history.
Every new conflict is local to one CTA's program order. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton

variable {h : History} {l : Launch Nat} {q : Addr} {i j : Nat}

private theorem map_at {x : Occurrence} (pos : h[i]? = some x) :
    (h.map widen)[i]? = some (widen x) := by
  rw [List.getElem?_map, pos]; rfl

private theorem orig_at {x : Occurrence} (pos : (h.map widen)[i]? = some x) :
    ∃ y, h[i]? = some y ∧ widen y = x := by
  rw [List.getElem?_map] at pos
  exact Option.map_eq_some_iff.mp pos

private theorem event_at :
    ((h.map widen)[i]? >>= Occurrence.event?) = (h[i]? >>= Occurrence.event?) := by
  rw [List.getElem?_map]
  cases h[i]? <;> simp

private theorem prog_at :
    ((h.map widen)[i]? >>= Occurrence.program?) = (h[i]? >>= Occurrence.program?) := by
  rw [List.getElem?_map]
  cases h[i]? <;> simp

private theorem event_free (free : ScratchFree h) {e : Agent × Event}
    (pos : (h[i]? >>= Occurrence.event?) = some e) {k m} (acc : (k,q,m) ∈ e.2.accesses) :
    q.region ≠ "partial_sum" := by
  obtain ⟨x,hx,he⟩ := Option.bind_eq_some_iff.mp pos
  apply free x (List.mem_of_getElem? hx) q k m
  cases x <;> simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at he
  · subst e; exact acc
  · subst e; exact acc

private theorem release_access {e : Event} {m : Mode} (rel : e.releaseOf? = some (.word q,m)) :
    ∃ k, (k,q,m) ∈ e.accesses := by
  cases e <;> simp only [Event.releaseOf?, Event.accesses] at rel ⊢
  · split at rel
    · cases rel; exact ⟨_,List.mem_singleton_self _⟩
    · contradiction
  · contradiction
  · rename_i b
    obtain ⟨ec,em⟩ := Prod.mk.inj (Option.some.inj rel)
    exact ⟨b.op.kind,by simp [Bump.accesses,ec,em]⟩
  · contradiction
  · contradiction
  · rename_i t
    obtain ⟨b,hb,he⟩ := Option.map_eq_some_iff.mp rel
    have ec := congrArg Prod.fst he
    have em := congrArg Prod.snd he
    exact ⟨b.op.kind, List.mem_append_right _ (by simp [hb,Bump.accesses,
      show b.counter = .word q from ec, show b.mode = m from em])⟩

private theorem access_cases {x : Occurrence} {k m} (acc : (widen x).access q k m) :
    x.access q k m ∨ ∃ a, x.program? = some a ∧ q ∈ reserve a := by
  cases x with
  | segment a rs ws =>
    cases k <;> cases m <;> simp [widen, Occurrence.access, Occurrence.program?] at acc ⊢ <;>
      exact acc
  | issued | delivered => exact .inl acc

private theorem wide_round (edge : RoundEdge l h q i j) :
    RoundEdge (wide l) (h.map widen) q i j := by
  obtain ⟨c,a,b,m,n,ms,r,hc,hr,nd,ma,mb,zero,pos,lt,src,dst,all,arr,pair⟩ := edge
  refine ⟨c,a,b,m,n,ms,r,hc,hr,nd,ma,mb,zero,pos,lt,event_at.trans src,event_at.trans dst,
    ?_,?_,pair⟩
  · rw [← List.map_take]
    intro x hx
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hx
    rw [widen_event]
    exact all y hy
  · simpa only [← List.map_take,widen_trace] using arr

private theorem wide_rf (free : ScratchFree h) {e : Agent × Event} {c m}
    (pos : (h[i]? >>= Occurrence.event?) = some e)
    (rel : e.2.releaseOf? = some (c,m)) (rf : ReadsFrom h i j c) :
    ReadsFrom (h.map widen) i j c := by
  refine ⟨rf.1, ?_, rf.2.2⟩
  intro k x lt gt hx
  obtain ⟨y,hy,rfl⟩ := orig_at hx
  have current := rf.2.1 k y lt gt hy
  cases c with
  | word p =>
    obtain ⟨_,acc⟩ := release_access rel
    have excluded := event_free free pos acc
    intro op mode w
    rcases access_cases w with old | ⟨_,_,fresh⟩
    · exact current op mode old
    · exact (excluded fresh.1).elim
  | phase | rendezvous | delivered =>
    simpa only [Occurrence.extendsRelease, widen_event] using current

private theorem wide_count (free : ScratchFree h) (edge : CountingEdge l h q i j) :
    CountingEdge (wide l) (h.map widen) q i j := by
  obtain ⟨a,e,b,c,v,m,cmp,n,m',lt,src,bump,dst,rel,bar,only,pair⟩ := edge
  refine ⟨a,e,b,c,v,m,cmp,n,m',lt,event_at.trans src,bump,event_at.trans dst,rel,bar,?_,pair⟩
  intro k x lo hi hx
  obtain ⟨y,hy,rfl⟩ := orig_at hx
  have cur := only k y lo hi hy
  cases y with
  | segment a rs ws =>
    intro p eq hw
    rcases hw with old | extra
    · exact cur p eq old
    · subst c
      exact event_free free dst (k := .load) (m := m') (q := p) (by simp [Event.accesses]) extra.1
  | issued | delivered => exact cur

private theorem wide_quiet (free : ScratchFree h) (edge : QuietCompletionEdge l h q i j) :
    QuietCompletionEdge (wide l) (h.map widen) q i j := by
  obtain ⟨a,t,s,k,r,b,o,e,dv,dst,completion,ct,lt,pq,pr,rank,ac,reach,pub⟩ := edge
  refine ⟨a,t,s,k,r,b,o,e,map_at dv,dst,completion,wide_count free ct,lt,
    prog_at.trans pq,prog_at.trans pr,rank,event_at.trans ac,reach,?_⟩
  rcases pub with ce | ⟨ev,c,m,hrel,rel,rf,sync⟩
  · exact .inl (wide_count free ce)
  · exact .inr ⟨ev,c,m,event_at.trans hrel,rel,wide_rf free hrel rel rf,sync⟩

private theorem wide_direct (free : ScratchFree h) (edge : DirectHB l h q i j) :
    DirectHB (wide l) (h.map widen) q i j := by
  obtain ⟨x,y,hx,hy,lt,kind⟩ := edge
  refine ⟨_,_,map_at hx,map_at hy,lt,?_⟩
  simp only [widen_prog,widen_event]
  rcases kind with po | round | ⟨a,t,src,rfl⟩ | ⟨a,b,c,m,src,dst,rel,rf,sync⟩ | ce |
      ⟨a,t,s,r,n,o,dv,lt',arr,round⟩ | quiet
  · exact .inl po
  · exact .inr (.inl (wide_round round))
  · exact .inr (.inr (.inl ⟨a,t,src,rfl⟩))
  · have head : (h[i]? >>= Occurrence.event?) = some a := by rw [hx]; exact src
    exact .inr (.inr (.inr (.inl ⟨a,b,c,m,src,dst,rel,wide_rf free head rel rf,sync⟩)))
  · exact .inr (.inr (.inr (.inr (.inl (wide_count free ce)))))
  · exact .inr (.inr (.inr (.inr (.inr (.inl
      ⟨a,t,s,r,n,o,map_at dv,lt',event_at.trans arr,wide_round round⟩)))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (wide_quiet free quiet))))))

/-- On scratch-free histories even word-indexed release and counting
edges survive the conservative expansion of CTA footprints. -/
theorem wide_hb (free : ScratchFree h) (old : HB l h q i j) :
    HB (wide l) (h.map widen) q i j := by
  induction old with
  | single d => exact .single (wide_direct free d)
  | tail _ d ih => exact .tail ih (wide_direct free d)

/-- Every extra access to a given partial sum belongs to CTA 0 on the
cell's rank, so two such accesses have a program-order edge. -/
theorem wide_drf (free : ScratchFree h) (old : ¬ DataRace l h) :
    ¬ DataRace (wide l) (h.map widen) := by
  rintro ⟨i,j,x,y,p,k,k',m,m',lt,hx,hy,ax,ay,writes,nonatomic,unordered⟩
  obtain ⟨u,hu,rfl⟩ := orig_at hx
  obtain ⟨v,hv,rfl⟩ := orig_at hy
  rcases access_cases ax with au | ⟨a,pa,reg,ra,rfl,sa⟩ <;>
    rcases access_cases ay with av | ⟨b,pb,reg',rb,rfl,sb⟩
  · rw [widen_owner,widen_owner] at nonatomic
    exact old ⟨i,j,u,v,p,k,k',m,m',lt,hu,hv,au,av,writes,nonatomic,fun edge =>
      unordered (wide_hb free edge)⟩
  · exact free u (List.mem_of_getElem? hu) p k m au reg'
  · exact free v (List.mem_of_getElem? hv) p k' m' av reg
  · have eq : ra = rb := by cases sa.symm.trans sb; rfl
    subst rb
    exact unordered (.single ⟨_,_,hx,hy,lt,.inl
      ⟨_,(widen_prog u).trans pa,(widen_prog v).trans pb⟩⟩)

#axiomsClean wide_hb
#axiomsClean wide_drf

end VeriTile.Bench.AllToAllVdev2DOffset.Composed
