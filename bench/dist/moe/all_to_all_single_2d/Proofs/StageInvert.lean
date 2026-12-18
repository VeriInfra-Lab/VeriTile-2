import bench.dist.moe.all_to_all_single_2d.Proofs.StageReplay

/-! D1 #1472. Invert the relocation of outstanding tickets, including
the launch's fence and arrival checks. A staging prefix does not add
a hidden alternative for firing a group of emissions. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {h : History} {p : Params} {l : Launch PC} {m : Machine}

theorem pending_back {x : Emission} (ok : ¬ PendingFence (extend h m) x) :
    ¬ PendingFence m x := by
  apply mt _ ok
  rintro (⟨o,ho,i,mode,b,q,r,nbi,cover,lt,seen,rest⟩ | ⟨event,o,ho,owner,signal⟩)
  · exact .inl ⟨shiftTicket h.length o,List.mem_map_of_mem ho,h.length+i,mode,b,q,r,nbi,cover,
      Nat.add_lt_add_left lt _,(indexed h m i).trans seen,rest⟩
  · exact .inr ⟨event,shiftTicket h.length o,List.mem_map_of_mem ho,owner,signal⟩

theorem fence_back {a b : Outstanding}
    (ok : ¬ FencedBefore (extend h m) (shiftTicket h.length a) (shiftTicket h.length b)) :
    ¬ FencedBefore m a b := by
  apply mt _ ok
  rintro ⟨x,y,⟨caller,i,mode,c,d,lo,hi,seen⟩,dst⟩
  exact ⟨x,y,⟨caller,h.length+i,mode,c,d,Nat.add_lt_add_left lo _,
    Nat.add_lt_add_left hi _,(indexed h m i).trans seen⟩,dst⟩

theorem fire_back {x mem pend v} (pre : Markers h)
    (one : Fire (prepend p l) (extend h m) x mem pend v) :
    ∃ ps, Fire l m x mem ps v ∧ pend = ps.map (shiftTicket h.length) := by
  cases one with
  | load => exact ⟨_,.load _ _ _,rfl⟩
  | store => exact ⟨_,.store _ _ _ _,rfl⟩
  | update => exact ⟨_,.update _ _ _ _,rfl⟩
  | fence => exact ⟨_,.fence _ _,rfl⟩
  | wait a c cmp n mode old read ok =>
    exact ⟨_,.wait a c cmp n mode old ((counted pre m l.initialCount c).symm.trans read) ok,rfl⟩
  | bump a b old read =>
    exact ⟨_,.bump a b old (fun add =>
      (counted pre m l.initialCount b.counter).symm.trans (read add)),rfl⟩
  | discardAdd a q n mode old read => exact ⟨_,.discardAdd a q n mode old read,rfl⟩
  | initiate a t sizes =>
    refine ⟨_,.initiate a t sizes,?_⟩
    simp [extend,shiftTicket]

theorem group_back {a xs f vs} (pre : Markers h)
    (run : FireGroup (prepend p l) a (extend h m) xs f vs) :
    ∃ g, FireGroup l a m xs g vs ∧ f = extend h g := by
  induction xs generalizing f vs m with
  | nil =>
    cases run
    exact ⟨_,.nil _,rfl⟩
  | cons x xs ih =>
    cases run with
    | @cons _ _ mem pending v _ _ vs access available ordered fire rest =>
      obtain ⟨ps,first,rfl⟩ := fire_back pre fire
      have next : FireGroup (prepend p l) a
          (extend h ⟨mem,m.history ++ [.issued a x],ps⟩) xs f vs := by
        simpa only [extend,List.map_append,List.map_singleton,shiftEvent,List.append_assoc] using rest
      obtain ⟨g,tail,rfl⟩ := ih next
      exact ⟨g,.cons access (fun k q r hit =>
        mt (flight pre m q).mpr (available k q r hit)) (pending_back ordered) first tail,rfl⟩

#axiomsClean pending_back
/--
info: Trust assumptions used by pending_back:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_back

#axiomsClean fence_back
/--
info: Trust assumptions used by fence_back:
  none
-/
#guard_msgs in
#print_trust_assumptions fence_back

#axiomsClean fire_back
/--
info: Trust assumptions used by fire_back:
  none
-/
#guard_msgs in
#print_trust_assumptions fire_back

#axiomsClean group_back
/--
info: Trust assumptions used by group_back:
  none
-/
#guard_msgs in
#print_trust_assumptions group_back

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
