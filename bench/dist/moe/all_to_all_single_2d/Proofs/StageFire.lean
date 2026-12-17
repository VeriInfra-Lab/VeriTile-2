import bench.dist.moe.all_to_all_single_2d.Proofs.StageShift

/-! D1 #1472. Prefixing staging preserves the checks for every member
of a firing group, even when the continuation consumes a returned value. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {h : History} {p : Params} {l : Launch PC} {m : Machine}

theorem no_pending {x : Emission} (ok : ¬ PendingFence m x) :
    ¬ PendingFence (extend h m) x := by
  apply mt _ ok
  rintro (⟨o,ho,i,mode,b,q,r,nbi,cover,lt,seen,rest⟩ | ⟨event,o,ho,owner,signal⟩)
  · obtain ⟨old,mem,rfl⟩ := List.mem_map.mp ho
    change h.length + old.start < i at lt
    have ei : i = h.length + (i - h.length) := by omega
    rw [ei,indexed] at seen
    exact .inl ⟨old,mem,i-h.length,mode,b,q,r,nbi,cover,by omega,seen,rest⟩
  · obtain ⟨old,mem,rfl⟩ := List.mem_map.mp ho
    exact .inr ⟨event,old,mem,owner,signal⟩

theorem no_fence {a b : Outstanding} (ok : ¬ FencedBefore m a b) :
    ¬ FencedBefore (extend h m) (shiftTicket h.length a) (shiftTicket h.length b) := by
  apply mt _ ok
  rintro ⟨x,y,⟨caller,i,mode,c,d,lo,hi,seen⟩,dst⟩
  change h.length + a.start < i at lo
  change i < h.length + b.start at hi
  have ei : i = h.length + (i - h.length) := by omega
  rw [ei,indexed] at seen
  exact ⟨x,y,⟨caller,i-h.length,mode,c,d,by omega,by omega,seen⟩,dst⟩

theorem fire_shift {x mem pend v} (pre : Markers h) (one : Fire l m x mem pend v) :
    Fire (prepend p l) (extend h m) x mem (pend.map (shiftTicket h.length)) v := by
  cases one with
  | load => exact .load _ _ _
  | store => exact .store _ _ _ _
  | update => exact .update _ _ _ _
  | fence => exact .fence _ _
  | wait a c cmp n mode old read ok =>
    exact .wait a c cmp n mode old ((counted pre m l.initialCount c).trans read) ok
  | bump a b old read =>
    exact .bump a b old fun add => (counted pre m l.initialCount b.counter).trans (read add)
  | discardAdd a q n mode old read => exact .discardAdd a q n mode old read
  | initiate a t sizes =>
    have len : (extend h m).history.length = h.length + m.history.length := by simp [extend]
    have fire := Fire.initiate (l := prepend p l) (s := extend h m) a t sizes
    rw [len] at fire
    exact fire

theorem group_shift {a xs f vs} (pre : Markers h) (run : FireGroup l a m xs f vs) :
    FireGroup (prepend p l) a (extend h m) xs (extend h f) vs := by
  induction run with
  | nil => exact .nil _
  | @cons m x mem pending v xs final vs ac free ord fire _ ih =>
    refine .cons ac (fun k q mode mem => mt (flight pre m q).mp (free k q mode mem))
      (no_pending ord) (fire_shift pre fire) ?_
    simpa only [extend,List.map_append,List.map_singleton,shiftEvent,List.append_assoc] using ih

#axiomsClean no_pending
/--
info: Trust assumptions used by no_pending:
  none
-/
#guard_msgs in
#print_trust_assumptions no_pending

#axiomsClean no_fence
/--
info: Trust assumptions used by no_fence:
  none
-/
#guard_msgs in
#print_trust_assumptions no_fence

#axiomsClean fire_shift
/--
info: Trust assumptions used by fire_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions fire_shift

#axiomsClean group_shift
/--
info: Trust assumptions used by group_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions group_shift

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
