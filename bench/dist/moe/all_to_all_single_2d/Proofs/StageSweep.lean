import bench.dist.moe.all_to_all_single_2d.Proofs.StagePC
import bench.dist.moe.all_to_all_single_2d.Proofs.StageCells
import bench.dist.moe.all_to_all_single_2d.Proofs.StageFanout

/-! #1472. A schedule of the grid with staging in its actual S4 history.
Ranks may be enumerated in any order, but a rank completes the staging
and local sender waits before the next rank is scheduled here. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites}

theorem rank_sweep (w : CellWrites) (rs : List (Fin p.W)) (nd : rs.Nodup)
    {f : Config PC} (clear : ∀ q, ¬ InFlight f.trace q)
    (init : ∀ r ∈ rs, Prepared p sms f r) :
    ∃ g, Run (prepend p (Grid.launch p sms w)) f (rs.flatMap (rankChoices sms)) g ∧
      g.history = f.history ++ rs.flatMap (rankHistory p sms) ∧
      g.mem = stagedMem p w rs f.mem ∧ g.pending = f.pending ∧
      (∀ q, ¬ InFlight g.trace q) ∧
      (∀ r ∈ rs, ∀ a, Participates sms r a →
        g.pc a = ((Grid.launch p sms w).start a).map Cursor.ready) ∧
      ∀ a, (∀ r ∈ rs, ¬ Participates sms r a) → g.pc a = f.pc a := by
  induction rs generalizing f with
  | nil =>
    exact ⟨f,.nil _,by simp,rfl,rfl,clear,by simp,fun _ _ => rfl⟩
  | cons r rs ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
    obtain ⟨copy,send,fresh⟩ := init r List.mem_cons_self
    obtain ⟨mid,left,hist,_,mem,pend,free,cc,ss,others⟩ :=
      stage_fanout (w := w) r copy send clear fresh
    have unchanged : ∀ a, ¬ Participates sms r a → mid.pc a = f.pc a :=
      fun a h => others a (fun e => h (.inl e))
        (fun i act e => h (.inr ⟨i,act,e⟩))
    have live : ∀ t ∈ rs, Prepared p sms mid t := by
      intro t ht
      have ne : t ≠ r := fun e => absent (e ▸ ht)
      have same : ∀ a, Participates sms t a → mid.pc a = f.pc a :=
        fun a ha => unchanged a (fun other => ne (rank_unique ha other))
      obtain ⟨c,s,z⟩ := init t (List.mem_cons_of_mem _ ht)
      refine ⟨(same _ (.inl rfl)).trans c, fun i hi => (same _ (.inr ⟨i,hi,rfl⟩)).trans (s i hi),?_⟩
      have h := staged_marker p w [r] f.mem t
      rw [if_neg (by simpa using ne)] at h
      rw [mem]
      change ((stagedMem p w [r] f.mem).cell (book t).word).readAs .nat = _
      rw [h,z]
    obtain ⟨g,right,hist',mem',pending,clear',passed,rest⟩ := ih tail free live
    refine ⟨g,?_,?_,?_,pending.trans pend,clear',?_,?_⟩
    · rw [List.flatMap_cons]
      exact run_then left right
    · rw [hist',hist,List.flatMap_cons,List.append_assoc]
    · rw [mem',mem]
      rfl
    · intro t ht a member
      rcases List.mem_cons.mp ht with e | e
      · subst t
        rw [rest a (fun j hj h => absent (rank_unique h member ▸ hj))]
        rcases member with rfl | ⟨i,hi,rfl⟩
        · exact cc
        · exact ss i hi
      · exact passed t e a member
    · intro a outside
      exact (rest a (fun t ht => outside t (List.mem_cons_of_mem _ ht))).trans
        (unchanged a (outside r List.mem_cons_self))

/-- Every sender and copy agent is at its original grid entry. Markers
remain visible. The history and the program still belong to the extended
launch, so this is not an invocation of the grid judgment. -/
theorem grid_entry (p : Params) (sms : Nat) (w : CellWrites)
    (pos : 0 < sms) (m : DistState)
    (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let base := Grid.launch p sms w
    let l := prepend p base
    ∃ g, Run l (l.initial m) (rs.flatMap (rankChoices sms)) g ∧
      g.history = rs.flatMap (rankHistory p sms) ∧ g.pending = [] ∧
      (∀ q, ¬ InFlight g.trace q) ∧ g.pc = (base.initial m).pc ∧
      (∀ r : Fin p.W, g.mem.cell (book r).word = .of .nat 1) ∧
      (∀ r : Fin p.W, ∀ off < p.totalSend r * p.H,
        g.mem.cell (sendAddr r off) = m.cell (regAddr r "input_tensor" off)) ∧
      ∀ q, (∀ r : Fin p.W, q ≠ (book r).word) →
        g.mem.cell q = (Staging.stage p rs m).cell q := by
  intro base l
  have free : ∀ q, ¬ InFlight (l.initial m).trace q := by
    rintro _ ⟨_,h,_⟩
    exact Nat.lt_irrefl 0 h
  obtain ⟨g,run,hist,mem,pend,clear,entry,frame⟩ :=
    rank_sweep w rs nd free (fun r _ => prepared_initial m r (fresh r))
  refine ⟨g,run,hist,pend,clear,?_,?_,?_,?_⟩
  · funext a
    by_cases ha : ∃ r : Fin p.W, Participates sms r a
    · obtain ⟨r,hr⟩ := ha
      exact entry r (all r) a hr
    · rw [frame a (fun r _ h => ha ⟨r,h⟩)]
      exact congrArg (Option.map Cursor.ready) (untouched pos p w a (fun r h => ha ⟨r,h⟩))
  · intro r
    rw [mem,staged_marker,if_pos (all r)]
  · intro r off bound
    rw [mem]
    exact staged_input p w rs m r (all r) bound
  · intro q outside
    rw [mem]
    exact staged_cells p w rs m q (fun r _ => outside r)

#axiomsClean rank_sweep
/--
info: Trust assumptions used by rank_sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions rank_sweep

#axiomsClean grid_entry
/--
info: Trust assumptions used by grid_entry:
  none
-/
#guard_msgs in
#print_trust_assumptions grid_entry

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
