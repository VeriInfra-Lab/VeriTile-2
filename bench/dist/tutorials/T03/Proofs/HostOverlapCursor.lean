import bench.dist.tutorials.T03.Proofs.HostOverlapLaunch

/-! Unsigned #1433. The program at each physical actor executes just
its script, including the actual K4 thread-zero emission. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

def CursorAt (xs : List Emission) (a : Agent) (s : Config Nat) : Prop :=
  (s.pc a = none ∧ actual a s.history = xs) ∨
  ∃ i, i ≤ xs.length ∧ actual a s.history = xs.take i ∧
    (s.pc a = some (.ready i) ∨ ∃ e, xs[i]? = some e ∧
      s.pc a = some (.waiting e [] (fun _ => i+1)))

private theorem idle_step {s t : Config Nat} {a xs} (h : CursorAt xs a s)
    (pc : t.pc a = s.pc a) (log : actual a t.history = actual a s.history) :
    CursorAt xs a t := by
  unfold CursorAt at *
  rw [pc,log]
  exact h

private theorem advance {s t : Config Nat} {a xs d} (h : CursorAt xs a s)
    (code : (script n l rounds k4 width threads a).getD [] = xs)
    (st : step (launch n l rounds k4 width threads reach w) s d t) :
    CursorAt xs a t := by
  cases st with
  | @segment b pc seg new atPC _ _ _ _ =>
    by_cases same : b = a
    · subst a
      rcases h with ⟨bad,_⟩|⟨i,le,log,at_|⟨_,_,bad⟩⟩
      · rw [bad] at atPC; cases atPC
      · rw [at_] at atPC
        cases atPC
        have script_get : (script n l rounds k4 width threads b).bind (·[pc]?) = xs[pc]? := by
          rw [← code]
          cases script n l rounds k4 width threads b <;> simp
        simp only [CursorAt,launch,script_get,Function.update_self]
        have hist (R W) : actual b (s.history ++ [.segment b R W]) = actual b s.history := by
          simp [actual]
        cases get : xs[pc]? with
        | none =>
          have lim := List.getElem?_eq_none_iff.mp get
          exact .inl ⟨rfl,(hist _ _).trans (log.trans (List.take_of_length_le lim))⟩
        | some e => exact .inr ⟨pc,le,(hist _ _).trans log,.inr ⟨e,get,rfl⟩⟩
      · rw [bad] at atPC; cases atPC
    · exact idle_step h (Function.update_of_ne (Ne.symm same) _ _) (by simp [actual])
  | @fire b x tail k v vs atPC _ fg =>
    have hist : v.history = s.history ++ ((x :: tail).map (.issued b)) := by
      have go {u v : Machine} {es vs}
          (h : FireGroup (launch n l rounds k4 width threads reach w) b u es v vs) :
          v.history = u.history ++ es.map (.issued b) := by
        induction h with
        | nil => simp
        | cons _ _ _ _ _ ih => simpa using ih
      exact go fg
    by_cases same : b = a
    · subst a
      rcases h with ⟨bad,_⟩|⟨i,le,log,bad|⟨e,get,at_⟩⟩
      · rw [bad] at atPC; cases atPC
      · rw [bad] at atPC; cases atPC
      rw [at_] at atPC
      cases atPC
      refine .inr ⟨i+1,(List.getElem?_eq_some_iff.mp get).1,?_,.inl (by simp)⟩
      change actual b v.history = _
      rw [hist,List.take_add_one,get,← log]
      simp [actual]
    · apply idle_step h (Function.update_of_ne (Ne.symm same) _ _)
      change actual a v.history = actual a s.history
      rw [hist]
      simp [actual,List.filterMap_map,same]
  | deliver => exact idle_step h rfl (by simp [actual])

theorem at_script (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f) (a : Agent) :
    CursorAt ((script n l rounds k4 width threads a).getD []) a f := by
  have go {s ds} (r : Run (launch n l rounds k4 width threads reach w) s ds f)
      (h : CursorAt ((script n l rounds k4 width threads a).getD []) a s) :
      CursorAt ((script n l rounds k4 width threads a).getD []) a f := by
    clear run
    induction r with
    | nil => exact h
    | cons st _ ih => exact ih (advance h rfl st)
  apply go run
  unfold CursorAt
  simp only [Launch.initial,launch]
  cases script n l rounds k4 width threads a with
  | none => exact .inl ⟨rfl,rfl⟩
  | some ys => exact .inr ⟨0,Nat.zero_le _,rfl,.inl rfl⟩

theorem actual_cursor (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (i : Role n l rounds threads) : CursorAt (emits k4 width i) (actor k4 i) f := by
  simpa only [script_actor,Option.getD_some] using at_script run (actor k4 i)

theorem actual_prefix (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (i : Role n l rounds threads) :
    actual (actor k4 i) f.history <+: emits k4 width i := by
  rcases actual_cursor run i with ⟨_,hist⟩ | ⟨_,_,hist,_⟩
  · rw [hist]
  · rw [hist]; exact List.take_prefix ..

theorem role_of_issued (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {a e} (hit : Occurrence.issued a e ∈ f.history) :
    ∃ i : Role n l rounds threads, actor k4 i = a ∧ e ∈ emits k4 width i := by
  have mem := actual_mem_iff.mpr hit
  by_cases live : ∃ i : Role n l rounds threads, actor k4 i = a
  · obtain ⟨i,rfl⟩ := live
    exact ⟨i,rfl,(actual_prefix run i).subset mem⟩
  · have empty : script n l rounds k4 width threads a = none := by simp [script,roleOf,live]
    have silent := at_script run a
    rw [empty] at silent
    rcases silent with ⟨_,hist⟩|⟨_,_,hist,_⟩ <;> simp [hist] at mem

#axiomsClean actual_cursor
#print_trust_assumptions actual_cursor
#axiomsClean actual_prefix
#print_trust_assumptions actual_prefix
#axiomsClean role_of_issued
#print_trust_assumptions role_of_issued

end
end VeriTile.Bench.T03.RoundOrder.Grid
