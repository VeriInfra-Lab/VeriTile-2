import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFault

/-! D1 #1472. Locate each live receiver segment in the concrete history.
The rank's proxy releases before the worker acquires. The acquire
precedes the reads, and the segment retires the worker. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
open private hist_getElem?_append_cases from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

/-- A nonempty footprint distinguishes the copy from the idle
segment. Return the state just before the copy and final retirement. -/
private theorem worker_cut
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (d s : Fin p.W) (i : Nat) (live : (reads p d s).Nonempty ∨ (writes p d s).Nonempty)
    (seen : f.history[i]? = some (.segment (worker d s) (reads p d s) (writes p d s))) :
    let l := plug p rows cols (Grid.launch p sms w)
    f.pc (worker d s) = none ∧ ∃ ys z tail, Run l (l.initial init) ys z ∧
      z.pc (worker d s) = some (.ready .copyAll) ∧ i = z.history.length ∧
      f.history = z.history ++ tail := by
  intro l
  let copy := Occurrence.segment (worker d s) (reads p d s) (writes p d s)
  have noSegment {a m n es vs} (group : FireGroup l a m es n vs) :
      n.history[i]? = some copy → m.history[i]? = some copy := by
    induction group with
    | nil => exact id
    | cons _ _ _ _ _ ih =>
      intro hit
      rcases hist_getElem?_append_cases (ih hit) with ⟨_,old⟩ | ⟨_,bad⟩
      · exact old
      · contradiction
  have go {x y xs} (path : Run l x xs y) :
      ∀ {pre}, Run l (l.initial init) pre x → x.history.length ≤ i →
        y.history[i]? = some copy →
        y.pc (worker d s) = none ∧ ∃ ys z tail, Run l (l.initial init) ys z ∧
          z.pc (worker d s) = some (.ready .copyAll) ∧ i = z.history.length ∧
          y.history = z.history ++ tail := by
    induction path with
    | nil =>
      intro _ _ le hit
      exact (Nat.not_lt.mpr le (List.getElem?_eq_some_iff.mp hit).1).elim
    | @cons x u y c xs st rest ih =>
      intro pre prior le hit
      by_cases later : u.history.length ≤ i
      · exact ih (chain prior (.cons st (.nil _))) later hit
      obtain ⟨tail,hist⟩ := rest.history_ext
      rw [hist,List.getElem?_append_left (Nat.lt_of_not_ge later)] at hit
      have absent : x.history[i]? ≠ some copy := by simp [List.getElem?_eq_none le]
      obtain ⟨more,ext⟩ := (Run.cons st rest).history_ext
      cases st with
      | @segment a q seg m pc code =>
        rcases hist_getElem?_append_cases hit with ⟨_,old⟩ | ⟨idx,last⟩
        · exact (absent old).elim
        obtain ⟨eq,rs,ws⟩ := Occurrence.segment.inj last
        rw [← eq] at pc code
        rw [code,program_worker] at rs ws
        have data : q = .copyAll := by
          rcases live with hr | hw
          · cases q <;> first | rfl | exact (hr.ne_empty rs).elim
          · cases q <;> first | rfl | exact (hw.ne_empty ws).elim
        subst q
        refine ⟨stays_finished rest ?_,pre,x,more,prior,pc,idx,ext⟩
        dsimp only
        rw [← eq,Function.update_self,program_worker]
        rfl
      | fire _ _ group => exact (absent (noSegment group hit)).elim
      | deliver =>
        rcases hist_getElem?_append_cases hit with ⟨_,old⟩ | ⟨_,bad⟩
        · exact (absent old).elim
        · contradiction
  exact go run (.nil _) (Nat.zero_le _) seen

/-- A release in the projected proxy plan was actually issued in the
worker history. No index from the shorter history is reused. -/
private theorem release_seen (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (d : Fin p.W) {n : Nat}
    (val : (f.mem.cell (midMarker d)).readAs .nat = some n) (pos : 1 ≤ n) :
    Occurrence.issued (midProxyOf d) ⟨midProxyOf d,(midBook d).release,.noValue⟩ ∈ f.history := by
  obtain ⟨_,g,reach,rel⟩ := project safe run
  have hit := marker safe run fresh d val pos
  rw [rel.log.events (by simp [control,roleOf_mid])] at hit
  obtain ⟨start,prog,noPut⟩ := Grid.observer_plan p sms w Bool.false d
  have move {h k} (m : Match p.W h k) {a e} :
      Occurrence.issued a e ∈ k → Occurrence.issued a e ∈ h := by
    induction m with
    | nil => exact id
    | keep m x ih =>
      intro mem
      exact List.mem_append.mpr ((List.mem_append.mp mem).imp_left ih)
    | deliver m a t i j ih => simpa using ih
    | work m r b rs ws ih => simpa using ih
    | wait m r b ih => exact fun mem => List.mem_append_left _ (ih mem)
  exact move rel.log ((Grid.proxy_state reach start prog noPut).issued _ hit)

/-- The release and fired acquire precede the actual nonempty copy,
even if another worker or a proxy has advanced since the acquire. -/
theorem worker_causal (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (d s : Fin p.W) (i : Nat)
    (live : (reads p d s).Nonempty)
    (seen : f.history[i]? = some (.segment (worker d s) (reads p d s) (writes p d s))) :
    ∃ rel acq : Nat, rel < acq ∧ acq < i ∧
      f.history[rel]? = some (.issued (midProxyOf d) ⟨midProxyOf d,(midBook d).release,.noValue⟩) ∧
      f.history[acq]? = some (.issued (worker d s) ⟨worker d s,(midBook d).acquire,.noValue⟩) := by
  obtain ⟨_,_,z,tail,path,ready,idx,hist⟩ := worker_cut run d s i (.inl live) seen
  let l := plug p rows cols (Grid.launch p sms w)
  let ok := fun (u : Config PC) => u.pc (worker d s) = some (.ready .copyAll) →
    ∃ r a : Nat, r < a ∧ a < u.history.length ∧
      f.history[r]? = some (.issued (midProxyOf d) ⟨midProxyOf d,(midBook d).release,.noValue⟩) ∧
      f.history[a]? = some (.issued (worker d s) ⟨worker d s,(midBook d).acquire,.noValue⟩)
  have go {x y xs} (steps : Run l x xs y) :
      ∀ {pre post}, Run l (l.initial init) pre x → f.history = y.history ++ post →
        ok x → ok y := by
    induction steps with
    | nil => exact fun _ _ h => h
    | @cons x u y c xs mv rest ih =>
      intro pre post prior final prev
      obtain ⟨suffix,more⟩ := rest.history_ext
      apply ih (chain prior (.cons mv (.nil _))) final
      rw [more,List.append_assoc] at final
      intro pc
      by_cases old : x.pc (worker d s) = some (.ready .copyAll)
      · obtain ⟨r,a,lt,bound,hr,ha⟩ := prev old
        obtain ⟨_,ext⟩ := mv.keeps.1
        exact ⟨r,a,lt,by rw [ext,List.length_append]; omega,hr,ha⟩
      cases mv with
      | @segment a q =>
        by_cases same : worker d s = a
        · dsimp only at pc
          rw [← same,Function.update_self,program_worker] at pc
          cases q <;> cases pc
        · exact (old (by simpa only [Function.update_of_ne same] using pc)).elim
      | @fire a h t k finalState vs wait _ group =>
        by_cases same : worker d s = a
        · subst a
          obtain ⟨q,m,emit⟩ := emitted prior wait
          rw [program_worker] at emit
          cases q <;> cases emit
          cases group with
          | cons _ _ _ fired remaining =>
            cases remaining
            cases fired with
            | wait _ _ _ _ _ n read enabled =>
              obtain ⟨r,hr⟩ := List.mem_iff_getElem?.mp
                (release_seen safe prior fresh d (n := n) read enabled)
              have lt := (List.getElem?_eq_some_iff.mp hr).1
              refine ⟨r,x.history.length,lt,by simp,?_,?_⟩
              · rw [final]
                dsimp only
                rw [List.append_assoc,List.getElem?_append_left lt]
                exact hr
              · rw [final]
                simp
        · exact (old (by simpa only [Function.update_of_ne same] using pc)).elim
      | deliver => exact (old pc).elim
  rw [idx]
  exact go path (.nil _) hist (by simp [ok,Launch.initial,start_worker]) ready

/-- The first nonempty write retires the worker, so the same segment
cannot occur at a strictly later index. -/
theorem worker_once
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (d s : Fin p.W) (i j : Nat) (lt : i < j) (live : (writes p d s).Nonempty)
    (first : f.history[i]? = some (.segment (worker d s) (reads p d s) (writes p d s)))
    (second : f.history[j]? = some (.segment (worker d s) (reads p d s) (writes p d s))) :
    False := by
  obtain ⟨_,_,z,_,path,pc,rfl,hist⟩ := worker_cut run d s j (.inr live) second
  rw [hist,List.getElem?_append_left lt] at first
  have dead := (worker_cut path d s i (.inr live) first).1
  rw [dead] at pc
  contradiction

#axiomsClean worker_cut
/--
info: Trust assumptions used by worker_cut:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_cut

#axiomsClean release_seen
/--
info: Trust assumptions used by release_seen:
  none
-/
#guard_msgs in
#print_trust_assumptions release_seen

#axiomsClean worker_causal
/--
info: Trust assumptions used by worker_causal:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_causal

#axiomsClean worker_once
/--
info: Trust assumptions used by worker_once:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_once

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
