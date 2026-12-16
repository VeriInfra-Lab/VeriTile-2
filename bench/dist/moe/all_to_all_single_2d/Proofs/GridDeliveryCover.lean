import bench.dist.moe.all_to_all_single_2d.Proofs.GridSenderPrefix

/-! D1 (#1472). Match an issuer's complete strided plan to the multiset of
actual completions before a fired wait, including empty transfers. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent)
open private singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission

/-- Transfers in delivery order, retaining equal transfers with multiplicity. -/
def deliveries (a : Agent) (h : History) : List Transfer :=
  h.filterMap fun
    | .delivered b t _ => if b = a then some t else none
    | _ => none

/-- The transfers still in flight for one physical issuer. -/
def pendingFor (a : Agent) (os : List Outstanding) : List Transfer :=
  os.filterMap fun o => if o.owner = a then some o.transfer else none

private def started : Event → Option Transfer
  | .initiate t => some t
  | _ => none

private structure Balance (a : Agent) (s : Config PC) : Prop where
  eq : List.Perm (pendingFor a s.pending ++ deliveries a s.history)
    ((agentEvents a s.history).filterMap started)
  waiting : ∀ b h t k, s.pc b = some (.waiting h t k) → h.actor = b ∧ t = []

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem Balance.advance {a : Agent} {s u : Config PC} {c : Choice}
    (inv : Balance a s) (move : step (launch p sms w) s c u) : Balance a u := by
  have eq := inv.eq
  cases move with
  | @segment b pc seg mem atPC code _ _ _ =>
    constructor
    · simpa [deliveries, agentEvents] using eq
    · intro z h t k hw
      dsimp only at hw
      by_cases e : z = b
      · subst z
        rw [Function.update_self] at hw
        cases hn : ((launch p sms w).program b).next pc s.mem with
        | finish => simp [hn, Next.cursor] at hw
        | emitGroup x xs cont =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hw
          obtain ⟨rfl,rfl,rfl⟩ := hw
          exact singleton hn
      · rw [Function.update_of_ne e] at hw
        exact inv.waiting _ _ _ _ hw
  | @fire b h t k final values atPC _ events =>
    obtain ⟨actor, rfl⟩ := inv.waiting _ _ _ _ atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      constructor
      · cases fire with
        | initiate z d _ =>
          change z = b at actor
          subst z
          by_cases e : b = a
          · simpa [agentEvents, started, deliveries, pendingFor, e] using
              (eq.cons d).trans (List.perm_append_singleton d _).symm
          · simpa [agentEvents, started, deliveries, pendingFor, e] using eq
        | _ =>
          by_cases e : b = a <;> simpa [agentEvents, started, deliveries, e] using eq
      · intro z x xs cont hw
        dsimp only at hw
        by_cases e : z = b
        · rw [e, Function.update_self] at hw
          cases hw
        · rw [Function.update_of_ne e] at hw
          exact inv.waiting _ _ _ _ hw
  | @deliver pre post o _ _ pend _ _ _ _ _ _ =>
    refine ⟨?_, inv.waiting⟩
    rw [pend] at eq
    by_cases e : o.owner = a
    · simp only [pendingFor, deliveries, agentEvents, List.filterMap_append, List.filterMap_cons,
        if_pos e, List.filterMap_nil, List.append_nil, List.append_assoc, List.cons_append] at eq ⊢
      refine List.Perm.trans (List.Perm.append_left _ ?_) eq
      rw [← List.append_assoc]
      exact List.perm_append_singleton _ _
    · simpa [pendingFor, deliveries, agentEvents, e] using eq

private theorem balance (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (a : Agent) : Balance a f := by
  have go : ∀ {s u ds}, Run (launch p sms w) s ds u → Balance a s → Balance a u := by
    intro s u ds r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.advance first)
  exact go run ⟨List.Perm.refl [], by
    intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb]⟩

private theorem lengths (a : Agent) (h : History) :
    (deliveries a h).length = (tickets a h).length := by
  induction h with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | delivered b t i =>
      by_cases e : b = a <;> simp [deliveries, tickets, e] at ih ⊢ <;> exact ih
    | _ => exact ih

private theorem project (ts : List Transfer) :
    (ts.map Event.initiate).filterMap started = ts := by
  induction ts with
  | nil => rfl
  | cons t ts _ => simp [started]

/-- In any reachable prefix containing a fired physical-sender wait at
the full loop threshold, all planned transfers were delivered before it.
No delivery by that sender remains pending or occurs later in the prefix.
This preserves multiplicities, even when distinct destinations have
identical empty payloads. It does not establish wait progress. -/
theorem wait_covers_plan
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid : Fin p.W) {j : Nat} {b : Agent}
    (obs : f.history[j]? = some (.issued b ⟨b,
      .wait (.delivered (sendAgent s pid)) .ge (targets p.W sms pid).length
        (.shmem .acquire), .noValue⟩)) :
    let a := sendAgent s pid
    List.Perm (deliveries a (f.history.take j)) (planned p s sms pid) ∧
      pendingFor a f.pending = [] ∧ deliveries a (f.history.drop j) = [] := by
  let a := sendAgent s pid
  obtain ⟨suffix, he⟩ := sender_prefix run s pid
  have eq := (balance run a).eq
  have split : deliveries a f.history =
      deliveries a (f.history.take j) ++ deliveries a (f.history.drop j) := by
    unfold deliveries
    rw [← List.filterMap_append, List.take_append_drop]
  rw [split] at eq
  have plan := congrArg (List.filterMap started) he
  rw [List.filterMap_append, project] at plan
  have perm := eq.append_right (suffix.filterMap started)
  change (agentEvents a f.history).filterMap started ++ _ = _ at plan
  rw [plan] at perm
  have count : (planned p s sms pid).length ≤ (deliveries a (f.history.take j)).length := by
    rw [lengths, planned, List.length_map]
    exact wait_requires_deliveries run obs
  have h := perm.length_eq
  simp only [List.length_append] at h
  have hp : pendingFor a f.pending = [] := List.length_eq_zero_iff.mp (by omega)
  have hd : deliveries a (f.history.drop j) = [] := List.length_eq_zero_iff.mp (by omega)
  have hs : suffix.filterMap started = [] := List.length_eq_zero_iff.mp (by omega)
  exact ⟨by simpa [hp, hd, hs] using perm, hp, hd⟩

#axiomsClean wait_covers_plan
/--
info: Trust assumptions used by wait_covers_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions wait_covers_plan

/-- Every target descriptor occurs before the wait. For equal descriptors
this occurrence alone does not identify a unique destination. The stronger
multiset conclusion is in `wait_covers_plan`. -/
theorem route_before_wait
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid d : Fin p.W) (target : d ∈ targets p.W sms pid) {j : Nat} {b : Agent}
    (obs : f.history[j]? = some (.issued b ⟨b,
      .wait (.delivered (sendAgent s pid)) .ge (targets p.W sms pid).length
        (.shmem .acquire), .noValue⟩)) :
    ∃ i start, i < j ∧ f.history[i]? =
      some (.delivered (sendAgent s pid) (transfer p s pid d) start) := by
  have hit := (wait_covers_plan run s pid obs).1.mem_iff.mpr
    (List.mem_map_of_mem (f := transfer p s pid) target)
  obtain ⟨o, mem, get⟩ := List.mem_filterMap.mp hit
  obtain ⟨i, lt, eq⟩ := List.getElem_of_mem mem
  have bound : i < j := lt_of_lt_of_le lt (List.length_take_le _ _)
  have pos : f.history[i]? = some o := by
    rw [← List.getElem?_take_of_lt bound, List.getElem?_eq_getElem lt, eq]
  cases o with
  | delivered a t start =>
    simp only at get
    split at get
    · rename_i he
      cases Option.some.inj get
      exact ⟨i, start, bound, by rw [← he] at *; exact pos⟩
    · contradiction
  | _ => contradiction

#axiomsClean route_before_wait
/--
info: Trust assumptions used by route_before_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions route_before_wait

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
