import bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery

/-! #1472. At completion the D1 barrier proxy has exhausted its plan.
Record the actual emissions as well as their event projection, so that a
client can refer to a specific wait in the same completed history. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open private AtPlan AtPlan.mk AtPlan.advance AtPlan.pre AtPlan.ready AtPlan.waiting
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission

private structure Exhausts (a : Agent) (es : List Event) (s : Config PC) : Prop where
  plan : AtPlan a es s
  finish : s.pc a = none → agentEvents a s.history = es
  queued : ∀ h t k, s.pc a = some (.waiting h t k) → h.data = .noValue
  issued : ∀ e ∈ agentEvents a s.history, Occurrence.issued a ⟨a, e, .noValue⟩ ∈ s.history

private theorem Exhausts.advance {p : Params} {sms : Nat} {w : CellWrites}
    {a : Agent} {es : List Event} {s u : Config PC} {c : Choice}
    (prog : (launch p sms w).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es)
    (inv : Exhausts a es s) (st : step (launch p sms w) s c u) : Exhausts a es u := by
  have nextPlan := AtPlan.advance prog noPut inv.plan st
  cases st with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have ev : agentEvents a (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) =
        agentEvents a s.history := by simp [agentEvents]
    refine ⟨nextPlan, ?_, ?_, ?_⟩
    · intro done
      dsimp only at done ⊢
      rw [ev]
      by_cases eq : a = b
      · rw [← eq] at atPC
        rw [← eq, Function.update_self, prog, AtPlan.ready inv.plan _ atPC] at done
        simp only [proxyProgram] at done
        split at done
        · cases done
        · rename_i h
          have le := List.getElem?_eq_none_iff.mp h
          obtain ⟨rest, he⟩ := AtPlan.pre inv.plan
          rw [← he, List.length_append] at le
          have nil : rest = [] := List.length_eq_zero_iff.mp (by omega)
          rw [← he, nil, List.append_nil]
      · rw [Function.update_of_ne eq] at done
        exact inv.finish done
    · intro h t k hw
      dsimp only at hw
      by_cases eq : a = b
      · rw [← eq] at atPC
        rw [← eq, Function.update_self, prog, AtPlan.ready inv.plan _ atPC] at hw
        simp only [proxyProgram] at hw
        split at hw <;> cases hw
        rfl
      · rw [Function.update_of_ne eq] at hw
        exact inv.queued _ _ _ hw
    · intro e he
      dsimp only at he
      rw [ev] at he
      exact List.mem_append_left _ (inv.issued e he)
  | @fire b h t k final values atPC _ events =>
    obtain ⟨own, rfl, _⟩ := AtPlan.waiting inv.plan _ _ _ _ atPC
    cases events with
    | cons _ _ _ _ rest =>
      cases rest
      have ev : agentEvents a (s.history ++ [.issued b h]) =
          agentEvents a s.history ++ (if b = a then [h.event] else []) := by
        by_cases he : b = a <;> simp [agentEvents, he]
      refine ⟨nextPlan, ?_, ?_, ?_⟩
      · intro done
        dsimp only at done ⊢
        by_cases eq : a = b
        · rw [eq, Function.update_self] at done
          cases done
        · rw [Function.update_of_ne eq] at done
          rw [ev, if_neg (Ne.symm eq), List.append_nil]
          exact inv.finish done
      · intro x xs cont hw
        dsimp only at hw
        by_cases eq : a = b
        · rw [eq, Function.update_self] at hw
          cases hw
        · rw [Function.update_of_ne eq] at hw
          exact inv.queued _ _ _ hw
      · intro e he
        dsimp only at he
        rw [ev] at he
        rcases List.mem_append.mp he with old | last
        · exact List.mem_append_left _ (inv.issued e old)
        · split at last
          · rename_i eq
            rw [eq] at atPC own ⊢
            obtain rfl := List.mem_singleton.mp last
            have data := inv.queued _ _ _ atPC
            apply List.mem_append_right
            rw [List.mem_singleton]
            rw [← data, show (⟨a, h.event, h.data⟩ : Emission) = h from by
              rw [← own]]
          · contradiction
  | @deliver _ _ o _ _ _ _ _ _ _ _ _ =>
    have ev : agentEvents a (s.history ++ [.delivered o.owner o.transfer o.start]) =
        agentEvents a s.history := by simp [agentEvents]
    refine ⟨nextPlan, ?_, inv.queued, ?_⟩
    · dsimp only
      rw [ev]
      exact inv.finish
    · intro e he
      dsimp only at he
      rw [ev] at he
      exact List.mem_append_left _ (inv.issued e he)

/-- On a complete run every planned event is actually issued by this
proxy, with no payload. In particular each planned wait has fired. -/
theorem proxy_complete {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
    {cs : Schedule} {f : Config PC}
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (done : Complete f) (a : Agent) (es : List Event)
    (start : (launch p sms w).start a = some (.proxy 0))
    (prog : (launch p sms w).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es) :
    ∀ e ∈ es, ∃ j : Nat, f.history[j]? = some (.issued a ⟨a, e, .noValue⟩) := by
  have go : ∀ {s u ds}, Run (launch p sms w) s ds u →
      Exhausts a es s → Exhausts a es u := by
    intro s u ds r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.advance prog noPut first)
  have plan : AtPlan a es ((launch p sms w).initial init) :=
    AtPlan.mk (by simp [Launch.initial]) (by simp [Launch.initial])
      (by simp [Launch.initial, agentEvents]) (by simp [Launch.initial, start, agentEvents])
      (by intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb])
  have inv := go run ⟨plan, by simp [Launch.initial, start], by simp [Launch.initial, start],
    by simp [Launch.initial, agentEvents]⟩
  intro e he
  rw [← inv.finish (done.1 a)] at he
  obtain ⟨j, hj, atJ⟩ := List.mem_iff_getElem.mp (inv.issued e he)
  exact ⟨j, List.getElem?_eq_some_iff.mpr ⟨hj, atJ⟩⟩

#axiomsClean proxy_complete
/--
info: Trust assumptions used by proxy_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_complete

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
