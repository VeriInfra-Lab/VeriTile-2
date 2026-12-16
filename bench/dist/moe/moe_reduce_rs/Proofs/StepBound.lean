import VeriTile.Dist.FiniteRuns
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerMeasure
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerComplete

/-! #1786. Every prefix of either two-rank D4 consumer launch has
a fixed choice budget. These bounds do not need a fairness assumption. -/

namespace VeriTile.Bench.MoeReduceRS
open VeriTile.Dist

namespace A2AConsumerMeasure
open A2AConsumerSound A2AConsumerGuards

/-- Two CTAs, four lanes and four producers, costing at most 12,
14 and 6 choices each. The bound is independent of persistence. -/
theorem run_length_le {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) {cs f}
    (run : Run (launch keep w) ((launch keep w).initial init) cs f) :
    cs.length ≤ 104 := by
  let l := launch keep w
  let I := fun s k => (∃ pre, Run l (l.initial init) pre s) ∧ k = meas s
  apply le_trans (run.length_le_of_decreasing I ?_ ⟨⟨[], .nil _⟩, rfl⟩)
  · unfold meas
    refine le_trans (b := (allWho.map top).sum) ?_ (by decide)
    suffices ∀ xs : List Who, (xs.map (cost (l.initial init))).sum ≤ (xs.map top).sum from
      this allWho
    intro xs
    induction xs with
    | nil => exact le_rfl
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons]
      exact Nat.add_le_add (Nat.sub_le ..) ih
  · rintro s k c t ⟨⟨pre, r⟩, rfl⟩ st
    exact ⟨_, meas_step (uinv_run r) (ginv_run hstart r) st,
      ⟨_, RingConsumerComplete.run_snoc r st⟩, rfl⟩

#axiomsClean run_length_le
#print_trust_assumptions run_length_le
end A2AConsumerMeasure

namespace RingConsumerComplete
open RingConsumerSound RingConsumerGuards

/-- Four producer actors start with eight choices each and four ring
actors with 22 each. The hypotheses are those of ring_can_complete. -/
theorem run_length_le {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init) {cs f}
    (run : Run (launch keep w) ((launch keep w).initial init) cs f) :
    cs.length ≤ 120 := by
  let l := launch keep w
  let I := fun s k => (∃ pre, Run l (l.initial init) pre s) ∧ k = meas s
  have start : meas (l.initial init) = 120 := by
    have each (x : Who) : (l.initial init).pc x.agent = some (.ready (startOf x)) := by
      simp only [l,Launch.initial,launch,who?_agent,Option.map_some]
    simp only [meas,each,curRem]
    rfl
  refine run.length_le_of_decreasing I ?_ ⟨⟨[], .nil _⟩, start.symm⟩
  rintro s k c t ⟨⟨pre, r⟩, rfl⟩ st
  obtain ⟨u, g, h, _⟩ := winv_run hstart hz hrs r
  exact ⟨_, meas_step u g h st, ⟨_, run_snoc r st⟩, rfl⟩

#axiomsClean run_length_le
#print_trust_assumptions run_length_le
end RingConsumerComplete
end VeriTile.Bench.MoeReduceRS
