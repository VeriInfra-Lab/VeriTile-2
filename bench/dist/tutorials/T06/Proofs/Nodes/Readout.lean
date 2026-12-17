import bench.dist.tutorials.T06.Proofs.Nodes.Readers
import bench.dist.tutorials.T06.Proofs.Nodes.Inputs

/-! #1860. The last transition of an active reader runs the actual
K13 or K14 source segment on the N slices proved to be in memory. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.Nodes.Readers (output)
open VeriTile.Bench.T06.WholeGrid (numReaders owner_lt_numReaders paintState)
open private run_append_dist run_step_one fireHistory from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {s u : Config Nat} {ch : Choice}
  {words : Fin (N*L) → Fin N → Fin (rows*cols) → Word}

/-- A transition that stops an active reader must execute its final
segment. The segment records the exact source footprint. -/
theorem last_segment
    (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (mv : step (launch N L tma rows cols w) s ch u)
    (r : Fin (N*L)) {pid : Nat} (hp : pid < numReaders tma rows cols)
    (live : s.pc (Readers.actor r pid) ≠ none) (halt : u.pc (Readers.actor r pid) = none) :
    u.history = s.history ++ [readerOcc tma rows cols pid r] ∧
    (Readers.segment tma r rows cols pid).run s.mem = some u.mem := by
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    dsimp only at halt
    by_cases same : Readers.actor r pid = a
    · subst same
      rw [Function.update_self] at halt
      have pos := run_agentPos pre (Readers.actor r pid)
      rw [atPC] at pos
      have le := pos.1
      have atEnd : pc = (script N L tma rows cols (Readers.actor r pid)).length := by
        apply Nat.le_antisymm le
        by_contra! short
        simp only [launch, List.getElem?_eq_getElem short] at halt
        cases halt
      rw [atEnd, actor_segment_eq tma rows cols w r hp] at code
      subst seg
      exact ⟨rfl, success⟩
    · rw [Function.update_of_ne same] at halt
      exact (live halt).elim
  | @fire a _ _ _ _ _ _ _ _ =>
    dsimp only at halt
    by_cases same : Readers.actor r pid = a
    · rw [same, Function.update_self] at halt; contradiction
    · rw [Function.update_of_ne same] at halt; exact (live halt).elim
  | deliver => exact (live halt).elim

/-- The proxy covers every sender and offset. For each remote slice at
this rank, select the offset that routes its source node here. The local
slice comes from the host copy in the initial state. -/
theorem slices_of_deliveries
    (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (valid : ValidInit rows cols init words) (r : Fin (N*L))
    (arrived : ∀ (q : Fin (N*L)) (i : Fin (N-1)), ∃ ticket : Nat,
      Occurrence.delivered (Nodes.sender q) (Nodes.packet q i (rows*cols)) ticket ∈ s.history) :
    ∀ (n : Fin N) (j : Fin (rows*cols)),
      readBF16 (s.mem.cell (Readers.slot r n (rows*cols) j)) = some (words r n j) := by
  have inv := inputs_of_run pre
  intro n j
  by_cases localSlice : n = node r
  · subst n
    rw [inv.own r j]
    exact valid.ownAt r j
  obtain ⟨off, target⟩ := route_hits r n localSlice
  obtain ⟨ticket, delivered⟩ := arrived (onNode r n) off
  have dst : Nodes.dest (onNode r n) off (rows*cols) j = Readers.slot r n (rows*cols) j := by
    rw [Nodes.dest, target, node_onNode]
    rfl
  rw [← dst, inv.dst (onNode r n) off ticket delivered j, valid.srcAt, target, node_onNode]

theorem word_at_finish
    (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (mv : step (launch N L tma rows cols w) s ch u)
    (valid : ValidInit rows cols init words)
    (r : Fin (N*L)) (v : Coordinate rows cols)
    (live : s.pc (Readers.actor r (owner tma v)) ≠ none)
    (halt : u.pc (Readers.actor r (owner tma v)) = none) :
    readBF16 (u.mem.cell (output r (offset v))) =
      some (addWords ((senders (node r)).map fun n => words r n (index v))) := by
  let pid := owner tma v
  have hp : pid < numReaders tma rows cols := owner_lt_numReaders tma v
  obtain ⟨hist, success⟩ := last_segment pre mv r hp live halt
  have after := run_append_dist pre (run_step_one mv)
  have hit : u.history[s.history.length]? = some (readerOcc tma rows cols pid r) := by
    rw [hist, List.getElem?_append_right le_rfl, Nat.sub_self]; rfl
  have pos : 0 < rows*cols := Nat.mul_pos (Nat.zero_le v.1.val |>.trans_lt v.1.isLt)
    (Nat.zero_le v.2.val |>.trans_lt v.2.isLt)
  have placed := slices_of_deliveries pre valid r (by
    intro q off
    obtain ⟨d, ticket, delivered, edge⟩ := reader_order after valid.fresh pos r pid hit q off
    have before := (edge (marker r) rfl).lt
    rw [hist, List.getElem?_append_left before] at delivered
    exact ⟨ticket, List.mem_of_getElem? delivered⟩)
  obtain ⟨val, computed, writes⟩ :=
    Readers.readerValues_of_slices hp r s.mem (words r) placed
  rw [Readers.segment_run_eq, computed, Option.map_some, Option.some.injEq] at success
  have owned : output r (offset v) ∈ Readers.writes tma r rows cols pid := ⟨v,rfl,rfl⟩
  rw [← success]
  simp only [paintState, if_pos owned, writes v rfl, read_written_word]

/-- Once the CTA stops it cannot produce another segment. Distinct
reader CTAs have disjoint output footprints. -/
theorem no_later_output
    (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (mv : step (launch N L tma rows cols w) s ch u)
    (r : Fin (N*L)) (v : Coordinate rows cols)
    (halt : s.pc (Readers.actor r (owner tma v)) = none) :
    ∀ a R W, u.history = s.history ++ [.segment a R W] → output r (offset v) ∉ W := by
  intro a R W hist mem
  have after := run_append_dist pre (run_step_one mv)
  have occ : Occurrence.segment a R W ∈ u.history := by rw [hist]; exact List.mem_append_cons_self
  rcases classify_segment after occ with ⟨_,rfl⟩ | ⟨q,pid,_,rfl,_,rfl⟩
  · exact mem
  have own : output r (offset v) ∈ Readers.writes tma r rows cols (owner tma v) := ⟨v,rfl,rfl⟩
  obtain ⟨rfl,rfl⟩ := reader_writes_disjoint tma rows cols own mem
  cases mv with
  | @segment b pc _ _ atPC _ _ _ _ =>
    have eq := List.append_cancel_left hist
    have same := (Occurrence.segment.inj (List.singleton_inj.mp eq)).1
    rw [same, halt] at atPC; contradiction
  | @fire b h t k final vs _ _ group =>
    change final.history = _ at hist
    rw [fireHistory group] at hist
    have eq := List.append_cancel_left hist
    cases (List.cons.inj eq).1
  | deliver =>
    have eq := List.append_cancel_left hist
    cases List.singleton_inj.mp eq

end

#axiomsClean last_segment
/--
info: Trust assumptions used by last_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions last_segment

#axiomsClean slices_of_deliveries
/--
info: Trust assumptions used by slices_of_deliveries:
  none
-/
#guard_msgs in
#print_trust_assumptions slices_of_deliveries

#axiomsClean word_at_finish
/--
info: Trust assumptions used by word_at_finish:
  none
-/
#guard_msgs in
#print_trust_assumptions word_at_finish

#axiomsClean no_later_output
/--
info: Trust assumptions used by no_later_output:
  none
-/
#guard_msgs in
#print_trust_assumptions no_later_output

end VeriTile.Bench.T06.Nodes.Grid
