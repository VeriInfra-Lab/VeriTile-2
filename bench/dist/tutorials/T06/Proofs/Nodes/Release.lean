import bench.dist.tutorials.T06.Proofs.Nodes.Marker

/-! #1860. Locate the issuer wait before a given marker release,
even when the scheduler has not finished the grid. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private agentEvents agentEvents_append agentEvents_mem_iff next_agentEvent
  from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

theorem release_follows_wait
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r q : Fin (N*L)) {k : Nat} (hit : f.history[k]? = some (released tma rows cols r)) :
    let a := proxy tma rows cols r.val
    ∃ j < k, f.history[j]? = some (.issued a ⟨a, waitFor N q.val, .noValue⟩) := by
  let a := proxy tma rows cols r.val
  let n := (agentEvents a (f.history.take k)).length
  have rel : (agentEvents a f.history)[n]? = some (book tma rows cols r).release :=
    next_agentEvent (a := a) (x := release tma rows cols r) hit
  obtain ⟨suffix, same⟩ := agentEvents_prefix run a
  have earlierWait (i : Nat) (hi : i < N*L) (hlen : i < (agentEvents a f.history).length) :
      (agentEvents a f.history)[i]? = some (waitFor N i) := by
    rw [← List.getElem?_append_left (l₂ := suffix) hlen, same]
    unfold a
    rw [script_proxy, List.getElem?_append_left (by simpa [ranks] using hi)]
    rw [List.getElem?_map, List.getElem?_eq_getElem (show i < (ranks N L).length by simp [ranks, hi])]
    simp [ranks]
  have hlen := (List.getElem?_eq_some_iff.mp rel).1
  have lo : N*L ≤ n := by
    by_contra! h
    have he := (earlierWait n h hlen).symm.trans rel
    cases he
  have lt : q.val < n := lt_of_lt_of_le q.isLt lo
  have hw := earlierWait q.val q.isLt (lt_trans lt hlen)
  conv_lhs at hw => arg 1; rw [← List.take_append_drop k f.history, agentEvents_append]
  rw [List.getElem?_append_left lt] at hw
  have correct : ∀ o ∈ f.history.take k, ∀ b x, o = .issued b x → x = ⟨b, x.event, .noValue⟩ := by
    rintro o mem b x rfl
    exact issued_shape run b x (List.mem_of_mem_take mem)
  obtain ⟨j, hj⟩ := (agentEvents_mem_iff correct).mp (List.mem_of_getElem? hw)
  have bound := (List.getElem?_eq_some_iff.mp hj).1
  rw [List.length_take] at bound
  have hjk := lt_of_lt_of_le bound (min_le_left _ _)
  rw [List.getElem?_take_of_lt hjk] at hj
  exact ⟨j,hjk,hj⟩

theorem delivery_hb_release
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r q : Fin (N*L)) (off : Fin (N-1)) {p : Addr} (hp : p.space = .global r.val) {k : Nat}
    (hit : f.history[k]? = some (released tma rows cols r)) :
    ∃ i ticket : Nat,
      f.history[i]? = some (.delivered (Nodes.sender q)
        (Nodes.packet q off (rows * cols)) ticket) ∧
      HB (launch N L tma rows cols w) f.history p i k := by
  obtain ⟨j, lt, hw⟩ := release_follows_wait run r q hit
  obtain ⟨i, ticket, d, edge⟩ := delivery_hb_wait run r q off hp hw
  exact ⟨i, ticket, d, edge.tail ⟨_,_,hw,hit,lt,Or.inl ⟨_,rfl,rfl⟩⟩⟩

end

#axiomsClean release_follows_wait
/--
info: Trust assumptions used by release_follows_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions release_follows_wait

#axiomsClean delivery_hb_release
/--
info: Trust assumptions used by delivery_hb_release:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_hb_release

end VeriTile.Bench.T06.Nodes.Grid
