import bench.dist.tutorials.T06.Proofs.Nodes.Waits

/-! K12 has N−1 outstanding-capable sends per rank. A proxy's acquire
wait observes all release adds to that rank's completion counter, even
when the network delivers in a different order. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WholeGrid (proxy)
open private agentEvents from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

theorem packet_balance_nodup
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (pos : 0 < rows*cols) :
    (pendingFor (Nodes.sender r) f.pending ++ deliveries (Nodes.sender r) f.history).Nodup := by
  obtain ⟨suffix, split⟩ := agentEvents_prefix run (Nodes.sender r)
  have allPackets : (packets r (rows*cols)).Nodup :=
    (List.nodup_finRange _).map (fun _ _ h => (packet_inj pos h).2)
  rw [← plan_packets tma rows cols r, ← split, List.filterMap_append] at allPackets
  exact (balance run (Nodes.sender r)).nodup_iff.mpr (List.nodup_append.mp allPackets).1

theorem no_second_delivery
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (pos : 0 < rows*cols) {i j m n : Nat} {t : Transfer} (lt : i < j)
    (one : f.history[i]? = some (.delivered (Nodes.sender r) t m))
    (two : f.history[j]? = some (.delivered (Nodes.sender r) t n)) : False := by
  have late : (f.history.drop (i+1))[j-(i+1)]? = some (.delivered (Nodes.sender r) t n) := by
    rw [List.getElem?_drop, Nat.add_sub_of_le lt, two]
  have mem : t ∈ deliveries (Nodes.sender r) (f.history.drop (i+1)) :=
    List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? late, by simp⟩
  have unique := (List.nodup_append.mp (packet_balance_nodup run r pos)).2.1
  obtain ⟨hlt, hit⟩ := List.getElem?_eq_some_iff.mp one
  conv at unique =>
    arg 1; arg 2; rw [← List.take_append_drop i f.history, List.drop_eq_getElem_cons hlt, hit]
  unfold deliveries at unique
  rw [List.filterMap_append] at unique
  have tail := (List.nodup_append.mp unique).2.1
  simp only [List.filterMap_cons, ↓reduceIte, List.nodup_cons] at tail
  exact tail.1 mem

theorem delivery_hb_wait
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r q : Fin (N*L)) (off : Fin (N-1)) {p : Addr} (hp : p.space = .global r.val) {j : Nat}
    (wait : f.history[j]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitFor N q.val, .noValue⟩)) :
    ∃ i ticket : Nat,
      f.history[i]? = some (.delivered (Nodes.sender q) (Nodes.packet q off (rows * cols)) ticket) ∧
      HB (launch N L tma rows cols w) f.history p i j := by
  obtain ⟨i, ticket, lt, hit⟩ := delivery_before_wait run q off wait
  refine ⟨i, ticket, hit, CountingEdge.hb
    ⟨Nodes.sender q, Event.complete (Nodes.packet q off (rows * cols)), proxy tma rows cols r.val,
      .delivered (Nodes.sender q), 1, .shmem .release, .ge, N-1, .shmem .acquire,
      lt, ?_, rfl, ?_, .inl rfl, ?_, ?_, ⟨rfl,rfl,Or.inr hp⟩⟩⟩
  · simp [hit, Occurrence.event?]
  · rw [wait]; rfl
  · simp [Counter.IsBarrier]
  · intro k o _ _ hko
    cases o with
    | segment => simp [Occurrence.onlyAddsTo]
    | delivered =>
      obtain ⟨z, a, rfl, rfl⟩ := origin run (List.mem_of_getElem? hko)
      simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, packet_completion, Nodes.finished]
    | issued a e =>
      have mem : e.event ∈ agentEvents a f.history :=
        List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hko, by simp⟩
      have hm := (agentEvents_prefix run a).subset mem
      have act : isActive N L tma rows cols a = Bool.true := by
        cases ha : isActive N L tma rows cols a
        · rw [script_inactive tma rows cols a ha] at hm; contradiction
        · rfl
      have hs := script_transfers act hm
      change e.event.onlyAddsTo _
      cases he : e.event with
      | complete t => exact (hs.2.1 _ he).elim
      | bump b =>
        have away := hs.1 b (by rw [he]; rfl) (Nodes.sender q)
        simp [Event.onlyAddsTo,away]
      | _ => simp [Event.onlyAddsTo]

end

#axiomsClean packet_balance_nodup
/--
info: Trust assumptions used by packet_balance_nodup:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_balance_nodup

#axiomsClean no_second_delivery
/--
info: Trust assumptions used by no_second_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions no_second_delivery

#axiomsClean delivery_hb_wait
/--
info: Trust assumptions used by delivery_hb_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_hb_wait

end VeriTile.Bench.T06.Nodes.Grid
