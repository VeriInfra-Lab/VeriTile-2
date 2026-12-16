import bench.dist.tutorials.T06.Proofs.Symbolic.NoFault
import bench.dist.tutorials.T06.Proofs.Symbolic.Round
import bench.dist.tutorials.T06.Proofs.Symbolic.PacketEmission
import bench.dist.tutorials.T06.Proofs.Symbolic.Outputs
import bench.dist.tutorials.T06.Proofs.Symbolic.RaceFree

/-! #1811. Exercise both exchange directions, the end of the transfer and the
full proxy roster. The soundness examples do not assert that a run completes. -/
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06 (readBF16)
open VeriTile.Bench.T06.Symbolic
open VeriTile.Bench.T06.Symbolic.Grid
open VeriTile.Bench.T06.WorldBarrier (waitFor arrive issued round)
open VeriTile.Bench.T06.WholeGrid (proxy)

example : sourceCut (L := 2) 1 2 2 =
    some (some (.initiate (VeriTile.Tests.T06Put.k12 1 4 2 0 4))) := by
  rw [emitted_general, packet_eq_k12]
  rfl

example : (packet (L := 2) 1 4).dst[3]? = some ⟨.global 3, "p2p", 3⟩ ∧
    (packet (L := 2) 3 4).dst[3]? = some ⟨.global 1, "p2p", 7⟩ := by decide

example : sourceCut (L := 3) 4 2 3 =
    some (some (.initiate (VeriTile.Tests.T06Put.k12 4 6 3 0 6))) := by
  rw [emitted_general, packet_eq_k12]
  rfl

example : (packet (L := 3) 4 6).src[0]? = some ⟨.global 4, "rs_per_node", 0⟩ ∧
    (packet (L := 3) 4 6).dst[5]? = some ⟨.global 1, "p2p", 11⟩ ∧
    (packet (L := 3) 4 6).dst[6]? = none ∧
    (packet (L := 3) 1 6).src[5]? = some ⟨.global 1, "rs_per_node", 11⟩ ∧
    (packet (L := 3) 1 6).dst[5]? = some ⟨.global 4, "p2p", 5⟩ := by decide

example (w : CellWrites) : SoundLaunch (launch 2 Bool.false 2 2 w) :=
  whole_grid_sound 2 Bool.false 2 2 w

example (w : CellWrites) : SoundLaunch (launch 3 Bool.true 32 128 w) :=
  whole_grid_sound 3 Bool.true 32 128 w

example : (call Bool.true 32 128 4).plan (world 3 Bool.true 32 128) issued round =
    [waitFor 0, waitFor 1, waitFor 2, waitFor 3, waitFor 4, waitFor 5, arrive,
     .wait (.rendezvous 1) .ge 6 (.shmem .acquire)] :=
  call_plan 3 Bool.true 32 128 4

example (w : CellWrites) : (launch 3 Bool.true 32 128 w).roster (.rendezvous 1) =
    some ([0,1,2,3,4,5].map (proxy Bool.true 32 128)) := by rfl

example {w s sched f} (run : Run (launch 3 Bool.true 32 128 w)
    ((launch 3 Bool.true 32 128 w).initial s) sched f)
    (joins : ∀ k ∈ world 3 Bool.true 32 128, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true 32 128 4).RunAdmitted (world 3 Bool.true 32 128) issued round
      (launch 3 Bool.true 32 128 w) f.history :=
  whole_grid_reachable_admission (L := 3) 4 run joins

#check Grid.s7_at (L := 2)
#check Grid.s7_at (L := 3)

-- The positions below refer to the scheduler history, including interleaved
-- deliveries and segments. The final issuer wait precedes the local arrival.
example {w s sched f} (run : Run (launch 2 Bool.false 2 2 w)
    ((launch 2 Bool.false 2 2 w).initial s) sched f) (done : Complete f) :
    let a := proxy Bool.false 2 2 1
    ∃ i j : Nat, i < j ∧ f.history[i]? = some (.issued a ⟨a, waitFor 3, .noValue⟩) ∧
      f.history[j]? = some (.issued a ⟨a, arrive, .noValue⟩) := by
  obtain ⟨p, inc, waits, arr, _⟩ := completed_proxy run done 1
  exact ⟨p 3, p 4, inc (by decide), waits 3, arr⟩

example {w s sched f} (run : Run (launch 3 Bool.true 32 128 w)
    ((launch 3 Bool.true 32 128 w).initial s) sched f) (done : Complete f) :
    let a := proxy Bool.true 32 128 4
    ∃ i j k : Nat, i < j ∧ j < k ∧
      f.history[i]? = some (.issued a ⟨a, waitFor 5, .noValue⟩) ∧
      f.history[j]? = some (.issued a ⟨a, .wait (.rendezvous 1) .ge 6 (.shmem .acquire), .noValue⟩) ∧
      f.history[k]? = some (.issued a (release (L := 3) Bool.true 32 128 4)) := by
  obtain ⟨p, inc, waits, _, team, rel⟩ := completed_proxy run done 4
  exact ⟨p 5, p 7, p 8, inc (by decide), inc (by decide), waits 5, team, rel⟩

example {w s sched f} (run : Run (launch 3 Bool.true 32 128 w)
    ((launch 3 Bool.true 32 128 w).initial s) sched f) (done : Complete f) :
    ∃ i : Nat, f.history[i]? = some (.issued (sender (L := 3) 4)
      ⟨sender (L := 3) 4, .initiate (packet (L := 3) 4 4096), .noValue⟩) :=
  (completed_endpoints run done 4).1

example {w s sched f} (run : Run (launch 2 Bool.false 2 2 w)
    ((launch 2 Bool.false 2 2 w).initial s) sched f) (done : Complete f) :
    deliveries (sender (L := 2) 1) f.history = [packet (L := 2) 1 4] :=
  (completed_packets run done 1).2

example {w s sched f} (run : Run (launch 3 Bool.true 32 128 w)
    ((launch 3 Bool.true 32 128 w).initial s) sched f) (done : Complete f) :
    ∃ i ticket : Nat, f.history[i]? =
      some (.delivered (sender (L := 3) 4) (packet (L := 3) 4 4096) ticket) :=
  delivered_packet run done 4

-- For either grid, the relevant payload cell belongs to the observing
-- rank. The acquire reads the one release on the peer's delivery counter.
example {w s sched f} (run : Run (launch 2 Bool.false 2 2 w)
    ((launch 2 Bool.false 2 2 w).initial s) sched f) {j : Nat}
    (wait : f.history[j]? = some (.issued (proxy Bool.false 2 2 3)
      ⟨proxy Bool.false 2 2 3, waitFor 1, .noValue⟩)) :
    ∃ i ticket : Nat,
      f.history[i]? = some (.delivered (sender (L := 2) 1) (packet (L := 2) 1 4) ticket) ∧
      HB (launch 2 Bool.false 2 2 w) f.history ⟨.global 3, "p2p", 3⟩ i j :=
  delivery_hb_wait run 3 rfl wait

example {w s sched f} (run : Run (launch 3 Bool.true 32 128 w)
    ((launch 3 Bool.true 32 128 w).initial s) sched f) (done : Complete f) :
    ∃ i ticket j : Nat,
      f.history[i]? = some (.delivered (sender (L := 3) 4) (packet (L := 3) 4 4096) ticket) ∧
      f.history[j]? = some (.issued (proxy Bool.true 32 128 1)
        (release (L := 3) Bool.true 32 128 1)) ∧
      HB (launch 3 Bool.true 32 128 w) f.history ⟨.global 1, "p2p", 8191⟩ i j :=
  completed_delivery_hb_release run done 1 rfl

-- PID 0 has an initiation before its acquire. The other client uses
-- a nonzero reader PID. Both check ordering at the last cell in the peer slice.
example : 1 < VeriTile.Bench.T06.WholeGrid.numReaders Bool.true 32 128 := by decide

example {w s sched f} (run : Run (launch 2 Bool.false 2 2 w)
    ((launch 2 Bool.false 2 2 w).initial s) sched f)
    (fresh : ∀ r : Fin 4, (s.cell (marker (L := 2) r)).readAs .nat = some 0)
    {k : Nat} (hit : f.history[k]? = some (readerOcc (L := 2) Bool.false 2 2 0 3)) :
    ∃ d ticket : Nat,
      f.history[d]? = some (.delivered (sender (L := 2) 1) (packet (L := 2) 1 4) ticket) ∧
      HB (launch 2 Bool.false 2 2 w) f.history ⟨.global 3, "p2p", 3⟩ d k := by
  obtain ⟨d, ticket, del, hb⟩ := reader_order run fresh (by decide) 3 0 hit
  exact ⟨d, ticket, del, hb _ rfl⟩

example {w s sched f} (run : Run (launch 3 Bool.true 32 128 w)
    ((launch 3 Bool.true 32 128 w).initial s) sched f)
    (fresh : ∀ r : Fin 6, (s.cell (marker (L := 3) r)).readAs .nat = some 0)
    {k : Nat} (hit : f.history[k]? = some (readerOcc (L := 3) Bool.true 32 128 1 1)) :
    ∃ d ticket : Nat,
      f.history[d]? = some (.delivered (sender (L := 3) 4) (packet (L := 3) 4 4096) ticket) ∧
      HB (launch 3 Bool.true 32 128 w) f.history ⟨.global 1, "p2p", 8191⟩ d k := by
  obtain ⟨d, ticket, del, hb⟩ := reader_order run fresh (by decide) 1 1 hit
  exact ⟨d, ticket, del, hb _ rfl⟩

-- No completed-run or numerical hypothesis is needed for prefix DRF.
example (w : CellWrites) (s : DistState)
    (fresh : ∀ r : Fin 4, (s.cell (marker (L := 2) r)).readAs .nat = some 0) :
    DRF (launch 2 Bool.false 2 2 w) s :=
  whole_grid_drf fresh

example (w : CellWrites) (s : DistState)
    (fresh : ∀ r : Fin 6, (s.cell (marker (L := 3) r)).readAs .nat = some 0) :
    DRF (launch 3 Bool.true 32 128 w) s :=
  whole_grid_drf fresh

open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (index offset)

example {w s sched f src own}
    (run : Run (launch 2 Bool.false 2 2 w) ((launch 2 Bool.false 2 2 w).initial s) sched f)
    (valid : ValidInit (L := 2) 2 2 s src own) (done : Complete f) :
    readBF16 (f.mem.cell (Readers.output (L := 2) 3 3)) =
      some (addWords [src 1 3, own 3 3]) :=
  (completed_words run valid done).1 3 (1,1)

example {w s sched f src own}
    (run : Run (launch 3 Bool.true 32 128 w) ((launch 3 Bool.true 32 128 w).initial s) sched f)
    (valid : ValidInit (L := 3) 32 128 s src own) (done : Complete f) :
    readBF16 (f.mem.cell (Readers.output (L := 3) 1 4095)) =
      some (addWords [src 4 4095, own 1 4095]) :=
  (completed_words run valid done).1 1 (31,127)

example {w s sched f src own}
    (x : GlobalWords 3 32 128) (value : GlobalValues 3 32 128)
    (finite : ∀ i j u, (x i j u).toRat? = some (value i j u))
    (loc : LocalExact value) (nodes : NodeExact value)
    (composed : ComposedIntraNode 32 128 x s src own)
    (run : Run (launch 3 Bool.true 32 128 w) ((launch 3 Bool.true 32 128 w).initial s) sched f)
    (done : Complete f) :
    observation (L := 3) (rows := 32) (cols := 128) f 1 (31,127) =
      some (reference value 1 (31,127)) :=
  (completed_s7 x value finite loc nodes composed run done).1 1 (31,127)

-- Neither result needs a witness of completion.
example {w s sched f src own}
    (run : Run (launch 2 Bool.false 2 2 w) ((launch 2 Bool.false 2 2 w).initial s) sched f)
    (valid : ValidInit (L := 2) 2 2 s src own) :
    ¬ Fault (launch 2 Bool.false 2 2 w) f :=
  whole_grid_no_fault valid run

example {w s sched f j}
    (run : Run (launch 3 Bool.true 32 128 w) ((launch 3 Bool.true 32 128 w).initial s) sched f)
    (wait : f.history[j]? = some (.issued (proxy Bool.true 32 128 1)
      ⟨proxy Bool.true 32 128 1, waitAll 3, .noValue⟩)) :
    ∃ i < j, f.history[i]? = some (.issued (proxy Bool.true 32 128 5)
      ⟨proxy Bool.true 32 128 5, arrive, .noValue⟩) ∧
      RoundEdge (launch 3 Bool.true 32 128 w) f.history ⟨.global 1,"p2p",8191⟩ i j :=
  rendezvous_round run 1 rfl wait 5
