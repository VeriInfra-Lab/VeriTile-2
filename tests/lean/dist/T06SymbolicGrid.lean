import bench.dist.tutorials.T06.Proofs.Symbolic.Implements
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

/-! Nonempty witnesses for the two-node schedule. The local input words
are 1 on the first node and 2 on the second. Each rank starts with both
p2p slots holding its local sum, so the incoming packet must replace a
different word. The local memories below realize the K10 postcondition,
without running the earlier K10 launches. -/
namespace VeriTile.Tests.SymbolicT06
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06 VeriTile.Bench.T06.Symbolic
open VeriTile.Bench.T06.Symbolic.Grid
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open VeriTile.Bench.T06.ShardReaders (offset)
open VeriTile.Bench.T05.BF16 (Word WordOutput ExactOrder addWords)
open VeriTile.Tests.T05Pilot (Coordinate finiteCell senders)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 800000
variable {L rows cols : Nat}

def word (n : Nat) : Word := FP.round .bf16 .ieeeValue n
def amount (L n : Nat) := L * (n + 1)

def input (L rows cols : Nat) : GlobalWords L rows cols :=
  fun s _ _ => word ((node s).val + 1)

def value (L rows cols : Nat) : GlobalValues L rows cols :=
  fun s _ _ => (((node s).val + 1 : Nat) : Rat)

def slice (L size : Nat) (r : Fin (2*L)) (_ : Fin size) : Word :=
  word (amount L (node r).val)

def initial (L : Nat) : DistState where
  numRanks := 2*L
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" then .of .nat 0
    else if p.region = "rs_per_node" ∨ p.region = "p2p" then
      match p.space with
      | .global rk => bf16Payload (word (amount L (rk / L)))
      | _ => bf16Payload (word 0)
    else bf16Payload (word 0)

theorem initial_valid (L rows cols : Nat) :
    ValidInit rows cols (initial L) (slice L (rows*cols)) (slice L (rows*cols)) where
  fresh _ := rfl
  srcAt r j := by
    change readBF16 (bf16Payload (word (amount L (r.val / L)))) = _
    rw [read_written_word]; rfl
  ownAt r j := by
    change readBF16 (bf16Payload (word (amount L (r.val / L)))) = _
    rw [read_written_word]; rfl

private theorem finite (s d : Fin (2*L)) (u : Coordinate rows cols) :
    (input L rows cols s d u).toRat? = some (value L rows cols s d u) := by
  unfold input value
  generalize node s = n
  fin_cases n <;> decide +kernel

private theorem local_exact (size : L = 2 ∨ L = 3) :
    LocalExact (value L rows cols) := by
  intro d u n
  have reduce (l : Fin L) : value L rows cols (finProdFinEquiv (n,l)) d u =
      ((n.val + 1 : Nat) : Rat) := by
    unfold value
    rw [show node (finProdFinEquiv (n,l)) = n from node_rankAt n l]
  simp only [reduce, List.map_const', senders, List.length_rotate, List.length_finRange]
  rcases size with rfl | rfl
  · fin_cases n <;> exact ⟨by intro z; cases z <;> decide +kernel,trivial⟩
  · fin_cases n <;> exact ⟨by intro z; cases z <;> decide +kernel,
      by intro z; cases z <;> decide +kernel,trivial⟩

private theorem node_exact (size : L = 2 ∨ L = 3) :
    NodeExact (value L rows cols) := by
  intro d u
  have fold (n : Fin 2) :
      FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value L rows cols q d u) d n =
        (amount L n.val : Rat) := by
    unfold FinalOutput.nodeFold value
    have first (l : Fin L) : node (finProdFinEquiv (n,l)) = n := node_rankAt n l
    simp only [first]
    generalize ((@finProdFinEquiv 2 L).symm d).2 = k
    rcases size with rfl | rfl <;> fin_cases k <;> fin_cases n <;> decide +kernel
  rw [funext fold]
  generalize ((@finProdFinEquiv 2 L).symm d).1 = k
  rcases size with rfl | rfl <;> fin_cases k <;>
    exact ⟨by intro z; cases z <;> decide +kernel,trivial⟩

def intra (L : Nat) (n : Fin 2) : DistState where
  numRanks := L
  context := (DistState.single default).context
  cell _ := finiteCell (amount L n.val : ℝ)

private theorem intra_output (size : L = 2 ∨ L = 3) (n t : Fin 2) :
    WordOutput (intraNodeSlice (input L rows cols) n t) (intra L n) := by
  intro l u
  have eq (s : Fin L) : intraNodeSlice (input L rows cols) n t s
      (finProdFinEquiv (l,u.1),u.2) = word (n.val+1) := by
    change word ((node (finProdFinEquiv (n,s))).val+1) = _
    rw [show node (finProdFinEquiv (n,s)) = n from node_rankAt n s]
  have sum : (addWords (List.replicate L (word (n.val+1)))).toRat? =
      some (amount L n.val : Rat) := by
    rcases size with rfl | rfl <;> fin_cases n <;> decide +kernel
  simp only [eq, List.map_const', senders, List.length_rotate, List.length_finRange,
    sum, Option.map_some, Rat.cast_natCast, intra]

def composed (size : L = 2 ∨ L = 3) :
    ComposedIntraNode rows cols (input L rows cols) (initial L)
      (slice L (rows*cols)) (slice L (rows*cols)) := by
  have cell (n : Fin 2) : (word (amount L n.val)).toRat? = some (amount L n.val : Rat) := by
    rcases size with rfl | rfl <;> fin_cases n <;> decide +kernel
  refine ⟨initial_valid L rows cols, fun n _ => intra L n, intra_output size, ?_, ?_⟩
  all_goals intro r u; simp only [slice, cell, Option.map_some, Rat.cast_natCast, intra]

private theorem sum_pos (size : L = 2 ∨ L = 3) (r : Fin (2*L)) :
    (addWords [word (amount L (node (peer r)).val), word (amount L (node r).val)]).toRat? =
      some ((3*L : Nat) : Rat) := by
  rw [peer_node]
  generalize node r = n
  rcases size with rfl | rfl <;> fin_cases n <;> decide +kernel

/-- The final segment is present for every reader, including K14 CTAs
that write no output coordinates. -/
private theorem reader_present {tma : Bool} {cs : Schedule} {f : Config Nat}
    (run : Run (launch L tma rows cols putCellWrites)
      ((launch L tma rows cols putCellWrites).initial (initial L)) cs f)
    (done : Complete f) (r : Fin (2*L)) {pid : Nat} (hp : pid < numReaders tma rows cols) :
    readerOcc tma rows cols pid r ∈ f.history := by
  let a := Readers.actor r pid
  let l := launch L tma rows cols putCellWrites
  have snoc {u s z : Config Nat} {ys c} (pre : Run l u ys s) (one : step l s c z) :
      Run l u (ys ++ [c]) z := by
    induction pre with
    | nil => exact .cons one (.nil _)
    | cons first _ ih => exact .cons first (ih one)
  have seek {s z : Config Nat} {ys ds}
      (pre : Run l (l.initial (initial L)) ds s) (tail : Run l s ys z)
      (live : s.pc a ≠ none) (stop : z.pc a = none) :
      readerOcc tma rows cols pid r ∈ z.history := by
    induction tail generalizing ds with
    | nil => exact (live stop).elim
    | @cons s u z c cs one more ih =>
      by_cases halt : u.pc a = none
      · have last := (last_segment pre one r hp live halt).1
        obtain ⟨ext,suffix⟩ := more.history_ext
        rw [suffix, last]
        exact List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self)
      · exact ih (snoc pre one) halt stop
  exact seek (.nil _) run
    (by simp [l, Launch.initial, launch, a, isActive_reader tma rows cols r hp]) (done.1 a)

/-- A single completed run, with a real peer delivery, both kinds of
wait, and the actual reader on every rank and PID. S7 and the concrete
positive readback cover all coordinates of that same run. -/
def Witness (L : Nat) (tma : Bool) (rows cols : Nat) : Prop :=
  let l := launch L tma rows cols putCellWrites
  ∃ cs f, Run l (l.initial (initial L)) cs f ∧ Complete f ∧
    ¬ DataRace l f.history ∧ ¬ Fault l f ∧
    (∀ r : Fin (2*L), ∀ pid < numReaders tma rows cols,
      ∃ d ticket q j k i, d < q ∧ q < j ∧ j < k ∧ k < i ∧
        f.history[d]? = some (.delivered (Symbolic.sender (peer r))
          (Symbolic.packet (peer r) (rows*cols)) ticket) ∧
        f.history[q]? = some (.issued (proxy tma rows cols r.val)
          ⟨proxy tma rows cols r.val, WorldBarrier.waitFor (peer r).val, .noValue⟩) ∧
        f.history[j]? = some (.issued (proxy tma rows cols r.val)
          ⟨proxy tma rows cols r.val, waitAll L, .noValue⟩) ∧
        f.history[k]? = some (.issued (Readers.actor r pid) (acquire tma rows cols r pid)) ∧
        f.history[i]? = some (readerOcc tma rows cols pid r) ∧
        HB l f.history (Symbolic.dest (peer r) (rows*cols) 0) d i) ∧
    ∀ (r : Fin (2*L)) (u : Coordinate rows cols),
      observation f r u = some (reference (value L rows cols) r u) ∧
      observation f r u = some ((3*L : Nat) : ℝ)

private theorem witness {tma : Bool} (size : L = 2 ∨ L = 3) (pos : 0 < rows*cols) :
    Witness L tma rows cols := by
  have valid := initial_valid L rows cols
  obtain ⟨cs,f,run,done⟩ := whole_grid_can_complete (tma := tma) (w := putCellWrites)
    valid [] _ (.nil _)
  have s7 := (completed_s7 _ _ finite (local_exact size) (node_exact size) (composed size) run done).1
  have words := (completed_words run valid done).1
  refine ⟨cs,f,run,done,whole_grid_drf valid.fresh cs f run,
    whole_grid_no_fault valid run,?_,?_⟩
  · intro r pid hp
    obtain ⟨i,hit⟩ := List.mem_iff_getElem?.mp (reader_present run done r hp)
    have reads : Readers.reads r (rows*cols) ≠ ∅ := by
      have mem : (⟨.global r.val, "p2p", 0⟩ : Addr) ∈ Readers.reads r (rows*cols) :=
        ⟨rfl,rfl,Nat.mul_pos (by decide : 0 < 2) pos⟩
      intro empty
      rw [empty] at mem
      exact mem
    have space : (Symbolic.dest (peer r) (rows*cols) 0).space = .global r.val := by
      rw [dest_space, peer_peer]
    obtain ⟨d,ticket,q,_,j,_,k,dq,qa,aj,jb,bk,ki,delivery,wait,_,team,_,acq,_,edge⟩ :=
      whole_grid_delivery_hb_reader valid.fresh run r space hit (.inl reads)
    exact ⟨d,ticket,q,j,k,i,dq,lt_trans qa aj,lt_trans jb bk,ki,delivery,wait,team,acq,hit,edge⟩
  · intro r u
    refine ⟨s7 r u,?_⟩
    unfold observation
    rw [words r u, Option.bind_some]
    exact congrArg (Option.map (fun q : Rat => (q : ℝ))) (sum_pos size r)

theorem four_ranks_k14 :
    Witness 2 Bool.false 2 3 :=
  witness (Or.inl rfl) (by decide)

theorem four_ranks_k13 :
    Witness 2 Bool.true 257 65 :=
  witness (Or.inl rfl) (by decide)

theorem six_ranks_k14 :
    Witness 3 Bool.false 2 3 :=
  witness (Or.inr rfl) (by decide)

theorem six_ranks_k13 :
    Witness 3 Bool.true 257 65 :=
  witness (Or.inr rfl) (by decide)

end

#axiomsClean initial_valid
/--
info: Trust assumptions used by initial_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions initial_valid

#axiomsClean finite
/--
info: Trust assumptions used by finite:
  none
-/
#guard_msgs in
#print_trust_assumptions finite

#axiomsClean local_exact
/--
info: Trust assumptions used by local_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions local_exact

#axiomsClean node_exact
/--
info: Trust assumptions used by node_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions node_exact

#axiomsClean intra_output
/--
info: Trust assumptions used by intra_output:
  none
-/
#guard_msgs in
#print_trust_assumptions intra_output

#axiomsClean sum_pos
/--
info: Trust assumptions used by sum_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions sum_pos

#axiomsClean reader_present
/--
info: Trust assumptions used by reader_present:
  none
-/
#guard_msgs in
#print_trust_assumptions reader_present

#axiomsClean witness
/--
info: Trust assumptions used by witness:
  none
-/
#guard_msgs in
#print_trust_assumptions witness

#axiomsClean four_ranks_k14
/--
info: Trust assumptions used by four_ranks_k14:
  none
-/
#guard_msgs in
#print_trust_assumptions four_ranks_k14

#axiomsClean four_ranks_k13
/--
info: Trust assumptions used by four_ranks_k13:
  none
-/
#guard_msgs in
#print_trust_assumptions four_ranks_k13

#axiomsClean six_ranks_k14
/--
info: Trust assumptions used by six_ranks_k14:
  none
-/
#guard_msgs in
#print_trust_assumptions six_ranks_k14

#axiomsClean six_ranks_k13
/--
info: Trust assumptions used by six_ranks_k13:
  none
-/
#guard_msgs in
#print_trust_assumptions six_ranks_k13

end VeriTile.Tests.SymbolicT06
