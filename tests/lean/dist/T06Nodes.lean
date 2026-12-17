import bench.dist.tutorials.T06.Proofs.Nodes.Implements

/-! #1860. Three nodes with one or two local ranks. Each source on
node n contributes n+1. The initial remote slots all hold the wrong
node's sum and each output starts at zero. The local K10 memories
realize its word postconditions without executing K10. -/
namespace VeriTile.Tests.T06Nodes
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06 VeriTile.Bench.T06.Nodes
open VeriTile.Bench.T06.Nodes.Grid
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open VeriTile.Bench.T06.ShardReaders (offset)
open VeriTile.Bench.T05.BF16 (Word WordOutput ExactOrder addWords)
open VeriTile.Tests.T05Pilot (Coordinate finiteCell senders)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 800000
variable {L rows cols : Nat}

/-- Check the two different offset bindings in the quoted K12. On rank
1 they send to ranks 3 and 5. Rank 5 wraps to ranks 1 and 3. -/
theorem k12_routes :
    sourceCut (N := 3) (L := 2) 1 0 2 3 =
      some (some (.initiate (T06Put.k12 1 6 2 0 6))) ∧
    sourceCut (N := 3) (L := 2) 1 1 2 3 =
      some (some (.initiate (T06Put.k12 1 6 2 1 6))) ∧
    (packet (N := 3) (L := 2) 1 0 6).dst[5]? = some ⟨.global 3, "p2p", 5⟩ ∧
    (packet (N := 3) (L := 2) 1 1 6).dst[5]? = some ⟨.global 5, "p2p", 5⟩ ∧
    (packet (N := 3) (L := 2) 5 0 6).src[5]? = some ⟨.global 5, "rs_per_node", 5⟩ ∧
    (packet (N := 3) (L := 2) 5 0 6).dst[5]? = some ⟨.global 1, "p2p", 17⟩ ∧
    (packet (N := 3) (L := 2) 5 1 6).src[5]? = some ⟨.global 5, "rs_per_node", 11⟩ ∧
    (packet (N := 3) (L := 2) 5 1 6).dst[5]? = some ⟨.global 3, "p2p", 17⟩ ∧
    (packet (N := 3) (L := 2) 5 1 6).dst[6]? = none := by
  rw [emitted_general, emitted_general, packet_eq_k12, packet_eq_k12]
  exact ⟨rfl,rfl,by decide⟩

theorem covered_puts :
    ((call 3 Bool.true 2 3 4).covered.filter (fun a => a.site == "T06:366")).map (·.occurrence) =
      [0,1] ∧
    (call 3 Bool.true 2 3 4).count (issued 3) (WorldBarrier.issuer 4) = 2 ∧
    (call 3 Bool.true 2 3 4).plan (world 3 2 Bool.true 2 3) (issued 3) WorldBarrier.round =
      (List.range 6).map (fun r => Event.wait (.delivered (WorldBarrier.issuer r)) .ge 2 (.shmem .acquire)) ++
        [WorldBarrier.arrive, .wait (.rendezvous 1) .ge 6 (.shmem .acquire)] :=
  ⟨by decide, by decide, call_plan 3 2 (by decide) Bool.true 2 3 4⟩

def word (n : Nat) : Word := FP.round .bf16 .ieeeValue n
def amount (L n : Nat) := L * (n + 1)

def input (L rows cols : Nat) : GlobalWords 3 L rows cols :=
  fun s _ _ => word ((node s).val + 1)

def value (L rows cols : Nat) : GlobalValues 3 L rows cols :=
  fun s _ _ => (((node s).val + 1 : Nat) : Rat)

def slice (L size : Nat) (_ : Fin (3*L)) (n : Fin 3) (_ : Fin size) : Word :=
  word (amount L n.val)

def initial (L : Nat) : DistState where
  numRanks := 3*L
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" then .of .nat 0
    else if p.region = "rs_per_node" ∨ p.region = "p2p" then
      match p.space with
      | .global rk => bf16Payload (word (amount L (rk / L)))
      | _ => bf16Payload (word 0)
    else bf16Payload (word 0)

theorem initial_valid (L rows cols : Nat) :
    ValidInit rows cols (initial L) (slice L (rows*cols)) where
  fresh _ := rfl
  srcAt r _ j := by
    change readBF16 (bf16Payload (word (amount L (r.val / L)))) = _
    rw [read_written_word]; rfl
  ownAt r j := by
    change readBF16 (bf16Payload (word (amount L (r.val / L)))) = _
    rw [read_written_word]; rfl

/-- Before the sends, each remote slot contains the local sum instead of
the corresponding remote sum. Both are nonzero in these instances. -/
theorem stale_remote (size : L = 1 ∨ L = 2) (r : Fin (3*L)) (n : Fin 3)
    (m j : Nat) (remote : n ≠ node r) :
    (readBF16 ((initial L).cell (Readers.slot r n m j))).bind FP.Value.toRat? ≠
      some (amount L n.val : Rat) := by
  change (readBF16 (bf16Payload (word (amount L (node r).val)))).bind FP.Value.toRat? ≠ _
  rw [read_written_word, Option.bind_some]
  generalize node r = k at *
  rcases size with rfl | rfl <;> fin_cases k <;> fin_cases n <;>
    first | exact (remote rfl).elim | decide +kernel

private theorem finite (s d : Fin (3*L)) (u : Coordinate rows cols) :
    (input L rows cols s d u).toRat? = some (value L rows cols s d u) := by
  unfold input value
  generalize node s = n
  fin_cases n <;> decide +kernel

private theorem local_exact (size : L = 1 ∨ L = 2) :
    LocalExact (value L rows cols) := by
  intro d u n
  have reduce (l : Fin L) : value L rows cols (rankAt n l) d u =
      ((n.val + 1 : Nat) : Rat) := by
    unfold value
    rw [node_rankAt]
  simp only [reduce, List.map_const', senders, List.length_rotate, List.length_finRange]
  rcases size with rfl | rfl
  · exact trivial
  · fin_cases n <;> exact ⟨by intro z; cases z <;> decide +kernel,trivial⟩

private theorem node_exact (size : L = 1 ∨ L = 2) :
    NodeExact (value L rows cols) := by
  intro d u
  have fold (n : Fin 3) :
      FinalOutput.nodeFold (nodes := 3) (locals := L) (fun q => value L rows cols q d u) d n =
        (amount L n.val : Rat) := by
    unfold FinalOutput.nodeFold value
    have first (l : Fin L) : node (finProdFinEquiv (n,l)) = n := node_rankAt n l
    simp only [first]
    generalize ((@finProdFinEquiv 3 L).symm d).2 = k
    rcases size with rfl | rfl <;> fin_cases k <;> fin_cases n <;> decide +kernel
  rw [funext fold]
  generalize node d = k
  rcases size with rfl | rfl <;> fin_cases k <;>
    exact ⟨by intro z; cases z <;> decide +kernel,
      by intro z; cases z <;> decide +kernel,trivial⟩

def intra (L : Nat) (n : Fin 3) : DistState where
  numRanks := L
  context := (DistState.single default).context
  cell _ := finiteCell (amount L n.val : ℝ)

private theorem intra_output (size : L = 1 ∨ L = 2) (n t : Fin 3) :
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

def composed (size : L = 1 ∨ L = 2) :
    ComposedIntraNode rows cols (input L rows cols) (slice L (rows*cols)) := by
  have cell (n : Fin 3) : (word (amount L n.val)).toRat? = some (amount L n.val : Rat) := by
    rcases size with rfl | rfl <;> fin_cases n <;> decide +kernel
  refine ⟨fun n _ => intra L n, intra_output size, ?_⟩
  intro r n u
  simp only [slice, cell, Option.map_some, Rat.cast_natCast, intra]

private theorem sum_pos (size : L = 1 ∨ L = 2) (r : Fin (3*L)) :
    (addWords ((senders (node r)).map fun n => word (amount L n.val))).toRat? =
      some ((6*L : Nat) : Rat) := by
  generalize node r = n
  rcases size with rfl | rfl <;> fin_cases n <;> decide +kernel

/-- The final segment is present for every reader, including K14 CTAs
that write no output coordinates. -/
private theorem reader_present {tma : Bool} {cs : Schedule} {f : Config Nat}
    (run : Run (launch 3 L tma rows cols putCellWrites)
      ((launch 3 L tma rows cols putCellWrites).initial (initial L)) cs f)
    (done : Complete f) (r : Fin (3*L)) {pid : Nat} (hp : pid < numReaders tma rows cols) :
    readerOcc tma rows cols pid r ∈ f.history := by
  let a := Readers.actor r pid
  let l := launch 3 L tma rows cols putCellWrites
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

/-- A single completed run with both K12 initiations per sender in
source order, every peer delivery, both kinds of proxy
wait, and the actual reader on every rank and PID. S7 and the concrete
positive readback cover all coordinates of that same run. -/
def Witness (L : Nat) (tma : Bool) (rows cols : Nat) : Prop :=
  let l := launch 3 L tma rows cols putCellWrites
  ∃ cs f, Run l (l.initial (initial L)) cs f ∧ Complete f ∧
    ¬ DataRace l f.history ∧ ¬ Fault l f ∧
    (∀ src : Fin (3*L), ∃ p : Nat → Nat, StrictMono p ∧ ∀ off : Fin (3-1),
      sourceCut src off rows cols = some (some (.initiate (Nodes.packet src off (rows*cols)))) ∧
      f.history[p off.val]? = some (.issued (Nodes.sender src)
        ⟨Nodes.sender src,.initiate (Nodes.packet src off (rows*cols)),.noValue⟩)) ∧
    (∀ (src : Fin (3*L)) (off : Fin (3-1)), let r := peer src off
     ∀ pid < numReaders tma rows cols,
      ∃ d ticket q j k i, d < q ∧ q < j ∧ j < k ∧ k < i ∧
        f.history[d]? = some (.delivered (Nodes.sender src)
          (Nodes.packet src off (rows*cols)) ticket) ∧
        f.history[q]? = some (.issued (proxy tma rows cols r.val)
          ⟨proxy tma rows cols r.val, waitFor 3 src.val, .noValue⟩) ∧
        f.history[j]? = some (.issued (proxy tma rows cols r.val)
          ⟨proxy tma rows cols r.val, waitAll 3 L, .noValue⟩) ∧
        f.history[k]? = some (.issued (Readers.actor r pid) (acquire tma rows cols r pid)) ∧
        f.history[i]? = some (readerOcc tma rows cols pid r) ∧
        HB l f.history (Nodes.dest src off (rows*cols) 0) d i) ∧
    (∀ (r : Fin (3*L)) (n : Fin 3) (j : Fin (rows*cols)),
      readBF16 (f.mem.cell (Readers.slot r n (rows*cols) j)) = some (word (amount L n.val))) ∧
    ∀ (r : Fin (3*L)) (u : Coordinate rows cols),
      readBF16 ((initial L).cell (Readers.output r (offset u))) = some (word 0) ∧
      observation f r u = some (reference (value L rows cols) r u) ∧
      observation f r u = some ((6*L : Nat) : ℝ)

private theorem witness {tma : Bool} (size : L = 1 ∨ L = 2) (pos : 0 < rows*cols) :
    Witness L tma rows cols := by
  have valid := initial_valid L rows cols
  obtain ⟨cs,f,run,done,drf⟩ := whole_grid_completes (tma := tma) (w := putCellWrites) valid
  have allWords := (whole_grid_implements_all (tma := tma) (w := putCellWrites) valid).1
  have allS7 := (whole_grid_implements_s7 (tma := tma) (w := putCellWrites)
    _ _ finite (local_exact size) (node_exact size) (composed size) valid).1
  have s7 := (allS7.2 cs f run done).1
  have words := (allWords.2 cs f run done).1
  refine ⟨cs,f,run,done,drf,allWords.1.2.2 cs f run,completed_k12_offsets run done,?_,?_,?_⟩
  · intro src off r pid hp
    obtain ⟨i,hit⟩ := List.mem_iff_getElem?.mp (reader_present run done r hp)
    have reads : Readers.reads r (rows*cols) ≠ ∅ := by
      have mem : (⟨.global r.val, "p2p", 0⟩ : Addr) ∈ Readers.reads r (rows*cols) :=
        ⟨rfl,rfl,Nat.mul_pos (by decide : 0 < 3) pos⟩
      intro empty
      rw [empty] at mem
      exact mem
    have space : (Nodes.dest src off (rows*cols) 0).space = .global r.val := rfl
    obtain ⟨d,ticket,q,_,j,_,k,dq,qa,aj,jb,bk,ki,delivery,wait,_,team,_,acq,_,edge⟩ :=
      whole_grid_delivery_hb_reader valid.fresh run r src off space hit (.inl reads)
    exact ⟨d,ticket,q,j,k,i,dq,lt_trans qa aj,lt_trans jb bk,ki,delivery,wait,team,acq,hit,edge⟩
  · intro r
    exact slices_of_deliveries run valid r (by
      intro src off
      obtain ⟨_,ticket,hit⟩ := delivered_packet run done src off
      exact ⟨ticket,List.mem_of_getElem? hit⟩)
  · intro r u
    refine ⟨read_written_word (word 0),s7 r u,?_⟩
    unfold observation
    rw [words r u, Option.bind_some]
    exact congrArg (Option.map (fun q : Rat => (q : ℝ))) (sum_pos size r)

theorem three_ranks_k14 :
    Witness 1 Bool.false 2 3 :=
  witness (Or.inl rfl) (by decide)

theorem three_ranks_k13 :
    Witness 1 Bool.true 257 65 :=
  witness (Or.inl rfl) (by decide)

theorem six_ranks_k14 :
    Witness 2 Bool.false 2 3 :=
  witness (Or.inr rfl) (by decide)

theorem six_ranks_k13 :
    Witness 2 Bool.true 257 65 :=
  witness (Or.inr rfl) (by decide)

end

#axiomsClean k12_routes
/--
info: Trust assumptions used by k12_routes:
  none
-/
#guard_msgs in
#print_trust_assumptions k12_routes

#axiomsClean covered_puts
/--
info: Trust assumptions used by covered_puts:
  none
-/
#guard_msgs in
#print_trust_assumptions covered_puts

#axiomsClean initial_valid
/--
info: Trust assumptions used by initial_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions initial_valid

#axiomsClean stale_remote
/--
info: Trust assumptions used by stale_remote:
  none
-/
#guard_msgs in
#print_trust_assumptions stale_remote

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

#axiomsClean three_ranks_k14
/--
info: Trust assumptions used by three_ranks_k14:
  none
-/
#guard_msgs in
#print_trust_assumptions three_ranks_k14

#axiomsClean three_ranks_k13
/--
info: Trust assumptions used by three_ranks_k13:
  none
-/
#guard_msgs in
#print_trust_assumptions three_ranks_k13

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

end VeriTile.Tests.T06Nodes
