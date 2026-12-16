import bench.dist.tutorials.T03.Proofs.HostOverlapResult
import bench.dist.tutorials.T03.Proofs.HostOverlapWitness
import bench.dist.tutorials.T03.Proofs.HostRounds
import tests.lean.dist.FetchAddObservation
import bench.dist.tutorials.T03.Proofs.K4Grid

/-! #1433 signed-row witness `pinned_grids`. Two adjacent calls on three-byte slices. In the 2 × 2
grid, PE 0 sends to PE 3 through PE 2 for K4. In the 1 × 3 grid all
paths are local to one node. A peer byte initially holds -1. -/
namespace VeriTile.Tests.T03HostDomain
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.T03 VeriTile.Bench.T03.RoundOrder VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

variable {n l threads : Nat} {k4 : Bool} {cs : Schedule} {f : Config Nat}

private def sample (bank offset : Nat) : VeriTile.Bench.T03.Byte :=
  ⟨(bank * 128 + offset + 17) % 256, Nat.mod_lt _ (by decide)⟩

private def bytes (n l : Nat) : Source n l 3 :=
  fun bank s i => sample bank (rank s * 3 + i)

private def fixture (n l : Nat) : DistState :=
  {DistState.single default with
    numRanks := n*l
    cell := fun a =>
      if a.region.name = "buf0" ∨ a.region.name = "buf1" then
        if a.space = .global (a.offset / 3) then
          byteCell (sample (if a.region.name = "buf0" then 0 else 1) a.offset)
        else .of .int (-1)
      else if a.region.name = "flag1" then .of .nat 11 else .of .nat 0}

theorem inputs (n l : Nat) : Sources 2 (bytes n l) (fixture n l) := by
  intro q s i
  have div : (rank s * 3 + i.val) / 3 = rank s := by omega
  fin_cases q <;> simp [fixture,bytes,addr,bankName,div,dataBank]

theorem empty_peer (q : Fin 2) (p : Pair n l) (i : Fin 3) :
    (fixture n l).cell (addr 3 q (dst p) (src p) i) = .of .int (-1) := by
  have div : (rank (src p) * 3 + i.val) / 3 = rank (src p) := by omega
  have ne : rank (dst p) ≠ rank (src p) := fun eq => p.property (rank_inj eq.symm)
  fin_cases q <;> simp [fixture,addr,bankName,div,ne]

theorem fresh (n l : Nat) : Fresh (n:=n) (l:=l) 2 (fixture n l) := by
  intro q p
  fin_cases q
  · exact ⟨0,rfl,by decide⟩
  · exact ⟨11,rfl,by decide⟩

theorem markers (n l : Nat) : MarkerZero (n:=n) (l:=l) 2 (fixture n l) := by
  intro m
  cases m <;> rfl

private abbrev model (n l : Nat) (k4 : Bool) (threads : Nat) :=
  launch n l 2 k4 3 threads .global putCellWrites

private theorem finished
    (run : Run (model n l k4 threads) ((model n l k4 threads).initial (fixture n l)) cs f)
    (done : Complete f) (i : Role n l 2 threads) :
    actual (actor k4 i) f.history = emits k4 3 i := by
  rcases actual_cursor run i with ⟨_,hist⟩|⟨_,_,_,pos|⟨_,_,pos⟩⟩
  · exact hist
  all_goals rw [done.1 _] at pos; cases pos

/-- Each non-self lane actually fires its own wait in every completion. -/
theorem waited
    (run : Run (model n l k4 threads) ((model n l k4 threads).initial (fixture n l)) cs f)
    (done : Complete f) (cover : n*l ≤ threads) (q : Fin 2) (p : Pair n l) :
    polled q p f.history := by
  have ne : rank (src p) ≠ rank (dst p) := fun eq => p.property (rank_inj eq)
  have prior := finished run done (.poll q (dst p) ⟨rank (src p),lt_of_lt_of_le (rank_lt _) cover⟩)
  change actual (lane q (dst p) (rank (src p))) f.history = _ at prior
  unfold polled
  rw [prior]
  simp only [emits,lanePoll,dif_pos (And.intro (rank_lt (src p)) ne)]
  have eq : (finProdFinEquiv.symm ⟨rank (src p),rank_lt (src p)⟩ : PE n l) = src p :=
    finProdFinEquiv.symm_apply_apply _
  simp [eq]

private def cross : Pair 2 2 := ⟨((0,0),(1,1)),by decide⟩

/-- In particular, PE 2's K4 thread zero waits for PE 0 before
relaying that segment to PE 3. -/
theorem relay_waited (run : Run (model n l k4 threads)
    ((model n l k4 threads).initial (fixture n l)) cs f)
    (done : Complete f) (q : Fin 2) (p : Pair n l) (h : src p ≠ issuer k4 p) :
    pollEv q (firstHop k4 p h) ∈ (actual (sender k4 q p) f.history).map Emission.event := by
  have prior := finished run done (.put q p)
  change actual (sender k4 q p) f.history = _ at prior
  rw [prior]
  simp [emits,relay,h]

theorem paths : rank (issuer Bool.true cross) = 2 ∧
    (packet Bool.true 3 (0 : Fin 2) cross).nbi = Bool.false ∧
    (packet Bool.true 3 (0 : Fin 2) (firstHop Bool.true cross (by decide))).nbi = Bool.true ∧
    (packet Bool.false 3 (0 : Fin 2) cross).nbi = Bool.false := by decide

open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private collectEmissions from bench.dist.tutorials.T03.Proofs.K4Grid

private def arguments (k4 : Bool) (world pe pid : Nat) (flag : RegionName := "flag0") :=
  {typedArgs pe pid with
    numRanks := world
    threadCount := if k4 then 1024 else 128
    signalRegion := fun a => if a.region = flag ∧ a.offset < world
      then some (.nvshmem Bool.true) else none}

private def block (pe pid : Nat) (signal : Int := 12) :=
  (((typedState pid).setReg "rank" .int [] (Tile.scalar (pe:Int))).setReg
    "signal_value" .int [] (Tile.scalar signal)).setReg
    "bytes_per_rank" .int [] (Tile.scalar 3)

private def kernel (k4 : Bool) (nodes world : Nat) (buf : RegionName := "buf1") (flag : RegionName := "flag0") :=
  if k4 then SourceCases.all_gather_push_2d_kernel buf flag nodes world
  else SourceCases.all_gather_push_1d_kernel buf flag world

/-- Compare the signature-wrapped sender to the first call, without
the rank-local release marker added after the kernel. -/
private def actualPut (k4 : Bool) (p : Pair n l) (pe pid : Nat) :=
  collectEmissions (arguments k4 (n*l) pe pid)
    (kernel k4 n (n*l)).start (block pe pid) 6 =
    some (emits k4 3 (Role.put (threads:=if k4 then 1024 else 128) (0 : Fin 2) p)).dropLast

set_option maxRecDepth 32000 in
set_option maxHeartbeats 5000000 in
theorem source_puts :
    actualPut Bool.false cross 0 3 ∧
    actualPut Bool.true (firstHop Bool.true cross (by decide)) 0 2 ∧
    actualPut Bool.true cross 2 1 ∧
    ∀ k4 : Bool, actualPut k4 (n:=1) (l:=3) ⟨((0,2),(0,1)),by decide⟩ 2 1 := by
  exact ⟨by rfl',by rfl',by rfl',by intro k4; cases k4 <;> rfl'⟩

private def secondPair : Pair 2 2 := ⟨((1,1),(0,1)),by decide⟩

set_option maxRecDepth 32000 in
set_option maxHeartbeats 5000000 in
/-- The next timed call, PE 3 → PE 1, switches physical bank and
count. Compare the transfer descriptor only, since the stream launch
gives the second actor a call-indexed logical PID. -/
theorem next_source (k4 : Bool) :
    collectEvents (arguments k4 4 3 1 "flag1")
      (kernel k4 2 4 "buf0" "flag1").start (block 3 1 13) 6 =
      some [.initiate (packet k4 3 (1 : Fin 2) secondPair)] := by
  cases k4 <;> rfl'

private def waiterArgs (k4 : Bool) (world pe t : Nat) :=
  {arguments k4 world pe pe with
    agent := .thread ⟨pe,[pe]⟩ 0 t
    wholeCta := Bool.false
    handoffWords := some ⟨perCta,perCta_separated⟩}

private def actualPoll (k4 : Bool) (r : PE n l) :=
  collectEmissions (waiterArgs k4 (n*l) (rank r) 0)
    (kernel k4 n (n*l)).start (block (rank r) (rank r)) 12 =
    some (emits k4 3 (Role.poll (threads:=if k4 then 1024 else 128)
      (0 : Fin 2) r ⟨0,by split <;> decide⟩))

set_option maxRecDepth 32000 in
set_option maxHeartbeats 5000000 in
/-- The first call's lane zero matches a real peer wait at PE 3 or 2,
including the entry and exit handoff emissions. -/
theorem source_waits (k4 : Bool) :
    actualPoll (n:=2) (l:=2) k4 (1,1) ∧ actualPoll (n:=1) (l:=3) k4 (0,2) := by
  cases k4 <;> exact ⟨by rfl',by rfl'⟩

theorem same_banks : bankName = HostRounds.bankName := rfl

/-- The two calls select different banks with the pinned old/new
counter discipline. HostRounds counts the checked call as the first. -/
theorem timed_calls (q : Fin 2) :
    let c := if q.val = 0 then HostRounds.Call.second else HostRounds.Call.third
    c.old = 11 + q.val ∧ c.count = count q := by
  fin_cases q <;> exact ⟨rfl,rfl⟩

private def outputAt (q : Fin 2) (p : Pair n l) (i : Fin 3) (f : Config Nat) :=
  (f.mem.cell (addr 3 q (dst p) (src p) i)).readAs .int

theorem delivered (run : Run (model n l k4 threads)
    ((model n l k4 threads).initial (fixture n l)) cs f)
    (q : Fin 2) (p : Pair n l) (hit : published k4 3 q p f.history) (i : Fin 3) :
    outputAt q p i f = some (signedByte (bytes n l (dataBank q) (src p) i)) := by
  have inv := packet_values run (le_refl _) (inputs n l) (by
    intro q p h
    obtain ⟨old,eq,ne⟩ := fresh n l q p
    exact ne (Option.some.inj (eq.symm.trans h)))
  unfold outputAt
  rw [inv.visible q p hit i]
  rfl

theorem peer_values : signedByte (bytes 2 2 (dataBank (0 : Fin 2)) (src cross) 2) = -109 ∧
    signedByte (bytes 2 2 (dataBank (1 : Fin 2)) (src cross) 2) = 19 := by decide

theorem prefix_order (run : Run (model n l k4 threads)
    ((model n l k4 threads).initial (fixture n l)) cs f) (cover : n*l ≤ threads) :
    Closed k4 (project n l 2 k4 3 f.history) :=
  (grid_prefixes (le_refl _) cover (markers n l) (fresh n l)).2.1 cs f run

/-- A complete run has executed all three projected actions of each pair
and each round, including lane polls and combined data-signal publication. -/
theorem projected_all (run : Run (model n l k4 threads)
    ((model n l k4 threads).initial (fixture n l)) cs f)
    (done : Complete f) (cover : n*l ≤ threads) :
    project n l 2 k4 3 f.history = Finset.univ := by
  apply Finset.eq_univ_of_forall
  intro a
  rw [recorded_iff]
  cases a with
  | send q p => exact submitted run (complete_published run done q p)
  | publish q p => exact complete_published run done q p
  | poll q p => exact waited run done cover q p

private def pinned (k4 : Bool) : Nat := if k4 then 1024 else 128

/-- The actual completed run must exhibit a fired poll for every
peer, publication of every packet, and S7 at every physical index.
For a relay, its thread zero also passes the first-hop wait. -/
def witness (n l : Nat) (k4 : Bool) :=
  let L := model n l k4 (pinned k4)
  let m := fixture n l
  ImplementsAll L m (Grid.Result 2 (bytes n l)) ∧
  CanCompleteFromEveryPrefix L m ∧
  ∃ cs f, Run L (L.initial m) cs f ∧ Complete f ∧ ¬ DataRace L f.history ∧
    Grid.Result 2 (bytes n l) f ∧ project n l 2 k4 3 f.history = Finset.univ ∧
    ∀ (q : Fin 2) (p : Pair n l),
      polled q p f.history ∧ published k4 3 q p f.history ∧
      (∀ h : src p ≠ issuer k4 p, pollEv q (firstHop k4 p h) ∈
        (actual (sender k4 q p) f.history).map Emission.event) ∧
      ∀ i : Fin 3, outputAt q p i f = some (signedByte (bytes n l (dataBank q) (src p) i))

private theorem check (k4 : Bool) (cover : n*l ≤ pinned k4) : witness n l k4 := by
  have safe := grid_implementsAll (k4:=k4) (reach:=.global) (w:=putCellWrites)
    (le_refl 2) cover (inputs n l) (markers n l) (fresh n l)
  have progress := grid_canCompleteFromEveryPrefix (k4:=k4) (reach:=.global) (w:=putCellWrites)
    (width:=3) (le_refl 2) cover (markers n l) (fresh n l)
  obtain ⟨cs,f,run,done,drf⟩ := grid_completes (k4:=k4) (reach:=.global) (w:=putCellWrites)
    (width:=3) (le_refl 2) cover (markers n l) (fresh n l)
  refine ⟨safe,progress,cs,f,run,done,drf,safe.2 cs f run done,projected_all run done cover,?_⟩
  intro q p
  exact ⟨waited run done cover q p,complete_published run done q p,relay_waited run done q p,
    delivered run q p (complete_published run done q p)⟩

theorem pinned_grids (k4 : Bool) : witness 2 2 k4 ∧ witness 1 3 k4 := by
  exact ⟨check _ (by cases k4 <;> decide),check _ (by cases k4 <;> decide)⟩

/-- The PE 0 → PE 2 → PE 3 relay has delivered both payloads to PE 3,
before that PE polls for the first one. Its lane later passes the EQ
and the run reaches S7 with a race-free history. -/
theorem k4_overlap :
    let L := model 2 2 Bool.true 1024
    let m := fixture 2 2
    ∃ cs f ds g, Run L (L.initial m) cs f ∧
      (f.mem.cell (word (0 : Fin 2) cross)).readAs .nat = some 12 ∧
      (f.mem.cell (word (1 : Fin 2) cross)).readAs .nat = some 13 ∧
      outputAt 0 cross 2 f = some (-109) ∧ outputAt 1 cross 2 f = some 19 ∧
      ¬ polled (0 : Fin 2) cross f.history ∧
      Run L f ds g ∧ Complete g ∧ polled (0 : Fin 2) cross g.history ∧
      ¬ DataRace L g.history ∧ Grid.Result 2 (bytes 2 2) g := by
  obtain ⟨cs,f,ds,g,run,old,new,eq12,eq13,late,more,done,fired⟩ :=
    overlap (k4:=Bool.true) (threads:=1024) (width:=3) (w:=putCellWrites)
      (reach:=.global) grid_sound (by decide) (markers 2 2) (fresh 2 2) cross
  have safe := grid_implementsAll (k4:=Bool.true) (threads:=1024) (reach:=.global) (w:=putCellWrites)
    (le_refl 2) (by decide) (inputs 2 2) (markers 2 2) (fresh 2 2)
  have all := link run more
  exact ⟨cs,f,ds,g,run,eq12,eq13,(delivered run 0 cross old 2).trans (congrArg some peer_values.1),
    (delivered run 1 cross new 2).trans (congrArg some peer_values.2),late,more,done,fired,
    safe.1.2.1 _ _ all,safe.2 _ _ all done⟩

#axiomsClean k4_overlap
#print_trust_assumptions k4_overlap
#axiomsClean inputs
#print_trust_assumptions inputs
#axiomsClean empty_peer
#print_trust_assumptions empty_peer
#axiomsClean fresh
#print_trust_assumptions fresh
#axiomsClean markers
#print_trust_assumptions markers
#axiomsClean waited
#print_trust_assumptions waited
#axiomsClean relay_waited
#print_trust_assumptions relay_waited
#axiomsClean paths
#print_trust_assumptions paths
#axiomsClean source_puts
#print_trust_assumptions source_puts

#axiomsClean next_source
#print_trust_assumptions next_source
#axiomsClean source_waits
#print_trust_assumptions source_waits
#axiomsClean same_banks
#print_trust_assumptions same_banks
#axiomsClean timed_calls
#print_trust_assumptions timed_calls
#axiomsClean delivered
#print_trust_assumptions delivered
#axiomsClean peer_values
#print_trust_assumptions peer_values

#axiomsClean prefix_order
#print_trust_assumptions prefix_order
#axiomsClean projected_all
#print_trust_assumptions projected_all
#axiomsClean pinned_grids
#print_trust_assumptions pinned_grids

end
end VeriTile.Tests.T03HostDomain
