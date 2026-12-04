import bench.dist.tutorials.T06.Proofs.PhaseSafety
import bench.dist.tutorials.T06.Proofs.RaceFree
import bench.dist.tutorials.T06.Proofs.FinalOutput
namespace VeriTile.Bench.T06
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16 VeriTile.Tests.T06Order
open FinalOutput WorldBarrier

abbrev pe3Rank : Fin (2*2) := 3
abbrev pe3Remote : Addr := ⟨.global 3,"p2p",0⟩
abbrev pe3Local : Addr := ⟨.global 3,"p2p",1⟩
abbrev pe1Source : Addr := ⟨.global 1,"rs_per_node",1⟩

/-- S4 copies whole cells. Store the 16 BF16 bits as a natural payload;
reject an incorrect tag or an oversized encoding before running K13/K14. -/
def readBF16 (cell : MemCell) : Option Word := do
  let raw ← cell.readAs .nat
  guard (raw < 2^16)
  return FP.Value.ofBits .bf16 raw

def bf16Payload (word : Word) : MemCell := .of .nat word.raw

theorem read_written_word (word : Word) : readBF16 (bf16Payload word) = some word := by
  rcases word with ⟨bits⟩
  have h : bits.toNat < 65536 := bits.isLt
  change (do let raw ← some bits.toNat; guard (raw < 65536); return FP.Value.ofBits .bf16 raw) = some ⟨bits⟩
  simp [h,guard,FP.Value.ofBits]
/-- This boundary starts after the local reduction. The four source values
are constant across output coordinates. For each copy issuer, its payload
partition is addressed to its peer. Local node slots already contain the local
node's ordered BF16 fold, and remote slots contain zero. -/
def afterLocal (word : Fin 4 → Word) : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell addr := match addr.space with
    | .global r =>
      if h : r < 4 then
        let node : Fin 2 := ⟨r / 2,(Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).2 h⟩
        if addr.region = "rs_per_node" ∨ (addr.region = "p2p" ∧ addr.offset = node.val)
        then bf16Payload (nodeWord (locals := 2) word ⟨r,h⟩ node)
        else bf16Payload (FP.Value.zero .bf16)
      else bf16Payload (FP.Value.zero .bf16)
    | _ => bf16Payload (FP.Value.zero .bf16)

/-- Read both BF16 words from PE3's S4 memory and run its selected quoted
K13/K14 final kernel, returning the output cell and its masked neighbour. -/
def finalReadback (tma : Bool) (mem : DistState) : Option (Option Rat × Option Rat) := do
  finalWords tma (← readBF16 (mem.cell pe3Remote)) (← readBF16 (mem.cell pe3Local))

private theorem seeded (word : Fin 4 → Word) :
    (afterLocal word).cell pe1Source = bf16Payload (nodeWord word pe3Rank 0) ∧
    (afterLocal word).cell pe3Local = bf16Payload (nodeWord word pe3Rank 1) ∧
    (afterLocal word).cell pe3Remote = bf16Payload (FP.Value.zero .bf16) := by
  exact ⟨rfl,rfl,rfl⟩

/-- Every schedule that completes the four-PE physical phase supplies both
quoted final kernels with the same two ordered BF16 node words at PE3. -/
theorem everyFourRankReadback {w : CellWrites} (word : Fin 4 → Word) {cs final}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial (afterLocal word)) cs final)
    (done_ : Complete final) :
    readBF16 (final.mem.cell pe3Remote) = some (nodeWord word pe3Rank 0) ∧
    readBF16 (final.mem.cell pe3Local) = some (nodeWord word pe3Rank 1) ∧
    ∀ tma, finalReadback tma final.mem = finalWords tma (nodeWord word pe3Rank 0) (nodeWord word pe3Rank 1) := by
  obtain ⟨copied, framed⟩ := all_completed_values run done_
  have delivered : final.mem.cell pe3Remote = (afterLocal word).cell pe1Source := copied 1
  have localCell := framed pe3Local (by intro r; fin_cases r <;> decide)
  have remoteWord : readBF16 (final.mem.cell pe3Remote) = some (nodeWord word pe3Rank 0) := by
    rw [delivered,(seeded word).1,read_written_word]
  have ownWord : readBF16 (final.mem.cell pe3Local) = some (nodeWord word pe3Rank 1) := by
    rw [localCell,(seeded word).2.1,read_written_word]
  refine ⟨remoteWord,ownWord,?_⟩
  intro tma
  unfold finalReadback
  rw [remoteWord,ownWord]
  rfl

#axiomsClean everyFourRankReadback

/-- A same-run physical handoff to both real final readers. The four GE4
waits fire in this schedule and each delivery happens before its proxy's
counting acquire. The final compute execution is initialized from the two
observed cells. Local arithmetic is seeded after its reduction. -/
theorem fourRankReadback (word : Fin 4 → Word) (w : CellWrites) :
    ∃ sched final, Run (launch Bool.true w) ((launch Bool.true w).initial (afterLocal word)) sched final ∧
      Complete final ∧
      (∀ r : Fin 4, (final.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      (∀ r : Fin 4, HB (launch Bool.true w) final.history (dstOf r) (2+3*r.val) (13+10*(peer r).val+2*r.val)) ∧
      readBF16 (final.mem.cell pe3Remote) = some (nodeWord word pe3Rank 0) ∧
      readBF16 (final.mem.cell pe3Local) = some (nodeWord word pe3Rank 1) ∧
      ∀ tma, finalReadback tma final.mem = finalWords tma (nodeWord word pe3Rank 0) (nodeWord word pe3Rank 1) := by
  obtain ⟨sched,final,run,done_,_,_,waits,order⟩ := complete_world w (afterLocal word)
  exact ⟨sched,final,run,done_,waits,order,everyFourRankReadback word run done_⟩

#axiomsClean fourRankReadback
#axiomsClean read_written_word
/-- Representative of the two cells read by the final kernel: install the
whole PE1 source cell at its PE3 delivery address. Other destinations from
the same S4 run are outside this reader's footprint. -/
def pe3Delivered (word : Fin 4 → Word) : DistState :=
  let mem := afterLocal word
  mem.putCell pe3Remote (mem.cell pe1Source)

private theorem read_delivered (word : Fin 4 → Word) (tma : Bool) :
    finalReadback tma (pe3Delivered word) = finalWords tma (nodeWord word pe3Rank 0) (nodeWord word pe3Rank 1) := by
  unfold pe3Delivered finalReadback
  rw [DistState.cell_putCell, DistState.cell_putCell_ne _ (by decide : pe3Local ≠ pe3Remote),
    (seeded word).1, (seeded word).2.1,read_written_word,read_written_word]
  rfl

def fourInputs (r : Fin 4) : Rat := (r.val + 1 : Nat)
def fourWords (r : Fin 4) : Word := FP.round .bf16 .ieeeValue (fourInputs r)

/-- At one PE3 output coordinate take one nonzero BF16 input from each
global PE. The completed inter-node transfer exposes 3 and 7 in physical
memory. Its two quoted readers are observationally identical to the checked
delivered image below. The signed source tree evaluates to 10. -/
theorem nonzeroFourRankReadback (w : CellWrites) :
    ∃ sched final, Run (launch Bool.true w) ((launch Bool.true w).initial (afterLocal fourWords)) sched final ∧
      Complete final ∧
      (readBF16 (final.mem.cell pe3Remote)).bind FP.Value.toRat? = some 3 ∧
      (readBF16 (final.mem.cell pe3Local)).bind FP.Value.toRat? = some 7 ∧
      (order pe3Rank).eval fourInputs = 10 ∧
      ∀ tma, finalReadback tma final.mem = finalReadback tma (pe3Delivered fourWords) := by
  obtain ⟨sched, final, run, done_, _, _, read0, read1, readers⟩ := fourRankReadback fourWords w
  refine ⟨sched, final, run, done_, ?_, ?_, four_rank_exact.2.2.2, ?_⟩
  · rw [read0]; exact four_rank_exact.1
  · rw [read1]; exact four_rank_exact.2.1
  · intro tma; exact (readers tma).trans (read_delivered _ _).symm

#axiomsClean nonzeroFourRankReadback

-- A missing transfer observes the stale zero and changes 10 to 7 on both
-- quoted paths. Each check also reads the masked neighbour independently.
#guard finalReadback Bool.true (pe3Delivered fourWords) == some (some 10, some 19)
#guard finalReadback Bool.false (pe3Delivered fourWords) == some (some 10, some 19)
#guard finalReadback Bool.true (afterLocal fourWords) == some (some 7, some 19)
#guard finalReadback Bool.false (afterLocal fourWords) == some (some 7, some 19)
#guard (readBF16 (.of .nat 65536)).isNone

/-- Instruction, race, progress and final-memory judgments for the entire
modeled four-rank K12/host-barrier phase. The input snapshot begins after
the local reductions. The rendezvous returns before the final kernel. -/
theorem phase_judgment (w : CellWrites) (init : DistState) :
    ImplementsAll (launch Bool.true w) init (fun f =>
      (∀ r : Fin 4, f.mem.cell (dstOf r) = init.cell (srcOf r)) ∧
      (∀ p, (∀ r : Fin 4, p ≠ dstOf r) → f.mem.cell p = init.cell p)) ∧
    Completes (launch Bool.true w) init := by
  have drf := phase_drf w init
  obtain ⟨cs,f,run,done_,_⟩ := complete_world w init
  exact ⟨⟨⟨phase_sound w,drf,fun _ _ rr => phase_no_fault rr⟩,
    fun _ _ rr complete => all_completed_values rr complete⟩,⟨cs,f,run,done_,drf cs f run⟩⟩

/-- PE3's ordered BF16 output observation on *actual* post-barrier cells.
The executable quotation clients separately execute K13/K14;
this formula gives the signed S7 observation of the two physical node words. -/
def observePE3 (mem : DistState) : Option Rat := do
  let remote ← readBF16 (mem.cell pe3Remote)
  let own ← readBF16 (mem.cell pe3Local)
  (addWords [remote,own]).toRat?

theorem phase_s7 (w : CellWrites) (word : Fin (2*2) → Word) (value : Fin (2*2) → Rat)
    (x : RankTensor (2*2) (Fin ((2*2)*1) × Unit))
    (finite : ∀ r, (word r).toRat? = some (value r))
    (inputs : ∀ r, (value r : ℝ) = x r (finProdFinEquiv (pe3Rank,(0 : Fin 1)),()))
    (localExact : ∀ node : Fin 2, ExactOrder
      ((senders (finProdFinEquiv.symm pe3Rank).2).map (fun l => value (finProdFinEquiv (node,l)))))
    (nodeExact : ExactOrder ((senders (finProdFinEquiv.symm pe3Rank).1).map (nodeFold value pe3Rank))) :
    ImplementsAll (launch Bool.true w) (afterLocal word) (fun f =>
      (observePE3 f.mem).map (fun v : Rat => (v : ℝ)) =
        some (reduceScatter (fun r _ => order r) x pe3Rank (0,()))) ∧
    Completes (launch Bool.true w) (afterLocal word) := by
  obtain ⟨physical,live⟩ := phase_judgment w (afterLocal word)
  refine ⟨⟨physical.1,?_⟩,live⟩
  intro cs f run done_
  obtain ⟨remote,own,_⟩ := everyFourRankReadback word run done_
  simp only [observePE3,remote,own]
  have h := hierarchical_s7 pe3Rank (0 : Fin 1) () x word value finite inputs localExact nodeExact
  exact h

#axiomsClean phase_judgment
#axiomsClean phase_s7
#print_trust_assumptions phase_s7

end VeriTile.Bench.T06
