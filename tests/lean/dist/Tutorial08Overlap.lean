import bench.dist.tutorials.T08.Contract
import bench.dist.tutorials.T08.Correct
import bench.dist.tutorials.T08.Proofs.ProducerMath
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T08Overlap
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T08 VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Bench.T05.BF16

/-- Both contraction lanes and all four ranks contribute. The second operand
is shared between rows, as in the source's transposed weight descriptor. -/
private def a (q r : Fin 4) (i : Fin 2) : Rat := if i = 0 then q.val+1 else r.val+1
private def b (_ : Fin 4) (i : Fin 2) : Rat := if i = 0 then 2 else 3
private def init := {(DistState.single default) with numRanks := 4}
private theorem stored (q r : Fin 4) : (Overlap.words a b q r).toRat? = some (Overlap.products a b q r) := by
  fin_cases q <;> fin_cases r <;> decide +kernel
private theorem inner : SignedOutputs.LocalExact (Overlap.products a b) := by
  intro r n
  fin_cases r <;> fin_cases n <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)
private theorem outer : SignedOutputs.NodeExact (Overlap.products a b) := by
  intro r
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

/-- One common completed launch includes the real per-rank releases and
acquires, the marked final writes, and all four signed GEMM-RS outputs. -/
theorem completed (tma : Bool) :
    ∃ start cs f, Run (FourStream.launch tma putCellWrites)
        ((FourStream.launch tma putCellWrites).initial start) cs f ∧ Complete f ∧
      ∀ r, SignedOutputs.observation f r = some
          (gemmReduceScatter Overlap.tree (Overlap.lhs a) (Overlap.rhs b) r (0,0,())) ∧
        ∃ rel ac tile, rel < ac ∧ ac < tile ∧ FourStream.ReleaseAt f.history r rel ∧
          FourStream.AcquireAt f.history r ac ∧ FourStream.TileAt f.history r tile := by
  obtain ⟨_,_,_,_,source,all,cs,f,run,done_,_⟩ := Overlap.consumer_gemm_reduce_scatter a b tma putCellWrites init stored inner outer
  obtain ⟨fresh,inputs⟩ := source.reader_inputs (SourceStages.setup_markers _ _)
  refine ⟨_,cs,f,run,done_,?_⟩
  intro r
  obtain ⟨rel,ac,tile,ra,at_,release,acquire,write,_,_⟩ :=
    FourStream.all_completed_outputs _ fresh inputs run done_ r
  exact ⟨all.2 cs f run done_ r,rel,ac,tile,ra,at_,release,acquire,write⟩

private def measured (tma : Bool) : Option (List (Option Rat)) := do
  let table ← LocalReduction.runLocal tma (Overlap.words a b) init
  let words ← FinalFour.handoff tma putCellWrites (LocalReduction.handoff init table)
  return (List.finRange 4).map fun r => (words.val r).toRat?
#guard measured Bool.true == some [some 32,some 44,some 56,some 68]
#guard measured Bool.false == some [some 32,some 44,some 56,some 68]

private noncomputable def backing (q : Fin 4) : BlockState :=
  let value (name : RegionName) (i : Nat) : Rat :=
    if name == "a" then a q ⟨i / 2 % 4, by omega⟩ ⟨i % 2, by omega⟩ else b q ⟨i % 2, by omega⟩
  let s : BlockState := { (default : BlockState) with
    mem := fun name i => MemCell.of .bf16 (some ((value name i : Rat) : ℝ)) }
  let s := s.setReg "a_desc" .blockPtr [128,2] (ProducerMath.descriptor "a" 0 4 2 128 2)
  let s := s.setReg "b_desc" .blockPtr [256,2] (ProducerMath.descriptor "b" 0 1 2 256 2)
  let s := s.setReg "offs_am" .int [] (Tile.scalar 0)
  let s := s.setReg "offs_bn" .int [] (Tile.scalar 0)
  let s := s.setReg "offs_k" .int [] (Tile.scalar 0)
  s.setReg "accumulator" .real [128,256] ⟨fun _ => some 0⟩

/-- The actual K19 descriptor loads and dot at an interior physical row. Its
source data are the same factors used by the four-rank consumer client. -/
theorem producer (q r : Fin 4) :
    ∃ t v, (Segment.ofStmts (.cta ⟨0,[]⟩) (ProducerMath.sourceMath 4 1 2 128 256 2)).run
        (DistState.single (backing q)) = some t ∧
      (t.view (.cta ⟨0,[]⟩)).regs .real [128,256] "accumulator" = some v ∧
      v.data (⟨r.val,by omega⟩,0,()) = some ((Overlap.products a b q r : Rat) : ℝ) := by
  obtain ⟨t,v,ran,reg,h⟩ := ProducerMath.read_and_contract ⟨0,[]⟩ (DistState.single (backing q))
    "a" "b" 0 0 4 1 2 128 256 2 0 0 0 ⟨fun _ => some 0⟩ rfl rfl rfl rfl rfl rfl
  refine ⟨t,v,ran,reg,?_⟩
  have eq := h (⟨r.val,by omega⟩ : Fin 128) 0 (fun i => (a q r i : ℝ)) (fun i => (b q i : ℝ)) 0
    (by intro i; fin_cases r <;> fin_cases i <;> rfl)
    (by intro i; fin_cases i <;> rfl) rfl
  simpa [Overlap.products] using eq

example : Publication.visit 0 1 0 (.of .nat 0) =
    some (Publication.add 0 0,.of .nat 1,none) := Publication.two_tiles.1
example : Publication.visit 0 3 0 (.of .nat 1) =
    some (Publication.add 0 0,.of .nat 2,some (Publication.set 0 0)) := Publication.two_tiles.2.1

private def hm (n : Nat) : Machine := ⟨init.putCell (Publication.word 0 "ready" 0) (.of .nat n),[],[]⟩
example (l : Launch P) : ¬ ∃ s p v, Fire l (hm 0) (Publication.poll 0 0) s p v := by
  rw [Publication.poll_enabled_iff l _ _ _ 0 (by simp [hm])]
  decide
example (l : Launch P) : ∃ s p v, Fire l (hm 1) (Publication.poll 0 0) s p v :=
  (Publication.poll_enabled_iff l _ _ _ 1 (by simp [hm])).2 rfl

example (l : Launch P) : ¬ HB l (Overlap.fragment id (.atomic .gpu .acquire)) (Overlap.dataCell 0) 0 6 :=
  Overlap.earlier_store_unordered l _ _


private def waiter := Publication.poll 0 0
private def hostLaunch : Launch Bool where
  program a := ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,
    fun done_ _ => if done_ then .finish else .emitGroup waiter [] (fun _ => Bool.true)⟩
  start a := if a = waiter.actor then some Bool.false else none
  symm _ := Bool.false
  reach := .ownRank
  gridRank _ := 5
  abstractInitial _ := 0
  roster _ := none
  cells := putCellWrites

/-- The last source SET actually fires on the zero ready word. A consumer
projection starting at the resulting physical memory then enters and fires its
own EQ comparison; the same comparison on the original memory cannot fire. -/
theorem committed_poll :
    let before := hm 0
    let word := Publication.word 0 "ready" 0
    let after := putCellWrites.put before.mem word (.of .nat 1)
    Fire hostLaunch before ⟨Overlap.worker 3,Publication.set 0 0,.noValue⟩ after [] none ∧
    (¬ ∃ s p v, Fire hostLaunch before waiter s p v) ∧
    ∃ f, Run hostLaunch (hostLaunch.initial after)
      [.agent waiter.actor,.agent waiter.actor] f ∧
      f.history = [.segment waiter.actor ∅ ∅,.issued waiter.actor waiter] := by
  dsimp only
  have set_ := Fire.bump (l := hostLaunch) (s := hm 0) (Overlap.worker 3)
    (⟨.word (Publication.word 0 "ready" 0),.set,1,.atomic .gpu .release⟩ : Bump)
    0 (by intro bad; contradiction)
  refine ⟨set_,?_,?_⟩
  · rw [waiter,Publication.poll_enabled_iff hostLaunch _ _ _ 0 (by simp [hm])]
    decide
  · let after := putCellWrites.put (hm 0).mem (Publication.word 0 "ready" 0) (.of .nat 1)
    let begin_ := hostLaunch.initial after
    let enter : Config Bool := {begin_ with
      history := [.segment waiter.actor ∅ ∅]
      pc := Function.update begin_.pc waiter.actor (some (.waiting waiter [] (fun _ => Bool.true)))}
    have enter_ : step hostLaunch begin_ (.agent waiter.actor) enter :=
      .segment (pc := Bool.false) (by simp [begin_,Launch.initial,hostLaunch]) rfl rfl (by simp [hostLaunch]) rfl
    obtain ⟨f,ran,history⟩ := Publication.fire_ready hostLaunch enter 0 0 (fun _ => Bool.true)
      (by simp [enter,waiter]) (by change ((putCellWrites.put _ _ _).cell _).readAs .nat = _; rw [putCellWrites.read_same]; rfl)
      (by simp [enter, Machine.trace, Occurrence.event?, InFlight, Transfer.pending])
    exact ⟨f,.cons enter_ ran,history⟩

#axiomsClean committed_poll

#axiomsClean producer
#axiomsClean completed
#print_trust_assumptions completed
end VeriTile.Tests.T08Overlap
