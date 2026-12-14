import bench.dist.tutorials.T03.Proofs.RoundOrder
import bench.dist.tutorials.T03.Proofs.HostRounds

namespace VeriTile.Tests.T03Overlap
open VeriTile VeriTile.Bench.T03 VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open RoundOrder RoundOrder.Act
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 1500000

def ab : Pair 2 1 := ⟨((0,0),(1,0)),by decide⟩
def ba : Pair 2 1 := ⟨((1,0),(0,0)),by decide⟩
def bytes : Source 2 1 4 := fun bank pe i => ⟨8*pe.1.val + bank%2*4 + i.val,by omega⟩
def s0 : Image 2 1 2 4 := initial fun _ _ => (0,fun _ => 0)

def overlap (k4 : Bool) : Image 2 1 2 4 :=
  [send 0 ab,publish 0 ab,send 0 ba,publish 0 ba,poll 0 ba,send 1 ab,publish 1 ab].foldl
    (update k4 bytes) s0

/-- A has observed B's call 0 before advancing. B has not yet polled A's
call 0, even though A's call 1 has delivered. -/
theorem reachable (k4 : Bool) : Runs k4 bytes s0 (overlap k4) := by
  have ab0 : issuer k4 ab = src ab := by cases k4 <;> rfl
  have ba0 : issuer k4 ba = src ba := by cases k4 <;> rfl
  refine .cons (a := send 0 ab) ?_ (.cons (a := publish 0 ab) ?_
    (.cons (a := send 0 ba) ?_ (.cons (a := publish 0 ba) ?_
    (.cons (a := poll 0 ba) ?_ (.cons (a := send 1 ab) ?_
    (.cons (a := publish 1 ab) ?_ (.nil _)))))))
  all_goals simp [Enabled,Needs,Prior,ab0,ba0,update,s0,initial,show ab ≠ ba by decide,
    show ba ≠ ab by decide,flagBank,count]
  simp [ab,ba,src,dst,issuer]

theorem observed (k4 : Bool) :
    poll 0 ab ∉ (overlap k4).done ∧
    Enabled k4 (overlap k4) (poll 0 ab) ∧
    ((overlap k4).slot 0 ab).1 = 12 ∧ ((overlap k4).slot 1 ab).1 = 13 ∧
    ((overlap k4).slot 0 ab).2 1 = 5 ∧ ((overlap k4).slot 1 ab).2 1 = 1 := by
  refine ⟨?_,?_,rfl,rfl,by cases k4 <;> rfl,by cases k4 <;> rfl⟩
  · simp [overlap, update, s0, initial, show ab ≠ ba by decide]
  · apply enabled_of_ready (invariant (reachable k4) (start ..))
    · simp [overlap, update, s0, initial, show ab ≠ ba by decide]
    · simp [Needs, Prior, overlap, update]

theorem finish (k4 : Bool) :
    ∃ t, Runs k4 bytes (overlap k4) t ∧ t.done = Finset.univ ∧
      ∀ (q : Fin 2) (d p : Fin 2) (i : Fin 4),
       (signedByte (read bytes t q d p i) : ℝ) =
         allGather (tensor (input bytes q)) d (finProdFinEquiv (p,i),()) := by
  have h := invariant (reachable k4) (start ..)
  obtain ⟨t,path,done⟩ := extend h
  refine ⟨t,path,done,fun q d p i => result path h done q ?_ d p i⟩
  intro u later eq
  unfold flagBank at eq
  omega

open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private traceAll from bench.dist.tutorials.T03.Proofs.Waiting
open Frontend.RegionHandoff
open HostRounds (bankName)

private def args (k4 : Bool) (q : Fin 2) (rank : Nat) :=
  { (typedArgs rank 1) with
    numRanks := 2
    threadCount := if k4 then 1024 else 128
    signalRegion := fun p => if p.region = bankName Bool.true (count q) ∧ p.offset < 2
      then some (.nvshmem Bool.true) else none }
private def receive (k4 : Bool) (q : Fin 2) :=
  { (args k4 q 1) with agent := Waiting.laneActor 1 0
                       wholeCta := Bool.false
                       handoffWords := some ⟨perCta,perCta_separated⟩ }
private def st (q : Fin 2) (rank : Nat) :=
  (((typedState 1).setReg "rank" .int [] (Tile.scalar (rank:Int))).setReg
    "signal_value" .int [] (Tile.scalar (count q:Int))).setReg
    "bytes_per_rank" .int [] (Tile.scalar 4)
private def kernel (k4 : Bool) (q : Fin 2) :=
  let buf := bankName Bool.false (11+q.val)
  let flag := bankName Bool.true (count q)
  if k4 then SourceCases.all_gather_push_2d_kernel buf flag 2 2
  else SourceCases.all_gather_push_1d_kernel buf flag 2

def flag (q : Fin 2) : Addr := ⟨.global 1, bankName Bool.true (count q),0⟩
def eqWait (q : Fin 2) : Emission :=
  ⟨Waiting.laneActor 1 0,.wait (.word (flag q)) .eq (count q) (.shmem .acquire),.noValue⟩
private def slice (q : Fin 2) (pe : Nat) : List Addr :=
  (List.range 4).map fun i => ⟨.global pe,bankName Bool.false (11+q.val),i⟩

/-- Actual signature-wrapped K3/K4 cuts, width four, two PEs on two
nodes. K4 uses NBI on this path, K3 uses the blocking variant. -/
theorem source (k4 : Bool) (q : Fin 2) :
    collectEvents (args k4 q 0) (kernel k4 q).start (st q 0) 4 =
      some [.initiate ⟨slice q 0,slice q 1,k4,
        some ⟨.word (flag q),.set,count q,.shmem .release⟩⟩] ∧
    (traceAll (receive k4 q) (kernel k4 q).start (st q 1) 8).bind (·[1]?) =
      some (.mk (eqWait q).event none) := by
  cases k4 <;> fin_cases q <;> exact ⟨by rfl', by rfl'⟩

/-- An S4 machine fragment at the delayed PE. Collapsing the signal banks
aliases the later publication to the old word. No device step is claimed
to read an in-flight transfer. -/
def words (k4 single : Bool) : Machine :=
  { mem := { DistState.single default with
             numRanks := 2
             cell := fun a =>
               let b := if single || a = flag 1 then 1 else 0
               .of .nat ((overlap k4).slot b ab).1 } }

theorem delayed_wait {P : Type} (l : Launch P) (k4 : Bool) :
    Fire l (words k4 Bool.false) (eqWait 0) (words k4 Bool.false).mem []
      (some (.of .nat 12)) := by
  apply Fire.wait (Waiting.laneActor 1 0) (.word (flag 0)) .eq 12 (.shmem .acquire) 12 _ rfl
  change some (((overlap k4).slot 0 ab).1) = some 12
  rw [(observed k4).2.2.1]

theorem single_bank_blocks {P : Type} (l : Launch P) (k4 : Bool) {m p v} :
    ¬ Fire l (words k4 Bool.true) (eqWait 0) m p v := by
  intro step
  cases step with
  | wait _ _ _ _ _ old read enabled =>
    change some (((overlap k4).slot 1 ab).1) = some old at read
    change old = 12 at enabled
    rw [(observed k4).2.2.2.1,enabled] at read
    contradiction

/-- Non-square K4 geometry. The inverse routing theorem selects PID 4 at
PE 0 to relay PE 3's three bytes to PE 1, via its thread-zero wait and
phase join. This checks the CTA event cut, not a complete CTA execution. -/
theorem relay :
    let p : Pair 2 3 := ⟨((1,0),(0,1)),by decide⟩
    let args6 := { (typedArgs 0 4) with numRanks := 6, threadCount := 1024 }
    let s := (typedState 4).setReg "bytes_per_rank" .int [] (Tile.scalar 3)
    let body := SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 6
    let c : Cta := ⟨0,[4]⟩
    finProdFinEquiv (issuer Bool.true p) = 0 ∧
    finProdFinEquiv ((src p).1,(dst p).2) = 4 ∧
    collectEvents args6 body.start s 6 =
      some [.wait (.word (signalAt 0 3)) .eq 11 (.shmem .acquire),
            .bump ⟨.phase c 0,.add,1,.atomic .cta .release⟩,
            .wait (.phase c 0) .ge 1 (.atomic .cta .acquire),
            .initiate ⟨[byteAt 0 9,byteAt 0 10,byteAt 0 11],
              [byteAt 1 9,byteAt 1 10,byteAt 1 11],Bool.false,
              some ⟨.word (signalAt 1 3),.set,11,.shmem .release⟩⟩] := by
  exact ⟨rfl,rfl,by rfl'⟩

/-- Enable both direct and indirect routes across the 15 timed calls
without treating the 2-PE witness as the general progress argument. -/
theorem timed (k4 : Bool) (x : Source 2 3 3) (old)
    (s : Image 2 3 15 3) (r : Runs k4 x (initial old) s) :
    ∃ t, Runs k4 x s t ∧ t.done = Finset.univ ∧
      ∀ (d p : Fin 6) (i : Fin 3),
       (signedByte (read x t 14 d p i) : ℝ) =
         allGather (tensor (input x (14 : Fin 15))) d (finProdFinEquiv (p,i),()) := by
  have h := invariant r (start ..)
  obtain ⟨t,path,done⟩ := extend h
  refine ⟨t,path,done,fun d p i => result path h done 14 ?_ d p i⟩
  intro u later
  change 14 < u.val at later
  omega

/-- Both self CTAs poll peer `p` at thread index `p`. These indices
are all representable exactly when the width covers the world. -/
def WaitCoverage (world threads : Nat) :=
  ∀ d p : Fin world, d ≠ p → ∃ lane : Fin threads, lane.val = p.val

theorem wait_coverage_iff {world threads : Nat} (hw : 2 ≤ world) :
    WaitCoverage world threads ↔ world ≤ threads := by
  constructor
  · intro h
    let d : Fin world := ⟨0,by omega⟩
    let p : Fin world := ⟨world-1, by omega⟩
    obtain ⟨i,hi⟩ := h d p (by intro e; have := congrArg Fin.val e; simp [p,d] at this; omega)
    change i.val = world - 1 at hi
    omega
  · exact fun _ _ p _ => ⟨⟨p.val,by omega⟩,rfl⟩

/-- A real sender still addresses the first peer beyond the waiting
CTA's roster. Nobody at PE0 has that thread index. This rules out
using the all-peer polling premise at those sizes, without asserting
that a particular complete signed launch deadlocks. -/
theorem off_roster (k4 : Bool) :
    let n := if k4 then 1024 else 128
    let a := { (typedArgs n 0) with numRanks := n+1, threadCount := n }
    let s := (typedState 0).setReg "rank" .int [] (Tile.scalar (n:Int))
    let b := if k4 then SourceCases.all_gather_push_2d_kernel "buf" "flag" (n+1) (n+1)
      else SourceCases.all_gather_push_1d_kernel "buf" "flag" (n+1)
    ¬ WaitCoverage (n+1) n ∧
    collectEvents a b.start s 4 =
      some [.initiate ⟨[byteAt n (n*2), byteAt n (n*2+1)],
              [byteAt 0 (n*2), byteAt 0 (n*2+1)],k4,
              some ⟨.word (signalAt 0 n),.set,11,.shmem .release⟩⟩] := by
  cases k4 <;> refine ⟨?_,by rfl'⟩ <;> (intro h; rw [wait_coverage_iff (by decide)] at h; exact Nat.not_succ_le_self _ h)

#axiomsClean wait_coverage_iff
#axiomsClean off_roster

/-- Without fresh counters an EQ can match before any publication. -/
theorem dirty :
    let t : Image 2 1 2 4 := initial fun _ _ => (12,fun _ => 0)
    (t.slot (flagBank (0 : Fin 2)) ab).1 = 12 ∧ publish 0 ab ∉ t.done :=
  ⟨rfl,Finset.notMem_empty _⟩

#axiomsClean dirty
#axiomsClean reachable
#axiomsClean observed
#axiomsClean finish
#axiomsClean source
#axiomsClean delayed_wait
#axiomsClean single_bank_blocks
#axiomsClean relay
#axiomsClean timed
#print_trust_assumptions finish
#print_trust_assumptions timed

end
end VeriTile.Tests.T03Overlap
