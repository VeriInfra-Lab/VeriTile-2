import bench.dist.tutorials.T01.Proofs.Execution

/-! Projected T01 signal turns for any launch. The word rules use its cell writer.
They do not query its programs or advance its source cursors. The initialized
clients begin the projection at a state reached in a separate source run. -/
namespace VeriTile.Bench.T01.Fixed.Generations
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

/-- Ordinal 2i is the producer's turn for item i; 2i+1 is the consumer's turn. -/
def threshold (k : Nat) := emptyWord (k / 2) + k % 2
def position (k : Nat) := slot (k / 2)
def signal (dst pos : Nat) : Addr := ⟨.global dst, "signal", pos⟩

/-- With two PEs, the previous PE sends to dst; the consumer runs on dst. -/
def actor (dst : Fin 2) (k : Nat) : Agent :=
  if k % 2 = 0 then .cta ⟨(dst.val+1)%2,[(k/2)%producers]⟩
  else .cta ⟨dst.val,[producers + (k/2)%consumers]⟩

def Passed (word : Nat → Nat) (k : Nat) : Prop := threshold k < word (position k)
def Prefix (word : Nat → Nat) (n : Nat) : Prop := ∀ k < n, Passed word k

/-- Every earlier turn on this physical slot has a weakly smaller threshold. -/
theorem slot_order {a b : Nat} (le : a ≤ b) (same : position a = position b) :
    threshold a ≤ threshold b := by
  simp [position,slot,slots] at same
  simp [threshold,emptyWord,generation,slots]
  omega

/-- The first unpassed turn has an exact physical word value. For a producer
past the first generation the earlier turn is the previous retire on the same
slot (63 ordinals earlier); a consumer uses the immediately previous publish. -/
theorem exact_at_frontier (word : Nat → Nat) (k : Nat) (pre : Prefix word k)
    (pending : ¬ Passed word k) : word (position k) = threshold k := by
  have upper : word (position k) ≤ threshold k := Nat.le_of_not_gt pending
  apply Nat.le_antisymm upper
  by_cases odd : k % 2 = 1
  · have old := pre (k-1) (by omega)
    have same : position (k-1) = position k := by simp [position,slot,slots]; omega
    have plus : threshold (k-1) + 1 = threshold k := by simp [threshold,emptyWord,generation,slots]; omega
    unfold Passed at old; rw [same] at old; omega
  · by_cases first : k < 64
    · have zero : threshold k = 0 := by simp [threshold,emptyWord,generation,slots]; omega
      simp [zero]
    · have old := pre (k-63) (by omega)
      have same : position (k-63) = position k := by simp [position,slot,slots]; omega
      have plus : threshold (k-63) + 1 = threshold k := by simp [threshold,emptyWord,generation,slots]; omega
      unfold Passed at old; rw [same] at old; omega

private theorem extended {word : Nat → Nat} {k : Nat} (pre : Prefix word k) :
    Prefix (Function.update word (position k) (threshold k + 1)) (k+1) := by
  intro t lt
  unfold Passed
  by_cases same : position t = position k
  · rw [same,Function.update_self]
    exact Nat.lt_succ_of_le (slot_order (by omega) same)
  · rw [Function.update_of_ne same]
    have diff : t ≠ k := fun eqn => same (congrArg position eqn)
    exact pre t (by omega)

def Represents (dst : Fin 2) (m : Machine) (word : Nat → Nat) : Prop :=
  ∀ p < slots, (m.mem.cell (signal dst p)).readAs .nat = some (word p)

def waitAt (r : DL.WaitReading) (dst : Fin 2) (k : Nat) : Emission :=
  ⟨actor dst k, firstWait r dst (position k) (threshold k), .noValue⟩
def setAt (dst : Fin 2) (k : Nat) : Emission :=
  ⟨actor dst k, .bump ⟨.word (signal dst (position k)),.set,threshold k + 1,.atomic .sys .release⟩, .noValue⟩

/-- Signal-only projection of one source turn into two S4 fires. It records the
physical SET and its frame. Source segments, barriers and cursor advancement
between the two events are separate S4 run obligations. -/
def Turn {P} (l : Launch P) (r : DL.WaitReading) (dst : Fin 2) (k : Nat) (m n : Machine) : Prop :=
  let wait := waitAt r dst k
  let issued := {m with history := m.history ++ [.issued (actor dst k) wait]}
  Fire l m wait m.mem m.pending (some (.of .nat (threshold k))) ∧
  Fire l issued (setAt dst k) n.mem n.pending none ∧
  n.history = issued.history ++ [.issued (actor dst k) (setAt dst k)] ∧
  (if k % 2 = 0 then (actor dst k).rankOf ≠ dst.val else (actor dst k).rankOf = dst.val)

private theorem sourceTurn {P} (l : Launch P) (r : DL.WaitReading) (dst : Fin 2)
    (m : Machine) {word : Nat → Nat} {k : Nat} (represented : Represents dst m word)
    (pre : Prefix word k) (pending : ¬ Passed word k) :
    ∃ n, Turn l r dst k m n ∧
      Represents dst n (Function.update word (position k) (threshold k+1)) := by
  let p := signal dst (position k)
  let mem := l.cells.put m.mem p (.of .nat (threshold k+1))
  let h := m.history ++ [.issued (actor dst k) (waitAt r dst k)]
  let n : Machine := ⟨mem,h ++ [.issued (actor dst k) (setAt dst k)],m.pending⟩
  refine ⟨n, ⟨?_, ?_, rfl, ?_⟩, ?_⟩
  · apply Fire.wait _ _ _ _ _ (threshold k)
    · change (m.mem.cell (signal dst (position k))).readAs .nat = some (threshold k)
      exact (represented (position k) (Nat.mod_lt _ (by decide : 0 < slots))).trans
        (congrArg some (exact_at_frontier word k pre pending))
    · cases r <;> simp [waitCmp,Cmp.holds]
  · exact .bump _ _ 0 (fun h => by cases h)
  · fin_cases dst <;> by_cases even : k % 2 = 0 <;> simp [actor, even, Agent.rankOf]
  · intro i hi
    by_cases same : i = position k
    · subst i; rw [Function.update_self]; change (l.cells.put m.mem p _ |>.cell p).readAs .nat = _
      rw [l.cells.read_same]; rfl
    · rw [Function.update_of_ne same]
      change ((l.cells.put m.mem p _).cell (signal dst i)).readAs .nat = _
      rw [l.cells.read_other]; exact represented i hi
      intro addr; exact same (congrArg Addr.offset addr)

/-- From any physical, natural-valued signal snapshot, both EQ and GE have a
finite sequence of S4 wait/SET firings that passes every outstanding turn on
this destination PE. The result concerns the signal projection of the launch. -/
theorem complete_projected_words {P} (l : Launch P) (r : DL.WaitReading) (dst : Fin 2) (m : Machine)
    (word : Nat → Nat) (represented : Represents dst m word) :
    ∃ n next, Relation.ReflTransGen (fun a b => ∃ k < 2*inputItems, Turn l r dst k a b) m n ∧
      Represents dst n next ∧ Prefix next (2*inputItems) := by
  let rel := fun a b => ∃ k < 2*inputItems, Turn l r dst k a b
  suffices iter : ∀ fuel k, k+fuel = 2*inputItems → ∀ m word, Represents dst m word → Prefix word k →
      ∃ n next, Relation.ReflTransGen rel m n ∧ Represents dst n next ∧ Prefix next (2*inputItems) from
    iter (2*inputItems) 0 (Nat.zero_add _) m word represented (by intro t ht; omega)
  intro fuel
  induction fuel with
  | zero =>
    intro k hk m word rep pre
    exact ⟨m,word,.refl,rep,by simpa [← hk] using pre⟩
  | succ fuel ih =>
    intro k hk m word rep pre
    have bound : k < 2*inputItems := by omega
    by_cases passed : Passed word k
    · apply ih (k+1) (by omega) m word rep
      intro t ht
      by_cases atEnd : t=k
      · simpa [atEnd] using passed
      · exact pre t (by omega)
    · obtain ⟨mid,fire,rep'⟩ := sourceTurn l r dst m rep pre passed
      obtain ⟨n,w,rest,repN,done_⟩ := ih (k+1) (by omega) mid _ rep' (extended pre)
      exact ⟨n,w,Relation.ReflTransGen.head (show rel m mid from ⟨k,bound,fire⟩) rest,repN,done_⟩

/-- A predecessor on the same producer or consumer CTA is necessarily in the
already passed ordinal prefix. These are the actual 16- and four-item strides. -/
theorem previous_actor_turn (dst : Fin 2) (word : Nat → Nat) {k : Nat}
    (pre : Prefix word k) :
    (k % 2 = 0 → 32 ≤ k → actor dst (k-32) = actor dst k ∧ Passed word (k-32)) ∧
    (k % 2 = 1 → 8 ≤ k → actor dst (k-8) = actor dst k ∧ Passed word (k-8)) := by
  constructor
  · intro even enough
    refine ⟨?_,pre _ (by omega)⟩
    have parity : (k-32)%2 = 0 := by omega
    have owner : (k-32)/2%producers = k/2%producers := by unfold producers; omega
    simp only [actor,even,parity,if_true,owner]
  · intro odd enough
    refine ⟨?_,pre _ (by omega)⟩
    have parity : (k-8)%2 ≠ 0 := by omega
    have owner : (k-8)/2%consumers = k/2%consumers := by unfold consumers; omega
    simp [actor,odd,parity,owner]

/-- Choose the least unfinished turn from the observed physical words on one
destination PE. No cursor, all-prefix progress or output-correctness premise
is used to discharge the signed S4 wait guard. -/
theorem next_projected_turn_or_done {P} (l : Launch P) (r : DL.WaitReading) (dst : Fin 2)
    (m : Machine) (word : Nat → Nat) (rep : Represents dst m word) :
    Prefix word (2*inputItems) ∨ ∃ k < 2*inputItems, Prefix word k ∧ ¬ Passed word k ∧
      word (position k) = threshold k ∧ ∃ n, Turn l r dst k m n ∧
        Represents dst n (Function.update word (position k) (threshold k+1)) := by
  classical
  by_cases all : Prefix word (2*inputItems)
  · exact .inl all
  · right
    have missing : ∃ k, k < 2*inputItems ∧ ¬ Passed word k := by
      by_contra! none
      exact all none
    let k := Nat.find missing
    obtain ⟨bound,unfinished⟩ := Nat.find_spec missing
    have pre : Prefix word k := by
      intro j earlier
      by_contra unsettled
      exact Nat.find_min missing earlier ⟨lt_trans earlier bound,unsettled⟩
    exact ⟨k,bound,pre,unfinished,exact_at_frontier word k pre unfinished,sourceTurn l r dst m rep pre unfinished⟩

/-- Slot eight's 64th use has two different real CTAs. The producer on PE
zero waits at 126 and the consumer on PE one waits at 127. -/
theorem last_reuse :
    position 4048 = 8 ∧ position 4049 = 8 ∧ threshold 4048 = 126 ∧ threshold 4049 = 127 ∧
    actor 1 4048 = .cta ⟨0,[8]⟩ ∧ actor 1 4049 = .cta ⟨1,[16]⟩ := by decide

/-- Physical snapshot immediately before the last item's two word milestones.
Slots below eight have completed 64 uses; the remaining slots have completed 63. -/
private def lateValue (p : Nat) := if p < 8 then 128 else 126
private noncomputable def lateMachine : Machine :=
  ⟨{ DistState.single default with numRanks := 2, cell := fun p =>
      match p.region.name, p.space with
      | "signal", .global 1 => .of .nat (lateValue p.offset)
      | _, _ => .of .fp32 (some (0 : ℝ)) }, [], []⟩

/-- On the concrete last-generation snapshot, the producer's S4 EQ or GE wait
and release SET advance 126 to 127, followed by the consumer's S4 wait and SET
to 128 on PE one's slot eight. This exhibits real fires, projected to the
signal operations; it supplies no intervening full-grid cursor steps. -/
theorem final_two_turns {P} (l : Launch P) (r : DL.WaitReading) :
    ∃ mid final, Turn l r 1 4048 lateMachine mid ∧ Turn l r 1 4049 mid final ∧
      (final.mem.cell (signal 1 8)).readAs .nat = some 128 := by
  have rep : Represents 1 lateMachine lateValue := by intro pos hp; rfl
  have pre : Prefix lateValue 4048 := by
    intro t ht
    simp [Passed,threshold,emptyWord,generation,position,slot,slots,lateValue]
    split <;> omega
  have pend : ¬ Passed lateValue 4048 := by change ¬126 < 126; decide
  obtain ⟨mid,first,repMid⟩ := sourceTurn l r 1 _ rep pre pend
  have preMid := extended pre
  have pendMid : ¬ Passed (Function.update lateValue (position 4048) (threshold 4048+1)) 4049 := by change ¬127 < 127; decide
  obtain ⟨final,second,repFinal⟩ := sourceTurn l r 1 mid repMid preMid pendMid
  refine ⟨mid,final,first,second,?_⟩
  exact repFinal 8 (by decide)

/-- The projected natural counts of the actual initialized two-rank launch satisfy
the physical-word representation on both destination ranks. -/
theorem initialized_grid (r : DL.WaitReading) (w : CellWrites) (dst : Fin 2) :
    let l := Execution.hostLaunch r w
    ∃ n next, Relation.ReflTransGen (fun a b => ∃ k < 2*inputItems, Turn l r dst k a b)
        (l.initial Execution.hostState).toMachine n ∧
      Represents dst n next ∧ Prefix next (2*inputItems) := by
  apply complete_projected_words _ _ _ _ (fun _ => 0)
  intro pos hp
  rfl

/-- A source state that preserved the initial signal cells admits the full
signal projection, for either reading and either destination rank. -/
theorem complete_after_cell_frame (r : DL.WaitReading) (w : CellWrites) (dst : Fin 2)
    (f : Config Cursor) (same : ∀ p, f.mem.cell p = Execution.hostState.cell p) :
    let l := Execution.hostLaunch r w
    ∃ n next, Relation.ReflTransGen (fun a b => ∃ k < 2*inputItems, Turn l r dst k a b)
        f.toMachine n ∧ Represents dst n next ∧ Prefix next (2*inputItems) := by
  apply complete_projected_words _ _ _ _ (fun _ => 0)
  intro pos hp
  rw [same]
  rfl

/-- The real producer wait fires in a two-step source run. Its resulting
machine is the starting point for a projected sequence that discharges all
4,050 word turns on the peer. Its first projected turn reads zero again;
the projection proves the signal snapshot can complete. Source cursor steps
from the producer's first wait to its SET remain a separate obligation. -/
theorem after_source_wait (r : DL.WaitReading) (w : CellWrites) :
    let l := Execution.hostLaunch r w
    ∃ f n next, Run l (l.initial Execution.hostState)
        [.agent Execution.producer0, .agent Execution.producer0] f ∧
      f.trace = [(Execution.producer0, firstWait r 1 0 0)] ∧
      Relation.ReflTransGen (fun a b => ∃ k < 2*inputItems, Turn l r 1 k a b) f.toMachine n ∧
      Represents 1 n next ∧ Prefix next (2*inputItems) := by
  obtain ⟨f,run,trace,frame,_⟩ := Execution.producer_first_wait_run r w
  obtain ⟨n,next,projected,rep,done_⟩ := complete_after_cell_frame r w 1 f frame
  exact ⟨f,n,next,run,trace,projected,rep,done_⟩

/-- Nine slots receive a 64th item; the remaining 23 slots stop at 63.
Each item contributes a publish and retire. -/
def terminalValue (p : Nat) := if p < inputItems % slots then 128 else 126

private theorem writeMem {P} {l : Launch P} {m : Machine} {dst : Fin 2} {k : Nat}
    {s : DistState} {pending : List Outstanding} (f : Fire l m (setAt dst k) s pending none) :
    s = l.cells.put m.mem (signal dst (position k)) (.of .nat (threshold k+1)) := by
  cases f
  rfl

private def Bounded (dst : Fin 2) (m : Machine) :=
  ∀ pos < slots, ∃ v ≤ terminalValue pos, (m.mem.cell (signal dst pos)).readAs .nat = some v

private theorem preserve_bound {P} {l : Launch P} {r : DL.WaitReading} {dst : Fin 2}
    {m n : Machine} (bound : Bounded dst m)
    (step : ∃ k < 2*inputItems, Turn l r dst k m n) : Bounded dst n := by
  obtain ⟨k,lim,_,fire,_⟩ := step
  have write := writeMem fire
  intro pos atSlot
  by_cases same : pos = position k
  · subst pos
    refine ⟨threshold k+1, ?_, ?_⟩
    · simp [inputItems] at lim
      simp [terminalValue,inputItems,slots,position,slot,threshold,emptyWord,generation]
      split <;> omega
    · rw [write,l.cells.read_same]; rfl
  · obtain ⟨v,hv,read⟩ := bound pos atSlot
    refine ⟨v,hv,?_⟩
    rw [write,l.cells.read_other]; exact read
    intro addr
    exact same (congrArg Addr.offset addr)

private theorem lower_done {word : Nat → Nat} (passed : Prefix word (2*inputItems))
    {pos : Nat} (here : pos < slots) : terminalValue pos ≤ word pos := by
  change pos < 32 at here
  by_cases extra : pos < 9
  · let k := 2*(pos+63*32)+1
    have h := passed k (by dsimp [k,inputItems]; omega)
    have place : position k = pos := by simp [position,slot,slots,k]; omega
    have count : threshold k = 127 := by simp [threshold,emptyWord,generation,slots,k]; omega
    unfold Passed at h; rw [place,count] at h
    simpa [terminalValue,inputItems,slots,extra] using h
  · let k := 2*(pos+62*32)+1
    have h := passed k (by dsimp [k,inputItems]; omega)
    have place : position k = pos := by simp [position,slot,slots,k]; omega
    have count : threshold k = 125 := by simp [threshold,emptyWord,generation,slots,k]; omega
    unfold Passed at h; rw [place,count] at h
    simpa [terminalValue,inputItems,slots,extra] using h

/-- From the actual post-wait snapshot, all 32 terminal physical words in the
peer's projected completion have their exact source counts: 128 for slots
0–8 and 126 for slots 9–31. -/
theorem exact_projected_peer_words (r : DL.WaitReading) (w : CellWrites) :
    let l := Execution.hostLaunch r w
    ∃ f n, Run l (l.initial Execution.hostState) [.agent Execution.producer0,.agent Execution.producer0] f ∧
      f.trace = [(Execution.producer0, firstWait r 1 0 0)] ∧
      Relation.ReflTransGen (fun a b => ∃ k < 2*inputItems, Turn l r 1 k a b) f.toMachine n ∧
      ∀ pos < slots, (n.mem.cell (signal 1 pos)).readAs .nat = some (terminalValue pos) := by
  obtain ⟨f,run,trace,frame,_⟩ := Execution.producer_first_wait_run r w
  obtain ⟨n,next,steps,rep,passed⟩ := complete_after_cell_frame r w 1 f frame
  have startBound : Bounded 1 f.toMachine := by
    intro pos hpos
    refine ⟨0,Nat.zero_le _,?_⟩
    rw [frame]; rfl
  have endBound : Bounded 1 n := by
    clear rep
    induction steps with
    | refl => exact startBound
    | tail _ step ih => exact preserve_bound ih step
  refine ⟨f,n,run,trace,steps,?_⟩
  intro pos hpos
  obtain ⟨v,hi,read⟩ := endBound pos hpos
  have same := Option.some.inj (read.symm.trans (rep pos hpos))
  have lower := lower_done passed hpos
  have eqv : v = terminalValue pos := by omega
  simpa [eqv] using read

#axiomsClean exact_projected_peer_words
#axiomsClean complete_after_cell_frame
#axiomsClean after_source_wait
#axiomsClean initialized_grid
#axiomsClean final_two_turns
#axiomsClean previous_actor_turn
#axiomsClean next_projected_turn_or_done
#axiomsClean last_reuse

#axiomsClean slot_order
#axiomsClean exact_at_frontier
#axiomsClean complete_projected_words
end VeriTile.Bench.T01.Fixed.Generations
