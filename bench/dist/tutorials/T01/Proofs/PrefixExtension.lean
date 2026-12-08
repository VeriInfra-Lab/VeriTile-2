import bench.dist.tutorials.T01.Proofs.SlotCompletion

namespace VeriTile.Bench.T01.Fixed.SlotProtocol
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private preserved other_word from bench.dist.tutorials.T01.Proofs.SlotProtocol
open private liftSlot from bench.dist.tutorials.T01.Proofs.SlotCompletion

private theorem next_action {P} (l : Launch P) (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots)
    (s : DistState) (c : Cursors) (g : Nat) (inRange : g*32+p.val < inputItems)
    (missing : c.consumer < 3*(g+1)) (live : Represented d p (s,c)) :
    ∃ t k, EventStep l rd d p (s,c) (t,k) ∧ c.producer+c.consumer < k.producer+k.consumer := by
  obtain ⟨w,word,law⟩ := live
  change (s.cell (sig d p)).readAs .nat = some w at word
  have wait_ (a : Agent) (v : Nat) (eqn : w = v) :
      Fire l ⟨s,[],[]⟩ ⟨a,firstWait rd d p v,.noValue⟩ s [] (some (.of .nat v)) := by
    exact Fire.wait _ _ _ _ _ v (eqn ▸ word) (by cases rd <;> simp [waitCmp,Cmp.holds])
  have set_ (a : Agent) (v : Nat) :
      Fire l ⟨s,[],[]⟩ ⟨a,.bump ⟨.word (sig d p),.set,v,.atomic .sys .release⟩,.noValue⟩
        (l.cells.put s (sig d p) (.of .nat v)) [] none := .bump _ _ 0 (by intro e; cases e)
  change Ordered c w at law
  rcases law with ⟨_,gen,even⟩ | ⟨_,_,odd⟩
  · have mod := Nat.mod_lt c.producer (by decide : 0 < 3)
    by_cases zero : c.producer%3 = 0
    · exact ⟨_,_,.producerWait zero ⟨[],[],[],_,wait_ _ (2*(c.producer/3)) (by rw [gen]; exact even)⟩,by dsimp; omega⟩
    by_cases one : c.producer%3 = 1
    · obtain ⟨t,ok,_⟩ := Output.sendCell ((d.val+1)%2) d.val s (c.producer/3*32+p.val) 0
      exact ⟨_,_,.send one (by omega) ok,by dsimp; omega⟩
    · exact ⟨_,_,.publish (by omega) ⟨[],[],[],_,set_ _ _⟩,by dsimp; omega⟩
  · have mod := Nat.mod_lt c.consumer (by decide : 0 < 3)
    by_cases zero : c.consumer%3 = 0
    · exact ⟨_,_,.consumerWait zero ⟨[],[],[],_,wait_ _ _ odd⟩,by dsimp; omega⟩
    by_cases one : c.consumer%3 = 1
    · obtain ⟨t,ok,_⟩ := Output.receiveCell d.val s (c.consumer/3*32+p.val) 0
      exact ⟨_,_,.receive one (by omega) ok,by dsimp; omega⟩
    · exact ⟨_,_,.retire (by omega) ⟨[],[],[],_,set_ _ _⟩,by dsimp; omega⟩

/-- From any represented local phase before the target generation's retirement,
take real waiting, copy or publish actions until that source item is retired. -/
private theorem finish_slot {P} (l : Launch P) (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots)
    (g : Nat) (inRange : g*32+p.val < inputItems) (s : DistState) (c : Cursors)
    (live : Represented d p (s,c)) : ∃ t k,
    Relation.ReflTransGen (EventStep l rd d p) (s,c) (t,k) ∧ 3*(g+1) ≤ k.consumer := by
  by_cases done_ : 3*(g+1) ≤ c.consumer
  · exact ⟨s,c,.refl,done_⟩
  · obtain ⟨t,k,one,adv⟩ := next_action l rd d p s c g inRange (by omega) live
    have smaller : 6*(g+1)-(k.producer+k.consumer) < 6*(g+1)-(c.producer+c.consumer) := by
      obtain ⟨w,_,ord⟩ := live
      change Ordered c w at ord
      rcases ord with left|right <;> omega
    obtain ⟨f,z,after,doneZ⟩ := finish_slot l rd d p g inRange t k (preserved one live)
    exact ⟨f,z,(Relation.ReflTransGen.single one).trans after,doneZ⟩
termination_by 6*(g+1) - (c.producer+c.consumer)
decreasing_by assumption

private abbrev AllRepresented (x : DistState × Grid) :=
  ∀ (d : Fin 2) (p : Fin slots), Represented d p (x.1,x.2 (d,p.val))

private theorem grid_preserved {P l rd x y} (step_ : @GridStep P l rd x y) (inv : AllRepresented x) :
    AllRepresented y := by
  cases step_ with
  | atSlot d p act =>
    intro r pos
    by_cases eqn : (r,pos.val) = (d,p.val)
    · obtain ⟨rEq,pEq⟩ := Prod.mk.inj eqn
      subst r; have same := Fin.ext pEq; subst pos
      simp only [Function.update_self]; exact preserved act (inv d p)
    · simp only [Function.update_of_ne eqn]
      obtain ⟨w,read,ord⟩ := inv r pos
      exact ⟨w,(congrArg (fun v : MemCell => v.readAs .nat) (other_word act r pos eqn)).trans read,ord⟩

private theorem along {P l rd x y} (path : Relation.ReflTransGen (@GridStep P l rd) x y)
    (inv : AllRepresented x) : AllRepresented y := by
  induction path with
  | refl => exact inv
  | tail _ st ih => exact grid_preserved st ih

private theorem advances {P l rd x y} (path : Relation.ReflTransGen (@GridStep P l rd) x y)
    (key : Fin 2 × Nat) : (x.2 key).consumer ≤ (y.2 key).consumer := by
  induction path with
  | refl => exact le_rfl
  | tail _ st ih =>
    apply ih.trans
    cases st with
    | atSlot d p act =>
      by_cases eqn : key = (d,p.val)
      · subst key; simp only [Function.update_self]; cases act <;> simp
      · simp [Function.update_of_ne eqn]

private def Retired (item : Fin 2 × PayloadTrace.Item) (g : Grid) :=
  3 * (generation item.2+1) ≤ (g (PayloadTrace.key item.1 item.2)).consumer

private theorem finish_list {P} (l : Launch P) (rd : DL.WaitReading) (items : List (Fin 2 × PayloadTrace.Item))
    (x : DistState × Grid) (inv : AllRepresented x) : ∃ y,
      Relation.ReflTransGen (GridStep l rd) x y ∧ ∀ i ∈ items, Retired i y.2 := by
  induction items generalizing x with
  | nil => exact ⟨x,.refl,by simp⟩
  | cons item tail ih =>
    obtain ⟨⟨s,cs⟩,pre,rest⟩ := ih x inv
    have now := along pre inv
    let d := item.1
    let i := item.2
    let p : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0<slots)⟩
    have bound : generation i * 32 + p.val < inputItems := by
      have valid := i.isLt; dsimp [generation,p,slot,slots]; omega
    obtain ⟨t,k,path,done_⟩ := finish_slot l rd d p (generation i) bound s (cs (d,p.val)) (now d p)
    have lifted := liftSlot cs path
    rw [Function.update_eq_self] at lifted
    refine ⟨_,pre.trans lifted,?_⟩
    intro j mem
    rcases List.mem_cons.mp mem with rfl | old
    · change _ ≤ (Function.update cs (d,p.val) k (d,p.val)).consumer
      rwa [Function.update_self]
    · exact (rest j old).trans (advances lifted (PayloadTrace.key j.1 j.2))

/-- In the role-local projection, every finite interleaving from zeroed
physical slot words has a continuation that retires every source item on both
PEs and returns every input lane. The compiled S4 cursor refinement is a
separate obligation. -/
theorem extend_protocol_prefix {P} (l : Launch P) (rd : DL.WaitReading) (initial : DistState)
    (x : DistState × Grid)
    (zero : ∀ (d : Fin 2) (p : Fin slots), (initial.cell (sig d p)).readAs .nat=some 0)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr d i k) = .real v)
    (pre : Relation.ReflTransGen (GridStep l rd) (initial,fun _ => ⟨0,0⟩) x) :
    ∃ y, Relation.ReflTransGen (GridStep l rd) x y ∧
      (∀ (d : Fin 2) (i : PayloadTrace.Item), 3*(generation i+1) ≤ (y.2 (PayloadTrace.key d i)).consumer) ∧
      OutputMatches 2 initial y.1 := by
  classical
  have inv : AllRepresented x := by
    induction pre with
    | refl => exact fun d p => ⟨0,zero d p,Or.inl (by norm_num)⟩
    | tail _ st h => exact grid_preserved st h
  obtain ⟨y,more,all⟩ := finish_list l rd (Finset.univ : Finset (Fin 2 × PayloadTrace.Item)).toList x inv
  have done_ (d : Fin 2) (i : PayloadTrace.Item) := all (d,i) (by simp)
  refine ⟨y,more,done_,output_of_protocol l rd initial y.1 y.2 zero finiteInput (pre.trans more) ?_⟩
  intro d i
  exact (by omega : 3*generation i+2 ≤ 3*(generation i+1)) |>.trans (done_ d i)

/-- Reading a retired physical slot certifies each earlier output tile on that
slot, for either wait reading and any finite physical inputs. The prefix is
classified by the role-local protocol. -/
theorem output_at_retired_word {P} (l : Launch P) (rd : DL.WaitReading) (s t : DistState) (cs : Grid)
    (zero : ∀ (d : Fin 2) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, s.cell (PayloadTrace.inputAddr d i k) = .real v)
    (run : Relation.ReflTransGen (GridStep l rd) (s,fun _ => ⟨0,0⟩) (t,cs))
    (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane) {word : Nat}
    (read : (t.cell (sig d (slot i.val))).readAs .nat = some word)
    (retired : 2 * generation i + 2 ≤ word) :
    t.cell ⟨.global d.val,"output",i.val*tileWidth+k.val⟩ = s.cell (PayloadTrace.inputAddr d i k) := by
  let p : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  obtain ⟨w,physical,order⟩ := along run (fun r q => ⟨0,zero r q,Or.inl (by norm_num)⟩) d p
  have eqn : w = word := Option.some.inj (physical.symm.trans read)
  subst w
  apply output_at_prefix l rd s t cs zero finiteInput run d i k
  change Ordered (cs (PayloadTrace.key d i)) word at order
  rcases order with even | odd <;> omega

/-- A complete physical signal table certifies every output cell on both PEs
for any role-local `GridStep` path (with any `Launch` parameter). Slots 0–8 retire 64 generations and slots
9–31 retire 63. The caller observes the table without inspecting role cursors.
The refinement of the fixed T01 host launch (`hostLaunch rd physicalWriter`) into `GridStep` and terminal table from `Complete`
are proved separately in `WholeBridge.lean`. -/
theorem output_of_terminal_words {P} (l : Launch P) (rd : DL.WaitReading) (s t : DistState) (cs : Grid)
    (zero : ∀ (d : Fin 2) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, s.cell (PayloadTrace.inputAddr d i k) = .real v)
    (run : Relation.ReflTransGen (GridStep l rd) (s,fun _ => ⟨0,0⟩) (t,cs))
    (words : ∀ (d : Fin 2) (p : Fin slots),
      (t.cell (sig d p)).readAs .nat = some (if p.val < 9 then 128 else 126)) :
    OutputMatches 2 s t := by
  intro d i k
  let p : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  apply output_at_retired_word l rd s t cs zero finiteInput run d i k (words d p)
  have bound : i.val < 2025 := i.isLt
  change 2 * (i.val / 32) + 2 ≤ (if i.val % 32 < 9 then 128 else 126)
  split <;> omega

#print_trust_assumptions output_at_retired_word
#axiomsClean output_at_retired_word
#print_trust_assumptions output_of_terminal_words
#axiomsClean output_of_terminal_words
#print_trust_assumptions extend_protocol_prefix
#axiomsClean extend_protocol_prefix
end VeriTile.Bench.T01.Fixed.SlotProtocol
