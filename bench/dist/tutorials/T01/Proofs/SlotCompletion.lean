import bench.dist.tutorials.T01.Proofs.SlotProtocol

namespace VeriTile.Bench.T01.Fixed.SlotProtocol
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private other_word from bench.dist.tutorials.T01.Proofs.SlotProtocol
open private scan passed nextCount from bench.dist.tutorials.T01.Correct

def bothAt (g : Nat) : Cursors := ⟨3*g,3*g⟩

/-- Execute one actual wait/copy/SET for each role on the same physical slot.
All other signal cells are framed throughout, including cells on the other PE. -/
theorem one_generation {P} (l : Launch P) (rd : DL.WaitReading) (dst : Fin 2) (pos : Fin slots)
    (g : Nat) (s : DistState) (bound : g*32+pos.val < inputItems)
    (word : (s.cell (sig dst pos)).readAs .nat=some (2*g)) :
    ∃ t, Relation.ReflTransGen (EventStep l rd dst pos) (s,bothAt g) (t,bothAt (g+1)) ∧
      (t.cell (sig dst pos)).readAs .nat=some (2*g+2) ∧
      ∀ (d : Fin 2) (p : Nat), (d,p)≠(dst,pos.val) → t.cell (sig d p)=s.cell (sig d p) := by
  let emit := EventStep l rd dst pos
  let a := Agent.cta ⟨(dst.val+1)%2,[pos.val%16]⟩
  let b := Agent.cta ⟨dst.val,[16+pos.val%4]⟩
  let addr := sig dst pos
  have wait_ (c : Agent) (σ : DistState) (v : Nat) (valid : (σ.cell addr).readAs .nat=some v) :
      Fire l ⟨σ,[],[]⟩ ⟨c,firstWait rd dst pos v,.noValue⟩ σ [] (some (.of .nat v)) := by
    apply Fire.wait _ _ _ _ _ v
    · exact valid
    · cases rd <;> simp [waitCmp,Cmp.holds]
  have write_ (c : Agent) (σ : DistState) (v : Nat) :
      Fire l ⟨σ,[],[]⟩ ⟨c,.bump ⟨.word addr,.set,v,.atomic .sys .release⟩,.noValue⟩
        (l.cells.put σ addr (.of .nat v)) [] none := .bump _ _ 0 (by intro eq; cases eq)
  obtain ⟨m,push,_⟩ := Output.sendCell ((dst.val+1)%2) dst.val s (g*32+pos.val) 0
  let publishedState := l.cells.put m addr (.of .nat (2*g+1))
  obtain ⟨t,pop,_⟩ := Output.receiveCell dst.val publishedState (g*32+pos.val) 0
  let empty := l.cells.put t addr (.of .nat (2*g+2))
  have exact0 : 3*g/3=g := by omega
  have exact1 : (3*g+1)/3=g := by omega
  have exact2 : (3*g+2)/3=g := by omega
  have start : emit (s,bothAt g) (s,⟨3*g+1,3*g⟩) := by
    apply EventStep.producerWait (by dsimp [bothAt]; omega)
    refine ⟨[],[],[],some (.of .nat (2*g)),?_⟩
    simpa [bothAt,exact0] using wait_ a s (2*g) word
  have send : emit (s,⟨3*g+1,3*g⟩) (m,⟨3*g+2,3*g⟩) := by
    apply EventStep.send (by dsimp; omega)
    · simpa only [exact1] using bound
    · simpa only [exact1] using push
  have pub : emit (m,⟨3*g+2,3*g⟩) (publishedState,⟨3*g+3,3*g⟩) := by
    apply EventStep.publish (by dsimp; omega)
    refine ⟨[],[],[],none,?_⟩
    simpa only [exact2] using write_ a m (2*g+1)
  have fullWord : (publishedState.cell addr).readAs .nat=some (2*g+1) := by
    dsimp only [publishedState]; rw [l.cells.read_same]; rfl
  have acquired : emit (publishedState,⟨3*g+3,3*g⟩) (publishedState,⟨3*g+3,3*g+1⟩) := by
    apply EventStep.consumerWait (by dsimp; omega)
    refine ⟨[],[],[],some (.of .nat (2*g+1)),?_⟩
    simpa only [exact0] using wait_ b publishedState (2*g+1) fullWord
  have receive_ : emit (publishedState,⟨3*g+3,3*g+1⟩) (t,⟨3*g+3,3*g+2⟩) := by
    apply EventStep.receive (by dsimp; omega)
    · simpa only [exact1] using bound
    · simpa only [exact1] using pop
  have retired : emit (t,⟨3*g+3,3*g+2⟩) (empty,⟨3*g+3,3*g+3⟩) := by
    apply EventStep.retire (by dsimp; omega)
    refine ⟨[],[],[],none,?_⟩
    simpa only [exact2] using write_ b t (2*g+2)
  have path := (((((Relation.ReflTransGen.single start).tail send).tail pub).tail acquired).tail receive_).tail retired
  refine ⟨empty,?_,?_,?_⟩
  · simpa [bothAt,Nat.mul_add] using path
  · dsimp only [empty]; rw [l.cells.read_same]; rfl
  · intro d p diff
    exact (other_word retired d p diff).trans ((other_word receive_ d p diff).trans
      ((other_word pub d p diff).trans (other_word send d p diff)))

#axiomsClean one_generation

private def roleCounts (words : PayloadTrace.Turns 2) : Grid := fun p => bothAt (words p / 2)

private def PhysicalCounts (s : DistState) (words : PayloadTrace.Turns 2) : Prop :=
  ∀ (d : Fin 2) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some (words (d,p.val))

private theorem roleUpdate (words : PayloadTrace.Turns 2) (key : Fin 2 × Nat) (v : Nat) :
    Function.update (roleCounts words) key (bothAt (v/2)) = roleCounts (Function.update words key v) := by
  funext p
  by_cases eqn : p = key
  · subst p; simp [roleCounts]
  · simp [roleCounts,Function.update_of_ne eqn]

private theorem liftSlot {P} {l : Launch P} {rd : DL.WaitReading} {r : Fin 2} {p : Fin slots}
    {s t : DistState} {a b : Cursors} (grid : Grid)
    (path : Relation.ReflTransGen (EventStep l rd r p) (s,a) (t,b)) :
    Relation.ReflTransGen (GridStep l rd) (s,Function.update grid (r,p.val) a)
      (t,Function.update grid (r,p.val) b) := by
  apply Relation.ReflTransGen.lift (fun x : DistState × Cursors => (x.1,Function.update grid (r,p.val) x.2)) _ path
  intro x y step
  obtain ⟨m,c⟩ := x
  obtain ⟨n,d⟩ := y
  have lifted : GridStep l rd (m,Function.update grid (r,p.val) c)
      (n,Function.update (Function.update grid (r,p.val) c) (r,p.val) d) :=
    GridStep.atSlot r p (by rw [Function.update_self]; exact step)
  simpa only [Function.update_idem] using lifted

private theorem gridItem {P} (l : Launch P) (rd : DL.WaitReading) (r : Fin 2) (i : PayloadTrace.Item)
    (s : DistState) (signals : PhysicalCounts s (scan 2 r.val i.val)) :
    ∃ t, Relation.ReflTransGen (GridStep l rd) (s,roleCounts (scan 2 r.val i.val))
      (t,roleCounts (scan 2 r.val (i.val+1))) ∧ PhysicalCounts t (scan 2 r.val (i.val+1)) := by
  let pos : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  have turn : scan 2 r.val i.val (PayloadTrace.key r i) = 2*generation i := by
    simp [scan,PayloadTrace.key,slot,slots,passed,generation,Nat.mod_lt _ (by decide : 0 < 32)]; omega
  have bound : generation i * 32 + pos.val < inputItems := by
    have hi := i.isLt
    dsimp [pos,generation,slot,slots]
    omega
  obtain ⟨t,localSteps,newWord,others⟩ := one_generation l rd r pos (generation i) s bound
    ((signals r pos).trans (congrArg some turn))
  have start : roleCounts (scan 2 r.val i.val) (PayloadTrace.key r i) = bothAt (generation i) := by
    unfold roleCounts
    rw [turn]
    congr 1
    omega
  have path := liftSlot (roleCounts (scan 2 r.val i.val)) localSteps
  change Relation.ReflTransGen (GridStep l rd)
    (s,Function.update _ (PayloadTrace.key r i) (bothAt (generation i)))
    (t,Function.update _ (PayloadTrace.key r i) (bothAt (generation i + 1))) at path
  have half : (PayloadTrace.empty i + 2)/2 = generation i + 1 := by
    change (2*generation i+2)/2 = _
    omega
  rw [← start, Function.update_eq_self, ← half, roleUpdate, nextCount] at path
  refine ⟨t,path,?_⟩
  intro d p
  rw [← nextCount (n:=2) r i]
  by_cases same : (d,p.val) = PayloadTrace.key r i
  · change (d,p.val) = (r,pos.val) at same
    obtain ⟨re,he⟩ := Prod.mk.inj same
    subst d
    have pe := Fin.ext he
    subst p
    rw [show (r,pos.val) = PayloadTrace.key r i from rfl,Function.update_self]
    exact newWord
  · rw [Function.update_of_ne same,others d p same]
    exact signals d p

private theorem gridRank {P} (l : Launch P) (rd : DL.WaitReading) (r : Fin 2) (i : Nat)
    (bound : i ≤ inputItems) (s : DistState) (signals : PhysicalCounts s (scan 2 r.val 0)) :
    ∃ t, Relation.ReflTransGen (GridStep l rd) (s,roleCounts (scan 2 r.val 0))
      (t,roleCounts (scan 2 r.val i)) ∧ PhysicalCounts t (scan 2 r.val i) := by
  induction i with
  | zero => exact ⟨s,.refl,signals⟩
  | succ i ih =>
    obtain ⟨mid,pre,midWords⟩ := ih (by omega)
    obtain ⟨t,last,finalWords⟩ := gridItem l rd r ⟨i,by omega⟩ mid midWords
    exact ⟨t,pre.trans last,finalWords⟩

/-- A complete protocol execution exists for each wait reading and every initially
zero set of physical slot words. Both PEs process all 2025 items. The nine low
slots are reused 64 times and the remaining slots 63 times. -/
theorem complete_protocol_witness {P} (l : Launch P) (rd : DL.WaitReading) (s : DistState)
    (zero : ∀ (d : Fin 2) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some 0) :
    ∃ t cs, Relation.ReflTransGen (GridStep l rd) (s,fun _ => ⟨0,0⟩) (t,cs) ∧
      (∀ (d : Fin 2) (i : PayloadTrace.Item), 3*generation i+2 ≤ (cs (PayloadTrace.key d i)).consumer) ∧
      ∀ (d : Fin 2) (p : Fin slots), (t.cell (sig d p)).readAs .nat =
        some (if p.val < 9 then 128 else 126) := by
  have passedZero (p : Nat) : passed 0 p = 0 := by unfold passed; split <;> omega
  have reached (rank : Nat) (bound : rank ≤ 2) :
      ∃ t, Relation.ReflTransGen (GridStep l rd) (s,fun _ => ⟨0,0⟩) (t,roleCounts (scan 2 rank 0)) ∧
        PhysicalCounts t (scan 2 rank 0) := by
    induction rank with
    | zero =>
      have noWords : scan 2 0 0 = fun _ => 0 := by funext ⟨r,p⟩; simp [scan,passedZero]
      rw [noWords]
      have noRoles : roleCounts (fun _ => 0) = fun _ => ⟨0,0⟩ := by
        funext k; simp [roleCounts,bothAt]
      rw [noRoles]
      exact ⟨s,.refl,zero⟩
    | succ r ih =>
      obtain ⟨mid,pre,midWords⟩ := ih (by omega)
      obtain ⟨t,more,finalWords⟩ := gridRank l rd (⟨r,by omega⟩ : Fin 2) inputItems le_rfl mid midWords
      have next : scan 2 r inputItems = scan 2 (r+1) 0 := by
        funext ⟨d,p⟩
        simp only [scan,passedZero]
        split_ifs <;> first | rfl | exact (passedZero p).symm | omega
      exact ⟨t,next ▸ pre.trans more,next ▸ finalWords⟩
  obtain ⟨t,path,finalWords⟩ := reached 2 le_rfl
  refine ⟨t,_,path,?_,?_⟩
  · intro d i
    have bound := i.isLt
    simp [roleCounts,bothAt,scan,PayloadTrace.key,slot,slots,d.isLt,passed,generation,Nat.mod_lt _ (by decide : 0 < 32)]
    omega
  · intro d p
    rw [finalWords]
    have hp : p.val < 32 := p.isLt
    simp only [scan,d.isLt,↓reduceIte,passed,hp,inputItems]
    split <;> congr 1 <;> omega

#axiomsClean complete_protocol_witness
end VeriTile.Bench.T01.Fixed.SlotProtocol
