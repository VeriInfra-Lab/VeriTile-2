import bench.dist.tutorials.T01.Correct

/-! The T01 roles advance independently through wait, payload and release.
This projection uses word Fire and quoted payload execution; CTA-local
barriers and fences are represented only by their unchanged memory cells. -/
namespace VeriTile.Bench.T01.Fixed.SlotProtocol
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

/-- Each role's cursor counts three source operations on this slot per
generation: wait, payload, SET. Each counter advances independently. -/
structure Cursors where
  producer : Nat
  consumer : Nat
deriving DecidableEq

def copies (c : Cursors) := (c.producer+1)/3 + (c.consumer+1)/3

/-- In the alternation invariant the inactive role is at its next wait. -/
def Ordered (c : Cursors) (word : Nat) : Prop :=
  (c.consumer % 3 = 0 ∧ c.producer / 3 = c.consumer / 3 ∧ word = 2*(c.consumer/3)) ∨
  (c.producer % 3 = 0 ∧ c.producer / 3 = c.consumer / 3+1 ∧ word = 2*(c.consumer/3)+1)

private theorem enabled {r : DL.WaitReading} {p a : Nat} (h : (waitCmp r).holds p a) : a ≤ p := by
  cases r <;> simp [waitCmp,Cmp.holds] at h <;> omega

private theorem wait_read {P} {l : Launch P} {m : Machine} {a : Agent} {p : Addr} {r bound f pending v}
    (run : Fire l m ⟨a,.wait (.word p) (waitCmp r) bound (.atomic .sys .acquire),.noValue⟩ f pending v) :
    ∃ old, (m.mem.cell p).readAs .nat = some old ∧ bound ≤ old ∧ f = m.mem := by
  cases run with
  | wait _ _ _ _ _ old read h => exact ⟨old,read,enabled h,rfl⟩

private theorem set_read {P} {l : Launch P} {m : Machine} {a : Agent} {p : Addr} {value f pending v}
    (run : Fire l m ⟨a,.bump ⟨.word p,.set,value,.atomic .sys .release⟩,.noValue⟩ f pending v) :
    f.cell p = .of .nat value ∧ ∀ q ≠ p, f.cell q = m.mem.cell q := by
  cases run with
  | bump _ _ old _ => exact ⟨l.cells.read_same .., fun _ h => l.cells.read_other _ _ _ _ h⟩

/-- One update of the two local cursors. Each payload runs the quoted
producer or consumer instructions with the indicated bindings. Only real word waits can open
a role's payload and only the release SET can end that role's local round. -/
inductive EventStep {P} (l : Launch P) (reading : DL.WaitReading) (dst : Fin 2) (pos : Fin slots) :
    (DistState × Cursors) → (DistState × Cursors) → Prop where
  | producerWait {s t c} (atWait : c.producer % 3 = 0)
      (fired : ∃ history pending after v, Fire l ⟨s,history,pending⟩
        ⟨.cta ⟨(dst.val+1)%2,[pos.val%16]⟩,
          firstWait reading dst pos (2*(c.producer/3)),.noValue⟩ t after v) :
      EventStep l reading dst pos (s,c) (t,{c with producer := c.producer+1})
  | consumerWait {s t c} (atWait : c.consumer % 3 = 0)
      (fired : ∃ history pending after v, Fire l ⟨s,history,pending⟩
        ⟨.cta ⟨dst.val,[16+pos.val%4]⟩,
          firstWait reading dst pos (2*(c.consumer/3)+1),.noValue⟩ t after v) :
      EventStep l reading dst pos (s,c) (t,{c with consumer := c.consumer+1})
  | send {s t c} (atCopy : c.producer % 3 = 1) (bound : (c.producer/3)*32+pos.val < inputItems)
      (copy : Output.sendPhysical ((dst.val+1)%2) dst.val s ((c.producer/3)*32+pos.val) = some t) :
      EventStep l reading dst pos (s,c) (t,{c with producer := c.producer+1})
  | receive {s t c} (atCopy : c.consumer % 3 = 1) (bound : (c.consumer/3)*32+pos.val < inputItems)
      (copy : Output.receivePhysical dst.val s ((c.consumer/3)*32+pos.val) = some t) :
      EventStep l reading dst pos (s,c) (t,{c with consumer := c.consumer+1})
  | publish {s t c} (atSet : c.producer % 3 = 2)
      (fired : ∃ hist pen after v, Fire l ⟨s,hist,pen⟩
        ⟨.cta ⟨(dst.val+1)%2,[pos.val%16]⟩,.bump ⟨.word ⟨.global dst,"signal",pos⟩,.set,
          2*(c.producer/3)+1,.atomic .sys .release⟩,.noValue⟩ t after v) :
      EventStep l reading dst pos (s,c) (t,{c with producer := c.producer+1})
  | retire {s t c} (atSet : c.consumer % 3 = 2)
      (fired : ∃ hist pen after v, Fire l ⟨s,hist,pen⟩
        ⟨.cta ⟨dst.val,[16+pos.val%4]⟩,.bump ⟨.word ⟨.global dst,"signal",pos⟩,.set,
          2*(c.consumer/3)+2,.atomic .sys .release⟩,.noValue⟩ t after v) :
      EventStep l reading dst pos (s,c) (t,{c with consumer := c.consumer+1})
  | other {s t c} (frame : ∀ p, t.cell p = s.cell p) :
      EventStep l reading dst pos (s,c) (t,c)

def Represented (dst : Fin 2) (pos : Fin slots) (x : DistState × Cursors) : Prop :=
  ∃ word, (x.1.cell ⟨.global dst,"signal",pos⟩).readAs .nat = some word ∧ Ordered x.2 word

private theorem preserved {P l rd dst pos x y} (transition : @EventStep P l rd dst pos x y)
    (inv : Represented dst pos x) : Represented dst pos y := by
  cases transition with
  | producerWait atWait fired =>
    obtain ⟨w,h,law⟩ := inv
    obtain ⟨_,_,_,_,fire⟩ := fired
    obtain ⟨v,read,ge,rfl⟩ := wait_read fire
    change _ = some _ at h
    rw [h] at read; cases read
    refine ⟨w,h,Or.inl ?_⟩
    rcases law with live|live <;> dsimp at * <;> omega
  | consumerWait atWait fired =>
    obtain ⟨w,h,law⟩ := inv
    obtain ⟨_,_,_,_,fire⟩ := fired
    obtain ⟨v,read,ge,rfl⟩ := wait_read fire
    change _ = some _ at h
    rw [h] at read; cases read
    refine ⟨w,h,Or.inr ?_⟩
    rcases law with live|live <;> dsimp at * <;> omega
  | send atCopy bound copy =>
    obtain ⟨w,h,law⟩ := inv
    have frame := PayloadTrace.send_frame copy (⟨.global dst,"signal",pos⟩) (fun _ e => (by decide : ("queue" : RegionName) ≠ "signal") (congrArg Addr.region e))
    refine ⟨w,(congrArg (fun c => c.readAs .nat) frame).trans h,Or.inl ?_⟩
    rcases law with live|live <;> dsimp at * <;> omega
  | receive atCopy bound copy =>
    obtain ⟨w,h,law⟩ := inv
    have frame := PayloadTrace.receive_frame copy (⟨.global dst,"signal",pos⟩) (fun _ e => (by decide : ("output" : RegionName) ≠ "signal") (congrArg Addr.region e))
    refine ⟨w,(congrArg (fun c => c.readAs .nat) frame).trans h,Or.inr ?_⟩
    rcases law with live|live <;> dsimp at * <;> omega
  | publish atSet fired =>
    obtain ⟨w,_,law⟩ := inv
    obtain ⟨_,_,_,_,fire⟩ := fired
    refine ⟨_,(congrArg (fun c => c.readAs .nat) (set_read fire).1).trans rfl,Or.inr ?_⟩
    rcases law with live|live <;> dsimp at * <;> omega
  | retire atSet fired =>
    obtain ⟨w,_,law⟩ := inv
    obtain ⟨_,_,_,_,fire⟩ := fired
    refine ⟨_,(congrArg (fun c => c.readAs .nat) (set_read fire).1).trans rfl,Or.inl ?_⟩
    rcases law with live|live <;> dsimp at * <;> omega
  | other same =>
    obtain ⟨w,h,law⟩ := inv
    exact ⟨w,(congrArg (fun c => c.readAs .nat) (same _)).trans h,law⟩

/-- From an empty slot and two fresh role cursors, every obtainable payload
turn has exactly the generation demanded by the physical-interleaving theorem,
also under GE. Payloads on other slots may have run between these six events. -/
theorem payload_turns {P l rd dst pos s x} (start : (s.cell ⟨.global dst,"signal",pos⟩).readAs .nat = some 0)
    (path : Relation.ReflTransGen (@EventStep P l rd dst pos) (s,⟨0,0⟩) x) :
    (x.2.producer%3 = 1 → copies x.2 = 2*(x.2.producer/3)) ∧
    (x.2.consumer%3 = 1 → copies x.2 = 2*(x.2.consumer/3)+1) := by
  have inv : Represented dst pos x := by
    induction path with
    | refl => exact ⟨0,start,Or.inl (by norm_num)⟩
    | tail _ st ih => exact preserved st ih
  obtain ⟨w,_,law⟩ := inv
  rcases law with live|live <;> unfold copies <;> omega

#axiomsClean payload_turns
open PayloadTrace (Contents)

def sig (r : Fin 2) (p : Nat) : Addr := ⟨.global r,"signal",p⟩

private theorem other_word {P l rd dst pos x y} (transition : @EventStep P l rd dst pos x y)
    (d : Fin 2) (p : Nat) (apart : (d,p) ≠ (dst,pos.val)) : y.1.cell (sig d p) = x.1.cell (sig d p) := by
  have ne : sig d p ≠ sig dst pos.val := by
    intro eqn; apply apart
    have eq := (show d.val = dst.val ∧ p = pos.val by simpa [sig] using eqn)
    exact Prod.ext (Fin.ext eq.1) eq.2
  cases transition with
  | producerWait _ fired | consumerWait _ fired =>
    obtain ⟨_,_,_,_,fire⟩ := fired; obtain ⟨_,_,_,rfl⟩ := wait_read fire; rfl
  | send _ _ run =>
    exact PayloadTrace.send_frame run _ (fun _ e => (by decide : ("queue" : RegionName) ≠ "signal") (congrArg Addr.region e))
  | receive _ _ run =>
    exact PayloadTrace.receive_frame run _ (fun _ e => (by decide : ("output" : RegionName) ≠ "signal") (congrArg Addr.region e))
  | publish _ fired | retire _ fired => obtain ⟨_,_,_,_,fire⟩ := fired; exact (set_read fire).2 _ ne
  | other frame => exact frame _

abbrev Grid := Fin 2 × Nat → Cursors

/-- Each scheduled action advances only one role of one slot. There is no
cross-role scheduling rule in this relation. Wait and SET use the signed Fire. -/
inductive GridStep {P} (l : Launch P) (reading : DL.WaitReading) : DistState × Grid → DistState × Grid → Prop where
  | atSlot {s t cs c} (dst : Fin 2) (pos : Fin slots)
      (act : EventStep l reading dst pos (s, cs (dst,pos.val)) (t,c)) :
      GridStep l reading (s,cs) (t,Function.update cs (dst,pos.val) c)

private def clock (cs : Grid) : PayloadTrace.Turns 2 := fun k => copies (cs k)

private theorem clockUpdate (cs : Grid) (k) (c : Cursors) :
    clock (Function.update cs k c) = Function.update (clock cs) k (copies c) := by
  funext a; by_cases same : a = k <;> simp [clock,Function.update,same]

private theorem clockSame {cs : Grid} {k c} (h : copies c = copies (cs k)) :
    clock (Function.update cs k c) = clock cs := by rw [clockUpdate,h]; exact Function.update_eq_self ..

private theorem sameMem {v a s t} (inv : @Contents 2 v s a)
    (frame : ∀ p : Addr, p.region ≠ "signal" → t.cell p = s.cell p) : Contents v t a :=
  Contents.mk (fun r i k => (frame _ (by decide : ("input" : RegionName) ≠ "signal")).trans (Contents.input inv r i k))
   (fun r i k h => (frame _ (by decide : ("queue" : RegionName) ≠ "signal")).trans (Contents.queue inv r i k h))
   (fun r i k h => (frame _ (by decide : ("output" : RegionName) ≠ "signal")).trans (Contents.output inv r i k h))

/-- Each copy advances the matching tile in physical memory. A signed SET
leaves the three payload regions untouched. -/
private theorem local_data {P l rd d pos cs c s t v}
    (transition : @EventStep P l rd d pos (s,cs (d,pos.val)) (t,c))
    (ordered : Represented d pos (s,cs (d,pos.val)))
    (inv : Contents v s (clock cs)) : Contents v t (clock (Function.update cs (d,pos.val) c)) := by
  let initial := cs (d,pos.val)
  obtain ⟨w,read,law⟩ := ordered
  cases transition with
  | producerWait h fired | consumerWait h fired =>
    obtain ⟨_,_,_,_,fire⟩ := fired
    obtain ⟨_,_,_,rfl⟩ := wait_read fire
    rw [clockSame (by unfold copies; dsimp; omega)]
    exact inv
  | publish h fired | retire h fired =>
    obtain ⟨_,_,_,_,fire⟩ := fired
    rw [clockSame (by unfold copies; dsimp; omega)]
    exact sameMem inv (fun q nonsignal => (set_read fire).2 q (fun eqn => nonsignal (congrArg Addr.region eqn)))
  | other frame =>
    rw [clockSame rfl]
    exact sameMem inv fun p _ => frame p
  | send h bound copy =>
    let i : PayloadTrace.Item := ⟨(initial.producer/3)*32+pos.val,bound⟩
    have hp := pos.isLt; change pos.val < 32 at hp
    have key : PayloadTrace.key d i = (d,pos.val) := Prod.ext rfl (by dsimp [PayloadTrace.key,slot,slots,i]; omega)
    have gen : generation i = initial.producer/3 := by dsimp [generation,slots,i]; omega
    have turn : clock cs (PayloadTrace.key d i) = PayloadTrace.empty i := by
      rw [key]; change copies initial = 2*generation i
      rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega
    have rank : (d.val+2-1)%2 = (d.val+1)%2 := by omega
    have run := PayloadTrace.Step.send (s := s) d i turn (rank ▸ copy)
    have agree := Contents.after_step run inv
    rw [key] at agree
    rw [clockUpdate]
    convert agree using 3
    change copies {initial with producer := initial.producer+1} = 2*generation i+1
    rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega
  | receive h bound copy =>
    let i : PayloadTrace.Item := ⟨(initial.consumer/3)*32+pos.val,bound⟩
    have hp := pos.isLt; change pos.val < 32 at hp
    have key : PayloadTrace.key d i = (d,pos.val) := Prod.ext rfl (by dsimp [PayloadTrace.key,slot,slots,i]; omega)
    have gen : generation i = initial.consumer/3 := by dsimp [generation,slots,i]; omega
    have turn : clock cs (PayloadTrace.key d i) = PayloadTrace.empty i + 1 := by
      rw [key]; change copies initial = 2*generation i+1
      rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega
    have run := PayloadTrace.Step.receive (s := s) d i turn copy
    have agree := Contents.after_step run inv
    rw [key] at agree
    rw [clockUpdate]
    convert agree using 3
    change copies {initial with consumer := initial.consumer+1} = 2*generation i+2
    rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega

/-- After the consumer payload of an item, the output cell contains its
predecessor input in this and every later protocol prefix. -/
theorem output_at_prefix {P} (l : Launch P) (rd : DL.WaitReading) (before after : DistState) (cs : Grid)
    (zero : ∀ (d : Fin 2) (p : Fin slots), (before.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, before.cell (PayloadTrace.inputAddr d i k) = .real v)
    (path : Relation.ReflTransGen (GridStep l rd) (before,fun _ => ⟨0,0⟩) (after,cs))
    (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane)
    (received : 3*generation i+2 ≤ (cs (PayloadTrace.key d i)).consumer) :
    after.cell ⟨.global d.val,"output",i.val*tileWidth+k.val⟩ = before.cell (PayloadTrace.inputAddr d i k) := by
  classical
  choose v input using finiteInput
  let invariant := fun x : DistState × Grid =>
    (∀ r p, Represented r p (x.1,x.2 (r,p.val))) ∧ Contents v x.1 (clock x.2)
  have base : invariant (before,fun _ => ⟨0,0⟩) := by
    refine ⟨fun r p => ⟨0,zero r p,Or.inl (by norm_num)⟩,Contents.mk input ?_ ?_⟩
    · intro r i k h; simp [clock,copies] at h
    · intro r i k h; simp [clock,copies] at h
  have next {a b : DistState × Grid} (st : GridStep l rd a b) (inv : invariant a) : invariant b := by
    obtain ⟨words,data⟩ := inv
    cases st with
    | atSlot dst pos act =>
      refine ⟨?_,local_data act (words dst pos) data⟩
      intro r p
      by_cases same : (r,p.val) = (dst,pos.val)
      · obtain ⟨re,rp⟩ := Prod.mk.inj same
        subst r; have pe := Fin.ext rp; subst p
        simp only [Function.update_self]; exact preserved act (words dst pos)
      · simp only [Function.update_of_ne same]
        obtain ⟨w,read,ordered⟩ := words r p
        exact ⟨w,(congrArg (fun c => c.readAs .nat) (other_word act r p same)).trans read,ordered⟩
  have reached {x : DistState × Grid} (h : Relation.ReflTransGen (GridStep l rd) (before,fun _ => ⟨0,0⟩) x) : invariant x := by
    induction h with
    | refl => exact base
    | tail _ st ih => exact next st ih
  obtain ⟨words,data⟩ := reached path
  let pos : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  obtain ⟨_,_,law⟩ := words d pos
  change Ordered (cs (PayloadTrace.key d i)) _ at law
  apply (Contents.output data d i k ?_).trans (input d i k).symm
  change 2*generation i+2 ≤ copies (cs (PayloadTrace.key d i))
  unfold copies; rcases law with left|right <;> omega

/-- All-scalar output for every role-local protocol execution that completes
all fixed source iterations. This derives cross-role ordering from the real
word fires. Classifying complete S4 source runs into this projection remains open. -/
theorem output_of_protocol {P} (l : Launch P) (rd : DL.WaitReading) (s t : DistState) (cs : Grid)
    (zero : ∀ (d : Fin 2) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, s.cell (PayloadTrace.inputAddr d i k) = .real v)
    (run : Relation.ReflTransGen (GridStep l rd) (s,fun _ => ⟨0,0⟩) (t,cs))
    (complete : ∀ (d : Fin 2) (i : PayloadTrace.Item), 3*generation i+2 ≤ (cs (PayloadTrace.key d i)).consumer) :
    OutputMatches 2 s t :=
  fun d i k => output_at_prefix l rd s t cs zero finiteInput run d i k (complete d i)

#axiomsClean output_at_prefix
#axiomsClean output_of_protocol
end VeriTile.Bench.T01.Fixed.SlotProtocol
