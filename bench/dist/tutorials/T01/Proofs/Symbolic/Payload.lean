import bench.dist.tutorials.T01.Proofs.Symbolic.Launch
import bench.dist.tutorials.T01.Proofs.SlotProtocol

/-! #1809. Physical T01 payloads on an arbitrary ring. The quoted copy
instructions and the signal comparison do not depend on rank count or
input length. We reuse their frame and Fire lemmas. The slot cursors
below describe the projection of a run, not a source scheduling premise. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open VeriTile.Bench.T01.Fixed.Output (sendPhysical receivePhysical sendCell receiveCell)
open VeriTile.Bench.T01.Fixed.PayloadTrace (Turns send_frame receive_frame)
open VeriTile.Bench.T01.Fixed.SlotProtocol (Cursors Ordered copies)
open private wait_read set_read from bench.dist.tutorials.T01.Proofs.SlotProtocol

def inputAddr {n D} (r : Fin n) (i : Fin D) (k : Lane) : Addr :=
  ⟨.global ((r.val+n-1)%n),"input",i.val*128+k.val⟩
def outputAddr {n D} (r : Fin n) (i : Fin D) (k : Lane) : Addr :=
  ⟨.global r.val,"output",i.val*128+k.val⟩
def queueAddr {n D} (r : Fin n) (i : Fin D) (k : Lane) : Addr :=
  ⟨.global r.val,"queue",(i.val%32)*128+k.val⟩
def key {n D} (r : Fin n) (i : Fin D) := (r,slot i.val)

/-- One quoted, bound payload per turn. Its destination slot has alternating
producer/consumer generations; turns on different slots and ranks may interleave.
The counter is a protocol projection, separate from the physical signal cells. -/
inductive CopyStep (n D : Nat) : (DistState × Turns n) → (DistState × Turns n) → Prop where
  | send {s t count} (r : Fin n) (i : Fin D)
      (turn : count (key r i) = emptyWord i)
      (copy : sendPhysical ((r.val+n-1)%n) r.val s i.val = some t) :
      CopyStep n D (s,count) (t,Function.update count (key r i) (emptyWord i+1))
  | receive {s t count} (r : Fin n) (i : Fin D)
      (turn : count (key r i) = emptyWord i+1)
      (copy : receivePhysical r.val s i.val = some t) :
      CopyStep n D (s,count) (t,Function.update count (key r i) (emptyWord i+2))

/-- The immutable predecessor inputs, occupied queue tiles and retired output tiles
represented by a payload-turn count. -/
structure Contents {n D} (v : Fin n → Fin D → Lane → ℝ) (s : DistState) (count : Turns n) : Prop where
  input : ∀ (r : Fin n) (i : Fin D) (k : Lane), s.cell (inputAddr r i k) = .real (v r i k)
  queue : ∀ (r : Fin n) (i : Fin D) (k : Lane), count (key r i) = emptyWord i+1 → s.cell (queueAddr r i k) = .real (v r i k)
  output : ∀ (r : Fin n) (i : Fin D) (k : Lane), emptyWord i+2 ≤ count (key r i) → s.cell (outputAddr r i k) = .real (v r i k)

private theorem same_item {n D} {r d : Fin n} {i j : Fin D}
    (slotEq : key r i = key d j) (genEq : emptyWord i = emptyWord j) : r = d ∧ i = j := by
  have h := congrArg Prod.snd slotEq
  change i.val%32 = j.val%32 at h
  simp only [emptyWord,generation,slots] at genEq
  exact ⟨congrArg Prod.fst slotEq,Fin.ext (by omega)⟩

private theorem queue_distinct {n D} {r d : Fin n} {i j : Fin D}
    (apart : key r i ≠ key d j) (k l : Lane) : queueAddr r i k ≠ queueAddr d j l := by
  intro eqn
  simp only [queueAddr,Addr.mk.injEq,Space.global.injEq,true_and] at eqn
  have hk := k.isLt; have hl := l.isLt
  change k.val < 128 at hk
  change l.val < 128 at hl
  apply apart
  exact Prod.ext (Fin.ext eqn.1) (show i.val%32 = j.val%32 by omega)

private theorem output_distinct {n D} {r d : Fin n} {i j : Fin D}
    (apart : (r,i) ≠ (d,j)) (k l : Lane) : outputAddr r i k ≠ outputAddr d j l := by
  intro eqn
  simp only [outputAddr,Addr.mk.injEq,Space.global.injEq,true_and] at eqn
  have hk := k.isLt; have hl := l.isLt
  change k.val < 128 at hk
  change l.val < 128 at hl
  exact apart (Prod.ext (Fin.ext eqn.1) (Fin.ext (show i.val = j.val by omega)))

/-- Executing a quoted payload preserves the represented physical contents. -/
private theorem Contents.after_step {n D} {v : Fin n → Fin D → Lane → ℝ}
    {s t a b} (step : CopyStep n D (s,a) (t,b)) (inv : Contents v s a) :
    Contents v t b := by
  cases step with
  | send d j turn run =>
    constructor
    · intro r i k
      exact (send_frame run _ (fun _ eqn => by exact (by decide : ("queue" : RegionName) ≠ "input") (congrArg Addr.region eqn))).trans (inv.input r i k)
    · intro r i k live
      by_cases hit : key r i = key d j
      · rw [hit,Function.update_self] at live
        obtain ⟨hr,hi⟩ := same_item hit (by omega)
        subst r; subst i
        obtain ⟨u,exec,write⟩ := sendCell _ _ s j.val k
        rw [run] at exec
        cases exec
        unfold queueAddr
        rw [write]
        change MemCell.real (match (s.cell (inputAddr d j k)).readAs .real with
          | some (some x) => x | _ => 0) = _
        rw [inv.input]; rfl
      · rw [Function.update_of_ne hit] at live
        exact (send_frame run _ (fun l => queue_distinct (Ne.symm hit) l k)).trans (inv.queue r i k live)
    · intro r i k done
      apply (send_frame run _ (fun _ eqn => by exact (by decide : ("queue" : RegionName) ≠ "output") (congrArg Addr.region eqn))).trans
      apply inv.output
      by_cases hit : key r i = key d j
      · rw [hit,Function.update_self] at done
        rw [hit,turn]; simp only [emptyWord,generation,slots] at *; omega
      · rwa [Function.update_of_ne hit] at done
  | receive d j turn run =>
    constructor
    · intro r i k
      exact (receive_frame run _ (fun _ eqn => by exact (by decide : ("output" : RegionName) ≠ "input") (congrArg Addr.region eqn))).trans (inv.input r i k)
    · intro r i k live
      apply (receive_frame run _ (fun _ eqn => by exact (by decide : ("output" : RegionName) ≠ "queue") (congrArg Addr.region eqn))).trans
      apply inv.queue
      by_cases hit : key r i = key d j
      · rw [hit,Function.update_self] at live; simp only [emptyWord,generation,slots] at live; omega
      · rwa [Function.update_of_ne hit] at live
    · intro r i k done
      by_cases same : (r,i) = (d,j)
      · obtain ⟨hr,hi⟩ := Prod.mk.inj same
        subst r; subst i
        obtain ⟨u,exec,write⟩ := receiveCell d.val s j.val k
        rw [run] at exec
        cases exec
        unfold outputAddr
        rw [write]
        change MemCell.real (match (s.cell (queueAddr d j k)).readAs .real with
          | some (some x) => x | _ => 0) = _
        rw [inv.queue _ _ _ turn]; rfl
      · apply (receive_frame run _ (fun l => output_distinct (Ne.symm same) l k)).trans
        apply inv.output
        by_cases hit : key r i = key d j
        · rw [hit,Function.update_self] at done
          have other : emptyWord i ≠ emptyWord j := fun e => same (Prod.ext (same_item hit e).1 (same_item hit e).2)
          rw [hit,turn]; omega
        · rwa [Function.update_of_ne hit] at done

/-- One update of the two local cursors. Each payload runs the quoted
producer or consumer instructions with the indicated bindings. Only real word waits can open
a role's payload and only the release SET can end that role's local round. -/
inductive EventStep {P} (g : Cfg) (l : Launch P) (reading : DL.WaitReading) (dst : Fin g.n) (pos : Fin slots) :
    (DistState × Cursors) → (DistState × Cursors) → Prop where
  | producerWait {s t c} (atWait : c.producer % 3 = 0)
      (fired : ∃ history pending after v, Fire l ⟨s,history,pending⟩
        ⟨.cta ⟨(prevRank g dst).val,[pos.val%16]⟩,
          firstWait reading dst pos (2*(c.producer/3)),.noValue⟩ t after v) :
      EventStep g l reading dst pos (s,c) (t,{c with producer := c.producer+1})
  | consumerWait {s t c} (atWait : c.consumer % 3 = 0)
      (fired : ∃ history pending after v, Fire l ⟨s,history,pending⟩
        ⟨.cta ⟨dst.val,[16+pos.val%4]⟩,
          firstWait reading dst pos (2*(c.consumer/3)+1),.noValue⟩ t after v) :
      EventStep g l reading dst pos (s,c) (t,{c with consumer := c.consumer+1})
  | send {s t c} (atCopy : c.producer % 3 = 1) (bound : (c.producer/3)*32+pos.val < g.D)
      (copy : Output.sendPhysical (prevRank g dst).val dst.val s ((c.producer/3)*32+pos.val) = some t) :
      EventStep g l reading dst pos (s,c) (t,{c with producer := c.producer+1})
  | receive {s t c} (atCopy : c.consumer % 3 = 1) (bound : (c.consumer/3)*32+pos.val < g.D)
      (copy : Output.receivePhysical dst.val s ((c.consumer/3)*32+pos.val) = some t) :
      EventStep g l reading dst pos (s,c) (t,{c with consumer := c.consumer+1})
  | publish {s t c} (atSet : c.producer % 3 = 2)
      (fired : ∃ hist pen after v, Fire l ⟨s,hist,pen⟩
        ⟨.cta ⟨(prevRank g dst).val,[pos.val%16]⟩,.bump ⟨.word ⟨.global dst,"signal",pos⟩,.set,
          2*(c.producer/3)+1,.atomic .sys .release⟩,.noValue⟩ t after v) :
      EventStep g l reading dst pos (s,c) (t,{c with producer := c.producer+1})
  | retire {s t c} (atSet : c.consumer % 3 = 2)
      (fired : ∃ hist pen after v, Fire l ⟨s,hist,pen⟩
        ⟨.cta ⟨dst.val,[16+pos.val%4]⟩,.bump ⟨.word ⟨.global dst,"signal",pos⟩,.set,
          2*(c.consumer/3)+2,.atomic .sys .release⟩,.noValue⟩ t after v) :
      EventStep g l reading dst pos (s,c) (t,{c with consumer := c.consumer+1})
  | other {s t c} (frame : ∀ p, t.cell p = s.cell p) :
      EventStep g l reading dst pos (s,c) (t,c)

def Represented {n} (dst : Fin n) (pos : Fin slots) (x : DistState × Cursors) : Prop :=
  ∃ word, (x.1.cell ⟨.global dst,"signal",pos⟩).readAs .nat = some word ∧ Ordered x.2 word

private theorem preserved {P g l rd dst pos x y} (transition : @EventStep P g l rd dst pos x y)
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

private theorem other_word {P g l rd dst pos x y} (transition : @EventStep P g l rd dst pos x y)
    (d : Fin g.n) (p : Nat) (apart : (d,p) ≠ (dst,pos.val)) : y.1.cell (sig d p) = x.1.cell (sig d p) := by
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

abbrev Grid (g : Cfg) := Fin g.n × Nat → Cursors

/-- Each scheduled action advances only one role of one slot. There is no
cross-role scheduling rule in this relation. Wait and SET use the signed Fire. -/
inductive GridStep {P} (g : Cfg) (l : Launch P) (reading : DL.WaitReading) : DistState × Grid g → DistState × Grid g → Prop where
  | atSlot {s t cs c} (dst : Fin g.n) (pos : Fin slots)
      (act : EventStep g l reading dst pos (s, cs (dst,pos.val)) (t,c)) :
      GridStep g l reading (s,cs) (t,Function.update cs (dst,pos.val) c)

abbrev AllRepresented (g : Cfg) (x : DistState × Grid g) :=
  ∀ (d : Fin g.n) (p : Fin slots), Represented d p (x.1,x.2 (d,p.val))

private theorem grid_preserved {P g l rd x y} (step_ : @GridStep P g l rd x y) (inv : AllRepresented g x) :
    AllRepresented g y := by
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

theorem along {P g l rd x y} (path : Relation.ReflTransGen (@GridStep P g l rd) x y)
    (inv : AllRepresented g x) : AllRepresented g y := by
  induction path with
  | refl => exact inv
  | tail _ st ih => exact grid_preserved st ih

private def clock {n} (cs : Fin n × Nat → Cursors) : Turns n := fun k => copies (cs k)

private theorem clockUpdate {n} (cs : Fin n × Nat → Cursors) (k) (c : Cursors) :
    clock (Function.update cs k c) = Function.update (clock cs) k (copies c) := by
  funext a; by_cases same : a = k <;> simp [clock,Function.update,same]

private theorem clockSame {n} {cs : Fin n × Nat → Cursors} {k c} (h : copies c = copies (cs k)) :
    clock (Function.update cs k c) = clock cs := by rw [clockUpdate,h]; exact Function.update_eq_self ..

private theorem sameMem {n D v a} {s t : DistState} (inv : @Contents n D v s a)
    (frame : ∀ p : Addr, p.region ≠ "signal" → t.cell p = s.cell p) : Contents v t a :=
  Contents.mk (fun r i k => (frame _ (by decide : ("input" : RegionName) ≠ "signal")).trans (Contents.input inv r i k))
   (fun r i k h => (frame _ (by decide : ("queue" : RegionName) ≠ "signal")).trans (Contents.queue inv r i k h))
   (fun r i k h => (frame _ (by decide : ("output" : RegionName) ≠ "signal")).trans (Contents.output inv r i k h))

/-- Each copy advances the matching tile in physical memory. A signed SET
leaves the three payload regions untouched. -/
private theorem local_data {P} {g : Cfg} {l rd d pos} {cs : Grid g} {c s t}
    {v : Fin g.n → Item g → Lane → ℝ}
    (transition : @EventStep P g l rd d pos (s,cs (d,pos.val)) (t,c))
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
    let i : Item g := ⟨(initial.producer/3)*32+pos.val,bound⟩
    have hp := pos.isLt; change pos.val < 32 at hp
    have hkey : key d i = (d,pos.val) := Prod.ext rfl (by dsimp [key,slot,slots,i]; omega)
    have gen : generation i = initial.producer/3 := by dsimp [generation,slots,i]; omega
    have turn : clock cs (key d i) = emptyWord i := by
      rw [hkey]; change copies initial = 2*generation i
      rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega
    rw [prevRank_val] at copy
    have run := CopyStep.send (s := s) d i turn copy
    have agree := Contents.after_step run inv
    rw [hkey] at agree
    rw [clockUpdate]
    convert agree using 3
    change copies {initial with producer := initial.producer+1} = 2*generation i+1
    rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega
  | receive h bound copy =>
    let i : Item g := ⟨(initial.consumer/3)*32+pos.val,bound⟩
    have hp := pos.isLt; change pos.val < 32 at hp
    have hkey : key d i = (d,pos.val) := Prod.ext rfl (by dsimp [key,slot,slots,i]; omega)
    have gen : generation i = initial.consumer/3 := by dsimp [generation,slots,i]; omega
    have turn : clock cs (key d i) = emptyWord i + 1 := by
      rw [hkey]; change copies initial = 2*generation i+1
      rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega
    have run := CopyStep.receive (s := s) d i turn copy
    have agree := Contents.after_step run inv
    rw [hkey] at agree
    rw [clockUpdate]
    convert agree using 3
    change copies {initial with consumer := initial.consumer+1} = 2*generation i+2
    rw [gen]; unfold copies initial; rcases law with left|right <;> dsimp at * <;> omega

/-- After the consumer payload of an item, the output cell contains its
predecessor input in this and every later protocol prefix. -/
theorem output_at_prefix {P} (g : Cfg) (l : Launch P) (rd : DL.WaitReading) (before after : DistState) (cs : Grid g)
    (zero : ∀ (d : Fin g.n) (p : Fin slots), (before.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin g.n) (i : Item g) (k : Lane),
      ∃ v : ℝ, before.cell (inputAddr d i k) = .real v)
    (path : Relation.ReflTransGen (GridStep g l rd) (before,fun _ => ⟨0,0⟩) (after,cs))
    (d : Fin g.n) (i : Item g) (k : Lane)
    (received : 3*generation i+2 ≤ (cs (key d i)).consumer) :
    after.cell ⟨.global d.val,"output",i.val*tileWidth+k.val⟩ = before.cell (inputAddr d i k) := by
  classical
  choose v input using finiteInput
  let invariant := fun x : DistState × Grid g =>
    (∀ r p, Represented r p (x.1,x.2 (r,p.val))) ∧ Contents v x.1 (clock x.2)
  have base : invariant (before,fun _ => ⟨0,0⟩) := by
    refine ⟨fun r p => ⟨0,zero r p,Or.inl (by norm_num)⟩,Contents.mk input ?_ ?_⟩
    · intro r i k h; simp [clock,copies] at h
    · intro r i k h; simp [clock,copies] at h
  have next {a b : DistState × Grid g} (st : GridStep g l rd a b) (inv : invariant a) : invariant b := by
    obtain ⟨words,data⟩ := inv
    refine ⟨grid_preserved st words, ?_⟩
    cases st with
    | atSlot dst pos act => exact local_data act (words dst pos) data
  have reached {x : DistState × Grid g} (h : Relation.ReflTransGen (GridStep g l rd) (before,fun _ => ⟨0,0⟩) x) : invariant x := by
    induction h with
    | refl => exact base
    | tail _ st ih => exact next st ih
  obtain ⟨words,data⟩ := reached path
  let pos : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  obtain ⟨_,_,law⟩ := words d pos
  change Ordered (cs (key d i)) _ at law
  apply (Contents.output data d i k ?_).trans (input d i k).symm
  change 2*generation i+2 ≤ copies (cs (key d i))
  unfold copies; rcases law with left|right <;> omega

/-- Reading a retired physical slot certifies each earlier output tile on that
slot, for either wait reading and any finite physical inputs. The prefix is
classified by the role-local protocol. -/
theorem output_at_retired_word {P} (g : Cfg) (l : Launch P) (rd : DL.WaitReading) (s t : DistState) (cs : Grid g)
    (zero : ∀ (d : Fin g.n) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin g.n) (i : Item g) (k : Lane),
      ∃ v : ℝ, s.cell (inputAddr d i k) = .real v)
    (run : Relation.ReflTransGen (GridStep g l rd) (s,fun _ => ⟨0,0⟩) (t,cs))
    (d : Fin g.n) (i : Item g) (k : Lane) {word : Nat}
    (read : (t.cell (sig d (slot i.val))).readAs .nat = some word)
    (retired : 2 * generation i + 2 ≤ word) :
    t.cell ⟨.global d.val,"output",i.val*tileWidth+k.val⟩ = s.cell (inputAddr d i k) := by
  let p : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  obtain ⟨w,physical,order⟩ := along run (fun r q => ⟨0,zero r q,Or.inl (by norm_num)⟩) d p
  have eqn : w = word := Option.some.inj (physical.symm.trans read)
  subst w
  apply output_at_prefix g l rd s t cs zero finiteInput run d i k
  change Ordered (cs (key d i)) word at order
  rcases order with even | odd <;> omega

/-- The terminal signal value counts all items assigned to this slot,
including a possible final partial round. Slots with no items stay at zero.
A separate source argument must supply the grid path and final signal table. -/
theorem output_of_terminal_words {P} (g : Cfg) (l : Launch P) (rd : DL.WaitReading) (s t : DistState) (cs : Grid g)
    (zero : ∀ (d : Fin g.n) (p : Fin slots), (s.cell (sig d p)).readAs .nat = some 0)
    (finiteInput : ∀ (d : Fin g.n) (i : Item g) (k : Lane),
      ∃ v : ℝ, s.cell (inputAddr d i k) = .real v)
    (run : Relation.ReflTransGen (GridStep g l rd) (s,fun _ => ⟨0,0⟩) (t,cs))
    (words : ∀ (d : Fin g.n) (p : Fin slots),
      (t.cell (sig d p)).readAs .nat = some (2 * ((g.D + 31 - p.val) / 32))) :
    OutputMatches g s t := by
  intro d i k
  let p : Fin slots := ⟨slot i.val,Nat.mod_lt _ (by decide : 0 < slots)⟩
  apply output_at_retired_word g l rd s t cs zero finiteInput run d i k (words d p)
  have bound : i.val < g.D := i.isLt
  change 2 * (i.val / 32) + 2 ≤ 2 * ((g.D + 31 - i.val % 32) / 32)
  omega

#axiomsClean same_item
#print_trust_assumptions same_item
#axiomsClean queue_distinct
#print_trust_assumptions queue_distinct
#axiomsClean output_distinct
#print_trust_assumptions output_distinct
#axiomsClean Contents.after_step
#print_trust_assumptions Contents.after_step
#axiomsClean preserved
#print_trust_assumptions preserved
#axiomsClean other_word
#print_trust_assumptions other_word
#axiomsClean grid_preserved
#print_trust_assumptions grid_preserved
#axiomsClean along
#print_trust_assumptions along
#axiomsClean clockUpdate
#print_trust_assumptions clockUpdate
#axiomsClean clockSame
#print_trust_assumptions clockSame
#axiomsClean sameMem
#print_trust_assumptions sameMem
#axiomsClean local_data
#print_trust_assumptions local_data
#axiomsClean output_at_prefix
#print_trust_assumptions output_at_prefix
#axiomsClean output_at_retired_word
#print_trust_assumptions output_at_retired_word
#axiomsClean output_of_terminal_words
#print_trust_assumptions output_of_terminal_words

end VeriTile.Bench.T01.Symbolic
