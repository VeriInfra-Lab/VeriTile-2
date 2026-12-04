import bench.dist.tutorials.T01.Proofs.Output

/-! Physical memory across interleavings of the two quotation-derived payloads. -/
namespace VeriTile.Bench.T01.Fixed.PayloadTrace
open VeriTile.Triton VeriTile.Dist Output
open private sent received copied sender receiver remoteQueue copyState readback from bench.dist.tutorials.T01.Proofs.Output

private theorem fold_frame (xs : List (TileIndex [128])) (dest region : RegionName)
    (off addr : Nat) (values : TileIndex [128] → ℝ) (s : BlockState)
    (apart : ∀ j : TileIndex [128], (dest, off+j.1.val) ≠ (region,addr)) :
    (xs.foldl (fun a j => a.writeMem dest (off+j.1.val) (values j)) s).mem region addr =
      s.mem region addr := by
  induction xs generalizing s with
  | nil => rfl
  | cons j js ih =>
    rw [List.foldl_cons, ih]
    have ne := apart j
    by_cases h : region = dest
    · subst region
      have diff : addr ≠ off + j.1.val := fun e => ne (Prod.ext rfl e.symm)
      simp [BlockState.writeMem,diff]
    · simp [BlockState.writeMem,h]

private theorem writeback_frame (s : DistState) (c : Cta) (i : Nat) (q src dst : RegionName)
    (fromOff toOff : Nat) (p : Addr)
    (apart : ∀ k : Fin 128, ViewName.address (.cta c) dst (toOff+k.val) ≠ p) :
    (s.setView (.cta c) (copied (copyState s c i q) src dst fromOff toOff)).cell p = s.cell p := by
  by_cases visible : ViewName.Visible (.cta c) p
  · let name := ViewName.name (.cta c) p visible
    have inv : ViewName.address (.cta c) name p.offset = p := ViewName.address_name _ _ _
    have ne (j : TileIndex [128]) : (dst, toOff+j.1.val) ≠ (name,p.offset) := by
      intro eqn
      apply apart j.1
      exact (congrArg (fun pair : RegionName × Nat => ViewName.address (.cta c) pair.1 pair.2) eqn).trans inv
    rw [DistState.setView_eq_setSubView,DistState.cell_setSubView_of_visible _ (show (Agent.cta c).cta? = some c by rfl) _ _ visible]
    have frame := fold_frame (TileShape.allIndices [128]) dst name toOff p.offset
      (fun j => (copyState s c i q).readMem src (fromOff+j.1.val))
      ((copyState s c i q).setReg "data" .real [128]
        ⟨fun j => (copyState s c i q).readMemValue .real src (fromOff+j.1.val)⟩) ne
    calc
      _ = (s.block c.rank c.pid).mem name p.offset := by simpa [copied,copyState,registers,name] using frame
      _ = _ := congrArg s.cell inv
  · rw [DistState.setView_eq_setSubView]
    exact DistState.cell_setSubView_of_not_visible _ _ _ _ visible

theorem send_frame {src dst i : Nat} {s t : DistState} (run : sendPhysical src dst s i = some t)
    (p : Addr) (apart : ∀ k : Fin 128, (⟨.global dst,"queue",(i%32)*128+k.val⟩ : Addr) ≠ p) :
    t.cell p = s.cell p := by
  unfold sendPhysical copyState at run
  rw [sent] at run
  cases run
  apply writeback_frame
  intro k
  exact (ViewName.address_name _ (⟨.global dst,"queue",_⟩ : Addr) (ViewName.visible_global _ _ _ _)) ▸ apart k

theorem receive_frame {dst i : Nat} {s t : DistState} (run : receivePhysical dst s i = some t)
    (p : Addr) (apart : ∀ k : Fin 128, (⟨.global dst,"output",i*128+k.val⟩ : Addr) ≠ p) :
    t.cell p = s.cell p := by
  unfold receivePhysical copyState at run
  rw [received] at run
  cases run
  apply writeback_frame
  exact apart


abbrev Item := Fin inputItems
abbrev Lane := Fin tileWidth
def inputAddr {n} (r : Fin n) (i : Item) (k : Lane) : Addr :=
  ⟨.global ((r.val+n-1)%n),"input",i.val*128+k.val⟩
def outputAddr {n} (r : Fin n) (i : Item) (k : Lane) : Addr :=
  ⟨.global r.val,"output",i.val*128+k.val⟩
def queueAddr {n} (r : Fin n) (i : Item) (k : Lane) : Addr :=
  ⟨.global r.val,"queue",(i.val%32)*128+k.val⟩
def key {n} (r : Fin n) (i : Item) := (r,slot i.val)
abbrev empty (i : Item) := emptyWord i

abbrev Turns (n : Nat) := Fin n × Nat → Nat

/-- One quoted, bound payload per turn. Its destination slot has alternating
producer/consumer generations; turns on different slots and ranks may interleave.
The counter is a protocol projection, separate from the physical signal cells. -/
inductive Step (n : Nat) : (DistState × Turns n) → (DistState × Turns n) → Prop where
  | send {s t count} (r : Fin n) (i : Item)
      (turn : count (key r i) = empty i)
      (copy : sendPhysical ((r.val+n-1)%n) r.val s i.val = some t) :
      Step n (s,count) (t,Function.update count (key r i) (empty i+1))
  | receive {s t count} (r : Fin n) (i : Item)
      (turn : count (key r i) = empty i+1)
      (copy : receivePhysical r.val s i.val = some t) :
      Step n (s,count) (t,Function.update count (key r i) (empty i+2))

/-- The immutable predecessor inputs, occupied queue tiles and retired output tiles
represented by a payload-turn count. -/
structure Contents {n} (v : Fin n → Item → Lane → ℝ) (s : DistState) (count : Turns n) : Prop where
  input : ∀ r i k, s.cell (inputAddr r i k) = .real (v r i k)
  queue : ∀ r i k, count (key r i) = empty i+1 → s.cell (queueAddr r i k) = .real (v r i k)
  output : ∀ r i k, empty i+2 ≤ count (key r i) → s.cell (outputAddr r i k) = .real (v r i k)

private theorem same_item {n} {r d : Fin n} {i j : Item}
    (slotEq : key r i = key d j) (genEq : empty i = empty j) : r = d ∧ i = j := by
  have h := congrArg Prod.snd slotEq
  change i.val%32 = j.val%32 at h
  simp only [empty,emptyWord,generation,slots] at genEq
  exact ⟨congrArg Prod.fst slotEq,Fin.ext (by omega)⟩

private theorem queue_distinct {n} {r d : Fin n} {i j : Item}
    (apart : key r i ≠ key d j) (k l : Lane) : queueAddr r i k ≠ queueAddr d j l := by
  intro eqn
  simp only [queueAddr,Addr.mk.injEq,Space.global.injEq,true_and] at eqn
  have hk := k.isLt; have hl := l.isLt
  change k.val < 128 at hk
  change l.val < 128 at hl
  apply apart
  exact Prod.ext (Fin.ext eqn.1) (show i.val%32 = j.val%32 by omega)

private theorem output_distinct {n} {r d : Fin n} {i j : Item}
    (apart : (r,i) ≠ (d,j)) (k l : Lane) : outputAddr r i k ≠ outputAddr d j l := by
  intro eqn
  simp only [outputAddr,Addr.mk.injEq,Space.global.injEq,true_and] at eqn
  have hk := k.isLt; have hl := l.isLt
  change k.val < 128 at hk
  change l.val < 128 at hl
  exact apart (Prod.ext (Fin.ext eqn.1) (Fin.ext (show i.val = j.val by omega)))

/-- Executing a quoted payload preserves the represented physical contents. -/
theorem Contents.after_step {n v s t a b} (step : Step n (s,a) (t,b)) (inv : Contents v s a) :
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
        rw [hit,turn]; simp only [empty,emptyWord,generation,slots] at *; omega
      · rwa [Function.update_of_ne hit] at done
  | receive d j turn run =>
    constructor
    · intro r i k
      exact (receive_frame run _ (fun _ eqn => by exact (by decide : ("output" : RegionName) ≠ "input") (congrArg Addr.region eqn))).trans (inv.input r i k)
    · intro r i k live
      apply (receive_frame run _ (fun _ eqn => by exact (by decide : ("output" : RegionName) ≠ "queue") (congrArg Addr.region eqn))).trans
      apply inv.queue
      by_cases hit : key r i = key d j
      · rw [hit,Function.update_self] at live; simp only [empty,emptyWord,generation,slots] at live; omega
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
          have other : empty i ≠ empty j := fun e => same (Prod.ext (same_item hit e).1 (same_item hit e).2)
          rw [hit,turn]; omega
        · rwa [Function.update_of_ne hit] at done

/-- Every completed interleaving of the two quoted payload slices that follows
the per-slot turn order copies all 2025 × 128 values from the predecessor PE.
The separate source-cursor obligation is to derive these turns from a full S4 Run. -/
theorem output_of_interleaved_payloads {n : Nat} (before after : DistState) (count : Turns n)
    (finiteInput : ∀ (r : Fin n) (i : Item) (k : Lane), ∃ x : ℝ, before.cell (inputAddr r i k) = .real x)
    (steps : Relation.ReflTransGen (Step n) (before,fun _ => 0) (after,count))
    (consumed : ∀ (r : Fin n) (i : Item), empty i+2 ≤ count (key r i)) :
    OutputMatches n before after := by
  classical
  choose v input using finiteInput
  have start : Contents v before (fun _ => 0) := ⟨input,
    by intro _ _ _ h; omega, by intro _ _ _ h; omega⟩
  have reached {a b : DistState × Turns n} (path : Relation.ReflTransGen (Step n) a b)
      (inv : Contents v a.1 a.2) : Contents v b.1 b.2 := by
    induction path with
    | refl => exact inv
    | tail _ st ih => exact Contents.after_step st ih
  intro r i k
  exact ((reached steps start).output r i k (consumed r i)).trans (input r i k).symm

#axiomsClean output_of_interleaved_payloads

private def passed (items pos : Nat) := if pos < 32 then 2*((items+31-pos)/32) else 0

private def scan (n rank upto : Nat) : Turns n := fun (r,pos) =>
  if r.val < rank then passed inputItems pos else if r.val = rank then passed upto pos else 0

private theorem nextCount {n} (r : Fin n) (i : Item) :
    Function.update (scan n r.val i.val) (key r i) (empty i+2) = scan n r.val (i.val+1) := by
  funext ⟨d,pos⟩
  by_cases rank : d = r
  · subst d
    by_cases same : pos = i.val%32
    · subst pos
      rw [show (r,i.val%32) = key r i from rfl,Function.update_self]
      simp [scan,key,slot,slots,passed,empty,emptyWord,generation,slots,Nat.mod_lt _ (by decide : 0 < 32)]; omega
    · rw [Function.update_of_ne (fun eqn => same (congrArg Prod.snd eqn))]
      simp only [scan,lt_self_iff_false,↓reduceIte]
      unfold passed
      split <;> omega
  · rw [Function.update_of_ne (fun e => rank (congrArg Prod.fst e))]
    have diff : d.val ≠ r.val := fun e => rank (Fin.ext e)
    simp [scan,diff]

private theorem oneItem {n} (r : Fin n) (i : Item) (s : DistState) :
    ∃ t, Relation.ReflTransGen (Step n) (s,scan n r.val i.val) (t,scan n r.val (i.val+1)) := by
  have turn : scan n r.val i.val (key r i) = empty i := by
    simp [scan,key,slot,slots,passed,empty,emptyWord,generation,slots,Nat.mod_lt _ (by decide : 0 < 32)]; omega
  obtain ⟨mid,push,_⟩ := sendCell ((r.val+n-1)%n) r.val s i.val 0
  obtain ⟨t,pop,_⟩ := receiveCell r.val mid i.val 0
  refine ⟨t,?_⟩
  have first := Step.send r i turn push
  have second := Step.receive r i (Function.update_self (key r i) (empty i+1) (scan n r.val i.val)) pop
  have both := (Relation.ReflTransGen.single first).tail second
  simpa only [Function.update_idem,nextCount] using both

private theorem oneRank {n} (r : Fin n) (i : Nat) (bound : i ≤ inputItems) (s : DistState) :
    ∃ t, Relation.ReflTransGen (Step n) (s,scan n r.val 0) (t,scan n r.val i) := by
  induction i with
  | zero => exact ⟨s,.refl⟩
  | succ i ih =>
    obtain ⟨mid,pre⟩ := ih (by omega)
    obtain ⟨t,last⟩ := oneItem r ⟨i,by omega⟩ mid
    exact ⟨t,pre.trans last⟩

/-- A witness meeting every completion bound exists for any rank count and
initial memory. The witness traverses whole ranks, sending and receiving each
item in turn; the output theorem independently covers every legal interleaving. -/
theorem complete_payload_trace (n : Nat) (s : DistState) :
    ∃ t count, Relation.ReflTransGen (Step n) (s,fun _ => 0) (t,count) ∧
      ∀ (r : Fin n) (i : Item), empty i+2 ≤ count (key r i) := by
  have zero (p : Nat) : passed 0 p = 0 := by unfold passed; split <;> omega
  have reached (rank : Nat) (bound : rank ≤ n) :
      ∃ t, Relation.ReflTransGen (Step n) (s,fun _ => 0) (t,scan n rank 0) := by
    induction rank with
    | zero =>
      have base : scan n 0 0 = fun _ => 0 := by funext ⟨r,p⟩; simp [scan,zero]
      exact ⟨s,base ▸ Relation.ReflTransGen.refl⟩
    | succ r ih =>
      obtain ⟨mid,pre⟩ := ih (by omega)
      obtain ⟨t,more⟩ := oneRank (⟨r,by omega⟩ : Fin n) inputItems le_rfl mid
      have next : scan n r inputItems = scan n (r+1) 0 := by
        funext ⟨d,p⟩
        simp only [scan,zero]
        split_ifs <;> first | rfl | exact (zero p).symm | omega
      exact ⟨t,next ▸ pre.trans more⟩
  obtain ⟨t,path⟩ := reached n le_rfl
  refine ⟨t,_,path,?_⟩
  intro r i
  have h := i.isLt
  simp [scan,key,slot,slots,r.isLt,passed,empty,emptyWord,generation,slots,Nat.mod_lt _ (by decide : 0 < 32)]
  omega

#axiomsClean complete_payload_trace
end VeriTile.Bench.T01.Fixed.PayloadTrace
