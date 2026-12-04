import bench.dist.tutorials.T06.K11Offset

/-! T06:314–346 invokes the native K11 once per target node on the same
context. CO:241–242 allocates and zeroes the signed int32 flag bank;
CO:154–168 implements the native two guarded CAS groups. This projection
keeps the two groups that write PE3 flag[0] and composes them across calls.
CUDA stream order identifies successive invocations of a logical lane.
The native spin/CAS lowering uses A3 and A8. The remaining flag words and
the surrounding CTA, scatter, reduction and host handoffs are separate. -/
namespace VeriTile.Bench.T06.NativeRounds
open VeriTile.Dist VeriTile.Bench.T06.K11Offset
open VeriTile.Tests.E2ReadsFromDetermined
open private physical send recv emit from bench.dist.tutorials.T06.K11Offset

abbrev sender := lane 0 1
abbrev receiver := lane 1 0
abbrev flag := word 1 0

private theorem different : receiver ≠ sender := by decide

/-- The same physical source cuts are selected in every host loop iteration. -/
noncomputable def groups (rounds : Nat) (a : Agent) : Option (List Group) := do
  let publish ← physical 0 1 4 >>= (·[0]?)
  let consume ← physical 1 0 4 >>= (·[1]?)
  if a = sender then return List.replicate rounds publish
  else if a = receiver then return List.replicate rounds consume
  else none

noncomputable def launch (rounds : Nat) (w : CellWrites) := lineLaunch (groups rounds) w

private theorem scripts (n : Nat) (a : Agent) : groups n a =
    if a = sender then some (List.replicate n (send 0 1))
    else if a = receiver then some (List.replicate n (recv 1 0)) else none := by
  unfold groups
  rw [matching_cuts.1,matching_cuts.2]
  rfl

def cycleLog := groupLog sender (send 0 1) ++ groupLog receiver (recv 1 0)

private theorem publish {n j : Nat} (lt : j < n) (w : CellWrites) (s : Config Nat)
    (ready : s.pc sender = some (.ready j)) (idle : s.pending = []) (quiet : Quiet s.history)
    (zero : (s.mem.cell flag).readAs .nat = some 0) :
    ∃ f, Run (launch n w) s [.agent sender,.agent sender] f ∧
      After s f sender (w.put s.mem flag (.of .nat 1)) (groupLog sender (send 0 1)) (some (.ready (j+1))) := by
  apply turn2E (gs := List.replicate n (send 0 1)) (x := (send 0 1).1)
    (y := emit sender (.bump ⟨.word flag,.set,1,.atomic .sys .release⟩)) ready
    (by simp [scripts]) (by simp [lt]; rfl)
    (by simp [send,emit,lane,Agent.within]) (by simp [emit,lane,Agent.within])
    (by intro k p m h; simp [send,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    (by intro k p m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    idle quiet (by intro t; simp [send,emit]) (fire_waitWord zero (by rfl)) fire_set

private theorem consume {n j : Nat} (lt : j < n) (w : CellWrites) (s : Config Nat)
    (ready : s.pc receiver = some (.ready j)) (idle : s.pending = []) (quiet : Quiet s.history)
    (one : (s.mem.cell flag).readAs .nat = some 1) :
    ∃ f, Run (launch n w) s [.agent receiver,.agent receiver] f ∧
      After s f receiver (w.put s.mem flag (.of .nat 0)) (groupLog receiver (recv 1 0)) (some (.ready (j+1))) := by
  apply turn2E (gs := List.replicate n (recv 1 0)) (x := (recv 1 0).1)
    (y := emit receiver (.bump ⟨.word flag,.set,0,.atomic .sys .relaxed⟩)) ready
    (by simp [scripts,different]) (by simp [lt]; rfl)
    (by simp [recv,emit,lane,Agent.within]) (by simp [emit,lane,Agent.within])
    (by intro k p m h; simp [recv,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    (by intro k p m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    idle quiet (by intro t; simp [recv,emit]) (fire_waitWord one (by rfl)) fire_set

/-- A prefix with j complete release/acquire/reset handshakes has returned the
initial zero, and every different cell still holds its input value. The log
names all six occurrences of each round, including both actual EQ waits. -/
structure Boundary (init : DistState) (j : Nat) (f : Config Nat) : Prop where
  senderPC : f.pc sender = some (.ready j)
  receiverPC : f.pc receiver = some (.ready j)
  others : ∀ a, a ≠ sender → a ≠ receiver → f.pc a = none
  idle : f.pending = []
  history : f.history = (List.replicate j cycleLog).flatten
  quiet : Quiet f.history
  zero : (f.mem.cell flag).readAs .nat = some 0
  frame : ∀ p, p ≠ flag → f.mem.cell p = init.cell p

private theorem advance {n j : Nat} (lt : j < n) (w : CellWrites) (init : DistState)
    (f : Config Nat) (old : Boundary init j f) :
    ∃ sched t, Run (launch n w) f sched t ∧ Boundary init (j+1) t := by
  obtain ⟨p,rp,hp⟩ := publish lt w f old.senderPC old.idle old.quiet old.zero
  have qp : Quiet p.history := by
    rw [hp.history]; apply quiet_append old.quiet
    simp [Quiet,groupLog,segOf,Occurrence.event?,send,emit]
  obtain ⟨t,rr,hr⟩ := consume lt w p (by rw [hp.pc,Function.update_of_ne different]; exact old.receiverPC)
    (hp.pending.trans old.idle) qp (by rw [hp.mem,w.read_same]; rfl)
  refine ⟨_,t,appendRuns' rp rr,?_,?_,?_,hr.pending.trans (hp.pending.trans old.idle),?_,?_,?_,?_⟩
  · rw [hr.pc,Function.update_of_ne different.symm,hp.pc,Function.update_self]
  · rw [hr.pc,Function.update_self]
  · intro a hs hd; rw [hr.pc,Function.update_of_ne hd,hp.pc,Function.update_of_ne hs]; exact old.others _ hs hd
  · rw [hr.history,hp.history,old.history,List.replicate_succ',List.flatten_append]
    simp [cycleLog,List.append_assoc]
  · rw [hr.history]; apply quiet_append qp
    simp [Quiet,groupLog,segOf,Occurrence.event?,recv,emit]
  · rw [hr.mem,w.read_same]; rfl
  · intro x ne; rw [hr.mem,w.read_other _ _ _ _ ne,hp.mem,w.read_other _ _ _ _ ne,old.frame x ne]

theorem reaches_boundary (n j : Nat) (le : j ≤ n) (w : CellWrites) (init : DistState)
    (zero : (init.cell flag).readAs .nat = some 0) :
    ∃ sched f, Run (launch n w) ((launch n w).initial init) sched f ∧ Boundary init j f := by
  induction j with
  | zero =>
    refine ⟨[],_,.nil _,?_,?_,?_,rfl,rfl,?_,zero,by simp [Launch.initial]⟩
    · simp [launch,Launch.initial,lineLaunch,scripts]
    · simp [launch,Launch.initial,lineLaunch,scripts,different]
    · intro a hs hd; simp [launch,Launch.initial,lineLaunch,scripts,hs,hd]
    · simp [Launch.initial,Quiet]
  | succ j ih =>
    obtain ⟨cs,f,rr,h⟩ := ih (by omega)
    obtain ⟨cs',t,rr',h'⟩ := advance (by omega : j < n) w init f h
    exact ⟨_,t,appendRuns' rr rr',h'⟩

/-- The two projected physical lanes terminate after any number of source
calls. The control-only termination steps leave the same flag value and frame. -/
theorem complete_rounds (n : Nat) (w : CellWrites) (init : DistState)
    (zero : (init.cell flag).readAs .nat = some 0) :
    ∃ cs f, Run (launch n w) ((launch n w).initial init) cs f ∧ Complete f ∧
      f.history = (List.replicate n cycleLog).flatten ++ [segOf sender, segOf receiver] ∧
      (f.mem.cell flag).readAs .nat = some 0 ∧ ∀ p, p ≠ flag → f.mem.cell p = init.cell p := by
  obtain ⟨cs,t,rr,h⟩ := reaches_boundary n n (le_refl n) w init zero
  obtain ⟨u,rs,hs⟩ := finishE (script := groups n) (w := w) (gs := List.replicate n (send 0 1)) h.senderPC (by simp [scripts]) (by simp)
  have ready : u.pc receiver = some (.ready n) := by rw [hs.pc,Function.update_of_ne different]; exact h.receiverPC
  obtain ⟨f,rd,hd⟩ := finishE (script := groups n) (w := w) (gs := List.replicate n (recv 1 0)) ready (by simp [scripts,different]) (by simp)
  refine ⟨_,f,appendRuns' (appendRuns' rr rs) rd,⟨?_,by rw [hd.pending,hs.pending,h.idle]; simp⟩,?_,?_,?_⟩
  · intro a; by_cases d : a = receiver
    · subst a; rw [hd.pc,Function.update_self]
    · rw [hd.pc,Function.update_of_ne d,hs.pc]
      by_cases e : a = sender
      · subst a; exact Function.update_self ..
      · rw [Function.update_of_ne e]; exact h.others _ e d
  · simp [hd.history,hs.history,h.history,List.append_assoc]
  · rw [hd.mem,hs.mem]; exact h.zero
  · rw [hd.mem,hs.mem]; exact h.frame

private theorem atCycle (pre post : History) (k : Nat) (lt : k < 6) :
    (pre ++ cycleLog ++ post)[pre.length+k]? = cycleLog[k]? := by
  rw [List.append_assoc,List.getElem?_append_right (by omega),Nat.add_sub_cancel_left,
      List.getElem?_append_left (by change k < 6; exact lt)]

/-- The physical acquire reads the matching round's release, even if the very
same word was reused earlier or will be used later. -/
theorem current_release (l : Launch P) (payload : Addr) (pre post : History) :
    let h := pre ++ cycleLog ++ post
    ReadsFrom h (pre.length+2) (pre.length+4) (.word flag) ∧
      DirectHB l h payload (pre.length+2) (pre.length+4) := by
  intro h
  have rel := atCycle pre post 2 (by decide)
  have acq := atCycle pre post 4 (by decide)
  have rf : ReadsFrom h (pre.length+2) (pre.length+4) (.word flag) := by
    refine ⟨by omega,?_,by simp [Counter.IsBarrier]⟩
    intro k z lo hi hz kind md ax writes
    have eq : k = pre.length+3 := by omega
    subst k
    change (pre ++ cycleLog ++ post)[pre.length+3]? = some z at hz
    rw [atCycle pre post 3 (by decide)] at hz
    have seg : z = segOf receiver := (Option.some.inj hz).symm
    subst z
    cases kind <;> cases md <;> simp [segOf,Occurrence.access] at ax
  refine ⟨rf,?_⟩
  refine ⟨_,_,rel,acq,by omega,.inr (.inr (.inr (.inl
    ⟨_,_,.word flag,.atomic .sys .release,rfl,rfl,rfl,rf,_,.atomic .sys .release,.atomic .sys .acquire,
     rfl,rfl,by simp [Mode.Pairs,MemOrder.releases,MemOrder.acquires,Scope.covers]⟩)))⟩

/-- A completed first-round reset blocks a reads-from attribution to that old
release. In particular the second round cannot borrow the first publication. -/
theorem previous_release_excluded (pre post : History) :
    ¬ ReadsFrom (pre ++ cycleLog ++ cycleLog ++ post)
      (pre.length+2) (pre.length+10) (.word flag) := by
  intro rf
  have atReset := atCycle pre (cycleLog ++ post) 5 (by decide)
  have hit : (pre ++ cycleLog ++ cycleLog ++ post)[pre.length+5]? =
      some (.issued receiver (emit receiver (.bump ⟨.word flag,.set,0,.atomic .sys .relaxed⟩))) := by
    simpa only [List.append_assoc] using atReset
  have forbid := rf.2.1 _ _ (by omega : pre.length+2 < pre.length+5) (by omega : pre.length+5 < pre.length+10) hit
  have bad := forbid .store (.atomic .sys .relaxed) (by simp [Occurrence.access,emit,Event.accesses,Bump.accesses,SignalOp.kind]) rfl
  cases bad.1

/-- Values installed on this actual PE3 word, retaining only writes. -/
def writtenBit : Occurrence → Option Bool
  | .issued _ ⟨_, .bump ⟨.word p, .set, value, _⟩, _⟩ =>
      if p = flag then some (value == 1) else none
  | _ => none

/-- False is the physical zero before the first publication and after each
reset. An alternating history can have one outstanding publication. -/
inductive Alternates : List Bool → Bool → Prop
  | empty : Alternates [] Bool.false
  | publish {writes} : Alternates writes Bool.false → Alternates (writes ++ [Bool.true]) Bool.true
  | clear {writes} : Alternates writes Bool.true → Alternates (writes ++ [Bool.false]) Bool.false

def AlternatingState (s : Config Nat) : Prop :=
  ∃ bit : Bool, Alternates (s.history.filterMap writtenBit) bit ∧
    (s.mem.cell flag).readAs .nat = some (if bit then 1 else 0)

private theorem member_group {n : Nat} {a : Agent} {gs : List Group} {g : Group}
    (h : groups n a = some gs) (mem : g ∈ gs) :
    (a = sender ∧ g = send 0 1) ∨ (a = receiver ∧ g = recv 1 0) := by
  rw [scripts] at h
  split at h
  · obtain rfl := Option.some.inj h
    exact Or.inl ⟨by assumption,(List.mem_replicate.mp mem).2⟩
  · split at h
    · obtain rfl := Option.some.inj h
      exact Or.inr ⟨by assumption,(List.mem_replicate.mp mem).2⟩
    · contradiction

private theorem noInitiate (n : Nat) : NoInit (groups n) := by
  intro a gs hg g h x hx t
  rcases member_group hg h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  all_goals simp [send,recv] at hx; rcases hx with rfl | rfl <;> simp [emit]

private theorem preserves_alternation {n : Nat} {w : CellWrites} {init : DistState} {s f : Config Nat}
    {c : Choice} (inv : LineInv (groups n) w init s) (alt : AlternatingState s)
    (st : step (launch n w) s c f) : AlternatingState f := by
  obtain ⟨bit,pattern,value⟩ := alt
  cases st with
  | @segment a pc seg m atPC code owner access success =>
    subst code; obtain rfl : s.mem = m := Option.some.inj success
    exact ⟨bit,by simpa [writtenBit,segOf] using pattern,value⟩
  | @fire a h tl k final vs atPC owner events =>
    have log := inv.log a
    rw [atPC] at log
    obtain ⟨gs,j,hgs,atGroup,_,_⟩ := log
    have ni := noInitiate n a gs hgs (h,tl) (List.mem_of_getElem? atGroup)
    obtain ⟨hist,_,mem,enabled⟩ := group_effect events ni inv.pending inv.mem
    rcases member_group hgs (List.mem_of_getElem? atGroup) with ⟨rfl, pair⟩ | ⟨rfl, pair⟩
    all_goals cases pair
    · have ok := enabled 0 _ (by rfl) _ _ _ _ rfl
      obtain ⟨old,hv,eq⟩ := ok
      change old = 0 at eq
      change ((memOf w init (s.history ++ [])).cell flag).readAs .nat = some old at hv
      rw [List.append_nil,← inv.mem,value] at hv
      cases bit
      · refine ⟨Bool.true,?_,?_⟩
        · change Alternates (final.history.filterMap writtenBit) Bool.true
          rw [hist]; simpa [send,emit,writtenBit] using pattern.publish
        · change (final.mem.cell flag).readAs .nat = some 1
          rw [mem,hist]; simp [emit,memOf,List.foldl_append,effect,SignalOp.apply,w.read_same]
      · simp_all
    · have ok := enabled 0 _ (by rfl) _ _ _ _ rfl
      obtain ⟨old,hv,eq⟩ := ok
      change old = 1 at eq
      change ((memOf w init (s.history ++ [])).cell flag).readAs .nat = some old at hv
      rw [List.append_nil,← inv.mem,value] at hv
      cases bit
      · simp_all
      · refine ⟨Bool.false,?_,?_⟩
        · change Alternates (final.history.filterMap writtenBit) Bool.false
          rw [hist]; simpa [recv,emit,writtenBit] using pattern.clear
        · change (final.mem.cell flag).readAs .nat = some 0
          rw [mem,hist]; simp [emit,memOf,List.foldl_append,effect,SignalOp.apply,w.read_same]
  | deliver outstanding => simp [inv.pending] at outstanding

/-- Every schedule prefix, including ones where the next CAS is parked,
alternates publication and reset on the shared word. No two publications or
two consumptions can succeed consecutively on this allocation. -/
theorem every_prefix {n : Nat} {w : CellWrites} {init : DistState} {sched s}
    (zero : (init.cell flag).readAs .nat = some 0)
    (run : Run (launch n w) ((launch n w).initial init) sched s) : AlternatingState s := by
  have initial : AlternatingState ((launch n w).initial init) := ⟨Bool.false,.empty,zero⟩
  suffices ∀ {s t : Config Nat} {cs}, Run (launch n w) s cs t →
      LineInv (groups n) w init s → AlternatingState s → AlternatingState t from
    this run (lineInitial _ _ _) initial
  intro s t cs rr; induction rr with
  | nil => exact fun _ h => h
  | cons step _ ih => exact fun inv h => ih (lineStep (noInitiate _) inv step) (preserves_alternation inv h step)

private theorem write_owner {n : Nat} {w : CellWrites} {init : DistState} {f : Config Nat}
    (inv : LineInv (groups n) w init f) {x : Occurrence} (hx : x ∈ f.history) {b : Bool}
    (atWord : writtenBit x = some b) : x.program? = some (if b then sender else receiver) := by
  obtain ⟨a,own⟩ := inv.progs _ hx
  have mem : x ∈ filterA a f.history := by simp [filterA,hx,own]
  rcases agentLog_mem (inv.log a) mem with rfl | ⟨gs,hg,g,member,e,he,rfl⟩
  · simp [segOf,writtenBit] at atWord
  · rcases member_group hg member with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
    all_goals simp [send,recv] at he; rcases he with rfl | rfl
    all_goals simp [writtenBit,emit] at atWord
    all_goals subst b; rfl

private theorem count_own (a : Agent) (b : Bool) (h : History)
    (own : ∀ x ∈ h, writtenBit x = some b → x.program? = some a) :
    (h.filterMap writtenBit).count b = ((filterA a h).filterMap writtenBit).count b := by
  induction h with
  | nil => rfl
  | cons x xs ih =>
    have tail := ih (fun y mem => own y (by simp [mem]))
    by_cases owner : x.program? = some a
    · cases val : writtenBit x <;> simp [filterA,owner,val,List.count_cons] at tail ⊢ <;> omega
    · have off : writtenBit x ≠ some b := fun eq => owner (own x (by simp) eq)
      cases val : writtenBit x with
      | none => simpa [filterA,owner,val,List.filterMap_cons] using tail
      | some t =>
        have ne : t ≠ b := by intro eq; subst t; exact off val
        simpa [filterA,owner,val,List.filterMap_cons,ne,Ne.symm ne] using tail

private theorem full_count (a : Agent) (g : Group) (b : Bool) (n : Nat)
    (one : ((groupLog a g).filterMap writtenBit).count b = 1) :
    ((fullLog a (List.replicate n g)).filterMap writtenBit).count b = n := by
  have noFinish : writtenBit (segOf a) = none := rfl
  simp [fullLog,logUpTo,noFinish]
  induction n with
  | zero => simp
  | succ n ih => simp [List.replicate_succ,one,ih,Nat.add_comm]

private theorem balance {xs : List Bool} {b : Bool} (alt : Alternates xs b) :
    xs.count Bool.true = xs.count Bool.false + (if b then 1 else 0) := by
  induction alt with
  | empty => decide
  | publish _ ih => simp at ih ⊢; omega
  | clear _ ih => simp at ih ⊢; omega

/-- For every completed schedule the word contains its initial zero again.
All n real releases and all n acquire/resets occurred on the same cell. -/
theorem every_completion {n : Nat} {w : CellWrites} {init : DistState} {sched f}
    (zero : (init.cell flag).readAs .nat = some 0)
    (run : Run (launch n w) ((launch n w).initial init) sched f) (done_ : Complete f) :
    (f.history.filterMap writtenBit).count Bool.true = n ∧
    (f.history.filterMap writtenBit).count Bool.false = n ∧ (f.mem.cell flag).readAs .nat = some 0 := by
  obtain ⟨inv,log⟩ := lineComplete (noInitiate n) run done_
  have publications := count_own sender Bool.true f.history (fun x hx eq => write_owner inv hx eq)
  have resets := count_own receiver Bool.false f.history (fun x hx eq => write_owner inv hx eq)
  rw [log sender,scripts] at publications
  rw [log receiver,scripts] at resets
  simp only [↓reduceIte,different] at publications resets
  rw [full_count _ _ _ n (by decide)] at publications resets
  obtain ⟨bit,pattern,value⟩ := every_prefix zero run
  refine ⟨publications,resets,?_⟩
  have eq := balance pattern
  cases bit
  · exact value
  · simp [publications,resets] at eq

#axiomsClean reaches_boundary
#axiomsClean complete_rounds
#axiomsClean current_release
#axiomsClean previous_release_excluded
#axiomsClean every_prefix
#axiomsClean every_completion
end VeriTile.Bench.T06.NativeRounds
