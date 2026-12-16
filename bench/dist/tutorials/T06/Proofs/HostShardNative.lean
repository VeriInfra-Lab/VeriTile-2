import bench.dist.tutorials.T06.Proofs.FullHost

/-! Unsigned #1536, stage 2. Replay the checked K11 bank sweep on each
node, twice, with fresh CTA phase ids and the same physical flag words.
Only K11 lane cursors change. A caller may supply unrelated live cursors. -/
namespace VeriTile.Bench.T06.HostShard
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost LocalReduction NativeBank
open private activeLane from bench.dist.tutorials.T06.Proofs.NativeBankWords
open private Turn.before Turn.after base Turn.inc Turn.change change_bit initialModel planOK finalModel sweep
  readySweep allDone every_member from bench.dist.tutorials.T06.Proofs.NativeBankRun

def native : Agent → Option (List Group) := fun a =>
  match roleOf a with
  | some (.k11 r e t) => some (k11BodyGroups r e t)
  | _ => none

theorem native_at (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    native (k11Lane r e t) = some (k11BodyGroups r e t) := by
  change native (agentOf (.k11 r e t)) = _
  simp [native,roleOf_agentOf]

theorem native_source (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    letI : NativeSite.Placement := ⟨node r⟩
    native (k11Lane r e t) =
      (issuedGroups (localRank r) t).map (List.map (retargetGroup (k11Cta r e))) :=
  (native_at r e t).trans (k11_matches_source r e t).symm

structure Bank where
  n : Fin 2
  e : Fin 2
  deriving DecidableEq

namespace Bank

def who (b : Bank) (u : Participant) := k11Lane (rankAt b.n u.1) b.e u.2
def cta (b : Bank) (i : Fin 2) := k11Cta (rankAt b.n i) b.e
def flag (b : Bank) (q : Fin 2 × Fin 2) := NativeWorld.flag b.n q.1 q.2

theorem distinct {b b' : Bank} {u v : Participant} (h : b.who u = b'.who v) :
    b = b' ∧ u = v := by
  have rank : 2*b.n.val + u.1.val = 2*b'.n.val + v.1.val := congrArg Agent.rankOf h
  simp [who,k11Lane,k11Cta,rankAt] at h
  obtain ⟨⟨r,e⟩,t⟩ := h
  have ne : b.n = b'.n := Fin.ext (by omega)
  have ee : b.e = b'.e := Fin.ext e
  exact ⟨by cases b; cases b'; simp_all,Prod.ext (Fin.ext (by omega)) (Fin.ext t)⟩

theorem cta_inj {b b' : Bank} {i j : Fin 2} (h : b.cta i = b'.cta j) :
    b = b' ∧ i = j := by
  obtain ⟨eq,uv⟩ := distinct (u := (i,0)) (v := (j,0)) (b := b) (b' := b')
    (congrArg (fun c => Agent.thread c 0 0) h)
  exact ⟨eq,congrArg Prod.fst uv⟩

def publish (b : Bank) (r t : Fin 2) : Group :=
  let a := b.who (activeLane r t)
  (⟨a,.wait (.word (b.flag (t,r))) .eq 0 (.atomic .sys .relaxed),.noValue⟩,
    [⟨a,.bump ⟨.word (b.flag (t,r)),.set,1,.atomic .sys .release⟩,.noValue⟩])

def reset (b : Bank) (r t : Fin 2) : Group :=
  let a := b.who (activeLane r t)
  (⟨a,.wait (.word (b.flag (r,t))) .eq 1 (.atomic .sys .acquire),.noValue⟩,
    [⟨a,.bump ⟨.word (b.flag (r,t)),.set,0,.atomic .sys .relaxed⟩,.noValue⟩])

def arr (b : Bank) (u : Participant) := (k11Arrive (rankAt b.n u.1) b.e u.2).1
def leave (b : Bank) (u : Participant) := (k11Wait (rankAt b.n u.1) b.e u.2).1

def log (b : Bank) (t : Turn) : History :=
  match t with
  | .publish r k => groupLog (b.who t.who) (b.publish r k)
  | .reset r k => groupLog (b.who t.who) (b.reset r k)
  | .arrive u => groupLog (b.who u) (b.arr u,[])
  | .leave u => groupLog (b.who u) (b.leave u,[])
  | .finish u => [segOf (b.who u)]

def count (b : Bank) (h : History) (i : Fin 2) :=
  Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) (.phase (b.cta i) 0)

private theorem body_exposed (b : Bank) (r t : Fin 2) :
    native (b.who (activeLane r t)) =
      some [b.publish r t,b.reset r t,(b.arr (activeLane r t),[]),(b.leave (activeLane r t),[])] := by
  rw [show b.who (activeLane r t) = k11Lane (rankAt b.n r) b.e (activeLane r t).2 by rfl,native_at]
  have nn : node (rankAt b.n r) = b.n := by generalize b.n = n; fin_cases n <;> fin_cases r <;> rfl
  have ll : localRank (rankAt b.n r) = r := by generalize b.n = n; fin_cases n <;> fin_cases r <;> rfl
  simp [k11BodyGroups,k11Send,k11Recv,activeLane,t.isLt,nn,ll,publish,reset,who,flag,arr,leave,k11Arrive,k11Wait]

private theorem turnRun (b : Bank) (w : CellWrites) (s : Config Nat) (t : Turn)
    (pc : s.pc (b.who t.who) = some (.ready (Turn.before t)))
    (require : match t with
      | .publish r k => (s.mem.cell (b.flag (k,r))).readAs .nat = some 0
      | .reset r k => (s.mem.cell (b.flag (r,k))).readAs .nat = some 1
      | .leave u => 128 ≤ b.count s.history u.1
      | _ => True)
    (idle : s.pending = []) (quiet : Quiet s.history) :
    ∃ cs f, Run (lineLaunch native w) s cs f ∧ (∀ d ∈ cs, d = .agent (b.who t.who)) ∧
      After s f (b.who t.who) (@Turn.change ⟨b.n⟩ t w s.mem) (b.log t) ((Turn.after t).map Cursor.ready) := by
  have gs (u : Participant) : native (b.who u) = some (k11BodyGroups (rankAt b.n u.1) b.e u.2) :=
    native_at _ _ _
  cases t with
  | publish r t =>
    obtain ⟨f,rr,h⟩ := turn2E (script := native) (w := w) (s := s) (n := 0)
      (x := (b.publish r t).1)
      (y := ⟨b.who (activeLane r t),.bump ⟨.word (b.flag (t,r)),.set,1,.atomic .sys .release⟩,.noValue⟩)
      pc (b.body_exposed r t) rfl
      (by simp [publish,who,k11Lane,Agent.within,Turn.who]) (by simp [who,k11Lane,Agent.within,Turn.who])
      (by intro k p m h; simp [publish,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      (by intro k p m h; simp [Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      idle quiet (by intro tr; simp [publish]) (fire_waitWord require rfl) fire_set
    exact ⟨_,f,rr,by simp,h⟩
  | reset r t =>
    obtain ⟨f,rr,h⟩ := turn2E (script := native) (w := w) (s := s) (n := 1)
      (x := (b.reset r t).1)
      (y := ⟨b.who (activeLane r t),.bump ⟨.word (b.flag (r,t)),.set,0,.atomic .sys .relaxed⟩,.noValue⟩)
      pc (b.body_exposed r t) rfl
      (by simp [reset,who,k11Lane,Agent.within,Turn.who]) (by simp [who,k11Lane,Agent.within,Turn.who])
      (by intro k p m h; simp [reset,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      (by intro k p m h; simp [Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨_,rfl⟩)
      idle quiet (by intro tr; simp [reset]) (fire_waitWord require rfl) fire_set
    exact ⟨_,f,rr,by simp,h⟩
  | arrive u =>
    obtain ⟨f,rr,h⟩ := turn1E (script := native) (w := w) (s := s) (n := base u) (x := b.arr u)
      pc (gs u) (by by_cases h : u.2.val < 2 <;> simp [k11BodyGroups,base,h,arr,k11Arrive])
      (by simp [arr,k11Arrive,who,k11Lane,Agent.within,Turn.who])
      (by intro k p md h; simp [arr,k11Arrive,Event.accesses,Bump.accesses] at h)
      idle quiet fire_phaseAdd
    exact ⟨_,f,rr,by simp,h⟩
  | leave u =>
    obtain ⟨f,rr,h⟩ := turn1E (script := native) (w := w) (s := s) (n := base u+1) (x := b.leave u)
      pc (gs u) (by by_cases h : u.2.val < 2 <;> simp [k11BodyGroups,base,h,leave,k11Wait])
      (by simp [leave,k11Wait,who,k11Lane,Agent.within,Turn.who])
      (by intro k p md h; simp [leave,k11Wait,Event.accesses] at h)
      idle quiet (fire_phaseWait (v := b.count s.history u.1) (by
        simp [Machine.trace,segOf,Occurrence.event?,count,cta,Counter.value,Launch.initialCount,lineLaunch]; rfl) require)
    exact ⟨_,f,rr,by simp,h⟩
  | finish u =>
    obtain ⟨f,rr,h⟩ := finishE (script := native) (w := w) pc (gs u)
      (by by_cases h : u.2.val < 2 <;> simp [Turn.before,k11BodyGroups,base,h])
    exact ⟨_,f,rr,by simp,h⟩

/-- Prefixes contain the native events and memory-only segments. They
never modify a delivery count or a world barrier and have no puts. -/
def NativeEvent : Event → Prop
  | .wait .. => True
  | .bump ⟨.phase ..,_,_,_⟩ | .bump ⟨.word _,_,_,_⟩ => True
  | _ => False

def NativeTrace (h : History) := ∀ x ∈ h.filterMap Occurrence.event?, NativeEvent x.2

theorem native_quiet {h} (ok : NativeTrace h) : Quiet h := by
  intro e he t bad
  have p := ok e he
  rw [bad] at p
  exact p

theorem trace_append {h k} (a : NativeTrace h) (b : NativeTrace k) : NativeTrace (h ++ k) := by
  intro x hx
  rw [List.filterMap_append,List.mem_append] at hx
  exact hx.elim (a x) (b x)

theorem trace_turn (b : Bank) (t : Turn) : NativeTrace (b.log t) := by
  cases t <;> simp [log,NativeTrace,groupLog,publish,reset,arr,leave,k11Arrive,k11Wait,
    segOf,Occurrence.event?,NativeEvent]

private theorem phase (b k : Bank) (h : History) (t : Turn) (i : Fin 2) :
    k.count (h ++ b.log t) i = k.count h i + if k = b then Turn.inc t i else 0 := by
  cases t with
  | arrive u =>
    have eq : k11Cta (rankAt b.n u.1) b.e = k.cta i ↔ k = b ∧ i = u.1 := by
      constructor
      · intro hit; obtain ⟨rfl,rfl⟩ := cta_inj (b := k) (b' := b) (j := u.1) hit.symm; simp
      · rintro ⟨rfl,rfl⟩; rfl
    simp [count,log,Turn.inc,arr,k11Arrive,groupLog,segOf,Occurrence.event?,
      Counter.value,List.foldl_append,Event.bump?,SignalOp.apply,eq]
    split_ifs <;> simp_all
  | _ =>
    simp [count,log,Turn.inc,publish,reset,leave,k11Wait,groupLog,segOf,Occurrence.event?,
      Counter.value,List.foldl_append,Event.bump?]

private structure At (b : Bank) (m : Model) (init s : Config Nat) : Prop where
  pc : ∀ u, s.pc (b.who u) = (m.pc u).map Cursor.ready
  off : ∀ a, (∀ u, b.who u ≠ a) → s.pc a = init.pc a
  bits : ∀ q, (s.mem.cell (b.flag q)).readAs .nat = some (m.bit q)
  frame : ∀ p, (∀ q, b.flag q ≠ p) → s.mem.cell p = init.mem.cell p
  count : ∀ r, b.count s.history r = m.count r
  other : ∀ k : Bank, k ≠ b → ∀ i, k.count s.history i = k.count init.history i
  idle : s.pending = []
  trace : NativeTrace s.history

private theorem replay (b : Bank) (w : CellWrites) (init s : Config Nat) (m : Model)
    (rep : b.At m init s) (ts : List Turn) (valid : planOK m ts) :
    ∃ cs f, Run (lineLaunch native w) s cs f ∧
      (∀ d ∈ cs, ∃ u, d = .agent (b.who u)) ∧ b.At (finalModel m ts) init f ∧
      f.history = s.history ++ ts.flatMap b.log := by
  induction ts generalizing m s with
  | nil => exact ⟨[],s,.nil s,by simp,rep,by simp⟩
  | cons t ts ih =>
    obtain ⟨on,next⟩ := Bool.and_eq_true_iff.mp valid
    obtain ⟨yes,go⟩ := Bool.and_eq_true_iff.mp on
    have ready : s.pc (b.who t.who) = some (.ready (Turn.before t)) := by
      rw [rep.pc,beq_iff_eq.mp yes]; rfl
    obtain ⟨cs,f,rr,only_,g⟩ := b.turnRun w s t ready (by
      cases t with
      | publish r k => exact (rep.bits (k,r)).trans (congrArg some (beq_iff_eq.mp go))
      | reset r k => exact (rep.bits (r,k)).trans (congrArg some (beq_iff_eq.mp go))
      | leave u => change 128 ≤ b.count s.history u.1; rw [rep.count]; exact of_decide_eq_true go
      | _ => trivial) rep.idle (native_quiet rep.trace)
    have good : b.At (t.advance m) init f := by
      refine ⟨?_,?_,?_,?_,?_,?_,g.pending.trans rep.idle,?_⟩
      · intro u; rw [g.pc]
        by_cases e : u = t.who
        · subst u; simp [Turn.advance]
        · rw [Function.update_of_ne (fun h => e (distinct h).2)]
          simpa [Turn.advance,Function.update_of_ne e] using rep.pc u
      · intro a off; rw [g.pc,Function.update_of_ne (Ne.symm (off t.who))]; exact rep.off a off
      · intro q; rw [g.mem]; exact @change_bit ⟨b.n⟩ q t w s m rep.bits
      · intro p outside; rw [g.mem]
        cases t with
        | publish r k => exact (w.read_other _ _ _ _ (Ne.symm (outside (k,r)))).trans (rep.frame p outside)
        | reset r k => exact (w.read_other _ _ _ _ (Ne.symm (outside (r,k)))).trans (rep.frame p outside)
        | _ => exact rep.frame p outside
      · intro i; rw [g.history,phase,rep.count,if_pos rfl]; rfl
      · intro k ne i; rw [g.history,phase,if_neg ne, Nat.add_zero,rep.other k ne]
      · rw [g.history]; exact trace_append rep.trace (trace_turn b t)
    obtain ⟨ds,u,rest,choices,last,logs⟩ := ih f _ good next
    refine ⟨_,u,appendRuns' rr rest,?_,last,by simp [logs,g.history,List.append_assoc]⟩
    intro d hd
    rcases List.mem_append.mp hd with left | right
    · exact ⟨_,only_ d left⟩
    · exact choices d right

def history (b : Bank) : History := sweep.flatMap b.log

structure Done (b : Bank) (s t : Config Nat) : Prop where
  pc : ∀ u, t.pc (b.who u) = none
  off : ∀ a, (∀ u, b.who u ≠ a) → t.pc a = s.pc a
  reset : ∀ q, (t.mem.cell (b.flag q)).readAs .nat = some 0
  frame : ∀ p, (∀ q, b.flag q ≠ p) → t.mem.cell p = s.mem.cell p
  other : ∀ k : Bank, k ≠ b → ∀ i, k.count t.history i = k.count s.history i
  idle : t.pending = []
  trace : NativeTrace t.history
  records : t.history = s.history ++ b.history

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
private theorem resetBits : ∀ q, (finalModel initialModel sweep).bit q = 0 := by
  rintro ⟨r,t⟩; fin_cases r <;> fin_cases t <;> decide +kernel

theorem run (b : Bank) (w : CellWrites) (s : Config Nat)
    (pc : ∀ u, s.pc (b.who u) = some (.ready 0))
    (bits : ∀ q, (s.mem.cell (b.flag q)).readAs .nat = some 0)
    (count : ∀ i, b.count s.history i = 0) (idle : s.pending = []) (trace : NativeTrace s.history) :
    ∃ cs f, Run (lineLaunch native w) s cs f ∧
      (∀ d ∈ cs, ∃ u, d = .agent (b.who u)) ∧ b.Done s f := by
  have start : b.At initialModel s s :=
    ⟨pc,fun _ _ => rfl,bits,fun _ _ => rfl,count,fun _ _ _ => rfl,idle,trace⟩
  obtain ⟨cs,f,run_,choices,rep,hist⟩ := b.replay w s s _ start _ readySweep
  refine ⟨cs,f,run_,choices,?_,rep.off,?_,rep.frame,rep.other,rep.idle,rep.trace,hist⟩
  · intro u
    have off := List.all_eq_true.mp allDone u (every_member u)
    rw [rep.pc,Option.isNone_iff_eq_none.mp off]; rfl
  · intro q; rw [rep.bits,resetBits]

#axiomsClean native_source
#print_trust_assumptions native_source
#axiomsClean run
#print_trust_assumptions run

end Bank
end VeriTile.Bench.T06.HostShard
