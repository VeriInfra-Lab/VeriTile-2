import bench.dist.tutorials.T06.Proofs.FullHostMasked
import bench.dist.tutorials.T06.Proofs.FullHostSimulation

/-! Unsigned #1536. Bidirectional scheduler simulation. One launch
contains the original agents and all sixty extra K14 CTAs. A choice of
an extra CTA projects to no choice; every other choice, including delivery
at a shifted ticket, projects and lifts. -/
namespace VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Dist VeriTile.Triton
noncomputable section

def markerWait (x : Reader) := acq x.actor (FourStream.marker x.rank)

def waiting (x : Reader) : Cursor Nat :=
  .waiting (markerWait x) [] (fun _ => 1)

def Allowed (x : Reader) (c : Option (Cursor Nat)) : Prop :=
  c = none ∨ c = some (.ready 0) ∨ c = some (waiting x) ∨ c = some (.ready 1)

def project (pc : Agent → Option (Cursor Nat)) (a : Agent) :=
  if (readerOf a).isSome then none else pc a

structure Joined (s t : Config Nat) (f : Nat → Nat) : Prop extends Sim s.toMachine t.toMachine f where
  same : s.pc = project t.pc
  allowed : ∀ x : Reader, Allowed x (t.pc x.actor)

theorem sameLaunch (w : CellWrites) : Same (FullHost.launch Bool.false w) (launch w) :=
  ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem oldProg (w : CellWrites) {a} (h : readerOf a = none) :
    (launch w).program a = (FullHost.launch Bool.false w).program a := by simp [launch,h]

namespace Joined
variable {s t : Config Nat} {f : Nat → Nat} {w : CellWrites}

theorem init (w : CellWrites) (d : DistState) :
    Joined ((FullHost.launch Bool.false w).initial d) ((launch w).initial d) id where
  pad := Pad.empty
  mem := rfl
  pend := rfl
  past := by simp [Launch.initial]
  same := by
    funext a
    cases h : readerOf a with
    | none => simp [Launch.initial, launch, project, h]
    | some x =>
      have no := separate x
      rw [actor_reader h] at no
      simp [Launch.initial, project, h, FullHost.launch, no]
  allowed := by
    intro x
    exact .inr (.inl (by simp [Launch.initial, (starts w x).1]))

theorem old (p : Joined s t f) {a} (h : readerOf a = none) : s.pc a = t.pc a := by
  simp [p.same, project,h]

theorem oldAt (p : Joined s t f) {a c} (h : s.pc a = some c) :
    readerOf a = none ∧ t.pc a = some c := by
  cases eq : readerOf a with
  | none => exact ⟨rfl,(p.old eq).symm.trans h⟩
  | some x => simp [p.same,project,eq] at h

theorem active (p : Joined s t f) {m n : Machine} (r : Sim m n f)
    {a} (h : readerOf a = none) {c d} (eq : c = d) :
    Joined ⟨m, Function.update s.pc a c⟩ ⟨n, Function.update t.pc a d⟩ f where
  toSim := r
  same := by
    funext b
    by_cases e : b = a
    · subst b; simp [project,h,eq]
    · simp [p.same,project,Function.update_of_ne e]
  allowed := by
    intro x
    have ne : x.actor ≠ a := by intro bad; rw [← bad,reader_actor] at h; contradiction
    simpa only [Function.update_of_ne ne] using p.allowed x

theorem delivery (p : Joined s t f) {m n : Machine} (r : Sim m n f) :
    Joined ⟨m,s.pc⟩ ⟨n,t.pc⟩ f := ⟨r,p.same,p.allowed⟩

theorem passive (p : Joined s t f) {x : Reader} {o : Occurrence} (e : Passive o) {c}
    (ok : Allowed x c) :
    Joined s { t with history := t.history ++ [o], pc := Function.update t.pc x.actor c }
      (Pad.skip s.history f) where
  toSim := p.toSim.idle e
  same := by
    funext b
    by_cases eq : b = x.actor
    · subst b; simp [p.same,project,reader_actor]
    · simp [p.same,project,Function.update_of_ne eq]
  allowed := by
    intro y
    by_cases eq : y.actor = x.actor
    · have same : y = x := by rw [← Option.some.injEq, ← reader_actor y, ← reader_actor x, eq]
      subst y
      simpa only [Function.update_self] using ok
    · simpa only [Function.update_of_ne eq] using p.allowed y

theorem lift (p : Joined s t f) {c s'} (st : step (FullHost.launch Bool.false w) s c s') :
    ∃ d t', step (launch w) t d t' ∧ Joined s' t' f ∧
      (∀ a, c = .agent a → d = .agent a) := by
  have q := sameLaunch w
  cases st with
  | @segment a pc seg mem atPC code own access ran =>
    obtain ⟨old_,at_⟩ := p.oldAt atPC
    have ok : ∀ z, z ∈ seg.reads t.mem ∪ seg.writes t.mem →
        AccessibleAt (launch w).symm a z ∧ ¬ InFlight t.trace z := by
      intro z hz
      rw [p.mem] at hz
      exact ⟨(access z hz).1,mt (p.trace.inFlight _).mp (access z hz).2⟩
    refine ⟨_,_,.segment at_ (code.trans (by rw [oldProg w old_])) own ok
      (by rw [p.mem]; exact ran),?_,fun _ eq => eq⟩
    apply p.active _ old_
    · rw [oldProg w old_,p.mem]
    · rw [p.mem]
      exact p.toSim.active _ _ _ _
  | @fire a h tail k final vs atPC own group =>
    obtain ⟨old_,at_⟩ := p.oldAt atPC
    obtain ⟨_,gr,sim⟩ := p.forward q group
    exact ⟨_,_,.fire at_ own gr,p.active sim old_ rfl,fun _ eq => eq⟩
  | @deliver pre post o b n outstanding bound counter ord sig acc free =>
    have out : t.pending = pre.map (ticket f) ++ ticket f o :: post.map (ticket f) := by
      simp [p.pend,outstanding]
    refine ⟨_,_,.deliver out bound (fun h => (p.count q _).trans (counter h)) ?_ sig acc ?_,?_,
      fun _ eq => nomatch eq⟩
    · intro v hv
      rw [← List.map_append] at hv
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hv
      exact mt (p.fenced _ _).mp (ord j hj)
    · intro k z m hz v hv
      rw [← List.map_append] at hv
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hv
      exact free k z m hz j hj
    · rw [← List.map_append]
      exact p.delivery (p.delivered q b n outstanding)

theorem readerSegment_idle (x : Reader) (pc : Nat) (mem : DistState) :
    let seg := (readerProgram x).segment pc
    seg.run mem = some mem ∧ seg.reads mem = ∅ ∧ seg.writes mem = ∅ := by
  simp only [readerProgram]
  split
  · exact ⟨(reader_run x mem).1,rfl,(reader_run x mem).2⟩
  · exact ⟨rfl,rfl,rfl⟩

theorem onlyWait (p : Joined s t f) {x : Reader} {h tail k}
    (atPC : t.pc x.actor = some (.waiting h tail k)) :
    h = markerWait x ∧ tail = [] ∧ k = fun _ => 1 := by
  have a := p.allowed x
  simp [Allowed,atPC,waiting] at a
  exact a

theorem waitMoves {x : Reader} {m vs}
    (gr : FireGroup (launch w) x.actor t.toMachine [markerWait x] m vs) :
    m = {t.toMachine with history := t.history ++ [.issued x.actor (markerWait x)]} := by
  cases gr with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire
    rfl

theorem lower (p : Joined s t f) {c t'} (st : step (launch w) t c t') :
    (∃ d s', step (FullHost.launch Bool.false w) s d s' ∧ Joined s' t' f) ∨
      Joined s t' (Pad.skip s.history f) := by
  have q := sameLaunch w
  cases st with
  | @segment a pc seg mem atPC code own access ran =>
    cases h : readerOf a with
    | some x =>
      rw [← actor_reader h] at code atPC ⊢
      rw [(starts w x).2] at code ⊢
      subst seg
      obtain ⟨ok,rd,wr⟩ := readerSegment_idle x pc t.mem
      rw [ok] at ran
      cases ran
      rw [rd,wr]
      apply Or.inr
      apply p.passive (.idle x.actor)
      simp only [readerProgram]
      split
      · exact .inr (.inr (.inl rfl))
      · exact .inl rfl
    | none =>
      rw [oldProg w h] at code
      have ok : ∀ z, z ∈ seg.reads s.mem ∪ seg.writes s.mem →
          AccessibleAt (FullHost.launch Bool.false w).symm a z ∧ ¬ InFlight s.trace z := by
        intro z hz
        rw [← p.mem] at hz
        exact ⟨(access z hz).1,mt (p.trace.inFlight _).mpr (access z hz).2⟩
      refine .inl ⟨_,_,.segment ((p.old h).trans atPC) code own ok
        (by rw [← p.mem]; exact ran),?_⟩
      apply p.active _ h
      · rw [oldProg w h,p.mem]
      · rw [p.mem]
        exact p.toSim.active _ _ _ _
  | @fire a h tail k final vs atPC own group =>
    cases hx : readerOf a with
    | some x =>
      rw [← actor_reader hx] at atPC group ⊢
      obtain ⟨rfl,rfl,rfl⟩ := p.onlyWait atPC
      rw [waitMoves group]
      exact .inr (p.passive (.acquire x.actor (FourStream.marker x.rank) rfl rfl)
        (.inr (.inr (.inr rfl))))
    | none =>
      obtain ⟨_,gr,sim⟩ := p.backward q group
      exact .inl ⟨_,_,.fire ((p.old hx).trans atPC) own gr,p.active sim hx rfl⟩
  | @deliver pre post o b n outstanding bound counter ord sig acc free =>
    rw [p.pend] at outstanding
    obtain ⟨xs,ys,out,rfl,eq⟩ := List.map_eq_append_iff.mp outstanding
    obtain ⟨v,zs,rfl,rfl,rfl⟩ := List.map_eq_cons_iff.mp eq
    refine .inl ⟨_,_,.deliver out bound (fun h => (p.count q _).symm.trans (counter h)) ?_ sig acc ?_,?_⟩
    · intro a ha
      apply mt (p.fenced _ _).mpr
      exact ord _ (by rw [← List.map_append]; exact List.mem_map_of_mem ha)
    · intro k z m hz a ha
      exact free k z m hz (ticket f a) (by rw [← List.map_append]; exact List.mem_map_of_mem ha)
    · rw [← List.map_append]
      exact p.delivery (p.delivered q b n out)

end Joined
end
end VeriTile.Bench.T06.FullHost.Expanded
