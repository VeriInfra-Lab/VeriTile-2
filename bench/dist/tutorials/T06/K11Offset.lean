-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:154-168,257-258
-- Licence: MIT
-- Changes: transcribed to Lean; instantiate the registered native peer-atomic call at the second node of a four-PE world.
import bench.dist.tutorials.T06.Kernels
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.Tutorial05CAS
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T06.K11Offset
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.E2ReadsFromDetermined (Group)

private def body (localPE : Fin 2) (globalPE : Nat) (flags : RegionName) : Body := triton {
  barrier_all_intra_node_atomic_cas_block($(localPE.val), $(globalPE), $((2 : Nat)), flags)
}

private noncomputable def cuts (args : LaunchArgs) (pc : Frontend.TritonDist.Cursor) (s : BlockState) : Nat → Option (List Group)
  | 0 => do guard (← pc.prepare args s).next.isNone; return []
  | fuel + 1 => do
    let prepared ← pc.prepare args s
    let (g, rest) ← prepared.next
    guard g.readLane.isNone
    return (g.head.emission args.agent, g.tail.map (·.emission args.agent)) ::
      (← cuts args rest prepared.evaluated.state fuel)

private def rank (r : Fin 2) : Nat := 2 + r.val
private def cta (r : Fin 2) : Cta := ⟨rank r,[0]⟩
def lane (r t : Fin 2) := Agent.thread (cta r) 0 t.val
def word (dst src : Fin 2) : Addr := ⟨.global (rank dst),"flag",src.val⟩
private def emit (a : Agent) (e : Event) : Emission := ⟨a,e,.noValue⟩
private def send (r t : Fin 2) : Group :=
  (emit (lane r t) (.wait (.word (word t r)) .eq 0 (.atomic .sys .relaxed)),
   [emit (lane r t) (.bump ⟨.word (word t r),.set,1,.atomic .sys .release⟩)])
private def recv (r t : Fin 2) : Group :=
  (emit (lane r t) (.wait (.word (word r t)) .eq 1 (.atomic .sys .acquire)),
   [emit (lane r t) (.bump ⟨.word (word r t),.set,0,.atomic .sys .relaxed⟩)])
private def arrive (r t : Fin 2) : Group :=
  (emit (lane r t) (.bump ⟨.phase (cta r) 0,.add,1,.atomic .cta .release⟩),[])
private def join (r t : Fin 2) : Group :=
  (emit (lane r t) (.wait (.phase (cta r) 0) .ge 2 (.atomic .cta .acquire)),[])

def groups (receive : Bool) (r t : Fin 2) : List Group :=
  [send r t] ++ (if receive then [recv r t] else []) ++ [arrive r t,join r t]

private def args (r : Fin 2) : LaunchArgs := {
    agent := .cta (cta r)
    numRanks := 4
    -- CO:147 declares *i32, and CO:241 allocates this flag with torch.int32.
    signalRegion := fun addr => if addr.region = "flag" then some .int32 else none
    symmetric := fun _ => Bool.true
    order := fun _ _ => Equiv.refl _
    wholeCta := Bool.true
    waitReading := .eq }

noncomputable def projected (r : Fin 2) : Option (List (Agent × List Group)) := do
  let b := body r (rank r) "flag"
  let args := args r
  let roster ← b.threadArgs args 2
  roster.mapM fun a => return (a.agent, ← cuts a b.start default 4)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
theorem projected_groups (r : Fin 2) : projected r =
    some [(lane r 0, groups Bool.true r 0), (lane r 1, groups Bool.true r 1)] := by
  fin_cases r <;> rfl'

private def physicalArgs (r : Fin 2) (t : Nat) : LaunchArgs :=
  { args r with agent := .thread (cta r) 0 t, wholeCta := Bool.false, threadCount := 128 }

theorem physicalRoster (r : Fin 2) :
    (body r (rank r) "flag").threadArgs (args r) 128 =
      some ((List.range 128).map (physicalArgs r)) := by fin_cases r <;> rfl'

private noncomputable def physical (r : Fin 2) (t : Nat) (fuel : Nat) : Option (List Group) :=
  cuts (physicalArgs r t) (body r (rank r) "flag").start default fuel

set_option maxRecDepth 16000 in
set_option maxHeartbeats 1600000 in
/-- The pinned flag is a signed int32 on PE3, slot 0. Its ordinary payload
neighbour has no signal declaration. Passing that neighbour to the native
K11 at the active PE2 thread is rejected by the public cursor entry. -/
theorem flag_allocation :
    (args 0).signalRegion (word 1 0) = some .int32 ∧
    (args 0).signalRegion ⟨.global 3,"payload",0⟩ = none ∧
    ((body 0 (rank 0) "payload").start.prepare (physicalArgs 0 1) default).isNone = Bool.true := by
  exact ⟨rfl,rfl,by rfl'⟩

#axiomsClean flag_allocation

private def phase128 (r : Fin 2) (t : Nat) : List Group :=
  let a := Agent.thread (cta r) 0 t
  let c := Counter.phase (cta r) 0
  [(emit a (.bump ⟨c,.add,1,.atomic .cta .release⟩),[]),
   (emit a (.wait c .ge 128 (.atomic .cta .acquire)),[])]

/- At the pinned four-warp width the reciprocal active lanes on PEs 2 and 3
retain both CAS groups. The last inactive lane still joins the full CTA. -/
set_option maxRecDepth 16000 in
set_option maxHeartbeats 1600000 in
theorem physical_matching_lanes :
    physical 0 1 4 = some ([send 0 1,recv 0 1] ++ phase128 0 1) ∧
    physical 1 0 4 = some ([send 1 0,recv 1 0] ++ phase128 1 0) ∧
    physical 1 127 2 = some (phase128 1 127) := by
  exact ⟨by rfl', by rfl', by rfl'⟩

#axiomsClean physicalRoster
#axiomsClean physical_matching_lanes

/-- Unlike the zero-offset T05 instantiation, the owner PE of the word is global,
while its in-buffer index and the sender/receiver lane numbers are local. -/
theorem nonzero_peer : word 1 0 = ⟨.global 3,"flag",0⟩ ∧
    word 1 0 ≠ VeriTile.Tests.E2ReadsFromDetermined.flag 1 0 := by decide

/-- The reads-from proof for one actual round is independent of the numbering
of PEs. Its release/acquire/history premises still need a real execution. -/
theorem actual_round_orders (l : Launch P) (src dst : Fin 2) (p : Addr)
    (h : History) (i j k : Nat) (round : VeriTile.Tests.T05Pilot.WordRound h
      (word dst src) (lane src dst) (lane dst src) i j k) : DirectHB l h p i j :=
  round.direct l p

#axiomsClean projected_groups
#axiomsClean nonzero_peer
#axiomsClean actual_round_orders
end VeriTile.Bench.T06.K11Offset

namespace VeriTile.Bench.T06.K11Offset
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.E2ReadsFromDetermined

private abbrev src := lane 0 1
private abbrev dst := lane 1 0
private abbrev flagCell := word 1 0

/-- Isolate the two halves of one physical flag word out of the projected lists:
one sender's first CAS and its matching receiver's second CAS. -/
theorem matching_cuts :
    (physical 0 1 4 >>= (·[0]?)) = some (send 0 1) ∧
    (physical 1 0 4 >>= (·[1]?)) = some (recv 1 0) := by
  rw [physical_matching_lanes.1, physical_matching_lanes.2.1]; exact ⟨rfl,rfl⟩

private noncomputable def script (acq : Bool) (a : Agent) : Option (List Group) := do
  let s ← physical 0 1 4 >>= (·[0]?)
  let t ← physical 1 0 4 >>= (·[1]?)
  if a = src then return [s]
  else if a = dst then return (if acq then [t] else [])
  else none

private theorem selected (acq : Bool) (a : Agent) : script acq a =
    (if a = src then some [send 0 1] else if a = dst then some (if acq then [recv 1 0] else []) else none) := by
  unfold script
  rw [matching_cuts.1, matching_cuts.2]
  rfl

noncomputable def roundLaunch (acq : Bool) (w : CellWrites) := lineLaunch (script acq) w

private theorem begin_src (acq : Bool) (w : CellWrites) (s : DistState)
    (zero : (s.cell flagCell).readAs .nat = some 0) :
    ∃ mid, Run (roundLaunch acq w) ((roundLaunch acq w).initial s) [.agent src,.agent src] mid ∧
      After ((roundLaunch acq w).initial s) mid src (w.put s flagCell (.of .nat 1))
        (groupLog src (send 0 1)) (some (.ready 1)) := by
  apply turn2E (gs := [send 0 1]) (n := 0) (x := (send 0 1).1)
    (y := emit src (.bump ⟨.word flagCell,.set,1,.atomic .sys .release⟩))
  · simp [roundLaunch,lineLaunch,Launch.initial,selected]
  · simp [selected]
  · rfl
  · simp [send,emit,lane,Agent.within]
  · simp [emit,lane,Agent.within]
  · intro k p m h; simp [send,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩
  · intro k p m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩
  · rfl
  · simp [Launch.initial,Quiet]
  · intro t; simp [send,emit]
  · exact fire_waitWord zero (by rfl)
  · exact fire_set

private theorem done_runs (acq : Bool) (w : CellWrites) (s : DistState)
    (zero : (s.cell flagCell).readAs .nat = some 0) :
    ∃ sched f, Run (roundLaunch acq w) ((roundLaunch acq w).initial s) sched f ∧
      Complete f ∧ (f.mem.cell flagCell).readAs .nat = some (if acq then 0 else 1) := by
  obtain ⟨mid,publish,after⟩ := begin_src acq w s zero
  have hg : script acq src = some [send 0 1] := by simp [selected]
  have distinct : dst ≠ src := by decide
  have hd : script acq dst = some (if acq then [recv 1 0] else []) := by simp [selected,distinct]
  obtain ⟨posted,done,hp⟩ := finishE (w := w) (n := 1) (s := mid)
    (by simp [after.pc]) hg (by rfl)
  have ready : posted.pc dst = some (.ready 0) := by
    rw [hp.pc,Function.update_of_ne distinct,after.pc,Function.update_of_ne distinct]
    simp [roundLaunch,Launch.initial,lineLaunch,hd]
  have wordOne : (posted.mem.cell flagCell).readAs .nat = some 1 := by
    rw [hp.mem,after.mem,w.read_same]; rfl
  have quietPosted : Quiet posted.history := by
    rw [hp.history,after.history]
    simp [Quiet,groupLog,segOf,roundLaunch,Launch.initial,Occurrence.event?,send,emit]
  have idle : posted.pending = [] := by rw [hp.pending,after.pending]; rfl
  have others (a : Agent) (neq : a ≠ dst) : posted.pc a = none := by
    rw [hp.pc]; by_cases h : a = src
    · subst a; exact Function.update_self ..
    · rw [Function.update_of_ne h,after.pc,Function.update_of_ne h]; simp [roundLaunch,Launch.initial,lineLaunch,selected,neq,h]
  cases acq with
  | «false» =>
    obtain ⟨f,empty,last⟩ := finishE (w := w) ready hd (by rfl)
    refine ⟨_,f,appendRuns' (appendRuns' publish done) empty,⟨?_,?_⟩,?_⟩
    · intro a; rw [last.pc]; by_cases h : a = dst
      · subst a; exact Function.update_self ..
      · rw [Function.update_of_ne h]; exact others a h
    · rw [last.pending,idle]; simp
    · simpa [last.mem] using wordOne
  | «true» =>
    obtain ⟨got,take,hr⟩ := turn2E (w := w) (s := posted) (n := 0) (x := (recv 1 0).1)
      (y := emit dst (.bump ⟨.word flagCell,.set,0,.atomic .sys .relaxed⟩)) ready hd (by rfl)
      (by simp [recv,emit,lane,Agent.within]) (by simp [emit,lane,Agent.within])
      (by intro k p m h; simp [recv,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
      (by intro k p m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
      idle quietPosted (by intro t; simp [recv,emit]) (fire_waitWord wordOne (by rfl)) fire_set
    obtain ⟨f,finish,last⟩ := finishE (w := w) (s := got) (n := 1) (by simp [hr.pc]) hd (by rfl)
    refine ⟨_,f,appendRuns' (appendRuns' (appendRuns' publish done) take) finish,⟨?_,?_⟩,?_⟩
    · intro a; rw [last.pc]; by_cases h : a = dst
      · subst a; exact Function.update_self ..
      · rw [Function.update_of_ne h,hr.pc,Function.update_of_ne h]; exact others a h
    · rw [last.pending,hr.pending,idle]; simp
    · rw [last.mem,hr.mem,w.read_same]; rfl

/-- Same zero-initialized physical flag, same real release group. Completing the
matched acquire/reset clears it; omitting that group leaves it set. This is a
source-derived one-word subexecution. The reset itself writes zero. Deleting
only the acquire is checked separately below. No HB edge is constructed here. The
native lowering interprets the spin/CAS source under A3 and A8. -/
theorem deleted_acquire_changes_flag (w : CellWrites) (s : DistState)
    (zero : (s.cell (word 1 0)).readAs .nat = some 0) :
    ∀ keep : Bool, ∃ sched f, Run (roundLaunch keep w) ((roundLaunch keep w).initial s) sched f ∧
      Complete f ∧ (f.mem.cell (word 1 0)).readAs .nat = some (if keep then 0 else 1) :=
  fun keep => done_runs keep w s zero

/-- The projected S4 flag count starts at zero on the selected PE of node one.
CO:241–242 allocates signed int32 storage and fills it with zero. Both
residual runs start at this same natural-count fixture. -/
def initial : DistState := { (DistState.single default) with numRanks := 4, cell := fun _ => .of .nat 0 }

theorem four_pe_word_client :
    ∀ keep : Bool, ∃ sched f,
      let l := roundLaunch keep VeriTile.Tests.FetchAddObservation.putCellWrites
      Run l (l.initial initial) sched f ∧ Complete f ∧
      (f.mem.cell ⟨.global 3,"flag",0⟩).readAs .nat = some (if keep then 0 else 1) :=
  deleted_acquire_changes_flag _ _ rfl

#axiomsClean four_pe_word_client
#axiomsClean matching_cuts
#axiomsClean deleted_acquire_changes_flag

/-- Erase just the head acquire of the source-selected receiving CAS group.
The actual reset extracted from its tail still executes. -/
private noncomputable def resetOnly (a : Agent) : Option (List Group) := do
  let groups ← script Bool.true a
  if a = dst then
    let [(_, [reset])] := groups | none
    return [(reset,[])]
  else return groups

private def resetWord : Emission :=
  emit dst (.bump ⟨.word flagCell,.set,0,.atomic .sys .relaxed⟩)

private theorem resetOnly_script (a : Agent) :
    resetOnly a = if a = src then some [send 0 1]
      else if a = dst then some [(resetWord,[])] else none := by
  by_cases hd : a = dst
  · subst a
    have different : dst ≠ src := by decide
    simp [resetOnly, selected, recv, resetWord, different]
  · simp [resetOnly, selected, hd]

/-- The two variants start at the same four-PE state and retain both writes.
Moving the still-present reset ahead of the send is possible exactly in the
mutant below. The full 128-thread CTA phase and the host are outside this
one-word source projection. -/
theorem erase_acquire_keep_reset :
    let w := VeriTile.Tests.FetchAddObservation.putCellWrites
    let positive := roundLaunch Bool.true w
    let mutant := lineLaunch resetOnly w
    (∃ sched f, Run positive (positive.initial initial) sched f ∧ Complete f ∧
      (f.mem.cell (word 1 0)).readAs .nat = some 0) ∧
    ∃ f, Run mutant (mutant.initial initial)
      [.agent dst,.agent dst,.agent src,.agent src,.agent dst,.agent src] f ∧ Complete f ∧
      (f.mem.cell (word 1 0)).readAs .nat = some 1 := by
  dsimp only
  refine ⟨four_pe_word_client Bool.true,?_⟩
  let w := VeriTile.Tests.FetchAddObservation.putCellWrites
  let l := lineLaunch resetOnly w
  let start := l.initial initial
  have hdst : resetOnly dst = some [(resetWord,[])] := by rw [resetOnly_script]; rfl
  have hsrc : resetOnly src = some [send 0 1] := by rw [resetOnly_script]; rfl
  have ne : src ≠ dst := by decide
  obtain ⟨cleared, first, c⟩ := turn1E (script := resetOnly) (w := w) (s := start)
    (gs := [(resetWord,[])]) (n := 0) (a := dst) (x := resetWord)
    (by simp [start,l,lineLaunch,Launch.initial,hdst]) hdst rfl
    (by simp [resetWord,emit,lane,Agent.within])
    (by intro k p m h; simp [resetWord,emit,Event.accesses,Bump.accesses] at h
        rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩) rfl (by simp [start,l,Launch.initial,Quiet]) fire_set
  have srcPC : cleared.pc src = some (.ready 0) := by
    rw [c.pc,Function.update_of_ne ne]
    simp [start,l,lineLaunch,Launch.initial,hsrc]
  have zero : (cleared.mem.cell flagCell).readAs .nat = some 0 := by rw [c.mem,w.read_same]; rfl
  have quiet : Quiet cleared.history := by
    rw [c.history]; simp [start,l,Launch.initial,Quiet,segOf,Occurrence.event?,resetWord,emit]
  obtain ⟨posted, sendRun, p⟩ := turn2E (script := resetOnly) (w := w) (s := cleared)
    (gs := [send 0 1]) (n := 0) (a := src) (x := (send 0 1).1)
    (y := emit src (.bump ⟨.word flagCell,.set,1,.atomic .sys .release⟩)) srcPC hsrc rfl
    (by simp [send,emit,lane,Agent.within]) (by simp [emit,lane,Agent.within])
    (by intro k q m h; simp [send,emit,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    (by intro k q m h; simp [emit,Event.accesses,Bump.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    c.pending quiet (by intro t; simp [send,emit]) (fire_waitWord zero rfl) fire_set
  obtain ⟨stopped,finishD,d⟩ := finishE (script := resetOnly) (w := w) (s := posted) (a := dst) (n := 1)
    (by rw [p.pc,Function.update_of_ne ne.symm,c.pc,Function.update_self]) hdst rfl
  obtain ⟨f,finishS,facts⟩ := finishE (script := resetOnly) (w := w) (s := stopped) (a := src) (n := 1)
    (by rw [d.pc,Function.update_of_ne ne,p.pc,Function.update_self]) hsrc rfl
  refine ⟨f,appendRuns' first (appendRuns' sendRun (appendRuns' finishD finishS)),⟨?_,?_⟩,?_⟩
  · intro a
    by_cases hs : a = src
    · subst a; rw [facts.pc,Function.update_self]
    · rw [facts.pc,Function.update_of_ne hs]
      by_cases hd : a = dst
      · subst a; rw [d.pc,Function.update_self]
      · rw [d.pc,Function.update_of_ne hd,p.pc,Function.update_of_ne hs,c.pc,Function.update_of_ne hd]
        simp [start,l,Launch.initial,lineLaunch,resetOnly_script,hs,hd]
  · rw [facts.pending,d.pending,p.pending,c.pending]; simp [start,l,Launch.initial]
  · rw [facts.mem,d.mem,p.mem,w.read_same]; rfl

/-- The receiving source group cannot fire first from the very same zero word,
even after the receiving lane has opened its segment. Its head really waits
for one and its unchanged tail would reset to zero. -/
theorem kept_acquire_blocks_early_reset :
    let l := roundLaunch Bool.true VeriTile.Tests.FetchAddObservation.putCellWrites
    let m : Machine := ⟨initial,[segOf dst],[]⟩
    ∀ final vs, ¬ FireGroup l dst m ((recv 1 0).1 :: (recv 1 0).2) final vs := by
  dsimp only
  intro final vs tried
  cases tried with
  | cons _ _ _ fire _ =>
    cases fire with
    | wait _ _ _ _ _ old read enabled =>
      change some 0 = some old at read
      cases read
      exact (by decide : (0 : Nat) ≠ 1) enabled

#axiomsClean kept_acquire_blocks_early_reset
#axiomsClean erase_acquire_keep_reset
#print_trust_assumptions erase_acquire_keep_reset
end VeriTile.Bench.T06.K11Offset
