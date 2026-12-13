import bench.dist.tutorials.T06.Proofs.FullHost
import bench.dist.tutorials.T06.Proofs.ShardReaders

/-! The fifteen nonzero K14 PIDs at the one-word FullHost geometry (#1536).
The loop has no iterations for these CTAs, independently of every input cell.
Here we use the precise empty footprint of the zero-iteration source loop. -/
namespace VeriTile.Bench.T06
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16
open private get_same get_other read_set run_append from bench.dist.tutorials.T05.Proofs.WordLoop
open private M S stmts body start count from bench.dist.tutorials.T06.Proofs.FlatShard
open private values coords fromRaw from bench.dist.tutorials.T06.Proofs.ShardReaders
open private paint from tests.lean.dist.Tutorial05K10
open ShardReaders
noncomputable section
set_option maxRecDepth 25000
set_option maxHeartbeats 2000000

/-- The quoted K14 program itself preserves every cell when its first block
index is already past the end. Only the prologue registers change. -/
theorem flat_idle (s : State (Option Word)) (pid : Nat) (pos : 0 < pid)
    (id : s.pids 0 = pid) (gr : s.numPids 0 = 16)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (1 : Int))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768) s = some f ∧
      ∀ reg k, f.read reg k = s.read reg k := by
  let t := ((s.setReg "num_blocks" .int [] (fun _ => (count 1 : Int))).setReg
       "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  refine ⟨t, ?_, fun _ _ => rfl⟩
  let lp := stmts[3]'(by decide)
  change run M (stmts.take 3 ++ [lp]) s = _
  rw [run_append, start s 1 pid id gr el, Option.bind_some]
  change run M [lp] t = _
  rw [run]
  suffices h : step M lp t = some t by rw [h]; simp [run]
  change step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
    (.ref .int [] "num_blocks") (.ref .nat [] "npid") body) t = _
  have done : ¬ (pid : Int) < (count 1 : Int) := by
    change ¬ (pid : Int) < 1
    omega
  simp [Interp.step, Interp.evalOp, t, get_other, get_same]
  rw [Interp.rangeInt]
  simp [done]

theorem masked_writes (r : Fin 4) (pid : Fin 16) (pos : 0 < pid.val) :
    writes Bool.false r 1 1 pid.val = ∅ := by
  apply Set.eq_empty_of_forall_notMem
  rintro _ ⟨⟨i,j⟩, h, _⟩
  simp [owner, offset] at h
  omega

theorem masked_run (r : Fin 4) (pid : Fin 16) (pos : 0 < pid.val) (s : DistState) :
    (segment Bool.false r 1 1 pid.val).run s = some s := by
  obtain ⟨f, h, _⟩ := flat_idle (sourceState Bool.false r 1 1 pid.val s) pid.val pos rfl rfl
    (by simp [sourceState, fromRaw, get_other, get_same])
  have ran : execute Bool.false r 1 1 pid.val s = some f := h
  have zero : (0 : Nat) ≠ pid.val := by omega
  simp [ShardReaders.segment, paint, tileAction, values, ran, coords, owner, offset, zero, masked_writes r pid pos]

#axiomsClean flat_idle
#axiomsClean masked_writes
#axiomsClean masked_run
#print_trust_assumptions masked_run

namespace FullHost.Expanded

/-- The stream launch already uses tags 1 and 2 for K11 and 16–18 for
control agents. Tags 19–33 identify the fifteen extra CTAs per rank.
The quoted source still sees PIDs 1–15, with num_programs = 16. -/
structure Reader where
  rank : Fin 4
  index : Fin 15

def Reader.pid (x : Reader) : Fin 16 := ⟨x.index.val + 1, by omega⟩

def Reader.actor (x : Reader) : Agent := .cta ⟨x.rank.val, [x.index.val + 19]⟩

def readerOf : Agent → Option Reader
  | .cta ⟨r, [tag]⟩ =>
    if h : r < 4 ∧ 19 ≤ tag ∧ tag < 34 then some ⟨⟨r, h.1⟩, ⟨tag - 19, by omega⟩⟩ else none
  | _ => none

theorem reader_actor (x : Reader) : readerOf x.actor = some x := by
  rcases x with ⟨r, i⟩
  simp [readerOf, Reader.actor, r.isLt, show i.val + 19 < 34 by omega]

theorem actor_reader {a : Agent} {x : Reader} (h : readerOf a = some x) : x.actor = a := by
  unfold readerOf at h
  split at h
  · split at h
    · cases h
      simp [Reader.actor]
      omega
    · contradiction
  · contradiction

theorem separate (x : Reader) : roleOf x.actor = none := by
  rcases x with ⟨r,i⟩
  fin_cases i <;> rfl

/-- Retain the quoted computation and writes at the unshifted PID. No loop body
executes (flat_idle), so no loads occur and the precise read footprint is empty. -/
def readerSegment (x : Reader) : Segment :=
  { ShardReaders.segment Bool.false x.rank 1 1 x.pid.val with agent := x.actor, reads := fun _ => ∅ }

theorem reader_run (x : Reader) (s : DistState) :
    (readerSegment x).run s = some s ∧ (readerSegment x).writes s = ∅ :=
  ⟨masked_run x.rank x.pid (Nat.succ_pos _) s, masked_writes x.rank x.pid (Nat.succ_pos _)⟩

theorem reader_sound (x : Reader) : (readerSegment x).FootprintSound := by
  constructor
  · intro s t h p _
    rw [(reader_run x s).1] at h
    cases h
    rfl
  · intro s t h
    rw [(reader_run x s).1] at h
    cases h
    exact ⟨⟨_, (DistState.setView_view s _).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ loc
    refine ⟨rfl, (reader_run x s).2.trans (reader_run x t).2.symm, ?_⟩
    intro u h
    rw [(reader_run x s).1] at h
    cases h
    refine ⟨t, (reader_run x t).1, ?_, loc⟩
    intro p hp
    rw [(reader_run x s).2] at hp
    exact hp.elim

/-- Each reader first acquires the same rank's world-barrier release,
then executes its source segment. -/
def readerProgram (x : Reader) : AgentProgram Nat where
  segment pc := if pc = 1 then readerSegment x else idleSeg x.actor
  next pc _ := if pc = 0 then
      .emitGroup ⟨x.actor, (FourStream.acquire x.rank).event, .noValue⟩ [] (fun _ => 1)
    else .finish

def launch (w : CellWrites) : Launch Nat :=
  { FullHost.launch Bool.false w with
    program := fun a => match readerOf a with
      | some x => readerProgram x
      | none => (FullHost.launch Bool.false w).program a
    start := fun a => if (readerOf a).isSome then some 0 else (FullHost.launch Bool.false w).start a }

theorem starts (w : CellWrites) (x : Reader) :
    (launch w).start x.actor = some 0 ∧ (launch w).program x.actor = readerProgram x := by
  simp [launch, reader_actor]

/-- Both transitions of every extra reader are present in the actual launch.
The second segment uses the source PID, even where K11 occupies that tag. -/
theorem reader_steps (w : CellWrites) (x : Reader) (s : DistState) :
    let p := (launch w).program x.actor
    p.next 0 s = .emitGroup ⟨x.actor, (FourStream.acquire x.rank).event, .noValue⟩ []
        (fun _ => 1) ∧
    (p.segment 1).run s = (ShardReaders.segment Bool.false x.rank 1 1 x.pid.val).run s ∧
    (p.segment 1).writes s = ∅ ∧ p.next 1 s = .finish := by
  dsimp only
  rw [(starts w x).2]
  exact ⟨rfl, rfl, (reader_run x s).2, rfl⟩

theorem original (w : CellWrites) (r : Role) :
    (launch w).start (agentOf r) = some 0 ∧
    (launch w).program (agentOf r) = (FullHost.launch Bool.false w).program (agentOf r) := by
  have no : readerOf (agentOf r) = none := by
    cases h : readerOf (agentOf r) with
    | none => rfl
    | some x =>
      have bad := separate x
      rw [actor_reader h, roleOf_agentOf] at bad
      contradiction
  simp [launch, no, FullHost.launch, roleOf_agentOf]

theorem localNext (w : CellWrites) (a : Agent) : ((launch w).program a).NextLocal := by
  simp only [launch]
  cases readerOf a with
  | some x => intro pc s t _ _; rfl
  | none => exact (full_sound Bool.false w).localNext a

theorem footprints (w : CellWrites) (a : Agent) (pc : Nat) :
    (((launch w).program a).segment pc).FootprintSound := by
  simp only [launch]
  cases readerOf a with
  | none => exact (full_sound Bool.false w).footprints a pc
  | some x =>
    simp only [readerProgram]
    split
    · exact reader_sound x
    · exact idleSeg_sound _

theorem pidLength (w : CellWrites) (a : Agent) (c : Cta)
    (hs : ((launch w).start a).isSome) (hc : a.cta? = some c) :
    c.pid.length = (launch w).gridRank c.rank := by
  cases h : readerOf a with
  | none =>
    apply (full_sound Bool.false w).pidLength a c _ hc
    simpa only [launch, h, Option.isSome_none, Bool.false_eq_true, if_false] using hs
  | some x =>
    rw [← actor_reader h] at hc
    change some _ = some c at hc
    cases hc
    rfl

theorem groups_exact (w : CellWrites) (a : Agent) (pc : Nat) (s : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → Nat)
    (hn : ((launch w).program a).next pc s = .emitGroup h t k) :
    CASGroup h t ∧ ∀ e ∈ h :: t, e.actor = a := by
  simp only [launch] at hn
  cases hr : readerOf a with
  | none =>
    rw [hr] at hn
    simp only [FullHost.launch] at hn
    cases ha : roleOf a with
    | none => simp [ha] at hn
    | some rl =>
      simp only [ha] at hn
      cases hg : (roleGroups rl)[pc]? with
      | none => simp [hg] at hn
      | some pair =>
        obtain ⟨e, es⟩ := pair
        simp only [hg, Next.emitGroup.injEq] at hn
        obtain ⟨rfl, rfl, rfl⟩ := hn
        have eq := agentOf_of_roleOf ha
        exact ⟨(roleGroups_cas rl hg).1, fun x hx => ((roleGroups_cas rl hg).2 x hx).trans eq.symm⟩
  | some x =>
    simp only [hr, readerProgram] at hn
    split at hn
    · cases hn
      refine ⟨Or.inl rfl, ?_⟩
      intro e he
      rw [List.mem_singleton] at he
      subst e
      rw [← actor_reader hr]
    · contradiction

theorem groups (w : CellWrites) (a : Agent) (pc : Nat) (s : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → Nat)
    (hn : ((launch w).program a).next pc s = .emitGroup h t k) :
    CASGroup h t ∧ ∀ e ∈ h :: t, e.actor.within a := by
  obtain ⟨cas, own⟩ := groups_exact w a pc s h t k hn
  refine ⟨cas, fun e he => ?_⟩
  rw [own e he]
  exact VeriTile.Tests.FetchAddObservation.own a

private theorem issued_history {l : Launch Nat} {a : Agent} {m f : Machine} {xs : List Emission}
    {vs} (g : FireGroup l a m xs f vs) : f.history = m.history ++ xs.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp [List.append_assoc]

/-- A pending CAS pair, like a singleton acquire, keeps the same program
owner for every component. Deliveries have no program. -/
theorem owner_eq {w : CellWrites} {init cs f} (r : Run (launch w) ((launch w).initial init) cs f) :
    ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
  let P (s : Config Nat) :=
    (∀ a h t k, s.pc a = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = a) ∧
    (∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a)
  have preserve {s u : Config Nat} {ch} (hp : P s) (mv : step (launch w) s ch u) : P u := by
    cases mv with
    | @segment a pc _ _ _ _ _ _ _ =>
      constructor
      · intro b h t k hb
        by_cases eq : b = a
        · subst b
          simp only [Function.update_self] at hb
          cases nx : ((launch w).program a).next pc s.mem with
          | finish => simp [nx, Next.cursor] at hb
          | emitGroup e es cont =>
            simp only [nx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hb
            obtain ⟨rfl, rfl, rfl⟩ := hb
            exact (groups_exact w a pc s.mem e es cont nx).2
        · simp only [Function.update_of_ne eq] at hb
          exact hp.1 b h t k hb
      · intro o ho b hb
        rcases List.mem_append.mp ho with old | fresh
        · exact hp.2 o old b hb
        · obtain rfl := List.mem_singleton.mp fresh
          exact Option.some.inj hb
    | @fire a h t k _ _ atPC _ fire =>
      constructor
      · intro b e es cont hb
        by_cases eq : b = a
        · subst b; simp at hb
        · simp only [Function.update_of_ne eq] at hb
          exact hp.1 b e es cont hb
      · intro o ho b hb
        rw [issued_history fire] at ho
        rcases List.mem_append.mp ho with old | fresh
        · exact hp.2 o old b hb
        · obtain ⟨e, he, rfl⟩ := List.mem_map.mp fresh
          exact (hp.1 a h t k atPC e he).trans (Option.some.inj hb)
    | deliver =>
      refine ⟨hp.1, fun o ho b hb => ?_⟩
      rcases List.mem_append.mp ho with old | fresh
      · exact hp.2 o old b hb
      · obtain rfl := List.mem_singleton.mp fresh
        cases hb
  have go {s u : Config Nat} {ys} (run : Run (launch w) s ys u) (hp : P s) : P u := by
    induction run with
    | nil => exact hp
    | cons mv _ ih => exact ih (preserve hp mv)
  refine (go r ⟨?_, by simp [Launch.initial]⟩).2
  intro a h t k hb
  cases ha : (launch w).start a <;> simp [Launch.initial, ha] at hb

theorem nestedPath {w : CellWrites} {init cs f} (r : Run (launch w) ((launch w).initial init) cs f)
    (x : Occurrence) (hx : x ∈ f.history) (y : Occurrence) (hy : y ∈ f.history)
    (a : Agent) (px : x.program? = some a) (py : y.program? = some a) :
    x.owner.within y.owner ∨ y.owner.within x.owner := by
  rw [owner_eq r x hx a px, owner_eq r y hy a py]
  exact Or.inl (VeriTile.Tests.FetchAddObservation.own a)

theorem uniqueThreadPath {w : CellWrites} {init cs f} (r : Run (launch w) ((launch w).initial init) cs f)
    (x : Occurrence) (hx : x ∈ f.history) (y : Occurrence) (hy : y ∈ f.history)
    (c : Cta) (g t : Nat) (ox : x.owner = .thread c g t) (oy : y.owner = .thread c g t)
    (a b : Agent) (px : x.program? = some a) (py : y.program? = some b) : a = b :=
  (owner_eq r x hx a px).symm.trans (ox.trans (oy.symm.trans (owner_eq r y hy b py)))

#axiomsClean owner_eq
#axiomsClean nestedPath
#axiomsClean uniqueThreadPath
#print_trust_assumptions owner_eq

#axiomsClean pidLength
#axiomsClean groups
#axiomsClean reader_steps
#axiomsClean starts
#axiomsClean original
#axiomsClean reader_run
#axiomsClean localNext
#axiomsClean footprints
#print_trust_assumptions footprints

end FullHost.Expanded
end
end VeriTile.Bench.T06
