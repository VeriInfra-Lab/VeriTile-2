import bench.tilelang.deepep_v1.GeneratedK27ScanReturn

/-! # #2597 K27 round 17: the `DC:62` exchange cell is never written

UNSIGNED, CANDIDATE. No ledger row, signed statement or frozen definition changes.

**The question (round 16's `σX`).** Round 16's witness `σX` sets every exchange cell to the
integer `0` at the start. Is the `DC:62` read of the exchange cell always preceded by a write in a
run of the generated launch?

**The reference.** In `combine.py` both arms of `DC:55`–`DC:58` write `current_head` (the `DC:56`
`T.ld` or `current_head = -1`), on every lane of the warp, before `DC:62`
`T.tvm_warp_shuffle(-1, current_head, j, 32, 32)`. So the shuffle's operand is always written
(and `WarpShuffle.check`'s source-lane walk agrees: `k27Check_111`).

**The generated launch: no.** `WarpShuffle.rewrite` turns `DC:62` into the read
`head = #warp_exchange[0, #warp_occurrence[0]]` of this thread's own cell, and nothing writes that
cell:
- `genK27_exchange_unwritten`: in the thread body `genBodyW N C M tx`, `#warp_exchange` occurs only
  as the whole right-hand side of an assignment to a variable, never as a target, binder or
  tile-call argument (symbolic in `N`, `C`, `M`, `tx`). The `DC:56` load writes `current_head`.
- `accessibleAt_local`: the cell is in the thread's local space, which no other agent may access
  (every segment, event and delivery is checked by `AccessibleAt`), so no peer lane writes it.

So every `DC:62` read returns the start state's cell. **Candidate (front end, DL-158 per-thread
form; #1709 class: model counterexample on the generated launch, not on the kernel; no observed
failure).** Minimal configuration `N = 1`, `C = 1`, `M = 1`, CTA `1` on rank `0`:
- lane `5` (`tx = 5`): `token_idx = -5`, so `DC:58` sets `current_head = -1`; `DC:61` runs `j = 0`;
  `DC:62` reads the cell in the start segment, with no event before it. From `σ1` this refuses with
  `"buffer cell is not an integer"` (`genK27_lane5_111`, round 16).
- thread `0`: its start segment ends at the `DC:56` load of `send_head[0, 0]` (`next0_load_S`);
  after the load, its next segment reads the cell at `DC:62` and, from `σS` (`σ1` with integer
  `send_head`, cells as in `σ1`), refuses the same way (`walk2_S`). From `σXS 3`, which differs
  from `σS` only in the exchange cells (`σXS_eq_σS`), the same segment runs (`walk2_XS3`).

The values the cells must hold for `WarpShuffle.Faithful` with the run's operands are a function
of the start state (here lane `0`'s `send_head[0, 0]`), so a non-vacuous start state has to
predict them; `σX`'s `0` meets them only when that value is `0`. Linking `Faithful`'s operand to
the run is not attempted (it needed the "yes" answer). `σX` stays as round 16 stated it: a start
state that meets the cell premise, not one derived from a run.

**Steps past thread `0`'s first segment** (`genK27_scan_three_steps_XS`), at `N = 1`, `C = 1`,
`M = 1` from `σXS v` for `v = 3` and `v = -1`: the start segment, the `DC:56` load event
(`step.fire` with `Fire.load`) and the next segment, which takes `DC:62` and runs to the end of the
body; after it the thread has finished. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Exchange
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Clear
open VeriTile.Bench.DeepEP.GeneratedK27ScanReturn

/-! ## The exchange cell is never written -/

/-- A plain read of an exchange cell, `#warp_exchange[i, k]` with indices that do not mention it. -/
def exRead : Value → Bool
  | .index b cs => b == WarpShuffle.exchangeName &&
      !((Params.indicesRefs cs).contains WarpShuffle.exchangeName)
  | _ => Bool.false

mutual
/-- `true` when the statement mentions `#warp_exchange` other than as the whole right-hand side
`x = #warp_exchange[i, k]` of an assignment to a variable `x`: targets, binders, conditions and
tile-call arguments all count. -/
def exTouchS : Statement → Bool
  | .assign (.variable x) v => x == WarpShuffle.exchangeName ||
      (!exRead v && (Params.valueRefs v).contains WarpShuffle.exchangeName)
  | .branch c a b => (Params.valueRefs c).contains WarpShuffle.exchangeName || exTouchL a || exTouchL b
  | .loop bs it args body =>
      (bs ++ it :: Params.argumentsRefs args).contains WarpShuffle.exchangeName || exTouchL body
  | .kernel g bs body => (bs ++ Params.argumentsRefs g).contains WarpShuffle.exchangeName || exTouchL body
  | .role n body => (Params.valueRefs n).contains WarpShuffle.exchangeName || exTouchL body
  | .whileLoop n body => (Params.valueRefs n).contains WarpShuffle.exchangeName || exTouchL body
  | s => (Macro.stmtRefs s).contains WarpShuffle.exchangeName
def exTouchL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => exTouchS s || exTouchL ss
end

theorem exTouchL_append (a b : List Statement) : exTouchL (a ++ b) = (exTouchL a || exTouchL b) := by
  induction a with
  | nil => simp [exTouchL]
  | cons s ss ih => simp [exTouchL, ih, Bool.or_assoc]

-- The check flags a write of a cell, a cell as a tile-call argument, and a binder; not the read.
#guard exTouchL [.assign (.index WarpShuffle.exchangeName [.atIndex (.integer 0), .atIndex (.integer 0)])
  (.ident `current_head)]
#guard exTouchL [.invoke `T.ld [.pos (.ident `x), .pos (.index WarpShuffle.exchangeName [.atIndex (.integer 0)])]]
#guard exTouchL [.loop [WarpShuffle.exchangeName] `T.serial [.pos (.integer 1)] []]
#guard !exTouchL [.assign (.variable `head) (WarpShuffle.received 0)]

/-- UNSIGNED. **No statement of the thread body writes an exchange cell**: in `genBodyW N C M tx`,
`#warp_exchange` occurs only as the whole right-hand side of an assignment to a variable
(the `DC:62` read). Symbolic in `N`, `C`, `M` and `tx`. -/
theorem genK27_exchange_unwritten (N C M tx : Nat) : exTouchL (genBodyW N C M tx) = Bool.false := by
  simp only [genBodyW, BlocksCut.declare, List.cons_append, List.nil_append, exTouchL, tidL]
  simp only [occ0, fact, SyncCut.declareThreads, exTouchS, exRead, Params.valueRefs, Params.indicesRefs,
    Macro.stmtRefs, Macro.placeRefs, Params.placeNames]
  decide

/-- UNSIGNED. A thread-local cell is accessible to that thread only: no other agent's segment,
event or delivery (each checked by `AccessibleAt`) touches a thread's exchange cells. -/
theorem accessibleAt_local {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {c : Cta} {t : Nat}
    {r : VeriTile.Triton.RegionName} {o : Nat} (h : AccessibleAt symm a ⟨.«local» c t, r, o⟩) :
    ∃ g, a = .thread c g t := by
  cases a with
  | thread c' g t' =>
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    exact ⟨g, rfl⟩
  | _ => exact absurd h.1 (by simp [Accessible])

/-! ## Thread `0`'s second segment -/

/-- `σ1` with integer `send_head` cells `3`; the exchange cells are as in `σ1`. -/
noncomputable def σS : DistState :=
  { σ1 with cell := fun p =>
      if p.region = ⟨"send_head"⟩ then VeriTile.Triton.MemCell.of .int (3 : Int) else σ1.cell p }

/-- `σX` (integer `0` exchange cells) with integer `send_head` cells `v`. -/
noncomputable def σXS (v : Int) : DistState :=
  { σX with cell := fun p =>
      if p.region = ⟨"send_head"⟩ then VeriTile.Triton.MemCell.of .int v else σX.cell p }

theorem σXS_numRanks (v : Int) : (σXS v).numRanks = 1 := rfl

/-- `σXS 3` and `σS` differ only in the exchange cells. -/
theorem σXS_eq_σS (p : Addr) (hp : p.region ≠ ⟨"#warp_exchange"⟩) : (σXS 3).cell p = σS.cell p := by
  simp [σXS, σS, σX, hp]

/-- Thread `0` of CTA `1` on rank `0` of the `N = 1`, `C = 1`, `M = 1` launch. -/
abbrev a0 : Agent := genAgent 0 1 0

noncomputable def prog0 : AgentProgram (Except String Cursor) :=
  Unroll.program (genArgs 1 1 1 0 1 0).worker (genArgs 1 1 1 0 1 0).signalRegion (genLib plan0 1 1 1 0 1 0)

noncomputable def start0 (σ : DistState) : Except String Cursor :=
  .ok (Cursor.start (frameW 1 1 1 0 1 0 σ) (genBodyW 1 1 1 0) [])

/-- `send_head[0, 0]` on rank `0`. -/
def sendHead00 : Addr := ⟨.global 0, ⟨"send_head"⟩, 0⟩

/-- The single event of a one-event group with no data. -/
def loadOf : Next (Except String Cursor) → Option (Agent × Event)
  | .emitGroup ⟨a, e, .noValue⟩ [] _ => some (a, e)
  | _ => none

def contOf : Next (Except String Cursor) → List (Option VeriTile.Triton.MemCell) → Except String Cursor
  | .emitGroup _ _ k, vs => k vs
  | .finish, _ => .error "finished"

theorem loadOf_some {n : Next (Except String Cursor)} {a : Agent} {e : Event}
    (h : loadOf n = some (a, e)) : n = .emitGroup ⟨a, e, .noValue⟩ [] (contOf n) := by
  cases n with
  | finish => simp [loadOf] at h
  | emitGroup hd t k =>
    obtain ⟨a', e', d⟩ := hd
    cases d <;> cases t <;> simp [loadOf] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl

/-- The memory after thread `0`'s start segment from `σ` (`σ` itself if the segment fails). -/
noncomputable def mem1 (σ : DistState) : DistState := ((prog0.segment (start0 σ)).run σ).getD σ

/-- The program state after the `DC:56` load, with the value the load reads. -/
noncomputable def pc2 (σ : DistState) : Except String Cursor :=
  contOf (prog0.next (start0 σ) σ) [some ((mem1 σ).cell sendHead00)]

/-- The walk of thread `0`'s second segment (after the `DC:56` load). -/
noncomputable def walk2 (σ : DistState) : Except String (Expr.Frame × List Statement) :=
  match pc2 σ with
  | .ok c => (Unroll.walk (genArgs 1 1 1 0 1 0).worker (genArgs 1 1 1 0 1 0).signalRegion c
      (genLib plan0 1 1 1 0 1 0)).run (c.frame (mem1 σ))
  | .error e => .error e

set_option maxRecDepth 200000
set_option maxHeartbeats 40000000

/-- UNSIGNED. From `σS`, thread `0`'s start segment ends at one event, the plain `DC:56` load of
`send_head[0, 0]` (kernel). -/
theorem next0_load_S : loadOf (prog0.next (start0 σS) σS) = some (a0, .access .load sendHead00 .plain) := by
  unfold prog0 start0; decide +kernel

/-- UNSIGNED, CANDIDATE. **The read of a never-written cell on thread `0`'s path**: from `σS`,
after the `DC:56` load, thread `0`'s next segment reads its exchange cell at `DC:62` and refuses
with the plain-read refusal (kernel). -/
theorem walk2_S : errText (walk2 σS) = "buffer cell is not an integer" := by
  unfold walk2 pc2 mem1 prog0 start0; decide +kernel

/-- UNSIGNED. From `σXS 3` the same segment runs (kernel). -/
theorem walk2_XS3 : isErr (walk2 (σXS 3)) = Bool.false := by
  unfold walk2 pc2 mem1 prog0 start0; decide +kernel

/-! ## Three steps of thread `0` from `σXS v` -/

/-- Spaces `a` reaches with no symmetric-heap entry: its own rank's global memory and, for a
thread, its own local space. -/
def ownSpace (a : Agent) (p : Addr) : Bool :=
  match a, p.space with
  | _, .global r => r == a.rankOf
  | .thread c' _ t', .«local» c t => c' == c && t' == t
  | _, _ => Bool.false

theorem ownSpace_sound {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {p : Addr}
    (h : ownSpace a p = Bool.true) : AccessibleAt symm a p := by
  obtain ⟨sp, rg, off⟩ := p
  cases sp <;> cases a <;> simp_all [ownSpace, AccessibleAt, Accessible]

/-- Every region a name list binds is in `a`'s own space. -/
def homeB (a : Agent) (names : List (Name × Expr.Scalar)) : Bool :=
  names.all fun x => match x.2 with
    | .region r => ownSpace a r.base
    | _ => Bool.true

theorem homeB_sound {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {names : List (Name × Expr.Scalar)}
    (h : homeB a names = Bool.true) : Expr.Home symm a names := by
  intro n r hm
  have := List.all_eq_true.1 h _ hm
  exact ownSpace_sound this

def pcHome (a : Agent) : Except String Cursor → Bool
  | .ok p => homeB a p.names
  | .error _ => Bool.false

theorem pcHome_sound {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {pc : Except String Cursor}
    (h : pcHome a pc = Bool.true) : ∃ p, pc = .ok p ∧ Expr.Home symm a p.names := by
  cases pc with
  | error e => simp [pcHome] at h
  | ok p => exact ⟨p, rfl, homeB_sound h⟩

/-- The kernel facts for one `v`: the load, the continuation's home, its segment, and `finish`. -/
def facts (v : Int) : Prop :=
  loadOf (prog0.next (start0 (σXS v)) (σXS v)) = some (a0, .access .load sendHead00 .plain) ∧
  ((prog0.segment (start0 (σXS v))).run (σXS v)).isSome = Bool.true ∧
  pcHome a0 (pc2 (σXS v)) = Bool.true ∧
  ((prog0.segment (pc2 (σXS v))).run (mem1 (σXS v))).isSome = Bool.true ∧
  ((prog0.next (pc2 (σXS v)) (mem1 (σXS v))).cursor).isNone = Bool.true

theorem facts_3 : facts 3 := by
  unfold facts pc2 mem1 prog0 start0
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

theorem facts_m1 : facts (-1) := by
  unfold facts pc2 mem1 prog0 start0
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- UNSIGNED, CANDIDATE. **Three steps of scan thread `0` at `M = 1`**, from `σXS v` (`σX` with
integer `send_head` cells `v`), with no premise beyond the kernel facts `facts v`: the start
segment, the `DC:56` load event (one-event group, `Fire.load`), and the next segment, which takes
the `DC:62` exchange read and the rest of the body; then the thread has finished. -/
theorem genK27_scan_three_steps_of_facts (env : Dist.Launch Unit) {v : Int} (hf : facts v) :
    ∃ f, Run (genK27Launch plan0 env (σXS v) 1 1 1) ((genK27Launch plan0 env (σXS v) 1 1 1).initial (σXS v))
      [.agent a0, .agent a0, .agent a0] f ∧ f.pc a0 = none := by
  obtain ⟨hl, hs1, hh, hs2, hfin⟩ := hf
  have hp := genK27_program plan0 env (σXS v) (N := 1) (C := 1) (M := 1) (r := 0) (b := 1) (tx := 0)
    (by decide) (by decide) (by decide)
  have hst := genK27_start plan0 env k27Check_111 (σ₀ := σXS v) (N := 1) (C := 1) (M := 1) (r := 0)
    (b := 1) (tx := 0) (by decide) (by decide) (by decide) (by decide) (by decide) (σXS_numRanks v)
  have hnext := loadOf_some hl
  obtain ⟨m1, hm1⟩ := Option.isSome_iff_exists.1 hs1
  have hmem1 : mem1 (σXS v) = m1 := by simp [mem1, hm1]
  obtain ⟨c2, hc2, hhome⟩ := pcHome_sound (symm := (genK27Launch plan0 env (σXS v) 1 1 1).symm) hh
  obtain ⟨m2, hm2⟩ := Option.isSome_iff_exists.1 hs2
  set L := genK27Launch plan0 env (σXS v) 1 1 1 with hL
  have hprog : L.program a0 = prog0 := hp
  -- step 1: the start segment
  have hacc1 := genK27_start_access plan0 env (σ₀ := σXS v) (N := 1) (C := 1) (M := 1) (r := 0) (b := 1)
    (tx := 0) (by decide) (by decide) (by decide) (by decide) (by decide) (σXS_numRanks v) (σXS v)
  let s1 : Config (Except String Cursor) :=
    { (L.initial (σXS v)) with
      mem := m1
      history := (L.initial (σXS v)).history ++
        [.segment a0 (((L.program a0).segment (start0 (σXS v))).reads (σXS v))
          (((L.program a0).segment (start0 (σXS v))).writes (σXS v))]
      pc := Function.update (L.initial (σXS v)).pc a0
        (((L.program a0).next (start0 (σXS v)) (σXS v)).cursor) }
  have st1 : step L (L.initial (σXS v)) (.agent a0) s1 :=
    step.segment (by simp [Launch.initial, hst, start0]) rfl
      (genK27_segment_agent plan0 env (σXS v) (by decide) (by decide) (by decide) _)
      (fun p hp' => ⟨hacc1 p hp', by simp [Launch.initial, Machine.trace, InFlight, Transfer.pending]⟩)
      (by rw [hprog]; exact hm1)
  -- step 2: the `DC:56` load
  have hpc1 : s1.pc a0 = some (.waiting ⟨a0, .access .load sendHead00 .plain, .noValue⟩ []
      (contOf (prog0.next (start0 (σXS v)) (σXS v)))) := by
    simp only [s1, Function.update_self, hprog]
    rw [hnext]; rfl
  let s2 : Config (Except String Cursor) :=
    { s1 with
      history := s1.history ++ [.issued a0 ⟨a0, .access .load sendHead00 .plain, .noValue⟩]
      pc := Function.update s1.pc a0
        (some (.ready (contOf (prog0.next (start0 (σXS v)) (σXS v)) [some (m1.cell sendHead00)]))) }
  have st2 : step L s1 (.agent a0) s2 := by
    have hg : FireGroup L a0 s1.toMachine [⟨a0, .access .load sendHead00 .plain, .noValue⟩]
        ⟨m1, s1.history ++ [.issued a0 ⟨a0, .access .load sendHead00 .plain, .noValue⟩], s1.pending⟩
        [some (m1.cell sendHead00)] :=
      .cons (fun k p m hk => by
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hk
          obtain ⟨-, rfl, -⟩ := hk
          exact ownSpace_sound (by decide))
        (fun k p m _ => by simp [s1, Launch.initial, Machine.trace, InFlight, Transfer.pending, Occurrence.event?])
        (by simp [PendingFence, s1, Launch.initial])
        (Fire.load a0 sendHead00 .plain) (.nil _)
    exact step.fire hpc1 (fun x hx => by
      simp only [List.mem_singleton] at hx
      subst hx
      simp [a0, genAgent, Agent.within]) hg
  -- step 3: the second segment
  have hpc2 : pc2 (σXS v) = contOf (prog0.next (start0 (σXS v)) (σXS v)) [some (m1.cell sendHead00)] := by
    simp [pc2, hmem1]
  have hw : (genArgs 1 1 1 0 1 0).worker.agent = a0 := genArgs_agent 1 1 1 0 1 0
  have hacc2 := Unroll.program_segment_home (symm := L.symm) (lib := genLib plan0 1 1 1 0 1 0)
    (threadLibraryAt_contractsHome L.symm (genArgs 1 1 1 0 1 0).worker
      (genArgs 1 1 1 0 1 0).worker.mode (genArgs 1 1 1 0 1 0).worker.support
      (genArgs 1 1 1 0 1 0).worker.rounding plan0)
    (thread_allocsScoped _ _ _) (genArgs 1 1 1 0 1 0).signalRegion c2
    (by rw [hw]; exact hhome) m1
  rw [hw] at hacc2
  let s3 : Config (Except String Cursor) :=
    { s2 with
      mem := m2
      history := s2.history ++ [.segment a0 (((L.program a0).segment (.ok c2)).reads m1)
        (((L.program a0).segment (.ok c2)).writes m1)]
      pc := Function.update s2.pc a0 (((L.program a0).next (.ok c2) m1).cursor) }
  have st3 : step L s2 (.agent a0) s3 :=
    step.segment (by simp only [s2, Function.update_self]; rw [← hpc2, hc2]) rfl
      (genK27_segment_agent plan0 env (σXS v) (by decide) (by decide) (by decide) _)
      (fun p hp' => ⟨by rw [hprog] at hp'; exact hacc2 p hp',
        by simp [s2, s1, Launch.initial, Machine.trace, InFlight, Transfer.pending, Occurrence.event?]⟩)
      (by rw [hprog, ← hc2, show s2.mem = mem1 (σXS v) from hmem1.symm]; exact hm2)
  refine ⟨s3, .cons st1 (.cons st2 (.cons st3 (.nil _))), ?_⟩
  simp only [s3, Function.update_self, hprog]
  rw [← hc2, ← hmem1]
  exact Option.isNone_iff_eq_none.1 hfin

/-- UNSIGNED, CANDIDATE. `genK27_scan_three_steps_of_facts` at `send_head[0, 0] = 3` (no
`DC:69` store) and `= -1` (the `DC:69` store). -/
theorem genK27_scan_three_steps_XS (env : Dist.Launch Unit) :
    (∃ f, Run (genK27Launch plan0 env (σXS 3) 1 1 1) ((genK27Launch plan0 env (σXS 3) 1 1 1).initial (σXS 3))
      [.agent a0, .agent a0, .agent a0] f ∧ f.pc a0 = none) ∧
    (∃ f, Run (genK27Launch plan0 env (σXS (-1)) 1 1 1)
      ((genK27Launch plan0 env (σXS (-1)) 1 1 1).initial (σXS (-1)))
      [.agent a0, .agent a0, .agent a0] f ∧ f.pc a0 = none) :=
  ⟨genK27_scan_three_steps_of_facts env facts_3, genK27_scan_three_steps_of_facts env facts_m1⟩

#axiomsClean exTouchL_append
#axiomsClean genK27_exchange_unwritten
#axiomsClean accessibleAt_local
#axiomsClean σXS_eq_σS
#axiomsClean loadOf_some
#axiomsClean next0_load_S
#axiomsClean walk2_S
#axiomsClean walk2_XS3
#axiomsClean ownSpace_sound
#axiomsClean homeB_sound
#axiomsClean pcHome_sound
#axiomsClean facts_3
#axiomsClean facts_m1
#axiomsClean genK27_scan_three_steps_of_facts
#axiomsClean genK27_scan_three_steps_XS
#print axioms genK27_exchange_unwritten
#print axioms walk2_S
#print axioms genK27_scan_three_steps_XS

end VeriTile.Bench.DeepEP.GeneratedK27Exchange
