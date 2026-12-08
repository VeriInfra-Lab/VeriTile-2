import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

/-! Concrete negative example for MoE D5 (`reduce_topk_allreduce_kernel`, `D5:597-642`).

In pinned `moe_reduce_ar.py`, `reduce_topk_allreduce_kernel` launches `NUM_COMM_SM = 32`
CTAs per rank (`D5:675, 683`) with `use_cooperative=True` (`D5:687-688`). For each
chunk `n_chunk`, every CTA writes its disjoint tiles to `symm_reduce_buffer` (`D5:597-614`),
and immediately afterward—with no grid barrier and no CTA barrier—CTA `0` executes
`st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")` (`D5:616-617`),
polls every peer's `topk_done_ptr + n_chunk` with `ld(..., scope="sys", semantic="acquire")`
(`D5:619-622`), and only then do all CTAs execute `barrier_on_this_grid` (`D5:624`)
before reading every peer's `symm_reduce_buffer` (`D5:638-642`).

This module is a hand-written model of the 2-rank, 2-CTA (`pid ∈ {0, 1}`), 1-chunk
synchronization protocol of `reduce_topk_allreduce_kernel` in `VeriTile.Dist`
(not derived from the compiled excerpts in `Kernels.lean` or from `SourceCases.lean.in`):
- `original_missing_grid_barrier_race` and `original_not_drf` prove a reachable
  `DataRace` (and `¬ DRF`) on `symm_reduce_buffer[rank 0, tile 1]` between rank 0
  CTA 1's plain local reduction store (`D5:614`) and rank 1 CTA 1's plain cross-PE
  load (`D5:640`), even though rank 1 CTA 0 acquires `topk_done[0] = 1` and both
  CTAs on rank 1 pass `barrier_on_this_grid` (`D5:624`).
- `repaired_blocks_premature_publish` exhibits one reachable state in which inserting
  a pre-publish `barrier_on_this_grid` before `if pid == 0: st(...)` leaves rank 0
  CTA 0 waiting at the inserted barrier (`BlockedGroup`, count `1 < 2`) while rank 0
  CTA 1 has not arrived; no DRF or progress result is proved for the repaired variant.

This module is a hand-written synchronization protocol model and makes no
whole-kernel functional correctness claim (whole-kernel proof waits on `#187`). -/

namespace VeriTile.Bench.MoeReduceAR.OriginalRace
open VeriTile.Dist VeriTile.Triton

/-- Symmetric address for tile `p` of `symm_reduce_buffer` on rank `r`. -/
def reduceCell (r p : Nat) : Addr := ⟨.global r, "symm_reduce_buffer", p⟩

/-- Symmetric address for `topk_done_ptr[0]` on rank `r`. -/
def flagCell (r : Nat) : Addr := ⟨.global r, "topk_done_ptr", 0⟩

/-- Symmetric address for tile `p` of `symm_output_buffer` on rank `r`. -/
def outCell (r p : Nat) : Addr := ⟨.global r, "symm_output_buffer", p⟩

/-- CTA `p` on rank `r`. -/
def cta (r p : Fin 2) : Agent := .cta ⟨r.val, [p.val]⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297-301`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => true
  | _ => false

/-- Post-poll grid barrier counter for rank `r` (`D5:624`). -/
def postBarrier (r : Nat) : Counter := .rendezvous r

/-- Pre-publish grid barrier counter for rank `r` in the repaired protocol. -/
def preBarrier (r : Nat) : Counter := .rendezvous (2 + r)

private def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

private def localStoreSeg (w : CellWrites) (r p : Fin 2) : Segment where
  agent := cta r p
  run s := some (w.put s (reduceCell r.val p.val) (.of .nat (10 * r.val + p.val + 1)))
  reads _ := ∅
  writes _ := {reduceCell r.val p.val}

private def allreduceReadSeg (w : CellWrites) (r p : Fin 2) : Segment where
  agent := cta r p
  run s := some (w.put s (outCell r.val p.val) (s.cell (reduceCell 0 p.val)))
  reads _ := {reduceCell 0 p.val, reduceCell 1 p.val}
  writes _ := {outCell r.val p.val}

/-! ### Original protocol (`D5:597-642`, missing pre-publish grid barrier) -/

inductive PC where
  | localWrite
  | pollPeer0
  | pollPeer1
  | arriveGrid
  | waitGrid
  | allreduceRead
  deriving DecidableEq

private def publishEmit (r : Fin 2) : Emission :=
  ⟨cta r 0, .access .store (flagCell r.val) (.atomic .sys .release), .store (.of .nat 1)⟩

private def pollEmit (r : Fin 2) (peer : Nat) : Emission :=
  ⟨cta r 0, .wait (.word (flagCell peer)) .eq 1 (.atomic .sys .acquire), .noValue⟩

private def arriveEmit (c : Counter) (r p : Fin 2) : Emission :=
  ⟨cta r p, .bump ⟨c, .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

private def waitEmit (c : Counter) (r p : Fin 2) : Emission :=
  ⟨cta r p, .wait c .ge 2 (.atomic .gpu .acqRel), .noValue⟩

private def origProgram (w : CellWrites) (r p : Fin 2) : AgentProgram PC where
  segment
    | .localWrite => localStoreSeg w r p
    | .allreduceRead => allreduceReadSeg w r p
    | _ => idleSeg (cta r p)
  next pc _ :=
    match pc with
    | .localWrite =>
        if p = 0 then
          .emitGroup (publishEmit r) [] (fun _ => .pollPeer0)
        else
          .emitGroup (arriveEmit (postBarrier r.val) r p) [] (fun _ => .waitGrid)
    | .pollPeer0 =>
        .emitGroup (pollEmit r 0) [] (fun _ => .pollPeer1)
    | .pollPeer1 =>
        .emitGroup (pollEmit r 1) [] (fun _ => .arriveGrid)
    | .arriveGrid =>
        .emitGroup (arriveEmit (postBarrier r.val) r p) [] (fun _ => .waitGrid)
    | .waitGrid =>
        .emitGroup (waitEmit (postBarrier r.val) r p) [] (fun _ => .allreduceRead)
    | .allreduceRead => .finish

private def dummyProgram (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

private def rankGridRoster : Counter → Option (List Agent)
  | .rendezvous 0 => some [cta 0 0, cta 0 1]
  | .rendezvous 1 => some [cta 1 0, cta 1 1]
  | .rendezvous 2 => some [cta 0 0, cta 0 1]
  | .rendezvous 3 => some [cta 1 0, cta 1 1]
  | _ => none

/-- 2-rank, 2-CTA launch of the original `reduce_topk_allreduce_kernel`
synchronization protocol (`D5:597-642`). -/
def originalLaunch (w : CellWrites) : Launch PC where
  program
    | .cta ⟨0, [0]⟩ => origProgram w 0 0
    | .cta ⟨0, [1]⟩ => origProgram w 0 1
    | .cta ⟨1, [0]⟩ => origProgram w 1 0
    | .cta ⟨1, [1]⟩ => origProgram w 1 1
    | a => dummyProgram a
  start
    | .cta ⟨0, [0]⟩ => some .localWrite
    | .cta ⟨0, [1]⟩ => some .localWrite
    | .cta ⟨1, [0]⟩ => some .localWrite
    | .cta ⟨1, [1]⟩ => some .localWrite
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster := rankGridRoster
  cells := w

private theorem symm_accessible (a : Agent) (p : Addr) (hs : isSymm p.region = true)
    (hg : ∃ r, p.space = .global r) : AccessibleAt isSymm a p := by
  obtain ⟨r, hp⟩ := hg
  refine ⟨?_, ?_⟩
  · rw [hp]; exact accessible_global a r
  · rw [hp]; exact Or.inr hs

private theorem no_inFlight_of_no_transfer {s : Config P}
    (h : ∀ ae ∈ s.trace, ∀ t, ae.2 ≠ .initiate t) (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, _⟩
  change 0 < s.trace.countP _ - s.trace.countP _ at hpos
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    simp [h ae hae t]
  omega

private theorem segStep {P} (l : Launch P) (s : Config P) (a : Agent) (pc : P) (seg : Segment)
    {mem : DistState} (atPC : s.pc a = some (.ready pc))
    (code : seg = (l.program a).segment pc) (owner : seg.agent = a)
    (access : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt l.symm a p ∧ ¬ InFlight s.trace p)
    (success : seg.run s.mem = some mem) :
    step l s (.agent a)
      { s with
        mem := mem
        history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) } :=
  step.segment atPC code owner access success

private theorem fireOneStep {P} (l : Launch P) (s : Config P) (a : Agent)
    (x : Emission) (k : List (Option MemCell) → P) {mem : DistState} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting x [] k))
    (owned : x.actor = a)
    (acc : x.event.AccessibleBy l.symm x.actor)
    (avail : ∀ kd p m, (kd, p, m) ∈ x.event.accesses → ¬ InFlight s.trace p)
    (empty : s.pending = [])
    (fire : Fire l s.toMachine x mem s.pending v) :
    step l s (.agent a)
      { mem := mem
        history := s.history ++ [.issued a x]
        pending := s.pending
        pc := Function.update s.pc a (some (.ready (k [v]))) } := by
  apply step.fire atPC
  · intro y hy; simp at hy; subst y; rw [owned]; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  · exact FireGroup.cons acc avail
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [empty] at ho)
      fire
      (FireGroup.nil _)

private theorem orig_race_on_history (w : CellWrites) (h0 : History) :
    DataRace (originalLaunch w)
      (h0 ++ [.segment (cta 0 1) ∅ {reduceCell 0 1},
              .segment (cta 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}]) := by
  set h := h0 ++ [.segment (cta 0 1) ∅ {reduceCell 0 1},
                  .segment (cta 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}]
  set i := h0.length
  set j := h0.length + 1
  have hi : h[i]? = some (.segment (cta 0 1) ∅ {reduceCell 0 1}) := by
    simp [h, i]
  have hj : h[j]? = some (.segment (cta 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) := by
    simp [h, j]
  have unordered : ¬ HB (originalLaunch w) h (reduceCell 0 1) i j := by
    intro hb
    cases hb with
    | tail first last =>
      have h1 := HB.lt first
      have h2 := HB.lt (Relation.TransGen.single last)
      omega
    | single e =>
      obtain ⟨x, y, hx, hy, _, po | round | delivery | sync | count | m6 | quiet⟩ := e
      all_goals rw [hi] at hx; rw [hj] at hy; injection hx with hx; injection hy with hy; subst x; subst y
      · obtain ⟨a, ha1, ha2⟩ := po
        simp [Occurrence.program?] at ha1 ha2
        have : cta 0 1 = cta 1 1 := ha1.trans ha2.symm
        exact absurd this (by decide)
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := round
        simp [hi, Occurrence.event?] at hsrc
      · obtain ⟨_, _, hsrc, _⟩ := delivery
        simp [Occurrence.event?] at hsrc
      · obtain ⟨_, _, _, _, hsrc, _⟩ := sync
        simp [Occurrence.event?] at hsrc
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := count
        simp [hi, Occurrence.event?] at hsrc
      · obtain ⟨_, _, _, del⟩ := m6.delivered
        simp [hi, Occurrence.event?] at del
      · obtain ⟨_, _, _, del⟩ := quiet.delivered
        simp [hi, Occurrence.event?] at del
  refine ⟨i, j, .segment (cta 0 1) ∅ {reduceCell 0 1},
          .segment (cta 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1},
          reduceCell 0 1, .store, .load, .plain, .plain,
          by omega, hi, hj, ?_, ?_, Or.inl rfl, ?_, unordered⟩
  · simp [Occurrence.access]
  · simp [Occurrence.access]
  · simp [Mode.AtomicFor]

private theorem trace_no_initiate_of_list {h : History}
    (hn : ∀ o ∈ h, ∀ ae ∈ o.event?, ∀ t, ae.2 ≠ .initiate t) :
    ∀ ae ∈ h.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t := by
  intro ae hae t
  rw [List.mem_filterMap] at hae
  obtain ⟨o, ho, heo⟩ := hae
  exact hn o ho ae heo t

private theorem no_init_append {h : History} {o : Occurrence}
    (h1 : ∀ x ∈ h, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t)
    (h2 : ∀ ae ∈ o.event?, ∀ t, ae.2 ≠ .initiate t) :
    ∀ x ∈ h ++ [o], ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t := by
  intro x hx
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · exact h1 x hx
  · exact h2

private theorem read_of_nat (n : Nat) : (MemCell.of .nat n).readAs .nat = some n := by
  simp [MemCell.of, MemCell.readAs]

/-- Concrete negative example for MoE D5 (`reduce_topk_allreduce_kernel`, `D5:597-642`):
in the 2-rank, 2-CTA launch of the original protocol, rank 0 CTA 0 publishes
`topk_done[0] = 1` without a pre-publish grid barrier, allowing rank 1 CTA 1 to pass
rank 1's `barrier_on_this_grid` and read `symm_reduce_buffer[rank 0, tile 1]`
concurrently with rank 0 CTA 1's plain store (`DataRace`). -/
theorem original_missing_grid_barrier_race (w : CellWrites) (mem : DistState) :
    ∃ cs f, Run (originalLaunch w) ((originalLaunch w).initial mem) cs f ∧
      DataRace (originalLaunch w) f.history := by
  let l := originalLaunch w
  let s0 := l.initial mem
  have hni0 : ∀ x ∈ s0.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t := by
    intro x hx; simp [s0, l, Launch.initial] at hx
  -- Step 1: Rank 0 CTA 0 writes reduceCell 0 0 and prepares to publish flagCell 0 = 1.
  let s1 : Config PC := { s0 with
    mem := w.put s0.mem (reduceCell 0 0) (.of .nat 1)
    history := s0.history ++ [.segment (cta 0 0) ∅ {reduceCell 0 0}]
    pc := Function.update s0.pc (cta 0 0) (some (.waiting (publishEmit 0) [] (fun _ => .pollPeer0))) }
  have step1 : step l s0 (.agent (cta 0 0)) s1 :=
    segStep l s0 (cta 0 0) PC.localWrite (localStoreSeg w 0 0)
      (by rfl) rfl rfl (by
        intro p hp; simp [localStoreSeg] at hp; subst p
        exact ⟨symm_accessible _ _ rfl ⟨0, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni0) _⟩) rfl
  have hni1 : ∀ x ∈ s1.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni0 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 2: Rank 0 CTA 0 fires st(flagCell 0, 1, sys, release) (D5:617) before Rank 0 CTA 1 runs.
  let s2 : Config PC := { s1 with
    mem := w.put s1.mem (flagCell 0) (.of .nat 1)
    history := s1.history ++ [.issued (cta 0 0) (publishEmit 0)]
    pc := Function.update s1.pc (cta 0 0) (some (.ready .pollPeer0)) }
  have step2 : step l s1 (.agent (cta 0 0)) s2 :=
    fireOneStep l s1 (cta 0 0) (publishEmit 0) (fun _ => .pollPeer0) (by simp [s1]) rfl
      (by intro k p m h; simp [publishEmit, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact symm_accessible _ _ rfl ⟨0, rfl⟩)
      (by intro k p m _; exact no_inFlight_of_no_transfer (trace_no_initiate_of_list hni1) p)
      rfl (Fire.store _ _ _ _)
  have hni2 : ∀ x ∈ s2.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni1 (by intro ae hae t; simp [Occurrence.event?, publishEmit] at hae; subst ae; simp)
  -- Step 3: Rank 1 CTA 0 writes reduceCell 1 0.
  let s3 : Config PC := { s2 with
    mem := w.put s2.mem (reduceCell 1 0) (.of .nat 11)
    history := s2.history ++ [.segment (cta 1 0) ∅ {reduceCell 1 0}]
    pc := Function.update s2.pc (cta 1 0) (some (.waiting (publishEmit 1) [] (fun _ => .pollPeer0))) }
  have step3 : step l s2 (.agent (cta 1 0)) s3 :=
    segStep l s2 (cta 1 0) PC.localWrite (localStoreSeg w 1 0)
      (by simp [s2, s1, s0, l, Launch.initial, originalLaunch, cta]) rfl rfl (by
        intro p hp; simp [localStoreSeg] at hp; subst p
        exact ⟨symm_accessible _ _ rfl ⟨1, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni2) _⟩) rfl
  have hni3 : ∀ x ∈ s3.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni2 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 4: Rank 1 CTA 0 fires st(flagCell 1, 1, sys, release) (D5:617).
  let s4 : Config PC := { s3 with
    mem := w.put s3.mem (flagCell 1) (.of .nat 1)
    history := s3.history ++ [.issued (cta 1 0) (publishEmit 1)]
    pc := Function.update s3.pc (cta 1 0) (some (.ready .pollPeer0)) }
  have step4 : step l s3 (.agent (cta 1 0)) s4 :=
    fireOneStep l s3 (cta 1 0) (publishEmit 1) (fun _ => .pollPeer0) (by simp [s3]) rfl
      (by intro k p m h; simp [publishEmit, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact symm_accessible _ _ rfl ⟨1, rfl⟩)
      (by intro k p m _; exact no_inFlight_of_no_transfer (trace_no_initiate_of_list hni3) p)
      rfl (Fire.store _ _ _ _)
  have hni4 : ∀ x ∈ s4.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni3 (by intro ae hae t; simp [Occurrence.event?, publishEmit] at hae; subst ae; simp)
  -- Step 5: Rank 1 CTA 0 opens pollPeer0 (idle segment).
  let s5 : Config PC := { s4 with
    history := s4.history ++ [.segment (cta 1 0) ∅ ∅]
    pc := Function.update s4.pc (cta 1 0) (some (.waiting (pollEmit 1 0) [] (fun _ => .pollPeer1))) }
  have step5 : step l s4 (.agent (cta 1 0)) s5 :=
    segStep l s4 (cta 1 0) PC.pollPeer0 (idleSeg (cta 1 0))
      (by simp [s4]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  have hni5 : ∀ x ∈ s5.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni4 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 6: Rank 1 CTA 0 acquires flagCell 0 == 1 (D5:621, peer = 0).
  have hflag0 : s5.toMachine.count? l.initialCount (.word (flagCell 0)) = some 1 := by
    simp only [Machine.count?, s5, s4, s3, s2]
    rw [w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide), w.read_same]
    exact read_of_nat 1
  let s6 : Config PC := { s5 with
    history := s5.history ++ [.issued (cta 1 0) (pollEmit 1 0)]
    pc := Function.update s5.pc (cta 1 0) (some (.ready .pollPeer1)) }
  have step6 : step l s5 (.agent (cta 1 0)) s6 :=
    fireOneStep l s5 (cta 1 0) (pollEmit 1 0) (fun _ => .pollPeer1) (by simp [s5]) rfl
      (by intro k p m h; simp [pollEmit, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact symm_accessible _ _ rfl ⟨0, rfl⟩)
      (by intro k p m _; exact no_inFlight_of_no_transfer (trace_no_initiate_of_list hni5) p)
      rfl (Fire.wait _ _ _ _ _ 1 hflag0 rfl)
  have hni6 : ∀ x ∈ s6.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni5 (by intro ae hae t; simp [Occurrence.event?, pollEmit] at hae; subst ae; simp)
  -- Step 7: Rank 1 CTA 0 opens pollPeer1 (idle segment).
  let s7 : Config PC := { s6 with
    history := s6.history ++ [.segment (cta 1 0) ∅ ∅]
    pc := Function.update s6.pc (cta 1 0) (some (.waiting (pollEmit 1 1) [] (fun _ => .arriveGrid))) }
  have step7 : step l s6 (.agent (cta 1 0)) s7 :=
    segStep l s6 (cta 1 0) PC.pollPeer1 (idleSeg (cta 1 0))
      (by simp [s6]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  have hni7 : ∀ x ∈ s7.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni6 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 8: Rank 1 CTA 0 acquires flagCell 1 == 1 (D5:621, peer = 1).
  have hflag1 : s7.toMachine.count? l.initialCount (.word (flagCell 1)) = some 1 := by
    simp only [Machine.count?, s7, s6, s5, s4]
    rw [w.read_same]
    exact read_of_nat 1
  let s8 : Config PC := { s7 with
    history := s7.history ++ [.issued (cta 1 0) (pollEmit 1 1)]
    pc := Function.update s7.pc (cta 1 0) (some (.ready .arriveGrid)) }
  have step8 : step l s7 (.agent (cta 1 0)) s8 :=
    fireOneStep l s7 (cta 1 0) (pollEmit 1 1) (fun _ => .arriveGrid) (by simp [s7]) rfl
      (by intro k p m h; simp [pollEmit, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact symm_accessible _ _ rfl ⟨1, rfl⟩)
      (by intro k p m _; exact no_inFlight_of_no_transfer (trace_no_initiate_of_list hni7) p)
      rfl (Fire.wait _ _ _ _ _ 1 hflag1 rfl)
  have hni8 : ∀ x ∈ s8.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni7 (by intro ae hae t; simp [Occurrence.event?, pollEmit] at hae; subst ae; simp)
  -- Step 9: Rank 1 CTA 0 opens arriveGrid (idle segment).
  let s9 : Config PC := { s8 with
    history := s8.history ++ [.segment (cta 1 0) ∅ ∅]
    pc := Function.update s8.pc (cta 1 0) (some (.waiting (arriveEmit (postBarrier 1) 1 0) [] (fun _ => .waitGrid))) }
  have step9 : step l s8 (.agent (cta 1 0)) s9 :=
    segStep l s8 (cta 1 0) PC.arriveGrid (idleSeg (cta 1 0))
      (by simp [s8]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  have hni9 : ∀ x ∈ s9.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni8 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 10: Rank 1 CTA 0 arrives at postBarrier 1 (count becomes 1).
  let s10 : Config PC := { s9 with
    history := s9.history ++ [.issued (cta 1 0) (arriveEmit (postBarrier 1) 1 0)]
    pc := Function.update s9.pc (cta 1 0) (some (.ready .waitGrid)) }
  have step10 : step l s9 (.agent (cta 1 0)) s10 :=
    fireOneStep l s9 (cta 1 0) (arriveEmit (postBarrier 1) 1 0) (fun _ => .waitGrid) (by simp [s9]) rfl
      (by intro k p m h; simp [arriveEmit, Event.accesses, Bump.accesses, postBarrier] at h)
      (by intro k p m h; simp [arriveEmit, Event.accesses, Bump.accesses, postBarrier] at h)
      rfl (Fire.bump (cta 1 0) ⟨postBarrier 1, .add, 1, .atomic .gpu .acqRel⟩ 0 (fun _ => rfl))
  have hni10 : ∀ x ∈ s10.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni9 (by intro ae hae t; simp [Occurrence.event?, arriveEmit] at hae; subst ae; simp)
  -- Step 11: Rank 1 CTA 1 writes reduceCell 1 1 and prepares to arrive at postBarrier 1.
  let s11 : Config PC := { s10 with
    mem := w.put s10.mem (reduceCell 1 1) (.of .nat 12)
    history := s10.history ++ [.segment (cta 1 1) ∅ {reduceCell 1 1}]
    pc := Function.update s10.pc (cta 1 1) (some (.waiting (arriveEmit (postBarrier 1) 1 1) [] (fun _ => .waitGrid))) }
  have step11 : step l s10 (.agent (cta 1 1)) s11 :=
    segStep l s10 (cta 1 1) PC.localWrite (localStoreSeg w 1 1)
      (by simp [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, l, Launch.initial, originalLaunch, cta]) rfl rfl (by
        intro p hp; simp [localStoreSeg] at hp; subst p
        exact ⟨symm_accessible _ _ rfl ⟨1, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni10) _⟩) rfl
  have hni11 : ∀ x ∈ s11.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni10 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 12: Rank 1 CTA 1 arrives at postBarrier 1 (count becomes 2).
  let s12 : Config PC := { s11 with
    history := s11.history ++ [.issued (cta 1 1) (arriveEmit (postBarrier 1) 1 1)]
    pc := Function.update s11.pc (cta 1 1) (some (.ready .waitGrid)) }
  have step12 : step l s11 (.agent (cta 1 1)) s12 :=
    fireOneStep l s11 (cta 1 1) (arriveEmit (postBarrier 1) 1 1) (fun _ => .waitGrid) (by simp [s11]) rfl
      (by intro k p m h; simp [arriveEmit, Event.accesses, Bump.accesses, postBarrier] at h)
      (by intro k p m h; simp [arriveEmit, Event.accesses, Bump.accesses, postBarrier] at h)
      rfl (Fire.bump (cta 1 1) ⟨postBarrier 1, .add, 1, .atomic .gpu .acqRel⟩ 1 (fun _ => rfl))
  have hni12 : ∀ x ∈ s12.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni11 (by intro ae hae t; simp [Occurrence.event?, arriveEmit] at hae; subst ae; simp)
  -- Step 13: Rank 1 CTA 1 opens waitGrid (idle segment).
  let s13 : Config PC := { s12 with
    history := s12.history ++ [.segment (cta 1 1) ∅ ∅]
    pc := Function.update s12.pc (cta 1 1) (some (.waiting (waitEmit (postBarrier 1) 1 1) [] (fun _ => .allreduceRead))) }
  have step13 : step l s12 (.agent (cta 1 1)) s13 :=
    segStep l s12 (cta 1 1) PC.waitGrid (idleSeg (cta 1 1))
      (by simp [s12]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  have hni13 : ∀ x ∈ s13.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni12 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 14: Rank 1 CTA 1 passes barrier_on_this_grid (postBarrier 1 count == 2 >= 2).
  have hbar1 : s13.toMachine.count? l.initialCount (postBarrier 1) = some 2 := by
    rfl
  let s14 : Config PC := { s13 with
    history := s13.history ++ [.issued (cta 1 1) (waitEmit (postBarrier 1) 1 1)]
    pc := Function.update s13.pc (cta 1 1) (some (.ready .allreduceRead)) }
  have step14 : step l s13 (.agent (cta 1 1)) s14 :=
    fireOneStep l s13 (cta 1 1) (waitEmit (postBarrier 1) 1 1) (fun _ => .allreduceRead) (by simp [s13]) rfl
      (by intro k p m h; simp [waitEmit, Event.accesses, postBarrier] at h)
      (by intro k p m h; simp [waitEmit, Event.accesses, postBarrier] at h)
      rfl (Fire.wait _ _ _ _ _ 2 hbar1 (Nat.le_refl 2))
  have hni14 : ∀ x ∈ s14.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni13 (by intro ae hae t; simp [Occurrence.event?, waitEmit] at hae; subst ae; simp)
  -- Step 15: Rank 0 CTA 1 executes localWrite (plain store to reduceCell 0 1, D5:614).
  let s15 : Config PC := { s14 with
    mem := w.put s14.mem (reduceCell 0 1) (.of .nat 2)
    history := s14.history ++ [.segment (cta 0 1) ∅ {reduceCell 0 1}]
    pc := Function.update s14.pc (cta 0 1) (some (.waiting (arriveEmit (postBarrier 0) 0 1) [] (fun _ => .waitGrid))) }
  have step15 : step l s14 (.agent (cta 0 1)) s15 :=
    segStep l s14 (cta 0 1) PC.localWrite (localStoreSeg w 0 1)
      (by simp [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, l, Launch.initial, originalLaunch, cta])
      rfl rfl (by
        intro p hp; simp [localStoreSeg] at hp; subst p
        exact ⟨symm_accessible _ _ rfl ⟨0, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni14) _⟩) rfl
  have hni15 : ∀ x ∈ s15.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t :=
    no_init_append hni14 (by intro ae hae; simp [Occurrence.event?] at hae)
  -- Step 16: Rank 1 CTA 1 executes allreduceRead (plain load of reduceCell 0 1, D5:640) — RACE!
  let s16 : Config PC := { s15 with
    mem := w.put s15.mem (outCell 1 1) (s15.mem.cell (reduceCell 0 1))
    history := s15.history ++ [.segment (cta 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}]
    pc := Function.update s15.pc (cta 1 1) none }
  have step16 : step l s15 (.agent (cta 1 1)) s16 :=
    segStep l s15 (cta 1 1) PC.allreduceRead (allreduceReadSeg w 1 1)
      (by simp [s15, s14, cta]) rfl rfl (by
        intro p hp
        simp [allreduceReadSeg] at hp
        rcases hp with rfl | (rfl | rfl)
        · exact ⟨symm_accessible _ _ rfl ⟨1, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni15) _⟩
        · exact ⟨symm_accessible _ _ rfl ⟨0, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni15) _⟩
        · exact ⟨symm_accessible _ _ rfl ⟨1, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni15) _⟩) rfl
  refine ⟨_, s16,
    .cons step1 (.cons step2 (.cons step3 (.cons step4 (.cons step5 (.cons step6
      (.cons step7 (.cons step8 (.cons step9 (.cons step10 (.cons step11 (.cons step12
        (.cons step13 (.cons step14 (.cons step15 (.cons step16 (.nil _)))))))))))))))), ?_⟩
  have hhist : s16.history = s14.history ++
      [.segment (cta 0 1) ∅ {reduceCell 0 1},
       .segment (cta 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}] := by
    simp [s16, s15]
  rw [hhist]
  exact orig_race_on_history w s14.history

#axiomsClean original_missing_grid_barrier_race

/-- The 2-rank, 2-CTA original `reduce_topk_allreduce_kernel` protocol is not DRF. -/
theorem original_not_drf (w : CellWrites) (mem : DistState) : ¬ DRF (originalLaunch w) mem := by
  obtain ⟨cs, f, run, race⟩ := original_missing_grid_barrier_race w mem
  exact fun safe => safe cs f run race

#axiomsClean original_not_drf

/-! ### Repaired protocol (pre-publish `barrier_on_this_grid` before `if pid == 0: st(...)`) -/

inductive RepairedPC where
  | localWrite
  | waitPreGrid
  | publishFlag
  | pollPeer0
  | pollPeer1
  | arrivePostGrid
  | waitPostGrid
  | allreduceRead
  deriving DecidableEq

private def repairedProgram (w : CellWrites) (r p : Fin 2) : AgentProgram RepairedPC where
  segment
    | .localWrite => localStoreSeg w r p
    | .allreduceRead => allreduceReadSeg w r p
    | _ => idleSeg (cta r p)
  next pc _ :=
    match pc with
    | .localWrite =>
        .emitGroup (arriveEmit (preBarrier r.val) r p) [] (fun _ => .waitPreGrid)
    | .waitPreGrid =>
        .emitGroup (waitEmit (preBarrier r.val) r p) [] (fun _ =>
          if p = 0 then .publishFlag else .arrivePostGrid)
    | .publishFlag =>
        .emitGroup (publishEmit r) [] (fun _ => .pollPeer0)
    | .pollPeer0 =>
        .emitGroup (pollEmit r 0) [] (fun _ => .pollPeer1)
    | .pollPeer1 =>
        .emitGroup (pollEmit r 1) [] (fun _ => .arrivePostGrid)
    | .arrivePostGrid =>
        .emitGroup (arriveEmit (postBarrier r.val) r p) [] (fun _ => .waitPostGrid)
    | .waitPostGrid =>
        .emitGroup (waitEmit (postBarrier r.val) r p) [] (fun _ => .allreduceRead)
    | .allreduceRead => .finish

private def dummyRepairedProgram (a : Agent) : AgentProgram RepairedPC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- 2-rank, 2-CTA launch with a pre-publish `barrier_on_this_grid` inserted between
the local top-k reduction loop (`D5:597-614`) and `if pid == 0: st(...)` (`D5:616-617`). -/
def repairedLaunch (w : CellWrites) : Launch RepairedPC where
  program
    | .cta ⟨0, [0]⟩ => repairedProgram w 0 0
    | .cta ⟨0, [1]⟩ => repairedProgram w 0 1
    | .cta ⟨1, [0]⟩ => repairedProgram w 1 0
    | .cta ⟨1, [1]⟩ => repairedProgram w 1 1
    | a => dummyRepairedProgram a
  start
    | .cta ⟨0, [0]⟩ => some .localWrite
    | .cta ⟨0, [1]⟩ => some .localWrite
    | .cta ⟨1, [0]⟩ => some .localWrite
    | .cta ⟨1, [1]⟩ => some .localWrite
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster := rankGridRoster
  cells := w

/-- Exhibits one reachable state in the hand-written repaired protocol where rank 0
CTA 0 finishes its local write and arrives at the pre-publish grid barrier before
rank 0 CTA 1 has run, leaving rank 0 CTA 0 blocked at `waitPreGrid` (`BlockedGroup`,
count `1 < 2`). Proves neither DRF nor progress for the repaired variant. -/
theorem repaired_blocks_premature_publish (w : CellWrites) (mem : DistState) :
    ∃ cs f, Run (repairedLaunch w) ((repairedLaunch w).initial mem) cs f ∧
      f.pc (cta 0 0) = some (.waiting (waitEmit (preBarrier 0) 0 0) [] (fun _ => .publishFlag)) ∧
      BlockedGroup (repairedLaunch w) (cta 0 0) f.toMachine [waitEmit (preBarrier 0) 0 0] := by
  let l := repairedLaunch w
  let s0 := l.initial mem
  have hni0 : ∀ x ∈ s0.history, ∀ ae ∈ x.event?, ∀ t, ae.2 ≠ .initiate t := by
    intro x hx; simp [s0, l, Launch.initial] at hx
  let s1 : Config RepairedPC := { s0 with
    mem := w.put s0.mem (reduceCell 0 0) (.of .nat 1)
    history := s0.history ++ [.segment (cta 0 0) ∅ {reduceCell 0 0}]
    pc := Function.update s0.pc (cta 0 0) (some (.waiting (arriveEmit (preBarrier 0) 0 0) [] (fun _ => .waitPreGrid))) }
  have step1 : step l s0 (.agent (cta 0 0)) s1 :=
    segStep l s0 (cta 0 0) RepairedPC.localWrite (localStoreSeg w 0 0)
      (by rfl) rfl rfl (by
        intro p hp; simp [localStoreSeg] at hp; subst p
        exact ⟨symm_accessible _ _ rfl ⟨0, rfl⟩, no_inFlight_of_no_transfer (trace_no_initiate_of_list hni0) _⟩) rfl
  let s2 : Config RepairedPC := { s1 with
    history := s1.history ++ [.issued (cta 0 0) (arriveEmit (preBarrier 0) 0 0)]
    pc := Function.update s1.pc (cta 0 0) (some (.ready .waitPreGrid)) }
  have step2 : step l s1 (.agent (cta 0 0)) s2 :=
    fireOneStep l s1 (cta 0 0) (arriveEmit (preBarrier 0) 0 0) (fun _ => .waitPreGrid) (by simp [s1]) rfl
      (by intro k p m h; simp [arriveEmit, Event.accesses, Bump.accesses, preBarrier] at h)
      (by intro k p m h; simp [arriveEmit, Event.accesses, Bump.accesses, preBarrier] at h)
      rfl (Fire.bump (cta 0 0) ⟨preBarrier 0, .add, 1, .atomic .gpu .acqRel⟩ 0 (fun _ => rfl))
  let s3 : Config RepairedPC := { s2 with
    history := s2.history ++ [.segment (cta 0 0) ∅ ∅]
    pc := Function.update s2.pc (cta 0 0) (some (.waiting (waitEmit (preBarrier 0) 0 0) [] (fun _ => .publishFlag))) }
  have step3 : step l s2 (.agent (cta 0 0)) s3 :=
    segStep l s2 (cta 0 0) RepairedPC.waitPreGrid (idleSeg (cta 0 0))
      (by simp [s2]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  refine ⟨_, s3, .cons step1 (.cons step2 (.cons step3 (.nil _))), by simp [s3], ?_⟩
  refine ⟨[], waitEmit (preBarrier 0) 0 0, [], s3.toMachine, [], rfl, FireGroup.nil _, ?_⟩
  refine ⟨?_, ?_, Or.inr ⟨preBarrier 0, .ge, 2, .atomic .gpu .acqRel, 1, rfl, rfl, rfl, by simp [Cmp.holds]⟩⟩
  · intro k p m h; simp [waitEmit, Event.accesses, preBarrier] at h
  · intro k p m h; simp [waitEmit, Event.accesses, preBarrier] at h

#axiomsClean repaired_blocks_premature_publish

end VeriTile.Bench.MoeReduceAR.OriginalRace
