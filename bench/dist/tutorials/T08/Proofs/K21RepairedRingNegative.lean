import bench.dist.tutorials.T08.Proofs.K21RepairedRingProofs

/-!
# Tutorial 08: Load-Bearing Must-Fail Negative Controls for Our Own Newly Written Single-CTA Fused Ring, Not the Upstream Form (#1859)

Three load-bearing must-fail negative controls on the exact same launch
(`repairedRingLaunch w vals`, `reach := .ownRank`) and exact same admissible initial
states (`ClearedRingFlags init ∧ RepairedRingEnv init`) as `repairedRing_launch_correct`
for **our own newly written single-CTA fused ring**
(`bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`, not the upstream form),
sitting **beside** the unchanged signed T08 model rows (`179–185`):

1. `dropWaitIn_not_drf`: weakens ONLY rank `0` stage `0`'s `waitInEmit`
   (`.atomic .gpu .acquire` wait on `inFlagAddr 0 (segOf 0 0) = 1`) to a plain load.
   Exhibits a 6-step race between rank `0`'s NBI transfer delivery reading
   `flatInAddr 0 (segOf 0 0) false` and `prod 0 (segOf 0 0) false` writing it,
   refuting `DRF`.
2. `dropWaitRed_not_drf`: weakens ONLY rank `1` stage `1`'s `waitRedEmit`
   (`.shmem .acquire` wait on `redFlagAddr 1 (segOf 1 1) = 1`) to a plain load.
   Exhibits a cross-rank race between rank `1`'s compiled stage-1 K21 write to
   `flatRedAddr 1 (segOf 1 1) false` and rank `2`'s (`fromRank 1`) NBI transfer
   delivery writing the same cell with zero cross-rank `HB`, refuting `DRF`.
3. `dropProdSet_not_completes`: drops ONLY `prodSetEmit` on `(0, segOf 0 0)` so
   the second producer leaves `inFlagAddr 0 (segOf 0 0) = 0`. Proves by reachability
   invariant that `ring 0` can never pass `s0WaitIn`, refuting `Completes`.

Every headline theorem passes `#axiomsClean` and pins `#guard_msgs in #print_trust_assumptions`
= `none`.
-/

namespace VeriTile.Bench.T08.K21RepairedRingNegative

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open VeriTile.Bench.T08.K21RepairedRingLaunch

noncomputable section

private abbrev r0 : Fin 4 := ⟨0, by decide⟩
private abbrev r1 : Fin 4 := ⟨1, by decide⟩
private abbrev r2 : Fin 4 := ⟨2, by decide⟩
private abbrev s00 : Fin 4 := segOf r0 ⟨0, by decide⟩
private abbrev s10 : Fin 4 := segOf r1 ⟨0, by decide⟩
private abbrev s11 : Fin 4 := segOf r1 ⟨1, by decide⟩
private abbrev s20 : Fin 4 := segOf r2 ⟨0, by decide⟩

private theorem s20_eq_s11 : s20 = s11 := by decide
private theorem toRank_r2 : toRank r2 = r1 := by decide
private theorem toRank_r1 : toRank r1 = r0 := by decide
private theorem ring_ne_prod (r r' s : Fin 4) (q : Bool) : ring r ≠ prod r' s q :=
  (prod_ne_ring r' s r q).symm

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem accessibleAt_own_rank (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isFlatSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem not_inFlight_of_no_init {h : History} {p : Addr}
    (hno : ∀ x ∈ h, ∀ a t, x.event? = some (a, .initiate t) → p ∉ t.dst) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, hpDst⟩
  have hinitPos : 0 < (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, haeMem, haeEq⟩ := List.countP_pos_iff.mp hinitPos
  have htEq : ae.2 = .initiate t := of_decide_eq_true haeEq
  obtain ⟨occ, hoccMem, hoccEv⟩ := List.mem_filterMap.mp haeMem
  have hEv : occ.event? = some (ae.1, .initiate t) := by
    rw [hoccEv]; congr 1; exact Prod.ext rfl htEq
  exact hno occ hoccMem ae.1 t hEv hpDst

private theorem flatRingTransfer_accessible (r : Fin 4) (h : Fin 3) :
    (Event.complete (flatRingTransfer r h)).AccessibleBy isFlatSymm (ring r) := by
  intro kind p mode hmem
  by_cases hh0 : h.val = 0 <;>
  · simp only [Event.accesses, flatRingTransfer, hh0, ↓reduceIte, List.map_cons, List.map_nil,
      List.cons_append, List.nil_append, Option.map_some, Option.getD_some, Bump.accesses,
      List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hmem
    rcases hmem with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · exact ⟨by simp [flatRedAddr]; trivial, Or.inr (by simp [isFlatSymm, flatRedAddr])⟩
    · exact ⟨by simp [flatRedAddr]; trivial, Or.inr (by simp [isFlatSymm, flatRedAddr])⟩
    · exact accessibleAt_own_rank (ring r) _ (by simp [flatInAddr, flatRedAddr, Agent.rankOf, ring, ringCta])
    · exact accessibleAt_own_rank (ring r) _ (by simp [flatInAddr, flatRedAddr, Agent.rankOf, ring, ringCta])
    · exact ⟨by simp [redFlagAddr]; trivial, Or.inr (by simp [isFlatSymm, redFlagAddr])⟩

private theorem flatRingTransfer_disjointSignal (r : Fin 4) (h : Fin 3) :
    ∀ p, (Bump.mk (.word (redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩))) .set 1 (.shmem .release)).counter = .word p →
      p ∉ (flatRingTransfer r h).dst := by
  intro p hp hmem
  cases hp
  simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with h1 | h2
  · exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ h1.symm
  · exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ h2.symm

private theorem run_append {P : Type} {l : Launch P} {c1 c2 c3 : Config P} {s1 s2 : Schedule}
    (r1 : Run l c1 s1 c2) (r2 : Run l c2 s2 c3) : Run l c1 (s1 ++ s2) c3 := by
  induction r1 with
  | nil _ => exact r2
  | cons hs _ ih => exact Run.cons hs (ih r2)

private theorem ringStageGuard_of_sameLocal {r : Fin 4} {st : RingStage} {s1 s2 : DistState}
    (hg : ringStageGuard r st (s1.view (ring r))) (hsl : DistState.SameLocal (ring r) s1 s2) :
    ringStageGuard r st (s2.view (ring r)) :=
  (ringStageGuard_memFree r st
    (by simpa using congrArg BlockState.regs hsl)
    (by simpa using congrArg BlockState.pids hsl)
    (by simpa using congrArg BlockState.numPids hsl)).mp hg

private theorem sameLocal_trans {a : Agent} {s1 s2 s3 : DistState}
    (h12 : DistState.SameLocal a s1 s2) (h23 : DistState.SameLocal a s2 s3) :
    DistState.SameLocal a s1 s3 := by
  simp only [DistState.SameLocal] at h12 h23 ⊢
  rw [← h23, ← h12]

private theorem step_segment_eq {l : Launch RPC} {s : Config RPC} {a : Agent} {pc : RPC}
    {seg : Segment} {mem : DistState} {reads writes : Set Addr} {cur : Option (Cursor RPC)}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = (l.program a).segment pc) (owner : seg.agent = a)
    (hreads : seg.reads s.mem = reads) (hwrites : seg.writes s.mem = writes)
    (hcur : ((l.program a).next pc s.mem).cursor = cur)
    (access : ∀ p, p ∈ reads ∪ writes → AccessibleAt l.symm a p ∧ ¬ InFlight s.trace p)
    (success : seg.run s.mem = some mem) :
    step l s (.agent a) { s with
      mem := mem
      history := s.history ++ [.segment a reads writes]
      pc := Function.update s.pc a cur } := by
  rw [← hreads, ← hwrites, ← hcur]
  exact step.segment atPC code owner (by rw [hreads, hwrites]; exact access) success

/-! ## Negative Control 1: Drop rank 0 stage 0 `waitIn` (`¬ DRF`) -/

/-- Plain load replacing rank `0` stage `0`'s GPU acquire wait on `inFlagAddr 0 (segOf 0 0)`. -/
def plainLoadInEmit : Emission :=
  ⟨ring r0, .access .load (inFlagAddr r0 s00) .plain, .noValue⟩

/-- `repairedRingLaunch` with ONLY rank `0` stage `0`'s `waitInEmit` weakened to `plainLoadInEmit`. -/
def dropWaitInLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch RPC :=
  { repairedRingLaunch w vals with
    program := fun a =>
      if a = ring r0 then
        { segment := (repairedRingProg r0).segment
          next := fun pc σ =>
            match pc with
            | .ring .s0WaitIn => .emitGroup plainLoadInEmit [] (fun _ => .ring .s0Put)
            | _ => (repairedRingProg r0).next pc σ }
      else (repairedRingLaunch w vals).program a }

/-- **Must-fail negative control 1:** weakening rank `0` stage `0`'s `waitInEmit` to a plain load
breaks `DRF` on every admissible initial state (`ClearedRingFlags init ∧ RepairedRingEnv init`)
via a 6-step race between `flatRingTransfer 0 0`'s delivery reading `flatInAddr 0 s00 false`
and `prod 0 s00 false`'s store writing it. -/
theorem dropWaitIn_not_drf {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ} {init : DistState}
    (_hcl : ClearedRingFlags init) (henv : RepairedRingEnv init) :
    ¬ DRF (dropWaitInLaunch w vals) init := by
  let l := dropWaitInLaunch w vals
  let c0 := l.initial init
  have hpcR0 : c0.pc (ring r0) = some (.ready (.ring .s0WaitIn)) := by
    simp [c0, Launch.initial, l, dropWaitInLaunch, K21RepairedRingLaunch.launch_start_ring]
  have hpcP0 : c0.pc (prod r0 s00 Bool.false) = some (.ready .prodStore) := by
    simp [c0, Launch.initial, l, dropWaitInLaunch, K21RepairedRingLaunch.launch_start_prod]
  have hgrd0 : ringStageGuard r0 .s0WaitIn (init.view (ring r0)) := henv r0
  -- Step 1: ring 0 runs s0WaitIn segment -> waiting plainLoadInEmit
  obtain ⟨m1, hrun1, hreads1, hwrites1, _, hgrd1, _⟩ :=
    repairedRingProg_nonK21_run r0 .s0WaitIn init ⟨by decide, by decide, by decide⟩ hgrd0
  have hnext1 : (l.program (ring r0)).next (.ring .s0WaitIn) c0.mem =
      .emitGroup plainLoadInEmit [] (fun _ => .ring .s0Put) := by
    simp [l, dropWaitInLaunch]
  set c1 : Config RPC := { c0 with
    mem := m1
    history := c0.history ++ [.segment (ring r0) ∅ ∅]
    pc := Function.update c0.pc (ring r0) (some (.waiting plainLoadInEmit [] (fun _ => .ring .s0Put))) }
  have hstep1 : step l c0 (.agent (ring r0)) c1 :=
    step_segment_eq hpcR0 (by simp [l, dropWaitInLaunch]) rfl hreads1 hwrites1
      (by rw [hnext1]; rfl) (by simp) hrun1
  -- Step 2: ring 0 fires plainLoadInEmit -> ready (.ring .s0Put)
  have hfg2 : FireGroup l (ring r0) c1.toMachine [plainLoadInEmit]
      ⟨m1, c1.history ++ [.issued (ring r0) plainLoadInEmit], []⟩ [some (m1.cell (inFlagAddr r0 s00))] := by
    refine FireGroup.cons ?_ ?_ ?_ (Fire.load (ring r0) (inFlagAddr r0 s00) .plain) (FireGroup.nil _)
    · intro k p m hm
      simp only [plainLoadInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩
      exact accessibleAt_own_rank (ring r0) (inFlagAddr r0 s00) (by simp [inFlagAddr, Agent.rankOf, ring, ringCta])
    · intro k p m _
      exact not_inFlight_of_no_init (by intro x hx; simp [c1, c0, Launch.initial] at hx; subst hx; simp [Occurrence.event?])
    · simp [PendingFence, plainLoadInEmit]
  set c2 : Config RPC := {
    mem := m1
    history := c1.history ++ [.issued (ring r0) plainLoadInEmit]
    pending := []
    pc := Function.update c1.pc (ring r0) (some (.ready (.ring .s0Put))) }
  have hstep2 : step l c1 (.agent (ring r0)) c2 :=
    step.fire (l := l) (s := c1) (a := ring r0) (h := plainLoadInEmit) (t := []) (k := fun _ => .ring .s0Put)
      (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact agent_within_self (ring r0)) hfg2
  -- Step 3: ring 0 runs s0Put segment -> waiting (flatPutEmit r0 0)
  obtain ⟨m3, hrun3, hreads3, hwrites3, _, _, _⟩ :=
    repairedRingProg_nonK21_run r0 .s0Put m1 ⟨by decide, by decide, by decide⟩ hgrd1
  have hnext3 : (l.program (ring r0)).next (.ring .s0Put) m1 =
      .emitGroup (flatPutEmit r0 ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn) := by
    simp only [l, dropWaitInLaunch, ↓reduceIte]
    simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r0 .s0Put m1 hgrd1
  set c3 : Config RPC := { c2 with
    mem := m3
    history := c2.history ++ [.segment (ring r0) ∅ ∅]
    pc := Function.update c2.pc (ring r0) (some (.waiting (flatPutEmit r0 ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn))) }
  have hstep3 : step l c2 (.agent (ring r0)) c3 :=
    step_segment_eq (by dsimp only [c2]; exact Function.update_self ..) (by simp [l, dropWaitInLaunch]) rfl hreads3 hwrites3
      (by dsimp only [c2]; rw [hnext3]; rfl) (by simp) hrun3
  -- Step 4: ring 0 fires flatPutEmit r0 0 -> pending has flatRingTransfer r0 0
  let o0 : Outstanding := ⟨ring r0, flatRingTransfer r0 ⟨0, by decide⟩, c3.history.length, none⟩
  have hfg4 : FireGroup l (ring r0) c3.toMachine [flatPutEmit r0 ⟨0, by decide⟩]
      ⟨m3, c3.history ++ [.issued (ring r0) (flatPutEmit r0 ⟨0, by decide⟩)], [o0]⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_
      (Fire.initiate (ring r0) (flatRingTransfer r0 ⟨0, by decide⟩) (by rfl)) (FireGroup.nil _)
    · intro k p m hm; simp [flatPutEmit, Event.accesses, flatRingTransfer] at hm
    · intro k p m hm; simp [flatPutEmit, Event.accesses, flatRingTransfer] at hm
    · simp [PendingFence, flatPutEmit]
  set c4 : Config RPC := {
    mem := m3
    history := c3.history ++ [.issued (ring r0) (flatPutEmit r0 ⟨0, by decide⟩)]
    pending := [o0]
    pc := Function.update c3.pc (ring r0) (some (.ready (.ring .s1WaitIn))) }
  have hstep4 : step l c3 (.agent (ring r0)) c4 :=
    step.fire (l := l) (s := c3) (a := ring r0) (h := flatPutEmit r0 ⟨0, by decide⟩) (t := [])
      (k := fun _ => .ring .s1WaitIn) (by simp [c3])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self (ring r0)) hfg4
  -- Step 5: deliver flatRingTransfer r0 0
  let b0 : Bump := ⟨.word (redFlagAddr (toRank r0) s00), .set, 1, .shmem .release⟩
  have ⟨c5, hstep5, hpc5, hhist5⟩ : ∃ c5, step l c4 (.delivery o0.start) c5 ∧
      c5.pc = c4.pc ∧
      c5.history = c4.history ++ [.delivered (ring r0) (flatRingTransfer r0 ⟨0, by decide⟩) o0.start] :=
    ⟨_, step.deliver (l := l) (s := c4) (pre := []) (post := []) (o := o0) (b := b0) (old := 0)
      (by rfl) (by rfl) (by intro h; cases h)
      (by intro prior hp; simp at hp)
      (flatRingTransfer_disjointSignal r0 ⟨0, by decide⟩)
      (flatRingTransfer_accessible r0 ⟨0, by decide⟩)
      (by intro _ _ _ _ other ho; simp at ho), rfl, rfl⟩
  -- Step 6: prod r0 s00 false runs prodStore writing flatInAddr r0 s00 false
  obtain ⟨m6, hrun6, hreads6, hwrites6, _, _, _⟩ :=
    flatProdStoreSeg_run r0 s00 Bool.false (vals r0 s00 Bool.false) c5.mem
  have hpc5P0 : c5.pc (prod r0 s00 Bool.false) = some (.ready .prodStore) := by
    have hne : prod r0 s00 Bool.false ≠ ring r0 := (ring_ne_prod r0 r0 s00 Bool.false).symm
    rw [hpc5]; dsimp only [c4, c3, c2, c1]
    rw [Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne, Function.update_of_ne hne]
    exact hpcP0
  have hnoInFlight5 : ¬ InFlight c5.trace (flatInAddr r0 s00 Bool.false) := by
    refine not_inFlight_of_no_init ?_
    intro x hx a t hev hpDst
    rw [hhist5] at hx
    simp only [c4, c3, c2, c1, c0, Launch.initial, List.cons_append, List.nil_append,
      List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, plainLoadInEmit] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, flatPutEmit] at hev
      rcases hev with ⟨_, rfl⟩
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
      rcases hpDst with h | h <;> exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h
    · simp [Occurrence.event?] at hev
  set c6 : Config RPC := { c5 with
    mem := m6
    history := c5.history ++ [.segment (prod r0 s00 Bool.false) ∅ {flatInAddr r0 s00 Bool.false}]
    pc := Function.update c5.pc (prod r0 s00 Bool.false)
      (((l.program (prod r0 s00 Bool.false)).next .prodStore c5.mem).cursor) }
  have hstep6' : step l c5 (.agent (prod r0 s00 Bool.false)) c6 :=
    step_segment_eq hpc5P0
      (by have hne : prod r0 s00 Bool.false ≠ ring r0 := (ring_ne_prod r0 r0 s00 Bool.false).symm
          simp only [l, dropWaitInLaunch, hne, ↓reduceIte, K21RepairedRingLaunch.launch_prog_prod, flatProdProg])
      rfl hreads6 hwrites6 rfl
      (by
        intro p hp
        simp only [Set.empty_union, Set.mem_singleton_iff] at hp; subst hp
        exact ⟨accessibleAt_own_rank (prod r0 s00 Bool.false) (flatInAddr r0 s00 Bool.false)
          (by simp [flatInAddr, Agent.rankOf, prod, prodCta]), hnoInFlight5⟩)
      hrun6
  have hrun : Run l c0 [.agent (ring r0), .agent (ring r0), .agent (ring r0), .agent (ring r0),
      .delivery o0.start, .agent (prod r0 s00 Bool.false)] c6 :=
    Run.cons hstep1 (Run.cons hstep2 (Run.cons hstep3 (Run.cons hstep4
      (Run.cons hstep5 (Run.cons hstep6' (Run.nil c6))))))
  intro hdrf
  apply hdrf _ _ hrun
  let p := flatInAddr r0 s00 Bool.false
  have hh6 : c6.history =
      [.segment (ring r0) ∅ ∅,
       .issued (ring r0) plainLoadInEmit,
       .segment (ring r0) ∅ ∅,
       .issued (ring r0) (flatPutEmit r0 ⟨0, by decide⟩),
       .delivered (ring r0) (flatRingTransfer r0 ⟨0, by decide⟩) 3,
       .segment (prod r0 s00 Bool.false) ∅ {p}] := by
    simp [c6, hhist5, c4, c3, c2, c1, c0, Launch.initial, o0, p]
  refine ⟨4, 5,
    .delivered (ring r0) (flatRingTransfer r0 ⟨0, by decide⟩) 3,
    .segment (prod r0 s00 Bool.false) ∅ {p},
    p, .load, .store, .plain, .plain,
    by decide,
    by rw [hh6]; rfl,
    by rw [hh6]; rfl,
    ?_, ?_, Or.inr rfl, ?_, ?_⟩
  · change (.load, p, .plain) ∈ (Event.complete (flatRingTransfer r0 ⟨0, by decide⟩)).accesses
    simp [Event.accesses, flatRingTransfer, p, s00]
  · change p ∈ ({p} : Set Addr); exact Set.mem_singleton p
  · simp [Mode.AtomicFor]
  · intro hhb
    have hlast : ∃ k, k < 5 ∧ DirectHB l c6.history p k 5 := by
      cases hhb with
      | single d => exact ⟨4, by decide, d⟩
      | tail _ d => exact ⟨_, d.choose_spec.choose_spec.2.2.1, d⟩
    obtain ⟨k, hkLt, x, y, hkx, h5y, _, hdir⟩ := hlast
    rw [hh6] at h5y
    have hyEq : y = .segment (prod r0 s00 Bool.false) ∅ {p} := Option.some.inj h5y.symm
    subst hyEq
    rcases hdir with ⟨a, hxa, hya⟩ | hround | ⟨_, _, _, hyDel⟩ | ⟨_, _, _, _, _, hyEv, _⟩ |
        hcnt | hbar | hquiet
    · simp only [Occurrence.program?, Option.some.injEq] at hya
      subst hya
      rw [hh6] at hkx
      interval_cases k <;> simp at hkx <;> subst hkx <;> simp [Occurrence.program?] at hxa
      · exact ring_ne_prod r0 r0 s00 Bool.false hxa
      · exact ring_ne_prod r0 r0 s00 Bool.false hxa
      · exact ring_ne_prod r0 r0 s00 Bool.false hxa
      · exact ring_ne_prod r0 r0 s00 Bool.false hxa
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
      rw [hh6] at hdst; simp [Occurrence.event?] at hdst
    · cases hyDel
    · simp [Occurrence.event?] at hyEv
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hcnt
      rw [hh6] at hdst; simp [Occurrence.event?] at hdst
    · obtain ⟨_, _, _, _, _, _, _, _, _, hround⟩ := hbar
      obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
      rw [hh6] at hdst; simp [Occurrence.event?] at hdst
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hquiet
      rw [hh6] at hdst; simp [Occurrence.event?] at hdst

/-! ## Negative Control 2: Drop rank 1 stage 1 `waitRed` (`¬ DRF`) -/

/-- Plain load replacing rank `1` stage `1`'s NVSHMEM acquire wait on `redFlagAddr 1 (segOf 1 1)`. -/
def plainLoadRedEmit : Emission :=
  ⟨ring r1, .access .load (redFlagAddr r1 s11) .plain, .noValue⟩

/-- `repairedRingLaunch` with ONLY rank `1` stage `1`'s `waitRedEmit` weakened to `plainLoadRedEmit`. -/
def dropWaitRedLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch RPC :=
  { repairedRingLaunch w vals with
    program := fun a =>
      if a = ring r1 then
        { segment := (repairedRingProg r1).segment
          next := fun pc σ =>
            match pc with
            | .ring .s1WaitRed => .emitGroup plainLoadRedEmit [] (fun _ => .ring .s1K21SyncBump)
            | _ => (repairedRingProg r1).next pc σ }
      else (repairedRingLaunch w vals).program a }

/-- Runs the producer pair `(r, s)` (store + RMW on `false`, then store + RMW + set on `true`)
from `cntAddr r s = 0`, setting `inFlagAddr r s = 1` without touching other addresses, pending
transfers, or other actors' local states. -/
private theorem run_prod_pair {l : Launch RPC} {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}
    (hcells : l.cells = w) (hsymm : l.symm = isFlatSymm)
    {r s : Fin 4}
    (hprog : ∀ q : Bool, l.program (prod r s q) = flatProdProg vals r s q)
    {c : Config RPC}
    (hpcF : c.pc (prod r s Bool.false) = some (.ready .prodStore))
    (hpcT : c.pc (prod r s Bool.true) = some (.ready .prodStore))
    (hcnt0 : c.mem.cell (cntAddr r s) = .of .nat 0)
    (hnoInFlight : ∀ p, (p = flatInAddr r s Bool.false ∨ p = flatInAddr r s Bool.true ∨
      p = cntAddr r s ∨ p = inFlagAddr r s) → ¬ InFlight c.trace p) :
    ∃ sched c' ext,
      Run l c sched c' ∧
      c'.history = c.history ++ ext ∧
      c'.pending = c.pending ∧
      c'.mem.cell (inFlagAddr r s) = .of .nat 1 ∧
      (∀ p, p ≠ flatInAddr r s Bool.false → p ≠ flatInAddr r s Bool.true →
        p ≠ cntAddr r s → p ≠ inFlagAddr r s → c'.mem.cell p = c.mem.cell p) ∧
      (∀ a, a ≠ prod r s Bool.false → a ≠ prod r s Bool.true →
        DistState.SameLocal a c.mem c'.mem ∧ c'.pc a = c.pc a) ∧
      (∀ x ∈ ext, x.owner.rankOf = r.val ∧
        (∀ a t sIdx, x ≠ .delivered a t sIdx) ∧
        (∀ a, x.program? = some a → a.rankOf = r.val) ∧
        (∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        (∀ e, x.event? = some e → ∀ ctr m, e.2.releaseOf? = some (ctr, m) →
          ∃ q, ctr = .word q ∧ q.space = .global r.val) ∧
        (∀ e, x.event? = some e → ∀ b, e.2.bump? = some b →
          ∃ q, b.counter = .word q ∧ q.space = .global r.val) ∧
        (∀ e, x.event? = some e → ∀ ctr m, e.2.acquireOf? = some (ctr, m) →
          ∃ q, ctr = .word q ∧ q.space = .global r.val) ∧
        (∀ e, x.event? = some e → ∀ ctr cmp n m, e.2 = .wait ctr cmp n m → False)) := by
  have hneFT : prod r s Bool.false ≠ prod r s Bool.true := by
    intro h
    have := congrArg (fun a => match a with | .cta c => c.pid | _ => []) h
    simp [prod, prodCta, colOff] at this
  have hneInF_cnt : flatInAddr r s Bool.false ≠ cntAddr r s := flatInAddr_ne_cntAddr r s r s Bool.false
  have hneInT_cnt : flatInAddr r s Bool.true ≠ cntAddr r s := flatInAddr_ne_cntAddr r s r s Bool.true
  -- Step 1: prod r s false stores flatInAddr r s false
  obtain ⟨m1, hrun1, hreads1, hwrites1, _, hframe1, hloc1⟩ :=
    flatProdStoreSeg_run r s Bool.false (vals r s Bool.false) c.mem
  set c1 : Config RPC := { c with
    mem := m1
    history := c.history ++ [.segment (prod r s Bool.false) ∅ {flatInAddr r s Bool.false}]
    pc := Function.update c.pc (prod r s Bool.false)
      (some (.waiting (prodRmwEmit r s Bool.false) [] flatProdAfterRmw)) }
  have hs1' : step l c (.agent (prod r s Bool.false)) c1 := by
    have hs1 := step.segment (l := l) (s := c) (a := prod r s Bool.false) (pc := .prodStore)
      (seg := flatProdStoreSeg r s Bool.false (vals r s Bool.false)) (mem := m1)
      hpcF (by rw [hprog]; rfl) rfl
      (by
        intro p hp; rw [hreads1, hwrites1] at hp
        simp only [Set.empty_union, Set.mem_singleton_iff] at hp; subst hp
        rw [hsymm]
        exact ⟨accessibleAt_own_rank _ _ (by simp [flatInAddr, Agent.rankOf, prod, prodCta]),
          hnoInFlight _ (Or.inl rfl)⟩)
      hrun1
    simpa [c1, hreads1, hwrites1, hprog, flatProdProg, Next.cursor] using hs1
  have htr1 : c1.trace = c.trace := by
    simp [Machine.trace, c1, List.filterMap_append, Occurrence.event?]
  have hcnt1 : m1.cell (cntAddr r s) = .of .nat 0 := by rw [hframe1 _ hneInF_cnt.symm, hcnt0]
  -- Step 2: prod r s false fires prodRmwEmit (old = 0 -> cnt := 1, next = .prodStop)
  have hfg2 : FireGroup l (prod r s Bool.false) c1.toMachine [prodRmwEmit r s Bool.false]
      ⟨w.put m1 (cntAddr r s) (.of .nat 1), c1.history ++ [.issued (prod r s Bool.false) (prodRmwEmit r s Bool.false)], c.pending⟩
      [some (.of .nat 0)] := by
    have hfire := Fire.update (l := l) (s := c1.toMachine) (a := prod r s Bool.false)
      (p := cntAddr r s) (m := .atomic .gpu .acqRel) (f := addOne)
    have hfire' : Fire l c1.toMachine (prodRmwEmit r s Bool.false)
        (w.put m1 (cntAddr r s) (.of .nat 1)) c.pending (some (.of .nat 0)) := by
      simpa [hcells, c1, hcnt1, addOne] using hfire
    refine FireGroup.cons ?_ ?_ ?_ hfire' (FireGroup.nil _)
    · intro k p m hm
      simp only [prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [hsymm]
      exact accessibleAt_own_rank _ _ (by simp [cntAddr, Agent.rankOf]; rfl)
    · intro k p m hm
      simp only [prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [htr1]
      exact hnoInFlight _ (Or.inr (Or.inr (Or.inl rfl)))
    · simp [PendingFence, prodRmwEmit]
  set m2 := w.put m1 (cntAddr r s) (.of .nat 1)
  set c2 : Config RPC := {
    mem := m2
    history := c1.history ++ [.issued (prod r s Bool.false) (prodRmwEmit r s Bool.false)]
    pending := c.pending
    pc := Function.update c1.pc (prod r s Bool.false) (some (.ready .prodStop)) }
  have hs2' : step l c1 (.agent (prod r s Bool.false)) c2 := by
    have hs2 := step.fire (l := l) (s := c1) (a := prod r s Bool.false) (h := prodRmwEmit r s Bool.false)
      (t := []) (k := flatProdAfterRmw) (by simp [c1])
      (by intro x hx; simp at hx; subst hx; simp [prodRmwEmit]; exact agent_within_self _) hfg2
    simpa [c2, m2, flatProdAfterRmw] using hs2
  have htr2_inFlight : ∀ p, ¬ InFlight c.trace p → ¬ InFlight c2.trace p := by
    intro p hni ⟨t, hpos, hpDst⟩
    apply hni ⟨t, ?_, hpDst⟩
    have htr2 : c2.trace = c.trace ++ [(prod r s Bool.false, (prodRmwEmit r s Bool.false).event)] := by
      simp [Machine.trace, c2, c1, List.filterMap_append, Occurrence.event?, prodRmwEmit]
    rw [htr2] at hpos
    unfold Transfer.pending at hpos ⊢
    have hcnt0 : [(prod r s Bool.false, (prodRmwEmit r s Bool.false).event)].countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      simp [prodRmwEmit]
    have hcnt1 : [(prod r s Bool.false, (prodRmwEmit r s Bool.false).event)].countP (fun x => decide (x.2 = .complete t)) = 0 := by
      simp [prodRmwEmit]
    simp only [List.countP_append, hcnt0, hcnt1, Nat.add_zero] at hpos ⊢
    exact hpos
  -- Step 3: prod r s true stores flatInAddr r s true
  obtain ⟨m3, hrun3, hreads3, hwrites3, _, hframe3, hloc3⟩ :=
    flatProdStoreSeg_run r s Bool.true (vals r s Bool.true) m2
  have hpc2T : c2.pc (prod r s Bool.true) = some (.ready .prodStore) := by
    simp [c2, c1, Function.update, hneFT.symm, hpcT]
  set c3 : Config RPC := { c2 with
    mem := m3
    history := c2.history ++ [.segment (prod r s Bool.true) ∅ {flatInAddr r s Bool.true}]
    pc := Function.update c2.pc (prod r s Bool.true)
      (some (.waiting (prodRmwEmit r s Bool.true) [] flatProdAfterRmw)) }
  have hs3' : step l c2 (.agent (prod r s Bool.true)) c3 := by
    have hs3 := step.segment (l := l) (s := c2) (a := prod r s Bool.true) (pc := .prodStore)
      (seg := flatProdStoreSeg r s Bool.true (vals r s Bool.true)) (mem := m3)
      hpc2T (by rw [hprog]; rfl) rfl
      (by
        intro p hp; dsimp only [c2] at hp; rw [hreads3, hwrites3] at hp
        simp only [Set.empty_union, Set.mem_singleton_iff] at hp; subst hp
        rw [hsymm]
        exact ⟨accessibleAt_own_rank _ _ (by simp [flatInAddr, Agent.rankOf, prod, prodCta]),
          htr2_inFlight _ (hnoInFlight _ (Or.inr (Or.inl rfl)))⟩)
      hrun3
    have hmem2 : c2.mem = m2 := rfl
    simpa [c3, hmem2, hreads3, hwrites3, hprog, flatProdProg, Next.cursor] using hs3
  have hcnt3 : m3.cell (cntAddr r s) = .of .nat 1 := by
    rw [hframe3 _ hneInT_cnt.symm]; exact w.read_same m1 (cntAddr r s) (.of .nat 1)
  have htr3 : c3.trace = c2.trace := by
    simp [Machine.trace, c3, List.filterMap_append, Occurrence.event?]
  -- Step 4: prod r s true fires prodRmwEmit (old = 1 -> cnt := 2, next = .prodSet)
  have hfg4 : FireGroup l (prod r s Bool.true) c3.toMachine [prodRmwEmit r s Bool.true]
      ⟨w.put m3 (cntAddr r s) (.of .nat 2), c3.history ++ [.issued (prod r s Bool.true) (prodRmwEmit r s Bool.true)], c.pending⟩
      [some (.of .nat 1)] := by
    have hfire := Fire.update (l := l) (s := c3.toMachine) (a := prod r s Bool.true)
      (p := cntAddr r s) (m := .atomic .gpu .acqRel) (f := addOne)
    have hfire' : Fire l c3.toMachine (prodRmwEmit r s Bool.true)
        (w.put m3 (cntAddr r s) (.of .nat 2)) c.pending (some (.of .nat 1)) := by
      simpa [hcells, c3, hcnt3, addOne] using hfire
    refine FireGroup.cons ?_ ?_ ?_ hfire' (FireGroup.nil _)
    · intro k p m hm
      simp only [prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [hsymm]
      exact accessibleAt_own_rank _ _ (by simp [cntAddr, Agent.rankOf]; rfl)
    · intro k p m hm
      simp only [prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [htr3]
      exact htr2_inFlight _ (hnoInFlight _ (Or.inr (Or.inr (Or.inl rfl))))
    · simp [PendingFence, prodRmwEmit]
  set m4 := w.put m3 (cntAddr r s) (.of .nat 2)
  set c4 : Config RPC := {
    mem := m4
    history := c3.history ++ [.issued (prod r s Bool.true) (prodRmwEmit r s Bool.true)]
    pending := c.pending
    pc := Function.update c3.pc (prod r s Bool.true) (some (.ready .prodSet)) }
  have hs4' : step l c3 (.agent (prod r s Bool.true)) c4 := by
    have hs4 := step.fire (l := l) (s := c3) (a := prod r s Bool.true) (h := prodRmwEmit r s Bool.true)
      (t := []) (k := flatProdAfterRmw) (by simp [c3])
      (by intro x hx; simp at hx; subst hx; simp [prodRmwEmit]; exact agent_within_self _) hfg4
    simpa [c4, m4, flatProdAfterRmw] using hs4
  have htr4_inFlight : ∀ p, ¬ InFlight c.trace p → ¬ InFlight c4.trace p := by
    intro p hni ⟨t, hpos, hpDst⟩
    apply htr2_inFlight p hni ⟨t, ?_, hpDst⟩
    have htr4 : c4.trace = c2.trace ++ [(prod r s Bool.true, (prodRmwEmit r s Bool.true).event)] := by
      simp [Machine.trace, c4, c3, List.filterMap_append, Occurrence.event?, prodRmwEmit]
    rw [htr4] at hpos
    unfold Transfer.pending at hpos ⊢
    have hcnt0 : [(prod r s Bool.true, (prodRmwEmit r s Bool.true).event)].countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      simp [prodRmwEmit]
    have hcnt1 : [(prod r s Bool.true, (prodRmwEmit r s Bool.true).event)].countP (fun x => decide (x.2 = .complete t)) = 0 := by
      simp [prodRmwEmit]
    simp only [List.countP_append, hcnt0, hcnt1, Nat.add_zero] at hpos ⊢
    exact hpos
  -- Step 5: prod r s true runs idle segment at .prodSet -> waiting prodSetEmit
  set c5 : Config RPC := { c4 with
    history := c4.history ++ [.segment (prod r s Bool.true) ∅ ∅]
    pc := Function.update c4.pc (prod r s Bool.true)
      (some (.waiting (prodSetEmit r s Bool.true) [] (fun _ => .prodStop))) }
  have hs5' : step l c4 (.agent (prod r s Bool.true)) c5 :=
    step_segment_eq (by dsimp only [c4]; exact Function.update_self ..) (by rw [hprog]) rfl rfl rfl
      (by rw [hprog]; rfl) (by simp) rfl
  have htr5 : c5.trace = c4.trace := by
    simp [Machine.trace, c5, List.filterMap_append, Occurrence.event?]
  -- Step 6: prod r s true fires prodSetEmit -> inFlagAddr r s := 1
  have hfg6 : FireGroup l (prod r s Bool.true) c5.toMachine [prodSetEmit r s Bool.true]
      ⟨w.put m4 (inFlagAddr r s) (.of .nat 1), c5.history ++ [.issued (prod r s Bool.true) (prodSetEmit r s Bool.true)], c.pending⟩
      [none] := by
    have hfire := Fire.bump (l := l) (s := c5.toMachine) (a := prod r s Bool.true)
      (b := ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩) (old := 0)
      (by intro h; cases h)
    refine FireGroup.cons ?_ ?_ ?_ (by rw [hcells] at hfire; exact hfire) (FireGroup.nil _)
    · intro k p m hm
      simp only [prodSetEmit, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [hsymm]
      exact accessibleAt_own_rank _ _ (by simp [inFlagAddr, Agent.rankOf]; rfl)
    · intro k p m hm
      simp only [prodSetEmit, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [htr5]
      exact htr4_inFlight _ (hnoInFlight _ (Or.inr (Or.inr (Or.inr rfl))))
    · simp [PendingFence, prodSetEmit]
  set m6 := w.put m4 (inFlagAddr r s) (.of .nat 1)
  set c6 : Config RPC := {
    mem := m6
    history := c5.history ++ [.issued (prod r s Bool.true) (prodSetEmit r s Bool.true)]
    pending := c.pending
    pc := Function.update c5.pc (prod r s Bool.true) (some (.ready .prodStop)) }
  have hs6' : step l c5 (.agent (prod r s Bool.true)) c6 := by
    have hs6 := step.fire (l := l) (s := c5) (a := prod r s Bool.true) (h := prodSetEmit r s Bool.true)
      (t := []) (k := fun _ => .prodStop) (by simp [c5])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfg6
    simpa [c6, m6] using hs6
  let ext : List Occurrence :=
    [.segment (prod r s Bool.false) ∅ {flatInAddr r s Bool.false},
     .issued (prod r s Bool.false) (prodRmwEmit r s Bool.false),
     .segment (prod r s Bool.true) ∅ {flatInAddr r s Bool.true},
     .issued (prod r s Bool.true) (prodRmwEmit r s Bool.true),
     .segment (prod r s Bool.true) ∅ ∅,
     .issued (prod r s Bool.true) (prodSetEmit r s Bool.true)]
  refine ⟨[.agent (prod r s Bool.false), .agent (prod r s Bool.false),
           .agent (prod r s Bool.true), .agent (prod r s Bool.true),
           .agent (prod r s Bool.true), .agent (prod r s Bool.true)],
    c6, ext,
    Run.cons hs1' (Run.cons hs2' (Run.cons hs3' (Run.cons hs4' (Run.cons hs5' (Run.cons hs6' (Run.nil c6)))))),
    by simp [c6, c5, c4, c3, c2, c1, ext, List.append_assoc],
    rfl,
    w.read_same m4 (inFlagAddr r s) (.of .nat 1),
    ?_, ?_, ?_⟩
  · intro p hp1 hp2 hp3 hp4
    rw [w.read_other _ _ _ _ hp4, w.read_other _ _ _ _ hp3, hframe3 _ hp2,
      w.read_other _ _ _ _ hp3, hframe1 _ hp1]
  · intro a hne1 hne2
    refine ⟨?_, by simp [c6, c5, c4, c3, c2, c1, Function.update, hne1, hne2]⟩
    exact sameLocal_trans (hloc1 a hne1)
      (sameLocal_trans (w.local_frame m1 (cntAddr r s) (.of .nat 1) a)
        (sameLocal_trans (hloc3 a hne2)
          (sameLocal_trans (w.local_frame m3 (cntAddr r s) (.of .nat 2) a)
            (w.local_frame m4 (inFlagAddr r s) (.of .nat 1) a))))
  · intro x hx
    simp only [ext, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨by simp [Occurrence.owner, Agent.rankOf, prod, prodCta], (by intro _ _ _ h; cases h),
        (by intro a ha; simp [Occurrence.program?] at ha; subst ha; simp [Agent.rankOf, prod, prodCta]),
        (by intro _ _ h; simp [Occurrence.event?] at h),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he)⟩
    · exact ⟨by simp [Occurrence.owner, prodRmwEmit, Agent.rankOf, prod, prodCta], (by intro _ _ _ h; cases h),
        (by intro a ha; simp [Occurrence.program?] at ha; subst ha; simp [Agent.rankOf, prod, prodCta]),
        (by intro _ _ h; simp [Occurrence.event?, prodRmwEmit] at h),
        (by intro e he ctr m hr; simp [Occurrence.event?, prodRmwEmit] at he; subst he; simp [Event.releaseOf?] at hr; exact ⟨cntAddr r s, hr.2.1.symm, rfl⟩),
        (by intro e he b hb; simp [Occurrence.event?, prodRmwEmit] at he; subst he; simp [Event.bump?] at hb),
        (by intro e he ctr m ha; simp [Occurrence.event?, prodRmwEmit] at he; subst he; simp [Event.acquireOf?] at ha; exact ⟨cntAddr r s, ha.2.1.symm, rfl⟩),
        (by intro e he _ _ _ _ hw; simp [Occurrence.event?, prodRmwEmit] at he; subst he; cases hw)⟩
    · exact ⟨by simp [Occurrence.owner, Agent.rankOf, prod, prodCta], (by intro _ _ _ h; cases h),
        (by intro a ha; simp [Occurrence.program?] at ha; subst ha; simp [Agent.rankOf, prod, prodCta]),
        (by intro _ _ h; simp [Occurrence.event?] at h),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he)⟩
    · exact ⟨by simp [Occurrence.owner, prodRmwEmit, Agent.rankOf, prod, prodCta], (by intro _ _ _ h; cases h),
        (by intro a ha; simp [Occurrence.program?] at ha; subst ha; simp [Agent.rankOf, prod, prodCta]),
        (by intro _ _ h; simp [Occurrence.event?, prodRmwEmit] at h),
        (by intro e he ctr m hr; simp [Occurrence.event?, prodRmwEmit] at he; subst he; simp [Event.releaseOf?] at hr; exact ⟨cntAddr r s, hr.2.1.symm, rfl⟩),
        (by intro e he b hb; simp [Occurrence.event?, prodRmwEmit] at he; subst he; simp [Event.bump?] at hb),
        (by intro e he ctr m ha; simp [Occurrence.event?, prodRmwEmit] at he; subst he; simp [Event.acquireOf?] at ha; exact ⟨cntAddr r s, ha.2.1.symm, rfl⟩),
        (by intro e he _ _ _ _ hw; simp [Occurrence.event?, prodRmwEmit] at he; subst he; cases hw)⟩
    · exact ⟨by simp [Occurrence.owner, Agent.rankOf, prod, prodCta], (by intro _ _ _ h; cases h),
        (by intro a ha; simp [Occurrence.program?] at ha; subst ha; simp [Agent.rankOf, prod, prodCta]),
        (by intro _ _ h; simp [Occurrence.event?] at h),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he),
        (by intro e he; simp [Occurrence.event?] at he)⟩
    · exact ⟨by simp [Occurrence.owner, prodSetEmit, Agent.rankOf, prod, prodCta], (by intro _ _ _ h; cases h),
        (by intro a ha; simp [Occurrence.program?] at ha; subst ha; simp [Agent.rankOf, prod, prodCta]),
        (by intro _ _ h; simp [Occurrence.event?, prodSetEmit] at h),
        (by intro e he ctr m hr; simp [Occurrence.event?, prodSetEmit] at he; subst he; simp [Event.releaseOf?] at hr; exact ⟨inFlagAddr r s, hr.1.symm, rfl⟩),
        (by intro e he b hb; simp [Occurrence.event?, prodSetEmit] at he; subst he; simp [Event.bump?] at hb; subst hb; exact ⟨inFlagAddr r s, rfl, rfl⟩),
        (by intro e he ctr m ha; simp [Occurrence.event?, prodSetEmit] at he; subst he; simp [Event.acquireOf?] at ha),
        (by intro e he _ _ _ _ hw; simp [Occurrence.event?, prodSetEmit] at he; subst he; cases hw)⟩

/-- No `HB` edge can cross from a prefix of rank-1 non-delivery occurrences (`≤ cut`) to a
suffix of rank-2 occurrences (`> cut`) whose acquires/waits only touch rank-2 word counters
and whose deliveries were initiated after `cut`. -/
private theorem no_hb_rank1_to_rank2 {l : Launch RPC} {h : History} {p : Addr} {cut : Nat}
    (hpre : ∀ k x, k ≤ cut → h[k]? = some x →
      (∀ a t s, x ≠ .delivered a t s) ∧
      (∀ a, x.program? = some a → a.rankOf = 1) ∧
      (∀ e, x.event? = some e → ∀ ctr m, e.2.releaseOf? = some (ctr, m) →
        ∃ q, ctr = .word q ∧ q.space = .global 1) ∧
      (∀ e, x.event? = some e → ∀ b, e.2.bump? = some b →
        ∃ q, b.counter = .word q ∧ q.space = .global 1))
    (hsuf : ∀ k x, cut < k → h[k]? = some x →
      (∀ a, x.program? = some a → a.rankOf = 2) ∧
      (∀ a t s, x = .delivered a t s → cut < s) ∧
      (∀ e, x.event? = some e → ∀ ctr m, e.2.acquireOf? = some (ctr, m) →
        ∃ q, ctr = .word q ∧ q.space = .global 2) ∧
      (∀ e, x.event? = some e → ∀ ctr cmp n m, e.2 = .wait ctr cmp n m →
        ∃ q, ctr = .word q ∧ q.space = .global 2))
    {i j : Nat} (hi : i ≤ cut) (hj : cut < j) :
    ¬ HB l h p i j := by
  intro hhb
  suffices hstay : ∀ b, HB l h p i b → b ≤ cut from Nat.not_lt.mpr (hstay j hhb) hj
  intro b hb
  have hstep : ∀ a b, a ≤ cut → DirectHB l h p a b → b ≤ cut := by
    intro a b ha d
    by_contra hgt
    have hgt' : cut < b := Nat.lt_of_not_ge hgt
    obtain ⟨x, y, hax, hby, _, hdir⟩ := d
    obtain ⟨hnoDel, hprog1, hrel1, hbump1⟩ := hpre a x ha hax
    obtain ⟨hprog2, hdel2, hacq2, hwait2⟩ := hsuf b y hgt' hby
    rcases hdir with ⟨ag, hxa, hya⟩ | hround | ⟨ag, t, _, hyDel⟩ | ⟨ag1, ag2, ctr, m, hxEv, hyEv, hrel, _, hsync⟩ |
        hcnt | hbar | hquiet
    · have h1 := hprog1 ag hxa; have h2 := hprog2 ag hya; rw [h1] at h2; cases h2
    · obtain ⟨ctr, _, _, _, _, _, _, hbarKind, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
      rw [hby] at hdst
      obtain ⟨q, hctr, _⟩ := hwait2 _ hdst ctr _ _ _ rfl
      subst hctr; exact hbarKind
    · have hlt := hdel2 ag t a hyDel; omega
    · obtain ⟨c', m1, m2, hrel', hacq, _⟩ := hsync
      obtain ⟨q2, hctr2, hsp2⟩ := hacq2 ag2 hyEv c' m2 hacq
      obtain ⟨q1, hctr1, hsp1⟩ := hrel1 ag1 hxEv c' m1 hrel'
      rw [hctr1] at hctr2; cases hctr2; rw [hsp1] at hsp2; cases hsp2
    · obtain ⟨ag1, ev, ag2, ctr, _, _, cmp, n, m, _, hsrc, hbmp, hdst, _⟩ := hcnt
      rw [hax] at hsrc; rw [hby] at hdst
      obtain ⟨q2, hctr2, hsp2⟩ := hwait2 (ag2, .wait ctr cmp n m) hdst ctr cmp n m rfl
      obtain ⟨q1, hctr1, hsp1⟩ := hbump1 (ag1, ev) hsrc _ hbmp
      dsimp only at hctr1; rw [hctr1] at hctr2; cases hctr2; rw [hsp1] at hsp2; cases hsp2
    · obtain ⟨ag, t, s, _, _, _, hxDel, _⟩ := hbar
      rw [hax] at hxDel; exact hnoDel ag t s (Option.some.inj hxDel)
    · obtain ⟨ag, t, s, _, _, _, _, _, hxDel, _⟩ := hquiet
      rw [hax] at hxDel; exact hnoDel ag t s (Option.some.inj hxDel)
  induction hb with
  | single d => exact hstep i _ hi d
  | tail _ d ih => exact hstep _ _ ih d

/-- **Must-fail negative control 2:** weakening rank `1` stage `1`'s `waitRedEmit`
(`.shmem .acquire` wait on `redFlagAddr 1 (segOf 1 1) = 1`) to a plain load breaks `DRF`
on every admissible initial state (`ClearedRingFlags init ∧ RepairedRingEnv init`) via a
cross-rank race on `flatRedAddr 1 (segOf 1 1) false` between rank `1`'s compiled stage-1
K21 reduction write and rank `2`'s (`fromRank 1`) NBI transfer delivery, with zero
cross-rank `HB`. -/
theorem dropWaitRed_not_drf {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ} {init : DistState}
    (hcl : ClearedRingFlags init) (henv : RepairedRingEnv init) :
    ¬ DRF (dropWaitRedLaunch w vals) init := by
  let l := dropWaitRedLaunch w vals
  let c0 := l.initial init
  have hcells : l.cells = w := rfl
  have hsymm : l.symm = isFlatSymm := rfl
  have hprodProg : ∀ r s q, l.program (prod r s q) = flatProdProg vals r s q := by
    intro r s q
    have hne : prod r s q ≠ ring r1 := (ring_ne_prod r1 r s q).symm
    simp only [l, dropWaitRedLaunch, hne, ↓reduceIte, K21RepairedRingLaunch.launch_prog_prod]
  -- 1. Run prod (r1, s10) pair -> inFlagAddr r1 s10 = 1
  obtain ⟨schP10, cP10, extP10, hrunP10, hhistP10, hpendP10, hflag10, hframeP10, hlocP10, hextP10⟩ :=
    run_prod_pair (c := c0) hcells hsymm (hprodProg r1 s10)
      (by simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_prod])
      (by simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_prod])
      (hcl.cntZero r1 s10)
      (by intro p _; exact not_inFlight_of_no_init (by intro x hx; cases hx))
  have hnoIF_P10 : ∀ p, ¬ InFlight cP10.trace p := by
    intro p; refine not_inFlight_of_no_init ?_
    intro x hx a t hev; rw [hhistP10] at hx; simp [c0, Launch.initial] at hx
    exact ((hextP10 x hx).2.2.2.1 a t hev).elim
  -- 2. Run prod (r1, s11) pair -> inFlagAddr r1 s11 = 1
  have hne_s10_s11 : s10 ≠ s11 := by decide
  have hneP10_P11 : ∀ q1 q2 : Bool, prod r1 s11 q1 ≠ prod r1 s10 q2 := by
    intro q1 q2 h
    have := congrArg (fun a => match a with | .cta c => c.pid | _ => []) h
    cases q1 <;> cases q2 <;> simp [prod, prodCta, colOff, s10, s11, segOf] at this
  have hcnt11 : cP10.mem.cell (cntAddr r1 s11) = .of .nat 0 := by
    rw [hframeP10 _ (flatInAddr_ne_cntAddr _ _ _ _ _).symm (flatInAddr_ne_cntAddr _ _ _ _ _).symm
      (by intro h; exact hne_s10_s11 (cntAddr_inj h).2.symm)
      (by intro h; exact (by decide : ("cnt" : RegionName) ≠ "in_flag") (congrArg Addr.region h))]
    exact hcl.cntZero r1 s11
  obtain ⟨schP11, cP11, extP11, hrunP11, hhistP11, hpendP11, hflag11, hframeP11, hlocP11, hextP11⟩ :=
    run_prod_pair (c := cP10) hcells hsymm (hprodProg r1 s11)
      (by rw [(hlocP10 _ (hneP10_P11 Bool.false Bool.false) (hneP10_P11 Bool.false Bool.true)).2]; simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_prod])
      (by rw [(hlocP10 _ (hneP10_P11 Bool.true Bool.false) (hneP10_P11 Bool.true Bool.true)).2]; simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_prod])
      hcnt11 (fun p _ => hnoIF_P10 p)
  have hnoIF_P11 : ∀ p, ¬ InFlight cP11.trace p := by
    intro p; refine not_inFlight_of_no_init ?_
    intro x hx a t hev; rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
    rcases hx with hx1 | hx2
    · exact ((hextP10 x hx1).2.2.2.1 a t hev).elim
    · exact ((hextP11 x hx2).2.2.2.1 a t hev).elim
  have hflag10_P11 : cP11.mem.cell (inFlagAddr r1 s10) = .of .nat 1 := by
    rw [hframeP11 _ (flatInAddr_ne_inFlagAddr _ _ _ _ _).symm (flatInAddr_ne_inFlagAddr _ _ _ _ _).symm
      (by intro h; exact (by decide : ("in_flag" : RegionName) ≠ "cnt") (congrArg Addr.region h))
      (by intro h; exact hne_s10_s11 (inFlagAddr_inj h).2)]
    exact hflag10
  have hpcR1_P11 : cP11.pc (ring r1) = some (.ready (.ring .s0WaitIn)) := by
    rw [(hlocP11 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).2,
      (hlocP10 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).2]
    simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_ring]
  have hgrdR1_0 : ringStageGuard r1 .s0WaitIn (cP11.mem.view (ring r1)) :=
    ringStageGuard_of_sameLocal (henv r1)
      (sameLocal_trans (hlocP10 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).1
        (hlocP11 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).1)
  -- 3. Advance ring r1: s0WaitIn (2) -> s0Put (2) -> s1WaitIn (2) -> s1WaitRed (2) -> s1K21SyncBump (1)
  -- 3a: s0WaitIn segment + waitInEmit r1 s10
  obtain ⟨mA1, hrunA1, hreadsA1, hwritesA1, hcellA1, hgrdA1, hlocA1⟩ :=
    repairedRingProg_nonK21_run r1 .s0WaitIn cP11.mem ⟨by decide, by decide, by decide⟩ hgrdR1_0
  have hnextA1 : (l.program (ring r1)).next (.ring .s0WaitIn) cP11.mem =
      .emitGroup (waitInEmit r1 s10) [] (fun _ => .ring .s0Put) := by
    simp only [l, dropWaitRedLaunch, ↓reduceIte]
    simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r1 .s0WaitIn cP11.mem hgrdR1_0
  set cA1 : Config RPC := { cP11 with
    mem := mA1
    history := cP11.history ++ [.segment (ring r1) ∅ ∅]
    pc := Function.update cP11.pc (ring r1) (some (.waiting (waitInEmit r1 s10) [] (fun _ => .ring .s0Put))) }
  have hsA1 : step l cP11 (.agent (ring r1)) cA1 :=
    step_segment_eq hpcR1_P11 (by simp [l, dropWaitRedLaunch]) rfl hreadsA1 hwritesA1
      (by rw [hnextA1]; rfl) (by simp) hrunA1
  have htrA1 : cA1.trace = cP11.trace := by simp [Machine.trace, cA1, List.filterMap_append, Occurrence.event?]
  have hfgA2 : FireGroup l (ring r1) cA1.toMachine [waitInEmit r1 s10]
      ⟨mA1, cA1.history ++ [.issued (ring r1) (waitInEmit r1 s10)], cP11.pending⟩ [some (.of .nat 1)] := by
    refine FireGroup.cons ?_ ?_ ?_
      (Fire.wait (s := cA1.toMachine) (ring r1) (.word (inFlagAddr r1 s10)) .eq 1 (.atomic .gpu .acquire) 1
        (by rw [Machine.count?]; dsimp only [cA1]; rw [hcellA1, hflag10_P11]; rfl) (by simp [Cmp.holds]))
      (FireGroup.nil _)
    · intro k p m hm
      simp only [waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩
      exact accessibleAt_own_rank _ _ (by simp [inFlagAddr, Agent.rankOf, waitInEmit]; rfl)
    · intro k p m _ ; rw [htrA1]; exact hnoIF_P11 p
    · simp [PendingFence, waitInEmit]
  set cA2 : Config RPC := {
    mem := mA1
    history := cA1.history ++ [.issued (ring r1) (waitInEmit r1 s10)]
    pending := cP11.pending
    pc := Function.update cA1.pc (ring r1) (some (.ready (.ring .s0Put))) }
  have hsA2 : step l cA1 (.agent (ring r1)) cA2 :=
    step.fire (l := l) (s := cA1) (a := ring r1) (h := waitInEmit r1 s10) (t := [])
      (k := fun _ => .ring .s0Put) (by simp [cA1])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfgA2
  have hnoIF_A2 : ∀ p, ¬ InFlight cA2.trace p := by
    intro p; refine not_inFlight_of_no_init ?_
    intro x hx a t hev
    simp only [cA2, cA1, List.mem_append, List.mem_singleton] at hx
    rcases hx with (hx | rfl) | rfl
    · rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
      rcases hx with hx1 | hx2
      · exact ((hextP10 x hx1).2.2.2.1 a t hev).elim
      · exact ((hextP11 x hx2).2.2.2.1 a t hev).elim
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, waitInEmit] at hev
  -- 3b: s0Put segment + flatPutEmit r1 0 (initiates flatRingTransfer r1 0 to toRank r1 = r0)
  obtain ⟨mA3, hrunA3, hreadsA3, hwritesA3, hcellA3, hgrdA3, hlocA3⟩ :=
    repairedRingProg_nonK21_run r1 .s0Put mA1 ⟨by decide, by decide, by decide⟩ hgrdA1
  have hnextA3 : (l.program (ring r1)).next (.ring .s0Put) mA1 =
      .emitGroup (flatPutEmit r1 ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn) := by
    simp only [l, dropWaitRedLaunch, ↓reduceIte]
    simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r1 .s0Put mA1 hgrdA1
  set cA3 : Config RPC := { cA2 with
    mem := mA3
    history := cA2.history ++ [.segment (ring r1) ∅ ∅]
    pc := Function.update cA2.pc (ring r1) (some (.waiting (flatPutEmit r1 ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn))) }
  have hsA3 : step l cA2 (.agent (ring r1)) cA3 :=
    step_segment_eq (by dsimp only [cA2]; exact Function.update_self ..) (by simp [l, dropWaitRedLaunch]) rfl hreadsA3 hwritesA3
      (by dsimp only [cA2]; rw [hnextA3]; rfl) (by simp) hrunA3
  let o1 : Outstanding := ⟨ring r1, flatRingTransfer r1 ⟨0, by decide⟩, cA3.history.length, none⟩
  have hfgA4 : FireGroup l (ring r1) cA3.toMachine [flatPutEmit r1 ⟨0, by decide⟩]
      ⟨mA3, cA3.history ++ [.issued (ring r1) (flatPutEmit r1 ⟨0, by decide⟩)], o1 :: cP11.pending⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_
      (Fire.initiate (ring r1) (flatRingTransfer r1 ⟨0, by decide⟩) (by rfl)) (FireGroup.nil _)
    · intro k p m hm; simp [flatPutEmit, Event.accesses, flatRingTransfer] at hm
    · intro k p m hm; simp [flatPutEmit, Event.accesses, flatRingTransfer] at hm
    · simp [PendingFence, flatPutEmit]
  set cA4 : Config RPC := {
    mem := mA3
    history := cA3.history ++ [.issued (ring r1) (flatPutEmit r1 ⟨0, by decide⟩)]
    pending := o1 :: cP11.pending
    pc := Function.update cA3.pc (ring r1) (some (.ready (.ring .s1WaitIn))) }
  have hsA4 : step l cA3 (.agent (ring r1)) cA4 :=
    step.fire (l := l) (s := cA3) (a := ring r1) (h := flatPutEmit r1 ⟨0, by decide⟩) (t := [])
      (k := fun _ => .ring .s1WaitIn) (by simp [cA3])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfgA4
  have hnoIF_A4 : ∀ p, p.space ≠ .global 0 → ¬ InFlight cA4.trace p := by
    intro p hsp; refine not_inFlight_of_no_init ?_
    intro x hx a t hev hpDst
    simp only [cA4, cA3, cA2, cA1, List.mem_append, List.mem_singleton] at hx
    rcases hx with (((hx | rfl) | rfl) | rfl) | rfl
    · rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
      rcases hx with hx1 | hx2
      · exact ((hextP10 x hx1).2.2.2.1 a t hev).elim
      · exact ((hextP11 x hx2).2.2.2.1 a t hev).elim
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, waitInEmit] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, flatPutEmit] at hev; rcases hev with ⟨_, rfl⟩
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
      rcases hpDst with rfl | rfl <;> exact hsp (by simp [flatRedAddr]; rfl)
  -- 3c: s1WaitIn segment + waitInEmit r1 s11
  obtain ⟨mA5, hrunA5, hreadsA5, hwritesA5, hcellA5, hgrdA5, hlocA5⟩ :=
    repairedRingProg_nonK21_run r1 .s1WaitIn mA3 ⟨by decide, by decide, by decide⟩ hgrdA3
  have hnextA5 : (l.program (ring r1)).next (.ring .s1WaitIn) mA3 =
      .emitGroup (waitInEmit r1 s11) [] (fun _ => .ring .s1WaitRed) := by
    simp only [l, dropWaitRedLaunch, ↓reduceIte]
    simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r1 .s1WaitIn mA3 hgrdA3
  set cA5 : Config RPC := { cA4 with
    mem := mA5
    history := cA4.history ++ [.segment (ring r1) ∅ ∅]
    pc := Function.update cA4.pc (ring r1) (some (.waiting (waitInEmit r1 s11) [] (fun _ => .ring .s1WaitRed))) }
  have hsA5 : step l cA4 (.agent (ring r1)) cA5 :=
    step_segment_eq (by dsimp only [cA4]; exact Function.update_self ..) (by simp [l, dropWaitRedLaunch]) rfl hreadsA5 hwritesA5
      (by dsimp only [cA4]; rw [hnextA5]; rfl) (by simp) hrunA5
  have htrA5 : cA5.trace = cA4.trace := by simp [Machine.trace, cA5, List.filterMap_append, Occurrence.event?]
  have hfgA6 : FireGroup l (ring r1) cA5.toMachine [waitInEmit r1 s11]
      ⟨mA5, cA5.history ++ [.issued (ring r1) (waitInEmit r1 s11)], cA4.pending⟩ [some (.of .nat 1)] := by
    refine FireGroup.cons ?_ ?_ ?_
      (Fire.wait (s := cA5.toMachine) (ring r1) (.word (inFlagAddr r1 s11)) .eq 1 (.atomic .gpu .acquire) 1
        (by rw [Machine.count?]; dsimp only [cA5]; rw [hcellA5, hcellA3, hcellA1, hflag11]; rfl) (by simp [Cmp.holds]))
      (FireGroup.nil _)
    · intro k p m hm
      simp only [waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩
      exact accessibleAt_own_rank _ _ (by simp [inFlagAddr, Agent.rankOf, waitInEmit]; rfl)
    · intro k p m hm
      simp only [waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [htrA5]
      exact hnoIF_A4 _ (by simp [inFlagAddr])
    · simp [PendingFence, waitInEmit]
  set cA6 : Config RPC := {
    mem := mA5
    history := cA5.history ++ [.issued (ring r1) (waitInEmit r1 s11)]
    pending := cA4.pending
    pc := Function.update cA5.pc (ring r1) (some (.ready (.ring .s1WaitRed))) }
  have hsA6 : step l cA5 (.agent (ring r1)) cA6 :=
    step.fire (l := l) (s := cA5) (a := ring r1) (h := waitInEmit r1 s11) (t := [])
      (k := fun _ => .ring .s1WaitRed) (by simp [cA5])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfgA6
  -- 3d: s1WaitRed segment + weakened plainLoadRedEmit!
  obtain ⟨mA7, hrunA7, hreadsA7, hwritesA7, hcellA7, hgrdA7, hlocA7⟩ :=
    repairedRingProg_nonK21_run r1 .s1WaitRed mA5 ⟨by decide, by decide, by decide⟩ hgrdA5
  have hnextA7 : (l.program (ring r1)).next (.ring .s1WaitRed) mA5 =
      .emitGroup plainLoadRedEmit [] (fun _ => .ring .s1K21SyncBump) := by
    simp [l, dropWaitRedLaunch]
  set cA7 : Config RPC := { cA6 with
    mem := mA7
    history := cA6.history ++ [.segment (ring r1) ∅ ∅]
    pc := Function.update cA6.pc (ring r1) (some (.waiting plainLoadRedEmit [] (fun _ => .ring .s1K21SyncBump))) }
  have hsA7 : step l cA6 (.agent (ring r1)) cA7 :=
    step_segment_eq (by dsimp only [cA6]; exact Function.update_self ..) (by simp [l, dropWaitRedLaunch]) rfl hreadsA7 hwritesA7
      (by dsimp only [cA6]; rw [hnextA7]; rfl) (by simp) hrunA7
  have hnoIF_A7 : ∀ p, p.space ≠ .global 0 → ¬ InFlight cA7.trace p := by
    intro p hsp; refine not_inFlight_of_no_init ?_
    intro x hx a t hev hpDst
    simp only [cA7, cA6, cA5, cA4, cA3, cA2, cA1, List.mem_append, List.mem_singleton] at hx
    rcases hx with ((((((hx | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
    · rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
      rcases hx with hx1 | hx2
      · exact ((hextP10 x hx1).2.2.2.1 a t hev).elim
      · exact ((hextP11 x hx2).2.2.2.1 a t hev).elim
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, waitInEmit] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, flatPutEmit] at hev; rcases hev with ⟨_, rfl⟩
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
      rcases hpDst with rfl | rfl <;> exact hsp (by simp [flatRedAddr]; rfl)
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?, waitInEmit] at hev
    · simp [Occurrence.event?] at hev
  have hfgA8 : FireGroup l (ring r1) cA7.toMachine [plainLoadRedEmit]
      ⟨mA7, cA7.history ++ [.issued (ring r1) plainLoadRedEmit], cA4.pending⟩
      [some (mA7.cell (redFlagAddr r1 s11))] := by
    refine FireGroup.cons ?_ ?_ ?_ (Fire.load (ring r1) (redFlagAddr r1 s11) .plain) (FireGroup.nil _)
    · intro k p m hm
      simp only [plainLoadRedEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩
      exact accessibleAt_own_rank _ _ (by simp [redFlagAddr, Agent.rankOf, plainLoadRedEmit]; rfl)
    · intro k p m hm
      simp only [plainLoadRedEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩
      exact hnoIF_A7 _ (by simp [redFlagAddr])
    · simp [PendingFence, plainLoadRedEmit]
  set cA8 : Config RPC := {
    mem := mA7
    history := cA7.history ++ [.issued (ring r1) plainLoadRedEmit]
    pending := cA4.pending
    pc := Function.update cA7.pc (ring r1) (some (.ready (.ring .s1K21SyncBump))) }
  have hsA8 : step l cA7 (.agent (ring r1)) cA8 :=
    step.fire (l := l) (s := cA7) (a := ring r1) (h := plainLoadRedEmit) (t := [])
      (k := fun _ => .ring .s1K21SyncBump) (by simp [cA7])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfgA8
  have hnoIF_A8 : ∀ p, p.space ≠ .global 0 → ¬ InFlight cA8.trace p := by
    intro p hsp; refine not_inFlight_of_no_init ?_
    intro x hx a t hev hpDst
    simp only [cA8, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact (by
        simp only [cA7, cA6, cA5, cA4, cA3, cA2, cA1, List.mem_append, List.mem_singleton] at hx
        rcases hx with ((((((hx | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
        · rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
          rcases hx with hx1 | hx2
          · exact ((hextP10 x hx1).2.2.2.1 a t hev).elim
          · exact ((hextP11 x hx2).2.2.2.1 a t hev).elim
        · simp [Occurrence.event?] at hev
        · simp [Occurrence.event?, waitInEmit] at hev
        · simp [Occurrence.event?] at hev
        · simp [Occurrence.event?, flatPutEmit] at hev; rcases hev with ⟨_, rfl⟩
          simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
          rcases hpDst with rfl | rfl <;> exact hsp (by simp [flatRedAddr]; rfl)
        · simp [Occurrence.event?] at hev
        · simp [Occurrence.event?, waitInEmit] at hev
        · simp [Occurrence.event?] at hev)
    · simp [Occurrence.event?, plainLoadRedEmit] at hev
  -- 3e: s1K21SyncBump segment writes {flatRedAddr r1 s11 false, flatRedAddr r1 s11 true}!
  obtain ⟨mA9, hrunA9, hreadsA9, hwritesA9, hframeA9, _, hlocA9⟩ :=
    repairedRingProg_k21InPlace_run_any r1 ⟨0, by decide⟩ mA7 hgrdA7
  simp only [↓reduceIte] at hrunA9 hreadsA9 hwritesA9
  let k21Occ : Occurrence := .segment (ring r1)
    {flatInAddr r1 s11 Bool.false, flatInAddr r1 s11 Bool.true,
     flatRedAddr r1 s11 Bool.false, flatRedAddr r1 s11 Bool.true}
    {flatRedAddr r1 s11 Bool.false, flatRedAddr r1 s11 Bool.true}
  set cA9 : Config RPC := { cA8 with
    mem := mA9
    history := cA8.history ++ [k21Occ]
    pc := Function.update cA8.pc (ring r1)
      (((l.program (ring r1)).next (.ring .s1K21SyncBump) mA7).cursor) }
  have hsA9 : step l cA8 (.agent (ring r1)) cA9 :=
    step_segment_eq (by dsimp only [cA8]; exact Function.update_self ..) (by simp [l, dropWaitRedLaunch]) rfl hreadsA9 hwritesA9 rfl
      (by
        intro p hp
        simp only [Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
        rcases hp with (rfl | rfl | rfl | rfl) | (rfl | rfl) <;>
          refine ⟨accessibleAt_own_rank _ _ (by simp [flatInAddr, flatRedAddr, Agent.rankOf, ring, ringCta]),
            hnoIF_A8 _ (by simp [flatInAddr, flatRedAddr])⟩)
      hrunA9
  have hnoIF_A9 : ∀ p, p.space ≠ .global 0 → ¬ InFlight cA9.trace p := by
    intro p hsp
    have htr : cA9.trace = cA8.trace := by simp [Machine.trace, cA9, List.filterMap_append, k21Occ, Occurrence.event?]
    rw [htr]; exact hnoIF_A8 p hsp
  -- Record the cut index at k21Occ
  let cut : Nat := cA8.history.length
  have hA9_len : cA9.history.length = cut + 1 := by simp [cA9, cut]
  have hA9_cut : cA9.history[cut]? = some k21Occ := by simp [cA9, cut]
  -- 4. Run prod (r2, s20) pair -> inFlagAddr r2 s20 = 1
  have hne_r2_r1 : ∀ (s : Fin 4) (q1 q2 : Bool), prod r2 s20 q1 ≠ prod r1 s q2 := by
    intro s q1 q2 h; simp [prod, prodCta] at h
  have hpcP20F : cA9.pc (prod r2 s20 Bool.false) = some (.ready .prodStore) := by
    have h1 := (hlocP11 _ (hne_r2_r1 s11 Bool.false Bool.false) (hne_r2_r1 s11 Bool.false Bool.true)).2
    have h2 := (hlocP10 _ (hne_r2_r1 s10 Bool.false Bool.false) (hne_r2_r1 s10 Bool.false Bool.true)).2
    have hne := (ring_ne_prod r1 r2 s20 Bool.false).symm
    simp only [cA9, cA8, cA7, cA6, cA5, cA4, cA3, cA2, cA1, Function.update_of_ne hne]
    rw [h1, h2]
    simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_prod]
  have hpcP20T : cA9.pc (prod r2 s20 Bool.true) = some (.ready .prodStore) := by
    have h1 := (hlocP11 _ (hne_r2_r1 s11 Bool.true Bool.false) (hne_r2_r1 s11 Bool.true Bool.true)).2
    have h2 := (hlocP10 _ (hne_r2_r1 s10 Bool.true Bool.false) (hne_r2_r1 s10 Bool.true Bool.true)).2
    have hne := (ring_ne_prod r1 r2 s20 Bool.true).symm
    simp only [cA9, cA8, cA7, cA6, cA5, cA4, cA3, cA2, cA1, Function.update_of_ne hne]
    rw [h1, h2]
    simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_prod]
  have hcnt20 : cA9.mem.cell (cntAddr r2 s20) = .of .nat 0 := by
    rw [hframeA9 _ (flatRedAddr_ne_cntAddr _ _ _ _ _).symm (flatRedAddr_ne_cntAddr _ _ _ _ _).symm,
      hcellA7, hcellA5, hcellA3, hcellA1,
      hframeP11 _ (flatInAddr_ne_cntAddr _ _ _ _ _).symm (flatInAddr_ne_cntAddr _ _ _ _ _).symm
        (by intro h; exact (by decide : r2 ≠ r1) (cntAddr_inj h).1)
        (by intro h; exact (by decide : ("cnt" : RegionName) ≠ "in_flag") (congrArg Addr.region h)),
      hframeP10 _ (flatInAddr_ne_cntAddr _ _ _ _ _).symm (flatInAddr_ne_cntAddr _ _ _ _ _).symm
        (by intro h; exact (by decide : r2 ≠ r1) (cntAddr_inj h).1)
        (by intro h; exact (by decide : ("cnt" : RegionName) ≠ "in_flag") (congrArg Addr.region h))]
    exact hcl.cntZero r2 s20
  obtain ⟨schP20, cP20, extP20, hrunP20, hhistP20, hpendP20, hflag20, _, hlocP20, hextP20⟩ :=
    run_prod_pair (c := cA9) hcells hsymm (hprodProg r2 s20) hpcP20F hpcP20T hcnt20
      (by intro p hp; rcases hp with rfl | rfl | rfl | rfl <;>
        exact hnoIF_A9 _ (by simp [flatInAddr, cntAddr, inFlagAddr]))
  have hnoIF_P20 : ∀ p, p.space ≠ .global 0 → ¬ InFlight cP20.trace p := by
    intro p hsp; refine not_inFlight_of_no_init ?_
    intro x hx a t hev hpDst
    rw [hhistP20] at hx
    rcases List.mem_append.mp hx with hxA9 | hx20
    · simp only [cA9, cA8, cA7, cA6, cA5, cA4, cA3, cA2, cA1, List.mem_append, List.mem_singleton] at hxA9
      rcases hxA9 with ((((((((hx | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
      · rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
        rcases hx with hx1 | hx2
        · exact ((hextP10 x hx1).2.2.2.1 a t hev).elim
        · exact ((hextP11 x hx2).2.2.2.1 a t hev).elim
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?, waitInEmit] at hev
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?, flatPutEmit] at hev; rcases hev with ⟨_, rfl⟩
        simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
        rcases hpDst with rfl | rfl <;> exact hsp (by simp [flatRedAddr]; rfl)
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?, waitInEmit] at hev
      · simp [Occurrence.event?] at hev
      · simp [Occurrence.event?, plainLoadRedEmit] at hev
      · simp [k21Occ, Occurrence.event?] at hev
    · exact ((hextP20 x hx20).2.2.2.1 a t hev).elim
  -- 5. Run ring r2: s0WaitIn (2) -> s0Put (2) -> deliver flatRingTransfer r2 0 (1)!
  have hneR2_R1 : ring r2 ≠ ring r1 := by intro h; simp [ring, ringCta] at h
  have hpcR2_P20 : cP20.pc (ring r2) = some (.ready (.ring .s0WaitIn)) := by
    rw [(hlocP20 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).2]
    have h1 := (hlocP11 (ring r2) (ring_ne_prod r2 r1 s11 Bool.false) (ring_ne_prod r2 r1 s11 Bool.true)).2
    have h2 := (hlocP10 (ring r2) (ring_ne_prod r2 r1 s10 Bool.false) (ring_ne_prod r2 r1 s10 Bool.true)).2
    simp only [cA9, cA8, cA7, cA6, cA5, cA4, cA3, cA2, cA1, Function.update_of_ne hneR2_R1]
    rw [h1, h2]
    simp [c0, Launch.initial, l, dropWaitRedLaunch, K21RepairedRingLaunch.launch_start_ring]
  have hgrdR2_0 : ringStageGuard r2 .s0WaitIn (cP20.mem.view (ring r2)) := by
    refine ringStageGuard_of_sameLocal (henv r2) ?_
    exact sameLocal_trans (hlocP10 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).1
      (sameLocal_trans (hlocP11 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).1
        (sameLocal_trans (hlocA1 _ hneR2_R1)
          (sameLocal_trans (hlocA3 _ hneR2_R1)
            (sameLocal_trans (hlocA5 _ hneR2_R1)
              (sameLocal_trans (hlocA7 _ hneR2_R1)
                (sameLocal_trans (hlocA9 _ hneR2_R1)
                  (hlocP20 _ (ring_ne_prod _ _ _ _) (ring_ne_prod _ _ _ _)).1))))))
  -- 5a: ring r2 s0WaitIn segment + waitInEmit r2 s20
  obtain ⟨mB1, hrunB1, hreadsB1, hwritesB1, hcellB1, hgrdB1, _⟩ :=
    repairedRingProg_nonK21_run r2 .s0WaitIn cP20.mem ⟨by decide, by decide, by decide⟩ hgrdR2_0
  have hnextB1 : (l.program (ring r2)).next (.ring .s0WaitIn) cP20.mem =
      .emitGroup (waitInEmit r2 s20) [] (fun _ => .ring .s0Put) := by
    simp only [l, dropWaitRedLaunch, hneR2_R1, ↓reduceIte, K21RepairedRingLaunch.launch_prog_ring]
    simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r2 .s0WaitIn cP20.mem hgrdR2_0
  set cB1 : Config RPC := { cP20 with
    mem := mB1
    history := cP20.history ++ [.segment (ring r2) ∅ ∅]
    pc := Function.update cP20.pc (ring r2) (some (.waiting (waitInEmit r2 s20) [] (fun _ => .ring .s0Put))) }
  have hsB1 : step l cP20 (.agent (ring r2)) cB1 :=
    step_segment_eq hpcR2_P20 (by simp only [l, dropWaitRedLaunch, hneR2_R1, ↓reduceIte, K21RepairedRingLaunch.launch_prog_ring])
      rfl hreadsB1 hwritesB1 (by rw [hnextB1]; rfl) (by simp) hrunB1
  have htrB1 : cB1.trace = cP20.trace := by simp [Machine.trace, cB1, List.filterMap_append, Occurrence.event?]
  have hfgB2 : FireGroup l (ring r2) cB1.toMachine [waitInEmit r2 s20]
      ⟨mB1, cB1.history ++ [.issued (ring r2) (waitInEmit r2 s20)], cP20.pending⟩ [some (.of .nat 1)] := by
    refine FireGroup.cons ?_ ?_ ?_
      (Fire.wait (s := cB1.toMachine) (ring r2) (.word (inFlagAddr r2 s20)) .eq 1 (.atomic .gpu .acquire) 1
        (by rw [Machine.count?]; dsimp only [cB1]; rw [hcellB1, hflag20]; rfl) (by simp [Cmp.holds]))
      (FireGroup.nil _)
    · intro k p m hm
      simp only [waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩
      exact accessibleAt_own_rank _ _ (by simp [inFlagAddr, Agent.rankOf, waitInEmit]; rfl)
    · intro k p m hm
      simp only [waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨_, rfl, _⟩; rw [htrB1]
      exact hnoIF_P20 _ (by simp [inFlagAddr])
    · simp [PendingFence, waitInEmit]
  set cB2 : Config RPC := {
    mem := mB1
    history := cB1.history ++ [.issued (ring r2) (waitInEmit r2 s20)]
    pending := cP20.pending
    pc := Function.update cB1.pc (ring r2) (some (.ready (.ring .s0Put))) }
  have hsB2 : step l cB1 (.agent (ring r2)) cB2 :=
    step.fire (l := l) (s := cB1) (a := ring r2) (h := waitInEmit r2 s20) (t := [])
      (k := fun _ => .ring .s0Put) (by simp [cB1])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfgB2
  -- 5b: ring r2 s0Put segment + flatPutEmit r2 0
  obtain ⟨mB3, hrunB3, hreadsB3, hwritesB3, _, _, _⟩ :=
    repairedRingProg_nonK21_run r2 .s0Put mB1 ⟨by decide, by decide, by decide⟩ hgrdB1
  have hnextB3 : (l.program (ring r2)).next (.ring .s0Put) mB1 =
      .emitGroup (flatPutEmit r2 ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn) := by
    simp only [l, dropWaitRedLaunch, hneR2_R1, ↓reduceIte, K21RepairedRingLaunch.launch_prog_ring]
    simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r2 .s0Put mB1 hgrdB1
  set cB3 : Config RPC := { cB2 with
    mem := mB3
    history := cB2.history ++ [.segment (ring r2) ∅ ∅]
    pc := Function.update cB2.pc (ring r2) (some (.waiting (flatPutEmit r2 ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn))) }
  have hsB3 : step l cB2 (.agent (ring r2)) cB3 :=
    step_segment_eq (by dsimp only [cB2]; exact Function.update_self ..)
      (by simp only [l, dropWaitRedLaunch, hneR2_R1, ↓reduceIte, K21RepairedRingLaunch.launch_prog_ring])
      rfl hreadsB3 hwritesB3 (by dsimp only [cB2]; rw [hnextB3]; rfl) (by simp) hrunB3
  let o2 : Outstanding := ⟨ring r2, flatRingTransfer r2 ⟨0, by decide⟩, cB3.history.length, none⟩
  have hfgB4 : FireGroup l (ring r2) cB3.toMachine [flatPutEmit r2 ⟨0, by decide⟩]
      ⟨mB3, cB3.history ++ [.issued (ring r2) (flatPutEmit r2 ⟨0, by decide⟩)], o2 :: cP20.pending⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_
      (Fire.initiate (ring r2) (flatRingTransfer r2 ⟨0, by decide⟩) (by rfl)) (FireGroup.nil _)
    · intro k p m hm; simp [flatPutEmit, Event.accesses, flatRingTransfer] at hm
    · intro k p m hm; simp [flatPutEmit, Event.accesses, flatRingTransfer] at hm
    · simp [PendingFence, flatPutEmit]
  set cB4 : Config RPC := {
    mem := mB3
    history := cB3.history ++ [.issued (ring r2) (flatPutEmit r2 ⟨0, by decide⟩)]
    pending := o2 :: cP20.pending
    pc := Function.update cB3.pc (ring r2) (some (.ready (.ring .s1WaitIn))) }
  have hsB4 : step l cB3 (.agent (ring r2)) cB4 :=
    step.fire (l := l) (s := cB3) (a := ring r2) (h := flatPutEmit r2 ⟨0, by decide⟩) (t := [])
      (k := fun _ => .ring .s1WaitIn) (by simp [cB3])
      (by intro x hx; simp at hx; subst hx; exact agent_within_self _) hfgB4
  -- 5c: deliver flatRingTransfer r2 0 (pending is [o2, o1], where o1's dst is on global 0!)
  have hpendB4 : cB4.pending = [] ++ o2 :: [o1] := by
    simp [cB4, hpendP20, cA9, cA8, cA4, hpendP11, hpendP10, c0, Launch.initial]
  let b2 : Bump := ⟨.word (redFlagAddr (toRank r2) s20), .set, 1, .shmem .release⟩
  have ⟨cB5, hsB5, hhistB5⟩ : ∃ cB5, step l cB4 (.delivery o2.start) cB5 ∧
      cB5.history = cB4.history ++ [.delivered (ring r2) (flatRingTransfer r2 ⟨0, by decide⟩) o2.start] :=
    ⟨_, step.deliver (l := l) (s := cB4) (pre := []) (post := [o1]) (o := o2) (b := b2) (old := 0)
      hpendB4 (by rfl) (by intro h; cases h)
      (by intro prior _ hf; exact Bool.noConfusion hf.2.1)
      (flatRingTransfer_disjointSignal r2 ⟨0, by decide⟩)
      (flatRingTransfer_accessible r2 ⟨0, by decide⟩)
      (by
        intro k p m hm other ho
        simp only [List.nil_append, List.mem_singleton] at ho; subst ho
        simp only [o1, o2, flatRingTransfer, ↓reduceIte, Event.accesses, List.map_cons, List.map_nil,
          List.cons_append, List.nil_append, Option.map_some, Option.getD_some, Bump.accesses,
          List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm ⊢
        rintro (hp | hp) <;>
        · rcases hm with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
          · have hsp := congrArg Addr.space hp; simp only [flatRedAddr, toRank_r2, Space.global.injEq] at hsp; exact (by decide : (1 : Nat) ≠ 0) hsp
          · have hsp := congrArg Addr.space hp; simp only [flatRedAddr, toRank_r2, Space.global.injEq] at hsp; exact (by decide : (1 : Nat) ≠ 0) hsp
          · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ hp
          · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ hp
          · exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ hp.symm), rfl⟩
  -- Assemble full run from c0 to cB5
  have hrunR1 : Run l cP11
      [.agent (ring r1), .agent (ring r1), .agent (ring r1), .agent (ring r1),
       .agent (ring r1), .agent (ring r1), .agent (ring r1), .agent (ring r1), .agent (ring r1)] cA9 :=
    Run.cons hsA1 (Run.cons hsA2 (Run.cons hsA3 (Run.cons hsA4
      (Run.cons hsA5 (Run.cons hsA6 (Run.cons hsA7 (Run.cons hsA8 (Run.cons hsA9 (Run.nil cA9)))))))))
  have hrunR2 : Run l cP20
      [.agent (ring r2), .agent (ring r2), .agent (ring r2), .agent (ring r2), .delivery o2.start] cB5 :=
    Run.cons hsB1 (Run.cons hsB2 (Run.cons hsB3 (Run.cons hsB4 (Run.cons hsB5 (Run.nil cB5)))))
  have hrunAll : Run l c0 _ cB5 :=
    run_append (run_append hrunP10 hrunP11) (run_append hrunR1 (run_append hrunP20 hrunR2))
  -- Split cB5.history = cA9.history ++ suf
  let suf : List Occurrence := extP20 ++
    [.segment (ring r2) ∅ ∅,
     .issued (ring r2) (waitInEmit r2 s20),
     .segment (ring r2) ∅ ∅,
     .issued (ring r2) (flatPutEmit r2 ⟨0, by decide⟩),
     .delivered (ring r2) (flatRingTransfer r2 ⟨0, by decide⟩) o2.start]
  have hhistAll : cB5.history = cA9.history ++ suf := by
    simp [hhistB5, cB4, cB3, cB2, cB1, hhistP20, suf, List.append_assoc]
  let jIdx : Nat := cB4.history.length
  have hcutLtJ : cut < jIdx := by
    have : cB4.history.length = cA9.history.length + extP20.length + 4 := by
      simp [cB4, cB3, cB2, cB1, hhistP20]; omega
    omega
  have ho2GtCut : cut < o2.start := by
    have : o2.start = cA9.history.length + extP20.length + 3 := by
      simp [o2, cB3, cB2, cB1, hhistP20]; omega
    omega
  -- Prove ¬ HB l cB5.history (flatRedAddr r1 s11 false) cut jIdx
  have hnoHB : ¬ HB l cB5.history (flatRedAddr r1 s11 Bool.false) cut jIdx := by
    refine no_hb_rank1_to_rank2 (cut := cut) ?_ ?_ (Nat.le_refl cut) hcutLtJ
    · intro k x hk hkx
      have hkLt : k < cA9.history.length := by omega
      rw [hhistAll, List.getElem?_append_left hkLt] at hkx
      have hxMem : x ∈ cA9.history := List.mem_of_getElem? hkx
      simp only [cA9, cA8, cA7, cA6, cA5, cA4, cA3, cA2, cA1, List.mem_append, List.mem_singleton] at hxMem
      rcases hxMem with ((((((((hx | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
      · rw [hhistP11, hhistP10] at hx; simp [c0, Launch.initial] at hx
        rcases hx with hx1 | hx2
        · have h := hextP10 x hx1
          exact ⟨h.2.1, h.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1⟩
        · have h := hextP11 x hx2
          exact ⟨h.2.1, h.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he; simp [Occurrence.event?] at he), (by intro e he; simp [Occurrence.event?] at he)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he _ _ hr; simp [Occurrence.event?, waitInEmit] at he; subst he; simp [Event.releaseOf?] at hr),
          (by intro e he _ hb; simp [Occurrence.event?, waitInEmit] at he; subst he; simp [Event.bump?] at hb)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he; simp [Occurrence.event?] at he), (by intro e he; simp [Occurrence.event?] at he)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he _ _ hr; simp [Occurrence.event?, flatPutEmit] at he; subst he; simp [Event.releaseOf?] at hr),
          (by intro e he _ hb; simp [Occurrence.event?, flatPutEmit] at he; subst he; simp [Event.bump?] at hb)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he; simp [Occurrence.event?] at he), (by intro e he; simp [Occurrence.event?] at he)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he _ _ hr; simp [Occurrence.event?, waitInEmit] at he; subst he; simp [Event.releaseOf?] at hr),
          (by intro e he _ hb; simp [Occurrence.event?, waitInEmit] at he; subst he; simp [Event.bump?] at hb)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he; simp [Occurrence.event?] at he), (by intro e he; simp [Occurrence.event?] at he)⟩
      · exact ⟨(by intro _ _ _ h; cases h), (by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he _ _ hr; simp [Occurrence.event?, plainLoadRedEmit] at he; subst he; simp [Event.releaseOf?, AccessKind.writes] at hr),
          (by intro e he _ hb; simp [Occurrence.event?, plainLoadRedEmit] at he; subst he; simp [Event.bump?] at hb)⟩
      · exact ⟨(by intro _ _ _ h; dsimp only [k21Occ] at h; cases h), (by intro a ha; simp [k21Occ, Occurrence.program?] at ha; subst ha; rfl),
          (by intro e he; simp [k21Occ, Occurrence.event?] at he), (by intro e he; simp [k21Occ, Occurrence.event?] at he)⟩
    · intro k x hk hkx
      have hkGe : cA9.history.length ≤ k := by omega
      rw [hhistAll, List.getElem?_append_right hkGe] at hkx
      have hxMem : x ∈ suf := List.mem_of_getElem? hkx
      simp only [suf, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hxMem
      rcases hxMem with hx20 | rfl | rfl | rfl | rfl | rfl
      · have h := hextP20 x hx20
        exact ⟨h.2.2.1, fun a t s hdel => (h.2.1 a t s hdel).elim, h.2.2.2.2.2.2.1,
          fun e he ctr cmp n m hw => (h.2.2.2.2.2.2.2 e he ctr cmp n m hw).elim⟩
      · exact ⟨(by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro _ _ _ h; cases h),
          (by intro e he; simp [Occurrence.event?] at he), (by intro e he; simp [Occurrence.event?] at he)⟩
      · exact ⟨(by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro _ _ _ h; cases h),
          (by intro e he ctr m ha; simp [Occurrence.event?, waitInEmit] at he; subst he; simp [Event.acquireOf?] at ha; exact ⟨inFlagAddr r2 s20, ha.1.symm, rfl⟩),
          (by intro e he ctr cmp n m hw; simp [Occurrence.event?, waitInEmit] at he; subst he; cases hw; exact ⟨inFlagAddr r2 s20, rfl, rfl⟩)⟩
      · exact ⟨(by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro _ _ _ h; cases h),
          (by intro e he; simp [Occurrence.event?] at he), (by intro e he; simp [Occurrence.event?] at he)⟩
      · exact ⟨(by intro a ha; simp [Occurrence.program?] at ha; subst ha; rfl),
          (by intro _ _ _ h; cases h),
          (by intro e he _ _ ha; simp [Occurrence.event?, flatPutEmit] at he; subst he; simp [Event.acquireOf?] at ha),
          (by intro e he _ _ _ _ hw; simp [Occurrence.event?, flatPutEmit] at he; subst he; cases hw)⟩
      · exact ⟨(by intro a ha; simp [Occurrence.program?] at ha),
          (by intro _ _ _ h; cases h; exact ho2GtCut),
          (by intro e he _ _ ha; simp [Occurrence.event?] at he; subst he; simp [Event.acquireOf?] at ha),
          (by intro e he _ _ _ _ hw; simp [Occurrence.event?] at he; subst he; cases hw)⟩
  -- Exhibit DataRace at (cut, jIdx) on flatRedAddr r1 s11 false!
  intro hdrf
  apply hdrf _ _ hrunAll
  let p := flatRedAddr r1 s11 Bool.false
  refine ⟨cut, jIdx,
    k21Occ,
    .delivered (ring r2) (flatRingTransfer r2 ⟨0, by decide⟩) o2.start,
    p, .store, .store, .plain, .plain,
    hcutLtJ,
    by rw [hhistAll, List.getElem?_append_left (by omega), hA9_cut],
    by rw [hhistB5, List.getElem?_append_right (Nat.le_refl _)]; simp,
    ?_, ?_, Or.inl rfl, ?_, hnoHB⟩
  · change p ∈ ({flatRedAddr r1 s11 Bool.false, flatRedAddr r1 s11 Bool.true} : Set Addr); exact Or.inl rfl
  · change (.store, p, .plain) ∈ (Event.complete (flatRingTransfer r2 ⟨0, by decide⟩)).accesses
    simp [Event.accesses, flatRingTransfer, toRank_r2, ← s20_eq_s11, s20, p]
  · simp [Mode.AtomicFor]

/-! ## Negative Control 3: Drop `(0, segOf 0 0)` producer `prodSetEmit` (`¬ Completes`) -/

/-- `repairedRingLaunch` with ONLY `(r0, s00)` producers skipping `prodSetEmit` (transitioning
directly to `.prodStop` after their `acq_rel` counter RMW). -/
def dropProdSetLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch RPC :=
  { repairedRingLaunch w vals with
    program := fun a =>
      if a = prod r0 s00 Bool.false ∨ a = prod r0 s00 Bool.true then
        { segment := ((repairedRingLaunch w vals).program a).segment
          next := fun pc _ =>
            match pc with
            | .prodStore =>
                if a = prod r0 s00 Bool.false then
                  .emitGroup (prodRmwEmit r0 s00 Bool.false) [] (fun _ => .prodStop)
                else
                  .emitGroup (prodRmwEmit r0 s00 Bool.true) [] (fun _ => .prodStop)
            | _ => .finish }
      else (repairedRingLaunch w vals).program a }

/-- Invariant for `dropProdSetLaunch`: `inFlagAddr r0 s00` stays `0`, neither `(r0, s00)`
producer reaches `.prodSet`, every pending transfer is a `flatRingTransfer`, every waiting
emission comes from `l.program`, and `ring r0` never leaves `s0WaitIn`. -/
private def DropProdSetInv (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (c : Config RPC) : Prop :=
  c.mem.cell (inFlagAddr r0 s00) = .of .nat 0 ∧
  (∀ q : Bool, c.pc (prod r0 s00 q) ≠ some (.ready .prodSet)) ∧
  (∀ a h t k, c.pc a = some (.waiting h t k) →
    ∃ pc σ, ((dropProdSetLaunch w vals).program a).next pc σ = .emitGroup h t k ∧
      (∀ q : Bool, a = prod r0 s00 q → pc ≠ .prodSet)) ∧
  (∀ o ∈ c.pending, ∃ r h, o.transfer = flatRingTransfer r h) ∧
  (c.pc (ring r0) = some (.ready (.ring .s0WaitIn)) ∨
   c.pc (ring r0) = some (.waiting (waitInEmit r0 s00) [] (fun _ => .ring .s0Put)))

private theorem emit_from_dropProdSet_preserves_inFlag00 {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}
    {a : Agent} {pc : RPC} {σ : DistState} {h : Emission} {t : List Emission} {k : List (Option MemCell) → RPC}
    (hnext : ((dropProdSetLaunch w vals).program a).next pc σ = .emitGroup h t k)
    (_hnoSet : ∀ q : Bool, a = prod r0 s00 q → pc ≠ .prodSet) :
    t = [] ∧
    (∀ s mem' pend' v, Fire (dropProdSetLaunch w vals) s h mem' pend' v →
      mem'.cell (inFlagAddr r0 s00) = s.mem.cell (inFlagAddr r0 s00) ∧
      (∀ o ∈ pend', o ∈ s.pending ∨ ∃ r h', o.transfer = flatRingTransfer r h')) := by
  by_cases ha0 : a = prod r0 s00 Bool.false ∨ a = prod r0 s00 Bool.true
  · simp only [dropProdSetLaunch, ha0, ↓reduceIte] at hnext
    cases pc with
    | prodStore =>
      by_cases hf : a = prod r0 s00 Bool.false
      · simp only [hf, ↓reduceIte, Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, _⟩
        refine ⟨rfl, fun s mem' pend' v hfire => ?_⟩
        cases hfire with
        | update _ _ _ _ =>
          exact ⟨w.read_other _ _ _ _ (by intro heq; exact (by decide : ("in_flag" : RegionName) ≠ "cnt") (congrArg Addr.region heq)),
            fun o ho => Or.inl ho⟩
      · simp only [hf, ↓reduceIte, Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, _⟩
        refine ⟨rfl, fun s mem' pend' v hfire => ?_⟩
        cases hfire with
        | update _ _ _ _ =>
          exact ⟨w.read_other _ _ _ _ (by intro heq; exact (by decide : ("in_flag" : RegionName) ≠ "cnt") (congrArg Addr.region heq)),
            fun o ho => Or.inl ho⟩
    | prodSet | prodStop | ring _ => simp at hnext
  · simp only [dropProdSetLaunch, ha0, ↓reduceIte] at hnext
    cases hp : prodLookup a with
    | some t =>
      rcases t with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      rw [K21RepairedRingLaunch.launch_prog_prod] at hnext
      have hneRS : (r, s) ≠ (r0, s00) := by
        intro heq; cases heq; cases q <;> exact ha0 (by simp)
      cases pc with
      | prodStore =>
        simp only [flatProdProg, Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, _⟩
        refine ⟨rfl, fun s' mem' pend' v hfire => ?_⟩
        cases hfire with
        | update _ _ _ _ =>
          exact ⟨w.read_other _ _ _ _ (by intro heq; exact (by decide : ("in_flag" : RegionName) ≠ "cnt") (congrArg Addr.region heq)),
            fun o ho => Or.inl ho⟩
      | prodSet =>
        simp only [flatProdProg, Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, _⟩
        refine ⟨rfl, fun s' mem' pend' v hfire => ?_⟩
        cases hfire with
        | bump _ _ old _ =>
          have hne : inFlagAddr r0 s00 ≠ inFlagAddr r s := by
            intro heq; obtain ⟨hr, hs⟩ := inFlagAddr_inj heq; exact hneRS (Prod.ext hr.symm hs.symm)
          exact ⟨w.read_other _ _ _ _ hne, fun o ho => Or.inl ho⟩
      | prodStop | ring _ => simp [flatProdProg] at hnext
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        rw [K21RepairedRingLaunch.launch_prog_ring] at hnext
        cases pc with
        | ring st =>
          by_cases hgrd : ringStageGuard r st (σ.view (ring r))
          · have hneq := repairedRingProg_next_eq r st σ hgrd
            rw [hneq] at hnext
            cases st <;> simp only [ringStageEmit, Next.emitGroup.injEq] at hnext <;>
              try (rcases hnext with ⟨rfl, rfl, _⟩; refine ⟨rfl, fun s' mem' pend' v hfire => ?_⟩)
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; refine ⟨rfl, fun o ho => ?_⟩
              rcases List.mem_cons.mp ho with rfl | ho'
              · exact Or.inr ⟨r, ⟨0, by decide⟩, rfl⟩
              · exact Or.inl ho'
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; refine ⟨rfl, fun o ho => ?_⟩
              rcases List.mem_cons.mp ho with rfl | ho'
              · exact Or.inr ⟨r, ⟨1, by decide⟩, rfl⟩
              · exact Or.inl ho'
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; refine ⟨rfl, fun o ho => ?_⟩
              rcases List.mem_cons.mp ho with rfl | ho'
              · exact Or.inr ⟨r, ⟨2, by decide⟩, rfl⟩
              · exact Or.inl ho'
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hfire; exact ⟨rfl, fun o ho => Or.inl ho⟩
            · cases hnext
          · rw [repairedRingProg_next_not_guard r st σ hgrd] at hnext; cases hnext
        | prodStore | prodSet | prodStop => simp [repairedRingProg] at hnext
      | none =>
        simp only [repairedRingLaunch, hp, hr, unusedRPCProg] at hnext; cases hnext

private theorem dropProdSet_inv_step {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}
    {c c' : Config RPC} {ch : Choice}
    (hinv : DropProdSetInv w vals c) (hstep : step (dropProdSetLaunch w vals) c ch c') :
    DropProdSetInv w vals c' := by
  obtain ⟨hflag, hnoSet, hwait, hpend, hring0⟩ := hinv
  cases hstep with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    have hsegEq : seg = ((repairedRingLaunch w vals).program a).segment pc := by
      rw [code]
      by_cases ha0 : a = prod r0 s00 Bool.false ∨ a = prod r0 s00 Bool.true
      · rcases ha0 with rfl | rfl <;> simp [dropProdSetLaunch, K21RepairedRingLaunch.launch_prog_prod]
      · simp only [dropProdSetLaunch, ha0, ↓reduceIte]
    have hcell : mem.cell (inFlagAddr r0 s00) = c.mem.cell (inFlagAddr r0 s00) := by
      have hsound : seg.FootprintSound := by
        rw [hsegEq]; exact (repairedRing_sound_launch w vals).footprints a pc
      apply hsound.frame c.mem mem success (inFlagAddr r0 s00)
      rw [hsegEq]
      cases hp : prodLookup a with
      | some t =>
        rcases t with ⟨r, s, q⟩
        have haEq := prodLookup_eq_some hp; subst haEq
        rw [K21RepairedRingLaunch.launch_prog_prod]
        cases pc with
        | prodStore =>
          obtain ⟨_, _, _, hwr, _, _, _⟩ := flatProdStoreSeg_run r s q (vals r s q) c.mem
          dsimp only [flatProdProg]; rw [hwr]
          intro hm; exact flatInAddr_ne_inFlagAddr _ _ _ _ _ (Set.mem_singleton_iff.mp hm).symm
        | prodSet | prodStop | ring _ => simp [flatProdProg, idleSeg]
      | none =>
        cases hr : ringLookup a with
        | some r =>
          have haEq := ringLookup_eq_some hr; subst haEq
          rw [K21RepairedRingLaunch.launch_prog_ring]
          cases pc with
          | ring st =>
            by_cases hgrd : ringStageGuard r st (c.mem.view (ring r))
            · by_cases hk1 : st = .s1K21SyncBump
              · subst hk1
                obtain ⟨_, _, _, hwr, _, _, _⟩ := repairedRingProg_k21InPlace_run_any r ⟨0, by decide⟩ c.mem hgrd
                simp only [↓reduceIte] at hwr; rw [hwr]
                simp only [Set.mem_insert_iff, Set.mem_singleton_iff]
                rintro (h | h) <;> exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h.symm
              · by_cases hk2 : st = .s2K21SyncBump
                · subst hk2
                  obtain ⟨_, _, _, hwr, _, _, _⟩ := repairedRingProg_k21InPlace_run_any r ⟨1, by decide⟩ c.mem hgrd
                  simp only [show (1 : Nat) ≠ 0 by decide, ↓reduceIte] at hwr; rw [hwr]
                  simp only [Set.mem_insert_iff, Set.mem_singleton_iff]
                  rintro (h | h) <;> exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h.symm
                · by_cases hk3 : st = .s3K21Out
                  · subst hk3
                    obtain ⟨_, _, _, hwr, _, _⟩ := repairedRingProg_k21Out_run_any r c.mem hgrd
                    rw [hwr]
                    simp only [Set.mem_insert_iff, Set.mem_singleton_iff]
                    rintro (h | h) <;> exact (by decide : ("in_flag" : RegionName) ≠ outReg) (congrArg Addr.region h)
                  · obtain ⟨_, _, _, hwr, _, _, _⟩ :=
                      repairedRingProg_nonK21_run r st c.mem ⟨hk1, hk2, hk3⟩ hgrd
                    rw [hwr]; simp
            · rw [hsegEq, K21RepairedRingLaunch.launch_prog_ring] at success
              simp [repairedRingProg, hgrd] at success
          | prodStore | prodSet | prodStop => simp [repairedRingProg, failSeg]
        | none =>
          simp [repairedRingLaunch, hp, hr, unusedRPCProg, idleSeg]
    refine ⟨by rw [hcell, hflag], ?_, ?_, hpend, ?_⟩
    · intro q hEq; dsimp only at hEq
      by_cases hqa : prod r0 s00 q = a
      · subst hqa; rw [Function.update_self] at hEq
        cases hnx : ((dropProdSetLaunch w vals).program (prod r0 s00 q)).next pc c.mem <;>
          (rw [hnx] at hEq; simp [Next.cursor] at hEq)
      · rw [Function.update_of_ne hqa] at hEq; exact hnoSet q hEq
    · intro a' h' t' k' hpc'; dsimp only at hpc'
      by_cases ha' : a' = a
      · subst ha'; rw [Function.update_self] at hpc'
        cases hnx : ((dropProdSetLaunch w vals).program a').next pc c.mem with
        | finish => simp [hnx, Next.cursor] at hpc'
        | emitGroup h0 t0 k0 =>
          simp [hnx, Next.cursor] at hpc'
          rcases hpc' with ⟨rfl, rfl, rfl⟩
          refine ⟨pc, c.mem, hnx, fun q hq hpcSet => ?_⟩
          subst hq; subst hpcSet; exact hnoSet q atPC
      · rw [Function.update_of_ne ha'] at hpc'; exact hwait a' h' t' k' hpc'
    · by_cases haR : a = ring r0
      · subst haR
        rcases hring0 with hready | hwaiting
        · rw [hready] at atPC; cases atPC
          have hgrd : ringStageGuard r0 .s0WaitIn (c.mem.view (ring r0)) := by
            by_contra hng; rw [hsegEq, K21RepairedRingLaunch.launch_prog_ring] at success
            simp only [repairedRingProg, hng, ↓reduceIte] at success; cases success
          have hnx : ((dropProdSetLaunch w vals).program (ring r0)).next (.ring .s0WaitIn) c.mem =
              .emitGroup (waitInEmit r0 s00) [] (fun _ => .ring .s0Put) := by
            simp only [dropProdSetLaunch, ring_ne_prod, or_self, ↓reduceIte, K21RepairedRingLaunch.launch_prog_ring]
            simpa [ringStageEmit, RingStage.next] using repairedRingProg_next_eq r0 .s0WaitIn c.mem hgrd
          exact Or.inr (by dsimp only; rw [Function.update_self, hnx]; rfl)
        · rw [hwaiting] at atPC; cases atPC
      · exact hring0.imp (fun hr => by dsimp only; rw [Function.update_of_ne (Ne.symm haR)]; exact hr)
          (fun hw => by dsimp only; rw [Function.update_of_ne (Ne.symm haR)]; exact hw)
  | fire atPC owned events =>
    rename_i a h t k final values
    obtain ⟨pc, σ, hnext, hpcNoSet⟩ := hwait a h t k atPC
    obtain ⟨htNil, hfireProps⟩ := emit_from_dropProdSet_preserves_inFlag00 hnext hpcNoSet
    subst htNil
    cases events with
    | cons _ _ _ hfire hrest =>
      cases hrest
      obtain ⟨hcell, hpend'⟩ := hfireProps c.toMachine _ _ _ hfire
      have haNeR0 : a ≠ ring r0 := by
        intro haR; subst haR
        rcases hring0 with hready | hwaiting
        · rw [hready] at atPC; cases atPC
        · rw [hwaiting] at atPC; cases atPC
          cases hfire with
          | wait _ _ _ _ _ old hread hena =>
            simp only [Machine.count?, hflag] at hread
            have hold : old = 0 := Option.some.inj hread.symm
            subst hold; simp [Cmp.holds] at hena
      refine ⟨by rw [hcell, hflag], ?_, ?_, ?_, ?_⟩
      · intro q hEq; dsimp only at hEq
        by_cases hqa : prod r0 s00 q = a
        · subst hqa; rw [Function.update_self] at hEq
          cases q <;> (
            simp only [dropProdSetLaunch, true_or, or_true, ↓reduceIte] at hnext
            cases pc with
            | prodStore =>
              simp only [Next.emitGroup.injEq] at hnext
              rcases hnext with ⟨_, _, rfl⟩
              cases hEq
            | prodSet | prodStop | ring _ => simp at hnext)
        · rw [Function.update_of_ne hqa] at hEq; exact hnoSet q hEq
      · intro a' h' t' k' hpc'; dsimp only at hpc'
        by_cases ha' : a' = a
        · subst ha'; rw [Function.update_self] at hpc'; cases hpc'
        · rw [Function.update_of_ne ha'] at hpc'; exact hwait a' h' t' k' hpc'
      · intro o ho
        rcases hpend' o ho with ho' | hnew
        · exact hpend o ho'
        · exact hnew
      · exact hring0.imp (fun hr => by dsimp only; rw [Function.update_of_ne (Ne.symm haNeR0)]; exact hr)
          (fun hw => by dsimp only; rw [Function.update_of_ne (Ne.symm haNeR0)]; exact hw)
  | deliver outstanding bound counter ordered disjointSignal access free =>
    rename_i pre post o b old
    obtain ⟨r, h', htEq⟩ := hpend o (by rw [outstanding]; simp)
    have hcell : (w.put ((o.transfer.dst.zip (o.values.getD (o.transfer.src.map c.mem.cell))).foldl
        (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) c.mem)
        (redFlagAddr (toRank r) (segOf r ⟨h'.val, by omega⟩)) (.of .nat 1)).cell (inFlagAddr r0 s00) =
        c.mem.cell (inFlagAddr r0 s00) := by
      have hneRed : inFlagAddr r0 s00 ≠ redFlagAddr (toRank r) (segOf r ⟨h'.val, by omega⟩) := by
        intro h; exact (by decide : ("in_flag" : RegionName) ≠ "red_flag") (congrArg Addr.region h)
      rw [w.read_other _ _ _ _ hneRed]
      have hfold : ∀ (ps : List (Addr × MemCell)) (s : DistState),
          (∀ pv ∈ ps, pv.1 ≠ inFlagAddr r0 s00) →
          (ps.foldl (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) s).cell (inFlagAddr r0 s00) = s.cell (inFlagAddr r0 s00) := by
        intro ps; induction ps with
        | nil => intro s _; rfl
        | cons hd tl ih =>
          intro s hall
          rw [List.foldl_cons, ih _ (fun pv hpv => hall pv (List.mem_cons_of_mem _ hpv)),
            w.read_other _ _ _ _ (hall hd List.mem_cons_self).symm]
      apply hfold
      intro pv hpv heq
      have hmem : pv.1 ∈ o.transfer.dst := (List.of_mem_zip hpv).1
      rw [htEq, heq] at hmem
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with h | h <;> exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h.symm
    have hmemEq :
        (let data := o.values.getD (o.transfer.src.map c.mem.cell)
         let copied := (o.transfer.dst.zip data).foldl (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) c.mem
         match b.counter with
         | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
         | _ => copied).cell (inFlagAddr r0 s00) = .of .nat 0 := by
      rw [htEq] at bound
      simp only [flatRingTransfer, Option.some.injEq] at bound
      subst bound
      dsimp only [SignalOp.apply]
      rw [hcell, hflag]
    refine ⟨hmemEq, hnoSet, hwait, ?_, hring0⟩
    intro o' ho'
    exact hpend o' (by rw [outstanding]; simp [List.mem_append] at ho' ⊢; tauto)

private theorem dropProdSet_inv_run {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}
    {c final : Config RPC} {sched : Schedule}
    (hinv : DropProdSetInv w vals c) (hrun : Run (dropProdSetLaunch w vals) c sched final) :
    DropProdSetInv w vals final := by
  induction hrun with
  | nil _ => exact hinv
  | cons hs _ ih => exact ih (dropProdSet_inv_step hinv hs)

/-- **Must-fail negative control 3:** dropping `prodSetEmit` on `(0, segOf 0 0)` leaves
`inFlagAddr 0 (segOf 0 0) = 0` on every reachable state, so `ring 0` can never advance past
`s0WaitIn`, refuting `Completes` on every admissible initial state. -/
theorem dropProdSet_not_completes {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ} {init : DistState}
    (hcl : ClearedRingFlags init) (_henv : RepairedRingEnv init) :
    ¬ Completes (dropProdSetLaunch w vals) init := by
  rintro ⟨sched, final, hrun, hdone, _⟩
  have hinit : DropProdSetInv w vals ((dropProdSetLaunch w vals).initial init) := by
    refine ⟨hcl.inFlagZero r0 s00, ?_, ?_, ?_, ?_⟩
    · intro q; simp [Launch.initial, dropProdSetLaunch, K21RepairedRingLaunch.launch_start_prod]
    · intro a h t k hpc
      simp only [Launch.initial] at hpc
      cases hst : (dropProdSetLaunch w vals).start a <;> simp [hst] at hpc
    · intro o ho; simp [Launch.initial] at ho
    · exact Or.inl (by simp [Launch.initial, dropProdSetLaunch, K21RepairedRingLaunch.launch_start_ring])
  have hfin := dropProdSet_inv_run hinit hrun
  rcases hfin.2.2.2.2 with h1 | h2
  · rw [hdone.1 (ring r0)] at h1; cases h1
  · rw [hdone.1 (ring r0)] at h2; cases h2

/-! ## Axiom and trust-assumption verification -/

#axiomsClean dropWaitIn_not_drf
#axiomsClean dropWaitRed_not_drf
#axiomsClean dropProdSet_not_completes

/-- info: Trust assumptions used by dropWaitIn_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions dropWaitIn_not_drf
/-- info: Trust assumptions used by dropWaitRed_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions dropWaitRed_not_drf
/-- info: Trust assumptions used by dropProdSet_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions dropProdSet_not_completes

end

end VeriTile.Bench.T08.K21RepairedRingNegative
