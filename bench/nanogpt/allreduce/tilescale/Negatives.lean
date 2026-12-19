-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allreduce/example_multimem_allreduce.py:48-126
-- Licence: MIT
-- Changes: negative controls and model counterexamples for non-divisible `N % W ≠ 0` dropped tail, non-divisible `(N / W) % blockN ≠ 0` cross-rank overlap & W1 data race + OOB, missing pre/post host barriers, and GPU-scope sync on `multimem_st`
import bench.nanogpt.allreduce.tilescale.Correct

/-! Negative controls and model counterexamples for TileScale DDP gradient allreduce
(K-N.24, `#221`), grounded in `example_multimem_allreduce.py:48-126` and `Scale.Mem`:

1. **Non-divisible `N % W ≠ 0` dropped tail (`two_shot` & `two_shot_tma_copy`):**
   - `twoShot_nondiv_rank_dropped_tail` (parametric): whenever `0 < W`, `0 < blockN`,
     `blockN ∣ (N / W)`, and `N % W ≠ 0`, every index accessed by `two_shot` is
     `< W * (N / W) < N`, leaving tail elements `[W * (N / W), N)` unreduced and unwritten.
   - `twoShot_nondiv_rank_dropped_tail_run` (concrete S4 counterexample on the unmodified
     `twoShotLaunch` at `W = 2, N = 5, blockN = 2, numCtas = cdiv (5 / 2) 2 = 1`):
     proves that every run leaves `mcastAddr 0 4` unchanged (`= 1 ≠ 4`), a completing run
     exists (`Completes`), and `¬ ImplementsAll (twoShotLaunch G w) init (TwoShotPost G init)`.
2. **Non-divisible `(N / W) % blockN ≠ 0` cross-rank shard overlap, W1 `DataRace`
   (`¬ DRF`), and last-rank OOB (`two_shot` & `two_shot_tma_copy`):**
   - `twoShot_nondiv_block_overlap_and_oob` (parametric): whenever `2 ≤ W`, `0 < blockN`,
     `0 < N / W`, and `(N / W) % blockN ≠ 0`, rank 0's last CTA writes into rank 1's shard
     start (`N / W`) AND rank `W - 1`'s last CTA writes past `W * (N / W)` (`≥ N` when `W ∣ N`).
   - `twoShot_nondiv_block_dataRace` (concrete S4 counterexample on the unmodified
     `twoShotLaunch` at `W = 2, N = 6, blockN = 2, numCtas = cdiv (6 / 2) 2 = 2`):
     explicit run where rank 0 CTA 1's `multimem_st` plain store to `mcastAddr 0 3`
     races with rank 1 CTA 0's `multimem_ld_reduce` plain load from `mcastAddr 0 3`,
     proving `DataRace` and `¬ DRF`, plus OOB witness `twoShotOffset G 1 1 1 = 6 ≥ 6`.
   - `oneShot_nondiv_block_oob` (parametric): in `one_shot`, `N % blockN ≠ 0` causes the
     last CTA (`bx = cdiv N blockN - 1`) to access index `cdiv N blockN * blockN - 1 ≥ N`.
3. **Missing post-launch barrier, GPU-scope sync (`multimem_st`), and missing pre-launch
   host barrier (`multimem_ld_reduce`):**
   - `multimemSt_noBarrier_dataRace_and_stale` (missing post-launch barrier after `multimem_st`).
   - `multimemSt_gpuScope_dataRace` (`T.st("gpu", "release")` + `T.wait_eq("gpu", "acquire")`
     creates no cross-rank `SyncEdge` under `Scale.Mem`, leaving a W1 `DataRace` even when
     rank 0 finishes completely before rank 1 waits).
   - `multimemLdReduce_noPreBarrier_dataRace` (missing pre-launch host barrier before
     `multimem_ld_reduce`).

Zero `open private`, zero staging imports, zero `CountingEdge`s, `#print_trust_assumptions: none`. -/

namespace VeriTile.Bench.NanoGPT.AllReduceTileScale
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open scoped BigOperators

noncomputable section

/-! ## Shared HB-refutation and explicit step helpers -/

private theorem directHB_preserves_program {P : Type} {l : Launch P} {h : History} {p : Addr}
    (hNoRoster : ∀ c, l.roster c = none)
    (hNoDeliv : ∀ (k : Nat) (o : Occurrence), h[k]? = some o →
      ∀ (a : Agent) (tr : Transfer) (s : Nat), o ≠ .delivered a tr s)
    (hNoAdd : ∀ (k : Nat) (o : Occurrence), h[k]? = some o →
      ∀ (a : Agent) (ev : Event) (b : Bump),
      o.event? = some (a, ev) → ev.bump? = some b → b.op ≠ .add)
    (hNoCrossSync : ∀ (i j : Nat) (x y : Occurrence) (a₁ : Agent) (e₁ : Event)
      (a₂ : Agent) (e₂ : Event),
      h[i]? = some x → h[j]? = some y →
      x.event? = some (a₁, e₁) → y.event? = some (a₂, e₂) →
      x.program? ≠ y.program? → ¬ SyncEdge l.reach p (a₁, e₁) (a₂, e₂))
    {i j : Nat} (edge : DirectHB l h p i j) :
    ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ x.program? = y.program? := by
  rcases edge with ⟨x, y, hx, hy, _, po | round | delivery | sync | count | m6 | quiet⟩
  · obtain ⟨a, h1, h2⟩ := po
    exact ⟨x, y, hx, hy, h1.trans h2.symm⟩
  · obtain ⟨c, _, _, _, _, _, _, _, hros, _⟩ := round
    rw [hNoRoster c] at hros; cases hros
  · obtain ⟨a, tr, _, hdel⟩ := delivery
    exact (hNoDeliv _ _ hy a tr i hdel).elim
  · obtain ⟨a₁, a₂, _, _, he₁, he₂, _, _, hs⟩ := sync
    by_cases hsame : x.program? = y.program?
    · exact ⟨x, y, hx, hy, hsame⟩
    · exact (hNoCrossSync i j x y a₁.1 a₁.2 a₂.1 a₂.2 hx hy he₁ he₂ hsame hs).elim
  · obtain ⟨a, ev, _, c, amt, m, _, _, _, _, hsrc, hbump, _⟩ := count
    obtain ⟨o, ho, hev⟩ := Option.bind_eq_some_iff.mp hsrc
    exact (hNoAdd _ o ho a ev _ hev hbump rfl).elim
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := m6
    exact (hNoDeliv _ _ hdel _ _ _ rfl).elim
  · obtain ⟨_, _, _, hdel⟩ := quiet.delivered
    exact (hNoDeliv _ _ hdel _ _ _ rfl).elim

private theorem no_cross_program_hb {P : Type} {l : Launch P} {h : History} {p : Addr}
    (hNoRoster : ∀ c, l.roster c = none)
    (hNoDeliv : ∀ (k : Nat) (o : Occurrence), h[k]? = some o →
      ∀ (a : Agent) (tr : Transfer) (s : Nat), o ≠ .delivered a tr s)
    (hNoAdd : ∀ (k : Nat) (o : Occurrence), h[k]? = some o →
      ∀ (a : Agent) (ev : Event) (b : Bump),
      o.event? = some (a, ev) → ev.bump? = some b → b.op ≠ .add)
    (hNoCrossSync : ∀ (i j : Nat) (x y : Occurrence) (a₁ : Agent) (e₁ : Event)
      (a₂ : Agent) (e₂ : Event),
      h[i]? = some x → h[j]? = some y →
      x.event? = some (a₁, e₁) → y.event? = some (a₂, e₂) →
      x.program? ≠ y.program? → ¬ SyncEdge l.reach p (a₁, e₁) (a₂, e₂))
    {i j : Nat} {x y : Occurrence}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hne : x.program? ≠ y.program?) :
    ¬ HB l h p i j := by
  intro path
  suffices hs : ∀ {u v}, HB l h p u v →
      ∀ ox oy, h[u]? = some ox → h[v]? = some oy → ox.program? = oy.program? from
    hne (hs path x y hx hy)
  intro u v hpath
  induction hpath with
  | single edge =>
    intro ox oy hox hoy
    obtain ⟨x', y', hx', hy', heq⟩ := directHB_preserves_program hNoRoster hNoDeliv hNoAdd hNoCrossSync edge
    rw [hox] at hx'; cases hx'
    rw [hoy] at hy'; cases hy'
    exact heq
  | tail prev edge ih =>
    intro ox oz hox hoz
    obtain ⟨y', z', hy', hz', heq⟩ := directHB_preserves_program hNoRoster hNoDeliv hNoAdd hNoCrossSync edge
    rw [hoz] at hz'; cases hz'
    exact (ih ox y' hox hy').trans heq

private def segCfg {P : Type} (l : Launch P) (c : Config P) (a : Agent) (pc : P) : Config P :=
  { mem := c.mem
    history := c.history ++ [.segment a ∅ ∅]
    pending := c.pending
    pc := Function.update c.pc a ((l.program a).next pc c.mem).cursor }

private def loadCfg {P : Type} (c : Config P) (a : Agent) (p : Addr)
    (k : List (Option MemCell) → P) : Config P :=
  { mem := c.mem
    history := c.history ++ [.issued a ⟨a, .access .load p .plain, .noValue⟩]
    pending := c.pending
    pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) }

private def storeCfg {P : Type} (l : Launch P) (c : Config P) (a : Agent) (p : Addr)
    (m : Dist.Mode) (v : MemCell) (k : List (Option MemCell) → P) : Config P :=
  { mem := l.cells.put c.mem p v
    history := c.history ++ [.issued a ⟨a, .access .store p m, .store v⟩]
    pending := c.pending
    pc := Function.update c.pc a (some (.ready (k [none]))) }

private def waitCfg {P : Type} (c : Config P) (a : Agent) (p : Addr) (val : Nat)
    (m : Dist.Mode) (k : List (Option MemCell) → P) : Config P :=
  { mem := c.mem
    history := c.history ++ [.issued a ⟨a, .wait (.word p) .eq val m, .noValue⟩]
    pending := c.pending
    pc := Function.update c.pc a (some (.ready (k [some (.of .nat val)]))) }

private theorem noInit_nil : NoInitiates [] := by simp [NoInitiates]

private theorem noInit_seg {h : History} (hh : NoInitiates h) (a : Agent) :
    NoInitiates (h ++ [.segment a ∅ ∅]) := by
  intro x hx b t hev
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · exact hh x hx b t hev
  · simp [Occurrence.event?] at hev

private theorem noInit_access {h : History} (hh : NoInitiates h)
    (a : Agent) (k : AccessKind) (p : Addr) (m : Dist.Mode) (v : AccessValue) :
    NoInitiates (h ++ [.issued a ⟨a, .access k p m, v⟩]) := by
  intro x hx b t hev
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · exact hh x hx b t hev
  · simp [Occurrence.event?] at hev

private theorem noInit_wait {h : History} (hh : NoInitiates h)
    (a : Agent) (p : Addr) (val : Nat) (m : Dist.Mode) :
    NoInitiates (h ++ [.issued a ⟨a, .wait (.word p) .eq val m, .noValue⟩]) := by
  intro x hx b t hev
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · exact hh x hx b t hev
  · simp [Occurrence.event?] at hev

private theorem mk_idle_seg_step {P : Type} {l : Launch P} {c : Config P} {a : Agent} {pc : P}
    (hpc : c.pc a = some (.ready pc))
    (hseg : (l.program a).segment pc = idleSegment a) :
    step l c (.agent a) (segCfg l c a pc) :=
  step.segment (seg := idleSegment a) hpc hseg.symm rfl (by simp [idleSegment]) rfl

private theorem mk_plain_load_step {P : Type} {l : Launch P} {c : Config P}
    {a : Agent} {p : Addr} {k : List (Option MemCell) → P}
    (hpc : c.pc a = some (.waiting ⟨a, .access .load p .plain, .noValue⟩ [] k))
    (hacc : AccessibleAt l.symm a p)
    (hpend : c.pending = [])
    (hno : NoInitiates c.history) :
    step l c (.agent a) (loadCfg c a p k) := by
  refine step.fire hpc (fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self a)
    (FireGroup.cons ?_ ?_ ?_ (Fire.load _ _ _) (FireGroup.nil _))
  · intro _ q _ hm; simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨_, rfl, _⟩; exact hacc
  · intro _ q _ _; exact not_inFlight_of_noInitiates hno q
  · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
      (change old ∈ c.pending at hold; rw [hpend] at hold; simp at hold)

private theorem mk_store_step {P : Type} {l : Launch P} {c : Config P}
    {a : Agent} {p : Addr} {m : Dist.Mode} {v : MemCell} {k : List (Option MemCell) → P}
    (hpc : c.pc a = some (.waiting ⟨a, .access .store p m, .store v⟩ [] k))
    (hacc : AccessibleAt l.symm a p)
    (hpend : c.pending = [])
    (hno : NoInitiates c.history) :
    step l c (.agent a) (storeCfg l c a p m v k) := by
  refine step.fire hpc (fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self a)
    (FireGroup.cons ?_ ?_ ?_ (Fire.store _ _ _ _) (FireGroup.nil _))
  · intro _ q _ hm; simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨_, rfl, _⟩; exact hacc
  · intro _ q _ _; exact not_inFlight_of_noInitiates hno q
  · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
      (change old ∈ c.pending at hold; rw [hpend] at hold; simp at hold)

private theorem mk_wait_eq_step {P : Type} {l : Launch P} {c : Config P}
    {a : Agent} {p : Addr} {val : Nat} {m : Dist.Mode} {k : List (Option MemCell) → P}
    (hpc : c.pc a = some (.waiting ⟨a, .wait (.word p) .eq val m, .noValue⟩ [] k))
    (hacc : AccessibleAt l.symm a p)
    (hval : c.mem.cell p = .of .nat val)
    (hpend : c.pending = [])
    (hno : NoInitiates c.history) :
    step l c (.agent a) (waitCfg c a p val m k) := by
  refine step.fire hpc (fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self a)
    (FireGroup.cons ?_ ?_ ?_
      (Fire.wait (s := ⟨c.mem, c.history, c.pending⟩) a (.word p) .eq val m val
        (by simp [Machine.count?, hval, MemCell.readAs_of_same])
        (by simp [Cmp.holds]))
      (FireGroup.nil _))
  · intro _ q _ hm; simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨_, rfl, _⟩; exact hacc
  · intro _ q _ _; exact not_inFlight_of_noInitiates hno q
  · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
      (change old ∈ c.pending at hold; rw [hpend] at hold; simp at hold)

/-! ## Finding / Negative Control 1: `two_shot` & `two_shot_tma_copy` non-divisible `N % W ≠ 0` dropped tail -/

/-- Parametric arithmetic proof: in `multimem_allreduce_two_shot_kernel` (and
`two_shot_tma_copy_kernel`), `N_per_rank = N // num_ranks` causes every rank/CTA/lane
access to stay strictly below `W * (N / W)`. Whenever `N % W ≠ 0` and `blockN ∣ (N / W)`
(so `numCtas = cdiv (N / W) blockN = (N / W) / blockN`), every tail element
`e ∈ [W * (N / W), N)` is silently dropped (never reduced or written back). -/
theorem twoShot_nondiv_rank_dropped_tail (G : Geom)
    (hRem : G.nElems % G.W ≠ 0)
    (hdvdB : G.blockN ∣ (G.nElems / G.W))
    (hCtas : G.numCtas = cdiv (G.nElems / G.W) G.blockN) :
    G.W * (G.nElems / G.W) < G.nElems ∧
    ∀ r < G.W, ∀ bx < G.numCtas, ∀ j < G.blockN,
      twoShotOffset G r bx j < G.W * (G.nElems / G.W) ∧
      twoShotOffset G r bx j ≠ G.W * (G.nElems / G.W) := by
  have hTailLt : G.W * (G.nElems / G.W) < G.nElems := by
    have hdm := Nat.div_add_mod G.nElems G.W
    omega
  have hcb : G.numCtas * G.blockN = G.nElems / G.W := by
    rw [hCtas, cdiv_eq_div_of_dvd G.hBlock hdvdB, Nat.div_mul_cancel hdvdB]
  refine ⟨hTailLt, fun r hr bx hbx j hj => ?_⟩
  unfold twoShotOffset
  have h1 : (bx + 1) * G.blockN ≤ G.numCtas * G.blockN := Nat.mul_le_mul_right G.blockN hbx
  have hin : bx * G.blockN + j < G.nElems / G.W := by nlinarith
  have h2 : (r + 1) * (G.nElems / G.W) ≤ G.W * (G.nElems / G.W) :=
    Nat.mul_le_mul_right (G.nElems / G.W) hr
  have hlt : r * (G.nElems / G.W) + bx * G.blockN + j < G.W * (G.nElems / G.W) := by nlinarith
  exact ⟨hlt, Nat.ne_of_lt hlt⟩

/-- Geometry for concrete dropped-tail counterexample: `W = 2, N = 5, blockN = 2`,
so `N_per_rank = 5 / 2 = 2` and `numCtas = cdiv 2 2 = 1`; tail index `4` is dropped. -/
def droppedTailGeom : Geom where
  W := 2
  numCtas := 1
  blockN := 2
  nElems := 5
  hW := by omega
  hCtas := by omega
  hBlock := by omega
  hN := by omega

/-- Concrete two-rank initial state with rank 0 = `1` and rank 1 = `3` on every `mcast_buf` cell
(so expected allreduce sum is `4`, DDP mean is `2`). -/
def twoRankInit (W : Nat) : DistState where
  numRanks := W
  cell p :=
    if p.region = mcastReg then
      if p.space = .global 0 then MemCell.real 1 else MemCell.real 3
    else MemCell.of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Concrete zero-initialized two-rank state for barrier negative controls. -/
def zeroTwoRankInit : DistState where
  numRanks := 2
  cell _ := MemCell.real 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Concrete zero-nat two-rank state for GPU-scope flag negative control. -/
def zeroNatTwoRankInit : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Concrete S4 counterexample on the **unmodified** `twoShotLaunch droppedTailGeom w`
(`W = 2, N = 5, blockN = 2, numCtas = 1`, `N % W = 1 ≠ 0`):
1. Every reachable configuration leaves the tail element `mcastAddr 0 4` untouched (`= 1`).
2. `twoShotLaunch droppedTailGeom w` completes (`Completes`), yet every completing run
   violates `TwoShotPost` (`1 ≠ 4`), so `¬ ImplementsAll`. -/
theorem twoShot_nondiv_rank_dropped_tail_run (w : CellWrites) :
    let G := droppedTailGeom
    let init := twoRankInit 2
    G.numCtas = cdiv (G.nElems / G.W) G.blockN ∧
    Completes (twoShotLaunch G w) init ∧
    (∀ sched f, Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f →
      f.mem.cell (mcastAddr 0 4) = MemCell.real 1 ∧
      f.mem.cell (mcastAddr 0 4) ≠
        MemCell.real (∑ p : Fin G.W, mcastTensor G.W G.nElems init p ⟨4, by decide⟩)) ∧
    ¬ ImplementsAll (twoShotLaunch G w) init (TwoShotPost G init) := by
  intro G init
  let G4 : Geom := ⟨2, 1, 2, 4, by omega, by omega, by omega, by omega⟩
  have hV4 : TwoShotValid G4 := ⟨by decide, by decide, by decide⟩
  have hStepEq : ∀ a pc, twoShotStep G a pc = twoShotStep G4 a pc := by
    intro a pc
    cases pc <;> simp [twoShotStep, twoShotOffset, G, droppedTailGeom, G4]
  have hStartEq : twoShotStart G = twoShotStart G4 := by
    funext a
    cases a with
    | cta c =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => rfl
        | cons x xs => cases xs <;> simp [twoShotStart, G, droppedTailGeom, G4]
    | _ => rfl
  have hLaunchEq : twoShotLaunch G w = twoShotLaunch G4 w := by
    unfold twoShotLaunch
    rw [hStartEq]
    congr 1
    funext a
    congr 1
    funext pc _
    exact hStepEq a pc
  have hComp : Completes (twoShotLaunch G w) init := by
    rw [hLaunchEq]
    exact twoShot_completes G4 hV4 w init
  have hTailPres : ∀ sched f, Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f →
      f.mem.cell (mcastAddr 0 4) = MemCell.real 1 := by
    intro sched f run
    rw [hLaunchEq] at run
    have hfr := twoShot_frame_reachable G4 hV4 w init run (mcastAddr 0 4) (fun q e heq => by
      have hoff := (mcastAddr_inj heq).2
      have := e.isLt
      dsimp only [G4] at this
      omega)
    simpa [init, twoRankInit, mcastAddr, mcastReg] using hfr
  have hSum4 : (∑ p : Fin G.W, mcastTensor G.W G.nElems init p ⟨4, by decide⟩) = 4 := by
    change (∑ p : Fin 2, mcastTensor 2 5 init p ⟨4, by decide⟩) = 4
    rw [Fin.sum_univ_two]
    simp [mcastTensor, init, twoRankInit, mcastAddr, mcastReg, cellReal]
    norm_num
  have h1ne4 : MemCell.real 1 ≠ MemCell.real 4 := by
    intro h
    have := congrArg cellReal h
    norm_num at this
  refine ⟨by decide, hComp, fun sched f run => ⟨hTailPres sched f run, ?_⟩, fun himp => ?_⟩
  · rw [hTailPres sched f run, hSum4]
    exact h1ne4
  · obtain ⟨sched, final, run, comp, _⟩ := hComp
    have hpost := (himp.2 sched final run comp).1 ⟨0, by decide⟩ ⟨4, by decide⟩
    have hcell := hpost.1
    rw [hTailPres sched final run, hSum4] at hcell
    exact h1ne4 hcell

/-! ## Finding / Negative Control 2: `two_shot` & `two_shot_tma_copy` non-divisible `(N / W) % blockN ≠ 0` cross-rank overlap, W1 `DataRace`, and OOB -/

private theorem cdiv_eq_div_add_one {a b : Nat} (hb : 0 < b) (hrem : a % b ≠ 0) :
    cdiv a b = a / b + 1 := by
  unfold cdiv
  have hdm := Nat.div_add_mod a b
  have hpos : 0 < a % b := Nat.pos_of_ne_zero hrem
  have hlt : a % b < b := Nat.mod_lt _ hb
  have hmul : b * (a / b + 1) = b * (a / b) + b := by ring
  have hsplit : a + b - 1 = b * (a / b + 1) + (a % b - 1) := by omega
  have hltSub : a % b - 1 < b := by omega
  rw [hsplit, Nat.mul_add_div hb, Nat.div_eq_of_lt hltSub, Nat.add_zero]

/-- Parametric arithmetic proof: in `multimem_allreduce_two_shot_kernel` (and
`two_shot_tma_copy_kernel`), when `W ≥ 2`, `0 < N / W`, and `(N / W) % blockN ≠ 0`,
`numCtas = cdiv (N / W) blockN` causes:
1. Rank 0's last CTA (`bx = numCtas - 1`) to write past `N / W` into rank 1's shard start
   (`twoShotOffset G 0 (numCtas - 1) ((N / W) % blockN) = N / W = twoShotOffset G 1 0 0`),
   creating an unsynchronized cross-rank shard overlap; AND
2. Rank `W - 1`'s last CTA (`bx = numCtas - 1`, lane `blockN - 1`) to write at index
   `≥ W * (N / W)` (strictly OOB `≥ N` whenever `W ∣ N`). -/
theorem twoShot_nondiv_block_overlap_and_oob (G : Geom)
    (hW2 : 2 ≤ G.W)
    (_hnprPos : 0 < G.nElems / G.W)
    (hRem : (G.nElems / G.W) % G.blockN ≠ 0)
    (hCtas : G.numCtas = cdiv (G.nElems / G.W) G.blockN) :
    let npr := G.nElems / G.W
    let bxLast := G.numCtas - 1
    let jOv := npr % G.blockN
    bxLast < G.numCtas ∧ jOv < G.blockN ∧
    twoShotOffset G 0 bxLast jOv = npr ∧
    twoShotOffset G 1 0 0 = npr ∧
    G.W * npr ≤ twoShotOffset G (G.W - 1) bxLast (G.blockN - 1) ∧
    (G.W ∣ G.nElems → G.nElems ≤ twoShotOffset G (G.W - 1) bxLast (G.blockN - 1)) := by
  intro npr bxLast jOv
  have hB := G.hBlock
  have hCtasEq : G.numCtas = npr / G.blockN + 1 :=
    hCtas.trans (cdiv_eq_div_add_one hB hRem)
  have hbxLast : bxLast = npr / G.blockN := by
    change G.numCtas - 1 = npr / G.blockN
    rw [hCtasEq]
    exact Nat.add_sub_cancel _ 1
  have hdm : G.blockN * (npr / G.blockN) + npr % G.blockN = npr := Nat.div_add_mod npr G.blockN
  have hremPos : 0 < npr % G.blockN := Nat.pos_of_ne_zero hRem
  have hremLt : npr % G.blockN < G.blockN := Nat.mod_lt _ hB
  have h0 : twoShotOffset G 0 bxLast jOv = npr := by
    unfold twoShotOffset
    rw [hbxLast]
    have hcomm : (npr / G.blockN) * G.blockN = G.blockN * (npr / G.blockN) := Nat.mul_comm _ _
    dsimp only [npr, jOv] at hdm hcomm ⊢
    omega
  have h1 : twoShotOffset G 1 0 0 = npr := by
    unfold twoShotOffset; simp [npr]
  have hOob : G.W * npr ≤ twoShotOffset G (G.W - 1) bxLast (G.blockN - 1) := by
    unfold twoShotOffset
    rw [hbxLast]
    have hcomm : (npr / G.blockN) * G.blockN = G.blockN * (npr / G.blockN) := Nat.mul_comm _ _
    have hWmul : G.W * npr = (G.W - 1) * npr + npr := by
      have : G.W = (G.W - 1) + 1 := by omega
      conv_lhs => rw [this]
      ring
    dsimp only [npr] at hdm hcomm hremLt hremPos hWmul ⊢
    omega
  refine ⟨by omega, hremLt, h0, h1, hOob, fun hdvd => ?_⟩
  have hWN : G.W * npr = G.nElems := Nat.mul_div_cancel' hdvd
  omega

/-- Parametric arithmetic OOB check for `one_shot`: when `N % blockN ≠ 0`, `T.ceildiv(N, blockN)`
makes the last CTA access index `cdiv N blockN * blockN - 1 ≥ N` (explaining `main():167`'s
`assert args.N % args.block_n == 0`). -/
theorem oneShot_nondiv_block_oob (G : Geom)
    (hRem : G.nElems % G.blockN ≠ 0)
    (hCtas : G.numCtas = cdiv G.nElems G.blockN) :
    let bxLast := G.numCtas - 1
    bxLast < G.numCtas ∧ G.nElems ≤ oneShotOffset G bxLast (G.blockN - 1) := by
  intro bxLast
  have hB := G.hBlock
  have hCtasEq : G.numCtas = G.nElems / G.blockN + 1 :=
    hCtas.trans (cdiv_eq_div_add_one hB hRem)
  have hbxLast : bxLast = G.nElems / G.blockN := by
    change G.numCtas - 1 = G.nElems / G.blockN
    rw [hCtasEq]
    exact Nat.add_sub_cancel _ 1
  have hdm := Nat.div_add_mod G.nElems G.blockN
  have hremLt : G.nElems % G.blockN < G.blockN := Nat.mod_lt _ hB
  refine ⟨by omega, ?_⟩
  unfold oneShotOffset; rw [hbxLast]
  have hcomm : (G.nElems / G.blockN) * G.blockN = G.blockN * (G.nElems / G.blockN) := Nat.mul_comm _ _
  omega

/-- Geometry for concrete cross-rank overlap + OOB counterexample:
`W = 2, N = 6, blockN = 2`, so `N_per_rank = 6 / 2 = 3`, `numCtas = cdiv 3 2 = 2`.
Rank 0 CTA 1 accesses `[2, 4)` (including index `3`) while Rank 1 CTA 0 accesses `[3, 5)`
(including index `3`), and Rank 1 CTA 1 accesses `[5, 7)` (index `6 ≥ 6` OOB!). -/
def overlapGeom : Geom where
  W := 2
  numCtas := 2
  blockN := 2
  nElems := 6
  hW := by omega
  hCtas := by omega
  hBlock := by omega
  hN := by omega

/-- Concrete S4 model counterexample on the **unmodified** `twoShotLaunch overlapGeom w`
(`W = 2, N = 6, blockN = 2, numCtas = 2`, `(N / W) % blockN = 1 ≠ 0`):
Exhibits an explicit run where rank 0 CTA 1 (`ctaAgent 0 1`) executes `multimem_st`
(W1 plain store) to `mcastAddr 0 3` and rank 1 CTA 0 (`ctaAgent 1 0`) executes
`multimem_ld_reduce` (W1 plain load) from `mcastAddr 0 3`, proving `DataRace` and `¬ DRF`,
alongside the last-rank OOB witness `twoShotOffset overlapGeom 1 1 1 = 6 ≥ 6`. -/
theorem twoShot_nondiv_block_dataRace (w : CellWrites) (init : DistState) :
    let G := overlapGeom
    G.numCtas = cdiv (G.nElems / G.W) G.blockN ∧
    twoShotOffset G 0 1 1 = 3 ∧
    twoShotOffset G 1 0 0 = 3 ∧
    G.nElems ≤ twoShotOffset G 1 1 1 ∧
    (∃ sched f, Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f ∧
      DataRace (twoShotLaunch G w) f.history) ∧
    ¬ DRF (twoShotLaunch G w) init := by
  intro G
  let l := twoShotLaunch G w
  let a0 : Agent := ctaAgent 0 1
  let a1 : Agent := ctaAgent 1 0
  have hneAgents : a0 ≠ a1 := by intro h; have := (ctaAgent_inj h).1; omega
  have haccM : ∀ a q e, AccessibleAt l.symm a (mcastAddr q e) := fun a q e => by
    simp [AccessibleAt, Accessible, l, twoShotLaunch, isSymm, mcastAddr, mcastReg]
  let c0 := l.initial init
  have hpc0_a0 : c0.pc a0 = some (.ready (.ldReduce 0 1 0 0 0)) := by
    simp [c0, Launch.initial, l, twoShotLaunch, twoShotStart, a0, ctaAgent, G, overlapGeom]
  have hpc0_a1 : c0.pc a1 = some (.ready (.ldReduce 1 0 0 0 0)) := by
    simp [c0, Launch.initial, l, twoShotLaunch, twoShotStart, a1, ctaAgent, G, overlapGeom]
  let kL00 : List (Option MemCell) → TwoShotPC := fun vs =>
    let acc' := match vs with | [some v] => (0 : ℝ) + cellReal v | _ => 0
    if 0 + 1 < G.W then .ldReduce 0 1 0 1 acc' else .mmStore 0 1 0 0 acc'
  let v00 : ℝ := 0 + cellReal (c0.mem.cell (mcastAddr 0 2))
  let kL01 : List (Option MemCell) → TwoShotPC := fun vs =>
    let acc' := match vs with | [some v] => v00 + cellReal v | _ => v00
    if 1 + 1 < G.W then .ldReduce 0 1 0 2 acc' else .mmStore 0 1 0 0 acc'
  let v0 : ℝ := v00 + cellReal (c0.mem.cell (mcastAddr 1 2))
  let kS00 : List (Option MemCell) → TwoShotPC := fun _ =>
    if 0 + 1 < G.W then .mmStore 0 1 0 1 v0 else if 0 + 1 < G.blockN then .ldReduce 0 1 1 0 0 else .done
  let kS01 : List (Option MemCell) → TwoShotPC := fun _ =>
    if 1 + 1 < G.W then .mmStore 0 1 0 2 v0 else if 0 + 1 < G.blockN then .ldReduce 0 1 1 0 0 else .done
  let c1 := segCfg l c0 a0 (.ldReduce 0 1 0 0 0)
  have hno1 : NoInitiates c1.history := noInit_seg noInit_nil a0
  have hs1 : step l c0 (.agent a0) c1 := mk_idle_seg_step hpc0_a0 rfl
  let c2 := loadCfg c1 a0 (mcastAddr 0 2) kL00
  have hno2 : NoInitiates c2.history := noInit_access hno1 a0 .load (mcastAddr 0 2) .plain .noValue
  have hs2 : step l c1 (.agent a0) c2 := mk_plain_load_step
    (by simp [c1, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kL00]; rfl)
    (haccM a0 0 2) rfl hno1
  let c3 := segCfg l c2 a0 (.ldReduce 0 1 0 1 v00)
  have hno3 : NoInitiates c3.history := noInit_seg hno2 a0
  have hs3 : step l c2 (.agent a0) c3 := mk_idle_seg_step
    (by simp [c2, loadCfg, Function.update_self, kL00, G, overlapGeom, v00, c1, segCfg]) rfl
  let c4 := loadCfg c3 a0 (mcastAddr 1 2) kL01
  have hno4 : NoInitiates c4.history := noInit_access hno3 a0 .load (mcastAddr 1 2) .plain .noValue
  have hs4 : step l c3 (.agent a0) c4 := mk_plain_load_step
    (by simp [c3, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kL01]; rfl)
    (haccM a0 1 2) rfl hno3
  let c5 := segCfg l c4 a0 (.mmStore 0 1 0 0 v0)
  have hno5 : NoInitiates c5.history := noInit_seg hno4 a0
  have hs5 : step l c4 (.agent a0) c5 := mk_idle_seg_step
    (by simp [c4, loadCfg, Function.update_self, kL01, G, overlapGeom, v0, c3, c2, c1, segCfg]) rfl
  let c6 := storeCfg l c5 a0 (mcastAddr 0 2) .plain (MemCell.real v0) kS00
  have hno6 : NoInitiates c6.history := noInit_access hno5 a0 .store (mcastAddr 0 2) .plain (.store (MemCell.real v0))
  have hs6 : step l c5 (.agent a0) c6 := mk_store_step
    (by simp [c5, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kS00])
    (haccM a0 0 2) rfl hno5
  let c7 := segCfg l c6 a0 (.mmStore 0 1 0 1 v0)
  have hno7 : NoInitiates c7.history := noInit_seg hno6 a0
  have hs7 : step l c6 (.agent a0) c7 := mk_idle_seg_step
    (by simp [c6, storeCfg, Function.update_self, kS00, G, overlapGeom]) rfl
  let c8 := storeCfg l c7 a0 (mcastAddr 1 2) .plain (MemCell.real v0) kS01
  have hno8 : NoInitiates c8.history := noInit_access hno7 a0 .store (mcastAddr 1 2) .plain (.store (MemCell.real v0))
  have hs8 : step l c7 (.agent a0) c8 := mk_store_step
    (by simp [c7, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kS01])
    (haccM a0 1 2) rfl hno7
  let kL10 : List (Option MemCell) → TwoShotPC := fun vs =>
    let acc' := match vs with | [some v] => (0 : ℝ) + cellReal v | _ => 0
    if 0 + 1 < G.W then .ldReduce 0 1 1 1 acc' else .mmStore 0 1 1 0 acc'
  let v10 : ℝ := 0 + cellReal (c8.mem.cell (mcastAddr 0 3))
  let kL11 : List (Option MemCell) → TwoShotPC := fun vs =>
    let acc' := match vs with | [some v] => v10 + cellReal v | _ => v10
    if 1 + 1 < G.W then .ldReduce 0 1 1 2 acc' else .mmStore 0 1 1 0 acc'
  let v1 : ℝ := v10 + cellReal (c8.mem.cell (mcastAddr 1 3))
  let kS10 : List (Option MemCell) → TwoShotPC := fun _ =>
    if 0 + 1 < G.W then .mmStore 0 1 1 1 v1 else if 1 + 1 < G.blockN then .ldReduce 0 1 2 0 0 else .done
  let kA1 : List (Option MemCell) → TwoShotPC := fun vs =>
    let acc' := match vs with | [some v] => (0 : ℝ) + cellReal v | _ => 0
    if 0 + 1 < G.W then .ldReduce 1 0 0 1 acc' else .mmStore 1 0 0 0 acc'
  let c9 := segCfg l c8 a0 (.ldReduce 0 1 1 0 0)
  have hno9 : NoInitiates c9.history := noInit_seg hno8 a0
  have hs9 : step l c8 (.agent a0) c9 := mk_idle_seg_step
    (by simp [c8, storeCfg, Function.update_self, kS01, G, overlapGeom]) rfl
  let c10 := loadCfg c9 a0 (mcastAddr 0 3) kL10
  have hno10 : NoInitiates c10.history := noInit_access hno9 a0 .load (mcastAddr 0 3) .plain .noValue
  have hs10 : step l c9 (.agent a0) c10 := mk_plain_load_step
    (by simp [c9, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kL10]; rfl)
    (haccM a0 0 3) rfl hno9
  let c11 := segCfg l c10 a0 (.ldReduce 0 1 1 1 v10)
  have hno11 : NoInitiates c11.history := noInit_seg hno10 a0
  have hs11 : step l c10 (.agent a0) c11 := mk_idle_seg_step
    (by simp [c10, loadCfg, Function.update_self, kL10, G, overlapGeom, v10, c9, segCfg]) rfl
  let c12 := loadCfg c11 a0 (mcastAddr 1 3) kL11
  have hno12 : NoInitiates c12.history := noInit_access hno11 a0 .load (mcastAddr 1 3) .plain .noValue
  have hs12 : step l c11 (.agent a0) c12 := mk_plain_load_step
    (by simp [c11, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kL11]; rfl)
    (haccM a0 1 3) rfl hno11
  let c13 := segCfg l c12 a0 (.mmStore 0 1 1 0 v1)
  have hno13 : NoInitiates c13.history := noInit_seg hno12 a0
  have hs13 : step l c12 (.agent a0) c13 := mk_idle_seg_step
    (by simp [c12, loadCfg, Function.update_self, kL11, G, overlapGeom, v1, c11, c10, c9, segCfg]) rfl
  let c14 := storeCfg l c13 a0 (mcastAddr 0 3) .plain (MemCell.real v1) kS10
  have hno14 : NoInitiates c14.history := noInit_access hno13 a0 .store (mcastAddr 0 3) .plain (.store (MemCell.real v1))
  have hs14 : step l c13 (.agent a0) c14 := mk_store_step
    (by simp [c13, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kS10])
    (haccM a0 0 3) rfl hno13
  let c15 := segCfg l c14 a1 (.ldReduce 1 0 0 0 0)
  have hno15 : NoInitiates c15.history := noInit_seg hno14 a1
  have hs15 : step l c14 (.agent a1) c15 := mk_idle_seg_step
    (by simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg,
      Function.update_of_ne hneAgents.symm, hpc0_a1]) rfl
  let c16 := loadCfg c15 a1 (mcastAddr 0 3) kA1
  have hs16 : step l c15 (.agent a1) c16 := mk_plain_load_step
    (by simp [c15, segCfg, Function.update_self, l, twoShotLaunch, twoShotStep, twoShotOffset, Next.cursor, G, overlapGeom, kA1]; rfl)
    (haccM a1 0 3) rfl hno15
  let run : Run l c0 _ c16 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.cons hs7 (.cons hs8
    (.cons hs9 (.cons hs10 (.cons hs11 (.cons hs12 (.cons hs13 (.cons hs14 (.cons hs15 (.cons hs16
      (.nil _))))))))))))))))
  let xOcc : Occurrence := .issued a0 ⟨a0, .access .store (mcastAddr 0 3) .plain, .store (MemCell.real v1)⟩
  let yOcc : Occurrence := .issued a1 ⟨a1, .access .load (mcastAddr 0 3) .plain, .noValue⟩
  have hx13 : c16.history[13]? = some xOcc := by
    simp [c16, c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
      segCfg, loadCfg, storeCfg, c0, Launch.initial, xOcc]
  have hy15 : c16.history[15]? = some yOcc := by
    simp [c16, c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
      segCfg, loadCfg, storeCfg, c0, Launch.initial, yOcc]
  have hrace : DataRace l c16.history := by
    refine ⟨13, 15, xOcc, yOcc, mcastAddr 0 3, .store, .load, .plain, .plain, by decide,
      hx13, hy15,
      by simp [xOcc, Occurrence.access, Event.accesses],
      by simp [yOcc, Occurrence.access, Event.accesses],
      by simp [AccessKind.writes], by simp [Mode.AtomicFor], ?_⟩
    refine no_cross_program_hb (fun _ => rfl) ?_ ?_ ?_ hx13 hy15
      (by simp [xOcc, yOcc, Occurrence.program?, hneAgents])
    · intro k o ho a tr s
      simp only [c16, c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, loadCfg, storeCfg, c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp
    · intro k o ho a ev b he hbump
      simp only [c16, c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, loadCfg, storeCfg, c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he; try (rcases he with ⟨rfl, rfl⟩; simp [Event.bump?] at hbump))
    · intro i' j' x' y' a₁ e₁ a₂ e₂ hx' _ he₁ _ _
      simp only [c16, c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, loadCfg, storeCfg, c0, Launch.initial, List.nil_append, List.cons_append] at hx'
      have hmem := List.mem_of_getElem? hx'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he₁; try (rcases he₁ with ⟨rfl, rfl⟩; rintro ⟨_, _, _, hr, _, hp⟩; simp [Event.releaseOf?, AccessKind.writes] at hr; try (rcases hr with ⟨_, rfl⟩; simp [Mode.Pairs] at hp)))
  exact ⟨by decide, by decide, by decide, by decide, ⟨_, _, run, hrace⟩, fun drf => drf _ _ run hrace⟩

/-! ## Finding / Negative Control 3: Missing post-launch barrier, GPU-scope sync (`multimem_st`), and missing pre-launch barrier (`multimem_ld_reduce`) -/

inductive PostSyncMode where
  | noBarrier
  | gpuScope
  | sysScope
  deriving DecidableEq

inductive PostReadPC where
  | writerSt0
  | writerSt1
  | writerFlag
  | readerWait
  | readerLoad
  | readerStore (v : MemCell)
  | done

def postReadStep (mode : PostSyncMode) (a : Agent) : PostReadPC → Next PostReadPC
  | .writerSt0 =>
    .emitGroup ⟨a, .access .store (mcastAddr 0 0) .plain, .store (MemCell.real 4)⟩ []
      fun _ => .writerSt1
  | .writerSt1 =>
    .emitGroup ⟨a, .access .store (mcastAddr 1 0) .plain, .store (MemCell.real 4)⟩ []
      fun _ => match mode with | .noBarrier => .done | _ => .writerFlag
  | .writerFlag =>
    let sc : Scope := match mode with | .gpuScope => .gpu | _ => .sys
    .emitGroup ⟨a, .access .store (flagAddr 1 0) (.atomic sc .release), .store (.of .nat 1)⟩ []
      fun _ => .done
  | .readerWait =>
    let sc : Scope := match mode with | .gpuScope => .gpu | _ => .sys
    .emitGroup ⟨a, .wait (.word (flagAddr 1 0)) .eq 1 (.atomic sc .acquire), .noValue⟩ []
      fun _ => .readerLoad
  | .readerLoad =>
    .emitGroup ⟨a, .access .load (mcastAddr 1 0) .plain, .noValue⟩ []
      fun vs => match vs with | [some v] => .readerStore v | _ => .done
  | .readerStore v =>
    .emitGroup ⟨a, .access .store (resultAddr 1 0) .plain, .store v⟩ []
      fun _ => .done
  | .done => .finish

def postReadStart (mode : PostSyncMode) : Agent → Option PostReadPC
  | .cta ⟨0, [0]⟩ => some .writerSt0
  | .cta ⟨1, [0]⟩ => some (match mode with | .noBarrier => .readerLoad | _ => .readerWait)
  | _ => none

def postReadLaunch (mode : PostSyncMode) (w : CellWrites) : Launch PostReadPC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => postReadStep mode a pc⟩
  start := postReadStart mode
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem postReadStart_none_of_ne (mode : PostSyncMode) {a : Agent}
    (h0 : a ≠ ctaAgent 0 0) (h1 : a ≠ ctaAgent 1 0) :
    postReadStart mode a = none := by
  unfold postReadStart
  split
  · exact (h0 rfl).elim
  · exact (h1 rfl).elim
  · rfl

/-- Negative control 3a: omitting the post-launch host barrier between rank 0's `multimem_st`
and rank 1's peer readback yields a completed run with both a concrete W1 `DataRace` (`¬ DRF`)
on `mcastAddr 1 0` AND a stale-read run where `resultAddr 1 0` receives `0 ≠ 4`. -/
theorem multimemSt_noBarrier_dataRace_and_stale (w : CellWrites) :
    let l := postReadLaunch .noBarrier w
    let init := zeroTwoRankInit
    (∃ sched f, Run l (l.initial init) sched f ∧ Complete f ∧
      DataRace l f.history ∧ f.mem.cell (resultAddr 1 0) = MemCell.real 0 ∧
      f.mem.cell (resultAddr 1 0) ≠ MemCell.real 4) ∧
    ¬ DRF l init := by
  intro l init
  let a0 : Agent := ctaAgent 0 0
  let a1 : Agent := ctaAgent 1 0
  have hne : a0 ≠ a1 := by intro h; have := (ctaAgent_inj h).1; omega
  have haccM : ∀ a q e, AccessibleAt l.symm a (mcastAddr q e) := fun a q e => by
    simp [AccessibleAt, Accessible, l, postReadLaunch, isSymm, mcastAddr, mcastReg]
  have haccR : AccessibleAt l.symm a1 (resultAddr 1 0) := by
    simp [AccessibleAt, Accessible, l, postReadLaunch, resultAddr, a1, ctaAgent, Agent.rankOf]
  let c0 := l.initial init
  have hpc0 : c0.pc a0 = some (.ready .writerSt0) := rfl
  have hpc1 : c0.pc a1 = some (.ready .readerLoad) := rfl
  let kRdLd : List (Option MemCell) → PostReadPC := fun vs =>
    match vs with | [some v] => .readerStore v | _ => .done
  let c1 := segCfg l c0 a1 .readerLoad
  have hno1 : NoInitiates c1.history := noInit_seg noInit_nil a1
  have hs1 : step l c0 (.agent a1) c1 := mk_idle_seg_step hpc1 rfl
  let c2 := loadCfg c1 a1 (mcastAddr 1 0) kRdLd
  have hno2 : NoInitiates c2.history := noInit_access hno1 a1 .load (mcastAddr 1 0) .plain .noValue
  have hs2 : step l c1 (.agent a1) c2 := mk_plain_load_step
    (by simp [c1, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor, kRdLd])
    (haccM a1 1 0) rfl hno1
  let c3 := segCfg l c2 a1 (.readerStore (MemCell.real 0))
  have hno3 : NoInitiates c3.history := noInit_seg hno2 a1
  have hs3 : step l c2 (.agent a1) c3 := mk_idle_seg_step
    (by simp [c2, loadCfg, Function.update_self, kRdLd, c1, segCfg, c0, Launch.initial, init, zeroTwoRankInit]) rfl
  let c4 := storeCfg l c3 a1 (resultAddr 1 0) .plain (MemCell.real 0) (fun _ => .done)
  have hno4 : NoInitiates c4.history := noInit_access hno3 a1 .store (resultAddr 1 0) .plain (.store (MemCell.real 0))
  have hs4 : step l c3 (.agent a1) c4 := mk_store_step
    (by simp [c3, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    haccR rfl hno3
  let c5 := segCfg l c4 a1 .done
  have hno5 : NoInitiates c5.history := noInit_seg hno4 a1
  have hs5 : step l c4 (.agent a1) c5 := mk_idle_seg_step
    (by simp [c4, storeCfg, Function.update_self]) rfl
  let c6 := segCfg l c5 a0 .writerSt0
  have hno6 : NoInitiates c6.history := noInit_seg hno5 a0
  have hs6 : step l c5 (.agent a0) c6 := mk_idle_seg_step
    (by simp [c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg, Function.update_of_ne hne, hpc0]) rfl
  let c7 := storeCfg l c6 a0 (mcastAddr 0 0) .plain (MemCell.real 4) (fun _ => .writerSt1)
  have hno7 : NoInitiates c7.history := noInit_access hno6 a0 .store (mcastAddr 0 0) .plain (.store (MemCell.real 4))
  have hs7 : step l c6 (.agent a0) c7 := mk_store_step
    (by simp [c6, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    (haccM a0 0 0) rfl hno6
  let c8 := segCfg l c7 a0 .writerSt1
  have hno8 : NoInitiates c8.history := noInit_seg hno7 a0
  have hs8 : step l c7 (.agent a0) c8 := mk_idle_seg_step
    (by simp [c7, storeCfg, Function.update_self]) rfl
  let c9 := storeCfg l c8 a0 (mcastAddr 1 0) .plain (MemCell.real 4) (fun _ => .done)
  have hs9 : step l c8 (.agent a0) c9 := mk_store_step
    (by simp [c8, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    (haccM a0 1 0) rfl hno8
  let c10 := segCfg l c9 a0 .done
  have hs10 : step l c9 (.agent a0) c10 := mk_idle_seg_step
    (by simp [c9, storeCfg, Function.update_self]) rfl
  let run : Run l c0 _ c10 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.cons hs7 (.cons hs8
    (.cons hs9 (.cons hs10 (.nil _))))))))))
  have hComp : Complete c10 := by
    refine ⟨fun a => ?_, fun o ho => by
      simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg, c0, Launch.initial] at ho⟩
    by_cases h0 : a = a0
    · subst h0; simp [c10, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor]
    · by_cases h1 : a = a1
      · subst h1
        simp [c10, c9, c8, c7, c6, c5, segCfg, storeCfg, Function.update_of_ne hne.symm,
          Function.update_self, l, postReadLaunch, postReadStep, Next.cursor]
      · simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg,
          Function.update_of_ne h0, Function.update_of_ne h1, c0, Launch.initial, l, postReadLaunch,
          postReadStart_none_of_ne .noBarrier h0 h1]
  let xOcc : Occurrence := .issued a1 ⟨a1, .access .load (mcastAddr 1 0) .plain, .noValue⟩
  let yOcc : Occurrence := .issued a0 ⟨a0, .access .store (mcastAddr 1 0) .plain, .store (MemCell.real 4)⟩
  have hx1 : c10.history[1]? = some xOcc := by
    simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg, c0, Launch.initial, xOcc]
  have hy8 : c10.history[8]? = some yOcc := by
    simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg, c0, Launch.initial, yOcc]
  have hrace : DataRace l c10.history := by
    refine ⟨1, 8, xOcc, yOcc, mcastAddr 1 0, .load, .store, .plain, .plain, by decide,
      hx1, hy8,
      by simp [xOcc, Occurrence.access, Event.accesses],
      by simp [yOcc, Occurrence.access, Event.accesses],
      by simp [AccessKind.writes], by simp [Mode.AtomicFor], ?_⟩
    refine no_cross_program_hb (fun _ => rfl) ?_ ?_ ?_ hx1 hy8
      (by simp [xOcc, yOcc, Occurrence.program?, hne.symm])
    · intro k o ho a tr s
      simp only [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg,
        c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
    · intro k o ho a ev b he hbump
      simp only [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg,
        c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he; try (rcases he with ⟨rfl, rfl⟩; simp [Event.bump?] at hbump))
    · intro i' j' x' y' a₁ e₁ a₂ e₂ hx' _ he₁ _ _
      simp only [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg,
        c0, Launch.initial, List.nil_append, List.cons_append] at hx'
      have hmem := List.mem_of_getElem? hx'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he₁; try (rcases he₁ with ⟨rfl, rfl⟩; rintro ⟨_, _, _, hr, _, hp⟩; simp [Event.releaseOf?, AccessKind.writes] at hr; try (rcases hr with ⟨_, rfl⟩; simp [Mode.Pairs] at hp)))
  have hRes0 : c10.mem.cell (resultAddr 1 0) = MemCell.real 0 := by
    dsimp only [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, segCfg, loadCfg, storeCfg, c0, Launch.initial, l, postReadLaunch]
    rw [w.read_other _ _ _ _ (mcastAddr_ne_resultAddr 1 0 1 0).symm,
      w.read_other _ _ _ _ (mcastAddr_ne_resultAddr 0 0 1 0).symm, w.read_same]
  have hNe4 : MemCell.real 0 ≠ MemCell.real 4 := by
    intro h
    have := congrArg cellReal h
    norm_num at this
  exact ⟨⟨_, _, run, hComp, hrace, hRes0, by rw [hRes0]; exact hNe4⟩, fun drf => drf _ _ run hrace⟩

/-- Negative control 3b: weakening post-launch `multimem_st` synchronization from `scope="sys"`
to `scope="gpu"` (`Scale.Mem.lowerMultimemCollective .st ... "gpu" "release" "gpu" "acquire"`)
creates NO cross-rank `SyncEdge` (`multimemSt_s6_gpu_crossRank_no_syncEdge`), producing a
completed sequential run with a cross-rank W1 `DataRace` (`¬ DRF`) on `mcastAddr 1 0` EVEN
WHEN rank 0 finishes completely before rank 1 waits! -/
theorem multimemSt_gpuScope_dataRace (w : CellWrites) :
    let l := postReadLaunch .gpuScope w
    let init := zeroNatTwoRankInit
    (∃ sched f, Run l (l.initial init) sched f ∧ Complete f ∧ DataRace l f.history) ∧
    ¬ DRF l init := by
  intro l init
  let a0 : Agent := ctaAgent 0 0
  let a1 : Agent := ctaAgent 1 0
  have hne : a0 ≠ a1 := by intro h; have := (ctaAgent_inj h).1; omega
  have haccM : ∀ a q e, AccessibleAt l.symm a (mcastAddr q e) := fun a q e => by
    simp [AccessibleAt, Accessible, l, postReadLaunch, isSymm, mcastAddr, mcastReg]
  have haccF : ∀ a, AccessibleAt l.symm a (flagAddr 1 0) := fun a => by
    simp [AccessibleAt, Accessible, l, postReadLaunch, isSymm, flagAddr, flagReg]
  have haccR : AccessibleAt l.symm a1 (resultAddr 1 0) := by
    simp [AccessibleAt, Accessible, l, postReadLaunch, resultAddr, a1, ctaAgent, Agent.rankOf]
  have hFlagNeMcast : mcastAddr 1 0 ≠ flagAddr 1 0 := by
    intro h; have := congrArg Addr.region h; simp [mcastAddr, flagAddr, mcastReg, flagReg] at this
  let c0 := l.initial init
  have hpc0 : c0.pc a0 = some (.ready .writerSt0) := rfl
  have hpc1 : c0.pc a1 = some (.ready .readerWait) := rfl
  let kRdLd : List (Option MemCell) → PostReadPC := fun vs =>
    match vs with | [some v] => .readerStore v | _ => .done
  let c1 := segCfg l c0 a0 .writerSt0
  have hno1 : NoInitiates c1.history := noInit_seg noInit_nil a0
  have hs1 : step l c0 (.agent a0) c1 := mk_idle_seg_step hpc0 rfl
  let c2 := storeCfg l c1 a0 (mcastAddr 0 0) .plain (MemCell.real 4) (fun _ => .writerSt1)
  have hno2 : NoInitiates c2.history := noInit_access hno1 a0 .store (mcastAddr 0 0) .plain (.store (MemCell.real 4))
  have hs2 : step l c1 (.agent a0) c2 := mk_store_step
    (by simp [c1, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    (haccM a0 0 0) rfl hno1
  let c3 := segCfg l c2 a0 .writerSt1
  have hno3 : NoInitiates c3.history := noInit_seg hno2 a0
  have hs3 : step l c2 (.agent a0) c3 := mk_idle_seg_step
    (by simp [c2, storeCfg, Function.update_self]) rfl
  let c4 := storeCfg l c3 a0 (mcastAddr 1 0) .plain (MemCell.real 4) (fun _ => .writerFlag)
  have hno4 : NoInitiates c4.history := noInit_access hno3 a0 .store (mcastAddr 1 0) .plain (.store (MemCell.real 4))
  have hs4 : step l c3 (.agent a0) c4 := mk_store_step
    (by simp [c3, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    (haccM a0 1 0) rfl hno3
  let c5 := segCfg l c4 a0 .writerFlag
  have hno5 : NoInitiates c5.history := noInit_seg hno4 a0
  have hs5 : step l c4 (.agent a0) c5 := mk_idle_seg_step
    (by simp [c4, storeCfg, Function.update_self]) rfl
  let c6 := storeCfg l c5 a0 (flagAddr 1 0) (.atomic .gpu .release) (.of .nat 1) (fun _ => .done)
  have hno6 : NoInitiates c6.history := noInit_access hno5 a0 .store (flagAddr 1 0) (.atomic .gpu .release) (.store (.of .nat 1))
  have hs6 : step l c5 (.agent a0) c6 := mk_store_step
    (by simp [c5, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    (haccF a0) rfl hno5
  let c7 := segCfg l c6 a0 .done
  have hno7 : NoInitiates c7.history := noInit_seg hno6 a0
  have hs7 : step l c6 (.agent a0) c7 := mk_idle_seg_step
    (by simp [c6, storeCfg, Function.update_self]) rfl
  let c8 := segCfg l c7 a1 .readerWait
  have hno8 : NoInitiates c8.history := noInit_seg hno7 a1
  have hs8 : step l c7 (.agent a1) c8 := mk_idle_seg_step
    (by simp [c7, c6, c5, c4, c3, c2, c1, segCfg, storeCfg, Function.update_of_ne hne.symm, hpc1]) rfl
  let c9 := waitCfg c8 a1 (flagAddr 1 0) 1 (.atomic .gpu .acquire) (fun _ => .readerLoad)
  have hno9 : NoInitiates c9.history := noInit_wait hno8 a1 (flagAddr 1 0) 1 (.atomic .gpu .acquire)
  have hs9 : step l c8 (.agent a1) c9 := mk_wait_eq_step
    (by simp [c8, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    (haccF a1) (by dsimp only [c8, c7, c6, segCfg, storeCfg, l, postReadLaunch]; exact w.read_same _ _ _)
    rfl hno8
  let c10 := segCfg l c9 a1 .readerLoad
  have hno10 : NoInitiates c10.history := noInit_seg hno9 a1
  have hs10 : step l c9 (.agent a1) c10 := mk_idle_seg_step
    (by simp [c9, waitCfg, Function.update_self]) rfl
  let c11 := loadCfg c10 a1 (mcastAddr 1 0) kRdLd
  have hno11 : NoInitiates c11.history := noInit_access hno10 a1 .load (mcastAddr 1 0) .plain .noValue
  have hs11 : step l c10 (.agent a1) c11 := mk_plain_load_step
    (by simp [c10, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor, kRdLd])
    (haccM a1 1 0) rfl hno10
  have hRead4 : c10.mem.cell (mcastAddr 1 0) = MemCell.real 4 := by
    dsimp only [c10, c9, c8, c7, c6, c5, c4, segCfg, waitCfg, storeCfg, l, postReadLaunch]
    rw [w.read_other _ _ _ _ hFlagNeMcast, w.read_same]
  let c12 := segCfg l c11 a1 (.readerStore (MemCell.real 4))
  have hno12 : NoInitiates c12.history := noInit_seg hno11 a1
  have hs12 : step l c11 (.agent a1) c12 := mk_idle_seg_step
    (by simp [c11, loadCfg, Function.update_self, kRdLd, hRead4]) rfl
  let c13 := storeCfg l c12 a1 (resultAddr 1 0) .plain (MemCell.real 4) (fun _ => .done)
  have hs13 : step l c12 (.agent a1) c13 := mk_store_step
    (by simp [c12, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor])
    haccR rfl hno12
  let c14 := segCfg l c13 a1 .done
  have hs14 : step l c13 (.agent a1) c14 := mk_idle_seg_step
    (by simp [c13, storeCfg, Function.update_self]) rfl
  let run : Run l c0 _ c14 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.cons hs7
    (.cons hs8 (.cons hs9 (.cons hs10 (.cons hs11 (.cons hs12 (.cons hs13 (.cons hs14 (.nil _))))))))))))))
  have hComp : Complete c14 := by
    refine ⟨fun a => ?_, fun o ho => by
      simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, storeCfg, waitCfg, loadCfg, c0, Launch.initial] at ho⟩
    by_cases h1 : a = a1
    · subst h1; simp [c14, segCfg, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor]
    · by_cases h0 : a = a0
      · subst h0
        simp [c14, c13, c12, c11, c10, c9, c8, c7, segCfg, storeCfg, waitCfg, loadCfg,
          Function.update_of_ne hne, Function.update_self, l, postReadLaunch, postReadStep, Next.cursor]
      · simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
          segCfg, storeCfg, waitCfg, loadCfg, Function.update_of_ne h1, Function.update_of_ne h0,
          c0, Launch.initial, l, postReadLaunch, postReadStart_none_of_ne .gpuScope h0 h1]
  let xOcc : Occurrence := .issued a0 ⟨a0, .access .store (mcastAddr 1 0) .plain, .store (MemCell.real 4)⟩
  let yOcc : Occurrence := .issued a1 ⟨a1, .access .load (mcastAddr 1 0) .plain, .noValue⟩
  have hx3 : c14.history[3]? = some xOcc := by
    simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
      segCfg, storeCfg, waitCfg, loadCfg, c0, Launch.initial, xOcc]
  have hy10 : c14.history[10]? = some yOcc := by
    simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
      segCfg, storeCfg, waitCfg, loadCfg, c0, Launch.initial, yOcc]
  have hrace : DataRace l c14.history := by
    refine ⟨3, 10, xOcc, yOcc, mcastAddr 1 0, .store, .load, .plain, .plain, by decide,
      hx3, hy10,
      by simp [xOcc, Occurrence.access, Event.accesses],
      by simp [yOcc, Occurrence.access, Event.accesses],
      by simp [AccessKind.writes], by simp [Mode.AtomicFor], ?_⟩
    refine no_cross_program_hb (fun _ => rfl) ?_ ?_ ?_ hx3 hy10
      (by simp [xOcc, yOcc, Occurrence.program?, hne])
    · intro k o ho a tr s
      simp only [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, storeCfg, waitCfg, loadCfg, c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
    · intro k o ho a ev b he hbump
      simp only [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, storeCfg, waitCfg, loadCfg, c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he; try (rcases he with ⟨rfl, rfl⟩; simp [Event.bump?] at hbump))
    · intro i' j' x' y' a₁ e₁ a₂ e₂ hx' hy' he₁ he₂ _
      rintro ⟨c, m₁, m₂, hr, ha, hp⟩
      simp only [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        segCfg, storeCfg, waitCfg, loadCfg, c0, Launch.initial, List.nil_append, List.cons_append] at hx' hy'
      have hmx := List.mem_of_getElem? hx'
      have hmy := List.mem_of_getElem? hy'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmx hmy
      rcases hmx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he₁;
         try (rcases he₁ with ⟨rfl, rfl⟩;
              simp [Event.releaseOf?, AccessKind.writes] at hr;
              try (rcases hr with ⟨rfl, rfl⟩; try (simp [Mode.Pairs] at hp))))
      rcases hmy with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he₂;
         try (rcases he₂ with ⟨rfl, rfl⟩;
              simp [Event.acquireOf?, AccessKind.reads] at ha;
              try (rcases ha with ⟨_, rfl⟩;
                   simp [Scope.covers, a0, a1, ctaAgent, Agent.rankOf] at hp)))
  exact ⟨⟨_, _, run, hComp, hrace⟩, fun drf => drf _ _ run hrace⟩

/-- Negative control 3c: omitting the pre-launch host barrier (`torch.cuda.synchronize();
dist.barrier(group)`) between rank 0's local input initialization (`local_buf.copy_(local_data)`
to `mcastAddr 0 0`) and rank 1's `T.multimem_ld_reduce` (W1 plain load from `mcastAddr 0 0`)
yields a completed run with a cross-rank W1 `DataRace` (`¬ DRF`). -/
inductive PreBarrierPC where
  | initWrite
  | peerLdReduce
  | done

def preBarrierStep (a : Agent) : PreBarrierPC → Next PreBarrierPC
  | .initWrite =>
    .emitGroup ⟨a, .access .store (mcastAddr 0 0) .plain, .store (MemCell.real 1)⟩ [] fun _ => .done
  | .peerLdReduce =>
    .emitGroup ⟨a, .access .load (mcastAddr 0 0) .plain, .noValue⟩ [] fun _ => .done
  | .done => .finish

def preBarrierStart : Agent → Option PreBarrierPC
  | .cta ⟨0, [0]⟩ => some .initWrite
  | .cta ⟨1, [0]⟩ => some .peerLdReduce
  | _ => none

def preBarrierLaunch (w : CellWrites) : Launch PreBarrierPC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => preBarrierStep a pc⟩
  start := preBarrierStart
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem preBarrierStart_none_of_ne {a : Agent}
    (h0 : a ≠ ctaAgent 0 0) (h1 : a ≠ ctaAgent 1 0) :
    preBarrierStart a = none := by
  unfold preBarrierStart
  split
  · exact (h0 rfl).elim
  · exact (h1 rfl).elim
  · rfl

theorem multimemLdReduce_noPreBarrier_dataRace (w : CellWrites) (init : DistState) :
    let l := preBarrierLaunch w
    (∃ sched f, Run l (l.initial init) sched f ∧ Complete f ∧ DataRace l f.history) ∧
    ¬ DRF l init := by
  intro l
  let a0 : Agent := ctaAgent 0 0
  let a1 : Agent := ctaAgent 1 0
  have hne : a0 ≠ a1 := by intro h; have := (ctaAgent_inj h).1; omega
  have haccM : ∀ a, AccessibleAt l.symm a (mcastAddr 0 0) := fun a => by
    simp [AccessibleAt, Accessible, l, preBarrierLaunch, isSymm, mcastAddr, mcastReg]
  let c0 := l.initial init
  have hpc0 : c0.pc a0 = some (.ready .initWrite) := rfl
  have hpc1 : c0.pc a1 = some (.ready .peerLdReduce) := rfl
  let c1 := segCfg l c0 a0 .initWrite
  have hno1 : NoInitiates c1.history := noInit_seg noInit_nil a0
  have hs1 : step l c0 (.agent a0) c1 := mk_idle_seg_step hpc0 rfl
  let c2 := storeCfg l c1 a0 (mcastAddr 0 0) .plain (MemCell.real 1) (fun _ => .done)
  have hno2 : NoInitiates c2.history := noInit_access hno1 a0 .store (mcastAddr 0 0) .plain (.store (MemCell.real 1))
  have hs2 : step l c1 (.agent a0) c2 := mk_store_step
    (by simp [c1, segCfg, Function.update_self, l, preBarrierLaunch, preBarrierStep, Next.cursor])
    (haccM a0) rfl hno1
  let c3 := segCfg l c2 a0 .done
  have hno3 : NoInitiates c3.history := noInit_seg hno2 a0
  have hs3 : step l c2 (.agent a0) c3 := mk_idle_seg_step
    (by simp [c2, storeCfg, Function.update_self]) rfl
  let c4 := segCfg l c3 a1 .peerLdReduce
  have hno4 : NoInitiates c4.history := noInit_seg hno3 a1
  have hs4 : step l c3 (.agent a1) c4 := mk_idle_seg_step
    (by simp [c3, c2, c1, segCfg, storeCfg, Function.update_of_ne hne.symm, hpc1]) rfl
  let c5 := loadCfg c4 a1 (mcastAddr 0 0) (fun _ => .done)
  have hs5 : step l c4 (.agent a1) c5 := mk_plain_load_step
    (by simp [c4, segCfg, Function.update_self, l, preBarrierLaunch, preBarrierStep, Next.cursor])
    (haccM a1) rfl hno4
  let c6 := segCfg l c5 a1 .done
  have hs6 : step l c5 (.agent a1) c6 := mk_idle_seg_step
    (by simp [c5, loadCfg, Function.update_self]) rfl
  let run : Run l c0 _ c6 := .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.nil _))))))
  have hComp : Complete c6 := by
    refine ⟨fun a => ?_, fun o ho => by
      simp [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg, c0, Launch.initial] at ho⟩
    by_cases h1 : a = a1
    · subst h1; simp [c6, segCfg, Function.update_self, l, preBarrierLaunch, preBarrierStep, Next.cursor]
    · by_cases h0 : a = a0
      · subst h0
        simp [c6, c5, c4, c3, segCfg, loadCfg, Function.update_of_ne hne, Function.update_self,
          l, preBarrierLaunch, preBarrierStep, Next.cursor]
      · simp [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg,
          Function.update_of_ne h1, Function.update_of_ne h0, c0, Launch.initial, l, preBarrierLaunch,
          preBarrierStart_none_of_ne h0 h1]
  let xOcc : Occurrence := .issued a0 ⟨a0, .access .store (mcastAddr 0 0) .plain, .store (MemCell.real 1)⟩
  let yOcc : Occurrence := .issued a1 ⟨a1, .access .load (mcastAddr 0 0) .plain, .noValue⟩
  have hx1 : c6.history[1]? = some xOcc := by
    simp [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg, c0, Launch.initial, xOcc]
  have hy4 : c6.history[4]? = some yOcc := by
    simp [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg, c0, Launch.initial, yOcc]
  have hrace : DataRace l c6.history := by
    refine ⟨1, 4, xOcc, yOcc, mcastAddr 0 0, .store, .load, .plain, .plain, by decide,
      hx1, hy4,
      by simp [xOcc, Occurrence.access, Event.accesses],
      by simp [yOcc, Occurrence.access, Event.accesses],
      by simp [AccessKind.writes], by simp [Mode.AtomicFor], ?_⟩
    refine no_cross_program_hb (fun _ => rfl) ?_ ?_ ?_ hx1 hy4
      (by simp [xOcc, yOcc, Occurrence.program?, hne])
    · intro k o ho a tr s
      simp only [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg,
        c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> simp
    · intro k o ho a ev b he hbump
      simp only [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg,
        c0, Launch.initial, List.nil_append, List.cons_append] at ho
      have hmem := List.mem_of_getElem? ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he; try (rcases he with ⟨rfl, rfl⟩; simp [Event.bump?] at hbump))
    · intro i' j' x' y' a₁ e₁ a₂ e₂ hx' _ he₁ _ _
      simp only [c6, c5, c4, c3, c2, c1, segCfg, storeCfg, loadCfg,
        c0, Launch.initial, List.nil_append, List.cons_append] at hx'
      have hmem := List.mem_of_getElem? hx'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.event?] at he₁; try (rcases he₁ with ⟨rfl, rfl⟩; rintro ⟨_, _, _, hr, _, hp⟩; simp [Event.releaseOf?, AccessKind.writes] at hr; try (rcases hr with ⟨_, rfl⟩; simp [Mode.Pairs] at hp)))
  exact ⟨⟨_, _, run, hComp, hrace⟩, fun drf => drf _ _ run hrace⟩

end

#axiomsClean twoShot_nondiv_rank_dropped_tail
#axiomsClean twoShot_nondiv_rank_dropped_tail_run
#axiomsClean twoShot_nondiv_block_overlap_and_oob
#axiomsClean oneShot_nondiv_block_oob
#axiomsClean twoShot_nondiv_block_dataRace
#axiomsClean multimemSt_noBarrier_dataRace_and_stale
#axiomsClean multimemSt_gpuScope_dataRace
#axiomsClean multimemLdReduce_noPreBarrier_dataRace

#print_trust_assumptions twoShot_nondiv_rank_dropped_tail_run
#print_trust_assumptions twoShot_nondiv_block_dataRace
#print_trust_assumptions multimemSt_noBarrier_dataRace_and_stale
#print_trust_assumptions multimemSt_gpuScope_dataRace
#print_trust_assumptions multimemLdReduce_noPreBarrier_dataRace

end VeriTile.Bench.NanoGPT.AllReduceTileScale
