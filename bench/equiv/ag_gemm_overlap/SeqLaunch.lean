import bench.dist.tutorials.T07.Correct
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Equiv.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Non-overlapped (`allgather` then `GEMM`) multi-rank launch on signed Tutorial 07
`GlobalShape` geometries (#255, V3.7).

Every producer agent (`k18`, direct intra-node `put_segment_signal`, and 2-hop relay
`await_forward` + `put_segment_signal`) is identical to `GlobalShape.t07Launch`.
Each consumer CTA `k17Agent dst pid` replaces T07's tile-interleaved wait loop with a
two-phase non-overlapped execution:

1. **AllGather barrier phase** (`.gather q` for `q = 0, ..., g.w - 1`): waits on every
   source shard's ready word `ready[dst][q] == g.value` (`.shmem .acquire`) before
   executing any GEMM tile.
2. **Pure GEMM phase** (`.gather g.w`): executes the quoted K17 prologue followed by all
   `ctaTurns pid` GEMM tiles of CTA `(dst, pid)` in a single sequential `Segment`
   (`seqGemmSegment`) with zero interleaved communication events, then finishes. -/

namespace VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Bench.T07.PersistentTurns

open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private validResultWord from VeriTile.Dist.Frontend.TritonDist.Segments
open private write from VeriTile.Dist.State

noncomputable section
open scoped Classical

/-! ### Section 1: Sequential segment composition with disjoint write/read footprints -/

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₂ σ₁ := by
  have hr := (congrArg BlockState.regs hl).symm
  have hp := (congrArg BlockState.pids hl).symm
  have hu := (congrArg BlockState.undef hl).symm
  have hn := (congrArg BlockState.numPids hl).symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a; cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have hr := (by simpa using congrArg BlockState.regs h12 : (σ₁.view a).regs = (σ₂.view a).regs).trans
    (by simpa using congrArg BlockState.regs h23)
  have hp := (by simpa using congrArg BlockState.pids h12 : (σ₁.view a).pids = (σ₂.view a).pids).trans
    (by simpa using congrArg BlockState.pids h23)
  have hu := (by simpa using congrArg BlockState.undef h12 : (σ₁.view a).undef = (σ₂.view a).undef).trans
    (by simpa using congrArg BlockState.undef h23)
  have hn := (by simpa using congrArg BlockState.numPids h12 : (σ₁.view a).numPids = (σ₂.view a).numPids).trans
    (by simpa using congrArg BlockState.numPids h23)
  cases h1 : σ₁.view a; cases h3 : σ₃.view a
  rw [h1, h3] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem setView_setView (σ : DistState) (a : Agent) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
  cases a with
  | rank _ => rfl
  | cta c =>
    change write (write σ (.cta c) b₁) (.cta c) b₂ = write σ (.cta c) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.cta c) p <;> simp [hv]
    · funext t; by_cases ht : t = .cta c <;> simp [Function.update, ht]
  | group c g0 =>
    change write (write σ (.group c g0) b₁) (.group c g0) b₂ = write σ (.group c g0) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.group c g0) p <;> simp [hv]
    · funext t; by_cases ht : t = .group c g0 <;> simp [Function.update, ht]
  | thread c g0 t0 =>
    change write (write σ (.thread c g0 t0) b₁) (.thread c g0 t0) b₂ = write σ (.thread c g0 t0) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.thread c g0 t0) p <;> simp [hv]
    · funext t; by_cases ht : t = .thread c g0 t0 <;> simp [Function.update, ht]

/-- Sequential composition of two segments belonging to the same agent. -/
def seqSegment (s₁ s₂ : Segment) : Segment where
  agent := s₁.agent
  run σ := (s₁.run σ).bind s₂.run
  reads σ := s₁.reads σ ∪ match s₁.run σ with | some σ₁ => s₂.reads σ₁ | none => ∅
  writes σ := s₁.writes σ ∪ match s₁.run σ with | some σ₁ => s₂.writes σ₁ | none => ∅

/-- `FootprintSound` is preserved under sequential composition whenever the first
segment's writes are disjoint from the second segment's reads. -/
theorem seqSegment_footprintSound {s₁ s₂ : Segment}
    (hag : s₂.agent = s₁.agent)
    (h₁ : s₁.FootprintSound) (h₂ : s₂.FootprintSound)
    (hdisj : ∀ σ σ₁, s₁.run σ = some σ₁ → ∀ p ∈ s₂.reads σ₁, p ∉ s₁.writes σ) :
    (seqSegment s₁ s₂).FootprintSound := by
  constructor
  · intro σ σ₂ hrun p hp
    dsimp only [seqSegment] at hrun hp
    rcases Option.bind_eq_some_iff.mp hrun with ⟨σ₁, hr₁, hr₂⟩
    rw [hr₁] at hp
    have hp₁ : p ∉ s₁.writes σ := fun h => hp (Or.inl h)
    have hp₂ : p ∉ s₂.writes σ₁ := fun h => hp (Or.inr h)
    exact (h₂.frame σ₁ σ₂ hr₂ p hp₂).trans (h₁.frame σ σ₁ hr₁ p hp₁)
  · intro σ σ₂ hrun
    dsimp only [seqSegment] at hrun
    rcases Option.bind_eq_some_iff.mp hrun with ⟨σ₁, hr₁, hr₂⟩
    obtain ⟨⟨b₁, hb₁⟩, hc₁⟩ := h₁.confined σ σ₁ hr₁
    obtain ⟨⟨b₂, hb₂⟩, hc₂⟩ := h₂.confined σ₁ σ₂ hr₂
    rw [hag] at hb₂ hc₂
    refine ⟨⟨b₂, ?_⟩, fun a hna hnb => sameLocal_trans (hc₁ a hna hnb) (hc₂ a hna hnb)⟩
    change σ₂ = σ.setView s₁.agent b₂
    rw [hb₂, hb₁, setView_setView]
  · intro σ₁ σ₂ hagr hl
    have hagr₁ : DistState.AgreesOn (s₁.reads σ₁) σ₁ σ₂ := fun p hp => hagr p (Or.inl hp)
    obtain ⟨hrd₁, hwr₁, hrun₁⟩ := h₁.reads_determine σ₁ σ₂ hagr₁ hl
    cases h1 : s₁.run σ₁ with
    | none =>
      have h2none : s₁.run σ₂ = none := by
        cases h2 : s₁.run σ₂ with
        | none => rfl
        | some σ₂' =>
          have hagr₁' : DistState.AgreesOn (s₁.reads σ₂) σ₂ σ₁ := fun p hp =>
            (hagr₁ p (hrd₁ ▸ hp)).symm
          obtain ⟨_, _, hback⟩ := h₁.reads_determine σ₂ σ₁ hagr₁' (sameLocal_symm hl)
          obtain ⟨σ₁', h1', _, _⟩ := hback σ₂' h2
          rw [h1] at h1'; cases h1'
      refine ⟨?_, ?_, fun _ hc => by simp [seqSegment, h1] at hc⟩
      · simp [seqSegment, h1, h2none, hrd₁]
      · simp [seqSegment, h1, h2none, hwr₁]
    | some σ₁' =>
      obtain ⟨σ₂', h2, hagrW₁, hl'⟩ := hrun₁ σ₁' h1
      have hagr₂ : DistState.AgreesOn (s₂.reads σ₁') σ₁' σ₂' := by
        intro p hp
        have hnotW₁ : p ∉ s₁.writes σ₁ := hdisj σ₁ σ₁' h1 p hp
        have hnotW₂ : p ∉ s₁.writes σ₂ := by rw [hwr₁]; exact hnotW₁
        rw [h₁.frame σ₁ σ₁' h1 p hnotW₁, h₁.frame σ₂ σ₂' h2 p hnotW₂]
        exact hagr p (by simp [seqSegment, h1, hp])
      have hl'₂ : DistState.SameLocal s₂.agent σ₁' σ₂' := by rw [hag]; exact hl'
      obtain ⟨hrd₂, hwr₂, hrun₂⟩ := h₂.reads_determine σ₁' σ₂' hagr₂ hl'₂
      refine ⟨?_, ?_, ?_⟩
      · simp [seqSegment, h1, h2, hrd₁, hrd₂]
      · simp [seqSegment, h1, h2, hwr₁, hwr₂]
      · intro σ₁'' hrunSeq
        dsimp only [seqSegment] at hrunSeq
        rw [h1, Option.bind_some] at hrunSeq
        obtain ⟨σ₂'', h2'', hagrW₂, hl''⟩ := hrun₂ σ₁'' hrunSeq
        refine ⟨σ₂'', ?_, ?_, ?_⟩
        · simp [seqSegment, h2, h2'']
        · intro p hp
          dsimp only [seqSegment] at hp
          rw [h1] at hp
          by_cases hp₂ : p ∈ s₂.writes σ₁'
          · exact hagrW₂ p hp₂
          · have hp₁ : p ∈ s₁.writes σ₁ := hp.resolve_right hp₂
            have hp₂' : p ∉ s₂.writes σ₂' := by rw [hwr₂]; exact hp₂
            rw [h₂.frame σ₁' σ₁'' hrunSeq p hp₂, h₂.frame σ₂' σ₂'' h2'' p hp₂']
            exact hagrW₁ p hp₁
        · change DistState.SameLocal s₁.agent σ₁'' σ₂''
          rw [← hag]; exact hl''

/-! ### Section 2: Multi-turn pure-GEMM segment for non-overlapped K17 -/

/-- The K17 prologue segment from `GlobalShape.k17Program` (wait-free, empty memory footprint). -/
def k17StartSeg (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) : Segment :=
  (g.k17Program dst pid).segment .k17Start

/-- The quoted K17 GEMM segment for turn `turn` (entering after the final ready wait of turn
`turn` with `ret = some (.of .nat g.value)`). -/
def k17TurnSeg (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) (turn : Nat) : Segment :=
  (g.k17Program dst pid).segment
    (.k17Wait turn ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)) (some (.of .nat g.value)))

/-- Fold turns `turn .. turn + count - 1` into one sequential `Segment`. -/
def seqTurnsAux (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) : Nat → Nat → Segment
  | _, 0 => noopSegment (g.k17Agent dst pid)
  | turn, count + 1 => seqSegment (k17TurnSeg g dst pid turn) (seqTurnsAux g dst pid (turn + 1) count)

/-- Non-overlapped K17 pure-GEMM segment: executes the quoted K17 prologue followed by all
`ctaTurns pid` tiles of CTA `(dst, pid)` sequentially, with zero communication events. -/
def seqGemmSegment (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) : Segment :=
  seqSegment (k17StartSeg g dst pid) (seqTurnsAux g dst pid 0 ((g.shape dst).ctaTurns pid.val))

/-- Address-level read set upper bound for a single tile `t` on rank `dst`. -/
def tileReadAddrs (g : GlobalShape) (dst : Fin g.w) (t : Nat) : Set Addr :=
  { p | p.space = .global dst.val ∧ (p.region, p.offset) ∈ (g.shape dst).tileReadSet t }

/-- Address-level write set upper bound for a single tile `t` on rank `dst`. -/
def tileWriteAddrs (g : GlobalShape) (dst : Fin g.w) (t : Nat) : Set Addr :=
  { p | p.space = .global dst.val ∧ (p.region, p.offset) ∈ (g.shape dst).tileWriteSet t }

/-- Union of all read addresses across turns of CTA `(dst, pid)`. -/
def ctaReadAddrs (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) : Set Addr :=
  { p | ∃ turn < (g.shape dst).ctaTurns pid.val, p ∈ tileReadAddrs g dst ((g.shape dst).tileId pid.val turn) }

/-- Union of all write addresses across turns of CTA `(dst, pid)`. -/
def ctaWriteAddrs (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) : Set Addr :=
  { p | ∃ turn < (g.shape dst).ctaTurns pid.val, p ∈ tileWriteAddrs g dst ((g.shape dst).tileId pid.val turn) }

private theorem viewName_address_plain (a : Agent) (reg : RegionName) (off : Nat)
    (hreg : reg.name.toList.head? ≠ some '@') :
    ViewName.address a reg off = ⟨.global a.rankOf, reg, off⟩ := by
  have h1 : ViewName.ofSpace a (.global a.rankOf) reg = reg := ViewName.plain_home a reg hreg
  have h2 := ViewName.address_name a ⟨.global a.rankOf, reg, off⟩ (ViewName.visible_global a a.rankOf reg off)
  change ViewName.address a (ViewName.ofSpace a (.global a.rankOf) reg) off = ⟨.global a.rankOf, reg, off⟩ at h2
  rwa [h1] at h2

private theorem cell_setView_of_same_mem {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {s' : BlockState} (hmem : s'.mem = (σ.view a).mem) (p : Addr) :
    (σ.setView a s').cell p = σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha s' p hv, hmem, DistState.view_eq_subView,
      DistState.subView_mem_visible σ ha p hv]
  · exact DistState.cell_setSubView_of_not_visible σ a s' p hv

private theorem cell_setView_plain {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {r : Rank} (hr : a.rankOf = r) (σ : DistState) (b : BlockState)
    (reg : RegionName) (off : Nat) (hreg : reg.name.toList.head? ≠ some '@') :
    (σ.setView a b).cell ⟨.global r, reg, off⟩ = b.mem reg off := by
  rw [DistState.setView_eq_setSubView,
    DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_global a r reg off)]
  have h1 : ViewName.ofSpace a (.global a.rankOf) reg = reg := ViewName.plain_home a reg hreg
  have hname : ViewName.name a ⟨.global r, reg, off⟩ (ViewName.visible_global a r reg off) = reg := by
    subst hr; exact h1
  rw [hname]

private theorem cursor_enter_preserves {pc : Cursor} {s s' : BlockState} (h : pc.enter s = some s') :
    s'.mem = s.mem ∧ s'.pids = s.pids ∧ s'.undef = s.undef ∧ s'.numPids = s.numPids := by
  unfold Cursor.enter at h
  cases hinv : pc.invalid <;> simp only [hinv] at h
  · cases hret : pc.returned with
    | none => simp only [hret] at h; cases h; exact ⟨rfl, rfl, rfl, rfl⟩
    | some pair =>
      simp only [hret, guard, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
      rcases h with ⟨_, _, _, _, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl⟩
  · cases h

private theorem view_setView_of_enter {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {pc : Cursor} {s' : BlockState} (h : pc.enter (σ.view a) = some s') :
    (σ.setView a s').view a = s' := by
  obtain ⟨_, hp, hu, hn⟩ := cursor_enter_preserves h
  have hbase : (σ.view a).pids = DistState.programIds c.pid ∧
      (σ.view a).undef = (σ.context a).undef ∧ (σ.view a).numPids = (σ.context a).numPids := by
    rw [DistState.view_eq_subView]
    refine ⟨DistState.subView_pids σ ha, ?_, ?_⟩
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
  exact DistState.view_setView ha σ s' (hp.trans hbase.1) (hu.trans hbase.2.1) (hn.trans hbase.2.2)

theorem k17StartSeg_footprint (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) (σ : DistState) :
    (k17StartSeg g dst pid).reads σ = ∅ ∧ (k17StartSeg g dst pid).writes σ = ∅ := by
  unfold k17StartSeg GlobalShape.k17Program
  dsimp only
  by_cases hg : g.k17StartGuard dst pid.val (σ.view (g.k17Agent dst pid))
  · rw [if_pos hg, if_pos hg]
    obtain ⟨cut, hprep, _, hempty, _, _⟩ :=
      (g.shape dst).prepare_start (a := g.k17Agent dst pid) rfl rfl (σ.view (g.k17Agent dst pid))
        pid.val hg.1 pid.isLt hg.2.1 hg.2.2.1 hg.2.2.2
    have hpl : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start σ = some cut := by
      simp only [prepareLocal, Shape.k17Args, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
        guard, ite_true, bind]
      exact hprep
    have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start σ = some σ := rfl
    have he := hempty (σ.view (g.k17Agent dst pid))
    have h1 : (stmtsFoot cut.evaluated.code (σ.view (g.k17Agent dst pid))).1 = ∅ := by rw [he]
    have h2 : (stmtsFoot cut.evaluated.code (σ.view (g.k17Agent dst pid))).2 = ∅ := by rw [he]
    simp only [agentProgramLocal, hpl, hed, bind, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (g.k17Agent dst pid) x.1 x.2) ''
        (stmtsFoot cut.evaluated.code (σ.view (g.k17Agent dst pid))).1 = ∅ ∧
      (fun x : BlockCell => ViewName.address (g.k17Agent dst pid) x.1 x.2) ''
        (stmtsFoot cut.evaluated.code (σ.view (g.k17Agent dst pid))).2 = ∅
    rw [h1, h2]; exact ⟨Set.image_empty _, Set.image_empty _⟩
  · simp [hg]

theorem k17TurnSeg_footprint (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (turn : Nat) (σ : DistState) :
    (∀ p ∈ (k17TurnSeg g dst pid turn).reads σ,
      p ∈ tileReadAddrs g dst ((g.shape dst).tileId pid.val turn)) ∧
    (∀ p ∈ (k17TurnSeg g dst pid turn).writes σ,
      p ∈ tileWriteAddrs g dst ((g.shape dst).tileId pid.val turn)) := by
  unfold k17TurnSeg GlobalShape.k17Program
  dsimp only
  by_cases hg : g.k17WaitGuard dst pid.val turn
      ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)) (some (.of .nat g.value)) (σ.view (g.k17Agent dst pid))
  · rw [if_pos hg, if_pos hg]
    obtain ⟨cut, hprep, hent, hfr, hfw, _, _, _⟩ :=
      (g.shape dst).prepare_turn_finish (a := g.k17Agent dst pid) rfl rfl (σ.view (g.k17Agent dst pid))
        pid.val turn pid.isLt hg.1 hg.2.2.2
    have hpl : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid))
        ((g.shape dst).resumedCursor pid.val turn ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))) σ = some cut := by
      simp only [prepareLocal, Shape.k17Args, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
        guard, ite_true, bind]
      exact hprep
    have hretSome : ((g.shape dst).resumedCursor pid.val turn
        ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))).returned.isNone = Bool.false := by
      have hlt : (g.shape dst).value < 18446744073709551616 := by have := g.valFits; change g.value < _; omega
      simp [Shape.resumedCursor, Shape.waitCursor, Shape.waitSiteGroup, Shape.waitEvent,
        Cursor.resume, validResultWord, Option.filter, hlt]
    have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid))
        ((g.shape dst).resumedCursor pid.val turn ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))) σ =
        some (σ.setView (g.k17Agent dst pid)
          ((σ.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value))) := by
      unfold enterDist
      rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, Shape.k17Args, bind]
      change (((g.shape dst).resumedCursor pid.val turn
        ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))).enter
          (σ.view (g.k17Agent dst pid))).bind _ = _
      rw [hent]; rfl
    have hvs : (σ.setView (g.k17Agent dst pid)
          ((σ.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value))).view
          (g.k17Agent dst pid) =
        (σ.view (g.k17Agent dst pid)).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value) :=
      view_setView_of_enter (c := ⟨dst.val, [pid.val, 2]⟩) rfl σ hent
    simp only [agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (∀ p ∈ (fun x : BlockCell => ViewName.address (g.k17Agent dst pid) x.1 x.2) ''
        (stmtsFoot cut.evaluated.code ((σ.setView (g.k17Agent dst pid) _).view (g.k17Agent dst pid))).1,
        p ∈ tileReadAddrs g dst ((g.shape dst).tileId pid.val turn)) ∧
      (∀ p ∈ (fun x : BlockCell => ViewName.address (g.k17Agent dst pid) x.1 x.2) ''
        (stmtsFoot cut.evaluated.code ((σ.setView (g.k17Agent dst pid) _).view (g.k17Agent dst pid))).2,
        p ∈ tileWriteAddrs g dst ((g.shape dst).tileId pid.val turn))
    rw [hvs]
    constructor
    · rintro p ⟨⟨reg, off⟩, hmem, rfl⟩
      have hsub := hfr hmem
      have hneAt : reg.name.toList.head? ≠ some '@' := by
        rcases hsub with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
      dsimp only
      rw [viewName_address_plain (g.k17Agent dst pid) reg off hneAt]
      exact ⟨rfl, hsub⟩
    · rintro p ⟨⟨reg, off⟩, hmem, rfl⟩
      have hsub := hfw hmem
      have hneAt : reg.name.toList.head? ≠ some '@' := by
        rcases hsub with ⟨rfl, _⟩; decide
      dsimp only
      rw [viewName_address_plain (g.k17Agent dst pid) reg off hneAt]
      exact ⟨rfl, hsub⟩
  · simp [hg]

private theorem tileReadAddrs_region (g : GlobalShape) (dst : Fin g.w) (t : Nat) {p : Addr}
    (hp : p ∈ tileReadAddrs g dst t) : p.region = "A" ∨ p.region = "B" := by
  rcases hp.2 with ⟨h, _⟩ | ⟨h, _⟩
  · exact Or.inl h
  · exact Or.inr h

private theorem tileWriteAddrs_region (g : GlobalShape) (dst : Fin g.w) (t : Nat) {p : Addr}
    (hp : p ∈ tileWriteAddrs g dst t) : p.region = "C" :=
  hp.2.1

private theorem seqTurnsAux_agent (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (turn count : Nat) : (seqTurnsAux g dst pid turn count).agent = g.k17Agent dst pid := by
  cases count <;> rfl

private theorem seqTurnsAux_reads (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) :
    ∀ count turn σ p, p ∈ (seqTurnsAux g dst pid turn count).reads σ →
      ∃ k < count, p ∈ tileReadAddrs g dst ((g.shape dst).tileId pid.val (turn + k))
  | 0, _, _, _, hp => by simp [seqTurnsAux, noopSegment] at hp
  | count + 1, turn, σ, p, hp => by
    dsimp only [seqTurnsAux, seqSegment] at hp
    rcases hp with h1 | h2
    · exact ⟨0, Nat.zero_lt_succ _, (k17TurnSeg_footprint g dst pid turn σ).1 p h1⟩
    · cases hr : (k17TurnSeg g dst pid turn).run σ with
      | none => rw [hr] at h2; cases h2
      | some σ₁ =>
        rw [hr] at h2
        obtain ⟨k, hk, hmem⟩ := seqTurnsAux_reads g dst pid count (turn + 1) σ₁ p h2
        refine ⟨k + 1, Nat.succ_lt_succ hk, ?_⟩
        simpa [Nat.add_assoc, Nat.add_comm 1 k] using hmem

private theorem seqTurnsAux_writes (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) :
    ∀ count turn σ p, p ∈ (seqTurnsAux g dst pid turn count).writes σ →
      ∃ k < count, p ∈ tileWriteAddrs g dst ((g.shape dst).tileId pid.val (turn + k))
  | 0, _, _, _, hp => by simp [seqTurnsAux, noopSegment] at hp
  | count + 1, turn, σ, p, hp => by
    dsimp only [seqTurnsAux, seqSegment] at hp
    rcases hp with h1 | h2
    · exact ⟨0, Nat.zero_lt_succ _, (k17TurnSeg_footprint g dst pid turn σ).2 p h1⟩
    · cases hr : (k17TurnSeg g dst pid turn).run σ with
      | none => rw [hr] at h2; cases h2
      | some σ₁ =>
        rw [hr] at h2
        obtain ⟨k, hk, hmem⟩ := seqTurnsAux_writes g dst pid count (turn + 1) σ₁ p h2
        refine ⟨k + 1, Nat.succ_lt_succ hk, ?_⟩
        simpa [Nat.add_assoc, Nat.add_comm 1 k] using hmem

private theorem seqTurnsAux_footprintSound (g : GlobalShape) (w : CellWrites)
    (dst : Fin g.w) (pid : Fin g.activeCtas) :
    ∀ count turn, (seqTurnsAux g dst pid turn count).FootprintSound
  | 0, _ => noopSegment_footprintSound (g.k17Agent dst pid)
  | count + 1, turn => by
    have hsound := (g.t07_soundLaunch w).footprints (g.k17Agent dst pid)
    have hturn : (k17TurnSeg g dst pid turn).FootprintSound := by
      have h1 := hsound (.k17Wait turn ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)) (some (.of .nat g.value)))
      simpa [GlobalShape.t07Launch, g.classify_k17 dst pid, k17TurnSeg] using h1
    apply seqSegment_footprintSound (seqTurnsAux_agent g dst pid (turn + 1) count) hturn
      (seqTurnsAux_footprintSound g w dst pid count (turn + 1))
    intro σ σ₁ _ p hpread hpwrite
    obtain ⟨_, _, hread⟩ := seqTurnsAux_reads g dst pid count (turn + 1) σ₁ p hpread
    have hwr := (k17TurnSeg_footprint g dst pid turn σ).2 p hpwrite
    have hregR := tileReadAddrs_region g dst _ hread
    have hregW := tileWriteAddrs_region g dst _ hwr
    rcases hregR with hA | hB
    · exact (by decide : ("A" : RegionName) ≠ "C") (hA.symm.trans hregW)
    · exact (by decide : ("B" : RegionName) ≠ "C") (hB.symm.trans hregW)

/-- `seqGemmSegment` is `FootprintSound`, inheriting directly from `t07_soundLaunch`
and disjoint-footprint sequential segment composition. -/
theorem seqGemmSegment_footprintSound (g : GlobalShape) (w : CellWrites)
    (dst : Fin g.w) (pid : Fin g.activeCtas) :
    (seqGemmSegment g dst pid).FootprintSound := by
  have hsound := (g.t07_soundLaunch w).footprints (g.k17Agent dst pid)
  have hstart : (k17StartSeg g dst pid).FootprintSound := by
    have h1 := hsound .k17Start
    simpa [GlobalShape.t07Launch, g.classify_k17 dst pid, k17StartSeg] using h1
  apply seqSegment_footprintSound (seqTurnsAux_agent g dst pid 0 ((g.shape dst).ctaTurns pid.val))
    hstart (seqTurnsAux_footprintSound g w dst pid ((g.shape dst).ctaTurns pid.val) 0)
  intro σ _ _ p _ hpwrite
  rw [(k17StartSeg_footprint g dst pid σ).2] at hpwrite
  exact hpwrite

theorem seqGemmSegment_reads_subset (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (σ : DistState) {p : Addr} (hp : p ∈ (seqGemmSegment g dst pid).reads σ) :
    p ∈ ctaReadAddrs g dst pid := by
  dsimp only [seqGemmSegment, seqSegment] at hp
  rw [(k17StartSeg_footprint g dst pid σ).1] at hp
  rcases hp with h | h
  · cases h
  · cases hr : (k17StartSeg g dst pid).run σ with
    | none => rw [hr] at h; cases h
    | some σ₁ =>
      rw [hr] at h
      obtain ⟨k, hk, hmem⟩ := seqTurnsAux_reads g dst pid ((g.shape dst).ctaTurns pid.val) 0 σ₁ p h
      exact ⟨k, hk, by simpa using hmem⟩

theorem seqGemmSegment_writes_subset (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (σ : DistState) {p : Addr} (hp : p ∈ (seqGemmSegment g dst pid).writes σ) :
    p ∈ ctaWriteAddrs g dst pid := by
  dsimp only [seqGemmSegment, seqSegment] at hp
  rw [(k17StartSeg_footprint g dst pid σ).2] at hp
  rcases hp with h | h
  · cases h
  · cases hr : (k17StartSeg g dst pid).run σ with
    | none => rw [hr] at h; cases h
    | some σ₁ =>
      rw [hr] at h
      obtain ⟨k, hk, hmem⟩ := seqTurnsAux_writes g dst pid ((g.shape dst).ctaTurns pid.val) 0 σ₁ p h
      exact ⟨k, hk, by simpa using hmem⟩

private theorem cta_tileBacked_of_allA_B (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    {aIn bIn : Nat → Nat → Nat → ℝ} {σ : DistState}
    (hA : ∀ (r : Nat), r < g.M → ∀ k < g.K,
      σ.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)))
    (hB : ∀ (col : Nat), col < g.N → ∀ k < g.K,
      σ.cell (g.bCell dst.val col k) = MemCell.of .fp16 (some (bIn dst.val col k)))
    (t : Nat) :
    (g.shape dst).TileBacked t (σ.view (g.k17Agent dst pid))
      (fun r k => aIn (r / g.rows) (r % g.rows) k) (bIn dst.val) := by
  constructor
  · intro r _ _ hr k hk
    have hv := ViewName.visible_global (g.k17Agent dst pid) dst.val "A" (r * g.K + k)
    have hname : ViewName.name (g.k17Agent dst pid) ⟨.global dst.val, "A", r * g.K + k⟩ hv = "A" :=
      ViewName.plain_home (g.k17Agent dst pid) "A" (by decide)
    have hm := DistState.subView_mem_visible σ (c := ⟨dst.val, [pid.val, 2]⟩) rfl _ hv
    change ((σ.view (g.k17Agent dst pid)).mem "A" (r * g.K + k)).readAs .fp16 = _
    rw [DistState.view_eq_subView, ← hname]
    change ((σ.subView (g.k17Agent dst pid)).mem
      (ViewName.name (g.k17Agent dst pid) ⟨.global dst.val, "A", r * g.K + k⟩ hv)
      (⟨.global dst.val, "A", r * g.K + k⟩ : Addr).offset).readAs .fp16 = _
    rw [hm]
    change (σ.cell (g.aCell dst.val r k)).readAs .fp16 = _
    rw [hA r hr k hk]; rfl
  · intro c _ _ hc k hk
    have hv := ViewName.visible_global (g.k17Agent dst pid) dst.val "B" (c * g.K + k)
    have hname : ViewName.name (g.k17Agent dst pid) ⟨.global dst.val, "B", c * g.K + k⟩ hv = "B" :=
      ViewName.plain_home (g.k17Agent dst pid) "B" (by decide)
    have hm := DistState.subView_mem_visible σ (c := ⟨dst.val, [pid.val, 2]⟩) rfl _ hv
    change ((σ.view (g.k17Agent dst pid)).mem "B" (c * g.K + k)).readAs .fp16 = _
    rw [DistState.view_eq_subView, ← hname]
    change ((σ.subView (g.k17Agent dst pid)).mem
      (ViewName.name (g.k17Agent dst pid) ⟨.global dst.val, "B", c * g.K + k⟩ hv)
      (⟨.global dst.val, "B", c * g.K + k⟩ : Addr).offset).readAs .fp16 = _
    rw [hm]
    change (σ.cell (g.bCell dst.val c k)).readAs .fp16 = _
    rw [hB c hc k hk]; rfl

private theorem seqTurnsAux_exec (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    {aIn bIn : Nat → Nat → Nat → ℝ} :
    ∀ (count turn : Nat) (σ : DistState),
      turn + count = (g.shape dst).ctaTurns pid.val →
      (g.shape dst).WaitReady pid.val turn (σ.view (g.k17Agent dst pid)) →
      (∀ r < g.M, ∀ k < g.K,
        σ.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k))) →
      (∀ col < g.N, ∀ k < g.K,
        σ.cell (g.bCell dst.val col k) = MemCell.of .fp16 (some (bIn dst.val col k))) →
      ∃ σ', (seqTurnsAux g dst pid turn count).run σ = some σ' ∧
        (∀ p, (∀ k < count, p ∉ tileWriteAddrs g dst ((g.shape dst).tileId pid.val (turn + k))) →
          σ'.cell p = σ.cell p) ∧
        (∀ k < count,
          let t := (g.shape dst).tileId pid.val (turn + k)
          ∀ (i : Fin g.bm) (j : Fin g.bn),
            (g.shape dst).offM t + i.val < g.M → (g.shape dst).offN t + j.val < g.N →
            σ'.cell (g.cCell dst.val ((g.shape dst).offM t + i.val) ((g.shape dst).offN t + j.val)) =
              g.expectedC aIn bIn dst.val ((g.shape dst).offM t + i.val) ((g.shape dst).offN t + j.val))
  | 0, _, σ, _, _, _, _ =>
    ⟨σ, rfl, fun _ _ => rfl, fun _ hk => False.elim (Nat.not_lt_zero _ hk)⟩
  | count + 1, turn, σ, hsum, hwr, hA, hB => by
    let cfg := g.shape dst
    let a := g.k17Agent dst pid
    let t := cfg.tileId pid.val turn
    let re := cfg.rankEnd t
    have hturn : turn < (g.shape dst).ctaTurns pid.val := by omega
    have hgd : g.k17WaitGuard dst pid.val turn re (some (.of .nat g.value)) (σ.view a) :=
      ⟨hturn, le_rfl, rfl, hwr⟩
    obtain ⟨cut, hprep, hent, _, hfw, hframe, hgemm, hnext⟩ :=
      cfg.prepare_turn_finish (a := a) rfl rfl (σ.view a) pid.val turn pid.isLt hturn hwr
    have hpl : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid))
        ((g.shape dst).resumedCursor pid.val turn ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))) σ = some cut := by
      simp only [prepareLocal, Shape.k17Args, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
        guard, ite_true, bind]
      exact hprep
    have hretSome : ((g.shape dst).resumedCursor pid.val turn
        ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))).returned.isNone = Bool.false := by
      have hlt : (g.shape dst).value < 18446744073709551616 := by have := g.valFits; change g.value < _; omega
      simp [Shape.resumedCursor, Shape.waitCursor, Shape.waitSiteGroup, Shape.waitEvent,
        Cursor.resume, validResultWord, Option.filter, hlt]
    let sEnt := (σ.view a).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar g.value)
    have hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid))
        ((g.shape dst).resumedCursor pid.val turn ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))) σ =
        some (σ.setView (g.k17Agent dst pid) sEnt) := by
      unfold enterDist
      rw [hretSome]; simp only [Bool.false_eq_true, ↓reduceIte, Shape.k17Args, bind]
      change (((g.shape dst).resumedCursor pid.val turn
        ((g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn))).enter
          (σ.view (g.k17Agent dst pid))).bind _ = _
      rw [hent]; rfl
    have hvs : (σ.setView a sEnt).view a = sEnt := view_setView_of_enter (c := ⟨dst.val, [pid.val, 2]⟩) rfl σ hent
    have hcode : stepStmts cut.evaluated.code sEnt = some cut.evaluated.state :=
      Cursor.prepare_code_runs hprep hent
    let σ₁ := (σ.setView a sEnt).setView a cut.evaluated.state
    have hrun1 : (k17TurnSeg g dst pid turn).run σ = some σ₁ := by
      unfold k17TurnSeg GlobalShape.k17Program
      dsimp only
      rw [if_pos hgd]
      simp only [agentProgramLocal, hpl, hed]
      change (Segment.ofStmts a cut.evaluated.code).run (σ.setView a sEnt) = some σ₁
      rw [Segment.ofStmts_run_view, hvs, hcode]
      rfl
    have hσ1_eq : σ₁ = σ.setView a cut.evaluated.state := setView_setView σ a sEnt cut.evaluated.state
    have hσ1_cell_out : ∀ p, p ∉ tileWriteAddrs g dst t → σ₁.cell p = σ.cell p := by
      intro p hp
      rw [hσ1_eq, DistState.setView_eq_setSubView]
      by_cases hv : ViewName.Visible a p
      · rw [DistState.cell_setSubView_of_visible σ (c := ⟨dst.val, [pid.val, 2]⟩) rfl cut.evaluated.state p hv]
        have hnotMem : (ViewName.name a p hv, p.offset) ∉ cfg.tileWriteSet t := by
          intro hmem
          have hC : ViewName.name a p hv = "C" := hmem.1
          have haddr := ViewName.address_name a p hv
          rw [hC, viewName_address_plain a "C" p.offset (by decide)] at haddr
          have hpEq : p = ⟨.global dst.val, "C", p.offset⟩ := haddr.symm
          apply hp
          refine ⟨by rw [hpEq], ?_⟩
          rw [hpEq]; simpa [hC] using hmem
        rw [hframe _ _ hnotMem, DistState.view_eq_subView,
          DistState.subView_mem_visible σ (c := ⟨dst.val, [pid.val, 2]⟩) rfl p hv]
      · exact DistState.cell_setSubView_of_not_visible σ a cut.evaluated.state p hv
    have hσ1_A : ∀ r < g.M, ∀ k < g.K,
        σ₁.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)) := by
      intro r hr k hk
      rw [hσ1_cell_out _ (fun h => (by decide : ("A" : RegionName) ≠ "C") (tileWriteAddrs_region g dst t h))]
      exact hA r hr k hk
    have hσ1_B : ∀ col < g.N, ∀ k < g.K,
        σ₁.cell (g.bCell dst.val col k) = MemCell.of .fp16 (some (bIn dst.val col k)) := by
      intro col hcol k hk
      rw [hσ1_cell_out _ (fun h => (by decide : ("B" : RegionName) ≠ "C") (tileWriteAddrs_region g dst t h))]
      exact hB col hcol k hk
    have hbacked := cta_tileBacked_of_allA_B g dst pid hA hB t
    have hσ1_C : ∀ (i : Fin g.bm) (j : Fin g.bn),
        cfg.offM t + i.val < g.M → cfg.offN t + j.val < g.N →
        σ₁.cell (g.cCell dst.val (cfg.offM t + i.val) (cfg.offN t + j.val)) =
          g.expectedC aIn bIn dst.val (cfg.offM t + i.val) (cfg.offN t + j.val) := by
      intro i j hr hc
      rw [hσ1_eq]
      change (σ.setView a cut.evaluated.state).cell ⟨.global dst.val, "C", _⟩ = _
      rw [cell_setView_plain (a := a) (c := ⟨dst.val, [pid.val, 2]⟩) (r := dst.val) rfl rfl σ cut.evaluated.state "C" _ (by decide)]
      exact hgemm _ _ hbacked i j hr hc
    cases count with
    | zero =>
      refine ⟨σ₁, by simp [seqTurnsAux, seqSegment, hrun1, noopSegment], ?_, ?_⟩
      · intro p hp
        exact hσ1_cell_out p (hp 0 (Nat.zero_lt_succ _))
      · intro k hk
        have hk0 : k = 0 := Nat.lt_one_iff.mp hk
        subst hk0; exact hσ1_C
    | succ count' =>
      have hnextLt : turn + 1 < (g.shape dst).ctaTurns pid.val := by omega
      have hwrNext : cfg.WaitReady pid.val (turn + 1) (σ₁.view a) := by
        rw [dif_pos hnextLt] at hnext
        have hv1 : σ₁.view a = cut.evaluated.state :=
          DistState.view_setView_after_stepStmts (c := ⟨dst.val, [pid.val, 2]⟩) rfl (σ.setView a sEnt) _ (by rw [hvs]; exact hcode)
        rw [hv1]; exact hnext.1
      obtain ⟨σ₂, hrun2, hframe2, hC2⟩ :=
        seqTurnsAux_exec g dst pid (count' + 1) (turn + 1) σ₁ (by omega) hwrNext hσ1_A hσ1_B
      refine ⟨σ₂, ?_, ?_, ?_⟩
      · change ((k17TurnSeg g dst pid turn).run σ).bind (seqTurnsAux g dst pid (turn + 1) (count' + 1)).run = some σ₂
        rw [hrun1]; exact hrun2
      · intro p hp
        have hp2 : ∀ k < count' + 1, p ∉ tileWriteAddrs g dst (cfg.tileId pid.val ((turn + 1) + k)) := by
          intro k hk
          have := hp (k + 1) (Nat.succ_lt_succ hk)
          simpa [Nat.add_assoc, Nat.add_comm 1 k] using this
        exact (hframe2 p hp2).trans (hσ1_cell_out p (hp 0 (Nat.zero_lt_succ _)))
      · intro k hk
        cases k with
        | zero =>
          intro t0 i j hr hc
          have ht0 : t0 = t := rfl
          rw [ht0]
          have hnotLater : ∀ k' < count' + 1,
              g.cCell dst.val (cfg.offM t + i.val) (cfg.offN t + j.val) ∉
                tileWriteAddrs g dst (cfg.tileId pid.val ((turn + 1) + k')) := by
            intro k' hk' hmem
            have htLt1 : t < g.total := cfg.tile_lt_total pid.isLt hturn
            have htLt2 : cfg.tileId pid.val ((turn + 1) + k') < g.total :=
              cfg.tile_lt_total pid.isLt (by change (turn + 1) + k' < (g.shape dst).ctaTurns pid.val; omega)
            have htNe : cfg.tileId pid.val ((turn + 1) + k') ≠ t := by
              have hpos : 0 < cfg.sms.val := g.posSMS
              intro heq
              dsimp only [t, Shape.tileId] at heq
              have hmul : ((turn + 1) + k') * cfg.sms.val = turn * cfg.sms.val := by omega
              have hEq := Nat.eq_of_mul_eq_mul_right hpos hmul
              omega
            have hmem1 : (("C" : RegionName), (cfg.offM t + i.val) * g.N + (cfg.offN t + j.val)) ∈ cfg.tileWriteSet t :=
              ⟨rfl, cfg.offM t + i.val, cfg.offN t + j.val, rfl, Nat.le_add_right ..,
                Nat.add_lt_add_left i.isLt _, hr, Nat.le_add_right .., Nat.add_lt_add_left j.isLt _, hc⟩
            exact g.tileWriteSet_disjoint dst htLt2 htLt1 htNe hmem.2 hmem1
          rw [hframe2 _ hnotLater]
          exact hσ1_C i j hr hc
        | succ k' =>
          have := hC2 k' (Nat.lt_of_succ_lt_succ hk)
          simpa [Nat.add_assoc, Nat.add_comm 1 k'] using this

/-- On any state satisfying `k17StartGuard` where all `g.w` shards of `A[dst]` equal `aIn`
and `B[dst]` equals `bIn dst`, `seqGemmSegment` succeeds, preserves every cell outside
`ctaWriteAddrs g dst pid`, and writes `expectedC aIn bIn dst` to every valid lane of every
tile owned by `(dst, pid)`. -/
theorem seqGemmSegment_exec (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    {aIn bIn : Nat → Nat → Nat → ℝ} {σ : DistState}
    (hgd : g.k17StartGuard dst pid.val (σ.view (g.k17Agent dst pid)))
    (hA : ∀ r < g.M, ∀ k < g.K,
      σ.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)))
    (hB : ∀ col < g.N, ∀ k < g.K,
      σ.cell (g.bCell dst.val col k) = MemCell.of .fp16 (some (bIn dst.val col k))) :
    ∃ σ', (seqGemmSegment g dst pid).run σ = some σ' ∧
      (∀ p, p ∉ ctaWriteAddrs g dst pid → σ'.cell p = σ.cell p) ∧
      (∀ turn < (g.shape dst).ctaTurns pid.val,
        let t := (g.shape dst).tileId pid.val turn
        ∀ (i : Fin g.bm) (j : Fin g.bn),
          (g.shape dst).offM t + i.val < g.M → (g.shape dst).offN t + j.val < g.N →
          σ'.cell (g.cCell dst.val ((g.shape dst).offM t + i.val) ((g.shape dst).offN t + j.val)) =
            g.expectedC aIn bIn dst.val ((g.shape dst).offM t + i.val) ((g.shape dst).offN t + j.val)) := by
  let cfg := g.shape dst
  let a := g.k17Agent dst pid
  obtain ⟨cut0, hprep0, hmem0, _, hwr0, _⟩ :=
    cfg.prepare_start (a := a) rfl rfl (σ.view a) pid.val hgd.1 pid.isLt hgd.2.1 hgd.2.2.1 hgd.2.2.2
  have hpl0 : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start σ = some cut0 := by
    simp only [prepareLocal, Shape.k17Args, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
      guard, ite_true, bind]
    exact hprep0
  have hed0 : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid)) (g.shape dst).body.start σ = some σ := rfl
  have hcode0 := Cursor.prepare_code_runs hprep0 (show cfg.body.start.enter _ = some _ by rfl)
  let σ₁ := σ.setView a cut0.evaluated.state
  have hrun0 : (k17StartSeg g dst pid).run σ = some σ₁ := by
    unfold k17StartSeg GlobalShape.k17Program
    dsimp only; rw [if_pos hgd]
    simp only [agentProgramLocal, hpl0, hed0]
    change (Segment.ofStmts a cut0.evaluated.code).run σ = some σ₁
    rw [Segment.ofStmts_run_view, hcode0]; rfl
  have hσ1_cell : ∀ p, σ₁.cell p = σ.cell p :=
    cell_setView_of_same_mem (c := ⟨dst.val, [pid.val, 2]⟩) rfl σ hmem0
  have hσ1_vw : σ₁.view a = cut0.evaluated.state :=
    DistState.view_setView_after_stepStmts (c := ⟨dst.val, [pid.val, 2]⟩) rfl σ _ hcode0
  obtain ⟨σ₂, hrun2, hframe2, hC2⟩ :=
    seqTurnsAux_exec g dst pid (cfg.ctaTurns pid.val) 0 σ₁ (Nat.zero_add _)
      (hσ1_vw ▸ hwr0) (fun r hr k hk => by rw [hσ1_cell]; exact hA r hr k hk)
      (fun col hc k hk => by rw [hσ1_cell]; exact hB col hc k hk)
  refine ⟨σ₂, ?_, ?_, ?_⟩
  · dsimp only [seqGemmSegment, seqSegment]; rw [hrun0]; exact hrun2
  · intro p hp
    have hp' : ∀ k < cfg.ctaTurns pid.val, p ∉ tileWriteAddrs g dst (cfg.tileId pid.val (0 + k)) := by
      intro k hk hmem; exact hp ⟨k, hk, by simpa using hmem⟩
    exact (hframe2 p hp').trans (hσ1_cell p)
  · intro turn hturn
    simpa using hC2 turn hturn

/-! ### Section 3: Non-overlapped (`allgather` then `GEMM`) multi-rank `Launch` -/

/-- Program counter for the non-overlapped (`allgather` then `GEMM`) launch:
producers reuse `T07PC`, while each K17 CTA waits on all `g.w` shards (`gather 0 .. g.w - 1`)
before executing its entire pure-GEMM pass at `gather g.w`. -/
inductive SeqPC where
  | prod (pc : T07PC)
  | gather (q : Nat)

/-- Lift a `Next T07PC` into `Next SeqPC` without changing its emitted events. -/
def liftNext (nx : Next T07PC) : Next SeqPC :=
  match nx with
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => .prod (k vs))

/-- Lift a producer `AgentProgram T07PC` into `AgentProgram SeqPC`. -/
def liftProdProgram (a : Agent) (prog : AgentProgram T07PC) : AgentProgram SeqPC where
  segment
    | .prod pc => prog.segment pc
    | .gather _ => failSegment a
  next
    | .prod pc, σ => liftNext (prog.next pc σ)
    | .gather _, _ => .finish

/-- Non-overlapped K17 consumer CTA program (`allgather` then `GEMM`):
waits on every source shard `0, 1, ..., g.w - 1` (`ready[dst][q] == g.value`, `.shmem .acquire`),
and only after the full allgather on rank `dst` completes executes `seqGemmSegment` covering all
tiles of `(dst, pid)`, then finishes. -/
def seqK17Program (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas) : AgentProgram SeqPC :=
  let a := g.k17Agent dst pid
  let cfg := g.shape dst
  { segment := fun pc =>
      match pc with
      | .gather q =>
          if q < g.w then noopSegment a
          else if q = g.w then seqGemmSegment g dst pid
          else failSegment a
      | .prod _ => failSegment a
    next := fun pc _ =>
      match pc with
      | .gather q =>
          if q < g.w then
            .emitGroup ⟨a, cfg.waitEvent q, .noValue⟩ [] (fun _ => .gather (q + 1))
          else .finish
      | .prod _ => .finish }

/-- The non-overlapped (`allgather` then `GEMM`) multi-rank `Launch` on any signed T07
`GlobalShape`: identical allgather producers (`k18`, `intra`, `relayWait`, `relayPut`),
with each K17 consumer CTA gathering all `g.w` shards before running GEMM. -/
def seqLaunch (g : GlobalShape) (w : CellWrites) : Launch SeqPC where
  program a :=
    match g.classifyAgent a with
    | .k18 src i => liftProdProgram a (g.k18Program src i)
    | .intra src dst _ _ => liftProdProgram a (g.intraProgram src dst)
    | .relayWait src dst _ _ => liftProdProgram a (g.relayWaitProgram src dst)
    | .relayPut src dst _ _ => liftProdProgram a (g.relayPutProgram src dst)
    | .k17 dst pid => seqK17Program g dst pid
    | .idle => liftProdProgram a (idleProgram a)
  start a :=
    match g.classifyAgent a with
    | .k18 _ _ => some (.prod .k18Start)
    | .intra _ _ _ _ => some (.prod .intraStart)
    | .relayWait _ _ _ _ => some (.prod .relayWait)
    | .relayPut _ _ _ _ => some (.prod .relayPutWait)
    | .k17 _ _ => some (.gather 0)
    | .idle => none
  symm := fun name => name == "A" || name == "ready"
  reach := .global
  gridRank := fun _ => 2
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private theorem failSegment_footprintSound (a : Agent) : (failSegment a).FootprintSound where
  frame _ _ h := by simp [failSegment] at h
  confined _ _ h := by simp [failSegment] at h
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ h => by simp [failSegment] at h⟩

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem liftProdProgram_nextLocal {a : Agent} {prog : AgentProgram T07PC}
    (h : prog.NextLocal) : (liftProdProgram a prog).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | prod p =>
    change liftNext (prog.next p σ) = liftNext (prog.next p τ)
    rw [h p σ τ hag hl]
  | gather _ => rfl

private theorem liftProdProgram_footprints {a : Agent} {prog : AgentProgram T07PC}
    (h : ∀ pc, (prog.segment pc).FootprintSound) (pc : SeqPC) :
    ((liftProdProgram a prog).segment pc).FootprintSound := by
  cases pc with
  | prod p => exact h p
  | gather _ => exact failSegment_footprintSound a

private theorem liftProdProgram_groups {a : Agent} {prog : AgentProgram T07PC}
    (hg : ∀ pc s h t k, prog.next pc s = .emitGroup h t k → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a)
    (pc : SeqPC) (s : DistState) (h : Emission) (t : List Emission) (k : List (Option MemCell) → SeqPC)
    (he : (liftProdProgram a prog).next pc s = .emitGroup h t k) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  cases pc with
  | gather _ => cases he
  | prod p =>
    dsimp only [liftProdProgram] at he
    cases hnx : prog.next p s with
    | finish => rw [hnx] at he; cases he
    | emitGroup h' t' k' =>
      rw [hnx] at he; simp only [liftNext, Next.emitGroup.injEq] at he
      obtain ⟨rfl, rfl, _⟩ := he
      exact hg p s h' t' k' hnx

theorem classifyAgent_eq_k18 {g : GlobalShape} {a : Agent} {src : Fin g.w} {i : Fin (g.n - 1)}
    (hcls : g.classifyAgent a = .k18 src i) : a = g.k18Agent src i := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 0] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls; cases hcls; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls
    | [_, 1] | [_, 2] | [_, 3] | [_, 4] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls

theorem classifyAgent_eq_intra {g : GlobalShape} {a : Agent} {src dst : Fin g.w}
    {hn : src.val / g.l = dst.val / g.l} {hne : src ≠ dst}
    (hcls : g.classifyAgent a = .intra src dst hn hne) : a = g.intraAgent src dst := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 1] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls; cases hcls; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 2] | [_, 3] | [_, 4] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls

theorem classifyAgent_eq_k17 {g : GlobalShape} {a : Agent} {dst : Fin g.w} {pid : Fin g.activeCtas}
    (hcls : g.classifyAgent a = .k17 dst pid) : a = g.k17Agent dst pid := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 2] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls; cases hcls; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 1] | [_, 3] | [_, 4] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls

theorem classifyAgent_eq_relayWait {g : GlobalShape} {a : Agent} {src dst : Fin g.w}
    {hn : src.val / g.l ≠ dst.val / g.l} {hl : src.val % g.l ≠ dst.val % g.l}
    (hcls : g.classifyAgent a = .relayWait src dst hn hl) : a = g.relayWaitAgent src dst := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 3] =>
      dsimp only [GlobalShape.classifyAgent] at hcls
      split_ifs at hcls with hs hd hnode hloc hr; cases hcls
      unfold GlobalShape.relayWaitAgent
      have hp0 : p0 = p0 / g.w * g.w + p0 % g.w := by rw [Nat.mul_comm]; exact (Nat.div_add_mod p0 g.w).symm
      cases hr; simp only [← hp0]; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 1] | [_, 2] | [_, 4] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls

theorem classifyAgent_eq_relayPut {g : GlobalShape} {a : Agent} {src dst : Fin g.w}
    {hn : src.val / g.l ≠ dst.val / g.l} {hl : src.val % g.l ≠ dst.val % g.l}
    (hcls : g.classifyAgent a = .relayPut src dst hn hl) : a = g.relayPutAgent src dst := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p0, 4] =>
      dsimp only [GlobalShape.classifyAgent] at hcls
      split_ifs at hcls with hs hd hnode hloc hr; cases hcls
      unfold GlobalShape.relayPutAgent
      have hp0 : p0 = p0 / g.w * g.w + p0 % g.w := by rw [Nat.mul_comm]; exact (Nat.div_add_mod p0 g.w).symm
      cases hr; simp only [← hp0]; rfl
    | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls
    | [_, 0] | [_, 1] | [_, 2] | [_, 3] => dsimp only [GlobalShape.classifyAgent] at hcls; split_ifs at hcls
  | rank _ | group _ _ | thread _ _ _ => simp only [GlobalShape.classifyAgent] at hcls; cases hcls

/-- `seqLaunch` is a `SoundLaunch` for every signed T07 `GlobalShape`. -/
theorem seq_soundLaunch (g : GlobalShape) (w : CellWrites) : SoundLaunch (seqLaunch g w) := by
  have hT07 := g.t07_soundLaunch w
  have hemitSelf : ∀ (a : Agent) (pc : SeqPC) (s : DistState) (h : Emission) (t : List Emission) k,
      ((seqLaunch g w).program a).next pc s = .emitGroup h t k →
      t = [] ∧ h.actor = a ∧ (∃ c : Cta, a = .cta c) := by
    intro a pc s h t k hnx
    dsimp only [seqLaunch] at hnx
    cases hcls : g.classifyAgent a with
    | idle => cases pc <;> simp [hcls, liftProdProgram, GlobalShape.idleProgram, liftNext] at hnx
    | k18 src i =>
      have ha := classifyAgent_eq_k18 hcls
      cases pc with
      | gather _ => simp [hcls, liftProdProgram] at hnx
      | prod p =>
        cases p <;> simp [hcls, liftProdProgram, GlobalShape.k18Program, liftNext] at hnx
        rcases hnx with ⟨rfl, rfl, _⟩
        exact ⟨rfl, ha.symm, ⟨⟨src.val, [i.val, 0]⟩, ha⟩⟩
    | intra src dst hnode hne =>
      have ha := classifyAgent_eq_intra hcls
      cases pc with
      | gather _ => simp [hcls, liftProdProgram] at hnx
      | prod p =>
        cases p <;> simp [hcls, liftProdProgram, GlobalShape.intraProgram, liftNext] at hnx
        rcases hnx with ⟨rfl, rfl, _⟩
        exact ⟨rfl, ha.symm, ⟨⟨src.val, [dst.val, 1]⟩, ha⟩⟩
    | relayWait src dst hnode hloc =>
      have ha := classifyAgent_eq_relayWait hcls
      cases pc with
      | gather _ => simp [hcls, liftProdProgram] at hnx
      | prod p =>
        cases p <;> simp [hcls, liftProdProgram, GlobalShape.relayWaitProgram, liftNext] at hnx
        · rcases hnx with ⟨rfl, rfl, _⟩; exact ⟨rfl, ha.symm, ⟨_, ha⟩⟩
        · rcases hnx with ⟨rfl, rfl, _⟩; exact ⟨rfl, ha.symm, ⟨_, ha⟩⟩
    | relayPut src dst hnode hloc =>
      have ha := classifyAgent_eq_relayPut hcls
      cases pc with
      | gather _ => simp [hcls, liftProdProgram] at hnx
      | prod p =>
        cases p <;> simp [hcls, liftProdProgram, GlobalShape.relayPutProgram, liftNext] at hnx
        · rcases hnx with ⟨rfl, rfl, _⟩; exact ⟨rfl, ha.symm, ⟨_, ha⟩⟩
        · rcases hnx with ⟨rfl, rfl, _⟩; exact ⟨rfl, ha.symm, ⟨_, ha⟩⟩
    | k17 dst pid =>
      have ha := classifyAgent_eq_k17 hcls
      cases pc with
      | prod _ => simp [hcls, seqK17Program] at hnx
      | gather q =>
        simp only [hcls, seqK17Program] at hnx
        split_ifs at hnx with hq
        simp only [Next.emitGroup.injEq] at hnx
        rcases hnx with ⟨rfl, rfl, _⟩
        exact ⟨rfl, ha.symm, ⟨_, ha⟩⟩
  have howner : ∀ {s : DistState} {sched} {f : Config SeqPC},
      Run (seqLaunch g w) ((seqLaunch g w).initial s) sched f →
      (∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ c : Cta, a = .cta c) ∧
      (∀ a h t k, f.pc a = some (.waiting h t k) → t = [] ∧ h.actor = a ∧ ∃ c : Cta, a = .cta c) := by
    intro s sched f hrun
    have go : ∀ {s0 s1 : Config SeqPC} {ds}, Run (seqLaunch g w) s0 ds s1 →
        (∀ x ∈ s0.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ c : Cta, a = .cta c) →
        (∀ a h t k, s0.pc a = some (.waiting h t k) → t = [] ∧ h.actor = a ∧ ∃ c : Cta, a = .cta c) →
        (∀ a pc, s0.pc a = some (.ready pc) → ∃ c : Cta, a = .cta c) →
        (∀ x ∈ s1.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ c : Cta, a = .cta c) ∧
        (∀ a h t k, s1.pc a = some (.waiting h t k) → t = [] ∧ h.actor = a ∧ ∃ c : Cta, a = .cta c) := by
      intro s0 s1 ds hr
      induction hr with
      | nil _ => intro h1 h2 _; exact ⟨h1, h2⟩
      | @cons s0 _ _ _ _ st _ ih =>
        intro h1 h2 h3
        apply ih
        · intro x hx a hprog
          cases st with
          | @segment a0 pc0 seg _ atPC _ _ _ _ =>
            rcases List.mem_append.mp hx with h | h
            · exact h1 x h a hprog
            · simp only [List.mem_singleton] at h; subst h
              simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog
              exact ⟨rfl, h3 a0 pc0 atPC⟩
          | @fire a0 h0 t0 k0 fin vs atPC _ fg =>
            obtain ⟨rfl, hact, hcta⟩ := h2 a0 h0 t0 k0 atPC
            cases fg with
            | cons _ _ _ _ fg1 =>
              cases fg1
              rcases List.mem_append.mp hx with h | h
              · exact h1 x h a hprog
              · simp only [List.mem_singleton] at h; subst h
                simp only [Occurrence.program?, Option.some.injEq] at hprog; subst hprog
                exact ⟨hact, hcta⟩
          | deliver _ _ _ _ _ _ _ =>
            rcases List.mem_append.mp hx with h | h
            · exact h1 x h a hprog
            · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.program?] at hprog
        · intro a h t k hpc
          cases st with
          | @segment a0 pc0 _ _ _ _ _ _ _ =>
            by_cases ha : a = a0
            · subst ha; simp only [Function.update_self] at hpc
              cases hnx : ((seqLaunch g w).program a).next pc0 s0.mem with
              | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
              | emitGroup h' t' k' =>
                rw [hnx] at hpc; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, rfl, rfl⟩ := hpc
                exact hemitSelf a pc0 s0.mem h' t' k' hnx
            · simp [Function.update_of_ne ha] at hpc; exact h2 a h t k hpc
          | @fire a0 _ _ _ _ _ _ _ _ =>
            by_cases ha : a = a0
            · subst ha; simp at hpc
            · simp [Function.update_of_ne ha] at hpc; exact h2 a h t k hpc
          | deliver _ _ _ _ _ _ _ => exact h2 a h t k hpc
        · intro a pc hpc
          cases st with
          | @segment a0 pc0 _ _ atPC _ _ _ _ =>
            by_cases ha : a = a0
            · subst ha; exact h3 a pc0 atPC
            · simp [Function.update_of_ne ha] at hpc; exact h3 a pc hpc
          | @fire a0 h0 t0 k0 _ _ atPC _ _ =>
            by_cases ha : a = a0
            · subst ha; exact (h2 a h0 t0 k0 atPC).2.2
            · simp [Function.update_of_ne ha] at hpc; exact h3 a pc hpc
          | deliver _ _ _ _ _ _ _ => exact h3 a pc hpc
    refine go hrun (fun _ h => by simp [Launch.initial] at h) (fun _ _ _ _ h => by simp [Launch.initial] at h) ?_
    intro a pc hpc
    simp only [Launch.initial, Option.map_eq_some_iff] at hpc
    obtain ⟨_, hst, _⟩ := hpc
    dsimp only [seqLaunch] at hst
    cases hcls : g.classifyAgent a with
    | idle => simp [hcls] at hst
    | _ =>
      cases a with
      | cta c => exact ⟨c, rfl⟩
      | rank _ | group _ _ | thread _ _ _ => simp [GlobalShape.classifyAgent] at hcls
  constructor
  · intro a
    dsimp only [seqLaunch]
    cases hcls : g.classifyAgent a with
    | k18 src i =>
      exact liftProdProgram_nextLocal (by simpa [GlobalShape.t07Launch, hcls] using hT07.localNext a)
    | intra src dst _ _ =>
      exact liftProdProgram_nextLocal (by simpa [GlobalShape.t07Launch, hcls] using hT07.localNext a)
    | relayWait src dst _ _ =>
      exact liftProdProgram_nextLocal (by simpa [GlobalShape.t07Launch, hcls] using hT07.localNext a)
    | relayPut src dst _ _ =>
      exact liftProdProgram_nextLocal (by simpa [GlobalShape.t07Launch, hcls] using hT07.localNext a)
    | idle =>
      exact liftProdProgram_nextLocal (by simpa [GlobalShape.t07Launch, hcls] using hT07.localNext a)
    | k17 dst pid =>
      intro pc σ τ _ _; rfl
  · intro a pc
    dsimp only [seqLaunch]
    cases hcls : g.classifyAgent a with
    | k18 src i =>
      exact liftProdProgram_footprints (fun p => by simpa [GlobalShape.t07Launch, hcls] using hT07.footprints a p) pc
    | intra src dst _ _ =>
      exact liftProdProgram_footprints (fun p => by simpa [GlobalShape.t07Launch, hcls] using hT07.footprints a p) pc
    | relayWait src dst _ _ =>
      exact liftProdProgram_footprints (fun p => by simpa [GlobalShape.t07Launch, hcls] using hT07.footprints a p) pc
    | relayPut src dst _ _ =>
      exact liftProdProgram_footprints (fun p => by simpa [GlobalShape.t07Launch, hcls] using hT07.footprints a p) pc
    | idle =>
      exact liftProdProgram_footprints (fun p => by simpa [GlobalShape.t07Launch, hcls] using hT07.footprints a p) pc
    | k17 dst pid =>
      cases pc with
      | prod _ => exact failSegment_footprintSound (g.k17Agent dst pid)
      | gather q =>
        dsimp only [seqK17Program]
        split_ifs
        · exact noopSegment_footprintSound _
        · exact seqGemmSegment_footprintSound g w dst pid
        · exact failSegment_footprintSound _
  · intro a c hst hcta
    have hst' : ((g.t07Launch w).start a).isSome = Bool.true := by
      dsimp only [seqLaunch] at hst
      dsimp only [GlobalShape.t07Launch]
      cases hcls : g.classifyAgent a <;> simp [hcls] at hst ⊢
    exact hT07.pidLength a c hst' hcta
  · intro a pc s h t k hnx
    obtain ⟨rfl, hact, _⟩ := hemitSelf a pc s h t k hnx
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx; subst hx
    rw [hact]; exact agent_within_refl a
  · intro s sched f hrun x hx y hy a hpx hpy
    obtain ⟨hown, _⟩ := howner hrun
    rw [(hown x hx a hpx).1, (hown y hy a hpy).1]
    exact Or.inl (agent_within_refl a)
  · intro s sched f hrun x hx y hy c grp th hxo _ a _ hpx _
    obtain ⟨hown, _⟩ := howner hrun
    obtain ⟨hxa, ⟨c', hc'⟩⟩ := hown x hx a hpx
    rw [hxa, hc'] at hxo; cases hxo
  · intro s sched f hrun pre x post htr c hbar
    have hnoBar : ∀ {s0 s1 : Config SeqPC} {ds}, Run (seqLaunch g w) s0 ds s1 →
        (∀ e ∈ s0.trace, (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ cmp n m, e.2 = .wait c cmp n m → False)) →
        (∀ a0 h0 t0 k0, s0.pc a0 = some (.waiting h0 t0 k0) →
          t0 = [] ∧ (∀ b, h0.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ cmp n m, h0.event = .wait c cmp n m → False) ∧
          (∀ tr, h0.event = .initiate tr → ∀ b ∈ tr.completion, ¬ b.counter.IsBarrier)) →
        (∀ o ∈ s0.pending, ∀ b ∈ o.transfer.completion, ¬ b.counter.IsBarrier) →
        (∀ e ∈ s1.trace, (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ cmp n m, e.2 = .wait c cmp n m → False)) := by
      intro s0 s1 ds r
      induction r with
      | nil _ => intro h1 _ _; exact h1
      | @cons s0 _ _ _ _ st _ ih =>
        intro h1 h2 h3
        apply ih
        · intro e he
          cases st with
          | segment _ _ _ _ _ =>
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
              List.filterMap_nil, Occurrence.event?, List.append_nil] at he
            exact h1 e he
          | @fire a0 h0 t0 k0 fin vs atPC _ fg =>
            obtain ⟨rfl, hb0, hw0, _⟩ := h2 a0 h0 t0 k0 atPC
            cases fg with
            | cons _ _ _ f0 fg1 =>
              cases fg1
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                List.filterMap_nil, Occurrence.event?, List.mem_append, List.mem_singleton] at he
              rcases he with he | rfl
              · exact h1 e he
              · exact ⟨hb0, hw0⟩
          | @deliver pre0 post0 o0 b0 _ hpend hcomp _ _ _ _ _ =>
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
              List.filterMap_nil, Occurrence.event?, List.mem_append, List.mem_singleton] at he
            rcases he with he | rfl
            · exact h1 e he
            · refine ⟨fun b hb => ?_, fun _ _ _ h => by cases h⟩
              simp [Event.bump?, hcomp] at hb; subst hb
              exact h3 o0 (by rw [hpend]; simp) b0 hcomp
        · intro a0 h0 t0 k0 hpc
          cases st with
          | @segment a1 pc1 _ _ _ _ _ _ _ =>
            by_cases ha : a0 = a1
            · subst ha; simp only [Function.update_self] at hpc
              cases hnx : ((seqLaunch g w).program a0).next pc1 s0.mem with
              | finish => rw [hnx] at hpc; simp [Next.cursor] at hpc
              | emitGroup h1' t1' k1' =>
                rw [hnx] at hpc; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, rfl, rfl⟩ := hpc
                dsimp only [seqLaunch] at hnx
                cases hcls : g.classifyAgent a0 with
                | idle => cases pc1 <;> simp [hcls, liftProdProgram, GlobalShape.idleProgram, liftNext] at hnx
                | k18 src i =>
                  cases pc1 with
                  | gather _ => simp [hcls, liftProdProgram] at hnx
                  | prod p =>
                    cases p <;> simp [hcls, liftProdProgram, GlobalShape.k18Program, liftNext] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ h => by cases h),
                      (fun tr htr b hb => by cases htr; simp [GlobalShape.copyTransfer] at hb; subst hb; simp [Counter.IsBarrier])⟩
                | intra src dst _ _ =>
                  cases pc1 with
                  | gather _ => simp [hcls, liftProdProgram] at hnx
                  | prod p =>
                    cases p <;> simp [hcls, liftProdProgram, GlobalShape.intraProgram, liftNext] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ h => by cases h),
                      (fun tr htr b hb => by cases htr; simp [GlobalShape.copyTransfer] at hb; subst hb; simp [Counter.IsBarrier])⟩
                | relayWait src dst _ _ =>
                  cases pc1 with
                  | gather _ => simp [hcls, liftProdProgram] at hnx
                  | prod p =>
                    cases p <;> simp [hcls, liftProdProgram, GlobalShape.relayWaitProgram, liftNext] at hnx
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb),
                        (fun _ _ _ h => by cases h; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar),
                        (fun _ h => by cases h)⟩
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at hb; subst hb; simp [Counter.IsBarrier]),
                        (fun _ _ _ h => by simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at h),
                        (fun _ h => by simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at h)⟩
                | relayPut src dst _ _ =>
                  cases pc1 with
                  | gather _ => simp [hcls, liftProdProgram] at hnx
                  | prod p =>
                    cases p <;> simp [hcls, liftProdProgram, GlobalShape.relayPutProgram, liftNext] at hnx
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hb),
                        (fun _ _ _ h => by simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at h; cases h.1; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar),
                        (fun _ h => by simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at h)⟩
                    · rcases hnx with ⟨rfl, rfl, _⟩
                      exact ⟨rfl, (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ h => by cases h),
                        (fun tr htr b hb => by cases htr; simp [GlobalShape.copyTransfer] at hb; subst hb; simp [Counter.IsBarrier])⟩
                | k17 dst pid =>
                  cases pc1 with
                  | prod _ => simp [hcls, seqK17Program] at hnx
                  | gather q =>
                    simp only [hcls, seqK17Program] at hnx
                    split_ifs at hnx with hq
                    simp only [Next.emitGroup.injEq] at hnx
                    rcases hnx with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, (fun b hb => by simp [Event.bump?, Shape.waitEvent] at hb),
                      (fun _ _ _ h => by simp [Shape.waitEvent] at h; cases h.1; exact (by simp [Counter.IsBarrier] : ¬ (Counter.word _).IsBarrier) hbar),
                      (fun _ h => by simp [Shape.waitEvent] at h)⟩
            · simp [Function.update_of_ne ha] at hpc; exact h2 a0 h0 t0 k0 hpc
          | @fire a1 _ _ _ _ _ _ _ _ =>
            by_cases ha : a0 = a1
            · subst ha; simp at hpc
            · simp [Function.update_of_ne ha] at hpc; exact h2 a0 h0 t0 k0 hpc
          | deliver _ _ _ _ _ _ _ => exact h2 a0 h0 t0 k0 hpc
        · intro o ho b hb
          cases st with
          | segment _ _ _ _ _ => exact h3 o ho b hb
          | @fire a0 h0 t0 k0 _ _ atPC _ fg =>
            obtain ⟨rfl, _, _, htr0⟩ := h2 a0 h0 t0 k0 atPC
            cases fg with
            | cons _ _ _ f0 fg1 =>
              cases fg1
              cases f0 with
              | initiate _ tr _ =>
                rcases List.mem_cons.mp ho with rfl | ho'
                · exact htr0 tr rfl b hb
                · exact h3 o ho' b hb
              | _ => exact h3 o ho b hb
          | deliver hpend _ _ _ _ _ _ =>
            exact h3 o (by rw [hpend]; simp at ho ⊢; tauto) b hb
    have hxMem : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨hb, hw⟩ := hnoBar hrun (fun _ h => by simp [Launch.initial, Machine.trace] at h)
      (fun _ _ _ _ h => by simp [Launch.initial] at h) (fun _ h => by simp [Launch.initial] at h) x hxMem
    exact ⟨fun b hbm hbc => False.elim (hb b hbm (hbc ▸ hbar)),
      fun cmp n m _ hwait _ => False.elim (hw cmp n m hwait)⟩

#axiomsClean seqGemmSegment_footprintSound
#axiomsClean seq_soundLaunch
#print_trust_assumptions seqGemmSegment_footprintSound
#print_trust_assumptions seq_soundLaunch

end
end VeriTile.Bench.Equiv.AgGemmOverlap
