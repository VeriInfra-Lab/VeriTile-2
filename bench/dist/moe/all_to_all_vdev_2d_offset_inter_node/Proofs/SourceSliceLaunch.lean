import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceSliceLowering

/-!
# D3 Real Source-Slice-Derived Whole Launch (`#1534`)

Builds the 2x2 inter-node all-to-all launch (`sourceSliceLaunch`) directly from the lowered
compiled source slices of `RepairedSourceCuts.lean` (`c8ZeroSlice`, `openPeBarSlice`, `gr1Slice`,
`metaExchangeSlice`, `hop1PutSlice`, `hop1PushTailSlice`, `c3MetaWaitSlice`, `c4RelayWaitSlice`,
`c11FwdPutSlice`, `c11QuietSignalSlice`, `gr2Slice`, `c12C14WaitsSlice`, `closeBarSlice`, plus
negative-control slices `hop1PushTailNoQuietSlice` and `c11WrongValSlice`).

Key properties established in this module:
1. **Direct slice execution (`srcMetaPlan`, `srcPushPlan`):** all 11 static comm/sync/zeroing/wait/
   barrier/warp-meta slices are lowered directly via `cursorFlatEvents` (`projectFlat`) inside the
   launch definition itself, using the real source regions (`signal_pad`, `transfer_buffer`,
   `in_splits_offsets`, `trans_in_splits_offsets`, `recv_splits_offsets`, `relay_splits`,
   `out_splits`, `input`, `output`), real signal ops (`SET 0`, `SET 1`/`EQ 1` on `fwd_signal`,
   `ADD 1`/`GE 1` on `per_node_data_signal`, `ADD 1`/`EQ 8` on `signal_pad[0]`), and real
   warp-level `metaWarp r = .group ⟨r, [0]⟩ 0` for `metaExchangeSlice`.
2. **Exact lowering correspondence (`srcMetaPlan_eq_explicit`, `srcPushPlan_eq_explicit`):** proved
   by rewriting with all 11 `src_*_lowers` theorems from `SourceSliceLowering.lean` (so mutating
   any compiled slice in `RepairedSourceCuts.lean` directly alters `sourceSliceLaunch` and breaks
   the launch and refinement proofs).
3. **Dynamic-load slice correspondence (`sourceSliceLaunch_hop1Put_matches_cursor_noIntraNeg`,
   `sourceSliceLaunch_c11FwdPut_matches_cursor_noIntraNeg`):** connects the 24 Hop-1 events and
   12 C11 Hop-2 events directly to `Cursor.prepare`/`Cursor.resume` execution of the compiled
   `hop1PutSlice` and `c11FwdPutSlice` bodies.
4. **Unconditional 7-field `SoundLaunch` (`sourceSliceLaunch_sound`):** proved for all 5 modes
   (`.verbatim`, `.splitMeta`, `.noC2Quiet`, `.dropC4`, `.wrongFwdSig`), arbitrary `reach`, `p`, `w`,
   including `groups` and `nestedPath` for warp-level `metaWarp r` inside `metaCta r`, and M2
   `RosterDiscipline` on `peBar` and `gridBar 0..3` (zero `intraBar`).
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLaunch

open VeriTile.Dist
open VeriTile.Triton
open VeriTile.Dist.Frontend
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceNegative
open VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLowering

/-! ## 1. Launch Modes & Local Compute/Pull Segments on Real Source Regions -/

/-- Modes of the real source-slice-derived launch. -/
inductive SourceLaunchMode where
  /-- Exact verbatim protocol from the repaired source slices: single `signal_pad`, `SET 1`/`EQ 1`
  on `fwd_signal`, `ADD 1`/`GE 1` on `per_node_data_signal`, warp-level `metaExchangeSlice`
  targeting single counter `signal_pad[0]` waited `EQ 8` in C3 & C14, and C8 `SET 0` zeroing. -/
  | verbatim
  /-- Identical compiled source slices for C8, openPeBar, GR1, Hop-1 + C10 + C2 tail, C4,
  C11 Hop-2 + `SET 1` `fwd_signal`, GR2, C12 `EQ 1` `fwd_signal`, closeBar, and warp-level metadata
  puts, differing only in splitting the 8 metadata signal words onto disjoint `signal_pad[7..14]`
  (zeroed by C8, waited `GE 1` in C3 & C14) so full zero-`CountingEdge` `ImplementsAll` holds. -/
  | splitMeta
  /-- Negative Control 1 (C2): runs compiled `hop1PushTailNoQuietSlice` (omitting `quiet()`). -/
  | noC2Quiet
  /-- Negative Control 2 (C4): omits `c4RelayWaitSlice` before `c11FwdPutSlice`. -/
  | dropC4
  /-- Negative Control 3 (SET/EQ sharpness): runs compiled `c11WrongValSlice` (`SET 2` instead of
  `SET 1`) against `c12C14WaitsSlice`'s `EQ 1` wait. -/
  | wrongFwdSig
deriving DecidableEq, Repr

/-- Decode a non-negative integer stored in an `.i32` (`TileDType.int`) source metadata cell. -/
def readIntNatOr0 : MemCell → Nat
  | .of .int z => z.toNat
  | _ => 0

@[simp] theorem readIntNatOr0_int_nat (n : Nat) :
    readIntNatOr0 (.of .int (Int.ofNat n)) = n := rfl

/-- Standard `BlockState` with `numPids 0 = 2` (2 CTAs per PE). -/
def srcDefaultBlockState : BlockState :=
  { (default : BlockState) with numPids := fun ax => if ax = 0 then 2 else 1 }

/-- Pure no-op segment on agent `a`. -/
def srcNoopSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem srcNoopSeg_footprintSound (a : Agent) : (srcNoopSeg a).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by
    cases h
    exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ _ _ hl := ⟨rfl, rfl, fun _ h => by
    cases h; exact ⟨_, rfl, fun _ hp => False.elim hp, hl⟩⟩

theorem agentRole_eq_true {a : Agent} {r : Fin 4} (h : agentRole a = some (Bool.true, r)) :
    a = metaCta r := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pd⟩
    cases pd with
    | nil => simp [agentRole] at h
    | cons x xs =>
      cases xs with
      | cons _ _ => simp [agentRole] at h
      | nil =>
        cases x with
        | zero =>
          simp only [agentRole] at h
          split_ifs at h with hr
          cases h; rfl
        | succ n =>
          cases n with
          | zero =>
            simp only [agentRole] at h
            split_ifs at h with hr <;> cases h
          | succ _ => simp [agentRole] at h
  | _ => simp [agentRole] at h

theorem agentRole_eq_false {a : Agent} {r : Fin 4} (h : agentRole a = some (Bool.false, r)) :
    a = pushCta r := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pd⟩
    cases pd with
    | nil => simp [agentRole] at h
    | cons x xs =>
      cases xs with
      | cons _ _ => simp [agentRole] at h
      | nil =>
        cases x with
        | zero =>
          simp only [agentRole] at h
          split_ifs at h with hr <;> cases h
        | succ n =>
          cases n with
          | zero =>
            simp only [agentRole] at h
            split_ifs at h with hr
            cases h; rfl
          | succ _ => simp [agentRole] at h
  | _ => simp [agentRole] at h

private theorem agent_within_refl' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem plain_src_addr_cta (r : Fin 4) (pid : Nat) (reg : RegionName) (off : Nat)
    (hreg : reg = "in_splits_offsets" ∨ reg = "trans_in_splits_offsets" ∨
            reg = "recv_splits_offsets" ∨ reg = "relay_splits" ∨
            reg = "out_splits" ∨ reg = "transfer_buffer" ∨ reg = "output") :
    ViewName.address (.cta ⟨r.val, [pid]⟩) reg off = ⟨.global r.val, reg, off⟩ := by
  have hchar : reg.name.toList.head? ≠ some '@' := by
    rcases hreg with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  have hplain := ViewName.plain_home (.cta ⟨r.val, [pid]⟩) reg hchar
  have haddr := ViewName.address_name (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, reg, off⟩
    (ViewName.visible_global (.cta ⟨r.val, [pid]⟩) r.val reg off)
  change ViewName.address (.cta ⟨r.val, [pid]⟩)
    (ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global r.val) reg) off =
    ⟨.global r.val, reg, off⟩ at haddr
  have hof : ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global r.val) reg = reg := hplain
  rwa [hof] at haddr

private theorem src_copyCtaOf_eq_cta (d : Fin 4) (srcLr : Fin 2) :
    copyCtaOf d srcLr = .cta ⟨d.val, [srcLr.val]⟩ := by
  fin_cases srcLr <;> rfl

/-- Local `buildMeta` segment on real source regions (`in_splits_offsets[0..3]` →
`in_splits_offsets[4..7]` and `trans_in_splits_offsets[4..7]`, `.int` cells). -/
def srcBuildMetaReads (r : Fin 4) : Set Addr :=
  { q | ∃ d : Fin 4, q = srcInSplitsCell r d }

def srcBuildMetaWrites (r : Fin 4) : Set Addr :=
  { q | (∃ d : Fin 4, q = srcInOffCell r d) ∨ (∃ d : Fin 4, q = srcPerNodeOffCell r d) }

noncomputable def srcBuildMetaState (r : Fin 4) (σ : DistState) : DistState :=
  let b := σ.view (metaCta r)
  let cnt : Nat → Nat := fun k =>
    if k < 4 then readIntNatOr0 (b.mem "in_splits_offsets" k) else 0
  let mem' : RegionName → Nat → MemCell := fun reg off =>
    if reg = "in_splits_offsets" ∧ 4 ≤ off ∧ off < 8 then
      .of .int (Int.ofNat (prefixSum cnt (off - 4)))
    else if reg = "trans_in_splits_offsets" ∧ 4 ≤ off ∧ off < 8 then
      .of .int (Int.ofNat (if (off - 4) % 2 = 0 then 0 else cnt (off - 5)))
    else b.mem reg off
  σ.setView (metaCta r) { b with mem := mem' }

noncomputable def srcBuildMetaSeg (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (srcBuildMetaState r σ)
  reads _ := srcBuildMetaReads r
  writes _ := srcBuildMetaWrites r

theorem srcBuildMetaState_cell (r : Fin 4) (σ : DistState) (q : Addr) :
    (srcBuildMetaState r σ).cell q =
      let cnt : Nat → Nat := fun k =>
        if h : k < 4 then readIntNatOr0 (σ.cell (srcInSplitsCell r ⟨k, h⟩)) else 0
      if q.space = .global r.val ∧ q.region = "in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8 then
        .of .int (Int.ofNat (prefixSum cnt (q.offset - 4)))
      else if q.space = .global r.val ∧ q.region = "trans_in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8 then
        .of .int (Int.ofNat (if (q.offset - 4) % 2 = 0 then 0 else cnt (q.offset - 5)))
      else σ.cell q := by
  unfold srcBuildMetaState
  rw [DistState.setView_eq_setSubView]
  have hcnt : (fun k => if k < 4 then readIntNatOr0 ((σ.view (metaCta r)).mem "in_splits_offsets" k) else 0) =
      (fun k => if h : k < 4 then readIntNatOr0 (σ.cell (srcInSplitsCell r ⟨k, h⟩)) else 0) := by
    funext k; by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readIntNatOr0 (σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "in_splits_offsets" k)) = _
      rw [plain_src_addr_cta r 0 "in_splits_offsets" k (Or.inl rfl)]; rfl
    · simp [hk]
  by_cases hvis : ViewName.Visible (metaCta r) q
  · rw [DistState.cell_setSubView_of_visible σ (c := ⟨r.val, [0]⟩) rfl _ q hvis]
    dsimp only
    rw [hcnt]
    by_cases h1 : q.space = .global r.val ∧ q.region = "in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8
    · obtain ⟨hs, hreg, hlo, hhi⟩ := h1
      have hvn : ViewName.name (metaCta r) q hvis = "in_splits_offsets" := by
        cases q with | mk sp rg off =>
        dsimp only at hs hreg; subst hs; subst hreg
        exact ViewName.plain_home (metaCta r) "in_splits_offsets" (by decide)
      simp only [hs, hreg, hlo, hhi, hvn, and_self, ↓reduceIte]
    · by_cases h2 : q.space = .global r.val ∧ q.region = "trans_in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8
      · obtain ⟨hs, hreg, hlo, hhi⟩ := h2
        have hvn : ViewName.name (metaCta r) q hvis = "trans_in_splits_offsets" := by
          cases q with | mk sp rg off =>
          dsimp only at hs hreg; subst hs; subst hreg
          exact ViewName.plain_home (metaCta r) "trans_in_splits_offsets" (by decide)
        have hne : ({ name := "trans_in_splits_offsets" } : RegionName) ≠ { name := "in_splits_offsets" } := by decide
        simp only [hs, hreg, hlo, hhi, hvn, hne, false_and, and_false, and_self, ↓reduceIte]
        rw [congrFun hcnt (q.offset - 5)]
      · have hne1 : ¬ (ViewName.name (metaCta r) q hvis = "in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8) := by
          rintro ⟨hvn, hlo, hhi⟩
          have haddr := ViewName.address_name (metaCta r) q hvis
          rw [hvn] at haddr
          change ViewName.address (.cta ⟨r.val, [0]⟩) "in_splits_offsets" q.offset = q at haddr
          rw [plain_src_addr_cta r 0 "in_splits_offsets" q.offset (Or.inl rfl)] at haddr
          exact h1 ⟨by rw [← haddr], by rw [← haddr], hlo, hhi⟩
        have hne2 : ¬ (ViewName.name (metaCta r) q hvis = "trans_in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8) := by
          rintro ⟨hvn, hlo, hhi⟩
          have haddr := ViewName.address_name (metaCta r) q hvis
          rw [hvn] at haddr
          change ViewName.address (.cta ⟨r.val, [0]⟩) "trans_in_splits_offsets" q.offset = q at haddr
          rw [plain_src_addr_cta r 0 "trans_in_splits_offsets" q.offset (Or.inr (Or.inl rfl))] at haddr
          exact h2 ⟨by rw [← haddr], by rw [← haddr], hlo, hhi⟩
        simp only [h1, h2, hne1, hne2, ↓reduceIte]
        rw [DistState.view_eq_subView]
        exact DistState.subView_mem_visible σ (c := ⟨r.val, [0]⟩) rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (metaCta r) _ q hvis]
    have hns : q.space ≠ .global r.val := fun hs =>
      hvis (by cases q; dsimp only at hs; subst hs; exact ViewName.visible_global (metaCta r) r.val _ _)
    simp [hns]

theorem srcBuildMetaState_inOff (p : Params) (r d : Fin 4) (σ : DistState)
    (hin : ∀ k : Fin 4, σ.cell (srcInSplitsCell r k) = .of .int (Int.ofNat (p.count r k))) :
    (srcBuildMetaState r σ).cell (srcInOffCell r d) = .of .int (Int.ofNat (p.sendOffset r d)) := by
  rw [srcBuildMetaState_cell]
  have hlo : 4 ≤ 4 + d.val := by omega
  have hhi : 4 + d.val < 8 := by have := d.isLt; omega
  simp only [srcInOffCell, hlo, hhi, and_self, ↓reduceIte, Nat.add_sub_cancel_left]
  congr 2
  have heq : ∀ n ≤ 4, prefixSum (fun k => if h : k < 4 then readIntNatOr0 (σ.cell (srcInSplitsCell r ⟨k, h⟩)) else 0) n =
      prefixSum (fun k => if h : k < 4 then p.count r ⟨k, h⟩ else 0) n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ m ih =>
      simp only [prefixSum, ih (by omega), show m < 4 by omega, ↓reduceDIte, hin, readIntNatOr0_int_nat]
  rw [heq d.val (Nat.le_of_lt d.isLt)]
  fin_cases d <;> simp [Params.sendOffset, prefixSum]

theorem srcBuildMetaState_perNodeOff (p : Params) (r d : Fin 4) (σ : DistState)
    (hin : ∀ k : Fin 4, σ.cell (srcInSplitsCell r k) = .of .int (Int.ofNat (p.count r k))) :
    (srcBuildMetaState r σ).cell (srcPerNodeOffCell r d) = .of .int (Int.ofNat (p.perNodeOffset r d)) := by
  rw [srcBuildMetaState_cell]
  have hlo : 4 ≤ 4 + d.val := by omega
  have hhi : 4 + d.val < 8 := by have := d.isLt; omega
  have hne : ({ name := "trans_in_splits_offsets" } : RegionName) ≠ { name := "in_splits_offsets" } := by decide
  simp only [srcPerNodeOffCell, hne, hlo, hhi, false_and, and_false, and_self, ↓reduceIte,
    Nat.add_sub_cancel_left]
  congr 2
  rcases d with ⟨d, hd⟩
  interval_cases d <;> simp [Params.perNodeOffset, localRankOf, nodeOf, rankOf, hin] <;> rfl

private theorem sameLocal_setView_mem_only {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂)
    (m₁ m₂ : RegionName → Nat → MemCell) :
    DistState.SameLocal a
      (σ₁.setView a { σ₁.view a with mem := m₁ })
      (σ₂.setView a { σ₂.view a with mem := m₂ }) := by
  have hbase : ∀ σ : DistState, (σ.view a).pids = DistState.programIds c.pid ∧
      (σ.view a).undef = (σ.context a).undef ∧ (σ.view a).numPids = (σ.context a).numPids := by
    intro σ; rw [DistState.view_eq_subView]
    refine ⟨DistState.subView_pids σ ha, ?_, ?_⟩
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
  have h1 : (σ₁.setView a { σ₁.view a with mem := m₁ }).view a = { σ₁.view a with mem := m₁ } :=
    DistState.view_setView ha σ₁ _ (hbase σ₁).1 (hbase σ₁).2.1 (hbase σ₁).2.2
  have h2 : (σ₂.setView a { σ₂.view a with mem := m₂ }).view a = { σ₂.view a with mem := m₂ } :=
    DistState.view_setView ha σ₂ _ (hbase σ₂).1 (hbase σ₂).2.1 (hbase σ₂).2.2
  unfold DistState.SameLocal at hl ⊢
  rw [h1, h2]
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl
  have hu : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl
  have hn : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl
  simp [hr, hp, hu, hn]

theorem srcBuildMetaSeg_footprintSound (r : Fin 4) : (srcBuildMetaSeg r).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    rw [srcBuildMetaState_cell]
    by_cases h1 : q.space = .global r.val ∧ q.region = "in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8
    · exfalso; apply hq; left
      refine ⟨⟨q.offset - 4, by omega⟩, ?_⟩
      cases q; dsimp only at h1 ⊢; rcases h1 with ⟨rfl, rfl, hlo, hhi⟩
      simp [srcInOffCell]; omega
    · by_cases h2 : q.space = .global r.val ∧ q.region = "trans_in_splits_offsets" ∧ 4 ≤ q.offset ∧ q.offset < 8
      · exfalso; apply hq; right
        refine ⟨⟨q.offset - 4, by omega⟩, ?_⟩
        cases q; dsimp only at h2 ⊢; rcases h2 with ⟨rfl, rfl, hlo, hhi⟩
        simp [srcPerNodeOffCell]; omega
      · simp [h1, h2]
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    change ¬ a.within (metaCta r) at hna
    have hne : a ≠ metaCta r := fun h => hna (h ▸ agent_within_refl' _)
    exact DistState.sameLocal_setView_ne σ hne _
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' hrun₁ => ?_⟩
    cases hrun₁
    refine ⟨srcBuildMetaState r σ₂, rfl, ?_, ?_⟩
    · intro q hq
      rw [srcBuildMetaState_cell, srcBuildMetaState_cell]
      have hcnt : (fun k => if h : k < 4 then readIntNatOr0 (σ₁.cell (srcInSplitsCell r ⟨k, h⟩)) else 0) =
          (fun k => if h : k < 4 then readIntNatOr0 (σ₂.cell (srcInSplitsCell r ⟨k, h⟩)) else 0) := by
        funext k; by_cases hk : k < 4
        · simp only [hk, ↓reduceDIte]
          rw [hag (srcInSplitsCell r ⟨k, hk⟩) ⟨⟨k, hk⟩, rfl⟩]
        · simp [hk]
      rw [hcnt]
      rcases hq with ⟨d, rfl⟩ | ⟨d, rfl⟩
      · have hlo : 4 ≤ 4 + d.val := by omega
        have hhi : 4 + d.val < 8 := by have := d.isLt; omega
        simp [srcInOffCell, hlo, hhi]
      · have hlo : 4 ≤ 4 + d.val := by omega
        have hhi : 4 + d.val < 8 := by have := d.isLt; omega
        have hne : ({ name := "trans_in_splits_offsets" } : RegionName) ≠ { name := "in_splits_offsets" } := by decide
        simp [srcPerNodeOffCell, hne, hlo, hhi]
    · exact sameLocal_setView_mem_only (a := metaCta r) (c := ⟨r.val, [0]⟩) rfl hl _ _

/-- Local `computeOutMeta` segment on real source regions (`recv_splits_offsets[0..3]` →
`out_splits[0..3]` and `out_splits[4..7]`, `.int` cells). -/
def srcComputeOutMetaReads (r : Fin 4) : Set Addr :=
  { q | ∃ s : Fin 4, q = srcRecvSplitsCell r s }

def srcComputeOutMetaWrites (r : Fin 4) : Set Addr :=
  { q | (∃ s : Fin 4, q = srcOutSplitsCell r s) ∨ (∃ s : Fin 4, q = srcOutOffCell r s) }

noncomputable def srcComputeOutMetaState (r : Fin 4) (σ : DistState) : DistState :=
  let b := σ.view (metaCta r)
  let rcnt : Nat → Nat := fun k =>
    if k < 4 then readIntNatOr0 (b.mem "recv_splits_offsets" k) else 0
  let mem' : RegionName → Nat → MemCell := fun reg off =>
    if reg = "out_splits" ∧ off < 4 then
      b.mem "recv_splits_offsets" off
    else if reg = "out_splits" ∧ 4 ≤ off ∧ off < 8 then
      .of .int (Int.ofNat (prefixSum rcnt (off - 4)))
    else b.mem reg off
  σ.setView (metaCta r) { b with mem := mem' }

noncomputable def srcComputeOutMetaSeg (r : Fin 4) : Segment where
  agent := metaCta r
  run σ := some (srcComputeOutMetaState r σ)
  reads _ := srcComputeOutMetaReads r
  writes _ := srcComputeOutMetaWrites r

theorem srcComputeOutMetaState_cell (r : Fin 4) (σ : DistState) (q : Addr) :
    (srcComputeOutMetaState r σ).cell q =
      let rcnt : Nat → Nat := fun k =>
        if h : k < 4 then readIntNatOr0 (σ.cell (srcRecvSplitsCell r ⟨k, h⟩)) else 0
      if h1 : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4 then
        σ.cell (srcRecvSplitsCell r ⟨q.offset, h1.2.2⟩)
      else if q.space = .global r.val ∧ q.region = "out_splits" ∧ 4 ≤ q.offset ∧ q.offset < 8 then
        .of .int (Int.ofNat (prefixSum rcnt (q.offset - 4)))
      else σ.cell q := by
  unfold srcComputeOutMetaState
  rw [DistState.setView_eq_setSubView]
  have hrcnt : (fun k => if k < 4 then readIntNatOr0 ((σ.view (metaCta r)).mem "recv_splits_offsets" k) else 0) =
      (fun k => if h : k < 4 then readIntNatOr0 (σ.cell (srcRecvSplitsCell r ⟨k, h⟩)) else 0) := by
    funext k; by_cases hk : k < 4
    · simp only [hk, ↓reduceDIte, ↓reduceIte]
      change readIntNatOr0 (σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "recv_splits_offsets" k)) = _
      rw [plain_src_addr_cta r 0 "recv_splits_offsets" k (Or.inr (Or.inr (Or.inl rfl)))]; rfl
    · simp [hk]
  by_cases hvis : ViewName.Visible (metaCta r) q
  · rw [DistState.cell_setSubView_of_visible σ (c := ⟨r.val, [0]⟩) rfl _ q hvis]
    dsimp only
    rw [hrcnt]
    by_cases h1 : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4
    · obtain ⟨hs, hreg, hlt⟩ := h1
      have hvn : ViewName.name (metaCta r) q hvis = "out_splits" := by
        cases q with | mk sp rg off =>
        dsimp only at hs hreg; subst hs; subst hreg
        exact ViewName.plain_home (metaCta r) "out_splits" (by decide)
      simp only [hs, hreg, hlt, hvn, and_self, ↓reduceIte, ↓reduceDIte]
      change σ.cell (ViewName.address (.cta ⟨r.val, [0]⟩) "recv_splits_offsets" q.offset) = _
      rw [plain_src_addr_cta r 0 "recv_splits_offsets" q.offset (Or.inr (Or.inr (Or.inl rfl)))]; rfl
    · by_cases h2 : q.space = .global r.val ∧ q.region = "out_splits" ∧ 4 ≤ q.offset ∧ q.offset < 8
      · obtain ⟨hs, hreg, hlo, hhi⟩ := h2
        have hvn : ViewName.name (metaCta r) q hvis = "out_splits" := by
          cases q with | mk sp rg off =>
          dsimp only at hs hreg; subst hs; subst hreg
          exact ViewName.plain_home (metaCta r) "out_splits" (by decide)
        have hnotlt : ¬ q.offset < 4 := by omega
        simp only [hs, hreg, hlo, hhi, hvn, hnotlt, and_false, and_self, ↓reduceIte, ↓reduceDIte]
      · have hne1 : ¬ (ViewName.name (metaCta r) q hvis = "out_splits" ∧ q.offset < 4) := by
          rintro ⟨hvn, hlt⟩
          have haddr := ViewName.address_name (metaCta r) q hvis
          rw [hvn] at haddr
          change ViewName.address (.cta ⟨r.val, [0]⟩) "out_splits" q.offset = q at haddr
          rw [plain_src_addr_cta r 0 "out_splits" q.offset (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))] at haddr
          exact h1 ⟨by rw [← haddr], by rw [← haddr], hlt⟩
        have hne2 : ¬ (ViewName.name (metaCta r) q hvis = "out_splits" ∧ 4 ≤ q.offset ∧ q.offset < 8) := by
          rintro ⟨hvn, hlo, hhi⟩
          have haddr := ViewName.address_name (metaCta r) q hvis
          rw [hvn] at haddr
          change ViewName.address (.cta ⟨r.val, [0]⟩) "out_splits" q.offset = q at haddr
          rw [plain_src_addr_cta r 0 "out_splits" q.offset (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))] at haddr
          exact h2 ⟨by rw [← haddr], by rw [← haddr], hlo, hhi⟩
        simp only [h1, h2, hne1, hne2, ↓reduceIte, ↓reduceDIte]
        rw [DistState.view_eq_subView]
        exact DistState.subView_mem_visible σ (c := ⟨r.val, [0]⟩) rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (metaCta r) _ q hvis]
    have hns : q.space ≠ .global r.val := fun hs =>
      hvis (by cases q; dsimp only at hs; subst hs; exact ViewName.visible_global (metaCta r) r.val _ _)
    simp [hns]

theorem srcComputeOutMetaState_outSplits (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (srcRecvSplitsCell r k) = .of .int (Int.ofNat (p.count k r))) :
    (srcComputeOutMetaState r σ).cell (srcOutSplitsCell r s) = .of .int (Int.ofNat (p.count s r)) := by
  rw [srcComputeOutMetaState_cell]
  simp only [srcOutSplitsCell, s.isLt, and_self, ↓reduceDIte]
  exact hrecv s

theorem srcComputeOutMetaState_outOff (p : Params) (r s : Fin 4) (σ : DistState)
    (hrecv : ∀ k : Fin 4, σ.cell (srcRecvSplitsCell r k) = .of .int (Int.ofNat (p.count k r))) :
    (srcComputeOutMetaState r σ).cell (srcOutOffCell r s) = .of .int (Int.ofNat (p.recvOffset r s)) := by
  rw [srcComputeOutMetaState_cell]
  have hlo : 4 ≤ 4 + s.val := by omega
  have hhi : 4 + s.val < 8 := by have := s.isLt; omega
  have hnotlt : ¬ 4 + s.val < 4 := by omega
  simp only [srcOutOffCell, hnotlt, hlo, hhi, and_false, and_self, ↓reduceDIte, ↓reduceIte,
    Nat.add_sub_cancel_left]
  congr 2
  have heq : ∀ n ≤ 4, prefixSum (fun k => if h : k < 4 then readIntNatOr0 (σ.cell (srcRecvSplitsCell r ⟨k, h⟩)) else 0) n =
      prefixSum (fun k => if h : k < 4 then p.count ⟨k, h⟩ r else 0) n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ m ih =>
      simp only [prefixSum, ih (by omega), show m < 4 by omega, ↓reduceDIte, hrecv, readIntNatOr0_int_nat]
  rw [heq s.val (Nat.le_of_lt s.isLt)]
  fin_cases s <;> simp [Params.recvOffset, prefixSum, Finset.sum_range_succ, Finset.sum_range_zero] <;> omega

theorem srcComputeOutMetaSeg_footprintSound (r : Fin 4) : (srcComputeOutMetaSeg r).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    rw [srcComputeOutMetaState_cell]
    by_cases h1 : q.space = .global r.val ∧ q.region = "out_splits" ∧ q.offset < 4
    · exfalso; apply hq; left
      refine ⟨⟨q.offset, h1.2.2⟩, ?_⟩
      cases q; dsimp only at h1 ⊢; rcases h1 with ⟨rfl, rfl, _⟩; rfl
    · by_cases h2 : q.space = .global r.val ∧ q.region = "out_splits" ∧ 4 ≤ q.offset ∧ q.offset < 8
      · exfalso; apply hq; right
        refine ⟨⟨q.offset - 4, by omega⟩, ?_⟩
        cases q; dsimp only at h2 ⊢; rcases h2 with ⟨rfl, rfl, hlo, hhi⟩
        simp [srcOutOffCell]; omega
      · simp [h1, h2]
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    change ¬ a.within (metaCta r) at hna
    have hne : a ≠ metaCta r := fun h => hna (h ▸ agent_within_refl' _)
    exact DistState.sameLocal_setView_ne σ hne _
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' hrun₁ => ?_⟩
    cases hrun₁
    refine ⟨srcComputeOutMetaState r σ₂, rfl, ?_, ?_⟩
    · intro q hq
      rw [srcComputeOutMetaState_cell, srcComputeOutMetaState_cell]
      have hrcnt : (fun k => if h : k < 4 then readIntNatOr0 (σ₁.cell (srcRecvSplitsCell r ⟨k, h⟩)) else 0) =
          (fun k => if h : k < 4 then readIntNatOr0 (σ₂.cell (srcRecvSplitsCell r ⟨k, h⟩)) else 0) := by
        funext k; by_cases hk : k < 4
        · simp only [hk, ↓reduceDIte]
          rw [hag (srcRecvSplitsCell r ⟨k, hk⟩) ⟨⟨k, hk⟩, rfl⟩]
        · simp [hk]
      rw [hrcnt]
      rcases hq with ⟨s, rfl⟩ | ⟨s, rfl⟩
      · simp only [srcOutSplitsCell, s.isLt, and_self, ↓reduceDIte]
        exact hag (srcRecvSplitsCell r s) ⟨s, rfl⟩
      · have hlo : 4 ≤ 4 + s.val := by omega
        have hhi : 4 + s.val < 8 := by have := s.isLt; omega
        have hnotlt : ¬ 4 + s.val < 4 := by omega
        simp [srcOutOffCell, hnotlt, hlo, hhi]
    · exact sameLocal_setView_mem_only (a := metaCta r) (c := ⟨r.val, [0]⟩) rfl hl _ _

/-- Local C13 pull segment on real source regions (at `c13PullSlice`'s blocking-get boundary):
reads `fwd_buffer` (`transfer_buffer[3*M*H .. 7*M*H)`) + `out_splits` (`[0..7]`) + `recv_splits_offsets[4..7]`
and writes rank `d`'s `output` partition for `srcLr : Fin 2`. -/
def srcLocalCopyReads (p : Params) (d : Fin 4) (srcLr : Fin 2) : Set Addr :=
  { q | (∃ sn : Fin 2, ∃ k, k < p.count (rankOf sn srcLr) d * p.H ∧
          q = srcFwdBufCell p (rankOf sn srcLr) d k) ∨
        (∃ sn : Fin 2, q = srcOutSplitsCell d (rankOf sn srcLr) ∨
          q = srcOutOffCell d (rankOf sn srcLr) ∨
          q = srcRecvOffCell d (rankOf sn srcLr)) }

def srcLocalCopyWrites (p : Params) (d : Fin 4) (srcLr : Fin 2) : Set Addr :=
  { q | ∃ sn : Fin 2, ∃ k, k < p.count (rankOf sn srcLr) d * p.H ∧
          q = p.outputDataCell (rankOf sn srcLr) d k }

noncomputable def srcLocalCopyState (p : Params) (d : Fin 4) (srcLr : Fin 2) (σ : DistState) : DistState :=
  let a := copyCtaOf d srcLr
  let b := σ.view a
  let s0 := rankOf 0 srcLr
  let s1 := rankOf 1 srcLr
  let off0 := p.recvOffset d s0 * p.H
  let len0 := p.count s0 d * p.H
  let off1 := p.recvOffset d s1 * p.H
  let len1 := p.count s1 d * p.H
  let mem' : RegionName → Nat → MemCell := fun reg off =>
    if reg = "output" then
      if off0 ≤ off ∧ off < off0 + len0 then
        b.mem "transfer_buffer" (srcFwdBufCell p s0 d (off - off0)).offset
      else if off1 ≤ off ∧ off < off1 + len1 then
        b.mem "transfer_buffer" (srcFwdBufCell p s1 d (off - off1)).offset
      else b.mem reg off
    else b.mem reg off
  σ.setView a { b with mem := mem' }

noncomputable def srcLocalCopySeg (p : Params) (d : Fin 4) (srcLr : Fin 2) : Segment where
  agent := copyCtaOf d srcLr
  run σ := some (srcLocalCopyState p d srcLr σ)
  reads _ := srcLocalCopyReads p d srcLr
  writes _ := srcLocalCopyWrites p d srcLr

theorem srcLocalCopyState_cell (p : Params) (d : Fin 4) (srcLr : Fin 2) (σ : DistState) (q : Addr) :
    (srcLocalCopyState p d srcLr σ).cell q =
      let s0 := rankOf 0 srcLr
      let s1 := rankOf 1 srcLr
      let off0 := p.recvOffset d s0 * p.H
      let len0 := p.count s0 d * p.H
      let off1 := p.recvOffset d s1 * p.H
      let len1 := p.count s1 d * p.H
      if q.space = .global d.val ∧ q.region = "output" then
        if off0 ≤ q.offset ∧ q.offset < off0 + len0 then
          σ.cell (srcFwdBufCell p s0 d (q.offset - off0))
        else if off1 ≤ q.offset ∧ q.offset < off1 + len1 then
          σ.cell (srcFwdBufCell p s1 d (q.offset - off1))
        else σ.cell q
      else σ.cell q := by
  unfold srcLocalCopyState
  rw [src_copyCtaOf_eq_cta, DistState.setView_eq_setSubView]
  have htb : ∀ off, (σ.view (.cta ⟨d.val, [srcLr.val]⟩)).mem "transfer_buffer" off =
      σ.cell ⟨.global d.val, "transfer_buffer", off⟩ := by
    intro off
    change σ.cell (ViewName.address (.cta ⟨d.val, [srcLr.val]⟩) "transfer_buffer" off) = _
    rw [plain_src_addr_cta d srcLr.val "transfer_buffer" off
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))]
  by_cases hvis : ViewName.Visible (.cta ⟨d.val, [srcLr.val]⟩) q
  · rw [DistState.cell_setSubView_of_visible σ (c := ⟨d.val, [srcLr.val]⟩) rfl _ q hvis]
    dsimp only
    by_cases ho : q.space = .global d.val ∧ q.region = "output"
    · obtain ⟨hs, hreg⟩ := ho
      have hvn : ViewName.name (.cta ⟨d.val, [srcLr.val]⟩) q hvis = "output" := by
        cases q with | mk sp rg off =>
        dsimp only at hs hreg; subst hs; subst hreg
        exact ViewName.plain_home (.cta ⟨d.val, [srcLr.val]⟩) "output" (by decide)
      simp only [hvn, hs, hreg, and_self, ↓reduceIte]
      by_cases h0 : p.recvOffset d (rankOf 0 srcLr) * p.H ≤ q.offset ∧
          q.offset < p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H
      · rw [if_pos h0, if_pos h0, htb]; rfl
      · rw [if_neg h0, if_neg h0]
        by_cases h1 : p.recvOffset d (rankOf 1 srcLr) * p.H ≤ q.offset ∧
            q.offset < p.recvOffset d (rankOf 1 srcLr) * p.H + p.count (rankOf 1 srcLr) d * p.H
        · rw [if_pos h1, if_pos h1, htb]; rfl
        · rw [if_neg h1, if_neg h1]
          change σ.cell (ViewName.address (.cta ⟨d.val, [srcLr.val]⟩) "output" q.offset) = σ.cell q
          rw [plain_src_addr_cta d srcLr.val "output" q.offset
            (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))]
          cases q; dsimp only at hs hreg; subst hs; subst hreg; rfl
    · have hne : ViewName.name (.cta ⟨d.val, [srcLr.val]⟩) q hvis ≠ "output" := by
        intro hvn
        have haddr := ViewName.address_name (.cta ⟨d.val, [srcLr.val]⟩) q hvis
        rw [hvn, plain_src_addr_cta d srcLr.val "output" q.offset
          (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))] at haddr
        exact ho ⟨by rw [← haddr], by rw [← haddr]⟩
      rw [if_neg ho, if_neg hne, DistState.view_eq_subView]
      exact DistState.subView_mem_visible σ (c := ⟨d.val, [srcLr.val]⟩) rfl q hvis
  · rw [DistState.cell_setSubView_of_not_visible σ (.cta ⟨d.val, [srcLr.val]⟩) _ q hvis]
    have hns : q.space ≠ .global d.val := fun hs =>
      hvis (by cases q; dsimp only at hs; subst hs; exact ViewName.visible_global (.cta ⟨d.val, [srcLr.val]⟩) d.val _ _)
    simp [hns]

theorem srcLocalCopyState_output (p : Params) (d : Fin 4) (sn srcLr : Fin 2) (k : Nat)
    (hk : k < p.count (rankOf sn srcLr) d * p.H) (σ : DistState) :
    (srcLocalCopyState p d srcLr σ).cell (p.outputDataCell (rankOf sn srcLr) d k) =
      σ.cell (srcFwdBufCell p (rankOf sn srcLr) d k) := by
  rw [srcLocalCopyState_cell]
  simp only [Params.outputDataCell, outputCell, and_self, ↓reduceIte]
  rcases sn with ⟨sn, hsn⟩
  interval_cases sn
  · change (if p.recvOffset d (rankOf 0 srcLr) * p.H ≤ p.recvOffset d (rankOf 0 srcLr) * p.H + k ∧
        p.recvOffset d (rankOf 0 srcLr) * p.H + k <
          p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H then _ else _) = _
    have hk' : k < p.count (rankOf 0 srcLr) d * p.H := hk
    have hlo : p.recvOffset d (rankOf 0 srcLr) * p.H ≤ p.recvOffset d (rankOf 0 srcLr) * p.H + k := by omega
    have hhi : p.recvOffset d (rankOf 0 srcLr) * p.H + k <
        p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H := by omega
    simp [hlo, hhi]
  · change (if p.recvOffset d (rankOf 0 srcLr) * p.H ≤ p.recvOffset d (rankOf 1 srcLr) * p.H + k ∧
        p.recvOffset d (rankOf 1 srcLr) * p.H + k <
          p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H then _ else _) = _
    have hk' : k < p.count (rankOf 1 srcLr) d * p.H := hk
    have hdisj : p.recvOffset d (rankOf 0 srcLr) + p.count (rankOf 0 srcLr) d ≤ p.recvOffset d (rankOf 1 srcLr) := by
      rcases srcLr with ⟨lr, hlr⟩
      interval_cases lr
      · change p.recvOffset d 0 + p.count 0 d ≤ p.recvOffset d 2
        simp [Params.recvOffset, prefixSum]
      · change p.recvOffset d 1 + p.count 1 d ≤ p.recvOffset d 3
        simp [Params.recvOffset, prefixSum]
    have hmul : p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H ≤
        p.recvOffset d (rankOf 1 srcLr) * p.H := by
      rw [← Nat.add_mul]; exact Nat.mul_le_mul_right p.H hdisj
    have hnot0 : ¬ (p.recvOffset d (rankOf 0 srcLr) * p.H ≤ p.recvOffset d (rankOf 1 srcLr) * p.H + k ∧
        p.recvOffset d (rankOf 1 srcLr) * p.H + k <
          p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H) := by omega
    have hlo : p.recvOffset d (rankOf 1 srcLr) * p.H ≤ p.recvOffset d (rankOf 1 srcLr) * p.H + k := by omega
    have hhi : p.recvOffset d (rankOf 1 srcLr) * p.H + k <
        p.recvOffset d (rankOf 1 srcLr) * p.H + p.count (rankOf 1 srcLr) d * p.H := by omega
    simp [hnot0, hlo, hhi]

theorem srcLocalCopySeg_footprintSound (p : Params) (d : Fin 4) (srcLr : Fin 2) :
    (srcLocalCopySeg p d srcLr).FootprintSound where
  frame σ σ' hrun q hq := by
    cases hrun
    rw [srcLocalCopyState_cell]
    by_cases ho : q.space = .global d.val ∧ q.region = "output"
    · simp only [ho]
      by_cases h0 : p.recvOffset d (rankOf 0 srcLr) * p.H ≤ q.offset ∧
          q.offset < p.recvOffset d (rankOf 0 srcLr) * p.H + p.count (rankOf 0 srcLr) d * p.H
      · exfalso; apply hq
        refine ⟨0, q.offset - p.recvOffset d (rankOf 0 srcLr) * p.H, by omega, ?_⟩
        cases q; dsimp only at ho h0 ⊢; rcases ho with ⟨rfl, rfl⟩
        simp only [Params.outputDataCell, outputCell, Addr.mk.injEq, true_and]
        omega
      · by_cases h1 : p.recvOffset d (rankOf 1 srcLr) * p.H ≤ q.offset ∧
            q.offset < p.recvOffset d (rankOf 1 srcLr) * p.H + p.count (rankOf 1 srcLr) d * p.H
        · exfalso; apply hq
          refine ⟨1, q.offset - p.recvOffset d (rankOf 1 srcLr) * p.H, by omega, ?_⟩
          cases q; dsimp only at ho h1 ⊢; rcases ho with ⟨rfl, rfl⟩
          simp only [Params.outputDataCell, outputCell, Addr.mk.injEq, true_and]
          omega
        · simp [h0, h1]
    · simp [ho]
  confined σ σ' hrun := by
    cases hrun
    refine ⟨⟨_, rfl⟩, fun a hna _ => ?_⟩
    change ¬ a.within (copyCtaOf d srcLr) at hna
    have hne : a ≠ copyCtaOf d srcLr := fun h => hna (h ▸ agent_within_refl' _)
    exact DistState.sameLocal_setView_ne σ hne _
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' hrun₁ => ?_⟩
    cases hrun₁
    refine ⟨srcLocalCopyState p d srcLr σ₂, rfl, ?_, ?_⟩
    · intro q hq
      obtain ⟨sn, k, hk, rfl⟩ := hq
      rw [srcLocalCopyState_output p d sn srcLr k hk σ₁,
          srcLocalCopyState_output p d sn srcLr k hk σ₂]
      exact hag (srcFwdBufCell p (rankOf sn srcLr) d k) (Or.inl ⟨sn, k, hk, rfl⟩)
    · have ha : (copyCtaOf d srcLr).cta? = some ⟨d.val, [srcLr.val]⟩ := by
        rw [src_copyCtaOf_eq_cta]; rfl
      exact sameLocal_setView_mem_only ha hl _ _

/-! ## 2. Real Source-Slice-Derived Plans & Launch Construction -/

/-- One step of a source-slice-derived agent program: a local segment plus its emitted event. -/
structure SrcPlanStep where
  seg : Segment
  emit : Emission

/-- Convert a list of lowered events from a compiled slice into `SrcPlanStep`s on `actor`. -/
def eventsToSteps (actor : Agent) (seg : Segment) (evs : List Event) : List SrcPlanStep :=
  evs.map fun e => ⟨seg, ⟨actor, e, .noValue⟩⟩

/-- Split-meta C8 zeroing steps on `signal_pad[7..14]` (used ONLY in `.splitMeta` mode). -/
def splitMetaC8Steps (r : Fin 4) : List SrcPlanStep :=
  let a := metaCta r
  let nop := srcNoopSeg a
  let zeroWord (s : Fin 4) (k : Fin 2) : Event :=
    .bump ⟨.word (srcSplitMetaSigCell r s k), .set, 0, .shmem .release⟩
  eventsToSteps a nop
    [ zeroWord 0 0, zeroWord 0 1, zeroWord 1 0, zeroWord 1 1,
      zeroWord 2 0, zeroWord 2 1, zeroWord 3 0, zeroWord 3 1,
      .fence (.shmem .release) ]

/-- Split-meta warp-level metadata transfer targeting disjoint `signal_pad[7..14]`
(used ONLY in `.splitMeta` mode). -/
def srcSplitMetaTransfer (s d : Fin 4) (kind : Fin 2) : Transfer :=
  if kind = 0 then
    ⟨[srcInSplitsCell s d], [srcRecvSplitsCell d s], Bool.true,
      some ⟨.word (srcSplitMetaSigCell d s 0), .add, 1, .shmem .release⟩⟩
  else
    ⟨[srcPerNodeOffCell s d], [srcRecvOffCell d s], Bool.true,
      some ⟨.word (srcSplitMetaSigCell d s 1), .add, 1, .shmem .release⟩⟩

/-- Split-meta warp-level exchange steps on `metaWarp r` (used ONLY in `.splitMeta` mode). -/
def splitMetaExSteps (r : Fin 4) : List SrcPlanStep :=
  let nop := srcNoopSeg (metaCta r)
  eventsToSteps (metaWarp r) nop
    [ .initiate (srcSplitMetaTransfer r 0 0), .initiate (srcSplitMetaTransfer r 0 1),
      .initiate (srcSplitMetaTransfer r 1 0), .initiate (srcSplitMetaTransfer r 1 1),
      .initiate (srcSplitMetaTransfer r 2 0), .initiate (srcSplitMetaTransfer r 2 1),
      .initiate (srcSplitMetaTransfer r 3 0), .initiate (srcSplitMetaTransfer r 3 1) ]

/-- Split-meta `.ge 1` wait steps on `signal_pad[7..14]` (used ONLY in `.splitMeta` mode). -/
def splitMetaWaitSteps (a : Agent) (r : Fin 4) : List SrcPlanStep :=
  let nop := srcNoopSeg a
  let w (s : Fin 4) (k : Fin 2) : Event :=
    .wait (.word (srcSplitMetaSigCell r s k)) .ge 1 (.shmem .acquire)
  eventsToSteps a nop
    [ w 0 0, w 0 1, w 1 0, w 1 1, w 2 0, w 2 1, w 3 0, w 3 1 ]

/-- **Real source-slice-derived plan for `metaCta r` (`pid = 0`):**
invokes `cursorFlatEvents` (`projectFlat`) directly on the compiled `TritonDist.Body` slices from
`RepairedSourceCuts.lean` (`c8ZeroSlice`, `openPeBarSlice`, `gr1Slice`, `metaExchangeSlice`,
`c3MetaWaitSlice`, `c4RelayWaitSlice`, `c11QuietSignalSlice`, `gr2Slice`, `c12C14WaitsSlice`,
`closeBarSlice`, plus `c11WrongValSlice` in `.wrongFwdSig`), paired with `expectedC11FwdPutEvents`
(verified against `c11FwdPutSlice`) and the 3 local segments on real source regions. -/
noncomputable def srcMetaPlan (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    (st : BlockState) : List SrcPlanStep :=
  let a := metaCta r
  let nop := srcNoopSeg a
  -- 1. C8 signal_pad zeroing (verbatim c8ZeroSlice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 10 (c8ZeroSlice "signal_pad" 2).start st).getD []) ++
  -- (splitMeta only: zero signal_pad[7..14] before openPeBarSlice)
  (if mode = .splitMeta then splitMetaC8Steps r else []) ++
  -- 2. Opening PE barrier (verbatim openPeBarSlice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6 (withCursorState openPeBarSlice.start 0 0 0) st).getD []) ++
  -- 3. Local buildMeta segment
  [⟨srcBuildMetaSeg r, ⟨a, .fence .plain, .noValue⟩⟩] ++
  -- 4. GR1 cooperative grid barrier (verbatim gr1Slice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6
    (withCursorState (gr1Slice "grid_barrier_signal").start 0 0 0) st).getD []) ++
  -- 5. Metadata exchange (verbatim warp-level metaExchangeSlice on metaWarp r, or splitMeta warp puts)
  (if mode = .splitMeta then splitMetaExSteps r
   else eventsToSteps (metaWarp r) nop ((cursorFlatEvents (srcWarpArgs r) 12 metaExchangeWarpCursor st).getD [])) ++
  -- 6. C3 metadata wait (verbatim c3MetaWaitSlice EQ 8, or splitMeta GE 1 waits)
  (if mode = .splitMeta then splitMetaWaitSteps a r
   else eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 4 (c3MetaWaitSlice "signal_pad").start st).getD [])) ++
  -- 7. Local computeOutMeta segment
  [⟨srcComputeOutMetaSeg r, ⟨a, .fence .plain, .noValue⟩⟩] ++
  -- 8. C4 relay wait (verbatim c4RelayWaitSlice, omitted in .dropC4)
  (if mode = .dropC4 then []
   else eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2).start st).getD [])) ++
  -- 9. C11 Hop-2 forwarding puts (exact 12-event sequence verified against c11FwdPutSlice)
  eventsToSteps a nop (expectedC11FwdPutEvents p r) ++
  -- 10. C11 quiet() + fwd_signal SET 1 (verbatim c11QuietSignalSlice, or c11WrongValSlice in .wrongFwdSig)
  (if mode = .wrongFwdSig
   then eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6
     (withCursorState (c11WrongValSlice "signal_pad" 2).start 4 1 1) st).getD [])
   else eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6
     (withCursorState (c11QuietSignalSlice "signal_pad" 2).start 4 1 1) st).getD [])) ++
  -- 11. GR2 quiet() + grid barrier + membar("sys") (verbatim gr2Slice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6
    (withCursorState (gr2Slice "grid_barrier_signal").start 4 1 1) st).getD []) ++
  -- 12. C12 fwd_signal EQ 1 + C14 meta wait (verbatim c12C14WaitsSlice; splitMeta keeps C12 EQ 1 from slice!)
  (if mode = .splitMeta then
     eventsToSteps a nop (((cursorFlatEvents (srcCtaArgs r 0) 6 (c12C14WaitsSlice "signal_pad" 2).start st).getD []).take 2) ++
     splitMetaWaitSteps a r
   else eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 6 (c12C14WaitsSlice "signal_pad" 2).start st).getD [])) ++
  -- 13. C13 own-rank pull (at blocking getmem_block boundary of c13PullSlice)
  [⟨srcLocalCopySeg p r 0, ⟨a, .fence .plain, .noValue⟩⟩] ++
  -- 14. Closing GR3 + PE barrier (verbatim closeBarSlice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 0) 8
    (withCursorState (closeBarSlice "grid_barrier_signal").start 4 2 1) st).getD [])

/-- **Real source-slice-derived plan for `pushCta r` (`pid = 1`):**
invokes `cursorFlatEvents` (`projectFlat`) directly on the compiled `TritonDist.Body` slices from
`RepairedSourceCuts.lean` (`gr1Slice`, `hop1PushTailSlice` / `hop1PushTailNoQuietSlice`, `gr2Slice`,
`c12C14WaitsSlice`, `closeBarSlice`), paired with `expectedHop1PutEvents` (verified against
`hop1PutSlice`) and `srcLocalCopySeg p r 1`. -/
noncomputable def srcPushPlan (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    (st : BlockState) : List SrcPlanStep :=
  let a := pushCta r
  let nop := srcNoopSeg a
  -- 1. GR1 cooperative grid barrier (verbatim gr1Slice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6
    (withCursorState (gr1Slice "grid_barrier_signal").start 0 0 0) st).getD []) ++
  -- 2. Hop-1 data puts + C10 descriptor puts (exact 24-event sequence verified against hop1PutSlice)
  eventsToSteps a nop (expectedHop1PutEvents p r) ++
  -- 3. Hop-1 push tail for tn = 0 and tn = 1 (verbatim hop1PushTailSlice, or hop1PushTailNoQuietSlice in .noC2Quiet)
  (if mode = .noC2Quiet then
     eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6
       (withCursorState (prependAssign (hop1PushTailNoQuietSlice "signal_pad" 2).start
         (.assign .int [] "tgt_relay" (.constInt (relayOf r 0).val))) 12 1 0) st).getD []) ++
     eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6
       (withCursorState (prependAssign (hop1PushTailNoQuietSlice "signal_pad" 2).start
         (.assign .int [] "tgt_relay" (.constInt (relayOf r 1).val))) 12 1 0) st).getD [])
   else
     eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6
       (withCursorState (prependAssign (hop1PushTailSlice "signal_pad" 2).start
         (.assign .int [] "tgt_relay" (.constInt (relayOf r 0).val))) 12 1 0) st).getD []) ++
     eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6
       (withCursorState (prependAssign (hop1PushTailSlice "signal_pad" 2).start
         (.assign .int [] "tgt_relay" (.constInt (relayOf r 1).val))) 12 1 0) st).getD [])) ++
  -- 4. GR2 quiet() + grid barrier + membar("sys") (verbatim gr2Slice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6
    (withCursorState (gr2Slice "grid_barrier_signal").start 12 1 0) st).getD []) ++
  -- 5. C12 fwd_signal EQ 1 + C14 meta wait (verbatim c12C14WaitsSlice; splitMeta keeps C12 EQ 1 from slice!)
  (if mode = .splitMeta then
     eventsToSteps a nop (((cursorFlatEvents (srcCtaArgs r 1) 6 (c12C14WaitsSlice "signal_pad" 2).start st).getD []).take 2) ++
     splitMetaWaitSteps a r
   else eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 6 (c12C14WaitsSlice "signal_pad" 2).start st).getD [])) ++
  -- 6. C13 own-rank pull (at blocking getmem_block boundary of c13PullSlice)
  [⟨srcLocalCopySeg p r 1, ⟨a, .fence .plain, .noValue⟩⟩] ++
  -- 7. Closing GR3 (verbatim closeBarSlice)
  eventsToSteps a nop ((cursorFlatEvents (srcCtaArgs r 1) 8
    (withCursorState (closeBarSlice "grid_barrier_signal").start 12 2 0) st).getD [])

/-- Explicit expanded event plan for `metaCta r` (proven equal to `srcMetaPlan` below by rewriting
with all 11 `src_*_lowers` theorems from `SourceSliceLowering.lean`). -/
noncomputable def srcMetaExplicitPlan (mode : SourceLaunchMode) (p : Params) (r : Fin 4) :
    List SrcPlanStep :=
  let a := metaCta r
  let nop := srcNoopSeg a
  let fwdVal : Nat := if mode = .wrongFwdSig then 2 else 1
  eventsToSteps a nop
    [ .bump ⟨.word (srcMetaSigCell r), .set, 0, .shmem .release⟩,
      .bump ⟨.word (srcRelaySigCell r 0), .set, 0, .shmem .release⟩,
      .bump ⟨.word (srcRelaySigCell r 1), .set, 0, .shmem .release⟩,
      .bump ⟨.word (srcFwdSigCell r 0), .set, 0, .shmem .release⟩,
      .bump ⟨.word (srcFwdSigCell r 1), .set, 0, .shmem .release⟩ ] ++
  (if mode = .splitMeta then splitMetaC8Steps r else []) ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 0 (.shmem .acquire),
      .bump ⟨peBar, .add, 1, .shmem .release⟩,
      .wait peBar .ge 4 (.shmem .acquire) ] ++
  [⟨srcBuildMetaSeg r, ⟨a, .fence .plain, .noValue⟩⟩] ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 0 (.shmem .acquire),
      .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
      .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
      .fence .plain ] ++
  (if mode = .splitMeta then splitMetaExSteps r
   else eventsToSteps (metaWarp r) nop
     [ .initiate (srcMetaTransfer r 0 0), .initiate (srcMetaTransfer r 0 1),
       .initiate (srcMetaTransfer r 1 0), .initiate (srcMetaTransfer r 1 1),
       .initiate (srcMetaTransfer r 2 0), .initiate (srcMetaTransfer r 2 1),
       .initiate (srcMetaTransfer r 3 0), .initiate (srcMetaTransfer r 3 1) ]) ++
  (if mode = .splitMeta then splitMetaWaitSteps a r
   else eventsToSteps a nop [ .wait (.word (srcMetaSigCell r)) .eq 8 (.shmem .acquire) ]) ++
  [⟨srcComputeOutMetaSeg r, ⟨a, .fence .plain, .noValue⟩⟩] ++
  (if mode = .dropC4 then []
   else eventsToSteps a nop
     [ .wait (.word (srcRelaySigCell r 0)) .ge 1 (.shmem .acquire),
       .wait (.word (srcRelaySigCell r 1)) .ge 1 (.shmem .acquire) ]) ++
  eventsToSteps a nop (expectedC11FwdPutEvents p r) ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 4 (.shmem .acquire),
      .bump ⟨.word (srcFwdSigCell (rankOf (nodeOf r) 0) (localRankOf r)), .set, fwdVal, .shmem .release⟩,
      .bump ⟨.word (srcFwdSigCell (rankOf (nodeOf r) 1) (localRankOf r)), .set, fwdVal, .shmem .release⟩ ] ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 4 (.shmem .acquire),
      .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
      .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
      .fence .plain ] ++
  (if mode = .splitMeta then
     eventsToSteps a nop
       [ .wait (.word (srcFwdSigCell r 0)) .eq 1 (.shmem .acquire),
         .wait (.word (srcFwdSigCell r 1)) .eq 1 (.shmem .acquire) ] ++
     splitMetaWaitSteps a r
   else eventsToSteps a nop
     [ .wait (.word (srcFwdSigCell r 0)) .eq 1 (.shmem .acquire),
       .wait (.word (srcFwdSigCell r 1)) .eq 1 (.shmem .acquire),
       .wait (.word (srcMetaSigCell r)) .eq 8 (.shmem .acquire) ]) ++
  [⟨srcLocalCopySeg p r 0, ⟨a, .fence .plain, .noValue⟩⟩] ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 4 (.shmem .acquire),
      .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
      .wait (gridBar r) .ge 6 (.atomic .gpu .acquire),
      .bump ⟨peBar, .add, 1, .shmem .release⟩,
      .wait peBar .ge 8 (.shmem .acquire) ]

/-- Explicit expanded event plan for `pushCta r` (proven equal to `srcPushPlan` below by rewriting
with all compiled slice lowering theorems from `SourceSliceLowering.lean`). -/
noncomputable def srcPushExplicitPlan (mode : SourceLaunchMode) (p : Params) (r : Fin 4) :
    List SrcPlanStep :=
  let a := pushCta r
  let nop := srcNoopSeg a
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 0 (.shmem .acquire),
      .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
      .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
      .fence .plain ] ++
  eventsToSteps a nop (expectedHop1PutEvents p r) ++
  (if mode = .noC2Quiet then
     eventsToSteps a nop
       [ .fence .plain,
         .fence (.shmem .release),
         .bump ⟨.word (srcRelaySigCell (relayOf r 0) (nodeOf r)), .add, 1, .shmem .release⟩ ] ++
     eventsToSteps a nop
       [ .fence .plain,
         .fence (.shmem .release),
         .bump ⟨.word (srcRelaySigCell (relayOf r 1) (nodeOf r)), .add, 1, .shmem .release⟩ ]
   else
     eventsToSteps a nop
       [ .fence .plain,
         .wait (.delivered a) .ge 12 (.shmem .acquire),
         .fence (.shmem .release),
         .bump ⟨.word (srcRelaySigCell (relayOf r 0) (nodeOf r)), .add, 1, .shmem .release⟩ ] ++
     eventsToSteps a nop
       [ .fence .plain,
         .wait (.delivered a) .ge 12 (.shmem .acquire),
         .fence (.shmem .release),
         .bump ⟨.word (srcRelaySigCell (relayOf r 1) (nodeOf r)), .add, 1, .shmem .release⟩ ]) ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 12 (.shmem .acquire),
      .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
      .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
      .fence .plain ] ++
  (if mode = .splitMeta then
     eventsToSteps a nop
       [ .wait (.word (srcFwdSigCell r 0)) .eq 1 (.shmem .acquire),
         .wait (.word (srcFwdSigCell r 1)) .eq 1 (.shmem .acquire) ] ++
     splitMetaWaitSteps a r
   else eventsToSteps a nop
     [ .wait (.word (srcFwdSigCell r 0)) .eq 1 (.shmem .acquire),
       .wait (.word (srcFwdSigCell r 1)) .eq 1 (.shmem .acquire),
       .wait (.word (srcMetaSigCell r)) .eq 8 (.shmem .acquire) ]) ++
  [⟨srcLocalCopySeg p r 1, ⟨a, .fence .plain, .noValue⟩⟩] ++
  eventsToSteps a nop
    [ .wait (.delivered a) .ge 12 (.shmem .acquire),
      .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
      .wait (gridBar r) .ge 6 (.atomic .gpu .acquire) ]

/-- **Slice-lowering correspondence for `metaCta r`:** for EVERY mode, `p`, `r`, and arbitrary
`st : BlockState` with `st.numPids 0 = 2`, the live `cursorFlatEvents`-driven `srcMetaPlan`
equals `srcMetaExplicitPlan` (proved directly from all 10 compiled `metaCta` slice theorems). -/
theorem srcMetaPlan_eq_explicit (mode : SourceLaunchMode) (p : Params) (r : Fin 4) (st : BlockState)
    (hnp : st.numPids 0 = 2) :
    srcMetaPlan mode p r st = srcMetaExplicitPlan mode p r := by
  unfold srcMetaPlan srcMetaExplicitPlan
  have hgr1 := src_gr1_lowers r 0 st
  have hc12 := src_c12C14Waits_lowers r 0 st
  simp only [Fin.val_zero] at hgr1 hc12
  rw [src_c8Zero_lowers r st, src_openPeBar_lowers r st, hgr1,
      src_metaExchange_warp_lowers r st, src_c3MetaWait_lowers r st,
      src_c4RelayWait_lowers r st hnp, src_c11QuietSignal_lowers r st,
      src_c11WrongVal_lowers r st, (src_gr2_lowers r st).1,
      hc12, (src_closeBar_lowers r st).1]
  simp only [Option.getD_some, List.take_succ_cons, List.take_zero]
  have hsp : [ Event.bump ⟨.word (srcSigPadCell r 0), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcSigPadCell r 1), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcSigPadCell r 2), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcSigPadCell r 5), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcSigPadCell r 6), .set, 0, .shmem .release⟩ ] =
             [ Event.bump ⟨.word (srcMetaSigCell r), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcRelaySigCell r 0), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcRelaySigCell r 1), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcFwdSigCell r 0), .set, 0, .shmem .release⟩,
               .bump ⟨.word (srcFwdSigCell r 1), .set, 0, .shmem .release⟩ ] := rfl
  rw [hsp]
  cases mode <;> simp only [↓reduceIte, reduceCtorEq] <;> rfl

/-- **Slice-lowering correspondence for `pushCta r`:** for EVERY mode, `p`, `r`, and arbitrary
`st : BlockState`, the live `cursorFlatEvents`-driven `srcPushPlan` equals `srcPushExplicitPlan`
(proved directly from all 6 compiled `pushCta` slice theorems). -/
theorem srcPushPlan_eq_explicit (mode : SourceLaunchMode) (p : Params) (r : Fin 4) (st : BlockState) :
    srcPushPlan mode p r st = srcPushExplicitPlan mode p r := by
  unfold srcPushPlan srcPushExplicitPlan
  have hgr1 := src_gr1_lowers r 1 st
  have hc12 := src_c12C14Waits_lowers r 1 st
  simp only [Fin.val_one] at hgr1 hc12
  rw [hgr1, src_hop1PushTail_lowers r 0 st, src_hop1PushTail_lowers r 1 st,
      src_hop1PushTailNoQuiet_lowers r 0 st, src_hop1PushTailNoQuiet_lowers r 1 st,
      (src_gr2_lowers r st).2, hc12, (src_closeBar_lowers r st).2]
  simp only [Option.getD_some, List.take_succ_cons, List.take_zero]
  cases mode <;> simp only [↓reduceIte, reduceCtorEq] <;> rfl

/-- **Real source-slice-derived 2x2 inter-node all-to-all launch (`sourceSliceLaunch`):**
- `metaCta r` (`agentRole = some (true, r)`) executes `srcMetaPlan mode p r (σ.view (metaCta r))`
  (guarded on `(σ.view (metaCta r)).numPids 0 = 2` so `c4RelayWaitSlice` genuinely reads
  `tl.num_programs(0)` while remaining unconditionally `NextLocal`).
- `pushCta r` (`agentRole = some (false, r)`) executes `srcPushPlan mode p r (σ.view (pushCta r))`.
- Roster is `fwdNoIntraBarRoster` (`peBar` + `gridBar 0..3`, zero `intraBar`). -/
noncomputable def sourceSliceLaunch (mode : SourceLaunchMode) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  reach := reach
  program a :=
    match agentRole a with
    | some (Bool.true, r) =>
      { segment pc := ((srcMetaPlan mode p r srcDefaultBlockState)[pc]?.map (·.seg)).getD (srcNoopSeg (metaCta r))
        next pc σ :=
          if (σ.view (metaCta r)).numPids 0 = 2 then
            match (srcMetaPlan mode p r (σ.view (metaCta r)))[pc]? with
            | some st => .emitGroup st.emit [] (fun _ => pc + 1)
            | none => .finish
          else .finish }
    | some (Bool.false, r) =>
      { segment pc := ((srcPushPlan mode p r srcDefaultBlockState)[pc]?.map (·.seg)).getD (srcNoopSeg (pushCta r))
        next pc σ :=
          match (srcPushPlan mode p r (σ.view (pushCta r)))[pc]? with
          | some st => .emitGroup st.emit [] (fun _ => pc + 1)
          | none => .finish }
    | none =>
      { segment _ := srcNoopSeg a
        next _ _ := .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := srcSymm
  gridRank _ := 1
  abstractInitial _ := 0
  roster := fwdNoIntraBarRoster
  cells := w

/-! ## 3. Dynamic-Load Slice Correspondence (`hop1PutSlice` & `c11FwdPutSlice`) -/

/-- On `noIntraNegParams`, the 24 Hop-1 events executed by `sourceSliceLaunch`'s `pushCta r`
(steps `4..27`) match the exact `Cursor.prepare`/`Cursor.resume` output of compiled `hop1PutSlice`
(including `deliveredCount = 12`). -/
theorem sourceSliceLaunch_hop1Put_matches_cursor_noIntraNeg (r : Fin 4) :
    let st : BlockState :=
      { (default : BlockState) with
        pids := DistState.programIds [1]
        numPids := fun ax => if ax = 0 then 2 else 1 }
    ((runSliceCursor (srcCtaArgs r 1) (paramsSrcMem noIntraNegParams) 30
        (hop1PutSlice "in_splits_offsets" "trans_in_splits_offsets" "relay_splits" "input"
          "transfer_buffer" noIntraNegParams.maxNumToken noIntraNegParams.H 2 1).start st).map
      fun (evs, pc, _) => (evs, pc.deliveredCount)) =
    some (((srcPushExplicitPlan .verbatim noIntraNegParams r).drop 4 |>.take 24).map (·.emit.event), 12) := by
  have h := src_hop1Put_exact_noIntraNeg r
  have heq : (((srcPushExplicitPlan .verbatim noIntraNegParams r).drop 4 |>.take 24).map (·.emit.event)) =
      expectedHop1PutEvents noIntraNegParams r := by
    simp [srcPushExplicitPlan, eventsToSteps, expectedHop1PutEvents]
  rw [heq]; exact h

/-- On `noIntraNegParams`, the 12 C11 Hop-2 events executed by `sourceSliceLaunch`'s `metaCta r`
(steps `25..36` in `.verbatim`) match the exact `Cursor.prepare`/`Cursor.resume` output of compiled
`c11FwdPutSlice` (including `deliveredCount = 4`). -/
theorem sourceSliceLaunch_c11FwdPut_matches_cursor_noIntraNeg (r : Fin 4) :
    let st : BlockState :=
      { (default : BlockState) with
        pids := DistState.programIds [0]
        numPids := fun ax => if ax = 0 then 2 else 1 }
    ((runSliceCursor (srcCtaArgs r 0) (paramsSrcMem noIntraNegParams) 20
        (c11FwdPutSlice "relay_splits" "transfer_buffer"
          noIntraNegParams.maxNumToken noIntraNegParams.H 2 1).start st).map
      fun (evs, pc, _) => (evs, pc.deliveredCount)) =
    some (((srcMetaExplicitPlan .verbatim noIntraNegParams r).drop 25 |>.take 12).map (·.emit.event), 4) := by
  have h := src_c11FwdPut_exact_noIntraNeg r
  have heq : (((srcMetaExplicitPlan .verbatim noIntraNegParams r).drop 25 |>.take 12).map (·.emit.event)) =
      expectedC11FwdPutEvents noIntraNegParams r := by
    simp [srcMetaExplicitPlan, eventsToSteps, expectedC11FwdPutEvents]
  rw [heq]; exact h

/-! ## 4. Unconditional 7-Field `SoundLaunch` (All 5 Modes, Warp NestedPath, M2 RosterDiscipline) -/

/-- Exact plan lookup helper for any agent `a`. -/
noncomputable def srcExplicitPlanOf (mode : SourceLaunchMode) (p : Params) (a : Agent) : List SrcPlanStep :=
  match agentRole a with
  | some (Bool.true, r) => srcMetaExplicitPlan mode p r
  | some (Bool.false, r) => srcPushExplicitPlan mode p r
  | none => []

theorem metaWarp_within_metaCta (r : Fin 4) : (metaWarp r).within (metaCta r) := by
  simp [metaWarp, metaCta, Agent.within, Agent.cta?]

private theorem srcMetaExplicitPlan_seg_agent (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    {s : SrcPlanStep} (hs : s ∈ srcMetaExplicitPlan mode p r) :
    s.seg.agent = metaCta r ∧ s.seg.FootprintSound := by
  have hmem_ev : ∀ act seg evs, ∀ x ∈ eventsToSteps act seg evs, x.seg = seg := by
    intro act seg evs x hx; obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx; rfl
  have hcheck_nop : ∀ act evs, s ∈ eventsToSteps act (srcNoopSeg (metaCta r)) evs →
      s.seg.agent = metaCta r ∧ s.seg.FootprintSound := by
    intro act evs hm; rw [hmem_ev act (srcNoopSeg (metaCta r)) evs s hm]
    exact ⟨rfl, srcNoopSeg_footprintSound (metaCta r)⟩
  unfold srcMetaExplicitPlan at hs
  simp only [List.mem_append, List.mem_singleton] at hs
  rcases hs with (((((((((((((h1 | h2) | h3) | h4) | h5) | h6) | h7) | h8) | h9) | h10) | h11) | h12) | h13) | h14) | h15
  · exact hcheck_nop _ _ h1
  · split_ifs at h2 with hm
    · exact hcheck_nop _ _ h2
    · cases h2
  · exact hcheck_nop _ _ h3
  · subst h4; exact ⟨rfl, srcBuildMetaSeg_footprintSound r⟩
  · exact hcheck_nop _ _ h5
  · split_ifs at h6 with hm <;> exact hcheck_nop _ _ h6
  · split_ifs at h7 with hm <;> exact hcheck_nop _ _ h7
  · subst h8; exact ⟨rfl, srcComputeOutMetaSeg_footprintSound r⟩
  · split_ifs at h9 with hm
    · cases h9
    · exact hcheck_nop _ _ h9
  · exact hcheck_nop _ _ h10
  · exact hcheck_nop _ _ h11
  · exact hcheck_nop _ _ h12
  · split_ifs at h13 with hm
    · simp only [List.mem_append] at h13
      rcases h13 with h13a | h13b <;> exact hcheck_nop _ _ (by assumption)
    · exact hcheck_nop _ _ h13
  · subst h14; exact ⟨rfl, srcLocalCopySeg_footprintSound p r 0⟩
  · exact hcheck_nop _ _ h15

private theorem srcPushExplicitPlan_seg_agent (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    {s : SrcPlanStep} (hs : s ∈ srcPushExplicitPlan mode p r) :
    s.seg.agent = pushCta r ∧ s.seg.FootprintSound := by
  have hmem_ev : ∀ act seg evs, ∀ x ∈ eventsToSteps act seg evs, x.seg = seg := by
    intro act seg evs x hx; obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx; rfl
  have hcheck_nop : ∀ act evs, s ∈ eventsToSteps act (srcNoopSeg (pushCta r)) evs →
      s.seg.agent = pushCta r ∧ s.seg.FootprintSound := by
    intro act evs hm; rw [hmem_ev act (srcNoopSeg (pushCta r)) evs s hm]
    exact ⟨rfl, srcNoopSeg_footprintSound (pushCta r)⟩
  unfold srcPushExplicitPlan at hs
  simp only [List.mem_append, List.mem_singleton] at hs
  rcases hs with (((((h1 | h2) | h3) | h4) | h5) | h6) | h7
  · exact hcheck_nop _ _ h1
  · exact hcheck_nop _ _ h2
  · split_ifs at h3 with hm <;>
    · simp only [List.mem_append] at h3
      rcases h3 with h3a | h3b <;> exact hcheck_nop _ _ (by assumption)
  · exact hcheck_nop _ _ h4
  · split_ifs at h5 with hm
    · simp only [List.mem_append] at h5
      rcases h5 with h5a | h5b <;> exact hcheck_nop _ _ (by assumption)
    · exact hcheck_nop _ _ h5
  · subst h6; exact ⟨rfl, srcLocalCopySeg_footprintSound p r 1⟩
  · exact hcheck_nop _ _ h7

private theorem srcMetaExplicitPlan_emit_ok (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    {s : SrcPlanStep} (hs : s ∈ srcMetaExplicitPlan mode p r) :
    (s.emit.actor = metaCta r ∨ s.emit.actor = metaWarp r) ∧
    (∀ t b, s.emit.event = .initiate t → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    (∀ t, s.emit.event ≠ .complete t) := by
  have hmem_ev : ∀ act seg evs, ∀ x ∈ eventsToSteps act seg evs, x.emit.actor = act ∧ x.emit.event ∈ evs := by
    intro act seg evs x hx; obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx; exact ⟨rfl, he⟩
  unfold srcMetaExplicitPlan at hs
  simp only [List.mem_append, List.mem_singleton] at hs
  rcases hs with (((((((((((((h1 | h2) | h3) | h4) | h5) | h6) | h7) | h8) | h9) | h10) | h11) | h12) | h13) | h14) | h15
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h1
    refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · split_ifs at h2 with hm
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h2
      refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp [splitMetaC8Steps] at hev),
        (by intro t he; rw [he] at hev; simp [splitMetaC8Steps] at hev)⟩
    · cases h2
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h3
    refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · subst h4; exact ⟨Or.inl rfl, (by rintro _ _ h _; cases h), (by intro _ h; cases h)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h5
    refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · split_ifs at h6 with hm
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h6
      refine ⟨Or.inr hact, ?_, (by intro t he; rw [he] at hev; simp [splitMetaExSteps] at hev)⟩
      intro t b he hb; rw [he] at hev
      simp only [List.mem_cons, List.not_mem_nil, or_false, Event.initiate.injEq] at hev
      rcases hev with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
        simp [srcSplitMetaTransfer] at hb <;> subst hb <;> simp [Counter.IsBarrier]
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h6
      refine ⟨Or.inr hact, ?_, (by intro t he; rw [he] at hev; simp at hev)⟩
      intro t b he hb; rw [he] at hev
      simp only [List.mem_cons, List.not_mem_nil, or_false, Event.initiate.injEq] at hev
      rcases hev with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
        simp [srcMetaTransfer] at hb <;> subst hb <;> simp [Counter.IsBarrier]
  · split_ifs at h7 with hm
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h7
      refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp [splitMetaWaitSteps] at hev),
        (by intro t he; rw [he] at hev; simp [splitMetaWaitSteps] at hev)⟩
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h7
      refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · subst h8; exact ⟨Or.inl rfl, (by rintro _ _ h _; cases h), (by intro _ h; cases h)⟩
  · split_ifs at h9 with hm
    · cases h9
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h9
      refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h10
    unfold expectedC11FwdPutEvents at hev
    simp only [List.append_assoc, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hev
    refine ⟨Or.inl hact, ?_, (by intro t he; rw [he] at hev; rcases hev with h|h|h|h|h|h|h|h|h|h|h|h <;> cases h)⟩
    intro t b he hb; rw [he] at hev
    rcases hev with h|h|h|h|h|h|h|h|h|h|h|h <;> cases h <;> simp [srcHop2FwdTransfer] at hb <;>
      subst hb <;> simp [Counter.IsBarrier]
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h11
    refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h12
    refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · split_ifs at h13 with hm
    · simp only [List.mem_append] at h13
      rcases h13 with h13a | h13b
      · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h13a
        refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
      · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h13b
        refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp [splitMetaWaitSteps] at hev),
          (by intro t he; rw [he] at hev; simp [splitMetaWaitSteps] at hev)⟩
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h13
      refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · subst h14; exact ⟨Or.inl rfl, (by rintro _ _ h _; cases h), (by intro _ h; cases h)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h15
    refine ⟨Or.inl hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩

private theorem srcPushExplicitPlan_emit_ok (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    {s : SrcPlanStep} (hs : s ∈ srcPushExplicitPlan mode p r) :
    s.emit.actor = pushCta r ∧
    (∀ t b, s.emit.event = .initiate t → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    (∀ t, s.emit.event ≠ .complete t) := by
  have hmem_ev : ∀ act seg evs, ∀ x ∈ eventsToSteps act seg evs, x.emit.actor = act ∧ x.emit.event ∈ evs := by
    intro act seg evs x hx; obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx; exact ⟨rfl, he⟩
  unfold srcPushExplicitPlan at hs
  simp only [List.mem_append, List.mem_singleton] at hs
  rcases hs with (((((h1 | h2) | h3) | h4) | h5) | h6) | h7
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h1
    refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h2
    unfold expectedHop1PutEvents at hev
    simp only [List.append_assoc, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hev
    refine ⟨hact, ?_, ?_⟩
    · intro t b he hb; rw [he] at hev
      rcases hev with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> cases h <;>
        simp [srcHop1DataTransfer, srcHop1SplitDescTransfer, srcHop1OffDescTransfer] at hb <;>
        subst hb <;> simp [Counter.IsBarrier]
    · intro t he; rw [he] at hev
      rcases hev with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> cases h
  · split_ifs at h3 with hm <;>
    · simp only [List.mem_append] at h3
      rcases h3 with ha | hb <;>
      · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s (by assumption)
        refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h4
    refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · split_ifs at h5 with hm
    · simp only [List.mem_append] at h5
      rcases h5 with ha | hb
      · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s ha
        refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
      · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s hb
        refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp [splitMetaWaitSteps] at hev),
          (by intro t he; rw [he] at hev; simp [splitMetaWaitSteps] at hev)⟩
    · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h5
      refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩
  · subst h6; exact ⟨rfl, (by rintro _ _ h _; cases h), (by intro _ h; cases h)⟩
  · obtain ⟨hact, hev⟩ := hmem_ev _ _ _ s h7
    refine ⟨hact, (by rintro _ _ he _; rw [he] at hev; simp at hev), (by intro t he; rw [he] at hev; simp at hev)⟩

/-! ### Fast M2 `RosterDiscipline` Verification via Barrier Event Extraction -/

private def barrierEventsOf (plan : List SrcPlanStep) (a : Agent) (c : Counter) : List Event :=
  plan.filterMap fun st =>
    if st.emit.actor = a then
      match st.emit.event with
      | .bump b => if b.counter = c then some st.emit.event else none
      | .wait c' _ _ _ => if c' = c then some st.emit.event else none
      | _ => none
    else none

private theorem barrierEventsOf_append (p₁ p₂ : List SrcPlanStep) (a : Agent) (c : Counter) :
    barrierEventsOf (p₁ ++ p₂) a c = barrierEventsOf p₁ a c ++ barrierEventsOf p₂ a c := by
  simp [barrierEventsOf, List.filterMap_append]

private theorem barrierEventsOf_eventsToSteps_ne_actor {act a : Agent} (hne : act ≠ a)
    (seg : Segment) (evs : List Event) (c : Counter) :
    barrierEventsOf (eventsToSteps act seg evs) a c = [] := by
  induction evs with
  | nil => rfl
  | cons e es ih => simp [barrierEventsOf, eventsToSteps, hne, ih]

private theorem barrierEventsOf_eventsToSteps_nonbar (a : Agent) (seg : Segment) (evs : List Event)
    (c : Counter) (hc : c.IsBarrier)
    (hnb : ∀ e ∈ evs, (∀ b, e = .bump b → ¬ b.counter.IsBarrier) ∧
                      (∀ c' cmp n m, e = .wait c' cmp n m → ¬ c'.IsBarrier)) :
    barrierEventsOf (eventsToSteps a seg evs) a c = [] := by
  induction evs with
  | nil => rfl
  | cons e es ih =>
    have he := hnb e (List.mem_cons_self ..)
    have htl := ih (fun x hx => hnb x (List.mem_cons_of_mem _ hx))
    simp only [eventsToSteps, List.map_cons, barrierEventsOf, List.filterMap_cons, ↓reduceIte]
    cases e with
    | bump b =>
      have hne : b.counter ≠ c := fun h => he.1 b rfl (h ▸ hc)
      simp only [hne, ↓reduceIte]; exact htl
    | wait c' cmp n m =>
      have hne : c' ≠ c := fun h => he.2 c' cmp n m rfl (h ▸ hc)
      simp only [hne, ↓reduceIte]; exact htl
    | _ => exact htl

private theorem barrierEventsOf_expectedC11 (p : Params) (r : Fin 4) (c : Counter) (hc : c.IsBarrier) :
    barrierEventsOf (eventsToSteps (metaCta r) (srcNoopSeg (metaCta r)) (expectedC11FwdPutEvents p r))
      (metaCta r) c = [] := by
  apply barrierEventsOf_eventsToSteps_nonbar _ _ _ _ hc
  intro e he
  unfold expectedC11FwdPutEvents at he
  simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    exact ⟨(by rintro _ h; cases h), (by rintro _ _ _ _ h; cases h)⟩

private theorem barrierEventsOf_expectedHop1 (p : Params) (r : Fin 4) (c : Counter) (hc : c.IsBarrier) :
    barrierEventsOf (eventsToSteps (pushCta r) (srcNoopSeg (pushCta r)) (expectedHop1PutEvents p r))
      (pushCta r) c = [] := by
  apply barrierEventsOf_eventsToSteps_nonbar _ _ _ _ hc
  intro e he
  unfold expectedHop1PutEvents at he
  simp only [List.append_assoc, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    exact ⟨(by rintro _ h; cases h), (by rintro _ _ _ _ h; cases h)⟩

private theorem barrierEventsOf_splitMetaC8 (r : Fin 4) (c : Counter) (hc : c.IsBarrier) :
    barrierEventsOf (splitMetaC8Steps r) (metaCta r) c = [] := by
  apply barrierEventsOf_eventsToSteps_nonbar _ _ _ _ hc
  intro e he
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
  all_goals exact ⟨(by rintro _ h; cases h <;> simp [Counter.IsBarrier]), (by rintro _ _ _ _ h; cases h)⟩

private theorem barrierEventsOf_splitMetaWait (a : Agent) (r : Fin 4) (c : Counter) (hc : c.IsBarrier) :
    barrierEventsOf (splitMetaWaitSteps a r) a c = [] := by
  apply barrierEventsOf_eventsToSteps_nonbar _ _ _ _ hc
  intro e he
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
  all_goals exact ⟨(by rintro _ h; cases h), (by rintro _ _ _ _ h; cases h; simp [Counter.IsBarrier])⟩

private theorem barrierEventsOf_splitMetaEx (r : Fin 4) (c : Counter) :
    barrierEventsOf (splitMetaExSteps r) (metaCta r) c = [] :=
  barrierEventsOf_eventsToSteps_ne_actor (by simp [metaWarp, metaCta]) _ _ _

private theorem srcMeta_barrierEvents_peBar (mode : SourceLaunchMode) (p : Params) (r : Fin 4) :
    barrierEventsOf (srcMetaExplicitPlan mode p r) (metaCta r) peBar =
      [ .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 4 (.shmem .acquire),
        .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 8 (.shmem .acquire) ] := by
  have hpe : peBar.IsBarrier := by simp [peBar, Counter.IsBarrier]
  have hne_m : metaWarp r ≠ metaCta r := by simp [metaWarp, metaCta]
  unfold srcMetaExplicitPlan
  cases mode <;>
    simp only [↓reduceIte, reduceCtorEq, barrierEventsOf_append,
      barrierEventsOf_expectedC11 p r peBar hpe,
      barrierEventsOf_splitMetaC8 r peBar hpe,
      barrierEventsOf_splitMetaWait (metaCta r) r peBar hpe,
      barrierEventsOf_splitMetaEx r peBar,
      barrierEventsOf_eventsToSteps_ne_actor hne_m] <;>
    simp [barrierEventsOf, eventsToSteps, peBar, gridBar]

private theorem srcMeta_barrierEvents_gridBar (mode : SourceLaunchMode) (p : Params) (r q : Fin 4) :
    barrierEventsOf (srcMetaExplicitPlan mode p r) (metaCta r) (gridBar q) =
      if r = q then
        [ .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
          .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
          .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
          .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
          .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
          .wait (gridBar r) .ge 6 (.atomic .gpu .acquire) ]
      else [] := by
  have hgr : (gridBar q).IsBarrier := by simp [gridBar, Counter.IsBarrier]
  have hne_m : metaWarp r ≠ metaCta r := by simp [metaWarp, metaCta]
  have hne_pg : peBar ≠ gridBar q := by simp [peBar, gridBar]; omega
  have hnotw : ∀ x, Counter.word x ≠ gridBar q := by intro x h; cases h
  have hnotd : ∀ x, Counter.delivered x ≠ gridBar q := by intro x h; cases h
  unfold srcMetaExplicitPlan
  by_cases hrq : r = q
  · subst hrq
    cases mode <;>
      simp only [↓reduceIte, reduceCtorEq, barrierEventsOf_append,
        barrierEventsOf_expectedC11 p r (gridBar r) hgr,
        barrierEventsOf_splitMetaC8 r (gridBar r) hgr,
        barrierEventsOf_splitMetaWait (metaCta r) r (gridBar r) hgr,
        barrierEventsOf_splitMetaEx r (gridBar r),
        barrierEventsOf_eventsToSteps_ne_actor hne_m] <;>
      simp [barrierEventsOf, eventsToSteps, hne_pg, hnotw, hnotd]
  · have hne_g : gridBar r ≠ gridBar q := fun h => hrq (by simp [gridBar] at h; exact Fin.ext h)
    cases mode <;>
      simp only [hrq, ↓reduceIte, reduceCtorEq, barrierEventsOf_append,
        barrierEventsOf_expectedC11 p r (gridBar q) hgr,
        barrierEventsOf_splitMetaC8 r (gridBar q) hgr,
        barrierEventsOf_splitMetaWait (metaCta r) r (gridBar q) hgr,
        barrierEventsOf_splitMetaEx r (gridBar q),
        barrierEventsOf_eventsToSteps_ne_actor hne_m] <;>
      simp [barrierEventsOf, eventsToSteps, hne_pg, hne_g, hnotw, hnotd]

private theorem srcMeta_barrierEvents_other (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    (c : Counter) (hc : c.IsBarrier) (hne1 : c ≠ peBar) (hne2 : c ≠ gridBar r) :
    barrierEventsOf (srcMetaExplicitPlan mode p r) (metaCta r) c = [] := by
  have hne_m : metaWarp r ≠ metaCta r := by simp [metaWarp, metaCta]
  have hnotw : ∀ q, Counter.word q ≠ c := fun q h => by subst h; simp [Counter.IsBarrier] at hc
  have hnotd : ∀ a, Counter.delivered a ≠ c := fun a h => by subst h; simp [Counter.IsBarrier] at hc
  unfold srcMetaExplicitPlan
  cases mode <;>
    simp only [↓reduceIte, reduceCtorEq, barrierEventsOf_append,
      barrierEventsOf_expectedC11 p r c hc,
      barrierEventsOf_splitMetaC8 r c hc,
      barrierEventsOf_splitMetaWait (metaCta r) r c hc,
      barrierEventsOf_splitMetaEx r c,
      barrierEventsOf_eventsToSteps_ne_actor hne_m] <;>
    simp [barrierEventsOf, eventsToSteps, hne1.symm, hne2.symm, hnotw, hnotd]

private theorem srcPush_barrierEvents_gridBar (mode : SourceLaunchMode) (p : Params) (r q : Fin 4) :
    barrierEventsOf (srcPushExplicitPlan mode p r) (pushCta r) (gridBar q) =
      if r = q then
        [ .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
          .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
          .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
          .wait (gridBar r) .ge 4 (.atomic .gpu .acquire),
          .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
          .wait (gridBar r) .ge 6 (.atomic .gpu .acquire) ]
      else [] := by
  have hgr : (gridBar q).IsBarrier := by simp [gridBar, Counter.IsBarrier]
  have hnotw : ∀ x, Counter.word x ≠ gridBar q := by intro x h; cases h
  have hnotd : ∀ x, Counter.delivered x ≠ gridBar q := by intro x h; cases h
  unfold srcPushExplicitPlan
  by_cases hrq : r = q
  · subst hrq
    cases mode <;>
      simp only [↓reduceIte, reduceCtorEq, barrierEventsOf_append,
        barrierEventsOf_expectedHop1 p r (gridBar r) hgr,
        barrierEventsOf_splitMetaWait (pushCta r) r (gridBar r) hgr] <;>
      simp [barrierEventsOf, eventsToSteps, hnotw, hnotd]
  · have hne_g : gridBar r ≠ gridBar q := fun h => hrq (by simp [gridBar] at h; exact Fin.ext h)
    cases mode <;>
      simp only [hrq, ↓reduceIte, reduceCtorEq, barrierEventsOf_append,
        barrierEventsOf_expectedHop1 p r (gridBar q) hgr,
        barrierEventsOf_splitMetaWait (pushCta r) r (gridBar q) hgr] <;>
      simp [barrierEventsOf, eventsToSteps, hne_g, hnotw, hnotd]

private theorem srcPush_barrierEvents_other (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    (c : Counter) (hc : c.IsBarrier) (hne : c ≠ gridBar r) :
    barrierEventsOf (srcPushExplicitPlan mode p r) (pushCta r) c = [] := by
  have hnotw : ∀ q, Counter.word q ≠ c := fun q h => by subst h; simp [Counter.IsBarrier] at hc
  have hnotd : ∀ a, Counter.delivered a ≠ c := fun a h => by subst h; simp [Counter.IsBarrier] at hc
  unfold srcPushExplicitPlan
  cases mode <;>
    simp only [↓reduceIte, reduceCtorEq, barrierEventsOf_append,
      barrierEventsOf_expectedHop1 p r c hc,
      barrierEventsOf_splitMetaWait (pushCta r) r c hc] <;>
    simp [barrierEventsOf, eventsToSteps, hne.symm, hnotw, hnotd]

private theorem srcPlan_barrier_stream_meta (mode : SourceLaunchMode) (p : Params) (r : Fin 4)
    (c : Counter) :
    ∀ st ∈ srcMetaExplicitPlan mode p r, st.emit.actor ≠ metaCta r →
      (∀ b, st.emit.event.bump? = some b → b.counter ≠ c) ∧
      (∀ cmp n m, st.emit.event ≠ .wait c cmp n m) := by
  intro st hst hne
  unfold srcMetaExplicitPlan at hst
  simp only [List.mem_append, List.mem_singleton] at hst
  have hmem_ev : ∀ act seg evs, ∀ x ∈ eventsToSteps act seg evs, x.emit.actor = act ∧ x.emit.event ∈ evs := by
    intro act seg evs x hx; obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx; exact ⟨rfl, he⟩
  rcases hst with (((((((((((((h1 | h2) | h3) | h4) | h5) | h6) | h7) | h8) | h9) | h10) | h11) | h12) | h13) | h14) | h15
  · exact False.elim (hne (hmem_ev _ _ _ st h1).1)
  · split_ifs at h2 with hm
    · exact False.elim (hne (hmem_ev _ _ _ st h2).1)
    · cases h2
  · exact False.elim (hne (hmem_ev _ _ _ st h3).1)
  · subst h4; exact False.elim (hne rfl)
  · exact False.elim (hne (hmem_ev _ _ _ st h5).1)
  · split_ifs at h6 with hm <;>
    · obtain ⟨_, hev⟩ := hmem_ev _ _ _ st h6
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hev
      rcases hev with h|h|h|h|h|h|h|h <;> rw [h] <;> exact ⟨by simp [Event.bump?], by simp⟩
  · split_ifs at h7 with hm <;> exact False.elim (hne (hmem_ev _ _ _ st h7).1)
  · subst h8; exact False.elim (hne rfl)
  · split_ifs at h9 with hm
    · cases h9
    · exact False.elim (hne (hmem_ev _ _ _ st h9).1)
  · exact False.elim (hne (hmem_ev _ _ _ st h10).1)
  · exact False.elim (hne (hmem_ev _ _ _ st h11).1)
  · exact False.elim (hne (hmem_ev _ _ _ st h12).1)
  · split_ifs at h13 with hm
    · simp only [List.mem_append] at h13
      rcases h13 with ha | hb <;> exact False.elim (hne (hmem_ev _ _ _ st (by assumption)).1)
    · exact False.elim (hne (hmem_ev _ _ _ st h13).1)
  · subst h14; exact False.elim (hne rfl)
  · exact False.elim (hne (hmem_ev _ _ _ st h15).1)

private def traceBarrierEvents (tr : Trace) (a : Agent) (c : Counter) : List Event :=
  tr.filterMap fun x =>
    if x.1 = a then
      match x.2 with
      | .bump b => if b.counter = c then some x.2 else none
      | .wait c' _ _ _ => if c' = c then some x.2 else none
      | _ => none
    else none

private theorem traceBarrierEvents_append (tr₁ tr₂ : Trace) (a : Agent) (c : Counter) :
    traceBarrierEvents (tr₁ ++ tr₂) a c = traceBarrierEvents tr₁ a c ++ traceBarrierEvents tr₂ a c := by
  simp [traceBarrierEvents, List.filterMap_append]

private def isBumpOf (c : Counter) : Event → Bool
  | .bump b => decide (b.counter = c)
  | _ => Bool.false

private theorem trace_arrivals_eq_barrier_bumps (tr : Trace) (a : Agent) (c : Counter)
    (hcomp : ∀ o t, (o, Event.complete t) ∈ tr → ∀ b, t.completion = some b → b.counter ≠ c) :
    Trace.arrivals tr a c = ((traceBarrierEvents tr a c).filter (isBumpOf c)).length := by
  induction tr with
  | nil => rfl
  | cons x xs ih =>
    have ih' := ih (fun o t hm => hcomp o t (List.mem_cons_of_mem _ hm))
    rcases x with ⟨act, ev⟩
    simp only [Trace.arrivals, traceBarrierEvents, List.countP_cons, List.filterMap_cons]
    change (List.countP _ xs + _) = _
    rw [show List.countP (fun x => decide (x.1 = a ∧ Option.map Bump.counter x.2.bump? = some c)) xs =
        Trace.arrivals xs a c from rfl,
      show List.filterMap (fun x => if x.1 = a then match x.2 with
        | .bump b => if b.counter = c then some x.2 else none
        | .wait c' _ _ _ => if c' = c then some x.2 else none
        | _ => none else none) xs = traceBarrierEvents xs a c from rfl, ih']
    by_cases ha : act = a
    · subst ha
      cases ev with
      | bump b =>
        by_cases hbc : b.counter = c
        · simp [hbc, Event.bump?, isBumpOf]
        · simp [hbc, Event.bump?, isBumpOf]
      | wait c' cmp n m =>
        by_cases hcc : c' = c
        · simp [hcc, Event.bump?, isBumpOf]
        · simp [hcc, Event.bump?, isBumpOf]
      | complete t =>
        have hnc : ∀ b, t.completion = some b → b.counter ≠ c := hcomp act t (List.mem_cons_self ..)
        cases ht : t.completion with
        | none => simp [Event.bump?, ht]
        | some b =>
          have hne : b.counter ≠ c := hnc b ht
          simp [Event.bump?, ht, hne]
      | _ => simp [Event.bump?]
    · simp [ha]

private theorem mem_traceBarrierEvents_iff (tr : Trace) (a : Agent) (c : Counter) (ev : Event)
    (hev : (∃ b, ev = .bump b ∧ b.counter = c) ∨ (∃ cmp n m, ev = .wait c cmp n m)) :
    ev ∈ traceBarrierEvents tr a c ↔ (a, ev) ∈ tr := by
  induction tr with
  | nil => simp [traceBarrierEvents]
  | cons x xs ih =>
    rcases x with ⟨act, e⟩
    simp only [traceBarrierEvents, List.filterMap_cons, List.mem_cons]
    constructor
    · intro h
      by_cases ha : act = a
      · subst ha
        simp only [↓reduceIte] at h
        cases e with
        | bump b =>
          by_cases hbc : b.counter = c
          · simp only [hbc, ↓reduceIte, List.mem_cons] at h
            rcases h with rfl | htl
            · exact Or.inl rfl
            · exact Or.inr (ih.mp htl)
          · simp only [hbc, ↓reduceIte] at h; exact Or.inr (ih.mp h)
        | wait c' cmp n m =>
          by_cases hcc : c' = c
          · subst hcc
            simp only [↓reduceIte, List.mem_cons] at h
            rcases h with rfl | htl
            · exact Or.inl rfl
            · exact Or.inr (ih.mp htl)
          · simp only [hcc, ↓reduceIte] at h; exact Or.inr (ih.mp h)
        | _ => exact Or.inr (ih.mp h)
      · simp only [ha, ↓reduceIte] at h; exact Or.inr (ih.mp h)
    · rintro (heq | htl)
      · cases heq
        · simp only [↓reduceIte]
          rcases hev with ⟨b, rfl, hbc⟩ | ⟨cmp, n, m, rfl⟩
          · simp [hbc]
          · simp
      · have := ih.mpr htl
        by_cases ha : act = a
        · subst ha; simp only [↓reduceIte]
          cases e with
          | bump b =>
            by_cases hbc : b.counter = c
            · simp only [hbc, ↓reduceIte, List.mem_cons]; exact Or.inr this
            · simp only [hbc, ↓reduceIte]; exact this
          | wait c' cmp n m =>
            by_cases hcc : c' = c
            · simp only [hcc, ↓reduceIte, List.mem_cons]; exact Or.inr this
            · simp only [hcc, ↓reduceIte]; exact this
          | _ => exact this
        · simp only [ha, ↓reduceIte]; exact this

private theorem barrierEventsOf_take_succ (plan : List SrcPlanStep) (a : Agent) (c : Counter)
    (n : Nat) (st : SrcPlanStep) (hget : plan[n]? = some st) :
    barrierEventsOf (plan.take (n + 1)) a c =
      barrierEventsOf (plan.take n) a c ++ barrierEventsOf [st] a c := by
  have hlt : n < plan.length := (List.getElem?_eq_some_iff.mp hget).1
  have hst : plan[n] = st := (List.getElem?_eq_some_iff.mp hget).2
  rw [List.take_succ_eq_append_getElem hlt, hst]
  simp [barrierEventsOf, List.filterMap_append]

private theorem split_eq_four {α : Type} {a d : List α} {x y₁ y₂ y₃ y₄ : α}
    (h : [y₁, y₂, y₃, y₄] = a ++ [x] ++ d) :
    (a = [] ∧ x = y₁) ∨ (a = [y₁] ∧ x = y₂) ∨ (a = [y₁, y₂] ∧ x = y₃) ∨ (a = [y₁, y₂, y₃] ∧ x = y₄) := by
  rcases a with _ | ⟨a₁, _ | ⟨a₂, _ | ⟨a₃, _ | ⟨a₄, rest⟩⟩⟩⟩ <;> simp at h
  · exact Or.inl ⟨rfl, h.1.symm⟩
  · exact Or.inr (Or.inl ⟨by rw [h.1], h.2.1.symm⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨by rw [h.1, h.2.1], h.2.2.1.symm⟩))
  · exact Or.inr (Or.inr (Or.inr ⟨by rw [h.1, h.2.1, h.2.2.1], h.2.2.2.1.symm⟩))

private theorem split_eq_six {α : Type} {a d : List α} {x y₁ y₂ y₃ y₄ y₅ y₆ : α}
    (h : [y₁, y₂, y₃, y₄, y₅, y₆] = a ++ [x] ++ d) :
    (a = [] ∧ x = y₁) ∨ (a = [y₁] ∧ x = y₂) ∨ (a = [y₁, y₂] ∧ x = y₃) ∨
    (a = [y₁, y₂, y₃] ∧ x = y₄) ∨ (a = [y₁, y₂, y₃, y₄] ∧ x = y₅) ∨
    (a = [y₁, y₂, y₃, y₄, y₅] ∧ x = y₆) := by
  rcases a with _ | ⟨a₁, _ | ⟨a₂, _ | ⟨a₃, _ | ⟨a₄, _ | ⟨a₅, _ | ⟨a₆, rest⟩⟩⟩⟩⟩⟩ <;> simp at h
  · exact Or.inl ⟨rfl, h.1.symm⟩
  · exact Or.inr (Or.inl ⟨by rw [h.1], h.2.1.symm⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨by rw [h.1, h.2.1], h.2.2.1.symm⟩))
  · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by rw [h.1, h.2.1, h.2.2.1], h.2.2.2.1.symm⟩)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by rw [h.1, h.2.1, h.2.2.1, h.2.2.2.1], h.2.2.2.2.1.symm⟩))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by rw [h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1], h.2.2.2.2.2.1.symm⟩))))

private theorem plan_split_at {plan : List SrcPlanStep} {a : Agent} {c : Counter}
    {n : Nat} {st : SrcPlanStep} (hget : plan[n]? = some st) :
    barrierEventsOf plan a c =
      barrierEventsOf (plan.take n) a c ++ barrierEventsOf [st] a c ++
      barrierEventsOf (plan.drop (n + 1)) a c := by
  have hlt : n < plan.length := (List.getElem?_eq_some_iff.mp hget).1
  have heq : plan[n] = st := (List.getElem?_eq_some_iff.mp hget).2
  have h1 : plan = plan.take n ++ [st] ++ plan.drop (n + 1) := by
    have h2 := List.take_append_drop (n + 1) plan
    rw [List.take_succ_eq_append_getElem hlt, heq] at h2
    simpa [List.append_assoc] using h2.symm
  conv_lhs => rw [h1]
  simp only [barrierEventsOf_append, List.append_assoc]

private theorem alternating_roster_step {tr : Trace} {a : Agent} {c : Counter}
    {members : List Agent} {bm wm : Mode} {k : Nat}
    (hcomp : ∀ o t, (o, Event.complete t) ∈ tr → ∀ b, t.completion = some b → b.counter ≠ c)
    (hros : fwdNoIntraBarRoster c = some members)
    (hnodup : members.Nodup) (hmem : a ∈ members) (hlen : members.length = k) :
    ∀ (ev : Event),
      (traceBarrierEvents tr a c = [] ∧ ev = .bump ⟨c, .add, 1, bm⟩) ∨
      (traceBarrierEvents tr a c = [.bump ⟨c, .add, 1, bm⟩] ∧ ev = .wait c .ge k wm) ∨
      (traceBarrierEvents tr a c = [.bump ⟨c, .add, 1, bm⟩, .wait c .ge k wm] ∧ ev = .bump ⟨c, .add, 1, bm⟩) ∨
      (traceBarrierEvents tr a c = [.bump ⟨c, .add, 1, bm⟩, .wait c .ge k wm, .bump ⟨c, .add, 1, bm⟩] ∧ ev = .wait c .ge (2 * k) wm) ∨
      (traceBarrierEvents tr a c = [.bump ⟨c, .add, 1, bm⟩, .wait c .ge k wm, .bump ⟨c, .add, 1, bm⟩, .wait c .ge (2 * k) wm] ∧ ev = .bump ⟨c, .add, 1, bm⟩) ∨
      (traceBarrierEvents tr a c = [.bump ⟨c, .add, 1, bm⟩, .wait c .ge k wm, .bump ⟨c, .add, 1, bm⟩, .wait c .ge (2 * k) wm, .bump ⟨c, .add, 1, bm⟩] ∧ ev = .wait c .ge (3 * k) wm) →
      (∀ b, ev.bump? = some b → b.counter = c →
        ∃ m' mem', fwdNoIntraBarRoster c = some mem' ∧ mem'.Nodup ∧ a ∈ mem' ∧
          b = ⟨c, .add, 1, m'⟩ ∧
          (Trace.arrivals tr a c = 0 ∨
            ∃ wm', (a, .wait c .ge (Trace.arrivals tr a c * mem'.length) wm') ∈ tr)) ∧
      (∀ cmp n m mem', ev = .wait c cmp n m → fwdNoIntraBarRoster c = some mem' →
        a ∈ mem' ∧ cmp = .ge ∧ 0 < Trace.arrivals tr a c ∧
          n = Trace.arrivals tr a c * mem'.length) := by
  intro ev hcase
  have harr := trace_arrivals_eq_barrier_bumps tr a c hcomp
  have hwait_mem : ∀ n', .wait c .ge n' wm ∈ traceBarrierEvents tr a c → (a, .wait c .ge n' wm) ∈ tr :=
    fun n' hm => (mem_traceBarrierEvents_iff tr a c (.wait c .ge n' wm) (Or.inr ⟨.ge, n', wm, rfl⟩)).mp hm
  rcases hcase with ⟨ht, rfl⟩ | ⟨ht, rfl⟩ | ⟨ht, rfl⟩ | ⟨ht, rfl⟩ | ⟨ht, rfl⟩ | ⟨ht, rfl⟩
  · rw [ht] at harr; dsimp only [List.filter, List.length] at harr
    refine ⟨fun b hb _ => ?_, fun _ _ _ _ h _ => by cases h⟩
    cases hb; exact ⟨bm, members, hros, hnodup, hmem, rfl, Or.inl harr⟩
  · rw [ht] at harr; simp only [isBumpOf, List.filter, decide_true, List.length_singleton] at harr
    refine ⟨(fun _ hb _ => by cases hb), fun cmp n m mem' hw hros' => ?_⟩
    cases hw; rw [hros] at hros'; cases hros'
    refine ⟨hmem, rfl, by omega, by rw [harr, hlen, Nat.one_mul]⟩
  · rw [ht] at harr; simp only [isBumpOf, List.filter, decide_true, List.length_singleton] at harr
    refine ⟨fun b hb _ => ?_, fun _ _ _ _ h _ => by cases h⟩
    cases hb
    refine ⟨bm, members, hros, hnodup, hmem, rfl, Or.inr ⟨wm, ?_⟩⟩
    rw [harr, hlen, Nat.one_mul]
    exact hwait_mem k (by rw [ht]; simp)
  · rw [ht] at harr; simp only [isBumpOf, List.filter, decide_true, List.length_cons, List.length_nil] at harr
    refine ⟨(fun _ hb _ => by cases hb), fun cmp n m mem' hw hros' => ?_⟩
    cases hw; rw [hros] at hros'; cases hros'
    refine ⟨hmem, rfl, by omega, by rw [harr, hlen]⟩
  · rw [ht] at harr; simp only [isBumpOf, List.filter, decide_true, List.length_cons, List.length_nil] at harr
    refine ⟨fun b hb _ => ?_, fun _ _ _ _ h _ => by cases h⟩
    cases hb
    refine ⟨bm, members, hros, hnodup, hmem, rfl, Or.inr ⟨wm, ?_⟩⟩
    rw [harr, hlen]
    exact hwait_mem (2 * k) (by rw [ht]; simp)
  · rw [ht] at harr; simp only [isBumpOf, List.filter, decide_true, List.length_cons, List.length_nil] at harr
    refine ⟨(fun _ hb _ => by cases hb), fun cmp n m mem' hw hros' => ?_⟩
    cases hw; rw [hros] at hros'; cases hros'
    refine ⟨hmem, rfl, by omega, by rw [harr, hlen]⟩

private theorem rosterDiscipline_append_one' {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hpre : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := by simpa using heq
    have htr : tr = pre := List.append_inj_left' heq' rfl
    have hy : x = y := by
      have := List.append_inj_right' heq' rfl
      simpa using this
    subst htr; subst hy
    exact hnew c hc
  | append_singleton post' z =>
    have heq' : tr ++ [x] = (pre ++ y :: post') ++ [z] := by
      simpa [List.append_assoc] using heq
    have htr : tr = pre ++ y :: post' := List.append_inj_left' heq' rfl
    exact hpre pre y post' htr c hc

private theorem fwdNoIntraBarRoster_peBar_ok (r : Fin 4) :
    ∃ members, fwdNoIntraBarRoster peBar = some members ∧ members.Nodup ∧
      metaCta r ∈ members ∧ members.length = 4 := by
  refine ⟨[metaCta 0, metaCta 1, metaCta 2, metaCta 3], rfl, ?_, ?_, rfl⟩
  · decide
  · fin_cases r <;> simp

private theorem fwdNoIntraBarRoster_gridBar_ok (r : Fin 4) (isMeta : Bool) :
    ∃ members, fwdNoIntraBarRoster (gridBar r) = some members ∧ members.Nodup ∧
      (if isMeta then metaCta r else pushCta r) ∈ members ∧ members.length = 2 := by
  refine ⟨[metaCta r, pushCta r], ?_, ?_, ?_, rfl⟩
  · fin_cases r <;> decide
  · simp [metaCta, pushCta]
  · cases isMeta <;> simp

private theorem srcPlan_roster_step {mode : SourceLaunchMode} {reach : ShmemReach} {p : Params}
    {w : CellWrites} {a : Agent} {isMeta : Bool} {r : Fin 4}
    (hrole : agentRole a = some (isMeta, r))
    {n : Nat} {st : SrcPlanStep} (hget : (srcExplicitPlanOf mode p a)[n]? = some st)
    {tr : Trace}
    (hcomp : ∀ o t, (o, Event.complete t) ∈ tr → ∀ b, t.completion = some b → ¬ b.counter.IsBarrier)
    (hbar : ∀ c, c.IsBarrier →
      traceBarrierEvents tr a c = barrierEventsOf ((srcExplicitPlanOf mode p a).take n) a c) :
    ∀ c, c.IsBarrier →
      (∀ b, st.emit.event.bump? = some b → b.counter = c →
        ∃ members m, (sourceSliceLaunch mode reach p w).roster c = some members ∧
          members.Nodup ∧ (sourceSliceLaunch mode reach p w).initialCount c = 0 ∧
          st.emit.actor ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr st.emit.actor c = 0 ∨
            ∃ m', (st.emit.actor, .wait c .ge (Trace.arrivals tr st.emit.actor c * members.length) m') ∈ tr)) ∧
      ∀ cmp num m members, st.emit.event = .wait c cmp num m →
        (sourceSliceLaunch mode reach p w).roster c = some members →
        st.emit.actor ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr st.emit.actor c ∧
          num = Trace.arrivals tr st.emit.actor c * members.length := by
  intro c hc
  have hcomp' : ∀ o t, (o, Event.complete t) ∈ tr → ∀ b, t.completion = some b → b.counter ≠ c :=
    fun o t hm b hb hbc => hcomp o t hm b hb (hbc ▸ hc)
  have hinit0 : (sourceSliceLaunch mode reach p w).initialCount c = 0 := by
    cases c <;> simp [Counter.IsBarrier] at hc ⊢ <;> rfl
  have hros_eq : (sourceSliceLaunch mode reach p w).roster = fwdNoIntraBarRoster := rfl
  rw [hros_eq]
  cases isMeta; swap
  ·
    have ha : a = metaCta r := agentRole_eq_true hrole
    subst ha
    have hplan : srcExplicitPlanOf mode p (metaCta r) = srcMetaExplicitPlan mode p r := by
      simp [srcExplicitPlanOf, hrole]
    rw [hplan] at hget
    have hbar' : traceBarrierEvents tr (metaCta r) c =
        barrierEventsOf ((srcMetaExplicitPlan mode p r).take n) (metaCta r) c := by
      simpa [hplan] using hbar c hc
    have hsplit := plan_split_at (a := metaCta r) (c := c) hget
    have hmem_st : st ∈ srcMetaExplicitPlan mode p r := List.mem_of_getElem? hget
    have hno_comp := (srcMetaExplicitPlan_emit_ok mode p r hmem_st).2.2
    have hstream := srcPlan_barrier_stream_meta mode p r c st hmem_st
    by_cases hact : st.emit.actor = metaCta r
    · rw [hact]
      by_cases hpe : c = peBar
      · subst hpe
        rw [srcMeta_barrierEvents_peBar] at hsplit
        obtain ⟨members, hros, hnodup, hmem, hlen⟩ := fwdNoIntraBarRoster_peBar_ok r
        have hstep_ok := alternating_roster_step (tr := tr) (a := metaCta r) (c := peBar)
          (bm := .shmem .release) (wm := .shmem .acquire) hcomp' hros hnodup hmem hlen
        have h1 : ∀ b, st.emit.event.bump? = some b → b.counter = peBar →
            barrierEventsOf [st] (metaCta r) peBar = [st.emit.event] := by
          intro b hb hbc
          cases he : st.emit.event with
          | bump b' => rw [he] at hb; cases hb; simp [barrierEventsOf, hact, he, hbc]
          | complete t => exact False.elim (hno_comp t he)
          | _ => rw [he] at hb; simp [Event.bump?] at hb
        have h2 : ∀ cmp num m, st.emit.event = .wait peBar cmp num m →
            barrierEventsOf [st] (metaCta r) peBar = [st.emit.event] := by
          intro cmp num m hw; simp [barrierEventsOf, hact, hw]
        refine ⟨fun b hb hbc => ?_, fun cmp num m mem' hw hros' => ?_⟩
        · rw [h1 b hb hbc, ← hbar'] at hsplit
          have hdisj := split_eq_four hsplit
          obtain ⟨m', mem', hros', hnd', hmem', hbeq, harr⟩ := (hstep_ok st.emit.event (by
            rcases hdisj with h | ⟨_, hx⟩ | h | ⟨_, hx⟩
            · exact Or.inl h
            · rw [hx] at hb; cases hb
            · exact Or.inr (Or.inr (Or.inl h))
            · rw [hx] at hb; cases hb)).1 b hb hbc
          exact ⟨mem', m', hros', hnd', hinit0, hmem', hbeq, harr⟩
        · rw [h2 cmp num m hw, ← hbar'] at hsplit
          have hdisj := split_eq_four hsplit
          exact (hstep_ok st.emit.event (by
            rcases hdisj with ⟨_, hx⟩ | h | ⟨_, hx⟩ | h
            · rw [hx] at hw; cases hw
            · exact Or.inr (Or.inl h)
            · rw [hx] at hw; cases hw
            · exact Or.inr (Or.inr (Or.inr (Or.inl h))))).2 cmp num m mem' hw hros'
      · by_cases hgr : c = gridBar r
        · subst hgr
          rw [srcMeta_barrierEvents_gridBar, if_pos rfl] at hsplit
          obtain ⟨members, hros, hnodup, hmem, hlen⟩ := fwdNoIntraBarRoster_gridBar_ok r Bool.true
          simp only [↓reduceIte] at hmem
          have hstep_ok := alternating_roster_step (tr := tr) (a := metaCta r) (c := gridBar r)
            (bm := .atomic .gpu .release) (wm := .atomic .gpu .acquire) hcomp' hros hnodup hmem hlen
          have h1 : ∀ b, st.emit.event.bump? = some b → b.counter = gridBar r →
              barrierEventsOf [st] (metaCta r) (gridBar r) = [st.emit.event] := by
            intro b hb hbc
            cases he : st.emit.event with
            | bump b' => rw [he] at hb; cases hb; simp [barrierEventsOf, hact, he, hbc]
            | complete t => exact False.elim (hno_comp t he)
            | _ => rw [he] at hb; simp [Event.bump?] at hb
          have h2 : ∀ cmp num m, st.emit.event = .wait (gridBar r) cmp num m →
              barrierEventsOf [st] (metaCta r) (gridBar r) = [st.emit.event] := by
            intro cmp num m hw; simp [barrierEventsOf, hact, hw]
          refine ⟨fun b hb hbc => ?_, fun cmp num m mem' hw hros' => ?_⟩
          · rw [h1 b hb hbc, ← hbar'] at hsplit
            have hdisj := split_eq_six hsplit
            obtain ⟨m', mem', hros', hnd', hmem', hbeq, harr⟩ := (hstep_ok st.emit.event (by
              rcases hdisj with h | ⟨_, hx⟩ | h | ⟨_, hx⟩ | h | ⟨_, hx⟩
              · exact Or.inl h
              · rw [hx] at hb; cases hb
              · exact Or.inr (Or.inr (Or.inl h))
              · rw [hx] at hb; cases hb
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))
              · rw [hx] at hb; cases hb)).1 b hb hbc
            exact ⟨mem', m', hros', hnd', hinit0, hmem', hbeq, harr⟩
          · rw [h2 cmp num m hw, ← hbar'] at hsplit
            have hdisj := split_eq_six hsplit
            exact (hstep_ok st.emit.event (by
              rcases hdisj with ⟨_, hx⟩ | h | ⟨_, hx⟩ | h | ⟨_, hx⟩ | h
              · rw [hx] at hw; cases hw
              · exact Or.inr (Or.inl h)
              · rw [hx] at hw; cases hw
              · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
              · rw [hx] at hw; cases hw
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h)))))).2 cmp num m mem' hw hros'
        · rw [srcMeta_barrierEvents_other mode p r c hc hpe hgr] at hsplit
          refine ⟨fun b hb hbc => ?_, fun cmp num m _ hw _ => ?_⟩
          · exfalso
            cases he : st.emit.event with
            | bump b' =>
              rw [he] at hb; cases hb
              have hne : barrierEventsOf [st] (metaCta r) c = [st.emit.event] := by
                simp [barrierEventsOf, hact, he, hbc]
              rw [hne] at hsplit; simp at hsplit
            | complete t => exact False.elim (hno_comp t he)
            | _ => rw [he] at hb; simp [Event.bump?] at hb
          · exfalso
            have hne : barrierEventsOf [st] (metaCta r) c = [st.emit.event] := by
              simp [barrierEventsOf, hact, hw]
            rw [hne] at hsplit; simp at hsplit
    · refine ⟨fun b hb hbc => False.elim ((hstream hact).1 b hb hbc),
        fun cmp num m _ hw _ => False.elim ((hstream hact).2 cmp num m hw)⟩
  ·
    have ha : a = pushCta r := agentRole_eq_false hrole
    subst ha
    have hplan : srcExplicitPlanOf mode p (pushCta r) = srcPushExplicitPlan mode p r := by
      simp [srcExplicitPlanOf, hrole]
    rw [hplan] at hget
    have hbar' : traceBarrierEvents tr (pushCta r) c =
        barrierEventsOf ((srcPushExplicitPlan mode p r).take n) (pushCta r) c := by
      simpa [hplan] using hbar c hc
    have hsplit := plan_split_at (a := pushCta r) (c := c) hget
    have hmem_st : st ∈ srcPushExplicitPlan mode p r := List.mem_of_getElem? hget
    have hact := (srcPushExplicitPlan_emit_ok mode p r hmem_st).1
    have hno_comp := (srcPushExplicitPlan_emit_ok mode p r hmem_st).2.2
    rw [hact]
    by_cases hgr : c = gridBar r
    · subst hgr
      rw [srcPush_barrierEvents_gridBar, if_pos rfl] at hsplit
      obtain ⟨members, hros, hnodup, hmem, hlen⟩ := fwdNoIntraBarRoster_gridBar_ok r Bool.false
      simp only [Bool.false_eq_true, ↓reduceIte] at hmem
      have hstep_ok := alternating_roster_step (tr := tr) (a := pushCta r) (c := gridBar r)
        (bm := .atomic .gpu .release) (wm := .atomic .gpu .acquire) hcomp' hros hnodup hmem hlen
      have h1 : ∀ b, st.emit.event.bump? = some b → b.counter = gridBar r →
          barrierEventsOf [st] (pushCta r) (gridBar r) = [st.emit.event] := by
        intro b hb hbc
        cases he : st.emit.event with
        | bump b' => rw [he] at hb; cases hb; simp [barrierEventsOf, hact, he, hbc]
        | complete t => exact False.elim (hno_comp t he)
        | _ => rw [he] at hb; simp [Event.bump?] at hb
      have h2 : ∀ cmp num m, st.emit.event = .wait (gridBar r) cmp num m →
          barrierEventsOf [st] (pushCta r) (gridBar r) = [st.emit.event] := by
        intro cmp num m hw; simp [barrierEventsOf, hact, hw]
      refine ⟨fun b hb hbc => ?_, fun cmp num m mem' hw hros' => ?_⟩
      · rw [h1 b hb hbc, ← hbar'] at hsplit
        have hdisj := split_eq_six hsplit
        obtain ⟨m', mem', hros', hnd', hmem', hbeq, harr⟩ := (hstep_ok st.emit.event (by
          rcases hdisj with h | ⟨_, hx⟩ | h | ⟨_, hx⟩ | h | ⟨_, hx⟩
          · exact Or.inl h
          · rw [hx] at hb; cases hb
          · exact Or.inr (Or.inr (Or.inl h))
          · rw [hx] at hb; cases hb
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))
          · rw [hx] at hb; cases hb)).1 b hb hbc
        exact ⟨mem', m', hros', hnd', hinit0, hmem', hbeq, harr⟩
      · rw [h2 cmp num m hw, ← hbar'] at hsplit
        have hdisj := split_eq_six hsplit
        exact (hstep_ok st.emit.event (by
          rcases hdisj with ⟨_, hx⟩ | h | ⟨_, hx⟩ | h | ⟨_, hx⟩ | h
          · rw [hx] at hw; cases hw
          · exact Or.inr (Or.inl h)
          · rw [hx] at hw; cases hw
          · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
          · rw [hx] at hw; cases hw
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h)))))).2 cmp num m mem' hw hros'
    · rw [srcPush_barrierEvents_other mode p r c hc hgr] at hsplit
      refine ⟨fun b hb hbc => ?_, fun cmp num m _ hw _ => ?_⟩
      · exfalso
        cases he : st.emit.event with
        | bump b' =>
          rw [he] at hb; cases hb
          have hne : barrierEventsOf [st] (pushCta r) c = [st.emit.event] := by
            simp [barrierEventsOf, hact, he, hbc]
          rw [hne] at hsplit; simp at hsplit
        | complete t => exact False.elim (hno_comp t he)
        | _ => rw [he] at hb; simp [Event.bump?] at hb
      · exfalso
        have hne : barrierEventsOf [st] (pushCta r) c = [st.emit.event] := by
          simp [barrierEventsOf, hact, hw]
        rw [hne] at hsplit; simp at hsplit

/-- Invariant carried along every reachable execution of `sourceSliceLaunch` for `SoundLaunch`
(`nestedPath`, `uniqueThreadPath`, and M2 `RosterDiscipline`). -/
private structure SrcSoundInv (mode : SourceLaunchMode) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (cfg : Config Nat) : Prop where
  pc_ok : ∀ a,
    (agentRole a = none → cfg.pc a = none) ∧
    (∀ isMeta r, agentRole a = some (isMeta, r) →
      (∀ n, cfg.pc a = some (.ready n) →
        ∀ c, c.IsBarrier →
          traceBarrierEvents cfg.trace a c = barrierEventsOf ((srcExplicitPlanOf mode p a).take n) a c) ∧
      (∀ h t k, cfg.pc a = some (.waiting h t k) →
        t = [] ∧ ∃ n st, (srcExplicitPlanOf mode p a)[n]? = some st ∧
          h = st.emit ∧ (∀ vs, k vs = n + 1) ∧
          ∀ c, c.IsBarrier →
            traceBarrierEvents cfg.trace a c = barrierEventsOf ((srcExplicitPlanOf mode p a).take n) a c))
  pending_nonbar : ∀ o ∈ cfg.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier
  trace_comp_nonbar : ∀ o t, (o, Event.complete t) ∈ cfg.trace → ∀ b, t.completion = some b → ¬ b.counter.IsBarrier
  hist_own : ∀ o ∈ cfg.history,
    ∀ a, o.program? = some a →
      ∃ isMeta r, agentRole a = some (isMeta, r) ∧
        (o.owner = a ∨ (isMeta = Bool.true ∧ o.owner = metaWarp r))
  roster : RosterDiscipline (sourceSliceLaunch mode reach p w) cfg.trace

private theorem srcSoundInv_run (mode : SourceLaunchMode) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {init : DistState} {sched : Schedule} {f : Config Nat}
    (hrun : Run (sourceSliceLaunch mode reach p w) ((sourceSliceLaunch mode reach p w).initial init) sched f) :
    SrcSoundInv mode reach p w f := by
  let L := sourceSliceLaunch mode reach p w
  suffices h : ∀ {s t : Config Nat} {cs}, Run L s cs t →
      SrcSoundInv mode reach p w s → SrcSoundInv mode reach p w t by
    apply h hrun
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro a
      refine ⟨fun hnone => by simp [sourceSliceLaunch, Launch.initial, hnone], ?_⟩
      intro isMeta r hrole
      refine ⟨fun n hpc c _ => ?_, fun h t k hpc => ?_⟩
      · simp only [sourceSliceLaunch, Launch.initial, hrole, Option.isSome_some, ↓reduceIte,
          Option.map_some, Option.some.injEq, Cursor.ready.injEq] at hpc
        subst hpc; simp [Launch.initial, Machine.trace, traceBarrierEvents, barrierEventsOf]
      · simp [sourceSliceLaunch, Launch.initial, hrole] at hpc
    · intro o ho; simp [Launch.initial] at ho
    · intro o t hm; simp [Launch.initial, Machine.trace] at hm
    · intro o ho; simp [Launch.initial] at ho
    · intro pre x post heq; simp [Launch.initial, Machine.trace] at heq
  intro s t cs hr hinv
  induction hr with
  | nil => exact hinv
  | @cons s _ _ _ _ hst hrest ih =>
    apply ih
    cases hst with
    | segment atPC code owner access success =>
      rename_i a pc seg mem
      have htr :
          ({ s with
              mem := mem
              history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
              pc := Function.update s.pc a (((L.program a).next pc s.mem).cursor) } : Config Nat).trace =
          s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨?_, hinv.pending_nonbar, by rw [htr]; exact hinv.trace_comp_nonbar, ?_, ?_⟩
      · intro b
        by_cases hba : b = a
        · rcases hba with rfl
          refine ⟨fun hnone => ?_, fun isMeta r hrole => ?_⟩
          · have := (hinv.pc_ok b).1 hnone; rw [this] at atPC; cases atPC
          · have hbar0 := ((hinv.pc_ok b).2 isMeta r hrole).1 pc atPC
            rw [htr]
            cases isMeta; swap
            ·
              simp only [L, sourceSliceLaunch, hrole, Function.update_self]
              by_cases hnp : (s.mem.view (metaCta r)).numPids 0 = 2
              · simp only [hnp, ↓reduceIte]
                rw [srcMetaPlan_eq_explicit mode p r _ hnp]
                cases hget : (srcMetaExplicitPlan mode p r)[pc]? with
                | none => exact ⟨(fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
                | some st =>
                  refine ⟨(fun _ h => by cases h), fun h' t' k' hw => ?_⟩
                  simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hw
                  obtain ⟨rfl, rfl, rfl⟩ := hw
                  refine ⟨rfl, pc, st, ?_, rfl, fun _ => rfl, hbar0⟩
                  simpa [srcExplicitPlanOf, hrole] using hget
              · simp only [hnp, ↓reduceIte]
                exact ⟨(fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
            ·
              simp only [L, sourceSliceLaunch, hrole, Function.update_self]
              rw [srcPushPlan_eq_explicit mode p r _]
              cases hget : (srcPushExplicitPlan mode p r)[pc]? with
              | none => exact ⟨(fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
              | some st =>
                refine ⟨(fun _ h => by cases h), fun h' t' k' hw => ?_⟩
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hw
                obtain ⟨rfl, rfl, rfl⟩ := hw
                refine ⟨rfl, pc, st, ?_, rfl, fun _ => rfl, hbar0⟩
                simpa [srcExplicitPlanOf, hrole] using hget
        · refine ⟨fun hnone => by dsimp only; rw [Function.update_of_ne hba]; exact (hinv.pc_ok b).1 hnone, ?_⟩
          intro isMeta r hrole
          dsimp only
          rw [htr, Function.update_of_ne hba]
          exact (hinv.pc_ok b).2 isMeta r hrole
      · intro o ho b hb
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hinv.hist_own o ho b hb
        · simp only [Occurrence.program?, Option.some.injEq] at hb; rcases hb with rfl
          cases hrole : agentRole a with
          | none => have := (hinv.pc_ok a).1 hrole; rw [this] at atPC; cases atPC
          | some rp => rcases rp with ⟨isMeta, r⟩; exact ⟨isMeta, r, rfl, Or.inl rfl⟩
      · rw [htr]; exact hinv.roster
    | fire atPC owned events =>
      rename_i a h t k final values
      cases hrole : agentRole a with
      | none => have := (hinv.pc_ok a).1 hrole; rw [this] at atPC; cases atPC
      | some rp =>
        obtain ⟨isMeta, r⟩ := rp
        obtain ⟨ht_nil, n, st, hget, rfl, hk_eq, hbar0⟩ := ((hinv.pc_ok a).2 isMeta r hrole).2 h t k atPC
        subst ht_nil
        cases events with
        | cons hacc hfree hpf hfire hnil =>
          cases hnil
          rename_i mem' pending' v'
          let mfin : Machine := { mem := mem', history := s.history ++ [.issued a st.emit], pending := pending' }
          have htr_final : mfin.trace = s.trace ++ [(st.emit.actor, st.emit.event)] := by
            simp [mfin, Machine.trace, List.filterMap_append, Occurrence.event?]
          have hno_comp_st : ∀ tr', st.emit.event ≠ .complete tr' := by
            cases isMeta; swap
            ·
              have hpl : srcExplicitPlanOf mode p a = srcMetaExplicitPlan mode p r := by
                simp [srcExplicitPlanOf, hrole]
              rw [hpl] at hget
              exact (srcMetaExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).2.2
            ·
              have hpl : srcExplicitPlanOf mode p a = srcPushExplicitPlan mode p r := by
                simp [srcExplicitPlanOf, hrole]
              rw [hpl] at hget
              exact (srcPushExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).2.2
          have hpend_cases : ∀ o ∈ pending', o ∈ s.pending ∨
              ∃ tr', st.emit.event = .initiate tr' ∧ o.transfer = tr' := by
            generalize hem : st.emit = em at hfire
            cases hfire with
            | initiate =>
              intro o ho
              simp only [List.mem_cons] at ho
              rcases ho with rfl | ho
              · exact Or.inr ⟨_, rfl, rfl⟩
              · exact Or.inl ho
            | _ => intro o ho; exact Or.inl ho
          have hpend_ok : ∀ o ∈ mfin.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier := by
            intro o ho b hb
            rcases hpend_cases o ho with hs | ⟨tr', htr_ev, htr_eq⟩
            · exact hinv.pending_nonbar o hs b hb
            · rw [htr_eq] at hb
              cases isMeta; swap
              ·
                have hpl : srcExplicitPlanOf mode p a = srcMetaExplicitPlan mode p r := by
                  simp [srcExplicitPlanOf, hrole]
                rw [hpl] at hget
                exact (srcMetaExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).2.1 tr' b htr_ev hb
              ·
                have hpl : srcExplicitPlanOf mode p a = srcPushExplicitPlan mode p r := by
                  simp [srcExplicitPlanOf, hrole]
                rw [hpl] at hget
                exact (srcPushExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).2.1 tr' b htr_ev hb
          refine ⟨?_, hpend_ok, ?_, ?_, ?_⟩
          · intro b
            by_cases hba : b = a
            · rcases hba with rfl
              refine ⟨(fun hnone => by rw [hnone] at hrole; cases hrole), fun isMeta' r' hrole' => ?_⟩
              rw [hrole] at hrole'; cases hrole'
              refine ⟨fun m hm c hc => ?_, fun _ _ _ hw => by simp [Function.update] at hw⟩
              simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hm
              have hm' : m = n + 1 := hm.symm.trans (hk_eq _)
              subst hm'
              change traceBarrierEvents mfin.trace b c = _
              rw [htr_final, traceBarrierEvents_append, hbar0 c hc, barrierEventsOf_take_succ _ b c n st hget]
              rfl
            · refine ⟨fun hnone => by dsimp only; rw [Function.update_of_ne hba]; exact (hinv.pc_ok b).1 hnone, ?_⟩
              intro isMeta' r' hrole'
              have hne_act : st.emit.actor ≠ b := by
                intro heq
                cases isMeta; swap
                ·
                  have ha := agentRole_eq_true hrole
                  have hpl : srcExplicitPlanOf mode p a = srcMetaExplicitPlan mode p r := by
                    simp [srcExplicitPlanOf, hrole]
                  rw [hpl] at hget
                  rcases (srcMetaExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).1 with h1 | h1
                  · exact hba (heq.symm.trans (h1.trans ha.symm))
                  · rw [h1] at heq; subst heq; simp [metaWarp, agentRole] at hrole'
                ·
                  have ha := agentRole_eq_false hrole
                  have hpl : srcExplicitPlanOf mode p a = srcPushExplicitPlan mode p r := by
                    simp [srcExplicitPlanOf, hrole]
                  rw [hpl] at hget
                  have h1 := (srcPushExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).1
                  exact hba (heq.symm.trans (h1.trans ha.symm))
              have htr_b : ∀ c, traceBarrierEvents mfin.trace b c = traceBarrierEvents s.trace b c := by
                intro c; rw [htr_final, traceBarrierEvents_append]; simp [traceBarrierEvents, hne_act]
              dsimp only; rw [Function.update_of_ne hba]
              refine ⟨fun m hm c hc => ?_, fun h' t' k' hw => ?_⟩
              · change traceBarrierEvents mfin.trace b c = _
                rw [htr_b c]; exact ((hinv.pc_ok b).2 isMeta' r' hrole').1 m hm c hc
              · obtain ⟨ht', m', st', hg', hh', hk', hb'⟩ := ((hinv.pc_ok b).2 isMeta' r' hrole').2 h' t' k' hw
                refine ⟨ht', m', st', hg', hh', hk', fun c hc => ?_⟩
                change traceBarrierEvents mfin.trace b c = _
                rw [htr_b c]; exact hb' c hc
          · intro o tr' hm b hb
            change (o, Event.complete tr') ∈ mfin.trace at hm
            rw [htr_final] at hm
            simp only [List.mem_append, List.mem_singleton] at hm
            rcases hm with hm | heq
            · exact hinv.trace_comp_nonbar o tr' hm b hb
            · exact False.elim (hno_comp_st tr' (Prod.mk.inj heq).2.symm)
          · intro o ho b hb
            change o ∈ s.history ++ [.issued a st.emit] at ho
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact hinv.hist_own o ho b hb
            · simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb
              cases isMeta; swap
              ·
                have ha := agentRole_eq_true hrole
                have hpl : srcExplicitPlanOf mode p a = srcMetaExplicitPlan mode p r := by
                  simp [srcExplicitPlanOf, hrole]
                rw [hpl] at hget
                refine ⟨Bool.true, r, hrole, ?_⟩
                rcases (srcMetaExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).1 with h1 | h1
                · exact Or.inl (h1.trans ha.symm)
                · exact Or.inr ⟨rfl, h1⟩
              ·
                have ha := agentRole_eq_false hrole
                have hpl : srcExplicitPlanOf mode p a = srcPushExplicitPlan mode p r := by
                  simp [srcExplicitPlanOf, hrole]
                rw [hpl] at hget
                have h1 := (srcPushExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).1
                exact ⟨Bool.false, r, hrole, Or.inl (h1.trans ha.symm)⟩
          · change RosterDiscipline L mfin.trace
            rw [htr_final]
            exact rosterDiscipline_append_one' hinv.roster
              (srcPlan_roster_step hrole hget hinv.trace_comp_nonbar hbar0)
    | deliver outstanding bound counter ordered disjointSignal access free =>
      rename_i pre post o b old
      have htr : ∀ m,
          ({ s with
              mem := m
              pending := pre ++ post
              history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
          s.trace ++ [(o.owner, .complete o.transfer)] := fun _ => by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hbar_same : ∀ a c, traceBarrierEvents (s.trace ++ [(o.owner, .complete o.transfer)]) a c =
          traceBarrierEvents s.trace a c := by
        intro a c; rw [traceBarrierEvents_append]; simp [traceBarrierEvents]
      have hnonbar : ¬ b.counter.IsBarrier :=
        hinv.pending_nonbar o (by rw [outstanding]; simp) b bound
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · intro a
        refine ⟨(hinv.pc_ok a).1, fun isMeta r hrole => ?_⟩
        refine ⟨fun n hn c hc => ?_, fun h t k hw => ?_⟩
        · rw [htr, hbar_same]; exact ((hinv.pc_ok a).2 isMeta r hrole).1 n hn c hc
        · obtain ⟨ht', m', st', hg', hh', hk', hb'⟩ := ((hinv.pc_ok a).2 isMeta r hrole).2 h t k hw
          refine ⟨ht', m', st', hg', hh', hk', fun c hc => ?_⟩
          rw [htr, hbar_same]; exact hb' c hc
      · intro o' ho' b' hb'
        exact hinv.pending_nonbar o'
          (by rw [outstanding]; simp [List.mem_append] at ho' ⊢; rcases ho' with h | h <;> simp [h]) b' hb'
      · intro o' tr' hm b' hb'
        rw [htr] at hm
        simp only [List.mem_append, List.mem_singleton] at hm
        rcases hm with hm | heq
        · exact hinv.trace_comp_nonbar o' tr' hm b' hb'
        · cases heq; rw [bound] at hb'; cases hb'; exact hnonbar
      · intro o' ho' a ha
        simp only [List.mem_append, List.mem_singleton] at ho'
        rcases ho' with ho' | rfl
        · exact hinv.hist_own o' ho' a ha
        · simp [Occurrence.program?] at ha
      · rw [htr]
        refine rosterDiscipline_append_one' hinv.roster fun c hc => ?_
        refine ⟨fun b' hb' hbc => ?_, fun _ _ _ _ hw _ => by cases hw⟩
        simp only [Event.bump?] at hb'
        rw [bound] at hb'; cases hb'
        exact False.elim (hnonbar (hbc ▸ hc))

/-- **Unconditional 7-field `SoundLaunch`** for `sourceSliceLaunch` across all 5 modes
(`.verbatim`, `.splitMeta`, `.noC2Quiet`, `.dropC4`, `.wrongFwdSig`), arbitrary `reach`, `p`, `w`:
covers warp-level `metaWarp r` inside `metaCta r` (`groups` & `nestedPath`) and M2
`RosterDiscipline` on `peBar` and `gridBar 0..3` (zero `intraBar`). -/
theorem sourceSliceLaunch_sound (mode : SourceLaunchMode) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (sourceSliceLaunch mode reach p w) where
  localNext := by
    intro a pc σ τ _ hl
    dsimp only [sourceSliceLaunch]
    cases hrole : agentRole a with
    | none => rfl
    | some rp =>
      obtain ⟨isMeta, r⟩ := rp
      cases isMeta; swap
      ·
        have hseg_ag : (((srcMetaPlan mode p r srcDefaultBlockState)[pc]?.map (·.seg)).getD (srcNoopSeg (metaCta r))).agent =
            metaCta r := by
          rw [srcMetaPlan_eq_explicit mode p r srcDefaultBlockState rfl]
          cases hget : (srcMetaExplicitPlan mode p r)[pc]? with
          | none => rfl
          | some st => exact (srcMetaExplicitPlan_seg_agent mode p r (List.mem_of_getElem? hget)).1
        have hl' : DistState.SameLocal (metaCta r) σ τ := by
          simpa [sourceSliceLaunch, hrole, hseg_ag] using hl
        have hnp_eq : (σ.view (metaCta r)).numPids = (τ.view (metaCta r)).numPids := by
          unfold DistState.SameLocal at hl'; simpa using congrArg BlockState.numPids hl'
        by_cases hnp : (σ.view (metaCta r)).numPids 0 = 2
        · have hnp' : (τ.view (metaCta r)).numPids 0 = 2 := by rw [← hnp_eq]; exact hnp
          simp only [hnp, hnp', ↓reduceIte,
            srcMetaPlan_eq_explicit mode p r _ hnp, srcMetaPlan_eq_explicit mode p r _ hnp']
        · have hnp' : (τ.view (metaCta r)).numPids 0 ≠ 2 := by rw [← hnp_eq]; exact hnp
          simp [hnp, hnp']
      ·
        simp only [srcPushPlan_eq_explicit mode p r]
  footprints := by
    intro a pc
    dsimp only [sourceSliceLaunch]
    cases hrole : agentRole a with
    | none => exact srcNoopSeg_footprintSound a
    | some rp =>
      obtain ⟨isMeta, r⟩ := rp
      cases isMeta; swap
      · dsimp only
        rw [srcMetaPlan_eq_explicit mode p r srcDefaultBlockState rfl]
        cases hget : (srcMetaExplicitPlan mode p r)[pc]? with
        | none => exact srcNoopSeg_footprintSound (metaCta r)
        | some st => exact (srcMetaExplicitPlan_seg_agent mode p r (List.mem_of_getElem? hget)).2
      · dsimp only
        rw [srcPushPlan_eq_explicit mode p r srcDefaultBlockState]
        cases hget : (srcPushExplicitPlan mode p r)[pc]? with
        | none => exact srcNoopSeg_footprintSound (pushCta r)
        | some st => exact (srcPushExplicitPlan_seg_agent mode p r (List.mem_of_getElem? hget)).2
  pidLength := by
    intro a c hst ha
    dsimp only [sourceSliceLaunch] at hst ⊢
    cases hrole : agentRole a with
    | none => simp [hrole] at hst
    | some rp =>
      obtain ⟨isMeta, r⟩ := rp
      cases isMeta; swap
      ·
        have h := agentRole_eq_true hrole; subst h; simp [metaCta, Agent.cta?] at ha; subst ha; rfl
      ·
        have h := agentRole_eq_false hrole; subst h; simp [pushCta, Agent.cta?] at ha; subst ha; rfl
  groups := by
    intro a pc σ h t k hnext
    dsimp only [sourceSliceLaunch] at hnext
    cases hrole : agentRole a with
    | none => simp [hrole] at hnext
    | some rp =>
      obtain ⟨isMeta, r⟩ := rp
      cases isMeta; swap
      ·
        have ha := agentRole_eq_true hrole
        simp only [hrole] at hnext
        by_cases hnp : (σ.view (metaCta r)).numPids 0 = 2
        · simp only [hnp, ↓reduceIte] at hnext
          rw [srcMetaPlan_eq_explicit mode p r _ hnp] at hnext
          cases hget : (srcMetaExplicitPlan mode p r)[pc]? with
          | none => simp [hget] at hnext
          | some st =>
            simp only [hget, Next.emitGroup.injEq] at hnext
            obtain ⟨rfl, rfl, _⟩ := hnext
            have hact := (srcMetaExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).1
            refine ⟨Or.inl rfl, fun x hx => ?_⟩
            simp only [List.mem_singleton] at hx; subst hx
            rw [ha]
            rcases hact with h1 | h1
            · rw [h1]; exact agent_within_refl' _
            · rw [h1]; exact metaWarp_within_metaCta r
        · simp [hnp] at hnext
      ·
        have ha := agentRole_eq_false hrole
        simp only [hrole] at hnext
        rw [srcPushPlan_eq_explicit mode p r _] at hnext
        cases hget : (srcPushExplicitPlan mode p r)[pc]? with
        | none => simp [hget] at hnext
        | some st =>
          simp only [hget, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          have hact := (srcPushExplicitPlan_emit_ok mode p r (List.mem_of_getElem? hget)).1
          refine ⟨Or.inl rfl, fun x hx => ?_⟩
          simp only [List.mem_singleton] at hx; subst hx
          rw [ha, hact]; exact agent_within_refl' _
  nestedPath := by
    intro init sched f hrun x hx y hy a hpx hpy
    have hinv := srcSoundInv_run mode reach p w hrun
    obtain ⟨isMeta, r, hrole, hx_own⟩ := hinv.hist_own x hx a hpx
    obtain ⟨isMeta', r', hrole', hy_own⟩ := hinv.hist_own y hy a hpy
    rw [hrole] at hrole'; cases hrole'
    rcases hx_own with hx1 | ⟨rfl, hx1⟩
    · rcases hy_own with hy1 | ⟨rfl, hy1⟩
      · rw [hx1, hy1]; exact Or.inl (agent_within_refl' a)
      · rw [hx1, hy1, agentRole_eq_true hrole]; exact Or.inr (metaWarp_within_metaCta r)
    · rcases hy_own with hy1 | ⟨_, hy1⟩
      · rw [hx1, hy1, agentRole_eq_true hrole]; exact Or.inl (metaWarp_within_metaCta r)
      · rw [hx1, hy1]; exact Or.inl (agent_within_refl' (metaWarp r))
  uniqueThreadPath := by
    intro init sched f hrun x hx y hy c g t hxo _ a _ hpx _
    have hinv := srcSoundInv_run mode reach p w hrun
    obtain ⟨isMeta, r, hrole, hx_own⟩ := hinv.hist_own x hx a hpx
    rcases hx_own with h1 | ⟨_, h1⟩
    · rw [hxo] at h1; subst h1; simp [agentRole] at hrole
    · rw [hxo] at h1; cases h1
  rosters := fun _ _ _ hrun => (srcSoundInv_run mode reach p w hrun).roster

#axiomsClean srcMetaPlan_eq_explicit
#axiomsClean srcPushPlan_eq_explicit
#axiomsClean sourceSliceLaunch_hop1Put_matches_cursor_noIntraNeg
#axiomsClean sourceSliceLaunch_c11FwdPut_matches_cursor_noIntraNeg
#axiomsClean sourceSliceLaunch_sound

#print_trust_assumptions srcMetaPlan_eq_explicit
#print_trust_assumptions srcPushPlan_eq_explicit
#print_trust_assumptions sourceSliceLaunch_sound

end VeriTile.Bench.MoeAllToAllInterNode.SourceSliceLaunch
