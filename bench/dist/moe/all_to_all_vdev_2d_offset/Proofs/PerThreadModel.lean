import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Collapsed
import VeriTile.Dist.Frontend.RegionHandoff

/-! # D2 (#1507): per-thread SIMT-region model (Milestone 1)

Replaces the "threads collapsed" modeling assumption of `Collapsed.lean` (option (a′)) for the
SIMT exchange and both K11 calls with a genuine per-thread model (option (b), one agent per
thread `t < T` with `2 ≤ T`); the scan (`cta0Last := Collapsed.scanSeg`) stays collapsed as one
CTA-agent segment.

- **Thread agents.** On each rank `r : Fin 2`, the `T` thread agents of CTA 0 are
  `thr r t := .thread ⟨r.val, [0]⟩ 0 t` for `t < T`. Since `ctaOf (thr r t) = none`, they live in
  `Meta.lanes` while the four CTAs (`cta r 0`, `cta r 1`) retain the unchanged fixed part from
  `LaunchModel.lean`.
- **A14 handoff words.** `RegionHandoff.perCta` provides the private shared-memory words
  `entW r := perCta.entry ⟨r.val, [0]⟩` and `extW r := perCta.exit ⟨r.val, [0]⟩`, already
  zero-initialized by `D2Pre` and included in `MetaCell`.
- **CTA 0 (`perThreadCta0`).** Three A14 entry/exit handoff rounds (K11 #1, Exchange, K11 #2),
  with zero CTA-barrier events, followed by `cta0Last r := Collapsed.scanSeg P r` and the unchanged
  fixed part.
- **Threads (`threadPlan`).** Each thread `thr r t` (`t < T`) runs concurrently (no serial K11
  order assumed between threads):
  1. **Region 1 (K11 #1):** `threadEntry 1`; if `t < 2`, CAS publish `flag t r` (`0 → 1`, sys
     release) and CAS consume `flag r t` (`1 → 0`, sys acquire); closing `T`-thread `__syncthreads`
     round 1 on `ctaBar r`; `threadExit`.
  2. **Region 2 (Exchange, D2:179–197):** `threadEntry 2`; per-thread strided copy segment
     `exchThreadSeg T P r t` handling `idx < P.nsplits` with `idx % T = t`; `threadExit`.
  3. **Region 3 (K11 #2):** `threadEntry 3`; if `t < 2`, CAS publish and consume; closing
     `T`-thread `__syncthreads` round 2 on `ctaBar r`; `threadExit`; `last := idleSeg`.

**Proved here.**
- `copySegThread_footprintSound`: thread-agent copying segment is footprint-sound.
- `exchThread_disjoint`, `exchThread_disjoint_ranks`, `exchThread_cover`: per-thread exchange
  write sets partition `exW P r` cleanly across `t < T` and are pairwise disjoint across `(r, t)`.
- `perThread_sound`, `perThread_structural`: `Meta.Sound` and `Meta.Structural` for every `T ≥ 2`
  and `P : Params`.
- `perThread_writesIn`: every component write lands in `MetaCell`. -/

/-! ## Source quotations

The lines this per-thread model transcribes, byte-checked by `check_sources.py` together with its
component definitions (`pubE_thr` through `perThreadComp`, sections 2–3). K11 is the pinned helper
`common_ops.py:145–168` at the commit of D2 (`bench/dist/tutorials/T05/common_ops_k11.py`);
`local_rank = rank` at both of D2's calls, so `local_rank_offset = 0` and thread `t < 2` publishes
into `flags[rank]` of rank `t` and consumes `flags[t]` of rank `rank`.

k11 common_ops.py:158-168
```python
    with dl.simt_exec_region() as (thread_idx, block_size):
        local_rank_offset = rank - local_rank
        if thread_idx < local_world_size:  # thread_idx => local_rank
            remote_ptr = dl.symm_at(symm_flag_ptr + local_rank, thread_idx + local_rank_offset)
            while atomic_cas(remote_ptr, 0, 1, "sys", "release") != 0:
                pass

        if thread_idx < local_world_size:  # thread_idx => local_rank
            while (atomic_cas(symm_flag_ptr + thread_idx, 1, 0, "sys", "acquire") != 1):
                pass
        __syncthreads()
```
pinned D2:179-199
```python
    with dl.simt_exec_region() as (thread_idx, threads_per_block):
        for idx in range(thread_idx, nsplits, threads_per_block):
            if rank_in_row:
                peer_off = idx // num_expert_per_rank
                peer = (rank + peer_off) % world_size
                e = idx % num_expert_per_rank
                dst_offset = e * world_size + rank
                ld_idx = peer * num_expert_per_rank + e
            else:
                peer = idx % world_size
                e = idx // world_size
                dst_offset = rank * num_expert_per_rank + e
                ld_idx = idx
            split_val = ld(in_splits + ld_idx)
            offset_val = ld(in_offset + ld_idx)
            remote_out_splits = dl.symm_at(out_splits, peer)
            remote_source_offset = dl.symm_at(source_offset, peer)
            st(remote_out_splits + dst_offset, split_val)
            st(remote_source_offset + dst_offset, offset_val)

    barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, symm_signal_ptr)
```
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
attribute [local instance] Classical.propDecidable

/-! ## 1. Thread-agent copying segment -/

/-- The memory of agent `a` after copying, for every visible cell `p ∈ W`, the cell `src p`. -/
noncomputable def copyMemAgent (a : Agent) (W : Set Addr) (src : Addr → Addr) (σ : DistState) :
    RegionName → Nat → MemCell :=
  fun n i => if ViewName.address a n i ∈ W then σ.cell (src (ViewName.address a n i))
    else (σ.view a).mem n i

/-- Thread `(c, 0, t)` sets every cell `p ∈ W` to the old content of `src p` (plain loads and
stores without events). Reads `src '' W`, writes `W`. -/
noncomputable def copySegThread (c : Cta) (t : Nat) (W : Set Addr) (src : Addr → Addr) : Segment where
  agent := .thread c 0 t
  run σ := some (σ.setView (.thread c 0 t)
    { σ.view (.thread c 0 t) with mem := copyMemAgent (.thread c 0 t) W src σ })
  reads _ := src '' W
  writes _ := W

private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

theorem cell_setView_thread (σ : DistState) (c : Cta) (t : Nat) (b : BlockState) (p : Addr) :
    (σ.setView (.thread c 0 t) b).cell p =
      if h : ViewName.Visible (.thread c 0 t) p then b.mem (ViewName.name (.thread c 0 t) p h) p.offset
      else σ.cell p := by
  change (σ.setSubView (.thread c 0 t) b).cell p = _
  split
  · rename_i h; exact DistState.cell_setSubView_of_visible σ rfl b p h
  · rename_i h; exact DistState.cell_setSubView_of_not_visible σ _ b p h

theorem copySegThread_cell (c : Cta) (t : Nat) (W : Set Addr) (src : Addr → Addr) (σ : DistState)
    (p : Addr) (hW : ∀ q ∈ W, ViewName.Visible (.thread c 0 t) q) :
    (σ.setView (.thread c 0 t)
      { σ.view (.thread c 0 t) with mem := copyMemAgent (.thread c 0 t) W src σ }).cell p =
      if p ∈ W then σ.cell (src p) else σ.cell p := by
  rw [cell_setView_thread]
  split
  · rename_i hv
    simp only [copyMemAgent, ViewName.address_name]
    split
    · rfl
    · exact DistState.subView_mem_visible σ rfl p hv
  · rename_i hv
    rw [if_neg (fun hp => hv (hW p hp))]

private theorem sameLocal_setView_thread_self (σ : DistState) (c : Cta) (t : Nat)
    (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (.thread c 0 t) σ
      (σ.setView (.thread c 0 t) { σ.view (.thread c 0 t) with mem := m }) := by
  let b : BlockState := { σ.view (.thread c 0 t) with mem := m }
  change { σ.subView (.thread c 0 t) with mem := ((σ.setSubView (.thread c 0 t) b).subView (.thread c 0 t)).mem } =
    (σ.setSubView (.thread c 0 t) b).subView (.thread c 0 t)
  rw [DistState.subView_setSubView σ (a := .thread c 0 t) (c := c) rfl b]
  have hpids : (σ.subView (.thread c 0 t)).pids = DistState.programIds c.pid :=
    DistState.subView_pids σ (a := .thread c 0 t) (c := c) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem sameLocal_setView_thread_other (σ : DistState) (c : Cta) (t : Nat) (b : BlockState)
    (a : Agent) (hne : a ≠ .thread c 0 t) :
    DistState.SameLocal a σ (σ.setView (.thread c 0 t) b) := by
  have hctx : (σ.setSubView (.thread c 0 t) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := .thread c 0 t) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c' =>
    change { σ.subView (.cta c') with mem := ((σ.setSubView (.thread c 0 t) b).subView (.cta c')).mem } =
      (σ.setSubView (.thread c 0 t) b).subView (.cta c')
    have hp1 := DistState.subView_pids σ (a := .cta c') (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.thread c 0 t) b) (a := .cta c') (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c' g =>
    change { σ.subView (.group c' g) with mem := ((σ.setSubView (.thread c 0 t) b).subView (.group c' g)).mem } =
      (σ.setSubView (.thread c 0 t) b).subView (.group c' g)
    have hp1 := DistState.subView_pids σ (a := .group c' g) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.thread c 0 t) b) (a := .group c' g) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c' g t' =>
    change { σ.subView (.thread c' g t') with mem := ((σ.setSubView (.thread c 0 t) b).subView (.thread c' g t')).mem } =
      (σ.setSubView (.thread c 0 t) b).subView (.thread c' g t')
    have hp1 := DistState.subView_pids σ (a := .thread c' g t') (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.thread c 0 t) b) (a := .thread c' g t') (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

private theorem sameLocal_setView_thread_pair (σ₁ σ₂ : DistState) (c : Cta) (t : Nat)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (.thread c 0 t) σ₁ σ₂) :
    DistState.SameLocal (.thread c 0 t)
      (σ₁.setView (.thread c 0 t) { σ₁.view (.thread c 0 t) with mem := m₁ })
      (σ₂.setView (.thread c 0 t) { σ₂.view (.thread c 0 t) with mem := m₂ }) := by
  have h1 := sameLocal_setView_thread_self σ₁ c t m₁
  have h2 := sameLocal_setView_thread_self σ₂ c t m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with
    mem := ((σ₂.setView (.thread c 0 t) { σ₂.view (.thread c 0 t) with mem := m₂ }).view (.thread c 0 t)).mem }) h1
  have hml := congrArg (fun b => { b with
    mem := ((σ₂.setView (.thread c 0 t) { σ₂.view (.thread c 0 t) with mem := m₂ }).view (.thread c 0 t)).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

theorem copySegThread_footprintSound (c : Cta) (t : Nat) (W : Set Addr) (src : Addr → Addr)
    (hW : ∀ q ∈ W, ViewName.Visible (.thread c 0 t) q) :
    (copySegThread c t W src).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    have hp' : p ∉ W := hp
    rw [copySegThread_cell c t W src σ p hW, if_neg hp']
  confined σ σ' h := by
    cases h
    exact ⟨⟨_, rfl⟩, fun a ha _ => sameLocal_setView_thread_other σ c t _ a
      (fun he => ha (he ▸ within_refl _))⟩
  reads_determine σ₁ σ₂ hagree hloc := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    refine ⟨_, rfl, fun p hp => ?_, sameLocal_setView_thread_pair σ₁ σ₂ c t _ _ hloc⟩
    have hp' : p ∈ W := hp
    rw [copySegThread_cell c t W src σ₁ p hW, copySegThread_cell c t W src σ₂ p hW,
      if_pos hp', if_pos hp']
    exact hagree _ ⟨p, hp, rfl⟩

/-! ## 2. Thread agents, A14 handoff words, rosters and per-thread exchange -/

/-- CTA 0 of rank `r`. -/
def cta0Cta (r : Fin 2) : Cta := ⟨r.val, [0]⟩

/-- Thread `t` of CTA 0 on rank `r`. -/
def thr (r : Fin 2) (t : Nat) : Agent := .thread (cta0Cta r) 0 t

/-- Decode an active thread agent of CTA 0 (ranks `< 2`, threads `< T`). -/
def thrOf (T : Nat) : Agent → Option (Fin 2 × Fin T)
  | .thread ⟨r, [0]⟩ 0 t => if h : r < 2 ∧ t < T then some (⟨r, h.1⟩, ⟨t, h.2⟩) else none
  | _ => none

@[simp] theorem ctaOf_thr (r : Fin 2) (t : Nat) : ctaOf (thr r t) = none := rfl
@[simp] theorem thr_cta? (r : Fin 2) (t : Nat) : (thr r t).cta? = some (cta0Cta r) := rfl
@[simp] theorem thr_rankOf (r : Fin 2) (t : Nat) : (thr r t).rankOf = r.val := rfl

@[simp] theorem thrOf_thr {T : Nat} (r : Fin 2) {t : Nat} (ht : t < T) :
    thrOf T (thr r t) = some (r, ⟨t, ht⟩) := by
  simp [thrOf, thr, cta0Cta, r.isLt, ht]

theorem thrOf_eq_some {T : Nat} {a : Agent} {r : Fin 2} {t : Fin T}
    (h : thrOf T a = some (r, t)) : a = thr r t.val := by
  unfold thrOf at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

@[simp] theorem thrOf_cta (T : Nat) (r pid : Fin 2) : thrOf T (cta r pid) = none := rfl

theorem thr_inj {r₁ r₂ : Fin 2} {t₁ t₂ : Nat} : thr r₁ t₁ = thr r₂ t₂ ↔ r₁ = r₂ ∧ t₁ = t₂ := by
  constructor
  · intro h
    simp only [thr, cta0Cta, Agent.thread.injEq, Cta.mk.injEq] at h
    exact ⟨Fin.ext h.1.1, h.2.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem thr_ne_cta (r r' pid : Fin 2) (t : Nat) : thr r t ≠ cta r' pid := by
  simp [thr, cta]

/-- A14 entry handoff word of CTA 0 on rank `r`. -/
def entW (r : Fin 2) : Addr := perCta.entry (cta0Cta r)

/-- A14 exit handoff word of CTA 0 on rank `r`. -/
def extW (r : Fin 2) : Addr := perCta.exit (cta0Cta r)

theorem entW_ne_extW (r r' : Fin 2) : entW r ≠ extW r' :=
  perCta_separated.distinct (cta0Cta r) (cta0Cta r')

theorem entW_inj {r r' : Fin 2} (h : entW r = entW r') : r = r' := by
  have := perCta_separated.entry_injective h
  simp only [cta0Cta, Cta.mk.injEq] at this
  exact Fin.ext this.1

theorem extW_inj {r r' : Fin 2} (h : extW r = extW r') : r = r' := by
  have := perCta_separated.exit_injective h
  simp only [cta0Cta, Cta.mk.injEq] at this
  exact Fin.ext this.1

theorem metaCell_entW (r : Fin 2) : MetaCell (entW r) :=
  .inr ⟨r, .inl rfl⟩

theorem metaCell_extW (r : Fin 2) : MetaCell (extW r) :=
  .inr ⟨r, .inl rfl⟩

theorem accessibleAt_entW_cta (r : Fin 2) : AccessibleAt isSymm (cta r 0) (entW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

theorem accessibleAt_extW_cta (r : Fin 2) : AccessibleAt isSymm (cta r 0) (extW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

theorem accessibleAt_entW_thr (r : Fin 2) (t : Nat) : AccessibleAt isSymm (thr r t) (entW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

theorem accessibleAt_extW_thr (r : Fin 2) (t : Nat) : AccessibleAt isSymm (thr r t) (extW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

/-- The `T`-thread roster of CTA 0's `__syncthreads()` barrier on rank `r`. -/
def ctaRoster (T : Nat) (r : Fin 2) : List Agent :=
  (List.finRange T).map (fun t => thr r t.val)

theorem ctaRoster_length (T : Nat) (r : Fin 2) : (ctaRoster T r).length = T := by
  simp [ctaRoster]

theorem ctaRoster_nodup (T : Nat) (r : Fin 2) : (ctaRoster T r).Nodup := by
  unfold ctaRoster
  exact (List.nodup_finRange T).map (fun a b h => Fin.ext (thr_inj.mp h).2)

theorem mem_ctaRoster {T : Nat} {r : Fin 2} {t : Nat} (ht : t < T) :
    thr r t ∈ ctaRoster T r := by
  unfold ctaRoster
  exact List.mem_map.mpr ⟨⟨t, ht⟩, List.mem_finRange _, rfl⟩

theorem mem_ctaRoster_iff {T : Nat} {r : Fin 2} {a : Agent} :
    a ∈ ctaRoster T r ↔ ∃ t : Fin T, a = thr r t.val := by
  simp only [ctaRoster, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨t, rfl⟩; exact ⟨t, rfl⟩
  · rintro ⟨t, rfl⟩; exact ⟨t, rfl⟩

/-- Thread `t` of rank `r` publishes into `flag t r` (K11, common_ops.py:162–163). -/
def pubE_thr (r t : Fin 2) : Emission :=
  emitE (thr r t.val) (.wait (.word (flag t r)) .eq 0 (.atomic .sys .relaxed))

def pubS_thr (r t : Fin 2) : Emission :=
  emitE (thr r t.val) (.bump ⟨.word (flag t r), .set, 1, .atomic .sys .release⟩)

/-- Thread `t` of rank `r` consumes `flag r t` (K11, common_ops.py:164–166). -/
def conE_thr (r t : Fin 2) : Emission :=
  emitE (thr r t.val) (.wait (.word (flag r t)) .eq 1 (.atomic .sys .acquire))

def conS_thr (r t : Fin 2) : Emission :=
  emitE (thr r t.val) (.bump ⟨.word (flag r t), .set, 0, .atomic .sys .relaxed⟩)

/-- Thread `t` of rank `r` arrives at CTA 0's `__syncthreads()` barrier. -/
def ctaBarBump (r : Fin 2) (t : Nat) : Emission :=
  emitE (thr r t) (.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩)

/-- Thread `t` of rank `r` waits on round `n` of CTA 0's `T`-thread `__syncthreads()` barrier. -/
def ctaBarWait (T : Nat) (r : Fin 2) (t : Nat) (n : Nat) : Emission :=
  emitE (thr r t) (.wait (ctaBar r) .ge (n * T) (.atomic .cta .acquire))

/-- The exchange stores of thread `t` on rank `r` (D2:180–197, strided by `T`):
for every `idx < P.nsplits` with `idx % T = t`, cells `dst_offset` of `out_splits` and
`source_offset` on rank `peer`. -/
def exWThread (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Set Addr :=
  {q | ∃ idx < P.nsplits, idx % T = t ∧
    (q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨
     q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx))}

/-- Thread `t`'s exchange segment on rank `r` (D2:179–197). -/
noncomputable def exchThreadSeg (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Segment :=
  copySegThread (cta0Cta r) t (exWThread T P r t) (exSrc P r)

theorem exWThread_subset_exW (T : Nat) (P : Params) (r : Fin 2) (t : Nat) :
    exWThread T P r t ⊆ exW P r := fun _ ⟨idx, hidx, _, hq⟩ => ⟨idx, hidx, hq⟩

/-- Every cell written by a per-thread exchange identifies its unique `(rank, thread)` writer. -/
theorem exchThread_unique_writer {T : Nat} {P : Params} {r₁ r₂ : Fin 2} {t₁ t₂ : Nat} {q : Addr}
    (h₁ : q ∈ exWThread T P r₁ t₁) (h₂ : q ∈ exWThread T P r₂ t₂) :
    r₁ = r₂ ∧ t₁ = t₂ := by
  obtain ⟨i₁, hi₁, hm₁, e₁ | e₁⟩ := h₁ <;> obtain ⟨i₂, hi₂, hm₂, e₂ | e₂⟩ := h₂ <;>
    rw [e₁] at e₂ <;> simp only [outSplitsCell, srcOffCell, Addr.mk.injEq, Space.global.injEq] at e₂
  · obtain ⟨ep, -, ed⟩ := e₂
    have hb₁ := P.route.ex_bounds r₁.isLt hi₁
    have hd : P.route.exDst r₁.val i₁ < P.nsplits := by
      rw [P.route.ex_dst]; exact (P.route.recvIdx_decode r₁.isLt hb₁.2).1
    have huniq := (P.route.exchange_writes_exactly_once hb₁.1 hd).1
    obtain ⟨w, -, hw⟩ := huniq
    have hw₁ := hw (r₁.val, i₁) ⟨r₁.isLt, hi₁, rfl, rfl⟩
    have hw₂ := hw (r₂.val, i₂) ⟨r₂.isLt, hi₂, ep.symm, ed.symm⟩
    have heq : (r₁.val, i₁) = (r₂.val, i₂) := hw₁.trans hw₂.symm
    have hr : r₁ = r₂ := Fin.ext (congrArg Prod.fst heq)
    have hi : i₁ = i₂ := congrArg Prod.snd heq
    exact ⟨hr, by rw [← hm₁, ← hm₂, hi]⟩
  · exact absurd e₂.2.1 (by decide)
  · exact absurd e₂.2.1 (by decide)
  · obtain ⟨ep, -, ed⟩ := e₂
    have hb₁ := P.route.ex_bounds r₁.isLt hi₁
    have hd : P.route.exDst r₁.val i₁ < P.nsplits := by
      rw [P.route.ex_dst]; exact (P.route.recvIdx_decode r₁.isLt hb₁.2).1
    have huniq := (P.route.exchange_writes_exactly_once hb₁.1 hd).1
    obtain ⟨w, -, hw⟩ := huniq
    have hw₁ := hw (r₁.val, i₁) ⟨r₁.isLt, hi₁, rfl, rfl⟩
    have hw₂ := hw (r₂.val, i₂) ⟨r₂.isLt, hi₂, ep.symm, ed.symm⟩
    have heq : (r₁.val, i₁) = (r₂.val, i₂) := hw₁.trans hw₂.symm
    have hr : r₁ = r₂ := Fin.ext (congrArg Prod.fst heq)
    have hi : i₁ = i₂ := congrArg Prod.snd heq
    exact ⟨hr, by rw [← hm₁, ← hm₂, hi]⟩

/-- Distinct threads of the same rank write disjoint exchange cells. -/
theorem exchThread_disjoint {T : Nat} {P : Params} {r : Fin 2} {t₁ t₂ : Nat}
    (hne : t₁ ≠ t₂) : Disjoint (exWThread T P r t₁) (exWThread T P r t₂) := by
  rw [Set.disjoint_left]
  intro q h₁ h₂
  exact hne (exchThread_unique_writer h₁ h₂).2

/-- The per-thread exchange write sets across `t < T` cover `exW P r` exactly. -/
theorem exchThread_cover {T : Nat} (hT : 0 < T) (P : Params) (r : Fin 2) :
    (⋃ t : Fin T, exWThread T P r t.val) = exW P r := by
  ext q
  simp only [Set.mem_iUnion]
  constructor
  · rintro ⟨t, hq⟩; exact exWThread_subset_exW T P r t.val hq
  · rintro ⟨idx, hidx, hq⟩
    exact ⟨⟨idx % T, Nat.mod_lt idx hT⟩, idx, hidx, rfl, hq⟩

theorem exchThreadSeg_sound (T : Nat) (P : Params) (r : Fin 2) (t : Nat) :
    (exchThreadSeg T P r t).FootprintSound :=
  copySegThread_footprintSound (cta0Cta r) t (exWThread T P r t) (exSrc P r) fun q hq => by
    obtain ⟨idx, -, -, rfl | rfl⟩ := hq <;> exact ViewName.visible_global _ _ _ _

/-! ## 3. The per-thread component `perThreadComp` -/

/-- CTA 0's component steps on rank `r`: three A14 entry/exit rounds (K11 #1, Exchange, K11 #2). -/
def perThreadCta0 (T : Nat) (r : Fin 2) : List Step :=
  [ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
   ev (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
   ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
   ev (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),
   ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
   ev (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)]

/-- One K11 SIMT region for thread `t` on rank `r`: A14 entry `entRound`, CAS publish and consume
when `t < 2`, closing `T`-thread `__syncthreads()` round `barRound`, and A14 exit. -/
def threadK11 (T : Nat) (r : Fin 2) (t : Nat) (entRound barRound : Nat) : List Step :=
  [ev (thr r t) (threadEntry perCta (cta0Cta r) entRound)] ++
  (if ht : t < 2 then
    [⟨idleSeg (thr r t), pubE_thr r ⟨t, ht⟩, [pubS_thr r ⟨t, ht⟩]⟩,
     ⟨idleSeg (thr r t), conE_thr r ⟨t, ht⟩, [conS_thr r ⟨t, ht⟩]⟩]
   else []) ++
  [ev (thr r t) (ctaBarBump r t).event,
   ev (thr r t) (ctaBarWait T r t barRound).event,
   ev (thr r t) (threadExit perCta (cta0Cta r))]

/-- The exchange SIMT region for thread `t` on rank `r`: A14 entry 2, strided copy segment
`exchThreadSeg`, and A14 exit. -/
noncomputable def threadExch (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : List Step :=
  [ev (thr r t) (threadEntry perCta (cta0Cta r) 2),
   ⟨exchThreadSeg T P r t, emitE (thr r t) (threadExit perCta (cta0Cta r)), []⟩]

/-- Full step list of thread `t` on rank `r`: K11 #1, Exchange, K11 #2. -/
noncomputable def threadSteps (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : List Step :=
  threadK11 T r t 1 1 ++ threadExch T P r t ++ threadK11 T r t 3 2

/-- Plan of thread `t` on rank `r`. -/
noncomputable def threadPlan (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Plan where
  steps := threadSteps T P r t
  last := idleSeg (thr r t)

/-- **The per-thread component (option (b)).** One agent per thread `t < T` on each rank's CTA 0,
synchronized with CTA 0 via A14 `perCta` handoff words and with sibling threads via `ctaBar r`. -/
noncomputable def perThreadComp (T : Nat) (_hT : 2 ≤ T) (P : Params) : Meta where
  cta0 r := perThreadCta0 T r
  cta0Last r := scanSeg P r
  lanes a := match thrOf T a with
    | some (r, t) => some (threadPlan T P r t.val)
    | none => none
  roster c := if c = ctaBar 0 then some (ctaRoster T 0)
    else if c = ctaBar 1 then some (ctaRoster T 1) else none

/-! ## 4. `Meta.Sound` and `Meta.Structural` -/

/-- Two rounds of a `T`-member barrier skeleton satisfy `BarrierOk`. -/
theorem ctaSkelN_ok {R : Counter → Option (List Agent)} {a : Agent} {g : Counter}
    {ms : List Agent} {mo mo' : Mode} {T : Nat}
    (hR : R g = some ms) (hnd : ms.Nodup) (hmem : a ∈ ms) (hlen : ms.length = T) :
    BarrierOk R a
      [.bump ⟨g, .add, 1, mo⟩, .wait g .ge (1 * T) mo',
       .bump ⟨g, .add, 1, mo⟩, .wait g .ge (2 * T) mo'] := by
  intro k e hk c _
  match k, hk with
  | 0, hk =>
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    exact ⟨ms, mo, hR, hnd, hmem, rfl, .inl (by simp [arrivalsIn])⟩
  | 1, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?, hmem, hlen]
  | 2, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨ms, mo, hR, hnd, hmem, rfl, .inr ⟨mo', ?_⟩⟩
    simp [arrivalsIn, Event.bump?, hlen]
  | 3, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?, hmem, hlen]
  | k + 4, hk => simp at hk

theorem roster_perThread_ctaBar (T : Nat) (hT : 2 ≤ T) (P : Params) (r : Fin 2) :
    launchRoster (perThreadComp T hT P) (ctaBar r) = some (ctaRoster T r) := by
  fin_cases r <;> simp [launchRoster, gridBar, ctaBar, perThreadComp]

theorem cta0_filter_bar (T : Nat) (r : Fin 2) :
    (evsOf (perThreadCta0 T r)).filter isBarEv = [] := by
  simp [evsOf, flat, perThreadCta0, ev, emitE, Step.emits, ctaEntry, ctaExit,
    isBarEv, isBarC, Event.bump?]

theorem threadSteps_filter_bar (T : Nat) (P : Params) (r : Fin 2) (t : Nat) :
    (evsOf (threadSteps T P r t)).filter isBarEv =
      [.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩,
       .wait (ctaBar r) .ge (1 * T) (.atomic .cta .acquire),
       .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩,
       .wait (ctaBar r) .ge (2 * T) (.atomic .cta .acquire)] := by
  by_cases ht : t < 2 <;>
    simp [evsOf, flat, threadSteps, threadK11, threadExch, ht, ev, emitE, Step.emits,
      threadEntry, threadExit, pubE_thr, pubS_thr, conE_thr, conS_thr,
      ctaBarBump, ctaBarWait, isBarEv, isBarC, Event.bump?, ctaBar]

private theorem fixedFree_word_bump (p : Addr) (op : SignalOp) (n : Nat) (mo : Mode) :
    FixedFree (.bump ⟨.word p, op, n, mo⟩) :=
  ⟨fun r => by simp [Touches, Event.bump?, gridBar],
   fun b hb r pid => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; simp,
   fun _ _ h => by cases h⟩

private theorem fixedFree_word_wait (p : Addr) (cmp : Cmp) (n : Nat) (mo : Mode) :
    FixedFree (.wait (.word p) cmp n mo) :=
  ⟨fun r => by simp [Touches, Event.bump?, gridBar],
   fun _ hb => by simp [Event.bump?] at hb,
   fun _ _ h => by cases h⟩

private theorem fixedFree_ctaBar_bump (r : Fin 2) :
    FixedFree (.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩) :=
  ⟨fun r' => by simp [Touches, Event.bump?, ctaBar, gridBar],
   fun b hb r' pid => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; simp [ctaBar],
   fun _ _ h => by cases h⟩

private theorem fixedFree_ctaBar_wait (r : Fin 2) (n : Nat) :
    FixedFree (.wait (ctaBar r) .ge n (.atomic .cta .acquire)) :=
  ⟨fun r' => by simp [Touches, Event.bump?, ctaBar, gridBar],
   fun _ hb => by simp [Event.bump?] at hb,
   fun _ _ h => by cases h⟩

/-- Classification of every step in `threadSteps T P r t`. -/
theorem mem_threadSteps {T : Nat} {P : Params} {r : Fin 2} {t : Nat} {st : Step}
    (h : st ∈ threadSteps T P r t) :
    (st.seg = idleSeg (thr r t) ∨ st.seg = exchThreadSeg T P r t) ∧
    (((∃ rnd, st.head = emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd) ∧ st.tail = []) ∨
      (st.head = emitE (thr r t) (threadExit perCta (cta0Cta r)) ∧ st.tail = []) ∨
      (∃ ht : t < 2, st.head = pubE_thr r ⟨t, ht⟩ ∧ st.tail = [pubS_thr r ⟨t, ht⟩])) ∨
     ((∃ ht : t < 2, st.head = conE_thr r ⟨t, ht⟩ ∧ st.tail = [conS_thr r ⟨t, ht⟩]) ∨
      (st.head = ctaBarBump r t ∧ st.tail = []) ∨
      (∃ n, st.head = ctaBarWait T r t n ∧ st.tail = []))) := by
  simp only [threadSteps, threadK11, threadExch, List.mem_append] at h
  by_cases ht : t < 2
  · simp only [ht, ↓reduceDIte, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with (((rfl | (rfl | rfl)) | (rfl | rfl | rfl)) | (rfl | rfl)) |
        ((rfl | (rfl | rfl)) | (rfl | rfl | rfl))
    · exact ⟨.inl rfl, .inl (.inl ⟨1, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inl (.inr (.inr ⟨ht, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inl ⟨ht, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨1, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨2, rfl, rfl⟩)⟩
    · exact ⟨.inr rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨3, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inl (.inr (.inr ⟨ht, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inl ⟨ht, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨2, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
  · simp only [ht, ↓reduceDIte, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with (((rfl | rfl) | (rfl | rfl | rfl)) | (rfl | rfl)) |
        ((rfl | rfl) | (rfl | rfl | rfl))
    · exact ⟨.inl rfl, .inl (.inl ⟨1, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨1, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨2, rfl, rfl⟩)⟩
    · exact ⟨.inr rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨3, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨2, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩

theorem perThread_sound (T : Nat) (hT : 2 ≤ T) (P : Params) : (perThreadComp T hT P).Sound where
  cta0 r st hst := by
    simp only [perThreadComp, perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hst
    rcases hst with rfl | rfl | rfl | rfl | rfl | rfl <;>
      refine ⟨idleSeg_footprintSound _, rfl, .inl rfl, fun x hx => ?_⟩ <;>
      simp only [ev, Step.emits, List.mem_singleton] at hx <;> subst hx
    · exact ⟨rfl, fixedFree_word_bump .., fun _ => by simp [emitE, ctaEntry]⟩
    · exact ⟨rfl, fixedFree_word_wait .., fun _ => by simp [emitE, ctaExit]⟩
    · exact ⟨rfl, fixedFree_word_bump .., fun _ => by simp [emitE, ctaEntry]⟩
    · exact ⟨rfl, fixedFree_word_wait .., fun _ => by simp [emitE, ctaExit]⟩
    · exact ⟨rfl, fixedFree_word_bump .., fun _ => by simp [emitE, ctaEntry]⟩
    · exact ⟨rfl, fixedFree_word_wait .., fun _ => by simp [emitE, ctaExit]⟩
  cta0Barriers r := by
    apply barrierOk_of_filter
    simp only [perThreadComp]
    rw [cta0_filter_bar]
    intro k e hk; simp at hk
  cta0Last r := ⟨scanSeg_sound P r, rfl⟩
  lanes a pl _ hpl := by
    simp only [perThreadComp] at hpl
    cases hth : thrOf T a with
    | none => rw [hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      rw [hth] at hpl
      simp only [Option.some.injEq] at hpl; subst hpl
      obtain rfl := thrOf_eq_some hth
      refine ⟨⟨fun st hst => ?_, idleSeg_footprintSound _, fun c hc => ?_,
        fun st hst x hx tr b htr _ => ?_, ?_⟩, fun st hst x hx => ?_⟩
      · obtain ⟨hseg, hgrp⟩ := mem_threadSteps hst
        refine ⟨?_, ?_, ?_, ?_⟩
        · rcases hseg with h | h <;> rw [h]
          · exact idleSeg_footprintSound _
          · exact exchThreadSeg_sound T P r t.val
        · rcases hseg with h | h <;> rw [h] <;> rfl
        · intro x hx
          simp only [Step.emits, List.mem_cons] at hx
          rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
            rw [h1, h2] at hx
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
          · rcases hx with rfl | hx
            · rfl
            · simp only [List.mem_singleton] at hx; subst hx; rfl
          · rcases hx with rfl | hx
            · rfl
            · simp only [List.mem_singleton] at hx; subst hx; rfl
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
        · rcases hgrp with (⟨_, _, h2⟩ | ⟨_, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨_, h2⟩ | ⟨_, _, h2⟩)
          · exact .inl h2
          · exact .inl h2
          · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
          · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
          · exact .inl h2
          · exact .inl h2
      · simp only [thr_cta?, Option.some.injEq] at hc; subst hc; rfl
      · obtain ⟨-, hgrp⟩ := mem_threadSteps hst
        simp only [Step.emits, List.mem_cons] at hx
        rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
          rw [h1, h2] at hx
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadEntry] at htr
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadExit] at htr
        · rcases hx with rfl | hx
          · simp [pubE_thr, emitE] at htr
          · simp only [List.mem_singleton] at hx; subst hx; simp [pubS_thr, emitE] at htr
        · rcases hx with rfl | hx
          · simp [conE_thr, emitE] at htr
          · simp only [List.mem_singleton] at hx; subst hx; simp [conS_thr, emitE] at htr
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarBump, emitE] at htr
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarWait, emitE] at htr
      · apply barrierOk_of_filter
        simp only [threadPlan]
        rw [threadSteps_filter_bar]
        exact ctaSkelN_ok (roster_perThread_ctaBar T hT P r) (ctaRoster_nodup T r)
          (mem_ctaRoster t.isLt) (ctaRoster_length T r)
      · obtain ⟨-, hgrp⟩ := mem_threadSteps hst
        simp only [Step.emits, List.mem_cons] at hx
        rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
          rw [h1, h2] at hx
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_word_wait ..
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_word_bump ..
        · rcases hx with rfl | hx
          · exact fixedFree_word_wait ..
          · simp only [List.mem_singleton] at hx; subst hx; exact fixedFree_word_bump ..
        · rcases hx with rfl | hx
          · exact fixedFree_word_wait ..
          · simp only [List.mem_singleton] at hx; subst hx; exact fixedFree_word_bump ..
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_ctaBar_bump r
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_ctaBar_wait r _

theorem perThread_structural (T : Nat) (hT : 2 ≤ T) (P : Params) :
    (perThreadComp T hT P).Structural where
  sound := perThread_sound T hT P
  lanesNoTransfer a pl _ hpl st hst x hx tr := by
    simp only [perThreadComp] at hpl
    cases hth : thrOf T a with
    | none => rw [hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      rw [hth] at hpl; simp only [Option.some.injEq] at hpl; subst hpl
      obtain ⟨-, hgrp⟩ := mem_threadSteps hst
      simp only [Step.emits, List.mem_cons] at hx
      rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
        rw [h1, h2] at hx
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadEntry]
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadExit]
      · rcases hx with rfl | hx
        · simp [pubE_thr, emitE]
        · simp only [List.mem_singleton] at hx; subst hx; simp [pubS_thr, emitE]
      · rcases hx with rfl | hx
        · simp [conE_thr, emitE]
        · simp only [List.mem_singleton] at hx; subst hx; simp [conS_thr, emitE]
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarBump, emitE]
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarWait, emitE]

/-! ## 5. Component occurrences and `perThread_writesIn` -/

section writes
variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem plan_thr (r : Fin 2) {t : Nat} (ht : t < T) :
    plan P (perThreadComp T hT P) (thr r t) = some (threadPlan T P r t) := by
  rw [plan_lane (ctaOf_thr r t)]
  simp [perThreadComp, thrOf_thr r ht]

theorem plan_other {a : Agent} (hc : ctaOf a = none) (ht : thrOf T a = none) :
    plan P (perThreadComp T hT P) a = none := by
  rw [plan_lane hc]
  simp [perThreadComp, ht]

theorem len_perThreadCta0 (r : Fin 2) : (perThreadCta0 T r).length = 6 := rfl

theorem flat_perThreadCta0 (r : Fin 2) :
    flat (perThreadCta0 T r) =
      [emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
       emitE (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
       emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
       emitE (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),
       emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
       emitE (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)] := rfl

theorem flat_perThread_pre_len (r : Fin 2) :
    (flat (pre (perThreadComp T hT P) r 0)).length = 6 := rfl

theorem flat_perThread_take7 (r : Fin 2) :
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 7)).length = 7 := by
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev]

theorem flat_perThread_take6 (r : Fin 2) :
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 6)).length = 6 := by
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev]

/-- Component occurrences of `perThreadComp`: either a CTA 0 component segment (`idleSeg` or
`scanSeg`) or CTA 0 handoff emission, or a thread segment (`idleSeg` or `exchThreadSeg`) or
thread emission. -/
theorem perThread_compOcc_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i) :
    (∃ r : Fin 2,
      (∃ σ, o = .segment (cta r 0) ((idleSeg (cta r 0)).reads σ) ((idleSeg (cta r 0)).writes σ)) ∨
      (∃ σ, o = .segment (cta r 0) ((scanSeg P r).reads σ) ((scanSeg P r).writes σ)) ∨
      (∃ x ∈ flat (perThreadCta0 T r), o = .issued (cta r 0) x)) ∨
    (∃ r : Fin 2, ∃ t : Fin T,
      (∃ σ, o = .segment (thr r t.val) ((idleSeg (thr r t.val)).reads σ) ((idleSeg (thr r t.val)).writes σ)) ∨
      (∃ σ, o = .segment (thr r t.val) ((exchThreadSeg T P r t.val).reads σ) ((exchThreadSeg T P r t.val).writes σ)) ∨
      (∃ x ∈ flat (threadSteps T P r t.val), o = .issued (thr r t.val) x)) := by
  have hs := perThread_sound T hT P
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) hs) run
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  have far : ∀ r : Fin 2, (∀ j ≤ i, ¬ FirstArrival f.history r j) → ∀ n, n ≤ i + 1 →
      (progEmits (f.history.take n) (cta r 0)).length ≤ 6 := by
    intro r hno n hn
    by_contra hlt
    obtain ⟨j, hj, hfa⟩ := first_of_long hs run (r := r) (n := n)
      (by rw [flat_perThread_pre_len]; omega)
    exact hno j (by omega) hfa
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, hpc, hpref, hR, hW⟩ :=
      segInv_run (plan_ok P (perThreadComp T hT P) hs) run i a R W hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl
      cases hth : thrOf T a with
      | none => rw [plan_other hl hth] at hpl; cases hpl
      | some rt =>
        obtain ⟨r, t⟩ := rt
        obtain rfl := thrOf_eq_some hth
        rw [plan_thr r t.isLt] at hpl; cases hpl
        right; refine ⟨r, t, ?_⟩
        subst hR; subst hW
        simp only [segAt, threadPlan]
        cases hget : (threadSteps T P r t.val)[pc]? with
        | none => exact .inl ⟨σ, rfl⟩
        | some st =>
          dsimp only
          rcases (mem_threadSteps (List.mem_of_getElem? hget)).1 with h | h <;> rw [h]
          · exact .inl ⟨σ, rfl⟩
          · exact .inr (.inl ⟨σ, rfl⟩)
    · simp only [Occurrence.owner] at hra; subst hra
      rw [plan_cta] at hpl; cases hpl
      have hle := far r hno i (by omega)
      rw [hpref] at hle
      change (flat ((ctaSteps P (perThreadComp T hT P) r 0).take pc)).length ≤ 6 at hle
      have hpc6 : pc ≤ 6 := by
        by_contra hgt
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (a := 7) (b := pc) (by omega)
        rw [flat_perThread_take7] at this; omega
      left; refine ⟨r, ?_⟩
      subst hR; subst hW
      rcases Nat.lt_or_eq_of_le hpc6 with hlt | rfl
      · have hlt' : pc < (pre (perThreadComp T hT P) r 0).length := by
          simp [pre, perThreadComp, len_perThreadCta0]; exact hlt
        have hget : (pre (perThreadComp T hT P) r 0 ++ mainSteps P r 0 (first (perThreadComp T hT P) r 0))[pc]? =
            (pre (perThreadComp T hT P) r 0)[pc]? := List.getElem?_append_left hlt'
        obtain ⟨st, hst⟩ : ∃ st, (pre (perThreadComp T hT P) r 0)[pc]? = some st :=
          ⟨_, List.getElem?_eq_getElem hlt'⟩
        have hmem : st ∈ perThreadCta0 T r := by simpa [pre, perThreadComp] using List.mem_of_getElem? hst
        have hseg : st.seg = idleSeg (cta r 0) := by
          simp only [perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hmem
          rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
        exact .inl ⟨σ, by simp [segAt, hget, hst, hseg]⟩
      · right; left
        have hlen : (pre (perThreadComp T hT P) r 0).length = 6 := rfl
        have hget : (pre (perThreadComp T hT P) r 0 ++ mainSteps P r 0 (first (perThreadComp T hT P) r 0))[6]? =
            (mainSteps P r 0 (first (perThreadComp T hT P) r 0))[0]? := by
          rw [List.getElem?_append_right (by omega), hlen]
        exact ⟨σ, by simp only [segAt, hget]; simp [mainSteps, first, perThreadComp]⟩
  | issued b x =>
    have hxb := owner_issued inv hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [hxb] at hl
      obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
      cases hth : thrOf T b with
      | none => rw [plan_other hl hth] at hpl; cases hpl
      | some rt =>
        obtain ⟨r, t⟩ := rt
        obtain rfl := thrOf_eq_some hth
        rw [plan_thr r t.isLt] at hpl; cases hpl
        exact .inr ⟨r, t, .inr (.inr ⟨x, hxf, rfl⟩)⟩
    · simp only [Occurrence.owner] at hra; rw [hxb] at hra; subst hra
      have hat := issued_at inv (plan_cta P (perThreadComp T hT P) r 0) hi
      have hle := far r hno (i + 1) le_rfl
      rw [progEmits_issued hi, List.length_append, List.length_singleton] at hle
      left; refine ⟨r, .inr (.inr ⟨x, ?_, rfl⟩)⟩
      have hflat : flat (ctaSteps P (perThreadComp T hT P) r 0) =
          flat (pre (perThreadComp T hT P) r 0) ++
          flat (mainSteps P r 0 (first (perThreadComp T hT P) r 0)) := by simp [ctaSteps, flat]
      rw [hflat, List.getElem?_append_left (by rw [flat_perThread_pre_len]; omega)] at hat
      simpa [pre, perThreadComp] using List.mem_of_getElem? hat
  | delivered a tr st =>
    obtain ⟨hlt, hev⟩ := (StartInv.run run).deliv i a tr st hi
    obtain ⟨o2, ho2, he2⟩ := Option.bind_eq_some_iff.mp hev
    cases o2 with
    | segment => simp [Occurrence.event?] at he2
    | delivered => simp [Occurrence.event?] at he2
    | issued b x =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he2
      have hxb := owner_issued inv ho2
      have hba : b = a := hxb.symm.trans he2.1
      subst hba
      rcases hown with hl | ⟨r, hra, hno⟩
      · simp only [Occurrence.owner] at hl
        obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho2
        obtain ⟨stp, hstp, hxst⟩ : ∃ stp ∈ pl.steps, x ∈ stp.emits := by simpa [flat] using hxf
        rw [plan_lane hl] at hpl
        exact absurd he2.2 ((perThread_structural T hT P).lanesNoTransfer b pl hl hpl stp hstp x hxst tr)
      · simp only [Occurrence.owner] at hra; subst hra
        have hat := issued_at inv (plan_cta P (perThreadComp T hT P) r 0) ho2
        have h2 := initiate_after_wait hs hat he2.2
        have hle := far r hno (st + 1) (by omega)
        rw [progEmits_issued ho2, List.length_append, List.length_singleton] at hle
        rw [flat_perThread_pre_len] at h2
        omega

/-- Every component write lands in `MetaCell`. -/
theorem perThread_writesIn {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode)
    (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    (hacc : o.access p k mo) (hk : k.writes = Bool.true) : MetaCell p := by
  rcases perThread_compOcc_cases run hi hc with
    ⟨r, ⟨σ, rfl⟩ | ⟨σ, rfl⟩ | ⟨x, hx, rfl⟩⟩ |
    ⟨r, t, ⟨σ, rfl⟩ | ⟨σ, rfl⟩ | ⟨x, hx, rfl⟩⟩
  · cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
  · have hw : p ∈ scanW P r := by
      cases k <;> cases mo <;> simp [Occurrence.access, AccessKind.writes, scanSeg, calcSeg] at hacc hk ⊢
      exact hacc
    obtain ⟨idx, -, rfl⟩ := hw
    exact .inl ⟨r.val, r.isLt, rfl, by simp [localOffCell]⟩
  · simp only [Occurrence.access] at hacc
    simp only [flat_perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [emitE, ctaEntry, ctaExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
      obtain ⟨rfl, rfl, rfl⟩ := hacc <;>
      simp only [AccessKind.writes, Bool.false_eq_true] at hk
    all_goals exact metaCell_entW r
  · cases k <;> cases mo <;> simp [Occurrence.access, idleSeg] at hacc
  · have hw : p ∈ exWThread T P r t.val := by
      cases k <;> cases mo <;>
        simp [Occurrence.access, AccessKind.writes, exchThreadSeg, copySegThread] at hacc hk ⊢
      exact hacc
    obtain ⟨idx, hidx, -, rfl | rfl⟩ := hw <;>
      exact .inl ⟨_, (P.route.ex_bounds r.isLt hidx).1, rfl, by simp [outSplitsCell, srcOffCell]⟩
  · simp only [Occurrence.access] at hacc
    obtain ⟨st, hst, hxst⟩ : ∃ st ∈ threadSteps T P r t.val, x ∈ st.emits := by simpa [flat] using hx
    obtain ⟨-, hgrp⟩ := mem_threadSteps hst
    simp only [Step.emits, List.mem_cons] at hxst
    rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨ht, h1, h2⟩) | (⟨ht, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
      rw [h1, h2] at hxst
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [emitE, threadEntry, Event.accesses] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc; simp [AccessKind.writes] at hk
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [emitE, threadExit, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc; exact metaCell_extW r
    · rcases hxst with rfl | hxst
      · simp [pubE_thr, emitE, Event.accesses] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; simp [AccessKind.writes] at hk
      · simp only [List.mem_singleton] at hxst; subst hxst
        simp [pubS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; exact metaCell_flag ⟨t.val, ht⟩ r
    · rcases hxst with rfl | hxst
      · simp [conE_thr, emitE, Event.accesses] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; simp [AccessKind.writes] at hk
      · simp only [List.mem_singleton] at hxst; subst hxst
        simp [conS_thr, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
        obtain ⟨rfl, rfl, rfl⟩ := hacc; exact metaCell_flag r ⟨t.val, ht⟩
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [ctaBarBump, emitE, Event.accesses, Bump.accesses, ctaBar] at hacc
    · simp only [List.not_mem_nil, or_false] at hxst; subst hxst
      simp [ctaBarWait, emitE, Event.accesses, ctaBar] at hacc

end writes

#axiomsClean copySegThread_footprintSound
#axiomsClean exchThread_disjoint
#axiomsClean exchThread_cover
#axiomsClean exchThreadSeg_sound
#axiomsClean perThread_sound
#axiomsClean perThread_structural
#axiomsClean perThread_writesIn
#print_trust_assumptions perThread_structural
#print_trust_assumptions perThread_writesIn

end VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel
