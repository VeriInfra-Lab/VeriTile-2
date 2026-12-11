import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPartWitness
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra

/-! # D2 (#184), step 2b: the SIMT-region component with the threads collapsed

Owner decision 2026-12-11 (list 4, item 7), recorded on #184: option (a′), "threads collapsed".
The SIMT-region threads of CTA 0 are one agent, `cta r 0`, whose program runs the metadata
phase of V1 (`pid == 0`, D2:242–268, repaired cw variant; D2:1–291 are byte-identical in the
pinned and the cw file) in K11's serial order:

1. K11, first call (D2:243): `barrier_all_intra_node_atomic_cas_block(rank, rank, world_size,
   barrier_ptr)`. In the collapsed order, first the publications of threads `t = 0, 1`
   (`atomic_cas(symm_at(flags + rank, t), 0, 1, "sys", "release")` until it reads `0`: a CAS
   group, wait for word `flags[rank]` of rank `t` to be `0`, then set it to `1`), then their
   consumptions (`atomic_cas(flags + t, 1, 0, "sys", "acquire")` until it reads `1`), then the
   helper's closing `__syncthreads()`, lowered as the frontend lowers a whole-CTA barrier
   (`LanguageExtra.Barrier.events`, one participant: the collapsed CTA).
2. The exchange (D2:246–256, `has_input_off = True`, so D2:165–174 is skipped; the region
   D2:179–197): one segment that stores, for every `idx < nsplits`, `in_splits[ld_idx]` and
   `in_offset[ld_idx]` into `out_splits[dst_offset]` and `source_offset[dst_offset]` of rank
   `peer` (`exchSeg`). It is the segment before K11's second call.
3. K11, second call (D2:199), as in 1, with the barrier's second round.
4. The scan (D2:260–268, `MAJOR_ALIGN ≤ 1`): one segment that writes the flat exclusive scan of
   `out_splits` into `local_split_offset` (`scanSeg`). It is `cta0Last`, the segment before
   CTA 0's first grid arrival.

The A14 handoffs around the SIMT regions (`ctaEntry`/`ctaExit`, `threadEntry`/`threadExit`)
collapse to program order. **There is no refinement theorem** from this program to a
per-thread model (per-thread modelling: #1507, batch:later), and K11's serial order
(publications of threads 0 and 1, then their consumptions) is **assumed**, not derived.

Words: `flag d s` is word `flags[s]` of rank `d` (`signal_pad_ptr + s` on rank `d`,
D2:237 `barrier_ptr = signal_pad_ptr`). Rank `r` publishes into `flag t r` and consumes
`flag r t`.

**Proved here.** `comp_behaves`: the component meets `Meta.Behaves` for every `P`, `reach` and
`w`, so the fixed part's `d2_noFault`, `d2_drf` and `d2_completes` apply to it:

- `comp_structural`: footprint-sound segments of CTA 0, CAS-shaped groups, no grid-counter
  event, no `delivered` write, no transfer, and barrier discipline of CTA 0's whole prefix under
  the roster `[cta r 0]` of its own `phase (cta r 0) 0` barrier.
- `comp_writesIn`: the component writes `flag` words, the exchange's `out_splits` and
  `source_offset` cells and the scan's `local_split_offset` cells, all `MetaCell`.
- `comp_noFault`, `comp_progress`: no component position faults, and from every reachable
  configuration the component can finish. The flag words hold publications minus consumptions
  (`PadInv`), and the counts of both ranks never both block (`no_deadlock`).
- `comp_drfWithin`: flag accesses are atomic with system scope; the exchanges of two ranks write
  disjoint cells (`exchange_writes_exactly_once`); the exchange of rank `r'` happens before the
  scan of rank `t` through K11's second call: program order to `r'`'s round-2 publication into
  `flag t r'`, reads-from (`readsFrom_flag`, `HistInv`) into `t`'s round-2 consumption wait, and
  program order to the scan (`chain_any`).
- `comp_before`: the same chains, ending at the first grid arrival (`chain_pub`, `chain_any`).
- `comp_completes`, `p1_completes`: a completed race-free run exists (concrete instance `P1`).
- Must-fail mutations: `compStore_not_behaves` (a store to `in_splits[0]` breaks `writesIn`),
  `compLoad_not_behaves` (a load of the other rank's non-symmetric `local_split_offset[0]`
  faults in the initial configuration). -/

/-! ## Source quotations

The lines this program transcribes, byte-checked by `check_sources.py` together with the
component's definitions (`flag` through `comp`, section 2). K11 is the pinned helper
`common_ops.py:145–168` at the commit of D2 (the copy checked by T05,
`bench/dist/tutorials/T05/common_ops_k11.py`); `local_rank = rank` at both of D2's calls, so
`local_rank_offset = 0` and thread `t` publishes into `flags[rank]` of rank `t`.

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
pinned D2:237-237
```python
    barrier_ptr = signal_pad_ptr
```
pinned D2:242-256
```python
    if pid == 0:
        barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, barrier_ptr)

        profiler = profiler.record(is_start=True, task_type=0)
        exchange_split_offset_2d_intra_node(
            in_splits_offsets,
            out_splits_offsets,
            partial_sum_ptr,
            barrier_ptr,
            num_expert_per_rank,
            rank_in_row=rank_in_row,
            has_input_off=has_input_off,
            extra_barrier=False,
            num_warps=num_warps,
        )  # this kernel has a barrier after exchange
```
pinned D2:260-268
```python
        single_block_prefix_sum_kernel_scan_scan(
            out_splits,
            partial_sum_ptr,
            local_split_offset,  # as the output
            N,
            M,  # important: now `M` is the minor size after transpose
            num_warps=num_warps,
            MAJOR_ALIGN=MAJOR_ALIGN,
        )
```
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

/-! ## 1. A computing segment -/

/-- The memory of CTA `c` after it sets every visible cell `p ∈ W` to `val σ.cell p`. -/
noncomputable def calcMem (c : Cta) (W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell)
    (σ : DistState) : RegionName → Nat → MemCell :=
  fun n i => if ViewName.address (.cta c) n i ∈ W then val σ.cell (ViewName.address (.cta c) n i)
    else (σ.view (.cta c)).mem n i

/-- CTA `c` reads `R` and sets every cell `p ∈ W` to `val σ.cell p` (plain loads and stores
without events). -/
noncomputable def calcSeg (c : Cta) (R W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell) :
    Segment where
  agent := .cta c
  run σ := some (σ.setView (.cta c) { σ.view (.cta c) with mem := calcMem c W val σ })
  reads _ := R
  writes _ := W

theorem calcSeg_cell (c : Cta) (W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell)
    (σ : DistState) (p : Addr) (hW : ∀ q ∈ W, ViewName.Visible (.cta c) q) :
    (σ.setView (.cta c) { σ.view (.cta c) with mem := calcMem c W val σ }).cell p =
      if p ∈ W then val σ.cell p else σ.cell p := by
  rw [cell_setView_cta]
  split
  · rename_i hv
    simp only [calcMem, ViewName.address_name]
    split
    · rfl
    · exact DistState.subView_mem_visible σ rfl p hv
  · rename_i hv
    rw [if_neg (fun hp => hv (hW p hp))]

-- The next three lemmas repeat private helpers of `PlanLaunch` (`copySeg_footprintSound`).
private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := m }) := by
  let b : BlockState := { σ.view (.cta c) with mem := m }
  change { σ.subView (.cta c) with mem := ((σ.setSubView (.cta c) b).subView (.cta c)).mem } =
    (σ.setSubView (.cta c) b).subView (.cta c)
  rw [DistState.subView_setSubView σ (a := .cta c) (c := c) rfl b]
  have hpids : (σ.subView (.cta c)).pids = DistState.programIds c.pid :=
    DistState.subView_pids σ (a := .cta c) (c := c) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : BlockState)
    (a : Agent) (hne : a ≠ .cta c) :
    DistState.SameLocal a σ (σ.setView (.cta c) b) := by
  have hctx : (σ.setSubView (.cta c) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := .cta c) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c' =>
    change { σ.subView (.cta c') with mem := ((σ.setSubView (.cta c) b).subView (.cta c')).mem } =
      (σ.setSubView (.cta c) b).subView (.cta c')
    have hp1 := DistState.subView_pids σ (a := .cta c') (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .cta c') (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c' g =>
    change { σ.subView (.group c' g) with mem := ((σ.setSubView (.cta c) b).subView (.group c' g)).mem } =
      (σ.setSubView (.cta c) b).subView (.group c' g)
    have hp1 := DistState.subView_pids σ (a := .group c' g) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .group c' g) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c' g t =>
    change { σ.subView (.thread c' g t) with mem := ((σ.setSubView (.cta c) b).subView (.thread c' g t)).mem } =
      (σ.setSubView (.cta c) b).subView (.thread c' g t)
    have hp1 := DistState.subView_pids σ (a := .thread c' g t) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .thread c' g t) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

private theorem sameLocal_setView_pair (σ₁ σ₂ : DistState) (c : Cta)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (.cta c) σ₁ σ₂) :
    DistState.SameLocal (.cta c)
      (σ₁.setView (.cta c) { σ₁.view (.cta c) with mem := m₁ })
      (σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }) := by
  have h1 := sameLocal_setView_self σ₁ c m₁
  have h2 := sameLocal_setView_self σ₂ c m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with mem := ((σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }).view (.cta c)).mem }) h1
  have hml := congrArg (fun b => { b with mem := ((σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }).view (.cta c)).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- A computing segment is footprint-sound when every written cell is visible and its new
value depends only on the read cells. -/
theorem calcSeg_footprintSound (c : Cta) (R W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell)
    (hW : ∀ q ∈ W, ViewName.Visible (.cta c) q)
    (hval : ∀ f g : Addr → MemCell, (∀ p ∈ R, f p = g p) → ∀ q ∈ W, val f q = val g q) :
    (calcSeg c R W val).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    have hp' : p ∉ W := hp
    rw [calcSeg_cell c W val σ p hW, if_neg hp']
  confined σ σ' h := by
    cases h
    exact ⟨⟨_, rfl⟩, fun a ha _ => sameLocal_setView_other σ c _ a
      (fun he => ha (he ▸ within_refl _))⟩
  reads_determine σ₁ σ₂ hagree hloc := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    refine ⟨_, rfl, fun p hp => ?_, sameLocal_setView_pair σ₁ σ₂ c _ _ hloc⟩
    have hp' : p ∈ W := hp
    rw [calcSeg_cell c W val σ₁ p hW, calcSeg_cell c W val σ₂ p hW, if_pos hp', if_pos hp']
    exact hval _ _ (fun q hq => hagree q hq) p hp'

/-! ## 2. The component -/

/-- Word `flags[s]` of rank `d`. -/
def flag (d s : Fin 2) : Addr := ⟨.global d.val, "signal_pad", s.val⟩

/-- Thread `t`'s publication in K11 (common_ops.py:162–163): wait for `flags[r]` of rank `t`
to be `0`, then set it to `1` with release. -/
def pubE (r t : Fin 2) : Emission := emitE (cta r 0) (.wait (.word (flag t r)) .eq 0 (.atomic .sys .relaxed))
def pubS (r t : Fin 2) : Emission := emitE (cta r 0) (.bump ⟨.word (flag t r), .set, 1, .atomic .sys .release⟩)
/-- Thread `t`'s consumption in K11 (common_ops.py:164–166): wait for the local `flags[t]` to
be `1` with acquire, then set it to `0`. -/
def conE (r t : Fin 2) : Emission := emitE (cta r 0) (.wait (.word (flag r t)) .eq 1 (.atomic .sys .acquire))
def conS (r t : Fin 2) : Emission := emitE (cta r 0) (.bump ⟨.word (flag r t), .set, 0, .atomic .sys .relaxed⟩)

/-- The barrier object of the collapsed CTA 0 of rank `r` (`__syncthreads()`). -/
def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0

/-- Round `n` of the collapsed CTA's `__syncthreads()`, as the frontend lowers a whole-CTA
barrier with one participant. -/
def barEvs (r : Fin 2) (n : Nat) : List Event :=
  VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events ⟨⟨r.val, [0]⟩, ⟨n, 1⟩⟩

/-- One K11 call of CTA 0 of rank `r` in the collapsed serial order: the publications of
threads 0 and 1, their consumptions, the closing barrier (round `n`). `seg` is the segment
before the first publication. -/
def k11 (r : Fin 2) (seg : Segment) (n : Nat) : List Step :=
  [⟨seg, pubE r 0, [pubS r 0]⟩, ⟨idleSeg (cta r 0), pubE r 1, [pubS r 1]⟩,
   ⟨idleSeg (cta r 0), conE r 0, [conS r 0]⟩, ⟨idleSeg (cta r 0), conE r 1, [conS r 1]⟩] ++
  (barEvs r n).map (ev (cta r 0))

/-- The rank of a global cell (`0` for any other space; used only on global cells). -/
def spaceRank : Space → Nat
  | .global d => d
  | _ => 0

/-- The exchange's stores of rank `r` (D2:180–197): for every `idx < nsplits`, cells
`dst_offset` of `out_splits` and `source_offset` on rank `peer`. -/
def exW (P : Params) (r : Fin 2) : Set Addr :=
  {q | ∃ idx < P.nsplits, q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨
    q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)}

/-- The cell each exchange store copies: `in_splits[ld_idx]` or `in_offset[ld_idx]` of rank
`r`, with `ld_idx = sendIdx peer (taskExpert dst_offset)` (`ex_ld`, `ex_dst`). -/
def exSrc (P : Params) (r : Fin 2) (q : Addr) : Addr :=
  ⟨.global r.val, if q.region = "out_splits" then "in_splits" else "in_offset",
   P.route.sendIdx (spaceRank q.space) (P.route.taskExpert q.offset)⟩

/-- The exchange of rank `r` (D2:179–197), threads collapsed: one copying segment. -/
noncomputable def exchSeg (P : Params) (r : Fin 2) : Segment :=
  copySeg ⟨r.val, [0]⟩ (exW P r) (exSrc P r)

/-- The scan's reads (D2:260: `out_splits` of rank `r`). -/
def scanR (P : Params) (r : Fin 2) : Set Addr := {q | ∃ k < P.nsplits, q = outSplitsCell r.val k}
/-- The scan's writes (D2:262: `local_split_offset` of rank `r`). -/
def scanW (P : Params) (r : Fin 2) : Set Addr := {q | ∃ k < P.nsplits, q = localOffCell r.val k}

/-- `local_split_offset[k] := exclScan(out_splits)[k]`, the `MAJOR_ALIGN ≤ 1` arm. -/
noncomputable def scanVal (r : Fin 2) (f : Addr → MemCell) (q : Addr) : MemCell :=
  .of .nat (Route.exclScan (fun j => ((f (outSplitsCell r.val j)).readAs .nat).getD 0) q.offset)

/-- The scan of rank `r` (D2:260–268), threads collapsed: one computing segment. -/
noncomputable def scanSeg (P : Params) (r : Fin 2) : Segment :=
  calcSeg ⟨r.val, [0]⟩ (scanR P r) (scanW P r) (scanVal r)

/-- **The component under (a′).** CTA 0 of rank `r` runs K11 (D2:243), the exchange and K11
again (D2:246, D2:199), then the scan (D2:260) as the segment before its first grid arrival. -/
noncomputable def comp (P : Params) : Meta where
  cta0 r := k11 r (idleSeg (cta r 0)) 1 ++ k11 r (exchSeg P r) 2
  cta0Last r := scanSeg P r
  lanes _ := none
  roster c := if c = ctaBar 0 then some [cta 0 0] else if c = ctaBar 1 then some [cta 1 0] else none

/-! ## 3. `Meta.Structural` -/

theorem exchSeg_sound (P : Params) (r : Fin 2) : (exchSeg P r).FootprintSound :=
  copySeg_footprintSound _ _ _ fun q hq => by
    obtain ⟨idx, -, hq | hq⟩ := hq <;> exact hq ▸ ViewName.visible_global _ _ _ _

theorem exclScan_congr {x y : Nat → Nat} {k : Nat} (h : ∀ j < k, x j = y j) :
    Route.exclScan x k = Route.exclScan y k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [Route.exclScan]
    rw [ih (fun j hj => h j (by omega)), h k (by omega)]

theorem scanSeg_sound (P : Params) (r : Fin 2) : (scanSeg P r).FootprintSound := by
  apply calcSeg_footprintSound
  · intro q hq; obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
  · intro f g hfg q hq
    obtain ⟨k, hk, rfl⟩ := hq
    simp only [scanVal, localOffCell]
    rw [exclScan_congr (y := fun j => ((g (outSplitsCell r.val j)).readAs .nat).getD 0)
      (fun j hj => by simp only; rw [hfg _ ⟨j, by omega, rfl⟩])]

@[simp] theorem cta_zero_eq (r : Fin 2) : (Agent.cta ⟨r.val, [0]⟩ : Agent) = cta r 0 := rfl

/-- The collapsed CTA's barrier skeleton: two rounds of a one-member barrier. -/
theorem ctaSkel_ok {R : Counter → Option (List Agent)} {a : Agent} {g : Counter} {mo mo' : Mode}
    (hR : R g = some [a]) :
    BarrierOk R a [.bump ⟨g, .add, 1, mo⟩, .wait g .ge (1 * 1) mo', .bump ⟨g, .add, 1, mo⟩,
      .wait g .ge (2 * 1) mo'] := by
  intro k e hk c _
  match k, hk with
  | 0, hk =>
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    exact ⟨[a], mo, hR, List.nodup_singleton a, List.mem_singleton_self a, rfl, .inl (by simp [arrivalsIn])⟩
  | 1, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?]
  | 2, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨[a], mo, hR, List.nodup_singleton a, List.mem_singleton_self a, rfl, .inr ⟨mo', ?_⟩⟩
    simp [arrivalsIn, Event.bump?]
  | 3, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?]
  | k + 4, hk => simp at hk

theorem roster_ctaBar (P : Params) (r : Fin 2) :
    launchRoster (comp P) (ctaBar r) = some [cta r 0] := by
  fin_cases r <;> simp [launchRoster, gridBar, ctaBar, comp]

/-- The emissions of CTA 0's component prefix. -/
def emList (r : Fin 2) : List Emission :=
  let bar := fun n => (barEvs r n).map (emitE (cta r 0))
  ([pubE r 0, pubS r 0, pubE r 1, pubS r 1, conE r 0, conS r 0, conE r 1, conS r 1] ++ bar 1) ++
  ([pubE r 0, pubS r 0, pubE r 1, pubS r 1, conE r 0, conS r 0, conE r 1, conS r 1] ++ bar 2)

theorem flat_cta0 (P : Params) (r : Fin 2) : flat ((comp P).cta0 r) = emList r := by
  simp [flat, comp, k11, emList, Step.emits, ev, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem mem_cta0 {P : Params} {r : Fin 2} {st : Step} (h : st ∈ (comp P).cta0 r) :
    (st.seg = idleSeg (cta r 0) ∨ st.seg = exchSeg P r) ∧
    ((∃ t, st.head = pubE r t ∧ st.tail = [pubS r t]) ∨ (∃ t, st.head = conE r t ∧ st.tail = [conS r t]) ∨
      (∃ e ∈ barEvs r 1 ++ barEvs r 2, st.head = emitE (cta r 0) e ∧ st.tail = [])) := by
  simp only [comp, k11, List.mem_append, List.mem_cons, List.mem_map, List.not_mem_nil, or_false] at h
  rcases h with ((h | h | h | h) | ⟨e, he, rfl⟩) | ((h | h | h | h) | ⟨e, he, rfl⟩) <;> (try subst h)
  · exact ⟨.inl rfl, .inl ⟨0, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inl ⟨1, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨0, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨1, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inr ⟨e, List.mem_append_left _ he, rfl, rfl⟩)⟩
  · exact ⟨.inr rfl, .inl ⟨0, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inl ⟨1, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨0, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨1, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inr ⟨e, List.mem_append_right _ he, rfl, rfl⟩)⟩

theorem barEvs_cases {r : Fin 2} {n : Nat} {e : Event} (h : e ∈ barEvs r n) :
    e = .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩ ∨
      e = .wait (ctaBar r) .ge (n * 1) (.atomic .cta .acquire) := by
  simpa [barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events, ctaBar] using h

theorem evsOf_filter (P : Params) (r : Fin 2) :
    (evsOf ((comp P).cta0 r)).filter isBarEv =
      [.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩, .wait (ctaBar r) .ge (1 * 1) (.atomic .cta .acquire),
       .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩, .wait (ctaBar r) .ge (2 * 1) (.atomic .cta .acquire)] := by
  rw [evsOf, flat_cta0]
  simp [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events, pubE, pubS,
    conE, conS, emitE, isBarEv, isBarC, Event.bump?, ctaBar]

theorem comp_sound (P : Params) : (comp P).Sound where
  cta0 r st hst := by
    obtain ⟨hseg, hg⟩ := mem_cta0 hst
    refine ⟨?_, ?_, ?_, ?_⟩
    · rcases hseg with h | h <;> rw [h]
      · exact idleSeg_footprintSound _
      · exact exchSeg_sound P r
    · rcases hseg with h | h <;> rw [h] <;> rfl
    · rcases hg with ⟨t, h1, h2⟩ | ⟨t, h1, h2⟩ | ⟨e, -, h1, h2⟩
      · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
      · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
      · exact .inl h2
    · intro x hx
      simp only [Step.emits, List.mem_cons] at hx
      rcases hg with ⟨t, h1, h2⟩ | ⟨t, h1, h2⟩ | ⟨e, he, h1, h2⟩
      · rw [h1, h2] at hx
        rcases hx with rfl | hx
        · refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [pubE, emitE]⟩ <;>
            simp [pubE, emitE, Touches, Event.bump?, gridBar]
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [pubS, emitE]⟩ <;>
            simp [pubS, emitE, Touches, Event.bump?, gridBar]
      · rw [h1, h2] at hx
        rcases hx with rfl | hx
        · refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [conE, emitE]⟩ <;>
            simp [conE, emitE, Touches, Event.bump?, gridBar]
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [conS, emitE]⟩ <;>
            simp [conS, emitE, Touches, Event.bump?, gridBar]
      · rw [h1, h2] at hx
        simp only [List.not_mem_nil, or_false] at hx; subst hx
        have he' : e ∈ barEvs r 1 ∨ e ∈ barEvs r 2 := by simpa using he
        rcases he' with he' | he' <;> rcases barEvs_cases he' with rfl | rfl <;>
          refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [emitE]⟩ <;>
          simp [emitE, Touches, Event.bump?, gridBar, ctaBar]
  cta0Barriers r := by
    apply barrierOk_of_filter
    rw [evsOf_filter]
    exact ctaSkel_ok (roster_ctaBar P r)
  cta0Last r := ⟨scanSeg_sound P r, rfl⟩
  lanes _ _ _ h := by simp [comp] at h

theorem comp_structural (P : Params) : (comp P).Structural where
  sound := comp_sound P
  lanesNoTransfer _ _ _ h := by simp [comp] at h

/-! ## 4. Component occurrences and `writesIn` -/

section runs
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem comp_lane {a : Agent} (h : ctaOf a = none) : plan P (comp P) a = none := by
  rw [plan_lane h]; rfl

theorem len_emList (r : Fin 2) : (emList r).length = 20 := by
  simp [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem len_cta0 (r : Fin 2) : ((comp P).cta0 r).length = 12 := by
  simp [comp, k11, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem flat_pre_len (r : Fin 2) : (flat (pre (comp P) r 0)).length = 20 := by
  simp [pre, flat_cta0, len_emList]

/-- Once CTA 0 has issued more than its component emissions, its first grid arrival is in the
history. -/
theorem first_of_long {m : Meta} (hm : m.Sound) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin 2} {n : Nat}
    (hlen : (flat (pre m r 0)).length < (progEmits (f.history.take n) (cta r 0)).length) :
    ∃ j < n, FirstArrival f.history r j := by
  have inv := plan_inv (plan_ok P m hm) run
  have hp : progEmits (f.history.take n) (cta r 0) <+: flat (ctaSteps P m r 0) :=
    (progEmits_take_prefix _ _ _).trans (progEmits_prefix_flat inv (plan_cta P m r 0))
  obtain ⟨w0, hw0, hw0e⟩ := issued_of_lt (h := f.history) (a := cta r 0) (i := n) hlen
  have h0 := (flat_base P m r 0).1
  rw [List.getElem?_eq_some_iff] at h0
  obtain ⟨hl0, he'⟩ := h0
  have hx : (progEmits (f.history.take n) (cta r 0))[(flat (pre m r 0)).length] =
      emitE (cta r 0) (.bump (gridArrive r)) := by
    rw [hp.getElem hlen]; exact he'
  rw [hx] at hw0e
  have hQ : ∃ j, (f.history[j]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) :=
    ⟨w0, by simp [hw0e, Occurrence.event?, emitE]⟩
  exact ⟨Nat.find hQ, lt_of_le_of_lt (Nat.find_min' hQ (by simp [hw0e, Occurrence.event?, emitE])) hw0,
    Nat.find_spec hQ, fun i hi => Nat.find_min hQ hi⟩

theorem flat_take_mono (steps : List Step) {a b : Nat} (hab : a ≤ b) :
    (flat (steps.take a)).length ≤ (flat (steps.take b)).length := by
  have h : steps.take a <+: steps.take b := by
    have := List.take_prefix a (steps.take b)
    rwa [List.take_take, Nat.min_eq_left hab] at this
  exact (h.flatMap Step.emits).length_le

theorem flat_take13 (r : Fin 2) :
    (flat ((pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)).take 13)).length = 21 := by
  simp [pre, comp, k11, mainSteps, flat, Step.emits, ev, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

/-- The segments of CTA 0's component prefix. -/
def CompSeg (P : Params) (r : Fin 2) (sg : Segment) : Prop :=
  sg = idleSeg (cta r 0) ∨ sg = exchSeg P r ∨ sg = scanSeg P r

/-- **Component occurrences.** A component occurrence is a segment of CTA 0's component prefix
(idle, the exchange or the scan) or one of its component emissions. -/
theorem compOcc_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i) :
    ∃ r : Fin 2, (∃ sg σ, CompSeg P r sg ∧ o = .segment (cta r 0) (sg.reads σ) (sg.writes σ)) ∨
      (∃ x ∈ emList r, o = .issued (cta r 0) x) := by
  have hs := comp_sound P
  have inv := plan_inv (plan_ok P (comp P) hs) run
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  have far : ∀ r : Fin 2, (∀ j ≤ i, ¬ FirstArrival f.history r j) → ∀ n, n ≤ i + 1 →
      (progEmits (f.history.take n) (cta r 0)).length ≤ 20 := by
    intro r hno n hn
    by_contra hlt
    obtain ⟨j, hj, hfa⟩ := first_of_long hs run (r := r) (n := n) (by rw [flat_pre_len]; omega)
    exact hno j (by omega) hfa
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, hpc, hpref, hR, hW⟩ := segInv_run (plan_ok P (comp P) hs) run i a R W hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [comp_lane hl] at hpl; cases hpl
    · simp only [Occurrence.owner] at hra; subst hra
      rw [plan_cta] at hpl; cases hpl
      have hle := far r hno i (by omega)
      rw [hpref] at hle
      dsimp only at hle
      have hpc12 : pc ≤ 12 := by
        by_contra hgt
        have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
          (a := 13) (b := pc) (by omega)
        rw [flat_take13] at this; omega
      refine ⟨r, .inl ⟨_, σ, ?_, by rw [hR, hW]⟩⟩
      rcases Nat.lt_or_eq_of_le hpc12 with hlt | rfl
      · have hlt' : pc < (pre (comp P) r 0).length := by simp [pre, len_cta0]; exact hlt
        have hget : (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))[pc]? =
            (pre (comp P) r 0)[pc]? := List.getElem?_append_left hlt'
        obtain ⟨st, hst⟩ : ∃ st, (pre (comp P) r 0)[pc]? = some st :=
          ⟨_, List.getElem?_eq_getElem hlt'⟩
        have hmem : st ∈ (comp P).cta0 r := by
          have := List.mem_of_getElem? hst; simpa [pre] using this
        have hseg : segAt ⟨pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0), writeback P r 0⟩ pc =
            st.seg := by simp [segAt, hget, hst]
        rw [hseg]
        rcases (mem_cta0 hmem).1 with h | h
        · exact .inl h
        · exact .inr (.inl h)
      · right; right
        have hlen : (pre (comp P) r 0).length = 12 := by simp [pre, len_cta0]
        have hget : (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))[12]? =
            (mainSteps P r 0 (first (comp P) r 0))[0]? := by
          rw [List.getElem?_append_right (by omega), hlen]
        simp only [segAt, hget]
        simp [mainSteps, first, comp]
  | issued b x =>
    have hxb := owner_issued inv hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [hxb] at hl
      obtain ⟨pl, hpl, -⟩ := issued_mem_flat inv hi
      rw [comp_lane hl] at hpl; cases hpl
    · simp only [Occurrence.owner] at hra; rw [hxb] at hra; subst hra
      have hat := issued_at inv (plan_cta P (comp P) r 0) hi
      have hle := far r hno (i + 1) le_rfl
      rw [progEmits_issued hi, List.length_append, List.length_singleton] at hle
      refine ⟨r, .inr ⟨x, ?_, rfl⟩⟩
      have hflat : flat (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)) =
          flat (pre (comp P) r 0) ++ flat (mainSteps P r 0 (first (comp P) r 0)) := by simp [flat]
      rw [hflat, List.getElem?_append_left (by rw [flat_pre_len]; omega)] at hat
      have := List.mem_of_getElem? hat
      simpa [pre, flat_cta0] using this
  | delivered a t st =>
    obtain ⟨hlt, hev⟩ := (StartInv.run run).deliv i a t st hi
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
        obtain ⟨pl, hpl, -⟩ := issued_mem_flat inv ho2
        rw [comp_lane hl] at hpl; cases hpl
      · simp only [Occurrence.owner] at hra; subst hra
        have hat := issued_at inv (plan_cta P (comp P) r 0) ho2
        have h2 := initiate_after_wait hs hat he2.2
        have hle := far r hno (st + 1) (by omega)
        rw [progEmits_issued ho2, List.length_append, List.length_singleton] at hle
        rw [flat_pre_len] at h2
        omega

theorem metaCell_flag (d s : Fin 2) : MetaCell (flag d s) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [flag]⟩

/-- What a component occurrence writes. -/
theorem compOcc_writes {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {p : Addr} {k : AccessKind} {mo : Mode} (hacc : o.access p k mo) (hk : k.writes = Bool.true) :
    ∃ r : Fin 2, (∃ σ, o = .segment (cta r 0) ((exchSeg P r).reads σ) ((exchSeg P r).writes σ) ∧ p ∈ exW P r) ∨
      (∃ σ, o = .segment (cta r 0) ((scanSeg P r).reads σ) ((scanSeg P r).writes σ) ∧ p ∈ scanW P r) ∨
      (∃ t : Fin 2, o = .issued (cta r 0) (pubS r t) ∧ p = flag t r ∧ mo = .atomic .sys .release) ∨
      (∃ t : Fin 2, o = .issued (cta r 0) (conS r t) ∧ p = flag r t ∧ mo = .atomic .sys .relaxed) := by
  obtain ⟨r, ⟨sg, σ, hsg, rfl⟩ | ⟨x, hx, rfl⟩⟩ := compOcc_cases run hi hc
  · refine ⟨r, ?_⟩
    have hw : p ∈ sg.writes σ := by
      cases k <;> cases mo <;> simp [Occurrence.access, AccessKind.writes] at hacc hk ⊢ <;> exact hacc
    rcases hsg with rfl | rfl | rfl
    · simp [idleSeg] at hw
    · exact .inl ⟨σ, rfl, hw⟩
    · exact .inr (.inl ⟨σ, rfl, hw⟩)
  · refine ⟨r, .inr (.inr ?_)⟩
    simp only [Occurrence.access] at hacc
    simp only [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [pubE, pubS, conE, conS, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
      (try obtain ⟨rfl, rfl, rfl⟩ := hacc) <;> simp_all [AccessKind.writes]

theorem comp_writesIn {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode) (hi : f.history[i]? = some o)
    (hc : CompOcc f.history i) (hacc : o.access p k mo) (hk : k.writes = Bool.true) : MetaCell p := by
  obtain ⟨r, ⟨σ, -, hp⟩ | ⟨σ, -, hp⟩ | ⟨t, -, rfl, -⟩ | ⟨t, -, rfl, -⟩⟩ := compOcc_writes run hi hc hacc hk
  · obtain ⟨idx, hidx, rfl | rfl⟩ := hp <;>
      exact .inl ⟨_, (P.route.ex_bounds r.isLt hidx).1, rfl, by simp [outSplitsCell, srcOffCell]⟩
  · obtain ⟨k, -, rfl⟩ := hp
    exact .inl ⟨r.val, r.isLt, rfl, by simp [localOffCell]⟩
  · exact metaCell_flag t r
  · exact metaCell_flag r t

end runs

/-! ## 5. The flag words -/

open private deliverMemory bumpMem from VeriTile.Dist.Exec

section pad
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- Publications of rank `s` into `flag d s` so far. -/
noncomputable def pubs (h : History) (s d : Fin 2) : Nat :=
  (progEmits h (cta s 0)).countP (fun x => decide (x = pubS s d))

/-- Consumptions of `flag d s` by rank `d` so far. -/
noncomputable def cons (h : History) (d s : Fin 2) : Nat :=
  (progEmits h (cta d 0)).countP (fun x => decide (x = conS d s))

/-- **The flag words.** Each word holds its publications minus its consumptions, and these
alternate, starting with a publication. -/
structure PadInv (σ : DistState) (h : History) : Prop where
  val : ∀ d s : Fin 2, (σ.cell (flag d s)).readAs .nat = some (pubs h s d - cons h d s)
  lo : ∀ d s : Fin 2, cons h d s ≤ pubs h s d
  hi : ∀ d s : Fin 2, pubs h s d ≤ cons h d s + 1

theorem flag_ne {d s d' s' : Fin 2} (h : ¬ (d = d' ∧ s = s')) : flag d s ≠ flag d' s' := by
  intro he; apply h
  simp only [flag, Addr.mk.injEq, Space.global.injEq] at he
  exact ⟨Fin.ext he.1, Fin.ext he.2.2⟩

theorem flag_inj {d s d' s' : Fin 2} (h : flag d s = flag d' s') : d = d' ∧ s = s' := by
  by_contra hne; exact flag_ne hne h

theorem cta0_eq {r r' : Fin 2} : cta r 0 = cta r' 0 ↔ r = r' := by
  constructor
  · intro h; simp only [cta, Agent.cta.injEq, Cta.mk.injEq] at h; exact Fin.ext h.1
  · rintro rfl; rfl

theorem pubS_eq {r t r' t' : Fin 2} : pubS r t = pubS r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [pubS, emitE, Emission.mk.injEq, Event.bump.injEq, Bump.mk.injEq,
      Counter.word.injEq] at h
    have := h.2.1.1
    by_contra hne
    exact flag_ne (fun ⟨a, b⟩ => hne ⟨b, a⟩) this
  · rintro ⟨rfl, rfl⟩; rfl

theorem conS_eq {r t r' t' : Fin 2} : conS r t = conS r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [conS, emitE, Emission.mk.injEq, Event.bump.injEq, Bump.mk.injEq,
      Counter.word.injEq] at h
    by_contra hne
    exact flag_ne hne h.2.1.1
  · rintro ⟨rfl, rfl⟩; rfl

@[simp] theorem pubS_ne_conS (r t r' t' : Fin 2) : (pubS r t = conS r' t') ↔ False := by
  simp [pubS, conS, emitE]
@[simp] theorem conS_ne_pubS (r t r' t' : Fin 2) : (conS r t = pubS r' t') ↔ False := by
  simp [pubS, conS, emitE]
@[simp] theorem pubE_ne_pubS (r t r' t' : Fin 2) : (pubE r t = pubS r' t') ↔ False := by
  simp [pubE, pubS, emitE]
@[simp] theorem pubE_ne_conS (r t r' t' : Fin 2) : (pubE r t = conS r' t') ↔ False := by
  simp [pubE, conS, emitE]
@[simp] theorem conE_ne_pubS (r t r' t' : Fin 2) : (conE r t = pubS r' t') ↔ False := by
  simp [conE, pubS, emitE]
@[simp] theorem conE_ne_conS (r t r' t' : Fin 2) : (conE r t = conS r' t') ↔ False := by
  simp [conE, conS, emitE]

/-- An emission that touches no memory word. -/
def NoPad (x : Emission) : Prop :=
  (∀ b, x.event = .bump b → ∀ p, b.counter ≠ .word p) ∧ (∀ k p m, x.event ≠ .access k p m) ∧
    ∀ p cmp n m, x.event ≠ .wait (.word p) cmp n m

theorem noPad_ne_pubS {x : Emission} (h : NoPad x) (s d : Fin 2) : x ≠ pubS s d := by
  rintro rfl; exact h.1 _ rfl _ rfl
theorem noPad_ne_conS {x : Emission} (h : NoPad x) (s d : Fin 2) : x ≠ conS s d := by
  rintro rfl; exact h.1 _ rfl _ rfl
theorem noPad_ne_conE {x : Emission} (h : NoPad x) (s d : Fin 2) : x ≠ conE s d := by
  rintro rfl; exact h.2.2 _ _ _ _ rfl

theorem fireGroup_noPad {l : Launch Nat} {a : Agent} {s f : Machine} {xs vs}
    (g : FireGroup l a s xs f vs) : (∀ x ∈ xs, NoPad x) →
    f.mem = s.mem ∧ f.history = s.history ++ xs.map (Occurrence.issued a) := by
  induction g with
  | nil => intro; simp
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    intro hx
    obtain ⟨h1, h2⟩ := ih (fun y hy => hx y (List.mem_cons_of_mem _ hy))
    obtain ⟨hb, hacc, -⟩ := hx x (List.mem_cons_self ..)
    have hmem : mem = s.mem := by
      cases fire with
      | load => rfl
      | store a p m v => exact absurd rfl (hacc _ _ _)
      | update => exact absurd rfl (hacc _ _ _)
      | fence => rfl
      | wait => rfl
      | bump a b old _ =>
        have := hb b rfl
        unfold bumpMem; split
        · rename_i p hp; exact absurd hp (this p)
        · rfl
      | discardAdd a p n m old _ => exact absurd rfl (hb _ rfl p)
      | initiate => rfl
    exact ⟨h1.trans hmem, by rw [h2]; simp⟩

theorem fireGroup_cas {l : Launch Nat} {a : Agent} {s f : Machine} {vs} {a' : Agent} {p : Addr}
    {e v : Nat} {mo mo' : Mode}
    (g : FireGroup l a s [⟨a', .wait (.word p) .eq e mo, .noValue⟩,
      ⟨a', .bump ⟨.word p, .set, v, mo'⟩, .noValue⟩] f vs) :
    (s.mem.cell p).readAs .nat = some e ∧ f.mem = l.cells.put s.mem p (.of .nat v) ∧
      f.history = s.history ++ [.issued a ⟨a', .wait (.word p) .eq e mo, .noValue⟩,
        .issued a ⟨a', .bump ⟨.word p, .set, v, mo'⟩, .noValue⟩] := by
  cases g with
  | cons _ _ _ f1 rest =>
    cases rest with
    | cons _ _ _ f2 rest2 =>
      cases rest2
      cases f1 with
      | wait _ _ _ _ _ old read en =>
        cases f2 with
        | bump _ _ old' _ =>
          refine ⟨?_, ?_, by simp⟩
          · simp only [Cmp.holds] at en; subst en; exact read
          · simp [bumpMem, SignalOp.apply]

theorem foldl_put_other (L : List (Addr × MemCell)) (σ : DistState) (q : Addr)
    (h : ∀ x ∈ L, x.1 ≠ q) :
    (L.foldl (fun acc (x : Addr × MemCell) => w.put acc x.1 x.2) σ).cell q = σ.cell q := by
  induction L generalizing σ with
  | nil => rfl
  | cons x L ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun y hy => h y (List.mem_cons_of_mem _ hy)),
      w.read_other _ _ _ _ (fun he => h x (List.mem_cons_self ..) he.symm)]

theorem countP_step {h h' : History} {a : Agent} {xs : List Emission}
    (he : ∀ b, progEmits h' b = progEmits h b ++ if a = b then xs else []) (b : Agent)
    (q : Emission → Bool) :
    (progEmits h' b).countP q = (progEmits h b).countP q + if a = b then xs.countP q else 0 := by
  rw [he]; split <;> simp [List.countP_append]

/-- The segments of the launch write only `out_splits`, `source_offset` and
`local_split_offset`. -/
theorem seg_writes (a : Agent) (k : Nat) (σ : DistState) {p : Addr}
    (hp : p ∈ (((d2Launch P (comp P) reach w).program a).segment k).writes σ) :
    p.region = "out_splits" ∨ p.region = "source_offset" ∨ p.region = "local_split_offset" := by
  cases ha : ctaOf a with
  | none => rw [seg_eq, comp_lane ha] at hp; simp [idleSeg] at hp
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    by_cases hk : k < (pre (comp P) r pid).length
    · have hpid : pid = 0 := by by_contra h; simp [pre, h] at hk
      subst hpid
      rw [seg_eq, plan_cta] at hp; dsimp only at hp
      rw [List.getElem?_append_left hk] at hp
      obtain ⟨st, hst⟩ : ∃ st, (pre (comp P) r 0)[k]? = some st := ⟨_, List.getElem?_eq_getElem hk⟩
      rw [hst] at hp; dsimp only at hp
      have hmem : st ∈ (comp P).cta0 r := by simpa [pre] using List.mem_of_getElem? hst
      rcases (mem_cta0 hmem).1 with h | h <;> rw [h] at hp
      · simp [idleSeg] at hp
      · obtain ⟨idx, -, rfl | rfl⟩ := hp <;> simp [outSplitsCell, srcOffCell]
    · push_neg at hk
      by_cases hk0 : k = (pre (comp P) r pid).length ∧ pid = 0
      · obtain ⟨rfl, rfl⟩ := hk0
        rw [seg_eq, plan_cta] at hp; dsimp only at hp
        rw [List.getElem?_append_right le_rfl] at hp
        simp only [Nat.sub_self, mainSteps, List.getElem?_cons_zero, first, if_true] at hp
        obtain ⟨j, -, rfl⟩ := hp; simp [localOffCell]
      · have hf := fixedSeg_at P (comp P) reach w hk (fun he => by
          have : pid ≠ 0 := fun h0 => hk0 ⟨he, h0⟩
          simp [first, this])
        rcases hf with h | ⟨j, h⟩ | h <;> rw [h] at hp
        · simp [idleSeg] at hp
        · simp [readOnlySeg] at hp
        · simp only [writeback, copySeg, Set.mem_setOf_eq] at hp
          obtain ⟨j, -, rfl⟩ := hp; simp [srcOffCell]

theorem flag_not_seg (a : Agent) (k : Nat) (σ : DistState) (d s : Fin 2) :
    flag d s ∉ (((d2Launch P (comp P) reach w).program a).segment k).writes σ := fun hp => by
  rcases seg_writes a k σ hp with h | h | h <;> simp [flag] at h

/-- Every group of the launch: a publication or a consumption CAS group of a CTA 0, or a group
that writes no memory word. -/
theorem group_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {a : Agent} {h : Emission} {t : List Emission} {k} (hpc : f.pc a = some (.waiting h t k)) :
    (∃ r u, a = cta r 0 ∧ h = pubE r u ∧ t = [pubS r u]) ∨
    (∃ r u, a = cta r 0 ∧ h = conE r u ∧ t = [conS r u]) ∨
    (∀ x ∈ h :: t, NoPad x) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have hc := inv.cursor a
  rw [hpc] at hc
  obtain ⟨pl, k, st, hpl, hget, rfl, rfl, -, -⟩ := hc
  cases ha : ctaOf a with
  | none => rw [comp_lane ha] at hpl; cases hpl
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    rw [plan_cta] at hpl; cases hpl
    have hst := List.mem_of_getElem? hget
    rcases List.mem_append.mp hst with hs | hs
    · have hpid : pid = 0 := by by_contra h; simp [pre, h] at hs
      subst hpid
      have hmem : st ∈ (comp P).cta0 r := by simpa [pre] using hs
      rcases (mem_cta0 hmem).2 with ⟨u, hh, ht⟩ | ⟨u, hh, ht⟩ | ⟨e, he, hh, ht⟩
      · exact .inl ⟨r, u, rfl, hh, ht⟩
      · exact .inr (.inl ⟨r, u, rfl, hh, ht⟩)
      · refine .inr (.inr ?_)
        rw [hh, ht]
        intro x hx
        simp only [List.mem_singleton] at hx; subst hx
        have he' : e ∈ barEvs r 1 ∨ e ∈ barEvs r 2 := List.mem_append.mp he
        rcases he' with he' | he' <;> rcases barEvs_cases he' with rfl | rfl <;>
          exact ⟨fun b hb p => by simp [emitE] at hb <;> subst hb <;> simp [ctaBar],
            fun k p m => by simp [emitE], fun p cmp n m => by simp [emitE, ctaBar]⟩
    · obtain ⟨htl, hh⟩ := mainSteps_group P r pid _ hs
      refine .inr (.inr ?_)
      rw [htl]
      intro x hx
      simp only [List.mem_singleton] at hx; subst hx
      rcases hh with h | ⟨n, h⟩ | ⟨j, h⟩ | h <;> rw [h] <;>
        exact ⟨fun b hb p => by simp [emitE] at hb <;> subst hb <;> simp [gridArrive, gridBar],
          fun k p m => by simp [emitE], fun p cmp n m => by simp [emitE, gridBar]⟩

theorem padInv_step {init : DistState} {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    (pi : PadInv s.mem s.history) (mv : step (d2Launch P (comp P) reach w) s c u) :
    PadInv u.mem u.history := by
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    have hsnd := (d2_sound P (comp P) (comp_sound P) reach w).footprints a pc
    have hpe : ∀ b, progEmits (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]) b =
        progEmits s.history b := fun b => by simp [progEmits_append, progEmits]
    refine ⟨fun d t => ?_, fun d t => ?_, fun d t => ?_⟩
    · simp only [pubs, cons, hpe]
      rw [code] at success
      rw [Segment.frame hsnd success (flag_not_seg a pc s.mem d t)]
      exact pi.val d t
    · simp only [pubs, cons, hpe]; exact pi.lo d t
    · simp only [pubs, cons, hpe]; exact pi.hi d t
  | @fire a h t k final values atPC owned events =>
    rcases group_cases run atPC with ⟨r, v, rfl, rfl, rfl⟩ | ⟨r, v, rfl, rfl, rfl⟩ | hno
    · obtain ⟨hread, hmem, hhist⟩ := fireGroup_cas events
      rw [show (d2Launch P (comp P) reach w).cells = w from rfl] at hmem
      have hpe : ∀ b, progEmits final.history b = progEmits s.history b ++
          if cta r 0 = b then [pubE r v, pubS r v] else [] := fun b => by
        rw [hhist, progEmits_append]; split <;> simp_all [progEmits, pubE, pubS, emitE]
      have hp : ∀ x y, pubs final.history x y = pubs s.history x y + if x = r ∧ y = v then 1 else 0 := by
        intro x y
        unfold pubs; rw [countP_step hpe]
        by_cases hx : x = r
        · subst hx; by_cases hy : y = v
          · subst hy; simp
          · simp [hy, pubS_eq, Ne.symm hy]
        · simp [cta0_eq, Ne.symm hx, hx]
      have hc : ∀ x y, cons final.history x y = cons s.history x y := by
        intro x y
        unfold cons; rw [countP_step hpe]
        split <;> simp
      have h0 := pi.val v r
      rw [hread, Option.some.injEq] at h0
      have heq : pubs s.history r v = cons s.history v r := by have := pi.lo v r; omega
      refine ⟨fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · simp only [hp, hc, hmem]
        by_cases hde : e = r ∧ d = v
        · obtain ⟨rfl, rfl⟩ := hde
          rw [w.read_same, if_pos ⟨rfl, rfl⟩, heq, Nat.add_sub_cancel_left, MemCell.readAs_of_same]
        · rw [w.read_other _ _ _ _ (flag_ne (fun ⟨a, b⟩ => hde ⟨b, a⟩)), if_neg hde]
          exact pi.val d e
      · simp only [hp, hc]; have := pi.lo d e; split <;> omega
      · simp only [hp, hc]; have := pi.hi d e
        split
        · rename_i hde; obtain ⟨rfl, rfl⟩ := hde; omega
        · omega
    · obtain ⟨hread, hmem, hhist⟩ := fireGroup_cas events
      rw [show (d2Launch P (comp P) reach w).cells = w from rfl] at hmem
      have hpe : ∀ b, progEmits final.history b = progEmits s.history b ++
          if cta r 0 = b then [conE r v, conS r v] else [] := fun b => by
        rw [hhist, progEmits_append]; split <;> simp_all [progEmits, conE, conS, emitE]
      have hc : ∀ x y, cons final.history x y = cons s.history x y + if x = r ∧ y = v then 1 else 0 := by
        intro x y
        unfold cons; rw [countP_step hpe]
        by_cases hx : x = r
        · subst hx; by_cases hy : y = v
          · subst hy; simp
          · simp [hy, conS_eq, Ne.symm hy]
        · simp [cta0_eq, Ne.symm hx, hx]
      have hp : ∀ x y, pubs final.history x y = pubs s.history x y := by
        intro x y
        unfold pubs; rw [countP_step hpe]
        split <;> simp
      have h0 := pi.val r v
      rw [hread, Option.some.injEq] at h0
      have heq : pubs s.history v r = cons s.history r v + 1 := by have := pi.lo r v; omega
      refine ⟨fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · simp only [hp, hc, hmem]
        by_cases hde : d = r ∧ e = v
        · obtain ⟨rfl, rfl⟩ := hde
          rw [w.read_same, if_pos ⟨rfl, rfl⟩, heq, Nat.sub_self, MemCell.readAs_of_same]
        · rw [w.read_other _ _ _ _ (flag_ne hde), if_neg hde]
          exact pi.val d e
      · simp only [hp, hc]; have := pi.lo d e
        split
        · rename_i hde; obtain ⟨rfl, rfl⟩ := hde; omega
        · omega
      · simp only [hp, hc]; have := pi.hi d e; split <;> omega
    · obtain ⟨hmem, hhist⟩ := fireGroup_noPad events hno
      have hpe : ∀ b, progEmits final.history b = progEmits s.history b ++
          if a = b then h :: t else [] := fun b => by
        rw [hhist, progEmits_append]; split <;> simp_all [progEmits]
      have hp : ∀ x y, pubs final.history x y = pubs s.history x y := fun x y => by
        unfold pubs; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          exact fun z hz => noPad_ne_pubS (hno z hz) x y
        · rfl
      have hc : ∀ x y, cons final.history x y = cons s.history x y := fun x y => by
        unfold cons; rw [countP_step hpe]; split
        · simp only [Nat.add_eq_left, List.countP_eq_zero, decide_eq_true_eq]
          exact fun z hz => noPad_ne_conS (hno z hz) x y
        · rfl
      refine ⟨fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
      · simp only [hp, hc, hmem]; exact pi.val d e
      · simp only [hp, hc]; exact pi.lo d e
      · simp only [hp, hc]; exact pi.hi d e
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hpe : ∀ x, progEmits (s.history ++ [.delivered o.owner o.transfer o.start]) x =
        progEmits s.history x := fun x => by simp [progEmits_append, progEmits]
    obtain ⟨r, pid, j, x, -, -, htr, -, -⟩ :=
      pending_classify (comp_structural P) run (o := o) (by rw [outstanding]; simp)
    rw [htr] at bound
    simp only [getT, Option.some.injEq] at bound
    subst bound
    refine ⟨fun d e => ?_, fun d e => ?_, fun d e => ?_⟩
    · simp only [pubs, cons, hpe]
      simp only [deliverMemory, bumpMem]
      rw [foldl_put_other]
      · exact pi.val d e
      · intro y hy
        have := (List.of_mem_zip hy).1
        rw [htr] at this
        simp only [getT, List.mem_map, List.mem_range] at this
        obtain ⟨i, -, hi⟩ := this
        rw [← hi]; simp [recvCell, flag]
    · simp only [pubs, cons, hpe]; exact pi.lo d e
    · simp only [pubs, cons, hpe]; exact pi.hi d e

theorem padInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f) :
    PadInv f.mem f.history := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (comp P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched0 s →
      PadInv s.mem s.history → PadInv u.mem u.history := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih => exact fun r0 h => ih (run_snoc r0 first) (padInv_step r0 h first)
  refine go run (.nil _) ⟨fun d e => ?_, fun d e => ?_, fun d e => ?_⟩ <;>
    simp only [pubs, cons, Launch.initial, progEmits, List.filterMap_nil, List.countP_nil] <;>
    try omega
  exact hpre.2.1 d e.val

end pad

/-! ## 6. `noFault` -/

section noFault
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

-- The next three lemmas repeat private helpers of `FixedPart`.
private theorem noFence_of' {s : Machine} {x : Emission}
    (h : ∀ b, x.event = .bump b → (∀ p, b.counter ≠ .word p) ∧
      ∀ n o, b ≠ ⟨.rendezvous n, .add, 1, .shmem o⟩) : ¬ PendingFence s x := by
  rintro (⟨_, _, _, _, b, p, _, -, -, -, -, heb, hbc, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
  · exact (h b heb).1 p hbc
  · exact (h _ heb).2 n o rfl

private theorem step_single' {l : Launch Nat} {s : Config Nat} {a : Agent} {x : Emission} {k}
    (atPC : s.pc a = some (.waiting x [] k)) (own : x.actor = a)
    (acc : x.event.AccessibleBy l.symm x.actor)
    (avail : ∀ kd p mo, (kd, p, mo) ∈ x.event.accesses → ¬ InFlight s.trace p)
    (ord : ¬ PendingFence s.toMachine x) {mem pending v}
    (fire : Fire l s.toMachine x mem pending v) : ∃ next, step l s (.agent a) next :=
  ⟨_, step.fire atPC (by simp [own, within_refl]) (.cons acc avail ord fire (.nil _))⟩

private theorem wait_fires_or_blocked' {l : Launch Nat} {s : Config Nat} {a : Agent} {c : Counter}
    {n : Nat} {mo : Mode} {k} (hc : ∀ p, c ≠ .word p)
    (atPC : s.pc a = some (.waiting ⟨a, .wait c .ge n mo, .noValue⟩ [] k)) :
    (∃ next, step l s (.agent a) next) ∨
      BlockedGroup l a s.toMachine [⟨a, .wait c .ge n mo, .noValue⟩] := by
  have hacc : (Event.wait c .ge n mo).accesses = [] := by
    cases c with
    | word p => exact absurd rfl (hc p)
    | _ => rfl
  have hread : s.toMachine.count? l.initialCount c = some (Counter.value l.initialCount s.trace c) := by
    cases c with
    | word p => exact absurd rfl (hc p)
    | _ => rfl
  have nofence : ¬ PendingFence s.toMachine ⟨a, .wait c .ge n mo, .noValue⟩ := by
    rintro (⟨_, _, _, _, _, _, _, -, -, -, -, he, -⟩ | ⟨⟨_, _, he⟩, -⟩) <;> cases he
  by_cases hge : n ≤ Counter.value l.initialCount s.trace c
  · exact .inl (step_single' atPC rfl (by intro _ _ _ h; simp [hacc] at h)
      (by intro _ _ _ h; simp [hacc] at h) nofence (.wait a c .ge n mo _ hread hge))
  · exact .inr ⟨[], _, [], s.toMachine, [], rfl, .nil _,
      by intro _ _ _ h; simp [hacc] at h, by intro _ _ _ h; simp [hacc] at h,
      .inr ⟨c, .ge, n, mo, _, rfl, rfl, hread, hge⟩⟩

theorem inFlight_snoc_wait {tr : Trace} {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode}
    {p : Addr} (h : ¬ InFlight tr p) : ¬ InFlight (tr ++ [(a, .wait c cmp n m)]) p := by
  rintro ⟨t, ht, hp⟩
  exact h ⟨t, by simpa [Transfer.pending, List.countP_append] using ht, hp⟩

/-- A CAS group (wait `eq`, then set) whose word holds the expected number fires. -/
theorem cas_fires {l : Launch Nat} {s : Config Nat} {a : Agent} {p : Addr} {e v : Nat}
    {mo mo' : Mode} {k}
    (hpc : s.pc a = some (.waiting ⟨a, .wait (.word p) .eq e mo, .noValue⟩
      [⟨a, .bump ⟨.word p, .set, v, mo'⟩, .noValue⟩] k))
    (acc : AccessibleAt l.symm a p) (avail : ¬ InFlight s.trace p) (hmo : ∀ o, mo' ≠ .shmem o)
    (hread : (s.mem.cell p).readAs .nat = some e) : ∃ next, step l s (.agent a) next := by
  have acc1 : (Event.wait (.word p) .eq e mo).AccessibleBy l.symm a := by
    intro _ _ _ h; simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact acc
  have av1 : ∀ kd q m, (kd, q, m) ∈ (Event.wait (.word p) .eq e mo).accesses → ¬ InFlight s.trace q := by
    intro _ _ _ h; simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact avail
  have nf1 : ¬ PendingFence s.toMachine ⟨a, .wait (.word p) .eq e mo, .noValue⟩ :=
    noFence_of' (fun b hb => by cases hb)
  have hcount : s.toMachine.count? l.initialCount (.word p) = some e := hread
  refine ⟨_, step.fire hpc (by simp [within_refl])
    (.cons acc1 av1 nf1 (.wait a (.word p) .eq e mo e hcount rfl)
      (.cons ?_ ?_ ?_ (.bump a _ 0 (fun h => by cases h)) (.nil _)))⟩
  · intro _ _ _ h; simp [Event.accesses, Bump.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact acc
  · intro _ _ _ h; simp [Event.accesses, Bump.accesses] at h; obtain ⟨-, hq, -⟩ := h; rw [hq]
    have htr : Machine.trace ⟨s.mem, s.history ++ [.issued a ⟨a, .wait (.word p) .eq e mo, .noValue⟩],
        s.pending⟩ = s.trace ++ [(a, .wait (.word p) .eq e mo)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr]; exact inFlight_snoc_wait avail
  · rintro (⟨_, _, _, _, b, q, _, -, -, -, -, heb, -, ⟨o, hmo'⟩, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
    · simp only [Event.bump.injEq] at heb; subst heb; exact hmo o hmo'
    · simp at heb

/-- A CAS group (wait `eq`, then set) on a word that reads as a number fires or is blocked. -/
theorem cas_fires_or_blocked {l : Launch Nat} {s : Config Nat} {a : Agent} {p : Addr} {e v : Nat}
    {mo mo' : Mode} {k}
    (hpc : s.pc a = some (.waiting ⟨a, .wait (.word p) .eq e mo, .noValue⟩
      [⟨a, .bump ⟨.word p, .set, v, mo'⟩, .noValue⟩] k))
    (acc : AccessibleAt l.symm a p) (avail : ¬ InFlight s.trace p) (hmo : ∀ o, mo' ≠ .shmem o)
    {old : Nat} (hread : (s.mem.cell p).readAs .nat = some old) :
    (∃ next, step l s (.agent a) next) ∨
      BlockedGroup l a s.toMachine [⟨a, .wait (.word p) .eq e mo, .noValue⟩,
        ⟨a, .bump ⟨.word p, .set, v, mo'⟩, .noValue⟩] := by
  have acc1 : (Event.wait (.word p) .eq e mo).AccessibleBy l.symm a := by
    intro _ _ _ h; simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact acc
  have av1 : ∀ kd q m, (kd, q, m) ∈ (Event.wait (.word p) .eq e mo).accesses → ¬ InFlight s.trace q := by
    intro _ _ _ h; simp [Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h; exact avail
  have nf1 : ¬ PendingFence s.toMachine ⟨a, .wait (.word p) .eq e mo, .noValue⟩ :=
    noFence_of' (fun b hb => by cases hb)
  have hcount : s.toMachine.count? l.initialCount (.word p) = some old := hread
  by_cases he : old = e
  · subst he; exact .inl (cas_fires hpc acc avail hmo hread)
  · right
    exact ⟨[], _, [_], s.toMachine, [], rfl, .nil _, acc1, av1,
      .inr ⟨.word p, .eq, e, mo, old, rfl, rfl, hcount, he⟩⟩

theorem flat_take12 (r : Fin 2) :
    (flat ((pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)).take 12)).length = 20 := by
  simp [pre, comp, k11, mainSteps, flat, Step.emits, ev, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

/-- The segment of CTA 0 at a component position. -/
theorem comp_seg_at (r : Fin 2) {k : Nat} (hk : k ≤ 12) :
    ((d2Launch P (comp P) reach w).program (cta r 0)).segment k = idleSeg (cta r 0) ∨
    ((d2Launch P (comp P) reach w).program (cta r 0)).segment k = exchSeg P r ∨
    ((d2Launch P (comp P) reach w).program (cta r 0)).segment k = scanSeg P r := by
  rw [seg_eq, plan_cta]; dsimp only
  have hlen : (pre (comp P) r 0).length = 12 := by simp [pre, len_cta0]
  rcases Nat.lt_or_eq_of_le hk with hlt | rfl
  · rw [List.getElem?_append_left (by omega)]
    obtain ⟨st, hst⟩ : ∃ st, (pre (comp P) r 0)[k]? = some st :=
      ⟨_, List.getElem?_eq_getElem (by omega)⟩
    rw [hst]; dsimp only
    have hmem : st ∈ (comp P).cta0 r := by simpa [pre] using List.mem_of_getElem? hst
    rcases (mem_cta0 hmem).1 with h | h
    · exact .inl h
    · exact .inr (.inl h)
  · rw [List.getElem?_append_right (by omega), hlen]
    simp [mainSteps, first, comp]

theorem comp_seg_steps {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {r : Fin 2} {k : Nat} (hk : k ≤ 12) (hpc : f.pc (cta r 0) = some (.ready k)) :
    ∃ next, step (d2Launch P (comp P) reach w) f (.agent (cta r 0)) next := by
  have hacc : ∀ q : Addr, (∃ d, q.space = .global d) → (q.space = .global r.val ∨ isSymm q.region = Bool.true) →
      q.region ≠ "recv_data" →
      AccessibleAt isSymm (cta r 0) q ∧ ¬ InFlight f.trace q := fun q ⟨d, hd⟩ hs hr =>
    ⟨⟨by rw [hd]; exact accessible_global _ _, by
      rw [hd]; rcases hs with hs | hs
      · rw [hd] at hs; cases hs; exact .inl rfl
      · exact .inr hs⟩, not_inFlight (comp_structural P) run hr⟩
  rcases comp_seg_at (reach := reach) (w := w) r hk with h | h | h
  · exact ⟨_, step.segment hpc h.symm rfl (fun p hp => by simp [idleSeg] at hp) rfl⟩
  · refine ⟨_, step.segment hpc h.symm rfl (fun p hp => ?_) rfl⟩
    simp only [exchSeg, copySeg, Set.mem_union, Set.mem_image] at hp
    rcases hp with ⟨q, -, rfl⟩ | hq
    · refine hacc _ ⟨r.val, rfl⟩ (.inl rfl) ?_
      simp only [exSrc]; split <;> simp
    · obtain ⟨idx, -, rfl | rfl⟩ := hq
      · exact hacc _ ⟨_, rfl⟩ (.inr rfl) (by simp [outSplitsCell])
      · exact hacc _ ⟨_, rfl⟩ (.inr rfl) (by simp [srcOffCell])
  · refine ⟨_, step.segment hpc h.symm rfl (fun p hp => ?_) rfl⟩
    simp only [scanSeg, calcSeg, Set.mem_union, scanR, scanW, Set.mem_setOf_eq] at hp
    rcases hp with ⟨j, -, rfl⟩ | ⟨j, -, rfl⟩
    · exact hacc _ ⟨_, rfl⟩ (.inl rfl) (by simp [outSplitsCell])
    · exact hacc _ ⟨_, rfl⟩ (.inl rfl) (by simp [localOffCell])

theorem comp_noFault {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (a : Agent) (hc : InComponent (comp P) f a) : ¬ FaultyAt (d2Launch P (comp P) reach w) f a := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have pad := padInv_run hpre run
  rintro ⟨cur, hpc, hns, hmatch⟩
  rcases hc with hl | ⟨r, rfl, hm⟩
  · have hc := inv.cursor a
    rw [hpc] at hc
    cases cur <;> simp [comp_lane hl] at hc
  · rw [hpc] at hm
    cases cur with
    | ready k =>
      exact hns (comp_seg_steps run (by simpa [comp, k11, barEvs,
        VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events] using hm) hpc)
    | waiting h t c =>
      have hc := inv.cursor (cta r 0)
      rw [hpc] at hc
      obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpref⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      rw [flat_cta0, len_emList] at hm
      dsimp only at hpref hget
      have hk : k < 12 := by
        by_contra hge
        have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
          (a := 12) (b := k) (by omega)
        rw [flat_take12, ← hpref] at this; omega
      have hst : st ∈ (comp P).cta0 r := by
        rw [List.getElem?_append_left (by simp [pre, len_cta0]; omega)] at hget
        simpa [pre] using List.mem_of_getElem? hget
      have own : ∀ x ∈ st.head :: st.tail, x.actor.within (cta r 0) := by
        rcases (mem_cta0 hst).2 with ⟨u, hh, ht⟩ | ⟨u, hh, ht⟩ | ⟨e, -, hh, ht⟩ <;>
          (rw [hh, ht]; intro x hx; simp only [List.mem_cons,
            List.not_mem_nil, or_false] at hx; rcases hx with rfl | rfl <;> exact within_refl _)
      have hflag : ∀ d s : Fin 2, AccessibleAt (d2Launch P (comp P) reach w).symm (cta r 0) (flag d s) ∧
          ¬ InFlight f.trace (flag d s) := fun d s =>
        ⟨⟨accessible_global _ _, .inr rfl⟩, not_inFlight (comp_structural P) run (by simp [flag])⟩
      rcases (mem_cta0 hst).2 with ⟨u, hh, ht⟩ | ⟨u, hh, ht⟩ | ⟨e, he, hh, ht⟩ <;>
        rw [hh, ht] at hpc hmatch own
      · rcases cas_fires_or_blocked hpc (hflag u r).1 (hflag u r).2 (fun o h => by cases h)
          (pad.val u r) with h | h
        · exact hns h
        · exact hmatch ⟨own, h⟩
      · rcases cas_fires_or_blocked hpc (hflag r u).1 (hflag r u).2 (fun o h => by cases h)
          (pad.val r u) with h | h
        · exact hns h
        · exact hmatch ⟨own, h⟩
      · have he' : e ∈ barEvs r 1 ∨ e ∈ barEvs r 2 := List.mem_append.mp he
        rcases he' with he' | he' <;> rcases barEvs_cases he' with rfl | rfl
        · exact hns (step_single' hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (noFence_of' fun b hb => by simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [ctaBar])
            (.bump _ _ (Counter.value (d2Launch P (comp P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl)))
        · rcases wait_fires_or_blocked' (fun p => by simp [ctaBar]) hpc with h | h
          · exact hns h
          · exact hmatch ⟨own, h⟩
        · exact hns (step_single' hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
            (noFence_of' fun b hb => by simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [ctaBar])
            (.bump _ _ (Counter.value (d2Launch P (comp P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl)))
        · rcases wait_fires_or_blocked' (fun p => by simp [ctaBar]) hpc with h | h
          · exact hns h
          · exact hmatch ⟨own, h⟩

end noFault

/-! ## 7. `progress` -/

/-- Publications of rank `r` into `flag t r` among its first `n` emissions. -/
def PF (t : Fin 2) (n : Nat) : Nat :=
  (if 1 + 2 * t.val < n then 1 else 0) + (if 11 + 2 * t.val < n then 1 else 0)

/-- Consumptions of `flag r t` by rank `r` among its first `n` emissions. -/
def CF (t : Fin 2) (n : Nat) : Nat :=
  (if 5 + 2 * t.val < n then 1 else 0) + (if 15 + 2 * t.val < n then 1 else 0)

/-- **No deadlock of the two K11 calls**, on the emission counts `n0`, `n1` of the two CTA 0s
(capped at 21): if each one has finished its component or waits at a CAS group whose word does
not hold the expected value, both have finished. -/
theorem no_deadlock : ∀ n0 n1 : Fin 22,
    (∀ d s : Fin 2, CF s (if d = 0 then n0.val else n1.val) ≤ PF d (if s = 0 then n0.val else n1.val) ∧
      PF d (if s = 0 then n0.val else n1.val) ≤ CF s (if d = 0 then n0.val else n1.val) + 1) →
    (∀ r : Fin 2, 21 ≤ (if r = 0 then n0.val else n1.val) ∨
      (∃ t : Fin 2, ((if r = 0 then n0.val else n1.val) = 2 * t.val ∨
          (if r = 0 then n0.val else n1.val) = 10 + 2 * t.val) ∧
        PF t (if r = 0 then n0.val else n1.val) - CF r (if t = 0 then n0.val else n1.val) ≠ 0) ∨
      (∃ t : Fin 2, ((if r = 0 then n0.val else n1.val) = 4 + 2 * t.val ∨
          (if r = 0 then n0.val else n1.val) = 14 + 2 * t.val) ∧
        PF r (if t = 0 then n0.val else n1.val) - CF t (if r = 0 then n0.val else n1.val) ≠ 1)) →
    21 ≤ n0.val ∧ 21 ≤ n1.val := by
  decide

section progress
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem PF_min (t : Fin 2) (n : Nat) : PF t (min 21 n) = PF t n := by
  have := t.isLt; unfold PF; split_ifs <;> omega
theorem CF_min (t : Fin 2) (n : Nat) : CF t (min 21 n) = CF t n := by
  have := t.isLt; unfold CF; split_ifs <;> omega

theorem emList_pubS (r t : Fin 2) (n : Nat) :
    ((emList r).take n).countP (fun x => decide (x = pubS r t)) = PF t n := by
  by_cases hn : n < 20
  · fin_cases t <;> interval_cases n <;>
      simp [emList, PF, pubE, pubS, conE, conS, emitE, barEvs, flag,
        VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
  · rw [List.take_of_length_le (by rw [len_emList]; omega),
      show PF t n = 2 by unfold PF; have := t.isLt; split_ifs <;> omega]
    fin_cases t <;>
      simp [emList, pubE, pubS, conE, conS, emitE, barEvs, flag,
        VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem emList_conS (r t : Fin 2) (n : Nat) :
    ((emList r).take n).countP (fun x => decide (x = conS r t)) = CF t n := by
  by_cases hn : n < 20
  · fin_cases t <;> interval_cases n <;>
      simp [emList, CF, pubE, pubS, conE, conS, emitE, barEvs, flag,
        VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
  · rw [List.take_of_length_le (by rw [len_emList]; omega),
      show CF t n = 2 by unfold CF; have := t.isLt; split_ifs <;> omega]
    fin_cases t <;>
      simp [emList, pubE, pubS, conE, conS, emitE, barEvs, flag,
        VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem flat_ctaSteps (r : Fin 2) :
    flat (ctaSteps P (comp P) r 0) = emList r ++ flat (mainSteps P r 0 (scanSeg P r)) := by
  simp [ctaSteps, flat, pre, first, comp, List.flatMap_append, ← flat_cta0 P r]

theorem main_noPad (r : Fin 2) {x : Emission} (hx : x ∈ flat (mainSteps P r 0 (scanSeg P r))) :
    NoPad x := by
  obtain ⟨st, hst, hxst⟩ : ∃ st ∈ mainSteps P r 0 (scanSeg P r), x ∈ st.emits := by
    simpa [flat] using hx
  obtain ⟨htl, hh⟩ := mainSteps_group P r 0 _ hst
  simp only [Step.emits, htl, List.mem_singleton] at hxst; subst hxst
  rcases hh with h | ⟨n, h⟩ | ⟨j, h⟩ | h <;> rw [h] <;>
    exact ⟨fun b hb p => by simp [emitE] at hb <;> subst hb <;> simp [gridArrive, gridBar],
      fun k p m => by simp [emitE], fun p cmp n m => by simp [emitE, gridBar]⟩

/-- The counts of a reachable configuration, by CTA 0's number of emissions. -/
theorem counts {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (r t : Fin 2) :
    pubs f.history r t = PF t (progEmits f.history (cta r 0)).length ∧
      cons f.history r t = CF t (progEmits f.history (cta r 0)).length := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have hp : progEmits f.history (cta r 0) <+: flat (ctaSteps P (comp P) r 0) :=
    progEmits_prefix_flat inv (plan_cta P (comp P) r 0)
  rw [flat_ctaSteps, List.prefix_iff_eq_take] at hp
  have key : ∀ q : Emission → Bool, (∀ x ∈ flat (mainSteps P r 0 (scanSeg P r)), q x = Bool.false) →
      (progEmits f.history (cta r 0)).countP q =
        ((emList r).take (progEmits f.history (cta r 0)).length).countP q := by
    intro q hq
    conv_lhs => rw [hp]
    rw [List.take_append, List.countP_append]
    simp only [Nat.add_eq_left, List.countP_eq_zero]
    intro x hx; rw [hq x (List.mem_of_mem_take hx)]; simp
  refine ⟨?_, ?_⟩
  · unfold pubs
    rw [key _ (fun x hx => by simpa using noPad_ne_pubS (main_noPad r hx) r t), emList_pubS]
  · unfold cons
    rw [key _ (fun x hx => by simpa using noPad_ne_conS (main_noPad r hx) r t), emList_conS]

theorem pub_at {r t : Fin 2} {n : Nat} (h : (emList r)[n]? = some (pubE r t)) :
    n = 2 * t.val ∨ n = 10 + 2 * t.val := by
  have hn : n < 20 := by have := (List.getElem?_eq_some_iff.mp h).1; rwa [len_emList] at this
  fin_cases t <;> interval_cases n <;>
    simp [emList, pubE, pubS, conE, conS, emitE, barEvs, flag,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events] at h ⊢

theorem con_at {r t : Fin 2} {n : Nat} (h : (emList r)[n]? = some (conE r t)) :
    n = 4 + 2 * t.val ∨ n = 14 + 2 * t.val := by
  have hn : n < 20 := by have := (List.getElem?_eq_some_iff.mp h).1; rwa [len_emList] at this
  fin_cases t <;> interval_cases n <;>
    simp [emList, pubE, pubS, conE, conS, emitE, barEvs, flag,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events] at h ⊢

/-- Before its round-`m` wait, the collapsed CTA has made `m` barrier arrivals. -/
theorem barWait_at {r : Fin 2} {m n : Nat} (hm : m = 1 ∨ m = 2)
    (h : (emList r)[n]? = some (emitE (cta r 0) (.wait (ctaBar r) .ge (m * 1) (.atomic .cta .acquire)))) :
    m ≤ (((emList r).take n).map Emission.event).countP
      (fun e => decide (e.bump?.map Bump.counter = some (ctaBar r))) := by
  have hn : n < 20 := by have := (List.getElem?_eq_some_iff.mp h).1; rwa [len_emList] at this
  rcases hm with rfl | rfl <;> interval_cases n <;>
    simp [emList, pubE, pubS, conE, conS, emitE, barEvs, flag, ctaBar, Event.bump?,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events] at h ⊢

-- A private helper of `PlanLaunch`, repeated.
private theorem trace_arrivals' {plan : Agent → Option Plan} {l : Launch Nat} {s : Config Nat}
    (hinv : Inv plan l s) (a : Agent) {c : Counter} (hc : c.IsBarrier) :
    Trace.arrivals s.trace a c = arrivalsIn ((progEmits s.history a).map Emission.event) c := by
  unfold Trace.arrivals Machine.trace progEmits arrivalsIn
  have hown := hinv.owner
  have hdel := hinv.delivered
  clear hinv
  generalize s.history = hist at hown hdel ⊢
  induction hist with
  | nil => rfl
  | cons o os ih =>
    specialize ih (fun o' ho' => hown o' (List.mem_cons_of_mem _ ho'))
      (fun o' ho' => hdel o' (List.mem_cons_of_mem _ ho'))
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a' t st =>
      have hnb : ¬ (a' = a ∧ (Event.complete t).bump?.map Bump.counter = some c) := by
        rintro ⟨_, hb⟩
        simp only [Event.bump?, Option.map_eq_some_iff] at hb
        obtain ⟨b, htb, rfl⟩ := hb
        exact hdel (.delivered a' t st) List.mem_cons_self a' t st b rfl htb hc
      simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
      rw [if_neg (by simpa using hnb)]
      exact ih
    | issued prog e =>
      have heq : e.actor = prog := hown (.issued prog e) List.mem_cons_self prog rfl
      by_cases hp : prog = a
      · subst hp
        simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.map_cons,
          List.countP_cons, heq, true_and]
        exact congrArg (· + _) ih
      · simp only [List.filterMap_cons, Occurrence.event?, hp, ↓reduceIte, List.countP_cons, heq,
          false_and, decide_false]
        simpa using ih

/-- The collapsed CTA's barrier counter counts at least its own arrivals. -/
theorem ctaBar_value {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (r : Fin 2) :
    ((progEmits f.history (cta r 0)).map Emission.event).countP
        (fun e => decide (e.bump?.map Bump.counter = some (ctaBar r))) ≤
      Counter.value (d2Launch P (comp P) reach w).initialCount f.trace (ctaBar r) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have hbar : (ctaBar r).IsBarrier := trivial
  rw [value_countP (fun x hx b hb hbc => by
    obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hx
    obtain ⟨members, m, -, -, -, -, hbeq, -⟩ := (inv.rosters pre x post hsplit _ hbar).1 b hb hbc
    subst hbeq; exact ⟨rfl, rfl⟩)]
  have := trace_arrivals' inv (cta r 0) hbar
  unfold arrivalsIn at this
  rw [← this]
  unfold Trace.arrivals
  exact le_trans (List.countP_mono_left (fun x _ hx => by
    simp only [decide_eq_true_eq] at hx ⊢; exact hx.2)) (Nat.le_add_left _ _)

theorem flat_take_succ {steps : List Step} {k : Nat} {st : Step} (h : steps[k]? = some st) :
    flat (steps.take (k + 1)) = flat (steps.take k) ++ st.head :: st.tail := by
  rw [List.take_add_one, h]; simp [flat, List.flatMap_append, Step.emits]

theorem flat_head_at {steps : List Step} {k : Nat} {st : Step} (h : steps[k]? = some st) :
    (flat steps)[(flat (steps.take k)).length]? = some st.head := by
  have hp : flat (steps.take (k + 1)) <+: flat steps := by
    have := (List.take_prefix (k + 1) steps).flatMap Step.emits; exact this
  rw [flat_take_succ h] at hp
  obtain ⟨u, hu⟩ := hp
  rw [← hu, List.append_assoc, List.getElem?_append_right le_rfl, Nat.sub_self]
  simp

/-- A CTA 0 that has not finished its component and cannot step waits at a CAS group whose word
does not hold the expected value. -/
theorem cta0_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (r : Fin 2) (hlen : (progEmits f.history (cta r 0)).length ≤ 20)
    (hns : ¬ ∃ u, step (d2Launch P (comp P) reach w) f (.agent (cta r 0)) u) :
    (∃ t : Fin 2, ((progEmits f.history (cta r 0)).length = 2 * t.val ∨
        (progEmits f.history (cta r 0)).length = 10 + 2 * t.val) ∧
      PF t (progEmits f.history (cta r 0)).length - CF r (progEmits f.history (cta t 0)).length ≠ 0) ∨
    (∃ t : Fin 2, ((progEmits f.history (cta r 0)).length = 4 + 2 * t.val ∨
        (progEmits f.history (cta r 0)).length = 14 + 2 * t.val) ∧
      PF r (progEmits f.history (cta t 0)).length - CF t (progEmits f.history (cta r 0)).length ≠ 1) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have pad := padInv_run hpre run
  have hflag : ∀ d s : Fin 2, AccessibleAt (d2Launch P (comp P) reach w).symm (cta r 0) (flag d s) ∧
      ¬ InFlight f.trace (flag d s) := fun d s =>
    ⟨⟨accessible_global _ _, .inr rfl⟩, not_inFlight (comp_structural P) run (by simp [flag])⟩
  have hc := inv.cursor (cta r 0)
  have hsteps : (flat (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))).length > 20 := by
    have := flat_take13 (P := P) r
    have h2 := ((List.take_prefix 13 (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))).flatMap
      Step.emits).length_le
    simp only [flat] at this ⊢; omega
  cases hpc : f.pc (cta r 0) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_cta] at h0; cases h0
    · rw [plan_cta] at hpl; cases hpl; rw [hpe] at hlen; dsimp only at hlen; omega
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k =>
      obtain ⟨pl, hpl, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have hk : k ≤ 12 := by
        by_contra hgt
        have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
          (a := 13) (b := k) (by omega)
        rw [flat_take13, ← hpe] at this; omega
      exact absurd (comp_seg_steps run hk hpc) hns
    | waiting h t c =>
      obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      dsimp only at hget hpe
      have hk : k ≤ 12 := by
        by_contra hgt
        have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
          (a := 13) (b := k) (by omega)
        rw [flat_take13, ← hpe] at this; omega
      have hlen12 : (pre (comp P) r 0).length = 12 := by simp [pre, len_cta0]
      rcases Nat.lt_or_eq_of_le hk with hk | rfl
      · -- a component group
        have hst : st ∈ (comp P).cta0 r := by
          rw [List.getElem?_append_left (by omega)] at hget
          simpa [pre] using List.mem_of_getElem? hget
        have hn20 : (flat ((pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)).take k)).length < 20 := by
          have h1 := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
            (a := k + 1) (b := 12) (by omega)
          rw [flat_take12, flat_take_succ hget] at h1; simp at h1; omega
        have hat : (emList r)[(progEmits f.history (cta r 0)).length]? = some st.head := by
          have := flat_head_at hget
          change (flat (ctaSteps P (comp P) r 0))[_]? = _ at this
          rw [flat_ctaSteps, ← hpe, List.getElem?_append_left (by rw [len_emList, hpe]; exact hn20)] at this
          exact this
        have hpE : (emList r).take (progEmits f.history (cta r 0)).length = progEmits f.history (cta r 0) := by
          have hp : progEmits f.history (cta r 0) <+: flat (ctaSteps P (comp P) r 0) :=
            progEmits_prefix_flat inv (plan_cta P (comp P) r 0)
          rw [flat_ctaSteps, List.prefix_iff_eq_take] at hp
          conv_rhs => rw [hp]
          rw [List.take_append_of_le_length (by rw [len_emList]; omega)]
        rcases (mem_cta0 hst).2 with ⟨u, hh, ht⟩ | ⟨u, hh, ht⟩ | ⟨e, he, hh, ht⟩ <;>
          rw [hh, ht] at hpc <;> rw [hh] at hat
        · left
          refine ⟨u, pub_at hat, fun hv => hns ?_⟩
          refine cas_fires hpc (hflag u r).1 (hflag u r).2 (fun o h => by cases h) ?_
          rw [pad.val u r, (counts run r u).1, (counts run u r).2, hv]
        · right
          refine ⟨u, con_at hat, fun hv => hns ?_⟩
          refine cas_fires hpc (hflag r u).1 (hflag r u).2 (fun o h => by cases h) ?_
          rw [pad.val r u, (counts run u r).1, (counts run r u).2, hv]
        · exfalso
          have he' : e ∈ barEvs r 1 ∨ e ∈ barEvs r 2 := List.mem_append.mp he
          rcases he' with he' | he' <;> rcases barEvs_cases he' with rfl | rfl
          · exact hns (step_single' hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
              (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
              (noFence_of' fun b hb => by simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [ctaBar])
              (.bump _ _ (Counter.value (d2Launch P (comp P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl)))
          · have h1 := barWait_at (.inl rfl) hat
            rw [hpE] at h1
            exact hns (step_single' hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, ctaBar] at hm)
              (by intro _ _ _ hm; simp [emitE, Event.accesses, ctaBar] at hm)
              (noFence_of' fun b hb => by cases hb)
              (.wait _ _ _ _ _ _ rfl (le_trans h1 (ctaBar_value run r))))
          · exact hns (step_single' hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
              (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, ctaBar] at hm)
              (noFence_of' fun b hb => by simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [ctaBar])
              (.bump _ _ (Counter.value (d2Launch P (comp P) reach w).initialCount f.trace (ctaBar r)) (fun _ => rfl)))
          · have h1 := barWait_at (.inr rfl) hat
            rw [hpE] at h1
            exact hns (step_single' hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, ctaBar] at hm)
              (by intro _ _ _ hm; simp [emitE, Event.accesses, ctaBar] at hm)
              (noFence_of' fun b hb => by cases hb)
              (.wait _ _ _ _ _ _ rfl (le_trans h1 (ctaBar_value run r))))
      · -- the first grid arrival
        exfalso
        rw [List.getElem?_append_right (by omega), hlen12] at hget
        simp only [Nat.sub_self, mainSteps, List.getElem?_cons_zero, Option.some.injEq] at hget
        subst hget
        exact hns (step_single' hpc rfl
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (noFence_of' fun b hb => by
            simp only [emitE, Event.bump.injEq] at hb; subst hb; simp [gridArrive, gridBar])
          (.bump _ _ (Counter.value (d2Launch P (comp P) reach w).initialCount f.trace (gridBar r)) (fun _ => rfl)))

theorem fireGroup_hist {l : Launch Nat} {a : Agent} {s f : Machine} {xs vs}
    (g : FireGroup l a s xs f vs) : f.history = s.history ++ xs.map (Occurrence.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp

/-- The remaining half-steps of the collapsed CTA 0 of rank `r` up to its first grid arrival. -/
noncomputable def muR (f : Config Nat) (r : Fin 2) : Nat :=
  2 * (21 - (progEmits f.history (cta r 0)).length) +
    match f.pc (cta r 0) with
    | some (.ready _) => 1
    | _ => 0

theorem step_mu {init : DistState} {sched : Schedule} {f u : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {r : Fin 2} (hlen : (progEmits f.history (cta r 0)).length ≤ 20)
    (mv : step (d2Launch P (comp P) reach w) f (.agent (cta r 0)) u) :
    muR u 0 + muR u 1 < muR f 0 + muR f 1 := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have key : muR u r < muR f r ∧ ∀ r', r' ≠ r → muR u r' = muR f r' := by
    cases mv with
    | @segment a pc seg mem atPC code owner access success =>
      have hpe : ∀ b, progEmits (f.history ++ [.segment (cta r 0) (seg.reads f.mem) (seg.writes f.mem)]) b =
          progEmits f.history b := fun b => by simp [progEmits]
      have hc := inv.cursor (cta r 0)
      rw [atPC] at hc
      obtain ⟨pl, hpl, -, hpref⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      dsimp only at hpref
      have hk : pc ≤ 12 := by
        by_contra hgt
        have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
          (a := 13) (b := pc) (by omega)
        rw [flat_take13, ← hpref] at this; omega
      have hlt : pc < (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)).length := by
        simp [pre, len_cta0, mainSteps]; omega
      obtain ⟨st, hst⟩ : ∃ st, (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))[pc]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt⟩
      have hnext : (((d2Launch P (comp P) reach w).program (cta r 0)).next pc f.mem).cursor =
          some (.waiting st.head st.tail (fun _ => pc + 1)) := by
        simp only [d2Launch, planLaunch, plan_cta]
        rw [hst]; rfl
      refine ⟨?_, fun r' hr' => ?_⟩
      · simp only [muR, hpe, atPC, Function.update_self, hnext]; omega
      · have hne : cta r' 0 ≠ cta r 0 := fun h => hr' (cta0_eq.mp h)
        simp only [muR, hpe, Function.update_of_ne hne]
    | @fire a h t k final values atPC owned events =>
      have hh := fireGroup_hist events
      have hpe : ∀ b, progEmits final.history b = progEmits f.history b ++
          if cta r 0 = b then h :: t else [] := fun b => by
        rw [hh, progEmits_append]; split <;> simp_all [progEmits]
      refine ⟨?_, fun r' hr' => ?_⟩
      · simp only [muR, hpe, if_true, atPC, Function.update_self, List.length_append, List.length_cons]
        omega
      · have hne : cta r' 0 ≠ cta r 0 := fun h => hr' (cta0_eq.mp h)
        simp only [muR, hpe, if_neg (Ne.symm hne), List.append_nil, Function.update_of_ne hne]
  obtain ⟨h1, h2⟩ := key
  fin_cases r
  · have := h2 1 (by decide); simp only [Fin.zero_eta, Fin.isValue] at h1 this ⊢; omega
  · have := h2 0 (by decide); simp only [Fin.mk_one, Fin.isValue] at h1 this ⊢; omega

theorem compDone_of {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (h : ∀ r : Fin 2, 21 ≤ (progEmits f.history (cta r 0)).length) : CompDone (comp P) f := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  refine ⟨fun a ha => ?_, fun r => ?_⟩
  · have hc := inv.cursor a
    cases hpc : f.pc a with
    | none => rfl
    | some cur => rw [hpc] at hc; cases cur <;> simp [comp_lane ha] at hc
  · rw [flat_cta0, len_emList]; have := h r; omega

theorem exists_comp_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (hnd : ¬ ∀ r : Fin 2, 21 ≤ (progEmits f.history (cta r 0)).length) :
    ∃ r : Fin 2, (progEmits f.history (cta r 0)).length ≤ 20 ∧
      ∃ u, step (d2Launch P (comp P) reach w) f (.agent (cta r 0)) u := by
  by_contra hno
  have pad := padInv_run hpre run
  apply hnd
  let N : Fin 2 → Nat := fun d => min 21 (progEmits f.history (cta d 0)).length
  have hif : ∀ d : Fin 2, (if d = 0 then N 0 else N 1) = N d := by intro d; fin_cases d <;> rfl
  have nd := no_deadlock ⟨N 0, Nat.lt_succ_of_le (Nat.min_le_left _ _)⟩
    ⟨N 1, Nat.lt_succ_of_le (Nat.min_le_left _ _)⟩
  simp only [hif] at nd
  obtain ⟨h0, h1⟩ := nd (fun d s => by
      simp only [N, PF_min, CF_min]
      rw [← (counts run s d).1, ← (counts run d s).2]
      exact ⟨pad.lo d s, pad.hi d s⟩)
    (fun r => by
      by_cases hl : 21 ≤ (progEmits f.history (cta r 0)).length
      · exact .inl (by simp only [N]; omega)
      · have hlen : (progEmits f.history (cta r 0)).length ≤ 20 := by omega
        have hNr : N r = (progEmits f.history (cta r 0)).length := by simp only [N]; omega
        rcases cta0_step hpre run r hlen (fun ⟨u, hu⟩ => hno ⟨r, hlen, u, hu⟩) with
          ⟨t, hpos, hv⟩ | ⟨t, hpos, hv⟩
        · refine .inr (.inl ⟨t, by rw [hNr]; exact hpos, ?_⟩)
          simp only [N, PF_min, CF_min]; exact hv
        · refine .inr (.inr ⟨t, by rw [hNr]; exact hpos, ?_⟩)
          simp only [N, PF_min, CF_min]; exact hv)
  intro r
  fin_cases r
  · simp only [N] at h0; exact (le_min_iff.mp h0).2
  · simp only [N] at h1; exact (le_min_iff.mp h1).2

/-- **`progress`.** From every reachable configuration, the two collapsed CTA 0s can finish their
component: some continuation issues their first grid arrivals. -/
theorem comp_progress {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f) :
    ∃ rest g, Run (d2Launch P (comp P) reach w) f rest g ∧ CompDone (comp P) g := by
  suffices h : ∀ N (sched' : Schedule) (f' : Config Nat),
      Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched' f' →
      muR f' 0 + muR f' 1 ≤ N →
      ∃ rest g, Run (d2Launch P (comp P) reach w) f' rest g ∧ CompDone (comp P) g from
    h _ sched f run le_rfl
  intro N
  induction N with
  | zero =>
    intro sched' f' run' hmu
    by_cases hd : ∀ r : Fin 2, 21 ≤ (progEmits f'.history (cta r 0)).length
    · exact ⟨[], f', .nil _, compDone_of run' hd⟩
    · obtain ⟨r, hl, u, mv⟩ := exists_comp_step hpre run' hd
      have := step_mu run' hl mv; omega
  | succ N ih =>
    intro sched' f' run' hmu
    by_cases hd : ∀ r : Fin 2, 21 ≤ (progEmits f'.history (cta r 0)).length
    · exact ⟨[], f', .nil _, compDone_of run' hd⟩
    · obtain ⟨r, hl, u, mv⟩ := exists_comp_step hpre run' hd
      have := step_mu run' hl mv
      obtain ⟨rest, g, hr, hg⟩ := ih _ u (run_snoc run' mv) (by omega)
      exact ⟨_ :: rest, g, .cons mv hr, hg⟩

end progress

/-! ## 8. Reads-from on the flag words -/

section rf
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem conE_eq {r t r' t' : Fin 2} : conE r t = conE r' t' ↔ r = r' ∧ t = t' := by
  constructor
  · intro h
    simp only [conE, emitE, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at h
    by_contra hne
    exact flag_ne hne h.2.1.1
  · rintro ⟨rfl, rfl⟩; rfl
@[simp] theorem pubE_ne_conE (r t r' t' : Fin 2) : (pubE r t = conE r' t') ↔ False := by
  simp [pubE, conE, emitE]
@[simp] theorem pubS_ne_conE (r t r' t' : Fin 2) : (pubS r t = conE r' t') ↔ False := by
  simp [pubS, conE, emitE]
@[simp] theorem conS_ne_conE (r t r' t' : Fin 2) : (conS r t = conE r' t') ↔ False := by
  simp [conS, conE, emitE]

/-- The history facts behind the reads-from edges: each consumption wait read `1`, and right
after each publication the word held `1`. -/
structure HistInv (h : History) : Prop where
  conFire : ∀ i (d s : Fin 2), h[i]? = some (.issued (cta d 0) (conE d s)) →
    pubs (h.take i) s d = cons (h.take i) d s + 1
  pubDone : ∀ i (d s : Fin 2), h[i]? = some (.issued (cta s 0) (pubS s d)) →
    pubs (h.take (i + 1)) s d = cons (h.take (i + 1)) d s + 1

theorem hist_ext {h new : History} {i : Nat} {o : Occurrence} (hi : (h ++ new)[i]? = some o) :
    (h[i]? = some o ∧ (h ++ new).take i = h.take i ∧ (h ++ new).take (i + 1) = h.take (i + 1)) ∨
      ∃ k, i = h.length + k ∧ new[k]? = some o := by
  by_cases hlt : i < h.length
  · left
    rw [List.getElem?_append_left hlt] at hi
    exact ⟨hi, List.take_append_of_le_length (by omega), List.take_append_of_le_length (by omega)⟩
  · right
    rw [List.getElem?_append_right (by omega)] at hi
    exact ⟨i - h.length, by omega, hi⟩

theorem histInv_step {init : DistState} {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    (pi : PadInv s.mem s.history) (hi : HistInv s.history)
    (mv : step (d2Launch P (comp P) reach w) s c u) : HistInv u.history := by
  have pu := padInv_step run pi mv
  -- the history after the step and what it appends
  obtain ⟨new, hnew, hcases⟩ : ∃ new, u.history = s.history ++ new ∧
      ((∀ o ∈ new, ∀ b x, o ≠ .issued b x) ∨
       (∃ r v, new = [.issued (cta r 0) (pubE r v), .issued (cta r 0) (pubS r v)] ∧
          u.mem = w.put s.mem (flag v r) (.of .nat 1)) ∨
       (∃ r v, new = [.issued (cta r 0) (conE r v), .issued (cta r 0) (conS r v)] ∧
          (s.mem.cell (flag r v)).readAs .nat = some 1) ∨
       (∃ (a : Agent) (xs : List Emission), new = xs.map (Occurrence.issued a) ∧ ∀ x ∈ xs, NoPad x)) := by
    cases mv with
    | segment => exact ⟨_, rfl, .inl (by simp)⟩
    | deliver => exact ⟨_, rfl, .inl (by simp)⟩
    | @fire a h t k final values atPC owned events =>
      rcases group_cases run atPC with ⟨r, v, rfl, rfl, rfl⟩ | ⟨r, v, rfl, rfl, rfl⟩ | hno
      · obtain ⟨-, hmem, hhist⟩ := fireGroup_cas events
        exact ⟨_, hhist, .inr (.inl ⟨r, v, rfl, hmem⟩)⟩
      · obtain ⟨hread, -, hhist⟩ := fireGroup_cas events
        exact ⟨_, hhist, .inr (.inr (.inl ⟨r, v, rfl, hread⟩))⟩
      · obtain ⟨-, hhist⟩ := fireGroup_noPad events hno
        exact ⟨_, hhist, .inr (.inr (.inr ⟨a, _, rfl, hno⟩))⟩
  have hlen : u.history.length = s.history.length + new.length := by rw [hnew]; simp
  refine ⟨fun i d e he => ?_, fun i d e he => ?_⟩
  · rw [hnew] at he ⊢
    rcases hist_ext he with ⟨h1, h2, -⟩ | ⟨k, rfl, hk⟩
    · rw [h2]; exact hi.conFire i d e h1
    · rcases hcases with hn | ⟨r, v, rfl, -⟩ | ⟨r, v, rfl, hread⟩ | ⟨a, xs, rfl, hno⟩
      · exact absurd rfl (hn _ (List.mem_of_getElem? hk) _ _)
      · obtain ⟨hk2, hk⟩ := List.getElem?_eq_some_iff.mp hk
        simp only [List.length_cons, List.length_nil] at hk2
        interval_cases k <;> simp at hk
      · obtain ⟨hk2, hk⟩ := List.getElem?_eq_some_iff.mp hk
        simp only [List.length_cons, List.length_nil] at hk2
        interval_cases k
        · simp only [List.getElem_cons_zero, Occurrence.issued.injEq] at hk
          obtain ⟨h1, h2⟩ := conE_eq.mp hk.2
          subst r; subst v
          rw [Nat.add_zero, show (s.history ++ [Occurrence.issued (cta d 0) (conE d e),
            .issued (cta d 0) (conS d e)]).take s.history.length = s.history by simp]
          have hv := pi.val d e
          rw [hread, Option.some.injEq] at hv
          rw [Nat.add_comm]; exact (Nat.sub_eq_iff_eq_add (pi.lo d e)).mp hv.symm
        · simp at hk
      · simp only [List.getElem?_map, Option.map_eq_some_iff, Occurrence.issued.injEq] at hk
        obtain ⟨x, hx, -, rfl⟩ := hk
        exact absurd rfl (noPad_ne_conE (hno _ (List.mem_of_getElem? hx)) d e)
  · rw [hnew] at he ⊢
    rcases hist_ext he with ⟨h1, -, h3⟩ | ⟨k, rfl, hk⟩
    · rw [h3]; exact hi.pubDone i d e h1
    · rcases hcases with hn | ⟨r, v, rfl, hmem⟩ | ⟨r, v, rfl, -⟩ | ⟨a, xs, rfl, hno⟩
      · exact absurd rfl (hn _ (List.mem_of_getElem? hk) _ _)
      · obtain ⟨hk2, hk⟩ := List.getElem?_eq_some_iff.mp hk
        simp only [List.length_cons, List.length_nil] at hk2
        interval_cases k
        · simp at hk
        · simp only [List.getElem_cons_succ, List.getElem_cons_zero, Occurrence.issued.injEq] at hk
          obtain ⟨h1, h2⟩ := pubS_eq.mp hk.2
          subst r; subst v
          rw [show s.history.length + 1 + 1 = (s.history ++ [Occurrence.issued (cta e 0) (pubE e d),
            .issued (cta e 0) (pubS e d)]).length by simp, List.take_length, ← hnew]
          have hv := pu.val d e
          rw [hmem, w.read_same, MemCell.readAs_of_same, Option.some.injEq] at hv
          rw [Nat.add_comm]; exact (Nat.sub_eq_iff_eq_add (pu.lo d e)).mp hv.symm
      · obtain ⟨hk2, hk⟩ := List.getElem?_eq_some_iff.mp hk
        simp only [List.length_cons, List.length_nil] at hk2
        interval_cases k <;> simp at hk
      · simp only [List.getElem?_map, Option.map_eq_some_iff, Occurrence.issued.injEq] at hk
        obtain ⟨x, hx, -, rfl⟩ := hk
        exact absurd rfl (noPad_ne_pubS (hno _ (List.mem_of_getElem? hx)) e d)

theorem histInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f) :
    HistInv f.history := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (comp P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched0 s →
      HistInv s.history → HistInv u.history := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih =>
      exact fun r0 h => ih (run_snoc r0 first) (histInv_step r0 (padInv_run hpre r0) h first)
  exact go run (.nil _) ⟨fun i d s h => by simp [Launch.initial] at h,
    fun i d s h => by simp [Launch.initial] at h⟩

theorem pubs_mono (h : History) (s d : Fin 2) {a b : Nat} (hab : a ≤ b) :
    pubs (h.take a) s d ≤ pubs (h.take b) s d := by
  unfold pubs
  exact ((List.IsPrefix.filterMap _ (List.take_prefix_take_left hab)).sublist).countP_le

theorem cons_mono (h : History) (d s : Fin 2) {a b : Nat} (hab : a ≤ b) :
    cons (h.take a) d s ≤ cons (h.take b) d s := by
  unfold cons
  exact ((List.IsPrefix.filterMap _ (List.take_prefix_take_left hab)).sublist).countP_le

theorem pubs_at {h : History} {i : Nat} {s d : Fin 2} (hi : h[i]? = some (.issued (cta s 0) (pubS s d))) :
    pubs (h.take (i + 1)) s d = pubs (h.take i) s d + 1 := by
  unfold pubs; rw [progEmits_issued hi]; simp

theorem cons_at {h : History} {i : Nat} {d s : Fin 2} (hi : h[i]? = some (.issued (cta d 0) (conS d s))) :
    cons (h.take (i + 1)) d s = cons (h.take i) d s + 1 := by
  unfold cons; rw [progEmits_issued hi]; simp

/-- Who writes a flag word: its publisher's set and its consumer's set. -/
theorem flag_writer {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) {d s : Fin 2} {kind : AccessKind} {m : Mode}
    (hacc : o.access (flag d s) kind m) (hk : kind.writes = Bool.true) :
    o = .issued (cta s 0) (pubS s d) ∨ o = .issued (cta d 0) (conS d s) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, -, -, -, hW⟩ := segInv_run (plan_ok P (comp P) (comp_sound P)) run i a R W hi
    have hw : flag d s ∈ W := by
      cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hk ⊢ <;> exact hacc
    have hseg : segAt pl pc = ((d2Launch P (comp P) reach w).program a).segment pc := by
      rw [seg_eq, hpl]; rfl
    rw [hW, hseg] at hw
    exact absurd hw (flag_not_seg a pc σ d s)
  | delivered a t st =>
    obtain ⟨r, pid, k, x, -, -, rfl, -⟩ := delivered_classify (comp_structural P) run hi
    rcases complete_access hacc with ⟨-, hq⟩ | ⟨rfl, -⟩
    · simp [getT, recvCell, flag] at hq
    · simp [AccessKind.writes] at hk
  | issued b x =>
    have hxb := owner_issued inv hi
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
    cases hb : ctaOf b with
    | none => rw [comp_lane hb] at hpl; cases hpl
    | some rp =>
      obtain ⟨r, pid⟩ := rp
      obtain rfl := ctaOf_eq_some hb
      rw [plan_cta] at hpl; cases hpl
      simp only [Occurrence.access] at hacc
      rcases List.mem_append.mp (by simpa [flat] using hxf :
          x ∈ flat (pre (comp P) r pid) ++ flat (mainSteps P r pid (first (comp P) r pid))) with hx | hx
      · have hpid : pid = 0 := by by_contra h; simp [pre, h, flat] at hx
        subst hpid
        rw [show pre (comp P) r 0 = (comp P).cta0 r by simp [pre], flat_cta0] at hx
        simp only [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events,
          List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mem_cons,
          List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
            rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp only [pubE, pubS, conE, conS, emitE, Event.accesses, Bump.accesses, SignalOp.kind,
            List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hacc <;>
          obtain ⟨rfl, h1, -⟩ := hacc <;>
          simp only [AccessKind.writes, Bool.false_eq_true] at hk <;>
          obtain ⟨rfl, rfl⟩ := flag_inj h1 <;> simp
      · obtain ⟨-, he⟩ := main_emit hx
        rcases he with he | ⟨c, n, mo, he, hc⟩ | ⟨k, -, he⟩ <;> rw [he] at hacc
        · simp [Event.accesses, Bump.accesses, gridArrive, gridBar] at hacc
        · cases c with
          | word p => exact absurd rfl (hc p)
          | _ => simp [Event.accesses] at hacc
        · simp [Event.accesses, getT] at hacc

end rf

/-! ## 9. Happens-before chains and `before` -/

section hb
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- **Reads-from.** A consumption wait reads the publication that brought its word to `1`. -/
theorem readsFrom_flag {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {d s : Fin 2} {i1 i2 : Nat}
    (h1 : f.history[i1]? = some (.issued (cta s 0) (pubS s d)))
    (h2 : f.history[i2]? = some (.issued (cta d 0) (conE d s)))
    (hm : pubs (f.history.take (i1 + 1)) s d = cons (f.history.take i2) d s + 1) :
    i1 < i2 ∧ ReadsFrom f.history i1 i2 (.word (flag d s)) := by
  have hist := histInv_run hpre run
  have hc2 := hist.conFire i2 d s h2
  have hd1 := hist.pubDone i1 d s h1
  have hp1 := pubs_at h1
  have hlt : i1 < i2 := by
    by_contra hge
    have := pubs_mono f.history s d (show i2 ≤ i1 by omega)
    omega
  refine ⟨hlt, ⟨hlt, fun k x hk1 hk2 hx => ?_, by simp [Counter.IsBarrier]⟩⟩
  simp only [Occurrence.extendsRelease]
  intro kind m hacc hw
  exfalso
  rcases flag_writer run hx hacc hw with rfl | rfl
  · have := pubs_at hx
    have := pubs_mono f.history s d (show i1 + 1 ≤ k by omega)
    have := pubs_mono f.history s d (show k + 1 ≤ i2 by omega)
    omega
  · have := cons_at hx
    have := cons_mono f.history d s (show i1 + 1 ≤ k by omega)
    have := cons_mono f.history d s (show k + 1 ≤ i2 by omega)
    omega

theorem hb_sync {h : History} {q : Addr} {d s : Fin 2} {i1 i2 : Nat}
    (h1 : h[i1]? = some (.issued (cta s 0) (pubS s d)))
    (h2 : h[i2]? = some (.issued (cta d 0) (conE d s)))
    (rf : ReadsFrom h i1 i2 (.word (flag d s))) : HB (d2Launch P (comp P) reach w) h q i1 i2 :=
  SyncEdge.hb_of_readsFrom (rel := (cta s 0, (pubS s d).event)) (acq := (cta d 0, (conE d s).event))
    ⟨_, _, _, rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
    (by simp [h1, Occurrence.event?, pubS, emitE]) (by simp [h2, Occurrence.event?, conE, emitE]) rfl rf

theorem hb_po' {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hij : i < j) (px : x.program? = some a)
    (py : y.program? = some a) : HB (d2Launch P (comp P) reach w) h q i j :=
  .single ⟨x, y, hx, hy, hij, .inl ⟨a, px, py⟩⟩

/-- The emission an agent issues at its `n`-th issue, and its position. -/
theorem nth_issue {h : History} {a : Agent} {n i : Nat} (hn : n < (progEmits (h.take i) a).length) :
    ∃ v < i, ∃ x, h[v]? = some (.issued a x) ∧ (progEmits (h.take i) a)[n]? = some x ∧
      progEmits (h.take v) a = (progEmits (h.take i) a).take n := by
  classical
  have hex : ∃ v, n < (progEmits (h.take v) a).length := ⟨i, hn⟩
  have hv : n < (progEmits (h.take (Nat.find hex)) a).length := Nat.find_spec hex
  have hvi : Nat.find hex ≤ i := Nat.find_min' hex hn
  obtain ⟨v, hveq⟩ : ∃ v, Nat.find hex = v + 1 := by
    rcases Nat.eq_zero_or_pos (Nat.find hex) with h0 | h0
    · rw [h0] at hv; simp [progEmits] at hv
    · exact ⟨Nat.find hex - 1, by omega⟩
  have hw : ¬ n < (progEmits (h.take v) a).length := Nat.find_min hex (by omega)
  rw [hveq] at hv hvi
  rw [progEmits_take_succ] at hv
  cases hvo : h[v]? with
  | none => simp [hvo] at hv; omega
  | some o =>
    cases o with
    | segment => simp [hvo] at hv; omega
    | delivered => simp [hvo] at hv; omega
    | issued b x =>
      by_cases hb : b = a
      · subst hb
        simp only [hvo, if_true, List.length_append, List.length_singleton] at hv
        have hlen : (progEmits (h.take v) b).length = n := by omega
        have hpre : progEmits (h.take v) b ++ [x] <+: progEmits (h.take i) b := by
          rw [← progEmits_issued hvo]
          exact List.IsPrefix.filterMap _ (List.take_prefix_take_left hvi)
        obtain ⟨t, ht⟩ := hpre
        refine ⟨v, by omega, x, hvo, ?_, ?_⟩
        · rw [← ht, List.append_assoc, List.getElem?_append_right (by omega), hlen]; simp
        · rw [← ht, List.append_assoc, List.take_append_of_le_length (by omega), ← hlen]; simp
      · simp [hvo, hb] at hv; omega

theorem low_prefix {L E M : List Emission} (hp : L <+: E ++ M) (hl : E.length ≤ L.length) {n : Nat}
    (hn : n ≤ E.length) : L.take n = E.take n ∧ (n < E.length → L[n]? = E[n]?) := by
  rw [List.prefix_iff_eq_take] at hp
  have hL : L = E ++ M.take (L.length - E.length) := by
    conv_lhs => rw [hp]
    rw [List.take_append, List.take_of_length_le hl]
  constructor
  · rw [hL, List.take_append_of_le_length hn]
  · intro hlt; rw [hL, List.getElem?_append_left hlt]

theorem pe_prefix {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (r : Fin 2) (i : Nat) :
    progEmits (f.history.take i) (cta r 0) <+: emList r ++ flat (mainSteps P r 0 (scanSeg P r)) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have := (progEmits_take_prefix f.history (cta r 0) i).trans (progEmits_prefix_flat inv (plan_cta P (comp P) r 0))
  change _ <+: flat (ctaSteps P (comp P) r 0) at this
  rwa [flat_ctaSteps] at this

/-- The counts in a prefix of the history, by CTA 0's number of emissions there. -/
theorem counts_take {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (r t : Fin 2) (i : Nat) :
    pubs (f.history.take i) r t = PF t (progEmits (f.history.take i) (cta r 0)).length ∧
      cons (f.history.take i) r t = CF t (progEmits (f.history.take i) (cta r 0)).length := by
  have hp := pe_prefix run r i
  rw [List.prefix_iff_eq_take] at hp
  have key : ∀ q : Emission → Bool, (∀ x ∈ flat (mainSteps P r 0 (scanSeg P r)), q x = Bool.false) →
      (progEmits (f.history.take i) (cta r 0)).countP q =
        ((emList r).take (progEmits (f.history.take i) (cta r 0)).length).countP q := by
    intro q hq
    conv_lhs => rw [hp]
    rw [List.take_append, List.countP_append]
    simp only [Nat.add_eq_left, List.countP_eq_zero]
    intro x hx; rw [hq x (List.mem_of_mem_take hx)]; simp
  refine ⟨?_, ?_⟩
  · unfold pubs
    rw [key _ (fun x hx => by simpa using noPad_ne_pubS (main_noPad r hx) r t), emList_pubS]
  · unfold cons
    rw [key _ (fun x hx => by simpa using noPad_ne_conS (main_noPad r hx) r t), emList_conS]

theorem emList_no_grid (r : Fin 2) : ∀ x ∈ emList r, x.event ≠ .bump (gridArrive r) := by
  intro x hx
  simp only [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mem_cons,
    List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [pubE, pubS, conE, conS, emitE, gridArrive, gridBar, ctaBar]

/-- At its first grid arrival, CTA 0 has issued its whole component. -/
theorem first_len {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {r : Fin 2} {j : Nat} (hj : FirstArrival f.history r j) :
    20 ≤ (progEmits (f.history.take j) (cta r 0)).length ∧
      ∃ y, f.history[j]? = some y ∧ y.program? = some (cta r 0) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hj.1
  cases o with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoe
    have hxb := owner_issued inv ho
    have hb : b = cta r 0 := hxb.symm.trans hoe.1
    subst hb
    refine ⟨?_, _, ho, rfl⟩
    have hat := issued_at inv (plan_cta P (comp P) r 0) ho
    change (flat (ctaSteps P (comp P) r 0))[_]? = _ at hat
    rw [flat_ctaSteps] at hat
    by_contra hlt
    rw [List.getElem?_append_left (by rw [len_emList]; omega)] at hat
    exact emList_no_grid r x (List.mem_of_getElem? hat) hoe.2

theorem pubS_at {r t : Fin 2} {n : Nat} (h : (emList r)[n]? = some (pubS r t)) :
    n = 1 + 2 * t.val ∨ n = 11 + 2 * t.val := by
  have hn : n < 20 := by have := (List.getElem?_eq_some_iff.mp h).1; rwa [len_emList] at this
  fin_cases t <;> interval_cases n <;>
    simp [emList, pubE, pubS, conE, conS, emitE, barEvs, flag,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events] at h ⊢

theorem emList_conE (r t : Fin 2) (m : Nat) (hm : m < 2) :
    (emList r)[4 + 2 * t.val + 10 * m]? = some (conE r t) := by
  fin_cases t <;> interval_cases m <;>
    simp [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem emList_pubS_at (r t : Fin 2) (m : Nat) (hm : m < 2) :
    (emList r)[1 + 2 * t.val + 10 * m]? = some (pubS r t) := by
  fin_cases t <;> interval_cases m <;>
    simp [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

/-- The `m`-th consumption of `flag t s` (round `m + 1`) is issued before every position by which
CTA 0 of rank `t` has issued its component. -/
theorem con_before {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {t s : Fin 2} {m : Nat} (hm : m < 2) {jt : Nat}
    (hjt : 20 ≤ (progEmits (f.history.take jt) (cta t 0)).length) :
    ∃ v < jt, f.history[v]? = some (.issued (cta t 0) (conE t s)) ∧
      cons (f.history.take v) t s = m ∧
      (progEmits (f.history.take v) (cta t 0)).length = 4 + 2 * s.val + 10 * m := by
  have hn : 4 + 2 * s.val + 10 * m < 20 := by have := s.isLt; omega
  obtain ⟨v, hv, x, hx, hxn, hpv⟩ := nth_issue (h := f.history) (a := cta t 0) (by omega : 4 + 2 * s.val + 10 * m <
    (progEmits (f.history.take jt) (cta t 0)).length)
  obtain ⟨hlt1, hlt2⟩ := low_prefix (pe_prefix run t jt) (by rw [len_emList]; exact hjt) (n := 4 + 2 * s.val + 10 * m)
    (by rw [len_emList]; omega)
  rw [hlt2 (by rw [len_emList]; exact hn), emList_conE t s m hm, Option.some.injEq] at hxn
  subst hxn
  have hlen : (progEmits (f.history.take v) (cta t 0)).length = 4 + 2 * s.val + 10 * m := by
    rw [hpv, List.length_take]; omega
  refine ⟨v, hv, hx, ?_, hlen⟩
  rw [(counts_take run t s v).2, hlen]
  have := s.isLt; unfold CF; interval_cases m <;> split_ifs <;> omega

/-- **The publication chain.** A publication of rank `r'` into `flag t r'` happens before every
position of rank `t`'s CTA 0 by which it has issued its component. -/
theorem chain_pub {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {r' t : Fin 2} {i : Nat} (hi : f.history[i]? = some (.issued (cta r' 0) (pubS r' t)))
    (hli : (progEmits (f.history.take i) (cta r' 0)).length < 20)
    {jt : Nat} (hjt : 20 ≤ (progEmits (f.history.take jt) (cta t 0)).length)
    {y : Occurrence} (hy : f.history[jt]? = some y) (py : y.program? = some (cta t 0)) (q : Addr) :
    i < jt ∧ HB (d2Launch P (comp P) reach w) f.history q i jt := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  set n := (progEmits (f.history.take i) (cta r' 0)).length with hn
  have hat := issued_at inv (plan_cta P (comp P) r' 0) hi
  change (flat (ctaSteps P (comp P) r' 0))[_]? = _ at hat
  rw [flat_ctaSteps, List.getElem?_append_left (by rw [len_emList]; omega)] at hat
  -- the round of this publication
  obtain ⟨m, hm, hnm⟩ : ∃ m, m < 2 ∧ n = 1 + 2 * t.val + 10 * m := by
    rcases pubS_at hat with h | h
    · exact ⟨0, by omega, by omega⟩
    · exact ⟨1, by omega, by omega⟩
  obtain ⟨v, hv, hvx, hcv, -⟩ := con_before run (s := r') hm hjt
  have hP : pubs (f.history.take (i + 1)) r' t = m + 1 := by
    rw [(counts_take run r' t (i + 1)).1, progEmits_issued hi, List.length_append, List.length_singleton,
      ← hn, hnm]
    have := t.isLt; unfold PF; interval_cases m <;> split_ifs <;> omega
  obtain ⟨hiv, rf⟩ := readsFrom_flag hpre run hi hvx (by rw [hP, hcv])
  exact ⟨by omega, (hb_sync hi hvx rf).trans (hb_po' hvx hy hv rfl py)⟩

end hb

/-! ## 10. Component accesses, `before`, `drfWithin` and `Meta.Behaves` -/

section obl
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem pe_len_mono (h : History) (a : Agent) {x y : Nat} (hxy : x ≤ y) :
    (progEmits (h.take x) a).length ≤ (progEmits (h.take y) a).length :=
  (List.IsPrefix.filterMap _ (List.take_prefix_take_left hxy)).length_le

theorem prefix_get {L A : List Emission} (hp : L <+: A) {n : Nat} (hn : n < L.length) :
    L[n]? = A[n]? := by
  obtain ⟨u, rfl⟩ := hp; rw [List.getElem?_append_left hn]

/-- A component occurrence of CTA 0 comes before its first grid arrival. -/
theorem compOcc_lt {h : History} {i j : Nat} {o : Occurrence} (hi : h[i]? = some o)
    (hc : CompOcc h i) {r : Fin 2} (ho : o.owner = cta r 0) (hj : FirstArrival h r j) : i < j := by
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  rcases hown with hl | ⟨r', hra, hno⟩
  · rw [ho, ctaOf_cta] at hl; cases hl
  · rw [ho, cta0_eq] at hra; subst hra
    by_contra hge; exact hno j (by omega) hj

theorem compOcc_len {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {r : Fin 2} (ho : o.owner = cta r 0) :
    (progEmits (f.history.take (i + 1)) (cta r 0)).length ≤ 20 := by
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  rcases hown with hl | ⟨r', hra, hno⟩
  · rw [ho, ctaOf_cta] at hl; cases hl
  · rw [ho, cta0_eq] at hra; subst hra
    by_contra hlt
    obtain ⟨j, hj, hfa⟩ := first_of_long (comp_sound P) run (r := r) (n := i + 1)
      (by rw [flat_pre_len]; omega)
    exact hno j (by omega) hfa

/-- A segment of CTA 0's component prefix: idle, the exchange after 10 emissions, or the scan
after 20. -/
theorem seg_pos {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {r : Fin 2} {R W : Set Addr} (hi : f.history[i]? = some (.segment (cta r 0) R W))
    (hle : (progEmits (f.history.take i) (cta r 0)).length ≤ 20) :
    (R = ∅ ∧ W = ∅) ∨
      (R = exSrc P r '' exW P r ∧ W = exW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 10) ∨
      (R = scanR P r ∧ W = scanW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 20) := by
  obtain ⟨pl, pc, σ, hpl, -, hpref, hR, hW⟩ :=
    segInv_run (plan_ok P (comp P) (comp_sound P)) run i _ R W hi
  rw [plan_cta] at hpl; cases hpl
  rw [hpref] at hle ⊢
  dsimp only at hle ⊢
  have hpc12 : pc ≤ 12 := by
    by_contra hgt
    have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
      (a := 13) (b := pc) (by omega)
    rw [flat_take13] at this; omega
  subst hR; subst hW
  interval_cases pc <;>
    simp [segAt, pre, comp, k11, mainSteps, first, flat, Step.emits, ev, barEvs,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events, idleSeg, exchSeg, copySeg,
      scanSeg, calcSeg]

/-- **Component accesses.** A flag access of a component emission (atomic, system scope), or a
load or store of the exchange (after 10 emissions) or of the scan (after 20), each with the
regions it touches. -/
theorem compOcc_acc {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {p : Addr} {k : AccessKind} {mo : Mode} (hacc : o.access p k mo) :
    ∃ r : Fin 2, o.program? = some (cta r 0) ∧ o.owner = cta r 0 ∧
      (((∃ x ∈ emList r, o = .issued (cta r 0) x) ∧
          (p.region = "signal_pad" ∨ p.region = "signal_pad") ∧ ∃ sem, mo = .atomic .sys sem) ∨
       (k = .load ∧ p ∈ exSrc P r '' exW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 10 ∧
          (p.region = "in_splits" ∨ p.region = "in_offset")) ∨
       (k = .store ∧ p ∈ exW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 10 ∧
          (p.region = "out_splits" ∨ p.region = "source_offset")) ∨
       (k = .load ∧ p ∈ scanR P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 20 ∧
          (p.region = "out_splits" ∨ p.region = "out_splits")) ∨
       (k = .store ∧ p ∈ scanW P r ∧ (progEmits (f.history.take i) (cta r 0)).length = 20 ∧
          (p.region = "local_split_offset" ∨ p.region = "local_split_offset"))) := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  obtain ⟨r, ⟨sg, σ, -, rfl⟩ | ⟨x, hx, rfl⟩⟩ := compOcc_cases run hi hc
  · refine ⟨r, rfl, rfl, Or.inr ?_⟩
    have hle := compOcc_len run hi hc (r := r) rfl
    have hle' := (pe_len_mono f.history (cta r 0) (Nat.le_succ i)).trans hle
    have rxr : ∀ {q}, q ∈ exSrc P r '' exW P r → q.region = "in_splits" ∨ q.region = "in_offset" := by
      rintro q ⟨q', -, rfl⟩; simp only [exSrc]; split <;> simp
    have rxw : ∀ {q}, q ∈ exW P r → q.region = "out_splits" ∨ q.region = "source_offset" := by
      rintro q ⟨idx, -, rfl | rfl⟩ <;> simp [outSplitsCell, srcOffCell]
    have rsr : ∀ {q}, q ∈ scanR P r → q.region = "out_splits" ∨ q.region = "out_splits" := by
      rintro q ⟨k, -, rfl⟩; simp [outSplitsCell]
    have rsw : ∀ {q}, q ∈ scanW P r → q.region = "local_split_offset" ∨
        q.region = "local_split_offset" := by
      rintro q ⟨k, -, rfl⟩; simp [localOffCell]
    rcases seg_pos run hi hle' with ⟨hR, hW⟩ | ⟨hR, hW, hl⟩ | ⟨hR, hW, hl⟩ <;>
      cases k <;> cases mo <;> simp only [Occurrence.access] at hacc <;>
      (try rw [hR] at hacc) <;> (try rw [hW] at hacc) <;> (try exact absurd hacc (Set.notMem_empty _))
    · exact .inl ⟨rfl, hacc, hl, rxr hacc⟩
    · exact .inr (.inl ⟨rfl, hacc, hl, rxw hacc⟩)
    · exact .inr (.inr (.inl ⟨rfl, hacc, hl, rsr hacc⟩))
    · exact .inr (.inr (.inr ⟨rfl, hacc, hl, rsw hacc⟩))
  · have hxb := owner_issued inv hi
    refine ⟨r, rfl, hxb, Or.inl ⟨⟨x, hx, rfl⟩, ?_⟩⟩
    simp only [Occurrence.access] at hacc
    simp only [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [pubE, pubS, conE, conS, emitE, Event.accesses, Bump.accesses, SignalOp.kind, ctaBar] at hacc <;>
      (try obtain ⟨rfl, rfl, rfl⟩ := hacc) <;> simp [flag]

/-- **The exchange chain.** A program position of rank `r'`'s CTA 0 before its round-2
publication into `flag t r'` happens before every position of rank `t`'s CTA 0 by which it has
issued its component. -/
theorem chain_any {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {r' t : Fin 2} {i : Nat} {x : Occurrence} (hx : f.history[i]? = some x)
    (px : x.program? = some (cta r' 0))
    (hli : (progEmits (f.history.take i) (cta r' 0)).length < 11 + 2 * t.val)
    {jt : Nat} (hjt : 20 ≤ (progEmits (f.history.take jt) (cta t 0)).length)
    {y : Occurrence} (hy : f.history[jt]? = some y) (py : y.program? = some (cta t 0)) (q : Addr) :
    i < jt ∧ HB (d2Launch P (comp P) reach w) f.history q i jt := by
  obtain ⟨v, hv, hvx, hcv, -⟩ := con_before run (s := r') (m := 1) (by omega) hjt
  have hP := (histInv_run hpre run).conFire v t r' hvx
  rw [hcv, (counts_take run r' t v).1] at hP
  have hn : 11 + 2 * t.val < (progEmits (f.history.take v) (cta r' 0)).length := by
    by_contra hge; unfold PF at hP; split_ifs at hP <;> omega
  obtain ⟨i1, hi1, x1, hx1, hx1n, hpi1⟩ := nth_issue hn
  have he := emList_pubS_at r' t 1 (by omega)
  rw [show 1 + 2 * t.val + 10 * 1 = 11 + 2 * t.val by omega] at he
  rw [prefix_get (pe_prefix run r' v) hn,
    List.getElem?_append_left (by rw [len_emList]; have := t.isLt; omega), he,
    Option.some.injEq] at hx1n
  subst hx1n
  have hl1 : (progEmits (f.history.take i1) (cta r' 0)).length = 11 + 2 * t.val := by
    rw [hpi1, List.length_take]; omega
  obtain ⟨-, hb1⟩ := chain_pub hpre run hx1 (by rw [hl1]; have := t.isLt; omega) hjt hy py q
  have hii1 : i < i1 := by
    by_contra hge
    have := pe_len_mono f.history (cta r' 0) (show i1 ≤ i by omega)
    omega
  exact ⟨by omega, (hb_po' hx hx1 hii1 px rfl).trans hb1⟩

theorem comp_before {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode) (hi : f.history[i]? = some o)
    (hc : CompOcc f.history i) (hacc : o.access p k mo) (r : Fin 2) (hsp : p.space = .global r.val)
    (hk : k.writes = Bool.true ∨ p.region = ("recv_data" : RegionName) ∨
      p.region = ("source_offset" : RegionName))
    (j : Nat) (hj : FirstArrival f.history r j) : HB (d2Launch P (comp P) reach w) f.history p i j := by
  obtain ⟨hlj, y, hy, py⟩ := first_len run hj
  obtain ⟨r', hpo, hown, hcase⟩ := compOcc_acc run hi hc hacc
  have po : r' = r → HB (d2Launch P (comp P) reach w) f.history p i j := fun h => by
    subst h; exact hb_po' hi hy (compOcc_lt hi hc hown hj) hpo py
  have hlen := compOcc_len run hi hc hown
  rcases hcase with ⟨⟨x, -, rfl⟩, g, -⟩ | ⟨rfl, -, -, g⟩ | ⟨rfl, -, hl, -⟩ | ⟨rfl, -, -, g⟩ | ⟨rfl, hp, -, -⟩
  · rcases hk with hk | hk | hk
    · obtain ⟨r'', ⟨σ, h1, -⟩ | ⟨σ, h1, -⟩ | ⟨t, h1, rfl, -⟩ | ⟨t, h1, rfl, -⟩⟩ :=
        compOcc_writes run hi hc hacc hk
      · cases h1
      · cases h1
      · simp only [Occurrence.issued.injEq] at h1
        obtain ⟨h1, rfl⟩ := h1
        obtain rfl := cta0_eq.mp h1
        simp only [flag, Space.global.injEq] at hsp
        obtain rfl : t = r := Fin.ext hsp
        rw [progEmits_issued hi, List.length_append, List.length_singleton] at hlen
        exact (chain_pub hpre run hi (by omega) hlj hy py _).2
      · simp only [Occurrence.issued.injEq] at h1
        obtain ⟨h1, rfl⟩ := h1
        obtain rfl := cta0_eq.mp h1
        simp only [flag, Space.global.injEq] at hsp
        exact po (Fin.ext hsp)
    all_goals rcases g with g | g <;> rw [g] at hk <;> simp at hk
  · rcases hk with hk | hk | hk
    · simp [AccessKind.writes] at hk
    all_goals rcases g with g | g <;> rw [g] at hk <;> simp at hk
  · exact (chain_any hpre run hi hpo (by rw [hl]; omega) hlj hy py p).2
  · rcases hk with hk | hk | hk
    · simp [AccessKind.writes] at hk
    all_goals rcases g with g | g <;> rw [g] at hk <;> simp at hk
  · obtain ⟨k, -, rfl⟩ := hp
    simp only [localOffCell, Space.global.injEq] at hsp
    exact po (Fin.ext hsp)

theorem comp_drfWithin {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (i j : Nat) (x y : Occurrence) (p : Addr) (k k' : AccessKind) (mo mo' : Mode) (hij : i < j)
    (hx : f.history[i]? = some x) (hy : f.history[j]? = some y)
    (hci : CompOcc f.history i) (hcj : CompOcc f.history j) (hax : x.access p k mo)
    (hay : y.access p k' mo') (hw : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hna : ¬ Mode.AtomicFor x.owner y.owner mo mo') :
    HB (d2Launch P (comp P) reach w) f.history p i j := by
  obtain ⟨r1, px, -, c1⟩ := compOcc_acc run hx hci hax
  obtain ⟨r2, py, -, c2⟩ := compOcc_acc run hy hcj hay
  by_cases hr : r1 = r2
  · subst hr; exact hb_po' hx hy hij px py
  rcases c1 with ⟨-, g1, s1, rfl⟩ | ⟨rfl, p1, l1, g1⟩ | ⟨rfl, p1, l1, g1⟩ | ⟨rfl, p1, l1, g1⟩ |
      ⟨rfl, p1, l1, g1⟩ <;>
    rcases c2 with ⟨-, g2, s2, rfl⟩ | ⟨rfl, p2, l2, g2⟩ | ⟨rfl, p2, l2, g2⟩ | ⟨rfl, p2, l2, g2⟩ |
      ⟨rfl, p2, l2, g2⟩
  all_goals first
    | (exfalso; apply hna; simp [Mode.AtomicFor, Scope.covers]; done)
    | (exfalso; simp [AccessKind.writes] at hw; done)
    | (exfalso; rcases g1 with g1 | g1 <;> rcases g2 with g2 | g2 <;> rw [g1] at g2 <;>
        simp at g2; done)
    | skip
  -- the exchange of two ranks: each receiver cell has one writer
  · exfalso; apply hr
    obtain ⟨i1, hi1, e1 | e1⟩ := p1 <;> obtain ⟨i2, hi2, e2 | e2⟩ := p2 <;> rw [e1] at e2 <;>
      simp [outSplitsCell, srcOffCell] at e2 <;>
    · obtain ⟨ep, ed⟩ := e2
      have hb1 := P.route.ex_bounds r1.isLt hi1
      have hd := (P.route.recvIdx_decode r1.isLt hb1.2).1
      rw [← P.route.ex_dst] at hd
      have w1 := (P.route.exchange_writes_exactly_once hb1.1 hd).2 r1.val i1 r1.isLt hi1 rfl rfl
      have w2 := (P.route.exchange_writes_exactly_once hb1.1 hd).2 r2.val i2 r2.isLt hi2
        ep.symm ed.symm
      exact Fin.ext (w1.1.trans w2.1.symm)
  -- the exchange of `r1` stores the cell the scan of `r2` loads
  · exact (chain_any hpre run hx px (by rw [l1]; omega) (by omega) hy py p).2
  · exact absurd (chain_any hpre run hy py (by rw [l2]; omega) (by omega) hx px p).1 (by omega)
  -- two scans write different ranks
  · exfalso; apply hr
    obtain ⟨_, -, rfl⟩ := p1
    obtain ⟨_, -, e⟩ := p2
    simp only [localOffCell, Addr.mk.injEq, Space.global.injEq] at e
    exact Fin.ext e.1

/-- **The component under (a′) meets `Meta.Behaves`.** -/
theorem comp_behaves (P : Params) (reach : ShmemReach) (w : CellWrites) :
    (comp P).Behaves P reach w where
  toStructural := comp_structural P
  noFault _ hpre _ _ run := comp_noFault hpre run
  drfWithin _ hpre _ _ run := comp_drfWithin hpre run
  writesIn _ _ _ _ run := comp_writesIn run
  before _ hpre _ _ run := comp_before hpre run
  progress _ hpre _ _ run := comp_progress hpre run

end obl

/-! ## 11. A completed run -/

/-- **Witness.** With the collapsed component, the D2 launch has, from an initial state that
meets `D2Pre`, a completed race-free run, and no reachable configuration faults. -/
theorem comp_completes (P : Params) (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ∃ init, D2Pre P init ∧ Completes (d2Launch P (comp P) reach w) init ∧
      DRF (d2Launch P (comp P) reach w) init ∧
      ∀ sched f, Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f →
        ¬ Fault (d2Launch P (comp P) reach w) f := by
  obtain ⟨init, h⟩ := FixedPartWitness.d2Pre_sat P σ
  exact ⟨init, h, d2_completes (comp_behaves P reach w) init h, d2_drf (comp_behaves P reach w) init h,
    d2_noFault (comp_behaves P reach w) init h⟩

/-- One concrete instance: one expert per rank, `rankInRow = false`, every split `1`, every
offset `0`, NVSHMEM reach `global`. -/
def P1 : Params := ⟨1, Bool.false, fun _ _ => 1, fun _ _ => 0⟩

theorem p1_completes (w : CellWrites) (σ : DistState) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (comp P1) .global w) ((d2Launch P1 (comp P1) .global w).initial init) sched final ∧
      Complete final ∧ ¬ DataRace (d2Launch P1 (comp P1) .global w) final.history := by
  obtain ⟨init, h, ⟨sched, final, hr, hc, hd⟩, -⟩ := comp_completes P1 .global w σ
  exact ⟨init, sched, final, h, hr, hc, hd⟩

/-! ## 12. Must-fail mutations

Two one-line mutations of the component, each refuted by a run of at most one step: the
obligation it breaks fails, so the mutant does not meet `Meta.Behaves`. -/

section mutation
variable {P : Params}

/-- `in_splits[0]` of rank `r`: the kernel's input, not a component cell. -/
def inCell (r : Fin 2) : Addr := ⟨.global r.val, "in_splits", 0⟩

theorem not_metaCell_inCell (r : Fin 2) : ¬ MetaCell (inCell r) := by
  rintro (⟨s, -, -, hreg⟩ | ⟨r', h | h | ⟨t, h⟩ | h | h⟩) <;> simp [inCell] at *

/-- **Mutation 1 (store outside `MetaCell`).** The segment before K11's first publication also
stores `0` into the rank's own `in_splits[0]`. -/
noncomputable def storeSeg (r : Fin 2) : Segment :=
  calcSeg ⟨r.val, [0]⟩ ∅ {inCell r} (fun _ _ => .of .nat 0)

noncomputable def compStore (P : Params) : Meta :=
  { comp P with cta0 := fun r => k11 r (storeSeg r) 1 ++ k11 r (exchSeg P r) 2 }

theorem initial_trace (l : Launch Nat) (σ : DistState) (q : Addr) :
    ¬ InFlight (l.initial σ).trace q := by
  rintro ⟨t, hpos, -⟩
  simp [Launch.initial, Machine.trace, Transfer.pending] at hpos

theorem initial_pc0 (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) (σ : DistState)
    (r : Fin 2) : ((d2Launch P m reach w).initial σ).pc (cta r 0) = some (.ready 0) := by
  simp [Launch.initial, d2Launch, planLaunch, plan_cta]

/-- Mutation 1 breaks `writesIn`: CTA 0's first segment writes `in_splits[0]`. -/
theorem compStore_not_behaves (P : Params) (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ¬ (compStore P).Behaves P reach w := by
  intro hb
  obtain ⟨init, hpre⟩ := FixedPartWitness.d2Pre_sat P σ
  set l := d2Launch P (compStore P) reach w
  have hseg : storeSeg 0 = (l.program (cta 0 0)).segment 0 := by
    rw [seg_eq, plan_cta]; simp [pre, compStore, k11]
  have hstep := step.segment (l := l) (s := l.initial init) (initial_pc0 P _ reach w init 0) hseg rfl
    (fun q hq => by
      simp only [storeSeg, calcSeg, Set.empty_union, Set.mem_singleton_iff] at hq
      subst hq
      exact ⟨⟨accessible_global _ _, .inl rfl⟩, initial_trace l init _⟩)
    rfl
  have run := Run.cons hstep (.nil _)
  have hh : (l.initial init).history = [] := rfl
  refine not_metaCell_inCell 0 (hb.writesIn init hpre _ _ run 0 _ (inCell 0) .store .plain
    rfl ⟨_, rfl, .inr ⟨0, rfl, fun j hj hfa => ?_⟩⟩
    (by simp [Occurrence.access, storeSeg, calcSeg]) rfl)
  obtain rfl : j = 0 := by omega
  have := hfa.1
  simp [hh, Occurrence.event?] at this

/-- `local_split_offset[0]` of the other rank: not symmetric, so not readable from rank `r`. -/
def peerOffCell (r : Fin 2) : Addr := ⟨.global (1 - r.val), "local_split_offset", 0⟩

/-- **Mutation 2 (remote load of a non-symmetric buffer).** The segment before K11's first
publication also loads the other rank's `local_split_offset[0]`. -/
def loadSeg (r : Fin 2) : Segment := readOnlySeg (cta r 0) {peerOffCell r}

noncomputable def compLoad (P : Params) : Meta :=
  { comp P with cta0 := fun r => k11 r (loadSeg r) 1 ++ k11 r (exchSeg P r) 2 }

/-- Mutation 2 breaks `noFault`: CTA 0 of rank 0 faults in the initial configuration. -/
theorem compLoad_not_behaves (P : Params) (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ¬ (compLoad P).Behaves P reach w := by
  intro hb
  obtain ⟨init, hpre⟩ := FixedPartWitness.d2Pre_sat P σ
  set l := d2Launch P (compLoad P) reach w
  have hseg : (l.program (cta 0 0)).segment 0 = loadSeg 0 := by
    rw [seg_eq, plan_cta]; simp [pre, compLoad, k11]
  have hpc := initial_pc0 P (compLoad P) reach w init 0
  refine hb.noFault init hpre [] _ (.nil _) (cta 0 0) (.inr ⟨0, rfl, ?_⟩) ⟨_, hpc, ?_, trivial⟩
  · rw [hpc]; exact Nat.zero_le _
  · rintro ⟨next, hstep⟩
    cases hstep with
    | segment atPC code owner access success =>
      rw [hpc] at atPC; cases atPC
      rw [code.trans hseg] at access
      have := (access (peerOffCell 0) (by simp [loadSeg, readOnlySeg])).1.2
      simp [peerOffCell, d2Launch, planLaunch, isSymm, cta, Agent.rankOf] at this
    | fire atPC => rw [hpc] at atPC; cases atPC

end mutation

#axiomsClean calcSeg_footprintSound
#axiomsClean comp_sound
#axiomsClean comp_structural
#print_trust_assumptions comp_structural
#axiomsClean compOcc_cases
#axiomsClean comp_writesIn
#axiomsClean padInv_run
#axiomsClean comp_noFault
#axiomsClean comp_progress
#axiomsClean comp_before
#axiomsClean comp_drfWithin
#axiomsClean comp_behaves
#print_trust_assumptions comp_behaves
#axiomsClean comp_completes
#axiomsClean p1_completes
#print_trust_assumptions p1_completes
#axiomsClean compStore_not_behaves
#axiomsClean compLoad_not_behaves

end VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
