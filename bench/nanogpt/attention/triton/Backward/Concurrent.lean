import bench.nanogpt.attention.triton.Backward.Events
import bench.nanogpt.embedding.triton.Concurrent

/-! UNSIGNED (#2638). Concurrent causal backward, one CTA per key/value
block. The launch schedules output effects only. The per-CTA runs read Q, K,
V, dO and LSE on the same input snapshot. The environment must keep those
inputs stable during execution and supply the given LSE values. There are
no input-read events or concurrent external writers in this launch. -/

namespace VeriTile.Bench.NanoGPT.Attention.Concurrent
open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents VeriTile.Dist VeriTile.Dist.Protocol
open CausalEvents
open VeriTile.Bench.NanoGPT.Embedding.Concurrent
  (agents agents_nodup pidOf address_plain single_cell increment? increments_sum)
open private block_bounds from bench.nanogpt.attention.triton.Backward.Events
open private cell_real flatMap_sum from bench.nanogpt.embedding.triton.Concurrent

variable {M D B N : Nat} {r : Regions} {x : Tensors M D B N} {s : BlockState}

abbrev Runs (r : Regions) (x : Tensors M D B N) (s : BlockState) :=
  (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (kernel r x) (tokenGrid N) s i

def actor (n : Fin N) : Agent := .cta ⟨0, [n.val]⟩

def addr (region : RegionName) (off : Nat) : Addr := ⟨.global 0, region, off⟩

/-- Take the value at each owned store from that program's actual final
memory. The pointers are the slices proved by `destination_registers`. -/
noncomputable def stores (runs : Runs r x s) (n : Fin N) (region : RegionName) :
    List (Addr × ℝ) :=
  (TileShape.allIndices [B,D]).map fun j =>
    let o := blockOff B D n.val j
    (addr region o, (runs ((gridEquiv N).symm n)).final.readMem region o)

/-- Preserve the kernel's update, dK store, dV store order. -/
noncomputable def effects (runs : Runs r x s) (n : Fin N) : List (Addr × ℝ) :=
  (runs ((gridEquiv N).symm n)).trace.filterMap (increment? (actor n)) ++
    stores runs n r.dK ++ stores runs n r.dV

noncomputable def owner (runs : Runs r x s) (p : Addr) : Option (Agent × ℝ) :=
  if p.region = r.dK ∨ p.region = r.dV then
    if h : p.offset / (B * D) < N then
      let n : Fin N := ⟨_, h⟩
      some (actor n, (runs ((gridEquiv N).symm n)).final.readMem p.region p.offset)
    else none
  else none

noncomputable def scatter (runs : Runs r x s) : AtomicScatter.Mixed where
  agents := agents N
  unique := agents_nodup N
  mode := VeriTile.Dist.Frontend.TritonDist.baseAtomicMode
  increments a := if h : pidOf a < N then effects runs ⟨_, h⟩ else []
  stores := owner runs

theorem increments_actor (runs : Runs r x s) (n : Fin N) :
    (scatter runs).increments (actor n) = effects runs n := by
  simp [scatter, actor, pidOf, List.headD]

private theorem owner_at (runs : Runs r x s) (n : Fin N) (j : TileIndex [B,D])
    {region : RegionName} (hr : region = r.dK ∨ region = r.dV) :
    owner runs (addr region (blockOff B D n.val j)) =
      some (actor n, (runs ((gridEquiv N).symm n)).final.readMem region (blockOff B D n.val j)) := by
  have pos : 0 < B * D := Nat.mul_pos (Nat.zero_lt_of_lt j.1.isLt) (Nat.zero_lt_of_lt j.2.1.isLt)
  obtain ⟨lo, hi⟩ := block_bounds j n.val
  have div : blockOff B D n.val j / (B * D) = n.val :=
    Nat.le_antisymm (Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul pos).mpr hi))
      ((Nat.le_div_iff_mul_le pos).mpr lo)
  simp [owner, addr, hr, div]
  exact congrArg (fun i => (runs ((gridEquiv N).symm i)).final.readMem region (blockOff B D n.val j)) (Fin.ext div)

private theorem owner_dq (runs : Runs r x s) (apart : distinct r) (o : Nat) :
    owner runs (addr r.dQ o) = none := by
  have h : r.dQ ≠ r.dK ∧ r.dQ ≠ r.dV := by simp [distinct] at apart; grind
  simp [owner, addr, h.1, h.2]

/-- No atomic address is owned. Every ordinary store agrees with the unique
writer and value selected by the block partition. -/
theorem targets (runs : Runs r x s) (inputs : Inputs r x s) (apart : distinct r)
    (plain : r.dQ.name.toList.head? ≠ some '@') (a : Agent) (ha : a ∈ (scatter runs).agents)
    (u : Addr × ℝ) (hu : u ∈ (scatter runs).increments a) :
    u.1.space = .global 0 ∧ (owner runs u.1 = none ∨ owner runs u.1 = some (a, u.2)) := by
  obtain ⟨n, -, rfl⟩ := List.mem_map.mp ha
  change u ∈ (scatter runs).increments (actor n) at hu
  rw [increments_actor, effects] at hu
  rcases List.mem_append.mp hu with h | h
  · rcases List.mem_append.mp h with h | h
    · rw [run_trace _ _ _ _ inputs] at h
      obtain ⟨e, he, inc⟩ := List.mem_filterMap.mp h
      obtain ⟨j, -, hj⟩ := List.mem_filterMap.mp he
      cases hj
      simp only [increment?, Stmt.atomicTraceEvent, if_true, Option.some.injEq] at inc
      subst inc
      simp only [actor, address_plain plain]
      exact ⟨trivial, .inl (owner_dq runs apart _)⟩
    · obtain ⟨j, -, rfl⟩ := List.mem_map.mp h
      exact ⟨rfl, .inr (owner_at runs n j (.inl rfl))⟩
  · obtain ⟨j, -, rfl⟩ := List.mem_map.mp h
    exact ⟨rfl, .inr (owner_at runs n j (.inr rfl))⟩

private theorem atomic_cell (q : AtomicScatter.Mixed) (p : Addr) (hp : q.stores p = none)
    (xs : List (Addr × ℝ)) (σ : DistState) :
    (xs.foldl q.apply σ).cell p = (xs.foldl AtomicScatter.apply σ).cell p := by
  suffices ∀ τ : DistState, σ.cell p = τ.cell p →
      (xs.foldl q.apply σ).cell p = (xs.foldl AtomicScatter.apply τ).cell p from this σ rfl
  induction xs generalizing σ with
  | nil => exact fun _ h => h
  | cons u us ih =>
    intro τ h
    apply ih
    by_cases e : p = u.1
    · subst p
      simp [AtomicScatter.Mixed.apply, AtomicScatter.Mixed.value, AtomicScatter.apply, hp, h]
    · simp [AtomicScatter.Mixed.apply, AtomicScatter.apply, DistState.cell_putCell_ne _ e, h]

private theorem owned_cell (q : AtomicScatter.Mixed) (p : Addr) (a : Agent) (v : ℝ)
    (hp : q.stores p = some (a, v)) (xs : List (Addr × ℝ)) (σ : DistState)
    (mem : p ∈ xs.map Prod.fst ∨ σ.cell p = .real v) :
    (xs.foldl q.apply σ).cell p = .real v := by
  induction xs generalizing σ with
  | nil => simpa using mem
  | cons u us ih =>
    apply ih
    by_cases e : p = u.1
    · subst p
      exact .inr (by simp [AtomicScatter.Mixed.apply, AtomicScatter.Mixed.value, hp])
    · simp only [List.map_cons, List.mem_cons, e, false_or] at mem
      simpa only [AtomicScatter.Mixed.apply, DistState.cell_putCell_ne _ e] using mem

private theorem ordinary_final (runs : Runs r x s) (n : Fin N) (j : TileIndex [B,D])
    {region : RegionName} (hr : region = r.dK ∨ region = r.dV) :
    let o := blockOff B D n.val j
    ((scatter runs).final (DistState.single s)).cell (addr region o) =
      .real ((runs ((gridEquiv N).symm n)).final.readMem region o) := by
  refine owned_cell _ _ _ _ (owner_at runs n j hr) _ _ (.inl ?_)
  let o := blockOff B D n.val j
  refine List.mem_map.mpr ⟨(addr region o, (runs ((gridEquiv N).symm n)).final.readMem region o),
    List.mem_flatMap.mpr ⟨actor n, ?_, ?_⟩, rfl⟩
  · exact List.mem_map.mpr ⟨n, List.mem_finRange _, rfl⟩
  · rw [increments_actor, effects]
    have mem := List.mem_map_of_mem (f := fun k : TileIndex [B,D] =>
      (addr region (blockOff B D n.val k),
       (runs ((gridEquiv N).symm n)).final.readMem region (blockOff B D n.val k)))
      (TileShape.mem_allIndices [B,D] j)
    rcases hr with rfl | rfl
    · exact List.mem_append_left _ (List.mem_append_right _ mem)
    · exact List.mem_append_right _ mem

private theorem dq_final (runs : Runs r x s) (inputs : Inputs r x s) (apart : distinct r)
    (plain : r.dQ.name.toList.head? ≠ some '@') (j : TileIndex [M,D])
    (zero : s.mem r.dQ (rowOff j) = .real 0) :
    ((scatter runs).final (DistState.single s)).cell (addr r.dQ (rowOff j)) =
      .real ((attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale).dQ j) := by
  have hk : r.dK ≠ r.dQ := by simp [distinct] at apart; grind
  have hv : r.dV ≠ r.dQ := by simp [distinct] at apart; grind
  let p := addr r.dQ (rowOff j)
  have skip (n : Fin N) (k : RegionName) (hne : k ≠ r.dQ) :
      (stores runs n k).filter (·.1 = p) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro u hu
    obtain ⟨a, -, rfl⟩ := List.mem_map.mp hu
    simp [p, addr, hne]
  have init : (DistState.single s).cell p = .real 0 := (single_cell plain _).trans zero
  unfold AtomicScatter.Mixed.final
  rw [atomic_cell _ p (owner_dq runs apart _), cell_real _ _ p 0 init, zero_add,
    flatMap_sum, ← dq_all_schedules r x s inputs runs _ (List.Perm.refl _) j, allEvents_sum]
  congr 1
  rw [← Equiv.sum_comp (gridEquiv N).symm (fun i =>
    (runs i).trace.atomicAddRealSum (r.dQ, rowOff j)), Fin.sum_univ_def]
  simp only [scatter, agents, List.map_map]
  congr 1
  apply List.map_congr_left
  intro n _
  simp only [Function.comp, pidOf, List.headD, n.isLt, ↓reduceDIte]
  rw [effects, List.filter_append, List.filter_append, skip n r.dK hk,
    skip n r.dV hv, List.append_nil, List.append_nil]
  simpa only [actor, p, addr, address_plain plain] using
    increments_sum (actor n) (runs ((gridEquiv N).symm n)).trace r.dQ (rowOff j)

/-- UNSIGNED (#2638). Output memory of the real causal backward kernel on
every complete S3 schedule, with race and fault freedom on every prefix and a
completing schedule. A program run is required at each grid index. Its atomic
trace supplies dQ, and its two ordinary store slices supply dK and dV.
The five read-only inputs are taken from the same snapshot. Their stability
against other work is an environmental premise, not checked by S3. LSE is
supplied, not proved here to be the forward log-sum-exp. Exact reals only. -/
theorem backward_concurrent_correct {P : Type} (runs : Runs r x s)
    (inputs : Inputs r x s) (apart : distinct r)
    (plain : ∀ k ∈ [r.dQ, r.dK, r.dV], k.name.toList.head? ≠ some '@')
    (zero : ∀ j : TileIndex [M,D], s.mem r.dQ (rowOff j) = .real 0)
    (l : Launch P) (sound : SoundLaunch l) (writes : l.cells.put = DistState.putCell)
    (programs : Realizes l (scatter runs).body) :
    Outcome l (DistState.single s) (fun f =>
      let bw := attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale
      (∀ j : TileIndex [M,D], f.cell (addr r.dQ (rowOff j)) = .real (bw.dQ j)) ∧
      ∀ n : Fin N, ∀ j : TileIndex [B,D],
        let o := blockOff B D n.val j
        let t := (StreamingAccumulator.blockIndex B N n.val n.isLt j.1, j.2.1, PUnit.unit)
        f.cell (addr r.dK o) = .real (bw.dK t) ∧ f.cell (addr r.dV o) = .real (bw.dV t)) := by
  have hq := plain r.dQ (by simp)
  have target := targets runs inputs apart hq
  have base := AtomicScatter.Mixed.mixedScatter_correct (scatter runs) l (DistState.single s) sound
    (by
      intro a ha u hu b v h
      change owner runs u.1 = _ at h
      rcases (target a ha u hu).2 with hn | ho
      · rw [hn] at h; contradiction
      · exact h.symm.trans ho)
    (by
      intro a ha b hb
      obtain ⟨n, -, rfl⟩ := List.mem_map.mp ha
      obtain ⟨m, -, rfl⟩ := List.mem_map.mp hb
      simp [scatter, VeriTile.Dist.Frontend.TritonDist.baseAtomicMode, Mode.AtomicFor,
        Scope.covers, Agent.rankOf])
    (by
      intro a ha u hu
      have h := (target a ha u hu).1
      obtain ⟨n, -, rfl⟩ := List.mem_map.mp ha
      simp [AccessibleAt, Accessible, h, Agent.rankOf])
    writes programs
  refine ⟨⟨base.1.1, fun sched f run done => ?_⟩, base.2⟩
  have hf : f.mem = (scatter runs).final (DistState.single s) := base.1.2 sched f run done
  dsimp only
  rw [hf]
  refine ⟨fun j => dq_final runs inputs apart hq j (zero j), fun n j => ?_⟩
  have kv : r.dK ≠ r.dV := by simp [distinct] at apart; grind
  obtain ⟨hk, hv⟩ := owner_reads r x s ((gridEquiv N).symm n) inputs kv (runs _) j
  have tid : tokenOf ((gridEquiv N).symm n) = n := (gridEquiv N).apply_symm_apply n
  simp only [tid] at hk hv
  rw [ordinary_final runs n j (.inl rfl), ordinary_final runs n j (.inr rfl), hk, hv]
  exact ⟨rfl, rfl⟩

#axiomsClean backward_concurrent_correct

end VeriTile.Bench.NanoGPT.Attention.Concurrent
