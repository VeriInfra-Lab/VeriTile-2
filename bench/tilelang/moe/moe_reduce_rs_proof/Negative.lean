import bench.tilelang.moe.moe_reduce_rs_proof.Proofs
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.17 (`#196`): TileScale `moe_reduce_rs` — Scope-Downgrade & Protocol Negative Controls (`Negative.lean`)

Proves the required `#196` acceptance negative control (*"a scope downgraded from system to device
fails the scope-consistency check"*) at BOTH the static S5 level and the dynamic S4 execution level,
plus two additional protocol negative controls:

1. **Static S5 scope-consistency failure (`ts_scope_downgrade_fails_scopeCheck`):**
   Downgrading cross-rank `symm_ready` from `.sys` to `.gpu` (on both sides, publisher only, or
   waiter only) fails signed `VeriTile.Dist.scopeConsistent` (`= false`) and destroys cross-rank
   `SyncEdge` for every `reach : ShmemReach`.
2. **Dynamic S4 `DRF` / `Safe` / `ImplementsAll` failure (`ts_scope_downgrade_not_drf`,
   `ts_scope_downgrade_not_safe`, `ts_scope_downgrade_not_implementsAll`):**
   On `tsLaunch .gpu true reach w vals` from ANY `ClearedTSFlags s₀`, a 23-step reachable execution
   reaches a genuine signed `DataRace` on `symmAddr 1 0 0` between `tsCons 0`'s Phase 1
   `T.put_block` scatter store and `tsCons 1`'s Phase 3 final reduction load, because every event in
   the execution has device scope `.gpu` and no `DirectHB` edge can cross from rank 0 to rank 1.
3. **Additional negative control (`ts_stale_flag_not_drf`):**
   Starting with stale `flagAddr 0 = 1` (violating D4/TileScale's repaired host reset order) lets
   `tsCons 0` scatter stale GEMM values before any producer runs and reaches a 4-step `DataRace`
   on `gemmAddr 0 0 0 0`.
4. **Additional negative control (`ts_unrepaired_counter_not_drf`):**
   Downgrading producer `T.atom_add` from `.acqRel` to `.release` (`prodRepair := false`) yields a
   9-step reachable `DataRace` on `gemmAddr 0 0 0 0` between `tsProd 0 0`'s GEMM store and
   `tsCons 0`'s top-k scatter load.
-/

namespace VeriTile.Bench.TileScale.MoeReduceRS.Proof

open VeriTile VeriTile.Triton VeriTile.Dist

noncomputable section

/-! ## 1. Static S5 Scope-Downgrade Failure -/

/-- Combined static S5 scope-consistency negative control (`#196` acceptance):
system-scope `symm_ready` passes signed `scopeConsistent`, while downgrading to device scope
(`.gpu`, on both sides or either side alone) fails `scopeConsistent` and destroys cross-rank
`SyncEdge` on `symmAddr 1 0 col`. -/
theorem ts_scope_downgrade_fails_scopeCheck (reach : ShmemReach) (col : Fin 2) :
    scopeConsistent reach (tsReliances .sys .sys) = Bool.true ∧
    scopeConsistent reach (tsReliances .gpu .gpu) = Bool.false ∧
    scopeConsistent reach (tsReliances .gpu .sys) = Bool.false ∧
    scopeConsistent reach (tsReliances .sys .gpu) = Bool.false ∧
    ¬ SyncEdge reach (symmAddr 1 0 col)
      (tsCons 0, (consPubReadyEmit .gpu 0).event)
      (tsCons 1, (consWaitPeerEmit .gpu 1).event) := by
  refine ⟨tsScopeConsistent_sys reach,
    (tsScopeConsistent_gpu_fails reach).1,
    (tsScopeConsistent_gpu_fails reach).2.1,
    (tsScopeConsistent_gpu_fails reach).2.2, ?_⟩
  exact not_syncEdge_of_acquire_gpu (c := .word (symmReadyAddr 1 0)) (o := .acquire) rfl (by decide)

/-! ## 2. Step Helpers for Counterexample Construction -/

private theorem not_inFlight_of_no_init {h : List Occurrence}
    (hNo : ∀ x ∈ h, ∀ t, x.event? ≠ some (x.owner, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro y hy
    rw [List.mem_filterMap] at hy
    obtain ⟨x, hx, hxe⟩ := hy
    have howner : y.1 = x.owner := by
      cases x <;> simp [Occurrence.event?, Occurrence.owner] at hxe ⊢
      · exact (congrArg Prod.fst hxe).symm
      · exact (congrArg Prod.fst hxe).symm
    intro heq
    have hye : y = (x.owner, .initiate t) := Prod.ext howner (by simpa using heq)
    rw [hye] at hxe
    exact hNo x hx t hxe
  simp [Transfer.pending, hzero] at hpos

private theorem acc_local_neg {a : Agent} {p : Addr} {r : Fin 2}
    (hr : a.rankOf = r.val) (hp : p.space = .global r.val) :
    AccessibleAt isSymm a p := by
  simp [AccessibleAt, Accessible, hp, hr]

private theorem acc_symm_neg (a : Agent) (d src col : Fin 2) :
    AccessibleAt isSymm a (symmAddr d src col) := by
  simp [AccessibleAt, Accessible, symmAddr, isSymm]

private theorem acc_symmReady_neg (a : Agent) (d src : Fin 2) :
    AccessibleAt isSymm a (symmReadyAddr d src) := by
  simp [AccessibleAt, Accessible, symmReadyAddr, isSymm]

private theorem within_self_cta_neg (c : Cta) : Agent.within (.cta c) (.cta c) := rfl

private theorem count?_word_neg {l : Launch PC} {m : Machine} {p : Addr} {n : Nat}
    (h : m.mem.cell p = .of .nat n) : m.count? l.initialCount (.word p) = some n := by
  dsimp [Machine.count?]; rw [h]; rfl

private theorem step_prodStore_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r s : Fin 2}
    (hpc : c.pc (tsProd r s) = some (.ready .prodStore))
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsProd r s))
      { c with
        mem := applyWrites c.mem
          [(gemmAddr r 0 s 0, .of .bf16 (some (vals r 0 s 0))),
           (gemmAddr r 0 s 1, .of .bf16 (some (vals r 0 s 1))),
           (gemmAddr r 1 s 0, .of .bf16 (some (vals r 1 s 0))),
           (gemmAddr r 1 s 1, .of .bf16 (some (vals r 1 s 1)))]
        history := c.history ++ [.segment (tsProd r s) ∅ { p | p ∈ prodWriteAddrs r s }]
        pc := Function.update c.pc (tsProd r s) (some (.waiting (prodRmwEmit rep r s) [] prodAfterRmw)) } := by
  have hstep : step (tsLaunch sc rep reach w vals) c (.agent (tsProd r s))
      { c with
        mem := applyWrites c.mem
          [(gemmAddr r 0 s 0, .of .bf16 (some (vals r 0 s 0))),
           (gemmAddr r 0 s 1, .of .bf16 (some (vals r 0 s 1))),
           (gemmAddr r 1 s 0, .of .bf16 (some (vals r 1 s 0))),
           (gemmAddr r 1 s 1, .of .bf16 (some (vals r 1 s 1)))]
        history := c.history ++ [.segment (tsProd r s) ∅ { p | p ∈ prodWriteAddrs r s }]
        pc := Function.update c.pc (tsProd r s)
          (((tsLaunch sc rep reach w vals).program (tsProd r s)).next .prodStore c.mem).cursor } := by
    refine step.segment (a := tsProd r s) (pc := PC.prodStore) (seg := prodStoreSeg r s vals)
      hpc (by rw [tsLaunch_prog_prod]; rfl) rfl ?_ rfl
    intro p hp
    simp only [prodStoreSeg, globalPartialSeg, Set.mem_union, Set.mem_empty_iff_false,
      Set.mem_setOf_eq, false_or, prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
  simpa [tsLaunch_prog_prod, prodProg, Next.cursor] using hstep

private theorem step_prodRmw_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r s : Fin 2}
    (hpc : c.pc (tsProd r s) = some (.waiting (prodRmwEmit rep r s) [] prodAfterRmw))
    (hPend : c.pending = [])
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsProd r s))
      { mem := w.put c.mem (cntAddr r) (addOne (c.mem.cell (cntAddr r)))
        history := c.history ++ [.issued (tsProd r s) (prodRmwEmit rep r s)]
        pending := []
        pc := Function.update c.pc (tsProd r s) (some (.ready (prodAfterRmw [some (c.mem.cell (cntAddr r))]))) } := by
  have hFG : FireGroup (tsLaunch sc rep reach w vals) (tsProd r s) c.toMachine
      [prodRmwEmit rep r s]
      ⟨w.put c.mem (cntAddr r) (addOne (c.mem.cell (cntAddr r))),
       c.history ++ [.issued (tsProd r s) (prodRmwEmit rep r s)], []⟩
      [some (c.mem.cell (cntAddr r))] := by
    rw [show c.toMachine = ⟨c.mem, c.history, []⟩ from by rcases c with ⟨⟨_, _, _⟩, _⟩; dsimp at hPend; subst hPend; rfl]
    exact FireGroup.cons
      (by intro k p m hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := r) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init hNo p)
      (by simp [PendingFence])
      (Fire.update _ _ _ _)
      (FireGroup.nil _)
  exact step.fire hpc (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG

private theorem step_prodFlagIdle_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r s : Fin 2}
    (hpc : c.pc (tsProd r s) = some (.ready .prodFlag)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsProd r s))
      { c with
        history := c.history ++ [.segment (tsProd r s) ∅ ∅]
        pc := Function.update c.pc (tsProd r s) (some (.waiting (prodFlagEmit r s) [] (fun _ => .prodReset))) } := by
  have hstep := step.segment (l := tsLaunch sc rep reach w vals) (a := tsProd r s)
    (pc := PC.prodFlag) (seg := idleSeg (tsProd r s)) (mem := c.mem)
    hpc (by rw [tsLaunch_prog_prod]; rfl) rfl (by intro p hp; simp [idleSeg] at hp) rfl
  simpa [tsLaunch_prog_prod, prodProg, idleSeg, Next.cursor] using hstep

private theorem step_prodFlagEmit_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r s : Fin 2}
    (hpc : c.pc (tsProd r s) = some (.waiting (prodFlagEmit r s) [] (fun _ => .prodReset)))
    (hPend : c.pending = [])
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsProd r s))
      { mem := w.put c.mem (flagAddr r) (.of .nat 1)
        history := c.history ++ [.issued (tsProd r s) (prodFlagEmit r s)]
        pending := []
        pc := Function.update c.pc (tsProd r s) (some (.ready .prodReset)) } := by
  have hFG : FireGroup (tsLaunch sc rep reach w vals) (tsProd r s) c.toMachine
      [prodFlagEmit r s]
      ⟨w.put c.mem (flagAddr r) (.of .nat 1),
       c.history ++ [.issued (tsProd r s) (prodFlagEmit r s)], []⟩ [none] := by
    rw [show c.toMachine = ⟨c.mem, c.history, []⟩ from by rcases c with ⟨⟨_, _, _⟩, _⟩; dsimp at hPend; subst hPend; rfl]
    exact FireGroup.cons
      (by intro k p m hm; simp [prodFlagEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := r) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init hNo p)
      (by simp [PendingFence])
      (Fire.store _ _ _ _)
      (FireGroup.nil _)
  exact step.fire hpc (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG

private theorem step_consWaitFlagIdle_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    (hpc : c.pc (tsCons r) = some (.ready .consWaitFlag)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { c with
        history := c.history ++ [.segment (tsCons r) ∅ ∅]
        pc := Function.update c.pc (tsCons r) (some (.waiting (consWaitFlagEmit r) [] (fun _ => .consScatter))) } := by
  have hstep := step.segment (l := tsLaunch sc rep reach w vals) (a := tsCons r)
    (pc := PC.consWaitFlag) (seg := idleSeg (tsCons r)) (mem := c.mem)
    hpc (by rw [tsLaunch_prog_cons]; rfl) rfl (by intro p hp; simp [idleSeg] at hp) rfl
  simpa [tsLaunch_prog_cons, consProg, idleSeg, Next.cursor] using hstep

private theorem step_consWaitFlagEmit_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    (hpc : c.pc (tsCons r) = some (.waiting (consWaitFlagEmit r) [] (fun _ => .consScatter)))
    (hFlag : c.mem.cell (flagAddr r) = .of .nat 1)
    (hPend : c.pending = [])
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { mem := c.mem
        history := c.history ++ [.issued (tsCons r) (consWaitFlagEmit r)]
        pending := []
        pc := Function.update c.pc (tsCons r) (some (.ready .consScatter)) } := by
  have hFG : FireGroup (tsLaunch sc rep reach w vals) (tsCons r) c.toMachine
      [consWaitFlagEmit r]
      ⟨c.mem, c.history ++ [.issued (tsCons r) (consWaitFlagEmit r)], []⟩ [some (.of .nat 1)] := by
    rw [show c.toMachine = ⟨c.mem, c.history, []⟩ from by rcases c with ⟨⟨_, _, _⟩, _⟩; dsimp at hPend; subst hPend; rfl]
    exact FireGroup.cons
      (by intro k p m hm; simp [consWaitFlagEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := r) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init hNo p)
      (by simp [PendingFence])
      (Fire.wait _ _ _ _ _ 1 (count?_word_neg hFlag) rfl)
      (FireGroup.nil _)
  exact step.fire hpc (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG

private theorem step_consScatter_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    {v : Fin 2 → Fin 2 → Fin 2 → ℝ}
    (hpc : c.pc (tsCons r) = some (.ready .consScatter))
    (hGemm : ∀ tok slot col : Fin 2, c.mem.cell (gemmAddr r tok slot col) = .of .bf16 (some (v tok slot col)))
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { c with
        mem := applyWrites c.mem
          [(symmAddr 0 r 0, .of .bf16 (some (tsSlotOrder.eval ![v 0 0 0, v 0 1 0]))),
           (symmAddr 0 r 1, .of .bf16 (some (tsSlotOrder.eval ![v 0 0 1, v 0 1 1]))),
           (symmAddr 1 r 0, .of .bf16 (some (tsSlotOrder.eval ![v 1 0 0, v 1 1 0]))),
           (symmAddr 1 r 1, .of .bf16 (some (tsSlotOrder.eval ![v 1 0 1, v 1 1 1])))]
        history := c.history ++ [.segment (tsCons r) { p | p ∈ consScatterReadAddrs r } { p | p ∈ consScatterWriteAddrs r }]
        pc := Function.update c.pc (tsCons r) (some (.waiting (consPubReadyEmit sc r) [] (fun _ => .consWaitPeer))) } := by
  have hrun : (consScatterSeg r).run c.mem = some (applyWrites c.mem
      [(symmAddr 0 r 0, .of .bf16 (some (tsSlotOrder.eval ![v 0 0 0, v 0 1 0]))),
       (symmAddr 0 r 1, .of .bf16 (some (tsSlotOrder.eval ![v 0 0 1, v 0 1 1]))),
       (symmAddr 1 r 0, .of .bf16 (some (tsSlotOrder.eval ![v 1 0 0, v 1 1 0]))),
       (symmAddr 1 r 1, .of .bf16 (some (tsSlotOrder.eval ![v 1 0 1, v 1 1 1])))]) := by
    unfold consScatterSeg globalPartialSeg consScatterReadAddrs
    simp only [List.map_cons, List.map_nil, hGemm, readBF16Real?_of, Option.map_some]
  have hstep := step.segment (l := tsLaunch sc rep reach w vals) (a := tsCons r)
    (pc := PC.consScatter) (seg := consScatterSeg r)
    hpc (by rw [tsLaunch_prog_cons]; rfl) rfl (by
      intro p hp
      simp only [consScatterSeg, globalPartialSeg, Set.mem_union, Set.mem_setOf_eq,
        consScatterReadAddrs, consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) | (rfl | rfl | rfl | rfl)
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩) hrun
  simpa [tsLaunch_prog_cons, consProg, consScatterSeg, globalPartialSeg, Next.cursor] using hstep

private theorem step_consPubReadyEmit_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    (hpc : c.pc (tsCons r) = some (.waiting (consPubReadyEmit sc r) [] (fun _ => .consWaitPeer)))
    (hPend : c.pending = [])
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { mem := w.put c.mem (symmReadyAddr (otherRank r) r) (.of .nat 1)
        history := c.history ++ [.issued (tsCons r) (consPubReadyEmit sc r)]
        pending := []
        pc := Function.update c.pc (tsCons r) (some (.ready .consWaitPeer)) } := by
  have hFG : FireGroup (tsLaunch sc rep reach w vals) (tsCons r) c.toMachine
      [consPubReadyEmit sc r]
      ⟨w.put c.mem (symmReadyAddr (otherRank r) r) (.of .nat 1),
       c.history ++ [.issued (tsCons r) (consPubReadyEmit sc r)], []⟩ [none] := by
    rw [show c.toMachine = ⟨c.mem, c.history, []⟩ from by rcases c with ⟨⟨_, _, _⟩, _⟩; dsimp at hPend; subst hPend; rfl]
    exact FireGroup.cons
      (by intro k p m hm; simp [consPubReadyEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_symmReady_neg _ _ _)
      (fun k p m _ => not_inFlight_of_no_init hNo p)
      (by simp [PendingFence])
      (Fire.store _ _ _ _)
      (FireGroup.nil _)
  exact step.fire hpc (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG

private theorem step_consWaitPeerIdle_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    (hpc : c.pc (tsCons r) = some (.ready .consWaitPeer)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { c with
        history := c.history ++ [.segment (tsCons r) ∅ ∅]
        pc := Function.update c.pc (tsCons r) (some (.waiting (consWaitPeerEmit sc r) [] (fun _ => .consFinalReduce))) } := by
  have hstep := step.segment (l := tsLaunch sc rep reach w vals) (a := tsCons r)
    (pc := PC.consWaitPeer) (seg := idleSeg (tsCons r)) (mem := c.mem)
    hpc (by rw [tsLaunch_prog_cons]; rfl) rfl (by intro p hp; simp [idleSeg] at hp) rfl
  simpa [tsLaunch_prog_cons, consProg, idleSeg, Next.cursor] using hstep

private theorem step_consWaitPeerEmit_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    (hpc : c.pc (tsCons r) = some (.waiting (consWaitPeerEmit sc r) [] (fun _ => .consFinalReduce)))
    (hReady : c.mem.cell (symmReadyAddr r (otherRank r)) = .of .nat 1)
    (hPend : c.pending = [])
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { mem := c.mem
        history := c.history ++ [.issued (tsCons r) (consWaitPeerEmit sc r)]
        pending := []
        pc := Function.update c.pc (tsCons r) (some (.ready .consFinalReduce)) } := by
  have hFG : FireGroup (tsLaunch sc rep reach w vals) (tsCons r) c.toMachine
      [consWaitPeerEmit sc r]
      ⟨c.mem, c.history ++ [.issued (tsCons r) (consWaitPeerEmit sc r)], []⟩ [some (.of .nat 1)] := by
    rw [show c.toMachine = ⟨c.mem, c.history, []⟩ from by rcases c with ⟨⟨_, _, _⟩, _⟩; dsimp at hPend; subst hPend; rfl]
    exact FireGroup.cons
      (by intro k p m hm; simp [consWaitPeerEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_symmReady_neg _ _ _)
      (fun k p m _ => not_inFlight_of_no_init hNo p)
      (by simp [PendingFence])
      (Fire.wait _ _ _ _ _ 1 (count?_word_neg hReady) rfl)
      (FireGroup.nil _)
  exact step.fire hpc (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG

private theorem step_consFinalReduce_neg {sc : Scope} {rep : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC} {r : Fin 2}
    {s : Fin 2 → Fin 2 → ℝ}
    (hpc : c.pc (tsCons r) = some (.ready .consFinalReduce))
    (hSymm : ∀ src col : Fin 2, c.mem.cell (symmAddr r src col) = .of .bf16 (some (s src col)))
    (hNo : ∀ x ∈ c.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) :
    step (tsLaunch sc rep reach w vals) c (.agent (tsCons r))
      { c with
        mem := applyWrites c.mem
          [(outAddr r 0, .of .bf16 (some ((tsRankOrder r (0, 0)).eval ![s 0 0, s 1 0]))),
           (outAddr r 1, .of .bf16 (some ((tsRankOrder r (0, 1)).eval ![s 0 1, s 1 1])))]
        history := c.history ++ [.segment (tsCons r) { p | p ∈ consFinalReadAddrs r } { p | p ∈ consFinalWriteAddrs r }]
        pc := Function.update c.pc (tsCons r) none } := by
  have hrun : (consFinalReduceSeg r).run c.mem = some (applyWrites c.mem
      [(outAddr r 0, .of .bf16 (some ((tsRankOrder r (0, 0)).eval ![s 0 0, s 1 0]))),
       (outAddr r 1, .of .bf16 (some ((tsRankOrder r (0, 1)).eval ![s 0 1, s 1 1])))]) := by
    unfold consFinalReduceSeg globalPartialSeg consFinalReadAddrs
    simp only [List.map_cons, List.map_nil, hSymm, readBF16Real?_of, Option.map_some]
  have hstep := step.segment (l := tsLaunch sc rep reach w vals) (a := tsCons r)
    (pc := PC.consFinalReduce) (seg := consFinalReduceSeg r)
    hpc (by rw [tsLaunch_prog_cons]; rfl) rfl (by
      intro p hp
      simp only [consFinalReduceSeg, globalPartialSeg, Set.mem_union, Set.mem_setOf_eq,
        consFinalReadAddrs, consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with (rfl | rfl | rfl | rfl) | (rfl | rfl)
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩
      · exact ⟨acc_local_neg (r := r) rfl rfl, not_inFlight_of_no_init hNo _⟩) hrun
  simpa [tsLaunch_prog_cons, consProg, consFinalReduceSeg, globalPartialSeg, Next.cursor] using hstep

/-- Helper: execute one rank's 10-step prefix (prod0 store+rmw, prod1 store+rmw+flagIdle+flagEmit,
cons waitFlagIdle+waitFlagEmit+scatter+pubReadyEmit) from a state where that rank's agents are at
their start PCs and its `cntAddr`/`flagAddr` are `0`. -/
private theorem run_rank_scatter_prefix {sc : Scope} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c0 : Config PC} {r : Fin 2}
    (hPend : c0.pending = [])
    (hNo : ∀ x ∈ c0.history, ∀ t, x.event? ≠ some (x.owner, .initiate t))
    (hP0 : c0.pc (tsProd r 0) = some (.ready .prodStore))
    (hP1 : c0.pc (tsProd r 1) = some (.ready .prodStore))
    (hC : c0.pc (tsCons r) = some (.ready .consWaitFlag))
    (hCnt : c0.mem.cell (cntAddr r) = .of .nat 0) :
    ∃ sched c10,
      Run (tsLaunch sc Bool.true reach w vals) c0 sched c10 ∧
      c10.pending = [] ∧
      (∀ x ∈ c10.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) ∧
      c10.history = c0.history ++
        [.segment (tsProd r 0) ∅ { p | p ∈ prodWriteAddrs r 0 },
         .issued (tsProd r 0) (prodRmwEmit Bool.true r 0),
         .segment (tsProd r 1) ∅ { p | p ∈ prodWriteAddrs r 1 },
         .issued (tsProd r 1) (prodRmwEmit Bool.true r 1),
         .segment (tsProd r 1) ∅ ∅,
         .issued (tsProd r 1) (prodFlagEmit r 1),
         .segment (tsCons r) ∅ ∅,
         .issued (tsCons r) (consWaitFlagEmit r),
         .segment (tsCons r) { p | p ∈ consScatterReadAddrs r } { p | p ∈ consScatterWriteAddrs r },
         .issued (tsCons r) (consPubReadyEmit sc r)] ∧
      c10.pc (tsCons r) = some (.ready .consWaitPeer) ∧
      (∀ a, a ≠ tsProd r 0 → a ≠ tsProd r 1 → a ≠ tsCons r → c10.pc a = c0.pc a) ∧
      (∀ dst col : Fin 2, c10.mem.cell (symmAddr dst r col) =
        .of .bf16 (some (tsSlotOrder.eval (fun slot => vals r dst slot col)))) ∧
      c10.mem.cell (symmReadyAddr (otherRank r) r) = .of .nat 1 ∧
      (∀ p : Addr, p.region ≠ "gemm_out" → p ≠ cntAddr r → p ≠ flagAddr r →
        (∀ dst col, p ≠ symmAddr dst r col) → p ≠ symmReadyAddr (otherRank r) r →
        c10.mem.cell p = c0.mem.cell p) := by
  let l := tsLaunch sc Bool.true reach w vals
  -- Step 1: prod r 0 store
  have hS1 := step_prodStore_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals) hP0 hNo
  set c1 : Config PC := { c0 with
    mem := applyWrites c0.mem
      [(gemmAddr r 0 0 0, .of .bf16 (some (vals r 0 0 0))),
       (gemmAddr r 0 0 1, .of .bf16 (some (vals r 0 0 1))),
       (gemmAddr r 1 0 0, .of .bf16 (some (vals r 1 0 0))),
       (gemmAddr r 1 0 1, .of .bf16 (some (vals r 1 0 1)))]
    history := c0.history ++ [.segment (tsProd r 0) ∅ { p | p ∈ prodWriteAddrs r 0 }]
    pc := Function.update c0.pc (tsProd r 0) (some (.waiting (prodRmwEmit Bool.true r 0) [] prodAfterRmw)) }
  have hNo1 : ∀ x ∈ c1.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c1, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo x ho t; simp [Occurrence.event?]
  -- Step 2: prod r 0 RMW (0 -> 1)
  have hS2 := step_prodRmw_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c1) (r := r) (s := 0) (by simp [c1]) hPend hNo1
  set c2 : Config PC := {
    mem := w.put c1.mem (cntAddr r) (addOne (c1.mem.cell (cntAddr r)))
    history := c1.history ++ [.issued (tsProd r 0) (prodRmwEmit Bool.true r 0)]
    pending := []
    pc := Function.update c1.pc (tsProd r 0) (some (.ready (prodAfterRmw [some (c1.mem.cell (cntAddr r))]))) }
  have hNo2 : ∀ x ∈ c2.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c2, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo1 x ho t; simp [Occurrence.event?, prodRmwEmit]
  have hCnt1 : c1.mem.cell (cntAddr r) = .of .nat 0 := by
    rw [show c1.mem.cell (cntAddr r) = c0.mem.cell (cntAddr r) from
      applyWrites_cell_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h | h | h | h <;> (have hr := congrArg Addr.region h; simp [cntAddr, gemmAddr] at hr))]
    exact hCnt
  -- Step 3: prod r 1 store
  have hNe01 : tsProd r 1 ≠ tsProd r 0 := fun e => by cases (tsProd_inj e).2
  have hS3 := step_prodStore_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c2) (r := r) (s := 1) (by simp [c2, c1, Function.update_of_ne hNe01, hP1]) hNo2
  set c3 : Config PC := { c2 with
    mem := applyWrites c2.mem
      [(gemmAddr r 0 1 0, .of .bf16 (some (vals r 0 1 0))),
       (gemmAddr r 0 1 1, .of .bf16 (some (vals r 0 1 1))),
       (gemmAddr r 1 1 0, .of .bf16 (some (vals r 1 1 0))),
       (gemmAddr r 1 1 1, .of .bf16 (some (vals r 1 1 1)))]
    history := c2.history ++ [.segment (tsProd r 1) ∅ { p | p ∈ prodWriteAddrs r 1 }]
    pc := Function.update c2.pc (tsProd r 1) (some (.waiting (prodRmwEmit Bool.true r 1) [] prodAfterRmw)) }
  have hNo3 : ∀ x ∈ c3.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c3, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo2 x ho t; simp [Occurrence.event?]
  have hCnt3 : c3.mem.cell (cntAddr r) = .of .nat 1 := by
    rw [show c3.mem.cell (cntAddr r) = c2.mem.cell (cntAddr r) from
      applyWrites_cell_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h | h | h | h <;> (have hr := congrArg Addr.region h; simp [cntAddr, gemmAddr] at hr))]
    dsimp only [c2]; rw [w.read_same, hCnt1]; rfl
  -- Step 4: prod r 1 RMW (1 -> 2, winner -> prodFlag!)
  have hS4 := step_prodRmw_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c3) (r := r) (s := 1) (by simp [c3]) rfl hNo3
  set c4 : Config PC := {
    mem := w.put c3.mem (cntAddr r) (addOne (c3.mem.cell (cntAddr r)))
    history := c3.history ++ [.issued (tsProd r 1) (prodRmwEmit Bool.true r 1)]
    pending := []
    pc := Function.update c3.pc (tsProd r 1) (some (.ready (prodAfterRmw [some (c3.mem.cell (cntAddr r))]))) }
  have hNo4 : ∀ x ∈ c4.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c4, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo3 x ho t; simp [Occurrence.event?, prodRmwEmit]
  have hWinPC : prodAfterRmw [some (c3.mem.cell (cntAddr r))] = .prodFlag := by rw [hCnt3]; rfl
  -- Step 5: prod r 1 flagIdle
  have hS5 := step_prodFlagIdle_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c4) (r := r) (s := 1) (by simp [c4, hWinPC])
  set c5 : Config PC := { c4 with
    history := c4.history ++ [.segment (tsProd r 1) ∅ ∅]
    pc := Function.update c4.pc (tsProd r 1) (some (.waiting (prodFlagEmit r 1) [] (fun _ => .prodReset))) }
  have hNo5 : ∀ x ∈ c5.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c5, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo4 x ho t; simp [Occurrence.event?]
  -- Step 6: prod r 1 flagEmit
  have hS6 := step_prodFlagEmit_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c5) (r := r) (s := 1) (by simp [c5]) rfl hNo5
  set c6 : Config PC := {
    mem := w.put c5.mem (flagAddr r) (.of .nat 1)
    history := c5.history ++ [.issued (tsProd r 1) (prodFlagEmit r 1)]
    pending := []
    pc := Function.update c5.pc (tsProd r 1) (some (.ready .prodReset)) }
  have hNo6 : ∀ x ∈ c6.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c6, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo5 x ho t; simp [Occurrence.event?, prodFlagEmit]
  -- Step 7: cons r waitFlagIdle
  have hS7 := step_consWaitFlagIdle_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c6) (r := r) (by
      simp [c6, c5, c4, c3, c2, c1,
        Function.update_of_ne (tsProd_ne_tsCons r 1 r).symm,
        Function.update_of_ne (tsProd_ne_tsCons r 0 r).symm, hC])
  set c7 : Config PC := { c6 with
    history := c6.history ++ [.segment (tsCons r) ∅ ∅]
    pc := Function.update c6.pc (tsCons r) (some (.waiting (consWaitFlagEmit r) [] (fun _ => .consScatter))) }
  have hNo7 : ∀ x ∈ c7.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c7, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo6 x ho t; simp [Occurrence.event?]
  -- Step 8: cons r waitFlagEmit
  have hFlag7 : c7.mem.cell (flagAddr r) = .of .nat 1 := by simp [c7, c6, w.read_same]
  have hS8 := step_consWaitFlagEmit_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c7) (r := r) (by simp [c7]) hFlag7 rfl hNo7
  set c8 : Config PC := {
    mem := c7.mem
    history := c7.history ++ [.issued (tsCons r) (consWaitFlagEmit r)]
    pending := []
    pc := Function.update c7.pc (tsCons r) (some (.ready .consScatter)) }
  have hNo8 : ∀ x ∈ c8.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c8, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo7 x ho t; simp [Occurrence.event?, consWaitFlagEmit]
  -- Step 9: cons r scatter
  have hGemm8 : ∀ tok slot col : Fin 2, c8.mem.cell (gemmAddr r tok slot col) = .of .bf16 (some (vals r tok slot col)) := by
    intro tok slot col
    have hneF : gemmAddr r tok slot col ≠ flagAddr r := fun e => by have := congrArg Addr.region e; simp [gemmAddr, flagAddr] at this
    have hneC : gemmAddr r tok slot col ≠ cntAddr r := fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this
    change (w.put (w.put c3.mem (cntAddr r) _) (flagAddr r) _).cell (gemmAddr r tok slot col) = _
    rw [w.read_other _ _ _ _ hneF, w.read_other _ _ _ _ hneC]
    rcases fin2_cases slot with rfl | rfl
    · rw [show c3.mem.cell (gemmAddr r tok 0 col) = c2.mem.cell (gemmAddr r tok 0 col) from
        applyWrites_cell_not_mem _ _ (by
          intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with h | h | h | h <;> cases (gemmAddr_inj h).2.2.1)]
      change (w.put c1.mem (cntAddr r) _).cell (gemmAddr r tok 0 col) = _
      rw [w.read_other _ _ _ _ hneC]
      change ((((c0.mem.putCell (gemmAddr r 0 0 0) _).putCell (gemmAddr r 0 0 1) _).putCell
        (gemmAddr r 1 0 0) _).putCell (gemmAddr r 1 0 1) _).cell (gemmAddr r tok 0 col) = _
      rcases fin2_cases tok with rfl | rfl <;> rcases fin2_cases col with rfl | rfl
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2.2),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2.2), DistState.cell_putCell]
      · rw [DistState.cell_putCell]
    · change ((((c2.mem.putCell (gemmAddr r 0 1 0) _).putCell (gemmAddr r 0 1 1) _).putCell
        (gemmAddr r 1 1 0) _).putCell (gemmAddr r 1 1 1) _).cell (gemmAddr r tok 1 col) = _
      rcases fin2_cases tok with rfl | rfl <;> rcases fin2_cases col with rfl | rfl
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2.2),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2.2), DistState.cell_putCell]
      · rw [DistState.cell_putCell]
  have hS9 := step_consScatter_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c8) (r := r) (v := vals r) (by simp [c8]) hGemm8 hNo8
  set c9 : Config PC := { c8 with
    mem := applyWrites c8.mem
      [(symmAddr 0 r 0, .of .bf16 (some (tsSlotOrder.eval ![vals r 0 0 0, vals r 0 1 0]))),
       (symmAddr 0 r 1, .of .bf16 (some (tsSlotOrder.eval ![vals r 0 0 1, vals r 0 1 1]))),
       (symmAddr 1 r 0, .of .bf16 (some (tsSlotOrder.eval ![vals r 1 0 0, vals r 1 1 0]))),
       (symmAddr 1 r 1, .of .bf16 (some (tsSlotOrder.eval ![vals r 1 0 1, vals r 1 1 1])))]
    history := c8.history ++ [.segment (tsCons r) { p | p ∈ consScatterReadAddrs r } { p | p ∈ consScatterWriteAddrs r }]
    pc := Function.update c8.pc (tsCons r) (some (.waiting (consPubReadyEmit sc r) [] (fun _ => .consWaitPeer))) }
  have hNo9 : ∀ x ∈ c9.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c9, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo8 x ho t; simp [Occurrence.event?]
  -- Step 10: cons r pubReadyEmit
  have hS10 := step_consPubReadyEmit_neg (sc := sc) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c9) (r := r) (by simp [c9]) rfl hNo9
  set c10 : Config PC := {
    mem := w.put c9.mem (symmReadyAddr (otherRank r) r) (.of .nat 1)
    history := c9.history ++ [.issued (tsCons r) (consPubReadyEmit sc r)]
    pending := []
    pc := Function.update c9.pc (tsCons r) (some (.ready .consWaitPeer)) }
  have hNo10 : ∀ x ∈ c10.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c10, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo9 x ho t; simp [Occurrence.event?, consPubReadyEmit]
  refine ⟨_, c10,
    .cons hS1 (.cons hS2 (.cons hS3 (.cons hS4 (.cons hS5
      (.cons hS6 (.cons hS7 (.cons hS8 (.cons hS9 (.cons hS10 (.nil c10)))))))))),
    rfl, hNo10, by simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, List.append_assoc],
    by simp [c10],
    fun a ha0 ha1 haC => by
      simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        Function.update_of_ne ha0, Function.update_of_ne ha1, Function.update_of_ne haC],
    fun dst col => ?_,
    by simp [c10, w.read_same],
    fun p hpG hpC hpF hpS hpSR => ?_⟩
  · have hneSR : symmAddr dst r col ≠ symmReadyAddr (otherRank r) r := fun e => by
      have := congrArg Addr.region e; simp [symmAddr, symmReadyAddr] at this
    change (w.put c9.mem (symmReadyAddr (otherRank r) r) _).cell (symmAddr dst r col) = _
    rw [w.read_other _ _ _ _ hneSR]
    have hEv : ∀ d c', tsSlotOrder.eval ![vals r d 0 c', vals r d 1 c'] =
        tsSlotOrder.eval (fun slot => vals r d slot c') := fun d c' => by simp [tsSlotOrder, ReduceOrder.eval]
    change ((((c8.mem.putCell (symmAddr 0 r 0) _).putCell (symmAddr 0 r 1) _).putCell
      (symmAddr 1 r 0) _).putCell (symmAddr 1 r 1) _).cell (symmAddr dst r col) = _
    rcases fin2_cases dst with rfl | rfl <;> rcases fin2_cases col with rfl | rfl
    · rw [DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
          DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
          DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).2.2),
          DistState.cell_putCell, hEv]
    · rw [DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
          DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
          DistState.cell_putCell, hEv]
    · rw [DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).2.2), DistState.cell_putCell, hEv]
    · rw [DistState.cell_putCell, hEv]
  · change (w.put c9.mem (symmReadyAddr (otherRank r) r) _).cell p = c0.mem.cell p
    rw [w.read_other _ _ _ _ hpSR]
    rw [show c9.mem.cell p = c8.mem.cell p from
      applyWrites_cell_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl <;> exact hpS _ _ rfl)]
    change (w.put (w.put c3.mem (cntAddr r) _) (flagAddr r) _).cell p = c0.mem.cell p
    rw [w.read_other _ _ _ _ hpF, w.read_other _ _ _ _ hpC]
    rw [show c3.mem.cell p = c2.mem.cell p from
      applyWrites_cell_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl | rfl <;> exact hpG rfl)]
    change (w.put c1.mem (cntAddr r) _).cell p = c0.mem.cell p
    rw [w.read_other _ _ _ _ hpC]
    exact applyWrites_cell_not_mem _ _ (by
      intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl | rfl | rfl <;> exact hpG rfl)

private theorem run_append {P : Type} {l : Launch P} {c1 c2 c3 : Config P} {s1 s2 : Schedule}
    (r1 : Run l c1 s1 c2) (r2 : Run l c2 s2 c3) : Run l c1 (s1 ++ s2) c3 := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-! ## 3. Dynamic S4 Scope-Downgrade Counterexample (`sys` → `gpu`) -/

/-- Dynamic S4 scope-downgrade counterexample (required `#196` acceptance):
when the cross-rank `symm_ready` handshake is downgraded from `.sys` to device scope `.gpu`,
from ANY `ClearedTSFlags s₀` (and arbitrary `reach`, `w`, `vals`), a 23-step execution reaches
a genuine signed `DataRace` on `symmAddr 1 0 0` between `tsCons 0`'s Phase 1 scatter store
and `tsCons 1`'s Phase 3 final-reduction load. Thus `¬ DRF (tsLaunch .gpu true reach w vals) s₀`. -/
theorem ts_scope_downgrade_not_drf (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ¬ DRF (tsLaunch .gpu Bool.true reach w vals) s₀ := by
  intro hDRF
  let l := tsLaunch .gpu Bool.true reach w vals
  let c0 := l.initial s₀
  -- Rank 0 runs 10 steps (history indices 0..9, all rank 0):
  obtain ⟨sched0, c10, hRun0, hPend10, hNo10, hHist10, _, hPc10Other, hSymm10, hSR10, hFrame10⟩ :=
    run_rank_scatter_prefix (sc := .gpu) (reach := reach) (w := w) (vals := vals) (c0 := c0) (r := 0)
      rfl (by intro x hx; simp [c0, Launch.initial] at hx)
      (by simp [c0, l, Launch.initial, tsLaunch_start_prod])
      (by simp [c0, l, Launch.initial, tsLaunch_start_prod])
      (by simp [c0, l, Launch.initial, tsLaunch_start_cons])
      (hClr.cntZero 0)
  -- Rank 1 runs 10 steps (history indices 10..19, all rank 1):
  have hCnt1_10 : c10.mem.cell (cntAddr 1) = .of .nat 0 := by
    rw [hFrame10 (cntAddr 1) (by simp [cntAddr]) (fun e => by cases cntAddr_inj e)
      (fun e => by have := congrArg Addr.region e; simp [cntAddr, flagAddr] at this)
      (fun d c e => by have := congrArg Addr.region e; simp [cntAddr, symmAddr] at this)
      (fun e => by have := congrArg Addr.region e; simp [cntAddr, symmReadyAddr] at this)]
    exact hClr.cntZero 1
  obtain ⟨sched1, c20, hRun1, hPend20, hNo20, hHist20, hPcC1, _, hSymm20_r1, _, hFrame20⟩ :=
    run_rank_scatter_prefix (sc := .gpu) (reach := reach) (w := w) (vals := vals) (c0 := c10) (r := 1)
      hPend10 hNo10
      (by rw [hPc10Other _ (fun e => by cases (tsProd_inj e).1) (fun e => by cases (tsProd_inj e).1)
            (tsProd_ne_tsCons 1 0 0)]; simp [c0, l, Launch.initial, tsLaunch_start_prod])
      (by rw [hPc10Other _ (fun e => by cases (tsProd_inj e).1) (fun e => by cases (tsProd_inj e).1)
            (tsProd_ne_tsCons 1 1 0)]; simp [c0, l, Launch.initial, tsLaunch_start_prod])
      (by rw [hPc10Other _ (tsProd_ne_tsCons 0 0 1).symm (tsProd_ne_tsCons 0 1 1).symm
            (fun e => by cases tsCons_inj e)]; simp [c0, l, Launch.initial, tsLaunch_start_cons])
      hCnt1_10
  -- Rank 1 cons 1 runs 3 more steps: waitPeerIdle (idx 20), waitPeerEmit .gpu (idx 21), finalReduce (idx 22)!
  have hS21 := step_consWaitPeerIdle_neg (sc := .gpu) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c20) (r := 1) hPcC1
  set c21 : Config PC := { c20 with
    history := c20.history ++ [.segment (tsCons 1) ∅ ∅]
    pc := Function.update c20.pc (tsCons 1) (some (.waiting (consWaitPeerEmit .gpu 1) [] (fun _ => .consFinalReduce))) }
  have hNo21 : ∀ x ∈ c21.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c21, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo20 x ho t; simp [Occurrence.event?]
  have hSR21 : c21.mem.cell (symmReadyAddr 1 (otherRank 1)) = .of .nat 1 := by
    change c20.mem.cell (symmReadyAddr 1 0) = .of .nat 1
    rw [hFrame20 (symmReadyAddr 1 0) (by simp [symmReadyAddr])
      (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)
      (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, flagAddr] at this)
      (fun d c e => by have := congrArg Addr.region e; simp [symmReadyAddr, symmAddr] at this)
      (fun e => by cases (symmReadyAddr_inj e).2)]
    exact hSR10
  have hS22 := step_consWaitPeerEmit_neg (sc := .gpu) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c21) (r := 1) (by simp [c21]) hSR21 hPend20 hNo21
  set c22 : Config PC := {
    mem := c21.mem
    history := c21.history ++ [.issued (tsCons 1) (consWaitPeerEmit .gpu 1)]
    pending := []
    pc := Function.update c21.pc (tsCons 1) (some (.ready .consFinalReduce)) }
  have hNo22 : ∀ x ∈ c22.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c22, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo21 x ho t; simp [Occurrence.event?, consWaitPeerEmit]
  have hSymm22 : ∀ src col : Fin 2,
      c22.mem.cell (symmAddr 1 src col) =
        .of .bf16 (some (tsSlotOrder.eval (fun slot => vals src 1 slot col))) := by
    intro src col
    change c20.mem.cell (symmAddr 1 src col) = _
    rcases fin2_cases src with rfl | rfl
    · rw [hFrame20 (symmAddr 1 0 col) (by simp [symmAddr])
        (fun e => by have := congrArg Addr.region e; simp [symmAddr, cntAddr] at this)
        (fun e => by have := congrArg Addr.region e; simp [symmAddr, flagAddr] at this)
        (fun d c e => by cases (symmAddr_inj e).2.1)
        (fun e => by have := congrArg Addr.region e; simp [symmAddr, symmReadyAddr] at this)]
      exact hSymm10 1 col
    · exact hSymm20_r1 1 col
  have hS23 := step_consFinalReduce_neg (sc := .gpu) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c22) (r := 1) (s := fun src col => tsSlotOrder.eval (fun slot => vals src 1 slot col))
    (by simp [c22]) hSymm22 hNo22
  set c23 : Config PC := { c22 with
    mem := applyWrites c22.mem
      [(outAddr 1 0, .of .bf16 (some ((tsRankOrder 1 (0, 0)).eval
          ![tsSlotOrder.eval (fun slot => vals 0 1 slot 0), tsSlotOrder.eval (fun slot => vals 1 1 slot 0)]))),
       (outAddr 1 1, .of .bf16 (some ((tsRankOrder 1 (0, 1)).eval
          ![tsSlotOrder.eval (fun slot => vals 0 1 slot 1), tsSlotOrder.eval (fun slot => vals 1 1 slot 1)])))]
    history := c22.history ++ [.segment (tsCons 1) { p | p ∈ consFinalReadAddrs 1 } { p | p ∈ consFinalWriteAddrs 1 }]
    pc := Function.update c22.pc (tsCons 1) none }
  have hRun23 : Run l c0 (sched0 ++ sched1 ++ [.agent (tsCons 1), .agent (tsCons 1), .agent (tsCons 1)]) c23 := by
    rw [List.append_assoc]
    exact run_append hRun0 (run_append hRun1 (.cons hS21 (.cons hS22 (.cons hS23 (.nil c23)))))
  apply hDRF _ _ hRun23
  -- Exact 23-element history: indices 0..9 belong to rank 0; indices 10..22 belong to rank 1!
  let hR0 : List Occurrence :=
    [.segment (tsProd 0 0) ∅ { p | p ∈ prodWriteAddrs 0 0 },
     .issued (tsProd 0 0) (prodRmwEmit Bool.true 0 0),
     .segment (tsProd 0 1) ∅ { p | p ∈ prodWriteAddrs 0 1 },
     .issued (tsProd 0 1) (prodRmwEmit Bool.true 0 1),
     .segment (tsProd 0 1) ∅ ∅,
     .issued (tsProd 0 1) (prodFlagEmit 0 1),
     .segment (tsCons 0) ∅ ∅,
     .issued (tsCons 0) (consWaitFlagEmit 0),
     .segment (tsCons 0) { p | p ∈ consScatterReadAddrs 0 } { p | p ∈ consScatterWriteAddrs 0 },
     .issued (tsCons 0) (consPubReadyEmit .gpu 0)]
  let hR1 : List Occurrence :=
    [.segment (tsProd 1 0) ∅ { p | p ∈ prodWriteAddrs 1 0 },
     .issued (tsProd 1 0) (prodRmwEmit Bool.true 1 0),
     .segment (tsProd 1 1) ∅ { p | p ∈ prodWriteAddrs 1 1 },
     .issued (tsProd 1 1) (prodRmwEmit Bool.true 1 1),
     .segment (tsProd 1 1) ∅ ∅,
     .issued (tsProd 1 1) (prodFlagEmit 1 1),
     .segment (tsCons 1) ∅ ∅,
     .issued (tsCons 1) (consWaitFlagEmit 1),
     .segment (tsCons 1) { p | p ∈ consScatterReadAddrs 1 } { p | p ∈ consScatterWriteAddrs 1 },
     .issued (tsCons 1) (consPubReadyEmit .gpu 1),
     .segment (tsCons 1) ∅ ∅,
     .issued (tsCons 1) (consWaitPeerEmit .gpu 1),
     .segment (tsCons 1) { p | p ∈ consFinalReadAddrs 1 } { p | p ∈ consFinalWriteAddrs 1 }]
  have hHist23 : c23.history = hR0 ++ hR1 := by
    have h0 : c0.history = [] := rfl
    simp [c23, c22, c21, hHist20, hHist10, h0, hR0, hR1]
  have hR0_len : hR0.length = 10 := rfl
  have hR0_props : ∀ x ∈ hR0,
      x.owner.rankOf = 0 ∧
      (∀ a, x.program? = some a → a.rankOf = 0) ∧
      (∀ a t s, x ≠ .delivered a t s) ∧
      (∀ ea b, x.event? = some ea → ea.2.bump? ≠ some b) := by
    intro x hx
    simp only [hR0, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals
      refine ⟨rfl, (fun a ha => by simp [Occurrence.program?] at ha; subst ha; rfl),
        (fun _ _ _ h => by cases h), fun ea b hEv hb => ?_⟩
      all_goals simp [Occurrence.event?, prodRmwEmit, prodFlagEmit, consWaitFlagEmit, consPubReadyEmit] at hEv
      all_goals try (subst hEv; simp [Event.bump?] at hb)
  have hR1_props : ∀ y ∈ hR1,
      y.owner.rankOf = 1 ∧
      (∀ a, y.program? = some a → a.rankOf = 1) ∧
      (∀ a t s, y ≠ .delivered a t s) ∧
      (∀ eb c m, y.event? = some eb → eb.2.acquireOf? = some (c, m) → ∃ o, m = .atomic .gpu o) := by
    intro y hy
    simp only [hR1, List.mem_cons, List.not_mem_nil, or_false] at hy
    rcases hy with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals
      refine ⟨rfl, (fun a ha => by simp [Occurrence.program?] at ha; subst ha; rfl),
        (fun _ _ _ h => by cases h), fun eb c m hEv hAcq => ?_⟩
      all_goals simp [Occurrence.event?, prodRmwEmit, prodFlagEmit, consWaitFlagEmit,
        consPubReadyEmit, consWaitPeerEmit] at hEv
      all_goals try (subst hEv; simp [Event.acquireOf?, AccessKind.reads] at hAcq; try exact ⟨_, hAcq.2.symm⟩)
  -- Master rank-crossing obstruction: NO DirectHB edge crosses from hR0 (i < 10) into hR1 (10 ≤ j)!
  have hNoCrossDir : ∀ i j, i < 10 → 10 ≤ j → ¬ DirectHB l c23.history (symmAddr 1 0 0) i j := by
    intro i j hi hj ⟨x, y, hx, hy, _, hCases⟩
    rw [hHist23] at hx hy
    have hxMem : x ∈ hR0 := by
      rw [List.getElem?_append_left (by rw [hR0_len]; omega)] at hx
      exact List.mem_of_getElem? hx
    have hyMem : y ∈ hR1 := by
      rw [List.getElem?_append_right (by rw [hR0_len]; omega)] at hy
      exact List.mem_of_getElem? hy
    obtain ⟨hRx, hPx, hNoDelX, hNoBumpX⟩ := hR0_props x hxMem
    obtain ⟨hRy, hPy, hNoDelY, hGpuAcqY⟩ := hR1_props y hyMem
    rcases hCases with ⟨a, hpa, hpb⟩ | hRound | ⟨a, t, _, hDel⟩ | ⟨ea, eb, c, m, hEvX, hEvY, _, _, hSync⟩ | hCount | hBar | hQuiet
    · have h0 := hPx a hpa; have h1 := hPy a hpb; rw [h0] at h1; cases h1
    · obtain ⟨_, _, _, _, _, _, _, _, hRos, _⟩ := hRound
      simp [l, tsLaunch] at hRos
    · exact hNoDelY a t _ hDel
    · have hOwnX : ea.1 = x.owner := by
        cases x <;> simp [Occurrence.event?, Occurrence.owner] at hEvX ⊢
        · exact (congrArg Prod.fst hEvX).symm
        · exact (congrArg Prod.fst hEvX).symm
      have hOwnY : eb.1 = y.owner := by
        cases y <;> simp [Occurrence.event?, Occurrence.owner] at hEvY ⊢
        · exact (congrArg Prod.fst hEvY).symm
        · exact (congrArg Prod.fst hEvY).symm
      obtain ⟨c', m1, m2, _, hAcq, hPairs⟩ := hSync
      obtain ⟨o, rfl⟩ := hGpuAcqY eb c' m2 hEvY hAcq
      cases m1 <;> simp [Mode.Pairs, Scope.covers, hOwnX, hOwnY, hRx, hRy] at hPairs
    · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hAtI, hBump, _⟩ := hCount
      rw [hHist23, List.getElem?_append_left (by omega)] at hAtI
      obtain ⟨x', hx', hEvX'⟩ := Option.bind_eq_some_iff.mp hAtI
      have hx'Mem : x' ∈ hR0 := List.mem_of_getElem? hx'
      exact (hR0_props x' hx'Mem).2.2.2 (a, ev) _ hEvX' hBump
    · obtain ⟨_, _, _, _, _, _, hDel, _⟩ := hBar
      rw [hHist23, List.getElem?_append_left (by omega)] at hDel
      exact (hR0_props _ (List.mem_of_getElem? hDel)).2.2.1 _ _ _ rfl
    · obtain ⟨_, _, _, _, _, _, _, _, hDel, _⟩ := hQuiet
      rw [hHist23, List.getElem?_append_left (by omega)] at hDel
      exact (hR0_props _ (List.mem_of_getElem? hDel)).2.2.1 _ _ _ rfl
  have hNoCrossHB : ∀ i j, HB l c23.history (symmAddr 1 0 0) i j → i < 10 → 10 ≤ j → False := by
    intro i j hHB
    induction hHB with
    | single d => intro hi hj; exact hNoCrossDir _ _ hi hj d
    | @tail b c _ d ih =>
      intro hi hj
      by_cases hb : b < 10
      · exact hNoCrossDir b c hb hj d
      · exact ih hi (by omega)
  refine ⟨8, 22,
    .segment (tsCons 0) { p | p ∈ consScatterReadAddrs 0 } { p | p ∈ consScatterWriteAddrs 0 },
    .segment (tsCons 1) { p | p ∈ consFinalReadAddrs 1 } { p | p ∈ consFinalWriteAddrs 1 },
    symmAddr 1 0 0, .store, .load, .plain, .plain,
    by decide, by rw [hHist23]; rfl, by rw [hHist23]; rfl,
    by simp [Occurrence.access, consScatterWriteAddrs],
    by simp [Occurrence.access, consFinalReadAddrs],
    Or.inl rfl, by simp [Mode.AtomicFor],
    fun hHB => hNoCrossHB 8 22 hHB (by decide) (by decide)⟩

/-- Corollary: device-scope downgrade breaks signed `Safe`. -/
theorem ts_scope_downgrade_not_safe (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ¬ Safe (tsLaunch .gpu Bool.true reach w vals) s₀ :=
  fun hSafe => ts_scope_downgrade_not_drf reach w vals s₀ hClr hSafe.2.1

/-- Corollary: device-scope downgrade breaks signed `ImplementsAll` for ANY postcondition `P`. -/
theorem ts_scope_downgrade_not_implementsAll (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) (P : Config PC → Prop) :
    ¬ ImplementsAll (tsLaunch .gpu Bool.true reach w vals) s₀ P :=
  fun hImpl => ts_scope_downgrade_not_safe reach w vals s₀ hClr hImpl.1

/-! ## 4. Additional Negative Control: Stale `flagAddr 0 = 1` Breaks `DRF` -/

/-- Starting with stale `flagAddr 0 = 1` (unrepaired host reset order) lets `tsCons 0` scatter
stale GEMM sentinels before any producer runs and reaches a 4-step `DataRace` on `gemmAddr 0 0 0 0`. -/
theorem ts_stale_flag_not_drf (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (v : Fin 2 → Fin 2 → Fin 2 → ℝ)
    (hStale : s₀.cell (flagAddr 0) = .of .nat 1)
    (hGemm : ∀ tok slot col : Fin 2, s₀.cell (gemmAddr 0 tok slot col) = .of .bf16 (some (v tok slot col))) :
    ¬ DRF (tsLaunch .sys Bool.true reach w vals) s₀ := by
  intro hDRF
  let l := tsLaunch .sys Bool.true reach w vals
  let c0 := l.initial s₀
  have hS1 := step_consWaitFlagIdle_neg (sc := .sys) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c0) (r := 0) (by simp [c0, l, Launch.initial, tsLaunch_start_cons])
  set c1 : Config PC := { c0 with
    history := c0.history ++ [.segment (tsCons 0) ∅ ∅]
    pc := Function.update c0.pc (tsCons 0) (some (.waiting (consWaitFlagEmit 0) [] (fun _ => .consScatter))) }
  have hNo1 : ∀ x ∈ c1.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c1, c0, Launch.initial] at hx; subst hx; simp [Occurrence.event?]
  have hS2 := step_consWaitFlagEmit_neg (sc := .sys) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c1) (r := 0) (by simp [c1]) hStale rfl hNo1
  set c2 : Config PC := {
    mem := s₀
    history := c1.history ++ [.issued (tsCons 0) (consWaitFlagEmit 0)]
    pending := []
    pc := Function.update c1.pc (tsCons 0) (some (.ready .consScatter)) }
  have hNo2 : ∀ x ∈ c2.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl <;> simp [Occurrence.event?, consWaitFlagEmit]
  have hS3 := step_consScatter_neg (sc := .sys) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c2) (r := 0) (v := v) (by simp [c2]) hGemm hNo2
  set c3 : Config PC := { c2 with
    mem := applyWrites s₀
      [(symmAddr 0 0 0, .of .bf16 (some (tsSlotOrder.eval ![v 0 0 0, v 0 1 0]))),
       (symmAddr 0 0 1, .of .bf16 (some (tsSlotOrder.eval ![v 0 0 1, v 0 1 1]))),
       (symmAddr 1 0 0, .of .bf16 (some (tsSlotOrder.eval ![v 1 0 0, v 1 1 0]))),
       (symmAddr 1 0 1, .of .bf16 (some (tsSlotOrder.eval ![v 1 0 1, v 1 1 1])))]
    history := c2.history ++ [.segment (tsCons 0) { p | p ∈ consScatterReadAddrs 0 } { p | p ∈ consScatterWriteAddrs 0 }]
    pc := Function.update c2.pc (tsCons 0) (some (.waiting (consPubReadyEmit .sys 0) [] (fun _ => .consWaitPeer))) }
  have hNo3 : ∀ x ∈ c3.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c3, c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl | rfl <;> simp [Occurrence.event?, consWaitFlagEmit]
  have hS4 := step_prodStore_neg (sc := .sys) (rep := Bool.true) (reach := reach) (w := w) (vals := vals)
    (c := c3) (r := 0) (s := 0)
    (by simp [c3, c2, c1, c0, Function.update_of_ne (tsProd_ne_tsCons 0 0 0), Launch.initial, l, tsLaunch_start_prod])
    hNo3
  set c4 : Config PC := { c3 with
    mem := applyWrites c3.mem
      [(gemmAddr 0 0 0 0, .of .bf16 (some (vals 0 0 0 0))),
       (gemmAddr 0 0 0 1, .of .bf16 (some (vals 0 0 0 1))),
       (gemmAddr 0 1 0 0, .of .bf16 (some (vals 0 1 0 0))),
       (gemmAddr 0 1 0 1, .of .bf16 (some (vals 0 1 0 1)))]
    history := c3.history ++ [.segment (tsProd 0 0) ∅ { p | p ∈ prodWriteAddrs 0 0 }]
    pc := Function.update c3.pc (tsProd 0 0) (some (.waiting (prodRmwEmit Bool.true 0 0) [] prodAfterRmw)) }
  have hRun4 : Run l c0 [.agent (tsCons 0), .agent (tsCons 0), .agent (tsCons 0), .agent (tsProd 0 0)] c4 :=
    .cons hS1 (.cons hS2 (.cons hS3 (.cons hS4 (.nil c4))))
  apply hDRF _ _ hRun4
  have hHist4 : c4.history =
      [.segment (tsCons 0) ∅ ∅,
       .issued (tsCons 0) (consWaitFlagEmit 0),
       .segment (tsCons 0) { p | p ∈ consScatterReadAddrs 0 } { p | p ∈ consScatterWriteAddrs 0 },
       .segment (tsProd 0 0) ∅ { p | p ∈ prodWriteAddrs 0 0 }] := by
    simp [c4, c3, c2, c1, c0, Launch.initial]
  refine ⟨2, 3,
    .segment (tsCons 0) { p | p ∈ consScatterReadAddrs 0 } { p | p ∈ consScatterWriteAddrs 0 },
    .segment (tsProd 0 0) ∅ { p | p ∈ prodWriteAddrs 0 0 },
    gemmAddr 0 0 0 0, .load, .store, .plain, .plain,
    by decide, by rw [hHist4]; rfl, by rw [hHist4]; rfl,
    by simp [Occurrence.access, consScatterReadAddrs],
    by simp [Occurrence.access, prodWriteAddrs],
    Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  have hDir : DirectHB l c4.history (gemmAddr 0 0 0 0) 2 3 := by
    cases hHB with
    | single d => exact d
    | tail h1 d2 =>
      have hlt1 := HB.lt h1
      have hlt2 := d2.choose_spec.choose_spec.2.2.1
      omega
  obtain ⟨x, y, hx, hy, _, hCases⟩ := hDir
  rw [hHist4] at hx hy; simp at hx hy; subst hx hy
  rcases hCases with ⟨a, hpx, hpy⟩ | hRound | ⟨a, t, hInit, _⟩ | ⟨a, b, c, m, hEvX, _⟩ | hCount | hBar | hQuiet
  · simp [Occurrence.program?] at hpx hpy
    exact tsProd_ne_tsCons 0 0 0 (hpy.trans hpx.symm)
  · obtain ⟨_, _, _, _, _, _, _, _, hRos, _⟩ := hRound; simp [l, tsLaunch] at hRos
  · simp [Occurrence.event?] at hInit
  · simp [Occurrence.event?] at hEvX
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hAt, _⟩ := hCount
    rw [hHist4] at hAt; simp [Occurrence.event?] at hAt
  · obtain ⟨_, _, _, _, _, _, hDel, _⟩ := hBar; rw [hHist4] at hDel; simp at hDel
  · obtain ⟨_, _, _, _, _, _, _, _, hDel, _⟩ := hQuiet; rw [hHist4] at hDel; simp at hDel

#axiomsClean ts_scope_downgrade_fails_scopeCheck
#axiomsClean ts_scope_downgrade_not_drf
#axiomsClean ts_scope_downgrade_not_safe
#axiomsClean ts_scope_downgrade_not_implementsAll
#axiomsClean ts_stale_flag_not_drf

/--
info: Trust assumptions used by ts_scope_downgrade_fails_scopeCheck:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_scope_downgrade_fails_scopeCheck

/--
info: Trust assumptions used by ts_scope_downgrade_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_scope_downgrade_not_drf

/--
info: Trust assumptions used by ts_scope_downgrade_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_scope_downgrade_not_implementsAll

end
end VeriTile.Bench.TileScale.MoeReduceRS.Proof
