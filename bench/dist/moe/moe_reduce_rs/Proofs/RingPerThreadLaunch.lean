import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.Assumptions
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 2: Per-Thread Whole Ring Kernel Launch & Run Invariant

Models `reduce_topk_reduce_scatter_ring_intra_node_kernel` (`moe_reduce_rs_fixed.py:626–731`)
together with the repaired producer branches (`moe_reduce_rs_fixed.py:243–249, 324–330`)
**beside** the unchanged signed D4 rows, replacing the A13 whole-CTA ring consumer reading
with **`T ≥ 2` explicit per-thread agents** (`ringThr r pid t := .thread (ringCta r pid) 0 t.val`,
`t : Fin T`) per ring consumer CTA `(r : Fin 2, pid : Fin 2)`.

## Model summary (honest scope)
- **Per-thread ring CTAs (no A13 whole-CTA collapsing):** each of the `2` ring CTAs per rank
  (`npid = 2`, `pid : Fin 2`, exercising `value == npid - 1`) consists of `T ≥ 2` independent
  thread agents `t : Fin T`. Every thread `t : Fin T` executes:
  1. `dl.wait(gemm_done_flag[r], EQ 1, gpu, acquire)` (`moe_reduce_rs_fixed.py:670`);
  2. Round `rid = 0` (`segment = peer r`): per-thread slice reduction of `gemm_out` into peer
     `symm_reduced_topk` (`moe_reduce_rs_fixed.py:693–705`, `moe_utils.py:413–438`);
  3. Intra-CTA `__syncthreads()` #1 (`moe_reduce_rs_fixed.py:724`, round `k = 1` on
     `ctaBar r pid := .phase (ringCta r pid) 0` with `T`-thread roster `ctaRoster T r pid`);
  4. Thread-0 elected `if thread_idx == 0:` (`moe_reduce_rs_fixed.py:725–730`): `rs_counter`
     `sys` `acq_rel` atomic add, and on `value == npid - 1` (`old == 1`),
     `libshmem_device.fence()` followed by `libshmem_device.signal_op(..., SET 1, peer)`;
  5. Closing intra-CTA `__syncthreads()` #2 (`moe_reduce_rs_fixed.py:731`, round `k = 2`);
  6. Round `rid = 1` (`segment = r`): thread-0 elected `if thread_idx == 0:`
     `libshmem_device.signal_wait_until(symm_signal[r, r], EQ 1)` (`:688–690`), followed by
     intra-CTA `__syncthreads()` #3 (`:691`, round `k = 3`);
  7. Round `rid = 1` per-thread slice reduction with `bias_ptr = symm_reduced_topk[r, r]`
     storing directly to `moe_out[r]` (`:706–721`);
  8. Round `rid = 1` pre-publish `__syncthreads()` #4 (`:724`, round `k = 4`), thread-0
     elected `rs_counter` RMW / `fence` / `signal_op` (`:725–730`), and closing
     `__syncthreads()` #5 (`:731`, round `k = 5`).
- **Scope boundary:** this is an unsigned abstract `Dist.Launch` model sitting **beside** the
  six signed D4 rows (which are unchanged and neither replaced nor implied as instances).
  Source correspondence to `moe_reduce_rs_fixed.py:626–731` is by manual inspection rather
  than Triton-distributed AST compilation; geometry is `num_ranks = 2`, `tokens_per_rank = 1`,
  `TOPK = 2`, `N_CHUNKS = 1`, `npid = 2`, `N = 2 * T` (`T ≥ 2` parametric); values are
  real-valued FP16 cells (no rounding modelled in the launch); cross-rank ring signal
  visibility retains the explicit signed assumptions A21 `d4_ring_signal_fence_cumulative`
  and A22 `d4_ring_signal_wait_acquire` in `RingPerThreadProofs.lean`.
-/

namespace VeriTile.Bench.MoeReduceRS.RingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

noncomputable section

/-! ## 1. Rank Pairing and Address Layout -/

/-- Peer rank on the 2-rank intra-node ring (`(r + 1) % 2`). -/
def peer (r : Fin 2) : Fin 2 := ⟨1 - r.val, by omega⟩

@[simp] theorem peer_peer (r : Fin 2) : peer (peer r) = r := by fin_cases r <;> rfl
theorem peer_ne (r : Fin 2) : peer r ≠ r := by fin_cases r <;> decide
theorem peer_inj {r₁ r₂ : Fin 2} (h : peer r₁ = peer r₂) : r₁ = r₂ := by
  have := congrArg peer h; simpa using this

/-- Post-GEMM input cell `gemm_out` on rank `r`, segment `seg`, top-k slot `slot`, CTA `pid`, thread `t`. -/
def gemmAddr (T : Nat) (r seg slot pid : Fin 2) (t : Fin T) : Addr :=
  ⟨.global r.val, "gemm_out", ((seg.val * 2 + slot.val) * 2 + pid.val) * T + t.val⟩

/-- Producer arrival counter `gemm_counter` on rank `r`. -/
def cntAddr (r : Fin 2) : Addr := ⟨.global r.val, "gemm_counter", 0⟩

/-- Producer-ready flag `gemm_done_flag` on rank `r`. -/
def flagAddr (r : Fin 2) : Addr := ⟨.global r.val, "gemm_done_flag", 0⟩

/-- Ring consumer CTA arrival counter `rs_counter[seg]` on rank `r`. -/
def rsCntAddr (r seg : Fin 2) : Addr := ⟨.global r.val, "rs_counter", seg.val⟩

/-- Symmetric NVSHMEM signal `symm_signal[seg]` on rank `r`. -/
def symmSigAddr (r seg : Fin 2) : Addr := ⟨.global r.val, "symm_signal", seg.val⟩

/-- Symmetric reduced top-k buffer `symm_reduced_topk` on rank `dst`, segment `seg`, CTA `pid`, thread `t`. -/
def symmBufAddr (T : Nat) (dst seg pid : Fin 2) (t : Fin T) : Addr :=
  ⟨.global dst.val, "symm_reduced_topk", (seg.val * 2 + pid.val) * T + t.val⟩

/-- Final ring output buffer `moe_out` on rank `r`, CTA `pid`, thread `t`. -/
def outAddr (T : Nat) (r pid : Fin 2) (t : Fin T) : Addr :=
  ⟨.global r.val, "moe_out", pid.val * T + t.val⟩

/-- Symmetric region predicate for `ringPTLaunch`. -/
def isSymm (reg : RegionName) : Bool :=
  reg == "symm_reduced_topk" || reg == "symm_signal"

/-- Membership in the D4 per-thread ring state footprint (used for the untouched-cell frame). -/
def IsRingPTCell (T : Nat) (p : Addr) : Prop :=
  (∃ r seg slot pid t, p = gemmAddr T r seg slot pid t) ∨
  (∃ r, p = cntAddr r) ∨
  (∃ r, p = flagAddr r) ∨
  (∃ r seg, p = rsCntAddr r seg) ∨
  (∃ r seg, p = symmSigAddr r seg) ∨
  (∃ dst seg pid t, p = symmBufAddr T dst seg pid t) ∨
  (∃ r pid t, p = outAddr T r pid t)

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

private theorem mul_add_inj {B a₁ b₁ a₂ b₂ : Nat} (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (h : a₁ * B + b₁ = a₂ * B + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hq : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) h
  rw [mul_add_div_eq hb₁, mul_add_div_eq hb₂] at hq
  have hr : (a₁ * B + b₁) % B = (a₂ * B + b₂) % B := congrArg (· % B) h
  rw [mul_add_mod_eq hb₁, mul_add_mod_eq hb₂] at hr
  exact ⟨hq, hr⟩

theorem gemmAddr_inj {T : Nat} {r₁ r₂ seg₁ seg₂ slot₁ slot₂ pid₁ pid₂ : Fin 2} {t₁ t₂ : Fin T}
    (h : gemmAddr T r₁ seg₁ slot₁ pid₁ t₁ = gemmAddr T r₂ seg₂ slot₂ pid₂ t₂) :
    r₁ = r₂ ∧ seg₁ = seg₂ ∧ slot₁ = slot₂ ∧ pid₁ = pid₂ ∧ t₁ = t₂ := by
  simp only [gemmAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨hr, hoff⟩ := h
  obtain ⟨hq1, ht⟩ := mul_add_inj t₁.isLt t₂.isLt hoff
  obtain ⟨hq2, hpid⟩ := mul_add_inj pid₁.isLt pid₂.isLt hq1
  obtain ⟨hseg, hslot⟩ := mul_add_inj slot₁.isLt slot₂.isLt hq2
  exact ⟨Fin.ext hr, Fin.ext hseg, Fin.ext hslot, Fin.ext hpid, Fin.ext ht⟩

theorem cntAddr_inj {r₁ r₂ : Fin 2} (h : cntAddr r₁ = cntAddr r₂) : r₁ = r₂ := by
  simp only [cntAddr, Addr.mk.injEq, Space.global.injEq] at h; exact Fin.ext h.1

theorem flagAddr_inj {r₁ r₂ : Fin 2} (h : flagAddr r₁ = flagAddr r₂) : r₁ = r₂ := by
  simp only [flagAddr, Addr.mk.injEq, Space.global.injEq] at h; exact Fin.ext h.1

theorem rsCntAddr_inj {r₁ r₂ seg₁ seg₂ : Fin 2} (h : rsCntAddr r₁ seg₁ = rsCntAddr r₂ seg₂) :
    r₁ = r₂ ∧ seg₁ = seg₂ := by
  simp only [rsCntAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem symmSigAddr_inj {r₁ r₂ seg₁ seg₂ : Fin 2} (h : symmSigAddr r₁ seg₁ = symmSigAddr r₂ seg₂) :
    r₁ = r₂ ∧ seg₁ = seg₂ := by
  simp only [symmSigAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem symmBufAddr_inj {T : Nat} {d₁ d₂ s₁ s₂ p₁ p₂ : Fin 2} {t₁ t₂ : Fin T}
    (h : symmBufAddr T d₁ s₁ p₁ t₁ = symmBufAddr T d₂ s₂ p₂ t₂) :
    d₁ = d₂ ∧ s₁ = s₂ ∧ p₁ = p₂ ∧ t₁ = t₂ := by
  simp only [symmBufAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨hd, hoff⟩ := h
  obtain ⟨hq, ht⟩ := mul_add_inj t₁.isLt t₂.isLt hoff
  obtain ⟨hs, hp⟩ := mul_add_inj p₁.isLt p₂.isLt hq
  exact ⟨Fin.ext hd, Fin.ext hs, Fin.ext hp, Fin.ext ht⟩

theorem outAddr_inj {T : Nat} {r₁ r₂ p₁ p₂ : Fin 2} {t₁ t₂ : Fin T}
    (h : outAddr T r₁ p₁ t₁ = outAddr T r₂ p₂ t₂) :
    r₁ = r₂ ∧ p₁ = p₂ ∧ t₁ = t₂ := by
  simp only [outAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨hr, hoff⟩ := h
  obtain ⟨hp, ht⟩ := mul_add_inj t₁.isLt t₂.isLt hoff
  exact ⟨Fin.ext hr, Fin.ext hp, Fin.ext ht⟩

/-! ## 2. Thread-Agent Global Segment Helper (`FootprintSound`) -/

private theorem threadGlobalUpdate_eq_setView (c : Cta) (t : Nat) (σ σ' : DistState)
    (hRanks : σ'.numRanks = σ.numRanks) (hCtx : σ'.context = σ.context)
    (hNonVis : ∀ p, ¬ ViewName.Visible (.thread c 0 t) p → σ'.cell p = σ.cell p) :
    ∃ b : BlockState, σ' = σ.setView (.thread c 0 t) b := by
  let b : BlockState := {
    mem := fun n i => σ'.cell (ViewName.address (.thread c 0 t) n i)
    regs := (σ.view (.thread c 0 t)).regs
    pids := (σ.view (.thread c 0 t)).pids
    undef := (σ.view (.thread c 0 t)).undef
    numPids := (σ.view (.thread c 0 t)).numPids
  }
  refine ⟨b, ?_⟩
  have h1 : (σ.setView (.thread c 0 t) b).numRanks = σ.numRanks := rfl
  have h2 : (σ.setView (.thread c 0 t) b).cell = σ'.cell := by
    funext p
    by_cases hv : ViewName.Visible (.thread c 0 t) p
    · have hsub := σ.subView_mem_after_write (w := .thread c 0 t) (r := .thread c 0 t)
        (cw := c) (cr := c) rfl rfl b p hv hv
      rw [(σ.setSubView (.thread c 0 t) b).subView_mem_visible (a := .thread c 0 t) (c := c) rfl p hv] at hsub
      change (σ.setSubView (.thread c 0 t) b).cell p = σ'.cell p
      rw [hsub]
      simp only [b, ViewName.address_name]
    · change (σ.setSubView (.thread c 0 t) b).cell p = σ'.cell p
      rw [σ.cell_setSubView_of_not_visible (.thread c 0 t) b p hv, hNonVis p hv]
  have h3 : (σ.setView (.thread c 0 t) b).context = σ.context := by
    funext a
    by_cases ha : a = .thread c 0 t
    · subst ha
      change (σ.setSubView (.thread c 0 t) b).context (.thread c 0 t) = σ.context (.thread c 0 t)
      have hself : (σ.setSubView (.thread c 0 t) (σ.subView (.thread c 0 t))).context (.thread c 0 t) =
          σ.context (.thread c 0 t) :=
        congrArg (fun s : DistState => s.context (.thread c 0 t)) (σ.setSubView_subView (.thread c 0 t))
      exact hself
    · exact σ.context_setSubView_ne ha b
  cases σ; cases σ'; dsimp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  cases hset : ({ numRanks := _, cell := _, context := _ } : DistState).setView (.thread c 0 t) b
  rw [hset] at h1 h2 h3
  dsimp only at h1 h2 h3
  subst h1; subst h2; subst h3; rfl

/-- Build a `FootprintSound` global-memory functional segment for thread agent `.thread c 0 t`. -/
def mkThreadGlobalSeg (c : Cta) (t : Nat) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell) : Segment where
  agent := .thread c 0 t
  run σ := some { σ with cell := fun p => if memW p then upd σ p else σ.cell p }
  reads _ := R
  writes _ := {p | memW p = true}

theorem mkThreadGlobalSeg_footprintSound (c : Cta) (t : Nat) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell)
    (hGlobal : ∀ p, memW p = true → ∃ rk, p.space = .global rk)
    (hDet : ∀ σ₁ σ₂, (∀ p ∈ R, σ₁.cell p = σ₂.cell p) → ∀ p, memW p = true → upd σ₁ p = upd σ₂ p) :
    (mkThreadGlobalSeg c t R memW upd).FootprintSound where
  frame σ σ' h := by
    cases h
    intro p hp
    have hf : memW p = false := Bool.eq_false_iff.mpr hp
    simp [hf]
  confined σ σ' h := by
    cases h
    refine ⟨threadGlobalUpdate_eq_setView c t σ _ rfl rfl (fun p hnv => ?_),
      fun a _ _ => by unfold DistState.SameLocal; cases a <;> rfl⟩
    dsimp only
    cases hm : memW p with
    | false => simp
    | true =>
      obtain ⟨rk, hrk⟩ := hGlobal p hm
      have hvis : ViewName.Visible (.thread c 0 t) p := by
        cases p with
        | mk sp reg idx =>
          simp only at hrk; subst hrk
          exact ViewName.visible_global (.thread c 0 t) rk reg idx
      exact (hnv hvis).elim
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · have hm : memW p = true := hp
      dsimp only; simp only [hm, ↓reduceIte]
      exact hDet σ₁ σ₂ hag p hm
    · dsimp only [mkThreadGlobalSeg] at hloc ⊢
      have h1 : DistState.SameLocal (.thread c 0 t) σ₁
          { σ₁ with cell := fun p => if memW p = true then upd σ₁ p else σ₁.cell p } := rfl
      have h2 : DistState.SameLocal (.thread c 0 t) σ₂
          { σ₂ with cell := fun p => if memW p = true then upd σ₂ p else σ₂.cell p } := rfl
      unfold DistState.SameLocal at hloc h1 h2 ⊢
      rw [← h1, ← h2, ← hloc]

/-- Idle segment for thread agent `.thread c 0 t`. -/
def thrIdleSeg (c : Cta) (t : Nat) : Segment :=
  mkThreadGlobalSeg c t ∅ (fun _ => false) (fun σ p => σ.cell p)

theorem thrIdleSeg_footprintSound (c : Cta) (t : Nat) : (thrIdleSeg c t).FootprintSound :=
  mkThreadGlobalSeg_footprintSound c t ∅ (fun _ => false) _ (fun _ h => by cases h) (fun _ _ _ _ h => by cases h)

/-- Extract the real value of an FP16 cell (`0` if not an `.fp16` value). -/
def fp16Real : MemCell → ℝ
  | .of .fp16 (some x) => x
  | _ => 0

@[simp] theorem fp16Real_of (x : ℝ) : fp16Real (.of .fp16 (some x)) = x := rfl

/-! ## 3. Agents, CTA Barrier Roster, and Per-Thread Segments -/

/-- Producer CTA `(r, j)` on rank `r` (`j : Fin 2`). -/
def prodCta (r j : Fin 2) : Cta := ⟨r.val, [0, j.val]⟩

/-- Ring consumer CTA `(r, pid)` on rank `r` (`pid : Fin 2`, `npid = 2`). -/
def ringCta (r pid : Fin 2) : Cta := ⟨r.val, [1, pid.val]⟩

/-- Elected thread agent of producer CTA `(r, j)`. -/
def prodAgent (r j : Fin 2) : Agent := .thread (prodCta r j) 0 0

/-- Explicit per-thread agent `t : Fin T` of ring consumer CTA `(r, pid)`. -/
def ringThr {T : Nat} (r pid : Fin 2) (t : Fin T) : Agent := .thread (ringCta r pid) 0 t.val

/-- Intra-CTA `__syncthreads()` phase barrier counter for ring CTA `(r, pid)`. -/
def ctaBar (r pid : Fin 2) : Counter := .phase (ringCta r pid) 0

/-- Exact `T`-thread barrier roster for ring CTA `(r, pid)`. -/
def ctaRoster (T : Nat) (r pid : Fin 2) : List Agent :=
  List.ofFn (fun t : Fin T => ringThr r pid t)

theorem prodAgent_inj {r₁ r₂ j₁ j₂ : Fin 2} (h : prodAgent r₁ j₁ = prodAgent r₂ j₂) :
    r₁ = r₂ ∧ j₁ = j₂ := by
  simp only [prodAgent, prodCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem ringThr_inj {T : Nat} {r₁ r₂ p₁ p₂ : Fin 2} {t₁ t₂ : Fin T}
    (h : ringThr r₁ p₁ t₁ = ringThr r₂ p₂ t₂) : r₁ = r₂ ∧ p₁ = p₂ ∧ t₁ = t₂ := by
  simp only [ringThr, ringCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1.1, Fin.ext h.1.2, Fin.ext h.2⟩

theorem prodAgent_ne_ringThr {T : Nat} (r₁ j r₂ pid : Fin 2) (t : Fin T) :
    prodAgent r₁ j ≠ ringThr r₂ pid t := by
  intro h; simp [prodAgent, ringThr, prodCta, ringCta] at h

theorem ctaBar_inj {r₁ r₂ p₁ p₂ : Fin 2} (h : ctaBar r₁ p₁ = ctaBar r₂ p₂) :
    r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [ctaBar, ringCta, Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

@[simp] theorem ctaRoster_length (T : Nat) (r pid : Fin 2) : (ctaRoster T r pid).length = T := by
  simp [ctaRoster]

theorem mem_ctaRoster_iff {T : Nat} {r pid : Fin 2} {a : Agent} :
    a ∈ ctaRoster T r pid ↔ ∃ t : Fin T, a = ringThr r pid t := by
  simp [ctaRoster, List.mem_ofFn, eq_comm]

theorem ringThr_mem_ctaRoster {T : Nat} (r pid : Fin 2) (t : Fin T) :
    ringThr r pid t ∈ ctaRoster T r pid :=
  mem_ctaRoster_iff.mpr ⟨t, rfl⟩

theorem ctaRoster_nodup (T : Nat) (r pid : Fin 2) : (ctaRoster T r pid).Nodup := by
  unfold ctaRoster
  rw [List.nodup_ofFn]
  intro t₁ t₂ h
  exact (ringThr_inj h).2.2

/-- Launch roster: only `ctaBar r pid` has a roster, equal to all `T` threads of CTA `(r, pid)`. -/
def ptRoster (T : Nat) : Counter → Option (List Agent)
  | .phase ⟨r, [1, pid]⟩ 0 =>
      if h : r < 2 ∧ pid < 2 then some (ctaRoster T ⟨r, h.1⟩ ⟨pid, h.2⟩) else none
  | _ => none

@[simp] theorem ptRoster_ctaBar (T : Nat) (r pid : Fin 2) :
    ptRoster T (ctaBar r pid) = some (ctaRoster T r pid) := by
  simp [ptRoster, ctaBar, ringCta, r.isLt, pid.isLt]

theorem ptRoster_eq_some_iff {T : Nat} {c : Counter} {ms : List Agent} :
    ptRoster T c = some ms ↔ ∃ r pid : Fin 2, c = ctaBar r pid ∧ ms = ctaRoster T r pid := by
  constructor
  · intro h
    cases c with
    | phase cta ph =>
      rcases cta with ⟨r, pids⟩
      cases ph with
      | zero =>
        match pids with
        | [1, pid] =>
          simp only [ptRoster] at h
          split at h
          · rename_i hb; cases h
            exact ⟨⟨r, hb.1⟩, ⟨pid, hb.2⟩, rfl, rfl⟩
          · cases h
        | [] | [_] | _ :: _ :: _ :: _ | 0 :: _ | (_ + 2) :: _ => simp [ptRoster] at h
      | succ _ => simp [ptRoster] at h
    | _ => simp [ptRoster] at h
  · rintro ⟨r, pid, rfl, rfl⟩; exact ptRoster_ctaBar T r pid

/-- Launched actor identifier (`4` producer threads + `4 * T` ring consumer threads). -/
inductive PTWho (T : Nat) where
  | prod (r j : Fin 2)
  | ring (r pid : Fin 2) (t : Fin T)
  deriving DecidableEq

def PTWho.agent {T : Nat} : PTWho T → Agent
  | .prod r j => prodAgent r j
  | .ring r pid t => ringThr r pid t

def ptWho? (T : Nat) : Agent → Option (PTWho T)
  | .thread ⟨r, [0, j]⟩ 0 0 =>
      if h : r < 2 ∧ j < 2 then some (.prod ⟨r, h.1⟩ ⟨j, h.2⟩) else none
  | .thread ⟨r, [1, pid]⟩ 0 t =>
      if h : r < 2 ∧ pid < 2 ∧ t < T then some (.ring ⟨r, h.1⟩ ⟨pid, h.2.1⟩ ⟨t, h.2.2⟩) else none
  | _ => none

theorem ptWho?_agent {T : Nat} (w : PTWho T) : ptWho? T w.agent = some w := by
  cases w with
  | prod r j => simp [ptWho?, PTWho.agent, prodAgent, prodCta, r.isLt, j.isLt]
  | ring r pid t => simp [ptWho?, PTWho.agent, ringThr, ringCta, r.isLt, pid.isLt, t.isLt]

theorem eq_of_ptWho? {T : Nat} {a : Agent} {w : PTWho T} (h : ptWho? T a = some w) : a = w.agent := by
  unfold ptWho? at h
  split at h <;> (try split at h) <;> cases h <;> rfl

/-- Decoder for producer `(r, j)`'s GEMM output cells (`seg = j`, all `slot, pid, t`). -/
def decodeProdGemm (T : Nat) (r j : Fin 2) (a : Addr) : Option (Fin 2 × Fin 2 × Fin T) :=
  if a.space == .global r.val && a.region == "gemm_out" then
    let t := a.offset % T
    let q1 := a.offset / T
    let pid := q1 % 2
    let q2 := q1 / 2
    let slot := q2 % 2
    let seg := q2 / 2
    if h : seg = j.val ∧ slot < 2 ∧ pid < 2 ∧ t < T then
      some (⟨slot, h.2.1⟩, ⟨pid, h.2.2.1⟩, ⟨t, h.2.2.2⟩)
    else none
  else none

theorem decodeProdGemm_eq_some_iff {T : Nat} {r j : Fin 2} {a : Addr} {slot pid : Fin 2} {t : Fin T} :
    decodeProdGemm T r j a = some (slot, pid, t) ↔ a = gemmAddr T r j slot pid t := by
  constructor
  · intro h
    unfold decodeProdGemm at h
    split at h
    · rename_i hc
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      dsimp only at h
      split at h
      · rename_i hb
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        rcases a with ⟨sp, reg, idx⟩
        simp only at hc hb
        obtain ⟨rfl, rfl⟩ := hc
        simp only [gemmAddr, Addr.mk.injEq, true_and]
        have h1 : (j.val * 2 + idx / T / 2 % 2) = idx / T / 2 := by
          rw [← hb.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
        have h2 : (idx / T / 2 * 2 + idx / T % 2) = idx / T := by
          rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
        have h3 : (idx / T * T + idx % T) = idx := by
          rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
        rw [h1, h2, h3]
      · cases h
    · cases h
  · rintro rfl
    have ht : (gemmAddr T r j slot pid t).offset % T = t.val := mul_add_mod_eq t.isLt
    have hq1 : (gemmAddr T r j slot pid t).offset / T = (j.val * 2 + slot.val) * 2 + pid.val :=
      mul_add_div_eq t.isLt
    have hpid : ((j.val * 2 + slot.val) * 2 + pid.val) % 2 = pid.val := mul_add_mod_eq pid.isLt
    have hq2 : ((j.val * 2 + slot.val) * 2 + pid.val) / 2 = j.val * 2 + slot.val :=
      mul_add_div_eq pid.isLt
    have hslot : (j.val * 2 + slot.val) % 2 = slot.val := mul_add_mod_eq slot.isLt
    have hseg : (j.val * 2 + slot.val) / 2 = j.val := mul_add_div_eq slot.isLt
    have hb : j.val = j.val ∧ slot.val < 2 ∧ pid.val < 2 ∧ t.val < T :=
      ⟨rfl, slot.isLt, pid.isLt, t.isLt⟩
    simp only [decodeProdGemm, ht, hq1, hpid, hq2, hslot, hseg]
    simp [gemmAddr, hb]

/-- Producer GEMM store segment: writes `gemmAddr T r j slot pid t := vals r j slot pid t`. -/
def prodStoreSeg (T : Nat) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (r j : Fin 2) : Segment :=
  mkThreadGlobalSeg (prodCta r j) 0 ∅
    (fun a => (decodeProdGemm T r j a).isSome)
    (fun σ a => match decodeProdGemm T r j a with
      | some (slot, pid, t) => .of .fp16 (some (vals r j slot pid t))
      | none => σ.cell a)

theorem prodStoreSeg_footprintSound (T : Nat) (vals r j) :
    (prodStoreSeg T vals r j).FootprintSound := by
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha
    cases hd : decodeProdGemm T r j a with
    | none => simp [hd] at ha
    | some u =>
      rcases u with ⟨slot, pid, t⟩
      rw [decodeProdGemm_eq_some_iff.mp hd]; exact ⟨r.val, rfl⟩
  · intro _ _ _ a ha
    cases hd : decodeProdGemm T r j a with
    | none => simp [hd] at ha
    | some _ => rfl

/-- Producer plain counter reset segment (`tl.store(counter_ptr, 0)` at `:249`/`:330`). -/
def prodResetSeg (r j : Fin 2) : Segment :=
  mkThreadGlobalSeg (prodCta r j) 0 ∅ (fun a => a == cntAddr r) (fun _ _ => .of .nat 0)

theorem prodResetSeg_footprintSound (r j : Fin 2) : (prodResetSeg r j).FootprintSound := by
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha; simp only [beq_iff_eq] at ha; rw [ha]; exact ⟨r.val, rfl⟩
  · intro _ _ _ _ _; rfl

/-- Round `rid = 0` per-thread slice reduction (`moe_reduce_rs_fixed.py:693–705`, `moe_utils.py:429–438`). -/
def ringR0Seg (T : Nat) (r pid : Fin 2) (t : Fin T) : Segment :=
  mkThreadGlobalSeg (ringCta r pid) t.val
    { gemmAddr T r (peer r) 0 pid t, gemmAddr T r (peer r) 1 pid t }
    (fun a => a == symmBufAddr T (peer r) (peer r) pid t)
    (fun σ _ =>
      let v0 := fp16Real (σ.cell (gemmAddr T r (peer r) 0 pid t))
      let v1 := fp16Real (σ.cell (gemmAddr T r (peer r) 1 pid t))
      .of .fp16 (some (v0 + v1)))

theorem ringR0Seg_footprintSound (T : Nat) (r pid : Fin 2) (t : Fin T) :
    (ringR0Seg T r pid t).FootprintSound := by
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha; simp only [beq_iff_eq] at ha; rw [ha]; exact ⟨(peer r).val, rfl⟩
  · intro σ₁ σ₂ hag _ _
    have h0 : σ₁.cell (gemmAddr T r (peer r) 0 pid t) = σ₂.cell (gemmAddr T r (peer r) 0 pid t) :=
      hag _ (by simp)
    have h1 : σ₁.cell (gemmAddr T r (peer r) 1 pid t) = σ₂.cell (gemmAddr T r (peer r) 1 pid t) :=
      hag _ (by simp)
    simp only [h0, h1]

/-- Round `rid = 1` per-thread slice reduction with `bias_ptr` (`moe_reduce_rs_fixed.py:706–721`). -/
def ringR1Seg (T : Nat) (r pid : Fin 2) (t : Fin T) : Segment :=
  mkThreadGlobalSeg (ringCta r pid) t.val
    { gemmAddr T r r 0 pid t, gemmAddr T r r 1 pid t, symmBufAddr T r r pid t }
    (fun a => a == outAddr T r pid t)
    (fun σ _ =>
      let v0 := fp16Real (σ.cell (gemmAddr T r r 0 pid t))
      let v1 := fp16Real (σ.cell (gemmAddr T r r 1 pid t))
      let bias := fp16Real (σ.cell (symmBufAddr T r r pid t))
      .of .fp16 (some ((v0 + v1) + bias)))

theorem ringR1Seg_footprintSound (T : Nat) (r pid : Fin 2) (t : Fin T) :
    (ringR1Seg T r pid t).FootprintSound := by
  apply mkThreadGlobalSeg_footprintSound
  · intro a ha; simp only [beq_iff_eq] at ha; rw [ha]; exact ⟨r.val, rfl⟩
  · intro σ₁ σ₂ hag _ _
    have h0 : σ₁.cell (gemmAddr T r r 0 pid t) = σ₂.cell (gemmAddr T r r 0 pid t) := hag _ (by simp)
    have h1 : σ₁.cell (gemmAddr T r r 1 pid t) = σ₂.cell (gemmAddr T r r 1 pid t) := hag _ (by simp)
    have hb : σ₁.cell (symmBufAddr T r r pid t) = σ₂.cell (symmBufAddr T r r pid t) := hag _ (by simp)
    simp only [h0, h1, hb]

/-! ## 4. Program Counters, Emissions, Programs, and `ringPTLaunch` -/

/-- Producer program counter. -/
inductive ProdPC where
  | prodStore
  | prodSetFlag
  | prodResetCnt
  | prodDone
  deriving DecidableEq

/-- Per-thread ring consumer program counter (`moe_reduce_rs_fixed.py:666–731`). -/
inductive RingPC where
  | rWaitFlag
  | r0Compute
  | r0Bar1Wait
  | r0RsRmw
  | r0Fence
  | r0Signal
  | r0Bar2Arr
  | r0Bar2Wait
  | r1WaitSig
  | r1Bar3Arr
  | r1Bar3Wait
  | r1Compute
  | r1Bar4Wait
  | r1RsRmw
  | r1Fence
  | r1Signal
  | r1Bar5Arr
  | r1Bar5Wait
  | rDone
  deriving DecidableEq

/-- Combined program counter for `ringPTLaunch`. -/
inductive PTPC where
  | prod (p : ProdPC)
  | ring (p : RingPC)
  deriving DecidableEq

-- Producer emissions
def cntRmwEm (r j : Fin 2) : Emission :=
  ⟨prodAgent r j, .bump ⟨.word (cntAddr r), .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

def prodCntCont : List (Option MemCell) → PTPC
  | [some (.of .nat 1)] => .prod .prodSetFlag
  | _ => .prod .prodDone

def flagSetEm (persist : Bool) (r j : Fin 2) : Emission :=
  ⟨prodAgent r j,
    .bump ⟨.word (flagAddr r), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩, .noValue⟩

-- Ring thread emissions
def waitFlagEm {T : Nat} (r pid : Fin 2) (t : Fin T) : Emission :=
  ⟨ringThr r pid t, .wait (.word (flagAddr r)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def barArrEm {T : Nat} (r pid : Fin 2) (t : Fin T) : Emission :=
  ⟨ringThr r pid t, .bump ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩, .noValue⟩

def barWaitEm (T : Nat) (r pid : Fin 2) (t : Fin T) (k : Nat) : Emission :=
  ⟨ringThr r pid t, .wait (ctaBar r pid) .ge (k * T) (.atomic .cta .acquire), .noValue⟩

def rsCntRmwEm {T : Nat} (r pid : Fin 2) (t : Fin T) (seg : Fin 2) : Emission :=
  ⟨ringThr r pid t, .bump ⟨.word (rsCntAddr r seg), .add, 1, .atomic .sys .acqRel⟩, .noValue⟩

def fenceEm {T : Nat} (r pid : Fin 2) (t : Fin T) : Emission :=
  ⟨ringThr r pid t, .fence (.shmem .release), .noValue⟩

def sigSetEm {T : Nat} (r pid : Fin 2) (t : Fin T) (seg : Fin 2) : Emission :=
  ⟨ringThr r pid t, .bump ⟨.word (symmSigAddr (peer r) seg), .set, 1, .shmem .release⟩, .noValue⟩

def waitSigEm {T : Nat} (r pid : Fin 2) (t : Fin T) : Emission :=
  ⟨ringThr r pid t, .wait (.word (symmSigAddr r r)) .eq 1 (.shmem .acquire), .noValue⟩

def r0RsCont : List (Option MemCell) → PTPC
  | [some (.of .nat 1)] => .ring .r0Fence
  | _ => .ring .r0Bar2Arr

def r1RsCont : List (Option MemCell) → PTPC
  | [some (.of .nat 1)] => .ring .r1Fence
  | _ => .ring .r1Bar5Arr

/-- Next emission of a ring consumer thread at stage `p : RingPC`. -/
def ringNext (T : Nat) (r pid : Fin 2) (t : Fin T) : RingPC → Next PTPC
  | .rWaitFlag => .emitGroup (waitFlagEm r pid t) [] (fun _ => .ring .r0Compute)
  | .r0Compute => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r0Bar1Wait)
  | .r0Bar1Wait =>
      .emitGroup (barWaitEm T r pid t 1) [] (fun _ => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
  | .r0RsRmw => .emitGroup (rsCntRmwEm r pid t (peer r)) [] r0RsCont
  | .r0Fence => .emitGroup (fenceEm r pid t) [] (fun _ => .ring .r0Signal)
  | .r0Signal => .emitGroup (sigSetEm r pid t (peer r)) [] (fun _ => .ring .r0Bar2Arr)
  | .r0Bar2Arr => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r0Bar2Wait)
  | .r0Bar2Wait =>
      .emitGroup (barWaitEm T r pid t 2) [] (fun _ => if t.val == 0 then .ring .r1WaitSig else .ring .r1Bar3Arr)
  | .r1WaitSig => .emitGroup (waitSigEm r pid t) [] (fun _ => .ring .r1Bar3Arr)
  | .r1Bar3Arr => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r1Bar3Wait)
  | .r1Bar3Wait => .emitGroup (barWaitEm T r pid t 3) [] (fun _ => .ring .r1Compute)
  | .r1Compute => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r1Bar4Wait)
  | .r1Bar4Wait =>
      .emitGroup (barWaitEm T r pid t 4) [] (fun _ => if t.val == 0 then .ring .r1RsRmw else .ring .r1Bar5Arr)
  | .r1RsRmw => .emitGroup (rsCntRmwEm r pid t r) [] r1RsCont
  | .r1Fence => .emitGroup (fenceEm r pid t) [] (fun _ => .ring .r1Signal)
  | .r1Signal => .emitGroup (sigSetEm r pid t r) [] (fun _ => .ring .r1Bar5Arr)
  | .r1Bar5Arr => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r1Bar5Wait)
  | .r1Bar5Wait => .emitGroup (barWaitEm T r pid t 5) [] (fun _ => .ring .rDone)
  | .rDone => .finish

/-- Producer program (`persist = false` ordinary `gpu` release; `true` persistent `sys` release). -/
def prodProg (T : Nat) (persist : Bool) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ)
    (r j : Fin 2) : AgentProgram PTPC where
  segment
    | .prod .prodStore => prodStoreSeg T vals r j
    | .prod .prodResetCnt => prodResetSeg r j
    | _ => thrIdleSeg (prodCta r j) 0
  next pc _ :=
    match pc with
    | .prod .prodStore => .emitGroup (cntRmwEm r j) [] prodCntCont
    | .prod .prodSetFlag => .emitGroup (flagSetEm persist r j) [] (fun _ => .prod .prodResetCnt)
    | _ => .finish

/-- Whole-body per-thread ring consumer program for thread `(r, pid, t)`. -/
def ringThrProg (T : Nat) (r pid : Fin 2) (t : Fin T) : AgentProgram PTPC where
  segment
    | .ring .r0Compute => ringR0Seg T r pid t
    | .ring .r1Compute => ringR1Seg T r pid t
    | _ => thrIdleSeg (ringCta r pid) t.val
  next pc _ :=
    match pc with
    | .ring p => ringNext T r pid t p
    | .prod _ => .finish

def idleProg (a : Agent) : AgentProgram PTPC where
  segment _ := { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Complete per-thread D4 ring `Dist.Launch` (`T ≥ 2` threads per ring CTA, `2` ring CTAs/rank,
`2` repaired producer CTAs/rank, explicit `T`-thread CTA barrier rosters). -/
def ringPTLaunch (T : Nat) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) : Launch PTPC where
  program a :=
    match ptWho? T a with
    | some (.prod r j) => prodProg T persist vals r j
    | some (.ring r pid t) => ringThrProg T r pid t
    | none => idleProg a
  start a :=
    match ptWho? T a with
    | some (.prod _ _) => some (.prod .prodStore)
    | some (.ring _ _ _) => some (.ring .rWaitFlag)
    | none => none
  symm := isSymm
  reach := reach
  gridRank _ := 2
  abstractInitial _ := 0
  roster := ptRoster T
  cells := w

theorem ringPTLaunch_prog_prod (T persist reach w vals r j) :
    (ringPTLaunch T persist reach w vals).program (prodAgent r j) = prodProg T persist vals r j := by
  unfold ringPTLaunch; dsimp only
  change (match ptWho? T (PTWho.prod (T := T) r j).agent with
    | some (.prod r j) => prodProg T persist vals r j
    | some (.ring r pid t) => ringThrProg T r pid t
    | none => idleProg (PTWho.prod (T := T) r j).agent) = _
  rw [ptWho?_agent]

theorem ringPTLaunch_prog_ring (T persist reach w vals r pid t) :
    (ringPTLaunch T persist reach w vals).program (ringThr r pid t) = ringThrProg T r pid t := by
  unfold ringPTLaunch; dsimp only
  change (match ptWho? T (PTWho.ring r pid t).agent with
    | some (.prod r j) => prodProg T persist vals r j
    | some (.ring r pid t) => ringThrProg T r pid t
    | none => idleProg (PTWho.ring r pid t).agent) = _
  rw [ptWho?_agent]

/-! ## 5. Unconditional `SoundLaunch` (including `RosterDiscipline` on 5-Round `T`-Thread CTA Barriers) -/

/-- Number of `ctaBar` arrivals already fired by a ring thread at stage `p : RingPC`. -/
def barArrAt : RingPC → Nat
  | .rWaitFlag | .r0Compute => 0
  | .r0Bar1Wait | .r0RsRmw | .r0Fence | .r0Signal | .r0Bar2Arr => 1
  | .r0Bar2Wait | .r1WaitSig | .r1Bar3Arr => 2
  | .r1Bar3Wait | .r1Compute => 3
  | .r1Bar4Wait | .r1RsRmw | .r1Fence | .r1Signal | .r1Bar5Arr => 4
  | .r1Bar5Wait | .rDone => 5

/-- Whether a ring thread at `p : RingPC` has already passed its `barArrAt p`-th barrier wait. -/
def waitPassedAt : RingPC → Bool
  | .r0RsRmw | .r0Fence | .r0Signal | .r0Bar2Arr
  | .r1WaitSig | .r1Bar3Arr
  | .r1Compute
  | .r1RsRmw | .r1Fence | .r1Signal | .r1Bar5Arr
  | .rDone => true
  | _ => false

private theorem ringNext_props {T : Nat} {r pid : Fin 2} {t : Fin T} {p : RingPC}
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    (hnx : ringNext T r pid t p = .emitGroup h tl k) :
    tl = [] ∧ h.actor = ringThr r pid t ∧ (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ vs, ∃ p' : RingPC, k vs = .ring p') := by
  cases p <;> simp only [ringNext] at hnx
  all_goals try cases hnx
  all_goals refine ⟨rfl, rfl, fun tr he => ?_, fun vs => ?_⟩
  all_goals first
    | (simp [waitFlagEm, barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm, waitSigEm] at he)
    | exact ⟨_, rfl⟩
    | (split <;> exact ⟨_, rfl⟩)
    | (unfold r0RsCont; split <;> exact ⟨_, rfl⟩)
    | (unfold r1RsCont; split <;> exact ⟨_, rfl⟩)

private theorem trace_arrivals_append_one (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c + if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

private theorem ringNext_barStep {T : Nat} {r pid : Fin 2} {t : Fin T} {p : RingPC}
    {h : Emission} {k : List (Option MemCell) → PTPC} {tr : Trace} {vs : List (Option MemCell)} {p' : RingPC}
    (hnx : ringNext T r pid t p = .emitGroup h [] k)
    (hk : k vs = .ring p')
    (harr : Trace.arrivals tr (ringThr r pid t) (ctaBar r pid) = barArrAt p)
    (hwp : waitPassedAt p = true →
      (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p * T) (.atomic .cta .acquire)) ∈ tr) :
    Trace.arrivals (tr ++ [(h.actor, h.event)]) (ringThr r pid t) (ctaBar r pid) = barArrAt p' ∧
    (waitPassedAt p' = true →
      (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p' * T) (.atomic .cta .acquire)) ∈
        tr ++ [(h.actor, h.event)]) := by
  rw [trace_arrivals_append_one]
  cases p <;> simp only [ringNext] at hnx <;> (try cases hnx)
  · cases hk; exact ⟨by simp [waitFlagEm, Event.bump?, harr, barArrAt], fun h => by cases h⟩
  · cases hk; exact ⟨by simp [barArrEm, Event.bump?, harr, barArrAt], fun h => by cases h⟩
  · cases hcond : (t.val == 0) <;> simp only [hcond, ↓reduceIte, Bool.false_eq_true] at hk <;>
      (cases hk; exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
        fun _ => by simp [barWaitEm, barArrAt]⟩)
  · unfold r0RsCont at hk; split at hk <;>
      (cases hk; exact ⟨by rw [harr]; simp [rsCntRmwEm, Event.bump?, ctaBar, barArrAt],
        fun _ => List.mem_append_left _ (hwp rfl)⟩)
  · cases hk; exact ⟨by simp [fenceEm, Event.bump?, harr, barArrAt],
      fun _ => List.mem_append_left _ (hwp rfl)⟩
  · cases hk; exact ⟨by rw [harr]; simp [sigSetEm, Event.bump?, ctaBar, barArrAt],
      fun _ => List.mem_append_left _ (hwp rfl)⟩
  · cases hk; exact ⟨by simp [barArrEm, Event.bump?, harr, barArrAt], fun h => by cases h⟩
  · cases hcond : (t.val == 0) <;> simp only [hcond, ↓reduceIte, Bool.false_eq_true] at hk <;>
      (cases hk; exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
        fun _ => by simp [barWaitEm, barArrAt]⟩)
  · cases hk; exact ⟨by simp [waitSigEm, Event.bump?, harr, barArrAt],
      fun _ => List.mem_append_left _ (hwp rfl)⟩
  · cases hk; exact ⟨by simp [barArrEm, Event.bump?, harr, barArrAt], fun h => by cases h⟩
  · cases hk; exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
      fun _ => by simp [barWaitEm, barArrAt]⟩
  · cases hk; exact ⟨by simp [barArrEm, Event.bump?, harr, barArrAt], fun h => by cases h⟩
  · cases hcond : (t.val == 0) <;> simp only [hcond, ↓reduceIte, Bool.false_eq_true] at hk <;>
      (cases hk; exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
        fun _ => by simp [barWaitEm, barArrAt]⟩)
  · unfold r1RsCont at hk; split at hk <;>
      (cases hk; exact ⟨by rw [harr]; simp [rsCntRmwEm, Event.bump?, ctaBar, barArrAt],
        fun _ => List.mem_append_left _ (hwp rfl)⟩)
  · cases hk; exact ⟨by simp [fenceEm, Event.bump?, harr, barArrAt],
      fun _ => List.mem_append_left _ (hwp rfl)⟩
  · cases hk; exact ⟨by rw [harr]; simp [sigSetEm, Event.bump?, ctaBar, barArrAt],
      fun _ => List.mem_append_left _ (hwp rfl)⟩
  · cases hk; exact ⟨by simp [barArrEm, Event.bump?, harr, barArrAt], fun h => by cases h⟩
  · cases hk; exact ⟨by simp [barWaitEm, Event.bump?, harr, barArrAt],
      fun _ => by simp [barWaitEm, barArrAt]⟩

private theorem ringNext_rosterStep {T : Nat} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {r pid : Fin 2} {t : Fin T} {p : RingPC}
    {h : Emission} {k : List (Option MemCell) → PTPC} {tr : Trace}
    (hnx : ringNext T r pid t p = .emitGroup h [] k)
    (harr : Trace.arrivals tr (ringThr r pid t) (ctaBar r pid) = barArrAt p)
    (hwp : waitPassedAt p = true →
      (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p * T) (.atomic .cta .acquire)) ∈ tr) :
    ∀ c, c.IsBarrier →
      (∀ b, h.event.bump? = some b → b.counter = c →
        ∃ members m, (ringPTLaunch T persist reach w vals).roster c = some members ∧ members.Nodup ∧
          (ringPTLaunch T persist reach w vals).initialCount c = 0 ∧
          h.actor ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr h.actor c = 0 ∨
            ∃ m', (h.actor, .wait c .ge (Trace.arrivals tr h.actor c * members.length) m') ∈ tr)) ∧
      (∀ cmp n m members, h.event = .wait c cmp n m →
        (ringPTLaunch T persist reach w vals).roster c = some members →
        h.actor ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr h.actor c ∧
          n = Trace.arrivals tr h.actor c * members.length) := by
  intro c hbar
  cases p <;> simp only [ringNext] at hnx <;> (try cases hnx)
  · exact ⟨fun b hb => by simp [waitFlagEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [waitFlagEm] at hw; rcases hw with ⟨rfl, _⟩; exact hbar.elim⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    exact ⟨ctaRoster T r pid, .atomic .cta .release, ptRoster_ctaBar T r pid,
      ctaRoster_nodup T r pid, rfl, ringThr_mem_ctaRoster r pid t, rfl, .inl harr⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptRoster T (ctaBar r pid) = some ms at hro; rw [ptRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm, barArrAt] at harr ⊢
    exact ⟨ringThr_mem_ctaRoster r pid t, rfl, by rw [harr]; decide, by rw [harr, ctaRoster_length]⟩
  · exact ⟨fun b hb hbc => by simp [rsCntRmwEm, Event.bump?] at hb; subst hb; subst hbc; exact hbar.elim,
      fun _ _ _ _ hw _ => by simp [rsCntRmwEm] at hw⟩
  · exact ⟨fun b hb _ => by simp [fenceEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [fenceEm] at hw⟩
  · exact ⟨fun b hb hbc => by simp [sigSetEm, Event.bump?] at hb; subst hb; subst hbc; exact hbar.elim,
      fun _ _ _ _ hw _ => by simp [sigSetEm] at hw⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    dsimp only [barArrEm, barArrAt] at harr hwp ⊢
    exact ⟨ctaRoster T r pid, .atomic .cta .release, ptRoster_ctaBar T r pid,
      ctaRoster_nodup T r pid, rfl, ringThr_mem_ctaRoster r pid t, rfl,
      .inr ⟨.atomic .cta .acquire, by rw [harr, ctaRoster_length]; exact hwp rfl⟩⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptRoster T (ctaBar r pid) = some ms at hro; rw [ptRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm, barArrAt] at harr ⊢
    exact ⟨ringThr_mem_ctaRoster r pid t, rfl, by rw [harr]; decide, by rw [harr, ctaRoster_length]⟩
  · exact ⟨fun b hb _ => by simp [waitSigEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [waitSigEm] at hw; rcases hw with ⟨rfl, _⟩; exact hbar.elim⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    dsimp only [barArrEm, barArrAt] at harr hwp ⊢
    exact ⟨ctaRoster T r pid, .atomic .cta .release, ptRoster_ctaBar T r pid,
      ctaRoster_nodup T r pid, rfl, ringThr_mem_ctaRoster r pid t, rfl,
      .inr ⟨.atomic .cta .acquire, by rw [harr, ctaRoster_length]; exact hwp rfl⟩⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptRoster T (ctaBar r pid) = some ms at hro; rw [ptRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm, barArrAt] at harr ⊢
    exact ⟨ringThr_mem_ctaRoster r pid t, rfl, by rw [harr]; decide, by rw [harr, ctaRoster_length]⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    dsimp only [barArrEm, barArrAt] at harr hwp ⊢
    exact ⟨ctaRoster T r pid, .atomic .cta .release, ptRoster_ctaBar T r pid,
      ctaRoster_nodup T r pid, rfl, ringThr_mem_ctaRoster r pid t, rfl,
      .inr ⟨.atomic .cta .acquire, by rw [harr, ctaRoster_length]; exact hwp rfl⟩⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptRoster T (ctaBar r pid) = some ms at hro; rw [ptRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm, barArrAt] at harr ⊢
    exact ⟨ringThr_mem_ctaRoster r pid t, rfl, by rw [harr]; decide, by rw [harr, ctaRoster_length]⟩
  · exact ⟨fun b hb hbc => by simp [rsCntRmwEm, Event.bump?] at hb; subst hb; subst hbc; exact hbar.elim,
      fun _ _ _ _ hw _ => by simp [rsCntRmwEm] at hw⟩
  · exact ⟨fun b hb _ => by simp [fenceEm, Event.bump?] at hb,
      fun _ _ _ _ hw _ => by simp [fenceEm] at hw⟩
  · exact ⟨fun b hb hbc => by simp [sigSetEm, Event.bump?] at hb; subst hb; subst hbc; exact hbar.elim,
      fun _ _ _ _ hw _ => by simp [sigSetEm] at hw⟩
  · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by simp [barArrEm] at hw⟩
    simp only [barArrEm, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    dsimp only [barArrEm, barArrAt] at harr hwp ⊢
    exact ⟨ctaRoster T r pid, .atomic .cta .release, ptRoster_ctaBar T r pid,
      ctaRoster_nodup T r pid, rfl, ringThr_mem_ctaRoster r pid t, rfl,
      .inr ⟨.atomic .cta .acquire, by rw [harr, ctaRoster_length]; exact hwp rfl⟩⟩
  · refine ⟨fun b hb _ => by simp [barWaitEm, Event.bump?] at hb, fun cmp n m ms hw hro => ?_⟩
    simp only [barWaitEm, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    change ptRoster T (ctaBar r pid) = some ms at hro; rw [ptRoster_ctaBar] at hro; cases hro
    dsimp only [barWaitEm, barArrAt] at harr ⊢
    exact ⟨ringThr_mem_ctaRoster r pid t, rfl, by rw [harr]; decide, by rw [harr, ctaRoster_length]⟩

/-- Unconditional structural invariant (holds from ANY initial `DistState`) proving `SoundLaunch`. -/
structure PTUInv (T : Nat) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (c : Config PTPC) : Prop where
  noPending : c.pending = []
  otherNone : ∀ a, ptWho? T a = none → c.pc a = none
  histOwners : ∀ o ∈ c.history,
    (∃ r j, o.program? = some (prodAgent r j) ∧ o.owner = prodAgent r j) ∨
    (∃ (r pid : Fin 2) (t : Fin T), o.program? = some (ringThr r pid t) ∧ o.owner = ringThr r pid t)
  prodCursor : ∀ r j,
    (c.pc (prodAgent r j) = none) ∨
    (∃ p : ProdPC, c.pc (prodAgent r j) = some (.ready (.prod p))) ∨
    (c.pc (prodAgent r j) = some (.waiting (cntRmwEm r j) [] prodCntCont)) ∨
    (c.pc (prodAgent r j) = some (.waiting (flagSetEm persist r j) [] (fun _ => .prod .prodResetCnt)))
  ringCursor : ∀ r pid (t : Fin T),
    (c.pc (ringThr r pid t) = none ∧
      Trace.arrivals c.trace (ringThr r pid t) (ctaBar r pid) = 5) ∨
    (∃ p : RingPC, c.pc (ringThr r pid t) = some (.ready (.ring p)) ∧
      Trace.arrivals c.trace (ringThr r pid t) (ctaBar r pid) = barArrAt p ∧
      (waitPassedAt p = true →
        (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p * T) (.atomic .cta .acquire)) ∈ c.trace)) ∨
    (∃ p : RingPC, ∃ h k, c.pc (ringThr r pid t) = some (.waiting h [] k) ∧
      ringNext T r pid t p = .emitGroup h [] k ∧
      Trace.arrivals c.trace (ringThr r pid t) (ctaBar r pid) = barArrAt p ∧
      (waitPassedAt p = true →
        (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p * T) (.atomic .cta .acquire)) ∈ c.trace))
  rosters : RosterDiscipline (ringPTLaunch T persist reach w vals) c.trace

private theorem trace_of_append_seg (h : History) (a : Agent) (R W : Set Addr) :
    (h ++ [Occurrence.segment a R W]).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  simp [List.filterMap_append, Occurrence.event?]

private theorem trace_of_append_issued (h : History) (a : Agent) (e : Emission) :
    (h ++ [Occurrence.issued a e]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ [(e.actor, e.event)] := by
  simp [List.filterMap_append, Occurrence.event?]

private theorem rosterDiscipline_append_one {P : Type} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      (∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length)) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hbar
  cases post using List.reverseRecOn with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := heq
    have hsplit := List.append_inj_right' heq' rfl
    have hpre := List.append_inj_left' heq' rfl
    cases hsplit; subst hpre
    exact hnew c hbar
  | append_singleton p' z =>
    have hEq' : tr ++ [x] = (pre ++ y :: p') ++ [z] := by simpa [List.append_assoc] using heq
    have htr : tr = pre ++ y :: p' := List.append_inj_left' hEq' rfl
    exact hprev pre y p' htr c hbar

private theorem prod_event_not_barrier {persist : Bool} {r j : Fin 2} {e : Emission}
    (he : e = cntRmwEm r j ∨ e = flagSetEm persist r j) :
    (∀ b, e.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, e.event = .wait c cmp n m → ¬ c.IsBarrier) := by
  rcases he with rfl | rfl <;>
    refine ⟨fun b hb => ?_, fun c cmp n m hw => by cases hw⟩ <;>
    (simp [cntRmwEm, flagSetEm, Event.bump?] at hb; subst hb; exact id)

private theorem ptuInv_init (T : Nat) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (s₀ : DistState) :
    PTUInv T persist reach w vals ((ringPTLaunch T persist reach w vals).initial s₀) where
  noPending := rfl
  otherNone a ha := by simp [Launch.initial, ringPTLaunch, ha]
  histOwners o ho := by simp [Launch.initial] at ho
  prodCursor r j := .inr (.inl ⟨.prodStore, by
    show ((match ptWho? T (PTWho.prod (T := T) r j).agent with
      | some (.prod _ _) => some (PTPC.prod .prodStore) | some (.ring _ _ _) => some (PTPC.ring .rWaitFlag) | none => none).map Cursor.ready) = _
    rw [ptWho?_agent]; rfl⟩)
  ringCursor r pid t := .inr (.inl ⟨.rWaitFlag, by
    show ((match ptWho? T (PTWho.ring r pid t).agent with
      | some (.prod _ _) => some (PTPC.prod .prodStore) | some (.ring _ _ _) => some (PTPC.ring .rWaitFlag) | none => none).map Cursor.ready) = _
    rw [ptWho?_agent]; rfl, rfl, fun h => by cases h⟩)
  rosters pre x post heq := by simp [Launch.initial, Machine.trace] at heq

private theorem ptuInv_step {T : Nat} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s u : Config PTPC} {ch : Choice}
    (inv : PTUInv T persist reach w vals s) (st : step (ringPTLaunch T persist reach w vals) s ch u) :
    PTUInv T persist reach w vals u := by
  cases st with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC hseg hown _ _ =>
    have htr : (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace :=
      trace_of_append_seg s.history a _ _
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      refine ⟨inv.noPending, ?_, ?_, ?_, ?_, ?_⟩
      · intro b hb
        have hne : b ≠ who.agent := fun e => by subst e; rw [ptWho?_agent] at hb; cases hb
        change Function.update s.pc who.agent _ b = none
        rw [Function.update_of_ne hne]; exact inv.otherNone b hb
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact inv.histOwners o ho
        · cases who with
          | prod r j => exact .inl ⟨r, j, rfl, rfl⟩
          | ring r pid t => exact .inr ⟨r, pid, t, rfl, rfl⟩
      · intro r j
        by_cases hme : who = .prod r j
        · subst hme
          dsimp only [PTWho.agent] at atPC ⊢
          rw [Function.update_self, ringPTLaunch_prog_prod]
          have hcur := inv.prodCursor r j; rw [atPC] at hcur
          rcases hcur with h | ⟨p', hpc'⟩ | h | h
          · cases h
          · cases hpc'
            cases p' with
            | prodStore => exact .inr (.inr (.inl rfl))
            | prodSetFlag => exact .inr (.inr (.inr rfl))
            | prodResetCnt => exact .inl rfl
            | prodDone => exact .inl rfl
          · cases h
          · cases h
        · have hne : prodAgent r j ≠ who.agent := fun e => hme (by
            have := ptWho?_agent (PTWho.prod (T := T) r j)
            rw [show (PTWho.prod (T := T) r j).agent = prodAgent r j from rfl, e, ptWho?_agent] at this
            exact Option.some.inj this)
          change (Function.update s.pc who.agent _ (prodAgent r j) = none) ∨ _
          simp only [Function.update_of_ne hne]; exact inv.prodCursor r j
      · intro r pid t
        change (Function.update s.pc who.agent _ (ringThr r pid t) = none ∧
          Trace.arrivals ((s.history ++ [Occurrence.segment who.agent (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?) _ _ = _) ∨
          (∃ p : RingPC, Function.update s.pc who.agent _ (ringThr r pid t) = some (.ready (.ring p)) ∧
            Trace.arrivals ((s.history ++ [Occurrence.segment who.agent (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?) _ _ = barArrAt p ∧
            (waitPassedAt p = true →
              (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p * T) (.atomic .cta .acquire)) ∈
                (s.history ++ [Occurrence.segment who.agent (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?)) ∨
          (∃ p : RingPC, ∃ h k, Function.update s.pc who.agent _ (ringThr r pid t) = some (.waiting h [] k) ∧
            ringNext T r pid t p = .emitGroup h [] k ∧
            Trace.arrivals ((s.history ++ [Occurrence.segment who.agent (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?) _ _ = barArrAt p ∧
            (waitPassedAt p = true →
              (ringThr r pid t, .wait (ctaBar r pid) .ge (barArrAt p * T) (.atomic .cta .acquire)) ∈
                (s.history ++ [Occurrence.segment who.agent (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?))
        rw [htr]
        by_cases hme : who = .ring r pid t
        · subst hme
          dsimp only [PTWho.agent] at atPC ⊢
          rw [Function.update_self, ringPTLaunch_prog_ring]
          have hcur := inv.ringCursor r pid t; rw [atPC] at hcur
          rcases hcur with ⟨h, _⟩ | ⟨p', hpc', harr, hwp⟩ | ⟨_, _, _, h, _⟩
          · cases h
          · cases hpc'
            cases hnx : ringNext T r pid t p' with
            | finish =>
              have hrDone : p' = .rDone := by cases p' <;> simp [ringNext] at hnx; rfl
              subst hrDone
              exact .inl ⟨by simp [ringThrProg, hnx, Next.cursor], harr⟩
            | emitGroup h' tl' k' =>
              obtain ⟨rfl, -, -, -⟩ := ringNext_props hnx
              exact .inr (.inr ⟨p', h', k', by simp [ringThrProg, hnx, Next.cursor], hnx, harr, hwp⟩)
          · cases h
        · have hne : ringThr r pid t ≠ who.agent := fun e => hme (by
            have := ptWho?_agent (PTWho.ring r pid t)
            rw [show (PTWho.ring r pid t).agent = ringThr r pid t from rfl, e, ptWho?_agent] at this
            exact Option.some.inj this)
          rw [Function.update_of_ne hne]
          exact inv.ringCursor r pid t
      · change RosterDiscipline _ ((s.history ++ [Occurrence.segment who.agent (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?)
        rw [htr]
        exact inv.rosters
  | @fire a h tl k final vs atPC _ events =>
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      have htl : tl = [] := by
        cases who with
        | prod r j =>
          dsimp only [PTWho.agent] at atPC
          have hc := inv.prodCursor r j; rw [atPC] at hc
          rcases hc with hc | ⟨_, hc⟩ | hc | hc <;> (try cases hc) <;> rfl
        | ring r pid t =>
          dsimp only [PTWho.agent] at atPC
          have hc := inv.ringCursor r pid t; rw [atPC] at hc
          rcases hc with ⟨hc, _⟩ | ⟨_, hc, _⟩ | ⟨_, _, _, hc, _⟩
          · cases hc
          · cases hc
          · cases hc; rfl
      subst htl
      cases events with
      | @cons _ _ _ _ v _ _ _ _ _ _ fstep rest =>
        cases rest with
        | nil =>
          have hnoInit : ∀ tr, h.event ≠ .initiate tr := by
            cases who with
            | prod r j =>
              dsimp only [PTWho.agent] at atPC
              have hc := inv.prodCursor r j; rw [atPC] at hc
              rcases hc with hc | ⟨_, hc⟩ | hc | hc <;> (try cases hc) <;> simp [cntRmwEm, flagSetEm]
            | ring r pid t =>
              dsimp only [PTWho.agent] at atPC
              have hc := inv.ringCursor r pid t; rw [atPC] at hc
              rcases hc with ⟨hc, _⟩ | ⟨_, hc, _⟩ | ⟨p', _, _, hc, hnx, _⟩
              · cases hc
              · cases hc
              · cases hc; exact (ringNext_props hnx).2.2.1
          have htr' : (s.history ++ [Occurrence.issued who.agent h]).filterMap Occurrence.event? =
              s.trace ++ [(h.actor, h.event)] := trace_of_append_issued s.history who.agent h
          have hact : h.actor = who.agent := by
            cases who with
            | prod r j =>
              dsimp only [PTWho.agent] at atPC
              have hc := inv.prodCursor r j; rw [atPC] at hc
              rcases hc with hc | ⟨_, hc⟩ | hc | hc <;> (try cases hc) <;> rfl
            | ring r pid t =>
              dsimp only [PTWho.agent] at atPC
              have hc := inv.ringCursor r pid t; rw [atPC] at hc
              rcases hc with ⟨hc, _⟩ | ⟨_, hc, _⟩ | ⟨p', _, _, hc, hnx, _⟩
              · cases hc
              · cases hc
              · cases hc; exact (ringNext_props hnx).2.1
          refine ⟨by cases fstep with | initiate => exact (hnoInit _ rfl).elim | _ => exact inv.noPending, ?_, ?_, ?_, ?_, ?_⟩
          · intro b hb
            have hne : b ≠ who.agent := fun e => by subst e; rw [ptWho?_agent] at hb; cases hb
            dsimp only [Config.pc]
            rw [Function.update_of_ne hne]; exact inv.otherNone b hb
          · intro o ho
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact inv.histOwners o ho
            · cases who with
              | prod r j => exact .inl ⟨r, j, rfl, hact⟩
              | ring r pid t => exact .inr ⟨r, pid, t, rfl, hact⟩
          · intro r j
            dsimp only [Config.pc]
            by_cases hme : who = .prod r j
            · subst hme
              dsimp only [PTWho.agent] at atPC ⊢
              rw [Function.update_self]
              have hc := inv.prodCursor r j; rw [atPC] at hc
              rcases hc with hc | ⟨_, hc⟩ | hc | hc
              · cases hc
              · cases hc
              · cases hc
                have hcont : ∃ p' : ProdPC, prodCntCont [v] = .prod p' := by
                  unfold prodCntCont; split <;> exact ⟨_, rfl⟩
                obtain ⟨p', hp'⟩ := hcont
                exact .inr (.inl ⟨p', by rw [hp']⟩)
              · cases hc; exact .inr (.inl ⟨.prodResetCnt, rfl⟩)
            · have hne : prodAgent r j ≠ who.agent := fun e => hme (by
                have := ptWho?_agent (PTWho.prod (T := T) r j)
                rw [show (PTWho.prod (T := T) r j).agent = prodAgent r j from rfl, e, ptWho?_agent] at this
                exact Option.some.inj this)
              rw [Function.update_of_ne hne]
              exact inv.prodCursor r j
          · intro r pid t
            dsimp only [Config.pc, Config.toMachine, Machine.trace]
            rw [htr']
            by_cases hme : who = .ring r pid t
            · subst hme
              dsimp only [PTWho.agent] at atPC ⊢
              rw [Function.update_self]
              have hc := inv.ringCursor r pid t; rw [atPC] at hc
              rcases hc with ⟨hc, _⟩ | ⟨_, hc, _⟩ | ⟨p', _, _, hc, hnx, harr, hwp⟩
              · cases hc
              · cases hc
              · cases hc
                obtain ⟨p'', hp''⟩ := (ringNext_props hnx).2.2.2 [v]
                obtain ⟨harr', hwp'⟩ := ringNext_barStep hnx hp'' harr hwp
                exact .inr (.inl ⟨p'', by rw [hp''], harr', hwp'⟩)
            · have hne : ringThr r pid t ≠ who.agent := fun e => hme (by
                have := ptWho?_agent (PTWho.ring r pid t)
                rw [show (PTWho.ring r pid t).agent = ringThr r pid t from rfl, e, ptWho?_agent] at this
                exact Option.some.inj this)
              have hne_act : h.actor ≠ ringThr r pid t := by rw [hact]; exact Ne.symm hne
              rw [Function.update_of_ne hne, trace_arrivals_append_one, if_neg (fun hm => hne_act hm.1), Nat.add_zero]
              rcases inv.ringCursor r pid t with ⟨h1, h2⟩ | ⟨pc', h1, h2, h3⟩ | ⟨pc', h1, k', h2, h3, h4, h5⟩
              · exact .inl ⟨h1, h2⟩
              · exact .inr (.inl ⟨pc', h1, h2, fun hw' => List.mem_append_left _ (h3 hw')⟩)
              · exact .inr (.inr ⟨pc', h1, k', h2, h3, h4, fun hw' => List.mem_append_left _ (h5 hw')⟩)
          · change RosterDiscipline _ ((s.history ++ [Occurrence.issued who.agent h]).filterMap Occurrence.event?)
            rw [htr']
            apply rosterDiscipline_append_one inv.rosters
            cases who with
            | prod r j =>
              dsimp only [PTWho.agent] at atPC
              intro c hbar
              have hc := inv.prodCursor r j; rw [atPC] at hc
              have he : h = cntRmwEm r j ∨ h = flagSetEm persist r j := by
                rcases hc with hc | ⟨_, hc⟩ | hc | hc <;> (try cases hc)
                · exact .inl rfl
                · exact .inr rfl
              obtain ⟨hnb, hnw⟩ := prod_event_not_barrier he
              exact ⟨fun b hb hbc => (hnb b hb (hbc ▸ hbar)).elim,
                fun cmp n m _ hw _ => (hnw c cmp n m hw hbar).elim⟩
            | ring r pid t =>
              dsimp only [PTWho.agent] at atPC
              have hc := inv.ringCursor r pid t; rw [atPC] at hc
              rcases hc with ⟨hc, _⟩ | ⟨_, hc, _⟩ | ⟨p', _, _, hc, hnx, harr, hwp⟩
              · cases hc
              · cases hc
              · cases hc
                exact ringNext_rosterStep hnx harr hwp

private theorem ptuInv_run {T : Nat} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState} {sched : Schedule} {f : Config PTPC}
    (hrun : Run (ringPTLaunch T persist reach w vals) ((ringPTLaunch T persist reach w vals).initial s₀) sched f) :
    PTUInv T persist reach w vals f := by
  have go : ∀ {s f : Config PTPC} {cs}, Run (ringPTLaunch T persist reach w vals) s cs f →
      PTUInv T persist reach w vals s → PTUInv T persist reach w vals f := by
    intro s f cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (ptuInv_step inv st)
  exact go hrun (ptuInv_init T persist reach w vals s₀)

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem idleProg_footprintSound (a : Agent) (pc : PTPC) :
    ((idleProg a).segment pc).FootprintSound :=
  ⟨fun _ _ h _ _ => by cases h; rfl,
   fun σ _ h => by
     cases h
     refine ⟨⟨σ.view a, ?_⟩, fun _ _ _ => rfl⟩
     rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
     exact (σ.setSubView_subView a).symm,
   fun _ σ₂ _ hloc => ⟨rfl, rfl, fun _ hrun => by cases hrun; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩

/-- **Unconditional `SoundLaunch` (`ringPerThread_sound`)** for the per-thread D4 ring launch
(for every `T`, `persist`, `reach`, `w`, `vals`, including `RosterDiscipline` on all 5 rounds
of the `T`-thread CTA barriers). -/
theorem ringPerThread_sound (T : Nat) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) :
    SoundLaunch (ringPTLaunch T persist reach w vals) where
  localNext a pc σ τ _ _ := by
    unfold ringPTLaunch; dsimp only
    cases ptWho? T a with
    | none => rfl
    | some who =>
      cases who with
      | prod r j => cases pc <;> rfl
      | ring r pid t => cases pc <;> rfl
  footprints a pc := by
    unfold ringPTLaunch; dsimp only
    cases ptWho? T a with
    | none => exact idleProg_footprintSound a pc
    | some who =>
      cases who with
      | prod r j =>
        cases pc with
        | prod p =>
          cases p with
          | prodStore => exact prodStoreSeg_footprintSound T vals r j
          | prodResetCnt => exact prodResetSeg_footprintSound r j
          | _ => exact thrIdleSeg_footprintSound (prodCta r j) 0
        | ring _ => exact thrIdleSeg_footprintSound (prodCta r j) 0
      | ring r pid t =>
        cases pc with
        | ring p =>
          cases p with
          | r0Compute => exact ringR0Seg_footprintSound T r pid t
          | r1Compute => exact ringR1Seg_footprintSound T r pid t
          | _ => exact thrIdleSeg_footprintSound (ringCta r pid) t.val
        | prod _ => exact thrIdleSeg_footprintSound (ringCta r pid) t.val
  pidLength a c hs hc := by
    unfold ringPTLaunch at hs; dsimp only at hs
    cases hw : ptWho? T a with
    | none => rw [hw] at hs; simp at hs
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      cases who with
      | prod r j =>
        simp [PTWho.agent, prodAgent, prodCta, Agent.cta?] at hc; subst hc; rfl
      | ring r pid t =>
        simp [PTWho.agent, ringThr, ringCta, Agent.cta?] at hc; subst hc; rfl
  groups a pc s h t k hnx := by
    unfold ringPTLaunch at hnx; dsimp only at hnx
    cases hw : ptWho? T a with
    | none => rw [hw] at hnx; simp [idleProg] at hnx
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      rw [hw] at hnx
      cases who with
      | prod r j =>
        cases pc with
        | ring _ => simp [prodProg] at hnx
        | prod p =>
          cases p <;> simp [prodProg] at hnx
          all_goals (obtain ⟨rfl, rfl, rfl⟩ := hnx; exact ⟨.inl rfl, fun x hx => by
            simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩)
      | ring r pid t' =>
        cases pc with
        | prod _ => simp [ringThrProg] at hnx
        | ring p =>
          simp only [ringThrProg] at hnx
          obtain ⟨rfl, hact, -, -⟩ := ringNext_props hnx
          exact ⟨.inl rfl, fun x hx => by
            simp only [List.mem_singleton] at hx; subst hx; rw [hact]; exact actor_within_self _⟩
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have inv := ptuInv_run hrun
    have hox := inv.histOwners x hx
    have hoy := inv.histOwners y hy
    rcases hox with ⟨r1, j1, h1, o1⟩ | ⟨r1, p1, t1, h1, o1⟩ <;>
      rcases hoy with ⟨r2, j2, h2, o2⟩ | ⟨r2, p2, t2, h2, o2⟩ <;>
      (rw [h1] at hpx; rw [h2] at hpy; have e1 := Option.some.inj hpx; have e2 := Option.some.inj hpy
       rw [o1, o2, e1, e2]; exact .inl (actor_within_self _))
  uniqueThreadPath s sched f hrun x hx y hy c g t ox oy a b hpx hpy := by
    have inv := ptuInv_run hrun
    have hox := inv.histOwners x hx
    have hoy := inv.histOwners y hy
    rcases hox with ⟨r1, j1, h1, o1⟩ | ⟨r1, p1, t1, h1, o1⟩ <;>
      rcases hoy with ⟨r2, j2, h2, o2⟩ | ⟨r2, p2, t2, h2, o2⟩ <;>
      (rw [h1] at hpx; rw [h2] at hpy; have e1 := Option.some.inj hpx; have e2 := Option.some.inj hpy
       rw [← e1, ← e2, ← o1, ← o2, ox, oy])
  rosters s sched f hrun := (ptuInv_run hrun).rosters

end

#axiomsClean ringPerThread_sound

/--
info: Trust assumptions used by ringPerThread_sound:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_sound

end VeriTile.Bench.MoeReduceRS.RingPerThread
