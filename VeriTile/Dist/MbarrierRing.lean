import Mathlib.Logic.Function.Basic
import Mathlib.Tactic.Common

/-! #1298: the ring protocol of the warp-specialised mbarrier GEMM.

The kernel is the pinned `example_warp_specialize_gemm_barrierpipe_stage2.py`
(`scripts/fixtures/tilelang_roots/`). Inside `for ko in range(n)`:

- `T.ws(1)`, the producer: `mbarrier_wait_parity(mbars[ko % ns + ns], p_e ko)`,
  then `tma_copy(…, A_shared[ko % ns], barrier=mbars[ko % ns])` and the same for
  `B`, then `mbarrier_arrive(mbars[ko % ns])`.
- `T.ws(0)`, the consumer: `mbarrier_wait_parity(mbars[ko % ns], p_f ko)`, the
  `gemm` that reads slot `ko % ns`, then `mbarrier_arrive(mbars[ko % ns + ns])`.

Here `mbars[s]` is the *full* barrier and `mbars[s + ns]` the *empty* barrier of
slot `s`. The pin writes `p_f ko = (ko // ns) % ns` and `p_e ko = p_f ko ^ 1`.

This file is a protocol model of that loop, not its S2 reading: the S2 mapping
of `mbarrier_*` and `tma_copy(barrier=)` is #1362 and is not used here. The model
fixes the following reading, each point stated in a definition below.

- A barrier counts its completed phases. `mbarrier_wait_parity(b, p)` passes when
  the parity bit of that count differs from the operand `p` (`Reading.passes`).
  The pinned docstring says only "Wait for memory barrier parity condition". The
  pinned CUDA lowering passes the operand unchanged to PTX
  `mbarrier.try_wait.parity` (`src/cuda/codegen/codegen_cuda.cc:2906-2912`,
  `src/tl_templates/cuda/barrier.h:34-48`), and PTX ISA 9.5 tests "the integer
  parity of the operand phaseParity": the `lowBit` reading. No source supports
  the `exact` reading; it is kept only to show what the ticket's "fails for
  every `num_stages ≠ 2`" needs. Owner decision of 2026-12-10 (#1298 Q1 (b)):
  A19 (#1362) keeps its reading of the operands 0 and 1 and gives any other
  operand no reading, and `exact` is labelled as having no source. No kernel in
  scope passes an operand of 2 or more (root 9 has `num_stages = 2`), the same
  reason for which named barriers are left out of A19. So the failure of
  the pinned parity for `num_stages ≥ 3` is shown only in this protocol model.
- A warp group arrives as one: the arrival count 128 of `mbarrier_list` is the
  group's thread count, so one group arrival is all the arrivals of a phase.
- `T.gemm` is synchronous (pinned `tilelang/language/gemm_op.py:171-175`: "the
  default synchronous GEMM interface"; with WGMMA lowering TileLang inserts the
  wait), so the consumer's read of the slot ends before its arrival on the
  empty barrier (`ConsumerPc.read` lasts until `consumerRelease`).
- The two copies of one iteration are one transfer (`pending`); they name the
  same slot and the same barrier. A full phase completes once the producer has
  arrived and the transfer has landed (`complete`). An empty phase completes on
  the consumer's arrival (`consumerRelease`).
- Every step is a separate interleaving point; a phase may also complete later
  than it could. This only adds schedules.

Results: `barrierPipe_safe` (every schedule, every `num_stages`, parity `% 2`,
either reading); `upstream_exact_rejected`, `upstream_lowBit_odd_rejected`,
`upstream_lowBit_even_safe` (the pinned parity); and the negative kernels
`offByOne_rejected`, `noEmptyWait_overwrites`, `noEmptyWait_twoPhasesBehind`. -/
namespace VeriTile.Dist.MbarrierRing

/-- How `mbarrier_wait_parity` reads an operand other than 0 or 1. With `lowBit`
only bit 0 of the operand counts: PTX ISA 9.5 tests "the integer parity of the
operand phaseParity", and the pinned lowering passes the operand unchanged. With
`exact` the operand is compared as a number with the phase bit, so 2 or 3 never
matches and the wait passes at once; no source supports `exact` (owner decision
of 2026-12-10, #1298 Q1 (b): A19 reads only the operands 0 and 1). The two
readings agree on the operands 0 and 1. -/
inductive Reading where
  | lowBit
  | exact
  deriving DecidableEq, Repr

/-- A wait on a barrier with `k` completed phases and operand `p` passes: the
phase of parity `p` has completed, so the current phase has the other parity. -/
def Reading.passes : Reading → Nat → Nat → Prop
  | .lowBit, k, p => k % 2 ≠ p % 2
  | .exact, k, p => k % 2 ≠ p

instance (r : Reading) (k p : Nat) : Decidable (r.passes k p) := by
  cases r <;> unfold Reading.passes <;> infer_instance

/-- One instance of the loop: `stages` is `num_stages`, `iters` is
`T.ceildiv(K, block_K)`, and the two parity operands are kept as functions of
`ko`, so a wrong source expression can be submitted to the same model. -/
structure Kernel where
  stages : Nat
  stages_pos : 0 < stages
  iters : Nat
  reading : Reading
  /-- The consumer's operand on the full barrier. -/
  fullParity : Nat → Nat
  /-- The producer's operand on the empty barrier. -/
  emptyParity : Nat → Nat

namespace Kernel

/-- The slot `ko % num_stages` of iteration `ko`. -/
def slot (k : Kernel) (ko : Nat) : Fin k.stages := ⟨ko % k.stages, Nat.mod_lt _ k.stages_pos⟩

end Kernel

/-- Where the producer is in its current iteration `i`: before the empty wait,
between the wait and the copy, or between the copy and the arrival. -/
inductive ProducerPc where
  | wait
  | issue
  | arrive
  deriving DecidableEq, Repr

/-- Where the consumer is in its current iteration `j`: before the full wait,
or past it and reading the slot (the `gemm`). -/
inductive ConsumerPc where
  | wait
  | read
  deriving DecidableEq, Repr

/-- Machine state. Per slot: completed phases of the full and the empty barrier,
whether the producer has arrived in the current full phase, the copy in flight
(its iteration), and the iteration whose data the slot holds (`tag`). -/
@[ext] structure State (ns : Nat) where
  i : Nat
  pp : ProducerPc
  j : Nat
  cp : ConsumerPc
  fullBar : Fin ns → Nat
  emptyBar : Fin ns → Nat
  arrived : Fin ns → Bool
  pending : Fin ns → Option Nat
  tag : Fin ns → Option Nat

namespace Kernel

variable (k : Kernel)

/-- Fresh barriers, empty slots, both groups at iteration 0. -/
def init : State k.stages :=
  ⟨0, .wait, 0, .wait, fun _ => 0, fun _ => 0, fun _ => false, fun _ => none, fun _ => none⟩

/-- One step of the producer, the consumer, the copy engine or a barrier. -/
inductive Step : State k.stages → State k.stages → Prop
  | producerWait (s : State k.stages) : s.pp = .wait → s.i < k.iters →
      k.reading.passes (s.emptyBar (k.slot s.i)) (k.emptyParity s.i) →
      Step s { s with pp := .issue }
  | producerIssue (s : State k.stages) : s.pp = .issue →
      Step s { s with pp := .arrive, pending := Function.update s.pending (k.slot s.i) (some s.i) }
  | producerArrive (s : State k.stages) : s.pp = .arrive →
      Step s { s with
        pp := .wait, i := s.i + 1, arrived := Function.update s.arrived (k.slot s.i) true }
  | land (s : State k.stages) (b : Fin k.stages) (x : Nat) : s.pending b = some x →
      Step s { s with
        pending := Function.update s.pending b none, tag := Function.update s.tag b (some x) }
  | complete (s : State k.stages) (b : Fin k.stages) : s.arrived b = true → s.pending b = none →
      Step s { s with
        arrived := Function.update s.arrived b false,
        fullBar := Function.update s.fullBar b (s.fullBar b + 1) }
  | consumerWait (s : State k.stages) : s.cp = .wait → s.j < k.iters →
      k.reading.passes (s.fullBar (k.slot s.j)) (k.fullParity s.j) →
      Step s { s with cp := .read }
  | consumerRelease (s : State k.stages) : s.cp = .read →
      Step s { s with
        cp := .wait, j := s.j + 1,
        emptyBar := Function.update s.emptyBar (k.slot s.j) (s.emptyBar (k.slot s.j) + 1) }

/-- The states of some schedule from `init`. -/
inductive Reachable : State k.stages → Prop
  | init : Reachable k.init
  | step {s t : State k.stages} : Reachable s → k.Step s t → Reachable t

/-- No premature read: while the consumer reads for iteration `j`, its slot
holds exactly the data copied for `j`. A read of a slot whose copy has not
landed, or whose data a later copy already replaced, breaks this. -/
def NoPrematureRead (s : State k.stages) : Prop :=
  s.cp = .read → s.tag (k.slot s.j) = some s.j

/-- No premature overwrite: a copy for iteration `x` is issued only after the
consumer released iteration `x - num_stages`, the previous use of the slot. -/
def NoPrematureOverwrite (s : State k.stages) : Prop :=
  ∀ b x, s.pending b = some x → x < s.j + k.stages

/-- What the parity operands must guarantee: a full wait passes only when the
completed-phase count has the other bit than the epoch `ko / num_stages`, an
empty wait only when it has the same bit. -/
structure Sound : Prop where
  fullWait : ∀ ko c, k.reading.passes c (k.fullParity ko) → c % 2 ≠ ko / k.stages % 2
  emptyWait : ∀ ko c, k.reading.passes c (k.emptyParity ko) → c % 2 = ko / k.stages % 2

end Kernel

/-! ## Arithmetic: uses of a slot below an iteration -/

/-- The number of iterations below `x` that use slot `b`. -/
def uses (ns x : Nat) (b : Fin ns) : Nat := x / ns + if b.val < x % ns then 1 else 0

theorem uses_slot {ns : Nat} (x : Nat) (b : Fin ns) (hb : b.val = x % ns) :
    uses ns x b = x / ns := by
  simp [uses, hb]

theorem uses_succ {ns : Nat} (hpos : 0 < ns) (x : Nat) (b : Fin ns) :
    uses ns (x + 1) b = uses ns x b + if x % ns = b.val then 1 else 0 := by
  have hx := Nat.mod_add_div x ns
  have hr := Nat.mod_lt x hpos
  have hbn := b.isLt
  by_cases hc : x % ns + 1 < ns
  · have h : (x + 1) / ns = x / ns ∧ (x + 1) % ns = x % ns + 1 :=
      (Nat.div_mod_unique hpos).mpr ⟨by omega, hc⟩
    unfold uses; rw [h.1, h.2]; split_ifs <;> omega
  · have h : (x + 1) / ns = x / ns + 1 ∧ (x + 1) % ns = 0 :=
      (Nat.div_mod_unique hpos).mpr ⟨by rw [Nat.mul_succ]; omega, hpos⟩
    unfold uses; rw [h.1, h.2]; split_ifs <;> omega

theorem uses_mono {ns : Nat} (hpos : 0 < ns) (x : Nat) (b : Fin ns) :
    uses ns x b ≤ uses ns (x + 1) b := by
  rw [uses_succ hpos]; omega

/-- If slot `x % ns` was used `x / ns` times below `j`, its previous use
`x - ns` is below `j`. -/
theorem lt_of_uses {ns : Nat} (hpos : 0 < ns) (x j : Nat) (b : Fin ns) (hb : b.val = x % ns)
    (h : x / ns ≤ uses ns j b) : x < j + ns := by
  by_contra hlt
  have hdiv : (j + ns) / ns ≤ x / ns := Nat.div_le_div_right (by omega)
  rw [Nat.add_div_right _ hpos] at hdiv
  unfold uses at h
  split_ifs at h with hlt'
  · have hq : x / ns = j / ns + 1 := by omega
    have hx := Nat.mod_add_div x ns
    have hj := Nat.mod_add_div j ns
    rw [hq, Nat.mul_succ] at hx
    omega
  · omega

theorem xor_one_mod_two (x : Nat) : (x ^^^ 1) % 2 = (x + 1) % 2 := by
  rcases Nat.mod_two_eq_zero_or_one x with h | h
  · have : (x ^^^ 1) % 2 = 1 := Nat.xor_mod_two_eq_one.mpr (by simp [h])
    omega
  · have : (x ^^^ 1) % 2 ≠ 1 := fun e => Nat.xor_mod_two_eq_one.mp e (by simp [h])
    omega

theorem slot_add_div {ns : Nat} (x : Nat) (b : Fin ns) (hb : b.val = x % ns) :
    b.val + x / ns * ns = x := by
  have := Nat.mod_add_div x ns
  rw [Nat.mul_comm] at this; omega

/-! ## The invariant -/

namespace Kernel

variable {k : Kernel}

/-- Iterations whose copy the producer has issued. -/
def issued (s : State k.stages) : Nat := if s.pp = .arrive then s.i + 1 else s.i

/-- Per slot `b`: the empty count is the consumer's releases, the full count plus
an uncompleted arrival is the producer's arrivals, a full phase is never behind
the releases, and the producer has issued at most one use beyond the releases.
A copy in flight is the latest issued use and its phase has not completed; with
no copy in flight the slot holds the latest issued use. While the producer is
past its empty wait, every earlier use of its slot is released; while the
consumer reads, the full phase of its use has completed. -/
structure Inv (s : State k.stages) : Prop where
  empty_eq : ∀ b, s.emptyBar b = uses k.stages s.j b
  full_arrived : ∀ b, s.fullBar b + (if s.arrived b then 1 else 0) = uses k.stages s.i b
  released_le : ∀ b, s.emptyBar b ≤ s.fullBar b
  issued_le : ∀ b, uses k.stages (issued s) b ≤ s.emptyBar b + 1
  pending_last : ∀ b x, s.pending b = some x →
    k.slot x = b ∧ uses k.stages (issued s) b = x / k.stages + 1 ∧
      s.fullBar b < uses k.stages (issued s) b
  landed : ∀ b, s.pending b = none → uses k.stages (issued s) b = 0 ∨
    s.tag b = some (b.val + (uses k.stages (issued s) b - 1) * k.stages)
  claimed : s.pp ≠ .wait → s.emptyBar (k.slot s.i) = uses k.stages s.i (k.slot s.i)
  reading : s.cp = .read → s.fullBar (k.slot s.j) = uses k.stages s.j (k.slot s.j) + 1

theorem inv_init : Inv k.init := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intros <;>
    simp_all [init, uses, issued]

theorem uses_i_le_issued (s : State k.stages) (b : Fin k.stages) :
    uses k.stages s.i b ≤ uses k.stages (issued s) b := by
  unfold issued; split_ifs
  · exact uses_mono k.stages_pos _ _
  · exact Nat.le_refl _

theorem full_le_issued {s : State k.stages} (inv : Inv s) (b : Fin k.stages) :
    s.fullBar b ≤ uses k.stages (issued s) b := by
  have := inv.full_arrived b; have := uses_i_le_issued s b; omega

theorem slot_val (x : Nat) : (k.slot x).val = x % k.stages := rfl

theorem inv_step (hk : k.Sound) {s t : State k.stages} (inv : Inv s) (step : k.Step s t) :
    Inv t := by
  have hpos := k.stages_pos
  cases step with
  | producerWait hpp hlt hpass =>
    have hiss : issued { s with pp := .issue } = s.i := by simp [issued]
    have hiss0 : issued s = s.i := by simp [issued, hpp]
    refine ⟨inv.empty_eq, inv.full_arrived, inv.released_le, ?_, ?_, ?_, ?_, inv.reading⟩
    · intro b; rw [hiss, ← hiss0]; exact inv.issued_le b
    · intro b x h; rw [hiss, ← hiss0]; exact inv.pending_last b x h
    · intro b h; rw [hiss, ← hiss0]; exact inv.landed b h
    · intro _
      have e := hk.emptyWait _ _ hpass
      have h1 := inv.released_le (k.slot s.i)
      have h2 := full_le_issued inv (k.slot s.i)
      have h3 := inv.issued_le (k.slot s.i)
      have hu := uses_slot (ns := k.stages) s.i (k.slot s.i) rfl
      rw [hiss0] at h2 h3
      show s.emptyBar (k.slot s.i) = uses k.stages s.i (k.slot s.i)
      omega
  | producerIssue hpp =>
    have hiss : issued { s with
        pp := .arrive, pending := Function.update s.pending (k.slot s.i) (some s.i) } =
        s.i + 1 := by
      simp [issued]
    have hiss0 : issued s = s.i := by simp [issued, hpp]
    have hcl := inv.claimed (by simp [hpp])
    have hu := uses_slot (ns := k.stages) s.i (k.slot s.i) rfl
    refine ⟨inv.empty_eq, inv.full_arrived, inv.released_le, ?_, ?_, ?_, ?_, inv.reading⟩
    · intro b; rw [hiss, uses_succ hpos]
      have := inv.issued_le b; rw [hiss0] at this
      split_ifs with h
      · have hb : b = k.slot s.i := Fin.ext (by rw [slot_val]; omega)
        subst hb; simp only; omega
      · simpa using this
    · intro b x h; rw [hiss, uses_succ hpos]
      simp only [Function.update_apply] at h
      split_ifs at h with hb
      · subst hb; cases h
        have := full_le_issued inv (k.slot s.i); rw [hiss0] at this
        refine ⟨rfl, ?_, ?_⟩ <;> simp [slot_val] <;> omega
      · have hne : ¬ s.i % k.stages = b.val := fun e => hb (Fin.ext (by rw [slot_val]; omega))
        have := inv.pending_last b x h; rw [hiss0] at this
        simpa [hne] using this
    · intro b h; rw [hiss, uses_succ hpos]
      simp only [Function.update_apply] at h
      split_ifs at h with hb
      have hne : ¬ s.i % k.stages = b.val := fun e => hb (Fin.ext (by rw [slot_val]; omega))
      have := inv.landed b h; rw [hiss0] at this
      simpa [hne] using this
    · intro _; exact hcl
  | producerArrive hpp =>
    have hiss : issued { s with
        pp := .wait, i := s.i + 1, arrived := Function.update s.arrived (k.slot s.i) true } =
        issued s := by
      simp [issued, hpp]
    have hcl := inv.claimed (by simp [hpp])
    refine ⟨inv.empty_eq, ?_, inv.released_le, ?_, ?_, ?_, ?_, ?_⟩
    · intro b
      show s.fullBar b + (if Function.update s.arrived (k.slot s.i) true b then 1 else 0) =
        uses k.stages (s.i + 1) b
      rw [uses_succ hpos, Function.update_apply]
      have hfa := inv.full_arrived b
      by_cases hb : b = k.slot s.i
      · subst hb
        have hle := inv.released_le (k.slot s.i)
        have hold : s.arrived (k.slot s.i) = false := by
          cases h : s.arrived (k.slot s.i)
          · rfl
          · rw [h] at hfa; simp at hfa; omega
        rw [hold] at hfa; simp at hfa
        simp [slot_val]; omega
      · have hne : ¬ s.i % k.stages = b.val := fun e => hb (Fin.ext (by rw [slot_val]; omega))
        rw [if_neg hb, if_neg hne, Nat.add_zero]; exact hfa
    · intro b; rw [hiss]; exact inv.issued_le b
    · intro b x h; rw [hiss]; exact inv.pending_last b x h
    · intro b h; rw [hiss]; exact inv.landed b h
    · intro h; exact absurd rfl h
    · exact inv.reading
  | land b x hx =>
    have hiss : issued { s with
        pending := Function.update s.pending b none, tag := Function.update s.tag b (some x) } =
        issued s := rfl
    obtain ⟨hs, hu, _⟩ := inv.pending_last b x hx
    refine ⟨inv.empty_eq, inv.full_arrived, inv.released_le, ?_, ?_, ?_, inv.claimed,
      inv.reading⟩
    · intro b'; rw [hiss]; exact inv.issued_le b'
    · intro b' y h; rw [hiss]
      simp only [Function.update_apply] at h
      split_ifs at h with hb
      exact inv.pending_last b' y h
    · intro b' h; rw [hiss]
      simp only [Function.update_apply] at h ⊢
      split_ifs at h ⊢ with hb
      · subst hb; right; rw [hu]
        have := slot_add_div (ns := k.stages) x b' (by rw [← hs]; rfl)
        simp only [Nat.add_sub_cancel]; rw [this]
      · exact inv.landed b' h
  | complete b harr hpend =>
    have hiss : issued { s with
        arrived := Function.update s.arrived b false,
        fullBar := Function.update s.fullBar b (s.fullBar b + 1) } = issued s := rfl
    refine ⟨inv.empty_eq, ?_, ?_, ?_, ?_, ?_, inv.claimed, ?_⟩
    · intro b'
      have := inv.full_arrived b'
      show Function.update s.fullBar b (s.fullBar b + 1) b' +
        (if Function.update s.arrived b false b' = true then 1 else 0) = _
      by_cases hb : b' = b
      · subst hb; rw [harr] at this; simp at this ⊢; omega
      · simp only [Function.update_apply, if_neg hb]; exact this
    · intro b'
      have := inv.released_le b'
      show _ ≤ Function.update s.fullBar b (s.fullBar b + 1) b'
      by_cases hb : b' = b
      · subst hb; simp; omega
      · simp only [Function.update_apply, if_neg hb]; exact this
    · intro b'; rw [hiss]; exact inv.issued_le b'
    · intro b' y h; rw [hiss]
      obtain ⟨h1, h2, h3⟩ := inv.pending_last b' y h
      refine ⟨h1, h2, ?_⟩
      simp only [Function.update_apply]; split_ifs with hb
      · subst hb; rw [hpend] at h; cases h
      · exact h3
    · intro b' h; rw [hiss]; exact inv.landed b' h
    · intro hcp
      have hr := inv.reading hcp
      show Function.update s.fullBar b (s.fullBar b + 1) (k.slot s.j) = _
      rw [Function.update_apply]; split_ifs with hb
      · subst hb
        have h1 := inv.full_arrived (k.slot s.j)
        have h2 := uses_i_le_issued s (k.slot s.j)
        have h3 := inv.issued_le (k.slot s.j)
        have h4 := inv.empty_eq (k.slot s.j)
        simp [harr] at h1; omega
      · exact hr
  | consumerWait hcp hlt hpass =>
    refine ⟨inv.empty_eq, inv.full_arrived, inv.released_le, inv.issued_le, inv.pending_last,
      inv.landed, inv.claimed, ?_⟩
    intro _
    have f := hk.fullWait _ _ hpass
    have h1 := inv.released_le (k.slot s.j)
    have h2 := full_le_issued inv (k.slot s.j)
    have h3 := inv.issued_le (k.slot s.j)
    have h4 := inv.empty_eq (k.slot s.j)
    have hu := uses_slot (ns := k.stages) s.j (k.slot s.j) rfl
    show s.fullBar (k.slot s.j) = uses k.stages s.j (k.slot s.j) + 1
    omega
  | consumerRelease hcp =>
    have hiss : issued { s with
        cp := .wait, j := s.j + 1,
        emptyBar := Function.update s.emptyBar (k.slot s.j) (s.emptyBar (k.slot s.j) + 1) } =
        issued s := rfl
    have hr := inv.reading hcp
    refine ⟨?_, inv.full_arrived, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro b
      show Function.update s.emptyBar (k.slot s.j) _ b = uses k.stages (s.j + 1) b
      rw [uses_succ hpos, Function.update_apply, ← inv.empty_eq b]
      split_ifs with h1 h2 h2
      · subst h1; rfl
      · exact absurd (by rw [h1]; rfl) h2
      · exact absurd (Fin.ext (by rw [slot_val]; omega)) h1
      · rfl
    · intro b
      show Function.update s.emptyBar (k.slot s.j) _ b ≤ s.fullBar b
      rw [Function.update_apply]; split_ifs with h1
      · subst h1; rw [inv.empty_eq]; omega
      · exact inv.released_le b
    · intro b
      show _ ≤ Function.update s.emptyBar (k.slot s.j) _ b + 1
      rw [hiss, Function.update_apply]
      have := inv.issued_le b
      split_ifs with h1
      · subst h1; omega
      · exact this
    · intro b x h; rw [hiss]; exact inv.pending_last b x h
    · intro b h; rw [hiss]; exact inv.landed b h
    · intro hpp
      have hcl := inv.claimed hpp
      show Function.update s.emptyBar (k.slot s.j) _ (k.slot s.i) = _
      rw [Function.update_apply]; split_ifs with h1
      · exfalso
        have h2 := inv.full_arrived (k.slot s.i)
        have h3 := inv.empty_eq (k.slot s.j)
        rw [h1] at hcl h2
        split at h2 <;> omega
      · exact hcl
    · intro h; cases h

theorem inv_reachable (hk : k.Sound) {s : State k.stages} (h : k.Reachable s) : Inv s := by
  induction h with
  | init => exact inv_init
  | step _ st ih => exact inv_step hk ih st

/-- Every schedule of a sound kernel: no premature read, no premature overwrite,
and the full barrier of each slot is never more than one phase ahead of its
releases, so a parity wait never meets a phase two ahead. -/
theorem sound_safe (hk : k.Sound) {s : State k.stages} (h : k.Reachable s) :
    k.NoPrematureRead s ∧ k.NoPrematureOverwrite s ∧
      ∀ b, s.emptyBar b ≤ s.fullBar b ∧ s.fullBar b ≤ s.emptyBar b + 1 := by
  have inv := inv_reachable hk h
  have hpos := k.stages_pos
  refine ⟨?_, ?_, fun b => ⟨inv.released_le b, ?_⟩⟩
  · intro hcp
    have hr := inv.reading hcp
    have h2 := full_le_issued inv (k.slot s.j)
    have h3 := inv.issued_le (k.slot s.j)
    have h4 := inv.empty_eq (k.slot s.j)
    have hu := uses_slot (ns := k.stages) s.j (k.slot s.j) rfl
    have heq : uses k.stages (issued s) (k.slot s.j) = s.j / k.stages + 1 := by omega
    cases hp : s.pending (k.slot s.j) with
    | some x => have := (inv.pending_last _ x hp).2.2; omega
    | none =>
      rcases inv.landed _ hp with h0 | ht
      · omega
      · rw [ht, heq, Nat.add_sub_cancel, slot_add_div s.j (k.slot s.j) rfl]
  · intro b x hx
    obtain ⟨hs, hu, _⟩ := inv.pending_last b x hx
    have := inv.issued_le b
    rw [inv.empty_eq] at this
    exact lt_of_uses hpos x s.j b (by rw [← hs]; rfl) (by omega)
  · have := full_le_issued inv b; have := inv.issued_le b; omega

/-- The producer side of the lag: while the producer is before its empty wait
for iteration `i`, the empty barrier of slot `i % num_stages` has completed
`i / num_stages - 1` or `i / num_stages` phases. -/
theorem sound_producer_lag (hk : k.Sound) {s : State k.stages} (h : k.Reachable s)
    (hw : s.pp = .wait) :
    s.i / k.stages ≤ s.emptyBar (k.slot s.i) + 1 ∧ s.emptyBar (k.slot s.i) ≤ s.i / k.stages := by
  have inv := inv_reachable hk h
  have hiss : issued s = s.i := by simp [issued, hw]
  have hu := uses_slot (ns := k.stages) s.i (k.slot s.i) rfl
  have h1 := inv.issued_le (k.slot s.i)
  have h2 := inv.released_le (k.slot s.i)
  have h3 := full_le_issued inv (k.slot s.i)
  rw [hiss] at h1 h3
  omega

end Kernel

/-! ## The kernel with the parity written `% 2` -/

/-- The barrier-pipe GEMM with `p_f ko = (ko // ns) % 2` and
`p_e ko = ((ko // ns) % 2) ^ 1`. -/
def barrierPipe (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading) : Kernel where
  stages := ns
  stages_pos := hns
  iters := n
  reading := r
  fullParity ko := ko / ns % 2
  emptyParity ko := (ko / ns % 2) ^^^ 1

theorem barrierPipe_sound (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading) :
    (barrierPipe ns hns n r).Sound := by
  constructor
  · intro ko c h
    cases r <;> simp only [barrierPipe, Reading.passes, Nat.mod_mod] at h ⊢ <;> exact h
  · intro ko c h
    have hx : (ko / ns % 2) ^^^ 1 = (ko / ns + 1) % 2 := by
      rcases Nat.mod_two_eq_zero_or_one (ko / ns) with e | e
      · rw [e, (by omega : (ko / ns + 1) % 2 = 1)]; decide
      · rw [e, (by omega : (ko / ns + 1) % 2 = 0)]; decide
    cases r <;> simp only [barrierPipe, Reading.passes, hx, Nat.mod_mod] at h ⊢ <;> omega

/-- **#1298, headline.** For every `num_stages`, every trip count, every reading
of the parity operand and every schedule, the barrier-pipe GEMM with the parity
written `% 2` never reads a slot before its copy for that iteration has landed
or after a later copy replaced it, and never issues a copy into a slot before
the consumer released the slot's previous use. -/
theorem barrierPipe_safe (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading)
    {s : State ns} (h : (barrierPipe ns hns n r).Reachable s) :
    (barrierPipe ns hns n r).NoPrematureRead s ∧
      (barrierPipe ns hns n r).NoPrematureOverwrite s := by
  have := Kernel.sound_safe (barrierPipe_sound ns hns n r) h
  exact ⟨this.1, this.2.1⟩

/-! ## Schedules that break a wrong kernel -/

namespace Kernel

variable (k : Kernel)

/-- The state after the first `m` iterations ran one after the other. -/
def seqState (m : Nat) : State k.stages where
  i := m
  pp := .wait
  j := m
  cp := .wait
  fullBar := uses k.stages m
  emptyBar := uses k.stages m
  arrived := fun _ => false
  pending := fun _ => none
  tag b := if uses k.stages m b = 0 then none
    else some (b.val + (uses k.stages m b - 1) * k.stages)

theorem seqState_zero : k.seqState 0 = k.init := by
  ext <;> simp [seqState, init, uses]

theorem seqState_succ (m : Nat) (hm : m < k.iters)
    (he : k.reading.passes (m / k.stages) (k.emptyParity m))
    (hf : k.reading.passes (m / k.stages + 1) (k.fullParity m))
    (h : k.Reachable (k.seqState m)) : k.Reachable (k.seqState (m + 1)) := by
  have hpos := k.stages_pos
  have hu := uses_slot (ns := k.stages) m (k.slot m) rfl
  have r1 := h.step (.producerWait _ rfl hm (by simpa [seqState, hu] using he))
  have r2 := r1.step (.producerIssue _ rfl)
  have r3 := r2.step (.land _ (k.slot m) m (by simp [seqState]))
  have r4 := r3.step (.producerArrive _ rfl)
  have r5 := r4.step (.complete _ (k.slot m) (by simp [seqState]) (by simp [seqState]))
  have r6 := r5.step (.consumerWait _ rfl hm (by simpa [seqState, hu] using hf))
  have r7 := r6.step (.consumerRelease _ rfl)
  convert r7 using 1
  have hq : m % k.stages + m / k.stages * k.stages = m := slot_add_div m (k.slot m) rfl
  apply State.ext <;> try rfl
  all_goals
    funext b
    by_cases hb : b = k.slot m
    · subst hb; simp [seqState, uses_succ hpos, hu, slot_val, hq]
    · have hb' : ¬ m % k.stages = b.val := fun e => hb (Fin.ext (by rw [slot_val]; omega))
      simp [seqState, uses_succ hpos, hb, hb']

theorem seqState_reachable (m : Nat) (hm : m ≤ k.iters)
    (pre : ∀ ko < m, k.reading.passes (ko / k.stages) (k.emptyParity ko) ∧
      k.reading.passes (ko / k.stages + 1) (k.fullParity ko)) :
    k.Reachable (k.seqState m) := by
  induction m with
  | zero => rw [seqState_zero]; exact .init
  | succ m ih =>
    exact seqState_succ k m (by omega) (pre m (by omega)).1 (pre m (by omega)).2
      (ih (by omega) fun ko h => pre ko (by omega))

/-- If the first `m` iterations can run one after the other and the consumer's
wait for iteration `m` then passes at once, the consumer reads slot `m %
num_stages` before the copy for `m` was even issued. -/
theorem rejected_of_prefix (m : Nat) (hm : m < k.iters)
    (pre : ∀ ko < m, k.reading.passes (ko / k.stages) (k.emptyParity ko) ∧
      k.reading.passes (ko / k.stages + 1) (k.fullParity ko))
    (bad : k.reading.passes (m / k.stages) (k.fullParity m)) :
    ∃ s, k.Reachable s ∧ ¬ k.NoPrematureRead s := by
  have hpos := k.stages_pos
  have hu := uses_slot (ns := k.stages) m (k.slot m) rfl
  have h := k.seqState_reachable m (by omega) pre
  refine ⟨_, h.step (.consumerWait _ rfl hm (by simpa [seqState, hu] using bad)), ?_⟩
  intro hr
  have ht := hr rfl
  simp only [seqState, hu] at ht
  split_ifs at ht with h0
  have hq := slot_add_div (ns := k.stages) m (k.slot m) rfl
  have := Nat.sub_one_mul (m / k.stages) k.stages
  have := Nat.le_mul_of_pos_left k.stages (Nat.pos_of_ne_zero h0)
  simp only [Option.some.injEq] at ht
  omega

end Kernel

/-! ## The pinned parity `(ko // num_stages) % num_stages` -/

/-- The barrier-pipe GEMM with the pinned operands `p_f ko = (ko // ns) % ns` and
`p_e ko = ((ko // ns) % ns) ^ 1`. -/
def upstream (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading) : Kernel where
  stages := ns
  stages_pos := hns
  iters := n
  reading := r
  fullParity ko := ko / ns % ns
  emptyParity ko := (ko / ns % ns) ^^^ 1

/-- With the exact reading (which no source supports), the pinned parity fails
for every `num_stages ≠ 2`: with more than `2 * ns` iterations some schedule
reads a slot early. -/
theorem upstream_exact_rejected (ns : Nat) (hns : 0 < ns) (h2 : ns ≠ 2) (n : Nat)
    (hn : 2 * ns < n) :
    ∃ s, (upstream ns hns n .exact).Reachable s ∧
      ¬ (upstream ns hns n .exact).NoPrematureRead s := by
  by_cases h1 : ns = 1
  · subst h1
    refine Kernel.rejected_of_prefix _ 1 (by simp [upstream]; omega) ?_
      (by simp [upstream, Reading.passes])
    intro ko hko
    obtain rfl : ko = 0 := by omega
    simp [upstream, Reading.passes]
  · refine Kernel.rejected_of_prefix _ (2 * ns) (by simp [upstream]; omega) ?_ ?_
    · intro ko hko
      have he : ko / ns < 2 := (Nat.div_lt_iff_lt_mul hns).2 (by omega)
      have hm : ko / ns % ns = ko / ns := Nat.mod_eq_of_lt (by omega)
      simp only [upstream, Reading.passes, hm]
      rcases (by omega : ko / ns = 0 ∨ ko / ns = 1) with e | e <;> rw [e] <;> decide
    · simp only [upstream, Reading.passes, Nat.mul_div_cancel _ hns,
        Nat.mod_eq_of_lt (by omega : 2 < ns)]
      decide

/-- With the low-bit reading, the pinned parity fails for every odd
`num_stages`: with more than `ns * ns` iterations some schedule reads a slot
early. -/
theorem upstream_lowBit_odd_rejected (ns : Nat) (hns : 0 < ns) (hodd : ns % 2 = 1) (n : Nat)
    (hn : ns * ns < n) :
    ∃ s, (upstream ns hns n .lowBit).Reachable s ∧
      ¬ (upstream ns hns n .lowBit).NoPrematureRead s := by
  refine Kernel.rejected_of_prefix _ (ns * ns) (by simp [upstream]; omega) ?_ ?_
  · intro ko hko
    have he : ko / ns < ns := (Nat.div_lt_iff_lt_mul hns).2 hko
    have hm : ko / ns % ns = ko / ns := Nat.mod_eq_of_lt he
    simp only [upstream, Reading.passes, hm, xor_one_mod_two]
    omega
  · simp only [upstream, Reading.passes, Nat.mul_div_cancel _ hns, Nat.mod_self]
    omega

/-- With the low-bit reading and an even `num_stages`, the pinned parity has the
bit of `% 2`, so the kernel is safe under every schedule. -/
theorem upstream_lowBit_even_safe (ns : Nat) (hns : 0 < ns) (heven : 2 ∣ ns) (n : Nat)
    {s : State ns} (h : (upstream ns hns n .lowBit).Reachable s) :
    (upstream ns hns n .lowBit).NoPrematureRead s ∧
      (upstream ns hns n .lowBit).NoPrematureOverwrite s := by
  have hk : (upstream ns hns n .lowBit).Sound := by
    constructor
    · intro ko c h
      simpa [upstream, Reading.passes, Nat.mod_mod_of_dvd _ heven] using h
    · intro ko c h
      simp only [upstream, Reading.passes, xor_one_mod_two] at h ⊢
      have := Nat.mod_mod_of_dvd (ko / ns) heven
      omega
  have := Kernel.sound_safe hk h
  exact ⟨this.1, this.2.1⟩

/-! ## Negative kernels -/

/-- The consumer waits on the wrong phase: `p_f ko = (ko // ns + 1) % 2`. -/
def offByOne (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading) : Kernel :=
  { barrierPipe ns hns n r with fullParity := fun ko => (ko / ns + 1) % 2 }

/-- The off-by-one consumer passes its first wait on fresh barriers and reads a
slot no copy has reached. -/
theorem offByOne_rejected (ns : Nat) (hns : 0 < ns) (n : Nat) (hn : 0 < n) (r : Reading) :
    ∃ s, (offByOne ns hns n r).Reachable s ∧ ¬ (offByOne ns hns n r).NoPrematureRead s :=
  ⟨_, Kernel.Reachable.init.step (.consumerWait _ rfl hn (by
      cases r <;> simp [Reading.passes, Kernel.init, offByOne, barrierPipe])),
    by simp [Kernel.NoPrematureRead, Kernel.init]⟩

/-- The producer waits on parity 1 at every use, which fresh barriers satisfy and
which a slot one release behind still satisfies: it does not wait for the
release. -/
def noEmptyWait (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading) : Kernel :=
  { barrierPipe ns hns n r with emptyParity := fun _ => 1 }

/-- Evaluates the concrete states of the runs below. -/
local macro "eval_state" : tactic =>
  `(tactic| simp [Kernel.slot, Kernel.init, noEmptyWait, barrierPipe, Function.update_apply])
local macro "eval_state" " at " h:ident : tactic =>
  `(tactic| simp [Kernel.slot, Kernel.init, noEmptyWait, barrierPipe, Function.update_apply]
    at $h:ident)

/-- With the pinned `num_stages = 2`, the producer issues the copy of iteration 2
into slot 0 before the consumer released iteration 0. -/
theorem noEmptyWait_overwrites (r : Reading) :
    ∃ s, (noEmptyWait 2 (by decide) 3 r).Reachable s ∧
      ¬ (noEmptyWait 2 (by decide) 3 r).NoPrematureOverwrite s := by
  have pass : r.passes 0 1 := by cases r <;> decide
  have r1 := (Kernel.Reachable.init (k := noEmptyWait 2 (by decide) 3 r)).step
    (.producerWait _ rfl (show 0 < 3 by decide) pass)
  have r2 := r1.step (.producerIssue _ rfl)
  have r3 := r2.step (.producerArrive _ rfl)
  have r4 := r3.step (.producerWait _ rfl (show 1 < 3 by decide) pass)
  have r5 := r4.step (.producerIssue _ rfl)
  have r6 := r5.step (.producerArrive _ rfl)
  have r7 := r6.step (.producerWait _ rfl (show 2 < 3 by decide) pass)
  have r8 := r7.step (.producerIssue _ rfl)
  refine ⟨_, r8, fun h => ?_⟩
  have e := h ⟨0, Kernel.stages_pos _⟩ 2 (by eval_state)
  simp [noEmptyWait, barrierPipe, Kernel.init] at e

/-- A consumer two phases behind. With one stage the same producer completes
three full phases before the consumer's first wait. Phase 2 has the parity of
phase 0, so the consumer's wait for phase 0 passes and it reads the data of
iteration 2. The parity bit cannot tell the two phases apart; only the empty
handshake of a sound kernel keeps the full barrier at most one phase ahead
(`Kernel.sound_safe`). -/
theorem noEmptyWait_twoPhasesBehind (r : Reading) :
    ∃ s, (noEmptyWait 1 (by decide) 3 r).Reachable s ∧
      ¬ (noEmptyWait 1 (by decide) 3 r).NoPrematureRead s := by
  have passP : r.passes 0 1 := by cases r <;> decide
  have passC : r.passes 3 0 := by cases r <;> decide
  have r0 := Kernel.Reachable.init (k := noEmptyWait 1 (by decide) 3 r)
  have r1 := r0.step (.producerWait _ rfl (show 0 < 3 by decide) passP)
  have r2 := r1.step (.producerIssue _ rfl)
  have r3 := r2.step (.land _ ⟨0, Kernel.stages_pos _⟩ 0 (by eval_state))
  have r4 := r3.step (.producerArrive _ rfl)
  have r5 := r4.step (.complete _ ⟨0, Kernel.stages_pos _⟩ (by eval_state)
    (by eval_state))
  have r6 := r5.step (.producerWait _ rfl (show 1 < 3 by decide) passP)
  have r7 := r6.step (.producerIssue _ rfl)
  have r8 := r7.step (.land _ ⟨0, Kernel.stages_pos _⟩ 1 (by eval_state))
  have r9 := r8.step (.producerArrive _ rfl)
  have r10 := r9.step (.complete _ ⟨0, Kernel.stages_pos _⟩ (by eval_state)
    (by eval_state))
  have r11 := r10.step (.producerWait _ rfl (show 2 < 3 by decide) passP)
  have r12 := r11.step (.producerIssue _ rfl)
  have r13 := r12.step (.land _ ⟨0, Kernel.stages_pos _⟩ 2 (by eval_state))
  have r14 := r13.step (.producerArrive _ rfl)
  have r15 := r14.step (.complete _ ⟨0, Kernel.stages_pos _⟩ (by eval_state)
    (by eval_state))
  have r16 := r15.step (.consumerWait _ rfl (show 0 < 3 by decide) (by eval_state; exact passC))
  refine ⟨_, r16, fun h => ?_⟩
  have e := h rfl
  eval_state at e

end VeriTile.Dist.MbarrierRing
