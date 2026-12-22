import VeriTile.Dist.Spec.MoE
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Nat.ModEq
import VeriTile.Meta.StatementAudit

/-! # DeepEP v1 K28 (`combine_main`, `DC:119–352`): parametric protocol model (owner list 72 item 2.4)

UNSIGNED. This file adds new statements only; no signed statement changes.

**What is parametric.** The rank count `n`, the tokens per rank `T`, the routing `R` (and through
`topkRouting` the expert count `E`, `top_k` = `K`, the expert-to-rank map and the gate weights),
the ring capacity `cap` (`num_recv_buffer_tokens`, any `cap ≥ 1`), the hidden index type `ι`
(any type; `recv_topk_weights` is covered when `ι` includes the `top_k` columns, which the source
reduces from the same slots in lanes `< num_topk`, `DC:328–339`), the payloads (`back`, any real
values) and the per-source row offsets `off` (the offsets from `rank_prefix_matrix` and
`channel_prefix_matrix`, `DC:152–163`) are all variables.

**Level of the model.** This is a hand-written protocol model, not an S4 launch: each step below is
one atomic protocol action of one agent, and a run is any finite sequence of enabled steps (every
interleaving of all agents of all ranks). The memory-model reading (release/acquire scopes,
`DataRace`, `SoundLaunch`) of the two-rank theorems in `Proofs.lean` is not part of this model.
The theorem shows that the head/tail counter protocol never overwrites an unconsumed ring slot,
that every reduction reads the rows of its own token, that every complete state holds the
combine result, and that every reachable state can complete.

**No proved link to the launch or the source.** No theorem links this protocol model to the S4
launch of `Kernels.lean` or to the pinned source; its faithfulness to `DC` rests on reading the
cited lines. The parametric S4 proof and that link are #2610.

**Agents (per receiver rank `s` and peer rank `d`).**
- sender `d → s` (`DC:171–224`): `write` (room wait `DC:175` and slot write `DC:189–210`) and
  `publish` (tail release `DC:218`);
- lane `d` of the receiver coordinator warp (`DC:239–265`): `relayTail` (`DC:253–255`) and
  `relayHead` (`DC:257–265`, with one reduction warp the minimum is that warp's head);
- the reduction warp of rank `s` (`DC:266–350`): `read` (`DC:281–316`) and `commit`
  (`DC:325`, `DC:343–345`).

**`send_head` is modelled.** The reduction warp reads `send_head` from the state (`read`, `DC:281`)
and branches on its sign and value, and `commit` advances `warp_channel_head_idx` by the source
formula `expected_head < 0 ? -expected_head - 1 : expected_head + 1` (`DC:343–345`). Its content is
the explicit hypothesis `AfterNotify.sendHead`: the value K27 (`DC:51–69`) leaves, including the
heuristic `last_head = 2^25` (`DC:51`) for an unrouted token with no later routed token. K27
rewrites only the negative entries (`DC:68–69`); the non-negative entries of routed tokens are
written by dispatch (K25 `DD:347–349`, K26 `DD:616`), and with one channel the dispatch tail
equals `pos`.

**Explicit premises for later items.** `AfterNotify` (K27's cleared head/tail words `DC:37–38` and
rewritten `send_head`) is the "after-notify state" premise that item 2.5 is to discharge from the
repaired K23/K24/K27 together with dispatch K25/K26 (the routed `send_head` entries). `RowLayout` (the sender rows hold the expert outputs in channel order) is
the dispatch-plus-expert premise for the end-to-end composition (item 2.7). `Start` is K28's own
start (`DC:168` local tail, `DC:230–237` shared-array initialization before `T.sync_threads`).

**Assumption inside the model (item 2.7).** Routing agreement: `Step.write` lets the sender
`d → s` write exactly `count R s d` rows. The source sends
`rank_prefix_matrix[send_rank_id, rank] − rank_offset` rows (`DC:152–154`), so the model assumes
that `rank_prefix_matrix` agrees with the routing `R`; this is not a premise of the theorem.

**Arithmetic.** Payloads and sums are exact reals; the BF16/FP32 reduction order of the source is
not modelled (floating point waits for upstream).

**Fixed in this model (not in the list of item 2.4; reported).** One channel (`num_sms = 2`), one
sender warp per peer (the source splits a chunk over `warps_per_rank` warps), chunk size
`num_max_send_tokens = 1`, and one reduction warp per receiver CTA (the source uses `warps - 1`
warps round-robin and a minimum over their heads). Also:
- the counters are `Nat`; the source counters are `int32`, including the `2^31 − 1` `min_head`
  sentinel (`DC:259`, `DC:263`);
- `read` and `commit` are atomic whole-row steps; the source loads 8-element chunks per lane
  (`DC:308–316`) and stores `recv_x` chunk by chunk before the head update (`DC:325`, `DC:343`);
- there is no `warp_retired` and no coordinator exit (`DC:230–232`, `DC:243–249`, `DC:347–350`):
  `relayTail` and `relayHead` are always enabled, which over-approximates the source; this is
  sound for the safety parts, and "can complete" does not cover the coordinator loop's own exit;
- `channel_src_idx_buffers` (`DC:198–202`) is not modelled (the receiver does not read it);
- any `n` is allowed, while the source needs `num_ranks ≤ 32` (`shared_channel_tail_idx[32]`,
  `lane_id < num_ranks`) and `warps_per_rank = 24 / num_ranks ≥ 1`; the model is more general,
  so no source case is lost. -/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric

open VeriTile.Dist
open scoped BigOperators

variable {n T : Nat} {ι : Type}

/-! ## Channel positions and the K27 `send_head` -/

/-- UNSIGNED. The number of tokens `t' < t` of rank `s` routed to rank `d`: the channel position of
token `t` in the queue from `d` back to `s`. -/
def pos (R : MoERouting n T) (s d : Fin n) : Nat → Nat
  | 0 => 0
  | t + 1 => pos R s d t + if h : t < T then (if d ∈ R.dest s ⟨t, h⟩ then 1 else 0) else 0

/-- UNSIGNED. The number of tokens rank `d` returns to rank `s`. -/
def count (R : MoERouting n T) (s d : Fin n) : Nat := pos R s d T

/-- UNSIGNED. The heuristic initial `last_head` of K27 (`DC:51`). -/
def k27Sentinel : Nat := 2 ^ 25

/-- UNSIGNED. `send_head[t, d]` on rank `s` after K27 (`DC:51–69`): the channel position for a routed
token; for an unrouted token, `-last_head - 1` with `last_head` the position of the next routed
token, or the heuristic `2^25` when there is none. -/
def k27SendHead (R : MoERouting n T) (s : Fin n) (t : Fin T) (d : Fin n) : Int :=
  if d ∈ R.dest s t then (pos R s d t : Int)
  else if pos R s d (t.val + 1) < count R s d then -(pos R s d t : Int) - 1
  else -(k27Sentinel : Int) - 1

/-! ## State and steps -/

/-- UNSIGNED. The protocol state. Channel-indexed fields are keyed by `(s, d)`: receiver rank `s`,
peer (returning) rank `d`. -/
structure State (n T cap : Nat) (ι : Type) where
  /-- `send_head` of each receiver rank (read by K28 at `DC:281`, never written). -/
  sendHead : Fin n → Fin T → Fin n → Int
  /-- The sender rows `x` of each rank (read at `DC:190`, never written). -/
  x : Fin n → Nat → ι → ℝ
  /-- `channel_x_buffers` on rank `s` for peer `d`. -/
  ring : Fin n × Fin n → Fin cap → ι → ℝ
  /-- Rows written by the sender `d → s` (its local tail plus an unpublished row). -/
  written : Fin n × Fin n → Nat
  /-- `channel_tail_idx` on rank `s` for peer `d`. -/
  tail : Fin n × Fin n → Nat
  /-- `shared_channel_tail_idx` of the receiver CTA of rank `s`, lane `d`. -/
  sharedTail : Fin n × Fin n → Nat
  /-- `warp_channel_head_idx` of the reduction warp of rank `s`, lane `d`. -/
  warpHead : Fin n × Fin n → Nat
  /-- `channel_head_idx` on rank `s` for peer `d`. -/
  head : Fin n × Fin n → Nat
  /-- Next token of the reduction warp of rank `s`. -/
  tok : Fin n → Nat
  /-- The reduced row of the current token once read, before it is stored. -/
  acc : Fin n → Option (ι → ℝ)
  /-- `recv_x` of each rank. -/
  out : Fin n → Fin T → ι → ℝ

/-- UNSIGNED. The ring slot of channel position `k` (`DC:186`, `DC:299`). -/
def slot (cap : Nat) (hcap : 0 < cap) (k : Nat) : Fin cap := ⟨k % cap, Nat.mod_lt _ hcap⟩

/-- UNSIGNED. The `warp_channel_head_idx` value stored after a token (`DC:343–345`). -/
def nextHead (e : Int) : Nat := (if e < 0 then -e - 1 else e + 1).toNat

/-- UNSIGNED. The row the reduction warp of rank `s` reduces for token `t` (`DC:296–323`): the sum of
slot `expected_head % cap` over every lane with `expected_head ≥ 0`. -/
def readSum {cap : Nat} (hcap : 0 < cap) (st : State n T cap ι) (s : Fin n) (t : Fin T) : ι → ℝ :=
  fun j => ∑ d ∈ Finset.univ.filter (fun d => 0 ≤ st.sendHead s t d),
    st.ring (s, d) (slot cap hcap (st.sendHead s t d).toNat) j

/-- UNSIGNED. One atomic protocol step of one agent. `off d s` is the first row of rank `d` that
returns tokens to rank `s` (`DC:152–163`). -/
inductive Step (R : MoERouting n T) (cap : Nat) (hcap : 0 < cap) (off : Fin n → Fin n → Nat) :
    State n T cap ι → State n T cap ι → Prop
  /-- Sender `d → s`: room wait `head ≥ written + 1 - cap` (`DC:175`), then the slot write. -/
  | write (st : State n T cap ι) (s d : Fin n)
      (published : st.written (s, d) = st.tail (s, d))
      (more : st.written (s, d) < count R s d)
      (room : st.written (s, d) + 1 ≤ st.head (s, d) + cap) :
      Step R cap hcap off st { st with
        ring := Function.update st.ring (s, d) (Function.update (st.ring (s, d)) (slot cap hcap (st.written (s, d))) (st.x d (off d s + st.written (s, d))))
        written := Function.update st.written (s, d) (st.written (s, d) + 1) }
  /-- Sender `d → s`: tail release (`DC:218`). -/
  | publish (st : State n T cap ι) (s d : Fin n)
      (pending : st.written (s, d) = st.tail (s, d) + 1) :
      Step R cap hcap off st { st with tail := Function.update st.tail (s, d) (st.written (s, d)) }
  /-- Coordinator lane `d` of rank `s`: tail acquire and shared release (`DC:253–255`). -/
  | relayTail (st : State n T cap ι) (s d : Fin n) :
      Step R cap hcap off st
        { st with sharedTail := Function.update st.sharedTail (s, d) (st.tail (s, d)) }
  /-- Coordinator lane `d` of rank `s`: head release when the warp head moved (`DC:257–265`). -/
  | relayHead (st : State n T cap ι) (s d : Fin n) :
      Step R cap hcap off st
        { st with head := Function.update st.head (s, d) (max (st.head (s, d)) (st.warpHead (s, d))) }
  /-- Reduction warp of rank `s`: wait for every lane with `expected_head ≥ 0` (`DC:283–287`),
  then sum the slots `expected_head % cap` (`DC:296–323`). -/
  | read (st : State n T cap ι) (s : Fin n) (t : Fin T) (at_tok : st.tok s = t.val)
      (idle : st.acc s = none)
      (ready : ∀ d, 0 ≤ st.sendHead s t d → (st.sendHead s t d).toNat < st.sharedTail (s, d)) :
      Step R cap hcap off st { st with
        acc := Function.update st.acc s (some (readSum hcap st s t)) }
  /-- Reduction warp of rank `s`: store `recv_x[t]` (`DC:325`) and every lane head (`DC:343–345`). -/
  | commit (st : State n T cap ι) (s : Fin n) (t : Fin T) (at_tok : st.tok s = t.val)
      (a : ι → ℝ) (filled : st.acc s = some a) :
      Step R cap hcap off st { st with
        out := Function.update st.out s (Function.update (st.out s) t a)
        warpHead := fun c => if c.1 = s then nextHead (st.sendHead s t c.2) else st.warpHead c
        tok := Function.update st.tok s (t.val + 1)
        acc := Function.update st.acc s none }

/-- UNSIGNED. Reachability by any interleaving of steps. -/
abbrev Reachable (R : MoERouting n T) (cap : Nat) (hcap : 0 < cap) (off : Fin n → Fin n → Nat)
    (st st' : State n T cap ι) : Prop :=
  Relation.ReflTransGen (Step R cap hcap off) st st'

/-- UNSIGNED. Every reduction warp has stored all its tokens. -/
def Complete {cap : Nat} (st : State n T cap ι) : Prop := ∀ s, st.tok s = T ∧ st.acc s = none

/-! ## Premises -/

/-- UNSIGNED. The after-notify premise (item 2.5 discharges it): K27 cleared `channel_head_idx`
and `channel_tail_idx` (`DC:37–38`) and rewrote the negative `send_head` entries (`DC:51–69`). The
non-negative entries of routed tokens come from dispatch (K25 `DD:347–349`, K26 `DD:616`), so
item 2.5 also needs K25/K26 and the one-channel fact that the dispatch tail equals `pos`. -/
structure AfterNotify (R : MoERouting n T) {cap : Nat} (st : State n T cap ι) : Prop where
  head : ∀ c, st.head c = 0
  tail : ∀ c, st.tail c = 0
  sendHead : st.sendHead = fun s t d => k27SendHead R s t d

/-- UNSIGNED. The dispatch-plus-expert premise (item 2.7): row `off d s + pos` of rank `d` holds what
rank `d` returns for the token at that channel position. -/
def RowLayout (R : MoERouting n T) {cap : Nat} (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × ι)) (st : State n T cap ι) : Prop :=
  ∀ s (t : Fin T) d, d ∈ R.dest s t → ∀ j, st.x d (off d s + pos R s d t) j = back s d (t, j)

/-- UNSIGNED. K28's own start: local tails (`DC:168`), shared arrays (`DC:230–237`), no token. -/
structure Start {cap : Nat} (st : State n T cap ι) : Prop where
  written : ∀ c, st.written c = 0
  sharedTail : ∀ c, st.sharedTail c = 0
  warpHead : ∀ c, st.warpHead c = 0
  tok : ∀ s, st.tok s = 0
  acc : ∀ s, st.acc s = none

/-! ## Arithmetic of channel positions -/

theorem pos_succ (R : MoERouting n T) (s d : Fin n) (t : Fin T) :
    pos R s d (t.val + 1) = pos R s d t + if d ∈ R.dest s t then 1 else 0 := by
  simp [pos, t.isLt]

theorem pos_succ_of_ge (R : MoERouting n T) (s d : Fin n) {t : Nat} (h : T ≤ t) :
    pos R s d (t + 1) = pos R s d t := by
  simp [pos, Nat.not_lt.mpr h]

theorem pos_mono (R : MoERouting n T) (s d : Fin n) {t t' : Nat} (h : t ≤ t') :
    pos R s d t ≤ pos R s d t' := by
  induction h with
  | refl => exact le_rfl
  | step _ ih => exact ih.trans (by simp only [pos]; omega)

theorem pos_le_count (R : MoERouting n T) (s d : Fin n) (t : Nat) : pos R s d t ≤ count R s d := by
  rcases Nat.le_total t T with h | h
  · exact pos_mono R s d h
  · induction h with
    | refl => exact le_rfl
    | step hle ih => rw [pos_succ_of_ge R s d hle]; exact ih

theorem k27SendHead_nonneg (R : MoERouting n T) (s : Fin n) (t : Fin T) (d : Fin n) :
    0 ≤ k27SendHead R s t d ↔ d ∈ R.dest s t := by
  unfold k27SendHead
  by_cases h : d ∈ R.dest s t
  · simp [h]
  · simp only [h, if_false, iff_false, not_le]; split <;> omega

theorem k27SendHead_toNat (R : MoERouting n T) (s : Fin n) (t : Fin T) (d : Fin n)
    (h : d ∈ R.dest s t) : (k27SendHead R s t d).toNat = pos R s d t := by
  simp [k27SendHead, h]

/-- The head after token `t` is its successor position, or the sentinel once nothing is left. -/
theorem nextHead_k27 (R : MoERouting n T) (s : Fin n) (t : Fin T) (d : Fin n) :
    nextHead (k27SendHead R s t d) = pos R s d (t.val + 1) ∨
      (nextHead (k27SendHead R s t d) = k27Sentinel ∧ pos R s d (t.val + 1) = count R s d) := by
  have hle := pos_le_count R s d (t.val + 1)
  rw [pos_succ]
  unfold nextHead k27SendHead
  by_cases h : d ∈ R.dest s t
  · left; simp [h]; omega
  · simp only [h, if_false, Nat.add_zero]
    rw [pos_succ] at hle
    split
    · rename_i hlt; left; rw [pos_succ] at hlt; simp only [h, if_false, Nat.add_zero] at hlt
      split <;> omega
    · rename_i hlt; right; rw [pos_succ] at hlt; simp only [h, if_false, Nat.add_zero] at hlt
      refine ⟨?_, by omega⟩
      split <;> omega

theorem slot_ne (cap : Nat) (hcap : 0 < cap) {k w : Nat} (hk : k < w) (hw : w < k + cap) :
    slot cap hcap k ≠ slot cap hcap w := by
  intro h
  have hmod : k % cap = w % cap := congrArg Fin.val h
  have hdvd : cap ∣ w - k := (Nat.modEq_iff_dvd' hk.le).mp hmod
  have := Nat.le_of_dvd (by omega) hdvd
  omega

/-! ## The invariant -/

/-- UNSIGNED. The protocol invariant. `pos R s d (st.tok s)` is the number of rows of channel
`(s, d)` the reduction warp has consumed. -/
structure Inv (R : MoERouting n T) (cap : Nat) (hcap : 0 < cap) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × ι)) (st0 st : State n T cap ι) : Prop where
  sendHead : st.sendHead = st0.sendHead
  x : st.x = st0.x
  tok : ∀ s, st.tok s ≤ T
  acc : ∀ s a, st.acc s = some a → ∃ t : Fin T, st.tok s = t.val ∧
    (∀ d ∈ R.dest s t, pos R s d t < st.sharedTail (s, d)) ∧
    a = fun j => ∑ d ∈ R.dest s t, back s d (t, j)
  consumed : ∀ s d, pos R s d (st.tok s) ≤ st.sharedTail (s, d)
  shared : ∀ c, st.sharedTail c ≤ st.tail c
  tail : ∀ c, st.tail c ≤ st.written c
  pending : ∀ c, st.written c ≤ st.tail c + 1
  bound : ∀ s d, st.written (s, d) ≤ count R s d
  window : ∀ s d, st.written (s, d) ≤ pos R s d (st.tok s) + cap
  slots : ∀ s d k, pos R s d (st.tok s) ≤ k → k < st.written (s, d) →
    st.ring (s, d) (slot cap hcap k) = st0.x d (off d s + k)
  warp : ∀ s d, st.warpHead (s, d) = pos R s d (st.tok s) ∨
    (st.warpHead (s, d) = k27Sentinel ∧ pos R s d (st.tok s) = count R s d)
  head : ∀ s d, st.head (s, d) ≤ pos R s d (st.tok s) ∨ pos R s d (st.tok s) = count R s d
  out : ∀ s (t : Fin T), t.val < st.tok s → ∀ j, st.out s t j = ∑ d ∈ R.dest s t, back s d (t, j)

section proofs
variable {R : MoERouting n T} {cap : Nat} {hcap : 0 < cap} {off : Fin n → Fin n → Nat}
  {back : Fin n → RankTensor n (Fin T × ι)} {st0 : State n T cap ι}

theorem inv_start (notify : AfterNotify R st0) (start : Start st0) :
    Inv R cap hcap off back st0 st0 where
  sendHead := rfl
  x := rfl
  tok s := by simp [start.tok s]
  acc s a h := by simp [start.acc s] at h
  consumed s d := by simp [start.tok s, pos]
  shared c := by simp [start.sharedTail c]
  tail c := by simp [notify.tail c]
  pending c := by simp [start.written c]
  bound s d := by simp [start.written (s, d)]
  window s d := by simp [start.written (s, d)]
  slots s d k _ hk := by simp [start.written (s, d)] at hk
  warp s d := by simp [start.warpHead (s, d), start.tok s, pos]
  head s d := by simp [notify.head (s, d), start.tok s, pos]
  out s t ht := by simp [start.tok s] at ht

theorem inv_step (notify : AfterNotify R st0) (layout : RowLayout R off back st0)
    {st st' : State n T cap ι} (inv : Inv R cap hcap off back st0 st)
    (step : Step R cap hcap off st st') : Inv R cap hcap off back st0 st' := by
  have hsh : st.sendHead = fun s t d => k27SendHead R s t d := inv.sendHead.trans notify.sendHead
  cases step with
  | write s d published more room =>
    have hwin : st.written (s, d) + 1 ≤ pos R s d (st.tok s) + cap := by
      rcases inv.head s d with h | h
      · omega
      · have := inv.bound s d; omega
    refine { inv with
      tail := ?_, pending := ?_, bound := ?_, window := ?_, slots := ?_ }
    · intro c; by_cases hc : c = (s, d)
      · subst hc; simp; omega
      · simp [Function.update_of_ne hc]; exact inv.tail c
    · intro c; by_cases hc : c = (s, d)
      · subst hc; simp; omega
      · simp [Function.update_of_ne hc]; exact inv.pending c
    · intro s' d'; by_cases hc : (s', d') = (s, d)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hc; simp only [Function.update_self]; omega
      · simp only [Function.update_of_ne hc]; exact inv.bound s' d'
    · intro s' d'; by_cases hc : (s', d') = (s, d)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hc; simp only [Function.update_self]; exact hwin
      · simp only [Function.update_of_ne hc]; exact inv.window s' d'
    · intro s' d' k hlo hk
      dsimp only at hlo hk ⊢
      by_cases hc : (s', d') = (s, d)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hc
        simp only [Function.update_self] at hk ⊢
        by_cases hkw : k = st.written (s', d')
        · subst hkw; simp [inv.x]
        · have hlt : k < st.written (s', d') := by omega
          rw [Function.update_of_ne (slot_ne cap hcap hlt (by omega))]
          exact inv.slots s' d' k hlo hlt
      · simp only [Function.update_of_ne hc] at hk ⊢; exact inv.slots s' d' k hlo hk
  | publish s d pending =>
    refine { inv with shared := ?_, tail := ?_, pending := ?_ }
    · intro c; by_cases hc : c = (s, d)
      · subst hc; simp; have := inv.shared (s, d); omega
      · simp [Function.update_of_ne hc]; exact inv.shared c
    · intro c; by_cases hc : c = (s, d)
      · subst hc; simp
      · simp [Function.update_of_ne hc]; exact inv.tail c
    · intro c; by_cases hc : c = (s, d)
      · subst hc; simp
      · simp [Function.update_of_ne hc]; exact inv.pending c
  | relayTail s d =>
    refine { inv with acc := ?_, consumed := ?_, shared := ?_ }
    · intro s' a h
      obtain ⟨t, ht, hready, ha⟩ := inv.acc s' a h
      refine ⟨t, ht, fun d' hd' => ?_, ha⟩
      have h1 := hready d' hd'
      by_cases hc : (s', d') = (s, d)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hc; simp only [Function.update_self]
        exact h1.trans_le (inv.shared _)
      · simp only [Function.update_of_ne hc]; exact h1
    · intro s' d'; by_cases hc : (s', d') = (s, d)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hc; simp only [Function.update_self]
        exact (inv.consumed s' d').trans (inv.shared _)
      · simp only [Function.update_of_ne hc]; exact inv.consumed s' d'
    · intro c; by_cases hc : c = (s, d)
      · subst hc; simp
      · simp [Function.update_of_ne hc]; exact inv.shared c
  | relayHead s d =>
    refine { inv with head := ?_ }
    intro s' d'; by_cases hc : (s', d') = (s, d)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hc
      simp only [Function.update_self]
      rcases inv.head s' d' with h | h
      · rcases inv.warp s' d' with w | w
        · left; omega
        · right; exact w.2
      · right; exact h
    · simp only [Function.update_of_ne hc]; exact inv.head s' d'
  | read s t at_tok idle ready =>
    refine { inv with acc := ?_ }
    intro s' a h
    by_cases hs : s' = s
    · subst hs
      simp only [Function.update_self, Option.some.injEq] at h
      subst h
      refine ⟨t, at_tok, fun d hd => ?_, ?_⟩
      · have := ready d (by rw [hsh]; exact (k27SendHead_nonneg R s' t d).mpr hd)
        rw [hsh] at this; simp only [k27SendHead_toNat R s' t d hd] at this; exact this
      · funext j
        simp only [readSum]
        have hfil : Finset.univ.filter (fun d => 0 ≤ st.sendHead s' t d) = R.dest s' t := by
          ext d; simp [hsh, k27SendHead_nonneg]
        rw [hfil]
        refine Finset.sum_congr rfl fun d hd => ?_
        have hr := ready d (by rw [hsh]; exact (k27SendHead_nonneg R s' t d).mpr hd)
        rw [hsh] at hr ⊢; simp only [k27SendHead_toNat R s' t d hd] at hr ⊢
        have hlo : pos R s' d (st.tok s') ≤ pos R s' d t := by rw [at_tok]
        have hhi : pos R s' d t < st.written (s', d) :=
          hr.trans_le ((inv.shared _).trans (inv.tail _))
        rw [inv.slots s' d _ hlo hhi]
        exact layout s' t d hd j
    · simp only [Function.update_of_ne hs] at h; exact inv.acc s' a h
  | commit s t at_tok a filled =>
    obtain ⟨t', ht', hready, ha⟩ := inv.acc s a filled
    have htt : t' = t := Fin.ext (by omega)
    subst htt
    have hmono : ∀ d, pos R s d (st.tok s) ≤ pos R s d (t'.val + 1) := fun d =>
      pos_mono R s d (by omega)
    have hcnt : ∀ d, pos R s d (st.tok s) = count R s d → pos R s d (t'.val + 1) = count R s d :=
      fun d h => le_antisymm (pos_le_count _ _ _ _) (h ▸ hmono d)
    refine
      { sendHead := inv.sendHead, x := inv.x, tok := ?_, acc := ?_, consumed := ?_,
        shared := inv.shared, tail := inv.tail, pending := inv.pending, bound := inv.bound,
        window := ?_, slots := ?_, warp := ?_, head := ?_, out := ?_ }
    · intro s'; by_cases hs : s' = s
      · subst hs; simp; exact t'.isLt
      · simp [Function.update_of_ne hs]; exact inv.tok s'
    · intro s' a' h; by_cases hs : s' = s
      · subst hs; simp at h
      · simp only [Function.update_of_ne hs] at h ⊢; exact inv.acc s' a' h
    · intro s' d; by_cases hs : s' = s
      · subst hs; simp only [Function.update_self]
        rw [pos_succ]
        split
        · rename_i hd; have := hready d hd; omega
        · rw [← at_tok]; simpa using inv.consumed s' d
      · simp only [Function.update_of_ne hs]; exact inv.consumed s' d
    · intro s' d; by_cases hs : s' = s
      · subst hs; simp only [Function.update_self]; have := inv.window s' d; have := hmono d; omega
      · simp only [Function.update_of_ne hs]; exact inv.window s' d
    · intro s' d k hlo hk; by_cases hs : s' = s
      · subst hs; simp only [Function.update_self] at hlo
        exact inv.slots s' d k ((hmono d).trans hlo) hk
      · simp only [Function.update_of_ne hs] at hlo; exact inv.slots s' d k hlo hk
    · intro s' d; by_cases hs : s' = s
      · subst hs; simp only [Function.update_self, if_true]; rw [hsh]; exact nextHead_k27 R s' t' d
      · simp only [Function.update_of_ne hs, hs, if_false]; exact inv.warp s' d
    · intro s' d; by_cases hs : s' = s
      · subst hs; simp only [Function.update_self]
        rcases inv.head s' d with h | h
        · left; exact h.trans (hmono d)
        · right; exact hcnt d h
      · simp only [Function.update_of_ne hs]; exact inv.head s' d
    · intro s' u hu j; by_cases hs : s' = s
      · subst hs; simp only [Function.update_self] at hu ⊢
        by_cases hut : u = t'
        · subst hut; simp [ha]
        · rw [Function.update_of_ne hut]
          exact inv.out s' u (by have : u.val ≠ t'.val := fun e => hut (Fin.ext e); omega) j
      · simp only [Function.update_of_ne hs] at hu ⊢; exact inv.out s' u hu j

theorem inv_reachable (notify : AfterNotify R st0) (layout : RowLayout R off back st0)
    (start : Start st0) {st : State n T cap ι} (r : Reachable R cap hcap off st0 st) :
    Inv R cap hcap off back st0 st := by
  induction r with
  | refl => exact inv_start notify start
  | tail _ step ih => exact inv_step notify layout ih step

/-! ## Progress -/

/-- UNSIGNED. A measure that every `write`, `publish`, `read`, `commit` and every effective
`relayTail` decreases; `relayHead` is only used just before a `write`. -/
def measure (R : MoERouting n T) {cap : Nat} (st : State n T cap ι) : Nat :=
  (∑ s, (2 * (T - st.tok s) + if st.acc s = none then 1 else 0)) +
    ∑ c : Fin n × Fin n, (2 * (count R c.1 c.2 - st.written c) + 2 * (count R c.1 c.2 - st.tail c) +
      (st.tail c - st.sharedTail c))

private theorem sum_lt_update {α : Type} [Fintype α] [DecidableEq α] (f g : α → Nat) (i : α)
    (same : ∀ j, j ≠ i → f j = g j) (lt : f i < g i) : ∑ j, f j < ∑ j, g j :=
  Finset.sum_lt_sum (fun j _ => by
      by_cases hj : j = i
      · subst hj; exact lt.le
      · exact (same j hj).le)
    ⟨i, Finset.mem_univ _, lt⟩

theorem progress (notify : AfterNotify R st0) (layout : RowLayout R off back st0)
    (start : Start st0) {st : State n T cap ι} (r : Reachable R cap hcap off st0 st)
    (incomplete : ¬ Complete st) :
    ∃ st', Reachable R cap hcap off st st' ∧ measure R st' < measure R st := by
  have inv := inv_reachable notify layout start r
  have hsh : st.sendHead = fun s t d => k27SendHead R s t d := inv.sendHead.trans notify.sendHead
  simp only [Complete, not_forall] at incomplete
  obtain ⟨s, hs⟩ := incomplete
  cases hacc : st.acc s with
  | some a =>
    obtain ⟨t, ht, -, -⟩ := inv.acc s a hacc
    refine ⟨_, .single (.commit st s t ht a hacc), ?_⟩
    unfold measure
    apply Nat.add_lt_add_right
    apply sum_lt_update _ _ s
    · intro j hj; simp [Function.update_of_ne hj]
    · simp [hacc, ht]; omega
  | none =>
    have htok : st.tok s < T := by
      have := inv.tok s; have : st.tok s ≠ T := fun h => hs ⟨h, hacc⟩; omega
    let t : Fin T := ⟨st.tok s, htok⟩
    by_cases hready : ∀ d, 0 ≤ st.sendHead s t d → (st.sendHead s t d).toNat < st.sharedTail (s, d)
    · refine ⟨_, .single (.read st s t rfl hacc hready), ?_⟩
      unfold measure
      apply Nat.add_lt_add_right
      apply sum_lt_update _ _ s
      · intro j hj; simp [Function.update_of_ne hj]
      · simp [hacc]
    · simp only [not_forall, not_lt] at hready
      obtain ⟨d, hnn, hblk⟩ := hready
      rw [hsh] at hnn hblk
      have hd : d ∈ R.dest s t := (k27SendHead_nonneg R s t d).mp hnn
      rw [k27SendHead_toNat R s t d hd] at hblk
      have hcons := inv.consumed s d
      by_cases hrelay : st.sharedTail (s, d) < st.tail (s, d)
      · refine ⟨_, .single (.relayTail st s d), ?_⟩
        unfold measure
        apply Nat.add_lt_add_left
        apply sum_lt_update _ _ (s, d)
        · intro j hj; simp [Function.update_of_ne hj]
        · simp; omega
      · have htail : st.tail (s, d) = pos R s d t := by
          have := inv.shared (s, d); simp only [t] at hblk ⊢; omega
        have hpend := inv.pending (s, d)
        have htw := inv.tail (s, d)
        by_cases hp : st.written (s, d) = st.tail (s, d) + 1
        · refine ⟨_, .single (.publish st s d hp), ?_⟩
          unfold measure
          apply Nat.add_lt_add_left
          apply sum_lt_update _ _ (s, d)
          · intro j hj; simp [Function.update_of_ne hj]
          · have := inv.bound s d; simp; omega
        · have hw : st.written (s, d) = st.tail (s, d) := by omega
          have hlt : pos R s d t < count R s d := by
            have h1 := pos_succ R s d t; have h2 := pos_le_count R s d (t.val + 1)
            simp only [hd, if_true] at h1; omega
          have hwarp : st.warpHead (s, d) = pos R s d t := by
            rcases inv.warp s d with h | h
            · exact h
            · exact absurd h.2 (by simp only [t] at hlt ⊢; omega)
          let st1 : State n T cap ι :=
            { st with head := Function.update st.head (s, d) (max (st.head (s, d)) (st.warpHead (s, d))) }
          have room : st1.written (s, d) + 1 ≤ st1.head (s, d) + cap := by
            simp only [st1, Function.update_self]; omega
          refine ⟨_, .tail (.single (.relayHead st s d))
            (.write st1 s d (by simpa [st1] using hw) (by simp only [st1]; omega) room), ?_⟩
          unfold measure
          apply Nat.add_lt_add_left
          apply sum_lt_update _ _ (s, d)
          · intro j hj; simp [st1, Function.update_of_ne hj]
          · have := inv.bound s d; simp [st1]; omega

theorem canComplete (notify : AfterNotify R st0) (layout : RowLayout R off back st0)
    (start : Start st0) {st : State n T cap ι} (r : Reachable R cap hcap off st0 st) :
    ∃ st', Reachable R cap hcap off st st' ∧ Complete st' := by
  induction h : measure R st using Nat.strong_induction_on generalizing st with
  | _ m ih =>
    by_cases hc : Complete st
    · exact ⟨st, .refl, hc⟩
    · obtain ⟨st1, r1, lt⟩ := progress notify layout start r hc
      obtain ⟨st2, r2, c2⟩ := ih _ (h ▸ lt) (r.trans r1) rfl
      exact ⟨st2, r1.trans r2, c2⟩

end proofs

/-! ## Headline -/

/-- UNSIGNED. Owner list 72 item 2.4. K28 (`combine_main`, repaired head/tail protocol) on the
parametric protocol model, for every rank count `n`, tokens per rank `T`, routing `R`, ring
capacity `cap ≥ 1`, hidden index type `ι`, payload `back` and row offsets `off`. From any start
`st0` satisfying the after-notify premise `AfterNotify` (to be discharged by item 2.5), the row
layout `RowLayout` (item 2.7) and K28's own `Start`, every state reached by any interleaving:
(1) holds in every unconsumed slot of every channel the row its sender wrote for that position
(no overwrite) and never has more than `cap` rows in flight;
(2) has, for every rank whose reduction warp holds a read row, the sum over the token's
destination ranks of what they return for that token;
(3) if complete, holds in `recv_x` the combine result for every token, in every reduction order
covering the destination ranks (`moeCombine`), and every channel is drained;
(4) can be completed by some further interleaving.
Steps are atomic protocol actions; the memory-model reading of the two-rank S4 theorems is not
part of this statement, and no theorem links this model to the S4 launch or the source (#2610). -/
theorem parametricCombine_correct (R : MoERouting n T) (cap : Nat) (hcap : 0 < cap)
    (off : Fin n → Fin n → Nat) (back : Fin n → RankTensor n (Fin T × ι)) (st0 : State n T cap ι)
    (notify : AfterNotify R st0) (layout : RowLayout R off back st0) (start : Start st0) :
    (∀ st, Reachable R cap hcap off st0 st → ∀ s d,
      st.written (s, d) ≤ pos R s d (st.tok s) + cap ∧
      ∀ k, pos R s d (st.tok s) ≤ k → k < st.written (s, d) →
        st.ring (s, d) (slot cap hcap k) = st0.x d (off d s + k)) ∧
    (∀ st, Reachable R cap hcap off st0 st → ∀ s a, st.acc s = some a →
      ∃ t : Fin T, st.tok s = t.val ∧ a = fun j => ∑ d ∈ R.dest s t, back s d (t, j)) ∧
    (∀ st, Reachable R cap hcap off st0 st → Complete st →
      (∀ order : Fin n → Fin T → ReduceOrder (Fin n), (∀ s t, (order s t).CoversOn (R.dest s t)) →
        ∀ s t j, st.out s t j = moeCombine order back s (t, j)) ∧
      ∀ s d, st.tail (s, d) = count R s d) ∧
    (∀ st, Reachable R cap hcap off st0 st →
      ∃ st', Reachable R cap hcap off st st' ∧ Complete st') := by
  refine ⟨fun st r s d => ?_, fun st r s a h => ?_, fun st r hc => ?_,
    fun st r => canComplete notify layout start r⟩
  · have inv := inv_reachable (back := back) notify layout start r
    exact ⟨inv.window s d, inv.slots s d⟩
  · obtain ⟨t, ht, -, ha⟩ := (inv_reachable notify layout start r).acc s a h
    exact ⟨t, ht, ha⟩
  · have inv := inv_reachable (back := back) notify layout start r
    refine ⟨fun order cover s t j => ?_, fun s d => ?_⟩
    · rw [inv.out s t (by rw [(hc s).1]; exact t.isLt) j]
      exact (ReduceOrder.eval_eq_sum_of_coversOn (fun d => back s d (t, j)) (cover s t)).symm
    · have h1 := inv.consumed s d; have h2 := inv.shared (s, d); have h3 := inv.tail (s, d)
      have h4 := inv.bound s d
      rw [(hc s).1] at h1; unfold count at h4 ⊢; omega

#axiomsClean parametricCombine_correct

/-! ## The premises are satisfiable -/

theorem pos_le_self (R : MoERouting n T) (s d : Fin n) (t : Nat) : pos R s d t ≤ t := by
  induction t with
  | zero => simp [pos]
  | succ t ih => simp only [pos]; split <;> (try split) <;> omega

theorem pos_injective (R : MoERouting n T) (s d : Fin n) {t t' : Fin T} (ht : d ∈ R.dest s t)
    (ht' : d ∈ R.dest s t') (h : pos R s d t = pos R s d t') : t = t' := by
  have key : ∀ {u u' : Fin T}, d ∈ R.dest s u → u < u' → pos R s d u < pos R s d u' := by
    intro u u' hu lt
    have h1 := pos_succ R s d u
    have h2 := pos_mono R s d (show u.val + 1 ≤ u'.val from lt)
    simp only [hu, if_true] at h1; omega
  rcases lt_trichotomy t t' with lt | eq | gt
  · exact absurd h (key ht lt).ne
  · exact eq
  · exact absurd h (key ht' gt).ne'

private theorem decode {T a b p p' : Nat} (hp : p < T) (hp' : p' < T)
    (h : T * a + p = T * b + p') : a = b ∧ p = p' := by
  have hab : a = b := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with lt | lt
    · have := Nat.mul_le_mul_left T (show a + 1 ≤ b from lt); rw [Nat.mul_succ] at this
      generalize T * a = A at *; generalize T * b = B at *; omega
    · have := Nat.mul_le_mul_left T (show b + 1 ≤ a from lt); rw [Nat.mul_succ] at this
      generalize T * a = A at *; generalize T * b = B at *; omega
  subst hab; exact ⟨rfl, by omega⟩

open Classical in
/-- UNSIGNED. Sender rows laid out by source rank: row `T * s + pos` of rank `d` holds what `d`
returns for the token of rank `s` at that channel position. -/
noncomputable def witnessRows (R : MoERouting n T) (back : Fin n → RankTensor n (Fin T × ι)) :
    Fin n → Nat → ι → ℝ := fun d i j =>
  if h : ∃ q : Fin n × Fin T, d ∈ R.dest q.1 q.2 ∧ T * q.1.val + pos R q.1 d q.2 = i then
    back (Classical.choose h).1 d ((Classical.choose h).2, j)
  else 0

/-- UNSIGNED. Non-vacuity: for every routing, capacity and payload, some start state satisfies
`AfterNotify`, `RowLayout` and `Start`. -/
theorem premises_satisfiable (R : MoERouting n T) (cap : Nat)
    (back : Fin n → RankTensor n (Fin T × ι)) :
    ∃ (off : Fin n → Fin n → Nat) (st0 : State n T cap ι),
      AfterNotify R st0 ∧ RowLayout R off back st0 ∧ Start st0 := by
  refine ⟨fun _ s => T * s.val,
    { sendHead := fun s t d => k27SendHead R s t d, x := witnessRows R back,
      ring := fun _ _ _ => 0, written := fun _ => 0, tail := fun _ => 0, sharedTail := fun _ => 0,
      warpHead := fun _ => 0, head := fun _ => 0, tok := fun _ => 0, acc := fun _ => none,
      out := fun _ _ _ => 0 },
    ⟨fun _ => rfl, fun _ => rfl, rfl⟩, ?_, ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl,
      fun _ => rfl⟩⟩
  intro s t d hd j
  have hex : ∃ q : Fin n × Fin T, d ∈ R.dest q.1 q.2 ∧
      T * q.1.val + pos R q.1 d q.2 = T * s.val + pos R s d t := ⟨(s, t), hd, rfl⟩
  have uniq' : ∀ q : Fin n × Fin T, (d ∈ R.dest q.1 q.2 ∧
      T * q.1.val + pos R q.1 d q.2 = T * s.val + pos R s d t) → q = (s, t) := by
    rintro ⟨s', t'⟩ ⟨hq, heq⟩
    dsimp only at hq heq
    have lt1 := (pos_le_self R s' d t').trans_lt t'.isLt
    have lt2 := (pos_le_self R s d t).trans_lt t.isLt
    obtain ⟨hs, hp⟩ := decode lt1 lt2 heq
    have hs' : s' = s := Fin.ext hs
    subst hs'
    rw [pos_injective R s' d hq hd hp]
  have uniq := uniq' _ (Classical.choose_spec hex)
  show witnessRows R back d (T * s.val + pos R s d t) j = back s d (t, j)
  simp only [witnessRows, dif_pos hex, uniq]

#axiomsClean premises_satisfiable

/-! ## Experts and `top_k` as variables -/

/-- UNSIGNED. The routing of `top_k = K` expert choices out of `E` experts: `topk s t k` is the `k`-th
selected expert of token `t` of rank `s` (`none` for a masked choice, `-1` in the source),
`rankOf e` the rank owning expert `e`, and `w s t k` the gate weight of choice `k`. -/
noncomputable def topkRouting (E K : Nat) (topk : Fin n → Fin T → Fin K → Option (Fin E))
    (rankOf : Fin E → Fin n) (w : Fin n → Fin T → Fin K → ℝ) : MoERouting n T where
  dest s t := by
    classical
    exact Finset.univ.filter fun d => ∃ k e, topk s t k = some e ∧ rankOf e = d
  weight s t d := by
    classical
    exact ∑ k ∈ Finset.univ.filter (fun k => ∃ e, topk s t k = some e ∧ rankOf e = d), w s t k

/-- UNSIGNED. Owner list 72 item 2.4. `parametricCombine_correct` with the expert count `E` and
`top_k = K` as variables: the routing comes from any `top_k` expert table. -/
theorem parametricCombine_correct_topk (E K : Nat) (topk : Fin n → Fin T → Fin K → Option (Fin E))
    (rankOf : Fin E → Fin n) (w : Fin n → Fin T → Fin K → ℝ) (cap : Nat) (hcap : 0 < cap)
    (off : Fin n → Fin n → Nat) (back : Fin n → RankTensor n (Fin T × ι)) (st0 : State n T cap ι)
    (notify : AfterNotify (topkRouting E K topk rankOf w) st0)
    (layout : RowLayout (topkRouting E K topk rankOf w) off back st0) (start : Start st0) :
    ∀ st, Reachable (topkRouting E K topk rankOf w) cap hcap off st0 st → Complete st →
      ∀ s t j, st.out s t j = ∑ d ∈ (topkRouting E K topk rankOf w).dest s t, back s d (t, j) := by
  intro st r hc s t j
  have inv := inv_reachable (back := back) notify layout start r
  exact inv.out s t (by rw [(hc s).1]; exact t.isLt) j

#axiomsClean parametricCombine_correct_topk

end VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
