-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:154-168 and python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:199,243
-- Licence: MIT
-- Changes: the two CAS groups of the K11 helper transcribed as event groups; V1's two calls on the same flags composed per flag word.
import tests.lean.dist.E2ReadsFromDetermined
import bench.dist.tutorials.T06.K11Offset
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), part 2: the rank-CAS flag-reuse invariant

V1 (`all_to_all_v_2d_kernel`) calls the K11 helper
`barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, barrier_ptr)` twice in its
CTA `pid == 0` on the same flags: at D2:243, before the exchange, and at D2:199, at the end of
`exchange_split_offset_2d_intra_node` (V1 passes `barrier_ptr` as `symm_signal_ptr`).
K11 (common_ops.py:154–168) runs, on every thread `t < world_size` of rank `r`, two CAS groups:

* *publish*: `atomic_cas(symm_at(flags + r, t), 0, 1, "sys", "release")` until it reads `0`,
  i.e. wait for word `flags[r]` of rank `t` to be `0`, then set it to `1` (release);
* *consume*: `atomic_cas(flags + t, 1, 0, "sys", "acquire")` until it reads `1`,
  i.e. wait for the local word `flags[t]` to be `1` (acquire), then set it to `0`.

So word `flags[s]` of rank `d` is published only by thread `d` of rank `s` and consumed only
by thread `s` of rank `d`, once per call. This module proves, in the signed execution
relation (`Run` of a `lineLaunch`), the invariant that makes the second call on the same
flags safe (the ticket's flag-reuse invariant, decided 2026-12-04):

1. **`every_prefix`** (any script of K11 CAS groups, any number of calls, arbitrary extra
   groups that write no word): on every reachable prefix, the writes of every flag word
   alternate `1, 0, 1, 0, …` and the word holds the last one. Two publications, or two
   consumptions, never succeed back to back.
2. **`resets_le_sets`, `write_owner`**: hence, on every prefix,
   `#consumptions ≤ #publications ≤ #consumptions + 1` on each word, and each write comes
   from a K11 group of the script.
3. **`v1_flag_reuse`** (V1's two calls, every `W`, every word `flags[s]` of rank `d`,
   `d ≠ s`): on every reachable prefix of the projection of both calls, thread `s` of
   rank `d` has completed at most as many consumptions as thread `d` of rank `s` has
   completed publications, and that thread is at most one publication ahead. In particular
   the consumption of the second call (D2:199) cannot be satisfied by the publication of
   the first call (D2:243): it needs the second publication of thread `d` of rank `s`,
   which that thread issues only after its own first consumption. The exchange stores of
   rank `s` to rank `d` are made by all threads of rank `s` (`range(thread_idx, nsplits,
   threads_per_block)`); they precede thread `d`'s second publication only through the SIMT
   region exit (A14), which is not modelled here.
4. **`v1_flags_zero_at_completion`**: on every completed run of the projection, every
   publication and every consumption of both calls has happened (2 each per word) and every
   flag word is `0` again, the precondition of K11 for the next call on these flags.
   `instance_complete` applies it to a completed two-rank run (`complete_W2`) in which every
   publication and consumption wait fires, on the words `d ≠ s` as well.

**Scope.** This is a projection: the launch has one agent per participating thread
(`.thread ⟨r, [0]⟩ 0 t` for `r, t < W`), whose script is its CAS groups of both calls.
The CTA barrier at the end of K11 (`__syncthreads`), the exchange loop between the calls,
the threads `t ≥ W` and all other agents of V1 are omitted (theorem 1 allows extra
word-free groups). The group shapes are those that T06 (`K11Offset.physical_matching_lanes`)
reads from the compiled helper for two local ranks, lanes `(0,1)` and `(1,0)` of T06's call
(`groups_match_t06`); the cut correspondence for D2's own zero-offset call and for `W > 2` is
not re-run here.

Why the projection is sound for this invariant (an argument, not a theorem): every omitted
event — the CTA barrier, the SIMT region entry and exit of K11 and of the exchange, the
exchange's loads, stores and `symm_at`, the threads `t ≥ W`, the scan, the other CTAs and the
grid barrier (which writes `signal_pad[W..]`, i.e. words `flags[s]` with `s ≥ W`) — writes no
flag word `flags[s]` with `s < W`, and the omitted waits only restrict schedules, so every
prefix of the full run projects to a reachable prefix of `lineLaunch (v1Script sig W)`. This
assumes that `out_splits_offsets` and `signal_pad_ptr` are distinct regions; the compiled
theorems quantify over all region names, equal ones included. The visibility consequence (release/acquire from the exchange stores of rank
`s` to the reads of rank `d` after D2:199) additionally needs the A14 lane-to-CTA handoff
around the SIMT exchange region and is not stated here.
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.FlagReuse
open VeriTile.Dist VeriTile.Tests.E2ReadsFromDetermined

/-! ## 1. K11 CAS groups and alternation on every prefix -/

def emitE (a : Agent) (e : Event) : Emission := ⟨a, e, .noValue⟩

/-- K11's first CAS group (common_ops.py:162–163): wait for `0`, then set `1` with release. -/
def sendG (a : Agent) (p : Addr) : Group :=
  (emitE a (.wait (.word p) .eq 0 (.atomic .sys .relaxed)),
   [emitE a (.bump ⟨.word p, .set, 1, .atomic .sys .release⟩)])

/-- K11's second CAS group (common_ops.py:164–166): wait for `1` with acquire, then set `0`. -/
def recvG (a : Agent) (p : Addr) : Group :=
  (emitE a (.wait (.word p) .eq 1 (.atomic .sys .acquire)),
   [emitE a (.bump ⟨.word p, .set, 0, .atomic .sys .relaxed⟩)])

/-- An emission that writes no word: a wait, or a bump of a counter that is not a word. -/
def WordFree (x : Emission) : Prop :=
  x.data = .noValue ∧ ((∃ c cmp n m, x.event = .wait c cmp n m) ∨
    ∃ c op n m, x.event = .bump ⟨c, op, n, m⟩ ∧ ∀ q, c ≠ .word q)

/-- A group of agent `a`: a K11 CAS group on some word, or a group that writes no word. -/
def KGroup (a : Agent) (g : Group) : Prop :=
  (∃ q, g = sendG a q) ∨ (∃ q, g = recvG a q) ∨ ∀ x ∈ g.1 :: g.2, x.actor = a ∧ WordFree x

def KScript (script : Agent → Option (List Group)) : Prop :=
  ∀ a gs, script a = some gs → ∀ g ∈ gs, KGroup a g

/-- The value a write installs on word `p`: `true` for `1`, `false` for `0`. -/
def writtenBit (p : Addr) : Occurrence → Option Bool
  | .issued _ ⟨_, .bump ⟨.word q, .set, value, _⟩, _⟩ => if q = p then some (value == 1) else none
  | _ => none

/-- `false` is the zero before the first publication and after each consumption. -/
inductive Alternates : List Bool → Bool → Prop
  | empty : Alternates [] Bool.false
  | publish {ws} : Alternates ws Bool.false → Alternates (ws ++ [Bool.true]) Bool.true
  | clear {ws} : Alternates ws Bool.true → Alternates (ws ++ [Bool.false]) Bool.false

def AlternatingState (p : Addr) (s : Config Nat) : Prop :=
  ∃ bit : Bool, Alternates (s.history.filterMap (writtenBit p)) bit ∧
    (s.mem.cell p).readAs .nat = some (if bit then 1 else 0)

theorem noInit_of {script : Agent → Option (List Group)} (hk : KScript script) : NoInit script := by
  intro a gs hg g hm x hx t
  rcases hk a gs hg g hm with ⟨q, rfl⟩ | ⟨q, rfl⟩ | hfree
  · simp only [sendG, emitE, List.mem_cons, List.mem_nil_iff, or_false] at hx
    rcases hx with rfl | rfl <;> simp
  · simp only [recvG, emitE, List.mem_cons, List.mem_nil_iff, or_false] at hx
    rcases hx with rfl | rfl <;> simp
  · obtain ⟨_, _, ⟨c, cmp, n, m, he⟩ | ⟨c, op, n, m, he, _⟩⟩ := hfree x hx
    · rw [he]; simp
    · rw [he]; simp

theorem effect_wordFree (w : CellWrites) (σ : DistState) (a : Agent) {x : Emission}
    (hx : WordFree x) : effect w σ (.issued a x) = σ := by
  obtain ⟨actor, ev, dat⟩ := x
  obtain ⟨hd, ⟨c, cmp, n, m, he⟩ | ⟨c, op, n, m, he, hc⟩⟩ := hx
  · simp only at hd he; subst hd he; rfl
  · simp only at hd he; subst hd he
    cases c with
    | word q => exact absurd rfl (hc q)
    | _ => rfl

theorem writtenBit_wordFree (p : Addr) (a : Agent) {x : Emission} (hx : WordFree x) :
    writtenBit p (.issued a x) = none := by
  obtain ⟨actor, ev, dat⟩ := x
  obtain ⟨hd, ⟨c, cmp, n, m, he⟩ | ⟨c, op, n, m, he, hc⟩⟩ := hx
  · simp only at hd he; subst hd he; rfl
  · simp only at hd he; subst hd he
    cases c with
    | word q => exact absurd rfl (hc q)
    | _ => rfl

theorem memOf_append (w : CellWrites) (σ₀ : DistState) (h l : History) :
    memOf w σ₀ (h ++ l) = l.foldl (effect w) (memOf w σ₀ h) := by
  simp [memOf, List.foldl_append]

theorem foldl_wordFree (w : CellWrites) (σ : DistState) (a : Agent) (xs : List Emission)
    (hx : ∀ x ∈ xs, WordFree x) : (xs.map (Occurrence.issued a)).foldl (effect w) σ = σ := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.foldl_cons]
    rw [effect_wordFree w σ a (hx x List.mem_cons_self)]
    exact ih fun y hy => hx y (List.mem_cons_of_mem _ hy)

theorem filterMap_wordFree (p : Addr) (a : Agent) (xs : List Emission)
    (hx : ∀ x ∈ xs, WordFree x) : (xs.map (Occurrence.issued a)).filterMap (writtenBit p) = [] := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.filterMap_cons, writtenBit_wordFree p a (hx x List.mem_cons_self)]
    exact ih fun y hy => hx y (List.mem_cons_of_mem _ hy)

private theorem preserves_alternation {script : Agent → Option (List Group)} (hk : KScript script)
    {w : CellWrites} {init : DistState} {s f : Config Nat} {c : Choice} (p : Addr)
    (inv : LineInv script w init s) (alt : AlternatingState p s)
    (st : step (lineLaunch script w) s c f) : AlternatingState p f := by
  obtain ⟨bit, pattern, value⟩ := alt
  cases st with
  | @segment a pc seg m atPC code owner access success =>
    subst code; obtain rfl : s.mem = m := Option.some.inj success
    exact ⟨bit, by simpa [writtenBit, segOf, lineLaunch, emptySeg] using pattern, value⟩
  | @fire a h tl k final vs atPC owner events =>
    have log := inv.log a
    rw [atPC] at log
    obtain ⟨gs, j, hgs, atGroup, _, _⟩ := log
    have ni := noInit_of hk a gs hgs (h, tl) (List.mem_of_getElem? atGroup)
    obtain ⟨hist, _, mem, enabled⟩ := group_effect events ni inv.pending inv.mem
    have hmem : final.mem = (List.map (Occurrence.issued a) (h :: tl)).foldl (effect w) s.mem := by
      rw [mem, hist, memOf_append, ← inv.mem]
    rcases hk a gs hgs (h, tl) (List.mem_of_getElem? atGroup) with ⟨q, hq⟩ | ⟨q, hq⟩ | hfree
    · simp only [sendG, Prod.mk.injEq] at hq
      obtain ⟨rfl, rfl⟩ := hq
      by_cases hqp : q = p
      · subst hqp
        obtain ⟨old, hv, eq⟩ := enabled 0 _ (by rfl) _ _ _ _ rfl
        change old = 0 at eq
        change ((memOf w init (s.history ++ [])).cell q).readAs .nat = some old at hv
        rw [List.append_nil, ← inv.mem, value] at hv
        cases bit
        · refine ⟨Bool.true, ?_, ?_⟩
          · rw [hist]; simpa [emitE, writtenBit] using pattern.publish
          · rw [hmem]; simp [emitE, effect, SignalOp.apply, w.read_same]
        · simp_all
      · refine ⟨bit, ?_, ?_⟩
        · rw [hist]; simpa [emitE, writtenBit, hqp] using pattern
        · rw [hmem]; simp only [emitE, List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
          rw [show effect w s.mem (.issued a ⟨a, .wait (.word q) .eq 0 (.atomic .sys .relaxed), .noValue⟩)
            = s.mem from rfl]
          simp only [effect]
          rw [w.read_other _ _ _ _ (Ne.symm hqp)]; exact value
    · simp only [recvG, Prod.mk.injEq] at hq
      obtain ⟨rfl, rfl⟩ := hq
      by_cases hqp : q = p
      · subst hqp
        obtain ⟨old, hv, eq⟩ := enabled 0 _ (by rfl) _ _ _ _ rfl
        change old = 1 at eq
        change ((memOf w init (s.history ++ [])).cell q).readAs .nat = some old at hv
        rw [List.append_nil, ← inv.mem, value] at hv
        cases bit
        · simp_all
        · refine ⟨Bool.false, ?_, ?_⟩
          · rw [hist]; simpa [emitE, writtenBit] using pattern.clear
          · rw [hmem]; simp [emitE, effect, SignalOp.apply, w.read_same]
      · refine ⟨bit, ?_, ?_⟩
        · rw [hist]; simpa [emitE, writtenBit, hqp] using pattern
        · rw [hmem]; simp only [emitE, List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
          rw [show effect w s.mem (.issued a ⟨a, .wait (.word q) .eq 1 (.atomic .sys .acquire), .noValue⟩)
            = s.mem from rfl]
          simp only [effect]
          rw [w.read_other _ _ _ _ (Ne.symm hqp)]; exact value
    · have hw : ∀ x ∈ h :: tl, WordFree x := fun x hx => (hfree x hx).2
      refine ⟨bit, ?_, ?_⟩
      · rw [hist, List.filterMap_append, filterMap_wordFree p a _ hw, List.append_nil]; exact pattern
      · rw [hmem, foldl_wordFree w s.mem a _ hw]; exact value
  | deliver outstanding => simp [inv.pending] at outstanding

/-- **Headline 1 (alternation).** For any script of K11 CAS groups (any number of calls on
the same words, plus groups that write no word) and any word `p` that starts at `0`, every
reachable prefix has alternating writes `1, 0, 1, …` on `p`, and `p` holds the last one. -/
theorem every_prefix {script : Agent → Option (List Group)} (hk : KScript script)
    {w : CellWrites} {init : DistState} {sched : Schedule} {s : Config Nat} (p : Addr)
    (zero : (init.cell p).readAs .nat = some 0)
    (run : Run (lineLaunch script w) ((lineLaunch script w).initial init) sched s) :
    AlternatingState p s := by
  have initial : AlternatingState p ((lineLaunch script w).initial init) :=
    ⟨Bool.false, .empty, zero⟩
  suffices ∀ {s t : Config Nat} {cs}, Run (lineLaunch script w) s cs t →
      LineInv script w init s → AlternatingState p s → AlternatingState p t from
    this run (lineInitial _ _ _) initial
  intro s t cs rr; induction rr with
  | nil => exact fun _ h => h
  | cons st _ ih =>
    exact fun inv h => ih (lineStep (noInit_of hk) inv st) (preserves_alternation hk p inv h st)

/-! ## 2. Counting publications and consumptions -/

theorem balance {xs : List Bool} {b : Bool} (alt : Alternates xs b) :
    xs.count Bool.true = xs.count Bool.false + (if b then 1 else 0) := by
  induction alt with
  | empty => decide
  | publish _ ih => simp at ih ⊢; omega
  | clear _ ih => simp at ih ⊢; omega

/-- **Headline 2 (counts).** On every reachable prefix, each word has had at most as many
consumptions as publications, and at most one publication more. -/
theorem resets_le_sets {script : Agent → Option (List Group)} (hk : KScript script)
    {w : CellWrites} {init : DistState} {sched : Schedule} {s : Config Nat} (p : Addr)
    (zero : (init.cell p).readAs .nat = some 0)
    (run : Run (lineLaunch script w) ((lineLaunch script w).initial init) sched s) :
    (s.history.filterMap (writtenBit p)).count Bool.false ≤
        (s.history.filterMap (writtenBit p)).count Bool.true ∧
      (s.history.filterMap (writtenBit p)).count Bool.true ≤
        (s.history.filterMap (writtenBit p)).count Bool.false + 1 := by
  obtain ⟨bit, pattern, _⟩ := every_prefix hk p zero run
  have := balance pattern
  cases bit <;> simp at this <;> omega

/-- Each write of `p` in a reachable history is the set of a K11 group of the script of the
agent that issued it: a publication group for `1`, a consumption group for `0`. -/
theorem write_owner {script : Agent → Option (List Group)} (hk : KScript script)
    {w : CellWrites} {init : DistState} {f : Config Nat} (p : Addr)
    (inv : LineInv script w init f) {x : Occurrence} (hx : x ∈ f.history) {b : Bool}
    (hw : writtenBit p x = some b) :
    ∃ a gs, script a = some gs ∧ x.program? = some a ∧ (if b then sendG a p else recvG a p) ∈ gs := by
  obtain ⟨a, own⟩ := inv.progs _ hx
  have mem : x ∈ filterA a f.history := by simp [filterA, hx, own]
  rcases agentLog_mem (inv.log a) mem with rfl | ⟨gs, hg, g, member, e, he, rfl⟩
  · simp [segOf, writtenBit] at hw
  · refine ⟨a, gs, hg, own, ?_⟩
    rcases hk a gs hg g member with ⟨q, rfl⟩ | ⟨q, rfl⟩ | hfree
    · simp only [sendG, emitE, List.mem_cons, List.mem_nil_iff, or_false] at he
      rcases he with rfl | rfl
      · simp [writtenBit] at hw
      · by_cases hq : q = p
        · subst hq; simp [writtenBit] at hw; subst hw; simpa using member
        · simp [writtenBit, hq] at hw
    · simp only [recvG, emitE, List.mem_cons, List.mem_nil_iff, or_false] at he
      rcases he with rfl | rfl
      · simp [writtenBit] at hw
      · by_cases hq : q = p
        · subst hq; simp [writtenBit] at hw; subst hw; simpa using member
        · simp [writtenBit, hq] at hw
    · rw [writtenBit_wordFree p a (hfree e he).2] at hw; cases hw

/-- The two CAS groups are exactly those that T06 reads from the compiled K11 helper
(`K11Offset.groups`; `K11Offset.physical_matching_lanes` checks lanes `(0,1)` and `(1,0)` of
T06's four-rank, offset-2 call against the compiled source cuts): same events, values, scopes
and orders, for two local ranks. This ties the shape, not D2's zero-offset call or `W > 2`. -/
theorem groups_match_t06 (r t : Fin 2) :
    (VeriTile.Bench.T06.K11Offset.groups Bool.true r t).take 2 =
      [sendG (VeriTile.Bench.T06.K11Offset.lane r t) (VeriTile.Bench.T06.K11Offset.word t r),
       recvG (VeriTile.Bench.T06.K11Offset.lane r t) (VeriTile.Bench.T06.K11Offset.word r t)] := by
  fin_cases r <;> fin_cases t <;> rfl

/-! ## 3. V1's two calls on the same flags -/

/-- Thread `t` of the CTA `pid == 0` of rank `r`. -/
def lane (r t : Nat) : Agent := .thread ⟨r, [0]⟩ 0 t

/-- Word `flags[s]` of rank `d`; V1 passes `barrier_ptr = signal_pad_ptr` (D2:237) as `flags`
to both calls. -/
def flag (sig : VeriTile.Triton.RegionName) (d s : Nat) : Addr := ⟨.global d, sig, s⟩

/-- The CAS groups of one K11 call `(rank, rank, world_size, flags)` on thread `t < W` of
rank `r`: `local_rank = rank = r`, so the offset is `0`, the publication goes to word
`flags[r]` of rank `t` and the consumption reads the local word `flags[t]`. -/
def k11Call (sig : VeriTile.Triton.RegionName) (r t : Nat) : List Group :=
  [sendG (lane r t) (flag sig t r), recvG (lane r t) (flag sig r t)]

/-- V1's two calls on the same flags (D2:243, then D2:199 at the end of the exchange),
projected to the CAS groups of the participating threads. -/
def v1Script (sig : VeriTile.Triton.RegionName) (W : Nat) : Agent → Option (List Group)
  | .thread c 0 t =>
    if c.pid = [0] ∧ c.rank < W ∧ t < W then some (k11Call sig c.rank t ++ k11Call sig c.rank t)
    else none
  | _ => none

theorem v1Script_some {sig : VeriTile.Triton.RegionName} {W : Nat} {a : Agent} {gs : List Group}
    (h : v1Script sig W a = some gs) :
    ∃ r t, r < W ∧ t < W ∧ a = lane r t ∧ gs = k11Call sig r t ++ k11Call sig r t := by
  match a, h with
  | .thread c 0 t, h =>
    simp only [v1Script] at h
    split at h
    · rename_i hc
      obtain ⟨hp, hr, ht⟩ := hc
      obtain rfl := Option.some.inj h
      obtain ⟨r, pid⟩ := c
      simp only at hp hr; subst hp
      exact ⟨r, t, hr, ht, rfl, rfl⟩
    · cases h

theorem v1Script_lane {sig : VeriTile.Triton.RegionName} {W r t : Nat} (hr : r < W) (ht : t < W) :
    v1Script sig W (lane r t) = some (k11Call sig r t ++ k11Call sig r t) := by
  simp [v1Script, lane, hr, ht]

theorem v1Script_k {sig : VeriTile.Triton.RegionName} {W : Nat} : KScript (v1Script sig W) := by
  intro a gs h g hg
  obtain ⟨r, t, _, _, rfl, rfl⟩ := v1Script_some h
  simp only [k11Call, List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at hg
  rcases hg with (rfl | rfl) | (rfl | rfl)
  · exact Or.inl ⟨_, rfl⟩
  · exact Or.inr (Or.inl ⟨_, rfl⟩)
  · exact Or.inl ⟨_, rfl⟩
  · exact Or.inr (Or.inl ⟨_, rfl⟩)

theorem lane_inj {r t r' t' : Nat} (h : lane r t = lane r' t') : r = r' ∧ t = t' := by
  simp [lane] at h; exact h

theorem flag_inj {sig : VeriTile.Triton.RegionName} {d s d' s' : Nat}
    (h : flag sig d s = flag sig d' s') : d = d' ∧ s = s' := by
  simp [flag] at h; exact h

/-- The publication group on word `flags[s]` of rank `d` belongs only to thread `d` of rank `s`;
the consumption group only to thread `s` of rank `d`. -/
theorem v1_group_owner {sig : VeriTile.Triton.RegionName} {W : Nat} {a : Agent} {gs : List Group}
    (h : v1Script sig W a = some gs) {d s : Nat} {b : Bool}
    (hm : (if b then sendG a (flag sig d s) else recvG a (flag sig d s)) ∈ gs) :
    a = if b then lane s d else lane d s := by
  obtain ⟨r, t, _, _, rfl, rfl⟩ := v1Script_some h
  cases b <;>
    simp only [k11Call, sendG, recvG, emitE, List.mem_append, List.mem_cons, List.mem_nil_iff,
      or_false, or_self, Prod.mk.injEq, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq,
      true_and, and_true, Bool.false_eq_true, if_false, if_true] at hm ⊢
  · obtain ⟨hd, hs⟩ := flag_inj (by simpa using hm)
    subst hd hs; rfl
  · obtain ⟨hd, hs⟩ := flag_inj (by simpa using hm)
    subst hd hs; rfl

/-- **Headline 3 (flag reuse in V1).** On every reachable prefix of V1's two K11 calls on the
same flags, for every word `flags[s]` of rank `d` (`d, s < W`, `d = s` included): its writes
alternate; every publication (`1`) is issued by thread `d` of rank `s` and every consumption
(`0`) by thread `s` of rank `d`; and the consumptions are never ahead of the publications and
at most one behind. So the second consumption (D2:199) needs the second publication. -/
theorem v1_flag_reuse (sig : VeriTile.Triton.RegionName) (W : Nat) {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (zero : ∀ d s, (init.cell (flag sig d s)).readAs .nat = some 0)
    (run : Run (lineLaunch (v1Script sig W) w) ((lineLaunch (v1Script sig W) w).initial init) sched f)
    (d s : Nat) :
    AlternatingState (flag sig d s) f ∧
    (f.history.filterMap (writtenBit (flag sig d s))).count Bool.false ≤
        (f.history.filterMap (writtenBit (flag sig d s))).count Bool.true ∧
      (f.history.filterMap (writtenBit (flag sig d s))).count Bool.true ≤
        (f.history.filterMap (writtenBit (flag sig d s))).count Bool.false + 1 ∧
    (∀ x ∈ f.history, writtenBit (flag sig d s) x = some Bool.true → x.program? = some (lane s d)) ∧
    (∀ x ∈ f.history, writtenBit (flag sig d s) x = some Bool.false → x.program? = some (lane d s)) := by
  have inv := lineRun (noInit_of v1Script_k) run (lineInitial _ _ _)
  obtain ⟨c1, c2⟩ := resets_le_sets v1Script_k _ (zero d s) run
  refine ⟨every_prefix v1Script_k _ (zero d s) run, c1, c2, ?_, ?_⟩
  · intro x hx hw
    obtain ⟨a, gs, hg, own, hm⟩ := write_owner v1Script_k _ inv hx hw
    have := v1_group_owner hg (b := Bool.true) hm
    simp only [if_true] at this; rwa [← this]
  · intro x hx hw
    obtain ⟨a, gs, hg, own, hm⟩ := write_owner v1Script_k _ inv hx hw
    have := v1_group_owner hg (b := Bool.false) hm
    simp only [Bool.false_eq_true, if_false] at this; rwa [← this]

theorem count_own (p : Addr) (a : Agent) (b : Bool) (h : History)
    (own : ∀ x ∈ h, writtenBit p x = some b → x.program? = some a) :
    (h.filterMap (writtenBit p)).count b = ((filterA a h).filterMap (writtenBit p)).count b := by
  induction h with
  | nil => rfl
  | cons x xs ih =>
    have tail := ih (fun y mem => own y (by simp [mem]))
    by_cases owner : x.program? = some a
    · cases val : writtenBit p x <;> simp [filterA, owner, val, List.count_cons] at tail ⊢ <;> omega
    · have off : writtenBit p x ≠ some b := fun eq => owner (own x (by simp) eq)
      cases val : writtenBit p x with
      | none => simpa [filterA, owner, val, List.filterMap_cons] using tail
      | some t =>
        have ne : t ≠ b := by intro eq; subst t; exact off val
        simpa [filterA, owner, val, List.filterMap_cons, ne, Ne.symm ne] using tail

/-- The writes on word `flags[s]` of rank `d` in the complete log of thread `t` of rank `r`. -/
theorem lane_writes (sig : VeriTile.Triton.RegionName) (r t d s : Nat) :
    (fullLog (lane r t) (k11Call sig r t ++ k11Call sig r t)).filterMap (writtenBit (flag sig d s)) =
      (if flag sig t r = flag sig d s then [Bool.true] else []) ++
      (if flag sig r t = flag sig d s then [Bool.false] else []) ++
      (if flag sig t r = flag sig d s then [Bool.true] else []) ++
      (if flag sig r t = flag sig d s then [Bool.false] else []) := by
  by_cases h1 : flag sig t r = flag sig d s <;> by_cases h2 : flag sig r t = flag sig d s <;>
    simp [fullLog, logUpTo, groupLog, k11Call, sendG, recvG, emitE, segOf, writtenBit, h1, h2]

/-- **Headline 4 (flags return to zero).** On every completed run of the projection of V1's two
calls, each word `flags[s]` of rank `d` (`d, s < W`) has had exactly two publications and two
consumptions, and holds `0` again: the precondition of K11 for the next call on these flags. -/
theorem v1_flags_zero_at_completion (sig : VeriTile.Triton.RegionName) (W : Nat) {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (zero : ∀ d s, (init.cell (flag sig d s)).readAs .nat = some 0)
    (run : Run (lineLaunch (v1Script sig W) w) ((lineLaunch (v1Script sig W) w).initial init) sched f)
    (done : Complete f) {d s : Nat} (hd : d < W) (hs : s < W) :
    (f.history.filterMap (writtenBit (flag sig d s))).count Bool.true = 2 ∧
    (f.history.filterMap (writtenBit (flag sig d s))).count Bool.false = 2 ∧
    (f.mem.cell (flag sig d s)).readAs .nat = some 0 := by
  obtain ⟨_, log⟩ := lineComplete (noInit_of v1Script_k) run done
  obtain ⟨⟨bit, pattern, value⟩, _, _, own1, own0⟩ := v1_flag_reuse sig W zero run d s
  have pub := count_own _ _ Bool.true f.history own1
  have con := count_own _ _ Bool.false f.history own0
  rw [log, v1Script_lane hs hd] at pub
  rw [log, v1Script_lane hd hs] at con
  simp only [lane_writes] at pub con
  have e1 : (flag sig d s = flag sig d s) = True := eq_self _
  by_cases hsd : s = d
  · subst hsd
    simp at pub con
    refine ⟨pub, con, ?_⟩
    have := balance pattern; rw [pub, con] at this
    cases bit
    · exact value
    · simp at this
  · have h1 : ¬ flag sig s d = flag sig d s := fun h => hsd (flag_inj h).1
    simp [h1] at pub con
    refine ⟨pub, con, ?_⟩
    have := balance pattern; rw [pub, con] at this
    cases bit
    · exact value
    · simp at this

/-! ## 4. Instance and negative control -/

/-- A state whose word `flags[0]` of rank `1` reads `0`. -/
def init1 : DistState := (DistState.single default).putCell (flag "signal_pad" 1 0) (.of .nat 0)

/-- Non-vacuity: with two ranks, thread `1` of rank `0` can publish on word `flags[0]` of rank `1`
(the first CAS of D2:243); the run is reachable and the word then holds `1`. -/
theorem instance_publish (w : CellWrites) :
    ∃ sched f, Run (lineLaunch (v1Script "signal_pad" 2) w)
        ((lineLaunch (v1Script "signal_pad" 2) w).initial init1) sched f ∧
      f.history.filterMap (writtenBit (flag "signal_pad" 1 0)) = [Bool.true] ∧
      (f.mem.cell (flag "signal_pad" 1 0)).readAs .nat = some 1 := by
  have hz : (init1.cell (flag "signal_pad" 1 0)).readAs .nat = some 0 := by simp [init1]
  obtain ⟨f, run, after⟩ := turn2E (script := v1Script "signal_pad" 2) (w := w) (n := 0)
    (s := (lineLaunch (v1Script "signal_pad" 2) w).initial init1) (a := lane 0 1)
    (gs := k11Call "signal_pad" 0 1 ++ k11Call "signal_pad" 0 1)
    (x := (sendG (lane 0 1) (flag "signal_pad" 1 0)).1)
    (y := emitE (lane 0 1) (.bump ⟨.word (flag "signal_pad" 1 0), .set, 1, .atomic .sys .release⟩))
    (by simp [Launch.initial, lineLaunch, v1Script_lane])
    (v1Script_lane (by decide) (by decide)) rfl
    (by simp [sendG, emitE, lane, Agent.within]) (by simp [emitE, lane, Agent.within])
    (by intro k p m h; simp [sendG, emitE, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨1, rfl⟩)
    (by intro k p m h; simp [emitE, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨1, rfl⟩)
    rfl (by simp [Launch.initial, Quiet]) (by intro t; simp [sendG, emitE])
    (fire_waitWord hz (by rfl)) fire_set
  refine ⟨_, f, run, ?_, ?_⟩
  · rw [after.history]; simp [Launch.initial, segOf, sendG, emitE, writtenBit]
  · rw [after.mem, w.read_same]; rfl

/-- A plain publication store (no wait for `0`), the shape the second call would have without
the CAS: a single agent publishing twice on the same word. -/
def plainScript (a : Agent) (p : Addr) : Agent → Option (List Group) := fun b =>
  if b = a then some [(emitE a (.bump ⟨.word p, .set, 1, .atomic .sys .release⟩), []),
    (emitE a (.bump ⟨.word p, .set, 1, .atomic .sys .release⟩), [])] else none

theorem alternates_last {ws : List Bool} {b : Bool} (h : Alternates ws b) :
    ws.getLast? = some b ∨ (ws = [] ∧ b = Bool.false) := by
  cases h with
  | empty => exact Or.inr ⟨rfl, rfl⟩
  | publish _ => exact Or.inl (by simp)
  | clear _ => exact Or.inl (by simp)

theorem alternates_snoc_true {ws : List Bool} {b : Bool} (h : Alternates (ws ++ [Bool.true]) b) :
    Alternates ws Bool.false := by
  generalize hx : ws ++ [Bool.true] = xs at h
  cases h with
  | empty => simp at hx
  | publish h' => rename_i ws'; rwa [List.append_cancel_right hx]
  | clear _ => rename_i ws'; have := congrArg List.getLast? hx; simp at this

theorem not_alternates_true_true : ¬ ∃ b, Alternates [Bool.true, Bool.true] b := by
  rintro ⟨b, h⟩
  have h1 := alternates_snoc_true (ws := [Bool.true]) h
  rcases alternates_last h1 with h2 | ⟨h2, _⟩ <;> simp at h2

/-- **Negative.** Without the CAS wait, two publications succeed back to back: a reachable
prefix of the plain script on a word that starts at `0` is not alternating. -/
theorem plain_publication_fails (w : CellWrites) :
    ∃ sched f, Run (lineLaunch (plainScript (lane 0 1) (flag "signal_pad" 1 0)) w)
        ((lineLaunch (plainScript (lane 0 1) (flag "signal_pad" 1 0)) w).initial init1) sched f ∧
      ¬ AlternatingState (flag "signal_pad" 1 0) f := by
  let sc := plainScript (lane 0 1) (flag "signal_pad" 1 0)
  let a := lane 0 1
  let x := emitE a (.bump ⟨.word (flag "signal_pad" 1 0), .set, 1, .atomic .sys .release⟩)
  have hg : sc a = some [(x, []), (x, [])] := by simp [sc, a, x, plainScript]
  have gx : ∀ k p md, (k, p, md) ∈ x.event.accesses → ∃ r, p.space = .global r := by
    intro k p m h; simp [x, emitE, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨1, rfl⟩
  obtain ⟨f1, r1, a1⟩ := turn1E (script := sc) (w := w) (n := 0) (gs := [(x, []), (x, [])])
    (s := (lineLaunch sc w).initial init1) (a := a) (x := x)
    (by simp [Launch.initial, lineLaunch, hg]) hg rfl (by simp [x, emitE, a, lane, Agent.within]) gx
    rfl (by simp [Launch.initial, Quiet]) fire_set
  obtain ⟨f2, r2, a2⟩ := turn1E (script := sc) (w := w) (n := 1) (gs := [(x, []), (x, [])])
    (s := f1) (a := a) (x := x)
    (by rw [a1.pc]; simp) hg rfl (by simp [x, emitE, a, lane, Agent.within]) gx
    (by rw [a1.pending]; rfl)
    (by rw [a1.history]; simp [Launch.initial, Quiet, segOf, x, emitE, Occurrence.event?])
    fire_set
  refine ⟨_, f2, appendRuns' r1 r2, ?_⟩
  rintro ⟨b, h, _⟩
  rw [a2.history, a1.history] at h
  simp [Launch.initial, segOf, x, emitE, writtenBit] at h
  exact not_alternates_true_true ⟨b, h⟩

/-! ## 5. A completed run with two ranks (every wait fires) -/

/-- All cells `0`, so every flag word starts at `0`. -/
def initZ : DistState := { DistState.single default with cell := fun _ => .of .nat 0 }

theorem zeroZ (sig : VeriTile.Triton.RegionName) : ∀ d s, (initZ.cell (flag sig d s)).readAs .nat = some 0 := by
  intro d s; simp [initZ]

/-- One K11 CAS group of an agent on a word that holds the value its wait needs. -/
theorem kturn {sc : Agent → Option (List Group)} {w : CellWrites} {s : Config Nat} {a : Agent}
    {gs : List Group} {n : Nat} {p : Addr} {r : Nat} (b : Bool) (own : a.within a)
    (hs : s.pc a = some (.ready n)) (hg : sc a = some gs)
    (hx : gs[n]? = some (if b then sendG a p else recvG a p))
    (gp : p.space = .global r) (pend : s.pending = []) (q : Quiet s.history)
    (val : (s.mem.cell p).readAs .nat = some (if b then 0 else 1)) :
    ∃ sch f, Run (lineLaunch sc w) s sch f ∧ f.mem = w.put s.mem p (.of .nat (if b then 1 else 0)) ∧
      f.pending = [] ∧ Quiet f.history ∧ f.pc = Function.update s.pc a (some (.ready (n + 1))) := by
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte] at hx val ⊢
    obtain ⟨f, run, aft⟩ := turn2E (script := sc) (w := w) (s := s) (a := a) (gs := gs) (n := n)
      (x := (recvG a p).1) (y := emitE a (.bump ⟨.word p, .set, 0, .atomic .sys .relaxed⟩))
      hs hg hx own own
      (by intro k q' m h; simp [recvG, emitE, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨r, gp⟩)
      (by intro k q' m h; simp [emitE, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨r, gp⟩)
      pend q (by intro t; simp [recvG, emitE]) (fire_waitWord (v := 1) val (by rfl)) fire_set
    refine ⟨_, f, run, aft.mem, by rw [aft.pending, pend], ?_, aft.pc⟩
    rw [aft.history]; exact quiet_append q (by simp [Quiet, segOf, recvG, emitE, Occurrence.event?])
  · simp only [↓reduceIte] at hx val ⊢
    obtain ⟨f, run, aft⟩ := turn2E (script := sc) (w := w) (s := s) (a := a) (gs := gs) (n := n)
      (x := (sendG a p).1) (y := emitE a (.bump ⟨.word p, .set, 1, .atomic .sys .release⟩))
      hs hg hx own own
      (by intro k q' m h; simp [sendG, emitE, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨r, gp⟩)
      (by intro k q' m h; simp [emitE, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨r, gp⟩)
      pend q (by intro t; simp [sendG, emitE]) (fire_waitWord (v := 0) val (by rfl)) fire_set
    refine ⟨_, f, run, aft.mem, by rw [aft.pending, pend], ?_, aft.pc⟩
    rw [aft.history]; exact quiet_append q (by simp [Quiet, segOf, sendG, emitE, Occurrence.event?])

/-- Pointwise update of a table indexed by `(d, s)`. -/
def upd2 {α : Type} (v : Nat → Nat → α) (d s : Nat) (x : α) : Nat → Nat → α :=
  fun d' s' => if d' = d ∧ s' = s then x else v d' s'

/-- The state of a run of the two-rank projection: no transfer in flight, no initiation in
the history, flag word `flags[s]` of rank `d` holds `v d s`, thread `t` of rank `r` is at
`c r t`, and every other agent has finished. -/
structure Inv2 (sig : VeriTile.Triton.RegionName) (s : Config Nat) (v : Nat → Nat → Nat)
    (c : Nat → Nat → Option (Cursor Nat)) : Prop where
  pending : s.pending = []
  quiet : Quiet s.history
  vals : ∀ d e, (s.mem.cell (flag sig d e)).readAs .nat = some (v d e)
  lanes : ∀ r t, r < 2 → t < 2 → s.pc (lane r t) = c r t
  others : ∀ a, (∀ r t, r < 2 → t < 2 → a ≠ lane r t) → s.pc a = none

/-- A reachable state of the two-rank projection from `initZ`. -/
def Good2 (sig : VeriTile.Triton.RegionName) (w : CellWrites) (v : Nat → Nat → Nat)
    (c : Nat → Nat → Option (Cursor Nat)) : Prop :=
  ∃ sched s, Run (lineLaunch (v1Script sig 2) w) ((lineLaunch (v1Script sig 2) w).initial initZ) sched s ∧
    Inv2 sig s v c

theorem good2_initial (sig : VeriTile.Triton.RegionName) (w : CellWrites) :
    Good2 sig w (fun _ _ => 0) (fun _ _ => some (.ready 0)) := by
  refine ⟨[], _, .nil _, ⟨rfl, by simp [Quiet, Launch.initial], zeroZ sig, ?_, ?_⟩⟩
  · intro r t hr ht; simp [Launch.initial, lineLaunch, v1Script_lane hr ht]
  · intro a ha
    cases h : v1Script sig 2 a with
    | none => simp [Launch.initial, lineLaunch, h]
    | some gs =>
      obtain ⟨r, t, hr, ht, rfl, _⟩ := v1Script_some h
      exact absurd rfl (ha r t hr ht)

/-- One K11 CAS group of thread `t` of rank `r` in the two-rank projection. -/
theorem good2_step {sig : VeriTile.Triton.RegionName} {w : CellWrites} {v : Nat → Nat → Nat}
    {c : Nat → Nat → Option (Cursor Nat)} {r t n d e : Nat} (b : Bool)
    (g : Good2 sig w v c) (hr : r < 2) (ht : t < 2) (hs : c r t = some (.ready n))
    (hx : (k11Call sig r t ++ k11Call sig r t)[n]? =
      some (if b then sendG (lane r t) (flag sig d e) else recvG (lane r t) (flag sig d e)))
    (val : v d e = if b then 0 else 1) :
    Good2 sig w (upd2 v d e (if b then 1 else 0)) (upd2 c r t (some (.ready (n + 1)))) := by
  obtain ⟨sched, s, run, inv⟩ := g
  obtain ⟨sch, f, run', mem, pend, q, pc⟩ := kturn (sc := v1Script sig 2) (w := w) (s := s)
    (a := lane r t) (r := d) b rfl ((inv.lanes r t hr ht).trans hs) (v1Script_lane hr ht) hx rfl
    inv.pending inv.quiet (by rw [inv.vals, val])
  refine ⟨_, f, appendRuns' run run', ⟨pend, q, ?_, ?_, ?_⟩⟩
  · intro d' e'
    rw [mem]
    by_cases h : d' = d ∧ e' = e
    · obtain ⟨rfl, rfl⟩ := h; rw [w.read_same]; simp [upd2]
    · have hne : flag sig d' e' ≠ flag sig d e := fun h' => h (flag_inj h')
      rw [w.read_other _ _ _ _ hne, inv.vals]; simp [upd2, h]
  · intro r' t' hr' ht'
    rw [pc]
    by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp [upd2]
    · have hne : lane r' t' ≠ lane r t := fun h' => h (lane_inj h')
      rw [Function.update_of_ne hne, inv.lanes r' t' hr' ht']; simp [upd2, h]
  · intro a ha
    rw [pc, Function.update_of_ne (ha r t hr ht), inv.others a ha]

/-- Thread `t` of rank `r` returns after its four CAS groups. -/
theorem good2_finish {sig : VeriTile.Triton.RegionName} {w : CellWrites} {v : Nat → Nat → Nat}
    {c : Nat → Nat → Option (Cursor Nat)} {r t : Nat}
    (g : Good2 sig w v c) (hr : r < 2) (ht : t < 2) (hs : c r t = some (.ready 4)) :
    Good2 sig w v (upd2 c r t none) := by
  obtain ⟨sched, s, run, inv⟩ := g
  obtain ⟨f, run', aft⟩ := finishE (script := v1Script sig 2) (w := w) (s := s) (a := lane r t)
    (n := 4) ((inv.lanes r t hr ht).trans hs) (v1Script_lane hr ht) rfl
  refine ⟨_, f, appendRuns' run run', ⟨by rw [aft.pending, inv.pending], ?_, ?_, ?_, ?_⟩⟩
  · rw [aft.history]; exact quiet_append inv.quiet (by simp [Quiet, segOf, Occurrence.event?])
  · intro d e; rw [aft.mem]; exact inv.vals d e
  · intro r' t' hr' ht'
    rw [aft.pc]
    by_cases h : r' = r ∧ t' = t
    · obtain ⟨rfl, rfl⟩ := h; simp [upd2]
    · have hne : lane r' t' ≠ lane r t := fun h' => h (lane_inj h')
      rw [Function.update_of_ne hne, inv.lanes r' t' hr' ht']; simp [upd2, h]
  · intro a ha
    rw [aft.pc, Function.update_of_ne (ha r t hr ht), inv.others a ha]

/-- Non-vacuity of headline 4 with two ranks: a completed run of the projection exists in
which every publication wait (`eq 0`) and every consumption wait (`eq 1`, acquire) of both
calls fires, on the words `flags[0]` of rank `1` and `flags[1]` of rank `0` (`d ≠ s`) as well
as on the words `d = s`. Threads `(0,0)` and `(1,1)` run alone; threads `(0,1)` and `(1,0)`
interleave: publish, publish, consume, consume, twice. -/
theorem complete_W2 (sig : VeriTile.Triton.RegionName) (w : CellWrites) :
    ∃ sched f, Run (lineLaunch (v1Script sig 2) w)
        ((lineLaunch (v1Script sig 2) w).initial initZ) sched f ∧ Complete f := by
  have g0 := good2_initial sig w
  -- thread 0 of rank 0, word `flags[0]` of rank 0
  have g1 := good2_step (r := 0) (t := 0) (n := 0) (d := 0) (e := 0) Bool.true g0 (by decide) (by decide) rfl rfl rfl
  have g2 := good2_step (r := 0) (t := 0) (n := 1) (d := 0) (e := 0) Bool.false g1 (by decide) (by decide) rfl rfl rfl
  have g3 := good2_step (r := 0) (t := 0) (n := 2) (d := 0) (e := 0) Bool.true g2 (by decide) (by decide) rfl rfl rfl
  have g4 := good2_step (r := 0) (t := 0) (n := 3) (d := 0) (e := 0) Bool.false g3 (by decide) (by decide) rfl rfl rfl
  have g5 := good2_finish (r := 0) (t := 0) g4 (by decide) (by decide) rfl
  -- thread 1 of rank 1, word `flags[1]` of rank 1
  have g6 := good2_step (r := 1) (t := 1) (n := 0) (d := 1) (e := 1) Bool.true g5 (by decide) (by decide) rfl rfl rfl
  have g7 := good2_step (r := 1) (t := 1) (n := 1) (d := 1) (e := 1) Bool.false g6 (by decide) (by decide) rfl rfl rfl
  have g8 := good2_step (r := 1) (t := 1) (n := 2) (d := 1) (e := 1) Bool.true g7 (by decide) (by decide) rfl rfl rfl
  have g9 := good2_step (r := 1) (t := 1) (n := 3) (d := 1) (e := 1) Bool.false g8 (by decide) (by decide) rfl rfl rfl
  have g10 := good2_finish (r := 1) (t := 1) g9 (by decide) (by decide) rfl
  -- threads 1 of rank 0 and 0 of rank 1, words `flags[0]` of rank 1 and `flags[1]` of rank 0
  have g11 := good2_step (r := 0) (t := 1) (n := 0) (d := 1) (e := 0) Bool.true g10 (by decide) (by decide) rfl rfl rfl
  have g12 := good2_step (r := 1) (t := 0) (n := 0) (d := 0) (e := 1) Bool.true g11 (by decide) (by decide) rfl rfl rfl
  have g13 := good2_step (r := 0) (t := 1) (n := 1) (d := 0) (e := 1) Bool.false g12 (by decide) (by decide) rfl rfl rfl
  have g14 := good2_step (r := 1) (t := 0) (n := 1) (d := 1) (e := 0) Bool.false g13 (by decide) (by decide) rfl rfl rfl
  have g15 := good2_step (r := 0) (t := 1) (n := 2) (d := 1) (e := 0) Bool.true g14 (by decide) (by decide) rfl rfl rfl
  have g16 := good2_step (r := 1) (t := 0) (n := 2) (d := 0) (e := 1) Bool.true g15 (by decide) (by decide) rfl rfl rfl
  have g17 := good2_step (r := 0) (t := 1) (n := 3) (d := 0) (e := 1) Bool.false g16 (by decide) (by decide) rfl rfl rfl
  have g18 := good2_step (r := 1) (t := 0) (n := 3) (d := 1) (e := 0) Bool.false g17 (by decide) (by decide) rfl rfl rfl
  have g19 := good2_finish (r := 0) (t := 1) g18 (by decide) (by decide) rfl
  have g20 := good2_finish (r := 1) (t := 0) g19 (by decide) (by decide) rfl
  obtain ⟨sched, f, run, inv⟩ := g20
  refine ⟨sched, f, run, ?_, by simp [inv.pending]⟩
  intro a
  by_cases ha : ∃ r t, r < 2 ∧ t < 2 ∧ a = lane r t
  · obtain ⟨r, t, hr, ht, rfl⟩ := ha
    rw [inv.lanes r t hr ht]
    obtain rfl | rfl : r = 0 ∨ r = 1 := by omega
    all_goals obtain rfl | rfl : t = 0 ∨ t = 1 := by omega
    all_goals rfl
  · exact inv.others a fun r t hr ht h => ha ⟨r, t, hr, ht, h⟩

/-- **Instance of headline 4** (two ranks): on the completed run of `complete_W2`, every flag
word, `d ≠ s` included, has had two publications and two consumptions and holds `0` again. -/
theorem instance_complete (sig : VeriTile.Triton.RegionName) (w : CellWrites) :
    ∃ sched f, Run (lineLaunch (v1Script sig 2) w)
        ((lineLaunch (v1Script sig 2) w).initial initZ) sched f ∧ Complete f ∧
      ∀ d s, d < 2 → s < 2 →
        (f.history.filterMap (writtenBit (flag sig d s))).count Bool.true = 2 ∧
        (f.history.filterMap (writtenBit (flag sig d s))).count Bool.false = 2 ∧
        (f.mem.cell (flag sig d s)).readAs .nat = some 0 := by
  obtain ⟨sched, f, run, done⟩ := complete_W2 sig w
  exact ⟨sched, f, run, done, fun d s hd hs =>
    v1_flags_zero_at_completion sig 2 (zeroZ sig) run done hd hs⟩

#axiomsClean every_prefix
#axiomsClean resets_le_sets
#axiomsClean write_owner
#axiomsClean groups_match_t06
#axiomsClean v1_flag_reuse
#axiomsClean v1_flags_zero_at_completion
#axiomsClean instance_publish
#axiomsClean plain_publication_fails
#axiomsClean complete_W2
#axiomsClean instance_complete
#print_trust_assumptions v1_flag_reuse
#print_trust_assumptions v1_flags_zero_at_completion
#print_trust_assumptions instance_publish
#print_trust_assumptions complete_W2
#print_trust_assumptions instance_complete

end VeriTile.Bench.AllToAllVdev2DOffset.FlagReuse
