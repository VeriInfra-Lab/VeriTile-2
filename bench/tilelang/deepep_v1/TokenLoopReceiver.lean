import bench.tilelang.deepep_v1.TokenLoopRewrite
import VeriTile.TileLang.Scale.WarpOps

/-! # K25 and K26 receiver loops `DD:451` and `DD:693`: prep for owner option (a)

UNSIGNED, candidate, prepared while the owner's answer on option (a) is pending (owner list 59;
#2597, owner list 80 item 7a). Nothing here is registered as a premise.

Each round of `while num_tokens_to_recv > 0` subtracts `tail - head`. Option (a) derives
`tail - head > 0` from three facts about the sender. This module proves what the sender's program
text gives, and keeps the rest as named hypotheses of `tail_ahead`.

**From the sender's text (proved).**
1. *The tail only grows* (`k25_round_grows`, `k26_round_grows`, `k25_loop_grows`,
   `k26_loop_grows`): no run of a sender round, or of the whole sender loop, decreases
   `cached_channel_tail_idx`. A sound per-path analysis (`growsL`, `run_grows`) checks that every
   write to it is `+= c` with a literal `c ≥ 0`, through `if`, `continue`, `break` and nested
   `while`.
2. *The tail word has one store site, which stores the grown value* (`k25_tail_sites`,
   `k26_tail_sites`): among all leaf statements of the kernel body, exactly two refer to
   `channel_tail_idx`: the sender's `T.st(channel_tail_idx[..], cached_channel_tail_idx, ..)` and
   the receiver's `T.ld` at `DD:453`/`DD:695`. The store is the last statement of the sender
   round (`DD:411–418`), alone under `send_warp_id_in_rank == 0 and T.shuffle_elect(32)`. So the
   value stored in round `r` is `cached_channel_tail_idx` at the end of round `r`, and by 1. these
   values do not decrease from round to round (`round_values_mono`).
3. *One writer per tail word* (`single_writer`): two sender threads that store to the same word
   `channel_tail_idx[bx / 2, rank]` on PE `tx / P` (with `P = num_threads_per_rank`, `32 ∣ P`),
   both with `bx` even and `send_warp_id_in_rank = (tx % P) / 32 = 0`, are in the same block and
   the same warp. That they are the same lane is the DL-152 reading of `T.shuffle_elect`; it is
   the hypothesis `helect`.

**Kept as hypotheses (not provable from the sender's text).**
- *Read coherence* of one word (`hcoh`): the receiver's successive polls of the tail word read
  stores at non-decreasing positions of the single writer's store order.
- *Initial value*: the word holds `0` before the first store (the launch zeroes it).
- *The receiver's head* is its previous read (`hhead`). This is receiver text (`DD:462`, `DD:466`,
  `DD:507`); it is not proved here.
- *The poll exit* (`hexit`): the round's tail differs from the head (`DD:456–458`).
- *The shared publish* (`DD:457`, `DD:461`, `DD:462`): for threads other than
  `recv_thread_id_in_rank == 0`, the tail value arrives through `shared_channel_tail_idx` and the
  named barrier `T.sync_threads(responsible_rank, num_threads_per_rank)`. That this value is
  thread 0's read is the named-barrier reading of #1557; `tail_ahead_published` takes it as the
  hypothesis `hpub`.

`tail_ahead` concludes `tail - head > 0` for every round, so each round of `DD:451`/`DD:693`
decreases `num_tokens_to_recv` by at least one.

**Caveat inherited from `TokenLoopCounting`.** `Reading.frame` uses `Params.writtenNames`, which
for a call is only its layout coordinates. `T.ld(src, value)` writes `value`, so a reading that
models `T.ld` faithfully does not satisfy `frame`. Facts 1 and 2 do not use a `T.ld`
destination (`cached_channel_tail_idx` is not one in the sender), but a `Reading` instance for
the executor needs the frame law to include `T.ld` destinations first.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
open Lean VeriTile.TileLang

variable {σ : Type}

/-! ## 14. A scalar that only grows -/

mutual
/-- Every write to `x` is `x += c` with a literal `c`, at any depth. -/
def growsS (x : Name) : Statement → Bool
  | .branch _ yes no => growsL x yes && growsL x no
  | .whileLoop _ b => growsL x b
  | .continueLoop | .breakLoop => Bool.true
  | .assign p v => !(Params.writtenNames (.assign p v)).contains x
  | .annotate n sh d => !(Params.writtenNames (.annotate n sh d)).contains x
  | .update p o v => !(Params.writtenNames (.update p o v)).contains x ||
      (incOf x (.update p o v)).isSome
  | .invoke f as => !(Params.writtenNames (.invoke f as)).contains x
  | .ret v => !(Params.writtenNames (.ret v)).contains x
  | .loop bs it as b => !(Params.writtenNames (.loop bs it as b)).contains x
  | .kernel g bs b => !(Params.writtenNames (.kernel g bs b)).contains x
  | .role n b => !(Params.writtenNames (.role n b)).contains x
  | .assertStatic c m => !(Params.writtenNames (.assertStatic c m)).contains x
def growsL (x : Name) : List Statement → Bool
  | [] => Bool.true
  | st :: ss => growsS x st && growsL x ss
end

theorem growsS_plain {R : Reading σ} {x : Name} {st : Statement} {s s₁ : σ}
    (hp : plain st = Bool.true) (hg : growsS x st = Bool.true) (hl : R.leaf s st s₁) :
    R.val s x ≤ R.val s₁ x := by
  have key : (x ∉ Params.writtenNames st) ∨ (incOf x st).isSome = Bool.true := by
    cases st <;> simp_all [plain, growsS]
  rcases key with hx | hi
  · rw [R.frame _ _ _ _ hl hx]
  · obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp hi
    obtain ⟨n, rfl, rfl⟩ := incOf_some hc
    rw [R.add _ _ _ _ _ hl (R.eval_int _ _)]
    omega

/-- **Soundness of `growsL`**: no run of a list it accepts decreases `x`, however the list is
left. -/
theorem run_grows {R : Reading σ} {x : Name} {s s' : σ} {l : List Statement} {e : Exit}
    (h : Run R s l s' e) (hg : growsL x l = Bool.true) : R.val s x ≤ R.val s' x := by
  induction h with
  | nil => exact le_refl _
  | leaf hp hl _ ih =>
    simp only [growsL, Bool.and_eq_true] at hg
    exact le_trans (growsS_plain hp hg.1 hl) (ih hg.2)
  | branch b _ _ _ ih₁ ih₂ =>
    simp only [growsL, growsS, Bool.and_eq_true] at hg
    exact le_trans (ih₁ (by cases b <;> simp [hg.1.1, hg.1.2])) (ih₂ hg.2)
  | branchJump b _ _ _ ih =>
    simp only [growsL, growsS, Bool.and_eq_true] at hg
    exact ih (by cases b <;> simp [hg.1.1, hg.1.2])
  | cont => exact le_refl _
  | brk => exact le_refl _
  | whileDone _ _ ih =>
    simp only [growsL, growsS, Bool.and_eq_true] at hg
    exact ih hg.2
  | whileRound _ _ _ _ ih₁ ih₂ =>
    have hg' := hg
    simp only [growsL, growsS, Bool.and_eq_true] at hg'
    exact le_trans (ih₁ hg'.1) (ih₂ hg)
  | whileBreak _ _ _ ih₁ ih₂ =>
    simp only [growsL, growsS, Bool.and_eq_true] at hg
    exact le_trans (ih₁ hg.1) (ih₂ hg.2)

/-! ## 15. The sender's tail -/

theorem sender_grows_checks :
    growsL `cached_channel_tail_idx k25Outer = Bool.true ∧
    growsL `cached_channel_tail_idx [.whileLoop outerC k25Outer] = Bool.true ∧
    growsL `cached_channel_tail_idx k26Outer = Bool.true ∧
    growsL `cached_channel_tail_idx [.whileLoop outerC k26Outer] = Bool.true := by decide +kernel

/-- **Fact 1, K25**: a sender round (`DD:333–418`) never decreases `cached_channel_tail_idx`. -/
theorem k25_round_grows (R : Reading σ) {s s' : σ} {e : Exit} (h : Run R s k25Outer s' e) :
    R.val s `cached_channel_tail_idx ≤ R.val s' `cached_channel_tail_idx :=
  run_grows h sender_grows_checks.1

/-- **Fact 1, K25**: nor does the whole sender loop `DD:332`. -/
theorem k25_loop_grows (R : Reading σ) {s s' : σ} {e : Exit}
    (h : Run R s [.whileLoop outerC k25Outer] s' e) :
    R.val s `cached_channel_tail_idx ≤ R.val s' `cached_channel_tail_idx :=
  run_grows h sender_grows_checks.2.1

/-- **Fact 1, K26** (`DD:602–687`). -/
theorem k26_round_grows (R : Reading σ) {s s' : σ} {e : Exit} (h : Run R s k26Outer s' e) :
    R.val s `cached_channel_tail_idx ≤ R.val s' `cached_channel_tail_idx :=
  run_grows h sender_grows_checks.2.2.1

theorem k26_loop_grows (R : Reading σ) {s s' : σ} {e : Exit}
    (h : Run R s [.whileLoop outerC k26Outer] s' e) :
    R.val s `cached_channel_tail_idx ≤ R.val s' `cached_channel_tail_idx :=
  run_grows h sender_grows_checks.2.2.2

/-- The values at the ends of successive sender rounds do not decrease, so neither do the values
the tail store `DD:412` writes (it is the last statement of each round and stores
`cached_channel_tail_idx`). -/
theorem round_values_mono (R : Reading σ) (body : List Statement)
    (hround : ∀ {s s' : σ} {e : Exit}, Run R s body s' e →
      R.val s `cached_channel_tail_idx ≤ R.val s' `cached_channel_tail_idx)
    (u : Nat → σ) (N : Nat) (hrun : ∀ r < N, ∃ e, Run R (u r) body (u (r + 1)) e) :
    ∀ r₁ r₂, r₁ ≤ r₂ → r₂ ≤ N →
      R.val (u r₁) `cached_channel_tail_idx ≤ R.val (u r₂) `cached_channel_tail_idx := by
  intro r₁ r₂ h₁₂ h₂
  induction r₂ with
  | zero => obtain rfl : r₁ = 0 := by omega
            exact le_refl _
  | succ r ih =>
    rcases Nat.lt_or_ge r₁ (r + 1) with hlt | hge
    · obtain ⟨e, he⟩ := hrun r (by omega)
      exact le_trans (ih (by omega) (by omega)) (hround he)
    · obtain rfl : r₁ = r + 1 := by omega
      exact le_refl _

/-! ## 16. The tail word's sites -/

mutual
/-- The leaf statements of a list, at any depth. -/
def leavesS : Statement → List Statement
  | .branch _ yes no => leavesL yes ++ leavesL no
  | .whileLoop _ b | .loop _ _ _ b | .kernel _ _ b | .role _ b => leavesL b
  | st => [st]
def leavesL : List Statement → List Statement
  | [] => []
  | st :: ss => leavesS st ++ leavesL ss
end

/-- `T.st(channel_tail_idx[..], cached_channel_tail_idx, ..)`. -/
def isTailStore : Statement → Bool
  | .invoke `T.st (.pos (.index `channel_tail_idx _) :: .pos (.ident `cached_channel_tail_idx) :: _) =>
    Bool.true
  | _ => Bool.false

/-- `T.ld(channel_tail_idx[..], cached_channel_tail_idx, ..)`. -/
def isTailLoad : Statement → Bool
  | .invoke `T.ld (.pos (.index `channel_tail_idx _) :: .pos (.ident `cached_channel_tail_idx) :: _) =>
    Bool.true
  | _ => Bool.false

/-- `send_warp_id_in_rank == 0 and T.shuffle_elect(32)`. -/
def isElectGuard : Value → Bool
  | .binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0))
      (.call `T.shuffle_elect [.pos (.integer 32)]) => Bool.true
  | _ => Bool.false

/-- The round ends with the tail store alone under the elected-lane guard. -/
def endsWithTailStore (body : List Statement) : Bool :=
  match body.getLast? with
  | some (.branch g [st] []) => isElectGuard g && isTailStore st
  | _ => Bool.false

def tailLeaves (p : Program) : List Statement :=
  (leavesL (primBody p)).filter fun st => (stmtRefs st).contains `channel_tail_idx

/-- **Fact 2, K25.** The only leaves of `dispatch_main` that refer to `channel_tail_idx` are the
sender's store of `cached_channel_tail_idx` (`DD:412`) and the receiver's load (`DD:453`). The store
ends every sender round, under the elected-lane guard (`DD:411`), and nothing in the round after
it writes `cached_channel_tail_idx`. -/
theorem k25_tail_sites :
    (tailLeaves VeriTile.Bench.References.DispatchPatched.programP1P2).map isTailStore =
      [Bool.true, Bool.false] ∧
    (tailLeaves VeriTile.Bench.References.DispatchPatched.programP1P2).map isTailLoad =
      [Bool.false, Bool.true] ∧
    endsWithTailStore k25Outer = Bool.true := by decide +kernel

/-- `T.shuffle_elect(96)`. -/
def isElect96Guard : Value → Bool
  | .call `T.shuffle_elect [.pos (.integer 96)] => Bool.true
  | _ => Bool.false

/-- **Fact 2, K26** (`DD:654`, `DD:695`). The two sites are the same as in K25, but the store
ends the round under `T.shuffle_elect(96)` alone (`DD:653`), not under the warp-0 guard. -/
theorem k26_tail_sites :
    (tailLeaves VeriTile.Bench.References.CachedDispatchPatched.programP1).map isTailStore =
      [Bool.true, Bool.false] ∧
    (tailLeaves VeriTile.Bench.References.CachedDispatchPatched.programP1).map isTailLoad =
      [Bool.false, Bool.true] ∧
    (match k26Outer.getLast? with
     | some (.branch g [st] []) => isElect96Guard g && isTailStore st
     | _ => Bool.false) = Bool.true := by decide +kernel

/-- The destination of `T.ld(src, value, ..)`, when it is a plain name. -/
def ldDest : Statement → Option Name
  | .invoke `T.ld (_ :: .pos (.ident n) :: _) => some n
  | _ => none

/-- No `T.ld` in the sender rounds writes `cached_channel_tail_idx`, so fact 1 does not rest on
the part of `Reading.frame` that misses `T.ld` destinations. -/
theorem sender_no_tail_load :
    (leavesL k25Outer).all (fun st => ldDest st != some `cached_channel_tail_idx) = Bool.true ∧
    (leavesL k26Outer).all (fun st => ldDest st != some `cached_channel_tail_idx) = Bool.true := by
  decide +kernel

/-- No `T.ld` in the token loops writes a scalar the round-1 progress analysis follows, so the
progress results of `TokenLoopCounting` keep their content once `Reading.frame` also counts `T.ld`
destinations as written. -/
theorem token_loops_no_counter_load :
    let names := [`token_idx, `token_end_idx, `num_max_send_tokens, `chunk_token_idx,
      `num_round_tokens]
    (leavesL k25Outer).all (fun st => (ldDest st).all (!names.contains ·)) = Bool.true ∧
    (leavesL k26Outer).all (fun st => (ldDest st).all (!names.contains ·)) = Bool.true ∧
    (leavesL k28Loop).all (fun st => (ldDest st).all (!names.contains ·)) = Bool.true := by
  decide +kernel

/-! ## 17. One writer per tail word -/

theorem warp_of_rank {P tx tx' : Nat} (hP : 32 ∣ P) (hr : tx / P = tx' / P)
    (hw : (tx % P) / 32 = 0) (hw' : (tx' % P) / 32 = 0) : tx / 32 = tx' / 32 := by
  obtain ⟨q, rfl⟩ := hP
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · simp at hw hw' ⊢; omega
  have h₁ : tx = 32 * q * (tx / (32 * q)) + tx % (32 * q) := (Nat.div_add_mod _ _).symm
  have h₂ : tx' = 32 * q * (tx' / (32 * q)) + tx' % (32 * q) := (Nat.div_add_mod _ _).symm
  have hm : tx % (32 * q) < 32 := by
    have := Nat.div_add_mod (tx % (32 * q)) 32; omega
  have hm' : tx' % (32 * q) < 32 := by
    have := Nat.div_add_mod (tx' % (32 * q)) 32; omega
  rw [h₁, h₂, hr]
  rw [show 32 * q * (tx' / (32 * q)) = 32 * (q * (tx' / (32 * q))) by ring]
  rw [Nat.mul_add_div (by norm_num), Nat.mul_add_div (by norm_num)]
  rw [Nat.div_eq_of_lt hm, Nat.div_eq_of_lt hm']

/-- **Fact 3, single writer.** Two sender threads `(bx, tx)` and `(bx', tx')` of one rank that
store the same tail word `channel_tail_idx[bx / 2, rank]` on PE `tx / P` (the guard
`bx % 2 == 0` of `DD:306` and `send_warp_id_in_rank == 0` of `DD:411`) are the same thread, given
that at most one lane of a warp is elected (`helect`, the DL-152 reading of
`T.shuffle_elect`). -/
theorem single_writer {P : Nat} (hP : 32 ∣ P) (elected : Nat → Prop)
    (helect : ∀ tx tx', tx / 32 = tx' / 32 → elected tx → elected tx' → tx = tx')
    {bx bx' tx tx' : Nat} (hb : bx % 2 = 0) (hb' : bx' % 2 = 0)
    (hw : (tx % P) / 32 = 0) (hw' : (tx' % P) / 32 = 0) (he : elected tx) (he' : elected tx')
    (hch : bx / 2 = bx' / 2) (hpe : tx / P = tx' / P) : bx = bx' ∧ tx = tx' :=
  ⟨by omega, helect _ _ (warp_of_rank hP hpe hw hw') he he'⟩

/-! ## 18. The cross-agent step: the tail is ahead of the head -/

/-- **`tail - head > 0` (option (a), candidate).** `L i` is the value of the `i`-th store to the
tail word in the single writer's store order, with `L 0 = 0` the initial value; it does not
decrease (`hmono`, from `round_values_mono` and fact 2). The receiver's poll in round `r` reads
store `pos r`, and these positions do not decrease (`hcoh`, read coherence of one word). The head
at the start of round `r + 1` is the tail read in round `r`, and `0` in round `0` (`hhead`). The
poll of round `r` exits only on a tail different from the head (`hexit`). Then in every round
the tail read is strictly ahead of the head. -/
theorem tail_ahead (L : Nat → Int) (hmono : Monotone L) (hL0 : L 0 = 0)
    (pos : Nat → Nat) (hcoh : Monotone pos) (head : Nat → Int)
    (hhead0 : head 0 = 0) (hhead : ∀ r, head (r + 1) = L (pos r))
    (hexit : ∀ r, L (pos r) ≠ head r) : ∀ r, 0 < L (pos r) - head r := by
  intro r
  have hle : head r ≤ L (pos r) := by
    cases r with
    | zero => rw [hhead0, ← hL0]; exact hmono (Nat.zero_le _)
    | succ r => rw [hhead]; exact hmono (hcoh (Nat.le_succ r))
  have := hexit r
  omega

/-- **Other receiver threads.** A thread that reads the tail through `shared_channel_tail_idx`
after the named barrier (`DD:457`, `DD:461`, `DD:462`) sees thread 0's read when `hpub` holds;
`hpub` is the named-barrier reading of #1557 and is not proved here. Its head is its previous
round's tail, as for thread 0. -/
theorem tail_ahead_published (L : Nat → Int) (hmono : Monotone L) (hL0 : L 0 = 0)
    (pos : Nat → Nat) (hcoh : Monotone pos) (head : Nat → Int)
    (hhead0 : head 0 = 0) (hhead : ∀ r, head (r + 1) = L (pos r))
    (hexit : ∀ r, L (pos r) ≠ head r) (seen : Nat → Int) (hpub : ∀ r, seen r = L (pos r))
    (myHead : Nat → Int) (hmy0 : myHead 0 = 0) (hmy : ∀ r, myHead (r + 1) = seen r) :
    ∀ r, 0 < seen r - myHead r := by
  have hsame : ∀ r, myHead r = head r := by
    intro r; cases r with
    | zero => rw [hmy0, hhead0]
    | succ r => rw [hmy, hhead, hpub]
  intro r
  rw [hpub, hsame]
  exact tail_ahead L hmono hL0 pos hcoh head hhead0 hhead hexit r

/-- **Fact 3 for K25 under DL-152.** With `T.shuffle_elect(32)` read as `WarpOps.elected 32 ℓ`
(DL-152), the K25 tail word `DD:412` has one writer. -/
theorem k25_single_writer (ℓ : Nat) {P : Nat} (hP : 32 ∣ P) {bx bx' tx tx' : Nat}
    (hb : bx % 2 = 0) (hb' : bx' % 2 = 0) (hw : (tx % P) / 32 = 0) (hw' : (tx' % P) / 32 = 0)
    (he : Scale.WarpOps.elected 32 ℓ tx = Bool.true) (he' : Scale.WarpOps.elected 32 ℓ tx' = Bool.true)
    (hch : bx / 2 = bx' / 2) (hpe : tx / P = tx' / P) : bx = bx' ∧ tx = tx' :=
  single_writer hP (fun t => Scale.WarpOps.elected 32 ℓ t = Bool.true)
    (fun t t' hw₀ h₁ h₂ => by
      simp only [Scale.WarpOps.elected, Bool.and_eq_true, beq_iff_eq] at h₁ h₂
      omega) hb hb' hw hw' he he' hch hpe

/-- **K26 has more than one tail writer at 2 and 4 ranks (candidate).** Under DL-152,
`T.shuffle_elect(96)` (`DD:653`) elects lane `ℓ` of every aligned group of 96 threads. With
`num_threads_per_rank = 768 / num_ranks` (`DD:538`), threads `ℓ` and `96 + ℓ` are both elected and
serve the same `responsible_rank` (so they store the same word) when `num_ranks` is 2
(`P = 384`) or 4 (`P = 192`), the sizes the pinned host configures (`deepep_utils.py:46–48`). So
fact 3 does not hold for K26 at those sizes: the stores of round `r` and `r + 1` come from
different threads, and their order in the word's coherence order rests on the named barrier
`DD:652` (#1557), not on one thread's program order. At 8 ranks (`P = 96`) the two threads serve
different ranks. -/
theorem k26_two_writers : ∀ ℓ < 32,
    Scale.WarpOps.elected 96 ℓ ℓ = Bool.true ∧ Scale.WarpOps.elected 96 ℓ (96 + ℓ) = Bool.true ∧
    ℓ / (768 / 2) = (96 + ℓ) / (768 / 2) ∧ ℓ / (768 / 4) = (96 + ℓ) / (768 / 4) ∧
    ℓ / (768 / 8) ≠ (96 + ℓ) / (768 / 8) := by decide

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
