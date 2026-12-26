import bench.tilelang.deepep_v1.TokenLoopReceiverRound
import VeriTile.Dist.HB
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # A26 on the K25/K26 poll loops, read round by round (#2882 item 9, owner list 84 item 8c)

Candidate, unsigned. A26 (`deepep_v1_poll_loop_bounded`, signed 2026-12-26, landed with #2882) reads each round of a
named poll loop as its body ("no round is merged with another and a failed round keeps its effects")
and restricts the runs to those in which every execution of the loop leaves within `N` rounds.

On main, the ext hand model builds the K25 and K26 tail polls `DD:453` / `DD:695` as one merged
`.wait .ge` (`rWaitTail`). Review item 9 of #2882 asks for the per-round reading, or a simulation to
the merged event, before A26 is used. This module takes the per-round reading: the text runs of
`TokenLoopReceiverRound` (`Run`, big-step over the quoted references `DispatchPatched.programP1P2` and
`CachedDispatchPatched.programP1`) already run each round's body. `WhileRounds` counts those rounds,
and A26's restriction is the hypothesis `hA26`: this execution is `n ≤ N` rounds (`∃ n, n ≤ N ∧
WhileRounds … s n p`). It bounds the execution, as A26 does, and not every decomposition of its
endpoints into rounds: that stronger form is false for every `N` once a failed round returns to its
start state (`whileRounds_pump`, `hA26_every_false`), which is the stale-tail poll A26 is for. The
only consequence taken from A26 is `n ≤ N`. Every theorem that takes `hA26` also takes the A26 opaque
`Assumption.deepep_v1_poll_loop_bounded` as the premise `hA26reg`, so the trust report counts it
(#2882 item 10, DL-174; checked by `#print_trust_assumptions` below). The opaque carries no content:
the bound itself is `hA26`.

A witness: `valReading` is a concrete reading on valuations on which `T.ld` steps, and
`k25_poll_witness` is a K25 poll run with one failed round and then the `break` that meets `hA26`
(`k25_poll_witness_A26`), while the old every-decomposition form is false on it.

The same run is a K26 poll (`pollBody k26Recv = pollBody k25Recv` by `rfl`): `k26_poll_witness`,
`k26_poll_witness_A26`, `k26_poll_witness_applies`.

Not covered: a simulation to `rWaitTail`; executions of the loop that do not finish (`Run` is
big-step). -/

namespace VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
open Lean VeriTile.TileLang

variable {σ : Type}

/-- The rounds of one execution of `while c: b`: `n` is the number of times the body ran. A round left by
`break` is the last; any other round keeps its effects and the loop tests again. -/
inductive WhileRounds (R : Reading σ) (c : Value) (b : List Statement) : σ → Nat → σ → Prop
  | done {s : σ} : R.test s c Bool.false → WhileRounds R c b s 0 s
  | brk {s s₁ : σ} : R.test s c Bool.true → Run R s b s₁ .brk → WhileRounds R c b s 1 s₁
  | round {s s₁ s' : σ} {e₁ : Exit} {n : Nat} : R.test s c Bool.true → Run R s b s₁ e₁ → e₁ ≠ .brk →
      WhileRounds R c b s₁ n s' → WhileRounds R c b s (n + 1) s'

/-- Every run of a lone `while` loop is left normally after some number of rounds. -/
theorem whileRounds_of_run {R : Reading σ} {c : Value} {b : List Statement} {s p : σ} {e : Exit}
    (h : Run R s [.whileLoop c b] p e) : e = .normal ∧ ∃ n, WhileRounds R c b s n p := by
  generalize hl : [Statement.whileLoop c b] = l at h
  induction h with
  | nil => cases hl
  | leaf hp => injection hl with h₁; subst h₁; simp [plain] at hp
  | branch => injection hl with h₁; cases h₁
  | branchJump => injection hl with h₁; cases h₁
  | cont => injection hl with h₁; cases h₁
  | brk => injection hl with h₁; cases h₁
  | whileDone ht hr =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    cases hr
    exact ⟨rfl, 0, .done ht⟩
  | whileRound ht hb hne _ _ ih =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    obtain ⟨he, n, hn⟩ := ih rfl
    exact ⟨he, n + 1, .round ht hb hne hn⟩
  | whileBreak ht hb hr =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    cases hr
    exact ⟨rfl, 1, .brk ht hb⟩

/-- The rounds are a run: the per-round reading is the big-step reading. -/
theorem run_of_whileRounds {R : Reading σ} {c : Value} {b : List Statement} {s p : σ} {n : Nat}
    (h : WhileRounds R c b s n p) : Run R s [.whileLoop c b] p .normal := by
  induction h with
  | done ht => exact .whileDone ht (.nil _)
  | brk ht hb => exact .whileBreak ht hb (.nil _)
  | round ht hb hne _ ih => exact .whileRound ht hb hne ih

/-- **A26 on the poll form `DD:452–458` / `DD:694–700` (candidate).** For every `N`, on a run of
`while recv_thread_id_in_rank == 0: [ld; if tail != head: pub; break]` whose execution is `n ≤ N`
rounds (A26's restriction, `hA26`): some round decomposition of this run has `n ≤ N` rounds; it ran at least one exactly when the
thread id is `0`; and `poll_run`'s conclusions hold. The only consequence taken from A26 is `n ≤ N`;
the round-count equivalence and `poll_run`'s conclusions hold without it. `hA26reg` is the A26 opaque,
which registers the reliance; `hA26` is the bound. -/
theorem poll_rounds_A26 {R : RecvReading σ} {ld pub : Statement} (hpl : plain ld = Bool.true)
    (hpp : plain pub = Bool.true)
    (hw : headN ∉ writes ld ∧ numN ∉ writes ld ∧ ridN ∉ writes ld ∧
      headN ∉ writes pub ∧ tailN ∉ writes pub ∧ numN ∉ writes pub ∧ ridN ∉ writes pub)
    (hwb : headN ∉ writesL [ld, .branch neC [pub, .breakLoop] []] ∧
      numN ∉ writesL [ld, .branch neC [pub, .breakLoop] []] ∧
      ridN ∉ writesL [ld, .branch neC [pub, .breakLoop] []])
    (N : Nat) {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC [ld, .branch neC [pub, .breakLoop] []]] p e)
    (hA26reg : VeriTile.Dist.Assumption.deepep_v1_poll_loop_bounded)
    (hA26 : ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC [ld, .branch neC [pub, .breakLoop] []] s n p) :
    ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC [ld, .branch neC [pub, .breakLoop] []] s n p ∧
      (R.val s ridN = 0 ↔ 1 ≤ n) ∧
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) := by
  obtain ⟨n, hN, hn⟩ := hA26
  have hpoll : ∀ t bb, R.test t pollC bb ↔ bb = decide (R.val t ridN = 0) := fun t bb =>
    R.test_eq _ _ _ _ _ _ (R.eval_ident _ _) (R.eval_int _ 0)
  have hrid : R.val s ridN = 0 ↔ 1 ≤ n := by
    cases hn with
    | done ht =>
      have h0 := (hpoll _ _).mp ht
      simp at h0
      exact ⟨fun h => absurd h h0, fun h => by omega⟩
    | brk ht _ =>
      have h0 := (hpoll _ _).mp ht
      simp at h0
      exact ⟨fun _ => by omega, fun _ => h0⟩
    | round ht _ _ _ =>
      have h0 := (hpoll _ _).mp ht
      simp at h0
      exact ⟨fun _ => by omega, fun _ => h0⟩
  have _ := hA26reg
  exact ⟨n, hN, hn, hrid, poll_run hpl hpp hw hwb h⟩

/-- **K25 `DD:452–458` under A26 (candidate).** -/
theorem k25_poll_rounds_A26 (R : RecvReading σ) (N : Nat) {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC (pollBody k25Recv)] p e)
    (hA26reg : VeriTile.Dist.Assumption.deepep_v1_poll_loop_bounded)
    (hA26 : ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC (pollBody k25Recv) s n p) :
    ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC (pollBody k25Recv) s n p ∧
      (R.val s ridN = 0 ↔ 1 ≤ n) ∧
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) :=
  have hc := k25_recv_checks
  poll_rounds_A26 hc.1 hc.2.1 hc.2.2.1 hc.2.2.2.1 N h hA26reg hA26

/-- **K26 `DD:694–700` under A26 (candidate).** -/
theorem k26_poll_rounds_A26 (R : RecvReading σ) (N : Nat) {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC (pollBody k26Recv)] p e)
    (hA26reg : VeriTile.Dist.Assumption.deepep_v1_poll_loop_bounded)
    (hA26 : ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC (pollBody k26Recv) s n p) :
    ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC (pollBody k26Recv) s n p ∧
      (R.val s ridN = 0 ↔ 1 ≤ n) ∧
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) :=
  have hc := k26_recv_checks
  poll_rounds_A26 hc.1 hc.2.1 hc.2.2.1 hc.2.2.2.1 N h hA26reg hA26

/-- The poll at the head of each receiver round is the A26 form (`k25Recv_split'`, `k26Recv_split'`
by `rfl`). -/
theorem recv_poll_heads :
    k25Recv.headD .breakLoop = .whileLoop pollC (pollBody k25Recv) ∧
    k26Recv.headD .breakLoop = .whileLoop pollC (pollBody k26Recv) := ⟨rfl, rfl⟩


/-! ## `hpub_1557_row12` reduced to the read after the named barrier

#1557 row 12 (`Cursor.namedSyncThreads_round_tileScale`, #2887 package, not on main) is a cursor
fact: the cut of a named `T.sync_threads` emits an arrival and a return wait and keeps the frame. It
names no state of the text reading `R` and no memory value, so as a hypothesis it does not give
`hpub_1557_row12`. What the receiver round needs is one value fact per thread and round, on the read
`cached_channel_tail_idx = shared_channel_tail_idx[..]` right after the barrier (`DD:462` / `DD:704`).
`k25_hpub_of_read` / `k26_hpub_of_read` show that this fact gives `hpub_1557_row12`; the rest of the
round does not write the tail. -/

/-- After `sync :: rd :: tl` with `tl` not writing the tail, the tail is what `rd` left. -/
theorem rest_tail_of_read {R : RecvReading σ} {sync rd : Statement} {tl : List Statement}
    (hps : plain sync = Bool.true) (hpr : plain rd = Bool.true) (htl : tailN ∉ writesL tl)
    {p s' : σ} {e : Exit} (h : Run R.toReading p (sync :: rd :: tl) s' e) :
    ∃ q q', R.leaf p sync q ∧ R.leaf q rd q' ∧ R.val s' tailN = R.val q' tailN := by
  obtain ⟨q₁, l₁, r₁⟩ := run_leaf_cons hps h
  obtain ⟨q₂, l₂, r₂⟩ := run_leaf_cons hpr r₁
  exact ⟨q₁, q₂, l₁, l₂, run_frame r₂ htl⟩

/-- **`hpub_1557_row12` for K25 from the read at `DD:462` (candidate).** Thread 0 (`u0`, poll exit
`p0`) and a receiver thread (`u`, poll exit `pj`) of one `responsible_rank` run `N` rounds. If in
round `r` the read after the named barrier `DD:461` returns thread 0's published tail
`R.val (p0 r) tailN` (`hrd0`, `hrdj`: the missing value fact), then `hpub_1557_row12` holds. -/
theorem k25_hpub_of_read (R : RecvReading σ) (N : Nat) (u0 p0 u pj : Nat → σ)
    (h0 : ∀ r < N, ∃ e, Run R.toReading (p0 r) (k25Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (pj r) (k25Recv.drop 1) (u (r + 1)) e)
    (hrd0 : ∀ r < N, ∀ q q', R.leaf (p0 r) ((k25Recv.drop 1).headD .breakLoop) q →
      R.leaf q ((k25Recv.drop 2).headD .breakLoop) q' → R.val q' tailN = R.val (p0 r) tailN)
    (hrdj : ∀ r < N, ∀ q q', R.leaf (pj r) ((k25Recv.drop 1).headD .breakLoop) q →
      R.leaf q ((k25Recv.drop 2).headD .breakLoop) q' → R.val q' tailN = R.val (p0 r) tailN) :
    ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN := by
  have hc := k25_recv_checks
  have hdr : k25Recv.drop 1 = (k25Recv.drop 1).headD .breakLoop ::
      (k25Recv.drop 2).headD .breakLoop :: k25Recv.drop 3 := by rfl
  have htl : tailN ∉ writesL (k25Recv.drop 3) := by decide +kernel
  intro r hr
  obtain ⟨e₀, r₀⟩ := h0 r hr
  obtain ⟨e₁, r₁⟩ := hj r hr
  rw [hdr] at r₀ r₁
  obtain ⟨q, q', l, l', ht⟩ := rest_tail_of_read hc.2.2.2.2.1 hc.2.2.2.2.2.1 htl r₀
  obtain ⟨w, w', m, m', hu⟩ := rest_tail_of_read hc.2.2.2.2.1 hc.2.2.2.2.2.1 htl r₁
  exact ⟨ht.trans (hrd0 r hr q q' l l'), hu.trans (hrdj r hr w w' m m')⟩

/-- **`hpub_1557_row12` for K26 from the read at `DD:704` (candidate)**, as `k25_hpub_of_read`, after the
named barrier `DD:703`. -/
theorem k26_hpub_of_read (R : RecvReading σ) (N : Nat) (u0 p0 u pj : Nat → σ)
    (h0 : ∀ r < N, ∃ e, Run R.toReading (p0 r) (k26Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (pj r) (k26Recv.drop 1) (u (r + 1)) e)
    (hrd0 : ∀ r < N, ∀ q q', R.leaf (p0 r) ((k26Recv.drop 1).headD .breakLoop) q →
      R.leaf q ((k26Recv.drop 2).headD .breakLoop) q' → R.val q' tailN = R.val (p0 r) tailN)
    (hrdj : ∀ r < N, ∀ q q', R.leaf (pj r) ((k26Recv.drop 1).headD .breakLoop) q →
      R.leaf q ((k26Recv.drop 2).headD .breakLoop) q' → R.val q' tailN = R.val (p0 r) tailN) :
    ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN := by
  have hc := k26_recv_checks
  have hdr : k26Recv.drop 1 = (k26Recv.drop 1).headD .breakLoop ::
      (k26Recv.drop 2).headD .breakLoop :: k26Recv.drop 3 := by rfl
  have htl : tailN ∉ writesL (k26Recv.drop 3) := by decide +kernel
  intro r hr
  obtain ⟨e₀, r₀⟩ := h0 r hr
  obtain ⟨e₁, r₁⟩ := hj r hr
  rw [hdr] at r₀ r₁
  obtain ⟨q, q', l, l', ht⟩ := rest_tail_of_read hc.2.2.2.2.1 hc.2.2.2.2.2.1 htl r₀
  obtain ⟨w, w', m, m', hu⟩ := rest_tail_of_read hc.2.2.2.2.1 hc.2.2.2.2.2.1 htl r₁
  exact ⟨ht.trans (hrd0 r hr q q' l l'), hu.trans (hrdj r hr w w' m m')⟩

/-! ## The A26 hypothesis bounds the execution (pre-review 8093958071, items 1 and 3)

`whileRounds_pump`: a failed round that returns to its start state can be repeated, so a bound on
every decomposition into rounds (`hA26_every_false`) is false for every `N` on such a poll. The
concrete reading `valReading` and the K25 poll run `k25_poll_witness` (one failed round, then the
`break`) meet `hA26` and fail the old form. -/

/-- A failed round that ends in its start state can be repeated any number of times. -/
theorem whileRounds_pump {R : Reading σ} {c : Value} {b : List Statement} {s p : σ} {e : Exit}
    {n : Nat} (ht : R.test s c Bool.true) (hb : Run R s b s e) (hne : e ≠ .brk)
    (h : WhileRounds R c b s n p) : ∀ k, WhileRounds R c b s (n + k) p := by
  intro k
  induction k with
  | zero => exact h
  | succ k ih => exact .round ht hb hne ih

/-- **The old form of the hypothesis is vacuous.** On a poll whose failed round returns to its start
state, no `N` bounds every decomposition into rounds. -/
theorem hA26_every_false {R : Reading σ} {c : Value} {b : List Statement} {s p : σ} {e : Exit}
    {n : Nat} (ht : R.test s c Bool.true) (hb : Run R s b s e) (hne : e ≠ .brk)
    (h : WhileRounds R c b s n p) (N : Nat) : ¬ ∀ m, WhileRounds R c b s m p → m ≤ N :=
  fun hall => by have := hall _ (whileRounds_pump ht hb hne h (N + 1)); omega

/-- The arithmetic laws of a leaf on valuations: `x = v`, `x += v` and `x -= v` on a scalar `x`. -/
def ArithOk (s : Name → Int) : Statement → (Name → Int) → Prop
  | .assign (.variable x) v, s' => ∀ i, ievalG s v = some i → s' x = i
  | .update (.variable x) .add v, s' => ∀ i, ievalG s v = some i → s' x = s x + i
  | .update (.variable x) .sub v, s' => ∀ i, ievalG s v = some i → s' x = s x - i
  | _, _ => True

/-- **A concrete reading on valuations (witness only).** A leaf changes only the names it may write
and keeps the scalar laws; a `T.ld` leaf may set its result operand to any value. -/
def valReading : RecvReading (Name → Int) where
  val s x := s x
  eval s := ievalG s
  leaf s st s' := (∀ x, x ∉ writes st → s' x = s x) ∧ ArithOk s st s'
  test s c b := itestG s (fun _ => none) c = some b
  eval_ident _ _ := by simp [ievalG]
  eval_int _ _ := by simp [ievalG]
  eval_sub _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  eval_min _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  test_lt _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]
  test_and s p q b := by
    simp only [itestG]
    cases hp : itestG s (fun _ => none) p <;>
      cases hq : itestG s (fun _ => none) q <;> simp [eq_comm]
  test_det _ _ _ _ h h' := by rw [h] at h'; exact Option.some.inj h'
  frame _ _ _ x hl hx := hl.1 x hx
  assign _ _ _ _ i hl hv := hl.2 i hv
  add _ _ _ _ i hl hv := hl.2 i hv
  sub _ _ _ _ i hl hv := hl.2 i hv
  test_eq _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]
  test_ne _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]
  test_gt _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]

/-- The witness start: every scalar is `0` (thread id `0`, head = tail = `0`). -/
def wit0 : Name → Int := fun _ => 0

/-- After the second poll load: the tail is `1`. -/
def wit1 : Name → Int := fun x => if x = tailN then 1 else 0

theorem k25_pollLd_writes_tail : tailN ∈ writes (pollLd k25Recv) := by decide +kernel

/-- The failed round: the load reads the stale tail `0`, the tail equals the head, no `break`. -/
theorem k25_poll_failed_round :
    Run valReading.toReading wit0 (pollBody k25Recv) wit0 .normal :=
  .leaf k25_recv_checks.1 ⟨fun _ _ => rfl, trivial⟩ (.branch Bool.false rfl (.nil _) (.nil _))

/-- **A K25 poll run with one failed round and then the `break` (candidate witness).** -/
theorem k25_poll_witness :
    WhileRounds valReading.toReading pollC (pollBody k25Recv) wit0 2 wit1 := by
  have hld : valReading.leaf wit0 (pollLd k25Recv) wit1 := by
    refine ⟨fun x hx => ?_, trivial⟩
    have : x ≠ tailN := fun h => hx (h ▸ k25_pollLd_writes_tail)
    simp [wit1, wit0, this]
  have hb : Run valReading.toReading wit0 (pollBody k25Recv) wit1 .brk :=
    .leaf k25_recv_checks.1 hld
      (.branchJump Bool.true rfl (.leaf k25_recv_checks.2.1 ⟨fun _ _ => rfl, trivial⟩ .brk)
        (by intro h; cases h))
  exact .round rfl k25_poll_failed_round (by intro h; cases h) (.brk rfl hb)

/-- **The witness meets `hA26` (candidate)**, while the old every-decomposition form fails on it for
every `N`. -/
theorem k25_poll_witness_A26 :
    (∃ n, n ≤ 2 ∧ WhileRounds valReading.toReading pollC (pollBody k25Recv) wit0 n wit1) ∧
    (∀ N, ¬ ∀ m, WhileRounds valReading.toReading pollC (pollBody k25Recv) wit0 m wit1 → m ≤ N) :=
  ⟨⟨2, Nat.le_refl _, k25_poll_witness⟩,
    fun N => hA26_every_false rfl k25_poll_failed_round (by intro h; cases h) k25_poll_witness N⟩

/-- **`k25_poll_rounds_A26` applies to the witness (candidate)**, under the A26 opaque. -/
theorem k25_poll_witness_applies (hA26reg : VeriTile.Dist.Assumption.deepep_v1_poll_loop_bounded) :
    ∃ n, n ≤ 2 ∧ WhileRounds valReading.toReading pollC (pollBody k25Recv) wit0 n wit1 ∧
      (valReading.val wit0 ridN = 0 ↔ 1 ≤ n) ∧
      Exit.normal = .normal ∧ valReading.val wit1 headN = valReading.val wit0 headN ∧
      valReading.val wit1 numN = valReading.val wit0 numN ∧
      valReading.val wit1 ridN = valReading.val wit0 ridN ∧
      (valReading.val wit0 ridN = 0 → valReading.val wit1 tailN ≠ valReading.val wit1 headN) :=
  k25_poll_rounds_A26 valReading 2 (run_of_whileRounds k25_poll_witness) hA26reg
    ⟨2, Nat.le_refl _, k25_poll_witness⟩

theorem k26_pollBody_eq : pollBody k26Recv = pollBody k25Recv := rfl

/-- **A K26 poll run with one failed round and then the `break` (candidate witness)**: the K25 run. -/
theorem k26_poll_witness :
    WhileRounds valReading.toReading pollC (pollBody k26Recv) wit0 2 wit1 := by
  rw [k26_pollBody_eq]; exact k25_poll_witness

/-- **The K26 witness meets `hA26` (candidate)**, while the old form fails on it for every `N`. -/
theorem k26_poll_witness_A26 :
    (∃ n, n ≤ 2 ∧ WhileRounds valReading.toReading pollC (pollBody k26Recv) wit0 n wit1) ∧
    (∀ N, ¬ ∀ m, WhileRounds valReading.toReading pollC (pollBody k26Recv) wit0 m wit1 → m ≤ N) := by
  rw [k26_pollBody_eq]; exact k25_poll_witness_A26

/-- **`k26_poll_rounds_A26` applies to the witness (candidate)**, under the A26 opaque. -/
theorem k26_poll_witness_applies (hA26reg : VeriTile.Dist.Assumption.deepep_v1_poll_loop_bounded) :
    ∃ n, n ≤ 2 ∧ WhileRounds valReading.toReading pollC (pollBody k26Recv) wit0 n wit1 ∧
      (valReading.val wit0 ridN = 0 ↔ 1 ≤ n) ∧
      Exit.normal = .normal ∧ valReading.val wit1 headN = valReading.val wit0 headN ∧
      valReading.val wit1 numN = valReading.val wit0 numN ∧
      valReading.val wit1 ridN = valReading.val wit0 ridN ∧
      (valReading.val wit0 ridN = 0 → valReading.val wit1 tailN ≠ valReading.val wit1 headN) :=
  k26_poll_rounds_A26 valReading 2 (run_of_whileRounds k26_poll_witness) hA26reg
    ⟨2, Nat.le_refl _, k26_poll_witness⟩

/--
info: Trust assumptions used by k25_poll_rounds_A26:
  deepep_v1_poll_loop_bounded (semantic source)
-/
#guard_msgs in
#print_trust_assumptions k25_poll_rounds_A26

/-! ## The value fact `hrd0` / `hrdj` on the event model (candidate)

`k25_hpub_of_read` / `k26_hpub_of_read` take the value fact as hypotheses. This section derives it on
the history `h` of the event model (`VeriTile.Dist.HB`), in three parts:

- (ii) **A5 (b) ordering** (`a5b_publish_hb_read`): thread 0's publish (`DD:457` / `DD:699`), before
  its arrival at the named barrier `DD:461` / `DD:703`, happens before a reader's read (`DD:462` /
  `DD:704`) after its return from the same phase. The only edge between threads is A5 (b)'s as the
  event model states it: the `RoundEdge` disjunct of `DirectHB`, from an arrival at a phase to a
  return from it. The rest is program order. No premise outside A5 (b) is used.
- (iii) **No newer store** (`a5b_read_hb_next_publish`): the reader's read happens before thread 0's
  next publish, through the second barrier `DD:509` / `DD:738` (again A5 (b)'s `RoundEdge`).
- (i) **The leaf link** (`LeafLink`, a new definition): a thread's text leaves at the barrier and at
  the read are its arrival, its return and its load in `h`, and the read's result is the value of the
  tail cell before the load.

Named premises that are not A5 (b) and are not discharged here: `CellTrace` (the value of the cell
along `h`; a fact of `Exec.step` under sound segment footprints, not proved here), the single-writer
footprint `hOnly` (only thread 0's publishes write the cell, in increasing order `hmono`), the publish
link (`vT (pub r + 1)` is thread 0's tail at its poll exit), the `LeafLink`s, and the two `RoundEdge`s
of each round (their roster and counting conditions are what #1557 row 12 and A4 give on a run; no
generated launch is connected here, DL-121).

Open items (pre-review 8095886356, not blocking):
- O1: the memory content uses `HB` only through history order (`hb_lt`): `read_value_of_hb` needs
  only `pub r < ld < pub (r + 1)`. That a load returns the history-latest write is in `CellTrace` and
  `LeafLink`, which the interleaved history of the event model is meant to justify.
- O2: `LeafLink` cannot hold on `valReading`, whose read leaf may set any value: `RecvReading` has no
  memory part, so the value clause needs a reading whose read leaf is pinned to the cell, the `Exec`
  link (DL-121).
- O3: in the last round `r = N - 1`, `hP` and `hB₂` ask for `ProgAt h a₀ (pub N)` after thread 0's
  `DD:509` / `DD:738` return. There is no publish after the last round, so `pub N` must be a later
  program occurrence of thread 0 (`hOnly` lets it not write `T`); without one the last round is out
  of reach. -/

section ValueFact
open VeriTile.Dist (HB DirectHB RoundEdge History Occurrence AccessKind)

variable {P : Type}

/-- Occurrence `i` of history `h` is on the program path of agent `a`. -/
def ProgAt (h : History) (a : VeriTile.Dist.Agent) (i : Nat) : Prop :=
  ∃ x, h[i]? = some x ∧ x.program? = some a

/-- `HB` runs forward in the history. -/
theorem hb_lt {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr} {i j : Nat}
    (hb : HB l h T i j) : i < j := by
  unfold HB at hb
  induction hb with
  | single d => obtain ⟨_, _, _, _, lt, _⟩ := d; exact lt
  | tail _ d ih => obtain ⟨_, _, _, _, lt, _⟩ := d; exact ih.trans lt

/-- Program order is a `DirectHB` edge. -/
theorem po_hb {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr}
    {a : VeriTile.Dist.Agent} {i j : Nat} (hi : ProgAt h a i) (hj : ProgAt h a j) (lt : i < j) :
    HB l h T i j := by
  obtain ⟨x, hx, ax⟩ := hi
  obtain ⟨y, hy, ay⟩ := hj
  exact .single ⟨x, y, hx, hy, lt, Or.inl ⟨a, ax, ay⟩⟩

/-- A5 (b)'s edge in the event model: an arrival at a barrier phase happens before a return from
that phase (`RoundEdge`, the second disjunct of `DirectHB`). -/
theorem roundEdge_hb {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr}
    {i j : Nat} (e : RoundEdge l h T i j) : HB l h T i j := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, lt, hi, hj, _⟩ := id e
  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, _⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨x, y, hx, hy, lt, Or.inr (Or.inl e)⟩

/-- **(ii) A5 (b) on the first barrier (candidate).** Thread `a₀` publishes at `pub` and then arrives
at the barrier phase at `arr`; the reader `b` returns from that phase at `ret` and then reads at `ld`.
With A5 (b)'s edge from `arr` to `ret`, the publish happens before the read. -/
theorem a5b_publish_hb_read {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr}
    {a₀ b : VeriTile.Dist.Agent} {pub arr ret ld : Nat}
    (hp : ProgAt h a₀ pub) (ha : ProgAt h a₀ arr) (hpa : pub < arr)
    (hA5 : RoundEdge l h T arr ret)
    (hr : ProgAt h b ret) (hl : ProgAt h b ld) (hrl : ret < ld) : HB l h T pub ld :=
  Relation.TransGen.trans (Relation.TransGen.trans (po_hb hp ha hpa) (roundEdge_hb hA5))
    (po_hb hr hl hrl)

/-- **(iii) No newer store: the second barrier (candidate).** The reader `b` reads at `ld` and then
arrives at the second barrier (`DD:509` / `DD:738`) at `arr₂`; thread `a₀` returns from that phase at
`ret₂` and only then publishes again at `pub'`. With A5 (b)'s edge from `arr₂` to `ret₂`, the read
happens before the next publish. -/
theorem a5b_read_hb_next_publish {l : VeriTile.Dist.Launch P} {h : History}
    {T : VeriTile.Dist.Addr} {a₀ b : VeriTile.Dist.Agent} {ld arr₂ ret₂ pub' : Nat}
    (hl : ProgAt h b ld) (ha : ProgAt h b arr₂) (hla : ld < arr₂)
    (hA5 : RoundEdge l h T arr₂ ret₂)
    (hr : ProgAt h a₀ ret₂) (hp : ProgAt h a₀ pub') (hrp : ret₂ < pub') : HB l h T ld pub' :=
  a5b_publish_hb_read hl ha hla hA5 hr hp hrp

/-- Occurrence `x` writes cell `T`. -/
def WritesCell (T : VeriTile.Dist.Addr) (x : Occurrence) : Prop :=
  ∃ kd m, x.access T kd m ∧ kd.writes = Bool.true

/-- **Cell `T` along `h` (named premise, not discharged here).** `vT k` is the integer value of `T`
before position `k`; a position whose occurrence, if any, does not write `T` keeps it. -/
def CellTrace (h : History) (T : VeriTile.Dist.Addr) (vT : Nat → Int) : Prop :=
  ∀ k, (∀ x, h[k]? = some x → ¬ WritesCell T x) → vT (k + 1) = vT k

/-- Positions that do not write `T` keep its value. -/
theorem cellTrace_const {h : History} {T : VeriTile.Dist.Addr} {vT : Nat → Int}
    (ht : CellTrace h T vT) {i j : Nat} (hij : i ≤ j)
    (hnw : ∀ k, i ≤ k → k < j → ∀ x, h[k]? = some x → ¬ WritesCell T x) : vT j = vT i := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hij
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [← Nat.add_assoc, ht (i + d) (hnw _ (Nat.le_add_right _ _) (by omega)),
      ih (Nat.le_add_right _ _) (fun k hk hkd => hnw k hk (by omega))]

/-- **The read returns the publish (candidate).** With one writer of `T` (thread 0's publishes
`pub r'`, in increasing order), the round-`r` publish happening before the read and the read before
the round-`r + 1` publish, the cell before the read holds what the round-`r` publish left. -/
theorem read_value_of_hb {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr}
    {vT : Nat → Int} (ht : CellTrace h T vT) (pub : Nat → Nat)
    (hOnly : ∀ k x, h[k]? = some x → WritesCell T x → ∃ r', k = pub r')
    (hmono : ∀ r r', r < r' → pub r < pub r') {r ld : Nat}
    (h₁ : HB l h T (pub r) ld) (h₂ : HB l h T ld (pub (r + 1))) : vT ld = vT (pub r + 1) := by
  have a := hb_lt h₁
  have b := hb_lt h₂
  refine cellTrace_const ht a fun k hk hkl x hx hw => ?_
  obtain ⟨r', rfl⟩ := hOnly k x hx hw
  rcases Nat.lt_trichotomy r' r with hr | rfl | hr
  · have := hmono _ _ hr; omega
  · omega
  · rcases Nat.lt_or_ge r' (r + 2) with hr' | hr'
    · have : r' = r + 1 := by omega
      subst this; omega
    · have := hmono (r + 1) r' (by omega); omega

/-- **(i) The leaf link (new definition, candidate).** Thread `a`'s text leaves from state `p`, the
barrier `sync` and the read `rd`, are tied to the history `h`: the barrier is `a`'s arrival at `arr`
(an adding `bump` of a counter `c`) and its return at `ret` (a `ge` wait on `c`); the read is `a`'s
load of cell `T` at `ld`, after the return; and for every pair of leaves `p →sync q →rd q'` the
result `cached_channel_tail_idx` in `q'` is the value `vT ld` of `T` before the load. -/
def LeafLink (R : RecvReading σ) (h : History) (T : VeriTile.Dist.Addr) (vT : Nat → Int)
    (a : VeriTile.Dist.Agent) (sync rd : Statement) (p : σ) (arr ret ld : Nat) : Prop :=
  ProgAt h a arr ∧ ProgAt h a ret ∧ ProgAt h a ld ∧ arr < ret ∧ ret < ld ∧
  (∃ c m n m', (h[arr]? >>= Occurrence.event?) = some (a, .bump ⟨c, .add, 1, m⟩) ∧
    (h[ret]? >>= Occurrence.event?) = some (a, .wait c .ge n m')) ∧
  (∃ x m, h[ld]? = some x ∧ x.access T .load m) ∧
  ∀ q q', R.leaf p sync q → R.leaf q rd q' → R.val q' tailN = vT ld

/-- **The value fact from the link (candidate).** If reader `b`'s leaves are linked, the round-`r`
publish (which left `v`) happens before its load, and the load before the round-`r + 1` publish, then
the read returns `v`. -/
theorem hrd_of_link {l : VeriTile.Dist.Launch P} {R : RecvReading σ} {h : History}
    {T : VeriTile.Dist.Addr} {vT : Nat → Int} (ht : CellTrace h T vT) (pub : Nat → Nat)
    (hOnly : ∀ k x, h[k]? = some x → WritesCell T x → ∃ r', k = pub r')
    (hmono : ∀ r r', r < r' → pub r < pub r') {b : VeriTile.Dist.Agent} {sync rd : Statement}
    {p : σ} {arr ret ld r : Nat} {v : Int} (hL : LeafLink R h T vT b sync rd p arr ret ld)
    (hval : vT (pub r + 1) = v)
    (h₁ : HB l h T (pub r) ld) (h₂ : HB l h T ld (pub (r + 1))) :
    ∀ q q', R.leaf p sync q → R.leaf q rd q' → R.val q' tailN = v := fun q q' m₁ m₂ =>
  (hL.2.2.2.2.2.2.2 q q' m₁ m₂).trans ((read_value_of_hb ht pub hOnly hmono h₁ h₂).trans hval)

/-- **`hpub_1557_row12` for K25 on the event model (candidate).** Thread `a₀` and a receiver thread
`b` of one `responsible_rank`, `N` rounds, on history `h`. Thread 0's round `r`: publish at `pub r`
leaving its tail (`hP`), first barrier and read linked (`hL₀`), read before the next publish (program
order). Receiver: first barrier and read `DD:462` linked (`hL`), A5 (b) from thread 0's arrival at
`DD:461` to the receiver's return (`hA5₁`), the receiver's arrival at `DD:509` after its read and thread
0's return before its next publish (`hB₂`), and A5 (b) between them (`hA5₂`). Then `hrd0` and
`hrdj` hold, and with them `k25_hpub_of_read`'s conclusion. -/
theorem k25_hpub_of_link (R : RecvReading σ) (N : Nat) (u0 p0 u pj : Nat → σ)
    (h0 : ∀ r < N, ∃ e, Run R.toReading (p0 r) (k25Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (pj r) (k25Recv.drop 1) (u (r + 1)) e)
    {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr} {vT : Nat → Int}
    {a₀ b : VeriTile.Dist.Agent} (ht : CellTrace h T vT) (pub : Nat → Nat)
    (hOnly : ∀ k x, h[k]? = some x → WritesCell T x → ∃ r', k = pub r')
    (hmono : ∀ r r', r < r' → pub r < pub r')
    (arr₀ ret₀ ld₀ arr ret ld arr₂ ret₂ : Nat → Nat)
    (hP : ∀ r < N, ProgAt h a₀ (pub r) ∧ ProgAt h a₀ (pub (r + 1)) ∧ pub r < arr₀ r ∧
      ld₀ r < pub (r + 1) ∧ vT (pub r + 1) = R.val (p0 r) tailN)
    (hL₀ : ∀ r < N, LeafLink R h T vT a₀ ((k25Recv.drop 1).headD .breakLoop)
      ((k25Recv.drop 2).headD .breakLoop) (p0 r) (arr₀ r) (ret₀ r) (ld₀ r))
    (hL : ∀ r < N, LeafLink R h T vT b ((k25Recv.drop 1).headD .breakLoop)
      ((k25Recv.drop 2).headD .breakLoop) (pj r) (arr r) (ret r) (ld r))
    (hA5₁ : ∀ r < N, RoundEdge l h T (arr₀ r) (ret r))
    (hB₂ : ∀ r < N, ProgAt h b (arr₂ r) ∧ ld r < arr₂ r ∧ ProgAt h a₀ (ret₂ r) ∧
      ret₂ r < pub (r + 1))
    (hA5₂ : ∀ r < N, RoundEdge l h T (arr₂ r) (ret₂ r)) :
    ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN := by
  refine k25_hpub_of_read R N u0 p0 u pj h0 hj (fun r hr => ?_) (fun r hr => ?_)
  · obtain ⟨hp, hp', hpa, hlp, hv⟩ := hP r hr
    obtain ⟨_, _, L₃, L₄, L₅, _⟩ := hL₀ r hr
    exact hrd_of_link (l := l) ht pub hOnly hmono (hL₀ r hr) hv (po_hb hp L₃ (by omega))
      (po_hb L₃ hp' hlp)
  · obtain ⟨hp, hp', hpa, _, hv⟩ := hP r hr
    obtain ⟨ha₂, hla, hr₂, hrp⟩ := hB₂ r hr
    have L₀ := hL₀ r hr
    have L := hL r hr
    exact hrd_of_link (l := l) ht pub hOnly hmono L hv
      (a5b_publish_hb_read hp L₀.1 hpa (hA5₁ r hr) L.2.1 L.2.2.1 L.2.2.2.2.1)
      (a5b_read_hb_next_publish L.2.2.1 ha₂ hla (hA5₂ r hr) hr₂ hp' hrp)

/-- **`hpub_1557_row12` for K26 on the event model (candidate).** Thread `a₀` and a receiver thread
`b` of one `responsible_rank`, `N` rounds, on history `h`. Thread 0's round `r`: publish at `pub r`
leaving its tail (`hP`), first barrier and read linked (`hL₀`), read before the next publish (program
order). Receiver: first barrier and read `DD:704` linked (`hL`), A5 (b) from thread 0's arrival at
`DD:703` to the receiver's return (`hA5₁`), the receiver's arrival at `DD:738` after its read and thread
0's return before its next publish (`hB₂`), and A5 (b) between them (`hA5₂`). Then `hrd0` and
`hrdj` hold, and with them `k26_hpub_of_read`'s conclusion. -/
theorem k26_hpub_of_link (R : RecvReading σ) (N : Nat) (u0 p0 u pj : Nat → σ)
    (h0 : ∀ r < N, ∃ e, Run R.toReading (p0 r) (k26Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (pj r) (k26Recv.drop 1) (u (r + 1)) e)
    {l : VeriTile.Dist.Launch P} {h : History} {T : VeriTile.Dist.Addr} {vT : Nat → Int}
    {a₀ b : VeriTile.Dist.Agent} (ht : CellTrace h T vT) (pub : Nat → Nat)
    (hOnly : ∀ k x, h[k]? = some x → WritesCell T x → ∃ r', k = pub r')
    (hmono : ∀ r r', r < r' → pub r < pub r')
    (arr₀ ret₀ ld₀ arr ret ld arr₂ ret₂ : Nat → Nat)
    (hP : ∀ r < N, ProgAt h a₀ (pub r) ∧ ProgAt h a₀ (pub (r + 1)) ∧ pub r < arr₀ r ∧
      ld₀ r < pub (r + 1) ∧ vT (pub r + 1) = R.val (p0 r) tailN)
    (hL₀ : ∀ r < N, LeafLink R h T vT a₀ ((k26Recv.drop 1).headD .breakLoop)
      ((k26Recv.drop 2).headD .breakLoop) (p0 r) (arr₀ r) (ret₀ r) (ld₀ r))
    (hL : ∀ r < N, LeafLink R h T vT b ((k26Recv.drop 1).headD .breakLoop)
      ((k26Recv.drop 2).headD .breakLoop) (pj r) (arr r) (ret r) (ld r))
    (hA5₁ : ∀ r < N, RoundEdge l h T (arr₀ r) (ret r))
    (hB₂ : ∀ r < N, ProgAt h b (arr₂ r) ∧ ld r < arr₂ r ∧ ProgAt h a₀ (ret₂ r) ∧
      ret₂ r < pub (r + 1))
    (hA5₂ : ∀ r < N, RoundEdge l h T (arr₂ r) (ret₂ r)) :
    ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN := by
  refine k26_hpub_of_read R N u0 p0 u pj h0 hj (fun r hr => ?_) (fun r hr => ?_)
  · obtain ⟨hp, hp', hpa, hlp, hv⟩ := hP r hr
    obtain ⟨_, _, L₃, L₄, L₅, _⟩ := hL₀ r hr
    exact hrd_of_link (l := l) ht pub hOnly hmono (hL₀ r hr) hv (po_hb hp L₃ (by omega))
      (po_hb L₃ hp' hlp)
  · obtain ⟨hp, hp', hpa, _, hv⟩ := hP r hr
    obtain ⟨ha₂, hla, hr₂, hrp⟩ := hB₂ r hr
    have L₀ := hL₀ r hr
    have L := hL r hr
    exact hrd_of_link (l := l) ht pub hOnly hmono L hv
      (a5b_publish_hb_read hp L₀.1 hpa (hA5₁ r hr) L.2.1 L.2.2.1 L.2.2.2.2.1)
      (a5b_read_hb_next_publish L.2.2.1 ha₂ hla (hA5₂ r hr) hr₂ hp' hrp)

end ValueFact

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
