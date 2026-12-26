import bench.tilelang.deepep_v1.TokenLoopReceiverRound

/-! # A26 on the K25/K26 poll loops, read round by round (#2882 item 9, owner list 84 item 8c)

Candidate, unsigned. A26 (`deepep_v1_poll_loop_bounded`, drafted under #2882) reads each round of a
named poll loop as its body ("no round is merged with another and a failed round keeps its effects")
and restricts the runs to those whose every execution of the loop leaves within `N` rounds.

On main, the ext hand model builds the K25 and K26 tail polls `DD:453` / `DD:695` as one merged
`.wait .ge` (`rWaitTail`). Review item 9 of #2882 asks for the per-round reading, or a simulation to
the merged event, before A26 is used. This module takes the per-round reading: the text runs of
`TokenLoopReceiverRound` (`Run`, big-step over the quoted references `DispatchPatched.programP1P2` and
`CachedDispatchPatched.programP1`) already run each round's body. `WhileRounds` counts those rounds,
and A26's restriction is the hypothesis `hA26` that every count of the execution is at most `N`.

Not covered: a simulation to `rWaitTail`; a witness run (review item 8), which needs a concrete reading
on which `T.ld` steps (the executor reading refuses it, round 5); the Lean `opaque` of A26, which lands
with #2882 (review item 10). -/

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
`while recv_thread_id_in_rank == 0: [ld; if tail != head: pub; break]` whose every round count is at
most `N` (A26's restriction): the loop ran `n ≤ N` rounds; it ran at least one exactly when the thread
id is `0`; and `poll_run`'s conclusions hold. -/
theorem poll_rounds_A26 {R : RecvReading σ} {ld pub : Statement} (hpl : plain ld = Bool.true)
    (hpp : plain pub = Bool.true)
    (hw : headN ∉ writes ld ∧ numN ∉ writes ld ∧ ridN ∉ writes ld ∧
      headN ∉ writes pub ∧ tailN ∉ writes pub ∧ numN ∉ writes pub ∧ ridN ∉ writes pub)
    (hwb : headN ∉ writesL [ld, .branch neC [pub, .breakLoop] []] ∧
      numN ∉ writesL [ld, .branch neC [pub, .breakLoop] []] ∧
      ridN ∉ writesL [ld, .branch neC [pub, .breakLoop] []])
    (N : Nat) {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC [ld, .branch neC [pub, .breakLoop] []]] p e)
    (hA26 : ∀ n, WhileRounds R.toReading pollC [ld, .branch neC [pub, .breakLoop] []] s n p → n ≤ N) :
    ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC [ld, .branch neC [pub, .breakLoop] []] s n p ∧
      (R.val s ridN = 0 ↔ 1 ≤ n) ∧
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) := by
  obtain ⟨-, n, hn⟩ := whileRounds_of_run h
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
  exact ⟨n, hA26 n hn, hn, hrid, poll_run hpl hpp hw hwb h⟩

/-- **K25 `DD:452–458` under A26 (candidate).** -/
theorem k25_poll_rounds_A26 (R : RecvReading σ) (N : Nat) {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC (pollBody k25Recv)] p e)
    (hA26 : ∀ n, WhileRounds R.toReading pollC (pollBody k25Recv) s n p → n ≤ N) :
    ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC (pollBody k25Recv) s n p ∧
      (R.val s ridN = 0 ↔ 1 ≤ n) ∧
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) :=
  have hc := k25_recv_checks
  poll_rounds_A26 hc.1 hc.2.1 hc.2.2.1 hc.2.2.2.1 N h hA26

/-- **K26 `DD:694–700` under A26 (candidate).** -/
theorem k26_poll_rounds_A26 (R : RecvReading σ) (N : Nat) {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC (pollBody k26Recv)] p e)
    (hA26 : ∀ n, WhileRounds R.toReading pollC (pollBody k26Recv) s n p → n ≤ N) :
    ∃ n, n ≤ N ∧ WhileRounds R.toReading pollC (pollBody k26Recv) s n p ∧
      (R.val s ridN = 0 ↔ 1 ≤ n) ∧
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) :=
  have hc := k26_recv_checks
  poll_rounds_A26 hc.1 hc.2.1 hc.2.2.1 hc.2.2.2.1 N h hA26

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

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
