import VeriTile.Dist.Judgment
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout
import bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-! Complete S4 distributed correctness proof for consecutive two-call reuse of ONE
`AllToAllSingle2DContext` in repaired MoE D1 (`all_to_all_single_2d_fixed.py`, `#182`).

Models each rank `r : Fin tp.W` as a single stream-ordered agent `rankAgent r = .cta ⟨r, [0]⟩`
executing TWO consecutive `all_to_all_single_2d` calls on shared symmetric `send_buf` and
`recv_buf` with possibly DIFFERENT split matrices `count1` and `count2` (both `FitsCapacity`),
at `reach = .global`:
- Call 1: `W` puts (`send_buf → recv_buf`) → mid-barrier (round 1) → `copyAllSeg p1 r "output1"`
  → **trailing barrier (round 2)** (`nvshmem_barrier_all_on_stream()`);
- Call 2: `stageSendSeg p2 r "input2"` (modeling `D1:177` `send_buf[:M_in].copy_(input)`,
  overwriting `send_buf`) → `W` puts (`send_buf → recv_buf`, overwriting `recv_buf`) →
  mid-barrier (round 3) → `copyAllSeg p2 r "output2"` → trailing barrier (round 4) → done.

This is a composition at the model level, not a source result. The inter-call order (rank
`d`'s call-1 `recv_buf` reads before a peer's call-2 put) is assumed, through `rankAgent`
program order and the `.global` rendezvous edge of the trailing barrier. The signed §5.9 row
declines this order (its non-claims: reuse of a buffer after the barrier "needs its own named
assumption") and admits only `.ownRank`; a D1 read-before-peer-write assumption of the A18 kind
would be needed and does not exist. `send_buf` reuse is ordered by the mid barrier (round 1),
not by the trailing barrier.

M6 stand-in: the correctness theorems represent the host `nvshmem_barrier_all_on_stream()` by the M6 device-barrier lowering on `rankAgent r` (`num_sm = 1`); the signed text (owner decision of 2026-12-06, item (d), under E-NV13 in `PrimitiveSources.md`) assigns D1's fixed host to §5.9; the §5.9 facts in `HostBarrier.lean` are separate and are not used by the correctness theorems (follow-up #1331).

Scope honesty on `reach`:
- Single-call D1 (`SingleCall.drf`) holds at BOTH `.ownRank` and `.global` because every RAW
  conflict on `recv_buf[d]` is observed by the destination rank `d` itself.
- Two-call reuse has a cross-rank WAR conflict on `recv_buf[d]`: Call-1 `copy1(d)` reads
  `recv_buf[d]`, then `d` arrives at the trailing barrier (round 2), then a remote sender
  `s ≠ d` passes round 2 and initiates a Call-2 put overwriting `recv_buf[d]`. Under
  `Mode.Pairs`, the round-2 `RoundEdge` observer `b = rankAgent s` (`s ≠ d`) on cell
  `p ∈ .global d` requires `reach = .global`. (Call-1 `send_buf` reuse by `stageSend(s)` is
  ordered even at `.ownRank` via round-1 `BarrierCompletionEdge` on `s` itself.)
- Uses zero `CountingEdge`s (only M6 `BarrierCompletionEdge`, `RoundEdge`, transfer
  initiation-to-delivery, and program order). `#print_trust_assumptions` prints `none` on these
  abstract-model theorems because the hand-built launch takes its primitives as given;
  representing the source rests on `host_barrier_on_stream` (no claim on direct load/store
  runs: owner decision of 2026-12-04, list `bh`, option (ii)),
  NVSHMEM `putmem_nbi_block` (M1), and same-rank CUDA current-stream order B3(b), encoded here
  as program order of `rankAgent r`. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.TwoCallReuse
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
  (barCounter arriveEv waitEv histArrivals histArrivals_append
   participants participants_nodup participants_length mem_participants_iff
   deliverMemory_putTransfer_hit deliverMemory_putTransfer_frame putTransfer_inj_nonempty)
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

private abbrev inr2 {a b c : Prop} (h : c) : a ∨ b ∨ c := Or.inr (Or.inr h)

/-! ## Parameters and stage layout -/

/-- Parameters for two consecutive D1 calls sharing one `AllToAllSingle2DContext`
(`W` ranks, capacity `M` rows per peer slot, hidden width `H`), with independent split
matrices `count1` (Call 1) and `count2` (Call 2). -/
structure TwoParams where
  W : Nat
  M : Nat
  H : Nat
  count1 : Fin W → Fin W → Nat
  count2 : Fin W → Fin W → Nat

abbrev TwoParams.p1 (tp : TwoParams) : Params := ⟨tp.W, tp.M, tp.H, tp.count1⟩
abbrev TwoParams.p2 (tp : TwoParams) : Params := ⟨tp.W, tp.M, tp.H, tp.count2⟩

theorem Params.sendCell_offset_lt_total (p : Params) (s d : Fin p.W) {k : Nat}
    (hk : k < p.count s d * p.H) :
    p.sendOffset s d * p.H + k < p.totalSend s * p.H := by
  have hle : p.sendOffset s d + p.count s d ≤ p.totalSend s := by
    unfold Params.sendOffset Params.totalSend
    have h := prefixSum_add_le (f := fun k => if hk : k < p.W then p.count s ⟨k, hk⟩ else 0) d.isLt
    simpa [d.isLt] using h
  have hmul : (p.sendOffset s d + p.count s d) * p.H ≤ p.totalSend s * p.H :=
    Nat.mul_le_mul_right p.H hle
  rw [Nat.add_mul] at hmul
  omega

/-! ## Two-call program and launch (`reach = .global`) -/

inductive PC where
  | send1 (d : Nat)
  | midWait1
  | copy1
  | trailWait1
  | send2 (d : Nat)
  | midWait2
  | copy2
  | trailWait2
  | done
  deriving DecidableEq

/-- Program of `rankAgent r` executing two consecutive repaired D1 calls on shared
`send_buf` and `recv_buf`. `send2 0` runs `tp.p2.stageSendSeg r "input2"` (`D1:177`)
before issuing Call 2's puts. -/
noncomputable def rankProgram (tp : TwoParams) (r : Fin tp.W) : AgentProgram PC where
  segment
    | .copy1 => tp.p1.copyAllSeg r "output1"
    | .send2 0 => tp.p2.stageSendSeg r "input2"
    | .copy2 => tp.p2.copyAllSeg r "output2"
    | _ => idleSeg (rankAgent r)
  next pc _ :=
    match pc with
    | .send1 d =>
      if h : d < tp.W then
        .emitGroup ⟨rankAgent r, .initiate (tp.p1.putTransfer r ⟨d, h⟩), .noValue⟩ []
          (fun _ => .send1 (d + 1))
      else
        .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait1)
    | .midWait1 =>
      .emitGroup ⟨rankAgent r, waitEv tp.W, .noValue⟩ [] (fun _ => .copy1)
    | .copy1 =>
      .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait1)
    | .trailWait1 =>
      .emitGroup ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩ [] (fun _ => .send2 0)
    | .send2 d =>
      if h : d < tp.W then
        .emitGroup ⟨rankAgent r, .initiate (tp.p2.putTransfer r ⟨d, h⟩), .noValue⟩ []
          (fun _ => .send2 (d + 1))
      else
        .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait2)
    | .midWait2 =>
      .emitGroup ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩ [] (fun _ => .copy2)
    | .copy2 =>
      .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait2)
    | .trailWait2 =>
      .emitGroup ⟨rankAgent r, waitEv (4 * tp.W), .noValue⟩ [] (fun _ => .done)
    | .done => .finish

def dummyProgram (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Two-call repaired D1 launch (`all_to_all_single_2d_fixed.py`, consecutive reuse of one
`AllToAllSingle2DContext`), at `reach = .global` for arbitrary `tp : TwoParams` and `w`. -/
noncomputable def launch (tp : TwoParams) (w : CellWrites) : Launch PC where
  program a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if h : rv < tp.W then rankProgram tp ⟨rv, h⟩ else dummyProgram a
    | _ => dummyProgram a
  start a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if rv < tp.W then some (.send1 0) else none
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = barCounter then some (participants tp.W) else none
  cells := w

theorem launch_program_rank (tp : TwoParams) (w : CellWrites) (r : Fin tp.W) :
    (launch tp w).program (rankAgent r) = rankProgram tp r := by
  simp [launch, rankAgent, r.isLt]

theorem launch_start_rank (tp : TwoParams) (w : CellWrites) (r : Fin tp.W) :
    (launch tp w).start (rankAgent r) = some (.send1 0) := by
  simp [launch, rankAgent, r.isLt]

theorem launch_start_other (tp : TwoParams) (w : CellWrites) {a : Agent}
    (ha : a ∉ participants tp.W) : (launch tp w).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨rv, pid⟩
    cases pid with
    | nil => rfl
    | cons x xs =>
      cases x with
      | zero =>
        cases xs with
        | nil =>
          have hge : ¬ rv < tp.W := fun hlt => ha (mem_participants_iff.mpr ⟨⟨rv, hlt⟩, rfl⟩)
          simp [launch, hge]
        | cons _ _ => rfl
      | succ _ => rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

/-! ## Exact linear stage cursor (0 .. 4*W + 17) and round tables -/

def cursorOfStage (tp : TwoParams) (r : Fin tp.W) (st : Nat) : Option (Cursor PC) :=
  if h1 : st < 2 * tp.W then
    if st % 2 = 0 then some (.ready (.send1 (st / 2)))
    else some (.waiting ⟨rankAgent r, .initiate (tp.p1.putTransfer r ⟨st / 2, by dsimp [TwoParams.p1]; omega⟩), .noValue⟩ []
      (fun _ => .send1 (st / 2 + 1)))
  else if hmid1 : st < 2 * tp.W + 8 then
    match st - 2 * tp.W with
    | 0 => some (.ready (.send1 tp.W))
    | 1 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait1))
    | 2 => some (.ready .midWait1)
    | 3 => some (.waiting ⟨rankAgent r, waitEv tp.W, .noValue⟩ [] (fun _ => .copy1))
    | 4 => some (.ready .copy1)
    | 5 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait1))
    | 6 => some (.ready .trailWait1)
    | _ => some (.waiting ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩ [] (fun _ => .send2 0))
  else if h2 : st < 4 * tp.W + 8 then
    let k := st - (2 * tp.W + 8)
    if k % 2 = 0 then some (.ready (.send2 (k / 2)))
    else some (.waiting ⟨rankAgent r, .initiate (tp.p2.putTransfer r ⟨k / 2, by dsimp [TwoParams.p2]; omega⟩), .noValue⟩ []
      (fun _ => .send2 (k / 2 + 1)))
  else
    match st - (4 * tp.W + 8) with
    | 0 => some (.ready (.send2 tp.W))
    | 1 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait2))
    | 2 => some (.ready .midWait2)
    | 3 => some (.waiting ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩ [] (fun _ => .copy2))
    | 4 => some (.ready .copy2)
    | 5 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait2))
    | 6 => some (.ready .trailWait2)
    | 7 => some (.waiting ⟨rankAgent r, waitEv (4 * tp.W), .noValue⟩ [] (fun _ => .done))
    | 8 => some (.ready .done)
    | _ => none

private theorem rankProgram_segment_send2_ne_zero {tp : TwoParams} {r : Fin tp.W} {d : Nat} (hd : d ≠ 0) :
    (rankProgram tp r).segment (.send2 d) = idleSeg (rankAgent r) := by
  cases d with
  | zero => exact absurd rfl hd
  | succ _ => rfl

private theorem cursorOfStage_eval_mid1 {tp : TwoParams} {r : Fin tp.W} {k : Nat} (hk : k < 8) :
    cursorOfStage tp r (2 * tp.W + k) =
      match k with
      | 0 => some (.ready (.send1 tp.W))
      | 1 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait1))
      | 2 => some (.ready .midWait1)
      | 3 => some (.waiting ⟨rankAgent r, waitEv tp.W, .noValue⟩ [] (fun _ => .copy1))
      | 4 => some (.ready .copy1)
      | 5 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait1))
      | 6 => some (.ready .trailWait1)
      | _ => some (.waiting ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩ [] (fun _ => .send2 0)) := by
  unfold cursorOfStage
  simp only [show ¬ 2 * tp.W + k < 2 * tp.W by omega, show 2 * tp.W + k < 2 * tp.W + 8 by omega,
    ↓reduceDIte, show 2 * tp.W + k - 2 * tp.W = k by omega]
  interval_cases k <;> rfl

private theorem cursorOfStage_eval_mid2 {tp : TwoParams} {r : Fin tp.W} {k : Nat} :
    cursorOfStage tp r (4 * tp.W + 8 + k) =
      match k with
      | 0 => some (.ready (.send2 tp.W))
      | 1 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait2))
      | 2 => some (.ready .midWait2)
      | 3 => some (.waiting ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩ [] (fun _ => .copy2))
      | 4 => some (.ready .copy2)
      | 5 => some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait2))
      | 6 => some (.ready .trailWait2)
      | 7 => some (.waiting ⟨rankAgent r, waitEv (4 * tp.W), .noValue⟩ [] (fun _ => .done))
      | 8 => some (.ready .done)
      | _ => none := by
  unfold cursorOfStage
  simp only [show ¬ 4 * tp.W + 8 + k < 2 * tp.W by omega, show ¬ 4 * tp.W + 8 + k < 2 * tp.W + 8 by omega,
    show ¬ 4 * tp.W + 8 + k < 4 * tp.W + 8 by omega, ↓reduceDIte,
    show 4 * tp.W + 8 + k - (4 * tp.W + 8) = k by omega]

def stageArrivals (W st : Nat) : Nat :=
  if 4 * W + 14 ≤ st then 4
  else if 4 * W + 10 ≤ st then 3
  else if 2 * W + 6 ≤ st then 2
  else if 2 * W + 2 ≤ st then 1
  else 0

def stageSent1 (W st : Nat) : Nat := min W (st / 2)

def stageSent2 (W st : Nat) : Nat :=
  if st < 2 * W + 8 then 0 else min W ((st - (2 * W + 8)) / 2)

def arriveStage (W k : Nat) : Nat :=
  match k with
  | 1 => 2 * W + 2
  | 2 => 2 * W + 6
  | 3 => 4 * W + 10
  | _ => 4 * W + 14

def waitStage (W k : Nat) : Nat :=
  match k with
  | 1 => 2 * W + 4
  | 2 => 2 * W + 8
  | 3 => 4 * W + 12
  | _ => 4 * W + 16

/-! ## General history, trace, sum, and roster helpers -/

private theorem trace_of_history_append (m : Machine) (s : Config PC) (o : Occurrence)
    (hh : m.history = s.history ++ [o]) :
    m.trace = s.toMachine.trace ++ o.event?.toList := by
  cases he : o.event? <;> simp [Machine.trace, hh, List.filterMap_append, he]

private theorem histArrivals_eq_trace_arrivals (m : Machine) (a : Agent)
    (honly : ∀ x ∈ m.trace, x.1 = a → ∀ b, x.2.bump? = some b → b.counter = barCounter →
      b = ⟨barCounter, .add, 1, .shmem .release⟩) :
    histArrivals m.history a = Trace.arrivals m.trace a barCounter := by
  unfold histArrivals Trace.arrivals Machine.trace at *
  suffices ∀ (h : History),
      (∀ x ∈ h.filterMap Occurrence.event?, x.1 = a → ∀ b, x.2.bump? = some b →
        b.counter = barCounter → b = ⟨barCounter, .add, 1, .shmem .release⟩) →
      (h.filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨barCounter, .add, 1, .shmem .release⟩)) =
        (h.filterMap Occurrence.event?).countP
          (fun x => decide (x.1 = a ∧ Option.map Bump.counter x.2.bump? = some barCounter)) from
    this m.history honly
  intro h
  induction h with
  | nil => intro _; rfl
  | cons o os ih =>
    intro honly'
    simp only [List.filterMap_cons]
    cases ho : o.event? with
    | none => exact ih (fun x hx => honly' x (by simpa [ho] using hx))
    | some ae =>
      simp only [List.countP_cons]
      rw [ih (fun x hx => honly' x (by simpa [ho] using List.mem_cons_of_mem _ hx))]
      have hhead : decide (ae.1 = a ∧ ae.2.bump? = some ⟨barCounter, .add, 1, .shmem .release⟩) =
          decide (ae.1 = a ∧ ae.2.bump?.map Bump.counter = some barCounter) := by
        by_cases ha : ae.1 = a
        · cases hb : ae.2.bump? with
          | none => simp [ha]
          | some b =>
            by_cases hc : b.counter = barCounter
            · have hbeq := honly' ae (by simp [ho]) ha b hb hc
              simp [ha, hbeq]
            · have hne : b ≠ ⟨barCounter, .add, 1, .shmem .release⟩ := fun h => hc (by rw [h])
              simp [ha, hc, hne]
        · simp [ha]
      rw [hhead]

private theorem sum_finRange_eq {W : Nat} (f g : Fin W → Nat) (h : ∀ r, f r = g r) :
    ((List.finRange W).map f).sum = ((List.finRange W).map g).sum := by
  congr 1; exact List.map_congr_left (fun r _ => h r)

private theorem sum_finRange_update {W : Nat} (f : Fin W → Nat) (r : Fin W) (v : Nat) :
    ((List.finRange W).map (Function.update f r v)).sum + f r =
      ((List.finRange W).map f).sum + v := by
  suffices ∀ (xs : List (Fin W)), xs.Nodup → r ∈ xs →
      (xs.map (Function.update f r v)).sum + f r = (xs.map f).sum + v from
    this (List.finRange W) (List.nodup_finRange W) (List.mem_finRange r)
  intro xs hnd hmem
  induction xs with
  | nil => cases hmem
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    rcases List.mem_cons.mp hmem with hrx | hmem'
    · subst hrx
      have hrest : xs.map (Function.update f r v) = xs.map f :=
        List.map_congr_left (fun y hy => Function.update_of_ne (fun h => hnd.1 (by rw [← h]; exact hy)) v f)
      simp only [List.map_cons, List.sum_cons, Function.update_self, hrest]; omega
    · have hne : x ≠ r := fun h => hnd.1 (h ▸ hmem')
      simp only [List.map_cons, List.sum_cons, Function.update_of_ne hne]
      have := ih hnd.2 hmem'; omega

private theorem sum_finRange_le {W k : Nat} (f : Fin W → Nat)
    (hle : ∀ r, f r ≤ k) : ((List.finRange W).map f).sum ≤ k * W := by
  have h : ∀ (xs : List (Fin W)), (xs.map f).sum ≤ k * xs.length := by
    intro xs; induction xs with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
      have := hle x; omega
  simpa [List.length_finRange] using h (List.finRange W)

private theorem all_eq_of_sum_ge {W k : Nat} (f : Fin W → Nat)
    (hle : ∀ r, f r ≤ k) (hsum : k * W ≤ ((List.finRange W).map f).sum) (r : Fin W) :
    f r = k := by
  by_contra hne
  have hlt : f r < k := Nat.lt_of_le_of_ne (hle r) hne
  have hsum_upd := sum_finRange_update f r k
  have hle_upd : ((List.finRange W).map (Function.update f r k)).sum ≤ k * W := by
    apply sum_finRange_le; intro x
    by_cases hx : x = r
    · subst hx; simp [Function.update_self]
    · simp [Function.update_of_ne hx, hle x]
  omega

private theorem counterValue_append_single (tr : Trace) (ae : Agent × Event) :
    Counter.value (fun _ => 0) (tr ++ [ae]) barCounter =
      match ae.2.bump? with
      | some b => if b.counter = barCounter then b.op.apply (Counter.value (fun _ => 0) tr barCounter) b.amount
                  else Counter.value (fun _ => 0) tr barCounter
      | none => Counter.value (fun _ => 0) tr barCounter := by
  unfold Counter.value; rw [List.foldl_append]; rfl

private theorem rosterDiscipline_append {tp : TwoParams} {w : CellWrites}
    {tr : Trace} (hOk : RosterDiscipline (launch tp w) tr) {ae : Agent × Event}
    (hNew : ∀ c, c.IsBarrier →
      (∀ b, ae.2.bump? = some b → b.counter = c →
        ∃ members m, (launch tp w).roster c = some members ∧ members.Nodup ∧
          (launch tp w).initialCount c = 0 ∧ ae.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr ae.1 c = 0 ∨
            ∃ m', (ae.1, .wait c .ge (Trace.arrivals tr ae.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, ae.2 = .wait c cmp n m → (launch tp w).roster c = some members →
        ae.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr ae.1 c ∧
          n = Trace.arrivals tr ae.1 c * members.length) :
    RosterDiscipline (launch tp w) (tr ++ [ae]) := by
  intro pre x post heq c hc
  rcases List.eq_nil_or_concat post with rfl | ⟨post', y, rfl⟩
  · have hpre : pre = tr := (List.append_inj_left' heq rfl).symm
    subst hpre
    have hx : x = ae := by have h' := List.append_inj_right' heq rfl; simpa using h'.symm
    subst hx; exact hNew c hc
  · have heq' : tr ++ [ae] = (pre ++ x :: post') ++ [y] := by simpa [List.append_assoc] using heq
    exact hOk pre x post' (List.append_inj_left' heq' rfl) c hc

private theorem rosterDiscipline_append_nonBarrier {tp : TwoParams} {w : CellWrites}
    {tr : Trace} (hOk : RosterDiscipline (launch tp w) tr) {ae : Agent × Event}
    (hnb : ∀ b, ae.2.bump? = some b → ¬ b.counter.IsBarrier)
    (hnw : ∀ c cmp n m, ae.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline (launch tp w) (tr ++ [ae]) :=
  rosterDiscipline_append hOk fun c hc =>
    ⟨fun b hb hbc => False.elim (hnb b hb (hbc ▸ hc)),
     fun cmp n m _ hw _ => False.elim (hnw c cmp n m hw hc)⟩

private theorem hist_getElem?_append_left {h : History} {o : Occurrence} {i : Nat} {x : Occurrence}
    (hx : h[i]? = some x) : (h ++ [o])[i]? = some x := by
  rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hx).1]; exact hx

private theorem hist_getElem?_append_cases {h : History} {o : Occurrence} {i : Nat} {x : Occurrence}
    (hx : (h ++ [o])[i]? = some x) :
    (i < h.length ∧ h[i]? = some x) ∨ (i = h.length ∧ x = o) := by
  have hlt := (List.getElem?_eq_some_iff.mp hx).1
  rw [List.length_append, List.length_singleton] at hlt
  by_cases hi : i < h.length
  · rw [List.getElem?_append_left hi] at hx; exact Or.inl ⟨hi, hx⟩
  · have heq : i = h.length := by omega
    subst heq; rw [List.getElem?_append_right (Nat.le_refl _)] at hx
    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
    exact Or.inr ⟨rfl, hx.symm⟩

private theorem hist_take_append_left {h : History} {o : Occurrence} {n : Nat}
    (hn : n ≤ h.length) : (h ++ [o]).take n = h.take n :=
  List.take_append_of_le_length hn

private theorem histArrivals_append_nonBump {h : History} {o : Occurrence} (a : Agent)
    (hnb : ∀ ae, o.event? = some ae → ae.2.bump? ≠ some ⟨barCounter, .add, 1, .shmem .release⟩) :
    histArrivals (h ++ [o]) a = histArrivals h a := by
  rw [histArrivals_append]
  suffices histArrivals [o] a = 0 by omega
  unfold histArrivals; cases ho : o.event? with
  | none => simp [ho]
  | some ae => simp [ho, hnb ae ho]

private theorem histArrivals_append_arrive {h : History} (r : Agent) (a : Agent) :
    histArrivals (h ++ [.issued r ⟨r, arriveEv, .noValue⟩]) a =
      histArrivals h a + if r = a then 1 else 0 := by
  rw [histArrivals_append]; unfold histArrivals
  simp [Occurrence.event?, arriveEv, Event.bump?]

private theorem histArrivals_take_mono {h : History} {n₁ n₂ : Nat} (hle : n₁ ≤ n₂) (a : Agent) :
    histArrivals (h.take n₁) a ≤ histArrivals (h.take n₂) a := by
  have hpre : h.take n₁ <+: h.take n₂ := by
    refine ⟨(h.take n₂).drop n₁, ?_⟩
    have htake : (h.take n₂).take n₁ = h.take n₁ := by rw [List.take_take, Nat.min_eq_left hle]
    rw [← htake, List.take_append_drop]
  obtain ⟨rest, hrest⟩ := hpre
  rw [← hrest, histArrivals_append]; omega

private theorem histArrivals_take_succ_arrive {h : History} {i : Nat} {a : Agent}
    (hi : h[i]? = some (Occurrence.issued a ⟨a, arriveEv, .noValue⟩)) :
    histArrivals (h.take (i + 1)) a = histArrivals (h.take i) a + 1 := by
  have hlt := (List.getElem?_eq_some_iff.mp hi).1
  have hget := (List.getElem?_eq_some_iff.mp hi).2
  rw [List.take_succ_eq_append_getElem hlt, hget, histArrivals_append_arrive, if_pos rfl]

/-- Two arrival indices of the same agent with the same arrival count `k` must coincide. -/
private theorem arrive_index_unique {h : History} {a : Agent} {i j k : Nat}
    (hi : h[i]? = some (Occurrence.issued a ⟨a, arriveEv, .noValue⟩))
    (hj : h[j]? = some (Occurrence.issued a ⟨a, arriveEv, .noValue⟩))
    (hki : histArrivals (h.take (i + 1)) a = k)
    (hkj : histArrivals (h.take (j + 1)) a = k) : i = j := by
  rcases Nat.lt_trichotomy i j with hlt | heq | hgt
  · have h1 := histArrivals_take_mono (h := h) (show i + 1 ≤ j by omega) a
    have h2 := histArrivals_take_succ_arrive hj; omega
  · exact heq
  · have h1 := histArrivals_take_mono (h := h) (show j + 1 ≤ i by omega) a
    have h2 := histArrivals_take_succ_arrive hi; omega

private theorem mem_trace_of_hist {m : Machine} {i : Nat} {o : Occurrence} {ae : Agent × Event}
    (hi : m.history[i]? = some o) (he : o.event? = some ae) : ae ∈ m.trace := by
  apply List.mem_filterMap.mpr
  exact ⟨o, List.mem_iff_getElem.mpr ⟨i, (List.getElem?_eq_some_iff.mp hi).1, (List.getElem?_eq_some_iff.mp hi).2⟩, he⟩

/-! ## Call-1 vs Call-2 delivery predicates (distinguished by initiation index vs `trailWait1`) -/

def Call1Deliv (tp : TwoParams) (h : History) (s d : Fin tp.W) : Prop :=
  ∃ (i st : Nat), st < i ∧
    h[i]? = some (Occurrence.delivered (rankAgent s) (tp.p1.putTransfer s d) st) ∧
    ¬ (∃ tw < st, h[tw]? = some (Occurrence.issued (rankAgent s) ⟨rankAgent s, waitEv (2 * tp.W), .noValue⟩))

def Call2Deliv (tp : TwoParams) (h : History) (s d : Fin tp.W) : Prop :=
  ∃ (i st tw : Nat), tw < st ∧ st < i ∧
    h[tw]? = some (Occurrence.issued (rankAgent s) ⟨rankAgent s, waitEv (2 * tp.W), .noValue⟩) ∧
    h[i]? = some (Occurrence.delivered (rankAgent s) (tp.p2.putTransfer s d) st)

private theorem call1Deliv_append {tp : TwoParams} {h : History} {o : Occurrence} {s d : Fin tp.W}
    (hd : Call1Deliv tp h s d) : Call1Deliv tp (h ++ [o]) s d := by
  obtain ⟨i, st, hsti, hi, hnot⟩ := hd
  have hilt : i < h.length := (List.getElem?_eq_some_iff.mp hi).1
  refine ⟨i, st, hsti, hist_getElem?_append_left hi, fun ⟨tw, htws, htw⟩ => ?_⟩
  rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
  · exact hnot ⟨tw, htws, htw'⟩
  · omega

private theorem call2Deliv_append {tp : TwoParams} {h : History} {o : Occurrence} {s d : Fin tp.W}
    (hd : Call2Deliv tp h s d) : Call2Deliv tp (h ++ [o]) s d := by
  obtain ⟨i, st, tw, htws, hsti, htw, hi⟩ := hd
  exact ⟨i, st, tw, htws, hsti, hist_getElem?_append_left htw, hist_getElem?_append_left hi⟩

private theorem call1Deliv_append_nonDeliv {tp : TwoParams} {h : History} {o : Occurrence}
    {s d : Fin tp.W} (hnd : ∀ a t st, o ≠ .delivered a t st) :
    Call1Deliv tp (h ++ [o]) s d ↔ Call1Deliv tp h s d := by
  constructor
  · rintro ⟨i, st, hsti, hi, hnot⟩
    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
    · exact ⟨i, st, hsti, hi', fun ⟨tw, htws, htw⟩ => hnot ⟨tw, htws, hist_getElem?_append_left htw⟩⟩
    · exact False.elim (hnd _ _ _ heq.symm)
  · exact call1Deliv_append

private theorem call2Deliv_append_nonDeliv {tp : TwoParams} {h : History} {o : Occurrence}
    {s d : Fin tp.W} (hnd : ∀ a t st, o ≠ .delivered a t st) :
    Call2Deliv tp (h ++ [o]) s d ↔ Call2Deliv tp h s d := by
  constructor
  · rintro ⟨i, st, tw, htws, hsti, htw, hi⟩
    rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨_, heq⟩
    · rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
      · exact ⟨i, st, tw, htws, hsti, htw', hi'⟩
      · omega
    · exact False.elim (hnd _ _ _ heq.symm)
  · exact call2Deliv_append

/-! ## Inductive state invariant parameterized by explicit `stage : Fin tp.W → Nat` -/

structure StateInv (tp : TwoParams) (init : DistState)
    (stage : Fin tp.W → Nat) (s : Config PC) : Prop where
  stageLe : ∀ r, stage r ≤ 4 * tp.W + 17
  pcRank : ∀ r, s.pc (rankAgent r) = cursorOfStage tp r (stage r)
  pcOther : ∀ a, a ∉ participants tp.W → s.pc a = none
  histShape : ∀ (i : Nat) (x : Occurrence), s.history[i]? = some x →
    (∃ r : Fin tp.W, x = Occurrence.segment (rankAgent r) ∅ ∅) ∨
    (∃ r : Fin tp.W, x = Occurrence.segment (rankAgent r) (tp.p1.copyAllReads r) (tp.p1.copyAllWrites r "output1") ∧
      2 * tp.W + 5 ≤ stage r ∧
      ∃ jw < i, s.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv tp.W, .noValue⟩)) ∨
    (∃ r : Fin tp.W, x = Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r) ∧
      2 * tp.W + 9 ≤ stage r ∧
      ∃ jw < i, s.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) ∨
    (∃ r : Fin tp.W, x = Occurrence.segment (rankAgent r) (tp.p2.copyAllReads r) (tp.p2.copyAllWrites r "output2") ∧
      4 * tp.W + 13 ≤ stage r ∧
      ∃ jw < i, s.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩)) ∨
    (∃ r d : Fin tp.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p1.putTransfer r d), .noValue⟩ ∧
      d.val < stageSent1 tp.W (stage r) ∧
      ¬ (∃ tw < i, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩))) ∨
    (∃ r d : Fin tp.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p2.putTransfer r d), .noValue⟩ ∧
      d.val < stageSent2 tp.W (stage r) ∧
      ∃ js < i, s.history[js]? = some (Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r))) ∨
    (∃ r : Fin tp.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩ ∧
      1 ≤ stageArrivals tp.W (stage r)) ∨
    (∃ (r : Fin tp.W) (k : Nat), (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) ∧
      x = Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (k * tp.W), .noValue⟩ ∧
      waitStage tp.W k ≤ stage r) ∨
    (∃ (r d : Fin tp.W) (st : Nat), st < i ∧
      x = Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st ∧
      d.val < stageSent1 tp.W (stage r) ∧
      s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p1.putTransfer r d), .noValue⟩) ∧
      ¬ (∃ tw < st, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩))) ∨
    (∃ (r d : Fin tp.W) (st tw : Nat), tw < st ∧ st < i ∧
      x = Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st ∧
      d.val < stageSent2 tp.W (stage r) ∧
      s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) ∧
      s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p2.putTransfer r d), .noValue⟩) ∧
      ∃ js < st, s.history[js]? = some (Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r)))
  copy1Unique : ∀ (i j : Nat) (r : Fin tp.W),
    (tp.p1.copyAllWrites r "output1").Nonempty →
    s.history[i]? = some (Occurrence.segment (rankAgent r) (tp.p1.copyAllReads r) (tp.p1.copyAllWrites r "output1")) →
    s.history[j]? = some (Occurrence.segment (rankAgent r) (tp.p1.copyAllReads r) (tp.p1.copyAllWrites r "output1")) →
    i = j
  stage2Unique : ∀ (i j : Nat) (r : Fin tp.W),
    (tp.p2.stageSendWrites r).Nonempty →
    s.history[i]? = some (Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r)) →
    s.history[j]? = some (Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r)) →
    i = j
  copy2Unique : ∀ (i j : Nat) (r : Fin tp.W),
    (tp.p2.copyAllWrites r "output2").Nonempty →
    s.history[i]? = some (Occurrence.segment (rankAgent r) (tp.p2.copyAllReads r) (tp.p2.copyAllWrites r "output2")) →
    s.history[j]? = some (Occurrence.segment (rankAgent r) (tp.p2.copyAllReads r) (tp.p2.copyAllWrites r "output2")) →
    i = j
  waitUnique : ∀ (i j : Nat) (r : Fin tp.W) (k : Nat), (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) →
    s.history[i]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (k * tp.W), .noValue⟩) →
    s.history[j]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (k * tp.W), .noValue⟩) →
    i = j
  deliv1Unique : ∀ (i j : Nat) (r d : Fin tp.W) (st₁ st₂ : Nat),
    0 < tp.count1 r d →
    s.history[i]? = some (Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st₁) →
    ¬ (∃ tw < st₁, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
    s.history[j]? = some (Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st₂) →
    ¬ (∃ tw < st₂, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
    i = j
  deliv2Unique : ∀ (i j : Nat) (r d : Fin tp.W) (st₁ st₂ tw₁ tw₂ : Nat),
    0 < tp.count2 r d →
    tw₁ < st₁ → s.history[tw₁]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) →
    s.history[i]? = some (Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st₁) →
    tw₂ < st₂ → s.history[tw₂]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) →
    s.history[j]? = some (Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st₂) →
    i = j
  pendingValid : ∀ o ∈ s.pending,
    (∃ r d : Fin tp.W,
      o.owner = rankAgent r ∧ o.transfer = tp.p1.putTransfer r d ∧ o.values = none ∧
      o.start < s.history.length ∧
      s.history[o.start]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p1.putTransfer r d), .noValue⟩) ∧
      ¬ (∃ tw < o.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) ∧
      d.val < stageSent1 tp.W (stage r) ∧ stage r ≤ 2 * tp.W + 1 ∧
      (0 < tp.count1 r d → ¬ Call1Deliv tp s.history r d)) ∨
    (∃ r d : Fin tp.W, ∃ tw < o.start,
      o.owner = rankAgent r ∧ o.transfer = tp.p2.putTransfer r d ∧ o.values = none ∧
      o.start < s.history.length ∧
      s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) ∧
      s.history[o.start]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p2.putTransfer r d), .noValue⟩) ∧
      d.val < stageSent2 tp.W (stage r) ∧ 2 * tp.W + 9 ≤ stage r ∧ stage r ≤ 4 * tp.W + 9 ∧
      (0 < tp.count2 r d → ¬ Call2Deliv tp s.history r d) ∧
      (∀ r' : Fin tp.W, 2 * tp.W + 6 ≤ stage r'))
  pendingStartNodup : (s.pending.map (·.start)).Nodup
  pendingNonemptyNodup1 : ∀ o₁ ∈ s.pending, ∀ o₂ ∈ s.pending,
    ∀ r d : Fin tp.W, 0 < tp.count1 r d →
    o₁.owner = rankAgent r → o₁.transfer = tp.p1.putTransfer r d →
    ¬ (∃ tw < o₁.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
    o₂.owner = rankAgent r → o₂.transfer = tp.p1.putTransfer r d →
    ¬ (∃ tw < o₂.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
    o₁ = o₂
  pendingNonemptyNodup2 : ∀ o₁ ∈ s.pending, ∀ o₂ ∈ s.pending,
    ∀ r d : Fin tp.W, 0 < tp.count2 r d →
    o₁.owner = rankAgent r → o₁.transfer = tp.p2.putTransfer r d →
    (∃ tw < o₁.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
    o₂.owner = rankAgent r → o₂.transfer = tp.p2.putTransfer r d →
    (∃ tw < o₂.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
    o₁ = o₂
  pendingBalance : ∀ t : Transfer,
    s.toMachine.trace.countP (fun x => x.2 = .initiate t) =
      s.toMachine.trace.countP (fun x => x.2 = .complete t) +
        s.pending.countP (fun o => o.transfer = t)
  sent1Accounted : ∀ r d : Fin tp.W, d.val < stageSent1 tp.W (stage r) →
    (∃ o ∈ s.pending, o.owner = rankAgent r ∧ o.transfer = tp.p1.putTransfer r d ∧
      ¬ (∃ tw < o.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩))) ∨
      Call1Deliv tp s.history r d
  sent2Accounted : ∀ r d : Fin tp.W, d.val < stageSent2 tp.W (stage r) →
    (∃ o ∈ s.pending, o.owner = rankAgent r ∧ o.transfer = tp.p2.putTransfer r d ∧
      ∃ tw < o.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) ∨
      Call2Deliv tp s.history r d
  stage2Witness : ∀ r : Fin tp.W, 2 * tp.W + 9 ≤ stage r →
    ∃ js : Nat, s.history[js]? = some (Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r))
  copy1Witness : ∀ r : Fin tp.W, 2 * tp.W + 5 ≤ stage r →
    ∃ jc : Nat, s.history[jc]? = some (Occurrence.segment (rankAgent r) (tp.p1.copyAllReads r) (tp.p1.copyAllWrites r "output1"))
  roundArrived : ∀ (k : Nat), (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) →
    ∀ r : Fin tp.W, arriveStage tp.W k ≤ stage r →
    ∃ ra : Nat, s.history[ra]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩) ∧
      histArrivals (s.history.take (ra + 1)) (rankAgent r) = k ∧
      (k = 1 → ∀ d : Fin tp.W, ∃ idel st, st < idel ∧ idel < ra ∧
        s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p1.putTransfer r d), .noValue⟩) ∧
        s.history[idel]? = some (Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st) ∧
        ¬ (∃ tw < st, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩))) ∧
      (k = 2 → ∃ jc < ra,
        s.history[jc]? = some (Occurrence.segment (rankAgent r) (tp.p1.copyAllReads r) (tp.p1.copyAllWrites r "output1"))) ∧
      (k = 3 → ∀ d : Fin tp.W, ∃ idel st tw, tw < st ∧ st < idel ∧ idel < ra ∧
        s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) ∧
        s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p2.putTransfer r d), .noValue⟩) ∧
        s.history[idel]? = some (Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st))
  roundWaited : ∀ (k : Nat), (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) →
    ∀ r : Fin tp.W, waitStage tp.W k ≤ stage r →
    ∃ jw : Nat, s.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (k * tp.W), .noValue⟩) ∧
      histArrivals (s.history.take jw) (rankAgent r) = k ∧
      ∀ s' : Fin tp.W, ∃ ra < jw,
        s.history[ra]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', arriveEv, .noValue⟩) ∧
        histArrivals (s.history.take (ra + 1)) (rankAgent s') = k ∧
        k ≤ histArrivals (s.history.take jw) (rankAgent s')
  arrivalsCount : ∀ r : Fin tp.W, histArrivals s.history (rankAgent r) = stageArrivals tp.W (stage r)
  barCount : Counter.value (fun _ => 0) s.toMachine.trace barCounter =
    ((List.finRange tp.W).map (fun r => stageArrivals tp.W (stage r))).sum
  rosterOk : ∀ (w : CellWrites), RosterDiscipline (launch tp w) s.toMachine.trace
  memSend : ∀ r : Fin tp.W, ∀ off < tp.p2.totalSend r * tp.H,
    s.mem.cell (sendAddr r off) =
      if 2 * tp.W + 9 ≤ stage r then init.cell (regAddr r "input2" off)
      else init.cell (sendAddr r off)
  memRecv : ∀ s' d' : Fin tp.W, ∀ k : Nat,
    (k < tp.count1 s' d' * tp.H ∨ k < tp.count2 s' d' * tp.H) →
    s.mem.cell (recvAddr d' (s'.val * tp.M * tp.H + k)) =
      if k < tp.count2 s' d' * tp.H ∧ Call2Deliv tp s.history s' d' then
        init.cell (regAddr s' "input2" (tp.p2.sendOffset s' d' * tp.H + k))
      else if k < tp.count1 s' d' * tp.H ∧ Call1Deliv tp s.history s' d' then
        init.cell (tp.p1.sendCell s' d' k)
      else init.cell (recvAddr d' (s'.val * tp.M * tp.H + k))
  memOut1 : ∀ d' s' : Fin tp.W, ∀ i < tp.count1 s' d', ∀ j < tp.H,
    s.mem.cell (regAddr d' "output1" ((tp.p1.recvOffset d' s' + i) * tp.H + j)) =
      if 2 * tp.W + 5 ≤ stage d' then init.cell (tp.p1.sendCell s' d' (i * tp.H + j))
      else init.cell (regAddr d' "output1" ((tp.p1.recvOffset d' s' + i) * tp.H + j))
  memOut2 : ∀ d' s' : Fin tp.W, ∀ i < tp.count2 s' d', ∀ j < tp.H,
    s.mem.cell (regAddr d' "output2" ((tp.p2.recvOffset d' s' + i) * tp.H + j)) =
      if 4 * tp.W + 13 ≤ stage d' then
        init.cell (regAddr s' "input2" ((tp.p2.sendOffset s' d' + i) * tp.H + j))
      else init.cell (regAddr d' "output2" ((tp.p2.recvOffset d' s' + i) * tp.H + j))
  memFrame : ∀ q : Addr,
    (∀ r : Fin tp.W, ∀ off < tp.p2.totalSend r * tp.H, q ≠ sendAddr r off) →
    (∀ s' d' : Fin tp.W, ∀ k < tp.count1 s' d' * tp.H, q ≠ tp.p1.recvCell s' d' k) →
    (∀ s' d' : Fin tp.W, ∀ k < tp.count2 s' d' * tp.H, q ≠ tp.p2.recvCell s' d' k) →
    (∀ d' s' : Fin tp.W, ∀ i < tp.count1 s' d', ∀ j < tp.H,
      q ≠ regAddr d' "output1" ((tp.p1.recvOffset d' s' + i) * tp.H + j)) →
    (∀ d' s' : Fin tp.W, ∀ i < tp.count2 s' d', ∀ j < tp.H,
      q ≠ regAddr d' "output2" ((tp.p2.recvOffset d' s' + i) * tp.H + j)) →
    s.mem.cell q = init.cell q

/-! ## Cursor helpers -/

private theorem cursorOfStage_ready_cases {tp : TwoParams} {r : Fin tp.W} {st : Nat} {pc : PC}
    (heq : cursorOfStage tp r st = some (.ready pc)) :
    (st < 2 * tp.W ∧ st % 2 = 0 ∧ pc = .send1 (st / 2)) ∨
    (st = 2 * tp.W ∧ pc = .send1 tp.W) ∨
    (st = 2 * tp.W + 2 ∧ pc = .midWait1) ∨
    (st = 2 * tp.W + 4 ∧ pc = .copy1) ∨
    (st = 2 * tp.W + 6 ∧ pc = .trailWait1) ∨
    (2 * tp.W + 8 ≤ st ∧ st < 4 * tp.W + 8 ∧ (st - (2 * tp.W + 8)) % 2 = 0 ∧
      pc = .send2 ((st - (2 * tp.W + 8)) / 2)) ∨
    (st = 4 * tp.W + 8 ∧ pc = .send2 tp.W) ∨
    (st = 4 * tp.W + 10 ∧ pc = .midWait2) ∨
    (st = 4 * tp.W + 12 ∧ pc = .copy2) ∨
    (st = 4 * tp.W + 14 ∧ pc = .trailWait2) ∨
    (st = 4 * tp.W + 16 ∧ pc = .done) := by
  unfold cursorOfStage at heq
  by_cases h1 : st < 2 * tp.W
  · simp only [h1, ↓reduceDIte] at heq
    split_ifs at heq with hev
    · cases heq; exact Or.inl ⟨h1, hev, rfl⟩
    · cases heq
  · simp only [h1, ↓reduceDIte] at heq
    by_cases hmid1 : st < 2 * tp.W + 8
    · simp only [hmid1, ↓reduceDIte] at heq
      generalize hsub : st - 2 * tp.W = d at heq
      match d with
      | 0 => cases heq; exact Or.inr (Or.inl ⟨by omega, rfl⟩)
      | 1 => cases heq
      | 2 => cases heq; exact Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩))
      | 3 => cases heq
      | 4 => cases heq; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩)))
      | 5 => cases heq
      | 6 => cases heq; exact inr2 (inr2 (Or.inl ⟨by omega, rfl⟩))
      | _ + 7 => cases heq
    · simp only [hmid1, ↓reduceDIte] at heq
      by_cases h2 : st < 4 * tp.W + 8
      · simp only [h2, ↓reduceDIte] at heq
        split_ifs at heq with hev
        · cases heq; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h2, hev, rfl⟩)))))
        · cases heq
      · simp only [h2, ↓reduceDIte] at heq
        generalize hsub : st - (4 * tp.W + 8) = d at heq
        match d with
        | 0 => cases heq; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩))))))
        | 1 => cases heq
        | 2 => cases heq; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩)))))))
        | 3 => cases heq
        | 4 => cases heq; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩))))))))
        | 5 => cases heq
        | 6 => cases heq; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl⟩)))))))))
        | 7 => cases heq
        | 8 => cases heq; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, rfl⟩)))))))))
        | _ + 9 => cases heq

private theorem cursorOfStage_waiting_cases {tp : TwoParams} {r : Fin tp.W} {st : Nat}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (heq : cursorOfStage tp r st = some (.waiting h t k)) :
    t = [] ∧ (
      (∃ hlt : st < 2 * tp.W, st % 2 = 1 ∧
        h = ⟨rankAgent r, .initiate (tp.p1.putTransfer r ⟨st / 2, by dsimp [TwoParams.p1]; omega⟩), .noValue⟩ ∧
        k = (fun _ => .send1 (st / 2 + 1))) ∨
      (st = 2 * tp.W + 1 ∧ h = ⟨rankAgent r, arriveEv, .noValue⟩ ∧ k = (fun _ => .midWait1)) ∨
      (st = 2 * tp.W + 3 ∧ h = ⟨rankAgent r, waitEv tp.W, .noValue⟩ ∧ k = (fun _ => .copy1)) ∨
      (st = 2 * tp.W + 5 ∧ h = ⟨rankAgent r, arriveEv, .noValue⟩ ∧ k = (fun _ => .trailWait1)) ∨
      (st = 2 * tp.W + 7 ∧ h = ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩ ∧ k = (fun _ => .send2 0)) ∨
      (∃ (hge : 2 * tp.W + 8 ≤ st) (hlt : st < 4 * tp.W + 8), (st - (2 * tp.W + 8)) % 2 = 1 ∧
        h = ⟨rankAgent r, .initiate (tp.p2.putTransfer r ⟨(st - (2 * tp.W + 8)) / 2, by dsimp [TwoParams.p2]; omega⟩), .noValue⟩ ∧
        k = (fun _ => .send2 ((st - (2 * tp.W + 8)) / 2 + 1))) ∨
      (st = 4 * tp.W + 9 ∧ h = ⟨rankAgent r, arriveEv, .noValue⟩ ∧ k = (fun _ => .midWait2)) ∨
      (st = 4 * tp.W + 11 ∧ h = ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩ ∧ k = (fun _ => .copy2)) ∨
      (st = 4 * tp.W + 13 ∧ h = ⟨rankAgent r, arriveEv, .noValue⟩ ∧ k = (fun _ => .trailWait2)) ∨
      (st = 4 * tp.W + 15 ∧ h = ⟨rankAgent r, waitEv (4 * tp.W), .noValue⟩ ∧ k = (fun _ => .done))) := by
  unfold cursorOfStage at heq
  by_cases h1 : st < 2 * tp.W
  · simp only [h1, ↓reduceDIte] at heq
    split_ifs at heq with hev
    · cases heq
    · cases heq; exact ⟨rfl, Or.inl ⟨h1, by omega, rfl, rfl⟩⟩
  · simp only [h1, ↓reduceDIte] at heq
    by_cases hmid1 : st < 2 * tp.W + 8
    · simp only [hmid1, ↓reduceDIte] at heq
      generalize hsub : st - 2 * tp.W = d at heq
      match d with
      | 0 => cases heq
      | 1 => cases heq; exact ⟨rfl, Or.inr (Or.inl ⟨by omega, rfl, rfl⟩)⟩
      | 2 => cases heq
      | 3 => cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨by omega, rfl, rfl⟩))⟩
      | 4 => cases heq
      | 5 => cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl, rfl⟩)))⟩
      | 6 => cases heq
      | d' + 7 =>
        have hd7 : d' = 0 := by omega
        subst hd7; cases heq; exact ⟨rfl, inr2 (inr2 (Or.inl ⟨by omega, rfl, rfl⟩))⟩
    · simp only [hmid1, ↓reduceDIte] at heq
      by_cases h2 : st < 4 * tp.W + 8
      · simp only [h2, ↓reduceDIte] at heq
        split_ifs at heq with hev
        · cases heq
        · cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, h2, by omega, rfl, rfl⟩)))))⟩
      · simp only [h2, ↓reduceDIte] at heq
        generalize hsub : st - (4 * tp.W + 8) = d at heq
        match d with
        | 0 => cases heq
        | 1 => cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl, rfl⟩))))))⟩
        | 2 => cases heq
        | 3 => cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl, rfl⟩)))))))⟩
        | 4 => cases heq
        | 5 => cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, rfl, rfl⟩))))))))⟩
        | 6 => cases heq
        | 7 => cases heq; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, rfl, rfl⟩))))))))⟩
        | 8 => cases heq
        | _ + 9 => cases heq

private theorem cursorOfStage_none_iff {tp : TwoParams} {r : Fin tp.W} {st : Nat}
    (hle : st ≤ 4 * tp.W + 17) : cursorOfStage tp r st = none ↔ st = 4 * tp.W + 17 := by
  constructor
  · intro heq
    unfold cursorOfStage at heq
    by_cases h1 : st < 2 * tp.W
    · simp only [h1, ↓reduceDIte] at heq; split_ifs at heq
    · simp only [h1, ↓reduceDIte] at heq
      by_cases hmid1 : st < 2 * tp.W + 8
      · simp only [hmid1, ↓reduceDIte] at heq
        generalize hsub : st - 2 * tp.W = d at heq
        match d with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | _ + 7 => cases heq
      · simp only [hmid1, ↓reduceDIte] at heq
        by_cases h2 : st < 4 * tp.W + 8
        · simp only [h2, ↓reduceDIte] at heq; split_ifs at heq
        · simp only [h2, ↓reduceDIte] at heq
          generalize hsub : st - (4 * tp.W + 8) = d at heq
          match d with
          | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 => cases heq
          | _ + 9 => omega
  · rintro rfl
    unfold cursorOfStage
    simp only [show ¬ 4 * tp.W + 17 < 2 * tp.W by omega, show ¬ 4 * tp.W + 17 < 2 * tp.W + 8 by omega,
      show ¬ 4 * tp.W + 17 < 4 * tp.W + 8 by omega, ↓reduceDIte,
      show 4 * tp.W + 17 - (4 * tp.W + 8) = 9 by omega]

/-! ## Invariant consequences -/

private theorem inv_init (tp : TwoParams) (init : DistState) (w : CellWrites) :
    StateInv tp init (fun _ => 0) ((launch tp w).initial init) where
  stageLe _ := by omega
  pcRank r := by
    simp only [Launch.initial, launch_start_rank, cursorOfStage]
    have hlt : 0 < 2 * tp.W := by have := r.isLt; omega
    simp [hlt]
  pcOther a ha := by simp [Launch.initial, launch_start_other tp w ha]
  histShape i x hi := by simp [Launch.initial] at hi
  copy1Unique i j r _ hi := by simp [Launch.initial] at hi
  stage2Unique i j r _ hi := by simp [Launch.initial] at hi
  copy2Unique i j r _ hi := by simp [Launch.initial] at hi
  waitUnique i j r k _ hi := by simp [Launch.initial] at hi
  deliv1Unique i j r d _ _ _ hi := by simp [Launch.initial] at hi
  deliv2Unique i j r d _ _ _ _ _ _ _ hi := by simp [Launch.initial] at hi
  pendingValid o ho := by simp [Launch.initial] at ho
  pendingStartNodup := by simp [Launch.initial]
  pendingNonemptyNodup1 o₁ ho₁ := by simp [Launch.initial] at ho₁
  pendingNonemptyNodup2 o₁ ho₁ := by simp [Launch.initial] at ho₁
  pendingBalance t := by simp [Launch.initial, Machine.trace]
  sent1Accounted r d hd := by simp [stageSent1] at hd
  sent2Accounted r d hd := by simp [stageSent2] at hd
  stage2Witness r hr := by omega
  copy1Witness r hr := by omega
  roundArrived k hk r hr := by rcases hk with rfl | rfl | rfl | rfl <;> simp [arriveStage] at hr
  roundWaited k hk r hr := by rcases hk with rfl | rfl | rfl | rfl <;> simp [waitStage] at hr
  arrivalsCount r := by simp [Launch.initial, histArrivals, stageArrivals]
  barCount := by
    simp only [Launch.initial, Machine.trace, Counter.value, List.filterMap_nil, List.foldl_nil, stageArrivals]
    have h0 : ∀ _ : Fin tp.W, (if 4 * tp.W + 14 ≤ 0 then 4 else if 4 * tp.W + 10 ≤ 0 then 3
        else if 2 * tp.W + 6 ≤ 0 then 2 else if 2 * tp.W + 2 ≤ 0 then 1 else 0) = 0 :=
      fun _ => by split_ifs <;> omega
    rw [sum_finRange_eq _ (fun _ => 0) h0]; simp
  rosterOk w' := fun pre x post heq => by cases pre <;> simp [Launch.initial, Machine.trace] at heq
  memSend r off _ := by
    have h : ¬ 2 * tp.W + 9 ≤ 0 := by omega
    simp [Launch.initial, h]
  memRecv s' d' k _ := by
    have h1 : ¬ Call1Deliv tp [] s' d' := by rintro ⟨_, _, _, hi, _⟩; simp at hi
    have h2 : ¬ Call2Deliv tp [] s' d' := by rintro ⟨_, _, _, _, _, _, hi⟩; simp at hi
    simp [Launch.initial, h1, h2]
  memOut1 d' s' i _ j _ := by
    have h : ¬ 2 * tp.W + 5 ≤ 0 := by omega
    simp [Launch.initial, h]
  memOut2 d' s' i _ j _ := by
    have h : ¬ 4 * tp.W + 13 ≤ 0 := by omega
    simp [Launch.initial, h]
  memFrame q _ _ _ _ _ := rfl

private theorem inv_only_arrive_bumps {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) :
    ∀ x ∈ s.toMachine.trace, ∀ b, x.2.bump? = some b → b.counter = barCounter →
      (∃ r : Fin tp.W, x.1 = rankAgent r) ∧ b = ⟨barCounter, .add, 1, .shmem .release⟩ := by
  intro x hx b hb hc
  obtain ⟨o, ho, hox⟩ := List.mem_filterMap.mp hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
  have hi' : s.history[i]? = some s.history[i] := List.getElem?_eq_getElem hi
  rcases inv.histShape i _ hi' with ⟨r, heq⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ |
      ⟨r, d, heq, _⟩ | ⟨r, d, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, k, _, heq, _⟩ |
      ⟨r, d, st, _, heq, _⟩ | ⟨r, d, st, tw, _, _, heq, _⟩
  all_goals rw [heq] at hox; simp only [Occurrence.event?, Option.some.injEq] at hox
  · cases hox
  · cases hox
  · cases hox
  · cases hox
  · subst hox; simp [Event.bump?] at hb
  · subst hox; simp [Event.bump?] at hb
  · subst hox; simp [arriveEv, Event.bump?] at hb; subst hb; exact ⟨⟨r, rfl⟩, rfl⟩
  · subst hox; simp [waitEv, Event.bump?] at hb
  · subst hox; simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [barCounter] at hc
  · subst hox; simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [barCounter] at hc

private theorem inv_trace_arrivals {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) (r : Fin tp.W) :
    Trace.arrivals s.toMachine.trace (rankAgent r) barCounter = stageArrivals tp.W (stage r) := by
  rw [← histArrivals_eq_trace_arrivals s.toMachine (rankAgent r)
    (fun x hx _ b hb hc => (inv_only_arrive_bumps inv x hx b hb hc).2)]
  exact inv.arrivalsCount r

private theorem inv_mem_input2 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) (r : Fin tp.W) (off : Nat) :
    s.mem.cell (regAddr r "input2" off) = init.cell (regAddr r "input2" off) := by
  apply inv.memFrame
  · intro _ _ _ h; have := congrArg Addr.region h; simp [regAddr, sendAddr] at this
  · intro _ _ _ _ h; have := congrArg Addr.region h; simp [regAddr, Params.recvCell, recvAddr] at this
  · intro _ _ _ _ h; have := congrArg Addr.region h; simp [regAddr, Params.recvCell, recvAddr] at this
  · intro _ _ _ _ _ _ h; have := congrArg Addr.region h; simp [regAddr] at this
  · intro _ _ _ _ _ _ h; have := congrArg Addr.region h; simp [regAddr] at this

private theorem inv_all_arrived_of_roundWaited {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {k : Nat} (hk : k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) {r : Fin tp.W} (hr : waitStage tp.W k ≤ stage r) :
    ∀ s' : Fin tp.W, arriveStage tp.W k ≤ stage s' := by
  obtain ⟨jw, hjw, _, hall⟩ := inv.roundWaited k hk r hr
  have hjwlt : jw < s.history.length := (List.getElem?_eq_some_iff.mp hjw).1
  intro s'
  obtain ⟨_, _, _, _, hge⟩ := hall s'
  have hmono : histArrivals (s.history.take jw) (rankAgent s') ≤ histArrivals s.history (rankAgent s') := by
    have h1 := histArrivals_take_mono (h := s.history) (show jw ≤ s.history.length by omega) (rankAgent s')
    rwa [List.take_length] at h1
  have h1 : k ≤ stageArrivals tp.W (stage s') := by rw [← inv.arrivalsCount s']; omega
  rcases hk with rfl | rfl | rfl | rfl <;> (unfold stageArrivals at h1; simp only [arriveStage]; split_ifs at h1 <;> omega)

private theorem inv_all_arrived_of_sum_ge {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {k : Nat} (hk : k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4)
    (hsum : k * tp.W ≤ ((List.finRange tp.W).map (fun r => stageArrivals tp.W (stage r))).sum) :
    ∀ s' : Fin tp.W, arriveStage tp.W k ≤ stage s' := by
  by_cases hex : ∃ r₁ : Fin tp.W, k + 1 ≤ stageArrivals tp.W (stage r₁)
  · obtain ⟨r₁, hr₁⟩ := hex
    have hw : waitStage tp.W k ≤ stage r₁ := by
      rcases hk with rfl | rfl | rfl | rfl <;> (unfold stageArrivals at hr₁; simp only [waitStage]; split_ifs at hr₁ <;> omega)
    exact inv_all_arrived_of_roundWaited inv hk hw
  · have hle : ∀ r' : Fin tp.W, stageArrivals tp.W (stage r') ≤ k := fun r' =>
      Nat.le_of_not_lt (fun hlt => hex ⟨r', hlt⟩)
    intro s'
    have heq := all_eq_of_sum_ge (fun r' => stageArrivals tp.W (stage r')) hle hsum s'
    rcases hk with rfl | rfl | rfl | rfl <;> (unfold stageArrivals at heq; simp only [arriveStage]; split_ifs at heq <;> omega)

private theorem inv_no_pending_when_all_between {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (h1 : ∀ r : Fin tp.W, 2 * tp.W + 2 ≤ stage r)
    (h2 : ∀ r : Fin tp.W, stage r ≤ 2 * tp.W + 8 ∨ 4 * tp.W + 10 ≤ stage r) :
    s.pending = [] := by
  cases hp : s.pending with
  | nil => rfl
  | cons o os =>
    rcases inv.pendingValid o (by rw [hp]; exact List.mem_cons_self) with
      ⟨r, _, _, _, _, _, _, _, _, hle, _⟩ | ⟨r, _, _, _, _, _, _, _, _, _, hge, hle, _, _⟩
    · have := h1 r; omega
    · have := h2 r; omega

private theorem inv_no_pending_when_all_ge_mid2 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (hall : ∀ r : Fin tp.W, 4 * tp.W + 10 ≤ stage r) : s.pending = [] :=
  inv_no_pending_when_all_between inv (fun r => by have := hall r; omega) (fun r => Or.inr (hall r))

private theorem inv_no_pending_when_all_mid1_and_none_call2 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (h1 : ∀ r : Fin tp.W, 2 * tp.W + 2 ≤ stage r)
    (h2 : ∃ r : Fin tp.W, stage r ≤ 2 * tp.W + 5) : s.pending = [] := by
  cases hp : s.pending with
  | nil => rfl
  | cons o os =>
    rcases inv.pendingValid o (by rw [hp]; exact List.mem_cons_self) with
      ⟨r, _, _, _, _, _, _, _, _, hle, _⟩ | ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hall6⟩
    · have := h1 r; omega
    · obtain ⟨r₀, hr₀⟩ := h2; have := hall6 r₀; omega

private theorem inv_no_call1_pending_when_all_mid1 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (hall : ∀ r : Fin tp.W, 2 * tp.W + 2 ≤ stage r) :
    ∀ o ∈ s.pending, ∃ r d : Fin tp.W, ∃ tw < o.start,
      o.owner = rankAgent r ∧ o.transfer = tp.p2.putTransfer r d ∧
      s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) := by
  intro o ho
  rcases inv.pendingValid o ho with ⟨r, _, _, _, _, _, _, _, _, hle, _⟩ | ⟨r, d, tw, htw, h1, h2, _, _, htwg, _⟩
  · have := hall r; omega
  · exact ⟨r, d, tw, htw, h1, h2, htwg⟩

private theorem inv_not_inFlight_of_pending_nil {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (hnil : s.pending = []) (q : Addr) : ¬ InFlight s.toMachine.trace q := by
  rintro ⟨t, hpos, _⟩
  have hbal := inv.pendingBalance t; rw [hnil] at hbal
  simp only [List.countP_nil, Nat.add_zero] at hbal
  unfold Transfer.pending at hpos; omega

private theorem inv_not_inFlight_of_all_pending_disjoint {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) {q : Addr}
    (hdisj : ∀ o ∈ s.pending, q ∉ o.transfer.dst) : ¬ InFlight s.toMachine.trace q := by
  rintro ⟨t, hpos, hmem⟩
  have hbal := inv.pendingBalance t
  unfold Transfer.pending at hpos
  have hcnt : 0 < s.pending.countP (fun o => o.transfer = t) := by omega
  obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hcnt
  simp only [decide_eq_true_eq] at heq
  exact hdisj o ho (heq ▸ hmem)

private theorem inv_no_trailWait1_before_stage8 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {r : Fin tp.W} (hle : stage r ≤ 2 * tp.W + 7) :
    ∀ (tw : Nat), s.history[tw]? ≠ some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) := by
  intro tw htw
  rcases inv.histShape tw _ htw with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
      ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r', k, hk, h, hst⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
  · cases h
  · cases h
  · cases h
  · cases h
  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
  · have hrr : r' = r := rankAgent_inj (Occurrence.issued.inj h).1.symm
    subst hrr
    have hev := congrArg Emission.event (Occurrence.issued.inj h).2
    simp only [waitEv, Event.wait.injEq] at hev
    have hpos := r'.isLt
    rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst; omega)
  · cases h
  · cases h

private theorem inv_no_call2_deliv_when_stage_le_8 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {r d : Fin tp.W} (hle : stage r ≤ 2 * tp.W + 7) : ¬ Call2Deliv tp s.history r d := by
  rintro ⟨_, _, tw, _, _, htw, _⟩
  exact inv_no_trailWait1_before_stage8 inv hle tw htw

private theorem inv_not_inFlight_send_buf_of_all_mid1 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (q : Addr) (hreg : q.region = "send_buf") : ¬ InFlight s.toMachine.trace q := by
  apply inv_not_inFlight_of_all_pending_disjoint inv
  intro o ho hmem
  rcases inv.pendingValid o ho with ⟨r', d', _, htr, _⟩ | ⟨r', d', _, _, _, htr, _⟩
  all_goals
    rw [htr] at hmem
    simp only [Params.putTransfer, List.mem_map, List.mem_range] at hmem
    obtain ⟨_, _, hq⟩ := hmem
    have := congrArg Addr.region hq; simp [Params.recvCell, recvAddr, hreg] at this

private theorem inv_not_inFlight_input2 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    (q : Addr) (hreg : q.region = "input2") : ¬ InFlight s.toMachine.trace q := by
  apply inv_not_inFlight_of_all_pending_disjoint inv
  intro o ho hmem
  rcases inv.pendingValid o ho with ⟨r', d', _, htr, _⟩ | ⟨r', d', _, _, _, htr, _⟩
  all_goals
    rw [htr] at hmem
    simp only [Params.putTransfer, List.mem_map, List.mem_range] at hmem
    obtain ⟨_, _, hq⟩ := hmem
    have := congrArg Addr.region hq; simp [Params.recvCell, recvAddr, hreg] at this

/-! ## Potential measure -/

private def workMeasure (tp : TwoParams) (stage : Fin tp.W → Nat) (s : Config PC) : Nat :=
  2 * ((List.finRange tp.W).map (fun r => 4 * tp.W + 17 - stage r)).sum + s.pending.length

private theorem workMeasure_stage_succ {tp : TwoParams} {stage : Fin tp.W → Nat} {s u : Config PC}
    {r : Fin tp.W} (hrlt : stage r < 4 * tp.W + 17) (hp : u.pending.length ≤ s.pending.length + 1) :
    workMeasure tp (Function.update stage r (stage r + 1)) u < workMeasure tp stage s := by
  unfold workMeasure
  have hfn : (fun r' => 4 * tp.W + 17 - Function.update stage r (stage r + 1) r') =
      Function.update (fun r' => 4 * tp.W + 17 - stage r') r (4 * tp.W + 17 - (stage r + 1)) := by
    funext r'; by_cases h : r' = r
    · subst h; simp
    · simp [h]
  rw [hfn]
  have := sum_finRange_update (fun r' => 4 * tp.W + 17 - stage r') r (4 * tp.W + 17 - (stage r + 1))
  omega

/-! ## Step preservation helpers (shared across rounds & segments) -/

/-- Lift `histShape` when a new occurrence `o` is appended and `stage` advances at `r` by 1
(without decreasing `stage`, `stageSent1`, `stageSent2`, `stageArrivals`), given a proof for the
newly appended occurrence `o`. -/
private theorem lift_histShape {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {r : Fin tp.W} {o : Occurrence}
    (hnoTw1 : True)
    (hNew :
      (∃ r' : Fin tp.W, o = Occurrence.segment (rankAgent r') ∅ ∅) ∨
      (∃ r' : Fin tp.W, o = Occurrence.segment (rankAgent r') (tp.p1.copyAllReads r') (tp.p1.copyAllWrites r' "output1") ∧
        2 * tp.W + 5 ≤ Function.update stage r (stage r + 1) r' ∧
        ∃ jw < s.history.length, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv tp.W, .noValue⟩)) ∨
      (∃ r' : Fin tp.W, o = Occurrence.segment (rankAgent r') (tp.p2.stageSendReads r' "input2") (tp.p2.stageSendWrites r') ∧
        2 * tp.W + 9 ≤ Function.update stage r (stage r + 1) r' ∧
        ∃ jw < s.history.length, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩)) ∨
      (∃ r' : Fin tp.W, o = Occurrence.segment (rankAgent r') (tp.p2.copyAllReads r') (tp.p2.copyAllWrites r' "output2") ∧
        4 * tp.W + 13 ≤ Function.update stage r (stage r + 1) r' ∧
        ∃ jw < s.history.length, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (3 * tp.W), .noValue⟩)) ∨
      (∃ r' d' : Fin tp.W, o = Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p1.putTransfer r' d'), .noValue⟩ ∧
        d'.val < stageSent1 tp.W (Function.update stage r (stage r + 1) r') ∧
        ¬ (∃ tw < s.history.length, (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩))) ∨
      (∃ r' d' : Fin tp.W, o = Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p2.putTransfer r' d'), .noValue⟩ ∧
        d'.val < stageSent2 tp.W (Function.update stage r (stage r + 1) r') ∧
        ∃ js < s.history.length, (s.history ++ [o])[js]? = some (Occurrence.segment (rankAgent r') (tp.p2.stageSendReads r' "input2") (tp.p2.stageSendWrites r'))) ∨
      (∃ r' : Fin tp.W, o = Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩ ∧
        1 ≤ stageArrivals tp.W (Function.update stage r (stage r + 1) r')) ∨
      (∃ (r' : Fin tp.W) (k : Nat), (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) ∧
        o = Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (k * tp.W), .noValue⟩ ∧
        waitStage tp.W k ≤ Function.update stage r (stage r + 1) r')) :
    ∀ (i : Nat) (x : Occurrence), (s.history ++ [o])[i]? = some x →
      (∃ r' : Fin tp.W, x = Occurrence.segment (rankAgent r') ∅ ∅) ∨
      (∃ r' : Fin tp.W, x = Occurrence.segment (rankAgent r') (tp.p1.copyAllReads r') (tp.p1.copyAllWrites r' "output1") ∧
        2 * tp.W + 5 ≤ Function.update stage r (stage r + 1) r' ∧
        ∃ jw < i, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv tp.W, .noValue⟩)) ∨
      (∃ r' : Fin tp.W, x = Occurrence.segment (rankAgent r') (tp.p2.stageSendReads r' "input2") (tp.p2.stageSendWrites r') ∧
        2 * tp.W + 9 ≤ Function.update stage r (stage r + 1) r' ∧
        ∃ jw < i, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩)) ∨
      (∃ r' : Fin tp.W, x = Occurrence.segment (rankAgent r') (tp.p2.copyAllReads r') (tp.p2.copyAllWrites r' "output2") ∧
        4 * tp.W + 13 ≤ Function.update stage r (stage r + 1) r' ∧
        ∃ jw < i, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (3 * tp.W), .noValue⟩)) ∨
      (∃ r' d' : Fin tp.W, x = Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p1.putTransfer r' d'), .noValue⟩ ∧
        d'.val < stageSent1 tp.W (Function.update stage r (stage r + 1) r') ∧
        ¬ (∃ tw < i, (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩))) ∨
      (∃ r' d' : Fin tp.W, x = Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p2.putTransfer r' d'), .noValue⟩ ∧
        d'.val < stageSent2 tp.W (Function.update stage r (stage r + 1) r') ∧
        ∃ js < i, (s.history ++ [o])[js]? = some (Occurrence.segment (rankAgent r') (tp.p2.stageSendReads r' "input2") (tp.p2.stageSendWrites r'))) ∨
      (∃ r' : Fin tp.W, x = Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩ ∧
        1 ≤ stageArrivals tp.W (Function.update stage r (stage r + 1) r')) ∨
      (∃ (r' : Fin tp.W) (k : Nat), (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) ∧
        x = Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (k * tp.W), .noValue⟩ ∧
        waitStage tp.W k ≤ Function.update stage r (stage r + 1) r') ∨
      (∃ (r' d' : Fin tp.W) (st : Nat), st < i ∧
        x = Occurrence.delivered (rankAgent r') (tp.p1.putTransfer r' d') st ∧
        d'.val < stageSent1 tp.W (Function.update stage r (stage r + 1) r') ∧
        (s.history ++ [o])[st]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p1.putTransfer r' d'), .noValue⟩) ∧
        ¬ (∃ tw < st, (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩))) ∨
      (∃ (r' d' : Fin tp.W) (st tw : Nat), tw < st ∧ st < i ∧
        x = Occurrence.delivered (rankAgent r') (tp.p2.putTransfer r' d') st ∧
        d'.val < stageSent2 tp.W (Function.update stage r (stage r + 1) r') ∧
        (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩) ∧
        (s.history ++ [o])[st]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p2.putTransfer r' d'), .noValue⟩) ∧
        ∃ js < st, (s.history ++ [o])[js]? = some (Occurrence.segment (rankAgent r') (tp.p2.stageSendReads r' "input2") (tp.p2.stageSendWrites r'))) := by
  let _ := hnoTw1
  have hmonoSt : ∀ r', stage r' ≤ Function.update stage r (stage r + 1) r' := fun r' => by
    by_cases h : r' = r
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hmonoS1 : ∀ r', stageSent1 tp.W (stage r') ≤ stageSent1 tp.W (Function.update stage r (stage r + 1) r') := fun r' => by
    have := hmonoSt r'; unfold stageSent1; omega
  have hmonoS2 : ∀ r', stageSent2 tp.W (stage r') ≤ stageSent2 tp.W (Function.update stage r (stage r + 1) r') := fun r' => by
    have := hmonoSt r'; unfold stageSent2; split_ifs <;> omega
  have hmonoArr : ∀ r', stageArrivals tp.W (stage r') ≤ stageArrivals tp.W (Function.update stage r (stage r + 1) r') := fun r' => by
    have := hmonoSt r'; unfold stageArrivals; split_ifs <;> omega
  intro i x hi
  rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, rfl⟩
  · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw, hjw, hget⟩ |
      ⟨r', hx, hst, jw, hjw, hget⟩ | ⟨r', hx, hst, jw, hjw, hget⟩ |
      ⟨r', d', hx, hd', hnot⟩ | ⟨r', d', hx, hd', js, hjs, hget⟩ |
      ⟨r', hx, harr⟩ | ⟨r', k, hk, hx, hst⟩ |
      ⟨r', d', st, hsti, hx, hd', hstget, hnot⟩ |
      ⟨r', d', st, tw, htws, hsti, hx, hd', htwget, hstget, js, hjs, hjsget⟩
    · exact Or.inl h1
    · exact Or.inr (Or.inl ⟨r', hx, Nat.le_trans hst (hmonoSt r'), jw, hjw, hist_getElem?_append_left hget⟩)
    · exact Or.inr (Or.inr (Or.inl ⟨r', hx, Nat.le_trans hst (hmonoSt r'), jw, hjw, hist_getElem?_append_left hget⟩))
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, Nat.le_trans hst (hmonoSt r'), jw, hjw, hist_getElem?_append_left hget⟩)))
    · refine inr2 (inr2 (Or.inl ⟨r', d', hx, lt_of_lt_of_le hd' (hmonoS1 r'), ?_⟩))
      rintro ⟨tw, htwi, htw⟩
      rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
      · exact hnot ⟨tw, htwi, htw'⟩
      · omega
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', d', hx, lt_of_lt_of_le hd' (hmonoS2 r'), js, hjs, hist_getElem?_append_left hget⟩)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, Nat.le_trans harr (hmonoArr r')⟩))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, hx, Nat.le_trans hst (hmonoSt r')⟩)))))))
    · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
        ⟨r', d', st, hsti, hx, lt_of_lt_of_le hd' (hmonoS1 r'), hist_getElem?_append_left hstget, ?_⟩))))))))
      rintro ⟨tw, htws, htw⟩
      rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
      · exact hnot ⟨tw, htws, htw'⟩
      · omega
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
        ⟨r', d', st, tw, htws, hsti, hx, lt_of_lt_of_le hd' (hmonoS2 r'),
          hist_getElem?_append_left htwget, hist_getElem?_append_left hstget,
          js, hjs, hist_getElem?_append_left hjsget⟩))))))))
  · rcases hNew with h | h | h | h | h | h | h | h
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
    · exact inr2 (inr2 (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h)))))))

/-- Lift `roundArrived` across appending a non-new-round occurrence (or when `arriveStage k ≤ stage r`
already held for all updated ranks). -/
private theorem lift_roundArrived_old {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {r : Fin tp.W} {o : Occurrence} {k : Nat} (hk : k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4)
    {r' : Fin tp.W} (hr' : arriveStage tp.W k ≤ stage r') :
    ∃ ra : Nat, (s.history ++ [o])[ra]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩) ∧
      histArrivals ((s.history ++ [o]).take (ra + 1)) (rankAgent r') = k ∧
      (k = 1 → ∀ d : Fin tp.W, ∃ idel st, st < idel ∧ idel < ra ∧
        (s.history ++ [o])[st]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p1.putTransfer r' d), .noValue⟩) ∧
        (s.history ++ [o])[idel]? = some (Occurrence.delivered (rankAgent r') (tp.p1.putTransfer r' d) st) ∧
        ¬ (∃ tw < st, (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩))) ∧
      (k = 2 → ∃ jc < ra,
        (s.history ++ [o])[jc]? = some (Occurrence.segment (rankAgent r') (tp.p1.copyAllReads r') (tp.p1.copyAllWrites r' "output1"))) ∧
      (k = 3 → ∀ d : Fin tp.W, ∃ idel st tw, tw < st ∧ st < idel ∧ idel < ra ∧
        (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩) ∧
        (s.history ++ [o])[st]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p2.putTransfer r' d), .noValue⟩) ∧
        (s.history ++ [o])[idel]? = some (Occurrence.delivered (rankAgent r') (tp.p2.putTransfer r' d) st)) := by
  let _ := r
  obtain ⟨ra, hra, ha, h1, h2, h3⟩ := inv.roundArrived k hk r' hr'
  have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
  refine ⟨ra, hist_getElem?_append_left hra, by rw [hist_take_append_left (by omega)]; exact ha, ?_, ?_, ?_⟩
  · intro hk1 d
    obtain ⟨idel, st, hsti, hira, hst, hdel, hnot⟩ := h1 hk1 d
    refine ⟨idel, st, hsti, hira, hist_getElem?_append_left hst, hist_getElem?_append_left hdel, ?_⟩
    rintro ⟨tw, htws, htw⟩
    rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
    · exact hnot ⟨tw, htws, htw'⟩
    · omega
  · intro hk2
    obtain ⟨jc, hjc, hget⟩ := h2 hk2
    exact ⟨jc, hjc, hist_getElem?_append_left hget⟩
  · intro hk3 d
    obtain ⟨idel, st, tw, htws, hsti, hira, htw, hst, hdel⟩ := h3 hk3 d
    exact ⟨idel, st, tw, htws, hsti, hira,
      hist_getElem?_append_left htw, hist_getElem?_append_left hst, hist_getElem?_append_left hdel⟩

/-- Lift `roundWaited` for a rank that already had `waitStage tp.W k ≤ stage r'`. -/
private theorem lift_roundWaited_old {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {o : Occurrence} {k : Nat} (hk : k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4)
    {r' : Fin tp.W} (hr' : waitStage tp.W k ≤ stage r') :
    ∃ jw : Nat, (s.history ++ [o])[jw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (k * tp.W), .noValue⟩) ∧
      histArrivals ((s.history ++ [o]).take jw) (rankAgent r') = k ∧
      ∀ s' : Fin tp.W, ∃ ra < jw,
        (s.history ++ [o])[ra]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', arriveEv, .noValue⟩) ∧
        histArrivals ((s.history ++ [o]).take (ra + 1)) (rankAgent s') = k ∧
        k ≤ histArrivals ((s.history ++ [o]).take jw) (rankAgent s') := by
  obtain ⟨jw, hjw, hself, hall⟩ := inv.roundWaited k hk r' hr'
  have hjwlt : jw < s.history.length := (List.getElem?_eq_some_iff.mp hjw).1
  refine ⟨jw, hist_getElem?_append_left hjw, by rw [hist_take_append_left (by omega)]; exact hself, fun s' => ?_⟩
  obtain ⟨ra, hraj, hra, ha1, ha2⟩ := hall s'
  exact ⟨ra, hraj, hist_getElem?_append_left hra,
    by rw [hist_take_append_left (by omega)]; exact ha1,
    by rw [hist_take_append_left (by omega)]; exact ha2⟩

/-- Lift `deliv1Unique` and `deliv2Unique` when a non-delivery occurrence is appended. -/
private theorem lift_deliv1Unique_nonDeliv {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) {o : Occurrence}
    (hnd : ∀ a t st, o ≠ .delivered a t st) :
    ∀ (i j : Nat) (r d : Fin tp.W) (st₁ st₂ : Nat), 0 < tp.count1 r d →
      (s.history ++ [o])[i]? = some (Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st₁) →
      ¬ (∃ tw < st₁, (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
      (s.history ++ [o])[j]? = some (Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st₂) →
      ¬ (∃ tw < st₂, (s.history ++ [o])[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
      i = j := by
  intro i j r d st₁ st₂ hpos hi hnot₁ hj hnot₂
  rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
  · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
    · exact inv.deliv1Unique i j r d st₁ st₂ hpos hi'
        (fun ⟨tw, h1, h2⟩ => hnot₁ ⟨tw, h1, hist_getElem?_append_left h2⟩) hj'
        (fun ⟨tw, h1, h2⟩ => hnot₂ ⟨tw, h1, hist_getElem?_append_left h2⟩)
    · exact False.elim (hnd _ _ _ heq.symm)
  · exact False.elim (hnd _ _ _ heq.symm)

private theorem lift_deliv2Unique_nonDeliv {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) {o : Occurrence}
    (hnd : ∀ a t st, o ≠ .delivered a t st) :
    ∀ (i j : Nat) (r d : Fin tp.W) (st₁ st₂ tw₁ tw₂ : Nat), 0 < tp.count2 r d →
      tw₁ < st₁ → (s.history ++ [o])[tw₁]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) →
      (s.history ++ [o])[i]? = some (Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st₁) →
      tw₂ < st₂ → (s.history ++ [o])[tw₂]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) →
      (s.history ++ [o])[j]? = some (Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st₂) →
      i = j := by
  intro i j r d st₁ st₂ tw₁ tw₂ hpos h1 htw₁ hi h2 htw₂ hj
  rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨_, heq⟩
  · rcases hist_getElem?_append_cases hj with ⟨hjlt, hj'⟩ | ⟨_, heq⟩
    · have hst1lt : st₁ < s.history.length := by
        rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
          ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
          ⟨_, _, st', hlt', h, _⟩ | ⟨_, _, st', _, _, hlt', h, _⟩
        all_goals try cases h
        · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hilt
        · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hilt
      have hst2lt : st₂ < s.history.length := by
        rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
          ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
          ⟨_, _, st', hlt', h, _⟩ | ⟨_, _, st', _, _, hlt', h, _⟩
        all_goals try cases h
        · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hjlt
        · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hjlt
      rcases hist_getElem?_append_cases htw₁ with ⟨_, htw₁'⟩ | ⟨rfl, _⟩
      · rcases hist_getElem?_append_cases htw₂ with ⟨_, htw₂'⟩ | ⟨rfl, _⟩
        · exact inv.deliv2Unique i j r d st₁ st₂ tw₁ tw₂ hpos h1 htw₁' hi' h2 htw₂' hj'
        · omega
      · omega
    · exact False.elim (hnd _ _ _ heq.symm)
  · exact False.elim (hnd _ _ _ heq.symm)

private theorem lift_pendingValid_append_nonDeliv {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s)
    {r : Fin tp.W} {oNew : Occurrence}
    (hnd : ∀ a t st, oNew ≠ .delivered a t st)
    (h1stay : ∀ o ∈ s.pending, ∀ r', o.owner = rankAgent r' → stage r' ≤ 2 * tp.W + 1 → Function.update stage r (stage r + 1) r' ≤ 2 * tp.W + 1)
    (h2stay : ∀ o ∈ s.pending, ∀ r', o.owner = rankAgent r' → 2 * tp.W + 9 ≤ stage r' → stage r' ≤ 4 * tp.W + 9 →
      2 * tp.W + 9 ≤ Function.update stage r (stage r + 1) r' ∧ Function.update stage r (stage r + 1) r' ≤ 4 * tp.W + 9) :
    ∀ o ∈ s.pending,
      (∃ r' d' : Fin tp.W,
        o.owner = rankAgent r' ∧ o.transfer = tp.p1.putTransfer r' d' ∧ o.values = none ∧
        o.start < (s.history ++ [oNew]).length ∧
        (s.history ++ [oNew])[o.start]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p1.putTransfer r' d'), .noValue⟩) ∧
        ¬ (∃ tw < o.start, (s.history ++ [oNew])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩)) ∧
        d'.val < stageSent1 tp.W (Function.update stage r (stage r + 1) r') ∧ Function.update stage r (stage r + 1) r' ≤ 2 * tp.W + 1 ∧
        (0 < tp.count1 r' d' → ¬ Call1Deliv tp (s.history ++ [oNew]) r' d')) ∨
      (∃ r' d' : Fin tp.W, ∃ tw < o.start,
        o.owner = rankAgent r' ∧ o.transfer = tp.p2.putTransfer r' d' ∧ o.values = none ∧
        o.start < (s.history ++ [oNew]).length ∧
        (s.history ++ [oNew])[tw]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', waitEv (2 * tp.W), .noValue⟩) ∧
        (s.history ++ [oNew])[o.start]? = some (Occurrence.issued (rankAgent r') ⟨rankAgent r', .initiate (tp.p2.putTransfer r' d'), .noValue⟩) ∧
        d'.val < stageSent2 tp.W (Function.update stage r (stage r + 1) r') ∧
        2 * tp.W + 9 ≤ Function.update stage r (stage r + 1) r' ∧ Function.update stage r (stage r + 1) r' ≤ 4 * tp.W + 9 ∧
        (0 < tp.count2 r' d' → ¬ Call2Deliv tp (s.history ++ [oNew]) r' d') ∧
        (∀ r'' : Fin tp.W, 2 * tp.W + 6 ≤ Function.update stage r (stage r + 1) r'')) := by
  have hmonoSt : ∀ r', stage r' ≤ Function.update stage r (stage r + 1) r' := fun r' => by
    by_cases h : r' = r
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  intro o ho
  rcases inv.pendingValid o ho with
    ⟨r', d', h1, h2, h3, h4, h5, hnot, h6, h7, h8⟩ |
    ⟨r', d', tw, htws, h1, h2, h3, h4, htwg, h5, h6, hge9, hle9, h8, hall6⟩
  · refine Or.inl ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, ?_, h1stay o ho r' h1 h7, ?_⟩
    · rintro ⟨tw, htws, htw⟩
      rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
      · exact hnot ⟨tw, htws, htw'⟩
      · omega
    · have := hmonoSt r'; unfold stageSent1 at h6 ⊢; omega
    · intro hpos; rw [call1Deliv_append_nonDeliv hnd]; exact h8 hpos
  · refine Or.inr ⟨r', d', tw, htws, h1, h2, h3, by simp; omega,
      hist_getElem?_append_left htwg, hist_getElem?_append_left h5, ?_,
      (h2stay o ho r' h1 hge9 hle9).1, (h2stay o ho r' h1 hge9 hle9).2, ?_,
      fun r'' => Nat.le_trans (hall6 r'') (hmonoSt r'')⟩
    · have := hmonoSt r'; unfold stageSent2 at h6 ⊢; split_ifs at h6 ⊢ <;> omega
    · intro hpos; rw [call2Deliv_append_nonDeliv hnd]; exact h8 hpos

private theorem lift_pendingNonemptyNodup1 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) {oNew : Occurrence} :
    ∀ o₁ ∈ s.pending, ∀ o₂ ∈ s.pending, ∀ r d : Fin tp.W, 0 < tp.count1 r d →
      o₁.owner = rankAgent r → o₁.transfer = tp.p1.putTransfer r d →
      ¬ (∃ tw < o₁.start, (s.history ++ [oNew])[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
      o₂.owner = rankAgent r → o₂.transfer = tp.p1.putTransfer r d →
      ¬ (∃ tw < o₂.start, (s.history ++ [oNew])[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
      o₁ = o₂ := by
  intro o₁ ho₁ o₂ ho₂ r d hpos h1 h2 hnot1 h3 h4 hnot2
  exact inv.pendingNonemptyNodup1 o₁ ho₁ o₂ ho₂ r d hpos h1 h2
    (fun ⟨tw, hlt, htw⟩ => hnot1 ⟨tw, hlt, hist_getElem?_append_left htw⟩) h3 h4
    (fun ⟨tw, hlt, htw⟩ => hnot2 ⟨tw, hlt, hist_getElem?_append_left htw⟩)

private theorem lift_pendingNonemptyNodup2 {tp : TwoParams} {init : DistState}
    {stage : Fin tp.W → Nat} {s : Config PC} (inv : StateInv tp init stage s) {oNew : Occurrence} :
    ∀ o₁ ∈ s.pending, ∀ o₂ ∈ s.pending, ∀ r d : Fin tp.W, 0 < tp.count2 r d →
      o₁.owner = rankAgent r → o₁.transfer = tp.p2.putTransfer r d →
      (∃ tw < o₁.start, (s.history ++ [oNew])[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
      o₂.owner = rankAgent r → o₂.transfer = tp.p2.putTransfer r d →
      (∃ tw < o₂.start, (s.history ++ [oNew])[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) →
      o₁ = o₂ := by
  intro o₁ ho₁ o₂ ho₂ r d hpos h1 h2 ⟨tw₁, hlt1, htw1⟩ h3 h4 ⟨tw₂, hlt2, htw2⟩
  have hst1 : o₁.start < s.history.length := by
    rcases inv.pendingValid o₁ ho₁ with ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, _, h, _⟩ <;> exact h
  have hst2 : o₂.start < s.history.length := by
    rcases inv.pendingValid o₂ ho₂ with ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, _, h, _⟩ <;> exact h
  rcases hist_getElem?_append_cases htw1 with ⟨_, htw1'⟩ | ⟨rfl, _⟩
  · rcases hist_getElem?_append_cases htw2 with ⟨_, htw2'⟩ | ⟨rfl, _⟩
    · exact inv.pendingNonemptyNodup2 o₁ ho₁ o₂ ho₂ r d hpos h1 h2 ⟨tw₁, hlt1, htw1'⟩ h3 h4 ⟨tw₂, hlt2, htw2'⟩
    · omega
  · omega

/-! ## Step preservation of `StateInv` (with strict decrease of `workMeasure`) -/

set_option maxHeartbeats 2500000 in
private theorem inv_step {tp : TwoParams} (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) {w : CellWrites} {init : DistState}
    {stage : Fin tp.W → Nat} {s u : Config PC} {c : Choice}
    (inv : StateInv tp init stage s) (st : step (launch tp w) s c u) :
    ∃ stage', StateInv tp init stage' u ∧ workMeasure tp stage' u < workMeasure tp stage s := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have hmem : a ∈ participants tp.W := by
      by_contra hnot; rw [inv.pcOther a hnot] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
    rw [inv.pcRank r] at atPC
    have hprog := launch_program_rank tp w r
    rw [hprog] at code
    have hcases := cursorOfStage_ready_cases atPC
    have hrlt : stage r < 4 * tp.W + 17 := by
      rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ |
        ⟨h1, h2, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega
    -- Split into the 4 segment kinds: `copy1`, `stage2` (`send2 0`), `copy2`, and `idle`.
    by_cases hcopy1 : stage r = 2 * tp.W + 4
    · -- Segment 1: `copy1` (`2*W + 4 -> 2*W + 5`)
      have hpc : pc = .copy1 := by
        rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, rfl⟩ | ⟨h1, _⟩ |
          ⟨h1, _, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> try omega
        rfl
      subst hpc
      have hseg : seg = tp.p1.copyAllSeg r "output1" := code
      subst hseg
      simp only [Params.copyAllSeg, Option.some.injEq] at success; subst success
      have hsucc : stage r + 1 = 2 * tp.W + 5 := by omega
      obtain ⟨jw, hjw, _, _⟩ := inv.roundWaited 1 (Or.inl rfl) r (by simp [waitStage]; omega)
      have hjwlt : jw < s.history.length := (List.getElem?_eq_some_iff.mp hjw).1
      have hallMid1 := inv_all_arrived_of_roundWaited inv (Or.inl rfl) (r := r) (by simp [waitStage]; omega)
      have hcur : ((launch tp w).program (rankAgent r)).next .copy1 s.mem =
          .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait1) := by rw [hprog]; rfl
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
          pcRank := fun r' => by
            dsimp only; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hcur, hsucc, cursorOfStage_eval_mid1 (k := 5) (by omega)]; rfl
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := lift_histShape inv trivial
            (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self]; omega, jw, hjwlt, by simpa using hist_getElem?_append_left hjw⟩))
          copy1Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
              · exact inv.copy1Unique i j r' hneW hi' hj'
              · have hrr : r' = r := rankAgent_inj (Occurrence.segment.inj heqJ).1
                subst hrr
                rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨r'', h, hst, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                  ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                all_goals try cases h
                · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj h).2.2] at hq; cases hq
                · have hr2 : r'' = r' := rankAgent_inj (Occurrence.segment.inj h).1.symm; subst hr2; omega
                · obtain ⟨q, hq⟩ := hneW
                  have hq2 : q ∈ tp.p2.stageSendWrites _ := (Occurrence.segment.inj h).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
                · obtain ⟨q, hq⟩ := hneW
                  have hq2 : q ∈ tp.p2.copyAllWrites _ "output2" := (Occurrence.segment.inj h).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
              · have hrr : r' = r := rankAgent_inj (Occurrence.segment.inj heqI).1
                subst hrr
                rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨r'', h, hst, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                  ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                all_goals try cases h
                · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj h).2.2] at hq; cases hq
                · have hr2 : r'' = r' := rankAgent_inj (Occurrence.segment.inj h).1.symm; subst hr2; omega
                · obtain ⟨q, hq⟩ := hneW
                  have hq2 : q ∈ tp.p2.stageSendWrites _ := (Occurrence.segment.inj h).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
                · obtain ⟨q, hq⟩ := hneW
                  have hq2 : q ∈ tp.p2.copyAllWrites _ "output2" := (Occurrence.segment.inj h).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
              · rfl
          stage2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.stage2Unique i j r' hneW hi' hj'
              · obtain ⟨q, hq⟩ := hneW
                dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p1.copyAllWrites r "output1" := (Occurrence.segment.inj hbad).2.2 ▸ hq
                obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
            · obtain ⟨q, hq⟩ := hneW
              dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p1.copyAllWrites r "output1" := (Occurrence.segment.inj hbad).2.2 ▸ hq
              obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
              have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
          copy2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy2Unique i j r' hneW hi' hj'
              · obtain ⟨q, hq⟩ := hneW
                dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p1.copyAllWrites r "output1" := (Occurrence.segment.inj hbad).2.2 ▸ hq
                obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
            · obtain ⟨q, hq⟩ := hneW
              dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p1.copyAllWrites r "output1" := (Occurrence.segment.inj hbad).2.2 ▸ hq
              obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
              have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
          waitUnique := fun i j r' k hk hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.waitUnique i j r' k hk hi' hj'
              · cases hbad
            · cases hbad
          deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
          deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
          pendingValid := lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
            (fun _ _ r' _ h7 => by by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h]; exact h7)])
            (fun _ _ r' _ hge hle => by by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h]; exact ⟨hge, hle⟩)])
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
          pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
          pendingBalance := fun t => by
            rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, inv.pendingBalance t]
          sent1Accounted := fun r' d' hd' => by
            have hlt : d'.val < stageSent1 tp.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1] at hd' ⊢; omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sent1Accounted r' d' hlt with ⟨o, ho, h1, h2, hnot⟩ | hdel
            · refine Or.inl ⟨o, ho, h1, h2, fun ⟨tw, htws, htw⟩ => ?_⟩
              rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
              · exact hnot ⟨tw, htws, htw'⟩
              · cases hbad
            · exact Or.inr (call1Deliv_append hdel)
          sent2Accounted := fun r' d' hd' => by
            have hlt : d'.val < stageSent2 tp.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd'; split_ifs at hd' <;> omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sent2Accounted r' d' hlt with ⟨o, ho, h1, h2, tw, htws, htw⟩ | hdel
            · exact Or.inl ⟨o, ho, h1, h2, tw, htws, hist_getElem?_append_left htw⟩
            · exact Or.inr (call2Deliv_append hdel)
          stage2Witness := fun r' hr' => by
            have hr'' : 2 * tp.W + 9 ≤ stage r' := by
              by_cases h : r' = r <;> [subst h; skip]
              · rw [Function.update_self, hsucc] at hr'; omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''
            exact ⟨js, hist_getElem?_append_left hjs⟩
          copy1Witness := fun r' hr' => by
            by_cases h : r' = r
            · subst h; exact ⟨s.history.length, by simp [Params.copyAllSeg]⟩
            · rw [Function.update_of_ne h] at hr'
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr'
              exact ⟨jc, hist_getElem?_append_left hjc⟩
          roundArrived := fun k hk r' hr' => by
            have hr'' : arriveStage tp.W k ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hr'
                rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
              · rw [Function.update_of_ne h] at hr'; exact hr'
            exact lift_roundArrived_old inv (r := r) hk hr''
          roundWaited := fun k hk r' hr' => by
            have hr'' : waitStage tp.W k ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hr'
                rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
              · rw [Function.update_of_ne h] at hr'; exact hr'
            exact lift_roundWaited_old inv hk hr''
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun _ h => by simp [Occurrence.event?] at h), inv.arrivalsCount r']
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
            · rw [Function.update_of_ne h]
          barCount := by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_none, List.append_nil, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
            · rw [Function.update_of_ne h]
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil]
            exact inv.rosterOk w'
          memSend := fun r' off hoff => by
            have hnot : sendAddr r' off ∉ tp.p1.copyAllWrites r "output1" := by
              rintro ⟨_, _, _, _, _, heq⟩; have := congrArg Addr.region heq; simp [sendAddr, regAddr] at this
            rw [tp.p1.copyAllState_cell_frame width r plainRegion_output1 s.mem hnot, inv.memSend r' off hoff]
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]
              have h1 : ¬ 2 * tp.W + 9 ≤ 2 * tp.W + 5 := by omega
              have h2 : ¬ 2 * tp.W + 9 ≤ stage r' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memRecv := fun s' d' k hk => by
            rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
            have hnot : recvAddr d' (s'.val * tp.M * tp.H + k) ∉ tp.p1.copyAllWrites r "output1" := by
              rintro ⟨_, _, _, _, _, heq⟩; have := congrArg Addr.region heq; simp [recvAddr, regAddr] at this
            rw [tp.p1.copyAllState_cell_frame width r plainRegion_output1 s.mem hnot]
            exact inv.memRecv s' d' k hk
          memOut1 := fun d' s' i hi j hj => by
            by_cases hd : d' = r
            · subst hd
              rw [Function.update_self, hsucc, if_pos (Nat.le_refl _)]
              rw [tp.p1.copyAllState_cell_hit width d' plainRegion_output1 s.mem s' i hi j hj]
              have hk : i * tp.H + j < tp.count1 s' d' * tp.H :=
                lt_of_lt_of_le (show i * tp.H + j < (i + 1) * tp.H by rw [Nat.succ_mul]; omega)
                  (Nat.mul_le_mul_right tp.H hi)
              have hcellEq : recvAddr d' ((s'.val * tp.M + i) * tp.H + j) =
                  recvAddr d' (s'.val * tp.M * tp.H + (i * tp.H + j)) := by
                congr 1; rw [Nat.add_mul, Nat.add_assoc]
              rw [hcellEq, inv.memRecv s' d' (i * tp.H + j) (Or.inl hk)]
              -- Nobody has entered Call 2 yet because `stage r = 2*W+4 ≤ 2*W+5`!
              have hnoC2 : ¬ Call2Deliv tp s.history s' d' := by
                rintro ⟨i2, st2, tw2, htws2, hsti2, htw2, hi2⟩
                have h2lt : i2 < s.history.length := (List.getElem?_eq_some_iff.mp hi2).1
                have htw2lt : tw2 < s.history.length := by omega
                have hst2_ge8 : 2 * tp.W + 8 ≤ stage s' := by
                  rcases inv.histShape tw2 _ htw2 with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = s' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev
                    have hpos := r''.isLt
                    rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
                have hall2 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inl rfl)) (r := s') (by simp [waitStage]; omega)
                have := hall2 d'; simp [arriveStage] at this; omega
              have hC1 : Call1Deliv tp s.history s' d' := by
                obtain ⟨_, _, _, h1, _, _⟩ := inv.roundArrived 1 (Or.inl rfl) s' (hallMid1 s')
                obtain ⟨idel, st', hsti, _, _, hdel, hnot⟩ := h1 rfl d'
                exact ⟨idel, st', hsti, hdel, hnot⟩
              simp [hnoC2, hk, hC1]
            · rw [Function.update_of_ne hd]
              have hnot : regAddr d' "output1" ((tp.p1.recvOffset d' s' + i) * tp.H + j) ∉ tp.p1.copyAllWrites r "output1" := by
                rintro ⟨_, _, _, _, _, heq⟩; exact hd (Fin.ext (Space.global.inj (congrArg Addr.space heq)))
              rw [tp.p1.copyAllState_cell_frame width r plainRegion_output1 s.mem hnot]
              exact inv.memOut1 d' s' i hi j hj
          memOut2 := fun d' s' i hi j hj => by
            have hnot : regAddr d' "output2" ((tp.p2.recvOffset d' s' + i) * tp.H + j) ∉ tp.p1.copyAllWrites r "output1" := by
              rintro ⟨_, _, _, _, _, heq⟩; have := congrArg Addr.region heq; simp [regAddr] at this
            rw [tp.p1.copyAllState_cell_frame width r plainRegion_output1 s.mem hnot, inv.memOut2 d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self, hsucc]
              have h1 : ¬ 4 * tp.W + 13 ≤ 2 * tp.W + 5 := by omega
              have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := fun q hns hnr1 hnr2 hno1 hno2 => by
            have hnot : q ∉ tp.p1.copyAllWrites r "output1" := by
              rintro ⟨s', i', hi', j', hj', rfl⟩; exact hno1 r s' i' hi' j' hj' rfl
            rw [tp.p1.copyAllState_cell_frame width r plainRegion_output1 s.mem hnot]
            exact inv.memFrame q hns hnr1 hnr2 hno1 hno2 }
    · by_cases hstage2 : stage r = 2 * tp.W + 8
      · -- Segment 2: `stageSendSeg` at `send2 0` (`2*W + 8 -> 2*W + 9`)
        have hpc : pc = .send2 0 := by
          have := r.isLt
          rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ |
            ⟨h1, h2, _, hpc'⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> try omega
          rw [hstage2] at hpc'; simpa using hpc'
        subst hpc
        have hseg : seg = tp.p2.stageSendSeg r "input2" := code
        subst hseg
        simp only [Params.stageSendSeg, Option.some.injEq] at success; subst success
        have hsucc : stage r + 1 = 2 * tp.W + 9 := by omega
        obtain ⟨jw, hjw, _, _⟩ := inv.roundWaited 2 (Or.inr (Or.inl rfl)) r (by simp [waitStage]; omega)
        have hjwlt : jw < s.history.length := (List.getElem?_eq_some_iff.mp hjw).1
        have hWpos : 0 < tp.W := r.pos
        have hcur : ((launch tp w).program (rankAgent r)).next (.send2 0) s.mem =
            .emitGroup ⟨rankAgent r, .initiate (tp.p2.putTransfer r ⟨0, hWpos⟩), .noValue⟩ []
              (fun _ => .send2 1) := by rw [hprog]; simp [rankProgram, hWpos]
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hcur, hsucc]
                unfold Next.cursor cursorOfStage
                have hlt2 : 2 * tp.W + 9 < 4 * tp.W + 8 := by omega
                simp only [show ¬ 2 * tp.W + 9 < 2 * tp.W by omega, show ¬ 2 * tp.W + 9 < 2 * tp.W + 8 by omega,
                  ↓reduceDIte, ↓reduceIte, hlt2,
                  show ¬ (2 * tp.W + 9 - (2 * tp.W + 8)) % 2 = 0 by omega,
                  show (2 * tp.W + 9 - (2 * tp.W + 8)) / 2 = 0 by omega]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self]; omega, jw, hjwlt, hist_getElem?_append_left hjw⟩)))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · obtain ⟨q, hq⟩ := hneW
                  dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.stageSendWrites r := (Occurrence.segment.inj hbad).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
              · obtain ⟨q, hq⟩ := hneW
                dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.stageSendWrites r := (Occurrence.segment.inj hbad).2.2 ▸ hq
                obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · have hrr : r' = r := rankAgent_inj (Occurrence.segment.inj heqJ).1; subst hrr
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨r'', h, hst, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj h).2.2] at hq; cases hq
                  · obtain ⟨q, hq⟩ := hneW
                    have hq2 : q ∈ tp.p1.copyAllWrites _ "output1" := (Occurrence.segment.inj h).2.2 ▸ hq
                    obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                    have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, regAddr] at this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.segment.inj h).1.symm; subst hr2; omega
                  · obtain ⟨q, hq⟩ := hneW
                    have hq2 : q ∈ tp.p2.copyAllWrites _ "output2" := (Occurrence.segment.inj h).2.2 ▸ hq
                    obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                    have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, regAddr] at this
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · have hrr : r' = r := rankAgent_inj (Occurrence.segment.inj heqI).1; subst hrr
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨r'', h, hst, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj h).2.2] at hq; cases hq
                  · obtain ⟨q, hq⟩ := hneW
                    have hq2 : q ∈ tp.p1.copyAllWrites _ "output1" := (Occurrence.segment.inj h).2.2 ▸ hq
                    obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                    have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, regAddr] at this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.segment.inj h).1.symm; subst hr2; omega
                  · obtain ⟨q, hq⟩ := hneW
                    have hq2 : q ∈ tp.p2.copyAllWrites _ "output2" := (Occurrence.segment.inj h).2.2 ▸ hq
                    obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                    have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, regAddr] at this
                · rfl
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · obtain ⟨q, hq⟩ := hneW
                  dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.stageSendWrites r := (Occurrence.segment.inj hbad).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
              · obtain ⟨q, hq⟩ := hneW
                dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.stageSendWrites r := (Occurrence.segment.inj hbad).2.2 ▸ hq
                obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · cases hbad
              · cases hbad
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
              (fun _ _ r' _ h7 => by by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h]; exact h7)])
              (fun _ _ r' _ hge hle => by by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h]; exact ⟨hge, hle⟩)])
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, inv.pendingBalance t]
            sent1Accounted := fun r' d' hd' => by
              have hlt : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt with ⟨o, ho, h1, h2, hnot⟩ | hdel
              · refine Or.inl ⟨o, ho, h1, h2, fun ⟨tw, htws, htw⟩ => ?_⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                · exact hnot ⟨tw, htws, htw'⟩
                · cases hbad
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd'; split_ifs at hd' <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt with ⟨o, ho, h1, h2, tw, htws, htw⟩ | hdel
              · exact Or.inl ⟨o, ho, h1, h2, tw, htws, hist_getElem?_append_left htw⟩
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              by_cases h : r' = r
              · subst h; exact ⟨s.history.length, by simp [Params.stageSendSeg]⟩
              · rw [Function.update_of_ne h] at hr'
                obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr'
                exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''
              exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              have hr'' : arriveStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              have hr'' : waitStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_nonBump _ (fun _ h => by simp [Occurrence.event?] at h), inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_none, List.append_nil, inv.barCount]
              apply sum_finRange_eq; intro r'
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil]
              exact inv.rosterOk w'
            memSend := fun r' off hoff => by
              by_cases hr' : r' = r
              · subst hr'
                rw [Function.update_self, hsucc, if_pos (Nat.le_refl _)]
                rw [tp.p2.stageSendState_cell_hit r' plainRegion_input2 s.mem hoff]
                exact inv_mem_input2 inv r' off
              · rw [Function.update_of_ne hr']
                have hnot : sendAddr r' off ∉ tp.p2.stageSendWrites r := by
                  rintro ⟨_, _, heq⟩; exact hr' (Fin.ext (Space.global.inj (congrArg Addr.space heq)))
                rw [tp.p2.stageSendState_cell_frame r "input2" s.mem hnot]
                exact inv.memSend r' off hoff
            memRecv := fun s' d' k hk => by
              rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              have hnot : recvAddr d' (s'.val * tp.M * tp.H + k) ∉ tp.p2.stageSendWrites r := by
                rintro ⟨_, _, heq⟩; have := congrArg Addr.region heq; simp [recvAddr, sendAddr] at this
              rw [tp.p2.stageSendState_cell_frame r "input2" s.mem hnot]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              have hnot : regAddr d' "output1" ((tp.p1.recvOffset d' s' + i) * tp.H + j) ∉ tp.p2.stageSendWrites r := by
                rintro ⟨_, _, heq⟩; have := congrArg Addr.region heq; simp [regAddr, sendAddr] at this
              rw [tp.p2.stageSendState_cell_frame r "input2" s.mem hnot, inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 2 * tp.W + 9 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              have hnot : regAddr d' "output2" ((tp.p2.recvOffset d' s' + i) * tp.H + j) ∉ tp.p2.stageSendWrites r := by
                rintro ⟨_, _, heq⟩; have := congrArg Addr.region heq; simp [regAddr, sendAddr] at this
              rw [tp.p2.stageSendState_cell_frame r "input2" s.mem hnot, inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 2 * tp.W + 9 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := fun q hns hnr1 hnr2 hno1 hno2 => by
              have hnot : q ∉ tp.p2.stageSendWrites r := by
                rintro ⟨off, hoff, rfl⟩; exact hns r off hoff rfl
              rw [tp.p2.stageSendState_cell_frame r "input2" s.mem hnot]
              exact inv.memFrame q hns hnr1 hnr2 hno1 hno2 }
      · by_cases hcopy2 : stage r = 4 * tp.W + 12
        · -- Segment 3: `copy2` (`4*W + 12 -> 4*W + 13`)
          have hpc : pc = .copy2 := by
            rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ |
              ⟨_, h2, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, rfl⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> try omega
            rfl
          subst hpc
          have hseg : seg = tp.p2.copyAllSeg r "output2" := code
          subst hseg
          simp only [Params.copyAllSeg, Option.some.injEq] at success; subst success
          have hsucc : stage r + 1 = 4 * tp.W + 13 := by omega
          obtain ⟨jw, hjw, _, _⟩ := inv.roundWaited 3 (Or.inr (Or.inr (Or.inl rfl))) r (by simp [waitStage]; omega)
          have hjwlt : jw < s.history.length := (List.getElem?_eq_some_iff.mp hjw).1
          have hallMid2 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inr (Or.inl rfl))) (r := r) (by simp [waitStage]; omega)
          have hcur : ((launch tp w).program (rankAgent r)).next .copy2 s.mem =
              .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait2) := by rw [hprog]; rfl
          refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
          refine
            { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
              pcRank := fun r' => by
                dsimp only; by_cases h : r' = r
                · subst h; rw [Function.update_self, Function.update_self, hcur, hsucc, show 4 * tp.W + 13 = 4 * tp.W + 8 + 5 by omega, cursorOfStage_eval_mid2]; rfl
                · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                  rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
              pcOther := fun b hb => by
                dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
                rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
              histShape := lift_histShape inv trivial
                (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self]; omega, jw, hjwlt, hist_getElem?_append_left hjw⟩))))
              copy1Unique := fun i j r' hneW hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.copy1Unique i j r' hneW hi' hj'
                  · obtain ⟨q, hq⟩ := hneW
                    dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.copyAllWrites r "output2" := (Occurrence.segment.inj hbad).2.2 ▸ hq
                    obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                    have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
                · obtain ⟨q, hq⟩ := hneW
                  dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.copyAllWrites r "output2" := (Occurrence.segment.inj hbad).2.2 ▸ hq
                  obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
              stage2Unique := fun i j r' hneW hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.stage2Unique i j r' hneW hi' hj'
                  · obtain ⟨q, hq⟩ := hneW
                    dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.copyAllWrites r "output2" := (Occurrence.segment.inj hbad).2.2 ▸ hq
                    obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                    have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, regAddr] at this
                · obtain ⟨q, hq⟩ := hneW
                  dsimp only [Params.copyAllSeg, Params.stageSendSeg] at hbad; have hq2 : q ∈ tp.p2.copyAllWrites r "output2" := (Occurrence.segment.inj hbad).2.2 ▸ hq
                  obtain ⟨_, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                  have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, regAddr] at this
              copy2Unique := fun i j r' hneW hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
                  · exact inv.copy2Unique i j r' hneW hi' hj'
                  · have hrr : r' = r := rankAgent_inj (Occurrence.segment.inj heqJ).1; subst hrr
                    rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', h, hst, _⟩ |
                      ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                    all_goals try cases h
                    · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj h).2.2] at hq; cases hq
                    · obtain ⟨q, hq⟩ := hneW
                      have hq2 : q ∈ tp.p1.copyAllWrites _ "output1" := (Occurrence.segment.inj h).2.2 ▸ hq
                      obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                      have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
                    · obtain ⟨q, hq⟩ := hneW
                      have hq2 : q ∈ tp.p2.stageSendWrites _ := (Occurrence.segment.inj h).2.2 ▸ hq
                      obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                      have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
                    · have hr2 : r'' = r' := rankAgent_inj (Occurrence.segment.inj h).1.symm; subst hr2; omega
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                  · have hrr : r' = r := rankAgent_inj (Occurrence.segment.inj heqI).1; subst hrr
                    rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', h, hst, _⟩ |
                      ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                    all_goals try cases h
                    · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj h).2.2] at hq; cases hq
                    · obtain ⟨q, hq⟩ := hneW
                      have hq2 : q ∈ tp.p1.copyAllWrites _ "output1" := (Occurrence.segment.inj h).2.2 ▸ hq
                      obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, _, _, _, h2⟩ := hq2
                      have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
                    · obtain ⟨q, hq⟩ := hneW
                      have hq2 : q ∈ tp.p2.stageSendWrites _ := (Occurrence.segment.inj h).2.2 ▸ hq
                      obtain ⟨_, _, _, _, _, h1⟩ := hq; obtain ⟨_, _, h2⟩ := hq2
                      have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr] at this
                    · have hr2 : r'' = r' := rankAgent_inj (Occurrence.segment.inj h).1.symm; subst hr2; omega
                  · rfl
              waitUnique := fun i j r' k hk hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.waitUnique i j r' k hk hi' hj'
                  · cases hbad
                · cases hbad
              deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
              deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
              pendingValid := fun o ho => by
                rw [inv_no_pending_when_all_ge_mid2 inv hallMid2] at ho; cases ho
              pendingStartNodup := inv.pendingStartNodup
              pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
              pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
              pendingBalance := fun t => by
                rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, inv.pendingBalance t]
              sent1Accounted := fun r' d' hd' => by
                have hlt : d'.val < stageSent1 tp.W (stage r') := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1] at hd' ⊢; omega
                  · rw [Function.update_of_ne h] at hd'; exact hd'
                rcases inv.sent1Accounted r' d' hlt with ⟨o, ho, _⟩ | hdel
                · rw [inv_no_pending_when_all_ge_mid2 inv hallMid2] at ho; cases ho
                · exact Or.inr (call1Deliv_append hdel)
              sent2Accounted := fun r' d' hd' => by
                have hlt : d'.val < stageSent2 tp.W (stage r') := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd' ⊢; split_ifs at hd' ⊢ <;> omega
                  · rw [Function.update_of_ne h] at hd'; exact hd'
                rcases inv.sent2Accounted r' d' hlt with ⟨o, ho, _⟩ | hdel
                · rw [inv_no_pending_when_all_ge_mid2 inv hallMid2] at ho; cases ho
                · exact Or.inr (call2Deliv_append hdel)
              stage2Witness := fun r' hr' => by
                have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                  by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
                obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''
                exact ⟨js, hist_getElem?_append_left hjs⟩
              copy1Witness := fun r' hr' => by
                have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                  by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
                obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''
                exact ⟨jc, hist_getElem?_append_left hjc⟩
              roundArrived := fun k hk r' hr' => by
                have hr'' : arriveStage tp.W k ≤ stage r' := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                  · rw [Function.update_of_ne h] at hr'; exact hr'
                exact lift_roundArrived_old inv (r := r) hk hr''
              roundWaited := fun k hk r' hr' => by
                have hr'' : waitStage tp.W k ≤ stage r' := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                  · rw [Function.update_of_ne h] at hr'; exact hr'
                exact lift_roundWaited_old inv hk hr''
              arrivalsCount := fun r' => by
                rw [histArrivals_append_nonBump _ (fun _ h => by simp [Occurrence.event?] at h), inv.arrivalsCount r']
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
                · rw [Function.update_of_ne h]
              barCount := by
                rw [trace_of_history_append _ s _ rfl]
                simp only [Occurrence.event?, Option.toList_none, List.append_nil, inv.barCount]
                apply sum_finRange_eq; intro r'
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
                · rw [Function.update_of_ne h]
              rosterOk := fun w' => by
                rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil]
                exact inv.rosterOk w'
              memSend := fun r' off hoff => by
                have hnot : sendAddr r' off ∉ tp.p2.copyAllWrites r "output2" := by
                  rintro ⟨_, _, _, _, _, heq⟩; have := congrArg Addr.region heq; simp [sendAddr, regAddr] at this
                rw [tp.p2.copyAllState_cell_frame width r plainRegion_output2 s.mem hnot, inv.memSend r' off hoff]
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]
                  have h1 : 2 * tp.W + 9 ≤ 4 * tp.W + 13 := by omega
                  have h2 : 2 * tp.W + 9 ≤ stage r' := by omega
                  simp [h1, h2]
                · rw [Function.update_of_ne h]
              memRecv := fun s' d' k hk => by
                rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                    call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
                have hnot : recvAddr d' (s'.val * tp.M * tp.H + k) ∉ tp.p2.copyAllWrites r "output2" := by
                  rintro ⟨_, _, _, _, _, heq⟩; have := congrArg Addr.region heq; simp [recvAddr, regAddr] at this
                rw [tp.p2.copyAllState_cell_frame width r plainRegion_output2 s.mem hnot]
                exact inv.memRecv s' d' k hk
              memOut1 := fun d' s' i hi j hj => by
                have hnot : regAddr d' "output1" ((tp.p1.recvOffset d' s' + i) * tp.H + j) ∉ tp.p2.copyAllWrites r "output2" := by
                  rintro ⟨_, _, _, _, _, heq⟩; have := congrArg Addr.region heq; simp [regAddr] at this
                rw [tp.p2.copyAllState_cell_frame width r plainRegion_output2 s.mem hnot, inv.memOut1 d' s' i hi j hj]
                by_cases h : d' = r
                · subst h; rw [Function.update_self, hsucc]
                  have h1 : 2 * tp.W + 5 ≤ 4 * tp.W + 13 := by omega
                  have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                  simp [h1, h2]
                · rw [Function.update_of_ne h]
              memOut2 := fun d' s' i hi j hj => by
                by_cases hd : d' = r
                · subst hd
                  rw [Function.update_self, hsucc, if_pos (Nat.le_refl _)]
                  rw [tp.p2.copyAllState_cell_hit width d' plainRegion_output2 s.mem s' i hi j hj]
                  have hk : i * tp.H + j < tp.count2 s' d' * tp.H :=
                    lt_of_lt_of_le (show i * tp.H + j < (i + 1) * tp.H by rw [Nat.succ_mul]; omega)
                      (Nat.mul_le_mul_right tp.H hi)
                  have hcellEq : recvAddr d' ((s'.val * tp.M + i) * tp.H + j) =
                      recvAddr d' (s'.val * tp.M * tp.H + (i * tp.H + j)) := by
                    congr 1; rw [Nat.add_mul, Nat.add_assoc]
                  rw [hcellEq, inv.memRecv s' d' (i * tp.H + j) (Or.inr hk)]
                  have hC2 : Call2Deliv tp s.history s' d' := by
                    obtain ⟨_, _, _, _, _, h3⟩ := inv.roundArrived 3 (Or.inr (Or.inr (Or.inl rfl))) s' (hallMid2 s')
                    obtain ⟨idel, st', tw', htws, hsti, _, htw, _, hdel⟩ := h3 rfl d'
                    exact ⟨idel, st', tw', htws, hsti, htw, hdel⟩
                  rw [if_pos ⟨hk, hC2⟩]
                  congr 1; rw [Nat.add_mul, Nat.add_assoc]
                · rw [Function.update_of_ne hd]
                  have hnot : regAddr d' "output2" ((tp.p2.recvOffset d' s' + i) * tp.H + j) ∉ tp.p2.copyAllWrites r "output2" := by
                    rintro ⟨_, _, _, _, _, heq⟩; exact hd (Fin.ext (Space.global.inj (congrArg Addr.space heq)))
                  rw [tp.p2.copyAllState_cell_frame width r plainRegion_output2 s.mem hnot]
                  exact inv.memOut2 d' s' i hi j hj
              memFrame := fun q hns hnr1 hnr2 hno1 hno2 => by
                have hnot : q ∉ tp.p2.copyAllWrites r "output2" := by
                  rintro ⟨s', i', hi', j', hj', rfl⟩; exact hno2 r s' i' hi' j' hj' rfl
                rw [tp.p2.copyAllState_cell_frame width r plainRegion_output2 s.mem hnot]
                exact inv.memFrame q hns hnr1 hnr2 hno1 hno2 }
        · -- Segment 4: idle segment (all other ready stages)
          have hseg : seg = idleSeg (rankAgent r) := by
            rcases hcases with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h4, _⟩ | ⟨_, rfl⟩ |
              ⟨hge8, _, hev, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h12, _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
            · exact code
            · exact code
            · exact code
            · exact absurd h4 hcopy1
            · exact code
            · have hpos : (stage r - (2 * tp.W + 8)) / 2 ≠ 0 := by omega
              rw [rankProgram_segment_send2_ne_zero hpos] at code; exact code
            · have hne0 : tp.W ≠ 0 := by have := r.isLt; omega
              rw [rankProgram_segment_send2_ne_zero hne0] at code; exact code
            · exact code
            · exact absurd h12 hcopy2
            · exact code
            · exact code
          subst hseg
          simp only [idleSeg, Option.some.injEq] at success; subst success
          have hpcNext : (((launch tp w).program (rankAgent r)).next pc s.mem).cursor =
              cursorOfStage tp r (stage r + 1) := by
            rw [hprog]
            rcases hcases with ⟨hlt, heven, rfl⟩ | ⟨h2w, rfl⟩ | ⟨h2w2, rfl⟩ | ⟨h4, _⟩ | ⟨h2w6, rfl⟩ |
              ⟨hge8, hlt4, heven, rfl⟩ | ⟨h4w8, rfl⟩ | ⟨h4w10, rfl⟩ | ⟨h12, _⟩ | ⟨h4w14, rfl⟩ | ⟨h4w16, rfl⟩
            · have hdlt : stage r / 2 < tp.W := by omega
              have hlt' : stage r + 1 < 2 * tp.W := by omega
              have hodd : (stage r + 1) % 2 ≠ 0 := by omega
              have hdiv : (stage r + 1) / 2 = stage r / 2 := by omega
              simp only [rankProgram, hdlt, ↓reduceDIte, Next.cursor, cursorOfStage, hlt', hodd, ↓reduceIte, hdiv]
            · rw [h2w, cursorOfStage_eval_mid1 (k := 1) (by omega)]; simp [rankProgram, Next.cursor]
            · rw [h2w2, show 2 * tp.W + 2 + 1 = 2 * tp.W + 3 by omega, cursorOfStage_eval_mid1 (k := 3) (by omega)]; rfl
            · exact absurd h4 hcopy1
            · rw [h2w6, show 2 * tp.W + 6 + 1 = 2 * tp.W + 7 by omega, cursorOfStage_eval_mid1 (k := 7) (by omega)]; rfl
            · have hdlt : (stage r - (2 * tp.W + 8)) / 2 < tp.W := by omega
              have hlt' : stage r + 1 < 4 * tp.W + 8 := by omega
              have hodd : (stage r + 1 - (2 * tp.W + 8)) % 2 ≠ 0 := by omega
              have hdiv : (stage r + 1 - (2 * tp.W + 8)) / 2 = (stage r - (2 * tp.W + 8)) / 2 := by omega
              unfold rankProgram Next.cursor cursorOfStage
              simp only [hdlt, ↓reduceDIte, show ¬ stage r + 1 < 2 * tp.W by omega,
                show ¬ stage r + 1 < 2 * tp.W + 8 by omega, ↓reduceIte, hlt', hodd, hdiv]
            · rw [h4w8, show 4 * tp.W + 8 + 1 = 4 * tp.W + 8 + 1 by omega, cursorOfStage_eval_mid2]; simp [rankProgram, Next.cursor]
            · rw [h4w10, show 4 * tp.W + 10 + 1 = 4 * tp.W + 8 + 3 by omega, cursorOfStage_eval_mid2]; rfl
            · exact absurd h12 hcopy2
            · rw [h4w14, show 4 * tp.W + 14 + 1 = 4 * tp.W + 8 + 7 by omega, cursorOfStage_eval_mid2]; rfl
            · rw [h4w16, show 4 * tp.W + 16 + 1 = 4 * tp.W + 8 + 9 by omega, cursorOfStage_eval_mid2]; rfl
          have hsent1_eq : stageSent1 tp.W (stage r + 1) = stageSent1 tp.W (stage r) := by
            rcases hcases with ⟨_, hev, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;>
              first | exact absurd h4 hcopy1 | exact absurd h12 hcopy2 | (unfold stageSent1; omega)
          have hsent2_eq : stageSent2 tp.W (stage r + 1) = stageSent2 tp.W (stage r) := by
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, hev, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;>
              first | exact absurd h4 hcopy1 | exact absurd h12 hcopy2 | (unfold stageSent2; split_ifs <;> omega)
          have harr_eq : stageArrivals tp.W (stage r + 1) = stageArrivals tp.W (stage r) := by
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;>
              first | exact absurd h4 hcopy1 | exact absurd h12 hcopy2 | (unfold stageArrivals; split_ifs <;> omega)
          have hge5_iff : (2 * tp.W + 5 ≤ stage r + 1) ↔ (2 * tp.W + 5 ≤ stage r) := by
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> omega
          have hge9_iff : (2 * tp.W + 9 ≤ stage r + 1) ↔ (2 * tp.W + 9 ≤ stage r) := by
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> omega
          have hge13_iff : (4 * tp.W + 13 ≤ stage r + 1) ↔ (4 * tp.W + 13 ≤ stage r) := by
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> omega
          have harrSt_iff : ∀ k, (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) →
              (arriveStage tp.W k ≤ stage r + 1 ↔ arriveStage tp.W k ≤ stage r) := fun k hk => by
            rcases hk with rfl | rfl | rfl | rfl <;>
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;>
              (simp only [arriveStage]; omega)
          have hwaitSt_iff : ∀ k, (k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4) →
              (waitStage tp.W k ≤ stage r + 1 ↔ waitStage tp.W k ≤ stage r) := fun k hk => by
            rcases hk with rfl | rfl | rfl | rfl <;>
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h4, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨h12, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;>
              (simp only [waitStage]; omega)
          refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
          refine
            { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
              pcRank := fun r' => by
                dsimp only; by_cases h : r' = r
                · subst h; rw [Function.update_self, Function.update_self]; exact hpcNext
                · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                  rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
              pcOther := fun b hb => by
                dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
                rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
              histShape := lift_histShape inv trivial (Or.inl ⟨r, rfl⟩)
              copy1Unique := fun i j r' hneW hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.copy1Unique i j r' hneW hi' hj'
                  · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj hbad).2.2] at hq; cases hq
                · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj hbad).2.2] at hq; cases hq
              stage2Unique := fun i j r' hneW hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.stage2Unique i j r' hneW hi' hj'
                  · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj hbad).2.2] at hq; cases hq
                · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj hbad).2.2] at hq; cases hq
              copy2Unique := fun i j r' hneW hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.copy2Unique i j r' hneW hi' hj'
                  · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj hbad).2.2] at hq; cases hq
                · obtain ⟨q, hq⟩ := hneW; rw [(Occurrence.segment.inj hbad).2.2] at hq; cases hq
              waitUnique := fun i j r' k hk hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.waitUnique i j r' k hk hi' hj'
                  · cases hbad
                · cases hbad
              deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
              deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
              pendingValid := lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
                (fun _ _ r' _ h7 => by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self]
                    rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ |
                      ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> omega
                  · rw [Function.update_of_ne h]; exact h7)
                (fun _ _ r' _ hge hle => by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self]
                    rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ |
                      ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> omega
                  · rw [Function.update_of_ne h]; exact ⟨hge, hle⟩)
              pendingStartNodup := inv.pendingStartNodup
              pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
              pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
              pendingBalance := fun t => by
                rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, inv.pendingBalance t]
              sent1Accounted := fun r' d' hd' => by
                have hlt : d'.val < stageSent1 tp.W (stage r') := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self, hsent1_eq] at hd'; exact hd'
                  · rw [Function.update_of_ne h] at hd'; exact hd'
                rcases inv.sent1Accounted r' d' hlt with ⟨o, ho, h1, h2, hnot⟩ | hdel
                · refine Or.inl ⟨o, ho, h1, h2, fun ⟨tw, htws, htw⟩ => ?_⟩
                  rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                  · exact hnot ⟨tw, htws, htw'⟩
                  · cases hbad
                · exact Or.inr (call1Deliv_append hdel)
              sent2Accounted := fun r' d' hd' => by
                have hlt : d'.val < stageSent2 tp.W (stage r') := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self, hsent2_eq] at hd'; exact hd'
                  · rw [Function.update_of_ne h] at hd'; exact hd'
                rcases inv.sent2Accounted r' d' hlt with ⟨o, ho, h1, h2, tw, htws, htw⟩ | hdel
                · exact Or.inl ⟨o, ho, h1, h2, tw, htws, hist_getElem?_append_left htw⟩
                · exact Or.inr (call2Deliv_append hdel)
              stage2Witness := fun r' hr' => by
                have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self] at hr'; exact hge9_iff.mp hr'
                  · rw [Function.update_of_ne h] at hr'; exact hr'
                obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''
                exact ⟨js, hist_getElem?_append_left hjs⟩
              copy1Witness := fun r' hr' => by
                have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self] at hr'; exact hge5_iff.mp hr'
                  · rw [Function.update_of_ne h] at hr'; exact hr'
                obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''
                exact ⟨jc, hist_getElem?_append_left hjc⟩
              roundArrived := fun k hk r' hr' => by
                have hr'' : arriveStage tp.W k ≤ stage r' := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self] at hr'; exact (harrSt_iff k hk).mp hr'
                  · rw [Function.update_of_ne h] at hr'; exact hr'
                exact lift_roundArrived_old inv (r := r) hk hr''
              roundWaited := fun k hk r' hr' => by
                have hr'' : waitStage tp.W k ≤ stage r' := by
                  by_cases h : r' = r
                  · subst h; rw [Function.update_self] at hr'; exact (hwaitSt_iff k hk).mp hr'
                  · rw [Function.update_of_ne h] at hr'; exact hr'
                exact lift_roundWaited_old inv hk hr''
              arrivalsCount := fun r' => by
                rw [histArrivals_append_nonBump _ (fun _ h => by simp [Occurrence.event?] at h), inv.arrivalsCount r']
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
              barCount := by
                rw [trace_of_history_append _ s _ rfl]
                simp only [Occurrence.event?, Option.toList_none, List.append_nil, inv.barCount]
                apply sum_finRange_eq; intro r'
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
              rosterOk := fun w' => by
                rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil]
                exact inv.rosterOk w'
              memSend := fun r' off hoff => by
                rw [inv.memSend r' off hoff]
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, if_congr hge9_iff rfl rfl]; rw [Function.update_of_ne h]]
              memRecv := fun s' d' k hk => by
                rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                    call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
                exact inv.memRecv s' d' k hk
              memOut1 := fun d' s' i hi j hj => by
                rw [inv.memOut1 d' s' i hi j hj]
                by_cases h : d' = r <;> [subst h; skip] <;> [rw [Function.update_self, if_congr hge5_iff rfl rfl]; rw [Function.update_of_ne h]]
              memOut2 := fun d' s' i hi j hj => by
                rw [inv.memOut2 d' s' i hi j hj]
                by_cases h : d' = r <;> [subst h; skip] <;> [rw [Function.update_self, if_congr hge13_iff rfl rfl]; rw [Function.update_of_ne h]]
              memFrame := inv.memFrame }
  | @fire a h t k final values atPC owned events =>
    have hmem : a ∈ participants tp.W := by
      by_contra hnot; rw [inv.pcOther a hnot] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
    rw [inv.pcRank r] at atPC
    obtain ⟨rfl, hcases⟩ := cursorOfStage_waiting_cases atPC
    cases events with
    | cons _ _ hordered hfire hrest =>
    cases hrest
    have hrlt : stage r < 4 * tp.W + 17 := by
      rcases hcases with ⟨h1, _, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ |
        ⟨_, h2, _, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ <;> omega
    -- Group fire cases into 4 clean groups: initiate1, initiate2, arrive (k=1..4), wait (k=1..4)!
    rcases hcases with ⟨hlt, hodd, rfl, rfl⟩ | hArrOrWait
    · -- Fire Group A: Call-1 `.initiate (tp.p1.putTransfer r d₀)`
      cases hfire with
      | initiate =>
      let d₀ : Fin tp.W := ⟨stage r / 2, by omega⟩
      let o₀ : Outstanding := ⟨rankAgent r, tp.p1.putTransfer r d₀, s.history.length, none⟩
      have hsent1_new : stageSent1 tp.W (stage r + 1) = d₀.val + 1 := by simp [stageSent1, d₀]; omega
      have hsent2_eq : stageSent2 tp.W (stage r + 1) = stageSent2 tp.W (stage r) := by unfold stageSent2; split_ifs <;> omega
      have harr_eq : stageArrivals tp.W (stage r + 1) = stageArrivals tp.W (stage r) := by unfold stageArrivals; split_ifs <;> omega
      have hnoTw1 : ∀ tw, s.history[tw]? ≠ some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) :=
        inv_no_trailWait1_before_stage8 inv (by omega)
      have hnot_deliv : 0 < tp.count1 r d₀ → ¬ Call1Deliv tp s.history r d₀ := by
        intro hpos ⟨i, st', _, hi, hnotTw⟩
        rcases inv.histShape i _ hi with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
          ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
          ⟨r', d', _, _, h, hd', _, _⟩ | ⟨r', _, _, tw', htws', _, h, _, htwg', _, _⟩
        all_goals try cases h
        · obtain ⟨hrEq, htrEq, _⟩ := Occurrence.delivered.inj h
          have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'
          have hdEq := (putTransfer_inj_nonempty width hpos htrEq).2; subst hdEq
          simp [stageSent1, d₀] at hd'
        · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj h
          have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'; subst hstEq
          exact hnotTw ⟨tw', htws', htwg'⟩
      have hnot_pend : 0 < tp.count1 r d₀ →
          ∀ o ∈ s.pending, ¬ (o.owner = rankAgent r ∧ o.transfer = tp.p1.putTransfer r d₀ ∧
            ¬ (∃ tw < o.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩))) := by
        intro hpos o ho ⟨hown, htr, hnotTw⟩
        rcases inv.pendingValid o ho with ⟨r', d', h1, h2, _, _, _, _, hd', _, _⟩ | ⟨r', _, tw', htws', h1, _, _, _, htwg', _⟩
        · have hrEq : r' = r := rankAgent_inj (h1.symm.trans hown); subst hrEq
          have hdEq := (putTransfer_inj_nonempty width hpos (h2.symm.trans htr).symm).2; subst hdEq
          simp [stageSent1] at hd'; dsimp [d₀] at hd'; omega
        · have hrEq : r' = r := rankAgent_inj (h1.symm.trans hown); subst hrEq
          exact hnotTw ⟨tw', htws', htwg'⟩
      have hpcNext : some (.ready (.send1 (stage r / 2 + 1))) = cursorOfStage tp r (stage r + 1) := by
        unfold cursorOfStage
        by_cases hlt' : stage r + 1 < 2 * tp.W
        · have hev : (stage r + 1) % 2 = 0 := by omega
          have hdiv : (stage r + 1) / 2 = stage r / 2 + 1 := by omega
          simp [hlt', hev, hdiv]
        · have heq2w : stage r + 1 = 2 * tp.W := by omega
          have hdiv : stage r / 2 + 1 = tp.W := by omega
          rw [heq2w, hdiv]; simp [(cursorOfStage_eval_mid1 (tp := tp) (r := r) (k := 0) (by omega)).symm]
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
          pcRank := fun r' => by
            dsimp only; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := lift_histShape inv trivial
            (inr2 (inr2 (Or.inl ⟨r, d₀, rfl, by rw [Function.update_self, hsent1_new]; omega, fun ⟨tw, hltw, htw⟩ => by
              rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
              · exact hnoTw1 tw htw'
              · omega⟩)))
          copy1Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy1Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          stage2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.stage2Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          copy2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy2Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          waitUnique := fun i j r' k hk hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.waitUnique i j r' k hk hi' hj'
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
          deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
          deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
          pendingValid := fun o ho => by
            simp only [List.mem_cons] at ho
            rcases ho with rfl | ho'
            · refine Or.inl ⟨r, d₀, rfl, rfl, by simp [Params.putTransfer], by simp, by simp [d₀], ?_,
                by rw [Function.update_self, hsent1_new]; omega, by rw [Function.update_self]; omega, ?_⟩
              · rintro ⟨tw, hltw, htw⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnoTw1 tw htw'
                · dsimp only at hltw; omega
              · intro hpos; rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]; exact hnot_deliv hpos
            · exact lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
                (fun _ _ r' _ h7 => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega)
                (fun _ _ r' _ hge hle => by by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h]; exact ⟨hge, hle⟩)]) o ho'
          pendingStartNodup := by
            simp only [List.map_cons, List.nodup_cons]
            refine ⟨fun hmem' => ?_, inv.pendingStartNodup⟩
            obtain ⟨o', ho', hst'⟩ := List.mem_map.mp hmem'
            rcases inv.pendingValid o' ho' with ⟨_, _, _, _, _, hlt', _⟩ | ⟨_, _, _, _, _, _, _, hlt', _⟩ <;> omega
          pendingNonemptyNodup1 := fun o₁ ho₁ o₂ ho₂ r' d' hpos h1 h2 hnot1 h3 h4 hnot2 => by
            simp only [List.mem_cons] at ho₁ ho₂
            rcases ho₁ with rfl | ho₁' <;> rcases ho₂ with rfl | ho₂'
            · rfl
            · have hrEq : r' = r := rankAgent_inj h1.symm; subst hrEq
              have hdEq := (putTransfer_inj_nonempty width hpos h2.symm).2; subst hdEq
              exact False.elim (hnot_pend hpos o₂ ho₂' ⟨h3, h4, fun ⟨tw, hltw, htw⟩ => hnot2 ⟨tw, hltw, hist_getElem?_append_left htw⟩⟩)
            · have hrEq : r' = r := rankAgent_inj h3.symm; subst hrEq
              have hdEq := (putTransfer_inj_nonempty width hpos h4.symm).2; subst hdEq
              exact False.elim (hnot_pend hpos o₁ ho₁' ⟨h1, h2, fun ⟨tw, hltw, htw⟩ => hnot1 ⟨tw, hltw, hist_getElem?_append_left htw⟩⟩)
            · exact lift_pendingNonemptyNodup1 inv o₁ ho₁' o₂ ho₂' r' d' hpos h1 h2 hnot1 h3 h4 hnot2
          pendingNonemptyNodup2 := fun o₁ ho₁ o₂ ho₂ r' d' hpos h1 h2 htw1 h3 h4 htw2 => by
            simp only [List.mem_cons] at ho₁ ho₂
            rcases ho₁ with rfl | ho₁' <;> rcases ho₂ with rfl | ho₂'
            · rfl
            · have hrEq : r' = r := rankAgent_inj h1.symm; subst hrEq
              obtain ⟨tw, hltw, htw⟩ := htw1
              rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
              · exact False.elim (hnoTw1 tw htw')
              · simp at hltw
            · have hrEq : r' = r := rankAgent_inj h3.symm; subst hrEq
              obtain ⟨tw, hltw, htw⟩ := htw2
              rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
              · exact False.elim (hnoTw1 tw htw')
              · simp at hltw
            · exact lift_pendingNonemptyNodup2 inv o₁ ho₁' o₂ ho₂' r' d' hpos h1 h2 htw1 h3 h4 htw2
          pendingBalance := fun t' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, List.countP_append, List.countP_cons]
            have hbal := inv.pendingBalance t'
            by_cases ht : tp.p1.putTransfer r d₀ = t'
            · subst ht; simp; omega
            · simp [d₀, ht]; omega
          sent1Accounted := fun r' d' hd' => by
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsent1_new] at hd'
              by_cases hdeq : d'.val = d₀.val
              · have hdEq : d' = d₀ := Fin.ext hdeq; subst hdEq
                refine Or.inl ⟨⟨rankAgent r', tp.p1.putTransfer r' d₀, s.history.length, none⟩, ?_, rfl, rfl, ?_⟩
                · simp [Params.putTransfer, d₀]
                · rintro ⟨tw, hltw, htw⟩
                  rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                  · exact hnoTw1 tw htw'
                  · dsimp only at hltw; omega
              · have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                  simp only [stageSent1]; dsimp [d₀] at hd' hdeq; omega
                rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', h1, h2, hnot⟩ | hdel
                · refine Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2, fun ⟨tw, htws, htw⟩ => ?_⟩
                  rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                  · exact hnot ⟨tw, htws, htw'⟩
                  · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
                · exact Or.inr (call1Deliv_append hdel)
            · rw [Function.update_of_ne h] at hd'
              rcases inv.sent1Accounted r' d' hd' with ⟨o', ho', h1, h2, hnot⟩ | hdel
              · refine Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2, fun ⟨tw, htws, htw⟩ => ?_⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                · exact hnot ⟨tw, htws, htw'⟩
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · exact Or.inr (call1Deliv_append hdel)
          sent2Accounted := fun r' d' hd' => by
            have hlt' : d'.val < stageSent2 tp.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsent2_eq] at hd'; exact hd'
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', h1, h2, tw, htws, htw⟩ | hdel
            · exact Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2, tw, htws, hist_getElem?_append_left htw⟩
            · exact Or.inr (call2Deliv_append hdel)
          stage2Witness := fun r' hr' => by
            have hr'' : 2 * tp.W + 9 ≤ stage r' := by
              by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
            obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''
            exact ⟨js, hist_getElem?_append_left hjs⟩
          copy1Witness := fun r' hr' => by
            have hr'' : 2 * tp.W + 5 ≤ stage r' := by
              by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
            obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''
            exact ⟨jc, hist_getElem?_append_left hjc⟩
          roundArrived := fun k hk r' hr' => by
            have hr'' : arriveStage tp.W k ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self] at hr'
                rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
              · rw [Function.update_of_ne h] at hr'; exact hr'
            exact lift_roundArrived_old inv (r := r) hk hr''
          roundWaited := fun k hk r' hr' => by
            have hr'' : waitStage tp.W k ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self] at hr'
                rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
              · rw [Function.update_of_ne h] at hr'; exact hr'
            exact lift_roundWaited_old inv hk hr''
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun ae hae => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [Event.bump?]), inv.arrivalsCount r']
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
          barCount := by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, Event.bump?, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
            exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
              (fun _ hb => by simp [Event.bump?] at hb) (fun _ _ _ _ hw => by cases hw)
          memSend := fun r' off hoff => by
            rw [inv.memSend r' off hoff]
            by_cases h : r' = r
            · subst h; rw [Function.update_self]
              have h1 : ¬ 2 * tp.W + 9 ≤ stage r' + 1 := by omega
              have h2 : ¬ 2 * tp.W + 9 ≤ stage r' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memRecv := fun s' d' k hk => by
            rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut1 := fun d' s' i hi j hj => by
            rw [inv.memOut1 d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self]
              have h1 : ¬ 2 * tp.W + 5 ≤ stage d' + 1 := by omega
              have h2 : ¬ 2 * tp.W + 5 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memOut2 := fun d' s' i hi j hj => by
            rw [inv.memOut2 d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self]
              have h1 : ¬ 4 * tp.W + 13 ≤ stage d' + 1 := by omega
              have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := inv.memFrame }
    · -- Remaining 9 fire cases: Call-2 initiate OR one of the 4 arrives OR one of the 4 waits!
      rcases hArrOrWait with ⟨h2w1, rfl, rfl⟩ | ⟨h2w3, rfl, rfl⟩ | ⟨h2w5, rfl, rfl⟩ | ⟨h2w7, rfl, rfl⟩ |
          ⟨hge8, hlt4, hodd, rfl, rfl⟩ | ⟨h4w9, rfl, rfl⟩ | ⟨h4w11, rfl, rfl⟩ | ⟨h4w13, rfl, rfl⟩ | ⟨h4w15, rfl, rfl⟩
      · -- Round 1 arrive (`2*W + 1 -> 2*W + 2`)
        cases hfire with
        | bump _ _ old hread =>
        have hsucc : stage r + 1 = 2 * tp.W + 2 := by omega
        have hnoPend : ∀ o ∈ s.pending, o.owner ≠ rankAgent r := fun o ho hown => by
          apply hordered; refine Or.inr ⟨⟨1, .release, rfl⟩, o, ho, hown, ?_⟩
          rcases inv.pendingValid o ho with ⟨_, _, _, htr, _⟩ | ⟨_, _, _, _, _, htr, _⟩ <;>
            (rw [htr]; simp [Params.putTransfer])
        have hallDeliv1 : ∀ d : Fin tp.W, ∃ idel st, st < idel ∧ idel < s.history.length ∧
            s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p1.putTransfer r d), .noValue⟩) ∧
            s.history[idel]? = some (Occurrence.delivered (rankAgent r) (tp.p1.putTransfer r d) st) ∧
            ¬ (∃ tw < st, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) := by
          intro d
          have hdlt : d.val < stageSent1 tp.W (stage r) := by simp [stageSent1, h2w1]; omega
          rcases inv.sent1Accounted r d hdlt with ⟨o, ho, hown, _⟩ | ⟨idel, st', hsti, hdel, hnot⟩
          · exact absurd hown (hnoPend o ho)
          · have hidlt : idel < s.history.length := (List.getElem?_eq_some_iff.mp hdel).1
            rcases inv.histShape idel _ hdel with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
              ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
              ⟨r', d', st'', hlt'', h, _, hstget, _⟩ | ⟨r', _, st'', tw'', htws'', _, h, _, htwg'', _, _⟩
            all_goals try cases h
            · obtain ⟨hrEq, htrEq, hstEq⟩ := Occurrence.delivered.inj h
              have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'; subst hstEq
              rw [← htrEq] at hstget
              exact ⟨idel, st', hsti, hidlt, hstget, hdel, hnot⟩
            · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj h
              have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'; subst hstEq
              exact False.elim (hnot ⟨tw'', htws'', htwg''⟩)
        have hmemEq : bumpMem (launch tp w).cells s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
        have hsum_step : ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r'))).sum =
            ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum + 1 := by
          have hfn : (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r')) =
              Function.update (fun r' => stageArrivals tp.W (stage r')) r 1 := by
            funext r'; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
            · simp [Function.update_of_ne h]
          rw [hfn]
          have := sum_finRange_update (fun r' => stageArrivals tp.W (stage r')) r 1
          have h0 : stageArrivals tp.W (stage r) = 0 := by unfold stageArrivals; split_ifs <;> omega
          omega
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, cursorOfStage_eval_mid1 (k := 2) (by omega)]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
              (fun o ho r' hown h7 => by
                have hne : r' ≠ r := fun heq => hnoPend o ho (heq ▸ hown)
                rw [Function.update_of_ne hne]; exact h7)
              (fun o ho r' hown hge hle => by
                have hne : r' ≠ r := fun heq => hnoPend o ho (heq ▸ hown)
                rw [Function.update_of_ne hne]; exact ⟨hge, hle⟩)
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, arriveEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h2w1] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', h1, h2, hnot⟩ | hdel
              · refine Or.inl ⟨o', ho', h1, h2, fun ⟨tw, htws, htw⟩ => ?_⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                · exact hnot ⟨tw, htws, htw'⟩
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd'; split_ifs at hd' <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', h1, h2, tw, htws, htw⟩ | hdel
              · exact Or.inl ⟨o', ho', h1, h2, tw, htws, hist_getElem?_append_left htw⟩
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 1
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, ?_, (fun h => by cases h), (fun h => by cases h)⟩
                · have hlen : (s.history ++ [Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩]).length =
                      s.history.length + 1 := by simp
                  rw [← hlen, List.take_length, histArrivals_append_arrive, if_pos rfl, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · intro _ d
                  obtain ⟨idel, st', hsti, hira, hst, hdel, hnot⟩ := hallDeliv1 d
                  refine ⟨idel, st', hsti, hira, hist_getElem?_append_left hst, hist_getElem?_append_left hdel, ?_⟩
                  rintro ⟨tw, htws, htw⟩
                  rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                  · exact hnot ⟨tw, htws, htw'⟩
                  · omega
              · have hr'' : arriveStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · exact absurd ⟨rfl, rfl⟩ h
                    · simp [arriveStage] at hr'; try omega
                    · simp [arriveStage] at hr'; try omega
                    · simp [arriveStage] at hr'; try omega
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              have hr'' : waitStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_arrive, inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [if_pos rfl, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · have hneA : rankAgent r ≠ rankAgent r' := fun heq => h (rankAgent_inj heq).symm
                rw [Function.update_of_ne h, if_neg hneA, Nat.add_zero]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single,
                arriveEv, Event.bump?, ↓reduceIte, SignalOp.apply, inv.barCount]
              exact hsum_step.symm
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨?_, fun _ _ _ _ hw => by cases hw⟩
              intro b hb hbc; simp only [arriveEv, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
              refine ⟨participants tp.W, .shmem .release, by simp [launch], participants_nodup tp.W,
                rfl, mem_participants_iff.mpr ⟨r, rfl⟩, rfl, Or.inl ?_⟩
              rw [inv_trace_arrivals inv r]; unfold stageArrivals; split_ifs <;> omega
            memSend := fun r' off hoff => by
              rw [hmemEq, inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 2 * tp.W + 9 ≤ 2 * tp.W + 2 := by omega
                have h2 : ¬ 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [hmemEq, call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 2 * tp.W + 5 ≤ 2 * tp.W + 2 := by omega
                have h2 : ¬ 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 2 * tp.W + 2 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := fun q h1 h2 h3 h4 h5 => by rw [hmemEq]; exact inv.memFrame q h1 h2 h3 h4 h5 }
      · -- Round 1 wait (`2*W + 3 -> 2*W + 4`)
        cases hfire with
        | wait _ _ _ _ _ old hread henabled =>
        have hsucc : stage r + 1 = 2 * tp.W + 4 := by omega
        have hold : old = ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          simp only [Machine.count?, launch, barCounter, Option.some.injEq] at hread
          rw [← hread]; exact inv.barCount
        have hgeW : 1 * tp.W ≤ ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          rw [Nat.one_mul, ← hold]; exact henabled
        have hall1 := inv_all_arrived_of_sum_ge inv (Or.inl rfl) hgeW
        have hnil := inv_no_pending_when_all_mid1_and_none_call2 inv hall1 ⟨r, by omega⟩
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, cursorOfStage_eval_mid1 (k := 4) (by omega)]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, 1, Or.inl rfl, by simp, by rw [Function.update_self, hsucc]; simp [waitStage]⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqJ).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqJ).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk1 : k = 1 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk1
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev2 := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev2
                    have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqI).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqI).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk1 : k = 1 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk1
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev2 := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev2
                    have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
                · rfl
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := fun o ho => by rw [hnil] at ho; cases ho
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, waitEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h2w3] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd'; split_ifs at hd' <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              have hr'' : arriveStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 1
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, fun s' => ?_⟩
                · rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · obtain ⟨ra, hra, ha1, _, _, _⟩ := inv.roundArrived 1 (Or.inl rfl) s' (hall1 s')
                  have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
                  refine ⟨ra, hralt, hist_getElem?_append_left hra, by rw [hist_take_append_left (by omega)]; exact ha1, ?_⟩
                  rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount s']
                  have := hall1 s'; simp only [arriveStage] at this; unfold stageArrivals; split_ifs <;> omega
              · have hr'' : waitStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · exact absurd ⟨rfl, rfl⟩ h
                    · simp [waitStage] at hr'; try omega
                    · simp [waitStage] at hr'; try omega
                    · simp [waitStage] at hr'; try omega
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_nonBump _ (fun ae hae => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [waitEv, Event.bump?]), inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, waitEv, Event.bump?, inv.barCount]
              apply sum_finRange_eq; intro r'
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨fun _ hb => by simp [waitEv, Event.bump?] at hb, ?_⟩
              intro cmp n m members hw hros
              simp only [waitEv, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              simp only [launch, ↓reduceIte, Option.some.injEq] at hros; subst hros
              refine ⟨mem_participants_iff.mpr ⟨r, rfl⟩, rfl, ?_, ?_⟩
              · rw [inv_trace_arrivals inv r]; unfold stageArrivals; split_ifs <;> omega
              · rw [inv_trace_arrivals inv r, participants_length]
                have h1 : stageArrivals tp.W (stage r) = 1 := by unfold stageArrivals; split_ifs <;> omega
                rw [h1, Nat.one_mul]
            memSend := fun r' off hoff => by
              rw [inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 2 * tp.W + 9 ≤ 2 * tp.W + 4 := by omega
                have h2 : ¬ 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 2 * tp.W + 5 ≤ 2 * tp.W + 4 := by omega
                have h2 : ¬ 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 2 * tp.W + 4 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := inv.memFrame }
      · -- Round 2 arrive (trailing barrier of Call 1, `2*W + 5 -> 2*W + 6`)
        cases hfire with
        | bump _ _ old hread =>
        have hsucc : stage r + 1 = 2 * tp.W + 6 := by omega
        have hall1 := inv_all_arrived_of_roundWaited inv (Or.inl rfl) (r := r) (by simp [waitStage]; omega)
        have hnil := inv_no_pending_when_all_mid1_and_none_call2 inv hall1 ⟨r, by omega⟩
        obtain ⟨jc, hjc⟩ := inv.copy1Witness r (by omega)
        have hjclt : jc < s.history.length := (List.getElem?_eq_some_iff.mp hjc).1
        have hmemEq : bumpMem (launch tp w).cells s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
        have hsum_step : ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r'))).sum =
            ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum + 1 := by
          have hfn : (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r')) =
              Function.update (fun r' => stageArrivals tp.W (stage r')) r 2 := by
            funext r'; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
            · simp [Function.update_of_ne h]
          rw [hfn]
          have := sum_finRange_update (fun r' => stageArrivals tp.W (stage r')) r 2
          have h1 : stageArrivals tp.W (stage r) = 1 := by unfold stageArrivals; split_ifs <;> omega
          omega
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, cursorOfStage_eval_mid1 (k := 6) (by omega)]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := fun o ho => by rw [hnil] at ho; cases ho
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, arriveEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h2w5] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd'; split_ifs at hd' <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc', hjc'⟩ := inv.copy1Witness r' hr''; exact ⟨jc', hist_getElem?_append_left hjc'⟩
            roundArrived := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 2
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, (fun h => by cases h), ?_, (fun h => by cases h)⟩
                · have hlen : (s.history ++ [Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩]).length =
                      s.history.length + 1 := by simp
                  rw [← hlen, List.take_length, histArrivals_append_arrive, if_pos rfl, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · intro _; exact ⟨jc, hjclt, hist_getElem?_append_left hjc⟩
              · have hr'' : arriveStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · simp [arriveStage]; omega
                    · exact absurd ⟨rfl, rfl⟩ h
                    · simp [arriveStage] at hr'; try omega
                    · simp [arriveStage] at hr'; try omega
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              have hr'' : waitStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_arrive, inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [if_pos rfl, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · have hneA : rankAgent r ≠ rankAgent r' := fun heq => h (rankAgent_inj heq).symm
                rw [Function.update_of_ne h, if_neg hneA, Nat.add_zero]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single,
                arriveEv, Event.bump?, ↓reduceIte, SignalOp.apply, inv.barCount]
              exact hsum_step.symm
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨?_, fun _ _ _ _ hw => by cases hw⟩
              intro b hb hbc; simp only [arriveEv, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
              obtain ⟨jw, hjw, _, _⟩ := inv.roundWaited 1 (Or.inl rfl) r (by simp [waitStage]; omega)
              refine ⟨participants tp.W, .shmem .release, by simp [launch], participants_nodup tp.W,
                rfl, mem_participants_iff.mpr ⟨r, rfl⟩, rfl, Or.inr ⟨.shmem .acquire, ?_⟩⟩
              rw [inv_trace_arrivals inv r, participants_length]
              have h1 : stageArrivals tp.W (stage r) = 1 := by unfold stageArrivals; split_ifs <;> omega
              rw [h1]; exact mem_trace_of_hist hjw rfl
            memSend := fun r' off hoff => by
              rw [hmemEq, inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 2 * tp.W + 9 ≤ 2 * tp.W + 6 := by omega
                have h2 : ¬ 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [hmemEq, call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 2 * tp.W + 6 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 2 * tp.W + 6 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := fun q h1 h2 h3 h4 h5 => by rw [hmemEq]; exact inv.memFrame q h1 h2 h3 h4 h5 }
      · -- Round 2 wait (trailing barrier of Call 1 completes, `2*W + 7 -> 2*W + 8`)
        cases hfire with
        | wait _ _ _ _ _ old hread henabled =>
        have hsucc : stage r + 1 = 2 * tp.W + 8 := by omega
        have hold : old = ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          simp only [Machine.count?, launch, barCounter, Option.some.injEq] at hread
          rw [← hread]; exact inv.barCount
        have hge2W : 2 * tp.W ≤ ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          rw [← hold]; exact henabled
        have hall2 := inv_all_arrived_of_sum_ge inv (Or.inr (Or.inl rfl)) hge2W
        have hnoTw1 : ∀ tw, s.history[tw]? ≠ some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) :=
          inv_no_trailWait1_before_stage8 inv (by omega)
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc]
                unfold cursorOfStage
                have hlt2 : 2 * tp.W + 8 < 4 * tp.W + 8 := by have := r'.isLt; omega
                simp only [show ¬ 2 * tp.W + 8 < 2 * tp.W by omega, show ¬ 2 * tp.W + 8 < 2 * tp.W + 8 by omega,
                  ↓reduceDIte, ↓reduceIte, hlt2, Nat.sub_self, Nat.zero_mod, Nat.zero_div]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, 2, Or.inr (Or.inl rfl), rfl, by rw [Function.update_self, hsucc]; simp [waitStage]⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqJ).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqJ).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk2 : k = 2 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk2; exact False.elim (hnoTw1 i hi')
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqI).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqI).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk2 : k = 2 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk2; exact False.elim (hnoTw1 j hj')
                · rfl
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
              (fun _ _ r' _ h7 => by have := hall2 r'; simp [arriveStage] at this; omega)
              (fun _ _ r' _ hge hle => by by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h]; exact ⟨hge, hle⟩)])
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, waitEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h2w7] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', h1, h2, hnot⟩ | hdel
              · have := inv_no_call1_pending_when_all_mid1 inv (fun r'' => by have := hall2 r''; simp [arriveStage] at this; omega) o' ho'
                obtain ⟨r'', _, tw, htws, hown'', _, htwg⟩ := this
                have hrr : r'' = r' := rankAgent_inj (hown''.symm.trans h1); subst hrr
                exact False.elim (hnot ⟨tw, htws, htwg⟩)
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd'; split_ifs at hd' <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', h1, h2, tw, htws, htw⟩ | hdel
              · exact Or.inl ⟨o', ho', h1, h2, tw, htws, hist_getElem?_append_left htw⟩
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, hsucc] at hr'; rw [Function.update_of_ne h] at hr'] <;> omega
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              have hr'' : arriveStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 2
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, fun s' => ?_⟩
                · rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · obtain ⟨ra, hra, ha2, _, _, _⟩ := inv.roundArrived 2 (Or.inr (Or.inl rfl)) s' (hall2 s')
                  have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
                  refine ⟨ra, hralt, hist_getElem?_append_left hra, by rw [hist_take_append_left (by omega)]; exact ha2, ?_⟩
                  rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount s']
                  have := hall2 s'; simp only [arriveStage] at this; unfold stageArrivals; split_ifs <;> omega
              · have hr'' : waitStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · simp [waitStage]; omega
                    · exact absurd ⟨rfl, rfl⟩ h
                    · simp [waitStage] at hr'; try omega
                    · simp [waitStage] at hr'; try omega
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_nonBump _ (fun ae hae => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [waitEv, Event.bump?]), inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, waitEv, Event.bump?, inv.barCount]
              apply sum_finRange_eq; intro r'
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨fun _ hb => by simp [waitEv, Event.bump?] at hb, ?_⟩
              intro cmp n m members hw hros
              simp only [waitEv, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              simp only [launch, ↓reduceIte, Option.some.injEq] at hros; subst hros
              refine ⟨mem_participants_iff.mpr ⟨r, rfl⟩, rfl, ?_, ?_⟩
              · rw [inv_trace_arrivals inv r]; unfold stageArrivals; split_ifs <;> omega
              · rw [inv_trace_arrivals inv r, participants_length]
                have h2 : stageArrivals tp.W (stage r) = 2 := by unfold stageArrivals; split_ifs <;> omega
                rw [h2]
            memSend := fun r' off hoff => by
              rw [inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 2 * tp.W + 9 ≤ 2 * tp.W + 8 := by omega
                have h2 : ¬ 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 2 * tp.W + 8 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 2 * tp.W + 8 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := inv.memFrame }
      · -- Fire Group B: Call-2 `.initiate (tp.p2.putTransfer r d₀)` (`2*W + 9 ≤ stage r < 4*W + 8`, odd offset)
        cases hfire with
        | initiate =>
        let d₀ : Fin tp.W := ⟨(stage r - (2 * tp.W + 8)) / 2, by omega⟩
        have hstge9 : 2 * tp.W + 9 ≤ stage r := by omega
        obtain ⟨tw0, htw0, _, _⟩ := inv.roundWaited 2 (Or.inr (Or.inl rfl)) r (by simp [waitStage]; omega)
        have htw0lt : tw0 < s.history.length := (List.getElem?_eq_some_iff.mp htw0).1
        obtain ⟨js0, hjs0⟩ := inv.stage2Witness r hstge9
        have hjs0lt : js0 < s.history.length := (List.getElem?_eq_some_iff.mp hjs0).1
        have hall2 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inl rfl)) (r := r) (by simp [waitStage]; omega)
        have hsent1_eq : stageSent1 tp.W (stage r + 1) = stageSent1 tp.W (stage r) := by unfold stageSent1; omega
        have hsent2_new : stageSent2 tp.W (stage r + 1) = d₀.val + 1 := by unfold stageSent2; simp only [d₀]; split_ifs <;> omega
        have harr_eq : stageArrivals tp.W (stage r + 1) = stageArrivals tp.W (stage r) := by unfold stageArrivals; split_ifs <;> omega
        have hnot_deliv2 : 0 < tp.count2 r d₀ → ¬ Call2Deliv tp s.history r d₀ := by
          intro hpos ⟨i, st', tw', htws', _, htw', hi⟩
          rcases inv.histShape i _ hi with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
            ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
            ⟨r', _, _, _, h, _, _, hnotTw⟩ | ⟨r', d', _, _, _, _, h, hd', _, _, _⟩
          all_goals try cases h
          · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj h
            have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'; subst hstEq
            exact hnotTw ⟨tw', htws', htw'⟩
          · obtain ⟨hrEq, htrEq, _⟩ := Occurrence.delivered.inj h
            have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'
            have hdEq := (putTransfer_inj_nonempty width hpos htrEq).2; subst hdEq
            unfold stageSent2 at hd'; simp only [d₀] at hd'; split_ifs at hd' <;> omega
        have hnot_pend2 : 0 < tp.count2 r d₀ →
            ∀ o ∈ s.pending, ¬ (o.owner = rankAgent r ∧ o.transfer = tp.p2.putTransfer r d₀ ∧
              ∃ tw < o.start, s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) := by
          intro hpos o ho ⟨hown, htr, tw, htws, htwg⟩
          rcases inv.pendingValid o ho with ⟨r', _, _, _, _, _, _, hnotTw, _, _, _⟩ | ⟨r', d', _, _, h1, h2, _, _, _, _, hd', _, _, _, _⟩
          · have := hall2 r'; simp [arriveStage] at this; omega
          · have hrEq : r' = r := rankAgent_inj (h1.symm.trans hown); subst hrEq
            have hdEq := (putTransfer_inj_nonempty width hpos (h2.symm.trans htr).symm).2; subst hdEq
            unfold stageSent2 at hd'; simp only [d₀] at hd'; split_ifs at hd' <;> omega
        have hpcNext : some (.ready (.send2 ((stage r - (2 * tp.W + 8)) / 2 + 1))) = cursorOfStage tp r (stage r + 1) := by
          by_cases hlt' : stage r + 1 < 4 * tp.W + 8
          · unfold cursorOfStage
            have hev : (stage r + 1 - (2 * tp.W + 8)) % 2 = 0 := by omega
            have hdiv : (stage r + 1 - (2 * tp.W + 8)) / 2 = (stage r - (2 * tp.W + 8)) / 2 + 1 := by omega
            simp only [show ¬ stage r + 1 < 2 * tp.W by omega, show ¬ stage r + 1 < 2 * tp.W + 8 by omega,
              ↓reduceDIte, ↓reduceIte, hlt', hev, hdiv]
          · have heq : stage r + 1 = 4 * tp.W + 8 := by omega
            have hdiv : (stage r - (2 * tp.W + 8)) / 2 + 1 = tp.W := by omega
            rw [heq, hdiv]; simpa using (cursorOfStage_eval_mid2 (tp := tp) (r := r) (k := 0)).symm
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self]; exact hpcNext
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, d₀, rfl, by rw [Function.update_self, hsent2_new]; omega, js0, hjs0lt, hist_getElem?_append_left hjs0⟩))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := fun o ho => by
              simp only [List.mem_cons] at ho
              rcases ho with rfl | ho'
              · refine Or.inr ⟨r, d₀, tw0, htw0lt, rfl, rfl, by simp [Params.putTransfer], by simp,
                  hist_getElem?_append_left htw0, by simp [d₀],
                  by rw [Function.update_self, hsent2_new]; omega,
                  by rw [Function.update_self]; omega, by rw [Function.update_self]; omega, ?_, ?_⟩
                · intro hpos; rw [call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]; exact hnot_deliv2 hpos
                · intro r''; have := hall2 r''; simp only [arriveStage] at this
                  by_cases h : r'' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · exact lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
                  (fun _ _ r' _ h7 => by have := hall2 r'; simp [arriveStage] at this; omega)
                  (fun _ _ r' _ hge hle => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega) o ho'
            pendingStartNodup := by
              simp only [List.map_cons, List.nodup_cons]
              refine ⟨fun hmem' => ?_, inv.pendingStartNodup⟩
              obtain ⟨o', ho', hst'⟩ := List.mem_map.mp hmem'
              rcases inv.pendingValid o' ho' with ⟨_, _, _, _, _, hlt', _⟩ | ⟨_, _, _, _, _, _, _, hlt', _⟩ <;> omega
            pendingNonemptyNodup1 := fun o₁ ho₁ o₂ ho₂ r' d' hpos h1 h2 hnot1 h3 h4 hnot2 => by
              simp only [List.mem_cons] at ho₁ ho₂
              rcases ho₁ with rfl | ho₁' <;> rcases ho₂ with rfl | ho₂'
              · rfl
              · have hrEq : r' = r := rankAgent_inj h1.symm; subst hrEq
                exact False.elim (hnot1 ⟨tw0, htw0lt, hist_getElem?_append_left htw0⟩)
              · have hrEq : r' = r := rankAgent_inj h3.symm; subst hrEq
                exact False.elim (hnot2 ⟨tw0, htw0lt, hist_getElem?_append_left htw0⟩)
              · exact lift_pendingNonemptyNodup1 inv o₁ ho₁' o₂ ho₂' r' d' hpos h1 h2 hnot1 h3 h4 hnot2
            pendingNonemptyNodup2 := fun o₁ ho₁ o₂ ho₂ r' d' hpos h1 h2 htw1 h3 h4 htw2 => by
              simp only [List.mem_cons] at ho₁ ho₂
              rcases ho₁ with rfl | ho₁' <;> rcases ho₂ with rfl | ho₂'
              · rfl
              · have hrEq : r' = r := rankAgent_inj h1.symm; subst hrEq
                have hdEq := (putTransfer_inj_nonempty width hpos h2.symm).2; subst hdEq
                obtain ⟨tw, hltw, htw⟩ := htw2
                have hst2 : o₂.start < s.history.length := by
                  rcases inv.pendingValid o₂ ho₂' with ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, _, h, _⟩ <;> exact h
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact False.elim (hnot_pend2 hpos o₂ ho₂' ⟨h3, h4, tw, hltw, htw'⟩)
                · omega
              · have hrEq : r' = r := rankAgent_inj h3.symm; subst hrEq
                have hdEq := (putTransfer_inj_nonempty width hpos h4.symm).2; subst hdEq
                obtain ⟨tw, hltw, htw⟩ := htw1
                have hst1 : o₁.start < s.history.length := by
                  rcases inv.pendingValid o₁ ho₁' with ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, _, h, _⟩ <;> exact h
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact False.elim (hnot_pend2 hpos o₁ ho₁' ⟨h1, h2, tw, hltw, htw'⟩)
                · omega
              · exact lift_pendingNonemptyNodup2 inv o₁ ho₁' o₂ ho₂' r' d' hpos h1 h2 htw1 h3 h4 htw2
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, List.countP_append, List.countP_cons]
              have hbal := inv.pendingBalance t'
              by_cases ht : tp.p2.putTransfer r d₀ = t'
              · subst ht; simp; omega
              · simp [d₀, ht]; omega
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsent1_eq] at hd'; exact hd'
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', h1, _, hnot⟩ | hdel
              · have := inv_no_call1_pending_when_all_mid1 inv (fun r'' => by have := hall2 r''; simp [arriveStage] at this; omega) o' ho'
                obtain ⟨r'', _, tw, htws, hown'', _, htwg⟩ := this
                have hrr : r'' = r' := rankAgent_inj (hown''.symm.trans h1); subst hrr
                exact False.elim (hnot ⟨tw, htws, htwg⟩)
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsent2_new] at hd'
                by_cases hdeq : d'.val = d₀.val
                · have hdEq : d' = d₀ := Fin.ext hdeq; subst hdEq
                  refine Or.inl ⟨⟨rankAgent r', tp.p2.putTransfer r' d₀, s.history.length, none⟩, ?_, rfl, rfl,
                    tw0, htw0lt, hist_getElem?_append_left htw0⟩
                  simp [Params.putTransfer, d₀]
                · have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                    unfold stageSent2; dsimp [d₀] at hd' hdeq; split_ifs <;> omega
                  rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', h1, h2, tw, htws, htw⟩ | hdel
                  · exact Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2, tw, htws, hist_getElem?_append_left htw⟩
                  · exact Or.inr (call2Deliv_append hdel)
              · rw [Function.update_of_ne h] at hd'
                rcases inv.sent2Accounted r' d' hd' with ⟨o', ho', h1, h2, tw, htws, htw⟩ | hdel
                · exact Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2, tw, htws, hist_getElem?_append_left htw⟩
                · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              have hr'' : arriveStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              have hr'' : waitStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_nonBump _ (fun ae hae => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [Event.bump?]), inv.arrivalsCount r']
              by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, Event.bump?, inv.barCount]
              apply sum_finRange_eq; intro r'
              by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
                (fun _ hb => by simp [Event.bump?] at hb) (fun _ _ _ _ hw => by cases hw)
            memSend := fun r' off hoff => by
              rw [inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self]
                have h1 : 2 * tp.W + 9 ≤ stage r' + 1 := by omega
                simp [h1, hstge9]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self]
                have h1 : 2 * tp.W + 5 ≤ stage d' + 1 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self]
                have h1 : ¬ 4 * tp.W + 13 ≤ stage d' + 1 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := inv.memFrame }
      · -- Round 3 arrive (mid-barrier of Call 2, `4*W + 9 -> 4*W + 10`)
        cases hfire with
        | bump _ _ old hread =>
        have hsucc : stage r + 1 = 4 * tp.W + 10 := by omega
        have hall2 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inl rfl)) (r := r) (by simp [waitStage]; omega)
        have hnoPend : ∀ o ∈ s.pending, o.owner ≠ rankAgent r := fun o ho hown => by
          apply hordered; refine Or.inr ⟨⟨1, .release, rfl⟩, o, ho, hown, ?_⟩
          rcases inv.pendingValid o ho with ⟨_, _, _, htr, _⟩ | ⟨_, _, _, _, _, htr, _⟩ <;>
            (rw [htr]; simp [Params.putTransfer])
        have hallDeliv2 : ∀ d : Fin tp.W, ∃ idel st tw, tw < st ∧ st < idel ∧ idel < s.history.length ∧
            s.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩) ∧
            s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (tp.p2.putTransfer r d), .noValue⟩) ∧
            s.history[idel]? = some (Occurrence.delivered (rankAgent r) (tp.p2.putTransfer r d) st) := by
          intro d
          have hdlt : d.val < stageSent2 tp.W (stage r) := by unfold stageSent2; split_ifs <;> omega
          rcases inv.sent2Accounted r d hdlt with ⟨o, ho, hown, _⟩ | ⟨idel, st', tw', htws', hsti', htw', hdel⟩
          · exact absurd hown (hnoPend o ho)
          · have hidlt : idel < s.history.length := (List.getElem?_eq_some_iff.mp hdel).1
            rcases inv.histShape idel _ hdel with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
              ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
              ⟨r', _, st'', _, h, _, _, hnotTw⟩ | ⟨r', d', st'', tw'', htws'', hsti'', h, _, htwg'', hstget, _⟩
            all_goals try cases h
            · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj h
              have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'; subst hstEq
              exact False.elim (hnotTw ⟨tw', htws', htw'⟩)
            · obtain ⟨hrEq, htrEq, hstEq⟩ := Occurrence.delivered.inj h
              have hrEq' : r' = r := rankAgent_inj hrEq.symm; subst hrEq'; subst hstEq
              rw [← htrEq] at hstget
              exact ⟨idel, st', tw'', htws'', hsti'', hidlt, htwg'', hstget, hdel⟩
        have hmemEq : bumpMem (launch tp w).cells s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
        have hsum_step : ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r'))).sum =
            ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum + 1 := by
          have hfn : (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r')) =
              Function.update (fun r' => stageArrivals tp.W (stage r')) r 3 := by
            funext r'; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
            · simp [Function.update_of_ne h]
          rw [hfn]
          have := sum_finRange_update (fun r' => stageArrivals tp.W (stage r')) r 3
          have h2 : stageArrivals tp.W (stage r) = 2 := by unfold stageArrivals; split_ifs <;> omega
          omega
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, show 4 * tp.W + 10 = 4 * tp.W + 8 + 2 by omega, cursorOfStage_eval_mid2]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := lift_pendingValid_append_nonDeliv inv (fun _ _ _ h => by cases h)
              (fun _ _ r' _ _ => by have := hall2 r'; simp [arriveStage] at this; omega)
              (fun o ho r' hown hge hle => by
                have hne : r' ≠ r := fun heq => hnoPend o ho (heq ▸ hown)
                rw [Function.update_of_ne hne]; exact ⟨hge, hle⟩)
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, arriveEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h4w9] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', h1, _, hnot⟩ | hdel
              · have := inv_no_call1_pending_when_all_mid1 inv (fun r'' => by have := hall2 r''; simp [arriveStage] at this; omega) o' ho'
                obtain ⟨r'', _, tw, htws, hown'', _, htwg⟩ := this
                have hrr : r'' = r' := rankAgent_inj (hown''.symm.trans h1); subst hrr
                exact False.elim (hnot ⟨tw, htws, htwg⟩)
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd' ⊢; split_ifs at hd' ⊢ <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', h1, h2, tw, htws, htw⟩ | hdel
              · exact Or.inl ⟨o', ho', h1, h2, tw, htws, hist_getElem?_append_left htw⟩
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 3
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, (fun h => by cases h), (fun h => by cases h), ?_⟩
                · have hlen : (s.history ++ [Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩]).length =
                      s.history.length + 1 := by simp
                  rw [← hlen, List.take_length, histArrivals_append_arrive, if_pos rfl, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · intro _ d
                  obtain ⟨idel, st', tw', htws, hsti, hira, htw, hst, hdel⟩ := hallDeliv2 d
                  exact ⟨idel, st', tw', htws, hsti, hira,
                    hist_getElem?_append_left htw, hist_getElem?_append_left hst, hist_getElem?_append_left hdel⟩
              · have hr'' : arriveStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · simp [arriveStage]; omega
                    · simp [arriveStage]; omega
                    · exact absurd ⟨rfl, rfl⟩ h
                    · simp [arriveStage] at hr'; try omega
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              have hr'' : waitStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_arrive, inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [if_pos rfl, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · have hneA : rankAgent r ≠ rankAgent r' := fun heq => h (rankAgent_inj heq).symm
                rw [Function.update_of_ne h, if_neg hneA, Nat.add_zero]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single,
                arriveEv, Event.bump?, ↓reduceIte, SignalOp.apply, inv.barCount]
              exact hsum_step.symm
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨?_, fun _ _ _ _ hw => by cases hw⟩
              intro b hb hbc; simp only [arriveEv, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
              obtain ⟨jw, hjw, _, _⟩ := inv.roundWaited 2 (Or.inr (Or.inl rfl)) r (by simp [waitStage]; omega)
              refine ⟨participants tp.W, .shmem .release, by simp [launch], participants_nodup tp.W,
                rfl, mem_participants_iff.mpr ⟨r, rfl⟩, rfl, Or.inr ⟨.shmem .acquire, ?_⟩⟩
              rw [inv_trace_arrivals inv r, participants_length]
              have h2 : stageArrivals tp.W (stage r) = 2 := by unfold stageArrivals; split_ifs <;> omega
              rw [h2]; exact mem_trace_of_hist hjw rfl
            memSend := fun r' off hoff => by
              rw [hmemEq, inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 9 ≤ 4 * tp.W + 10 := by omega
                have h2 : 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [hmemEq, call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 4 * tp.W + 10 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 4 * tp.W + 10 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := fun q h1 h2 h3 h4 h5 => by rw [hmemEq]; exact inv.memFrame q h1 h2 h3 h4 h5 }
      · -- Round 3 wait (`4*W + 11 -> 4*W + 12`)
        cases hfire with
        | wait _ _ _ _ _ old hread henabled =>
        have hsucc : stage r + 1 = 4 * tp.W + 12 := by omega
        have hold : old = ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          simp only [Machine.count?, launch, barCounter, Option.some.injEq] at hread
          rw [← hread]; exact inv.barCount
        have hge3W : 3 * tp.W ≤ ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          rw [← hold]; exact henabled
        have hall3 := inv_all_arrived_of_sum_ge inv (Or.inr (Or.inr (Or.inl rfl))) hge3W
        have hnil := inv_no_pending_when_all_ge_mid2 inv hall3
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, show 4 * tp.W + 12 = 4 * tp.W + 8 + 4 by omega, cursorOfStage_eval_mid2]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, 3, Or.inr (Or.inr (Or.inl rfl)), rfl, by rw [Function.update_self, hsucc]; simp [waitStage]⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqJ).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqJ).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk3 : k = 3 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk3
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev2 := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev2
                    have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqI).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqI).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk3 : k = 3 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk3
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev2 := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev2
                    have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
                · rfl
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := fun o ho => by rw [hnil] at ho; cases ho
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, waitEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h4w11] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd' ⊢; split_ifs at hd' ⊢ <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              have hr'' : arriveStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 3
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, fun s' => ?_⟩
                · rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · obtain ⟨ra, hra, ha3, _, _, _⟩ := inv.roundArrived 3 (Or.inr (Or.inr (Or.inl rfl))) s' (hall3 s')
                  have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
                  refine ⟨ra, hralt, hist_getElem?_append_left hra, by rw [hist_take_append_left (by omega)]; exact ha3, ?_⟩
                  rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount s']
                  have := hall3 s'; simp only [arriveStage] at this; unfold stageArrivals; split_ifs <;> omega
              · have hr'' : waitStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · simp [waitStage]; omega
                    · simp [waitStage]; omega
                    · exact absurd ⟨rfl, rfl⟩ h
                    · simp [waitStage] at hr'; try omega
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_nonBump _ (fun ae hae => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [waitEv, Event.bump?]), inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, waitEv, Event.bump?, inv.barCount]
              apply sum_finRange_eq; intro r'
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨fun _ hb => by simp [waitEv, Event.bump?] at hb, ?_⟩
              intro cmp n m members hw hros
              simp only [waitEv, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              simp only [launch, ↓reduceIte, Option.some.injEq] at hros; subst hros
              refine ⟨mem_participants_iff.mpr ⟨r, rfl⟩, rfl, ?_, ?_⟩
              · rw [inv_trace_arrivals inv r]; unfold stageArrivals; split_ifs <;> omega
              · rw [inv_trace_arrivals inv r, participants_length]
                have h3 : stageArrivals tp.W (stage r) = 3 := by unfold stageArrivals; split_ifs <;> omega
                rw [h3]
            memSend := fun r' off hoff => by
              rw [inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 9 ≤ 4 * tp.W + 12 := by omega
                have h2 : 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 4 * tp.W + 12 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : ¬ 4 * tp.W + 13 ≤ 4 * tp.W + 12 := by omega
                have h2 : ¬ 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := inv.memFrame }
      · -- Round 4 arrive (`4*W + 13 -> 4*W + 14`)
        cases hfire with
        | bump _ _ old hread =>
        have hsucc : stage r + 1 = 4 * tp.W + 14 := by omega
        have hall3 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inr (Or.inl rfl))) (r := r) (by simp [waitStage]; omega)
        have hnil := inv_no_pending_when_all_ge_mid2 inv hall3
        have hmemEq : bumpMem (launch tp w).cells s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
        have hsum_step : ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r'))).sum =
            ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum + 1 := by
          have hfn : (fun r' => stageArrivals tp.W (Function.update stage r (stage r + 1) r')) =
              Function.update (fun r' => stageArrivals tp.W (stage r')) r 4 := by
            funext r'; by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
            · simp [Function.update_of_ne h]
          rw [hfn]
          have := sum_finRange_update (fun r' => stageArrivals tp.W (stage r')) r 4
          have h3 : stageArrivals tp.W (stage r) = 3 := by unfold stageArrivals; split_ifs <;> omega
          omega
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, show 4 * tp.W + 14 = 4 * tp.W + 8 + 6 by omega, cursorOfStage_eval_mid2]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, by rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := fun o ho => by rw [hnil] at ho; cases ho
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, arriveEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h4w13] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd' ⊢; split_ifs at hd' ⊢ <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 4
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, (fun h => by cases h), (fun h => by cases h), (fun h => by cases h)⟩
                have hlen : (s.history ++ [Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩]).length =
                    s.history.length + 1 := by simp
                rw [← hlen, List.take_length, histArrivals_append_arrive, if_pos rfl, inv.arrivalsCount r']
                unfold stageArrivals; split_ifs <;> omega
              · have hr'' : arriveStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · simp [arriveStage]; omega
                    · simp [arriveStage]; omega
                    · simp [arriveStage]; omega
                    · exact absurd ⟨rfl, rfl⟩ h
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              have hr'' : waitStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_arrive, inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [if_pos rfl, Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · have hneA : rankAgent r ≠ rankAgent r' := fun heq => h (rankAgent_inj heq).symm
                rw [Function.update_of_ne h, if_neg hneA, Nat.add_zero]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single,
                arriveEv, Event.bump?, ↓reduceIte, SignalOp.apply, inv.barCount]
              exact hsum_step.symm
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨?_, fun _ _ _ _ hw => by cases hw⟩
              intro b hb hbc; simp only [arriveEv, Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
              obtain ⟨jw, hjw, _, _⟩ := inv.roundWaited 3 (Or.inr (Or.inr (Or.inl rfl))) r (by simp [waitStage]; omega)
              refine ⟨participants tp.W, .shmem .release, by simp [launch], participants_nodup tp.W,
                rfl, mem_participants_iff.mpr ⟨r, rfl⟩, rfl, Or.inr ⟨.shmem .acquire, ?_⟩⟩
              rw [inv_trace_arrivals inv r, participants_length]
              have h3 : stageArrivals tp.W (stage r) = 3 := by unfold stageArrivals; split_ifs <;> omega
              rw [h3]; exact mem_trace_of_hist hjw rfl
            memSend := fun r' off hoff => by
              rw [hmemEq, inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 9 ≤ 4 * tp.W + 14 := by omega
                have h2 : 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [hmemEq, call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 4 * tp.W + 14 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [hmemEq, inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 4 * tp.W + 13 ≤ 4 * tp.W + 14 := by omega
                have h2 : 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := fun q h1 h2 h3 h4 h5 => by rw [hmemEq]; exact inv.memFrame q h1 h2 h3 h4 h5 }
      · -- Round 4 wait (`4*W + 15 -> 4*W + 16`)
        cases hfire with
        | wait _ _ _ _ _ old hread henabled =>
        have hsucc : stage r + 1 = 4 * tp.W + 16 := by omega
        have hold : old = ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          simp only [Machine.count?, launch, barCounter, Option.some.injEq] at hread
          rw [← hread]; exact inv.barCount
        have hge4W : 4 * tp.W ≤ ((List.finRange tp.W).map (fun r' => stageArrivals tp.W (stage r'))).sum := by
          rw [← hold]; exact henabled
        have hall4 := inv_all_arrived_of_sum_ge inv (Or.inr (Or.inr (Or.inr rfl))) hge4W
        have hnil := inv_no_pending_when_all_ge_mid2 inv (fun r' => by have := hall4 r'; simp [arriveStage] at this; omega)
        refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
        refine
          { stageLe := fun r' => by by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> [omega; exact inv.stageLe r']
            pcRank := fun r' => by
              dsimp only; by_cases h : r' = r
              · subst h; rw [Function.update_self, Function.update_self, hsucc, show 4 * tp.W + 16 = 4 * tp.W + 8 + 8 by omega, cursorOfStage_eval_mid2]
              · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
                rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
            pcOther := fun b hb => by
              dsimp only; have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
              rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
            histShape := lift_histShape inv trivial
              (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, 4, Or.inr (Or.inr (Or.inr rfl)), rfl, by rw [Function.update_self, hsucc]; simp [waitStage]⟩)))))))
            copy1Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy1Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            stage2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.stage2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            copy2Unique := fun i j r' hneW hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copy2Unique i j r' hneW hi' hj'
                · cases hbad
              · cases hbad
            waitUnique := fun i j r' k hk hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
                · exact inv.waitUnique i j r' k hk hi' hj'
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqJ).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqJ).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk4 : k = 4 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk4
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev2 := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev2
                    have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqI).1; subst hrEq
                  have hev := congrArg Emission.event (Occurrence.issued.inj heqI).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have hk4 : k = 4 := by have := r'.isLt; rcases hk with rfl | rfl | rfl | rfl <;> omega
                  subst hk4
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                  all_goals try cases h
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                  · have hr2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                    have hev2 := congrArg Emission.event (Occurrence.issued.inj h).2
                    simp only [waitEv, Event.wait.injEq] at hev2
                    have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
                · rfl
            deliv1Unique := lift_deliv1Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            deliv2Unique := lift_deliv2Unique_nonDeliv inv (fun _ _ _ h => by cases h)
            pendingValid := fun o ho => by rw [hnil] at ho; cases ho
            pendingStartNodup := inv.pendingStartNodup
            pendingNonemptyNodup1 := lift_pendingNonemptyNodup1 inv
            pendingNonemptyNodup2 := lift_pendingNonemptyNodup2 inv
            pendingBalance := fun t' => by
              rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, waitEv, inv.pendingBalance t']
            sent1Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent1 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent1, h4w15] at hd' ⊢; omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent1Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call1Deliv_append hdel)
            sent2Accounted := fun r' d' hd' => by
              have hlt' : d'.val < stageSent2 tp.W (stage r') := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hd'; unfold stageSent2 at hd' ⊢; split_ifs at hd' ⊢ <;> omega
                · rw [Function.update_of_ne h] at hd'; exact hd'
              rcases inv.sent2Accounted r' d' hlt' with ⟨o', ho', _⟩ | hdel
              · rw [hnil] at ho'; cases ho'
              · exact Or.inr (call2Deliv_append hdel)
            stage2Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 9 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr''; exact ⟨js, hist_getElem?_append_left hjs⟩
            copy1Witness := fun r' hr' => by
              have hr'' : 2 * tp.W + 5 ≤ stage r' := by
                by_cases h : r' = r <;> [subst h; skip] <;> [omega; (rw [Function.update_of_ne h] at hr'; exact hr')]
              obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr''; exact ⟨jc, hist_getElem?_append_left hjc⟩
            roundArrived := fun k hk r' hr' => by
              have hr'' : arriveStage tp.W k ≤ stage r' := by
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc] at hr'
                  rcases hk with rfl | rfl | rfl | rfl <;> (simp only [arriveStage] at hr' ⊢; omega)
                · rw [Function.update_of_ne h] at hr'; exact hr'
              exact lift_roundArrived_old inv (r := r) hk hr''
            roundWaited := fun k hk r' hr' => by
              by_cases h : r' = r ∧ k = 4
              · obtain ⟨rfl, rfl⟩ := h
                refine ⟨s.history.length, by simp, ?_, fun s' => ?_⟩
                · rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount r']
                  unfold stageArrivals; split_ifs <;> omega
                · obtain ⟨ra, hra, ha4, _, _, _⟩ := inv.roundArrived 4 (Or.inr (Or.inr (Or.inr rfl))) s' (hall4 s')
                  have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
                  refine ⟨ra, hralt, hist_getElem?_append_left hra, by rw [hist_take_append_left (by omega)]; exact ha4, ?_⟩
                  rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount s']
                  have := hall4 s'; simp only [arriveStage] at this; unfold stageArrivals; split_ifs; omega
              · have hr'' : waitStage tp.W k ≤ stage r' := by
                  by_cases hrEq : r' = r
                  · subst hrEq; rw [Function.update_self, hsucc] at hr'
                    rcases hk with rfl | rfl | rfl | rfl
                    · simp [waitStage]; omega
                    · simp [waitStage]; omega
                    · simp [waitStage]; omega
                    · exact absurd ⟨rfl, rfl⟩ h
                  · rw [Function.update_of_ne hrEq] at hr'; exact hr'
                exact lift_roundWaited_old inv hk hr''
            arrivalsCount := fun r' => by
              rw [histArrivals_append_nonBump _ (fun ae hae => by
                simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [waitEv, Event.bump?]), inv.arrivalsCount r']
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            barCount := by
              rw [trace_of_history_append _ s _ rfl]
              simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, waitEv, Event.bump?, inv.barCount]
              apply sum_finRange_eq; intro r'
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]; unfold stageArrivals; split_ifs <;> omega
              · rw [Function.update_of_ne h]
            rosterOk := fun w' => by
              rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
              refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨fun _ hb => by simp [waitEv, Event.bump?] at hb, ?_⟩
              intro cmp n m members hw hros
              simp only [waitEv, Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              simp only [launch, ↓reduceIte, Option.some.injEq] at hros; subst hros
              refine ⟨mem_participants_iff.mpr ⟨r, rfl⟩, rfl, ?_, ?_⟩
              · rw [inv_trace_arrivals inv r]; unfold stageArrivals; split_ifs <;> omega
              · rw [inv_trace_arrivals inv r, participants_length]
                have h4 : stageArrivals tp.W (stage r) = 4 := by unfold stageArrivals; split_ifs <;> omega
                rw [h4]
            memSend := fun r' off hoff => by
              rw [inv.memSend r' off hoff]
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 9 ≤ 4 * tp.W + 16 := by omega
                have h2 : 2 * tp.W + 9 ≤ stage r' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memRecv := fun s' d' k hk => by
              rw [call1Deliv_append_nonDeliv (fun _ _ _ h => by cases h),
                  call2Deliv_append_nonDeliv (fun _ _ _ h => by cases h)]
              exact inv.memRecv s' d' k hk
            memOut1 := fun d' s' i hi j hj => by
              rw [inv.memOut1 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 2 * tp.W + 5 ≤ 4 * tp.W + 16 := by omega
                have h2 : 2 * tp.W + 5 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memOut2 := fun d' s' i hi j hj => by
              rw [inv.memOut2 d' s' i hi j hj]
              by_cases h : d' = r
              · subst h; rw [Function.update_self, hsucc]
                have h1 : 4 * tp.W + 13 ≤ 4 * tp.W + 16 := by omega
                have h2 : 4 * tp.W + 13 ≤ stage d' := by omega
                simp [h1, h2]
              · rw [Function.update_of_ne h]
            memFrame := inv.memFrame }
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hoMem : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' ho' => by rw [outstanding]; simp at ho' ⊢; tauto
    rcases inv.pendingValid o hoMem with
      ⟨r₀, d₀, hown, htrO, hvals, hstlt, hstget, hnotTw, hdlt, hle2w1, hnd0⟩ |
      ⟨r₀, d₀, tw₀, htws, hown, htrO, hvals, hstlt, htwget, hstget, hdlt, hge9, hle9, hnd0, hall6⟩
    · -- Delivery of a Call-1 transfer `(r₀, d₀)`
      rcases o with ⟨actor, tr, stO, vals⟩
      dsimp only at hown htrO hvals hstlt hstget hnotTw hdlt hnd0
      subst hown; subst htrO; subst hvals
      simp only [Params.putTransfer, Option.some.injEq] at bound; subst bound
      have hmeas : workMeasure tp stage
          { s with
            mem := deliverMemory (launch tp w).cells s.toMachine ⟨rankAgent r₀, tp.p1.putTransfer r₀ d₀, stO, none⟩
              ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩ old,
            pending := pre ++ post,
            history := s.history ++ [.delivered (rankAgent r₀) (tp.p1.putTransfer r₀ d₀) stO] } <
          workMeasure tp stage s := by
        unfold workMeasure; rw [outstanding]; simp
      have hC1Now : Call1Deliv tp (s.history ++ [.delivered (rankAgent r₀) (tp.p1.putTransfer r₀ d₀) stO]) r₀ d₀ := by
        refine ⟨s.history.length, stO, hstlt, by simp, fun ⟨tw, htws', htw⟩ => ?_⟩
        rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
        · exact hnotTw ⟨tw, htws', htw'⟩
        · omega
      have hC1Other : ∀ s' d' : Fin tp.W, 0 < tp.count1 s' d' → (s', d') ≠ (r₀, d₀) →
          (Call1Deliv tp (s.history ++ [.delivered (rankAgent r₀) (tp.p1.putTransfer r₀ d₀) stO]) s' d' ↔
            Call1Deliv tp s.history s' d') := by
        intro s' d' hpos hne
        constructor
        · rintro ⟨i, st', hsti, hi, hnot⟩
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
          · exact ⟨i, st', hsti, hi', fun ⟨tw, h1, h2⟩ => hnot ⟨tw, h1, hist_getElem?_append_left h2⟩⟩
          · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heq
            obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
            exact False.elim (hne rfl)
        · exact call1Deliv_append
      have hC2Same : ∀ s' d' : Fin tp.W,
          Call2Deliv tp (s.history ++ [.delivered (rankAgent r₀) (tp.p1.putTransfer r₀ d₀) stO]) s' d' ↔
            Call2Deliv tp s.history s' d' := by
        intro s' d'; constructor
        · rintro ⟨i, st', tw', htws', hsti', htw', hi⟩
          rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, heq⟩
          · rcases hist_getElem?_append_cases htw' with ⟨_, htw''⟩ | ⟨rfl, _⟩
            · exact ⟨i, st', tw', htws', hsti', htw'', hi'⟩
            · omega
          · obtain ⟨h1, _, h3⟩ := Occurrence.delivered.inj heq
            have hrEq : s' = r₀ := rankAgent_inj h1; subst hrEq; subst h3
            rcases hist_getElem?_append_cases htw' with ⟨_, htw''⟩ | ⟨rfl, _⟩
            · exact False.elim (hnotTw ⟨tw', htws', htw''⟩)
            · omega
        · exact call2Deliv_append
      refine ⟨stage, ?_, hmeas⟩
      refine
        { stageLe := inv.stageLe
          pcRank := inv.pcRank
          pcOther := inv.pcOther
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw, hjw, hget⟩ |
                ⟨r', hx, hst, jw, hjw, hget⟩ | ⟨r', hx, hst, jw, hjw, hget⟩ |
                ⟨r', d', hx, hd', hnot⟩ | ⟨r', d', hx, hd', js, hjs, hget⟩ |
                ⟨r', hx, harr⟩ | ⟨r', k, hk, hx, hst⟩ |
                ⟨r', d', st', hsti', hx, hd', hstget', hnot⟩ |
                ⟨r', d', st', tw', htws', hsti', hx, hd', htwget', hstget', js, hjs, hjsget⟩
              · exact Or.inl h1
              · exact Or.inr (Or.inl ⟨r', hx, hst, jw, hjw, hist_getElem?_append_left hget⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨r', hx, hst, jw, hjw, hist_getElem?_append_left hget⟩))
              · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, hst, jw, hjw, hist_getElem?_append_left hget⟩)))
              · refine inr2 (inr2 (Or.inl ⟨r', d', hx, hd', ?_⟩))
                rintro ⟨tw, htwi, htw⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnot ⟨tw, htwi, htw'⟩
                · omega
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', d', hx, hd', js, hjs, hist_getElem?_append_left hget⟩)))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, harr⟩))))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, hx, hst⟩)))))))
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                  ⟨r', d', st', hsti', hx, hd', hist_getElem?_append_left hstget', ?_⟩))))))))
                rintro ⟨tw, htws', htw⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnot ⟨tw, htws', htw'⟩
                · omega
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
                  ⟨r', d', st', tw', htws', hsti', hx, hd', hist_getElem?_append_left htwget',
                    hist_getElem?_append_left hstget', js, hjs, hist_getElem?_append_left hjsget⟩))))))))
            · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                ⟨r₀, d₀, stO, hstlt, rfl, hdlt, hist_getElem?_append_left hstget, ?_⟩))))))))
              rintro ⟨tw, htws', htw⟩
              rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
              · exact hnotTw ⟨tw, htws', htw'⟩
              · omega
          copy1Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy1Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          stage2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.stage2Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          copy2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy2Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          waitUnique := fun i j r' k hk hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.waitUnique i j r' k hk hi' hj'
              · cases hbad
            · cases hbad
          deliv1Unique := fun i j r' d' s₁ s₂ hpos hi hnot₁ hj hnot₂ => by
            rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨hjlt, hj'⟩ | ⟨rfl, heqJ⟩
              · exact inv.deliv1Unique i j r' d' s₁ s₂ hpos hi'
                  (fun ⟨tw, h1, h2⟩ => hnot₁ ⟨tw, h1, hist_getElem?_append_left h2⟩) hj'
                  (fun ⟨tw, h1, h2⟩ => hnot₂ ⟨tw, h1, hist_getElem?_append_left h2⟩)
              · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heqJ
                obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
                have hst1lt : s₁ < i := by
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                exact False.elim (hnd0 hpos ⟨i, s₁, hst1lt, hi', fun ⟨tw, h1, h2⟩ => hnot₁ ⟨tw, h1, hist_getElem?_append_left h2⟩⟩)
            · rcases hist_getElem?_append_cases hj with ⟨hjlt, hj'⟩ | ⟨rfl, _⟩
              · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heqI
                obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
                have hst2lt : s₂ < j := by
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                exact False.elim (hnd0 hpos ⟨j, s₂, hst2lt, hj', fun ⟨tw, h1, h2⟩ => hnot₂ ⟨tw, h1, hist_getElem?_append_left h2⟩⟩)
              · rfl
          deliv2Unique := fun i j r' d' s₁ s₂ tw₁ tw₂ hpos h1 htw₁ hi h2 htw₂ hj => by
            rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨hjlt, hj'⟩ | ⟨rfl, heqJ⟩
              · have hst1lt : s₁ < s.history.length := by
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hilt
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hilt
                have hst2lt : s₂ < s.history.length := by
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hjlt
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hjlt
                rcases hist_getElem?_append_cases htw₁ with ⟨_, htw₁'⟩ | ⟨rfl, _⟩
                · rcases hist_getElem?_append_cases htw₂ with ⟨_, htw₂'⟩ | ⟨rfl, _⟩
                  · exact inv.deliv2Unique i j r' d' s₁ s₂ tw₁ tw₂ hpos h1 htw₁' hi' h2 htw₂' hj'
                  · omega
                · omega
              · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj heqJ
                have hrr : r' = r₀ := rankAgent_inj hrEq; subst hrr; subst hstEq
                rcases hist_getElem?_append_cases htw₂ with ⟨_, htw₂'⟩ | ⟨rfl, _⟩
                · exact False.elim (hnotTw ⟨tw₂, h2, htw₂'⟩)
                · omega
            · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj heqI
              have hrr : r' = r₀ := rankAgent_inj hrEq; subst hrr; subst hstEq
              rcases hist_getElem?_append_cases htw₁ with ⟨_, htw₁'⟩ | ⟨rfl, _⟩
              · exact False.elim (hnotTw ⟨tw₁, h1, htw₁'⟩)
              · omega
          pendingValid := fun o' ho' => by
            rcases inv.pendingValid o' (hsub o' ho') with
              ⟨r', d', h1, h2, h3, h4, h5, hnot, h6, h7, h8⟩ |
              ⟨r', d', tw', htws', h1, h2, h3, h4, htwg', h5, h6, hge9', hle9', h8, hall6'⟩
            · refine Or.inl ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, h6, h7, ?_⟩
              · rintro ⟨tw, htws', htw⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnot ⟨tw, htws', htw'⟩
                · omega
              · intro hpos
                by_cases heq : (r', d') = (r₀, d₀)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
                  have hsame : o' = ⟨rankAgent r', tp.p1.putTransfer r' d', stO, none⟩ :=
                    inv.pendingNonemptyNodup1 o' (hsub o' ho') _ hoMem r' d' hpos h1 h2 hnot rfl rfl hnotTw
                  have hnd := inv.pendingStartNodup
                  rw [outstanding, List.map_append, List.map_cons, List.nodup_append] at hnd
                  rcases List.mem_append.mp ho' with hpre | hpost
                  · exact False.elim (hnd.2.2 stO (List.mem_map.mpr ⟨o', hpre, congrArg Outstanding.start hsame⟩) stO List.mem_cons_self rfl)
                  · exact False.elim ((List.nodup_cons.mp hnd.2.1).1 (List.mem_map.mpr ⟨o', hpost, congrArg Outstanding.start hsame⟩))
                · rw [hC1Other r' d' hpos heq]; exact h8 hpos
            · have := hall6' r₀; omega
          pendingStartNodup := by
            have hnd := inv.pendingStartNodup
            rw [outstanding, List.map_append, List.map_cons] at hnd; rw [List.map_append]
            exact hnd.sublist (List.Sublist.append (List.Sublist.refl _) (List.sublist_cons_self _ _))
          pendingNonemptyNodup1 := fun o₁ ho₁ o₂ ho₂ =>
            lift_pendingNonemptyNodup1 inv o₁ (hsub o₁ ho₁) o₂ (hsub o₂ ho₂)
          pendingNonemptyNodup2 := fun o₁ ho₁ o₂ ho₂ =>
            lift_pendingNonemptyNodup2 inv o₁ (hsub o₁ ho₁) o₂ (hsub o₂ ho₂)
          pendingBalance := fun t' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, List.countP_append]
            have hbal := inv.pendingBalance t'
            rw [outstanding, List.countP_append, List.countP_cons] at hbal
            by_cases ht : tp.p1.putTransfer r₀ d₀ = t'
            · subst ht; simp at hbal ⊢; omega
            · simp [ht] at hbal ⊢; omega
          sent1Accounted := fun r' d' hd' => by
            rcases inv.sent1Accounted r' d' hd' with ⟨o', ho', h1, h2, hnot⟩ | hdel
            · rw [outstanding] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
              rcases ho' with hpre | rfl | hpost
              · refine Or.inl ⟨o', List.mem_append_left _ hpre, h1, h2, fun ⟨tw, htws', htw⟩ => ?_⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                · exact hnot ⟨tw, htws', htw'⟩
                · cases hbad
              · dsimp only at h1 h2; have hrEq : r' = r₀ := rankAgent_inj h1.symm; subst hrEq
                refine Or.inr ⟨s.history.length, stO, hstlt, by rw [← h2]; simp, fun ⟨tw, htws', htw⟩ => ?_⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnotTw ⟨tw, htws', htw'⟩
                · omega
              · refine Or.inl ⟨o', List.mem_append_right _ hpost, h1, h2, fun ⟨tw, htws', htw⟩ => ?_⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨_, hbad⟩
                · exact hnot ⟨tw, htws', htw'⟩
                · cases hbad
            · exact Or.inr (call1Deliv_append hdel)
          sent2Accounted := fun r' d' hd' => by
            rcases inv.sent2Accounted r' d' hd' with ⟨o', ho', h1, h2, tw, htws', htw⟩ | hdel
            · rw [outstanding] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
              rcases ho' with hpre | rfl | hpost
              · exact Or.inl ⟨o', List.mem_append_left _ hpre, h1, h2, tw, htws', hist_getElem?_append_left htw⟩
              · dsimp only at h1 htws'; have hrEq : r' = r₀ := rankAgent_inj h1.symm; subst hrEq
                exact False.elim (hnotTw ⟨tw, htws', htw⟩)
              · exact Or.inl ⟨o', List.mem_append_right _ hpost, h1, h2, tw, htws', hist_getElem?_append_left htw⟩
            · exact Or.inr (call2Deliv_append hdel)
          stage2Witness := fun r' hr' => by
            obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr'; exact ⟨js, hist_getElem?_append_left hjs⟩
          copy1Witness := fun r' hr' => by
            obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr'; exact ⟨jc, hist_getElem?_append_left hjc⟩
          roundArrived := fun k hk r' hr' => lift_roundArrived_old inv (r := r₀) hk hr'
          roundWaited := fun k hk r' hr' => lift_roundWaited_old inv hk hr'
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun ae hae => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
              simp [Event.bump?, Params.putTransfer, barCounter])]
            exact inv.arrivalsCount r'
          barCount := by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, Event.bump?, Params.putTransfer]
            rw [if_neg (by simp [barCounter])]; exact inv.barCount
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
            exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
              (fun b hb => by simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [Counter.IsBarrier])
              (fun _ _ _ _ hw => by cases hw)
          memSend := fun r' off hoff => by
            rw [deliverMemory_putTransfer_frame tp.p1 (launch tp w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memSend r' off hoff
            · intro _ _ hcell; have := congrArg Addr.region hcell; simp [sendAddr, Params.recvCell, recvAddr] at this
          memRecv := fun s' d' k hk => by
            rw [hC2Same s' d']
            -- Nobody can have a Call-2 delivery yet because `stage r₀ ≤ 2*W + 1`!
            have hnoC2 : ¬ Call2Deliv tp s.history s' d' := by
              rintro ⟨i2, st2, tw2, htws2, hsti2, htw2, hi2⟩
              have hst2_ge8 : 2 * tp.W + 8 ≤ stage s' := by
                rcases inv.histShape tw2 _ htw2 with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                  ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨r'', k', hk', h, hst'⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
                all_goals try cases h
                · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
                · have hr2 : r'' = s' := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hr2
                  have hev := congrArg Emission.event (Occurrence.issued.inj h).2
                  simp only [waitEv, Event.wait.injEq] at hev
                  have := r''.isLt; rcases hk' with rfl | rfl | rfl | rfl <;> (simp only [waitStage] at hst'; omega)
              have hall2 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inl rfl)) (r := s') (by simp [waitStage]; omega)
              have := hall2 r₀; simp [arriveStage] at this; omega
            simp only [hnoC2, and_false, ↓reduceIte]
            by_cases heq : (s', d') = (r₀, d₀) ∧ k < tp.count1 r₀ d₀ * tp.H
            · obtain ⟨hpair, hk1⟩ := heq
              obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpair
              rw [if_pos ⟨hk1, hC1Now⟩]
              change (deliverMemory (launch tp w).cells s.toMachine _ _ _).cell (tp.p1.recvCell s' d' k) = _
              rw [deliverMemory_putTransfer_hit tp.p1 cap1 width (launch tp w).cells s.toMachine s' d' stO old hk1]
              by_cases hlt2 : tp.p1.sendOffset s' d' * tp.H + k < tp.p2.totalSend s' * tp.H
              · have hms := inv.memSend s' (tp.p1.sendOffset s' d' * tp.H + k) hlt2
                have hnot9 : ¬ 2 * tp.W + 9 ≤ stage s' := by omega
                simp only [hnot9, ↓reduceIte] at hms
                exact hms
              · apply inv.memFrame
                · intro r'' off'' hoff'' hcell
                  have hrEq : s' = r'' := Fin.ext (Space.global.inj (congrArg Addr.space hcell))
                  subst hrEq
                  have hoffEq : tp.p1.sendOffset s' d' * tp.H + k = off'' := congrArg Addr.offset hcell
                  omega
                · intro _ _ _ _ h; have := congrArg Addr.region h; simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at this
                · intro _ _ _ _ h; have := congrArg Addr.region h; simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at this
                · intro _ _ _ _ _ _ h; have := congrArg Addr.region h; simp [Params.sendCell, sendAddr, regAddr] at this
                · intro _ _ _ _ _ _ h; have := congrArg Addr.region h; simp [Params.sendCell, sendAddr, regAddr] at this
            · have hframe : (deliverMemory (launch tp w).cells s.toMachine ⟨rankAgent r₀, tp.p1.putTransfer r₀ d₀, stO, none⟩
                  ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩ old).cell
                    (recvAddr d' (s'.val * tp.M * tp.H + k)) =
                  s.mem.cell (recvAddr d' (s'.val * tp.M * tp.H + k)) := by
                apply deliverMemory_putTransfer_frame tp.p1 (launch tp w).cells s.toMachine r₀ d₀ stO old
                intro k' hk' hcell
                have hdEq : d' = d₀ := Fin.ext (Space.global.inj (congrArg Addr.space hcell))
                subst hdEq
                have hoffEq : s'.val * tp.M * tp.H + k = r₀.val * tp.M * tp.H + k' := congrArg Addr.offset hcell
                have hklt : k < tp.M * tp.H := by
                  rcases hk with hk1 | hk2
                  · exact lt_of_lt_of_le hk1 (Nat.mul_le_mul_right tp.H (cap1 s' d'))
                  · exact lt_of_lt_of_le hk2 (Nat.mul_le_mul_right tp.H (cap2 s' d'))
                have hk'lt : k' < tp.M * tp.H := lt_of_lt_of_le hk' (Nat.mul_le_mul_right tp.H (cap1 r₀ d'))
                have hsEq : s' = r₀ := by
                  apply Fin.ext
                  have hdiv1 : (s'.val * tp.M * tp.H + k) / (tp.M * tp.H) = s'.val := by
                    rw [Nat.mul_assoc, Nat.mul_comm s'.val, Nat.mul_add_div (lt_of_le_of_lt (Nat.zero_le k) hklt),
                        Nat.div_eq_of_lt hklt, Nat.add_zero]
                  have hdiv2 : (r₀.val * tp.M * tp.H + k') / (tp.M * tp.H) = r₀.val := by
                    rw [Nat.mul_assoc, Nat.mul_comm r₀.val, Nat.mul_add_div (lt_of_le_of_lt (Nat.zero_le k') hk'lt),
                        Nat.div_eq_of_lt hk'lt, Nat.add_zero]
                  rw [← hdiv1, hoffEq, hdiv2]
                subst hsEq
                have hkEq : k = k' := by omega
                exact heq ⟨rfl, hkEq ▸ hk'⟩
              rw [hframe]
              have hprev := inv.memRecv s' d' k hk
              simp only [hnoC2, and_false, ↓reduceIte] at hprev
              rw [hprev]
              by_cases hk1 : k < tp.count1 s' d' * tp.H
              · have hne : (s', d') ≠ (r₀, d₀) := fun hp => heq ⟨hp, by obtain ⟨rfl, rfl⟩ := Prod.mk.inj hp; exact hk1⟩
                have hpos1 : 0 < tp.count1 s' d' :=
                  Nat.pos_of_ne_zero (fun h0 => by rw [h0, Nat.zero_mul] at hk1; omega)
                rw [hC1Other s' d' hpos1 hne]
              · simp [hk1]
          memOut1 := fun d' s' i hi j hj => by
            rw [deliverMemory_putTransfer_frame tp.p1 (launch tp w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memOut1 d' s' i hi j hj
            · intro _ _ h; have := congrArg Addr.region h; simp [regAddr, Params.recvCell, recvAddr] at this
          memOut2 := fun d' s' i hi j hj => by
            rw [deliverMemory_putTransfer_frame tp.p1 (launch tp w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memOut2 d' s' i hi j hj
            · intro _ _ h; have := congrArg Addr.region h; simp [regAddr, Params.recvCell, recvAddr] at this
          memFrame := fun q hns hnr1 hnr2 hno1 hno2 => by
            rw [deliverMemory_putTransfer_frame tp.p1 (launch tp w).cells s.toMachine r₀ d₀ stO old (fun k' hk' => hnr1 r₀ d₀ k' hk')]
            exact inv.memFrame q hns hnr1 hnr2 hno1 hno2 }
    · -- Delivery of a Call-2 transfer `(r₀, d₀)`
      rcases o with ⟨actor, tr, stO, vals⟩
      dsimp only at htws hown htrO hvals hstlt htwget hstget hdlt hge9 hle9 hnd0 hall6
      subst hown; subst htrO; subst hvals
      simp only [Params.putTransfer, Option.some.injEq] at bound; subst bound
      obtain ⟨js₀, hjs₀, hjs₀lt⟩ : ∃ js < stO,
          s.history[js]? = some (Occurrence.segment (rankAgent r₀) (tp.p2.stageSendReads r₀ "input2") (tp.p2.stageSendWrites r₀)) := by
        rcases inv.histShape stO _ hstget with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
          ⟨r', _, h, _, hnotTw⟩ | ⟨r', _, h, _, js, hjslt, hjs⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
          ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, _, h, _⟩
        all_goals try cases h
        · have hrr : r' = r₀ := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hrr
          exact False.elim (hnotTw ⟨tw₀, htws, htwget⟩)
        · have hrr : r' = r₀ := rankAgent_inj (Occurrence.issued.inj h).1.symm; subst hrr
          exact ⟨js, hjslt, hjs⟩
        · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
        · have := congrArg Emission.event (Occurrence.issued.inj h).2; cases this
      have hmeas : workMeasure tp stage
          { s with
            mem := deliverMemory (launch tp w).cells s.toMachine ⟨rankAgent r₀, tp.p2.putTransfer r₀ d₀, stO, none⟩
              ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩ old,
            pending := pre ++ post,
            history := s.history ++ [.delivered (rankAgent r₀) (tp.p2.putTransfer r₀ d₀) stO] } <
          workMeasure tp stage s := by
        unfold workMeasure; rw [outstanding]; simp
      have hC2Now : Call2Deliv tp (s.history ++ [.delivered (rankAgent r₀) (tp.p2.putTransfer r₀ d₀) stO]) r₀ d₀ :=
        ⟨s.history.length, stO, tw₀, htws, hstlt, hist_getElem?_append_left htwget, by simp⟩
      have hC2Other : ∀ s' d' : Fin tp.W, 0 < tp.count2 s' d' → (s', d') ≠ (r₀, d₀) →
          (Call2Deliv tp (s.history ++ [.delivered (rankAgent r₀) (tp.p2.putTransfer r₀ d₀) stO]) s' d' ↔
            Call2Deliv tp s.history s' d') := by
        intro s' d' hpos hne
        constructor
        · rintro ⟨i, st', tw', htws', hsti', htw', hi⟩
          rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, heq⟩
          · rcases hist_getElem?_append_cases htw' with ⟨_, htw''⟩ | ⟨rfl, _⟩
            · exact ⟨i, st', tw', htws', hsti', htw'', hi'⟩
            · omega
          · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heq
            obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
            exact False.elim (hne rfl)
        · exact call2Deliv_append
      have hC1Same : ∀ s' d' : Fin tp.W,
          Call1Deliv tp (s.history ++ [.delivered (rankAgent r₀) (tp.p2.putTransfer r₀ d₀) stO]) s' d' ↔
            Call1Deliv tp s.history s' d' := by
        intro s' d'; constructor
        · rintro ⟨i, st', hsti', hi, hnot⟩
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
          · exact ⟨i, st', hsti', hi', fun ⟨tw, h1, h2⟩ => hnot ⟨tw, h1, hist_getElem?_append_left h2⟩⟩
          · obtain ⟨h1, _, h3⟩ := Occurrence.delivered.inj heq
            have hrEq : s' = r₀ := rankAgent_inj h1; subst hrEq; subst h3
            exact False.elim (hnot ⟨tw₀, htws, hist_getElem?_append_left htwget⟩)
        · exact call1Deliv_append
      refine ⟨stage, ?_, hmeas⟩
      refine
        { stageLe := inv.stageLe
          pcRank := inv.pcRank
          pcOther := inv.pcOther
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw, hjw, hget⟩ |
                ⟨r', hx, hst, jw, hjw, hget⟩ | ⟨r', hx, hst, jw, hjw, hget⟩ |
                ⟨r', d', hx, hd', hnot⟩ | ⟨r', d', hx, hd', js, hjs, hget⟩ |
                ⟨r', hx, harr⟩ | ⟨r', k, hk, hx, hst⟩ |
                ⟨r', d', st', hsti', hx, hd', hstget', hnot⟩ |
                ⟨r', d', st', tw', htws', hsti', hx, hd', htwget', hstget', js, hjs, hjsget⟩
              · exact Or.inl h1
              · exact Or.inr (Or.inl ⟨r', hx, hst, jw, hjw, hist_getElem?_append_left hget⟩)
              · exact Or.inr (Or.inr (Or.inl ⟨r', hx, hst, jw, hjw, hist_getElem?_append_left hget⟩))
              · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, hst, jw, hjw, hist_getElem?_append_left hget⟩)))
              · refine inr2 (inr2 (Or.inl ⟨r', d', hx, hd', ?_⟩))
                rintro ⟨tw, htwi, htw⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnot ⟨tw, htwi, htw'⟩
                · omega
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', d', hx, hd', js, hjs, hist_getElem?_append_left hget⟩)))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, harr⟩))))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, hx, hst⟩)))))))
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                  ⟨r', d', st', hsti', hx, hd', hist_getElem?_append_left hstget', ?_⟩))))))))
                rintro ⟨tw, htws', htw⟩
                rcases hist_getElem?_append_cases htw with ⟨_, htw'⟩ | ⟨rfl, _⟩
                · exact hnot ⟨tw, htws', htw'⟩
                · omega
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
                  ⟨r', d', st', tw', htws', hsti', hx, hd', hist_getElem?_append_left htwget',
                    hist_getElem?_append_left hstget', js, hjs, hist_getElem?_append_left hjsget⟩))))))))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
                ⟨r₀, d₀, stO, tw₀, htws, hstlt, rfl, hdlt, hist_getElem?_append_left htwget,
                  hist_getElem?_append_left hstget, js₀, hjs₀, hist_getElem?_append_left hjs₀lt⟩))))))))
          copy1Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy1Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          stage2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.stage2Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          copy2Unique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copy2Unique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          waitUnique := fun i j r' k hk hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.waitUnique i j r' k hk hi' hj'
              · cases hbad
            · cases hbad
          deliv1Unique := fun i j r' d' s₁ s₂ hpos hi hnot₁ hj hnot₂ => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
              · exact inv.deliv1Unique i j r' d' s₁ s₂ hpos hi'
                  (fun ⟨tw, h1, h2⟩ => hnot₁ ⟨tw, h1, hist_getElem?_append_left h2⟩) hj'
                  (fun ⟨tw, h1, h2⟩ => hnot₂ ⟨tw, h1, hist_getElem?_append_left h2⟩)
              · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj heqJ
                have hrr : r' = r₀ := rankAgent_inj hrEq; subst hrr; subst hstEq
                exact False.elim (hnot₂ ⟨tw₀, htws, hist_getElem?_append_left htwget⟩)
            · obtain ⟨hrEq, _, hstEq⟩ := Occurrence.delivered.inj heqI
              have hrr : r' = r₀ := rankAgent_inj hrEq; subst hrr; subst hstEq
              exact False.elim (hnot₁ ⟨tw₀, htws, hist_getElem?_append_left htwget⟩)
          deliv2Unique := fun i j r' d' s₁ s₂ tw₁ tw₂ hpos h1 htw₁ hi h2 htw₂ hj => by
            rcases hist_getElem?_append_cases hi with ⟨hilt, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨hjlt, hj'⟩ | ⟨rfl, heqJ⟩
              · have hst1lt : s₁ < s.history.length := by
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hilt
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hilt
                have hst2lt : s₂ < s.history.length := by
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hjlt
                  · rw [(Occurrence.delivered.inj h).2.2]; exact lt_trans hlt' hjlt
                rcases hist_getElem?_append_cases htw₁ with ⟨_, htw₁'⟩ | ⟨rfl, _⟩
                · rcases hist_getElem?_append_cases htw₂ with ⟨_, htw₂'⟩ | ⟨rfl, _⟩
                  · exact inv.deliv2Unique i j r' d' s₁ s₂ tw₁ tw₂ hpos h1 htw₁' hi' h2 htw₂' hj'
                  · omega
                · omega
              · obtain ⟨_, h2', _⟩ := Occurrence.delivered.inj heqJ
                obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2'
                have hst1lt : s₁ < i := by
                  rcases inv.histShape i _ hi' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                rcases hist_getElem?_append_cases htw₁ with ⟨_, htw₁'⟩ | ⟨rfl, _⟩
                · exact False.elim (hnd0 hpos ⟨i, s₁, tw₁, h1, hst1lt, htw₁', hi'⟩)
                · omega
            · rcases hist_getElem?_append_cases hj with ⟨hjlt, hj'⟩ | ⟨rfl, _⟩
              · obtain ⟨_, h2', _⟩ := Occurrence.delivered.inj heqI
                obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2'
                have hst2lt : s₂ < j := by
                  rcases inv.histShape j _ hj' with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
                    ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
                    ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
                  all_goals try cases h
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                  · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
                rcases hist_getElem?_append_cases htw₂ with ⟨_, htw₂'⟩ | ⟨rfl, _⟩
                · exact False.elim (hnd0 hpos ⟨j, s₂, tw₂, h2, hst2lt, htw₂', hj'⟩)
                · omega
              · rfl
          pendingValid := fun o' ho' => by
            rcases inv.pendingValid o' (hsub o' ho') with
              ⟨r', _, _, _, _, _, _, _, _, hle, _⟩ |
              ⟨r', d', tw', htws', h1, h2, h3, h4, htwg', h5, h6, hge9', hle9', h8, hall6'⟩
            · have := hall6 r'; omega
            · refine Or.inr ⟨r', d', tw', htws', h1, h2, h3, by simp; omega,
                hist_getElem?_append_left htwg', hist_getElem?_append_left h5, h6, hge9', hle9', ?_, hall6'⟩
              intro hpos
              by_cases heq : (r', d') = (r₀, d₀)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
                have hsame : o' = ⟨rankAgent r', tp.p2.putTransfer r' d', stO, none⟩ :=
                  inv.pendingNonemptyNodup2 o' (hsub o' ho') _ hoMem r' d' hpos h1 h2 ⟨tw', htws', htwg'⟩ rfl rfl ⟨tw₀, htws, htwget⟩
                have hnd := inv.pendingStartNodup
                rw [outstanding, List.map_append, List.map_cons, List.nodup_append] at hnd
                rcases List.mem_append.mp ho' with hpre | hpost
                · exact False.elim (hnd.2.2 stO (List.mem_map.mpr ⟨o', hpre, congrArg Outstanding.start hsame⟩) stO List.mem_cons_self rfl)
                · exact False.elim ((List.nodup_cons.mp hnd.2.1).1 (List.mem_map.mpr ⟨o', hpost, congrArg Outstanding.start hsame⟩))
              · rw [hC2Other r' d' hpos heq]; exact h8 hpos
          pendingStartNodup := by
            have hnd := inv.pendingStartNodup
            rw [outstanding, List.map_append, List.map_cons] at hnd; rw [List.map_append]
            exact hnd.sublist (List.Sublist.append (List.Sublist.refl _) (List.sublist_cons_self _ _))
          pendingNonemptyNodup1 := fun o₁ ho₁ o₂ ho₂ =>
            lift_pendingNonemptyNodup1 inv o₁ (hsub o₁ ho₁) o₂ (hsub o₂ ho₂)
          pendingNonemptyNodup2 := fun o₁ ho₁ o₂ ho₂ =>
            lift_pendingNonemptyNodup2 inv o₁ (hsub o₁ ho₁) o₂ (hsub o₂ ho₂)
          pendingBalance := fun t' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, List.countP_append]
            have hbal := inv.pendingBalance t'
            rw [outstanding, List.countP_append, List.countP_cons] at hbal
            by_cases ht : tp.p2.putTransfer r₀ d₀ = t'
            · subst ht; simp at hbal ⊢; omega
            · simp [ht] at hbal ⊢; omega
          sent1Accounted := fun r' d' hd' => by
            rcases inv.sent1Accounted r' d' hd' with ⟨o', ho', h1, _, hnot⟩ | hdel
            · have := inv_no_call1_pending_when_all_mid1 inv (fun r'' => by have := hall6 r''; omega) o' ho'
              obtain ⟨r'', _, tw, htws', hown'', _, htwg⟩ := this
              have hrr : r'' = r' := rankAgent_inj (hown''.symm.trans h1); subst hrr
              exact False.elim (hnot ⟨tw, htws', htwg⟩)
            · exact Or.inr (call1Deliv_append hdel)
          sent2Accounted := fun r' d' hd' => by
            rcases inv.sent2Accounted r' d' hd' with ⟨o', ho', h1, h2, tw, htws', htw⟩ | hdel
            · rw [outstanding] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
              rcases ho' with hpre | rfl | hpost
              · exact Or.inl ⟨o', List.mem_append_left _ hpre, h1, h2, tw, htws', hist_getElem?_append_left htw⟩
              · dsimp only at h1 h2; have hrEq : r' = r₀ := rankAgent_inj h1.symm; subst hrEq
                exact Or.inr ⟨s.history.length, stO, tw₀, htws, hstlt, hist_getElem?_append_left htwget, by rw [← h2]; simp⟩
              · exact Or.inl ⟨o', List.mem_append_right _ hpost, h1, h2, tw, htws', hist_getElem?_append_left htw⟩
            · exact Or.inr (call2Deliv_append hdel)
          stage2Witness := fun r' hr' => by
            obtain ⟨js, hjs⟩ := inv.stage2Witness r' hr'; exact ⟨js, hist_getElem?_append_left hjs⟩
          copy1Witness := fun r' hr' => by
            obtain ⟨jc, hjc⟩ := inv.copy1Witness r' hr'; exact ⟨jc, hist_getElem?_append_left hjc⟩
          roundArrived := fun k hk r' hr' => lift_roundArrived_old inv (r := r₀) hk hr'
          roundWaited := fun k hk r' hr' => lift_roundWaited_old inv hk hr'
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun ae hae => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
              simp [Event.bump?, Params.putTransfer, barCounter])]
            exact inv.arrivalsCount r'
          barCount := by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, counterValue_append_single, Event.bump?, Params.putTransfer]
            rw [if_neg (by simp [barCounter])]; exact inv.barCount
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_some]
            exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
              (fun b hb => by simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [Counter.IsBarrier])
              (fun _ _ _ _ hw => by cases hw)
          memSend := fun r' off hoff => by
            rw [deliverMemory_putTransfer_frame tp.p2 (launch tp w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memSend r' off hoff
            · intro _ _ h; have := congrArg Addr.region h; simp [sendAddr, Params.recvCell, recvAddr] at this
          memRecv := fun s' d' k hk => by
            rw [hC1Same s' d']
            by_cases heq : (s', d') = (r₀, d₀) ∧ k < tp.count2 r₀ d₀ * tp.H
            · obtain ⟨hpair, hk2⟩ := heq
              obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpair
              rw [if_pos ⟨hk2, hC2Now⟩]
              change (deliverMemory (launch tp w).cells s.toMachine _ _ _).cell (tp.p2.recvCell s' d' k) = _
              rw [deliverMemory_putTransfer_hit tp.p2 cap2 width (launch tp w).cells s.toMachine s' d' stO old hk2]
              have hoff : tp.p2.sendOffset s' d' * tp.H + k < tp.p2.totalSend s' * tp.H := by
                have hle : tp.p2.sendOffset s' d' + tp.count2 s' d' ≤ tp.p2.totalSend s' :=
                  tp.p2.sendOffset_add_le_totalSend s' d'
                have hmul : (tp.p2.sendOffset s' d' + tp.count2 s' d') * tp.H ≤ tp.p2.totalSend s' * tp.H :=
                  Nat.mul_le_mul_right tp.H hle
                rw [Nat.add_mul] at hmul; omega
              have hms := inv.memSend s' (tp.p2.sendOffset s' d' * tp.H + k) hoff
              simp only [hge9, ↓reduceIte] at hms
              exact hms
            · have hframe : (deliverMemory (launch tp w).cells s.toMachine ⟨rankAgent r₀, tp.p2.putTransfer r₀ d₀, stO, none⟩
                  ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩ old).cell
                    (recvAddr d' (s'.val * tp.M * tp.H + k)) =
                  s.mem.cell (recvAddr d' (s'.val * tp.M * tp.H + k)) := by
                apply deliverMemory_putTransfer_frame tp.p2 (launch tp w).cells s.toMachine r₀ d₀ stO old
                intro k' hk' hcell
                have hdEq : d' = d₀ := Fin.ext (Space.global.inj (congrArg Addr.space hcell))
                subst hdEq
                have hoffEq : s'.val * tp.M * tp.H + k = r₀.val * tp.M * tp.H + k' := congrArg Addr.offset hcell
                have hklt : k < tp.M * tp.H := by
                  rcases hk with hk1 | hk2
                  · exact lt_of_lt_of_le hk1 (Nat.mul_le_mul_right tp.H (cap1 s' d'))
                  · exact lt_of_lt_of_le hk2 (Nat.mul_le_mul_right tp.H (cap2 s' d'))
                have hk'lt : k' < tp.M * tp.H := lt_of_lt_of_le hk' (Nat.mul_le_mul_right tp.H (cap2 r₀ d'))
                have hsEq : s' = r₀ := by
                  apply Fin.ext
                  have hdiv1 : (s'.val * tp.M * tp.H + k) / (tp.M * tp.H) = s'.val := by
                    rw [Nat.mul_assoc, Nat.mul_comm s'.val, Nat.mul_add_div (lt_of_le_of_lt (Nat.zero_le k) hklt),
                        Nat.div_eq_of_lt hklt, Nat.add_zero]
                  have hdiv2 : (r₀.val * tp.M * tp.H + k') / (tp.M * tp.H) = r₀.val := by
                    rw [Nat.mul_assoc, Nat.mul_comm r₀.val, Nat.mul_add_div (lt_of_le_of_lt (Nat.zero_le k') hk'lt),
                        Nat.div_eq_of_lt hk'lt, Nat.add_zero]
                  rw [← hdiv1, hoffEq, hdiv2]
                subst hsEq
                have hkEq : k = k' := by omega
                exact heq ⟨rfl, hkEq ▸ hk'⟩
              rw [hframe, inv.memRecv s' d' k hk]
              by_cases hk2 : k < tp.count2 s' d' * tp.H
              · have hne : (s', d') ≠ (r₀, d₀) := fun hp => heq ⟨hp, by obtain ⟨rfl, rfl⟩ := Prod.mk.inj hp; exact hk2⟩
                have hpos2 : 0 < tp.count2 s' d' :=
                  Nat.pos_of_ne_zero (fun h0 => by rw [h0, Nat.zero_mul] at hk2; omega)
                rw [hC2Other s' d' hpos2 hne]
              · simp [hk2]
          memOut1 := fun d' s' i hi j hj => by
            rw [deliverMemory_putTransfer_frame tp.p2 (launch tp w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memOut1 d' s' i hi j hj
            · intro _ _ h; have := congrArg Addr.region h; simp [regAddr, Params.recvCell, recvAddr] at this
          memOut2 := fun d' s' i hi j hj => by
            rw [deliverMemory_putTransfer_frame tp.p2 (launch tp w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memOut2 d' s' i hi j hj
            · intro _ _ h; have := congrArg Addr.region h; simp [regAddr, Params.recvCell, recvAddr] at this
          memFrame := fun q hns hnr1 hnr2 hno1 hno2 => by
            rw [deliverMemory_putTransfer_frame tp.p2 (launch tp w).cells s.toMachine r₀ d₀ stO old (fun k' hk' => hnr2 r₀ d₀ k' hk')]
            exact inv.memFrame q hns hnr1 hnr2 hno1 hno2 }

private theorem inv_of_run {tp : TwoParams} (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}
    (run : Run (launch tp w) ((launch tp w).initial init) cs f) :
    ∃ stage, StateInv tp init stage f := by
  suffices ∀ {s : Config PC}, (∃ stage, StateInv tp init stage s) →
      ∀ {cs' f'}, Run (launch tp w) s cs' f' → ∃ stage', StateInv tp init stage' f' from
    this ⟨fun _ => 0, inv_init tp init w⟩ run
  intro s hs cs' f' hrun
  induction hrun with
  | nil _ => exact hs
  | cons st _ ih =>
    obtain ⟨stage, inv⟩ := hs
    obtain ⟨stage', inv', _⟩ := inv_step cap1 cap2 width inv st
    exact ih ⟨stage', inv'⟩

/-! ## Headline S4 + S7 Theorems for Consecutive Two-Call Reuse -/

/-- `SoundLaunch` for consecutive two-call repaired D1. -/
theorem sound (tp : TwoParams) (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) (w : CellWrites) :
    SoundLaunch (launch tp w) where
  localNext a pc σ τ _ _ := by
    cases a with
    | cta c =>
      rcases c with ⟨rv, pid⟩
      cases pid with
      | nil => rfl
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil => dsimp only [launch]; split_ifs <;> rfl
          | cons _ _ => rfl
        | succ _ => rfl
    | rank _ | group _ _ | thread _ _ _ => rfl
  footprints a pc := by
    cases a with
    | cta c =>
      rcases c with ⟨rv, pid⟩
      cases pid with
      | nil => exact idleSeg_footprintSound _
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil =>
            dsimp only [launch]; split_ifs with hlt
            · cases pc with
              | copy1 => exact tp.p1.copyAllSeg_footprintSound width ⟨rv, hlt⟩ plainRegion_output1
              | send2 d =>
                cases d with
                | zero => exact tp.p2.stageSendSeg_footprintSound ⟨rv, hlt⟩ plainRegion_input2
                | succ _ => exact idleSeg_footprintSound _
              | copy2 => exact tp.p2.copyAllSeg_footprintSound width ⟨rv, hlt⟩ plainRegion_output2
              | _ => exact idleSeg_footprintSound _
            · exact idleSeg_footprintSound _
          | cons _ _ => exact idleSeg_footprintSound _
        | succ _ => exact idleSeg_footprintSound _
    | rank _ | group _ _ | thread _ _ _ => exact idleSeg_footprintSound _
  pidLength a c hstart hcta := by
    cases a with
    | cta c' =>
      have hceq := Option.some.inj hcta; subst hceq
      rcases c' with ⟨rv, pid⟩
      cases pid with
      | nil => simp [launch] at hstart
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil => rfl
          | cons _ _ => simp [launch] at hstart
        | succ _ => simp [launch] at hstart
    | rank _ | group _ _ | thread _ _ _ => simp [launch] at hstart
  groups a pc s h t k hnext := by
    cases a with
    | cta c =>
      rcases c with ⟨rv, pid⟩
      cases pid with
      | nil => cases hnext
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil =>
            dsimp only [launch] at hnext; split_ifs at hnext with hlt
            · cases pc with
              | send1 d =>
                dsimp only [rankProgram] at hnext; split_ifs at hnext
                · cases hnext; refine ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
                · cases hnext; refine ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
              | send2 d =>
                dsimp only [rankProgram] at hnext; split_ifs at hnext
                · cases hnext; refine ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
                · cases hnext; refine ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
              | midWait1 | copy1 | trailWait1 | midWait2 | copy2 | trailWait2 =>
                cases hnext; refine ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
              | done => cases hnext
            · cases hnext
          | cons _ _ => cases hnext
        | succ _ => cases hnext
    | rank _ | group _ _ | thread _ _ _ => cases hnext
  nestedPath init sched f run x hx y hy a hpx hpy := by
    obtain ⟨stage, inv⟩ := inv_of_run cap1 cap2 width run
    have hown : ∀ o ∈ f.history, o.program? = some a → o.owner = a ∧ ∃ r : Fin tp.W, a = rankAgent r := by
      intro o ho hpa
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
      have hi' : f.history[i]? = some f.history[i] := List.getElem?_eq_getElem hi
      rcases inv.histShape i _ hi' with ⟨r, heq⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ |
          ⟨r, d, heq, _⟩ | ⟨r, d, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, _, _, heq, _⟩ |
          ⟨r, d, st, _, heq, _⟩ | ⟨r, d, st, tw, _, _, heq, _⟩
      all_goals rw [heq] at hpa ⊢; simp [Occurrence.program?, Occurrence.owner] at hpa ⊢
      all_goals exact ⟨hpa, r, hpa.symm⟩
    obtain ⟨hxo, r, rfl⟩ := hown x hx hpx
    obtain ⟨hyo, _, _⟩ := hown y hy hpy
    rw [hxo, hyo]; exact Or.inl (by rfl)
  uniqueThreadPath init sched f run x hx y hy c g t hxo := by
    obtain ⟨stage, inv⟩ := inv_of_run cap1 cap2 width run
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    have hi' : f.history[i]? = some f.history[i] := List.getElem?_eq_getElem hi
    rcases inv.histShape i _ hi' with ⟨r, heq⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ |
        ⟨r, d, heq, _⟩ | ⟨r, d, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, _, _, heq, _⟩ |
        ⟨r, d, st, _, heq, _⟩ | ⟨r, d, st, tw, _, _, heq, _⟩
    all_goals rw [heq] at hxo; simp [Occurrence.owner, rankAgent] at hxo
  rosters init sched f run := by
    obtain ⟨_, inv⟩ := inv_of_run cap1 cap2 width run
    exact inv.rosterOk w

set_option maxHeartbeats 1500000 in
/-- Race freedom (`DRF`) for consecutive two-call reuse of ONE `AllToAllSingle2DContext`
at `reach = .global` (zero `CountingEdge`s; uses only M6 `BarrierCompletionEdge`,
`RoundEdge`, transfer initiation-to-delivery, and program order). -/
theorem drf (tp : TwoParams) (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) (w : CellWrites) (init : DistState) :
    DRF (launch tp w) init := by
  intro sched f run
  obtain ⟨stage, inv⟩ := inv_of_run cap1 cap2 width run
  -- Unified RoundEdge builder from `inv.roundWaited` (at `reach = .global`).
  have mkRoundEdge : ∀ (k : Nat) (hk : k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4)
      (s' d' : Fin tp.W) (ra jw : Nat) (p : Addr),
      ra < jw →
      f.history[ra]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', arriveEv, .noValue⟩) →
      histArrivals (f.history.take (ra + 1)) (rankAgent s') = k →
      f.history[jw]? = some (Occurrence.issued (rankAgent d') ⟨rankAgent d', waitEv (k * tp.W), .noValue⟩) →
      (∀ u : Fin tp.W, k ≤ histArrivals (f.history.take jw) (rankAgent u)) →
      RoundEdge (launch tp w) f.history p ra jw := by
    intro k hk s' d' ra jw p hraj hra ha1 hjw hallu
    have hkpos : 0 < k := by rcases hk with rfl | rfl | rfl | rfl <;> omega
    refine ⟨barCounter, rankAgent s', rankAgent d', .shmem .release, .shmem .acquire,
      participants tp.W, k, trivial, by simp [launch], participants_nodup tp.W,
      mem_participants_iff.mpr ⟨s', rfl⟩, mem_participants_iff.mpr ⟨d', rfl⟩,
      rfl, hkpos, hraj, by rw [hra]; rfl, by rw [hjw]; simp [waitEv, participants_length, Occurrence.event?],
      ?_, ?_, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, launch]⟩
    · intro occ hocc ae hae b hb hbc
      have hmemH : occ ∈ f.history := List.mem_of_mem_take hocc
      have hmemT : ae ∈ f.toMachine.trace := List.mem_filterMap.mpr ⟨occ, hmemH, hae⟩
      obtain ⟨⟨r'', hr''⟩, _⟩ := inv_only_arrive_bumps inv ae hmemT b hb hbc
      refine ⟨mem_participants_iff.mpr ⟨r'', hr''⟩, ?_⟩
      obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp hmemH
      have hidx' : f.history[idx]? = some f.history[idx] := List.getElem?_eq_getElem hidx
      rcases inv.histShape idx _ hidx' with ⟨_, heq⟩ | ⟨_, heq, _⟩ | ⟨_, heq, _⟩ | ⟨_, heq, _⟩ |
          ⟨_, _, heq, _⟩ | ⟨_, _, heq, _⟩ | ⟨_, heq, _⟩ | ⟨_, _, _, heq, _⟩ |
          ⟨_, _, _, _, heq, _⟩ | ⟨_, _, _, _, _, _, heq, _⟩
      all_goals rw [heq] at hae; simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      · cases hae
      · cases hae
      · cases hae
      · cases hae
      · subst hae; simp [Event.bump?] at hb
      · subst hae; simp [Event.bump?] at hb
      · subst hae; rfl
      · subst hae; simp [waitEv, Event.bump?] at hb
      · subst hae; simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [barCounter] at hbc
      · subst hae; simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [barCounter] at hbc
    · refine ⟨ha1, fun who hwho => ?_⟩
      obtain ⟨u, rfl⟩ := mem_participants_iff.mp hwho
      exact hallu u
  have hDel1ToWait1 : ∀ (s' d' u : Fin tp.W) (idel st jw₁ : Nat) (p : Addr),
      0 < tp.count1 s' d' →
      f.history[idel]? = some (Occurrence.delivered (rankAgent s') (tp.p1.putTransfer s' d') st) →
      ¬ (∃ tw < st, f.history[tw]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', waitEv (2 * tp.W), .noValue⟩)) →
      waitStage tp.W 1 ≤ stage u →
      f.history[jw₁]? = some (Occurrence.issued (rankAgent u) ⟨rankAgent u, waitEv tp.W, .noValue⟩) →
      idel < jw₁ ∧ HB (launch tp w) f.history p idel jw₁ := by
    intro s' d' u idel st jw₁ p hpos hdel hnotTw hwu hjw₁
    obtain ⟨jw', hjw', _, hall⟩ := inv.roundWaited 1 (Or.inl rfl) u hwu
    have hjwEq : jw' = jw₁ := inv.waitUnique jw' jw₁ u 1 (Or.inl rfl) hjw' (by simpa using hjw₁)
    subst hjwEq
    have hall1 := inv_all_arrived_of_roundWaited inv (Or.inl rfl) hwu
    obtain ⟨ra1, hra1, ha1, h1dels, _, _⟩ := inv.roundArrived 1 (Or.inl rfl) s' (hall1 s')
    obtain ⟨ra1', hraj, hra1', ha1', _⟩ := hall s'
    have hraEq : ra1 = ra1' := arrive_index_unique hra1 hra1' ha1 ha1'
    subst hraEq
    obtain ⟨idel', st', hst'lt, hidel'lt, _, hdel', hnot'⟩ := h1dels rfl d'
    have hidelEq : idel = idel' := inv.deliv1Unique idel idel' s' d' st st' hpos hdel hnotTw hdel' hnot'
    subst hidelEq
    have hstEq : st = st' := by rw [hdel] at hdel'; exact (Occurrence.delivered.inj (Option.some.inj hdel')).2.2
    subst hstEq
    have hround := mkRoundEdge 1 (Or.inl rfl) s' u ra1 jw' p hraj hra1 ha1 hjw' (fun v => (hall v).choose_spec.2.2.2)
    have hBCE : BarrierCompletionEdge (launch tp w) f.history p idel jw' :=
      ⟨rankAgent s', tp.p1.putTransfer s' d', st, ra1, 1, .release, hdel, Nat.lt_trans hst'lt hidel'lt,
        by rw [hra1]; rfl, hround⟩
    exact ⟨Nat.lt_trans hidel'lt hraj,
      .single ⟨_, _, hdel, hjw', Nat.lt_trans hidel'lt hraj, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hBCE)))))⟩⟩
  have hCopy1ToWait2 : ∀ (d' u : Fin tp.W) (jc tw : Nat) (p : Addr),
      (tp.p1.copyAllWrites d' "output1").Nonempty →
      f.history[jc]? = some (Occurrence.segment (rankAgent d') (tp.p1.copyAllReads d') (tp.p1.copyAllWrites d' "output1")) →
      waitStage tp.W 2 ≤ stage u →
      f.history[tw]? = some (Occurrence.issued (rankAgent u) ⟨rankAgent u, waitEv (2 * tp.W), .noValue⟩) →
      jc < tw ∧ HB (launch tp w) f.history p jc tw := by
    intro d' u jc tw p hneW hjc hwu htw
    obtain ⟨tw', htw', _, hall⟩ := inv.roundWaited 2 (Or.inr (Or.inl rfl)) u hwu
    have htwEq : tw' = tw := inv.waitUnique tw' tw u 2 (Or.inr (Or.inl rfl)) htw' htw
    subst htwEq
    have hall2 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inl rfl)) hwu
    obtain ⟨ra2, hra2, ha2, _, h2copy, _⟩ := inv.roundArrived 2 (Or.inr (Or.inl rfl)) d' (hall2 d')
    obtain ⟨ra2', hraj, hra2', ha2', _⟩ := hall d'
    have hraEq : ra2 = ra2' := arrive_index_unique hra2 hra2' ha2 ha2'
    subst hraEq
    obtain ⟨jc', hjc'lt, hjc'⟩ := h2copy rfl
    have hjcEq : jc = jc' := inv.copy1Unique jc jc' d' hneW hjc hjc'
    subst hjcEq
    have hPO : DirectHB (launch tp w) f.history p jc ra2 :=
      ⟨_, _, hjc, hra2, hjc'lt, Or.inl ⟨rankAgent d', rfl, rfl⟩⟩
    have hround := mkRoundEdge 2 (Or.inr (Or.inl rfl)) d' u ra2 tw' p hraj hra2 ha2 htw' (fun v => (hall v).choose_spec.2.2.2)
    have hR : DirectHB (launch tp w) f.history p ra2 tw' :=
      ⟨_, _, hra2, htw', hraj, Or.inr (Or.inl hround)⟩
    exact ⟨Nat.lt_trans hjc'lt hraj, HB.trans (.single hPO) (.single hR)⟩
  have hDel2ToCopy2 : ∀ (s' d' : Fin tp.W) (idel st tw jc jw₃ : Nat) (p : Addr),
      0 < tp.count2 s' d' →
      tw < st → f.history[tw]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', waitEv (2 * tp.W), .noValue⟩) →
      f.history[idel]? = some (Occurrence.delivered (rankAgent s') (tp.p2.putTransfer s' d') st) →
      4 * tp.W + 13 ≤ stage d' →
      f.history[jc]? = some (Occurrence.segment (rankAgent d') (tp.p2.copyAllReads d') (tp.p2.copyAllWrites d' "output2")) →
      jw₃ < jc → f.history[jw₃]? = some (Occurrence.issued (rankAgent d') ⟨rankAgent d', waitEv (3 * tp.W), .noValue⟩) →
      idel < jc ∧ HB (launch tp w) f.history p idel jc := by
    intro s' d' idel st tw jc jw₃ p hpos htws htw hdel hst13 hjc hjwlt hjw
    obtain ⟨jw', hjw', _, hall⟩ := inv.roundWaited 3 (Or.inr (Or.inr (Or.inl rfl))) d' (by simp [waitStage]; omega)
    have hjwEq : jw' = jw₃ := inv.waitUnique jw' jw₃ d' 3 (Or.inr (Or.inr (Or.inl rfl))) hjw' hjw
    subst hjwEq
    have hall3 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inr (Or.inl rfl))) (r := d') (by simp [waitStage]; omega)
    obtain ⟨ra3, hra3, ha3, _, _, h3dels⟩ := inv.roundArrived 3 (Or.inr (Or.inr (Or.inl rfl))) s' (hall3 s')
    obtain ⟨ra3', hraj, hra3', ha3', _⟩ := hall s'
    have hraEq : ra3 = ra3' := arrive_index_unique hra3 hra3' ha3 ha3'
    subst hraEq
    obtain ⟨idel', st', tw', htws', hst'lt, hidel'lt, htw', _, hdel'⟩ := h3dels rfl d'
    have hidelEq : idel = idel' := inv.deliv2Unique idel idel' s' d' st st' tw tw' hpos htws htw hdel htws' htw' hdel'
    subst hidelEq
    have hstEq : st = st' := by rw [hdel] at hdel'; exact (Occurrence.delivered.inj (Option.some.inj hdel')).2.2
    subst hstEq
    have hround := mkRoundEdge 3 (Or.inr (Or.inr (Or.inl rfl))) s' d' ra3 jw' p hraj hra3 ha3 hjw' (fun v => (hall v).choose_spec.2.2.2)
    have hBCE : BarrierCompletionEdge (launch tp w) f.history p idel jw' :=
      ⟨rankAgent s', tp.p2.putTransfer s' d', st, ra3, 1, .release, hdel, Nat.lt_trans hst'lt hidel'lt,
        by rw [hra3]; rfl, hround⟩
    have hD1 : DirectHB (launch tp w) f.history p idel jw' :=
      ⟨_, _, hdel, hjw', Nat.lt_trans hidel'lt hraj, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hBCE)))))⟩
    have hD2 : DirectHB (launch tp w) f.history p jw' jc :=
      ⟨_, _, hjw', hjc, hjwlt, Or.inl ⟨rankAgent d', rfl, rfl⟩⟩
    exact ⟨Nat.lt_trans (Nat.lt_trans hidel'lt hraj) hjwlt, HB.trans (.single hD1) (.single hD2)⟩
  have hWait2ToDel2 : ∀ (s' d' : Fin tp.W) (tw st idel : Nat) (p : Addr),
      tw < st → st < idel →
      f.history[tw]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', waitEv (2 * tp.W), .noValue⟩) →
      f.history[st]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', .initiate (tp.p2.putTransfer s' d'), .noValue⟩) →
      f.history[idel]? = some (Occurrence.delivered (rankAgent s') (tp.p2.putTransfer s' d') st) →
      HB (launch tp w) f.history p tw idel := by
    intro s' d' tw st idel p htws hsti htw hst hdel
    have hPO : DirectHB (launch tp w) f.history p tw st :=
      ⟨_, _, htw, hst, htws, Or.inl ⟨rankAgent s', rfl, rfl⟩⟩
    have hID : DirectHB (launch tp w) f.history p st idel :=
      ⟨_, _, hst, hdel, hsti, Or.inr (Or.inr (Or.inl ⟨rankAgent s', tp.p2.putTransfer s' d', rfl, rfl⟩))⟩
    exact HB.trans (.single hPO) (.single hID)
  have hDel1ToWait2 : ∀ (s' d' u : Fin tp.W) (idel st tw : Nat) (p : Addr),
      0 < tp.count1 s' d' →
      f.history[idel]? = some (Occurrence.delivered (rankAgent s') (tp.p1.putTransfer s' d') st) →
      ¬ (∃ tw' < st, f.history[tw']? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', waitEv (2 * tp.W), .noValue⟩)) →
      waitStage tp.W 2 ≤ stage u →
      f.history[tw]? = some (Occurrence.issued (rankAgent u) ⟨rankAgent u, waitEv (2 * tp.W), .noValue⟩) →
      idel < tw ∧ HB (launch tp w) f.history p idel tw := by
    intro s' d' u idel st tw p hpos hdel hnotTw hwu htw
    have hwu1 : waitStage tp.W 1 ≤ stage u := by simp only [waitStage] at hwu ⊢; omega
    obtain ⟨jw₁, hjw₁, hself1, _⟩ := inv.roundWaited 1 (Or.inl rfl) u hwu1
    obtain ⟨tw', htw', hself2, _⟩ := inv.roundWaited 2 (Or.inr (Or.inl rfl)) u hwu
    have htwEq : tw' = tw := inv.waitUnique tw' tw u 2 (Or.inr (Or.inl rfl)) htw' htw
    subst htwEq
    have hlt12 : jw₁ < tw' := by
      by_contra hge
      have hmono := histArrivals_take_mono (h := f.history) (Nat.le_of_not_lt hge) (rankAgent u)
      omega
    obtain ⟨hltD, hHB1⟩ := hDel1ToWait1 s' d' u idel st jw₁ p hpos hdel hnotTw hwu1 (by simpa using hjw₁)
    have hPO : DirectHB (launch tp w) f.history p jw₁ tw' :=
      ⟨_, _, hjw₁, htw', hlt12, Or.inl ⟨rankAgent u, rfl, rfl⟩⟩
    exact ⟨Nat.lt_trans hltD hlt12, HB.trans hHB1 (.single hPO)⟩
  -- Now classify every memory access in `f.history` into the 5 accessing occurrence shapes.
  rintro ⟨i, j, x, y, q, k, k', m, m', hij, hxi, hyj, hax, hay, hwrite, _, hnoHB⟩
  have classify : ∀ (idx : Nat) (o : Occurrence) (kind : AccessKind) (mode : Mode),
      f.history[idx]? = some o → o.access q kind mode →
      (∃ r : Fin tp.W, o = Occurrence.segment (rankAgent r) (tp.p1.copyAllReads r) (tp.p1.copyAllWrites r "output1") ∧
        ((kind = AccessKind.load ∧ q ∈ tp.p1.copyAllReads r) ∨ (kind = AccessKind.store ∧ q ∈ tp.p1.copyAllWrites r "output1")) ∧
        2 * tp.W + 5 ≤ stage r ∧
        ∃ jw < idx, f.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv tp.W, .noValue⟩)) ∨
      (∃ r : Fin tp.W, o = Occurrence.segment (rankAgent r) (tp.p2.stageSendReads r "input2") (tp.p2.stageSendWrites r) ∧
        ((kind = AccessKind.load ∧ q ∈ tp.p2.stageSendReads r "input2") ∨ (kind = AccessKind.store ∧ q ∈ tp.p2.stageSendWrites r)) ∧
        2 * tp.W + 9 ≤ stage r ∧
        ∃ tw < idx, f.history[tw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩)) ∨
      (∃ r : Fin tp.W, o = Occurrence.segment (rankAgent r) (tp.p2.copyAllReads r) (tp.p2.copyAllWrites r "output2") ∧
        ((kind = AccessKind.load ∧ q ∈ tp.p2.copyAllReads r) ∨ (kind = AccessKind.store ∧ q ∈ tp.p2.copyAllWrites r "output2")) ∧
        4 * tp.W + 13 ≤ stage r ∧
        ∃ jw < idx, f.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩)) ∨
      (∃ s' d' : Fin tp.W, ∃ st < idx, o = Occurrence.delivered (rankAgent s') (tp.p1.putTransfer s' d') st ∧
        ¬ (∃ tw < st, f.history[tw]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', waitEv (2 * tp.W), .noValue⟩)) ∧
        ((kind = AccessKind.store ∧ ∃ kk < tp.count1 s' d' * tp.H, q = tp.p1.recvCell s' d' kk) ∨
         (kind = AccessKind.load ∧ ∃ kk < tp.count1 s' d' * tp.H, q = tp.p1.sendCell s' d' kk))) ∨
      (∃ s' d' : Fin tp.W, ∃ st tw : Nat, tw < st ∧ st < idx ∧
        o = Occurrence.delivered (rankAgent s') (tp.p2.putTransfer s' d') st ∧
        f.history[tw]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', waitEv (2 * tp.W), .noValue⟩) ∧
        f.history[st]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', .initiate (tp.p2.putTransfer s' d'), .noValue⟩) ∧
        (∃ js < st, f.history[js]? = some (Occurrence.segment (rankAgent s') (tp.p2.stageSendReads s' "input2") (tp.p2.stageSendWrites s'))) ∧
        2 * tp.W + 8 ≤ stage s' ∧
        ((kind = AccessKind.store ∧ ∃ kk < tp.count2 s' d' * tp.H, q = tp.p2.recvCell s' d' kk) ∨
         (kind = AccessKind.load ∧ ∃ kk < tp.count2 s' d' * tp.H, q = tp.p2.sendCell s' d' kk))) := by
    intro idx o kind mode hidx hacc
    rcases inv.histShape idx o hidx with ⟨r, rfl⟩ | ⟨r, rfl, hst, jw, hjwlt, hjw⟩ |
        ⟨r, rfl, hst, tw, htwlt, htw⟩ | ⟨r, rfl, hst, jw, hjwlt, hjw⟩ |
        ⟨r, d, rfl, _⟩ | ⟨r, d, rfl, _⟩ | ⟨r, rfl, _⟩ | ⟨r, _, _, rfl, _⟩ |
        ⟨s', d', st, hstlt, rfl, _, _, hnotTw⟩ |
        ⟨s', d', st, tw, htws, hstlt, rfl, hd2, htwg, hstg, js, hjslt, hjs⟩
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
      · exact Or.inl ⟨r, rfl, Or.inl ⟨rfl, hacc⟩, hst, jw, hjwlt, hjw⟩
      · exact Or.inl ⟨r, rfl, Or.inr ⟨rfl, hacc⟩, hst, jw, hjwlt, hjw⟩
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
      · exact Or.inr (Or.inl ⟨r, rfl, Or.inl ⟨rfl, hacc⟩, hst, tw, htwlt, htw⟩)
      · exact Or.inr (Or.inl ⟨r, rfl, Or.inr ⟨rfl, hacc⟩, hst, tw, htwlt, htw⟩)
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
      · exact Or.inr (Or.inr (Or.inl ⟨r, rfl, Or.inl ⟨rfl, hacc⟩, hst, jw, hjwlt, hjw⟩))
      · exact Or.inr (Or.inr (Or.inl ⟨r, rfl, Or.inr ⟨rfl, hacc⟩, hst, jw, hjwlt, hjw⟩))
    · simp [Occurrence.access, Event.accesses, Params.putTransfer] at hacc
    · simp [Occurrence.access, Event.accesses, Params.putTransfer] at hacc
    · simp [Occurrence.access, arriveEv, Event.accesses, Bump.accesses, barCounter] at hacc
    · simp [Occurrence.access, waitEv, Event.accesses, barCounter] at hacc
    · simp only [Occurrence.access, Event.accesses, Params.putTransfer, List.mem_append,
        List.mem_map, List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
        List.not_mem_nil, or_false] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
      · cases heq; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨s', d', st, hstlt, rfl, hnotTw, Or.inl ⟨rfl, kk, hkk, rfl⟩⟩)))
      · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
        rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩
        cases heq; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨s', d', st, hstlt, rfl, hnotTw, Or.inr ⟨rfl, kk, hkk, rfl⟩⟩)))
    · have hst8 : 2 * tp.W + 8 ≤ stage s' := by unfold stageSent2 at hd2; split_ifs at hd2 <;> omega
      simp only [Occurrence.access, Event.accesses, Params.putTransfer, List.mem_append,
        List.mem_map, List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
        List.not_mem_nil, or_false] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
      · cases heq; exact inr2 (inr2 ⟨s', d', st, tw, htws, hstlt, rfl, htwg, hstg, ⟨js, hjslt, hjs⟩, hst8, Or.inl ⟨rfl, kk, hkk, rfl⟩⟩)
      · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
        rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩
        cases heq; exact inr2 (inr2 ⟨s', d', st, tw, htws, hstlt, rfl, htwg, hstg, ⟨js, hjslt, hjs⟩, hst8, Or.inr ⟨rfl, kk, hkk, rfl⟩⟩)
  have hcx := classify i x k m hxi hax
  have hcy := classify j y k' m' hyj hay
  -- Helper: given a `recvAddr` equality from `copyAllReads`, decompose to `(s', d', kk)`!
  have recvEq : ∀ (p : Params) (d' s₁ s₂ : Fin p.W) (i₁ : Nat) (hi₁ : i₁ < p.count s₁ d') (j₁ : Nat) (hj₁ : j₁ < p.H)
      (kk : Nat) (hkk : kk < p.count s₂ d' * p.H) (capP : p.FitsCapacity) (hH : 0 < p.H),
      recvAddr d' ((s₁.val * p.M + i₁) * p.H + j₁) = p.recvCell s₂ d' kk →
      s₁ = s₂ ∧ kk = i₁ * p.H + j₁ ∧ 0 < p.count s₁ d' := by
    intro p d' s₁ s₂ i₁ hi₁ j₁ hj₁ kk hkk capP hH heq
    have hcell : recvAddr d' ((s₁.val * p.M + i₁) * p.H + j₁) = p.recvCell s₁ d' (i₁ * p.H + j₁) := by
      simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
    rw [hcell] at heq
    have hk1 : i₁ * p.H + j₁ < p.count s₁ d' * p.H :=
      lt_of_lt_of_le (show i₁ * p.H + j₁ < (i₁ + 1) * p.H by rw [Nat.succ_mul]; omega)
        (Nat.mul_le_mul_right p.H hi₁)
    obtain ⟨hsEq, _, hkEq⟩ := p.recvCell_disjoint capP hH hk1 hkk heq
    exact ⟨hsEq, hkEq.symm, by omega⟩
  have hpos_of_mul : ∀ {c H kk : Nat}, kk < c * H → 0 < c := by
    intro c H kk h
    by_contra h0
    have hc0 : c = 0 := by omega
    rw [hc0, Nat.zero_mul] at h
    omega
  -- 5 × 5 case analysis on `(hcx, hcy)`. Every pair is either disjoint by region, read-read,
  -- same-occurrence (`i = j`), or ordered by `HB` (contradicting `hij` or `hnoHB`)!
  rcases hcx with ⟨rx, rfl, hrx, hstx, jwx, hjwxlt, hjwx⟩ |
                  ⟨rx, rfl, hrx, hstx, twx, htwxlt, htwx⟩ |
                  ⟨rx, rfl, hrx, hstx, jwx, hjwxlt, hjwx⟩ |
                  ⟨sx, dx, stx, hstxlt, rfl, hnotTwx, hdx⟩ |
                  ⟨sx, dx, stx, twx, htwsx, hstxlt, rfl, htwgx, hstgx, ⟨jsx, hjsxl, hjsx⟩, hst8x, hdx⟩
  · -- x = copy1(rx)
    rcases hcy with ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨sy, dy, sty, _, rfl, hnotTwy, hdy⟩ |
                    ⟨sy, dy, sty, twy, htwsy, _, rfl, htwgy, hstgy, _, hst8y, hdy⟩
    · -- copy1 vs copy1: same rank -> copy1Unique
      have hsameR : rx = ry := by
        rcases hrx with ⟨_, ⟨_, _, _, _, _, h1⟩⟩ | ⟨_, ⟨_, _, _, _, _, h1⟩⟩ <;>
        rcases hry with ⟨_, ⟨_, _, _, _, _, h2⟩⟩ | ⟨_, ⟨_, _, _, _, _, h2⟩⟩
        all_goals exact Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
      subst hsameR
      have hneW : (tp.p1.copyAllWrites rx "output1").Nonempty := by
        rcases hrx with ⟨_, ⟨s₁, i₁, hi₁, j₁, hj₁, _⟩⟩ | ⟨_, h1⟩
        · exact ⟨_, s₁, i₁, hi₁, j₁, hj₁, rfl⟩
        · exact ⟨q, h1⟩
      have := inv.copy1Unique i j rx hneW hxi hyj; omega
    · -- copy1 vs stage2: regions ("recv_buf"|"output1") vs ("input2"|"send_buf") disjoint
      rcases hrx with ⟨_, ⟨_, _, _, _, _, h1⟩⟩ | ⟨_, ⟨_, _, _, _, _, h1⟩⟩ <;>
      rcases hry with ⟨_, ⟨_, _, h2⟩⟩ | ⟨_, ⟨_, _, h2⟩⟩ <;>
      · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, regAddr, sendAddr] at this
    · -- copy1 vs copy2: only shared region is "recv_buf" (both loads -> contradicts hwrite!)
      rcases hrx with ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩ <;>
      rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩
      · simp [AccessKind.writes] at hwrite
      · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, regAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, regAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
    · -- copy1(rx) at i < del1(sy, dy) at j: impossible since del1 < midWait1(rx) < copy1(rx)
      rcases hrx with ⟨rfl, ⟨s₁, i₁, hi₁, j₁, hj₁, h1⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩
      · rcases hdy with ⟨rfl, kk, hkk, h2⟩ | ⟨rfl, _, _, h2⟩
        · have hdEq : rx = dy := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          obtain ⟨rfl, _, hpos⟩ := recvEq tp.p1 rx s₁ sy i₁ hi₁ j₁ hj₁ kk hkk cap1 width (h1.symm.trans h2)
          have ⟨hjlt, _⟩ := hDel1ToWait1 s₁ rx rx j sty jwx q hpos hyj hnotTwy (by simp [waitStage]; omega) hjwx
          omega
        · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, Params.sendCell, sendAddr] at this
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
    · -- copy1(rx) at i < del2(sy, dy) at j: ordered by copy1 → trailArrive1 → trailWait1(sy) → init2 → del2!
      rcases hrx with ⟨rfl, ⟨s₁, i₁, hi₁, j₁, hj₁, h1⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩
      · rcases hdy with ⟨rfl, kk, hkk, h2⟩ | ⟨rfl, _, _, h2⟩
        · have hdEq : rx = dy := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          have hneW : (tp.p1.copyAllWrites rx "output1").Nonempty := ⟨_, s₁, i₁, hi₁, j₁, hj₁, rfl⟩
          have ⟨_, hHB1⟩ := hCopy1ToWait2 rx sy i twy q hneW hxi (by simp [waitStage]; omega) htwgy
          have hHB2 := hWait2ToDel2 sy rx twy sty j q htwsy (by
            rcases inv.histShape j _ hyj with ⟨_, h⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ |
              ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, _, h, _⟩ |
              ⟨_, _, _, hlt', h, _⟩ | ⟨_, _, _, _, _, hlt', h, _⟩
            all_goals try cases h
            · rw [(Occurrence.delivered.inj h).2.2]; exact hlt'
            · rw [(Occurrence.delivered.inj h).2.2]; exact hlt') htwgy hstgy hyj
          exact hnoHB (HB.trans hHB1 hHB2)
        · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, Params.sendCell, sendAddr] at this
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
  · -- x = stage2(rx)
    rcases hcy with ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨sy, dy, sty, _, rfl, hnotTwy, hdy⟩ |
                    ⟨sy, dy, sty, twy, htwsy, hstylt, rfl, htwgy, hstgy, ⟨jsy, hjsylt, hjsy⟩, hst8y, hdy⟩
    · -- stage2 vs copy1: disjoint regions
      rcases hrx with ⟨_, ⟨_, _, h1⟩⟩ | ⟨_, ⟨_, _, h1⟩⟩ <;>
      rcases hry with ⟨_, ⟨_, _, _, _, _, h2⟩⟩ | ⟨_, ⟨_, _, _, _, _, h2⟩⟩ <;>
      · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr, recvAddr] at this
    · -- stage2 vs stage2: same rank -> stage2Unique
      have hsameR : rx = ry := by
        rcases hrx with ⟨_, ⟨_, _, h1⟩⟩ | ⟨_, ⟨_, _, h1⟩⟩ <;>
        rcases hry with ⟨_, ⟨_, _, h2⟩⟩ | ⟨_, ⟨_, _, h2⟩⟩
        all_goals exact Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
      subst hsameR
      have hneW : (tp.p2.stageSendWrites rx).Nonempty := by
        rcases hrx with ⟨_, ⟨off, hoff, _⟩⟩ | ⟨_, h1⟩
        · exact ⟨_, off, hoff, rfl⟩
        · exact ⟨q, h1⟩
      have := inv.stage2Unique i j rx hneW hxi hyj; omega
    · -- stage2 vs copy2: disjoint regions
      rcases hrx with ⟨_, ⟨_, _, h1⟩⟩ | ⟨_, ⟨_, _, h1⟩⟩ <;>
      rcases hry with ⟨_, ⟨_, _, _, _, _, h2⟩⟩ | ⟨_, ⟨_, _, _, _, _, h2⟩⟩ <;>
      · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, sendAddr, recvAddr] at this
    · -- stage2(rx) at i < del1(sy, dy) at j: impossible since del1 < trailWait1(rx) < stage2(rx)!
      rcases hrx with ⟨rfl, ⟨_, _, h1⟩⟩ | ⟨rfl, ⟨_, _, h1⟩⟩
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, kk, hkk, h2⟩
        · have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, Params.recvCell, recvAddr] at this
        · have hrEq : rx = sy := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hrEq
          have hpos := hpos_of_mul hkk
          have ⟨hjlt, _⟩ := hDel1ToWait2 rx dy rx j sty twx q hpos hyj hnotTwy (by simp [waitStage]; omega) htwx
          omega
    · -- stage2(rx) at i < del2(sy, dy) at j: PO(stage2 → init2) + init-deliv(init2 → del2)!
      rcases hrx with ⟨rfl, ⟨_, _, h1⟩⟩ | ⟨rfl, ⟨off, hoff, h1⟩⟩
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, kk, hkk, h2⟩
        · have := congrArg Addr.region (h1.symm.trans h2); simp [sendAddr, Params.recvCell, recvAddr] at this
        · have hrEq : rx = sy := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hrEq
          have hneW : (tp.p2.stageSendWrites rx).Nonempty := ⟨_, off, hoff, rfl⟩
          have hjsEq : i = jsy := inv.stage2Unique i jsy rx hneW hxi hjsy
          subst hjsEq
          have hPO : DirectHB (launch tp w) f.history q i sty :=
            ⟨_, _, hxi, hstgy, hjsylt, Or.inl ⟨rankAgent rx, rfl, rfl⟩⟩
          have hID : DirectHB (launch tp w) f.history q sty j :=
            ⟨_, _, hstgy, hyj, hstylt, Or.inr (Or.inr (Or.inl ⟨rankAgent rx, tp.p2.putTransfer rx dy, rfl, rfl⟩))⟩
          exact hnoHB (HB.trans (.single hPO) (.single hID))
  · -- x = copy2(rx)
    rcases hcy with ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨sy, dy, sty, _, rfl, hnotTwy, hdy⟩ |
                    ⟨sy, dy, sty, twy, htwsy, _, rfl, htwgy, _, _, _, hdy⟩
    · -- copy2 vs copy1: only shared region is "recv_buf" (both loads -> contradicts hwrite)
      rcases hrx with ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩ <;>
      rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩
      · simp [AccessKind.writes] at hwrite
      · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, regAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, regAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr] at this
    · -- copy2 vs stage2: disjoint regions
      rcases hrx with ⟨_, ⟨_, _, _, _, _, h1⟩⟩ | ⟨_, ⟨_, _, _, _, _, h1⟩⟩ <;>
      rcases hry with ⟨_, ⟨_, _, h2⟩⟩ | ⟨_, ⟨_, _, h2⟩⟩ <;>
      · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, regAddr, sendAddr] at this
    · -- copy2 vs copy2: same rank -> copy2Unique
      have hsameR : rx = ry := by
        rcases hrx with ⟨_, ⟨_, _, _, _, _, h1⟩⟩ | ⟨_, ⟨_, _, _, _, _, h1⟩⟩ <;>
        rcases hry with ⟨_, ⟨_, _, _, _, _, h2⟩⟩ | ⟨_, ⟨_, _, _, _, _, h2⟩⟩
        all_goals exact Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
      subst hsameR
      have hneW : (tp.p2.copyAllWrites rx "output2").Nonempty := by
        rcases hrx with ⟨_, ⟨s₁, i₁, hi₁, j₁, hj₁, _⟩⟩ | ⟨_, h1⟩
        · exact ⟨_, s₁, i₁, hi₁, j₁, hj₁, rfl⟩
        · exact ⟨q, h1⟩
      have := inv.copy2Unique i j rx hneW hxi hyj; omega
    · -- copy2(rx) at i < del1(sy, dy) at j: impossible since del1 < midWait1(rx) < midWait2(rx) < copy2(rx)
      rcases hrx with ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩
      · rcases hdy with ⟨rfl, kk, hkk, h2⟩ | ⟨rfl, _, _, h2⟩
        · have hdEq : rx = dy := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          have hpos := hpos_of_mul hkk
          obtain ⟨jw₁, hjw₁, hself1, _⟩ := inv.roundWaited 1 (Or.inl rfl) rx (by simp [waitStage]; omega)
          obtain ⟨jw₃', hjw₃', hself3, _⟩ := inv.roundWaited 3 (Or.inr (Or.inr (Or.inl rfl))) rx (by simp [waitStage]; omega)
          have hjw3Eq : jw₃' = jwx := inv.waitUnique jw₃' jwx rx 3 (Or.inr (Or.inr (Or.inl rfl))) hjw₃' hjwx
          subst hjw3Eq
          have hlt13 : jw₁ < jw₃' := by
            by_contra hge
            have := histArrivals_take_mono (h := f.history) (Nat.le_of_not_lt hge) (rankAgent rx); omega
          have ⟨hjlt, _⟩ := hDel1ToWait1 sy rx rx j sty jw₁ q hpos hyj hnotTwy (by simp [waitStage]; omega) (by simpa using hjw₁)
          omega
        · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, Params.sendCell, sendAddr] at this
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
    · -- copy2(rx) at i < del2(sy, dy) at j: impossible since del2 < copy2!
      rcases hrx with ⟨rfl, ⟨s₁, i₁, hi₁, j₁, hj₁, h1⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h1⟩⟩
      · rcases hdy with ⟨rfl, kk, hkk, h2⟩ | ⟨rfl, _, _, h2⟩
        · have hdEq : rx = dy := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          obtain ⟨rfl, _, hpos⟩ := recvEq tp.p2 rx s₁ sy i₁ hi₁ j₁ hj₁ kk hkk cap2 width (h1.symm.trans h2)
          have ⟨hjlt, _⟩ := hDel2ToCopy2 s₁ rx j sty twy i jwx q hpos htwsy htwgy hyj hstx hxi hjwxlt hjwx
          omega
        · have := congrArg Addr.region (h1.symm.trans h2); simp [recvAddr, Params.sendCell, sendAddr] at this
      · rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [regAddr, Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
  · -- x = del1(sx, dx)
    rcases hcy with ⟨ry, rfl, hry, hsty, jwy, hjwylt, hjwy⟩ |
                    ⟨ry, rfl, hry, hsty, twy, htwylt, htwy⟩ |
                    ⟨ry, rfl, hry, hsty, jwy, hjwylt, hjwy⟩ |
                    ⟨sy, dy, sty, _, rfl, hnotTwy, hdy⟩ |
                    ⟨sy, dy, sty, twy, htwsy, hstylt, rfl, htwgy, hstgy, _, hst8y, hdy⟩
    · -- del1(sx, dx) at i < copy1(ry) at j: BCE(round 1) + PO!
      rcases hdx with ⟨rfl, kk, hkk, h1⟩ | ⟨rfl, _, _, h1⟩
      · rcases hry with ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩
        · have hdEq : dx = ry := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          have hpos := hpos_of_mul hkk
          have ⟨_, hHB1⟩ := hDel1ToWait1 sx dx dx i stx jwy q hpos hxi hnotTwx (by simp [waitStage]; omega) hjwy
          have hPO : DirectHB (launch tp w) f.history q jwy j :=
            ⟨_, _, hjwy, hyj, hjwylt, Or.inl ⟨rankAgent dx, rfl, rfl⟩⟩
          exact hnoHB (HB.trans hHB1 (.single hPO))
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, regAddr] at this
      · rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, recvAddr, regAddr] at this
    · -- del1(sx, dx) at i < stage2(ry) at j: del1 → trailWait1(ry) → stage2(ry)!
      rcases hdx with ⟨rfl, _, _, h1⟩ | ⟨rfl, kk, hkk, h1⟩
      · rcases hry with ⟨rfl, ⟨_, _, h2⟩⟩ | ⟨rfl, ⟨_, _, h2⟩⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, regAddr, sendAddr] at this
      · rcases hry with ⟨rfl, ⟨_, _, h2⟩⟩ | ⟨rfl, ⟨_, _, h2⟩⟩
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, regAddr] at this
        · have hrEq : sx = ry := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hrEq
          have hpos := hpos_of_mul hkk
          have ⟨_, hHB1⟩ := hDel1ToWait2 sx dx sx i stx twy q hpos hxi hnotTwx (by simp [waitStage]; omega) htwy
          have hPO : DirectHB (launch tp w) f.history q twy j :=
            ⟨_, _, htwy, hyj, htwylt, Or.inl ⟨rankAgent sx, rfl, rfl⟩⟩
          exact hnoHB (HB.trans hHB1 (.single hPO))
    · -- del1(sx, dx) at i < copy2(ry) at j: del1 → midWait1(ry) → midWait2(ry) → copy2(ry)!
      rcases hdx with ⟨rfl, kk, hkk, h1⟩ | ⟨rfl, _, _, h1⟩
      · rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩
        · have hdEq : dx = ry := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          have hpos := hpos_of_mul hkk
          obtain ⟨jw₁, hjw₁, hself1, _⟩ := inv.roundWaited 1 (Or.inl rfl) dx (by simp [waitStage]; omega)
          obtain ⟨jw₃', hjw₃', hself3, _⟩ := inv.roundWaited 3 (Or.inr (Or.inr (Or.inl rfl))) dx (by simp [waitStage]; omega)
          have hjw3Eq : jw₃' = jwy := inv.waitUnique jw₃' jwy dx 3 (Or.inr (Or.inr (Or.inl rfl))) hjw₃' hjwy
          subst hjw3Eq
          have hlt13 : jw₁ < jw₃' := by
            by_contra hge
            have := histArrivals_take_mono (h := f.history) (Nat.le_of_not_lt hge) (rankAgent dx); omega
          have ⟨_, hHB1⟩ := hDel1ToWait1 sx dx dx i stx jw₁ q hpos hxi hnotTwx (by simp [waitStage]; omega) (by simpa using hjw₁)
          have hPO13 : DirectHB (launch tp w) f.history q jw₁ jw₃' :=
            ⟨_, _, hjw₁, hjw₃', hlt13, Or.inl ⟨rankAgent dx, rfl, rfl⟩⟩
          have hPO3c : DirectHB (launch tp w) f.history q jw₃' j :=
            ⟨_, _, hjw₃', hyj, hjwylt, Or.inl ⟨rankAgent dx, rfl, rfl⟩⟩
          exact hnoHB (HB.trans (HB.trans hHB1 (.single hPO13)) (.single hPO3c))
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, regAddr] at this
      · rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, recvAddr, regAddr] at this
    · -- del1 vs del1: disjoint recv slots or load-load on send_buf
      rcases hdx with ⟨rfl, k₁, hk₁, h1⟩ | ⟨rfl, _, _, h1⟩ <;>
      rcases hdy with ⟨rfl, k₂, hk₂, h2⟩ | ⟨rfl, _, _, h2⟩
      · obtain ⟨rfl, rfl, _⟩ := tp.p1.recvCell_disjoint cap1 width hk₁ hk₂ (h1.symm.trans h2)
        have hpos := hpos_of_mul hk₁
        have := inv.deliv1Unique i j sx dx stx sty hpos hxi hnotTwx hyj hnotTwy; omega
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at this
      · simp [AccessKind.writes] at hwrite
    · -- del1(sx, dx) at i < del2(sy, dy) at j: del1 → trailWait1(sy) → init2 → del2!
      rcases hdx with ⟨rfl, k₁, hk₁, h1⟩ | ⟨rfl, _, _, h1⟩ <;>
      rcases hdy with ⟨rfl, _, _, h2⟩ | ⟨rfl, _, _, h2⟩
      · have hpos := hpos_of_mul hk₁
        have ⟨_, hHB1⟩ := hDel1ToWait2 sx dx sy i stx twy q hpos hxi hnotTwx (by simp [waitStage]; omega) htwgy
        have hHB2 := hWait2ToDel2 sy dy twy sty j q htwsy hstylt htwgy hstgy hyj
        exact hnoHB (HB.trans hHB1 hHB2)
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at this
      · simp [AccessKind.writes] at hwrite
  · -- x = del2(sx, dx)
    rcases hcy with ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, _, _, _, _⟩ |
                    ⟨ry, rfl, hry, hsty, jwy, hjwylt, hjwy⟩ |
                    ⟨sy, dy, sty, _, rfl, hnotTwy, hdy⟩ |
                    ⟨sy, dy, sty, twy, htwsy, _, rfl, htwgy, _, _, _, hdy⟩
    · -- del2(sx, dx) at i < copy1(ry) at j: impossible since copy1(ry) < trailWait1(sx) < stx < i!
      rcases hdx with ⟨rfl, _, _, h1⟩ | ⟨rfl, _, _, h1⟩
      · rcases hry with ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩
        · have hdEq : dx = ry := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          have hneW : (tp.p1.copyAllWrites dx "output1").Nonempty := ⟨_, s₂, i₂, hi₂, j₂, hj₂, rfl⟩
          have ⟨hjlt, _⟩ := hCopy1ToWait2 dx sx j twx q hneW hyj (by simp [waitStage]; omega) htwgx
          omega
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, regAddr] at this
      · rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, recvAddr, regAddr] at this
    · -- del2(sx, dx) at i < stage2(ry) at j: impossible since stage2(sx) < stx < i!
      rcases hdx with ⟨rfl, _, _, h1⟩ | ⟨rfl, _, _, h1⟩
      · rcases hry with ⟨rfl, ⟨_, _, h2⟩⟩ | ⟨rfl, ⟨_, _, h2⟩⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, regAddr, sendAddr] at this
      · rcases hry with ⟨rfl, ⟨_, _, h2⟩⟩ | ⟨rfl, ⟨off, hoff, h2⟩⟩
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, regAddr] at this
        · have hrEq : sx = ry := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hrEq
          have hneW : (tp.p2.stageSendWrites sx).Nonempty := ⟨_, off, hoff, rfl⟩
          have hjsEq : jsx = j := inv.stage2Unique jsx j sx hneW hjsx hyj
          omega
    · -- del2(sx, dx) at i < copy2(ry) at j: BCE(round 3) + PO!
      rcases hdx with ⟨rfl, kk, hkk, h1⟩ | ⟨rfl, _, _, h1⟩
      · rcases hry with ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩
        · have hdEq : dx = ry := Fin.ext (Space.global.inj (congrArg Addr.space (h1.symm.trans h2)))
          subst hdEq
          have hpos := hpos_of_mul hkk
          have ⟨_, hHB⟩ := hDel2ToCopy2 sx dx i stx twx j jwy q hpos htwsx htwgx hxi hsty hyj hjwylt hjwy
          exact hnoHB hHB
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, regAddr] at this
      · rcases hry with ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ | ⟨rfl, ⟨_, _, _, _, _, h2⟩⟩ <;>
        · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, recvAddr, regAddr] at this
    · -- del2(sx, dx) at i < del1(sy, dy) at j: impossible since del1 < trailWait1(sx) < stx < i!
      rcases hdx with ⟨rfl, _, _, h1⟩ | ⟨rfl, _, _, h1⟩ <;>
      rcases hdy with ⟨rfl, k₂, hk₂, h2⟩ | ⟨rfl, _, _, h2⟩
      · have hpos := hpos_of_mul hk₂
        have ⟨hjlt, _⟩ := hDel1ToWait2 sy dy sx j sty twx q hpos hyj hnotTwy (by simp [waitStage]; omega) htwgx
        omega
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at this
      · simp [AccessKind.writes] at hwrite
    · -- del2 vs del2: disjoint recv slots or load-load on send_buf
      rcases hdx with ⟨rfl, k₁, hk₁, h1⟩ | ⟨rfl, _, _, h1⟩ <;>
      rcases hdy with ⟨rfl, k₂, hk₂, h2⟩ | ⟨rfl, _, _, h2⟩
      · obtain ⟨rfl, rfl, _⟩ := tp.p2.recvCell_disjoint cap2 width hk₁ hk₂ (h1.symm.trans h2)
        have hpos := hpos_of_mul hk₁
        have := inv.deliv2Unique i j sx dx stx sty twx twy hpos htwsx htwgx hxi htwsy htwgy hyj; omega
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.recvCell, recvAddr, Params.sendCell, sendAddr] at this
      · have := congrArg Addr.region (h1.symm.trans h2); simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at this
      · simp [AccessKind.writes] at hwrite

/-- No reachable state of consecutive two-call repaired D1 ever faults. -/
theorem no_fault (tp : TwoParams) (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) (w : CellWrites) (init : DistState)
    {sched : Schedule} {f : Config PC}
    (run : Run (launch tp w) ((launch tp w).initial init) sched f) :
    ¬ Fault (launch tp w) f := by
  obtain ⟨stage, inv⟩ := inv_of_run cap1 cap2 width run
  rintro (⟨a, cursor, hpc, hnoStep, hcond⟩ | ⟨o, ho, hpf⟩)
  · have hmem : a ∈ participants tp.W := by
      by_contra hnot; rw [inv.pcOther a hnot] at hpc; cases hpc
    obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
    rw [inv.pcRank r] at hpc
    cases cursor with
    | ready pc =>
      have hcases := cursorOfStage_ready_cases hpc
      by_cases hcopy1 : stage r = 2 * tp.W + 4
      · have hpcEq : pc = .copy1 := by
          rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, rfl⟩ | ⟨_, _⟩ |
            ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> try omega
          rfl
        subst hpcEq
        have hall1 := inv_all_arrived_of_roundWaited inv (Or.inl rfl) (r := r) (by simp [waitStage]; omega)
        have hnil := inv_no_pending_when_all_mid1_and_none_call2 inv hall1 ⟨r, by omega⟩
        apply hnoStep
        refine ⟨_, step.segment (mem := tp.p1.copyAllState r "output1" f.mem)
          (by rw [inv.pcRank r]; exact hpc) (by rw [launch_program_rank]) rfl ?_ rfl⟩
        intro q hq
        refine ⟨?_, inv_not_inFlight_of_pending_nil inv hnil q⟩
        rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
      · by_cases hstage2 : stage r = 2 * tp.W + 8
        · have hpcEq : pc = .send2 0 := by
            have := r.isLt
            rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ |
              ⟨_, _, _, hpc'⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> try omega
            rw [hstage2] at hpc'; simpa using hpc'
          subst hpcEq
          apply hnoStep
          refine ⟨_, step.segment (mem := tp.p2.stageSendState r "input2" f.mem)
            (by rw [inv.pcRank r]; exact hpc) (by rw [launch_program_rank]) rfl ?_ rfl⟩
          intro q hq
          rcases hq with ⟨off, _, rfl⟩ | ⟨off, _, rfl⟩
          · exact ⟨⟨trivial, Or.inl rfl⟩, inv_not_inFlight_input2 inv _ rfl⟩
          · exact ⟨⟨trivial, Or.inl rfl⟩, inv_not_inFlight_send_buf_of_all_mid1 inv _ rfl⟩
        · by_cases hcopy2 : stage r = 4 * tp.W + 12
          · have hpcEq : pc = .copy2 := by
              rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ |
                ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, rfl⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> try omega
              rfl
            subst hpcEq
            have hall3 := inv_all_arrived_of_roundWaited inv (Or.inr (Or.inr (Or.inl rfl))) (r := r) (by simp [waitStage]; omega)
            have hnil := inv_no_pending_when_all_ge_mid2 inv hall3
            apply hnoStep
            refine ⟨_, step.segment (mem := tp.p2.copyAllState r "output2" f.mem)
              (by rw [inv.pcRank r]; exact hpc) (by rw [launch_program_rank]) rfl ?_ rfl⟩
            intro q hq
            refine ⟨?_, inv_not_inFlight_of_pending_nil inv hnil q⟩
            rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
          · have hseg : ((launch tp w).program (rankAgent r)).segment pc = idleSeg (rankAgent r) := by
              rw [launch_program_rank]
              rcases hcases with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h4, _⟩ | ⟨_, rfl⟩ |
                ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h12, _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
              · rfl
              · rfl
              · rfl
              · exact absurd h4 hcopy1
              · rfl
              · exact rankProgram_segment_send2_ne_zero (by omega)
              · exact rankProgram_segment_send2_ne_zero (by have := r.isLt; omega)
              · rfl
              · exact absurd h12 hcopy2
              · rfl
              · rfl
            apply hnoStep
            refine ⟨_, step.segment (mem := f.mem) (by rw [inv.pcRank r]; exact hpc) hseg.symm rfl
              (fun q hq => by simp [idleSeg] at hq) rfl⟩
    | waiting h t k =>
      obtain ⟨rfl, hcases⟩ := cursorOfStage_waiting_cases hpc
      have hown : ∀ x ∈ ([h] : List Emission), x.actor.within (rankAgent r) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        rcases hcases with ⟨_, _, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ |
          ⟨_, _, _, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
        all_goals rfl
      rcases hcases with ⟨_, _, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ |
          ⟨_, _, _, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
      · apply hnoStep
        refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
          (.cons (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                 (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                 (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                 (.initiate (rankAgent r) _ (tp.p1.putTransfer_lengths r _)) (.nil _))⟩
      · by_cases hpend : ∃ o ∈ f.pending, o.owner = rankAgent r ∧ o.transfer.completion.isSome
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, arriveEv, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            Or.inl (Or.inr ⟨⟨1, .release, rfl⟩, hpend⟩)⟩
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, hp⟩)
                       · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                       · exact hpend hp)
                   (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
      · let cur := Counter.value (fun _ => 0) f.toMachine.trace barCounter
        by_cases hge : tp.W ≤ cur
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                   (.wait (rankAgent r) barCounter .ge tp.W (.shmem .acquire) cur rfl hge) (.nil _))⟩
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, waitEv tp.W, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            Or.inr ⟨barCounter, .ge, tp.W, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩⟩
      · by_cases hpend : ∃ o ∈ f.pending, o.owner = rankAgent r ∧ o.transfer.completion.isSome
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, arriveEv, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            Or.inl (Or.inr ⟨⟨1, .release, rfl⟩, hpend⟩)⟩
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, hp⟩)
                       · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                       · exact hpend hp)
                   (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
      · let cur := Counter.value (fun _ => 0) f.toMachine.trace barCounter
        by_cases hge : 2 * tp.W ≤ cur
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                   (.wait (rankAgent r) barCounter .ge (2 * tp.W) (.shmem .acquire) cur rfl hge) (.nil _))⟩
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, waitEv (2 * tp.W), .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            Or.inr ⟨barCounter, .ge, 2 * tp.W, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩⟩
      · apply hnoStep
        refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
          (.cons (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                 (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                 (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                 (.initiate (rankAgent r) _ (tp.p2.putTransfer_lengths r _)) (.nil _))⟩
      · by_cases hpend : ∃ o ∈ f.pending, o.owner = rankAgent r ∧ o.transfer.completion.isSome
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, arriveEv, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            Or.inl (Or.inr ⟨⟨1, .release, rfl⟩, hpend⟩)⟩
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, hp⟩)
                       · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                       · exact hpend hp)
                   (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
      · let cur := Counter.value (fun _ => 0) f.toMachine.trace barCounter
        by_cases hge : 3 * tp.W ≤ cur
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                   (.wait (rankAgent r) barCounter .ge (3 * tp.W) (.shmem .acquire) cur rfl hge) (.nil _))⟩
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, waitEv (3 * tp.W), .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            Or.inr ⟨barCounter, .ge, 3 * tp.W, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩⟩
      · by_cases hpend : ∃ o ∈ f.pending, o.owner = rankAgent r ∧ o.transfer.completion.isSome
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, arriveEv, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha,
            Or.inl (Or.inr ⟨⟨1, .release, rfl⟩, hpend⟩)⟩
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, hp⟩)
                       · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                       · exact hpend hp)
                   (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
      · let cur := Counter.value (fun _ => 0) f.toMachine.trace barCounter
        by_cases hge : 4 * tp.W ≤ cur
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                   (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                   (.wait (rankAgent r) barCounter .ge (4 * tp.W) (.shmem .acquire) cur rfl hge) (.nil _))⟩
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, waitEv (4 * tp.W), .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha,
            Or.inr ⟨barCounter, .ge, 4 * tp.W, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩⟩
  · rcases inv.pendingValid o ho with ⟨r', d', hown, htr, _⟩ | ⟨r', d', _, _, hown, htr, _⟩
    all_goals
      rcases hpf with hacc | ⟨k, q, m, hmem, hdead⟩ | ⟨b, hcomp, _, hnone⟩ | ⟨b, q, hcomp, hword, _⟩
      · rw [hown, htr] at hacc
        first | exact hacc (tp.p1.putTransfer_accessible r' d') | exact hacc (tp.p2.putTransfer_accessible r' d')
      · rw [htr] at hmem
        simp only [Event.accesses, Params.putTransfer, List.mem_append, List.mem_map,
          List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
          List.not_mem_nil, or_false] at hmem
        rcases hmem with ⟨_, ⟨_, _, rfl⟩, heq⟩ | hsrc
        · cases heq; exact hdead trivial
        · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
          rcases hsrc with ⟨_, ⟨_, _, rfl⟩, heq⟩; cases heq; exact hdead trivial
      · rw [htr] at hcomp; simp only [Params.putTransfer, Option.some.injEq] at hcomp
        subst hcomp; simp [Machine.count?] at hnone
      · rw [htr] at hcomp; simp only [Params.putTransfer, Option.some.injEq] at hcomp
        subst hcomp; cases hword

private theorem progress_step {tp : TwoParams} (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) {w : CellWrites} {init : DistState}
    {stage : Fin tp.W → Nat} {f : Config PC}
    (inv : StateInv tp init stage f) (hnotDone : ¬ Complete f) :
    ∃ c g, step (launch tp w) f c g ∧
      ∃ stage', StateInv tp init stage' g ∧ workMeasure tp stage' g < workMeasure tp stage f := by
  cases hp : f.pending with
  | cons o rest =>
    have hoMem : o ∈ f.pending := by rw [hp]; exact List.mem_cons_self
    rcases inv.pendingValid o hoMem with
      ⟨r₀, d₀, hown, htrO, _, _, _, hnotTw0, _, _, _⟩ |
      ⟨r₀, d₀, tw₀, htws0, hown, htrO, _, _, htwg0, _, _, _, _, _, hall6⟩
    · have hst : step (launch tp w) f (.delivery o.start) _ :=
        step.deliver (pre := []) (post := rest) (o := o)
          (b := ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩)
          (old := Counter.value (fun _ => 0) f.toMachine.trace (.delivered (rankAgent r₀)))
          hp (by rw [htrO]; rfl) (fun _ => rfl)
          (fun prior _ hfb => by rcases hfb with ⟨_, hnbi, _⟩; rw [htrO] at hnbi; cases hnbi)
          (fun _ h => by cases h)
          (by rw [hown, htrO]; exact tp.p1.putTransfer_accessible r₀ d₀)
          (fun k q m hacc other hother hmemDst => by
            have hotherMem : other ∈ f.pending := by rw [hp]; exact List.mem_cons_of_mem _ hother
            rcases inv.pendingValid other hotherMem with
              ⟨r₁, d₁, hown₁, htr₁, _, _, _, hnotTw1, _, _, _⟩ | ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hall6'⟩
            · rw [htr₁] at hmemDst; rw [htrO] at hacc
              simp only [Event.accesses, Params.putTransfer, List.mem_append, List.mem_map,
                List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
                List.not_mem_nil, or_false] at hacc
              rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
              · cases heq
                have hne : (r₀, d₀) ≠ (r₁, d₁) := by
                  intro hpair; obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpair
                  have hpos : 0 < tp.count1 r₀ d₀ := by
                    by_contra h0; have : tp.count1 r₀ d₀ = 0 := by omega
                    rw [this, Nat.zero_mul] at hkk; omega
                  have hsame := inv.pendingNonemptyNodup1 o hoMem other hotherMem r₀ d₀ hpos hown htrO hnotTw0 hown₁ htr₁ hnotTw1
                  have hnd := inv.pendingStartNodup; rw [hp, List.map_cons, List.nodup_cons] at hnd
                  exact hnd.1 (hsame ▸ List.mem_map_of_mem hother)
                exact tp.p1.putTransfer_dst_disjoint cap1 width hne
                  (by simp only [Params.putTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩) hmemDst
              · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
                rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩; cases heq
                exact tp.p1.putTransfer_src_ne_dst
                  (by simp only [Params.putTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩) hmemDst
            · have := hall6' r₀; omega)
      obtain ⟨stage', inv', hlt⟩ := inv_step cap1 cap2 width inv hst
      exact ⟨.delivery o.start, _, hst, stage', inv', hlt⟩
    · have hst : step (launch tp w) f (.delivery o.start) _ :=
        step.deliver (pre := []) (post := rest) (o := o)
          (b := ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩)
          (old := Counter.value (fun _ => 0) f.toMachine.trace (.delivered (rankAgent r₀)))
          hp (by rw [htrO]; rfl) (fun _ => rfl)
          (fun prior _ hfb => by rcases hfb with ⟨_, hnbi, _⟩; rw [htrO] at hnbi; cases hnbi)
          (fun _ h => by cases h)
          (by rw [hown, htrO]; exact tp.p2.putTransfer_accessible r₀ d₀)
          (fun k q m hacc other hother hmemDst => by
            have hotherMem : other ∈ f.pending := by rw [hp]; exact List.mem_cons_of_mem _ hother
            rcases inv.pendingValid other hotherMem with
              ⟨r₁, _, _, _, _, _, _, _, _, hle1, _⟩ |
              ⟨r₁, d₁, tw₁, htws1, hown₁, htr₁, _, _, htwg1, _, _, _, _, _, _⟩
            · have := hall6 r₁; omega
            · rw [htr₁] at hmemDst; rw [htrO] at hacc
              simp only [Event.accesses, Params.putTransfer, List.mem_append, List.mem_map,
                List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
                List.not_mem_nil, or_false] at hacc
              rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
              · cases heq
                have hne : (r₀, d₀) ≠ (r₁, d₁) := by
                  intro hpair; obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpair
                  have hpos : 0 < tp.count2 r₀ d₀ := by
                    by_contra h0; have : tp.count2 r₀ d₀ = 0 := by omega
                    rw [this, Nat.zero_mul] at hkk; omega
                  have hsame := inv.pendingNonemptyNodup2 o hoMem other hotherMem r₀ d₀ hpos
                    hown htrO ⟨tw₀, htws0, htwg0⟩ hown₁ htr₁ ⟨tw₁, htws1, htwg1⟩
                  have hnd := inv.pendingStartNodup; rw [hp, List.map_cons, List.nodup_cons] at hnd
                  exact hnd.1 (hsame ▸ List.mem_map_of_mem hother)
                exact tp.p2.putTransfer_dst_disjoint cap2 width hne
                  (by simp only [Params.putTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩) hmemDst
              · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
                rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩; cases heq
                exact tp.p2.putTransfer_src_ne_dst
                  (by simp only [Params.putTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩) hmemDst)
      obtain ⟨stage', inv', hlt⟩ := inv_step cap1 cap2 width inv hst
      exact ⟨.delivery o.start, _, hst, stage', inv', hlt⟩
  | nil =>
    have hexIncomplete : ∃ r : Fin tp.W, stage r < 4 * tp.W + 17 := by
      by_contra hall; apply hnotDone
      refine ⟨fun a => ?_, fun o ho => by rw [hp] at ho; cases ho⟩
      by_cases hmem : a ∈ participants tp.W
      · obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
        have hge : 4 * tp.W + 17 ≤ stage r := Nat.le_of_not_lt (fun h => hall ⟨r, h⟩)
        rw [inv.pcRank r, (cursorOfStage_none_iff (inv.stageLe r)).mpr (Nat.le_antisymm (inv.stageLe r) hge)]
      · exact inv.pcOther a hmem
    obtain ⟨r₀, hr₀⟩ := hexIncomplete
    have hmin : ∃ r : Fin tp.W, stage r < 4 * tp.W + 17 ∧ ∀ r' : Fin tp.W, stage r ≤ stage r' := by
      suffices ∀ (xs : List (Fin tp.W)), xs ≠ [] → ∃ r ∈ xs, ∀ r' ∈ xs, stage r ≤ stage r' by
        obtain ⟨r, _, hle⟩ := this (List.finRange tp.W) (by intro h; have := List.mem_finRange r₀; rw [h] at this; cases this)
        exact ⟨r, lt_of_le_of_lt (hle r₀ (List.mem_finRange r₀)) hr₀, fun r' => hle r' (List.mem_finRange r')⟩
      intro xs hxs; induction xs with
      | nil => exact absurd rfl hxs
      | cons x xs ih =>
        cases xs with
        | nil => exact ⟨x, List.mem_cons_self, fun r' hr' => by simp at hr'; subst hr'; exact Nat.le_refl _⟩
        | cons y ys =>
          obtain ⟨m, hm, hle⟩ := ih (by simp)
          by_cases hxm : stage x ≤ stage m
          · exact ⟨x, List.mem_cons_self, fun r' hr' => by rcases List.mem_cons.mp hr' with rfl | hr''; exact Nat.le_refl _; exact Nat.le_trans hxm (hle r' hr'')⟩
          · exact ⟨m, List.mem_cons_of_mem _ hm, fun r' hr' => by rcases List.mem_cons.mp hr' with rfl | hr''; omega; exact hle r' hr''⟩
    obtain ⟨r, hrlt, hrmin⟩ := hmin
    have hsum_ge : ∀ (k : Nat), (∀ r' : Fin tp.W, k ≤ stageArrivals tp.W (stage r')) →
        k * tp.W ≤ Counter.value (fun _ => 0) f.toMachine.trace barCounter := fun k hk => by
      rw [inv.barCount]
      have h : ∀ (xs : List (Fin tp.W)), k * xs.length ≤ (xs.map (fun r' => stageArrivals tp.W (stage r'))).sum := by
        intro xs; induction xs with
        | nil => simp
        | cons x xs ih => simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]; have := hk x; omega
      simpa [List.length_finRange] using h (List.finRange tp.W)
    have hstep_r : ∃ g, step (launch tp w) f (.agent (rankAgent r)) g := by
      have hpc := inv.pcRank r
      cases hcur : cursorOfStage tp r (stage r) with
      | none => have := (cursorOfStage_none_iff (inv.stageLe r)).mp hcur; omega
      | some cur =>
        rw [hcur] at hpc
        cases cur with
        | ready pc =>
          have hcases := cursorOfStage_ready_cases hcur
          by_cases hcopy1 : stage r = 2 * tp.W + 4
          · have hpcEq : pc = .copy1 := by
              rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, rfl⟩ | ⟨_, _⟩ |
                ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> try omega
              rfl
            subst hpcEq
            refine ⟨_, step.segment (mem := tp.p1.copyAllState r "output1" f.mem) hpc (by rw [launch_program_rank]) rfl ?_ rfl⟩
            intro q hq; refine ⟨?_, inv_not_inFlight_of_pending_nil inv hp q⟩
            rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
          · by_cases hstage2 : stage r = 2 * tp.W + 8
            · have hpcEq : pc = .send2 0 := by
                have := r.isLt
                rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ |
                  ⟨_, _, _, hpc'⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> try omega
                rw [hstage2] at hpc'; simpa using hpc'
              subst hpcEq
              refine ⟨_, step.segment (mem := tp.p2.stageSendState r "input2" f.mem) hpc (by rw [launch_program_rank]) rfl ?_ rfl⟩
              intro q hq; refine ⟨?_, inv_not_inFlight_of_pending_nil inv hp q⟩
              rcases hq with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
            · by_cases hcopy2 : stage r = 4 * tp.W + 12
              · have hpcEq : pc = .copy2 := by
                  rcases hcases with ⟨_, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ |
                    ⟨_, _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | ⟨_, rfl⟩ | ⟨_, _⟩ | ⟨_, _⟩ <;> try omega
                  rfl
                subst hpcEq
                refine ⟨_, step.segment (mem := tp.p2.copyAllState r "output2" f.mem) hpc (by rw [launch_program_rank]) rfl ?_ rfl⟩
                intro q hq; refine ⟨?_, inv_not_inFlight_of_pending_nil inv hp q⟩
                rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
              · have hseg : ((launch tp w).program (rankAgent r)).segment pc = idleSeg (rankAgent r) := by
                  rw [launch_program_rank]
                  rcases hcases with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h4, _⟩ | ⟨_, rfl⟩ |
                    ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h12, _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
                  · rfl
                  · rfl
                  · rfl
                  · exact absurd h4 hcopy1
                  · rfl
                  · exact rankProgram_segment_send2_ne_zero (by omega)
                  · exact rankProgram_segment_send2_ne_zero (by have := r.isLt; omega)
                  · rfl
                  · exact absurd h12 hcopy2
                  · rfl
                  · rfl
                refine ⟨_, step.segment (mem := f.mem) hpc hseg.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        | waiting h t k =>
          obtain ⟨rfl, hcases⟩ := cursorOfStage_waiting_cases hcur
          have hown : ∀ x ∈ ([h] : List Emission), x.actor.within (rankAgent r) := by
            intro x hx; simp only [List.mem_singleton] at hx; subst hx
            rcases hcases with ⟨_, _, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ |
              ⟨_, _, _, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
            all_goals rfl
          rcases hcases with ⟨_, _, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ |
              ⟨_, _, _, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                     (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.initiate (rankAgent r) _ (tp.p1.putTransfer_lengths r _)) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
                         · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                         · rw [hp] at hmem'; cases hmem')
                     (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · have hge := hsum_ge 1 (fun r' => by have := hrmin r'; unfold stageArrivals; split_ifs <;> omega)
            rw [Nat.one_mul] at hge
            refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.wait (rankAgent r) barCounter .ge tp.W (.shmem .acquire) _ rfl hge) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
                         · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                         · rw [hp] at hmem'; cases hmem')
                     (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · have hge := hsum_ge 2 (fun r' => by have := hrmin r'; unfold stageArrivals; split_ifs <;> omega)
            refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.wait (rankAgent r) barCounter .ge (2 * tp.W) (.shmem .acquire) _ rfl hge) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                     (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.initiate (rankAgent r) _ (tp.p2.putTransfer_lengths r _)) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
                         · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                         · rw [hp] at hmem'; cases hmem')
                     (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · have hge := hsum_ge 3 (fun r' => by have := hrmin r'; unfold stageArrivals; split_ifs <;> omega)
            refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.wait (rankAgent r) barCounter .ge (3 * tp.W) (.shmem .acquire) _ rfl hge) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
                         · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                         · rw [hp] at hmem'; cases hmem')
                     (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · have hge := hsum_ge 4 (fun r' => by have := hrmin r'; unfold stageArrivals; split_ifs <;> omega)
            refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.wait (rankAgent r) barCounter .ge (4 * tp.W) (.shmem .acquire) _ rfl hge) (.nil _))⟩
    obtain ⟨g, hst⟩ := hstep_r
    obtain ⟨stage', inv', hlt⟩ := inv_step cap1 cap2 width inv hst
    exact ⟨.agent (rankAgent r), g, hst, stage', inv', hlt⟩

private theorem complete_from_inv {tp : TwoParams} (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) {w : CellWrites} {init : DistState} :
    ∀ n (stage : Fin tp.W → Nat) (f : Config PC),
      StateInv tp init stage f → workMeasure tp stage f ≤ n →
      ∃ rest g, Run (launch tp w) f rest g ∧ Complete g := by
  intro n; induction n with
  | zero =>
    intro stage f inv hle
    by_cases hdone : Complete f
    · exact ⟨[], f, .nil f, hdone⟩
    · obtain ⟨_, _, _, _, _, hlt⟩ := progress_step cap1 cap2 width (w := w) inv hdone; omega
  | succ n ih =>
    intro stage f inv hle
    by_cases hdone : Complete f
    · exact ⟨[], f, .nil f, hdone⟩
    · obtain ⟨c, g, hst, stage', inv', hlt⟩ := progress_step cap1 cap2 width (w := w) inv hdone
      obtain ⟨rest, fin, hrun, hfin⟩ := ih stage' g inv' (by omega)
      exact ⟨c :: rest, fin, .cons hst hrun, hfin⟩

/-- Every reachable prefix of consecutive two-call repaired D1 can be extended to completion. -/
theorem can_complete_from_every_prefix (tp : TwoParams) (cap1 : tp.p1.FitsCapacity)
    (cap2 : tp.p2.FitsCapacity) (width : 0 < tp.H) (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (launch tp w) init := by
  intro sched f run
  obtain ⟨stage, inv⟩ := inv_of_run cap1 cap2 width run
  exact complete_from_inv cap1 cap2 width (workMeasure tp stage f) stage f inv (Nat.le_refl _)

/-- Consecutive two-call repaired D1 terminates cleanly (`Completes`). -/
theorem completes (tp : TwoParams) (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) (w : CellWrites) (init : DistState) :
    Completes (launch tp w) init := by
  obtain ⟨sched, fin, hrun, hdone⟩ :=
    can_complete_from_every_prefix tp cap1 cap2 width w init [] _ (.nil _)
  exact ⟨sched, fin, hrun, hdone, drf tp cap1 cap2 width w init sched fin hrun⟩

/-- Complete postcondition of consecutive two-call repaired D1:
1. Call 1's `"output1"` satisfies signed S7 `AllToAllV tp.p1.compactLayout` from initial `"send_buf"`;
2. Call 2's `"output2"` satisfies signed S7 `AllToAllV tp.p2.compactLayout` from `"input2"`;
3. Shared `"recv_buf"` holds Call 2's signed S7 `AllToAllV tp.p2.slottedLayout` from `"input2"`;
4. Exact physical cell equalities on `"output1"`, `"output2"`, `"recv_buf"`, and reused `"send_buf"`;
5. Exact frame on every untouched cell (including `"input2"`). -/
def Post (tp : TwoParams) (init : DistState) (f : Config PC) : Prop :=
  AllToAllV tp.p1.compactLayout (tensor (H := tp.H) init "send_buf") (tensor (H := tp.H) f.mem "output1") ∧
  AllToAllV tp.p2.compactLayout (tensor (H := tp.H) init "input2") (tensor (H := tp.H) f.mem "output2") ∧
  AllToAllV tp.p2.slottedLayout (tensor (H := tp.H) init "input2") (tensor (H := tp.H) f.mem "recv_buf") ∧
  (∀ s d : Fin tp.W, ∀ i < tp.count1 s d, ∀ j : Fin tp.H,
    f.mem.cell (regAddr d "output1" ((tp.p1.recvOffset d s + i) * tp.H + j.val)) =
      init.cell (sendAddr s ((tp.p1.sendOffset s d + i) * tp.H + j.val))) ∧
  (∀ s d : Fin tp.W, ∀ i < tp.count2 s d, ∀ j : Fin tp.H,
    f.mem.cell (regAddr d "output2" ((tp.p2.recvOffset d s + i) * tp.H + j.val)) =
      init.cell (regAddr s "input2" ((tp.p2.sendOffset s d + i) * tp.H + j.val))) ∧
  (∀ s d : Fin tp.W, ∀ i < tp.count2 s d, ∀ j : Fin tp.H,
    f.mem.cell (recvAddr d ((s.val * tp.M + i) * tp.H + j.val)) =
      init.cell (regAddr s "input2" ((tp.p2.sendOffset s d + i) * tp.H + j.val))) ∧
  (∀ r : Fin tp.W, ∀ off < tp.p2.totalSend r * tp.H,
    f.mem.cell (sendAddr r off) = init.cell (regAddr r "input2" off)) ∧
  (∀ q : Addr,
    (∀ r : Fin tp.W, ∀ off < tp.p2.totalSend r * tp.H, q ≠ sendAddr r off) →
    (∀ s d : Fin tp.W, ∀ k < tp.count1 s d * tp.H, q ≠ tp.p1.recvCell s d k) →
    (∀ s d : Fin tp.W, ∀ k < tp.count2 s d * tp.H, q ≠ tp.p2.recvCell s d k) →
    (∀ d s : Fin tp.W, ∀ i < tp.count1 s d, ∀ j < tp.H,
      q ≠ regAddr d "output1" ((tp.p1.recvOffset d s + i) * tp.H + j)) →
    (∀ d s : Fin tp.W, ∀ i < tp.count2 s d, ∀ j < tp.H,
      q ≠ regAddr d "output2" ((tp.p2.recvOffset d s + i) * tp.H + j)) →
    f.mem.cell q = init.cell q)

/-- Full S4 + S7 judgment `ImplementsAll` for consecutive two-call reuse of ONE
`AllToAllSingle2DContext` across EVERY completed schedule (`reach = .global`). -/
theorem implements_all (tp : TwoParams) (cap1 : tp.p1.FitsCapacity) (cap2 : tp.p2.FitsCapacity)
    (width : 0 < tp.H) (w : CellWrites) (init : DistState) :
    ImplementsAll (launch tp w) init (Post tp init) := by
  refine ⟨⟨sound tp cap1 cap2 width w, drf tp cap1 cap2 width w init,
    fun _ _ run => no_fault tp cap1 cap2 width w init run⟩, ?_⟩
  intro sched f run hdone
  obtain ⟨stage, inv⟩ := inv_of_run cap1 cap2 width run
  have hstDone : ∀ r : Fin tp.W, stage r = 4 * tp.W + 17 := fun r => by
    have hpc := hdone.1 (rankAgent r); rw [inv.pcRank r] at hpc
    exact (cursorOfStage_none_iff (inv.stageLe r)).mp hpc
  have hallC2 : ∀ s d : Fin tp.W, Call2Deliv tp f.history s d := fun s d => by
    obtain ⟨_, _, _, _, _, h3⟩ := inv.roundArrived 3 (Or.inr (Or.inr (Or.inl rfl))) s (by rw [hstDone s]; simp [arriveStage])
    obtain ⟨idel, st, tw, htws, hsti, _, htw, _, hdel⟩ := h3 rfl d
    exact ⟨idel, st, tw, htws, hsti, htw, hdel⟩
  have hout1 : ∀ s d : Fin tp.W, ∀ i < tp.count1 s d, ∀ j : Fin tp.H,
      f.mem.cell (regAddr d "output1" ((tp.p1.recvOffset d s + i) * tp.H + j.val)) =
        init.cell (sendAddr s ((tp.p1.sendOffset s d + i) * tp.H + j.val)) := by
    intro s d i hi j
    have hm := inv.memOut1 d s i hi j.val j.isLt
    rw [hstDone d, if_pos (by omega)] at hm
    rw [hm]; simp only [Params.sendCell, sendAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
  have hout2 : ∀ s d : Fin tp.W, ∀ i < tp.count2 s d, ∀ j : Fin tp.H,
      f.mem.cell (regAddr d "output2" ((tp.p2.recvOffset d s + i) * tp.H + j.val)) =
        init.cell (regAddr s "input2" ((tp.p2.sendOffset s d + i) * tp.H + j.val)) := by
    intro s d i hi j
    have hm := inv.memOut2 d s i hi j.val j.isLt
    rw [hstDone d, if_pos (by omega)] at hm
    exact hm
  have hrecv2 : ∀ s d : Fin tp.W, ∀ i < tp.count2 s d, ∀ j : Fin tp.H,
      f.mem.cell (recvAddr d ((s.val * tp.M + i) * tp.H + j.val)) =
        init.cell (regAddr s "input2" ((tp.p2.sendOffset s d + i) * tp.H + j.val)) := by
    intro s d i hi j
    have hk : i * tp.H + j.val < tp.count2 s d * tp.H :=
      lt_of_lt_of_le (show i * tp.H + j.val < (i + 1) * tp.H by rw [Nat.succ_mul]; omega)
        (Nat.mul_le_mul_right tp.H hi)
    have hcellEq : recvAddr d ((s.val * tp.M + i) * tp.H + j.val) =
        recvAddr d (s.val * tp.M * tp.H + (i * tp.H + j.val)) := by
      congr 1; rw [Nat.add_mul, Nat.add_assoc]
    rw [hcellEq, inv.memRecv s d (i * tp.H + j.val) (Or.inr hk), if_pos ⟨hk, hallC2 s d⟩]
    congr 1; rw [Nat.add_mul, Nat.add_assoc]
  have hsend2 : ∀ r : Fin tp.W, ∀ off < tp.p2.totalSend r * tp.H,
      f.mem.cell (sendAddr r off) = init.cell (regAddr r "input2" off) := by
    intro r off hoff
    have hm := inv.memSend r off hoff
    rw [hstDone r, if_pos (by omega)] at hm; exact hm
  refine ⟨?_, ?_, ?_, hout1, hout2, hrecv2, hsend2, inv.memFrame⟩
  · intro s d i hi j
    change ((f.mem.cell (regAddr d "output1" ((tp.p1.recvOffset d s + i) * tp.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((tp.p1.sendOffset s d + i) * tp.H + j.val))).readAs .bf16).join.getD 0
    rw [hout1 s d i hi j]
  · intro s d i hi j
    change ((f.mem.cell (regAddr d "output2" ((tp.p2.recvOffset d s + i) * tp.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (regAddr s "input2" ((tp.p2.sendOffset s d + i) * tp.H + j.val))).readAs .bf16).join.getD 0
    rw [hout2 s d i hi j]
  · intro s d i hi j
    change ((f.mem.cell (recvAddr d ((s.val * tp.M + i) * tp.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (regAddr s "input2" ((tp.p2.sendOffset s d + i) * tp.H + j.val))).readAs .bf16).join.getD 0
    rw [hrecv2 s d i hi j]

#axiomsClean sound
#axiomsClean drf
#axiomsClean no_fault
#axiomsClean can_complete_from_every_prefix
#axiomsClean completes
#axiomsClean implements_all
#print_trust_assumptions sound
#print_trust_assumptions drf
#print_trust_assumptions no_fault
#print_trust_assumptions can_complete_from_every_prefix
#print_trust_assumptions completes
#print_trust_assumptions implements_all

end VeriTile.Bench.MoeAllToAllSingle2D.TwoCallReuse

