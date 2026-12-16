import tests.lean.dist.K15CursorLaunch
import bench.dist.tutorials.T06.Proofs.Fallback
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

/-! #1208: K15/K16 fallback barrier happens-before correctness under the
documented `2n`-word flag precondition (`common_ops.py:172-196`), on the
two-rank cursor launch of `#1066` (`n = 2`, `2n = 4` int32 flag words per rank):

Scope kept from `#1066`:
- one CTA per rank (`gridRank = 1`);
- two active lanes per CTA (`threadCount := 2`; higher lanes unlaunched);
- single node (`local_rank = rank`, `local_world_size = 2`);
- reachable-cursor wrapper over `agentProgramLocal` and `Body.threadArgs`.

Results proved:
1. **Single-round barrier HB on `#1066`'s `k15CursorLaunch` (`k15CursorLaunch_barrier_hb`):**
   On every complete run from 0-initialized `2n = 4` flag words, every thread
   completes all 8 K15/K16 groups (both banks `[0, 2)` and `[2, 4)`), every flag
   word ends at `1`, and for every `r₁ t₁ r₂ t₂ : Fin 2` and every address `p`,
   any occurrence of `(r₁, t₁)` at or before its bank-0 CTA arrival happens-before
   (`HB`) any occurrence of `(r₂, t₂)` at or after its bank-1 CTA wait.
2. **Two-round sequential K15 barrier HB with pre/mid/post caller segments
   (`k15TwoRound_barrier_hb`):**
   Two K15 calls in sequence (`target = 1` on epoch-0 CTA phase counter, then
   `target = 2` on epoch-1 CTA phase counter, both over the same `2n = 4`
   symmetric flag words, running `k15Body "flag" rank rank 2 1` and
   `k15Body "flag" rank rank 2 2` via `agentProgramLocal`), flanked by arbitrary
   non-flag caller segments `preSeg`, `midSeg`, `postSeg`.
   On every complete run from 0-initialized `2n = 4` flag words:
   - Round 1: every pre-round-1 segment of `(r₁, t₁)` happens-before (`HB`)
     every between-round segment of `(r₂, t₂)` on every address `p`.
   - Round 2: every between-round segment of `(r₁, t₁)` happens-before (`HB`)
     every post-round-2 segment of `(r₂, t₂)` on every address `p`.
   - Bank-1 alternation is preserved (`st1_r1 < ld1_r1 < st1_r2 < ld1_r2`), and
     all `2n = 4` flag words on both ranks finish at `2`.
3. **2n-word extent check and n-word negative check (`k15Round_flags_within_2n`,
   `k15Round_bank1_oob_host_n`):**
   Every flag access emitted in both rounds passes `Fallback.checkedWord 4`
   (the documented `2n = 4`-word allocation), while bank 1 fails the T06 host's
   `n = 2`-word allocation (`Fallback.checkedWord 2`). -/

namespace VeriTile.Bench.T06.Proofs.FallbackBarrier

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.K15CursorLaunch VeriTile.Bench.T06.Fallback
open private prepareLocal blockAgree_empty_of_sameLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private k15Body k15Programs k15Expected cuts from tests.lean.dist.TritonDistRegions
open private prepare_agree k15CursorLaunch_segment k15CursorLaunch_next blockAgree_trans
  fireGroup_frame nodesReadFree_of_bool from tests.lean.dist.K15CursorLaunch
open private write setSubView_write from VeriTile.Dist.State
open private bumpMem from VeriTile.Dist.Exec

/-! ## Common addresses, agents, and two-round K15 emissions -/

abbrev laneAgent (r l : Fin 2) : Agent := .thread ⟨r.val, [0]⟩ 0 l.val

def flagAddr (r : Fin 2) (i : Nat) : Addr := ⟨.global r.val, "flag", i⟩

def phaseCounter (r : Fin 2) (epoch : Nat) : Counter := Counter.phase ⟨r.val, [0]⟩ epoch

/-- Documented `2n`-word flag initialization (`n = 2`, `2n = 4` words per rank,
zero-initialized in natural signal-word view). -/
def FlagsInitZero (init : DistState) : Prop :=
  ∀ r : Fin 2, ∀ k : Fin 4, (init.cell (flagAddr r k.val)).readAs .nat = some 0

/-- Qualify a single-launch K15 CTA phase counter (`id = 0`) to a launch epoch
(matching `NativeEpochs.qualify`). Non-phase events are unchanged. -/
def qualifyPhaseEvent (epoch : Nat) : Event → Event
  | .bump ⟨.phase c 0, op, n, m⟩ => .bump ⟨.phase c epoch, op, n, m⟩
  | .wait (.phase c 0) cmp n m => .wait (.phase c epoch) cmp n m
  | e => e

def qualifyPhaseEmission (epoch : Nat) (e : Emission) : Emission :=
  { e with event := qualifyPhaseEvent epoch e.event }

/-- Expected 8 groups of one K15 call (`target = 1` or `2`) on CTA phase `epoch`. -/
def k15RoundGroups (epoch target : Nat) (r l : Fin 2) : List (Emission × List Emission) :=
  let a := laneAgent r l
  let ph := phaseCounter r epoch
  let bank (base k : Nat) : List (Emission × List Emission) :=
    [(⟨a, .access .store (flagAddr l (base + r.val)) (.atomic .sys .release), .store ⟨.nat, target⟩⟩, []),
     (⟨a, .wait (.word (flagAddr r (base + l.val))) .eq target (.atomic .sys .acquire), .noValue⟩, []),
     (⟨a, .bump ⟨ph, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
     (⟨a, .wait ph .ge (2 * k) (.atomic .cta .acquire), .noValue⟩, [])]
  bank 0 1 ++ bank 2 2

theorem k15RoundGroups_round1_eq_expected (r l : Fin 2) :
    k15RoundGroups 0 1 r l = k15Expected r.val l.val := rfl

/-- Expected 8 emissions (heads of the 8 singleton groups) of one K15 call. -/
def k15RoundEm (epoch target : Nat) (r l : Fin 2) (k : Fin 8) : Emission :=
  (k15RoundGroups epoch target r l)[k.val].1

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
/-- `k15Body "flag" rank rank 2 2` cuts to `k15RoundGroups 0 2` for all 4 threads. -/
theorem k15Cuts_eq_expected_target2 (r l : Fin 2) :
    cuts (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 2).start default 8 =
      some (k15RoundGroups 0 2 r l) := by
  fin_cases r <;> fin_cases l <;> rfl'

theorem k15RoundGroups_qualify (epoch target : Nat) (r l : Fin 2) :
    (k15RoundGroups 0 target r l).map
      (fun g => (qualifyPhaseEmission epoch g.1, g.2.map (qualifyPhaseEmission epoch))) =
      k15RoundGroups epoch target r l := by
  fin_cases r <;> fin_cases l <;> rfl

/-- Syntactic check that a statement list contains only register assignments (no
memory stores), hence has empty write footprint and preserves every memory cell. -/
def stmtsAssignOnly (code : List Stmt) : Bool :=
  code.all fun | .assign .. => Bool.true | _ => Bool.false

private theorem stmtsFoot_writes_empty_of_assignOnly {code : List Stmt}
    (h : stmtsAssignOnly code = Bool.true) (s : BlockState) :
    (stmtsFoot code s).2 = ∅ := by
  induction code generalizing s with
  | nil => simp [stmtsFoot]
  | cons st rest ih =>
      simp only [stmtsAssignOnly, List.all_cons, Bool.and_eq_true] at h
      cases st with
      | assign _ _ _ _ =>
          unfold stmtsFoot
          cases stepStmt _ s with
          | none => simp [Foot.seq, stmtFoot]
          | some s' => simp [Foot.seq, stmtFoot, ih h.2 s']
      | _ => cases h.1

/-- Mirror of `cuts` checking that every cut's ordinary statement list is
assignment-only (write-free). -/
noncomputable def cutsAssignOnly (args : LaunchArgs) (pc : Cursor) (state : BlockState) :
    Nat → Option Bool
  | 0 => do
      let prep ← pc.prepare args state
      guard prep.next.isNone
      return stmtsAssignOnly prep.evaluated.code
  | fuel + 1 => do
      let prep ← pc.prepare args state
      let (group, rest) ← prep.next
      guard group.readLane.isNone
      let tail ← cutsAssignOnly args rest prep.evaluated.state fuel
      return stmtsAssignOnly prep.evaluated.code && tail

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
theorem k15CutsAssignOnly_target1 (r l : Fin 2) :
    cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 1).start default 8 =
      some Bool.true := by
  fin_cases r <;> fin_cases l <;> rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
theorem k15CutsAssignOnly_target2 (r l : Fin 2) :
    cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 2).start default 8 =
      some Bool.true := by
  fin_cases r <;> fin_cases l <;> rfl'

/-! ## `2n`-word pointer extent verification and `n`-word negative check -/

/-- Every flag store/wait emission of `k15RoundGroups epoch target r l` (both
banks `[0, 2)` and `[2, 4)`) passes `Fallback.checkedWord 4` (the documented
`2n = 4`-word allocation). -/
theorem k15Round_flags_within_2n (epoch target : Nat) (r l : Fin 2) :
    (Fallback.checkedWord 4 (k15RoundEm epoch target r l ⟨0, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord 4 (k15RoundEm epoch target r l ⟨1, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord 4 (k15RoundEm epoch target r l ⟨4, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord 4 (k15RoundEm epoch target r l ⟨5, by omega⟩)).isOk = Bool.true := by
  fin_cases r <;> fin_cases l <;> exact ⟨rfl, rfl, rfl, rfl⟩

/-- With the T06 host's `n = 2`-word allocation (`Fallback.checkedWord 2`),
every bank-1 flag access emitted by K15 (indices 4 and 5, offsets `2` and `3`)
fails pointer-extent validation with an out-of-allocation error. -/
theorem k15Round_bank1_oob_host_n (epoch target : Nat) (r l : Fin 2) :
    (Fallback.checkedWord 2 (k15RoundEm epoch target r l ⟨4, by omega⟩)).isOk = Bool.false ∧
    (Fallback.checkedWord 2 (k15RoundEm epoch target r l ⟨5, by omega⟩)).isOk = Bool.false := by
  fin_cases r <;> fin_cases l <;> exact ⟨rfl, rfl⟩

/-! ## General K15 round HB combiner (RoundEdge + SyncEdge + Program Order) -/

private theorem laneAgent_inj {r l r' l' : Fin 2} (h : laneAgent r l = laneAgent r' l') :
    r = r' ∧ l = l' := by
  injection h with h₁ _ h₃
  injection h₁ with h₄
  exact ⟨Fin.ext h₄, Fin.ext h₃⟩

private theorem flagAddr_inj {r r' : Fin 2} {i i' : Nat} (h : flagAddr r i = flagAddr r' i') :
    r = r' ∧ i = i' := by
  unfold flagAddr at h
  injection h with hsp _ hi
  injection hsp with hr
  exact ⟨Fin.ext hr, hi⟩

private theorem po_hb {P} {l : Launch P} {h : History} {p : Addr} {a : Agent} {i j : Nat}
    (hij : i < j)
    (hi : (h[i]? >>= Occurrence.program?) = some a)
    (hj : (h[j]? >>= Occurrence.program?) = some a) :
    HB l h p i j := by
  obtain ⟨x, hx, hpx⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, hpy⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem po_le_hb {P} {l : Launch P} {h : History} {p : Addr} {a : Agent} {i j k : Nat}
    (hij : i ≤ j)
    (hi : (h[i]? >>= Occurrence.program?) = some a)
    (hj : (h[j]? >>= Occurrence.program?) = some a)
    (hjk : HB l h p j k) :
    HB l h p i k := by
  rcases Nat.eq_or_lt_of_le hij with rfl | hlt
  · exact hjk
  · exact (po_hb hlt hi hj).trans hjk

private theorem hb_po_le {P} {l : Launch P} {h : History} {p : Addr} {a : Agent} {i j k : Nat}
    (hij : HB l h p i j)
    (hjk : j ≤ k)
    (hj : (h[j]? >>= Occurrence.program?) = some a)
    (hk : (h[k]? >>= Occurrence.program?) = some a) :
    HB l h p i k := by
  rcases Nat.eq_or_lt_of_le hjk with rfl | hlt
  · exact hij
  · exact hij.trans (po_hb hlt hj hk)

/-- Count of arrivals of `who` on `phaseCounter r epoch` in `h.take n`. -/
def phaseArrivals (h : History) (r : Fin 2) (epoch n : Nat) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩))

private theorem k15_cta_round_hb {P} {l : Launch P} {h : History} {p : Addr}
    {r t₁ t₂ : Fin 2} {epoch k i j : Nat}
    (hroster : l.roster (phaseCounter r epoch) = some [laneAgent r 0, laneAgent r 1])
    (hinit : l.initialCount (phaseCounter r epoch) = 0)
    (hk : 0 < k) (hij : i < j)
    (hi : (h[i]? >>= Occurrence.event?) =
      some (laneAgent r t₁, .bump ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩))
    (hj : (h[j]? >>= Occurrence.event?) =
      some (laneAgent r t₂, .wait (phaseCounter r epoch) .ge (k * 2) (.atomic .cta .acquire)))
    (honly : ∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounter r epoch →
      ae.1 ∈ [laneAgent r 0, laneAgent r 1] ∧
      ae.2 = .bump ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩)
    (harrI : phaseArrivals h r epoch (i + 1) (laneAgent r t₁) = k)
    (harr0 : k ≤ phaseArrivals h r epoch j (laneAgent r 0))
    (harr1 : k ≤ phaseArrivals h r epoch j (laneAgent r 1)) :
    HB l h p i j := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp hj
  refine .single ⟨x, y, hx, hy, hij, Or.inr (Or.inl ?_)⟩
  refine ⟨phaseCounter r epoch, laneAgent r t₁, laneAgent r t₂,
    .atomic .cta .release, .atomic .cta .acquire, [laneAgent r 0, laneAgent r 1], k,
    trivial, hroster, by simp [laneAgent], ?_, ?_, hinit, hk, hij, hi, hj, honly,
    ⟨harrI, ?_⟩, ?_⟩
  · fin_cases t₁ <;> simp
  · fin_cases t₂ <;> simp
  · intro who hmem
    simp only [List.mem_cons, List.mem_nil_iff, or_false] at hmem
    rcases hmem with rfl | rfl
    · exact harr0
    · exact harr1
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, Agent.cta?]

private theorem k15_flag_sync_hb {P} {l : Launch P} {h : History} {p : Addr}
    {r₁ r₂ : Fin 2} {base target i j : Nat}
    (hij : i < j)
    (hi : (h[i]? >>= Occurrence.event?) =
      some (laneAgent r₁ r₂, .access .store (flagAddr r₂ (base + r₁.val)) (.atomic .sys .release)))
    (hj : (h[j]? >>= Occurrence.event?) =
      some (laneAgent r₂ r₁, .wait (.word (flagAddr r₂ (base + r₁.val))) .eq target (.atomic .sys .acquire)))
    (hnoWrite : ∀ m x, i < m → m < j → h[m]? = some x →
      x.extendsRelease (.word (flagAddr r₂ (base + r₁.val)))) :
    HB l h p i j := by
  have hedge : SyncEdge l.reach p
      (laneAgent r₁ r₂, .access .store (flagAddr r₂ (base + r₁.val)) (.atomic .sys .release))
      (laneAgent r₂ r₁, .wait (.word (flagAddr r₂ (base + r₁.val))) .eq target (.atomic .sys .acquire)) :=
    ⟨.word (flagAddr r₂ (base + r₁.val)), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
  have hrf : ReadsFrom h i j (.word (flagAddr r₂ (base + r₁.val))) :=
    ⟨hij, hnoWrite, by simp [Counter.IsBarrier]⟩
  exact SyncEdge.hb_of_readsFrom hedge hi hj rfl hrf

private theorem countP_filterMap_append {α β : Type} (l₁ l₂ : List α) (f : α → Option β) (p : β → Bool) :
    ((l₁ ++ l₂).filterMap f).countP p = (l₁.filterMap f).countP p + (l₂.filterMap f).countP p := by
  simp [List.filterMap_append, List.countP_append]

private theorem phaseArrivals_take_succ {h : History} {r : Fin 2} {epoch n : Nat} {who : Agent}
    {x : Occurrence} (hget : h[n]? = some x) :
    phaseArrivals h r epoch (n + 1) who =
      phaseArrivals h r epoch n who +
        (([x].filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩))) := by
  unfold phaseArrivals
  rw [List.take_add_one, hget]
  simp

private theorem phaseArrivals_eq_of_indices {h : History} {r l : Fin 2} {epoch n : Nat}
    {idxs : List Nat}
    (hnodup : idxs.Nodup)
    (hbound : ∀ k ∈ idxs, k < h.length)
    (hmem : ∀ k < h.length,
      (∃ x, h[k]? = some x ∧ ∃ ae ∈ x.event?,
        ae.1 = laneAgent r l ∧ ae.2.bump? = some ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩) ↔
      k ∈ idxs) :
    phaseArrivals h r epoch n (laneAgent r l) = (idxs.filter (fun k => decide (k < n))).length := by
  induction n with
  | zero =>
      simp [phaseArrivals]
  | succ m ih =>
      by_cases hlt : m < h.length
      · have hx : h[m]? = some h[m] := List.getElem?_eq_getElem hlt
        rw [phaseArrivals_take_succ hx, ih]
        have hstep :
            (([h[m]].filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = laneAgent r l ∧
                ae.2.bump? = some ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩))) =
            if m ∈ idxs then 1 else 0 := by
          cases hxev : h[m].event? with
          | none =>
              have hnot : m ∉ idxs := by
                intro hm
                obtain ⟨x', hx', ae, hae, h1, h2⟩ := (hmem m hlt).mpr hm
                rw [hx, Option.some.injEq] at hx'
                subst hx'
                simp [hxev] at hae
              simp [hxev, hnot]
          | some ae =>
              by_cases hmatch : ae.1 = laneAgent r l ∧
                  ae.2.bump? = some ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩
              · have hin : m ∈ idxs := (hmem m hlt).mp ⟨h[m], hx, ae, by simp [hxev], hmatch.1, hmatch.2⟩
                simp [hxev, hmatch, hin]
              · have hnot : m ∉ idxs := by
                  intro hm
                  obtain ⟨x', hx', ae', hae', h1, h2⟩ := (hmem m hlt).mpr hm
                  rw [hx, Option.some.injEq] at hx'
                  subst hx'
                  simp only [hxev, Option.mem_def, Option.some.injEq] at hae'
                  subst hae'
                  exact hmatch ⟨h1, h2⟩
                simp [hxev, hmatch, hnot]
        rw [hstep]
        clear hstep ih hmem hx hlt hbound
        induction idxs with
        | nil => simp
        | cons a rest ihlist =>
            obtain ⟨haNotMem, hnodupRest⟩ := List.nodup_cons.mp hnodup
            have hih := ihlist hnodupRest
            by_cases hma : m = a
            · subst hma
              have h1 : decide (m < m + 1) = Bool.true := decide_eq_true (by omega)
              have h2 : decide (m < m) = Bool.false := decide_eq_false (by omega)
              simp only [List.filter_cons, h1, h2, ↓reduceIte, Bool.false_eq_true,
                List.length_cons, List.mem_cons, true_or, haNotMem] at hih ⊢
              omega
            · by_cases hal : a < m
              · have h1 : decide (a < m + 1) = Bool.true := decide_eq_true (by omega)
                have h2 : decide (a < m) = Bool.true := decide_eq_true hal
                simp only [List.filter_cons, h1, h2, ↓reduceIte, List.length_cons,
                  List.mem_cons, hma, false_or]
                omega
              · have h1 : decide (a < m + 1) = Bool.false := decide_eq_false (by omega)
                have h2 : decide (a < m) = Bool.false := decide_eq_false hal
                simp only [List.filter_cons, h1, h2, Bool.false_eq_true, ↓reduceIte,
                  List.mem_cons, hma, false_or]
                exact hih
      · have htake : h.take (m + 1) = h.take m := by
          rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
        unfold phaseArrivals at ih ⊢
        rw [htake, ih]
        have hfilt : idxs.filter (fun k => decide (k < m + 1)) = idxs.filter (fun k => decide (k < m)) := by
          apply List.filter_congr
          intro a ha
          have hal : a < h.length := hbound a ha
          have h1 : a < m := by omega
          have h2 : a < m + 1 := by omega
          simp [h1, h2]
        rw [hfilt]

/-- Helper: in `Counter.value (fun _ => 0) tr c`, appending a single event updates
the count predictably for `phaseCounter r epoch`. -/
private theorem count_append_event {P} {l : Launch P} {s : Machine} {a : Agent} {e : Emission}
    {r : Fin 2} {epoch : Nat}
    (_hinit : l.initialCount (phaseCounter r epoch) = 0) :
    let m' : Machine := { s with history := s.history ++ [.issued a e] }
    (m'.count? l.initialCount (phaseCounter r epoch)) =
      (s.count? l.initialCount (phaseCounter r epoch)).map (fun n =>
        match e.event.bump? with
        | some b => if b.counter = phaseCounter r epoch then b.op.apply n b.amount else n
        | none => n) := by
  dsimp only
  simp only [Machine.count?, Machine.trace, List.filterMap_append, List.filterMap_cons,
    List.filterMap_nil, Occurrence.event?, phaseCounter, Counter.value, List.foldl_append,
    List.foldl_cons, List.foldl_nil, Option.map_some]
  cases hb : e.event.bump? with
  | none => simp
  | some b =>
      by_cases hcb : b.counter = Counter.phase ⟨r.val, [0]⟩ epoch
      · simp [hcb]
      · simp [hcb]

private theorem count_append_segment {P} {l : Launch P} {s : Machine} {mem' : DistState} {a : Agent}
    {rd wr : Set Addr} {r : Fin 2} {epoch : Nat} :
    ({ mem := mem', history := s.history ++ [.segment a rd wr], pending := s.pending } : Machine).count?
      l.initialCount (phaseCounter r epoch) =
    s.count? l.initialCount (phaseCounter r epoch) := by
  simp [Machine.count?, Machine.trace, List.filterMap_append, Occurrence.event?, phaseCounter]

/-- Firing a singleton group `[e]` transitions `s` in a single `Fire` step. -/
private theorem fireGroup_singleton_inv {P} {l : Launch P} {a : Agent} {s final : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (hfg : FireGroup l a s [e] final vs) :
    ∃ v, vs = [v] ∧ final.history = s.history ++ [.issued a e] ∧
      Fire l s e final.mem final.pending v := by
  cases hfg with
  | cons _ _ _ fire rest =>
      cases rest with
      | nil => exact ⟨_, rfl, rfl, fire⟩

private theorem fire_store_cell_same {P} {l : Launch P} {s : Machine} {a : Agent} {p : Addr}
    {m : Mode} {v : MemCell} {mem : DistState} {pend : List Outstanding} {rv : Option MemCell}
    (hf : Fire l s ⟨a, .access .store p m, .store v⟩ mem pend rv) :
    mem.cell p = v := by
  cases hf with
  | store => exact l.cells.read_same s.mem p v

private theorem fire_wait_inv {P} {l : Launch P} {s : Machine} {a : Agent} {c : Counter}
    {cmp : Cmp} {n : Nat} {m : Mode} {mem : DistState} {pend : List Outstanding} {rv : Option MemCell}
    (hf : Fire l s ⟨a, .wait c cmp n m, .noValue⟩ mem pend rv) :
    ∃ old, s.count? l.initialCount c = some old ∧ cmp.holds old n := by
  cases hf with
  | wait _ _ _ _ _ old hread henabled => exact ⟨old, hread, henabled⟩

private theorem fire_cell_eq_of_nonwriting {P} {l : Launch P} {s : Machine} {e : Emission}
    {mem : DistState} {pend : List Outstanding} {rv : Option MemCell} {p : Addr}
    (hf : Fire l s e mem pend rv)
    (hneStore : ∀ m, e.event ≠ .access .store p m)
    (hneUpd : ∀ m, e.event ≠ .access .update p m)
    (hneBump : ∀ b, e.event = .bump b → b.counter ≠ .word p) :
    mem.cell p = s.mem.cell p := by
  cases hf with
  | load => rfl
  | store a dst m v =>
      exact l.cells.read_other s.mem dst p v (fun heq => hneStore m (by rw [heq]))
  | update a dst m f =>
      exact l.cells.read_other s.mem dst p _ (fun heq => hneUpd m (by rw [heq]))
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
      cases hb : b with
      | mk c op amt m =>
          cases c with
          | word q =>
              have hne : p ≠ q := fun heq => hneBump ⟨.word q, op, amt, m⟩ (by rw [hb]) (by rw [heq])
              cases op <;> simp [bumpMem]
              · exact l.cells.read_other s.mem q p _ hne
              · exact l.cells.read_other s.mem q p _ hne
          | phase _ _ => simp [bumpMem]
          | rendezvous _ => simp [bumpMem]
          | delivered _ => simp [bumpMem]
  | discardAdd a dst n m old _ =>
      have hne : p ≠ dst := fun heq => hneBump ⟨.word dst, .add, n, m⟩ rfl (by rw [heq])
      exact l.cells.read_other s.mem dst p _ hne
  | initiate => rfl

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h : { (σ₂.view a) with mem := (σ₃.view a).mem } = σ₃.view a := h23
  rw [← h12] at h
  exact h

/-- Helper: a segment occurrence whose write set omits `q` extends any release on `.word q`. -/
private theorem segment_extendsRelease {a : Agent} {rd wr : Set Addr} {q : Addr}
    (hnot : q ∉ wr) : (Occurrence.segment a rd wr).extendsRelease (.word q) := by
  intro k m hacc hwr
  cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
  exact absurd hacc hnot

/-- Helper: an `.issued` occurrence extends a release on `.word q` whenever it is
not a store/update/set/add to `q`. -/
private theorem k15Em_extendsRelease {a : Agent} {epoch target : Nat} {r l : Fin 2} {k : Fin 8}
    {q : Addr}
    (hneq : k.val = 0 → q ≠ flagAddr l r.val)
    (hneq4 : k.val = 4 → q ≠ flagAddr l (2 + r.val)) :
    (Occurrence.issued a (k15RoundEm epoch target r l k)).extendsRelease (.word q) := by
  intro kind m hacc hwr
  fin_cases k
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact absurd rfl (hneq rfl)
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses] at hacc
    rcases hacc with ⟨rfl, _, _⟩
    simp [AccessKind.writes] at hwr
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses, Bump.accesses, phaseCounter] at hacc
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses, phaseCounter] at hacc
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact absurd rfl (hneq4 rfl)
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses] at hacc
    rcases hacc with ⟨rfl, _, _⟩
    simp [AccessKind.writes] at hwr
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses, Bump.accesses, phaseCounter] at hacc
  · simp [k15RoundEm, k15RoundGroups, Occurrence.access, Event.accesses, phaseCounter] at hacc

/-! ## Unified 5-hop K15 round HB theorem -/

/-- Abstract 5-hop K15 round barrier theorem: given any launch `l`, history `h`,
and one completed K15 round `(epoch, target)` with CTA rosters, `initialCount = 0`,
and the per-lane emission positions satisfying the round's CTA-barrier and
bank-1 release/acquire invariants, EVERY occurrence of `(r₁, t₁)` at or before
its bank-0 CTA arrival happens-before (`HB`) EVERY occurrence of `(r₂, t₂)` at
or after its bank-1 CTA wait, for ALL `r₁ t₁ r₂ t₂ : Fin 2` and ALL `p : Addr`. -/
private theorem k15_five_hop_hb {P} {l : Launch P} {h : History} {p : Addr}
    {epoch target : Nat}
    (hroster : ∀ r : Fin 2, l.roster (phaseCounter r epoch) = some [laneAgent r 0, laneAgent r 1])
    (hinit : ∀ r : Fin 2, l.initialCount (phaseCounter r epoch) = 0)
    (pos : Fin 2 → Fin 2 → Fin 8 → Nat)
    (hposLt : ∀ r l k, pos r l k < h.length)
    (hposMono : ∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val → pos r l k₁ < pos r l k₂)
    (hposIssued : ∀ r l (k : Fin 8),
      h[pos r l k]? = some (.issued (laneAgent r l) (k15RoundEm epoch target r l k)))
    (honlyBump : ∀ r : Fin 2, ∀ idx < h.length, ∀ x, h[idx]? = some x →
      ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?, b.counter = phaseCounter r epoch →
        ∃ l : Fin 2, (idx = pos r l ⟨2, by omega⟩ ∨ idx = pos r l ⟨6, by omega⟩) ∧
          ae = (laneAgent r l, .bump ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩))
    (hwait0 : ∀ r l t : Fin 2, pos r t ⟨2, by omega⟩ < pos r l ⟨3, by omega⟩)
    (hwait1 : ∀ r l t : Fin 2, pos r t ⟨6, by omega⟩ < pos r l ⟨7, by omega⟩)
    (hld1 : ∀ r l : Fin 2, pos l r ⟨4, by omega⟩ < pos r l ⟨5, by omega⟩)
    (hnoWrite1 : ∀ r₁ r₂ : Fin 2, ∀ m x,
      pos r₁ r₂ ⟨4, by omega⟩ < m → m < pos r₂ r₁ ⟨5, by omega⟩ → h[m]? = some x →
      x.extendsRelease (.word (flagAddr r₂ (2 + r₁.val))))
    (r₁ t₁ r₂ t₂ : Fin 2)
    {iBefore iAfter : Nat}
    (hiLe : iBefore ≤ pos r₁ t₁ ⟨2, by omega⟩)
    (hiProg : (h[iBefore]? >>= Occurrence.program?) = some (laneAgent r₁ t₁))
    (hjGe : pos r₂ t₂ ⟨7, by omega⟩ ≤ iAfter)
    (hjProg : (h[iAfter]? >>= Occurrence.program?) = some (laneAgent r₂ t₂)) :
    HB l h p iBefore iAfter := by
  -- Phase arrival counting helper for this round's epoch
  have harr : ∀ r l : Fin 2, ∀ n : Nat,
      phaseArrivals h r epoch n (laneAgent r l) =
        ([pos r l ⟨2, by omega⟩, pos r l ⟨6, by omega⟩].filter (fun k => decide (k < n))).length := by
    intro r l n
    have h26 : pos r l ⟨2, by omega⟩ < pos r l ⟨6, by omega⟩ := hposMono r l ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
    apply phaseArrivals_eq_of_indices
    · exact List.nodup_cons.mpr ⟨by simpa using Nat.ne_of_lt h26, List.nodup_singleton _⟩
    · intro k hk
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hk
      rcases hk with rfl | rfl <;> exact hposLt r l _
    · intro k hk
      constructor
      · rintro ⟨x, hx, ae, hae, ha1, hb⟩
        obtain ⟨l', hidx, haeEq⟩ := honlyBump r k hk x hx ae hae _ hb rfl
        have hll : l' = l := by
          have : laneAgent r l' = laneAgent r l := by rw [← ha1, haeEq]
          exact (laneAgent_inj this).2
        subst hll
        simp only [List.mem_cons, List.mem_nil_iff, or_false]
        exact hidx
      · intro hmem
        simp only [List.mem_cons, List.mem_nil_iff, or_false] at hmem
        rcases hmem with rfl | rfl
        · refine ⟨_, hposIssued r l ⟨2, by omega⟩,
            (laneAgent r l, (k15RoundEm epoch target r l ⟨2, by omega⟩).event),
            by simp [Occurrence.event?, k15RoundEm, k15RoundGroups], rfl, ?_⟩
          simp [k15RoundEm, k15RoundGroups, Event.bump?]
        · refine ⟨_, hposIssued r l ⟨6, by omega⟩,
            (laneAgent r l, (k15RoundEm epoch target r l ⟨6, by omega⟩).event),
            by simp [Occurrence.event?, k15RoundEm, k15RoundGroups], rfl, ?_⟩
          simp [k15RoundEm, k15RoundGroups, Event.bump?]
  have honlyTake : ∀ r : Fin 2, ∀ j : Nat, ∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?,
      b.counter = phaseCounter r epoch →
      ae.1 ∈ [laneAgent r 0, laneAgent r 1] ∧
      ae.2 = .bump ⟨phaseCounter r epoch, .add, 1, .atomic .cta .release⟩ := by
    intro r j x hx ae hae b hb hc
    obtain ⟨idx, hidxLt, hget⟩ := List.mem_iff_getElem.mp (List.mem_of_mem_take hx)
    obtain ⟨l', _, haeEq⟩ := honlyBump r idx hidxLt x (by rw [List.getElem?_eq_getElem hidxLt, hget]) ae hae b hb hc
    rw [haeEq]
    exact ⟨by fin_cases l' <;> simp, rfl⟩
  have hEv : ∀ r l (k : Fin 8),
      (h[pos r l k]? >>= Occurrence.event?) =
        some ((k15RoundEm epoch target r l k).actor, (k15RoundEm epoch target r l k).event) := by
    intro r l k
    rw [hposIssued r l k]; rfl
  have hProg : ∀ r l (k : Fin 8),
      (h[pos r l k]? >>= Occurrence.program?) = some (laneAgent r l) := by
    intro r l k
    rw [hposIssued r l k]; rfl
  -- Hop 1: bank-0 CTA barrier on `r₁` from `pos r₁ t₁ 2` to `pos r₁ r₂ 3`
  have hop1 : HB l h p (pos r₁ t₁ ⟨2, by omega⟩) (pos r₁ r₂ ⟨3, by omega⟩) := by
    have hlt1 : pos r₁ t₁ ⟨2, by omega⟩ < pos r₁ r₂ ⟨3, by omega⟩ := hwait0 r₁ r₂ t₁
    have h26t1 : pos r₁ t₁ ⟨2, by omega⟩ < pos r₁ t₁ ⟨6, by omega⟩ :=
      hposMono r₁ t₁ ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
    have harrI : phaseArrivals h r₁ epoch (pos r₁ t₁ ⟨2, by omega⟩ + 1) (laneAgent r₁ t₁) = 1 := by
      rw [harr r₁ t₁]
      have h1 : decide (pos r₁ t₁ ⟨2, by omega⟩ < pos r₁ t₁ ⟨2, by omega⟩ + 1) = Bool.true :=
        decide_eq_true (by omega)
      have h2 : decide (pos r₁ t₁ ⟨6, by omega⟩ < pos r₁ t₁ ⟨2, by omega⟩ + 1) = Bool.false :=
        decide_eq_false (by omega)
      simp only [List.filter_cons, List.filter_nil, h1, h2, ↓reduceIte, Bool.false_eq_true,
        List.length_cons, List.length_nil]
    have harr0 : 1 ≤ phaseArrivals h r₁ epoch (pos r₁ r₂ ⟨3, by omega⟩) (laneAgent r₁ 0) := by
      rw [harr r₁ 0]
      have h0 : decide (pos r₁ 0 ⟨2, by omega⟩ < pos r₁ r₂ ⟨3, by omega⟩) = Bool.true :=
        decide_eq_true (hwait0 r₁ r₂ 0)
      simp only [List.filter_cons, h0, ↓reduceIte, List.length_cons]
      omega
    have harr1 : 1 ≤ phaseArrivals h r₁ epoch (pos r₁ r₂ ⟨3, by omega⟩) (laneAgent r₁ 1) := by
      rw [harr r₁ 1]
      have h1 : decide (pos r₁ 1 ⟨2, by omega⟩ < pos r₁ r₂ ⟨3, by omega⟩) = Bool.true :=
        decide_eq_true (hwait0 r₁ r₂ 1)
      simp only [List.filter_cons, h1, ↓reduceIte, List.length_cons]
      omega
    exact k15_cta_round_hb (k := 1) (hroster r₁) (hinit r₁) (by omega) hlt1
      (by simpa [k15RoundEm, k15RoundGroups] using hEv r₁ t₁ ⟨2, by omega⟩)
      (by simpa [k15RoundEm, k15RoundGroups] using hEv r₁ r₂ ⟨3, by omega⟩)
      (honlyTake r₁ _) harrI harr0 harr1
  -- Hop 2: PO on `(r₁, r₂)` from `pos r₁ r₂ 3` to `pos r₁ r₂ 4`
  have hop2 : HB l h p (pos r₁ r₂ ⟨3, by omega⟩) (pos r₁ r₂ ⟨4, by omega⟩) :=
    po_hb (hposMono r₁ r₂ ⟨3, by omega⟩ ⟨4, by omega⟩ (by dsimp; omega))
      (hProg r₁ r₂ ⟨3, by omega⟩) (hProg r₁ r₂ ⟨4, by omega⟩)
  -- Hop 3: cross-rank bank-1 sys release/acquire from `(r₁, r₂)` to `(r₂, r₁)`
  have hop3 : HB l h p (pos r₁ r₂ ⟨4, by omega⟩) (pos r₂ r₁ ⟨5, by omega⟩) :=
    k15_flag_sync_hb (hld1 r₂ r₁)
      (by simpa [k15RoundEm, k15RoundGroups] using hEv r₁ r₂ ⟨4, by omega⟩)
      (by simpa [k15RoundEm, k15RoundGroups] using hEv r₂ r₁ ⟨5, by omega⟩)
      (hnoWrite1 r₁ r₂)
  -- Hop 4: PO on `(r₂, r₁)` from `pos r₂ r₁ 5` to `pos r₂ r₁ 6`
  have hop4 : HB l h p (pos r₂ r₁ ⟨5, by omega⟩) (pos r₂ r₁ ⟨6, by omega⟩) :=
    po_hb (hposMono r₂ r₁ ⟨5, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega))
      (hProg r₂ r₁ ⟨5, by omega⟩) (hProg r₂ r₁ ⟨6, by omega⟩)
  -- Hop 5: bank-1 CTA barrier on `r₂` from `pos r₂ r₁ 6` to `pos r₂ t₂ 7`
  have hop5 : HB l h p (pos r₂ r₁ ⟨6, by omega⟩) (pos r₂ t₂ ⟨7, by omega⟩) := by
    have hlt5 : pos r₂ r₁ ⟨6, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩ := hwait1 r₂ t₂ r₁
    have h26r1 : pos r₂ r₁ ⟨2, by omega⟩ < pos r₂ r₁ ⟨6, by omega⟩ :=
      hposMono r₂ r₁ ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
    have harrI : phaseArrivals h r₂ epoch (pos r₂ r₁ ⟨6, by omega⟩ + 1) (laneAgent r₂ r₁) = 2 := by
      rw [harr r₂ r₁]
      have h1 : decide (pos r₂ r₁ ⟨2, by omega⟩ < pos r₂ r₁ ⟨6, by omega⟩ + 1) = Bool.true :=
        decide_eq_true (by omega)
      have h2 : decide (pos r₂ r₁ ⟨6, by omega⟩ < pos r₂ r₁ ⟨6, by omega⟩ + 1) = Bool.true :=
        decide_eq_true (by omega)
      simp only [List.filter_cons, List.filter_nil, h1, h2, ↓reduceIte,
        List.length_cons, List.length_nil]
    have harr0 : 2 ≤ phaseArrivals h r₂ epoch (pos r₂ t₂ ⟨7, by omega⟩) (laneAgent r₂ 0) := by
      rw [harr r₂ 0]
      have h26 : pos r₂ 0 ⟨2, by omega⟩ < pos r₂ 0 ⟨6, by omega⟩ :=
        hposMono r₂ 0 ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
      have h67 : pos r₂ 0 ⟨6, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩ := hwait1 r₂ t₂ 0
      have h27 : decide (pos r₂ 0 ⟨2, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩) = Bool.true :=
        decide_eq_true (lt_trans h26 h67)
      have h67d : decide (pos r₂ 0 ⟨6, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩) = Bool.true :=
        decide_eq_true h67
      simp only [List.filter_cons, List.filter_nil, h27, h67d, ↓reduceIte,
        List.length_cons, List.length_nil]
      omega
    have harr1 : 2 ≤ phaseArrivals h r₂ epoch (pos r₂ t₂ ⟨7, by omega⟩) (laneAgent r₂ 1) := by
      rw [harr r₂ 1]
      have h26 : pos r₂ 1 ⟨2, by omega⟩ < pos r₂ 1 ⟨6, by omega⟩ :=
        hposMono r₂ 1 ⟨2, by omega⟩ ⟨6, by omega⟩ (by dsimp; omega)
      have h67 : pos r₂ 1 ⟨6, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩ := hwait1 r₂ t₂ 1
      have h27 : decide (pos r₂ 1 ⟨2, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩) = Bool.true :=
        decide_eq_true (lt_trans h26 h67)
      have h67d : decide (pos r₂ 1 ⟨6, by omega⟩ < pos r₂ t₂ ⟨7, by omega⟩) = Bool.true :=
        decide_eq_true h67
      simp only [List.filter_cons, List.filter_nil, h27, h67d, ↓reduceIte,
        List.length_cons, List.length_nil]
      omega
    exact k15_cta_round_hb (k := 2) (hroster r₂) (hinit r₂) (by omega) hlt5
      (by simpa [k15RoundEm, k15RoundGroups] using hEv r₂ r₁ ⟨6, by omega⟩)
      (by simpa [k15RoundEm, k15RoundGroups] using hEv r₂ t₂ ⟨7, by omega⟩)
      (honlyTake r₂ _) harrI harr0 harr1
  have hmid : HB l h p (pos r₁ t₁ ⟨2, by omega⟩) (pos r₂ t₂ ⟨7, by omega⟩) :=
    (((hop1.trans hop2).trans hop3).trans hop4).trans hop5
  exact hb_po_le (po_le_hb hiLe hiProg (hProg r₁ t₁ ⟨2, by omega⟩) hmid)
    hjGe (hProg r₂ t₂ ⟨7, by omega⟩) hjProg

/-! ## Part 1: Single-round barrier HB directly on `#1066`'s `k15CursorLaunch` -/

/-- Run invariant for `#1066`'s `k15CursorLaunch w` from `FlagsInitZero init`. -/
private structure K15Run1Inv (w : CellWrites) (c : Config K15State) where
  pendingEmpty : c.pending = []
  liveOnly : ∀ a, (c.pc a).isSome → ∃ r l : Fin 2, a = laneAgent r l
  fired : Fin 2 → Fin 2 → Nat
  firedLe : ∀ r l, fired r l ≤ 8
  pos : ∀ r l, Fin (fired r l) → Nat
  posLt : ∀ r l k, pos r l k < c.history.length
  posMono : ∀ r l (k₁ k₂ : Fin (fired r l)), k₁.val < k₂.val → pos r l k₁ < pos r l k₂
  posIssued : ∀ r l (k : Fin (fired r l)),
    c.history[pos r l k]? =
      some (.issued (laneAgent r l) (k15RoundEm 0 1 r l ⟨k.val, by have := firedLe r l; omega⟩))
  histClassify : ∀ idx < c.history.length, ∀ x, c.history[idx]? = some x →
    (∃ r l rd, x = .segment (laneAgent r l) rd ∅) ∨
    (∃ (r l : Fin 2) (k : Fin (fired r l)), idx = pos r l k ∧
      x = .issued (laneAgent r l) (k15RoundEm 0 1 r l ⟨k.val, by have := firedLe r l; omega⟩))
  pcSync : ∀ r l, match c.pc (laneAgent r l) with
    | none => fired r l = 8
    | some (.ready st) =>
        st.owner = laneAgent r l ∧ ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
          cuts (k15LaneArgs r l) st.cursor s₀ n = some ((k15RoundGroups 0 1 r l).drop (fired r l)) ∧
          cutsAssignOnly (k15LaneArgs r l) st.cursor s₀ n = some Bool.true
    | some (.waiting h t cont) =>
        (k15RoundGroups 0 1 r l)[fired r l]? = some (h, t) ∧
        ∀ vs : List (Option MemCell), vs.length = t.length + 1 →
          (cont vs).owner = laneAgent r l ∧ ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
            cuts (k15LaneArgs r l) (cont vs).cursor s₀ n = some ((k15RoundGroups 0 1 r l).drop (fired r l + 1)) ∧
            cutsAssignOnly (k15LaneArgs r l) (cont vs).cursor s₀ n = some Bool.true
  flag0Val : ∀ r l : Fin 2,
    (c.mem.cell (flagAddr l r.val)).readAs .nat = some (if fired r l = 0 then 0 else 1)
  flag1Val : ∀ r l : Fin 2,
    (c.mem.cell (flagAddr l (2 + r.val))).readAs .nat = some (if fired r l ≤ 4 then 0 else 1)
  phaseVal : ∀ r : Fin 2,
    c.toMachine.count? (k15CursorLaunch w).initialCount (phaseCounter r 0) =
      some ((if fired r 0 ≤ 2 then 0 else if fired r 0 ≤ 6 then 1 else 2) +
            (if fired r 1 ≤ 2 then 0 else if fired r 1 ≤ 6 then 1 else 2))
  wait0Order : ∀ r l : Fin 2, (h : 4 ≤ fired r l) →
    ∀ t : Fin 2, ∃ ht : 3 ≤ fired r t, pos r t ⟨2, by omega⟩ < pos r l ⟨3, by omega⟩
  wait1Order : ∀ r l : Fin 2, (h : 8 ≤ fired r l) →
    ∀ t : Fin 2, ∃ ht : 7 ≤ fired r t, pos r t ⟨6, by omega⟩ < pos r l ⟨7, by omega⟩
  ld1Order : ∀ r l : Fin 2, (h : 6 ≤ fired r l) →
    ∃ hst : 5 ≤ fired l r, pos l r ⟨4, by omega⟩ < pos r l ⟨5, by omega⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
private theorem k15Run1Inv_initial (w : CellWrites) (init : DistState) (hzero : FlagsInitZero init) :
    Nonempty (K15Run1Inv w ((k15CursorLaunch w).initial init)) := by
  refine ⟨
    { pendingEmpty := rfl
      liveOnly := by
        intro a ha
        simp only [Launch.initial, k15CursorLaunch, Option.isSome_map] at ha
        split at ha
        · rename_i args body hs
          obtain ⟨r, l, rfl, -, -⟩ := k15ThreadSpec_cases hs
          exact ⟨r, l, rfl⟩
        · simp at ha
      fired := fun _ _ => 0
      firedLe := fun _ _ => by omega
      pos := fun _ _ k => Fin.elim0 k
      posLt := fun _ _ k => Fin.elim0 k
      posMono := fun _ _ k => Fin.elim0 k
      posIssued := fun _ _ k => Fin.elim0 k
      histClassify := fun _ h => by simp [Launch.initial, List.length_nil] at h
      pcSync := by
        intro r l
        have hs := k15ThreadSpec_lane r l
        have hstart : ((k15CursorLaunch w).initial init).pc (laneAgent r l) =
            some (.ready ⟨laneAgent r l, (k15Body "flag" r.val r.val 2 1).start,
              k15LaneArgs r l, k15Body "flag" r.val r.val 2 1, hs, .start⟩) := by
          simp only [Launch.initial, k15CursorLaunch]
          split
          · rename_i args body h'; rw [hs] at h'; cases h'; rfl
          · rename_i h'; rw [hs] at h'; cases h'
        rw [hstart]
        refine ⟨rfl, init.view (laneAgent r l), 8, BlockState.AgreeOn.refl _ _, ?_, ?_⟩
        · fin_cases r <;> fin_cases l <;> rfl'
        · fin_cases r <;> fin_cases l <;> rfl'
      flag0Val := fun r l => by simpa [Launch.initial] using hzero l ⟨r.val, by omega⟩
      flag1Val := fun r l => by simpa [Launch.initial] using hzero l ⟨2 + r.val, by omega⟩
      phaseVal := fun r => by simp [Launch.initial, Machine.count?, Machine.trace, phaseCounter,
        k15CursorLaunch, Launch.initialCount, Counter.value]
      wait0Order := fun _ _ h => by omega
      wait1Order := fun _ _ h => by omega
      ld1Order := fun _ _ h => by omega }⟩

private theorem k15Run1Inv_step {w : CellWrites} {c d : Config K15State} {ch : Choice}
    (hinv : Nonempty (K15Run1Inv w c)) (hs : step (k15CursorLaunch w) c ch d) :
    Nonempty (K15Run1Inv w d) := by
  obtain ⟨inv⟩ := hinv
  cases hs with
  | @segment a st seg mem atPC code owner access success =>
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨own, s₀, n, agree, hcut, hassign⟩ := hpc₀
      have hrf := st.cursor_readFree
      have hbr := k15LaneArgs_byteRangeRespects r₀ l₀
      -- Extract `prepare` and show `seg.writes c.mem = ∅` and `mem.cell = c.mem.cell`
      have hwriteEmpty : seg.writes c.mem = ∅ := by
        rw [code, k15CursorLaunch_segment]
        dsimp only [agentProgramLocal]
        cases n with
        | zero =>
            unfold cutsAssignOnly at hassign
            simp only [Bind.bind, Option.bind_eq_some_iff] at hassign
            obtain ⟨prep, hprep, _, _, hret⟩ := hassign
            have hass : stmtsAssignOnly prep.evaluated.code = Bool.true := Option.some.inj hret
            obtain ⟨prep', hprep', _, hcode, _, _⟩ := prepare_agree hbr hrf agree hprep
            have hpl : prepareLocal (k15LaneArgs r₀ l₀) st.cursor c.mem = some prep' := hprep'
            have hent : enterDist (k15LaneArgs r₀ l₀) st.cursor c.mem = some c.mem := by
              simp [enterDist, hrf.1]
            rw [hpl, hent]
            have he := stmtsFoot_writes_empty_of_assignOnly hass (c.mem.view (laneAgent r₀ l₀))
            ext p; simp [Segment.ofStmts, k15LaneArgs, hcode, he]
        | succ n' =>
            unfold cutsAssignOnly at hassign
            simp only [Bind.bind, Option.bind_eq_some_iff] at hassign
            obtain ⟨prep, hprep, ⟨g, rest⟩, _, _, _, tail, _, hret⟩ := hassign
            have hass : stmtsAssignOnly prep.evaluated.code = Bool.true :=
              (Bool.and_eq_true _ _).mp (Option.some.inj hret) |>.1
            obtain ⟨prep', hprep', _, hcode, _, _⟩ := prepare_agree hbr hrf agree hprep
            have hpl : prepareLocal (k15LaneArgs r₀ l₀) st.cursor c.mem = some prep' := hprep'
            have hent : enterDist (k15LaneArgs r₀ l₀) st.cursor c.mem = some c.mem := by
              simp [enterDist, hrf.1]
            rw [hpl, hent]
            have he := stmtsFoot_writes_empty_of_assignOnly hass (c.mem.view (laneAgent r₀ l₀))
            ext p; simp [Segment.ofStmts, k15LaneArgs, hcode, he]
      have hmemCell : ∀ p, mem.cell p = c.mem.cell p := by
        intro p
        have hfp := k15CursorLaunch_footprints w (laneAgent r₀ l₀) st
        have hconf := hfp.frame c.mem mem (code ▸ success) p
        rw [← code, hwriteEmpty] at hconf
        exact hconf (by simp)
      refine ⟨
        { pendingEmpty := inv.pendingEmpty
          liveOnly := by
            intro x hx
            by_cases hxa : x = laneAgent r₀ l₀
            · exact ⟨r₀, l₀, hxa⟩
            · exact inv.liveOnly x (by simpa [Function.update_of_ne hxa] using hx)
          fired := inv.fired
          firedLe := inv.firedLe
          pos := inv.pos
          posLt := fun r l k => by
            simp only [List.length_append, List.length_singleton]
            exact Nat.lt_succ_of_lt (inv.posLt r l k)
          posMono := inv.posMono
          posIssued := fun r l k => by
            rw [List.getElem?_append_left (inv.posLt r l k)]
            exact inv.posIssued r l k
          histClassify := by
            intro idx hlt x hx
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx < c.history.length
            · rw [List.getElem?_append_left hlt'] at hx
              exact inv.histClassify idx hlt' x hx
            · have heq : idx = c.history.length := by omega
              subst heq
              rw [List.getElem?_append_right (le_refl _)] at hx
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
              subst hx
              exact Or.inl ⟨r₀, l₀, seg.reads c.mem, by rw [hwriteEmpty]⟩
          pcSync := by
            intro r l
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              simp only [Function.update_self]
              cases n with
              | zero =>
                  unfold cuts at hcut
                  obtain ⟨prep, hprep, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨_, hnone, hret⟩ := Option.bind_eq_some_iff.mp hcut
                  have hdropNil : (k15RoundGroups 0 1 r l).drop (inv.fired r l) = [] := (Option.some.inj hret).symm
                  have hfired8 : inv.fired r l = 8 := by
                    have hle := inv.firedLe r l
                    have hlen : ((k15RoundGroups 0 1 r l).drop (inv.fired r l)).length = 0 := by
                      rw [hdropNil]; rfl
                    simp [k15RoundGroups] at hlen; omega
                  have hnextNone : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone)
                  obtain ⟨prep', hprep', hn, _, _, _⟩ := prepare_agree hbr hrf agree hprep
                  have hfin : (agentProgramLocal (k15LaneArgs r l)).next st.cursor c.mem = .finish := by
                    unfold agentProgramLocal; dsimp only
                    have hpl : prepareLocal (k15LaneArgs r l) st.cursor c.mem = some prep' := hprep'
                    rw [hpl, Option.bind_some, hn, hnextNone]
                  rw [(k15CursorLaunch_next (w := w) own).1 hfin]
                  exact hfired8
              | succ n' =>
                  unfold cuts at hcut
                  obtain ⟨prep, hprep, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨⟨group, rest⟩, hnext, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨_, hread, hcut⟩ := Option.bind_eq_some_iff.mp hcut
                  obtain ⟨tail, htail, hret⟩ := Option.bind_eq_some_iff.mp hcut
                  unfold cutsAssignOnly at hassign
                  simp only [Bind.bind, hprep, hnext, hread, Option.bind_some, Option.bind_eq_some_iff] at hassign
                  obtain ⟨tailA, htailA, hretA⟩ := hassign
                  have htailTrue : tailA = Bool.true := (Bool.and_eq_true _ _).mp (Option.some.inj hretA) |>.2
                  subst htailTrue
                  have hdrop : (k15RoundGroups 0 1 r l).drop (inv.fired r l) = _ := (Option.some.inj hret).symm
                  have hrl : group.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hread)
                  obtain ⟨prep', hprep', hn, hcode, agree', enter⟩ := prepare_agree hbr hrf agree hprep
                  have emit : (agentProgramLocal (k15LaneArgs r l)).next st.cursor c.mem =
                      .emitGroup (group.head.emission (k15LaneArgs r l).agent)
                        (group.tail.map (·.emission (k15LaneArgs r l).agent)) (rest.resume group) := by
                    unfold agentProgramLocal; dsimp only
                    have hpl : prepareLocal (k15LaneArgs r l) st.cursor c.mem = some prep' := hprep'
                    rw [hpl, Option.bind_some, hn, hnext]
                  obtain ⟨k', hk', hcont⟩ := (k15CursorLaunch_next (w := w) own).2 _ _ _ emit
                  have hmemView : mem.view (laneAgent r l) = prep'.evaluated.state := by
                    rw [code, k15CursorLaunch_segment] at success
                    have runs := Cursor.prepare_code_runs hprep' enter
                    have hent : enterDist (k15LaneArgs r l) st.cursor c.mem = some c.mem := by
                      simp [enterDist, hrf.1]
                    unfold agentProgramLocal at success; dsimp only at success
                    have hpl : prepareLocal (k15LaneArgs r l) st.cursor c.mem = some prep' := hprep'
                    rw [hpl, hent] at success
                    change (stepStmts prep'.evaluated.code (c.mem.view (laneAgent r l))).map
                      (c.mem.setView (laneAgent r l)) = some mem at success
                    rw [runs, Option.map_some, Option.some.injEq] at success
                    rw [← success]
                    exact DistState.view_setView_after_stepStmts (c := ⟨r.val, [0]⟩) rfl c.mem _ runs
                  rw [hk']
                  refine ⟨?_, fun vs hl => ⟨(hcont vs hl).1, prep.evaluated.state, n', hmemView ▸ agree', ?_, ?_⟩⟩
                  · rw [← List.head?_drop, hdrop]; rfl
                  · rw [(hcont vs hl).2, show rest.resume group vs = rest by simp [Cursor.resume, hrl],
                      htail, ← List.drop_drop, hdrop]; rfl
                  · rw [(hcont vs hl).2, show rest.resume group vs = rest by simp [Cursor.resume, hrl]]
                    exact htailA
            · simp only [Function.update_of_ne same]
              have hpc := inv.pcSync r l
              obtain ⟨-, confined⟩ := (k15CursorLaunch_footprints w (laneAgent r₀ l₀) st).confined c.mem mem
                (code ▸ success)
              have hloc := confined (laneAgent r l)
                (by rw [← code, owner]; simpa [Agent.within] using same)
                (by rw [← code, owner]; simpa [Agent.within] using Ne.symm same)
              have hbg := blockAgree_empty_of_sameLocal hloc
              revert hpc
              rcases c.pc (laneAgent r l) with _ | st' | ⟨h', t', k'⟩
              · exact id
              · exact fun ⟨o, s₁, m, ag, hc, ha⟩ => ⟨o, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
              · exact fun ⟨hj, rs⟩ => ⟨hj, fun vs hl =>
                  let ⟨o, s₁, m, ag, hc, ha⟩ := rs vs hl
                  ⟨o, s₁, m, blockAgree_trans ag hbg, hc, ha⟩⟩
          flag0Val := fun r l => by rw [hmemCell]; exact inv.flag0Val r l
          flag1Val := fun r l => by rw [hmemCell]; exact inv.flag1Val r l
          phaseVal := fun r => by rw [count_append_segment]; exact inv.phaseVal r
          wait0Order := inv.wait0Order
          wait1Order := inv.wait1Order
          ld1Order := inv.ld1Order }⟩
  | @fire a h t cont final values atPC _ events =>
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hj₀, resumes⟩ := hpc₀
      have hfLt : inv.fired r₀ l₀ < 8 := by
        have hsome : (inv.fired r₀ l₀) < (k15RoundGroups 0 1 r₀ l₀).length :=
          (List.getElem?_eq_some_iff.mp hj₀).1
        simpa [k15RoundGroups] using hsome
      have htNil : t = [] ∧ h = k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩ := by
        have hget := (List.getElem?_eq_some_iff.mp hj₀).2
        have hem : (k15RoundGroups 0 1 r₀ l₀)[inv.fired r₀ l₀] = (h, t) := hget
        have ht0 : (k15RoundGroups 0 1 r₀ l₀)[inv.fired r₀ l₀].2 = [] := by
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 8 := by omega
          simp only [hj]
          interval_cases j <;> rfl
        exact ⟨by rw [← ht0, hem], (congrArg Prod.fst hem).symm⟩
      obtain ⟨rfl, rfl⟩ := htNil
      obtain ⟨v, rfl, hhist, hfire⟩ := fireGroup_singleton_inv events
      obtain ⟨_, hpend, hagree, hlen⟩ := fireGroup_frame events (by
        intro x hx
        simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
        subst hx
        intro tr
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have hjl : j < 8 := by omega
        simp only [hj]
        interval_cases j <;> simp [k15RoundEm, k15RoundGroups])
      let fired' : Fin 2 → Fin 2 → Nat := fun r l =>
        if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l
      let pos' : ∀ r l, Fin (fired' r l) → Nat := fun r l k =>
        if hk : k.val < inv.fired r l then inv.pos r l ⟨k.val, hk⟩ else c.history.length
      have hfired'Self : fired' r₀ l₀ = inv.fired r₀ l₀ + 1 := by simp [fired']
      have hfired'Ne : ∀ r l, ¬(r = r₀ ∧ l = l₀) → fired' r l = inv.fired r l := fun r l hne => by
        simp [fired', hne]
      have hpos'Old : ∀ r l (k : Fin (inv.fired r l)) (hk : k.val < fired' r l),
          pos' r l ⟨k.val, hk⟩ = inv.pos r l k := fun r l k hk => by simp [pos', k.isLt]
      have hpos'New : pos' r₀ l₀ ⟨inv.fired r₀ l₀, by simp [fired']⟩ = c.history.length := by
        simp [pos']
      have hmemCellEq : ∀ p : Addr,
          (∀ m, (k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event ≠ .access .store p m) →
          final.mem.cell p = c.mem.cell p := by
        intro p hne
        refine fire_cell_eq_of_nonwriting hfire hne ?_ ?_
        · intro m heq
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 8 := by omega
          simp only [hj] at heq
          interval_cases j <;> simp [k15RoundEm, k15RoundGroups] at heq
        · intro b heq hbw
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 8 := by omega
          simp only [hj] at heq
          interval_cases j <;> simp [k15RoundEm, k15RoundGroups] at heq
          all_goals (subst heq; simp [phaseCounter] at hbw)
      have hflag0' : ∀ r l : Fin 2,
          (final.mem.cell (flagAddr l r.val)).readAs .nat = some (if fired' r l = 0 then 0 else 1) := by
        intro r l
        by_cases hrl : r = r₀ ∧ l = l₀
        · rcases hrl with ⟨rfl, rfl⟩
          have hfEq : fired' r l = inv.fired r l + 1 := by simp [fired']
          rw [hfEq]
          by_cases hf0 : inv.fired r l = 0
          · have hfire' : Fire (k15CursorLaunch w) c.toMachine
                ⟨laneAgent r l, .access .store (flagAddr l r.val) (.atomic .sys .release), .store (.of .nat 1)⟩
                final.mem final.pending v := by
              simpa [k15RoundEm, k15RoundGroups, hf0] using hfire
            simp only [hf0, Nat.zero_add, one_ne_zero, ↓reduceIte]
            rw [fire_store_cell_same hfire']; rfl
          · have hno : ∀ val, (k15RoundEm 0 1 r l ⟨inv.fired r l, hfLt⟩).event ≠ .access .store (flagAddr l r.val) val := by
              intro val heq
              obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
              have hjl : j < 8 := by omega
              simp only [hj] at hf0 heq
              interval_cases j <;> (try contradiction)
              all_goals simp [k15RoundEm, k15RoundGroups] at heq
              obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; omega
            rw [hmemCellEq _ hno, inv.flag0Val r l]
            have hcond : (if inv.fired r l + 1 = 0 then 0 else 1) = (if inv.fired r l = 0 then 0 else 1) := by
              split_ifs <;> omega
            rw [hcond]
        · have hfEq : fired' r l = inv.fired r l := by simp [fired', hrl]
          rw [hfEq]
          have hno : ∀ val, (k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event ≠ .access .store (flagAddr l r.val) val := by
            intro val heq
            obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
            have hjl : j < 8 := by omega
            simp only [hj] at heq
            interval_cases j <;> simp [k15RoundEm, k15RoundGroups] at heq
            · obtain ⟨hlEq, hrEq⟩ := flagAddr_inj heq.1; exact hrl ⟨Fin.ext hrEq.symm, hlEq.symm⟩
            · obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; have := r₀.isLt; omega
          rw [hmemCellEq _ hno, inv.flag0Val r l]
      have hflag1' : ∀ r l : Fin 2,
          (final.mem.cell (flagAddr l (2 + r.val))).readAs .nat = some (if fired' r l ≤ 4 then 0 else 1) := by
        intro r l
        by_cases hrl : r = r₀ ∧ l = l₀
        · rcases hrl with ⟨rfl, rfl⟩
          have hfEq : fired' r l = inv.fired r l + 1 := by simp [fired']
          rw [hfEq]
          by_cases hf4 : inv.fired r l = 4
          · have hfire' : Fire (k15CursorLaunch w) c.toMachine
                ⟨laneAgent r l, .access .store (flagAddr l (2 + r.val)) (.atomic .sys .release), .store (.of .nat 1)⟩
                final.mem final.pending v := by
              simpa [k15RoundEm, k15RoundGroups, hf4] using hfire
            simp only [hf4]
            rw [fire_store_cell_same hfire']; rfl
          · have hno : ∀ val, (k15RoundEm 0 1 r l ⟨inv.fired r l, hfLt⟩).event ≠ .access .store (flagAddr l (2 + r.val)) val := by
              intro val heq
              obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
              have hjl : j < 8 := by omega
              simp only [hj] at hf4 heq
              interval_cases j <;> (try contradiction)
              all_goals simp [k15RoundEm, k15RoundGroups] at heq
              obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; omega
            rw [hmemCellEq _ hno, inv.flag1Val r l]
            have hcond : (if inv.fired r l + 1 ≤ 4 then 0 else 1) = (if inv.fired r l ≤ 4 then 0 else 1) := by
              split_ifs <;> omega
            rw [hcond]
        · have hfEq : fired' r l = inv.fired r l := by simp [fired', hrl]
          rw [hfEq]
          have hno : ∀ val, (k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event ≠ .access .store (flagAddr l (2 + r.val)) val := by
            intro val heq
            obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
            have hjl : j < 8 := by omega
            simp only [hj] at heq
            interval_cases j <;> simp [k15RoundEm, k15RoundGroups] at heq
            · obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; have := r₀.isLt; omega
            · obtain ⟨hlEq, hrEq⟩ := flagAddr_inj heq.1; exact hrl ⟨Fin.ext (by omega), hlEq.symm⟩
          rw [hmemCellEq _ hno, inv.flag1Val r l]
      have hphase' : ∀ r : Fin 2,
          final.count? (k15CursorLaunch w).initialCount (phaseCounter r 0) =
            some ((if fired' r 0 ≤ 2 then 0 else if fired' r 0 ≤ 6 then 1 else 2) +
                  (if fired' r 1 ≤ 2 then 0 else if fired' r 1 ≤ 6 then 1 else 2)) := by
        intro r
        have hcnt := count_append_event (l := k15CursorLaunch w) (s := c.toMachine)
          (a := laneAgent r₀ l₀) (e := k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)
          (r := r) (epoch := 0) (by simp [k15CursorLaunch, Launch.initialCount, phaseCounter])
        have hcntEq : final.count? (k15CursorLaunch w).initialCount (phaseCounter r 0) =
            ({ c.toMachine with history := c.history ++ [.issued (laneAgent r₀ l₀)
              (k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)] } : Machine).count?
              (k15CursorLaunch w).initialCount (phaseCounter r 0) := by
          simp [Machine.count?, Machine.trace, hhist, phaseCounter]
        rw [hcntEq, hcnt, inv.phaseVal r, Option.map_some, Option.some.injEq]
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have hjl : j < 8 := by omega
        by_cases hr : r = r₀
        · subst hr
          fin_cases l₀
          · have hinv0 : inv.fired r 0 = j := by simpa using hj
            have hf0 : fired' r 0 = j + 1 := by simp [fired', hinv0]
            have hf1 : fired' r 1 = inv.fired r 1 := by simp [fired']
            rw [hf0, hf1]
            simp only [hj]
            rw [hinv0]
            interval_cases j <;>
              (simp [k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, SignalOp.apply]; try omega)
          · have hinv1 : inv.fired r 1 = j := by simpa using hj
            have hf0 : fired' r 0 = inv.fired r 0 := by simp [fired']
            have hf1 : fired' r 1 = j + 1 := by simp [fired', hinv1]
            rw [hf0, hf1]
            simp only [hj]
            rw [hinv1]
            interval_cases j <;>
              (simp [k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, SignalOp.apply]; try omega)
        · have hneC : Counter.phase ⟨r₀.val, [0]⟩ 0 ≠ Counter.phase ⟨r.val, [0]⟩ 0 := by
            intro heq; injection heq with hcta; injection hcta with hrv; exact hr (Fin.ext hrv.symm)
          have hf0 : fired' r 0 = inv.fired r 0 := by simp [fired', hr]
          have hf1 : fired' r 1 = inv.fired r 1 := by simp [fired', hr]
          rw [hf0, hf1]
          simp only [hj]
          interval_cases j <;>
            simp [k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, hneC]
      refine ⟨
        { pendingEmpty := hpend.trans inv.pendingEmpty
          liveOnly := by
            intro x hx
            by_cases hxa : x = laneAgent r₀ l₀
            · exact ⟨r₀, l₀, hxa⟩
            · exact inv.liveOnly x (by simpa [Function.update_of_ne hxa] using hx)
          fired := fired'
          firedLe := by
            intro r l
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩; simp [fired']; omega
            · simp [fired', hrl, inv.firedLe r l]
          pos := pos'
          posLt := by
            intro r l k
            change pos' r l k < final.history.length
            rw [hhist, List.length_append, List.length_singleton]
            by_cases hk : k.val < inv.fired r l
            · simp only [pos', hk, ↓reduceDIte]; exact Nat.lt_succ_of_lt (inv.posLt r l ⟨k.val, hk⟩)
            · simp only [pos', hk, ↓reduceDIte]; omega
          posMono := by
            intro r l k₁ k₂ hlt
            by_cases hk₂ : k₂.val < inv.fired r l
            · have hk₁ : k₁.val < inv.fired r l := lt_trans hlt hk₂
              simp only [pos', hk₁, hk₂, ↓reduceDIte]
              exact inv.posMono r l ⟨k₁.val, hk₁⟩ ⟨k₂.val, hk₂⟩ hlt
            · have hk₁ : k₁.val < inv.fired r l := by
                by_cases hrl : r = r₀ ∧ l = l₀
                · rcases hrl with ⟨rfl, rfl⟩; have := k₂.isLt; simp [fired'] at this; omega
                · have := k₂.isLt; simp [fired', hrl] at this; omega
              simp only [pos', hk₁, hk₂, ↓reduceDIte]
              exact inv.posLt r l ⟨k₁.val, hk₁⟩
          posIssued := by
            intro r l k
            change final.history[pos' r l k]? = _
            rw [congrArg (fun hs : History => hs[pos' r l k]?) hhist]
            by_cases hk : k.val < inv.fired r l
            · simp only [pos', hk, ↓reduceDIte]
              rw [List.getElem?_append_left (inv.posLt r l ⟨k.val, hk⟩)]
              exact inv.posIssued r l ⟨k.val, hk⟩
            · have hrl : r = r₀ ∧ l = l₀ := by
                by_contra hne; have := k.isLt; simp [fired', hne] at this; omega
              rcases hrl with ⟨hr, hl⟩; subst r; subst l
              have hkeq : k.val = inv.fired r₀ l₀ := by
                have := k.isLt; simp [fired'] at this; omega
              simp only [pos', hk, ↓reduceDIte]
              rw [List.getElem?_append_right (le_refl _)]
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq]
              congr 2; exact Fin.ext hkeq.symm
          histClassify := by
            intro idx hlt x hx
            change idx < final.history.length at hlt
            change final.history[idx]? = some x at hx
            rw [hhist, List.length_append, List.length_singleton] at hlt
            rw [hhist] at hx
            by_cases hlt' : idx < c.history.length
            · rw [List.getElem?_append_left hlt'] at hx
              rcases inv.histClassify idx hlt' x hx with hseg | ⟨r, l, k, hidx, hxEq⟩
              · exact Or.inl hseg
              · have hkLt : k.val < fired' r l := by
                  simp only [fired']; split_ifs <;> have := k.isLt <;> omega
                exact Or.inr ⟨r, l, ⟨k.val, hkLt⟩, by rw [hpos'Old r l k hkLt]; exact hidx, hxEq⟩
            · have heq : idx = c.history.length := by omega
              subst heq
              rw [List.getElem?_append_right (le_refl _)] at hx
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
              subst hx
              exact Or.inr ⟨r₀, l₀, ⟨inv.fired r₀ l₀, by simp [fired']⟩, hpos'New.symm, rfl⟩
          pcSync := by
            intro r l
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              simp only [Function.update_self, hfired'Self]
              obtain ⟨own, s₁, m, ag, hcut, hass⟩ := resumes [v] (by simp)
              exact ⟨own, s₁, m, blockAgree_trans ag (hagree _), hcut, hass⟩
            · simp only [Function.update_of_ne same]
              have hne : ¬ (r = r₀ ∧ l = l₀) := fun ⟨hr, hl⟩ => same (by subst hr; subst hl; rfl)
              rw [hfired'Ne r l hne]
              have hpc := inv.pcSync r l
              revert hpc
              rcases c.pc (laneAgent r l) with _ | st' | ⟨h', t', k'⟩
              · exact id
              · exact fun ⟨o, s₁, m, ag, hc, ha⟩ => ⟨o, s₁, m, blockAgree_trans ag (hagree _), hc, ha⟩
              · exact fun ⟨hj, rs⟩ => ⟨hj, fun vs hl =>
                  let ⟨o, s₁, m, ag, hc, ha⟩ := rs vs hl
                  ⟨o, s₁, m, blockAgree_trans ag (hagree _), hc, ha⟩⟩
          flag0Val := hflag0'
          flag1Val := hflag1'
          phaseVal := hphase'
          wait0Order := by
            intro r l h4 t
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas4 : 4 ≤ inv.fired r l
              · obtain ⟨ht, hlt⟩ := inv.wait0Order r l hwas4 t
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨2, by omega⟩, hpos'Old r l ⟨3, by omega⟩]
                exact hlt
              · have hf3 : inv.fired r l = 3 := by simp [fired'] at h4; omega
                -- At `inv.fired r l = 3`, `hfire` is `.wait (phaseCounter r 0) .ge 2`!
                have hfire' : Fire (k15CursorLaunch w) c.toMachine
                    ⟨laneAgent r l, .wait (phaseCounter r 0) .ge 2 (.atomic .cta .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15RoundEm, k15RoundGroups, hf3] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hph := inv.phaseVal r
                rw [hread, Option.some.injEq] at hph
                have hen : 2 ≤ old := by simpa [Cmp.holds] using henabled
                have h3t : 3 ≤ inv.fired r t := by
                  by_contra hlt3
                  have hle2 : inv.fired r t ≤ 2 := by omega
                  fin_cases l <;> fin_cases t <;>
                    (dsimp only [Fin.zero_eta, Fin.mk_one] at *; split_ifs at hph <;> omega)
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨2, by omega⟩]
                have hnew3 : pos' r l ⟨3, by omega⟩ = c.history.length := by
                  simpa [hf3] using hpos'New
                rw [hnew3]
                exact inv.posLt r t ⟨2, by omega⟩
            · have hwas4 : 4 ≤ inv.fired r l := by simpa [fired', hrl] using h4
              obtain ⟨ht, hlt⟩ := inv.wait0Order r l hwas4 t
              refine ⟨by by_cases hrt : r = r₀ ∧ t = l₀
                         · rcases hrt with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hrt]; omega, ?_⟩
              rw [hpos'Old r t ⟨2, by omega⟩, hpos'Old r l ⟨3, by omega⟩]
              exact hlt
          wait1Order := by
            intro r l h8 t
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              have hf7 : inv.fired r l = 7 := by simp [fired'] at h8; omega
              have hfire' : Fire (k15CursorLaunch w) c.toMachine
                  ⟨laneAgent r l, .wait (phaseCounter r 0) .ge 4 (.atomic .cta .acquire), .noValue⟩
                  final.mem final.pending v := by
                simpa [k15RoundEm, k15RoundGroups, hf7] using hfire
              obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
              have hph := inv.phaseVal r
              rw [hread, Option.some.injEq] at hph
              have hen : 4 ≤ old := by simpa [Cmp.holds] using henabled
              have h7t : 7 ≤ inv.fired r t := by
                by_contra hlt7
                have hle6 : inv.fired r t ≤ 6 := by omega
                fin_cases l <;> fin_cases t <;>
                  (dsimp only [Fin.zero_eta, Fin.mk_one] at *; split_ifs at hph <;> omega)
              refine ⟨by by_cases htl : t = l
                         · subst htl; simp [fired']; omega
                         · simp [fired', htl]; omega, ?_⟩
              rw [hpos'Old r t ⟨6, by omega⟩]
              have hnew7 : pos' r l ⟨7, by omega⟩ = c.history.length := by
                simpa [hf7] using hpos'New
              rw [hnew7]
              exact inv.posLt r t ⟨6, by omega⟩
            · have hwas8 : 8 ≤ inv.fired r l := by simpa [fired', hrl] using h8
              obtain ⟨ht, hlt⟩ := inv.wait1Order r l hwas8 t
              refine ⟨by by_cases hrt : r = r₀ ∧ t = l₀
                         · rcases hrt with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hrt]; omega, ?_⟩
              rw [hpos'Old r t ⟨6, by omega⟩, hpos'Old r l ⟨7, by omega⟩]
              exact hlt
          ld1Order := by
            intro r l h6
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas6 : 6 ≤ inv.fired r l
              · obtain ⟨hst, hlt⟩ := inv.ld1Order r l hwas6
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨4, by omega⟩, hpos'Old r l ⟨5, by omega⟩]
                exact hlt
              · have hf5 : inv.fired r l = 5 := by simp [fired'] at h6; omega
                have hfire' : Fire (k15CursorLaunch w) c.toMachine
                    ⟨laneAgent r l, .wait (.word (flagAddr r (2 + l.val))) .eq 1 (.atomic .sys .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15RoundEm, k15RoundGroups, hf5] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hfl := inv.flag1Val l r
                have hread' : (c.mem.cell (flagAddr r (2 + l.val))).readAs .nat = some old := by
                  simpa [Machine.count?] using hread
                rw [hread', Option.some.injEq] at hfl
                have hen : old = 1 := by simpa [Cmp.holds] using henabled
                have h5lr : 5 ≤ inv.fired l r := by
                  by_contra hlt5
                  have hle4 : inv.fired l r ≤ 4 := by omega
                  simp [hle4, hen] at hfl
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨4, by omega⟩]
                have hnew5 : pos' r l ⟨5, by omega⟩ = c.history.length := by
                  simpa [hf5] using hpos'New
                rw [hnew5]
                exact inv.posLt l r ⟨4, by omega⟩
            · have hwas6 : 6 ≤ inv.fired r l := by simpa [fired', hrl] using h6
              obtain ⟨hst, hlt⟩ := inv.ld1Order r l hwas6
              refine ⟨by by_cases hsym : l = r₀ ∧ r = l₀
                         · rcases hsym with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hsym]; omega, ?_⟩
              rw [hpos'Old l r ⟨4, by omega⟩, hpos'Old r l ⟨5, by omega⟩]
              exact hlt }⟩
  | @deliver pre post o =>
      rename_i outstanding _ _ _ _ _ _
      rw [inv.pendingEmpty] at outstanding
      simp at outstanding

private theorem k15Run1Inv_run {w : CellWrites} {init : DistState} {sched : Schedule}
    {final : Config K15State}
    (hzero : FlagsInitZero init)
    (hrun : Run (k15CursorLaunch w) ((k15CursorLaunch w).initial init) sched final) :
    Nonempty (K15Run1Inv w final) := by
  have go : ∀ {c d : Config K15State} {cs},
      Run (k15CursorLaunch w) c cs d → Nonempty (K15Run1Inv w c) → Nonempty (K15Run1Inv w d) := by
    intro c d cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (k15Run1Inv_step inv st)
  exact go hrun (k15Run1Inv_initial w init hzero)

/-- Signed (K-T06 follow-up, #1208/#1259). **Single-round K15/K16 barrier HB theorem on `#1066`'s `k15CursorLaunch`.**
Under the documented `2n = 4`-word zero-initialized flag precondition
(`FlagsInitZero init`), on EVERY complete run of `k15CursorLaunch w`:
1. All 4 flag words on both ranks finish at `1`.
2. Every thread `(r, l)` has emitted all 8 K15/K16 groups at strictly increasing
   history positions `pos r l 0 < … < pos r l 7`.
3. For EVERY `r₁ t₁ r₂ t₂ : Fin 2` and EVERY address `p : Addr`:
   any occurrence of `(r₁, t₁)` at or before its bank-0 CTA arrival (`pos r₁ t₁ 2`,
   e.g. its entry or any pre-barrier write) happens-before (`HB`) any occurrence
   of `(r₂, t₂)` at or after its bank-1 CTA wait (`pos r₂ t₂ 7`, e.g. its return
   or any post-barrier read). -/
theorem k15CursorLaunch_barrier_hb (w : CellWrites) (init : DistState)
    (hzero : FlagsInitZero init)
    (sched : Schedule) (final : Config K15State)
    (hrun : Run (k15CursorLaunch w) ((k15CursorLaunch w).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin 2, ∀ k : Fin 4, (final.mem.cell (flagAddr r k.val)).readAs .nat = some 1) ∧
    ∃ pos : Fin 2 → Fin 2 → Fin 8 → Nat,
      (∀ r l k, pos r l k < final.history.length ∧
        final.history[pos r l k]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val → pos r l k₁ < pos r l k₂) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin 2, ∀ p : Addr, ∀ iBefore iAfter : Nat,
        iBefore ≤ pos r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgent r₁ t₁) →
        pos r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgent r₂ t₂) →
        HB (k15CursorLaunch w) final.history p iBefore iAfter) := by
  obtain ⟨inv⟩ := k15Run1Inv_run hzero hrun
  have hall8 : ∀ r l : Fin 2, inv.fired r l = 8 := by
    intro r l
    have hpc := inv.pcSync r l
    rw [hcomp.1 (laneAgent r l)] at hpc
    exact hpc
  constructor
  · intro r k
    fin_cases k
    · simpa [hall8 0 r] using inv.flag0Val 0 r
    · simpa [hall8 1 r] using inv.flag0Val 1 r
    · simpa [hall8 0 r] using inv.flag1Val 0 r
    · simpa [hall8 1 r] using inv.flag1Val 1 r
  · let pos : Fin 2 → Fin 2 → Fin 8 → Nat :=
      fun r l k => inv.pos r l ⟨k.val, by rw [hall8 r l]; exact k.isLt⟩
    refine ⟨pos, fun r l k => ⟨inv.posLt r l _, inv.posIssued r l _⟩,
      fun r l k₁ k₂ hlt => inv.posMono r l _ _ hlt, ?_⟩
    intro r₁ t₁ r₂ t₂ p iBefore iAfter hiLe hiProg hjGe hjProg
    refine k15_five_hop_hb (epoch := 0) (target := 1)
      (fun r => k15CursorLaunch_roster w r)
      (fun r => by simp [k15CursorLaunch, Launch.initialCount, phaseCounter])
      pos (fun r l k => inv.posLt r l _) (fun r l k₁ k₂ hlt => inv.posMono r l _ _ hlt)
      (fun r l k => inv.posIssued r l _)
      ?honlyBump ?hwait0 ?hwait1 ?hld1 ?hnoWrite1
      r₁ t₁ r₂ t₂ hiLe hiProg hjGe hjProg
    case honlyBump =>
      intro r idx hlt x hx ae hae b hb hc
      rcases inv.histClassify idx hlt x hx with ⟨_, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
      · simp [Occurrence.event?] at hae
      · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
        subst hae
        have hkVal : k'.val < 8 := by rw [← hall8 r' l']; exact k'.isLt
        have hkfEq : ∀ kf : Fin 8, k'.val = kf.val →
            b ∈ (k15RoundEm 0 1 r' l' kf).event.bump? →
            ∃ l : Fin 2, (idx = pos r l ⟨2, by omega⟩ ∨ idx = pos r l ⟨6, by omega⟩) ∧
              ((k15RoundEm 0 1 r' l' kf).actor, (k15RoundEm 0 1 r' l' kf).event) =
                (laneAgent r l, .bump ⟨phaseCounter r 0, .add, 1, .atomic .cta .release⟩) := by
          intro kf hkv hb'
          fin_cases kf
          all_goals first
            | (simp [k15RoundEm, k15RoundGroups, Event.bump?] at hb'; done)
            | (simp [k15RoundEm, k15RoundGroups, Event.bump?] at hb'
               subst hb'
               have hrr : r' = r := by
                 unfold phaseCounter at hc; injection hc with hcta; injection hcta with hrv; exact Fin.ext hrv
               subst hrr
               refine ⟨l', ?_, by simp [k15RoundEm, k15RoundGroups]⟩
               first
               | (left; have heqk : k' = ⟨2, by rw [hall8 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx)
               | (right; have heqk : k' = ⟨6, by rw [hall8 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx))
        exact hkfEq ⟨k'.val, hkVal⟩ rfl hb
    case hwait0 =>
      intro r l t
      obtain ⟨_, hlt⟩ := inv.wait0Order r l (by rw [hall8 r l]; omega) t
      exact hlt
    case hwait1 =>
      intro r l t
      obtain ⟨_, hlt⟩ := inv.wait1Order r l (by rw [hall8 r l]) t
      exact hlt
    case hld1 =>
      intro r l
      obtain ⟨_, hlt⟩ := inv.ld1Order r l (by rw [hall8 r l]; omega)
      exact hlt
    case hnoWrite1 =>
      intro ra rb m x hlo hhi hm
      have hmLt : m < final.history.length := (List.getElem?_eq_some_iff.mp hm).1
      rcases inv.histClassify m hmLt x hm with ⟨_, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
      · exact segment_extendsRelease (by simp)
      · apply k15Em_extendsRelease
        · intro _ heq; obtain ⟨_, hi⟩ := flagAddr_inj heq; have := r'.isLt; omega
        · intro hk4 heq
          obtain ⟨hlEq, hiEq⟩ := flagAddr_inj heq
          have hrEq : ra = r' := Fin.ext (by omega)
          subst hrEq; subst hlEq
          have hkf : k' = ⟨4, by rw [hall8 ra rb]; omega⟩ := Fin.ext hk4
          rw [hkf] at hidx
          exact absurd hidx (Nat.ne_of_gt hlo)

/-! ## Part 2: Two-round sequential K15 barrier HB (bank alternation through K16) -/

/-- Caller payload segments flanking the two sequential K15 barrier calls:
`preSeg` runs before round 1 (`target = 1`), `midSeg` runs between round 1 and
round 2 (`target = 2`), and `postSeg` runs after round 2 returns.
They may read/write any non-flag payload memory cell, and must satisfy
`FootprintSound`, `agent = laneAgent r l`, and leave `"flag"` untouched. -/
structure K15CallerSegments where
  preSeg : Fin 2 → Fin 2 → Segment
  midSeg : Fin 2 → Fin 2 → Segment
  postSeg : Fin 2 → Fin 2 → Segment
  preAgent : ∀ r l, (preSeg r l).agent = laneAgent r l
  midAgent : ∀ r l, (midSeg r l).agent = laneAgent r l
  postAgent : ∀ r l, (postSeg r l).agent = laneAgent r l
  preSound : ∀ r l, (preSeg r l).FootprintSound
  midSound : ∀ r l, (midSeg r l).FootprintSound
  postSound : ∀ r l, (postSeg r l).FootprintSound
  preNoFlag : ∀ r l σ r' k, flagAddr r' k ∉ (preSeg r l).writes σ
  midNoFlag : ∀ r l σ r' k, flagAddr r' k ∉ (midSeg r l).writes σ
  postNoFlag : ∀ r l σ r' k, flagAddr r' k ∉ (postSeg r l).writes σ

/-- Program state of a lane in the two-round sequential K15 cursor launch:
`pre` → `round1` (`k15Body ... target=1`, epoch 0, 7 remaining cuts after entry) →
`mid` → `round2` (`k15Body ... target=2`, epoch 1, 7 remaining cuts after entry) →
`post`. -/
inductive K15TwoRoundState where
  | pre (r l : Fin 2)
  | round1 (r l : Fin 2) (rem : Nat) (cursor : Cursor)
      (hrf : cursor.ReadFree) (hvw : cursor.ValidWork (laneAgent r l))
  | mid (r l : Fin 2)
  | round2 (r l : Fin 2) (rem : Nat) (cursor : Cursor)
      (hrf : cursor.ReadFree) (hvw : cursor.ValidWork (laneAgent r l))
  | post (r l : Fin 2)

private theorem k15Body2_readFree (r : Fin 2) :
    Nodes.ReadFree (k15Body "flag" r.val r.val 2 2).nodes := by
  fin_cases r <;> exact nodesReadFree_of_bool (by rfl)

private theorem k15Body2_atomicCasModes (r : Fin 2) :
    Nodes.atomicCasModes (k15Body "flag" r.val r.val 2 2).nodes = Bool.true := by
  fin_cases r <;> rfl

private def emptySeg (a : Agent) : Segment :=
  { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }

/-- Compose a caller segment `s1` with the pure register-only entry segment `s2`
of `k15Body.start`: `s1` runs first on memory, then `s2` installs `k15Body`'s
initial registers into the lane's view without reading or writing memory. -/
private noncomputable def seqCallerAndEntry (s1 s2 : Segment) : Segment where
  agent := s1.agent
  run σ := (s1.run σ).bind s2.run
  reads := s1.reads
  writes := s1.writes

private noncomputable def k15TwoRoundProgram (segs : K15CallerSegments) (a : Agent) :
    AgentProgram K15TwoRoundState :=
  match a with
  | .thread ⟨rv, [0]⟩ 0 lv =>
      if h : rv < 2 ∧ lv < 2 then
        let r : Fin 2 := ⟨rv, h.1⟩
        let l : Fin 2 := ⟨lv, h.2⟩
        let args := k15LaneArgs r l
        { segment := fun
            | .pre _ _ => seqCallerAndEntry (segs.preSeg r l)
                ((agentProgramLocal args).segment (k15Body "flag" r.val r.val 2 1).start)
            | .round1 _ _ _ c _ _ => (agentProgramLocal args).segment c
            | .mid _ _ => seqCallerAndEntry (segs.midSeg r l)
                ((agentProgramLocal args).segment (k15Body "flag" r.val r.val 2 2).start)
            | .round2 _ _ _ c _ _ => (agentProgramLocal args).segment c
            | .post _ _ => segs.postSeg r l
          next := fun st σ => match st with
            | .pre _ _ =>
                match hn : (agentProgramLocal args).next (k15Body "flag" r.val r.val 2 1).start σ with
                | .finish => .finish
                | .emitGroup hd tl k =>
                    .emitGroup hd tl fun vs =>
                      .round1 r l 7 (k vs)
                        (agentProgramLocal_next_readFree
                          (Body.start_readFree (k15Body_readFree r)) hn vs)
                        ((agentProgramLocal_next_validGroup
                          (Body.start_validWork _ (k15Body_atomicCasModes r)) hn).2.2 vs)
            | .round1 r' l' rem c hrf hvw =>
                if hrl : r' = r ∧ l' = l then
                  match hn : (agentProgramLocal args).next c σ with
                  | .finish => .finish
                  | .emitGroup hd tl k =>
                      .emitGroup hd tl fun vs =>
                        if rem ≤ 1 then .mid r l
                        else .round1 r l (rem - 1) (k vs)
                          (agentProgramLocal_next_readFree hrf hn vs)
                          ((agentProgramLocal_next_validGroup (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn).2.2 vs)
                else .finish
            | .mid _ _ =>
                match hn : (agentProgramLocal args).next (k15Body "flag" r.val r.val 2 2).start σ with
                | .finish => .finish
                | .emitGroup hd tl k =>
                    .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
                      .round2 r l 7 (k vs)
                        (agentProgramLocal_next_readFree
                          (Body.start_readFree (k15Body2_readFree r)) hn vs)
                        ((agentProgramLocal_next_validGroup
                          (Body.start_validWork _ (k15Body2_atomicCasModes r)) hn).2.2 vs)
            | .round2 r' l' rem c hrf hvw =>
                if hrl : r' = r ∧ l' = l then
                  match hn : (agentProgramLocal args).next c σ with
                  | .finish => .finish
                  | .emitGroup hd tl k =>
                      .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
                        if rem ≤ 1 then .post r l
                        else .round2 r l (rem - 1) (k vs)
                          (agentProgramLocal_next_readFree hrf hn vs)
                          ((agentProgramLocal_next_validGroup (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn).2.2 vs)
                else .finish
            | .post _ _ => .finish }
      else
        { segment := fun _ => emptySeg a, next := fun _ _ => .finish }
  | _ => { segment := fun _ => emptySeg a, next := fun _ _ => .finish }

/-- Two-round sequential K15 cursor launch (`#1208`, `#1259`):
keeps `#1066`'s exact scope (2 ranks, 1 CTA/rank, 2 active lanes/CTA, single node),
running `preSeg` → K15 round 1 (`target = 1`, epoch 0) → `midSeg` →
K15 round 2 (`target = 2`, epoch 1) → `postSeg`, with both ranks' CTA phase rosters
derived from `k15Programs` (matching `k15CursorLaunch`) and unconditional
`SoundLaunch` proved by `k15TwoRoundLaunch_sound`. -/
noncomputable def k15TwoRoundLaunch (w : CellWrites) (segs : K15CallerSegments) :
    Launch K15TwoRoundState where
  program := k15TwoRoundProgram segs
  start a := match a with
    | .thread ⟨rv, [0]⟩ 0 lv =>
        if h : rv < 2 ∧ lv < 2 then some (.pre ⟨rv, h.1⟩ ⟨lv, h.2⟩) else none
    | _ => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨0, [0]⟩ 0 | .phase ⟨0, [0]⟩ 1 => (k15Programs 0).map (List.map Prod.fst)
    | .phase ⟨1, [0]⟩ 0 | .phase ⟨1, [0]⟩ 1 => (k15Programs 1).map (List.map Prod.fst)
    | _ => none
  cells := w

theorem k15TwoRoundLaunch_roster (w : CellWrites) (segs : K15CallerSegments)
    (r : Fin 2) (epoch : Fin 2) :
    (k15TwoRoundLaunch w segs).roster (phaseCounter r epoch.val) =
      some [laneAgent r 0, laneAgent r 1] := by
  fin_cases r <;> fin_cases epoch
  · exact k15CursorLaunch_roster w 0
  · exact k15CursorLaunch_roster w 0
  · exact k15CursorLaunch_roster w 1
  · exact k15CursorLaunch_roster w 1

/-- The 16 sequential emissions of lane `(r, l)` across round 1 (indices `0..7`,
epoch `0`, `target = 1`) and round 2 (indices `8..15`, epoch `1`, `target = 2`). -/
def k15TwoEm (r l : Fin 2) (k : Fin 16) : Emission :=
  if h : k.val < 8 then k15RoundEm 0 1 r l ⟨k.val, h⟩
  else k15RoundEm 1 2 r l ⟨k.val - 8, by omega⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
private theorem k15Cuts_any_state_target1 (r l : Fin 2) (s₀ : BlockState) :
    cuts (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 1).start s₀ 8 =
      some (k15RoundGroups 0 1 r l) ∧
    cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 1).start s₀ 8 =
      some Bool.true := by
  fin_cases r <;> fin_cases l <;> exact ⟨by rfl', by rfl'⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
private theorem k15Cuts_any_state_target2 (r l : Fin 2) (s₀ : BlockState) :
    cuts (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 2).start s₀ 8 =
      some (k15RoundGroups 0 2 r l) ∧
    cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 2).start s₀ 8 =
      some Bool.true := by
  fin_cases r <;> fin_cases l <;> exact ⟨by rfl', by rfl'⟩

private theorem k15TwoRoundLaunch_prog (w : CellWrites) (segs : K15CallerSegments) (r l : Fin 2) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).segment =
      (fun
        | .pre _ _ => seqCallerAndEntry (segs.preSeg r l)
            ((agentProgramLocal (k15LaneArgs r l)).segment (k15Body "flag" r.val r.val 2 1).start)
        | .round1 _ _ _ c _ _ => (agentProgramLocal (k15LaneArgs r l)).segment c
        | .mid _ _ => seqCallerAndEntry (segs.midSeg r l)
            ((agentProgramLocal (k15LaneArgs r l)).segment (k15Body "flag" r.val r.val 2 2).start)
        | .round2 _ _ _ c _ _ => (agentProgramLocal (k15LaneArgs r l)).segment c
        | .post _ _ => segs.postSeg r l) := by
  fin_cases r <;> fin_cases l <;> rfl

private theorem k15TwoRoundLaunch_next_pre (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (σ : DistState) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.pre r l) σ =
      match hn : (agentProgramLocal (k15LaneArgs r l)).next (k15Body "flag" r.val r.val 2 1).start σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup hd tl fun vs =>
            .round1 r l 7 (k vs)
              (agentProgramLocal_next_readFree (Body.start_readFree (k15Body_readFree r)) hn vs)
              ((agentProgramLocal_next_validGroup
                (Body.start_validWork _ (k15Body_atomicCasModes r)) hn).2.2 vs) := by
  fin_cases r <;> fin_cases l <;> rfl

private theorem k15TwoRoundLaunch_next_round1 (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (rem : Nat) (c : Cursor) (hrf : c.ReadFree)
    (hvw : c.ValidWork (laneAgent r l)) (σ : DistState) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.round1 r l rem c hrf hvw) σ =
      match hn : (agentProgramLocal (k15LaneArgs r l)).next c σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup hd tl fun vs =>
            if rem ≤ 1 then .mid r l
            else .round1 r l (rem - 1) (k vs)
              (agentProgramLocal_next_readFree hrf hn vs)
              ((agentProgramLocal_next_validGroup hvw hn).2.2 vs) := by
  fin_cases r <;> fin_cases l <;> rfl

private theorem k15TwoRoundLaunch_next_mid (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (σ : DistState) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.mid r l) σ =
      match hn : (agentProgramLocal (k15LaneArgs r l)).next (k15Body "flag" r.val r.val 2 2).start σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
            .round2 r l 7 (k vs)
              (agentProgramLocal_next_readFree (Body.start_readFree (k15Body2_readFree r)) hn vs)
              ((agentProgramLocal_next_validGroup
                (Body.start_validWork _ (k15Body2_atomicCasModes r)) hn).2.2 vs) := by
  fin_cases r <;> fin_cases l <;> rfl

private theorem k15TwoRoundLaunch_next_round2 (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (rem : Nat) (c : Cursor) (hrf : c.ReadFree)
    (hvw : c.ValidWork (laneAgent r l)) (σ : DistState) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.round2 r l rem c hrf hvw) σ =
      match hn : (agentProgramLocal (k15LaneArgs r l)).next c σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
            if rem ≤ 1 then .post r l
            else .round2 r l (rem - 1) (k vs)
              (agentProgramLocal_next_readFree hrf hn vs)
              ((agentProgramLocal_next_validGroup hvw hn).2.2 vs) := by
  fin_cases r <;> fin_cases l <;> rfl

private theorem k15TwoRoundLaunch_next_post (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (σ : DistState) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.post r l) σ = .finish := by
  fin_cases r <;> fin_cases l <;> rfl

private theorem k15TwoRoundLaunch_next_pre_emit (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (σ : DistState) (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgs r l)).next (k15Body "flag" r.val r.val 2 1).start σ =
      .emitGroup hd tl k) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.pre r l) σ =
      .emitGroup hd tl fun vs => .round1 r l 7 (k vs)
        (agentProgramLocal_next_readFree (Body.start_readFree (k15Body_readFree r)) hnext vs)
        ((agentProgramLocal_next_validGroup
          (Body.start_validWork _ (k15Body_atomicCasModes r)) hnext).2.2 vs) := by
  rw [k15TwoRoundLaunch_next_pre]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

private theorem k15TwoRoundLaunch_next_round1_emit (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (rem : Nat) (c : Cursor) (hrf : c.ReadFree)
    (hvw : c.ValidWork (laneAgent r l)) (σ : DistState)
    (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgs r l)).next c σ = .emitGroup hd tl k) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.round1 r l rem c hrf hvw) σ =
      .emitGroup hd tl fun vs =>
        if rem ≤ 1 then .mid r l
        else .round1 r l (rem - 1) (k vs)
          (agentProgramLocal_next_readFree hrf hnext vs)
          ((agentProgramLocal_next_validGroup hvw hnext).2.2 vs) := by
  rw [k15TwoRoundLaunch_next_round1]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

private theorem k15TwoRoundLaunch_next_mid_emit (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (σ : DistState) (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgs r l)).next (k15Body "flag" r.val r.val 2 2).start σ =
      .emitGroup hd tl k) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.mid r l) σ =
      .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
        .round2 r l 7 (k vs)
          (agentProgramLocal_next_readFree (Body.start_readFree (k15Body2_readFree r)) hnext vs)
          ((agentProgramLocal_next_validGroup
            (Body.start_validWork _ (k15Body2_atomicCasModes r)) hnext).2.2 vs) := by
  rw [k15TwoRoundLaunch_next_mid]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

private theorem k15TwoRoundLaunch_next_round2_emit (w : CellWrites) (segs : K15CallerSegments)
    (r l : Fin 2) (rem : Nat) (c : Cursor) (hrf : c.ReadFree)
    (hvw : c.ValidWork (laneAgent r l)) (σ : DistState)
    (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgs r l)).next c σ = .emitGroup hd tl k) :
    ((k15TwoRoundLaunch w segs).program (laneAgent r l)).next (.round2 r l rem c hrf hvw) σ =
      .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
        if rem ≤ 1 then .post r l
        else .round2 r l (rem - 1) (k vs)
          (agentProgramLocal_next_readFree hrf hnext vs)
          ((agentProgramLocal_next_validGroup hvw hnext).2.2 vs) := by
  rw [k15TwoRoundLaunch_next_round2]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

/-- Helper: stepping `agentProgramLocal` on a `ReadFree` cursor whose `cuts`
produces `g :: rest` gives `.emitGroup g.1 g.2 k` where `k vs` matches `rest`,
and running its segment on `σ` leaves every memory cell unchanged while updating
`σ.view (laneAgent r l)` to agree on `∅` with the post-cut state. -/
private theorem agentProgramLocal_step_of_cuts {r l : Fin 2} {c : Cursor}
    (hrf : c.ReadFree) {s₀ : BlockState} {σ : DistState} {n : Nat}
    {g : Emission × List Emission} {rest : List (Emission × List Emission)}
    (agree : BlockAgree ∅ s₀ (σ.view (laneAgent r l)))
    (hcut : cuts (k15LaneArgs r l) c s₀ n = some (g :: rest))
    (hassign : cutsAssignOnly (k15LaneArgs r l) c s₀ n = some Bool.true) :
    ((agentProgramLocal (k15LaneArgs r l)).segment c).writes σ = ∅ ∧
    (∀ mem, ((agentProgramLocal (k15LaneArgs r l)).segment c).run σ = some mem →
      (∀ p, mem.cell p = σ.cell p) ∧
      (∀ r' l' : Fin 2, laneAgent r' l' ≠ laneAgent r l → DistState.SameLocal (laneAgent r' l') σ mem) ∧
      ∃ k, (agentProgramLocal (k15LaneArgs r l)).next c σ = .emitGroup g.1 g.2 k ∧
        ∀ vs : List (Option MemCell),
          ∃ s₁ m, BlockAgree ∅ s₁ (mem.view (laneAgent r l)) ∧
            cuts (k15LaneArgs r l) (k vs) s₁ m = some rest ∧
            cutsAssignOnly (k15LaneArgs r l) (k vs) s₁ m = some Bool.true) := by
  cases n with
  | zero =>
      unfold cuts at hcut
      obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
      obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
      simp at hcut
  | succ n' =>
      unfold cuts at hcut
      obtain ⟨prep, hprep, hcut⟩ := Option.bind_eq_some_iff.mp hcut
      obtain ⟨⟨grp, cont⟩, hnext, hcut⟩ := Option.bind_eq_some_iff.mp hcut
      obtain ⟨_, hread, hcut⟩ := Option.bind_eq_some_iff.mp hcut
      obtain ⟨tail, htail, hret⟩ := Option.bind_eq_some_iff.mp hcut
      have hret' := Option.some.inj hret
      have hgEq : (grp.head.emission (laneAgent r l), grp.tail.map (·.emission (laneAgent r l))) = g := by
        simpa [k15LaneArgs] using congrArg List.head? hret'
      have hrestEq : tail = rest := by
        simpa using congrArg List.tail hret'
      have hrl : grp.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hread)
      unfold cutsAssignOnly at hassign
      simp only [Bind.bind, hprep, hnext, hread, Option.bind_some, Option.bind_eq_some_iff] at hassign
      obtain ⟨tailA, htailA, hretA⟩ := hassign
      have hass : stmtsAssignOnly prep.evaluated.code = Bool.true :=
        (Bool.and_eq_true _ _).mp (Option.some.inj hretA) |>.1
      have htailATrue : tailA = Bool.true :=
        (Bool.and_eq_true _ _).mp (Option.some.inj hretA) |>.2
      subst htailATrue
      have hbr := k15LaneArgs_byteRangeRespects r l
      obtain ⟨prep', hprep', hnext', hcode, agree', enter⟩ := prepare_agree hbr hrf agree hprep
      have hpl : prepareLocal (k15LaneArgs r l) c σ = some prep' := hprep'
      have hent : enterDist (k15LaneArgs r l) c σ = some σ := by simp [enterDist, hrf.1]
      have hwriteEmpty : ((agentProgramLocal (k15LaneArgs r l)).segment c).writes σ = ∅ := by
        dsimp only [agentProgramLocal]
        rw [hpl, hent]
        have he := stmtsFoot_writes_empty_of_assignOnly hass (σ.view (laneAgent r l))
        ext p; simp [Segment.ofStmts, k15LaneArgs, hcode, he]
      refine ⟨hwriteEmpty, fun mem hrun => ?_⟩
      have runs := Cursor.prepare_code_runs hprep' enter
      have hmemEq : σ.setView (laneAgent r l) prep'.evaluated.state = mem := by
        unfold agentProgramLocal at hrun; dsimp only at hrun
        rw [hpl, hent] at hrun
        change (stepStmts prep'.evaluated.code (σ.view (laneAgent r l))).map
          (σ.setView (laneAgent r l)) = some mem at hrun
        rw [runs, Option.map_some, Option.some.injEq] at hrun
        exact hrun
      have hfp := agentProgramLocal_segment_footprintSound_of_readFree (c := ⟨r.val, [0]⟩) rfl hbr hrf
      have hmemCell : ∀ p, mem.cell p = σ.cell p := by
        intro p
        have hfr := hfp.frame σ mem hrun p
        rw [hwriteEmpty] at hfr
        exact hfr (by simp)
      have hotherLocal : ∀ r' l' : Fin 2, laneAgent r' l' ≠ laneAgent r l →
          DistState.SameLocal (laneAgent r' l') σ mem := by
        intro r' l' hne
        have hconf := (hfp.confined σ mem hrun).2 (laneAgent r' l')
        exact hconf (by simpa [agentProgramLocal, k15LaneArgs, Agent.within] using hne)
          (by simpa [agentProgramLocal, k15LaneArgs, Agent.within] using hne.symm)
      have hmemView : mem.view (laneAgent r l) = prep'.evaluated.state := by
        rw [← hmemEq]
        exact DistState.view_setView_after_stepStmts (c := ⟨r.val, [0]⟩) rfl σ _ runs
      have emit : (agentProgramLocal (k15LaneArgs r l)).next c σ =
          .emitGroup g.1 g.2 (cont.resume grp) := by
        unfold agentProgramLocal; dsimp only
        rw [hpl, Option.bind_some, hnext', hnext]
        simpa [k15LaneArgs] using congrArg (fun p : Emission × List Emission =>
          Next.emitGroup p.1 p.2 (cont.resume grp)) hgEq
      refine ⟨hmemCell, hotherLocal, cont.resume grp, emit, fun vs => ?_⟩
      have hres : cont.resume grp vs = cont := by simp [Cursor.resume, hrl]
      exact ⟨prep.evaluated.state, n', hmemView ▸ agree',
        by rw [hres, ← hrestEq]; exact htail, by rw [hres]; exact htailA⟩

/-- Occurrence `idx` in `final.history` was executed by `step.segment` from prefix
configuration `cPre` to `cPost` along `sched`: the logged segment footprint is
evaluated at the occurrence's actual memory `cPre.mem`, and `cPost.mem` agrees
cell-for-cell with `callerSeg.run cPre.mem`. -/
def SegmentAt {P : Type} (l : Launch P) (init : DistState) (sched : Schedule) (final : Config P)
    (a : Agent) (callerSeg : Segment) (idx : Nat) : Prop :=
  ∃ schedPre ch schedSuf cPre cPost,
    sched = schedPre ++ ch :: schedSuf ∧
    Run l (l.initial init) schedPre cPre ∧
    step l cPre ch cPost ∧
    Run l cPost schedSuf final ∧
    cPre.history.length = idx ∧
    final.history[idx]? = some (.segment a (callerSeg.reads cPre.mem) (callerSeg.writes cPre.mem)) ∧
    ∃ σ₁, callerSeg.run cPre.mem = some σ₁ ∧ ∀ p, cPost.mem.cell p = σ₁.cell p

private theorem run_snoc {P : Type} {l : Launch P} {a b c : Config P} {s : Schedule} {ch : Choice}
    (hr : Run l a s b) (hs : step l b ch c) : Run l a (s ++ [ch]) c := by
  induction hr with
  | nil => exact .cons hs (.nil c)
  | cons st _ ih => exact .cons st (ih hs)

private theorem run_ind_snoc {P : Type} {l : Launch P} {c₀ : Config P}
    (motive : Schedule → Config P → Prop)
    (hbase : motive [] c₀)
    (hstep : ∀ {sched c ch d}, Run l c₀ sched c → step l c ch d →
      motive sched c → motive (sched ++ [ch]) d)
    {sched : Schedule} {final : Config P} (hrun : Run l c₀ sched final) :
    motive sched final := by
  have go : ∀ {pre suf : Schedule} {a b : Config P},
      Run l c₀ pre a → Run l a suf b → motive pre a → motive (pre ++ suf) b := by
    intro pre suf a b hpre hsuf hm
    induction hsuf generalizing pre with
    | nil => simpa using hm
    | cons hs _ ih =>
        have hm' := hstep hpre hs hm
        simpa [List.append_assoc] using ih (run_snoc hpre hs) hm'
  simpa using go (.nil c₀) hrun hbase

private theorem SegmentAt.snoc {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {c d : Config P} {ch : Choice} {a : Agent} {callerSeg : Segment}
    {idx : Nat} (hsat : SegmentAt l init sched c a callerSeg idx)
    (hstep : step l c ch d)
    (hhist : d.history[idx]? = c.history[idx]?) :
    SegmentAt l init (sched ++ [ch]) d a callerSeg idx := by
  obtain ⟨sPre, ch0, sSuf, cPre, cPost, hEq, hPre, hMid, hSuf, hLen, hGet, hRun⟩ := hsat
  refine ⟨sPre, ch0, sSuf ++ [ch], cPre, cPost, by rw [hEq]; simp [List.append_assoc],
    hPre, hMid, run_snoc hSuf hstep, hLen, hhist.trans hGet, hRun⟩

/-- Run invariant for the two-round sequential K15 launch `k15TwoRoundLaunch w segs`
from `FlagsInitZero init` along prefix `sched`. -/
private structure K15Run2Inv (w : CellWrites) (segs : K15CallerSegments)
    (init : DistState) (sched : Schedule) (c : Config K15TwoRoundState) where
  pendingEmpty : c.pending = []
  liveOnly : ∀ a, (c.pc a).isSome → ∃ r l : Fin 2, a = laneAgent r l
  fired : Fin 2 → Fin 2 → Nat
  firedLe : ∀ r l, fired r l ≤ 16
  pos : ∀ r l, Fin (fired r l) → Nat
  posLt : ∀ r l k, pos r l k < c.history.length
  posMono : ∀ r l (k₁ k₂ : Fin (fired r l)), k₁.val < k₂.val → pos r l k₁ < pos r l k₂
  posIssued : ∀ r l (k : Fin (fired r l)),
    c.history[pos r l k]? =
      some (.issued (laneAgent r l) (k15TwoEm r l ⟨k.val, by have := firedLe r l; omega⟩))
  histClassify : ∀ idx < c.history.length, ∀ x, c.history[idx]? = some x →
    (∃ r l rd wr, (∀ r' k', flagAddr r' k' ∉ wr) ∧ x = .segment (laneAgent r l) rd wr) ∨
    (∃ (r l : Fin 2) (k : Fin (fired r l)), idx = pos r l k ∧
      x = .issued (laneAgent r l) (k15TwoEm r l ⟨k.val, by have := firedLe r l; omega⟩))
  preSegOk : ∀ r l, c.pc (laneAgent r l) ≠ some (.ready (.pre r l)) →
    ∃ idx < c.history.length,
      SegmentAt (k15TwoRoundLaunch w segs) init sched c (laneAgent r l) (segs.preSeg r l) idx ∧
      (∀ h0 : 0 < fired r l, idx < pos r l ⟨0, h0⟩)
  midSegOk : ∀ r l, (8 < fired r l ∨ (fired r l = 8 ∧ c.pc (laneAgent r l) ≠ some (.ready (.mid r l)))) →
    ∃ idx < c.history.length,
      SegmentAt (k15TwoRoundLaunch w segs) init sched c (laneAgent r l) (segs.midSeg r l) idx ∧
      (∀ h7 : 7 < fired r l, pos r l ⟨7, h7⟩ < idx) ∧
      (∀ h8 : 8 < fired r l, idx < pos r l ⟨8, h8⟩)
  postSegOk : ∀ r l, c.pc (laneAgent r l) = none →
    ∃ idx < c.history.length,
      SegmentAt (k15TwoRoundLaunch w segs) init sched c (laneAgent r l) (segs.postSeg r l) idx ∧
      (∀ h15 : 15 < fired r l, pos r l ⟨15, h15⟩ < idx)
  pcSync : ∀ r l, match c.pc (laneAgent r l) with
    | none => fired r l = 16
    | some (.ready (.pre r' l')) => r' = r ∧ l' = l ∧ fired r l = 0
    | some (.ready (.round1 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 1 ≤ fired r l ∧ fired r l ≤ 7 ∧ rem = 8 - fired r l ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
          cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 1 r l).drop (fired r l)) ∧
          cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
    | some (.ready (.mid r' l')) => r' = r ∧ l' = l ∧ fired r l = 8
    | some (.ready (.round2 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 9 ≤ fired r l ∧ fired r l ≤ 15 ∧ rem = 16 - fired r l ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
          cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 2 r l).drop (fired r l - 8)) ∧
          cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
    | some (.ready (.post r' l')) => r' = r ∧ l' = l ∧ fired r l = 16
    | some (.waiting h t cont) =>
        ∃ hlt : fired r l < 16, h = k15TwoEm r l ⟨fired r l, hlt⟩ ∧ t = [] ∧
        ∀ vs : List (Option MemCell), vs.length = 1 →
          match cont vs with
          | .pre _ _ => False
          | .round1 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ fired r l ≤ 6 ∧ rem = 8 - (fired r l + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
                cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 1 r l).drop (fired r l + 1)) ∧
                cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
          | .mid r' l' => r' = r ∧ l' = l ∧ fired r l = 7
          | .round2 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ 8 ≤ fired r l ∧ fired r l ≤ 14 ∧ rem = 16 - (fired r l + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
                cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 2 r l).drop (fired r l + 1 - 8)) ∧
                cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
          | .post r' l' => r' = r ∧ l' = l ∧ fired r l = 15
  flag0Val : ∀ r l : Fin 2,
    (c.mem.cell (flagAddr l r.val)).readAs .nat =
      some (if 9 ≤ fired r l then 2 else if 1 ≤ fired r l then 1 else 0)
  flag1Val : ∀ r l : Fin 2,
    (c.mem.cell (flagAddr l (2 + r.val))).readAs .nat =
      some (if 13 ≤ fired r l then 2 else if 5 ≤ fired r l then 1 else 0)
  phase0Val : ∀ r : Fin 2,
    c.toMachine.count? (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 0) =
      some ((if fired r 0 ≤ 2 then 0 else if fired r 0 ≤ 6 then 1 else 2) +
            (if fired r 1 ≤ 2 then 0 else if fired r 1 ≤ 6 then 1 else 2))
  phase1Val : ∀ r : Fin 2,
    c.toMachine.count? (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 1) =
      some ((if fired r 0 ≤ 10 then 0 else if fired r 0 ≤ 14 then 1 else 2) +
            (if fired r 1 ≤ 10 then 0 else if fired r 1 ≤ 14 then 1 else 2))
  wait0r1Order : ∀ r l : Fin 2, (h : 4 ≤ fired r l) →
    ∀ t : Fin 2, ∃ ht : 3 ≤ fired r t, pos r t ⟨2, by omega⟩ < pos r l ⟨3, by omega⟩
  wait1r1Order : ∀ r l : Fin 2, (h : 8 ≤ fired r l) →
    ∀ t : Fin 2, ∃ ht : 7 ≤ fired r t, pos r t ⟨6, by omega⟩ < pos r l ⟨7, by omega⟩
  wait0r2Order : ∀ r l : Fin 2, (h : 12 ≤ fired r l) →
    ∀ t : Fin 2, ∃ ht : 11 ≤ fired r t, pos r t ⟨10, by omega⟩ < pos r l ⟨11, by omega⟩
  wait1r2Order : ∀ r l : Fin 2, (h : 16 ≤ fired r l) →
    ∀ t : Fin 2, ∃ ht : 15 ≤ fired r t, pos r t ⟨14, by omega⟩ < pos r l ⟨15, by omega⟩
  ld1r1Order : ∀ r l : Fin 2, (h : 6 ≤ fired r l) →
    ∃ hst : 5 ≤ fired l r, pos l r ⟨4, by omega⟩ < pos r l ⟨5, by omega⟩
  ld0r2Order : ∀ r l : Fin 2, (h : 10 ≤ fired r l) →
    ∃ hst : 9 ≤ fired l r, pos l r ⟨8, by omega⟩ < pos r l ⟨9, by omega⟩
  ld1r2Order : ∀ r l : Fin 2, (h : 14 ≤ fired r l) →
    ∃ hst : 13 ≤ fired l r, pos l r ⟨12, by omega⟩ < pos r l ⟨13, by omega⟩

private theorem k15Run2Inv_initial (w : CellWrites) (segs : K15CallerSegments)
    (init : DistState) (hzero : FlagsInitZero init) :
    Nonempty (K15Run2Inv w segs init [] ((k15TwoRoundLaunch w segs).initial init)) := by
  refine ⟨
    { pendingEmpty := rfl
      liveOnly := by
        intro a ha
        simp only [Launch.initial, k15TwoRoundLaunch, Option.isSome_map] at ha
        cases a with
        | thread c _ lv =>
            cases c with
            | mk rv pid =>
                cases pid with
                | nil => simp at ha
                | cons p ps =>
                    cases p with
                    | zero =>
                        cases ps with
                        | nil =>
                            rename_i warp
                            cases warp with
                            | zero =>
                                simp only at ha
                                split at ha
                                · rename_i h; exact ⟨⟨rv, h.1⟩, ⟨lv, h.2⟩, rfl⟩
                                · simp at ha
                            | succ _ => simp at ha
                        | cons _ _ => simp at ha
                    | succ _ => simp at ha
        | _ => simp at ha
      fired := fun _ _ => 0
      firedLe := fun _ _ => by omega
      pos := fun _ _ k => Fin.elim0 k
      posLt := fun _ _ k => Fin.elim0 k
      posMono := fun _ _ k => Fin.elim0 k
      posIssued := fun _ _ k => Fin.elim0 k
      histClassify := fun _ h => by simp [Launch.initial, List.length_nil] at h
      preSegOk := fun r l hne => by
        have hst : ((k15TwoRoundLaunch w segs).initial init).pc (laneAgent r l) =
            some (.ready (.pre r l)) := by
          fin_cases r <;> fin_cases l <;> rfl
        exact absurd hst hne
      midSegOk := fun _ _ h => by omega
      postSegOk := fun r l hnone => by
        have hst : ((k15TwoRoundLaunch w segs).initial init).pc (laneAgent r l) =
            some (.ready (.pre r l)) := by
          fin_cases r <;> fin_cases l <;> rfl
        rw [hst] at hnone; cases hnone
      pcSync := fun r l => by
        have hst : ((k15TwoRoundLaunch w segs).initial init).pc (laneAgent r l) =
            some (.ready (.pre r l)) := by
          fin_cases r <;> fin_cases l <;> rfl
        rw [hst]; exact ⟨rfl, rfl, rfl⟩
      flag0Val := fun r l => by simpa [Launch.initial] using hzero l ⟨r.val, by omega⟩
      flag1Val := fun r l => by simpa [Launch.initial] using hzero l ⟨2 + r.val, by omega⟩
      phase0Val := fun r => by simp [Launch.initial, Machine.count?, Machine.trace, phaseCounter,
        k15TwoRoundLaunch, Launch.initialCount, Counter.value]
      phase1Val := fun r => by simp [Launch.initial, Machine.count?, Machine.trace, phaseCounter,
        k15TwoRoundLaunch, Launch.initialCount, Counter.value]
      wait0r1Order := fun _ _ h => by omega
      wait1r1Order := fun _ _ h => by omega
      wait0r2Order := fun _ _ h => by omega
      wait1r2Order := fun _ _ h => by omega
      ld1r1Order := fun _ _ h => by omega
      ld0r2Order := fun _ _ h => by omega
      ld1r2Order := fun _ _ h => by omega }⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
private theorem k15Start_cont_indep_target1 (r l : Fin 2) (s₁ s₂ : BlockState) :
    ((k15Body "flag" r.val r.val 2 1).start.prepare (k15LaneArgs r l) s₁).bind (fun c => c.next.map Prod.snd) =
    ((k15Body "flag" r.val r.val 2 1).start.prepare (k15LaneArgs r l) s₂).bind (fun c => c.next.map Prod.snd) := by
  fin_cases r <;> fin_cases l <;> rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
private theorem k15Start_cont_indep_target2 (r l : Fin 2) (s₁ s₂ : BlockState) :
    ((k15Body "flag" r.val r.val 2 2).start.prepare (k15LaneArgs r l) s₁).bind (fun c => c.next.map Prod.snd) =
    ((k15Body "flag" r.val r.val 2 2).start.prepare (k15LaneArgs r l) s₂).bind (fun c => c.next.map Prod.snd) := by
  fin_cases r <;> fin_cases l <;> rfl'

/-- Helper for `.pre` / `.mid`: executing `seqCallerAndEntry seg entrySeg` preserves
all flag words, preserves `SameLocal` for other agents, and advances the cursor
from `body.start` into step 1 of `k15RoundGroups` with `BlockAgree ∅` on `mem`. -/
private theorem k15Start_entry_step {r l : Fin 2} {target : Nat}
    (ht : target = 1 ∨ target = 2)
    {seg : Segment} (hsegSound : seg.FootprintSound) (hsegAgent : seg.agent = laneAgent r l)
    (hsegNoFlag : ∀ σ r' k, flagAddr r' k ∉ seg.writes σ)
    {σ mem : DistState}
    (hrun : (seqCallerAndEntry seg
      ((agentProgramLocal (k15LaneArgs r l)).segment (k15Body "flag" r.val r.val 2 target).start)).run σ = some mem) :
    (∃ σ₁, seg.run σ = some σ₁ ∧ ∀ p, mem.cell p = σ₁.cell p) ∧
    (∀ r' k, mem.cell (flagAddr r' k) = σ.cell (flagAddr r' k)) ∧
    (∀ r' l' : Fin 2, laneAgent r' l' ≠ laneAgent r l → DistState.SameLocal (laneAgent r' l') σ mem) ∧
    ∃ k, (agentProgramLocal (k15LaneArgs r l)).next (k15Body "flag" r.val r.val 2 target).start σ =
        .emitGroup (k15RoundEm 0 target r l ⟨0, by omega⟩) [] k ∧
      ∀ vs : List (Option MemCell),
        ∃ s₁ m, BlockAgree ∅ s₁ (mem.view (laneAgent r l)) ∧
          cuts (k15LaneArgs r l) (k vs) s₁ m = some ((k15RoundGroups 0 target r l).drop 1) ∧
          cutsAssignOnly (k15LaneArgs r l) (k vs) s₁ m = some Bool.true := by
  obtain ⟨mem₁, hrun1, hrun2⟩ := Option.bind_eq_some_iff.mp hrun
  have hrf : (k15Body "flag" r.val r.val 2 target).start.ReadFree := by
    rcases ht with rfl | rfl
    · exact Body.start_readFree (k15Body_readFree r)
    · exact Body.start_readFree (k15Body2_readFree r)
  have hcuts1 : cuts (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start (mem₁.view (laneAgent r l)) 8 =
      some (k15RoundGroups 0 target r l) ∧
      cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start (mem₁.view (laneAgent r l)) 8 =
      some Bool.true := by
    rcases ht with rfl | rfl
    · exact k15Cuts_any_state_target1 r l _
    · exact k15Cuts_any_state_target2 r l _
  have hcutsσ : cuts (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start (σ.view (laneAgent r l)) 8 =
      some (k15RoundGroups 0 target r l) ∧
      cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start (σ.view (laneAgent r l)) 8 =
      some Bool.true := by
    rcases ht with rfl | rfl
    · exact k15Cuts_any_state_target1 r l _
    · exact k15Cuts_any_state_target2 r l _
  have hcons : k15RoundGroups 0 target r l =
      (k15RoundEm 0 target r l ⟨0, by omega⟩, []) :: (k15RoundGroups 0 target r l).drop 1 := rfl
  rw [hcons] at hcuts1 hcutsσ
  obtain ⟨_, hstep1⟩ := agentProgramLocal_step_of_cuts hrf (BlockState.AgreeOn.refl _ _) hcuts1.1 hcuts1.2
  obtain ⟨hmemCell2, hloc2, k₁, hnext1, hcont1⟩ := hstep1 mem hrun2
  -- Extract `next` at `σ` and show its continuation `kσ vs = k₁ vs`!
  unfold cuts at hcutsσ
  obtain ⟨prepσ, hprepσ, hcutsσ'⟩ := Option.bind_eq_some_iff.mp hcutsσ.1
  obtain ⟨⟨grpσ, contσ⟩, hnextσ, hcutsσ'⟩ := Option.bind_eq_some_iff.mp hcutsσ'
  obtain ⟨_, hreadσ, hcutsσ'⟩ := Option.bind_eq_some_iff.mp hcutsσ'
  obtain ⟨_, _, hretσ⟩ := Option.bind_eq_some_iff.mp hcutsσ'
  have hrlσ : grpσ.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hreadσ)
  have hgEqσ : (grpσ.head.emission (laneAgent r l), grpσ.tail.map (·.emission (laneAgent r l))) =
      (k15RoundEm 0 target r l ⟨0, by omega⟩, []) := by
    simpa [k15LaneArgs] using congrArg List.head? (Option.some.inj hretσ)
  have hnextLocalσ : (agentProgramLocal (k15LaneArgs r l)).next
      (k15Body "flag" r.val r.val 2 target).start σ =
      .emitGroup (k15RoundEm 0 target r l ⟨0, by omega⟩) [] (contσ.resume grpσ) := by
    unfold agentProgramLocal; dsimp only
    have hpl : prepareLocal (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start σ = some prepσ := hprepσ
    rw [hpl, Option.bind_some, hnextσ]
    simpa [k15LaneArgs] using congrArg (fun p : Emission × List Emission =>
      Next.emitGroup p.1 p.2 (contσ.resume grpσ)) hgEqσ
  -- Show `contσ = cont₁` (from `k15Start_cont_indep_target1/2`)
  have hcontEq : ∀ vs, (contσ.resume grpσ) vs = k₁ vs := by
    intro vs
    unfold cuts at hcuts1
    obtain ⟨prep1, hprep1, hcuts1'⟩ := Option.bind_eq_some_iff.mp hcuts1.1
    obtain ⟨⟨grp1, cont1⟩, hnext1', hcuts1'⟩ := Option.bind_eq_some_iff.mp hcuts1'
    obtain ⟨_, hread1, _⟩ := Option.bind_eq_some_iff.mp hcuts1'
    have hrl1 : grp1.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hread1)
    have hk1Eq : k₁ = cont1.resume grp1 := by
      unfold agentProgramLocal at hnext1; dsimp only at hnext1
      have hpl1 : prepareLocal (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start mem₁ = some prep1 := hprep1
      rw [hpl1, Option.bind_some, hnext1'] at hnext1
      exact (Next.emitGroup.inj hnext1).2.2.symm
    have hind : ((k15Body "flag" r.val r.val 2 target).start.prepare (k15LaneArgs r l) (σ.view (laneAgent r l))).bind
        (fun c => c.next.map Prod.snd) =
        ((k15Body "flag" r.val r.val 2 target).start.prepare (k15LaneArgs r l) (mem₁.view (laneAgent r l))).bind
        (fun c => c.next.map Prod.snd) := by
      rcases ht with rfl | rfl
      · exact k15Start_cont_indep_target1 r l _ _
      · exact k15Start_cont_indep_target2 r l _ _
    rw [hprepσ, hprep1, Option.bind_some, Option.bind_some, hnextσ, hnext1'] at hind
    simp only [Option.map_some, Option.some.injEq] at hind
    rw [hk1Eq, show contσ.resume grpσ vs = contσ by simp [Cursor.resume, hrlσ],
      show cont1.resume grp1 vs = cont1 by simp [Cursor.resume, hrl1], hind]
  refine ⟨⟨mem₁, hrun1, hmemCell2⟩, fun r' k => ?_, fun r' l' hne => ?_, contσ.resume grpσ, hnextLocalσ, fun vs => ?_⟩
  · rw [hmemCell2]
    exact hsegSound.frame σ mem₁ hrun1 (flagAddr r' k) (hsegNoFlag σ r' k)
  · have hloc1 := (hsegSound.confined σ mem₁ hrun1).2 (laneAgent r' l')
      (by rw [hsegAgent]; simpa [Agent.within] using hne)
      (by rw [hsegAgent]; simpa [Agent.within] using hne.symm)
    exact sameLocal_trans hloc1 (hloc2 r' l' hne)
  · rw [hcontEq vs]
    exact hcont1 vs

private theorem k15TwoEm_qualify (r l : Fin 2) (k : Fin 8) :
    qualifyPhaseEmission 1 (k15RoundEm 0 2 r l k) = k15RoundEm 1 2 r l k := by
  fin_cases r <;> fin_cases l <;> fin_cases k <;> rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
private theorem k15Run2Inv_step {w : CellWrites} {segs : K15CallerSegments}
    {init : DistState} {sched : Schedule}
    {c d : Config K15TwoRoundState} {ch : Choice}
    (hpreRun : Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial init) sched c)
    (hinv : Nonempty (K15Run2Inv w segs init sched c)) (hs : step (k15TwoRoundLaunch w segs) c ch d) :
    Nonempty (K15Run2Inv w segs init (sched ++ [ch]) d) := by
  obtain ⟨inv⟩ := hinv
  cases hs with
  | @segment a st seg mem atPC code owner access success =>
      have hsSeg : step (k15TwoRoundLaunch w segs) c (.agent a)
          { mem := mem
            pc := Function.update c.pc a (((k15TwoRoundLaunch w segs).program a).next st c.mem).cursor
            history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)]
            pending := c.pending } :=
        .segment atPC code owner access success
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      -- Split on the 5 `K15TwoRoundState` constructors; derive `hnoFlagW`, `hflagCell`, `hotherLoc`, and updated `pcSync`
      have hcommon :
          (∀ r' k', flagAddr r' k' ∉ seg.writes c.mem) ∧
          (∀ r' k', mem.cell (flagAddr r' k') = c.mem.cell (flagAddr r' k')) ∧
          (∀ r' l' : Fin 2, laneAgent r' l' ≠ laneAgent r₀ l₀ → DistState.SameLocal (laneAgent r' l') c.mem mem) ∧
          (match (((k15TwoRoundLaunch w segs).program (laneAgent r₀ l₀)).next st c.mem).cursor with
           | none => inv.fired r₀ l₀ = 16
           | some (.ready _) => False
           | some (.waiting h t cont) =>
               ∃ hlt : inv.fired r₀ l₀ < 16, h = k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hlt⟩ ∧ t = [] ∧
               ∀ vs : List (Option MemCell), vs.length = 1 →
                 match cont vs with
                 | .pre _ _ => False
                 | .round1 r' l' rem cur _ _ =>
                     r' = r₀ ∧ l' = l₀ ∧ inv.fired r₀ l₀ ≤ 6 ∧ rem = 8 - (inv.fired r₀ l₀ + 1) ∧
                     ∃ s₀ n, BlockAgree ∅ s₀ (mem.view (laneAgent r₀ l₀)) ∧
                       cuts (k15LaneArgs r₀ l₀) cur s₀ n = some ((k15RoundGroups 0 1 r₀ l₀).drop (inv.fired r₀ l₀ + 1)) ∧
                       cutsAssignOnly (k15LaneArgs r₀ l₀) cur s₀ n = some Bool.true
                 | .mid r' l' => r' = r₀ ∧ l' = l₀ ∧ inv.fired r₀ l₀ = 7
                 | .round2 r' l' rem cur _ _ =>
                     r' = r₀ ∧ l' = l₀ ∧ 8 ≤ inv.fired r₀ l₀ ∧ inv.fired r₀ l₀ ≤ 14 ∧ rem = 16 - (inv.fired r₀ l₀ + 1) ∧
                     ∃ s₀ n, BlockAgree ∅ s₀ (mem.view (laneAgent r₀ l₀)) ∧
                       cuts (k15LaneArgs r₀ l₀) cur s₀ n = some ((k15RoundGroups 0 2 r₀ l₀).drop (inv.fired r₀ l₀ + 1 - 8)) ∧
                       cutsAssignOnly (k15LaneArgs r₀ l₀) cur s₀ n = some Bool.true
                 | .post r' l' => r' = r₀ ∧ l' = l₀ ∧ inv.fired r₀ l₀ = 15) := by
        cases st with
        | pre r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf0⟩
            subst r'; subst l'
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨_, hfl, hloc, k, hnext, hcont⟩ := k15Start_entry_step (Or.inl rfl)
              (segs.preSound r₀ l₀) (segs.preAgent r₀ l₀) (segs.preNoFlag r₀ l₀) success
            refine ⟨by rw [code, k15TwoRoundLaunch_prog]; exact segs.preNoFlag r₀ l₀ c.mem, hfl, hloc, ?_⟩
            rw [k15TwoRoundLaunch_next_pre_emit w segs r₀ l₀ c.mem _ _ _ hnext]
            dsimp only [Next.cursor]
            refine ⟨by omega, by simp [k15TwoEm, hf0], rfl, fun vs _ => ?_⟩
            exact ⟨rfl, rfl, by omega, by omega, by simpa [hf0] using hcont vs⟩
        | round1 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroups 0 1 r₀ l₀).drop (inv.fired r₀ l₀) =
                (k15RoundEm 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, by omega⟩, []) ::
                (k15RoundGroups 0 1 r₀ l₀).drop (inv.fired r₀ l₀ + 1) := by
              have hlen : inv.fired r₀ l₀ < (k15RoundGroups 0 1 r₀ l₀).length := by simp [k15RoundGroups]; omega
              rw [List.drop_eq_getElem_cons hlen]
              have ht0 : (k15RoundGroups 0 1 r₀ l₀)[inv.fired r₀ l₀].2 = [] := by
                obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
                have hjl : j < 8 := by omega
                simp only [hj]
                interval_cases j <;> rfl
              congr 1; exact Prod.ext rfl ht0
            rw [hdrop] at hcut
            obtain ⟨hwr, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨hcell, hloc, k, hnext, hcont⟩ := hstep mem success
            refine ⟨by rw [code, k15TwoRoundLaunch_prog]; simp [hwr], fun r' k' => hcell _, hloc, ?_⟩
            rw [k15TwoRoundLaunch_next_round1_emit w segs r₀ l₀ rem cur hrf hvw c.mem _ _ _ hnext]
            dsimp only [Next.cursor]
            refine ⟨by omega, by simp [k15TwoEm, show inv.fired r₀ l₀ < 8 by omega], rfl, fun vs _ => ?_⟩
            by_cases h7 : inv.fired r₀ l₀ = 7
            · have hrem1 : rem ≤ 1 := by omega
              simp only [hrem1, ↓reduceIte]
              exact ⟨trivial, trivial, h7⟩
            · have hremGt : ¬ (rem ≤ 1) := by omega
              simp only [hremGt, ↓reduceIte]
              exact ⟨trivial, trivial, by omega, by omega, hcont vs⟩
        | mid r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf8⟩
            subst r'; subst l'
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨_, hfl, hloc, k, hnext, hcont⟩ := k15Start_entry_step (Or.inr rfl)
              (segs.midSound r₀ l₀) (segs.midAgent r₀ l₀) (segs.midNoFlag r₀ l₀) success
            refine ⟨by rw [code, k15TwoRoundLaunch_prog]; exact segs.midNoFlag r₀ l₀ c.mem, hfl, hloc, ?_⟩
            rw [k15TwoRoundLaunch_next_mid_emit w segs r₀ l₀ c.mem _ _ _ hnext]
            simp only [List.map_nil, Next.cursor]
            refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
            · simp only [k15TwoEm, hf8, show ¬ (8 < 8) by omega, ↓reduceDIte]
              exact k15TwoEm_qualify r₀ l₀ ⟨0, by omega⟩
            · exact ⟨trivial, trivial, by omega, by omega, by omega, by simpa [hf8] using hcont vs⟩
        | round2 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroups 0 2 r₀ l₀).drop (inv.fired r₀ l₀ - 8) =
                (k15RoundEm 0 2 r₀ l₀ ⟨inv.fired r₀ l₀ - 8, by omega⟩, []) ::
                (k15RoundGroups 0 2 r₀ l₀).drop (inv.fired r₀ l₀ + 1 - 8) := by
              have hlen : inv.fired r₀ l₀ - 8 < (k15RoundGroups 0 2 r₀ l₀).length := by simp [k15RoundGroups]; omega
              rw [List.drop_eq_getElem_cons hlen]
              have ht0 : (k15RoundGroups 0 2 r₀ l₀)[inv.fired r₀ l₀ - 8].2 = [] := by
                obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ - 8 = j := ⟨_, rfl⟩
                have hjl : j < 8 := by omega
                simp only [hj]
                interval_cases j <;> rfl
              have hidxEq : inv.fired r₀ l₀ - 8 + 1 = inv.fired r₀ l₀ + 1 - 8 := by omega
              rw [hidxEq]
              congr 1; exact Prod.ext rfl ht0
            rw [hdrop] at hcut
            obtain ⟨hwr, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨hcell, hloc, k, hnext, hcont⟩ := hstep mem success
            refine ⟨by rw [code, k15TwoRoundLaunch_prog]; simp [hwr], fun r' k' => hcell _, hloc, ?_⟩
            rw [k15TwoRoundLaunch_next_round2_emit w segs r₀ l₀ rem cur hrf hvw c.mem _ _ _ hnext]
            simp only [List.map_nil, Next.cursor]
            refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
            · simp only [k15TwoEm, show ¬ (inv.fired r₀ l₀ < 8) by omega, ↓reduceDIte]
              exact k15TwoEm_qualify r₀ l₀ ⟨inv.fired r₀ l₀ - 8, by omega⟩
            · by_cases h15 : inv.fired r₀ l₀ = 15
              · have hrem1 : rem ≤ 1 := by omega
                simp only [hrem1, ↓reduceIte]
                exact ⟨trivial, trivial, h15⟩
              · have hremGt : ¬ (rem ≤ 1) := by omega
                simp only [hremGt, ↓reduceIte]
                exact ⟨trivial, trivial, by omega, by omega, by omega, hcont vs⟩
        | post r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf16⟩
            subst r'; subst l'
            rw [code, k15TwoRoundLaunch_prog] at success
            refine ⟨by rw [code, k15TwoRoundLaunch_prog]; exact segs.postNoFlag r₀ l₀ c.mem,
              fun r' k' => (segs.postSound r₀ l₀).frame c.mem mem success (flagAddr r' k') (segs.postNoFlag r₀ l₀ c.mem r' k'),
              fun rx lx hne => ((segs.postSound r₀ l₀).confined c.mem mem success).2 (laneAgent rx lx)
                (by rw [segs.postAgent r₀ l₀]; simpa [Agent.within] using hne)
                (by rw [segs.postAgent r₀ l₀]; simpa [Agent.within] using hne.symm),
              ?_⟩
            rw [k15TwoRoundLaunch_next_post]; simp [Next.cursor, hf16]
      obtain ⟨hnoFlagW, hflagCell, hotherLoc, hnextSync⟩ := hcommon
      refine ⟨
        { pendingEmpty := inv.pendingEmpty
          liveOnly := by
            intro x hx
            by_cases hxa : x = laneAgent r₀ l₀
            · exact ⟨r₀, l₀, hxa⟩
            · exact inv.liveOnly x (by simpa [Function.update_of_ne hxa] using hx)
          fired := inv.fired
          firedLe := inv.firedLe
          pos := inv.pos
          posLt := fun r l k => by
            simp only [List.length_append, List.length_singleton]
            exact Nat.lt_succ_of_lt (inv.posLt r l k)
          posMono := inv.posMono
          posIssued := fun r l k => by
            rw [List.getElem?_append_left (inv.posLt r l k)]
            exact inv.posIssued r l k
          histClassify := by
            intro idx hlt x hx
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx < c.history.length
            · rw [List.getElem?_append_left hlt'] at hx
              exact inv.histClassify idx hlt' x hx
            · have heq : idx = c.history.length := by omega
              subst heq
              rw [List.getElem?_append_right (le_refl _)] at hx
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
              subst hx
              exact Or.inl ⟨r₀, l₀, seg.reads c.mem, seg.writes c.mem, hnoFlagW, rfl⟩
          preSegOk := by
            intro r l hne
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              by_cases hwas : c.pc (laneAgent r l) = some (.ready (.pre r l))
              · rw [hwas] at atPC; cases atPC
                have hseg : seg = seqCallerAndEntry (segs.preSeg r l)
                    ((agentProgramLocal (k15LaneArgs r l)).segment (k15Body "flag" r.val r.val 2 1).start) := by
                  rw [code, k15TwoRoundLaunch_prog]
                have hrunPre : ∃ σ₁, (segs.preSeg r l).run c.mem = some σ₁ ∧ ∀ p, mem.cell p = σ₁.cell p := by
                  rw [hseg] at success
                  exact (k15Start_entry_step (Or.inl rfl)
                    (segs.preSound r l) (segs.preAgent r l) (segs.preNoFlag r l) success).1
                refine ⟨c.history.length, by simp,
                  ⟨sched, .agent (laneAgent r l), [], c, _, rfl, hpreRun, hsSeg, .nil _, rfl,
                    by simp [hseg, seqCallerAndEntry], hrunPre⟩, ?_⟩
                intro h0
                rcases hpc₀ with ⟨-, -, hf0⟩; omega
              · obtain ⟨idx, hlt, hsat, hlt0⟩ := inv.preSegOk r l hwas
                exact ⟨idx, by simp; omega, hsat.snoc hsSeg (List.getElem?_append_left hlt), hlt0⟩
            · simp only [Function.update_of_ne same] at hne
              obtain ⟨idx, hlt, hsat, hlt0⟩ := inv.preSegOk r l hne
              exact ⟨idx, by simp; omega, hsat.snoc hsSeg (List.getElem?_append_left hlt), hlt0⟩
          midSegOk := by
            intro r l hcond
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              by_cases hwas : c.pc (laneAgent r l) = some (.ready (.mid r l))
              · rw [hwas] at atPC; cases atPC
                have hseg : seg = seqCallerAndEntry (segs.midSeg r l)
                    ((agentProgramLocal (k15LaneArgs r l)).segment (k15Body "flag" r.val r.val 2 2).start) := by
                  rw [code, k15TwoRoundLaunch_prog]
                have hrunMid : ∃ σ₁, (segs.midSeg r l).run c.mem = some σ₁ ∧ ∀ p, mem.cell p = σ₁.cell p := by
                  rw [hseg] at success
                  exact (k15Start_entry_step (Or.inr rfl)
                    (segs.midSound r l) (segs.midAgent r l) (segs.midNoFlag r l) success).1
                refine ⟨c.history.length, by simp,
                  ⟨sched, .agent (laneAgent r l), [], c, _, rfl, hpreRun, hsSeg, .nil _, rfl,
                    by simp [hseg, seqCallerAndEntry], hrunMid⟩,
                  fun h7 => inv.posLt r l ⟨7, h7⟩, ?_⟩
                intro h8
                rcases hpc₀ with ⟨-, -, hf8⟩; omega
              · have hcond' : 8 < inv.fired r l ∨ (inv.fired r l = 8 ∧ c.pc (laneAgent r l) ≠ some (.ready (.mid r l))) := by
                  rcases hcond with h | ⟨h8, _⟩
                  · exact Or.inl h
                  · exact Or.inr ⟨h8, hwas⟩
                obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l hcond'
                exact ⟨idx, by simp; omega, hsat.snoc hsSeg (List.getElem?_append_left hlt), h7, h8⟩
            · simp only [Function.update_of_ne same] at hcond
              obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l hcond
              exact ⟨idx, by simp; omega, hsat.snoc hsSeg (List.getElem?_append_left hlt), h7, h8⟩
          postSegOk := by
            intro r l hnone
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              by_cases hwas : c.pc (laneAgent r l) = some (.ready (.post r l))
              · rw [hwas] at atPC; cases atPC
                have hseg : seg = segs.postSeg r l := by rw [code, k15TwoRoundLaunch_prog]
                refine ⟨c.history.length, by simp,
                  ⟨sched, .agent (laneAgent r l), [], c, _, rfl, hpreRun, hsSeg, .nil _, rfl,
                    by simp [hseg], ⟨mem, hseg ▸ success, fun _ => rfl⟩⟩,
                  fun h15 => inv.posLt r l ⟨15, h15⟩⟩
              · exfalso
                simp only [Function.update_self] at hnone
                cases st with
                | post _ _ =>
                    rcases hpc₀ with ⟨hr', hl', _⟩; subst hr'; subst hl'
                    exact hwas atPC
                | pre _ _ =>
                    rw [hnone] at hnextSync
                    rcases hpc₀ with ⟨-, -, hf0⟩; omega
                | round1 _ _ _ _ _ _ =>
                    rw [hnone] at hnextSync
                    rcases hpc₀ with ⟨-, -, -, hhi, -⟩; omega
                | mid _ _ =>
                    rw [hnone] at hnextSync
                    rcases hpc₀ with ⟨-, -, hf8⟩; omega
                | round2 _ _ _ _ _ _ =>
                    rw [hnone] at hnextSync
                    rcases hpc₀ with ⟨-, -, -, hhi, -⟩; omega
            · simp only [Function.update_of_ne same] at hnone
              obtain ⟨idx, hlt, hsat, h15⟩ := inv.postSegOk r l hnone
              exact ⟨idx, by simp; omega, hsat.snoc hsSeg (List.getElem?_append_left hlt), h15⟩
          pcSync := by
            intro r l
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              simp only [Function.update_self]
              revert hnextSync
              cases (((k15TwoRoundLaunch w segs).program (laneAgent r l)).next st c.mem).cursor with
              | none => exact id
              | some cur =>
                  cases cur with
                  | ready _ => exact False.elim
                  | waiting h t cont => exact id
            · simp only [Function.update_of_ne same]
              have hpc := inv.pcSync r l
              have hbg := blockAgree_empty_of_sameLocal (hotherLoc r l same)
              revert hpc
              rcases c.pc (laneAgent r l) with _ | st' | ⟨h', t', cont'⟩
              · exact id
              · cases st' with
                | pre _ _ => exact id
                | round1 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | mid _ _ => exact id
                | round2 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | post _ _ => exact id
              · intro ⟨hlt, hh, ht, hres⟩
                refine ⟨hlt, hh, ht, fun vs hl => ?_⟩
                have hr := hres vs hl
                revert hr
                cases cont' vs with
                | pre _ _ => exact id
                | round1 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | mid _ _ => exact id
                | round2 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | post _ _ => exact id
          flag0Val := fun r l => by rw [hflagCell]; exact inv.flag0Val r l
          flag1Val := fun r l => by rw [hflagCell]; exact inv.flag1Val r l
          phase0Val := fun r => by rw [count_append_segment]; exact inv.phase0Val r
          phase1Val := fun r => by rw [count_append_segment]; exact inv.phase1Val r
          wait0r1Order := inv.wait0r1Order
          wait1r1Order := inv.wait1r1Order
          wait0r2Order := inv.wait0r2Order
          wait1r2Order := inv.wait1r2Order
          ld1r1Order := inv.ld1r1Order
          ld0r2Order := inv.ld0r2Order
          ld1r2Order := inv.ld1r2Order }⟩
  | @fire a h t cont final values atPC owned events =>
      have hsFire : step (k15TwoRoundLaunch w segs) c (.agent a)
          { mem := final.mem
            pc := Function.update c.pc a (some (.ready (cont values)))
            history := final.history
            pending := final.pending } :=
        .fire atPC owned events
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hfLt, rfl, rfl, resumes⟩ := hpc₀
      obtain ⟨v, rfl, hhist, hfire⟩ := fireGroup_singleton_inv events
      obtain ⟨_, hpend, hagree, hlen⟩ := fireGroup_frame events (by
        intro x hx
        simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
        subst hx
        intro tr
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have h16 : j < 16 := by omega
        simp only [hj]
        interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups])
      let fired' : Fin 2 → Fin 2 → Nat := fun r l =>
        if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l
      let pos' : ∀ r l, Fin (fired' r l) → Nat := fun r l k =>
        if h : k.val < inv.fired r l then inv.pos r l ⟨k.val, h⟩ else c.history.length
      have hpos'Old : ∀ r l (k : Fin (inv.fired r l)) (hk : k.val < fired' r l),
          pos' r l ⟨k.val, hk⟩ = inv.pos r l k := fun r l k hk => by simp [pos', k.isLt]
      have hpos'New : pos' r₀ l₀ ⟨inv.fired r₀ l₀, by simp [fired']⟩ = c.history.length := by
        simp [pos']
      have hhistLen : final.history.length = c.history.length + 1 := by rw [hhist]; simp
      have hmemCellEq : ∀ p : Addr,
          (∀ val, (k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event ≠ .access .store p val) →
          final.mem.cell p = c.mem.cell p := by
        intro p hne
        refine fire_cell_eq_of_nonwriting hfire hne ?_ ?_
        · intro m heq
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have h16 : j < 16 := by omega
          simp only [hj] at heq
          interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
        · intro b heq hbw
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have h16 : j < 16 := by omega
          simp only [hj] at heq
          interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
          all_goals (subst heq; simp [phaseCounter] at hbw)
      have hflag0Val' : ∀ r l : Fin 2,
          (final.mem.cell (flagAddr l r.val)).readAs .nat =
            some (if 9 ≤ fired' r l then 2 else if 1 ≤ fired' r l then 1 else 0) := by
        intro r l
        by_cases hrl : r = r₀ ∧ l = l₀
        · rcases hrl with ⟨rfl, rfl⟩
          have hfEq : fired' r l = inv.fired r l + 1 := by simp [fired']
          rw [hfEq]
          by_cases hf0 : inv.fired r l = 0
          · have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                ⟨laneAgent r l, .access .store (flagAddr l r.val) (.atomic .sys .release), .store (.of .nat 1)⟩
                final.mem final.pending v := by
              simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf0] using hfire
            simp only [hf0]
            rw [fire_store_cell_same hfire']; rfl
          · by_cases hf8 : inv.fired r l = 8
            · have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                  ⟨laneAgent r l, .access .store (flagAddr l r.val) (.atomic .sys .release), .store (.of .nat 2)⟩
                  final.mem final.pending v := by
                simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf8] using hfire
              simp only [hf8]
              rw [fire_store_cell_same hfire']; rfl
            · have hno : ∀ val, (k15TwoEm r l ⟨inv.fired r l, hfLt⟩).event ≠ .access .store (flagAddr l r.val) val := by
                intro val heq
                obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
                have h16 : j < 16 := by omega
                simp only [hj] at hf0 hf8 heq
                interval_cases j <;> (try contradiction) <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
                all_goals (obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; omega)
              rw [hmemCellEq _ hno, inv.flag0Val r l]
              have hcond : (if 9 ≤ inv.fired r l + 1 then 2 else if 1 ≤ inv.fired r l + 1 then 1 else 0) =
                  (if 9 ≤ inv.fired r l then 2 else if 1 ≤ inv.fired r l then 1 else 0) := by
                split_ifs <;> omega
              rw [hcond]
        · have hfEq : fired' r l = inv.fired r l := by simp [fired', hrl]
          rw [hfEq]
          have hno : ∀ val, (k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event ≠ .access .store (flagAddr l r.val) val := by
            intro val heq
            obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
            have h16 : j < 16 := by omega
            simp only [hj] at heq
            interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
            · obtain ⟨hlEq, hrEq⟩ := flagAddr_inj heq.1; exact hrl ⟨Fin.ext hrEq.symm, hlEq.symm⟩
            · obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; have := r₀.isLt; omega
            · obtain ⟨hlEq, hrEq⟩ := flagAddr_inj heq.1; exact hrl ⟨Fin.ext hrEq.symm, hlEq.symm⟩
            · obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; have := r₀.isLt; omega
          rw [hmemCellEq _ hno, inv.flag0Val r l]
      have hflag1Val' : ∀ r l : Fin 2,
          (final.mem.cell (flagAddr l (2 + r.val))).readAs .nat =
            some (if 13 ≤ fired' r l then 2 else if 5 ≤ fired' r l then 1 else 0) := by
        intro r l
        by_cases hrl : r = r₀ ∧ l = l₀
        · rcases hrl with ⟨rfl, rfl⟩
          have hfEq : fired' r l = inv.fired r l + 1 := by simp [fired']
          rw [hfEq]
          by_cases hf4 : inv.fired r l = 4
          · have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                ⟨laneAgent r l, .access .store (flagAddr l (2 + r.val)) (.atomic .sys .release), .store (.of .nat 1)⟩
                final.mem final.pending v := by
              simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf4] using hfire
            simp only [hf4]
            rw [fire_store_cell_same hfire']; rfl
          · by_cases hf12 : inv.fired r l = 12
            · have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                  ⟨laneAgent r l, .access .store (flagAddr l (2 + r.val)) (.atomic .sys .release), .store (.of .nat 2)⟩
                  final.mem final.pending v := by
                simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf12] using hfire
              simp only [hf12]
              rw [fire_store_cell_same hfire']; rfl
            · have hno : ∀ val, (k15TwoEm r l ⟨inv.fired r l, hfLt⟩).event ≠ .access .store (flagAddr l (2 + r.val)) val := by
                intro val heq
                obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
                have h16 : j < 16 := by omega
                simp only [hj] at hf4 hf12 heq
                interval_cases j <;> (try contradiction) <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
                all_goals (obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; omega)
              rw [hmemCellEq _ hno, inv.flag1Val r l]
              have hcond : (if 13 ≤ inv.fired r l + 1 then 2 else if 5 ≤ inv.fired r l + 1 then 1 else 0) =
                  (if 13 ≤ inv.fired r l then 2 else if 5 ≤ inv.fired r l then 1 else 0) := by
                split_ifs <;> omega
              rw [hcond]
        · have hfEq : fired' r l = inv.fired r l := by simp [fired', hrl]
          rw [hfEq]
          have hno : ∀ val, (k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event ≠ .access .store (flagAddr l (2 + r.val)) val := by
            intro val heq
            obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
            have h16 : j < 16 := by omega
            simp only [hj] at heq
            interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
            · obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; have := r₀.isLt; omega
            · obtain ⟨hlEq, hrEq⟩ := flagAddr_inj heq.1; exact hrl ⟨Fin.ext (by omega), hlEq.symm⟩
            · obtain ⟨_, hi⟩ := flagAddr_inj heq.1; have := r.isLt; have := r₀.isLt; omega
            · obtain ⟨hlEq, hrEq⟩ := flagAddr_inj heq.1; exact hrl ⟨Fin.ext (by omega), hlEq.symm⟩
          rw [hmemCellEq _ hno, inv.flag1Val r l]
      have hphase0Val' : ∀ r : Fin 2,
          final.count? (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 0) =
            some ((if fired' r 0 ≤ 2 then 0 else if fired' r 0 ≤ 6 then 1 else 2) +
                  (if fired' r 1 ≤ 2 then 0 else if fired' r 1 ≤ 6 then 1 else 2)) := by
        intro r
        have hcnt := count_append_event (l := k15TwoRoundLaunch w segs) (s := c.toMachine)
          (a := laneAgent r₀ l₀) (e := k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)
          (r := r) (epoch := 0) (by simp [k15TwoRoundLaunch, Launch.initialCount, phaseCounter])
        have hcntEq : final.count? (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 0) =
            ({ c.toMachine with history := c.history ++ [.issued (laneAgent r₀ l₀)
              (k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)] } : Machine).count?
              (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 0) := by
          simp [Machine.count?, Machine.trace, hhist, phaseCounter]
        rw [hcntEq, hcnt, inv.phase0Val r, Option.map_some, Option.some.injEq]
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have h16 : j < 16 := by omega
        by_cases hr : r = r₀
        · subst hr
          fin_cases l₀
          · have hinv0 : inv.fired r 0 = j := by simpa using hj
            have hf0 : fired' r 0 = j + 1 := by simp [fired', hinv0]
            have hf1 : fired' r 1 = inv.fired r 1 := by simp [fired']
            rw [hf0, hf1]; simp only [hj]; rw [hinv0]
            interval_cases j <;>
              (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, SignalOp.apply]; try omega)
          · have hinv1 : inv.fired r 1 = j := by simpa using hj
            have hf0 : fired' r 0 = inv.fired r 0 := by simp [fired']
            have hf1 : fired' r 1 = j + 1 := by simp [fired', hinv1]
            rw [hf0, hf1]; simp only [hj]; rw [hinv1]
            interval_cases j <;>
              (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, SignalOp.apply]; try omega)
        · have hneC : Counter.phase ⟨r₀.val, [0]⟩ 0 ≠ Counter.phase ⟨r.val, [0]⟩ 0 := by
            intro heq; injection heq with hcta; injection hcta with hrv; exact hr (Fin.ext hrv.symm)
          have hf0 : fired' r 0 = inv.fired r 0 := by simp [fired', hr]
          have hf1 : fired' r 1 = inv.fired r 1 := by simp [fired', hr]
          rw [hf0, hf1]; simp only [hj]
          interval_cases j <;>
            simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, hneC]
      have hphase1Val' : ∀ r : Fin 2,
          final.count? (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 1) =
            some ((if fired' r 0 ≤ 10 then 0 else if fired' r 0 ≤ 14 then 1 else 2) +
                  (if fired' r 1 ≤ 10 then 0 else if fired' r 1 ≤ 14 then 1 else 2)) := by
        intro r
        have hcnt := count_append_event (l := k15TwoRoundLaunch w segs) (s := c.toMachine)
          (a := laneAgent r₀ l₀) (e := k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)
          (r := r) (epoch := 1) (by simp [k15TwoRoundLaunch, Launch.initialCount, phaseCounter])
        have hcntEq : final.count? (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 1) =
            ({ c.toMachine with history := c.history ++ [.issued (laneAgent r₀ l₀)
              (k15TwoEm r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩)] } : Machine).count?
              (k15TwoRoundLaunch w segs).initialCount (phaseCounter r 1) := by
          simp [Machine.count?, Machine.trace, hhist, phaseCounter]
        rw [hcntEq, hcnt, inv.phase1Val r, Option.map_some, Option.some.injEq]
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have h16 : j < 16 := by omega
        by_cases hr : r = r₀
        · subst hr
          fin_cases l₀
          · have hinv0 : inv.fired r 0 = j := by simpa using hj
            have hf0 : fired' r 0 = j + 1 := by simp [fired', hinv0]
            have hf1 : fired' r 1 = inv.fired r 1 := by simp [fired']
            rw [hf0, hf1]; simp only [hj]; rw [hinv0]
            interval_cases j <;>
              (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, SignalOp.apply]; try omega)
          · have hinv1 : inv.fired r 1 = j := by simpa using hj
            have hf0 : fired' r 0 = inv.fired r 0 := by simp [fired']
            have hf1 : fired' r 1 = j + 1 := by simp [fired', hinv1]
            rw [hf0, hf1]; simp only [hj]; rw [hinv1]
            interval_cases j <;>
              (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, SignalOp.apply]; try omega)
        · have hneC : Counter.phase ⟨r₀.val, [0]⟩ 1 ≠ Counter.phase ⟨r.val, [0]⟩ 1 := by
            intro heq; injection heq with hcta; injection hcta with hrv; exact hr (Fin.ext hrv.symm)
          have hf0 : fired' r 0 = inv.fired r 0 := by simp [fired', hr]
          have hf1 : fired' r 1 = inv.fired r 1 := by simp [fired', hr]
          rw [hf0, hf1]; simp only [hj]
          interval_cases j <;>
            simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?, phaseCounter, hneC]
      refine ⟨
        { pendingEmpty := hpend.trans inv.pendingEmpty
          liveOnly := by
            intro x hx
            by_cases hxa : x = laneAgent r₀ l₀
            · exact ⟨r₀, l₀, hxa⟩
            · exact inv.liveOnly x (by simpa [Function.update_of_ne hxa] using hx)
          fired := fired'
          firedLe := fun r l => by
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩; simp [fired']; omega
            · simp [fired', hrl]; exact inv.firedLe r l
          pos := pos'
          posLt := fun r l k => by
            rw [hhistLen]
            by_cases hk : k.val < inv.fired r l
            · simp only [pos', hk, ↓reduceDIte]; exact Nat.lt_succ_of_lt (inv.posLt r l ⟨k.val, hk⟩)
            · simp only [pos', hk, ↓reduceDIte]; omega
          posMono := by
            intro r l k₁ k₂ hlt
            by_cases hk₂ : k₂.val < inv.fired r l
            · have hk₁ : k₁.val < inv.fired r l := lt_trans hlt hk₂
              simp only [pos', hk₁, hk₂, ↓reduceDIte]
              exact inv.posMono r l ⟨k₁.val, hk₁⟩ ⟨k₂.val, hk₂⟩ hlt
            · have hk₁ : k₁.val < inv.fired r l := by
                by_cases hrl : r = r₀ ∧ l = l₀
                · rcases hrl with ⟨rfl, rfl⟩; have := k₂.isLt; simp [fired'] at this; omega
                · have := k₂.isLt; simp [fired', hrl] at this; omega
              simp only [pos', hk₁, hk₂, ↓reduceDIte]
              exact inv.posLt r l ⟨k₁.val, hk₁⟩
          posIssued := by
            intro r l k
            rw [congrArg (fun hs : History => hs[pos' r l k]?) hhist]
            by_cases hk : k.val < inv.fired r l
            · simp only [pos', hk, ↓reduceDIte]
              rw [List.getElem?_append_left (inv.posLt r l ⟨k.val, hk⟩)]
              exact inv.posIssued r l ⟨k.val, hk⟩
            · have hrl : r = r₀ ∧ l = l₀ := by
                by_contra hne; have := k.isLt; simp [fired', hne] at this; omega
              rcases hrl with ⟨hr, hl⟩; subst r; subst l
              have hkEq : k.val = inv.fired r₀ l₀ := by
                have := k.isLt; simp [fired'] at this; omega
              simp only [pos', hk, ↓reduceDIte]
              rw [List.getElem?_append_right (le_refl _)]
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq]
              congr 2; exact Fin.ext hkEq.symm
          histClassify := by
            intro idx hlt x hx
            rw [hhistLen] at hlt
            rw [hhist] at hx
            by_cases hlt' : idx < c.history.length
            · rw [List.getElem?_append_left hlt'] at hx
              rcases inv.histClassify idx hlt' x hx with hseg | ⟨r', l', k', hidx, hxeq⟩
              · exact Or.inl hseg
              · have hk'Lt : k'.val < fired' r' l' := by
                  simp only [fired']; split_ifs <;> have := k'.isLt <;> omega
                exact Or.inr ⟨r', l', ⟨k'.val, hk'Lt⟩, by rw [hpos'Old r' l' k' hk'Lt]; exact hidx, hxeq⟩
            · have heq : idx = c.history.length := by omega
              subst heq
              rw [List.getElem?_append_right (le_refl _)] at hx
              simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
              subst hx
              exact Or.inr ⟨r₀, l₀, ⟨inv.fired r₀ l₀, by simp [fired']⟩, hpos'New.symm, rfl⟩
          preSegOk := by
            intro r l hne
            have hwas : c.pc (laneAgent r l) ≠ some (.ready (.pre r l)) := by
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                rw [atPC]; intro h; cases h
              · simpa [Function.update_of_ne same] using hne
            obtain ⟨idx, hlt, hsat, hlt0⟩ := inv.preSegOk r l hwas
            refine ⟨idx, by rw [hhistLen]; omega,
              hsat.snoc hsFire (by rw [hhist, List.getElem?_append_left hlt]), fun h0 => ?_⟩
            by_cases h0old : 0 < inv.fired r l
            · rw [hpos'Old r l ⟨0, h0old⟩ h0]; exact hlt0 h0old
            · have hrl : r = r₀ ∧ l = l₀ := by
                by_contra hne'; simp [fired', hne'] at h0; omega
              rcases hrl with ⟨rfl, rfl⟩
              have hf0 : inv.fired r l = 0 := by omega
              have hnew : pos' r l ⟨0, h0⟩ = c.history.length := by simpa [hf0] using hpos'New
              rw [hnew]; exact hlt
          midSegOk := by
            intro r l hcond
            by_cases hwas : 8 < inv.fired r l ∨ (inv.fired r l = 8 ∧ c.pc (laneAgent r l) ≠ some (.ready (.mid r l)))
            · obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l hwas
              refine ⟨idx, by rw [hhistLen]; omega,
                hsat.snoc hsFire (by rw [hhist, List.getElem?_append_left hlt]),
                fun h7' => ?_, fun h8' => ?_⟩
              · have h7old : 7 < inv.fired r l := by omega
                rw [hpos'Old r l ⟨7, h7old⟩ h7']; exact h7 h7old
              · by_cases h8old : 8 < inv.fired r l
                · rw [hpos'Old r l ⟨8, h8old⟩ h8']; exact h8 h8old
                · have hrl : r = r₀ ∧ l = l₀ := by
                    by_contra hne'; simp [fired', hne'] at h8'; omega
                  rcases hrl with ⟨rfl, rfl⟩
                  have hf8 : inv.fired r l = 8 := by omega
                  have hnew : pos' r l ⟨8, h8'⟩ = c.history.length := by simpa [hf8] using hpos'New
                  rw [hnew]; exact hlt
            · exfalso
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                simp only [Function.update_self] at hcond
                have hfEq : fired' r l = inv.fired r l + 1 := by simp [fired']
                rcases hcond with hgt8 | ⟨h8, hneMid⟩
                · have : inv.fired r l = 8 := by omega
                  exact hwas (Or.inr ⟨this, by rw [atPC]; intro h; cases h⟩)
                · have hf7 : inv.fired r l = 7 := by omega
                  have hr := resumes [v] rfl
                  revert hneMid hr
                  cases cont [v] with
                  | pre _ _ => exact fun _ h => False.elim h
                  | round1 _ _ _ _ _ _ => intro _ ⟨_, _, hle, _⟩; omega
                  | mid r' l' => intro hne ⟨hr, hl, _⟩; exact hne (by rw [hr, hl])
                  | round2 _ _ _ _ _ _ => intro _ ⟨_, _, hge, _⟩; omega
                  | post _ _ => intro _ ⟨_, _, h15⟩; omega
              · have hne' : ¬ (r = r₀ ∧ l = l₀) := fun ⟨hr, hl⟩ => same (by subst hr; subst hl; rfl)
                simp only [Function.update_of_ne same, fired', hne', ↓reduceIte] at hcond
                exact hwas hcond
          postSegOk := by
            intro r l hnone
            have hne : laneAgent r l ≠ laneAgent r₀ l₀ := by
              intro same; obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              simp only [Function.update_self] at hnone; cases hnone
            simp only [Function.update_of_ne hne] at hnone
            obtain ⟨idx, hlt, hsat, h15⟩ := inv.postSegOk r l hnone
            have hne' : ¬ (r = r₀ ∧ l = l₀) := fun ⟨hr, hl⟩ => hne (by subst hr; subst hl; rfl)
            refine ⟨idx, by rw [hhistLen]; omega,
              hsat.snoc hsFire (by rw [hhist, List.getElem?_append_left hlt]), fun h15' => ?_⟩
            have h15old : 15 < inv.fired r l := by simpa [fired', hne'] using h15'
            rw [hpos'Old r l ⟨15, h15old⟩ h15']; exact h15 h15old
          pcSync := by
            intro r l
            have hbg := hagree (laneAgent r l)
            by_cases same : laneAgent r l = laneAgent r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
              simp only [Function.update_self]
              have hfEq : fired' r l = inv.fired r l + 1 := by simp [fired']
              have hr := resumes [v] rfl
              revert hr
              cases cont [v] with
              | pre _ _ => exact False.elim
              | round1 _ _ _ _ _ _ =>
                  intro ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩
                  rw [hfEq]
                  exact ⟨h1, h2, by omega, by omega, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
              | mid _ _ =>
                  intro ⟨h1, h2, h7⟩
                  rw [hfEq]; exact ⟨h1, h2, by omega⟩
              | round2 _ _ _ _ _ _ =>
                  intro ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩
                  rw [hfEq]
                  exact ⟨h1, h2, by omega, by omega, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
              | post _ _ =>
                  intro ⟨h1, h2, h15⟩
                  rw [hfEq]; exact ⟨h1, h2, by omega⟩
            · simp only [Function.update_of_ne same]
              have hne' : ¬ (r = r₀ ∧ l = l₀) := fun ⟨hr, hl⟩ => same (by subst hr; subst hl; rfl)
              have hfEq : fired' r l = inv.fired r l := by simp [fired', hne']
              rw [hfEq]
              have hpc := inv.pcSync r l
              revert hpc
              rcases c.pc (laneAgent r l) with _ | st' | ⟨h', t', cont'⟩
              · exact id
              · cases st' with
                | pre _ _ => exact id
                | round1 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | mid _ _ => exact id
                | round2 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | post _ _ => exact id
              · intro ⟨hlt, hh, ht, hres⟩
                refine ⟨hlt, hh, ht, fun vs hl => ?_⟩
                have hr := hres vs hl
                revert hr
                cases cont' vs with
                | pre _ _ => exact id
                | round1 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | mid _ _ => exact id
                | round2 _ _ _ _ _ _ =>
                    exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                      ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | post _ _ => exact id
          flag0Val := hflag0Val'
          flag1Val := hflag1Val'
          phase0Val := hphase0Val'
          phase1Val := hphase1Val'
          wait0r1Order := by
            intro r l h4 t
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas4 : 4 ≤ inv.fired r l
              · obtain ⟨ht, hlt⟩ := inv.wait0r1Order r l hwas4 t
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨2, by omega⟩, hpos'Old r l ⟨3, by omega⟩]; exact hlt
              · have hf3 : inv.fired r l = 3 := by simp [fired'] at h4; omega
                have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                    ⟨laneAgent r l, .wait (phaseCounter r 0) .ge 2 (.atomic .cta .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf3] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hph := inv.phase0Val r
                rw [hread, Option.some.injEq] at hph
                have hen : 2 ≤ old := by simpa [Cmp.holds] using henabled
                have h3t : 3 ≤ inv.fired r t := by
                  by_contra hlt3; have hle2 : inv.fired r t ≤ 2 := by omega
                  fin_cases l <;> fin_cases t <;>
                    (dsimp only [Fin.zero_eta, Fin.mk_one] at *; split_ifs at hph <;> omega)
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨2, by omega⟩, show pos' r l ⟨3, by omega⟩ = c.history.length by simpa [hf3] using hpos'New]
                exact inv.posLt r t ⟨2, by omega⟩
            · have hwas4 : 4 ≤ inv.fired r l := by simpa [fired', hrl] using h4
              obtain ⟨ht, hlt⟩ := inv.wait0r1Order r l hwas4 t
              refine ⟨by by_cases hrt : r = r₀ ∧ t = l₀
                         · rcases hrt with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hrt]; omega, ?_⟩
              rw [hpos'Old r t ⟨2, by omega⟩, hpos'Old r l ⟨3, by omega⟩]; exact hlt
          wait1r1Order := by
            intro r l h8 t
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas8 : 8 ≤ inv.fired r l
              · obtain ⟨ht, hlt⟩ := inv.wait1r1Order r l hwas8 t
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨6, by omega⟩, hpos'Old r l ⟨7, by omega⟩]; exact hlt
              · have hf7 : inv.fired r l = 7 := by simp [fired'] at h8; omega
                have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                    ⟨laneAgent r l, .wait (phaseCounter r 0) .ge 4 (.atomic .cta .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf7] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hph := inv.phase0Val r
                rw [hread, Option.some.injEq] at hph
                have hen : 4 ≤ old := by simpa [Cmp.holds] using henabled
                have h7t : 7 ≤ inv.fired r t := by
                  by_contra hlt7; have hle6 : inv.fired r t ≤ 6 := by omega
                  fin_cases l <;> fin_cases t <;>
                    (dsimp only [Fin.zero_eta, Fin.mk_one] at *; split_ifs at hph <;> omega)
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨6, by omega⟩, show pos' r l ⟨7, by omega⟩ = c.history.length by simpa [hf7] using hpos'New]
                exact inv.posLt r t ⟨6, by omega⟩
            · have hwas8 : 8 ≤ inv.fired r l := by simpa [fired', hrl] using h8
              obtain ⟨ht, hlt⟩ := inv.wait1r1Order r l hwas8 t
              refine ⟨by by_cases hrt : r = r₀ ∧ t = l₀
                         · rcases hrt with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hrt]; omega, ?_⟩
              rw [hpos'Old r t ⟨6, by omega⟩, hpos'Old r l ⟨7, by omega⟩]; exact hlt
          wait0r2Order := by
            intro r l h12 t
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas12 : 12 ≤ inv.fired r l
              · obtain ⟨ht, hlt⟩ := inv.wait0r2Order r l hwas12 t
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨10, by omega⟩, hpos'Old r l ⟨11, by omega⟩]; exact hlt
              · have hf11 : inv.fired r l = 11 := by simp [fired'] at h12; omega
                have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                    ⟨laneAgent r l, .wait (phaseCounter r 1) .ge 2 (.atomic .cta .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf11] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hph := inv.phase1Val r
                rw [hread, Option.some.injEq] at hph
                have hen : 2 ≤ old := by simpa [Cmp.holds] using henabled
                have h11t : 11 ≤ inv.fired r t := by
                  by_contra hlt11; have hle10 : inv.fired r t ≤ 10 := by omega
                  fin_cases l <;> fin_cases t <;>
                    (dsimp only [Fin.zero_eta, Fin.mk_one] at *; split_ifs at hph <;> omega)
                refine ⟨by by_cases htl : t = l
                           · subst htl; simp [fired']; omega
                           · simp [fired', htl]; omega, ?_⟩
                rw [hpos'Old r t ⟨10, by omega⟩, show pos' r l ⟨11, by omega⟩ = c.history.length by simpa [hf11] using hpos'New]
                exact inv.posLt r t ⟨10, by omega⟩
            · have hwas12 : 12 ≤ inv.fired r l := by simpa [fired', hrl] using h12
              obtain ⟨ht, hlt⟩ := inv.wait0r2Order r l hwas12 t
              refine ⟨by by_cases hrt : r = r₀ ∧ t = l₀
                         · rcases hrt with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hrt]; omega, ?_⟩
              rw [hpos'Old r t ⟨10, by omega⟩, hpos'Old r l ⟨11, by omega⟩]; exact hlt
          wait1r2Order := by
            intro r l h16 t
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              have hf15 : inv.fired r l = 15 := by simp [fired'] at h16; omega
              have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                  ⟨laneAgent r l, .wait (phaseCounter r 1) .ge 4 (.atomic .cta .acquire), .noValue⟩
                  final.mem final.pending v := by
                simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf15] using hfire
              obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
              have hph := inv.phase1Val r
              rw [hread, Option.some.injEq] at hph
              have hen : 4 ≤ old := by simpa [Cmp.holds] using henabled
              have h15t : 15 ≤ inv.fired r t := by
                by_contra hlt15; have hle14 : inv.fired r t ≤ 14 := by omega
                fin_cases l <;> fin_cases t <;>
                  (dsimp only [Fin.zero_eta, Fin.mk_one] at *; split_ifs at hph <;> omega)
              refine ⟨by by_cases htl : t = l
                         · subst htl; simp [fired']; omega
                         · simp [fired', htl]; omega, ?_⟩
              rw [hpos'Old r t ⟨14, by omega⟩, show pos' r l ⟨15, by omega⟩ = c.history.length by simpa [hf15] using hpos'New]
              exact inv.posLt r t ⟨14, by omega⟩
            · have hwas16 : 16 ≤ inv.fired r l := by simpa [fired', hrl] using h16
              obtain ⟨ht, hlt⟩ := inv.wait1r2Order r l hwas16 t
              refine ⟨by by_cases hrt : r = r₀ ∧ t = l₀
                         · rcases hrt with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hrt]; omega, ?_⟩
              rw [hpos'Old r t ⟨14, by omega⟩, hpos'Old r l ⟨15, by omega⟩]; exact hlt
          ld1r1Order := by
            intro r l h6
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas6 : 6 ≤ inv.fired r l
              · obtain ⟨hst, hlt⟩ := inv.ld1r1Order r l hwas6
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨4, by omega⟩, hpos'Old r l ⟨5, by omega⟩]; exact hlt
              · have hf5 : inv.fired r l = 5 := by simp [fired'] at h6; omega
                have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                    ⟨laneAgent r l, .wait (.word (flagAddr r (2 + l.val))) .eq 1 (.atomic .sys .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf5] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hfl := inv.flag1Val l r
                have hread' : (c.mem.cell (flagAddr r (2 + l.val))).readAs .nat = some old := by
                  simpa [Machine.count?] using hread
                rw [hread', Option.some.injEq] at hfl
                have hen : old = 1 := by simpa [Cmp.holds] using henabled
                have h5lr : 5 ≤ inv.fired l r := by
                  by_contra hlt5; have hle4 : inv.fired l r ≤ 4 := by omega
                  have hlt13 : ¬ (13 ≤ inv.fired l r) := by omega
                  simp [hlt13, show ¬ (5 ≤ inv.fired l r) by omega, hen] at hfl
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨4, by omega⟩, show pos' r l ⟨5, by omega⟩ = c.history.length by simpa [hf5] using hpos'New]
                exact inv.posLt l r ⟨4, by omega⟩
            · have hwas6 : 6 ≤ inv.fired r l := by simpa [fired', hrl] using h6
              obtain ⟨hst, hlt⟩ := inv.ld1r1Order r l hwas6
              refine ⟨by by_cases hsym : l = r₀ ∧ r = l₀
                         · rcases hsym with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hsym]; omega, ?_⟩
              rw [hpos'Old l r ⟨4, by omega⟩, hpos'Old r l ⟨5, by omega⟩]; exact hlt
          ld0r2Order := by
            intro r l h10
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas10 : 10 ≤ inv.fired r l
              · obtain ⟨hst, hlt⟩ := inv.ld0r2Order r l hwas10
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨8, by omega⟩, hpos'Old r l ⟨9, by omega⟩]; exact hlt
              · have hf9 : inv.fired r l = 9 := by simp [fired'] at h10; omega
                have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                    ⟨laneAgent r l, .wait (.word (flagAddr r l.val)) .eq 2 (.atomic .sys .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf9] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hfl := inv.flag0Val l r
                have hread' : (c.mem.cell (flagAddr r l.val)).readAs .nat = some old := by
                  simpa [Machine.count?] using hread
                rw [hread', Option.some.injEq] at hfl
                have hen : old = 2 := by simpa [Cmp.holds] using henabled
                have h9lr : 9 ≤ inv.fired l r := by
                  by_contra hlt9
                  split_ifs at hfl <;> omega
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨8, by omega⟩, show pos' r l ⟨9, by omega⟩ = c.history.length by simpa [hf9] using hpos'New]
                exact inv.posLt l r ⟨8, by omega⟩
            · have hwas10 : 10 ≤ inv.fired r l := by simpa [fired', hrl] using h10
              obtain ⟨hst, hlt⟩ := inv.ld0r2Order r l hwas10
              refine ⟨by by_cases hsym : l = r₀ ∧ r = l₀
                         · rcases hsym with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hsym]; omega, ?_⟩
              rw [hpos'Old l r ⟨8, by omega⟩, hpos'Old r l ⟨9, by omega⟩]; exact hlt
          ld1r2Order := by
            intro r l h14
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hwas14 : 14 ≤ inv.fired r l
              · obtain ⟨hst, hlt⟩ := inv.ld1r2Order r l hwas14
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨12, by omega⟩, hpos'Old r l ⟨13, by omega⟩]; exact hlt
              · have hf13 : inv.fired r l = 13 := by simp [fired'] at h14; omega
                have hfire' : Fire (k15TwoRoundLaunch w segs) c.toMachine
                    ⟨laneAgent r l, .wait (.word (flagAddr r (2 + l.val))) .eq 2 (.atomic .sys .acquire), .noValue⟩
                    final.mem final.pending v := by
                  simpa [k15TwoEm, k15RoundEm, k15RoundGroups, hf13] using hfire
                obtain ⟨old, hread, henabled⟩ := fire_wait_inv hfire'
                have hfl := inv.flag1Val l r
                have hread' : (c.mem.cell (flagAddr r (2 + l.val))).readAs .nat = some old := by
                  simpa [Machine.count?] using hread
                rw [hread', Option.some.injEq] at hfl
                have hen : old = 2 := by simpa [Cmp.holds] using henabled
                have h13lr : 13 ≤ inv.fired l r := by
                  by_contra hlt13
                  split_ifs at hfl <;> omega
                refine ⟨by by_cases hsym : l = r ∧ r = l
                           · rcases hsym with ⟨rfl, -⟩; simp [fired']; omega
                           · simp [fired', hsym]; omega, ?_⟩
                rw [hpos'Old l r ⟨12, by omega⟩, show pos' r l ⟨13, by omega⟩ = c.history.length by simpa [hf13] using hpos'New]
                exact inv.posLt l r ⟨12, by omega⟩
            · have hwas14 : 14 ≤ inv.fired r l := by simpa [fired', hrl] using h14
              obtain ⟨hst, hlt⟩ := inv.ld1r2Order r l hwas14
              refine ⟨by by_cases hsym : l = r₀ ∧ r = l₀
                         · rcases hsym with ⟨rfl, rfl⟩; simp [fired']; omega
                         · simp [fired', hsym]; omega, ?_⟩
              rw [hpos'Old l r ⟨12, by omega⟩, hpos'Old r l ⟨13, by omega⟩]; exact hlt }⟩
  | @deliver pre post o =>
      rename_i outstanding _ _ _ _ _ _
      rw [inv.pendingEmpty] at outstanding
      simp at outstanding

private theorem k15Run2Inv_run {w : CellWrites} {segs : K15CallerSegments}
    {init : DistState} {sched : Schedule} {final : Config K15TwoRoundState}
    (hzero : FlagsInitZero init)
    (hrun : Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial init) sched final) :
    Nonempty (K15Run2Inv w segs init sched final) :=
  run_ind_snoc (fun s c => Nonempty (K15Run2Inv w segs init s c))
    (k15Run2Inv_initial w segs init hzero)
    (fun hpre hs hinv => k15Run2Inv_step hpre hinv hs)
    hrun

/-- Signed (K-T06 follow-up, #1208/#1259). **Two-round sequential K15/K16 barrier HB theorem (`#1208`, `#1259`).**
Under the documented `2n = 4`-word zero-initialized flag precondition
(`FlagsInitZero init`), on EVERY complete run of `k15TwoRoundLaunch w segs`
(`preSeg` → K15 round 1 (`target = 1`, epoch 0) → `midSeg` → K15 round 2
(`target = 2`, epoch 1) → `postSeg`; unconditional `SoundLaunch` proved by
`k15TwoRoundLaunch_sound`):

1. All 4 flag words on both ranks finish at `2`.
2. **History-tied round-1 and round-2 issued positions (`pos1`, `pos2`):**
   every lane's 8 round-1 events (`k15RoundEm 0 1 r l k`) and 8 round-2 events
   (`k15RoundEm 1 2 r l k`) occur in `final.history` in strict program order,
   with `pos1 r l 7 < pos2 r l 0`.
3. **Bank-1 non-overtaking across rounds:** for every `r, l : Fin 2`,
   `pos1 l r 4 < pos1 r l 5 < pos2 l r 4 < pos2 r l 5` on the actual history
   positions of the bank-1 store and acquire events.
4. **Memory-tied caller segment occurrences (`prePos`, `midPos`, `postPos`):**
   each satisfies `SegmentAt`, tying the `.segment (laneAgent r l)` footprint to
   the occurrence's actual prefix memory `cPre.mem` along `sched` (and tying
   `cPost.mem` cell-for-cell to `callerSeg.run cPre.mem`), bracketed as
   `prePos r l < pos1 r l 0`, `pos1 r l 7 < midPos r l < pos2 r l 0`, and
   `pos2 r l 7 < postPos r l`.
5. **Universal round-1 and round-2 barrier HB:** for every `r₁ t₁ r₂ t₂ : Fin 2`,
   every `p : Addr`, and every `iBefore`/`iAfter` owned by the respective lanes
   with `iBefore ≤ pos1 r₁ t₁ 2` and `pos1 r₂ t₂ 7 ≤ iAfter`,
   `HB (k15TwoRoundLaunch w segs) final.history p iBefore iAfter`, and
   analogously for round 2 with `pos2`. -/
theorem k15TwoRound_barrier_hb (w : CellWrites) (segs : K15CallerSegments)
    (init : DistState) (hzero : FlagsInitZero init)
    (sched : Schedule) (final : Config K15TwoRoundState)
    (hrun : Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin 2, ∀ k : Fin 4, (final.mem.cell (flagAddr r k.val)).readAs .nat = some 2) ∧
    ∃ (prePos midPos postPos : Fin 2 → Fin 2 → Nat)
      (pos1 pos2 : Fin 2 → Fin 2 → Fin 8 → Nat),
      (∀ r l (k : Fin 8),
        pos1 r l k < final.history.length ∧
        final.history[pos1 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l k)) ∧
        pos2 r l k < final.history.length ∧
        final.history[pos2 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 1 2 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val →
        pos1 r l k₁ < pos1 r l k₂ ∧ pos2 r l k₁ < pos2 r l k₂) ∧
      (∀ r l, pos1 r l ⟨7, by omega⟩ < pos2 r l ⟨0, by omega⟩) ∧
      (∀ r l, pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
      (∀ r l,
        prePos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunch w segs) init sched final (laneAgent r l) (segs.preSeg r l) (prePos r l) ∧
        prePos r l < pos1 r l ⟨0, by omega⟩ ∧
        midPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunch w segs) init sched final (laneAgent r l) (segs.midSeg r l) (midPos r l) ∧
        pos1 r l ⟨7, by omega⟩ < midPos r l ∧ midPos r l < pos2 r l ⟨0, by omega⟩ ∧
        postPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunch w segs) init sched final (laneAgent r l) (segs.postSeg r l) (postPos r l) ∧
        pos2 r l ⟨7, by omega⟩ < postPos r l) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin 2, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos1 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgent r₁ t₁) →
        pos1 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgent r₂ t₂) →
        HB (k15TwoRoundLaunch w segs) final.history p iBefore iAfter) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin 2, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos2 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgent r₁ t₁) →
        pos2 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgent r₂ t₂) →
        HB (k15TwoRoundLaunch w segs) final.history p iBefore iAfter) := by
  obtain ⟨inv⟩ := k15Run2Inv_run hzero hrun
  have hall16 : ∀ r l : Fin 2, inv.fired r l = 16 := by
    intro r l
    have hpc := inv.pcSync r l
    rw [hcomp.1 (laneAgent r l)] at hpc
    exact hpc
  constructor
  · intro r k
    fin_cases k
    · simpa [hall16 0 r] using inv.flag0Val 0 r
    · simpa [hall16 1 r] using inv.flag0Val 1 r
    · simpa [hall16 0 r] using inv.flag1Val 0 r
    · simpa [hall16 1 r] using inv.flag1Val 1 r
  · let pos1 : Fin 2 → Fin 2 → Fin 8 → Nat :=
      fun r l k => inv.pos r l ⟨k.val, by rw [hall16 r l]; exact Nat.lt_trans k.isLt (by omega)⟩
    let pos2 : Fin 2 → Fin 2 → Fin 8 → Nat :=
      fun r l k => inv.pos r l ⟨k.val + 8, by rw [hall16 r l]; omega⟩
    have hposIss : ∀ r l (k : Fin 8),
        pos1 r l k < final.history.length ∧
        final.history[pos1 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l k)) ∧
        pos2 r l k < final.history.length ∧
        final.history[pos2 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 1 2 r l k)) := by
      intro r l k
      refine ⟨inv.posLt r l _, ?_, inv.posLt r l _, ?_⟩
      · have h := inv.posIssued r l ⟨k.val, by rw [hall16 r l]; exact Nat.lt_trans k.isLt (by omega)⟩
        simpa [k15TwoEm, k.isLt] using h
      · have h := inv.posIssued r l ⟨k.val + 8, by rw [hall16 r l]; omega⟩
        simpa [k15TwoEm, show ¬ (k.val + 8 < 8) by omega] using h
    have hposMono : ∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val →
        pos1 r l k₁ < pos1 r l k₂ ∧ pos2 r l k₁ < pos2 r l k₂ :=
      fun r l k₁ k₂ hlt => ⟨inv.posMono r l _ _ hlt, inv.posMono r l _ _ (by dsimp; omega)⟩
    have hposCross : ∀ r l, pos1 r l ⟨7, by omega⟩ < pos2 r l ⟨0, by omega⟩ :=
      fun r l => inv.posMono r l _ _ (by dsimp; omega)
    have hpreEx : ∀ r l, ∃ idx < final.history.length,
        SegmentAt (k15TwoRoundLaunch w segs) init sched final (laneAgent r l) (segs.preSeg r l) idx ∧
        idx < pos1 r l ⟨0, by omega⟩ := by
      intro r l
      obtain ⟨idx, hlt, hsat, hlt0⟩ := inv.preSegOk r l (by rw [hcomp.1 (laneAgent r l)]; intro h; cases h)
      exact ⟨idx, hlt, hsat, hlt0 (by rw [hall16 r l]; omega)⟩
    have hmidEx : ∀ r l, ∃ idx < final.history.length,
        SegmentAt (k15TwoRoundLaunch w segs) init sched final (laneAgent r l) (segs.midSeg r l) idx ∧
        pos1 r l ⟨7, by omega⟩ < idx ∧ idx < pos2 r l ⟨0, by omega⟩ := by
      intro r l
      obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l (Or.inl (by rw [hall16 r l]; omega))
      exact ⟨idx, hlt, hsat, h7 (by rw [hall16 r l]; omega), h8 (by rw [hall16 r l]; omega)⟩
    have hpostEx : ∀ r l, ∃ idx < final.history.length,
        SegmentAt (k15TwoRoundLaunch w segs) init sched final (laneAgent r l) (segs.postSeg r l) idx ∧
        pos2 r l ⟨7, by omega⟩ < idx := by
      intro r l
      obtain ⟨idx, hlt, hsat, h15⟩ := inv.postSegOk r l (hcomp.1 (laneAgent r l))
      exact ⟨idx, hlt, hsat, h15 (by rw [hall16 r l]; omega)⟩
    let prePos : Fin 2 → Fin 2 → Nat := fun r l => (hpreEx r l).choose
    let midPos : Fin 2 → Fin 2 → Nat := fun r l => (hmidEx r l).choose
    let postPos : Fin 2 → Fin 2 → Nat := fun r l => (hpostEx r l).choose
    have hnonOver : ∀ r l : Fin 2,
        pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩ := by
      intro r l
      obtain ⟨_, h45⟩ := inv.ld1r1Order r l (by rw [hall16 r l]; omega)
      have h58 : pos1 r l ⟨5, by omega⟩ < pos2 r l ⟨0, by omega⟩ :=
        inv.posMono r l _ _ (by dsimp; omega)
      obtain ⟨_, h89⟩ := inv.ld0r2Order l r (by rw [hall16 l r]; omega)
      have h912 : inv.pos l r ⟨9, by rw [hall16 l r]; omega⟩ < pos2 l r ⟨4, by omega⟩ :=
        inv.posMono l r _ _ (by dsimp; omega)
      obtain ⟨_, h1213⟩ := inv.ld1r2Order r l (by rw [hall16 r l]; omega)
      exact ⟨h45, lt_trans h58 (lt_trans h89 h912), h1213⟩
    refine ⟨prePos, midPos, postPos, pos1, pos2, hposIss, hposMono, hposCross, hnonOver, ?_, ?_, ?_⟩
    · intro r l
      exact ⟨(hpreEx r l).choose_spec.1, (hpreEx r l).choose_spec.2.1, (hpreEx r l).choose_spec.2.2,
        (hmidEx r l).choose_spec.1, (hmidEx r l).choose_spec.2.1,
        (hmidEx r l).choose_spec.2.2.1, (hmidEx r l).choose_spec.2.2.2,
        (hpostEx r l).choose_spec.1, (hpostEx r l).choose_spec.2.1, (hpostEx r l).choose_spec.2.2⟩
    · -- Universal Round-1 HB
      intro r₁ t₁ r₂ t₂ p iBefore iAfter hiLe hiProg hjGe hjProg
      refine k15_five_hop_hb (epoch := 0) (target := 1)
        (fun r => k15TwoRoundLaunch_roster w segs r ⟨0, by omega⟩)
        (fun r => by simp [k15TwoRoundLaunch, Launch.initialCount, phaseCounter])
        pos1 (fun r l k => (hposIss r l k).1) (fun r l k₁ k₂ hlt => (hposMono r l k₁ k₂ hlt).1)
        (fun r l k => (hposIss r l k).2.1)
        ?honly1 ?hw01 ?hw11 ?hld11 ?hnow1
        r₁ t₁ r₂ t₂ hiLe hiProg hjGe hjProg
      case honly1 =>
        intro r idx hlt x hx ae hae b hb hc
        rcases inv.histClassify idx hlt x hx with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · simp [Occurrence.event?] at hae
        · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
          have hkVal : k'.val < 16 := by rw [← hall16 r' l']; exact k'.isLt
          have hkfEq : ∀ kf : Fin 16, k'.val = kf.val →
              b ∈ (k15TwoEm r' l' kf).event.bump? →
              ∃ l : Fin 2, (idx = pos1 r l ⟨2, by omega⟩ ∨ idx = pos1 r l ⟨6, by omega⟩) ∧
                ((k15TwoEm r' l' kf).actor, (k15TwoEm r' l' kf).event) =
                  (laneAgent r l, .bump ⟨phaseCounter r 0, .add, 1, .atomic .cta .release⟩) := by
            intro kf hkv hb'
            fin_cases kf
            all_goals first
              | (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?] at hb'; done)
              | (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?] at hb'
                 subst hb'
                 simp [phaseCounter] at hc
                 done)
              | (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?] at hb'
                 subst hb'
                 have hrr : r' = r := by
                   unfold phaseCounter at hc; injection hc with hcta; injection hcta with hrv; exact Fin.ext hrv
                 subst hrr
                 refine ⟨l', ?_, by simp [k15TwoEm, k15RoundEm, k15RoundGroups]⟩
                 first
                 | (left; have heqk : k' = ⟨2, by rw [hall16 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx)
                 | (right; have heqk : k' = ⟨6, by rw [hall16 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx))
          exact hkfEq ⟨k'.val, hkVal⟩ rfl hb
      case hw01 =>
        intro r l t; obtain ⟨_, hlt⟩ := inv.wait0r1Order r l (by rw [hall16 r l]; omega) t; exact hlt
      case hw11 =>
        intro r l t; obtain ⟨_, hlt⟩ := inv.wait1r1Order r l (by rw [hall16 r l]; omega) t; exact hlt
      case hld11 =>
        intro r l; obtain ⟨_, hlt⟩ := inv.ld1r1Order r l (by rw [hall16 r l]; omega); exact hlt
      case hnow1 =>
        intro ra rb m x hlo hhi hm
        have hmLt : m < final.history.length := (List.getElem?_eq_some_iff.mp hm).1
        rcases inv.histClassify m hmLt x hm with ⟨_, _, _, _, hnoF, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · exact segment_extendsRelease (hnoF rb (2 + ra.val))
        · by_cases hk8 : k'.val < 8
          · simp only [k15TwoEm, hk8, ↓reduceDIte]
            apply k15Em_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddr_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddr_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hkf : k' = ⟨4, by rw [hall16 ra rb]; omega⟩ := Fin.ext hk4
              rw [hkf] at hidx
              exact absurd hidx (Nat.ne_of_gt hlo)
          · simp only [k15TwoEm, hk8, ↓reduceDIte]
            apply k15Em_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddr_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddr_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hk4' : k'.val - 8 = 4 := hk4
              have hkf : k' = ⟨12, by rw [hall16 ra rb]; omega⟩ := Fin.ext (by dsimp; omega)
              rw [hkf] at hidx
              have hno := (hnonOver rb ra).2.1
              have hidx2 : m = pos2 ra rb ⟨4, by omega⟩ := hidx
              omega
    · -- Universal Round-2 HB
      intro r₁ t₁ r₂ t₂ p iBefore iAfter hiLe hiProg hjGe hjProg
      refine k15_five_hop_hb (epoch := 1) (target := 2)
        (fun r => k15TwoRoundLaunch_roster w segs r ⟨1, by omega⟩)
        (fun r => by simp [k15TwoRoundLaunch, Launch.initialCount, phaseCounter])
        pos2 (fun r l k => (hposIss r l k).2.2.1) (fun r l k₁ k₂ hlt => (hposMono r l k₁ k₂ hlt).2)
        (fun r l k => (hposIss r l k).2.2.2)
        ?honly2 ?hw02 ?hw12 ?hld12 ?hnow2
        r₁ t₁ r₂ t₂ hiLe hiProg hjGe hjProg
      case honly2 =>
        intro r idx hlt x hx ae hae b hb hc
        rcases inv.histClassify idx hlt x hx with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · simp [Occurrence.event?] at hae
        · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
          have hkVal : k'.val < 16 := by rw [← hall16 r' l']; exact k'.isLt
          have hkfEq : ∀ kf : Fin 16, k'.val = kf.val →
              b ∈ (k15TwoEm r' l' kf).event.bump? →
              ∃ l : Fin 2, (idx = pos2 r l ⟨2, by omega⟩ ∨ idx = pos2 r l ⟨6, by omega⟩) ∧
                ((k15TwoEm r' l' kf).actor, (k15TwoEm r' l' kf).event) =
                  (laneAgent r l, .bump ⟨phaseCounter r 1, .add, 1, .atomic .cta .release⟩) := by
            intro kf hkv hb'
            fin_cases kf
            all_goals first
              | (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?] at hb'; done)
              | (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?] at hb'
                 subst hb'
                 simp [phaseCounter] at hc
                 done)
              | (simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.bump?] at hb'
                 subst hb'
                 have hrr : r' = r := by
                   unfold phaseCounter at hc; injection hc with hcta; injection hcta with hrv; exact Fin.ext hrv
                 subst hrr
                 refine ⟨l', ?_, by simp [k15TwoEm, k15RoundEm, k15RoundGroups]⟩
                 first
                 | (left; have heqk : k' = ⟨10, by rw [hall16 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx)
                 | (right; have heqk : k' = ⟨14, by rw [hall16 r' l']; omega⟩ := Fin.ext hkv; rw [heqk] at hidx; exact hidx))
          exact hkfEq ⟨k'.val, hkVal⟩ rfl hb
      case hw02 =>
        intro r l t; obtain ⟨_, hlt⟩ := inv.wait0r2Order r l (by rw [hall16 r l]; omega) t; exact hlt
      case hw12 =>
        intro r l t; obtain ⟨_, hlt⟩ := inv.wait1r2Order r l (by rw [hall16 r l]) t; exact hlt
      case hld12 =>
        intro r l; obtain ⟨_, hlt⟩ := inv.ld1r2Order r l (by rw [hall16 r l]; omega); exact hlt
      case hnow2 =>
        intro ra rb m x hlo hhi hm
        have hmLt : m < final.history.length := (List.getElem?_eq_some_iff.mp hm).1
        rcases inv.histClassify m hmLt x hm with ⟨_, _, _, _, hnoF, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · exact segment_extendsRelease (hnoF rb (2 + ra.val))
        · by_cases hk8 : k'.val < 8
          · simp only [k15TwoEm, hk8, ↓reduceDIte]
            apply k15Em_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddr_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddr_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hkf : k' = ⟨4, by rw [hall16 ra rb]; omega⟩ := Fin.ext hk4
              rw [hkf] at hidx
              have hlt412 : pos1 ra rb ⟨4, by omega⟩ < pos2 ra rb ⟨4, by omega⟩ :=
                inv.posMono ra rb _ _ (by dsimp; omega)
              dsimp only [pos1, pos2] at hlt412 hlo ⊢
              omega
          · simp only [k15TwoEm, hk8, ↓reduceDIte]
            apply k15Em_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddr_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddr_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hk4' : k'.val - 8 = 4 := hk4
              have hkf : k' = ⟨12, by rw [hall16 ra rb]; omega⟩ := Fin.ext (by dsimp; omega)
              rw [hkf] at hidx
              exact absurd hidx (Nat.ne_of_gt hlo)

/-! ## Part 3: Unconditional `SoundLaunch` for `k15TwoRoundLaunch` (`#1259`) -/

private theorem setView_setView {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
    DistState.setView_eq_setSubView, setSubView_write ha, setSubView_write ha, setSubView_write ha]
  cases σ with
  | mk nr cell ctx =>
      unfold write
      dsimp only
      congr 1
      · funext p
        by_cases hp : ViewName.Visible a p <;> simp [hp]
      · funext t
        by_cases ht : t = a
        · subst ht; simp [Function.update]
        · simp [Function.update, ht]

private theorem emptySeg_footprintSound (a : Agent) : (emptySeg a).FootprintSound where
  frame _ _ hrun := nomatch hrun
  confined _ _ hrun := nomatch hrun
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ hrun => nomatch hrun⟩

private theorem agentProgramLocal_segment_reads_empty (r l : Fin 2) {c : Cursor}
    (hrf : c.ReadFree) (σ : DistState) :
    ((agentProgramLocal (k15LaneArgs r l)).segment c).reads σ = ∅ := by
  have hent : enterDist (k15LaneArgs r l) c σ = some σ := by simp [enterDist, hrf.1]
  dsimp only [agentProgramLocal]
  rw [hent]
  cases hprep : prepareLocal (k15LaneArgs r l) c σ with
  | none => rfl
  | some prep =>
      have hp : c.prepare (k15LaneArgs r l) (σ.view (laneAgent r l)) = some prep := hprep
      have hreads := (Cursor.prepare_readFree hrf hp).1 (σ.view (laneAgent r l))
      ext p
      simp [Segment.ofStmts, k15LaneArgs, hreads]

private theorem k15Start_entry_writes_empty (r l : Fin 2) {target : Nat}
    (ht : target = 1 ∨ target = 2) (σ : DistState) :
    ((agentProgramLocal (k15LaneArgs r l)).segment (k15Body "flag" r.val r.val 2 target).start).writes σ = ∅ := by
  have hrf : (k15Body "flag" r.val r.val 2 target).start.ReadFree := by
    rcases ht with rfl | rfl
    · exact Body.start_readFree (k15Body_readFree r)
    · exact Body.start_readFree (k15Body2_readFree r)
  have hcuts : cuts (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start (σ.view (laneAgent r l)) 8 =
      some (k15RoundGroups 0 target r l) ∧
      cutsAssignOnly (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 target).start (σ.view (laneAgent r l)) 8 =
      some Bool.true := by
    rcases ht with rfl | rfl
    · exact k15Cuts_any_state_target1 r l _
    · exact k15Cuts_any_state_target2 r l _
  have hcons : k15RoundGroups 0 target r l =
      (k15RoundEm 0 target r l ⟨0, by omega⟩, []) :: (k15RoundGroups 0 target r l).drop 1 := rfl
  rw [hcons] at hcuts
  exact (agentProgramLocal_step_of_cuts hrf (BlockState.AgreeOn.refl _ _) hcuts.1 hcuts.2).1

/-- Composing a `FootprintSound` caller segment `s1` with a `FootprintSound`
memory-free (register-only) entry segment `s2` on the same thread agent is
`FootprintSound` with `s1`'s exact `(reads, writes)` footprint. -/
private theorem seqCallerAndEntry_footprintSound {s1 s2 : Segment} {c : Cta}
    (hs1 : s1.FootprintSound) (hs2 : s2.FootprintSound)
    (hagent : s2.agent = s1.agent) (hcta : s1.agent.cta? = some c)
    (hreads2 : ∀ σ, s2.reads σ = ∅) (hwrites2 : ∀ σ, s2.writes σ = ∅) :
    (seqCallerAndEntry s1 s2).FootprintSound where
  frame σ σ' hrun p hp := by
    obtain ⟨σ₁, h1, h2⟩ := Option.bind_eq_some_iff.mp hrun
    exact (hs2.frame σ₁ σ' h2 p (by rw [hwrites2]; simp)).trans (hs1.frame σ σ₁ h1 p hp)
  confined σ σ' hrun := by
    obtain ⟨σ₁, h1, h2⟩ := Option.bind_eq_some_iff.mp hrun
    obtain ⟨⟨b₁, hb₁⟩, hloc₁⟩ := hs1.confined σ σ₁ h1
    obtain ⟨⟨b₂, hb₂⟩, hloc₂⟩ := hs2.confined σ₁ σ' h2
    rw [hagent] at hb₂ hloc₂
    exact ⟨⟨b₂, by dsimp only [seqCallerAndEntry]; rw [hb₂, hb₁, setView_setView hcta]⟩,
      fun a h1a h2a => sameLocal_trans (hloc₁ a h1a h2a) (hloc₂ a h1a h2a)⟩
  reads_determine σ₁ σ₂ hagr hloc := by
    obtain ⟨hr1, hw1, hrun1⟩ := hs1.reads_determine σ₁ σ₂ hagr hloc
    refine ⟨hr1, hw1, fun σ₁' hbind => ?_⟩
    obtain ⟨τ₁, ht1, ht1'⟩ := Option.bind_eq_some_iff.mp hbind
    obtain ⟨τ₂, ht2, hagrτ, hlocτ⟩ := hrun1 τ₁ ht1
    obtain ⟨_, _, hrun2⟩ := hs2.reads_determine τ₁ τ₂
      (fun p hp => by rw [hreads2] at hp; exact False.elim hp)
      (by rw [hagent]; exact hlocτ)
    obtain ⟨σ₂', ht2', _, hloc'⟩ := hrun2 σ₁' ht1'
    refine ⟨σ₂', by simp [seqCallerAndEntry, ht2, ht2'], ?_,
      by dsimp only [seqCallerAndEntry]; rw [← hagent]; exact hloc'⟩
    intro p hp
    rw [hs2.frame τ₁ σ₁' ht1' p (by rw [hwrites2]; simp),
        hs2.frame τ₂ σ₂' ht2' p (by rw [hwrites2]; simp)]
    exact hagrτ p hp

private theorem qualifyPhaseEmission_casGroup (epoch : Nat) {h : Emission} {t : List Emission}
    (hcas : CASGroup h t) :
    CASGroup (qualifyPhaseEmission epoch h) (t.map (qualifyPhaseEmission epoch)) := by
  rcases hcas with rfl | ⟨a, p, expected, next, scope, rOrd, wOrd, rfl, rfl, hr, hw⟩
  · exact .inl rfl
  · exact .inr ⟨a, p, expected, next, scope, rOrd, wOrd, rfl, rfl, hr, hw⟩

theorem k15TwoRoundLaunch_localNext (w : CellWrites) (segs : K15CallerSegments) :
    ∀ a, ((k15TwoRoundLaunch w segs).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  cases a with
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => rfl
          | cons p ps =>
              cases p with
              | zero =>
                  cases ps with
                  | nil =>
                      cases g with
                      | zero =>
                          dsimp only [k15TwoRoundLaunch, k15TwoRoundProgram] at hlocal ⊢
                          split
                          · rename_i h
                            simp only [dif_pos h] at hlocal
                            let r : Fin 2 := ⟨rv, h.1⟩
                            let l : Fin 2 := ⟨lv, h.2⟩
                            cases pc with
                            | pre _ _ =>
                                dsimp only [seqCallerAndEntry] at hlocal
                                rw [segs.preAgent r l] at hlocal
                                have hcongr := agentProgramLocal_next_congr_of_readFree
                                  (k15LaneArgs_byteRangeRespects r l)
                                  (Body.start_readFree (k15Body_readFree r)) hlocal
                                dsimp only
                                split
                                · rename_i hn1
                                  split
                                  · rfl
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                · rename_i h1 t1 k1 hn1
                                  split
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                  · rename_i h2 t2 k2 hn2
                                    rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                    obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl
                            | round1 r' l' rem cur hrf hvw =>
                                dsimp only at hlocal ⊢
                                by_cases hrl : r' = r ∧ l' = l
                                · rw [dif_pos hrl, dif_pos hrl]
                                  have hcongr := agentProgramLocal_next_congr_of_readFree
                                    (k15LaneArgs_byteRangeRespects r l) hrf hlocal
                                  by_cases hrem : rem ≤ 1 <;> (
                                    simp only [hrem, ↓reduceIte]
                                    split
                                    · rename_i hn1
                                      split
                                      · rfl
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                    · rename_i h1 t1 k1 hn1
                                      split
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                      · rename_i h2 t2 k2 hn2
                                        rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                        obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl)
                                · rw [dif_neg hrl, dif_neg hrl]
                            | mid _ _ =>
                                dsimp only [seqCallerAndEntry] at hlocal
                                rw [segs.midAgent r l] at hlocal
                                have hcongr := agentProgramLocal_next_congr_of_readFree
                                  (k15LaneArgs_byteRangeRespects r l)
                                  (Body.start_readFree (k15Body2_readFree r)) hlocal
                                dsimp only
                                split
                                · rename_i hn1
                                  split
                                  · rfl
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                · rename_i h1 t1 k1 hn1
                                  split
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                  · rename_i h2 t2 k2 hn2
                                    rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                    obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl
                            | round2 r' l' rem cur hrf hvw =>
                                dsimp only at hlocal ⊢
                                by_cases hrl : r' = r ∧ l' = l
                                · rw [dif_pos hrl, dif_pos hrl]
                                  have hcongr := agentProgramLocal_next_congr_of_readFree
                                    (k15LaneArgs_byteRangeRespects r l) hrf hlocal
                                  by_cases hrem : rem ≤ 1 <;> (
                                    simp only [hrem, ↓reduceIte]
                                    split
                                    · rename_i hn1
                                      split
                                      · rfl
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                    · rename_i h1 t1 k1 hn1
                                      split
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                      · rename_i h2 t2 k2 hn2
                                        rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                        obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl)
                                · rw [dif_neg hrl, dif_neg hrl]
                            | post _ _ => rfl
                          · rfl
                      | succ _ => rfl
                  | cons _ _ => rfl
              | succ _ => rfl
  | rank _ | cta _ | group _ _ => rfl

theorem k15TwoRoundLaunch_footprints (w : CellWrites) (segs : K15CallerSegments) :
    ∀ a pc, (((k15TwoRoundLaunch w segs).program a).segment pc).FootprintSound := by
  intro a pc
  cases a with
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => exact emptySeg_footprintSound _
          | cons p ps =>
              cases p with
              | zero =>
                  cases ps with
                  | nil =>
                      cases g with
                      | zero =>
                          dsimp only [k15TwoRoundLaunch, k15TwoRoundProgram]
                          split
                          · rename_i h
                            let r : Fin 2 := ⟨rv, h.1⟩
                            let l : Fin 2 := ⟨lv, h.2⟩
                            cases pc with
                            | pre _ _ =>
                                exact seqCallerAndEntry_footprintSound (c := ⟨r.val, [0]⟩)
                                  (segs.preSound r l)
                                  (agentProgramLocal_segment_footprintSound_of_readFree
                                    (c := ⟨r.val, [0]⟩) rfl (k15LaneArgs_byteRangeRespects r l)
                                    (Body.start_readFree (k15Body_readFree r)))
                                  (by rw [segs.preAgent r l]; rfl)
                                  (by rw [segs.preAgent r l]; rfl)
                                  (agentProgramLocal_segment_reads_empty r l
                                    (Body.start_readFree (k15Body_readFree r)))
                                  (k15Start_entry_writes_empty r l (Or.inl rfl))
                            | round1 _ _ _ cur hrf _ =>
                                exact agentProgramLocal_segment_footprintSound_of_readFree
                                  (c := ⟨r.val, [0]⟩) rfl (k15LaneArgs_byteRangeRespects r l) hrf
                            | mid _ _ =>
                                exact seqCallerAndEntry_footprintSound (c := ⟨r.val, [0]⟩)
                                  (segs.midSound r l)
                                  (agentProgramLocal_segment_footprintSound_of_readFree
                                    (c := ⟨r.val, [0]⟩) rfl (k15LaneArgs_byteRangeRespects r l)
                                    (Body.start_readFree (k15Body2_readFree r)))
                                  (by rw [segs.midAgent r l]; rfl)
                                  (by rw [segs.midAgent r l]; rfl)
                                  (agentProgramLocal_segment_reads_empty r l
                                    (Body.start_readFree (k15Body2_readFree r)))
                                  (k15Start_entry_writes_empty r l (Or.inr rfl))
                            | round2 _ _ _ cur hrf _ =>
                                exact agentProgramLocal_segment_footprintSound_of_readFree
                                  (c := ⟨r.val, [0]⟩) rfl (k15LaneArgs_byteRangeRespects r l) hrf
                            | post _ _ => exact segs.postSound r l
                          · exact emptySeg_footprintSound _
                      | succ _ => exact emptySeg_footprintSound _
                  | cons _ _ => exact emptySeg_footprintSound _
              | succ _ => exact emptySeg_footprintSound _
  | rank _ | cta _ | group _ _ => exact emptySeg_footprintSound _

theorem k15TwoRoundLaunch_pidLength (w : CellWrites) (segs : K15CallerSegments) :
    ∀ a c, ((k15TwoRoundLaunch w segs).start a).isSome → a.cta? = some c →
      c.pid.length = (k15TwoRoundLaunch w segs).gridRank c.rank := by
  intro a c hstart hcta
  cases a with
  | thread c' g lv =>
      cases c' with
      | mk rv pid =>
          cases pid with
          | nil => simp [k15TwoRoundLaunch] at hstart
          | cons p ps =>
              cases p with
              | zero =>
                  cases ps with
                  | nil =>
                      cases g with
                      | zero =>
                          simp only [Agent.cta?, Option.some.injEq] at hcta
                          subst hcta; rfl
                      | succ _ => simp [k15TwoRoundLaunch] at hstart
                  | cons _ _ => simp [k15TwoRoundLaunch] at hstart
              | succ _ => simp [k15TwoRoundLaunch] at hstart
  | rank _ | cta _ | group _ _ => simp [k15TwoRoundLaunch] at hstart

theorem k15TwoRoundLaunch_groups (w : CellWrites) (segs : K15CallerSegments) :
    ∀ a pc s h t k, ((k15TwoRoundLaunch w segs).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k hnext
  cases a with
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => cases hnext
          | cons p ps =>
              cases p with
              | zero =>
                  cases ps with
                  | nil =>
                      cases g with
                      | zero =>
                          dsimp only [k15TwoRoundLaunch, k15TwoRoundProgram] at hnext
                          split at hnext
                          · rename_i hrl0
                            let r : Fin 2 := ⟨rv, hrl0.1⟩
                            let l : Fin 2 := ⟨lv, hrl0.2⟩
                            cases pc with
                            | pre _ _ =>
                                dsimp only at hnext
                                split at hnext
                                · cases hnext
                                · rename_i hd tl k' hn
                                  cases hnext
                                  obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                    (Body.start_validWork _ (k15Body_atomicCasModes r)) hn
                                  exact ⟨hcas, hwithin⟩
                            | round1 r' l' rem cur hrf hvw =>
                                dsimp only at hnext
                                split at hnext
                                · rename_i hrl
                                  split at hnext
                                  · cases hnext
                                  · rename_i hd tl k' hn
                                    cases hnext
                                    obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                      (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn
                                    exact ⟨hcas, hwithin⟩
                                · cases hnext
                            | mid _ _ =>
                                dsimp only at hnext
                                split at hnext
                                · cases hnext
                                · rename_i hd tl k' hn
                                  cases hnext
                                  obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                    (Body.start_validWork _ (k15Body2_atomicCasModes r)) hn
                                  refine ⟨qualifyPhaseEmission_casGroup 1 hcas, fun x hx => ?_⟩
                                  rcases List.mem_cons.mp hx with rfl | hx
                                  · exact hwithin hd (List.mem_cons_self ..)
                                  · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
                                    exact hwithin y (List.mem_cons_of_mem _ hy)
                            | round2 r' l' rem cur hrf hvw =>
                                dsimp only at hnext
                                split at hnext
                                · rename_i hrl
                                  split at hnext
                                  · cases hnext
                                  · rename_i hd tl k' hn
                                    cases hnext
                                    obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                      (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn
                                    refine ⟨qualifyPhaseEmission_casGroup 1 hcas, fun x hx => ?_⟩
                                    rcases List.mem_cons.mp hx with rfl | hx
                                    · exact hwithin hd (List.mem_cons_self ..)
                                    · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
                                      exact hwithin y (List.mem_cons_of_mem _ hy)
                                · cases hnext
                            | post _ _ => cases hnext
                          · cases hnext
                      | succ _ => cases hnext
                  | cons _ _ => cases hnext
              | succ _ => cases hnext
  | rank _ | cta _ | group _ _ => cases hnext

private def K15TwoOwnerInv (c : Config K15TwoRoundState) : Prop :=
  (∀ a, (c.pc a).isSome → ∃ r l : Fin 2, a = laneAgent r l) ∧
  (∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a)

private theorem k15TwoRoundLaunch_start_lanes (w : CellWrites) (segs : K15CallerSegments) :
    ∀ a, ((k15TwoRoundLaunch w segs).start a).isSome → ∃ r l : Fin 2, a = laneAgent r l := by
  intro a ha
  cases a with
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => simp [k15TwoRoundLaunch] at ha
          | cons p ps =>
              cases p with
              | zero =>
                  cases ps with
                  | nil =>
                      cases g with
                      | zero =>
                          dsimp only [k15TwoRoundLaunch] at ha
                          split at ha
                          · rename_i h; exact ⟨⟨rv, h.1⟩, ⟨lv, h.2⟩, rfl⟩
                          · cases ha
                      | succ _ => simp [k15TwoRoundLaunch] at ha
                  | cons _ _ => simp [k15TwoRoundLaunch] at ha
              | succ _ => simp [k15TwoRoundLaunch] at ha
  | rank _ | cta _ | group _ _ => simp [k15TwoRoundLaunch] at ha

private theorem k15TwoOwnerInv_initial (w : CellWrites) (segs : K15CallerSegments) (s : DistState) :
    K15TwoOwnerInv ((k15TwoRoundLaunch w segs).initial s) :=
  ⟨fun a ha => k15TwoRoundLaunch_start_lanes w segs a (by simpa [Launch.initial] using ha),
   fun _ hx => nomatch hx⟩

private theorem fireGroup_owner_two {w : CellWrites} {segs : K15CallerSegments}
    {a : Agent} {m final : Machine} {es : List Emission} {vals : List (Option MemCell)}
    (hthread : ∃ c g t, a = .thread c g t)
    (howned : ∀ x ∈ es, x.actor.within a)
    (hhist : ∀ x ∈ m.history, ∀ b, x.program? = some b → x.owner = b)
    (hfg : FireGroup (k15TwoRoundLaunch w segs) a m es final vals) :
    ∀ x ∈ final.history, ∀ b, x.program? = some b → x.owner = b := by
  induction hfg with
  | nil _ => exact hhist
  | @cons s x mem pending v xs final vs _ _ _ _ _ ih =>
      apply ih (fun y hy => howned y (List.mem_cons_of_mem _ hy))
      intro occ hocc b hb
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact hhist occ hpre b hb
      · simp only [List.mem_singleton] at hnew
        subst hnew
        simp only [Occurrence.program?, Option.some.injEq] at hb
        subst hb
        obtain ⟨c, g, t, rfl⟩ := hthread
        exact howned x (List.mem_cons_self ..)

private theorem k15TwoOwnerInv_step {w : CellWrites} {segs : K15CallerSegments}
    {c c' : Config K15TwoRoundState} {ch : Choice}
    (hinv : K15TwoOwnerInv c) (hs : step (k15TwoRoundLaunch w segs) c ch c') :
    K15TwoOwnerInv c' := by
  obtain ⟨hdom, hhist⟩ := hinv
  cases hs with
  | @segment a _ _ _ atPC _ _ _ _ =>
      obtain ⟨r, l, rfl⟩ := hdom a (by simp [atPC])
      refine ⟨fun b hb => ?_, fun occ hocc b hb => ?_⟩
      · by_cases hba : b = laneAgent r l
        · exact ⟨r, l, hba⟩
        · exact hdom b (by simpa [Function.update_of_ne hba] using hb)
      · rcases List.mem_append.mp hocc with hpre | hnew
        · exact hhist occ hpre b hb
        · simp only [List.mem_singleton] at hnew; subst hnew
          simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb; rfl
  | @fire a _ _ _ _ _ atPC howned hfg =>
      obtain ⟨r, l, rfl⟩ := hdom a (by simp [atPC])
      refine ⟨fun b hb => ?_, fireGroup_owner_two ⟨⟨r.val, [0]⟩, 0, l.val, rfl⟩ howned hhist hfg⟩
      by_cases hba : b = laneAgent r l
      · exact ⟨r, l, hba⟩
      · exact hdom b (by simpa [Function.update_of_ne hba] using hb)
  | deliver _ _ _ _ _ _ _ =>
      refine ⟨hdom, fun occ hocc b hb => ?_⟩
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact hhist occ hpre b hb
      · simp only [List.mem_singleton] at hnew; subst hnew; cases hb

theorem k15TwoRoundLaunch_run_owner (w : CellWrites) (segs : K15CallerSegments)
    {s : DistState} {sched : Schedule} {f : Config K15TwoRoundState}
    (hrun : Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial s) sched f) :
    ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a := by
  have go : ∀ {c d : Config K15TwoRoundState} {cs},
      Run (k15TwoRoundLaunch w segs) c cs d → K15TwoOwnerInv c → K15TwoOwnerInv d := by
    intro c d cs hr
    induction hr with
    | nil => exact id
    | cons hs _ ih => exact fun hi => ih (k15TwoOwnerInv_step hi hs)
  exact (go hrun (k15TwoOwnerInv_initial w segs s)).2

theorem k15TwoRoundLaunch_nestedPath (w : CellWrites) (segs : K15CallerSegments) :
    ∀ s sched f, Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f hrun x hx y hy a px py
  have hx' := k15TwoRoundLaunch_run_owner w segs hrun x hx a px
  have hy' := k15TwoRoundLaunch_run_owner w segs hrun y hy a py
  left
  rw [hx', hy']
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem k15TwoRoundLaunch_uniqueThreadPath (w : CellWrites) (segs : K15CallerSegments) :
    ∀ s sched f, Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f hrun x hx y hy c g t ox oy a b px py
  have hx' := k15TwoRoundLaunch_run_owner w segs hrun x hx a px
  have hy' := k15TwoRoundLaunch_run_owner w segs hrun y hy b py
  exact hx'.symm.trans (ox.trans (oy.symm.trans hy'))

/-! ### `rosters` (#818 B) for `k15TwoRoundLaunch` from any initial `DistState` -/

private def k15TwoExpected (r l : Fin 2) : List (Emission × List Emission) :=
  k15RoundGroups 0 1 r l ++ k15RoundGroups 1 2 r l

private def k15TwoGroupEntries (gs : List (Emission × List Emission)) : VeriTile.Dist.Trace :=
  gs.flatMap fun g => (g.1 :: g.2).map fun x => (x.actor, x.event)

private theorem k15TwoExpected_getElem? (r l : Fin 2) (j : Nat) (hj : j < 16) :
    (k15TwoExpected r l)[j]? = some (k15TwoEm r l ⟨j, hj⟩, []) := by
  interval_cases j <;> rfl

private theorem k15TwoExpected_emission {r l : Fin 2} {g : Emission × List Emission}
    (hg : g ∈ k15TwoExpected r l) :
    ∀ x ∈ g.1 :: g.2, x.actor = laneAgent r l ∧ ∀ t, x.event ≠ .initiate t := by
  simp only [k15TwoExpected, k15RoundGroups, List.cons_append, List.nil_append,
    List.mem_cons, List.mem_nil_iff, or_false] at hg
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp

private theorem k15TwoExpected_discipline (w : CellWrites) (segs : K15CallerSegments) (r l : Fin 2) :
    RosterDiscipline (k15TwoRoundLaunch w segs) (k15TwoGroupEntries (k15TwoExpected r l)) := by
  have roster0 := k15TwoRoundLaunch_roster w segs r ⟨0, by omega⟩
  have roster1 := k15TwoRoundLaunch_roster w segs r ⟨1, by omega⟩
  have mem : laneAgent r l ∈ [laneAgent r 0, laneAgent r 1] := by fin_cases l <;> simp
  have nodup : [laneAgent r 0, laneAgent r 1].Nodup := by simp [laneAgent]
  refine RosterDiscipline.of_entries fun i hi c barrier => ?_
  simp only [k15TwoGroupEntries, k15TwoExpected, k15RoundGroups, List.flatMap_cons, List.flatMap_nil,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.append_nil,
    List.length_cons, List.length_nil] at hi ⊢
  interval_cases i <;>
    simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons,
      List.take_zero] <;>
    refine ⟨fun b hb hc => ?_, fun cmp n m ms hw hr => ?_⟩
  all_goals first
    | (simp only [Event.bump?, reduceCtorEq] at hb; done)
    | (simp only [Event.wait.injEq, reduceCtorEq] at hw; done)
    | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
       simp [Counter.IsBarrier] at barrier; done)
    | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, -⟩ := hw
       simp [Counter.IsBarrier] at barrier; done)
    | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
       first
       | (refine ⟨_, _, roster0, nodup, rfl, mem, rfl, ?_⟩
          first
          | (left; simp [Trace.arrivals, Event.bump?, phaseCounter]; done)
          | (right; exact ⟨.atomic .cta .acquire, by simp [Trace.arrivals, Event.bump?, phaseCounter]⟩))
       | (refine ⟨_, _, roster1, nodup, rfl, mem, rfl, ?_⟩
          first
          | (left; simp [Trace.arrivals, Event.bump?, phaseCounter]; done)
          | (right; exact ⟨.atomic .cta .acquire, by simp [Trace.arrivals, Event.bump?, phaseCounter]⟩)))
    | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
       first
       | (rw [roster0, Option.some.injEq] at hr; subst hr
          refine ⟨mem, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?, phaseCounter])
       | (rw [roster1, Option.some.injEq] at hr; subst hr
          refine ⟨mem, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?, phaseCounter]))

/-- Per-lane roster invariant for `k15TwoRoundLaunch w segs` from ANY initial `DistState`. -/
private def K15TwoLaneRosterInv (r l : Fin 2) (c : Config K15TwoRoundState) : Prop :=
  ∃ j, j ≤ 16 ∧
    c.trace.filter (fun y => decide (y.1 = laneAgent r l)) =
      k15TwoGroupEntries ((k15TwoExpected r l).take j) ∧
    match c.pc (laneAgent r l) with
    | none => j = 16
    | some (.ready (.pre r' l')) => r' = r ∧ l' = l ∧ j = 0
    | some (.ready (.round1 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 1 ≤ j ∧ j ≤ 7 ∧ rem = 8 - j ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
          cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 1 r l).drop j) ∧
          cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
    | some (.ready (.mid r' l')) => r' = r ∧ l' = l ∧ j = 8
    | some (.ready (.round2 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 9 ≤ j ∧ j ≤ 15 ∧ rem = 16 - j ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
          cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 2 r l).drop (j - 8)) ∧
          cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
    | some (.ready (.post r' l')) => r' = r ∧ l' = l ∧ j = 16
    | some (.waiting h t cont) =>
        ∃ hlt : j < 16, h = k15TwoEm r l ⟨j, hlt⟩ ∧ t = [] ∧
        ∀ vs : List (Option MemCell), vs.length = 1 →
          match cont vs with
          | .pre _ _ => False
          | .round1 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ j ≤ 6 ∧ rem = 8 - (j + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
                cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 1 r l).drop (j + 1)) ∧
                cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
          | .mid r' l' => r' = r ∧ l' = l ∧ j = 7
          | .round2 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ 8 ≤ j ∧ j ≤ 14 ∧ rem = 16 - (j + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgent r l)) ∧
                cuts (k15LaneArgs r l) cur s₀ n = some ((k15RoundGroups 0 2 r l).drop (j + 1 - 8)) ∧
                cutsAssignOnly (k15LaneArgs r l) cur s₀ n = some Bool.true
          | .post r' l' => r' = r ∧ l' = l ∧ j = 15

private def K15TwoRosterInv (c : Config K15TwoRoundState) : Prop :=
  c.pending = [] ∧
  (∀ x, (c.pc x).isSome → ∃ r l : Fin 2, x = laneAgent r l) ∧
  (∀ y ∈ c.trace, ∃ r l : Fin 2, y.1 = laneAgent r l) ∧
  ∀ r l : Fin 2, K15TwoLaneRosterInv r l c

private theorem K15TwoLaneRosterInv.frame {r l : Fin 2} {c c' : Config K15TwoRoundState}
    (inv : K15TwoLaneRosterInv r l c)
    (hpc : c'.pc (laneAgent r l) = c.pc (laneAgent r l))
    (htr : c'.trace.filter (fun y => decide (y.1 = laneAgent r l)) =
      c.trace.filter (fun y => decide (y.1 = laneAgent r l)))
    (hbg : BlockAgree ∅ (c.mem.view (laneAgent r l)) (c'.mem.view (laneAgent r l))) :
    K15TwoLaneRosterInv r l c' := by
  obtain ⟨j, hjLe, hjTr, hjPc⟩ := inv
  refine ⟨j, hjLe, htr.trans hjTr, ?_⟩
  rw [hpc]
  revert hjPc
  rcases c.pc (laneAgent r l) with _ | st' | ⟨h', t', cont'⟩
  · exact id
  · cases st' with
    | pre _ _ => exact id
    | round1 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | mid _ _ => exact id
    | round2 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | post _ _ => exact id
  · intro ⟨hlt, hh, ht, hres⟩
    refine ⟨hlt, hh, ht, fun vs hl => ?_⟩
    have hr := hres vs hl
    revert hr
    cases cont' vs with
    | pre _ _ => exact id
    | round1 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | mid _ _ => exact id
    | round2 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | post _ _ => exact id

private theorem k15TwoRosterInv_initial (w : CellWrites) (segs : K15CallerSegments) (σ : DistState) :
    K15TwoRosterInv ((k15TwoRoundLaunch w segs).initial σ) := by
  refine ⟨rfl, fun x hx => k15TwoRoundLaunch_start_lanes w segs x (by simpa [Launch.initial] using hx),
    fun y hy => by simp [Launch.initial, Machine.trace] at hy, fun r l => ⟨0, by omega, ?_, ?_⟩⟩
  · simp [Launch.initial, Machine.trace, k15TwoGroupEntries]
  · have hst : ((k15TwoRoundLaunch w segs).initial σ).pc (laneAgent r l) = some (.ready (.pre r l)) := by
      fin_cases r <;> fin_cases l <;> rfl
    rw [hst]; exact ⟨rfl, rfl, rfl⟩

private theorem k15TwoRosterInv_step {w : CellWrites} {segs : K15CallerSegments}
    {c c' : Config K15TwoRoundState} {ch : Choice}
    (inv : K15TwoRosterInv c) (move : step (k15TwoRoundLaunch w segs) c ch c') :
    K15TwoRosterInv c' := by
  obtain ⟨pend, live, actors, lanes⟩ := inv
  cases move with
  | @segment a st seg mem atPC code owner _ success =>
      obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
      refine ⟨pend, fun x hx => ?_,
        fun y hy => actors y (by simpa [Machine.trace, Occurrence.event?] using hy), fun r l => ?_⟩
      · by_cases hxa : x = laneAgent r₀ l₀
        · exact ⟨r₀, l₀, hxa⟩
        · exact live x (by simpa [Function.update_of_ne hxa] using hx)
      by_cases same : laneAgent r l = laneAgent r₀ l₀
      · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
        obtain ⟨j, hjLe, hjTr, hpc₀⟩ := lanes r l
        rw [atPC] at hpc₀
        refine ⟨j, hjLe, by simpa [Machine.trace, Occurrence.event?] using hjTr, ?_⟩
        simp only [Function.update_self]
        cases st with
        | pre r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf0⟩; subst r'; subst l'
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨_, _, _, k, hnext, hcont⟩ := k15Start_entry_step (Or.inl rfl)
              (segs.preSound r l) (segs.preAgent r l) (segs.preNoFlag r l) success
            rw [k15TwoRoundLaunch_next_pre_emit w segs r l c.mem _ _ _ hnext]
            dsimp only [Next.cursor]
            refine ⟨by omega, by simp [k15TwoEm, hf0], rfl, fun vs _ => ?_⟩
            exact ⟨rfl, rfl, by omega, by omega, by simpa [hf0] using hcont vs⟩
        | round1 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroups 0 1 r l).drop j =
                (k15RoundEm 0 1 r l ⟨j, by omega⟩, []) :: (k15RoundGroups 0 1 r l).drop (j + 1) := by
              have hlen : j < (k15RoundGroups 0 1 r l).length := by simp [k15RoundGroups]; omega
              rw [List.drop_eq_getElem_cons hlen]
              have ht0 : (k15RoundGroups 0 1 r l)[j].2 = [] := by
                have hjl : j < 8 := by omega
                interval_cases j <;> rfl
              congr 1; exact Prod.ext rfl ht0
            rw [hdrop] at hcut
            obtain ⟨_, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨_, _, k, hnext, hcont⟩ := hstep mem success
            rw [k15TwoRoundLaunch_next_round1_emit w segs r l rem cur hrf hvw c.mem _ _ _ hnext]
            dsimp only [Next.cursor]
            refine ⟨by omega, by simp [k15TwoEm, show j < 8 by omega], rfl, fun vs _ => ?_⟩
            by_cases h7 : j = 7
            · have hrem1 : rem ≤ 1 := by omega
              simp only [hrem1, ↓reduceIte]
              exact ⟨trivial, trivial, h7⟩
            · have hremGt : ¬ (rem ≤ 1) := by omega
              simp only [hremGt, ↓reduceIte]
              exact ⟨trivial, trivial, by omega, by omega, hcont vs⟩
        | mid r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf8⟩; subst r'; subst l'
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨_, _, _, k, hnext, hcont⟩ := k15Start_entry_step (Or.inr rfl)
              (segs.midSound r l) (segs.midAgent r l) (segs.midNoFlag r l) success
            rw [k15TwoRoundLaunch_next_mid_emit w segs r l c.mem _ _ _ hnext]
            simp only [List.map_nil, Next.cursor]
            refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
            · simp only [k15TwoEm, hf8, show ¬ (8 < 8) by omega, ↓reduceDIte]
              exact k15TwoEm_qualify r l ⟨0, by omega⟩
            · exact ⟨trivial, trivial, by omega, by omega, by omega, by simpa [hf8] using hcont vs⟩
        | round2 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroups 0 2 r l).drop (j - 8) =
                (k15RoundEm 0 2 r l ⟨j - 8, by omega⟩, []) :: (k15RoundGroups 0 2 r l).drop (j + 1 - 8) := by
              have hlen : j - 8 < (k15RoundGroups 0 2 r l).length := by simp [k15RoundGroups]; omega
              rw [List.drop_eq_getElem_cons hlen]
              have ht0 : (k15RoundGroups 0 2 r l)[j - 8].2 = [] := by
                obtain ⟨m, hm⟩ : ∃ m, j - 8 = m := ⟨_, rfl⟩
                have hml : m < 8 := by omega
                simp only [hm]
                interval_cases m <;> rfl
              have hidxEq : j - 8 + 1 = j + 1 - 8 := by omega
              rw [hidxEq]
              congr 1; exact Prod.ext rfl ht0
            rw [hdrop] at hcut
            obtain ⟨_, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
            rw [code, k15TwoRoundLaunch_prog] at success
            obtain ⟨_, _, k, hnext, hcont⟩ := hstep mem success
            rw [k15TwoRoundLaunch_next_round2_emit w segs r l rem cur hrf hvw c.mem _ _ _ hnext]
            simp only [List.map_nil, Next.cursor]
            refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
            · simp only [k15TwoEm, show ¬ (j < 8) by omega, ↓reduceDIte]
              exact k15TwoEm_qualify r l ⟨j - 8, by omega⟩
            · by_cases h15 : j = 15
              · have hrem1 : rem ≤ 1 := by omega
                simp only [hrem1, ↓reduceIte]
                exact ⟨trivial, trivial, h15⟩
              · have hremGt : ¬ (rem ≤ 1) := by omega
                simp only [hremGt, ↓reduceIte]
                exact ⟨trivial, trivial, by omega, by omega, by omega, hcont vs⟩
        | post r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf16⟩; subst r'; subst l'
            rw [k15TwoRoundLaunch_next_post]; simp [Next.cursor, hf16]
      · obtain ⟨-, confined⟩ := (k15TwoRoundLaunch_footprints w segs (laneAgent r₀ l₀) st).confined
          c.mem mem (code ▸ success)
        have hloc := confined (laneAgent r l)
          (by rw [← code, owner]; simpa [Agent.within] using same)
          (by rw [← code, owner]; simpa [Agent.within] using Ne.symm same)
        exact (lanes r l).frame (by simp [Function.update_of_ne same])
          (by simp [Machine.trace, Occurrence.event?]) (blockAgree_empty_of_sameLocal hloc)
  | @fire a h t cont final values atPC _ events =>
      obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
      obtain ⟨j₀, hj₀Le, htr₀, hpc₀⟩ := lanes r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hjLt, rfl, rfl, resumes⟩ := hpc₀
      have hj₀ : (k15TwoExpected r₀ l₀)[j₀]? = some (k15TwoEm r₀ l₀ ⟨j₀, hjLt⟩, []) :=
        k15TwoExpected_getElem? r₀ l₀ j₀ hjLt
      have expected := k15TwoExpected_emission (List.mem_of_getElem? hj₀)
      obtain ⟨hh, hp, agree, hl⟩ := fireGroup_frame events fun x hx => (expected x hx).2
      have trace : final.trace = c.trace ++ [((k15TwoEm r₀ l₀ ⟨j₀, hjLt⟩).actor, (k15TwoEm r₀ l₀ ⟨j₀, hjLt⟩).event)] := by
        simp [Machine.trace, hh, Occurrence.event?]
      have hact : (k15TwoEm r₀ l₀ ⟨j₀, hjLt⟩).actor = laneAgent r₀ l₀ := (expected _ (List.mem_cons_self ..)).1
      refine ⟨hp.trans pend, fun x hx => ?_, fun y hy => ?_, fun r l => ?_⟩
      · by_cases hxa : x = laneAgent r₀ l₀
        · exact ⟨r₀, l₀, hxa⟩
        · exact live x (by simpa [Function.update_of_ne hxa] using hx)
      · change y ∈ final.trace at hy
        rw [trace, List.mem_append] at hy
        rcases hy with hy | hy
        · exact actors y hy
        · simp only [List.mem_singleton] at hy; subst hy; exact ⟨r₀, l₀, hact⟩
      by_cases same : laneAgent r l = laneAgent r₀ l₀
      · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
        refine ⟨j₀ + 1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [trace, List.filter_append, htr₀, List.take_add_one, hj₀]
          simp [k15TwoGroupEntries, hact]
        · simp only [Function.update_self]
          have hbg := agree (laneAgent r l)
          have hr := resumes values (by simpa using hl)
          revert hr
          cases cont values with
          | pre _ _ => exact False.elim
          | round1 _ _ _ _ _ _ =>
              intro ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩
              exact ⟨h1, h2, by omega, by omega, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
          | mid _ _ =>
              intro ⟨h1, h2, h7⟩
              exact ⟨h1, h2, by omega⟩
          | round2 _ _ _ _ _ _ =>
              intro ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩
              exact ⟨h1, h2, by omega, by omega, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
          | post _ _ =>
              intro ⟨h1, h2, h15⟩
              exact ⟨h1, h2, by omega⟩
      · refine (lanes r l).frame (by simp [Function.update_of_ne same]) ?_ (agree _)
        change final.trace.filter _ = _
        have hne : decide ((k15TwoEm r₀ l₀ ⟨j₀, hjLt⟩).actor = laneAgent r l) = Bool.false :=
          decide_eq_false (by rw [hact]; exact Ne.symm same)
        rw [trace, List.filter_append]
        simp [hne]
  | @deliver pre post o =>
      rename_i outstanding _ _ _ _ _ _
      rw [pend] at outstanding
      simp at outstanding

theorem k15TwoRoundLaunch_rosters (w : CellWrites) (segs : K15CallerSegments) :
    ∀ s sched f, Run (k15TwoRoundLaunch w segs) ((k15TwoRoundLaunch w segs).initial s) sched f →
      RosterDiscipline (k15TwoRoundLaunch w segs) f.trace := by
  intro s sched f run
  have go : ∀ {c d : Config K15TwoRoundState} {cs},
      Run (k15TwoRoundLaunch w segs) c cs d → K15TwoRosterInv c → K15TwoRosterInv d := by
    intro c d cs hr
    induction hr with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k15TwoRosterInv_step inv first)
  obtain ⟨-, -, actors, lanes⟩ := go run (k15TwoRosterInv_initial w segs s)
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases hx : ∃ r l : Fin 2, x = laneAgent r l
  · obtain ⟨r, l, rfl⟩ := hx
    obtain ⟨j, -, htr, -⟩ := lanes r l
    rw [htr]
    refine (k15TwoExpected_discipline w segs r l).of_prefix
      ⟨k15TwoGroupEntries ((k15TwoExpected r l).drop j), ?_⟩
    rw [k15TwoGroupEntries, k15TwoGroupEntries, k15TwoGroupEntries,
      ← List.flatMap_append, List.take_append_drop]
  · rw [List.filter_eq_nil_iff.2 fun y hy hyx => hx (by
      obtain ⟨r, l, e⟩ := actors y hy
      exact ⟨r, l, (of_decide_eq_true hyx).symm.trans e⟩)]
    exact RosterDiscipline.of_quiet (by simp)

/-- Signed (K-T06 follow-up, #1208/#1259). Unconditional `SoundLaunch` for the two-round sequential K15 cursor launch
`k15TwoRoundLaunch w segs` (`#1259`), for arbitrary `CellWrites` and arbitrary
`K15CallerSegments`, including `FootprintSound` for `seqCallerAndEntry` and
two-epoch `RosterDiscipline` (`#818 B`) over `k15Programs`-derived rosters. -/
theorem k15TwoRoundLaunch_sound (w : CellWrites) (segs : K15CallerSegments) :
    SoundLaunch (k15TwoRoundLaunch w segs) where
  localNext := k15TwoRoundLaunch_localNext w segs
  footprints := k15TwoRoundLaunch_footprints w segs
  pidLength := k15TwoRoundLaunch_pidLength w segs
  groups := k15TwoRoundLaunch_groups w segs
  nestedPath := k15TwoRoundLaunch_nestedPath w segs
  uniqueThreadPath := k15TwoRoundLaunch_uniqueThreadPath w segs
  rosters := k15TwoRoundLaunch_rosters w segs

#axiomsClean k15Cuts_eq_expected_target2
#axiomsClean k15Round_flags_within_2n
#axiomsClean k15Round_bank1_oob_host_n
#axiomsClean k15CursorLaunch_barrier_hb
#axiomsClean k15TwoRound_barrier_hb
#axiomsClean k15TwoRoundLaunch_sound

end VeriTile.Bench.T06.Proofs.FallbackBarrier

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrier.k15CursorLaunch_barrier_hb ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrier.FlagsInitZero,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.flagAddr,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15RoundEm,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_five_hop_hb._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_five_hop_hb._proof_4,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.laneAgent, VeriTile.Dist.Addr, VeriTile.Dist.Agent,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.HB, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.issued,
   VeriTile.Dist.Occurrence.program?, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Tests.K15CursorLaunch.K15State, VeriTile.Tests.K15CursorLaunch.k15CursorLaunch,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrier.k15TwoRound_barrier_hb ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrier.FlagsInitZero,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.K15CallerSegments,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.K15CallerSegments.midSeg,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.K15CallerSegments.postSeg,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.K15CallerSegments.preSeg,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.K15TwoRoundState,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.SegmentAt,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.flagAddr,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15RoundEm,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15Round_flags_within_2n._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15Round_flags_within_2n._proof_3,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15Round_flags_within_2n._proof_4,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15TwoRoundLaunch,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_five_hop_hb._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_five_hop_hb._proof_4,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.laneAgent, VeriTile.Dist.Addr, VeriTile.Dist.Agent,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.HB, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.issued,
   VeriTile.Dist.Occurrence.program?, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrier.k15TwoRoundLaunch_sound ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrier.K15CallerSegments,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.K15TwoRoundState,
   VeriTile.Bench.T06.Proofs.FallbackBarrier.k15TwoRoundLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.SoundLaunch]
