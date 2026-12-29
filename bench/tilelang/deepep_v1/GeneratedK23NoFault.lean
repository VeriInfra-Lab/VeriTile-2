import bench.tilelang.deepep_v1.GeneratedK23Final

/-! # #2597 K23, round 90N: no fault in the generated K23 launch

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new, and every name starts with
`genK23N_`, `genK23NF_`, `k23NF` or `K23NF`. No earlier statement, signed text, frozen definition,
ledger value or limits state changes. It imports 92M's `GeneratedK23Final`.

`hf`, the last open premise of 92M's `genK23F_implementsAll`, is proved here (`genK23N_noFault`),
under premises of 92M's table only, and `genK23N_implementsAll` is `genK23F_implementsAll` with
`hf` discharged.

**What a `Fault` needs.** `Fault l f` has two parts. A pending fault needs a pending transfer; the
generated launch has none in any run (`genK23_pending_nil`). The other part needs an agent with a
cursor and no step, which is not a well-formed blocked wait. The agents with a cursor are the
generated threads `(r, bx, tx)`.

**The fault sources, and what excludes each.**
- *A segment that does not run* (an out-of-range or non-int load, an int32 overflow, an unbound
  name, a failed `T.copy`/`T.clear`, an `.error` cursor): every ready cursor of a thread has a
  segment that runs. For CTA 0 this is `K23NFSafe` along the whole thread (below); for the CTAs
  `bx ≥ 1` it is 89A's `genK23_segB_ok` and, for the `DD:115`–`DD:117` tail of thread `0`, 89B's
  `genK23_tailB_seg0_x` (`K23ExchCounts` from 92M's `genK23F_exch`, `K23LinkB` from 90M).
- *An inaccessible footprint cell*: 91C's `genK23_seg_home`; *an in-flight cell*: no thread
  initiates a transfer (`genK23_noInit_trace`).
- *An event that does not fire and is not a blocked wait*:
  - `T.sync_threads()`, `T.sync_blocks`/`T.barrier_blocks` halves: arrivals on phase and
    rendezvous counters always fire; a return either fires or is a `BlockedMember` (its counter
    is not a word, so `count?` reads it);
  - the `DD:66`/`DD:68` stores fire, and are accessible by `K23SymmUsed`;
  - the `DD:70`/`DD:99` word releases add to a `barrier_signal` word, and the patched `73`/`105`
    loads read one: 95E's `genK23S5_word_read` gives that every such word is a `nat` below
    `2^32` in every run, so the release fires and the load returns a `nat`, which
    `MemCut.loadValue` takes (`K23NFVal`).

**The CTA 0 invariant.** `K23NFSafe l a G M pc`: at every memory meeting `G`, the segment from
`pc` runs, and it either finishes or emits one event of `a` that is `K23NFOk` (accessible, and at
every machine meeting `M` it fires with a value meeting `K23NFVal` or is a blocked wait); every
continuation at a value meeting `K23NFVal` is again safe. `genK23NF_inv_run`: in every run where
`G` and `M` hold at every configuration, a thread whose start is safe is finished, ready at a safe
program state, or waiting on a `K23NFOk` event with safe continuations. `genK23NF_cta0_start`
builds `K23NFSafe` at the start of every CTA 0 thread from the walks of 90F (`DD:61`), 91F
(`DD:65`–`74`) and 92F (`DD:73`–`107`), and the two loads.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## Part 1: safe program states, for every launch -/

section Generic
variable {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (M : Machine → Prop)

/-- Round 90N. **The value an event may return**: a load returns a `nat` cell below `2^32`. -/
def K23NFVal (x : Emission) (v : Option VeriTile.Triton.MemCell) : Prop :=
  ∀ p m, x.event = .access .load p m → ∃ n, n < 2^32 ∧ v = some (.of .nat n)

/-- Round 90N. **A well-formed event of `a`**: its own and accessible; at every machine meeting `M`,
every firing returns a value meeting `K23NFVal`, and it fires or it is a wait whose comparison
fails. -/
def K23NFOk (x : Emission) : Prop :=
  x.actor = a ∧ x.event.AccessibleBy l.symm x.actor ∧ ∀ s : Machine, M s →
    (∀ mem pend v, Fire l s x mem pend v → K23NFVal x v) ∧
    ((∃ mem pend v, Fire l s x mem pend v) ∨
      (x.data = .noValue ∧ ∃ c cmp n md actual, x.event = .wait c cmp n md ∧
        s.count? l.initialCount c = some actual ∧ ¬ cmp.holds actual n))

/-- Round 90N. **A safe program state** of `a`: at every memory meeting `G` its segment runs, and it
finishes, or it emits one `K23NFOk` event whose continuations at every `K23NFVal` value are safe. -/
inductive K23NFSafe : P → Prop
  | fin {pc : P}
      (h : ∀ σ, G σ → (∃ σ', ((l.program a).segment pc).run σ = some σ') ∧ (l.program a).next pc σ = .finish) :
      K23NFSafe pc
  | emit {pc : P}
      (h : ∀ σ, G σ → (∃ σ', ((l.program a).segment pc).run σ = some σ') ∧
        ∃ x k, (l.program a).next pc σ = .emitGroup x [] k ∧ K23NFOk l a M x)
      (tail : ∀ σ x k, G σ → (l.program a).next pc σ = .emitGroup x [] k →
        ∀ v, K23NFVal x v → K23NFSafe (k [v])) :
      K23NFSafe pc

/-- Round 90N. **The run invariant of one thread**: finished, ready at a safe state, or waiting on a
`K23NFOk` event whose continuations are safe. -/
def K23NFInv (c : Config P) : Prop :=
  c.pc a = none ∨ (∃ pc, c.pc a = some (.ready pc) ∧ K23NFSafe l a G M pc) ∨
    ∃ x k, c.pc a = some (.waiting x [] k) ∧ K23NFOk l a M x ∧ ∀ v, K23NFVal x v → K23NFSafe l a G M (k [v])

variable {l a G M}

theorem k23NF_step_pc_ne {s t : Config P} {ch : Choice} (st : step l s ch t) {b : Agent} (h : ch ≠ .agent b) :
    t.pc b = s.pc b := by
  cases st with
  | @segment b' _ _ _ _ _ _ _ _ => exact Function.update_of_ne (fun e => h (by rw [e])) _ _
  | @fire b' _ _ _ _ _ _ _ _ => exact Function.update_of_ne (fun e => h (by rw [e])) _ _
  | deliver => rfl

/-- Round 90N. **`K23NFInv` is kept by every step** of a configuration whose memory meets `G` and
whose machine meets `M`. -/
theorem k23NF_inv_step {s t : Config P} {ch : Choice} (hG : G s.mem) (hM : M s.toMachine)
    (inv : K23NFInv l a G M s) (st : step l s ch t) : K23NFInv l a G M t := by
  by_cases hc : ch = .agent a
  · subst hc
    cases st with
    | @segment b pc seg mem atPC code owner access success =>
      rcases inv with h0 | ⟨pc', h0, hs⟩ | ⟨x, k, h0, -⟩ <;> rw [h0] at atPC <;> cases atPC
      cases hs with
      | fin h =>
        left
        simp [Function.update_self, (h s.mem hG).2, Next.cursor]
      | emit h tail =>
        obtain ⟨-, x, k, hn, hok⟩ := h s.mem hG
        right; right
        refine ⟨x, k, ?_, hok, tail s.mem x k hG hn⟩
        simp [Function.update_self, hn, Next.cursor]
    | @fire b h tl k final values atPC owned events =>
      rcases inv with h0 | ⟨pc', h0, -⟩ | ⟨x, k', h0, hok, htail⟩ <;> rw [h0] at atPC <;> cases atPC
      cases events with
      | cons acc avail ord fire rest =>
        cases rest
        right; left
        exact ⟨_, by simp [Function.update_self], htail _ ((hok.2.2 s.toMachine hM).1 _ _ _ fire)⟩
  · unfold K23NFInv
    rw [k23NF_step_pc_ne st hc]
    exact inv

/-- CANDIDATE (round 90N). **`K23NFInv` in every run**, if `G` and `M` hold at every configuration
of every run and every start of `a` is safe. -/
theorem k23NF_inv_run {σ : DistState} (hG : ∀ sched c, Run l (l.initial σ) sched c → G c.mem)
    (hM : ∀ sched c, Run l (l.initial σ) sched c → M c.toMachine)
    (h0 : ∀ pc, l.start a = some pc → K23NFSafe l a G M pc) :
    ∀ sched c, Run l (l.initial σ) sched c → K23NFInv l a G M c := by
  have H : ∀ {s ys f}, Run l s ys f → ∀ xs, Run l (l.initial σ) xs s → K23NFInv l a G M s →
      K23NFInv l a G M f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h => ih (xs ++ [_]) (k23Run_snoc r0 st) (k23NF_inv_step (hG _ _ r0) (hM _ _ r0) h st)
  intro sched c run
  refine H run [] (.nil _) ?_
  cases hs : l.start a with
  | none => left; simp [Launch.initial, hs]
  | some pc => right; left; exact ⟨pc, by simp [Launch.initial, hs], h0 pc hs⟩

/-- CANDIDATE (round 90N). **A thread with `K23NFInv` is not stuck**: if it has a cursor, it has a
step, or it waits on a blocked group of its own. -/
theorem k23NF_notStuck {c : Config P} (inv : K23NFInv l a G M c) (hG : G c.mem) (hM : M c.toMachine)
    (hpend : c.pending = []) (hfl : ∀ p, ¬ InFlight c.trace p) (hw : a.within a)
    (howner : ∀ pc, ((l.program a).segment pc).agent = a)
    (hacc : ∀ pc, c.pc a = some (.ready pc) → ∀ p, p ∈ ((l.program a).segment pc).reads c.mem ∪
      ((l.program a).segment pc).writes c.mem → AccessibleAt l.symm a p) :
    ∀ cursor, c.pc a = some cursor → (∃ next, step l c (.agent a) next) ∨
      ∃ h t k, cursor = .waiting h t k ∧ (∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a c.toMachine (h :: t) := by
  intro cursor hpc
  rcases inv with h0 | ⟨pc, h0, hs⟩ | ⟨x, k, h0, hok, -⟩ <;> rw [h0] at hpc
  · cases hpc
  · cases hpc
    have hseg : ∃ σ', ((l.program a).segment pc).run c.mem = some σ' := by
      cases hs with
      | fin h => exact (h c.mem hG).1
      | emit h _ => exact (h c.mem hG).1
    obtain ⟨σ', hσ'⟩ := hseg
    exact .inl ⟨_, .segment h0 rfl (howner pc) (fun p hp => ⟨hacc pc h0 p hp, hfl p⟩) hσ'⟩
  · cases hpc
    have hord : ¬ PendingFence c.toMachine x := by
      rintro (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) <;> simp [hpend] at ho
    have hown : ∀ y ∈ [x], y.actor.within a := fun y hy => by
      simp only [List.mem_singleton] at hy; subst hy; rw [hok.1]; exact hw
    rcases (hok.2.2 c.toMachine hM).2 with ⟨mem, pend, v, hf⟩ | ⟨hd, cc, cmp, n, md, actual, he, hcnt, hn⟩
    · exact .inl ⟨_, .fire h0 hown (.cons hok.2.1 (fun _ p _ _ => hfl p) hord hf (.nil _))⟩
    · exact .inr ⟨x, [], k, rfl, hown, [], x, [], c.toMachine, [], rfl, .nil _, hok.2.1, fun _ p _ _ => hfl p,
        .inr ⟨cc, cmp, n, md, actual, hd, he, hcnt, hn⟩⟩

/-! ### Well-formed events -/

theorem k23NF_count_nw {s : Machine} {init : Counter → Nat} {c : Counter} (hc : ∀ p, c ≠ .word p) :
    s.count? init c = some (Counter.value init s.trace c) := by
  cases c with
  | word p => exact absurd rfl (hc p)
  | _ => rfl

/-- Round 90N. An arrival on a counter that is not a word fires at every machine. -/
theorem k23NF_ok_bump {x : Emission} {b : Bump} (ha : x.actor = a) (he : x.event = .bump b)
    (hd : x.data = .noValue) (hc : ∀ p, b.counter ≠ .word p) (hacc : x.event.AccessibleBy l.symm x.actor) :
    K23NFOk l a M x := by
  obtain ⟨xa, xe, xd⟩ := x
  simp only at ha he hd
  subst he hd
  exact ⟨ha, hacc, fun s _ => ⟨(fun _ _ _ _ p m h => by cases h),
    .inl ⟨_, _, _, Fire.bump xa b _ (fun _ => k23NF_count_nw hc)⟩⟩⟩

/-- Round 90N. A wait on a counter that is not a word fires or is blocked, at every machine. -/
theorem k23NF_ok_wait {x : Emission} {c : Counter} {cmp : Cmp} {n : Nat} {md : Dist.Mode} (ha : x.actor = a)
    (he : x.event = .wait c cmp n md) (hd : x.data = .noValue) (hc : ∀ p, c ≠ .word p)
    (hacc : x.event.AccessibleBy l.symm x.actor) : K23NFOk l a M x := by
  obtain ⟨xa, xe, xd⟩ := x
  simp only at ha he hd
  subst he hd
  refine ⟨ha, hacc, fun s _ => ⟨(fun _ _ _ _ p m h => by cases h), ?_⟩⟩
  by_cases hh : cmp.holds (Counter.value l.initialCount s.trace c) n
  · exact .inl ⟨_, _, _, Fire.wait xa c cmp n md _ (k23NF_count_nw hc) hh⟩
  · exact .inr ⟨rfl, c, cmp, n, md, _, rfl, k23NF_count_nw hc, hh⟩

/-- Round 90N. A plain store fires at every machine. -/
theorem k23NF_ok_store {p : Addr} {md : Dist.Mode} {v : VeriTile.Triton.MemCell}
    (hacc : (Event.access .store p md).AccessibleBy l.symm a) : K23NFOk l a M ⟨a, .access .store p md, .store v⟩ :=
  ⟨rfl, hacc, fun s _ => ⟨(fun _ _ _ _ p' m h => by cases h), .inl ⟨_, _, _, Fire.store a p md v⟩⟩⟩

/-- Round 90N. A load of a cell that is a `nat` below `2^32` at every machine meeting `M`. -/
theorem k23NF_ok_load {p : Addr} {md : Dist.Mode} (hacc : (Event.access .load p md).AccessibleBy l.symm a)
    (hp : ∀ s, M s → ∃ n, n < 2^32 ∧ s.mem.cell p = .of .nat n) :
    K23NFOk l a M ⟨a, .access .load p md, .noValue⟩ := by
  refine ⟨rfl, hacc, fun s hs => ⟨fun mem pend v hf p' m h => ?_, .inl ⟨_, _, _, Fire.load a p md⟩⟩⟩
  cases hf
  obtain ⟨n, hn, hc⟩ := hp s hs
  exact ⟨n, hn, by rw [hc]⟩

/-- Round 90N. An adding word release fires where the word is a `nat`. -/
theorem k23NF_ok_rel {w : Addr} {md : Dist.Mode} {n : Nat}
    (hacc : (Event.bump ⟨.word w, .add, n, md⟩).AccessibleBy l.symm a)
    (hp : ∀ s, M s → ∃ k, s.mem.cell w = .of .nat k) :
    K23NFOk l a M ⟨a, .bump ⟨.word w, .add, n, md⟩, .noValue⟩ := by
  refine ⟨rfl, hacc, fun s hs => ⟨(fun _ _ _ _ p m h => by cases h), ?_⟩⟩
  obtain ⟨k, hk⟩ := hp s hs
  exact .inl ⟨_, _, _, Fire.bump a ⟨.word w, .add, n, md⟩ k (fun _ => by simp [Machine.count?, hk])⟩

/-- Round 90N. **An emission walk with well-formed events gives a safe program state**, if every
end state of the walk is safe and each emitted group's segment runs. -/
theorem k23NF_ewalk {G' : DistState → Prop} {Fin : P → Prop} {pc : P} {xs : List Emission}
    (w : EWalk l a G' Fin pc xs) (hGG : ∀ σ, G σ → G' σ) (hok : ∀ x ∈ xs, K23NFOk l a M x)
    (hseg : ∀ pc σ x es k, (l.program a).next pc σ = .emitGroup x es k →
      ∃ σ', ((l.program a).segment pc).run σ = some σ')
    (hfin : ∀ pc', Fin pc' → K23NFSafe l a G M pc') : K23NFSafe l a G M pc := by
  induction w with
  | nil hf => exact hfin _ hf
  | @cons pc x xs hact hni h tail ih =>
    refine .emit (fun σ hσ => ?_) (fun σ x' k hσ hn v _ => ?_)
    · obtain ⟨k, hk⟩ := h σ (hGG σ hσ)
      exact ⟨hseg _ _ _ _ _ hk, x, k, hk, hok x List.mem_cons_self⟩
    · obtain ⟨k0, hk⟩ := h σ (hGG σ hσ)
      have e := hn.symm.trans hk
      cases e
      exact ih σ k [v] (hGG σ hσ) hn (fun y hy => hok y (List.mem_cons_of_mem _ hy))

end Generic

/-! ### The halves of `T.sync_threads()`, `T.sync_blocks` and `T.barrier_blocks` -/

/-- Round 90N. Every block-rendezvous half is well formed, at every machine. -/
theorem k23NF_ok_bc {P : Type} {l : Launch P} {b : Agent} {M : Machine → Prop} (rel : Bool) (key cnt k : Nat) :
    K23NFOk l b M ⟨b, BlocksCut.half rel key cnt k, .noValue⟩ := by
  have hacc : (BlocksCut.half rel key cnt k).AccessibleBy l.symm b := fun _ _ _ h => by
    rw [k23DR_bcHalf_acc] at h; cases h
  by_cases hk : k % 2 = 0
  · have e : BlocksCut.half rel key cnt k = .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode rel⟩ := by
      simp [BlocksCut.half, hk]
    rw [e] at hacc ⊢
    exact k23NF_ok_bump rfl rfl rfl (fun p => by simp [BlocksCut.counter]) hacc
  · have e : BlocksCut.half rel key cnt k = .wait (BlocksCut.counter key) .ge ((k / 2 + 1) * cnt) .plain := by
      simp [BlocksCut.half, hk]
    rw [e] at hacc ⊢
    exact k23NF_ok_wait rfl rfl rfl (fun p => by simp [BlocksCut.counter]) hacc

/-- Round 90N. Every `T.sync_threads()` half is well formed, at every machine. -/
theorem k23NF_ok_sc {P : Type} {l : Launch P} {b : Agent} {M : Machine → Prop} (c : Cta) (n k : Nat) :
    K23NFOk l b M ⟨b, SyncCut.half c n k, .noValue⟩ := by
  have hacc : (SyncCut.half c n k).AccessibleBy l.symm b := fun _ _ _ h => by
    rw [k23DR_scHalf_acc] at h; cases h
  by_cases hk : k % 2 = 0
  · have e : SyncCut.half c n k = .bump ⟨SyncCut.phaseObject c n, .add, 1, .atomic .cta .release⟩ := by
      simp [SyncCut.half, hk]
    rw [e] at hacc ⊢
    exact k23NF_ok_bump rfl rfl rfl (fun p => by simp [SyncCut.phaseObject]) hacc
  · have e : SyncCut.half c n k = .wait (SyncCut.phaseObject c n) .ge ((k / 2 + 1) * n) (.atomic .cta .acquire) := by
      simp [SyncCut.half, hk]
    rw [e] at hacc ⊢
    exact k23NF_ok_wait rfl rfl rfl (fun p => by simp [SyncCut.phaseObject]) hacc

theorem k23NF_lv {n : Nat} (hn : n < 2^32) :
    MemCut.loadValue (VeriTile.Triton.MemCell.of .nat n) = .ok (MemCut.literal (BitVec.ofNat 32 n).toInt) := by
  have h0 : (VeriTile.Triton.MemCell.of .nat n).readAs .int = none := rfl
  simp [MemCut.loadValue, h0]; omega

/-! ## Part 2: the generated launch -/

/-- Round 90N. **The machine premise**: every `barrier_signal` word `[t]` of rank `d < N`, `t < N`, is
a `nat` below `2^32`. -/
def k23NFM (N : Nat) (s : Machine) : Prop :=
  ∀ d t, d < N → t < N → ∃ n, n < 2^32 ∧ s.mem.cell (k23HW d t) = .of .nat n

/-- Round 90N. **The memory premise of CTA 0 thread `(r, tx)`**: the `num_tokens_*` cells hold their
values in `σI`, and the column sums are int32 (`K23SumsInt`). -/
def k23NFG0 (N E A r tx : Nat) (σI σ : DistState) : Prop := K23NTAt σI σ ∧ K23SumsInt N E A r tx σ

/-- Round 90N. A safe program state of CTA 0 thread `(r, tx)`. -/
abbrev K23NFS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T r tx : Nat)
    (σI : DistState) : Except String Cursor → Prop :=
  K23NFSafe (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (k23NFG0 N E A r tx σI) (k23NFM N)

section Gen
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- Round 90N. A segment whose next step is a group runs. -/
theorem k23NF_seg_of_next {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    ∀ (pc : Except String Cursor) σ x es k,
      ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc σ = .emitGroup x es k →
      ∃ σ', (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).run σ = some σ' := by
  intro pc σ x es k hn
  rw [genK23_program plan env σ₀ hr hbx htx] at hn ⊢
  cases pc with
  | error e =>
    have he : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.error e) σ = .finish := rfl
    rw [he] at hn; cases hn
  | ok p =>
    obtain ⟨fr, hw⟩ := k23_walk_ok_of_next hn
    exact ⟨_, k23_seg_of_walk hw⟩

theorem k23NF_owner {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    (pc : Except String Cursor) :
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).agent = genAgent r bx tx := by
  rw [genK23_program plan env σ₀ hr hbx htx]
  cases pc <;> rfl

theorem k23NF_acc {N E C A T : Nat} (hN : N < int32Limit) {σI : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    ∀ pc, c.pc (genAgent r bx tx) = some (.ready pc) → ∀ q,
      q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).reads c.mem ∪
        (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).writes c.mem →
      AccessibleAt (genK23Launch plan env σ₀ N E C A T).symm (genAgent r bx tx) q := by
  intro pc hpc q hq
  cases pc with
  | ok p => exact genK23_seg_home _ plan env σ₀ hN hr hbx htx ((run_reach run).1 _ _ hpc) c.mem q hq
  | error e =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hq
    simp [Unroll.program] at hq

/-- Round 90N. **No thread with `K23NFInv` is stuck**, in every run of the generated launch. -/
theorem k23NF_gen_notStuck {N E C A T : Nat} (hN : N < int32Limit) {σI : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {G : DistState → Prop}
    {M : Machine → Prop} (inv : K23NFInv (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) G M c)
    (hG : G c.mem) (hM : M c.toMachine) :
    ∀ cursor, c.pc (genAgent r bx tx) = some cursor →
      (∃ next, step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r bx tx)) next) ∨
      ∃ h t k, cursor = .waiting h t k ∧ (∀ x ∈ h :: t, x.actor.within (genAgent r bx tx)) ∧
        BlockedGroup (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c.toMachine (h :: t) :=
  k23NF_notStuck inv hG hM (genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) run)
    (k23_not_inFlight (genK23_noInit_trace plan env σ₀ hN run)) (by simp [genAgent, Agent.within])
    (k23NF_owner plan env σ₀ hr hbx htx) (k23NF_acc plan env σ₀ hN run hr hbx htx)

end Gen

/-! ## Part 3: every CTA 0 thread starts safe -/

theorem k23NF_ok1 {P : Type} {l : Launch P} {a : Agent} {M : Machine → Prop} {x : Emission}
    (hx : K23NFOk l a M x) : ∀ z ∈ [x], K23NFOk l a M z := fun z hz => by
  simp only [List.mem_singleton] at hz; subst hz; exact hx

theorem k23NF_ok2 {P : Type} {l : Launch P} {a : Agent} {M : Machine → Prop} {x y : Emission}
    (hx : K23NFOk l a M x) (hy : K23NFOk l a M y) : ∀ z ∈ [x, y], K23NFOk l a M z := fun z hz => by
  simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hz
  rcases hz with rfl | rfl
  · exact hx
  · exact hy

section Cta0
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T : Nat} {σI : DistState}
  {r tx : Nat} (hr : r < N) (htx : tx < 128)
include hr htx

omit htx in
/-- Round 90N. The `DD:70`/`DD:99` word release of thread `(r, tx)`, `tx < N`, is well formed. -/
theorem k23NF_ok_hrel (hsym : K23SymmUsed env) (hlt : tx < N) :
    K23NFOk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (k23NFM N) (k23HRel N r tx) := by
  unfold k23HRel BlocksCut.wordRelease
  refine k23NF_ok_rel (fun k p m hk => ?_) (fun s hs => ?_)
  · simp [Event.accesses, Bump.accesses] at hk
    rw [hk.2.1, BlocksCut.wordOn]
    exact ⟨accessible_global _ _, .inr hsym.2.2⟩
  · obtain ⟨n, -, hn⟩ := hs tx r hlt hr
    exact ⟨n, by rw [k23HRel_word]; exact hn⟩

omit htx in
/-- Round 90N. The patched `73`/`105` acquire load of thread `(r, tx)`, `tx < N`, is well formed. -/
theorem k23NF_ok_ld (hsym : K23SymmUsed env) (hlt : tx < N) :
    K23NFOk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (k23NFM N) ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ :=
  k23NF_ok_load (k23H_acc plan env σ₀ N E C A T hsym.2.2 _ _ _ _ _) (fun _ hs => hs r tx hr hlt)

/-- Round 90N. After the patched `107` return. -/
theorem k23NF_s107 (y : Cursor) : K23NFS plan env σ₀ N E C A T r tx σI (.ok (e107 N E C T r tx y)) :=
  .fin fun σ _ => ⟨⟨σ, k23J_seg107 plan env σ₀ hr htx y σ⟩, genK23_finish107 plan env σ₀ hr htx y σ⟩

theorem k23NF_s107R {p : Cursor} (hp : K23JP N E C A r tx p) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok ((b104 N E C T r tx (r99 (k23JX N E C T r tx p))).barrierNext sync 4)) :=
  k23NF_ewalk (genK23J_walk107R plan env σ₀ hr htx hp) (fun _ h => h) (k23NF_ok1 (k23NF_ok_sc _ _ _))
    (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ h => by subst h; exact k23NF_s107 plan env σ₀ hr htx _)

theorem k23NF_s107A {p : Cursor} (hp : K23JP N E C A r tx p) (σ : DistState) {i : Int} (h0 : -2^31 ≤ i)
    (h1 : i < 2^31) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok {q105 N E C T r tx (genLib plan N E C T r 0 tx) (k23JX N E C T r tx p) σ with
      todo := asg73 (MemCut.literal i) :: [sync]}) :=
  k23NF_ewalk (genK23J_walk107A_lt plan env σ₀ hr htx hp σ h0 h1) (fun _ h => h) (k23NF_ok1 (k23NF_ok_sc _ _ _))
    (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ h => by subst h; exact k23NF_s107R plan env σ₀ hr htx hp)

/-- Round 90N. After the `DD:99` return: the patched `105` load (`tx < N`) or the `107` arrival. -/
theorem k23NF_sr99 (hsym : K23SymmUsed env) {p : Cursor} (hp : K23JP N E C A r tx p) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (r99 (k23JX N E C T r tx p))) := by
  by_cases hlt : tx < N
  · have hn := fun σ => genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _
      (k23J_n99 (T := T) hp) σ
    refine .emit (fun σ _ => ⟨k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx _ _ _ _ _ (hn σ), _, _, hn σ,
      k23NF_ok_ld plan env σ₀ hr hsym hlt⟩) (fun σ x k _ hx v hv => ?_)
    cases hx.symm.trans (hn σ)
    obtain ⟨n, hn32, rfl⟩ := hv _ _ rfl
    have e : k72 (q105 N E C T r tx (genLib plan N E C T r 0 tx) (k23JX N E C T r tx p) σ) [some (.of .nat n)] =
        .ok {q105 N E C T r tx (genLib plan N E C T r 0 tx) (k23JX N E C T r tx p) σ with
          todo := asg73 (MemCut.literal (BitVec.ofNat 32 n).toInt) :: [sync]} := by
      simp only [k72, k23NF_lv hn32]; rfl
    rw [e]
    obtain ⟨h0, h1⟩ := bv32_range (BitVec.ofNat 32 n)
    exact k23NF_s107A plan env σ₀ hr htx hp σ h0 h1
  · exact k23NF_ewalk (genK23J_walk107A_ge plan env σ₀ hr htx (by omega) hp) (fun _ h => h)
      (k23NF_ok1 (k23NF_ok_sc _ _ _)) (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx)
      (fun _ h => by subst h; exact k23NF_s107R plan env σ₀ hr htx hp)

theorem k23NF_sa99 (hsym : K23SymmUsed env) {p : Cursor} (hp : K23JP N E C A r tx p) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (a99 (k23JX N E C T r tx p))) :=
  k23NF_ewalk (genK23J_walk99R plan env σ₀ hr htx hp) (fun _ h => h) (k23NF_ok1 (k23NF_ok_bc _ _ _ _))
    (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ h => by subst h; exact k23NF_sr99 plan env σ₀ hr htx hsym hp)

theorem k23NF_sq88 (hsym : K23SymmUsed env) (hP : K23Plan plan N C) {p : Cursor} (hp : K23JP N E C A r tx p) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (q88 N E C T r tx p)) := by
  by_cases hlt : tx < N
  · exact k23NF_ewalk (genK23J_walk99_lt plan env σ₀ hr htx hlt hP hp) (fun _ h => h)
      (k23NF_ok2 (k23NF_ok_hrel plan env σ₀ hr hsym hlt) (k23NF_ok_bc _ _ _ _))
      (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ h => by subst h; exact k23NF_sa99 plan env σ₀ hr htx hsym hp)
  · exact k23NF_ewalk (genK23J_walk99_ge plan env σ₀ hr htx (by omega) hP hp) (fun _ h => h)
      (k23NF_ok1 (k23NF_ok_bc _ _ _ _))
      (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ h => by subst h; exact k23NF_sa99 plan env σ₀ hr htx hsym hp)

/-- Round 90N. **From the cursor before `DD:73` (92F's `K23JP`) to the finish.** -/
theorem k23NF_sJP (hsym : K23SymmUsed env) (hP : K23Plan plan N C) (hN2 : N < 2^31) {p : Cursor}
    (hp : K23JP N E C A r tx p) : K23NFS plan env σ₀ N E C A T r tx σI (.ok p) :=
  k23NF_ewalk (genK23J_walk87A plan env σ₀ hr htx hN2 hp) (fun _ h => h.2) (k23NF_ok1 (k23NF_ok_sc _ _ _))
    (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ h => by
      subst h
      exact k23NF_ewalk (genK23J_walk87R plan env σ₀ hr htx hp) (fun _ h => h) (k23NF_ok1 (k23NF_ok_sc _ _ _))
        (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx)
        (fun _ h => by subst h; exact k23NF_sq88 plan env σ₀ hr htx hsym hP hp))

theorem k23NF_s74lt (hsym : K23SymmUsed env) (hP : K23Plan plan N C) (hN2 : N < 2^31) (hlt : tx < N)
    (m m' σ₂ σ₃ σ₄ σ₅ : DistState) (x : Expr.Scalar) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ₅)) :=
  k23NF_ewalk (genK23H_walkR74_lt plan env σ₀ hr htx (σI := σI) m m' σ₂ σ₃ σ₄ σ₅ x) (fun _ h => h.1)
    (k23NF_ok1 (k23NF_ok_sc _ _ _)) (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ ⟨σ₆, h⟩ => by
      subst h
      exact k23NF_sJP plan env σ₀ hr htx hsym hP hN2
        (k23J_of74 (T := T) ⟨fun _ => ⟨m, m', σ₂, σ₃, x, σ₄, σ₅, σ₆, rfl⟩, fun h => absurd hlt (by omega)⟩))

theorem k23NF_s74ge (hsym : K23SymmUsed env) (hP : K23Plan plan N C) (hN2 : N < 2^31) (hge : N ≤ tx)
    (m m' σ'' σ₄ σ₅ : DistState) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx m none) m' σ'' σ₄ σ₅)) :=
  k23NF_ewalk (genK23H_walkR74_ge plan env σ₀ hr htx (σI := σI) m m' σ'' σ₄ σ₅) (fun _ h => h.1)
    (k23NF_ok1 (k23NF_ok_sc _ _ _)) (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx) (fun _ ⟨σ₆, h⟩ => by
      subst h
      exact k23NF_sJP plan env σ₀ hr htx hsym hP hN2
        (k23J_of74 (T := T) ⟨fun h => absurd hge (by omega), fun _ => ⟨m, m', σ'', σ₄, σ₅, σ₆, rfl⟩⟩))

/-- Round 90N. **The patched `73` load** (`tx < N`) and the `74` arrival. -/
theorem k23NF_s71lt (hsym : K23SymmUsed env) (hP : K23Plan plan N C) (hN2 : N < 2^31) (hlt : tx < N)
    (m m' σ₂ σ₃ : DistState) (x : Expr.Scalar) (σ₄ : DistState) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (q71lt (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄)) := by
  have hn := fun σ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt m m' σ₂ σ₃ σ₄ σ x
  refine .emit (fun σ _ => ⟨k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx _ _ _ _ _ (hn σ), _, _, hn σ,
    k23NF_ok_ld plan env σ₀ hr hsym hlt⟩) (fun σ y k _ hy v hv => ?_)
  cases hy.symm.trans (hn σ)
  obtain ⟨n, hn32, rfl⟩ := hv _ _ rfl
  have e : k72 (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ)
      [some (.of .nat n)] = .ok (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none)
        m' σ₂ σ₃ x σ₄ σ (MemCut.literal (BitVec.ofNat 32 n).toInt)) := by
    simp only [k72, k23NF_lv hn32]; rfl
  rw [e]
  obtain ⟨h0, h1⟩ := bv32_range (BitVec.ofNat 32 n)
  exact k23NF_ewalk (genK23H_walk74_lt plan env σ₀ hr htx (σI := σI) m m' σ₂ σ₃ σ₄ σ x h0 h1) (fun _ h => h.1)
    (k23NF_ok1 (k23NF_ok_sc _ _ _)) (k23NF_seg_of_next plan env σ₀ hr (Nat.succ_pos N) htx)
    (fun _ h => by subst h; exact k23NF_s74lt plan env σ₀ hr htx hsym hP hN2 hlt m m' σ₂ σ₃ σ₄ σ x)

/-- Round 90N. **From the `DD:65` cursor**, `tx < N`: the stores, the word release, the `DD:70`
arrival and return. -/
theorem k23NF_s65lt {B : Nat} (hS : K23Sizes N E C A T) (hNE : N ≤ E) (hsym : K23SymmUsed env)
    (hP : K23Plan plan N C) (hR : K23Range N E A B σI) (hlt : tx < N) (σA σB : DistState) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (q65 (factFrame N E C A T r tx σA none) σB)) := by
  have hN2 : N < 2^31 := by have := hS.2.1; omega
  have hB : (B : Int) < 2^31 := by
    have h := hR.2.2.2
    have : B ≤ N * N * B := Nat.le_mul_of_pos_left B (Nat.mul_pos hS.1 hS.1)
    exact_mod_cast (show B < 2^31 by omega)
  obtain ⟨z66, hz66, -⟩ := hR.2.1 ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩ (not_notNT_rank _ _)
  choose zf hzf using fun v => hR.2.1 ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩ (not_notNT_expert _ _)
  have hseg := k23NF_seg_of_next plan env σ₀ (N := N) (E := E) (C := C) (A := A) (T := T) hr (Nat.succ_pos N) htx
  refine k23NF_ewalk (genK23H_walk66 plan env σ₀ hS hr htx hlt hNE hz66 zf
      (fun v _ => ⟨(hzf v).1, by have := (hzf v).2.1; unfold nw at this; omega⟩) σA σB) (fun _ h => h.1)
    (fun y hy => ?_) hseg (fun _ ⟨σ'', σl, vl, wl, hvl, h0, h1, h⟩ => ?_)
  · simp only [k23HSt, List.mem_cons, List.mem_map] at hy
    rcases hy with rfl | ⟨v, -, rfl⟩
    · exact k23NF_ok_store (k23H_acc plan env σ₀ N E C A T hsym.1 _ _ _ _ _)
    · exact k23NF_ok_store (k23H_acc plan env σ₀ N E C A T hsym.2.1 _ _ _ _ _)
  · subst h
    refine k23NF_ewalk (genK23H_walk70 plan env σ₀ hr htx hlt hS.2.2.1 (σI := σI) σA σB σ'' σl z66 hvl h0 h1)
      (fun _ h => h.1) (k23NF_ok2 (k23NF_ok_hrel plan env σ₀ hr hsym hlt) (k23NF_ok_bc _ _ _ _)) hseg
      (fun _ ⟨σ₂, σ₃, h⟩ => ?_)
    subst h
    exact k23NF_ewalk (genK23H_walkR_lt plan env σ₀ hr htx (σI := σI) σA σB σ₂ σ₃ _) (fun _ h => h.1)
      (k23NF_ok1 (k23NF_ok_bc _ _ _ _)) hseg
      (fun _ ⟨σ₄, h⟩ => by subst h; exact k23NF_s71lt plan env σ₀ hr htx hsym hP hN2 hlt σA σB σ₂ σ₃ _ σ₄)

/-- Round 90N. **From the `DD:65` cursor**, `tx ≥ N`: the `DD:70` arrival and return, the `74`
arrival. -/
theorem k23NF_s65ge (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hsym : K23SymmUsed env)
    (hP : K23Plan plan N C) (hge : N ≤ tx) (σA σB : DistState) :
    K23NFS plan env σ₀ N E C A T r tx σI (.ok (q65 (factFrame N E C A T r tx σA none) σB)) := by
  have hN2 : N < 2^31 := by have := hS.2.1; omega
  have hseg := k23NF_seg_of_next plan env σ₀ (N := N) (E := E) (C := C) (A := A) (T := T) hr (Nat.succ_pos N) htx
  refine k23NF_ewalk (genK23H_walk70ge plan env σ₀ hS hσ hr htx hge (σI := σI) σA σB) (fun _ h => h.1)
    (k23NF_ok1 (k23NF_ok_bc _ _ _ _)) hseg (fun _ ⟨σ'', h⟩ => ?_)
  subst h
  refine k23NF_ewalk (genK23H_walkR_ge plan env σ₀ hr htx (σI := σI) σA σB σ'') (fun _ h => h.1)
    (k23NF_ok1 (k23NF_ok_bc _ _ _ _)) hseg (fun _ ⟨σ₄, h⟩ => ?_)
  subst h
  exact k23NF_ewalk (genK23H_walk74_ge plan env σ₀ hr htx hge (σI := σI) σA σB σ'' σ₄) (fun _ h => h.1)
    (k23NF_ok1 (k23NF_ok_sc _ _ _)) hseg
    (fun _ ⟨σ₅, h⟩ => by subst h; exact k23NF_s74ge plan env σ₀ hr htx hsym hP hN2 hge σA σB σ'' σ₄ σ₅)

/-- CANDIDATE (round 90N). **Every CTA 0 thread starts safe**: its start, the `DD:61` arrival and
return, and everything after (`k23NF_s65lt`/`k23NF_s65ge`). -/
theorem genK23NF_cta0_start {B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hNE : N ≤ E)
    (hsym : K23SymmUsed env) (hP : K23Plan plan N C) (hR : K23Range N E A B σI) :
    ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
      K23NFS plan env σ₀ N E C A T r tx σI pc := by
  intro pc hpc
  obtain ⟨p, hs⟩ := genK23_start_ok plan env σ₀ hS hσ hr (bx := 0) (by omega) htx
  rw [hs] at hpc
  cases hpc
  have hseg := k23NF_seg_of_next plan env σ₀ (N := N) (E := E) (C := C) (A := A) (T := T) hr (Nat.succ_pos N) htx
  have h65 : ∀ σA σB, K23NFS plan env σ₀ N E C A T r tx σI (.ok (q65 (factFrame N E C A T r tx σA none) σB)) :=
    fun σA σB => if hlt : tx < N then k23NF_s65lt plan env σ₀ hr htx hS hNE hsym hP hR hlt σA σB
      else k23NF_s65ge plan env σ₀ hr htx hS hσ hsym hP (by omega) σA σB
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .emit (fun σ _ => ⟨hseg _ _ _ _ _ (hc σ σ).1, _, _, (hc σ σ).1, k23NF_ok_bc _ _ _ _⟩)
    (fun σ x k _ hx v _ => ?_)
  cases hx.symm.trans (hc σ σ).1
  refine .emit (fun σ' _ => ⟨hseg _ _ _ _ _ (hc σ σ').2.1, _, _, (hc σ σ').2.1, k23NF_ok_bc _ _ _ _⟩)
    (fun σ' y k' _ hy v' _ => ?_)
  cases hy.symm.trans (hc σ σ').2.1
  exact h65 σ σ'

end Cta0

/-! ## Part 4: the CTAs `bx ≥ 1` -/

/-- Round 90N. A waiting thread with a `K23NFOk` event fires or is blocked. -/
theorem k23NF_wait {P : Type} {l : Launch P} {a : Agent} {M : Machine → Prop} {c : Config P} {x : Emission}
    {k : List (Option VeriTile.Triton.MemCell) → P} (h0 : c.pc a = some (.waiting x [] k)) (hok : K23NFOk l a M x)
    (hM : M c.toMachine) (hpend : c.pending = []) (hfl : ∀ p, ¬ InFlight c.trace p) (hw : a.within a) :
    (∃ next, step l c (.agent a) next) ∨
      ∃ h t k', Cursor.waiting x [] k = .waiting h t k' ∧ (∀ y ∈ h :: t, y.actor.within a) ∧
        BlockedGroup l a c.toMachine (h :: t) := by
  have hord : ¬ PendingFence c.toMachine x := by
    rintro (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) <;> simp [hpend] at ho
  have hown : ∀ y ∈ [x], y.actor.within a := fun y hy => by
    simp only [List.mem_singleton] at hy; subst hy; rw [hok.1]; exact hw
  rcases (hok.2.2 c.toMachine hM).2 with ⟨mem, pend, v, hf⟩ | ⟨hd, cc, cmp, n, md, actual, he, hcnt, hn⟩
  · exact .inl ⟨_, .fire h0 hown (.cons hok.2.1 (fun _ p _ _ => hfl p) hord hf (.nil _))⟩
  · exact .inr ⟨x, [], k, rfl, hown, [], x, [], c.toMachine, [], rfl, .nil _, hok.2.1, fun _ p _ _ => hfl p,
      .inr ⟨cc, cmp, n, md, actual, hd, he, hcnt, hn⟩⟩

section Rest
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 90N). **No thread of a CTA `bx ≥ 1` is stuck**, in every run from `σI`. Its
program states are 89A's `K23PcB`; each ready segment runs (`genK23_segB_ok`, and 89B's
`genK23_tailB_seg0_x` for the tail of thread `0`), and each `DD:114` half fires or is blocked. -/
theorem genK23NF_rest {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σI : DistState} (hR : K23Range N E A B σI)
    (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched c)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) :
    ∀ cursor, c.pc (genAgent r bx tx) = some cursor →
      (∃ next, step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r bx tx)) next) ∨
      ∃ h t k, cursor = .waiting h t k ∧ (∀ x ∈ h :: t, x.actor.within (genAgent r bx tx)) ∧
        BlockedGroup (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c.toMachine (h :: t) := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨p, hs⟩ := genK23_start_ok plan env σ₀ hS hσ hr hbx htx
  have hbI : ∀ j < T, ∃ b, (σI.cell (itrAddr N r j (bx - 1))).readAs .bool = some b := hb r (bx - 1) hr (by omega)
  have hxI := hx r bx tx hr h1 hbx htx
  have hpend := genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) run
  have hfl := k23_not_inFlight (genK23_noInit_trace plan env σ₀ hN run)
  have hw : (genAgent r bx tx).within (genAgent r bx tx) := by simp [genAgent, Agent.within]
  have seg : ∀ pc σ', c.pc (genAgent r bx tx) = some (.ready pc) →
      (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).run c.mem = some σ' →
      ∃ next, step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r bx tx)) next :=
    fun pc σ' hpc h => ⟨_, .segment hpc rfl (k23NF_owner plan env σ₀ hr hbx htx pc)
      (fun q hq => ⟨k23NF_acc plan env σ₀ hN run hr hbx htx pc hpc q hq, hfl q⟩) h⟩
  have segOk : ∀ pc, c.pc (genAgent r bx tx) = some (.ready pc) → (tx ≠ 0 ∨ pc ≠ .ok (qB115 N E C A T r bx tx)) →
      ∃ next, step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r bx tx)) next := fun pc hpc h0 =>
    let ⟨_, h⟩ := genK23_segB_ok plan env σ₀ hN hS hTC hr h1 hbx htx hs hbI hxI run hpc h0
    seg _ _ hpc h
  intro cursor hpc
  rcases genK23_pcB_run plan env σ₀ hN hS hTC hr h1 hbx htx hs hbI hxI run with
    ⟨e, hx0⟩ | e | e | e | e | e <;> rw [e] at hpc <;> cases hpc
  · obtain ⟨_, h⟩ := genK23_startB_seg_ok plan env σ₀ hN hS hTC hr h1 hbx htx hs
      (fun j hj => by rw [genK23_itr_frameS plan env σ₀ hN run (not_notItr_itr N r j (bx - 1))]; exact hbI j hj)
      (fun k => by rw [hx0 k]; exact hxI k)
    exact .inl (seg _ _ e h)
  · exact k23NF_wait e (k23NF_ok_sc (M := fun _ => True) _ _ _) trivial hpend hfl hw
  · exact .inl (seg _ _ e (genK23_seg114_ok plan env σ₀ hr hbx htx _).choose_spec)
  · exact k23NF_wait e (k23NF_ok_sc (M := fun _ => True) _ _ _) trivial hpend hfl hw
  · by_cases h0 : tx = 0
    · subst h0
      obtain ⟨m, hm, -⟩ := genK23_tailB_seg0_x plan env σ₀ hN hS hP hNE hro hTC hR run
        (genK23J_linkB plan env σ₀ hS run) hr h1 hbx hbI (genK23F_exch hS hsu r bx hr h1 hbx) e
      exact .inl (seg _ _ e hm)
    · exact .inl (segOk _ e (.inl h0))

end Rest

/-! ## Part 5: no fault, and `ImplementsAll` without `hf` -/

section Final
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 90N). **`hf`: no run of the generated K23 launch reaches a `Fault`.** For every
`N`, `E`, `C`, `A`, `T`, `B`, fill plan, environment and launch state with `N` ranks, and every
initial memory `σI` meeting the named premises (each a premise of 92M's table), no reachable
configuration is a `Fault`: there is no pending transfer, and every thread with a cursor has a step
or waits on a blocked group of its own. -/
theorem genK23N_noFault {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σI : DistState} (hR : K23Range N E A B σI)
    (hWI : K23WordInit N σI) (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) :
    ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f := by
  intro sched f run
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  rintro (⟨a, cursor, hpc, hns, hm⟩ | ⟨o, ho, -⟩)
  · obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach run).1 _ _ hpc)
    obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
    have key : (∃ next, step (genK23Launch plan env σ₀ N E C A T) f (.agent (genAgent r bx tx)) next) ∨
        ∃ h t k, cursor = .waiting h t k ∧ (∀ x ∈ h :: t, x.actor.within (genAgent r bx tx)) ∧
          BlockedGroup (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) f.toMachine (h :: t) := by
      by_cases h0 : bx = 0
      · subst h0
        have hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI)
            sched c → k23NFG0 N E A r tx σI c.mem := fun _ _ run =>
          ⟨genK23H_ntAt plan env σ₀ hN run, (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r tx hr htx _ _ run).2⟩
        have hM : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σI)
            sched c → k23NFM N c.toMachine := fun sched c run d t hd ht =>
          let ⟨n, hc, hn⟩ := genK23S5_word_read plan env σ₀ hN hS hP hNE hR hWI sched c run d t hd ht
          ⟨n, hn, hc⟩
        have inv := k23NF_inv_run hG hM (genK23NF_cta0_start plan env σ₀ hr htx hS hσ hNE hsym hP hR) sched f run
        exact k23NF_gen_notStuck plan env σ₀ hN run hr hbx htx inv (hG _ _ run) (hM _ _ run) cursor hpc
      · exact genK23NF_rest plan env σ₀ hS hσ hP hNE hTC hro hR hsu hb hx run hr (by omega) hbx htx cursor hpc
    rcases key with hstep | ⟨h, t, k, rfl, hown, hbl⟩
    · exact hns hstep
    · exact hm ⟨hown, hbl⟩
  · rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) run] at ho
    exact absurd ho List.not_mem_nil

/-- CANDIDATE (round 90N). **`genK23F_implementsAll` with `hf` discharged** (by `genK23N_noFault`):
the wrapper of the generated K23 launch implements the hand post and the channel-prefix post on
every run, and the generated launch `Completes`, under 92M's premise table with `hf` removed. -/
theorem genK23N_implementsAll {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hg : K23GridRank env N)
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env) (hcl : K23S5CellsNR env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N)
    (hin : K23IInput N (k23ICount R) σI) (hcr : K23SmCountRange N (k23ICount R))
    (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) ∧
    Completes (genK23Launch plan env σ₀ N E C A T) σI :=
  genK23F_implementsAll plan env σ₀ R hC hg hS hσ hP hNE hTC hsym hcl hro h128 hR hWI hσI hin hcr hsu hb hx
    (genK23N_noFault plan env σ₀ hS hσ hP hNE hTC hsym hro hR hWI hsu hb hx)

end Final

/-! ## Part 6: the witness at `N = 2` -/

/-- CANDIDATE (round 90N). **The witness** on 92M's witness (`genK23F_witness`: `N = E = 2`,
`C = A = T = B = 1`, plan `k23N2Plan`, environment `k23FEnv e`, launch state `k23Mem2`, memory
`k23FMem`, routing `k23FRouting`): every premise of `genK23N_noFault` holds, so no run faults;
`genK23N_implementsAll` applies; and one run completes with a non-empty history and no race, so
the no-fault statement is not about an empty set of runs. -/
theorem genK23N_witness (e : Dist.Launch Unit) :
    (∀ sched f, Run (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1).initial k23FMem) sched f →
      ¬ Fault (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) f) ∧
    ImplementsAll (k23WrapLaunch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) k23FMem (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState 2 1 k23FRouting (k23IView (k23IAddr 2 1) f.mem) ∧
      ∀ (c : Fin 1) (s d : Fin 2),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 1) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 1) k23FMem) 1 1 s.val d.val c.val)) ∧
    ∃ sched f, Run (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1).initial k23FMem) sched f ∧
      Complete f ∧ f.history ≠ [] ∧
      ¬ Fault (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) f := by
  obtain ⟨hg, hS, hσ, hP, hNE, hTC, hsym, hcl, hro, h128, hR, hWI, hσI, hin, hcr, hsu, hb, hx,
    sched, f, run, hc, hne, -⟩ := genK23F_witness e
  have hnf := genK23N_noFault k23N2Plan (k23FEnv e) k23Mem2 hS hσ hP hNE hTC hsym hro hR hWI hsu hb hx
  exact ⟨hnf, (genK23N_implementsAll k23N2Plan (k23FEnv e) k23Mem2 k23FRouting (by norm_num) hg hS hσ hP hNE hTC hsym
    hcl hro h128 hR hWI hσI hin hcr hsu hb hx).1, sched, f, run, hc, hne, hnf sched f run⟩

#axiomsClean k23NF_inv_step
#axiomsClean k23NF_inv_run
#axiomsClean k23NF_notStuck
#axiomsClean k23NF_ewalk
#axiomsClean genK23NF_cta0_start
#axiomsClean genK23NF_rest
#axiomsClean genK23N_noFault
#axiomsClean genK23N_implementsAll
#axiomsClean genK23N_witness
#print axioms genK23N_noFault
#print axioms genK23N_witness

end VeriTile.Bench.DeepEP.GeneratedK23
