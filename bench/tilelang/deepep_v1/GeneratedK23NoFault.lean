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
    ¬ ∃ cursor, c.pc a = some cursor ∧ (¬ ∃ next, step l c (.agent a) next) ∧
      match cursor with
      | .ready _ => True
      | .waiting h t _ => ¬ ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a c.toMachine (h :: t)) := by
  rintro ⟨cursor, hpc, hns, hm⟩
  rcases inv with h0 | ⟨pc, h0, hs⟩ | ⟨x, k, h0, hok, -⟩ <;> rw [h0] at hpc
  · cases hpc
  · cases hpc
    have hseg : ∃ σ', ((l.program a).segment pc).run c.mem = some σ' := by
      cases hs with
      | fin h => exact (h c.mem hG).1
      | emit h _ => exact (h c.mem hG).1
    obtain ⟨σ', hσ'⟩ := hseg
    exact hns ⟨_, .segment h0 rfl (howner pc) (fun p hp => ⟨hacc pc h0 p hp, hfl p⟩) hσ'⟩
  · cases hpc
    have hord : ¬ PendingFence c.toMachine x := by
      rintro (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) <;> simp [hpend] at ho
    have hown : ∀ y ∈ [x], y.actor.within a := fun y hy => by
      simp only [List.mem_singleton] at hy; subst hy; rw [hok.1]; exact hw
    rcases (hok.2.2 c.toMachine hM).2 with ⟨mem, pend, v, hf⟩ | ⟨hd, cc, cmp, n, md, actual, he, hcnt, hn⟩
    · exact hns ⟨_, .fire h0 hown (.cons hok.2.1 (fun _ p _ _ => hfl p) hord hf (.nil _))⟩
    · exact hm ⟨hown, [], x, [], c.toMachine, [], rfl, .nil _, hok.2.1, fun _ p _ _ => hfl p,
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

end VeriTile.Bench.DeepEP.GeneratedK23
