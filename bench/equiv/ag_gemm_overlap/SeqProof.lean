import bench.equiv.ag_gemm_overlap.SeqLaunch
import VeriTile.Staging.Dist.TritonDistProgram

/-! All-schedules verification of the non-overlapped (`allgather` then `GEMM`) multi-rank
launch `seqLaunch` (#255, V3.7).

Every reachable configuration `s` of `seqLaunch g w` projects (by erasing K17 consumer steps)
to a real reachable configuration `u` of `g.t07Launch w` via a strictly monotone history
embedding `emb`:
- Producer-producer `DRF` and producer/pending `¬ Fault` are inherited directly from
  `g.t07_drf` and `g.t07_no_fault` via `hb_lift`.
- Producer-consumer `DRF` holds because every K17 CTA waits on ALL `g.w` source shards'
  `ready` words (`0 .. g.w - 1`) before running `seqGemmSegment`, establishing
  `DeliveredAt → waitEvent → seqGemmSegment` in `HB` for every remote shard.
- Consumer-consumer `DRF` holds by `g.tileWriteSet_disjoint` and same-CTA program order.
- `CanCompleteFromEveryPrefix` lifts a `g.t07Launch w` completion continuation (erasing K17
  steps) to drain all producers and pending transfers, then runs every K17 CTA through its
  `g.w` waits and `seqGemmSegment`.
- `ImplementsAll` establishes exact output equality against signed S7.1 `allGatherGemm`. -/

namespace VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Bench.T07.PersistentTurns
open VeriTile.Bench.T07.RelayOrder

open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

noncomputable section
open scoped Classical
set_option maxHeartbeats 1200000

/-! ### Section 1: Helpers for runs, deliveries, and cursor lifting -/

private theorem catRun {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (h1 : Run l s cs t) (h2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction h1 with
  | nil _ => exact h2
  | cons st _ ih => exact .cons st (ih h2)

private theorem forall₂_append {α β : Type} {R : α → β → Prop} {xs₁ xs₂ : List α} {ys₁ ys₂ : List β}
    (h1 : List.Forall₂ R xs₁ ys₁) (h2 : List.Forall₂ R xs₂ ys₂) :
    List.Forall₂ R (xs₁ ++ xs₂) (ys₁ ++ ys₂) := by
  induction h1 with
  | nil => exact h2
  | cons h _ ih => exact .cons h ih

private theorem sameLocal_refl (a : Agent) (σ : DistState) : DistState.SameLocal a σ σ := rfl

private theorem sameLocal_trans' {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have hr := (by simpa using congrArg BlockState.regs h12 : (σ₁.view a).regs = (σ₂.view a).regs).trans
    (by simpa using congrArg BlockState.regs h23)
  have hp := (by simpa using congrArg BlockState.pids h12 : (σ₁.view a).pids = (σ₂.view a).pids).trans
    (by simpa using congrArg BlockState.pids h23)
  have hu := (by simpa using congrArg BlockState.undef h12 : (σ₁.view a).undef = (σ₂.view a).undef).trans
    (by simpa using congrArg BlockState.undef h23)
  have hn := (by simpa using congrArg BlockState.numPids h12 : (σ₁.view a).numPids = (σ₂.view a).numPids).trans
    (by simpa using congrArg BlockState.numPids h23)
  cases h1 : σ₁.view a; cases h3 : σ₃.view a
  rw [h1, h3] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem k17StartGuard_of_sameLocal {g : GlobalShape} {dst : Fin g.w} {pid : Nat}
    {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    g.k17StartGuard dst pid (σ₁.view a) ↔ g.k17StartGuard dst pid (σ₂.view a) := by
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by unfold DistState.SameLocal at hl; simpa using congrArg BlockState.regs hl
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by unfold DistState.SameLocal at hl; simpa using congrArg BlockState.pids hl
  unfold GlobalShape.k17StartGuard; rw [hp, hr]

private theorem foldl_put_frame (w : CellWrites) (xs : List (Addr × MemCell)) (s : DistState)
    (p : Addr) (haway : ∀ pv ∈ xs, p ≠ pv.1) :
    (xs.foldl (fun acc (q, v) => w.put acc q v) s).cell p = s.cell p := by
  induction xs generalizing s with
  | nil => rfl
  | cons pv rest ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun x hx => haway x (List.mem_cons_of_mem _ hx))]
    exact w.read_other _ _ _ _ (haway pv (List.mem_cons_self ..))

private theorem foldl_put_sameLocal (w : CellWrites) (xs : List (Addr × MemCell)) (s : DistState) (a : Agent) :
    DistState.SameLocal a s (xs.foldl (fun acc (q, v) => w.put acc q v) s) := by
  induction xs generalizing s with
  | nil => exact sameLocal_refl a s
  | cons pv rest ih =>
    simp only [List.foldl_cons]
    exact sameLocal_trans' (w.local_frame s pv.1 pv.2 a) (ih _)

private theorem foldl_put_hit (w : CellWrites) (dst : Nat → Addr) (val : Nat → MemCell)
    (ks : List Nat) (s : DistState) (p : Addr) (v : MemCell)
    (hagree : ∀ k ∈ ks, dst k = p → val k = v)
    (hhit : (∃ k ∈ ks, dst k = p) ∨ s.cell p = v) :
    (ks.foldl (fun acc k => w.put acc (dst k) (val k)) s).cell p = v := by
  induction ks generalizing s with
  | nil => simpa using hhit
  | cons k rest ih =>
    simp only [List.foldl_cons]
    apply ih _ (fun j hj => hagree j (List.mem_cons_of_mem _ hj))
    by_cases heq : dst k = p
    · right; rw [heq, w.read_same]; exact hagree k (List.mem_cons_self ..) heq
    · rw [w.read_other _ _ _ _ (Ne.symm heq)]
      rcases hhit with ⟨j, hj, hjp⟩ | hs
      · rcases List.mem_cons.mp hj with rfl | hj'
        · exact False.elim (heq hjp)
        · exact Or.inl ⟨j, hj', hjp⟩
      · exact Or.inr hs

private theorem zipKeys {α β γ : Type} (ks : List α) (f : α → β) (h : α → γ) :
    (ks.map f).zip (ks.map h) = ks.map (fun k => (f k, h k)) := by
  induction ks with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem deliverMemory_sliceTransfer (g : GlobalShape) (w : CellWrites)
    (aIn : Nat → Nat → Nat → ℝ) (m : Machine) (o : Outstanding)
    (dst src : Fin g.w) (b : Bump) (old : Nat)
    (htr : o.transfer = g.sliceTransfer dst src)
    (hval : o.values = some (g.slicePayload aIn src.val))
    (hb : o.transfer.completion = some b) :
    (∀ p, p ≠ g.readyCell dst.val src.val → p ∉ g.sliceCells dst.val src.val →
      (deliverMemory w m o b old).cell p = m.mem.cell p) ∧
    (deliverMemory w m o b old).cell (g.readyCell dst.val src.val) = MemCell.of .nat g.value ∧
    (∀ row < g.rows, ∀ k < g.K,
      (deliverMemory w m o b old).cell (g.aCell dst.val (src.val * g.rows + row) k) =
        MemCell.of .fp16 (some (aIn src.val row k))) ∧
    (∀ a, DistState.SameLocal a m.mem (deliverMemory w m o b old)) := by
  have hbEq : b = ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ := by
    rw [htr, g.sliceTransfer_completion] at hb; exact (Option.some.inj hb).symm
  have hdst : o.transfer.dst = g.sliceCells dst.val src.val := by rw [htr, g.sliceTransfer_dst]
  subst hbEq
  have hdm : deliverMemory w m o ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ old =
      w.put ((List.range g.sliceSize).foldl
        (fun acc off => w.put acc ⟨.global dst.val, "A", src.val * g.sliceSize + off⟩
          (MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))) m.mem)
        (g.readyCell dst.val src.val) (MemCell.of .nat g.value) := by
    unfold deliverMemory bumpMem
    rw [hval, hdst]
    simp only [Option.getD_some, GlobalShape.sliceCells, GlobalShape.slicePayload, SignalOp.apply,
      zipKeys, List.foldl_map]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro p hneR hnotS
    rw [hdm, w.read_other _ _ _ _ hneR]
    have hfold : (List.range g.sliceSize).foldl
        (fun acc off => w.put acc ⟨.global dst.val, "A", src.val * g.sliceSize + off⟩
          (MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))) m.mem =
        ((List.range g.sliceSize).map fun off =>
          (⟨.global dst.val, "A", src.val * g.sliceSize + off⟩,
           MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))).foldl
          (fun acc (q, v) => w.put acc q v) m.mem := by
      rw [List.foldl_map]
    rw [hfold]
    apply foldl_put_frame
    rintro pv hpv
    obtain ⟨off, hoff, rfl⟩ := List.mem_map.mp hpv
    intro heq; apply hnotS; rw [heq]
    exact List.mem_map.mpr ⟨off, hoff, rfl⟩
  · rw [hdm, w.read_same]
  · intro row hrow k hk
    have hneR : g.aCell dst.val (src.val * g.rows + row) k ≠ g.readyCell dst.val src.val := by
      intro h; exact (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region h)
    rw [hdm, w.read_other _ _ _ _ hneR]
    have hoff : row * g.K + k < g.sliceSize := by
      unfold GlobalShape.sliceSize
      have h1 : (row + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right _ hrow
      rw [Nat.add_mul, one_mul] at h1; omega
    have hcellEq : (⟨.global dst.val, "A", src.val * g.sliceSize + (row * g.K + k)⟩ : Addr) =
        g.aCell dst.val (src.val * g.rows + row) k := by
      unfold GlobalShape.aCell GlobalShape.sliceSize
      congr 1; rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    apply foldl_put_hit w
      (fun off => ⟨.global dst.val, "A", src.val * g.sliceSize + off⟩)
      (fun off => MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))
      (List.range g.sliceSize) m.mem _ _
    · intro off _ heq
      have hoffEq : src.val * g.sliceSize + off = (src.val * g.rows + row) * g.K + k :=
        congrArg Addr.offset heq
      have hoff' : off = row * g.K + k := by
        unfold GlobalShape.sliceSize at hoffEq
        rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc] at hoffEq
        omega
      subst hoff'
      have hdiv : (row * g.K + k) / g.K = row := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
      have hmod : (row * g.K + k) % g.K = k := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
      rw [hdiv, hmod]
    · exact Or.inl ⟨row * g.K + k, List.mem_range.mpr hoff, hcellEq⟩
  · intro a
    rw [hdm]
    have hfold : (List.range g.sliceSize).foldl
        (fun acc off => w.put acc ⟨.global dst.val, "A", src.val * g.sliceSize + off⟩
          (MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))) m.mem =
        ((List.range g.sliceSize).map fun off =>
          (⟨.global dst.val, "A", src.val * g.sliceSize + off⟩,
           MemCell.of .fp16 (some (aIn src.val (off / g.K) (off % g.K))))).foldl
          (fun acc (q, v) => w.put acc q v) m.mem := by
      rw [List.foldl_map]
    rw [hfold]
    exact sameLocal_trans' (foldl_put_sameLocal w _ m.mem a) (w.local_frame _ _ _ a)

private theorem deliverMemory_nonC_agree (w : CellWrites) (m₁ m₂ : Machine) (o₁ o₂ : Outstanding)
    (b : Bump) (old : Nat)
    (htr : o₁.transfer = o₂.transfer) (hval : o₁.values = o₂.values)
    (hsome : o₁.values.isSome = Bool.true)
    (hagree : ∀ p : Addr, p.region ≠ "C" → m₁.mem.cell p = m₂.mem.cell p) :
    ∀ p : Addr, p.region ≠ "C" → (deliverMemory w m₁ o₁ b old).cell p = (deliverMemory w m₂ o₂ b old).cell p := by
  intro p hp
  obtain ⟨vs, hvs⟩ := Option.isSome_iff_exists.mp hsome
  have hvs2 : o₂.values = some vs := hval ▸ hvs
  have hfold : ∀ (xs : List (Addr × MemCell)) (s₁ s₂ : DistState),
      (∀ q : Addr, q.region ≠ "C" → s₁.cell q = s₂.cell q) →
      ∀ q : Addr, q.region ≠ "C" →
        (xs.foldl (fun acc (a, v) => w.put acc a v) s₁).cell q =
          (xs.foldl (fun acc (a, v) => w.put acc a v) s₂).cell q := by
    intro xs
    induction xs with
    | nil => intro s₁ s₂ h q hq; exact h q hq
    | cons av rest ih =>
      intro s₁ s₂ h q hq
      simp only [List.foldl_cons]
      apply ih _ _ _ q hq
      intro r hr
      by_cases heq : r = av.1
      · subst heq; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ heq, w.read_other _ _ _ _ heq]; exact h r hr
  unfold deliverMemory
  rw [hvs, hvs2, htr]
  simp only [Option.getD_some]
  cases hc : b.counter with
  | word q =>
    unfold bumpMem; simp only [hc]
    by_cases hpeq : p = q
    · subst hpeq; rw [w.read_same, w.read_same]
    · rw [w.read_other _ _ _ _ hpeq, w.read_other _ _ _ _ hpeq]
      exact hfold _ _ _ hagree p hp
  | phase _ _ | rendezvous _ | delivered _ =>
    unfold bumpMem; simp only [hc]
    exact hfold _ _ _ hagree p hp

/-- Lift a `Cursor T07PC` into `Cursor SeqPC` by wrapping PCs in `SeqPC.prod`. -/
def liftCursor : Cursor T07PC → Cursor SeqPC
  | .ready pc => .ready (.prod pc)
  | .waiting h t k => .waiting h t (fun vs => .prod (k vs))

private theorem liftCursor_next (nx : Next T07PC) :
    (liftNext nx).cursor = nx.cursor.map liftCursor := by
  cases nx <;> rfl

/-- Matching relation between a producer occurrence in `u.history` and its image in `s.history`. -/
def histMatches (emb : List Nat) (x : Occurrence) (oy : Option Occurrence) : Prop :=
  match x with
  | .segment a rd wr => oy = some (.segment a rd wr)
  | .issued a e => oy = some (.issued a e)
  | .delivered a t st => ∃ hst : st < emb.length, oy = some (.delivered a t (emb[st]'hst))

/-- Predicate classifying every K17 occurrence in `seqLaunch`'s history. -/
def K17Occ (g : GlobalShape) (h : History) (idx : Nat) : Prop :=
  (∃ (dst : Fin g.w) (pid : Fin g.activeCtas) (q : Nat), q < g.w ∧
    h[idx]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩)) ∨
  (∃ (dst : Fin g.w) (pid : Fin g.activeCtas) (rd wr : Set Addr),
    h[idx]? = some (.segment (g.k17Agent dst pid) rd wr) ∧
    ((rd = ∅ ∧ wr = ∅) ∨
     (rd ⊆ ctaReadAddrs g dst pid ∧ wr ⊆ ctaWriteAddrs g dst pid ∧
      ∀ q < g.w, ∃ iw < idx,
        h[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩))))

/-- A slice writer has already fired its `.initiate` event. -/
def writerPastInit (pc : Option (Cursor T07PC)) : Prop :=
  pc = some (.ready .k18Done) ∨ pc = some (.ready .intraDone) ∨
  pc = some (.ready .relayPutDone) ∨ pc = none

/-- Control state of K17 CTA `(dst, pid)` in `seqLaunch`. -/
inductive SeqK17Ctrl (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) (init : DistState)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (s : Config SeqPC) : Prop where
  | atGather (q : Nat) (hq : q ≤ g.w)
      (hpc : s.pc (g.k17Agent dst pid) = some (.ready (.gather q)))
      (hloc : DistState.SameLocal (g.k17Agent dst pid) init s.mem)
      (hwaited : ∀ r < q, ∃ iw < s.history.length,
        s.history[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent r, .noValue⟩))
      (hpub : ∀ (r : Nat) (hr : r < q), g.SlicePublished dst ⟨r, Nat.lt_of_lt_of_le hr hq⟩ s.history)
  | waitingGather (q : Nat) (hq : q < g.w)
      (hpc : s.pc (g.k17Agent dst pid) = some (.waiting ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ []
        (fun _ => .gather (q + 1))))
      (hloc : DistState.SameLocal (g.k17Agent dst pid) init s.mem)
      (hwaited : ∀ r < q, ∃ iw < s.history.length,
        s.history[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent r, .noValue⟩))
      (hpub : ∀ (r : Nat) (hr : r < q), g.SlicePublished dst ⟨r, Nat.lt_trans hr hq⟩ s.history)
  | retired
      (hpc : s.pc (g.k17Agent dst pid) = none)
      (hC : ∀ turn < (g.shape dst).ctaTurns pid.val,
        let t := (g.shape dst).tileId pid.val turn
        ∀ (i : Fin g.bm) (j : Fin g.bn),
          (g.shape dst).offM t + i.val < g.M → (g.shape dst).offN t + j.val < g.N →
          s.mem.cell (g.cCell dst.val ((g.shape dst).offM t + i.val) ((g.shape dst).offN t + j.val)) =
            g.expectedC aIn bIn dst.val ((g.shape dst).offM t + i.val) ((g.shape dst).offN t + j.val))

private theorem list_pairwise_lt_getElem {xs : List Nat} (hp : xs.Pairwise (· < ·))
    {i j : Nat} (hi : i < xs.length) (hj : j < xs.length) (hlt : i < j) :
    xs[i]'hi < xs[j]'hj := by
  exact List.pairwise_iff_getElem.mp hp i j hi hj hlt

private theorem list_pairwise_lt_inj {xs : List Nat} (hp : xs.Pairwise (· < ·))
    {i j : Nat} (hi : i < xs.length) (hj : j < xs.length) (heq : xs[i]'hi = xs[j]'hj) :
    i = j := by
  rcases Nat.lt_trichotomy i j with h | rfl | h
  · exact False.elim ((Nat.ne_of_lt (list_pairwise_lt_getElem hp hi hj h)) heq)
  · rfl
  · exact False.elim ((Nat.ne_of_lt (list_pairwise_lt_getElem hp hj hi h)) heq.symm)

private theorem list_pairwise_append_singleton {xs : List Nat} {n : Nat}
    (hp : xs.Pairwise (· < ·)) (hbound : ∀ x ∈ xs, x < n) :
    (xs ++ [n]).Pairwise (· < ·) := by
  rw [List.pairwise_append]
  refine ⟨hp, List.pairwise_singleton _ _, fun x hx y hy => ?_⟩
  simp only [List.mem_singleton] at hy; subst hy
  exact hbound x hx

/-- Predicate indicating `relayWaitAgent src dst` has not yet fired its `relayBook.release` bump. -/
private def relayWaitNotBumped (g : GlobalShape) (src dst : Fin g.w) (c : Option (Cursor T07PC)) : Prop :=
  c = some (.ready .relayWait) ∨
  (∃ k, c = some (.waiting ⟨g.relayWaitAgent src dst,
      .wait (.word (g.readyCell (relayRank g.n g.l g.posL dst src).val src.val)) .eq g.value (.shmem .acquire),
      .noValue⟩ [] k)) ∨
  c = some (.ready .relayMark) ∨
  (∃ k, c = some (.waiting ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩ [] k))

private theorem markUnique_append_nonAdd {h : History} {x : Occurrence}
    (hu : ∀ (i j : Nat) (ei ej : Agent × Event) (bi bj : Bump),
      (h[i]? >>= Occurrence.event?) = some ei → ei.2.bump? = some bi → bi.op = .add →
      (h[j]? >>= Occurrence.event?) = some ej → ej.2.bump? = some bj → bj.op = .add →
      bi.counter = bj.counter → i = j)
    (hnon : ∀ e b, x.event? = some e → e.2.bump? = some b → b.op ≠ .add) :
    ∀ (i j : Nat) (ei ej : Agent × Event) (bi bj : Bump),
      ((h ++ [x])[i]? >>= Occurrence.event?) = some ei → ei.2.bump? = some bi → bi.op = .add →
      ((h ++ [x])[j]? >>= Occurrence.event?) = some ej → ej.2.bump? = some bj → bj.op = .add →
      bi.counter = bj.counter → i = j := by
  intro i j ei ej bi bj hi hbi hopi hj hbj hopj hceq
  have hli : i < h.length := by
    by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at hi
    cases hs : i - h.length with
    | zero => rw [hs] at hi; simp only [List.getElem?_cons_zero, Option.bind_some] at hi; exact hnon ei bi hi hbi hopi
    | succ _ => rw [hs] at hi; simp at hi
  have hlj : j < h.length := by
    by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at hj
    cases hs : j - h.length with
    | zero => rw [hs] at hj; simp only [List.getElem?_cons_zero, Option.bind_some] at hj; exact hnon ej bj hj hbj hopj
    | succ _ => rw [hs] at hj; simp at hj
  rw [List.getElem?_append_left hli] at hi
  rw [List.getElem?_append_left hlj] at hj
  exact hu i j ei ej bi bj hi hbi hopi hj hbj hopj hceq

private theorem markFresh_append_nonAdd {h : History} {x : Occurrence} {w0 : Addr}
    (hf : ∀ (i : Nat) (ei : Agent × Event) (bi : Bump),
      (h[i]? >>= Occurrence.event?) = some ei → ei.2.bump? = some bi → bi.op = .add →
      bi.counter ≠ .word w0)
    (hnon : ∀ e b, x.event? = some e → e.2.bump? = some b → b.op ≠ .add) :
    ∀ (i : Nat) (ei : Agent × Event) (bi : Bump),
      ((h ++ [x])[i]? >>= Occurrence.event?) = some ei → ei.2.bump? = some bi → bi.op = .add →
      bi.counter ≠ .word w0 := by
  intro i ei bi hi hbi hopi
  by_cases hli : i < h.length
  · rw [List.getElem?_append_left hli] at hi; exact hf i ei bi hi hbi hopi
  · rw [List.getElem?_append_right (Nat.le_of_not_lt hli)] at hi
    cases hs : i - h.length with
    | zero => rw [hs] at hi; simp only [List.getElem?_cons_zero, Option.bind_some] at hi; exact False.elim (hnon ei bi hi hbi hopi)
    | succ _ => rw [hs] at hi; simp at hi

/-- Combined projection + data/slice + K17 inductive invariant for `seqLaunch g w`. -/
structure SeqInv (g : GlobalShape) (w : CellWrites) (aIn bIn : Nat → Nat → Nat → ℝ)
    (init : DistState) (s : Config SeqPC) (u : Config T07PC) (emb : List Nat) : Prop where
  uReach : ∃ sched_u, Run (g.t07Launch w) ((g.t07Launch w).initial init) sched_u u
  embLen : emb.length = u.history.length
  embMono : emb.Pairwise (· < ·)
  embBound : ∀ idx ∈ emb, idx < s.history.length
  cellsNonC : ∀ p : Addr, p.region ≠ "C" → s.mem.cell p = u.mem.cell p
  nonK17PC : ∀ a, (∀ dst pid, a ≠ g.k17Agent dst pid) → s.pc a = (u.pc a).map liftCursor
  uK17Start : ∀ dst pid, u.pc (g.k17Agent dst pid) = some (.ready .k17Start)
  histEmb : ∀ (k : Nat) (hk : k < u.history.length),
    histMatches emb (u.history[k]'hk) (s.history[emb[k]'(embLen ▸ hk)]?)
  histClass : ∀ idx < s.history.length,
    (∃ (k : Nat) (hk : k < u.history.length), emb[k]'(embLen ▸ hk) = idx) ∨ K17Occ g s.history idx
  pendRel : List.Forall₂
    (fun os ou => os.owner = ou.owner ∧ os.transfer = ou.transfer ∧ os.values = ou.values ∧
      ∃ hst : ou.start < emb.length, os.start = emb[ou.start]'hst)
    s.pending u.pending
  noFence : ∀ x ∈ s.history, ∀ a m, x.event? ≠ some (a, .fence m)
  noProdC : ∀ (k : Nat) (hk : k < u.history.length),
    (∀ a rd wr, u.history[k]'hk = .segment a rd wr → rd = ∅ ∧ wr = ∅) ∧
    (∀ p kd m, (u.history[k]'hk).access p kd m → p.region ≠ "C") ∧
    (∀ e c m, (u.history[k]'hk).event? = some e → e.2.releaseOf? = some (c, m) → ∀ q, c = .word q → q.region ≠ "C") ∧
    (∀ e b, (u.history[k]'hk).event? = some e → e.2.bump? = some b → b.op = .add → ∃ q, b.counter = .word q ∧ q.region = "t07_relay_stream") ∧
    (∀ a e, u.history[k]'hk = .issued a e → ∀ q kd m, (kd, q, m) ∈ e.event.accesses → kd.writes = Bool.true →
      q.region ≠ "A" ∧ q.region ≠ "B" ∧ q.region ≠ "ready" ∧ ∃ b, e.event.bump? = some b ∧ b.op = .add ∧ b.counter = .word q)
  localA : ∀ (r : Fin g.w) row, row < g.rows → ∀ k < g.K,
    s.mem.cell (g.aCell r.val (r.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn r.val row k))
  localB : ∀ (r : Fin g.w) col, col < g.N → ∀ k < g.K,
    s.mem.cell (g.bCell r.val col k) = MemCell.of .fp16 (some (bIn r.val col k))
  readyVal : ∀ (dst src : Fin g.w),
    s.mem.cell (g.readyCell dst.val src.val) = MemCell.of .nat (if g.SlicePublished dst src s.history then g.value else 0)
  sliceData : ∀ (dst src : Fin g.w), g.SlicePublished dst src s.history →
    ∀ row < g.rows, ∀ k < g.K,
      s.mem.cell (g.aCell dst.val (src.val * g.rows + row) k) = MemCell.of .fp16 (some (aIn src.val row k))
  pendSpec : ∀ o ∈ s.pending, ∃ (dst src : Fin g.w), src ≠ dst ∧
    o.owner = g.sliceWriter dst src ∧ o.transfer = g.sliceTransfer dst src ∧
    o.values = some (g.slicePayload aIn src.val) ∧ ¬ g.SliceDelivered dst src s.history
  delivSpec : ∀ (i : Nat) (a : Agent) (tr : Transfer) (st : Nat),
    s.history[i]? = some (.delivered a tr st) →
    ∃ (dst src : Fin g.w), src ≠ dst ∧ a = g.sliceWriter dst src ∧ tr = g.sliceTransfer dst src
  delivUnique : ∀ (dst src : Fin g.w) (i j : Nat),
    g.DeliveredAt dst src s.history i → g.DeliveredAt dst src s.history j → i = j
  writerIff : ∀ (dst src : Fin g.w), src ≠ dst →
    (writerPastInit (u.pc (g.sliceWriter dst src)) ↔
      g.SliceDelivered dst src s.history ∨ ∃ o ∈ s.pending, o.transfer = g.sliceTransfer dst src)
  pendNoDup : s.pending.Pairwise (fun o₁ o₂ => o₁.transfer ≠ o₂.transfer)
  relayMarkOk : ∀ (dst src : Fin g.w), src.val / g.l ≠ dst.val / g.l → src.val % g.l ≠ dst.val % g.l →
    ∃ v : Nat, s.mem.cell (g.relayMarkWord dst src) = MemCell.of .nat v ∧
      (1 ≤ v → g.SlicePublished (relayRank g.n g.l g.posL dst src) src s.history)
  relayWaitCtrl : ∀ (dst src : Fin g.w), src.val / g.l ≠ dst.val / g.l → src.val % g.l ≠ dst.val % g.l →
    (u.pc (g.relayWaitAgent src dst) = some (.ready .relayMark) ∨
     u.pc (g.relayWaitAgent src dst) = some (.waiting ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩ [] (fun _ => .relayWaitDone)) ∨
     u.pc (g.relayWaitAgent src dst) = some (.ready .relayWaitDone) ∨
     u.pc (g.relayWaitAgent src dst) = none) →
    g.SlicePublished (relayRank g.n g.l g.posL dst src) src s.history
  relayPutCtrl : ∀ (dst src : Fin g.w), src.val / g.l ≠ dst.val / g.l → src.val % g.l ≠ dst.val % g.l →
    (u.pc (g.relayPutAgent src dst) = some (.ready .relayPut) ∨
     u.pc (g.relayPutAgent src dst) = some (.waiting ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩ [] (fun _ => .relayPutDone))) →
    g.SlicePublished (relayRank g.n g.l g.posL dst src) src s.history
  markUnique : ∀ (i j : Nat) (ei ej : Agent × Event) (bi bj : Bump),
    (u.history[i]? >>= Occurrence.event?) = some ei → ei.2.bump? = some bi → bi.op = .add →
    (u.history[j]? >>= Occurrence.event?) = some ej → ej.2.bump? = some bj → bj.op = .add →
    bi.counter = bj.counter → i = j
  markFresh : ∀ (dst src : Fin g.w), src.val / g.l ≠ dst.val / g.l → src.val % g.l ≠ dst.val % g.l →
    relayWaitNotBumped g src dst (u.pc (g.relayWaitAgent src dst)) →
    ∀ (i : Nat) (ei : Agent × Event) (bi : Bump),
      (u.history[i]? >>= Occurrence.event?) = some ei → ei.2.bump? = some bi → bi.op = .add →
      bi.counter ≠ .word (g.relayMarkWord dst src)
  prodPC : ∀ a,
    match g.classifyAgent a with
    | .idle => u.pc a = none
    | .k18 src i =>
        u.pc a = some (.ready .k18Start) ∨
        u.pc a = some (.waiting ⟨g.k18Agent src i, .initiate (g.copyTransfer src.val src.val (g.k18Dst src i).val), .noValue⟩ [] (fun _ => .k18Done)) ∨
        u.pc a = some (.ready .k18Done) ∨ u.pc a = none
    | .intra src dst _ _ =>
        u.pc a = some (.ready .intraStart) ∨
        u.pc a = some (.waiting ⟨g.intraAgent src dst, .initiate (g.copyTransfer src.val src.val dst.val), .noValue⟩ [] (fun _ => .intraDone)) ∨
        u.pc a = some (.ready .intraDone) ∨ u.pc a = none
    | .relayWait src dst _ _ =>
        let rel := relayRank g.n g.l g.posL dst src
        u.pc a = some (.ready .relayWait) ∨
        u.pc a = some (.waiting ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell rel.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ [] (fun _ => .relayMark)) ∨
        u.pc a = some (.ready .relayMark) ∨
        u.pc a = some (.waiting ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩ [] (fun _ => .relayWaitDone)) ∨
        u.pc a = some (.ready .relayWaitDone) ∨ u.pc a = none
    | .relayPut src dst _ _ =>
        let rel := relayRank g.n g.l g.posL dst src
        u.pc a = some (.ready .relayPutWait) ∨
        u.pc a = some (.waiting ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩ [] (fun _ => .relayPut)) ∨
        u.pc a = some (.ready .relayPut) ∨
        u.pc a = some (.waiting ⟨g.relayPutAgent src dst, .initiate (g.copyTransfer rel.val src.val dst.val), .noValue⟩ [] (fun _ => .relayPutDone)) ∨
        u.pc a = some (.ready .relayPutDone) ∨ u.pc a = none
    | .k17 _ _ => u.pc a = some (.ready .k17Start)
  k17Ctrl : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas), SeqK17Ctrl g aIn bIn init dst pid s

/-! ### Section 2: Trace/InFlight equivalence between `s` and `u` -/

private theorem sliceTransfer_eq_iff (g : GlobalShape) {d₁ s₁ d₂ s₂ : Fin g.w}
    (h : g.sliceTransfer d₁ s₁ = g.sliceTransfer d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  have hc := congrArg Transfer.completion h
  rw [g.sliceTransfer_completion, g.sliceTransfer_completion] at hc
  have hb := Option.some.inj hc
  have hw := Counter.word.inj (congrArg Bump.counter hb)
  have hd : d₁.val = d₂.val := Space.global.inj (congrArg Addr.space hw)
  have hs : s₁.val = s₂.val := congrArg Addr.offset hw
  exact ⟨Fin.ext hd, Fin.ext hs⟩

private theorem complete_sliceTransfer_accesses (g : GlobalShape) (d sr : Fin g.w)
    (k : AccessKind) (p : Addr) (m : Mode) :
    (k, p, m) ∈ (Event.complete (g.sliceTransfer d sr)).accesses ↔
      (k = .store ∧ p ∈ g.sliceCells d.val sr.val ∧ m = .plain) ∨
      (k = .store ∧ p = g.readyCell d.val sr.val ∧ m = .shmem .release) := by
  simp only [Event.accesses, g.sliceTransfer_nbi, g.sliceTransfer_dst, g.sliceTransfer_completion,
    Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some, Bump.accesses,
    List.append_nil, List.mem_append, List.mem_map, List.mem_singleton, Prod.mk.injEq]
  constructor
  · rintro (⟨q, hq, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩)
    · exact Or.inl ⟨rfl, hq, rfl⟩
    · exact Or.inr ⟨rfl, rfl, rfl⟩
  · rintro (⟨rfl, hq, rfl⟩ | ⟨rfl, rfl, rfl⟩)
    · exact Or.inl ⟨p, hq, rfl, rfl, rfl⟩
    · exact Or.inr ⟨rfl, rfl, rfl⟩

private theorem pending_count_eq_of_inv {g : GlobalShape} {w : CellWrites} {aIn bIn init s u emb}
    (inv : SeqInv g w aIn bIn init s u emb) (tr : Transfer) :
    tr.pending s.trace = tr.pending u.trace := by
  -- Both histories contain the exact same `.initiate` and `.delivered` occurrences!
  have hcount : ∀ (pred : Occurrence → Bool),
      (∀ idx < s.history.length, K17Occ g s.history idx →
        ∀ x, s.history[idx]? = some x → pred x = Bool.false) →
      (∀ (k : Nat) (hk : k < u.history.length) x,
        histMatches emb (u.history[k]'hk) (some x) → pred x = pred (u.history[k]'hk)) →
      s.history.countP pred = u.history.countP pred := by
    intro pred hk17 hmatch
    have hfin : ∀ (xs : List Occurrence),
        xs.countP pred = (Finset.univ.filter (fun i : Fin xs.length => pred (xs[i.val]'i.isLt) = Bool.true)).card := by
      intro xs
      induction xs with
      | nil => simp
      | cons a rest ih =>
        rw [List.countP_cons, ih]
        change (Finset.univ.filter (fun i : Fin rest.length => pred (rest[i.val]'i.isLt) = Bool.true)).card +
            (if pred a = Bool.true then 1 else 0) =
            (Finset.univ.filter (fun i : Fin (rest.length + 1) => pred ((a :: rest)[i.val]'i.isLt) = Bool.true)).card
        rw [Fin.univ_succ, Finset.filter_cons]
        have hmap : ((Finset.univ.map ⟨Fin.succ, Fin.succ_injective _⟩).filter
            (fun i : Fin (rest.length + 1) => pred ((a :: rest)[i.val]'i.isLt) = Bool.true)).card =
            (Finset.univ.filter (fun i : Fin rest.length => pred (rest[i.val]'i.isLt) = Bool.true)).card := by
          rw [Finset.filter_map, Finset.card_map]; congr 1
        simp only [Fin.val_zero, List.getElem_cons_zero]
        split_ifs with ha
        · rw [Finset.card_cons, hmap]
        · rw [hmap]; omega
    rw [hfin s.history, hfin u.history]
    symm
    refine Finset.card_bij (fun k _ => ⟨emb[k.val]'(by rw [inv.embLen]; exact k.isLt),
        inv.embBound _ (List.getElem_mem _)⟩) ?_ ?_ ?_
    · intro k hk
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢
      have hm := inv.histEmb k.val k.isLt
      have hget : s.history[emb[k.val]'(by rw [inv.embLen]; exact k.isLt)]? =
          some (s.history[emb[k.val]'(by rw [inv.embLen]; exact k.isLt)]'(inv.embBound _ (List.getElem_mem _))) :=
        List.getElem?_eq_getElem _
      rw [hget] at hm
      rw [hmatch k.val k.isLt _ hm]; exact hk
    · intro k₁ _ k₂ _ heq
      exact Fin.ext (list_pairwise_lt_inj inv.embMono (by rw [inv.embLen]; exact k₁.isLt) (by rw [inv.embLen]; exact k₂.isLt)
        (congrArg Fin.val heq))
    · intro idx hidx
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hidx
      rcases inv.histClass idx.val idx.isLt with ⟨k, hk, heq⟩ | hk17'
      · refine ⟨⟨k, hk⟩, ?_, Fin.ext heq⟩
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        have hm := inv.histEmb k hk
        have hget : s.history[emb[k]'(by rw [inv.embLen]; exact hk)]? = some (s.history[idx.val]'idx.isLt) := by
          rw [heq]; exact List.getElem?_eq_getElem idx.isLt
        rw [hget] at hm
        rw [← hmatch k hk _ hm]; exact hidx
      · have hfl := hk17 idx.val idx.isLt hk17' _ (List.getElem?_eq_getElem idx.isLt)
        rw [hfl] at hidx; cases hidx
  have htrCount : ∀ (h : History) (f : Agent × Event → Bool),
      (h.filterMap Occurrence.event?).countP f =
        h.countP (fun x => match x.event? with | some e => f e | none => Bool.false) := by
    intro h f
    induction h with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.filterMap_cons, List.countP_cons]
      cases hx : x.event? with
      | none => simp [ih]
      | some e => simp [List.countP_cons, ih]
  unfold Transfer.pending Machine.trace
  rw [htrCount, htrCount, htrCount, htrCount]
  congr 1
  · apply hcount
    · intro idx _ hk17 x hx
      rcases hk17 with ⟨_, _, _, _, h1⟩ | ⟨_, _, _, _, h1, _⟩ <;> (rw [h1] at hx; cases hx; simp [Occurrence.event?, Shape.waitEvent])
    · intro k hk x hm
      cases hu : u.history[k]'hk with
      | segment a rd wr => rw [hu] at hm; cases hm; rfl
      | issued a e => rw [hu] at hm; cases hm; rfl
      | delivered a t st => rw [hu] at hm; obtain ⟨_, hm⟩ := hm; cases hm; rfl
  · apply hcount
    · intro idx _ hk17 x hx
      rcases hk17 with ⟨_, _, _, _, h1⟩ | ⟨_, _, _, _, h1, _⟩ <;> (rw [h1] at hx; cases hx; simp [Occurrence.event?, Shape.waitEvent])
    · intro k hk x hm
      cases hu : u.history[k]'hk with
      | segment a rd wr => rw [hu] at hm; cases hm; rfl
      | issued a e => rw [hu] at hm; cases hm; rfl
      | delivered a t st => rw [hu] at hm; obtain ⟨_, hm⟩ := hm; cases hm; rfl

private theorem inFlight_iff_of_inv {g : GlobalShape} {w : CellWrites} {aIn bIn init s u emb}
    (inv : SeqInv g w aIn bIn init s u emb) (p : Addr) :
    InFlight s.trace p ↔ InFlight u.trace p := by
  unfold InFlight
  constructor
  · rintro ⟨tr, hpos, hmem⟩
    exact ⟨tr, by rw [← pending_count_eq_of_inv inv tr]; exact hpos, hmem⟩
  · rintro ⟨tr, hpos, hmem⟩
    exact ⟨tr, by rw [pending_count_eq_of_inv inv tr]; exact hpos, hmem⟩

private theorem sliceDelivered_append {g : GlobalShape} {dst src : Fin g.w} {h : History} {x : Occurrence}
    (hd : g.SliceDelivered dst src h) : g.SliceDelivered dst src (h ++ [x]) := by
  obtain ⟨i, st, hi⟩ := hd
  have hlt : i < h.length := by
    by_contra hge
    have := List.getElem?_eq_none (Nat.le_of_not_lt hge)
    rw [this] at hi; cases hi
  exact ⟨i, st, by rw [List.getElem?_append_left hlt]; exact hi⟩

private theorem slicePublished_append {g : GlobalShape} {dst src : Fin g.w} {h : History} {x : Occurrence}
    (hp : g.SlicePublished dst src h) : g.SlicePublished dst src (h ++ [x]) := by
  rcases hp with rfl | hd
  · exact Or.inl rfl
  · exact Or.inr (sliceDelivered_append hd)

private theorem k17Occ_append {g : GlobalShape} {h : History} {x : Occurrence} {idx : Nat}
    (hidx : idx < h.length) (ho : K17Occ g h idx) : K17Occ g (h ++ [x]) idx := by
  rcases ho with ⟨dst, pid, q, hq, heq⟩ | ⟨dst, pid, rd, wr, heq, hbody⟩
  · exact Or.inl ⟨dst, pid, q, hq, by rw [List.getElem?_append_left hidx]; exact heq⟩
  · refine Or.inr ⟨dst, pid, rd, wr, by rw [List.getElem?_append_left hidx]; exact heq, ?_⟩
    rcases hbody with h0 | ⟨hrd, hwr, hw⟩
    · exact Or.inl h0
    · refine Or.inr ⟨hrd, hwr, fun q hq => ?_⟩
      obtain ⟨iw, hlt, hiw⟩ := hw q hq
      exact ⟨iw, hlt, by rw [List.getElem?_append_left (Nat.lt_trans hlt hidx)]; exact hiw⟩

private theorem histMatches_append_emb {emb : List Nat} {n : Nat} {x : Occurrence} {oy : Option Occurrence}
    (hm : histMatches emb x oy) : histMatches (emb ++ [n]) x oy := by
  cases x with
  | segment a rd wr => exact hm
  | issued a e => exact hm
  | delivered a t st =>
    obtain ⟨hst, heq⟩ := hm
    refine ⟨by simp; omega, ?_⟩
    rw [List.getElem_append_left hst]; exact heq

private theorem sliceDelivered_append_nonDeliv {g : GlobalShape} {dst src : Fin g.w} {h : History} {x : Occurrence}
    (hnd : ∀ a t st, x ≠ .delivered a t st) :
    g.SliceDelivered dst src (h ++ [x]) ↔ g.SliceDelivered dst src h := by
  constructor
  · rintro ⟨i, st, hi⟩
    by_cases hlt : i < h.length
    · rw [List.getElem?_append_left hlt] at hi; exact ⟨i, st, hi⟩
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
      have hiEq : i - h.length = 0 := by
        cases hsub : i - h.length with
        | zero => rfl
        | succ m => rw [hsub] at hi; simp at hi
      rw [hiEq] at hi; simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
      exact False.elim (hnd _ _ _ hi)
  · exact sliceDelivered_append

/-! ### Section 3: Base case and step preservation of `SeqInv` -/

theorem init_seqInv (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) :
    SeqInv g w aIn bIn init ((seqLaunch g w).initial init) ((g.t07Launch w).initial init) [] := by
  refine
    { uReach := ⟨[], .nil _⟩
      embLen := rfl
      embMono := List.Pairwise.nil
      embBound := fun _ h => by cases h
      cellsNonC := fun _ _ => rfl
      nonK17PC := fun a hne => by
        simp only [Launch.initial, seqLaunch, GlobalShape.t07Launch]
        cases hcls : g.classifyAgent a with
        | k17 dst pid => exact False.elim (hne dst pid (classifyAgent_eq_k17 hcls))
        | k18 _ _ | intra _ _ _ _ | relayWait _ _ _ _ | relayPut _ _ _ _ | idle => rfl
      uK17Start := fun dst pid => by
        simp [Launch.initial, GlobalShape.t07Launch, g.classify_k17 dst pid]
      histEmb := fun _ hk => False.elim (Nat.not_lt_zero _ hk)
      histClass := fun _ hk => False.elim (Nat.not_lt_zero _ hk)
      pendRel := List.Forall₂.nil
      noFence := fun _ h => by cases h
      noProdC := fun _ hk => False.elim (Nat.not_lt_zero _ hk)
      localA := hinit.localA
      localB := hinit.localB
      readyVal := fun dst src => by
        dsimp only [Launch.initial]
        have hpub : g.SlicePublished dst src [] ↔ src = dst := by
          constructor
          · rintro (rfl | ⟨_, _, h⟩); exact rfl; cases h
          · intro h; exact Or.inl h
        rw [hinit.readyInit dst src]
        by_cases h : src = dst
        · rw [if_pos h, if_pos (hpub.mpr h)]
        · rw [if_neg h, if_neg (fun hp => h (hpub.mp hp))]
      sliceData := fun dst src hpub row hrow k hk => by
        dsimp only [Launch.initial] at hpub ⊢
        rcases hpub with rfl | ⟨_, _, h⟩
        · exact hinit.localA src row hrow k hk
        · cases h
      pendSpec := fun _ h => by cases h
      delivSpec := fun _ _ _ _ h => by cases h
      delivUnique := fun _ _ _ _ ⟨_, h⟩ _ => by cases h
      writerIff := fun dst src hne => by
        have hnot : ¬ writerPastInit (((g.t07Launch w).initial init).pc (g.sliceWriter dst src)) := by
          cases hpath : writerPath g.n g.l g.posL dst src with
          | localBootstrap =>
            have hsp := writerPath_spec g.posL dst src g.sliceSize; rw [hpath] at hsp
            exact False.elim (hne hsp)
          | directK18 =>
            have hsp := writerPath_spec g.posL dst src g.sliceSize; rw [hpath] at hsp
            have hdEq : g.k18Dst src (g.k18Idx dst src hsp.1 hsp.2.1) = dst :=
              Fin.ext (g.k18Idx_peer dst src hsp.1 hsp.2.1)
            rw [← hdEq, g.sliceWriter_k18 src (g.k18Idx dst src hsp.1 hsp.2.1)]
            simp only [Launch.initial, GlobalShape.t07Launch, g.classify_k18, writerPastInit]
            simp
          | directIntra =>
            have hsp := writerPath_spec g.posL dst src g.sliceSize; rw [hpath] at hsp
            rw [g.sliceWriter_directIntra hsp.1 hne]
            simp only [Launch.initial, GlobalShape.t07Launch, g.classify_intra src dst hsp.1 hne, writerPastInit]
            simp
          | relayed rel =>
            have hsp := writerPath_spec g.posL dst src g.sliceSize; rw [hpath] at hsp
            rw [g.sliceWriter_relayed hsp.1 hsp.2.1]
            simp only [Launch.initial, GlobalShape.t07Launch, g.classify_relayPut src dst hsp.1 hsp.2.1, writerPastInit]
            simp
        constructor
        · intro h; exact False.elim (hnot h)
        · rintro (⟨_, _, h⟩ | ⟨_, h, _⟩) <;> cases h
      pendNoDup := List.Pairwise.nil
      relayMarkOk := fun dst src _ _ => by
        dsimp only [Launch.initial]
        exact ⟨0, hinit.relayMarkInit dst src, fun h => by omega⟩
      relayWaitCtrl := fun dst src hnode hloc hpc => by
        simp [Launch.initial, GlobalShape.t07Launch, g.classify_relayWait src dst hnode hloc] at hpc
      relayPutCtrl := fun dst src hnode hloc hpc => by
        simp [Launch.initial, GlobalShape.t07Launch, g.classify_relayPut src dst hnode hloc] at hpc
      markUnique := fun _ _ _ _ _ _ h => by simp [Launch.initial] at h
      markFresh := fun _ _ _ _ _ _ _ _ h => by simp [Launch.initial] at h
      prodPC := fun a => by
        simp only [Launch.initial, GlobalShape.t07Launch]
        cases hcls : g.classifyAgent a <;> simp
      k17Ctrl := fun dst pid =>
        .atGather 0 (Nat.zero_le _)
          (by simp [Launch.initial, seqLaunch, g.classify_k17 dst pid])
          (sameLocal_refl _ _)
          (fun _ h => False.elim (Nat.not_lt_zero _ h))
          (fun _ h => False.elim (Nat.not_lt_zero _ h)) }

/-! ### Section 3b: Producer helper lemmas (avoiding 4-way pattern duplication) -/

private theorem prod_program_eq (g : GlobalShape) (w : CellWrites) (a : Agent)
    (hneK17 : ∀ d p, a ≠ g.k17Agent d p) (hneIdle : g.classifyAgent a ≠ .idle) :
    (seqLaunch g w).program a = liftProdProgram a ((g.t07Launch w).program a) := by
  cases hcls : g.classifyAgent a with
  | idle => exact False.elim (hneIdle hcls)
  | k17 d p => exact False.elim (hneK17 d p (classifyAgent_eq_k17 hcls))
  | k18 _ _ | intra _ _ _ _ | relayWait _ _ _ _ | relayPut _ _ _ _ =>
    simp only [seqLaunch, GlobalShape.t07Launch, hcls]

private theorem relayWaitAgent_inj {g : GlobalShape} {sr d sr0 d0 : Fin g.w}
    (h : g.relayWaitAgent sr d = g.relayWaitAgent sr0 d0) : d = d0 ∧ sr = sr0 := by
  have hnum : sr.val * g.w + d.val = sr0.val * g.w + d0.val := by
    have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) h
    simpa [GlobalShape.relayWaitAgent] using this
  have hdiv : (sr.val * g.w + d.val) / g.w = sr.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d.isLt, Nat.zero_add]
  have hmod : (sr.val * g.w + d.val) % g.w = d.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d.isLt]
  have hdiv0 : (sr0.val * g.w + d0.val) / g.w = sr0.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d0.isLt, Nat.zero_add]
  have hmod0 : (sr0.val * g.w + d0.val) % g.w = d0.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d0.isLt]
  exact ⟨Fin.ext (by rw [← hmod, hnum, hmod0]), Fin.ext (by rw [← hdiv, hnum, hdiv0])⟩

private theorem relayPutAgent_inj {g : GlobalShape} {sr d sr0 d0 : Fin g.w}
    (h : g.relayPutAgent sr d = g.relayPutAgent sr0 d0) : d = d0 ∧ sr = sr0 := by
  have hnum : sr.val * g.w + d.val = sr0.val * g.w + d0.val := by
    have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) h
    simpa [GlobalShape.relayPutAgent] using this
  have hdiv : (sr.val * g.w + d.val) / g.w = sr.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d.isLt, Nat.zero_add]
  have hmod : (sr.val * g.w + d.val) % g.w = d.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d.isLt]
  have hdiv0 : (sr0.val * g.w + d0.val) / g.w = sr0.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posW, Nat.div_eq_of_lt d0.isLt, Nat.zero_add]
  have hmod0 : (sr0.val * g.w + d0.val) % g.w = d0.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt d0.isLt]
  exact ⟨Fin.ext (by rw [← hmod, hnum, hmod0]), Fin.ext (by rw [← hdiv, hnum, hdiv0])⟩

private theorem relayWait_ne_relayPut {g : GlobalShape} (sr d sr0 d0 : Fin g.w) :
    g.relayWaitAgent sr d ≠ g.relayPutAgent sr0 d0 := by
  intro h
  have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) h
  simp [GlobalShape.relayWaitAgent, GlobalShape.relayPutAgent] at this

private theorem sliceWriter_ne_relayWait {g : GlobalShape} (d sr sr0 d0 : Fin g.w) (hne : sr ≠ d) :
    g.sliceWriter d sr ≠ g.relayWaitAgent sr0 d0 := by
  intro h
  cases hpath : writerPath g.n g.l g.posL d sr with
  | localBootstrap => have := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at this; exact hne this
  | directK18 =>
    have hsp := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
    have hdEq : g.k18Dst sr (g.k18Idx d sr hsp.1 hsp.2.1) = d := Fin.ext (g.k18Idx_peer d sr hsp.1 hsp.2.1)
    rw [← hdEq, g.sliceWriter_k18 sr (g.k18Idx d sr hsp.1 hsp.2.1)] at h
    have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) h
    simp [GlobalShape.k18Agent, GlobalShape.relayWaitAgent] at this
  | directIntra =>
    have hsp := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
    rw [g.sliceWriter_directIntra hsp.1 hne] at h
    have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) h
    simp [GlobalShape.intraAgent, GlobalShape.relayWaitAgent] at this
  | relayed _ =>
    have hsp := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
    rw [g.sliceWriter_relayed hsp.1 hsp.2.1] at h
    exact (relayWait_ne_relayPut sr0 d0 sr d).symm h

private theorem sliceWriter_inj {g : GlobalShape} {d sr d0 sr0 : Fin g.w}
    (hne : sr ≠ d) (hne0 : sr0 ≠ d0) (hEq : g.sliceWriter d sr = g.sliceWriter d0 sr0) :
    d = d0 ∧ sr = sr0 := by
  cases hp1 : writerPath g.n g.l g.posL d sr with
  | localBootstrap =>
    have := writerPath_spec g.posL d sr g.sliceSize; rw [hp1] at this; exact False.elim (hne this)
  | directIntra =>
    have hsp1 := writerPath_spec g.posL d sr g.sliceSize; rw [hp1] at hsp1
    cases hp2 : writerPath g.n g.l g.posL d0 sr0 with
    | localBootstrap =>
      have := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at this; exact False.elim (hne0 this)
    | directIntra =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      rw [g.sliceWriter_directIntra hsp1.1 hne, g.sliceWriter_directIntra hsp2.1 hne0] at hEq
      have hs : sr.val = sr0.val := by
        have := congrArg Agent.rankOf hEq; simpa [GlobalShape.intraAgent] using this
      have hd : d.val = d0.val := by
        have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) hEq
        simpa [GlobalShape.intraAgent] using this
      exact ⟨Fin.ext hd, Fin.ext hs⟩
    | directK18 =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      have hd2 : g.k18Dst sr0 (g.k18Idx d0 sr0 hsp2.1 hsp2.2.1) = d0 := Fin.ext (g.k18Idx_peer d0 sr0 hsp2.1 hsp2.2.1)
      rw [g.sliceWriter_directIntra hsp1.1 hne, ← hd2, g.sliceWriter_k18] at hEq
      have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) hEq
      simp [GlobalShape.k18Agent, GlobalShape.intraAgent] at this
    | relayed _ =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      rw [g.sliceWriter_directIntra hsp1.1 hne, g.sliceWriter_relayed hsp2.1 hsp2.2.1] at hEq
      have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) hEq
      simp [GlobalShape.intraAgent, GlobalShape.relayPutAgent] at this
  | directK18 =>
    have hsp1 := writerPath_spec g.posL d sr g.sliceSize; rw [hp1] at hsp1
    have hd1 : g.k18Dst sr (g.k18Idx d sr hsp1.1 hsp1.2.1) = d := Fin.ext (g.k18Idx_peer d sr hsp1.1 hsp1.2.1)
    cases hp2 : writerPath g.n g.l g.posL d0 sr0 with
    | localBootstrap =>
      have := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at this; exact False.elim (hne0 this)
    | directIntra =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      rw [← hd1, g.sliceWriter_k18, g.sliceWriter_directIntra hsp2.1 hne0] at hEq
      have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) hEq
      simp [GlobalShape.k18Agent, GlobalShape.intraAgent] at this
    | directK18 =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      have hd2 : g.k18Dst sr0 (g.k18Idx d0 sr0 hsp2.1 hsp2.2.1) = d0 := Fin.ext (g.k18Idx_peer d0 sr0 hsp2.1 hsp2.2.1)
      rw [← hd1, g.sliceWriter_k18, ← hd2, g.sliceWriter_k18] at hEq
      have hs : sr.val = sr0.val := by
        have := congrArg Agent.rankOf hEq; simpa [GlobalShape.k18Agent] using this
      have hsrEq : sr = sr0 := Fin.ext hs
      subst hsrEq
      have hi : (g.k18Idx d sr hsp1.1 hsp1.2.1).val = (g.k18Idx d0 sr hsp2.1 hsp2.2.1).val := by
        have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) hEq
        simpa [GlobalShape.k18Agent] using this
      have hp1' := g.k18Idx_peer d sr hsp1.1 hsp1.2.1
      have hp2' := g.k18Idx_peer d0 sr hsp2.1 hsp2.2.1
      rw [hi] at hp1'
      exact ⟨Fin.ext (hp1'.symm.trans hp2'), rfl⟩
    | relayed _ =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      rw [← hd1, g.sliceWriter_k18, g.sliceWriter_relayed hsp2.1 hsp2.2.1] at hEq
      have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) hEq
      simp [GlobalShape.k18Agent, GlobalShape.relayPutAgent] at this
  | relayed _ =>
    have hsp1 := writerPath_spec g.posL d sr g.sliceSize; rw [hp1] at hsp1
    cases hp2 : writerPath g.n g.l g.posL d0 sr0 with
    | localBootstrap =>
      have := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at this; exact False.elim (hne0 this)
    | directIntra =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      rw [g.sliceWriter_relayed hsp1.1 hsp1.2.1, g.sliceWriter_directIntra hsp2.1 hne0] at hEq
      have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) hEq
      simp [GlobalShape.intraAgent, GlobalShape.relayPutAgent] at this
    | directK18 =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      have hd2 : g.k18Dst sr0 (g.k18Idx d0 sr0 hsp2.1 hsp2.2.1) = d0 := Fin.ext (g.k18Idx_peer d0 sr0 hsp2.1 hsp2.2.1)
      rw [g.sliceWriter_relayed hsp1.1 hsp1.2.1, ← hd2, g.sliceWriter_k18] at hEq
      have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) hEq
      simp [GlobalShape.k18Agent, GlobalShape.relayPutAgent] at this
    | relayed _ =>
      have hsp2 := writerPath_spec g.posL d0 sr0 g.sliceSize; rw [hp2] at hsp2
      rw [g.sliceWriter_relayed hsp1.1 hsp1.2.1, g.sliceWriter_relayed hsp2.1 hsp2.2.1] at hEq
      exact relayPutAgent_inj hEq

private theorem forall₂_mem_left {α β : Type} {R : α → β → Prop} {xs : List α} {ys : List β}
    (h : List.Forall₂ R xs ys) {x : α} (hx : x ∈ xs) : ∃ y ∈ ys, R x y := by
  induction h with
  | nil => cases hx
  | cons hxy _ ih =>
    rcases List.mem_cons.mp hx with rfl | hx'
    · exact ⟨_, List.mem_cons_self .., hxy⟩
    · obtain ⟨y, hy, hr⟩ := ih hx'
      exact ⟨y, List.mem_cons_of_mem _ hy, hr⟩

private theorem sliceWriter_ne_k17 {g : GlobalShape} (d sr : Fin g.w) (hne : sr ≠ d)
    (d' : Fin g.w) (p' : Fin g.activeCtas) : g.sliceWriter d sr ≠ g.k17Agent d' p' := by
  intro h
  cases hpath : writerPath g.n g.l g.posL d sr with
  | localBootstrap => have := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at this; exact hne this
  | directK18 =>
    have hsp := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
    have hdEq : g.k18Dst sr (g.k18Idx d sr hsp.1 hsp.2.1) = d := Fin.ext (g.k18Idx_peer d sr hsp.1 hsp.2.1)
    rw [← hdEq, g.sliceWriter_k18] at h
    have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) h
    simp [GlobalShape.k18Agent, GlobalShape.k17Agent] at this
  | directIntra =>
    have hsp := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
    rw [g.sliceWriter_directIntra hsp.1 hne] at h
    have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) h
    simp [GlobalShape.intraAgent, GlobalShape.k17Agent] at this
  | relayed _ =>
    have hsp := writerPath_spec g.posL d sr g.sliceSize; rw [hpath] at hsp
    rw [g.sliceWriter_relayed hsp.1 hsp.2.1] at h
    have := congrArg (fun x => match x with | .cta c => c.pid[1]? | _ => none) h
    simp [GlobalShape.relayPutAgent, GlobalShape.k17Agent] at this

private theorem prod_segment_is_noop (g : GlobalShape) (w : CellWrites) (a : Agent)
    (hneK17 : ∀ d p, a ≠ g.k17Agent d p) (hneIdle : g.classifyAgent a ≠ .idle)
    (pcu : T07PC) {m m' : DistState}
    (hrun : (((g.t07Launch w).program a).segment pcu).run m = some m') :
    ((g.t07Launch w).program a).segment pcu = noopSegment a := by
  cases hcls : g.classifyAgent a with
  | idle => exact False.elim (hneIdle hcls)
  | k17 d p => exact False.elim (hneK17 d p (classifyAgent_eq_k17 hcls))
  | k18 src i =>
    have ha := classifyAgent_eq_k18 hcls
    cases pcu <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.k18Program] at hrun ⊢; first | (rw [ha]; done) | (simp [failSegment] at hrun))
  | intra src dst hnode hne =>
    have ha := classifyAgent_eq_intra hcls
    cases pcu <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.intraProgram] at hrun ⊢; first | (rw [ha]; done) | (simp [failSegment] at hrun))
  | relayWait src dst hnode hloc =>
    have ha := classifyAgent_eq_relayWait hcls
    cases pcu <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.relayWaitProgram] at hrun ⊢; first | (rw [ha]; done) | (simp [failSegment] at hrun))
  | relayPut src dst hnode hloc =>
    have ha := classifyAgent_eq_relayPut hcls
    cases pcu <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.relayPutProgram] at hrun ⊢; first | (rw [ha]; done) | (simp [failSegment] at hrun))

private theorem prod_next_mem_indep (g : GlobalShape) (w : CellWrites) (a : Agent)
    (hneK17 : ∀ d p, a ≠ g.k17Agent d p) (hneIdle : g.classifyAgent a ≠ .idle)
    (pcu : T07PC) (m₁ m₂ : DistState) :
    ((g.t07Launch w).program a).next pcu m₁ = ((g.t07Launch w).program a).next pcu m₂ := by
  cases hcls : g.classifyAgent a with
  | idle => exact False.elim (hneIdle hcls)
  | k17 d p => exact False.elim (hneK17 d p (classifyAgent_eq_k17 hcls))
  | k18 _ _ => simp [GlobalShape.t07Launch, hcls, GlobalShape.k18Program]
  | intra _ _ _ _ => simp [GlobalShape.t07Launch, hcls, GlobalShape.intraProgram]
  | relayWait _ _ _ _ => simp [GlobalShape.t07Launch, hcls, GlobalShape.relayWaitProgram]
  | relayPut _ _ _ _ => simp [GlobalShape.t07Launch, hcls, GlobalShape.relayPutProgram]

private def ProdPCOk (g : GlobalShape) (u : Config T07PC) (a : Agent) : Prop :=
  match g.classifyAgent a with
  | .idle => u.pc a = none
  | .k18 src i =>
      u.pc a = some (.ready .k18Start) ∨
      u.pc a = some (.waiting ⟨g.k18Agent src i, .initiate (g.copyTransfer src.val src.val (g.k18Dst src i).val), .noValue⟩ [] (fun _ => .k18Done)) ∨
      u.pc a = some (.ready .k18Done) ∨ u.pc a = none
  | .intra src dst _ _ =>
      u.pc a = some (.ready .intraStart) ∨
      u.pc a = some (.waiting ⟨g.intraAgent src dst, .initiate (g.copyTransfer src.val src.val dst.val), .noValue⟩ [] (fun _ => .intraDone)) ∨
      u.pc a = some (.ready .intraDone) ∨ u.pc a = none
  | .relayWait src dst _ _ =>
      let rel := relayRank g.n g.l g.posL dst src
      u.pc a = some (.ready .relayWait) ∨
      u.pc a = some (.waiting ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell rel.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ [] (fun _ => .relayMark)) ∨
      u.pc a = some (.ready .relayMark) ∨
      u.pc a = some (.waiting ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩ [] (fun _ => .relayWaitDone)) ∨
      u.pc a = some (.ready .relayWaitDone) ∨ u.pc a = none
  | .relayPut src dst _ _ =>
      let rel := relayRank g.n g.l g.posL dst src
      u.pc a = some (.ready .relayPutWait) ∨
      u.pc a = some (.waiting ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩ [] (fun _ => .relayPut)) ∨
      u.pc a = some (.ready .relayPut) ∨
      u.pc a = some (.waiting ⟨g.relayPutAgent src dst, .initiate (g.copyTransfer rel.val src.val dst.val), .noValue⟩ [] (fun _ => .relayPutDone)) ∨
      u.pc a = some (.ready .relayPutDone) ∨ u.pc a = none
  | .k17 _ _ => True

private theorem seqInv_prodPCOk {g : GlobalShape} {w : CellWrites} {aIn bIn init s u emb}
    (inv : SeqInv g w aIn bIn init s u emb) (a : Agent) : ProdPCOk g u a := by
  have hpp := inv.prodPC a
  unfold ProdPCOk
  cases hcls : g.classifyAgent a <;> rw [hcls] at hpp
  all_goals first | exact hpp | trivial

private theorem prod_waiting_tu_nil {g : GlobalShape} {u : Config T07PC} {a : Agent}
    {hu : Emission} {tu : List Emission} {ku : List (Option MemCell) → T07PC}
    (hneK17 : ∀ d p, a ≠ g.k17Agent d p) (hneIdle : g.classifyAgent a ≠ .idle)
    (hcu : u.pc a = some (.waiting hu tu ku))
    (hpp : ProdPCOk g u a) :
    tu = [] := by
  unfold ProdPCOk at hpp
  cases hcls : g.classifyAgent a with
  | idle => exact False.elim (hneIdle hcls)
  | k17 d p => exact False.elim (hneK17 d p (classifyAgent_eq_k17 hcls))
  | k18 _ _ => rw [hcls, hcu] at hpp; simp at hpp; exact hpp.2.1
  | intra _ _ _ _ => rw [hcls, hcu] at hpp; simp at hpp; exact hpp.2.1
  | relayWait _ _ _ _ => rw [hcls, hcu] at hpp; simp at hpp; rcases hpp with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> rfl
  | relayPut _ _ _ _ => rw [hcls, hcu] at hpp; simp at hpp; rcases hpp with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> rfl

private theorem prod_ready_is_noop {g : GlobalShape} {w : CellWrites} {u : Config T07PC} {a : Agent}
    {pcu : T07PC}
    (hneK17 : ∀ d p, a ≠ g.k17Agent d p) (hneIdle : g.classifyAgent a ≠ .idle)
    (hcu : u.pc a = some (.ready pcu))
    (hpp : ProdPCOk g u a) :
    ((g.t07Launch w).program a).segment pcu = noopSegment a := by
  unfold ProdPCOk at hpp
  cases hcls : g.classifyAgent a with
  | idle => exact False.elim (hneIdle hcls)
  | k17 d p => exact False.elim (hneK17 d p (classifyAgent_eq_k17 hcls))
  | k18 src i =>
    have ha := classifyAgent_eq_k18 hcls
    rw [hcls, hcu] at hpp; simp at hpp
    rcases hpp with rfl | rfl <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.k18Program]; rw [ha])
  | intra src dst _ _ =>
    have ha := classifyAgent_eq_intra hcls
    rw [hcls, hcu] at hpp; simp at hpp
    rcases hpp with rfl | rfl <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.intraProgram]; rw [ha])
  | relayWait src dst _ _ =>
    have ha := classifyAgent_eq_relayWait hcls
    rw [hcls, hcu] at hpp; simp at hpp
    rcases hpp with rfl | rfl | rfl <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.relayWaitProgram]; rw [ha])
  | relayPut src dst _ _ =>
    have ha := classifyAgent_eq_relayPut hcls
    rw [hcls, hcu] at hpp; simp at hpp
    rcases hpp with rfl | rfl | rfl <;> (simp only [GlobalShape.t07Launch, hcls, GlobalShape.relayPutProgram]; rw [ha])

private theorem prod_waiting_event_cases {g : GlobalShape} {u : Config T07PC} {a : Agent}
    {hu : Emission} {tu : List Emission} {ku : List (Option MemCell) → T07PC}
    (hneK17 : ∀ d p, a ≠ g.k17Agent d p) (hneIdle : g.classifyAgent a ≠ .idle)
    (hcu : u.pc a = some (.waiting hu tu ku))
    (hpp : ProdPCOk g u a) :
    hu.data = .noValue ∧
    ((∃ tr, hu.event = .initiate tr ∧ ∀ p ∈ tr.src, p.region ≠ "C") ∨
     (∃ wq cmp n m, hu.event = .wait (.word wq) cmp n m ∧ wq.region ≠ "C") ∨
     (∃ b0 wq, hu.event = .bump b0 ∧ b0.counter = .word wq ∧ wq.region ≠ "C")) := by
  unfold ProdPCOk at hpp
  cases hcls : g.classifyAgent a with
  | idle => exact False.elim (hneIdle hcls)
  | k17 d p => exact False.elim (hneK17 d p (classifyAgent_eq_k17 hcls))
  | k18 src i =>
    rw [hcls, hcu] at hpp; simp at hpp
    refine ⟨by rw [hpp.1], Or.inl ⟨_, by rw [hpp.1], fun p hp => ?_⟩⟩
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp; simp
  | intra src dst _ _ =>
    rw [hcls, hcu] at hpp; simp at hpp
    refine ⟨by rw [hpp.1], Or.inl ⟨_, by rw [hpp.1], fun p hp => ?_⟩⟩
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp; simp
  | relayWait src dst _ _ =>
    rw [hcls, hcu] at hpp; simp at hpp
    rcases hpp with ⟨h1, _⟩ | ⟨h1, _⟩
    · exact ⟨by rw [h1], Or.inr (Or.inl ⟨_, _, _, _, by rw [h1], by simp [GlobalShape.readyCell]⟩)⟩
    · exact ⟨by rw [h1], Or.inr (Or.inr ⟨_, _, by rw [h1]; rfl, rfl, by simp [GlobalShape.relayBook, GlobalShape.relayMarkWord]⟩)⟩
  | relayPut src dst _ _ =>
    rw [hcls, hcu] at hpp; simp at hpp
    rcases hpp with ⟨h1, _⟩ | ⟨h1, _⟩
    · exact ⟨by rw [h1], Or.inr (Or.inl ⟨_, _, _, _, by rw [h1]; rfl, by simp [GlobalShape.relayBook, GlobalShape.relayMarkWord]⟩)⟩
    · refine ⟨by rw [h1], Or.inl ⟨_, by rw [h1], fun p hp => ?_⟩⟩
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp; simp

private theorem step_seqInv_segment (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) {s : Config SeqPC} {u : Config T07PC} {emb : List Nat}
    (inv : SeqInv g w aIn bIn init s u emb)
    {a : Agent} {pc : SeqPC} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (hcode : seg = ((seqLaunch g w).program a).segment pc)
    (hown : seg.agent = a)
    (hacc : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt (seqLaunch g w).symm a p ∧ ¬ InFlight s.trace p)
    (hrun : seg.run s.mem = some mem) :
    ∃ u' emb', SeqInv g w aIn bIn init
      { mem := mem
        history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
        pending := s.pending
        pc := Function.update s.pc a (((seqLaunch g w).program a).next pc s.mem).cursor }
      u' emb' := by
  subst hcode
  by_cases hk17 : ∃ dst pid, a = g.k17Agent dst pid
  · obtain ⟨dst, pid, rfl⟩ := hk17
    -- K17 step: `u` and `emb` stay unchanged!
    cases hctrl : inv.k17Ctrl dst pid with
    | waitingGather _ _ hpc _ _ _ => rw [hpc] at atPC; cases atPC
    | retired hpc _ => rw [hpc] at atPC; cases atPC
    | atGather q hq hpc hloc hwaited hpub =>
      rw [hpc] at atPC; cases atPC
      by_cases hqLt : q < g.w
      · -- `.gather q` with `q < g.w`: `noopSegment`, emits `waitEvent q`
        have hsegEq : ((seqLaunch g w).program (g.k17Agent dst pid)).segment (.gather q) = noopSegment (g.k17Agent dst pid) := by
          simp [seqLaunch, g.classify_k17, seqK17Program, hqLt]
        rw [hsegEq] at hrun
        have hmemEq : mem = s.mem := (Option.some.inj hrun).symm
        subst hmemEq
        have hnxt : (((seqLaunch g w).program (g.k17Agent dst pid)).next (.gather q) s.mem).cursor =
            some (.waiting ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ [] (fun _ => .gather (q + 1))) := by
          simp [seqLaunch, g.classify_k17, seqK17Program, hqLt, Next.cursor]
        have hpubIff : ∀ d sr, g.SlicePublished d sr (s.history ++ [.segment (g.k17Agent dst pid) ∅ ∅]) ↔
            g.SlicePublished d sr s.history := fun d sr => by
          unfold GlobalShape.SlicePublished
          rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
        refine ⟨u, emb, ?_⟩
        refine
          { uReach := inv.uReach
            embLen := inv.embLen
            embMono := inv.embMono
            embBound := fun idx hi => Nat.lt_trans (inv.embBound idx hi) (by simp)
            cellsNonC := inv.cellsNonC
            nonK17PC := fun b hne => by
              dsimp only; rw [Function.update_of_ne (hne dst pid)]; exact inv.nonK17PC b hne
            uK17Start := inv.uK17Start
            histEmb := fun k hk => by
              have hlt := inv.embBound _ (List.getElem_mem (inv.embLen ▸ hk))
              have hm := inv.histEmb k hk
              cases hu : u.history[k]'hk with
              | segment _ _ _ | issued _ _ =>
                rw [hu] at hm; simp only [histMatches, List.getElem?_append_left hlt]; exact hm
              | delivered _ _ _ =>
                rw [hu] at hm; obtain ⟨hst, heq⟩ := hm
                exact ⟨hst, by rw [List.getElem?_append_left hlt]; exact heq⟩
            histClass := fun idx hidx => by
              simp only [List.length_append, List.length_singleton] at hidx
              by_cases hlt : idx < s.history.length
              · rcases inv.histClass idx hlt with h | h
                · exact Or.inl h
                · exact Or.inr (k17Occ_append hlt h)
              · have hEq : idx = s.history.length := by omega
                subst hEq
                refine Or.inr (Or.inr ⟨dst, pid, ∅, ∅, ?_, Or.inl ⟨rfl, rfl⟩⟩)
                rw [hsegEq]; simp [noopSegment]
            pendRel := inv.pendRel
            noFence := fun x hx a' m' => by
              rcases List.mem_append.mp hx with h | h
              · exact inv.noFence x h a' m'
              · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
            noProdC := inv.noProdC
            localA := inv.localA
            localB := inv.localB
            readyVal := fun d sr => by
              rw [hsegEq]; simp only [noopSegment, inv.readyVal d sr, hpubIff]
            sliceData := fun d sr hp => by
              rw [hsegEq] at hp; simp only [noopSegment] at hp
              exact inv.sliceData d sr ((hpubIff d sr).mp hp)
            pendSpec := fun o ho => by
              obtain ⟨d, sr, hne, h1, h2, h3, h4⟩ := inv.pendSpec o ho
              refine ⟨d, sr, hne, h1, h2, h3, ?_⟩
              rw [hsegEq]; simp only [noopSegment]
              rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4
            delivSpec := fun i a' tr' st' hi => by
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi; exact inv.delivSpec i a' tr' st' hi
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                cases hsub : i - s.history.length with
                | zero => rw [hsub] at hi; simp at hi
                | succ _ => rw [hsub] at hi; simp at hi
            delivUnique := fun d sr i j ⟨si, hi⟩ ⟨sj, hj⟩ => by
              have hlti : i < s.history.length := by
                by_contra hge
                rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at hi
                cases hsub : i - s.history.length <;> simp [hsub] at hi
              have hltj : j < s.history.length := by
                by_contra hge
                rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at hj
                cases hsub : j - s.history.length <;> simp [hsub] at hj
              rw [List.getElem?_append_left hlti] at hi
              rw [List.getElem?_append_left hltj] at hj
              exact inv.delivUnique d sr i j ⟨si, hi⟩ ⟨sj, hj⟩
            writerIff := fun d sr hne => by
              rw [hsegEq]; simp only [noopSegment]
              rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
              exact inv.writerIff d sr hne
            pendNoDup := inv.pendNoDup
            relayMarkOk := fun d sr hn hl => by
              obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
              exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
            relayWaitCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayWaitCtrl d sr hn hl hp)
            relayPutCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayPutCtrl d sr hn hl hp)
            markUnique := inv.markUnique
            markFresh := inv.markFresh
            prodPC := inv.prodPC
            k17Ctrl := fun d' p' => by
              by_cases heq : d' = dst ∧ p' = pid
              · obtain ⟨rfl, rfl⟩ := heq
                refine .waitingGather q hqLt ?_ hloc
                  (fun r hr => by
                    obtain ⟨iw, hlt, hiw⟩ := hwaited r hr
                    exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                  (fun r hr => slicePublished_append (hpub r hr))
                dsimp only; rw [Function.update_self, hnxt]
              · have hnea : g.k17Agent d' p' ≠ g.k17Agent dst pid := by
                  intro h; apply heq
                  have hd : d'.val = dst.val := by
                    have := congrArg (fun x => x.rankOf) h; simpa [GlobalShape.k17Agent] using this
                  have hp : p'.val = pid.val := by
                    have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) h
                    simpa [GlobalShape.k17Agent] using this
                  exact ⟨Fin.ext hd, Fin.ext hp⟩
                cases inv.k17Ctrl d' p' with
                | atGather q' hq' hpc' hloc' hw' hp' =>
                  exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                    (fun r hr => by
                      obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                      exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                    (fun r hr => slicePublished_append (hp' r hr))
                | waitingGather q' hq' hpc' hloc' hw' hp' =>
                  exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                    (fun r hr => by
                      obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                      exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                    (fun r hr => slicePublished_append (hp' r hr))
                | retired hpc' hC' =>
                  exact .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hC' }
      · -- `.gather g.w`: executes `seqGemmSegment g dst pid` and retires!
        have hqEq : q = g.w := by omega
        subst hqEq
        have hsegEq : ((seqLaunch g w).program (g.k17Agent dst pid)).segment (.gather g.w) = seqGemmSegment g dst pid := by
          simp [seqLaunch, g.classify_k17, seqK17Program]
        have hnxt : (((seqLaunch g w).program (g.k17Agent dst pid)).next (.gather g.w) s.mem).cursor = none := by
          simp [seqLaunch, g.classify_k17, seqK17Program, Next.cursor]
        have hA : ∀ r < g.M, ∀ k < g.K,
            s.mem.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)) := by
          intro r hr k hk
          have hsr : r / g.rows < g.w :=
            (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)
          have hdivmod : r / g.rows * g.rows + r % g.rows = r := by
            rw [Nat.mul_comm]; exact Nat.div_add_mod r g.rows
          have hcell := inv.sliceData dst ⟨r / g.rows, hsr⟩ (hpub (r / g.rows) hsr) (r % g.rows) (Nat.mod_lt r g.posRows) k hk
          simpa [hdivmod] using hcell
        have hB : ∀ col < g.N, ∀ k < g.K,
            s.mem.cell (g.bCell dst.val col k) = MemCell.of .fp16 (some (bIn dst.val col k)) :=
          inv.localB dst
        have hgd : g.k17StartGuard dst pid.val (s.mem.view (g.k17Agent dst pid)) :=
          (k17StartGuard_of_sameLocal hloc).mp (hinit.k17Init dst pid)
        obtain ⟨mem', hrun', hframe', hC'⟩ := seqGemmSegment_exec g dst pid hgd hA hB
        rw [hsegEq] at hrun
        have hmemEq : mem = mem' := Option.some.inj (hrun.symm.trans hrun')
        subst hmemEq
        have hmemNonC : ∀ p : Addr, p.region ≠ "C" → mem.cell p = s.mem.cell p := by
          intro p hp
          apply hframe' p
          rintro ⟨turn, _, hmem⟩
          exact hp hmem.2.1
        have hmemOtherC : ∀ (d' : Fin g.w) (p' : Fin g.activeCtas), (d' ≠ dst ∨ p' ≠ pid) →
            ∀ p ∈ ctaWriteAddrs g d' p', mem.cell p = s.mem.cell p := by
          intro d' p' hne p hp
          apply hframe' p
          intro hp2
          rcases hne with hnd | hnp
          · obtain ⟨_, _, h1⟩ := hp; obtain ⟨_, _, h2⟩ := hp2
            exact hnd (Fin.ext (Space.global.inj (h1.1.symm.trans h2.1)))
          · by_cases hd : d' = dst
            · subst hd
              obtain ⟨t1, ht1, h1⟩ := hp; obtain ⟨t2, ht2, h2⟩ := hp2
              have hlt1 := (g.shape d').tile_lt_total p'.isLt ht1
              have hlt2 := (g.shape d').tile_lt_total pid.isLt ht2
              have htne : (g.shape d').tileId p'.val t1 ≠ (g.shape d').tileId pid.val t2 := by
                unfold Shape.tileId
                have hp1Lt : p'.val < (g.shape d').sms.val := lt_of_lt_of_le p'.isLt (min_le_left ..)
                have hp2Lt : pid.val < (g.shape d').sms.val := lt_of_lt_of_le pid.isLt (min_le_left ..)
                intro heq
                have hmod : (p'.val + t1 * (g.shape d').sms.val) % (g.shape d').sms.val =
                    (pid.val + t2 * (g.shape d').sms.val) % (g.shape d').sms.val := congrArg (· % _) heq
                rw [Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right,
                  Nat.mod_eq_of_lt hp1Lt, Nat.mod_eq_of_lt hp2Lt] at hmod
                exact hnp (Fin.ext hmod)
              exact g.tileWriteSet_disjoint d' hlt1 hlt2 htne h1.2 h2.2
            · obtain ⟨_, _, h1⟩ := hp; obtain ⟨_, _, h2⟩ := hp2
              exact hd (Fin.ext (Space.global.inj (h1.1.symm.trans h2.1)))
        have hmemConf := (seqGemmSegment_footprintSound g w dst pid).confined s.mem mem hrun'
        have hpubIff : ∀ d sr, g.SlicePublished d sr
            (s.history ++ [.segment (g.k17Agent dst pid) ((seqGemmSegment g dst pid).reads s.mem)
              ((seqGemmSegment g dst pid).writes s.mem)]) ↔ g.SlicePublished d sr s.history := fun d sr => by
          unfold GlobalShape.SlicePublished
          rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
        refine ⟨u, emb, ?_⟩
        refine
          { uReach := inv.uReach
            embLen := inv.embLen
            embMono := inv.embMono
            embBound := fun idx hi => Nat.lt_trans (inv.embBound idx hi) (by simp)
            cellsNonC := fun p hp => (hmemNonC p hp).trans (inv.cellsNonC p hp)
            nonK17PC := fun b hne => by
              dsimp only; rw [Function.update_of_ne (hne dst pid)]; exact inv.nonK17PC b hne
            uK17Start := inv.uK17Start
            histEmb := fun k hk => by
              have hlt := inv.embBound _ (List.getElem_mem (inv.embLen ▸ hk))
              have hm := inv.histEmb k hk
              cases hu : u.history[k]'hk with
              | segment _ _ _ | issued _ _ =>
                rw [hu] at hm; simp only [histMatches, List.getElem?_append_left hlt]; exact hm
              | delivered _ _ _ =>
                rw [hu] at hm; obtain ⟨hst, heq⟩ := hm
                exact ⟨hst, by rw [List.getElem?_append_left hlt]; exact heq⟩
            histClass := fun idx hidx => by
              simp only [List.length_append, List.length_singleton] at hidx
              by_cases hlt : idx < s.history.length
              · rcases inv.histClass idx hlt with h | h
                · exact Or.inl h
                · exact Or.inr (k17Occ_append hlt h)
              · have hEq : idx = s.history.length := by omega
                subst hEq
                refine Or.inr (Or.inr ⟨dst, pid, (seqGemmSegment g dst pid).reads s.mem,
                  (seqGemmSegment g dst pid).writes s.mem, ?_, Or.inr ⟨?_, ?_, ?_⟩⟩)
                · rw [hsegEq]; simp
                · intro p hp; exact seqGemmSegment_reads_subset g dst pid s.mem hp
                · intro p hp; exact seqGemmSegment_writes_subset g dst pid s.mem hp
                · intro r hr
                  obtain ⟨iw, hlt, hiw⟩ := hwaited r hr
                  exact ⟨iw, hlt, by rw [List.getElem?_append_left hlt]; exact hiw⟩
            pendRel := inv.pendRel
            noFence := fun x hx a' m' => by
              rcases List.mem_append.mp hx with h | h
              · exact inv.noFence x h a' m'
              · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
            noProdC := inv.noProdC
            localA := fun r row hrow k hk =>
              (hmemNonC _ (by simp [GlobalShape.aCell])).trans (inv.localA r row hrow k hk)
            localB := fun r col hcol k hk =>
              (hmemNonC _ (by simp [GlobalShape.bCell])).trans (inv.localB r col hcol k hk)
            readyVal := fun d sr => by
              rw [hmemNonC _ (by simp [GlobalShape.readyCell]), inv.readyVal d sr, hsegEq]
              simp only [hpubIff]
            sliceData := fun d sr hp row hrow k hk => by
              rw [hsegEq, hpubIff] at hp
              exact (hmemNonC _ (by simp [GlobalShape.aCell])).trans (inv.sliceData d sr hp row hrow k hk)
            pendSpec := fun o ho => by
              obtain ⟨d, sr, hne, h1, h2, h3, h4⟩ := inv.pendSpec o ho
              refine ⟨d, sr, hne, h1, h2, h3, ?_⟩
              rw [hsegEq, sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4
            delivSpec := fun i a' tr' st' hi => by
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi; exact inv.delivSpec i a' tr' st' hi
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                cases hsub : i - s.history.length <;> simp [hsub] at hi
            delivUnique := fun d sr i j ⟨si, hi⟩ ⟨sj, hj⟩ => by
              have hlti : i < s.history.length := by
                by_contra hge
                rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at hi
                cases hsub : i - s.history.length <;> simp [hsub] at hi
              have hltj : j < s.history.length := by
                by_contra hge
                rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at hj
                cases hsub : j - s.history.length <;> simp [hsub] at hj
              rw [List.getElem?_append_left hlti] at hi
              rw [List.getElem?_append_left hltj] at hj
              exact inv.delivUnique d sr i j ⟨si, hi⟩ ⟨sj, hj⟩
            writerIff := fun d sr hne => by
              rw [hsegEq, sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
              exact inv.writerIff d sr hne
            pendNoDup := inv.pendNoDup
            relayMarkOk := fun d sr hn hl => by
              have hneC : (g.relayMarkWord d sr).region ≠ "C" := by
                simp [GlobalShape.relayMarkWord]
              obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
              rw [hmemNonC _ hneC]
              exact ⟨v, hv, fun h => slicePublished_append (himp h)⟩
            relayWaitCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayWaitCtrl d sr hn hl hp)
            relayPutCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayPutCtrl d sr hn hl hp)
            markUnique := inv.markUnique
            markFresh := inv.markFresh
            prodPC := inv.prodPC
            k17Ctrl := fun d' p' => by
              by_cases heq : d' = dst ∧ p' = pid
              · obtain ⟨rfl, rfl⟩ := heq
                exact .retired (by dsimp only; rw [Function.update_self]; simp [seqLaunch, g.classify_k17, seqK17Program, Next.cursor]) hC'
              · have hnea : g.k17Agent d' p' ≠ g.k17Agent dst pid := by
                  intro h; apply heq
                  have hd : d'.val = dst.val := by
                    have := congrArg (fun x => x.rankOf) h; simpa [GlobalShape.k17Agent] using this
                  have hp : p'.val = pid.val := by
                    have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) h
                    simpa [GlobalShape.k17Agent] using this
                  exact ⟨Fin.ext hd, Fin.ext hp⟩
                have hnotW1 : ¬ (g.k17Agent d' p').within (g.k17Agent dst pid) := by
                  intro hw; apply hnea
                  simp only [GlobalShape.k17Agent, Agent.within, Agent.cta?, Option.some.injEq] at hw
                  exact congrArg Agent.cta hw
                have hnotW2 : ¬ (g.k17Agent dst pid).within (g.k17Agent d' p') := by
                  intro hw; apply hnea
                  simp only [GlobalShape.k17Agent, Agent.within, Agent.cta?, Option.some.injEq] at hw
                  exact (congrArg Agent.cta hw).symm
                have hloc' := hmemConf.2 (g.k17Agent d' p') hnotW1 hnotW2
                cases inv.k17Ctrl d' p' with
                | atGather q' hq' hpc' hlocOld hw' hp' =>
                  exact .atGather q' hq'
                    (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc')
                    (sameLocal_trans' hlocOld hloc')
                    (fun r hr => by
                      obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                      exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                    (fun r hr => slicePublished_append (hp' r hr))
                | waitingGather q' hq' hpc' hlocOld hw' hp' =>
                  exact .waitingGather q' hq'
                    (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc')
                    (sameLocal_trans' hlocOld hloc')
                    (fun r hr => by
                      obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                      exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                    (fun r hr => slicePublished_append (hp' r hr))
                | retired hpc' hCOld =>
                  refine .retired
                    (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') ?_
                  intro turn hturn t i j hr hc
                  have hnePair : d' ≠ dst ∨ p' ≠ pid := by tauto
                  have hmemW : g.cCell d'.val ((g.shape d').offM t + i.val) ((g.shape d').offN t + j.val) ∈
                      ctaWriteAddrs g d' p' :=
                    ⟨turn, hturn, rfl, rfl, _, _, rfl, Nat.le_add_right .., Nat.add_lt_add_left i.isLt _, hr,
                      Nat.le_add_right .., Nat.add_lt_add_left j.isLt _, hc⟩
                  rw [hmemOtherC d' p' hnePair _ hmemW]
                  exact hCOld turn hturn i j hr hc }
  · have hneK17 : ∀ d p, a ≠ g.k17Agent d p := fun d p h => hk17 ⟨d, p, h⟩
    by_cases hidle : g.classifyAgent a = .idle
    · have hpcU := inv.nonK17PC a hneK17
      have hpp := inv.prodPC a; rw [hidle] at hpp
      rw [hpp] at hpcU; simp at hpcU; rw [hpcU] at atPC; cases atPC
    · -- Producer segment step (all 4 producer roles handled uniformly ONCE!)
      have hpcU := inv.nonK17PC a hneK17
      rw [atPC] at hpcU
      obtain ⟨cu, hcu, hlift⟩ := Option.map_eq_some_iff.mp hpcU.symm
      cases cu with
      | waiting _ _ _ => cases hlift
      | ready pcu =>
        cases hlift
        have hprogEq := prod_program_eq g w a hneK17 hidle
        have hsegEq : ((seqLaunch g w).program a).segment (.prod pcu) = ((g.t07Launch w).program a).segment pcu := by
          rw [hprogEq]; rfl
        have hnoop : ((g.t07Launch w).program a).segment pcu = noopSegment a :=
          prod_segment_is_noop g w a hneK17 hidle pcu (hsegEq ▸ hrun)
        rw [hsegEq, hnoop] at hrun
        have hmemEq : mem = s.mem := (Option.some.inj hrun).symm
        subst hmemEq
        have hnxtIndep := prod_next_mem_indep g w a hneK17 hidle pcu s.mem u.mem
        let u' : Config T07PC :=
          { u with
            history := u.history ++ [.segment a ∅ ∅]
            pc := Function.update u.pc a (((g.t07Launch w).program a).next pcu u.mem).cursor }
        have hustep : step (g.t07Launch w) u (.agent a) u' :=
          step.segment hcu hnoop.symm rfl (fun _ hp => by simp [noopSegment] at hp) rfl
        obtain ⟨sched_u, hru⟩ := inv.uReach
        have hru' : Run (g.t07Launch w) ((g.t07Launch w).initial init) (sched_u ++ [.agent a]) u' :=
          catRun hru (.cons hustep (.nil _))
        have hpubIff : ∀ d sr, g.SlicePublished d sr (s.history ++ [.segment a ∅ ∅]) ↔
            g.SlicePublished d sr s.history := fun d sr => by
          unfold GlobalShape.SlicePublished
          rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
        refine ⟨u', emb ++ [s.history.length], ?_⟩
        refine
          { uReach := ⟨_, hru'⟩
            embLen := by simp [u', inv.embLen]
            embMono := list_pairwise_append_singleton inv.embMono inv.embBound
            embBound := fun idx hi => by
              rcases List.mem_append.mp hi with h | h
              · exact Nat.lt_trans (inv.embBound idx h) (by simp)
              · simp only [List.mem_singleton] at h; subst h; simp
            cellsNonC := inv.cellsNonC
            nonK17PC := fun b hne => by
              by_cases hba : b = a
              · subst hba
                dsimp only [u']; rw [Function.update_self, Function.update_self, hprogEq]
                change (liftNext (((g.t07Launch w).program b).next pcu s.mem)).cursor = _
                rw [liftCursor_next, hnxtIndep]
              · dsimp only [u']; rw [Function.update_of_ne hba, Function.update_of_ne hba]
                exact inv.nonK17PC b hne
            uK17Start := fun d p => by
              dsimp only [u']; rw [Function.update_of_ne (Ne.symm (hneK17 d p))]; exact inv.uK17Start d p
            histEmb := fun k hk => by
              simp only [u', List.length_append, List.length_singleton] at hk
              by_cases hlt : k < u.history.length
              · have hk' : k < emb.length := inv.embLen ▸ hlt
                have hembK : (emb ++ [s.history.length])[k]'(by simp [inv.embLen]; omega) = emb[k]'hk' :=
                  List.getElem_append_left hk'
                have huK : (u.history ++ [.segment a ∅ ∅])[k]'(by simp; omega) = u.history[k]'hlt :=
                  List.getElem_append_left hlt
                have hltS := inv.embBound _ (List.getElem_mem hk')
                simp only [u', hembK, huK]
                have hm := inv.histEmb k hlt
                cases hu0 : u.history[k]'hlt with
                | segment _ _ _ | issued _ _ =>
                  rw [hu0] at hm; simp only [histMatches, List.getElem?_append_left hltS]; exact hm
                | delivered _ _ _ =>
                  rw [hu0] at hm; obtain ⟨hst, heq⟩ := hm
                  exact ⟨by simp; omega, by rw [List.getElem_append_left hst, List.getElem?_append_left hltS]; exact heq⟩
              · have hkEq : k = u.history.length := by omega
                subst hkEq
                have hembK : (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen]) = s.history.length := by
                  rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                have huK : (u.history ++ [.segment a ∅ ∅])[u.history.length]'(by simp) = .segment a ∅ ∅ := by
                  rw [List.getElem_append_right le_rfl]; simp
                simp only [u', hembK, huK, histMatches, hsegEq, hnoop, noopSegment]
                simp
            histClass := fun idx hidx => by
              simp only [List.length_append, List.length_singleton] at hidx
              by_cases hlt : idx < s.history.length
              · rcases inv.histClass idx hlt with ⟨k, hk, heq⟩ | hk17'
                · refine Or.inl ⟨k, by simp [u']; omega, ?_⟩
                  rw [List.getElem_append_left (inv.embLen ▸ hk)]; exact heq
                · exact Or.inr (k17Occ_append hlt hk17')
              · have hEq : idx = s.history.length := by omega
                subst hEq
                refine Or.inl ⟨u.history.length, by simp [u'], ?_⟩
                rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
            pendRel := inv.pendRel.imp (fun os ou h =>
              ⟨h.1, h.2.1, h.2.2.1, by obtain ⟨hst, heq⟩ := h.2.2.2; exact ⟨by simp; omega, by rw [List.getElem_append_left hst]; exact heq⟩⟩)
            noFence := fun x hx a' m' => by
              rcases List.mem_append.mp hx with h | h
              · exact inv.noFence x h a' m'
              · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
            noProdC := fun k hk => by
              simp only [u', List.length_append, List.length_singleton] at hk
              by_cases hlt : k < u.history.length
              · have huK : (u.history ++ [.segment a ∅ ∅])[k]'(by simp; omega) = u.history[k]'hlt :=
                  List.getElem_append_left hlt
                simp only [u', huK]; exact inv.noProdC k hlt
              · have hkEq : k = u.history.length := by omega
                subst hkEq
                have huK : (u.history ++ [.segment a ∅ ∅])[u.history.length]'(by simp) = .segment a ∅ ∅ := by
                  rw [List.getElem_append_right le_rfl]; simp
                simp only [u', huK]
                refine ⟨(fun _ _ _ h => by cases h; exact ⟨rfl, rfl⟩),
                  (fun _ k m h => by cases k <;> cases m <;> simp [Occurrence.access] at h),
                  (fun _ _ _ h => by simp [Occurrence.event?] at h),
                  (fun _ _ h => by simp [Occurrence.event?] at h),
                  (fun _ _ h => by cases h)⟩
            localA := inv.localA
            localB := inv.localB
            readyVal := fun d sr => by
              rw [hsegEq, hnoop]; simp only [noopSegment, inv.readyVal d sr, hpubIff]
            sliceData := fun d sr hp => by
              rw [hsegEq, hnoop] at hp; simp only [noopSegment] at hp
              exact inv.sliceData d sr ((hpubIff d sr).mp hp)
            pendSpec := fun o ho => by
              obtain ⟨d, sr, hne', h1, h2, h3, h4⟩ := inv.pendSpec o ho
              refine ⟨d, sr, hne', h1, h2, h3, ?_⟩
              rw [hsegEq, hnoop]; simp only [noopSegment]
              rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4
            delivSpec := fun j a' tr' st' hj => by
              by_cases hlt : j < s.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
                cases hsub : j - s.history.length <;> simp [hsub] at hj
            delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
              have hl₁ : i₁ < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₁
                cases hsub : i₁ - s.history.length <;> simp [hsub] at h₁
              have hl₂ : i₂ < s.history.length := by
                by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₂
                cases hsub : i₂ - s.history.length <;> simp [hsub] at h₂
              rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
              exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
            writerIff := fun d sr hne' => by
              rw [hsegEq, hnoop]; simp only [noopSegment]
              rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
              rw [← inv.writerIff d sr hne']
              by_cases hba : g.sliceWriter d sr = a
              · rw [hba]
                dsimp only [u']; rw [Function.update_self, hcu]
                have hpp := inv.prodPC a
                cases hcls' : g.classifyAgent a with
                | idle => exact False.elim (hidle hcls')
                | k17 d0 p0 => exact False.elim (hneK17 d0 p0 (classifyAgent_eq_k17 hcls'))
                | k18 src' i' =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  rcases hpp with rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.k18Program, Next.cursor, writerPastInit]
                | intra src' dst' _ _ =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  rcases hpp with rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.intraProgram, Next.cursor, writerPastInit]
                | relayWait src' dst' _ _ =>
                  exfalso
                  exact sliceWriter_ne_relayWait d sr src' dst' hne' (hba.trans (classifyAgent_eq_relayWait hcls'))
                | relayPut src' dst' _ _ =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  rcases hpp with rfl | rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.relayPutProgram, Next.cursor, writerPastInit]
              · dsimp only [u']; rw [Function.update_of_ne hba]
            pendNoDup := inv.pendNoDup
            relayMarkOk := fun d sr hn hl => by
              obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
              exact ⟨v, hv, fun h => slicePublished_append (himp h)⟩
            relayWaitCtrl := fun d sr hn hl hp => by
              apply slicePublished_append
              by_cases hba : g.relayWaitAgent sr d = a
              · rw [hba] at hp
                dsimp only [u'] at hp; rw [Function.update_self] at hp
                have hcw : g.classifyAgent a = .relayWait sr d hn hl := by rw [← hba, g.classify_relayWait sr d hn hl]
                apply inv.relayWaitCtrl d sr hn hl
                rw [hba, hcu]
                have hpp := inv.prodPC a; rw [hcw, hcu] at hpp; simp at hpp
                rcases hpp with rfl | rfl | rfl
                · simp [GlobalShape.t07Launch, hcw, GlobalShape.relayWaitProgram, Next.cursor,
                    GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at hp
                · left; rfl
                · right; right; left; rfl
              · dsimp only [u'] at hp; rw [Function.update_of_ne hba] at hp
                exact inv.relayWaitCtrl d sr hn hl hp
            relayPutCtrl := fun d sr hn hl hp => by
              apply slicePublished_append
              by_cases hba : g.relayPutAgent sr d = a
              · rw [hba] at hp
                dsimp only [u'] at hp; rw [Function.update_self] at hp
                have hcp : g.classifyAgent a = .relayPut sr d hn hl := by rw [← hba, g.classify_relayPut sr d hn hl]
                apply inv.relayPutCtrl d sr hn hl
                rw [hba, hcu]
                have hpp := inv.prodPC a; rw [hcp, hcu] at hpp; simp at hpp
                rcases hpp with rfl | rfl | rfl
                · simp [GlobalShape.t07Launch, hcp, GlobalShape.relayPutProgram, Next.cursor,
                    GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hp
                · left; rfl
                · simp [GlobalShape.t07Launch, hcp, GlobalShape.relayPutProgram, Next.cursor] at hp
              · dsimp only [u'] at hp; rw [Function.update_of_ne hba] at hp
                exact inv.relayPutCtrl d sr hn hl hp
            markUnique := markUnique_append_nonAdd inv.markUnique (fun _ _ h => by simp [Occurrence.event?] at h)
            markFresh := fun d sr hn hl hnb => by
              apply markFresh_append_nonAdd _ (fun _ _ h => by simp [Occurrence.event?] at h)
              apply inv.markFresh d sr hn hl
              by_cases hba : g.relayWaitAgent sr d = a
              · rw [hba] at hnb
                dsimp only [u'] at hnb; rw [Function.update_self] at hnb
                have hcw : g.classifyAgent a = .relayWait sr d hn hl := by rw [← hba, g.classify_relayWait sr d hn hl]
                have hpp := inv.prodPC a; rw [hcw, hcu] at hpp; simp at hpp
                rw [hba, hcu]
                rcases hpp with rfl | rfl | rfl
                · left; rfl
                · right; right; left; rfl
                · simp [relayWaitNotBumped, GlobalShape.t07Launch, hcw, GlobalShape.relayWaitProgram, Next.cursor] at hnb
              · dsimp only [u'] at hnb; rw [Function.update_of_ne hba] at hnb; exact hnb
            prodPC := fun b => by
              by_cases hba : b = a
              · subst hba
                have hpp := inv.prodPC b
                cases hcls' : g.classifyAgent b with
                | idle => exact False.elim (hidle hcls')
                | k17 d0 p0 => exact False.elim (hneK17 d0 p0 (classifyAgent_eq_k17 hcls'))
                | k18 src' i' =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  dsimp only [u']; rw [Function.update_self]
                  rcases hpp with rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.k18Program, Next.cursor, GlobalShape.k18Dst]
                | intra src' dst' _ _ =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  dsimp only [u']; rw [Function.update_self]
                  rcases hpp with rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.intraProgram, Next.cursor]
                | relayWait src' dst' _ _ =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  dsimp only [u']; rw [Function.update_self]
                  rcases hpp with rfl | rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.relayWaitProgram, Next.cursor]
                | relayPut src' dst' _ _ =>
                  rw [hcls', hcu] at hpp; simp at hpp
                  dsimp only [u']; rw [Function.update_self]
                  rcases hpp with rfl | rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.relayPutProgram, Next.cursor]
              · have hpp := inv.prodPC b
                cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp
                all_goals (try simp only [u', Function.update_of_ne hba]; exact hpp)
            k17Ctrl := fun d' p' => by
              have hnea : g.k17Agent d' p' ≠ a := Ne.symm (hneK17 d' p')
              cases inv.k17Ctrl d' p' with
              | atGather q' hq' hpc' hloc' hw' hp' =>
                exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                  (fun r hr => by
                    obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                    exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                  (fun r hr => slicePublished_append (hp' r hr))
              | waitingGather q' hq' hpc' hloc' hw' hp' =>
                exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                  (fun r hr => by
                    obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                    exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                  (fun r hr => slicePublished_append (hp' r hr))
              | retired hpc' hC' =>
                exact .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hC' }

private theorem step_seqInv_fire (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (_hinit : g.InitData aIn bIn init) {s : Config SeqPC} {u : Config T07PC} {emb : List Nat}
    (inv : SeqInv g w aIn bIn init s u emb)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → SeqPC}
    {fin : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (hown : ∀ e ∈ h :: t, e.actor.within a)
    (hfg : FireGroup (seqLaunch g w) a s.toMachine (h :: t) fin vs) :
    ∃ u' emb', SeqInv g w aIn bIn init
      { mem := fin.mem
        history := fin.history
        pending := fin.pending
        pc := Function.update s.pc a (some (.ready (k vs))) }
      u' emb' := by
  by_cases hk17 : ∃ dst pid, a = g.k17Agent dst pid
  · obtain ⟨dst, pid, rfl⟩ := hk17
    cases hctrl : inv.k17Ctrl dst pid with
    | atGather _ _ hpc _ _ _ => rw [hpc] at atPC; cases atPC
    | retired hpc _ => rw [hpc] at atPC; cases atPC
    | waitingGather q hq hpc hloc hwaited hpub =>
      rw [hpc] at atPC
      simp only [Option.some.injEq, Cursor.waiting.injEq] at atPC
      obtain ⟨rfl, rfl, rfl⟩ := atPC
      cases hfg with
      | cons _ _ _ f0 fg1 =>
        cases fg1
        cases f0 with
        | wait _ _ _ _ _ actual hread hholds =>
          -- `ready[dst][q] == g.value` holds, so `SlicePublished dst ⟨q, hq⟩ s.history`!
          have hpubQ : g.SlicePublished dst ⟨q, hq⟩ s.history := by
            have hr := inv.readyVal dst ⟨q, hq⟩
            have hvalEq : (s.mem.cell (g.readyCell dst.val q)).readAs .nat = some g.value := by
              have hEq : actual = g.value := by simpa [Cmp.holds] using hholds
              rw [← hEq]; exact hread
            rw [hr] at hvalEq
            by_cases hp : g.SlicePublished dst ⟨q, hq⟩ s.history
            · exact hp
            · rw [if_neg hp] at hvalEq
              change some 0 = some g.value at hvalEq
              have h0 := Option.some.inj hvalEq
              have := g.valPos; omega
          have hpubIff : ∀ d sr, g.SlicePublished d sr
              (s.history ++ [.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩]) ↔
              g.SlicePublished d sr s.history := fun d sr => by
            unfold GlobalShape.SlicePublished
            rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
          refine ⟨u, emb, ?_⟩
          refine
            { uReach := inv.uReach
              embLen := inv.embLen
              embMono := inv.embMono
              embBound := fun idx hi => Nat.lt_trans (inv.embBound idx hi) (by simp)
              cellsNonC := inv.cellsNonC
              nonK17PC := fun b hne => by
                dsimp only; rw [Function.update_of_ne (hne dst pid)]; exact inv.nonK17PC b hne
              uK17Start := inv.uK17Start
              histEmb := fun k hk => by
                have hlt := inv.embBound _ (List.getElem_mem (inv.embLen ▸ hk))
                have hm := inv.histEmb k hk
                cases hu : u.history[k]'hk with
                | segment _ _ _ | issued _ _ =>
                  rw [hu] at hm; simp only [histMatches, List.getElem?_append_left hlt]; exact hm
                | delivered _ _ _ =>
                  rw [hu] at hm; obtain ⟨hst, heq⟩ := hm
                  exact ⟨hst, by rw [List.getElem?_append_left hlt]; exact heq⟩
              histClass := fun idx hidx => by
                simp only [List.length_append, List.length_singleton] at hidx
                by_cases hlt : idx < s.history.length
                · rcases inv.histClass idx hlt with h | h
                  · exact Or.inl h
                  · exact Or.inr (k17Occ_append hlt h)
                · have hEq : idx = s.history.length := by omega
                  subst hEq
                  exact Or.inr (Or.inl ⟨dst, pid, q, hq, by simp⟩)
              pendRel := inv.pendRel
              noFence := fun x hx a' m' => by
                rcases List.mem_append.mp hx with h | h
                · exact inv.noFence x h a' m'
                · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, Shape.waitEvent]
              noProdC := inv.noProdC
              localA := inv.localA
              localB := inv.localB
              readyVal := fun d sr => by simp only [inv.readyVal d sr, hpubIff]
              sliceData := fun d sr hp => inv.sliceData d sr ((hpubIff d sr).mp hp)
              pendSpec := fun o ho => by
                obtain ⟨d, sr, hne, h1, h2, h3, h4⟩ := inv.pendSpec o ho
                exact ⟨d, sr, hne, h1, h2, h3, by rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4⟩
              delivSpec := fun j a' tr' st' hj => by
                by_cases hlt : j < s.history.length
                · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
                · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
                  cases hsub : j - s.history.length <;> simp [hsub] at hj
              delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
                have hl₁ : i₁ < s.history.length := by
                  by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₁
                  cases hsub : i₁ - s.history.length <;> simp [hsub] at h₁
                have hl₂ : i₂ < s.history.length := by
                  by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₂
                  cases hsub : i₂ - s.history.length <;> simp [hsub] at h₂
                rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
                exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
              writerIff := fun d sr hne => by
                rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact inv.writerIff d sr hne
              pendNoDup := inv.pendNoDup
              relayMarkOk := fun d sr hn hl => by
                obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
                exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
              relayWaitCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayWaitCtrl d sr hn hl hp)
              relayPutCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayPutCtrl d sr hn hl hp)
              markUnique := inv.markUnique
              markFresh := inv.markFresh
              prodPC := inv.prodPC
              k17Ctrl := fun d' p' => by
                by_cases heq : d' = dst ∧ p' = pid
                · obtain ⟨rfl, rfl⟩ := heq
                  refine .atGather (q + 1) hq (by dsimp only; rw [Function.update_self]) hloc ?_ ?_
                  · intro r hr
                    by_cases hlt : r < q
                    · obtain ⟨iw, hiwLt, hiw⟩ := hwaited r hlt
                      exact ⟨iw, Nat.lt_trans hiwLt (by simp), by rw [List.getElem?_append_left hiwLt]; exact hiw⟩
                    · have hrEq : r = q := by omega
                      subst hrEq
                      exact ⟨s.history.length, by simp, by simp⟩
                  · intro r hr
                    by_cases hlt : r < q
                    · exact slicePublished_append (hpub r hlt)
                    · have hrEq : r = q := by omega
                      subst hrEq
                      exact slicePublished_append hpubQ
                · have hnea : g.k17Agent d' p' ≠ g.k17Agent dst pid := by
                    intro h; apply heq
                    have hd : d'.val = dst.val := by
                      have := congrArg (fun x => x.rankOf) h; simpa [GlobalShape.k17Agent] using this
                    have hp : p'.val = pid.val := by
                      have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) h
                      simpa [GlobalShape.k17Agent] using this
                    exact ⟨Fin.ext hd, Fin.ext hp⟩
                  cases inv.k17Ctrl d' p' with
                  | atGather q' hq' hpc' hloc' hw' hp' =>
                    exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                      (fun r hr => by
                        obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                        exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                      (fun r hr => slicePublished_append (hp' r hr))
                  | waitingGather q' hq' hpc' hloc' hw' hp' =>
                    exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                      (fun r hr => by
                        obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                        exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                      (fun r hr => slicePublished_append (hp' r hr))
                  | retired hpc' hC' =>
                    exact .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hC' }
  · have hneK17 : ∀ d p, a ≠ g.k17Agent d p := fun d p h => hk17 ⟨d, p, h⟩
    by_cases hidle : g.classifyAgent a = .idle
    · have hpcU := inv.nonK17PC a hneK17
      have hpp := inv.prodPC a; rw [hidle] at hpp
      rw [hpp] at hpcU; simp at hpcU; rw [hpcU] at atPC; cases atPC
    · -- Producer fire step: mirrors the exact same `step.fire` in `t07Launch` (elaborated ONCE!)
      have hpcU := inv.nonK17PC a hneK17
      rw [atPC] at hpcU
      obtain ⟨cu, hcu, hlift⟩ := Option.map_eq_some_iff.mp hpcU.symm
      cases cu with
      | ready _ => cases hlift
      | waiting hu tu ku =>
        simp only [liftCursor, Cursor.waiting.injEq] at hlift
        obtain ⟨rfl, rfl, rfl⟩ := hlift
        cases hfg with
        | cons hacc0 havail0 hord0 f0 fg1 =>
          -- Every producer emits a singleton group (`tu = []`)
          have htuNil : tu = [] := prod_waiting_tu_nil hneK17 hidle hcu (seqInv_prodPCOk inv a)
          subst htuNil
          cases fg1
          -- Case-split on the exact `Fire` event fired by this producer
          have hpp := inv.prodPC a
          -- Helper: no fence in `u.history`
          have hnoFenceU : ∀ x ∈ u.history, ∀ a' m', x.event? ≠ some (a', .fence m') := by
            intro x hx a' m'
            obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hx
            have hm := inv.histEmb k hk
            have hmemS : ∀ y, s.history[emb[k]'(inv.embLen ▸ hk)]? = some y → y ∈ s.history := fun y hy =>
              List.mem_of_getElem? hy
            cases hx' : u.history[k]'hk with
            | segment _ _ _ => simp [Occurrence.event?]
            | issued a0 e0 =>
              rw [hx'] at hm
              exact inv.noFence _ (hmemS _ hm) a' m'
            | delivered _ _ _ => simp [Occurrence.event?]
          have hnoPendingFenceU : ∀ e : Emission, (∀ n o, e.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) →
              ¬ PendingFence u.toMachine e := by
            intro e hnr hpf
            rcases hpf with ⟨_, _, idx, mode, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨n, o, heq⟩, _⟩
            · obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
              exact hnoFenceU x (List.mem_of_getElem? hx) _ _ hxe
            · exact hnr n o heq
          -- Common lemma: every producer fire event has `e.actor = a` and is one of:
          -- (1) `.initiate (g.sliceTransfer d sr)` (from `k18`, `intra`, or `relayPut`)
          -- (2) `.wait (.word (g.readyCell rel src)) .eq g.value (.shmem .acquire)` (from `relayWait`)
          -- (3) `.bump (g.relayBook src dst).release` (from `relayWait`)
          -- (4) `.wait (g.relayBook src dst).acquire` (from `relayPut`)
          have hcase :
              (∃ (d sr : Fin g.w) (hnes : sr ≠ d),
                a = g.sliceWriter d sr ∧
                hu = ⟨a, .initiate (g.sliceTransfer d sr), .noValue⟩ ∧
                (∀ vs, writerPastInit (some (.ready (ku vs)))) ∧
                ((g.sliceTransfer d sr).src.map s.mem.cell = g.slicePayload aIn sr.val) ∧
                ((g.sliceTransfer d sr).src.map u.mem.cell = g.slicePayload aIn sr.val) ∧
                ¬ writerPastInit (u.pc a)) ∨
              (∃ (d sr : Fin g.w) (hn : sr.val / g.l ≠ d.val / g.l) (hl : sr.val % g.l ≠ d.val % g.l),
                a = g.relayWaitAgent sr d ∧
                ((hu = ⟨a, .wait (.word (g.readyCell (relayRank g.n g.l g.posL d sr).val sr.val)) .eq g.value (.shmem .acquire), .noValue⟩ ∧
                  ∀ vs, ku vs = .relayMark) ∨
                 (hu = ⟨a, (g.relayBook sr d).release, .noValue⟩ ∧
                  ∀ vs, ku vs = .relayWaitDone))) ∨
              (∃ (d sr : Fin g.w) (hn : sr.val / g.l ≠ d.val / g.l) (hl : sr.val % g.l ≠ d.val % g.l),
                a = g.relayPutAgent sr d ∧
                hu = ⟨a, (g.relayBook sr d).acquire, .noValue⟩ ∧
                ∀ vs, ku vs = .relayPut) := by
            cases hcls' : g.classifyAgent a with
            | idle => exact False.elim (hidle hcls')
            | k17 d0 p0 => exact False.elim (hneK17 d0 p0 (classifyAgent_eq_k17 hcls'))
            | k18 src' i' =>
              rw [hcls'] at hpp
              have ha' := classifyAgent_eq_k18 hcls'
              rw [hcu] at hpp; simp at hpp
              rcases hpp with ⟨rfl, rfl⟩
              let d := g.k18Dst src' i'
              have hnes : src' ≠ d := by
                have hav := Routing.avoids_home_node g.posL src' i'
                intro heq; exact hav.1 (congrArg (fun x : Fin g.w => x.val / g.l) heq.symm)
              have htrEq : g.copyTransfer src'.val src'.val d.val = g.sliceTransfer d src' := by
                unfold GlobalShape.sliceTransfer
                rw [g.k18Dst_path src' i']
              have hsw : a = g.sliceWriter d src' := ha'.trans (g.sliceWriter_k18 src' i').symm
              have hpayS : (g.sliceTransfer d src').src.map s.mem.cell = g.slicePayload aIn src'.val := by
                rw [← htrEq]
                unfold GlobalShape.copyTransfer GlobalShape.sliceCells GlobalShape.slicePayload
                simp only [List.map_map]
                apply List.map_congr_left
                intro off hoff
                have hoffLt : off < g.sliceSize := List.mem_range.mp hoff
                have hrow : off / g.K < g.rows :=
                  (Nat.div_lt_iff_lt_mul g.posK).mpr (by simpa [GlobalShape.sliceSize, Nat.mul_comm] using hoffLt)
                have hk : off % g.K < g.K := Nat.mod_lt off g.posK
                have hcell := inv.localA src' (off / g.K) hrow (off % g.K) hk
                have hoffEq : src'.val * g.sliceSize + off = (src'.val * g.rows + off / g.K) * g.K + off % g.K := by
                  unfold GlobalShape.sliceSize
                  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (off / g.K) g.K, Nat.div_add_mod]
                simpa [GlobalShape.aCell, hoffEq] using hcell
              have hpayU : (g.sliceTransfer d src').src.map u.mem.cell = g.slicePayload aIn src'.val := by
                rw [← hpayS]
                apply List.map_congr_left
                intro p hp
                rw [← htrEq] at hp
                obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
                exact (inv.cellsNonC _ (by simp)).symm
              exact Or.inl ⟨d, src', hnes, hsw, by rw [ha', htrEq], fun _ => Or.inl rfl, hpayS, hpayU,
                by rw [hcu]; simp [writerPastInit]⟩
            | intra src' dst' hn' hne' =>
              rw [hcls'] at hpp
              have ha' := classifyAgent_eq_intra hcls'
              rw [hcu] at hpp; simp at hpp
              rcases hpp with ⟨rfl, rfl⟩
              have htrEq : g.copyTransfer src'.val src'.val dst'.val = g.sliceTransfer dst' src' := by
                have hpath : writerPath g.n g.l g.posL dst' src' = .directIntra := by
                  unfold writerPath
                  split_ifs <;> first | rfl | exact False.elim (hne' ‹_›) | exact False.elim (‹_› hn')
                unfold GlobalShape.sliceTransfer; rw [hpath]
              have hsw : a = g.sliceWriter dst' src' := ha'.trans (g.sliceWriter_directIntra hn' hne').symm
              have hpayS : (g.sliceTransfer dst' src').src.map s.mem.cell = g.slicePayload aIn src'.val := by
                rw [← htrEq]
                unfold GlobalShape.copyTransfer GlobalShape.sliceCells GlobalShape.slicePayload
                simp only [List.map_map]
                apply List.map_congr_left
                intro off hoff
                have hoffLt : off < g.sliceSize := List.mem_range.mp hoff
                have hrow : off / g.K < g.rows :=
                  (Nat.div_lt_iff_lt_mul g.posK).mpr (by simpa [GlobalShape.sliceSize, Nat.mul_comm] using hoffLt)
                have hk : off % g.K < g.K := Nat.mod_lt off g.posK
                have hcell := inv.localA src' (off / g.K) hrow (off % g.K) hk
                have hoffEq : src'.val * g.sliceSize + off = (src'.val * g.rows + off / g.K) * g.K + off % g.K := by
                  unfold GlobalShape.sliceSize
                  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (off / g.K) g.K, Nat.div_add_mod]
                simpa [GlobalShape.aCell, hoffEq] using hcell
              have hpayU : (g.sliceTransfer dst' src').src.map u.mem.cell = g.slicePayload aIn src'.val := by
                rw [← hpayS]
                apply List.map_congr_left
                intro p hp
                rw [← htrEq] at hp
                obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
                exact (inv.cellsNonC _ (by simp)).symm
              exact Or.inl ⟨dst', src', hne', hsw, by rw [ha', htrEq], fun _ => Or.inr (Or.inl rfl), hpayS, hpayU,
                by rw [hcu]; simp [writerPastInit]⟩
            | relayWait src' dst' hn' hl' =>
              rw [hcls'] at hpp
              have ha' := classifyAgent_eq_relayWait hcls'
              rw [hcu] at hpp; simp at hpp
              rcases hpp with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
              · exact Or.inr (Or.inl ⟨dst', src', hn', hl', ha', Or.inl ⟨by rw [ha'], fun _ => rfl⟩⟩)
              · exact Or.inr (Or.inl ⟨dst', src', hn', hl', ha', Or.inr ⟨by rw [ha'], fun _ => rfl⟩⟩)
            | relayPut src' dst' hn' hl' =>
              rw [hcls'] at hpp
              have ha' := classifyAgent_eq_relayPut hcls'
              rw [hcu] at hpp; simp at hpp
              rcases hpp with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
              · exact Or.inr (Or.inr ⟨dst', src', hn', hl', ha', by rw [ha'], fun _ => rfl⟩)
              · have hne' : src' ≠ dst' := fun h => hn' (by rw [h])
                have hpath : writerPath g.n g.l g.posL dst' src' = .relayed (relayRank g.n g.l g.posL dst' src') := by
                  unfold writerPath
                  split_ifs <;> first | rfl | exact False.elim (hne' ‹_›) | exact False.elim (hn' ‹_›) | exact False.elim (hl' ‹_›)
                have htrEq : g.copyTransfer (relayRank g.n g.l g.posL dst' src').val src'.val dst'.val =
                    g.sliceTransfer dst' src' := by
                  unfold GlobalShape.sliceTransfer; rw [hpath]
                have hsw : a = g.sliceWriter dst' src' := ha'.trans (g.sliceWriter_relayed hn' hl').symm
                have hrelPub : g.SlicePublished (relayRank g.n g.l g.posL dst' src') src' s.history := by
                  have hcu' : u.pc (g.relayPutAgent src' dst') = some (.waiting ⟨g.relayPutAgent src' dst', .initiate (g.sliceTransfer dst' src'), .noValue⟩ [] (fun _ => .relayPutDone)) := by
                    rw [← ha', hcu, ha', htrEq]
                  exact inv.relayPutCtrl dst' src' hn' hl' (Or.inr hcu')
                have hpayS : (g.sliceTransfer dst' src').src.map s.mem.cell = g.slicePayload aIn src'.val := by
                  rw [← htrEq]
                  unfold GlobalShape.copyTransfer GlobalShape.sliceCells GlobalShape.slicePayload
                  simp only [List.map_map]
                  apply List.map_congr_left
                  intro off hoff
                  have hoffLt : off < g.sliceSize := List.mem_range.mp hoff
                  have hrow : off / g.K < g.rows :=
                    (Nat.div_lt_iff_lt_mul g.posK).mpr (by simpa [GlobalShape.sliceSize, Nat.mul_comm] using hoffLt)
                  have hk : off % g.K < g.K := Nat.mod_lt off g.posK
                  have hcell := inv.sliceData (relayRank g.n g.l g.posL dst' src') src' hrelPub (off / g.K) hrow (off % g.K) hk
                  have hoffEq2 : src'.val * g.sliceSize + off = (src'.val * g.rows + off / g.K) * g.K + off % g.K := by
                    unfold GlobalShape.sliceSize
                    rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (off / g.K) g.K, Nat.div_add_mod]
                  simpa [GlobalShape.aCell, hoffEq2] using hcell
                have hpayU : (g.sliceTransfer dst' src').src.map u.mem.cell = g.slicePayload aIn src'.val := by
                  rw [← hpayS]
                  apply List.map_congr_left
                  intro p hp
                  rw [← htrEq] at hp
                  obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
                  exact (inv.cellsNonC _ (by simp)).symm
                exact Or.inl ⟨dst', src', hne', hsw, by rw [ha', htrEq], fun _ => Or.inr (Or.inr (Or.inl rfl)),
                  hpayS, hpayU, by rw [hcu]; simp [writerPastInit]⟩
          -- Handle the 3 producer fire subcases!
          have hpubIff : ∀ d sr, g.SlicePublished d sr (s.history ++ [.issued a hu]) ↔
              g.SlicePublished d sr s.history := fun d sr => by
            unfold GlobalShape.SlicePublished
            rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
          rcases hcase with ⟨d0, sr0, hne0, hsw0, hhu0, hpast0, hpayS0, hpayU0, hnotPast0⟩ |
            ⟨d0, sr0, hn0, hl0, ha0, (⟨hhu0, hku0⟩ | ⟨hhu0, hku0⟩)⟩ |
            ⟨d0, sr0, hn0, hl0, ha0, hhu0, hku0⟩
          · -- Subcase 1: `.initiate (g.sliceTransfer d0 sr0)`
            subst hhu0
            cases f0 with
            | initiate _ _ hlen =>
              have hnotDeliv : ¬ g.SliceDelivered d0 sr0 s.history := by
                intro hd; exact hnotPast0 ((inv.writerIff d0 sr0 hne0).mpr (Or.inl hd) |> fun h => by rwa [← hsw0] at h)
              have hnotPend : ¬ ∃ o ∈ s.pending, o.transfer = g.sliceTransfer d0 sr0 := by
                intro hp; exact hnotPast0 ((inv.writerIff d0 sr0 hne0).mpr (Or.inr hp) |> fun h => by rwa [← hsw0] at h)
              have hnbi : (g.sliceTransfer d0 sr0).nbi = Bool.false := g.sliceTransfer_nbi d0 sr0
              let o_s : Outstanding := ⟨a, g.sliceTransfer d0 sr0, s.history.length,
                if (g.sliceTransfer d0 sr0).nbi then none else some ((g.sliceTransfer d0 sr0).src.map s.mem.cell)⟩
              let o_u : Outstanding := ⟨a, g.sliceTransfer d0 sr0, u.history.length,
                if (g.sliceTransfer d0 sr0).nbi then none else some ((g.sliceTransfer d0 sr0).src.map u.mem.cell)⟩
              let u' : Config T07PC :=
                { mem := u.mem
                  history := u.history ++ [.issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩]
                  pending := o_u :: u.pending
                  pc := Function.update u.pc a (some (.ready (ku [none]))) }
              have hfgU : FireGroup (g.t07Launch w) a u.toMachine [⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩] u'.toMachine [none] := by
                refine .cons hacc0 (fun k p m hpm => (inFlight_iff_of_inv inv p).not.mp (havail0 k p m hpm))
                  (hnoPendingFenceU _ (by intro _ _ h; cases h)) (.initiate _ _ hlen) (.nil _)
              have hustep : step (g.t07Launch w) u (.agent a) u' := step.fire hcu hown hfgU
              obtain ⟨sched_u, hru⟩ := inv.uReach
              have hru' := catRun hru (.cons hustep (.nil _))
              refine ⟨u', emb ++ [s.history.length], ?_⟩
              refine
                { uReach := ⟨_, hru'⟩
                  embLen := by simp [u', inv.embLen]
                  embMono := list_pairwise_append_singleton inv.embMono inv.embBound
                  embBound := fun idx hi => by
                    rcases List.mem_append.mp hi with h | h
                    · exact Nat.lt_trans (inv.embBound idx h) (by simp)
                    · simp only [List.mem_singleton] at h; subst h; simp
                  cellsNonC := inv.cellsNonC
                  nonK17PC := fun b hne => by
                    by_cases hba : b = a
                    · subst hba; simp [u', Function.update_self, liftCursor]
                    · simp [u', Function.update_of_ne hba]; exact inv.nonK17PC b hne
                  uK17Start := fun d p => by
                    change Function.update u.pc a _ (g.k17Agent d p) = _
                    rw [Function.update_of_ne (Ne.symm (hneK17 d p))]; exact inv.uK17Start d p
                  histEmb := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have hk' : k < emb.length := inv.embLen ▸ hlt
                      have hembK : (emb ++ [s.history.length])[k]'(by simp [inv.embLen]; omega) = emb[k]'hk' :=
                        List.getElem_append_left hk'
                      have huK : (u.history ++ [.issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩])[k]'(by simp; omega) =
                          u.history[k]'hlt := List.getElem_append_left hlt
                      have hltS := inv.embBound _ (List.getElem_mem hk')
                      simp only [u', hembK, huK]
                      have hm := inv.histEmb k hlt
                      cases hu0 : u.history[k]'hlt with
                      | segment _ _ _ | issued _ _ =>
                        rw [hu0] at hm; simp only [histMatches, List.getElem?_append_left hltS]; exact hm
                      | delivered _ _ _ =>
                        rw [hu0] at hm; obtain ⟨hst, heq⟩ := hm
                        exact ⟨by simp; omega, by rw [List.getElem_append_left hst, List.getElem?_append_left hltS]; exact heq⟩
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      have hembK : (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen]) = s.history.length := by
                        rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                      have huK : (u.history ++ [.issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩])[u.history.length]'(by simp) =
                          .issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩ := by
                        rw [List.getElem_append_right le_rfl]; simp
                      simp only [u', hembK, huK, histMatches]; simp
                  histClass := fun idx hidx => by
                    simp only [List.length_append, List.length_singleton] at hidx
                    by_cases hlt : idx < s.history.length
                    · rcases inv.histClass idx hlt with ⟨k, hk, heq⟩ | hk17
                      · refine Or.inl ⟨k, by simp [u']; omega, ?_⟩
                        rw [List.getElem_append_left (inv.embLen ▸ hk)]; exact heq
                      · exact Or.inr (k17Occ_append hlt hk17)
                    · have hEq : idx = s.history.length := by omega
                      subst hEq
                      refine Or.inl ⟨u.history.length, by simp [u'], ?_⟩
                      rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                  pendRel := List.Forall₂.cons
                    ⟨rfl, rfl, by simp [o_s, o_u, hnbi, hpayS0, hpayU0],
                     by refine ⟨by simp [o_u, inv.embLen], ?_⟩
                        change s.history.length = (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen])
                        rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]⟩
                    (inv.pendRel.imp (fun os ou h =>
                      ⟨h.1, h.2.1, h.2.2.1, by obtain ⟨hst, heq⟩ := h.2.2.2; exact ⟨by simp; omega, by rw [List.getElem_append_left hst]; exact heq⟩⟩))
                  noFence := fun x hx a' m' => by
                    rcases List.mem_append.mp hx with h | h
                    · exact inv.noFence x h a' m'
                    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
                  noProdC := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have huK : (u.history ++ [.issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩])[k]'(by simp; omega) =
                          u.history[k]'hlt := List.getElem_append_left hlt
                      simp only [u', huK]; exact inv.noProdC k hlt
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      have huK : (u.history ++ [.issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩])[u.history.length]'(by simp) =
                          .issued a ⟨a, .initiate (g.sliceTransfer d0 sr0), .noValue⟩ := by
                        rw [List.getElem_append_right le_rfl]; simp
                      simp only [u', huK]
                      have hsrcReg : ∀ p ∈ (g.sliceTransfer d0 sr0).src, p.region = "A" := by
                        intro p hp
                        unfold GlobalShape.sliceTransfer at hp
                        cases hwp : writerPath g.n g.l g.posL d0 sr0 <;> rw [hwp] at hp <;>
                          (simp only [GlobalShape.copyTransfer, GlobalShape.sliceCells, List.mem_map] at hp;
                           obtain ⟨_, _, hEq⟩ := hp; rw [← hEq])
                      refine ⟨(fun _ _ _ h => by cases h),
                        (fun p kd m hacc => by
                          simp only [Occurrence.access, Event.accesses, hnbi, Bool.false_eq_true, ↓reduceIte,
                            List.mem_map] at hacc
                          obtain ⟨q, hq, hEq⟩ := hacc
                          have hqp : q = p := by cases hEq; rfl
                          rw [← hqp, hsrcReg q hq]; decide),
                        (fun _ _ _ h1 h2 => by simp [Occurrence.event?] at h1; subst h1; simp [Event.releaseOf?] at h2),
                        (fun _ _ h1 h2 => by simp [Occurrence.event?] at h1; subst h1; simp [Event.bump?] at h2),
                        (fun _ _ h1 => by
                          cases h1
                          intro q kd m hacc hkw
                          simp only [Event.accesses, hnbi, Bool.false_eq_true, ↓reduceIte, List.mem_map] at hacc
                          obtain ⟨_, _, hEq⟩ := hacc; cases hEq; cases hkw)⟩
                  localA := inv.localA
                  localB := inv.localB
                  readyVal := fun d sr => by simp only [inv.readyVal d sr, hpubIff]
                  sliceData := fun d sr hp => inv.sliceData d sr ((hpubIff d sr).mp hp)
                  pendSpec := fun o ho => by
                    rcases List.mem_cons.mp ho with rfl | ho'
                    · exact ⟨d0, sr0, hne0, hsw0, rfl, by simp [o_s, hnbi, hpayS0],
                        by rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact hnotDeliv⟩
                    · obtain ⟨d, sr, hne', h1, h2, h3, h4⟩ := inv.pendSpec o ho'
                      exact ⟨d, sr, hne', h1, h2, h3, by rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4⟩
                  delivSpec := fun j a' tr' st' hj => by
                    by_cases hlt : j < s.history.length
                    · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
                      cases hsub : j - s.history.length <;> simp [hsub] at hj
                  delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
                    have hl₁ : i₁ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₁
                      cases hsub : i₁ - s.history.length <;> simp [hsub] at h₁
                    have hl₂ : i₂ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₂
                      cases hsub : i₂ - s.history.length <;> simp [hsub] at h₂
                    rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
                    exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
                  writerIff := fun d sr hne' => by
                    rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
                    by_cases heq : d = d0 ∧ sr = sr0
                    · obtain ⟨rfl, rfl⟩ := heq
                      rw [← hsw0]
                      constructor
                      · intro _; exact Or.inr ⟨o_s, List.mem_cons_self .., rfl⟩
                      · intro _; change writerPastInit (Function.update u.pc a _ a); rw [Function.update_self]; exact hpast0 _
                    · have hneW : g.sliceWriter d sr ≠ a := fun hw =>
                        heq (sliceWriter_inj hne' hne0 (hw.trans hsw0))
                      change writerPastInit (Function.update u.pc a _ (g.sliceWriter d sr)) ↔ _
                      rw [Function.update_of_ne hneW, inv.writerIff d sr hne']
                      constructor
                      · rintro (hd | ⟨o, ho, ht⟩)
                        · exact Or.inl hd
                        · exact Or.inr ⟨o, List.mem_cons_of_mem _ ho, ht⟩
                      · rintro (hd | ⟨o, ho, ht⟩)
                        · exact Or.inl hd
                        · rcases List.mem_cons.mp ho with rfl | ho'
                          · exact False.elim (heq (sliceTransfer_eq_iff g ht.symm))
                          · exact Or.inr ⟨o, ho', ht⟩
                  pendNoDup := List.Pairwise.cons (fun o ho hEq => hnotPend ⟨o, ho, hEq.symm⟩) inv.pendNoDup
                  relayMarkOk := fun d sr hn hl => by
                    obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
                    exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
                  relayWaitCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    have hneW : g.relayWaitAgent sr d ≠ a := by
                      rw [hsw0]; exact (sliceWriter_ne_relayWait d0 sr0 sr d hne0).symm
                    dsimp only [u'] at hp
                    rw [Function.update_of_ne hneW] at hp
                    exact inv.relayWaitCtrl d sr hn hl hp
                  relayPutCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    by_cases hba : g.relayPutAgent sr d = a
                    · rw [hba] at hp
                      dsimp only [u'] at hp
                      rw [Function.update_self] at hp
                      have hpast := hpast0 [none]
                      rcases hp with h1 | h1 <;> (rw [h1] at hpast; simp [writerPastInit] at hpast)
                    · dsimp only [u'] at hp
                      rw [Function.update_of_ne hba] at hp
                      exact inv.relayPutCtrl d sr hn hl hp
                  markUnique := markUnique_append_nonAdd inv.markUnique (fun _ _ h1 h2 => by
                    simp [Occurrence.event?] at h1; subst h1; simp [Event.bump?] at h2)
                  markFresh := fun d sr hn hl hnb => by
                    apply markFresh_append_nonAdd _ (fun _ _ h1 h2 => by
                      simp [Occurrence.event?] at h1; subst h1; simp [Event.bump?] at h2)
                    apply inv.markFresh d sr hn hl
                    have hneW : g.relayWaitAgent sr d ≠ a := by
                      rw [hsw0]; exact (sliceWriter_ne_relayWait d0 sr0 sr d hne0).symm
                    dsimp only [u'] at hnb; rw [Function.update_of_ne hneW] at hnb; exact hnb
                  prodPC := fun b => by
                    by_cases hba : b = a
                    · subst hba
                      have hpp' := inv.prodPC b
                      cases hcls' : g.classifyAgent b with
                      | idle => exact False.elim (hidle hcls')
                      | k17 d0' p0' => exact False.elim (hneK17 d0' p0' (classifyAgent_eq_k17 hcls'))
                      | k18 src' i' =>
                        rw [hcls', hcu] at hpp'; simp at hpp'
                        dsimp only [u']; rw [Function.update_self, hpp'.2]; right; right; left; rfl
                      | intra src' dst' _ _ =>
                        rw [hcls', hcu] at hpp'; simp at hpp'
                        dsimp only [u']; rw [Function.update_self, hpp'.2]; right; right; left; rfl
                      | relayWait src' dst' _ _ =>
                        rw [hcls', hcu] at hpp'; simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at hpp'
                      | relayPut src' dst' _ _ =>
                        rw [hcls', hcu] at hpp'; simp at hpp'
                        dsimp only [u']; rw [Function.update_self]
                        rcases hpp' with ⟨heq, _⟩ | ⟨_, hkeq⟩
                        · simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at heq
                        · rw [hkeq]; simp
                    · have hpp' := inv.prodPC b
                      cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp'
                      all_goals (try simp only [u', Function.update_of_ne hba]; exact hpp')
                  k17Ctrl := fun d' p' => by
                    have hnea : g.k17Agent d' p' ≠ a := Ne.symm (hneK17 d' p')
                    cases inv.k17Ctrl d' p' with
                    | atGather q' hq' hpc' hloc' hw' hp' =>
                      exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | waitingGather q' hq' hpc' hloc' hw' hp' =>
                      exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | retired hpc' hC' =>
                      exact .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hC' }
          · -- Subcase 2a: `relayWait` fires `.wait (.word (g.readyCell rel sr0)) .eq g.value (.shmem .acquire)`
            subst hhu0
            cases f0 with
            | wait _ _ _ _ _ actual hread hholds =>
              let rel := relayRank g.n g.l g.posL d0 sr0
              have hpubRel : g.SlicePublished rel sr0 s.history := by
                have hr := inv.readyVal rel sr0
                have hvalEq : (s.mem.cell (g.readyCell rel.val sr0.val)).readAs .nat = some g.value := by
                  have hEq : actual = g.value := by simpa [Cmp.holds] using hholds
                  rw [← hEq]; exact hread
                rw [hr] at hvalEq
                by_cases hp : g.SlicePublished rel sr0 s.history
                · exact hp
                · rw [if_neg hp] at hvalEq
                  change some 0 = some g.value at hvalEq
                  have h0 := Option.some.inj hvalEq
                  have := g.valPos; omega
              have hreadU : u.toMachine.count? (g.t07Launch w).initialCount (.word (g.readyCell rel.val sr0.val)) = some actual := by
                change (u.mem.cell (g.readyCell rel.val sr0.val)).readAs .nat = some actual
                rw [← inv.cellsNonC _ (by simp [GlobalShape.readyCell])]; exact hread
              let u' : Config T07PC :=
                { mem := u.mem
                  history := u.history ++ [.issued a ⟨a, .wait (.word (g.readyCell rel.val sr0.val)) .eq g.value (.shmem .acquire), .noValue⟩]
                  pending := u.pending
                  pc := Function.update u.pc a (some (.ready (ku [some (.of .nat actual)]))) }
              have hfgU : FireGroup (g.t07Launch w) a u.toMachine
                  [⟨a, .wait (.word (g.readyCell rel.val sr0.val)) .eq g.value (.shmem .acquire), .noValue⟩]
                  u'.toMachine [some (.of .nat actual)] :=
                .cons hacc0 (fun k p m hpm => (inFlight_iff_of_inv inv p).not.mp (havail0 k p m hpm))
                  (hnoPendingFenceU _ (by intro _ _ h; cases h)) (.wait _ _ _ _ _ actual hreadU hholds) (.nil _)
              have hustep : step (g.t07Launch w) u (.agent a) u' := step.fire hcu hown hfgU
              obtain ⟨sched_u, hru⟩ := inv.uReach
              have hru' := catRun hru (.cons hustep (.nil _))
              refine ⟨u', emb ++ [s.history.length], ?_⟩
              refine
                { uReach := ⟨_, hru'⟩
                  embLen := by simp [u', inv.embLen]
                  embMono := list_pairwise_append_singleton inv.embMono inv.embBound
                  embBound := fun idx hi => by
                    rcases List.mem_append.mp hi with h | h
                    · exact Nat.lt_trans (inv.embBound idx h) (by simp)
                    · simp only [List.mem_singleton] at h; subst h; simp
                  cellsNonC := inv.cellsNonC
                  nonK17PC := fun b hne => by
                    by_cases hba : b = a
                    · subst hba; simp [u', Function.update_self, liftCursor]
                    · simp [u', Function.update_of_ne hba]; exact inv.nonK17PC b hne
                  uK17Start := fun d p => by
                    change Function.update u.pc a _ (g.k17Agent d p) = _
                    rw [Function.update_of_ne (Ne.symm (hneK17 d p))]; exact inv.uK17Start d p
                  histEmb := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have hk' : k < emb.length := inv.embLen ▸ hlt
                      have hembK : (emb ++ [s.history.length])[k]'(by simp [inv.embLen]; omega) = emb[k]'hk' :=
                        List.getElem_append_left hk'
                      have huK : u'.history[k]'(by simp [u']; omega) = u.history[k]'hlt :=
                        List.getElem_append_left hlt
                      have hltS := inv.embBound _ (List.getElem_mem hk')
                      rw [huK]; simp only [hembK]
                      have hm := inv.histEmb k hlt
                      cases hu0 : u.history[k]'hlt with
                      | segment _ _ _ | issued _ _ =>
                        rw [hu0] at hm; simp only [histMatches, List.getElem?_append_left hltS]; exact hm
                      | delivered _ _ _ =>
                        rw [hu0] at hm; obtain ⟨hst, heq⟩ := hm
                        exact ⟨by simp; omega, by rw [List.getElem_append_left hst, List.getElem?_append_left hltS]; exact heq⟩
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      have hembK : (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen]) = s.history.length := by
                        rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                      simp only [u', hembK, histMatches]
                      rw [List.getElem_append_right le_rfl, List.getElem?_append_right le_rfl]
                      simp
                      try rfl
                  histClass := fun idx hidx => by
                    simp only [List.length_append, List.length_singleton] at hidx
                    by_cases hlt : idx < s.history.length
                    · rcases inv.histClass idx hlt with ⟨k, hk, heq⟩ | hk17
                      · refine Or.inl ⟨k, by simp [u']; omega, ?_⟩
                        rw [List.getElem_append_left (inv.embLen ▸ hk)]; exact heq
                      · exact Or.inr (k17Occ_append hlt hk17)
                    · have hEq : idx = s.history.length := by omega
                      subst hEq
                      refine Or.inl ⟨u.history.length, by simp [u'], ?_⟩
                      rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                  pendRel := inv.pendRel.imp (fun os ou h =>
                    ⟨h.1, h.2.1, h.2.2.1, by obtain ⟨hst, heq⟩ := h.2.2.2; exact ⟨by simp; omega, by rw [List.getElem_append_left hst]; exact heq⟩⟩)
                  noFence := fun x hx a' m' => by
                    rcases List.mem_append.mp hx with h | h
                    · exact inv.noFence x h a' m'
                    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
                  noProdC := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have huK : u'.history[k]'(by simp [u']; omega) = u.history[k]'hlt :=
                        List.getElem_append_left hlt
                      rw [huK]; exact inv.noProdC k hlt
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      simp only [u']
                      rw [List.getElem_append_right le_rfl]
                      simp only [Nat.sub_self, List.getElem_cons_zero]
                      refine ⟨(fun _ _ _ h => by cases h),
                        (fun p kd m hacc => by
                          simp [Occurrence.access, Event.accesses] at hacc
                          rw [hacc.2.1]; simp [GlobalShape.readyCell]),
                        (fun _ _ _ h1 h2 => by simp [Occurrence.event?] at h1; subst h1; simp [Event.releaseOf?] at h2),
                        (fun _ _ h1 h2 => by simp [Occurrence.event?] at h1; subst h1; simp [Event.bump?] at h2),
                        (fun _ _ h1 => by
                          cases h1; intro q kd m hacc hkw
                          simp [Event.accesses] at hacc; rw [hacc.1] at hkw; cases hkw)⟩
                  localA := inv.localA
                  localB := inv.localB
                  readyVal := fun d sr => by simp only [inv.readyVal d sr, hpubIff]
                  sliceData := fun d sr hp => inv.sliceData d sr ((hpubIff d sr).mp hp)
                  pendSpec := fun o ho => by
                    obtain ⟨d, sr, hne', h1, h2, h3, h4⟩ := inv.pendSpec o ho
                    exact ⟨d, sr, hne', h1, h2, h3, by rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4⟩
                  delivSpec := fun j a' tr' st' hj => by
                    by_cases hlt : j < s.history.length
                    · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
                      cases hsub : j - s.history.length <;> simp [hsub] at hj
                  delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
                    have hl₁ : i₁ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₁
                      cases hsub : i₁ - s.history.length <;> simp [hsub] at h₁
                    have hl₂ : i₂ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₂
                      cases hsub : i₂ - s.history.length <;> simp [hsub] at h₂
                    rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
                    exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
                  writerIff := fun d sr hne' => by
                    rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
                    have hneW : g.sliceWriter d sr ≠ a := by
                      rw [ha0]; exact sliceWriter_ne_relayWait d sr sr0 d0 hne'
                    change writerPastInit (Function.update u.pc a _ (g.sliceWriter d sr)) ↔ _
                    rw [Function.update_of_ne hneW]; exact inv.writerIff d sr hne'
                  pendNoDup := inv.pendNoDup
                  relayMarkOk := fun d sr hn hl => by
                    obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
                    exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
                  relayWaitCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    by_cases hba : g.relayWaitAgent sr d = a
                    · rw [ha0] at hba
                      obtain ⟨rfl, rfl⟩ := relayWaitAgent_inj hba
                      exact hpubRel
                    · dsimp only [u'] at hp
                      rw [Function.update_of_ne hba] at hp
                      exact inv.relayWaitCtrl d sr hn hl hp
                  relayPutCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    have hneP : g.relayPutAgent sr d ≠ a := by rw [ha0]; exact (relayWait_ne_relayPut sr0 d0 sr d).symm
                    dsimp only [u'] at hp
                    rw [Function.update_of_ne hneP] at hp
                    exact inv.relayPutCtrl d sr hn hl hp
                  markUnique := markUnique_append_nonAdd inv.markUnique (fun _ _ h1 h2 => by
                    simp [Occurrence.event?] at h1; subst h1; simp [Event.bump?] at h2)
                  markFresh := fun d sr hn hl hnb => by
                    apply markFresh_append_nonAdd _ (fun _ _ h1 h2 => by
                      simp [Occurrence.event?] at h1; subst h1; simp [Event.bump?] at h2)
                    apply inv.markFresh d sr hn hl
                    by_cases hba : g.relayWaitAgent sr d = a
                    · rw [ha0] at hba
                      obtain ⟨rfl, rfl⟩ := relayWaitAgent_inj hba
                      rw [← ha0, hcu]; right; left; exact ⟨ku, by simp [ha0]⟩
                    · dsimp only [u'] at hnb; rw [Function.update_of_ne hba] at hnb; exact hnb
                  prodPC := fun b => by
                    by_cases hba : b = a
                    · subst hba
                      have hcw : g.classifyAgent b = .relayWait sr0 d0 hn0 hl0 := by rw [ha0, g.classify_relayWait sr0 d0 hn0 hl0]
                      rw [hcw]; dsimp only [u']
                      rw [Function.update_self, hku0]; right; right; left; rfl
                    · have hpp' := inv.prodPC b
                      cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp'
                      all_goals (try simp only [u', Function.update_of_ne hba]; exact hpp')
                  k17Ctrl := fun d' p' => by
                    have hnea : g.k17Agent d' p' ≠ a := Ne.symm (hneK17 d' p')
                    cases inv.k17Ctrl d' p' with
                    | atGather q' hq' hpc' hloc' hw' hp' =>
                      exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | waitingGather q' hq' hpc' hloc' hw' hp' =>
                      exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | retired hpc' hC' =>
                      exact .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hC' }
          · -- Subcase 2b: `relayWait` fires `.bump (g.relayBook sr0 d0).release` (adds 1 to `relayMarkWord d0 sr0`)
            subst hhu0
            cases f0 with
            | bump _ _ old hread =>
              have hpubRel : g.SlicePublished (relayRank g.n g.l g.posL d0 sr0) sr0 s.history := by
                have hkuEq : ku = fun _ => .relayWaitDone := funext hku0
                have hcu' : u.pc (g.relayWaitAgent sr0 d0) =
                    some (.waiting ⟨g.relayWaitAgent sr0 d0, (g.relayBook sr0 d0).release, .noValue⟩ [] (fun _ => .relayWaitDone)) := by
                  rw [← ha0, hcu, ha0, hkuEq]
                exact inv.relayWaitCtrl d0 sr0 hn0 hl0 (Or.inr (Or.inl hcu'))
              let bRel : Bump := ⟨.word (g.relayMarkWord d0 sr0), .add, 1, .atomic .gpu .release⟩
              have hbRelEq : (g.relayBook sr0 d0).release = Event.bump bRel := rfl
              have hbmS : bumpMem w s.mem bRel old = w.put s.mem (g.relayMarkWord d0 sr0) (MemCell.of .nat (old + 1)) := by
                simp [bumpMem, bRel, SignalOp.apply]
              have hbmU : bumpMem w u.mem bRel old = w.put u.mem (g.relayMarkWord d0 sr0) (MemCell.of .nat (old + 1)) := by
                simp [bumpMem, bRel, SignalOp.apply]
              have hreadU : bRel.op = .add → u.toMachine.count? (g.t07Launch w).initialCount bRel.counter = some old := by
                intro hop
                have hs := hread hop
                change (u.mem.cell (g.relayMarkWord d0 sr0)).readAs .nat = some old
                rw [← inv.cellsNonC _ (by simp [GlobalShape.relayMarkWord])]; exact hs
              let u' : Config T07PC :=
                { mem := bumpMem w u.mem bRel old
                  history := u.history ++ [.issued a ⟨a, (g.relayBook sr0 d0).release, .noValue⟩]
                  pending := u.pending
                  pc := Function.update u.pc a (some (.ready (ku [some (.of .nat old)]))) }
              have hfgU : FireGroup (g.t07Launch w) a u.toMachine [⟨a, (g.relayBook sr0 d0).release, .noValue⟩] u'.toMachine [some (.of .nat old)] :=
                .cons hacc0 (fun k p m hpm => (inFlight_iff_of_inv inv p).not.mp (havail0 k p m hpm))
                  (hnoPendingFenceU _ (by intro _ _ h; simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at h))
                  (.bump _ bRel old hreadU) (.nil _)
              have hustep : step (g.t07Launch w) u (.agent a) u' := step.fire hcu hown hfgU
              obtain ⟨sched_u, hru⟩ := inv.uReach
              have hru' := catRun hru (.cons hustep (.nil _))
              have hneMark : ∀ p : Addr, p.region ≠ "t07_relay_stream" →
                  p ≠ g.relayMarkWord d0 sr0 := fun p hp heq =>
                hp (by rw [heq]; rfl)
              refine ⟨u', emb ++ [s.history.length], ?_⟩
              refine
                { uReach := ⟨_, hru'⟩
                  embLen := by simp [u', inv.embLen]
                  embMono := list_pairwise_append_singleton inv.embMono inv.embBound
                  embBound := fun idx hi => by
                    rcases List.mem_append.mp hi with h | h
                    · exact Nat.lt_trans (inv.embBound idx h) (by simp)
                    · simp only [List.mem_singleton] at h; subst h; simp
                  cellsNonC := fun p hp => by
                    change (bumpMem w s.mem bRel old).cell p = (bumpMem w u.mem bRel old).cell p
                    rw [hbmS, hbmU]
                    by_cases hpeq : p = g.relayMarkWord d0 sr0
                    · subst hpeq; rw [w.read_same, w.read_same]
                    · rw [w.read_other _ _ _ _ hpeq, w.read_other _ _ _ _ hpeq]; exact inv.cellsNonC p hp
                  nonK17PC := fun b hne => by
                    by_cases hba : b = a
                    · subst hba; simp [u', Function.update_self, liftCursor]
                    · simp [u', Function.update_of_ne hba]; exact inv.nonK17PC b hne
                  uK17Start := fun d p => by
                    change Function.update u.pc a _ (g.k17Agent d p) = _
                    rw [Function.update_of_ne (Ne.symm (hneK17 d p))]; exact inv.uK17Start d p
                  histEmb := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have hk' : k < emb.length := inv.embLen ▸ hlt
                      have hembK : (emb ++ [s.history.length])[k]'(by simp [inv.embLen]; omega) = emb[k]'hk' :=
                        List.getElem_append_left hk'
                      have huK : u'.history[k]'(by simp [u']; omega) = u.history[k]'hlt :=
                        List.getElem_append_left hlt
                      have hltS := inv.embBound _ (List.getElem_mem hk')
                      rw [huK]; simp only [hembK]
                      have hm := inv.histEmb k hlt
                      cases hu0 : u.history[k]'hlt with
                      | segment _ _ _ | issued _ _ =>
                        rw [hu0] at hm; simp only [histMatches, List.getElem?_append_left hltS]; exact hm
                      | delivered _ _ _ =>
                        rw [hu0] at hm; obtain ⟨hst, heq⟩ := hm
                        exact ⟨by simp; omega, by rw [List.getElem_append_left hst, List.getElem?_append_left hltS]; exact heq⟩
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      have hembK : (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen]) = s.history.length := by
                        rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                      simp only [u', hembK, histMatches]
                      rw [List.getElem_append_right le_rfl, List.getElem?_append_right le_rfl]
                      simp
                      try rfl
                  histClass := fun idx hidx => by
                    simp only [List.length_append, List.length_singleton] at hidx
                    by_cases hlt : idx < s.history.length
                    · rcases inv.histClass idx hlt with ⟨k, hk, heq⟩ | hk17
                      · refine Or.inl ⟨k, by simp [u']; omega, ?_⟩
                        rw [List.getElem_append_left (inv.embLen ▸ hk)]; exact heq
                      · exact Or.inr (k17Occ_append hlt hk17)
                    · have hEq : idx = s.history.length := by omega
                      subst hEq
                      refine Or.inl ⟨u.history.length, by simp [u'], ?_⟩
                      rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                  pendRel := inv.pendRel.imp (fun os ou h =>
                    ⟨h.1, h.2.1, h.2.2.1, by obtain ⟨hst, heq⟩ := h.2.2.2; exact ⟨by simp; omega, by rw [List.getElem_append_left hst]; exact heq⟩⟩)
                  noFence := fun x hx a' m' => by
                    rcases List.mem_append.mp hx with h | h
                    · exact inv.noFence x h a' m'
                    · simp only [List.mem_singleton] at h; subst h
                      simp [Occurrence.event?, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release]
                  noProdC := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have huK : u'.history[k]'(by simp [u']; omega) = u.history[k]'hlt :=
                        List.getElem_append_left hlt
                      rw [huK]; exact inv.noProdC k hlt
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      simp only [u']
                      rw [List.getElem_append_right le_rfl]
                      simp only [Nat.sub_self, List.getElem_cons_zero]
                      refine ⟨(fun _ _ _ h => by cases h),
                        (fun p kd m hacc => by
                          simp [Occurrence.access, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release,
                            Event.accesses, Bump.accesses] at hacc
                          rw [hacc.2.1]; simp [GlobalShape.relayMarkWord]),
                        (fun e c m h1 h2 q hq => by
                          simp [Occurrence.event?] at h1; subst h1
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.releaseOf?] at h2
                          rw [← h2.1] at hq; cases hq; simp [GlobalShape.relayMarkWord]),
                        (fun e b h1 h2 _ => by
                          simp [Occurrence.event?] at h1; subst h1
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at h2
                          subst h2; exact ⟨g.relayMarkWord d0 sr0, rfl, rfl⟩),
                        (fun _ _ h1 => by
                          cases h1; intro q kd m hacc _
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at hacc
                          rw [hacc.2.1]
                          exact ⟨by simp [GlobalShape.relayMarkWord], by simp [GlobalShape.relayMarkWord],
                            by simp [GlobalShape.relayMarkWord],
                            ⟨⟨.word (g.relayMarkWord d0 sr0), .add, 1, .atomic .gpu .release⟩,
                             by simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?], rfl, rfl⟩⟩)⟩
                  localA := fun r row hrow k hk => by
                    change (bumpMem w s.mem bRel old).cell _ = _
                    rw [hbmS, w.read_other _ _ _ _ (hneMark _ (by simp [GlobalShape.aCell]))]
                    exact inv.localA r row hrow k hk
                  localB := fun r col hcol k hk => by
                    change (bumpMem w s.mem bRel old).cell _ = _
                    rw [hbmS, w.read_other _ _ _ _ (hneMark _ (by simp [GlobalShape.bCell]))]
                    exact inv.localB r col hcol k hk
                  readyVal := fun d sr => by
                    change (bumpMem w s.mem bRel old).cell _ = _
                    rw [hbmS, w.read_other _ _ _ _ (hneMark _ (by simp [GlobalShape.readyCell]))]
                    simp only [inv.readyVal d sr, hpubIff]
                  sliceData := fun d sr hp row hrow k hk => by
                    change (bumpMem w s.mem bRel old).cell _ = _
                    rw [hbmS, w.read_other _ _ _ _ (hneMark _ (by simp [GlobalShape.aCell]))]
                    exact inv.sliceData d sr ((hpubIff d sr).mp hp) row hrow k hk
                  pendSpec := fun o ho => by
                    obtain ⟨d, sr, hne', h1, h2, h3, h4⟩ := inv.pendSpec o ho
                    exact ⟨d, sr, hne', h1, h2, h3, by rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4⟩
                  delivSpec := fun j a' tr' st' hj => by
                    by_cases hlt : j < s.history.length
                    · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
                      cases hsub : j - s.history.length <;> simp [hsub] at hj
                  delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
                    have hl₁ : i₁ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₁
                      cases hsub : i₁ - s.history.length <;> simp [hsub] at h₁
                    have hl₂ : i₂ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₂
                      cases hsub : i₂ - s.history.length <;> simp [hsub] at h₂
                    rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
                    exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
                  writerIff := fun d sr hne' => by
                    rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
                    have hneW : g.sliceWriter d sr ≠ a := by
                      rw [ha0]; exact sliceWriter_ne_relayWait d sr sr0 d0 hne'
                    change writerPastInit (Function.update u.pc a _ (g.sliceWriter d sr)) ↔ _
                    rw [Function.update_of_ne hneW]; exact inv.writerIff d sr hne'
                  pendNoDup := inv.pendNoDup
                  relayMarkOk := fun d sr hn hl => by
                    change ∃ v : Nat, (bumpMem w s.mem bRel old).cell (g.relayMarkWord d sr) = MemCell.of .nat v ∧ _
                    rw [hbmS]
                    by_cases hpeq : g.relayMarkWord d sr = g.relayMarkWord d0 sr0
                    · obtain ⟨rfl, rfl⟩ := g.relayMarkWord_inj hpeq
                      rw [w.read_same]
                      exact ⟨old + 1, rfl, fun _ => slicePublished_append hpubRel⟩
                    · rw [w.read_other _ _ _ _ hpeq]
                      obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
                      exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
                  relayWaitCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    by_cases hba : g.relayWaitAgent sr d = a
                    · rw [ha0] at hba
                      obtain ⟨rfl, rfl⟩ := relayWaitAgent_inj hba
                      exact hpubRel
                    · dsimp only [u'] at hp
                      rw [Function.update_of_ne hba] at hp
                      exact inv.relayWaitCtrl d sr hn hl hp
                  relayPutCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    have hneP : g.relayPutAgent sr d ≠ a := by rw [ha0]; exact (relayWait_ne_relayPut sr0 d0 sr d).symm
                    dsimp only [u'] at hp
                    rw [Function.update_of_ne hneP] at hp
                    exact inv.relayPutCtrl d sr hn hl hp
                  markUnique := fun i j ei ej bi bj hi hbi hopi hj hbj hopj hceq => by
                    have hfresh0 := inv.markFresh d0 sr0 hn0 hl0 (by rw [← ha0, hcu]; right; right; right; exact ⟨ku, by simp [ha0]⟩)
                    by_cases hli : i < u.history.length <;> by_cases hlj : j < u.history.length
                    · rw [List.getElem?_append_left hli] at hi
                      rw [List.getElem?_append_left hlj] at hj
                      exact inv.markUnique i j ei ej bi bj hi hbi hopi hj hbj hopj hceq
                    · rw [List.getElem?_append_left hli] at hi
                      rw [List.getElem?_append_right (Nat.le_of_not_lt hlj)] at hj
                      cases hs : j - u.history.length with
                      | succ _ => rw [hs] at hj; simp at hj
                      | zero =>
                        rw [hs] at hj; simp only [List.getElem?_cons_zero, Option.bind_some, Occurrence.event?, Option.some.injEq] at hj
                        cases hj
                        simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hbj
                        subst hbj
                        exact False.elim (hfresh0 i ei bi hi hbi hopi hceq)
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hli)] at hi
                      rw [List.getElem?_append_left hlj] at hj
                      cases hs : i - u.history.length with
                      | succ _ => rw [hs] at hi; simp at hi
                      | zero =>
                        rw [hs] at hi; simp only [List.getElem?_cons_zero, Option.bind_some, Occurrence.event?, Option.some.injEq] at hi
                        cases hi
                        simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hbi
                        subst hbi
                        exact False.elim (hfresh0 j ej bj hj hbj hopj hceq.symm)
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hli)] at hi
                      rw [List.getElem?_append_right (Nat.le_of_not_lt hlj)] at hj
                      have h1 : i - u.history.length = 0 := by cases hs : i - u.history.length <;> simp [hs] at hi; rfl
                      have h2 : j - u.history.length = 0 := by cases hs : j - u.history.length <;> simp [hs] at hj; rfl
                      omega
                  markFresh := fun d sr hn hl hnb i ei bi hi hbi hopi => by
                    by_cases hba : g.relayWaitAgent sr d = a
                    · rw [hba] at hnb; dsimp only [u'] at hnb; rw [Function.update_self, hku0] at hnb
                      simp [relayWaitNotBumped] at hnb
                    · dsimp only [u'] at hnb; rw [Function.update_of_ne hba] at hnb
                      by_cases hli : i < u.history.length
                      · rw [List.getElem?_append_left hli] at hi
                        exact inv.markFresh d sr hn hl hnb i ei bi hi hbi hopi
                      · rw [List.getElem?_append_right (Nat.le_of_not_lt hli)] at hi
                        cases hs : i - u.history.length with
                        | succ _ => rw [hs] at hi; simp at hi
                        | zero =>
                          rw [hs] at hi; simp only [List.getElem?_cons_zero, Option.bind_some, Occurrence.event?, Option.some.injEq] at hi
                          cases hi
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hbi
                          subst hbi
                          intro heq
                          have hmw : g.relayMarkWord d0 sr0 = g.relayMarkWord d sr := Counter.word.inj heq
                          obtain ⟨rfl, rfl⟩ := g.relayMarkWord_inj hmw
                          exact hba ha0.symm
                  prodPC := fun b => by
                    by_cases hba : b = a
                    · subst hba
                      have hcw : g.classifyAgent b = .relayWait sr0 d0 hn0 hl0 := by rw [ha0, g.classify_relayWait sr0 d0 hn0 hl0]
                      rw [hcw]; dsimp only [u']
                      rw [Function.update_self, hku0]; simp
                    · have hpp' := inv.prodPC b
                      cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp'
                      all_goals (try simp only [u', Function.update_of_ne hba]; exact hpp')
                  k17Ctrl := fun d' p' => by
                    have hnea : g.k17Agent d' p' ≠ a := Ne.symm (hneK17 d' p')
                    have hlocUpd : DistState.SameLocal (g.k17Agent d' p') s.mem (bumpMem w s.mem bRel old) := by
                      rw [hbmS]; exact w.local_frame _ _ _ _
                    cases inv.k17Ctrl d' p' with
                    | atGather q' hq' hpc' hloc' hw' hp' =>
                      exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') (sameLocal_trans' hloc' hlocUpd)
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | waitingGather q' hq' hpc' hloc' hw' hp' =>
                      exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') (sameLocal_trans' hloc' hlocUpd)
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | retired hpc' hC' =>
                      refine .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') ?_
                      intro turn hturn t i j hr hc
                      change (bumpMem w s.mem bRel old).cell _ = _
                      rw [hbmS, w.read_other _ _ _ _ (hneMark _ (by simp [GlobalShape.cCell]))]
                      exact hC' turn hturn i j hr hc }
          · -- Subcase 3: `relayPut` fires `.wait (g.relayBook sr0 d0).acquire` (on `relayMarkWord d0 sr0 >= 1`)
            subst hhu0
            cases f0 with
            | wait _ _ _ _ _ actual hread hholds =>
              have hpubRel : g.SlicePublished (relayRank g.n g.l g.posL d0 sr0) sr0 s.history := by
                have hGe : 1 ≤ actual := by simpa [Cmp.holds, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] using hholds
                obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d0 sr0 hn0 hl0
                change (s.mem.cell (g.relayMarkWord d0 sr0)).readAs .nat = some actual at hread
                rw [hv] at hread
                change some v = some actual at hread
                have hvEq : v = actual := Option.some.inj hread
                exact himp (hvEq ▸ hGe)
              have hreadU : u.toMachine.count? (g.t07Launch w).initialCount (.word (g.relayMarkWord d0 sr0)) = some actual := by
                change (u.mem.cell (g.relayMarkWord d0 sr0)).readAs .nat = some actual
                rw [← inv.cellsNonC _ (by simp [GlobalShape.relayMarkWord])]; exact hread
              let u' : Config T07PC :=
                { mem := u.mem
                  history := u.history ++ [.issued a ⟨a, (g.relayBook sr0 d0).acquire, .noValue⟩]
                  pending := u.pending
                  pc := Function.update u.pc a (some (.ready (ku [some (.of .nat actual)]))) }
              have hfgU : FireGroup (g.t07Launch w) a u.toMachine [⟨a, (g.relayBook sr0 d0).acquire, .noValue⟩]
                  u'.toMachine [some (.of .nat actual)] :=
                .cons hacc0 (fun k p m hpm => (inFlight_iff_of_inv inv p).not.mp (havail0 k p m hpm))
                  (hnoPendingFenceU _ (by intro _ _ h; simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at h))
                  (.wait _ _ _ _ _ actual hreadU hholds) (.nil _)
              have hustep : step (g.t07Launch w) u (.agent a) u' := step.fire hcu hown hfgU
              obtain ⟨sched_u, hru⟩ := inv.uReach
              have hru' := catRun hru (.cons hustep (.nil _))
              refine ⟨u', emb ++ [s.history.length], ?_⟩
              refine
                { uReach := ⟨_, hru'⟩
                  embLen := by simp [u', inv.embLen]
                  embMono := list_pairwise_append_singleton inv.embMono inv.embBound
                  embBound := fun idx hi => by
                    rcases List.mem_append.mp hi with h | h
                    · exact Nat.lt_trans (inv.embBound idx h) (by simp)
                    · simp only [List.mem_singleton] at h; subst h; simp
                  cellsNonC := inv.cellsNonC
                  nonK17PC := fun b hne => by
                    by_cases hba : b = a
                    · subst hba; simp [u', Function.update_self, liftCursor]
                    · simp [u', Function.update_of_ne hba]; exact inv.nonK17PC b hne
                  uK17Start := fun d p => by
                    change Function.update u.pc a _ (g.k17Agent d p) = _
                    rw [Function.update_of_ne (Ne.symm (hneK17 d p))]; exact inv.uK17Start d p
                  histEmb := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have hk' : k < emb.length := inv.embLen ▸ hlt
                      have hembK : (emb ++ [s.history.length])[k]'(by simp [inv.embLen]; omega) = emb[k]'hk' :=
                        List.getElem_append_left hk'
                      have huK : u'.history[k]'(by simp [u']; omega) = u.history[k]'hlt :=
                        List.getElem_append_left hlt
                      have hltS := inv.embBound _ (List.getElem_mem hk')
                      rw [huK]; simp only [hembK]
                      have hm := inv.histEmb k hlt
                      cases hu0 : u.history[k]'hlt with
                      | segment _ _ _ | issued _ _ =>
                        rw [hu0] at hm; simp only [histMatches, List.getElem?_append_left hltS]; exact hm
                      | delivered _ _ _ =>
                        rw [hu0] at hm; obtain ⟨hst, heq⟩ := hm
                        exact ⟨by simp; omega, by rw [List.getElem_append_left hst, List.getElem?_append_left hltS]; exact heq⟩
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      have hembK : (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen]) = s.history.length := by
                        rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                      simp only [u', hembK, histMatches]
                      rw [List.getElem_append_right le_rfl, List.getElem?_append_right le_rfl]
                      simp
                      try rfl
                  histClass := fun idx hidx => by
                    simp only [List.length_append, List.length_singleton] at hidx
                    by_cases hlt : idx < s.history.length
                    · rcases inv.histClass idx hlt with ⟨k, hk, heq⟩ | hk17
                      · refine Or.inl ⟨k, by simp [u']; omega, ?_⟩
                        rw [List.getElem_append_left (inv.embLen ▸ hk)]; exact heq
                      · exact Or.inr (k17Occ_append hlt hk17)
                    · have hEq : idx = s.history.length := by omega
                      subst hEq
                      refine Or.inl ⟨u.history.length, by simp [u'], ?_⟩
                      rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
                  pendRel := inv.pendRel.imp (fun os ou h =>
                    ⟨h.1, h.2.1, h.2.2.1, by obtain ⟨hst, heq⟩ := h.2.2.2; exact ⟨by simp; omega, by rw [List.getElem_append_left hst]; exact heq⟩⟩)
                  noFence := fun x hx a' m' => by
                    rcases List.mem_append.mp hx with h | h
                    · exact inv.noFence x h a' m'
                    · simp only [List.mem_singleton] at h; subst h
                      simp [Occurrence.event?, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire]
                  noProdC := fun k hk => by
                    simp only [u', List.length_append, List.length_singleton] at hk
                    by_cases hlt : k < u.history.length
                    · have huK : u'.history[k]'(by simp [u']; omega) = u.history[k]'hlt :=
                        List.getElem_append_left hlt
                      rw [huK]; exact inv.noProdC k hlt
                    · have hkEq : k = u.history.length := by omega
                      subst hkEq
                      simp only [u']
                      rw [List.getElem_append_right le_rfl]
                      simp only [Nat.sub_self, List.getElem_cons_zero]
                      refine ⟨(fun _ _ _ h => by cases h),
                        (fun p kd m hacc => by
                          simp [Occurrence.access, GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire,
                            Event.accesses] at hacc
                          rw [hacc.2.1]; simp [GlobalShape.relayMarkWord]),
                        (fun _ _ _ h1 h2 => by
                          simp [Occurrence.event?] at h1; subst h1
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire, Event.releaseOf?] at h2),
                        (fun _ _ h1 h2 => by
                          simp [Occurrence.event?] at h1; subst h1
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at h2),
                        (fun _ _ h1 => by
                          cases h1; intro q kd m hacc hkw
                          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
                          rw [hacc.1] at hkw; cases hkw)⟩
                  localA := inv.localA
                  localB := inv.localB
                  readyVal := fun d sr => by simp only [inv.readyVal d sr, hpubIff]
                  sliceData := fun d sr hp => inv.sliceData d sr ((hpubIff d sr).mp hp)
                  pendSpec := fun o ho => by
                    obtain ⟨d, sr, hne', h1, h2, h3, h4⟩ := inv.pendSpec o ho
                    exact ⟨d, sr, hne', h1, h2, h3, by rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]; exact h4⟩
                  delivSpec := fun j a' tr' st' hj => by
                    by_cases hlt : j < s.history.length
                    · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
                      cases hsub : j - s.history.length <;> simp [hsub] at hj
                  delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
                    have hl₁ : i₁ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₁
                      cases hsub : i₁ - s.history.length <;> simp [hsub] at h₁
                    have hl₂ : i₂ < s.history.length := by
                      by_contra hge; rw [List.getElem?_append_right (Nat.le_of_not_lt hge)] at h₂
                      cases hsub : i₂ - s.history.length <;> simp [hsub] at h₂
                    rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
                    exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
                  writerIff := fun d sr hne' => by
                    rw [sliceDelivered_append_nonDeliv (by intro _ _ _ h; cases h)]
                    rw [← inv.writerIff d sr hne']
                    by_cases hba : g.sliceWriter d sr = a
                    · rw [hba]
                      dsimp only [u']
                      rw [Function.update_self, hku0, hcu]; simp [writerPastInit]
                    · dsimp only [u']
                      rw [Function.update_of_ne hba]
                  pendNoDup := inv.pendNoDup
                  relayMarkOk := fun d sr hn hl => by
                    obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
                    exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
                  relayWaitCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    have hneW : g.relayWaitAgent sr d ≠ a := by rw [ha0]; exact relayWait_ne_relayPut sr d sr0 d0
                    dsimp only [u'] at hp
                    rw [Function.update_of_ne hneW] at hp
                    exact inv.relayWaitCtrl d sr hn hl hp
                  relayPutCtrl := fun d sr hn hl hp => by
                    apply slicePublished_append
                    by_cases hba : g.relayPutAgent sr d = a
                    · rw [ha0] at hba
                      obtain ⟨rfl, rfl⟩ := relayPutAgent_inj hba
                      exact hpubRel
                    · dsimp only [u'] at hp
                      rw [Function.update_of_ne hba] at hp
                      exact inv.relayPutCtrl d sr hn hl hp
                  markUnique := markUnique_append_nonAdd inv.markUnique (fun _ _ h1 h2 => by
                    simp [Occurrence.event?] at h1; subst h1
                    simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at h2)
                  markFresh := fun d sr hn hl hnb => by
                    apply markFresh_append_nonAdd _ (fun _ _ h1 h2 => by
                      simp [Occurrence.event?] at h1; subst h1
                      simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at h2)
                    apply inv.markFresh d sr hn hl
                    have hneW : g.relayWaitAgent sr d ≠ a := by rw [ha0]; exact relayWait_ne_relayPut sr d sr0 d0
                    dsimp only [u'] at hnb; rw [Function.update_of_ne hneW] at hnb; exact hnb
                  prodPC := fun b => by
                    by_cases hba : b = a
                    · subst hba
                      have hcp : g.classifyAgent b = .relayPut sr0 d0 hn0 hl0 := by rw [ha0, g.classify_relayPut sr0 d0 hn0 hl0]
                      rw [hcp]; dsimp only [u']
                      rw [Function.update_self, hku0]; right; right; left; rfl
                    · have hpp' := inv.prodPC b
                      cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp'
                      all_goals (try simp only [u', Function.update_of_ne hba]; exact hpp')
                  k17Ctrl := fun d' p' => by
                    have hnea : g.k17Agent d' p' ≠ a := Ne.symm (hneK17 d' p')
                    cases inv.k17Ctrl d' p' with
                    | atGather q' hq' hpc' hloc' hw' hp' =>
                      exact .atGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | waitingGather q' hq' hpc' hloc' hw' hp' =>
                      exact .waitingGather q' hq' (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hloc'
                        (fun r hr => by
                          obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                          exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
                        (fun r hr => slicePublished_append (hp' r hr))
                    | retired hpc' hC' =>
                      exact .retired (by dsimp only; rw [Function.update_of_ne hnea]; exact hpc') hC' }

private theorem step_seqInv_deliver (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) {s : Config SeqPC} {u : Config T07PC} {emb : List Nat}
    (inv : SeqInv g w aIn bIn init s u emb)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (hpend : s.pending = pre ++ o :: post)
    (hbound : o.transfer.completion = some b)
    (hcnt : b.op = .add → s.toMachine.count? (seqLaunch g w).initialCount b.counter = some old)
    (hord : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o)
    (hdisj : ∀ p, b.counter = .word p → p ∉ o.transfer.dst)
    (hacc : (Event.complete o.transfer).AccessibleBy (seqLaunch g w).symm o.owner)
    (hfree : ∀ k p m, (k, p, m) ∈ (Event.complete o.transfer).accesses →
      ∀ other ∈ pre ++ post, p ∉ other.transfer.dst) :
    ∃ u' emb', SeqInv g w aIn bIn init
      { mem := deliverMemory w s.toMachine o b old
        history := s.history ++ [.delivered o.owner o.transfer o.start]
        pending := pre ++ post
        pc := s.pc }
      u' emb' := by
    -- Split `u.pending` at the exact same position using `inv.pendRel`!
    have hsplit : ∀ {R : Outstanding → Outstanding → Prop} {xs ys : List Outstanding}
        {p1 p2 : List Outstanding} {x : Outstanding},
        List.Forall₂ R xs ys → xs = p1 ++ x :: p2 →
        ∃ q1 y q2, ys = q1 ++ y :: q2 ∧ List.Forall₂ R p1 q1 ∧ R x y ∧ List.Forall₂ R p2 q2 := by
      intro R xs ys p1
      induction p1 generalizing xs ys with
      | nil =>
        intro p2 x hrel heq; subst heq
        cases hrel with | cons hxy hrest => exact ⟨[], _, _, rfl, .nil, hxy, hrest⟩
      | cons hd tl ih =>
        intro p2 x hrel heq; subst heq
        cases hrel with
        | cons hhd hrest =>
          obtain ⟨q1, y, q2, hys, hp1, hxy, hp2⟩ := ih hrest rfl
          exact ⟨_ :: q1, y, q2, by rw [hys]; rfl, .cons hhd hp1, hxy, hp2⟩
    obtain ⟨preU, ou, postU, hpendU, hpreRel, ⟨hownEq, htrEq, hvalEq, hstU, hstEq⟩, hpostRel⟩ :=
      hsplit inv.pendRel hpend
    obtain ⟨d0, sr0, hne0, hown0, htr0, hval0, hnotDel0⟩ :=
      inv.pendSpec o (by rw [hpend]; simp)
    have hbEq : b = ⟨.word (g.readyCell d0.val sr0.val), .set, g.value, .shmem .release⟩ := by
      rw [htr0, g.sliceTransfer_completion] at hbound; exact (Option.some.inj hbound).symm
    have hdm := deliverMemory_sliceTransfer g w aIn s.toMachine o d0 sr0 b old htr0 hval0 hbound
    have hnoFenceU : ∀ x ∈ u.history, ∀ a' m', x.event? ≠ some (a', .fence m') := by
      intro x hx a' m'
      obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hx
      have hm := inv.histEmb k hk
      cases hx' : u.history[k]'hk with
      | segment _ _ _ => simp [Occurrence.event?]
      | issued _ _ => rw [hx'] at hm; exact inv.noFence _ (List.mem_of_getElem? hm) a' m'
      | delivered _ _ _ => simp [Occurrence.event?]
    let u' : Config T07PC :=
      { mem := deliverMemory w u.toMachine ou b old
        pending := preU ++ postU
        history := u.history ++ [.delivered ou.owner ou.transfer ou.start]
        pc := u.pc }
    have hrelRest : List.Forall₂
        (fun os ou' => os.owner = ou'.owner ∧ os.transfer = ou'.transfer ∧ os.values = ou'.values ∧
          ∃ hst : ou'.start < emb.length, os.start = emb[ou'.start]'hst)
        (pre ++ post) (preU ++ postU) := forall₂_append hpreRel hpostRel
    have hustep : step (g.t07Launch w) u (.delivery ou.start) u' := by
      refine step.deliver hpendU (htrEq ▸ hbound) (fun hop => by rw [hbEq] at hop; cases hop)
        (fun prior _ hfb => by
          obtain ⟨_, _, ⟨caller, idx, m', _, _, _, _, hfi⟩, _⟩ := hfb
          obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
          exact hnoFenceU x (List.mem_of_getElem? hx) _ _ hxe)
        (htrEq ▸ hdisj) (hownEq ▸ htrEq ▸ hacc) ?_
      intro k p m hpm otherU hothU
      have hmemR : ∀ {R : Outstanding → Outstanding → Prop} {xs ys : List Outstanding},
          List.Forall₂ R xs ys → ∀ y ∈ ys, ∃ x ∈ xs, R x y := by
        intro R xs ys hr
        induction hr with
        | nil => intro _ h; cases h
        | cons hxy _ ih =>
          intro y hy
          rcases List.mem_cons.mp hy with rfl | hy'
          · exact ⟨_, List.mem_cons_self .., hxy⟩
          · obtain ⟨x, hx, hrx⟩ := ih y hy'
            exact ⟨x, List.mem_cons_of_mem _ hx, hrx⟩
      obtain ⟨otherS, hothS, _, hotTr, _, _⟩ := hmemR hrelRest otherU hothU
      rw [← hotTr]
      exact hfree k p m (htrEq ▸ hpm) otherS hothS
    obtain ⟨sched_u, hru⟩ := inv.uReach
    have hru' := catRun hru (.cons hustep (.nil _))
    have hnoDupRest : (pre ++ post).Pairwise (fun o₁ o₂ => o₁.transfer ≠ o₂.transfer) := by
      have hp := inv.pendNoDup; rw [hpend, List.pairwise_append] at hp
      rw [List.pairwise_append]
      refine ⟨hp.1, (List.pairwise_cons.mp hp.2.1).2, fun x hx y hy => hp.2.2 x hx y (List.mem_cons_of_mem _ hy)⟩
    have hnotInRest : ∀ o' ∈ pre ++ post, o'.transfer ≠ g.sliceTransfer d0 sr0 := by
      have hp := inv.pendNoDup; rw [hpend, List.pairwise_append] at hp
      intro o' ho' heq
      rcases List.mem_append.mp ho' with h1 | h2
      · exact hp.2.2 o' h1 o (List.mem_cons_self ..) (heq.trans htr0.symm)
      · exact (List.pairwise_cons.mp hp.2.1).1 o' h2 (htr0.trans heq.symm)
    have hdelIff : ∀ d sr, g.SliceDelivered d sr (s.history ++ [.delivered o.owner o.transfer o.start]) ↔
        (d = d0 ∧ sr = sr0) ∨ g.SliceDelivered d sr s.history := by
      intro d sr
      constructor
      · rintro ⟨i, st, hi⟩
        by_cases hlt : i < s.history.length
        · rw [List.getElem?_append_left hlt] at hi; exact Or.inr ⟨i, st, hi⟩
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
          cases hsub : i - s.history.length with
          | succ _ => rw [hsub] at hi; simp at hi
          | zero =>
            rw [hsub] at hi; simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.delivered.injEq] at hi
            rw [htr0] at hi
            exact Or.inl (sliceTransfer_eq_iff g hi.2.1.symm)
      · rintro (⟨rfl, rfl⟩ | hd)
        · exact ⟨s.history.length, o.start, by simp [hown0, htr0]⟩
        · exact sliceDelivered_append hd
    refine ⟨u', emb ++ [s.history.length], ?_⟩
    refine
      { uReach := ⟨_, hru'⟩
        embLen := by simp [u', inv.embLen]
        embMono := list_pairwise_append_singleton inv.embMono inv.embBound
        embBound := fun idx hi => by
          rcases List.mem_append.mp hi with h | h
          · exact Nat.lt_trans (inv.embBound idx h) (by simp)
          · simp only [List.mem_singleton] at h; subst h; simp
        cellsNonC := deliverMemory_nonC_agree w s.toMachine u.toMachine o ou b old htrEq hvalEq
          (by rw [hval0]; rfl) inv.cellsNonC
        nonK17PC := inv.nonK17PC
        uK17Start := inv.uK17Start
        histEmb := fun k hk => by
          simp only [u', List.length_append, List.length_singleton] at hk
          by_cases hlt : k < u.history.length
          · have hk' : k < emb.length := inv.embLen ▸ hlt
            have hembK : (emb ++ [s.history.length])[k]'(by simp [inv.embLen]; omega) = emb[k]'hk' :=
              List.getElem_append_left hk'
            have huK : (u.history ++ [.delivered ou.owner ou.transfer ou.start])[k]'(by simp; omega) =
                u.history[k]'hlt := List.getElem_append_left hlt
            have hltS := inv.embBound _ (List.getElem_mem hk')
            simp only [u', hembK, huK]
            have hm := inv.histEmb k hlt
            cases hu0 : u.history[k]'hlt with
            | segment _ _ _ | issued _ _ =>
              rw [hu0] at hm; simp only [histMatches, List.getElem?_append_left hltS]; exact hm
            | delivered _ _ _ =>
              rw [hu0] at hm; obtain ⟨hst, heq⟩ := hm
              exact ⟨by simp; omega, by rw [List.getElem_append_left hst, List.getElem?_append_left hltS]; exact heq⟩
          · have hkEq : k = u.history.length := by omega
            subst hkEq
            have hembK : (emb ++ [s.history.length])[u.history.length]'(by simp [inv.embLen]) = s.history.length := by
              rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
            have huK : (u.history ++ [.delivered ou.owner ou.transfer ou.start])[u.history.length]'(by simp) =
                .delivered ou.owner ou.transfer ou.start := by
              rw [List.getElem_append_right le_rfl]; simp
            simp only [u', hembK, huK, histMatches]
            refine ⟨by simp; omega, ?_⟩
            rw [List.getElem_append_left hstU, ← hstEq, ← hownEq, ← htrEq]; simp
        histClass := fun idx hidx => by
          simp only [List.length_append, List.length_singleton] at hidx
          by_cases hlt : idx < s.history.length
          · rcases inv.histClass idx hlt with ⟨k, hk, heq⟩ | hk17
            · refine Or.inl ⟨k, by simp [u']; omega, ?_⟩
              rw [List.getElem_append_left (inv.embLen ▸ hk)]; exact heq
            · exact Or.inr (k17Occ_append hlt hk17)
          · have hEq : idx = s.history.length := by omega
            subst hEq
            refine Or.inl ⟨u.history.length, by simp [u'], ?_⟩
            rw [List.getElem_append_right (by have := inv.embLen; omega)]; simp [inv.embLen]
        pendRel := hrelRest.imp (fun os ou' h =>
          ⟨h.1, h.2.1, h.2.2.1, by obtain ⟨hst, heq⟩ := h.2.2.2; exact ⟨by simp; omega, by rw [List.getElem_append_left hst]; exact heq⟩⟩)
        noFence := fun x hx a' m' => by
          rcases List.mem_append.mp hx with h | h
          · exact inv.noFence x h a' m'
          · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
        noProdC := fun k hk => by
          simp only [u', List.length_append, List.length_singleton] at hk
          by_cases hlt : k < u.history.length
          · have huK : (u.history ++ [.delivered ou.owner ou.transfer ou.start])[k]'(by simp; omega) =
                u.history[k]'hlt := List.getElem_append_left hlt
            simp only [u', huK]; exact inv.noProdC k hlt
          · have hkEq : k = u.history.length := by omega
            subst hkEq
            have huK : (u.history ++ [.delivered ou.owner ou.transfer ou.start])[u.history.length]'(by simp) =
                .delivered ou.owner ou.transfer ou.start := by
              rw [List.getElem_append_right le_rfl]; simp
            simp only [u', huK]
            have htrU : ou.transfer = g.sliceTransfer d0 sr0 := htrEq.symm.trans htr0
            refine ⟨(fun _ _ _ h => by cases h),
              (fun p kd m hacc => by
                change (kd, p, m) ∈ (Event.complete ou.transfer).accesses at hacc
                rw [htrU, complete_sliceTransfer_accesses] at hacc
                rcases hacc with ⟨_, hq, _⟩ | ⟨_, rfl, _⟩
                · rw [((g.sliceCells_mem_iff ..).mp hq).2.1]; decide
                · simp [GlobalShape.readyCell]),
              (fun e c m h1 h2 q hq => by
                simp only [Occurrence.event?, Option.some.injEq] at h1; subst h1
                simp only [Event.releaseOf?, htrU, g.sliceTransfer_completion] at h2
                cases h2; cases hq; simp [GlobalShape.readyCell]),
              (fun e b' h1 h2 hop => by
                simp only [Occurrence.event?, Option.some.injEq] at h1; subst h1
                simp only [Event.bump?, htrU, g.sliceTransfer_completion, Option.some.injEq] at h2
                subst h2; cases hop),
              (fun _ _ h => by cases h)⟩
        localA := fun r row hrow k hk => by
          have hneR : g.aCell r.val (r.val * g.rows + row) k ≠ g.readyCell d0.val sr0.val := fun h =>
            (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region h)
          have hnotS : g.aCell r.val (r.val * g.rows + row) k ∉ g.sliceCells d0.val sr0.val := by
            intro hmem
            have h1 := g.aCell_mem_sliceCells r.val r.val row k hrow hk
            have hnePair : r.val ≠ d0.val ∨ r.val ≠ sr0.val := by
              by_cases h1' : r.val = d0.val
              · right; intro h2'; exact hne0 (Fin.ext (h2'.symm.trans h1'))
              · exact Or.inl h1'
            exact g.sliceCells_disjoint hnePair h1 hmem
          rw [hdm.1 _ hneR hnotS]; exact inv.localA r row hrow k hk
        localB := fun r col hcol k hk => by
          have hneR : g.bCell r.val col k ≠ g.readyCell d0.val sr0.val := fun h =>
            (by decide : ("B" : RegionName) ≠ "ready") (congrArg Addr.region h)
          have hnotS : g.bCell r.val col k ∉ g.sliceCells d0.val sr0.val := fun hmem =>
            (by decide : ("B" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hmem).2.1
          rw [hdm.1 _ hneR hnotS]; exact inv.localB r col hcol k hk
        readyVal := fun d sr => by
          by_cases heq : d = d0 ∧ sr = sr0
          · obtain ⟨rfl, rfl⟩ := heq
            have hp : g.SlicePublished d sr (s.history ++ [.delivered o.owner o.transfer o.start]) :=
              Or.inr ((hdelIff d sr).mpr (Or.inl ⟨rfl, rfl⟩))
            rw [hdm.2.1]; simp [hp]
          · have hneR : g.readyCell d.val sr.val ≠ g.readyCell d0.val sr0.val := by
              intro h; apply heq
              exact ⟨Fin.ext (Space.global.inj (congrArg Addr.space h)), Fin.ext (congrArg Addr.offset h)⟩
            have hnotS : g.readyCell d.val sr.val ∉ g.sliceCells d0.val sr0.val := fun hmem =>
              (by decide : ("ready" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hmem).2.1
            have hpIff : g.SlicePublished d sr (s.history ++ [.delivered o.owner o.transfer o.start]) ↔
                g.SlicePublished d sr s.history := by
              unfold GlobalShape.SlicePublished; rw [hdelIff]; tauto
            rw [hdm.1 _ hneR hnotS, inv.readyVal d sr]; simp only [hpIff]
        sliceData := fun d sr hp row hrow k hk => by
          by_cases heq : d = d0 ∧ sr = sr0
          · obtain ⟨rfl, rfl⟩ := heq; exact hdm.2.2.1 row hrow k hk
          · have hneR : g.aCell d.val (sr.val * g.rows + row) k ≠ g.readyCell d0.val sr0.val := fun h =>
              (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region h)
            have hnotS : g.aCell d.val (sr.val * g.rows + row) k ∉ g.sliceCells d0.val sr0.val := by
              intro hmem
              have h1 := g.aCell_mem_sliceCells d.val sr.val row k hrow hk
              have hnePair : d.val ≠ d0.val ∨ sr.val ≠ sr0.val := by
                by_cases h1' : d.val = d0.val
                · right; intro h2'; exact heq ⟨Fin.ext h1', Fin.ext h2'⟩
                · exact Or.inl h1'
              exact g.sliceCells_disjoint hnePair h1 hmem
            have hpOld : g.SlicePublished d sr s.history := by
              rcases hp with rfl | hd
              · exact Or.inl rfl
              · rcases (hdelIff d sr).mp hd with h1 | h2
                · exact False.elim (heq h1)
                · exact Or.inr h2
            rw [hdm.1 _ hneR hnotS]; exact inv.sliceData d sr hpOld row hrow k hk
        pendSpec := fun o' ho' => by
          obtain ⟨d, sr, hne', h1, h2, h3, h4⟩ := inv.pendSpec o' (by rw [hpend]; simp at ho' ⊢; tauto)
          refine ⟨d, sr, hne', h1, h2, h3, ?_⟩
          rw [hdelIff]; rintro (⟨rfl, rfl⟩ | hd)
          · exact hnotInRest o' ho' h2
          · exact h4 hd
        delivSpec := fun j a' tr' st' hj => by
          by_cases hlt : j < s.history.length
          · rw [List.getElem?_append_left hlt] at hj; exact inv.delivSpec j a' tr' st' hj
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hj
            cases hsub : j - s.history.length with
            | succ _ => rw [hsub] at hj; simp at hj
            | zero =>
              rw [hsub] at hj; simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.delivered.injEq] at hj
              obtain ⟨rfl, rfl, _⟩ := hj
              exact ⟨d0, sr0, hne0, hown0, htr0⟩
        delivUnique := fun d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩ => by
          by_cases hl₁ : i₁ < s.history.length <;> by_cases hl₂ : i₂ < s.history.length
          · rw [List.getElem?_append_left hl₁] at h₁; rw [List.getElem?_append_left hl₂] at h₂
            exact inv.delivUnique d sr i₁ i₂ ⟨s₁, h₁⟩ ⟨s₂, h₂⟩
          · rw [List.getElem?_append_left hl₁] at h₁
            rw [List.getElem?_append_right (Nat.le_of_not_lt hl₂)] at h₂
            cases hsub : i₂ - s.history.length with
            | succ _ => rw [hsub] at h₂; simp at h₂
            | zero =>
              rw [hsub] at h₂; simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.delivered.injEq] at h₂
              obtain ⟨rfl, rfl⟩ := sliceTransfer_eq_iff g (htr0 ▸ h₂.2.1.symm)
              exact False.elim (hnotDel0 ⟨i₁, s₁, h₁⟩)
          · rw [List.getElem?_append_left hl₂] at h₂
            rw [List.getElem?_append_right (Nat.le_of_not_lt hl₁)] at h₁
            cases hsub : i₁ - s.history.length with
            | succ _ => rw [hsub] at h₁; simp at h₁
            | zero =>
              rw [hsub] at h₁; simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.delivered.injEq] at h₁
              obtain ⟨rfl, rfl⟩ := sliceTransfer_eq_iff g (htr0 ▸ h₁.2.1.symm)
              exact False.elim (hnotDel0 ⟨i₂, s₂, h₂⟩)
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hl₁)] at h₁
            rw [List.getElem?_append_right (Nat.le_of_not_lt hl₂)] at h₂
            have h1 : i₁ - s.history.length = 0 := by cases hs : i₁ - s.history.length <;> simp [hs] at h₁; rfl
            have h2 : i₂ - s.history.length = 0 := by cases hs : i₂ - s.history.length <;> simp [hs] at h₂; rfl
            omega
        writerIff := fun d sr hne' => by
          rw [hdelIff, inv.writerIff d sr hne']
          by_cases heq : d = d0 ∧ sr = sr0
          · obtain ⟨rfl, rfl⟩ := heq
            constructor
            · intro _; exact Or.inl (Or.inl ⟨rfl, rfl⟩)
            · intro _; exact Or.inr ⟨o, by rw [hpend]; simp, htr0⟩
          · constructor
            · rintro (hd | ⟨o', ho', ht⟩)
              · exact Or.inl (Or.inr hd)
              · rw [hpend] at ho'
                simp only [List.mem_append, List.mem_cons] at ho'
                rcases ho' with h1 | rfl | h2
                · exact Or.inr ⟨o', List.mem_append_left _ h1, ht⟩
                · exact False.elim (heq (sliceTransfer_eq_iff g (ht.symm.trans htr0)))
                · exact Or.inr ⟨o', List.mem_append_right _ h2, ht⟩
            · rintro ((h1 | hd) | ⟨o', ho', ht⟩)
              · exact False.elim (heq h1)
              · exact Or.inl hd
              · exact Or.inr ⟨o', by rw [hpend]; simp at ho' ⊢; tauto, ht⟩
        pendNoDup := hnoDupRest
        relayMarkOk := fun d sr hn hl => by
          have hneR : g.relayMarkWord d sr ≠ g.readyCell d0.val sr0.val := fun h =>
            (by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (congrArg Addr.region h)
          have hnotS : g.relayMarkWord d sr ∉ g.sliceCells d0.val sr0.val := fun hmem =>
            (by decide : ("t07_relay_stream" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hmem).2.1
          rw [hdm.1 _ hneR hnotS]
          obtain ⟨v, hv, himp⟩ := inv.relayMarkOk d sr hn hl
          exact ⟨v, hv, fun hm => slicePublished_append (himp hm)⟩
        relayWaitCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayWaitCtrl d sr hn hl hp)
        relayPutCtrl := fun d sr hn hl hp => slicePublished_append (inv.relayPutCtrl d sr hn hl hp)
        markUnique := markUnique_append_nonAdd inv.markUnique (fun _ b' h1 h2 hop => by
          simp only [Occurrence.event?, Option.some.injEq] at h1; subst h1
          simp only [Event.bump?, htrEq.symm.trans htr0, g.sliceTransfer_completion, Option.some.injEq] at h2
          subst h2; cases hop)
        markFresh := fun d sr hn hl hnb =>
          markFresh_append_nonAdd (inv.markFresh d sr hn hl hnb) (fun _ b' h1 h2 hop => by
            simp only [Occurrence.event?, Option.some.injEq] at h1; subst h1
            simp only [Event.bump?, htrEq.symm.trans htr0, g.sliceTransfer_completion, Option.some.injEq] at h2
            subst h2; cases hop)
        prodPC := inv.prodPC
        k17Ctrl := fun d' p' => by
          have hlocUpd := hdm.2.2.2 (g.k17Agent d' p')
          cases inv.k17Ctrl d' p' with
          | atGather q' hq' hpc' hloc' hw' hp' =>
            exact .atGather q' hq' hpc' (sameLocal_trans' hloc' hlocUpd)
              (fun r hr => by
                obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
              (fun r hr => slicePublished_append (hp' r hr))
          | waitingGather q' hq' hpc' hloc' hw' hp' =>
            exact .waitingGather q' hq' hpc' (sameLocal_trans' hloc' hlocUpd)
              (fun r hr => by
                obtain ⟨iw, hlt, hiw⟩ := hw' r hr
                exact ⟨iw, Nat.lt_trans hlt (by simp), by rw [List.getElem?_append_left hlt]; exact hiw⟩)
              (fun r hr => slicePublished_append (hp' r hr))
          | retired hpc' hC' =>
            refine .retired hpc' ?_
            intro turn hturn t i j hr hc
            have hneR : g.cCell d'.val ((g.shape d').offM t + i.val) ((g.shape d').offN t + j.val) ≠ g.readyCell d0.val sr0.val := fun h =>
              (by decide : ("C" : RegionName) ≠ "ready") (congrArg Addr.region h)
            have hnotS : g.cCell d'.val ((g.shape d').offM t + i.val) ((g.shape d').offN t + j.val) ∉ g.sliceCells d0.val sr0.val := fun hmem =>
              (by decide : ("C" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hmem).2.1
            rw [hdm.1 _ hneR hnotS]; exact hC' turn hturn i j hr hc }

private theorem step_seqInv (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) {s s' : Config SeqPC} {u : Config T07PC} {emb : List Nat} {c : Choice}
    (inv : SeqInv g w aIn bIn init s u emb) (hst : step (seqLaunch g w) s c s') :
    ∃ u' emb', SeqInv g w aIn bIn init s' u' emb' := by
  cases hst with
  | segment atPC hcode hown hacc hrun => exact step_seqInv_segment g w hinit inv atPC hcode hown hacc hrun
  | fire atPC hown hfg => exact step_seqInv_fire g w hinit inv atPC hown hfg
  | deliver hpend hbound hcnt hord hdisj hacc hfree =>
    exact step_seqInv_deliver g w hinit inv hpend hbound hcnt hord hdisj hacc hfree

private theorem run_seqInv (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) {sched : Schedule} {final : Config SeqPC}
    (hrun : Run (seqLaunch g w) ((seqLaunch g w).initial init) sched final) :
    ∃ u emb, SeqInv g w aIn bIn init final u emb := by
  have go : ∀ {s t : Config SeqPC} {cs : Schedule}, Run (seqLaunch g w) s cs t →
      (∃ u emb, SeqInv g w aIn bIn init s u emb) →
      ∃ u' emb', SeqInv g w aIn bIn init t u' emb' := by
    intro s t cs hr
    induction hr with
    | nil _ => exact id
    | cons st _ ih =>
      rintro ⟨u, emb, inv⟩
      exact ih (step_seqInv g w hinit inv st)
  exact go hrun ⟨_, _, init_seqInv g w hinit⟩

/-! ### Section 4: `HB` lifting, `DRF`, `¬ Fault`, and `ImplementsAll` -/

/-- Every `HB` edge in the projected `t07Launch` producer history lifts along `emb` to
`HB` in `seqLaunch` (K17 extra occurrences only write `"C"` or perform read-only waits,
so they preserve `ReadsFrom` and `onlyAddsTo` on every producer counter). -/
private theorem hb_lift {g : GlobalShape} {w : CellWrites} {aIn bIn init s u emb}
    (inv : SeqInv g w aIn bIn init s u emb) {p : Addr} {i j : Nat}
    (hi : i < u.history.length) (hj : j < u.history.length)
    (hhb : HB (g.t07Launch w) u.history p i j) :
    HB (seqLaunch g w) s.history p (emb[i]'(inv.embLen ▸ hi)) (emb[j]'(inv.embLen ▸ hj)) := by
  have hdirect : ∀ {a b : Nat} (ha : a < u.history.length) (hb : b < u.history.length),
      DirectHB (g.t07Launch w) u.history p a b →
      DirectHB (seqLaunch g w) s.history p (emb[a]'(inv.embLen ▸ ha)) (emb[b]'(inv.embLen ▸ hb)) := by
    intro a b ha hb hedge
    obtain ⟨x, y, hx, hy, hlt, hdisj⟩ := hedge
    have hxEq : u.history[a]'ha = x := Option.some.inj ((List.getElem?_eq_getElem ha).symm.trans hx)
    have hyEq : u.history[b]'hb = y := Option.some.inj ((List.getElem?_eq_getElem hb).symm.trans hy)
    have hma := inv.histEmb a ha; rw [hxEq] at hma
    have hmb := inv.histEmb b hb; rw [hyEq] at hmb
    have hltEmb : emb[a]'(inv.embLen ▸ ha) < emb[b]'(inv.embLen ▸ hb) :=
      list_pairwise_lt_getElem inv.embMono (inv.embLen ▸ ha) (inv.embLen ▸ hb) hlt
    have hex : ∀ (u0 z : Occurrence),
        histMatches emb u0 (some z) →
        z.program? = u0.program? ∧ z.event? = u0.event? := by
      intro u0 z hm
      cases u0 with
      | segment _ _ _ | issued _ _ => cases hm; exact ⟨rfl, rfl⟩
      | delivered _ _ _ => obtain ⟨_, hm⟩ := hm; cases hm; exact ⟨rfl, rfl⟩
    have hltA := inv.embBound _ (List.getElem_mem (inv.embLen ▸ ha))
    have hltB := inv.embBound _ (List.getElem_mem (inv.embLen ▸ hb))
    let xs := s.history[emb[a]'(inv.embLen ▸ ha)]'hltA
    let ys := s.history[emb[b]'(inv.embLen ▸ hb)]'hltB
    have hxs : s.history[emb[a]'(inv.embLen ▸ ha)]? = some xs := List.getElem?_eq_getElem hltA
    have hys : s.history[emb[b]'(inv.embLen ▸ hb)]? = some ys := List.getElem?_eq_getElem hltB
    have hpa := hex x xs (hxs ▸ hma)
    have hpb := hex y ys (hys ▸ hmb)
    refine ⟨xs, ys, hxs, hys, hltEmb, ?_⟩
    rcases hdisj with hpo | hround | htrans | hrel | hcnt | hm6 | hquiet
    · -- Program order
      obtain ⟨ag, h1, h2⟩ := hpo
      exact Or.inl ⟨ag, hpa.1.trans h1, hpb.1.trans h2⟩
    · -- RoundEdge impossible (`roster = none`)
      obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hround
      simp [GlobalShape.t07Launch] at hros
    · -- Transfer initiate → delivered
      obtain ⟨ag, tr, h1, h2⟩ := htrans
      subst h2
      obtain ⟨hst, hysEq⟩ := hmb
      have hys' : ys = .delivered ag tr (emb[a]'(inv.embLen ▸ ha)) := Option.some.inj (hys.symm.trans hysEq)
      exact Or.inr (Or.inr (Or.inl ⟨ag, tr, hpa.2.trans h1, hys'⟩))
    · -- ReadsFrom + SyncEdge
      obtain ⟨ea, eb, c, m, hea, heb, hrelOf, ⟨_, hrf, hnobar⟩, hsync⟩ := hrel
      refine Or.inr (Or.inr (Or.inr (Or.inl ⟨ea, eb, c, m, hpa.2.trans hea, hpb.2.trans heb, hrelOf, ?_, hsync⟩)))
      refine ⟨hltEmb, ?_, hnobar⟩
      intro k z hk1 hk2 hzk
      have hkzLt : k < s.history.length := Nat.lt_trans hk2 hltB
      rcases inv.histClass k hkzLt with ⟨k', hk', heq⟩ | hk17
      · have hmk := inv.histEmb k' hk'
        rw [heq, hzk] at hmk
        have hka : a < k' := by
          by_contra hle
          have hk'le : k' ≤ a := Nat.le_of_not_lt hle
          rcases Nat.eq_or_lt_of_le hk'le with rfl | hlt'
          · omega
          · have := list_pairwise_lt_getElem inv.embMono (inv.embLen ▸ hk') (inv.embLen ▸ ha) hlt'; omega
        have hkb : k' < b := by
          by_contra hle
          have hble : b ≤ k' := Nat.le_of_not_lt hle
          rcases Nat.eq_or_lt_of_le hble with rfl | hlt'
          · omega
          · have := list_pairwise_lt_getElem inv.embMono (inv.embLen ▸ hb) (inv.embLen ▸ hk') hlt'; omega
        have hrf' := hrf k' (u.history[k']'hk') hka hkb (List.getElem?_eq_getElem hk')
        cases hu' : u.history[k']'hk' with
        | segment _ _ _ | issued _ _ =>
          rw [hu'] at hmk hrf'; cases hmk; exact hrf'
        | delivered _ _ _ =>
          rw [hu'] at hmk hrf'; obtain ⟨_, hmk⟩ := hmk; cases hmk; exact hrf'
      · -- Extra K17 occurrence: either a read-only wait or a segment writing only `"C"`!
        rcases hk17 with ⟨dst, pid, q, _, hqz⟩ | ⟨dst, pid, rd, wr, hqz, hbody⟩
        · rw [hqz] at hzk; cases hzk
          cases c with
          | word wq =>
            intro kd' m' hacc hw
            simp [Occurrence.access, Shape.waitEvent, Event.accesses] at hacc
            rw [hacc.1] at hw; cases hw
          | phase _ _ | rendezvous _ | delivered _ =>
            intro e he b' hb'; simp [Occurrence.event?] at he; subst he; simp [Shape.waitEvent, Event.bump?] at hb'
        · rw [hqz] at hzk; cases hzk
          cases c with
          | word wq =>
            intro kd' m' hacc hw
            cases kd' <;> cases m' <;> simp [AccessKind.writes, Occurrence.access] at hw hacc
            have hneC : wq.region ≠ "C" := (inv.noProdC a ha).2.2.1 ea (.word wq) m (hxEq ▸ hea) hrelOf wq rfl
            rcases hbody with ⟨_, rfl⟩ | ⟨_, hwrSub, _⟩
            · cases hacc
            · obtain ⟨_, _, hmem⟩ := hwrSub hacc
              exact False.elim (hneC hmem.2.1)
          | phase _ _ | rendezvous _ | delivered _ =>
            intro _ he; simp [Occurrence.event?] at he
    · -- CountingEdge in `u.history`: every `.add` bump in `t07Launch` is a unique single-writer
      -- `relayBook.release` on `relayMarkWord` (`.t07_relay_stream`), so it lifts directly to a
      -- Release-Acquire `SyncEdge` (`DirectHB` 4th disjunct) with zero `CountingEdge` constructions!
      obtain ⟨ag, ev, bg, c, amt, m, cmp, n, m', _, hsrc, hbump, hdst, _, hnobar, _, hpairs⟩ := hcnt
      have hsrcEv : x.event? = some (ag, ev) := by rw [hx] at hsrc; simpa using hsrc
      have hdstEv : y.event? = some (bg, .wait c cmp n m') := by rw [hy] at hdst; simpa using hdst
      have hrelOf : ev.releaseOf? = some (c, m) := by
        cases ev <;> simp [Event.bump?] at hbump
        · subst hbump; rfl
        · simp [Event.releaseOf?, hbump]
      obtain ⟨wq, hcw, hregMark⟩ := (inv.noProdC a ha).2.2.2.1 (ag, ev) ⟨c, .add, amt, m⟩ (hxEq ▸ hsrcEv) hbump rfl
      dsimp only at hcw
      subst hcw
      have hsync : SyncEdge (seqLaunch g w).reach p (ag, ev) (bg, .wait (.word wq) cmp n m') :=
        ⟨.word wq, m, m', hrelOf, rfl, hpairs⟩
      have hrf : ReadsFrom s.history (emb[a]'(inv.embLen ▸ ha)) (emb[b]'(inv.embLen ▸ hb)) (.word wq) := by
        refine ⟨hltEmb, fun k z hk1 hk2 hzk kd' mo' hacc hwr => False.elim ?_, hnobar⟩
        have hkzLt : k < s.history.length := Nat.lt_trans hk2 hltB
        rcases inv.histClass k hkzLt with ⟨k', hk', heq⟩ | hk17
        · have hmk := inv.histEmb k' hk'; rw [heq, hzk] at hmk
          have hka : a < k' := by
            by_contra hle; rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hle) with rfl | hlt'
            · omega
            · have := list_pairwise_lt_getElem inv.embMono (inv.embLen ▸ hk') (inv.embLen ▸ ha) hlt'; omega
          cases hu' : u.history[k']'hk' with
          | segment a' rd' wr' =>
            rw [hu'] at hmk; cases hmk
            obtain ⟨_, h0⟩ := (inv.noProdC k' hk').1 a' rd' wr' hu'
            cases kd' <;> cases mo' <;> simp [AccessKind.writes, Occurrence.access, h0] at hwr hacc
          | delivered a' tr' st' =>
            rw [hu'] at hmk; obtain ⟨_, hmk⟩ := hmk; cases hmk
            obtain ⟨d', sr', _, _, htr'⟩ := inv.delivSpec k a' tr' _ hzk
            change (kd', wq, mo') ∈ (Event.complete tr').accesses at hacc
            rw [htr', complete_sliceTransfer_accesses] at hacc
            rcases hacc with ⟨_, hq', _⟩ | ⟨_, rfl, _⟩
            · exact (by decide : ("t07_relay_stream" : RegionName) ≠ "A")
                (hregMark.symm.trans ((g.sliceCells_mem_iff ..).mp hq').2.1)
            · exact (by decide : ("t07_relay_stream" : RegionName) ≠ "ready") hregMark.symm
          | issued a' e' =>
            rw [hu'] at hmk; cases hmk
            obtain ⟨_, _, _, b', hb', hop', hbc'⟩ := (inv.noProdC k' hk').2.2.2.2 a' e' hu' wq kd' mo' hacc hwr
            have haEq : a = k' := inv.markUnique a k' (ag, ev) (e'.actor, e'.event)
              ⟨.word wq, .add, amt, m⟩ b'
              hsrc hbump rfl
              (by rw [List.getElem?_eq_getElem hk', hu']; rfl) hb' hop' hbc'.symm
            omega
        · rcases hk17 with ⟨_, _, _, _, hqz⟩ | ⟨dst, pid, rd, wr, hqz, hbody⟩
          · rw [hqz] at hzk; cases hzk
            simp [Occurrence.access, Shape.waitEvent, Event.accesses] at hacc
            rw [hacc.1] at hwr; cases hwr
          · rw [hqz] at hzk; cases hzk
            cases kd' <;> cases mo' <;> simp [AccessKind.writes, Occurrence.access] at hwr hacc
            rcases hbody with ⟨_, rfl⟩ | ⟨_, hwrSub, _⟩
            · cases hacc
            · obtain ⟨_, _, h2⟩ := hwrSub hacc
              exact (by decide : ("t07_relay_stream" : RegionName) ≠ "C") (hregMark.symm.trans h2.2.1)
      exact Or.inr (Or.inr (Or.inr (Or.inl ⟨(ag, ev), (bg, .wait (.word wq) cmp n m'), .word wq, m,
        hpa.2.trans hsrcEv, hpb.2.trans hdstEv, hrelOf, hrf, hsync⟩)))
    · -- BarrierCompletionEdge impossible (`roster = none`)
      obtain ⟨_, _, _, _, _, _, _, _, _, hre⟩ := hm6
      obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hre
      simp [GlobalShape.t07Launch] at hros
    · -- QuietCompletionEdge impossible (no transfer completes on `.delivered _`)
      obtain ⟨_, tr, _, _, _, _, _, _, hat, _, ⟨b', hb', hcnt'⟩, _⟩ := hquiet
      have haLt := inv.embBound _ (List.getElem_mem (inv.embLen ▸ ha))
      obtain ⟨hst, hdelS⟩ := hma |> fun h => by rw [hxEq.symm, (Option.some.inj ((List.getElem?_eq_getElem ha).symm.trans hat))] at h; exact h
      obtain ⟨d0, sr0, _, _, htr0⟩ := inv.delivSpec _ _ _ _ hdelS
      rw [htr0, g.sliceTransfer_completion] at hb'
      cases Option.some.inj hb'; cases hcnt'
  induction hhb with
  | single e => exact .single (hdirect hi hj e)
  | @tail mid j' _ e ih =>
    have hmid : mid < u.history.length := Nat.lt_trans e.choose_spec.choose_spec.2.2.1 hj
    exact .tail (ih hmid) (hdirect hmid hj e)

/-- **All-schedules data-race freedom (`DRF`) of `seqLaunch`**:
producer-producer pairs inherit from `g.t07_drf` via `hb_lift`; producer-K17 pairs are
ordered by `DeliveredAt → waitEvent → seqGemmSegment`; K17-K17 pairs are disjoint by
`g.tileWriteSet_disjoint` or ordered by program order. -/
theorem seq_drf (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    DRF (seqLaunch g w) init := by
  intro sched final hrun hrace
  obtain ⟨u, emb, inv⟩ := run_seqInv g w hinit hrun
  obtain ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotAt, hnohb⟩ := hrace
  have hjLt : j < final.history.length := by
    by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hj; cases hj
  have hiLt : i < final.history.length := Nat.lt_trans hlt hjLt
  -- Helper: any K17 occurrence in `final.history` either has no accesses (`noopSegment`),
  -- only reads `ready[dst][q]` with `.shmem .acquire` (`waitEvent`), or is `seqGemmSegment`
  -- reading `ctaReadAddrs` and writing `ctaWriteAddrs`.
  have hk17_deliv_hb : ∀ (dst src : Fin g.w) (pid : Fin g.activeCtas) (i_del i_gemm : Nat)
      (hdel : g.DeliveredAt dst src final.history i_del)
      (iw : Nat) (hiwLt : iw < i_gemm)
      (hiw : final.history[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩))
      (rd wr : Set Addr) (hgemm : final.history[i_gemm]? = some (.segment (g.k17Agent dst pid) rd wr))
      (p0 : Addr),
      i_del < iw → HB (seqLaunch g w) final.history p0 i_del i_gemm := by
    intro dst src pid i_del i_gemm ⟨st, hdel⟩ iw hiwLt hiw rd wr hgemm p0 hdelLt
    -- Step 1: `HB` from `i_del` to `iw` via `ReadsFrom` on `.word (g.readyCell dst src)` + `.shmem .release/.acquire`!
    have hrf : ReadsFrom final.history i_del iw (.word (g.readyCell dst.val src.val)) := by
      refine ⟨hdelLt, ?_, by simp [Counter.IsBarrier]⟩
      intro idx z h1 h2 hidx
      have hidxLt : idx < final.history.length := Nat.lt_trans h2 (by
        by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hiw; cases hiw)
      intro kd' m0 hacc hw
      rcases inv.histClass idx hidxLt with ⟨k', hk', heq⟩ | hk17
      · have hmk := inv.histEmb k' hk'; rw [heq, hidx] at hmk
        cases hu' : u.history[k']'hk' with
        | segment a' rd' wr' =>
          rw [hu'] at hmk; cases hmk
          obtain ⟨_, h0'⟩ := (inv.noProdC k' hk').1 a' rd' wr' hu'
          cases kd' <;> cases m0 <;> simp [AccessKind.writes, Occurrence.access, h0'] at hw hacc
        | issued a' e' =>
          rw [hu'] at hmk; cases hmk
          exact False.elim (((inv.noProdC k' hk').2.2.2.2 a' e' hu' (g.readyCell dst.val src.val) kd' m0 hacc hw).2.2.1 rfl)
        | delivered a' tr' st' =>
          rw [hu'] at hmk; obtain ⟨_, hmk⟩ := hmk; cases hmk
          obtain ⟨d', sr', _, hown', htr'⟩ := inv.delivSpec idx a' tr' _ hidx
          change (kd', g.readyCell dst.val src.val, m0) ∈ (Event.complete tr').accesses at hacc
          rw [htr', complete_sliceTransfer_accesses] at hacc
          rcases hacc with ⟨_, hq, _⟩ | ⟨_, hEq, _⟩
          · exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hq).2.1)
          · have hEqPair : d' = dst ∧ sr' = src :=
              ⟨Fin.ext (Space.global.inj (congrArg Addr.space hEq.symm)),
               Fin.ext (congrArg Addr.offset hEq.symm)⟩
            obtain ⟨rfl, rfl⟩ := hEqPair
            have hEqIdx := inv.delivUnique d' sr' i_del idx ⟨st, hdel⟩ ⟨_, by rw [hown', htr'] at hidx; exact hidx⟩
            omega
      · rcases hk17 with ⟨_, _, _, _, hqz⟩ | ⟨d', p', rd', wr', hqz, hbody⟩
        · rw [hqz] at hidx; cases hidx
          simp [Occurrence.access, Shape.waitEvent, Event.accesses] at hacc
          rw [hacc.1] at hw; cases hw
        · rw [hqz] at hidx; cases hidx
          cases kd' <;> cases m0 <;> simp [AccessKind.writes, Occurrence.access] at hw hacc
          rcases hbody with ⟨_, rfl⟩ | ⟨_, hwrSub, _⟩
          · cases hacc
          · obtain ⟨_, _, hmem⟩ := hwrSub hacc
            exact False.elim ((by decide : ("ready" : RegionName) ≠ "C") hmem.2.1)
    have hsync : SyncEdge (seqLaunch g w).reach p0
        (g.sliceWriter dst src, .complete (g.sliceTransfer dst src))
        (g.k17Agent dst pid, (g.shape dst).waitEvent src.val) := by
      refine ⟨.word (g.readyCell dst.val src.val), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, g.sliceTransfer_completion]
      · simp [Shape.waitEvent, Event.acquireOf?, GlobalShape.shape, GlobalShape.readyCell]
      · simp [seqLaunch, Mode.Pairs, MemOrder.releases, MemOrder.acquires]
    have hhb1 : HB (seqLaunch g w) final.history p0 i_del iw :=
      .single ⟨_, _, hdel, hiw, hdelLt, Or.inr (Or.inr (Or.inr (Or.inl
        ⟨_, _, _, .shmem .release, rfl, rfl, by simp [Event.releaseOf?, g.sliceTransfer_completion], hrf, hsync⟩)))⟩
    have hhb2 : DirectHB (seqLaunch g w) final.history p0 iw i_gemm :=
      ⟨_, _, hiw, hgemm, hiwLt, Or.inl ⟨g.k17Agent dst pid, rfl, rfl⟩⟩
    exact .tail hhb1 hhb2
  -- Helper: in any run of `seqLaunch`, whenever `iw` is a K17 wait on `ready[dst][src]` for `src ≠ dst`,
  -- `i_del < iw` holds (by tracing back along the run to the step that fired `iw`!).
  have hwait_after_deliv : ∀ (dst src : Fin g.w) (pid : Fin g.activeCtas) (iw : Nat),
      src ≠ dst →
      final.history[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩) →
      ∃ i_del < iw, g.DeliveredAt dst src final.history i_del := by
    -- Prove by induction on `hrun`!
    have go : ∀ {s0 s1 : Config SeqPC} {cs : Schedule}, Run (seqLaunch g w) s0 cs s1 →
        (∃ u0 emb0, SeqInv g w aIn bIn init s0 u0 emb0) →
        (∀ (dst src : Fin g.w) (pid : Fin g.activeCtas) (iw : Nat), src ≠ dst →
          s0.history[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩) →
          ∃ i_del < iw, g.DeliveredAt dst src s0.history i_del) →
        ∀ (dst src : Fin g.w) (pid : Fin g.activeCtas) (iw : Nat), src ≠ dst →
          s1.history[iw]? = some (.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩) →
          ∃ i_del < iw, g.DeliveredAt dst src s1.history i_del := by
      intro s0 s1 cs hr
      induction hr with
      | nil _ => intro _ h; exact h
      | @cons s0 smid s1 c' cs' st _ ih =>
        rintro ⟨u0, emb0, inv0⟩ hprev
        apply ih (step_seqInv g w hinit inv0 st)
        intro dst src pid iw hne hiw
        cases st with
        | segment _ _ _ _ _ =>
          by_cases hlt : iw < s0.history.length
          · rw [List.getElem?_append_left hlt] at hiw
            obtain ⟨id, hidLt, st', hid⟩ := hprev dst src pid iw hne hiw
            exact ⟨id, hidLt, st', by rw [List.getElem?_append_left (Nat.lt_trans hidLt hlt)]; exact hid⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hiw
            cases hsub : iw - s0.history.length <;> simp [hsub] at hiw
        | deliver _ _ _ _ _ _ _ =>
          by_cases hlt : iw < s0.history.length
          · rw [List.getElem?_append_left hlt] at hiw
            obtain ⟨id, hidLt, st', hid⟩ := hprev dst src pid iw hne hiw
            exact ⟨id, hidLt, st', by rw [List.getElem?_append_left (Nat.lt_trans hidLt hlt)]; exact hid⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hiw
            cases hsub : iw - s0.history.length <;> simp [hsub] at hiw
        | @fire a0 h0 t0 k0 fin0 vs0 atPC0 _ fg0 =>
          cases fg0 with
          | cons _ _ _ f0 fg1 =>
            have htNil : t0 = [] := by
              cases fg1 with
              | nil => rfl
              | cons _ _ _ _ _ =>
                -- Impossible: every group in `seqLaunch` is singleton!
                have hgt := (seq_soundLaunch g w).groups
                cases hcls0 : g.classifyAgent a0 with
                | k17 d0 p0 =>
                  cases inv0.k17Ctrl d0 p0 with
                  | atGather _ _ hp _ _ _ | retired hp _ => rw [classifyAgent_eq_k17 hcls0] at atPC0; rw [hp] at atPC0; cases atPC0
                  | waitingGather _ _ hp _ _ _ => rw [classifyAgent_eq_k17 hcls0] at atPC0; rw [hp] at atPC0; cases atPC0
                | idle =>
                  have hne0 : ∀ d p, a0 ≠ g.k17Agent d p := fun d p heq => by rw [heq, g.classify_k17] at hcls0; cases hcls0
                  have hpp := inv0.prodPC a0; rw [hcls0] at hpp
                  have hpc := inv0.nonK17PC a0 hne0; rw [hpp] at hpc; simp at hpc; rw [hpc] at atPC0; cases atPC0
                | k18 _ _ | intra _ _ _ _ | relayWait _ _ _ _ | relayPut _ _ _ _ =>
                  have hne0 : ∀ d p, a0 ≠ g.k17Agent d p := fun d p heq => by rw [heq, g.classify_k17] at hcls0; cases hcls0
                  have hpc := inv0.nonK17PC a0 hne0; rw [atPC0] at hpc
                  obtain ⟨cu, hcu, hlift⟩ := Option.map_eq_some_iff.mp hpc.symm
                  cases cu with
                  | ready _ => cases hlift
                  | waiting _ tu _ =>
                    cases hlift
                    have htuNil : _ = [] := prod_waiting_tu_nil hne0 (by rw [hcls0]; intro h; cases h) hcu (seqInv_prodPCOk inv0 a0)
                    cases htuNil
            subst htNil; cases fg1
            by_cases hlt : iw < s0.history.length
            · rw [List.getElem?_append_left hlt] at hiw
              obtain ⟨id, hidLt, st', hid⟩ := hprev dst src pid iw hne hiw
              exact ⟨id, hidLt, st', by rw [List.getElem?_append_left (Nat.lt_trans hidLt hlt)]; exact hid⟩
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hiw
              cases hsub : iw - s0.history.length with
              | succ _ => rw [hsub] at hiw; simp at hiw
              | zero =>
                rw [hsub] at hiw; simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq] at hiw
                obtain ⟨rfl, rfl⟩ := hiw
                have hiwEq : iw = s0.history.length := by omega
                cases f0 with
                | wait _ _ _ _ _ actual hread hholds =>
                  have hEq : actual = g.value := by simpa [Cmp.holds] using hholds
                  have hr := inv0.readyVal dst src
                  change (s0.mem.cell (g.readyCell dst.val src.val)).readAs .nat = some actual at hread
                  rw [hr, hEq] at hread
                  have hpub : g.SlicePublished dst src s0.history := by
                    by_contra hnp
                    rw [if_neg hnp] at hread
                    change some 0 = some g.value at hread
                    have h0 := Option.some.inj hread
                    have := g.valPos; omega
                  rcases hpub with hsame | ⟨id, st', hid⟩
                  · exact False.elim (hne hsame)
                  · have hidLt : id < s0.history.length := by
                      by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hid; cases hid
                    exact ⟨id, by omega, st', by rw [List.getElem?_append_left hidLt]; exact hid⟩
    exact go hrun ⟨_, _, init_seqInv g w hinit⟩ (fun _ _ _ _ _ h => by simp [Launch.initial] at h)
  -- Now split `i` and `j` by `inv.histClass` into 4 cases!
  rcases inv.histClass i hiLt with ⟨ki, hki, hEi⟩ | hk17i <;>
  rcases inv.histClass j hjLt with ⟨kj, hkj, hEj⟩ | hk17j
  · -- Case 1: BOTH `i` and `j` are producer occurrences → contradict `g.t07_drf` via `hb_lift`!
    obtain ⟨sched_u, hru⟩ := inv.uReach
    have hltK : ki < kj := by
      by_contra hle
      rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hle) with rfl | hgt
      · omega
      · have := list_pairwise_lt_getElem inv.embMono (inv.embLen ▸ hkj) (inv.embLen ▸ hki) hgt; omega
    have hmi := inv.histEmb ki hki; rw [hEi, hi] at hmi
    have hmj := inv.histEmb kj hkj; rw [hEj, hj] at hmj
    have haccEq : ∀ (z1 z2 : Occurrence), histMatches emb z1 (some z2) →
        z2.owner = z1.owner ∧ (∀ q kd mo, z2.access q kd mo ↔ z1.access q kd mo) := by
      intro z1 z2 hm
      cases z1 with
      | segment _ _ _ | issued _ _ => cases hm; exact ⟨rfl, fun _ _ _ => Iff.rfl⟩
      | delivered _ _ _ => obtain ⟨_, hm⟩ := hm; cases hm; exact ⟨rfl, fun _ _ _ => Iff.rfl⟩
    obtain ⟨hownI, haccI⟩ := haccEq _ x hmi
    obtain ⟨hownJ, haccJ⟩ := haccEq _ y hmj
    apply g.t07_drf w hinit order sched_u u hru
    refine ⟨ki, kj, u.history[ki]'hki, u.history[kj]'hkj, p, k, k', m, m', hltK,
      List.getElem?_eq_getElem hki, List.getElem?_eq_getElem hkj,
      (haccI p k m).mp hax, (haccJ p k' m').mp hay, hwr,
      by rw [← hownI, ← hownJ]; exact hnotAt, fun hhbU => ?_⟩
    have hhbS := hb_lift inv hki hkj hhbU
    rw [hEi, hEj] at hhbS
    exact hnohb hhbS
  · -- Case 2: `i` is producer, `j` is K17
    have hmi := inv.histEmb ki hki; rw [hEi, hi] at hmi
    rcases hk17j with ⟨dst, pid, q, hq, hqy⟩ | ⟨dst, pid, rd, wr, hqy, hbody⟩
    · -- `j` is K17 wait on `ready[dst][q]` with `.shmem .acquire`
      rw [hqy] at hj; cases hj
      simp only [Occurrence.access, Shape.waitEvent, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      obtain ⟨rfl, rfl, rfl⟩ := hay
      have hkW : k.writes = Bool.true := by rcases hwr with h | h; exact h; cases h
      -- Producer `i` writes `ready[dst][q]`: can ONLY be `.delivered` of `(dst, q)` with `.shmem .release`!
      cases hu' : u.history[ki]'hki with
      | segment a' rd' wr' =>
        rw [hu'] at hmi; cases hmi
        obtain ⟨_, h0⟩ := (inv.noProdC ki hki).1 a' rd' wr' hu'
        cases k <;> cases m <;> simp [AccessKind.writes, Occurrence.access, h0] at hkW hax
      | issued a' e' =>
        rw [hu'] at hmi; cases hmi
        exact False.elim (((inv.noProdC ki hki).2.2.2.2 a' e' hu' (g.readyCell dst.val q) k m hax hkW).2.2.1 rfl)
      | delivered a' tr' st' =>
        rw [hu'] at hmi; obtain ⟨_, hmi⟩ := hmi; cases hmi
        obtain ⟨d', sr', _, _, htr'⟩ := inv.delivSpec i a' tr' _ hi
        change (k, g.readyCell dst.val q, m) ∈ (Event.complete tr').accesses at hax
        rw [htr', complete_sliceTransfer_accesses] at hax
        rcases hax with ⟨_, hq', _⟩ | ⟨_, _, rfl⟩
        · exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hq').2.1)
        · exact hnotAt (by simp [Mode.AtomicFor])
    · -- `j` is K17 segment (`seqGemmSegment` or `noopSegment`)
      rw [hqy] at hj; cases hj
      rcases hbody with ⟨rfl, rfl⟩ | ⟨hrdSub, hwrSub, hwaits⟩
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · -- `j` either reads `"A"`/`"B"` or writes `"C"`. Producer `i` NEVER accesses `"C"` (`noProdC`),
        -- so `j` MUST be reading `"A"`/`"B"` (`k' = .load`), hence `i` MUST be writing (`k.writes = true`)!
        have hpNeC : p.region ≠ "C" := by
          have haccU : (u.history[ki]'hki).access p k m := by
            cases hu' : u.history[ki]'hki with
            | segment _ _ _ | issued _ _ => rw [hu'] at hmi; cases hmi; exact hax
            | delivered _ _ _ => rw [hu'] at hmi; obtain ⟨_, hmi⟩ := hmi; cases hmi; exact hax
          exact (inv.noProdC ki hki).2.1 p k m haccU
        have hpRead : p ∈ rd ∧ k' = .load := by
          cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          · exact ⟨hay, rfl⟩
          · obtain ⟨_, _, hmem⟩ := hwrSub hay
            exact False.elim (hpNeC hmem.2.1)
        have hkW : k.writes = Bool.true := by rcases hwr with h | h; exact h; rw [hpRead.2] at h; cases h
        obtain ⟨turn, _, htrd⟩ := hrdSub hpRead.1
        have hpSpace : p.space = .global dst.val := htrd.1
        have hpReg : p.region = "A" ∨ p.region = "B" := by
          rcases htrd.2 with ⟨hA, _⟩ | ⟨hB, _⟩
          · exact Or.inl hA
          · exact Or.inr hB
        -- Which producer occurrence writes `"A"` or `"B"`? ONLY `.delivered` of `(dst, src)` writes `"A"`!
        cases hu' : u.history[ki]'hki with
        | segment a' rd' wr' =>
          rw [hu'] at hmi; cases hmi
          obtain ⟨_, h0⟩ := (inv.noProdC ki hki).1 a' rd' wr' hu'
          cases k <;> cases m <;> simp [AccessKind.writes, Occurrence.access, h0] at hkW hax
        | issued a' e' =>
          rw [hu'] at hmi; cases hmi
          obtain ⟨hnA, hnB, _⟩ := (inv.noProdC ki hki).2.2.2.2 a' e' hu' p k m hax hkW
          rcases hpReg with hA | hB
          · exact hnA hA
          · exact hnB hB
        | delivered a' tr' st' =>
          rw [hu'] at hmi; obtain ⟨_, hmi⟩ := hmi; cases hmi
          obtain ⟨d', sr', hnes', hown', htr'⟩ := inv.delivSpec i a' tr' _ hi
          change (k, p, m) ∈ (Event.complete tr').accesses at hax
          rw [htr', complete_sliceTransfer_accesses] at hax
          rcases hax with ⟨_, hq', _⟩ | ⟨_, rfl, _⟩
          · have hmemS := (g.sliceCells_mem_iff d'.val sr'.val p).mp hq'
            have hdEq : d' = dst := Fin.ext (Space.global.inj (hmemS.1.symm.trans hpSpace))
            subst hdEq
            obtain ⟨iw, hiwLt, hiw⟩ := hwaits sr'.val sr'.isLt
            obtain ⟨i_del, hidLt, hdelAt⟩ := hwait_after_deliv d' sr' pid iw hnes' hiw
            have hiEq : i = i_del := inv.delivUnique d' sr' i i_del ⟨_, by rw [hown', htr'] at hi; exact hi⟩ hdelAt
            subst hiEq
            exact hnohb (hk17_deliv_hb d' sr' pid i j hdelAt iw hiwLt hiw rd wr hqy p hidLt)
          · rcases hpReg with hA | hB
            · exact (by decide : ("ready" : RegionName) ≠ "A") hA
            · exact (by decide : ("ready" : RegionName) ≠ "B") hB
  · -- Case 3: `i` is K17, `j` is producer!
    have hmj := inv.histEmb kj hkj; rw [hEj, hj] at hmj
    rcases hk17i with ⟨dst, pid, q, hq, hqx⟩ | ⟨dst, pid, rd, wr, hqx, hbody⟩
    · -- `i` is K17 wait on `ready[dst][q]` (`.load`, `.shmem .acquire`)
      rw [hqx] at hi; cases hi
      simp only [Occurrence.access, Shape.waitEvent, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
      obtain ⟨rfl, rfl, rfl⟩ := hax
      have hkW : k'.writes = Bool.true := by rcases hwr with h | h; cases h; exact h
      -- Producer `j` writes `ready[dst][q]` → can only be `.delivered` of `(dst, q)` with `.shmem .release`, atomic!
      cases hu' : u.history[kj]'hkj with
      | segment a' rd' wr' =>
        rw [hu'] at hmj; cases hmj
        obtain ⟨_, h0⟩ := (inv.noProdC kj hkj).1 a' rd' wr' hu'
        cases k' <;> cases m' <;> simp [AccessKind.writes, Occurrence.access, h0] at hkW hay
      | issued a' e' =>
        rw [hu'] at hmj; cases hmj
        exact False.elim (((inv.noProdC kj hkj).2.2.2.2 a' e' hu' (g.readyCell dst.val q) k' m' hay hkW).2.2.1 rfl)
      | delivered a' tr' st' =>
        rw [hu'] at hmj; obtain ⟨_, hmj⟩ := hmj; cases hmj
        obtain ⟨d', sr', _, _, htr'⟩ := inv.delivSpec j a' tr' _ hj
        change (k', g.readyCell dst.val q, m') ∈ (Event.complete tr').accesses at hay
        rw [htr', complete_sliceTransfer_accesses] at hay
        rcases hay with ⟨_, hq', _⟩ | ⟨_, _, rfl⟩
        · exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") ((g.sliceCells_mem_iff ..).mp hq').2.1)
        · exact hnotAt (by simp [Mode.AtomicFor])
    · -- `i` is K17 segment (`seqGemmSegment`), `j` is producer (`i < j`):
      -- Producer `j` can only write `A[dst][sr']` via `.delivered` at `j`.
      -- IMPOSSIBLE because `i` already waited on `ready[dst][sr']` at `iw < i`, which implies `i_del < iw < i < j`,
      -- contradicting `delivUnique`!
      rw [hqx] at hi; cases hi
      rcases hbody with ⟨rfl, rfl⟩ | ⟨hrdSub, hwrSub, hwaits⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at hax
      · have hpNeC : p.region ≠ "C" := by
          have haccU : (u.history[kj]'hkj).access p k' m' := by
            cases hu' : u.history[kj]'hkj with
            | segment _ _ _ | issued _ _ => rw [hu'] at hmj; cases hmj; exact hay
            | delivered _ _ _ => rw [hu'] at hmj; obtain ⟨_, hmj⟩ := hmj; cases hmj; exact hay
          exact (inv.noProdC kj hkj).2.1 p k' m' haccU
        have hpRead : p ∈ rd ∧ k = .load := by
          cases k <;> cases m <;> simp [Occurrence.access] at hax
          · exact ⟨hax, rfl⟩
          · obtain ⟨_, _, hmem⟩ := hwrSub hax
            exact False.elim (hpNeC hmem.2.1)
        have hkW : k'.writes = Bool.true := by rcases hwr with h | h; rw [hpRead.2] at h; cases h; exact h
        obtain ⟨turn, _, htrd⟩ := hrdSub hpRead.1
        have hpSpace : p.space = .global dst.val := htrd.1
        cases hu' : u.history[kj]'hkj with
        | segment a' rd' wr' =>
          rw [hu'] at hmj; cases hmj
          obtain ⟨_, h0⟩ := (inv.noProdC kj hkj).1 a' rd' wr' hu'
          cases k' <;> cases m' <;> simp [AccessKind.writes, Occurrence.access, h0] at hkW hay
        | issued a' e' =>
          rw [hu'] at hmj; cases hmj
          obtain ⟨hnA, hnB, _⟩ := (inv.noProdC kj hkj).2.2.2.2 a' e' hu' p k' m' hay hkW
          rcases htrd.2 with ⟨hA, _⟩ | ⟨hB, _⟩
          · exact hnA hA
          · exact hnB hB
        | delivered a' tr' st' =>
          rw [hu'] at hmj; obtain ⟨_, hmj⟩ := hmj; cases hmj
          obtain ⟨d', sr', hnes', hown', htr'⟩ := inv.delivSpec j a' tr' _ hj
          change (k', p, m') ∈ (Event.complete tr').accesses at hay
          rw [htr', complete_sliceTransfer_accesses] at hay
          rcases hay with ⟨_, hq', _⟩ | ⟨_, rfl, _⟩
          · have hmemS := (g.sliceCells_mem_iff d'.val sr'.val p).mp hq'
            have hdEq : d' = dst := Fin.ext (Space.global.inj (hmemS.1.symm.trans hpSpace))
            subst hdEq
            obtain ⟨iw, hiwLt, hiw⟩ := hwaits sr'.val sr'.isLt
            obtain ⟨i_del, hidLt, hdelAt⟩ := hwait_after_deliv d' sr' pid iw hnes' hiw
            have hjEq : j = i_del := inv.delivUnique d' sr' j i_del ⟨_, by rw [hown', htr'] at hj; exact hj⟩ hdelAt
            omega
          · rcases htrd.2 with ⟨hA, _⟩ | ⟨hB, _⟩
            · exact (by decide : ("ready" : RegionName) ≠ "A") hA
            · exact (by decide : ("ready" : RegionName) ≠ "B") hB
  · -- Case 4: BOTH `i` and `j` are K17 occurrences!
    -- Waits are read-only, segments only write `"C"` (`ctaWriteAddrs`) and read `"A"`/`"B"` (`ctaReadAddrs`).
    -- So a conflicting pair MUST be two K17 segments both writing the same `"C"` cell → same `(dst, pid)` → program order!
    have hk17Write : ∀ (idx : Nat) (z : Occurrence) (kd : AccessKind) (mo : Mode),
        K17Occ g final.history idx → final.history[idx]? = some z → z.access p kd mo → kd.writes = Bool.true →
        ∃ (dst : Fin g.w) (pid : Fin g.activeCtas), z.program? = some (g.k17Agent dst pid) ∧ p ∈ ctaWriteAddrs g dst pid := by
      intro idx z kd mo hk17 hz hacc hkw
      rcases hk17 with ⟨_, _, _, _, hqz⟩ | ⟨dst, pid, rd, wr, hqz, hbody⟩
      · rw [hqz] at hz; cases hz
        simp [Occurrence.access, Shape.waitEvent, Event.accesses] at hacc
        rw [hacc.1] at hkw; cases hkw
      · rw [hqz] at hz; cases hz
        cases kd <;> cases mo <;> simp [AccessKind.writes, Occurrence.access] at hkw hacc
        rcases hbody with ⟨_, rfl⟩ | ⟨_, hwrSub, _⟩
        · cases hacc
        · exact ⟨dst, pid, rfl, hwrSub hacc⟩
    have hk17C : ∀ (idx : Nat) (z : Occurrence) (kd : AccessKind) (mo : Mode),
        K17Occ g final.history idx → final.history[idx]? = some z → z.access p kd mo → p.region = "C" →
        ∃ (dst : Fin g.w) (pid : Fin g.activeCtas), z.program? = some (g.k17Agent dst pid) ∧ p ∈ ctaWriteAddrs g dst pid := by
      intro idx z kd mo hk17 hz hacc hpC
      rcases hk17 with ⟨_, _, _, _, hqz⟩ | ⟨dst, pid, rd, wr, hqz, hbody⟩
      · rw [hqz] at hz; cases hz
        simp [Occurrence.access, Shape.waitEvent, Event.accesses] at hacc
        rw [hacc.2.1] at hpC; exact False.elim ((by decide : ("ready" : RegionName) ≠ "C") hpC)
      · rw [hqz] at hz; cases hz
        rcases hbody with ⟨rfl, rfl⟩ | ⟨hrdSub, hwrSub, _⟩
        · cases kd <;> cases mo <;> simp [Occurrence.access] at hacc
        · cases kd <;> cases mo <;> simp [Occurrence.access] at hacc
          · obtain ⟨_, _, htrd⟩ := hrdSub hacc
            rcases htrd.2 with ⟨hA, _⟩ | ⟨hB, _⟩
            · exact False.elim ((by decide : ("A" : RegionName) ≠ "C") (hA.symm.trans hpC))
            · exact False.elim ((by decide : ("B" : RegionName) ≠ "C") (hB.symm.trans hpC))
          · exact ⟨dst, pid, rfl, hwrSub hacc⟩
    have hpC : p.region = "C" := by
      rcases hwr with h | h
      · obtain ⟨dst, pid, _, ⟨_, _, hmem⟩⟩ := hk17Write i x k m hk17i hi hax h
        exact hmem.2.1
      · obtain ⟨dst, pid, _, ⟨_, _, hmem⟩⟩ := hk17Write j y k' m' hk17j hj hay h
        exact hmem.2.1
    obtain ⟨d1, p1, hprog1, hw1⟩ := hk17C i x k m hk17i hi hax hpC
    obtain ⟨d2, p2, hprog2, hw2⟩ := hk17C j y k' m' hk17j hj hay hpC
    obtain ⟨t1, ht1, h1⟩ := hw1
    obtain ⟨t2, ht2, h2⟩ := hw2
    have hdEq : d1 = d2 := Fin.ext (Space.global.inj (h1.1.symm.trans h2.1))
    subst hdEq
    have hpEq : p1 = p2 := by
      by_contra hne
      have hlt1 := (g.shape d1).tile_lt_total p1.isLt ht1
      have hlt2 := (g.shape d1).tile_lt_total p2.isLt ht2
      have htne : (g.shape d1).tileId p1.val t1 ≠ (g.shape d1).tileId p2.val t2 := by
        unfold Shape.tileId
        have hp1Lt : p1.val < (g.shape d1).sms.val := lt_of_lt_of_le p1.isLt (min_le_left ..)
        have hp2Lt : p2.val < (g.shape d1).sms.val := lt_of_lt_of_le p2.isLt (min_le_left ..)
        intro heq
        have hmod : (p1.val + t1 * (g.shape d1).sms.val) % (g.shape d1).sms.val =
            (p2.val + t2 * (g.shape d1).sms.val) % (g.shape d1).sms.val := congrArg (· % _) heq
        rw [Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right,
          Nat.mod_eq_of_lt hp1Lt, Nat.mod_eq_of_lt hp2Lt] at hmod
        exact hne (Fin.ext hmod)
      exact g.tileWriteSet_disjoint d1 hlt1 hlt2 htne h1.2 h2.2
    subst hpEq
    exact hnohb (.single ⟨x, y, hi, hj, hlt, Or.inl ⟨g.k17Agent d1 p1, hprog1, hprog2⟩⟩)

/-! ### Section 5: `¬ Fault`, `ImplementsAll`, `CanCompleteFromEveryPrefix`, and `Completes` -/

private theorem pending_trace_eq_countP {P : Type} {l : Launch P} {s0 s1 : Config P} {cs : Schedule}
    (hrun : Run l s0 cs s1) (tr : Transfer)
    (h0 : s0.trace.countP (fun e => decide (e.2 = .initiate tr)) =
      s0.trace.countP (fun e => decide (e.2 = .complete tr)) + s0.pending.countP (fun o => decide (o.transfer = tr))) :
    s1.trace.countP (fun e => decide (e.2 = .initiate tr)) =
      s1.trace.countP (fun e => decide (e.2 = .complete tr)) + s1.pending.countP (fun o => decide (o.transfer = tr)) := by
  induction hrun with
  | nil _ => exact h0
  | @cons s t _ c _ st _ ih =>
    apply ih
    cases st with
    | segment _ _ _ _ _ =>
      simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using h0
    | @fire a h' t' k' fin vs _ _ fg =>
      have hfg : ∀ {m1 m2 : Machine} {es : List Emission} {vs' : List (Option MemCell)},
          FireGroup l a m1 es m2 vs' →
          m1.trace.countP (fun e => decide (e.2 = .initiate tr)) =
            m1.trace.countP (fun e => decide (e.2 = .complete tr)) + m1.pending.countP (fun o => decide (o.transfer = tr)) →
          m2.trace.countP (fun e => decide (e.2 = .initiate tr)) =
            m2.trace.countP (fun e => decide (e.2 = .complete tr)) + m2.pending.countP (fun o => decide (o.transfer = tr)) := by
        intro m1 m2 es vs' fg'
        induction fg' with
        | nil _ => exact id
        | cons _ _ _ f0 _ ihf =>
          intro hm1; apply ihf
          cases f0 with
          | initiate _ tr0 _ =>
            unfold Machine.trace at hm1 ⊢
            simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
              List.countP_append, List.countP_cons, List.countP_nil] at hm1 ⊢
            by_cases heq : tr0 = tr <;> simp [heq] <;> omega
          | _ =>
            unfold Machine.trace at hm1 ⊢
            simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
              List.countP_append, List.countP_cons, List.countP_nil] at hm1 ⊢
            simpa using hm1
      exact hfg fg h0
    | @deliver pre post o b old hpend _ _ _ _ _ _ =>
      unfold Machine.trace at h0 ⊢
      simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
        List.countP_append, List.countP_cons, List.countP_nil] at h0 ⊢
      rw [hpend, List.countP_append, List.countP_cons] at h0
      by_cases heq : o.transfer = tr <;> simp [heq] at h0 ⊢ <;> omega

private theorem inFlight_mem_pending {P : Type} {l : Launch P} {init : DistState} {cs : Schedule} {s : Config P}
    (hrun : Run l (l.initial init) cs s) {p : Addr} (hinf : InFlight s.trace p) :
    ∃ o ∈ s.pending, p ∈ o.transfer.dst := by
  obtain ⟨tr, hpos, hmem⟩ := hinf
  have hcnt := pending_trace_eq_countP hrun tr (by simp [Launch.initial, Machine.trace])
  have hpos' : 0 < s.pending.countP (fun o => decide (o.transfer = tr)) := by
    unfold Transfer.pending at hpos; omega
  have hex : ∃ o ∈ s.pending, decide (o.transfer = tr) = Bool.true := List.countP_pos_iff.mp hpos'
  obtain ⟨o, ho, heq⟩ := hex
  exact ⟨o, ho, (of_decide_eq_true heq) ▸ hmem⟩

private theorem not_inFlight_of_slicePublished {g : GlobalShape} {w : CellWrites} {aIn bIn init sched s u emb}
    (hrun : Run (seqLaunch g w) ((seqLaunch g w).initial init) sched s)
    (inv : SeqInv g w aIn bIn init s u emb) {dst src : Fin g.w}
    (hpub : g.SlicePublished dst src s.history) {p : Addr} (hp : p ∈ g.sliceCells dst.val src.val) :
    ¬ InFlight s.trace p := by
  intro hinf
  obtain ⟨o, ho, hmem⟩ := inFlight_mem_pending hrun hinf
  obtain ⟨d', sr', hne', _, htr', _, hnotDel'⟩ := inv.pendSpec o ho
  rw [htr', g.sliceTransfer_dst] at hmem
  have hEq : dst = d' ∧ src = sr' := by
    by_contra hnePair
    have hneVal : dst.val ≠ d'.val ∨ src.val ≠ sr'.val := by
      by_cases h1 : dst.val = d'.val
      · right; intro h2; exact hnePair ⟨Fin.ext h1, Fin.ext h2⟩
      · exact Or.inl h1
    exact g.sliceCells_disjoint hneVal hp hmem
  obtain ⟨rfl, rfl⟩ := hEq
  rcases hpub with rfl | hd
  · exact hne' rfl
  · exact hnotDel' hd

private theorem not_inFlight_nonA {g : GlobalShape} {w : CellWrites} {aIn bIn init sched s u emb}
    (hrun : Run (seqLaunch g w) ((seqLaunch g w).initial init) sched s)
    (inv : SeqInv g w aIn bIn init s u emb) {p : Addr} (hp : p.region ≠ "A") :
    ¬ InFlight s.trace p := by
  intro hinf
  obtain ⟨o, ho, hmem⟩ := inFlight_mem_pending hrun hinf
  obtain ⟨d', sr', _, _, htr', _, _⟩ := inv.pendSpec o ho
  rw [htr', g.sliceTransfer_dst] at hmem
  exact hp ((g.sliceCells_mem_iff ..).mp hmem).2.1

/-- No reachable configuration of `seqLaunch` ever faults. -/
theorem seq_no_fault (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) :
    ∀ sched final, Run (seqLaunch g w) ((seqLaunch g w).initial init) sched final → ¬ Fault (seqLaunch g w) final := by
  intro sched final hrun hfault
  obtain ⟨u, emb, inv⟩ := run_seqInv g w hinit hrun
  obtain ⟨sched_u, hru⟩ := inv.uReach
  have huNoFault := g.t07_no_fault w hinit sched_u u hru
  rcases hfault with ⟨a, cur, hpc, hnostep, hbad⟩ | ⟨o, ho, hpf⟩
  · -- Agent `a` faults
    by_cases hk17 : ∃ dst pid, a = g.k17Agent dst pid
    · obtain ⟨dst, pid, rfl⟩ := hk17
      cases hctrl : inv.k17Ctrl dst pid with
      | retired hpc' _ => rw [hpc'] at hpc; cases hpc
      | atGather q hq hpc' hloc _ hpub =>
        rw [hpc'] at hpc; cases hpc
        apply hnostep
        by_cases hqLt : q < g.w
        · have hsegEq : ((seqLaunch g w).program (g.k17Agent dst pid)).segment (.gather q) = noopSegment (g.k17Agent dst pid) := by
            simp [seqLaunch, g.classify_k17, seqK17Program, hqLt]
          exact ⟨_, step.segment hpc' hsegEq.symm rfl (fun _ hp => by simp [noopSegment] at hp) rfl⟩
        · have hqEq : q = g.w := by omega
          subst hqEq
          have hsegEq : ((seqLaunch g w).program (g.k17Agent dst pid)).segment (.gather g.w) = seqGemmSegment g dst pid := by
            simp [seqLaunch, g.classify_k17, seqK17Program]
          have hA : ∀ r < g.M, ∀ k < g.K,
              final.mem.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)) := by
            intro r hr k hk
            have hsr : r / g.rows < g.w :=
              (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)
            have hdivmod : r / g.rows * g.rows + r % g.rows = r := by rw [Nat.mul_comm]; exact Nat.div_add_mod r g.rows
            simpa [hdivmod] using inv.sliceData dst ⟨r / g.rows, hsr⟩ (hpub (r / g.rows) hsr) (r % g.rows) (Nat.mod_lt r g.posRows) k hk
          have hgd : g.k17StartGuard dst pid.val (final.mem.view (g.k17Agent dst pid)) :=
            (k17StartGuard_of_sameLocal hloc).mp (hinit.k17Init dst pid)
          obtain ⟨mem', hrun', _, _⟩ := seqGemmSegment_exec g dst pid hgd hA (inv.localB dst)
          refine ⟨_, step.segment hpc' hsegEq.symm rfl ?_ hrun'⟩
          intro p hp
          rcases hp with hpr | hpw
          · obtain ⟨turn, _, htrd⟩ := seqGemmSegment_reads_subset g dst pid final.mem hpr
            refine ⟨by simp [AccessibleAt, Accessible, htrd.1, GlobalShape.k17Agent, seqLaunch, Agent.rankOf], ?_⟩
            rcases htrd.2 with ⟨hregA, r, k, hoff, _, _, hrM, hkK⟩ | ⟨hregB, _⟩
            · have hsr : r / g.rows < g.w :=
                (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.shape, GlobalShape.M, Shape.M, Nat.mul_comm] using hrM)
              have hdivmod : r / g.rows * g.rows + r % g.rows = r := by rw [Nat.mul_comm]; exact Nat.div_add_mod r g.rows
              have hpEq : p = g.aCell dst.val (r / g.rows * g.rows + r % g.rows) k := by
                cases p; simp only [GlobalShape.aCell, Addr.mk.injEq] at htrd hregA hoff ⊢
                exact ⟨htrd.1, hregA, by rw [hdivmod]; exact hoff⟩
              rw [hpEq]
              exact not_inFlight_of_slicePublished hrun inv (hpub (r / g.rows) hsr)
                (g.aCell_mem_sliceCells dst.val (r / g.rows) (r % g.rows) k (Nat.mod_lt r g.posRows) hkK)
            · exact not_inFlight_nonA hrun inv (by dsimp only at hregB; rw [hregB]; decide)
          · obtain ⟨turn, _, htwr⟩ := seqGemmSegment_writes_subset g dst pid final.mem hpw
            exact ⟨by simp [AccessibleAt, Accessible, htwr.1, GlobalShape.k17Agent, seqLaunch, Agent.rankOf],
              not_inFlight_nonA hrun inv (by have hc := htwr.2.1; dsimp only at hc; rw [hc]; decide)⟩
      | waitingGather q hq hpc' _ _ _ =>
        rw [hpc'] at hpc; cases hpc
        have haccW : ((g.shape dst).waitEvent q).AccessibleBy (seqLaunch g w).symm (g.k17Agent dst pid) := by
          intro k p m hpm
          simp [Shape.waitEvent, Event.accesses] at hpm
          rw [hpm.2.1]; simp [AccessibleAt, Accessible, GlobalShape.k17Agent, seqLaunch, Agent.rankOf]
        have hnotInfW : ∀ k p m, (k, p, m) ∈ ((g.shape dst).waitEvent q).accesses → ¬ InFlight final.trace p := by
          intro k p m hpm
          simp [Shape.waitEvent, Event.accesses] at hpm
          rw [hpm.2.1]; exact not_inFlight_nonA hrun inv (by simp)
        have hrVal := inv.readyVal dst ⟨q, hq⟩
        by_cases hpubQ : g.SlicePublished dst ⟨q, hq⟩ final.history
        · apply hnostep
          have hread : final.toMachine.count? (seqLaunch g w).initialCount (.word (g.readyCell dst.val q)) = some g.value := by
            change (final.mem.cell (g.readyCell dst.val q)).readAs .nat = some g.value
            rw [hrVal, if_pos hpubQ]; rfl
          have hord : ¬ PendingFence final.toMachine ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ := by
            rintro (⟨_, _, _, _, _, _, _, _, _, _, _, h1, _⟩ | ⟨⟨_, _, h1⟩, _⟩) <;> simp [Shape.waitEvent] at h1
          exact ⟨_, step.fire hpc' (fun x hx => by simp at hx; subst hx; simp [Agent.within, GlobalShape.k17Agent, Agent.cta?])
            (.cons haccW hnotInfW hord (.wait _ _ _ _ _ g.value hread (by simp [Cmp.holds, GlobalShape.shape])) (.nil _))⟩
        · apply hbad
          refine ⟨(fun x hx => by simp at hx; subst hx; simp [Agent.within, GlobalShape.k17Agent, Agent.cta?]),
            [], _, [], final.toMachine, [], rfl, .nil _, haccW, hnotInfW, Or.inr ⟨.word (g.readyCell dst.val q), .eq, g.value, .shmem .acquire, 0, rfl, rfl, ?_, ?_⟩⟩
          · change (final.mem.cell (g.readyCell dst.val q)).readAs .nat = some 0
            rw [hrVal, if_neg hpubQ]; rfl
          · simp [Cmp.holds]; exact Nat.ne_of_lt g.valPos
    · have hneK17 : ∀ d p, a ≠ g.k17Agent d p := fun d p h => hk17 ⟨d, p, h⟩
      by_cases hidle : g.classifyAgent a = .idle
      · have hpcU := inv.nonK17PC a hneK17
        have hpp := inv.prodPC a; rw [hidle] at hpp
        rw [hpp] at hpcU; simp at hpcU; rw [hpcU] at hpc; cases hpc
      · -- Producer agent `a` faults in `final` → `a` also faults in `u`, contradicting `g.t07_no_fault`!
        have hpcU := inv.nonK17PC a hneK17
        rw [hpc] at hpcU
        obtain ⟨cu, hcu, hlift⟩ := Option.map_eq_some_iff.mp hpcU.symm
        apply huNoFault
        refine Or.inl ⟨a, cu, hcu, ?_, ?_⟩
        · -- If `u` had a step for `a`, `final` would have the exact same step for `a`!
          rintro ⟨uNext, hstU⟩
          apply hnostep
          cases hstU with
          | @segment _ pcu segU memU atPCU hcodeU hownU haccU hrunU =>
            rw [hcu] at atPCU; cases atPCU; cases hlift
            have hprogEq := prod_program_eq g w a hneK17 hidle
            have hnoop := prod_ready_is_noop (w := w) hneK17 hidle hcu (seqInv_prodPCOk inv a)
            have hsegS : ((seqLaunch g w).program a).segment (.prod pcu) = noopSegment a := by
              rw [hprogEq]; exact hnoop
            exact ⟨_, step.segment hpc hsegS.symm rfl (fun _ hp => by simp [noopSegment] at hp) rfl⟩
          | @fire _ hu tu ku finU vsU atPCU hownU fgU =>
            rw [hcu] at atPCU; cases atPCU; cases hlift
            cases fgU with
            | cons hacc0 havail0 hord0 f0 fg1 =>
              have htuNil : tu = [] := prod_waiting_tu_nil hneK17 hidle hcu (seqInv_prodPCOk inv a)
              subst htuNil; cases fg1
              obtain ⟨hpay0, hwev⟩ := prod_waiting_event_cases hneK17 hidle hcu (seqInv_prodPCOk inv a)
              have hordS : ¬ PendingFence final.toMachine hu := by
                rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨n, o', heq⟩, _⟩)
                · obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
                  exact inv.noFence x (List.mem_of_getElem? hx) _ _ hxe
                · rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1, hcw, _⟩
                  · rw [h1] at heq; cases heq
                  · rw [h1] at heq; cases heq
                  · rw [h1] at heq; cases heq; cases hcw
              have hfireS : ∃ mS pS vS, Fire (seqLaunch g w) final.toMachine hu mS pS vS := by
                cases f0 with
                | initiate _ tr0 hlen => exact ⟨_, _, _, .initiate _ tr0 hlen⟩
                | wait _ c0 cmp0 n0 m0 actual0 hread hholds =>
                  rcases hwev with ⟨_, h1, _⟩ | ⟨wq, _, _, _, h1, hneC⟩ | ⟨_, _, h1, _, _⟩
                  · cases h1
                  · cases h1
                    have hreadS : final.toMachine.count? (seqLaunch g w).initialCount (.word wq) = some actual0 := by
                      change (final.mem.cell wq).readAs .nat = some actual0
                      rw [inv.cellsNonC wq hneC]; exact hread
                    exact ⟨_, _, _, .wait _ (.word wq) cmp0 n0 m0 actual0 hreadS hholds⟩
                  · cases h1
                | bump _ b0 old0 hread =>
                  rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, wq, h1, hcw, hneC⟩
                  · cases h1
                  · cases h1
                  · cases h1
                    have hreadS : b0.op = .add → final.toMachine.count? (seqLaunch g w).initialCount b0.counter = some old0 := by
                      intro hop
                      have hu0 := hread hop
                      rw [hcw] at hu0 ⊢
                      change (final.mem.cell wq).readAs .nat = some old0
                      rw [inv.cellsNonC wq hneC]; exact hu0
                    exact ⟨_, _, _, .bump _ b0 old0 hreadS⟩
                | discardAdd _ _ _ _ _ _ => cases hpay0
                | _ =>
                  exfalso; rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1, _, _⟩ <;> cases h1
              obtain ⟨mS, pS, vS, hfs⟩ := hfireS
              exact ⟨_, step.fire hpc hownU (.cons hacc0 (fun k p m hpm => (inFlight_iff_of_inv inv p).not.mpr (havail0 k p m hpm))
                hordS hfs (.nil _))⟩
        · -- Blocked condition matches!
          cases cu with
          | ready _ => trivial
          | waiting hu tu ku =>
            cases hlift
            rintro ⟨hownU, preB, xB, postB, midB, vsB, heqB, hfgB, haccB, havailB, hwhyB⟩
            have htuNil : tu = [] := prod_waiting_tu_nil hneK17 hidle hcu (seqInv_prodPCOk inv a)
            subst htuNil
            cases preB with
            | cons _ _ => simp at heqB
            | nil =>
              simp only [List.nil_append, List.cons.injEq] at heqB
              obtain ⟨rfl, rfl⟩ := heqB
              cases hfgB
              obtain ⟨_, hwev⟩ := prod_waiting_event_cases hneK17 hidle hcu (seqInv_prodPCOk inv a)
              apply hbad
              refine ⟨hownU, [], hu, [], final.toMachine, [], rfl, .nil _, haccB,
                fun k p m hpm => (inFlight_iff_of_inv inv p).not.mpr (havailB k p m hpm), ?_⟩
              rcases hwhyB with hpf | ⟨c0, cmp0, n0, m0, act0, hdat, hev, hcntU, hnotH⟩
              · exfalso
                rcases hpf with ⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨n, o', heq⟩, _⟩
                · obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
                  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp (List.mem_of_getElem? hx)
                  have hm := inv.histEmb k hk
                  cases hx' : u.history[k]'hk with
                  | segment _ _ _ | delivered _ _ _ => simp [hx', Occurrence.event?] at hxe
                  | issued _ _ => rw [hx'] at hm hxe; exact inv.noFence _ (List.mem_of_getElem? hm) _ _ hxe
                · rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1, hcw, _⟩
                  · rw [h1] at heq; cases heq
                  · rw [h1] at heq; cases heq
                  · rw [h1] at heq; cases heq; cases hcw
              · refine Or.inr ⟨c0, cmp0, n0, m0, act0, hdat, hev, ?_, hnotH⟩
                rcases hwev with ⟨_, h1, _⟩ | ⟨wq, _, _, _, h1, hneC⟩ | ⟨_, _, h1, _, _⟩
                · rw [h1] at hev; cases hev
                · rw [h1] at hev; cases hev
                  change (final.mem.cell wq).readAs .nat = some act0
                  rw [inv.cellsNonC wq hneC]; exact hcntU
                · rw [h1] at hev; cases hev
  · -- Pending transfer `o` faults → matching `ou ∈ u.pending` faults in `u`!
    obtain ⟨ou, hou, hownEq, htrEq, _, _⟩ := forall₂_mem_left inv.pendRel ho
    obtain ⟨d0, sr0, _, _, htr0, _, _⟩ := inv.pendSpec o ho
    apply huNoFault
    refine Or.inr ⟨ou, hou, ?_⟩
    rcases hpf with hacc | ⟨k, p, m, hpm, hdead⟩ | ⟨b, hb, hop, _⟩ | ⟨b, p, hb, hcw, hmem⟩
    · exact Or.inl (by rw [← hownEq, ← htrEq]; exact hacc)
    · -- All accesses of `sliceTransfer` are in `.global _` (always live)!
      exfalso; apply hdead
      rw [htr0, complete_sliceTransfer_accesses] at hpm
      rcases hpm with ⟨_, hq, _⟩ | ⟨_, rfl, _⟩
      · rw [((g.sliceCells_mem_iff ..).mp hq).1]; trivial
      · trivial
    · rw [htr0, g.sliceTransfer_completion] at hb; cases Option.some.inj hb; cases hop
    · exact Or.inr (Or.inr (Or.inr ⟨b, p, htrEq ▸ hb, hcw, htrEq ▸ hmem⟩))

/-- **All-schedules correctness (`ImplementsAll`) of `seqLaunch`**:
every completed schedule of `seqLaunch g w` from any `InitData` state writes `expectedC aIn bIn`
to every in-bounds cell `C[dst][r, c]`. -/
theorem seq_implementsAll (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    ImplementsAll (seqLaunch g w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat), r < g.M → c < g.N →
        final.mem.cell (g.cCell dst.val r c) = g.expectedC aIn bIn dst.val r c) := by
  refine ⟨⟨seq_soundLaunch g w, seq_drf g w hinit order, seq_no_fault g w hinit⟩, ?_⟩
  intro sched final hrun hcomp dst r c hr hc
  obtain ⟨u, emb, inv⟩ := run_seqInv g w hinit hrun
  obtain ⟨pid, turn, i, j, hturn, hrEq, hcEq⟩ := g.tile_covers_coord dst hr hc
  have hpcNone := hcomp.1 (g.k17Agent dst pid)
  cases inv.k17Ctrl dst pid with
  | atGather _ _ hpc _ _ _ => rw [hpcNone] at hpc; cases hpc
  | waitingGather _ _ hpc _ _ _ => rw [hpcNone] at hpc; cases hpc
  | retired _ hC =>
    have hcell := hC turn hturn i j (hrEq ▸ hr) (hcEq ▸ hc)
    rw [hrEq, hcEq] at hcell
    exact hcell

/-- **All-schedules correctness (`ImplementsAll`) of `seqLaunch` against signed S7.1 `allGatherGemm`**. -/
theorem seq_implementsAll_spec (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    ImplementsAll (seqLaunch g w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        final.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) := by
  obtain ⟨hsafe, hpost⟩ := seq_implementsAll g w hinit order
  refine ⟨hsafe, fun sched final hrun hcomp dst r c hr hc => ?_⟩
  rw [← expectedC_eq_allGatherGemm g aIn bIn dst r c hr hc]
  exact hpost sched final hrun hcomp dst r c hr hc

/-! ### Section 6: `CanCompleteFromEveryPrefix` and `Completes` for `seqLaunch` -/

/-- Forward replay relation used to lift a `t07Launch` completion suffix (erasing K17 steps)
onto a reachable `seqLaunch` configuration `s`. -/
private structure ReplaySim (g : GlobalShape) (w : CellWrites) (aIn bIn : Nat → Nat → Nat → ℝ)
    (init : DistState) (s : Config SeqPC) (u : Config T07PC) : Prop where
  sReach : ∃ sched_s, Run (seqLaunch g w) ((seqLaunch g w).initial init) sched_s s
  uReach : ∃ sched_u, Run (g.t07Launch w) ((g.t07Launch w).initial init) sched_u u
  cellsNonC : ∀ p : Addr, p.region ≠ "C" → s.mem.cell p = u.mem.cell p
  nonK17PC : ∀ a, (∀ dst pid, a ≠ g.k17Agent dst pid) → s.pc a = (u.pc a).map liftCursor
  pendRel : List.Forall₂
    (fun os ou => os.owner = ou.owner ∧ os.transfer = ou.transfer ∧ os.values = ou.values)
    s.pending u.pending
  uK17Wait : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas) h t k,
    u.pc (g.k17Agent dst pid) = some (.waiting h t k) →
    t = [] ∧ ∃ q, h.event = (g.shape dst).waitEvent q
  prodPC : ∀ a, ProdPCOk g u a

private theorem forall₂_countP_transfer {xs ys : List Outstanding} {R : Outstanding → Outstanding → Prop}
    (hrel : List.Forall₂ R xs ys) (hR : ∀ x y, R x y → x.transfer = y.transfer) (tr : Transfer) :
    xs.countP (fun o => decide (o.transfer = tr)) = ys.countP (fun o => decide (o.transfer = tr)) := by
  induction hrel with
  | nil => rfl
  | cons h _ ih => simp only [List.countP_cons, hR _ _ h, ih]

private theorem replaySim_pendingCountEq {g : GlobalShape} {w : CellWrites} {aIn bIn init s u}
    (hsim : ReplaySim g w aIn bIn init s u) (tr : Transfer) :
    tr.pending s.trace = tr.pending u.trace := by
  obtain ⟨_, hrs⟩ := hsim.sReach
  obtain ⟨_, hru⟩ := hsim.uReach
  have hs := pending_trace_eq_countP hrs tr (by simp [Launch.initial, Machine.trace])
  have hu := pending_trace_eq_countP hru tr (by simp [Launch.initial, Machine.trace])
  have hp := forall₂_countP_transfer hsim.pendRel (fun _ _ h => h.2.1) tr
  unfold Transfer.pending; omega

private theorem replaySim_inFlightIff {g : GlobalShape} {w : CellWrites} {aIn bIn init s u}
    (hsim : ReplaySim g w aIn bIn init s u) (p : Addr) : InFlight s.trace p ↔ InFlight u.trace p := by
  unfold InFlight
  constructor
  · rintro ⟨tr, hpos, hmem⟩; exact ⟨tr, by rw [← replaySim_pendingCountEq hsim tr]; exact hpos, hmem⟩
  · rintro ⟨tr, hpos, hmem⟩; exact ⟨tr, by rw [replaySim_pendingCountEq hsim tr]; exact hpos, hmem⟩

private theorem replaySim_of_seqInv {g : GlobalShape} {w : CellWrites} {aIn bIn init sched s u emb}
    (hrun : Run (seqLaunch g w) ((seqLaunch g w).initial init) sched s)
    (inv : SeqInv g w aIn bIn init s u emb) : ReplaySim g w aIn bIn init s u where
  sReach := ⟨sched, hrun⟩
  uReach := inv.uReach
  cellsNonC := inv.cellsNonC
  nonK17PC := inv.nonK17PC
  pendRel := inv.pendRel.imp fun _ _ h => ⟨h.1, h.2.1, h.2.2.1⟩
  uK17Wait := fun dst pid _ _ _ h => by rw [inv.uK17Start dst pid] at h; cases h
  prodPC := seqInv_prodPCOk inv

private theorem replaySim_step {g : GlobalShape} {w : CellWrites} {aIn bIn init}
    (hinit : g.InitData aIn bIn init) {s : Config SeqPC} {u u' : Config T07PC} {c : Choice}
    (hsim : ReplaySim g w aIn bIn init s u) (hst : step (g.t07Launch w) u c u') :
    ∃ cs s', Run (seqLaunch g w) s cs s' ∧ ReplaySim g w aIn bIn init s' u' := by
  obtain ⟨sched_s, hrs⟩ := hsim.sReach
  obtain ⟨sched_u, hru⟩ := hsim.uReach
  have huReach' : ∃ cs, Run (g.t07Launch w) ((g.t07Launch w).initial init) cs u' :=
    ⟨_, catRun hru (.cons hst (.nil _))⟩
  obtain ⟨u_inv, emb_inv, inv_s⟩ := run_seqInv g w hinit hrs
  cases hst with
  | @segment a pc seg mem atPC hcode hown hacc hrun =>
    subst hcode
    by_cases hk17 : ∃ dst pid, a = g.k17Agent dst pid
    · obtain ⟨dst, pid, rfl⟩ := hk17
      -- K17 step in `t07Launch`: writes ONLY `"C"` cells, leaves all non-`"C"` cells, producer PCs,
      -- pending transfers, and trace `InFlight` unchanged! So `s` does 0 steps!
      have hmemNonC : ∀ p : Addr, p.region ≠ "C" → mem.cell p = u.mem.cell p := by
        intro p hp
        have hfs := (g.t07_soundLaunch w).footprints (g.k17Agent dst pid) pc
        apply hfs.frame u.mem mem hrun p
        intro hpw
        simp only [GlobalShape.t07Launch, g.classify_k17] at hpw
        cases pc with
        | k17Start =>
          have h0 := (k17StartSeg_footprint g dst pid u.mem).2
          change p ∈ (k17StartSeg g dst pid).writes u.mem at hpw
          rw [h0] at hpw; exact hpw
        | k17Wait turn q ret =>
          dsimp only [GlobalShape.k17Program] at hpw
          by_cases hg : g.k17WaitGuard dst pid.val turn q ret (u.mem.view (g.k17Agent dst pid))
          · rw [if_pos hg] at hpw
            have hretEq : ret = some (.of .nat g.value) := hg.2.2.1
            subst hretEq
            by_cases hqLt : q < (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)
            · obtain ⟨cut, hprep, _, hempty, _, _⟩ :=
                (g.shape dst).prepare_next_wait (a := g.k17Agent dst pid) rfl rfl (u.mem.view (g.k17Agent dst pid))
                  pid.val turn q pid.isLt hg.1 hqLt hg.2.2.2
              have hpl : prepareLocal ((g.shape dst).k17Args (g.k17Agent dst pid))
                  ((g.shape dst).resumedCursor pid.val turn q) u.mem = some cut := by
                simp only [prepareLocal, Shape.k17Args, GlobalShape.k17Agent, Agent.cta?, Option.isSome_some,
                  guard, ite_true, bind]
                exact hprep
              change p ∈ ((agentProgramLocal ((g.shape dst).k17Args (g.k17Agent dst pid))).segment
                ((g.shape dst).resumedCursor pid.val turn q)).writes u.mem at hpw
              cases hed : enterDist ((g.shape dst).k17Args (g.k17Agent dst pid))
                  ((g.shape dst).resumedCursor pid.val turn q) u.mem with
              | none => simp only [agentProgramLocal, hpl, hed, bind] at hpw; cases hpw
              | some st' =>
                simp only [agentProgramLocal, hpl, hed, bind, Segment.ofStmts] at hpw
                obtain ⟨⟨_, _⟩, hmem', _⟩ := hpw
                simp only [Shape.k17Args] at hmem'
                have he := hempty (st'.view (g.k17Agent dst pid))
                have h2 : (stmtsFoot cut.evaluated.code (st'.view (g.k17Agent dst pid))).2 = ∅ := by rw [he]
                rw [h2] at hmem'; cases hmem'
            · have hqEq : q = (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn) := by have := hg.2.1; omega
              subst hqEq
              have hwr := (k17TurnSeg_footprint g dst pid turn u.mem).2 p (by unfold k17TurnSeg GlobalShape.k17Program; dsimp only; rw [if_pos hg]; exact hpw)
              exact hp hwr.2.1
          · rw [if_neg hg] at hpw; cases hpw
        | _ => simp [GlobalShape.k17Program, failSegment] at hpw
      refine ⟨[], s, .nil _, ?_⟩
      refine
        { sReach := hsim.sReach
          uReach := huReach'
          cellsNonC := fun p hp => (hsim.cellsNonC p hp).trans (hmemNonC p hp).symm
          nonK17PC := fun b hne => by
            dsimp only; rw [Function.update_of_ne (hne dst pid)]; exact hsim.nonK17PC b hne
          pendRel := hsim.pendRel
          uK17Wait := fun d' p' h' t' k' hpc' => by
            by_cases heq : g.k17Agent d' p' = g.k17Agent dst pid
            · have hEqPair : d' = dst ∧ p' = pid := by
                have hd : d'.val = dst.val := by have := congrArg Agent.rankOf heq; simpa [GlobalShape.k17Agent] using this
                have hp : p'.val = pid.val := by
                  have := congrArg (fun x => match x with | .cta c => c.pid.head? | _ => none) heq
                  simpa [GlobalShape.k17Agent] using this
                exact ⟨Fin.ext hd, Fin.ext hp⟩
              obtain ⟨rfl, rfl⟩ := hEqPair
              change Function.update u.pc (g.k17Agent d' p') _ (g.k17Agent d' p') = _ at hpc'
              rw [Function.update_self] at hpc'
              simp only [GlobalShape.t07Launch, g.classify_k17] at hpc'
              cases pc with
              | k17Start =>
                dsimp only [GlobalShape.k17Program] at hpc'
                split_ifs at hpc' <;> simp [Next.cursor] at hpc'
                obtain ⟨rfl, rfl, _⟩ := hpc'; exact ⟨rfl, _, rfl⟩
              | k17Wait turn q ret =>
                dsimp only [GlobalShape.k17Program] at hpc'
                split_ifs at hpc' <;> simp [Next.cursor] at hpc'
                all_goals (obtain ⟨rfl, rfl, _⟩ := hpc'; exact ⟨rfl, _, rfl⟩)
              | _ => simp [GlobalShape.k17Program, Next.cursor] at hpc'
            · change Function.update u.pc (g.k17Agent dst pid) _ (g.k17Agent d' p') = _ at hpc'
              rw [Function.update_of_ne heq] at hpc'
              exact hsim.uK17Wait d' p' h' t' k' hpc'
          prodPC := fun b => by
            have hpp := hsim.prodPC b
            unfold ProdPCOk at hpp ⊢
            by_cases hba : b = g.k17Agent dst pid
            · subst hba; rw [g.classify_k17]; trivial
            · cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp
              all_goals first | trivial | (dsimp only; rw [Function.update_of_ne hba]; exact hpp) }
    · have hneK17 : ∀ d p, a ≠ g.k17Agent d p := fun d p h => hk17 ⟨d, p, h⟩
      by_cases hidle : g.classifyAgent a = .idle
      · have hpp := hsim.prodPC a; unfold ProdPCOk at hpp; rw [hidle] at hpp; rw [hpp] at atPC; cases atPC
      · have hpcS : s.pc a = some (.ready (.prod pc)) := by rw [hsim.nonK17PC a hneK17, atPC]; rfl
        have hprogEq := prod_program_eq g w a hneK17 hidle
        have hnoop := prod_ready_is_noop (w := w) hneK17 hidle atPC (hsim.prodPC a)
        rw [hnoop] at hrun; have hmemEq : mem = u.mem := (Option.some.inj hrun).symm; subst hmemEq
        have hnxtIndep := prod_next_mem_indep g w a hneK17 hidle pc s.mem u.mem
        have hsegS : ((seqLaunch g w).program a).segment (.prod pc) = noopSegment a := by rw [hprogEq]; exact hnoop
        let s' : Config SeqPC :=
          { s with
            history := s.history ++ [.segment a ∅ ∅]
            pc := Function.update s.pc a (((seqLaunch g w).program a).next (.prod pc) s.mem).cursor }
        have hstS : step (seqLaunch g w) s (.agent a) s' :=
          step.segment hpcS hsegS.symm rfl (fun _ hp => by simp [noopSegment] at hp) rfl
        refine ⟨[.agent a], s', .cons hstS (.nil _), ?_⟩
        refine
          { sReach := ⟨_, catRun hrs (.cons hstS (.nil _))⟩
            uReach := huReach'
            cellsNonC := hsim.cellsNonC
            nonK17PC := fun b hne => by
              by_cases hba : b = a
              · subst hba; dsimp only [s']; rw [Function.update_self, Function.update_self, hprogEq]
                change (liftNext (((g.t07Launch w).program b).next pc s.mem)).cursor = _
                rw [liftCursor_next, hnxtIndep]
              · dsimp only [s']; rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hsim.nonK17PC b hne
            pendRel := hsim.pendRel
            uK17Wait := fun d' p' h' t' k' hpc' => by
              dsimp only at hpc'; rw [Function.update_of_ne (Ne.symm (hneK17 d' p'))] at hpc'
              exact hsim.uK17Wait d' p' h' t' k' hpc'
            prodPC := fun b => by
              by_cases hba : b = a
              · subst hba
                have hpp := hsim.prodPC b; unfold ProdPCOk at hpp ⊢
                cases hcls' : g.classifyAgent b with
                | idle => exact False.elim (hidle hcls')
                | k17 d0 p0 => exact False.elim (hneK17 d0 p0 (classifyAgent_eq_k17 hcls'))
                | k18 src' i' =>
                  rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                  rcases hpp with rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.k18Program, Next.cursor, GlobalShape.k18Dst]
                | intra src' dst' _ _ =>
                  rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                  rcases hpp with rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.intraProgram, Next.cursor]
                | relayWait src' dst' _ _ =>
                  rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                  rcases hpp with rfl | rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.relayWaitProgram, Next.cursor]
                | relayPut src' dst' _ _ =>
                  rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                  rcases hpp with rfl | rfl | rfl <;>
                    simp [GlobalShape.t07Launch, hcls', GlobalShape.relayPutProgram, Next.cursor]
              · have hpp := hsim.prodPC b; unfold ProdPCOk at hpp ⊢
                cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp
                all_goals first | trivial | (dsimp only; rw [Function.update_of_ne hba]; exact hpp) }
  | @fire a hu tu ku finU vsU atPC hown fgU =>
    by_cases hk17 : ∃ dst pid, a = g.k17Agent dst pid
    · obtain ⟨dst, pid, rfl⟩ := hk17
      -- K17 wait fire in `t07Launch`: read-only wait, changes neither memory, nor pending, nor producer PCs, nor `pendingCountEq`!
      obtain ⟨rfl, q0, hwait0⟩ := hsim.uK17Wait dst pid hu tu ku atPC
      cases fgU with
      | cons _ _ _ f0 fg1 =>
        cases fg1
        cases f0 with
        | wait _ _ _ _ _ _ _ _ =>
          refine ⟨[], s, .nil _, ?_⟩
          exact
            { sReach := hsim.sReach
              uReach := huReach'
              cellsNonC := hsim.cellsNonC
              nonK17PC := fun b hne => by dsimp only; rw [Function.update_of_ne (hne dst pid)]; exact hsim.nonK17PC b hne
              pendRel := hsim.pendRel
              uK17Wait := fun d' p' h' t' k' hpc' => by
                by_cases heq : g.k17Agent d' p' = g.k17Agent dst pid
                · rw [heq] at hpc'; simp at hpc'
                · dsimp only at hpc'; rw [Function.update_of_ne heq] at hpc'
                  exact hsim.uK17Wait d' p' h' t' k' hpc'
              prodPC := fun b => by
                have hpp := hsim.prodPC b; unfold ProdPCOk at hpp ⊢
                by_cases hba : b = g.k17Agent dst pid
                · subst hba; rw [g.classify_k17]; trivial
                · cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp
                  all_goals first | trivial | (dsimp only; rw [Function.update_of_ne hba]; exact hpp) }
        | _ => simp [Shape.waitEvent] at hwait0
    · have hneK17 : ∀ d p, a ≠ g.k17Agent d p := fun d p h => hk17 ⟨d, p, h⟩
      by_cases hidle : g.classifyAgent a = .idle
      · have hpp := hsim.prodPC a; unfold ProdPCOk at hpp; rw [hidle] at hpp; rw [hpp] at atPC; cases atPC
      · have hpcS : s.pc a = some (.waiting hu tu (fun vs => .prod (ku vs))) := by
          rw [hsim.nonK17PC a hneK17, atPC]; rfl
        cases fgU with
        | @cons _ _ mU pU vU _ _ _ hacc0 havail0 hord0 f0 fg1 =>
          have htuNil : tu = [] := prod_waiting_tu_nil hneK17 hidle atPC (hsim.prodPC a)
          subst htuNil; cases fg1
          obtain ⟨hpay0, hwev⟩ := prod_waiting_event_cases hneK17 hidle atPC (hsim.prodPC a)
          have hordS : ¬ PendingFence s.toMachine hu := by
            rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨n, o', heq⟩, _⟩)
            · obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
              exact inv_s.noFence x (List.mem_of_getElem? hx) _ _ hxe
            · rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1, hcw, _⟩
              · rw [h1] at heq; cases heq
              · rw [h1] at heq; cases heq
              · rw [h1] at heq; cases heq; cases hcw
          -- Construct matching `Fire` in `seqLaunch`!
          have hfireS : ∃ mS pS, Fire (seqLaunch g w) s.toMachine hu mS pS vU ∧
              (∀ p : Addr, p.region ≠ "C" → mS.cell p = mU.cell p) ∧
              List.Forall₂ (fun os ou => os.owner = ou.owner ∧ os.transfer = ou.transfer ∧ os.values = ou.values) pS pU := by
            cases f0 with
            | initiate _ tr0 hlen =>
              rcases hwev with ⟨_, h1, hsrcNonC⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1, _, _⟩
              · cases h1
                have hmapEq : tr0.src.map s.mem.cell = tr0.src.map u.mem.cell :=
                  List.map_congr_left fun p hp => hsim.cellsNonC p (hsrcNonC p hp)
                exact ⟨s.mem, _, .initiate _ tr0 hlen, hsim.cellsNonC,
                  List.Forall₂.cons ⟨rfl, rfl, by simp [hmapEq]⟩ hsim.pendRel⟩
              · cases h1
              · cases h1
            | wait _ c0 cmp0 n0 m0 act0 hread hholds =>
              rcases hwev with ⟨_, h1, _⟩ | ⟨wq, _, _, _, h1, hneC⟩ | ⟨_, _, h1, _, _⟩
              · cases h1
              · cases h1
                have hreadS : s.toMachine.count? (seqLaunch g w).initialCount (.word wq) = some act0 := by
                  change (s.mem.cell wq).readAs .nat = some act0
                  rw [hsim.cellsNonC wq hneC]; exact hread
                exact ⟨s.mem, s.pending, .wait _ (.word wq) cmp0 n0 m0 act0 hreadS hholds, hsim.cellsNonC, hsim.pendRel⟩
              · cases h1
            | bump _ b0 old0 hread =>
              rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, wq, h1, hcw, hneC⟩
              · cases h1
              · cases h1
              · cases h1
                have hreadS : b0.op = .add → s.toMachine.count? (seqLaunch g w).initialCount b0.counter = some old0 := by
                  intro hop
                  have hu0 := hread hop
                  rw [hcw] at hu0 ⊢
                  change (s.mem.cell wq).readAs .nat = some old0
                  rw [hsim.cellsNonC wq hneC]; exact hu0
                refine ⟨bumpMem w s.mem b0 old0, s.pending, .bump _ b0 old0 hreadS, ?_, hsim.pendRel⟩
                intro p hp
                change (bumpMem w s.mem b0 old0).cell p = (bumpMem w u.mem b0 old0).cell p
                unfold bumpMem; simp only [hcw]
                by_cases hpeq : p = wq
                · subst hpeq; rw [w.read_same, w.read_same]
                · rw [w.read_other _ _ _ _ hpeq, w.read_other _ _ _ _ hpeq]; exact hsim.cellsNonC p hp
            | discardAdd _ _ _ _ _ _ => cases hpay0
            | _ =>
              exfalso; rcases hwev with ⟨_, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1, _, _⟩ <;> cases h1
          obtain ⟨mS, pS, hfs, hcells', hpend'⟩ := hfireS
          let s' : Config SeqPC :=
            { mem := mS
              history := s.history ++ [.issued a hu]
              pending := pS
              pc := Function.update s.pc a (some (.ready (.prod (ku [vU])))) }
          have hstS : step (seqLaunch g w) s (.agent a) s' :=
            step.fire hpcS hown (.cons hacc0 (fun k p m hpm => (replaySim_inFlightIff hsim p).not.mpr (havail0 k p m hpm)) hordS hfs (.nil _))
          refine ⟨[.agent a], s', .cons hstS (.nil _), ?_⟩
          refine
            { sReach := ⟨_, catRun hrs (.cons hstS (.nil _))⟩
              uReach := huReach'
              cellsNonC := hcells'
              nonK17PC := fun b hne => by
                by_cases hba : b = a
                · subst hba; simp [s', Function.update_self, liftCursor]
                · simp [s', Function.update_of_ne hba]; exact hsim.nonK17PC b hne
              pendRel := hpend'
              uK17Wait := fun d' p' h' t' k' hpc' => by
                dsimp only at hpc'; rw [Function.update_of_ne (Ne.symm (hneK17 d' p'))] at hpc'
                exact hsim.uK17Wait d' p' h' t' k' hpc'
              prodPC := fun b => by
                by_cases hba : b = a
                · subst hba
                  have hpp := hsim.prodPC b; unfold ProdPCOk at hpp ⊢
                  cases hcls' : g.classifyAgent b with
                  | idle => exact False.elim (hidle hcls')
                  | k17 d0 p0 => exact False.elim (hneK17 d0 p0 (classifyAgent_eq_k17 hcls'))
                  | k18 src' i' =>
                    rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                    rw [hpp.2]; right; right; left; rfl
                  | intra src' dst' _ _ =>
                    rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                    rw [hpp.2]; right; right; left; rfl
                  | relayWait src' dst' _ _ =>
                    rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                    rcases hpp with ⟨_, hkeq⟩ | ⟨_, hkeq⟩ <;> rw [hkeq]
                    · right; right; left; rfl
                    · simp
                  | relayPut src' dst' _ _ =>
                    rw [hcls', atPC] at hpp; simp at hpp; dsimp only; rw [Function.update_self]
                    rcases hpp with ⟨_, hkeq⟩ | ⟨_, hkeq⟩ <;> rw [hkeq]
                    · right; right; left; rfl
                    · simp
                · have hpp := hsim.prodPC b; unfold ProdPCOk at hpp ⊢
                  cases hcls' : g.classifyAgent b <;> rw [hcls'] at hpp
                  all_goals first | trivial | (dsimp only; rw [Function.update_of_ne hba]; exact hpp) }
  | @deliver preU postU ou b old hpendU hbound hcnt hord hdisj hacc hfree =>
    have hsplit : ∀ {R : Outstanding → Outstanding → Prop} {xs ys : List Outstanding}
        {q1 q2 : List Outstanding} {y : Outstanding},
        List.Forall₂ R xs ys → ys = q1 ++ y :: q2 →
        ∃ p1 x p2, xs = p1 ++ x :: p2 ∧ List.Forall₂ R p1 q1 ∧ R x y ∧ List.Forall₂ R p2 q2 := by
      intro R xs ys q1
      induction q1 generalizing xs ys with
      | nil =>
        intro q2 y hrel heq; subst heq
        cases hrel with | cons hxy hrest => exact ⟨[], _, _, rfl, .nil, hxy, hrest⟩
      | cons hd tl ih =>
        intro q2 y hrel heq; subst heq
        cases hrel with
        | cons hhd hrest =>
          obtain ⟨p1, x, p2, hxs, hp1, hxy, hp2⟩ := ih hrest rfl
          exact ⟨_ :: p1, x, p2, by rw [hxs]; rfl, .cons hhd hp1, hxy, hp2⟩
    obtain ⟨preS, os, postS, hpendS, hpreRel, ⟨hownEq, htrEq, hvalEq⟩, hpostRel⟩ :=
      hsplit hsim.pendRel hpendU
    obtain ⟨d0, sr0, _, _, htr0, hval0, _⟩ := inv_s.pendSpec os (by rw [hpendS]; simp)
    have hrelRest := forall₂_append hpreRel hpostRel
    let s' : Config SeqPC :=
      { mem := deliverMemory w s.toMachine os b old
        pending := preS ++ postS
        history := s.history ++ [.delivered os.owner os.transfer os.start]
        pc := s.pc }
    have hstS : step (seqLaunch g w) s (.delivery os.start) s' := by
      refine step.deliver hpendS (htrEq.symm ▸ hbound)
        (fun hop => by
          have hb0 := htrEq.symm ▸ hbound
          rw [htr0, g.sliceTransfer_completion] at hb0; cases Option.some.inj hb0; cases hop)
        (fun prior _ hfb => by
          obtain ⟨_, _, ⟨caller, idx, m', _, _, _, _, hfi⟩, _⟩ := hfb
          obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hfi
          exact inv_s.noFence x (List.mem_of_getElem? hx) _ _ hxe)
        (htrEq.symm ▸ hdisj) (hownEq.symm ▸ htrEq.symm ▸ hacc) ?_
      intro k p m hpm otherS hothS
      obtain ⟨otherU, hothU, _, hotTr, _⟩ := forall₂_mem_left hrelRest hothS
      rw [hotTr]
      exact hfree k p m (htrEq.symm ▸ hpm) otherU hothU
    refine ⟨[.delivery os.start], s', .cons hstS (.nil _), ?_⟩
    refine
      { sReach := ⟨_, catRun hrs (.cons hstS (.nil _))⟩
        uReach := huReach'
        cellsNonC := deliverMemory_nonC_agree w s.toMachine u.toMachine os ou b old htrEq hvalEq
          (by rw [hval0]; rfl) hsim.cellsNonC
        nonK17PC := hsim.nonK17PC
        pendRel := hrelRest
        uK17Wait := hsim.uK17Wait
        prodPC := hsim.prodPC }

/-- **Every reachable finite prefix of `seqLaunch` admits a finite continuation to completion**
(`CanCompleteFromEveryPrefix`):
1. Project `s` to `u` of `g.t07Launch w` and extend `u` to completion via `g.t07_canCompleteFromEveryPrefix`.
2. Replay the non-K17 steps of that continuation on `s` to drain all producers and pending transfers
   (leaving every `SlicePublished dst src` true!).
3. Step every K17 consumer CTA through its remaining `.gather q` waits (`0 .. g.w - 1`) and
   execute `seqGemmSegment` to reach `Complete`. -/
theorem seq_canCompleteFromEveryPrefix (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {init : DistState} (hinit : g.InitData aIn bIn init) :
    CanCompleteFromEveryPrefix (seqLaunch g w) init := by
  intro sched s hrun0
  obtain ⟨u, emb, inv0⟩ := run_seqInv g w hinit hrun0
  obtain ⟨sched_u, hru0⟩ := inv0.uReach
  obtain ⟨cs_u, u_done, hru_done, hcomp_u⟩ := g.t07_canCompleteFromEveryPrefix w hinit sched_u u hru0
  -- Replay `hru_done` on `s`!
  have hreplay : ∀ {u1 u2 : Config T07PC} {cs : Schedule} {s1 : Config SeqPC},
      Run (g.t07Launch w) u1 cs u2 → ReplaySim g w aIn bIn init s1 u1 →
      ∃ csS s2, Run (seqLaunch g w) s1 csS s2 ∧ ReplaySim g w aIn bIn init s2 u2 := by
    intro u1 u2 cs s1 hr
    induction hr generalizing s1 with
    | nil _ => intro hsim; exact ⟨[], s1, .nil _, hsim⟩
    | cons st _ ih =>
      intro hsim
      obtain ⟨cs1, s1', hr1, hsim1⟩ := replaySim_step hinit hsim st
      obtain ⟨cs2, s2, hr2, hsim2⟩ := ih hsim1
      exact ⟨cs1 ++ cs2, s2, catRun hr1 hr2, hsim2⟩
  obtain ⟨cs_mid, s_mid, hr_mid, hsim_mid⟩ := hreplay hru_done (replaySim_of_seqInv hrun0 inv0)
  obtain ⟨u_mid, emb_mid, inv_mid⟩ := run_seqInv g w hinit (catRun hrun0 hr_mid)
  -- In `s_mid`: every non-K17 agent has `pc = none`, `s_mid.pending = []`, and every slice is published!
  have hpendNil : s_mid.pending = [] := by
    cases hp : s_mid.pending with
    | nil => rfl
    | cons o rest =>
      obtain ⟨ou, hou, _, htrEq, _⟩ := forall₂_mem_left hsim_mid.pendRel (hp ▸ List.mem_cons_self ..)
      obtain ⟨d0, sr0, _, _, htr0, _, _⟩ := inv_mid.pendSpec o (hp ▸ List.mem_cons_self ..)
      have hnone := hcomp_u.2 ou hou
      rw [← htrEq, htr0, g.sliceTransfer_completion] at hnone; cases hnone
  have hnonK17None : ∀ a, (∀ dst pid, a ≠ g.k17Agent dst pid) → s_mid.pc a = none := by
    intro a hne; rw [hsim_mid.nonK17PC a hne, hcomp_u.1 a]; rfl
  have hallPub : ∀ (dst src : Fin g.w), g.SlicePublished dst src s_mid.history := by
    intro dst src
    by_cases heq : src = dst
    · exact Or.inl heq
    · right
      have hswNe : ∀ d p, g.sliceWriter dst src ≠ g.k17Agent d p := fun d p =>
        sliceWriter_ne_k17 dst src heq d p
      have hpcSNone : s_mid.pc (g.sliceWriter dst src) = none := hnonK17None _ hswNe
      have hpcUNone : u_mid.pc (g.sliceWriter dst src) = none := by
        have h := inv_mid.nonK17PC (g.sliceWriter dst src) hswNe
        rw [hpcSNone] at h; cases hu : u_mid.pc (g.sliceWriter dst src) <;> simp [hu] at h; rfl
      have hw := (inv_mid.writerIff dst src heq).mp (Or.inr (Or.inr (Or.inr hpcUNone)))
      rcases hw with hd | ⟨o, ho, _⟩
      · exact hd
      · rw [hpendNil] at ho; cases ho
  -- Now finish every K17 CTA `(dst, pid)` one by one!
  have hstepK17Wait : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas) (q : Nat) (hq : q < g.w)
      (s1 : Config SeqPC) (sched1 : Schedule),
      Run (seqLaunch g w) ((seqLaunch g w).initial init) sched1 s1 →
      s1.pending = [] →
      (∀ d sr : Fin g.w, g.SlicePublished d sr s1.history) →
      s1.pc (g.k17Agent dst pid) = some (.waiting ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ [] (fun _ => .gather (q + 1))) →
      ∃ s2, step (seqLaunch g w) s1 (.agent (g.k17Agent dst pid)) s2 ∧
        s2.pc (g.k17Agent dst pid) = some (.ready (.gather (q + 1))) ∧
        s2.pending = [] ∧ (∀ d sr : Fin g.w, g.SlicePublished d sr s2.history) ∧
        (∀ a, a ≠ g.k17Agent dst pid → s2.pc a = s1.pc a) := by
    intro dst pid q hq s1 sched1 hr1 hp1 hpub1 hpc1
    obtain ⟨_, _, inv1⟩ := run_seqInv g w hinit hr1
    have haccW : ((g.shape dst).waitEvent q).AccessibleBy (seqLaunch g w).symm (g.k17Agent dst pid) := by
      intro k p m hpm; simp [Shape.waitEvent, Event.accesses] at hpm; rw [hpm.2.1]
      simp [AccessibleAt, Accessible, GlobalShape.k17Agent, seqLaunch, Agent.rankOf]
    have hnotInf : ∀ k p m, (k, p, m) ∈ ((g.shape dst).waitEvent q).accesses → ¬ InFlight s1.trace p := by
      intro k p m hpm; simp [Shape.waitEvent, Event.accesses] at hpm; rw [hpm.2.1]
      exact not_inFlight_nonA hr1 inv1 (by simp)
    have hord : ¬ PendingFence s1.toMachine ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ := by
      rintro (⟨_, _, _, _, _, _, _, _, _, _, _, h1, _⟩ | ⟨⟨_, _, h1⟩, _⟩) <;> simp [Shape.waitEvent] at h1
    have hread : s1.toMachine.count? (seqLaunch g w).initialCount (.word (g.readyCell dst.val q)) = some g.value := by
      change (s1.mem.cell (g.readyCell dst.val q)).readAs .nat = some g.value
      rw [inv1.readyVal dst ⟨q, hq⟩, if_pos (hpub1 dst ⟨q, hq⟩)]; rfl
    let s2 : Config SeqPC :=
      { mem := s1.mem
        history := s1.history ++ [.issued (g.k17Agent dst pid) ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩]
        pending := s1.pending
        pc := Function.update s1.pc (g.k17Agent dst pid) (some (.ready (.gather (q + 1)))) }
    exact ⟨s2, step.fire hpc1 (fun x hx => by simp at hx; subst hx; simp [Agent.within, GlobalShape.k17Agent, Agent.cta?])
      (.cons haccW hnotInf hord (.wait _ _ _ _ _ g.value hread (by simp [Cmp.holds, GlobalShape.shape])) (.nil _)),
      by simp [s2, Function.update_self], hp1, fun d sr => slicePublished_append (hpub1 d sr),
      fun a hne => by simp [s2, Function.update_of_ne hne]⟩
  have hstepK17Gather : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas) (rem : Nat) (q : Nat) (hq : q ≤ g.w),
      g.w - q = rem →
      ∀ (s1 : Config SeqPC) (sched1 : Schedule),
      Run (seqLaunch g w) ((seqLaunch g w).initial init) sched1 s1 →
      s1.pending = [] →
      (∀ d sr : Fin g.w, g.SlicePublished d sr s1.history) →
      s1.pc (g.k17Agent dst pid) = some (.ready (.gather q)) →
      ∃ cs1 s2, Run (seqLaunch g w) s1 cs1 s2 ∧ s2.pc (g.k17Agent dst pid) = none ∧
        s2.pending = [] ∧ (∀ d sr : Fin g.w, g.SlicePublished d sr s2.history) ∧
        (∀ a, a ≠ g.k17Agent dst pid → s2.pc a = s1.pc a) := by
    intro dst pid rem
    induction rem with
    | zero =>
      intro q hq hsub s1 sched1 hr1 hp1 hpub1 hpc1
      have hqEq : q = g.w := by omega
      subst hqEq
      obtain ⟨_, _, inv1⟩ := run_seqInv g w hinit hr1
      cases hctrl : inv1.k17Ctrl dst pid with
      | waitingGather _ _ hpc' _ _ _ => rw [hpc'] at hpc1; cases hpc1
      | retired hpc' _ => rw [hpc'] at hpc1; cases hpc1
      | atGather _ _ _ hloc _ _ =>
        have hsegEq : ((seqLaunch g w).program (g.k17Agent dst pid)).segment (.gather g.w) = seqGemmSegment g dst pid := by
          simp [seqLaunch, g.classify_k17, seqK17Program]
        have hA : ∀ r < g.M, ∀ k < g.K,
            s1.mem.cell (g.aCell dst.val r k) = MemCell.of .fp16 (some (aIn (r / g.rows) (r % g.rows) k)) := by
          intro r hr k hk
          have hsr : r / g.rows < g.w :=
            (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)
          have hdivmod : r / g.rows * g.rows + r % g.rows = r := by rw [Nat.mul_comm]; exact Nat.div_add_mod r g.rows
          simpa [hdivmod] using inv1.sliceData dst ⟨r / g.rows, hsr⟩ (hpub1 dst ⟨r / g.rows, hsr⟩) (r % g.rows) (Nat.mod_lt r g.posRows) k hk
        have hgd : g.k17StartGuard dst pid.val (s1.mem.view (g.k17Agent dst pid)) :=
          (k17StartGuard_of_sameLocal hloc).mp (hinit.k17Init dst pid)
        obtain ⟨mem', hrun', _, _⟩ := seqGemmSegment_exec g dst pid hgd hA (inv1.localB dst)
        have haccG : ∀ p ∈ (seqGemmSegment g dst pid).reads s1.mem ∪ (seqGemmSegment g dst pid).writes s1.mem,
            AccessibleAt (seqLaunch g w).symm (g.k17Agent dst pid) p ∧ ¬ InFlight s1.trace p := by
          intro p hp
          have hnoInf : ¬ InFlight s1.trace p := fun hinf => by
            obtain ⟨o, ho, _⟩ := inFlight_mem_pending hr1 hinf
            rw [hp1] at ho; cases ho
          rcases hp with hpr | hpw
          · obtain ⟨_, _, htrd⟩ := seqGemmSegment_reads_subset g dst pid s1.mem hpr
            exact ⟨by simp [AccessibleAt, Accessible, htrd.1, GlobalShape.k17Agent, seqLaunch, Agent.rankOf], hnoInf⟩
          · obtain ⟨_, _, htwr⟩ := seqGemmSegment_writes_subset g dst pid s1.mem hpw
            exact ⟨by simp [AccessibleAt, Accessible, htwr.1, GlobalShape.k17Agent, seqLaunch, Agent.rankOf], hnoInf⟩
        let s2 : Config SeqPC :=
          { s1 with
            mem := mem'
            history := s1.history ++ [.segment (g.k17Agent dst pid) ((seqGemmSegment g dst pid).reads s1.mem) ((seqGemmSegment g dst pid).writes s1.mem)]
            pc := Function.update s1.pc (g.k17Agent dst pid) (((seqLaunch g w).program (g.k17Agent dst pid)).next (.gather g.w) s1.mem).cursor }
        have hstG : step (seqLaunch g w) s1 (.agent (g.k17Agent dst pid)) s2 :=
          step.segment hpc1 hsegEq.symm rfl haccG hrun'
        exact ⟨[.agent (g.k17Agent dst pid)], s2, .cons hstG (.nil _),
          by simp [s2, Function.update_self, seqLaunch, g.classify_k17, seqK17Program, Next.cursor],
          hp1, fun d sr => slicePublished_append (hpub1 d sr),
          fun a hne => by simp [s2, Function.update_of_ne hne]⟩
    | succ rem' ih =>
      intro q hq hsub s1 sched1 hr1 hp1 hpub1 hpc1
      have hqLt : q < g.w := by omega
      have hsegEq : ((seqLaunch g w).program (g.k17Agent dst pid)).segment (.gather q) = noopSegment (g.k17Agent dst pid) := by
        simp [seqLaunch, g.classify_k17, seqK17Program, hqLt]
      let s1w : Config SeqPC :=
        { s1 with
          history := s1.history ++ [.segment (g.k17Agent dst pid) ∅ ∅]
          pc := Function.update s1.pc (g.k17Agent dst pid)
            (((seqLaunch g w).program (g.k17Agent dst pid)).next (.gather q) s1.mem).cursor }
      have hst1 : step (seqLaunch g w) s1 (.agent (g.k17Agent dst pid)) s1w :=
        step.segment hpc1 hsegEq.symm rfl (fun _ hp => by simp [noopSegment] at hp) rfl
      have hpc1w : s1w.pc (g.k17Agent dst pid) =
          some (.waiting ⟨g.k17Agent dst pid, (g.shape dst).waitEvent q, .noValue⟩ [] (fun _ => .gather (q + 1))) := by
        simp [s1w, Function.update_self, seqLaunch, g.classify_k17, seqK17Program, hqLt, Next.cursor]
      obtain ⟨s1n, hst2, hpc1n, hp1n, hpub1n, hoth1n⟩ :=
        hstepK17Wait dst pid q hqLt s1w (sched1 ++ [.agent (g.k17Agent dst pid)])
          (catRun hr1 (.cons hst1 (.nil _))) hp1 (fun d sr => slicePublished_append (hpub1 d sr)) hpc1w
      obtain ⟨csRest, s2, hrRest, hpc2, hp2, hpub2, hoth2⟩ :=
        ih (q + 1) hqLt (by omega) s1n _ (catRun (catRun hr1 (.cons hst1 (.nil _))) (.cons hst2 (.nil _))) hp1n hpub1n hpc1n
      refine ⟨.agent (g.k17Agent dst pid) :: .agent (g.k17Agent dst pid) :: csRest, s2,
        .cons hst1 (.cons hst2 hrRest), hpc2, hp2, hpub2, fun a hne => ?_⟩
      rw [hoth2 a hne, hoth1n a hne]; simp [s1w, Function.update_of_ne hne]
  have hfinishOne : ∀ (dst : Fin g.w) (pid : Fin g.activeCtas) (s1 : Config SeqPC) (sched1 : Schedule),
      Run (seqLaunch g w) ((seqLaunch g w).initial init) sched1 s1 →
      s1.pending = [] →
      (∀ d sr : Fin g.w, g.SlicePublished d sr s1.history) →
      ∃ cs1 s2, Run (seqLaunch g w) s1 cs1 s2 ∧ s2.pc (g.k17Agent dst pid) = none ∧
        s2.pending = [] ∧ (∀ d sr : Fin g.w, g.SlicePublished d sr s2.history) ∧
        (∀ a, a ≠ g.k17Agent dst pid → s2.pc a = s1.pc a) := by
    intro dst pid s1 sched1 hr1 hp1 hpub1
    obtain ⟨_, _, inv1⟩ := run_seqInv g w hinit hr1
    cases inv1.k17Ctrl dst pid with
    | retired hpc _ => exact ⟨[], s1, .nil _, hpc, hp1, hpub1, fun _ _ => rfl⟩
    | atGather q hq hpc _ _ _ =>
      exact hstepK17Gather dst pid (g.w - q) q hq rfl s1 sched1 hr1 hp1 hpub1 hpc
    | waitingGather q hq hpc _ _ _ =>
      obtain ⟨s1n, hst1, hpc1n, hp1n, hpub1n, hoth1n⟩ := hstepK17Wait dst pid q hq s1 sched1 hr1 hp1 hpub1 hpc
      obtain ⟨csRest, s2, hrRest, hpc2, hp2, hpub2, hoth2⟩ :=
        hstepK17Gather dst pid (g.w - (q + 1)) (q + 1) hq rfl s1n _ (catRun hr1 (.cons hst1 (.nil _))) hp1n hpub1n hpc1n
      exact ⟨.agent (g.k17Agent dst pid) :: csRest, s2, .cons hst1 hrRest, hpc2, hp2, hpub2,
        fun a hne => (hoth2 a hne).trans (hoth1n a hne)⟩
  -- Fold `hfinishOne` over all `(dst, pid) ∈ (finRange g.w) × (finRange g.activeCtas)`!
  let allK17 : List (Fin g.w × Fin g.activeCtas) :=
    (List.finRange g.w).flatMap fun d => (List.finRange g.activeCtas).map fun p => (d, p)
  have hallK17 : ∀ (d : Fin g.w) (p : Fin g.activeCtas), (d, p) ∈ allK17 := fun d p =>
    List.mem_flatMap.mpr ⟨d, List.mem_finRange d, List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩⟩
  have hfold : ∀ (xs : List (Fin g.w × Fin g.activeCtas)) (s1 : Config SeqPC) (sched1 : Schedule),
      Run (seqLaunch g w) ((seqLaunch g w).initial init) sched1 s1 →
      s1.pending = [] →
      (∀ d sr : Fin g.w, g.SlicePublished d sr s1.history) →
      ∃ cs1 s2, Run (seqLaunch g w) s1 cs1 s2 ∧ s2.pending = [] ∧
        (∀ dp ∈ xs, s2.pc (g.k17Agent dp.1 dp.2) = none) ∧
        (∀ a, (∀ dp ∈ xs, a ≠ g.k17Agent dp.1 dp.2) → s2.pc a = s1.pc a) := by
    intro xs
    induction xs with
    | nil => intro s1 _ _ hp _; exact ⟨[], s1, .nil _, hp, (fun _ h => by cases h), (fun _ _ => rfl)⟩
    | cons dp rest ih =>
      intro s1 sched1 hr1 hp1 hpub1
      obtain ⟨cs1, s2, hr2, hpc2, hp2, hpub2, hoth2⟩ := hfinishOne dp.1 dp.2 s1 sched1 hr1 hp1 hpub1
      obtain ⟨cs2, s3, hr3, hp3, hrest3, hoth3⟩ := ih s2 _ (catRun hr1 hr2) hp2 hpub2
      refine ⟨cs1 ++ cs2, s3, catRun hr2 hr3, hp3, ?_, ?_⟩
      · intro x hx
        rcases List.mem_cons.mp hx with hEqx | hx'
        · subst hEqx
          by_cases hmem : x ∈ rest
          · exact hrest3 x hmem
          · rw [hoth3 _ (fun y hy heq => by
              have hEq : x = y := by
                have hd : x.1.val = y.1.val := by have := congrArg Agent.rankOf heq; simpa [GlobalShape.k17Agent] using this
                have hp : x.2.val = y.2.val := by
                  have := congrArg (fun z => match z with | .cta c => c.pid.head? | _ => none) heq
                  simpa [GlobalShape.k17Agent] using this
                exact Prod.ext (Fin.ext hd) (Fin.ext hp)
              exact hmem (hEq ▸ hy))]
            exact hpc2
        · exact hrest3 x hx'
      · intro a hne
        rw [hoth3 a (fun y hy => hne y (List.mem_cons_of_mem _ hy)), hoth2 a (hne dp (List.mem_cons_self ..))]
  obtain ⟨cs_fin, s_fin, hr_fin, hpend_fin, hk17_fin, hoth_fin⟩ :=
    hfold allK17 s_mid (sched ++ cs_mid) (catRun hrun0 hr_mid) hpendNil hallPub
  refine ⟨cs_mid ++ cs_fin, s_fin, catRun hr_mid hr_fin, ?_, fun o ho => by rw [hpend_fin] at ho; cases ho⟩
  intro a
  cases hcls : g.classifyAgent a with
  | k17 dst pid =>
    rw [classifyAgent_eq_k17 hcls]
    exact hk17_fin (dst, pid) (hallK17 dst pid)
  | idle | k18 _ _ | intra _ _ _ _ | relayWait _ _ _ _ | relayPut _ _ _ _ =>
    have hne : ∀ dp ∈ allK17, a ≠ g.k17Agent dp.1 dp.2 := fun dp _ heq => by
      rw [heq, g.classify_k17] at hcls; cases hcls
    rw [hoth_fin a hne]
    exact hnonK17None a (fun d p => hne (d, p) (hallK17 d p))

/-- **Existence of a completing race-free schedule (`Completes`) for `seqLaunch`**. -/
theorem seq_completes (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {init : DistState} (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    Completes (seqLaunch g w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ := seq_canCompleteFromEveryPrefix g w hinit [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, seq_drf g w hinit order sched final hrun⟩

#axiomsClean seq_drf
#axiomsClean seq_no_fault
#axiomsClean seq_implementsAll
#axiomsClean seq_implementsAll_spec
#axiomsClean seq_canCompleteFromEveryPrefix
#axiomsClean seq_completes
#print_trust_assumptions seq_drf
#print_trust_assumptions seq_no_fault
#print_trust_assumptions seq_implementsAll
#print_trust_assumptions seq_canCompleteFromEveryPrefix
#print_trust_assumptions seq_implementsAll_spec
#print_trust_assumptions seq_completes

end
end VeriTile.Bench.Equiv.AgGemmOverlap
