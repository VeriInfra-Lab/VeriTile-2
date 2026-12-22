import bench.nanogpt.embedding.triton.Backward
import VeriTile.Dist.Protocol.AtomicScatter
import VeriTile.Dist.Frontend.TritonDist.Segments

/-! #2603 step 1: the Triton embedding backward kernel under concurrent
execution. Each program `n < N` is the CTA `(0, [n])` of one rank. It issues,
as S3 atomic updates in the base `tl.atomic_add` mode (`acq_rel`, `gpu`), the
atomic-add events that the upstream trace semantics
(`Kernel.AtomicTraceStatefulList`) computes for the quoted kernel on that
CTA's view of the initial memory. Every complete S3 schedule then ends with
the tied `wte` gradient and the `wpe` gradient in the two output buffers.
UNSIGNED. -/

namespace VeriTile.Bench.NanoGPT.Embedding.Concurrent
open VeriTile.Triton Kernels
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Bench.NanoGPT.Embedding.SumLemmas

/-! ### From upstream trace events to S3 updates -/

/-- An upstream atomic-add event becomes an update of the physical cell that
the agent's name for its region denotes, with the event's real payload.
Other events have no update. -/
noncomputable def increment? (a : Agent) (e : TraceEvent) : Option (Addr × ℝ) :=
  match e.event with
  | .rmw ev => if ev.op = .add then
      some (ViewName.address a ev.cell.1 ev.cell.2, ev.value.realPayload) else none
  | _ => none

theorem address_inj {a : Agent} {r r' : RegionName} {o o' : Nat}
    (h : ViewName.address a r o = ViewName.address a r' o') : r = r' ∧ o = o' := by
  have ho : o = o' := congrArg Addr.offset h
  subst ho
  exact ⟨ViewName.address_injective a o h, rfl⟩

/-- The updates of an agent at a cell sum to the upstream real sum of the
atomic-add payloads at that cell, for every trace. -/
theorem increments_sum (a : Agent) (tr : VeriTile.Triton.Trace) (r : RegionName) (o : Nat) :
    (((tr.filterMap (increment? a)).filter
      (fun u => decide (u.1 = ViewName.address a r o))).map Prod.snd).sum =
      tr.atomicAddRealSum (r, o) := by
  induction tr with
  | nil => simp
  | cons e es ih =>
    rw [show e :: es = [e] ++ es from rfl, atomicAddRealSum_append, ← ih, List.filterMap_append,
      List.filter_append, List.map_append, List.sum_append]
    congr 1
    obtain ⟨tid, ev⟩ := e
    cases ev with
    | read => simp [increment?, Trace.atomicAddRealSum, Trace.atomicAddValues, Trace.rmwValuesAt,
        TraceEvent.rmwValue?, MemoryEvent.rmwValue?]
    | write => simp [increment?, Trace.atomicAddRealSum, Trace.atomicAddValues, Trace.rmwValuesAt,
        TraceEvent.rmwValue?, MemoryEvent.rmwValue?]
    | rmw ev =>
      obtain ⟨⟨r', o'⟩, op, input⟩ := ev
      have hadd : (RMWOp.add == RMWOp.add) = Bool.true := rfl
      by_cases hop : op = .add
      · subst hop
        by_cases hc : r' = r ∧ o' = o
        · obtain ⟨rfl, rfl⟩ := hc
          simp [increment?, Trace.atomicAddRealSum, Trace.atomicAddValues, Trace.rmwValuesAt,
            TraceEvent.rmwValue?, MemoryEvent.rmwValue?, RMWEvent.value, hadd]
        · have hne : ViewName.address a r' o' ≠ ViewName.address a r o :=
            fun h => hc (address_inj h)
          have hcond : ¬((r' = r ∧ o' = o) ∧ (RMWOp.add == RMWOp.add) = Bool.true) :=
            fun h => hc h.1
          simp [increment?, hne, Trace.atomicAddRealSum, Trace.atomicAddValues, Trace.rmwValuesAt,
            TraceEvent.rmwValue?, MemoryEvent.rmwValue?, hcond]
      · have hb : (op == RMWOp.add) = Bool.false := by
          cases op <;> first | exact absurd rfl hop | rfl
        simp [increment?, hop, Trace.atomicAddRealSum, Trace.atomicAddValues, Trace.rmwValuesAt,
          TraceEvent.rmwValue?, MemoryEvent.rmwValue?, hb]

/-- A region name without a leading tag character denotes, for a CTA of rank
0, the rank's own global region of that name. -/
theorem address_plain {r : RegionName} (h : r.name.toList.head? ≠ some '@') (pid : List Nat)
    (o : Nat) : ViewName.address (.cta ⟨0, pid⟩) r o = ⟨.global 0, r, o⟩ := by
  have key := ViewName.address_name (.cta ⟨0, pid⟩) ⟨.global 0, r, o⟩
    (ViewName.visible_global _ 0 r o)
  have hn : ViewName.name (.cta ⟨0, pid⟩) ⟨.global 0, r, o⟩ (ViewName.visible_global _ 0 r o) = r :=
    ViewName.plain_home (.cta ⟨0, pid⟩) r h
  rw [hn] at key
  exact key

/-- The single-rank embedding of an upstream block keeps its plain names. -/
theorem single_cell {B : BlockState} {r : RegionName} (h : r.name.toList.head? ≠ some '@')
    (o : Nat) : (DistState.single B).cell ⟨.global 0, r, o⟩ = B.mem r o := by
  show B.mem (ViewName.ofSpace (.cta ⟨0, []⟩) (.global 0) r) o = B.mem r o
  rw [show (Space.global 0) = .global (Agent.cta ⟨0, []⟩).rankOf from rfl,
    ViewName.plain_home _ r h]

/-- The view of CTA `(0, [n])` is the embedded block with program id `n`. -/
theorem view_eq (B : BlockState) (n : Nat) :
    (DistState.single B).block 0 [n] = { B with pids := DistState.programIds [n] } :=
  DistState.block_single { B with pids := DistState.programIds [n] } [n] rfl

/-! ### The S3 launch body of the kernel -/

/-- The token id of a CTA: its first program id. -/
def pidOf : Agent → Nat
  | .cta c => c.pid.headD 0
  | _ => 0

/-- One CTA per token, on rank 0, in token order. -/
def agents (N : Nat) : List Agent := (List.finRange N).map fun n => .cta ⟨0, [n.val]⟩

theorem agents_nodup (N : Nat) : (agents N).Nodup := by
  refine (List.nodup_finRange N).map ?_
  intro x y h
  simp only [Agent.cta.injEq] at h
  exact Fin.ext (by simpa using h)

/-- The trace thread of CTA `(0, [n])`, as `Kernel.threadIdOf` names it. -/
def tid (n : Nat) : ThreadId := { program := [n], lane := 0 }

/-- The updates a CTA issues: the atomic-add events of the quoted kernel on the
CTA's view of the initial memory, in program order. A failed program issues none. -/
noncomputable def increments (k : Kernel) (σ : DistState) (a : Agent) : List (Addr × ℝ) :=
  match Kernel.AtomicTraceStatefulList (tid (pidOf a)) k.body (σ.block 0 [pidOf a]) with
  | some (tr, _) => tr.filterMap (increment? a)
  | none => []

/-- The S3 program family of the backward kernel at initial memory `σ`. -/
noncomputable def scatter (idx dout dwte dwpe : RegionName) (T C BLOCK N : Nat) (σ : DistState) :
    AtomicScatter where
  agents := agents N
  unique := agents_nodup N
  mode := VeriTile.Dist.Frontend.TritonDist.baseAtomicMode
  increments := increments (bwd idx dout dwte dwpe T C BLOCK) σ

/-! ### Per-program sums -/

section Program

variable {N T V C BLOCK : Nat} {idx doutR dwte dwpe : RegionName} {B : BlockState}

private theorem trace_eq (hT : 0 < T) (n : Nat) : ∃ F,
    Kernel.AtomicTraceStatefulList (tid n) (bwd idx doutR dwte dwpe T C BLOCK).body
        ((DistState.single B).block 0 [n]) =
      some (rowEvents (tid n) dwte doutR (fun j => Int.toNat (B.readMemValue .int idx n * C + j))
          n C BLOCK B ++
        rowEvents (tid n) dwpe doutR (fun j => n % T * C + j) n C BLOCK B, F) := by
  obtain ⟨F, hF⟩ := backward_trace idx doutR dwte dwpe T C BLOCK (tid n)
    ((DistState.single B).block 0 [n]) hT
  refine ⟨F, ?_⟩
  rw [hF, view_eq]
  rfl

/-- Program `n`'s updates are its kernel trace, translated. -/
private theorem increments_eq (hT : 0 < T) (n : Nat) :
    increments (bwd idx doutR dwte dwpe T C BLOCK) (DistState.single B) (.cta ⟨0, [n]⟩) =
      (rowEvents (tid n) dwte doutR (fun j => Int.toNat (B.readMemValue .int idx n * C + j))
          n C BLOCK B ++
        rowEvents (tid n) dwpe doutR (fun j => n % T * C + j) n C BLOCK B).filterMap
        (increment? (.cta ⟨0, [n]⟩)) := by
  obtain ⟨F, hF⟩ := trace_eq (idx := idx) (doutR := doutR) (dwte := dwte) (dwpe := dwpe)
    (C := C) (BLOCK := BLOCK) (B := B) hT n
  unfold increments
  rw [show pidOf (.cta ⟨0, [n]⟩) = n from rfl, hF]

private theorem mem_rowEvents {tid' : ThreadId} {dst dout : RegionName} {off : Nat → Nat}
    {n C BLOCK : Nat} {s : BlockState} {e : TraceEvent}
    (h : e ∈ rowEvents tid' dst dout off n C BLOCK s) :
    ∃ j x, e = Stmt.atomicTraceEvent tid' dst (off j) .real (some x) := by
  unfold rowEvents at h
  obtain ⟨i, _, hi⟩ := List.mem_filterMap.mp h
  by_cases hc : (i.1 : Nat) < C
  · rw [if_pos hc] at hi
    exact ⟨i.1, _, (Option.some.inj hi).symm⟩
  · rw [if_neg hc] at hi
    cases hi

/-- Every update of the launch targets the rank's `dwte` or `dwpe` region. -/
theorem increments_target (hPlain : ∀ r ∈ [dwte, dwpe], r.name.toList.head? ≠ some '@')
    (hT : 0 < N → 0 < T) :
    ∀ a ∈ agents N, ∀ u ∈ increments (bwd idx doutR dwte dwpe T C BLOCK) (DistState.single B) a,
      ∃ o, u.1 = ⟨.global 0, dwte, o⟩ ∨ u.1 = ⟨.global 0, dwpe, o⟩ := by
  intro a ha u hu
  obtain ⟨n, -, rfl⟩ := List.mem_map.mp ha
  rw [increments_eq (hT (Nat.zero_lt_of_lt n.isLt))] at hu
  obtain ⟨e, he, hinc⟩ := List.mem_filterMap.mp hu
  rcases List.mem_append.mp he with h | h <;> obtain ⟨j, x, rfl⟩ := mem_rowEvents h <;>
    simp only [increment?, Stmt.atomicTraceEvent, if_true, Option.some.injEq] at hinc <;>
    subst hinc
  · exact ⟨_, .inl (address_plain (hPlain dwte (by simp)) _ _)⟩
  · exact ⟨_, .inr (address_plain (hPlain dwpe (by simp)) _ _)⟩

end Program

/-! ### Sequential application of the updates -/

private theorem foldl_frame (L : List (Addr × ℝ)) (σ : DistState) :
    (L.foldl AtomicScatter.apply σ).context = σ.context ∧
      (L.foldl AtomicScatter.apply σ).numRanks = σ.numRanks := by
  induction L generalizing σ with
  | nil => exact ⟨rfl, rfl⟩
  | cons u L ih => exact ih _

private theorem cell_real (L : List (Addr × ℝ)) (σ : DistState) (p : Addr) (x : ℝ)
    (h : σ.cell p = .real x) :
    (L.foldl AtomicScatter.apply σ).cell p =
      .real (x + ((L.filter (·.1 = p)).map Prod.snd).sum) := by
  rw [AtomicScatter.cell_foldl, h]
  split_ifs with hm
  · simp
  · have hz : L.filter (fun u => decide (u.1 = p)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro u hu hp
      exact hm (List.mem_map.mpr ⟨u, hu, by simpa using hp⟩)
    simp [hz]

private theorem flatMap_sum {L : List Agent} (f : Agent → List (Addr × ℝ)) (p : Addr) :
    (((L.flatMap f).filter (·.1 = p)).map Prod.snd).sum =
      (L.map fun a => (((f a).filter (·.1 = p)).map Prod.snd).sum).sum := by
  induction L with
  | nil => simp
  | cons a L ih => simp [List.flatMap_cons, List.filter_append, ih]

/-! ### The headline theorem -/

section Headline

variable {N T V C BLOCK : Nat} (idx doutR dwte dwpe : RegionName) (B : BlockState)

/-- UNSIGNED. #2603 step 1. The Triton embedding backward kernel `backwardKernel`,
one CTA per token on one rank, as an S3 launch: each CTA issues the atomic-add
events that the upstream trace semantics computes for the quoted kernel on its
view of the initial memory (`scatter`), as atomic updates in the base
`tl.atomic_add` mode. Every program's trace exists (first conjunct). For every
launch that realizes these bodies, the launch is sound, race free and fault
free on every prefix, some schedule completes, and **every complete schedule**
ends with:

* `dwte[v, c] = Spec.wteGradTied dLmHead ids dout v c` as a real cell, where
  `dwte` holds the `lm_head` gradient on entry;
* `dwpe[t, c] = initWpe t c + Spec.wpeGrad dout t c` as a real cell;
* every cell outside the rank's `dwte` and `dwpe` regions, every agent context
  and the rank count unchanged.

The per-CTA atomic-add events are computed from the kernel on the initial memory
when the launch bodies are built; no read happens during the run, and `idx` and
`dout` are not S3 load events, so the S3 race check covers only the updates. The
proof uses `hRegs` only for `dwte ≠ dwpe`. That the inputs are distinct from the
outputs is the informal reason why computing the events on the initial memory
matches the kernel; the S3 model does not check it. `dwte` and `dwpe` are plain
names on rank 0. Real arithmetic; no floating-point claim. -/
theorem backward_concurrent_correct {P : Type}
    (hRegs : [idx, doutR, dwte, dwpe].Nodup)
    (hPlain : ∀ r ∈ [dwte, dwpe], r.name.toList.head? ≠ some '@')
    (hC : C ≤ BLOCK) (hT : 0 < N → 0 < T) (raw : Fin N → ℤ)
    (hRange : Spec.IdsInRange V raw) (hIdx : ∀ n : Fin N, B.readMemValue .int idx n = raw n)
    (dout : Fin N → Fin C → ℝ) (hDout : ∀ (n : Fin N) (c : Fin C), B.readMem doutR (n * C + c) = dout n c)
    (dLmHead : Fin V → Fin C → ℝ)
    (hLmHead : ∀ (v : Fin V) (c : Fin C), B.mem dwte (v * C + c) = .real (dLmHead v c))
    (initWpe : Fin T → Fin C → ℝ)
    (hWpe : ∀ (t : Fin T) (c : Fin C), B.mem dwpe (t * C + c) = .real (initWpe t c))
    (l : Launch P) (sound : SoundLaunch l) (writes : l.cells.put = DistState.putCell)
    (programs : Realizes l (scatter idx doutR dwte dwpe T C BLOCK N (DistState.single B)).body) :
    (∀ n : Fin N, ∃ tr F, Kernel.AtomicTraceStatefulList (tid n) (bwd idx doutR dwte dwpe T C BLOCK).body
        ((DistState.single B).block 0 [n]) = some (tr, F)) ∧
    Outcome l (DistState.single B) (fun f =>
      (∀ (v : Fin V) (c : Fin C), f.cell ⟨.global 0, dwte, v * C + c⟩ =
        .real (Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout v c)) ∧
      (∀ (t : Fin T) (c : Fin C), f.cell ⟨.global 0, dwpe, t * C + c⟩ =
        .real (initWpe t c + Spec.wpeGrad dout t c)) ∧
      (∀ p : Addr, p.space ≠ .global 0 ∨ (p.region ≠ dwte ∧ p.region ≠ dwpe) →
        f.cell p = (DistState.single B).cell p) ∧
      f.context = (DistState.single B).context ∧ f.numRanks = (DistState.single B).numRanks) := by
  have hReg : dwte ≠ dwpe := by simp_all
  set q := scatter idx doutR dwte dwpe T C BLOCK N (DistState.single B) with hq
  have target := increments_target (idx := idx) (doutR := doutR) (C := C) (BLOCK := BLOCK)
    (B := B) hPlain hT
  refine ⟨fun n => ?_, ?_⟩
  · obtain ⟨F, hF⟩ := trace_eq (idx := idx) (doutR := doutR) (dwte := dwte) (dwpe := dwpe)
      (C := C) (BLOCK := BLOCK) (B := B) (hT (Nat.zero_lt_of_lt n.isLt)) n
    exact ⟨_, F, hF⟩
  have base := AtomicScatter.atomicScatter_correct q l (DistState.single B) sound
    (by
      intro a ha b hb
      obtain ⟨n, -, rfl⟩ := List.mem_map.mp ha
      obtain ⟨m, -, rfl⟩ := List.mem_map.mp hb
      simp [q, scatter, VeriTile.Dist.Frontend.TritonDist.baseAtomicMode, Mode.AtomicFor,
        Scope.covers, Agent.rankOf])
    (by
      intro a ha u hu
      obtain ⟨o, h | h⟩ := target a ha u hu <;> rw [h] <;>
        obtain ⟨n, -, rfl⟩ := List.mem_map.mp ha <;>
        simp [AccessibleAt, Accessible, Agent.rankOf])
    writes programs
  -- the per-cell sum of all updates is the sum of the programs' upstream sums
  have total : ∀ (r : RegionName), r.name.toList.head? ≠ some '@' → ∀ o,
      (((q.agents.flatMap q.increments).filter (·.1 = ⟨.global 0, r, o⟩)).map Prod.snd).sum =
        ∑ n : Fin N, (rowEvents (tid n) dwte doutR
            (fun j => Int.toNat (B.readMemValue .int idx n * C + j)) n C BLOCK B ++
          rowEvents (tid n) dwpe doutR (fun j => n % T * C + j) n C BLOCK B).atomicAddRealSum (r, o) := by
    intro r hr o
    rw [flatMap_sum, Fin.sum_univ_def]
    simp only [q, scatter, agents, List.map_map]
    congr 1
    apply List.map_congr_left
    intro n _
    simp only [Function.comp]
    rw [increments_eq (hT (Nat.zero_lt_of_lt n.isLt)), ← address_plain hr [n.val] o]
    exact increments_sum _ _ r o
  have hWte : dwte.name.toList.head? ≠ some '@' := hPlain dwte (by simp)
  have hWpeP : dwpe.name.toList.head? ≠ some '@' := hPlain dwpe (by simp)
  refine ⟨⟨base.1.1, fun sched f run done => ?_⟩, base.2⟩
  have hf : f.mem = q.final (DistState.single B) := base.1.2 sched f run done
  dsimp only
  rw [hf]
  refine ⟨fun v c => ?_, fun t c => ?_, fun p hp => ?_, (foldl_frame _ _).1, (foldl_frame _ _).2⟩
  · unfold AtomicScatter.final
    rw [cell_real _ _ _ (dLmHead v c) (by rw [single_cell hWte, hLmHead]), total dwte hWte,
      Spec.wteGradTied, Spec.wteGrad, Finset.sum_filter]
    congr 2
    refine Finset.sum_congr rfl (fun n _ => ?_)
    rw [atomicAddRealSum_append, rowEvents_sum, rowEvents_sum,
      region_sum_zero _ _ (Ne.symm hReg), add_zero]
    simp only [hIdx n, toNat_row _ (hRange n).1]
    rw [row_sum _ _ _ _ _ _ c.isLt hC]
    simp only [Spec.ids, Fin.ext_iff]
    exact if_congr Iff.rfl (hDout n c) rfl
  · unfold AtomicScatter.final
    rw [cell_real _ _ _ (initWpe t c) (by rw [single_cell hWpeP, hWpe]), total dwpe hWpeP,
      Spec.wpeGrad, Finset.sum_filter]
    congr 2
    refine Finset.sum_congr rfl (fun n _ => ?_)
    rw [atomicAddRealSum_append, rowEvents_sum, rowEvents_sum, region_sum_zero _ _ hReg, zero_add,
      row_sum _ _ _ _ _ _ c.isLt hC]
    exact if_congr Iff.rfl (hDout n c) rfl
  · unfold AtomicScatter.final
    rw [AtomicScatter.cell_foldl, if_neg]
    intro hm
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hm
    obtain ⟨a, ha, hu'⟩ := List.mem_flatMap.mp hu
    obtain ⟨o, h | h⟩ := target a ha u hu' <;> rw [h] at hp <;> simp at hp

#axiomsClean backward_concurrent_correct

end Headline

end VeriTile.Bench.NanoGPT.Embedding.Concurrent
