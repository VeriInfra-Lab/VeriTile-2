-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: the initial state of the whole lowered K6 launch with every CTA's staging applied.
import bench.dist.tutorials.T04.Proofs.WholeStage

/-!
# T04 whole launch: the staged initial state (#1373, step 3)

`stage c bank count σ` is the distributed state `σ` with the staging of every CTA of the
two-rank grid applied: each CTA's `src` rows hold its copied `send` rows, and in dispatch its
two `splits_src` words hold its row count and start row.

- `stageCells`: the cells CTA `q` stages, on its rank, from `stageWrites` at the tier-A
  inputs `mstOf`/`rowsOf`.
- `stageCells_source`: these are exactly the sources of the CTA's own projection transfers,
  `(dataTx q).src` and, in dispatch, `(headerTx q).src`.
- `stageCells_disjoint`: under `FitsCapacity`, different CTAs stage disjoint cells.
- `stageCells_apart`: a staged cell is no other projection memory access. It is in no
  transfer destination (so in no host read set), no signal word, no join word, and in no other
  CTA's transfer source.
- `stage_cell`, `stage_frame`: the staged state holds the staged values on staged cells and
  `σ` elsewhere.
- `stage_header`: the dispatch staged state satisfies `HeaderInput`.
- `stage_signals`, `stage_fresh`, `stage_join`: `InitializedSignals`, `FreshSignals` and
  `InitializedJoinWords` carry over from `σ`.

The projection's memory accesses are read off its plan: the transfers' source and
destination cells, the signal words of `SET`/`EQ`, the join words of the exit release and the
host wait, and the host read set (transfer destinations). Barrier phases and delivered counts
are counters, not memory cells.
-/

namespace VeriTile.Bench.T04.WholeInit
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeStage
noncomputable section

/-- The projection's parameters at the launch geometry, with the b1 quiet. -/
abbrev proj (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) : GridCompleted.Params :=
  { geom c bank roundCount count with withQuiet := Bool.true }

/-- The cells CTA `q` stages, on its rank. -/
def stageCells (c : Bool) (bank : Nat) (count : Nat → Nat → Nat) (q : Route 2) : List Addr :=
  (stageWrites c q bank (mstOf c count q) (rowsOf c count q)).map fun x => ⟨.global q.1.val, x.1, x.2⟩

private theorem data_eq (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) (q : Route 2) :
    dataIR c q bank (mstOf c count q) (rowsOf c count q) (recvOf count q) =
      (proj c bank roundCount count).dataTx q := by
  rw [dataIR_eq]
  cases c
  · exact (Delivered.dispatch_definition 2 1 4 128 bank count q).symm
  · exact (Delivered.combine_definition 2 1 4 128 bank count q).symm

private theorem header_eq (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) (q : Route 2) :
    headerIR q bank = (proj c bank roundCount count).headerTx q := by
  rw [headerIR_eq]; exact (Delivered.header_definition 2 1 bank q).symm

/-- **Staged cells are the CTA's own transfer sources.** -/
theorem stageCells_source (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) (q : Route 2) :
    stageCells c bank count q =
      (if c then [] else ((proj c bank roundCount count).headerTx q).src) ++
        ((proj c bank roundCount count).dataTx q).src := by
  rw [← data_eq c bank roundCount count q, ← header_eq c bank roundCount count q]
  cases c
  · simp [stageCells, stageWrites, rowCells, srcBase, dataIR, headerIR, RoutedLaunch.cells,
      List.map_map, Function.comp_def]
    rfl
  · simp [stageCells, stageWrites, rowCells, srcBase, dataIR, RoutedLaunch.cells, List.map_map,
      Function.comp_def]

private theorem mem_stageCells {c : Bool} {bank : Nat} {count : Nat → Nat → Nat} {q : Route 2} {x : Addr}
    (h : x ∈ stageCells c bank count q) :
    x.space = .global q.1.val ∧
      ((c = Bool.false ∧ x.region = ⟨"splits_src"⟩ ∧ (x.offset = q.2.val*2 ∨ x.offset = q.2.val*2 + 1)) ∨
       (x.region = ⟨"src"⟩ ∧ ∃ k < rowsOf c count q * 128, x.offset = srcBase c q bank (mstOf c count q) + k)) := by
  cases c
  · simp only [stageCells, stageWrites, rowCells, Bool.false_eq_true, ite_false, List.map_append,
      List.map_map, Function.comp_def, List.map_cons, List.map_nil, List.mem_append, List.mem_cons,
      List.not_mem_nil, or_false, List.mem_map, List.mem_range] at h
    rcases h with (rfl | rfl) | ⟨k, hk, rfl⟩
    · exact ⟨rfl, Or.inl ⟨rfl, rfl, Or.inl rfl⟩⟩
    · exact ⟨rfl, Or.inl ⟨rfl, rfl, Or.inr rfl⟩⟩
    · exact ⟨rfl, Or.inr ⟨rfl, k, hk, rfl⟩⟩
  · simp only [stageCells, stageWrites, rowCells, ite_true, List.nil_append, List.map_map,
      Function.comp_def, List.mem_map, List.mem_range] at h
    obtain ⟨k, hk, rfl⟩ := h
    exact ⟨rfl, Or.inr ⟨rfl, k, hk, rfl⟩⟩

private theorem rows_one (count : Nat → Nat → Nat) (s d : Nat) : HostLayout.rows 1 count s d = count s d := by
  simp [HostLayout.rows, HostLayout.before]

/-- **Different CTAs stage disjoint cells.** -/
theorem stageCells_disjoint (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom c bank roundCount count).FitsCapacity) {q q' : Route 2} (ne : q ≠ q')
    {x : Addr} (hx : x ∈ stageCells c bank count q) : x ∉ stageCells c bank count q' := by
  intro hx'
  obtain ⟨sp, h⟩ := mem_stageCells hx
  obtain ⟨sp', h'⟩ := mem_stageCells hx'
  have rank : q.1 = q'.1 := by
    rw [sp] at sp'; injection sp' with e; exact Fin.ext e
  have pid : q.2 ≠ q'.2 := fun e => ne (Prod.ext rank e)
  have fit (s d : Fin 2) : count s d ≤ 4 := by
    have := (show HostLayout.rows 1 count s d ≤ 4 from fits s d); rwa [rows_one] at this
  obtain ⟨s, ⟨p, hp⟩⟩ := q
  obtain ⟨s', ⟨p', hp'⟩⟩ := q'
  simp only at rank pid
  subst rank
  have pp : p ≠ p' := fun e => pid (Fin.ext e)
  have f0 := fit s 0
  have f1 := fit s 1
  have g0 := fit 0 s
  have g1 := fit 1 s
  cases c <;> simp only [rowsOf, mstOf, Bool.false_eq_true, ite_true, ite_false,
    rows_one, srcBase] at h h' <;>
    rcases h with ⟨_, r, o⟩ | ⟨r, k, hk, o⟩ <;> rcases h' with ⟨_, r', o'⟩ | ⟨r', k', hk', o'⟩ <;>
    (try (rw [r] at r'; cases r')) <;>
    interval_cases p <;> interval_cases p' <;> simp_all [HostLayout.before] <;> omega

/-- **A staged cell is no other projection memory access.** -/
theorem stageCells_apart (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom c bank roundCount count).FitsCapacity) {q : Route 2} {x : Addr}
    (hx : x ∈ stageCells c bank count q) (q' : Route 2) :
    x ∉ ((proj c bank roundCount count).dataTx q').dst ∧
    x ∉ ((proj c bank roundCount count).headerTx q').dst ∧
    (∀ s r : Fin 2, x ≠ GridSignals.word bank s r) ∧
    (∀ d : Fin 2, x ≠ HostReturnGrid.joinWord d) ∧
    (∀ d : Fin 2, x ∉ HostReturnGrid.hostReadSet (proj c bank roundCount count) d) ∧
    (q' ≠ q → x ∉ ((proj c bank roundCount count).dataTx q').src ∧
      x ∉ ((proj c bank roundCount count).headerTx q').src) := by
  have region : x.region = ⟨"splits_src"⟩ ∨ x.region = ⟨"src"⟩ := by
    rcases (mem_stageCells hx).2 with ⟨_, r, _⟩ | ⟨r, _⟩ <;> simp [r]
  have dst (q' : Route 2) : x ∉ ((proj c bank roundCount count).dataTx q').dst ∧
      x ∉ ((proj c bank roundCount count).headerTx q').dst := by
    rw [← data_eq c bank roundCount count q', ← header_eq c bank roundCount count q']
    constructor <;> intro h <;> cases c <;>
      simp [dataIR, headerIR, RoutedLaunch.cells] at h <;> obtain ⟨_, _, rfl⟩ := h <;> simp at region
  refine ⟨(dst q').1, (dst q').2, ?_, ?_, ?_, ?_⟩
  · rintro s r rfl; simp [GridSignals.word] at region
  · rintro d rfl; simp [HostReturnGrid.joinWord] at region
  · intro d h
    rcases h with ⟨s, h⟩ | ⟨_, s, h⟩
    · exact (dst (s, d)).1 h
    · exact (dst (s, d)).2 h
  · intro ne
    have src := stageCells_source c bank roundCount count q'
    have other := stageCells_disjoint c bank roundCount count fits (Ne.symm ne) hx
    rw [src] at other
    refine ⟨fun h => other (List.mem_append_right _ h), fun h => ?_⟩
    cases c
    · exact other (List.mem_append_left _ (by simpa using h))
    · -- combine stages no header cells; a header source cell is a `splits_src` word
      rcases (mem_stageCells hx).2 with ⟨f, _⟩ | ⟨r, _⟩
      · cases f
      · rw [← header_eq Bool.true bank roundCount count q'] at h
        simp [headerIR, RoutedLaunch.cells] at h
        obtain ⟨_, _, rfl⟩ := h
        simp at r

/-! ### The staged state -/

/-- The value CTA `q`'s staging writes at its staged cell `x`: the row count and start row in
the two header words, and the copied `send` row in a `src` cell. -/
def stageValue (c : Bool) (bank : Nat) (count : Nat → Nat → Nat) (σ : DistState) (q : Route 2)
    (x : Addr) : MemCell :=
  if x.region = ⟨"splits_src"⟩ then
    (if x.offset = q.2.val*2 then stored .int (rowsOf c count q : Int) else stored .int (mstOf c count q : Int))
  else stored .bf16 ((σ.view (Delivered.owner q)).readMemValue .bf16 ⟨"send"⟩
    (mstOf c count q * 128 + (x.offset - srcBase c q bank (mstOf c count q))))

/-- The initial state with every CTA's staging applied. -/
def stage (c : Bool) (bank : Nat) (count : Nat → Nat → Nat) (σ : DistState) : DistState :=
  { σ with cell := fun x =>
      match (RoutedLaunch.grid 2).find? (fun q => decide (x ∈ stageCells c bank count q)) with
      | some q => stageValue c bank count σ q x
      | none => σ.cell x }

/-- **Staged cells.** A cell CTA `q` stages holds its staged value. -/
theorem stage_cell (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom c bank roundCount count).FitsCapacity) (σ : DistState) {q : Route 2} {x : Addr}
    (hx : x ∈ stageCells c bank count q) :
    (stage c bank count σ).cell x = stageValue c bank count σ q x := by
  show (match (RoutedLaunch.grid 2).find? (fun q => decide (x ∈ stageCells c bank count q)) with
      | some q => stageValue c bank count σ q x
      | none => σ.cell x) = _
  cases h : (RoutedLaunch.grid 2).find? (fun q => decide (x ∈ stageCells c bank count q)) with
  | none =>
    exact absurd (by simpa using hx) (by simpa using List.find?_eq_none.mp h q (RoutedLaunch.mem_grid q.1 q.2))
  | some q' =>
    have hq' : x ∈ stageCells c bank count q' := by simpa using List.find?_some h
    by_cases e : q' = q
    · subst e; rfl
    · exact absurd hq' (stageCells_disjoint c bank roundCount count fits (Ne.symm e) hx)

/-- **Staging frame.** A cell no CTA stages keeps its value. -/
theorem stage_frame (c : Bool) (bank : Nat) (count : Nat → Nat → Nat) (σ : DistState) {x : Addr}
    (hx : ∀ q, x ∉ stageCells c bank count q) : (stage c bank count σ).cell x = σ.cell x := by
  show (match (RoutedLaunch.grid 2).find? (fun q => decide (x ∈ stageCells c bank count q)) with
      | some q => stageValue c bank count σ q x
      | none => σ.cell x) = _
  rw [List.find?_eq_none.mpr (fun q _ => by simpa using hx q)]

private theorem off_stage {c : Bool} {bank : Nat} {count : Nat → Nat → Nat} {x : Addr}
    (hr : x.region ≠ ⟨"splits_src"⟩ ∧ x.region ≠ ⟨"src"⟩) (q : Route 2) : x ∉ stageCells c bank count q := by
  intro h
  rcases (mem_stageCells h).2 with ⟨_, r, _⟩ | ⟨r, _⟩
  · exact hr.1 r
  · exact hr.2 r

/-- **Staged header.** The dispatch staged state satisfies `HeaderInput`. -/
theorem stage_header (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom Bool.false bank roundCount count).FitsCapacity) (σ : DistState) :
    Delivered.HeaderInput 2 1 count (stage Bool.false bank count σ) := by
  intro q j hj
  have hx : (⟨.global q.1.val, "splits_src", q.2.val*(1+1)+j⟩ : Addr) ∈ stageCells Bool.false bank count q := by
    simp only [stageCells, stageWrites, Bool.false_eq_true, ite_false, List.map_append, List.mem_append,
      List.map_cons, List.mem_cons]
    left; interval_cases j <;> simp
  rw [stage_cell Bool.false bank roundCount count fits σ hx]
  interval_cases j <;> simp [stageValue, rowsOf, mstOf, rows_one, stored] <;> rfl

/-- **Signal words carry over.** -/
theorem stage_signals (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) (σ : DistState)
    (h : (proj c bank roundCount count).InitializedSignals σ) :
    (proj c bank roundCount count).InitializedSignals (stage c bank count σ) := by
  intro q
  rw [stage_frame c bank count σ (off_stage (by simp [GridSignals.word]))]
  exact h q

theorem stage_fresh (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) (σ : DistState)
    (h : HostReturnGrid.FreshSignals (proj c bank roundCount count) σ) :
    HostReturnGrid.FreshSignals (proj c bank roundCount count) (stage c bank count σ) := by
  intro q
  rw [stage_frame c bank count σ (off_stage (by simp [GridSignals.word]))]
  exact h q

theorem stage_join (c : Bool) (bank : Nat) (count : Nat → Nat → Nat) (σ : DistState)
    (h : HostReturnGrid.InitializedJoinWords 2 σ) :
    HostReturnGrid.InitializedJoinWords 2 (stage c bank count σ) := by
  intro d
  rw [stage_frame c bank count σ (off_stage (by simp [HostReturnGrid.joinWord]))]
  exact h d

/-- The hypotheses are satisfiable: with no rows, `FitsCapacity` holds. -/
example (c : Bool) (bank roundCount : Nat) : (geom c bank roundCount (fun _ _ => 0)).FitsCapacity := by
  intro s d
  show HostLayout.rows 1 (fun _ _ => 0) s d ≤ 4
  rw [rows_one]; omega

end

#axiomsClean stageCells_source
#axiomsClean stageCells_disjoint
#axiomsClean stageCells_apart
#axiomsClean stage_cell
#axiomsClean stage_frame
#axiomsClean stage_header
#axiomsClean stage_signals
#axiomsClean stage_fresh
#axiomsClean stage_join
#print_trust_assumptions stage_header

end VeriTile.Bench.T04.WholeInit
