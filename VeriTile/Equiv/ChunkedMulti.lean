import VeriTile.Dist.Exec
import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.Slice
import VeriTile.Equiv.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1575). Generalized multi-producer, `.shmem`/`.sys`-wait chunked overlap.

Generalizes the signed single-producer `.atomic .sys` `.eq 1` `Chunked.overlap` law
(`VeriTile.Staging.Equiv.EquivLibSpec.Chunked`, signed in #244/#1565) along two axes
needed by distributed AllGather-GEMM front ends such as Tutorial 07:

1. **Many concurrent producers:** a `MultiLayout` carries a `producers : List Cta` roster,
   and each `MultiChunk` names its own `publisher : Cta` in that roster. Distinct producer
   CTAs publish their assigned chunks concurrently in arbitrary interleavings.
2. **Generalized wait scope, comparison, and threshold:** each `MultiChunk` carries its own
   `waitCmp : Cmp` (`.eq` or `.ge`), positive threshold `waitVal : Nat` (`0 < waitVal`),
   `releaseMode : Mode`, and `acquireMode : Mode` (supporting both NVSHMEM `.shmem .release`
   / `.shmem .acquire` and CUDA `.atomic .sys .release` / `.atomic .sys .acquire`, with
   `Mode.AtomicFor` on the flag and `Mode.Pairs env.reach` on every payload word).

This module lives in the main target `VeriTileEquiv` and imports nothing from
`VeriTile.Staging.*`. Backward specialization from signed `Chunked.Layout` is proved in
the public client `tests/lean/equiv/T07ChunkedOverlap.lean`. -/

namespace VeriTile.Equiv.ChunkedMulti
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv

noncomputable section

/-! ### Core definitions -/

/-- Unsigned (#1575). One message from a designated producer CTA `publisher`, a fresh
synchronization word `flag` with generalized comparison/threshold/modes, and a
deterministic receiver computation fragment reading published payload words, local
inputs, and current outputs. -/
structure MultiChunk where
  publisher : Cta
  flag : Addr
  waitCmp : Cmp
  waitVal : Nat
  releaseMode : Mode
  acquireMode : Mode
  payload : List (Addr × MemCell)
  inputs : List Addr
  outputs : List Addr
  value : List MemCell → List MemCell → List MemCell → Fin outputs.length → MemCell

def MultiChunk.apply (c : MultiChunk) (w : CellWrites) (s : DistState) : DistState :=
  let values := c.value (c.payload.map (fun pv => s.cell pv.1)) (c.inputs.map s.cell)
    (c.outputs.map s.cell)
  (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i], values i)).foldl
    (fun t pv => w.put t pv.1 pv.2) s

structure MultiCut where
  compute : List MultiChunk
  issue : Option (Event × AccessValue)

def awaitChunk (c : MultiChunk) (before : List MultiChunk) : MultiCut :=
  ⟨before, some (.wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue)⟩

def publish (chunks : List MultiChunk) : List MultiCut := chunks.flatMap fun c =>
  c.payload.map (fun pv => ⟨[], some (.access .store pv.1 .plain, .store pv.2)⟩) ++
    [⟨[], some (.bump ⟨.word c.flag, .set, c.waitVal, c.releaseMode⟩, .noValue)⟩]

/-- The chunk acquired at the previous cut executes before the next wait. -/
def eager (before : List MultiChunk) : List MultiChunk → List MultiCut
  | [] => [⟨before, none⟩]
  | c :: cs => awaitChunk c before :: eager [c] cs

/-- The same fragments execute in source order after every publication arrives. -/
def delayed (cs : List MultiChunk) : List MultiCut :=
  cs.map (awaitChunk · []) ++ [⟨cs, none⟩]

/-- Unsigned (#1575). Multi-producer chunked layout: a finite roster of producer CTAs
publishing chunks concurrently to one receiver CTA. -/
structure MultiLayout where
  producers : List Cta
  receiver : Cta
  chunks : List MultiChunk

/-- Chunks published by a given producer CTA, preserving layout order. -/
def MultiLayout.chunksFor (q : MultiLayout) (pub : Cta) : List MultiChunk :=
  q.chunks.filter fun c => decide (c.publisher = pub)

def MultiCut.segment (b : MultiCut) (w : CellWrites) (a : Agent) : Segment where
  agent := a
  run s := some (b.compute.foldl (fun t c => c.apply w t) s)
  reads _ := {p | ∃ c ∈ b.compute, p ∈ c.payload.map Prod.fst ++ c.inputs ++ c.outputs}
  writes _ := {p | ∃ c ∈ b.compute, p ∈ c.outputs}

def idleSegment (a : Agent) : Segment where
  agent := a
  run s := some s
  reads _ := ∅
  writes _ := ∅

def program (xs : List MultiCut) (w : CellWrites) (a : Agent) : AgentProgram Nat where
  segment i := match xs[i]? with
    | some b => b.segment w a
    | none => idleSegment a
  next i _ := match xs[i]? >>= MultiCut.issue with
    | some (e, v) => .emitGroup ⟨a, e, v⟩ [] (fun _ => i + 1)
    | none => .finish

def MultiLayout.launch (q : MultiLayout) (env : Launch P) (consumer : List MultiCut) : Launch Nat where
  program a := program (if a = .cta q.receiver then consumer
    else match a with
      | .cta pub => if pub ∈ q.producers then publish (q.chunksFor pub) else []
      | _ => []) env.cells a
  start a := if a = .cta q.receiver ∨ (q.producers.any fun p => decide (a = .cta p))
    then some 0 else none
  symm := env.symm
  reach := env.reach
  gridRank := env.gridRank
  abstractInitial := env.abstractInitial
  roster := env.roster
  cells := env.cells

/-- Unsigned (#1575). Well-formedness of a multi-producer chunked layout under ambient
launch environment `env` and initial state `s`. -/
structure MultiLayout.Valid (q : MultiLayout) (env : Launch P) (s : DistState) : Prop where
  canonicalWrites : env.cells.put = DistState.putCell
  producersNodup : q.producers.Nodup
  different : q.receiver ∉ q.producers
  chunkPublisher : ∀ c ∈ q.chunks, c.publisher ∈ q.producers
  dims : (∀ p ∈ q.producers, p.pid.length = env.gridRank p.rank) ∧
    q.receiver.pid.length = env.gridRank q.receiver.rank
  waitCondition : ∀ c ∈ q.chunks, (c.waitCmp = .eq ∨ c.waitCmp = .ge) ∧ 0 < c.waitVal
  modeAtomic : ∀ c ∈ q.chunks,
    Mode.AtomicFor (.cta c.publisher) (.cta q.receiver) c.releaseMode c.acquireMode
  modePairs : ∀ c ∈ q.chunks, ∀ pv ∈ c.payload,
    Mode.Pairs env.reach pv.1 (.cta c.publisher) (.cta q.receiver) c.releaseMode c.acquireMode
  fresh : (q.chunks.flatMap (fun c => c.flag :: c.payload.map Prod.fst)).Nodup
  separate : ∀ c ∈ q.chunks, ∀ p ∈ c.outputs ++ c.inputs,
    p ∉ q.chunks.flatMap (fun d => d.flag :: d.payload.map Prod.fst)
  outputVisible : ∀ c ∈ q.chunks, ∀ p ∈ c.outputs, ViewName.Visible (.cta q.receiver) p
  initial : ∀ c ∈ q.chunks, s.cell c.flag = .of .nat 0
  shared : ∀ c ∈ q.chunks, ∀ p ∈ c.flag :: c.payload.map Prod.fst,
    (∃ rank, p.space = .global rank) ∧
    AccessibleAt env.symm (.cta c.publisher) p ∧ AccessibleAt env.symm (.cta q.receiver) p
  localCells : ∀ c ∈ q.chunks, ∀ p ∈ c.inputs ++ c.outputs,
    AccessibleAt env.symm (.cta q.receiver) p

/-! ### Canonical memory semantics (public for clients) -/

def putAll (ws : List (Addr × MemCell)) (t : DistState) : DistState :=
  ws.foldl (fun t pv => t.putCell pv.1 pv.2) t

def chunkItems (c : MultiChunk) : List (Addr × MemCell) :=
  c.payload ++ [(c.flag, .of .nat c.waitVal)]

def publishedState (cs : List MultiChunk) (s : DistState) : DistState :=
  putAll (cs.flatMap chunkItems) s

def applyCanonical (c : MultiChunk) (t : DistState) : DistState :=
  putAll (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i],
    c.value (c.payload.map (fun pv => t.cell pv.1)) (c.inputs.map t.cell)
      (c.outputs.map t.cell) i)) t

def applyAll (L : List MultiChunk) (t : DistState) : DistState :=
  L.foldl (fun t c => applyCanonical c t) t

def finalState (cs : List MultiChunk) (s : DistState) : DistState :=
  applyAll cs (publishedState cs s)

theorem putAll_frame {ws : List (Addr × MemCell)} {p : Addr} (h : p ∉ ws.map Prod.fst)
    (A : DistState) : (putAll ws A).cell p = A.cell p := by
  induction ws generalizing A with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [putAll, List.foldl_cons] at ih ⊢
    rw [ih h.2]
    exact DistState.cell_putCell_ne _ h.1 _

theorem putAll_cell (ws : List (Addr × MemCell)) (A B : DistState) (p : Addr) :
    (putAll ws A).cell p = if p ∈ ws.map Prod.fst then (putAll ws B).cell p else A.cell p := by
  induction ws generalizing A B with
  | nil => simp [putAll]
  | cons x xs ih =>
    simp only [putAll, List.foldl_cons] at ih ⊢
    rw [ih (A.putCell x.1 x.2) (B.putCell x.1 x.2)]
    by_cases hx : p ∈ xs.map Prod.fst
    · simp [hx]
    · by_cases e : p = x.1
      · subst e
        have := putAll_frame hx (B.putCell x.1 x.2)
        simp only [putAll] at this
        simp [hx, this]
      · simp [hx, e, DistState.cell_putCell_ne _ e]

theorem putAll_mem {ws : List (Addr × MemCell)} (nd : (ws.map Prod.fst).Nodup)
    {pv : Addr × MemCell} (h : pv ∈ ws) (A : DistState) : (putAll ws A).cell pv.1 = pv.2 := by
  induction ws generalizing A with
  | nil => cases h
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at nd
    rcases List.mem_cons.mp h with rfl | h
    · have := putAll_frame nd.1 (A.putCell pv.1 pv.2)
      simp only [putAll, List.foldl_cons] at this ⊢
      rw [this]; simp
    · have := ih nd.2 h (A.putCell x.1 x.2)
      simpa only [putAll, List.foldl_cons] using this

theorem ofFn_fst (c : MultiChunk) (f : Fin c.outputs.length → MemCell) :
    (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i], f i)).map Prod.fst = c.outputs := by
  rw [List.map_ofFn]
  exact List.ofFn_getElem

theorem applyCanonical_frame {c : MultiChunk} {p : Addr} (h : p ∉ c.outputs) (t : DistState) :
    (applyCanonical c t).cell p = t.cell p := by
  unfold applyCanonical
  exact putAll_frame (by rwa [ofFn_fst]) t

theorem applyCanonical_mem {c : MultiChunk} (nd : c.outputs.Nodup) (i : Fin c.outputs.length)
    (t : DistState) :
    (applyCanonical c t).cell c.outputs[i] =
      c.value (c.payload.map (fun pv => t.cell pv.1)) (c.inputs.map t.cell)
        (c.outputs.map t.cell) i := by
  unfold applyCanonical
  have hnd : ((List.ofFn fun j : Fin c.outputs.length => (c.outputs[j],
      c.value (c.payload.map (fun pv => t.cell pv.1)) (c.inputs.map t.cell)
        (c.outputs.map t.cell) j)).map Prod.fst).Nodup := by
    rwa [ofFn_fst]
  exact putAll_mem hnd (List.mem_ofFn.mpr ⟨i, rfl⟩) t

theorem applyAll_frame (L : List MultiChunk) {p : Addr} (h : p ∉ L.flatMap MultiChunk.outputs)
    (A : DistState) : (applyAll L A).cell p = A.cell p := by
  induction L generalizing A with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.flatMap_cons, List.mem_append, not_or] at h
    simp only [applyAll, List.foldl_cons] at ih ⊢
    rw [ih h.2, applyCanonical_frame h.1]

/-! ### Proof of multi-producer generalized overlap -/

namespace Proof

private theorem apply_canon {w : CellWrites} (hw : w.put = DistState.putCell) (c : MultiChunk) :
    c.apply w = applyCanonical c := by
  funext t
  simp only [applyCanonical, MultiChunk.apply, hw]
  rfl

private def foot (c : MultiChunk) : List Addr :=
  c.payload.map Prod.fst ++ c.inputs ++ c.outputs

private theorem applyCanonical_agree (c : MultiChunk) {A B : DistState}
    (agree : ∀ p ∈ foot c, A.cell p = B.cell p) (p : Addr) :
    (applyCanonical c A).cell p = if p ∈ c.outputs then (applyCanonical c B).cell p else A.cell p := by
  have vals : (c.payload.map (fun pv => A.cell pv.1)) = c.payload.map (fun pv => B.cell pv.1) ∧
      c.inputs.map A.cell = c.inputs.map B.cell ∧ c.outputs.map A.cell = c.outputs.map B.cell := by
    refine ⟨List.map_congr_left fun pv h => agree _ ?_, List.map_congr_left fun x h => agree _ ?_,
      List.map_congr_left fun x h => agree _ ?_⟩
    · simp only [foot, List.mem_append, List.mem_map]; exact .inl (.inl ⟨pv, h, rfl⟩)
    · simp only [foot, List.mem_append]; exact .inl (.inr h)
    · simp only [foot, List.mem_append]; exact .inr h
  unfold applyCanonical
  rw [vals.1, vals.2.1, vals.2.2, putAll_cell _ A B, ofFn_fst]

private theorem applyAll_agree (L : List MultiChunk) {A B : DistState}
    (agree : ∀ p ∈ L.flatMap foot, A.cell p = B.cell p) (p : Addr) :
    (applyAll L A).cell p = if p ∈ L.flatMap MultiChunk.outputs then (applyAll L B).cell p else A.cell p := by
  induction L generalizing A B with
  | nil => simp [applyAll]
  | cons c cs ih =>
    have first := applyCanonical_agree c (A := A) (B := B)
      (fun p hp => agree p (List.mem_append_left _ hp))
    have rest := ih (A := applyCanonical c A) (B := applyCanonical c B) (by
      intro x hx
      rw [first x]
      split
      · rfl
      · rename_i hc
        rw [applyCanonical_frame hc]
        exact agree x (List.mem_append_right _ hx))
    simp only [applyAll, List.foldl_cons] at rest ⊢
    rw [rest]
    by_cases ho : p ∈ cs.flatMap MultiChunk.outputs
    · simp [ho]
    · have fr := applyAll_frame cs ho (applyCanonical c B)
      simp only [applyAll] at fr
      by_cases hc : p ∈ c.outputs
      · simp [ho, hc, first, fr]
      · simp [ho, hc, first, List.flatMap_cons]

/-! ### Address facts from `MultiLayout.Valid` -/

private def words (c : MultiChunk) : List Addr := c.flag :: c.payload.map Prod.fst

private def Pub (cs : List MultiChunk) (p : Addr) : Prop := ∃ c ∈ cs, p ∈ words c

private theorem sameChunk {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) {c d : MultiChunk}
    (hc : c ∈ cs) (hd : d ∈ cs) {p : Addr} (pc : p ∈ words c) (pd : p ∈ words d) : c = d := by
  by_contra ne
  obtain ⟨-, pw⟩ := List.nodup_flatMap.mp fresh
  exact (List.Pairwise.forall (fun _ _ h => h.symm) pw hc hd ne) pc pd

private theorem wordsNodup {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) {c : MultiChunk}
    (hc : c ∈ cs) : (words c).Nodup := (List.nodup_flatMap.mp fresh).1 c hc

private theorem flag_not_payload {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) {c d : MultiChunk}
    (hc : c ∈ cs) (hd : d ∈ cs) : c.flag ∉ d.payload.map Prod.fst := by
  intro h
  have := sameChunk fresh hc hd (by simp [words]) (List.mem_cons_of_mem _ h)
  subst this
  exact (List.nodup_cons.mp (wordsNodup fresh hc)).1 h

private theorem payload_value {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) {c d : MultiChunk}
    (hc : c ∈ cs) (hd : d ∈ cs) {pv pv' : Addr × MemCell} (h : pv ∈ c.payload) (h' : pv' ∈ d.payload)
    (same : pv.1 = pv'.1) : c = d ∧ pv = pv' := by
  have cd := sameChunk fresh hc hd (List.mem_cons_of_mem _ (List.mem_map_of_mem h))
    (same ▸ List.mem_cons_of_mem _ (List.mem_map_of_mem h'))
  subst cd
  exact ⟨rfl, List.inj_on_of_nodup_map (List.nodup_cons.mp (wordsNodup fresh hc)).2 h h' same⟩

private theorem chunksFor_mem {q : MultiLayout} {pub : Cta} {c : MultiChunk} :
    c ∈ q.chunksFor pub ↔ c ∈ q.chunks ∧ c.publisher = pub := by
  simp [MultiLayout.chunksFor]

private theorem sublist_flatMap {α β : Type} {l₁ l₂ : List α} (h : l₁.Sublist l₂)
    (f : α → List β) : (l₁.flatMap f).Sublist (l₂.flatMap f) := by
  induction h with
  | slnil => exact .slnil
  | cons a _ ih =>
    simp only [List.flatMap_cons]
    exact ih.trans (List.sublist_append_right _ _)
  | cons₂ a _ ih =>
    simp only [List.flatMap_cons]
    exact List.Sublist.append (List.Sublist.refl _) ih

private theorem chunksFor_fresh {q : MultiLayout} (fresh : (q.chunks.flatMap words).Nodup) (pub : Cta) :
    ((q.chunksFor pub).flatMap words).Nodup :=
  fresh.sublist (sublist_flatMap List.filter_sublist words)

/-! ### Publisher items -/

private inductive PubItem where
  | store (p : Addr) (v : MemCell)
  | bump (f : Addr) (val : Nat) (m : Mode)

private def PubItem.addr : PubItem → Addr
  | .store p _ => p
  | .bump f _ _ => f

private def PubItem.cell : PubItem → MemCell
  | .store _ v => v
  | .bump _ val _ => .of .nat val

private def PubItem.cut : PubItem → MultiCut
  | .store p v => ⟨[], some (.access .store p .plain, .store v)⟩
  | .bump f val m => ⟨[], some (.bump ⟨.word f, .set, val, m⟩, .noValue)⟩

private def PubItem.em (a : Agent) : PubItem → Emission
  | .store p v => ⟨a, .access .store p .plain, .store v⟩
  | .bump f val m => ⟨a, .bump ⟨.word f, .set, val, m⟩, .noValue⟩

private theorem PubItem.cut_issue (a : Agent) (x : PubItem) :
    x.cut.issue = some ((x.em a).event, (x.em a).data) := by
  cases x <;> rfl

private def items (c : MultiChunk) : List PubItem :=
  c.payload.map (fun pv => .store pv.1 pv.2) ++ [.bump c.flag c.waitVal c.releaseMode]

private def allItems (cs : List MultiChunk) : List PubItem := cs.flatMap items

private theorem publish_eq (cs : List MultiChunk) : publish cs = (allItems cs).map PubItem.cut := by
  simp [publish, allItems, items, List.map_flatMap, PubItem.cut, Function.comp_def]

private theorem items_addr_perm (c : MultiChunk) :
    List.Perm ((items c).map PubItem.addr) (words c) := by
  simp only [items, words, PubItem.addr, List.map_append, List.map_map, List.map_cons, List.map_nil]
  exact List.perm_append_singleton _ _

private theorem allItems_addr_nodup {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) :
    ((allItems cs).map PubItem.addr).Nodup := by
  rw [allItems, List.map_flatMap]
  exact (List.Perm.flatMap_left cs fun c _ => items_addr_perm c).nodup_iff.mpr fresh

private theorem allItems_nodup {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) :
    (allItems cs).Nodup := List.Nodup.of_map _ (allItems_addr_nodup fresh)

private theorem allItems_pair_eq (cs : List MultiChunk) :
    (allItems cs).map (fun x => (x.addr, x.cell)) = cs.flatMap chunkItems := by
  simp only [allItems, items, PubItem.addr, PubItem.cell, List.map_flatMap,
    List.map_append, List.map_map, List.map_cons, List.map_nil, Function.comp_def]
  congr 1; funext c; simp [chunkItems]

private theorem before_of_append {X Y Z : List PubItem} (hX : X = Y ++ Z) (nd : X.Nodup)
    {a b : PubItem} (ha : a ∈ Y) (hb : b ∈ Z) {i j : Nat} {hi : i < X.length} {hj : j < X.length}
    (ei : X[i] = a) (ej : X[j] = b) : i < j := by
  subst hX
  have disj := (List.nodup_append.mp nd).2.2
  have iY : i < Y.length := by
    by_contra ge
    rw [List.getElem_append_right (by omega)] at ei
    exact disj _ ha _ (ei ▸ List.getElem_mem ..) rfl
  have jZ : Y.length ≤ j := by
    by_contra lt
    rw [List.getElem_append_left (by omega)] at ej
    exact disj _ (ej ▸ List.getElem_mem ..) _ hb rfl
  omega

private theorem item_order {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup) {c : MultiChunk}
    (hc : c ∈ cs) {pv : Addr × MemCell} (hpv : pv ∈ c.payload) {i j : Nat}
    {hi : i < (allItems cs).length} {hj : j < (allItems cs).length}
    (ei : (allItems cs)[i] = .store pv.1 pv.2)
    (ej : (allItems cs)[j] = .bump c.flag c.waitVal c.releaseMode) : i < j := by
  obtain ⟨A, B, eq⟩ := List.append_of_mem hc
  refine before_of_append (Y := A.flatMap items ++ c.payload.map (fun pv => PubItem.store pv.1 pv.2))
    (Z := PubItem.bump c.flag c.waitVal c.releaseMode :: B.flatMap items) ?_ (allItems_nodup fresh)
    ?_ ?_ ei ej
  · simp [allItems, eq, items, List.flatMap_append]
  · exact List.mem_append_right _ (List.mem_map_of_mem hpv)
  · exact List.mem_cons_self ..

private theorem item_cases {cs : List MultiChunk} {x : PubItem} (hx : x ∈ allItems cs) :
    (∃ c ∈ cs, ∃ pv ∈ c.payload, x = .store pv.1 pv.2) ∨
      ∃ c ∈ cs, x = .bump c.flag c.waitVal c.releaseMode := by
  obtain ⟨c, hc, hx⟩ := List.mem_flatMap.mp hx
  simp only [items, List.mem_append, List.mem_map, List.mem_singleton] at hx
  rcases hx with ⟨pv, hpv, rfl⟩ | rfl
  · exact .inl ⟨c, hc, pv, hpv, rfl⟩
  · exact .inr ⟨c, hc, rfl⟩

private theorem item_pub {cs : List MultiChunk} {x : PubItem} (hx : x ∈ allItems cs) :
    Pub cs x.addr := by
  rcases item_cases hx with ⟨c, hc, pv, hpv, rfl⟩ | ⟨c, hc, rfl⟩
  · exact ⟨c, hc, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
  · exact ⟨c, hc, List.mem_cons_self ..⟩

private theorem payload_item {cs : List MultiChunk} {c : MultiChunk} (hc : c ∈ cs)
    {pv : Addr × MemCell} (h : pv ∈ c.payload) :
    PubItem.store pv.1 pv.2 ∈ allItems cs :=
  List.mem_flatMap.mpr ⟨c, hc, List.mem_append_left _
    (List.mem_map_of_mem (f := fun pv : Addr × MemCell => PubItem.store pv.1 pv.2) h)⟩

private theorem flag_item {cs : List MultiChunk} {c : MultiChunk} (hc : c ∈ cs) :
    PubItem.bump c.flag c.waitVal c.releaseMode ∈ allItems cs :=
  List.mem_flatMap.mpr ⟨c, hc, List.mem_append_right _ (List.mem_singleton_self _)⟩

/-! ### Consumers -/

private def waitIssue (c : MultiChunk) : Event × AccessValue :=
  (.wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue)

private structure Consumer (cs : List MultiChunk) (C : List MultiCut) : Prop where
  length : C.length = cs.length + 1
  issue : ∀ r (h : r < C.length), C[r].issue = cs[r]?.map waitIssue
  flat : C.flatMap MultiCut.compute = cs
  before : ∀ r (h : r < C.length), ∀ c ∈ C[r].compute, ∃ r' < r, cs[r']? = some c

private theorem eager_shape (b cs : List MultiChunk) :
    (eager b cs).length = cs.length + 1 ∧
    (∀ r (h : r < (eager b cs).length), (eager b cs)[r].issue = cs[r]?.map waitIssue) ∧
    (eager b cs).flatMap MultiCut.compute = b ++ cs ∧
    ∀ r (h : r < (eager b cs).length),
      (eager b cs)[r].compute = if r = 0 then b else (cs[r - 1]?).toList := by
  induction cs generalizing b with
  | nil =>
    refine ⟨rfl, fun r h => ?_, by simp [eager], fun r h => ?_⟩
    · have : r = 0 := by simp [eager] at h; omega
      subst this; rfl
    · have : r = 0 := by simp [eager] at h; omega
      subst this; rfl
  | cons c cs ih =>
    obtain ⟨len, iss, flat, comp⟩ := ih [c]
    refine ⟨by simp [eager, len], fun r h => ?_, by simp [eager, flat, awaitChunk], fun r h => ?_⟩
    · cases r with
      | zero => rfl
      | succ r => simpa [eager] using iss r (by simpa [eager] using h)
    · cases r with
      | zero => rfl
      | succ r =>
        simp only [eager, List.getElem_cons_succ]
        rw [comp r (by simpa [eager] using h)]
        cases r <;> simp

private theorem eager_consumer (cs : List MultiChunk) : Consumer cs (eager [] cs) := by
  obtain ⟨len, iss, flat, comp⟩ := eager_shape [] cs
  refine ⟨len, iss, by simpa using flat, fun r h c hc => ?_⟩
  rw [comp r h] at hc
  cases r with
  | zero => simp at hc
  | succ r =>
    simp only [Nat.add_one_ne_zero, if_false, Nat.add_sub_cancel, Option.mem_toList] at hc
    exact ⟨r, by omega, hc⟩

private theorem delayed_consumer (cs : List MultiChunk) : Consumer cs (delayed cs) := by
  refine ⟨by simp [delayed], fun r h => ?_, by simp [delayed, awaitChunk], fun r h c hc => ?_⟩
  · simp only [delayed, List.length_append, List.length_map, List.length_singleton] at h
    by_cases lt : r < cs.length
    · simp only [delayed]
      rw [List.getElem_append_left (by simpa using lt)]
      simp [awaitChunk, waitIssue, List.getElem?_eq_getElem lt]
    · obtain rfl : r = cs.length := by omega
      simp [delayed, List.getElem_append_right]
  · simp only [delayed, List.length_append, List.length_map, List.length_singleton] at h
    by_cases lt : r < cs.length
    · simp only [delayed] at hc
      rw [List.getElem_append_left (by simpa using lt)] at hc
      simp [awaitChunk] at hc
    · obtain rfl : r = cs.length := by omega
      simp [delayed, List.getElem_append_right] at hc
      obtain ⟨r', h', e⟩ := List.mem_iff_getElem.mp hc
      exact ⟨r', h', by simp [h', e]⟩

/-! ### Program counters -/

private def stg (xs : List MultiCut) (a : Agent) (n : Nat) : Option (Cursor Nat) :=
  if n % 2 = 0 then some (.ready (n / 2))
  else (xs[n / 2]? >>= MultiCut.issue).map fun ev => .waiting ⟨a, ev.1, ev.2⟩ [] (fun _ => n / 2 + 1)

private theorem next_cursor (xs : List MultiCut) (w : CellWrites) (a : Agent) (i : Nat) (σ : DistState) :
    ((program xs w a).next i σ).cursor = stg xs a (2 * i + 1) := by
  have h1 : (2 * i + 1) % 2 = 1 := by omega
  have h2 : (2 * i + 1) / 2 = i := by omega
  simp only [stg, h1, h2, one_ne_zero, if_false, program]
  cases h : xs[i]? >>= MultiCut.issue with
  | none => simp [Next.cursor]
  | some ev => simp [Next.cursor]

private theorem stg_ready {xs : List MultiCut} {a : Agent} {n pc : Nat}
    (h : stg xs a n = some (.ready pc)) : n % 2 = 0 ∧ pc = n / 2 := by
  unfold stg at h
  split at h
  · cases h; exact ⟨by assumption, rfl⟩
  · cases e : xs[n / 2]? >>= MultiCut.issue <;> simp [e] at h

private theorem stg_waiting {xs : List MultiCut} {a : Agent} {n : Nat} {h : Emission} {t k}
    (e : stg xs a n = some (.waiting h t k)) : n % 2 = 1 ∧ ∃ ev, xs[n / 2]? >>= MultiCut.issue = some ev ∧
      h = ⟨a, ev.1, ev.2⟩ ∧ t = [] ∧ k = fun _ => n / 2 + 1 := by
  unfold stg at e
  split at e
  · cases e
  · cases i : xs[n / 2]? >>= MultiCut.issue with
    | none => simp [i] at e
    | some ev =>
      simp only [i, Option.map_some, Option.some.injEq, Cursor.waiting.injEq] at e
      obtain ⟨rfl, rfl, rfl⟩ := e
      exact ⟨by omega, ev, rfl, rfl, rfl, rfl⟩

private theorem stg_none {xs : List MultiCut} {a : Agent} {n : Nat} (e : stg xs a n = none) :
    n % 2 = 1 ∧ xs[n / 2]? >>= MultiCut.issue = none := by
  unfold stg at e
  split at e
  · cases e
  · cases i : xs[n / 2]? >>= MultiCut.issue with
    | none => exact ⟨by omega, rfl⟩
    | some ev => simp [i] at e

/-! ### Occurrences and invariant -/

private def storeOcc (a : Agent) (pv : Addr × MemCell) : Occurrence :=
  .issued a ⟨a, .access .store pv.1 .plain, .store pv.2⟩

private def bumpOcc (c : MultiChunk) : Occurrence :=
  .issued (.cta c.publisher) ⟨.cta c.publisher, .bump ⟨.word c.flag, .set, c.waitVal, c.releaseMode⟩, .noValue⟩

private def waitOcc (a : Agent) (c : MultiChunk) : Occurrence :=
  .issued a ⟨a, .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue⟩

private def segOcc (a : Agent) (b : MultiCut) : Occurrence :=
  .segment a {p | ∃ c ∈ b.compute, p ∈ c.payload.map Prod.fst ++ c.inputs ++ c.outputs}
    {p | ∃ c ∈ b.compute, p ∈ c.outputs}

private theorem publish_compute {cs : List MultiChunk} {b : MultiCut} (h : b ∈ publish cs) :
    b.compute = [] := by
  rw [publish_eq] at h
  obtain ⟨x, -, rfl⟩ := List.mem_map.mp h
  cases x <;> rfl

private def rcvMem (cs : List MultiChunk) (C : List MultiCut) (s : DistState) (m : Nat) : DistState :=
  applyAll ((C.take m).flatMap MultiCut.compute) (publishedState cs s)

private def Cls (q : MultiLayout) (C : List MultiCut) (o : Occurrence) : Prop :=
  ((∃ pub ∈ q.producers, ∃ R W, o = .segment (.cta pub) R W ∧ ∀ p, p ∉ R ∧ p ∉ W) ∨
    (∃ c ∈ q.chunks, ∃ pv ∈ c.payload, o = storeOcc (.cta c.publisher) pv) ∨
    (∃ c ∈ q.chunks, o = bumpOcc c)) ∨
  ((∃ b ∈ C, o = segOcc (.cta q.receiver) b) ∨
    (∃ c ∈ q.chunks, o = waitOcc (.cta q.receiver) c))

private structure Inv (q : MultiLayout) (C : List MultiCut) (s : DistState) (t : Dist.Config Nat)
    (np : Cta → Nat) (nr : Nat) : Prop where
  pcP : ∀ pub ∈ q.producers, t.pc (.cta pub) = stg (publish (q.chunksFor pub)) (.cta pub) (np pub)
  pcR : t.pc (.cta q.receiver) = stg C (.cta q.receiver) nr
  pcO : ∀ a, (∀ pub ∈ q.producers, a ≠ .cta pub) → a ≠ .cta q.receiver → t.pc a = none
  bP : ∀ pub ∈ q.producers, np pub ≤ 2 * (allItems (q.chunksFor pub)).length + 1
  bR : nr ≤ 2 * q.chunks.length + 1
  pend : t.pending = []
  cls : ∀ o ∈ t.history, Cls q C o
  firedP : ∀ pub ∈ q.producers, ∀ i (hi : i < (allItems (q.chunksFor pub)).length), i < np pub / 2 →
    .issued (.cta pub) ((allItems (q.chunksFor pub))[i].em (.cta pub)) ∈ t.history
  onlyP : ∀ pub ∈ q.producers, ∀ x, .issued (.cta pub) x ∈ t.history →
    ∃ i, ∃ hi : i < (allItems (q.chunksFor pub)).length,
      i < np pub / 2 ∧ x = (allItems (q.chunksFor pub))[i].em (.cta pub)
  firedR : ∀ r c, r < nr / 2 → q.chunks[r]? = some c → waitOcc (.cta q.receiver) c ∈ t.history
  segWait : ∀ (y : Nat) R W, t.history[y]? = some (Occurrence.segment (.cta q.receiver) R W) →
    ∀ c ∈ q.chunks, ∀ p ∈ c.payload.map Prod.fst, p ∈ R →
      ∃ j < y, t.history[j]? = some (waitOcc (.cta q.receiver) c)
  waitBump : ∀ (j : Nat) c, c ∈ q.chunks → t.history[j]? = some (waitOcc (.cta q.receiver) c) →
    ∃ i < j, t.history[i]? = some (bumpOcc c)
  storeFirst : ∀ (x i : Nat) c pv, c ∈ q.chunks → pv ∈ c.payload →
    t.history[x]? = some (storeOcc (.cta c.publisher) pv) →
    t.history[i]? = some (bumpOcc c) → x < i
  bumpOnce : ∀ (i i' : Nat) c, c ∈ q.chunks →
    t.history[i]? = some (bumpOcc c) →
    t.history[i']? = some (bumpOcc c) → i = i'
  memFlag : ∀ c ∈ q.chunks,
    (bumpOcc c ∈ t.history → t.mem.cell c.flag = .of .nat c.waitVal) ∧
    (bumpOcc c ∉ t.history → t.mem.cell c.flag = s.cell c.flag)
  memPay : ∀ c ∈ q.chunks, ∀ pv ∈ c.payload,
    (storeOcc (.cta c.publisher) pv ∈ t.history → t.mem.cell pv.1 = pv.2) ∧
    (storeOcc (.cta c.publisher) pv ∉ t.history → t.mem.cell pv.1 = s.cell pv.1)
  memRest : ∀ p, ¬ Pub q.chunks p → t.mem.cell p = (rcvMem q.chunks C s ((nr + 1) / 2)).cell p

private theorem publishedState_frame {cs : List MultiChunk} {p : Addr} (h : ¬ Pub cs p) (s : DistState) :
    (publishedState cs s).cell p = s.cell p := by
  unfold publishedState
  rw [← allItems_pair_eq]
  apply putAll_frame
  simp only [List.map_map, Function.comp_def]
  intro mem
  obtain ⟨x, hx, e⟩ := List.mem_map.mp mem
  exact h (e ▸ item_pub hx)

private theorem publishedState_item {cs : List MultiChunk} (fresh : (cs.flatMap words).Nodup)
    {x : PubItem} (hx : x ∈ allItems cs) (s : DistState) :
    (publishedState cs s).cell x.addr = x.cell := by
  unfold publishedState
  rw [← allItems_pair_eq]
  exact putAll_mem (ws := (allItems cs).map fun y => (y.addr, y.cell)) (pv := (x.addr, x.cell))
    (by simpa [List.map_map, Function.comp_def] using allItems_addr_nodup fresh)
    (List.mem_map_of_mem hx) s

private theorem initial_inv {P : Type} (q : MultiLayout) (env : Launch P) (C : List MultiCut)
    (s : DistState) :
    Inv q C s ((q.launch env C).initial s) (fun _ => 0) 0 := by
  refine ⟨?_, ?_, ?_, fun _ _ => by omega, by omega, rfl, by simp [Launch.initial],
    fun _ _ _ _ h => by omega, fun _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ h => by omega, fun _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ h => by simp [Launch.initial] at h, fun _ _ _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ => ⟨fun h => by simp [Launch.initial] at h, fun _ => rfl⟩,
    fun _ _ _ _ => ⟨fun h => by simp [Launch.initial] at h, fun _ => rfl⟩, fun p hp => ?_⟩
  · intro pub hpub
    have hmem : q.producers.any (fun p => decide (Agent.cta pub = Agent.cta p)) = true :=
      List.any_eq_true.mpr ⟨pub, hpub, by simp⟩
    simp only [Launch.initial, MultiLayout.launch, hmem, or_true, ite_true, Option.map_some, stg,
      Nat.zero_mod, Nat.zero_div]
  · simp [Launch.initial, MultiLayout.launch, stg]
  · intro a h1 h2
    have hnone : q.producers.any (fun p => decide (a = Agent.cta p)) = false := by
      rw [List.any_eq_false]
      intro p hp
      simp [h1 p hp]
    simp only [Launch.initial, MultiLayout.launch, h2, hnone, or_self, Bool.false_eq_true,
      ite_false, Option.map_none]
  · simp only [rcvMem, Nat.zero_add, Nat.reduceDiv, List.take_zero, List.flatMap_nil]
    exact (publishedState_frame hp s).symm

/-! ### History extension helpers -/

private theorem get_snoc {h : List Occurrence} {o o' : Occurrence} {y : Nat}
    (e : (h ++ [o])[y]? = some o') : (y < h.length ∧ h[y]? = some o') ∨ (y = h.length ∧ o' = o) := by
  rw [List.getElem?_append] at e
  split at e
  · exact .inl ⟨by assumption, e⟩
  · rename_i ge
    rw [List.getElem?_singleton] at e
    split at e
    · cases e; exact .inr ⟨by omega, rfl⟩
    · cases e

private theorem lt_of_get {h : List Occurrence} {o : Occurrence} {y : Nat} (e : h[y]? = some o) :
    y < h.length := (List.getElem?_eq_some_iff.mp e).1

private theorem get_old {h : List Occurrence} {o o' : Occurrence} {y : Nat} (e : h[y]? = some o') :
    (h ++ [o])[y]? = some o' := by
  rw [List.getElem?_append_left (lt_of_get e)]; exact e

private theorem exists_get {h : List Occurrence} {o : Occurrence} (m : o ∈ h) :
    ∃ i : Nat, h[i]? = some o := by
  obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.mp m
  exact ⟨i, by simp [hi, e]⟩

private theorem seg_issued {h : List Occurrence} {a b : Agent} {R W : Set Addr} {x : Emission} :
    Occurrence.issued a x ∈ h ++ [.segment b R W] ↔ Occurrence.issued a x ∈ h := by
  simp

private theorem seg_waitBump {q : MultiLayout} {h : List Occurrence} {a : Agent} {R W : Set Addr}
    (old : ∀ (j : Nat) c, c ∈ q.chunks → h[j]? = some (waitOcc (.cta q.receiver) c) →
      ∃ i < j, h[i]? = some (bumpOcc c)) :
    ∀ (j : Nat) c, c ∈ q.chunks → (h ++ [.segment a R W])[j]? = some (waitOcc (.cta q.receiver) c) →
      ∃ i < j, (h ++ [.segment a R W])[i]? = some (bumpOcc c) := by
  intro j c hc e
  rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
  · obtain ⟨i, lt, e'⟩ := old j c hc e; exact ⟨i, lt, get_old e'⟩
  · cases e

private theorem seg_storeFirst {q : MultiLayout} {h : List Occurrence} {a : Agent} {R W : Set Addr}
    (old : ∀ (x i : Nat) c pv, c ∈ q.chunks → pv ∈ c.payload →
      h[x]? = some (storeOcc (.cta c.publisher) pv) → h[i]? = some (bumpOcc c) → x < i) :
    ∀ (x i : Nat) c pv, c ∈ q.chunks → pv ∈ c.payload →
      (h ++ [.segment a R W])[x]? = some (storeOcc (.cta c.publisher) pv) →
      (h ++ [.segment a R W])[i]? = some (bumpOcc c) → x < i := by
  intro x i c pv hc hpv ex ei
  rcases get_snoc ex with ⟨_, ex⟩ | ⟨_, ex⟩
  · rcases get_snoc ei with ⟨_, ei⟩ | ⟨_, ei⟩
    · exact old x i c pv hc hpv ex ei
    · cases ei
  · cases ex

private theorem seg_bumpOnce {q : MultiLayout} {h : List Occurrence} {a : Agent} {R W : Set Addr}
    (old : ∀ (i i' : Nat) c, c ∈ q.chunks → h[i]? = some (bumpOcc c) → h[i']? = some (bumpOcc c) → i = i') :
    ∀ (i i' : Nat) c, c ∈ q.chunks → (h ++ [.segment a R W])[i]? = some (bumpOcc c) →
      (h ++ [.segment a R W])[i']? = some (bumpOcc c) → i = i' := by
  intro i i' c hc e e'
  rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
  · rcases get_snoc e' with ⟨_, e'⟩ | ⟨_, e'⟩
    · exact old i i' c hc e e'
    · cases e'
  · cases e

private def extend (t : Dist.Config Nat) (m : DistState) (o : Occurrence) (a : Agent)
    (c : Option (Cursor Nat)) : Dist.Config Nat :=
  { t with mem := m, history := t.history ++ [o], pc := Function.update t.pc a c }

@[simp] private theorem extend_mem (t : Dist.Config Nat) m o a c : (extend t m o a c).mem = m := rfl
@[simp] private theorem extend_history (t : Dist.Config Nat) m o a c :
    (extend t m o a c).history = t.history ++ [o] := rfl
@[simp] private theorem extend_pc (t : Dist.Config Nat) m o a c :
    (extend t m o a c).pc = Function.update t.pc a c := rfl
@[simp] private theorem extend_pending (t : Dist.Config Nat) m o a c :
    (extend t m o a c).pending = t.pending := rfl

private theorem issued_other {h : List Occurrence} {a b : Agent} {x y : Emission} (ne : a ≠ b) :
    Occurrence.issued a x ∈ h ++ [.issued b y] ↔ Occurrence.issued a x ∈ h := by
  simp [ne]

/-! ### Launch program lemmas -/

section Launch
variable {P : Type} {q : MultiLayout} {env : Launch P} {C : List MultiCut} {s : DistState}

private theorem prog_rcv : (q.launch env C).program (.cta q.receiver) =
    program C env.cells (.cta q.receiver) := by
  simp [MultiLayout.launch]

private theorem prog_pub {pub : Cta} (hdiff : q.receiver ∉ q.producers) (hpub : pub ∈ q.producers) :
    (q.launch env C).program (.cta pub) = program (publish (q.chunksFor pub)) env.cells (.cta pub) := by
  have hne : pub ≠ q.receiver := fun h => hdiff (h ▸ hpub)
  simp [MultiLayout.launch, hne, hpub]

private theorem prog_other {a : Agent} (h1 : ∀ pub ∈ q.producers, a ≠ .cta pub)
    (h2 : a ≠ .cta q.receiver) :
    (q.launch env C).program a = program [] env.cells a := by
  cases a with
  | cta c =>
    have hnot : c ∉ q.producers := fun h => h1 c h rfl
    simp [MultiLayout.launch, h2, hnot]
  | rank _ | group _ _ | thread _ _ _ =>
    simp [MultiLayout.launch, h2]

private theorem pub_segment (pub : Cta) (pc : Nat) (σ : DistState) :
    ((program (publish (q.chunksFor pub)) env.cells (.cta pub)).segment pc).run σ = some σ ∧
    (∀ p, p ∉ ((program (publish (q.chunksFor pub)) env.cells (.cta pub)).segment pc).reads σ ∧
      p ∉ ((program (publish (q.chunksFor pub)) env.cells (.cta pub)).segment pc).writes σ) ∧
    ((program (publish (q.chunksFor pub)) env.cells (.cta pub)).segment pc).agent = .cta pub := by
  simp only [program]
  cases e : (publish (q.chunksFor pub))[pc]? with
  | none => exact ⟨rfl, fun _ => ⟨id, id⟩, rfl⟩
  | some b =>
    have comp := publish_compute (List.mem_of_getElem? e)
    refine ⟨?_, fun _ => ⟨?_, ?_⟩, rfl⟩ <;> simp [MultiCut.segment, comp]

private theorem rcv_segment (hw : env.cells.put = DistState.putCell) {pc : Nat} (lt : pc < C.length)
    (σ : DistState) :
    (program C env.cells (.cta q.receiver)).segment pc = C[pc].segment env.cells (.cta q.receiver) ∧
    (C[pc].segment env.cells (.cta q.receiver)).run σ = some (applyAll C[pc].compute σ) := by
  refine ⟨by simp [program, List.getElem?_eq_getElem lt], ?_⟩
  simp only [MultiCut.segment, applyAll, apply_canon hw]

private theorem notPub_of_local (hv : q.Valid env s) {c : MultiChunk} (hc : c ∈ q.chunks) {p : Addr}
    (hp : p ∈ c.outputs ∨ p ∈ c.inputs) : ¬ Pub q.chunks p := by
  rintro ⟨d, hd, hw⟩
  exact hv.separate c hc p (by simp only [List.mem_append]; exact hp)
    (List.mem_flatMap.mpr ⟨d, hd, hw⟩)

private theorem compute_mem (hc : Consumer q.chunks C) {r : Nat} (hr : r < C.length)
    {c : MultiChunk} (h : c ∈ C[r].compute) : c ∈ q.chunks := by
  rw [← hc.flat]; exact List.mem_flatMap.mpr ⟨_, List.getElem_mem hr, h⟩

private theorem taken_mem (hc : Consumer q.chunks C) (m : Nat) {c : MultiChunk}
    (h : c ∈ (C.take m).flatMap MultiCut.compute) : c ∈ q.chunks := by
  rw [← hc.flat]
  obtain ⟨b, hb, h⟩ := List.mem_flatMap.mp h
  exact List.mem_flatMap.mpr ⟨b, List.mem_of_mem_take hb, h⟩

private theorem pub_not_output (hv : q.Valid env s) {L : List MultiChunk}
    (sub : ∀ c ∈ L, c ∈ q.chunks) {p : Addr} (hp : Pub q.chunks p) :
    p ∉ L.flatMap MultiChunk.outputs := by
  intro m
  obtain ⟨c, hc, ho⟩ := List.mem_flatMap.mp m
  exact notPub_of_local hv (sub c hc) (.inl ho) hp

private theorem rcvMem_pub (hv : q.Valid env s) (hc : Consumer q.chunks C) (m : Nat) {p : Addr}
    (hp : Pub q.chunks p) : (rcvMem q.chunks C s m).cell p = (publishedState q.chunks s).cell p :=
  applyAll_frame _ (pub_not_output hv (fun _ h => taken_mem hc m h) hp) _

private theorem rcvMem_succ {m : Nat} (lt : m < C.length) :
    rcvMem q.chunks C s (m + 1) = applyAll C[m].compute (rcvMem q.chunks C s m) := by
  unfold rcvMem applyAll
  rw [List.take_add_one, List.getElem?_eq_getElem lt]
  simp only [Option.toList_some, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.foldl_append]

private theorem bump_item {pub : Cta} {x : PubItem} {c : MultiChunk}
    (e : x.em (.cta pub) = ⟨.cta pub, .bump ⟨.word c.flag, .set, c.waitVal, c.releaseMode⟩, .noValue⟩) :
    x = .bump c.flag c.waitVal c.releaseMode := by
  cases x with
  | store _ _ => simp [PubItem.em] at e
  | bump f val m =>
    simp [PubItem.em] at e
    obtain ⟨rfl, rfl, rfl⟩ := e
    rfl

private theorem store_item {pub : Cta} {x : PubItem} {pv : Addr × MemCell}
    (e : x.em (.cta pub) = ⟨.cta pub, .access .store pv.1 .plain, .store pv.2⟩) :
    x = .store pv.1 pv.2 := by
  cases x with
  | store p v =>
    simp [PubItem.em] at e
    obtain ⟨rfl, rfl⟩ := e
    rfl
  | bump _ _ _ => simp [PubItem.em] at e

private theorem stores_of_bump (hv : q.Valid env s) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) {c : MultiChunk} (hc : c ∈ q.chunks) (hb : bumpOcc c ∈ t.history) :
    ∀ pv ∈ c.payload, storeOcc (.cta c.publisher) pv ∈ t.history := by
  intro pv hpv
  have hpub : c.publisher ∈ q.producers := hv.chunkPublisher c hc
  have hcf : c ∈ q.chunksFor c.publisher := chunksFor_mem.mpr ⟨hc, rfl⟩
  obtain ⟨i, hi, lt, e⟩ := I.onlyP c.publisher hpub _ hb
  have ei := bump_item e.symm
  obtain ⟨k, hk, ek⟩ := List.mem_iff_getElem.mp (payload_item hcf hpv)
  have hlt := item_order (chunksFor_fresh hv.fresh c.publisher) hcf hpv ek ei
  have m := I.firedP c.publisher hpub k hk (by omega)
  rw [ek] at m
  exact m

/-! ### Step preservation of `Inv` -/

private theorem inv_pubSeg {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) (hdiff : q.receiver ∉ q.producers) {pub : Cta} (hpub : pub ∈ q.producers)
    (even : np pub % 2 = 0) {R W : Set Addr} (empty : ∀ p, p ∉ R ∧ p ∉ W) :
    Inv q C s (extend t t.mem (.segment (.cta pub) R W) (.cta pub)
      (stg (publish (q.chunksFor pub)) (.cta pub) (np pub + 1)))
      (Function.update np pub (np pub + 1)) nr := by
  have hne : (Agent.cta q.receiver) ≠ .cta pub := fun e => hdiff ((Agent.cta.inj e) ▸ hpub)
  have half : (np pub + 1) / 2 = np pub / 2 := by omega
  refine ⟨fun pub' hpub' => ?_, by simp [Function.update_of_ne hne, I.pcR],
    fun a h1 h2 => by simp [Function.update_of_ne (h1 pub hpub), I.pcO a h1 h2],
    fun pub' hpub' => ?_, I.bR, I.pend,
    fun o ho => ?_, fun pub' hpub' i hi lt => ?_, fun pub' hpub' x hx => ?_,
    fun r c lt e => List.mem_append_left _ (I.firedR r c lt e), fun y R' W' e => ?_,
    seg_waitBump I.waitBump, seg_storeFirst I.storeFirst, seg_bumpOnce I.bumpOnce,
    fun c hc => ?_, fun c hc pv hpv => ?_, fun p hp => I.memRest p hp⟩
  · by_cases heq : pub' = pub
    · subst heq; simp
    · simp [Function.update_of_ne heq, Function.update_of_ne (fun h => heq (Agent.cta.inj h)), I.pcP pub' hpub']
  · by_cases heq : pub' = pub
    · subst heq; simp; have := I.bP pub' hpub'; omega
    · simp [Function.update_of_ne heq, I.bP pub' hpub']
  · rcases List.mem_append.mp ho with ho | ho
    · exact I.cls o ho
    · rw [List.mem_singleton.mp ho]; exact .inl (.inl ⟨pub, hpub, R, W, rfl, empty⟩)
  · by_cases heq : pub' = pub
    · subst heq
      simp only [Function.update_self, half] at lt
      exact List.mem_append_left _ (I.firedP pub' hpub' i hi lt)
    · simp only [Function.update_of_ne heq] at lt
      exact List.mem_append_left _ (I.firedP pub' hpub' i hi lt)
  · obtain ⟨i, hi, lt, e⟩ := I.onlyP pub' hpub' x (seg_issued.mp hx)
    by_cases heq : pub' = pub
    · subst heq; exact ⟨i, hi, by simp [half, lt], e⟩
    · exact ⟨i, hi, by simp [Function.update_of_ne heq, lt], e⟩
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · intro c hc p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R' W' e c hc p hp hR
      exact ⟨j, lt, get_old ej⟩
    · simp only [Occurrence.segment.injEq] at e; exact absurd e.1 hne
  · simpa only [bumpOcc, extend_history, extend_mem, seg_issued] using I.memFlag c hc
  · simpa only [storeOcc, extend_history, extend_mem, seg_issued] using I.memPay c hc pv hpv

private theorem inv_rcvSeg (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) (even : nr % 2 = 0) (lt : nr / 2 < C.length) :
    Inv q C s (extend t (applyAll C[nr / 2].compute t.mem) (segOcc (.cta q.receiver) C[nr / 2])
      (.cta q.receiver) (stg C (.cta q.receiver) (nr + 1))) np (nr + 1) := by
  have half : (nr + 1) / 2 = nr / 2 := by omega
  have half2 : (nr + 1 + 1) / 2 = nr / 2 + 1 := by omega
  have sub : ∀ c ∈ C[nr / 2].compute, c ∈ q.chunks := fun c h => compute_mem hc lt h
  have pubFrame : ∀ p, Pub q.chunks p → (applyAll C[nr / 2].compute t.mem).cell p = t.mem.cell p :=
    fun p hp => applyAll_frame _ (pub_not_output hv sub hp) _
  have awaited : ∀ c ∈ C[nr / 2].compute, ∃ j < t.history.length,
      t.history[j]? = some (waitOcc (.cta q.receiver) c) := by
    intro c h
    obtain ⟨r', lt', e⟩ := hc.before _ lt c h
    obtain ⟨j, ej⟩ := exists_get (I.firedR r' c lt' e)
    exact ⟨j, lt_of_get ej, ej⟩
  have published : ∀ c ∈ C[nr / 2].compute, ∀ pv ∈ c.payload, t.mem.cell pv.1 = pv.2 := by
    intro c h pv hpv
    obtain ⟨j, -, ej⟩ := awaited c h
    obtain ⟨i, -, ei⟩ := I.waitBump j c (sub c h) ej
    exact (I.memPay c (sub c h) pv hpv).1
      (stores_of_bump hv I (sub c h) (List.mem_of_getElem? ei) pv hpv)
  refine ⟨fun pub hpub => ?_, by simp, fun a h1 h2 => by simp [Function.update_of_ne h2, I.pcO a h1 h2],
    I.bP, by have := I.bR; omega, I.pend,
    fun o ho => ?_, fun pub hpub i hi lt => List.mem_append_left _ (I.firedP pub hpub i hi lt),
    fun pub hpub x hx => I.onlyP pub hpub x (seg_issued.mp hx),
    fun r c lt e => List.mem_append_left _ (I.firedR r c (half ▸ lt) e), fun y R' W' e => ?_,
    seg_waitBump I.waitBump, seg_storeFirst I.storeFirst, seg_bumpOnce I.bumpOnce,
    fun c hc' => ?_, fun c hc' pv hpv => ?_, fun p hp => ?_⟩
  · have hne : (Agent.cta pub) ≠ .cta q.receiver := fun e => hv.different ((Agent.cta.inj e) ▸ hpub)
    simp [Function.update_of_ne hne, I.pcP pub hpub]
  · rcases List.mem_append.mp ho with ho | ho
    · exact I.cls o ho
    · rw [List.mem_singleton.mp ho]; exact .inr (.inl ⟨_, List.getElem_mem lt, rfl⟩)
  · rcases get_snoc e with ⟨_, e⟩ | ⟨ey, e⟩
    · intro c hc' p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R' W' e c hc' p hp hR
      exact ⟨j, lt, get_old ej⟩
    · intro c hc' p hp hR
      simp only [segOcc, Occurrence.segment.injEq] at e
      obtain ⟨-, rfl, -⟩ := e
      obtain ⟨d, hd, hpd⟩ := hR
      have dpay : p ∈ d.payload.map Prod.fst := by
        simp only [List.mem_append] at hpd
        rcases hpd with (h | h) | h
        · exact h
        · exact absurd ⟨c, hc', List.mem_cons_of_mem _ hp⟩ (notPub_of_local hv (sub d hd) (.inr h))
        · exact absurd ⟨c, hc', List.mem_cons_of_mem _ hp⟩ (notPub_of_local hv (sub d hd) (.inl h))
      have := sameChunk hv.fresh (sub d hd) hc' (List.mem_cons_of_mem _ dpay)
        (List.mem_cons_of_mem _ hp)
      subst this
      obtain ⟨j, lt, ej⟩ := awaited d hd
      exact ⟨j, ey ▸ lt, get_old ej⟩
  · have := I.memFlag c hc'
    simp only [bumpOcc, segOcc, extend_history, extend_mem, seg_issued] at this ⊢
    rw [pubFrame _ ⟨c, hc', List.mem_cons_self ..⟩]
    exact this
  · have := I.memPay c hc' pv hpv
    simp only [storeOcc, segOcc, extend_history, extend_mem, seg_issued] at this ⊢
    rw [pubFrame _ ⟨c, hc', List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩]
    exact this
  · simp only [half2, extend_mem]
    rw [rcvMem_succ lt]
    rw [applyAll_agree _ (A := t.mem) (B := rcvMem q.chunks C s (nr / 2)) ?_ p]
    · split
      · rfl
      · rename_i ho
        rw [applyAll_frame _ ho, ← half]; exact I.memRest p hp
    · intro x hx
      obtain ⟨c, hcc, hx⟩ := List.mem_flatMap.mp hx
      simp only [foot, List.mem_append] at hx
      rcases hx with (hx | hx) | hx
      · obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp hx
        rw [published c hcc pv hpv, rcvMem_pub hv hc _ ⟨c, sub c hcc,
          List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩]
        exact (publishedState_item hv.fresh (payload_item (sub c hcc) hpv) s).symm
      · rw [← half]; exact I.memRest x (notPub_of_local hv (sub c hcc) (.inr hx))
      · rw [← half]; exact I.memRest x (notPub_of_local hv (sub c hcc) (.inl hx))

private theorem fire_one {l : Launch Nat} {a : Agent} {m : Machine} {x : Emission} {final : Machine}
    {vals : List (Option MemCell)} (g : FireGroup l a m [x] final vals) :
    ∃ mem pend v, Fire l m x mem pend v ∧ final = ⟨mem, m.history ++ [.issued a x], pend⟩ := by
  cases g with
  | cons _ _ _ fire rest => cases rest; exact ⟨_, _, _, fire, rfl⟩

private theorem fire_item (hw : env.cells.put = DistState.putCell) {pub : Cta} {x : PubItem}
    {m : Machine} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (f : Fire (q.launch env C) m (x.em (.cta pub)) mem pend v) :
    mem = m.mem.putCell x.addr x.cell ∧ pend = m.pending := by
  cases x with
  | store p val => cases f; exact ⟨by rw [← hw]; rfl, rfl⟩
  | bump f' val mode => cases f; exact ⟨by rw [← hw]; rfl, rfl⟩

private theorem pub_waiting {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) {pub : Cta} (hpub : pub ∈ q.producers)
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : t.pc (.cta pub) = some (.waiting h tl k)) :
    np pub % 2 = 1 ∧ ∃ hi : np pub / 2 < (allItems (q.chunksFor pub)).length,
      h = (allItems (q.chunksFor pub))[np pub / 2].em (.cta pub) ∧ tl = [] ∧
      k = fun _ => np pub / 2 + 1 := by
  rw [I.pcP pub hpub] at atPC
  obtain ⟨odd, ev, e, rfl, rfl, rfl⟩ := stg_waiting atPC
  refine ⟨odd, ?_⟩
  rw [publish_eq, List.getElem?_map] at e
  cases ex : (allItems (q.chunksFor pub))[np pub / 2]? with
  | none => simp [ex] at e
  | some x =>
    obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp ex
    have e2 : (allItems (q.chunksFor pub))[np pub / 2].cut.issue = some ev := by simpa [ex] using e
    rw [PubItem.cut_issue (.cta pub)] at e2
    cases e2
    refine ⟨hi, ?_, rfl, rfl⟩
    cases (allItems (q.chunksFor pub))[np pub / 2] <;> rfl

private theorem rcv_waiting (hc : Consumer q.chunks C) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : t.pc (.cta q.receiver) = some (.waiting h tl k)) :
    nr % 2 = 1 ∧ ∃ c, q.chunks[nr / 2]? = some c ∧
      h = ⟨.cta q.receiver, .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue⟩ ∧
      tl = [] ∧ k = fun _ => nr / 2 + 1 := by
  rw [I.pcR] at atPC
  obtain ⟨odd, ev, e, rfl, rfl, rfl⟩ := stg_waiting atPC
  refine ⟨odd, ?_⟩
  cases ec : C[nr / 2]? with
  | none => simp [ec] at e
  | some b =>
    obtain ⟨hb, rfl⟩ := List.getElem?_eq_some_iff.mp ec
    have e2 : C[nr / 2].issue = some ev := by simpa [ec] using e
    rw [hc.issue _ hb] at e2
    cases e' : q.chunks[nr / 2]? with
    | none => simp [e'] at e2
    | some c =>
      simp only [e', Option.map_some, Option.some.injEq] at e2
      subst e2
      exact ⟨c, rfl, rfl, rfl, rfl⟩

private theorem inv_pubFire (hv : q.Valid env s) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) {pub : Cta} (hpub : pub ∈ q.producers) (odd : np pub % 2 = 1)
    (hi : np pub / 2 < (allItems (q.chunksFor pub)).length) :
    Inv q C s
      (extend t (t.mem.putCell (allItems (q.chunksFor pub))[np pub / 2].addr
        (allItems (q.chunksFor pub))[np pub / 2].cell)
        (.issued (.cta pub) ((allItems (q.chunksFor pub))[np pub / 2].em (.cta pub)))
        (.cta pub) (some (.ready (np pub / 2 + 1))))
      (Function.update np pub (np pub + 1)) nr := by
  have hne : (Agent.cta q.receiver) ≠ .cta pub := fun e => hv.different ((Agent.cta.inj e) ▸ hpub)
  have fresh := hv.fresh
  have freshPub := chunksFor_fresh fresh pub
  have half : (np pub + 1) / 2 = np pub / 2 + 1 := by omega
  set W := allItems (q.chunksFor pub) with hW
  set x := W[np pub / 2] with hx
  have xmem : x ∈ W := List.getElem_mem hi
  have xpub : Pub q.chunks x.addr := by
    rcases item_cases xmem with ⟨c, hc, pv, hpv, ex⟩ | ⟨c, hc, ex⟩
    · rw [ex]; exact ⟨c, (chunksFor_mem.mp hc).1, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
    · rw [ex]; exact ⟨c, (chunksFor_mem.mp hc).1, List.mem_cons_self ..⟩
  set o : Occurrence := .issued (.cta pub) (x.em (.cta pub)) with ho
  have notWait : ∀ c, o ≠ waitOcc (.cta q.receiver) c := by
    intro c e; simp only [ho, waitOcc, Occurrence.issued.injEq] at e; exact hne e.1.symm
  have fresh_index : ∀ k (hk : k < W.length), k < np pub / 2 → W[k] ≠ x := by
    intro k hk lt e
    have := (List.Nodup.getElem_inj_iff (allItems_nodup freshPub)).mp (e.trans hx)
    omega
  have bumpNew : ∀ c, o = bumpOcc c → c.publisher = pub ∧ x = .bump c.flag c.waitVal c.releaseMode := by
    intro c e
    simp only [ho, bumpOcc, Occurrence.issued.injEq] at e
    obtain ⟨h1, h2⟩ := e
    have hp : c.publisher = pub := (Agent.cta.inj h1).symm
    subst hp
    exact ⟨rfl, bump_item h2⟩
  have storeNew : ∀ (c : MultiChunk) pv, o = storeOcc (.cta c.publisher) pv →
      c.publisher = pub ∧ x = .store pv.1 pv.2 := by
    intro c pv e
    simp only [ho, storeOcc, Occurrence.issued.injEq] at e
    obtain ⟨h1, h2⟩ := e
    have hp : c.publisher = pub := (Agent.cta.inj h1).symm
    subst hp
    exact ⟨rfl, store_item h2⟩
  have oldBump : ∀ c, c.publisher = pub → bumpOcc c ∈ t.history →
      ∃ k, ∃ hk : k < W.length, k < np pub / 2 ∧ W[k] = .bump c.flag c.waitVal c.releaseMode := by
    intro c hp m
    rw [bumpOcc, hp] at m
    obtain ⟨k, hk, lt, e⟩ := I.onlyP pub hpub _ m
    exact ⟨k, hk, lt, bump_item e.symm⟩
  refine ⟨fun pub' hpub' => ?_, by simp [Function.update_of_ne hne, I.pcR],
    fun a h1 h2 => by simp [Function.update_of_ne (h1 pub hpub), I.pcO a h1 h2],
    fun pub' hpub' => ?_, I.bR, I.pend,
    fun o' ho' => ?_, fun pub' hpub' i hi' lt => ?_, fun pub' hpub' x' hx' => ?_,
    fun r c lt e => List.mem_append_left _ (I.firedR r c lt e), fun y R W' e => ?_,
    fun j c hc e => ?_, fun xi i c pv hc hpv ex ei => ?_, fun i i' c hc e e' => ?_,
    fun c hc => ?_, fun c hc pv hpv => ?_, fun p hp => ?_⟩
  · by_cases heq : pub' = pub
    · subst heq; simp [stg, half, show (np pub' + 1) % 2 = 0 by omega]
    · simp [Function.update_of_ne heq, Function.update_of_ne (fun h => heq (Agent.cta.inj h)), I.pcP pub' hpub']
  · by_cases heq : pub' = pub
    · subst heq; simp; have := I.bP pub' hpub'; omega
    · simp [Function.update_of_ne heq, I.bP pub' hpub']
  · rcases List.mem_append.mp ho' with ho' | ho'
    · exact I.cls o' ho'
    · rw [List.mem_singleton.mp ho']
      rcases item_cases xmem with ⟨c, hc, pv, hpv, e⟩ | ⟨c, hc, e⟩
      · obtain ⟨hcm, hcp⟩ := chunksFor_mem.mp hc
        exact .inl (.inr (.inl ⟨c, hcm, pv, hpv, by rw [ho, e, hcp]; rfl⟩))
      · obtain ⟨hcm, hcp⟩ := chunksFor_mem.mp hc
        exact .inl (.inr (.inr ⟨c, hcm, by rw [ho, e, bumpOcc, hcp]; rfl⟩))
  · simp only [extend_history]
    by_cases heq : pub' = pub
    · subst heq
      simp only [Function.update_self, half] at lt
      rcases Nat.lt_or_ge i (np pub' / 2) with lt' | ge
      · exact List.mem_append_left _ (I.firedP pub' hpub' i hi' lt')
      · obtain rfl : i = np pub' / 2 := by omega
        exact List.mem_append_right _ (List.mem_singleton_self _)
    · simp only [Function.update_of_ne heq] at lt
      exact List.mem_append_left _ (I.firedP pub' hpub' i hi' lt)
  · simp only [extend_history, List.mem_append, List.mem_singleton] at hx'
    by_cases heq : pub' = pub
    · subst heq
      rcases hx' with hx' | hx'
      · obtain ⟨i, hi', lt, e⟩ := I.onlyP pub' hpub' x' hx'
        exact ⟨i, hi', by simp [half]; omega, e⟩
      · simp only [ho, Occurrence.issued.injEq] at hx'
        exact ⟨np pub' / 2, hi, by simp [half], hx'.2⟩
    · rcases hx' with hx' | hx'
      · obtain ⟨i, hi', lt, e⟩ := I.onlyP pub' hpub' x' hx'
        exact ⟨i, hi', by simp [Function.update_of_ne heq, lt], e⟩
      · simp only [ho, Occurrence.issued.injEq] at hx'
        exact absurd (Agent.cta.inj hx'.1) heq
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · intro c hc p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R W' e c hc p hp hR
      exact ⟨j, lt, get_old ej⟩
    · simp [ho] at e
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · obtain ⟨i, lt, ei⟩ := I.waitBump j c hc e; exact ⟨i, lt, get_old ei⟩
    · exact absurd e.symm (notWait c)
  · simp only [extend_history] at ex ei
    rcases get_snoc ex with ⟨xlt, ex1⟩ | ⟨xeq, ex1⟩
    · rcases get_snoc ei with ⟨_, ei1⟩ | ⟨ieq, _⟩
      · exact I.storeFirst xi i c pv hc hpv ex1 ei1
      · omega
    · obtain ⟨hcp, xe⟩ := storeNew c pv ex1.symm
      rcases get_snoc ei with ⟨_, ei1⟩ | ⟨_, ei1⟩
      · obtain ⟨k, hk, lt, ek⟩ := oldBump c hcp (List.mem_of_getElem? ei1)
        have hcf : c ∈ q.chunksFor pub := chunksFor_mem.mpr ⟨hc, hcp⟩
        have := item_order freshPub hcf hpv (hx.symm.trans xe) ek
        omega
      · rw [← ex1] at ei1; simp [storeOcc, bumpOcc] at ei1
  · simp only [extend_history] at e e'
    rcases get_snoc e with ⟨_, e1⟩ | ⟨ieq, e1⟩
    · rcases get_snoc e' with ⟨_, e2⟩ | ⟨_, e2⟩
      · exact I.bumpOnce i i' c hc e1 e2
      · obtain ⟨hcp, xe⟩ := bumpNew c e2.symm
        obtain ⟨k, hk, lt, ek⟩ := oldBump c hcp (List.mem_of_getElem? e1)
        exact absurd (ek.trans xe.symm) (fresh_index k hk lt)
    · rcases get_snoc e' with ⟨_, e2⟩ | ⟨ieq', _⟩
      · obtain ⟨hcp, xe⟩ := bumpNew c e1.symm
        obtain ⟨k, hk, lt, ek⟩ := oldBump c hcp (List.mem_of_getElem? e2)
        exact absurd (ek.trans xe.symm) (fresh_index k hk lt)
      · omega
  · simp only [extend_history, extend_mem]
    by_cases hf : x.addr = c.flag
    · have hcx : c.publisher = pub ∧ x = .bump c.flag c.waitVal c.releaseMode := by
        rcases item_cases xmem with ⟨d, hd, pv, hpv, e⟩ | ⟨d, hd, e⟩
        · rw [e] at hf
          exact absurd (hf ▸ List.mem_map_of_mem hpv) (flag_not_payload fresh hc (chunksFor_mem.mp hd).1)
        · rw [e] at hf
          have hdcm := (chunksFor_mem.mp hd).1
          have hflag : d.flag = c.flag := hf
          have hcd : d = c := sameChunk fresh hdcm hc (p := d.flag) (by simp [words])
            (by rw [hflag]; simp [words])
          subst hcd
          exact ⟨(chunksFor_mem.mp hd).2, e⟩
      have oe : o = bumpOcc c := by rw [ho, hcx.2, bumpOcc, hcx.1]; rfl
      rw [hcx.2]
      exact ⟨fun _ => by simp [PubItem.addr, PubItem.cell],
        fun h => absurd (List.mem_append_right t.history (List.mem_singleton.mpr oe.symm)) h⟩
    · rw [DistState.cell_putCell_ne _ (Ne.symm hf)]
      have : bumpOcc c ∈ t.history ++ [o] ↔ bumpOcc c ∈ t.history := by
        simp only [List.mem_append, List.mem_singleton, or_iff_left_iff_imp]
        intro e
        have hx' := (bumpNew c e.symm).2
        exact absurd (by rw [hx']; rfl) hf
      rw [this]; exact I.memFlag c hc
  · simp only [extend_history, extend_mem]
    by_cases hf : x.addr = pv.1
    · have hcx : c.publisher = pub ∧ x = .store pv.1 pv.2 := by
        rcases item_cases xmem with ⟨d, hd, pv', hpv', e⟩ | ⟨d, hd, e⟩
        · rw [e] at hf
          obtain ⟨hdcm, hdp⟩ := chunksFor_mem.mp hd
          obtain ⟨rfl, rfl⟩ := payload_value fresh hdcm hc hpv' hpv hf
          exact ⟨hdp, e⟩
        · rw [e] at hf
          have hdcm := (chunksFor_mem.mp hd).1
          have hf' : d.flag = pv.1 := hf
          exact absurd (by rw [hf']; exact List.mem_map_of_mem hpv) (flag_not_payload fresh hdcm hc)
      have oe : o = storeOcc (.cta c.publisher) pv := by rw [ho, hcx.2, storeOcc, hcx.1]; rfl
      rw [hcx.2]
      exact ⟨fun _ => by simp [PubItem.addr, PubItem.cell],
        fun h => absurd (List.mem_append_right t.history (List.mem_singleton.mpr oe.symm)) h⟩
    · rw [DistState.cell_putCell_ne _ (Ne.symm hf)]
      have : storeOcc (.cta c.publisher) pv ∈ t.history ++ [o] ↔
          storeOcc (.cta c.publisher) pv ∈ t.history := by
        simp only [List.mem_append, List.mem_singleton, or_iff_left_iff_imp]
        intro e
        have hx' := (storeNew c pv e.symm).2
        exact absurd (by rw [hx']; rfl) hf
      rw [this]; exact I.memPay c hc pv hpv
  · simp only [extend_mem]
    rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; exact xpub))]
    exact I.memRest p hp

private theorem inv_rcvFire (hv : q.Valid env s) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) (odd : nr % 2 = 1) {c : MultiChunk} (ec : q.chunks[nr / 2]? = some c)
    (bumped : bumpOcc c ∈ t.history) :
    Inv q C s (extend t t.mem (waitOcc (.cta q.receiver) c) (.cta q.receiver)
      (some (.ready (nr / 2 + 1)))) np (nr + 1) := by
  have half : (nr + 1) / 2 = nr / 2 + 1 := by omega
  have half2 : (nr + 1 + 1) / 2 = (nr + 1) / 2 := by omega
  have hc : c ∈ q.chunks := List.mem_of_getElem? ec
  have lt : nr / 2 < q.chunks.length := (List.getElem?_eq_some_iff.mp ec).1
  refine ⟨fun pub hpub => ?_, by simp [stg, half, show (nr + 1) % 2 = 0 by omega],
    fun a h1 h2 => by simp [Function.update_of_ne h2, I.pcO a h1 h2], I.bP, by omega, I.pend,
    fun o' ho' => ?_, fun pub hpub i hi lt => List.mem_append_left _ (I.firedP pub hpub i hi lt),
    fun pub hpub x hx => ?_, fun r c' lt e => ?_, fun y R W e => ?_,
    fun j c' hc' e => ?_, fun xi i c' pv hc' hpv ex ei => ?_, fun i i' c' hc' e e' => ?_,
    fun c' hc' => ?_, fun c' hc' pv hpv => ?_, fun p hp => ?_⟩
  · have hne : (Agent.cta pub) ≠ .cta q.receiver := fun e => hv.different ((Agent.cta.inj e) ▸ hpub)
    simp [Function.update_of_ne hne, I.pcP pub hpub]
  · rcases List.mem_append.mp ho' with ho' | ho'
    · exact I.cls o' ho'
    · rw [List.mem_singleton.mp ho']; exact .inr (.inr ⟨c, hc, rfl⟩)
  · have hne : (Agent.cta pub) ≠ .cta q.receiver := fun e => hv.different ((Agent.cta.inj e) ▸ hpub)
    exact I.onlyP pub hpub x ((issued_other hne).mp hx)
  · simp only [extend_history]
    rcases Nat.lt_or_ge r (nr / 2) with lt' | ge
    · exact List.mem_append_left _ (I.firedR r c' lt' e)
    · obtain rfl : r = nr / 2 := by omega
      rw [ec] at e; cases e
      exact List.mem_append_right _ (List.mem_singleton_self _)
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · intro c' hc' p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R W e c' hc' p hp hR
      exact ⟨j, lt, get_old ej⟩
    · simp [waitOcc] at e
  · simp only [extend_history] at e
    rcases get_snoc e with ⟨_, e1⟩ | ⟨jeq, e1⟩
    · obtain ⟨i, lt, ei⟩ := I.waitBump j c' hc' e1; exact ⟨i, lt, get_old ei⟩
    · simp only [waitOcc, Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq,
        Counter.word.injEq] at e1
      have hflag : c'.flag = c.flag := e1.2.2.1.1
      have hcc : c' = c := sameChunk hv.fresh hc' hc (p := c'.flag) (by simp [words])
        (by rw [hflag]; simp [words])
      subst hcc
      obtain ⟨i, ei⟩ := exists_get bumped
      exact ⟨i, jeq ▸ lt_of_get ei, get_old ei⟩
  · rcases get_snoc ex with ⟨_, ex⟩ | ⟨_, ex⟩
    · rcases get_snoc ei with ⟨_, ei⟩ | ⟨_, ei⟩
      · exact I.storeFirst xi i c' pv hc' hpv ex ei
      · simp [waitOcc, bumpOcc] at ei
    · simp [waitOcc, storeOcc] at ex
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · rcases get_snoc e' with ⟨_, e'⟩ | ⟨_, e'⟩
      · exact I.bumpOnce i i' c' hc' e e'
      · simp [waitOcc, bumpOcc] at e'
    · simp [waitOcc, bumpOcc] at e
  · have hne : (Agent.cta c'.publisher) ≠ .cta q.receiver :=
      fun e => hv.different ((Agent.cta.inj e) ▸ hv.chunkPublisher c' hc')
    simp only [extend_history, extend_mem, bumpOcc, waitOcc, issued_other hne]
    exact I.memFlag c' hc'
  · have hne : (Agent.cta c'.publisher) ≠ .cta q.receiver :=
      fun e => hv.different ((Agent.cta.inj e) ▸ hv.chunkPublisher c' hc')
    simp only [extend_history, extend_mem, storeOcc, waitOcc, issued_other hne]
    exact I.memPay c' hc' pv hpv
  · simp only [extend_mem, half2]; exact I.memRest p hp

private theorem waitCmp_not_zero {cmp : Cmp} {val : Nat} (h : (cmp = .eq ∨ cmp = .ge) ∧ 0 < val) :
    ¬ cmp.holds 0 val := by
  rcases h with ⟨rfl | rfl, hpos⟩ <;> simp [Cmp.holds] <;> omega

private theorem waitCmp_self {cmp : Cmp} {val : Nat} (h : (cmp = .eq ∨ cmp = .ge) ∧ 0 < val) :
    cmp.holds val val := by
  rcases h with ⟨rfl | rfl, _⟩ <;> simp [Cmp.holds]

private theorem sum_update_succ {L : List Cta} (nd : L.Nodup) (f : Cta → Nat) {pub : Cta}
    (hpub : pub ∈ L) :
    (L.map (Function.update f pub (f pub + 1))).sum = (L.map f).sum + 1 := by
  induction L with
  | nil => cases hpub
  | cons a tl ih =>
    simp only [List.nodup_cons] at nd
    rcases List.mem_cons.mp hpub with rfl | hmem
    · have hmap : tl.map (Function.update f pub (f pub + 1)) = tl.map f :=
        List.map_congr_left fun x hx => Function.update_of_ne (fun h => nd.1 (by rw [← h]; exact hx)) _ _
      simp only [List.map_cons, Function.update_self, List.sum_cons, hmap]
      omega
    · have hne : a ≠ pub := fun h => nd.1 (h ▸ hmem)
      simp only [List.map_cons, Function.update_of_ne hne, List.sum_cons, ih nd.2 hmem]
      omega

private theorem inv_step (hv : q.Valid env s) (hc : Consumer q.chunks C) {t t' : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) {ch : Choice}
    (st : step (q.launch env C) t ch t') :
    ∃ np' nr', Inv q C s t' np' nr' ∧
      (q.producers.map np').sum + nr' = (q.producers.map np).sum + nr + 1 := by
  have hw := hv.canonicalWrites
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    by_cases hrcv : a = .cta q.receiver
    · subst hrcv
      rw [I.pcR] at atPC
      obtain ⟨even, rfl⟩ := stg_ready atPC
      have lt : nr / 2 < C.length := by have := I.bR; have := hc.length; omega
      rw [prog_rcv] at success ⊢
      obtain ⟨segEq, run⟩ := rcv_segment (q := q) hw lt t.mem
      rw [segEq, run] at success; cases success
      refine ⟨np, nr + 1, ?_, by omega⟩
      show Inv q C s (extend t _ _ _ _) _ _
      rw [next_cursor, show 2 * (nr / 2) + 1 = nr + 1 by omega, segEq]
      exact inv_rcvSeg hv hc I even lt
    · by_cases hpub : ∃ pub ∈ q.producers, a = .cta pub
      · obtain ⟨pub, hpm, rfl⟩ := hpub
        rw [I.pcP pub hpm] at atPC
        obtain ⟨even, rfl⟩ := stg_ready atPC
        rw [prog_pub hv.different hpm] at success ⊢
        obtain ⟨run, empty, -⟩ := pub_segment (q := q) (env := env) pub (np pub / 2) t.mem
        rw [run] at success; cases success
        refine ⟨Function.update np pub (np pub + 1), nr, ?_, ?_⟩
        · show Inv q C s (extend t t.mem _ _ _) _ _
          rw [next_cursor, show 2 * (np pub / 2) + 1 = np pub + 1 by omega]
          exact inv_pubSeg I hv.different hpm even empty
        · rw [sum_update_succ hv.producersNodup np hpm]; omega
      · push Not at hpub
        rw [I.pcO a hpub hrcv] at atPC; cases atPC
  | @fire a hd tl k final values atPC owned events =>
    by_cases hrcv : a = .cta q.receiver
    · subst hrcv
      obtain ⟨odd, c, ec, rfl, rfl, rfl⟩ := rcv_waiting hc I atPC
      obtain ⟨mem, pend, v, fire, rfl⟩ := fire_one events
      cases fire with
      | wait _ _ _ _ _ old read enabled =>
        have hcm : c ∈ q.chunks := List.mem_of_getElem? ec
        have bumped : bumpOcc c ∈ t.history := by
          by_contra nb
          change (t.mem.cell c.flag).readAs .nat = some old at read
          rw [(I.memFlag c hcm).2 nb, hv.initial c hcm, MemCell.readAs_of_same] at read
          cases read
          exact waitCmp_not_zero (hv.waitCondition c hcm) enabled
        exact ⟨np, nr + 1, inv_rcvFire hv I odd ec bumped, by omega⟩
    · by_cases hpub : ∃ pub ∈ q.producers, a = .cta pub
      · obtain ⟨pub, hpm, rfl⟩ := hpub
        obtain ⟨odd, hi, rfl, rfl, rfl⟩ := pub_waiting I hpm atPC
        obtain ⟨mem, pend, v, fire, rfl⟩ := fire_one events
        obtain ⟨rfl, rfl⟩ := fire_item hw fire
        exact ⟨Function.update np pub (np pub + 1), nr, inv_pubFire hv I hpm odd hi,
          by rw [sum_update_succ hv.producersNodup np hpm]; omega⟩
      · push Not at hpub
        rw [I.pcO a hpub hrcv] at atPC; cases atPC
  | deliver outstanding =>
    rw [I.pend] at outstanding
    simp at outstanding

private theorem run_inv (hv : q.Valid env s) (hc : Consumer q.chunks C) {t f : Dist.Config Nat}
    {sched : Schedule} (run : Run (q.launch env C) t sched f) {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) :
    ∃ np' nr', Inv q C s f np' nr' := by
  induction run generalizing np nr with
  | nil => exact ⟨np, nr, I⟩
  | cons st _ ih =>
    obtain ⟨np', nr', I', -⟩ := inv_step hv hc I st
    exact ih I'

/-! ### Race freedom -/

private theorem seg_access {a : Agent} {R W : Set Addr} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (Occurrence.segment a R W).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ R) ∨ (k = .store ∧ m = .plain ∧ p ∈ W) := by
  cases k <;> cases m <;> simp_all [Occurrence.access]

private theorem poHB {l : Launch P} {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (lt : i < j) (px : x.program? = some a)
    (py : y.program? = some a) : HB l h p i j :=
  .single ⟨x, y, hx, hy, lt, .inl ⟨a, px, py⟩⟩

private theorem cls_side (hv : q.Valid env s) {o : Occurrence} (h : Cls q C o) :
    ((∃ pub ∈ q.producers, o.program? = some (.cta pub)) ∧
      ((∃ pub ∈ q.producers, ∃ R W, o = .segment (.cta pub) R W ∧ ∀ p, p ∉ R ∧ p ∉ W) ∨
       (∃ c ∈ q.chunks, ∃ pv ∈ c.payload, o = storeOcc (.cta c.publisher) pv) ∨
       (∃ c ∈ q.chunks, o = bumpOcc c))) ∨
    (o.program? = some (.cta q.receiver) ∧
      ((∃ b ∈ C, o = segOcc (.cta q.receiver) b) ∨
       (∃ c ∈ q.chunks, o = waitOcc (.cta q.receiver) c))) := by
  rcases h with (⟨pub, hpub, R, W, rfl, e⟩ | ⟨c, hc, pv, hpv, rfl⟩ | ⟨c, hc, rfl⟩) |
      (⟨b, hb, rfl⟩ | ⟨c, hc, rfl⟩)
  · exact .inl ⟨⟨pub, hpub, rfl⟩, .inl ⟨pub, hpub, R, W, rfl, e⟩⟩
  · exact .inl ⟨⟨c.publisher, hv.chunkPublisher c hc, rfl⟩, .inr (.inl ⟨c, hc, pv, hpv, rfl⟩)⟩
  · exact .inl ⟨⟨c.publisher, hv.chunkPublisher c hc, rfl⟩, .inr (.inr ⟨c, hc, rfl⟩)⟩
  · exact .inr ⟨rfl, .inl ⟨b, hb, rfl⟩⟩
  · exact .inr ⟨rfl, .inr ⟨c, hc, rfl⟩⟩

private theorem readsFrom_flag (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) {c : MultiChunk} (hcm : c ∈ q.chunks)
    {i j : Nat} (lt : i < j) (hi : t.history[i]? = some (bumpOcc c)) :
    ReadsFrom t.history i j (.word c.flag) := by
  refine ⟨lt, fun k x ik kj hk => ?_, by simp [Counter.IsBarrier]⟩
  intro kind m acc w
  have fpub : Pub q.chunks c.flag := ⟨c, hcm, List.mem_cons_self ..⟩
  rcases I.cls x (List.mem_of_getElem? hk) with (⟨_, _, R, W, rfl, e⟩ | ⟨d, hd, pv, hpv, rfl⟩ |
      ⟨d, hd, rfl⟩) | (⟨b, hb, rfl⟩ | ⟨d, hd, rfl⟩)
  · rcases seg_access acc with ⟨-, -, h⟩ | ⟨-, -, h⟩
    · exact absurd h (e _).1
    · exact absurd h (e _).2
  · simp only [storeOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
    exact absurd (acc.2.1 ▸ List.mem_map_of_mem hpv) (flag_not_payload hv.fresh hcm hd)
  · simp only [bumpOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at acc
    have hflag : c.flag = d.flag := acc.2.1
    have hcd : d = c := sameChunk hv.fresh hd hcm (p := d.flag) (by simp [words])
      (by rw [← hflag]; simp [words])
    subst hcd
    have := I.bumpOnce i k d hcm hi hk
    omega
  · rcases seg_access acc with ⟨rfl, -, -⟩ | ⟨-, -, h⟩
    · cases w
    · obtain ⟨d, hd, ho⟩ := h
      obtain ⟨r, hr, rfl⟩ := List.mem_iff_getElem.mp hb
      exact absurd fpub (notPub_of_local hv (compute_mem hc hr hd) (.inl ho))
  · simp only [waitOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
    rw [acc.1] at w; cases w

private theorem syncHB (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) {c : MultiChunk} (hcm : c ∈ q.chunks)
    {pv : Addr × MemCell} (hpv : pv ∈ c.payload) {i j : Nat} (lt : i < j)
    (hi : t.history[i]? = some (bumpOcc c))
    (hj : t.history[j]? = some (waitOcc (.cta q.receiver) c)) :
    HB (q.launch env C) t.history pv.1 i j :=
  .single ⟨_, _, hi, hj, lt, .inr (.inr (.inr (.inl ⟨_, _, .word c.flag, c.releaseMode, rfl, rfl,
    rfl, readsFrom_flag hv hc I hcm lt hi,
    .word c.flag, c.releaseMode, c.acquireMode, rfl, rfl, hv.modePairs c hcm pv hpv⟩)))⟩

private theorem prod_access_chunk (hv : q.Valid env s) {o : Occurrence} {pub : Cta}
    (hcls : Cls q C o) (hprog : o.program? = some (.cta pub)) (hpub : pub ∈ q.producers)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : o.access p k m) :
    ∃ c ∈ q.chunks, c.publisher = pub ∧ p ∈ words c := by
  have hside := (cls_side hv hcls).resolve_right fun h =>
    hv.different (Agent.cta.inj (Option.some.inj (h.1.symm.trans hprog)) ▸ hpub)
  rcases hside.2 with ⟨_, _, R, W, rfl, e⟩ | ⟨c, hc, pv, hpv, rfl⟩ | ⟨c, hc, rfl⟩
  · rcases seg_access hacc with ⟨-, -, h⟩ | ⟨-, -, h⟩
    · exact absurd h (e _).1
    · exact absurd h (e _).2
  · simp only [storeOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨-, rfl, -⟩ := hacc
    have hp : c.publisher = pub := Agent.cta.inj (Option.some.inj hprog)
    exact ⟨c, hc, hp, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
  · simp only [bumpOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    obtain ⟨-, rfl, -⟩ := hacc
    have hp : c.publisher = pub := Agent.cta.inj (Option.some.inj hprog)
    exact ⟨c, hc, hp, List.mem_cons_self ..⟩

private theorem cross (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) {a b : Nat} {xo yo : Occurrence}
    {pub : Cta} (hpub : pub ∈ q.producers) {p : Addr} {k k' : AccessKind} {m m' : Mode}
    (hx : t.history[a]? = some xo) (hy : t.history[b]? = some yo)
    (px : xo.program? = some (.cta pub)) (py : yo.program? = some (.cta q.receiver))
    (ax : xo.access p k m) (ay : yo.access p k' m')
    (nat : ¬ Mode.AtomicFor (.cta pub) (.cta q.receiver) m m') :
    a < b ∧ HB (q.launch env C) t.history p a b := by
  have fresh := hv.fresh
  have hxo := ((cls_side hv (I.cls xo (List.mem_of_getElem? hx))).resolve_right fun h =>
    hv.different (Agent.cta.inj (Option.some.inj (h.1.symm.trans px)) ▸ hpub)).2
  have hyo := ((cls_side hv (I.cls yo (List.mem_of_getElem? hy))).resolve_left fun h => by
    obtain ⟨pub', hpub', hp'⟩ := h.1
    exact hv.different (Agent.cta.inj (Option.some.inj (py.symm.trans hp')) ▸ hpub')).2
  rcases hxo with ⟨_, _, R, W, rfl, e⟩ | ⟨c, hcm, pv, hpv, rfl⟩ | ⟨c, hcm, rfl⟩
  · rcases seg_access ax with ⟨-, -, h⟩ | ⟨-, -, h⟩
    · exact absurd h (e _).1
    · exact absurd h (e _).2
  · simp only [storeOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ax
    obtain ⟨-, rfl, -⟩ := ax
    have ppub : Pub q.chunks pv.1 := ⟨c, hcm, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
    rcases hyo with ⟨bc, hb, rfl⟩ | ⟨d, hd, rfl⟩
    · obtain ⟨r, hr, rfl⟩ := List.mem_iff_getElem.mp hb
      rcases seg_access ay with ⟨-, -, hR⟩ | ⟨-, -, hW⟩
      · obtain ⟨j', j'b, ej'⟩ := I.segWait b _ _ hy c hcm pv.1 (List.mem_map_of_mem hpv) hR
        obtain ⟨i', i'j', ei'⟩ := I.waitBump j' c hcm ej'
        have ai' := I.storeFirst a i' c pv hcm hpv hx ei'
        refine ⟨by omega, .trans (.trans (poHB hx ei' ai' rfl rfl)
          (syncHB hv hc I hcm hpv i'j' ei' ej')) (poHB ej' hy j'b rfl rfl)⟩
      · obtain ⟨d, hd, ho⟩ := hW
        exact absurd ppub (notPub_of_local hv (compute_mem hc hr hd) (.inl ho))
    · simp only [waitOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ay
      obtain ⟨-, e, -⟩ := ay
      exact absurd (e ▸ List.mem_map_of_mem hpv) (flag_not_payload fresh hd hcm)
  · simp only [bumpOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at ax
    obtain ⟨-, rfl, rfl⟩ := ax
    have hcp : c.publisher = pub := Agent.cta.inj (Option.some.inj px)
    have fpub : Pub q.chunks c.flag := ⟨c, hcm, List.mem_cons_self ..⟩
    rcases hyo with ⟨bc, hb, rfl⟩ | ⟨d, hd, rfl⟩
    · obtain ⟨r, hr, rfl⟩ := List.mem_iff_getElem.mp hb
      rcases seg_access ay with ⟨-, -, ⟨d, hd, hR⟩⟩ | ⟨-, -, ⟨d, hd, hW⟩⟩
      · have hdm := compute_mem hc hr hd
        simp only [List.mem_append] at hR
        rcases hR with (h | h) | h
        · exact absurd h (flag_not_payload fresh hcm hdm)
        · exact absurd fpub (notPub_of_local hv hdm (.inr h))
        · exact absurd fpub (notPub_of_local hv hdm (.inl h))
      · exact absurd fpub (notPub_of_local hv (compute_mem hc hr hd) (.inl hW))
    · simp only [waitOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ay
      obtain ⟨-, eflag, rfl⟩ := ay
      have hcd : d = c := sameChunk fresh hd hcm (p := d.flag) (by simp [words])
        (by rw [← eflag]; simp [words])
      subst hcd
      subst hcp
      exact absurd (hv.modeAtomic d hcm) nat

private theorem scope_covers_symm {s : Scope} {a b : Agent} (h : s.covers a b) : s.covers b a := by
  cases s with
  | cta =>
    simp only [Scope.covers] at h ⊢
    exact ⟨by rw [← h.2]; exact h.1, h.2.symm⟩
  | gpu =>
    simp only [Scope.covers] at h ⊢
    exact h.symm
  | sys => trivial

private theorem modeAtomic_symm {a b : Agent} {m m' : Mode} (h : Mode.AtomicFor a b m m') :
    Mode.AtomicFor b a m' m := by
  cases m <;> cases m' <;> simp only [Mode.AtomicFor] at h ⊢
  exact ⟨scope_covers_symm h.2, scope_covers_symm h.1⟩

private theorem owner_of_cls {o : Occurrence} (h : Cls q C o) :
    ∀ a, o.program? = some a → o.owner = a := by
  rcases h with (⟨_, _, _, _, rfl, _⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, _, rfl⟩) | (⟨_, _, rfl⟩ | ⟨_, _, rfl⟩)
  all_goals intro a ha; exact Option.some.inj ha

private theorem noRace (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) : ¬ DataRace (q.launch env C) t.history := by
  rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, -, nat, nhb⟩
  have sideOf : ∀ {o}, o ∈ t.history →
      (∃ pub ∈ q.producers, o.program? = some (.cta pub)) ∨ o.program? = some (.cta q.receiver) :=
    fun h => (cls_side hv (I.cls _ h)).elim (fun h => .inl h.1) (fun h => .inr h.1)
  have hcx := I.cls x (List.mem_of_getElem? hx)
  have hcy := I.cls y (List.mem_of_getElem? hy)
  rcases sideOf (List.mem_of_getElem? hx) with ⟨pub1, hp1, px⟩ | px <;>
    rcases sideOf (List.mem_of_getElem? hy) with ⟨pub2, hp2, py⟩ | py
  · by_cases heq : pub1 = pub2
    · subst heq; exact nhb (poHB hx hy lt px py)
    · obtain ⟨c1, hc1, hcp1, hw1⟩ := prod_access_chunk hv hcx px hp1 ax
      obtain ⟨c2, hc2, hcp2, hw2⟩ := prod_access_chunk hv hcy py hp2 ay
      have hcc := sameChunk hv.fresh hc1 hc2 hw1 hw2
      subst hcc
      exact heq (hcp1.symm.trans hcp2)
  · rw [owner_of_cls hcx _ px, owner_of_cls hcy _ py] at nat
    exact nhb (cross hv hc I hp1 hx hy px py ax ay nat).2
  · rw [owner_of_cls hcx _ px, owner_of_cls hcy _ py] at nat
    have nat' : ¬ Mode.AtomicFor (.cta pub2) (.cta q.receiver) m' m :=
      fun h => nat (modeAtomic_symm h)
    have := (cross hv hc I hp2 hy hx py px ay ax nat').1
    omega
  · exact nhb (poHB hx hy lt px py)

/-! ### Footprint soundness and `SoundLaunch` -/

private theorem view_meta {σ τ : DistState} (n : τ.numRanks = σ.numRanks) (x : τ.context = σ.context)
    (a : Agent) : τ.view a = { σ.view a with mem := (τ.view a).mem } := by
  cases σ; cases τ; cases n; cases x; cases a <;> rfl

private theorem sameLocal_meta {σ τ : DistState} (n : τ.numRanks = σ.numRanks)
    (x : τ.context = σ.context) (a : Agent) : DistState.SameLocal a σ τ :=
  (view_meta n x a).symm

private theorem sameLocal_congr {a : Agent} {σ₁ σ₂ τ₁ τ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) (n₁ : τ₁.numRanks = σ₁.numRanks) (x₁ : τ₁.context = σ₁.context)
    (n₂ : τ₂.numRanks = σ₂.numRanks) (x₂ : τ₂.context = σ₂.context) :
    DistState.SameLocal a τ₁ τ₂ := by
  unfold DistState.SameLocal at h ⊢
  rw [view_meta n₁ x₁, view_meta n₂ x₂]
  exact congrArg (fun b => { b with mem := (τ₂.view a).mem }) h

private theorem stateExt {σ τ : DistState} (n : σ.numRanks = τ.numRanks) (c : σ.cell = τ.cell)
    (x : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ; cases n; cases c; cases x; rfl

private theorem setView_meta {σ τ : DistState} (n : τ.numRanks = σ.numRanks)
    (x : τ.context = σ.context) (c : Cta)
    (outside : ∀ p, ¬ ViewName.Visible (.cta c) p → τ.cell p = σ.cell p) :
    τ = σ.setView (.cta c) (τ.view (.cta c)) := by
  have self := τ.setView_view (.cta c)
  have cells : (σ.setView (.cta c) (τ.view (.cta c))).cell =
      (τ.setView (.cta c) (τ.view (.cta c))).cell := by
    funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible (.cta c) p
    · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
        DistState.cell_setSubView_of_visible _ rfl _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
        DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      exact (outside p hp).symm
  conv => lhs; rw [← self]
  revert cells
  cases σ; cases τ; cases n; cases x
  intro cells
  generalize DistState.view _ _ = b at cells ⊢
  exact stateExt rfl cells.symm rfl

private theorem putAll_meta (ws : List (Addr × MemCell)) (t : DistState) :
    (putAll ws t).numRanks = t.numRanks ∧ (putAll ws t).context = t.context := by
  induction ws generalizing t with
  | nil => exact ⟨rfl, rfl⟩
  | cons x xs ih => exact ih (t.putCell x.1 x.2)

private theorem applyAll_meta (L : List MultiChunk) (t : DistState) :
    (applyAll L t).numRanks = t.numRanks ∧ (applyAll L t).context = t.context := by
  induction L generalizing t with
  | nil => exact ⟨rfl, rfl⟩
  | cons c cs ih =>
    have one : (applyCanonical c t).numRanks = t.numRanks ∧ (applyCanonical c t).context = t.context :=
      putAll_meta _ _
    exact ⟨(ih (applyCanonical c t)).1.trans one.1, (ih (applyCanonical c t)).2.trans one.2⟩

private theorem cut_sound {w : CellWrites} (hw : w.put = DistState.putCell) (b : MultiCut) (c : Cta)
    (vis : ∀ d ∈ b.compute, ∀ p ∈ d.outputs, ViewName.Visible (.cta c) p) :
    (b.segment w (.cta c)).FootprintSound := by
  have run : ∀ σ, (b.segment w (.cta c)).run σ = some (applyAll b.compute σ) := by
    intro σ; simp only [MultiCut.segment, applyAll, apply_canon hw]
  constructor
  · intro σ σ' h p hp
    rw [run] at h; cases h
    exact applyAll_frame _ (fun m => hp (List.mem_flatMap.mp m)) σ
  · intro σ σ' h
    rw [run] at h; cases h
    obtain ⟨n, x⟩ := applyAll_meta b.compute σ
    refine ⟨⟨_, setView_meta n x c fun p np => applyAll_frame _ (fun m => ?_) σ⟩,
      fun a _ _ => sameLocal_meta n x a⟩
    obtain ⟨d, hd, ho⟩ := List.mem_flatMap.mp m
    exact np (vis d hd p ho)
  · intro σ₁ σ₂ agree loc
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    rw [run] at h; cases h
    obtain ⟨n₁, x₁⟩ := applyAll_meta b.compute σ₁
    obtain ⟨n₂, x₂⟩ := applyAll_meta b.compute σ₂
    refine ⟨_, run σ₂, fun p hp => ?_, sameLocal_congr loc n₁ x₁ n₂ x₂⟩
    have ag := applyAll_agree b.compute (A := σ₁) (B := σ₂) (fun p hp => agree p (by
      obtain ⟨d, hd, hf⟩ := List.mem_flatMap.mp hp; exact ⟨d, hd, hf⟩)) p
    rw [ag, if_pos (List.mem_flatMap.mpr hp)]

private theorem idle_sound' (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h p _; cases h; rfl
  · intro s s' h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ localEq
    refine ⟨rfl, rfl, ?_⟩
    intro u h; cases h
    exact ⟨t, rfl, fun _ hp => False.elim hp, localEq⟩

private theorem program_sound {w : CellWrites} (hw : w.put = DistState.putCell) (xs : List MultiCut)
    (c : Cta) (vis : ∀ b ∈ xs, ∀ d ∈ b.compute, ∀ p ∈ d.outputs, ViewName.Visible (.cta c) p)
    (i : Nat) :
    ((program xs w (.cta c)).segment i).FootprintSound := by
  simp only [program]
  split
  · rename_i b e
    exact cut_sound hw b c (vis b (List.mem_of_getElem? e))
  · exact idle_sound' _

private theorem withinSelf' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem next_emit {xs : List MultiCut} {w : CellWrites} {a : Agent} {pc : Nat} {σ : DistState}
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (hn : (program xs w a).next pc σ = .emitGroup h tl k) :
    ∃ ev, xs[pc]? >>= MultiCut.issue = some ev ∧ h = ⟨a, ev.1, ev.2⟩ ∧ tl = [] := by
  simp only [program] at hn
  split at hn
  · rename_i e v he; cases hn; exact ⟨(e, v), he, rfl, rfl⟩
  · cases hn

private theorem issue_shape (hc : Consumer q.chunks C) {xs : List MultiCut}
    (hxs : (∃ pub, xs = publish (q.chunksFor pub)) ∨ xs = C ∨ xs = []) {pc : Nat}
    {ev : Event × AccessValue} (h : xs[pc]? >>= MultiCut.issue = some ev) :
    (∃ p v, ev = (.access .store p .plain, .store v)) ∨
      ∃ f m, (∃ val, ev = (.bump ⟨.word f, .set, val, m⟩, .noValue)) ∨
        ∃ cmp n, ev = (.wait (.word f) cmp n m, .noValue) := by
  rcases hxs with ⟨pub, rfl⟩ | rfl | rfl
  · rw [publish_eq] at h
    cases e : ((allItems (q.chunksFor pub)).map PubItem.cut)[pc]? with
    | none => rw [e] at h; cases h
    | some b =>
      rw [e] at h
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? e)
      cases x with
      | store p v => cases h; exact .inl ⟨p, v, rfl⟩
      | bump f val m => cases h; exact .inr ⟨f, m, .inl ⟨val, rfl⟩⟩
  · cases e : xs[pc]? with
    | none => rw [e] at h; cases h
    | some b =>
      rw [e] at h
      obtain ⟨lt, eb⟩ := List.getElem?_eq_some_iff.mp e
      have := hc.issue pc lt
      rw [eb] at this
      change b.issue = some ev at h
      rw [this] at h
      cases ec : q.chunks[pc]? with
      | none => rw [ec] at h; cases h
      | some c =>
        rw [ec] at h; cases h
        exact .inr ⟨c.flag, c.acquireMode, .inr ⟨c.waitCmp, c.waitVal, rfl⟩⟩
  · simp at h

private def launchCuts (q : MultiLayout) (C : List MultiCut) (a : Agent) : List MultiCut :=
  if a = .cta q.receiver then C
  else match a with
    | .cta pub => if pub ∈ q.producers then publish (q.chunksFor pub) else []
    | _ => []

private theorem launch_xs (a : Agent) :
    (q.launch env C).program a = program (launchCuts q C a) env.cells a := rfl

private theorem xs_cases (a : Agent) :
    (∃ pub, launchCuts q C a = publish (q.chunksFor pub)) ∨
      launchCuts q C a = C ∨ launchCuts q C a = [] := by
  unfold launchCuts
  by_cases h1 : a = .cta q.receiver
  · simp [h1]
  · simp only [h1, if_false]
    cases a with
    | cta pub =>
      by_cases h2 : pub ∈ q.producers
      · exact .inl ⟨pub, by simp [h2]⟩
      · exact .inr (.inr (by simp [h2]))
    | rank _ | group _ _ | thread _ _ _ => exact .inr (.inr rfl)

private def Loc (t : Dist.Config Nat) : Prop :=
  (∀ a h tl k, t.pc a = some (.waiting h tl k) → h.actor = a ∧ tl = []) ∧
    ∀ x ∈ t.history, ∀ a, x.program? = some a → x.owner = a

private theorem loc_step {t t' : Dist.Config Nat} {ch : Choice} (L : Loc t)
    (st : step (q.launch env C) t ch t') : Loc t' := by
  obtain ⟨pcs, hist⟩ := L
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    constructor
    · intro b h tl k cur
      by_cases e : b = a
      · subst e
        simp only [Function.update_self] at cur
        rw [launch_xs, next_cursor] at cur
        obtain ⟨-, ev, -, rfl, rfl, -⟩ := stg_waiting cur
        exact ⟨rfl, rfl⟩
      · exact pcs b h tl k (by simpa [Function.update_of_ne e] using cur)
    · intro x hx b hb
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx b hb
      · exact Option.some.inj hb
  | @fire a h tl k final values atPC owned events =>
    obtain ⟨actor, rfl⟩ := pcs _ _ _ _ atPC
    obtain ⟨mem, pend, v, -, rfl⟩ := fire_one events
    constructor
    · intro b h' tl' k' cur
      by_cases e : b = a
      · subst e; simp at cur
      · exact pcs b h' tl' k' (by simpa [Function.update_of_ne e] using cur)
    · intro x hx b hb
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx b hb
      · exact actor.trans (Option.some.inj hb)
  | deliver =>
    refine ⟨pcs, fun x hx b hb => ?_⟩
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hist x hx b hb
    · cases hb

private theorem loc_run {s' : DistState} {sched : Schedule} {f : Dist.Config Nat}
    (run : Run (q.launch env C) ((q.launch env C).initial s') sched f) : Loc f := by
  have go : ∀ {u v : Dist.Config Nat} {cs}, Run (q.launch env C) u cs v → Loc u → Loc v := by
    intro u v cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun L => ih (loc_step L first)
  refine go run ⟨fun a h tl k e => ?_, fun _ hx => by cases hx⟩
  change ((q.launch env C).start a).map Cursor.ready = some _ at e
  cases hs : (q.launch env C).start a <;> simp [hs] at e

private theorem sound (hv : q.Valid env s) (hc : Consumer q.chunks C) :
    SoundLaunch (q.launch env C) := by
  have hw := hv.canonicalWrites
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro a pc
    by_cases h1 : a = .cta q.receiver
    · subst h1; rw [prog_rcv]
      refine program_sound hw _ _ (fun b hb d hd p hp => hv.outputVisible d ?_ p hp) pc
      rw [← hc.flat]; exact List.mem_flatMap.mpr ⟨b, hb, hd⟩
    · by_cases h2 : ∃ pub ∈ q.producers, a = .cta pub
      · obtain ⟨pub, hpub, rfl⟩ := h2
        rw [prog_pub hv.different hpub]
        exact program_sound hw _ _ (fun b hb d hd => by rw [publish_compute hb] at hd; cases hd) pc
      · push Not at h2
        rw [prog_other h2 h1]; simp only [program, List.getElem?_nil]; exact idle_sound' a
  · intro a c st hca
    change (if a = .cta q.receiver ∨ (q.producers.any fun p => decide (a = .cta p))
      then some 0 else none).isSome = Bool.true at st
    split at st
    · rename_i h
      rcases h with rfl | hmem
      · cases hca; exact hv.dims.2
      · obtain ⟨pub, hpub, heq⟩ := List.any_eq_true.mp hmem
        simp only [decide_eq_true_eq] at heq
        subst heq; cases hca
        exact hv.dims.1 c hpub
    · cases st
  · intro a pc σ h tl k hn
    rw [launch_xs] at hn
    obtain ⟨ev, -, rfl, rfl⟩ := next_emit hn
    refine ⟨.inl rfl, fun x hx => ?_⟩
    rw [List.mem_singleton.mp hx]; exact withinSelf' a
  · intro s' sched f run x hx y hy a px py
    have hist := (loc_run run).2
    rw [hist x hx a px, hist y hy a py]
    exact .inl (withinSelf' a)
  · intro s' sched f run x hx y hy c g t tx ty a b px py
    have hist := (loc_run run).2
    exact (hist x hx a px).symm.trans (tx.trans (ty.symm.trans (hist y hy b py)))
  · refine Launch.BarrierFree.rosters fun x ⟨a, pc, σ, h, tl, k, hn, hx⟩ => ?_
    rw [launch_xs] at hn
    obtain ⟨ev, he, rfl, rfl⟩ := next_emit hn
    rw [List.mem_singleton.mp hx]
    rcases issue_shape hc (xs_cases a) he with ⟨p, v, rfl⟩ | ⟨f, m, ⟨val, rfl⟩ | ⟨cmp, n, rfl⟩⟩ <;>
      refine ⟨fun b hb => ?_, fun c cmp n m hw => ?_, fun t b ht => ?_⟩ <;>
      first
        | (simp only [Event.bump?, reduceCtorEq] at hb; done)
        | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact id)
        | (simp only [reduceCtorEq] at hw; done)
        | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, -⟩ := hw; exact fun h => h.elim)
        | (simp only [reduceCtorEq] at ht)

/-! ### Enabled steps and fault freedom -/

private theorem trace_quiet {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) (p : Addr) : ¬ InFlight t.trace p := by
  rintro ⟨tr, pos, -⟩
  have zero : t.trace.countP (fun x => x.2 = .initiate tr) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx e
    obtain ⟨o, ho, ex⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq] at e
    rcases I.cls o ho with (⟨_, _, R, W, rfl, -⟩ | ⟨c, -, pv, -, rfl⟩ | ⟨c, -, rfl⟩) |
        (⟨b, -, rfl⟩ | ⟨c, -, rfl⟩) <;>
      simp only [Occurrence.event?, storeOcc, bumpOcc, waitOcc, segOcc, reduceCtorEq,
        Option.some.injEq] at ex <;> subst ex <;> cases e
  unfold Transfer.pending at pos
  omega

private theorem noFence {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) (x : Emission) : ¬ PendingFence t.toMachine x := by
  rintro (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) <;>
    · change old ∈ t.pending at ho
      rw [I.pend] at ho; cases ho

private theorem fire_step {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) {a : Agent} {x : Emission} {k : List (Option MemCell) → Nat}
    (hpc : t.pc a = some (.waiting x [] k)) (actor : x.actor = a)
    (acc : x.event.AccessibleBy (q.launch env C).symm x.actor)
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (fire : Fire (q.launch env C) t.toMachine x mem pend v) :
    ∃ t', step (q.launch env C) t (.agent a) t' :=
  ⟨_, .fire hpc (fun y hy => by rw [List.mem_singleton.mp hy, actor]; exact withinSelf' a)
    (.cons acc (fun _ p _ _ => trace_quiet I p) (noFence I x) fire (.nil _))⟩

private theorem pub_step (hv : q.Valid env s) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr) {pub : Cta} (hpub : pub ∈ q.producers) {cur : Cursor Nat}
    (hpc : t.pc (.cta pub) = some cur) :
    ∃ t', step (q.launch env C) t (.agent (.cta pub)) t' := by
  cases cur with
  | ready pc =>
    obtain ⟨run, empty, agent⟩ := pub_segment (q := q) (env := env) pub pc t.mem
    refine ⟨_, .segment hpc rfl (by rw [prog_pub hv.different hpub]; exact agent) (fun p hp => ?_)
      (by rw [prog_pub hv.different hpub]; exact run)⟩
    rw [prog_pub hv.different hpub] at hp
    rcases (Set.mem_union _ _ _).mp hp with h | h
    · exact absurd h (empty p).1
    · exact absurd h (empty p).2
  | waiting h tl k =>
    obtain ⟨-, hi, rfl, rfl, rfl⟩ := pub_waiting I hpub hpc
    have hx := List.getElem_mem hi
    rcases item_cases hx with ⟨c, hc, pv, hpv, ex⟩ | ⟨c, hc, ex⟩
    · obtain ⟨hcm, hcp⟩ := chunksFor_mem.mp hc
      rw [ex] at hpc
      refine fire_step I hpc rfl (fun kind p mode hm => ?_) (.store _ _ _ _)
      simp only [PubItem.em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨-, rfl, -⟩ := hm
      rw [← hcp]
      exact (hv.shared c hcm pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.1
    · obtain ⟨hcm, hcp⟩ := chunksFor_mem.mp hc
      rw [ex] at hpc
      refine fire_step I hpc rfl (fun kind p mode hm => ?_) (.bump _ _ 0 (fun h => by cases h))
      simp only [PubItem.em, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨-, rfl, -⟩ := hm
      rw [← hcp]
      exact (hv.shared c hcm c.flag (List.mem_cons_self ..)).2.1

private theorem rcv_ready (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) {pc : Nat}
    (hpc : t.pc (.cta q.receiver) = some (.ready pc)) :
    ∃ t', step (q.launch env C) t (.agent (.cta q.receiver)) t' := by
  have h2 := hpc
  rw [I.pcR] at h2
  obtain ⟨even, rfl⟩ := stg_ready h2
  have lt : nr / 2 < C.length := by have := I.bR; have := hc.length; omega
  obtain ⟨segEq, run⟩ := rcv_segment (q := q) hv.canonicalWrites lt t.mem
  refine ⟨_, .segment hpc rfl (by rw [prog_rcv, segEq]; rfl) (fun p hp => ?_)
    (by rw [prog_rcv, segEq]; exact run)⟩
  rw [prog_rcv, segEq] at hp
  refine ⟨?_, trace_quiet I p⟩
  rcases (Set.mem_union _ _ _).mp hp with ⟨d, hd, hf⟩ | ⟨d, hd, ho⟩
  · have dm := compute_mem hc lt hd
    simp only [List.mem_append, List.mem_map] at hf
    rcases hf with (⟨pv, hpv, rfl⟩ | hi) | ho
    · exact (hv.shared d dm pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.2
    · exact hv.localCells d dm p (List.mem_append_left _ hi)
    · exact hv.localCells d dm p (List.mem_append_right _ ho)
  · exact hv.localCells d (compute_mem hc lt hd) p (List.mem_append_right _ ho)

private theorem rcv_wait (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) {h : Emission} {tl : List Emission}
    {k : List (Option MemCell) → Nat} (hpc : t.pc (.cta q.receiver) = some (.waiting h tl k)) :
    ((∃ c ∈ q.chunks, h.event = .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode ∧
        bumpOcc c ∈ t.history) →
      ∃ t', step (q.launch env C) t (.agent (.cta q.receiver)) t') ∧
    ((∀ c ∈ q.chunks, h.event = .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode →
        bumpOcc c ∉ t.history) →
      (∀ x ∈ h :: tl, x.actor.within (.cta q.receiver)) ∧
        BlockedGroup (q.launch env C) (.cta q.receiver) t.toMachine (h :: tl)) := by
  obtain ⟨-, c, ec, rfl, rfl, rfl⟩ := rcv_waiting hc I hpc
  have hcm := List.mem_of_getElem? ec
  have acc : Event.AccessibleBy (q.launch env C).symm (.cta q.receiver)
      (.wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode) := by
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact (hv.shared c hcm c.flag (List.mem_cons_self ..)).2.2
  refine ⟨fun ⟨d, hdm, he, bumped⟩ => ?_, fun nb => ?_⟩
  · simp only [Event.wait.injEq, Counter.word.injEq] at he
    have hflag : c.flag = d.flag := he.1
    have hcd : d = c := sameChunk hv.fresh hdm hcm (p := d.flag) (by simp [words])
      (by rw [← hflag]; simp [words])
    subst hcd
    refine fire_step I hpc rfl acc (.wait _ _ _ _ _ d.waitVal ?_ (waitCmp_self (hv.waitCondition d hdm)))
    change (t.mem.cell d.flag).readAs .nat = some d.waitVal
    rw [(I.memFlag d hdm).1 bumped, MemCell.readAs_of_same]
  · have unset := nb c hcm rfl
    refine ⟨fun x hx => by rw [List.mem_singleton.mp hx]; exact withinSelf' _,
      [], _, [], t.toMachine, [], rfl, .nil _, acc, fun _ p _ _ => trace_quiet I p,
      .inr ⟨_, _, _, _, 0, rfl, rfl, ?_, waitCmp_not_zero (hv.waitCondition c hcm)⟩⟩
    change (t.mem.cell c.flag).readAs .nat = some 0
    rw [(I.memFlag c hcm).2 unset, hv.initial c hcm, MemCell.readAs_of_same]

private theorem noFault (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) : ¬ Fault (q.launch env C) t := by
  rintro (⟨a, cur, hpc, stuck, m⟩ | ⟨o, ho, -⟩)
  · by_cases h1 : a = .cta q.receiver
    · subst h1
      cases cur with
      | ready pc => exact stuck (rcv_ready hv hc I hpc)
      | waiting h tl k =>
        by_cases bumped : ∃ c ∈ q.chunks,
            h.event = .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode ∧
            bumpOcc c ∈ t.history
        · exact stuck ((rcv_wait hv hc I hpc).1 bumped)
        · exact m ((rcv_wait hv hc I hpc).2 fun c hcm he hb => bumped ⟨c, hcm, he, hb⟩)
    · by_cases h2 : ∃ pub ∈ q.producers, a = .cta pub
      · obtain ⟨pub, hpub, rfl⟩ := h2
        exact stuck (pub_step hv I hpub hpc)
      · push Not at h2
        rw [I.pcO a h2 h1] at hpc; cases hpc
  · rw [I.pend] at ho; cases ho

/-! ### Progress, completion, and exact final memory -/

private theorem pub_issue (pub : Cta) {i : Nat} (hi : i < (allItems (q.chunksFor pub)).length) :
    ∃ ev, (publish (q.chunksFor pub))[i]? >>= MultiCut.issue = some ev := by
  rw [publish_eq, List.getElem?_map, List.getElem?_eq_getElem hi]
  cases (allItems (q.chunksFor pub))[i]
  · exact ⟨_, rfl⟩
  · exact ⟨_, rfl⟩

private def maxSteps (q : MultiLayout) : Nat :=
  (q.producers.map fun pub => 2 * (allItems (q.chunksFor pub)).length + 1).sum +
    (2 * q.chunks.length + 1)

private theorem sum_le_of_le {L : List Cta} {f g : Cta → Nat} (h : ∀ p ∈ L, f p ≤ g p) :
    (L.map f).sum ≤ (L.map g).sum := by
  induction L with
  | nil => simp
  | cons a tl ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h a (List.mem_cons_self ..)) (ih fun p hp => h p (List.mem_cons_of_mem _ hp))

private theorem exists_lt_of_sum_lt {L : List Cta} {f g : Cta → Nat}
    (hle : ∀ p ∈ L, f p ≤ g p) (hlt : (L.map f).sum < (L.map g).sum) :
    ∃ p ∈ L, f p < g p := by
  induction L with
  | nil => simp at hlt
  | cons a tl ih =>
    simp only [List.map_cons, List.sum_cons] at hlt
    have ha := hle a (List.mem_cons_self ..)
    by_cases h1 : f a < g a
    · exact ⟨a, List.mem_cons_self .., h1⟩
    · obtain ⟨p, hp, hlt'⟩ := ih (fun p hp => hle p (List.mem_cons_of_mem _ hp)) (by omega)
      exact ⟨p, List.mem_cons_of_mem _ hp, hlt'⟩

private theorem eq_of_sum_eq {L : List Cta} {f g : Cta → Nat}
    (hle : ∀ p ∈ L, f p ≤ g p) (heq : (L.map f).sum = (L.map g).sum) :
    ∀ p ∈ L, f p = g p := by
  intro p hp
  by_contra hne
  have hlt : f p < g p := Nat.lt_of_le_of_ne (hle p hp) hne
  induction L with
  | nil => cases hp
  | cons a tl ih =>
    simp only [List.map_cons, List.sum_cons] at heq
    have ha := hle a (List.mem_cons_self ..)
    have htl := sum_le_of_le (L := tl) (fun x hx => hle x (List.mem_cons_of_mem _ hx))
    rcases List.mem_cons.mp hp with rfl | hp'
    · omega
    · exact ih (fun x hx => hle x (List.mem_cons_of_mem _ hx)) (by omega) hp'

private theorem done_counts (hc : Consumer q.chunks C) {t : Dist.Config Nat} {np : Cta → Nat}
    {nr : Nat} (I : Inv q C s t np nr) (done : Complete t) :
    (∀ pub ∈ q.producers, np pub = 2 * (allItems (q.chunksFor pub)).length + 1) ∧
      nr = 2 * q.chunks.length + 1 := by
  constructor
  · intro pub hpub
    have p := done.1 (.cta pub)
    rw [I.pcP pub hpub] at p
    obtain ⟨op, ip⟩ := stg_none p
    have bp := I.bP pub hpub
    by_contra ne
    obtain ⟨ev, e⟩ := pub_issue (q := q) pub (i := np pub / 2) (by omega)
    rw [e] at ip; cases ip
  · have r := done.1 (.cta q.receiver)
    rw [I.pcR] at r
    obtain ⟨orr, ir⟩ := stg_none r
    have br := I.bR
    by_contra ne
    have lt : nr / 2 < C.length := by have := hc.length; omega
    have hi := hc.issue (nr / 2) lt
    rw [List.getElem?_eq_getElem lt] at ir
    change C[nr / 2].issue = none at ir
    rw [hi, List.getElem?_eq_getElem (by have := hc.length; omega)] at ir
    cases ir

private theorem all_bumped (hv : q.Valid env s) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr)
    (hdone : ∀ pub ∈ q.producers, np pub = 2 * (allItems (q.chunksFor pub)).length + 1)
    {c : MultiChunk} (hc : c ∈ q.chunks) : bumpOcc c ∈ t.history := by
  have hpub : c.publisher ∈ q.producers := hv.chunkPublisher c hc
  have hcf : c ∈ q.chunksFor c.publisher := chunksFor_mem.mpr ⟨hc, rfl⟩
  obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.mp (flag_item hcf)
  have hnp := hdone c.publisher hpub
  have := I.firedP c.publisher hpub i hi (by omega)
  rw [e] at this
  exact this

private theorem all_stored (hv : q.Valid env s) {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}
    (I : Inv q C s t np nr)
    (hdone : ∀ pub ∈ q.producers, np pub = 2 * (allItems (q.chunksFor pub)).length + 1)
    {c : MultiChunk} (hc : c ∈ q.chunks) {pv : Addr × MemCell} (hpv : pv ∈ c.payload) :
    storeOcc (.cta c.publisher) pv ∈ t.history :=
  stores_of_bump hv I hc (all_bumped hv I hdone hc) pv hpv

private theorem progress (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr)
    (more : (q.producers.map np).sum + nr < maxSteps q) :
    ∃ ch t', step (q.launch env C) t ch t' := by
  have hsumLe := sum_le_of_le (L := q.producers) I.bP
  by_cases hp : (q.producers.map np).sum <
      (q.producers.map fun pub => 2 * (allItems (q.chunksFor pub)).length + 1).sum
  · obtain ⟨pub, hpub, hlt⟩ := exists_lt_of_sum_lt I.bP hp
    have someCur : ∃ cur, t.pc (.cta pub) = some cur := by
      rw [I.pcP pub hpub]
      by_cases ev : np pub % 2 = 0
      · exact ⟨_, by rw [stg, if_pos ev]⟩
      · obtain ⟨e, he⟩ := pub_issue (q := q) pub (i := np pub / 2) (by omega)
        exact ⟨_, by rw [stg, if_neg ev, he]; rfl⟩
    obtain ⟨cur, hpc⟩ := someCur
    exact ⟨_, pub_step hv I hpub hpc⟩
  · have hsumEq : (q.producers.map np).sum =
        (q.producers.map fun pub => 2 * (allItems (q.chunksFor pub)).length + 1).sum := by omega
    have hdone : ∀ pub ∈ q.producers, np pub = 2 * (allItems (q.chunksFor pub)).length + 1 :=
      eq_of_sum_eq I.bP hsumEq
    have hr : nr < 2 * q.chunks.length + 1 := by unfold maxSteps at more; omega
    by_cases ev : nr % 2 = 0
    · exact ⟨_, rcv_ready hv hc I (pc := nr / 2) (by rw [I.pcR, stg, if_pos ev])⟩
    · have lt : nr / 2 < C.length := by have := hc.length; omega
      have lt' : nr / 2 < q.chunks.length := by omega
      have hpc : t.pc (.cta q.receiver) = some (.waiting ⟨.cta q.receiver,
          (waitIssue q.chunks[nr / 2]).1, (waitIssue q.chunks[nr / 2]).2⟩ [] fun _ => nr / 2 + 1) := by
        rw [I.pcR]
        simp only [stg, ev, if_false, List.getElem?_eq_getElem lt]
        rw [show (some C[nr / 2] >>= MultiCut.issue) = C[nr / 2].issue from rfl, hc.issue _ lt,
          List.getElem?_eq_getElem lt']
        rfl
      exact ⟨_, (rcv_wait hv hc I hpc).1 ⟨_, List.getElem_mem lt', rfl,
        all_bumped hv I hdone (List.getElem_mem lt')⟩⟩

private theorem complete_of (hc : Consumer q.chunks C) {t : Dist.Config Nat} {np : Cta → Nat}
    {nr : Nat} (I : Inv q C s t np nr) (all : (q.producers.map np).sum + nr = maxSteps q) :
    Complete t := by
  have hsumLe := sum_le_of_le (L := q.producers) I.bP
  have hbr := I.bR
  unfold maxSteps at all
  have hsumEq : (q.producers.map np).sum =
      (q.producers.map fun pub => 2 * (allItems (q.chunksFor pub)).length + 1).sum := by omega
  have hdone := eq_of_sum_eq I.bP hsumEq
  have nr_eq : nr = 2 * q.chunks.length + 1 := by omega
  refine ⟨fun a => ?_, fun o ho => by rw [I.pend] at ho; cases ho⟩
  by_cases h1 : a = .cta q.receiver
  · subst h1; rw [I.pcR, nr_eq]
    have e : (2 * q.chunks.length + 1) / 2 = q.chunks.length := by omega
    have lt : q.chunks.length < C.length := by have := hc.length; omega
    simp only [stg, e, show (2 * q.chunks.length + 1) % 2 = 1 by omega, one_ne_zero, if_false,
      List.getElem?_eq_getElem lt]
    rw [show (some C[q.chunks.length] >>= MultiCut.issue) = C[q.chunks.length].issue from rfl,
      hc.issue _ lt, List.getElem?_eq_none_iff.mpr (le_refl _)]
    rfl
  · by_cases h2 : ∃ pub ∈ q.producers, a = .cta pub
    · obtain ⟨pub, hpub, rfl⟩ := h2
      rw [I.pcP pub hpub, hdone pub hpub]
      have : (2 * (allItems (q.chunksFor pub)).length + 1) / 2 = (allItems (q.chunksFor pub)).length := by omega
      simp [stg, this, publish_eq]
    · push Not at h2
      exact I.pcO a h2 h1

private theorem complete_from (hv : q.Valid env s) (hc : Consumer q.chunks C) :
    ∀ n {t : Dist.Config Nat} {np : Cta → Nat} {nr : Nat}, Inv q C s t np nr →
      maxSteps q = (q.producers.map np).sum + nr + n →
      ∃ sched f, Run (q.launch env C) t sched f ∧ Complete f ∧
        ∃ np' nr', Inv q C s f np' nr' := by
  intro n
  induction n with
  | zero => exact fun I e => ⟨[], _, .nil _, complete_of hc I (by omega), _, _, I⟩
  | succ n ih =>
    intro t np nr I e
    obtain ⟨ch, t', st⟩ := progress hv hc I (by omega)
    obtain ⟨np', nr', I', sum⟩ := inv_step hv hc I st
    obtain ⟨sched, f, run, done, rest⟩ := ih I' (by omega)
    exact ⟨ch :: sched, f, .cons st run, done, rest⟩

private theorem final_cells (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np : Cta → Nat} {nr : Nat} (I : Inv q C s t np nr) (done : Complete t) :
    t.mem.cell = (finalState q.chunks s).cell := by
  obtain ⟨hdone, rfl⟩ := done_counts hc I done
  funext p
  unfold finalState
  by_cases hp : Pub q.chunks p
  · rw [applyAll_frame _ (pub_not_output hv (fun _ h => h) hp)]
    obtain ⟨c, hcm, hw⟩ := hp
    rcases List.mem_cons.mp hw with rfl | hpay
    · rw [(I.memFlag c hcm).1 (all_bumped hv I hdone hcm)]
      exact (publishedState_item hv.fresh (flag_item hcm) s).symm
    · obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp hpay
      rw [(I.memPay c hcm pv hpv).1 (all_stored hv I hdone hcm hpv)]
      exact (publishedState_item hv.fresh (payload_item hcm hpv) s).symm
  · rw [I.memRest p hp, rcvMem, show (2 * q.chunks.length + 1 + 1) / 2 = C.length by
      have := hc.length; omega, List.take_length, hc.flat]

private theorem consumer_correct (hv : q.Valid env s) (hc : Consumer q.chunks C) :
    Safe (q.launch env C) s ∧ Completes (q.launch env C) s ∧
      ∀ sched f, Run (q.launch env C) ((q.launch env C).initial s) sched f → Complete f →
        f.mem.cell = (finalState q.chunks s).cell := by
  have I0 := initial_inv q env C s
  have reach : ∀ sched f, Run (q.launch env C) ((q.launch env C).initial s) sched f →
      ∃ np nr, Inv q C s f np nr := fun _ _ run => run_inv hv hc run I0
  refine ⟨⟨sound hv hc, fun sched f run => ?_, fun sched f run => ?_⟩, ?_, fun sched f run done => ?_⟩
  · obtain ⟨np, nr, I⟩ := reach sched f run; exact noRace hv hc I
  · obtain ⟨np, nr, I⟩ := reach sched f run; exact noFault hv hc I
  · have hzero : (q.producers.map (fun _ => 0)).sum = 0 := by
      induction q.producers with
      | nil => rfl
      | cons _ tl ih => simp only [List.map_cons, List.sum_cons, Nat.zero_add, ih]
    obtain ⟨sched, f, run, done, np, nr, I⟩ := complete_from hv hc (maxSteps q) I0 (by omega)
    exact ⟨sched, f, run, done, noRace hv hc I⟩
  · obtain ⟨np, nr, I⟩ := reach sched f run; exact final_cells hv hc I done

end Launch
end Proof

theorem publishedState_payload {cs : List MultiChunk}
    (fresh : (cs.flatMap (fun c => c.flag :: c.payload.map Prod.fst)).Nodup)
    {c : MultiChunk} (hc : c ∈ cs) {pv : Addr × MemCell} (hpv : pv ∈ c.payload) (s : DistState) :
    (publishedState cs s).cell pv.1 = pv.2 :=
  Proof.publishedState_item fresh (Proof.payload_item hc hpv) s

theorem publishedState_flag {cs : List MultiChunk}
    (fresh : (cs.flatMap (fun c => c.flag :: c.payload.map Prod.fst)).Nodup)
    {c : MultiChunk} (hc : c ∈ cs) (s : DistState) :
    (publishedState cs s).cell c.flag = .of .nat c.waitVal :=
  Proof.publishedState_item fresh (Proof.flag_item hc) s

theorem publishedState_frame_outside {cs : List MultiChunk} {p : Addr}
    (h : p ∉ cs.flatMap (fun c => c.flag :: c.payload.map Prod.fst)) (s : DistState) :
    (publishedState cs s).cell p = s.cell p :=
  Proof.publishedState_frame (fun ⟨c, hc, hw⟩ => h (List.mem_flatMap.mpr ⟨c, hc, hw⟩)) s

/-! ### Public headline theorems -/

/-- Unsigned (#1575). Correctness of the eager overlapped consumer for any valid
multi-producer layout: `Safe`, `Completes`, and every complete run ends in `finalState`. -/
theorem MultiLayout.eager_correct (q : MultiLayout) (env : Launch P) (s : DistState)
    (h : q.Valid env s) :
    let x := q.launch env (eager [] q.chunks)
    Safe x s ∧ Completes x s ∧
      ∀ sched f, Run x (x.initial s) sched f → Complete f →
        f.mem.cell = (finalState q.chunks s).cell :=
  Proof.consumer_correct h (Proof.eager_consumer q.chunks)

/-- Unsigned (#1575). Correctness of the delayed (wait-all-then-compute) consumer for any valid
multi-producer layout: `Safe`, `Completes`, and every complete run ends in `finalState`. -/
theorem MultiLayout.delayed_correct (q : MultiLayout) (env : Launch P) (s : DistState)
    (h : q.Valid env s) :
    let y := q.launch env (delayed q.chunks)
    Safe y s ∧ Completes y s ∧
      ∀ sched f, Run y (y.initial s) sched f → Complete f →
        f.mem.cell = (finalState q.chunks s).cell :=
  Proof.consumer_correct h (Proof.delayed_consumer q.chunks)

/-- Unsigned (#1575). **Multi-producer, generalized `.shmem`/`.sys` chunked overlap**:
moving the same deterministic chunk computations before future acquires preserves safety,
completion, and all complete observations in both directions across any finite set of
concurrent producer CTAs and `.shmem`/`.sys` (`.eq` or `.ge`, `0 < waitVal`) waits. -/
theorem MultiLayout.overlap (q : MultiLayout) (env : Launch P) (s : DistState)
    (h : q.Valid env s) (observe : (Addr → MemCell) → O) :
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧ DistEquiv x y s observe := by
  intro x y
  obtain ⟨sx, cx, fx⟩ := q.eager_correct env s h
  obtain ⟨sy, cy, fy⟩ := q.delayed_correct env s h
  refine ⟨sx, cx, sy, cy, fun out => ⟨fun ⟨_, f, run, done, e⟩ => ?_, fun ⟨_, f, run, done, e⟩ => ?_⟩⟩
  · obtain ⟨sched, g, rg, dg, -⟩ := cy
    exact ⟨sched, g, rg, dg, by rw [fy _ _ rg dg, ← fx _ _ run done, e]⟩
  · obtain ⟨sched, g, rg, dg, -⟩ := cx
    exact ⟨sched, g, rg, dg, by rw [fx _ _ rg dg, ← fy _ _ run done, e]⟩

/-- Unsigned (#1575). Packaged multi-producer overlap with exact `CompleteOutput` on both launches. -/
theorem MultiLayout.overlap_completeOutput (q : MultiLayout) (env : Launch P) (s : DistState)
    (h : q.Valid env s) (observe : (Addr → MemCell) → O) :
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    let out := observe (finalState q.chunks s).cell
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧
      DistEquiv x y s observe ∧
      CompleteOutput x s observe out ∧ CompleteOutput y s observe out := by
  intro x y out
  obtain ⟨sx, cx, fx⟩ := q.eager_correct env s h
  obtain ⟨sy, cy, fy⟩ := q.delayed_correct env s h
  obtain ⟨_, _, _, _, eq⟩ := q.overlap env s h observe
  obtain ⟨sched, f, run, done, quiet⟩ := cx
  have hox : CompleteOutput x s observe out :=
    ⟨sched, f, run, done, by rw [fx _ _ run done]⟩
  exact ⟨sx, ⟨sched, f, run, done, quiet⟩, sy, cy, eq, hox, (eq out).mp hox⟩

/-! ### Negative controls: dropping the first chunk's ready wait -/

namespace DropWait

private theorem noInFlight_of_noInitiate {h : History}
    (hno : ∀ o ∈ h, ∀ a tr, o.event? ≠ some (a, .initiate tr)) (m : DistState) (p : Addr) :
    ¬ InFlight (Machine.trace ⟨m, h, []⟩) p := by
  rintro ⟨tr, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro htr
    exact hno o ho x.1 tr (by rw [hoe, ← htr])
  unfold Transfer.pending Machine.trace at hpos
  change 0 < (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) -
    (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete tr)) at hpos
  rw [hzero] at hpos; simp at hpos

private theorem noPendingFence_nil (m : DistState) (h : History) (x : Emission) :
    ¬ PendingFence ⟨m, h, []⟩ x := by
  rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> cases ho

private theorem runAppend {P : Type} {l : Launch P} {s₁ s₂ s₃ : Dist.Config P}
    {sc₁ sc₂ : Schedule} (h1 : Run l s₁ sc₁ s₂) (h2 : Run l s₂ sc₂ s₃) :
    Run l s₁ (sc₁ ++ sc₂) s₃ := by
  induction h1 with
  | nil => exact h2
  | cons st _ ih => exact .cons st (ih h2)

private theorem toMachine_nil {cfg : Dist.Config Nat} (h : cfg.pending = []) :
    cfg.toMachine = ⟨cfg.mem, cfg.history, []⟩ := by
  cases cfg with
  | mk m pc =>
    cases m with
    | mk mem hist pend =>
      change pend = [] at h
      subst h
      rfl

/-- Unsigned (#1575). Dropping the first chunk's ready wait (`eager [c0] cs`) from any valid
`MultiLayout` whose first chunk has a nonempty payload produces a concrete 3-step `DataRace`
(hence `¬ DRF` and `¬ Safe`). -/
theorem dropFirstWait_races {P : Type} (q : MultiLayout) (env : Launch P) (s : DistState)
    (hv : q.Valid env s) {c0 : MultiChunk} {cs : List MultiChunk} (hcs : q.chunks = c0 :: cs)
    {pv0 : Addr × MemCell} {rest : List (Addr × MemCell)} (hpay : c0.payload = pv0 :: rest) :
    let bad := q.launch env (eager [c0] cs)
    (∃ sched f, Run bad (bad.initial s) sched f ∧ DataRace bad f.history) ∧
      ¬ DRF bad s ∧ ¬ Safe bad s := by
  intro bad
  have hc0 : c0 ∈ q.chunks := by rw [hcs]; exact List.mem_cons_self ..
  have hpv0 : pv0 ∈ c0.payload := by rw [hpay]; exact List.mem_cons_self ..
  have hpub : c0.publisher ∈ q.producers := hv.chunkPublisher c0 hc0
  have hne : c0.publisher ≠ q.receiver := fun h => hv.different (h ▸ hpub)
  have hneA : Agent.cta c0.publisher ≠ Agent.cta q.receiver := fun h => hne (Agent.cta.inj h)
  have hcf : q.chunksFor c0.publisher = c0 :: cs.filter (fun c => decide (c.publisher = c0.publisher)) := by
    simp [MultiLayout.chunksFor, hcs]
  have hpubCuts : ∃ tailCuts, publish (q.chunksFor c0.publisher) =
      ⟨[], some (.access .store pv0.1 .plain, .store pv0.2)⟩ :: tailCuts := by
    rw [hcf]
    simp [publish, hpay]
  obtain ⟨tailCuts, hpubCuts⟩ := hpubCuts
  have hbadRcv0 : (eager [c0] cs)[0]? = some ⟨[c0], cs[0]?.map (fun c => (.wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue))⟩ := by
    cases cs <;> rfl
  let aR : Agent := .cta q.receiver
  let aP : Agent := .cta c0.publisher
  let c_init := bad.initial s
  have hpcR0 : c_init.pc aR = some (.ready 0) := by
    simp [c_init, Launch.initial, bad, MultiLayout.launch, aR]
  have hpcP0 : c_init.pc aP = some (.ready 0) := by
    have hmem : q.producers.any (fun p => decide (aP = Agent.cta p)) = true :=
      List.any_eq_true.mpr ⟨c0.publisher, hpub, by simp [aP]⟩
    simp only [c_init, Launch.initial, bad, MultiLayout.launch, hmem, or_true, ite_true, Option.map_some]
  -- Step 1: receiver runs cut 0 (computes `c0`, reading `pv0.1` with plain mode!)
  let segR0 := (bad.program aR).segment 0
  have hsegR0_eq : segR0 = (⟨[c0], cs[0]?.map (fun c => (.wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue))⟩ : MultiCut).segment env.cells aR := by
    simp [segR0, bad, MultiLayout.launch, program, aR, hbadRcv0]
  have hsegR0_run : segR0.run s = some (applyCanonical c0 s) := by
    rw [hsegR0_eq]
    simp only [MultiCut.segment, List.foldl_cons, List.foldl_nil]
    rw [show c0.apply env.cells s = applyCanonical c0 s by
      simp [MultiChunk.apply, applyCanonical, hv.canonicalWrites]; rfl]
  have hsegR0_acc : ∀ p, p ∈ segR0.reads s ∪ segR0.writes s →
      AccessibleAt bad.symm aR p ∧ ¬ InFlight c_init.trace p := by
    intro p hp
    refine ⟨?_, noInFlight_of_noInitiate (fun _ h => by cases h) s p⟩
    rw [hsegR0_eq] at hp
    rcases (Set.mem_union _ _ _).mp hp with ⟨d, hd, hf⟩ | ⟨d, hd, ho⟩
    · simp only [List.mem_singleton] at hd; subst hd
      simp only [List.mem_append, List.mem_map] at hf
      rcases hf with (⟨pv, hpv, rfl⟩ | hi) | ho
      · exact (hv.shared d hc0 pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.2
      · exact hv.localCells d hc0 p (List.mem_append_left _ hi)
      · exact hv.localCells d hc0 p (List.mem_append_right _ ho)
    · simp only [List.mem_singleton] at hd; subst hd
      exact hv.localCells d hc0 p (List.mem_append_right _ ho)
  have hst1 : step bad c_init (.agent aR)
      { c_init with
          mem := applyCanonical c0 s
          history := [.segment aR (segR0.reads s) (segR0.writes s)]
          pc := Function.update c_init.pc aR (((bad.program aR).next 0 s).cursor) } := by
    have hagent : segR0.agent = aR := by rw [hsegR0_eq]; rfl
    simpa [c_init, Launch.initial] using
      step.segment (seg := segR0) hpcR0 rfl hagent hsegR0_acc hsegR0_run
  let c1 : Dist.Config Nat :=
    { c_init with
      mem := applyCanonical c0 s
      history := [.segment aR (segR0.reads s) (segR0.writes s)]
      pc := Function.update c_init.pc aR (((bad.program aR).next 0 s).cursor) }
  -- Step 2: producer runs empty segment 0
  have hpcP1 : c1.pc aP = some (.ready 0) := by
    dsimp only [c1]
    rw [Function.update_of_ne hneA, hpcP0]
  have hprogP : bad.program aP = program (publish (q.chunksFor c0.publisher)) env.cells aP := by
    simp [bad, MultiLayout.launch, aP, hne, hpub]
  have hsegP0_eq : (bad.program aP).segment 0 = (⟨[], some (.access .store pv0.1 .plain, .store pv0.2)⟩ : MultiCut).segment env.cells aP := by
    rw [hprogP]; simp [program, hpubCuts]
  have hnxtP0 : ((bad.program aP).next 0 c1.mem).cursor =
      some (.waiting ⟨aP, .access .store pv0.1 .plain, .store pv0.2⟩ [] (fun _ => 1)) := by
    rw [hprogP]; simp [program, hpubCuts, Next.cursor]
  let c2 : Dist.Config Nat :=
    { c1 with
      history := c1.history ++ [Occurrence.segment aP ∅ ∅]
      pc := Function.update c1.pc aP (some (.waiting ⟨aP, .access .store pv0.1 .plain, .store pv0.2⟩ [] (fun _ => 1))) }
  have hst2 : step bad c1 (.agent aP) c2 := by
    have hacc : ∀ p, p ∈ ((bad.program aP).segment 0).reads c1.mem ∪ ((bad.program aP).segment 0).writes c1.mem →
        AccessibleAt bad.symm aP p ∧ ¬ InFlight c1.trace p := by
      intro p hp; rw [hsegP0_eq] at hp; simp [MultiCut.segment] at hp
    have hagentP : ((bad.program aP).segment 0).agent = aP := by rw [hsegP0_eq]; rfl
    have h := step.segment hpcP1 rfl hagentP hacc (by rw [hsegP0_eq]; rfl)
    simpa [c2, hsegP0_eq, MultiCut.segment, hnxtP0] using h
  -- Step 3: producer fires plain store to `pv0.1`
  let emS : Emission := ⟨aP, .access .store pv0.1 .plain, .store pv0.2⟩
  have hpcP2 : c2.pc aP = some (.waiting emS [] (fun _ => 1)) := by
    simp [c2, Function.update_self, emS]
  have haccS : emS.event.AccessibleBy bad.symm emS.actor := by
    intro k p m hm
    simp only [emS, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact (hv.shared c0 hc0 pv0.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv0))).2.1
  have hnoInit2 : ∀ o ∈ c2.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
    intro o ho a tr
    simp only [c2, c1, List.mem_append, List.mem_singleton] at ho
    rcases ho with rfl | rfl <;> simp [Occurrence.event?]
  have hfg : FireGroup bad aP c2.toMachine [emS]
      ⟨bad.cells.put c2.mem pv0.1 pv0.2, c2.history ++ [.issued aP emS], []⟩ [none] :=
    .cons haccS (fun _ p _ _ => noInFlight_of_noInitiate hnoInit2 c2.mem p)
      (noPendingFence_nil c2.mem c2.history emS) (.store aP pv0.1 .plain pv0.2) (.nil _)
  let c3 : Dist.Config Nat :=
    { toMachine := ⟨bad.cells.put c2.mem pv0.1 pv0.2, c2.history ++ [.issued aP emS], []⟩
      pc := Function.update c2.pc aP (some (.ready 1)) }
  have hst3 : step bad c2 (.agent aP) c3 :=
    step.fire hpcP2 (fun y hy => by rw [List.mem_singleton.mp hy]; exact Proof.withinSelf' aP) hfg
  have hrun : Run bad (bad.initial s) [.agent aR, .agent aP, .agent aP] c3 :=
    .cons hst1 (.cons hst2 (.cons hst3 (.nil _)))
  -- Prove `DataRace bad c3.history` between index 0 (receiver read of `pv0.1`) and index 2 (producer store of `pv0.1`)
  have hhist : c3.history =
      [.segment aR (segR0.reads s) (segR0.writes s), .segment aP ∅ ∅, .issued aP emS] := rfl
  have hnoDirect : ∀ i j, DirectHB bad c3.history pv0.1 i j → i = 1 ∧ j = 2 := by
    intro i j ⟨x, y, hx, hy, lt, hrel⟩
    have hi : i < 3 := (List.getElem?_eq_some_iff.mp hx).1
    have hj : j < 3 := (List.getElem?_eq_some_iff.mp hy).1
    rw [hhist] at hx hy
    rcases hrel with ⟨a, px, py⟩ | hround | ⟨a, tr, hinit, hdel⟩ |
        ⟨a, b, c, m, ex, ey, hrelOf, _, _⟩ | hcount | hbar | hquiet
    · interval_cases i <;> interval_cases j <;> simp at hx hy lt <;> subst hx hy
      · simp [Occurrence.program?] at px py; exact absurd (px.trans py.symm) hneA.symm
      · simp [Occurrence.program?] at px py; exact absurd (px.trans py.symm) hneA.symm
      · exact ⟨rfl, rfl⟩
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hbi, _⟩ := hround
      rw [hhist] at hbi
      interval_cases i <;> simp [Occurrence.event?, emS] at hbi
    · interval_cases j <;> simp at hy <;> subst hy <;> cases hdel
    · interval_cases i <;> simp at hx <;> subst hx <;> simp [Occurrence.event?, emS] at ex
      · obtain rfl := ex; simp [Event.releaseOf?] at hrelOf; omega
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hwait, _⟩ := hcount
      rw [hhist] at hwait
      interval_cases j <;> simp [Occurrence.event?, emS] at hwait
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [hhist] at hdel
      interval_cases i <;> simp at hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
      rw [hhist] at hdel
      interval_cases i <;> simp at hdel
  have hnoHB : ¬ HB bad c3.history pv0.1 0 2 := by
    intro hhb
    cases hhb with
    | single d =>
      have := (hnoDirect _ _ d).1
      omega
    | tail hprev d =>
      have h1 : _ = 1 := (hnoDirect _ _ d).1
      rw [h1] at hprev
      cases hprev with
      | single d0 => have := (hnoDirect _ _ d0).1; omega
      | tail _ d0 => have := (hnoDirect _ _ d0).2; omega
  have hread0 : (Occurrence.segment aR (segR0.reads s) (segR0.writes s)).access pv0.1 .load .plain := by
    simp only [Occurrence.access]
    rw [hsegR0_eq]
    refine ⟨c0, List.mem_singleton_self _, ?_⟩
    simp only [List.mem_append]
    exact .inl (.inl (List.mem_map_of_mem hpv0))
  have hwrite2 : (Occurrence.issued aP emS).access pv0.1 .store .plain := by
    simp [Occurrence.access, emS, Event.accesses]
  have hrace : DataRace bad c3.history :=
    ⟨0, 2, .segment aR (segR0.reads s) (segR0.writes s), .issued aP emS, pv0.1,
      .load, .store, .plain, .plain, by decide, rfl, rfl, hread0, hwrite2,
      Or.inr rfl, (fun h => by cases h), hnoHB⟩
  refine ⟨⟨_, _, hrun, hrace⟩, fun hdrf => hdrf _ _ hrun hrace, fun hsafe => hsafe.2.1 _ _ hrun hrace⟩

/-- Unsigned (#1575). After receiver executes cut 0 of `eager [c0] cs` (reading stale `s`!),
all producers and all remaining cuts of `eager [c0] cs` can still run to completion, preserving
the stale output `(applyCanonical c0 s).cell p` on every `p ∈ c0.outputs` disjoint from
`cs.flatMap MultiChunk.outputs`. This gives a general `¬ DistEquiv` negative control whenever
the stale output differs from `finalState (c0 :: cs) s`. -/
theorem dropFirstWait_complete_stale {P : Type} (q : MultiLayout) (env : Launch P) (s : DistState)
    (hv : q.Valid env s) {c0 : MultiChunk} {cs : List MultiChunk} (hcs : q.chunks = c0 :: cs)
    (hdisjOut : ∀ p ∈ c0.outputs, p ∉ cs.flatMap MultiChunk.outputs) :
    let bad := q.launch env (eager [c0] cs)
    ∃ sched f, Run bad (bad.initial s) sched f ∧ Complete f ∧
      ∀ p ∈ c0.outputs, f.mem.cell p = (applyCanonical c0 s).cell p := by
  intro bad
  have hc0 : c0 ∈ q.chunks := by rw [hcs]; exact List.mem_cons_self ..
  let s1 := applyCanonical c0 s
  -- Every flag is still 0 in `s1` because `c0.outputs` is disjoint from `Pub q.chunks`
  have hs1_flag : ∀ c ∈ q.chunks, s1.cell c.flag = .of .nat 0 := by
    intro c hc
    have hnotOut : c.flag ∉ c0.outputs := fun ho =>
      hv.separate c0 hc0 c.flag (List.mem_append_left _ ho)
        (List.mem_flatMap.mpr ⟨c, hc, List.mem_cons_self ..⟩)
    rw [applyCanonical_frame hnotOut, hv.initial c hc]
  -- Helper: run one producer `pub` completely from PC 0 to `none` without touching any other PC or `c0.outputs`
  have runProducer : ∀ (pub : Cta) (hpub : pub ∈ q.producers) (cfg : Dist.Config Nat),
      cfg.pc (.cta pub) = some (.ready 0) →
      cfg.pending = [] →
      (∀ o ∈ cfg.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) →
      ∃ sched cfg', Run bad cfg sched cfg' ∧
        cfg'.pending = [] ∧
        (∀ o ∈ cfg'.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) ∧
        cfg'.pc = Function.update cfg.pc (.cta pub) none ∧
        (∀ p ∈ c0.outputs, cfg'.mem.cell p = cfg.mem.cell p) ∧
        (∀ c ∈ q.chunksFor pub, cfg'.mem.cell c.flag = .of .nat c.waitVal) ∧
        (∀ f, (∀ c ∈ q.chunksFor pub, f ≠ c.flag) →
          (∀ c ∈ q.chunksFor pub, f ∉ c.payload.map Prod.fst) →
          cfg'.mem.cell f = cfg.mem.cell f) := by
    intro pub hpub
    have hne : pub ≠ q.receiver := fun h => hv.different (h ▸ hpub)
    have hprogP : bad.program (.cta pub) = program (publish (q.chunksFor pub)) env.cells (.cta pub) := by
      simp [bad, MultiLayout.launch, hne, hpub]
    set W := Proof.allItems (q.chunksFor pub) with hW
    -- Induct on remaining steps `rem` from index `idx` to `W.length`
    suffices hgo : ∀ (rem idx : Nat) (hidx : idx + rem = W.length) (cfg : Dist.Config Nat),
        cfg.pc (.cta pub) = some (.ready idx) →
        cfg.pending = [] →
        (∀ o ∈ cfg.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) →
        ∃ sched cfg', Run bad cfg sched cfg' ∧
          cfg'.pending = [] ∧
          (∀ o ∈ cfg'.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) ∧
          cfg'.pc = Function.update cfg.pc (.cta pub) none ∧
          (∀ p ∈ c0.outputs, cfg'.mem.cell p = cfg.mem.cell p) ∧
          (∀ i (hi : i < W.length), idx ≤ i → cfg'.mem.cell W[i].addr = W[i].cell) ∧
          (∀ f, (∀ i (hi : i < W.length), idx ≤ i → f ≠ W[i].addr) →
            cfg'.mem.cell f = cfg.mem.cell f) by
      intro cfg hpc hpend hno
      obtain ⟨sched, cfg', hrun, hpend', hno', hpc', hout', hitems, hother⟩ :=
        hgo W.length 0 (Nat.zero_add _) cfg hpc hpend hno
      refine ⟨sched, cfg', hrun, hpend', hno', hpc', hout', ?_, ?_⟩
      · intro c hc
        obtain ⟨i, hi, ei⟩ := List.mem_iff_getElem.mp (Proof.flag_item hc)
        have := hitems i hi (Nat.zero_le _)
        rw [ei] at this; exact this
      · intro f hf1 hf2
        refine hother f fun i hi _ => ?_
        have hmem := List.getElem_mem hi
        rcases Proof.item_cases hmem with ⟨c, hc, pv, hpv, ei⟩ | ⟨c, hc, ei⟩
        · rw [ei]; exact fun heq => hf2 c hc (heq ▸ List.mem_map_of_mem hpv)
        · rw [ei]; exact hf1 c hc
    intro rem
    induction rem with
    | zero =>
      intro idx hidx cfg hpc hpend hno
      have hlen : idx = W.length := by omega
      subst hlen
      have hseg : (bad.program (.cta pub)).segment W.length = idleSegment (.cta pub) := by
        rw [hprogP]; simp only [program, Proof.publish_eq]
        have : (W.map Proof.PubItem.cut)[W.length]? = none := List.getElem?_eq_none (by simp)
        rw [this]
      have hnxt : ((bad.program (.cta pub)).next W.length cfg.mem).cursor = none := by
        rw [hprogP]; simp only [program, Proof.publish_eq]
        have hnone : (W.map Proof.PubItem.cut)[W.length]? = none := List.getElem?_eq_none (by simp)
        change (match (W.map Proof.PubItem.cut)[W.length]? >>= MultiCut.issue with
          | some (e, v) => Next.emitGroup ⟨.cta pub, e, v⟩ [] (fun _ => W.length + 1)
          | none => .finish).cursor = none
        rw [hnone]; rfl
      have hst : step bad cfg (.agent (.cta pub))
          { cfg with history := cfg.history ++ [.segment (.cta pub) ∅ ∅],
                     pc := Function.update cfg.pc (.cta pub) none } := by
        have h := step.segment hpc rfl (by rw [hseg]; rfl) (fun _ hp => by rw [hseg] at hp; simp [idleSegment] at hp)
          (by rw [hseg]; rfl)
        simpa [hseg, idleSegment, hnxt] using h
      refine ⟨[.agent (.cta pub)], _, .cons hst (.nil _), hpend, ?_, rfl,
        fun _ _ => rfl, fun i hi hle => by omega, fun _ _ => rfl⟩
      intro o ho a tr
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hno o ho a tr
      · simp [Occurrence.event?]
    | succ rem ih =>
      intro idx hidx cfg hpc hpend hno
      have hlt : idx < W.length := by omega
      set x := W[idx] with hx
      have hmem : x ∈ W := List.getElem_mem hlt
      have hcut : (publish (q.chunksFor pub))[idx]? = some x.cut := by
        rw [Proof.publish_eq, List.getElem?_map, List.getElem?_eq_getElem hlt]; rfl
      have hseg : (bad.program (.cta pub)).segment idx = x.cut.segment env.cells (.cta pub) := by
        rw [hprogP]; simp only [program]; rw [hcut]
      have hseg_empty : x.cut.compute = [] := by cases x <;> rfl
      have hnxt : ((bad.program (.cta pub)).next idx cfg.mem).cursor =
          some (.waiting (x.em (.cta pub)) [] (fun _ => idx + 1)) := by
        rw [hprogP]; simp only [program]; rw [hcut]
        change (match x.cut.issue with | some (e, v) => Next.emitGroup ⟨.cta pub, e, v⟩ [] (fun _ => idx + 1) | none => .finish).cursor = _
        rw [Proof.PubItem.cut_issue (.cta pub)]
        cases x <;> rfl
      let cfg1 : Dist.Config Nat :=
        { cfg with
          history := cfg.history ++ [Occurrence.segment (.cta pub) ∅ ∅]
          pc := Function.update cfg.pc (.cta pub) (some (.waiting (x.em (.cta pub)) [] (fun _ => idx + 1))) }
      have hst1 : step bad cfg (.agent (.cta pub)) cfg1 := by
        have hagent : ((bad.program (.cta pub)).segment idx).agent = .cta pub := by rw [hseg]; rfl
        have hacc0 : ∀ p, p ∈ ((bad.program (.cta pub)).segment idx).reads cfg.mem ∪
            ((bad.program (.cta pub)).segment idx).writes cfg.mem →
            AccessibleAt bad.symm (.cta pub) p ∧ ¬ InFlight cfg.trace p := by
          intro p hp; rw [hseg] at hp; simp [MultiCut.segment, hseg_empty] at hp
        have hrun0 : ((bad.program (.cta pub)).segment idx).run cfg.mem = some cfg.mem := by
          rw [hseg]; simp [MultiCut.segment, hseg_empty]
        have h := step.segment hpc rfl hagent hacc0 hrun0
        simpa [cfg1, hseg, MultiCut.segment, hseg_empty, hnxt] using h
      have hno1 : ∀ o ∈ cfg1.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
        intro o ho a tr
        simp only [cfg1, List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hno o ho a tr
        · simp [Occurrence.event?]
      have hacc : (x.em (.cta pub)).event.AccessibleBy bad.symm (x.em (.cta pub)).actor := by
        rcases Proof.item_cases hmem with ⟨c, hc, pv, hpv, ex⟩ | ⟨c, hc, ex⟩
        · obtain ⟨hcm, hcp⟩ := Proof.chunksFor_mem.mp hc
          intro k p m hm
          rw [ex] at hm ⊢
          simp only [Proof.PubItem.em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm ⊢
          obtain ⟨-, rfl, -⟩ := hm
          rw [← hcp]
          exact (hv.shared c hcm pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.1
        · obtain ⟨hcm, hcp⟩ := Proof.chunksFor_mem.mp hc
          intro k p m hm
          rw [ex] at hm ⊢
          simp only [Proof.PubItem.em, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hm ⊢
          obtain ⟨-, rfl, -⟩ := hm
          rw [← hcp]
          exact (hv.shared c hcm c.flag (List.mem_cons_self ..)).2.1
      have hfire : ∃ v, Fire bad cfg1.toMachine (x.em (.cta pub)) (cfg.mem.putCell x.addr x.cell) [] v := by
        cases x with
        | store p val =>
          refine ⟨none, ?_⟩
          have h := Fire.store (l := bad) (s := cfg1.toMachine) (.cta pub) p .plain val
          have hmem : bad.cells.put cfg1.mem p val = cfg.mem.putCell p val := by
            show env.cells.put cfg.mem p val = _; rw [hv.canonicalWrites]
          have hpnd : cfg1.toMachine.pending = [] := hpend
          rw [hmem, hpnd] at h
          exact h
        | bump f val mode =>
          refine ⟨none, ?_⟩
          have h := Fire.bump (l := bad) (s := cfg1.toMachine) (.cta pub) ⟨.word f, .set, val, mode⟩ 0 (fun h => by cases h)
          have hbm : bad.cells.put cfg1.mem f (.of .nat val) = cfg.mem.putCell f (.of .nat val) := by
            show env.cells.put cfg.mem f _ = _; rw [hv.canonicalWrites]
          have hpnd : cfg1.toMachine.pending = [] := hpend
          change Fire bad cfg1.toMachine _ (bad.cells.put cfg1.mem f (.of .nat val)) cfg1.toMachine.pending none at h
          rw [hbm, hpnd] at h
          exact h
      obtain ⟨v, hfire⟩ := hfire
      let cfg2 : Dist.Config Nat :=
        { toMachine := ⟨cfg.mem.putCell x.addr x.cell, cfg1.history ++ [.issued (.cta pub) (x.em (.cta pub))], []⟩
          pc := Function.update cfg1.pc (.cta pub) (some (.ready (idx + 1))) }
      have hst2 : step bad cfg1 (.agent (.cta pub)) cfg2 := by
        have hpend1 : cfg1.pending = [] := hpend
        have hfg : FireGroup bad (.cta pub) cfg1.toMachine [x.em (.cta pub)]
            ⟨cfg.mem.putCell x.addr x.cell, cfg1.history ++ [.issued (.cta pub) (x.em (.cta pub))], []⟩ [v] :=
          .cons hacc
            (fun _ p _ _ => by
              rw [toMachine_nil hpend1]; exact noInFlight_of_noInitiate hno1 cfg.mem p)
            (by rw [toMachine_nil hpend1]; exact noPendingFence_nil cfg.mem cfg1.history _)
            hfire (.nil _)
        have hactor : (x.em (.cta pub)).actor = .cta pub := by cases x <;> rfl
        have hpc1 : cfg1.pc (.cta pub) = some (.waiting (x.em (.cta pub)) [] (fun _ => idx + 1)) := by
          dsimp only [cfg1]; exact Function.update_self ..
        exact step.fire hpc1
          (fun y hy => by rw [List.mem_singleton.mp hy, hactor]; exact Proof.withinSelf' _) hfg
      have hno2 : ∀ o ∈ cfg2.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
        intro o ho a tr
        simp only [cfg2, List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hno1 o ho a tr
        · cases x <;> simp [Proof.PubItem.em, Occurrence.event?]
      obtain ⟨sched', cfg', hrun', hpend', hno', hpc', hout', hitems', hother'⟩ :=
        ih (idx + 1) (by omega) cfg2 (by simp [cfg2]) rfl hno2
      have hupd : Function.update cfg2.pc (.cta pub) none = Function.update cfg.pc (.cta pub) none := by
        simp [cfg2, cfg1, Function.update_idem]
      have hxNotOut : ∀ p ∈ c0.outputs, p ≠ x.addr := by
        intro p hp heq
        have hxp : Proof.Pub q.chunks x.addr := by
          rcases Proof.item_cases hmem with ⟨c, hc, pv, hpv, ex⟩ | ⟨c, hc, ex⟩
          · rw [ex]; exact ⟨c, (Proof.chunksFor_mem.mp hc).1, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
          · rw [ex]; exact ⟨c, (Proof.chunksFor_mem.mp hc).1, List.mem_cons_self ..⟩
        exact Proof.notPub_of_local hv hc0 (.inl hp) (heq ▸ hxp)
      refine ⟨.agent (.cta pub) :: .agent (.cta pub) :: sched', cfg',
        .cons hst1 (.cons hst2 hrun'), hpend', hno', hpc'.trans hupd, ?_, ?_, ?_⟩
      · intro p hp
        rw [hout' p hp]
        exact DistState.cell_putCell_ne cfg.mem (hxNotOut p hp) _
      · intro i hi hle
        rcases Nat.eq_or_lt_of_le hle with rfl | hgt
        · have hne_later : ∀ j (hj : j < W.length), idx + 1 ≤ j → x.addr ≠ W[j].addr := by
            intro j hj hge heq
            have hnd := Proof.allItems_addr_nodup (Proof.chunksFor_fresh hv.fresh pub)
            have hidx_lt : idx < (W.map Proof.PubItem.addr).length := by simp [hlt]
            have hj_lt : j < (W.map Proof.PubItem.addr).length := by simp [hj]
            have hget : (W.map Proof.PubItem.addr)[idx]'hidx_lt = (W.map Proof.PubItem.addr)[j]'hj_lt := by
              simp only [List.getElem_map]; exact hx ▸ heq
            have hinj := (List.Nodup.getElem_inj_iff hnd).mp hget
            omega
          rw [hother' x.addr hne_later]
          exact DistState.cell_putCell cfg.mem x.addr x.cell
        · exact hitems' i hi (by omega)
      · intro f hf
        rw [hother' f (fun j hj hge => hf j hj (by omega))]
        exact DistState.cell_putCell_ne cfg.mem (hf idx hlt (le_refl _)) _
  -- Step A: Receiver executes segment 0 of `eager [c0] cs` (computing `c0` on stale `s`!)
  let aR : Agent := .cta q.receiver
  let c_init := bad.initial s
  have hpcR0 : c_init.pc aR = some (.ready 0) := by
    simp [c_init, Launch.initial, bad, MultiLayout.launch, aR]
  have hbadRcv0 : (eager [c0] cs)[0]? = some ⟨[c0], cs[0]?.map Proof.waitIssue⟩ := by
    cases cs <;> rfl
  let segR0 := (bad.program aR).segment 0
  have hsegR0_eq : segR0 = (⟨[c0], cs[0]?.map Proof.waitIssue⟩ : MultiCut).segment env.cells aR := by
    simp [segR0, bad, MultiLayout.launch, program, aR, hbadRcv0]
  have hsegR0_run : segR0.run s = some s1 := by
    rw [hsegR0_eq]
    simp only [MultiCut.segment, List.foldl_cons, List.foldl_nil, s1]
    rw [show c0.apply env.cells s = applyCanonical c0 s by
      simp [MultiChunk.apply, applyCanonical, hv.canonicalWrites]; rfl]
  have hsegR0_acc : ∀ p, p ∈ segR0.reads s ∪ segR0.writes s →
      AccessibleAt bad.symm aR p ∧ ¬ InFlight c_init.trace p := by
    intro p hp
    refine ⟨?_, noInFlight_of_noInitiate (fun _ h => by cases h) s p⟩
    rw [hsegR0_eq] at hp
    rcases (Set.mem_union _ _ _).mp hp with ⟨d, hd, hf⟩ | ⟨d, hd, ho⟩
    · simp only [List.mem_singleton] at hd; subst hd
      simp only [List.mem_append, List.mem_map] at hf
      rcases hf with (⟨pv, hpv, rfl⟩ | hi) | ho
      · exact (hv.shared d hc0 pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.2
      · exact hv.localCells d hc0 p (List.mem_append_left _ hi)
      · exact hv.localCells d hc0 p (List.mem_append_right _ ho)
    · simp only [List.mem_singleton] at hd; subst hd
      exact hv.localCells d hc0 p (List.mem_append_right _ ho)
  let cfgR0 : Dist.Config Nat :=
    { c_init with
      mem := s1
      history := [Occurrence.segment aR (segR0.reads s) (segR0.writes s)]
      pc := Function.update c_init.pc aR (Proof.stg (eager [c0] cs) aR 1) }
  have hstR0 : step bad c_init (.agent aR) cfgR0 := by
    have hnxt : ((bad.program aR).next 0 s).cursor = Proof.stg (eager [c0] cs) aR 1 := by
      simp only [bad, MultiLayout.launch, aR, ite_true]
      exact Proof.next_cursor (eager [c0] cs) env.cells aR 0 s
    have hagentR : segR0.agent = aR := by rw [hsegR0_eq]; rfl
    simpa [cfgR0, c_init, Launch.initial, hnxt] using
      step.segment (seg := segR0) hpcR0 rfl hagentR hsegR0_acc hsegR0_run
  -- Step B: Run every producer in `q.producers` to completion
  have runAllProducers : ∀ (ps : List Cta) (hsub : ∀ p ∈ ps, p ∈ q.producers) (hnd : ps.Nodup)
      (cfg : Dist.Config Nat),
      (∀ p ∈ ps, cfg.pc (.cta p) = some (.ready 0)) →
      cfg.pending = [] →
      (∀ o ∈ cfg.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) →
      ∃ sched cfg', Run bad cfg sched cfg' ∧
        cfg'.pending = [] ∧
        (∀ o ∈ cfg'.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) ∧
        (∀ p ∈ ps, cfg'.pc (.cta p) = none) ∧
        (∀ a, (∀ p ∈ ps, a ≠ .cta p) → cfg'.pc a = cfg.pc a) ∧
        (∀ p ∈ c0.outputs, cfg'.mem.cell p = cfg.mem.cell p) ∧
        (∀ p ∈ ps, ∀ c ∈ q.chunksFor p, cfg'.mem.cell c.flag = .of .nat c.waitVal) ∧
        (∀ f, (∀ p ∈ ps, ∀ c ∈ q.chunksFor p, f ≠ c.flag ∧ f ∉ c.payload.map Prod.fst) →
          cfg'.mem.cell f = cfg.mem.cell f) := by
    intro ps
    induction ps with
    | nil =>
      intro _ _ cfg _ hpend hno
      exact ⟨[], cfg, .nil _, hpend, hno, (fun _ h => by cases h), (fun _ _ => rfl),
        (fun _ _ => rfl), (fun _ h => by cases h), (fun _ _ => rfl)⟩
    | cons p0 ps ih =>
      intro hsub hnd cfg hpcs hpend hno
      simp only [List.nodup_cons] at hnd
      have hp0 : p0 ∈ q.producers := hsub p0 (List.mem_cons_self ..)
      obtain ⟨sc1, cfg1, hr1, hpend1, hno1, hpc1, hout1, hflags1, hother1⟩ :=
        runProducer p0 hp0 cfg (hpcs p0 (List.mem_cons_self ..)) hpend hno
      have hpcs1 : ∀ p ∈ ps, cfg1.pc (.cta p) = some (.ready 0) := by
        intro p hp
        have hne : Agent.cta p ≠ Agent.cta p0 := fun h => hnd.1 (Agent.cta.inj h ▸ hp)
        rw [hpc1, Function.update_of_ne hne]
        exact hpcs p (List.mem_cons_of_mem _ hp)
      obtain ⟨sc2, cfg2, hr2, hpend2, hno2, hdone2, hkeep2, hout2, hflags2, hother2⟩ :=
        ih (fun p hp => hsub p (List.mem_cons_of_mem _ hp)) hnd.2 cfg1 hpcs1 hpend1 hno1
      refine ⟨sc1 ++ sc2, cfg2, runAppend hr1 hr2, hpend2, hno2, ?_, ?_, ?_, ?_, ?_⟩
      · intro p hp
        rcases List.mem_cons.mp hp with rfl | hp'
        · rw [hkeep2 (.cta p) (fun q' hq' h => hnd.1 (Agent.cta.inj h ▸ hq')), hpc1, Function.update_self]
        · exact hdone2 p hp'
      · intro a ha
        rw [hkeep2 a (fun p hp => ha p (List.mem_cons_of_mem _ hp)), hpc1,
          Function.update_of_ne (ha p0 (List.mem_cons_self ..))]
      · intro p hp
        rw [hout2 p hp, hout1 p hp]
      · intro p hp c hc
        rcases List.mem_cons.mp hp with rfl | hp'
        · have hdisj : ∀ p' ∈ ps, ∀ d ∈ q.chunksFor p', c.flag ≠ d.flag ∧ c.flag ∉ d.payload.map Prod.fst := by
            intro p' hp' d hd
            have hc' := (Proof.chunksFor_mem.mp hc)
            have hd' := (Proof.chunksFor_mem.mp hd)
            constructor
            · intro heq
              have hcd : c = d := Proof.sameChunk hv.fresh hc'.1 hd'.1 (p := c.flag) (by simp [Proof.words])
                (by rw [heq]; simp [Proof.words])
              subst hcd
              exact hnd.1 (hc'.2 ▸ hd'.2 ▸ hp')
            · exact Proof.flag_not_payload hv.fresh hc'.1 hd'.1
          rw [hother2 c.flag hdisj]
          exact hflags1 c hc
        · exact hflags2 p hp' c hc
      · intro f hf
        rw [hother2 f (fun p hp c hc => hf p (List.mem_cons_of_mem _ hp) c hc),
          hother1 f (fun c hc => (hf p0 (List.mem_cons_self ..) c hc).1)
            (fun c hc => (hf p0 (List.mem_cons_self ..) c hc).2)]
  have hnoR0 : ∀ o ∈ cfgR0.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
    intro o ho a tr
    simp only [cfgR0, List.mem_singleton] at ho
    subst ho; simp [Occurrence.event?]
  have hpcsR0 : ∀ p ∈ q.producers, cfgR0.pc (.cta p) = some (.ready 0) := by
    intro p hp
    have hne : Agent.cta p ≠ aR := fun h => hv.different (Agent.cta.inj h ▸ hp)
    have hmem : q.producers.any (fun p' => decide (Agent.cta p = Agent.cta p')) = true :=
      List.any_eq_true.mpr ⟨p, hp, by simp⟩
    simp only [cfgR0, Function.update_of_ne hne, c_init, Launch.initial, bad, MultiLayout.launch,
      hmem, or_true, ite_true, Option.map_some]
  obtain ⟨scP, cfgP, hrP, hpendP, hnoP, hdoneP, hkeepP, houtP, hflagsP, -⟩ :=
    runAllProducers q.producers (fun _ h => h) hv.producersNodup cfgR0 hpcsR0 rfl hnoR0
  have hflagsAll : ∀ c ∈ cs, cfgP.mem.cell c.flag = .of .nat c.waitVal := by
    intro c hc
    have hcm : c ∈ q.chunks := by rw [hcs]; exact List.mem_cons_of_mem _ hc
    have hpub := hv.chunkPublisher c hcm
    exact hflagsP c.publisher hpub c (Proof.chunksFor_mem.mpr ⟨hcm, rfl⟩)
  have hpcR_P : cfgP.pc aR = Proof.stg (eager [c0] cs) aR 1 := by
    rw [hkeepP aR (fun p hp h => hv.different (Agent.cta.inj h.symm ▸ hp))]
    simp [cfgR0]
  -- Step C: Run the receiver through the remaining `cs.length` cuts of `eager [c0] cs`
  obtain ⟨hElen, hEiss, _, hEcomp⟩ := Proof.eager_shape [c0] cs
  have runReceiverRest : ∀ (rem idx : Nat) (hidx : idx + rem = cs.length) (cfg : Dist.Config Nat),
      cfg.pc aR = Proof.stg (eager [c0] cs) aR (2 * idx + 1) →
      cfg.pending = [] →
      (∀ o ∈ cfg.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) →
      (∀ c ∈ cs, cfg.mem.cell c.flag = .of .nat c.waitVal) →
      (∀ p ∈ c0.outputs, cfg.mem.cell p = s1.cell p) →
      ∃ sched cfg', Run bad cfg sched cfg' ∧
        cfg'.pending = [] ∧
        cfg'.pc = Function.update cfg.pc aR none ∧
        (∀ p ∈ c0.outputs, cfg'.mem.cell p = s1.cell p) := by
    intro rem
    induction rem with
    | zero =>
      intro idx hidx cfg hpc hpend _ _ hout
      have hlen : idx = cs.length := by omega
      subst hlen
      have hnone : Proof.stg (eager [c0] cs) aR (2 * cs.length + 1) = none := by
        have hlt : cs.length < (eager [c0] cs).length := by omega
        have hodd : (2 * cs.length + 1) % 2 = 1 := by omega
        have hdiv : (2 * cs.length + 1) / 2 = cs.length := by omega
        simp only [Proof.stg, hodd, one_ne_zero, if_false, hdiv, List.getElem?_eq_getElem hlt]
        change ((eager [c0] cs)[cs.length].issue).map _ = none
        rw [hEiss cs.length hlt, List.getElem?_eq_none (le_refl _)]
        rfl
      rw [hnone] at hpc
      have hpcEq : cfg.pc = Function.update cfg.pc aR none := by
        funext a
        by_cases h : a = aR
        · subst h; rw [Function.update_self]; exact hpc
        · exact (Function.update_of_ne h _ _).symm
      exact ⟨[], cfg, .nil _, hpend, hpcEq, hout⟩
    | succ rem ih =>
      intro idx hidx cfg hpc hpend hno hflags hout
      have hlt : idx < cs.length := by omega
      have hltE : idx < (eager [c0] cs).length := by omega
      set c := cs[idx] with hc_def
      have hcm : c ∈ q.chunks := by rw [hcs]; exact List.mem_cons_of_mem _ (List.getElem_mem hlt)
      have hodd : (2 * idx + 1) % 2 = 1 := by omega
      have hdiv : (2 * idx + 1) / 2 = idx := by omega
      let emW : Emission := ⟨aR, .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue⟩
      have hpcW : cfg.pc aR = some (.waiting emW [] (fun _ => idx + 1)) := by
        rw [hpc]
        simp only [Proof.stg, hodd, one_ne_zero, if_false, hdiv, List.getElem?_eq_getElem hltE]
        change ((eager [c0] cs)[idx].issue).map _ = _
        rw [hEiss idx hltE, List.getElem?_eq_getElem hlt]
        rfl
      -- Wait fires immediately because `c.flag` is already `.of .nat c.waitVal`
      have haccW : emW.event.AccessibleBy bad.symm emW.actor := by
        intro k p m hm
        simp only [emW, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨-, rfl, -⟩ := hm
        exact (hv.shared c hcm c.flag (List.mem_cons_self ..)).2.2
      have hfireW : Fire bad cfg.toMachine emW cfg.mem [] (some (.of .nat c.waitVal)) := by
        have h := Fire.wait (l := bad) (s := cfg.toMachine) aR (.word c.flag) c.waitCmp c.waitVal
          c.acquireMode c.waitVal
          (by change (cfg.mem.cell c.flag).readAs .nat = some c.waitVal
              rw [hflags c (List.getElem_mem hlt), MemCell.readAs_of_same])
          (Proof.waitCmp_self (hv.waitCondition c hcm))
        simpa [hpend] using h
      have hfgW : FireGroup bad aR cfg.toMachine [emW]
          ⟨cfg.mem, cfg.history ++ [.issued aR emW], []⟩ [some (.of .nat c.waitVal)] :=
        .cons haccW
          (fun _ p _ _ => by rw [toMachine_nil hpend]; exact noInFlight_of_noInitiate hno cfg.mem p)
          (by rw [toMachine_nil hpend]; exact noPendingFence_nil cfg.mem cfg.history emW)
          hfireW (.nil _)
      let cfg1 : Dist.Config Nat :=
        { toMachine := ⟨cfg.mem, cfg.history ++ [.issued aR emW], []⟩
          pc := Function.update cfg.pc aR (some (.ready (idx + 1))) }
      have hstW : step bad cfg (.agent aR) cfg1 :=
        step.fire hpcW (fun y hy => by rw [List.mem_singleton.mp hy]; exact Proof.withinSelf' aR) hfgW
      have hno1 : ∀ o ∈ cfg1.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
        intro o ho a tr
        simp only [cfg1, List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hno o ho a tr
        · simp [Occurrence.event?, emW]
      -- Next segment `idx + 1` computes `[c]`
      have hltE1 : idx + 1 < (eager [c0] cs).length := by omega
      have hcomp1 : (eager [c0] cs)[idx + 1].compute = [c] := by
        rw [hEcomp (idx + 1) hltE1]
        simp [List.getElem?_eq_getElem hlt, hc_def]
      have hseg1_eq : (bad.program aR).segment (idx + 1) = (eager [c0] cs)[idx + 1].segment env.cells aR := by
        simp [bad, MultiLayout.launch, program, aR, List.getElem?_eq_getElem hltE1]
      have hseg1_run : ((bad.program aR).segment (idx + 1)).run cfg.mem = some (applyCanonical c cfg.mem) := by
        rw [hseg1_eq]; simp only [MultiCut.segment, hcomp1, List.foldl_cons, List.foldl_nil]
        rw [show c.apply env.cells cfg.mem = applyCanonical c cfg.mem by
          simp [MultiChunk.apply, applyCanonical, hv.canonicalWrites]; rfl]
      have hseg1_acc : ∀ p, p ∈ ((bad.program aR).segment (idx + 1)).reads cfg.mem ∪
          ((bad.program aR).segment (idx + 1)).writes cfg.mem →
          AccessibleAt bad.symm aR p ∧ ¬ InFlight cfg1.trace p := by
        intro p hp
        refine ⟨?_, noInFlight_of_noInitiate hno1 cfg.mem p⟩
        rw [hseg1_eq] at hp
        rcases (Set.mem_union _ _ _).mp hp with ⟨d, hd, hf⟩ | ⟨d, hd, ho⟩
        · rw [hcomp1] at hd; simp only [List.mem_singleton] at hd; subst hd
          simp only [List.mem_append, List.mem_map] at hf
          rcases hf with (⟨pv, hpv, rfl⟩ | hi) | ho
          · exact (hv.shared c hcm pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.2
          · exact hv.localCells c hcm p (List.mem_append_left _ hi)
          · exact hv.localCells c hcm p (List.mem_append_right _ ho)
        · rw [hcomp1] at hd; simp only [List.mem_singleton] at hd; subst hd
          exact hv.localCells c hcm p (List.mem_append_right _ ho)
      have hnxt1 : ((bad.program aR).next (idx + 1) cfg.mem).cursor =
          Proof.stg (eager [c0] cs) aR (2 * (idx + 1) + 1) := by
        simp only [bad, MultiLayout.launch, aR, ite_true]
        exact Proof.next_cursor (eager [c0] cs) env.cells aR (idx + 1) cfg.mem
      let cfg2 : Dist.Config Nat :=
        { cfg1 with
          mem := applyCanonical c cfg.mem
          history := cfg1.history ++ [Occurrence.segment aR (((bad.program aR).segment (idx + 1)).reads cfg.mem)
            (((bad.program aR).segment (idx + 1)).writes cfg.mem)]
          pc := Function.update cfg1.pc aR (Proof.stg (eager [c0] cs) aR (2 * (idx + 1) + 1)) }
      have hstS : step bad cfg1 (.agent aR) cfg2 := by
        have hagent1 : ((bad.program aR).segment (idx + 1)).agent = aR := by rw [hseg1_eq]; rfl
        have hpc1 : cfg1.pc aR = some (.ready (idx + 1)) := by dsimp only [cfg1]; exact Function.update_self ..
        simpa [cfg2, cfg1, hnxt1] using
          step.segment (a := aR) (pc := idx + 1) hpc1 rfl hagent1
            hseg1_acc hseg1_run
      have hno2 : ∀ o ∈ cfg2.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
        intro o ho a tr
        simp only [cfg2, List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hno1 o ho a tr
        · simp [Occurrence.event?]
      have hflags2 : ∀ d ∈ cs, cfg2.mem.cell d.flag = .of .nat d.waitVal := by
        intro d hd
        have hdm : d ∈ q.chunks := by rw [hcs]; exact List.mem_cons_of_mem _ hd
        have hnotOut : d.flag ∉ c.outputs := fun ho =>
          hv.separate c hcm d.flag (List.mem_append_left _ ho)
            (List.mem_flatMap.mpr ⟨d, hdm, List.mem_cons_self ..⟩)
        rw [show cfg2.mem = applyCanonical c cfg.mem from rfl, applyCanonical_frame hnotOut, hflags d hd]
      have hout2 : ∀ p ∈ c0.outputs, cfg2.mem.cell p = s1.cell p := by
        intro p hp
        have hnotOut : p ∉ c.outputs := fun ho =>
          hdisjOut p hp (List.mem_flatMap.mpr ⟨c, List.getElem_mem hlt, ho⟩)
        rw [show cfg2.mem = applyCanonical c cfg.mem from rfl, applyCanonical_frame hnotOut, hout p hp]
      obtain ⟨sc', cfg', hr', hpend', hpc', hout'⟩ :=
        ih (idx + 1) (by omega) cfg2 (by simp [cfg2]) rfl hno2 hflags2 hout2
      have hupd : Function.update cfg2.pc aR none = Function.update cfg.pc aR none := by
        simp [cfg2, cfg1, Function.update_idem]
      exact ⟨.agent aR :: .agent aR :: sc', cfg', .cons hstW (.cons hstS hr'), hpend',
        hpc'.trans hupd, hout'⟩
  obtain ⟨scR, cfgFinal, hrR, hpendF, hpcF, houtF⟩ :=
    runReceiverRest cs.length 0 (Nat.zero_add _) cfgP hpcR_P hpendP hnoP hflagsAll houtP
  have hfullRun : Run bad c_init (.agent aR :: (scP ++ scR)) cfgFinal :=
    .cons hstR0 (runAppend hrP hrR)
  have hcomp : Complete cfgFinal := by
    refine ⟨fun a => ?_, fun o ho => by rw [hpendF] at ho; cases ho⟩
    by_cases h1 : a = aR
    · subst h1; rw [hpcF, Function.update_self]
    · rw [hpcF, Function.update_of_ne h1]
      by_cases h2 : ∃ p ∈ q.producers, a = .cta p
      · obtain ⟨p, hp, rfl⟩ := h2; exact hdoneP p hp
      · push Not at h2
        rw [hkeepP a h2]
        simp only [cfgR0, Function.update_of_ne h1]
        have hnone : q.producers.any (fun p => decide (a = Agent.cta p)) = false := by
          rw [List.any_eq_false]; intro p hp; simp [h2 p hp]
        simp [c_init, Launch.initial, bad, MultiLayout.launch]
        exact ⟨h1, h2⟩
  exact ⟨_, cfgFinal, hfullRun, hcomp, houtF⟩

end DropWait

#axiomsClean MultiLayout.eager_correct
#axiomsClean MultiLayout.delayed_correct
#axiomsClean MultiLayout.overlap
#axiomsClean MultiLayout.overlap_completeOutput
#axiomsClean DropWait.dropFirstWait_races
#axiomsClean DropWait.dropFirstWait_complete_stale
#print_trust_assumptions MultiLayout.eager_correct
#print_trust_assumptions MultiLayout.delayed_correct
#print_trust_assumptions MultiLayout.overlap
#print_trust_assumptions MultiLayout.overlap_completeOutput
#print_trust_assumptions DropWait.dropFirstWait_races
#print_trust_assumptions DropWait.dropFirstWait_complete_stale

end
end VeriTile.Equiv.ChunkedMulti
