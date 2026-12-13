import bench.dist.tutorials.T04.Proofs.GuardedEntry

/-! # K6 guard reads are actual reads (#1452)

The forward bound from WholeStage only rules out *extra* reads. We need
the converse to preserve the emitted footprint exactly on success. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

open private lazyStep lazyStep_eq atMostOne atMostOne_eq from bench.dist.tutorials.T04.Proofs.WholePath

private theorem active_of_mem {d : TileDType} {sh : TileShape} {s : BlockState}
    {mask : MaskOpt d sh} {i : TileIndex sh} (h : i ∈ activeLanes s mask) : mask.Active s i := by
  cases mask with
  | none => trivial
  | mask m | maskOther m _ =>
    cases e : evalOp m s with
    | none => simp [activeLanes, e] at h
    | some ms =>
      simp only [activeLanes, e, List.mem_filter] at h
      exact ⟨ms, e, h.2⟩

private theorem mem_actual {d : TileDType} {sh : TileShape} {mem : MemAccess d sh}
    {s : BlockState} {mask : MaskOpt d sh} {l : List BlockCell}
    (h : memCells mem s (activeLanes s mask) = some l) {z : BlockCell} (hz : z ∈ l) :
    z ∈ accessCells mem s (mask.Active s) := by
  cases mem with
  | region r off | ptr off =>
    simp only [memCells] at h
    split at h
    · obtain ⟨offs, he, rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hz
      exact ⟨offs, he, i, active_of_mem hi, rfl⟩
    · cases h
  | blockPtr p bc => cases h

private theorem op_actual {d : TileDType} {sh : TileShape} {o : Op d sh} {s : BlockState}
    {l : List BlockCell} (h : opCells o s = some l) {z : BlockCell} (hz : z ∈ l) :
    z ∈ opReads o s := by
  unfold opCells at h
  split at h
  · split at h
    · unfold opReads
      exact Or.inr (Or.inr (mem_actual h hz))
    · cases h
  · split at h <;> cases h
    cases hz

private theorem stmt_actual {st : Stmt} {s : BlockState} {l : List BlockCell × List BlockCell}
    (h : stmtCells st s = some l) {z : BlockCell} (hz : z ∈ l.1) : z ∈ (stmtFoot st s).1 := by
  cases st with
  | assign d sh r e =>
    simp only [stmtCells] at h
    obtain ⟨l', he, rfl⟩ := Option.map_eq_some_iff.mp h
    rw [stmtFoot]
    exact op_actual he hz
  | store d sh mem v mask =>
    simp only [stmtCells] at h
    split at h
    · obtain ⟨l', he, rfl⟩ := Option.map_eq_some_iff.mp h
      cases hz
    · cases h
  | _ => cases h

private theorem body_actual {z : BlockCell} : ∀ {ss : List Stmt} {s : BlockState}
    {l : List BlockCell × List BlockCell}, bodyCells ss s = some l → z ∈ l.1 →
      z ∈ (stmtsFoot ss s).1
  | [], _, _, h, hz => by simp only [bodyCells, Option.some.injEq] at h; subst h; cases hz
  | st :: rest, s, l, h, hz => by
    simp only [bodyCells, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs, g, hg, rfl⟩ := h
    rw [stmtsFoot, ← lazyStep_eq, hs]
    exact (List.mem_append.mp hz).imp (stmt_actual hf) (body_actual hg)

private theorem top_actual {st : Stmt} {s : BlockState} {l : List BlockCell × List BlockCell}
    (h : topCells st s = some l) {z : BlockCell} (hz : z ∈ l.1) : z ∈ (stmtFoot st s).1 := by
  unfold topCells at h
  split at h
  · split at h
    · simp only [bind, Option.bind_eq_some_iff] at h
      obtain ⟨a', ha, b', hb, u', hu, h⟩ := h
      rw [stmtFoot, ha, hb, hu]
      dsimp only
      split at h
      · cases h; cases hz
      · split at h
        next one =>
          rw [rangeIntFoot_lt one.1 one.2.1]
          exact Or.inr (Or.inl (body_actual h hz))
        next => cases h
    · cases h
  · exact stmt_actual h hz

private theorem code_actual {z : BlockCell} : ∀ {ss : List Stmt} {s : BlockState}
    {l : List BlockCell × List BlockCell}, codeCells ss s = some l → z ∈ l.1 →
      z ∈ (stmtsFoot ss s).1
  | [], _, _, h, hz => by simp only [codeCells, Option.some.injEq] at h; subst h; cases hz
  | st :: rest, s, l, h, hz => by
    simp only [codeCells, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs, g, hg, rfl⟩ := h
    rw [stmtsFoot, ← atMostOne_eq, hs]
    exact (List.mem_append.mp hz).imp (top_actual hf) (code_actual hg)

theorem guardReads_subset {c : Bool} {q : Route 2} {σ : DistState} (ok : guardAccepts c q σ) :
    guardReads c q ⊆ (Segment.ofStmts (agentOf q) (stageCode c)).reads σ := by
  obtain ⟨bank, count, mst, rows, recv, b, hm, hr, _, view⟩ := ok
  have h := stage_cells c q bank count mst rows recv b hm hr
  rw [← view] at h
  rintro a (rfl | rfl | ⟨rfl, rfl⟩)
  · exact ⟨(⟨"sum"⟩, q.2.val), code_actual h (by simp [stageReads]), rfl⟩
  · exact ⟨(⟨"sum"⟩, q.2.val+1), code_actual h (by simp [stageReads]), rfl⟩
  · exact ⟨(⟨"recv"⟩, q.2.val), code_actual h (by simp [stageReads]), rfl⟩

#axiomsClean guardReads_subset
#print_trust_assumptions guardReads_subset

end
end VeriTile.Bench.T04.WholeLaunch
