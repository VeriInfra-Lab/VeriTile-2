import bench.dist.tutorials.T05.Proofs.PhysicalRuns

/-! Locate the actual physical payload in a completed candidate schedule. -/

namespace VeriTile.Bench.T05.Aligned.Physical
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.E2ReadsFromDetermined VeriTile.Triton
open private erased from bench.dist.tutorials.T05.Proofs.PhysicalRuns

private theorem run_extends {l : Launch P} {s f cs} (run : Run l s cs f) :
    ∃ extra, f.history = s.history ++ extra := by
  have fire {a prior es after vs} (g : FireGroup l a prior es after vs) :
      after.history = prior.history ++ es.map (.issued a) := by
    induction g with
    | nil => simp
    | cons _ _ _ _ _ ih => simpa [List.append_assoc] using ih
  induction run with
  | nil => exact ⟨[],by simp⟩
  | @cons s u f ch cs st _ ih =>
    have one : ∃ extra, u.history = s.history ++ extra := by
      cases st with
      | segment => exact ⟨_,rfl⟩
      | fire _ _ group => exact ⟨_,fire group⟩
      | deliver => exact ⟨_,rfl⟩
    obtain ⟨xs,first⟩ := one
    obtain ⟨ys,rest⟩ := ih
    exact ⟨xs++ys,by rw [rest,first,List.append_assoc]⟩

private theorem issued_of_map {h g : History} (maps : h.map erase = g.map erase)
    {i : Nat} {a : Agent} {e : Emission} (atI : h[i]? = some (.issued a e)) : g[i]? = some (.issued a e) := by
  have eq := congrArg (fun z : History => z[i]?) maps
  simp only [List.getElem?_map,atI,Option.map_some] at eq
  obtain ⟨o,atO,id⟩ := Option.map_eq_some_iff.mp eq.symm
  cases o <;> cases id
  exact atO

/-- Issued events occupy exactly the same positions in both histories. -/
theorem Correspond.issued_iff {s t} (h : Correspond n rows cols s t) {i : Nat} {a : Agent} {e : Emission} :
    s.history[i]? = some (.issued a e) ↔ t.history[i]? = some (.issued a e) := by
  have maps := erased (fun _ _ h => by cases h <;> rfl) h.hist
  exact ⟨issued_of_map maps,issued_of_map maps.symm⟩

/-- In every complete physical run, the tile's acquire fires before the
scheduler writes the physical K10 payload footprint into that same history. -/
theorem completed_payload {n lanes rows cols : Nat} {w : CellWrites} {initial : DistState} {cs f}
    (run : Run (physicalLaunch n lanes rows cols w) ((physicalLaunch n lanes rows cols w).initial initial) cs f)
    (done : Complete f) (r : Fin n) (b : Fin (tiles rows cols)) :
    ∃ k j : Nat, k < j ∧ f.history[k]? = some (.issued (Stream.tile r b)
      (take (Stream.tile r b) (Stream.streamCounter r Bool.true) .gpu lanes)) ∧
      f.history[j]? = some (.segment (Stream.tile r b) (descriptorReads r rows cols b) (@writesOf n rows cols r b)) := by
  let l := physicalLaunch n lanes rows cols w
  let a := Stream.tile r b
  let rd := descriptorReads r rows cols b
  let wr := @writesOf n rows cols r b
  let e := take a (Stream.streamCounter r Bool.true) .gpu lanes
  have go {s f tail} (rest : Run l s tail f) {pre} (pr : Run l (l.initial initial) pre s)
      (live : s.pc a ≠ none) (off : f.pc a = none) :
      ∃ k j : Nat, k < j ∧ f.history[k]? = some (.issued a e) ∧ f.history[j]? = some (.segment a rd wr) := by
    induction rest generalizing pre with
    | nil => exact (live off).elim
    | @cons s u f ch tail st remaining ih =>
      by_cases stopped : u.pc a = none
      · obtain ⟨old,oldRun,h⟩ := run_to_pilot pr
        have dec := decode_owner (Role.tile r b : Role n lanes rows cols)
        change decode _ _ _ _ a = _ at dec
        have last : s.pc a = some (.ready 1) ∧ u.history = s.history ++ [.segment a rd wr] := by
          cases st with
          | @segment actor pc seg data atPC code owner access ok =>
            change Function.update s.pc actor _ a = none at stopped
            by_cases same : a = actor
            · rw [← same] at atPC stopped code
              rw [Function.update_self] at stopped
              have log := (reachableShape oldRun).log a
              rw [h.pc,atPC] at log
              obtain ⟨gs,gsEq,upper,_⟩ := log
              simp [script,dec] at gsEq
              subst gs
              change pc ≤ 1 at upper
              interval_cases pc
              · simp [l,physicalLaunch,launch,agentProgram,dec,Role.groups,lineNext,Next.cursor] at stopped
              · refine ⟨atPC,?_⟩
                change s.history ++ [.segment actor (seg.reads s.mem) (seg.writes s.mem)] = _
                simp [← same,code,l,physicalLaunch,dec,a,rd,wr,physicalTileSeg]; rfl
            · exact (live (by simpa [Function.update_of_ne same] using stopped)).elim
          | @fire actor x xs k final vs atPC own groups =>
            change Function.update s.pc actor _ a = none at stopped
            by_cases same : a = actor
            · rw [same,Function.update_self] at stopped; cases stopped
            · exact (live (by simpa [Function.update_of_ne same] using stopped)).elim
          | deliver => exact (live stopped).elim
        obtain ⟨k,atOld⟩ := tileWaitOfReady (reachableShape oldRun) r b (h.pc ▸ last.1)
        have atWait : s.history[k]? = some (.issued a e) := h.issued_iff.mp atOld
        have limit := (List.getElem?_eq_some_iff.mp atWait).1
        obtain ⟨xs,after⟩ := run_extends remaining
        rw [last.2] at after
        exact ⟨k,s.history.length,limit,
          by rw [after,List.getElem?_append_left (by simp; omega),List.getElem?_append_left limit]; exact atWait,
          by rw [after,List.getElem?_append_left (by simp),List.getElem?_concat_length]⟩
      · exact ih (appendRuns' pr (.cons st (.nil _))) stopped off
  apply go run (.nil _)
  · change ((physicalLaunch n lanes rows cols w).start (Stream.tile r b)).map Cursor.ready ≠ none
    have dec := decode_owner (Role.tile r b : Role n lanes rows cols)
    change decode _ _ _ _ (Stream.tile r b) = _ at dec
    simp [physicalLaunch,launch,dec]
  · exact done.1 a

#axiomsClean completed_payload
end VeriTile.Bench.T05.Aligned.Physical
