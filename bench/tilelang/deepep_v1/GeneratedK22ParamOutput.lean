import bench.tilelang.deepep_v1.GeneratedK22ParamRankTransfer

/-! # K22 symbolic output frame (#2597)

UNSIGNED. The history simulation constrains the addresses touched by generated
segments. It does not relate their stored data. The actual run supplies the frame
outside shared/local storage and the row-major images of the three output arrays.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Dist
open Layout (LayoutParams)
open GeneratedK22DrfTransfer (histRel_get k22Occ_access k22Hand_access)

open GeneratedK22ParamRankTransfer (k22P_tensorsAvoid_topk)

namespace ParamOutput

abbrev GPC := Except String TileLang.Scale.Cursor

/-- Rows, including partial last rows, use only in-bounds logical indices. -/
def Output (L : LayoutParams) (r : Rank) (p : Addr) : Prop :=
  (∃ e : Fin L.numExperts, p = Layout.numTokensPerExpertAddr r e) ∨
  (∃ d : Fin L.numRanks, p = Layout.numTokensPerRankAddr r d) ∨
  (∃ t : Fin L.numTokens, ∃ d : Fin L.numRanks,
    p = ⟨.global r, "is_token_in_rank", t.val * L.numRanks + d.val⟩)

variable {L : LayoutParams} {r : Rank} {cfg : Layout.K22BarrierCfg}
  {cc : Layout.K22ClearCfg} {m : DistState} {s : Config GPC} {u : Config Layout.K22PC}

private theorem reflected {q : Addr} (h : Layout.IsK22WrittenAddr L r q)
    (hs : ∀ c, (k22φ L q).space ≠ .shared c) : Output L r (k22φ L q) := by
  rcases h with ⟨bx, tx, col, _, _, _, rfl⟩ | ⟨bx, tx, col, _, _, _, _, rfl⟩ |
    ⟨e, he, rfl⟩ | ⟨d, hd, rfl⟩ | ⟨t, d, ht, hd, rfl⟩
  · exact False.elim (hs _ (k22φ_space_region _ _).1)
  · exact False.elim (hs _ (k22φ_space_region _ _).1)
  · exact .inl ⟨⟨e, he⟩, rfl⟩
  · exact .inr (.inl ⟨⟨d, hd⟩, rfl⟩)
  · exact .inr (.inr ⟨⟨t, ht⟩, ⟨d, hd⟩, k22φ_tok _ _ _ _⟩)

private theorem matched (h : K22SimRel cfg cc L r m s u) {o : Occurrence}
    (ho : o ∈ s.history) :
    ∃ pre ys, K22Occ L r pre o ys ∧ ∀ y ∈ ys, y ∈ u.history := by
  obtain ⟨bs, hb, hr⟩ := h.histSim
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp ho
  obtain ⟨ys, hy, he⟩ := histRel_get hr hi
  refine ⟨_, ys, he, fun y hm => ?_⟩
  have ht : y ∈ handEvents u.history := by
    rw [hb]
    exact List.mem_flatten.mpr ⟨ys, List.mem_iff_getElem?.mpr ⟨i, hy⟩, hm⟩
  exact (List.mem_filter.mp ht).1

/-- The simulated history excludes non-scratch stores to a different rank.
On the executing rank the input region is still treated as extra by OccSim. -/
theorem store_image (h : K22SimRel cfg cc L r m s u) {o : Occurrence}
    (ho : o ∈ s.history) {p : Addr} {mode : Mode} (hw : o.access p .store mode)
    (hs : ∀ c, p.space ≠ .shared c) (hl : ∀ c t, p.space ≠ .local c t) :
    (p.space = .global r ∧ p.region = "topk_idx") ∨ Output L r p := by
  obtain ⟨_, ys, hmatch, hsub⟩ := matched h ho
  obtain ⟨_, _, _, _, _, hh⟩ := k22Occ_access hmatch hw
  rcases hh with ⟨-, -, he | ⟨-, hc⟩ | ⟨q, rfl, y, hy, hq⟩⟩ | ⟨he, -⟩
  · rcases he with ⟨c, t, eq⟩ | ⟨bx, -, eq, -⟩ | ht
    · exact False.elim (hl _ _ eq)
    · exact False.elim (hs _ eq)
    · exact .inl ht
  · have hc' : ∃ c, p.space = .shared c :=
      hc.elim (fun t => k22RankCleared_shared L r t) (fun t => k22ExpCleared_shared L r t)
    obtain ⟨c, eq⟩ := hc'
    exact False.elim (hs c eq)
  · obtain ⟨_, hr⟩ := h.handRun
    exact .inr (reflected (k22Hand_access L r {} m hr (hsub y hy) hq).2 hs)
  · cases he

/-- Every generated prefix satisfying the simulation preserves all non-scratch
cells outside the three row-major outputs. This includes all other ranks' global cells.
The tensor check keeps the input disjoint from writable arguments. -/
theorem prefix_frame {env : Launch Unit} {threads : Agent → Option TileLang.Scale.ScaleArgs}
    {vals : List (Lean.Name × Int)} {σ : DistState} {cs : Schedule}
    (run : Run (genLaunchC env σ threads vals cfg cc)
      ((genLaunchC env σ threads vals cfg cc).initial σ) cs s)
    (h : K22SimRel cfg cc L r m s u)
    (avoid : ∀ o, K22TensorsAvoid threads ⟨.global r, "topk_idx", o⟩)
    {p : Addr} (hs : ∀ c, p.space ≠ .shared c) (hl : ∀ c t, p.space ≠ .local c t)
    (ho : ¬ Output L r p) :
    s.mem.cell p = σ.cell p := by
  let l := genLaunchC env σ threads vals cfg cc
  have go : ∀ {x y : Config GPC} {zs}, Run l x zs y →
      (∀ o ∈ y.history, o ∈ s.history) →
      y.mem.cell p = x.mem.cell p := by
    intro x y zs path
    induction path with
    | nil => exact fun _ => rfl
    | @cons x z y a xs mv rest ih =>
      intro sub
      rw [ih sub]
      have sub' : ∀ o ∈ z.history, o ∈ s.history := by
        obtain ⟨ext, eq⟩ := rest.history_ext
        intro o mem
        apply sub
        rw [eq]
        exact List.mem_append_left _ mem
      cases mv with
      | @segment a pc seg mem atPC code owner access success =>
        subst code
        refine genK22C_segFrame env σ threads (vals := vals) cfg cc a pc _ _ success p (fun hw => ?_)
        have hh := sub' (.segment a _ _) (List.mem_append_right _ List.mem_cons_self)
        rcases store_image h hh (p := p) (mode := .plain) hw hs hl with ht | hout
        · obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hh
          exact genK22C_run_topk_notWritten env σ threads cfg cc avoid run hi ht hw
        · exact ho hout
      | @fire a hd tl k final values atPC owned events =>
        refine fireGroup_cell_frame events (fun e he k mode ha => ?_)
        have hh : .issued a e ∈ s.history := by
          apply sub'
          rw [fireGroup_history_eq events]
          exact List.mem_append_right _ (List.mem_map_of_mem he)
        obtain ⟨_, _, hm, _⟩ := matched h hh
        obtain ⟨_, _, _, _, eq, _⟩ := k22Occ_access hm (p := p) (k := k) (m := mode) ha
        cases eq
      | @deliver pre post o b old outstanding =>
        obtain ⟨_, _, ⟨_, _, _, _, hx⟩, _⟩ := matched h
          (sub' (.delivered o.owner o.transfer o.start) (List.mem_append_right _ List.mem_cons_self))
        exact False.elim hx
  exact go run (fun _ => id)

#axiomsClean store_image
#axiomsClean prefix_frame

/-- A token offset at or above the product cannot be an output. This holds
also on the final partial rank CTA. -/
theorem token_outside (L : LayoutParams) (r i : Nat) (hi : L.numTokens * L.numRanks ≤ i) :
    ¬ Output L r ⟨.global r, "is_token_in_rank", i⟩ := by
  rintro (⟨e, h⟩ | ⟨d, h⟩ | ⟨t, d, h⟩)
  · exact (by decide : ("is_token_in_rank" : Triton.RegionName) ≠ "num_tokens_per_expert")
      (congrArg Addr.region h)
  · exact (by decide : ("is_token_in_rank" : Triton.RegionName) ≠ "num_tokens_per_rank")
      (congrArg Addr.region h)
  · have he := congrArg Addr.offset h
    change i = t.val * L.numRanks + d.val at he
    have hl := Nat.mul_le_mul_right L.numRanks t.isLt
    rw [Nat.succ_mul] at hl
    omega

/-- All output addresses are local to the executing rank. -/
theorem output_rank {p : Addr} (ho : Output L r p) : p.space = .global r := by
  rcases ho with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ <;> rfl

/-- The simulation alone has no information on generated memory. In
particular changing that component preserves the relation, with no claim
that the replacement has a run. -/
theorem sim_replace_mem (h : K22SimRel cfg cc L r m s u) (σ : DistState) :
    K22SimRel cfg cc L r m {s with mem := σ} u :=
  ⟨h.handRun, h.pcDomG, h.pcDomH, h.pcSim, h.histSim, h.pendG, h.pendU⟩

#axiomsClean token_outside
#axiomsClean output_rank
#axiomsClean sim_replace_mem

/-- A generated prefix on any one executing rank. The only layout and data
premises are those of the symbolic launch simulation. -/
theorem k22P_frame (shape : K22PShape L) (hr : r < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Launch Unit) {cs : Schedule}
    (hrun : Run (k22PLaunch L r (k22WEnvR env))
      (k22PInitial L r (k22WEnvR env)) cs s)
    {p : Addr} (hs : ∀ c, p.space ≠ .shared c) (hl : ∀ c t, p.space ≠ .local c t)
    (ho : ¬ Output L r p) :
    s.mem.cell p = (k22PMem L L.numRanks r).cell p := by
  obtain ⟨-, _, _, -, sim, -⟩ := k22P_run shape hr hrng env (k22PMem L L.numRanks r) hrun
  exact prefix_frame hrun sim (k22P_tensorsAvoid_topk L r) hs hl ho

/-- The final valid flat token offset is in the write domain. A real
nonempty prefix on rank 10 preserves the next offset and a peer's first
expert cell, for 257 tokens, 11 ranks, 33 experts and top-3. -/
theorem k22P_tail_frame :
    let env := k22WEnvR (Protocol.Examples.exampleEnv Protocol.Examples.writes)
    let sched := [Choice.agent (.thread (Layout.layoutCta 10 0) (0 / 32) 0)]
    let σ := k22PMem k22PTail k22PTail.numRanks 10
    let out : Addr := ⟨.global 10, "is_token_in_rank", 2826⟩
    let past : Addr := ⟨.global 10, "is_token_in_rank", 2827⟩
    let peer := Layout.numTokensPerExpertAddr 9 0
    Output k22PTail 10 out ∧ ¬ Output k22PTail 10 past ∧
    ∃ s, Run (k22PLaunch k22PTail 10 env) (k22PInitial k22PTail 10 env) sched s ∧
      s.history ≠ [] ∧ s.mem.cell past = σ.cell past ∧ s.mem.cell peer = σ.cell peer := by
  dsimp only
  have outside := token_outside k22PTail 10 2827 (by decide)
  obtain ⟨x, _, _, hx, nonempty, _, _⟩ := k22P_tail_run
  have ht : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]
    omega
  refine ⟨.inr (.inr ⟨⟨256, by decide⟩, ⟨10, by decide⟩, rfl⟩), outside, x, hx, nonempty, ?_, ?_⟩
  · exact k22P_frame k22PTail_shape (by decide : 10 < k22PTail.numRanks) ht _ hx
      (fun _ => by simp) (fun _ _ => by simp) outside
  · refine k22P_frame k22PTail_shape (by decide : 10 < k22PTail.numRanks) ht _ hx
      (fun _ => by simp [Layout.numTokensPerExpertAddr])
      (fun _ _ => by simp [Layout.numTokensPerExpertAddr]) (fun h => ?_)
    exact (by decide : Space.global 9 ≠ .global 10) (output_rank h)

#axiomsClean k22P_frame
#axiomsClean k22P_tail_frame
#print axioms k22P_frame
#print axioms k22P_tail_frame

end ParamOutput
end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
