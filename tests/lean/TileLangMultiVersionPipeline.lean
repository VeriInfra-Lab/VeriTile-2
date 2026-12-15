import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1550, #102 Q2 (b)). Tests for `VeriTile.TileLang.MultiVersionPipeline`:
* Exact transcription checks for pinned TileLang `ComputeBufferVersions`
  (`src/transform/inject_pipeline.cc:1478-1533`).
* Acceptance 1: standard `order = [0, 1]`, `stage = [0, 1]` copy/compute schedule succeeds
  with `numVersions = 2` for every trip count `n` and matches the single-version serial loop
  (`[1, 2]` vs `#1403`'s single-buffer `[2, 2]`), plus a two-buffer GEMM-like `stage = [0, 0, 1]`
  schedule (`bufA`, `bufB`).
* Acceptance 2: the `#1403` `writeRead` negative (`stage = [1, 0]`) still fails
  `MultiVersionObligation` for EVERY version count `V : Nat`.
* Edge-case controls:
  - insufficient version count (`V = 1`) still fails `stage = [0, 1]`;
  - arbitrary stage gap `stage = [0, d]` succeeds for every `V ≥ d + 1`;
  - general `k`-stage chain (`k ≥ 2` statements, `k - 1` pipelined buffers) succeeds for every
    `n` with `V ≥ 2`;
  - long-span 3-stage pipeline (`stage = [0, 1, 2]`, `order = [0, 1, 2]`): `V = 3` succeeds,
    `V = 2` fails on `n = 3`;
  - order optimization (`stage = [0, 1, 2]`, `order = [2, 1, 0]`): `ComputeBufferVersions = 2`
    succeeds for every `n`, while `V = 1` fails;
  - same-stage order reversal (`stage = [0, 0]`, `order = [1, 0]`) fails for every `V`;
  - anti-dependence / loop-carried buffer (`readWriteSV`, `stage = [0, 1]`): `V = 1` fails
    `MultiVersionObligation`, and `V = 2` fails `IterBufferIndependent` and diverges from the
    single-version serial loop;
  - `order = [1, 0]`, `stage = [0, 1]` succeeds even with `V = 1`. -/
namespace TileLangMultiVersionPipelineTests
open Lean VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.MultiVersionPipeline

/-! ### `tilelangComputeBufferVersions` checks (`inject_pipeline.cc:1478-1533`) -/

#guard tilelangComputeBufferVersions [0, 1] [0, 1] [0] [1] == 2
#guard tilelangComputeBufferVersions [1, 0] [0, 1] [0] [1] == 1
#guard tilelangComputeBufferVersions [0, 1] [1, 0] [0] [1] == 1
#guard tilelangComputeBufferVersions [0, 1] [0, 0] [0] [1] == 1
#guard tilelangComputeBufferVersions [0, 1] [0, 1] [] [1] == 1
#guard tilelangComputeBufferVersions [0, 1, 2] [0, 1, 2] [0] [2] == 3
#guard tilelangComputeBufferVersions [2, 1, 0] [0, 1, 2] [0] [2] == 2
#guard tilelangComputeBufferVersions [0, 1, 2] [0, 0, 1] [0] [2] == 2
#guard tilelangComputeBufferVersions [0, 1, 2] [0, 0, 1] [1] [2] == 2

/-! ### Acceptance 1: standard `order = [0, 1]`, `stage = [0, 1]` copy/compute schedule -/

/-- Standard `stage = [0, 1]` schedule with the TileLang-computed version count `2` satisfies
`MultiVersionObligation` and matches the single-version serial loop for every `n : Nat`. -/
theorem pos_stage01_writeRead_general (n : Nat)
    (s : MVState Unit Nat (List Nat)) (sv : SVState Unit Nat (List Nat)) (hext : s.ext = sv.ext) :
    let V := tilelangComputeBufferVersions [0, 1] [0, 1] [0] [1]
    MultiVersionObligation (fun _ => V) writeReadSV n 2 [0, 1] [0, 1] ∧
    runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps n 2 [0, 1] [0, 1]) s =
      runSteps (mvStep (fun _ => V) writeReadSV) (serialSteps n 2) s ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps n 2 [0, 1] [0, 1]) s).ext =
      (runSteps Erase.writeRead (serialSteps n 2) (sv.buf (), sv.ext)).2 :=
  writeRead_stage01_multiversion_eq_serial n 2 (Nat.le_refl 2) s sv hext

/-- Concrete witness for `n = 2`: multi-version `stage = [0, 1]` logs `[1, 2]`, matching
serial `Erase.writeRead` (unlike single-buffer `[2, 2]`). -/
theorem pos_stage01_concrete_n2 :
    (runSteps (mvStep (fun _ => 2) writeReadSV) (pipelineSteps 2 2 [0, 1] [0, 1])
        (initMVState (fun _ => 0) [])).ext = [1, 2] ∧
    (runSteps Erase.writeRead (serialSteps 2 2) (0, [])).2 = [1, 2] := by
  have h := (pos_stage01_writeRead_general 2 (initMVState (fun _ => 0) []) ⟨fun _ => 0, []⟩ rfl).2.2
  have hser : (runSteps Erase.writeRead (serialSteps 2 2) (0, [])).2 = [1, 2] := by decide
  exact ⟨h.trans hser, hser⟩

/-- Concrete witness for `n = 4`: multi-version `stage = [0, 1]` logs `[1, 2, 3, 4]`. -/
theorem pos_stage01_concrete_n4 :
    (runSteps (mvStep (fun _ => 2) writeReadSV) (pipelineSteps 4 2 [0, 1] [0, 1])
        (initMVState (fun _ => 0) [])).ext = [1, 2, 3, 4] := by
  have h := (pos_stage01_writeRead_general 4 (initMVState (fun _ => 0) []) ⟨fun _ => 0, []⟩ rfl).2.2
  exact h.trans (by decide)

/-! ### Two-buffer GEMM-like `stage = [0, 0, 1]`, `order = [0, 1, 2]` schedule -/

private inductive GemmBuf | bufA | bufB
  deriving DecidableEq

/-- A 3-statement GEMM-like body over two pipelined shared buffers (`bufA`, `bufB`) and a
non-pipelined accumulator `ext : Nat`:
* statement `0`: copy `i + 1` into `bufA`,
* statement `1`: copy `2 * i + 1` into `bufB`,
* statement `2`: accumulate `bufA * bufB` into `ext`. -/
private def gemmBody : Nat × Nat → SVState GemmBuf Nat Nat → SVState GemmBuf Nat Nat
  | (i, 0), sv => { buf := fun b => match b with | .bufA => i + 1 | .bufB => sv.buf .bufB, ext := sv.ext }
  | (i, 1), sv => { buf := fun b => match b with | .bufA => sv.buf .bufA | .bufB => 2 * i + 1, ext := sv.ext }
  | (_, _), sv => { buf := sv.buf, ext := sv.ext + sv.buf .bufA * sv.buf .bufB }

private def gemmFootprint : BodyFootprint gemmBody where
  readsBuf j b := match b with
    | .bufA => j ≠ 0 ∧ j ≠ 1
    | .bufB => j ≠ 0 ∧ j ≠ 1
  writesBuf j b := match b with
    | .bufA => j = 0
    | .bufB => j = 1
  readsExt j := j ≠ 0 ∧ j ≠ 1
  writesExt j := j ≠ 0 ∧ j ≠ 1
  buf_frame i j sv b hnw := by
    cases b <;> cases j with
    | zero => first | exact absurd rfl hnw | rfl
    | succ j' =>
      cases j' with
      | zero => first | exact absurd rfl hnw | rfl
      | succ _ => rfl
  ext_frame i j sv hnw := by
    cases j with
    | zero => rfl
    | succ j' =>
      cases j' with
      | zero => rfl
      | succ _ => exact absurd ⟨Nat.succ_ne_zero _, by omega⟩ hnw
  buf_reads_determine i j sv₁ sv₂ b hw _ _ := by
    cases b <;> cases j with
    | zero => first | rfl | exact absurd hw (by omega)
    | succ j' =>
      cases j' with
      | zero => first | exact absurd hw (by omega) | rfl
      | succ _ => exact absurd hw (by omega)
  ext_reads_determine i j sv₁ sv₂ hw hbuf hext := by
    cases j with
    | zero => exact absurd rfl hw.1
    | succ j' =>
      cases j' with
      | zero => exact absurd rfl hw.2
      | succ _ =>
        simp only [gemmBody]
        have h1 := hbuf .bufA ⟨Nat.succ_ne_zero _, by omega⟩
        have h2 := hbuf .bufB ⟨Nat.succ_ne_zero _, by omega⟩
        have h3 := hext ⟨Nat.succ_ne_zero _, by omega⟩
        rw [h1, h2, h3]

private theorem gemmBody_iterBufferIndependent : IterBufferIndependent gemmBody 3 := by
  intro i sv₁ sv₂ hext
  change (gemmBody (i, 2) (gemmBody (i, 1) (gemmBody (i, 0) sv₁))).ext =
    (gemmBody (i, 2) (gemmBody (i, 1) (gemmBody (i, 0) sv₂))).ext
  simp [gemmBody, hext]

private def gemmVersions : GemmBuf → Nat
  | .bufA => tilelangComputeBufferVersions [0, 1, 2] [0, 0, 1] [0] [2]
  | .bufB => tilelangComputeBufferVersions [0, 1, 2] [0, 0, 1] [1] [2]

/-- Two-buffer copy-A / copy-B / compute schedule (`order = [0, 1, 2]`, `stage = [0, 0, 1]`)
with version counts computed by `tilelangComputeBufferVersions` matches the single-version
serial accumulator for every `n : Nat`. -/
theorem pos_gemm_twoBuf_stage001 (n : Nat)
    (s : MVState GemmBuf Nat Nat) (sv : SVState GemmBuf Nat Nat) (hext : s.ext = sv.ext) :
    MultiVersionObligation gemmVersions gemmBody n 3 [0, 1, 2] [0, 0, 1] ∧
    (runSteps (mvStep gemmVersions gemmBody) (pipelineSteps n 3 [0, 1, 2] [0, 0, 1]) s).ext =
      (runSteps gemmBody (serialSteps n 3) sv).ext := by
  have hvalid : ScheduleValidFor gemmFootprint gemmVersions 3 [0, 1, 2] [0, 0, 1] := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      have hcases : (j₁ = 1 ∧ j₂ = 0) ∨ (j₁ = 2 ∧ j₂ = 0) ∨ (j₁ = 2 ∧ j₂ = 1) := by omega
      rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact Or.inr ⟨rfl, by decide⟩
      · exact Or.inl (by decide)
      · exact Or.inl (by decide)
    · intro j₁ j₂ hj₁ hj₂ hstg he
      have hcases : (j₁ = 0 ∧ j₂ = 2) ∨ (j₁ = 1 ∧ j₂ = 2) := by
        have h1 : j₁ = 0 ∨ j₁ = 1 ∨ j₁ = 2 := by omega
        have h2 : j₂ = 0 ∨ j₂ = 1 ∨ j₂ = 2 := by omega
        rcases h1 with rfl | rfl | rfl <;> rcases h2 with rfl | rfl | rfl <;>
          simp at hstg <;> simp
      rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.1 rfl
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.2 rfl
    · intro j₁ j₂ b hj₁ hj₂ hstg hbc
      cases b
      · exact tilelangComputeBufferVersions_sufficient gemmFootprint .bufA 3 [0, 1, 2] [0, 0, 1]
          [0] [2] 0
          (fun j _ hj => by dsimp [gemmFootprint] at hj; subst hj; exact ⟨List.mem_cons_self, rfl⟩)
          (fun j hjk hj => by
            dsimp [gemmFootprint] at hj
            have : j = 2 := by omega
            subst this; exact ⟨List.mem_cons_self, by decide⟩)
          j₁ j₂ hj₁ hj₂ hstg hbc
      · exact tilelangComputeBufferVersions_sufficient gemmFootprint .bufB 3 [0, 1, 2] [0, 0, 1]
          [1] [2] 0
          (fun j _ hj => by dsimp [gemmFootprint] at hj; subst hj; exact ⟨List.mem_cons_self, rfl⟩)
          (fun j hjk hj => by
            dsimp [gemmFootprint] at hj
            have : j = 2 := by omega
            subst this; exact ⟨List.mem_cons_self, by decide⟩)
          j₁ j₂ hj₁ hj₂ hstg hbc
  exact ⟨multiVersionObligation_of_scheduleValid hvalid n,
    mvPipeline_ext_eq_svSerial_of_scheduleValid gemmBody_iterBufferIndependent hvalid n s sv hext⟩

/-- Concrete dot-product check for `gemmBody` (`n = 4`): `1*1 + 2*3 + 3*5 + 4*7 = 50`. -/
theorem pos_gemm_twoBuf_concrete_n4 :
    (runSteps (mvStep gemmVersions gemmBody) (pipelineSteps 4 3 [0, 1, 2] [0, 0, 1])
        (initMVState (fun _ => 0) 0)).ext = 50 := by
  have h := (pos_gemm_twoBuf_stage001 4 (initMVState (fun _ => 0) 0) ⟨fun _ => 0, 0⟩ rfl).2
  exact h.trans (by decide)

/-! ### Acceptance 2: `#1403` `writeRead` negative (`stage = [1, 0]`) still fails for all `V` -/

theorem neg_stage10_fails_all_versions (V : Nat) :
    ¬ MultiVersionObligation (fun _ => V) writeReadSV 2 2 [0, 1] [1, 0] ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps 2 2 [0, 1] [1, 0])
        (initMVState (fun _ => 0) [])).ext = (if V ≤ 1 then [0, 1] else [0, 0]) ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps 2 2 [0, 1] [1, 0])
        (initMVState (fun _ => 0) [])).ext ≠
      (runSteps Erase.writeRead (serialSteps 2 2) (0, [])).2 :=
  writeRead_stage10_fails_all_versions V

/-! ### Edge-case controls -/

private theorem schedule_stage01_n2 :
    pipelineSteps 2 2 [0, 1] [0, 1] = [(0, 0), (1, 0), (0, 1), (1, 1)] := by
  have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
  have hp := pipelineSteps_perm 2 2 [0, 1] [0, 1]
  rw [hs] at hp
  have keys : ∀ a ∈ [(0, 0), (0, 1), (1, 0), (1, 1)], ∀ b ∈ [(0, 0), (1, 0), (0, 1), (1, 1)],
      keyLe (pipelineKey [0, 1] [0, 1] a) (pipelineKey [0, 1] [0, 1] b) = true →
      keyLe (pipelineKey [0, 1] [0, 1] b) (pipelineKey [0, 1] [0, 1] a) = true → a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 2 2 [0, 1] [0, 1]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

/-- Control 1 (insufficient version count `V = 1` on `stage = [0, 1]`): reproduces `#1403`'s
failure (`MultiVersionObligation` fails on reversed pair `(1, 0)` vs `(0, 1)`, and the output
log is `[2, 2] ≠ [1, 2]`). -/
theorem neg_stage01_v1_fails :
    ¬ MultiVersionObligation (fun _ => 1) writeReadSV 2 2 [0, 1] [0, 1] ∧
    (runSteps (mvStep (fun _ => 1) writeReadSV) (pipelineSteps 2 2 [0, 1] [0, 1])
        (initMVState (fun _ => 0) [])).ext = [2, 2] := by
  refine ⟨?_, ?_⟩
  · intro hob
    have hcomm := hob (1, 0) (0, 1) (by rw [schedule_stage01_n2]; decide) (by decide)
      (initMVState (fun _ => 0) [])
    have hext := congrArg MVState.ext hcomm
    simp [mvStep, writeSlice, sliceAt, writeReadSV, initMVState, versionSlot] at hext
  · rw [schedule_stage01_n2]
    simp [runSteps, mvStep, writeSlice, sliceAt, writeReadSV, initMVState, versionSlot]

/-- Control 2 (arbitrary stage gap `stage = [0, d]`, `order = [0, 1]`): for every `n`, every
stage gap `d`, and every version count `V ≥ d + 1`, `writeReadSV` satisfies
`MultiVersionObligation` and matches `Erase.writeRead` serial. -/
theorem pos_arbitrary_stage_gap (n d V : Nat) (hV : d + 1 ≤ V)
    (s : MVState Unit Nat (List Nat)) (sv : SVState Unit Nat (List Nat)) (hext : s.ext = sv.ext) :
    MultiVersionObligation (fun _ => V) writeReadSV n 2 [0, 1] [0, d] ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps n 2 [0, 1] [0, d]) s).ext =
      (runSteps Erase.writeRead (serialSteps n 2) (sv.buf (), sv.ext)).2 := by
  have hvalid : ScheduleValidFor writeReadSV_footprint (fun _ => V) 2 [0, 1] [0, d] := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      have : j₁ = 1 ∧ j₂ = 0 := by omega
      rcases this with ⟨rfl, rfl⟩
      by_cases hd : 0 < d
      · exact Or.inl (by simpa using hd)
      · have hd0 : d = 0 := by omega
        subst hd0
        exact Or.inr ⟨rfl, by decide⟩
    · intro j₁ j₂ hj₁ hj₂ hstg he
      have : j₁ = 0 ∧ j₂ = 1 := by
        have hcases : (j₁ = 0 ∨ j₁ = 1) ∧ (j₂ = 0 ∨ j₂ = 1) := by omega
        (rcases hcases with ⟨rfl | rfl, rfl | rfl⟩ <;> simp at hstg); trivial
      rcases this with ⟨rfl, rfl⟩
      rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h rfl
    · intro j₁ j₂ _ hj₁ hj₂ hstg _
      have : j₁ = 0 ∧ j₂ = 1 := by
        have hcases : (j₁ = 0 ∨ j₁ = 1) ∧ (j₂ = 0 ∨ j₂ = 1) := by omega
        (rcases hcases with ⟨rfl | rfl, rfl | rfl⟩ <;> simp at hstg); trivial
      rcases this with ⟨rfl, rfl⟩
      have hd : 0 < d := by simpa using hstg
      have hreq : pairRequiredVersions [0, 1] [0, d] 0 1 = d + 1 := by
        unfold pairRequiredVersions
        have hs0 : ([0, d] : List Nat).getD 0 0 = 0 := rfl
        have hs1 : ([0, d] : List Nat).getD 1 0 = d := rfl
        have ho0 : ([0, 1] : List Nat).getD 0 0 = 0 := rfl
        have ho1 : ([0, 1] : List Nat).getD 1 0 = 1 := rfl
        rw [hs0, hs1, ho0, ho1]
        simp [hd]
      rw [hreq]
      exact hV
  have hob := multiVersionObligation_of_scheduleValid hvalid n
  have hsv := mvPipeline_ext_eq_svSerial (fun _ => V) writeReadSV n 2 [0, 1] [0, d]
    writeReadSV_iterBufferIndependent hob s sv hext
  exact ⟨hob, hsv.trans (congrArg Prod.snd (runSteps_writeReadSV_eq_erase (serialSteps n 2) sv))⟩

/-! ### General `k`-stage chain pipeline (`k ≥ 2` statements, `k - 1` buffers) -/

/-- A `k`-stage chain body (`k ≥ 2`) with pipelined buffers `0, …, k - 2` (`BufId = Nat`):
* statement `0` writes `i + 1` into buffer `0`;
* statement `j` (`0 < j < k - 1`) reads buffer `j - 1` and writes `buf (j - 1) + 1` into buffer `j`;
* statement `k - 1` reads buffer `k - 2` and appends `buf (k - 2) + 1` to the log `ext`. -/
private def chainBody (k : Nat) (step : Nat × Nat)
    (sv : SVState Nat Nat (List Nat)) : SVState Nat Nat (List Nat) :=
  if step.2 = 0 then
    { buf := fun b => if b = 0 then step.1 + 1 else sv.buf b, ext := sv.ext }
  else if step.2 + 1 < k then
    { buf := fun b => if b = step.2 then sv.buf (step.2 - 1) + 1 else sv.buf b, ext := sv.ext }
  else if step.2 + 1 = k then
    { buf := sv.buf, ext := sv.ext ++ [sv.buf (step.2 - 1) + 1] }
  else sv

private def chainFootprint (k : Nat) : BodyFootprint (chainBody k) where
  readsBuf j b := j ≠ 0 ∧ j < k ∧ b = j - 1
  writesBuf j b := (j = 0 ∧ b = 0) ∨ (j ≠ 0 ∧ j + 1 < k ∧ b = j)
  readsExt j := j ≠ 0 ∧ j + 1 = k
  writesExt j := j ≠ 0 ∧ j + 1 = k
  buf_frame i j sv b hnw := by
    dsimp only [chainBody]
    split
    · rename_i hj0
      have hb0 : b ≠ 0 := fun hb => hnw (Or.inl ⟨hj0, hb⟩)
      simp [hb0]
    · rename_i hj0
      split
      · rename_i hjk
        have hbj : b ≠ j := fun hb => hnw (Or.inr ⟨hj0, hjk, hb⟩)
        simp [hbj]
      · split <;> rfl
  ext_frame i j sv hnw := by
    dsimp only [chainBody]
    split
    · rfl
    · rename_i hj0
      split
      · rfl
      · split
        · rename_i heq
          exact absurd ⟨hj0, heq⟩ hnw
        · rfl
  buf_reads_determine i j sv₁ sv₂ b hw hbuf _ := by
    dsimp only [chainBody]
    split
    · rename_i hj0
      have hb0 : b = 0 := by
        rcases hw with ⟨_, hb0⟩ | ⟨hne, _, _⟩
        · exact hb0
        · exact absurd hj0 hne
      simp [hb0]
    · rename_i hj0
      split
      · rename_i hjk
        have hbj : b = j := by
          rcases hw with ⟨h0, _⟩ | ⟨_, _, hbj⟩
          · exact absurd h0 hj0
          · exact hbj
        simp only [hbj, ↓reduceIte]
        rw [hbuf (j - 1) ⟨hj0, by omega, rfl⟩]
      · rename_i hnjk
        rcases hw with ⟨h0, _⟩ | ⟨_, hjk, _⟩
        · exact absurd h0 hj0
        · exact absurd hjk hnjk
  ext_reads_determine i j sv₁ sv₂ hw hbuf hext := by
    dsimp only [chainBody]
    rcases hw with ⟨hj0, heq⟩
    simp only [hj0, heq, Nat.lt_irrefl, ↓reduceIte]
    rw [hext ⟨hj0, heq⟩, hbuf (j - 1) ⟨hj0, by omega, rfl⟩]

private theorem chainBody_prefix_buf (k i : Nat) :
    ∀ (m : Nat), m + 1 < k →
      ∀ (sv : SVState Nat Nat (List Nat)),
        (runSteps (chainBody k) ((List.range (m + 1)).map (i, ·)) sv).buf m = i + m + 1 ∧
        (runSteps (chainBody k) ((List.range (m + 1)).map (i, ·)) sv).ext = sv.ext
  | 0, _, sv => by
    have hr : (List.range 1).map (i, ·) = [(i, 0)] := rfl
    rw [hr]
    simp [runSteps, chainBody]
  | m + 1, hm, sv => by
    have hr : (List.range (m + 2)).map (i, ·) = (List.range (m + 1)).map (i, ·) ++ [(i, m + 1)] := by
      rw [List.range_succ, List.map_append]; rfl
    have happend : ∀ (l₁ l₂ : List (Nat × Nat)) (s : SVState Nat Nat (List Nat)),
        runSteps (chainBody k) (l₁ ++ l₂) s =
          runSteps (chainBody k) l₂ (runSteps (chainBody k) l₁ s) := by
      intro l₁
      induction l₁ with
      | nil => intro _ _; rfl
      | cons a l₁ ih => intro l₂ s; simp only [List.cons_append, runSteps_cons]; exact ih l₂ _
    rw [hr, happend]
    obtain ⟨hbuf, hext⟩ := chainBody_prefix_buf k i m (by omega) sv
    simp only [runSteps_cons, runSteps_nil]
    dsimp only [chainBody]
    have hne : ¬ (m + 1 = 0) := Nat.succ_ne_zero m
    simp only [hne, hm, ↓reduceIte, Nat.add_sub_cancel, hbuf, hext]
    exact ⟨by omega, trivial⟩

private theorem chainBody_iterBufferIndependent (k : Nat) (hk : 2 ≤ k) :
    IterBufferIndependent (chainBody k) k := by
  intro i sv₁ sv₂ hext
  have hkr : k = (k - 1) + 1 := by omega
  have hr : (List.range k).map (i, ·) = (List.range (k - 1)).map (i, ·) ++ [(i, k - 1)] := by
    conv_lhs => rw [hkr]
    rw [List.range_succ, List.map_append]; rfl
  have happend : ∀ (l₁ l₂ : List (Nat × Nat)) (s : SVState Nat Nat (List Nat)),
      runSteps (chainBody k) (l₁ ++ l₂) s =
        runSteps (chainBody k) l₂ (runSteps (chainBody k) l₁ s) := by
    intro l₁
    induction l₁ with
    | nil => intro _ _; rfl
    | cons a l₁ ih => intro l₂ s; simp only [List.cons_append, runSteps_cons]; exact ih l₂ _
  rw [hr, happend, happend]
  have hkm : k - 1 = (k - 2) + 1 := by omega
  rw [hkm]
  obtain ⟨hb1, he1⟩ := chainBody_prefix_buf k i (k - 2) (by omega) sv₁
  obtain ⟨hb2, he2⟩ := chainBody_prefix_buf k i (k - 2) (by omega) sv₂
  simp only [runSteps_cons, runSteps_nil]
  dsimp only [chainBody]
  have hne : ¬ (k - 2 + 1 = 0) := Nat.succ_ne_zero _
  have heq : k - 2 + 1 + 1 = k := by omega
  simp only [hne, heq, Nat.lt_irrefl, ↓reduceIte, Nat.add_sub_cancel, hb1, hb2, he1, he2, hext]

/-- Control 3 (general `k`-stage chain pipeline): for EVERY `k ≥ 2`, EVERY trip count `n`, and
EVERY version count `V ≥ 2`, the `k`-stage schedule `order = List.range k`, `stage = List.range k`
satisfies `MultiVersionObligation` and matches the single-version serial loop. -/
theorem pos_kStage_chain (k n V : Nat) (hk : 2 ≤ k) (hV : 2 ≤ V)
    (s : MVState Nat Nat (List Nat)) (sv : SVState Nat Nat (List Nat)) (hext : s.ext = sv.ext) :
    MultiVersionObligation (fun _ => V) (chainBody k) n k (List.range k) (List.range k) ∧
    (runSteps (mvStep (fun _ => V) (chainBody k))
        (pipelineSteps n k (List.range k) (List.range k)) s).ext =
      (runSteps (chainBody k) (serialSteps n k) sv).ext := by
  have hgetD : ∀ j < k, (List.range k).getD j 0 = j := by
    intro j hj
    simp [List.getD_eq_getElem?_getD, hj]
  have hvalid : ScheduleValidFor (chainFootprint k) (fun _ => V) k (List.range k) (List.range k) := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      rw [hgetD j₁ hj₁, hgetD j₂ hj₂]
      exact Or.inl hlt
    · intro j₁ j₂ hj₁ hj₂ hstg he
      rw [hgetD j₁ hj₁, hgetD j₂ hj₂] at hstg
      dsimp [BodyFootprint.extConflict, chainFootprint] at he
      rcases he with ⟨⟨_, h1⟩, ⟨_, h2⟩⟩ | ⟨⟨_, h2⟩, ⟨_, h1⟩⟩ | ⟨⟨_, h1⟩, ⟨_, h2⟩⟩ <;> omega
    · intro j₁ j₂ b hj₁ hj₂ hstg hbc
      rw [hgetD j₁ hj₁, hgetD j₂ hj₂] at hstg
      dsimp [BodyFootprint.bufConflict, chainFootprint] at hbc
      have hdiff : j₂ = j₁ + 1 := by
        rcases hbc with ⟨hw, hr⟩ | ⟨hw, hr⟩ | ⟨hw₁, hw₂⟩
        · rcases hr with ⟨_, _, hb⟩
          rcases hw with ⟨rfl, rfl⟩ | ⟨_, _, rfl⟩ <;> omega
        · rcases hr with ⟨_, _, hb⟩
          rcases hw with ⟨rfl, rfl⟩ | ⟨_, _, rfl⟩ <;> omega
        · rcases hw₁ with ⟨rfl, rfl⟩ | ⟨_, _, rfl⟩ <;>
          rcases hw₂ with ⟨_, _⟩ | ⟨_, _, _⟩ <;> omega
      unfold pairRequiredVersions
      rw [hgetD j₁ hj₁, hgetD j₂ hj₂]
      simp only [hstg, ↓reduceIte]
      omega
  exact ⟨multiVersionObligation_of_scheduleValid hvalid n,
    mvPipeline_ext_eq_svSerial_of_scheduleValid (chainBody_iterBufferIndependent k hk) hvalid n s sv hext⟩

/-- Concrete 4-stage chain witness (`k = 4`, `n = 4`, `V = 2`): logs `[4, 5, 6, 7]`. -/
theorem pos_4Stage_chain_concrete :
    (runSteps (mvStep (fun _ => 2) (chainBody 4))
        (pipelineSteps 4 4 (List.range 4) (List.range 4))
        (initMVState (fun _ => 0) [])).ext = [4, 5, 6, 7] := by
  have h := (pos_kStage_chain 4 4 2 (by omega) (by omega)
    (initMVState (fun _ => 0) []) ⟨fun _ => 0, []⟩ rfl).2
  exact h.trans (by decide)

/-! ### Long-span 3-stage pipeline & `ComputeBufferVersions` order optimization -/

/-- A 3-statement body where statement `0` writes `i + 1` to buffer `()`, statement `1` is a
no-op, and statement `2` logs buffer `()` to `ext`. -/
private def span3Body : Nat × Nat → SVState Unit Nat (List Nat) → SVState Unit Nat (List Nat)
  | (i, 0), sv => { buf := fun _ => i + 1, ext := sv.ext }
  | (_, 1), sv => sv
  | (_, _), sv => { buf := sv.buf, ext := sv.ext ++ [sv.buf ()] }

private def span3Footprint : BodyFootprint span3Body where
  readsBuf j _ := j ≠ 0 ∧ j ≠ 1
  writesBuf j _ := j = 0
  readsExt j := j ≠ 0 ∧ j ≠ 1
  writesExt j := j ≠ 0 ∧ j ≠ 1
  buf_frame i j sv b hnw := by
    cases j with
    | zero => exact absurd rfl hnw
    | succ j' => cases j' <;> rfl
  ext_frame i j sv hnw := by
    cases j with
    | zero => rfl
    | succ j' =>
      cases j' with
      | zero => rfl
      | succ _ => exact absurd ⟨Nat.succ_ne_zero _, by omega⟩ hnw
  buf_reads_determine i j sv₁ sv₂ b hw _ _ := by
    cases j with
    | zero => rfl
    | succ _ => exact absurd hw (Nat.succ_ne_zero _)
  ext_reads_determine i j sv₁ sv₂ hw hbuf hext := by
    cases j with
    | zero => exact absurd rfl hw.1
    | succ j' =>
      cases j' with
      | zero => exact absurd rfl hw.2
      | succ _ =>
        simp only [span3Body]
        rw [hext ⟨Nat.succ_ne_zero _, by omega⟩, hbuf () ⟨Nat.succ_ne_zero _, by omega⟩]

private theorem span3Body_iterBufferIndependent : IterBufferIndependent span3Body 3 := by
  intro i sv₁ sv₂ hext
  change (span3Body (i, 2) (span3Body (i, 1) (span3Body (i, 0) sv₁))).ext =
    (span3Body (i, 2) (span3Body (i, 1) (span3Body (i, 0) sv₂))).ext
  simp [span3Body, hext]

/-- Control 4a (long-span 3-stage pipeline with `order = [0, 1, 2]`, `stage = [0, 1, 2]`):
`tilelangComputeBufferVersions = 3` succeeds for every `n : Nat`. -/
theorem pos_3stage_v3 (n : Nat)
    (s : MVState Unit Nat (List Nat)) (sv : SVState Unit Nat (List Nat)) (hext : s.ext = sv.ext) :
    let V := tilelangComputeBufferVersions [0, 1, 2] [0, 1, 2] [0] [2]
    MultiVersionObligation (fun _ => V) span3Body n 3 [0, 1, 2] [0, 1, 2] ∧
    (runSteps (mvStep (fun _ => V) span3Body) (pipelineSteps n 3 [0, 1, 2] [0, 1, 2]) s).ext =
      (runSteps span3Body (serialSteps n 3) sv).ext := by
  have hvalid : ScheduleValidFor span3Footprint
      (fun _ => tilelangComputeBufferVersions [0, 1, 2] [0, 1, 2] [0] [2]) 3 [0, 1, 2] [0, 1, 2] := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      have hcases : (j₁ = 1 ∧ j₂ = 0) ∨ (j₁ = 2 ∧ j₂ = 0) ∨ (j₁ = 2 ∧ j₂ = 1) := by omega
      rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact Or.inl (by decide)
    · intro j₁ j₂ hj₁ hj₂ hstg he
      have h1 : j₁ = 0 ∨ j₁ = 1 ∨ j₁ = 2 := by omega
      have h2 : j₂ = 0 ∨ j₂ = 1 ∨ j₂ = 2 := by omega
      rcases h1 with rfl | rfl | rfl <;> rcases h2 with rfl | rfl | rfl <;>
        simp at hstg
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.1 rfl
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.1 rfl
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.2 rfl
    · intro j₁ j₂ _ hj₁ hj₂ hstg hbc
      exact tilelangComputeBufferVersions_sufficient span3Footprint () 3 [0, 1, 2] [0, 1, 2]
        [0] [2] 0
        (fun j _ hj => by dsimp [span3Footprint] at hj; subst hj; exact ⟨List.mem_cons_self, rfl⟩)
        (fun j hjk hj => by
          dsimp [span3Footprint] at hj
          have : j = 2 := by omega
          subst this; exact ⟨List.mem_cons_self, by decide⟩)
        j₁ j₂ hj₁ hj₂ hstg hbc
  exact ⟨multiVersionObligation_of_scheduleValid hvalid n,
    mvPipeline_ext_eq_svSerial_of_scheduleValid span3Body_iterBufferIndependent hvalid n s sv hext⟩

private theorem schedule_3stage_n3 :
    pipelineSteps 3 3 [0, 1, 2] [0, 1, 2] =
      [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (2, 2)] := by
  have hs : serialSteps 3 3 =
      [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)] := by decide
  have hp := pipelineSteps_perm 3 3 [0, 1, 2] [0, 1, 2]
  rw [hs] at hp
  have keys : ∀ a ∈ [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
      ∀ b ∈ [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (2, 2)],
      keyLe (pipelineKey [0, 1, 2] [0, 1, 2] a) (pipelineKey [0, 1, 2] [0, 1, 2] b) = true →
      keyLe (pipelineKey [0, 1, 2] [0, 1, 2] b) (pipelineKey [0, 1, 2] [0, 1, 2] a) = true →
      a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 3 3 [0, 1, 2] [0, 1, 2]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

/-- Control 4b (insufficient version count `V = 2 < 3` on long-span 3-stage pipeline):
step `(2, 0)` runs before `(0, 2)` and collides on slot `2 % 2 = 0 = 0 % 2`, failing
`MultiVersionObligation` and corrupting the output log to `[3, 2, 3]` instead of `[1, 2, 3]`. -/
theorem neg_3stage_v2_insufficient :
    ¬ MultiVersionObligation (fun _ => 2) span3Body 3 3 [0, 1, 2] [0, 1, 2] ∧
    (runSteps (mvStep (fun _ => 2) span3Body) (pipelineSteps 3 3 [0, 1, 2] [0, 1, 2])
        (initMVState (fun _ => 0) [])).ext = [3, 2, 3] ∧
    (runSteps span3Body (serialSteps 3 3) ⟨fun _ => 0, []⟩).ext = [1, 2, 3] := by
  refine ⟨?_, ?_, by decide⟩
  · intro hob
    have hcomm := hob (2, 0) (0, 2) (by rw [schedule_3stage_n3]; decide) (by decide)
      (initMVState (fun _ => 0) [])
    have hext := congrArg MVState.ext hcomm
    simp [mvStep, writeSlice, sliceAt, span3Body, initMVState, versionSlot] at hext
  · rw [schedule_3stage_n3]
    simp [runSteps, mvStep, writeSlice, sliceAt, span3Body, initMVState, versionSlot]

/-- Control 4c (TileLang `ComputeBufferVersions` order optimization, `inject_pipeline.cc:1520-1530`):
with `order = [2, 1, 0]` and `stage = [0, 1, 2]`, `tilelangComputeBufferVersions` decrements `3`
to `2`, and `V = 2` suffices for every `n : Nat`. -/
theorem pos_3stage_revOrder_v2 (n : Nat)
    (s : MVState Unit Nat (List Nat)) (sv : SVState Unit Nat (List Nat)) (hext : s.ext = sv.ext) :
    let V := tilelangComputeBufferVersions [2, 1, 0] [0, 1, 2] [0] [2]
    V = 2 ∧
    MultiVersionObligation (fun _ => V) span3Body n 3 [2, 1, 0] [0, 1, 2] ∧
    (runSteps (mvStep (fun _ => V) span3Body) (pipelineSteps n 3 [2, 1, 0] [0, 1, 2]) s).ext =
      (runSteps span3Body (serialSteps n 3) sv).ext := by
  have hvalid : ScheduleValidFor span3Footprint
      (fun _ => tilelangComputeBufferVersions [2, 1, 0] [0, 1, 2] [0] [2]) 3 [2, 1, 0] [0, 1, 2] := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      have hcases : (j₁ = 1 ∧ j₂ = 0) ∨ (j₁ = 2 ∧ j₂ = 0) ∨ (j₁ = 2 ∧ j₂ = 1) := by omega
      rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact Or.inl (by decide)
    · intro j₁ j₂ hj₁ hj₂ hstg he
      have h1 : j₁ = 0 ∨ j₁ = 1 ∨ j₁ = 2 := by omega
      have h2 : j₂ = 0 ∨ j₂ = 1 ∨ j₂ = 2 := by omega
      rcases h1 with rfl | rfl | rfl <;> rcases h2 with rfl | rfl | rfl <;>
        simp at hstg
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.1 rfl
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.1 rfl
      · rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h.2 rfl
    · intro j₁ j₂ _ hj₁ hj₂ hstg hbc
      exact tilelangComputeBufferVersions_sufficient span3Footprint () 3 [2, 1, 0] [0, 1, 2]
        [0] [2] 0
        (fun j _ hj => by dsimp [span3Footprint] at hj; subst hj; exact ⟨List.mem_cons_self, rfl⟩)
        (fun j hjk hj => by
          dsimp [span3Footprint] at hj
          have : j = 2 := by omega
          subst this; exact ⟨List.mem_cons_self, by decide⟩)
        j₁ j₂ hj₁ hj₂ hstg hbc
  exact ⟨rfl, multiVersionObligation_of_scheduleValid hvalid n,
    mvPipeline_ext_eq_svSerial_of_scheduleValid span3Body_iterBufferIndependent hvalid n s sv hext⟩

private theorem schedule_3stage_revOrder_n2 :
    pipelineSteps 2 3 [2, 1, 0] [0, 1, 2] =
      [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (1, 2)] := by
  have hs : serialSteps 2 3 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] := by decide
  have hp := pipelineSteps_perm 2 3 [2, 1, 0] [0, 1, 2]
  rw [hs] at hp
  have keys : ∀ a ∈ [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
      ∀ b ∈ [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (1, 2)],
      keyLe (pipelineKey [2, 1, 0] [0, 1, 2] a) (pipelineKey [2, 1, 0] [0, 1, 2] b) = true →
      keyLe (pipelineKey [2, 1, 0] [0, 1, 2] b) (pipelineKey [2, 1, 0] [0, 1, 2] a) = true →
      a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 2 3 [2, 1, 0] [0, 1, 2]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

/-- Control 4d (`V = 1 < 2` fails on `order = [2, 1, 0]`, `stage = [0, 1, 2]`): `(1, 0)` runs
before `(0, 2)` and collides on slot `0`. -/
theorem neg_3stage_revOrder_v1_insufficient :
    ¬ MultiVersionObligation (fun _ => 1) span3Body 2 3 [2, 1, 0] [0, 1, 2] ∧
    (runSteps (mvStep (fun _ => 1) span3Body) (pipelineSteps 2 3 [2, 1, 0] [0, 1, 2])
        (initMVState (fun _ => 0) [])).ext = [2, 2] := by
  refine ⟨?_, ?_⟩
  · intro hob
    have hcomm := hob (1, 0) (0, 2) (by rw [schedule_3stage_revOrder_n2]; decide) (by decide)
      (initMVState (fun _ => 0) [])
    have hext := congrArg MVState.ext hcomm
    simp [mvStep, writeSlice, sliceAt, span3Body, initMVState, versionSlot] at hext
  · rw [schedule_3stage_revOrder_n2]
    simp [runSteps, mvStep, writeSlice, sliceAt, span3Body, initMVState, versionSlot]

/-! ### Same-stage order reversal & anti-dependence / loop-carried buffer controls -/

private theorem schedule_sameStage_revOrder_n2 :
    pipelineSteps 2 2 [1, 0] [0, 0] = [(0, 1), (0, 0), (1, 1), (1, 0)] := by
  have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
  have hp := pipelineSteps_perm 2 2 [1, 0] [0, 0]
  rw [hs] at hp
  have keys : ∀ a ∈ [(0, 0), (0, 1), (1, 0), (1, 1)], ∀ b ∈ [(0, 1), (0, 0), (1, 1), (1, 0)],
      keyLe (pipelineKey [1, 0] [0, 0] a) (pipelineKey [1, 0] [0, 0] b) = true →
      keyLe (pipelineKey [1, 0] [0, 0] b) (pipelineKey [1, 0] [0, 0] a) = true → a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 2 2 [1, 0] [0, 0]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

/-- Control 5 (same-stage intra-iteration order reversal `order = [1, 0]`, `stage = [0, 0]`):
fails `MultiVersionObligation` for EVERY version count `V : Nat`. -/
theorem neg_sameStage_revOrder_fails_all_versions (V : Nat) :
    ¬ MultiVersionObligation (fun _ => V) writeReadSV 2 2 [1, 0] [0, 0] := by
  have hslot0 : versionSlot (fun _ => V) () 0 = 0 := by unfold versionSlot; split <;> simp
  intro hob
  have hcomm := hob (0, 1) (0, 0) (by rw [schedule_sameStage_revOrder_n2]; decide) (by decide)
    (initMVState (fun _ => 0) [])
  have hext := congrArg MVState.ext hcomm
  simp [mvStep, writeSlice, sliceAt, writeReadSV, initMVState, hslot0] at hext

/-- Loop-carried / anti-dependence body: statement `0` reads and logs `buf` (reading the value
written by the PREVIOUS iteration in single-version serial execution), and statement `1` writes
`i + 1` into `buf`. -/
private def readWriteSV : Nat × Nat → SVState Unit Nat (List Nat) → SVState Unit Nat (List Nat)
  | (_, 0), sv => { buf := sv.buf, ext := sv.ext ++ [sv.buf ()] }
  | (i, _), sv => { buf := fun _ => i + 1, ext := sv.ext }

/-- Control 6a (anti-dependence with `V = 1 = tilelangComputeBufferVersions [0, 1] [0, 1] [1] [0]`):
because `def = 1 > 0 = use`, TileLang allocates `1` version; `(1, 0)` runs before `(0, 1)` on
slot `0`, failing `MultiVersionObligation` and logging `[0, 0]` instead of serial `[0, 1]`. -/
theorem neg_antiDep_v1_fails_obligation :
    tilelangComputeBufferVersions [0, 1] [0, 1] [1] [0] = 1 ∧
    ¬ MultiVersionObligation (fun _ => 1) readWriteSV 2 2 [0, 1] [0, 1] ∧
    (runSteps (mvStep (fun _ => 1) readWriteSV) (pipelineSteps 2 2 [0, 1] [0, 1])
        (initMVState (fun _ => 0) [])).ext = [0, 0] ∧
    (runSteps readWriteSV (serialSteps 2 2) ⟨fun _ => 0, []⟩).ext = [0, 1] := by
  refine ⟨rfl, ?_, ?_, by decide⟩
  · intro hob
    have hcomm := hob (1, 0) (0, 1) (by rw [schedule_stage01_n2]; decide) (by decide)
      (initMVState (fun _ => 0) [])
    have hext := congrArg MVState.ext hcomm
    simp [mvStep, writeSlice, sliceAt, readWriteSV, initMVState, versionSlot] at hext
  · rw [schedule_stage01_n2]
    simp [runSteps, mvStep, writeSlice, sliceAt, readWriteSV, initMVState, versionSlot]

/-- Control 6b (necessity of `IterBufferIndependent`): forcibly multi-versioning the
loop-carried `readWriteSV` body with `V = 2` breaks single-version equivalence (`[0, 0] ≠ [0, 1]`)
and violates `IterBufferIndependent`. -/
theorem neg_antiDep_not_iterBufferIndependent :
    ¬ IterBufferIndependent readWriteSV 2 ∧
    (runSteps (mvStep (fun _ => 2) readWriteSV) (pipelineSteps 2 2 [0, 1] [0, 1])
        (initMVState (fun _ => 0) [])).ext = [0, 0] ∧
    (runSteps readWriteSV (serialSteps 2 2) ⟨fun _ => 0, []⟩).ext = [0, 1] := by
  refine ⟨?_, ?_, by decide⟩
  · intro hlocal
    have h := hlocal 0 ⟨fun _ => 0, []⟩ ⟨fun _ => 1, []⟩ rfl
    revert h; decide
  · rw [schedule_stage01_n2]
    simp [runSteps, mvStep, writeSlice, sliceAt, readWriteSV, initMVState, versionSlot]

/-- Control 7 (`order = [1, 0]`, `stage = [0, 1]`, matching `#1403` `order10_serial`):
`tilelangComputeBufferVersions` returns `1` and even `V = 1` satisfies `MultiVersionObligation`
for every `n : Nat`. -/
theorem pos_order10_stage01_v1 (n : Nat)
    (s : MVState Unit Nat (List Nat)) (sv : SVState Unit Nat (List Nat)) (hext : s.ext = sv.ext) :
    let V := tilelangComputeBufferVersions [1, 0] [0, 1] [0] [1]
    V = 1 ∧
    MultiVersionObligation (fun _ => V) writeReadSV n 2 [1, 0] [0, 1] ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps n 2 [1, 0] [0, 1]) s).ext =
      (runSteps Erase.writeRead (serialSteps n 2) (sv.buf (), sv.ext)).2 := by
  have hvalid : ScheduleValidFor writeReadSV_footprint
      (fun _ => tilelangComputeBufferVersions [1, 0] [0, 1] [0] [1]) 2 [1, 0] [0, 1] := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      have : j₁ = 1 ∧ j₂ = 0 := by omega
      rcases this with ⟨rfl, rfl⟩
      exact Or.inl (by decide)
    · intro j₁ j₂ hj₁ hj₂ hstg he
      have : j₁ = 0 ∧ j₂ = 1 := by
        have hcases : (j₁ = 0 ∨ j₁ = 1) ∧ (j₂ = 0 ∨ j₂ = 1) := by omega
        (rcases hcases with ⟨rfl | rfl, rfl | rfl⟩ <;> simp at hstg); trivial
      rcases this with ⟨rfl, rfl⟩
      rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h rfl
    · intro j₁ j₂ _ hj₁ hj₂ hstg hbc
      exact tilelangComputeBufferVersions_sufficient writeReadSV_footprint () 2 [1, 0] [0, 1]
        [0] [1] 0
        (fun j _ hj => by dsimp [writeReadSV_footprint] at hj; subst hj; exact ⟨List.mem_cons_self, rfl⟩)
        (fun j hjk hj => by
          dsimp [writeReadSV_footprint] at hj
          have : j = 1 := by omega
          subst this; exact ⟨List.mem_cons_self, by decide⟩)
        j₁ j₂ hj₁ hj₂ hstg hbc
  have hob := multiVersionObligation_of_scheduleValid hvalid n
  have hsv := mvPipeline_ext_eq_svSerial _ writeReadSV n 2 [1, 0] [0, 1]
    writeReadSV_iterBufferIndependent hob s sv hext
  exact ⟨rfl, hob, hsv.trans (congrArg Prod.snd (runSteps_writeReadSV_eq_erase (serialSteps n 2) sv))⟩

/-! ### Axiom and trust-assumption audits -/

#axiomsClean versionSlot_le_one
#axiomsClean versionSlot_eq_mod
#axiomsClean versionSlot_lt
#axiomsClean versionSlot_ne_of_sub_lt
#axiomsClean mvPipeline_eq_mvSerial
#axiomsClean runSteps_mv_sameIter
#axiomsClean runSteps_mv_serial_ext_eq_sv
#axiomsClean mvPipeline_ext_eq_svSerial
#axiomsClean mem_serialSteps
#axiomsClean serialSteps_nodup
#axiomsClean pipelineSteps_nodup
#axiomsClean serialSteps_sublist_lt
#axiomsClean pipelineSteps_reversed_key_lt
#axiomsClean pipelineSteps_reversed_cases
#axiomsClean mvStep_commutes_of_footprint
#axiomsClean multiVersionObligation_of_scheduleValid
#axiomsClean mvPipeline_ext_eq_svSerial_of_scheduleValid
#axiomsClean defStage_le_of_mem
#axiomsClean le_useStage_of_mem
#axiomsClean pairRequiredVersions_le_tilelangComputeBufferVersions
#axiomsClean tilelangComputeBufferVersions_sufficient
#axiomsClean writeReadSV_eq_erase_writeRead
#axiomsClean runSteps_writeReadSV_eq_erase
#axiomsClean writeReadSV_iterBufferIndependent
#axiomsClean writeRead_stage01_multiversion_eq_serial
#axiomsClean writeRead_stage10_fails_all_versions
#axiomsClean pos_stage01_writeRead_general
#axiomsClean pos_stage01_concrete_n2
#axiomsClean pos_stage01_concrete_n4
#axiomsClean pos_gemm_twoBuf_stage001
#axiomsClean pos_gemm_twoBuf_concrete_n4
#axiomsClean neg_stage10_fails_all_versions
#axiomsClean neg_stage01_v1_fails
#axiomsClean pos_arbitrary_stage_gap
#axiomsClean pos_kStage_chain
#axiomsClean pos_4Stage_chain_concrete
#axiomsClean pos_3stage_v3
#axiomsClean neg_3stage_v2_insufficient
#axiomsClean pos_3stage_revOrder_v2
#axiomsClean neg_3stage_revOrder_v1_insufficient
#axiomsClean neg_sameStage_revOrder_fails_all_versions
#axiomsClean neg_antiDep_v1_fails_obligation
#axiomsClean neg_antiDep_not_iterBufferIndependent
#axiomsClean pos_order10_stage01_v1

#print_trust_assumptions mvPipeline_eq_mvSerial
#print_trust_assumptions mvPipeline_ext_eq_svSerial
#print_trust_assumptions pipelineSteps_reversed_key_lt
#print_trust_assumptions pipelineSteps_reversed_cases
#print_trust_assumptions multiVersionObligation_of_scheduleValid
#print_trust_assumptions mvPipeline_ext_eq_svSerial_of_scheduleValid
#print_trust_assumptions pairRequiredVersions_le_tilelangComputeBufferVersions
#print_trust_assumptions tilelangComputeBufferVersions_sufficient
#print_trust_assumptions writeRead_stage01_multiversion_eq_serial
#print_trust_assumptions writeRead_stage10_fails_all_versions
#print_trust_assumptions pos_stage01_writeRead_general
#print_trust_assumptions pos_gemm_twoBuf_stage001
#print_trust_assumptions neg_stage10_fails_all_versions
#print_trust_assumptions neg_stage01_v1_fails
#print_trust_assumptions pos_arbitrary_stage_gap
#print_trust_assumptions pos_kStage_chain
#print_trust_assumptions pos_3stage_v3
#print_trust_assumptions neg_3stage_v2_insufficient
#print_trust_assumptions pos_3stage_revOrder_v2
#print_trust_assumptions neg_3stage_revOrder_v1_insufficient
#print_trust_assumptions neg_sameStage_revOrder_fails_all_versions
#print_trust_assumptions neg_antiDep_v1_fails_obligation
#print_trust_assumptions neg_antiDep_not_iterBufferIndependent
#print_trust_assumptions pos_order10_stage01_v1

end TileLangMultiVersionPipelineTests
