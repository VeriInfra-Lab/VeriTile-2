import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomBase
import VeriTile.Dist.Assumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Parametric Ring Launch & Run Invariant

Defines the parametric D4 ring `Dist.Launch` (`ringLaunch`) over arbitrary `G : D4Geom`
(`numRanks ≥ 2`, `tokensPerRank ≥ 1`, `topk ≥ 1`, `nChunks ≥ 1`, `nPerChunk ≥ 1`,
`numProdPerChunk ≥ 1`, `numRingCtas ≥ 1` including the host's 6 ring CTAs/rank at
`moe_reduce_rs_fixed.py:768`), proves unconditional `SoundLaunch` (`ringGeom_sound`),
and establishes the full all-interleavings inductive invariant `RingInv` (`ringInv_run`).

DRF, fault freedom, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, and
multi-chunk non-interference are proved in `OtherGeomRingProofs.lean`.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRing

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-! ## Actors, Program Counter, and Address Decoders -/

/-- Producer CTA `(r, ch, p)` for rank `r`, N-chunk `ch`, producer index `p`. -/
def prodCta (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Cta :=
  ⟨r.val, [0, ch.val, p.val]⟩

/-- Ring consumer CTA `(r, pid)` for rank `r`, CTA index `pid` (`0 .. numRingCtas - 1`). -/
def ringCta (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) : Cta :=
  ⟨r.val, [1, pid.val, 0]⟩

def prodAgent (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Agent :=
  .cta (prodCta G r ch p)

def ringAgent (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) : Agent :=
  .cta (ringCta G r pid)

theorem prodAgent_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks} {ch₁ ch₂ : Fin G.nChunks}
    {p₁ p₂ : Fin G.numProdPerChunk}
    (h : prodAgent G r₁ ch₁ p₁ = prodAgent G r₂ ch₂ p₂) : r₁ = r₂ ∧ ch₁ = ch₂ ∧ p₁ = p₂ := by
  simp only [prodAgent, prodCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.1, Fin.ext h.2.2⟩

theorem ringAgent_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks} {pid₁ pid₂ : Fin G.numRingCtas}
    (h : ringAgent G r₁ pid₁ = ringAgent G r₂ pid₂) : r₁ = r₂ ∧ pid₁ = pid₂ := by
  simp only [ringAgent, ringCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem prodAgent_ne_ringAgent {G : D4Geom} (r₁ : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (r₂ : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    prodAgent G r₁ ch p ≠ ringAgent G r₂ pid := by
  intro h; simp [prodAgent, ringAgent, prodCta, ringCta] at h

/-- Launched actor identifier. -/
inductive RingWho (G : D4Geom) where
  | prod (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk)
  | ring (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
  deriving DecidableEq

def RingWho.agent {G : D4Geom} : RingWho G → Agent
  | .prod r ch p => prodAgent G r ch p
  | .ring r pid => ringAgent G r pid

def ringWho? (G : D4Geom) : Agent → Option (RingWho G)
  | .cta ⟨r, [0, ch, p]⟩ =>
      if h : r < G.numRanks ∧ ch < G.nChunks ∧ p < G.numProdPerChunk then
        some (.prod ⟨r, h.1⟩ ⟨ch, h.2.1⟩ ⟨p, h.2.2⟩)
      else none
  | .cta ⟨r, [1, pid, 0]⟩ =>
      if h : r < G.numRanks ∧ pid < G.numRingCtas then
        some (.ring ⟨r, h.1⟩ ⟨pid, h.2⟩)
      else none
  | _ => none

theorem ringWho?_agent {G : D4Geom} (w : RingWho G) : ringWho? G w.agent = some w := by
  rcases w with ⟨⟨r, hr⟩, ⟨ch, hch⟩, ⟨p, hp⟩⟩ | ⟨⟨r, hr⟩, ⟨pid, hpid⟩⟩
  · simp [ringWho?, RingWho.agent, prodAgent, prodCta, hr, hch, hp]
  · simp [ringWho?, RingWho.agent, ringAgent, ringCta, hr, hpid]

theorem eq_of_ringWho? {G : D4Geom} {a : Agent} {w : RingWho G} (h : ringWho? G a = some w) :
    a = w.agent := by
  unfold ringWho? at h
  split at h <;> (try split at h) <;> cases h <;> rfl

/-- Program counter for both producer CTAs and ring consumer CTAs. -/
inductive RingPC (G : D4Geom) where
  | prodStore
  | prodSetFlag
  | prodResetCnt
  | prodDone
  | ringWaitFlag (ch : Fin G.nChunks)
  | ringWaitSig (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | ringCompute (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | ringFence (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | ringSignal (ch : Fin G.nChunks) (rid : Fin G.numRanks)
  | ringDone
  deriving DecidableEq

/-- Next ring consumer PC after completing `(ch, rid)`'s counter / signal step. -/
def ringNextPC (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : RingPC G :=
  if h : rid.val + 1 < G.numRanks then
    .ringWaitSig ch ⟨rid.val + 1, h⟩
  else if hch : ch.val + 1 < G.nChunks then
    .ringWaitFlag ⟨ch.val + 1, hch⟩
  else
    .ringDone

/-! ## Decidable Address Decoders for `mkGlobalSeg` -/

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

/-- Decode a `gemm_out` cell on `(r, ch)` owned by producer `p`. -/
def decodeGemm (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (a : Addr) :
    Option (Fin G.numRanks × Fin G.tokensPerRank × Fin G.topk × Fin G.nPerChunk) :=
  if a.space == .global r.val && a.region == "gemm_out" then
    let row := a.offset / G.totalN
    let col := a.offset % G.totalN
    let ch' := col / G.nPerChunk
    let cl' := col % G.nPerChunk
    let tok := row / G.topk
    let slot' := row % G.topk
    let seg' := tok / G.tokensPerRank
    let t' := tok % G.tokensPerRank
    if h : ch' = ch.val ∧ seg' < G.numRanks ∧ t' < G.tokensPerRank ∧
        slot' < G.topk ∧ cl' < G.nPerChunk then
      let segF : Fin G.numRanks := ⟨seg', h.2.1⟩
      let tF : Fin G.tokensPerRank := ⟨t', h.2.2.1⟩
      let sF : Fin G.topk := ⟨slot', h.2.2.2.1⟩
      let clF : Fin G.nPerChunk := ⟨cl', h.2.2.2.2⟩
      if G.prodOwnerCta segF tF sF clF == p then
        some (segF, tF, sF, clF)
      else none
    else none
  else none

theorem decodeGemm_eq_some_iff {G : D4Geom} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {p : Fin G.numProdPerChunk} {a : Addr} {seg : Fin G.numRanks} {t : Fin G.tokensPerRank}
    {slot : Fin G.topk} {cl : Fin G.nPerChunk} :
    decodeGemm G r ch p a = some (seg, t, slot, cl) ↔
      a = G.gemmAddr r seg t slot ch cl ∧ G.prodOwnerCta seg t slot cl = p := by
  constructor
  · intro h
    simp only [decodeGemm] at h
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨hsp, hreg⟩ := hcond
      split at h
      · rename_i hlt
        split at h
        · rename_i hown
          simp only [beq_iff_eq] at hown
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl, rfl, rfl⟩ := h
          refine ⟨?_, hown⟩
          cases a with
          | mk sp reg idx =>
            simp only at hsp hreg
            subst hsp; subst hreg
            simp only [gemmAddr, flatCol, Addr.mk.injEq, true_and]
            have h1 : (idx / G.totalN / G.topk / G.tokensPerRank * G.tokensPerRank +
                idx / G.totalN / G.topk % G.tokensPerRank) = idx / G.totalN / G.topk := by
              rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
            have h2 : (idx / G.totalN / G.topk * G.topk + idx / G.totalN % G.topk) = idx / G.totalN := by
              rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
            have h3 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
              rw [← hlt.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            rw [h1, h2, h3, Nat.mul_comm]
            exact (Nat.div_add_mod idx G.totalN).symm
        · simp at h
      · simp at h
    · simp at h
  · rintro ⟨rfl, hown⟩
    have hrow : (G.gemmAddr r seg t slot ch cl).offset / G.totalN =
        (seg.val * G.tokensPerRank + t.val) * G.topk + slot.val :=
      mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.gemmAddr r seg t slot ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have htok : ((seg.val * G.tokensPerRank + t.val) * G.topk + slot.val) / G.topk =
        seg.val * G.tokensPerRank + t.val := mul_add_div_eq slot.isLt
    have hslot : ((seg.val * G.tokensPerRank + t.val) * G.topk + slot.val) % G.topk =
        slot.val := mul_add_mod_eq slot.isLt
    have hseg : (seg.val * G.tokensPerRank + t.val) / G.tokensPerRank = seg.val :=
      mul_add_div_eq t.isLt
    have ht : (seg.val * G.tokensPerRank + t.val) % G.tokensPerRank = t.val :=
      mul_add_mod_eq t.isLt
    have hcond : ch.val = ch.val ∧ seg.val < G.numRanks ∧ t.val < G.tokensPerRank ∧
        slot.val < G.topk ∧ cl.val < G.nPerChunk :=
      ⟨rfl, seg.isLt, t.isLt, slot.isLt, cl.isLt⟩
    simp only [decodeGemm, hrow, hcol, hch, hcl, htok, hslot, hseg, ht]
    simp [gemmAddr, hcond, hown]

/-- Decode a `symm_reduced_topk` write target on `(dst, seg, ch)` owned by ring CTA `pid`. -/
def decodeSymmBuf (G : D4Geom) (dst seg : Fin G.numRanks) (ch : Fin G.nChunks)
    (pid : Fin G.numRingCtas) (a : Addr) : Option (Fin G.tokensPerRank × Fin G.nPerChunk) :=
  if a.space == .global dst.val && a.region == "symm_reduced_topk" then
    let tok := a.offset / G.totalN
    let col := a.offset % G.totalN
    let ch' := col / G.nPerChunk
    let cl' := col % G.nPerChunk
    let seg' := tok / G.tokensPerRank
    let t' := tok % G.tokensPerRank
    if h : seg' = seg.val ∧ ch' = ch.val ∧ t' < G.tokensPerRank ∧ cl' < G.nPerChunk then
      let tF : Fin G.tokensPerRank := ⟨t', h.2.2.1⟩
      let clF : Fin G.nPerChunk := ⟨cl', h.2.2.2⟩
      if G.ringOwnerCta tF clF == pid then some (tF, clF) else none
    else none
  else none

theorem decodeSymmBuf_eq_some_iff {G : D4Geom} {dst seg : Fin G.numRanks} {ch : Fin G.nChunks}
    {pid : Fin G.numRingCtas} {a : Addr} {t : Fin G.tokensPerRank} {cl : Fin G.nPerChunk} :
    decodeSymmBuf G dst seg ch pid a = some (t, cl) ↔
      a = G.symmBufAddr dst seg t ch cl ∧ G.ringOwnerCta t cl = pid := by
  constructor
  · intro h
    simp only [decodeSymmBuf] at h
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨hsp, hreg⟩ := hcond
      split at h
      · rename_i hlt
        split at h
        · rename_i hown
          simp only [beq_iff_eq] at hown
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          refine ⟨?_, hown⟩
          cases a with
          | mk sp reg idx =>
            simp only at hsp hreg
            subst hsp; subst hreg
            simp only [symmBufAddr, flatCol, Addr.mk.injEq, true_and]
            have h1 : seg.val * G.tokensPerRank + idx / G.totalN % G.tokensPerRank = idx / G.totalN := by
              rw [← hlt.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            have h2 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
              rw [← hlt.2.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            rw [h1, h2, Nat.mul_comm]
            exact (Nat.div_add_mod idx G.totalN).symm
        · simp at h
      · simp at h
    · simp at h
  · rintro ⟨rfl, hown⟩
    have htok : (G.symmBufAddr dst seg t ch cl).offset / G.totalN =
        seg.val * G.tokensPerRank + t.val := mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.symmBufAddr dst seg t ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have hseg : (seg.val * G.tokensPerRank + t.val) / G.tokensPerRank = seg.val :=
      mul_add_div_eq t.isLt
    have ht : (seg.val * G.tokensPerRank + t.val) % G.tokensPerRank = t.val :=
      mul_add_mod_eq t.isLt
    have hcond : seg.val = seg.val ∧ ch.val = ch.val ∧ t.val < G.tokensPerRank ∧
        cl.val < G.nPerChunk := ⟨rfl, rfl, t.isLt, cl.isLt⟩
    simp only [decodeSymmBuf, htok, hcol, hch, hcl, hseg, ht]
    simp [symmBufAddr, hcond, hown]

/-- Decode a `moe_out` write target on `(r, ch)` owned by ring CTA `pid`. -/
def decodeOut (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (pid : Fin G.numRingCtas) (a : Addr) : Option (Fin G.tokensPerRank × Fin G.nPerChunk) :=
  if a.space == .global r.val && a.region == "moe_out" then
    let t' := a.offset / G.totalN
    let col := a.offset % G.totalN
    let ch' := col / G.nPerChunk
    let cl' := col % G.nPerChunk
    if h : ch' = ch.val ∧ t' < G.tokensPerRank ∧ cl' < G.nPerChunk then
      let tF : Fin G.tokensPerRank := ⟨t', h.2.1⟩
      let clF : Fin G.nPerChunk := ⟨cl', h.2.2⟩
      if G.ringOwnerCta tF clF == pid then some (tF, clF) else none
    else none
  else none

theorem decodeOut_eq_some_iff {G : D4Geom} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {pid : Fin G.numRingCtas} {a : Addr} {t : Fin G.tokensPerRank} {cl : Fin G.nPerChunk} :
    decodeOut G r ch pid a = some (t, cl) ↔
      a = G.outAddr r t ch cl ∧ G.ringOwnerCta t cl = pid := by
  constructor
  · intro h
    simp only [decodeOut] at h
    split at h
    · rename_i hcond
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨hsp, hreg⟩ := hcond
      split at h
      · rename_i hlt
        split at h
        · rename_i hown
          simp only [beq_iff_eq] at hown
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          refine ⟨?_, hown⟩
          cases a with
          | mk sp reg idx =>
            simp only at hsp hreg
            subst hsp; subst hreg
            simp only [outAddr, flatCol, Addr.mk.injEq, true_and]
            have h2 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
              rw [← hlt.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
            rw [h2, Nat.mul_comm]
            exact (Nat.div_add_mod idx G.totalN).symm
        · simp at h
      · simp at h
    · simp at h
  · rintro ⟨rfl, hown⟩
    have ht : (G.outAddr r t ch cl).offset / G.totalN = t.val := mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.outAddr r t ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have hcond : ch.val = ch.val ∧ t.val < G.tokensPerRank ∧ cl.val < G.nPerChunk :=
      ⟨rfl, t.isLt, cl.isLt⟩
    simp only [decodeOut, ht, hcol, hch, hcl]
    simp [outAddr, hcond, hown]

/-! ## Segments with Machine-Checked `FootprintSound` -/

/-- Producer post-GEMM store segment: writes all `gemmAddr r seg t slot ch cl` owned by `p`. -/
def prodStoreSeg (G : D4Geom)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Segment :=
  mkGlobalSeg (prodCta G r ch p) ∅
    (fun a => (decodeGemm G r ch p a).isSome)
    (fun σ a => match decodeGemm G r ch p a with
      | some (seg, t, slot, cl) => .of .fp16 (some (vals r seg t slot ch cl))
      | none => σ.cell a)

theorem prodStoreSeg_footprintSound (G : D4Geom) (vals r ch p) :
    (prodStoreSeg G vals r ch p).FootprintSound := by
  apply mkGlobalSeg_footprintSound
  · intro a ha
    cases hd : decodeGemm G r ch p a with
    | none => simp [hd] at ha
    | some u =>
      rcases u with ⟨seg, t, slot, cl⟩
      rw [(decodeGemm_eq_some_iff.mp hd).1]; exact ⟨r.val, rfl⟩
  · intro σ₁ σ₂ _ a ha
    cases hd : decodeGemm G r ch p a with
    | none => simp [hd] at ha
    | some _ => simp

/-- Producer plain counter reset segment (`tl.store(counter_ptr + group_id, 0)` at `:249`/`:330`). -/
def prodResetSeg (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Segment :=
  mkGlobalSeg (prodCta G r ch p) ∅
    (fun a => a == G.cntAddr r ch)
    (fun _ _ => .of .nat 0)

theorem prodResetSeg_footprintSound (G : D4Geom) (r ch p) :
    (prodResetSeg G r ch p).FootprintSound := by
  apply mkGlobalSeg_footprintSound
  · intro a ha; simp only [beq_iff_eq] at ha; rw [ha]; exact ⟨r.val, rfl⟩
  · intro _ _ _ _ _; rfl

/-- Read set of ring consumer CTA `(r, pid)` in chunk `ch`, round `rid`. -/
def ringReadSet (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Set Addr :=
  let seg := G.ringSegment r rid
  { a | (∃ t cl slot, G.ringOwnerCta t cl = pid ∧ a = G.gemmAddr r seg t slot ch cl) ∨
        (rid.val ≠ 0 ∧ ∃ t cl, G.ringOwnerCta t cl = pid ∧ a = G.symmBufAddr r seg t ch cl) }

/-- Ring consumer CTA `(r, pid)` compute-and-store segment for chunk `ch`, round `rid`. -/
def ringComputeSeg (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Segment :=
  let seg := G.ringSegment r rid
  let isLast := rid.val + 1 == G.numRanks
  let memW : Addr → Bool := fun a =>
    if isLast then (decodeOut G r ch pid a).isSome
    else (decodeSymmBuf G (G.ringPeer r) seg ch pid a).isSome
  let upd : DistState → Addr → MemCell := fun σ a =>
    let decoded := if isLast then decodeOut G r ch pid a
                   else decodeSymmBuf G (G.ringPeer r) seg ch pid a
    match decoded with
    | some (t, cl) =>
      let localSum : ℝ := ∑ slot : Fin G.topk, fp16Real (σ.cell (G.gemmAddr r seg t slot ch cl))
      let total : ℝ := if rid.val = 0 then localSum
                       else fp16Real (σ.cell (G.symmBufAddr r seg t ch cl)) + localSum
      .of .fp16 (some total)
    | none => σ.cell a
  mkGlobalSeg (ringCta G r pid) (ringReadSet G r pid ch rid) memW upd

theorem ringComputeSeg_footprintSound (G : D4Geom) (r pid ch rid) :
    (ringComputeSeg G r pid ch rid).FootprintSound := by
  unfold ringComputeSeg
  dsimp only
  apply mkGlobalSeg_footprintSound
  · intro a ha
    by_cases hlast : (rid.val + 1 == G.numRanks) = true
    · simp only [hlast, ↓reduceIte] at ha
      cases hd : decodeOut G r ch pid a with
      | none => simp [hd] at ha
      | some u => rw [(decodeOut_eq_some_iff.mp hd).1]; exact ⟨r.val, rfl⟩
    · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at ha
      cases hd : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid a with
      | none => simp [hd] at ha
      | some u => rw [(decodeSymmBuf_eq_some_iff.mp hd).1]; exact ⟨(G.ringPeer r).val, rfl⟩
  · intro σ₁ σ₂ hag a ha
    have hdec : ∀ (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk), G.ringOwnerCta t cl = pid →
        (let localSum₁ : ℝ := ∑ slot : Fin G.topk, fp16Real (σ₁.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl))
         let localSum₂ : ℝ := ∑ slot : Fin G.topk, fp16Real (σ₂.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl))
         (if rid.val = 0 then localSum₁ else fp16Real (σ₁.cell (G.symmBufAddr r (G.ringSegment r rid) t ch cl)) + localSum₁) =
         (if rid.val = 0 then localSum₂ else fp16Real (σ₂.cell (G.symmBufAddr r (G.ringSegment r rid) t ch cl)) + localSum₂)) := by
      intro t cl hown
      have hsum : (∑ slot : Fin G.topk, fp16Real (σ₁.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl))) =
          ∑ slot : Fin G.topk, fp16Real (σ₂.cell (G.gemmAddr r (G.ringSegment r rid) t slot ch cl)) := by
        refine Finset.sum_congr rfl fun slot _ => ?_
        rw [hag _ (Or.inl ⟨t, cl, slot, hown, rfl⟩)]
      by_cases hz : rid.val = 0
      · simp [hz, hsum]
      · simp [hz, hsum, hag _ (Or.inr ⟨hz, t, cl, hown, rfl⟩)]
    by_cases hlast : (rid.val + 1 == G.numRanks) = true
    · simp only [hlast, ↓reduceIte] at ha ⊢
      cases hd : decodeOut G r ch pid a with
      | none => simp [hd] at ha
      | some u =>
        rcases u with ⟨t, cl⟩
        exact congrArg (fun x => MemCell.of .fp16 (some x)) (hdec t cl (decodeOut_eq_some_iff.mp hd).2)
    · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at ha ⊢
      cases hd : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid a with
      | none => simp [hd] at ha
      | some u =>
        rcases u with ⟨t, cl⟩
        exact congrArg (fun x => MemCell.of .fp16 (some x)) (hdec t cl (decodeSymmBuf_eq_some_iff.mp hd).2)

/-! ## Canonical Emissions, Continuations, Programs, and `ringLaunch` -/

def cntRmwEm (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Emission :=
  ⟨prodAgent G r ch p, .bump ⟨.word (G.cntAddr r ch), .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

def prodCntCont (G : D4Geom) : List (Option MemCell) → RingPC G
  | [some (.of .nat old)] => if old + 1 == G.numProdPerChunk then .prodSetFlag else .prodDone
  | _ => .prodDone

def flagSetEm (G : D4Geom) (persist : Bool) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Emission :=
  ⟨prodAgent G r ch p,
    .bump ⟨.word (G.flagAddr r ch), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩, .noValue⟩

def waitFlagEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (ch : Fin G.nChunks) : Emission :=
  ⟨ringAgent G r pid, .wait (.word (G.flagAddr r ch)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def waitSigEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Emission :=
  ⟨ringAgent G r pid, .wait (.word (G.symmSigAddr r ch (G.ringSegment r rid))) .eq 1 (.shmem .acquire), .noValue⟩

def rsCntRmwEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Emission :=
  ⟨ringAgent G r pid, .bump ⟨.word (G.rsCntAddr r ch (G.ringSegment r rid)), .add, 1, .atomic .sys .acqRel⟩, .noValue⟩

def rsCntCont (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : List (Option MemCell) → RingPC G
  | [some (.of .nat old)] => if old + 1 == G.numRingCtas then .ringFence ch rid else ringNextPC G ch rid
  | _ => ringNextPC G ch rid

def fenceEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) : Emission :=
  ⟨ringAgent G r pid, .fence (.shmem .release), .noValue⟩

def sigSetEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Emission :=
  ⟨ringAgent G r pid,
    .bump ⟨.word (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)), .set, 1, .shmem .release⟩, .noValue⟩

/-- Producer CTA program (`persist = false` uses GPU-release `:248`, `true` uses sys-release `:329`). -/
def prodProg (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    AgentProgram (RingPC G) where
  segment
    | .prodStore => prodStoreSeg G vals r ch p
    | .prodResetCnt => prodResetSeg G r ch p
    | _ => idleSeg (prodCta G r ch p)
  next pc _ :=
    match pc with
    | .prodStore => .emitGroup (cntRmwEm G r ch p) [] (prodCntCont G)
    | .prodSetFlag => .emitGroup (flagSetEm G persist r ch p) [] (fun _ => .prodResetCnt)
    | _ => .finish

/-- Ring consumer CTA program (`moe_reduce_rs_fixed.py:666-731`). -/
def ringProg (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    AgentProgram (RingPC G) where
  segment
    | .ringCompute ch rid => ringComputeSeg G r pid ch rid
    | _ => idleSeg (ringCta G r pid)
  next pc _ :=
    match pc with
    | .ringWaitFlag ch =>
      .emitGroup (waitFlagEm G r pid ch) [] (fun _ => .ringCompute ch ⟨0, G.numRanks_pos⟩)
    | .ringWaitSig ch rid =>
      .emitGroup (waitSigEm G r pid ch rid) [] (fun _ => .ringCompute ch rid)
    | .ringCompute ch rid =>
      .emitGroup (rsCntRmwEm G r pid ch rid) [] (rsCntCont G ch rid)
    | .ringFence ch rid =>
      .emitGroup (fenceEm G r pid) [] (fun _ => .ringSignal ch rid)
    | .ringSignal ch rid =>
      .emitGroup (sigSetEm G r pid ch rid) [] (fun _ => ringNextPC G ch rid)
    | _ => .finish

/-- Idle program for non-launched agents. -/
def idleProg (G : D4Geom) (a : Agent) : AgentProgram (RingPC G) where
  segment _ := { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Complete parametric D4 ring `Dist.Launch` over arbitrary `G : D4Geom`, `persist : Bool`,
`reach : ShmemReach` (e.g. `.ownRank`), `w : CellWrites`, and real post-GEMM inputs `vals`. -/
def ringLaunch (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) : Launch (RingPC G) where
  program a :=
    match ringWho? G a with
    | some (.prod r ch p) => prodProg G persist vals r ch p
    | some (.ring r pid) => ringProg G r pid
    | none => idleProg G a
  start a :=
    match ringWho? G a with
    | some (.prod _ _ _) => some .prodStore
    | some (.ring _ _) => some (.ringWaitFlag ⟨0, G.nChunks_pos⟩)
    | none => none
  symm := isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem ringLaunch_prog_prod (G persist reach w vals r ch p) :
    (ringLaunch G persist reach w vals).program (prodAgent G r ch p) =
      prodProg G persist vals r ch p := by
  unfold ringLaunch
  dsimp only
  change (match ringWho? G (RingWho.prod r ch p).agent with
    | some (.prod r ch p) => prodProg G persist vals r ch p
    | some (.ring r pid) => ringProg G r pid
    | none => idleProg G (RingWho.prod r ch p).agent) = _
  rw [ringWho?_agent]

theorem ringLaunch_prog_ring (G persist reach w vals r pid) :
    (ringLaunch G persist reach w vals).program (ringAgent G r pid) =
      ringProg G r pid := by
  unfold ringLaunch
  dsimp only
  change (match ringWho? G (RingWho.ring r pid).agent with
    | some (.prod r ch p) => prodProg G persist vals r ch p
    | some (.ring r pid) => ringProg G r pid
    | none => idleProg G (RingWho.ring r pid).agent) = _
  rw [ringWho?_agent]

/-- Initial cleared-flag precondition matching `run_moe_reduce_rs` (`:924-929`). -/
structure ClearedRingFlags (G : D4Geom) (s : DistState) : Prop where
  cntZero : ∀ r ch, s.cell (G.cntAddr r ch) = .of .nat 0
  flagZero : ∀ r ch, s.cell (G.flagAddr r ch) = .of .nat 0
  rsCntZero : ∀ r ch seg, s.cell (G.rsCntAddr r ch seg) = .of .nat 0
  symmSigZero : ∀ dst ch seg, s.cell (G.symmSigAddr dst ch seg) = .of .nat 0

/-! ## `SoundLaunch` (Unconditional for Every `G : D4Geom`) -/

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem ringLaunch_sound_inv {G persist reach w vals s sched f}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es,
      x.actor = a ∧
      (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, x.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
      (∀ tr, x.event ≠ .initiate tr)) ∧
    (∀ occ ∈ f.history, ∀ a ev, occ.event? = some (a, ev) →
      (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, ev = .wait c cmp n m → ¬ c.IsBarrier)) ∧
    f.pending = [] := by
  let L := ringLaunch G persist reach w vals
  let P := fun (c : Config (RingPC G)) =>
    (∀ occ ∈ c.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, c.pc a = some (.waiting e es k) → ∀ x ∈ e :: es,
      x.actor = a ∧
      (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ cc cmp n m, x.event = .wait cc cmp n m → ¬ cc.IsBarrier) ∧
      (∀ tr, x.event ≠ .initiate tr)) ∧
    (∀ occ ∈ c.history, ∀ a ev, occ.event? = some (a, ev) →
      (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) ∧
    c.pending = []
  have go : ∀ {c₁ c₂ cs}, P c₁ → Run L c₁ cs c₂ → P c₂ := by
    intro c₁ c₂ cs h r
    induction r with
    | nil => exact h
    | cons stp _ ih =>
      apply ih
      cases stp with
      | @segment a pc seg mem atPC code owner _ _ =>
        refine ⟨?_, ?_, ?_, h.2.2.2⟩
        · intro occ hocc a' ha'
          simp only [List.mem_append, List.mem_singleton] at hocc
          rcases hocc with h1 | rfl
          · exact h.1 occ h1 a' ha'
          · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; exact ha'
        · intro a' e es k hpc x hx
          by_cases heq : a' = a
          · subst heq; simp only [Function.update_self] at hpc
            simp only [L, ringLaunch] at hpc
            cases hw : ringWho? G a' with
            | none => rw [hw] at hpc; simp [idleProg, Next.cursor] at hpc
            | some who =>
              rw [hw] at hpc
              have ha' := eq_of_ringWho? hw
              cases who with
              | prod r ch p =>
                cases pc <;> simp [prodProg, Next.cursor] at hpc <;>
                  (obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx;
                   refine ⟨by simp [cntRmwEm, flagSetEm]; exact ha'.symm,
                           fun b hb => by simp [cntRmwEm, flagSetEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                           fun cc cmp n m he => by simp [cntRmwEm, flagSetEm] at he,
                           fun tr he => by simp [cntRmwEm, flagSetEm] at he⟩)
              | ring r pid =>
                cases pc <;> simp [ringProg, Next.cursor] at hpc <;>
                  (obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx;
                   refine ⟨by simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm]; exact ha'.symm,
                           fun b hb => by simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm, Event.bump?] at hb;
                                          try (subst hb; simp [Counter.IsBarrier]),
                           fun cc cmp n m he => by simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm] at he;
                                                   try (obtain ⟨rfl, _⟩ := he; simp [Counter.IsBarrier]),
                           fun tr he => by simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm] at he⟩)
          · simp only [Function.update_of_ne heq] at hpc
            exact h.2.1 a' e es k hpc x hx
        · intro occ hocc a' ev hev
          simp only [List.mem_append, List.mem_singleton] at hocc
          rcases hocc with h1 | rfl
          · exact h.2.2.1 occ h1 a' ev hev
          · simp [Occurrence.event?] at hev
      | @fire a e es k final vals' atPC _ events =>
        have hwait := h.2.1 a e es k atPC
        have hg : ∀ {m₁ m₂ xs vs}, FireGroup L a m₁ xs m₂ vs →
            (∀ occ ∈ m₁.history, ∀ a', occ.program? = some a' → occ.owner = a') →
            (∀ occ ∈ m₁.history, ∀ a' ev, occ.event? = some (a', ev) →
              (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
              (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) →
            m₁.pending = [] →
            (∀ x ∈ xs, x.actor = a ∧
              (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
              (∀ cc cmp n m, x.event = .wait cc cmp n m → ¬ cc.IsBarrier) ∧
              (∀ tr, x.event ≠ .initiate tr)) →
            (∀ occ ∈ m₂.history, ∀ a', occ.program? = some a' → occ.owner = a') ∧
            (∀ occ ∈ m₂.history, ∀ a' ev, occ.event? = some (a', ev) →
              (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
              (∀ cc cmp n m, ev = .wait cc cmp n m → ¬ cc.IsBarrier)) ∧
            m₂.pending = [] := by
          intro m₁ m₂ xs vs fg
          induction fg with
          | nil _ => intro h1 h2 hp _; exact ⟨h1, h2, hp⟩
          | cons _ _ _ fstep _ ihr =>
            intro h1 h2 hp hxs
            have hhead := hxs _ List.mem_cons_self
            apply ihr _ _ (by cases fstep with | initiate _ tr _ => exact (hhead.2.2.2 tr rfl).elim | _ => exact hp)
              (fun y hy => hxs y (List.mem_cons_of_mem _ hy))
            · intro occ hocc a' ha'
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with ho | rfl
              · exact h1 occ ho a' ha'
              · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢
                rw [← ha']; exact hhead.1
            · intro occ hocc a' ev hev
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with ho | rfl
              · exact h2 occ ho a' ev hev
              · simp [Occurrence.event?] at hev
                obtain ⟨rfl, rfl⟩ := hev
                exact ⟨hhead.2.1, hhead.2.2.1⟩
        have hfg := hg events h.1 h.2.2.1 h.2.2.2 hwait
        refine ⟨hfg.1, ?_, hfg.2.1, hfg.2.2⟩
        intro a' e' es' k' hpc x hx
        by_cases heq : a' = a
        · subst heq; simp [Function.update_self] at hpc
        · simp only [Function.update_of_ne heq] at hpc; exact h.2.1 a' e' es' k' hpc x hx
      | @deliver pre post o b old hout _ _ _ _ _ _ =>
        have : o ∈ pre ++ o :: post := by simp
        rw [← hout, h.2.2.2] at this; cases this
  refine go ⟨(fun _ hc => by cases hc), ?_, (fun _ hc => by cases hc), rfl⟩ run
  intro a e es k hpc
  simp only [Launch.initial, ringLaunch] at hpc
  cases ringWho? G a with
  | none => simp at hpc
  | some who => cases who <;> simp at hpc

/-- Unconditional `SoundLaunch` for `ringLaunch` over every `G : D4Geom`, both `persist`
variants, every `reach : ShmemReach`, every `w : CellWrites`, and arbitrary `vals`. -/
theorem ringGeom_sound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) :
    SoundLaunch (ringLaunch G persist reach w vals) where
  localNext a pc σ τ _ _ := by
    simp only [ringLaunch]
    cases ringWho? G a with
    | none => rfl
    | some who => cases who <;> rfl
  footprints a pc := by
    simp only [ringLaunch]
    cases ringWho? G a with
    | none =>
      refine ⟨fun σ σ' h p _ => by cases h; rfl,
              fun σ σ' h => by
                cases h
                refine ⟨⟨σ.view a, ?_⟩, fun _ _ _ => rfl⟩
                rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
                exact (σ.setSubView_subView a).symm,
              fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' hrun => by
                cases hrun; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩
    | some who =>
      cases who with
      | prod r ch p =>
        cases pc
        · exact prodStoreSeg_footprintSound G vals r ch p
        · exact idleSeg_footprintSound _
        · exact prodResetSeg_footprintSound G r ch p
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
      | ring r pid =>
        cases pc
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact ringComputeSeg_footprintSound G r pid _ _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
  pidLength a c hs hcta := by
    simp only [ringLaunch] at hs ⊢
    cases hw : ringWho? G a with
    | none => rw [hw] at hs; simp at hs
    | some who =>
      have ha := eq_of_ringWho? hw
      subst ha
      cases who with
      | prod r ch p =>
        simp [RingWho.agent, prodAgent, prodCta, Agent.cta?] at hcta
        subst hcta; rfl
      | ring r pid =>
        simp [RingWho.agent, ringAgent, ringCta, Agent.cta?] at hcta
        subst hcta; rfl
  groups a pc s h t k hnx := by
    simp only [ringLaunch] at hnx
    cases hw : ringWho? G a with
    | none => rw [hw] at hnx; simp [idleProg] at hnx
    | some who =>
      rw [hw] at hnx
      have ha := eq_of_ringWho? hw
      cases who with
      | prod r ch p =>
        cases pc <;> simp [prodProg] at hnx <;>
          (obtain ⟨rfl, rfl, _⟩ := hnx
           refine ⟨Or.inl rfl, fun x hx => ?_⟩
           simp at hx; subst hx
           simp [cntRmwEm, flagSetEm]; rw [ha]; exact actor_within_self _)
      | ring r pid =>
        cases pc <;> simp [ringProg] at hnx <;>
          (obtain ⟨rfl, rfl, _⟩ := hnx
           refine ⟨Or.inl rfl, fun x hx => ?_⟩
           simp at hx; subst hx
           simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm]; rw [ha]; exact actor_within_self _)
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hinv := (ringLaunch_sound_inv run).1
    rw [hinv x hx a hpx, hinv y hy a hpy]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have hinv := (ringLaunch_sound_inv run).1
    have ha := hinv x hx a hpx
    have hb := hinv y hy b hpy
    rw [← ha, ← hb, hox, hoy]
  rosters s sched f run := by
    intro pre x post htr c hc
    have hnb := (ringLaunch_sound_inv run).2.2.1
    have hxmem : x ∈ f.trace := by rw [htr]; simp
    simp only [Machine.trace, List.mem_filterMap] at hxmem
    obtain ⟨occ, hocc, hev⟩ := hxmem
    have hocc_nb := hnb occ hocc x.1 x.2 hev
    refine ⟨fun b hb hbc => (hocc_nb.1 b hb (hbc ▸ hc)).elim,
            fun cmp n m members hew hros => by simp [ringLaunch] at hros⟩

/-! ## Linear Stage Indexing & Inductive Run Invariant `RingInv` -/

/-- Stride per chunk in the ring CTA linear stage index (`2` for flag wait + `8 * numRanks` for rounds). -/
def chunkStride (G : D4Geom) : Nat := 2 + 8 * G.numRanks

/-- Threshold stage index at which ring CTA `(r, pid)` has fired `rsCntRmwEm` for `(ch, rid)`. -/
def ringRmwThresh (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * chunkStride G + 2 + rid.val * 8 + 4

/-- Canonical producer cursor at stage `k ∈ 0..7` (`6` = non-last finished, `7` = last finished). -/
def prodCursorAt (G : D4Geom) (persist : Bool) (r : Fin G.numRanks)
    (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Nat → Option (Cursor (RingPC G))
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (cntRmwEm G r ch p) [] (prodCntCont G))
  | 2 => some (.ready .prodSetFlag)
  | 3 => some (.waiting (flagSetEm G persist r ch p) [] (fun _ => .prodResetCnt))
  | 4 => some (.ready .prodResetCnt)
  | 5 => some (.ready .prodDone)
  | _ => none

/-- Canonical ring CTA cursor at linear stage `k ∈ 0 .. G.nChunks * chunkStride G + 1`. -/
def ringCursorAt (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (k : Nat) :
    Option (Cursor (RingPC G)) :=
  if hk : k < G.nChunks * chunkStride G then
    let ch : Fin G.nChunks := ⟨k / chunkStride G, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)⟩
    let rem := k % chunkStride G
    if rem = 0 then some (.ready (.ringWaitFlag ch))
    else if rem = 1 then some (.waiting (waitFlagEm G r pid ch) [] (fun _ => .ringCompute ch ⟨0, G.numRanks_pos⟩))
    else
      let ridVal := (rem - 2) / 8
      let sub := (rem - 2) % 8
      if hrid : ridVal < G.numRanks then
        let rid : Fin G.numRanks := ⟨ridVal, hrid⟩
        match sub with
        | 0 => some (.ready (.ringWaitSig ch rid))
        | 1 => some (.waiting (waitSigEm G r pid ch rid) [] (fun _ => .ringCompute ch rid))
        | 2 => some (.ready (.ringCompute ch rid))
        | 3 => some (.waiting (rsCntRmwEm G r pid ch rid) [] (rsCntCont G ch rid))
        | 4 => some (.ready (.ringFence ch rid))
        | 5 => some (.waiting (fenceEm G r pid) [] (fun _ => .ringSignal ch rid))
        | 6 => some (.ready (.ringSignal ch rid))
        | _ => some (.waiting (sigSetEm G r pid ch rid) [] (fun _ => ringNextPC G ch rid))
      else none
  else if k = G.nChunks * chunkStride G then
    some (.ready .ringDone)
  else none

theorem chunkStride_pos (G : D4Geom) : 0 < chunkStride G := by
  unfold chunkStride; omega

theorem ringCursorAt_waitFlag (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) :
    ringCursorAt G r pid (ch.val * chunkStride G) = some (.ready (.ringWaitFlag ch)) := by
  have hlt : ch.val * chunkStride G < G.nChunks * chunkStride G :=
    Nat.mul_lt_mul_of_pos_right ch.isLt (chunkStride_pos G)
  have hq : ch.val * chunkStride G / chunkStride G = ch.val := Nat.mul_div_cancel ch.val (chunkStride_pos G)
  have hr : ch.val * chunkStride G % chunkStride G = 0 := Nat.mul_mod_left ch.val (chunkStride G)
  simp [ringCursorAt, hlt, hq, hr]

theorem ringCursorAt_waitFlagW (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) :
    ringCursorAt G r pid (ch.val * chunkStride G + 1) =
      some (.waiting (waitFlagEm G r pid ch) [] (fun _ => .ringCompute ch ⟨0, G.numRanks_pos⟩)) := by
  have h1 : 1 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  have hlt : ch.val * chunkStride G + 1 < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 1) / chunkStride G = ch.val := mul_add_div_eq h1
  have hr : (ch.val * chunkStride G + 1) % chunkStride G = 1 := mul_add_mod_eq h1
  simp [ringCursorAt, hlt, hq, hr]

theorem ringCursorAt_round (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) (sub : Nat) (hsub : sub < 8) :
    ringCursorAt G r pid (ch.val * chunkStride G + 2 + rid.val * 8 + sub) =
      match sub with
      | 0 => some (.ready (.ringWaitSig ch rid))
      | 1 => some (.waiting (waitSigEm G r pid ch rid) [] (fun _ => .ringCompute ch rid))
      | 2 => some (.ready (.ringCompute ch rid))
      | 3 => some (.waiting (rsCntRmwEm G r pid ch rid) [] (rsCntCont G ch rid))
      | 4 => some (.ready (.ringFence ch rid))
      | 5 => some (.waiting (fenceEm G r pid) [] (fun _ => .ringSignal ch rid))
      | 6 => some (.ready (.ringSignal ch rid))
      | _ => some (.waiting (sigSetEm G r pid ch rid) [] (fun _ => ringNextPC G ch rid)) := by
  have hrem_lt : 2 + rid.val * 8 + sub < chunkStride G := by
    unfold chunkStride; have := rid.isLt; omega
  have heq_arg : ch.val * chunkStride G + 2 + rid.val * 8 + sub =
      ch.val * chunkStride G + (2 + rid.val * 8 + sub) := by omega
  have hlt : ch.val * chunkStride G + 2 + rid.val * 8 + sub < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 2 + rid.val * 8 + sub) / chunkStride G = ch.val := by
    rw [heq_arg]; exact mul_add_div_eq hrem_lt
  have hr : (ch.val * chunkStride G + 2 + rid.val * 8 + sub) % chunkStride G = 2 + rid.val * 8 + sub := by
    rw [heq_arg]; exact mul_add_mod_eq hrem_lt
  have hdiv8 : (2 + rid.val * 8 + sub - 2) / 8 = rid.val := by
    have : 2 + rid.val * 8 + sub - 2 = rid.val * 8 + sub := by omega
    rw [this]; exact mul_add_div_eq hsub
  have hmod8 : (2 + rid.val * 8 + sub - 2) % 8 = sub := by
    have : 2 + rid.val * 8 + sub - 2 = rid.val * 8 + sub := by omega
    rw [this]; exact mul_add_mod_eq hsub
  have hne1 : 2 + rid.val * 8 + sub ≠ 1 := by omega
  simp only [ringCursorAt, hlt, ↓reduceDIte, hq, hr, hne1, ↓reduceIte, hdiv8, hmod8, rid.isLt]
  have hne0 : 2 + rid.val * 8 + sub ≠ 0 := by omega
  simp only [hne0, ↓reduceIte, Fin.eta]
  rcases sub with _ | _ | _ | _ | _ | _ | _ | _ <;> rfl

theorem ringCursorAt_next (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    ringCursorAt G r pid (ringRmwThresh G ch rid + 4) = some (.ready (ringNextPC G ch rid)) := by
  unfold ringNextPC
  by_cases hrid : rid.val + 1 < G.numRanks
  · simp only [hrid, ↓reduceDIte]
    have hidx : ringRmwThresh G ch rid + 4 =
        ch.val * chunkStride G + 2 + (rid.val + 1) * 8 + 0 := by unfold ringRmwThresh; omega
    rw [hidx]
    exact ringCursorAt_round G r pid ch ⟨rid.val + 1, hrid⟩ 0 (by omega)
  · simp only [hrid, ↓reduceDIte]
    have hridLast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have hidx : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
      unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hidx]
    by_cases hch : ch.val + 1 < G.nChunks
    · simp only [hch, ↓reduceDIte]
      exact ringCursorAt_waitFlag G r pid ⟨ch.val + 1, hch⟩
    · simp only [hch, ↓reduceDIte]
      have hchLast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
      rw [hchLast]
      unfold ringCursorAt
      simp

theorem ringCursorAt_done (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    ringCursorAt G r pid (G.nChunks * chunkStride G) = some (.ready .ringDone) := by
  unfold ringCursorAt; simp

theorem ringCursorAt_none (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    ringCursorAt G r pid (G.nChunks * chunkStride G + 1) = none := by
  unfold ringCursorAt; simp

/-- Constant write set of `prodStoreSeg G vals r ch p`. -/
def prodWriteSet (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Set Addr :=
  { a | (decodeGemm G r ch p a).isSome = true }

/-- Constant write set of `prodResetSeg G r ch p`. -/
def prodResetSet (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks) : Set Addr :=
  { a | (a == G.cntAddr r ch) = true }

/-- Constant write set of `ringComputeSeg G r pid ch rid`. -/
def ringWriteSet (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Set Addr :=
  { a | (if (rid.val + 1 == G.numRanks) then (decodeOut G r ch pid a).isSome
         else (decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid a).isSome) = true }

/-- Classification of every history occurrence in a reachable `ringLaunch` execution. -/
def RingHistEntry (G : D4Geom) (persist : Bool)
    (h : History) (i : Nat) (x : Occurrence) : Prop :=
  (∃ r ch p, x = Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) ∨
  (∃ r ch p, x = Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p) ∧
    ∃ iSt < i, h[iSt]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∨
  (∃ r ch p, x = Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) ∧
    (∀ k y, k ≤ iLast → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
    (∀ p', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∨
  (∃ r ch p, x = Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) ∧
    (∀ k y, k ≤ iLast → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
    (∀ p', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∨
  (∃ r pid ch, x = Occurrence.issued (ringAgent G r pid) (waitFlagEm G r pid ch) ∧
    ∃ p iFlag, iFlag < i ∧ h[iFlag]? = some (Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p))) ∨
  (∃ r pid ch rid, 0 < rid.val ∧ x = Occurrence.issued (ringAgent G r pid) (waitSigEm G r pid ch rid) ∧
    ∃ pidLast iSig, iSig < i ∧
      h[iSig]? = some (Occurrence.issued (ringAgent G (G.ringPrev r) pidLast)
        (sigSetEm G (G.ringPrev r) pidLast ch ⟨rid.val - 1, by have := rid.isLt; omega⟩))) ∨
  (∃ r pid ch rid,
    x = Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid)
      (ringWriteSet G r pid ch rid) ∧
    (∃ iWF < i, h[iWF]? = some (Occurrence.issued (ringAgent G r pid) (waitFlagEm G r pid ch))) ∧
    (0 < rid.val → ∃ iWS < i, h[iWS]? = some (Occurrence.issued (ringAgent G r pid) (waitSigEm G r pid ch rid)))) ∨
  (∃ r pid ch rid, x = Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid) ∧
    ∃ iC < i, h[iC]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid)
      (ringWriteSet G r pid ch rid))) ∨
  (∃ r pid, x = Occurrence.issued (ringAgent G r pid) (fenceEm G r pid)) ∨
  (∃ r pid ch rid, x = Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) ∧
    (∀ pid', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (ringAgent G r pid') (rsCntRmwEm G r pid' ch rid)))) ∨
  (∃ a, x = Occurrence.segment a ∅ ∅)

theorem RingHistEntry.append {G persist h i x y}
    (he : RingHistEntry G persist h i x) :
    RingHistEntry G persist (h ++ [y]) i x := by
  have get_app : ∀ {k z}, h[k]? = some z → (h ++ [y])[k]? = some z := fun {k z} hk => by
    have hlt : k < h.length := (List.getElem?_eq_some_iff.mp hk).1
    rw [List.getElem?_append_left hlt]; exact hk
  rcases he with
    h1 | ⟨r, ch, p, hx, iSt, hlt, hSt⟩ |
    ⟨r, ch, p, hx, iLast, hlt, hL, hRel, hAll⟩ |
    ⟨r, ch, p, hx, iLast, hlt, hL, hRel, hAll⟩ |
    ⟨r, pid, ch, hx, p, iF, hlt, hF⟩ |
    ⟨r, pid, ch, rid, hpos, hx, pidL, iS, hlt, hS⟩ |
    ⟨r, pid, ch, rid, hx, ⟨iWF, hlt1, hWF⟩, hWS⟩ |
    ⟨r, pid, ch, rid, hx, iC, hlt, hC⟩ |
    h9 |
    ⟨r, pid, ch, rid, hx, iLast, hlt, hL, hAll⟩ | h11
  · exact Or.inl h1
  · exact Or.inr (Or.inl ⟨r, ch, p, hx, iSt, hlt, get_app hSt⟩)
  · refine Or.inr (Or.inr (Or.inl ⟨r, ch, p, hx, iLast, hlt, get_app hL, ?_, fun p' => ?_⟩))
    · intro k z hkle hkz
      have hklt : k < h.length := Nat.lt_of_le_of_lt hkle (List.getElem?_eq_some_iff.mp hL).1
      rw [List.getElem?_append_left hklt] at hkz
      exact hRel k z hkle hkz
    · obtain ⟨j, hjle, hj⟩ := hAll p'; exact ⟨j, hjle, get_app hj⟩
  · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r, ch, p, hx, iLast, hlt, get_app hL, ?_, fun p' => ?_⟩)))
    · intro k z hkle hkz
      have hklt : k < h.length := Nat.lt_of_le_of_lt hkle (List.getElem?_eq_some_iff.mp hL).1
      rw [List.getElem?_append_left hklt] at hkz
      exact hRel k z hkle hkz
    · obtain ⟨j, hjle, hj⟩ := hAll p'; exact ⟨j, hjle, get_app hj⟩
  · exact (fun h => Or.inr (Or.inr h)) (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, hx, p, iF, hlt, get_app hF⟩)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hpos, hx, pidL, iS, hlt, get_app hS⟩)))))
  · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hx, ⟨iWF, hlt1, get_app hWF⟩, ?_⟩))))))
    intro hpos; obtain ⟨iWS, hlt2, hWS'⟩ := hWS hpos; exact ⟨iWS, hlt2, get_app hWS'⟩
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hx, iC, hlt, get_app hC⟩)))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h9))))))))
  · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hx, iLast, hlt, get_app hL, fun pid' => ?_⟩)))))))))
    obtain ⟨j, hjle, hj⟩ := hAll pid'; exact ⟨j, hjle, get_app hj⟩
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h11)))))))))

/-- Complete all-interleavings invariant for `ringLaunch` at explicit stage maps `ps` and `rs`. -/
structure RingInvAt (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (c : Config (RingPC G))
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (rs : Fin G.numRanks → Fin G.numRingCtas → Nat) : Prop where
  noPending : c.pending = []
  otherNone : ∀ a, ringWho? G a = none → c.pc a = none
  psBound : ∀ r ch p, ps r ch p ≤ 7
  rsBound : ∀ r pid, rs r pid ≤ G.nChunks * chunkStride G + 1
  prodPC : ∀ r ch p, c.pc (prodAgent G r ch p) = prodCursorAt G persist r ch p (ps r ch p)
  ringPC : ∀ r pid, c.pc (ringAgent G r pid) = ringCursorAt G r pid (rs r pid)
  /-- Ring CTAs skip `ringWaitSig` for `rid = 0` (`rem ≠ 2, 3`). -/
  ringNoWait0 : ∀ r pid (ch : Fin G.nChunks),
    rs r pid ≠ ch.val * chunkStride G + 2 ∧ rs r pid ≠ ch.val * chunkStride G + 3
  /-- Producer counter, election, and ready flag invariant for every `(r, ch)`. -/
  prodState : ∀ r ch,
    let doneCount := (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card
    (doneCount < G.numProdPerChunk ∧
      (∀ p, ps r ch p = 0 ∨ ps r ch p = 1 ∨ ps r ch p = 5 ∨ ps r ch p = 6) ∧
      c.mem.cell (G.cntAddr r ch) = .of .nat doneCount ∧
      c.mem.cell (G.flagAddr r ch) = .of .nat 0 ∧
      (∀ (k : Nat) (y : Occurrence), c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ p (k : Nat), c.history[k]? ≠ some (Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p)))) ∨
    (doneCount = G.numProdPerChunk ∧
      ∃ pLast : Fin G.numProdPerChunk,
        (ps r ch pLast = 2 ∨ ps r ch pLast = 3 ∨ ps r ch pLast = 4 ∨ ps r ch pLast = 7) ∧
        (∀ p, p ≠ pLast → ps r ch p = 5 ∨ ps r ch p = 6) ∧
        c.mem.cell (G.cntAddr r ch) = .of .nat (if ps r ch pLast = 7 then 0 else G.numProdPerChunk) ∧
        c.mem.cell (G.flagAddr r ch) = .of .nat (if ps r ch pLast = 4 ∨ ps r ch pLast = 7 then 1 else 0) ∧
        (∃ iLast : Nat, c.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (cntRmwEm G r ch pLast)) ∧
          (∀ (k : Nat) (y : Occurrence), k ≤ iLast → c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
          (∀ p', ∃ j : Nat, j ≤ iLast ∧ c.history[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∧
        (ps r ch pLast ≠ 7 → ∀ (k : Nat) (y : Occurrence), c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
        ((ps r ch pLast = 4 ∨ ps r ch pLast = 7) →
          ∃ iFlag : Nat, c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (flagSetEm G persist r ch pLast)) ∧
            ∀ p' (k : Nat), c.history[k]? = some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) → k = iFlag) ∧
        (¬ (ps r ch pLast = 4 ∨ ps r ch pLast = 7) →
          ∀ p' (k : Nat), c.history[k]? ≠ some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p'))))
  /-- Producer history milestones (unique store & RMW per producer when its write set is nonempty). -/
  prodMilestones : ∀ r ch p,
    (1 ≤ ps r ch p → ∃ i : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ps r ch p = 0 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ∀ i j : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) →
      c.history[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) → i = j) ∧
    (2 ≤ ps r ch p → ∃ i : Nat, c.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))) ∧
    (ps r ch p < 2 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))) ∧
    (ps r ch p ≠ 7 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch))) ∧
    (∀ i j : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) →
      c.history[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) → i = j)
  /-- Ring `rs_counter`, last-arriver election, and `symm_signal` invariant for every `(r, ch, rid)`. -/
  ringState : ∀ r ch rid,
    let seg := G.ringSegment r rid
    let th := ringRmwThresh G ch rid
    let doneCount := (Finset.univ.filter fun pid : Fin G.numRingCtas => th ≤ rs r pid).card
    (doneCount < G.numRingCtas ∧
      (∀ pid, rs r pid < th ∨ th + 4 ≤ rs r pid) ∧
      c.mem.cell (G.rsCntAddr r ch seg) = .of .nat doneCount ∧
      c.mem.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 0 ∧
      (∀ pid (k : Nat), c.history[k]? ≠ some (Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid)))) ∨
    (doneCount = G.numRingCtas ∧
      ∃ pidLast : Fin G.numRingCtas,
        (∀ pid, pid ≠ pidLast → th + 4 ≤ rs r pid) ∧
        c.mem.cell (G.rsCntAddr r ch seg) = .of .nat G.numRingCtas ∧
        (∃ iLast : Nat, c.history[iLast]? = some (Occurrence.issued (ringAgent G r pidLast) (rsCntRmwEm G r pidLast ch rid)) ∧
          ∀ pid', ∃ j : Nat, j ≤ iLast ∧ c.history[j]? = some (Occurrence.issued (ringAgent G r pid') (rsCntRmwEm G r pid' ch rid))) ∧
        ((rs r pidLast < th + 4 ∧
          c.mem.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 0 ∧
          ∀ pid (k : Nat), c.history[k]? ≠ some (Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid))) ∨
         (th + 4 ≤ rs r pidLast ∧
          c.mem.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 1 ∧
          ∃ iSig : Nat, c.history[iSig]? = some (Occurrence.issued (ringAgent G r pidLast) (sigSetEm G r pidLast ch rid)) ∧
            ∀ pid (k : Nat), c.history[k]? = some (Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid)) → k = iSig)))
  /-- Ring consumer history milestones (unique compute per `(r, pid, ch, rid)` when its write set is nonempty). -/
  ringMilestones : ∀ r pid ch rid,
    (ch.val * chunkStride G + 2 ≤ rs r pid →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringAgent G r pid) (waitFlagEm G r pid ch))) ∧
    (0 < rid.val → ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ rs r pid →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringAgent G r pid) (waitSigEm G r pid ch rid))) ∧
    (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r pid →
      ∃ i : Nat, c.history[i]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid)
        (ringWriteSet G r pid ch rid))) ∧
    ((ringWriteSet G r pid ch rid).Nonempty → rs r pid < ch.val * chunkStride G + 2 + rid.val * 8 + 3 →
      ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid)
        (ringWriteSet G r pid ch rid))) ∧
    ((ringWriteSet G r pid ch rid).Nonempty → ∀ i j : Nat,
      c.history[i]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid)
        (ringWriteSet G r pid ch rid)) →
      c.history[j]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid)
        (ringWriteSet G r pid ch rid)) → i = j) ∧
    (ringRmwThresh G ch rid ≤ rs r pid →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid))) ∧
    (rs r pid < ringRmwThresh G ch rid →
      ∀ i : Nat, c.history[i]? ≠ some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)))
  /-- Every history occurrence matches one of the 10 canonical ring-launch forms. -/
  histClass : ∀ (i : Nat) x, c.history[i]? = some x → RingHistEntry G persist c.history i x
  /-- Exact post-GEMM payload values once stored. -/
  gemmVal : ∀ r seg t slot ch cl,
    1 ≤ ps r ch (G.prodOwnerCta seg t slot cl) →
    c.mem.cell (G.gemmAddr r seg t slot ch cl) = .of .fp16 (some (vals r seg t slot ch cl))
  /-- Exact intermediate symmetric reduce-scatter partial sums after round `rid < numRanks - 1`. -/
  symmVal : ∀ r pid ch rid, rid.val + 1 < G.numRanks →
    ∀ t cl, G.ringOwnerCta t cl = pid →
    ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r pid →
    c.mem.cell (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) =
      .of .fp16 (some (G.ringPartialSum
        (fun q => ∑ slot : Fin G.topk, vals q (G.ringSegment r rid) t slot ch cl)
        (G.ringSegment r rid) rid.val))
  /-- Exact final output values in `moe_out` after round `rid = numRanks - 1`. -/
  outVal : ∀ r pid ch t cl, G.ringOwnerCta t cl = pid →
    ch.val * chunkStride G + 2 + (G.numRanks - 1) * 8 + 3 ≤ rs r pid →
    c.mem.cell (G.outAddr r t ch cl) =
      .of .fp16 (some (G.ringPartialSum
        (fun q => ∑ slot : Fin G.topk, vals q r t slot ch cl) r (G.numRanks - 1)))
  /-- Frame preservation for all non-D4 cells. -/
  frame : ∀ p, ¬ G.IsD4GeomCell p → c.mem.cell p = s₀.cell p

/-- Existential packaging of `RingInvAt`. -/
def RingInv (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (c : Config (RingPC G)) : Prop :=
  ∃ ps rs, RingInvAt G persist vals s₀ c ps rs

/-! ## Invariant Establishment (`ringInv_init`) -/

theorem ringInv_init (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) :
    RingInv G persist vals s₀ ((ringLaunch G persist reach w vals).initial s₀) := by
  refine ⟨fun _ _ _ => 0, fun _ _ => 0, ?_⟩
  exact {
    noPending := rfl
    otherNone := fun a hnone => by simp [Launch.initial, ringLaunch, hnone]
    psBound := fun _ _ _ => by omega
    rsBound := fun _ _ => by omega
    prodPC := fun r ch p => by
      show (Launch.initial (ringLaunch G persist reach w vals) s₀).pc (RingWho.prod r ch p).agent = _
      simp [Launch.initial, ringLaunch, ringWho?_agent, prodCursorAt]
    ringPC := fun r pid => by
      show (Launch.initial (ringLaunch G persist reach w vals) s₀).pc (RingWho.ring r pid).agent = _
      simp [Launch.initial, ringLaunch, ringWho?_agent]
      simpa using (ringCursorAt_waitFlag G r pid ⟨0, G.nChunks_pos⟩).symm
    ringNoWait0 := fun _ _ ch => ⟨by omega, by omega⟩
    prodState := fun r ch => Or.inl ⟨by simp [G.numProd_pos], fun _ => Or.inl rfl,
      by simpa using hclr.cntZero r ch, hclr.flagZero r ch,
      fun _ _ h => by simp [Launch.initial] at h,
      fun _ _ h => by simp [Launch.initial] at h⟩
    prodMilestones := fun _ _ _ =>
      ⟨fun h => by omega, fun _ _ _ h => by simp [Launch.initial] at h,
       fun _ _ _ h => by simp [Launch.initial] at h, fun h => by omega,
       fun _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h,
       fun _ _ h => by simp [Launch.initial] at h⟩
    ringState := fun r ch rid => Or.inl ⟨by
        have hpos : 0 < ringRmwThresh G ch rid := by unfold ringRmwThresh; omega
        have hf : (Finset.univ.filter fun _ : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ 0) = ∅ := by
          ext x; simp [Nat.not_le.mpr hpos]
        rw [hf]; simpa using G.numRingCtas_pos,
      fun _ => Or.inl (by unfold ringRmwThresh; omega),
      by
        have hpos : 0 < ringRmwThresh G ch rid := by unfold ringRmwThresh; omega
        have hf : (Finset.univ.filter fun _ : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ 0) = ∅ := by
          ext x; simp [Nat.not_le.mpr hpos]
        rw [hf]; simpa using hclr.rsCntZero r ch (G.ringSegment r rid),
      hclr.symmSigZero (G.ringPeer r) ch (G.ringSegment r rid),
      fun _ _ h => by simp [Launch.initial] at h⟩
    ringMilestones := fun _ _ _ _ =>
      ⟨fun h => by omega, fun _ h => by omega, fun h => by omega,
       fun _ _ _ h => by simp [Launch.initial] at h,
       fun _ _ _ h => by simp [Launch.initial] at h,
       fun h => by unfold ringRmwThresh at h; omega,
       fun _ _ h => by simp [Launch.initial] at h⟩
    histClass := fun _ _ h => by simp [Launch.initial] at h
    gemmVal := fun _ _ _ _ _ _ h => by omega
    symmVal := fun _ _ _ _ _ _ _ _ h => by omega
    outVal := fun _ _ _ _ _ _ h => by omega
    frame := fun _ _ => rfl }

end
end VeriTile.Bench.MoeReduceRS.OtherGeomRing

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_sound ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingPC,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch]
