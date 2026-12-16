import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRing
import VeriTile.Dist.Roster

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Parametric All-to-All Launch & Invariant

Parametric multi-rank (`numRanks ≥ 2`), multi-token (`tokensPerRank ≥ 1`), multi-column
(`nPerChunk ≥ 1`), multi-chunk (`nChunks ≥ 1`), multi-CTA (`numA2ACtas ≥ 1`, covering the
host's 16 CTAs/rank at `moe_reduce_rs_fixed.py:741`) D4 all-to-all consumer launch (`a2aLaunch`)
with:

1. Repaired producer CTAs (`prodAgent G r ch p`) using `.atomic .gpu .acqRel` counters,
   `.atomic (if persist then .sys else .gpu) .release` ready flags, and plain counter reset.
2. `G.numA2ACtas` A2A consumer CTAs per rank looping over all `ch : Fin G.nChunks`, waiting
   `.atomic .gpu .acquire` on `flagAddr r ch`, and scattering their disjoint `G.a2aOwnerCta`
   tiles into peer symmetric buffers `symmBufAddr peer r t ch cl` (`moe_reduce_rs_fixed.py:570-618`).
3. Rank-local cooperative grid barrier via `.atomic .gpu .acqRel` counter `a2aBarCntAddr r`
   and `.atomic .gpu .release`/`.acquire` flag `a2aBarFlagAddr r` (`moe_reduce_rs_fixed.py:613`).
4. Cross-rank K11 CAS barrier across all `q : Fin G.numRanks` (`k11Addr q r` set `0 → 1` with
   `.atomic .sys .release`, then `k11Addr r q` clear `1 → 0` with `.atomic .sys .acquire`),
   auto-resetting every `k11Addr` to `0` (`moe_reduce_rs_fixed.py:615`).
5. Final reduction segment by CTA `0` on each rank summing `symmBufAddr r q t ch cl` over all
   `q : Fin G.numRanks` into `outAddr r t ch cl` (modeling host `torch.sum` at `:762`).

Uses **zero `CountingEdge`s** and **zero A21/A22 assumptions** at any `reach` (including `.ownRank`).
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomA2A

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing (prodCta prodAgent prodAgent_inj decodeGemm
  decodeGemm_eq_some_iff prodStoreSeg prodStoreSeg_footprintSound prodResetSeg
  prodResetSeg_footprintSound prodWriteSet prodResetSet)
open scoped BigOperators

noncomputable section

/-! ## Additional A2A Grid-Barrier Addresses & Actors -/

/-- Rank-local cooperative grid barrier arrival counter for A2A CTAs on rank `r`. -/
def a2aBarCntAddr (G : D4Geom) (r : Fin G.numRanks) : Addr :=
  ⟨.global r.val, "a2a_grid_cnt", 0⟩

/-- Rank-local cooperative grid barrier completion flag for A2A CTAs on rank `r`. -/
def a2aBarFlagAddr (G : D4Geom) (r : Fin G.numRanks) : Addr :=
  ⟨.global r.val, "a2a_grid_flag", 0⟩

theorem a2aBarCntAddr_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks}
    (h : a2aBarCntAddr G r₁ = a2aBarCntAddr G r₂) : r₁ = r₂ := by
  simp only [a2aBarCntAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact Fin.ext h.1

theorem a2aBarFlagAddr_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks}
    (h : a2aBarFlagAddr G r₁ = a2aBarFlagAddr G r₂) : r₁ = r₂ := by
  simp only [a2aBarFlagAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact Fin.ext h.1

/-- Set of all D4 A2A launch addresses (all `D4Geom` cells plus the two rank-local grid-barrier words). -/
def IsA2AGeomCell (G : D4Geom) (p : Addr) : Prop :=
  G.IsD4GeomCell p ∨ (∃ r, p = a2aBarCntAddr G r) ∨ (∃ r, p = a2aBarFlagAddr G r)

/-- A2A consumer CTA `(r, pid)` uses 3D PID `[2, 0, pid.val]` (disjoint from producers `[0, ch, p]`). -/
def a2aCta (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) : Cta :=
  ⟨r.val, [2, 0, pid.val]⟩

def a2aAgent (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) : Agent :=
  .cta (a2aCta G r pid)

theorem a2aAgent_inj {G : D4Geom} {r₁ r₂ : Fin G.numRanks} {p₁ p₂ : Fin G.numA2ACtas}
    (h : a2aAgent G r₁ p₁ = a2aAgent G r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [a2aAgent, a2aCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2.2.1⟩

theorem prodAgent_ne_a2aAgent {G : D4Geom} (r₁ : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (r₂ : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    prodAgent G r₁ ch p ≠ a2aAgent G r₂ pid := by
  intro h
  simp only [prodAgent, prodCta, a2aAgent, a2aCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
  omega

inductive A2AWho (G : D4Geom) where
  | prod (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk)
  | a2a (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
  deriving DecidableEq

def A2AWho.agent {G : D4Geom} : A2AWho G → Agent
  | .prod r ch p => prodAgent G r ch p
  | .a2a r pid => a2aAgent G r pid

def a2aWho? (G : D4Geom) : Agent → Option (A2AWho G)
  | .cta ⟨rk, [0, ch, p]⟩ =>
      if h : rk < G.numRanks ∧ ch < G.nChunks ∧ p < G.numProdPerChunk then
        some (.prod ⟨rk, h.1⟩ ⟨ch, h.2.1⟩ ⟨p, h.2.2⟩)
      else none
  | .cta ⟨rk, [2, 0, pid]⟩ =>
      if h : rk < G.numRanks ∧ pid < G.numA2ACtas then
        some (.a2a ⟨rk, h.1⟩ ⟨pid, h.2⟩)
      else none
  | _ => none

theorem a2aWho?_agent {G : D4Geom} (w : A2AWho G) : a2aWho? G w.agent = some w := by
  cases w with
  | prod r ch p =>
    simp [A2AWho.agent, prodAgent, prodCta, a2aWho?, r.isLt, ch.isLt, p.isLt]
  | a2a r pid =>
    simp [A2AWho.agent, a2aAgent, a2aCta, a2aWho?, r.isLt, pid.isLt]

theorem eq_of_a2aWho? {G : D4Geom} {a : Agent} {w : A2AWho G} (h : a2aWho? G a = some w) :
    a = w.agent := by
  unfold a2aWho? at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

/-! ## Program Counter & Decoders -/

inductive A2APC (G : D4Geom) where
  | prodStore
  | prodSetFlag
  | prodResetCnt
  | prodDone
  | a2aInit
  | a2aScatter (ch : Fin G.nChunks)
  | a2aBarSetFlag
  | a2aBarWait
  | a2aK11Set (q : Fin G.numRanks)
  | a2aK11Clear (q : Fin G.numRanks)
  | a2aHostSum
  | a2aDone
  deriving DecidableEq

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt hb, Nat.add_zero]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]

/-- Decode an A2A scatter target `G.symmBufAddr peer src t ch cl` owned by CTA `(src, pid)` in chunk `ch`. -/
def decodeA2ASymm (G : D4Geom) (src : Fin G.numRanks) (ch : Fin G.nChunks)
    (pid : Fin G.numA2ACtas) (a : Addr) :
    Option (Fin G.numRanks × Fin G.tokensPerRank × Fin G.nPerChunk) :=
  match a.space with
  | .global peerVal =>
    if a.region == "symm_reduced_topk" then
      let tokIdx := a.offset / G.totalN
      let col := a.offset % G.totalN
      let chVal := col / G.nPerChunk
      let clVal := col % G.nPerChunk
      let srcVal := tokIdx / G.tokensPerRank
      let tVal := tokIdx % G.tokensPerRank
      if h : peerVal < G.numRanks ∧ srcVal = src.val ∧ chVal = ch.val ∧
          tVal < G.tokensPerRank ∧ clVal < G.nPerChunk then
        let peer : Fin G.numRanks := ⟨peerVal, h.1⟩
        let t : Fin G.tokensPerRank := ⟨tVal, h.2.2.2.1⟩
        let cl : Fin G.nPerChunk := ⟨clVal, h.2.2.2.2⟩
        if G.a2aOwnerCta peer t cl == pid then some (peer, t, cl) else none
      else none
    else none
  | _ => none

theorem decodeA2ASymm_eq_some_iff {G : D4Geom} {src : Fin G.numRanks} {ch : Fin G.nChunks}
    {pid : Fin G.numA2ACtas} {a : Addr} {peer : Fin G.numRanks} {t : Fin G.tokensPerRank}
    {cl : Fin G.nPerChunk} :
    decodeA2ASymm G src ch pid a = some (peer, t, cl) ↔
      a = G.symmBufAddr peer src t ch cl ∧ G.a2aOwnerCta peer t cl = pid := by
  constructor
  · intro h
    cases a with
    | mk sp reg idx =>
      cases sp with
      | global peerVal =>
        simp only [decodeA2ASymm] at h
        split at h
        · rename_i hreg; simp only [beq_iff_eq] at hreg
          split at h
          · rename_i hc
            split at h
            · rename_i hown; simp only [beq_iff_eq] at hown
              simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, rfl, rfl⟩ := h
              refine ⟨?_, hown⟩
              subst hreg
              simp only [symmBufAddr, flatCol, Addr.mk.injEq, true_and]
              have h1 : idx / G.totalN / G.tokensPerRank * G.tokensPerRank +
                  idx / G.totalN % G.tokensPerRank = idx / G.totalN := by
                rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
              have h2 : ch.val * G.nPerChunk + idx % G.totalN % G.nPerChunk = idx % G.totalN := by
                rw [← hc.2.2.1, Nat.mul_comm]; exact Nat.div_add_mod _ _
              rw [← hc.2.1, h1, h2, Nat.mul_comm]
              exact (Nat.div_add_mod idx G.totalN).symm
            · simp at h
          · simp at h
        · simp at h
      | «local» _ _ | shared _ | fragment _ | barrier _ | tmem _ => simp [decodeA2ASymm] at h
  · rintro ⟨rfl, hown⟩
    have htok : (G.symmBufAddr peer src t ch cl).offset / G.totalN =
        src.val * G.tokensPerRank + t.val := mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.symmBufAddr peer src t ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have hsrc : (src.val * G.tokensPerRank + t.val) / G.tokensPerRank = src.val :=
      mul_add_div_eq t.isLt
    have ht : (src.val * G.tokensPerRank + t.val) % G.tokensPerRank = t.val :=
      mul_add_mod_eq t.isLt
    have hc : peer.val < G.numRanks ∧ src.val = src.val ∧ ch.val = ch.val ∧
        t.val < G.tokensPerRank ∧ cl.val < G.nPerChunk :=
      ⟨peer.isLt, rfl, rfl, t.isLt, cl.isLt⟩
    simp only [decodeA2ASymm, htok, hcol, hch, hcl, hsrc, ht]
    simp [symmBufAddr, hc, hown]

/-- Decode any `G.outAddr r t ch cl` cell on rank `r` (written by CTA `0` in `a2aHostSum`). -/
def decodeA2AOut (G : D4Geom) (r : Fin G.numRanks) (a : Addr) :
    Option (Fin G.tokensPerRank × Fin G.nChunks × Fin G.nPerChunk) :=
  if a.space == .global r.val && a.region == "moe_out" then
    let tVal := a.offset / G.totalN
    let col := a.offset % G.totalN
    let chVal := col / G.nPerChunk
    let clVal := col % G.nPerChunk
    if h : tVal < G.tokensPerRank ∧ chVal < G.nChunks ∧ clVal < G.nPerChunk then
      some (⟨tVal, h.1⟩, ⟨chVal, h.2.1⟩, ⟨clVal, h.2.2⟩)
    else none
  else none

theorem decodeA2AOut_eq_some_iff {G : D4Geom} {r : Fin G.numRanks} {a : Addr}
    {t : Fin G.tokensPerRank} {ch : Fin G.nChunks} {cl : Fin G.nPerChunk} :
    decodeA2AOut G r a = some (t, ch, cl) ↔ a = G.outAddr r t ch cl := by
  constructor
  · intro h
    simp only [decodeA2AOut] at h
    split at h
    · rename_i hcond; simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      split at h
      · rename_i hc
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        cases a with
        | mk sp reg idx =>
          simp only at hcond; obtain ⟨rfl, rfl⟩ := hcond
          simp only [outAddr, flatCol, Addr.mk.injEq, true_and]
          have h2 : idx % G.totalN / G.nPerChunk * G.nPerChunk + idx % G.totalN % G.nPerChunk =
              idx % G.totalN := by rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
          rw [h2, Nat.mul_comm]; exact (Nat.div_add_mod idx G.totalN).symm
      · simp at h
    · simp at h
  · rintro rfl
    have ht : (G.outAddr r t ch cl).offset / G.totalN = t.val := mul_add_div_eq (G.flatCol ch cl).isLt
    have hcol : (G.outAddr r t ch cl).offset % G.totalN = (G.flatCol ch cl).val :=
      mul_add_mod_eq (G.flatCol ch cl).isLt
    have hch : (G.flatCol ch cl).val / G.nPerChunk = ch.val := mul_add_div_eq cl.isLt
    have hcl : (G.flatCol ch cl).val % G.nPerChunk = cl.val := mul_add_mod_eq cl.isLt
    have hc : t.val < G.tokensPerRank ∧ ch.val < G.nChunks ∧ cl.val < G.nPerChunk :=
      ⟨t.isLt, ch.isLt, cl.isLt⟩
    simp only [decodeA2AOut, ht, hcol, hch, hcl]
    simp [outAddr, hc]

/-! ## A2A Segments (`FootprintSound`) -/

def a2aScatterReadSet (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    (ch : Fin G.nChunks) : Set Addr :=
  { a | ∃ peer t cl slot, G.a2aOwnerCta peer t cl = pid ∧ a = G.gemmAddr r peer t slot ch cl }

def a2aScatterWriteSet (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    (ch : Fin G.nChunks) : Set Addr :=
  { a | (decodeA2ASymm G r ch pid a).isSome = true }

def a2aScatterSeg (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    (ch : Fin G.nChunks) : Segment :=
  mkGlobalSeg (a2aCta G r pid) (a2aScatterReadSet G r pid ch)
    (fun a => (decodeA2ASymm G r ch pid a).isSome)
    (fun σ a =>
      match decodeA2ASymm G r ch pid a with
      | some (peer, t, cl) =>
        .of .fp16 (some (∑ slot : Fin G.topk, fp16Real (σ.cell (G.gemmAddr r peer t slot ch cl))))
      | none => σ.cell a)

theorem a2aScatterSeg_footprintSound (G : D4Geom) (r pid ch) :
    (a2aScatterSeg G r pid ch).FootprintSound := by
  apply mkGlobalSeg_footprintSound
  · intro a ha
    cases hd : decodeA2ASymm G r ch pid a with
    | none => simp [hd] at ha
    | some u => rw [(decodeA2ASymm_eq_some_iff.mp hd).1]; exact ⟨u.1.val, rfl⟩
  · intro σ₁ σ₂ hag a ha
    cases hd : decodeA2ASymm G r ch pid a with
    | none => simp [hd] at ha
    | some u =>
      rcases u with ⟨peer, t, cl⟩
      have hown := (decodeA2ASymm_eq_some_iff.mp hd).2
      simp only
      congr 2
      refine Finset.sum_congr rfl fun slot _ => ?_
      rw [hag _ ⟨peer, t, cl, slot, hown, rfl⟩]

def a2aHostSumReadSet (G : D4Geom) (r : Fin G.numRanks) : Set Addr :=
  { a | ∃ q t ch cl, a = G.symmBufAddr r q t ch cl }

def a2aHostSumWriteSet (G : D4Geom) (r : Fin G.numRanks) : Set Addr :=
  { a | (decodeA2AOut G r a).isSome = true }

def a2aHostSumSeg (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) : Segment :=
  mkGlobalSeg (a2aCta G r pid) (a2aHostSumReadSet G r)
    (fun a => (decodeA2AOut G r a).isSome)
    (fun σ a =>
      match decodeA2AOut G r a with
      | some (t, ch, cl) =>
        .of .fp16 (some (∑ q : Fin G.numRanks, fp16Real (σ.cell (G.symmBufAddr r q t ch cl))))
      | none => σ.cell a)

theorem a2aHostSumSeg_footprintSound (G : D4Geom) (r pid) :
    (a2aHostSumSeg G r pid).FootprintSound := by
  apply mkGlobalSeg_footprintSound
  · intro a ha
    cases hd : decodeA2AOut G r a with
    | none => simp [hd] at ha
    | some _ => rw [decodeA2AOut_eq_some_iff.mp hd]; exact ⟨r.val, rfl⟩
  · intro σ₁ σ₂ hag a ha
    cases hd : decodeA2AOut G r a with
    | none => simp [hd] at ha
    | some u =>
      rcases u with ⟨t, ch, cl⟩
      simp only
      congr 2
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [hag _ ⟨q, t, ch, cl, rfl⟩]

/-! ## Canonical Emissions, Programs, and `a2aLaunch` -/

def a2aCntRmwEm (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Emission :=
  ⟨prodAgent G r ch p, .bump ⟨.word (G.cntAddr r ch), .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

def a2aProdCntCont (G : D4Geom) : List (Option MemCell) → A2APC G
  | [some (.of .nat old)] => if old + 1 == G.numProdPerChunk then .prodSetFlag else .prodDone
  | _ => .prodDone

def a2aFlagSetEm (G : D4Geom) (persist : Bool) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Emission :=
  ⟨prodAgent G r ch p,
    .bump ⟨.word (G.flagAddr r ch), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩, .noValue⟩

def a2aWaitFlagEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (ch : Fin G.nChunks) : Emission :=
  ⟨a2aAgent G r pid, .wait (.word (G.flagAddr r ch)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def a2aBarAddEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) : Emission :=
  ⟨a2aAgent G r pid, .bump ⟨.word (a2aBarCntAddr G r), .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

def a2aBarAddCont (G : D4Geom) (pid : Fin G.numA2ACtas) : List (Option MemCell) → A2APC G
  | [some (.of .nat old)] =>
      if old + 1 == G.numA2ACtas then .a2aBarSetFlag
      else if pid.val == 0 then .a2aBarWait else .a2aDone
  | _ => if pid.val == 0 then .a2aBarWait else .a2aDone

def a2aBarSetEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) : Emission :=
  ⟨a2aAgent G r pid, .bump ⟨.word (a2aBarFlagAddr G r), .set, 1, .atomic .gpu .release⟩, .noValue⟩

def a2aBarWaitEm (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) : Emission :=
  ⟨a2aAgent G r pid, .wait (.word (a2aBarFlagAddr G r)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def k11SetHead (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) : Emission :=
  ⟨a2aAgent G r pid, .wait (.word (G.k11Addr q r)) .eq 0 (.atomic .sys .relaxed), .noValue⟩

def k11SetTail (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) : Emission :=
  ⟨a2aAgent G r pid, .bump ⟨.word (G.k11Addr q r), .set, 1, .atomic .sys .release⟩, .noValue⟩

def k11ClrHead (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) : Emission :=
  ⟨a2aAgent G r pid, .wait (.word (G.k11Addr r q)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def k11ClrTail (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) : Emission :=
  ⟨a2aAgent G r pid, .bump ⟨.word (G.k11Addr r q), .set, 0, .atomic .sys .relaxed⟩, .noValue⟩

def a2aNextK11SetPC (G : D4Geom) (q : Fin G.numRanks) : A2APC G :=
  if h : q.val + 1 < G.numRanks then .a2aK11Set ⟨q.val + 1, h⟩ else .a2aK11Clear ⟨0, G.numRanks_pos⟩

def a2aNextK11ClrPC (G : D4Geom) (q : Fin G.numRanks) : A2APC G :=
  if h : q.val + 1 < G.numRanks then .a2aK11Clear ⟨q.val + 1, h⟩ else .a2aHostSum

def a2aProdProg (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    AgentProgram (A2APC G) where
  segment
    | .prodStore => prodStoreSeg G vals r ch p
    | .prodResetCnt => prodResetSeg G r ch p
    | _ => idleSeg (prodCta G r ch p)
  next
    | .prodStore, _ => .emitGroup (a2aCntRmwEm G r ch p) [] (a2aProdCntCont G)
    | .prodSetFlag, _ => .emitGroup (a2aFlagSetEm G persist r ch p) [] (fun _ => .prodResetCnt)
    | _, _ => .finish

def a2aConsumerProg (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    AgentProgram (A2APC G) where
  segment
    | .a2aScatter ch => a2aScatterSeg G r pid ch
    | .a2aHostSum => a2aHostSumSeg G r pid
    | _ => idleSeg (a2aCta G r pid)
  next
    | .a2aInit, _ =>
        .emitGroup (a2aWaitFlagEm G r pid ⟨0, G.nChunks_pos⟩) [] (fun _ => .a2aScatter ⟨0, G.nChunks_pos⟩)
    | .a2aScatter ch, _ =>
        if h : ch.val + 1 < G.nChunks then
          .emitGroup (a2aWaitFlagEm G r pid ⟨ch.val + 1, h⟩) [] (fun _ => .a2aScatter ⟨ch.val + 1, h⟩)
        else
          .emitGroup (a2aBarAddEm G r pid) [] (a2aBarAddCont G pid)
    | .a2aBarSetFlag, _ =>
        .emitGroup (a2aBarSetEm G r pid) [] (fun _ => if pid.val == 0 then .a2aBarWait else .a2aDone)
    | .a2aBarWait, _ => .emitGroup (a2aBarWaitEm G r pid) [] (fun _ => .a2aK11Set ⟨0, G.numRanks_pos⟩)
    | .a2aK11Set q, _ => .emitGroup (k11SetHead G r pid q) [k11SetTail G r pid q] (fun _ => a2aNextK11SetPC G q)
    | .a2aK11Clear q, _ => .emitGroup (k11ClrHead G r pid q) [k11ClrTail G r pid q] (fun _ => a2aNextK11ClrPC G q)
    | _, _ => .finish

def a2aIdleProg (G : D4Geom) (a : Agent) : AgentProgram (A2APC G) where
  segment _ := { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

def a2aIsSymm (reg : RegionName) : Bool :=
  reg == "symm_reduced_topk" || reg == "symm_barrier"

/-- Parametric D4 all-to-all launch (arbitrary `G : D4Geom`, `persist`, `reach`, `w`, `vals`). -/
def a2aLaunch (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) : Launch (A2APC G) where
  program a :=
    match a2aWho? G a with
    | some (.prod r ch p) => a2aProdProg G persist vals r ch p
    | some (.a2a r pid) => a2aConsumerProg G r pid
    | none => a2aIdleProg G a
  start a :=
    match a2aWho? G a with
    | some (.prod _ _ _) => some .prodStore
    | some (.a2a _ _) => some .a2aInit
    | none => none
  symm := a2aIsSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem a2aLaunch_prog_prod (G persist reach w vals r ch p) :
    (a2aLaunch G persist reach w vals).program (prodAgent G r ch p) =
      a2aProdProg G persist vals r ch p := by
  unfold a2aLaunch; dsimp only
  change (match a2aWho? G (A2AWho.prod r ch p).agent with
    | some (.prod r ch p) => a2aProdProg G persist vals r ch p
    | some (.a2a r pid) => a2aConsumerProg G r pid
    | none => a2aIdleProg G (A2AWho.prod r ch p).agent) = _
  rw [a2aWho?_agent]

theorem a2aLaunch_prog_a2a (G persist reach w vals r pid) :
    (a2aLaunch G persist reach w vals).program (a2aAgent G r pid) =
      a2aConsumerProg G r pid := by
  unfold a2aLaunch; dsimp only
  change (match a2aWho? G (A2AWho.a2a r pid).agent with
    | some (.prod r ch p) => a2aProdProg G persist vals r ch p
    | some (.a2a r pid) => a2aConsumerProg G r pid
    | none => a2aIdleProg G (A2AWho.a2a r pid).agent) = _
  rw [a2aWho?_agent]

/-! ## `SoundLaunch` (`a2aGeom_sound`) -/

private theorem a2aLaunch_history_invariants (G persist reach w vals)
    {s : DistState} {sched : Schedule} {f : Config (A2APC G)}
    (hrun : Run (a2aLaunch G persist reach w vals) ((a2aLaunch G persist reach w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ occ ∈ f.history, ∀ a ev, occ.event? = some (a, ev) →
      (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, ev = .wait c cmp n m → ¬ c.IsBarrier)) := by
  let L := a2aLaunch G persist reach w vals
  let P : Config (A2APC G) → Prop := fun c =>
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
            simp only [L, a2aLaunch] at hpc
            cases hw : a2aWho? G a' with
            | none => rw [hw] at hpc; simp [a2aIdleProg, Next.cursor] at hpc
            | some who =>
              rw [hw] at hpc
              have ha' := eq_of_a2aWho? hw
              cases who with
              | prod r ch p =>
                cases pc <;> simp [a2aProdProg, Next.cursor] at hpc <;>
                  (obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx;
                   refine ⟨by simp [a2aCntRmwEm, a2aFlagSetEm]; exact ha'.symm,
                           fun b hb => by simp [a2aCntRmwEm, a2aFlagSetEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                           fun cc cmp n m he => by simp [a2aCntRmwEm, a2aFlagSetEm] at he,
                           fun tr he => by simp [a2aCntRmwEm, a2aFlagSetEm] at he⟩)
              | a2a r pid =>
                cases pc with
                | prodStore | prodSetFlag | prodResetCnt | prodDone | a2aHostSum | a2aDone =>
                  simp [a2aConsumerProg, Next.cursor] at hpc
                | a2aInit =>
                  simp [a2aConsumerProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx
                  exact ⟨by simp [a2aWaitFlagEm]; exact ha'.symm,
                         fun b hb => by simp [a2aWaitFlagEm, Event.bump?] at hb,
                         fun cc cmp n m he => by simp [a2aWaitFlagEm] at he; obtain ⟨rfl, _⟩ := he; simp [Counter.IsBarrier],
                         fun tr he => by simp [a2aWaitFlagEm] at he⟩
                | a2aScatter ch =>
                  simp only [a2aConsumerProg] at hpc
                  split at hpc <;> simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                  · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx
                    exact ⟨by simp [a2aWaitFlagEm]; exact ha'.symm,
                           fun b hb => by simp [a2aWaitFlagEm, Event.bump?] at hb,
                           fun cc cmp n m he => by simp [a2aWaitFlagEm] at he; obtain ⟨rfl, _⟩ := he; simp [Counter.IsBarrier],
                           fun tr he => by simp [a2aWaitFlagEm] at he⟩
                  · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx
                    exact ⟨by simp [a2aBarAddEm]; exact ha'.symm,
                           fun b hb => by simp [a2aBarAddEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                           fun cc cmp n m he => by simp [a2aBarAddEm] at he,
                           fun tr he => by simp [a2aBarAddEm] at he⟩
                | a2aBarSetFlag =>
                  simp [a2aConsumerProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx
                  exact ⟨by simp [a2aBarSetEm]; exact ha'.symm,
                         fun b hb => by simp [a2aBarSetEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                         fun cc cmp n m he => by simp [a2aBarSetEm] at he,
                         fun tr he => by simp [a2aBarSetEm] at he⟩
                | a2aBarWait =>
                  simp [a2aConsumerProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx
                  exact ⟨by simp [a2aBarWaitEm]; exact ha'.symm,
                         fun b hb => by simp [a2aBarWaitEm, Event.bump?] at hb,
                         fun cc cmp n m he => by simp [a2aBarWaitEm] at he; obtain ⟨rfl, _⟩ := he; simp [Counter.IsBarrier],
                         fun tr he => by simp [a2aBarWaitEm] at he⟩
                | a2aK11Set q =>
                  simp [a2aConsumerProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx
                  rcases hx with rfl | rfl
                  · exact ⟨by simp [k11SetHead]; exact ha'.symm,
                           fun b hb => by simp [k11SetHead, Event.bump?] at hb,
                           fun cc cmp n m he => by simp [k11SetHead] at he; obtain ⟨rfl, _⟩ := he; simp [Counter.IsBarrier],
                           fun tr he => by simp [k11SetHead] at he⟩
                  · exact ⟨by simp [k11SetTail]; exact ha'.symm,
                           fun b hb => by simp [k11SetTail, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                           fun cc cmp n m he => by simp [k11SetTail] at he,
                           fun tr he => by simp [k11SetTail] at he⟩
                | a2aK11Clear q =>
                  simp [a2aConsumerProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx
                  rcases hx with rfl | rfl
                  · exact ⟨by simp [k11ClrHead]; exact ha'.symm,
                           fun b hb => by simp [k11ClrHead, Event.bump?] at hb,
                           fun cc cmp n m he => by simp [k11ClrHead] at he; obtain ⟨rfl, _⟩ := he; simp [Counter.IsBarrier],
                           fun tr he => by simp [k11ClrHead] at he⟩
                  · exact ⟨by simp [k11ClrTail]; exact ha'.symm,
                           fun b hb => by simp [k11ClrTail, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                           fun cc cmp n m he => by simp [k11ClrTail] at he,
                           fun tr he => by simp [k11ClrTail] at he⟩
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
          | nil => intro h1 h2 h3 _; exact ⟨h1, h2, h3⟩
          | @cons m x mem' pend' v xs' final' vs' _ _ _ fstep _ ihf =>
            intro h1 h2 h3 hx
            have hx0 := hx x (by simp)
            have hpend' : pend' = [] := by
              cases fstep with
              | initiate _ tr _ => exact (hx0.2.2.2 tr rfl).elim
              | _ => exact h3
            refine ihf ?_ ?_ hpend' (fun y hy => hx y (List.mem_cons_of_mem _ hy))
            · intro occ hocc a' ha'
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h' | rfl
              · exact h1 occ h' a' ha'
              · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; subst ha'; exact hx0.1
            · intro occ hocc a' ev hev
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with h' | rfl
              · exact h2 occ h' a' ev hev
              · simp [Occurrence.event?] at hev; obtain ⟨_, rfl⟩ := hev; exact ⟨hx0.2.1, hx0.2.2.1⟩
        have hres := hg events h.1 h.2.2.1 h.2.2.2 hwait
        refine ⟨hres.1, ?_, hres.2.1, hres.2.2⟩
        intro a' e' es' k' hpc x hx
        by_cases heq : a' = a
        · subst heq; simp at hpc
        · simp only [Function.update_of_ne heq] at hpc; exact h.2.1 a' e' es' k' hpc x hx
      | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
        have : o ∈ pre ++ o :: post := by simp
        rw [← hout, h.2.2.2] at this; cases this
  have hinit : P (L.initial s) := by
    refine ⟨fun _ h => by simp [Launch.initial] at h,
            fun a _ _ _ hpc => by
              simp only [Launch.initial] at hpc
              cases hst : L.start a <;> simp [hst] at hpc,
            fun _ h => by simp [Launch.initial] at h, rfl⟩
  have hfin := go hinit hrun
  exact ⟨hfin.1, hfin.2.2.1⟩

/-- Unconditional `SoundLaunch` for `a2aLaunch` at arbitrary `G : D4Geom`. -/
theorem a2aGeom_sound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) :
    SoundLaunch (a2aLaunch G persist reach w vals) where
  localNext a pc σ τ _ _ := by
    unfold a2aLaunch; dsimp only
    cases a2aWho? G a with
    | none => rfl
    | some who => cases who <;> cases pc <;> rfl
  footprints a pc := by
    unfold a2aLaunch; dsimp only
    cases a2aWho? G a with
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
        cases pc <;> simp only [a2aProdProg]
        · exact prodStoreSeg_footprintSound G vals r ch p
        · exact idleSeg_footprintSound _
        · exact prodResetSeg_footprintSound G r ch p
        all_goals exact idleSeg_footprintSound _
      | a2a r pid =>
        cases pc <;> simp only [a2aConsumerProg]
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact a2aScatterSeg_footprintSound G r pid _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact idleSeg_footprintSound _
        · exact a2aHostSumSeg_footprintSound G r pid
        · exact idleSeg_footprintSound _
  pidLength a c hst hcta := by
    unfold a2aLaunch at hst ⊢; dsimp only at hst ⊢
    cases hw : a2aWho? G a with
    | none => rw [hw] at hst; cases hst
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      cases who with
      | prod r ch p =>
        simp [A2AWho.agent, prodAgent, prodCta, Agent.cta?] at hcta
        subst hcta; rfl
      | a2a r pid =>
        simp [A2AWho.agent, a2aAgent, a2aCta, Agent.cta?] at hcta
        subst hcta; rfl
  groups a pc s h t k hnx := by
    unfold a2aLaunch at hnx; dsimp only at hnx
    cases hw : a2aWho? G a with
    | none => rw [hw] at hnx; simp [a2aIdleProg] at hnx
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      rw [hw] at hnx
      cases who with
      | prod r ch p =>
        cases pc <;> simp [a2aProdProg] at hnx
        · obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
        · obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
      | a2a r pid =>
        cases pc with
        | prodStore | prodSetFlag | prodResetCnt | prodDone | a2aHostSum | a2aDone =>
          simp [a2aConsumerProg] at hnx
        | a2aInit =>
          simp [a2aConsumerProg] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
        | a2aScatter ch =>
          simp only [a2aConsumerProg] at hnx
          split at hnx <;> (simp at hnx; obtain ⟨rfl, rfl, _⟩ := hnx; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩)
        | a2aBarSetFlag =>
          simp [a2aConsumerProg] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
        | a2aBarWait =>
          simp [a2aConsumerProg] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
        | a2aK11Set q =>
          simp [a2aConsumerProg] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
          refine ⟨Or.inr ⟨a2aAgent G r pid, G.k11Addr q r, 0, 1, .sys, .relaxed, .release, rfl, rfl, rfl, rfl⟩,
            fun x hx => by simp at hx; rcases hx with rfl | rfl <;> rfl⟩
        | a2aK11Clear q =>
          simp [a2aConsumerProg] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
          refine ⟨Or.inr ⟨a2aAgent G r pid, G.k11Addr r q, 1, 0, .sys, .acquire, .relaxed, rfl, rfl, rfl, rfl⟩,
            fun x hx => by simp at hx; rcases hx with rfl | rfl <;> rfl⟩
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have hown := (a2aLaunch_history_invariants G persist reach w vals hrun).1
    rw [hown x hx a hpx, hown y hy a hpy]
    left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  uniqueThreadPath s sched f hrun x hx y hy c g t hox hoy a b hpx hpy := by
    have hown := (a2aLaunch_history_invariants G persist reach w vals hrun).1
    have ha := hown x hx a hpx
    have hb := hown y hy b hpy
    rw [← ha, ← hb, hox, hoy]
  rosters s sched f hrun := by
    have hbar := (a2aLaunch_history_invariants G persist reach w vals hrun).2
    intro pre x post heq c hc
    have hx_mem : x ∈ f.trace := by rw [heq]; simp
    rw [Machine.trace, List.mem_filterMap] at hx_mem
    obtain ⟨occ, hocc, hxe⟩ := hx_mem
    have hnb := hbar occ hocc x.1 x.2 hxe
    refine ⟨fun b hb hbc => (hnb.1 b hb (hbc ▸ hc)).elim,
            fun cmp n m members hew hros => by simp [a2aLaunch] at hros⟩

/-! ## Initial Cleared State & Linear Stage Map -/

/-- Initial cleared condition for `a2aLaunch`: all producer counters/flags, rank-local grid
barrier counters/flags, and cross-rank K11 barrier slots start at `0`. -/
def ClearedA2AFlags (G : D4Geom) (s₀ : DistState) : Prop :=
  (∀ r ch, s₀.cell (G.cntAddr r ch) = .of .nat 0) ∧
  (∀ r ch, s₀.cell (G.flagAddr r ch) = .of .nat 0) ∧
  (∀ r, s₀.cell (a2aBarCntAddr G r) = .of .nat 0) ∧
  (∀ r, s₀.cell (a2aBarFlagAddr G r) = .of .nat 0) ∧
  (∀ dst src, s₀.cell (G.k11Addr dst src) = .of .nat 0)

/-- Stage threshold at which an A2A CTA has completed its grid-barrier atomic add. -/
def a2aBarThresh (G : D4Geom) : Nat := 2 * G.nChunks + 2

/-- Stage index of `a2aHostSum` (CTA `0` only). -/
def a2aHostSumStage (G : D4Geom) : Nat := a2aBarThresh G + 4 + 4 * G.numRanks

/-- Stage index of `a2aDone` (`pid > 0` only). -/
def a2aDoneStage (G : D4Geom) : Nat := a2aHostSumStage G + 1

/-- Terminal stage index (`none` cursor) for all A2A CTAs. -/
def a2aEndStage (G : D4Geom) : Nat := a2aHostSumStage G + 2

/-- Canonical producer cursor at stage `k ∈ 0 .. 7`. -/
def a2aProdCursorAt (G : D4Geom) (persist : Bool) (r : Fin G.numRanks)
    (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Nat → Option (Cursor (A2APC G))
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (a2aCntRmwEm G r ch p) [] (a2aProdCntCont G))
  | 2 => some (.ready .prodSetFlag)
  | 3 => some (.waiting (a2aFlagSetEm G persist r ch p) [] (fun _ => .prodResetCnt))
  | 4 => some (.ready .prodResetCnt)
  | 5 => some (.ready .prodDone)
  | _ => none

/-- Canonical A2A consumer CTA cursor at linear stage `k ∈ 0 .. a2aEndStage G`. -/
def a2aCursorAt (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (k : Nat) :
    Option (Cursor (A2APC G)) :=
  if k = 0 then some (.ready .a2aInit)
  else if k = 1 then
    some (.waiting (a2aWaitFlagEm G r pid ⟨0, G.nChunks_pos⟩) [] (fun _ => .a2aScatter ⟨0, G.nChunks_pos⟩))
  else if hlt : k < a2aBarThresh G then
    let chVal := (k - 2) / 2
    have hch : chVal < G.nChunks := by dsimp only [chVal]; unfold a2aBarThresh at hlt; have := G.nChunks_pos; omega
    let ch : Fin G.nChunks := ⟨chVal, hch⟩
    if (k - 2) % 2 = 0 then
      some (.ready (.a2aScatter ch))
    else if hnext : chVal + 1 < G.nChunks then
      some (.waiting (a2aWaitFlagEm G r pid ⟨chVal + 1, hnext⟩) [] (fun _ => .a2aScatter ⟨chVal + 1, hnext⟩))
    else
      some (.waiting (a2aBarAddEm G r pid) [] (a2aBarAddCont G pid))
  else if k = a2aBarThresh G then
    some (.ready .a2aBarSetFlag)
  else if k = a2aBarThresh G + 1 then
    some (.waiting (a2aBarSetEm G r pid) [] (fun _ => if pid.val == 0 then .a2aBarWait else .a2aDone))
  else if k = a2aBarThresh G + 2 then
    some (.ready .a2aBarWait)
  else if k = a2aBarThresh G + 3 then
    some (.waiting (a2aBarWaitEm G r pid) [] (fun _ => .a2aK11Set ⟨0, G.numRanks_pos⟩))
  else if hset : k < a2aBarThresh G + 4 + 2 * G.numRanks then
    let qVal := (k - (a2aBarThresh G + 4)) / 2
    have hq : qVal < G.numRanks := by dsimp only [qVal]; have := G.numRanks_pos; omega
    let q : Fin G.numRanks := ⟨qVal, hq⟩
    if (k - (a2aBarThresh G + 4)) % 2 = 0 then
      some (.ready (.a2aK11Set q))
    else
      some (.waiting (k11SetHead G r pid q) [k11SetTail G r pid q] (fun _ => a2aNextK11SetPC G q))
  else if hclr : k < a2aHostSumStage G then
    let qVal := (k - (a2aBarThresh G + 4 + 2 * G.numRanks)) / 2
    have hq : qVal < G.numRanks := by dsimp only [qVal]; unfold a2aHostSumStage at hclr; have := G.numRanks_pos; omega
    let q : Fin G.numRanks := ⟨qVal, hq⟩
    if (k - (a2aBarThresh G + 4 + 2 * G.numRanks)) % 2 = 0 then
      some (.ready (.a2aK11Clear q))
    else
      some (.waiting (k11ClrHead G r pid q) [k11ClrTail G r pid q] (fun _ => a2aNextK11ClrPC G q))
  else if k = a2aHostSumStage G then
    some (.ready .a2aHostSum)
  else if k = a2aDoneStage G then
    some (.ready .a2aDone)
  else none

/-! ## History Entry Classification & Full A2A Invariant -/

def A2AHistEntry (G : D4Geom) (persist : Bool) (h : History) (i : Nat) (x : Occurrence) : Prop :=
  (∃ r ch p, x = Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) ∨
  (∃ r ch p, x = Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p) ∧
    ∃ iSt < i, h[iSt]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∨
  (∃ r ch p, x = Occurrence.issued (prodAgent G r ch p) (a2aFlagSetEm G persist r ch p) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)) ∧
    (∀ k y, k ≤ iLast → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
    (∀ p', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (prodAgent G r ch p') (a2aCntRmwEm G r ch p')))) ∨
  (∃ r ch p, x = Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)) ∧
    (∀ k y, k ≤ iLast → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
    (∀ p', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (prodAgent G r ch p') (a2aCntRmwEm G r ch p')))) ∨
  (∃ r pid ch, x = Occurrence.issued (a2aAgent G r pid) (a2aWaitFlagEm G r pid ch) ∧
    ∃ p iFlag, iFlag < i ∧ h[iFlag]? = some (Occurrence.issued (prodAgent G r ch p) (a2aFlagSetEm G persist r ch p))) ∨
  (∃ r pid ch, x = Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch)
      (a2aScatterWriteSet G r pid ch) ∧
    ∃ iWF < i, h[iWF]? = some (Occurrence.issued (a2aAgent G r pid) (a2aWaitFlagEm G r pid ch))) ∨
  (∃ r pid, x = Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid) ∧
    ∀ ch, ∃ iSc < i, h[iSc]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch)
      (a2aScatterWriteSet G r pid ch))) ∨
  (∃ r pid, x = Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid)) ∧
    (∀ pid', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (a2aAgent G r pid') (a2aBarAddEm G r pid')))) ∨
  (∃ r, x = Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩) ∧
    ∃ pidLast iBar, iBar < i ∧ h[iBar]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarSetEm G r pidLast))) ∨
  (∃ r q, x = Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (k11SetHead G r ⟨0, G.hA2ACtas⟩ q)) ∨
  (∃ r q, x = Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (k11SetTail G r ⟨0, G.hA2ACtas⟩ q) ∧
    ∃ iBW < i, h[iBW]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩))) ∨
  (∃ r q, x = Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (k11ClrHead G r ⟨0, G.hA2ACtas⟩ q) ∧
    ∃ iSet < i, h[iSet]? = some (Occurrence.issued (a2aAgent G q ⟨0, G.hA2ACtas⟩) (k11SetTail G q ⟨0, G.hA2ACtas⟩ r)) ∧
    (∀ k y, iSet < k → k < i → h[k]? = some y → y.extendsRelease (.word (G.k11Addr r q)))) ∨
  (∃ r q, x = Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (k11ClrTail G r ⟨0, G.hA2ACtas⟩ q)) ∨
  (∃ r, x = Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r) ∧
    ∀ q, ∃ iClr < i, h[iClr]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (k11ClrHead G r ⟨0, G.hA2ACtas⟩ q))) ∨
  (∃ a, x = Occurrence.segment a ∅ ∅)

theorem A2AHistEntry.append {G persist h i x y} (hi : i < h.length)
    (he : A2AHistEntry G persist h i x) :
    A2AHistEntry G persist (h ++ [y]) i x := by
  have get_app : ∀ {k z}, h[k]? = some z → (h ++ [y])[k]? = some z := fun {k z} hk => by
    have hlt := (List.getElem?_eq_some_iff.mp hk).1
    rw [List.getElem?_append_left hlt]; exact hk
  rcases he with
    h1 | ⟨r, ch, p, hx, iS, hlt, hS⟩ |
    ⟨r, ch, p, hx, iL, hlt, hL, hRel, hAll⟩ | ⟨r, ch, p, hx, iL, hlt, hL, hRel, hAll⟩ |
    ⟨r, pid, ch, hx, p, iF, hlt, hF⟩ | ⟨r, pid, ch, hx, iW, hlt, hW⟩ |
    ⟨r, pid, hx, hAll⟩ | ⟨r, pid, hx, iL, hlt, hL, hAll⟩ |
    ⟨r, hx, pidL, iB, hlt, hB⟩ | h10 | ⟨r, q, hx, iB, hlt, hB⟩ |
    ⟨r, q, hx, iS, hlt, hS, hRel⟩ | h13 | ⟨r, hx, hAll⟩ | h15
  · exact Or.inl h1
  · exact Or.inr (Or.inl ⟨r, ch, p, hx, iS, hlt, get_app hS⟩)
  · refine Or.inr (Or.inr (Or.inl ⟨r, ch, p, hx, iL, hlt, get_app hL, ?_, fun p' => ?_⟩))
    · intro k z hkle hkz
      rw [List.getElem?_append_left (Nat.lt_of_le_of_lt hkle (List.getElem?_eq_some_iff.mp hL).1)] at hkz
      exact hRel k z hkle hkz
    · obtain ⟨j, hjle, hj⟩ := hAll p'; exact ⟨j, hjle, get_app hj⟩
  · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r, ch, p, hx, iL, hlt, get_app hL, ?_, fun p' => ?_⟩)))
    · intro k z hkle hkz
      rw [List.getElem?_append_left (Nat.lt_of_le_of_lt hkle (List.getElem?_eq_some_iff.mp hL).1)] at hkz
      exact hRel k z hkle hkz
    · obtain ⟨j, hjle, hj⟩ := hAll p'; exact ⟨j, hjle, get_app hj⟩
  · exact (fun h => Or.inr (Or.inr h)) (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, hx, p, iF, hlt, get_app hF⟩)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, hx, iW, hlt, get_app hW⟩)))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, hx, fun ch => let ⟨iS, hlt, hS⟩ := hAll ch; ⟨iS, hlt, get_app hS⟩⟩))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, hx, iL, hlt, get_app hL, fun pid' => let ⟨j, hjle, hj⟩ := hAll pid'; ⟨j, hjle, get_app hj⟩⟩)))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, hx, pidL, iB, hlt, get_app hB⟩))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h10)))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, q, hx, iB, hlt, get_app hB⟩))))))))))
  · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, q, hx, iS, hlt, get_app hS, ?_⟩)))))))))))
    intro k z h1 h2 hkz
    rw [List.getElem?_append_left (Nat.lt_trans h2 hi)] at hkz
    exact hRel k z h1 h2 hkz
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h13))))))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, hx, fun q => let ⟨iC, hlt, hC⟩ := hAll q; ⟨iC, hlt, get_app hC⟩⟩)))))))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h15)))))))))))))

/-- Full all-interleavings invariant for `a2aLaunch` at explicit stage maps `ps` and `as`. -/
structure A2AInvAt (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (c : Config (A2APC G))
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (as : Fin G.numRanks → Fin G.numA2ACtas → Nat) : Prop where
  noPending : c.pending = []
  otherNone : ∀ a, a2aWho? G a = none → c.pc a = none
  psBound : ∀ r ch p, ps r ch p ≤ 7
  asBound : ∀ r pid, as r pid ≤ a2aEndStage G
  nonZeroNoK11 : ∀ r pid, pid.val ≠ 0 →
    as r pid ≤ a2aBarThresh G + 1 ∨ as r pid = a2aDoneStage G ∨ as r pid = a2aEndStage G
  zeroNoDone : ∀ r, as r ⟨0, G.hA2ACtas⟩ ≠ a2aDoneStage G
  prodPC : ∀ r ch p, c.pc (prodAgent G r ch p) = a2aProdCursorAt G persist r ch p (ps r ch p)
  a2aPC : ∀ r pid, c.pc (a2aAgent G r pid) = a2aCursorAt G r pid (as r pid)
  prodState : ∀ r ch,
    let doneCount := (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card
    (doneCount < G.numProdPerChunk ∧
      (∀ p, ps r ch p = 0 ∨ ps r ch p = 1 ∨ ps r ch p = 5 ∨ ps r ch p = 6) ∧
      c.mem.cell (G.cntAddr r ch) = .of .nat doneCount ∧
      c.mem.cell (G.flagAddr r ch) = .of .nat 0 ∧
      (∀ (k : Nat) (y : Occurrence), c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ p (k : Nat), c.history[k]? ≠ some (Occurrence.issued (prodAgent G r ch p) (a2aFlagSetEm G persist r ch p)))) ∨
    (doneCount = G.numProdPerChunk ∧
      ∃ pLast : Fin G.numProdPerChunk,
        (ps r ch pLast = 2 ∨ ps r ch pLast = 3 ∨ ps r ch pLast = 4 ∨ ps r ch pLast = 7) ∧
        (∀ p, p ≠ pLast → ps r ch p = 5 ∨ ps r ch p = 6) ∧
        c.mem.cell (G.cntAddr r ch) = .of .nat (if ps r ch pLast = 7 then 0 else G.numProdPerChunk) ∧
        c.mem.cell (G.flagAddr r ch) = .of .nat (if ps r ch pLast = 4 ∨ ps r ch pLast = 7 then 1 else 0) ∧
        (∃ iLast : Nat, c.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aCntRmwEm G r ch pLast)) ∧
          (∀ (k : Nat) (y : Occurrence), k ≤ iLast → c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
          (∀ p', ∃ j : Nat, j ≤ iLast ∧ c.history[j]? = some (Occurrence.issued (prodAgent G r ch p') (a2aCntRmwEm G r ch p')))) ∧
        (ps r ch pLast ≠ 7 → ∀ (k : Nat) (y : Occurrence), c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
        ((ps r ch pLast = 4 ∨ ps r ch pLast = 7) →
          ∃ iFlag : Nat, c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aFlagSetEm G persist r ch pLast)) ∧
            ∀ p' (k : Nat), c.history[k]? = some (Occurrence.issued (prodAgent G r ch p') (a2aFlagSetEm G persist r ch p')) → k = iFlag) ∧
        (¬ (ps r ch pLast = 4 ∨ ps r ch pLast = 7) →
          ∀ p' (k : Nat), c.history[k]? ≠ some (Occurrence.issued (prodAgent G r ch p') (a2aFlagSetEm G persist r ch p'))))
  prodMilestones : ∀ r ch p,
    (1 ≤ ps r ch p → ∃ i : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ps r ch p = 0 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ∀ i j : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) →
      c.history[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) → i = j) ∧
    (2 ≤ ps r ch p → ∃ i : Nat, c.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p))) ∧
    (ps r ch p < 2 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p))) ∧
    (∀ i j : Nat, c.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)) →
      c.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)) → i = j) ∧
    (ps r ch p ≠ 7 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch))) ∧
    (∀ i j : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) →
      c.history[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) → i = j)
  barState : ∀ r,
    let th := a2aBarThresh G
    let doneCount := (Finset.univ.filter fun pid : Fin G.numA2ACtas => th ≤ as r pid).card
    (doneCount < G.numA2ACtas ∧
      (∀ pid, as r pid < th ∨ th + 2 ≤ as r pid) ∧
      c.mem.cell (a2aBarCntAddr G r) = .of .nat doneCount ∧
      c.mem.cell (a2aBarFlagAddr G r) = .of .nat 0 ∧
      (∀ pid (k : Nat), c.history[k]? ≠ some (Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid)))) ∨
    (doneCount = G.numA2ACtas ∧
      ∃ pidLast : Fin G.numA2ACtas,
        (∀ pid, pid ≠ pidLast → th + 2 ≤ as r pid) ∧
        c.mem.cell (a2aBarCntAddr G r) = .of .nat G.numA2ACtas ∧
        (∃ iLast : Nat, c.history[iLast]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarAddEm G r pidLast)) ∧
          ∀ pid', ∃ j : Nat, j ≤ iLast ∧ c.history[j]? = some (Occurrence.issued (a2aAgent G r pid') (a2aBarAddEm G r pid'))) ∧
        ((as r pidLast < th + 2 ∧
          c.mem.cell (a2aBarFlagAddr G r) = .of .nat 0 ∧
          ∀ pid (k : Nat), c.history[k]? ≠ some (Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid))) ∨
         (th + 2 ≤ as r pidLast ∧
          c.mem.cell (a2aBarFlagAddr G r) = .of .nat 1 ∧
          ∃ iBar : Nat, c.history[iBar]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarSetEm G r pidLast)) ∧
            ∀ pid (k : Nat), c.history[k]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid)) → k = iBar)))
  k11State : ∀ dst src : Fin G.numRanks,
    let setDone := a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as src ⟨0, G.hA2ACtas⟩
    let clrDone := a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as dst ⟨0, G.hA2ACtas⟩
    (clrDone → setDone) ∧
    c.mem.cell (G.k11Addr dst src) = .of .nat (if setDone ∧ ¬ clrDone then 1 else 0) ∧
    (setDone →
      ∃ iSet : Nat, c.history[iSet]? = some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst)) ∧
        (∀ (k : Nat), c.history[k]? = some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst)) → k = iSet) ∧
        (¬ clrDone → ∀ (k : Nat) (y : Occurrence), iSet < k → c.history[k]? = some y → y.extendsRelease (.word (G.k11Addr dst src)))) ∧
    (¬ setDone → ∀ (k : Nat), c.history[k]? ≠ some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst))) ∧
    (clrDone → ∃ iClr : Nat, c.history[iClr]? = some (Occurrence.issued (a2aAgent G dst ⟨0, G.hA2ACtas⟩) (k11ClrHead G dst ⟨0, G.hA2ACtas⟩ src)))
  a2aMilestones : ∀ r pid,
    (∀ ch : Fin G.nChunks,
      (2 * ch.val + 2 ≤ as r pid → ∃ i : Nat, c.history[i]? = some (Occurrence.issued (a2aAgent G r pid) (a2aWaitFlagEm G r pid ch))) ∧
      (2 * ch.val + 3 ≤ as r pid → ∃ i : Nat, c.history[i]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch))) ∧
      ((a2aScatterWriteSet G r pid ch).Nonempty → as r pid < 2 * ch.val + 3 →
        ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch))) ∧
      ((a2aScatterWriteSet G r pid ch).Nonempty → ∀ i j : Nat,
        c.history[i]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch)) →
        c.history[j]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch)) → i = j)) ∧
    (a2aBarThresh G ≤ as r pid → ∃ i : Nat, c.history[i]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid))) ∧
    (as r pid < a2aBarThresh G → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid))) ∧
    (∀ i j : Nat, c.history[i]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid)) →
      c.history[j]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid)) → i = j)
  zeroMilestones : ∀ r,
    (a2aBarThresh G + 4 ≤ as r ⟨0, G.hA2ACtas⟩ →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩))) ∧
    (as r ⟨0, G.hA2ACtas⟩ < a2aEndStage G →
      ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r))) ∧
    (∀ i j : Nat,
      c.history[i]? = some (Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r)) →
      c.history[j]? = some (Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r)) → i = j)
  histClass : ∀ (i : Nat) x, c.history[i]? = some x → A2AHistEntry G persist c.history i x
  gemmVal : ∀ r seg t slot ch cl,
    1 ≤ ps r ch (G.prodOwnerCta seg t slot cl) →
    c.mem.cell (G.gemmAddr r seg t slot ch cl) = .of .fp16 (some (vals r seg t slot ch cl))
  symmVal : ∀ r pid ch peer t cl,
    G.a2aOwnerCta peer t cl = pid →
    2 * ch.val + 3 ≤ as r pid →
    c.mem.cell (G.symmBufAddr peer r t ch cl) =
      .of .fp16 (some (∑ slot : Fin G.topk, vals r peer t slot ch cl))
  outVal : ∀ r t ch cl,
    a2aEndStage G ≤ as r ⟨0, G.hA2ACtas⟩ →
    c.mem.cell (G.outAddr r t ch cl) =
      .of .fp16 (some (∑ q : Fin G.numRanks, ∑ slot : Fin G.topk, vals q r t slot ch cl))
  frame : ∀ p, ¬ IsA2AGeomCell G p → c.mem.cell p = s₀.cell p

def A2AInv (G : D4Geom) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (c : Config (A2APC G)) : Prop :=
  ∃ ps as, A2AInvAt G persist vals s₀ c ps as

theorem a2aInv_init (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    A2AInv G persist vals s₀ ((a2aLaunch G persist reach w vals).initial s₀) := by
  refine ⟨fun _ _ _ => 0, fun _ _ => 0, {
    noPending := rfl
    otherNone := fun a hnone => by simp [Launch.initial, a2aLaunch, hnone]
    psBound := fun _ _ _ => by omega
    asBound := fun _ _ => by omega
    nonZeroNoK11 := fun _ _ _ => Or.inl (by omega)
    zeroNoDone := fun _ => by unfold a2aDoneStage a2aHostSumStage a2aBarThresh; omega
    prodPC := fun r ch p => by
      show (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc (A2AWho.prod r ch p).agent = _
      simp [Launch.initial, a2aLaunch, a2aWho?_agent, a2aProdCursorAt]
    a2aPC := fun r pid => by
      show (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc (A2AWho.a2a r pid).agent = _
      simp [Launch.initial, a2aLaunch, a2aWho?_agent, a2aCursorAt]
    prodState := fun r ch => by
      left
      refine ⟨by simp; exact G.hProd, fun _ => Or.inl rfl, by simpa using hclr.1 r ch, hclr.2.1 r ch,
        fun _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h⟩
    prodMilestones := fun _ _ _ =>
      ⟨fun h => by omega, fun _ _ _ h => by simp [Launch.initial] at h,
       fun _ _ _ h => by simp [Launch.initial] at h, fun h => by omega,
       fun _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h,
       fun _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h⟩
    barState := fun r => by
      left
      have hth : 0 < a2aBarThresh G := by unfold a2aBarThresh; omega
      refine ⟨by simp [show ¬ a2aBarThresh G ≤ 0 by omega]; exact G.hA2ACtas, fun _ => Or.inl hth,
        by simpa [show ¬ a2aBarThresh G ≤ 0 by omega] using hclr.2.2.1 r, hclr.2.2.2.1 r,
        fun _ _ h => by simp [Launch.initial] at h⟩
    k11State := fun dst src => by
      have hns : ¬ a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ 0 := by omega
      have hnc : ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ 0 := by omega
      refine ⟨fun h => (hnc h).elim, by simpa [hns] using hclr.2.2.2.2 dst src,
        fun h => (hns h).elim, fun _ _ h => by simp [Launch.initial] at h, fun h => (hnc h).elim⟩
    a2aMilestones := fun _ _ =>
      ⟨fun _ => ⟨fun h => by omega, fun h => by omega, fun _ _ _ h => by simp [Launch.initial] at h,
         fun _ _ _ h => by simp [Launch.initial] at h⟩,
       fun h => by unfold a2aBarThresh at h; omega,
       fun _ _ h => by simp [Launch.initial] at h,
       fun _ _ h => by simp [Launch.initial] at h⟩
    zeroMilestones := fun _ =>
      ⟨fun h => by omega, fun _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h⟩
    histClass := fun _ _ h => by simp [Launch.initial] at h
    gemmVal := fun _ _ _ _ _ _ h => by omega
    symmVal := fun _ _ _ _ _ _ _ h => by omega
    outVal := fun _ _ _ _ h => by unfold a2aEndStage a2aHostSumStage a2aBarThresh at h; omega
    frame := fun _ _ => rfl }⟩

end

#axiomsClean a2aGeom_sound

end VeriTile.Bench.MoeReduceRS.OtherGeomA2A

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_sound ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2APC,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch]
