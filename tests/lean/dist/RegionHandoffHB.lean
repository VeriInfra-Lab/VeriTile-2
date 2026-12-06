import VeriTile.Dist.Frontend.RegionHandoff
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

/-! A14 entry and exit ordering in the signed HB relation. These event histories
use one CTA and one of its threads. The two negative controls delete only the wait. -/
namespace VeriTile.Tests.RegionHandoffHB
open VeriTile.Dist VeriTile.Dist.Frontend.RegionHandoff

private def cta : Cta := ⟨0, [0]⟩
private def block : Agent := .cta cta
private def lane : Agent := .thread cta 0 0
private def payload : Addr := ⟨.global 0, "recv_buf", 0⟩
private def flag : Addr := ⟨.global 0, "cas_flag", 0⟩
private def issued (a : Agent) (e : Event) : Occurrence := .issued a ⟨a,e,.noValue⟩
private def loadBy (a : Agent) : Occurrence := .segment a {payload} ∅
private def prefixStore : Occurrence := .segment block ∅ {payload}
private def acquireCAS : Occurrence :=
  .issued lane ⟨lane,.access .update flag (.atomic .sys .acquire),.update id⟩

private theorem positive (l : Launch P) (src dst : Agent) (word : Addr) (first : Occurrence)
    -- `_clean` is unused since #838 (D4): writes before the release need not be add-only.
    (owner : first.program? = some src) (_clean : first.onlyAddsTo (.word word))
    (localScope : Scope.gpu.covers src dst) (threshold : Nat) :
    let bump := issued src (.bump ⟨.word word,.add,1,.atomic .gpu .release⟩)
    let wait := issued dst (.wait (.word word) .ge threshold (.atomic .gpu .acquire))
    HB l [first,bump,wait,loadBy dst] payload 0 3 := by
  dsimp only
  let bump := issued src (.bump ⟨.word word,.add,1,.atomic .gpu .release⟩)
  let wait := issued dst (.wait (.word word) .ge threshold (.atomic .gpu .acquire))
  let h : History := [first,bump,wait,loadBy dst]
  have before : HB l h payload 0 1 :=
    .single ⟨_,_,rfl,rfl,by decide,.inl ⟨src,owner,rfl⟩⟩
  have cross : CountingEdge l h payload 1 2 := by
    -- #838 (D4): only occurrences strictly between the bump (1) and the wait (2) must be add-only.
    exact ⟨src,_,dst,.word word,1,.atomic .gpu .release,.ge,threshold,.atomic .gpu .acquire,
      by decide,rfl,rfl,rfl,Or.inl rfl,nofun,fun _ _ _ _ _ => by omega,rfl,rfl,localScope,localScope⟩
  have afterEdge : DirectHB l h payload 2 3 :=
    ⟨_,_,rfl,rfl,by decide,.inl ⟨dst,rfl,rfl⟩⟩
  exact (before.trans cross.hb).tail afterEdge

/-- The only direct edge into an ordinary segment is program order. -/
private theorem previous {l : Launch P} {h : History} {p i j a reads writes}
    (target : h[j]? = some (.segment a reads writes))
    (edge : DirectHB l h p i j) : ∃ x, h[i]? = some x ∧ x.program? = some a := by
  obtain ⟨x,y,hx,hy,_,cases⟩ := edge
  have e := Option.some.inj (hy.symm.trans target)
  subst y
  rcases cases with po | round | delivered | sync | count | m6 | quiet
  · obtain ⟨_,mx,my⟩ := po
    cases Option.some.inj my
    exact ⟨x,hx,mx⟩
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
    simp [target,Occurrence.event?] at dst
  · obtain ⟨_,_,_,bad⟩ := delivered
    cases bad
  · obtain ⟨_,_,_,_,_,bad,_⟩ := sync
    cases bad
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ := count
    simp [target,Occurrence.event?] at bad
  · obtain ⟨_, edge⟩ := m6.round
    obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
    simp [target,Occurrence.event?] at dst
  · obtain ⟨_, _, _, _, dst, -, -⟩ := quiet.target
    simp [target,Occurrence.event?] at dst

private theorem deleted (l : Launch P) {src dst : Agent} (different : src ≠ dst)
    (first : Occurrence) (owner : first.program? = some src) (release : Event) :
    ¬ HB l [first,issued src release,loadBy dst] payload 0 2 := by
  intro edge
  let h : History := [first,issued src release,loadBy dst]
  have impossible (i : Nat) (lt : i < 2) (last : DirectHB l h payload i 2) : False := by
    obtain ⟨x,hx,prog⟩ := previous (show h[2]? = some (.segment dst {payload} ∅) from rfl) last
    interval_cases i
    · change some first = some x at hx
      cases hx
      exact different (Option.some.inj (owner.symm.trans prog))
    · change some (issued src release) = some x at hx
      cases hx
      exact different (Option.some.inj prog)
  cases edge with
  | single last => exact impossible 0 (by decide) last
  | tail earlier last => exact impossible _ (HB.lt (.single last)) last

theorem entryOrders (l : Launch P) :
    HB l [prefixStore,issued block (ctaEntry perCta cta),issued lane (threadEntry perCta cta 1),
      loadBy lane] payload 0 3 := by
  apply positive l block lane (perCta.entry cta) prefixStore rfl _ (by decide) 1
  simp [prefixStore, Occurrence.onlyAddsTo, perCta, payload]

theorem exitOrders (l : Launch P) :
    HB l [acquireCAS,issued lane (threadExit perCta cta),issued block (ctaExit perCta cta 1 1),
      loadBy block] payload 0 3 := by
  apply positive l lane block (perCta.exit cta) acquireCAS rfl _ (by decide) 1
  simp [acquireCAS, Occurrence.onlyAddsTo, Event.onlyAddsTo, perCta, flag]

theorem missingEntry (l : Launch P) :
    ¬ HB l [prefixStore,issued block (ctaEntry perCta cta),loadBy lane] payload 0 2 :=
  deleted l (src := block) (dst := lane) (by decide) prefixStore rfl _

theorem missingExit (l : Launch P) :
    ¬ HB l [acquireCAS,issued lane (threadExit perCta cta),loadBy block] payload 0 2 :=
  deleted l (src := lane) (dst := block) (by decide) acquireCAS rfl _

#axiomsClean entryOrders
#axiomsClean exitOrders
#axiomsClean missingEntry
#axiomsClean missingExit
end VeriTile.Tests.RegionHandoffHB
