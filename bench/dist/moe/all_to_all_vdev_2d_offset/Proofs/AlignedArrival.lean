import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow

/-! D2 (#1530). The first CTA barrier in the one-batch aligned scan.
The normal row tail and the continuation after a partial-sum store
produce the same arrival cut. Neither cut asserts a machine step. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedArrival
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanExec AlignedEntry AlignedLoad AlignedRow
open AlignedExec (Storage)
open private visitWork visitNodes visitNode visitSite lowerSite lowerExtra
  from VeriTile.Dist.Frontend.TritonDist.Segments

def arrival (cta : Cta) : SiteGroup :=
  { head := .mk (.bump ⟨.phase cta 0, .add, 1, .atomic .cta .release⟩) none
    tail := [], readLane := none }

def pending (cta : Cta) : SiteGroup :=
  { head := .mk (.wait (.phase cta 0) .ge 1024 (.atomic .cta .acquire)) none
    tail := [], readLane := none }

/-- The first wait precedes the untouched phase-two code and outer tails. -/
def nextPC (cta : Cta) (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : Cursor :=
  { AlignedPartial.pc with
    ctaPhase := 1
    work := .emit (pending cta) :: .code (afterRow b loc psum A st).tail ::
      (bodyWork b loc psum A st).tail }

variable {cta : Cta} {n t : Nat} {o : WarpPremiseOracle}

private theorem lower (ht : t < 1024) (id : Nat) (st : Storage) (s : BlockState) :
    lowerSite (args cta n o t) AlignedPartial.pc s (mkSyncSite id st) =
      some ({ AlignedPartial.pc with ctaPhase := 1 }, [.emit (arrival cta), .emit (pending cta)]) := by
  simp [lowerSite, lowerExtra, mkSyncSite, args, AlignedPartial.pc, bodyPC,
    LanguageExtra.Call.lower, LanguageExtra.Barrier.events, ht, arrival, pending]
  exact ⟨rfl, rfl⟩

/-- The lane which does not store keeps its entire prefix at the cut. -/
theorem visit (ht : t < 1024) (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage)
    (out : Prefix) :
    visitWork (args cta n o t) (tailWork b loc psum A st) out AlignedPartial.pc =
      some ⟨out, some (arrival cta, nextPC cta b loc psum A st)⟩ := by
  let id := (scanLayout b).siteBase + 19 + 11
  have split : afterRow b loc psum A st =
      .site (mkSyncSite id st) :: (afterRow b loc psum A st).tail := rfl
  have cut := lower (cta := cta) (n := n) (o := o) ht id st out.state
  unfold tailWork
  rw [split]
  simp [visitWork, visitNodes, visitNode, visitSite, cut, nextPC]

/-- Both nested branches at the partial-sum store have empty remainders. -/
theorem visit_store (ht : t < 1024) (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage)
    (out : Prefix) :
    visitWork (args cta n o t) ([Work.code [], .code []] ++ tailWork b loc psum A st) out
        AlignedPartial.pc = some ⟨out, some (arrival cta, nextPC cta b loc psum A st)⟩ := by
  simp [visitWork, visitNodes, visit ht]

/-- Preparing the cursor returned from the store starts a fresh prefix
and reaches the same arrival. The store has no register result. -/
theorem after_store (rank : cta.rank < n) (ht : t < 1024) (b : Bool)
    (loc psum : RegionName) (A : Nat) (st : Storage) (o : WarpPremiseOracle)
    (q : Addr) (v : Int) (vs : List (Option MemCell)) (s : BlockState) :
    ({ AlignedPartial.pc with work := [Work.code [], .code []] ++ tailWork b loc psum A st }.resume
      (storeSiteGroup (AlignedPartial.storeId b) q v) vs).prepare (args cta n o t) s =
      some ⟨⟨s, []⟩, some (arrival cta, nextPC cta b loc psum A st)⟩ := by
  let rest := { AlignedPartial.pc with work := [Work.code [], .code []] ++ tailWork b loc psum A st }
  change rest.prepare (args cta n o t) s = _
  have enter : rest.enter s = some s := rfl
  simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, rank, ht, enter]
  exact visit_store (cta := cta) (n := n) (o := o) ht b loc psum A st ⟨s, []⟩

#axiomsClean lower
/--
info: Trust assumptions used by lower:
  none
-/
#guard_msgs in
#print_trust_assumptions lower

#axiomsClean visit
/--
info: Trust assumptions used by visit:
  none
-/
#guard_msgs in
#print_trust_assumptions visit

#axiomsClean visit_store
/--
info: Trust assumptions used by visit_store:
  none
-/
#guard_msgs in
#print_trust_assumptions visit_store

#axiomsClean after_store
/--
info: Trust assumptions used by after_store:
  none
-/
#guard_msgs in
#print_trust_assumptions after_store

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedArrival
