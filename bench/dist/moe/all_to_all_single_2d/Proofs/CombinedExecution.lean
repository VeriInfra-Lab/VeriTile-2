import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedEntry
import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedOutput
import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedReflect

/-! #1472. After the rank-serial staging cut, all receiver schedules
are allowed. No statement here assumes that every execution visits this cut. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem continuations (pos : 0 < sms) (cap : p.FitsCapacity) (width : 0 < p.H)
    (safe : ∀ d s, Shape p d s rows cols) (mid : FreshMidMarkers p.W init)
    {rs : List (Fin p.W)} (all : ∀ r, r ∈ rs)
    (run : Run (launch p rows cols (Grid.launch p sms w))
      (cut p sms rows cols w init rs) cs f) :
    (∀ i, Choice.delivery i ∈ cs → (entryHistory p sms rs).length ≤ i) ∧
    (∃ ys g, Run (launch p rows cols (Grid.launch p sms w)) f ys g ∧ Complete g) ∧
    (Complete f → Output p init f.mem) := by
  have pre := prefix_markers p sms rs
  unfold cut at run
  obtain ⟨zs,u,path,rfl,rfl⟩ := Combined.suffix_back safe pre (.nil _) run
  refine ⟨fun _ mem => ticket_lower mem,?_,fun done =>
    result (f := u) all cap width pos safe mid path (complete_back done)⟩
  obtain ⟨xs,z,rest,done⟩ := Shadow.progress cap safe (middle p w rs init mid) zs u path
  exact ⟨_,_,Combined.suffix_shift safe pre path rest,complete_shift _ done⟩

/-- One history from the unstaged input, with execution of D1:177,
the release/acquire fan-out, and all distributed receive CTAs. Every
continuation from this cut extends to completion. -/
theorem execute (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (active : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let l := launch p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    let u := cut p sms rows cols w m rs
    Run l (l.initial m) (setup sms rs) u ∧
      (∃ ys g, Run l u ys g ∧ Run l (l.initial m) (setup sms rs ++ ys) g ∧
        Complete g ∧ Output p m g.mem) ∧
      ∀ xs f, Run l u xs f →
        (∀ i, Choice.delivery i ∈ xs → (entryHistory p sms rs).length ≤ i) ∧
        (∃ ys g, Run l f ys g ∧ Complete g) ∧
        (Complete f → Output p m f.mem) := by
  rw [Sender.launch_all p sms w active small fit]
  have start := (entry_run p sms rows cols w active m fresh rs nd all).1
  have safe := shapes pos width wide small cap limit
  have ext := fun xs z => @continuations p rows cols sms w m xs z active cap width safe mid rs all
  obtain ⟨ys,g,tail,done⟩ := (ext _ _ (.nil _)).2.1
  exact ⟨start,⟨ys,g,tail,run_then start tail,done,(ext _ _ tail).2.2 done⟩,ext⟩


#axiomsClean continuations
/--
info: Trust assumptions used by continuations:
  none
-/
#guard_msgs in
#print_trust_assumptions continuations

#axiomsClean execute
/--
info: Trust assumptions used by execute:
  none
-/
#guard_msgs in
#print_trust_assumptions execute

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
