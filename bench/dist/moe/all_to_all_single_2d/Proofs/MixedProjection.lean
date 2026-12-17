import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAcquire
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedOrdinary
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedDelivery
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedInitial

/-! #1472. An arbitrary staging interleaving projects to the
distributed receiver execution from already staged inputs. The two
histories use their own initiation tickets. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem project (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f) :
    ∃ ys g, Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) ys g ∧
      Rel p (Grid.launch p sms w) f g := by
  let base := Grid.launch p sms w
  let x := Combined.launch p rows cols base
  let y := plug p rows cols base
  let start := y.initial (Staging.ready p init)
  have go {u z : Config PC} {xs} (path : Run x u xs z) :
      ∀ {g cs}, Run y start cs g → Rel p base u g →
        ∃ ys v, Run y start ys v ∧ Rel p base z v := by
    induction path with
    | nil => exact fun reach rel => ⟨_,_,reach,rel⟩
    | @cons u v z c xs mv _ ih =>
      intro g cs reach rel
      cases c with
      | delivery i =>
        obtain ⟨j,h,one,next⟩ := deliver safe reach rel mv
        exact ih (chain reach (.cons one (.nil _))) next
      | agent a =>
        rcases rel.pc a with ⟨nc,eq,ready⟩ | ⟨s,i,q,rfl,hs,matched,hold⟩ | ⟨r,rfl,_⟩
        · obtain ⟨h,one,next⟩ := ordinary safe reach rel nc eq ready mv
          exact ih (chain reach (.cons one (.nil _))) next
        · exact ih reach (early_step rel hs matched hold mv)
        · exact ih reach (copy r rel mv)
  exact go run (.nil _) (initial fresh)

theorem transfer_output {m n : DistState} (same : Same m n) (ok : Output p init n) :
    Output p init m := by
  have recv (d : Fin p.W) (i : Nat) :
      m.cell (recvAddr d i) = n.cell (recvAddr d i) := same _ (by simp [recvAddr]) (by simp [recvAddr])
  have out (d : Fin p.W) (i : Nat) :
      m.cell (outAddr d i) = n.cell (outAddr d i) := same _ (by simp [outAddr]) (by simp [outAddr])
  refine ⟨?_,?_,fun s d i h j => (out _ _).trans (ok.copied s d i h j),
    fun s d i h j => (recv _ _).trans (ok.slot s d i h j),
    fun d i h => (out _ _).trans (ok.frame d i h)⟩
  · intro s d i h j
    exact (congrArg (fun a : MemCell => (a.readAs .bf16).join.getD 0)
      (out d ((p.recvOffset d s + i) * p.H + j.val))).trans (ok.compact s d i h j)
  · intro s d i h j
    exact (congrArg (fun a : MemCell => (a.readAs .bf16).join.getD 0)
      (recv d ((s.val * p.M + i) * p.H + j.val))).trans (ok.slotted s d i h j)


#axiomsClean project
/--
info: Trust assumptions used by project:
  none
-/
#guard_msgs in
#print_trust_assumptions project

#axiomsClean transfer_output
/--
info: Trust assumptions used by transfer_output:
  none
-/
#guard_msgs in
#print_trust_assumptions transfer_output

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
