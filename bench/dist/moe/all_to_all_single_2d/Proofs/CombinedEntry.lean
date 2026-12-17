import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedRetire
import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedPrefix

/-! #1472. Bridge the actual schedule to the distributed receiver
entry. No pending packet or aggregate copy remains at this cut. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

def setup {W : Nat} (sms : Nat) (rs : List (Fin W)) : Schedule :=
  rs.flatMap (rankChoices sms) ++ exits rs

noncomputable def cut (p : Params) (sms rows cols : Nat) (w : CellWrites) (m : DistState)
    (rs : List (Fin p.W)) : Config PC :=
  resume (entryHistory p sms rs)
    ((plug p rows cols (Grid.launch p sms w)).initial (stagedMem p w rs m))

theorem entry_run (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (pos : 0 < sms) (m : DistState)
    (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let l := launch p rows cols (Grid.launch p sms w)
    Run l (l.initial m) (setup sms rs) (cut p sms rows cols w m rs) ∧
      ∃ g, Run l (l.initial m) (rs.flatMap (rankChoices sms)) g ∧
        g.history = rs.flatMap (rankHistory p sms) ∧ Run l g (exits rs) (cut p sms rows cols w m rs) := by
  intro l
  obtain ⟨g,left,hist,mem,pend,pc⟩ := sweep p sms rows cols w pos m fresh rs nd all
  have ready (r : Fin p.W) (_ : r ∈ rs) : g.pc (copyAgentOf r) = some (.ready .copyAcquire) := by
    rw [pc]
    simp only [decode_none (roleOf_copy r),Option.isSome_none,Bool.false_eq_true,if_false,
      Launch.initial,Grid.launch,Grid.withRoutes,Grid.start,roleOf_copy,launch_start_copy,Option.map_some]
  obtain ⟨z,right,hist',mem',pend',off,keep⟩ := retire (rows := rows) (cols := cols)
    (sms := sms) (w := w) rs nd ready
  let base := plug p rows cols (Grid.launch p sms w)
  have same : z.pc = (base.initial z.mem).pc := by
    funext a
    by_cases live : ∃ r : Fin p.W, a = copyAgentOf r
    · obtain ⟨r,rfl⟩ := live
      rw [off r (all r)]
      simp [base,Launch.initial,plug,decode_none (roleOf_copy r),roleOf_copy]
    rw [keep _ (fun r _ he => live ⟨r,he⟩),pc]
    simp only [base,Launch.initial,plug]
    cases h : decode p.W a with
    | some v => simp
    | none =>
      rcases roleOf_cases (W := p.W) a with ⟨r,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
      · simp [roleOf_send]
      · simp [roleOf_mid]
      · exact (live ⟨_,rfl⟩).elim
      · simp [roleOf_trail]
      · simp [hn]
  have eq : cut p sms rows cols w m rs = z := by
    unfold cut
    rw [← mem,← mem']
    exact resumed_entry (hist'.trans (by rw [hist];rfl)) (pend'.trans pend) same
  rw [eq]
  exact ⟨run_then left right,g,left,hist,right⟩


#axiomsClean entry_run
/--
info: Trust assumptions used by entry_run:
  none
-/
#guard_msgs in
#print_trust_assumptions entry_run

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
