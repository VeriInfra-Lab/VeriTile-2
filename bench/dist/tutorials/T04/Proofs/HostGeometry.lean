import bench.dist.tutorials.T04.Proofs.IssuerQuiet
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

/-! First host round of the BF16 route on two ranks, one nonempty row per
peer. Use the fixed 16×128 CTA tile, 128-wide physical rows and `act_pos=0`.
The checked result relates the source to a pair of columns of an existing S4
witness. Its smaller `HIDDEN=2` and EQ2 are still that witness's parameters. -/
namespace VeriTile.Bench.T04.HostGeometry
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Repaired (args init)
open private firstCode flatRun oneIteration flatRun_eq oneIteration_eq sourceSeq from bench.dist.tutorials.T04.Proofs.RepairedSource
open private Prefix.run visitWork visitNodes visitNode Advance from VeriTile.Dist.Frontend.TritonDist.Segments
set_option maxRecDepth 100000
set_option maxHeartbeats 5500000

def sample (c r : Bool) := Repaired.sample c r Bool.true
def count (c : Bool) : Nat := if c then 3 else 2
noncomputable def entry (c r : Bool) := (init (sample c r)).setReg "call_count" .int [] (Tile.scalar (count c : Int))
def program (c : Bool) : IssuerQuiet.Program :=
  (if c then IssuerQuiet.all_to_all_combine_b1 else IssuerQuiet.all_to_all_dispatch_b1)
    "send" "src" "dst" "ss" "sd" "splits_src" "splits_dst" "flag" "sum" "recv"
    (if c then 1 else 0) 0 128 2 128 4 2 16 128
private def body (c _r : Bool) := (program c).withoutQuiet
private def code (c r : Bool) := firstCode (body c r)
private noncomputable def computed (c r : Bool) := flatRun oneIteration (code c r) (entry c r)
private noncomputable def tail (c r : Bool) (s : BlockState) :=
  visitWork (args (sample c r)) [.code ((body c r).nodes.drop 1)] ⟨s,code c r⟩
    { (body c r).start with work := [], returned := none }
private theorem first_cut (c r : Bool) (s : BlockState) (ok : computed c r = some s) :
    (body c r).start.prepare (args (sample c r)) (entry c r) = tail c r s := by
  have nodes : (body c r).nodes = .code (code c r) :: (body c r).nodes.drop 1 := by cases c <;> cases r <;> rfl'
  have simt : (body c r).start.wholeSimt = Bool.false := by cases c <;> cases r <;> rfl'
  have e : (body c r).start.enter (entry c r) = some (entry c r) := by cases c <;> cases r <;> rfl'
  have valid : ((args (sample c r)).agent.cta?.isSome && decide ((args (sample c r)).agent.rankOf < (args (sample c r)).numRanks)) = Bool.true := by cases c <;> cases r <;> rfl
  have clean : noAtomicStmts (code c r) = Bool.true := by cases c <;> cases r <;> rfl'
  have steps : stepStmts (code c r) (entry c r) = some s := by rw [←flatRun_eq oneIteration_eq]; exact ok
  have first : Prefix.run ⟨entry c r,[]⟩ (code c r) = some ⟨s,code c r⟩ := by simp [Prefix.run,clean,stepPrefixCode_eq,steps]
  unfold Cursor.prepare
  simp only [simt,Bool.not_false,Bool.true_or,Bool.and_true,e,valid,guard,ite_true,bind,pure,Option.bind_some]
  have work : (body c r).start.work = [.code (.code (code c r) :: (body c r).nodes.drop 1)] := congrArg (fun ns => [Work.code ns]) nodes
  conv => lhs; rw [work]
  simp only [visitWork,visitNodes,visitNode,first,bind,pure,Option.bind_some,tail,simt]


private theorem stage_ok (c r : Bool) : (computed c r).isSome := by cases c <;> cases r <;> rfl'
private noncomputable def staged (c r : Bool) := (computed c r).get (stage_ok c r)
noncomputable def visits (c r : Bool) := sourceSeq (args (sample c r)) (if c then 8 else 9)
  ((body c r).start.prepare (args (sample c r)) (entry c r))

private def adjustCount (c : Bool) (v : SiteEvent) : SiteEvent := match v with
  | .threadZero a (.bump ⟨p,.set,_,mode⟩) => .threadZero a (.bump ⟨p,.set,count c,mode⟩)
  | .threadZero a (.wait p .eq _ mode) => .threadZero a (.wait p .eq (count c) mode)
  | other => other

/-- Every event in the underlying two-barrier source cursor follows the same physical
route at HIDDEN=128, BM=16, BN=128 with its actual SET/EQ count, 2 or 3. -/
theorem source_round (c r : Bool) : visits c r =
    some ((Repaired.expected (sample c r)).map (adjustCount c)) := by
  unfold visits
  rw [first_cut _ _ (staged c r) (Option.some_get _).symm]
  cases c <;> cases r <;> rfl'

/-- Preserve rank, region, row and the selected column when transferring the
existing two-word BF16 witness to a host-aligned row of width 128. -/
def widen (p : Addr) : Addr := {p with offset := (p.offset / 2) * 128 + p.offset % 2}

/-- The real PE0/PID1 NBI uses the same first two columns as the small
scheduler witness. The physical widths and byte offsets differ. -/
theorem two_columns (c : Bool) (i : Fin 2) :
    ∃ t, (visits c Bool.false).bind (·[2]?) = some (.mk (.initiate t) none) ∧
      t.src[i.val]? = ((SignalBeforeDelivery.dataPut (!c)).src[i.val]?).map widen ∧
      t.dst[i.val]? = ((SignalBeforeDelivery.dataPut (!c)).dst[i.val]?).map widen ∧
      t.src.length = 128 ∧ t.dst.length = 128 := by
  rw [source_round]
  refine ⟨Repaired.dataPut (sample c Bool.false), ?_⟩
  cases c <;> fin_cases i <;> exact ⟨rfl,rfl,rfl,rfl,rfl⟩

/-- In the actual first combine call PE0/PID1 SETs PE1's flag word zero to
three. Its reciprocal, PE1/PID0, waits for that very word at EQ3. -/
theorem combine_signal_pair :
    ((visits Bool.true Bool.false).bind (·[6]?)).map SiteEvent.event = some
      (.bump ⟨.word ⟨.global 1,"flag",0⟩,.set,3,.shmem .release⟩) ∧
    ((visits Bool.true Bool.true).bind (·[7]?)).map SiteEvent.event =
      some (.wait (.word ⟨.global 1,"flag",0⟩) .eq 3 (.shmem .acquire)) := by
  rw [source_round,source_round]
  exact ⟨rfl,rfl⟩

/-- b1's full phase lies between the visited fence and CTA release barrier
also at the actual first-round host values. Roster membership does not
assert a scheduler run. -/
theorem quiet_cut (c r : Bool) :
    ∃ f, (visits c r >>= IssuerQuiet.lower (sample c r)) = some f ∧
       f.threadWaits = IssuerQuiet.participants (sample c r) ∧
       f.afterQuiet.getLast?.map SiteEvent.event = some
         (.wait (.word ⟨.global (Repaired.rank (sample c r)), "flag", Repaired.peer (sample c r)⟩)
           .eq (count c) (.shmem .acquire)) := by
  rw [source_round]
  cases c <;> cases r <;> exact ⟨_,rfl,rfl,rfl⟩

#axiomsClean quiet_cut

#axiomsClean source_round
#axiomsClean two_columns
#axiomsClean combine_signal_pair
#print_trust_assumptions two_columns
end VeriTile.Bench.T04.HostGeometry
