import VeriTile.TileLang
import VeriTile.Dist.Explore.Exhaustive

/-! #288. A two-rank allgather followed by two 1×2 by 2×1 products per rank. -/
namespace VeriTile.Bench.TileScale.GroupGemm
open VeriTile.TileLang

def groupGemm : Program := tilescale {
  def allgather_group_gemm(): {
    @T.prim_func def main(X: T.Tensor((2,), "int32"), G: T.Tensor((2, 2), "int32"), Ready: T.Tensor((2,), "int32"), W: T.Tensor((2, 2), "int32"), Y: T.Tensor((2,), "int32")): {
      with T.Kernel(1, threads=32) as bid: {
        rank = T.get_rank();
        tid = T.get_thread_binding();
        T.put_block(T.address_of(X[0]), T.address_of(G[rank, 0]), 2, dst_pe=-1);
        T.put_block(T.address_of(X[0]), T.address_of(G[rank, 0]), 2, dst_pe=1 - rank);
        T.sync_threads();
        if tid == 0: {
          T.st(Ready[rank], 1, scope="sys", sem="release", dst_pe=1 - rank);
          T.wait_eq(Ready[1 - rank], 1, scope="sys", semantics="acquire")
        };
        T.sync_threads();
        for expert in T.Parallel(2): {
          token = 1 - expert;
          Y[token] = G[token, 0] * W[expert, 0] + G[token, 1] * W[expert, 1]
        }
      }
    };
    return main
  }
}

#guard groupGemm.noncoherentLoadsAccepted

/-! Hand transcription at CTA boundaries. Each put copies two plain cells.
    The release and acquire stay separate executable events. -/
open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)

private def cells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

private def actor (r : Nat) : Agent := .cta ⟨r,[0]⟩
private def atRank (r : Nat) (name : String) (i : Nat) : Addr := ⟨.global r,name,i⟩
private def pair (r : Nat) (name : String) (i := 0) := [atRank r name i, atRank r name (i+1)]

inductive Phase where
  | gather | acquire | multiply

private def reads (r : Nat) : Phase → List Addr
  | .acquire => []
  | .gather => pair r "X"
  | .multiply => pair r "G" ++ pair r "G" 2 ++ pair r "W" ++ pair r "W" 2

private def writes (r : Nat) : Phase → List Addr
  | .acquire => []
  | .gather => pair r "G" (2*r) ++ pair (1-r) "G" (2*r)
  | .multiply => pair r "Y"

private def segment (a : Agent) (pc : Phase) (swapExperts : Bool) : Segment :=
  let r := a.rankOf
  { agent := a
    reads := fun _ => {p | p ∈ reads r pc}
    writes := fun _ => {p | p ∈ writes r pc}
    run := fun s => do
      let fetch := fun name i => (s.cell (atRank r name i)).readAs .nat
      match pc with
      | .acquire => return s
      | .gather =>
        let x := s.cell (atRank r "X" 0)
        let y := s.cell (atRank r "X" 1)
        return ((writes r pc).zip [x,y,x,y]).foldl (fun t kv => t.putCell kv.1 kv.2) s
      | .multiply =>
        let dot := fun (t : Nat) => do
          let e := if swapExperts then t else 1-t
          return (← fetch "G" (2*t)) * (← fetch "W" (2*e)) +
            (← fetch "G" (2*t+1)) * (← fetch "W" (2*e+1))
        let z ← dot 0
        let w ← dot 1
        return (s.putCell (atRank r "Y" 0) (.of .nat z)).putCell (atRank r "Y" 1) (.of .nat w) }

def launch (waitPeer swapExperts : Bool) : Launch Phase where
  program a :=
    let r := a.rankOf
    let send : Emission := ⟨a, .access .store (atRank (1-r) "Ready" r) (.atomic .sys .release),
      .store (.of .nat 1)⟩
    let recv : Emission := ⟨a, .wait (.word (atRank r "Ready" (1-r))) .eq 1
      (.atomic .sys .acquire), .noValue⟩
    { segment := fun pc => segment a pc swapExperts
      next := fun pc _ => match pc with
        | .gather => .emitGroup send [] fun _ => if waitPeer then .acquire else .multiply
        | .acquire => .emitGroup recv [] fun _ => .multiply
        | .multiply => .finish }
  start a := if a ∈ [actor 0,actor 1] then some .gather else none
  cells := cells
  symm name := name == "G" || name == "Ready"
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none

def executable (waitPeer swapExperts : Bool) : Explorable (launch waitPeer swapExperts) where
  agents := [actor 0, actor 1]
  starts a h := by simpa [launch] using h
  footprint a pc _ := reads a.rankOf pc ++ writes a.rankOf pc
  footprint_iff a pc _ p := by simp [launch, segment]

def initial : DistState where
  numRanks := 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell p :=
    let r := if p.space == .global 0 then 0 else 1
    let xs := if r == 0 then [1,2] else [3,4]
    let ws := if r == 0 then [2,1,3,2] else [1,4,2,5]
    .of .nat (if p.region == "X" then xs.getD p.offset 0
      else if p.region == "W" then ws.getD p.offset 0 else 0)

def runFixture (waitPeer := true) (swapExperts := false) :=
  explore (executable waitPeer swapExperts) initial
    [("y00",atRank 0 "Y" 0),("y01",atRank 0 "Y" 1),
     ("y10",atRank 1 "Y" 0),("y11",atRank 1 "Y" 1),
     ("ready0",atRank 0 "Ready" 1),("ready1",atRank 1 "Ready" 0)] 12 false

def expected : Observation :=
  [("y00",some 7),("y01",some 10),("y10",some 12),("y11",some 19),
   ("ready0",some 1),("ready1",some 1)]

#guard Id.run do
  let r := runFixture true false
  return !r.truncated && r.deadlocks.isEmpty && r.schedules > 1 && r.finals == [expected]
#guard (runFixture false false).finals.any (· != expected)
#guard (runFixture true true).finals.any (· != expected)

end VeriTile.Bench.TileScale.GroupGemm
