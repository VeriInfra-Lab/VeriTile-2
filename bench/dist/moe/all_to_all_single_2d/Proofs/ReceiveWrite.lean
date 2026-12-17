import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveData
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveDest

/-! #1472. Execute one whole compiled CTA tile. The same live lanes
select the BF16 load and the store. The statement also frames memory
outside the selected rectangle and preserves the loop registers. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

def store (H rows cols : Nat) : Stmt :=
  .store .bf16 [rows,cols] (.region (Region.cast ("output" : RegionName)) (destOp H rows cols))
    (.ref .bf16 [rows,cols] "data") (.mask (maskOp rows cols))

theorem compiled_tile (p : Params) (d : Fin p.W) (rows cols : Nat) :
    tileBody p d rows cols = [assignBid,
      .assign .bf16 [rows,cols] "data" (dataOp p.M p.H rows cols),store p.H rows cols] := rfl

variable {p : Params} {d s : Fin p.W} {rows cols k : Nat} {st : BlockState}

private theorem commit (b : Bounds p d s rows cols k) (r : Ready p d s rows cols st)
    (bid : st.regs .int [] "bid" = some (Tile.scalar (k : Int)))
    (v : Tile .bf16 [rows,cols]) (reg : st.regs .bf16 [rows,cols] "data" = some v) :
    stepStmt (store p.H rows cols) st =
      some ((TileShape.allIndices [rows,cols]).foldl
        (writeAt p.H (p.count s d) (p.recvOffset d s) k v) st) := by
  unfold store
  rw [stepStmt]
  have val : evalOp (.ref .bf16 [rows,cols] "data") st = some v := by rw [evalOp,reg]
  simp only [val,mask_value r bid b.pos b.extent,dest_value r bid b.width b.dst,
    bind,Option.bind_some,Option.map_some,decide_eq_true_eq]
  rfl

theorem tile (b : Bounds p d s rows cols k) (r : Ready p d s rows cols st) :
    ∃ out, stepStmts (tileBody p d rows cols)
      (st.setReg "vt_range_index0" .int [] (Tile.scalar (k : Int))) = some out ∧
      Ready p d s rows cols out ∧
      Copies p.H (s.val * p.M) (p.recvOffset d s) (k*rows)
        (min (p.count s d) ((k+1)*rows)) st out := by
  obtain ⟨mid,v,run,mem,r',bid,reg,read⟩ := data b r
  obtain ⟨same,effect⟩ := scatter (dst := p.recvOffset d s) v st mid b.wide read mem
  refine ⟨_,?_,?_,effect⟩
  · rw [compiled_tile,show [assignBid,_,_] =
        [assignBid,.assign .bf16 [rows,cols] "data" (dataOp p.M p.H rows cols)] ++
          [store p.H rows cols] from rfl,
      stepStmts.append_some run,stepStmts.cons_some (commit b r' bid v reg),stepStmts.nil]
  · constructor <;> rw [same]
    · exact r'.pid
    · exact r'.nr
    · exact r'.base
    · exact r'.mask
    · exact r'.row
    · exact r'.col

#axiomsClean compiled_tile
/--
info: Trust assumptions used by compiled_tile:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_tile

#axiomsClean commit
/--
info: Trust assumptions used by commit:
  none
-/
#guard_msgs in
#print_trust_assumptions commit

#axiomsClean tile
/--
info: Trust assumptions used by tile:
  none
-/
#guard_msgs in
#print_trust_assumptions tile

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
