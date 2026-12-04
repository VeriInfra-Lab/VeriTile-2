-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:143-250,546-569,607-625
-- Licence: MIT
-- Changes: transcribed to Lean; interpret the address and put sites of both repaired BF16 quotations on the host grid.
import bench.dist.tutorials.T04.Proofs.RepairedSource
import bench.dist.tutorials.T04.Proofs.HostLayout

namespace VeriTile.Bench.T04.RoutedLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

def actor {W : Nat} (sender peer : Fin W) : Agent := .cta ⟨sender.val,[peer.val]⟩

/-- Consecutive typed cells. The source shmem call gives a byte count. -/
def cells (pe : Nat) (region : RegionName) (base count : Nat) : List Addr :=
  (List.range count).map fun k => ⟨.global pe, region, base+k⟩

/-- Physical BF16 copy for one ordered (sender PE, destination PID) pair. -/
def dataTransfer (combine : Bool) (W M H bank start rows returnOffset : Nat)
    (sender peer : Fin W) : Transfer :=
  let src := if combine then (bank*W*M + peer.val*M)*H else start*H
  let dst := if combine then returnOffset*H else (bank*W*M + sender.val*M)*H
  ⟨cells sender.val "src" src (rows*H), cells peer.val "dst" dst (rows*H), Bool.true,
   some ⟨.delivered (actor sender peer),.add,1,.shmem .release⟩⟩

/-- Dispatch sends one i32 count per expert followed by the original row offset. -/
def headerTransfer (W experts bank : Nat) (sender peer : Fin W) : Transfer :=
  ⟨cells sender.val "splits_src" (peer.val*(experts+1)) (experts+1),
   cells peer.val "splits_dst" (bank*(W*experts+W)+sender.val*(experts+1)) (experts+1), Bool.true,
   some ⟨.delivered (actor sender peer),.add,1,.shmem .release⟩⟩

/-- The repaired BF16 quotation shared by every CTA in this launch. -/
def kernel (combine : Bool) (W e M H BM BN : Nat) : Body :=
  (if combine then all_to_all_combine_repaired else all_to_all_dispatch_repaired)
    "send" "src" "dst" "ss" "sd" "splits_src" "splits_dst" "flag" "sum" "recv"
    (if combine then 1 else 0) 0 128 W H M (W*e) BM BN

/-- The pinned host uses a one-dimensional grid of W programs on each PE. -/
def grid (W : Nat) : List (Fin W × Fin W) :=
  (List.finRange W).flatMap fun sender => (List.finRange W).map fun peer => (sender,peer)

theorem mem_grid {W : Nat} (s p : Fin W) : (s,p) ∈ grid W := by simp [grid]

private def codeAt (b : Body) (i : Nat) : List Stmt :=
  match b.nodes[i]? with | some (.code ss) => ss | _ => []

/-- Select the scalar assignments used by the put operands. Data staging and the
two barriers are separate obligations of a full source execution. -/
private def addressAssignments (ss : List Stmt) : List Stmt :=
  ss.filter fun st => match st with
    | .assign _ [] name _ => ["pid","exp_st","exp_ed","m_st","m_ed","num_rows_cur_block",
      "src_off","dst_off","data_src_ptr","data_dst_ptr","split_src_ptr","split_dst_ptr"].contains name
    | _ => Bool.false

private noncomputable def entry (W : Nat) (s p : Fin W) (bank : Nat)
    (prefixes returns : Nat → Nat) : BlockState :=
  let st : BlockState := { (default : BlockState) with
    pids := fun i => if i=0 then p.val else 0, numPids := fun i => if i=0 then W else 1
    mem := fun r i => if r.name = "sum" then .of .int (prefixes i) else
      if r.name = "recv" then .of .int (returns i) else .of .int 0 }
  (st.setReg "rank" .int [] (Tile.scalar s.val)).setReg "act_pos" .int [] (Tile.scalar bank)

private structure Operands where
  dst : RegionName × Nat
  src : RegionName × Nat
  bytes : Int
  pe : Nat

private noncomputable def sourceOperands (b : Body) (header : Bool) (st : BlockState) : Option Operands := do
  let argCode := codeAt b (if header then 4 else 2)
  let after ← stepStmts (addressAssignments (codeAt b 0) ++ argCode) st
  let reg := if header then "__triton_dist_site2_arg" else "__triton_dist_site1_arg"
  let dst ← after.regs .ptr [] (reg ++ "0")
  let src ← after.regs .ptr [] (reg ++ "1")
  let bytes ← if header then (after.regs .nat [] (reg ++ "2")).map (fun t => (t.data PUnit.unit : Int))
    else (after.regs .int [] (reg ++ "2")).map (·.data PUnit.unit)
  let pe ← after.regs .nat [] (reg ++ "3")
  return ⟨dst.data PUnit.unit,src.data PUnit.unit,bytes,pe.data PUnit.unit⟩

open private stepPrefixCode stepPrefixStmt from VeriTile.Dist.Frontend.TritonDist.Segments
set_option maxRecDepth 100000
set_option maxHeartbeats 4000000

private theorem dispatch_operands (W e M H BM BN bank : Nat) (s p : Fin W) (f g : Nat → Nat) :
    sourceOperands (kernel Bool.false W e M H BM BN) Bool.false (entry W s p bank f g) =
      some ⟨("dst",(bank*W*M+s.val*M)*H),("src",f (p.val*e)*H),
        ((f ((p.val+1)*e) : Int) - f (p.val*e))*H*2, p.val⟩ := by
  unfold sourceOperands
  simp only [← stepPrefixCode_eq, Bool.false_eq_true, if_false]
  have wp : 0 < W := Nat.zero_lt_of_lt p.isLt
  -- Expose the scalar IR list so the upstream step/eval equations rewrite it.
  conv in (addressAssignments _ ++ _) => change [_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _]
  simp only [stepPrefixCode, stepPrefixStmt, evalOp]
  change some ({dst := _, src := _, bytes := _, pe := _} : Operands) = _
  congr 1
  congr 1 <;> simp [Nat.mul_div_cancel_left _ wp,Nat.succ_mul]
  · change bank*W*M*H + s.val*M*H = (bank*W*M+s.val*M)*H
    exact (Nat.add_mul _ _ _).symm
  · rfl
  · rfl

private theorem combine_operands (W e M H BM BN bank : Nat) (s p : Fin W) (f g : Nat → Nat) :
    sourceOperands (kernel Bool.true W e M H BM BN) Bool.false (entry W s p bank f g) =
      some ⟨("dst",g p.val*H),("src",(bank*W*M+p.val*M)*H),
        ((f ((p.val+1)*e) : Int) - f (p.val*e))*H*2, p.val⟩ := by
  unfold sourceOperands
  simp only [← stepPrefixCode_eq, Bool.false_eq_true, if_false]
  have wp : 0 < W := Nat.zero_lt_of_lt p.isLt
  conv in (addressAssignments _ ++ _) => change [_, _, _, _, _, _, _, _, _, _, _, _, _, _]
  simp only [stepPrefixCode, stepPrefixStmt, evalOp]
  change some ({dst := _, src := _, bytes := _, pe := _} : Operands) = _
  congr 1
  congr 1 <;> simp [Nat.mul_div_cancel_left _ wp,Nat.succ_mul]
  · rfl
  · change bank*W*M*H + p.val*M*H = (bank*W*M+p.val*M)*H
    exact (Nat.add_mul _ _ _).symm
  · rfl

private theorem header_operands (W e M H BM BN bank : Nat) (s p : Fin W) (f g : Nat → Nat) :
    sourceOperands (kernel Bool.false W e M H BM BN) Bool.true (entry W s p bank f g) =
      some ⟨("splits_dst", bank*(W*e+W)+s.val*(e+1)),("splits_src",p.val*(e+1)),
        ((e+1)*4 : Nat),p.val⟩ := by
  unfold sourceOperands
  simp only [← stepPrefixCode_eq]
  have wp : 0 < W := Nat.zero_lt_of_lt p.isLt
  conv in (addressAssignments _ ++ _) => change [_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _]
  simp only [stepPrefixCode, stepPrefixStmt, evalOp]
  change some ({dst := _, src := _, bytes := _, pe := _} : Operands) = _
  congr 1
  congr 1 <;> simp [Nat.mul_div_cancel_left _ wp,Nat.succ_mul]
  all_goals first | rfl | (change (↑((e+1)*4) : Int) = _; push_cast; ring)

open private operandName from VeriTile.Dist.Frontend.TritonDist.Segments
open private lowerCopy localCell delivered isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem

private def symmetric (r : RegionName) := ["src","dst","splits_src","splits_dst"].contains r.name
private def byteWidth (r : RegionName) : Nat := if r.name = "src" || r.name = "dst" then 2 else 4

private def context {W : Nat} (s p : Fin W) (header : Bool) (v : Operands) : Shmem.Context :=
  let reg := if header then "__triton_dist_site2_arg" else "__triton_dist_site1_arg"
  { issuer := actor s p, peCount := W, symmetric := symmetric, collectiveReady := fun _ => Bool.true
    evalNat := fun tok => do
      let k ← operandName tok
      if k = reg ++ "3" then return v.pe
      guard (k = reg ++ "2" ∧ 0 ≤ v.bytes)
      return v.bytes.toNat
    evalByteRange := fun tok n => do
      let k ← operandName tok
      let (r, i) ← if k = reg ++ "0" then some v.dst else if k = reg ++ "1" then some v.src else none
      guard (n % byteWidth r = 0)
      return cells s.val r i (n / byteWidth r)
    evalSignalWord := fun _ => none, teamRound := none }

private def lowerAt {W : Nat} (s p : Fin W) (b : Body) (header : Bool) (v : Operands) : Option Transfer := do
  let .site site ← b.nodes[if header then 5 else 3]? | none
  let .shmem call := site.call | none
  let .transfer plan ← call.lower (context s p header v) | none
  guard (!plan.completesInCall)
  return plan.transfer

/-- Interpret the scalar address slice and the actual source put at its signed shmem entry. -/
noncomputable def issuedPut (combine header : Bool) (W e M H BM BN bank : Nat) (s p : Fin W)
    (prefixes returns : Nat → Nat) : Option Transfer := do
  let b := kernel combine W e M H BM BN
  let args ← sourceOperands b header (entry W s p bank prefixes returns)
  lowerAt s p b header args

private theorem local_cells {W : Nat} (s p : Fin W) (r : RegionName) (base n : Nat) :
    (cells s.val r base n).all (localCell (actor s p)) = Bool.true := by
  simp [cells,List.all_eq_true,localCell,actor,Agent.rankOf]

private theorem peer_cells {r : RegionName} (sym : symmetric r = Bool.true) (s p base n : Nat) :
    (cells s r base n).mapM (fun a => symmAt symmetric a p) = some (cells p r base n) := by
  suffices h : ∀ xs : List Nat, (xs.map (fun k => (⟨.global s,r,base+k⟩ : Addr))).mapM
      (fun a => symmAt symmetric a p) = some (xs.map (fun k => (⟨.global p,r,base+k⟩ : Addr))) from h _
  intro xs; induction xs with
  | nil => rfl
  | cons k tail ih => rw [List.map_cons,List.mapM_cons,ih]; simp [symmAt,sym]


private def copyResult (ctx : Shmem.Context) (call : Shmem.Call) : Option Transfer := do
  let .transfer plan ← call.lower ctx | none
  guard (!plan.completesInCall)
  return plan.transfer

private theorem copy_of_operands {W baseA baseB n bytes : Nat} (s p : Fin W) (rA rB : RegionName)
    (ctx : Shmem.Context) (d a sz rank : Lean.Syntax)
    (issuer : ctx.issuer = actor s p) (peCount : ctx.peCount = W)
    (sym : ctx.symmetric = symmetric) (targetSym : symmetric rB = Bool.true)
    (ready : ctx.collectiveReady (.copy (.put Bool.true) d a sz rank) = Bool.true)
    (target : ctx.evalNat rank = some p.val) (size : ctx.evalNat sz = some bytes)
    (dest : ctx.evalByteRange d bytes = some (cells s.val rB baseB n))
    (src : ctx.evalByteRange a bytes = some (cells s.val rA baseA n)) :
    copyResult ctx (.copy (.put Bool.true) d a sz rank) =
      some ⟨cells s.val rA baseA n,cells p.val rB baseB n,Bool.true,
        some ⟨.delivered (actor s p),.add,1,.shmem .release⟩⟩ := by
  have same : (cells s.val rA baseA n).length = (cells s.val rB baseB n).length := by simp [cells]
  have block : isBlock (actor s p) = Bool.true := rfl
  have allA := List.all_eq_true.mp (local_cells s p rA baseA n)
  have allB := List.all_eq_true.mp (local_cells s p rB baseB n)
  simp [copyResult, Shmem.Call.lower,lowerCopy,issuer,peCount,sym,ready,block,
    target,size,dest,src,same,peer_cells targetSym,p.isLt,delivered,guard]

  rw [if_pos ⟨allA,allB⟩]
  rfl

private theorem lower_data (c : Bool) (W e M H BM BN dst src n : Nat) (s p : Fin W) :
    lowerAt s p (kernel c W e M H BM BN) Bool.false ⟨("dst",dst),("src",src),↑(n*2),p.val⟩ =
      some ⟨cells s.val "src" src n,cells p.val "dst" dst n,Bool.true,
        some ⟨.delivered (actor s p),.add,1,.shmem .release⟩⟩ := by
  cases c <;> change copyResult (context s p Bool.false _) (.copy (.put Bool.true) _ _ _ _) = _
  all_goals
    apply copy_of_operands (bytes := n*2) <;> first | rfl | skip
    all_goals
      first
      | change (do guard (n*2%2=0); return cells s.val "dst" dst (n*2/2) : Option (List Addr)) = _
      | change (do guard (n*2%2=0); return cells s.val "src" src (n*2/2) : Option (List Addr)) = _
      simp [guard]

private theorem lower_header (W e M H BM BN dst src n : Nat) (s p : Fin W) :
    lowerAt s p (kernel Bool.false W e M H BM BN) Bool.true ⟨("splits_dst",dst),("splits_src",src),↑(n*4),p.val⟩ =
      some ⟨cells s.val "splits_src" src n,cells p.val "splits_dst" dst n,Bool.true,
        some ⟨.delivered (actor s p),.add,1,.shmem .release⟩⟩ := by
  change copyResult (context s p Bool.true _) (.copy (.put Bool.true) _ _ _ _) = _
  all_goals
    apply copy_of_operands (bytes := n*4) <;> first | rfl | skip
    all_goals
      first
      | change (do guard (n*4%4=0); return cells s.val "splits_dst" dst (n*4/4) : Option (List Addr)) = _
      | change (do guard (n*4%4=0); return cells s.val "splits_src" src (n*4/4) : Option (List Addr)) = _
      simp [guard]

/-- At each grid coordinate, interpreting the data-put operands of the repaired
quotation through the shmem lowering yields these BF16 source and destination
cells and this counted issuer. Monotonicity is needed only between the two
cumsum entries actually read. This statement covers the address slice. -/
theorem source_data (c : Bool) (W e M H BM BN bank : Nat) (s p : Fin W) (f g : Nat → Nat)
    (h : f (p.val*e) ≤ f ((p.val+1)*e)) :
    issuedPut c Bool.false W e M H BM BN bank s p f g =
      some (dataTransfer c W M H bank (f (p.val*e)) (f ((p.val+1)*e)-f (p.val*e)) (g p.val) s p) := by
  have bytes : ((f ((p.val+1)*e) : Int) - f (p.val*e))*H*2 =
      ↑((f ((p.val+1)*e)-f (p.val*e))*H*2) := by push_cast [Nat.cast_sub h]; rfl
  cases c
  · dsimp only [issuedPut]
    rw [dispatch_operands,bytes]
    exact lower_data Bool.false W e M H BM BN ((bank*W*M+s.val*M)*H) (f (p.val*e)*H)
      ((f ((p.val+1)*e)-f (p.val*e))*H) s p
  · dsimp only [issuedPut]
    rw [combine_operands,bytes]
    exact lower_data Bool.true W e M H BM BN (g p.val*H) ((bank*W*M+p.val*M)*H)
      ((f ((p.val+1)*e)-f (p.val*e))*H) s p

/-- The i32 header put of every repaired dispatch CTA carries counts and the
trailing offset to the corresponding sender slot in the selected peer bank. -/
theorem source_header (W e M H BM BN bank : Nat) (s p : Fin W) (f g : Nat → Nat) :
    issuedPut Bool.false Bool.true W e M H BM BN bank s p f g = some (headerTransfer W e bank s p) := by
  dsimp only [issuedPut]
  rw [header_operands]
  exact lower_header W e M H BM BN (bank*(W*e+W)+s.val*(e+1)) (p.val*(e+1)) (e+1) s p

#axiomsClean source_data
#axiomsClean source_header
#print_trust_assumptions source_data
#print_trust_assumptions source_header

/-- One data put for each PID on each PE. The two host arrays are local to
the sender, and the first may contain empty adjacent expert ranges. -/
noncomputable def gridData (c : Bool) (W e M H BM BN bank : Nat)
    (prefixes returns : Fin W → Nat → Nat) : List (Option Transfer) :=
  (grid W).map fun (s,p) => issuedPut c Bool.false W e M H BM BN bank s p (prefixes s) (returns s)

theorem grid_data (c : Bool) (W e M H BM BN bank : Nat) (f g : Fin W → Nat → Nat)
    (valid : ∀ s p : Fin W, f s (p.val*e) ≤ f s ((p.val+1)*e)) :
    gridData c W e M H BM BN bank f g = (grid W).map fun (s,p) =>
      some (dataTransfer c W M H bank (f s (p.val*e)) (f s ((p.val+1)*e)-f s (p.val*e))
        (g s p.val) s p) := by
  apply List.map_congr_left
  intro pair _
  rcases pair with ⟨s,p⟩
  exact source_data _ _ _ _ _ _ _ _ _ _ _ _ (valid s p)

theorem grid_header (W e M H BM BN bank : Nat) (f g : Fin W → Nat → Nat) :
    ((grid W).map fun (s,p) => issuedPut Bool.false Bool.true W e M H BM BN bank s p (f s) (g s)) =
      (grid W).map fun (s,p) => some (headerTransfer W e bank s p) := by
  apply List.map_congr_left
  intro pair _
  exact source_header _ _ _ _ _ _ _ _ _ _ _
end VeriTile.Bench.T04.RoutedLaunch
