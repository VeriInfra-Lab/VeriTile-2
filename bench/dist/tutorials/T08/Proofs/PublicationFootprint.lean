import bench.dist.tutorials.T08.Proofs.CounterPublication
import bench.dist.tutorials.T08.Proofs.ProducerMath

namespace VeriTile.Bench.T08.K19Repair.PublicationFootprint
open VeriTile.Triton VeriTile.Dist

def column (which : Bool) : Nat := if which then 256 else 0

def ptr := ProducerMath.descAt [128,256] "c_desc" "offs_am" "offs_bn"

def outputStore : Stmt := .store .bf16 [128,256] (.blockPtr ptr [0,1]) (.ref .bf16 [128,256] "c") .none

/-- The full-width store at the repaired producer's actual epilogue cursor. -/
theorem from_source :
    (epilogue 256 512).map (fun e => (e.1.take 2).drop 1) = some [outputStore] := by
  exact congrArg (Option.map (List.drop 1)) (source_store 256 512)

noncomputable def storeSegment (which : Bool) : Segment :=
  Segment.ofStmts (Overlap.worker (pidFor which)) [outputStore]

/-- Local descriptor and coordinates at the store of the two chunk-zero tiles. -/
structure Live (s : BlockState) (which : Bool) : Prop where
  desc : s.regs .blockPtr [128,256] "c_desc" = some (ProducerMath.descriptor "c" 0 256 512 128 256)
  row : s.regs .int [] "offs_am" = some (Tile.scalar (0 : Int))
  col : s.regs .int [] "offs_bn" = some (Tile.scalar (column which : Int))

private def advanced (which : Bool) : Tile .blockPtr [128,256] :=
  ⟨fun _ => ⟨"c",0,[256,512],[128,256],[512,1],[0,column which]⟩⟩

private theorem eval_ptr {s which} (h : Live s which) : evalOp ptr s = some (advanced which) := by
  simp only [ptr, ProducerMath.descAt, advanceBlockPtrDyn_eval, evalOp_ref, h.desc, h.row, h.col,
    List.mapM_cons, List.mapM_nil, Option.bind_eq_bind, Option.bind, Option.pure_def,
    Tile.scalar, ProducerMath.descriptor, advanced]
  cases which <;> rfl

private theorem only_store (s : BlockState) :
    stmtsFoot [outputStore] s = stmtFoot outputStore s := by
  rw [stmtsFoot]
  cases stepStmt outputStore s <;> simp [stmtsFoot, Foot.seq]

theorem writes_iff {which σ p} (h : Live (σ.view (Overlap.worker (pidFor which))) which) :
    p ∈ (storeSegment which).writes σ ↔ ∃ (i : Fin 128) (j : Fin 256),
      p = Overlap.dataCell (i.val * 512 + (column which + j.val)) := by
  let a := Overlap.worker (pidFor which)
  change (∃ q ∈ (stmtsFoot [outputStore] (σ.view a)).2, ViewName.address a q.1 q.2 = p) ↔ _
  rw [only_store]
  simp only [outputStore,stmtFoot,accessCells]
  have offsets (i : Fin 128) (j : Fin 256) :
      ((advanced which).data (i,j,PUnit.unit)).address (TileShape.indexToList [128,256] (i,j,PUnit.unit)) =
        i.val * 512 + (column which + j.val) := by
    simp [advanced,TileShape.blockPtr_address_2d_offsets_index]
  have bounds (i : Fin 128) (j : Fin 256) :
      ((advanced which).data (i,j,PUnit.unit)).inBounds (TileShape.indexToList [128,256] (i,j,PUnit.unit)) [0,1] = Bool.true := by
    have m := i.isLt
    have n := j.isLt
    cases which <;> simp [advanced,column,TileShape.blockPtr_inBounds_2d_offsets_index] <;> omega
  have physical (n : Nat) : ViewName.address a "c" n = Overlap.dataCell n := by
    cases which <;> rfl'
  constructor
  · rintro ⟨q,⟨ps,hp,⟨i,j,u⟩,_,_,hq⟩,phys⟩
    rw [eval_ptr h] at hp
    injection hp with eq
    subst ps
    cases u
    rw [hq,offsets] at phys
    exact ⟨i,j,phys.symm.trans (physical _)⟩
  · rintro ⟨i,j,rfl⟩
    refine ⟨("c",i.val * 512 + (column which + j.val)),⟨advanced which,eval_ptr h,(i,j,PUnit.unit),?_,bounds i j,?_⟩,physical _⟩
    · trivial
    · simp only [offsets]; rfl

theorem reads_empty (which : Bool) (σ : DistState) : (storeSegment which).reads σ = ∅ := by
  ext p
  change (∃ q ∈ (stmtsFoot [outputStore] _).1, ViewName.address _ q.1 q.2 = p) ↔ False
  rw [only_store]
  simp [outputStore,stmtFoot,memReads,maskReads,ptr,ProducerMath.descAt,opReads]

theorem representative {which σ} (h : Live (σ.view (Overlap.worker (pidFor which))) which) :
    payload which ∈ (storeSegment which).writes σ :=
  (writes_iff h).2 ⟨0,0,by cases which <;> rfl⟩

theorem runs {which σ} (h : Live (σ.view (Overlap.worker (pidFor which))) which)
    (tile : Tile .bf16 [128,256])
    (hv : (σ.view (Overlap.worker (pidFor which))).regs .bf16 [128,256] "c" = some tile) :
    ∃ t, (storeSegment which).run σ = some t := by
  let s := σ.view (Overlap.worker (pidFor which))
  have ok : ∃ b, stepStmt outputStore s = some b := by
    simp only [outputStore,stepStmt,evalOp_ref,hv,eval_ptr h,s]
    exact ⟨_,rfl⟩
  obtain ⟨b,hb⟩ := ok
  exact ⟨_,by rw [storeSegment,Segment.ofStmts_run_view,stepStmts.cons_some hb,stepStmts.nil]; rfl⟩

/-- Install the two live CTA register files at the store cursor. Physical
memory, rank count and the contexts of all other agents come from the caller. -/
def atStoreCut (σ : DistState) (values : Bool → Tile .bf16 [128,256]) : DistState :=
  let ctx (which : Bool) := σ.context (Overlap.worker (pidFor which))
  let localRegs (which : Bool) := ((((sourceState 0 0).setReg "c_desc" .blockPtr [128,256]
    (ProducerMath.descriptor "c" 0 256 512 128 256)).setReg "offs_bn" .int []
      (Tile.scalar (column which : Int))).setReg "c" .bf16 [128,256] (values which)).regs
  {σ with context := fun a =>
    if a = Overlap.worker (pidFor Bool.false) then {ctx Bool.false with regs := localRegs Bool.false}
    else if a = Overlap.worker (pidFor Bool.true) then {ctx Bool.true with regs := localRegs Bool.true}
    else σ.context a}

theorem cut_locals (σ : DistState) (values : Bool → Tile .bf16 [128,256]) (which : Bool) :
    let s := (atStoreCut σ values).view (Overlap.worker (pidFor which))
    Live s which ∧ s.regs .bf16 [128,256] "c" = some (values which) := by
  cases which <;> exact ⟨⟨rfl,rfl,rfl⟩,rfl⟩

/-- The other contributor's first word is outside this entire store tile. -/
theorem other_absent {which σ} (h : Live (σ.view (Overlap.worker (pidFor which))) which) :
    payload (!which) ∉ (storeSegment which).writes σ := by
  intro mem
  obtain ⟨i,j,eq⟩ := (writes_iff h).1 mem
  have off := congrArg Addr.offset eq
  cases which <;> simp [payload,Overlap.dataCell,column] at off <;> omega

private abbrev Lane := TileIndex [128,256]
private def origin : Lane := (0,0,PUnit.unit)
private def offset (which : Bool) (i : Lane) := i.1.val * 512 + (column which + i.2.1.val)
private def writeLane (which : Bool) (v : Tile .bf16 [128,256]) (s : BlockState) (i : Lane) :=
  s.writeMemTyped .bf16 "c" (offset which i) (v.data i)

private theorem store_result {s which} (h : Live s which) (v : Tile .bf16 [128,256])
    (hv : s.regs .bf16 [128,256] "c" = some v) :
    stepStmt outputStore s = some ((TileShape.allIndices [128,256]).foldl (writeLane which v) s) := by
  rw [outputStore,stepStmt]
  erw [evalOp_ref,hv]
  simp only [Option.bind_eq_bind,Option.bind,eval_ptr h]
  apply congrArg some
  apply congrArg (fun f => (TileShape.allIndices [128,256]).foldl f s)
  funext st i
  obtain ⟨r,c,u⟩ := i
  cases u
  have hr := r.isLt
  have hc := c.isLt
  cases which <;> simp [advanced,writeLane,offset,column,TileShape.blockPtr_inBounds_2d_offsets_index,
    TileShape.blockPtr_address_2d_offsets_index] <;> (intro bad; exfalso; omega)

private theorem at_origin {which : Bool} (i : Lane) :
    column which = offset which i ↔ i = origin := by
  obtain ⟨r,c,u⟩ := i
  cases u
  constructor
  · unfold offset
    intro eq
    change column which = r.val * 512 + (column which + c.val) at eq
    have r0 : r.val = 0 := by omega
    have c0 : c.val = 0 := by omega
    exact Prod.ext (Fin.ext r0) (Prod.ext (Fin.ext c0) rfl)
  · intro eq
    rw [eq]; simp [origin,offset]

private theorem fold_value (l : List Lane) (which : Bool) (v : Tile .bf16 [128,256]) (s : BlockState) :
    (l.foldl (writeLane which v) s).mem "c" (column which) = if origin ∈ l then
      MemCell.of .bf16 (FloatDType.bf16.ofReal (FloatDType.bf16.storeValue (v.data origin)))
      else s.mem "c" (column which) := by
  induction l generalizing s with
  | nil => simp
  | cons i tl ih =>
    rw [List.foldl_cons,ih]
    by_cases inTail : origin ∈ tl
    · simp [inTail]
    · simp only [inTail,if_false,List.mem_cons,or_false]
      change (if ("c" : RegionName) = "c" ∧ column which = offset which i then _ else _) = _
      by_cases eq : i = origin
      · subst i; simp [offset,origin]
      · simp [at_origin,eq,Ne.symm eq]

/-- A successful actual BF16 store writes lane (0,0) at the representative
word. The result uses the upstream narrow-float store conversion. -/
theorem written_value {which σ out} (h : Live (σ.view (Overlap.worker (pidFor which))) which)
    (tile : Tile .bf16 [128,256])
    (hv : (σ.view (Overlap.worker (pidFor which))).regs .bf16 [128,256] "c" = some tile)
    (ran : (storeSegment which).run σ = some out) :
    out.cell (payload which) =
      .of .bf16 (FloatDType.bf16.ofReal (FloatDType.bf16.storeValue (tile.data (0,0,PUnit.unit)))) := by
  let a := Overlap.worker (pidFor which)
  let s := σ.view a
  let b := (TileShape.allIndices [128,256]).foldl (writeLane which tile) s
  have step_ : stepStmt outputStore s = some b := store_result h tile hv
  have execution : (storeSegment which).run σ = some (σ.setView a b) := by
    rw [storeSegment,Segment.ofStmts_run_view,stepStmts.cons_some step_,stepStmts.nil]
    rfl
  have result := Option.some.inj (ran.symm.trans execution)
  have cell (output : BlockState) : (σ.setView a output).cell (payload which) = output.mem "c" (column which) := by
    have physical : ViewName.address a "c" (column which) = payload which := by cases which <;> rfl'
    rw [← physical]
    change (σ.setSubView a output).cell _ = _
    rw [DistState.cell_setSubView_of_visible _ (show a.cta? = some ⟨0,[pidFor which]⟩ from rfl) _
      _ (ViewName.visible_address _ _ _),ViewName.name_address]
    rfl
  rw [result,cell]
  have stored := fold_value (TileShape.allIndices [128,256]) which tile s
  rw [if_pos (TileShape.mem_allIndices [128,256] origin)] at stored
  dsimp only [b,origin] at stored ⊢
  exact stored

#axiomsClean written_value

#axiomsClean reads_empty
#axiomsClean cut_locals
#axiomsClean other_absent
#axiomsClean from_source
#axiomsClean writes_iff
#axiomsClean representative
#axiomsClean runs
end VeriTile.Bench.T08.K19Repair.PublicationFootprint
