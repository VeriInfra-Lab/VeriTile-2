import bench.dist.tutorials.T05.Proofs.CappedGridExecution

/-! S4 slices and capped descriptor addresses. Every active column of a
128-wide tile has a slice. Its descriptor addresses and both boundary tests
agree with the existing 64-wide footprint, including extra scatter reads
on a partial row tile. -/
namespace VeriTile.Bench.T05.Capped
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open private inputTile outputTile tileRow tileCol tileCols from bench.dist.tutorials.T05.Proofs.CappedGridRun
open private columns rowStart colStart enabled word descriptor inputDesc outputDesc from bench.dist.tutorials.T05.Proofs.AlignedFootprint

/-- The slice ID is in the scheduler's 64-column units. Restart pairing
at each row tile, including when the number of slices per row is odd. -/
def tileOf (cols slice : Nat) :=
  slice / ((cols+63)/64) * ((cols+127)/128) + slice % ((cols+63)/64) / 2

theorem index_slice {rows cols : Nat} (u : Coordinate rows cols) :
    CapExecution.index u = tileOf cols (tileIndex u) := by
  have j := u.2.isLt
  have h : u.2.val / 64 < (cols+63)/64 := by omega
  have pos : 0 < (cols+63)/64 := by omega
  unfold CapExecution.index tileOf tileIndex
  rw [Nat.mul_comm (u.1.val/256) ((cols+63)/64),Nat.mul_add_div pos,Nat.mul_add_mod,
    Nat.div_eq_of_lt h,Nat.mod_eq_of_lt h,Nat.add_zero,Nat.div_div_eq_div_mul]
  rfl

theorem slice_lt {n rows cols sms : Nat} (slice : Fin (tiles rows cols)) :
    tileOf cols slice < Persistent.tiles ⟨n,rows,cols,sms⟩ := by
  have h := slice.isLt
  unfold tiles at h
  have pos : 0 < (cols+63)/64 := by
    by_contra! z
    have zero : (rows+255)/256 * ((cols+63)/64) = 0 := by rw [show (cols+63)/64 = 0 by omega,Nat.mul_zero]
    exact (Nat.ne_of_gt (Nat.zero_lt_of_lt h)) zero
  have row := (Nat.div_lt_iff_lt_mul pos).mpr h
  have col := Nat.mod_lt slice.val pos
  unfold tileOf
  calc
    _ < slice.val / ((cols+63)/64) * ((cols+127)/128) + ((cols+127)/128) := by omega
    _ ≤ _ := by rw [←Nat.succ_mul]; exact Nat.mul_le_mul_right _ row


def sourceColumn (cols slice : Nat) (j : Fin 64) : Fin 128 :=
  ⟨slice % ((cols+63)/64) % 2 * 64 + j.val,by omega⟩

/-- No active descriptor lane is lost even on odd slice counts. -/
theorem covered (g : Persistent.Geometry) (k : Fin (Persistent.tiles g)) (j : Fin 128)
    (active : k.val % ((g.cols+127)/128) * 128 + j.val < g.cols) :
    ∃ (b : Fin (tiles g.rows g.cols)) (i : Fin 64),
      tileOf g.cols b = k ∧ sourceColumn g.cols b i = j := by
  let w := (g.cols+63)/64
  let v := (g.cols+127)/128
  let x := k.val % v * 2 + j.val / 64
  have bound : x < w := by unfold x w v; omega
  have hp : 0 < v := by unfold v; omega
  have hw := Nat.zero_lt_of_lt bound
  have hrow : k.val / v < (g.rows + 255) / 256 := (Nat.div_lt_iff_lt_mul hp).mpr k.isLt
  have valid : w * (k.val / v) + x < tiles g.rows g.cols := by
    rw [Nat.mul_comm]
    calc
      _ < k.val / v * w + w := Nat.add_lt_add_left bound _
      _ ≤ _ := by rw [←Nat.succ_mul]; exact Nat.mul_le_mul_right w hrow
  refine ⟨⟨_,valid⟩,⟨j.val % 64,by omega⟩,?_,?_⟩
  · change (w * (k.val / v) + x) / w * v + (w * (k.val / v) + x) % w / 2 = k.val
    rw [Nat.mul_add_div hw,Nat.mul_add_mod,Nat.div_eq_of_lt bound,Nat.mod_eq_of_lt bound,
        Nat.add_zero, show x / 2 = k.val % v by unfold x; omega,Nat.mul_comm]
    exact Nat.div_add_mod _ _
  · apply Fin.ext
    change (w * (k.val / v) + x) % w % 2 * 64 + j.val % 64 = _
    rw [Nat.mul_add_mod,Nat.mod_eq_of_lt bound]
    unfold x
    omega

private theorem slice_address {rows cols : Nat} (b : Fin (tiles rows cols)) (j : Fin 64) :
    tileRow cols (tileOf cols b) * 256 = rowStart cols b ∧
    tileCol cols (tileOf cols b) * 128 + (sourceColumn cols b j).val = colStart cols b + j.val := by
  have pos : 0 < columns cols := by
    by_contra! z
    have zero : tiles rows cols = 0 := by
      unfold tiles
      rw [show (cols+63)/64 = 0 by unfold columns at z; omega,Nat.mul_zero]
    exact (Nat.ne_of_gt (Nat.zero_lt_of_lt b.isLt)) zero
  have rem := Nat.mod_lt b.val pos
  have h : b.val % columns cols / 2 < tileCols cols := by unfold tileCols; unfold columns at *; omega
  have hp := Nat.zero_lt_of_lt h
  have eq : tileOf cols b = tileCols cols * (b.val / columns cols) + b.val % columns cols / 2 := by
    unfold tileOf columns tileCols; rw [Nat.mul_comm]
  simp only [tileRow,tileCol,eq,Nat.mul_add_div hp,Nat.mul_add_mod,Nat.div_eq_of_lt h,
    Nat.mod_eq_of_lt h,Nat.add_zero,rowStart,colStart]
  constructor
  · trivial
  · simp only [sourceColumn,columns]
    omega

private def lane (r : Nat) (d : BlockPtr) (i : Fin 256) (j : Fin 128) (p : Addr) :=
  d.inBounds [i.val,j.val] [0,1] = Bool.true ∧ p = (⟨.global r,d.region,d.address [i.val,j.val]⟩ : Addr)

def sliceReads {n rows cols : Nat} (r : Fin n) (b : Fin (tiles rows cols)) : Set Addr :=
  let k := tileOf cols b
  {p | ∃ src : Fin n, src ∈ senders r ∧ ∃ (i : Fin 256) (j : Fin 64),
    lane r (inputTile n rows cols (tileRow cols k) (tileCol cols k) src) i (sourceColumn cols b j) p}

def sliceWrites {n rows cols : Nat} (r : Fin n) (b : Fin (tiles rows cols)) : Set Addr :=
  let k := tileOf cols b
  {p | ∃ (i : Fin 256) (j : Fin 64),
    lane r (outputTile rows cols (tileRow cols k) (tileCol cols k)) i (sourceColumn cols b j) p}

theorem sliceReads_eq {n rows cols : Nat} (r : Fin n) (b : Fin (tiles rows cols)) :
    sliceReads r b = Aligned.descriptorReads r rows cols b := by
  ext p
  simp only [sliceReads,Aligned.descriptorReads,Set.mem_setOf_eq]
  apply exists_congr
  intro q
  apply and_congr_right
  intro _
  apply exists_congr
  intro i
  apply exists_congr
  intro j
  obtain ⟨x,y⟩ := slice_address b j
  simp [lane,inputTile,enabled,inputDesc,descriptor,word,x,y]

theorem sliceWrites_eq {n rows cols : Nat} (r : Fin n) (b : Fin (tiles rows cols)) :
    sliceWrites r b = @writesOf n rows cols r b := by
  rw [←Aligned.writes_eq r b.isLt]
  ext p
  simp only [sliceWrites,Aligned.descriptorWrites,Set.mem_setOf_eq]
  apply exists_congr
  intro i
  apply exists_congr
  intro j
  obtain ⟨x,y⟩ := slice_address b j
  simp [lane,outputTile,enabled,outputDesc,descriptor,word,x,y]

#axiomsClean covered
#axiomsClean sliceReads_eq
#axiomsClean sliceWrites_eq
end VeriTile.Bench.T05.Capped
