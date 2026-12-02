import VeriTile.Dist.Frontend.TritonExt.PointerCasts

/-! Byte-level payload relation between a 64-bit word and four consecutive
16-bit lanes for Root 22 (`allreduce_two_shot_multimem_st_intra_node_kernel`,
AR:586-594, #890).

Root 22 writes 16-bit elements into a byte-addressed symmetric workspace,
reinterprets the workspace as an `int8` byte view, reads a pair of 64-bit words
at a 16-byte stride (`load_v2_b64`), and publishes them with two 64-bit
multicast stores at `+0` and `+8` bytes (`multimem_st_b64`). The typed pointer
adapter (`PointerCasts`) deliberately rejects mixing `.bf16` and `.u64` views
on the same buffer without an explicit payload relation. This module states and
proves that little-endian 4×16-bit ↔ 64-bit byte-level relation. -/

namespace VeriTile.Dist.Frontend.TritonExt.WordPayload

open VeriTile.Triton (MemCell)
open VeriTile.Dist (Addr DistState)

/-- Extract byte `b` (0 = low byte, 1 = high byte) of a 16-bit lane in
little-endian order. -/
def laneByte (lane : BitVec 16) (b : Fin 2) : BitVec 8 :=
  (lane >>> (8 * b.val)).truncate 8

/-- Extract byte `b` (0 = least-significant byte, 7 = most-significant byte) of
a 64-bit word in little-endian order. -/
def wordByte (word : BitVec 64) (b : Fin 8) : BitVec 8 :=
  (word >>> (8 * b.val)).truncate 8

/-- Pack four consecutive 16-bit lanes into a single little-endian 64-bit word:
lane 0 occupies bits `0..15`, lane 1 bits `16..31`, lane 2 bits `32..47`, and
lane 3 bits `48..63`. -/
def packLanes16 (lanes : Fin 4 → BitVec 16) : BitVec 64 :=
  (lanes 0).zeroExtend 64 |||
  ((lanes 1).zeroExtend 64 <<< 16) |||
  ((lanes 2).zeroExtend 64 <<< 32) |||
  ((lanes 3).zeroExtend 64 <<< 48)

/-- Unpack the four consecutive 16-bit lanes from a little-endian 64-bit word. -/
def unpackLanes16 (word : BitVec 64) : Fin 4 → BitVec 16 :=
  fun k => (word >>> (16 * k.val)).truncate 16

/-- Byte-level payload relation for Root 22: a 64-bit word `word` represents
four consecutive 16-bit lanes `lanes` iff for every lane `k : Fin 4` and byte
offset `b : Fin 2`, byte `2 * k + b` of `word` equals byte `b` of `lanes k`. -/
def WordOverLanes16 (word : BitVec 64) (lanes : Fin 4 → BitVec 16) : Prop :=
  ∀ (k : Fin 4) (b : Fin 2),
    wordByte word ⟨2 * k.val + b.val, by omega⟩ = laneByte (lanes k) b

/-- Lift `WordOverLanes16` to a 64-bit unsigned word stored as a `MemCell`
(`MemCell.of .nat word.toNat`, matching `PointerCasts.readWord`). -/
def WordCellOverLanes16 (cell : MemCell) (lanes : Fin 4 → BitVec 16) : Prop :=
  ∃ word : BitVec 64, cell = MemCell.of .nat word.toNat ∧ WordOverLanes16 word lanes

private theorem getLsbD_out (x : BitVec 16) (n : Nat) (h : 16 ≤ n) :
    x.getLsbD n = Bool.false := by
  rw [BitVec.getLsbD]
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) h))

private theorem getLsbD_packLanes16 (lanes : Fin 4 → BitVec 16) (i : Nat) (hi : i < 64) :
    (packLanes16 lanes).getLsbD i =
      if i < 16 then (lanes 0).getLsbD i
      else if i < 32 then (lanes 1).getLsbD (i - 16)
      else if i < 48 then (lanes 2).getLsbD (i - 32)
      else (lanes 3).getLsbD (i - 48) := by
  by_cases c1 : i < 16
  · simp [packLanes16, hi, c1, show i < 32 by omega, show i < 48 by omega]
  · have h0 : (lanes 0).getLsbD i = Bool.false := getLsbD_out (lanes 0) i (by omega)
    by_cases c2 : i < 32
    · simp [packLanes16, hi, c1, c2, h0, show i < 48 by omega]
    · have h1 : (lanes 1).getLsbD (i - 16) = Bool.false :=
        getLsbD_out (lanes 1) (i - 16) (by omega)
      by_cases c3 : i < 48
      · simp [packLanes16, hi, c1, c2, c3, h0, h1]
      · have h2 : (lanes 2).getLsbD (i - 32) = Bool.false :=
          getLsbD_out (lanes 2) (i - 32) (by omega)
        simp [packLanes16, hi, c1, c2, c3, h0, h1, h2]

theorem unpackLanes16_packLanes16 (lanes : Fin 4 → BitVec 16) :
    unpackLanes16 (packLanes16 lanes) = lanes := by
  funext k
  fin_cases k <;>
    (apply BitVec.eq_of_getLsbD_eq; intro i hi;
     simp only [unpackLanes16, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, hi,
       decide_true, Bool.true_and];
     rw [getLsbD_packLanes16 lanes _ (by omega)];
     split_ifs <;> first | omega | (congr 1; omega))

theorem packLanes16_unpackLanes16 (word : BitVec 64) :
    packLanes16 (unpackLanes16 word) = word := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [getLsbD_packLanes16 _ i hi]
  by_cases c1 : i < 16
  · simp [unpackLanes16, c1]
  · by_cases c2 : i < 32
    · have h1 : i - 16 < 16 := by omega
      have h2 : 16 + (i - 16) = i := by omega
      simp [unpackLanes16, c1, c2, h1, h2]
    · by_cases c3 : i < 48
      · have h1 : i - 32 < 16 := by omega
        have h2 : 32 + (i - 32) = i := by omega
        simp [unpackLanes16, c1, c2, c3, h1, h2]
      · have h1 : i - 48 < 16 := by omega
        have h2 : 48 + (i - 48) = i := by omega
        simp [unpackLanes16, c1, c2, c3, h1, h2]

theorem wordOverLanes16_packLanes16 (lanes : Fin 4 → BitVec 16) :
    WordOverLanes16 (packLanes16 lanes) lanes := by
  intro k b
  fin_cases k <;> fin_cases b <;>
    (apply BitVec.eq_of_getLsbD_eq; intro i hi;
     simp only [wordByte, laneByte, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, hi,
       decide_true, Bool.true_and];
     rw [getLsbD_packLanes16 lanes _ (by omega)];
     split_ifs <;> first | omega | rfl | (congr 1; omega))

theorem wordOverLanes16_eq_pack (word : BitVec 64) (lanes : Fin 4 → BitVec 16)
    (h : WordOverLanes16 word lanes) :
    word = packLanes16 lanes := by
  have hbytes : ∀ idx : Fin 8, wordByte word idx = wordByte (packLanes16 lanes) idx := by
    intro idx
    have hp := wordOverLanes16_packLanes16 lanes
    let k : Fin 4 := ⟨idx.val / 2, by omega⟩
    let b : Fin 2 := ⟨idx.val % 2, by omega⟩
    have hidx : (⟨2 * k.val + b.val, by omega⟩ : Fin 8) = idx := by
      ext
      dsimp [k, b]
      omega
    rw [← hidx, h k b, hp k b]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let idx : Fin 8 := ⟨i / 8, by omega⟩
  have hbit := congrArg (fun x : BitVec 8 => x.getLsbD (i % 8)) (hbytes idx)
  have hmod : i % 8 < 8 := Nat.mod_lt _ (by decide)
  have hshift : 8 * idx.val + i % 8 = i := by
    dsimp [idx]
    omega
  simpa [wordByte, hmod, hshift] using hbit

theorem wordOverLanes16_iff_eq_pack (word : BitVec 64) (lanes : Fin 4 → BitVec 16) :
    WordOverLanes16 word lanes ↔ word = packLanes16 lanes := by
  constructor
  · exact wordOverLanes16_eq_pack word lanes
  · rintro rfl
    exact wordOverLanes16_packLanes16 lanes

theorem wordOverLanes16_iff_unpack_eq (word : BitVec 64) (lanes : Fin 4 → BitVec 16) :
    WordOverLanes16 word lanes ↔ unpackLanes16 word = lanes := by
  rw [wordOverLanes16_iff_eq_pack]
  constructor
  · rintro rfl
    exact unpackLanes16_packLanes16 lanes
  · rintro rfl
    exact (packLanes16_unpackLanes16 word).symm

theorem wordOverLanes16_unique_word {w1 w2 : BitVec 64} {lanes : Fin 4 → BitVec 16}
    (h1 : WordOverLanes16 w1 lanes) (h2 : WordOverLanes16 w2 lanes) : w1 = w2 := by
  rw [(wordOverLanes16_iff_eq_pack w1 lanes).mp h1, (wordOverLanes16_iff_eq_pack w2 lanes).mp h2]

theorem wordOverLanes16_unique_lanes {word : BitVec 64} {l1 l2 : Fin 4 → BitVec 16}
    (h1 : WordOverLanes16 word l1) (h2 : WordOverLanes16 word l2) : l1 = l2 := by
  rw [← (wordOverLanes16_iff_unpack_eq word l1).mp h1, (wordOverLanes16_iff_unpack_eq word l2).mp h2]

/-- Root 22's 16-byte multicast step (`load_v2_b64` + two `multimem_st_b64` at
`+0` and `+8` bytes, AR:592-594) copies two consecutive 64-bit word cells from
`(src0, src1)` to `(dst0, dst1)`. Whenever the source cells carry two groups of
four 16-bit lanes under `WordCellOverLanes16`, the destination state carries
the exact same eight 16-bit lanes at `dst0` and `dst1`. -/
theorem multicastPair_preserves_lanes16
    (state : DistState) (src0 src1 dst0 dst1 : Addr)
    (hDistinct : dst0 ≠ dst1)
    (lanes0 lanes1 : Fin 4 → BitVec 16)
    (h0 : WordCellOverLanes16 (state.cell src0) lanes0)
    (h1 : WordCellOverLanes16 (state.cell src1) lanes1) :
    let after := (state.putCell dst0 (state.cell src0)).putCell dst1 (state.cell src1)
    WordCellOverLanes16 (after.cell dst0) lanes0 ∧
      WordCellOverLanes16 (after.cell dst1) lanes1 := by
  dsimp only
  constructor
  · simpa [DistState.putCell, hDistinct] using h0
  · simpa [DistState.putCell] using h1

end VeriTile.Dist.Frontend.TritonExt.WordPayload
