import VeriTile.Dist.Frontend.TritonExt.PointerCasts

/-! Byte-level payload relation between a 64-bit word and four consecutive
16-bit lanes for Root 22 (`allreduce_two_shot_multimem_st_intra_node_kernel`,
AR:586-594, #890, #934).

For a 16-bit input dtype, Root 22 writes 16-bit elements into a byte-addressed
symmetric workspace (AR:586), reinterprets the workspace as an `int8` byte view
(AR:589), derives a multicast pointer via `remote_mc_ptr` (AR:590), reads a pair
of 64-bit words at a 16-byte stride (`load_v2_b64`, AR:592), and publishes them
to every team replica with two 64-bit multicast stores at `+0` and `+8` bytes
(`multimem_st_b64`, AR:593-594). The typed pointer adapter (`PointerCasts`)
deliberately rejects mixing `.bf16` and `.u64` views on the same buffer without
an explicit payload relation. This module proves both the stand-alone
little-endian 4×16-bit ↔ 64-bit relation (`WordOverLanes16`) and its lift over
eight `int8` byte cells in `DistState` connected to the projected `load_v2_b64`
and `multimem_st_b64` accesses across every replica (Option 1a/2a on #934;
literal AR:548 remains uncompiled and AR:586's byte-view lane contents are a
stated precondition). -/

namespace VeriTile.Dist.Frontend.TritonExt.WordPayload

open VeriTile.Triton (MemCell)
open VeriTile.Dist (Addr DistState)
open VeriTile.Dist.Frontend.TritonExt.PointerCasts (CellRange Access)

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
(`MemCell.of .nat word.toNat`, the uint64 cell encoding used by `readWord`). -/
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

/-! ## Lift over eight `int8` byte cells and projected Root 22 multicast (#934) -/

/-- Decode a signed 8-bit integer memory cell (`MemCell.of .int v`, `-128 ≤ v < 128`)
to its two's-complement 8-bit bit-pattern. Rejects other tags and out-of-range integers. -/
def readInt8Byte (c : MemCell) : Option (BitVec 8) :=
  match c.readAs .int with
  | some v => if -128 ≤ v ∧ v < 128 then some (BitVec.ofInt 8 v) else none
  | none => none

/-- Encode an 8-bit byte as a signed `int8` memory cell in `DistState`. -/
def int8ByteCell (b : BitVec 8) : MemCell :=
  MemCell.of .int b.toInt

theorem readInt8Byte_int8ByteCell (b : BitVec 8) :
    readInt8Byte (int8ByteCell b) = some b := by
  unfold readInt8Byte int8ByteCell
  rw [MemCell.readAs_of_same]
  have hlo : (-128 : Int) ≤ b.toInt := by
    have h := b.le_toInt
    norm_num at h
    exact h
  have hhi : b.toInt < (128 : Int) := by
    have h := b.toInt_lt
    norm_num at h
    exact h
  simp [hlo, hhi]

/-- Assemble eight consecutive little-endian bytes into a 64-bit word. -/
def packBytes (bs : Fin 8 → BitVec 8) : BitVec 64 :=
  (bs 0).zeroExtend 64 |||
  ((bs 1).zeroExtend 64 <<< 8) |||
  ((bs 2).zeroExtend 64 <<< 16) |||
  ((bs 3).zeroExtend 64 <<< 24) |||
  ((bs 4).zeroExtend 64 <<< 32) |||
  ((bs 5).zeroExtend 64 <<< 40) |||
  ((bs 6).zeroExtend 64 <<< 48) |||
  ((bs 7).zeroExtend 64 <<< 56)

private theorem getLsbD_byte_out (x : BitVec 8) (n : Nat) (h : 8 ≤ n) :
    x.getLsbD n = Bool.false := by
  rw [BitVec.getLsbD]
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) h))

private theorem getLsbD_packBytes (bs : Fin 8 → BitVec 8) (i : Nat) (hi : i < 64) :
    (packBytes bs).getLsbD i =
      if i < 8 then (bs 0).getLsbD i
      else if i < 16 then (bs 1).getLsbD (i - 8)
      else if i < 24 then (bs 2).getLsbD (i - 16)
      else if i < 32 then (bs 3).getLsbD (i - 24)
      else if i < 40 then (bs 4).getLsbD (i - 32)
      else if i < 48 then (bs 5).getLsbD (i - 40)
      else if i < 56 then (bs 6).getLsbD (i - 48)
      else (bs 7).getLsbD (i - 56) := by
  by_cases c0 : i < 8
  · simp [packBytes, hi, c0, show i < 16 by omega, show i < 24 by omega, show i < 32 by omega,
      show i < 40 by omega, show i < 48 by omega, show i < 56 by omega]
  · have h0 : (bs 0).getLsbD i = Bool.false := getLsbD_byte_out (bs 0) i (by omega)
    by_cases c1 : i < 16
    · simp [packBytes, hi, c0, c1, h0, show i < 24 by omega, show i < 32 by omega,
        show i < 40 by omega, show i < 48 by omega, show i < 56 by omega]
    · have h1 : (bs 1).getLsbD (i - 8) = Bool.false := getLsbD_byte_out (bs 1) (i - 8) (by omega)
      by_cases c2 : i < 24
      · simp [packBytes, hi, c0, c1, c2, h0, h1, show i < 32 by omega, show i < 40 by omega,
          show i < 48 by omega, show i < 56 by omega]
      · have h2 : (bs 2).getLsbD (i - 16) = Bool.false := getLsbD_byte_out (bs 2) (i - 16) (by omega)
        by_cases c3 : i < 32
        · simp [packBytes, hi, c0, c1, c2, c3, h0, h1, h2, show i < 40 by omega,
            show i < 48 by omega, show i < 56 by omega]
        · have h3 : (bs 3).getLsbD (i - 24) = Bool.false := getLsbD_byte_out (bs 3) (i - 24) (by omega)
          by_cases c4 : i < 40
          · simp [packBytes, hi, c0, c1, c2, c3, c4, h0, h1, h2, h3, show i < 48 by omega,
              show i < 56 by omega]
          · have h4 : (bs 4).getLsbD (i - 32) = Bool.false := getLsbD_byte_out (bs 4) (i - 32) (by omega)
            by_cases c5 : i < 48
            · simp [packBytes, hi, c0, c1, c2, c3, c4, c5, h0, h1, h2, h3, h4, show i < 56 by omega]
            · have h5 : (bs 5).getLsbD (i - 40) = Bool.false := getLsbD_byte_out (bs 5) (i - 40) (by omega)
              by_cases c6 : i < 56
              · simp [packBytes, hi, c0, c1, c2, c3, c4, c5, c6, h0, h1, h2, h3, h4, h5]
              · have h6 : (bs 6).getLsbD (i - 48) = Bool.false := getLsbD_byte_out (bs 6) (i - 48) (by omega)
                simp [packBytes, hi, c0, c1, c2, c3, c4, c5, c6, h0, h1, h2, h3, h4, h5, h6]

theorem wordByte_packBytes (bs : Fin 8 → BitVec 8) (idx : Fin 8) :
    wordByte (packBytes bs) idx = bs idx := by
  fin_cases idx <;>
    (apply BitVec.eq_of_getLsbD_eq; intro i hi;
     simp only [wordByte, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, hi,
       decide_true, Bool.true_and];
     rw [getLsbD_packBytes bs _ (by omega)];
     split_ifs <;> first | omega | rfl | (congr 1; omega))

theorem packBytes_wordByte (w : BitVec 64) :
    packBytes (wordByte w) = w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let idx : Fin 8 := ⟨i / 8, by omega⟩
  have hbyte := congrArg (fun x : BitVec 8 => x.getLsbD (i % 8)) (wordByte_packBytes (wordByte w) idx)
  have hmod : i % 8 < 8 := Nat.mod_lt _ (by decide)
  have hshift : 8 * idx.val + i % 8 = i := by dsimp [idx]; omega
  simpa [wordByte, hmod, hshift] using hbyte

/-- Address of byte `b : Fin 8` inside an 8-byte projected `CellRange`. -/
def byteAddr (r : CellRange) (b : Fin 8) : Addr :=
  { r.first with offset := r.first.offset + b.val }

/-- Two 8-byte projected ranges cover disjoint byte addresses. -/
def ByteRangeDisjoint (r1 r2 : CellRange) : Prop :=
  ∀ b1 b2 : Fin 8, byteAddr r1 b1 ≠ byteAddr r2 b2

theorem byteRangeDisjoint_of_space_ne {r1 r2 : CellRange} (h : r1.first.space ≠ r2.first.space) :
    ByteRangeDisjoint r1 r2 := by
  intro b1 b2 heq
  have hs := congrArg (fun a : Addr => a.space) heq
  exact h hs

theorem byteRangeDisjoint_of_offset_sep {r1 r2 : CellRange}
    (h : r1.first.offset + 8 ≤ r2.first.offset ∨ r2.first.offset + 8 ≤ r1.first.offset) :
    ByteRangeDisjoint r1 r2 := by
  intro b1 b2 heq
  have hoff := congrArg Addr.offset heq
  dsimp [byteAddr] at hoff
  omega

/-- Lift eight consecutive `int8` byte cells of a projected 8-byte `CellRange`
to a little-endian 64-bit word. Returns `none` if `r.cells ≠ 8` or any byte cell
is missing or out of signed `int8` range. -/
def readWord64OverBytes (cell : Addr → MemCell) (r : CellRange) : Option (BitVec 64) := do
  if r.cells ≠ 8 then none
  else
    let b0 ← readInt8Byte (cell (byteAddr r 0))
    let b1 ← readInt8Byte (cell (byteAddr r 1))
    let b2 ← readInt8Byte (cell (byteAddr r 2))
    let b3 ← readInt8Byte (cell (byteAddr r 3))
    let b4 ← readInt8Byte (cell (byteAddr r 4))
    let b5 ← readInt8Byte (cell (byteAddr r 5))
    let b6 ← readInt8Byte (cell (byteAddr r 6))
    let b7 ← readInt8Byte (cell (byteAddr r 7))
    some (packBytes ![b0, b1, b2, b3, b4, b5, b6, b7])

/-- Write a 64-bit word across eight consecutive `int8` byte cells of an 8-byte
projected `CellRange` in little-endian order. -/
def writeWord64OverBytes (s : DistState) (r : CellRange) (w : BitVec 64) : Except String DistState :=
  if r.cells ≠ 8 then .error "word byte write: expected an 8-byte cell range"
  else
    let s0 := s.putCell (byteAddr r 0) (int8ByteCell (wordByte w 0))
    let s1 := s0.putCell (byteAddr r 1) (int8ByteCell (wordByte w 1))
    let s2 := s1.putCell (byteAddr r 2) (int8ByteCell (wordByte w 2))
    let s3 := s2.putCell (byteAddr r 3) (int8ByteCell (wordByte w 3))
    let s4 := s3.putCell (byteAddr r 4) (int8ByteCell (wordByte w 4))
    let s5 := s4.putCell (byteAddr r 5) (int8ByteCell (wordByte w 5))
    let s6 := s5.putCell (byteAddr r 6) (int8ByteCell (wordByte w 6))
    let s7 := s6.putCell (byteAddr r 7) (int8ByteCell (wordByte w 7))
    .ok s7

/-- Commit a projected `multimem_st_b64` word write to every replica range in
`replicas`. -/
def commitMultimemStB64 (s : DistState) (replicas : List CellRange) (w : BitVec 64) :
    Except String DistState :=
  match replicas with
  | [] => .ok s
  | r :: rs => do
    let s' ← writeWord64OverBytes s r w
    commitMultimemStB64 s' rs w

/-- AR:586 byte-view precondition (Option 1a on #934): an 8-byte projected range
in the `int8` allocation holds four consecutive 16-bit lanes in little-endian
byte order. -/
def ByteRangeHoldsLanes16 (cell : Addr → MemCell) (r : CellRange)
    (lanes : Fin 4 → BitVec 16) : Prop :=
  r.cells = 8 ∧
  ∀ (k : Fin 4) (b : Fin 2),
    readInt8Byte (cell (byteAddr r ⟨2 * k.val + b.val, by omega⟩)) = some (laneByte (lanes k) b)

private theorem byteAddr_inj {r : CellRange} {b1 b2 : Fin 8}
    (h : byteAddr r b1 = byteAddr r b2) : b1 = b2 := by
  have hoff := congrArg Addr.offset h
  dsimp [byteAddr] at hoff
  exact Fin.ext (by omega)

theorem writeWord64OverBytes_ok {s : DistState} {r : CellRange} {w : BitVec 64}
    (hcells : r.cells = 8) :
    ∃ s', writeWord64OverBytes s r w = .ok s' := by
  unfold writeWord64OverBytes
  simp [hcells]

theorem writeWord64OverBytes_cell_eq {s s' : DistState} {r : CellRange} {w : BitVec 64}
    (h : writeWord64OverBytes s r w = .ok s') (b : Fin 8) :
    s'.cell (byteAddr r b) = int8ByteCell (wordByte w b) := by
  unfold writeWord64OverBytes at h
  split_ifs at h with hne
  cases h
  fin_cases b <;>
    simp [DistState.putCell, byteAddr]

theorem writeWord64OverBytes_frame {s s' : DistState} {r : CellRange} {w : BitVec 64}
    (h : writeWord64OverBytes s r w = .ok s') {a : Addr}
    (hout : ∀ b : Fin 8, a ≠ byteAddr r b) :
    s'.cell a = s.cell a := by
  unfold writeWord64OverBytes at h
  split_ifs at h with hne
  cases h
  have h0 := hout 0; have h1 := hout 1; have h2 := hout 2; have h3 := hout 3
  have h4 := hout 4; have h5 := hout 5; have h6 := hout 6; have h7 := hout 7
  simp [DistState.putCell, h0, h1, h2, h3, h4, h5, h6, h7]

theorem readWord64OverBytes_of_bytes {cell : Addr → MemCell} {r : CellRange}
    {bs : Fin 8 → BitVec 8} (hcells : r.cells = 8)
    (hbytes : ∀ b : Fin 8, readInt8Byte (cell (byteAddr r b)) = some (bs b)) :
    readWord64OverBytes cell r = some (packBytes bs) := by
  unfold readWord64OverBytes
  simp only [hcells, ne_eq, not_true_eq_false, ↓reduceIte, bind, Option.bind,
    hbytes 0, hbytes 1, hbytes 2, hbytes 3, hbytes 4, hbytes 5, hbytes 6, hbytes 7]
  congr 1

theorem readWord64OverBytes_of_lanes16 {cell : Addr → MemCell} {r : CellRange}
    {lanes : Fin 4 → BitVec 16} (h : ByteRangeHoldsLanes16 cell r lanes) :
    readWord64OverBytes cell r = some (packLanes16 lanes) ∧
      WordOverLanes16 (packLanes16 lanes) lanes := by
  refine ⟨?_, wordOverLanes16_packLanes16 lanes⟩
  have hbytes : ∀ idx : Fin 8,
      readInt8Byte (cell (byteAddr r idx)) = some (wordByte (packLanes16 lanes) idx) := by
    intro idx
    let k : Fin 4 := ⟨idx.val / 2, by omega⟩
    let b : Fin 2 := ⟨idx.val % 2, by omega⟩
    have hidx : (⟨2 * k.val + b.val, by omega⟩ : Fin 8) = idx := by
      ext; dsimp [k, b]; omega
    rw [← hidx, h.2 k b, wordOverLanes16_packLanes16 lanes k b]
  have hread := readWord64OverBytes_of_bytes h.1 hbytes
  rwa [packBytes_wordByte] at hread

theorem byteRangeHoldsLanes16_of_word {cell : Addr → MemCell} {r : CellRange}
    {w : BitVec 64} {lanes : Fin 4 → BitVec 16}
    (hcells : r.cells = 8) (hw : WordOverLanes16 w lanes)
    (hcell : ∀ b : Fin 8, cell (byteAddr r b) = int8ByteCell (wordByte w b)) :
    ByteRangeHoldsLanes16 cell r lanes := by
  refine ⟨hcells, fun k b => ?_⟩
  rw [hcell ⟨2 * k.val + b.val, by omega⟩, readInt8Byte_int8ByteCell, hw k b]

theorem commitMultimemStB64_ok {s : DistState} {replicas : List CellRange} {w : BitVec 64}
    (hcells : ∀ r ∈ replicas, r.cells = 8) :
    ∃ s', commitMultimemStB64 s replicas w = .ok s' := by
  induction replicas generalizing s with
  | nil => exact ⟨s, rfl⟩
  | cons r rs ih =>
    obtain ⟨s1, hs1⟩ := writeWord64OverBytes_ok (s := s) (w := w) (hcells r (by simp))
    obtain ⟨s2, hs2⟩ := ih (s := s1) (fun r' hr' => hcells r' (by simp [hr']))
    exact ⟨s2, by simp [commitMultimemStB64, hs1, hs2, bind, Except.bind]⟩

theorem commitMultimemStB64_frame {s s' : DistState} {replicas : List CellRange} {w : BitVec 64}
    (h : commitMultimemStB64 s replicas w = .ok s') {a : Addr}
    (hout : ∀ r ∈ replicas, ∀ b : Fin 8, a ≠ byteAddr r b) :
    s'.cell a = s.cell a := by
  induction replicas generalizing s with
  | nil =>
    cases h
    rfl
  | cons r rs ih =>
    simp only [commitMultimemStB64, bind, Except.bind] at h
    cases hw : writeWord64OverBytes s r w with
    | error e => rw [hw] at h; cases h
    | ok s1 =>
      rw [hw] at h
      have htail := ih h (fun r' hr' b => hout r' (by simp [hr']) b)
      have hhead := writeWord64OverBytes_frame hw (hout r (by simp))
      exact htail.trans hhead

/-- Every replica in a pairwise-disjoint `multimem_st_b64` target list receives
the exact 64-bit word and its four 16-bit lanes in little-endian `int8` byte
cells, while every exterior address is preserved. -/
theorem commitMultimemStB64_preserves_wordOverLanes16
    {s s' : DistState} {replicas : List CellRange} {w : BitVec 64} {lanes : Fin 4 → BitVec 16}
    (hcommit : commitMultimemStB64 s replicas w = .ok s')
    (hdisj : replicas.Pairwise ByteRangeDisjoint)
    (hcells : ∀ r ∈ replicas, r.cells = 8)
    (hw : WordOverLanes16 w lanes) :
    (∀ r ∈ replicas,
      (∀ b : Fin 8, s'.cell (byteAddr r b) = int8ByteCell (wordByte w b)) ∧
      readWord64OverBytes s'.cell r = some w ∧
      ByteRangeHoldsLanes16 s'.cell r lanes) ∧
    (∀ a : Addr, (∀ r ∈ replicas, ∀ b : Fin 8, a ≠ byteAddr r b) → s'.cell a = s.cell a) := by
  refine ⟨?_, fun a hout => commitMultimemStB64_frame hcommit hout⟩
  induction replicas generalizing s with
  | nil => intro r hr; cases hr
  | cons r rs ih =>
    simp only [commitMultimemStB64, bind, Except.bind] at hcommit
    cases hwrite : writeWord64OverBytes s r w with
    | error e => rw [hwrite] at hcommit; cases hcommit
    | ok s1 =>
      rw [hwrite] at hcommit
      cases hdisj with
      | cons hhead_disj htail_disj =>
        dsimp only at hcommit
        intro r' hr'
        simp only [List.mem_cons] at hr'
        rcases hr' with rfl | hmem
        · have hcell : ∀ b : Fin 8, s'.cell (byteAddr r' b) = int8ByteCell (wordByte w b) := by
            intro b
            have hpres := commitMultimemStB64_frame hcommit (a := byteAddr r' b)
              (fun r2 hr2 b2 => hhead_disj r2 hr2 b b2)
            rw [hpres, writeWord64OverBytes_cell_eq hwrite b]
          have hread : readWord64OverBytes s'.cell r' = some w := by
            have hbytes : ∀ b : Fin 8,
                readInt8Byte (s'.cell (byteAddr r' b)) = some (wordByte w b) := by
              intro b; rw [hcell b, readInt8Byte_int8ByteCell]
            have hr := readWord64OverBytes_of_bytes (hcells r' (by simp)) hbytes
            rwa [packBytes_wordByte] at hr
          exact ⟨hcell, hread, byteRangeHoldsLanes16_of_word (hcells r' (by simp)) hw hcell⟩
        · exact ih hcommit htail_disj (fun r2 hr2 => hcells r2 (by simp [hr2])) r' hmem

/-- Execute the projected Root 22 AR:592-594 access sequence (`load_v2_b64`
followed by two `multimem_st_b64` stores) against `DistState`. -/
def execProjectedRoot22 (s : DistState) (accesses : List Access) :
    Except String (BitVec 64 × BitVec 64 × DistState) :=
  match accesses with
  | [.loadV2B64 src0 src1, .multimemStB64 reps0, .multimemStB64 reps1] => do
    let some w0 := readWord64OverBytes s.cell src0
      | throw "root22 exec: failed to decode word 0 from int8 byte cells"
    let some w1 := readWord64OverBytes s.cell src1
      | throw "root22 exec: failed to decode word 1 from int8 byte cells"
    let s1 ← commitMultimemStB64 s reps0 w0
    let s2 ← commitMultimemStB64 s1 reps1 w1
    return (w0, w1, s2)
  | _ => .error "root22 exec: expected [loadV2B64, multimemStB64, multimemStB64]"

/-- End-to-end Root 22 theorem (#934, Options 1a & 2a): given a projected
AR:589-594 access list `[loadV2B64 src0 src1, multimemStB64 reps0,
multimemStB64 reps1]` where `src0` and `src1` hold the AR:586 16-bit lane groups
`lanes0` and `lanes1` in `int8` byte cells, and the two replica target lists are
pairwise disjoint (both within each store and between `+0` and `+8`), executing
the projected accesses succeeds, yields `(w0, w1, sFinal)` with
`WordOverLanes16 w0 lanes0` and `WordOverLanes16 w1 lanes1`, writes both 64-bit
words and their 16-bit lane byte patterns to **every** replica in `reps0` and
`reps1`, and preserves every exterior cell. -/
theorem root22_projected_multicast_preserves_wordOverLanes16
    (s : DistState) (src0 src1 : CellRange) (reps0 reps1 : List CellRange)
    (lanes0 lanes1 : Fin 4 → BitVec 16)
    (hsrc0 : ByteRangeHoldsLanes16 s.cell src0 lanes0)
    (hsrc1 : ByteRangeHoldsLanes16 s.cell src1 lanes1)
    (hcells0 : ∀ r ∈ reps0, r.cells = 8)
    (hcells1 : ∀ r ∈ reps1, r.cells = 8)
    (hdisj0 : reps0.Pairwise ByteRangeDisjoint)
    (hdisj1 : reps1.Pairwise ByteRangeDisjoint)
    (hdisj01 : ∀ r0 ∈ reps0, ∀ r1 ∈ reps1, ByteRangeDisjoint r0 r1) :
    ∃ (w0 w1 : BitVec 64) (sFinal : DistState),
      execProjectedRoot22 s [.loadV2B64 src0 src1, .multimemStB64 reps0, .multimemStB64 reps1] =
        .ok (w0, w1, sFinal) ∧
      WordOverLanes16 w0 lanes0 ∧
      WordOverLanes16 w1 lanes1 ∧
      (∀ r0 ∈ reps0,
        readWord64OverBytes sFinal.cell r0 = some w0 ∧
        ByteRangeHoldsLanes16 sFinal.cell r0 lanes0) ∧
      (∀ r1 ∈ reps1,
        readWord64OverBytes sFinal.cell r1 = some w1 ∧
        ByteRangeHoldsLanes16 sFinal.cell r1 lanes1) ∧
      (∀ a : Addr,
        (∀ r ∈ reps0 ++ reps1, ∀ b : Fin 8, a ≠ byteAddr r b) →
        sFinal.cell a = s.cell a) := by
  obtain ⟨hread0, hw0⟩ := readWord64OverBytes_of_lanes16 hsrc0
  obtain ⟨hread1, hw1⟩ := readWord64OverBytes_of_lanes16 hsrc1
  obtain ⟨s1, hs1⟩ := commitMultimemStB64_ok (s := s) (w := packLanes16 lanes0) hcells0
  obtain ⟨s2, hs2⟩ := commitMultimemStB64_ok (s := s1) (w := packLanes16 lanes1) hcells1
  obtain ⟨hrep0, hframe0⟩ :=
    commitMultimemStB64_preserves_wordOverLanes16 hs1 hdisj0 hcells0 hw0
  obtain ⟨hrep1, hframe1⟩ :=
    commitMultimemStB64_preserves_wordOverLanes16 hs2 hdisj1 hcells1 hw1
  refine ⟨packLanes16 lanes0, packLanes16 lanes1, s2, ?_, hw0, hw1, ?_, ?_, ?_⟩
  · simp [execProjectedRoot22, hread0, hread1, hs1, hs2, bind, Except.bind, pure, Except.pure]
  · intro r0 hr0
    obtain ⟨hcell0, -, -⟩ := hrep0 r0 hr0
    have hcell0_final : ∀ b : Fin 8,
        s2.cell (byteAddr r0 b) = int8ByteCell (wordByte (packLanes16 lanes0) b) := by
      intro b
      have hpres := hframe1 (byteAddr r0 b) (fun r1 hr1 b1 => hdisj01 r0 hr0 r1 hr1 b b1)
      rw [hpres, hcell0 b]
    have hread0_final : readWord64OverBytes s2.cell r0 = some (packLanes16 lanes0) := by
      have hbytes : ∀ b : Fin 8,
          readInt8Byte (s2.cell (byteAddr r0 b)) = some (wordByte (packLanes16 lanes0) b) := by
        intro b; rw [hcell0_final b, readInt8Byte_int8ByteCell]
      have hr := readWord64OverBytes_of_bytes (hcells0 r0 hr0) hbytes
      rwa [packBytes_wordByte] at hr
    exact ⟨hread0_final, byteRangeHoldsLanes16_of_word (hcells0 r0 hr0) hw0 hcell0_final⟩
  · intro r1 hr1
    obtain ⟨-, hread1_final, hlanes1_final⟩ := hrep1 r1 hr1
    exact ⟨hread1_final, hlanes1_final⟩
  · intro a hout
    have hout1 : ∀ r ∈ reps1, ∀ b : Fin 8, a ≠ byteAddr r b :=
      fun r hr b => hout r (List.mem_append_right _ hr) b
    have hout0 : ∀ r ∈ reps0, ∀ b : Fin 8, a ≠ byteAddr r b :=
      fun r hr b => hout r (List.mem_append_left _ hr) b
    rw [hframe1 a hout1, hframe0 a hout0]

end VeriTile.Dist.Frontend.TritonExt.WordPayload
