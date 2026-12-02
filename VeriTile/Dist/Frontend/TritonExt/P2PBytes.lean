import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Triton.Float.BitValue
import VeriTile.Meta.StatementAudit

/-! Root 56, Triton-distributed 7908e4ea, python/triton_dist/kernels/nvidia/p2p.py:89–115 (MIT).
The model below is for one directed BF16 payload and its separate int64 signal allocation.
Source bits remain stable until the sender's nonblocking operations have completed. The adapter
uses byte coordinates only inside this copy. The typed pointer frontend still checks other uses. -/
namespace VeriTile.Dist.Frontend.P2PBytes
open VeriTile.Triton
open VeriTile.Dist.Frontend.TritonExt.PointerCasts

structure Ports where
  src : Allocation
  dst : Allocation
  flags : Allocation
  peer : Rank

/-- A single accepted NBI operation. The offset is in bytes at both endpoints of this pair. -/
structure Packet (ports : Ports) where
  private mk ::
  start : Nat
  count : Nat
  signal : SignalWrite
  deriving DecidableEq

/-- Elaborate both original casts and the full signalling put. Validate the real BF16 allocations
before projecting this operation in byte coordinates. A negative Python size is never saturated. -/
def issue (p : Ports) (nbytes programs pid : Nat) (signalValue : Int) : Except String (Packet p) := do
  let actual : Launch := { signalRegions := [p.flags.region], pointers := [
    ⟨"src_ptr", p.src, .bf16⟩, ⟨"dst_ptr", p.dst, .bf16⟩, ⟨"signal_ptr", p.flags, .i64⟩] }
  let .global rank := p.src.space | throw "BF16 put: expected global source"
  unless p.src.unit == .bf16 && p.dst.unit == .bf16 && p.flags.unit == .i64 &&
      p.src.space == p.dst.space && p.src.space == p.flags.space && rank != p.peer &&
      p.flags.region != p.dst.region && p.flags.region != p.src.region do
    throw "BF16 put: expected a remote BF16 pair and separate int64 signals"
  discard <| project actual []
  unless programs > 0 && pid < programs && nbytes % 2 == 0 &&
      nbytes ≤ p.src.extentBytes && nbytes ≤ p.dst.extentBytes do
    throw "BF16 put: invalid launch or typed extent"
  let chunk := (nbytes + programs - 1) / programs
  let start := pid * chunk
  unless programs < 2^31 && p.peer < 2^31 && nbytes + programs - 1 < 2^31 && start + chunk < 2^31 do
    throw "BF16 put: partition exceeds the signed int32 source fragment"
  unless start ≤ nbytes do throw "BF16 put: negative source byte count"
  let count := min (start + chunk) nbytes - start
  let launch : Launch := { signalRegions := [p.flags.region], pointers := [
    ⟨"src_ptr", {p.src with unit := .i8}, .bf16⟩,
    ⟨"dst_ptr", {p.dst with unit := .i8}, .bf16⟩,
    ⟨"signal_ptr", p.flags, .i64⟩], integers := [
      ("data_copy_begin", start), ("data_copy_real_size", count), ("pid", pid),
      ("signal_value", signalValue), ("dst_pe", p.peer)] }
  let accesses ← with_pointer_views launch in triton {
    dst_ptr = dst_ptr.to(tl.pointer_type(tl.int8))
    src_ptr = src_ptr.to(tl.pointer_type(tl.int8))
    libshmem_device.putmem_signal_nbi_block(
      dst_ptr + data_copy_begin, src_ptr + data_copy_begin, data_copy_real_size,
      signal_ptr + pid, signal_value, libshmem_device.NVSHMEM_SIGNAL_SET, dst_pe)
  }
  let [.putSignal Bool.true dst src sig] := accesses | throw "BF16 put: expected a single NBI signal"
  unless dst == ⟨⟨.global p.peer, p.dst.region, start⟩, count⟩ &&
      src == ⟨⟨p.src.space, p.src.region, start⟩, count⟩ &&
      sig.address == ⟨.global p.peer, p.flags.region, pid⟩ && sig.op == .set do
    throw "BF16 put: unexpected copy or signal endpoint"
  return ⟨start, count, sig⟩

abbrev Words := Nat → FP.Value .bf16
abbrev Bytes := Nat → BitVec 8

/-- CUDA little-endian representation of this BF16 allocation, including every NaN payload. -/
def bytes (src : Words) (i : Nat) : BitVec 8 :=
  let w := (src (i / 2)).bits
  if i % 2 == 0 then w.extractLsb' 0 8 else w.extractLsb' 8 8

def word (dst : Bytes) (k : Nat) : FP.Value .bf16 := ⟨dst (2*k+1) ++ dst (2*k)⟩

theorem word_bytes (src : Words) (k : Nat) : word (bytes src) k = src k := by
  have lo : (2*k)/2 = k := by omega
  have hi : (2*k+1)/2 = k := by omega
  have even : (2*k)%2 = 0 := by omega
  have odd : (2*k+1)%2 = 1 := by omega
  simp only [word,bytes,lo,hi,even,odd,BEq.rfl,ite_true]
  generalize src k = x
  cases x with
  | mk x =>
    congr 1
    change x.extractLsb' 8 8 ++ x.extractLsb' 0 8 = x
    exact BitVec.extractLsb'_append_extractLsb'

def Packet.covers (x : Packet p) (i : Nat) : Bool := x.start ≤ i && i < x.start + x.count

/-- Target bytes and the actual remote signal state, after some subset of completions. -/
structure Receiver where
  payload : Bytes
  control : DistState

private def Packet.publish (x : Packet p) (s : DistState) : Except String DistState := do
  let .global rank := p.src.space | throw "BF16 put: expected global source"
  unless rank < s.numRanks && p.peer < s.numRanks do
    throw "BF16 put: endpoint outside the receiver launch"
  x.signal.commit s

def complete (src : Words) (x : Packet p) (s : Receiver) : Except String Receiver := do
  let σ ← x.publish s.control
  return ⟨fun i => if x.covers i then bytes src i else s.payload i, σ⟩

def receive (src : Words) (s : Receiver) : List (Packet p) → Except String Receiver
  | [] => .ok s
  | x :: xs => do receive src (← complete src x s) xs

/-- From actual completions, read each copied byte from the common immutable source;
an untouched byte retains its old value. Completion order may be arbitrary. -/
theorem receive_byte (src : Words) (xs : List (Packet p)) (s t : Receiver)
    (h : receive src s xs = .ok t) (i : Nat) :
    t.payload i = if xs.any (·.covers i) then bytes src i else s.payload i := by
  induction xs generalizing s with
  | nil => simpa [receive] using congrArg (fun z => match z with
      | .ok v => v.payload i | .error _ => 0) h.symm
  | cons x xs ih =>
    cases hσ : x.publish s.control with
    | error e => simp [receive,complete,hσ,bind,Except.bind] at h
    | ok σ =>
      simp [receive,complete,hσ,bind,Except.bind] at h
      have next := ih _ h
      cases hx : x.covers i <;> cases hs : xs.any (·.covers i) <;>
        simpa [List.any_cons,hx,hs] using next

/-- The two covering completions can be different packets. Covers only typed words wholly
received at this destination. A SET on either packet alone is insufficient for a split word. -/
theorem received_word (src : Words) (xs : List (Packet p)) (s t : Receiver)
    (h : receive src s xs = .ok t) (k : Nat)
    (low : xs.any (·.covers (2*k)) = Bool.true)
    (high : xs.any (·.covers (2*k+1)) = Bool.true) : word t.payload k = src k := by
  have a := receive_byte src xs s t h (2*k)
  have b := receive_byte src xs s t h (2*k+1)
  rw [low] at a
  rw [high] at b
  simpa [word, a, b] using word_bytes src k

/-- Read the receiver's typed cell after this sequence of completed NBI puts. The same
sequence supplies the observed bytes and the coverage check. -/
def readAfter (src : Words) (s : Receiver) (xs : List (Packet p)) (k : Nat) :
    Except String (FP.Value .bf16) := do
  let t ← receive src s xs
  unless xs.any (·.covers (2*k)) && xs.any (·.covers (2*k+1)) do
    throw "BF16 put: word not fully received"
  return word t.payload k

theorem readAfter_sound (src : Words) (s : Receiver) (xs : List (Packet p))
    (k : Nat) (v : FP.Value .bf16) (h : readAfter src s xs k = .ok v) : v = src k := by
  cases hr : receive src s xs with
  | error e => simp [readAfter,hr,bind,Except.bind] at h
  | ok t =>
    cases h₀ : xs.any (·.covers (2*k)) <;> cases h₁ : xs.any (·.covers (2*k+1)) <;>
      simp [readAfter,hr,h₀,h₁,bind,Except.bind] at h
    have hv : Except.ok (ε := String) (word t.payload k) = .ok v := h
    exact (Except.ok.inj hv).symm.trans (received_word src xs s t hr k h₀ h₁)

#axiomsClean readAfter_sound
#axiomsClean word_bytes
#axiomsClean receive_byte
#axiomsClean received_word
end VeriTile.Dist.Frontend.P2PBytes
