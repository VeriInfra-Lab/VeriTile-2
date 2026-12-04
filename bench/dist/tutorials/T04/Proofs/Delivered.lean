-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:124-180,572-633
-- Licence: MIT
-- Changes: transcribed to Lean; relate signed NBI delivery effects for arbitrary K6 routes to the host layouts.
import bench.dist.tutorials.T04.Proofs.HostLayout
import VeriTile.Dist.Exec
import bench.dist.tutorials.T04.Proofs.RoutedLaunch
namespace VeriTile.Bench.T04.Delivered
open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec

structure Buffers where
  src : RegionName
  dst : RegionName
  separate : src ≠ dst

def payload : Buffers := ⟨"src","dst",by decide⟩
def headers : Buffers := ⟨"splits_src","splits_dst",by decide⟩

variable (buf : Buffers)

abbrev Route (n : Nat) := Fin n × Fin n
def owner {n} (q : Route n) : Agent := .cta ⟨q.1,[q.2.val]⟩
def source {n} (L : AllToAllLayout n) (H base : Nat) (q : Route n) (k : Nat) : Addr :=
  ⟨.global q.1,buf.src,(base+L.sendOffset q.1 q.2)*H+k⟩
def dest {n} (L : AllToAllLayout n) (H base : Nat) (q : Route n) (k : Nat) : Addr :=
  ⟨.global q.2,buf.dst,(base+L.recvOffset q.2 q.1)*H+k⟩
def transfer {n} (L : AllToAllLayout n) (H srcBase dstBase : Nat) (q : Route n) : Transfer :=
  let keys := List.range (L.count q.1 q.2 * H)
  ⟨keys.map (source buf L H srcBase q),keys.map (dest buf L H dstBase q),Bool.true,
   some ⟨.delivered (owner q),.add,1,.shmem .release⟩⟩

/-- Physical memory update of the signed S4 delivery, including the NBI
source read at delivery. Ticket identity and counter value are immaterial to
the memory update for the non-word M1 completion counter. -/
noncomputable def copy {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites)
    (s : DistState) (q : Route n) : DistState :=
  deliverMemory w ⟨s,[],[]⟩ ⟨owner q,transfer buf L H a b q,0,none⟩ ⟨.delivered (owner q),.add,1,.shmem .release⟩ 0

private theorem zipKeys {α β γ : Type} (keys : List α) (f : α → β) (g : α → γ) :
    (keys.map f).zip (keys.map g) = keys.map (fun k => (f k,g k)) := by
  induction keys with | nil => rfl | cons h t ih => simp [ih]

private theorem copy_eq {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites) (s) (q : Route n) :
    copy buf L H a b w s q = (List.range (L.count q.1 q.2*H)).foldl
      (fun acc k => w.put acc (dest buf L H b q k) (s.cell (source buf L H a q k))) s := by
  simp [copy,deliverMemory,transfer,bumpMem,List.map_map,zipKeys,List.foldl_map,Function.comp_def]

private theorem writes_frame (w : CellWrites) (p : Addr) (dst : Nat → Addr) (value : Nat → MemCell)
    (ks : List Nat) (s : DistState) (away : ∀ k ∈ ks, p ≠ dst k) :
    (ks.foldl (fun acc k => w.put acc (dst k) (value k)) s).cell p = s.cell p := by
  induction ks generalizing s with
  | nil => rfl
  | cons k ks ih =>
    exact (ih _ (fun j hj => away j (by simp [hj]))).trans (w.read_other _ _ _ _ (away k (by simp)))

private theorem writes_hit (w : CellWrites) (p : Addr) (dst : Nat → Addr) (value : Nat → MemCell)
    (ks : List Nat) (s : DistState) (v : MemCell)
    (agree : ∀ k ∈ ks, dst k = p → value k = v)
    (hit : (∃ k ∈ ks, dst k=p) ∨ s.cell p=v) :
    (ks.foldl (fun acc k => w.put acc (dst k) (value k)) s).cell p = v := by
  induction ks generalizing s with
  | nil => simpa using hit
  | cons k ks ih =>
    apply ih _ (fun j hj => agree j (by simp [hj]))
    dsimp only
    by_cases eq : dst k=p
    · right; rw [eq,w.read_same]; exact agree k (by simp) eq
    · rw [w.read_other _ _ _ _ (Ne.symm eq)]
      rcases hit with ⟨j,h,eqj⟩ | same
      · rcases List.mem_cons.mp h with rfl|h
        · contradiction
        · exact Or.inl ⟨j,h,eqj⟩
      · exact Or.inr same

private theorem unique_dest {n} {L : AllToAllLayout n} (well : L.WellFormed) {H b} (Hpos : 0<H)
    {q r : Route n} {k h : Nat} (k_ok : k<L.count q.1 q.2*H) (h_ok : h<L.count r.1 r.2*H)
    (eq : dest buf L H b q k=dest buf L H b r h) : q=r ∧ k=h := by
  rcases q with ⟨s,d⟩; rcases r with ⟨s',d'⟩
  have de : d=d' := Fin.ext (Space.global.inj (congrArg Addr.space eq))
  subst d'
  have off := congrArg Addr.offset eq
  change (b+L.recvOffset d s)*H+k = (b+L.recvOffset d s')*H+h at off
  have row := congrArg (fun x : Nat => x/H) off
  simp only [Nat.mul_comm _ H, Nat.mul_add_div Hpos] at row
  have hk := (Nat.div_lt_iff_lt_mul Hpos).mpr k_ok
  have hh := (Nat.div_lt_iff_lt_mul Hpos).mpr h_ok
  change k/H < L.count s d at hk
  change h/H < L.count s' d at hh
  have sameRow : L.recvOffset d s+k/H = L.recvOffset d s'+h/H := by
    exact Nat.add_left_cancel (show b+(L.recvOffset d s+k/H) = b+(L.recvOffset d s'+h/H) by simpa [Nat.add_assoc] using row)
  have fromS : L.Receives d s (L.recvOffset d s+k/H) :=
    ⟨Nat.le_add_right _ _,Nat.add_lt_add_left hk _⟩
  have fromOther : L.Receives d s' (L.recvOffset d s'+h/H) :=
    ⟨Nat.le_add_right _ _,Nat.add_lt_add_left hh _⟩
  have se := well d s s' _ fromS (sameRow ▸ fromOther)
  subst s'
  exact ⟨rfl,Nat.add_left_cancel off⟩

private theorem copy_frame {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites) (s) (q : Route n) (p)
    (away : ∀ k < L.count q.1 q.2*H, p ≠ dest buf L H b q k) :
    (copy buf L H a b w s q).cell p = s.cell p := by
  rw [copy_eq]; exact writes_frame _ _ _ _ _ _ (fun k hk => away k (List.mem_range.mp hk))

private theorem copy_hit {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites) (s) (q : Route n)
    {i} (hi : i < L.count q.1 q.2*H) :
    (copy buf L H a b w s q).cell (dest buf L H b q i) = s.cell (source buf L H a q i) := by
  rw [copy_eq]
  apply writes_hit
  · intro j _ eq
    have h := congrArg Addr.offset eq
    change _+j=_+i at h; rw [Nat.add_left_cancel h]
  · exact Or.inl ⟨i,List.mem_range.mpr hi,rfl⟩

/-- Apply any ordered list of physical deliveries. The list may omit routes
or repeat an identical put. Source and destination are separate buffers. -/
noncomputable def replay {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites) (s : DistState)
    (done : List (Route n)) := done.foldl (copy buf L H a b w) s

theorem physical_at {n} {L : AllToAllLayout n} (well : L.WellFormed) {H : Nat} (width : 0<H)
    (a b : Nat) (w : CellWrites) (s : DistState) (done : List (Route n)) (q : Route n) (i : Nat)
    (hi : i < L.count q.1 q.2*H) :
    (replay buf L H a b w s done).cell (dest buf L H b q i) =
      if q∈done then s.cell (source buf L H a q i) else s.cell (dest buf L H b q i) := by
  induction done generalizing s with
  | nil => simp [replay]
  | cons r rest ih =>
    change (replay buf L H a b w (copy buf L H a b w s r) rest).cell _ = _
    rw [ih]
    have src : (copy buf L H a b w s r).cell (source buf L H a q i) = s.cell (source buf L H a q i) :=
      copy_frame buf _ _ _ _ _ _ _ _ (fun _ _ eq => by exact buf.separate (congrArg Addr.region eq))
    by_cases same : q=r
    · subst r; by_cases later : q ∈ rest <;> simp [later,src,copy_hit buf _ _ _ _ _ _ _ hi]
    · have apart : ∀ k < L.count r.1 r.2*H, dest buf L H b q i ≠ dest buf L H b r k :=
        fun k hk eq => same (unique_dest buf well width hi hk eq).1
      simp [same,src,copy_frame buf _ _ _ _ _ _ _ _ apart]

/-- For an actual S4 delivery of this route, the memory on the right of
`step.deliver` is exactly the operation used in `replay`. The source is
sampled in the provided pre-delivery machine. -/
theorem delivery_memory {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites) (m : Machine)
    (q : Route n) (ticket old : Nat) :
    deliverMemory w m ⟨owner q,transfer buf L H a b q,ticket,none⟩
      ⟨.delivered (owner q),.add,1,.shmem .release⟩ old = copy buf L H a b w m.mem q := rfl

/-- Identify the pending entry selected by a real scheduler ticket. The ticket,
issuer and transfer identify the NBI operation even when fields repeat. -/
def Ticket {n} (L : AllToAllLayout n) (H a b : Nat) (os : List Outstanding) (id : Nat) (q : Route n) :=
  ∀ o ∈ os, o.start=id → o.owner=owner q ∧ o.transfer=transfer buf L H a b q ∧ o.values=none

theorem scheduler_delivery {P n} {l : Launch P} {s f : Config P} {id : Nat}
    (st : step l s (.delivery id) f) (L : AllToAllLayout n) (H a b : Nat) (q : Route n)
    (ticket : Ticket buf L H a b s.pending id q) : f.mem=copy buf L H a b l.cells s.mem q := by
  cases st with
  | @deliver pre post o bump old eq bind _ _ _ _ _ =>
    have mem : o∈s.pending := by rw [eq]; simp
    obtain ⟨owns,tr,vals⟩ := ticket o mem rfl
    obtain ⟨actor,t,start,snapshot⟩ := o
    dsimp only at owns tr vals
    subst actor; subst t; subst snapshot
    cases bind
    rfl

def headerLayout (n e : Nat) : AllToAllLayout n := AllToAllLayout.fixedSize n (e+1)

open HostLayout
open private before_mono from bench.dist.tutorials.T04.Proofs.HostLayout

theorem dispatch_definition (n e M H bank : Nat) (count : Nat → Nat → Nat) (q : Route n) :
    transfer payload (slotted n e M count) H 0 (bank*n*M) q =
    RoutedLaunch.dataTransfer Bool.false n M H bank (before (count q.1) (q.2.val*e))
      (rows e count q.1 q.2) 0 q.1 q.2 := by
  simp [transfer,RoutedLaunch.dataTransfer,RoutedLaunch.cells,payload,source,dest,owner,
    RoutedLaunch.actor,slotted,compact]

theorem combine_definition (n e M H bank : Nat) (count : Nat → Nat → Nat) (q : Route n) :
    transfer payload (slotted n e M count).transpose H (bank*n*M) 0 q =
    RoutedLaunch.dataTransfer Bool.true n M H bank 0 (rows e count q.2 q.1)
      (before (count q.2) (q.1.val*e)) q.1 q.2 := by
  simp [transfer,RoutedLaunch.dataTransfer,RoutedLaunch.cells,payload,source,dest,owner,
    RoutedLaunch.actor,slotted,compact,AllToAllLayout.transpose]

theorem header_definition (n e bank : Nat) (q : Route n) :
    transfer headers (headerLayout n e) 1 0 (bank*(n*e+n)) q =
    RoutedLaunch.headerTransfer n e bank q.1 q.2 := by
  simp [transfer,RoutedLaunch.headerTransfer,RoutedLaunch.cells,headerLayout,headers,source,dest,
    owner,RoutedLaunch.actor,AllToAllLayout.fixedSize]

/-- Observe one real BF16 payload cell through the S7 real-valued tensor view.
Use the exact `physical_at` equality when inspecting tags or non-finite values. -/
noncomputable def tensor {n H : Nat} (state : DistState) (region : RegionName) :
    RankTensor n (Nat × Fin H) :=
  fun rank pos => ((state.cell ⟨.global rank,region,pos.1*H+pos.2.val⟩).readAs .bf16).join.getD 0

/-- Restriction of signed `AllToAllV` to routes whose transfer is selected. -/
def On {n : Nat} {ι : Type} (L : AllToAllLayout n) (done : List (Route n))
    (send recv : RankTensor n (Nat × ι)) : Prop :=
  ∀ q ∈ done, ∀ i < L.count q.1 q.2, ∀ j, recv q.2 (L.recvOffset q.2 q.1+i,j) =
    send q.1 (L.sendOffset q.1 q.2+i,j)

theorem all_of_on {n : Nat} {ι : Type} {L : AllToAllLayout n} {done : List (Route n)}
    {send recv : RankTensor n (Nat × ι)} (covers : ∀ q, 0<L.count q.1 q.2 → q∈done)
    (partial_ : On L done send recv) : AllToAllV L send recv := by
  intro s d i hi j
  exact partial_ (s,d) (covers (s,d) (Nat.zero_lt_of_lt hi)) i hi j

private theorem word_bound {len i H : Nat} (row : i<len) (j : Fin H) : i*H+j.val<len*H :=
  lt_of_lt_of_le (show i*H+j.val<(i+1)*H by rw [Nat.succ_mul]; omega)
    (Nat.mul_le_mul_right H row)

private theorem tensor_at {n H : Nat} {L : AllToAllLayout n} (well : L.WellFormed) (width : 0<H)
    (a b : Nat) (w : CellWrites) (s : DistState) (done : List (Route n)) {q}
    (mem : q∈done) {i} (hi : i<L.count q.1 q.2) (j : Fin H) :
    tensor (replay payload L H a b w s done) "dst" q.2 (b+L.recvOffset q.2 q.1+i,j) =
    tensor s "src" q.1 (a+L.sendOffset q.1 q.2+i,j) := by
  have eq := physical_at payload well width a b w s done q (i*H+j.val) (word_bound hi j)
  rw [if_pos mem] at eq
  apply congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0)
  simpa only [source,dest,Nat.add_mul,Nat.add_assoc,payload] using eq

theorem reverse_wellFormed (n e M : Nat) (count : Nat → Nat → Nat) :
    (slotted n e M count).transpose.WellFormed := by
  apply AllToAllLayout.prefix_wellFormed _ (fun d i => before (count d) (i.val*e))
  · intro d i j le; exact before_mono _ (Nat.mul_le_mul_right e le)
  · intros; rfl
  · intros; exact le_rfl

theorem dispatch_on {n e M H bank : Nat} (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) (w : CellWrites) (s : DistState) (done : List (Route n)) :
    On (compact n e count) done (tensor (H:=H) s "src")
      (packed e M count bank (tensor (replay payload (slotted n e M count) H 0 (bank*n*M) w s done) "dst")) := by
  intro q mem i hi j
  unfold packed
  change (match (selected M (fun src => rows e count src q.2) n)[before (fun src => rows e count src q.2) q.1+i]? with
     | some off => _ | none => (0 : ℝ)) = _
  rw [selected_get M n q.1 i _ q.1.isLt hi]
  simpa only [slotted,compact,Nat.zero_add,Nat.add_assoc] using
    tensor_at (capacity n e M count cap) width 0 (bank*n*M) w s done mem hi j

theorem combine_on {n e M H bank : Nat} (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) (w : CellWrites) (s : DistState) (done : List (Route n)) :
    (slotted n e M count).WellFormed ∧
    On (compact n e count).transpose done (packed e M count bank (tensor (H:=H) s "src"))
      (tensor (replay payload (slotted n e M count).transpose H (bank*n*M) 0 w s done) "dst") := by
  refine ⟨capacity n e M count cap,?_⟩
  intro q mem i hi j
  unfold packed
  change _ = (match (selected M (fun src => rows e count src q.1) n)[before (fun src => rows e count src q.1) q.2+i]? with
     | some off => _ | none => (0 : ℝ))
  rw [selected_get M n q.2 i _ q.2.isLt hi]
  simpa only [slotted,compact,AllToAllLayout.transpose,Nat.zero_add,Nat.add_assoc] using
    tensor_at (reverse_wellFormed n e M count) width (bank*n*M) 0 w s done mem hi j


/-- The actual int32 receive-slot read used for expert counts and offsets.
Only fields proved equal to a nonnegative source word are used below. -/
def headerRead (s : DistState) (d address : Nat) : Nat :=
  ((s.cell ⟨.global d,"splits_dst",address⟩).readAs .int).getD 0 |>.toNat

noncomputable def headerAfter {n : Nat} (e bank : Nat) (w : CellWrites) (s : DistState) (done : List (Route n)) :=
  replay headers (headerLayout n e) 1 0 (bank*(n*e+n)) w s done

/-- Exact field-by-field readback, including the trailing original send start.
The last column is distinct from the expert count fields. -/
theorem header_field {n e bank : Nat} (w : CellWrites) (s : DistState) (done : List (Route n))
    (q : Route n) (j : Nat) (hj : j ≤ e) :
    (headerAfter e bank w s done).cell ⟨.global q.2,"splits_dst",HostLayout.headerWord n e bank q.1 j⟩ =
    if q∈done then s.cell ⟨.global q.1,"splits_src",q.2.val*(e+1)+j⟩
    else s.cell ⟨.global q.2,"splits_dst",HostLayout.headerWord n e bank q.1 j⟩ := by
  have h := physical_at headers (AllToAllLayout.fixedSize_wellFormed n (e+1)) (H:=1) (by decide)
    0 (bank*(n*e+n)) w s done q j (by simpa [AllToAllLayout.fixedSize] using hj)
  simpa [headerAfter,headerLayout,headers,source,dest,AllToAllLayout.fixedSize,HostLayout.headerWord] using h

/-- Source-side count words and m_st actually staged or supplied at delivery:
this predicate constrains no remote cells. -/
def HeaderInput (n e : Nat) (count : Nat → Nat → Nat) (s : DistState) : Prop :=
  ∀ q : Route n, ∀ j ≤ e, s.cell ⟨.global q.1,"splits_src",q.2.val*(e+1)+j⟩ =
    .of .int (if j<e then (count q.1 (q.2.val*e+j) : Int) else (before (count q.1) (q.2.val*e) : Int))

theorem header_value {n e bank} {count : Nat → Nat → Nat} {s : DistState}
    (staged : HeaderInput n e count s) (w : CellWrites) (done : List (Route n))
    {q : Route n} (mem : q∈done) {j : Nat} (hj : j≤e) :
    headerRead (headerAfter e bank w s done) q.2 (headerWord n e bank q.1 j) =
      if j<e then count q.1 (q.2.val*e+j) else before (count q.1) (q.2.val*e) := by
  unfold headerRead
  rw [header_field w s done q j hj,if_pos mem,staged q j hj]
  split <;> rfl

/-- Compact indexing of this sender depends on the length of each earlier
sender's slot, even if some lengths are zero. Later headers may be absent.
This requirement comes from host concatenation, not from signal visibility. -/
def HeaderPrefix {n} (done : List (Route n)) (q : Route n) : Prop :=
  ∀ sender : Fin n, sender.val ≤ q.1.val → (sender,q.2) ∈ done

open private before_add before_congr from bench.dist.tutorials.T04.Proofs.HostLayout

/-- Count columns and return trailer required for one host receive position. -/
def ReadPrefix {n} (e bank : Nat) (count read : Nat → Nat → Nat) (q : Route n) : Prop :=
  ∀ peer : Fin n, peer.val ≤ q.1.val → ∀ j ≤ e,
    read q.2 (headerWord n e bank peer j) =
      if j<e then count peer (q.2.val*e+j) else before (count peer) (q.2.val*e)

/-- Select a row using exactly the observed prefix of physical count columns. -/
theorem packed_at {n e M H bank} (count read : Nat → Nat → Nat)
    (q : Route n) (fields : ReadPrefix e bank count read q) (i : Nat) (hi : i<rows e count q.1 q.2)
    (j : Fin H) (v : RankTensor n (Nat × Fin H)) :
    hostPacked e M bank read v q.2 (before (fun src => rows e count src q.2) q.1.val+i,j) =
      v q.2 (bank*n*M+(q.1.val*M+i),j) := by
  let received (sender : Nat) := before
    (fun field => read q.2 (headerWord n e bank sender field)) e
  have intact (sender : Nat) (le : sender≤q.1.val) : received sender=rows e count sender q.2 := by
    let peer : Fin n := ⟨sender,lt_of_le_of_lt le q.1.isLt⟩
    rw [rows_from_fields]
    apply before_congr
    intro field smaller
    simpa [smaller] using fields peer le field (Nat.le_of_lt smaller)
  have prefixEq : before received q.1.val = before (fun src => rows e count src q.2) q.1.val :=
    before_congr _ (fun src earlier => intact _ (Nat.le_of_lt earlier))
  have found := selected_get M n q.1.val i received q.1.isLt (show i<received q.1.val by
    rw [intact _ (le_refl _)]; exact hi)
  rw [prefixEq] at found
  unfold hostPacked
  change (match (selected M received n)[before (fun src => rows e count src q.2) q.1.val+i]? with | some off => v q.2 (bank*n*M+off,j) | none => (0 : ℝ)) = _
  rw [found]

theorem packed_after_headers {n e M H bank} (count : Nat → Nat → Nat) (w : CellWrites)
    {s : DistState} (staged : HeaderInput n e count s) (done : List (Route n))
    (q : Route n) (prefixDone : HeaderPrefix done q) (i : Nat) (hi : i<rows e count q.1 q.2)
    (j : Fin H) (v : RankTensor n (Nat × Fin H)) :
    hostPacked e M bank (headerRead (headerAfter e bank w s done)) v q.2
      (before (fun src => rows e count src q.2) q.1.val+i,j) =
      v q.2 (bank*n*M+(q.1.val*M+i),j) := by
  apply packed_at count _ q _ i hi j v
  intro peer earlier field valid
  exact header_value staged w done (prefixDone peer earlier) valid

theorem dispatch_partial {n e M H bank} (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) (w : CellWrites) (s : DistState)
    (staged : HeaderInput n e count s) (data header : List (Route n)) (q : Route n)
    (got : q∈data) (prefixReady : HeaderPrefix header q) (i : Nat) (hi : i<rows e count q.1 q.2) (j : Fin H) :
    hostPacked e M bank (headerRead (headerAfter e bank w s header))
      (tensor (replay payload (slotted n e M count) H 0 (bank*n*M) w s data) "dst") q.2
      ((compact n e count).recvOffset q.2 q.1+i,j) =
      tensor s "src" q.1 ((compact n e count).sendOffset q.1 q.2+i,j) := by
  simp only [compact]
  rw [packed_after_headers count w staged header q prefixReady i hi j]
  simpa only [slotted,compact,Nat.zero_add,Nat.add_assoc] using
    tensor_at (capacity n e M count cap) width 0 (bank*n*M) w s data got hi j


/-- Counts at the actual host combine boundary need only the transmitted
prefix of headers for this route. -/
theorem read_return {n e bank} (pos : 0<e) (count read : Nat → Nat → Nat) (q : Route n)
    (fields : ReadPrefix e bank count read (q.2,q.1)) :
    let L := combine n e bank (read)
    L.count q.1 q.2 = rows e count q.2 q.1 ∧
    L.sendOffset q.1 q.2 = before (fun src => rows e count src q.1) q.2.val ∧
    L.recvOffset q.2 q.1 = before (count q.2) (q.1.val*e) := by
  have boundary (k : Nat) (le : k≤q.2.val+1) : before (flatCounts n e bank read q.1) (k*e) =
      before (fun p => rows e count p q.1) k := by
    induction k with
    | zero => simp [before]
    | succ k ih =>
      rw [Nat.succ_mul,before_add,ih (by omega),before,rows_from_fields]
      congr 1
      apply before_congr
      intro j hj
      unfold flatCounts
      rw [Nat.mul_comm k e,Nat.mul_add_div pos,Nat.div_eq_of_lt hj,Nat.add_zero,
          Nat.mul_add_mod,Nat.mod_eq_of_lt hj]
      let sender : Fin n := ⟨k,by have := q.2.isLt; omega⟩
      simpa [hj] using fields sender (by dsimp [sender]; omega) j (Nat.le_of_lt hj)
  dsimp only
  refine ⟨?_,boundary _ (by omega),?_⟩
  · change before _ ((q.2.val+1)*e)-before _ (q.2.val*e) = _
    rw [boundary _ (le_refl _),boundary _ (by omega),before,Nat.add_sub_cancel_left]
  · simpa [combine] using fields q.2 (le_refl _) e (le_refl e)

theorem combine_fields {n e bank} (pos : 0<e) (count : Nat → Nat → Nat)
    (w : CellWrites) {s : DistState} (staged : HeaderInput n e count s)
    (header : List (Route n)) (q : Route n) (available : HeaderPrefix header (q.2,q.1)) :
    let L := combine n e bank (headerRead (headerAfter e bank w s header))
    L.count q.1 q.2 = rows e count q.2 q.1 ∧
    L.sendOffset q.1 q.2 = before (fun src => rows e count src q.1) q.2.val ∧
    L.recvOffset q.2 q.1 = before (count q.2) (q.1.val*e) := by
  apply read_return pos count _ q
  intro peer earlier field valid
  exact header_value staged w header (available peer earlier) valid

/-- The actual return slice, its row count and its saved offset are read from
the delivered int32 header prefix. A delivered combine payload supplies the
matching original sender's row. -/
theorem combine_partial {n e M H bank} (pos : 0<e) (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) (w : CellWrites) (s : DistState)
    (staged : HeaderInput n e count s) (data header : List (Route n)) (q : Route n)
    (got : q∈data) (ready : HeaderPrefix header (q.2,q.1)) :
    let read := headerRead (headerAfter e bank w s header)
    let L := combine n e bank read
    (slotted n e M count).WellFormed ∧ ∀ i < L.count q.1 q.2, ∀ j : Fin H,
    tensor (replay payload (slotted n e M count).transpose H (bank*n*M) 0 w s data) "dst"
      q.2 (L.recvOffset q.2 q.1+i,j) =
    hostPacked e M bank read (tensor s "src") q.1 (L.sendOffset q.1 q.2+i,j) := by
  obtain ⟨len,src,dst⟩ := combine_fields (bank:=bank) pos count w staged header q ready
  dsimp only
  refine ⟨capacity _ _ _ _ cap,?_⟩
  intro i hi j
  rw [len] at hi
  rw [src,dst]
  have packed := packed_after_headers (M:=M) (bank:=bank) count w staged header (q.2,q.1) ready i hi j (tensor s "src")
  dsimp only at packed
  rw [packed]
  simpa only [slotted,compact,AllToAllLayout.transpose,Nat.zero_add,Nat.add_assoc] using
    tensor_at (reverse_wellFormed n e M count) width (bank*n*M) 0 w s data got hi j

/-- Memory on the two ports involved in this transfer. The abstract CellWrites
interface specifies cells; unrelated interpreter state is not observed. -/
def SamePorts (s t : DistState) : Prop :=
  ∀ p : Addr, p.region=buf.src ∨ p.region=buf.dst → s.cell p=t.cell p

private theorem copy_congr {n} (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites)
    (s t : DistState) (q : Route n) (same : SamePorts buf s t) :
    SamePorts buf (copy buf L H a b w s q) (copy buf L H a b w t q) := by
  intro p seen
  by_cases hit : ∃ k < L.count q.1 q.2*H, p=dest buf L H b q k
  · obtain ⟨k,h,rfl⟩ := hit
    rw [copy_hit buf _ _ _ _ _ _ _ h,copy_hit buf _ _ _ _ _ _ _ h]
    exact same _ (Or.inl rfl)
  · have away : ∀ k < L.count q.1 q.2*H, p≠dest buf L H b q k := fun k hk ef => hit ⟨k,hk,ef⟩
    rw [copy_frame buf _ _ _ _ _ _ _ _ away,copy_frame buf _ _ _ _ _ _ _ _ away]
    exact same p seen

private theorem separate_frame {n} (other : Buffers) (L : AllToAllLayout n) (H a b : Nat) (w : CellWrites)
    (s : DistState) (q : Route n) (src_ : buf.src≠other.dst) (dst_ : buf.dst≠other.dst) :
    SamePorts buf (copy other L H a b w s q) s := by
  intro p seen
  apply copy_frame
  intro k _ eq
  have ed := congrArg Addr.region eq
  rcases seen with h|h
  · exact src_ (h.symm.trans ed)
  · exact dst_ (h.symm.trans ed)

/-- The data and header deliveries in their actual interleaving. Left is a
payload route; right is a split-header route. -/
noncomputable def mixed {n} (L : AllToAllLayout n) (H a b e bank : Nat) (w : CellWrites)
    (s : DistState) (events : List (Sum (Route n) (Route n))) :=
  events.foldl (fun acc ev => match ev with
    | .inl q => copy payload L H a b w acc q
    | .inr q => copy headers (headerLayout n e) 1 0 (bank*(n*e+n)) w acc q) s

theorem mixed_ports {n} (L : AllToAllLayout n) (H a b e bank : Nat) (w : CellWrites)
    (s : DistState) (events : List (Sum (Route n) (Route n))) :
    SamePorts payload (mixed L H a b e bank w s events) (replay payload L H a b w s (events.filterMap Sum.getLeft?)) ∧
    SamePorts headers (mixed L H a b e bank w s events) (headerAfter e bank w s (events.filterMap Sum.getRight?)) := by
  suffices lift : ∀ x y z, SamePorts payload x y → SamePorts headers x z →
      SamePorts payload (mixed L H a b e bank w x events) (replay payload L H a b w y (events.filterMap Sum.getLeft?)) ∧
      SamePorts headers (mixed L H a b e bank w x events) (headerAfter e bank w z (events.filterMap Sum.getRight?)) from
    lift s s s (fun _ _ => rfl) (fun _ _ => rfl)
  induction events with
  | nil => exact fun _ _ _ py hz => ⟨py,hz⟩
  | cons event tail ih =>
    intro x y z py hz
    cases event with
    | inl q =>
      apply ih
      · exact copy_congr payload _ _ _ _ _ _ _ _ py
      · intro p fld
        exact (separate_frame headers payload L H a b w x q (by decide) (by decide) p fld).trans (hz p fld)
    | inr q =>
      apply ih
      · intro p fld
        exact (separate_frame payload headers (headerLayout n e) 1 0 (bank*(n*e+n)) w x q
          (by decide) (by decide) p fld).trans (py p fld)
      · exact copy_congr headers _ _ _ _ _ _ _ _ hz

/-- A finite interval of the real scheduler after staging. The recorded
choices are actual steps. Other events are permitted when both source and
destination ports retain their cells. This is a conditional description of
a delivery interval, independent of host return or signed completion. -/
inductive DeliveryInterval {P n} (l : Launch P) (L : AllToAllLayout n) (H a b e bank : Nat) :
    Config P → List (Sum (Route n) (Route n)) → Config P → Prop where
  | nil (s) : DeliveryInterval l L H a b e bank s [] s
  | data {s t f id q events} (actual : step l s (.delivery id) t)
      (selected : Ticket payload L H a b s.pending id q)
      (tail : DeliveryInterval l L H a b e bank t events f) :
      DeliveryInterval l L H a b e bank s (.inl q::events) f
  | header {s t f id q events} (actual : step l s (.delivery id) t)
      (selected : Ticket headers (headerLayout n e) 1 0 (bank*(n*e+n)) s.pending id q)
      (tail : DeliveryInterval l L H a b e bank t events f) :
      DeliveryInterval l L H a b e bank s (.inr q::events) f
  | frame {s t f choice events} (actual : step l s choice t)
      (payload_ : SamePorts payload t.mem s.mem) (headers_ : SamePorts headers t.mem s.mem)
      (tail : DeliveryInterval l L H a b e bank t events f) :
      DeliveryInterval l L H a b e bank s events f

/-- Concrete final cells of a scheduler interval match the ordered effects,
including interleaved steps that preserve the staged/observed ports. -/
theorem interval_ports {P n} {l : Launch P} {L : AllToAllLayout n} {H a b e bank : Nat}
    {s f : Config P} {events} (interval : DeliveryInterval l L H a b e bank s events f) :
    SamePorts payload f.mem (replay payload L H a b l.cells s.mem (events.filterMap Sum.getLeft?)) ∧
    SamePorts headers f.mem (headerAfter e bank l.cells s.mem (events.filterMap Sum.getRight?)) := by
  suffices lift : ∀ x y, SamePorts payload s.mem x → SamePorts headers s.mem y →
      SamePorts payload f.mem (replay payload L H a b l.cells x (events.filterMap Sum.getLeft?)) ∧
      SamePorts headers f.mem (headerAfter e bank l.cells y (events.filterMap Sum.getRight?)) from
    lift s.mem s.mem (fun _ _ => rfl) (fun _ _ => rfl)
  induction interval with
  | nil => exact fun _ _ pa he => ⟨pa,he⟩
  | @data s t f id q tail actual ticket _ ih =>
    intro x y pa he
    have m := scheduler_delivery payload actual L H a b q ticket
    apply ih
    · rw [m]; exact copy_congr payload _ _ _ _ _ _ _ _ pa
    · intro p hp
      rw [m]
      exact (separate_frame headers payload L H a b l.cells s.mem q (by decide) (by decide) p hp).trans (he p hp)
  | @header s t f id q tail actual ticket _ ih =>
    intro x y pa he
    have m := scheduler_delivery headers actual (headerLayout n e) 1 0 (bank*(n*e+n)) q ticket
    apply ih
    · intro p hp; rw [m]
      exact (separate_frame payload headers _ 1 0 (bank*(n*e+n)) l.cells s.mem q
        (by decide) (by decide) p hp).trans (pa p hp)
    · rw [m]; exact copy_congr headers _ _ _ _ _ _ _ _ he
  | frame actual pf hf _ ih =>
    intro x y pa he
    exact ih x y (fun p hp => (pf p hp).trans (pa p hp)) (fun p hp => (hf p hp).trans (he p hp))

#axiomsClean interval_ports

private theorem port_header {s t : DistState} (eq : SamePorts headers s t) : headerRead s=headerRead t := by
  funext d address
  unfold headerRead
  rw [eq _ (Or.inr rfl)]

private theorem port_dst {n H} {s t : DistState} (eq : SamePorts payload s t) :
    tensor (n:=n) (H:=H) s "dst"=tensor t "dst" := by
  funext d pos
  unfold tensor
  rw [eq _ (Or.inr rfl)]

/-- Read the occupied compact row in the *actual final memory* of a scheduled
dispatch interval containing the selected route and its necessary headers. -/
theorem scheduled_dispatch {P n e M H bank} (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) {l : Launch P} {s f : Config P}
    {events} (observed : DeliveryInterval l (slotted n e M count) H 0 (bank*n*M) e bank s events f)
    (staged : HeaderInput n e count s.mem) (q : Route n) (got : q∈events.filterMap Sum.getLeft?)
    (ready : HeaderPrefix (events.filterMap Sum.getRight?) q) (i : Nat) (hi : i<rows e count q.1 q.2) (j : Fin H) :
    hostPacked e M bank (headerRead f.mem) (tensor f.mem "dst") q.2
      ((compact n e count).recvOffset q.2 q.1+i,j) =
    tensor s.mem "src" q.1 ((compact n e count).sendOffset q.1 q.2+i,j) := by
  obtain ⟨p,h⟩ := interval_ports observed
  rw [port_header h,port_dst p]
  exact dispatch_partial width count cap l.cells s.mem staged _ _ q got ready i hi j

/-- The returning payload is read from the combine sender's own staged source.
The host obtains packet sizes and original return addresses from the previous
dispatch's actual final header cells. The intervals have independent initial
images and may use different launch/writer implementations. -/
theorem scheduled_combine {P Q n e M H bank} (ep : 0<e) (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) {dispatch : Launch P} {combineLaunch : Launch Q}
    {s f : Config P} {c g : Config Q} {sent back}
    (phase : DeliveryInterval dispatch (slotted n e M count) H 0 (bank*n*M) e bank s sent f)
    (return_ : DeliveryInterval combineLaunch (slotted n e M count).transpose H (bank*n*M) 0 e bank c back g)
    (staged : HeaderInput n e count s.mem) (q : Route n) (got : q∈back.filterMap Sum.getLeft?)
    (ready : HeaderPrefix (sent.filterMap Sum.getRight?) (q.2,q.1)) :
    let L := combine n e bank (headerRead f.mem)
    (slotted n e M count).WellFormed ∧ ∀ i < L.count q.1 q.2, ∀ j : Fin H,
    tensor g.mem "dst" q.2 (L.recvOffset q.2 q.1+i,j) =
    hostPacked e M bank (headerRead f.mem) (tensor c.mem "src") q.1 (L.sendOffset q.1 q.2+i,j) := by
  obtain ⟨_,headers_⟩ := interval_ports phase
  obtain ⟨cells,_⟩ := interval_ports return_
  dsimp only
  rw [port_header headers_,port_dst cells]
  obtain ⟨size,src,dst⟩ := combine_fields (bank:=bank) ep count dispatch.cells staged _ q ready
  refine ⟨capacity _ _ _ _ cap,?_⟩
  intro i hi j
  rw [size] at hi
  rw [src,dst]
  have view := packed_after_headers (M:=M) (bank:=bank) count dispatch.cells staged _ (q.2,q.1) ready i hi j (tensor c.mem "src")
  dsimp only at view
  rw [view]
  simpa only [slotted,compact,AllToAllLayout.transpose,Nat.zero_add,Nat.add_assoc] using
    tensor_at (reverse_wellFormed n e M count) width (bank*n*M) 0 combineLaunch.cells c.mem _ got hi j

#axiomsClean scheduled_dispatch
#axiomsClean scheduled_combine
#print_trust_assumptions scheduled_dispatch
#print_trust_assumptions scheduled_combine

/-- The host reads its int32 header and BF16 data from one memory after any
interleaving of the selected dispatch deliveries. -/
theorem dispatch_mixed {n e M H bank} (width : 0<H) (count : Nat → Nat → Nat)
    (cap : ∀ s d : Fin n, rows e count s d ≤ M) (w : CellWrites) (s : DistState)
    (staged : HeaderInput n e count s) (events : List (Sum (Route n) (Route n))) (q : Route n)
    (got : q∈events.filterMap Sum.getLeft?) (ready : HeaderPrefix (events.filterMap Sum.getRight?) q)
    (i : Nat) (hi : i<rows e count q.1 q.2) (j : Fin H) :
    let out := mixed (slotted n e M count) H 0 (bank*n*M) e bank w s events
    hostPacked e M bank (headerRead out) (tensor out "dst") q.2
      ((compact n e count).recvOffset q.2 q.1+i,j) =
    tensor s "src" q.1 ((compact n e count).sendOffset q.1 q.2+i,j) := by
  dsimp only
  generalize hn : mixed (slotted n e M count) H 0 (bank*n*M) e bank w s events = out
  obtain ⟨py,hz⟩ := mixed_ports (slotted n e M count) H 0 (bank*n*M) e bank w s events
  rw [hn] at py hz
  rw [port_header hz,port_dst py]
  exact dispatch_partial width count cap w s staged _ _ q got ready i hi j

#axiomsClean dispatch_mixed

#axiomsClean combine_partial
#print_trust_assumptions dispatch_partial
#print_trust_assumptions combine_partial

#axiomsClean dispatch_partial
#axiomsClean dispatch_on
#axiomsClean combine_on
#axiomsClean physical_at
end VeriTile.Bench.T04.Delivered
