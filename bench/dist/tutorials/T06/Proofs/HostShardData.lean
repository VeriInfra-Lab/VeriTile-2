import bench.dist.tutorials.T06.Proofs.HostShardNative
import bench.dist.tutorials.T06.Proofs.WholeGrid

/-! Unsigned #1536 stage 2. Materialize physical scatter slices from all
four input tensors. Each local reduction invokes the quoted ring reader on
a reindexed view of its own two-sender slice. We specialize the tunable
host field num_reduction_sms to -1, so both local calls use the uncapped
wrapper grids. Each whole scatter and local sweep is a single data segment
in the ordered schedule, without a separate claim about interleaving
individual local tiles. -/
namespace VeriTile.Bench.T06.HostShard
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate senders)
open LocalReduction
open WholeGrid (GlobalWords GlobalValues)
open ShardReaders (index offset slot)
noncomputable section

abbrev InputsAt (n : Nat) := Fin 4 × Fin 4 × Fin n
abbrev Contribution (n : Nat) := Fin 4 × Fin 2 × Fin n
abbrev Slice (n : Nat) := Fin 4 × Fin n

def input {n} (i : InputsAt n) : Addr :=
  ⟨.global i.1, "input", i.2.1.val*n + i.2.2⟩

def scatter {n} (e : Fin 2) (i : Contribution n) : Addr :=
  ⟨.global i.1, "scatter", (target i.1 e).val*(2*n) + (i.2.1.val*n + i.2.2)⟩

def pull {n} (e : Fin 2) (i : Contribution n) : InputsAt n :=
  (rankAt (node i.1) i.2.1,rankAt (target i.1 e) (localRank i.1),i.2.2)

def result {n} (e : Fin 2) (i : Slice n) : Addr :=
  ⟨.global i.1, "rs_per_node", (target i.1 e).val*n + i.2⟩

def own {n} (i : Slice n) : Addr := slot i.1 (node i.1) n i.2

def insert {ι : Type} (addr : ι → Addr) (v : ι → MemCell) (s : DistState) : DistState :=
  open Classical in {s with cell := fun p => if h : ∃ i, addr i = p then v h.choose else s.cell p}

theorem get {ι : Type} {addr : ι → Addr} (inj : Function.Injective addr) (v : ι → MemCell)
    (s : DistState) (i : ι) : (insert addr v s).cell (addr i) = v i := by
  have h : ∃ j, addr j = addr i := ⟨i,rfl⟩
  simp only [insert,dif_pos h]
  rw [inj h.choose_spec]

theorem frame {ι : Type} {addr : ι → Addr} {v : ι → MemCell} {s : DistState} {p : Addr}
    (off : ∀ i, addr i ≠ p) : (insert addr v s).cell p = s.cell p := by
  simp [insert,not_exists.mpr off]

theorem pair_inj {n k} {a b : Fin k} {i j : Fin n} (h : a.val*n+i.val = b.val*n+j.val) :
    a = b ∧ i = j := by
  have eq : finProdFinEquiv (a,i) = finProdFinEquiv (b,j) := by
    apply Fin.ext
    change i.val + n*a.val = j.val + n*b.val
    simpa [Nat.mul_comm,Nat.add_comm] using h
  exact Prod.mk.inj (finProdFinEquiv.injective eq)

theorem input_inj (n : Nat) : Function.Injective (@input n) := by
  rintro ⟨r,d,i⟩ ⟨s,e,j⟩ eq
  have rank : r.val = s.val := Space.global.inj (congrArg Addr.space eq)
  obtain ⟨rfl,rfl⟩ := pair_inj (a := d) (b := e) (i := i) (j := j) (congrArg Addr.offset eq)
  rw [Fin.ext rank]

theorem scatter_inj (n : Nat) {e e' : Fin 2} {i j : Contribution n}
    (eq : scatter e i = scatter e' j) : i = j ∧ e = e' := by
  rcases i with ⟨r,d,k⟩; rcases j with ⟨s,m,l⟩
  have rank : r.val = s.val := Space.global.inj (congrArg Addr.space eq)
  have : r = s := Fin.ext rank
  subst s
  let ix (a : Fin 2) (u : Fin n) : Fin (2*n) := ⟨a.val*n+u.val,by
    have le := Nat.mul_le_mul_right n a.isLt
    rw [Nat.succ_mul] at le
    omega⟩
  obtain ⟨te,dl⟩ := pair_inj (a := target r e) (b := target r e') (i := ix d k) (j := ix m l)
    (congrArg Addr.offset eq)
  obtain ⟨rfl,rfl⟩ := pair_inj (a := d) (b := m) (i := k) (j := l) (congrArg Fin.val dl)
  exact ⟨rfl,by fin_cases r <;> fin_cases e <;> fin_cases e' <;> first | rfl | contradiction⟩

theorem result_inj (n : Nat) {e e' : Fin 2} {i j : Slice n}
    (eq : result e i = result e' j) : i = j ∧ e = e' := by
  rcases i with ⟨r,k⟩; rcases j with ⟨s,l⟩
  have rank : r.val = s.val := Space.global.inj (congrArg Addr.space eq)
  have : r = s := Fin.ext rank
  subst s
  obtain ⟨te,rfl⟩ := pair_inj (a := target r e) (b := target r e') (i := k) (j := l)
    (congrArg Addr.offset eq)
  exact ⟨rfl,by fin_cases r <;> fin_cases e <;> fin_cases e' <;> first | rfl | contradiction⟩

theorem own_inj (n : Nat) : Function.Injective (@own n) := by
  rintro ⟨r,k⟩ ⟨s,l⟩ eq
  have : r = s := Fin.ext (Space.global.inj (congrArg Addr.space eq))
  subst s
  obtain ⟨_,rfl⟩ := pair_inj (a := node r) (b := node r) (i := k) (j := l) (congrArg Addr.offset eq)
  rfl

theorem src_eq (r : Fin 4) {n} (j : Fin n) : Shard.source r n j = result 0 (r,j) := by
  simp [Shard.source,result,target,node,Nat.add_comm]

variable {rows cols : Nat}

def coord (j : Fin (rows*cols)) := (@finProdFinEquiv rows cols).symm j

theorem index_eq (u : Coordinate rows cols) : index u = finProdFinEquiv u := by
  apply Fin.ext
  change u.1.val * cols + u.2.val = u.2.val + cols * u.1.val
  ac_rfl

theorem coord_index (u : Coordinate rows cols) : coord (index u) = u := by
  rw [index_eq]; exact Equiv.symm_apply_apply _ _

theorem index_coord (j : Fin (rows*cols)) : index (coord j) = j := by
  rw [index_eq]; exact Equiv.apply_symm_apply _ _

def initial (x : GlobalWords rows cols) (ambient : DistState) : DistState :=
  let s := SourceStages.setup (fun _ _ => FP.Value.zero .bf16) ambient
  insert (@input (rows*cols)) (fun i => bf16Payload (x i.1 i.2.1 (coord i.2.2))) s

def copied (n : Nat) (e : Fin 2) (s : DistState) : DistState :=
  insert (@scatter n e) (fun i => s.cell (input (pull e i))) s

def pseudo (r : Fin 4) := rankAt (localRank r) 0

def view (n : Nat) (r : Fin 4) (e : Fin 2) (s : DistState) : DistState :=
  {s with cell := fun p => s.cell ⟨.global r,"scatter",(target r e).val*(2*n)+p.offset⟩}

def decoded (tma : Bool) (rows cols : Nat) (e : Fin 2) (s : DistState) (i : Slice (rows*cols)) :
    Option Word := do
  let u := coord i.2
  let f ← ShardReaders.execute tma (pseudo i.1) rows cols (ShardReaders.owner tma u)
    (view (rows*cols) i.1 e s)
  (f.read "output" i.2).read .bf16

def reduced (tma : Bool) (rows cols : Nat) (e : Fin 2) (s : DistState) : DistState :=
  insert (@result (rows*cols) e) (fun i =>
    bf16Payload ((decoded tma rows cols e s i).getD (FP.Value.zero .bf16))) s

def copyOwn (n : Nat) (s : DistState) : DistState :=
  insert (@own n) (fun i => s.cell (result 1 i)) s

def words (x : GlobalWords rows cols) (e : Fin 2) (r : Fin 4) (j : Fin (rows*cols)) :=
  expected (fun a b => x a b (coord j)) r e

def Placed (x : GlobalWords rows cols) (e : Fin 2) (s : DistState) : Prop :=
  ∀ i : Contribution (rows*cols), readBF16 (s.cell (scatter e i)) =
    some (x (pull e i).1 (pull e i).2.1 (coord i.2.2))

theorem decode (tma : Bool) {x : GlobalWords rows cols} {e s} (h : Placed x e s)
    (r : Fin 4) (j : Fin (rows*cols)) :
    decoded tma rows cols e s (r,j) = some (words x e r j) := by
  let v (q : Fin 2) := x (rankAt (node r) q) (rankAt (target r e) (localRank r)) (coord j)
  let mem := view (rows*cols) r e s
  have placed (q : Fin 2) : readBF16 (mem.cell
      (slot (pseudo r) q (rows*cols) (offset (coord j)))) = some (v q) := by
    have eq : offset (coord j) = j.val := congrArg Fin.val (index_coord j)
    rw [eq]
    exact h (r,q,j)
  have quote_ : ∃ f, ShardReaders.execute tma (pseudo r) rows cols
      (ShardReaders.owner tma (coord j)) mem = some f ∧
      (f.read "output" (offset (coord j))).read .bf16 =
        some (addWords [v (ShardReaders.other (ShardReaders.node (pseudo r))),v (ShardReaders.node (pseudo r))]) := by
    cases tma
    · exact ShardReaders.k14_output (pseudo r) _ mem v placed
    · exact ShardReaders.k13_output (pseudo r) _ mem v placed
  obtain ⟨f,run_,value⟩ := quote_
  rw [show offset (coord j) = j.val from congrArg Fin.val (index_coord j)] at value
  change (ShardReaders.execute tma (pseudo r) rows cols (ShardReaders.owner tma (coord j)) mem).bind
    (fun f => (f.read "output" j).read .bf16) = _
  rw [run_,Option.bind_some,value]
  fin_cases r <;> rfl

theorem reduce_at (tma : Bool) {x : GlobalWords rows cols} {e s} (h : Placed x e s)
    (r : Fin 4) (j : Fin (rows*cols)) :
    (reduced tma rows cols e s).cell (result e (r,j)) = bf16Payload (words x e r j) := by
  unfold reduced
  rw [get (fun _ _ eq => (result_inj _ eq).1)]
  simp [decode tma h]

#axiomsClean decode
#print_trust_assumptions decode

end
end VeriTile.Bench.T06.HostShard
