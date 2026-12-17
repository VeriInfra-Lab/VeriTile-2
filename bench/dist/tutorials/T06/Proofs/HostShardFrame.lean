import bench.dist.tutorials.T06.Proofs.HostShardScatter

/-! #1531. The T06 native stream preserves all cells outside its exact
write footprint, including at intermediate points of the execution. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Tests.E2ReadsFromDetermined (appendRuns')
open FullHost (k11Lane)
open LocalReduction (node localRank)
open ShardReaders (output offset)

/-- Compared with the launch input, including its already initialized
flags, markers and input tensors. The exceptions are individual slots. -/
def Framed (g : Shape) (m : DistState) (f : Config Nat) : Prop :=
  ∀ p : Addr, (∀ a, ¬ Producer g p a) →
    (∀ n d s, p ≠ NativeWorld.flag n d s) →
    (∀ e (u : Contribution g.size), p ≠ scatter e u) →
    (∀ e (u : Slice g.size), p ≠ result e u) →
    (∀ u : Slice g.size, p ≠ own u) →
    (∀ r (j : Fin g.size), p ≠ Shard.dest r g.size j) →
    (∀ r (u : Coordinate g.rows g.cols), p ≠ output r (offset u)) →
    f.mem.cell p = m.cell p

/-- Only the stream markers and the native two-by-two flag words can
be written at issue. The K12 packet writes at delivery. -/
private def listed (g : Shape) : Event → Prop
  | .access .. => False
  | .bump ⟨.word p,_,_,_⟩ =>
      (∃ a, Producer g p a) ∨ ∃ n d s, p = NativeWorld.flag n d s
  | _ => True

private theorem event_in_path {gs seg pc s h t k x}
    (eq : (path seg gs).next pc s = .emitGroup h t k) (mem : x ∈ h :: t) :
    x.event ∈ logOf gs := by
  simp only [path] at eq
  cases atPc : gs[pc]? with
  | none => rw [atPc] at eq; cases eq
  | some group =>
    rcases group with ⟨v,w⟩
    rw [atPc] at eq
    cases eq
    exact List.mem_flatMap.mpr ⟨_,List.mem_of_getElem? atPc,List.mem_map_of_mem mem⟩

private theorem listed_issue {g : Shape} {x}
    (issue : (launch g).EmitsWithin (fun _ _ => True) x) : listed g x.event := by
  obtain ⟨a,pc,s,h,t,k,_,eq,mem⟩ := issue
  cases classify g a with
  | off _ _ idle => rw [idle] at eq; cases eq
  | nativeLane r e u =>
    have native : (launch g).program (k11Lane r e u) =
        path (FullHost.roleSeg g.tma (.k11 r e u)) (FullHost.roleGroups (.k11 r e u)) := by
      rw [(participants g r e u).2]
      change (FullHost.launch g.tma g.w).program (FullHost.agentOf (.k11 r e u)) = _
      simp [FullHost.launch,FullHost.roleOf_agentOf,path]
      rfl
    rw [native] at eq
    have hit := event_in_path eq mem
    simp only [FullHost.roleGroups,FullHost.k11BodyGroups] at hit
    simp only [FullHost.k11Arrive,FullHost.k11Wait] at hit
    split at hit
    · rename_i lt
      simp [logOf,FullHost.k11Send,FullHost.k11Recv] at hit
      rcases hit with h|h|h|h|h|h|h|h <;> rw [h] <;> first
        | exact True.intro
        | exact Or.inl ⟨_,Producer.returned r e u⟩
        | exact Or.inr ⟨node r,⟨u.val,lt⟩,localRank r,rfl⟩
        | exact Or.inr ⟨node r,localRank r,⟨u.val,lt⟩,rfl⟩
    · simp [logOf] at hit
      rcases hit with h|h|h|h <;> rw [h] <;> first
        | exact True.intro
        | exact Or.inl ⟨_,Producer.returned r e u⟩
  | reader r i pos lt =>
    rw [(reader g r i pos lt).2] at eq
    simp only [Shape.suffix,WholeGrid.launch,WholeGrid.script_reader_pos _ _ _ r pos lt] at eq
    cases pc with
    | zero => cases eq; cases List.mem_singleton.mp mem; exact True.intro
    | succ => simp at eq
  | mainActor r =>
    rw [(hosts g r).2.1] at eq
    have hit := event_in_path eq mem
    simp [logOf] at hit
    rcases hit with h|h|h|h <;> rw [h] <;> first
      | exact True.intro
      | exact Or.inl ⟨_,Producer.start r _⟩
  | red r =>
    rw [(hosts g r).2.2.2] at eq
    have hit := event_in_path eq mem
    simp [logOf] at hit
    rcases hit with h|h|h|h|h <;> rw [h] <;> first
      | exact True.intro
      | exact Or.inl ⟨_,Producer.reduced r⟩
      | exact Or.inl ⟨_,Producer.copied r⟩
  | sender r =>
    rw [(issuer g r).2] at eq
    have hit := event_in_path eq mem
    split at hit <;> simp [logOf] at hit
    · rcases hit with h|h|h|h <;> rw [h] <;> first
        | exact True.intro
        | exact Or.inl ⟨_,Producer.submitted r⟩
    · rcases hit with h|h|h <;> rw [h] <;> first
        | exact True.intro
        | exact Or.inl ⟨_,Producer.submitted r⟩
  | proxy r =>
    rw [(proxy g r).2] at eq
    have hit := event_in_path eq mem
    simp [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks] at hit
    rcases hit with h|h|h|h|h|h|h|h <;> rw [h] <;> first
      | exact True.intro
      | exact Or.inl ⟨_,Producer.released r⟩

private theorem issued_cell {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a s xs z vs} (grp : FireGroup (launch g) a s xs z vs)
    (sub : ∀ o ∈ z.history, o ∈ f.history) {p : Addr}
    (noMarker : ∀ a, ¬ Producer g p a) (noFlag : ∀ n d s, p ≠ NativeWorld.flag n d s) :
    z.mem.cell p = s.mem.cell p := by
  have off {q : Addr} (allowed : (∃ a, Producer g q a) ∨ ∃ n d s, q = NativeWorld.flag n d s) :
      p ≠ q := by
    rintro rfl
    rcases allowed with ⟨a,who⟩ | ⟨n,d,s,hit⟩
    · exact noMarker a who
    · exact noFlag n d s hit
  induction grp with
  | nil => rfl
  | @cons old x mem pend v tail _ _ _ _ _ fire rest ih =>
    have seen : Occurrence.issued a x ∈ f.history := by
      apply sub
      rw [Shape.fireHistory rest]
      exact List.mem_append_left _ (List.mem_append_right _ (.head _))
    have ok : listed g x.event := by
      have cls : (launch g).Closed (fun _ _ => True) := ⟨by simp,by simp⟩
      have tr : (x.actor,x.event) ∈ f.trace := List.mem_filterMap.mpr ⟨_,seen,rfl⟩
      rcases Run.sources_within cls run _ tr with ⟨y,hy,eq⟩ | ⟨_,t,_,_,eq⟩
      · rw [(Prod.mk.inj eq).2]; exact listed_issue hy
      · rw [(Prod.mk.inj eq).2]; exact True.intro
    rw [ih sub]
    cases fire with
    | store | update => exact False.elim ok
    | bump a b old read =>
      rcases b with ⟨c,op,n,mode⟩
      cases c
      case word =>
        exact (launch g).cells.read_other _ _ p (.of .nat (op.apply old n)) (off ok)
      all_goals rfl
    | discardAdd a q value mode old =>
      exact (launch g).cells.read_other _ q p (.of .nat (old + value)) (off ok)
    | _ => rfl

private theorem copy_frame (w : CellWrites) (s : DistState) (p : Addr)
    (xs : List (Addr × MemCell)) (off : ∀ v, (p,v) ∉ xs) :
    (xs.foldl (fun acc (q,v) => w.put acc q v) s).cell p = s.cell p := by
  induction xs generalizing s with
  | nil => rfl
  | cons pair xs ih =>
    rcases pair with ⟨q,v⟩
    rw [List.foldl_cons,ih _ (fun v h => off v (.tail _ h))]
    exact w.read_other _ _ _ _ (by rintro rfl; exact off v (.head _))

/-- Every finite prefix of either dispatch frames all cells outside the
native flags, stream markers, scatter and partial sums, local and remote
packet slots and in-bounds outputs. No completion or numeric premises. -/
theorem frame_of_run {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f) :
    Framed g m f := by
  intro p noMarker noFlag noScatter noResult noOwn noDest noOutput
  have go {s z ds ps} (seen : Run (launch g) ((launch g).initial m) ps s)
      (rest : Run (launch g) s ds z) : z.mem.cell p = s.mem.cell p := by
    induction rest generalizing ps with
    | nil => rfl
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply Eq.trans (ih pre)
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        apply Segment.frame (code.symm ▸ (sound g).footprints a pc) success
        intro wr
        cases kind with
        | scatter _ e _ _ eq =>
          rw [eq] at wr
          obtain ⟨u,_,hu⟩ := wr
          exact noScatter e u hu.symm
        | early r _ _ eq =>
          rw [eq] at wr
          obtain ⟨j,hj⟩ := wr
          exact noResult 0 (r,j) hj.symm
        | late r _ _ eq =>
          rw [eq] at wr
          rcases wr with ⟨j,hj⟩|⟨j,hj⟩
          · exact noResult 1 (r,j) hj.symm
          · exact noOwn (r,j) hj.symm
        | read r _ _ _ eq =>
          rw [eq] at wr
          obtain ⟨u,_,hu⟩ := wr
          exact noOutput r u hu
        | idle eq => rw [eq] at wr; cases wr
      | fire _ _ grp => exact issued_cell pre grp (fun _ h => h) noMarker noFlag
      | @deliver before after o b oldValue out bound =>
        obtain ⟨r,_,packet⟩ := pending_kind seen (o := o) (by rw [out]; simp)
        rw [packet,WholeGrid.packet_completion] at bound
        cases bound
        apply copy_frame (launch g).cells old.mem p
          (o.transfer.dst.zip (o.values.getD (o.transfer.src.map old.mem.cell)))
        intro v h
        have dst : p ∈ o.transfer.dst := (List.of_mem_zip h).1
        rw [packet,WholeGrid.packet_dst] at dst
        obtain ⟨j,hj,eq⟩ := List.mem_map.mp dst
        exact noDest r ⟨j,List.mem_range.mp hj⟩ eq.symm
  exact go (.nil _) run

#axiomsClean event_in_path
/--
info: Trust assumptions used by event_in_path:
  none
-/
#guard_msgs in
#print_trust_assumptions event_in_path

#axiomsClean listed_issue
/--
info: Trust assumptions used by listed_issue:
  none
-/
#guard_msgs in
#print_trust_assumptions listed_issue

#axiomsClean issued_cell
/--
info: Trust assumptions used by issued_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_cell

#axiomsClean copy_frame
/--
info: Trust assumptions used by copy_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_frame

#axiomsClean frame_of_run
/--
info: Trust assumptions used by frame_of_run:
  none
-/
#guard_msgs in
#print_trust_assumptions frame_of_run

end VeriTile.Bench.T06.HostShard.Stream
