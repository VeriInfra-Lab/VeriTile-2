import VeriTile.Meta.KernelRfl
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1491). Unit and negative tests for the shared proof-side
`VeriTile.Meta.KernelRfl` (`kernel_rfl`) tactic. -/

namespace VeriTile.Tests.MetaKernelRfl

theorem closed_nat_eq : 2 + 3 = 5 := by
  kernel_rfl

theorem free_var_nat_eq (n : Nat) : n + 0 = n := by
  kernel_rfl

private abbrev ReducibleEq (a b : Nat) : Prop := a = b

theorem whnf_reducible_eq (n : Nat) : ReducibleEq (n + 0) n := by
  kernel_rfl

theorem rejects_non_equality : True := by
  fail_if_success kernel_rfl
  trivial

/-- error: (kernel) declaration type mismatch, 'VeriTile.Tests.MetaKernelRfl._example' has type
  1 = 1
but it is expected to have type
  1 = 2 -/
#guard_msgs in
example : 1 = 2 := by
  kernel_rfl

#axiomsClean closed_nat_eq
#axiomsClean free_var_nat_eq
#axiomsClean whnf_reducible_eq
#axiomsClean rejects_non_equality

#print_trust_assumptions closed_nat_eq
#print_trust_assumptions free_var_nat_eq
#print_trust_assumptions whnf_reducible_eq

end VeriTile.Tests.MetaKernelRfl
