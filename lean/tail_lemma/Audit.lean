import HQSWTailLemma

/-!
# Axiom Audit for `HQSWTailLemma`

Verifies that EVERY theorem in `HQSWTailLemma` depends on at most `[propext, Quot.sound]`
(or zero axioms) — strictly zero `sorryAx`, zero `Lean.ofReduceBool`, zero `Classical.choice`.
-/

#print axioms HQSWTailLemma.LOF.convex_sq
#print axioms HQSWTailLemma.LOF.convex_inv
#print axioms HQSWTailLemma.LOF.convex_inv_sq

#print axioms HQSWTailLemma.lemma1_panel0_ode_algebra
#print axioms HQSWTailLemma.lemma1_classical_ode_equiv
#print axioms HQSWTailLemma.lemma1_beta_inf_identity

#print axioms HQSWTailLemma.lemma2_mellin_norm_closed_form
#print axioms HQSWTailLemma.lemma2_mellin_norm_gt_one
#print axioms HQSWTailLemma.lemma2_weight_ratio_poly
#print axioms HQSWTailLemma.lemma2_operator_formula_algebra
#print axioms HQSWTailLemma.lemma2_tail_inverse_norm_bound

#print axioms HQSWTailLemma.lemma3_kernel_positivity
#print axioms HQSWTailLemma.lemma3_weight_lower_bound
#print axioms HQSWTailLemma.lemma3_velocity_deviation_identity
#print axioms HQSWTailLemma.lemma3_nonlocal_exponent_neg
#print axioms HQSWTailLemma.lemma3_Z1_t2t_assembly

#print axioms HQSWTailLemma.lemma4_block_triangular_TF
#print axioms HQSWTailLemma.lemma4_block_triangular_TT
#print axioms HQSWTailLemma.lemma4_fubini_rationalization
#print axioms HQSWTailLemma.lemma4_remainder_R_nonneg
#print axioms HQSWTailLemma.lemma4_remainder_R_upper
#print axioms HQSWTailLemma.lemma4_weighted_tail_norm_assembly

#print axioms HQSWTailLemma.lemma5_panel_denoms_pos
#print axioms HQSWTailLemma.lemma5_panel0_ibp_bound

#print axioms HQSWTailLemma.lemma6_denominator_taylor_identity
#print axioms HQSWTailLemma.lemma6_denominator_lower_bound
#print axioms HQSWTailLemma.lemma6_majorant_rational_rewrite
#print axioms HQSWTailLemma.lemma6_S_convex
#print axioms HQSWTailLemma.lemma6_radii_interval_closure

#print axioms HQSWTailLemma.Witnesses.witness_section1_and_5_exponents
#print axioms HQSWTailLemma.Witnesses.witness_mellin_param_regime
#print axioms HQSWTailLemma.Witnesses.witness_amplitude_gauge_consistency
#print axioms HQSWTailLemma.Witnesses.witness_tail_coupling_contraction
#print axioms HQSWTailLemma.Witnesses.witness_panel0_highfreq_N28
#print axioms HQSWTailLemma.Witnesses.witness_radii_polynomial_closure
