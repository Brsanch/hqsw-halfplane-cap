# AI usage log

Logging began 2026-12-04. AI use before this date was not logged; this file makes no claims about earlier work. Disclosures for pre-2026-12-04 work must be written separately and confirmed by the author.

Rules for this log are in the repo's agent file (AGENTS.md / CLAUDE.md), section "AI usage and research integrity".

Entry format: date | model(s) / tool(s) | task | scope (files, sections, results touched) | commit(s)

## Entries
- 2026-12-05 | Claude Opus 5.5 (Claude Code) | Integrate the rigorous Part-I rebuild into v3.0: resolve the merge of hqsw-part1-audit-fixes, diagnose and adopt the adaptive F_bar_env enclosure, switch Part II/III consumers to the certified centre z_bar_exact | scripts/verify_all.py, scripts/skeptic_part1_pointwise_a025.py, lean/REDUCTION_STATUS.md (merge resolution); scripts/certify_coupled_a025.py (cherry-picked author change + wording); scripts/certify_part2_lyapunov_riesz.py, scripts/part3_c4_ball_5panel_iv.py (centre source); comment/metadata text in scripts/analytic_iv_bounds.py, scripts/certify_part2_unconditional_morse0.py, scripts/certify_part3_nonlinear_blowup.py. No certificate regenerated, no parameter/tolerance/margin changed, no paper/README edits. | da90846, 88a3f29, 67a0cfc
