# CareFund V8: Impact and viability — technical evidence supplement

Date: 2026-12-31. Base: V7 commit ba448e8091269ee4d9f768fbd61ee924392baf38.

**Provenance:** Three AI-assisted desk reviews (shelter workflow, economics, payment safety) and reproducible local synthetic tests. No independent human reviewers, real donor outcomes, shelter partner commitments, authenticated payment receipts, or measured shelter costs were obtained. This is a supplemental assessment, not a demonstration of achieved social impact. No score is awarded here.

## What was completed

- Staff pilot analysis: paired task durations, errors, ease, counterbalanced order, withdrawals, duplicate and invalid rows. Six synthetic checks pass. Blank template: V8_BLANK_STAFF_PILOT.csv. Collect consent separately and use pseudonymous identifiers; avoid personal data.
- Donor cohort audit: derive arm denominators from supplied roster; reject duplicates, unassigned or wrong-arm receipt records and records linked to missing outcomes. Seven synthetic checks pass. Blank template: V8_BLANK_ASSIGNMENT_ROSTER.csv. This verifies consistency, not the truth or randomization of uploaded data.
- Study design: 100,000 seeded binomial replications in five scenarios. For 3,826 per arm and assumed rates 2% vs 3%, positive interval fraction 80.655%, two-sided rejection 80.655%, interval coverage 95.005%; under equal 2% rates, rejection 5.015%. At 100 per arm, positive interval fraction 3.465%, two-sided rejection 3.75%. Lower assumed baseline and imbalance reduce power. No clustering or attrition modeled.
- Financial stress: projected monthly net RM70.88 downside, RM1,032.48 base with 900 eligible visits and RM45 cost. Higher assumed staff cost RM338.33 gives downside -RM222.46; 225 visits with lower conversion yields -RM16.03. Incremental net is -RM45 if no conversion uplift, rather than claiming gross donations as added value. A one-percentage-point conversion gain yields projected RM493.74 incremental net at baseline gift/refund assumptions. These are hypothetical values, not accounting records.
- Payment safety review: V7 client-side link validation and local receipt parsing are not merchant authentication, payment settlement, or proof that a transaction occurred. A user-entered receipt with valid shape can pass. Client throttling cannot replace server-side controls. No payment was made.
- Existing V7 technical baseline: local parity and V4/V5/V6/V7 regression checks passed; V7 evidence run: https://github.com/Saiprakash3-ai/carefund-src/actions/runs/52974440353.

## Reproduce locally

From repository root, use Python 3 (NumPy required for power simulation) and Node.js:
```sh
python tests/v8_staff_eval.py
node tests/v8_assignment_audit.js
python tests/v8_economics.py
python tests/v8_synthetic_power.py
```

Results: V8_SYNTHETIC_POWER.json and V8_ECONOMIC_STRESS.json. All rows used for self-testing are synthetic. The blank templates contain no participant records.

## Real-world evidence still needed

1. Recruit consenting independent shelter staff. Pre-register a paired comparison with counterbalanced order; record completion, errors, ease, time, and feedback. Report all incomplete and withdrawn tasks without inventing feedback.
2. With authorized shelter and donor consent, run a randomized donation-page comparison using mutually exclusive assignments and eligible unique visitors. Freeze enrollment/analysis rules and observation horizon. Reconcile all enrolled visitors, missing outcomes, settled payments and refunds. Report conversion difference in percentage points with confidence interval, and missing-outcome sensitivity. 7,652 visitors would take approximately 8.5 months at 900 eligible unique visitors per month, if that rate is confirmed; a smaller pilot can establish feasibility but not equivalent power.
3. Have authorized shelter finance staff confirm staffing time and costs, actual payment fees, refunds and incremental donation outcomes. Report gross donations separately from incremental net benefit and uncertainty. Do not assume projected margin is measured profit.
4. An authorized merchant administrator must independently verify account ownership and match pseudonymous transaction references to official provider settlement records, amounts, currency, dates and refunds/chargebacks. Keep private payment records off public GitHub and Kaggle; publish redacted aggregate evidence only. Do not collect credentials or payment card information.
5. Publish transparent human study outcomes when available with limitations; do not describe AI-assisted checks as independent humans. The technical supplement can be reviewed now, but it cannot establish real-world efficacy or guarantee a judging score.

Existing V7 deployment and Kaggle writeup remain unchanged by this supplement.
