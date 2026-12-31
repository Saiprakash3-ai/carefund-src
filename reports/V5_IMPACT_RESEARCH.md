# CareFund V5: impact and viability research
Date: 31 December 2026. Research evidence and scenario tests, not independent CareFund adoption or donation outcomes.

## Research-backed market fit

| Evidence | What it supports | What it does not prove |
| --- | --- | --- |
| Second Chance Animal Society, Malaysia: https://www.secondchance.com.my/contribute/ | Existing individual dog sponsorship (RM50/month), one-off RM200 neutering contribution, shelter-wide gift option | CareFund conversion, partner status, universal shelter costs |
| SPCA Selangor GivePaws: https://spcaselangor.give.asia/givepaws | Vet/vendor payment, case review, updates and monthly giving | CareFund's own identity verification, actual fund transfers |
| RescueLink Malaysia: https://www.rescuelink.my/ | Direct beneficiary fundraising and separate platform support, as described on their public page | Financial audit of the service or CareFund affiliation |
| Faunalytics https://faunalytics.org/development-data-and-the-psychology-of-giving/ and https://doi.org/10.1111/csp2.534 | Mixed evidence for donation uplift from highlighting a single animal; A/B test instead of claiming effect | Causal uplift from CareFund's goals |
| M+R 2025 https://2025.mrbenchmarks.com/website-performance.html and https://2025.mrbenchmarks.com/key-findings.html | Mobile donor UX and recurring support deserve attention (8% mobile and 11% desktop main donation page conversion benchmark, not cold reach) | Malaysia-specific CareFund conversion or monthly retention |
| M+R 2026 https://mrbenchmarks.com/wp-content/uploads/2026/04/Benchmarks-Infographic-Mini-Zine.pdf | Monthly giving represented 27% of sample online revenue; desktop/mobile 11%/8% conversion | A CareFund adoption or donation effect |
| Reddit: https://www.reddit.com/r/AnimalRescue/comments/1qpada7 and https://www.reddit.com/r/rescuedogs/comments/15z1hj9 | Donor concerns about authenticity and incomplete verification; design for transparent beneficiary checks | Verified prevalence of scams, representative survey or an independent CareFund review |
| Quora | Access blocked by robots.txt, no information claimed | Any Quora-derived evidence |

## Product viability changes
- V4 deliberately separates simulated from externally processed gifts; V5 adds a browser-local editable scenario calculator in the About tab. No new backend, tracking, payment setup or paid API.
- Acquisition uses 900 unique donor visitors plus 100 rescuers in the first month. A 5,000-person outreach reach scenario is distinct and should not be called 1,000 users. Month 2 onwards assume distinct new cohorts plus returning donors, so annual projections require more traffic.
- Repeat donors voluntarily return to make a new gift (not a subscription). No recurring billing, no provider integration and no assumed automatic renewal. Repeat share/retention are assumptions. Actual cash flow depends on settlement and refunds. Gross, provider fees, net to rescuer and hosting are separated; platform contributions are not guaranteed and not taken from restricted shelter funds.
- Primary provider rates (consumer FPX), checked from https://main.billplz.com/pricing and https://www.toyyibpay.com/pricing-plans/: Billplz Basic RM1.25, ToyyibPay Standard RM1, Santai RM0 for eligible nonprofit organizations. Santai has a longer stated settlement (next 10 business days). B2B, cards, wallet and automatic-deduction fees differ; provider approval, terms and actual charges must be checked. No accounts were opened and no payments made.

## Quantitative evidence (scenario, no observed gifts)
900 unique donor visitors, RM63 gift, Billplz Basic RM1.25 fee, no repeat support:
| Conversion | Expected gifts | Gross RM | Net RM | Hosting assumption RM |
| --- | ---: | ---: | ---: | ---: |
| 0% | 0 | 0 | 0 | 5 |
| 1% | 9 | 567 | 555.75 | 5 |
| 2% | 18 | 1,134 | 1,111.50 | 5 |
| 8% | 72 | 4,536 | 4,446 | 5 |

Base net at 2% covers approximately 1% of the demo cohort's RM110,865 predicted fundraising requirement per month. That is a feasibility gap, not a claim the shelter actually needs this amount. At RM63 per gift net RM61.75, ~1,796 gifts would cover the entire estimated goal before any other expenses; at 2% conversion this requires ~89,800 unique donor visitors. Do not imply that 1,000 users can fund the entire demo cohort.

Separate exploratory repeat-support scenario: 900 new unique donor visitors every month, 2% conversion, 10% choose RM50 voluntary monthly gift, 90% month-to-month repeat assumption; other donors give RM63 once. Month 1 net RM1,088.10, month 12 net RM1,630.02, 12-month net RM16,867.19. Annual hosting RM60 at RM5/month, separate from net shelter gifts. No retention or conversion values observed. This scenario requires fresh monthly acquisition plus returning supporters; it does not represent 1,000 annual users.

## Impact assessment protocol
1. Participant discovery: recruit two or more independent, consenting shelter staff/rescuers to assess actual tasks. Do not claim affiliation with the examples above. Use an authorized pet record or clearly fictional cases; compare manual cost estimation against CareFund, task time, amount differences, appropriateness, trust and comprehension of uncertainty.
2. Donor trust: randomized usability tasks comparing the generic donation ask with an AI-costed page and disclosure; measure completion, correct recipient identification and understanding of simulated vs real payments. Do not solicit real gifts in a research demo.
3. Verified fundraising experiment (after authorized partner onboarding): randomly allocate unique visitors, 2% vs 3% conversion ~3,800 per arm at two-sided 5% significance and 80% power; count only provider-verified settled payments net of refunds, define cost-per-acquired donor, report both absolute lift and confidence intervals. Treat return gifts separately.
4. Production integrity: review permissioned shelter registration/contact and payee, restrict campaign IDs, store provider-signed events and reconcile amount/currency/recipient, handle duplicate events and refund/reallocation consent. Allow donors to opt out of repeat support, and publish regular anonymized progress updates.
5. Welfare: prioritize by care needs without denying support to fast-adopting pets or using breed/age as a reason for exclusion. Report all pets, not just successful campaigns; monitor subgroup calibration and model errors. Predicted savings are associations, not interventions proven to shorten stays.

## Rubric implications
This improves evidence of a credible route from product use to funding, realistic low-cost financial assumptions and donor trust. Research is not an independent CareFund pilot. Remaining: reviewer responses, real donation results, provider reconciliation, independent browser validation and final verified public submission. Do not assign an official or guaranteed 30/30.

Reproduce: node tests/v5_impact.test.js (15 checks), node tests/v4_regression.test.js, node tests/parity.test.js. No new training or live donations. Full browser run remains pending (local Chromium unavailable).
