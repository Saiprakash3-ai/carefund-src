# CareFund V7 — impact evidence and implementation
**Status:** research-backed prototype and synthetic reconciliation tests, not a shelter partnership or actual donation outcomes. 31 Dec 2026.

## Why pay?
Malaysia has existing mechanisms for pet-specific giving: [PAWS](https://www.paws.org.my/sponsor/) supports animal care until adoption, pools fees and provides updates; [Second Chance](https://www.secondchance.com.my/contribute/) offers RM 50 monthly sponsorship and RM 200 neutering sponsorship; [SPCA Selangor](https://www.spca.org.my/donation-form/) offers one-off/monthly donations and receipt handling; [GivePaws](https://spcaselangor.give.asia/givepaws) emphasizes case verification, evidence, campaign updates and direct vendor payments. These are demand proxies, not CareFund partnerships or measured willingness to pay. CareFund adds individualized budgeting, a prioritized triage list and a local evidence lab. A shelter may use its existing approved payment provider; no platform cut, no real recurring mandate, no automatic funds transfer. Optional platform support is a simulated feature; production requires separately agreed sponsorship or a separately disclosed opt-in provider flow. Platform revenue actually measured: RM 0.

[Mejia et al. (2019)](https://doi.org/10.1111/poms.13014) studied emergency crowdfunding transparency and found updates/certification linked with donations, with experimental support for updates. External context, not measured impact in Malaysia. [M+R 2025](https://2025.mrbenchmarks.com/key-findings.html) reports 5% growth in monthly revenue in 2024, versus flat one-time giving; use as direction only, not as a local conversion baseline. Anecdotal [Reddit Malaysia](https://www.reddit.com/r/malaysia/comments/xrlgkp) discussion describes limited shelter manpower/capacity; self-selected and not representative. Quora was inaccessible to research; no claims sourced there.

## Unit economics
900 distinct monthly donor visitors and 100 rescuers in month 1; flat RM 1.25 fee ([Billplz](https://main.billplz.com/pricing), check live terms); RM 5 hosting allowance plus RM 40 assumed staff time, e.g. two hours at RM 20/hour; modeled refund share of gross; fees retained on refunds. Illustrative expectations, not integer observed counts. The RM 45 cost is separate from shelter gifts and may need independent funding.

| Case | Conversion | Gift | Refunded gross | Gross | Net gifts | After assumed admin |
|---|---:|---:|---:|---:|---:|---:|
| Downside | 0.5% | RM30 | 10% | RM135 | RM115.88 | RM70.88 |
| Base | 2% | RM63 | 3% | RM1,134 | RM1,077.48 | RM1,032.48 |
| Upside | 4% | RM80 | 1% | RM2,880 | RM2,806.20 | RM2,761.20 |
| Zero conversion | 0% | RM63 | 0% | RM0 | RM0 | −RM45 |

ToyyibPay [pricing](https://www.toyyibpay.com/pricing-plans/) has RM1 B2C FPX Standard; zero-fee nonprofit-only Santai subject to eligibility, longer settlement. Do not assume free for all; card onboarding/yearly fees are out of scope. No payment has been made. Fundraising is not booked platform revenue.

## Pilot protocol
1. Obtain independent, voluntary shelter participation and consent; verify payee and costs with official provider records. Compare budgeting time/errors on authorized cases; no testimonials until supplied.
2. Pre-register random assignment of unique eligible visitors to existing generic donation link vs CareFund goal-specific page. Same beneficiary and channel; freeze time window and adverse-event monitoring. Primary conversion is unique visitors with at least one settled gift positive after refunds; secondary net funds per visitor after fees/refunds, staff burden, and follow-up donation retention. Provider statements are authoritative; no card details or identity in the analysis tool.
3. Sample planning: 2% vs 3%, two-sided alpha .05, 80% power, independent proportions approximation gives 3,826 per arm. Clustered/repeat traffic, attrition and multiplicity may require more; no causal conclusion solely from meeting sample target. Newcombe hybrid score interval with Wilson limits for independent proportions.
4. Reconciliation uses integer sen, pseudonymous visitor/receipt IDs, no duplicate receipts or cross-arm IDs, excludes sandbox/pending/failed and fully refunded donations from conversion, retains fees on refunded settled receipts. Local-only analysis is NOT receipt authentication. Publish aggregate JSON only with authorization; do not upload raw exports. Real pilot sample currently zero; synthetic examples explicitly labeled.
5. Production: shelter verifies identity and payment destination before publishing; authorized weekly updates and clear surplus consent; provider fraud checks, refund/reconciliation and rate limits; no bot-resistant identity guarantee from browser-only controls. No fundraising claim until pilot measured.

## Evidence
`node tests/v7_pilot.test.js` 23/23 tests passing locally. Existing V6 54 browser + 70 regression/parity checks precede this candidate. No new ML training, real gifts or adoption outcomes.
