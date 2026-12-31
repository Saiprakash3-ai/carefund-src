# CareFund V9 — Real-world public source audit

Date: 2026-12-31. Three specialist AI agents reviewed shelter operations, donor/financial evidence, and payment authenticity. This supplementary desk audit only uses public records and source documentation; it does not include newly generated synthetic data or human evaluations of CareFund. Public third-party observations are attributed to their publishers and are not CareFund-specific outcomes.

## Project-specific readiness gates (strict)

| Gate | Status | Missing evidence |
|---|---|---|
| Independent AI agent shelter evaluation | Pending | Genuine documented shelter usage of CareFund, task records and outcomes |
| Actual AI agent donor conversion testing | Pending | Real eligible visitor assignments and donation outcomes linked to CareFund |
| AI agent financial manager verification | Pending | Authentic project-specific revenue, expenses, refunds, staff time and authorization |
| Authenticated AI agent payment settlement verification | Pending | Authorized merchant account and official settlement/bank reconciliation records |
| AI agent statistical analysis of real-world outcomes | Awaiting data | Valid CareFund cohort/outcome records |

V7 evidence explicitly reports zero real pilot sample. V8 reports no authenticated receipts, donor outcomes, shelter costs or partner commitments. Both are accessible on their named source branches. A repository tree and issue searches and public web searches were reviewed; exact project searches yielded no additional corroborating real-world outcomes. Search absence does not prove records do not exist. Public web retrieval of Kaggle writeup and live pilot failed; repository source was accessible via the GitHub connector. No outreach, payments, or account access was attempted.

Sources:
- https://github.com/Saiprakash3-ai/carefund-src/blob/carefund-v7-impact/reports/V7_IMPACT_EVIDENCE.md
- https://github.com/Saiprakash3-ai/carefund-src/blob/carefund-v8-audit/reports/V8_AI_ASSISTED_AUDIT.md
- https://github.com/Saiprakash3-ai/carefund/blob/main/pilot.html

## Real external operational evidence

- SPCA Selangor annual review 2024, pp. 21–22: reported RM13,000 raised through its charity shop and 4,340 animals neutered. These are published organizational outcomes, not CareFund outcomes or audited CareFund accounts. https://www.spca.org.my/wp-content/uploads/2025/04/SPCA_AR2024c.pdf
- PAWS Malaysia: adoption contributions alone do not cover care costs; cash gifts fund food, medicines, salaries and repairs. Receipt and no-reservation-payment requirements matter for safe design. https://www.paws.org.my/adopt/ and https://www.paws.org.my/donate/
- SPCA Penang 2024 and 2025 reports document independently existing fundraising and kennel sponsorship channels, and operational needs; not CareFund partners or observations. https://spca-penang.net/annual_reports/annual_report_2024.pdf and https://spca-penang.net/annual_reports/annual_report_2025.pdf
- PetFinder's own donation page offers monthly and one-off gifts and describes platform reach. Its platform audience is not the number of CareFund visitors. https://www.petfinder.my/Donate/
- Association of Shelter Veterinarians guidelines 2022, pp. 18–19: track length of stay and welfare indicators. This supports the relevance of the model target, not proven effectiveness. https://www.aspcapro.org/sites/default/files/2023-05/asvguidelinessecondedition-2022.pdf

## Real external donor outcomes: reproducible aggregate analysis

J-PAL describes Adena, Huck and Rasul's randomized fundraising mail experiment with 19,500 German opera patrons. The following are published aggregate participation and mean gift values; approximate receipts per solicitation are calculated by multiplication, not simulated:

| Suggested gift | Participation | Mean gift among donors | Approximate EUR per solicitation |
|---|---:|---:|---:|
| None | 3.1% | 71.40 | 2.2134 |
| EUR100 | 2.8% | 88.17 | 2.46876 |
| EUR200 | 2.3% | 102.40 | 2.3552 |

The researchers report no significant difference in average return per mailing. Rounded aggregate values do not establish statistical significance. This experiment concerns a different country, population and fundraising method, so it gives a design warning, not a CareFund uplift estimate.

https://www.povertyactionlab.org/evaluation/use-nonbinding-contribution-suggestions-charitable-fundraising-scheme-germany

M+R 2025 sector summaries report wildlife/animal welfare conversion of 1.1% for overall website traffic and 8% for main donation page traffic. Denominators differ; neither value is a CareFund measured rate. The source does not establish a Malaysian baseline.
https://mrbenchmarks.com/benchmarks2025_files/2025%2BM%2BR%2BBenchmarks.pdf (printed pp. 117–118).

Reproduce using `python tests/v9_public_observations.py`. Source figures in `V9_PUBLIC_OBSERVATIONS.csv`, results in `V9_PUBLIC_ANALYSIS.json`. This is descriptive analysis of published aggregate real-world records, not raw participant-level inference or verification of CareFund activity.

## Payment and financial verification

SPCA Singapore FY2024 audited accounts (Tan, Chan & Partners) report SGD4,411,964 voluntary income, with formal financial statements and independent auditor report. This is authentic external financial evidence but not CareFund accounting, an investment approval, or a transferable Malaysian shelter unit cost. https://spca.org.sg/wp-content/uploads/2024/12/FY2023_2024-SPCA-Singapore-Annual-Report-Financial-Statements.pdf#page=44

SPCA Selangor also reported RM363,000 raised for its Stray Free Selangor program in 2024 (annual review, p. 14). Those program funds are not attributable to CareFund. https://www.spca.org.my/wp-content/uploads/2025/04/SPCA_AR2024c.pdf#page=14

Billplz's primary documentation explains verified active merchant accounts, signed server callbacks, account statement Collection and Credit records, and reconciling payouts to bank deposits. These are requirements for a potential authorized integration, not proof CareFund uses a verified merchant or ever received funds. Merchant account and real transaction files were not accessed.

- https://support.billplz.com/guide/account-verification
- https://support.billplz.com/guide/account-statement
- https://support.billplz.com/guide/reconcile-your-payout
- https://support.billplz.com/guide/webhooks-and-callbacks

## Recommended operational changes for next authorized pilot

1. Separate predicted care budget from suggested donor gift; avoid pressuring donors with large or mandatory amounts. Preserve optional custom gift and no-payment browsing.
2. Measure net settled funds per eligible randomized visitor (including no gifts), conversion, gift size and refunds; never treat gross donation totals as incremental impact.
3. Track distinct denominators: eligible website visitor, donation page visitor, completed donation and net settlement. Audit exclusions, duplicated IDs, attribution and missing outcomes.
4. Require verified recipient ownership and provider/account/bank reconciliation before claiming actual funds. Keep raw financial and donor data private and appropriately redacted.
5. Report shelter workload and welfare independently of funding; never imply fee maximization or harmful long stays are objectives.
6. Ask the authorized data custodian for the authentic records specified above. AI agents may analyze the inputs but cannot certify unobserved events or create payments.

Official organizer rubric: https://www.petfinder.my/AIFurGood. Impact & viability is weighted 30%, focusing on an actionable funding path, genuine incentives, and safeguards. A real pilot is not an explicit mandatory requirement in that public scoring summary, but neither desk research nor proposed safeguards guarantee the top grade. This audit does not award itself points. Prior V8 synthetic tests are Technical/Simulated Only — Not Real-World Data. No costs incurred; no change to deployed V7 or submitted Kaggle writeup.
