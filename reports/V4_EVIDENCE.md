# CareFund V4 — point recovery evidence (2026-12-31)

This candidate preserves V3 LightGBM/DINOv2 weights and its reported historical CV, and does not claim a newly trained model, a shelter partnership, donations, or a judge score.

## Implemented and measured

- Separate simulated gifts from external payments; the external page shows no verified funds or progress. No payment amount is claimed to be transferred to a provider. Recipients, amount and currency must be checked there. A domain allowlist does not authenticate a beneficiary.
- Reject misleading URL variants and the listing domain as a payment provider; bound shared hash length and normalize text fields. Treat malformed storage as empty, bound gift entries, and report storage failure.
- Neutralize spreadsheet formula cells, cap quantity at the model's 20-pet bound, cache the labels needed offline. Describe surplus as conditional on disclosed donor agreement. Label counterfactual savings non-causal and explain the open-ended adoption band.
- Local Node tests: 19/19 targeted checks; 20 parity profiles (max probability deviations 1.52e-6 with photo, 1.62e-6 without; no new training).
- Replayed 150 exported starter-data profiles: RM110,865 total, 36 high-risk pets. At 100 vs 150 vs 365-day open-band budgeting caps: RM89,914 / 110,865 / 200,959. These are scenario outputs, not measured costs or donations. The open band is not a true observed duration.
- Browser smoke test script exists but execution was blocked by missing Chromium executable; no mobile/accessibility or end-to-end checkout pass claimed.

## Research-to-change trace

1. Zadeh et al., *Pet analytics: Predicting adoption speed of pets from their online profiles*, Expert Systems with Applications (2022), https://doi.org/10.1016/j.eswa.2022.117596 — motivates text/profile modeling. Independent paper, not CareFund validation.
2. Janke et al., *Risk factors affecting length of stay of cats in an animal shelter* (2017), https://doi.org/10.1016/j.prevetmed.2017.10.007 — motivates survival/censoring methodology. Exact event times and competing outcomes are not present in the existing five-class source. Do not invent days for right-censored pets.
3. OWASP payment gateway and webhooks guidance: https://cheatsheetseries.owasp.org/cheatsheets/Third_Party_Payment_Gateway_Integration_Cheat_Sheet.html and https://cheatsheetseries.owasp.org/cheatsheets/Webhook_Security_Cheat_Sheet.html — verified provider callback, amount/currency/order binding, replay safety and durable reconciliation. The static site deliberately does not claim this production backend is deployed.
4. Reddit r/nonprofit discussion https://www.reddit.com/r/nonprofit/comments/1cgjlav — anecdotal concern about restricted donations. Inspired clearer surplus consent; not legal advice or independent shelter feedback.
5. Quora search was blocked; no Quora claims or evidence included.
6. Organizer https://secure.petfinder.my/mobile/kaggle_aifurgood.htm — public reproducible notebook, fresh-input demo, short video and 1,500-word writeup; no scraping/querying live PetFinder site.

## Remaining evidence gates

- Independent shelter reviewers and real-world outcomes: collect voluntary, documented, permissioned feedback and actual outcomes; no public solicitation or fabricated reviews.
- Actual payment reconciliation: authorized shelter/provider account, test credentials, signed webhook, persistent event IDs, provider API verification, beneficiary verification, refunds and donor consent. Avoid card data. A sandbox run does not demonstrate money raised.
- Multi-device QA: execute browser smoke tests plus real mobile, offline, screen reader and keyboard tests. Photo path needs model assets and independent verification.
- Newer matched outcomes require authorized data with event dates/censoring; do not scrape PetFinder. Use temporal held-out validation and competing-risk analysis when observations exist.
- Final publish checklist: attach public notebook under Project Files, verify anonymous access, public demo, <=3 min video with captions, <=1500 words, and links. Update Kaggle only after candidate passes and baseline is preserved.
- Judging scores are assigned externally. Prior 85/100 estimate is not official; no claimed 100/100.
