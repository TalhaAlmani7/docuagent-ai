# Sample clinic documents — the demo corpus

These 5 documents are the corpus DocuAgent answers questions about.
They were written in our own words for this project. **Bright Smile
Dental Clinic is fictional** — the name, address, phone number, plan
names and prices are sample values for the demo, not a real clinic's
information. Do not copy a real clinic's private files here.

1. `appointment-policy.md` — booking, cancellation (24 h), no-show rule, late arrival, walk-ins.
2. `services-and-prices.md` — check-up, cleaning, fillings, root canal, whitening, extraction, X-ray, braces.
3. `insurance.md` — direct-billing partners, what is covered, pre-authorisation.
4. `hours-and-location.md` — opening hours, address, contact, parking, after-hours emergencies.
5. `new-patient-form.md` — what to bring, the form, first-visit flow, privacy.

## Golden evaluation set

`golden.jsonl` has 18 question / expected-document / expected-answer
triples, each grounded in exactly one of the 5 documents above.
`GET /eval` runs the live ask path over all 18 and reports the
citation hit rate. Add new questions here when you add documents —
every new fact in the corpus needs at least one golden question.

## Growing the corpus

To add a document: write it as `.md` (or `.pdf` / `.txt`), then either
upload it with `POST /documents` or drop it in this folder and call
`POST /documents/ingest-samples`. Keep documents short and factual:
one topic per file, numbers written out, no copied text from real
clinic websites.
