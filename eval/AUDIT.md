# Dataset audit (30 cases)

Every document-based case (c01-c18) was re-read against `backend/documents`; each expected answer
and each cited source document was checked against the exact sentence in that document, and every
`evidence` string was verified to occur in its cited document (scripted, 0 missing).
The 6 unanswerable cases (c25-c30) were confirmed absent: no occurrence of parental, maternity,
enterprise, berlin, phone, mobile, salary, ceo, price or pricing anywhere in the documents.
The 6 tool cases (c19-c24) are answered by `eval/stub_backend.py` data, not by the documents.

Result: **no wrong expected answers or sources found; no cases changed.**
Notes: c25 and c28 are deliberate near-misses (PTO exists but parental leave does not; Tier 2 SLA
exists but phone support does not). Cases were drafted by Claude and checked by Claude, not by a
human, so "hand-verified" must not be claimed until a person has read them.

Metric fix made during this audit: `decline_correct` used to treat any answer containing
"does not mention..." as a decline, which mis-scored correct long answers. It now counts only the
canonical decline sentence or a short reply (<220 chars) saying the information is missing.
