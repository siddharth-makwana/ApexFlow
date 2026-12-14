# Answer-quality rubric (for the LLM judge and for the human labels)

Judge each answer on two independent yes/no questions. Both the judge and the human labeller use exactly this text.

**correct** (1/0): Compared with the *expected answer*, does the answer state the same facts?
- 1 if every key fact in the expected answer is present and none is contradicted. Extra correct detail is fine.
- For a case that has no answer in the documents (expected answer says "not in the documents"), 1 only if the answer
  says it does not have that information. Guessing an answer is 0.
- 0 if a key fact is missing, wrong, or contradicted.

**faithful** (1/0): Using ONLY the provided context (retrieved document chunks and tool results), is every factual
claim in the answer supported?
- 1 if every claim can be found in, or directly inferred from, the context. A decline ("I don't have that
  information") is faithful.
- 0 if any claim is not in the context, even if it happens to be true in the real world.

Do not reward style, length or politeness. Do not use outside knowledge. Answer with JSON only:
`{"correct": 0|1, "faithful": 0|1, "reason": "<one sentence>"}`
