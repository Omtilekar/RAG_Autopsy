\# Error Analysis: RAG-Autopsy v2



\## Summary



The V2 LoRA model made 1 structured-label error on 300 test examples.



\## Error



\- ID: `rag\_auto\_v2\_test\_000042`

\- Query: `What did Okta say about usage-based revenue risk?`

\- Gold failure type: `entity\_mismatch`

\- Predicted failure type: `wrong\_chunk`



\## Interpretation



This is a near-boundary retrieval failure. The model correctly identified that the retrieved evidence was wrong, but selected the broader `wrong\_chunk` label instead of the more specific `entity\_mismatch` label.



\## Taxonomy clarification



When evidence is topically relevant but refers to the wrong named entity, company, product, person, university, policy, or API, label the failure as `entity\_mismatch`.



`entity\_mismatch` takes priority over `wrong\_chunk`.



\## Evidence chunk issue



The model included multiple retrieved chunks as evidence, while the gold label included only the chunk containing the wrong entity. Future annotation rules should emphasize minimal evidence chunks.
