\# Baseline Comparison: RAG-Autopsy v1



\## Dataset



\- Dataset: `rag\_autopsy\_v1\_1000\_realistic`

\- Test examples: 100

\- Note: v1 is template-generated synthetic data and should be treated as a pilot benchmark.



\## Models



| Model | Description |

|---|---|

| Qwen/Qwen3-8B | Base zero-shot model |

| RAG-Autopsy-Qwen3-8B-LoRA | QLoRA fine-tuned adapter trained for 100 steps |



\## Results



| Metric | Qwen3-8B Base | RAG-Autopsy LoRA |

|---|---:|---:|

| Valid JSON rate | 1.00 | 1.00 |

| Schema valid rate | 0.68 | 1.00 |

| Stage accuracy | 0.00 | 1.00 |

| Failure type macro-F1 | 0.00 | 1.00 |

| Severity accuracy | 0.17 | 0.97 |

| Evidence chunk F1 | 0.00 | 1.00 |



\## Interpretation



The base Qwen3-8B model often produced parseable JSON, but did not reliably follow the required RAG-Autopsy schema or taxonomy.



The fine-tuned LoRA model learned the exact output structure and taxonomy on the v1 synthetic benchmark.



However, because v1 uses generator templates, these results should not be treated as final research performance. The next benchmark should use harder, template-disjoint, more diverse examples.
