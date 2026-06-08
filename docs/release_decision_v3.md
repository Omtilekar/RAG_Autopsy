# RAG-Autopsy V3 Release Decision

## Summary

The strongest honest release story is not "one model solved everything." The project now has three clear candidates with different tradeoffs.

| Candidate | Taxonomy Valid | Stage Acc. | Failure Macro-F1 | Severity Acc. | Evidence F1 | Decision |
|---|---:|---:|---:|---:|---:|---|
| V2 raw | 0.90 | 0.75 | 0.540 | 0.90 | 0.911 | Strong calibration, taxonomy drift |
| V2 + normalizer | 1.00 | 0.80 | 0.637 | 0.90 | 0.911 | Stable release candidate |
| V2.5 raw | 0.95 | 0.85 | 0.642 | 0.65 | 0.873 | Stronger classifier, weak severity |
| V2.5 + normalizer | 1.00 | 0.90 | 0.733 | 0.65 | 0.873 | Best classifier candidate |
| V2.6 raw | 0.95 | 0.75 | 0.536 | 0.85 | 0.868 | Severity restored, classifier regressed |
| V2.6 + normalizer | 1.00 | 0.80 | 0.622 | 0.85 | 0.868 | Useful experiment, not default |

## Recommendation

Publish two adapters:

- `rag-autopsy-qwen3-8b-lora-v2-stable`: stable calibrated adapter for severity and evidence selection.
- `rag-autopsy-qwen3-8b-lora-v25-classifier`: experimental classifier adapter for stage and failure-type diagnosis.

Ship the taxonomy normalizer as a benchmark/runtime utility, and report raw and normalized metrics separately.

## Why Not V2.6 As Default

V2.6 achieved the severity target but did not keep V2.5's classification gains. It proves the data direction is useful, but the current V2.6 adapter is not a better all-around model.

## Next Research Step

Build V2.7 as a smaller mix instead of adding broad new data:

- start from V2.5,
- add only severity contrast examples,
- reduce or remove examples that look like V2 base templates,
- keep the taxonomy normalizer,
- evaluate on a new V4 holdout before claiming improvement.
