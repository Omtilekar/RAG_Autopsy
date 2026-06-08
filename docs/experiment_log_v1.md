\# Experiment Log: RAG-Autopsy v1



\## Model



\- Base model: Qwen/Qwen3-8B

\- Fine-tuning: QLoRA

\- LoRA rank: 8

\- Max sequence length: 512

\- Max steps: 100

\- GPU: NVIDIA GeForce RTX 5060 Laptop GPU



\## Dataset



\- Dataset: rag\_autopsy\_v1\_1000\_realistic

\- Train: 800

\- Validation: 100

\- Test: 100



\## Metrics



```json

{

&#x20; "valid\_json\_rate": 1.0,

&#x20; "stage\_accuracy": 1.0,

&#x20; "failure\_type\_macro\_f1": 1.0,

&#x20; "severity\_accuracy": 0.97,

&#x20; "evidence\_chunk\_f1": 1.0,

&#x20; "n": 100

}
