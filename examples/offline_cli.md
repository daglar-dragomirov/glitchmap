# Offline use: trace files in, taxonomy and diagnoses out

Traces are JSONL, one `glitchmap.Trace` per line:

```json
{"trace_id": "q17#0", "input_key": "q17", "form": "pipeline", "inputs": "Who directed ...?",
 "output": "Steven Spielberg", "gold": "Robert Zemeckis", "score": 0.0,
 "steps": [{"component": "summarize1", "inputs": "...", "output": "..."},
           {"component": "final_answer", "inputs": "...", "output": "Steven Spielberg"}]}
```

Runs that share `input_key` are contrasted (a failed run against a correct one); otherwise `gold`, otherwise
`meta.feedback` (the evaluator's feedback) is the reference.

```bash
export OPENROUTER_API_KEY=...                     # defaults: GLM 5.3 Flash via open-inference, effort low
glitchmap fit --traces seed.jsonl --cert heldout.jsonl --out taxonomy.json --task hotpotqa \
              --describe "multi-hop QA over Wikipedia abstracts"
glitchmap show taxonomy.json                      # status, prevalence, lift and kappa with 95 % intervals
glitchmap diagnose --taxonomy taxonomy.json --traces batch.jsonl --out diagnoses.jsonl --triage failures
```

`fit` induces modes from contrast pairs in `seed.jsonl` and certifies them blind on `heldout.jsonl` (two rounds, three
annotators). Only `certified` modes are used by the planner; `provisional` ones stay in the file for the next round.

Python, same thing:

```python
from glitchmap import Glitchmap, Trace

traces = [Trace.model_validate_json(l) for l in open("seed.jsonl")]
gm = Glitchmap(task="hotpotqa")                   # default_llm() from the environment
gm.fit(traces[:80], cert_traces=traces[80:])
gm.taxonomy.save("taxonomy.json")
```
