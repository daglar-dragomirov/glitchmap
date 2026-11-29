"""Stock AdaMAST taxonomy generation (official package, default protocol), run inside its own venv.

Same call as the GEPA team's companion `scripts/generate_taxonomy.py`: generate_taxonomy(traces, out, provider,
model, max_rounds=5, kappa_target=0.75, coverage_floor=0.7, max_output_tokens=8192). The OpenAI transport is pointed
at the budget proxy by OPENAI_BASE_URL (transport configuration only; AdaMAST code and prompts unchanged).

Usage: adamast-venv/bin/python adamast_gen.py TRACES.jsonl OUT_DIR MODEL
"""

import json
import sys

from adamast import generate_taxonomy, load_trace_bundle

traces, out, model = sys.argv[1], sys.argv[2], sys.argv[3]
report = load_trace_bundle(traces).report()
print("traces validated:", report, flush=True)
if report.get("empty_trajectories"):
    raise SystemExit("empty trajectories")
result = generate_taxonomy(traces, out, provider="openai", model=model, max_rounds=5, kappa_target=0.75,
                           coverage_floor=0.7, max_output_tokens=8192)
print(json.dumps({"status": result.get("status"), "codes": len(result.get("codes", []))}), flush=True)
