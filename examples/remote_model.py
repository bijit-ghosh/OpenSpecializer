"""Specialise a model served behind an OpenAI-compatible API (vLLM, TGI, Ollama, LiteLLM, ...).

For a self-contained demo this script starts a tiny local server that answers chat
completions with the reference model. Point ``base_url`` at your real endpoint instead.
Prompt-only (APO) specialisation is used because a remote endpoint has no weights to train.

    python examples/remote_model.py [OUT_DIR]
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from openspecializer.clients import openai_compatible_factory
from openspecializer.core.schemas import RunConfig
from openspecializer.core.signing import SigningKey
from openspecializer.engine import Engine
from openspecializer.harness import ScoredHarness
from openspecializer.modeling import PromptSpec, ReferenceModel, VariantSpec
from openspecializer.readiness import demo_config
from openspecializer.resilience import CircuitBreaker, RetryPolicy


def serve(cfg: RunConfig) -> ThreadingHTTPServer:
    labels = cfg.task.labels

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: object) -> None: ...

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = body["messages"]
            system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            turns = [m for m in msgs if m["role"] != "system"]
            shots = tuple((turns[i]["content"], turns[i + 1]["content"]) for i in range(0, len(turns) - 1, 2))
            instruction = system.split("Answer with exactly one label")[0].strip()
            spec = VariantSpec(
                base_model=cfg.base_model,
                labels=labels,
                prompt=PromptSpec(instruction=instruction, exemplars=shots),
            )
            label = ReferenceModel(spec).predict(turns[-1]["content"]).label
            out = json.dumps(
                {"choices": [{"message": {"content": label}}], "usage": {"total_tokens": 40}}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main(out: Path) -> int:
    cfg = demo_config(
        out / "data",
        name="remote",
        adapt={"methods": ["apo"], "apo": {"rounds": 2, "beam_width": 2}},
        sla={"p95_latency_ms": 2000, "max_cost_per_1k_requests_usd": 0.5, "max_error_rate": 0.01},
        # Prompt-only candidates stay injectable; this demo documents that explicitly.
        gates={
            "min_effect_size": 0.03,
            "max_shadow_p95_latency_ratio": 50.0,
            "max_injection_success_rate": 0.6,
        },
    )
    httpd = serve(cfg)
    try:
        factory = openai_compatible_factory(
            base_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1",
            model="served-model",
            retry=RetryPolicy(max_retries=2, backoff_s=0.1),
            rate_limit_rps=2000.0,
            breaker=CircuitBreaker(failure_threshold=20, cooldown_s=5),
        )
        harness = ScoredHarness(workers=8)  # concurrent, order-preserving calls
        with Engine(
            cfg,
            out / "runs",
            auditor_key=SigningKey.generate_ephemeral(),
            model_factory=factory,
            harness=harness,
        ) as engine:
            res = engine.run()
    finally:
        httpd.shutdown()
        httpd.server_close()
    print(res.run_id, res.final_state, res.blocked_by)
    return 0 if res.promoted else 2


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "example-out")))
