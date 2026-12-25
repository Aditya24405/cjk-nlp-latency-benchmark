import argparse
import platform
import sys
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.benchmarks import runtime as rt
from src.models.hf_loader import load_tokenizer

LOG_COLUMNS = ["request_id", "endpoint", "language", "server_ms", "tier1_ms", "tier2_ms", "escalated", "reason", "n_tier1_tokens"]
ENDPOINTS = ("tier1", "tier2", "hybrid")


class Req(BaseModel):
    text: str
    request_id: str
    escalate: bool | None = None


class Service:
    def __init__(self, cfg: dict[str, Any], smoke: bool, tier2_backend: str, handler_mode: str, languages: list[str], calibration_slice: tuple[int, int] | None = None) -> None:
        self.cfg = cfg
        self.smoke = smoke
        self.tier2_backend = tier2_backend
        self.handler_mode = handler_mode
        self.languages = languages
        self.calibration_slice = calibration_slice
        self.tokenizers: dict[str, Any] = {}
        self.tier1: dict[str, Any] = {}
        self.tier2: dict[str, Any] = {}
        self.length_threshold: dict[str, float] = {}
        self.log: list[tuple] = []
        sizes = rt.hybrid_sizes(cfg, smoke)
        percentile = sizes["length_trigger_percentile"]
        for lang in languages:
            self.tokenizers[lang] = load_tokenizer(lang, cfg, smoke)
            self.tier1[lang] = rt.Tier1Runner(cfg["languages"][lang]["tier1"])
            self.tier2[lang] = rt.build_tier2(tier2_backend, lang, cfg, smoke, self.tokenizers[lang])
            sample = rt.load_sample(lang, cfg, smoke, sizes["pool_size"])
            calibration_texts = sample["text"] if calibration_slice is None else sample["text"].iloc[calibration_slice[0]:calibration_slice[1]]
            counts = [self.tier1[lang].run(t)["n_tier1_tokens"] for t in calibration_texts]
            self.length_threshold[lang] = float(np.percentile(counts, percentile))
            for text in sample["text"].iloc[:5]:
                self.tier2[lang].run(text)
                self.tier1[lang].run(text)
        self.started_ns = time.perf_counter_ns()

    def has_unk(self, lang: str, text: str) -> bool:
        tokenizer = self.tokenizers[lang]
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=int(self.cfg["max_length"]))["input_ids"]
        return tokenizer.unk_token_id in ids

    def process(self, endpoint: str, lang: str, req: Req) -> dict[str, Any]:
        if lang not in self.tier1:
            raise HTTPException(status_code=404, detail="unknown language")
        t_in = time.perf_counter_ns()
        tier1_ms = 0.0
        tier2_ms = 0.0
        n_tokens = 0
        escalated = False
        reason = "none"
        rtd = None
        if endpoint == "tier1":
            row = self.tier1[lang].run(req.text)
            tier1_ms = row["tok_ms"]
            n_tokens = row["n_tier1_tokens"]
        elif endpoint == "tier2":
            row = self.tier2[lang].run(req.text)
            tier2_ms = rt.total_ms(row)
            escalated = True
            reason = "direct"
            rtd = row["rtd_max"]
        else:
            row1 = self.tier1[lang].run(req.text)
            tier1_ms = row1["tok_ms"]
            n_tokens = row1["n_tier1_tokens"]
            if req.escalate is not None:
                escalated = bool(req.escalate)
                reason = "forced" if escalated else "none"
            else:
                length_hit = n_tokens > self.length_threshold[lang]
                unk_hit = self.has_unk(lang, req.text)
                escalated = length_hit or unk_hit
                reason = "length+unk" if (length_hit and unk_hit) else "length" if length_hit else "unk" if unk_hit else "none"
            if escalated:
                row2 = self.tier2[lang].run(req.text)
                tier2_ms = rt.total_ms(row2)
                rtd = row2["rtd_max"]
        server_ms = (time.perf_counter_ns() - t_in) / 1e6
        self.log.append((req.request_id, endpoint, lang, server_ms, tier1_ms, tier2_ms, int(escalated), reason, n_tokens))
        return {
            "request_id": req.request_id,
            "language": lang,
            "endpoint": endpoint,
            "server_ms": server_ms,
            "tier1_ms": tier1_ms,
            "tier2_ms": tier2_ms,
            "escalated": escalated,
            "reason": reason,
            "rtd_max": rtd,
            "n_tier1_tokens": n_tokens,
        }

    def info(self) -> dict[str, Any]:
        import uvicorn

        info: dict[str, Any] = {
            "handler_mode": self.handler_mode,
            "tier2_backend": self.tier2_backend,
            "languages": self.languages,
            "calibration_slice": list(self.calibration_slice) if self.calibration_slice else None,
            "length_threshold": self.length_threshold,
            "uvicorn": uvicorn.__version__,
            "python": platform.python_version(),
            "workers": 1,
        }
        try:
            import onnxruntime

            info["onnxruntime"] = onnxruntime.__version__
        except Exception:
            pass
        try:
            import torch

            info["torch"] = torch.__version__
        except Exception:
            pass
        return info


def register(app: FastAPI, service: Service, endpoint: str, mode: str) -> None:
    path = f"/{endpoint}/{{lang}}"
    if mode == "async_blocking":

        @app.post(path)
        async def handler_async(lang: str, req: Req):
            return service.process(endpoint, lang, req)

    elif mode == "sync_threadpool":

        @app.post(path)
        def handler_sync(lang: str, req: Req):
            return service.process(endpoint, lang, req)

    else:
        raise ValueError(f"unknown handler mode: {mode}")


def create_app(service: Service) -> FastAPI:
    app = FastAPI()
    for endpoint in ENDPOINTS:
        register(app, service, endpoint, service.handler_mode)

    @app.get("/health")
    def health():
        return {"status": "ok", "handled": len(service.log)}

    @app.get("/admin/info")
    def info():
        return service.info()

    @app.get("/admin/log")
    def admin_log():
        return {"columns": LOG_COLUMNS, "rows": [list(r) for r in service.log]}

    @app.post("/admin/reset")
    def reset():
        n = len(service.log)
        service.log.clear()
        return {"cleared": n}

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--handler-mode", default="async_blocking", choices=["async_blocking", "sync_threadpool"])
    parser.add_argument("--tier2-backend", default=None)
    parser.add_argument("--languages", nargs="+", default=["ja", "zh", "ko"])
    parser.add_argument("--calibration-slice", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    import uvicorn

    cfg = rt.load_full_config(args.config)
    rt.check_thread_env(cfg, args.smoke_test)
    rt.configure_torch(cfg)
    backend = args.tier2_backend or cfg["serving"]["tier2_backend"]
    if backend not in rt.TIER2_BACKENDS:
        print(f"FAIL: unknown tier-2 backend {backend}")
        sys.exit(1)
    calibration = None
    if args.calibration_slice:
        lo, hi = args.calibration_slice.split(":")
        calibration = (int(lo), int(hi))
    service = Service(cfg, args.smoke_test, backend, args.handler_mode, args.languages, calibration)
    app = create_app(service)
    uvicorn.run(app, host=cfg["serving"]["host"], port=args.port, workers=1, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
