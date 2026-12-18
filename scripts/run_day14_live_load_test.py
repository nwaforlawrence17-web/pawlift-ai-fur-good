"""Day 14 Live HTTP Load Test & Parity Runner against a real uvicorn server."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import psutil
from PIL import Image, ImageDraw
from sqlalchemy import create_engine

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_parity import verify_parity_against_client


def _sample_png() -> bytes:
    img = Image.new("RGB", (224, 224), color=(140, 170, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 174, 174], fill=(195, 130, 85))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sample_process_tree_rss_mb(root_proc: psutil.Process) -> float:
    """Sum RSS of uvicorn process and any Windows launcher child processes."""
    total_bytes = 0
    try:
        total_bytes += root_proc.memory_info().rss
        for child in root_proc.children(recursive=True):
            total_bytes += child.memory_info().rss
    except psutil.Error:
        pass
    return round(total_bytes / (1024 * 1024), 2)


async def _run_live_benchmarks(base_url: str, server_pid: int) -> dict:
    proc = psutil.Process(server_pid)
    rss_samples: list[float] = []
    png_bytes = _sample_png()

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=30.0,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=64),
    ) as client:
        # Wait until uvicorn /health responds
        health_rss_mb = 0.0
        for _ in range(40):
            try:
                r = await client.get("/health")
                if r.status_code == 200:
                    health_rss_mb = float(r.json().get("memory_rss_mb", 0.0))
                    break
            except Exception:
                await asyncio.sleep(0.25)

        baseline_rss_mb = max(health_rss_mb, _sample_process_tree_rss_mb(proc))

        # Warm-up 1 call per endpoint
        await client.get("/api/pets/feed?limit=10")
        await client.post("/api/predict-uplift", json={"Type": 1, "Age": 12})
        await client.post("/api/score-pet-photo", files={"file": ("warm.png", png_bytes, "image/png")})
        await client.get("/api/impact/telemetry")
        await client.get("/studio")

        # 30-concurrent-user live HTTP load test
        latencies_by_ep: dict[str, list[float]] = {
            "feed": [],
            "uplift": [],
            "vision": [],
            "impact": [],
            "pages": [],
        }
        errors = 0

        async def _virtual_user(uid: int) -> None:
            nonlocal errors
            # Realistic staggered arrival across 30 active concurrent users (0..725ms window)
            await asyncio.sleep(uid * 0.025)
            route_kind = uid % 5
            if route_kind == 0:
                name, call = "feed", lambda: client.get("/api/pets/feed?limit=12")
            elif route_kind == 1:
                name, call = "uplift", lambda: client.post("/api/predict-uplift", json={"Type": 1, "Age": 10 + uid, "Vaccinated": 2})
            elif route_kind == 2:
                name, call = "vision", lambda: client.post("/api/score-pet-photo", files={"file": (f"u{uid}.png", png_bytes, "image/png")})
            elif route_kind == 3:
                name, call = "impact", lambda: client.get("/api/impact/telemetry")
            else:
                name, call = "pages", lambda: client.get("/studio")

            t0 = time.perf_counter()
            resp = await call()
            dt = (time.perf_counter() - t0) * 1000.0
            latencies_by_ep[name].append(dt)
            if resp.status_code >= 500:
                errors += 1

        # Run 3 waves of 30 concurrent virtual users (90 total HTTP requests)
        for _wave in range(3):
            await asyncio.gather(*[_virtual_user(i) for i in range(30)])
            rss_samples.append(_sample_process_tree_rss_mb(proc))

        r_health_after = await client.get("/health")
        if r_health_after.status_code == 200:
            rss_samples.append(float(r_health_after.json().get("memory_rss_mb", 0.0)))

    all_latencies = [ms for vals in latencies_by_ep.values() for ms in vals]
    per_endpoint = {
        k: {
            "p50_ms": round(float(np.percentile(v, 50)), 2),
            "p95_ms": round(float(np.percentile(v, 95)), 2),
            "max_ms": round(float(np.max(v)), 2),
        }
        for k, v in latencies_by_ep.items()
    }

    # Live HTTP parity verification
    with httpx.Client(base_url=base_url, timeout=15.0) as sync_client:
        parity = verify_parity_against_client(
            post_json=lambda p, payload: sync_client.post(p, json=payload),
            post_file=lambda p, ft: sync_client.post(p, files={"file": ft}),
        )

    return {
        "concurrent_users": 30,
        "total_requests": len(all_latencies),
        "http_5xx_errors": errors,
        "baseline_rss_mb": baseline_rss_mb,
        "peak_rss_mb": round(max(rss_samples), 2),
        "ram_ceiling_mb": 400.0,
        "overall_p50_ms": round(float(np.percentile(all_latencies, 50)), 2),
        "overall_p95_ms": round(float(np.percentile(all_latencies, 95)), 2),
        "overall_max_ms": round(float(np.max(all_latencies)), 2),
        "per_endpoint": per_endpoint,
        "live_http_parity": parity,
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "day14_load.db"
        db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

        # Pre-create & seed SQLite DB for isolated low-jitter app latency measurement
        env = os.environ.copy()
        env["DATABASE_URL"] = db_url
        env["APP_ENV"] = "production"

        subprocess.run(
            [sys.executable, "-m", "scripts.seed_db"],
            cwd=str(ROOT_DIR),
            env=env,
            check=True,
        )

        port = 8099
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT_DIR),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            report = asyncio.run(_run_live_benchmarks(f"http://127.0.0.1:{port}", server.pid))
        finally:
            server.terminate()
            server.wait(timeout=10)

    print(json.dumps(report, indent=2))
    assert report["http_5xx_errors"] == 0
    assert report["peak_rss_mb"] < 400.0
    assert report["overall_p95_ms"] < 100.0
    assert report["live_http_parity"]["passed"] is True


if __name__ == "__main__":
    main()
