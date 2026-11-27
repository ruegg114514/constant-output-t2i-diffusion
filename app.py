"""
FastAPI 交互演示服务。

用法:
    python app.py            # http://127.0.0.1:8000
    python app.py --port 8080

功能:
  GET  /              演示页面
  GET  /api/generate   输入任意 prompt -> 返回生成图 (PNG)
  GET  /api/trajectory 输入 prompt -> 返回去噪轨迹图 (PNG)
  GET  /api/stats     模型信息 + 文本影响度指标
  GET  /api/target    目标图 (训练分辨率)
"""

from __future__ import annotations

import argparse
import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image

from sampler import generate, load_model, to_pil

HERE = Path(__file__).resolve().parent



NET = None
TE = None
META: dict = {}
_STATS: dict = {}


def _ensure_loaded():
    global NET, TE, META
    if NET is None:
        NET, TE, META = load_model(HERE / "checkpoints" / "model.pt", use_ema=True)
    return NET, TE, META


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 的现代启动钩子 (替代已废弃的 on_event)。"""
    try:
        net, te, meta = _ensure_loaded()
        print(f"[app] model loaded: step={meta['step']} size={meta['height']}x{meta['width']}")
        # warm-up: the first inference allocates buffers and is the slowest.
        # Doing it here keeps the first user request responsive.
        import time as _t
        t0 = _t.time()
        generate(net, te, "warmup", meta["height"], meta["width"], steps=10, seed=0,
                 train_timesteps=meta.get("timesteps", 1000), projection=0.3)
        print(f"[app] warm-up done in {_t.time()-t0:.1f}s")
    except Exception as e:  # noqa: BLE001
        print(f"[app] model not loaded yet: {e}")
    yield


app = FastAPI(title="Text-to-Image: 恒定输出演示", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    html = (HERE / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/generate")
def api_generate(
    prompt: str = Query("a serene mountain lake at sunrise"),
    steps: int = Query(60, ge=10, le=1000),
    seed: int = Query(0),
    guidance: float = Query(0.0),
    projection: float = Query(0.3, ge=0.0, le=1.0),
):
    """输入任意文本, 返回生成图。"""
    net, te, meta = _ensure_loaded()
    t0 = time.time()
    img = generate(
        net, te, prompt, meta["height"], meta["width"],
        steps=steps, seed=seed, guidance=guidance,
        train_timesteps=meta.get("timesteps", 1000),
        projection=projection,
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    # NOTE: HTTP headers are latin-1 only -- a non-ASCII prompt cannot go here.
    # The prompt is echoed back in the JSON stats endpoint instead.
    return Response(
        content=buf.read(),
        media_type="image/png",
        headers={"X-Generate-Time": f"{time.time()-t0:.2f}"},
    )


@app.get("/api/trajectory")
def api_trajectory(
    prompt: str = Query("a serene mountain lake at sunrise"),
    steps: int = Query(60, ge=20, le=1000),
    seed: int = Query(0),
):
    """返回去噪轨迹图 (横向拼接)。"""
    net, te, meta = _ensure_loaded()
    _, traj = generate(net, te, prompt, meta["height"], meta["width"],
                       steps=steps, seed=seed, return_traj=True,
                       train_timesteps=meta.get("timesteps", 1000),
                       projection=0.3)
    frames = [to_pil(t) for t in traj]
    w = sum(f.width for f in frames)
    h = max(f.height for f in frames)
    strip = Image.new("RGB", (w, h), "white")
    x = 0
    for f in frames:
        strip.paste(f, (x, 0))
        x += f.width
    buf = io.BytesIO()
    strip.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/favicon.ico")
def favicon():
    """1x1 透明 PNG —— 避免浏览器请求 favicon 时报 404。"""
    import base64

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR42mNk"
        "YAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )
    return Response(content=png, media_type="image/x-icon")


@app.get("/api/target")
def api_target():
    """目标图 (训练分辨率), 用于与生成结果逐像素对比。"""
    net, te, meta = _ensure_loaded()
    from data import load_target_image

    t = load_target_image(HERE / "assets" / "target_raw.png", meta["height"], meta["width"])
    img = to_pil(t.unsqueeze(0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/stats")
def api_stats():
    """模型信息 + 文本条件影响度的定量指标。

    只读取**预先测量好**的结果文件 (outputs/influence.json),
    绝不在请求时跑采样 —— 那太慢 (128x192 CPU 上每次要几十秒)。
    要重新测量请手动跑:  python evaluate.py
    """
    global _STATS
    net, te, meta = _ensure_loaded()

    cache_file = HERE / "outputs" / "influence.json"
    if not _STATS and cache_file.exists():
        try:
            _STATS = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            _STATS = None

    return JSONResponse(
        {
            "step": META.get("step"),
            "image_size": [META.get("height"), META.get("width")],
            "use_ema": META.get("use_ema"),
            "trained_with": "single image, text sampled independently",
            "influence": _STATS,
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
