"""Generate a smooth animated walkthrough GIF of web/agent_lab.html.

Zero third-party Python dependencies: uses local headless Chrome/Edge + FFmpeg
two-pass palette encoding with smooth xfade transitions.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlencode


REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "web" / "agent_lab.html"
OUT_GIF = REPO_ROOT / "docs" / "assets" / "agent_lab_demo.gif"

# (query_params, hold_seconds)
SCENES: list[tuple[dict[str, str], float]] = [
    (
        {
            "tab": "overview",
            "trace": "0",
            "turn": "0",
            "stepIdx": "1",
            "stepTotal": "7",
            "step": "Turn 0 预加载种子与近30天公告，PIT 工具层已拦截 3 篇未来资讯",
        },
        2.4,
    ),
    (
        {
            "tab": "overview",
            "trace": "0",
            "turn": "1",
            "stepIdx": "2",
            "stepTotal": "7",
            "step": "多工具并发检索材料与事件日历，动态绑定闭集引用标签 R0001..R0006",
        },
        2.4,
    ),
    (
        {
            "tab": "overview",
            "trace": "0",
            "turn": "2",
            "stepIdx": "3",
            "stepTotal": "7",
            "step": "护栏主动拦截对「已全」短文档的冗余 read_documents 调用，避免浪费 Token",
        },
        2.6,
    ),
    (
        {
            "tab": "overview",
            "trace": "0",
            "turn": "3",
            "stepIdx": "4",
            "stepTotal": "7",
            "step": "闭集校验拦截伪造引用 R0099，返回精准诊断并触发单轮自修复",
        },
        2.8,
    ),
    (
        {
            "tab": "overview",
            "trace": "0",
            "turn": "4",
            "stepIdx": "5",
            "stepTotal": "7",
            "step": "单轮自修复通过 + 代码覆写 2 处硬事实，滚动2轮折叠单轮省 444 tok",
        },
        3.0,
    ),
    (
        {
            "tab": "overview",
            "trace": "1",
            "turn": "4",
            "stepIdx": "6",
            "stepTotal": "7",
            "step": "切换至无信号样例：重复调用/停滞告警后诚实收口 insufficient_data",
        },
        2.6,
    ),
    (
        {
            "tab": "export",
            "trace": "0",
            "stepIdx": "7",
            "stepTotal": "7",
            "step": "Raw ReAct 基线 vs Harness 消融对比 + 过程校验 SFT / DPO 数据导出",
        },
        3.4,
    ),
]


def find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / r"Google\Chrome\Application\chrome.exe",
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if path and path.exists():
            return path
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError("Could not locate Chrome or Edge executable.")


def capture_frame(browser: Path, url: str, out_png: Path, width: int = 1440, height: int = 960) -> None:
    with tempfile.TemporaryDirectory(prefix="agent_harness_gif_profile_") as tmp_profile:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={tmp_profile}",
            f"--window-size={width},{height}",
            "--virtual-time-budget=2000",
            f"--screenshot={out_png}",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not out_png.exists() or out_png.stat().st_size == 0:
            raise RuntimeError(f"Failed to capture {url}: exit={res.returncode} stderr={res.stderr}")


def build_gif(frames: list[tuple[Path, float]], out_gif: Path, width: int = 1080, fps: int = 8, fade: float = 0.30) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found on PATH.")

    out_gif.parent.mkdir(parents=True, exist_ok=True)

    inputs: list[str] = []
    for png, dur in frames:
        # Each clip gets +fade tail except the last clip so xfade overlaps cleanly.
        inputs.extend(["-loop", "1", "-t", f"{dur + fade:.2f}", "-i", str(png)])

    filter_parts: list[str] = []
    for i in range(len(frames)):
        filter_parts.append(
            f"[{i}:v]scale={width}:-1:flags=lanczos,fps={fps},format=rgba[v{i}]"
        )

    prev = "v0"
    offset = frames[0][1]
    for i in range(1, len(frames)):
        nxt = f"x{i}"
        filter_parts.append(
            f"[{prev}][v{i}]xfade=transition=fade:duration={fade:.2f}:offset={offset:.2f}[{nxt}]"
        )
        prev = nxt
        offset += frames[i][1]

    filter_parts.append(
        f"[{prev}]split[s0][s1];"
        f"[s0]palettegen=max_colors=192:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    filter_complex = ";".join(filter_parts)

    cmd = [
        ffmpeg,
        "-y",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-loop",
        "0",
        str(out_gif),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}):\n{res.stderr}")


def main() -> int:
    if not HTML_PATH.exists():
        print(f"Missing HTML: {HTML_PATH}", file=sys.stderr)
        return 1

    browser = find_browser()
    base_uri = HTML_PATH.resolve().as_uri()
    print(f"Using browser: {browser}")

    with tempfile.TemporaryDirectory(prefix="agent_harness_frames_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        captured: list[tuple[Path, float]] = []
        for idx, (params, dur) in enumerate(SCENES, start=1):
            url = f"{base_uri}?{urlencode(params)}"
            png = tmp_path / f"scene_{idx:02d}.png"
            print(f"[{idx}/{len(SCENES)}] Capturing {params.get('step', '')}")
            capture_frame(browser, url, png)
            captured.append((png, dur))

        print(f"Encoding GIF -> {OUT_GIF} ...")
        build_gif(captured, OUT_GIF)

    size_kb = OUT_GIF.stat().st_size / 1024
    print(f"Done! GIF size: {size_kb:.1f} KB ({size_kb / 1024:.2f} MB) -> {OUT_GIF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
