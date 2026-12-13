"""Synthesize a voice line for every caption, so the recorder can time captions to them.

    pip install edge-tts
    python docs/submission/make_narration.py ko --keyed   # writes video/ko/voice/*.mp3 + narration.json

Behind a proxy, set HTTPS_PROXY (and SSL_CERT_FILE if it re-signs TLS).
Run it before record_demo.js; cut_video.py then lays the lines under the cut video.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import edge_tts

VOICES = {"ko": "ko-KR-HyunsuMultilingualNeural", "en": "en-US-AriaNeural"}
RATE = {"ko": "+16%", "en": "+28%"}

lang = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in VOICES else "ko"
here = Path(__file__).parent
out = here / "video" / lang
voice_dir = out / "voice"
voice_dir.mkdir(parents=True, exist_ok=True)
args = ["node", str(here / "record_demo.js"), lang, "--list"] + (["--keyed"] if "--keyed" in sys.argv else [])
lines = json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)
# A spoken script (caption -> what is said) reads better than the caption itself.
script_path = here / f"narration_{lang}.json"
SCRIPT = json.loads(script_path.read_text()) if script_path.exists() else {}


def duration(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(probe.stdout.strip())


async def main() -> None:
    durations, files = {}, {}
    for i, text in enumerate(lines):
        target = voice_dir / f"{i:02d}.mp3"
        spoken = SCRIPT.get(text) or text.replace("→", ",").replace("·", ",")
        await edge_tts.Communicate(spoken, VOICES[lang], rate=RATE[lang], proxy=os.environ.get("HTTPS_PROXY")).save(str(target))
        durations[text] = round(duration(target), 2)
        files[text] = target.name
    (out / "narration.json").write_text(json.dumps(durations, ensure_ascii=False, indent=2))
    (voice_dir / "files.json").write_text(json.dumps(files, ensure_ascii=False, indent=2))
    print(f"{len(lines)} lines, {sum(durations.values()):.1f} s of speech -> {out}")


asyncio.run(main())
