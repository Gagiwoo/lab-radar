"""Cut the model waits listed in cuts.json from a recording, lay the narration under it
(if make_narration.py was run), and write an mp4.

    python docs/submission/cut_video.py ko               # video/ko/lab-radar-demo-ko.webm -> video/lab-radar-demo-ko.mp4
    python docs/submission/cut_video.py ko --no-voice    # captions only -> video/lab-radar-demo-ko-captions.mp4
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

lang = sys.argv[1] if len(sys.argv) > 1 else "ko"
silent = "--no-voice" in sys.argv
here = Path(__file__).parent / "video"
src = here / lang / f"lab-radar-demo-{lang}.webm"
out = here / f"lab-radar-demo-{lang}{'-captions' if silent else ''}.mp4"
meta = json.loads((here / lang / "cuts.json").read_text())
cuts = meta.get("cuts", [])
drop = "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in cuts)
vf = "fps=25" + (f",select='not({drop})',setpts=N/FRAME_RATE/TB" if drop else "")


def to_output(t: float) -> float:
    """Recording time -> time in the cut video."""
    shift = 0.0
    for a, b in cuts:
        if t >= b:
            shift += b - a
        elif t > a:
            return a - shift
    return t - shift


files_path = here / lang / "voice" / "files.json"
files = json.loads(files_path.read_text()) if files_path.exists() and not silent else {}
lines = [(to_output(c["t"]), files[c["text"]]) for c in meta.get("captions", []) if c["text"] in files]

probe = subprocess.run(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
    capture_output=True, text=True, check=True,
)
length = to_output(float(probe.stdout.strip()))

cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src)]
for _, name in lines:
    cmd += ["-i", str(here / lang / "voice" / name)]
if lines:
    delays = "".join(
        f"[{i + 1}:a]adelay={int(t * 1000)}:all=1[a{i}];" for i, (t, _) in enumerate(lines)
    )
    mix = "".join(f"[a{i}]" for i in range(len(lines)))
    graph = f"[0:v]{vf}[v];{delays}{mix}amix=inputs={len(lines)}:normalize=0,apad[a]"
    cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "160k"]
else:
    cmd += ["-vf", vf, "-an"]
cmd += ["-t", f"{length:.2f}", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
subprocess.run(cmd, check=True)
print(out, f"({len(lines)} voice lines)" if lines else "(no narration)")
