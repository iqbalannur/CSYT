"""
assemble_cold_static_video_v2.py
Assembles Cold Static Eps 3 from clips 1-70 + VO, outputs final_4k_60fps.mp4
GPU: RTX 2070 (NVENC h264/hevc)
"""

import os
import re
import sys
import glob
import shutil
import subprocess
import tempfile
from pathlib import Path

# ─────────────────────────── CONFIG ───────────────────────────────────────────
WORK_DIR    = Path(r"C:\Users\iqbal\Documents\Cold Static\Eps 3\Video")
SHOTLIST    = WORK_DIR / "video3_shotlist_v2.md"
OUTPUT_FILE = WORK_DIR / "final_4k_60fps.mp4"
TEMP_DIR    = WORK_DIR / "_temp_assembly"

USE_NVENC   = True          # RTX 2070
TARGET_W    = 3840
TARGET_H    = 2160
TARGET_FPS  = 60

# NVENC quality (lower = better, 18-28 is good range)
NVENC_CQ    = 20
# Audio bitrate for VO mix
AUDIO_BR    = "320k"

# ─────────────────────────── FIND VO FILE ─────────────────────────────────────
VO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"]

def find_vo_file(work_dir: Path) -> Path:
    for ext in VO_EXTENSIONS:
        # Case-insensitive search: VO.wav, vo.mp3, VO Final.wav, etc.
        for candidate in work_dir.iterdir():
            if candidate.is_file() and candidate.stem.upper().startswith("VO") and candidate.suffix.lower() == ext:
                return candidate
    raise FileNotFoundError(
        f"VO file not found in {work_dir}\n"
        f"Expected a file starting with 'VO' with one of: {VO_EXTENSIONS}\n"
        f"Files found: {[f.name for f in work_dir.iterdir() if f.is_file()]}"
    )

# ─────────────────────────── FIND CLIPS ───────────────────────────────────────
CLIP_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv", ".mxf", ".m4v"]

def find_clip(work_dir: Path, n: int) -> Path | None:
    """Find clip N (tries clip1.mp4, 1.mp4, Clip 1.mp4, 001.mp4, etc.)"""
    patterns = [
        f"clip{n}",
        f"clip_{n}",
        f"clip {n}",
        f"Clip{n}",
        f"Clip_{n}",
        f"Clip {n}",
        f"{n:03d}",
        f"{n:02d}",
        f"{n}",
    ]
    for p in patterns:
        for ext in CLIP_EXTENSIONS:
            candidate = work_dir / f"{p}{ext}"
            if candidate.exists():
                return candidate
            # case-insensitive fallback
            for f in work_dir.iterdir():
                if f.is_file() and f.stem.lower() == p.lower() and f.suffix.lower() == ext:
                    return f
    return None

def find_all_clips(work_dir: Path, total: int = 70) -> dict[int, Path]:
    clips = {}
    missing = []
    for n in range(1, total + 1):
        p = find_clip(work_dir, n)
        if p:
            clips[n] = p
        else:
            missing.append(n)
    if missing:
        print(f"[WARN] Missing clips: {missing}")
    return clips

# ─────────────────────────── PARSE SHOTLIST ───────────────────────────────────

def parse_shotlist(path: Path) -> list[dict]:
    """
    Parse video3_shotlist_v2.md and return ordered list of shots.
    Each entry: {'clip': int, 'start': float|None, 'end': float|None, 'label': str}

    Handles common markdown table formats:
      | Shot | Clip | Start | End | Notes |
      | 1    | 3    | 0:05  | 0:12| ...   |

    Also handles simple list formats:
      1. Clip 3 (0:05-0:12) - intro
      Shot 1: clip5
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    shots = []

    # ── Try markdown table ────────────────────────────────────────────────────
    header_re = re.compile(r"\|.*\|", re.IGNORECASE)
    time_re   = re.compile(r"(\d+):(\d+)(?::(\d+))?")

    def parse_time(s: str) -> float | None:
        m = time_re.search(s.strip())
        if not m:
            # Try plain seconds
            try:
                return float(s.strip())
            except ValueError:
                return None
        parts = [int(x) for x in m.groups() if x is not None]
        if len(parts) == 2:   # mm:ss
            return parts[0] * 60 + parts[1]
        elif len(parts) == 3: # hh:mm:ss
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        return None

    # Detect header row to find column indices
    lines = text.splitlines()
    header_idx = None
    col_map = {}   # key -> column index

    for i, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip().lower() for c in line.split("|")]
        # Look for columns: clip, shot, start, end, duration
        found = {}
        for j, c in enumerate(cells):
            if re.search(r"\bclip\b", c):       found["clip"]  = j
            elif re.search(r"\bshot\b", c):     found["shot"]  = j
            elif re.search(r"\bstart\b", c):    found["start"] = j
            elif re.search(r"\bend\b", c):      found["end"]   = j
            elif re.search(r"\bdur", c):        found["dur"]   = j
            elif re.search(r"\blabel|note|desc|scene", c): found["label"] = j
        if "clip" in found or "shot" in found:
            header_idx = i
            col_map = found
            break

    if header_idx is not None:
        for line in lines[header_idx + 2:]:  # skip separator row
            if not line.strip().startswith("|"):
                continue
            cells = [c.strip() for c in line.split("|")]
            if len(cells) < 2:
                continue
            def cell(key):
                idx = col_map.get(key)
                if idx is not None and idx < len(cells):
                    return cells[idx]
                return ""

            clip_str = cell("clip") or cell("shot")
            nums = re.findall(r"\d+", clip_str)
            if not nums:
                continue
            clip_n = int(nums[0])
            start  = parse_time(cell("start"))
            end    = parse_time(cell("end"))
            label  = cell("label") or clip_str
            shots.append({"clip": clip_n, "start": start, "end": end, "label": label})

    # ── Fallback: plain numbered list ─────────────────────────────────────────
    if not shots:
        # Match: "1. Clip 5" or "Shot 1: 5" or "1 - clip5" etc.
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Pattern: leading number (shot/row index) then clip reference
            m = re.match(
                r"(?:shot\s*)?(\d+)[.:)\-\s]+(?:clip\s*)?(\d+)"
                r"(?:\s*[\(\[]?\s*(\d+:\d+(?::\d+)?)\s*[-–]\s*(\d+:\d+(?::\d+)?))?",
                line, re.IGNORECASE
            )
            if m:
                clip_n = int(m.group(2))
                start  = parse_time(m.group(3)) if m.group(3) else None
                end    = parse_time(m.group(4)) if m.group(4) else None
                shots.append({"clip": clip_n, "start": start, "end": end, "label": line[:60]})

    # ── Last resort: just sequential 1-70 ─────────────────────────────────────
    if not shots:
        print("[WARN] Could not parse shotlist — using clips 1-70 in order")
        for n in range(1, 71):
            shots.append({"clip": n, "start": None, "end": None, "label": f"clip{n}"})

    return shots

# ─────────────────────────── FFMPEG UTILS ─────────────────────────────────────

def ffmpeg_path() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    # Common Windows install locations
    candidates = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Tools\ffmpeg\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        "ffmpeg not found in PATH or common locations.\n"
        "Download from https://www.gyan.dev/ffmpeg/builds/ and add to PATH."
    )

def get_video_duration(ffmpeg: str, path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    ffprobe = str(Path(ffmpeg).parent / "ffprobe.exe")
    if not os.path.exists(ffprobe):
        ffprobe = "ffprobe"
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0

def run(cmd: list, desc: str = ""):
    """Run subprocess, print output on error."""
    print(f"\n[RUN] {desc or ' '.join(cmd[:4])}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("STDOUT:", result.stdout[-2000:])
        print("STDERR:", result.stderr[-2000:])
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode}): {desc}")
    return result

# ─────────────────────────── TRIM CLIP TO TEMP ────────────────────────────────

def prepare_clip(ffmpeg: str, clip_path: Path, shot: dict, out_path: Path, idx: int):
    """
    Trim (if start/end set) and scale clip to TARGET resolution + FPS.
    Re-encodes to a lossless intermediate (utvideo/ffv1) so concat is fast.
    """
    vf_parts = [
        f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease",
        f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2",
        f"fps={TARGET_FPS}",
        "format=yuv420p",
    ]
    vf = ",".join(vf_parts)

    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning"]

    if shot["start"] is not None:
        cmd += ["-ss", str(shot["start"])]
    cmd += ["-i", str(clip_path)]
    if shot["end"] is not None:
        cmd += ["-to", str(shot["end"] - (shot["start"] or 0))]

    cmd += [
        "-vf", vf,
        "-c:v", "ffv1",          # lossless for intermediate
        "-c:a", "pcm_s16le",
        str(out_path)
    ]
    run(cmd, f"Prepare clip {idx:03d}: {clip_path.name}")

# ─────────────────────────── MAIN ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Cold Static Eps 3 — Video Assembler v2")
    print("=" * 60)

    # Validate working directory
    if not WORK_DIR.exists():
        sys.exit(f"[ERROR] WORK_DIR does not exist: {WORK_DIR}")

    os.chdir(WORK_DIR)

    # Find ffmpeg
    ffmpeg = ffmpeg_path()
    print(f"[OK] ffmpeg: {ffmpeg}")

    # Find VO
    vo_file = find_vo_file(WORK_DIR)
    print(f"[OK] VO file: {vo_file.name}")

    # Parse shotlist
    if not SHOTLIST.exists():
        sys.exit(f"[ERROR] Shotlist not found: {SHOTLIST}")
    shots = parse_shotlist(SHOTLIST)
    print(f"[OK] Shotlist parsed: {len(shots)} shots")

    # Find clips
    all_clips = find_all_clips(WORK_DIR, total=70)
    print(f"[OK] Found {len(all_clips)}/70 clips")

    # Filter shots to only existing clips
    valid_shots = []
    for s in shots:
        if s["clip"] in all_clips:
            valid_shots.append(s)
        else:
            print(f"[SKIP] Shot references missing clip {s['clip']}: {s['label']}")
    print(f"[OK] {len(valid_shots)} shots with valid clips")

    if not valid_shots:
        sys.exit("[ERROR] No valid shots to assemble.")

    # Prepare temp dir
    TEMP_DIR.mkdir(exist_ok=True)

    # ── Step 1: Prepare (trim + scale) each clip ──────────────────────────────
    print(f"\n[STEP 1/3] Preparing {len(valid_shots)} clips to intermediate...")
    prepared = []
    for i, shot in enumerate(valid_shots):
        clip_path = all_clips[shot["clip"]]
        out_path  = TEMP_DIR / f"part_{i:04d}.mkv"
        if out_path.exists():
            print(f"  [SKIP] {out_path.name} already exists")
        else:
            prepare_clip(ffmpeg, clip_path, shot, out_path, i)
        prepared.append(out_path)

    # ── Step 2: Concat all prepared clips ─────────────────────────────────────
    print(f"\n[STEP 2/3] Concatenating {len(prepared)} clips...")
    concat_list = TEMP_DIR / "concat.txt"
    with open(concat_list, "w") as f:
        for p in prepared:
            f.write(f"file '{p.as_posix()}'\n")

    concat_video = TEMP_DIR / "concat_raw.mkv"
    run([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(concat_video)
    ], "Concatenate clips")

    # ── Step 3: Final encode with NVENC + VO audio ────────────────────────────
    print(f"\n[STEP 3/3] Final encode → {OUTPUT_FILE.name}")

    video_dur = get_video_duration(ffmpeg, concat_video)
    vo_dur    = get_video_duration(ffmpeg, vo_file)
    print(f"  Video duration : {video_dur:.1f}s")
    print(f"  VO duration    : {vo_dur:.1f}s")

    if USE_NVENC:
        vcodec_args = [
            "-c:v", "h264_nvenc",
            "-preset", "p4",           # balanced quality/speed
            "-rc", "vbr",
            "-cq", str(NVENC_CQ),
            "-b:v", "0",
            "-maxrate", "80M",
            "-bufsize", "160M",
            "-profile:v", "high",
            "-level", "6.2",
            "-pix_fmt", "yuv420p",
        ]
        print("  Encoder: h264_nvenc (RTX 2070)")
    else:
        vcodec_args = [
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
        ]
        print("  Encoder: libx264 (CPU fallback)")

    # Mix: video audio (if any) + VO
    # If concat_video has audio, we mix it; otherwise we just use VO
    # Use amix with VO as primary (duration=first means VO duration),
    # but limit to video duration if video is shorter
    final_dur = min(video_dur, vo_dur) if vo_dur > 0 else video_dur

    cmd_final = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "info",
        "-i", str(concat_video),
        "-i", str(vo_file),
        "-filter_complex",
            # Scale/fps already done; just pass video through
            # Mix audio: VO only (clip audio dropped for clean VO)
            "[1:a]apad,atrim=duration=" + str(final_dur) + "[vo];"
            "[vo]volume=1.0[aout]",
        "-map", "0:v",
        "-map", "[aout]",
    ] + vcodec_args + [
        "-c:a", "aac",
        "-b:a", AUDIO_BR,
        "-t", str(final_dur),
        "-movflags", "+faststart",
        str(OUTPUT_FILE)
    ]

    run(cmd_final, f"Final encode → {OUTPUT_FILE.name}")

    print(f"\n{'=' * 60}")
    print(f"[DONE] Output: {OUTPUT_FILE}")
    print(f"       Size  : {OUTPUT_FILE.stat().st_size / 1024**3:.2f} GB")
    print(f"{'=' * 60}")

    # Cleanup temp
    answer = input("\nDelete temp files? [y/N]: ").strip().lower()
    if answer == "y":
        shutil.rmtree(TEMP_DIR)
        print("[OK] Temp files deleted.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[ABORTED] by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
