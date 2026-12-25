#!/usr/bin/env python3
"""Download real human motion-capture dance routines for Unitree G1 (29-DOF).

Source dataset (public, CC-BY-4.0):
    https://huggingface.co/datasets/exptech/g1-moves
    Performed by Jasmine Coro & bonus dancers, retargeted to Unitree G1 29-DOF
    at 60 FPS (36-column CSV: root_pos[3] + root_quat_xyzw[4] + 29 joint angles).

Default tempo mapping saved into ./mocap_dances/:
    - medium_tempo.csv <- J_Dance0_StepTouch   (upbeat pop step-touch)
    - slow_tempo.csv   <- J_Dance7_Party       (smooth expressive dance played at slow pace)
    - fast_tempo.csv   <- J_Dance5_Hype        (very fast, high-energy rhythmic hype dance)

Usage:
    python3 download_dances.py
    python3 download_dances.py --list
    python3 download_dances.py --clip slow J_Dance1_Modern
    python3 download_dances.py --clip medium J_ShortDance14_Disco
    python3 download_dances.py --clip fast J_Dance5_Hype
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import urllib.error
import urllib.request

HF_BASE_URL = "https://huggingface.co/datasets/exptech/g1-moves/resolve/main/dance"
MOCAP_DIR = Path(__file__).resolve().parent / "mocap_dances"

DEFAULT_CLIPS = {
    "medium_tempo": "J_Dance0_StepTouch",
    "slow_tempo": "J_Dance7_Party",
    "fast_tempo": "J_Dance5_Hype",
}

TEMPO_ALIASES = {
    "medium": "medium_tempo",
    "medium_tempo": "medium_tempo",
    "1": "medium_tempo",
    "slow": "slow_tempo",
    "slow_tempo": "slow_tempo",
    "2": "slow_tempo",
    "fast": "fast_tempo",
    "fast_tempo": "fast_tempo",
    "3": "fast_tempo",
}

AVAILABLE_CLIPS = (
    # Curated highlights from exptech/g1-moves (dance/)
    ("J_Dance0_StepTouch", "Upbeat pop step-touch (great for medium tempo)"),
    ("J_Dance1_Modern", "Fluid expressive modern dance (great for slow ballads)"),
    ("J_Dance2_Salsa", "Smooth Latin salsa groove (great for slow/Latin tempo)"),
    ("J_Dance3_Woah", "Hip-hop / pop groove"),
    ("J_Dance4_Broadway", "Expressive theatrical Broadway dance"),
    ("J_Dance5_Hype", "High-energy hype party dance (great for fast tempo)"),
    ("J_Dance6_Sassy", "Confident pop sassy groove"),
    ("J_Dance7_Party", "Energetic upbeat party pop (great for fast tempo)"),
    ("J_Dance8_WestCoast", "Smooth West Coast groove"),
    ("J_Dance9_PeaceMaker", "Funky rhythmic pop dance"),
    ("J_Dance11_Gnarly", "Dynamic sharp hip-hop"),
    ("J_Dance12_LushLife", "Smooth rhythmic pop"),
    ("J_ShortDance13_SingleLadies", "Pop choreography (medium/fast)"),
    ("J_ShortDance14_Disco", "Classic disco groove (great for medium tempo)"),
    ("J_ShortDance15_Nineties", "90s pop dance groove"),
    ("J_ShortDance16_JazzWalk", "Jazz dance routine"),
    ("J_Dance17_Shuffle", "Fast energetic shuffle (great for fast tempo)"),
    ("J_Dance18_TikTok", "Trendy pop/TikTok dance (medium/fast)"),
    ("J_Dance19_LetsGO", "High-energy upbeat dance"),
    ("J_Dance20_DWG", "Rhythmic contemporary pop"),
    ("J_Dance21_Blunt", "Modern hip-hop"),
    ("J_Dance22_Thrilling", "Retro pop choreography"),
    ("J_Dance23_MidnightSun", "Smooth flowing dance (great for slow tempo)"),
    ("B_DadDance", "Fun classic dad dance"),
    ("B_LongDance", "Extended freestyle dance"),
    ("B_SpiralDance", "Flowing spiral moves"),
    ("B_StretchDance", "Slow fluid stretch dance"),
    ("B_WiggleDance", "Playful upbeat wiggle groove"),
)


def clip_url(clip_name: str) -> str:
    return f"{HF_BASE_URL}/{clip_name}/retarget/{clip_name}.csv"


def validate_csv(path: Path) -> tuple[int, int]:
    """Validate that the CSV is a non-empty 36-column numeric trajectory."""
    rows = 0
    cols = 0
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            vals = [float(x) for x in row]
            if rows == 0:
                cols = len(vals)
            elif len(vals) != cols:
                raise ValueError(f"Inconsistent column count at row {rows}: {len(vals)} != {cols}")
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"Non-finite value at row {rows}")
            rows += 1
    if rows < 30:
        raise ValueError(f"CSV has too few frames ({rows})")
    if cols != 36:
        raise ValueError(f"Expected 36 columns (7 root + 29 DOF), got {cols}")
    return rows, cols


def download_clip(tempo_key: str, clip_name: str, out_dir: Path = MOCAP_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    url = clip_url(clip_name)
    dest = out_dir / f"{tempo_key}.csv"
    meta = out_dir / f"{tempo_key}.txt"
    tmp = out_dir / f".{tempo_key}.csv.tmp"

    print(f"Downloading {tempo_key} <- {clip_name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "unitree-g1-dance-loader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc

    tmp.write_bytes(data)
    try:
        rows, cols = validate_csv(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    tmp.replace(dest)
    meta.write_text(f"{clip_name}\n", encoding="utf-8")
    dur_s = rows / 60.0
    print(
        f"  OK: saved {dest.name} ({rows} frames @ 60 FPS = {dur_s:.1f} s, {cols} cols)",
        flush=True,
    )
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Unitree G1 (29-DOF) real human mocap dance CSVs from exptech/g1-moves"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all 28 available human mocap dance clips from exptech/g1-moves",
    )
    parser.add_argument(
        "--clip",
        nargs=2,
        metavar=("TEMPO", "CLIP_NAME"),
        action="append",
        help="Assign a specific clip to slow/medium/fast (e.g. --clip slow J_Dance1_Modern)",
    )
    args = parser.parse_args()

    if args.list:
        print("Available Unitree G1 (29-DOF) mocap dance clips in exptech/g1-moves:\n")
        for name, desc in AVAILABLE_CLIPS:
            print(f"  {name:28s} - {desc}")
        print("\nExample: python3 download_dances.py --clip slow J_Dance1_Modern")
        return 0

    targets = dict(DEFAULT_CLIPS)
    if args.clip:
        targets = {}
        for tempo_arg, clip_name in args.clip:
            key = TEMPO_ALIASES.get(tempo_arg.strip().lower())
            if key is None:
                print(f"Unknown tempo '{tempo_arg}'. Use slow, medium, or fast.", file=sys.stderr)
                return 2
            targets[key] = clip_name.strip()

    print(f"Target folder: {MOCAP_DIR}\n", flush=True)
    for tempo_key, clip_name in targets.items():
        try:
            download_clip(tempo_key, clip_name, MOCAP_DIR)
        except Exception as exc:
            print(f"  ERROR for {tempo_key} ({clip_name}): {exc}", file=sys.stderr)
            return 1

    print("\nAll mocap dance routines downloaded and verified!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
