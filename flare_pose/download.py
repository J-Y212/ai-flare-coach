"""Download candidate flare videos with yt-dlp (run on your own machine).

    python -m flare_pose.download -o videos/                # curated list + default searches
    python -m flare_pose.download -o videos/ --no-search    # curated list only
    python -m flare_pose.download -o videos/ --search "ytsearch20:airflare fail"

Videos are capped at 480p (plenty for pose) and `--max-minutes` long. A
<id>.info.json is kept next to each video so the dataset can cite its URL.
These videos are not licensed for redistribution: keep them out of git.
"""
from __future__ import annotations

import argparse
from pathlib import Path

# Curated from titles/descriptions (see docs/footage.md); "expect" is a hint only.
CURATED = {
    "VpRCcXZoPP0": "fail",      # Breakdance Decoded: 4 common flare mistakes
    "esIS0N7YMCI": "fail",      # Coach Sambo: flare mistakes + fix
    "DoGCp-SRikc": "mixed",     # Flare progress full (uncut), 2017-2021
    "knXqd-C2F5k": "fail",      # Flare training day 1
    "Q5gb8h8xE1g": "fail",      # First day of learning flares and windmills
    "VUYgSwAGU84": "mixed",     # Flare progression 1 year
    "wpSYb9BHGng": "success",   # SLO-MO stance: Thomas flares ft. Yosshi (slow motion!)
    "aZqmAUnrpbk": "success",   # Flare battle (40 flares), World Bboy Classic 2017
    "qkrJ6GnMrb0": "success",   # Breakdance flare compilation
    "U9fwIe6Cgjk": "success",   # Kurt Thomas flares
    "zAPoR8bWF8g": "success",   # Women can flair too (gymnastics)
    "hfPTsdVQLTQ": "success",   # Floor flares to breakdance variation
    "cpImjWHoc8U": "success",   # How to flare with B-Boy Lil G
    "8w2OAzzwl84": "success",   # Learn how to do flares step by step
    "O-KQiLSTxxo": "success",   # Learn how to flare
    "Sz5rd22PCSI": "success",   # Learn how to flare
    "HdYctcKB8oQ": "success",   # Flare tutorial
    "BA8R4ddUvX4": "success",   # Flare (Thomas) tutorial
}

SEARCHES = [
    "ytsearch25:flare fail breakdance",
    "ytsearch25:flare progress bboy",
    "ytsearch25:how to flare breaking tutorial",
    "ytsearch20:flares breakdance practice session",
    "ytsearch15:thomas flair gymnastics floor",
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default="videos")
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--search", action="append", help="extra yt-dlp search query (repeatable)")
    ap.add_argument("--max-minutes", type=float, default=15)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args(argv)

    import yt_dlp

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = [f"https://www.youtube.com/watch?v={v}" for v in CURATED]
    if not args.no_search:
        targets += SEARCHES
    targets += args.search or []

    def short_enough(info, *, incomplete):
        d = info.get("duration")
        if d and d > args.max_minutes * 60:
            return f"skip: {d / 60:.0f} min > {args.max_minutes}"
        if info.get("is_live"):
            return "skip: live"
        return None

    opts = {
        "format": f"bv*[height<={args.height}][ext=mp4]+ba[ext=m4a]/b[height<={args.height}]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(out / "%(id)s.%(ext)s"),
        "writeinfojson": True,
        "match_filter": short_enough,
        "ignoreerrors": True,
        "download_archive": str(out / "downloaded.txt"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        for t in targets:
            print("[get]", t)
            ydl.download([t])
    vids = sorted(out.glob("*.mp4"))
    print(f"{len(vids)} videos in {out}")


if __name__ == "__main__":
    main()
