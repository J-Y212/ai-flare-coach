"""Convert BRACE segment keypoint JSONs to flare_pose *.raw.npz (for --from-raw)."""
import json, re, sys
from pathlib import Path
import numpy as np

def convert(src: Path, dst_dir: Path, fps: float = 30.0):
    d = json.loads(src.read_text())
    m = re.match(r"(.+)_(\d+)-(\d+)_(\w+?)\.json", src.name)
    vid, s, e, mv = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    T = e - s + 1
    kpts = np.full((T, 17, 2), np.nan, np.float32)
    conf = np.zeros((T, 17), np.float32)
    for k, v in d.items():
        f = int(re.search(r"img-(\d+)", k).group(1)) - s
        if 0 <= f < T:
            a = np.asarray(v["keypoints"], np.float32)
            kpts[f] = a[:, :2]; conf[f] = a[:, 2]
    name = f"brace_{vid}_{s}-{e}_{mv}"
    np.savez_compressed(dst_dir / f"{name}.raw.npz", kpts=kpts, conf=conf, fps=fps,
                        frame_hw=np.array((1080, 1920)), rotation_k=np.full(T, -1))
    return name, T, float(np.isfinite(kpts[:, 0, 0]).mean())

if __name__ == "__main__":
    src_root, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_root.rglob(f"*_{sys.argv[3] if len(sys.argv)>3 else 'powermove'}.json*")):
        print(*convert(p, dst))
