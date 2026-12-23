"""Do the Juelich videos line up in time with the position files? Also saves one picture per experiment."""
import io, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import av, cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def pairs():
    out = []
    for d in sorted(DATA.glob("juelich_*")):
        v = next(z for z in d.glob("*.zip") if "ideo" in z.name)
        t = next(z for z in d.glob("*.zip") if "raj" in z.name)
        names = {Path(n).stem: n for n in zipfile.ZipFile(t).namelist() if n.endswith(".txt") and "__MACOSX" not in n}
        for n in zipfile.ZipFile(v).namelist():
            if n.endswith(".mp4") and "__MACOSX" not in n:
                out.append((d.name, Path(n).stem, str(v), n, str(t), names.get(Path(n).stem)))
    return out


def look(p):
    exp, run, vz, vn, tz, tn = p
    dst = DATA / exp / "videos"
    dst.mkdir(exist_ok=True)
    f = dst / Path(vn).name
    if not f.exists():
        f.write_bytes(zipfile.ZipFile(vz).read(vn))
    c = av.open(str(f)); s = c.streams.video[0]
    dur = float(s.duration * s.time_base) if s.duration else 0
    line = f"{exp[8:]:12}{run:18} video {s.width}x{s.height} {float(s.average_rate):5.2f} fps {s.frames:6} frames {dur:7.1f} s"
    if tn:
        raw = zipfile.ZipFile(tz).read(tn).decode("utf-8", "ignore")
        m = re.search(r"framerate:?\s*([\d.]+)", raw[:1500], re.I); fps = float(m[1]) if m else 25.
        fr = np.loadtxt(io.StringIO(raw), comments="#", usecols=1)
        line += f" | positions {fps:.0f} fps, {fr.min()/fps:6.1f} to {fr.max()/fps:7.1f} s, frames {fr.max():.0f}"
    else:
        line += " | no positions"
    c.seek(int(dur * .5 / s.time_base), stream=s)
    img = next(c.decode(s)).to_ndarray(format="bgr24")
    return line, exp, cv2.resize(img, (480, 320))


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        r = list(ex.map(look, pairs()))
    print("\n".join(x[0] for x in r))
    first = {}
    for x in r: first.setdefault(x[1], x[2])
    u = [cv2.resize(cv2.imread(str(next((DATA/'ucsd/extracted/UCSD_Anomaly_Dataset.v1p2'/k/'Train/Train001').glob('100.tif')))), (480, 320)) for k in ("UCSDped1", "UCSDped2")]
    im = list(first.values()) + u
    cv2.imwrite(str(ROOT / "results/scenes.jpg"), np.vstack([np.hstack(im[k:k + 3]) for k in (0, 3)]))
