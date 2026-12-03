"""Highlight reel from dramatic dev clips (engineering media; not evidence). MIT licence.

  python tools/make_reel.py OUT.mp4 --clips DIR --picks DIR [--n 12] [--seg 3.5] [--title "..."]
Ranks clips by their pick's motion score (render_dramatic.py select), keeps at most one clip per body form family so the reel
shows variety, cuts each clip's most active window of --seg seconds (largest mean frame difference), and joins them after a
short title card. Total = n * seg + title (aim 30-60 s)."""
import argparse, glob, json, os
import numpy as np

FPS = 30


def _active_window(frames, seg):
    k = int(seg * FPS)
    if len(frames) <= k: return 0, len(frames)
    diff = np.array([0.0] + [float(np.mean(np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16)))) for i in range(1, len(frames))])
    c = np.convolve(diff, np.ones(k), mode="valid"); a = int(np.argmax(c)); return a, a + k


def _card(text, sub, w, h, n):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (w, h), (8, 10, 14)); dr = ImageDraw.Draw(im)
    f1 = ImageFont.load_default(size=h // 11); f2 = ImageFont.load_default(size=h // 26)
    dr.text((w // 12, h // 2 - h // 8), text, fill=(255, 255, 255), font=f1); dr.text((w // 12, h // 2 + h // 20), sub, fill=(170, 170, 170), font=f2)
    return [np.asarray(im)] * n


def main():
    import imageio.v2 as io
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--clips", required=True); ap.add_argument("--picks", required=True)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--seg", type=float, default=3.5)
    ap.add_argument("--title", default="movement-law: 100 verified behaviours"); ap.add_argument("--families", default="")
    a = ap.parse_args()
    fam = json.loads(a.families) if a.families else {}
    cand = []
    for pp in glob.glob(os.path.join(a.picks, "*.json")):
        pk = json.load(open(pp)); clip = os.path.join(a.clips, os.path.basename(pp)[:-5] + ".mp4")
        if pk.get("ok") and os.path.exists(clip): cand.append((pk.get("score", 0.0), pk["skill"], pk["body"], clip))
    cand.sort(reverse=True); chosen, used = [], {}
    for sc, s, b, c in cand:
        f = fam.get(s, b); 
        if used.get(f, 0) >= 2: continue                          # at most two clips per family (body / form)
        used[f] = used.get(f, 0) + 1; chosen.append((sc, s, b, c))
        if len(chosen) >= a.n: break
    w = io.get_writer(a.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8); total = 0; shape = None; log = []
    try:
        for s, b, c in [(x[1], x[2], x[3]) for x in chosen]:
            fr = [f for f in io.get_reader(c)]
            if shape is None:
                shape = fr[0].shape
                for f in _card(a.title, "dev renders, MuJoCo simulation, not certificates", shape[1], shape[0], int(1.8 * FPS)): w.append_data(f); total += 1
            if fr[0].shape != shape: continue
            i0, i1 = _active_window(fr, a.seg)
            for f in fr[i0:i1]: w.append_data(f); total += 1
            log.append(dict(skill=s, body=b, clip=os.path.basename(c), t0=round(i0 / FPS, 2), t1=round(i1 / FPS, 2)))
    finally: w.close()
    print(json.dumps(dict(out=a.out, seconds=round(total / FPS, 1), segments=log), indent=1))


if __name__ == "__main__": main()
