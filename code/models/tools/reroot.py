"""Derived, pose-preserving RE-ROOT of a multi-root vendored model (bodies-dev 2026-11-23). The vendored file is never edited.

usage: python models/tools/reroot.py <vendored model.xml> <new root body> <child root bodies...> -- <out dir> [scene.xml]
The named top-level bodies are moved (XML elements, unchanged) under the new root. This is exact iff the new root's own frame is
the world frame (no pos/quat/euler/axisangle/xyaxes/zaxes on it), which is checked; compiled world poses are re-verified by
tests/bodies/test_bodies_reroot.py. meshdir/texturedir are rewritten to absolute vendored paths."""
import os, sys, xml.etree.ElementTree as ET
ORIENT = ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis")


def reroot(src, root, children, out_dir, scene=None):
    src = os.path.abspath(src); vdir = os.path.dirname(src); T = ET.parse(src); R = T.getroot()
    wb = R.find("worldbody"); top = {b.get("name"): b for b in wb.findall("body")}
    nr = top[root]
    bad = [k for k in ORIENT if nr.get(k) not in (None, "0 0 0", "1 0 0 0")]
    if bad: raise ValueError(f"new root {root!r} has its own frame ({bad}); a pure re-parent would move the children")
    for c in children:
        e = top[c]; wb.remove(e); nr.append(e)
    comp = R.find("compiler")
    for k in ("meshdir", "texturedir", "assetdir"):
        if comp is not None and comp.get(k) is not None and not os.path.isabs(comp.get(k)): comp.set(k, os.path.join(vdir, comp.get(k)))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(src))[0] + "_rerooted.xml"; T.write(os.path.join(out_dir, base))
    outs = [os.path.join(out_dir, base)]
    if scene:
        S = ET.parse(os.path.abspath(scene)); SR = S.getroot()
        for inc in SR.iter("include"):
            if os.path.basename(inc.get("file")) == os.path.basename(src): inc.set("file", base)
        sc = SR.find("compiler")
        for k in ("meshdir", "texturedir", "assetdir"):
            if sc is not None and sc.get(k) is not None and not os.path.isabs(sc.get(k)): sc.set(k, os.path.join(vdir, sc.get(k)))
        p = os.path.join(out_dir, "scene.xml"); S.write(p); outs.append(p)
    return outs


if __name__ == "__main__":
    a = sys.argv[1:]; i = a.index("--"); src, root, *ch = a[:i]; out = a[i + 1]; scene = a[i + 2] if len(a) > i + 2 else None
    print(reroot(src, root, ch, out, scene))
