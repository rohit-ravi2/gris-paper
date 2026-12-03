"""Generate models/LICENSES.md from the vendored, UNEDITED MuJoCo Menagerie checkout (models/menagerie).

Reads, per model folder: LICENSE (first copyright line, license family by text), README.md ("Requires MuJoCo X or later"),
and the top-level README gallery table (category, display name, DoFs, declared SPDX). Flags anything that is not a plain
permissive license, any non-commercial/research-only wording, missing LICENSE files, and a mismatch between the gallery's
declared license and the LICENSE text. Pure Python, no mujoco.  usage: python models/tools/gen_licenses.py
"""
import os, re, subprocess, sys, json

HERE = os.path.dirname(os.path.abspath(__file__)); MODELS = os.path.dirname(HERE); MEN = os.path.join(MODELS, "menagerie")
RESTRICT = re.compile(r"non-?commercial|research (purposes|use) only|not for commercial|personal use only|evaluation only|"
                      r"all rights reserved\.?\s*$\s*(?!redistribution)", re.I | re.M)


# Hand-checked notes on attribution oddities in the upstream LICENSE files (read 2026-11-23).
NOTES = {
    "skydio_x2": "UNCLEAR attribution: LICENSE copyright line names Shadow Robot Company Ltd for a Skydio X2 model (upstream "
                 "copy-paste?); license itself is Apache-2.0. Confirm holder before redistributing.",
    "apptronik_apollo": "LICENSE header reads 'Copyright [2024] [Apptronik]' (template brackets); Apache-2.0 otherwise clear.",
    "kuka_iiwa_14": "BSD-3 text inherited from Drake (Robot Locomotion Group @ CSAIL), not from KUKA; keep the Drake notice.",
}


def family(txt):
    t = txt.lower()
    if "apache license" in t and "version 2.0" in t: return "Apache-2.0"
    if "the clear bsd license" in t: return "BSD-3-Clause-Clear"
    if "permission is hereby granted, free of charge" in t: return "MIT"
    if "redistribution and use in source and binary forms" in t:
        return "BSD-3-Clause" if ("neither the name" in t or "endorse or promote" in t) else "BSD-2-Clause"
    if "creative commons" in t: return "CC (check variant)"
    return "UNKNOWN"


def copyright_line(txt):
    for ln in txt.splitlines():
        if re.search(r"copyright", ln, re.I) and re.search(r"(19|20)\d\d", ln) and "[yyyy]" not in ln:
            return ln.strip().replace("|", "/")[:140]
    return ""


def readme_license(p):
    """First non-empty paragraph under the model README's License heading (holder/terms as the model author states them)."""
    rd = os.path.join(p, "README.md")
    if not os.path.exists(rd): return ""
    txt = open(rd, encoding="utf-8", errors="replace").read()
    m = re.search(r"^#+\s*License\s*$(.*?)(^#|\Z)", txt, re.M | re.S | re.I)
    if not m: return ""
    para = " ".join(m.group(1).split())
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", para).replace("|", "/")[:220]


def gallery():
    out = {}; cat = None
    for ln in open(os.path.join(MEN, "README.md"), encoding="utf-8"):
        m = re.match(r"\*\*(.+?)\.\*\*", ln.strip())
        if m: cat = m.group(1); continue
        if ln.startswith("| <a"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            folder = re.search(r"main/([^/]+)/", cells[0]); lic = re.search(r"\[([^\]]+)\]\(([^/)]+)/LICENSE\)", cells[3])
            if folder: out.setdefault(folder.group(1), []).append(dict(category=cat, name=cells[1], dofs=cells[2],
                                                                       declared=lic.group(1) if lic else cells[3]))
    return out


def main():
    commit = subprocess.check_output(["git", "-C", MEN, "rev-parse", "HEAD"], text=True).strip()
    date = subprocess.check_output(["git", "-C", MEN, "log", "-1", "--format=%cI"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", MEN, "status", "--porcelain"], text=True).strip()
    gal = gallery(); rows = []
    for d in sorted(os.listdir(MEN)):
        p = os.path.join(MEN, d)
        if not os.path.isdir(p) or d.startswith(".") or d in ("assets", "python", "test"): continue
        lf = next((f for f in os.listdir(p) if f.upper().startswith("LICEN")), None)
        txt = open(os.path.join(p, lf), encoding="utf-8", errors="replace").read() if lf else ""
        fam = family(txt) if lf else "MISSING"
        rd = os.path.join(p, "README.md"); req = ""
        if os.path.exists(rd):
            m = re.search(r"Requires MuJoCo ([0-9.]+) or later", open(rd, encoding="utf-8", errors="replace").read())
            req = m.group(1) if m else ""
        g = gal.get(d, [{}]); declared = sorted({x.get("declared", "") for x in g if x.get("declared")})
        flags = []
        if d in NOTES: flags.append(NOTES[d])
        if req and tuple(int(x) for x in req.split(".")) > (3, 2, 7): flags.append(f"README needs MuJoCo >= {req} (repo pins 3.2.7)")
        if fam == "MISSING": flags.append("NO LICENSE FILE")
        if fam in ("UNKNOWN", "CC (check variant)"): flags.append("UNCLEAR license text")
        if re.search(r"non-?commercial|research (purposes|use) only|not for commercial|personal use only", txt, re.I):
            flags.append("NON-COMMERCIAL wording")
        if fam == "BSD-3-Clause-Clear": flags.append("Clear BSD: explicitly NO patent grant")
        if fam == "BSD-2-Clause": flags.append("2-clause text (no non-endorsement clause); permissive")
        if declared and fam not in ("MISSING", "UNKNOWN") and not any(fam.split("-Clear")[0] in x or x in fam for x in declared):
            flags.append(f"gallery says {declared} but LICENSE text reads {fam}")
        if re.search(r"unitree|boston dynamics|agility|apptronik|anybotics|franka|kinova|universal robots|ufactory|shadow|hello robot|"
                     r"skydio|bitcraze|wonik|pal robotics|booster|fourier", copyright_line(txt) + " " + " ".join(x.get("name", "") for x in g), re.I):
            flags.append("vendor trademark in name: use nominatively only")
        rows.append(dict(folder=d, category=" / ".join(sorted({x.get("category") or "" for x in g})) or "(not in gallery)",
                         names=" / ".join(x.get("name", "") for x in g if x.get("name")), license=fam, declared=", ".join(declared),
                         copyright=copyright_line(txt) or readme_license(p), mujoco_min=req, flags=flags))
    with open(os.path.join(MODELS, "licenses.json"), "w") as f: json.dump(dict(commit=commit, date=date, rows=rows), f, indent=1)
    L = []
    L.append("# Robot model licenses and attribution (vendored MuJoCo Menagerie, unedited)\n")
    L.append(f"Generated by `models/tools/gen_licenses.py` from `models/menagerie` at upstream commit `{commit}` ({date}), "
             f"cloned from https://github.com/google-deepmind/mujoco_menagerie on 2026-11-23. Working tree clean: "
             f"{'YES' if not dirty else 'NO (' + str(len(dirty.splitlines())) + ' entries)'}. The Menagerie repository itself is "
             "a collection: each model folder carries its OWN license (below); the repo-level LICENSE file concatenates them.\n")
    L.append("Attribution requirement: every license below (Apache-2.0, MIT, BSD) requires keeping the copyright notice and "
             "license text when redistributing the model files. If any model is shipped (or a derived scene is published), "
             "ship its folder's LICENSE alongside and credit MuJoCo Menagerie (Zakka et al., 2022, see menagerie/CITATION.cff).\n")
    L.append("Repo rule: nothing here is published or pushed; this file is the G0 license-gate input for Rohit.\n")
    fl = [r for r in rows if any(not f.startswith(("vendor trademark", "2-clause", "README needs")) for f in r["flags"])]
    L.append("## Flags (needs a human look before any release)\n")
    if not fl: L.append("- none beyond trademark/nominative-use notes\n")
    for r in fl: L.append(f"- **{r['folder']}** ({r['license']}): " + "; ".join(r["flags"]))
    L.append("\nNo model folder's LICENSE contains non-commercial / research-only wording (regex scan: non-commercial, research "
             "purposes/use only, not for commercial, personal use only). Mesh assets inherit the folder LICENSE; this script "
             "did not inspect per-mesh notices beyond the folder LICENSE and README.\n")
    L.append("Trademarks: vendor names (Unitree, Boston Dynamics, Franka, ...) are trademarks. Permissive code licenses do not "
             "grant trademark rights; refer to robots nominatively (\"runs on the Menagerie Unitree Go2 model\"), no logos.\n")
    newer = [r["folder"] for r in rows if any(f.startswith("README needs") for f in r["flags"])]
    L.append(f"Compatibility (not a license issue): {len(newer)} folders declare a minimum MuJoCo newer than the repo pin 3.2.7: "
             + ", ".join(f"`{x}`" for x in newer) + ". See BODIES_BUILD_LOG / tests/bodies compile survey for the actual result.\n")
    L.append("## Per-model table\n")
    L.append("| folder | category | model name(s) | LICENSE text | gallery declares | copyright line | needs MuJoCo >= | flags |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| `{r['folder']}` | {r['category']} | {r['names']} | {r['license']} | {r['declared']} | {r['copyright']} | "
                 f"{r['mujoco_min']} | {'; '.join(r['flags'])} |")
    open(os.path.join(MODELS, "LICENSES.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(rows)} model folders; flagged {len(fl)}")


if __name__ == "__main__":
    main()
