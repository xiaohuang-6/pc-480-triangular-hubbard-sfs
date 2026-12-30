#!/usr/bin/env python3
"""
Repository hygiene, manifest SHA-256, leak scan, PYC check, and issue-body
format validator for PC-480.
"""

if not __debug__:
    raise SystemExit(2)

import hashlib
import json
import os
import re
import sys

LEAK_PATTERNS = [
    "/" + "pscratch/sd/",
    "/" + "global/homes/",
    "gho_" + r"[A-Za-z0-9]{10,}",
    "ghp_" + r"[A-Za-z0-9]{10,}",
    "sk-" + r"[A-Za-z0-9]{20,}",
    "answer_" + "keys/",
    "xhuang6" + r"@[\w.-]+",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root):
    entries = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__"))
        for fn in sorted(fns):
            if fn == "manifest.json":
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            entries[rel] = sha256_file(full)
    return {"schema": "pc-manifest/1", "files": entries}


def check_repo(root, write_manifest=False):
    errors = []
    pyc_count = 0
    leak_hits = 0
    forbidden_hits = []
    for dp, dns, fns in os.walk(root):
        if "__pycache__" in dns:
            pyc_count += 1
        dns[:] = sorted(d for d in dns if d != ".git")
        for fn in sorted(fns):
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root)
            ext = os.path.splitext(fn)[1].lower()
            if ext in (".pyc", ".pyo"):
                pyc_count += 1
            if ext in (".pdf", ".tex", ".bib", ".aux", ".dvi"):
                forbidden_hits.append(rel)
            if fn == "manifest.json" or ext in (".png", ".jpg", ".o"):
                continue
            try:
                txt = open(full, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for pat in LEAK_PATTERNS:
                if re.search(pat, txt):
                    leak_hits += 1
                    errors.append(f"LEAK_HIT [{pat}] in {rel}")

    if pyc_count:
        errors.append(f"PYC_COUNT={pyc_count}")
    if forbidden_hits:
        errors.append(f"FORBIDDEN_FILES={forbidden_hits}")

    mpath = os.path.join(root, "manifest.json")
    expected = build_manifest(root)
    if write_manifest:
        with open(mpath, "w") as f:
            json.dump(expected, f, indent=2, sort_keys=True)
            f.write("\n")
        m_status = f"WROTE {len(expected['files'])} entries"
    else:
        if not os.path.exists(mpath):
            errors.append("manifest.json missing")
            m_status = "MISSING"
        else:
            actual = json.load(open(mpath))
            if actual != expected:
                act_f = actual.get("files", {})
                exp_f = expected["files"]
                diff_k = sorted(k for k in set(act_f) | set(exp_f) if act_f.get(k) != exp_f.get(k))
                errors.append(f"MANIFEST_MISMATCH: {diff_k[:10]}")
                m_status = f"MISMATCH ({len(diff_k)} files)"
            else:
                m_status = f"VERIFIED {len(expected['files'])} files"

    # Check math delimiter balance in README.md and proof.md
    for md in ("README.md", "proof.md"):
        p = os.path.join(root, md)
        if os.path.exists(p):
            e_md = check_markdown_math(open(p, encoding="utf-8").read(), md)
            errors.extend(e_md)

    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    print(f"MANIFEST={m_status}")
    if errors:
        for e in errors:
            print("ERROR:", e)
        return 1
    return 0


def check_markdown_math(text, label):
    errs = []
    # Strip fenced code blocks and inline code spans before counting $ / $$
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)
    n_dd = len(re.findall(r"\$\$", stripped))
    if n_dd % 2 != 0:
        errs.append(f"{label}: unbalanced $$ count={n_dd}")
    no_dd = re.sub(r"\$\$", "", stripped)
    # Count unescaped single $
    singles = re.findall(r"(?<!\\)\$", no_dd)
    if len(singles) % 2 != 0:
        errs.append(f"{label}: unbalanced $ count={len(singles)}")
    if re.search(r"^>\s*```math", text, flags=re.M):
        errs.append(f"{label}: forbidden '> ```math' blockquote")
    return errs


def check_issue_body(issue_path, ref_tail_path=None):
    body = open(issue_path, encoding="utf-8").read()
    errs = []
    headers = re.findall(r"^### .*$", body, flags=re.M)
    if len(headers) != 18:
        errs.append(f"Expected 18 '### ' headers, got {len(headers)}: {headers}")
    if re.search(r"^#### ", body, flags=re.M):
        errs.append("Found nested '#### ' header")
    if re.search(r"^>\s*```math", body, flags=re.M):
        errs.append("Found '> ```math'")
    # Check no nested ### inside fenced code blocks
    in_fence = False
    for i, line in enumerate(body.splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        elif in_fence and re.match(r"^###+ ", line):
            errs.append(f"Nested header inside fence at line {i}: {line}")
    errs.extend(check_markdown_math(body, "issue_body"))

    # Byte-exact tail check against reference issue JSON for Contributors, Confirmation, Credit consent
    if ref_tail_path and os.path.exists(ref_tail_path):
        ref_body = json.load(open(ref_tail_path))["body"]
        for section in ("### Contributors\n", "### Confirmation\n", "### Credit consent\n"):
            if section not in ref_body or section not in body:
                errs.append(f"Missing section {section.strip()}")
                continue
            r_start = ref_body.index(section)
            b_start = body.index(section)
            if section in ("### Contributors\n", "### Confirmation\n"):
                r_end = ref_body.index("\n### ", r_start + 1)
                b_end = body.index("\n### ", b_start + 1)
                if ref_body[r_start:r_end] != body[b_start:b_end]:
                    errs.append(f"{section.strip()} is not byte-exact match to reference")
            else:
                if ref_body[r_start:].strip() != body[b_start:].strip():
                    errs.append("Credit consent tail is not byte-exact match to reference")
    print(f"ISSUE_HEADERS={len(headers)}")
    if errs:
        for e in errs:
            print("ISSUE_ERROR:", e)
        return 1
    print("ISSUE_CHECK=PASS")
    return 0


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = sys.argv[1:]
    if "--write-manifest" in args:
        sys.exit(check_repo(root, write_manifest=True))
    if "--issue" in args:
        idx = args.index("--issue")
        ref_p = args[args.index("--ref") + 1] if "--ref" in args else None
        sys.exit(check_issue_body(args[idx + 1], ref_p))
    sys.exit(check_repo(root, write_manifest=False))


if __name__ == "__main__":
    main()
