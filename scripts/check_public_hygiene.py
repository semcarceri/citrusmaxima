#!/usr/bin/env python3
"""Zero-GPU repository hygiene checks for CitrusMaxima.

Pure Python 3 stdlib; safe to run on a fresh clone and in GitHub Actions.

Subcommands (default: all):
  markers  Private-marker leak guard over public candidate files.
  cmake    CMake source-list existence + recursive quoted-#include closure.
  links    Markdown relative-path and heading-anchor checker.

Exit status is 0 only when every requested check reports 0 violations.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Forbidden internal markers. They are assembled from fragments at runtime so
# that this public guard file itself contains zero literal marker strings.
MARKERS = [
    "/home/" + "fw",
    "192.168." + "1.142",
    "Ice" + "bound",
    "seppia-" + "240",
    "seppia-" + "test",
    "strata-" + "qwen4",
    "maya/" + "cuda-env",
    "/tmp/" + "opencode",
    "/tmp/" + "dell_gpu",
]
MARKER_RE = re.compile(b"|".join(re.escape(m.encode("utf-8")) for m in MARKERS))


def public_files() -> list[str]:
    """Tracked + untracked non-ignored files relative to the repo root."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"error: git ls-files failed in {ROOT}: {exc}") from exc
    return sorted(p for p in out.decode("utf-8", "surrogateescape").split("\0") if p)


def check_markers() -> bool:
    files = public_files()
    hits = []
    scanned = 0
    for rel in files:
        path = ROOT / rel
        if not path.is_file():
            continue
        scanned += 1
        data = path.read_bytes()
        matches = list(MARKER_RE.finditer(data))
        if matches:
            hits.append((rel, len(matches)))
    if hits:
        print(f"markers: FAIL ({len(hits)} files with private markers)")
        for rel, count in hits:
            print(f"  {rel}: {count} hit(s)")
        return False
    print(f"markers: PASS (0 hits across {scanned} public candidate files)")
    return True


CMAKE_SOURCE_RE = re.compile(
    r"(?<![\w./-])((?:src|bench)/[A-Za-z0-9_./+-]+\.(?:cpp|cu|c|cc|h|hpp|cuh))(?![A-Za-z0-9_./-])"
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
SOURCE_SUFFIXES = {".cpp", ".cu", ".c", ".cc", ".h", ".hpp", ".cuh"}


def check_cmake() -> bool:
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    uncommented = "\n".join(line.split("#", 1)[0] for line in cmake_text.splitlines())
    sources = sorted(set(CMAKE_SOURCE_RE.findall(uncommented)))
    missing_sources = [rel for rel in sources if not (ROOT / rel).is_file()]

    root_resolved = ROOT.resolve()
    seen: set[str] = set()
    queue = list(sources)
    include_edges = 0
    missing_includes: list[tuple[str, str]] = []

    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        path = ROOT / rel
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for inc in INCLUDE_RE.findall(text):
            include_edges += 1
            candidates = [
                path.parent / inc,
                ROOT / "src" / inc,
                ROOT / inc,
                ROOT / "bench" / inc,
            ]
            found = None
            for cand in candidates:
                try:
                    resolved = cand.resolve()
                except OSError:
                    continue
                if resolved.is_file() and resolved.is_relative_to(root_resolved):
                    found = resolved.relative_to(root_resolved).as_posix()
                    break
            if found is None:
                missing_includes.append((rel, inc))
            elif found not in seen:
                queue.append(found)

    if missing_sources or missing_includes:
        print(
            f"cmake-closure: FAIL ({len(missing_sources)} missing CMake source(s), "
            f"{len(missing_includes)} missing include(s))"
        )
        for rel in missing_sources:
            print(f"  missing CMake source: {rel}")
        for rel, inc in missing_includes:
            print(f"  missing include: {rel} -> {inc}")
        return False
    print(
        f"cmake-closure: PASS ({len(sources)} CMake sources, "
        f"{len(seen)} files, {include_edges} quoted includes, 0 missing)"
    )
    return True


def strip_code(text: str) -> str:
    """Remove fenced code blocks, HTML comments and inline code spans."""
    lines = text.splitlines()
    kept = []
    fence: str | None = None
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            kept.append("")
            continue
        if fence is None:
            kept.append(line)
        else:
            kept.append("")
    out = "\n".join(kept)
    out = re.sub(r"<!--.*?-->", "", out, flags=re.DOTALL)
    out = re.sub(r"`[^`\n]*`", "", out)
    return out


def github_slug(heading: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", heading)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_~]", "", text)
    text = html.unescape(text).strip().lower()
    chars = [ch for ch in text if ch.isalnum() or ch in (" ", "-", "_")]
    return "".join(chars).replace(" ", "-")


def markdown_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    lines = text.splitlines()
    fence: str | None = None
    for i, raw in enumerate(lines):
        stripped = raw.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if fence is None:
                fence = marker
            else:
                if fence == marker:
                    fence = None
            continue
        if fence is not None:
            continue
        if not stripped.startswith("#"):
            continue
        level = len(stripped) - len(stripped.lstrip("#"))
        if level < 1 or level > 6:
            continue
        rest = stripped[level:]
        if not rest.startswith((" ", "\t")):
            continue
        heading = rest.strip()
        # Strip optional closing hashes (ATX headings).
        heading = re.sub(r"\s+#+\s*$", "", heading).strip()
        slug = github_slug(heading)
        if not slug:
            continue
        n = counts.get(slug, 0)
        counts[slug] = n + 1
        anchors.add(slug if n == 0 else f"{slug}-{n}")
    return anchors


def check_links() -> bool:
    files = public_files()
    md_files = [rel for rel in files if rel.lower().endswith(".md") and (ROOT / rel).is_file()]
    anchors_cache: dict[Path, set[str]] = {}
    broken: list[tuple[str, str, str]] = []
    checked = 0

    link_re = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)")
    ref_def_re = re.compile(r"^\s*\[[^\]]+\]:\s*(<[^>]*>|\S+)", re.MULTILINE)
    html_re = re.compile(r"(?:href|src)\s*=\s*[\"']([^\"']+)[\"']")

    def skip_target(target: str) -> bool:
        t = target.strip().lower()
        return (
            not t
            or t.startswith(("http://", "https://", "mailto:", "data:", "tel:", "javascript:", "//"))
        )

    for rel in md_files:
        path = ROOT / rel
        raw = path.read_text(encoding="utf-8", errors="replace")
        text = strip_code(raw)
        targets: list[str] = []
        for match in link_re.finditer(text):
            targets.append(match.group(1))
        for match in ref_def_re.finditer(text):
            targets.append(match.group(1))
        for match in html_re.finditer(text):
            targets.append(match.group(1))
        for target in targets:
            target = target.strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1].strip()
            if skip_target(target):
                continue
            checked += 1
            path_part, _, fragment = target.partition("#")
            path_part = path_part.split("?", 1)[0]
            if path_part:
                candidate = (path.parent / path_part).resolve()
                if not candidate.exists():
                    broken.append((rel, target, "missing path"))
                    continue
                target_path = candidate
            else:
                target_path = path.resolve()
            if fragment and target_path.suffix.lower() == ".md" and target_path.is_file():
                anchors = anchors_cache.get(target_path)
                if anchors is None:
                    anchors = markdown_anchors(target_path.read_text(encoding="utf-8", errors="replace"))
                    anchors_cache[target_path] = anchors
                frag = fragment.lower()
                if frag not in anchors:
                    broken.append((rel, target, f"missing anchor #{fragment}"))

    if broken:
        print(f"markdown-links: FAIL ({len(broken)} broken of {checked} relative links in {len(md_files)} files)")
        for rel, target, reason in broken:
            print(f"  {rel}: {target} ({reason})")
        return False
    print(f"markdown-links: PASS ({checked} relative links/anchors checked in {len(md_files)} files, 0 broken)")
    return True


def main(argv: list[str]) -> int:
    modes = argv[1:] or ["markers", "cmake", "links"]
    results = []
    for mode in modes:
        if mode == "markers":
            results.append(check_markers())
        elif mode == "cmake":
            results.append(check_cmake())
        elif mode == "links":
            results.append(check_links())
        else:
            print(f"usage: {argv[0]} [markers|cmake|links ...]", file=sys.stderr)
            return 2
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
