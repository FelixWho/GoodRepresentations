"""Check this repository's Markdown math delimiters and GitHub-blocked macros.

This is an offline regression check, not a replacement for browser rendering.
The blocked list mirrors GitHub's MathRendererElement as inspected 2026-10-29:
https://github.githubassets.com/assets/chunk-lazy-element-math-renderer-d9906def89b0b710.js
"""

import argparse
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BLOCKED_MACROS = {
    "DeclareMathOperator", "DeclarePairedDelimiters", "renewtagform",
    "newtagform", "colorbox", "fcolorbox", "hphantom", "vphantom", "phantom",
    "operatorname", "Newextarrow", "definecolor", "mathchoice", "unicode",
    "mmlToken",
}


def expressions(text):
    """Yield (source line, TeX, display) for the repo's dollar/math-fence syntax."""
    fence = None
    display = None
    body = []
    start = 0
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if fence:
            if re.fullmatch(re.escape(fence[0]) + "{" + str(len(fence)) + ",}", stripped):
                if display == "fence":
                    yield start, "\n".join(body), True
                    display = None
                fence = None
            elif display == "fence":
                body.append(line)
            continue
        if display == "dollars":
            if stripped == "$$":
                yield start, "\n".join(body), True
                display = None
            else:
                body.append(line)
            continue
        match = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)
        if match:
            fence = match[1]
            if match[2].strip() == "math":
                start, body, display = number, [], "fence"
            continue
        if stripped == "$$":
            start, body, display = number, [], "dollars"
            continue
        if stripped.startswith("$$") and stripped.endswith("$$"):
            yield number, stripped[2:-2], True
            continue
        # Normalize GitHub's optional backtick-delimited inline math first.
        line = re.sub(r"\$`([^`]+)`\$", lambda m: "$" + m[1] + "$", line)
        line = re.sub(r"`+[^`]*`+", "", line)
        if re.search(r"\\[()\[\]]", line):
            raise ValueError(f"line {number}: use dollar delimiters for GitHub Markdown math")
        parts = re.split(r"(?<!\\)\$", line)
        if len(parts) % 2 == 0:
            raise ValueError(f"line {number}: unclosed inline math; keep it on one source line")
        for tex in parts[1::2]:
            if not tex or tex != tex.strip():
                raise ValueError(f"line {number}: empty or whitespace-padded inline math")
            yield number, tex, False
    if display or fence:
        raise ValueError("unclosed math block or code fence")


def markdown_paths():
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.md"],
        cwd=ROOT,
    ).decode().split("\0")
    return sorted({ROOT / name for name in names if name and (ROOT / name).is_file()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.paths or markdown_paths()
    errors, count = [], 0
    for path in paths:
        try:
            for line, tex, _ in expressions(path.read_text()):
                count += 1
                # GitHub uses substring checks, including these two escaped forms.
                blocked = sorted(name for name in BLOCKED_MACROS if any(
                    prefix + name in tex for prefix in ("\\", "\\$", "\\${")))
                if blocked:
                    errors.append(f"{path}:{line}: GitHub blocks {', '.join(blocked)}")
        except ValueError as error:
            errors.append(f"{path}: {error}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {count} math expressions in {len(paths)} Markdown files: "
          "delimiters valid; no known GitHub-blocked macros.")


if __name__ == "__main__":
    main()
