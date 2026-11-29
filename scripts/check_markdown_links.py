"""Check tracked/new Markdown destinations and local heading anchors; no network or fitting."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit


def prose(text):
    """Ignore fenced examples, where link-shaped text is not rendered as a link."""
    return re.sub(r"(?ms)^\s*(`{3,}|~{3,})[^\n]*\n.*?^\s*\1\s*$", "", text)


def anchors(text):
    """GitHub-style heading slugs, including duplicate headings and explicit IDs."""
    found = set(re.findall(r'(?:id|name)=[\"\']([^\"\']+)', text))
    counts = {}
    for title in re.findall(r"(?m)^#{1,6}\s+(.+?)\s*#*\s*$", prose(text)):
        title = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        found.add(slug + (f"-{count}" if count else ""))
    return found


def destinations(text):
    text = prose(text)
    # Inline links/images, reference definitions and embedded HTML paths.
    for target in re.findall(r"!?\[[^\]\n]*\]\(([^)\n]+)\)", text):
        yield target.strip().split(' "')[0].split(" '")[0].strip("<>")
    yield from re.findall(r"(?m)^\s*\[[^\]]+\]:\s*<?([^\s>]+)", text)
    yield from re.findall(r'(?:src|href)=[\"\']([^\"\']+)', text)


def main():
    root = Path(__file__).resolve().parents[1]
    git = ["git", "-c", f"safe.directory={root.as_posix()}"]
    names = subprocess.check_output(
        git + ["ls-files", "--cached", "--others", "--exclude-standard", "--", "*.md"],
        cwd=root, text=True, encoding="utf-8",
    ).splitlines()
    errors = []
    count = 0
    for name in sorted(set(names)):
        source = root / name
        for target in destinations(source.read_text(encoding="utf-8")):
            parts = urlsplit(target)
            if parts.scheme or parts.netloc:
                continue
            count += 1
            path = (source.parent / unquote(parts.path)).resolve() if parts.path else source
            if not path.exists():
                errors.append(f"{name}: missing {target}")
            elif parts.fragment and path.suffix.lower() == ".md":
                if unquote(parts.fragment) not in anchors(path.read_text(encoding="utf-8")):
                    errors.append(f"{name}: missing anchor {target}")
    for error in errors:
        print(error)
    print(f"{len(set(names))} Markdown files; {count} local links/images; {len(errors)} errors")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
