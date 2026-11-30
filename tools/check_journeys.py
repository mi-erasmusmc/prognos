"""Type-check the Python code blocks in the documentation Markdown files against the API.

Usage: python tools/check_journeys.py [FILE.md ...]

Each ```python block becomes one module in a temporary directory and ``ty check`` is run
on all of them. Blocks are independent unless preceded by ``<!-- continues -->`` (or
starting with ``# continues``), in which case they are appended to the previous block of
the same file.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ["docs/quickstart.md", "docs/tutorials", "docs/guides"]
BLOCK = re.compile(
    r"(^[ \t]*<!--\s*continues\s*-->[ \t]*\n(?:[ \t]*\n)?)?^[ \t]*```python\n(.*?)^[ \t]*```",
    re.DOTALL | re.MULTILINE,
)


def blocks(path: Path) -> list[str]:
    """Return the Python code blocks of a Markdown file, joining continuation blocks."""
    out: list[str] = []
    for marker, raw in BLOCK.findall(path.read_text()):
        code = textwrap.dedent(raw)
        if (marker or code.lstrip().startswith("# continues")) and out:
            out[-1] += "\n" + code
        else:
            out.append(code)
    return out


def _ty_executable() -> str:
    candidate = Path(sys.executable).with_name("ty")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("ty")
    if found is not None:
        return found
    raise FileNotFoundError("Could not locate 'ty' next to Python or on PATH.")


def main(argv: list[str]) -> int:
    """Write each block to a temporary module and run ty on all of them."""
    targets: list[Path] = []
    for name in argv or DEFAULT:
        path = ROOT / name
        if path.is_dir():
            targets.extend(sorted(path.glob("*.md")))
        elif path.exists():
            targets.append(path)
    with tempfile.TemporaryDirectory() as tmp:
        count = 0
        for path in targets:
            stem = path.stem.replace("-", "_")
            for i, code in enumerate(blocks(path)):
                (Path(tmp) / f"{stem}_{i:02d}.py").write_text(code)
                count += 1
        if count == 0:
            print("no python blocks found")
            return 1
        (Path(tmp) / "ty.toml").write_text('[environment]\npython-version = "3.11"\n')
        result = subprocess.run(
            [
                _ty_executable(),
                "check",
                "--config-file",
                str(Path(tmp) / "ty.toml"),
                "--python",
                sys.executable,
                "--extra-search-path",
                str(ROOT / "src"),
                "--error-on-warning",
                tmp,
            ],
            capture_output=True,
            text=True,
        )
        print(result.stdout.replace(tmp + "/", ""), end="")
        print(result.stderr, end="")
        print(f"checked {count} code blocks from {len(targets)} files")
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
