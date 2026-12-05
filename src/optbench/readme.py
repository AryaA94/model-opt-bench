"""Keep the README's result tables identical to the files in results/.

Usage: ``python -m optbench.readme`` (``make readme``).

Each table in README.md sits between two markers:

    <!-- table: m3_quantization -->
    ...generated, do not edit...
    <!-- /table -->

and this script replaces the text between them with ``results/<name>.md``.
``tests/test_readme.py`` fails if the README is out of date, so the README
cannot quietly show numbers that the result files do not contain.
"""

from __future__ import annotations

import re
import sys

from optbench.paths import REPO_ROOT

MARKER = re.compile(r"(<!-- table: (?P<name>[\w.-]+) -->\n)(?P<body>.*?)(<!-- /table -->)", re.S)


def render(readme: str, results_dir=REPO_ROOT / "results") -> str:
    def fill(m: re.Match) -> str:
        table = (results_dir / f"{m['name']}.md").read_text().strip("\n")
        return f"{m.group(1)}{table}\n{m.group(4)}"
    return MARKER.sub(fill, readme)


def main() -> int:
    path = REPO_ROOT / "README.md"
    old = path.read_text()
    new = render(old)
    path.write_text(new)
    n = len(MARKER.findall(new))
    print(f"README.md: {n} tables {'updated' if new != old else 'already up to date'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
