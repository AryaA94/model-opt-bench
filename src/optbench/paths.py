"""Where downloaded files and results live.

Models and datasets go in ``artifacts/`` (git-ignored). Set the environment
variable ``OPTBENCH_ARTIFACTS`` to put them somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("OPTBENCH_ARTIFACTS", REPO_ROOT / "artifacts"))
RESULTS = REPO_ROOT / "results"
