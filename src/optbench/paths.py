"""Where downloaded files and results live.

Models and datasets go in ``artifacts/`` (git-ignored). Set the environment
variable ``OPTBENCH_ARTIFACTS`` to put them somewhere else, and
``OPTBENCH_RESULTS`` to write result tables somewhere other than ``results/``
(used to check that a fresh run reproduces the committed tables).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("OPTBENCH_ARTIFACTS", REPO_ROOT / "artifacts"))
RESULTS = Path(os.environ.get("OPTBENCH_RESULTS", REPO_ROOT / "results"))
