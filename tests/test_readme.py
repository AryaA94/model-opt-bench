from optbench import readme
from optbench.paths import REPO_ROOT


def test_render_replaces_only_marked_blocks(tmp_path):
    (tmp_path / "t1.md").write_text("| a |\n|---|\n| 1 |\n")
    text = "intro\n<!-- table: t1 -->\nstale\n<!-- /table -->\noutro\n"
    assert readme.render(text, tmp_path) == "intro\n<!-- table: t1 -->\n| a |\n|---|\n| 1 |\n<!-- /table -->\noutro\n"


def test_readme_tables_match_result_files():
    text = (REPO_ROOT / "README.md").read_text()
    assert readme.MARKER.search(text), "README has no generated tables"
    assert readme.render(text) == text, "README is out of date: run `make readme`"
