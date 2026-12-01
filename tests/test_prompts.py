import json

import pytest

from app.prompts import LOCK_FILE, all_prompts, available_versions, load_prompt, lock_new_versions


def test_released_prompts_match_the_lock_file():
    """Editing a released prompt in place breaks reproducibility. Add a new version instead."""
    lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    for p in all_prompts():
        key = f"{p.name}@v{p.version}"
        assert key in lock, f"{key} is not locked: run `uv run python -m app.prompts lock`"
        assert lock[key] == p.sha256, f"{key} changed after release; create v{p.version + 1}"


def test_prompt_id_has_name_version_and_hash():
    p = load_prompt("answer", 1)
    assert p.id == f"answer@v1+{p.sha256[:8]}"


def test_missing_template_variable_raises():
    p = load_prompt("answer")
    with pytest.raises(KeyError):
        p.render_user(question="q")  # context and tool_results missing


def test_rendering_does_not_touch_braces():
    p = load_prompt("classify_intent")
    assert "{x}" in p.render_user(question="literal {x} stays")


def make_prompt(folder, version, body="v"):
    (folder / f"v{version}.toml").write_text(
        f'description = "d"\nsystem = "s{body}"\nuser = "$question"\n', encoding="utf-8"
    )


def test_versions_sort_numerically_and_latest_wins(tmp_path):
    folder = tmp_path / "demo"
    folder.mkdir()
    for v in (1, 2, 10, 9):
        make_prompt(folder, v, body=str(v))
    assert available_versions("demo", tmp_path) == [1, 2, 9, 10]
    assert load_prompt("demo", prompts_dir=tmp_path).version == 10
    assert load_prompt("demo", "v2", prompts_dir=tmp_path).system == "s2"


def test_crlf_and_lf_files_get_the_same_id(tmp_path):
    for name, newline in (("lf", b"\n"), ("crlf", b"\r\n")):
        (tmp_path / name).mkdir()
        content = b'description = "d"' + newline + b'system = "s"' + newline + b'user = "u"'
        (tmp_path / name / "v1.toml").write_bytes(content + newline)
    lf, crlf = load_prompt("lf", prompts_dir=tmp_path), load_prompt("crlf", prompts_dir=tmp_path)
    assert lf.sha256 == crlf.sha256


def test_lock_never_rewrites_an_existing_entry(tmp_path):
    folder = tmp_path / "demo"
    folder.mkdir()
    make_prompt(folder, 1, body="original")
    assert lock_new_versions(tmp_path) == ["demo@v1"]
    make_prompt(folder, 1, body="edited")  # edit in place
    assert lock_new_versions(tmp_path) == []
    lock = json.loads((tmp_path / "prompts.lock.json").read_text())
    assert lock["demo@v1"] != load_prompt("demo", prompts_dir=tmp_path).sha256
