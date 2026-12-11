import json
from pathlib import Path

import pytest

from trawl.settings import Settings, load_settings, write_example


def _project(tmp_path: Path, toml: str) -> Path:
    (tmp_path / ".git").mkdir()
    (tmp_path / "trawl.toml").write_text(toml, encoding="utf-8")
    return tmp_path


def test_project_config_is_found_by_walking_up(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    root = _project(tmp_path, "[research]\ndepth = 3\nmax_per_source = 5\n")
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    settings = load_settings(cwd=nested)
    assert settings.depth == 3
    assert settings.max_per_source == 5


def test_layering_cli_beats_env_beats_config(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    root = _project(tmp_path, "[research]\ndepth = 2\n")
    explicit = root / "override.toml"
    explicit.write_text("[research]\ndepth = 3\n", encoding="utf-8")
    assert load_settings(cwd=root).depth == 2
    assert load_settings(cwd=root, config_path=explicit).depth == 3

    monkeypatch.setenv("TRAWL_DEPTH", "4")  # env beats every config file
    assert load_settings(cwd=root, config_path=explicit).depth == 4
    assert load_settings(cwd=root, config_path=explicit, cli={"depth": 5}).depth == 5


def test_preset_then_config_override(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("TRAWL_DEPTH", raising=False)
    root = _project(tmp_path, "")
    assert load_settings(cwd=root, preset="deep").depth == 4
    root.joinpath("trawl.toml").write_text("[research]\ndepth = 1\n", encoding="utf-8")
    assert load_settings(cwd=root, preset="deep").depth == 1


def test_task_file_supplies_config_and_instruction(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("TRAWL_AUDIENCE", raising=False)
    task = tmp_path / "task.json"
    task.write_text(
        json.dumps(
            {
                "instruction": "research rope",
                "config": {"audience": "executive", "max_pages": 2},
                "plan": [{"question": "what is rope"}],
            }
        ),
        encoding="utf-8",
    )
    settings = load_settings(task_file=task, cwd=tmp_path)
    assert settings.audience == "executive"
    assert settings.max_pages == 2


def test_task_file_beats_config_files_but_not_cli(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("TRAWL_HANDOFF", raising=False)
    root = _project(tmp_path, "[output]\nhandoff = true\n")
    task = tmp_path / "task.json"
    task.write_text(json.dumps({"config": {"handoff": False}}), encoding="utf-8")
    assert load_settings(cwd=root, task_file=task).handoff is False
    assert load_settings(cwd=root, task_file=task, cli={"handoff": True}).handoff is True


def test_env_list_and_bool_coercion(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setenv("TRAWL_SOURCES", "arxiv, wikipedia")
    monkeypatch.setenv("TRAWL_HANDOFF", "false")
    settings = load_settings(cwd=tmp_path)
    assert settings.sources == ["arxiv", "wikipedia"]
    assert settings.handoff is False


def test_secrets_are_not_settings_fields():
    from dataclasses import fields

    names = {f.name for f in fields(Settings)}
    assert not names & {"api_key", "llm_api_key", "base_url", "llm_base_url"}


def test_invalid_values_are_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("APPDATA", raising=False)
    with pytest.raises(ValueError):
        load_settings(cli={"sources": ["myspace"]}, cwd=tmp_path)
    with pytest.raises(ValueError):
        load_settings(cli={"depth": 9}, cwd=tmp_path)
    with pytest.raises(ValueError):
        load_settings(preset="nonexistent", cwd=tmp_path)
    with pytest.raises(ValueError, match="backend"):
        load_settings(cli={"backend": "offline"}, cwd=tmp_path)


def test_init_writes_example_and_refuses_overwrite(tmp_path):
    file = write_example(tmp_path)
    assert file == tmp_path / "trawl.toml"
    assert "[research]" in file.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_example(tmp_path)
    write_example(tmp_path, force=True)
