"""command-line errors, file handling and json output."""

import json
from pathlib import Path

import pytest

from signfold.cli import main


def test_missing_manifest(tmp_path: Path, capsys):
    assert main(["info", "--artifact-dir", str(tmp_path)]) == 1
    assert "manifest not found" in capsys.readouterr().err


def test_predict_requires_an_identifier(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["predict", "--variant", "R201H"])
    assert exc.value.code == 2
    assert "provide --gene or --uniprot" in capsys.readouterr().err


def test_verification_failure_is_reported(tmp_path: Path, capsys, monkeypatch):
    def verify(strict):
        assert strict
        return {"all_passed": False}

    monkeypatch.setattr("signfold.verify.run_automated_verification", verify)
    path = tmp_path / "report.json"
    assert main(["verify", "--strict", "--json-out", str(path)]) == 1
    assert path.read_text() == capsys.readouterr().out.strip()
    assert not json.loads(path.read_text())["all_passed"]


def test_study_reads_files_and_directories_in_order(tmp_path: Path, capsys, monkeypatch):
    folder = tmp_path / "submissions"
    folder.mkdir()
    for number in [2, 1]:
        (folder / f"{number}.json").write_text(json.dumps({"id": number}))
    single = tmp_path / "single.json"
    single.write_text('{"id": 3}')

    def evaluate(submissions, key):
        assert key == Path("key.json")
        return [item["id"] for item in submissions]

    monkeypatch.setattr("signfold.blinded_study.evaluate_blinded_submissions", evaluate)
    args = ["study", "evaluate", "--submissions", str(folder), str(single), "--answer-key", "key.json"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == [1, 2, 3]
