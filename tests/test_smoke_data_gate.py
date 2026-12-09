"""The smoke test (and later training) refuses data that did not pass validation."""
import json
import os

from ledgar_ft.data.validate import REPORT_NAME, report_problem


def make(tmp_path, status="ok", errors=None):
    chat = tmp_path / "train_chat.jsonl"
    chat.write_text("{}\n")
    report = tmp_path / REPORT_NAME
    report.write_text(json.dumps({"status": status, "errors": errors or {}, "warnings": {}}))
    os.utime(chat, (1_000, 1_000))      # chat written before the report
    os.utime(report, (2_000, 2_000))
    return chat, report


def test_passing_report_is_accepted(tmp_path):
    chat, _ = make(tmp_path)
    assert report_problem(tmp_path, [chat]) is None


def test_missing_report_is_refused(tmp_path):
    chat, report = make(tmp_path)
    report.unlink()
    assert "not found" in report_problem(tmp_path, [chat])


def test_failed_report_is_refused_with_its_errors(tmp_path):
    chat, _ = make(tmp_path, status="failed", errors={"near_duplicate_across_sets": {}})
    assert "near_duplicate_across_sets" in report_problem(tmp_path, [chat])


def test_data_changed_after_validation_is_refused(tmp_path):
    chat, _ = make(tmp_path)
    os.utime(chat, (3_000, 3_000))
    assert "changed after" in report_problem(tmp_path, [chat])
