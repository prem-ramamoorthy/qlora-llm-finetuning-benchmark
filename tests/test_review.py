"""Label-review decisions are checked strictly and applied exactly."""
import pytest

from ledgar_ft.data.review import apply_decisions, check_decisions, select

LABELS = ["Governing Laws", "Notices", "Waivers"]


def sheet_row(n, id_, label="Notices", decision="", new_label="", note=""):
    return {"n": str(n), "id": id_, "label": label, "decision": decision,
            "new_label": new_label, "note": note}


def test_valid_sheet_has_no_problems():
    sheet = [sheet_row(1, "a", decision="keep"), sheet_row(2, "b"),
             sheet_row(3, "c", decision="fix", new_label="Waivers", note="waiver language"),
             sheet_row(4, "d", decision="drop", note="two clauses merged")]
    assert check_decisions(sheet, LABELS) == []


@pytest.mark.parametrize("row, problem", [
    (sheet_row(1, "a", decision="maybe"), "not keep, fix or drop"),
    (sheet_row(1, "a", decision="fix", new_label="Nope", note="x"), "not in labels.json"),
    (sheet_row(1, "a", decision="fix", new_label="Notices", note="x"), "same label"),
    (sheet_row(1, "a", decision="fix", new_label="Waivers"), "needs a note"),
    (sheet_row(1, "a", decision="drop"), "needs a note"),
    (sheet_row(1, "a", decision="keep", new_label="Waivers"), "new_label given"),
])
def test_bad_rows_are_reported(row, problem):
    problems = check_decisions([row], LABELS)
    assert problems and problem in problems[0]


def test_duplicate_ids_are_reported():
    assert "twice" in check_decisions([sheet_row(1, "a"), sheet_row(2, "a")], LABELS)[0]


def test_apply_fixes_drops_and_logs():
    rows = [{"id": "a", "text": "t", "label": 1, "label_name": "Notices"},
            {"id": "b", "text": "t", "label": 1, "label_name": "Notices"},
            {"id": "c", "text": "t", "label": 0, "label_name": "Governing Laws"}]
    changes = {"a": {"decision": "fix", "new_label": "Waivers", "note": "n", "label": "Notices"},
               "b": {"decision": "drop", "new_label": None, "note": "n", "label": "Notices"}}
    log = []
    out = apply_decisions(rows, "test", changes, LABELS, log)
    assert [r["id"] for r in out] == ["a", "c"]
    assert out[0]["label_name"] == "Waivers" and out[0]["label"] == 2
    assert [(c["id"], c["decision"]) for c in log] == [("a", "fix"), ("b", "drop")]


def test_apply_refuses_a_sheet_made_from_other_data():
    rows = [{"id": "a", "text": "t", "label": 0, "label_name": "Governing Laws"}]
    changes = {"a": {"decision": "drop", "new_label": None, "note": "n", "label": "Notices"}}
    with pytest.raises(ValueError, match="other data"):
        apply_decisions(rows, "val", changes, LABELS, [])


def test_select_takes_rare_types_and_confused_pairs():
    def r(i, label):
        return {"id": f"x{i}", "text": f"clause {i}", "label_name": label}
    rows = {"test": [r(1, "Waivers")], "val": [r(2, "Notices")],
            "train": [r(3, "Notices"), r(4, "Governing Laws"), r(5, "Governing Laws")]}
    pool = {"Waivers": 5, "Notices": 50, "Governing Laws": 500}
    pred = {"x1": "Waivers", "x2": "Governing Laws", "x3": "Notices", "x4": "Notices",
            "x5": "Governing Laws"}
    sheet = select(rows, pool, pred, {"rare_labels": 1, "per_rare_label": 5,
                                      "confused_pairs": 1, "per_pair": 5})
    by_id = {s["id"]: s for s in sheet}
    assert set(by_id) == {"x1", "x2", "x4"}
    assert by_id["x1"]["why"].startswith("rare")
    assert by_id["x2"]["suggestion"] == "Governing Laws" and "confused" in by_id["x2"]["why"]
    assert [s["set"] for s in sheet] == ["test", "val", "train"]   # test first
