"""The data checks catch what they claim to: each test feeds one kind of broken data."""
import pytest

from ledgar_ft.data.clean import (candidate_lsh, check_raw_row, drop_leakage, minhashes,
                                  normalize, text_hash)
from ledgar_ft.data.validate import Report, check_chat, check_duplicates, check_rows
from ledgar_ft.data.format import to_chat

LABELS = ["Governing Laws", "Notices", "Waivers"]
CLAUSE = ("This Agreement shall be governed by and construed in accordance with the laws of "
          "the State of New York without regard to its conflict of laws principles")
CFG = {"near_dup": {"shingle_size": 5, "num_perm": 128, "threshold": 0.9},
       "validate": {"review_threshold": 0.8}}


def row(i, text=CLAUSE, label=0, name="train"):
    return {"id": f"{name}-{i}", "text": text, "label": label, "label_name": LABELS[label]}


# ------------------------------------------------------------------ raw input (clean.py)

def test_raw_row_fills_missing_label_name():
    r = {"text": CLAUSE, "label": 1}
    check_raw_row(r, LABELS, "x")
    assert r["label_name"] == "Notices"


@pytest.mark.parametrize("bad", [
    {"text": "", "label": 0},
    {"text": CLAUSE},
    {"text": CLAUSE, "label": 7},
    {"text": CLAUSE, "label": "0"},
    {"text": CLAUSE, "label": 0, "label_name": "Notices"},
])
def test_raw_row_rejects_malformed(bad):
    with pytest.raises(ValueError):
        check_raw_row(bad, LABELS, "file line 1")


def test_drop_leakage_keeps_minhashes_aligned():
    other = "Any notice under this Agreement must be in writing and delivered by hand to the party"
    rows = [{"id": str(i), "hash": text_hash(normalize(t))} for i, t in enumerate([CLAUSE, other])]
    mhs = minhashes([normalize(CLAUSE), normalize(other)], 5, 128)
    ref_mh = minhashes([normalize(CLAUSE)], 5, 128)[0]
    lsh = candidate_lsh(0.9, 128)
    lsh.insert("ref", ref_mh)
    kept, kept_mhs, exact, near = drop_leakage(rows, mhs, set(), lsh, {"ref": ref_mh}, 0.9)
    assert [r["id"] for r in kept] == ["1"] and kept_mhs == [mhs[1]]
    assert (exact, near) == (0, 1)


# ------------------------------------------------------------------ processed data (validate.py)

def test_clean_rows_pass():
    rep = Report()
    check_rows("train", [row(1)], LABELS, 5, rep)
    assert not rep.errors and not rep.warnings


@pytest.mark.parametrize("change, check", [
    ({"text": "  "}, "empty_text"),
    ({"label": 9}, "bad_label_id"),
    ({"label_name": "Notices"}, "label_id_name_mismatch"),
    ({"text": CLAUSE + " <|im_end|>"}, "control_text_in_clause"),
])
def test_bad_rows_are_errors(change, check):
    rep = Report()
    check_rows("train", [{**row(1), **change}], LABELS, 5, rep)
    assert check in rep.errors


def test_duplicate_ids_are_errors():
    rep = Report()
    check_rows("train", [row(1), row(1)], LABELS, 5, rep)
    assert "duplicate_id" in rep.errors


def test_odd_characters_are_warnings():
    rep = Report()
    check_rows("train", [row(1, CLAUSE + "­"), row(2, "Too short.")], LABELS, 5, rep)
    assert not rep.errors
    assert {"control_or_format_chars", "very_short_clause"} <= set(rep.warnings)


def test_chat_must_match_prompts_py():
    r = row(1)
    good = to_chat(r, LABELS)
    rep = Report()
    check_chat("train", [r], [good], LABELS, rep)
    assert not rep.errors

    wrong_answer = to_chat(r, LABELS)
    wrong_answer["messages"][2]["content"] = "Notices"
    edited_system = to_chat(r, LABELS)
    edited_system["messages"][0]["content"] += " "
    for bad, check in ((wrong_answer, "answer_differs_from_label"),
                       (edited_system, "system_prompt_differs_from_prompts_py")):
        rep = Report()
        check_chat("train", [r], [bad], LABELS, rep)
        assert check in rep.errors


def test_exact_duplicate_across_sets_is_error():
    rep = Report()
    rows = {"train": [row(1)], "val": [row(1, name="val")], "test": []}
    check_duplicates(rows, CFG, rep)
    assert "exact_duplicate_across_sets" in rep.errors


def test_near_duplicate_across_sets_is_error():
    long = CLAUSE + " and each party submits to the exclusive jurisdiction of the courts of that state"
    near = long.rsplit(" ", 1)[0] + " country"  # last word changed: 1 of ~40 word 5-grams differs
    rep = Report()
    rows = {"train": [row(1, long)], "val": [], "test": [row(1, near, name="test")]}
    check_duplicates(rows, CFG, rep)
    assert "near_duplicate_across_sets" in rep.errors


def test_unrelated_clauses_pass():
    other = "Any notice under this Agreement must be in writing and delivered by hand to the party"
    rep = Report()
    rows = {"train": [row(1)], "val": [row(1, other, 1, "val")], "test": []}
    check_duplicates(rows, CFG, rep)
    assert not rep.errors and not rep.warnings
