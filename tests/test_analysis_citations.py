from backend.graphs.analysis.citations import validate_citations
from backend.graphs.analysis.models import Evidence


def evidence(path="main.py", commit="a" * 40, start=1, end=2):
    return Evidence(
        "S1",
        "chunk",
        1,
        commit,
        path,
        "python",
        start,
        end,
        "run",
        "function",
        "def run():\n    pass",
        0.1,
    )


def test_valid_citation_maps_to_relative_source(tmp_path):
    (tmp_path / "main.py").write_text("def run():\n    pass\n", encoding="utf-8")
    answer, citations, notices = validate_citations(
        "Implemented in [S1].",
        ["S1"],
        {"S1"},
        {"S1": evidence()},
        1,
        "a" * 40,
        tmp_path,
    )
    assert answer == "Implemented in [S1]."
    assert citations[0].relative_path == "main.py"
    assert notices == []


def test_unknown_traversal_range_cross_commit_and_missing_sources_are_rejected(tmp_path):
    (tmp_path / "main.py").write_text("one\ntwo\n", encoding="utf-8")
    cases = [
        ({}, "S1"),
        ({"S1": evidence("../secret.py")}, "S1"),
        ({"S1": evidence(end=9)}, "S1"),
        ({"S1": evidence(commit="b" * 40)}, "S1"),
        ({"S1": evidence("missing.py")}, "S1"),
    ]
    for catalog, source_id in cases:
        answer, citations, notices = validate_citations(
            f"Claim [{source_id}]",
            [source_id],
            {source_id},
            catalog,
            1,
            "a" * 40,
            tmp_path,
        )
        assert citations == []
        assert "[S1]" not in answer
        assert notices


def test_modified_content_is_rejected_but_normalized_newlines_pass(tmp_path):
    path = tmp_path / "main.py"
    path.write_bytes(b"def run():\r\n    pass\r\n")
    item = evidence()
    _, citations, _ = validate_citations(
        "Code [S1]", ["S1"], {"S1"}, {"S1": item}, 1, "a" * 40, tmp_path
    )
    assert len(citations) == 1

    path.write_text("def run():\n    return 2\n", encoding="utf-8")
    answer, citations, notices = validate_citations(
        "Code [S1]", ["S1"], {"S1"}, {"S1": item}, 1, "a" * 40, tmp_path
    )
    assert citations == []
    assert "[S1]" not in answer
    assert notices


def test_marker_policy_is_intersection_deduplicated_and_answer_ordered(tmp_path):
    (tmp_path / "main.py").write_text("def run():\n    pass\n", encoding="utf-8")
    second = Evidence(
        "S2",
        "chunk-2",
        1,
        "a" * 40,
        "main.py",
        "python",
        1,
        2,
        "run",
        "function",
        "def run():\n    pass",
        0.2,
    )
    catalog = {"S1": evidence(), "S2": second}
    answer, citations, notices = validate_citations(
        "Second [S2], first [S1], duplicate [S2], unsupported [S3].",
        ["S1", "S2", "S4"],
        {"S1", "S2"},
        catalog,
        1,
        "a" * 40,
        tmp_path,
    )
    assert [item.source_id for item in citations] == ["S2", "S1"]
    assert answer.count("[S2]") == 2
    assert "[S3]" not in answer
    assert "  " not in answer
    assert notices


def test_structured_source_absent_inline_is_appended_and_inline_absent_structured_removed(tmp_path):
    (tmp_path / "main.py").write_text("def run():\n    pass\n", encoding="utf-8")
    item = evidence()
    answer, citations, _ = validate_citations(
        "No marker here.", ["S1"], {"S1"}, {"S1": item}, 1, "a" * 40, tmp_path
    )
    assert answer == "No marker here. Sources: [S1]"
    assert [citation.source_id for citation in citations] == ["S1"]
    answer, citations, _ = validate_citations(
        "Unsupported inline [S1].", [], {"S1"}, {"S1": item}, 1, "a" * 40, tmp_path
    )
    assert citations == []
    assert answer == "Unsupported inline."
