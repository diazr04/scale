"""Three use cases for adopting SCALE, and the graph's own questions, run as query plans on the methanol-synthesis graph
(graphs/methanol-synthesis-pre1966/use-cases/ and queries/): catalyst search accounting for conditions, "has this been
done?", and negative results. Their answers are pinned here so that a release that changes them says so."""

import pytest

from conftest import REPO, spec_of
from scale import graphparts as gp
from scale import pgraph_query, rights
from scale.util import load_doc, load_yaml

G = REPO / "graphs/methanol-synthesis-pre1966"
UC = G / "use-cases"
PLANS = sorted((G / "queries").glob("*.yaml"))


@pytest.fixture(scope="module")
def doc():
    return load_doc(G)


@pytest.fixture(scope="module")
def graph(doc):
    return pgraph_query.Graph(doc, spec_of(doc))


@pytest.fixture(scope="module")
def index(doc):
    from scale.passages import Index, evidence_items, graph_sha256
    return Index.build(evidence_items(doc), graph_sha256=graph_sha256(doc))


def _run(doc, graph, index, plan):
    plan = plan if isinstance(plan, dict) else load_yaml(UC / f"{plan}.yaml")
    return pgraph_query.run(doc, graph.spec, plan, index if plan.get("text") else None, graph)


def test_every_use_case_plan_is_pinned():
    assert sorted(p.stem for p in UC.glob("*.yaml")) == [
        "uc1-catalyst-search-by-conditions", "uc2-has-this-been-done", "uc2b-cu-zn-co2-undecidable",
        "uc3-negative-results", "uc3b-why-it-failed"]


@pytest.mark.parametrize("name, rows", [
    ("uc1-catalyst-search-by-conditions", 2),
    ("uc2-has-this-been-done", 104),
    ("uc3-negative-results", 7),
])
def test_structured_use_cases_keep_their_answers(doc, graph, index, name, rows):
    res = _run(doc, graph, index, name)
    assert res["status"] == "answered" and res["row_count"] == rows
    assert all(r.get("evidence") for r in res["rows"])                      # every row carries its evidence
    assert all((ev.get("source_year") or 0) < 1966 for r in res["rows"] for ev in r["evidence"])


def test_a_novelty_question_reports_the_catalysts_it_cannot_decide(doc, graph, index):
    """On the whole graph the sources in copyright report Cu–Zn with CO2, and the 17 catalysts with no curated
    components are still reported as not evaluated; on the public-domain sources alone the question cannot be
    decided, and it is never answered as never done."""
    res = _run(doc, graph, index, "uc2b-cu-zn-co2-undecidable")
    assert res["status"] == "answered" and res["row_count"] > 0
    assert res["coverage"]["not_evaluated_in_steps"]["by_reason"] == {"not_curated": 17}
    sources = rights.load_rights(G / "rights.yaml")
    parts = gp.read_parts(G)
    pd = [slug for slug, p in parts["sources"].items() if sources[p["source"]]["class"] == "public_domain"]
    assert len(pd) == 55
    part = gp.build(gp.subset(parts, pd))
    res = _run(part, pgraph_query.Graph(part, spec_of(part)), None, "uc2b-cu-zn-co2-undecidable")
    assert res["status"] == "missing_context" and res["row_count"] == 0     # never no_matching_record
    assert res["coverage"]["not_evaluated_in_steps"]["by_reason"] == {"not_curated": 17}


def test_negative_results_keep_bounds_and_zeros_distinct(doc, graph, index):
    rows = _run(doc, graph, index, "uc3-negative-results")["rows"]
    conv = [r["values"]["test.conversion"] for r in rows]
    assert any(c.get("bound") == "upper" for c in conv)                     # "less than 2 per cent" stays a bound
    assert any(c.get("value") == 0 and not c.get("bound") for c in conv)    # a measured zero stays a zero


def test_why_it_failed_is_answered_from_claims(doc, graph, index):
    res = _run(doc, graph, index, "uc3b-why-it-failed")
    assert res["status"] == "answered" and res["row_count"] >= 20


# ------------------------------------------------------------------------------------------------ the graph's questions
def test_the_questions_travel_with_the_graph():
    assert [p.stem for p in PLANS] == ["q1-copper-lower-temperature", "q2-feed-poisons", "q2b-inhibited-by",
                                       "q3-feed-purification", "q4-co2-feedstock", "q5-carbon-source",
                                       "q6-cu-zn-al-formulations"]


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.stem)
def test_the_questions_are_answered_from_evidence_before_the_cutoff(doc, graph, index, plan):
    res = _run(doc, graph, index, load_yaml(plan))
    assert res["status"] == "answered" and res["rows"]
    assert all((ev.get("source_year") or 0) < 1966 for r in res["rows"] for ev in r.get("evidence") or [])


@pytest.mark.parametrize("plan, rows", [("q1-copper-lower-temperature", 236), ("q2b-inhibited-by", 88),
                                        ("q4-co2-feedstock", 135), ("q6-cu-zn-al-formulations", 5)])
def test_the_structured_questions_keep_their_answers(doc, graph, index, plan, rows):
    assert _run(doc, graph, index, load_yaml(G / f"queries/{plan}.yaml"))["row_count"] == rows
