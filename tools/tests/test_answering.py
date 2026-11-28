"""Intent-guided retrieval (docs/answering.md, "Retrieval and reconciliation"): routes reconciled by code, what only
one route found, whether an answer may be read as complete; and the pattern library."""

import pytest
from test_query_reasoning import doc, spec  # noqa: F401  (fixtures)

from scale import answering, pgraph_query
from scale.util import ScaleError

HAS_CU = {"name": "cu", "key": "c", "plan": {"match": {"label": "Catalyst", "as": "c"}, "steps": [
    {"from": "c", "edge": "HAS_COMPONENT", "as": "x", "where": [{"prop": "id", "op": "eq", "value": "ex:r/species/cu"}]}]}}
HAS_ZNO = {"name": "zno", "key": "c", "plan": {"match": {"label": "Catalyst", "as": "c"}, "steps": [
    {"from": "c", "edge": "HAS_COMPONENT", "as": "x", "where": [{"prop": "id", "op": "eq", "value": "ex:r/species/zno"}]}]}}


def ids(res):
    return [r["id"] for r in res["records"]]


def test_routes_are_combined_by_code_with_provenance(doc, spec):  # noqa: F811
    res = answering.retrieve(doc, spec, [HAS_CU, HAS_ZNO])
    assert ids(res) == ["ex:r/catalyst/cu", "ex:r/catalyst/cu-zno", "ex:r/catalyst/zno"]
    assert {r["id"]: r["found_by"] for r in res["records"]}["ex:r/catalyst/cu-zno"] == ["cu", "zno"]
    assert res["only_found_by"] == {"cu": ["ex:r/catalyst/cu"], "zno": ["ex:r/catalyst/zno"]}
    both = answering.retrieve(doc, spec, [HAS_CU, HAS_ZNO], {"intersection": ["cu", "zno"]})
    assert ids(both) == ["ex:r/catalyst/cu-zno"]
    only_cu = answering.retrieve(doc, spec, [HAS_CU, HAS_ZNO], {"difference": ["cu", "zno"]})
    assert ids(only_cu) == ["ex:r/catalyst/cu"]
    with pytest.raises(ScaleError, match="not a route"):
        answering.retrieve(doc, spec, [HAS_CU], "nope")


def test_completeness_says_why_an_answer_is_not_exhaustive(doc, spec):  # noqa: F811
    one = answering.retrieve(doc, spec, [HAS_CU])
    assert not one["completeness"]["exhaustive_for_these_routes"]
    assert one["completeness"]["absence_wording"] == "not found by these routes (not shown absent)"
    same = {**HAS_CU, "name": "cu2", "plan": {**HAS_CU["plan"], "steps": [{**HAS_CU["plan"]["steps"][0], "to": "ChemicalSpecies"}]}}
    agree = answering.retrieve(doc, spec, [HAS_CU, same])
    assert agree["completeness"] == {"exhaustive_for_these_routes": True, "why_not": [],
                                     "absence_wording": "none recorded in this graph"}
    cut = {**same, "plan": {**same["plan"], "limit": 1}}
    res = answering.retrieve(doc, spec, [HAS_CU, cut])
    assert any("limit kept 1 of 2" in w for w in res["completeness"]["why_not"])


def test_a_search_route_finds_records_through_their_quotes(doc, spec):  # noqa: F811
    def search(q, k, mode, before):
        return {"hits": [{"record": "ex:r/sample/s3/has_formulation/ex:r/catalyst/cu", "source": "S", "locator": "p. 2",
                          "also": [{"record": "ex:r/catalyst/zno"}]}], "access": {"level": "public"}}
    res = answering.retrieve(doc, spec, [HAS_CU, {"name": "s", "label": "Catalyst", "search": {"query": "copper", "k": 1}}],
                             search=search)
    s_found = [r["id"] for r in res["records"] if "s" in r["found_by"]]
    assert s_found == ["ex:r/catalyst/cu", "ex:r/catalyst/zno"]           # a link's ends of the label, and also
    assert any("k=1" in w for w in res["completeness"]["why_not"])
    no_plan = answering.retrieve(doc, spec, [{"name": "s", "label": "Catalyst", "search": {"query": "x", "k": 5}}], search=search)
    assert any("no structured plan" in w for w in no_plan["completeness"]["why_not"])


def test_the_intent_is_checked_against_the_routes(doc, spec):  # noqa: F811
    res = answering.retrieve(doc, spec, [HAS_CU], intent={"answer_kind": "absence", "grain": "source"})
    assert any("at least two routes" in c for c in res["intent_checks"])
    assert any("grain is source" in c for c in res["intent_checks"])
    with pytest.raises(ScaleError, match="answer_kind is one of"):
        answering.retrieve(doc, spec, [HAS_CU], intent={"answer_kind": "guess"})


def test_a_route_states_a_key_its_plan_binds(doc, spec):  # noqa: F811
    with pytest.raises(ScaleError, match="key 'y' is not a variable"):
        answering.retrieve(doc, spec, [{**HAS_CU, "key": "y"}])
    grouped = {"name": "g", "key": "x", "plan": {**HAS_CU["plan"], "group_by": ["x"]}}
    assert ids(answering.retrieve(doc, spec, [grouped])) == ["ex:r/species/cu"]


def test_patterns_compile_to_plans_that_run(doc, spec):  # noqa: F811
    assert {p["name"] for p in answering.pattern()["patterns"]} >= {"tests_with_components", "reachable", "without"}
    plan = answering.pattern("tests_with_components", {"all_of": ["ex:r/species/cu"], "none_of": ["ex:r/species/zno"]})["plan"]
    res = pgraph_query.run(doc, spec, plan)
    assert sorted(r["bound"]["test"] for r in res["rows"]) == ["ex:r/test/t3"]
    reach = answering.pattern("reachable", {"start": "ex:r/unit/feed", "edge": "FEEDS_INTO"})["plan"]
    assert len(pgraph_query.run(doc, spec, reach)["rows"]) == 4
    with pytest.raises(ScaleError, match="needs start"):
        answering.pattern("reachable", {"edge": "FEEDS_INTO"})
    with pytest.raises(ScaleError, match="no pattern"):
        answering.pattern("nope")
