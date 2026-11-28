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
    assert res["disagreements"] == []                       # two requirements, not one route checking another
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
    same = {**HAS_CU, "name": "cu2", "checks": "cu",
            "plan": {**HAS_CU["plan"], "steps": [{**HAS_CU["plan"]["steps"][0], "to": "ChemicalSpecies"}]}}
    agree = answering.retrieve(doc, spec, [HAS_CU, same])
    assert agree["completeness"] == {"routes_complete": True, "exhaustive_for_these_routes": True, "why_not": [],
                                     "absence_wording": "none recorded in this graph"}
    lookup = answering.retrieve(doc, spec, [HAS_CU], intent={"completeness": "exact_lookup"})
    assert lookup["completeness"]["exhaustive_for_these_routes"]          # one complete plan suffices for a lookup
    cut = {**same, "plan": {**same["plan"], "limit": 1}}
    res = answering.retrieve(doc, spec, [HAS_CU, cut])
    assert any("limit kept 1 of 2" in w for w in res["completeness"]["why_not"])


def test_a_search_route_finds_records_through_their_quotes(doc, spec):  # noqa: F811
    def search(q, k, mode, before):
        return {"hits": [{"record": "ex:r/sample/s3/has_formulation/ex:r/catalyst/cu", "source": "S", "locator": "p. 2",
                          "also": [{"record": "ex:r/catalyst/zno"}]}], "access": {"level": "public"}}
    res = answering.retrieve(doc, spec, [HAS_CU, {"name": "s", "label": "Catalyst", "checks": "cu",
                                                  "search": {"query": "copper", "k": 1}}], search=search)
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


# ------------------------------------------------------------------------------------------ review findings (milestones 1-3)
def test_a_disagreement_is_measured_before_any_set_operation(doc, spec):  # noqa: F811
    narrow = {"name": "narrow", "key": "c", "plan": {"match": {"label": "Catalyst", "as": "c",
              "where": [{"prop": "name", "op": "eq", "value": "cu"}]}}}
    wide = {**HAS_CU, "name": "wide", "checks": "narrow"}
    res = answering.retrieve(doc, spec, [narrow, wide], {"intersection": ["narrow", "wide"]})
    assert ids(res) == ["ex:r/catalyst/cu"]
    assert res["disagreements"][0]["only_checked_by"] == ["ex:r/catalyst/cu-zno"]
    assert not res["completeness"]["exhaustive_for_these_routes"]


def test_completeness_reads_exclusions_paths_and_text_saturation(doc, spec):  # noqa: F811
    hot = {"name": "hot", "key": "t", "plan": {"match": {"label": "CatalyticTest", "as": "t"},
           "where": [{"var": "t", "prop": "temperature", "op": "ge", "value": 280, "unit": "°C"}]}}
    res = answering.retrieve(doc, spec, [hot, {**hot, "name": "hot2", "checks": "hot"}])
    assert not res["completeness"]["routes_complete"]
    assert any("incompatible_unit" in w for w in res["completeness"]["why_not"])       # 530 K was not compared
    path = {"name": "p", "key": "reached", "plan": answering.pattern("reachable", {"start": "ex:r/unit/feed", "edge": "FEEDS_INTO",
                                                                             "max": 1})["plan"]}
    res = answering.retrieve(doc, spec, [path, {**path, "name": "p2", "checks": "p"}])
    assert any("max hops" in w for w in res["completeness"]["why_not"])
    nothing = answering.retrieve(doc, spec, [HAS_CU, {"name": "s", "label": "Catalyst", "checks": "cu",
                                                       "search": {"query": "x", "k": 5}}],
                                 search=lambda *a: {"hits": []})
    assert any("found no quote" in w for w in nothing["completeness"]["why_not"])


def test_result_entries_are_records_of_their_own(doc, spec):  # noqa: F811
    route = {"name": "e", "key": "v", "plan": {"match": {"label": "CatalyticTest", "as": "t"},
             "steps": [{"from": "t", "entries": "temperature", "as": "v"}]}}
    res = answering.retrieve(doc, spec, [route], intent={"grain": "result_entry", "completeness": "exact_lookup"})
    assert res["count"] == 3 and all("#" in r["id"] and r["label"] == "result entry" for r in res["records"])


def test_records_come_in_pages_and_access_is_the_least_open(doc, spec):  # noqa: F811
    first = answering.retrieve(doc, spec, [HAS_CU, HAS_ZNO], page_size=2)
    assert len(first["records"]) == 2 and first["page"]["next"] == {"offset": 2, "page_size": 2}
    assert ids(answering.retrieve(doc, spec, [HAS_CU, HAS_ZNO], offset=2, page_size=2)) == ["ex:r/catalyst/zno"]
    assert first["access"]["level"] == "institution"           # the fixture states no stewardship: fails closed
    assert answering._least_open(["public", "consortium"]) == "consortium"
    assert answering._least_open(["public", "unknown"]) == "institution"


def test_a_duplicate_quote_keeps_each_records_own_locator(doc, spec):  # noqa: F811
    def search(q, k, mode, before):
        return {"hits": [{"record": "ex:r/catalyst/cu", "source": "S", "locator": "p. 1",
                          "also": [{"record": "ex:r/catalyst/zno", "locator": "p. 9"}]}]}
    res = answering.retrieve(doc, spec, [{"name": "s", "label": "Catalyst", "search": {"query": "q", "k": 5}}], search=search)
    assert {r["id"]: r["evidence"]["s"] for r in res["records"]} == {"ex:r/catalyst/cu": [["S", "p. 1"]],
                                                                     "ex:r/catalyst/zno": [["S", "p. 9"]]}


def test_all_of_is_held_by_one_catalyst_not_split_across_two(doc, spec):  # noqa: F811
    import copy
    d = copy.deepcopy(doc)                                   # t3 also uses a zno-only sample
    d["nodes"].append({"id": "ex:r/sample/s9", "label": "CatalystSample", "props": {"name": "s9", "sample_kind": "batch"}})
    d["links"] += [{"id": "x/t3-s9", "source": "ex:r/test/t3", "target": "ex:r/sample/s9", "type": "USES_CATALYST", "props": {}},
                   {"id": "x/s9-zno", "source": "ex:r/sample/s9", "target": "ex:r/catalyst/zno", "type": "HAS_FORMULATION", "props": {}}]
    plan = answering.pattern("tests_with_components", {"all_of": ["ex:r/species/cu", "ex:r/species/zno"]})["plan"]
    assert sorted(r["bound"]["test"] for r in pgraph_query.run(d, spec, plan)["rows"]) == ["ex:r/test/t1", "ex:r/test/t2"]
