"""Grounding names to records and schema concepts, and diagnosing a plan (docs/querying.md, "Grounding and plan
diagnostics"): candidates with the rule that matched, ambiguity said and never resolved, repairs suggested and never
applied."""

import copy

import pytest
from test_query_reasoning import doc, spec  # noqa: F401  (fixtures)

from scale import grounding
from scale.util import ScaleError


def ids(res):
    return [c["id"] for c in res["candidates"]]


def test_a_formula_keeps_its_case_and_a_name_finds_its_formula(doc, spec):  # noqa: F811
    d = copy.deepcopy(doc)
    d["nodes"].append({"id": "ex:r/species/cobalt", "label": "ChemicalSpecies", "props": {"name": "cobalt", "formula": "Co"}})
    assert ids(grounding.ground(d, spec, "CO")) == ["ex:r/species/co"]
    assert ids(grounding.ground(d, spec, "Co")) == ["ex:r/species/cobalt"]
    zno = grounding.ground(d, spec, "zinc oxide", label="ChemicalSpecies")
    assert zno["candidates"][0]["id"] == "ex:r/species/zno" and zno["candidates"][0]["rule"] in ("name", "alias")


def test_two_records_that_match_equally_are_ambiguous_never_merged(doc, spec):  # noqa: F811
    d = copy.deepcopy(doc)
    d["nodes"].append({"id": "ex:r/other/species/zno", "label": "ChemicalSpecies", "props": {"name": "zno", "formula": "ZnO"}})
    res = grounding.ground(d, spec, "ZnO")
    assert res["ambiguous"] and set(ids(res)) == {"ex:r/species/zno", "ex:r/other/species/zno"}
    assert ids(res)[0] == "ex:r/species/zno"                         # the more linked first
    assert "never merge" in res["note"]


def test_an_element_in_any_compound(doc, spec):  # noqa: F811
    res = grounding.ground(doc, spec, "zinc", element=True, label="ChemicalSpecies")
    assert ids(res) == ["ex:r/species/zno"] and res["element"] == "Zn" and not res["ambiguous"]
    with pytest.raises(ScaleError, match="names no element"):
        grounding.ground(doc, spec, "catalyst", element=True)
    with pytest.raises(ScaleError, match="not declared"):
        grounding.ground(doc, spec, "x", label="NoSuchLabel")


def test_words_name_schema_concepts_with_their_use(doc, spec):  # noqa: F811
    names = {s["name"]: s for s in grounding.ground(doc, spec, "catalysts poisoned by sulfur")["schema"]}
    assert "INHIBITED_BY" in names and names["INHIBITED_BY"]["kind"] == "edge"
    unit = {s["name"]: s for s in grounding.ground(doc, spec, "process unit")["schema"]}
    assert unit["ProcessUnit"]["records"] == 5 and unit["ProcessUnit"]["is_a"] == ["Instrument"]


def test_explain_says_what_a_step_reaches_and_suggests_never_applies(doc, spec):  # noqa: F811
    plan = {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "edge": "USES_CATALYST", "to": "CatalyticTest", "as": "t"}]}
    before = copy.deepcopy(plan)
    res = grounding.explain(doc, spec, plan)
    assert plan == before and not res["ok"]
    route = res["diagnostics"][0]["suggest"]["two_step_routes"][0]
    assert route.startswith("Catalyst <-HAS_FORMULATION- CatalystSample <-USES_CATALYST- CatalyticTest")
    wrong_to = {"match": {"label": "CatalyticTest", "as": "t"}, "steps": [{"from": "t", "edge": "USES_CATALYST", "to": "Catalyst", "as": "c"}]}
    d = grounding.explain(doc, spec, wrong_to)["diagnostics"][0]
    assert d["level"] == "error" and d["suggest"]["to"] == ["CatalystSample"]
    rev = {"match": {"label": "CatalystSample", "as": "s"}, "steps": [{"from": "s", "edge": "USES_CATALYST", "as": "t"}]}
    assert grounding.explain(doc, spec, rev)["diagnostics"][0]["suggest"]["reverse_direction"] == "in"


def test_explain_reads_units_values_ids_and_keys(doc, spec):  # noqa: F811
    unit = {"match": {"label": "CatalyticTest", "as": "t"}, "where": [{"var": "t", "prop": "temperature", "op": "le", "value": 300, "unit": "°C"}]}
    info = next(x for x in grounding.explain(doc, spec, unit)["diagnostics"] if x["where"] == "where[0]")
    assert info["level"] == "info" and info["suggest"] == {"convert": True}       # 530 K is not compared without it
    kelvin = {**unit, "where": [{**unit["where"][0], "unit": "C"}]}
    w = next(x for x in grounding.explain(doc, spec, kelvin)["diagnostics"] if x["where"] == "where[0]")
    assert w["suggest"]["did_you_mean"] == ["°C"]
    enum = {"match": {"label": "Claim", "as": "c"}, "where": [{"var": "c", "prop": "claim_status", "op": "eq", "value": "confirmed"}]}
    assert "supported" in grounding.explain(doc, spec, enum)["diagnostics"][0]["suggest"]["values"]
    missing = {"match": {"id": "ex:r/no/such", "as": "x"}}
    assert grounding.explain(doc, spec, missing)["diagnostics"][0]["message"] == "the graph has no record ex:r/no/such"
    keys = {"match": {"label": "Claim", "as": "c"}, "distinct": True}
    assert "distinct" in grounding.explain(doc, spec, keys)["diagnostics"][0]["message"]


def test_explain_names_the_stage_that_kept_nothing(doc, spec):  # noqa: F811
    plan = {"match": {"label": "CatalyticTest", "as": "t"}, "where": [{"var": "t", "prop": "temperature", "op": "ge", "value": 900, "unit": "°C"}]}
    res = grounding.explain(doc, spec, plan)
    assert res["status"] == "missing_context"                        # 530 K cannot be compared with 900 °C
    assert any(x["where"] == "stages" and "kept 0 of 3" in x["message"] for x in res["diagnostics"])


def test_a_formula_with_subscripts_is_the_formula(doc, spec):  # noqa: F811
    assert grounding.ground(doc, spec, "ZnO")["candidates"][0]["id"] == "ex:r/species/zno"
    d = copy.deepcopy(doc)
    d["nodes"].append({"id": "ex:r/species/cu2o", "label": "ChemicalSpecies", "props": {"name": "cuprite", "formula": "Cu2O"}})
    assert [c["id"] for c in grounding.ground(d, spec, "Cu₂O")["candidates"]] == ["ex:r/species/cu2o"]


def test_explain_finds_unread_keys_anywhere_and_never_crashes(doc, spec):  # noqa: F811
    nested = {"match": {"label": "Catalyst", "as": "c", "wher": [{"prop": "name", "op": "eq", "value": "never"}]}}
    res = grounding.explain(doc, spec, nested)
    assert not res["ok"] and res["diagnostics"][0]["where"] == "match.wher"
    assert res["diagnostics"][0]["suggest"]["did_you_mean"] == ["where"]
    step = {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "edge": "HAS_COMPONENT", "as": "x", "tto": "x"}]}
    assert grounding.explain(doc, spec, step)["diagnostics"][0]["where"] == "steps[0].tto"
    broken = {"match": {"label": "Catalyst", "as": "c"}, "where": [{"op": "eq", "value": "x"}]}
    assert grounding.explain(doc, spec, broken)["ok"] is False                # a diagnostic, not a KeyError


def test_explain_reads_an_absent_pattern_finding_nothing_as_what_it_asks(doc, spec):  # noqa: F811
    plan = {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "absent": [{"edge": "INHIBITED_BY", "as": "x"}]}]}
    res = grounding.explain(doc, spec, plan)
    assert res["ok"] and res["status"] == "answered"


def test_a_profile_shows_every_field_a_set_of_records_holds_never_a_quote(doc, spec):  # noqa: F811
    d = copy.deepcopy(doc)
    for lk in d["links"]:
        if lk["type"] == "COMPETES_WITH":
            lk["props"]["note"] = "h2 is preferred"
    t1 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t1")
    t1["props"]["evidence"] = [{"source": "ex:r/source/a-1927", "locator": "p. 1", "quote": "SECRET WORDS"}]
    p = grounding.profile(d, spec, label="CatalyticTest")
    temp = next(f for f in p["fields"] if f["field"] == "temperature")
    assert temp["filled"] == 3 and temp["units"] == {"°C": 2, "K": 1} and p["evidence"]["quoted"] == 1
    assert "SECRET WORDS" not in str(p) and p["links"]["out"]["USES_CATALYST"] == 3
    e = grounding.profile(d, spec, edge="COMPETES_WITH")
    assert next(f for f in e["fields"] if f["field"] == "note")["examples"] == ["h2 is preferred"]
    ids = grounding.profile(d, spec, ids=["ex:r/test/t1", "ex:r/nope"])
    assert ids["records"] == 1 and ids["profile"]["not_in_graph"] == ["ex:r/nope"]
    with pytest.raises(ScaleError, match="one of label, edge or ids"):
        grounding.profile(d, spec)
