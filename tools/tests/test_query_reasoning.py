"""Query plans that reason across records: joins, comparisons of two records, paths of any length, exists and absent
patterns, groups with aggregates, edge alternatives and either direction (docs/querying.md, "Joins, paths, patterns
and groups")."""

import copy

import pytest

from conftest import GRAPH_MANIFEST, HEAD_VERSION
from scale import pgraph, pgraph_query
from scale.util import ScaleError

S1, S2, S3 = "ex:r/source/a-1927", "ex:r/source/b-1931", "ex:r/source/c-1950"


@pytest.fixture(scope="module")
def spec():
    return pgraph.load_spec(GRAPH_MANIFEST)


def ev(src, loc="p. 1"):
    return [{"source": src, "locator": loc, "kind": "text"}]


def V(value, unit):
    return {"status": "present", "value": value, "unit": unit}


@pytest.fixture()
def doc():
    """Three sources; catalysts cu-zno (tested twice, in two sources), cu (tested), zno (never tested); claims about
    them; a recycle loop of process units (feed -> a -> b -> c -> a) and a dead end (c -> purge); two tests one the
    control of the other on another sample."""
    nodes = [{"id": s, "label": "Source", "props": {"name": s, "title": s, "kind": "article", "year": y}}
             for s, y in ((S1, 1927), (S2, 1931), (S3, 1950))]
    nodes += [{"id": f"ex:r/species/{x}", "label": "ChemicalSpecies", "props": {"name": x, "formula": f}}
              for x, f in (("cu", "Cu"), ("zno", "ZnO"), ("co", "CO"), ("h2s", "H2S"))]
    links = []

    def link(a, t, b, src=S1, **props):
        links.append({"id": f"{a}/{t.lower()}/{b}", "source": a, "target": b, "type": t,
                      "props": {"evidence": ev(src), **props}})

    def node(i, label, src=S1, **props):
        nodes.append({"id": i, "label": label, "props": {"name": i.rsplit("/", 1)[-1], "evidence": ev(src), **props}})

    for cat, parts in (("cu-zno", ("cu", "zno")), ("cu", ("cu",)), ("zno", ("zno",))):
        node(f"ex:r/catalyst/{cat}", "Catalyst", catalyst_family="mixed_oxide")
        for p in parts:
            link(f"ex:r/catalyst/{cat}", "HAS_COMPONENT", f"ex:r/species/{p}")
    for smp, cat in (("s1", "cu-zno"), ("s2", "cu-zno"), ("s3", "cu")):
        node(f"ex:r/sample/{smp}", "CatalystSample", sample_kind="batch")
        link(f"ex:r/sample/{smp}", "HAS_FORMULATION", f"ex:r/catalyst/{cat}")
    for tst, smp, src, temp in (("t1", "s1", S1, V(250, "°C")), ("t2", "s2", S2, V(300, "°C")), ("t3", "s3", S3, V(530, "K"))):
        node(f"ex:r/test/{tst}", "CatalyticTest", src, test_kind="activity", driving_forces=["thermo"], temperature=temp)
        link(f"ex:r/test/{tst}", "USES_CATALYST", f"ex:r/sample/{smp}", src)
    link("ex:r/test/t2", "CONTROL_FOR", "ex:r/test/t1", S2)          # t2 (sample s2) is the control of t1 (sample s1)
    for cl, about, by in (("own", "cu-zno", "t1"), ("other", "zno", "t1"), ("none", None, "t3")):
        node(f"ex:r/claim/{cl}", "Claim", claim_kind="finding", claim_status="proposed", statement=cl,
             inference_type="observation")
        link(f"ex:r/test/{by}", "SUPPORTS", f"ex:r/claim/{cl}")
        if about:
            link(f"ex:r/claim/{cl}", "ABOUT", f"ex:r/catalyst/{about}")
    for u in ("feed", "a", "b", "c", "purge"):
        node(f"ex:r/unit/{u}", "ProcessUnit", unit_kind="other")
    for a, b in (("feed", "a"), ("a", "b"), ("b", "c"), ("c", "a"), ("c", "purge")):
        link(f"ex:r/unit/{a}", "FEEDS_INTO", f"ex:r/unit/{b}")
    node("ex:r/hypothesis/h1", "Hypothesis", statement="h1")
    node("ex:r/hypothesis/h2", "Hypothesis", statement="h2")
    link("ex:r/hypothesis/h2", "COMPETES_WITH", "ex:r/hypothesis/h1")
    link("ex:r/test/t3", "TESTS", "ex:r/hypothesis/h1", S3)
    d = {"directed": True, "multigraph": True,
         "graph": {"schema": "scale-catal", "schema_version": HEAD_VERSION, "graph_id": "ex:r/graph", "title": "reasoning",
                   "data_status": "synthetic_example"}, "nodes": nodes, "links": links}
    d["links"] += pgraph.derive_reported_in(d)
    for r in d["nodes"] + d["links"]:
        r["props"]["origin"] = "synthetic"
    return d


def q(doc, spec, plan):
    return pgraph_query.run(doc, spec, plan)


def ids(res, var):
    return sorted({r["bound"][var] for r in res["rows"]})


def keys(res, var):
    return [g["key"][var] for g in res["groups"]]


TEST_CAT = [{"from": "t", "edge": "USES_CATALYST", "to": "CatalystSample", "as": "s"},
            {"from": "s", "edge": "HAS_FORMULATION", "to": "Catalyst", "as": "c"}]


def has(var, species, as_="x"):
    return {"from": var, "edge": "HAS_COMPONENT", "to": "ChemicalSpecies", "as": as_,
            "where": [{"prop": "id", "op": "eq", "value": f"ex:r/species/{species}"}]}


# ------------------------------------------------------------------------------------------ joins
def test_a_step_that_names_a_bound_variable_closes_on_its_record(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"},
            "steps": [{"from": "t", "edge": "SUPPORTS", "to": "Claim", "as": "cl"}] + TEST_CAT
            + [{"from": "cl", "edge": "ABOUT", "to": "Catalyst", "as": "c"}]}
    res = q(doc, spec, plan)
    assert ids(res, "cl") == ["ex:r/claim/own"]                    # the claim about zno is not about t1's catalyst
    assert [st.get("joins") for st in res["coverage"]["steps"] if st["kind"] == "step"] == [None, None, None, True]
    assert len(res["rows"][0]["links"]) == 4                         # the joining link is cited too


def test_an_optional_join_keeps_the_row_as_it_is(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"},
            "steps": [{"from": "t", "edge": "SUPPORTS", "to": "Claim", "as": "cl"}] + TEST_CAT
            + [{"from": "cl", "edge": "ABOUT", "to": "Catalyst", "as": "c", "optional": True}]}
    res = q(doc, spec, plan)
    assert ids(res, "cl") == ["ex:r/claim/none", "ex:r/claim/other", "ex:r/claim/own"]
    assert all(r["bound"]["c"] for r in res["rows"])                # never unbound by the join


def test_only_an_edge_step_closes_on_a_bound_variable(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"},
            "steps": [{"from": "t", "entries": "temperature", "as": "t"}]}
    with pytest.raises(ScaleError, match="already bound"):
        q(doc, spec, plan)


def test_same_and_differs_compare_two_bound_records(doc, spec):
    base = {"match": {"label": "CatalyticTest", "as": "ctl"},
            "steps": [{"from": "ctl", "edge": "CONTROL_FOR", "to": "CatalyticTest", "as": "t"},
                      {"from": "ctl", "edge": "USES_CATALYST", "as": "s1"},
                      {"from": "t", "edge": "USES_CATALYST", "as": "s2"}]}
    assert ids(q(doc, spec, {**base, "where": [{"var": "s1", "op": "differs", "other": "s2"}]}), "ctl") == ["ex:r/test/t2"]
    assert q(doc, spec, {**base, "where": [{"var": "s1", "op": "same", "other": "s2"}]})["status"] == "no_matching_record"
    with pytest.raises(ScaleError, match="neither match nor a step declares"):
        q(doc, spec, {**base, "where": [{"var": "s1", "op": "same", "other": "nope"}]})
    with pytest.raises(ScaleError, match="compares two variables"):
        q(doc, spec, {**base, "where": [{"var": "s1", "op": "same", "prop": "id", "other": "s2"}]})


# ------------------------------------------------------------------------------------------ paths
def test_a_path_step_reaches_every_record_along_a_chain_once(doc, spec):
    plan = {"match": {"id": "ex:r/unit/feed", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "hops": {"min": 1}, "as": "d"}]}
    res = q(doc, spec, plan)
    assert ids(res, "d") == [f"ex:r/unit/{x}" for x in ("a", "b", "c", "purge")]
    purge = next(r for r in res["rows"] if r["bound"]["d"] == "ex:r/unit/purge")
    assert purge["paths"]["d"] == {"hops": 4, "via": ["ex:r/unit/a", "ex:r/unit/b", "ex:r/unit/c"]}
    assert len(purge["links"]) == 4                                   # every link of the walk is cited
    assert ids(q(doc, spec, {**plan, "steps": [{**plan["steps"][0], "hops": 2}]}), "d") == ["ex:r/unit/b"]
    back = {"match": {"id": "ex:r/unit/purge", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "direction": "in", "hops": {"min": 1, "max": 2}, "as": "d"}]}
    assert ids(q(doc, spec, back), "d") == ["ex:r/unit/b", "ex:r/unit/c"]


def test_a_walk_may_pass_a_record_twice_so_min_counts_links_not_distances(doc, spec):
    plan = {"match": {"id": "ex:r/unit/a", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "hops": {"min": 4, "max": 4}, "as": "d"}]}
    assert ids(q(doc, spec, plan), "d") == ["ex:r/unit/b"]           # a -> b -> c -> a -> b


def test_a_path_back_to_its_start_finds_the_records_on_a_loop(doc, spec):
    plan = {"match": {"label": "ProcessUnit", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "hops": {"min": 1}, "as": "u"}]}
    assert ids(q(doc, spec, plan), "u") == ["ex:r/unit/a", "ex:r/unit/b", "ex:r/unit/c"]


def test_a_walk_cut_at_its_max_is_named(doc, spec):
    plan = {"match": {"id": "ex:r/unit/feed", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "hops": {"min": 1, "max": 2}, "as": "d"}]}
    res = q(doc, spec, plan)
    assert ids(res, "d") == ["ex:r/unit/a", "ex:r/unit/b"]
    assert any("stopped at their max hops" in x for x in res["limitations"])
    full = {**plan, "steps": [{**plan["steps"][0], "hops": {"min": 1, "max": 5}}]}
    assert not any("stopped at their max hops" in x for x in q(doc, spec, full)["limitations"])


def test_via_keeps_a_walk_to_intermediate_records_of_one_label(doc, spec):
    plan = {"match": {"id": "ex:r/test/t1", "as": "t"},
            "steps": [{"from": "t", "edge": "SUPPORTS", "hops": {"min": 1, "max": 3}, "via": "Hypothesis", "as": "x"}]}
    assert ids(q(doc, spec, plan), "x") == ["ex:r/claim/other", "ex:r/claim/own"]


@pytest.mark.parametrize("hops", [0, -1, {"min": 3, "max": 2}, {"max": 999}, True, "1..3"])
def test_hops_out_of_range_is_a_plan_error(doc, spec, hops):
    plan = {"match": {"id": "ex:r/unit/feed", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "hops": hops, "as": "d"}]}
    with pytest.raises(ScaleError, match="hops"):
        q(doc, spec, plan)


def test_a_path_step_takes_no_edge_where(doc, spec):
    plan = {"match": {"id": "ex:r/unit/feed", "as": "u"},
            "steps": [{"from": "u", "edge": "FEEDS_INTO", "hops": 2, "as": "d", "edge_as": "l"}]}
    with pytest.raises(ScaleError, match="no edge_as or edge_where"):
        q(doc, spec, plan)


# ------------------------------------------------------------------------------------------ patterns
def test_exists_and_absent_keep_rows_by_a_sub_pattern(doc, spec):
    plan = {"match": {"label": "Catalyst", "as": "c"},
            "steps": [{"from": "c", "exists": [has("c", "cu")]}, {"from": "c", "absent": [has("c", "zno")]}]}
    res = q(doc, spec, plan)
    assert ids(res, "c") == ["ex:r/catalyst/cu"]
    assert set(res["rows"][0]["bound"]) == {"c"}                      # a pattern binds nothing
    assert [s["kind"] for s in res["coverage"]["steps"][1:3]] == ["exists", "absent"]
    untested = {"match": {"label": "Catalyst", "as": "c"},
                "steps": [{"from": "c", "absent": [
                    {"edge": "HAS_FORMULATION", "direction": "in", "to": "CatalystSample", "as": "s"},
                    {"from": "s", "edge": "USES_CATALYST", "direction": "in", "to": "CatalyticTest", "as": "t"}]}]}
    assert ids(q(doc, spec, untested), "c") == ["ex:r/catalyst/zno"]


def test_a_pattern_that_names_an_outer_variable_closes_on_it(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"},
            "steps": [{"from": "t", "edge": "SUPPORTS", "to": "Claim", "as": "cl"},
                      {"from": "cl", "exists": [{"edge": "ABOUT", "to": "Catalyst", "as": "any"}]},
                      {"from": "cl", "absent": [{"edge": "ABOUT", "to": "Catalyst", "as": "c"}] + TEST_CAT}]}
    assert ids(q(doc, spec, plan), "cl") == ["ex:r/claim/other"]       # about a catalyst its test did not use


def test_an_absence_that_cannot_be_decided_is_never_taken_as_one(doc, spec):
    hot = [{"from": "c", "edge": "HAS_FORMULATION", "direction": "in", "to": "CatalystSample", "as": "s"},
           {"from": "s", "edge": "USES_CATALYST", "direction": "in", "to": "CatalyticTest", "as": "t",
            "where": [{"prop": "temperature", "op": "ge", "value": 280, "unit": "°C"}]}]
    plan = {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "absent": hot}]}
    res = q(doc, spec, plan)
    # cu-zno ran at 300 °C (present); zno never ran (absent); cu ran at 530 K, which a filter in °C cannot compare
    assert ids(res, "c") == ["ex:r/catalyst/zno"]
    assert {"record": "ex:r/catalyst/cu", "reason": "absence_undecided (the sub-pattern found nothing, but a value it "
            "compares is missing or not comparable)"} in res["excluded"]
    assert res["coverage"]["steps"][1]["absence_undecided"] == 1
    assert any("absence_undecided" in x for x in res["limitations"])
    only_cu = {**plan, "match": {"id": "ex:r/catalyst/cu", "as": "c"}}
    assert q(doc, spec, only_cu)["status"] == "missing_context"         # not no_matching_record, not an absence
    present = {**only_cu, "steps": [{"from": "c", "exists": hot}]}
    res = q(doc, spec, present)
    assert res["status"] == "missing_context" and res["coverage"]["steps"][1]["rows_not_evaluated"] == 1


def test_a_pattern_is_checked_against_the_schema_like_any_step(doc, spec):
    plan = {"match": {"label": "Catalyst", "as": "c"},
            "steps": [{"from": "c", "absent": [{"edge": "HAS_NO_SUCH_LINK", "as": "x"}]}]}
    res = q(doc, spec, plan)
    assert res["status"] == "schema_gap" and "edge type HAS_NO_SUCH_LINK is not declared" in res["schema_gaps"]
    with pytest.raises(ScaleError, match="binds nothing"):
        q(doc, spec, {"match": {"label": "Catalyst", "as": "c"},
                      "steps": [{"from": "c", "as": "y", "absent": [has("c", "cu")]}]})
    with pytest.raises(ScaleError, match="non-empty list of steps"):
        q(doc, spec, {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "absent": []}]})
    with pytest.raises(ScaleError, match="pattern is the pattern's own"):
        q(doc, spec, {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "exists": [has("c", "cu")]}],
                      "where": [{"var": "x", "prop": "formula", "op": "eq", "value": "Cu"}]})


# ------------------------------------------------------------------------------------------ groups
GROUPED = {"match": {"label": "CatalyticTest", "as": "t"},
           "steps": TEST_CAT + [{"from": "c", "edge": "HAS_COMPONENT", "to": "ChemicalSpecies", "as": "x"},
                                {"from": "t", "edge": "REPORTED_IN", "to": "Source", "as": "src"}],
           "group_by": ["x"]}


def test_groups_count_records_and_rows_apart(doc, spec):
    plan = {**GROUPED, "aggregate": [{"fn": "count", "as": "rows_n"}, {"fn": "count_distinct", "var": "c", "as": "catalysts"},
                                     {"fn": "count_distinct", "var": "src", "as": "sources"},
                                     {"fn": "collect", "var": "t", "as": "tests"}],
            "order_by": [{"prop": "sources", "desc": True}], "evidence": True}
    res = q(doc, spec, plan)
    assert res["status"] == "answered" and res["rows"] == [] and res["group_count"] == 2 and res["grouped_rows"] == 5
    cu, zno = res["groups"]
    assert cu["key"] == {"x": "ex:r/species/cu"} and cu["names"] == {"x": "cu"}
    assert (cu["rows_n"], cu["catalysts"], cu["sources"], cu["tests"]) == (3, 2, 3, ["ex:r/test/t1", "ex:r/test/t2", "ex:r/test/t3"])
    assert (zno["catalysts"], zno["sources"]) == (1, 2)
    assert cu["evidence_source_count"] == 3 and cu["earliest_source_year"] == 1927
    assert any("count_distinct on the variable" in x for x in res["limitations"])


def test_having_order_and_limit_act_on_groups(doc, spec):
    plan = {**GROUPED, "aggregate": [{"fn": "count_distinct", "var": "src", "as": "sources"}],
            "having": [{"prop": "sources", "op": "ge", "value": 3}]}
    assert keys(q(doc, spec, plan), "x") == ["ex:r/species/cu"]
    plan = {**GROUPED, "aggregate": [{"fn": "count_distinct", "var": "src", "as": "sources"}],
            "order_by": [{"prop": "sources"}], "limit": 1}
    res = q(doc, spec, plan)
    assert keys(res, "x") == ["ex:r/species/zno"] and res["group_count"] == 2


def test_min_and_max_read_plain_numbers_or_values_in_their_unit(doc, spec):
    plan = {**GROUPED, "aggregate": [{"fn": "min", "var": "src", "prop": "year", "as": "first"},
                                     {"fn": "max", "var": "t", "prop": "temperature", "unit": "°C", "as": "hottest"}]}
    cu = q(doc, spec, plan)["groups"][0]
    assert cu["first"] == {"value": 1927, "record": S1}
    assert cu["hottest"] == {"value": 300, "record": "ex:r/test/t2", "unit": "°C"}
    assert cu["left_out"] == {"hottest": {"incompatible_unit": 1}}     # 530 K is never converted
    d = copy.deepcopy(doc)
    t2 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t2")
    t2["props"]["temperature"] = {**V(320, "°C"), "bound": "upper"}
    cu = q(d, spec, plan)["groups"][0]
    assert cu["hottest"]["record"] == "ex:r/test/t1" and cu["left_out"]["hottest"]["one_sided_bound"] == 1


def test_group_by_without_aggregates_lists_each_key_once(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"}, "steps": TEST_CAT + [
        {"from": "c", "edge": "HAS_COMPONENT", "to": "ChemicalSpecies", "as": "x"}], "group_by": ["c", "x.formula"]}
    res = q(doc, spec, plan)
    assert [g["key"] for g in res["groups"]] == [{"c": "ex:r/catalyst/cu", "x.formula": "Cu"},
                                                 {"c": "ex:r/catalyst/cu-zno", "x.formula": "Cu"},
                                                 {"c": "ex:r/catalyst/cu-zno", "x.formula": "ZnO"}]
    assert "group_by" in pgraph_query.render_markdown(res)


@pytest.mark.parametrize("bad, msg", [
    ({"aggregate": [{"fn": "count", "as": "n"}], "group_by": None}, "need group_by"),
    ({"group_by": ["nope"]}, "neither match nor a step declares"),
    ({"aggregate": [{"fn": "sum", "var": "t", "as": "n"}]}, "fn one of"),
    ({"aggregate": [{"fn": "min", "var": "t", "as": "n"}]}, "names the property"),
    ({"aggregate": [{"fn": "count", "as": "x"}]}, "two columns"),
    ({"aggregate": [{"fn": "count", "as": "rows"}]}, "two columns"),
    ({"having": [{"prop": "n", "op": "ge", "value": 1}]}, "having filters an aggregate"),
    ({"order_by": [{"prop": "t"}]}, "orders its groups"),
    ({"comparison": "scientific"}, "without group_by"),
])
def test_a_grouped_plan_states_what_it_reads(doc, spec, bad, msg):
    plan = {k: v for k, v in {**GROUPED, **bad}.items() if v is not None}
    with pytest.raises(ScaleError, match=msg):
        q(doc, spec, plan)


# ------------------------------------------------------------------------------------------ alternatives and either direction
def test_a_step_follows_any_of_several_edge_types_and_either_direction(doc, spec):
    plan = {"match": {"label": "Hypothesis", "as": "h"},
            "steps": [{"from": "h", "edge": "COMPETES_WITH", "direction": "both", "as": "o"},
                      {"from": "h", "edge": ["SUPPORTS", "TESTS", "CONTRADICTS"], "direction": "in", "to": "CatalyticTest",
                       "as": "t"}]}
    res = q(doc, spec, plan)
    assert ids(res, "h") == ["ex:r/hypothesis/h1"] and ids(res, "o") == ["ex:r/hypothesis/h2"]
    both = {"match": {"id": "ex:r/unit/b", "as": "u"}, "steps": [{"from": "u", "edge": "FEEDS_INTO", "direction": "both", "as": "n"}]}
    assert ids(q(doc, spec, both), "n") == ["ex:r/unit/a", "ex:r/unit/c"]
    with pytest.raises(ScaleError, match="direction"):
        q(doc, spec, {**both, "steps": [{**both["steps"][0], "direction": "sideways"}]})
    gap = q(doc, spec, {**plan, "steps": [plan["steps"][0], {**plan["steps"][1], "edge": ["SUPPORTS", "NO_SUCH"]}]})
    assert gap["status"] == "schema_gap"


# ------------------------------------------------------------------------------------------ review findings
HOT = {"edge": "USES_CATALYST", "direction": "in", "to": "CatalyticTest", "as": "t",
       "where": [{"prop": "temperature", "op": "ge", "value": 280, "unit": "°C"}]}


def test_an_undecided_absence_inside_an_absence_stays_undecided(doc, spec):
    plan = {"match": {"id": "ex:r/sample/s3", "as": "s"}, "steps": [{"from": "s", "absent": [{"absent": [HOT]}]}]}
    res = q(doc, spec, plan)                # t3 ran at 530 K: whether s3 ran hot cannot be decided, so neither can this
    assert res["status"] == "missing_context" and res["rows"] == []
    assert [x["record"] for x in res["excluded"]] == ["ex:r/sample/s3"]


def test_a_passing_branch_never_hides_an_undecided_one(doc, spec):
    d = copy.deepcopy(doc)
    t1 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t1")
    t1["props"]["temperature"] = {"status": "not_reported", "missing_reason": "not_stated_in_source"}
    d["links"].append({"id": "x/t1-s2", "source": "ex:r/test/t1", "target": "ex:r/sample/s2", "type": "USES_CATALYST",
                       "props": {"evidence": ev(S1), "origin": "synthetic"}})
    plan = {"match": {"id": "ex:r/sample/s2", "as": "s"},
            "steps": [{"from": "s", "absent": [HOT, {"from": "t", "edge": "SUPPORTS", "as": "claim"}]}]}
    res = q(d, spec, plan)                  # t2 ran hot but supports nothing; t1 supports claims at an unknown temperature
    assert res["status"] == "missing_context" and res["excluded"][0]["record"] == "ex:r/sample/s2"


def test_a_witness_resting_only_on_a_retracted_source_does_not_count(spec):
    from conftest import REPO
    from scale.util import load_doc
    d = load_doc(REPO / "domain/examples/scale-catal/source-lifecycle/retracted-source.json")
    sp = pgraph.load_spec(pgraph.spec_for(REPO, d["graph"]["schema_version"], doc=d))
    plan = {"match": {"id": "ex:exmpl/lifecycle-example/source/paper-b", "as": "s"},
            "steps": [{"from": "s", "exists": [{"edge": "REPORTED_IN", "direction": "in", "to": "CatalyticTest", "as": "t"}]}]}
    res = pgraph_query.run(d, sp, plan)
    assert res["status"] == "no_matching_record" and any("retracted" in x for x in res["limitations"])
    assert pgraph_query.run(d, sp, {**plan, "include_retracted": True})["status"] == "answered"


def test_parallel_links_never_multiply_a_pattern(doc, spec):
    d = copy.deepcopy(doc)
    d["links"] += [{"id": f"loop/{i}", "source": "ex:r/unit/a", "target": "ex:r/unit/a", "type": "FEEDS_INTO",
                    "props": {"evidence": ev(S1), "origin": "synthetic"}} for i in range(3)]
    plan = {"match": {"id": "ex:r/unit/a", "as": "u"},
            "steps": [{"from": "u", "exists": [{"edge": "FEEDS_INTO", "as": "u"}] * 40}]}
    assert q(d, spec, plan)["status"] == "answered"            # 3**40 witnesses if each were kept


def test_a_step_must_start_from_a_variable_bound_where_it_stands(doc, spec):
    with pytest.raises(ScaleError, match="not bound where it stands"):
        q(doc, spec, {"match": {"label": "CatalystSample", "as": "s"},
                      "steps": [{"from": "typo", "absent": [{"edge": "USES_CATALYST", "direction": "in", "as": "t"}]}]})
    two = {"match": {"label": "CatalyticTest", "as": "t"},
           "steps": [{"from": "t", "exists": [{"entries": "temperature", "as": "v"}]},
                     {"from": "t", "exists": [{"entries": "temperature", "as": "v"}]}]}
    assert q(doc, spec, two)["status"] == "answered"           # each pattern's v is its own


def test_group_keys_and_aggregates_are_checked_against_the_schema(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"}, "group_by": ["t.no_such"],
            "aggregate": [{"fn": "max", "var": "t", "prop": "nonexistent", "as": "m"}]}
    gaps = q(doc, spec, plan)["schema_gaps"]
    assert "CatalyticTest.no_such is not declared" in gaps and "CatalyticTest.nonexistent is not declared" in gaps


def test_having_that_cannot_be_decided_is_missing_context(doc, spec):
    plan = {"match": {"id": "ex:r/test/t3", "as": "t"}, "group_by": ["t"],
            "aggregate": [{"fn": "max", "var": "t", "prop": "temperature", "unit": "°C", "as": "hottest"}],
            "having": [{"prop": "hottest", "op": "gt", "value": 280}]}
    res = q(doc, spec, plan)
    assert res["status"] == "missing_context"
    assert res["groups_not_evaluated"][0]["left_out"] == {"incompatible_unit": 1}
    with pytest.raises(ScaleError, match="compares it with a number"):
        q(doc, spec, {**plan, "having": [{"prop": "hottest", "op": "eq", "value": []}]})


def test_min_and_max_read_only_the_entries_a_row_selected(doc, spec):
    d = copy.deepcopy(doc)
    t1 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t1")
    t1["props"]["result_values"] = [{"id": "a", **V(40, "%"), "kind": "yield"}, {"id": "b", **V(80, "%"), "kind": "yield"}]
    plan = {"match": {"id": "ex:r/test/t1", "as": "t"},
            "where": [{"var": "t", "prop": "result_values.*", "op": "le", "value": 50, "unit": "%"}],
            "group_by": ["t"], "aggregate": [{"fn": "max", "var": "t", "prop": "result_values.*", "unit": "%", "as": "v"}]}
    assert q(d, spec, plan)["groups"][0]["v"]["value"] == 40
    every = {**plan, "where": []}
    assert q(d, spec, every)["groups"][0]["v"]["value"] == 80


def test_an_edge_filter_on_alternatives_is_checked_against_each(doc, spec):
    plan = {"match": {"label": "CatalyticTest", "as": "t"},
            "steps": [{"from": "t", "edge": ["SUPPORTS", "TESTS"], "as": "x", "edge_where": [{"prop": "bogus", "op": "missing"}]}]}
    res = q(doc, spec, plan)
    assert res["status"] == "schema_gap" and "SUPPORTS.bogus is not declared" in res["schema_gaps"]


def test_a_federated_or_crosswalk_plan_refuses_groups(doc, spec):
    from scale import federation, traceai
    grouped = {"match": {"label": "CatalyticTest", "as": "t"}, "group_by": ["t"]}
    with pytest.raises(ScaleError, match="never merged"):
        federation.run([{"alias": "a", "doc": doc, "spec": spec, "status": None}], grouped)
    with pytest.raises(ScaleError, match="crosswalk"):
        traceai._Runner(doc, spec).plan(grouped)


def test_a_plot_reads_the_filters_inside_patterns_too():
    from scale import plotdata
    spec = {"plot": 1, "x": "s.name", "y": "count",
            "plan": {"match": {"label": "CatalystSample", "as": "s"}, "steps": [{"from": "s", "exists": [
                {**HOT, "where": [{**HOT["where"][0], "convert": True}]}]}]}}
    with pytest.raises(ScaleError, match="convert"):
        plotdata.load_spec(spec)


def test_a_plan_key_the_engine_does_not_read_is_named_never_silently_ignored(doc, spec):
    res = q(doc, spec, {"match": {"label": "CatalyticTest", "as": "t"}, "distinct": True, "count": True, "use_case": "x"})
    assert res["coverage"]["unread_plan_keys"] == ["count", "distinct"]
    assert res["limitations"][0].startswith("The plan has keys the query engine does not read, so they did nothing: "
                                            "count, distinct.")


# ------------------------------------------------------------------------------------------ completeness and evidence scope
def test_a_result_says_what_it_matched_and_what_it_returned(doc, spec):
    from scale import modelview
    plan = {**GROUPED, "aggregate": [{"fn": "count_distinct", "var": "src", "as": "n"}], "limit": 1}
    res = q(doc, spec, plan)
    assert res["result_kind"] == "groups"
    assert res["returned"] == {"kind": "groups", "matched": 2, "returned": 1, "rows_grouped": 5}
    assert any("kept 1 of 2 groups" in x for x in res["limitations"])
    view = modelview.pack_query(res, page_size=1)
    assert view["counts"]["groups_matched"] == 2 and view["counts"]["not_returned_by_limit"] == 1
    assert view["page"]["groups"] == 1 and view["page"]["next"] is None
    full = q(doc, spec, {**plan, "limit": 10})
    paged = modelview.pack_query(full, page_size=1)
    assert paged["page"]["next"] == {"offset": 1, "page_size": 1} and len(paged["groups"]) == 1
    assert modelview.pack_query(full, offset=1, page_size=1)["groups"][0]["key"]["x"].endswith("zno")
    assert modelview.expand(modelview.pack_query(full)) == full
    rows = q(doc, spec, {"match": {"label": "CatalyticTest", "as": "t"}, "limit": 2})
    assert rows["result_kind"] == "rows" and rows["returned"] == {"kind": "rows", "matched": 3, "returned": 2}


def test_a_pattern_match_follows_the_date_rule_a_row_follows(doc, spec):
    """A claim of 1927 is supported by tests; only t3's support comes from 1950. Asking what was supported before 1940
    through a pattern must not count the 1950 test, exactly as binding it would not."""
    plan = {"match": {"id": "ex:r/claim/none", "as": "cl"}, "published_before": "1940-01-01",
            "steps": [{"from": "cl", "exists": [{"edge": "SUPPORTS", "direction": "in", "to": "CatalyticTest", "as": "t"}]}]}
    d = copy.deepcopy(doc)
    cl = next(n for n in d["nodes"] if n["id"] == "ex:r/claim/none")
    cl["props"]["evidence"] = ev(S1)                                   # the claim itself from 1927
    for lk in d["links"]:
        if lk["type"] == "SUPPORTS" and lk["source"] == "ex:r/test/t3":
            lk["props"]["evidence"] = ev(S3)                           # its support from 1950
    res = q(d, spec, plan)
    assert res["status"] == "no_matching_record"
    assert res["coverage"]["pattern_matches_not_counted"] == {"cites_later_source": 1}
    bound = {**plan, "steps": [{"from": "cl", "edge": "SUPPORTS", "direction": "in", "to": "CatalyticTest", "as": "t"}]}
    assert q(d, spec, bound)["rows"] == []                             # the explicit binding agrees (left out by date)
    assert q(d, spec, {**plan, "published_before": "1960-01-01"})["status"] == "answered"


def test_an_undated_match_leaves_a_dated_pattern_undecided(doc, spec):
    d = copy.deepcopy(doc)
    for lk in d["links"]:
        if lk["type"] == "SUPPORTS" and lk["source"] == "ex:r/test/t3":
            lk["props"]["evidence"] = [{"source": "ex:r/source/undated", "locator": "p. 1", "kind": "text"}]
    d["nodes"].append({"id": "ex:r/source/undated", "label": "Source", "props": {"name": "undated", "kind": "article"}})
    t3 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t3")
    t3["props"]["evidence"] = [{"source": "ex:r/source/undated", "locator": "p. 1", "kind": "text"}]
    plan = {"match": {"id": "ex:r/claim/none", "as": "cl"}, "published_before": "1940-01-01",
            "steps": [{"from": "cl", "absent": [{"edge": "SUPPORTS", "direction": "in", "to": "CatalyticTest", "as": "t"}]}]}
    res = q(d, spec, plan)                  # was it supported before 1940? the support has no date: undecided
    assert res["status"] == "missing_context" and res["coverage"]["pattern_matches_not_counted"] == {"no_dated_source": 1}


def test_a_pattern_match_resting_only_on_second_hand_evidence_does_not_count_under_own_work_only(doc, spec):
    d = copy.deepcopy(doc)
    for lk in d["links"]:
        if lk["type"] == "SUPPORTS" and lk["source"] == "ex:r/test/t3":
            lk["props"]["evidence"] = [{**ev(S3)[0], "evidence_type": "ECO:0000033"}]
    t3 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t3")
    t3["props"]["evidence"] = [{**ev(S3)[0], "evidence_type": "ECO:0000033"}]
    plan = {"match": {"id": "ex:r/claim/none", "as": "cl"}, "own_work_only": True,
            "steps": [{"from": "cl", "exists": [{"edge": "SUPPORTS", "direction": "in", "to": "CatalyticTest", "as": "t"}]}]}
    res = q(d, spec, plan)
    assert res["coverage"]["pattern_matches_not_counted"] == {"second_hand_only": 1} and res["rows"] == []


def test_a_value_below_its_detection_limit_is_never_a_min_or_max(doc, spec):
    d = copy.deepcopy(doc)
    t2 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t2")
    t2["props"]["temperature"] = {"status": "below_detection_limit", "value": 400, "unit": "°C"}
    plan = {**GROUPED, "aggregate": [{"fn": "max", "var": "t", "prop": "temperature", "unit": "°C", "as": "hottest"}]}
    cu = q(d, spec, plan)["groups"][0]
    assert cu["hottest"]["record"] == "ex:r/test/t1" and cu["left_out"]["hottest"]["one_sided_bound"] == 1


def test_a_pattern_match_is_dated_by_the_entries_it_binds_not_by_the_others(doc, spec):
    d = copy.deepcopy(doc)
    t1 = next(n for n in d["nodes"] if n["id"] == "ex:r/test/t1")
    t1["props"]["evidence"] = [{**ev(S1)[0], "id": "e27"}, {**ev(S3)[0], "id": "e50"}]
    t1["props"]["result_values"] = [{"id": "a", **V(40, "%"), "kind": "yield", "evidence_ids": ["e27"]},
                                    {"id": "b", **V(80, "%"), "kind": "yield", "evidence_ids": ["e50"]}]
    sub = [{"edge": "SUPPORTS", "direction": "in", "to": "CatalyticTest", "as": "t"},
           {"from": "t", "entries": "result_values", "as": "v", "where": [{"prop": "id", "op": "eq", "value": "a"}]}]
    base = {"match": {"id": "ex:r/claim/own", "as": "cl"}, "published_before": "1940-01-01"}
    explicit = {**base, "steps": [{"from": "cl", **sub[0]}, sub[1]]}
    assert q(d, spec, explicit)["status"] == "answered"               # the 1927 result, cited alone
    assert q(d, spec, {**base, "steps": [{"from": "cl", "exists": sub}]})["status"] == "answered"
    assert q(d, spec, {**base, "steps": [{"from": "cl", "absent": sub}]})["rows"] == []


# ------------------------------------------------------------------------------------------ alternatives, pairs, ties
def test_a_pattern_may_list_alternatives_any_one_of_which_matches(doc, spec):
    either = {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "exists": {"any": [
        [has("c", "cu")], [{"edge": "HAS_FORMULATION", "direction": "in", "as": "s"},
                           {"from": "s", "edge": "USES_CATALYST", "direction": "in", "as": "t",
                            "where": [{"prop": "name", "op": "eq", "value": "t2"}]}]]}}]}
    res = q(doc, spec, either)
    assert ids(res, "c") == ["ex:r/catalyst/cu", "ex:r/catalyst/cu-zno"]
    assert res["coverage"]["steps"][1]["alternatives"] == 2
    neither = {**either, "steps": [{"from": "c", "absent": either["steps"][0]["exists"]}]}
    assert ids(q(doc, spec, neither), "c") == ["ex:r/catalyst/zno"]


def test_an_alternative_that_cannot_decide_leaves_no_match_undecided(doc, spec):
    plan = {"match": {"id": "ex:r/catalyst/cu", "as": "c"}, "steps": [{"from": "c", "absent": {"any": [
        [has("c", "zno")],
        [{"edge": "HAS_FORMULATION", "direction": "in", "as": "s"}, {"from": "s", **HOT}]]}}]}
    res = q(doc, spec, plan)                # no zno; the hot test of cu cannot be decided (530 K): undecided
    assert res["status"] == "missing_context" and res["excluded"][0]["reason"].startswith("absence_undecided")


def test_alternatives_are_checked_and_scoped_each_on_its_own(doc, spec):
    with pytest.raises(ScaleError, match="two or more alternatives"):
        q(doc, spec, {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "exists": {"any": [[has("c", "cu")]]}}]})
    two = {"match": {"label": "CatalyticTest", "as": "t"}, "steps": [{"from": "t", "exists": {"any": [
        [{"entries": "temperature", "as": "v"}], [{"entries": "temperature", "as": "v"}]]}}]}
    assert q(doc, spec, two)["status"] == "answered"
    assert pgraph_query.unread_keys({"match": {"label": "C", "as": "c"}, "steps": [
        {"exists": {"any": [[{"edge": "X", "as": "y", "tto": 1}], [{"edge": "X", "as": "y"}]], "anny": 1}}]}) \
        == ["steps[0].exists.anny", "steps[0].exists.any[0][0].tto"]


def test_before_lists_each_unordered_pair_once(doc, spec):
    d = copy.deepcopy(doc)
    d["nodes"] += [{"id": f"ex:r/person/{p}", "label": "Person", "props": {"name": p}} for p in ("a", "b", "c")]
    d["links"] += [{"id": f"au/{p}", "source": S1, "target": f"ex:r/person/{p}", "type": "AUTHORED_BY", "props": {}}
                   for p in ("a", "b", "c")]
    plan = {"match": {"id": S1, "as": "s"}, "steps": [{"from": "s", "edge": "AUTHORED_BY", "as": "x"},
                                                      {"from": "s", "edge": "AUTHORED_BY", "as": "y"}],
            "where": [{"var": "x", "op": "before", "other": "y"}]}
    pairs = sorted((r["bound"]["x"][-1], r["bound"]["y"][-1]) for r in q(d, spec, plan)["rows"])
    assert pairs == [("a", "b"), ("a", "c"), ("b", "c")]


def test_limit_ties_keeps_every_group_tied_at_the_cut(doc, spec):
    plan = {"match": {"label": "Catalyst", "as": "c"}, "steps": [{"from": "c", "edge": "HAS_COMPONENT", "as": "x"}],
            "group_by": ["c"], "aggregate": [{"fn": "count", "as": "n"}], "order_by": [{"prop": "n", "desc": True}], "limit": 2}
    cut = q(doc, spec, plan)                # cu-zno 2, then cu 1 and zno 1 tied
    assert len(cut["groups"]) == 2 and any("cut through a tie" in x for x in cut["limitations"])
    tied = q(doc, spec, {**plan, "limit_ties": True})
    assert len(tied["groups"]) == 3 and tied["returned"]["tied_at_limit"] == 1
